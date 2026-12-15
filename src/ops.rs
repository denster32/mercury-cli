//! File-level operations shared by the CLI, `batch` and the MCP server:
//! run edit/fill jobs concurrently, optionally write them, optionally verify
//! with a shell command, and roll every write back if verification fails.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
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
        Ok(mut child) => {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            tokio::time::timeout(timeout, async move {
                let stdout_fut = async move {
                    match stdout {
                        Some(s) => {
                            read_tail_lines(s, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES).await
                        }
                        None => Ok(VecDeque::new()),
                    }
                };
                let stderr_fut = async move {
                    match stderr {
                        Some(s) => {
                            read_tail_lines(s, VERIFY_TAIL_LINES, MAX_VERIFY_LINE_BYTES).await
                        }
                        None => Ok(VecDeque::new()),
                    }
                };
                tokio::try_join!(child.wait(), stdout_fut, stderr_fut)
            })
            .await
        }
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
        Ok(Ok((status, mut stdout_lines, stderr_lines))) => {
            for line in stderr_lines {
                if stdout_lines.len() == VERIFY_TAIL_LINES {
                    stdout_lines.pop_front();
                }
                stdout_lines.push_back(line);
            }
            let tail = stdout_lines.make_contiguous().join("\n");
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

    #[tokio::test]
    async fn verify_enforces_timeout() {
        let cmd = if cfg!(windows) {
            "ping -n 10 127.0.0.1 >nul"
        } else {
            "sleep 10"
        };
        let report = run_verify(cmd, Duration::from_millis(150)).await;
        assert!(!report.passed);
        assert_eq!(report.exit_code, None);
        assert!(report.output_tail.starts_with("timed out after "));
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
    async fn atomic_write_replaces_content() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f.txt");
        std::fs::write(&p, "old").unwrap();
        write_atomic(&p, "new").await.unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "new");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
