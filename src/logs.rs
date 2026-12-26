//! Append-only JSONL request log and query/statistics helpers for `mercury logs`.

use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, LazyLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::ValueEnum;
use regex_lite::Regex;
use serde::{Deserialize, Serialize};

use crate::config::LogContentMode;
use crate::UsageError;

/// Default number of entries shown by `mercury logs` when `-n/--limit` is omitted.
pub const DEFAULT_LIMIT: usize = 20;

/// Chunk size used when reading seekable log files backward from EOF.
const TAIL_CHUNK_SIZE: usize = 64 * 1024;

/// Maximum backward timestamp skew tolerated before stopping a reverse `--since` scan early.
const OUT_OF_ORDER_GRACE_MS: i64 = 2 * 60 * 60 * 1000;

/// Number of consecutive valid timestamps below the grace threshold required before stopping
/// a reverse `--since` scan early.
const CONSECUTIVE_OLD_STOP_THRESHOLD: usize = 8;

/// Where a logged model request originated.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum LogSource {
    Cli,
    Mcp,
}

impl LogSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cli => "cli",
            Self::Mcp => "mcp",
        }
    }
}

/// Outcome of a logged model request.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum LogStatus {
    Ok,
    Error,
}

impl LogStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error => "error",
        }
    }
}

/// One JSONL record written per completed or failed model request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LogEntry {
    pub timestamp: String,
    pub source: LogSource,
    pub provider: String,
    pub model: String,
    pub diffusion: bool,
    pub latency_ms: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fell_back_from: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached: bool,
    pub status: LogStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retryable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<String>,
}

const DEFAULT_CHANNEL_CAPACITY: usize = 1024;
const WRITER_BUF_CAPACITY: usize = 64 * 1024;
const MAX_BATCH_SIZE: usize = 256;

enum WriterMsg {
    Line(Vec<u8>),
    Flush(SyncSender<()>),
}

struct OpenLogFile {
    writer: BufWriter<File>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn warn_once(path: &Path, quiet: bool, warned: &AtomicBool, msg: std::fmt::Arguments<'_>) {
    if !quiet && !warned.swap(true, Ordering::Relaxed) {
        eprintln!(
            "mercury: warning: failed to write request log {}: {msg}",
            path.display()
        );
    }
}

struct LogWriter {
    path: PathBuf,
    quiet: bool,
    warned: Arc<AtomicBool>,
    open: Option<OpenLogFile>,
}

impl LogWriter {
    fn new(path: PathBuf, quiet: bool, warned: Arc<AtomicBool>) -> Self {
        Self {
            path,
            quiet,
            warned,
            open: None,
        }
    }

    fn warn(&self, err: &anyhow::Error) {
        warn_once(
            &self.path,
            self.quiet,
            &self.warned,
            format_args!("{err:#}"),
        );
    }

    /// Detect if the target file was removed or replaced (e.g. `mercury logs clear`
    /// or log rotation) and drop the stale handle so the next write reopens cleanly.
    fn validate_open_handle(&mut self) {
        let Some(handle) = &self.open else {
            return;
        };
        let still_same = match fs::metadata(&self.path) {
            Ok(meta) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    meta.is_file() && meta.dev() == handle.dev && meta.ino() == handle.ino
                }
                #[cfg(not(unix))]
                {
                    let _ = handle;
                    meta.is_file()
                }
            }
            Err(_) => false,
        };
        if !still_same {
            self.open = None;
        }
    }

    fn ensure_open(&mut self) -> Result<()> {
        if self.open.is_none() {
            if let Some(parent) = self.path.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .with_context(|| format!("creating log directory {}", parent.display()))?;
            }
            let mut opts = OpenOptions::new();
            opts.create(true).append(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let file = opts
                .open(&self.path)
                .with_context(|| format!("opening log file {}", self.path.display()))?;
            #[cfg(unix)]
            let (dev, ino) = {
                use std::os::unix::fs::MetadataExt;
                let meta = file
                    .metadata()
                    .with_context(|| format!("reading metadata for {}", self.path.display()))?;
                (meta.dev(), meta.ino())
            };
            self.open = Some(OpenLogFile {
                writer: BufWriter::with_capacity(WRITER_BUF_CAPACITY, file),
                #[cfg(unix)]
                dev,
                #[cfg(unix)]
                ino,
            });
        }
        Ok(())
    }

    fn write_line(&mut self, line: &[u8]) {
        let res = self.ensure_open().and_then(|()| {
            self.open
                .as_mut()
                .expect("opened")
                .writer
                .write_all(line)
                .with_context(|| format!("appending to log file {}", self.path.display()))
        });
        if let Err(err) = res {
            self.open = None;
            self.warn(&err);
        }
    }

    fn flush(&mut self) {
        if let Some(handle) = &mut self.open {
            if let Err(err) = handle
                .writer
                .flush()
                .with_context(|| format!("flushing log file {}", self.path.display()))
            {
                self.open = None;
                self.warn(&err);
            }
        }
    }

    fn run(mut self, rx: mpsc::Receiver<WriterMsg>) {
        while let Ok(first) = rx.recv() {
            let mut checked = false;
            let mut dirty = false;
            let mut acks: Vec<SyncSender<()>> = Vec::new();
            let mut count = 0usize;
            let mut disconnected = false;
            let mut next = Some(first);

            while let Some(msg) = next.take() {
                match msg {
                    WriterMsg::Line(line) => {
                        if !checked {
                            self.validate_open_handle();
                            checked = true;
                        }
                        self.write_line(&line);
                        dirty = true;
                    }
                    WriterMsg::Flush(ack) => {
                        acks.push(ack);
                        break;
                    }
                }
                count += 1;
                if count >= MAX_BATCH_SIZE {
                    break;
                }
                match rx.try_recv() {
                    Ok(m) => next = Some(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }

            if dirty || !acks.is_empty() {
                self.flush();
            }
            for ack in acks {
                let _ = ack.send(());
            }
            if disconnected {
                break;
            }
        }
        self.flush();
    }
}

/// Thread-safe append-only JSONL logger shared across CLI commands and MCP calls.
///
/// Entries are serialized on the calling thread and handed off over a bounded
/// channel to a dedicated background writer thread so callers never block on
/// filesystem I/O.
#[derive(Debug)]
pub struct RequestLogger {
    path: PathBuf,
    source: LogSource,
    content_mode: LogContentMode,
    max_chars: usize,
    quiet: bool,
    tx: Option<SyncSender<WriterMsg>>,
    worker: Option<JoinHandle<()>>,
    warned: Arc<AtomicBool>,
}

impl RequestLogger {
    pub fn new(
        path: PathBuf,
        source: LogSource,
        content_mode: LogContentMode,
        max_chars: usize,
        quiet: bool,
    ) -> Self {
        Self::with_capacity(
            path,
            source,
            content_mode,
            max_chars,
            quiet,
            DEFAULT_CHANNEL_CAPACITY,
        )
    }

    fn with_capacity(
        path: PathBuf,
        source: LogSource,
        content_mode: LogContentMode,
        max_chars: usize,
        quiet: bool,
        capacity: usize,
    ) -> Self {
        let warned = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel(capacity.max(1));
        let writer = LogWriter::new(path.clone(), quiet, Arc::clone(&warned));
        let spawn_res = thread::Builder::new()
            .name("mercury-log-writer".into())
            .spawn(move || writer.run(rx));
        let (tx, worker) = match spawn_res {
            Ok(handle) => (Some(tx), Some(handle)),
            Err(err) => {
                warn_once(
                    &path,
                    quiet,
                    &warned,
                    format_args!("spawning log writer thread: {err}"),
                );
                (None, None)
            }
        };
        Self {
            path,
            source,
            content_mode,
            max_chars,
            quiet,
            tx,
            worker,
            warned,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn source(&self) -> LogSource {
        self.source
    }

    pub fn content_mode(&self) -> LogContentMode {
        self.content_mode
    }

    /// Number of leading characters needed to safely redact secrets and regex
    /// tokens that start before `self.max_chars` in `LogContentMode::Preview`.
    pub fn preview_window_chars(&self, secrets: &[String]) -> usize {
        if self.max_chars == 0 {
            return 0;
        }
        let max_secret_chars = secrets
            .iter()
            .filter(|s| s.len() >= 4)
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0);
        self.max_chars
            .saturating_add(max_secret_chars)
            .saturating_add(256)
    }

    /// Format optional prompt or response text according to `content_mode`,
    /// redacting secrets before any truncation or persistence.
    pub fn capture_text(&self, raw: &str, secrets: &[String]) -> Option<String> {
        match self.content_mode {
            LogContentMode::None => None,
            LogContentMode::Preview => {
                if self.max_chars == 0 {
                    return Some(String::new());
                }
                let window = self.preview_window_chars(secrets);
                let (prefix, input_truncated) = slice_prefix_chars(raw, window);
                let redacted = redact_text(prefix, secrets);
                Some(truncate_chars_with_ellipsis(
                    &redacted,
                    self.max_chars,
                    input_truncated,
                ))
            }
            LogContentMode::Full => Some(redact_text(raw, secrets)),
        }
    }

    /// Enqueue one JSONL record for background writing. Fails open: never runs
    /// filesystem syscalls on the calling thread, never blocks on a full queue,
    /// and prints at most one warning to stderr (unless `--quiet`).
    pub fn record(&self, entry: &LogEntry) {
        let Some(tx) = &self.tx else {
            return;
        };
        let mut line = match serde_json::to_vec(entry) {
            Ok(v) => v,
            Err(err) => {
                warn_once(
                    &self.path,
                    self.quiet,
                    &self.warned,
                    format_args!("serializing log entry: {err}"),
                );
                return;
            }
        };
        line.push(b'\n');
        match tx.try_send(WriterMsg::Line(line)) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                warn_once(
                    &self.path,
                    self.quiet,
                    &self.warned,
                    format_args!("request log queue full; dropping entries"),
                );
            }
            Err(TrySendError::Disconnected(_)) => {
                warn_once(
                    &self.path,
                    self.quiet,
                    &self.warned,
                    format_args!("request log writer disconnected"),
                );
            }
        }
    }

    /// Wait until all previously enqueued entries have been written and flushed
    /// to the OS.
    pub fn flush(&self) {
        let Some(tx) = &self.tx else {
            return;
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if tx.send(WriterMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

impl Drop for RequestLogger {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Redact configured provider API keys, URL credentials, and common secret token patterns.
pub fn redact_text(text: &str, secrets: &[String]) -> String {
    let mut out = Cow::Borrowed(text);
    for secret in secrets {
        if secret.len() >= 4 && out.contains(secret.as_str()) {
            out = Cow::Owned(out.replace(secret.as_str(), "[REDACTED]"));
        }
    }

    static URL_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(?i)https?://[^\s<>"'`]+"#).expect("valid url regex"));
    if let Cow::Owned(replaced) = URL_RE.replace_all(&out, |caps: &regex_lite::Captures<'_>| {
        let matched = caps.get(0).map_or("", |m| m.as_str());
        let trimmed = matched.trim_end_matches(['.', ',', ';', ':', '!', ')', ']', '}']);
        let suffix = &matched[trimmed.len()..];
        format!("{}{}", crate::config::redact_url(trimmed), suffix)
    }) {
        out = Cow::Owned(replaced);
    }

    static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}").expect("valid bearer regex")
    });
    if let Cow::Owned(replaced) = BEARER_RE.replace_all(&out, "${1}[REDACTED]") {
        out = Cow::Owned(replaced);
    }

    static KEY_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(?:sk|rk|pk)-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_-]{12,}\b")
            .expect("valid key prefix regex")
    });
    if let Cow::Owned(replaced) = KEY_PREFIX_RE.replace_all(&out, "[REDACTED]") {
        out = Cow::Owned(replaced);
    }

    static HEADER_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)((?:x-api-key|api[_-]?key)\s*[:=]\s*)[A-Za-z0-9._~+/=-]{8,}")
            .expect("valid header key regex")
    });
    if let Cow::Owned(replaced) = HEADER_KEY_RE.replace_all(&out, "${1}[REDACTED]") {
        out = Cow::Owned(replaced);
    }

    out.into_owned()
}

fn slice_prefix_chars(s: &str, max_chars: usize) -> (&str, bool) {
    if let Some((idx, _)) = s.char_indices().nth(max_chars) {
        (&s[..idx], true)
    } else {
        (s, false)
    }
}

fn truncate_chars_with_ellipsis(s: &str, max_chars: usize, force_ellipsis: bool) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut iter = s.char_indices();
    if let Some((idx, _)) = iter.nth(max_chars) {
        format!("{}…", &s[..idx])
    } else if force_ellipsis {
        format!("{s}…")
    } else {
        s.to_string()
    }
}

/// Current UTC timestamp as ISO-8601 (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn now_utc_iso() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64;
    format_utc_millis(ms)
}

/// Format Unix epoch milliseconds as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn format_utc_millis(epoch_ms: i64) -> String {
    let secs = epoch_ms.div_euclid(1000);
    let millis = epoch_ms.rem_euclid(1000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let minute = (sod % 3600) / 60;
    let second = sod % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Howard Hinnant's civil-from-days algorithm (Gregorian calendar).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Howard Hinnant's days-from-civil algorithm (Gregorian calendar).
fn days_from_civil(year: i64, month: u32, day: u32) -> Option<i64> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    // Validate calendar roundtrip (rejects e.g. Feb 30).
    let (cy, cm, cd) = civil_from_days(days);
    if cy != year || cm != month || cd != day {
        return None;
    }
    Some(days)
}

/// Parse an ISO-8601 UTC timestamp (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SSZ`, or
/// `YYYY-MM-DDTHH:MM:SS.fffZ`) into Unix epoch milliseconds.
pub fn parse_utc_timestamp_ms(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.len() == 10 && s.as_bytes()[4] == b'-' && s.as_bytes()[7] == b'-' {
        let year: i64 = s[0..4].parse().ok()?;
        let month: u32 = s[5..7].parse().ok()?;
        let day: u32 = s[8..10].parse().ok()?;
        let days = days_from_civil(year, month, day)?;
        return Some(days * 86_400 * 1000);
    }
    let body = s.strip_suffix('Z').or_else(|| s.strip_suffix('z'))?;
    let (date, time) = body.split_once('T').or_else(|| body.split_once('t'))?;
    if date.len() != 10 || date.as_bytes()[4] != b'-' || date.as_bytes()[7] != b'-' {
        return None;
    }
    let year: i64 = date[0..4].parse().ok()?;
    let month: u32 = date[5..7].parse().ok()?;
    let day: u32 = date[8..10].parse().ok()?;
    let days = days_from_civil(year, month, day)?;

    let (hms, frac) = match time.split_once('.') {
        Some((h, f)) => (h, Some(f)),
        None => (time, None),
    };
    if hms.len() != 8 || hms.as_bytes()[2] != b':' || hms.as_bytes()[5] != b':' {
        return None;
    }
    let hour: i64 = hms[0..2].parse().ok()?;
    let minute: i64 = hms[3..5].parse().ok()?;
    let second: i64 = hms[6..8].parse().ok()?;
    if !(0..24).contains(&hour) || !(0..60).contains(&minute) || !(0..60).contains(&second) {
        return None;
    }
    let millis: i64 = match frac {
        None => 0,
        Some(f) if !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()) => {
            let mut padded = [b'0'; 3];
            for (i, b) in f.bytes().take(3).enumerate() {
                padded[i] = b;
            }
            std::str::from_utf8(&padded).ok()?.parse().ok()?
        }
        Some(_) => return None,
    };
    let secs = days * 86_400 + hour * 3600 + minute * 60 + second;
    Some(secs * 1000 + millis)
}

/// Parse `--since` into a UTC epoch millisecond cutoff. Accepts relative
/// durations (`30s`, `15m`, `24h`, `7d`, `2w`) or ISO-8601 UTC timestamps.
pub fn parse_since(raw: &str, now_ms: i64) -> Result<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(UsageError::new("--since cannot be empty").into());
    }
    if let Some(ts) = parse_utc_timestamp_ms(trimmed) {
        return Ok(ts);
    }
    if trimmed.len() >= 2 {
        let (num_str, unit) = trimmed.split_at(trimmed.len() - 1);
        if let Ok(n) = num_str.parse::<u64>() {
            let mult_secs: Option<u64> = match unit {
                "s" | "S" => Some(1),
                "m" | "M" => Some(60),
                "h" | "H" => Some(3600),
                "d" | "D" => Some(86_400),
                "w" | "W" => Some(7 * 86_400),
                _ => None,
            };
            if let Some(mult) = mult_secs {
                let dur = Duration::from_secs(n.saturating_mul(mult));
                let delta_ms = i64::try_from(dur.as_millis()).unwrap_or(i64::MAX);
                return Ok(now_ms.saturating_sub(delta_ms));
            }
        }
    }
    Err(UsageError::new(format!(
        "invalid --since `{raw}`: expected a relative duration like 30m, 24h, 7d or an ISO-8601 UTC timestamp"
    ))
    .into())
}

/// Current time as Unix epoch milliseconds.
pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Result of reading a JSONL request log file without mutating it.
#[derive(Debug, Clone, PartialEq)]
pub struct LogReadResult {
    pub entries: Vec<LogEntry>,
    pub exists: bool,
    pub skipped_lines: usize,
}

/// Machine-readable reason why `mercury logs` returned no entries.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EmptyLogReason {
    LoggingDisabled,
    FileMissing,
    EmptyFile,
    NoMatches,
    AllCorrupt,
}

/// Diagnostic context for `mercury logs` and `mercury logs --stats`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogDiagnostics<'a> {
    pub path: &'a Path,
    pub logging_enabled: bool,
    pub exists: bool,
    pub total_entries: usize,
    pub matched_entries: usize,
    pub skipped_lines: usize,
}

impl LogDiagnostics<'_> {
    pub fn empty_reason(&self) -> Option<EmptyLogReason> {
        if self.matched_entries > 0 {
            return None;
        }
        if self.total_entries > 0 {
            Some(EmptyLogReason::NoMatches)
        } else if self.skipped_lines > 0 {
            Some(EmptyLogReason::AllCorrupt)
        } else if !self.logging_enabled {
            Some(EmptyLogReason::LoggingDisabled)
        } else if !self.exists {
            Some(EmptyLogReason::FileMissing)
        } else {
            Some(EmptyLogReason::EmptyFile)
        }
    }

    pub fn format_empty_message(&self) -> String {
        let Some(reason) = self.empty_reason() else {
            return String::new();
        };
        let path = self.path.display();
        match reason {
            EmptyLogReason::NoMatches => format!(
                "no matching log entries (0 of {} matched active filters; widen or remove --provider/--model/--since)\n",
                self.total_entries
            ),
            EmptyLogReason::AllCorrupt => format!(
                "no valid log entries in {path} (skipped {} malformed JSONL line(s); inspect the file or run `mercury logs clear`)\n",
                self.skipped_lines
            ),
            EmptyLogReason::LoggingDisabled => {
                let state = if self.exists {
                    format!("{path} is empty")
                } else {
                    format!("{path} does not exist")
                };
                format!(
                    "no log entries: request logging is disabled and {state} (set [logging] enabled = true or unset MERCURY_NO_LOG/--no-log)\n"
                )
            }
            EmptyLogReason::FileMissing => format!(
                "no log entries: log file does not exist at {path} (run a mercury command to record requests, or check MERCURY_LOG_FILE / [logging].path)\n"
            ),
            EmptyLogReason::EmptyFile => format!(
                "no log entries: log file {path} is empty (run a mercury command to record requests)\n"
            ),
        }
    }
}

/// Read all valid JSONL entries from `path` along with file existence and skipped
/// malformed-line diagnostics. Strictly read-only.
pub fn read_entries_with_diagnostics(path: &Path) -> Result<LogReadResult> {
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(LogReadResult {
                entries: Vec::new(),
                exists: false,
                skipped_lines: 0,
            });
        }
        Err(e) => {
            return Err(e).with_context(|| format!("reading log file {}", path.display()));
        }
    };
    let reader = BufReader::new(file);
    let mut entries = Vec::new();
    let mut skipped_lines = 0;
    for line in reader.lines() {
        let line = line.with_context(|| format!("reading line from {}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<LogEntry>(trimmed) {
            Ok(entry) => entries.push(entry),
            Err(_) => skipped_lines += 1,
        }
    }
    Ok(LogReadResult {
        entries,
        exists: true,
        skipped_lines,
    })
}

/// Read all valid JSONL entries from `path`. Missing file returns an empty vec;
/// malformed lines are skipped so one corrupt line cannot break `mercury logs`.
pub fn read_entries(path: &Path) -> Result<Vec<LogEntry>> {
    Ok(read_entries_with_diagnostics(path)?.entries)
}

#[derive(Debug, Default, Clone)]
pub struct LogFilter<'a> {
    pub provider: Option<&'a str>,
    pub model: Option<&'a str>,
    pub status: Option<LogStatus>,
    pub source: Option<LogSource>,
    pub query: Option<&'a str>,
    pub since_ms: Option<i64>,
    pub limit: Option<usize>,
}

struct QueryMatcher {
    needle_lower: String,
    is_ascii: bool,
    anchor_idx: usize,
    anchor_byte: u8,
}

impl QueryMatcher {
    fn from_filter(filter: &LogFilter<'_>) -> Option<Self> {
        let needle = filter.query.filter(|q| !q.is_empty())?;
        let is_ascii = needle.is_ascii();
        let needle_lower = if is_ascii {
            needle.to_ascii_lowercase()
        } else {
            needle.to_lowercase()
        };
        let (anchor_idx, anchor_byte) = if is_ascii {
            needle_lower
                .as_bytes()
                .iter()
                .copied()
                .enumerate()
                .min_by_key(|&(_, b)| Self::ascii_byte_rank(b))
                .unwrap_or((0, 0))
        } else {
            (0, 0)
        };
        Some(Self {
            needle_lower,
            is_ascii,
            anchor_idx,
            anchor_byte,
        })
    }

    #[inline]
    fn ascii_byte_rank(b: u8) -> u8 {
        match b {
            b' ' => 255,
            b if !b.is_ascii_alphabetic() => 0,
            b'z' | b'q' | b'x' | b'j' => 1,
            b'k' | b'v' | b'b' | b'y' | b'w' | b'g' => 2,
            b'p' | b'f' | b'm' | b'u' | b'c' => 3,
            b'd' | b'l' | b'h' | b'r' => 4,
            _ => 5,
        }
    }

    #[inline]
    fn find_ascii_anchor(hay: &[u8], anchor_byte: u8, fold_case: bool) -> Option<usize> {
        const LO: u64 = 0x0101_0101_0101_0101;
        const HI: u64 = 0x8080_8080_8080_8080;
        const CASE_BIT: u64 = 0x2020_2020_2020_2020;
        let target = u64::from_ne_bytes([anchor_byte; 8]);
        let chunks = hay.chunks_exact(8);
        let rem = chunks.remainder();
        for (ci, chunk) in chunks.enumerate() {
            let word = u64::from_ne_bytes(chunk.try_into().unwrap());
            let diff = (if fold_case { word | CASE_BIT } else { word }) ^ target;
            if (diff.wrapping_sub(LO) & !diff & HI) != 0 {
                if let Some(j) = chunk
                    .iter()
                    .position(|&b| (if fold_case { b | 0x20 } else { b }) == anchor_byte)
                {
                    return Some(ci * 8 + j);
                }
            }
        }
        rem.iter()
            .position(|&b| (if fold_case { b | 0x20 } else { b }) == anchor_byte)
            .map(|j| hay.len() - rem.len() + j)
    }

    #[inline]
    fn matches_str(&self, field: &str) -> bool {
        if self.is_ascii && field.is_ascii() {
            let needle = self.needle_lower.as_bytes();
            let hay = field.as_bytes();
            if needle.len() > hay.len() {
                return false;
            }
            let anchor = self.anchor_idx;
            let anchor_byte = self.anchor_byte;
            let fold_case = anchor_byte.is_ascii_alphabetic();
            let end = hay.len() - needle.len() + anchor;
            let mut pos = anchor;
            while pos <= end {
                let Some(rel) = Self::find_ascii_anchor(&hay[pos..=end], anchor_byte, fold_case)
                else {
                    return false;
                };
                let start = pos + rel - anchor;
                if hay[start..start + needle.len()].eq_ignore_ascii_case(needle) {
                    return true;
                }
                pos += rel + 1;
            }
            false
        } else {
            field.to_lowercase().contains(&self.needle_lower)
        }
    }

    #[inline]
    fn matches_fields(&self, fields: [Option<&str>; 4]) -> bool {
        fields.into_iter().flatten().any(|f| self.matches_str(f))
    }
}

impl LogFilter<'_> {
    fn has_header_filter(&self) -> bool {
        self.since_ms.is_some()
            || self.provider.is_some_and(|p| p != "auto")
            || self.model.is_some()
            || self.status.is_some()
            || self.source.is_some()
    }

    fn matches_header(
        &self,
        provider: &str,
        model: &str,
        status: LogStatus,
        source: LogSource,
        timestamp: &str,
    ) -> bool {
        let parsed_ts = if self.since_ms.is_some() {
            parse_utc_timestamp_ms(timestamp)
        } else {
            None
        };
        self.matches_header_with_parsed_ts(provider, model, status, source, parsed_ts)
    }

    fn matches_header_with_parsed_ts(
        &self,
        provider: &str,
        model: &str,
        status: LogStatus,
        source: LogSource,
        parsed_ts: Option<i64>,
    ) -> bool {
        if let Some(p) = self.provider.filter(|p| *p != "auto") {
            if provider != p {
                return false;
            }
        }
        if let Some(m) = self.model {
            if model != m {
                return false;
            }
        }
        if let Some(st) = self.status {
            if status != st {
                return false;
            }
        }
        if let Some(src) = self.source {
            if source != src {
                return false;
            }
        }
        if let Some(cutoff) = self.since_ms {
            let Some(ts) = parsed_ts else {
                return false;
            };
            if ts < cutoff {
                return false;
            }
        }
        true
    }

    fn matches_entry_with_matcher(&self, entry: &LogEntry, matcher: Option<&QueryMatcher>) -> bool {
        self.matches_header(
            &entry.provider,
            &entry.model,
            entry.status,
            entry.source,
            &entry.timestamp,
        ) && matcher.is_none_or(|m| {
            m.matches_fields([
                entry.error_code.as_deref(),
                entry.error.as_deref(),
                entry.prompt.as_deref(),
                entry.response.as_deref(),
            ])
        })
    }

    fn matches_stats_row(&self, row: &StatsRow) -> bool {
        self.matches_header(
            &row.provider,
            &row.model,
            row.status,
            row.source,
            &row.timestamp,
        )
    }

    fn matches_stats_query_record(
        &self,
        row: &StatsQueryRecord<'_>,
        matcher: &QueryMatcher,
    ) -> bool {
        self.matches_header(
            row.provider.as_ref(),
            row.model.as_ref(),
            row.status,
            row.source,
            row.timestamp.as_ref(),
        ) && matcher.matches_fields([
            row.error_code.as_deref(),
            row.error.as_deref(),
            row.prompt.as_deref(),
            row.response.as_deref(),
        ])
    }
}

/// Filter entries by provider, model, status, source, text query, and timestamp cutoff,
/// then take the most recent `limit` entries (preserving chronological order).
pub fn filter_entries(entries: Vec<LogEntry>, filter: &LogFilter<'_>) -> Vec<LogEntry> {
    let matcher = QueryMatcher::from_filter(filter);
    let mut matched: Vec<LogEntry> = entries
        .into_iter()
        .filter(|e| filter.matches_entry_with_matcher(e, matcher.as_ref()))
        .collect();

    if let Some(limit) = filter.limit {
        if matched.len() > limit {
            let start = matched.len() - limit;
            matched.drain(..start);
        }
    }
    matched
}

/// Lightweight projection of [`LogEntry`] for `--stats` queries.
/// Includes `source` and `diffusion` to preserve exact malformed-line rejection
/// while letting serde skip `prompt`, `response`, `error`, and `finish_reason`
/// without heap allocation.
#[derive(Debug, Deserialize)]
struct StatsRow {
    timestamp: String,
    #[allow(dead_code)]
    source: LogSource,
    provider: String,
    model: String,
    #[allow(dead_code)]
    diffusion: bool,
    latency_ms: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    #[serde(default)]
    cost_usd: Option<f64>,
    #[serde(default)]
    fell_back_from: Vec<String>,
    #[serde(default)]
    cached: bool,
    status: LogStatus,
}

fn deserialize_opt_cow_str<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Cow<'de, str>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    struct BorrowedCow<'a>(#[serde(borrow)] Cow<'a, str>);
    Option::<BorrowedCow<'de>>::deserialize(deserializer).map(|opt| opt.map(|b| b.0))
}

/// Borrowed projection of [`LogEntry`] for `--stats --query` scans.
/// Borrows unescaped string fields directly from the line buffer while preserving
/// exact required-field validation and optional payload matching.
#[derive(Debug, Deserialize)]
struct StatsQueryRecord<'a> {
    #[serde(borrow)]
    timestamp: Cow<'a, str>,
    source: LogSource,
    #[serde(borrow)]
    provider: Cow<'a, str>,
    #[serde(borrow)]
    model: Cow<'a, str>,
    #[allow(dead_code)]
    diffusion: bool,
    latency_ms: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    #[serde(default)]
    cost_usd: Option<f64>,
    #[serde(default, borrow)]
    fell_back_from: Vec<Cow<'a, str>>,
    #[serde(default)]
    cached: bool,
    status: LogStatus,
    #[serde(default, borrow, deserialize_with = "deserialize_opt_cow_str")]
    error: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_opt_cow_str")]
    error_code: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_opt_cow_str")]
    prompt: Option<Cow<'a, str>>,
    #[serde(default, borrow, deserialize_with = "deserialize_opt_cow_str")]
    response: Option<Cow<'a, str>>,
}

struct CompactStatsRow {
    provider: String,
    status: LogStatus,
    fell_back: bool,
    cached: bool,
    prompt_tokens: u64,
    completion_tokens: u64,
    cost_usd: Option<f64>,
    latency_ms: u64,
}

impl StatsQueryRecord<'_> {
    fn to_compact(&self) -> CompactStatsRow {
        CompactStatsRow {
            provider: self.provider.as_ref().to_owned(),
            status: self.status,
            fell_back: !self.fell_back_from.is_empty(),
            cached: self.cached,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cost_usd: self.cost_usd,
            latency_ms: self.latency_ms,
        }
    }
}

struct StatsSample<'a> {
    provider: &'a str,
    status: LogStatus,
    fell_back: bool,
    cached: bool,
    prompt_tokens: u64,
    completion_tokens: u64,
    cost_usd: Option<f64>,
    latency_ms: u64,
}

#[derive(Default)]
struct StatsAcc {
    calls: u64,
    ok: u64,
    errors: u64,
    fallbacks: u64,
    cache_hits: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    cost_usd: f64,
    latency_sum: u64,
}

impl StatsAcc {
    fn add(&mut self, s: &StatsSample<'_>) {
        if s.cached {
            self.cache_hits += 1;
            return;
        }
        self.calls += 1;
        match s.status {
            LogStatus::Ok => self.ok += 1,
            LogStatus::Error => self.errors += 1,
        }
        if s.fell_back {
            self.fallbacks += 1;
        }
        self.prompt_tokens += s.prompt_tokens;
        self.completion_tokens += s.completion_tokens;
        if let Some(c) = s.cost_usd {
            if c.is_finite() && c > 0.0 {
                self.cost_usd += c;
            }
        }
        self.latency_sum = self.latency_sum.saturating_add(s.latency_ms);
    }

    fn finish(self) -> AggregateStats {
        let avg_latency_ms = self.latency_sum.checked_div(self.calls).unwrap_or(0);
        AggregateStats {
            calls: self.calls,
            ok: self.ok,
            errors: self.errors,
            fallbacks: self.fallbacks,
            cache_hits: self.cache_hits,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cost_usd: self.cost_usd,
            avg_latency_ms,
        }
    }
}

#[derive(Default)]
struct StatsCollector {
    total: StatsAcc,
    by_provider: BTreeMap<String, StatsAcc>,
}

impl StatsCollector {
    fn add(&mut self, s: StatsSample<'_>) {
        self.total.add(&s);
        if let Some(acc) = self.by_provider.get_mut(s.provider) {
            acc.add(&s);
        } else {
            let mut acc = StatsAcc::default();
            acc.add(&s);
            self.by_provider.insert(s.provider.to_string(), acc);
        }
    }

    fn add_row(&mut self, r: &StatsRow) {
        self.add(StatsSample {
            provider: &r.provider,
            status: r.status,
            fell_back: !r.fell_back_from.is_empty(),
            cached: r.cached,
            prompt_tokens: r.prompt_tokens,
            completion_tokens: r.completion_tokens,
            cost_usd: r.cost_usd,
            latency_ms: r.latency_ms,
        });
    }

    fn add_query_record(&mut self, r: &StatsQueryRecord<'_>) {
        self.add(StatsSample {
            provider: r.provider.as_ref(),
            status: r.status,
            fell_back: !r.fell_back_from.is_empty(),
            cached: r.cached,
            prompt_tokens: r.prompt_tokens,
            completion_tokens: r.completion_tokens,
            cost_usd: r.cost_usd,
            latency_ms: r.latency_ms,
        });
    }

    fn add_compact(&mut self, r: &CompactStatsRow) {
        self.add(StatsSample {
            provider: &r.provider,
            status: r.status,
            fell_back: r.fell_back,
            cached: r.cached,
            prompt_tokens: r.prompt_tokens,
            completion_tokens: r.completion_tokens,
            cost_usd: r.cost_usd,
            latency_ms: r.latency_ms,
        });
    }

    fn add_entry(&mut self, e: &LogEntry) {
        self.add(StatsSample {
            provider: &e.provider,
            status: e.status,
            fell_back: !e.fell_back_from.is_empty(),
            cached: e.cached,
            prompt_tokens: e.prompt_tokens,
            completion_tokens: e.completion_tokens,
            cost_usd: e.cost_usd,
            latency_ms: e.latency_ms,
        });
    }

    fn finish(self) -> LogStatsReport {
        let providers = self
            .by_provider
            .into_iter()
            .map(|(provider, acc)| ProviderStats {
                provider,
                stats: acc.finish(),
            })
            .collect();
        LogStatsReport {
            total: self.total.finish(),
            providers,
        }
    }
}

fn open_log_file_optional(path: &Path) -> Result<Option<fs::File>> {
    match fs::File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading log file {}", path.display())),
    }
}

fn for_each_line_forward<R: Read>(
    reader: R,
    path: &Path,
    mut on_line: impl FnMut(&str),
) -> Result<()> {
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .with_context(|| format!("reading line from {}", path.display()))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            on_line(trimmed);
        }
    }
    Ok(())
}

fn scan_forward_matching_with_parser<R, T, P, F, S>(
    reader: R,
    path: &Path,
    mut parse: P,
    mut matches: F,
    mut on_match: S,
) -> Result<ScanCounts>
where
    R: Read,
    P: FnMut(&str) -> serde_json::Result<T>,
    F: FnMut(&T) -> bool,
    S: FnMut(T),
{
    let mut scan = ScanCounts::default();
    for_each_line_forward(reader, path, |trimmed| match parse(trimmed) {
        Ok(item) => {
            scan.valid_entries += 1;
            if matches(&item) {
                on_match(item);
            }
        }
        Err(_) => {
            scan.skipped_lines += 1;
        }
    })?;
    Ok(scan)
}

fn scan_forward_matching<R, T, F, S>(
    reader: R,
    path: &Path,
    matches: F,
    on_match: S,
) -> Result<ScanCounts>
where
    R: Read,
    T: serde::de::DeserializeOwned,
    F: FnMut(&T) -> bool,
    S: FnMut(T),
{
    scan_forward_matching_with_parser(
        reader,
        path,
        |trimmed| serde_json::from_str::<T>(trimmed),
        matches,
        on_match,
    )
}

/// Read lines backward from `file_len` in 64 KiB chunks.
/// `on_line` returns `Ok(true)` to continue scanning earlier lines or `Ok(false)` to stop.
fn for_each_line_reverse<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    mut on_line: impl FnMut(&[u8]) -> Result<bool>,
) -> Result<()> {
    let mut pos = file_len;
    let mut buf = vec![0u8; TAIL_CHUNK_SIZE];
    // Holds partial leading bytes of a line spanning chunk boundaries, stored in reverse order
    // so prepending earlier chunks is O(chunk_len) instead of quadratic for huge lines.
    let mut carry_rev: Vec<u8> = Vec::new();

    while pos > 0 {
        let chunk_len = usize::try_from(pos.min(TAIL_CHUNK_SIZE as u64)).unwrap_or(TAIL_CHUNK_SIZE);
        pos -= chunk_len as u64;
        reader
            .seek(SeekFrom::Start(pos))
            .with_context(|| format!("seeking log file {}", path.display()))?;
        reader
            .read_exact(&mut buf[..chunk_len])
            .with_context(|| format!("reading log file {}", path.display()))?;

        let mut end = chunk_len;
        let mut saw_newline = false;
        while let Some(nl) = buf[..end].iter().rposition(|&b| b == b'\n') {
            let segment = &buf[nl + 1..end];
            if !saw_newline {
                saw_newline = true;
                if carry_rev.is_empty() {
                    if !on_line(segment)? {
                        return Ok(());
                    }
                } else {
                    carry_rev.extend(segment.iter().rev());
                    carry_rev.reverse();
                    let keep_going = on_line(&carry_rev)?;
                    carry_rev.clear();
                    if !keep_going {
                        return Ok(());
                    }
                }
            } else if !on_line(segment)? {
                return Ok(());
            }
            end = nl;
        }
        carry_rev.extend(buf[..end].iter().rev());
    }

    if !carry_rev.is_empty() {
        carry_rev.reverse();
        let _ = on_line(&carry_rev)?;
    }
    Ok(())
}

/// Lightweight borrowed header used to pre-filter lines during reverse scans
/// before deserializing full [`LogEntry`] payloads.
#[derive(Deserialize)]
struct LogLineHeader<'a> {
    #[serde(borrow)]
    timestamp: Cow<'a, str>,
    #[serde(borrow)]
    provider: Cow<'a, str>,
    #[serde(borrow)]
    model: Cow<'a, str>,
    source: LogSource,
    status: LogStatus,
}

#[cfg(test)]
thread_local! {
    static TEST_STATS_ROW_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_STATS_QUERY_RECORD_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_HEADER_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn parse_log_line_header(trimmed: &str) -> serde_json::Result<LogLineHeader<'_>> {
    #[cfg(test)]
    TEST_HEADER_PARSES.with(|c| c.set(c.get() + 1));
    serde_json::from_str::<LogLineHeader<'_>>(trimmed)
}

#[inline]
fn parse_stats_row(trimmed: &str) -> serde_json::Result<StatsRow> {
    #[cfg(test)]
    TEST_STATS_ROW_PARSES.with(|c| c.set(c.get() + 1));
    serde_json::from_str::<StatsRow>(trimmed)
}

#[inline]
fn parse_stats_query_record(trimmed: &str) -> serde_json::Result<StatsQueryRecord<'_>> {
    #[cfg(test)]
    TEST_STATS_QUERY_RECORD_PARSES.with(|c| c.set(c.get() + 1));
    serde_json::from_str::<StatsQueryRecord<'_>>(trimmed)
}

/// Result of querying a JSONL request log file along with scan diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct LogQueryResult<T> {
    pub data: T,
    pub exists: bool,
    pub total_entries: usize,
    pub skipped_lines: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct ScanCounts {
    valid_entries: usize,
    skipped_lines: usize,
}

impl<T> LogQueryResult<T> {
    fn missing(data: T) -> Self {
        Self {
            data,
            exists: false,
            total_entries: 0,
            skipped_lines: 0,
        }
    }

    fn from_scan(data: T, scan: ScanCounts) -> Self {
        Self {
            data,
            exists: true,
            total_entries: scan.valid_entries,
            skipped_lines: scan.skipped_lines,
        }
    }
}

#[cfg(test)]
fn read_reverse_matching_seekable<R, T>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    filter: &LogFilter<'_>,
) -> Result<Vec<T>>
where
    R: Read + Seek,
    T: serde::de::DeserializeOwned,
{
    Ok(
        read_reverse_matching_seekable_with_counts(reader, file_len, path, filter, None, |_| true)?
            .0,
    )
}

struct HeaderFields<'a> {
    timestamp: &'a str,
    provider: &'a str,
    model: &'a str,
    status: LogStatus,
    source: LogSource,
}

enum HeaderDecision {
    Match,
    Skip,
    Stop,
}

struct ReverseHeaderMatcher<'a, 'b> {
    filter: &'a LogFilter<'b>,
    stop_cutoff: Option<i64>,
    consecutive_old: usize,
}

impl<'a, 'b> ReverseHeaderMatcher<'a, 'b> {
    fn new(filter: &'a LogFilter<'b>) -> Self {
        Self {
            filter,
            stop_cutoff: filter
                .since_ms
                .map(|ms| ms.saturating_sub(OUT_OF_ORDER_GRACE_MS)),
            consecutive_old: 0,
        }
    }

    fn evaluate(&mut self, fields: HeaderFields<'_>) -> HeaderDecision {
        let parsed_ts = if self.filter.since_ms.is_some() {
            parse_utc_timestamp_ms(fields.timestamp)
        } else {
            None
        };
        if let (Some(stop_ms), Some(ts)) = (self.stop_cutoff, parsed_ts) {
            if ts < stop_ms {
                self.consecutive_old += 1;
                if self.consecutive_old >= CONSECUTIVE_OLD_STOP_THRESHOLD {
                    return HeaderDecision::Stop;
                }
            } else {
                self.consecutive_old = 0;
            }
        }
        if self.filter.matches_header_with_parsed_ts(
            fields.provider,
            fields.model,
            fields.status,
            fields.source,
            parsed_ts,
        ) {
            HeaderDecision::Match
        } else {
            HeaderDecision::Skip
        }
    }
}

enum ReverseLineOutcome {
    Skipped,
    ValidNoMatch,
    ValidMatch,
    ValidStop,
}

fn scan_reverse_seekable<R, F>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    filter: &LogFilter<'_>,
    mut on_line: F,
) -> Result<ScanCounts>
where
    R: Read + Seek,
    F: FnMut(&str, &mut ReverseHeaderMatcher<'_, '_>) -> ReverseLineOutcome,
{
    let mut scan = ScanCounts::default();
    if filter.limit == Some(0) || file_len == 0 {
        return Ok(scan);
    }
    let mut header_matcher = ReverseHeaderMatcher::new(filter);
    let mut matched = 0usize;
    for_each_line_reverse(reader, file_len, path, |line_bytes| {
        let line = std::str::from_utf8(line_bytes)
            .with_context(|| format!("reading line from {}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(true);
        }
        match on_line(trimmed, &mut header_matcher) {
            ReverseLineOutcome::Skipped => {
                scan.skipped_lines += 1;
            }
            ReverseLineOutcome::ValidNoMatch => {
                scan.valid_entries += 1;
            }
            ReverseLineOutcome::ValidMatch => {
                scan.valid_entries += 1;
                matched += 1;
                if let Some(limit) = filter.limit {
                    if matched >= limit {
                        return Ok(false);
                    }
                }
            }
            ReverseLineOutcome::ValidStop => {
                scan.valid_entries += 1;
                return Ok(false);
            }
        }
        Ok(true)
    })?;
    Ok(scan)
}

fn read_reverse_matching_seekable_with_counts<R, T, F>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    filter: &LogFilter<'_>,
    matcher: Option<&QueryMatcher>,
    matches: F,
) -> Result<(Vec<T>, ScanCounts)>
where
    R: Read + Seek,
    T: serde::de::DeserializeOwned,
    F: Fn(&T) -> bool,
{
    let use_header_prefilter = matcher.is_none() && filter.has_header_filter();
    let mut collected = match filter.limit {
        Some(0) => Vec::new(),
        Some(limit) if file_len > 0 => Vec::with_capacity(limit.min(1024)),
        _ => Vec::new(),
    };
    let scan = scan_reverse_seekable(reader, file_len, path, filter, |trimmed, header_matcher| {
        if let Some(m) = matcher {
            let Ok(row) = parse_stats_query_record(trimmed) else {
                return ReverseLineOutcome::Skipped;
            };
            match header_matcher.evaluate(HeaderFields {
                timestamp: row.timestamp.as_ref(),
                provider: row.provider.as_ref(),
                model: row.model.as_ref(),
                status: row.status,
                source: row.source,
            }) {
                HeaderDecision::Stop => return ReverseLineOutcome::ValidStop,
                HeaderDecision::Skip => return ReverseLineOutcome::ValidNoMatch,
                HeaderDecision::Match => {}
            }
            if !m.matches_fields([
                row.error_code.as_deref(),
                row.error.as_deref(),
                row.prompt.as_deref(),
                row.response.as_deref(),
            ]) {
                return ReverseLineOutcome::ValidNoMatch;
            }
        } else if use_header_prefilter {
            let Ok(header) = parse_log_line_header(trimmed) else {
                return ReverseLineOutcome::Skipped;
            };
            match header_matcher.evaluate(HeaderFields {
                timestamp: header.timestamp.as_ref(),
                provider: header.provider.as_ref(),
                model: header.model.as_ref(),
                status: header.status,
                source: header.source,
            }) {
                HeaderDecision::Stop => return ReverseLineOutcome::ValidStop,
                HeaderDecision::Skip => return ReverseLineOutcome::ValidNoMatch,
                HeaderDecision::Match => {}
            }
        }
        match serde_json::from_str::<T>(trimmed) {
            Ok(item) if matches(&item) => {
                collected.push(item);
                ReverseLineOutcome::ValidMatch
            }
            Ok(_) => ReverseLineOutcome::ValidNoMatch,
            Err(_) => ReverseLineOutcome::Skipped,
        }
    })?;
    collected.reverse();
    Ok((collected, scan))
}

#[cfg(test)]
fn read_reverse_stats_seekable_with_counts<R>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    filter: &LogFilter<'_>,
) -> Result<(LogStatsReport, ScanCounts)>
where
    R: Read + Seek,
{
    read_reverse_stats_no_query(reader, file_len, path, filter)
}

fn read_reverse_stats_no_query<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    filter: &LogFilter<'_>,
) -> Result<(LogStatsReport, ScanCounts)> {
    let mut collector = StatsCollector::default();
    let scan = scan_reverse_seekable(reader, file_len, path, filter, |trimmed, header_matcher| {
        let Ok(row) = parse_stats_row(trimmed) else {
            return ReverseLineOutcome::Skipped;
        };
        match header_matcher.evaluate(HeaderFields {
            timestamp: &row.timestamp,
            provider: &row.provider,
            model: &row.model,
            status: row.status,
            source: row.source,
        }) {
            HeaderDecision::Stop => ReverseLineOutcome::ValidStop,
            HeaderDecision::Skip => ReverseLineOutcome::ValidNoMatch,
            HeaderDecision::Match => {
                collector.add_row(&row);
                ReverseLineOutcome::ValidMatch
            }
        }
    })?;
    Ok((collector.finish(), scan))
}

fn read_reverse_stats_with_query<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    filter: &LogFilter<'_>,
    matcher: &QueryMatcher,
) -> Result<(LogStatsReport, ScanCounts)> {
    let mut collector = StatsCollector::default();
    let scan = scan_reverse_seekable(reader, file_len, path, filter, |trimmed, header_matcher| {
        let Ok(row) = parse_stats_query_record(trimmed) else {
            return ReverseLineOutcome::Skipped;
        };
        match header_matcher.evaluate(HeaderFields {
            timestamp: row.timestamp.as_ref(),
            provider: row.provider.as_ref(),
            model: row.model.as_ref(),
            status: row.status,
            source: row.source,
        }) {
            HeaderDecision::Stop => ReverseLineOutcome::ValidStop,
            HeaderDecision::Skip => ReverseLineOutcome::ValidNoMatch,
            HeaderDecision::Match => {
                if matcher.matches_fields([
                    row.error_code.as_deref(),
                    row.error.as_deref(),
                    row.prompt.as_deref(),
                    row.response.as_deref(),
                ]) {
                    collector.add_query_record(&row);
                    ReverseLineOutcome::ValidMatch
                } else {
                    ReverseLineOutcome::ValidNoMatch
                }
            }
        }
    })?;
    Ok((collector.finish(), scan))
}

fn query_reverse_records<T, F>(
    path: &Path,
    filter: &LogFilter<'_>,
    matcher: Option<&QueryMatcher>,
    matches: F,
) -> Result<LogQueryResult<Vec<T>>>
where
    T: serde::de::DeserializeOwned,
    F: Fn(&T) -> bool,
{
    let Some(mut file) = open_log_file_optional(path)? else {
        return Ok(LogQueryResult::missing(Vec::new()));
    };
    if filter.limit == Some(0) {
        return Ok(LogQueryResult::from_scan(Vec::new(), ScanCounts::default()));
    }
    if let Ok(file_len) = file.seek(SeekFrom::End(0)) {
        let (data, scan) = read_reverse_matching_seekable_with_counts(
            &mut file, file_len, path, filter, matcher, &matches,
        )?;
        return Ok(LogQueryResult::from_scan(data, scan));
    }
    // Fallback for non-seekable paths (e.g. FIFOs/streams).
    if let Some(limit) = filter.limit {
        let mut ring: VecDeque<T> = VecDeque::with_capacity(limit.min(1024));
        let scan = scan_forward_matching(file, path, matches, |item| {
            if ring.len() == limit {
                ring.pop_front();
            }
            ring.push_back(item);
        })?;
        return Ok(LogQueryResult::from_scan(ring.into_iter().collect(), scan));
    }
    let mut matched = Vec::new();
    let scan = scan_forward_matching(file, path, matches, |item| matched.push(item))?;
    Ok(LogQueryResult::from_scan(matched, scan))
}

/// Query matching log entries directly from `path` along with file existence
/// and skipped malformed-line diagnostics.
/// When `filter.limit` or `filter.since_ms` is set on a seekable file, reads backward from
/// EOF in 64 KiB chunks and stops early once `limit` entries are collected or timestamps cross
/// the bounded out-of-order grace cutoff, returning matches in chronological order.
pub fn query_entries_with_diagnostics(
    path: &Path,
    filter: &LogFilter<'_>,
) -> Result<LogQueryResult<Vec<LogEntry>>> {
    let matcher = QueryMatcher::from_filter(filter);
    if filter.limit.is_some() || filter.since_ms.is_some() {
        return query_reverse_records(path, filter, matcher.as_ref(), |e: &LogEntry| {
            filter.matches_entry_with_matcher(e, matcher.as_ref())
        });
    }
    let Some(file) = open_log_file_optional(path)? else {
        return Ok(LogQueryResult::missing(Vec::new()));
    };
    let mut entries = Vec::new();
    let scan = scan_forward_matching(
        file,
        path,
        |entry: &LogEntry| filter.matches_entry_with_matcher(entry, matcher.as_ref()),
        |entry| entries.push(entry),
    )?;
    Ok(LogQueryResult::from_scan(entries, scan))
}

/// Query matching log entries directly from `path`.
pub fn query_entries(path: &Path, filter: &LogFilter<'_>) -> Result<Vec<LogEntry>> {
    Ok(query_entries_with_diagnostics(path, filter)?.data)
}

/// Stream and aggregate log statistics directly from `path` without materializing
/// full [`LogEntry`] payloads (`prompt`, `response`, `error`, `finish_reason`),
/// along with file existence and skipped malformed-line diagnostics.
pub fn query_stats_with_diagnostics(
    path: &Path,
    filter: &LogFilter<'_>,
) -> Result<LogQueryResult<LogStatsReport>> {
    let Some(mut file) = open_log_file_optional(path)? else {
        return Ok(LogQueryResult::missing(StatsCollector::default().finish()));
    };
    if filter.limit == Some(0) {
        return Ok(LogQueryResult::from_scan(
            StatsCollector::default().finish(),
            ScanCounts::default(),
        ));
    }
    let matcher = QueryMatcher::from_filter(filter);
    if filter.limit.is_some() || filter.since_ms.is_some() {
        if let Ok(file_len) = file.seek(SeekFrom::End(0)) {
            let (data, scan) = if let Some(m) = matcher.as_ref() {
                read_reverse_stats_with_query(&mut file, file_len, path, filter, m)?
            } else {
                read_reverse_stats_no_query(&mut file, file_len, path, filter)?
            };
            return Ok(LogQueryResult::from_scan(data, scan));
        }
        // Fallback for non-seekable paths (e.g. FIFOs/streams) with a row cap.
        if let Some(limit) = filter.limit {
            let mut collector = StatsCollector::default();
            let scan = if let Some(m) = matcher.as_ref() {
                let mut scan = ScanCounts::default();
                let mut ring: VecDeque<CompactStatsRow> = VecDeque::with_capacity(limit.min(1024));
                for_each_line_forward(file, path, |trimmed| {
                    match parse_stats_query_record(trimmed) {
                        Ok(row) => {
                            scan.valid_entries += 1;
                            if filter.matches_stats_query_record(&row, m) {
                                if ring.len() == limit {
                                    ring.pop_front();
                                }
                                ring.push_back(row.to_compact());
                            }
                        }
                        Err(_) => scan.skipped_lines += 1,
                    }
                })?;
                for row in &ring {
                    collector.add_compact(row);
                }
                scan
            } else {
                let mut ring: VecDeque<StatsRow> = VecDeque::with_capacity(limit.min(1024));
                let scan = scan_forward_matching_with_parser(
                    file,
                    path,
                    parse_stats_row,
                    |row| filter.matches_stats_row(row),
                    |row| {
                        if ring.len() == limit {
                            ring.pop_front();
                        }
                        ring.push_back(row);
                    },
                )?;
                for row in &ring {
                    collector.add_row(row);
                }
                scan
            };
            return Ok(LogQueryResult::from_scan(collector.finish(), scan));
        }
    }
    let mut collector = StatsCollector::default();
    let scan = if let Some(m) = matcher.as_ref() {
        let mut scan = ScanCounts::default();
        for_each_line_forward(file, path, |trimmed| {
            match parse_stats_query_record(trimmed) {
                Ok(row) => {
                    scan.valid_entries += 1;
                    if filter.matches_stats_query_record(&row, m) {
                        collector.add_query_record(&row);
                    }
                }
                Err(_) => scan.skipped_lines += 1,
            }
        })?;
        scan
    } else {
        scan_forward_matching_with_parser(
            file,
            path,
            parse_stats_row,
            |row| filter.matches_stats_row(row),
            |row| collector.add_row(&row),
        )?
    };
    Ok(LogQueryResult::from_scan(collector.finish(), scan))
}

/// Stream and aggregate log statistics directly from `path` without materializing
/// full [`LogEntry`] payloads (`prompt`, `response`, `error`, `finish_reason`).
pub fn query_stats(path: &Path, filter: &LogFilter<'_>) -> Result<LogStatsReport> {
    Ok(query_stats_with_diagnostics(path, filter)?.data)
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct AggregateStats {
    pub calls: u64,
    pub ok: u64,
    pub errors: u64,
    pub fallbacks: u64,
    pub cache_hits: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: f64,
    pub avg_latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProviderStats {
    pub provider: String,
    #[serde(flatten)]
    pub stats: AggregateStats,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct LogStatsReport {
    pub total: AggregateStats,
    pub providers: Vec<ProviderStats>,
}

/// Aggregate call counts, token usage, USD spend, latency, and fallbacks.
pub fn compute_stats(entries: &[LogEntry]) -> LogStatsReport {
    let mut collector = StatsCollector::default();
    for e in entries {
        collector.add_entry(e);
    }
    collector.finish()
}

/// Format log entries as a compact human-readable table, using `diag` for empty states.
pub fn format_entries_with_diagnostics(entries: &[LogEntry], diag: &LogDiagnostics<'_>) -> String {
    if entries.is_empty() {
        return diag.format_empty_message();
    }
    format_entries(entries)
}

/// Format log entries as a compact human-readable table.
pub fn format_entries(entries: &[LogEntry]) -> String {
    if entries.is_empty() {
        return "no log entries\n".to_string();
    }
    let mut out = String::new();
    for e in entries {
        let cost = e
            .cost_usd
            .map(|c| format!("${c:.4}"))
            .unwrap_or_else(|| "cost n/a".into());
        let cached = if e.cached { "  cached" } else { "" };
        let fb = if e.fell_back_from.is_empty() {
            String::new()
        } else {
            format!("  fallback=[{}]", e.fell_back_from.join("→"))
        };
        let err = e
            .error
            .as_deref()
            .map(|msg| format!("  error={msg}"))
            .unwrap_or_default();
        out.push_str(&format!(
            "{}  {:<3}  {:<5}  {}/{}  {}ms  {}in/{}out  {}{}{}{}\n",
            e.timestamp,
            e.source.as_str(),
            e.status.as_str(),
            e.provider,
            e.model,
            e.latency_ms,
            e.prompt_tokens,
            e.completion_tokens,
            cost,
            cached,
            fb,
            err,
        ));
    }
    out
}

/// Format aggregated log statistics as a human-readable summary table, using `diag` for empty states.
pub fn format_stats_with_diagnostics(report: &LogStatsReport, diag: &LogDiagnostics<'_>) -> String {
    if report.total.calls == 0 && report.total.cache_hits == 0 {
        return diag.format_empty_message();
    }
    format_stats(report)
}

/// Format aggregated log statistics as a human-readable summary table.
pub fn format_stats(report: &LogStatsReport) -> String {
    if report.total.calls == 0 && report.total.cache_hits == 0 {
        return "no log entries\n".to_string();
    }
    let mut out = String::new();
    out.push_str(&format!(
        "{:<14} {:>6} {:>6} {:>6} {:>9} {:>7} {:>10} {:>10} {:>10} {:>9}\n",
        "provider",
        "calls",
        "ok",
        "err",
        "fallbacks",
        "cached",
        "in_tok",
        "out_tok",
        "cost_usd",
        "avg_ms"
    ));
    for p in &report.providers {
        let s = &p.stats;
        out.push_str(&format!(
            "{:<14} {:>6} {:>6} {:>6} {:>9} {:>7} {:>10} {:>10} {:>10} {:>9}\n",
            p.provider,
            s.calls,
            s.ok,
            s.errors,
            s.fallbacks,
            s.cache_hits,
            s.prompt_tokens,
            s.completion_tokens,
            format!("${:.4}", s.cost_usd),
            s.avg_latency_ms,
        ));
    }
    let t = &report.total;
    out.push_str(&format!(
        "{:<14} {:>6} {:>6} {:>6} {:>9} {:>7} {:>10} {:>10} {:>10} {:>9}\n",
        "TOTAL",
        t.calls,
        t.ok,
        t.errors,
        t.fallbacks,
        t.cache_hits,
        t.prompt_tokens,
        t.completion_tokens,
        format!("${:.4}", t.cost_usd),
        t.avg_latency_ms,
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(provider: &str, model: &str, ts: &str, ok: bool) -> LogEntry {
        LogEntry {
            timestamp: ts.to_string(),
            source: LogSource::Cli,
            provider: provider.to_string(),
            model: model.to_string(),
            diffusion: true,
            latency_ms: 120,
            prompt_tokens: 100,
            completion_tokens: 50,
            cost_usd: Some(0.0025),
            finish_reason: if ok { Some("stop".into()) } else { None },
            fell_back_from: Vec::new(),
            cached: false,
            status: if ok { LogStatus::Ok } else { LogStatus::Error },
            error: if ok { None } else { Some("timeout".into()) },
            error_code: if ok { None } else { Some("timeout".into()) },
            retryable: if ok { None } else { Some(true) },
            http_status: None,
            retry_after_ms: None,
            prompt: None,
            response: None,
        }
    }

    #[test]
    fn utc_timestamp_roundtrip() {
        let cases = [
            0_i64,
            1_700_000_000_123_i64,
            1_797_603_177_999_i64,
            951_782_400_000_i64, // 2000-02-29T00:00:00.000Z (leap day)
        ];
        for ms in cases {
            let iso = format_utc_millis(ms);
            assert_eq!(parse_utc_timestamp_ms(&iso), Some(ms), "iso={iso}");
        }
        assert_eq!(
            format_utc_millis(951_782_400_000),
            "2000-02-29T00:00:00.000Z"
        );
        assert_eq!(
            parse_utc_timestamp_ms("2026-12-18"),
            parse_utc_timestamp_ms("2026-12-18T00:00:00.000Z")
        );
        assert_eq!(parse_utc_timestamp_ms("2026-02-30T00:00:00Z"), None);
    }

    #[test]
    fn parse_since_relative_and_absolute() {
        let now = parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z").unwrap();
        assert_eq!(
            parse_since("1h", now).unwrap(),
            parse_utc_timestamp_ms("2026-12-18T11:00:00.000Z").unwrap()
        );
        assert_eq!(
            parse_since("30m", now).unwrap(),
            parse_utc_timestamp_ms("2026-12-18T11:30:00.000Z").unwrap()
        );
        assert_eq!(
            parse_since("2d", now).unwrap(),
            parse_utc_timestamp_ms("2026-12-16T12:00:00.000Z").unwrap()
        );
        assert_eq!(
            parse_since("2026-12-18T00:00:00Z", now).unwrap(),
            parse_utc_timestamp_ms("2026-12-18T00:00:00.000Z").unwrap()
        );
        assert!(parse_since("bogus", now).is_err());
    }

    #[test]
    fn redact_text_strips_configured_keys_and_patterns() {
        let secrets = vec!["my-custom-provider-key-9999".to_string()];
        let input = "auth Bearer secret_token_12345678 and sk-or-v1-abcdef1234567890 plus my-custom-provider-key-9999";
        let out = redact_text(input, &secrets);
        assert!(!out.contains("secret_token_12345678"));
        assert!(!out.contains("sk-or-v1-abcdef1234567890"));
        assert!(!out.contains("my-custom-provider-key-9999"));
        assert!(out.contains("Bearer [REDACTED]"));
    }

    #[test]
    fn redact_text_redacts_url_userinfo_and_secret_query_params() {
        let input = "Check base_url `https://alice:pass123@api.example.com/v1?token=tok999&api_key=key888&model=llada`. Also see (http://bob:pw@[::1]:30000/v1?access_token=abc&v=1) and https://example.com/v1?model=ok.";
        let out = redact_text(input, &[]);
        assert!(!out.contains("alice"));
        assert!(!out.contains("pass123"));
        assert!(!out.contains("tok999"));
        assert!(!out.contains("key888"));
        assert!(!out.contains("bob"));
        assert!(!out.contains("pw@"));
        assert!(!out.contains("access_token=abc"));
        assert_eq!(
            out,
            "Check base_url `https://[REDACTED]@api.example.com/v1?token=[REDACTED]&api_key=[REDACTED]&model=llada`. Also see (http://[REDACTED]@[::1]:30000/v1?access_token=[REDACTED]&v=1) and https://example.com/v1?model=ok."
        );
    }

    #[test]
    fn filter_and_stats_aggregate_correctly() {
        let mut e1 = sample_entry("zenmux", "llada", "2026-12-18T10:00:00.000Z", true);
        e1.fell_back_from = vec!["local".into()];
        let e2 = sample_entry("openrouter", "deepseek", "2026-12-18T11:00:00.000Z", false);
        let e3 = sample_entry("zenmux", "llada", "2026-12-18T11:30:00.000Z", true);
        let entries = vec![e1, e2, e3];

        let filtered = filter_entries(
            entries.clone(),
            &LogFilter {
                provider: Some("zenmux"),
                since_ms: parse_utc_timestamp_ms("2026-12-18T10:30:00.000Z"),
                limit: Some(5),
                ..Default::default()
            },
        );
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].timestamp, "2026-12-18T11:30:00.000Z");

        let stats = compute_stats(&entries);
        assert_eq!(stats.total.calls, 3);
        assert_eq!(stats.total.ok, 2);
        assert_eq!(stats.total.errors, 1);
        assert_eq!(stats.total.fallbacks, 1);
        assert_eq!(stats.total.prompt_tokens, 300);
        assert_eq!(stats.total.completion_tokens, 150);
        assert!((stats.total.cost_usd - 0.0075).abs() < 1e-9);
        assert_eq!(stats.providers.len(), 2);
    }

    #[test]
    fn logger_appends_concurrently_and_sets_0600_on_unix() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("logs.jsonl");
        let logger = std::sync::Arc::new(RequestLogger::new(
            path.clone(),
            LogSource::Cli,
            LogContentMode::Preview,
            32,
            true,
        ));

        let mut handles = Vec::new();
        for i in 0..16 {
            let l = std::sync::Arc::clone(&logger);
            handles.push(std::thread::spawn(move || {
                let mut e = sample_entry("stub", "m", "2026-12-18T12:00:00.000Z", true);
                e.latency_ms = i;
                l.record(&e);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        logger.flush();

        let entries = read_entries(&path).unwrap();
        assert_eq!(entries.len(), 16);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn logger_drop_flushes_all_entries_and_unused_logger_is_lazy() {
        let dir = tempfile::tempdir().unwrap();
        let unused_path = dir.path().join("never-created").join("logs.jsonl");
        {
            let _unused = RequestLogger::new(
                unused_path.clone(),
                LogSource::Cli,
                LogContentMode::None,
                0,
                true,
            );
        }
        assert!(
            !unused_path.exists(),
            "unused logger should not create log file"
        );

        let path = dir.path().join("drop-flush").join("logs.jsonl");
        {
            let logger =
                RequestLogger::new(path.clone(), LogSource::Mcp, LogContentMode::None, 0, true);
            for i in 0..32 {
                let mut e = sample_entry("stub", "m", "2026-12-18T12:00:00.000Z", true);
                e.latency_ms = i;
                logger.record(&e);
            }
            // No explicit flush(); Drop must drain and flush all entries.
        }
        let entries = read_entries(&path).unwrap();
        assert_eq!(entries.len(), 32);
    }

    #[test]
    fn logger_recreates_file_after_removal_with_0600_on_unix() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logs.jsonl");
        let logger =
            RequestLogger::new(path.clone(), LogSource::Mcp, LogContentMode::None, 0, true);

        let mut e1 = sample_entry("stub", "m", "2026-12-18T12:00:00.000Z", true);
        e1.latency_ms = 11;
        logger.record(&e1);
        logger.flush();
        assert_eq!(read_entries(&path).unwrap().len(), 1);

        // Simulate `mercury logs clear` unlinking the file while logger is active.
        fs::remove_file(&path).unwrap();
        assert!(!path.exists());

        let mut e2 = sample_entry("stub", "m", "2026-12-18T12:00:01.000Z", true);
        e2.latency_ms = 22;
        logger.record(&e2);
        logger.flush();

        let entries = read_entries(&path).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].latency_ms, 22);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn logger_fails_open_when_path_is_directory() {
        let dir = tempfile::tempdir().unwrap();
        let logger = RequestLogger::new(
            dir.path().to_path_buf(),
            LogSource::Cli,
            LogContentMode::None,
            0,
            true,
        );
        let entry = sample_entry("stub", "m", "2026-12-18T12:00:00.000Z", true);
        // Must not panic or return error.
        logger.record(&entry);
        logger.record(&entry);
        logger.flush();
    }

    #[test]
    fn logger_fails_open_when_channel_saturates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("saturated.jsonl");
        let (tx, _rx) = mpsc::sync_channel(2);
        let warned = Arc::new(AtomicBool::new(false));
        let logger = RequestLogger {
            path,
            source: LogSource::Cli,
            content_mode: LogContentMode::None,
            max_chars: 0,
            quiet: false,
            tx: Some(tx),
            worker: None,
            warned: Arc::clone(&warned),
        };
        let entry = sample_entry("stub", "m", "2026-12-18T12:00:00.000Z", true);
        let started = std::time::Instant::now();
        for _ in 0..10 {
            logger.record(&entry);
        }
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "record() must not block when the bounded channel is saturated"
        );
        assert!(
            warned.load(Ordering::Relaxed),
            "saturating the channel should record a warning once"
        );
    }

    #[test]
    fn capture_text_handles_none_zero_and_full_modes() {
        let secrets = vec!["my-secret-value-1234".to_string()];
        let none_logger = RequestLogger::new(
            PathBuf::from("unused.jsonl"),
            LogSource::Cli,
            LogContentMode::None,
            64,
            true,
        );
        assert_eq!(none_logger.content_mode(), LogContentMode::None);
        assert_eq!(none_logger.capture_text("hello world", &secrets), None);

        let zero_preview = RequestLogger::new(
            PathBuf::from("unused.jsonl"),
            LogSource::Cli,
            LogContentMode::Preview,
            0,
            true,
        );
        assert_eq!(zero_preview.preview_window_chars(&secrets), 0);
        assert_eq!(
            zero_preview.capture_text("my-secret-value-1234", &secrets),
            Some(String::new())
        );

        let full_logger = RequestLogger::new(
            PathBuf::from("unused.jsonl"),
            LogSource::Cli,
            LogContentMode::Full,
            8,
            true,
        );
        let long = format!("prefix {} suffix {}", secrets[0], "x".repeat(1024));
        let full = full_logger.capture_text(&long, &secrets).unwrap();
        assert!(!full.contains(&secrets[0]));
        assert!(full.contains("[REDACTED]"));
        assert_eq!(
            full.len(),
            long.len() - secrets[0].len() + "[REDACTED]".len()
        );
    }

    #[test]
    fn capture_text_preview_redacts_secrets_and_tokens_spanning_cutoff() {
        let secret = "configured-super-secret-token-9876543210".to_string();
        let secrets = vec![secret.clone()];
        let logger = RequestLogger::new(
            PathBuf::from("unused.jsonl"),
            LogSource::Cli,
            LogContentMode::Preview,
            24,
            true,
        );

        // Configured secret starts before max_chars (24) and ends after it.
        let raw_secret = format!("key={} tail {}", secret, "z".repeat(1024));
        let out_secret = logger.capture_text(&raw_secret, &secrets).unwrap();
        assert!(out_secret.starts_with("key=[REDACTED] tail "));
        assert!(!out_secret.contains("configured-super"));
        assert!(out_secret.ends_with('…'));

        // Bearer token spans the max_chars boundary.
        let raw_bearer = format!("auth: Bearer tok_0123456789abcdef {}", "a".repeat(1024));
        let out_bearer = logger.capture_text(&raw_bearer, &[]).unwrap();
        assert!(out_bearer.starts_with("auth: Bearer [REDACTED]"));
        assert!(!out_bearer.contains("tok_0123"));
        assert!(out_bearer.ends_with('…'));

        // sk-or-v1- key prefix spans the max_chars boundary.
        let raw_sk = format!("use sk-or-v1-abcdef1234567890xyz {}", "b".repeat(1024));
        let out_sk = logger.capture_text(&raw_sk, &[]).unwrap();
        assert!(out_sk.starts_with("use [REDACTED] "));
        assert!(!out_sk.contains("sk-or-v1"));
        assert!(out_sk.ends_with('…'));

        // x-api-key header token spans the max_chars boundary.
        let raw_hdr = format!("x-api-key: secret_header_token_9999 {}", "c".repeat(1024));
        let out_hdr = logger.capture_text(&raw_hdr, &[]).unwrap();
        assert!(out_hdr.starts_with("x-api-key: [REDACTED] "));
        assert!(!out_hdr.contains("secret_header"));
        assert!(out_hdr.ends_with('…'));
    }

    #[test]
    fn capture_text_preview_preserves_ellipsis_on_secret_shortening_and_utf8() {
        let long_secret = "S".repeat(120);
        let secrets = vec![long_secret.clone()];
        let logger = RequestLogger::new(
            PathBuf::from("unused.jsonl"),
            LogSource::Cli,
            LogContentMode::Preview,
            40,
            true,
        );
        // Window is 40 + 120 + 256 = 416 chars. Four 120-char secrets exceed the
        // window while redacting the prefix down to <= 40 chars.
        let raw = format!("{long_secret}{long_secret}{long_secret}{long_secret}");
        let out = logger.capture_text(&raw, &secrets).unwrap();
        assert!(!out.contains(&long_secret));
        assert!(out.ends_with('…'));

        // Multi-byte UTF-8 characters crossing both max_chars and window boundaries.
        let utf8_logger = RequestLogger::new(
            PathBuf::from("unused.jsonl"),
            LogSource::Cli,
            LogContentMode::Preview,
            10,
            true,
        );
        let utf8_raw = "🚀é漢".repeat(200);
        let utf8_out = utf8_logger.capture_text(&utf8_raw, &[]).unwrap();
        assert_eq!(utf8_out.chars().count(), 11); // 10 chars + trailing ellipsis
        assert!(utf8_out.ends_with('…'));
    }

    fn write_jsonl_lines(path: &Path, lines: &[&str], eol: &str, trailing_eol: bool) {
        let mut content = lines.join(eol);
        if trailing_eol && !lines.is_empty() {
            content.push_str(eol);
        }
        fs::write(path, content).unwrap();
    }

    fn assert_query_parity(path: &Path, filter: &LogFilter<'_>) {
        let expected_entries = filter_entries(read_entries(path).unwrap(), filter);
        let actual_entries = query_entries(path, filter).unwrap();
        assert_eq!(actual_entries, expected_entries, "query_entries mismatch");

        let expected_stats = compute_stats(&expected_entries);
        let actual_stats = query_stats(path, filter).unwrap();
        assert_eq!(actual_stats, expected_stats, "query_stats mismatch");
    }

    #[test]
    fn query_entries_and_stats_parity_on_empty_missing_and_zero_limit() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist.jsonl");
        let empty = dir.path().join("empty.jsonl");
        fs::write(&empty, b"").unwrap();

        for path in [&missing, &empty] {
            for limit in [None, Some(0), Some(20)] {
                assert_query_parity(
                    path,
                    &LogFilter {
                        limit,
                        ..Default::default()
                    },
                );
            }
        }

        // Non-empty file with limit: Some(0) must return empty without scanning.
        let populated = dir.path().join("populated.jsonl");
        let e = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        let line = serde_json::to_string(&e).unwrap();
        write_jsonl_lines(&populated, &[&line], "\n", true);
        assert_query_parity(
            &populated,
            &LogFilter {
                limit: Some(0),
                ..Default::default()
            },
        );
    }

    #[test]
    fn query_entries_and_stats_parity_on_complex_edge_cases() {
        let dir = tempfile::tempdir().unwrap();

        let mut e1 = sample_entry("zenmux", "llada", "2026-12-18T10:00:00.000Z", true);
        e1.prompt = Some("alpha".into());
        e1.fell_back_from = vec!["local".into()];

        // Out-of-order older timestamp after a newer entry (clock skew / concurrent append).
        let mut e2 = sample_entry("openrouter", "deepseek", "2026-12-18T11:30:00.000Z", false);
        e2.cost_usd = Some(0.0125);
        e2.latency_ms = 450;

        let mut e3 = sample_entry("zenmux", "llada", "2026-12-18T10:45:00.000Z", true);
        // Oversized line (> 64 KiB) with multi-byte UTF-8 characters spanning chunk boundaries.
        let big_utf8 = "日本語🚀éü—".repeat(12_000);
        assert!(big_utf8.len() > TAIL_CHUNK_SIZE * 2);
        e3.prompt = Some(big_utf8.clone());
        e3.response = Some(big_utf8);
        e3.latency_ms = 250;

        let mut e4 = sample_entry("zenmux", "other-model", "2026-12-18T11:15:00.000Z", true);
        e4.cost_usd = None;

        // Invalid timestamp (excluded when since_ms is set, included otherwise).
        let e5 = sample_entry("zenmux", "llada", "not-a-timestamp", true);

        let mut e6 = sample_entry("openrouter", "deepseek", "2026-12-18T11:45:00.000Z", true);
        e6.fell_back_from = vec!["zenmux".into()];

        let s1 = serde_json::to_string(&e1).unwrap();
        let s2 = serde_json::to_string(&e2).unwrap();
        let s3 = serde_json::to_string(&e3).unwrap();
        let s4 = serde_json::to_string(&e4).unwrap();
        let s5 = serde_json::to_string(&e5).unwrap();
        let s6 = serde_json::to_string(&e6).unwrap();

        // Corrupt JSON lines, blank lines, and lines missing required `source` or `diffusion`.
        let missing_source = r#"{"timestamp":"2026-12-18T11:50:00.000Z","provider":"zenmux","model":"llada","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;
        let missing_diffusion = r#"{"timestamp":"2026-12-18T11:51:00.000Z","source":"cli","provider":"zenmux","model":"llada","latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;

        let raw_lines = [
            "",
            s1.as_str(),
            "{not valid json",
            s2.as_str(),
            missing_source,
            s3.as_str(),
            "   ",
            s4.as_str(),
            missing_diffusion,
            s5.as_str(),
            s6.as_str(),
        ];

        for (name, eol, trailing) in [
            ("lf_trailing.jsonl", "\n", true),
            ("crlf_no_trailing.jsonl", "\r\n", false),
        ] {
            let path = dir.path().join(name);
            write_jsonl_lines(&path, &raw_lines, eol, trailing);

            let since_1030 = parse_utc_timestamp_ms("2026-12-18T10:30:00.000Z");
            let filters = [
                LogFilter::default(),
                LogFilter {
                    provider: Some("auto"),
                    limit: Some(3),
                    ..Default::default()
                },
                LogFilter {
                    provider: Some("zenmux"),
                    model: Some("llada"),
                    since_ms: since_1030,
                    limit: Some(2),
                    ..Default::default()
                },
                LogFilter {
                    since_ms: since_1030,
                    limit: Some(4),
                    ..Default::default()
                },
                LogFilter {
                    provider: Some("openrouter"),
                    limit: Some(1),
                    ..Default::default()
                },
            ];
            for filter in &filters {
                assert_query_parity(&path, filter);
            }
        }
    }

    #[test]
    fn query_entries_tail_reads_only_trailing_chunks_on_large_log() {
        struct CountingReader<R> {
            inner: R,
            bytes_read: usize,
        }
        impl<R: Read> Read for CountingReader<R> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = self.inner.read(buf)?;
                self.bytes_read += n;
                Ok(n)
            }
        }
        impl<R: Seek> Seek for CountingReader<R> {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.jsonl");

        // Write invalid UTF-8 at byte 0 followed by ~500 KiB of valid entries (> 7 chunks).
        // A full scan from byte 0 would fail on the invalid UTF-8 line, whereas a tail query
        // for the last 20 entries must stop in the trailing chunks without ever reading byte 0.
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\xff\xfe\xfd\n");
        let payload = "x".repeat(512);
        let total_entries = 800_u64;
        for i in 0..total_entries {
            let mut e = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
            e.latency_ms = i;
            e.prompt = Some(payload.clone());
            serde_json::to_writer(&mut raw, &e).unwrap();
            raw.push(b'\n');
        }
        assert!(raw.len() > TAIL_CHUNK_SIZE * 6);
        fs::write(&path, &raw).unwrap();

        // Confirm read_entries fails at byte 0.
        assert!(read_entries(&path).is_err());

        // Confirm query_entries with limit 20 succeeds and returns the exact last 20 entries.
        let filter = LogFilter {
            limit: Some(20),
            ..Default::default()
        };
        let tail = query_entries(&path, &filter).unwrap();
        assert_eq!(tail.len(), 20);
        let latencies: Vec<u64> = tail.iter().map(|e| e.latency_ms).collect();
        let expected: Vec<u64> = (total_entries - 20..total_entries).collect();
        assert_eq!(latencies, expected);

        // Also measure exact bytes read via CountingReader on the seekable tail reader.
        let file = fs::File::open(&path).unwrap();
        let file_len = file.metadata().unwrap().len();
        let mut counting = CountingReader {
            inner: file,
            bytes_read: 0,
        };
        let tail_counted: Vec<LogEntry> =
            read_reverse_matching_seekable(&mut counting, file_len, &path, &filter).unwrap();
        assert_eq!(tail_counted.len(), 20);
        assert!(
            counting.bytes_read <= TAIL_CHUNK_SIZE * 2,
            "expected tail scan to read at most 2 chunks ({} bytes), read {} of {} bytes",
            TAIL_CHUNK_SIZE * 2,
            counting.bytes_read,
            file_len
        );
    }

    #[test]
    fn query_since_parity_across_grace_window_corrupt_and_oversized_lines() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("since_parity.jsonl");

        // Cutoff is 2026-12-18T12:00:00.000Z; grace window reaches down to 10:00:00.000Z.
        let since_1200 = parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z");

        // Entries older than the grace window before the recent window.
        let mut old_entries = Vec::new();
        for i in 0..12_u64 {
            let mut e = sample_entry(
                "zenmux",
                "llada",
                &format!("2026-12-18T08:{:02}:00.000Z", i),
                true,
            );
            e.latency_ms = 50 + i;
            old_entries.push(serde_json::to_string(&e).unwrap());
        }

        // In-window entry followed by out-of-order entries within the 2-hour grace window,
        // isolated stale entries (< CONSECUTIVE_OLD_STOP_THRESHOLD), invalid timestamps,
        // corrupt JSON, missing required fields, and an oversized multi-byte UTF-8 entry.
        let mut in_window_early =
            sample_entry("openrouter", "deepseek", "2026-12-18T12:05:00.000Z", true);
        in_window_early.cost_usd = Some(0.015);
        in_window_early.latency_ms = 310;

        let mut grace_skew = sample_entry("zenmux", "llada", "2026-12-18T10:15:00.000Z", true);
        grace_skew.latency_ms = 220;

        let stale_isolated = sample_entry("zenmux", "llada", "2026-12-18T07:00:00.000Z", true);

        let invalid_ts = sample_entry("openrouter", "deepseek", "invalid-timestamp", true);

        let mut oversized_in_window =
            sample_entry("zenmux", "llada", "2026-12-18T12:10:00.000Z", true);
        let big_utf8 = "日本語🚀éü—".repeat(12_000);
        assert!(big_utf8.len() > TAIL_CHUNK_SIZE * 2);
        oversized_in_window.prompt = Some(big_utf8.clone());
        oversized_in_window.response = Some(big_utf8);
        oversized_in_window.cost_usd = Some(0.025);

        let mut escaped_model = sample_entry(
            "openrouter",
            "deepseek/r1\"escaped",
            "2026-12-18T12:20:00.000Z",
            false,
        );
        escaped_model.cost_usd = Some(0.005);

        let missing_source = r#"{"timestamp":"2026-12-18T12:25:00.000Z","provider":"openrouter","model":"deepseek","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;
        let missing_diffusion = r#"{"timestamp":"2026-12-18T12:26:00.000Z","source":"cli","provider":"openrouter","model":"deepseek","latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;

        let s_early = serde_json::to_string(&in_window_early).unwrap();
        let s_grace = serde_json::to_string(&grace_skew).unwrap();
        let s_stale = serde_json::to_string(&stale_isolated).unwrap();
        let s_invalid_ts = serde_json::to_string(&invalid_ts).unwrap();
        let s_oversized = serde_json::to_string(&oversized_in_window).unwrap();
        let s_escaped = serde_json::to_string(&escaped_model).unwrap();

        let mut lines: Vec<&str> = old_entries.iter().map(String::as_str).collect();
        lines.extend([
            s_early.as_str(),
            "{corrupt json",
            "",
            s_grace.as_str(),
            s_stale.as_str(),
            s_invalid_ts.as_str(),
            s_oversized.as_str(),
            missing_source,
            missing_diffusion,
            "   ",
            s_escaped.as_str(),
        ]);
        write_jsonl_lines(&path, &lines, "\n", true);

        let filters = [
            LogFilter {
                since_ms: since_1200,
                ..Default::default()
            },
            LogFilter {
                since_ms: since_1200,
                limit: Some(20),
                ..Default::default()
            },
            LogFilter {
                since_ms: since_1200,
                limit: Some(2),
                ..Default::default()
            },
            LogFilter {
                provider: Some("openrouter"),
                since_ms: since_1200,
                ..Default::default()
            },
            LogFilter {
                provider: Some("openrouter"),
                model: Some("deepseek/r1\"escaped"),
                since_ms: since_1200,
                limit: Some(5),
                ..Default::default()
            },
            LogFilter {
                provider: Some("zenmux"),
                model: Some("llada"),
                since_ms: since_1200,
                limit: Some(20),
                ..Default::default()
            },
        ];
        for filter in &filters {
            assert_query_parity(&path, filter);
        }
    }

    #[test]
    fn query_since_reads_only_trailing_chunks_on_large_log() {
        struct CountingReader<R> {
            inner: R,
            bytes_read: usize,
        }
        impl<R: Read> Read for CountingReader<R> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = self.inner.read(buf)?;
                self.bytes_read += n;
                Ok(n)
            }
        }
        impl<R: Seek> Seek for CountingReader<R> {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                self.inner.seek(pos)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large_since.jsonl");

        // Write invalid UTF-8 at byte 0 followed by ~500 KiB of old entries (> 6 chunks)
        // and 5 recent entries. A full scan from byte 0 fails on the invalid UTF-8 line,
        // whereas reverse `--since` scans must stop after crossing the grace threshold.
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\xff\xfe\xfd\n");
        let payload = "x".repeat(512);
        for i in 0..800_u64 {
            let mut e = sample_entry("zenmux", "llada", "2026-12-17T06:00:00.000Z", true);
            e.latency_ms = i;
            e.prompt = Some(payload.clone());
            serde_json::to_writer(&mut raw, &e).unwrap();
            raw.push(b'\n');
        }
        let mut expected_recent = Vec::new();
        for i in 0..5_u64 {
            let mut e = sample_entry(
                if i % 2 == 0 { "openrouter" } else { "zenmux" },
                "llada",
                &format!("2026-12-18T12:{:02}:00.000Z", i),
                true,
            );
            e.latency_ms = 1000 + i;
            e.prompt = Some(payload.clone());
            serde_json::to_writer(&mut raw, &e).unwrap();
            raw.push(b'\n');
            expected_recent.push(e);
        }
        assert!(raw.len() > TAIL_CHUNK_SIZE * 6);
        fs::write(&path, &raw).unwrap();

        // Confirm full forward scan fails at byte 0.
        assert!(read_entries(&path).is_err());

        let since_1130 = parse_utc_timestamp_ms("2026-12-18T11:30:00.000Z");

        // 1) `--stats --since` (`limit: None`) must succeed without reading byte 0.
        let stats_filter = LogFilter {
            since_ms: since_1130,
            ..Default::default()
        };
        let stats = query_stats(&path, &stats_filter).unwrap();
        assert_eq!(stats, compute_stats(&expected_recent));

        let file = fs::File::open(&path).unwrap();
        let file_len = file.metadata().unwrap().len();
        let mut counting_stats = CountingReader {
            inner: file,
            bytes_read: 0,
        };
        let (stats_counted, scan_counts) = read_reverse_stats_seekable_with_counts(
            &mut counting_stats,
            file_len,
            &path,
            &stats_filter,
        )
        .unwrap();
        assert_eq!(stats_counted, compute_stats(&expected_recent));
        assert_eq!(scan_counts.skipped_lines, 0);
        assert_eq!(
            scan_counts.valid_entries,
            5 + CONSECUTIVE_OLD_STOP_THRESHOLD
        );
        assert!(
            counting_stats.bytes_read <= TAIL_CHUNK_SIZE * 2,
            "expected --stats --since to read at most 2 chunks ({} bytes), read {} of {} bytes",
            TAIL_CHUNK_SIZE * 2,
            counting_stats.bytes_read,
            file_len
        );

        // 2) Sparse `--since --limit 20 --provider openrouter` (only 3 matches) must also stop early.
        let sparse_filter = LogFilter {
            provider: Some("openrouter"),
            since_ms: since_1130,
            limit: Some(20),
            ..Default::default()
        };
        let sparse_entries = query_entries(&path, &sparse_filter).unwrap();
        let expected_openrouter: Vec<LogEntry> = expected_recent
            .iter()
            .filter(|e| e.provider == "openrouter")
            .cloned()
            .collect();
        assert_eq!(sparse_entries, expected_openrouter);

        let file2 = fs::File::open(&path).unwrap();
        let mut counting_sparse = CountingReader {
            inner: file2,
            bytes_read: 0,
        };
        let sparse_counted: Vec<LogEntry> =
            read_reverse_matching_seekable(&mut counting_sparse, file_len, &path, &sparse_filter)
                .unwrap();
        assert_eq!(sparse_counted, expected_openrouter);
        assert!(
            counting_sparse.bytes_read <= TAIL_CHUNK_SIZE * 2,
            "expected sparse --since --limit to read at most 2 chunks ({} bytes), read {} of {} bytes",
            TAIL_CHUNK_SIZE * 2,
            counting_sparse.bytes_read,
            file_len
        );
    }

    #[cfg(unix)]
    #[test]
    fn query_entries_and_stats_fallback_on_non_seekable_fifo() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("stream.jsonl");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path in a temporary directory.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");

        let mut expected = Vec::new();
        let mut payload = String::new();
        for i in 0..6_u64 {
            let mut e = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", i % 2 == 0);
            e.latency_ms = 100 + i;
            payload.push_str(&serde_json::to_string(&e).unwrap());
            payload.push('\n');
            expected.push(e);
        }

        let fifo_writer = fifo.clone();
        let writer_payload = payload.clone();
        let writer = std::thread::spawn(move || {
            fs::write(&fifo_writer, writer_payload).unwrap();
        });
        let filter = LogFilter {
            limit: Some(3),
            ..Default::default()
        };
        let got = query_entries(&fifo, &filter).unwrap();
        writer.join().unwrap();
        assert_eq!(got, expected[3..].to_vec());

        let fifo_writer2 = fifo.clone();
        let writer_payload2 = payload.clone();
        let writer2 = std::thread::spawn(move || {
            fs::write(&fifo_writer2, writer_payload2).unwrap();
        });
        let stats = query_stats(&fifo, &filter).unwrap();
        writer2.join().unwrap();
        assert_eq!(stats, compute_stats(&expected[3..]));

        // Also verify `--since` with `limit: None` falls back cleanly on a non-seekable FIFO.
        let since_filter = LogFilter {
            since_ms: parse_utc_timestamp_ms("2026-12-18T11:59:00.000Z"),
            ..Default::default()
        };
        let fifo_writer3 = fifo.clone();
        let writer3 = std::thread::spawn(move || {
            fs::write(&fifo_writer3, payload).unwrap();
        });
        let stats_since = query_stats(&fifo, &since_filter).unwrap();
        writer3.join().unwrap();
        assert_eq!(stats_since, compute_stats(&expected));
    }

    #[test]
    fn query_entries_and_stats_diagnostics_parity_on_missing_zero_limit_and_malformed() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.jsonl");

        for limit in [None, Some(0), Some(5)] {
            let filter = LogFilter {
                provider: None,
                model: None,
                since_ms: None,
                limit,
                ..Default::default()
            };
            let entries_res = query_entries_with_diagnostics(&missing, &filter).unwrap();
            let stats_res = query_stats_with_diagnostics(&missing, &filter).unwrap();
            assert!(!entries_res.exists);
            assert_eq!(entries_res.total_entries, 0);
            assert_eq!(entries_res.skipped_lines, 0);
            assert!(entries_res.data.is_empty());
            assert_eq!(stats_res.exists, entries_res.exists);
            assert_eq!(stats_res.total_entries, entries_res.total_entries);
            assert_eq!(stats_res.skipped_lines, entries_res.skipped_lines);
            assert_eq!(stats_res.data, compute_stats(&entries_res.data));
        }

        let path = dir.path().join("mixed.jsonl");
        let e1 = sample_entry("zenmux", "llada", "2026-12-18T10:00:00.000Z", true);
        let e2 = sample_entry("openrouter", "deepseek", "2026-12-18T11:00:00.000Z", false);
        let e3 = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        let s1 = serde_json::to_string(&e1).unwrap();
        let s2 = serde_json::to_string(&e2).unwrap();
        let s3 = serde_json::to_string(&e3).unwrap();
        let missing_source = r#"{"timestamp":"2026-12-18T12:05:00.000Z","provider":"zenmux","model":"llada","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;
        write_jsonl_lines(
            &path,
            &[
                "",
                s1.as_str(),
                "{malformed json",
                s2.as_str(),
                "   ",
                missing_source,
                s3.as_str(),
            ],
            "\n",
            true,
        );

        // `limit: Some(0)` on an existing file must report `exists: true` with zero counts.
        let zero_limit = LogFilter {
            provider: None,
            model: None,
            since_ms: None,
            limit: Some(0),
            ..Default::default()
        };
        let entries_zero = query_entries_with_diagnostics(&path, &zero_limit).unwrap();
        let stats_zero = query_stats_with_diagnostics(&path, &zero_limit).unwrap();
        assert!(entries_zero.exists);
        assert_eq!(entries_zero.total_entries, 0);
        assert_eq!(entries_zero.skipped_lines, 0);
        assert!(entries_zero.data.is_empty());
        assert_eq!(stats_zero.exists, entries_zero.exists);
        assert_eq!(stats_zero.total_entries, entries_zero.total_entries);
        assert_eq!(stats_zero.skipped_lines, entries_zero.skipped_lines);
        assert_eq!(stats_zero.data, compute_stats(&entries_zero.data));

        // Forward scan (unfiltered and provider-filtered) must count all valid entries
        // regardless of filter match, plus all malformed lines.
        for provider in [None, Some("zenmux"), Some("nonexistent")] {
            let filter = LogFilter {
                provider,
                model: None,
                since_ms: None,
                limit: None,
                ..Default::default()
            };
            let entries_res = query_entries_with_diagnostics(&path, &filter).unwrap();
            let stats_res = query_stats_with_diagnostics(&path, &filter).unwrap();
            assert!(entries_res.exists);
            assert_eq!(entries_res.total_entries, 3);
            assert_eq!(entries_res.skipped_lines, 2);
            assert_eq!(stats_res.exists, entries_res.exists);
            assert_eq!(stats_res.total_entries, entries_res.total_entries);
            assert_eq!(stats_res.skipped_lines, entries_res.skipped_lines);
            assert_eq!(stats_res.data, compute_stats(&entries_res.data));
        }

        // Reverse scan with limit / since_ms must also match diagnostics between entries and stats.
        let since_1030 = parse_utc_timestamp_ms("2026-12-18T10:30:00.000Z");
        for filter in [
            LogFilter {
                provider: Some("zenmux"),
                model: None,
                since_ms: None,
                limit: Some(1),
                ..Default::default()
            },
            LogFilter {
                provider: None,
                model: None,
                since_ms: since_1030,
                limit: None,
                ..Default::default()
            },
        ] {
            let entries_res = query_entries_with_diagnostics(&path, &filter).unwrap();
            let stats_res = query_stats_with_diagnostics(&path, &filter).unwrap();
            assert!(entries_res.exists);
            assert_eq!(stats_res.exists, entries_res.exists);
            assert_eq!(stats_res.total_entries, entries_res.total_entries);
            assert_eq!(stats_res.skipped_lines, entries_res.skipped_lines);
            assert_eq!(stats_res.data, compute_stats(&entries_res.data));
        }
    }

    #[cfg(unix)]
    #[test]
    fn query_entries_and_stats_diagnostics_parity_on_fifo() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("diag_stream.jsonl");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path in a temporary directory.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");

        let e1 = sample_entry("zenmux", "llada", "2026-12-18T10:00:00.000Z", true);
        let e2 = sample_entry("openrouter", "deepseek", "2026-12-18T11:00:00.000Z", false);
        let e3 = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        let e4 = sample_entry("zenmux", "llada", "2026-12-18T12:30:00.000Z", true);
        let payload = [
            serde_json::to_string(&e1).unwrap(),
            "{bad-json".to_string(),
            String::new(),
            serde_json::to_string(&e2).unwrap(),
            serde_json::to_string(&e3).unwrap(),
            "{\"missing_fields\":true}".to_string(),
            serde_json::to_string(&e4).unwrap(),
        ]
        .join("\n")
            + "\n";

        let since_1130 = parse_utc_timestamp_ms("2026-12-18T11:30:00.000Z");
        let filters = [
            // Direct forward scan
            LogFilter {
                provider: Some("zenmux"),
                model: None,
                since_ms: None,
                limit: None,
                ..Default::default()
            },
            // Non-seekable VecDeque ring buffer fallback
            LogFilter {
                provider: Some("zenmux"),
                model: None,
                since_ms: None,
                limit: Some(2),
                ..Default::default()
            },
            // Non-seekable unlimited --since fallback
            LogFilter {
                provider: None,
                model: None,
                since_ms: since_1130,
                limit: None,
                ..Default::default()
            },
        ];

        for filter in &filters {
            let w_path = fifo.clone();
            let w_payload = payload.clone();
            let w1 = std::thread::spawn(move || {
                fs::write(&w_path, w_payload).unwrap();
            });
            let entries_res = query_entries_with_diagnostics(&fifo, filter).unwrap();
            w1.join().unwrap();

            let w_path2 = fifo.clone();
            let w_payload2 = payload.clone();
            let w2 = std::thread::spawn(move || {
                fs::write(&w_path2, w_payload2).unwrap();
            });
            let stats_res = query_stats_with_diagnostics(&fifo, filter).unwrap();
            w2.join().unwrap();

            assert!(entries_res.exists);
            assert_eq!(entries_res.total_entries, 4);
            assert_eq!(entries_res.skipped_lines, 2);
            assert_eq!(stats_res.exists, entries_res.exists);
            assert_eq!(stats_res.total_entries, entries_res.total_entries);
            assert_eq!(stats_res.skipped_lines, entries_res.skipped_lines);
            assert_eq!(stats_res.data, compute_stats(&entries_res.data));
        }
    }

    #[test]
    fn log_entry_deserializes_legacy_lines_and_roundtrips_error_metadata() {
        let legacy = r#"{"timestamp":"2026-12-18T12:00:00.000Z","source":"cli","provider":"zenmux","model":"llada","diffusion":true,"latency_ms":50,"prompt_tokens":0,"completion_tokens":0,"status":"error","error":"HTTP 429"}"#;
        let parsed: LogEntry = serde_json::from_str(legacy).expect("legacy log line parses");
        assert_eq!(parsed.status, LogStatus::Error);
        assert_eq!(parsed.error_code, None);
        assert_eq!(parsed.retryable, None);
        assert_eq!(parsed.http_status, None);
        assert_eq!(parsed.retry_after_ms, None);

        let mut structured = parsed.clone();
        structured.error_code = Some("rate_limited".into());
        structured.retryable = Some(true);
        structured.http_status = Some(429);
        structured.retry_after_ms = Some(1000);
        let serialized = serde_json::to_string(&structured).unwrap();
        let roundtrip: LogEntry = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, structured);
    }

    #[test]
    fn read_entries_with_diagnostics_tracks_existence_and_skipped_lines() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.jsonl");
        let res = read_entries_with_diagnostics(&missing).unwrap();
        assert!(!res.exists);
        assert!(res.entries.is_empty());
        assert_eq!(res.skipped_lines, 0);

        let empty = dir.path().join("empty.jsonl");
        fs::write(&empty, "\n   \n").unwrap();
        let res = read_entries_with_diagnostics(&empty).unwrap();
        assert!(res.exists);
        assert!(res.entries.is_empty());
        assert_eq!(res.skipped_lines, 0);

        let mixed = dir.path().join("mixed.jsonl");
        let valid_line =
            serde_json::to_string(&sample_entry("stub", "m", "2026-12-18T12:00:00.000Z", true))
                .unwrap();
        let raw = format!("not-json\n\n{valid_line}\n{{\"bad\":true}}\n");
        fs::write(&mixed, &raw).unwrap();
        let res = read_entries_with_diagnostics(&mixed).unwrap();
        assert!(res.exists);
        assert_eq!(res.entries.len(), 1);
        assert_eq!(res.skipped_lines, 2);
        // Must remain strictly read-only.
        assert_eq!(fs::read_to_string(&mixed).unwrap(), raw);
    }

    #[test]
    fn log_diagnostics_distinguishes_all_empty_and_non_empty_states() {
        let path = Path::new("/tmp/mercury-logs.jsonl");

        let non_empty = LogDiagnostics {
            path,
            logging_enabled: true,
            exists: true,
            total_entries: 2,
            matched_entries: 1,
            skipped_lines: 0,
        };
        assert_eq!(non_empty.empty_reason(), None);

        let filter_miss = LogDiagnostics {
            path,
            logging_enabled: true,
            exists: true,
            total_entries: 3,
            matched_entries: 0,
            skipped_lines: 0,
        };
        assert_eq!(filter_miss.empty_reason(), Some(EmptyLogReason::NoMatches));
        assert!(filter_miss.format_empty_message().contains("0 of 3"));

        let all_corrupt = LogDiagnostics {
            path,
            logging_enabled: true,
            exists: true,
            total_entries: 0,
            matched_entries: 0,
            skipped_lines: 2,
        };
        assert_eq!(all_corrupt.empty_reason(), Some(EmptyLogReason::AllCorrupt));
        assert!(all_corrupt.format_empty_message().contains("2 malformed"));

        let disabled = LogDiagnostics {
            path,
            logging_enabled: false,
            exists: false,
            total_entries: 0,
            matched_entries: 0,
            skipped_lines: 0,
        };
        assert_eq!(
            disabled.empty_reason(),
            Some(EmptyLogReason::LoggingDisabled)
        );
        assert!(disabled.format_empty_message().contains("disabled"));

        let missing = LogDiagnostics {
            path,
            logging_enabled: true,
            exists: false,
            total_entries: 0,
            matched_entries: 0,
            skipped_lines: 0,
        };
        assert_eq!(missing.empty_reason(), Some(EmptyLogReason::FileMissing));
        assert!(missing.format_empty_message().contains("does not exist"));

        let empty_file = LogDiagnostics {
            path,
            logging_enabled: true,
            exists: true,
            total_entries: 0,
            matched_entries: 0,
            skipped_lines: 0,
        };
        assert_eq!(empty_file.empty_reason(), Some(EmptyLogReason::EmptyFile));
        assert!(empty_file.format_empty_message().contains("is empty"));
    }

    #[test]
    fn query_entries_and_stats_filter_by_status_source_and_query() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("filter_search.jsonl");

        let mut e1 = sample_entry("zenmux", "llada", "2026-12-18T10:00:00.000Z", true);
        e1.source = LogSource::Cli;
        e1.prompt = Some("Write a Rust Fibonacci function".into());
        e1.response = Some("```rust\nfn fib(n: u64) -> u64 { n }\n```".into());

        let mut e2 = sample_entry("openrouter", "deepseek", "2026-12-18T10:05:00.000Z", false);
        e2.source = LogSource::Mcp;
        e2.error = Some("HTTP 429 Too Many Requests".into());
        e2.error_code = Some("rate_limited".into());

        let mut e3 = sample_entry("zenmux", "llada", "2026-12-18T10:10:00.000Z", true);
        e3.source = LogSource::Mcp;
        e3.prompt = Some("Refactor parser".into());
        e3.response = Some("Updated FIBONACCI helper".into());

        let mut e4 = sample_entry("zenmux", "llada", "2026-12-18T10:15:00.000Z", true);
        e4.source = LogSource::Cli;
        e4.prompt = Some("Unrelated prompt".into());
        e4.response = Some("Unrelated response".into());

        let lines: Vec<String> = [&e1, &e2, &e3, &e4]
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect();
        let line_refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        write_jsonl_lines(&path, &line_refs, "\n", true);

        let filters = [
            // Status filtering
            LogFilter {
                status: Some(LogStatus::Error),
                ..Default::default()
            },
            LogFilter {
                status: Some(LogStatus::Ok),
                limit: Some(2),
                ..Default::default()
            },
            // Source filtering
            LogFilter {
                source: Some(LogSource::Mcp),
                ..Default::default()
            },
            LogFilter {
                source: Some(LogSource::Cli),
                status: Some(LogStatus::Ok),
                ..Default::default()
            },
            // Case-insensitive query across prompt & response, with and without limit
            LogFilter {
                query: Some("fibonacci"),
                ..Default::default()
            },
            LogFilter {
                query: Some("FIBONACCI"),
                limit: Some(1),
                ..Default::default()
            },
            // Query matching error and error_code
            LogFilter {
                query: Some("too many"),
                ..Default::default()
            },
            LogFilter {
                query: Some("RATE_LIMITED"),
                limit: Some(5),
                ..Default::default()
            },
            // Combined header + query + since + limit
            LogFilter {
                source: Some(LogSource::Mcp),
                status: Some(LogStatus::Ok),
                query: Some("parser"),
                since_ms: parse_utc_timestamp_ms("2026-12-18T10:00:00.000Z"),
                limit: Some(5),
                ..Default::default()
            },
        ];

        for filter in &filters {
            assert_query_parity(&path, filter);
        }

        // Verify limit applies *after* --query filtering during reverse scan:
        // e4 is newer than e3 and e1, does not match "fibonacci", so limit=1 must return e3.
        let latest_fib = query_entries(
            &path,
            &LogFilter {
                query: Some("fibonacci"),
                limit: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(latest_fib, vec![e3.clone()]);

        // Verify stats with --query aggregates only matching entries.
        let err_stats = query_stats(
            &path,
            &LogFilter {
                query: Some("rate_limited"),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(err_stats.total.calls, 1);
        assert_eq!(err_stats.total.errors, 1);
        assert_eq!(err_stats.providers.len(), 1);
        assert_eq!(err_stats.providers[0].provider, "openrouter");
    }

    #[test]
    fn query_stats_with_diagnostics_tracks_counts_malformed_limit_and_grace_window() {
        let dir = tempfile::tempdir().unwrap();

        // 1) Missing file returns exists: false even when limit or since_ms is set.
        let missing = dir.path().join("missing.jsonl");
        let res_missing = query_stats_with_diagnostics(
            &missing,
            &LogFilter {
                provider: None,
                model: None,
                since_ms: parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z"),
                limit: Some(10),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!res_missing.exists);
        assert_eq!(res_missing.total_entries, 0);
        assert_eq!(res_missing.skipped_lines, 0);
        assert_eq!(res_missing.data.total.calls, 0);

        // 2) Mixed file with old entries, grace-window entries, malformed lines,
        //    and lines missing required `source` or `diffusion` fields.
        let path = dir.path().join("diag.jsonl");
        let mut old_lines = Vec::new();
        for i in 0..(CONSECUTIVE_OLD_STOP_THRESHOLD + 2) {
            let e = sample_entry(
                "zenmux",
                "llada",
                &format!("2026-12-18T08:{:02}:00.000Z", i),
                true,
            );
            old_lines.push(serde_json::to_string(&e).unwrap());
        }
        let in_window_1 = sample_entry("zenmux", "llada", "2026-12-18T12:05:00.000Z", true);
        let grace_entry = sample_entry("openrouter", "deepseek", "2026-12-18T10:30:00.000Z", true);
        let in_window_2 = sample_entry("openrouter", "deepseek", "2026-12-18T12:10:00.000Z", false);
        let missing_source_non_matching = r#"{"timestamp":"2026-12-18T09:00:00.000Z","provider":"other","model":"m","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;
        let missing_diffusion_matching = r#"{"timestamp":"2026-12-18T12:15:00.000Z","source":"cli","provider":"zenmux","model":"llada","latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;

        let s_in1 = serde_json::to_string(&in_window_1).unwrap();
        let s_grace = serde_json::to_string(&grace_entry).unwrap();
        let s_in2 = serde_json::to_string(&in_window_2).unwrap();

        let mut lines: Vec<&str> = old_lines.iter().map(String::as_str).collect();
        lines.extend([
            s_in1.as_str(),
            "{not-json",
            s_grace.as_str(),
            missing_source_non_matching,
            s_in2.as_str(),
            missing_diffusion_matching,
        ]);
        write_jsonl_lines(&path, &lines, "\n", true);

        // limit: Some(0) returns exists: true without scanning.
        let res_zero = query_stats_with_diagnostics(
            &path,
            &LogFilter {
                provider: None,
                model: None,
                since_ms: parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z"),
                limit: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_zero.exists);
        assert_eq!(res_zero.total_entries, 0);
        assert_eq!(res_zero.skipped_lines, 0);
        assert_eq!(res_zero.data.total.calls, 0);

        // --since stops after CONSECUTIVE_OLD_STOP_THRESHOLD old entries and counts
        // all 3 malformed lines (corrupt JSON, missing `source`, missing `diffusion`).
        let since_1200 = parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z");
        let res_since = query_stats_with_diagnostics(
            &path,
            &LogFilter {
                provider: None,
                model: None,
                since_ms: since_1200,
                limit: None,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_since.exists);
        assert_eq!(res_since.skipped_lines, 3);
        assert_eq!(res_since.total_entries, 3 + CONSECUTIVE_OLD_STOP_THRESHOLD);
        assert_eq!(
            res_since.data,
            compute_stats(&[in_window_1.clone(), in_window_2.clone()])
        );

        // --limit 1 stops immediately after the newest matching entry, counting only
        // the malformed trailing line encountered before it.
        let res_limit = query_stats_with_diagnostics(
            &path,
            &LogFilter {
                provider: Some("openrouter"),
                model: None,
                since_ms: since_1200,
                limit: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_limit.exists);
        assert_eq!(res_limit.skipped_lines, 1);
        assert_eq!(res_limit.total_entries, 1);
        assert_eq!(res_limit.data, compute_stats(&[in_window_2]));
    }

    #[test]
    fn query_stats_reverse_parses_each_line_once_without_header_prefilter() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("single_parse.jsonl");

        let e1 = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        let e2 = sample_entry("openrouter", "deepseek", "2026-12-18T12:05:00.000Z", true);
        let e3 = sample_entry("zenmux", "llada", "2026-12-18T12:10:00.000Z", false);
        let s1 = serde_json::to_string(&e1).unwrap();
        let s2 = serde_json::to_string(&e2).unwrap();
        let s3 = serde_json::to_string(&e3).unwrap();
        write_jsonl_lines(&path, &[&s1, "{bad-json", &s2, &s3], "\n", true);

        TEST_STATS_ROW_PARSES.with(|c| c.set(0));
        TEST_HEADER_PARSES.with(|c| c.set(0));

        let res = query_stats_with_diagnostics(
            &path,
            &LogFilter {
                provider: Some("zenmux"),
                model: Some("llada"),
                since_ms: parse_utc_timestamp_ms("2026-12-18T11:00:00.000Z"),
                limit: Some(10),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(res.data.total.calls, 2);
        assert_eq!(res.total_entries, 3);
        assert_eq!(res.skipped_lines, 1);
        assert_eq!(
            TEST_HEADER_PARSES.with(|c| c.get()),
            0,
            "reverse stats scan must not pre-parse LogLineHeader"
        );
        assert_eq!(
            TEST_STATS_ROW_PARSES.with(|c| c.get()),
            4,
            "each non-empty line must be parsed exactly once as StatsRow"
        );
    }

    #[cfg(unix)]
    #[test]
    fn query_stats_with_diagnostics_fifo_handles_limit_since_and_malformed_lines() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("stats_diag.jsonl");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path in a temporary directory.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");

        let e1 = sample_entry("zenmux", "llada", "2026-12-18T11:00:00.000Z", true);
        let e2 = sample_entry("zenmux", "llada", "2026-12-18T12:05:00.000Z", true);
        let e3 = sample_entry("openrouter", "deepseek", "2026-12-18T12:10:00.000Z", false);
        let missing_source = r#"{"timestamp":"2026-12-18T12:06:00.000Z","provider":"zenmux","model":"llada","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok"}"#;
        let payload = format!(
            "{}\n{{corrupt\n{}\n{}\n{}\n",
            serde_json::to_string(&e1).unwrap(),
            serde_json::to_string(&e2).unwrap(),
            missing_source,
            serde_json::to_string(&e3).unwrap(),
        );

        let since_1200 = parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z");

        // 1) Non-seekable FIFO with `--since` and `limit: None` streams forward directly.
        let fifo_w1 = fifo.clone();
        let p1 = payload.clone();
        let w1 = std::thread::spawn(move || fs::write(&fifo_w1, p1).unwrap());
        let res_since = query_stats_with_diagnostics(
            &fifo,
            &LogFilter {
                provider: None,
                model: None,
                since_ms: since_1200,
                limit: None,
                ..Default::default()
            },
        )
        .unwrap();
        w1.join().unwrap();
        assert!(res_since.exists);
        assert_eq!(res_since.total_entries, 3);
        assert_eq!(res_since.skipped_lines, 2);
        assert_eq!(res_since.data, compute_stats(&[e2, e3.clone()]));

        // 2) Non-seekable FIFO with `limit: Some(1)` uses bounded VecDeque.
        let fifo_w2 = fifo.clone();
        let w2 = std::thread::spawn(move || fs::write(&fifo_w2, payload).unwrap());
        let res_limit = query_stats_with_diagnostics(
            &fifo,
            &LogFilter {
                provider: None,
                model: None,
                since_ms: since_1200,
                limit: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        w2.join().unwrap();
        assert!(res_limit.exists);
        assert_eq!(res_limit.total_entries, 3);
        assert_eq!(res_limit.skipped_lines, 2);
        assert_eq!(res_limit.data, compute_stats(&[e3]));
    }

    #[test]
    fn query_stats_query_parity_unicode_escaped_malformed_and_filters() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("query_stats_parity.jsonl");

        // Verify borrowed vs owned deserialization on StatsQueryRecord directly.
        let mut plain_entry = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        plain_entry.prompt = Some("plain ascii prompt".into());
        plain_entry.response = Some("plain ascii response".into());
        let plain_json = serde_json::to_string(&plain_entry).unwrap();
        let plain_rec = parse_stats_query_record(&plain_json).unwrap();
        assert!(matches!(plain_rec.prompt, Some(Cow::Borrowed(_))));
        assert!(matches!(plain_rec.response, Some(Cow::Borrowed(_))));

        let mut esc_entry = sample_entry("zenmux", "llada", "2026-12-18T12:01:00.000Z", true);
        esc_entry.prompt = Some("line1\n\"quoted\"\\path".into());
        esc_entry.response = Some("resp\twith\n\"TIMEOUT\"".into());
        let esc_json = serde_json::to_string(&esc_entry).unwrap();
        let esc_rec = parse_stats_query_record(&esc_json).unwrap();
        assert!(matches!(esc_rec.prompt, Some(Cow::Owned(_))));
        assert!(matches!(esc_rec.response, Some(Cow::Owned(_))));

        // Build a rich corpus covering old entries, Turkish İ, multi-byte UTF-8,
        // escaped JSON payloads, fallbacks, and malformed lines.
        let mut e_old = sample_entry("zenmux", "llada", "2026-12-18T08:00:00.000Z", false);
        e_old.prompt = Some("old timeout entry".into());

        let mut e_turkish = sample_entry("zenmux", "llada", "2026-12-18T12:05:00.000Z", true);
        e_turkish.source = LogSource::Cli;
        e_turkish.prompt = Some("İstanbul gateway check".into());
        e_turkish.response = Some("ÜBER résumé 🚀 日本語".into());
        e_turkish.fell_back_from = vec!["local".into()];
        e_turkish.latency_ms = 210;

        let mut e_escaped =
            sample_entry("openrouter", "deepseek", "2026-12-18T12:10:00.000Z", false);
        e_escaped.source = LogSource::Mcp;
        e_escaped.prompt = Some("line1\n\"quoted\"\\path".into());
        e_escaped.response = Some("resp\twith\n\"TIMEOUT\"".into());
        e_escaped.error = Some("upstream \"timeout\"\nerror".into());
        e_escaped.error_code = Some("ERR_TIMEOUT".into());
        e_escaped.cost_usd = Some(0.0125);
        e_escaped.latency_ms = 430;

        let mut e_ascii_i = sample_entry("zenmux", "llada", "2026-12-18T12:15:00.000Z", true);
        e_ascii_i.source = LogSource::Mcp;
        e_ascii_i.prompt = Some("simple ascii i only".into());
        e_ascii_i.response = Some("ok".into());
        e_ascii_i.latency_ms = 90;

        let mut e_decomposed =
            sample_entry("openrouter", "deepseek", "2026-12-18T12:20:00.000Z", true);
        e_decomposed.source = LogSource::Cli;
        e_decomposed.prompt = Some("decomposed i\u{307}stanbul".into());
        e_decomposed.response = Some("normal response".into());
        e_decomposed.latency_ms = 160;

        let s_old = serde_json::to_string(&e_old).unwrap();
        let s_turkish = serde_json::to_string(&e_turkish).unwrap();
        let s_escaped = serde_json::to_string(&e_escaped).unwrap();
        let s_ascii_i = serde_json::to_string(&e_ascii_i).unwrap();
        let s_decomposed = serde_json::to_string(&e_decomposed).unwrap();
        let missing_source = r#"{"timestamp":"2026-12-18T12:12:00.000Z","provider":"zenmux","model":"llada","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok","prompt":"timeout"}"#;
        let missing_diffusion = r#"{"timestamp":"2026-12-18T12:13:00.000Z","source":"cli","provider":"zenmux","model":"llada","latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok","prompt":"timeout"}"#;

        write_jsonl_lines(
            &path,
            &[
                "",
                s_old.as_str(),
                "{corrupt-json",
                s_turkish.as_str(),
                missing_source,
                s_escaped.as_str(),
                missing_diffusion,
                s_ascii_i.as_str(),
                s_decomposed.as_str(),
            ],
            "\n",
            true,
        );

        let since_1200 = parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z");
        let filters = [
            // ASCII query across forward, reverse --since, reverse --limit, and combined
            LogFilter {
                query: Some("timeout"),
                ..Default::default()
            },
            LogFilter {
                query: Some("TIMEOUT"),
                since_ms: since_1200,
                ..Default::default()
            },
            LogFilter {
                query: Some("timeout"),
                limit: Some(1),
                ..Default::default()
            },
            LogFilter {
                query: Some("timeout"),
                since_ms: since_1200,
                limit: Some(5),
                ..Default::default()
            },
            // Turkish İ: ASCII "i" must match "İ" (lowercases to "i\u{307}")
            LogFilter {
                query: Some("i"),
                since_ms: since_1200,
                ..Default::default()
            },
            // Non-ASCII "İ" matches "İstanbul" and "i\u{307}stanbul", but NOT plain ASCII "i"
            LogFilter {
                query: Some("İ"),
                since_ms: since_1200,
                ..Default::default()
            },
            LogFilter {
                query: Some("İSTANBUL"),
                since_ms: since_1200,
                limit: Some(1),
                ..Default::default()
            },
            // Multi-byte UTF-8 case-folding and CJK/emoji
            LogFilter {
                query: Some("über"),
                since_ms: since_1200,
                ..Default::default()
            },
            LogFilter {
                query: Some("日本語"),
                limit: Some(2),
                ..Default::default()
            },
            // Escaped JSON strings in prompt, response, and error
            LogFilter {
                query: Some("line1\n\"quoted\""),
                since_ms: since_1200,
                ..Default::default()
            },
            LogFilter {
                query: Some("with\n\"timeout\""),
                since_ms: since_1200,
                limit: Some(2),
                ..Default::default()
            },
            LogFilter {
                query: Some("upstream \"timeout\"\nerror"),
                ..Default::default()
            },
            // Combined header + query + since + limit
            LogFilter {
                provider: Some("openrouter"),
                model: Some("deepseek"),
                status: Some(LogStatus::Error),
                source: Some(LogSource::Mcp),
                query: Some("err_timeout"),
                since_ms: since_1200,
                limit: Some(3),
            },
            // Empty query falls back to no-query stats path
            LogFilter {
                query: Some(""),
                since_ms: since_1200,
                ..Default::default()
            },
        ];

        for filter in &filters {
            assert_query_parity(&path, filter);
            let expected = compute_stats(&filter_entries(read_entries(&path).unwrap(), filter));
            let res = query_stats_with_diagnostics(&path, filter).unwrap();
            assert!(res.exists);
            assert_eq!(res.data, expected, "stats parity failed for {filter:?}");
            if filter.limit.is_none() {
                assert_eq!(
                    res.skipped_lines, 3,
                    "expected 3 malformed lines for {filter:?}"
                );
            } else {
                assert!(
                    res.skipped_lines <= 3,
                    "unexpected skipped_lines for {filter:?}"
                );
            }
        }

        // Explicitly confirm Turkish İ does not match plain ASCII "i" entry.
        let turkish_res = query_stats_with_diagnostics(
            &path,
            &LogFilter {
                query: Some("İ"),
                since_ms: since_1200,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(turkish_res.data.total.calls, 2);
    }

    #[test]
    fn query_stats_reverse_with_query_parses_each_line_once_without_header_prefilter() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("single_parse_query.jsonl");

        let mut e1 = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        e1.prompt = Some("request timed out: TIMEOUT".into());
        let mut e2 = sample_entry("openrouter", "deepseek", "2026-12-18T12:05:00.000Z", true);
        e2.prompt = Some("healthy response".into());
        let mut e3 = sample_entry("zenmux", "llada", "2026-12-18T12:10:00.000Z", false);
        e3.error = Some("gateway timeout".into());

        let s1 = serde_json::to_string(&e1).unwrap();
        let s2 = serde_json::to_string(&e2).unwrap();
        let s3 = serde_json::to_string(&e3).unwrap();
        write_jsonl_lines(&path, &[&s1, "{bad-json", &s2, &s3], "\n", true);

        TEST_STATS_ROW_PARSES.with(|c| c.set(0));
        TEST_STATS_QUERY_RECORD_PARSES.with(|c| c.set(0));
        TEST_HEADER_PARSES.with(|c| c.set(0));

        let filter = LogFilter {
            provider: Some("zenmux"),
            model: Some("llada"),
            query: Some("timeout"),
            since_ms: parse_utc_timestamp_ms("2026-12-18T11:00:00.000Z"),
            limit: Some(10),
            ..Default::default()
        };
        let res = query_stats_with_diagnostics(&path, &filter).unwrap();

        assert_eq!(res.data, compute_stats(&[e1, e3]));
        assert_eq!(res.total_entries, 3);
        assert_eq!(res.skipped_lines, 1);
        assert_eq!(
            TEST_HEADER_PARSES.with(|c| c.get()),
            0,
            "reverse --stats --since --query must not pre-parse LogLineHeader"
        );
        assert_eq!(
            TEST_STATS_ROW_PARSES.with(|c| c.get()),
            0,
            "reverse --stats --since --query must use StatsQueryRecord"
        );
        assert_eq!(
            TEST_STATS_QUERY_RECORD_PARSES.with(|c| c.get()),
            4,
            "each non-empty line must be parsed exactly once as StatsQueryRecord"
        );
    }

    #[cfg(unix)]
    #[test]
    fn query_stats_with_query_fifo_handles_limit_since_and_malformed_lines() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("stats_query_fifo.jsonl");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path in a temporary directory.
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");

        let mut e1 = sample_entry("zenmux", "llada", "2026-12-18T11:00:00.000Z", false);
        e1.error = Some("old timeout".into());
        let mut e2 = sample_entry("zenmux", "llada", "2026-12-18T12:05:00.000Z", false);
        e2.prompt = Some("escaped \"TIMEOUT\"\ncheck".into());
        e2.latency_ms = 200;
        let mut e3 = sample_entry("openrouter", "deepseek", "2026-12-18T12:08:00.000Z", true);
        e3.prompt = Some("no match here".into());
        let mut e4 = sample_entry("openrouter", "deepseek", "2026-12-18T12:10:00.000Z", false);
        e4.error_code = Some("gateway_timeout".into());
        e4.fell_back_from = vec!["zenmux".into()];
        e4.latency_ms = 350;

        let missing_source = r#"{"timestamp":"2026-12-18T12:06:00.000Z","provider":"zenmux","model":"llada","diffusion":true,"latency_ms":10,"prompt_tokens":1,"completion_tokens":1,"status":"ok","prompt":"timeout"}"#;
        let payload = format!(
            "{}\n{{corrupt\n{}\n{}\n{}\n{}\n",
            serde_json::to_string(&e1).unwrap(),
            serde_json::to_string(&e2).unwrap(),
            missing_source,
            serde_json::to_string(&e3).unwrap(),
            serde_json::to_string(&e4).unwrap(),
        );

        let since_1200 = parse_utc_timestamp_ms("2026-12-18T12:00:00.000Z");

        // 1) Non-seekable FIFO with `--query` + `--since` and `limit: None` streams directly.
        let fifo_w1 = fifo.clone();
        let p1 = payload.clone();
        let w1 = std::thread::spawn(move || fs::write(&fifo_w1, p1).unwrap());
        let res_since = query_stats_with_diagnostics(
            &fifo,
            &LogFilter {
                query: Some("timeout"),
                since_ms: since_1200,
                limit: None,
                ..Default::default()
            },
        )
        .unwrap();
        w1.join().unwrap();
        assert!(res_since.exists);
        assert_eq!(res_since.total_entries, 4);
        assert_eq!(res_since.skipped_lines, 2);
        assert_eq!(res_since.data, compute_stats(&[e2.clone(), e4.clone()]));

        // 2) Non-seekable FIFO with `--query` + `--since` + `limit: Some(1)` uses bounded VecDeque.
        let fifo_w2 = fifo.clone();
        let p2 = payload.clone();
        let w2 = std::thread::spawn(move || fs::write(&fifo_w2, p2).unwrap());
        let res_limit = query_stats_with_diagnostics(
            &fifo,
            &LogFilter {
                query: Some("timeout"),
                since_ms: since_1200,
                limit: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        w2.join().unwrap();
        assert!(res_limit.exists);
        assert_eq!(res_limit.total_entries, 4);
        assert_eq!(res_limit.skipped_lines, 2);
        assert_eq!(res_limit.data, compute_stats(&[e4.clone()]));

        // 3) Non-seekable FIFO with `--query` only (no limit/since) streams forward directly.
        let fifo_w3 = fifo.clone();
        let w3 = std::thread::spawn(move || fs::write(&fifo_w3, payload).unwrap());
        let res_all = query_stats_with_diagnostics(
            &fifo,
            &LogFilter {
                query: Some("timeout"),
                ..Default::default()
            },
        )
        .unwrap();
        w3.join().unwrap();
        assert!(res_all.exists);
        assert_eq!(res_all.total_entries, 4);
        assert_eq!(res_all.skipped_lines, 2);
        assert_eq!(res_all.data, compute_stats(&[e1, e2, e4]));
    }

    #[test]
    fn cached_log_entries_serialize_conditionally_and_stats_track_cache_hits_separately() {
        let mut live = sample_entry("zenmux", "llada", "2026-12-18T12:00:00.000Z", true);
        live.latency_ms = 240;
        live.prompt_tokens = 150;
        live.completion_tokens = 60;
        live.cost_usd = Some(0.005);

        let live_json = serde_json::to_string(&live).unwrap();
        assert!(
            !live_json.contains("\"cached\""),
            "non-cached LogEntry must omit cached key: {live_json}"
        );

        let mut hit1 = sample_entry("zenmux", "llada", "2026-12-18T12:01:00.000Z", true);
        hit1.cached = true;
        hit1.latency_ms = 0;
        hit1.prompt_tokens = 150;
        hit1.completion_tokens = 60;
        hit1.cost_usd = Some(0.0);

        let mut hit2 = hit1.clone();
        hit2.timestamp = "2026-12-18T12:02:00.000Z".into();

        let hit_json = serde_json::to_string(&hit1).unwrap();
        assert!(
            hit_json.contains("\"cached\":true"),
            "cached LogEntry must include cached:true: {hit_json}"
        );

        // Legacy line without `cached` deserializes cleanly via StatsRow.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logs.jsonl");
        let content = format!(
            "{}\n{}\n{}\n",
            live_json,
            serde_json::to_string(&hit1).unwrap(),
            serde_json::to_string(&hit2).unwrap(),
        );
        fs::write(&path, content).unwrap();

        let report = query_stats(&path, &LogFilter::default()).unwrap();
        assert_eq!(
            report,
            compute_stats(&[live.clone(), hit1.clone(), hit2.clone()])
        );
        assert_eq!(report.total.calls, 1);
        assert_eq!(report.total.ok, 1);
        assert_eq!(report.total.errors, 0);
        assert_eq!(report.total.cache_hits, 2);
        assert_eq!(report.total.prompt_tokens, 150);
        assert_eq!(report.total.completion_tokens, 60);
        assert_eq!(report.total.avg_latency_ms, 240);
        assert!((report.total.cost_usd - 0.005).abs() < 1e-9);

        // `format_entries` appends `cached` only on cached rows.
        let formatted_entries = format_entries(&[live, hit1.clone()]);
        let lines: Vec<&str> = formatted_entries.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(!lines[0].contains("cached"));
        assert!(lines[1].ends_with("  cached"));

        // `format_stats` renders a table even when all entries are cache hits.
        let cache_only = compute_stats(&[hit1, hit2]);
        assert_eq!(cache_only.total.calls, 0);
        assert_eq!(cache_only.total.cache_hits, 2);
        let formatted_stats = format_stats(&cache_only);
        assert!(formatted_stats.contains("cached"));
        assert!(formatted_stats.contains("TOTAL"));
    }
}
