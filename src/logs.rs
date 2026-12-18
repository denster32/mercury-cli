//! Append-only JSONL request log and query/statistics helpers for `mercury logs`.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use regex_lite::Regex;
use serde::{Deserialize, Serialize};

use crate::config::LogContentMode;
use crate::provider::redact_secret;
use crate::UsageError;

/// Default number of entries shown by `mercury logs` when `-n/--limit` is omitted.
pub const DEFAULT_LIMIT: usize = 20;

/// Chunk size used when reading seekable log files backward from EOF.
const TAIL_CHUNK_SIZE: usize = 64 * 1024;

/// Where a logged model request originated.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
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
    pub status: LogStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<String>,
}

/// Thread-safe append-only JSONL logger shared across CLI commands and MCP calls.
#[derive(Debug)]
pub struct RequestLogger {
    path: PathBuf,
    source: LogSource,
    content_mode: LogContentMode,
    max_chars: usize,
    quiet: bool,
    write_lock: Mutex<()>,
    warned: AtomicBool,
}

impl RequestLogger {
    pub fn new(
        path: PathBuf,
        source: LogSource,
        content_mode: LogContentMode,
        max_chars: usize,
        quiet: bool,
    ) -> Self {
        Self {
            path,
            source,
            content_mode,
            max_chars,
            quiet,
            write_lock: Mutex::new(()),
            warned: AtomicBool::new(false),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn source(&self) -> LogSource {
        self.source
    }

    /// Format optional prompt or response text according to `content_mode`,
    /// redacting secrets before any truncation or persistence.
    pub fn capture_text(&self, raw: &str, secrets: &[String]) -> Option<String> {
        match self.content_mode {
            LogContentMode::None => None,
            LogContentMode::Preview => {
                let redacted = redact_text(raw, secrets);
                Some(truncate_chars(&redacted, self.max_chars))
            }
            LogContentMode::Full => Some(redact_text(raw, secrets)),
        }
    }

    /// Append one JSONL record atomically. Fails open: on I/O error, prints at
    /// most one warning to stderr (unless `--quiet`) and never returns an error.
    pub fn record(&self, entry: &LogEntry) {
        if let Err(e) = self.append_entry(entry) {
            if !self.quiet && !self.warned.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "mercury: warning: failed to write request log {}: {e:#}",
                    self.path.display()
                );
            }
        }
    }

    fn append_entry(&self, entry: &LogEntry) -> Result<()> {
        let mut line = serde_json::to_vec(entry).context("serializing log entry")?;
        line.push(b'\n');

        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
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
        let mut file = opts
            .open(&self.path)
            .with_context(|| format!("opening log file {}", self.path.display()))?;
        file.write_all(&line)
            .with_context(|| format!("appending to log file {}", self.path.display()))?;
        Ok(())
    }
}

/// Redact configured provider API keys and common secret token patterns.
pub fn redact_text(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        out = redact_secret(out, Some(secret.as_str()));
    }
    static BEARER_RE: OnceLock<Regex> = OnceLock::new();
    let bearer = BEARER_RE.get_or_init(|| {
        Regex::new(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}").expect("valid bearer regex")
    });
    out = bearer.replace_all(&out, "${1}[REDACTED]").into_owned();

    static KEY_PREFIX_RE: OnceLock<Regex> = OnceLock::new();
    let key_prefix = KEY_PREFIX_RE.get_or_init(|| {
        Regex::new(r"\b(?:sk|rk|pk)-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_-]{12,}\b")
            .expect("valid key prefix regex")
    });
    out = key_prefix.replace_all(&out, "[REDACTED]").into_owned();

    static HEADER_KEY_RE: OnceLock<Regex> = OnceLock::new();
    let header_key = HEADER_KEY_RE.get_or_init(|| {
        Regex::new(r"(?i)((?:x-api-key|api[_-]?key)\s*[:=]\s*)[A-Za-z0-9._~+/=-]{8,}")
            .expect("valid header key regex")
    });
    header_key.replace_all(&out, "${1}[REDACTED]").into_owned()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut iter = s.char_indices();
    if let Some((idx, _)) = iter.nth(max_chars) {
        format!("{}…", &s[..idx])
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

/// Read all valid JSONL entries from `path`. Missing file returns an empty vec;
/// malformed lines are skipped so one corrupt line cannot break `mercury logs`.
pub fn read_entries(path: &Path) -> Result<Vec<LogEntry>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let file =
        fs::File::open(path).with_context(|| format!("reading log file {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut entries = Vec::new();
    for line in reader.lines() {
        let line = line.with_context(|| format!("reading line from {}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<LogEntry>(trimmed) {
            entries.push(entry);
        }
    }
    Ok(entries)
}

#[derive(Debug, Default, Clone)]
pub struct LogFilter<'a> {
    pub provider: Option<&'a str>,
    pub model: Option<&'a str>,
    pub since_ms: Option<i64>,
    pub limit: Option<usize>,
}

impl LogFilter<'_> {
    fn matches(&self, provider: &str, model: &str, timestamp: &str) -> bool {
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
        if let Some(cutoff) = self.since_ms {
            let Some(ts) = parse_utc_timestamp_ms(timestamp) else {
                return false;
            };
            if ts < cutoff {
                return false;
            }
        }
        true
    }
}

/// Filter entries by provider, model, and timestamp cutoff, then take the most
/// recent `limit` entries (preserving chronological order).
pub fn filter_entries(entries: Vec<LogEntry>, filter: &LogFilter<'_>) -> Vec<LogEntry> {
    let mut matched: Vec<LogEntry> = entries
        .into_iter()
        .filter(|e| filter.matches(&e.provider, &e.model, &e.timestamp))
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
    status: LogStatus,
}

struct StatsSample<'a> {
    provider: &'a str,
    status: LogStatus,
    fell_back: bool,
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
    prompt_tokens: u64,
    completion_tokens: u64,
    cost_usd: f64,
    latency_sum: u64,
}

impl StatsAcc {
    fn add(&mut self, s: &StatsSample<'_>) {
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
            prompt_tokens: r.prompt_tokens,
            completion_tokens: r.completion_tokens,
            cost_usd: r.cost_usd,
            latency_ms: r.latency_ms,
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

fn read_tail_matching_seekable<R, T, F>(
    reader: &mut R,
    file_len: u64,
    path: &Path,
    limit: usize,
    matches: F,
) -> Result<Vec<T>>
where
    R: Read + Seek,
    T: serde::de::DeserializeOwned,
    F: Fn(&T) -> bool,
{
    if limit == 0 || file_len == 0 {
        return Ok(Vec::new());
    }
    let mut collected = Vec::with_capacity(limit.min(1024));
    for_each_line_reverse(reader, file_len, path, |line_bytes| {
        let line = std::str::from_utf8(line_bytes)
            .with_context(|| format!("reading line from {}", path.display()))?;
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            if let Ok(item) = serde_json::from_str::<T>(trimmed) {
                if matches(&item) {
                    collected.push(item);
                    if collected.len() >= limit {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    })?;
    collected.reverse();
    Ok(collected)
}

fn query_tail_records<T, F>(path: &Path, limit: usize, matches: F) -> Result<Vec<T>>
where
    T: serde::de::DeserializeOwned,
    F: Fn(&T) -> bool,
{
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(mut file) = open_log_file_optional(path)? else {
        return Ok(Vec::new());
    };
    if let Ok(file_len) = file.seek(SeekFrom::End(0)) {
        return read_tail_matching_seekable(&mut file, file_len, path, limit, matches);
    }
    // Fallback for non-seekable paths (e.g. FIFOs/streams): bounded VecDeque ring buffer.
    let mut ring: VecDeque<T> = VecDeque::with_capacity(limit.min(1024));
    for_each_line_forward(file, path, |trimmed| {
        if let Ok(item) = serde_json::from_str::<T>(trimmed) {
            if matches(&item) {
                if ring.len() == limit {
                    ring.pop_front();
                }
                ring.push_back(item);
            }
        }
    })?;
    Ok(ring.into_iter().collect())
}

/// Query matching log entries directly from `path`.
/// When `filter.limit` is `Some(limit)` on a seekable file, reads backward from EOF in
/// 64 KiB chunks and stops as soon as `limit` matching entries are collected, returning
/// them in chronological order.
pub fn query_entries(path: &Path, filter: &LogFilter<'_>) -> Result<Vec<LogEntry>> {
    if filter.limit == Some(0) {
        return Ok(Vec::new());
    }
    if let Some(limit) = filter.limit {
        return query_tail_records(path, limit, |e: &LogEntry| {
            filter.matches(&e.provider, &e.model, &e.timestamp)
        });
    }
    let Some(file) = open_log_file_optional(path)? else {
        return Ok(Vec::new());
    };
    let mut entries = Vec::new();
    for_each_line_forward(file, path, |trimmed| {
        if let Ok(entry) = serde_json::from_str::<LogEntry>(trimmed) {
            if filter.matches(&entry.provider, &entry.model, &entry.timestamp) {
                entries.push(entry);
            }
        }
    })?;
    Ok(entries)
}

/// Stream and aggregate log statistics directly from `path` without materializing
/// full [`LogEntry`] payloads (`prompt`, `response`, `error`, `finish_reason`).
pub fn query_stats(path: &Path, filter: &LogFilter<'_>) -> Result<LogStatsReport> {
    if filter.limit == Some(0) {
        return Ok(StatsCollector::default().finish());
    }
    if let Some(limit) = filter.limit {
        let rows: Vec<StatsRow> = query_tail_records(path, limit, |r: &StatsRow| {
            filter.matches(&r.provider, &r.model, &r.timestamp)
        })?;
        let mut collector = StatsCollector::default();
        for row in &rows {
            collector.add_row(row);
        }
        return Ok(collector.finish());
    }
    let Some(file) = open_log_file_optional(path)? else {
        return Ok(StatsCollector::default().finish());
    };
    let mut collector = StatsCollector::default();
    for_each_line_forward(file, path, |trimmed| {
        if let Ok(row) = serde_json::from_str::<StatsRow>(trimmed) {
            if filter.matches(&row.provider, &row.model, &row.timestamp) {
                collector.add_row(&row);
            }
        }
    })?;
    Ok(collector.finish())
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct AggregateStats {
    pub calls: u64,
    pub ok: u64,
    pub errors: u64,
    pub fallbacks: u64,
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
        collector.add(StatsSample {
            provider: &e.provider,
            status: e.status,
            fell_back: !e.fell_back_from.is_empty(),
            prompt_tokens: e.prompt_tokens,
            completion_tokens: e.completion_tokens,
            cost_usd: e.cost_usd,
            latency_ms: e.latency_ms,
        });
    }
    collector.finish()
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
            "{}  {:<3}  {:<5}  {}/{}  {}ms  {}in/{}out  {}{}{}\n",
            e.timestamp,
            e.source.as_str(),
            e.status.as_str(),
            e.provider,
            e.model,
            e.latency_ms,
            e.prompt_tokens,
            e.completion_tokens,
            cost,
            fb,
            err,
        ));
    }
    out
}

/// Format aggregated log statistics as a human-readable summary table.
pub fn format_stats(report: &LogStatsReport) -> String {
    if report.total.calls == 0 {
        return "no log entries\n".to_string();
    }
    let mut out = String::new();
    out.push_str(&format!(
        "{:<14} {:>6} {:>6} {:>6} {:>9} {:>10} {:>10} {:>10} {:>9}\n",
        "provider", "calls", "ok", "err", "fallbacks", "in_tok", "out_tok", "cost_usd", "avg_ms"
    ));
    for p in &report.providers {
        let s = &p.stats;
        out.push_str(&format!(
            "{:<14} {:>6} {:>6} {:>6} {:>9} {:>10} {:>10} {:>10} {:>9}\n",
            p.provider,
            s.calls,
            s.ok,
            s.errors,
            s.fallbacks,
            s.prompt_tokens,
            s.completion_tokens,
            format!("${:.4}", s.cost_usd),
            s.avg_latency_ms,
        ));
    }
    let t = &report.total;
    out.push_str(&format!(
        "{:<14} {:>6} {:>6} {:>6} {:>9} {:>10} {:>10} {:>10} {:>9}\n",
        "TOTAL",
        t.calls,
        t.ok,
        t.errors,
        t.fallbacks,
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
            status: if ok { LogStatus::Ok } else { LogStatus::Error },
            error: if ok { None } else { Some("timeout".into()) },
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
                model: None,
                since_ms: parse_utc_timestamp_ms("2026-12-18T10:30:00.000Z"),
                limit: Some(5),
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
                        provider: None,
                        model: None,
                        since_ms: None,
                        limit,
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
                provider: None,
                model: None,
                since_ms: None,
                limit: Some(0),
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
                LogFilter {
                    provider: None,
                    model: None,
                    since_ms: None,
                    limit: None,
                },
                LogFilter {
                    provider: Some("auto"),
                    model: None,
                    since_ms: None,
                    limit: Some(3),
                },
                LogFilter {
                    provider: Some("zenmux"),
                    model: Some("llada"),
                    since_ms: since_1030,
                    limit: Some(2),
                },
                LogFilter {
                    provider: None,
                    model: None,
                    since_ms: since_1030,
                    limit: Some(4),
                },
                LogFilter {
                    provider: Some("openrouter"),
                    model: None,
                    since_ms: None,
                    limit: Some(1),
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
            provider: None,
            model: None,
            since_ms: None,
            limit: Some(20),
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
            read_tail_matching_seekable(&mut counting, file_len, &path, 20, |_| true).unwrap();
        assert_eq!(tail_counted.len(), 20);
        assert!(
            counting.bytes_read <= TAIL_CHUNK_SIZE * 2,
            "expected tail scan to read at most 2 chunks ({} bytes), read {} of {} bytes",
            TAIL_CHUNK_SIZE * 2,
            counting.bytes_read,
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
            provider: None,
            model: None,
            since_ms: None,
            limit: Some(3),
        };
        let got = query_entries(&fifo, &filter).unwrap();
        writer.join().unwrap();
        assert_eq!(got, expected[3..].to_vec());

        let fifo_writer2 = fifo.clone();
        let writer2 = std::thread::spawn(move || {
            fs::write(&fifo_writer2, payload).unwrap();
        });
        let stats = query_stats(&fifo, &filter).unwrap();
        writer2.join().unwrap();
        assert_eq!(stats, compute_stats(&expected[3..]));
    }
}
