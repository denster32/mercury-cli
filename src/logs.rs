//! Append-only JSONL request log and query/statistics helpers for `mercury logs`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use regex_lite::Regex;
use serde::{Deserialize, Serialize};

use crate::config::LogContentMode;
use crate::provider::redact_secret;
use crate::UsageError;

/// Default number of entries shown by `mercury logs` when `-n/--limit` is omitted.
pub const DEFAULT_LIMIT: usize = 20;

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

/// Redact configured provider API keys, URL credentials, and common secret token patterns.
pub fn redact_text(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        out = redact_secret(out, Some(secret.as_str()));
    }

    static URL_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"(?i)https?://[^\s<>"'`]+"#).expect("valid url regex"));
    out = URL_RE
        .replace_all(&out, |caps: &regex_lite::Captures<'_>| {
            let matched = caps.get(0).map_or("", |m| m.as_str());
            let trimmed = matched.trim_end_matches(['.', ',', ';', ':', '!', ')', ']', '}']);
            let suffix = &matched[trimmed.len()..];
            format!("{}{}", crate::config::redact_url(trimmed), suffix)
        })
        .into_owned();

    static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}").expect("valid bearer regex")
    });
    out = BEARER_RE.replace_all(&out, "${1}[REDACTED]").into_owned();

    static KEY_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b(?:sk|rk|pk)-(?:or-v1-|proj-|ant-)?[A-Za-z0-9_-]{12,}\b")
            .expect("valid key prefix regex")
    });
    out = KEY_PREFIX_RE.replace_all(&out, "[REDACTED]").into_owned();

    static HEADER_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)((?:x-api-key|api[_-]?key)\s*[:=]\s*)[A-Za-z0-9._~+/=-]{8,}")
            .expect("valid header key regex")
    });
    HEADER_KEY_RE
        .replace_all(&out, "${1}[REDACTED]")
        .into_owned()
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
    pub since_ms: Option<i64>,
    pub limit: Option<usize>,
}

/// Filter entries by provider, model, and timestamp cutoff, then take the most
/// recent `limit` entries (preserving chronological order).
pub fn filter_entries(entries: Vec<LogEntry>, filter: &LogFilter<'_>) -> Vec<LogEntry> {
    let mut matched: Vec<LogEntry> = entries
        .into_iter()
        .filter(|e| {
            if let Some(p) = filter.provider.filter(|p| *p != "auto") {
                if e.provider != p {
                    return false;
                }
            }
            if let Some(m) = filter.model {
                if e.model != m {
                    return false;
                }
            }
            if let Some(cutoff) = filter.since_ms {
                let Some(ts) = parse_utc_timestamp_ms(&e.timestamp) else {
                    return false;
                };
                if ts < cutoff {
                    return false;
                }
            }
            true
        })
        .collect();

    if let Some(limit) = filter.limit {
        if matched.len() > limit {
            let start = matched.len() - limit;
            matched.drain(..start);
        }
    }
    matched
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
    #[derive(Default)]
    struct Acc {
        calls: u64,
        ok: u64,
        errors: u64,
        fallbacks: u64,
        prompt_tokens: u64,
        completion_tokens: u64,
        cost_usd: f64,
        latency_sum: u64,
    }
    impl Acc {
        fn add(&mut self, e: &LogEntry) {
            self.calls += 1;
            match e.status {
                LogStatus::Ok => self.ok += 1,
                LogStatus::Error => self.errors += 1,
            }
            if !e.fell_back_from.is_empty() {
                self.fallbacks += 1;
            }
            self.prompt_tokens += e.prompt_tokens;
            self.completion_tokens += e.completion_tokens;
            if let Some(c) = e.cost_usd {
                if c.is_finite() && c > 0.0 {
                    self.cost_usd += c;
                }
            }
            self.latency_sum = self.latency_sum.saturating_add(e.latency_ms);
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

    let mut total = Acc::default();
    let mut by_provider: BTreeMap<String, Acc> = BTreeMap::new();
    for entry in entries {
        total.add(entry);
        by_provider
            .entry(entry.provider.clone())
            .or_default()
            .add(entry);
    }

    let providers = by_provider
        .into_iter()
        .map(|(provider, acc)| ProviderStats {
            provider,
            stats: acc.finish(),
        })
        .collect();

    LogStatsReport {
        total: total.finish(),
        providers,
    }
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

/// Format aggregated log statistics as a human-readable summary table, using `diag` for empty states.
pub fn format_stats_with_diagnostics(report: &LogStatsReport, diag: &LogDiagnostics<'_>) -> String {
    if report.total.calls == 0 {
        return diag.format_empty_message();
    }
    format_stats(report)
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
}
