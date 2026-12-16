//! OpenAI-compatible chat client with timeouts, jittered retries, `Retry-After`
//! support, provider fallback and a shared spend ledger.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

use crate::config::Provider;

/// Plain-language category for network/connection failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectKind {
    Timeout,
    Dns,
    Tls,
    Refused,
    Other,
}

impl ConnectKind {
    pub fn from_reqwest(err: &reqwest::Error) -> Self {
        if err.is_timeout() {
            return Self::Timeout;
        }
        // Walk the error source chain to distinguish TLS, DNS, and refused connections.
        let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
        let mut saw_refused = false;
        while let Some(e) = cur {
            if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
                if io_err.kind() == std::io::ErrorKind::ConnectionRefused {
                    saw_refused = true;
                } else if io_err.kind() == std::io::ErrorKind::TimedOut {
                    return Self::Timeout;
                }
            }
            let msg = e.to_string().to_ascii_lowercase();
            if msg.contains("tls")
                || msg.contains("ssl")
                || msg.contains("certificate")
                || msg.contains("handshake")
                || msg.contains("rustls")
                || msg.contains("webpki")
            {
                return Self::Tls;
            }
            if msg.contains("dns")
                || msg.contains("failed to lookup address")
                || msg.contains("no such host")
                || msg.contains("name or service not known")
                || msg.contains("nodename nor servname")
                || msg.contains("temporary failure in name resolution")
            {
                return Self::Dns;
            }
            if msg.contains("connection refused") {
                saw_refused = true;
            }
            cur = e.source();
        }
        if saw_refused || err.is_connect() {
            Self::Refused
        } else {
            Self::Other
        }
    }
}

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("{provider}: {}", fmt_connect(provider, url, *kind))]
    Connect {
        provider: String,
        url: String,
        model: String,
        api_key_env: Option<String>,
        kind: ConnectKind,
    },
    #[error("{provider}: {}", fmt_http(provider, *status, body, base_url, model, api_key_env.as_deref()))]
    Http {
        provider: String,
        status: u16,
        body: String,
        base_url: String,
        model: String,
        api_key_env: Option<String>,
    },
    #[error("{provider}: {}", fmt_malformed(base_url, detail))]
    Malformed {
        provider: String,
        base_url: String,
        detail: String,
    },
    #[error("spend limit reached: ${spent:.4} of ${limit:.4} used. Raise --max-cost or max_cost_usd to continue.")]
    Budget { spent: f64, limit: f64 },
    #[error("cannot enforce spend limit for provider `{provider}`: token pricing or usage cost is unavailable")]
    UnpricedBudget { provider: String },
    #[error("{}", fmt_all_failed(attempts))]
    AllFailed {
        attempts: Vec<(String, ProviderError)>,
    },
}

fn is_local_endpoint(provider: &str, url: &str) -> bool {
    if provider == "local" {
        return true;
    }
    let lower = url.to_ascii_lowercase();
    lower.contains("://127.0.0.1")
        || lower.contains("://localhost")
        || lower.contains("://[::1]")
        || lower.contains("://0.0.0.0")
}

fn display_endpoint(url: &str) -> &str {
    url.strip_suffix("/chat/completions").unwrap_or(url)
}

fn fmt_connect(provider: &str, url: &str, kind: ConnectKind) -> String {
    let endpoint = display_endpoint(url);
    let local = is_local_endpoint(provider, url);
    match kind {
        ConnectKind::Refused if local => format!(
            "could not connect to {endpoint} (connection refused). Start the local server or check MERCURY_LOCAL_URL."
        ),
        ConnectKind::Refused => format!(
            "could not connect to {endpoint} (connection refused). Check base_url and server availability."
        ),
        ConnectKind::Timeout if local => format!(
            "timed out reaching {endpoint}. Check that the local server is healthy or raise timeout_secs."
        ),
        ConnectKind::Timeout => format!(
            "timed out reaching {endpoint}. Retry, check network connectivity, or raise timeout_secs."
        ),
        ConnectKind::Dns if local => format!(
            "could not resolve host for {endpoint} (DNS error). Check MERCURY_LOCAL_URL or base_url."
        ),
        ConnectKind::Dns => format!(
            "could not resolve host for {endpoint} (DNS error). Check base_url and network DNS."
        ),
        ConnectKind::Tls => format!(
            "TLS handshake failed for {endpoint}. Check base_url, system clock, and CA certificates."
        ),
        ConnectKind::Other if local => format!(
            "network error reaching {endpoint}. Start the local server or check MERCURY_LOCAL_URL."
        ),
        ConnectKind::Other => format!(
            "network error reaching {endpoint}. Check network connectivity and base_url."
        ),
    }
}

fn fmt_http(
    provider: &str,
    status: u16,
    body: &str,
    base_url: &str,
    model: &str,
    api_key_env: Option<&str>,
) -> String {
    let detail = body.trim().trim_end_matches('.');
    let suffix = if detail.is_empty() {
        String::new()
    } else {
        format!(": {detail}")
    };
    match status {
        401 | 403 => {
            let hint = match api_key_env {
                Some(env_name) => format!("Check ${env_name}."),
                None => format!("Configure api_key_env for {provider}."),
            };
            format!("authentication failed (HTTP {status}){suffix}. {hint}")
        }
        402 => format!(
            "account lacks credits or billing access (HTTP 402){suffix}. Top up your {provider} account or switch providers."
        ),
        404 => format!(
            "model or endpoint not found (HTTP 404){suffix}. Check model `{model}` and base_url `{base_url}`."
        ),
        429 => format!(
            "rate-limited the request (HTTP 429){suffix}. Retry shortly, lower -j, or add a fallback provider."
        ),
        408 => format!(
            "upstream request timed out (HTTP 408){suffix}. Retry or check {provider} health."
        ),
        500..=599 => format!(
            "upstream service failed (HTTP {status}){suffix}. Retry or check {provider} health."
        ),
        400 => format!(
            "rejected the request (HTTP 400){suffix}. Check prompt size or `extra` fields."
        ),
        _ => format!(
            "returned HTTP {status}{suffix}. Check provider config or run `mercury doctor`."
        ),
    }
}

fn fmt_malformed(base_url: &str, detail: &str) -> String {
    let d = detail.trim().trim_end_matches('.');
    format!(
        "returned an unreadable response ({d}). Check base_url `{base_url}` or run `mercury doctor`."
    )
}

fn fmt_all_failed(attempts: &[(String, ProviderError)]) -> String {
    let mut out = format!("all {} providers failed:", attempts.len());
    for (name, err) in attempts {
        out.push_str("\n  - ");
        out.push_str(name);
        out.push_str(": ");
        out.push_str(&err.detail_message());
    }
    out
}

impl ProviderError {
    /// Errors worth trying the next provider for (as opposed to bad requests).
    pub fn is_transport(&self) -> bool {
        match self {
            ProviderError::Connect { .. } | ProviderError::Malformed { .. } => true,
            ProviderError::Http { status, .. } => {
                *status == 401
                    || *status == 402
                    || *status == 403
                    || *status == 404
                    || *status == 408
                    || *status == 429
                    || *status >= 500
            }
            ProviderError::Budget { .. }
            | ProviderError::UnpricedBudget { .. }
            | ProviderError::AllFailed { .. } => false,
        }
    }

    /// Cause and recovery hint without a leading `{provider}: ` prefix.
    fn detail_message(&self) -> String {
        match self {
            ProviderError::Connect {
                provider,
                url,
                kind,
                ..
            } => fmt_connect(provider, url, *kind),
            ProviderError::Http {
                provider,
                status,
                body,
                base_url,
                model,
                api_key_env,
            } => fmt_http(
                provider,
                *status,
                body,
                base_url,
                model,
                api_key_env.as_deref(),
            ),
            ProviderError::Malformed {
                base_url, detail, ..
            } => fmt_malformed(base_url, detail),
            ProviderError::Budget { .. }
            | ProviderError::UnpricedBudget { .. }
            | ProviderError::AllFailed { .. } => self.to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn system(c: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: c.into(),
        }
    }
    pub fn user(c: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: c.into(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stop: Vec<String>,
    /// Extra request-body fields for this call; merged over provider extras.
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// USD; reported by the server when possible, otherwise estimated from config prices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

impl Usage {
    pub fn add(&mut self, other: &Usage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.cost_usd = match (self.cost_usd, other.cost_usd) {
            (None, None) => None,
            (a, b) => Some(a.unwrap_or(0.0) + b.unwrap_or(0.0)),
        };
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Completion {
    pub text: String,
    pub finish_reason: Option<String>,
    pub provider: String,
    pub model: String,
    pub diffusion: bool,
    pub usage: Usage,
    pub latency_ms: u64,
    /// Providers that failed before this one answered.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fell_back_from: Vec<String>,
}

impl Completion {
    pub fn truncated(&self) -> bool {
        self.finish_reason.as_deref() == Some("length")
    }
    pub fn tokens_per_sec(&self) -> Option<f64> {
        (self.latency_ms > 0 && self.usage.completion_tokens > 0)
            .then(|| self.usage.completion_tokens as f64 * 1000.0 / self.latency_ms as f64)
    }
}

#[derive(Debug, Default)]
struct LedgerState {
    spent_micro_usd: u64,
    reserved_micro_usd: u64,
}

fn usd_to_micro(usd: f64) -> u64 {
    if usd.is_finite() && usd > 0.0 {
        (usd * 1e6).round() as u64
    } else {
        0
    }
}

fn estimated_to_micro(usd: f64) -> u64 {
    if usd.is_nan() || (usd.is_infinite() && usd.is_sign_positive()) {
        u64::MAX
    } else if usd > 0.0 {
        ((usd * 1e6).round() as u64).max(1)
    } else {
        0
    }
}

/// RAII guard for an in-flight USD budget reservation.
///
/// Calling [`Reservation::commit`] releases the reserved amount and records
/// actual spend. Dropping without committing releases the reservation.
#[derive(Debug)]
pub struct Reservation<'a> {
    ledger: &'a Ledger,
    reserved_micro_usd: u64,
    committed: bool,
}

impl Reservation<'_> {
    pub fn commit(mut self, actual_usd: f64) {
        self.committed = true;
        let actual = usd_to_micro(actual_usd);
        if self.reserved_micro_usd == 0 && actual == 0 {
            return;
        }
        let mut s = self.ledger.state.lock().unwrap_or_else(|e| e.into_inner());
        s.reserved_micro_usd = s.reserved_micro_usd.saturating_sub(self.reserved_micro_usd);
        s.spent_micro_usd = s.spent_micro_usd.saturating_add(actual);
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if !self.committed && self.reserved_micro_usd > 0 {
            let mut s = self.ledger.state.lock().unwrap_or_else(|e| e.into_inner());
            s.reserved_micro_usd = s.reserved_micro_usd.saturating_sub(self.reserved_micro_usd);
        }
    }
}

/// Shared USD spend tracker with in-flight budget reservations for one invocation.
#[derive(Debug, Default)]
pub struct Ledger {
    state: Mutex<LedgerState>,
    pub limit_usd: Option<f64>,
}

impl Ledger {
    pub fn new(limit_usd: Option<f64>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(LedgerState::default()),
            limit_usd,
        })
    }
    pub fn spent(&self) -> f64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .spent_micro_usd as f64
            / 1e6
    }
    pub fn reserved(&self) -> f64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserved_micro_usd as f64
            / 1e6
    }
    pub fn record(&self, usd: f64) {
        let add = usd_to_micro(usd);
        if add > 0 {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            s.spent_micro_usd = s.spent_micro_usd.saturating_add(add);
        }
    }
    pub fn check(&self) -> Result<(), ProviderError> {
        let Some(limit) = self.limit_usd else {
            return Ok(());
        };
        if limit.is_infinite() && limit.is_sign_positive() {
            return Ok(());
        }
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let used = s.spent_micro_usd.saturating_add(s.reserved_micro_usd);
        let limit_micro = usd_to_micro(limit);
        if limit.is_nan() || limit <= 0.0 || used >= limit_micro {
            return Err(ProviderError::Budget {
                spent: used as f64 / 1e6,
                limit,
            });
        }
        Ok(())
    }
    pub fn reserve(&self, estimated_usd: f64) -> Result<Reservation<'_>, ProviderError> {
        let Some(limit) = self.limit_usd else {
            return Ok(Reservation {
                ledger: self,
                reserved_micro_usd: 0,
                committed: false,
            });
        };
        if limit.is_infinite() && limit.is_sign_positive() {
            return Ok(Reservation {
                ledger: self,
                reserved_micro_usd: 0,
                committed: false,
            });
        }
        let limit_micro = usd_to_micro(limit);
        let est_micro = estimated_to_micro(estimated_usd);
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let used = s.spent_micro_usd.saturating_add(s.reserved_micro_usd);
        if limit.is_nan()
            || limit <= 0.0
            || used >= limit_micro
            || (used as u128).saturating_add(est_micro as u128) > limit_micro as u128
        {
            return Err(ProviderError::Budget {
                spent: used as f64 / 1e6,
                limit,
            });
        }
        s.reserved_micro_usd = s.reserved_micro_usd.saturating_add(est_micro);
        Ok(Reservation {
            ledger: self,
            reserved_micro_usd: est_micro,
            committed: false,
        })
    }
}

/// Default duration to skip a provider after a transient transport failure.
pub const DEFAULT_COOLDOWN: Duration = Duration::from_secs(30);

/// Cooldown policy for the per-provider circuit breaker.
#[derive(Debug, Clone, Copy)]
pub struct CircuitConfig {
    /// Cooldown for persistent auth, billing, or endpoint errors (HTTP 401/402/403/404).
    pub auth_cooldown: Duration,
    /// Default cooldown for HTTP 429 when `Retry-After` is absent.
    pub rate_limit_default_cooldown: Duration,
    /// Initial cooldown for transient errors (`Connect`, `Malformed`, HTTP 408, HTTP 5xx).
    pub transient_base_cooldown: Duration,
    /// Maximum escalated cooldown for repeated transient errors.
    pub transient_max_cooldown: Duration,
}

impl Default for CircuitConfig {
    fn default() -> Self {
        Self {
            auth_cooldown: Duration::from_secs(300),
            rate_limit_default_cooldown: DEFAULT_COOLDOWN,
            transient_base_cooldown: DEFAULT_COOLDOWN,
            transient_max_cooldown: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ProviderState {
    Closed,
    Open {
        until: Instant,
        trips: u32,
    },
    HalfOpen {
        probe_in_flight: bool,
        trips: u32,
        opened_until: Instant,
    },
}

enum CandidateDecision {
    Attempt,
    Probe(ProbeGuard),
    Skip { retry_at: Instant },
}

struct ProbeGuard {
    health: Arc<CircuitBreaker>,
    index: usize,
    armed: bool,
}

impl ProbeGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        if self.armed {
            self.health.release_probe(self.index);
        }
    }
}

#[derive(Debug)]
struct CircuitBreaker {
    states: Mutex<Vec<ProviderState>>,
    config: CircuitConfig,
}

impl CircuitBreaker {
    fn new(count: usize, config: CircuitConfig) -> Arc<Self> {
        Arc::new(Self {
            states: Mutex::new(vec![ProviderState::Closed; count]),
            config,
        })
    }

    fn cooldown_for(
        &self,
        err: &ProviderError,
        retry_after: Option<Duration>,
        trips: u32,
        cooldown_override: Option<Duration>,
    ) -> Duration {
        match err {
            ProviderError::Http { status, .. } if matches!(*status, 401..=404) => {
                self.config.auth_cooldown
            }
            ProviderError::Http { status: 429, .. } => retry_after.unwrap_or_else(|| {
                cooldown_override.unwrap_or(self.config.rate_limit_default_cooldown)
            }),
            _ => {
                let (base, max) = match cooldown_override {
                    Some(d) => (d, d.saturating_mul(4)),
                    None => (
                        self.config.transient_base_cooldown,
                        self.config.transient_max_cooldown,
                    ),
                };
                let shift = trips.saturating_sub(1).min(16);
                let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
                base.saturating_mul(factor).min(max)
            }
        }
    }

    fn acquire(self: &Arc<Self>, index: usize, now: Instant) -> CandidateDecision {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut states[index];
        match *state {
            ProviderState::Closed => CandidateDecision::Attempt,
            ProviderState::Open { until, trips } => {
                if now < until {
                    CandidateDecision::Skip { retry_at: until }
                } else {
                    *state = ProviderState::HalfOpen {
                        probe_in_flight: true,
                        trips,
                        opened_until: until,
                    };
                    CandidateDecision::Probe(ProbeGuard {
                        health: Arc::clone(self),
                        index,
                        armed: true,
                    })
                }
            }
            ProviderState::HalfOpen {
                probe_in_flight,
                trips,
                opened_until,
            } => {
                if probe_in_flight {
                    CandidateDecision::Skip {
                        retry_at: opened_until,
                    }
                } else {
                    *state = ProviderState::HalfOpen {
                        probe_in_flight: true,
                        trips,
                        opened_until,
                    };
                    CandidateDecision::Probe(ProbeGuard {
                        health: Arc::clone(self),
                        index,
                        armed: true,
                    })
                }
            }
        }
    }

    fn record_success(&self, index: usize) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states[index] = ProviderState::Closed;
    }

    fn record_failure(
        &self,
        index: usize,
        err: &ProviderError,
        retry_after: Option<Duration>,
        now: Instant,
        cooldown_override: Option<Duration>,
    ) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut states[index];
        match *state {
            ProviderState::Closed => {
                let trips = 1;
                let until = now + self.cooldown_for(err, retry_after, trips, cooldown_override);
                *state = ProviderState::Open { until, trips };
            }
            ProviderState::HalfOpen { trips, .. } => {
                let next_trips = trips.saturating_add(1);
                let until =
                    now + self.cooldown_for(err, retry_after, next_trips, cooldown_override);
                *state = ProviderState::Open {
                    until,
                    trips: next_trips,
                };
            }
            ProviderState::Open { until, trips } => {
                if now >= until {
                    let next_trips = trips.saturating_add(1);
                    let next_until =
                        now + self.cooldown_for(err, retry_after, next_trips, cooldown_override);
                    *state = ProviderState::Open {
                        until: next_until,
                        trips: next_trips,
                    };
                } else {
                    // Concurrent failure from the same wave that already tripped the circuit:
                    // do not inflate consecutive trips, but honor a longer error-class cooldown.
                    let candidate_until =
                        now + self.cooldown_for(err, retry_after, trips.max(1), cooldown_override);
                    if candidate_until > until {
                        *state = ProviderState::Open {
                            until: candidate_until,
                            trips,
                        };
                    }
                }
            }
        }
    }

    fn release_probe(&self, index: usize) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        if let ProviderState::HalfOpen {
            probe_in_flight, ..
        } = &mut states[index]
        {
            *probe_in_flight = false;
        }
    }
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    candidates: Vec<(String, Provider)>,
    pub ledger: Arc<Ledger>,
    health: Arc<CircuitBreaker>,
    pub max_retries: u32,
    pub base_backoff_ms: u64,
    pub extra: serde_json::Map<String, Value>,
    pub cooldown: Duration,
}

#[derive(Deserialize)]
struct WireResponse {
    #[serde(default)]
    choices: Vec<WireChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Deserialize)]
struct WireChoice {
    #[serde(default)]
    message: Option<WireMessage>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct WireMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    cost: Option<f64>,
}

fn toml_to_json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

fn retry_after(resp: &reqwest::Response) -> Option<Duration> {
    let raw = resp.headers().get("retry-after")?.to_str().ok()?;
    raw.trim()
        .parse::<f64>()
        .ok()
        .filter(|s| *s >= 0.0)
        .map(|s| Duration::from_millis((s.min(60.0) * 1000.0) as u64))
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn looks_like_html(s: &str) -> bool {
    let prefix = s.trim_start();
    let sample = &prefix[..prefix.len().min(256)];
    let lower = sample.to_ascii_lowercase();
    lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.contains("<html")
        || lower.contains("<head>")
        || lower.contains("<body")
}

fn extract_html_title(s: &str) -> Option<String> {
    let lower = s.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let after_open = lower[start..].find('>')? + start + 1;
    let end = lower[after_open..].find("</title>")? + after_open;
    let title = collapse_whitespace(&s[after_open..end]);
    (!title.is_empty()).then_some(title)
}

fn extract_json_error(raw: &str) -> Option<String> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let msg = v
        .get("error")
        .and_then(|e| {
            e.get("message")
                .and_then(Value::as_str)
                .or_else(|| e.as_str())
        })
        .or_else(|| v.get("message").and_then(Value::as_str))
        .or_else(|| v.get("detail").and_then(Value::as_str))?;
    let cleaned = collapse_whitespace(msg);
    (!cleaned.is_empty()).then_some(cleaned)
}

fn redact_secret(text: String, secret: Option<&str>) -> String {
    match secret {
        Some(k) if k.len() >= 4 => text.replace(k, "[REDACTED]"),
        _ => text,
    }
}

/// Extract a concise, single-line summary from an upstream HTTP error body,
/// stripping JSON envelopes and HTML pages and redacting any echoed API key.
fn summarize_http_body(raw: &str, secret: Option<&str>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let summary = if let Some(msg) = extract_json_error(trimmed) {
        msg
    } else if looks_like_html(trimmed) {
        extract_html_title(trimmed).unwrap_or_else(|| "HTML error page".to_string())
    } else {
        collapse_whitespace(trimmed)
    };
    truncate(&redact_secret(summary, secret), 160)
}

impl Client {
    pub fn new(candidates: Vec<(String, Provider)>, ledger: Arc<Ledger>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .user_agent(concat!("mercury-cli/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("building HTTP client");
        let health = CircuitBreaker::new(candidates.len(), CircuitConfig::default());
        Self {
            http,
            candidates,
            ledger,
            health,
            max_retries: 2,
            base_backoff_ms: 400,
            extra: serde_json::Map::new(),
            cooldown: DEFAULT_COOLDOWN,
        }
    }

    pub fn with_circuit_config(mut self, config: CircuitConfig) -> Self {
        self.health = CircuitBreaker::new(self.candidates.len(), config);
        self
    }

    pub fn candidates(&self) -> &[(String, Provider)] {
        &self.candidates
    }

    /// Estimate worst-case USD cost for a request before dispatch.
    /// Returns `None` when the provider has no configured token prices.
    fn estimate_request_cost(
        provider: &Provider,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Option<f64> {
        let input_bytes: usize = messages
            .iter()
            .map(|m| m.role.len() + m.content.len())
            .sum();
        let prompt_tokens = ((input_bytes as f64 / 3.5).ceil() as u64) + messages.len() as u64 * 4;
        let completion_tokens = opts.max_tokens.unwrap_or_else(|| {
            // Match `tasks::completion_budget` when no explicit max_tokens cap is provided.
            let est = (input_bytes as f64 / 3.5 * 1.5) as u32 + 256;
            est.clamp(1024, 32_000)
        }) as u64;
        provider.estimate_cost(prompt_tokens, completion_tokens)
    }

    /// Clone this client with a fresh spend ledger preserving `limit_usd`.
    pub fn with_fresh_ledger(&self) -> Self {
        Self {
            http: self.http.clone(),
            candidates: self.candidates.clone(),
            ledger: Ledger::new(self.ledger.limit_usd),
            health: self.health.clone(),
            max_retries: self.max_retries,
            base_backoff_ms: self.base_backoff_ms,
            extra: self.extra.clone(),
            cooldown: self.cooldown,
        }
    }

    fn cooldown_override(&self) -> Option<Duration> {
        (self.cooldown != DEFAULT_COOLDOWN).then_some(self.cooldown)
    }

    fn reserve_budget(
        &self,
        name: &str,
        provider: &Provider,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Option<Reservation<'_>>, ProviderError> {
        if self.ledger.limit_usd.is_some() {
            let estimated =
                Self::estimate_request_cost(provider, messages, opts).ok_or_else(|| {
                    ProviderError::UnpricedBudget {
                        provider: name.to_string(),
                    }
                })?;
            Ok(Some(self.ledger.reserve(estimated)?))
        } else {
            Ok(None)
        }
    }

    /// Send one chat request, walking the provider list on transport failures.
    pub async fn chat(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Completion, ProviderError> {
        if self.candidates.len() <= 1 {
            let mut failed = Vec::new();
            let mut attempts: Vec<(String, ProviderError)> = Vec::new();
            for (name, provider) in &self.candidates {
                let reservation = self.reserve_budget(name, provider, messages, opts)?;
                match self
                    .chat_one(
                        name,
                        provider,
                        messages,
                        opts,
                        self.max_retries,
                        reservation,
                    )
                    .await
                {
                    Ok(mut c) => {
                        c.fell_back_from = failed;
                        return Ok(c);
                    }
                    Err(err) => {
                        let (e, _) = *err;
                        if e.is_transport() {
                            failed.push(name.clone());
                            attempts.push((name.clone(), e));
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
            return match attempts.len() {
                0 => unreachable!("at least one candidate provider is always attempted"),
                1 => Err(attempts.pop().expect("one failure").1),
                _ => Err(ProviderError::AllFailed { attempts }),
            };
        }

        let cooldown_override = self.cooldown_override();
        let mut passed_over: Vec<String> = Vec::new();
        let mut skipped: Vec<(usize, Instant)> = Vec::new();
        let mut attempts: Vec<(String, ProviderError)> = Vec::new();

        for (idx, (name, provider)) in self.candidates.iter().enumerate() {
            let now = Instant::now();
            let (mut probe_guard, max_retries) = match self.health.acquire(idx, now) {
                CandidateDecision::Attempt => (None, self.max_retries),
                CandidateDecision::Probe(guard) => (Some(guard), 0),
                CandidateDecision::Skip { retry_at } => {
                    passed_over.push(name.clone());
                    skipped.push((idx, retry_at));
                    continue;
                }
            };

            let reservation = self.reserve_budget(name, provider, messages, opts)?;
            match self
                .chat_one(name, provider, messages, opts, max_retries, reservation)
                .await
            {
                Ok(mut c) => {
                    self.health.record_success(idx);
                    if let Some(guard) = probe_guard.as_mut() {
                        guard.disarm();
                    }
                    c.fell_back_from = passed_over;
                    return Ok(c);
                }
                Err(err) => {
                    let (e, retry_after) = *err;
                    if e.is_transport() {
                        self.health.record_failure(
                            idx,
                            &e,
                            retry_after,
                            Instant::now(),
                            cooldown_override,
                        );
                        if let Some(guard) = probe_guard.as_mut() {
                            guard.disarm();
                        }
                        passed_over.push(name.clone());
                        attempts.push((name.clone(), e));
                    } else {
                        return Err(e);
                    }
                }
            }
        }

        if !attempts.is_empty() {
            return match attempts.len() {
                1 => Err(attempts.pop().expect("one failure").1),
                _ => Err(ProviderError::AllFailed { attempts }),
            };
        }

        // Every candidate was Open or HalfOpen (busy): attempt recovery ordered by
        // earliest cooldown expiration so chat always performs a real attempt.
        skipped.sort_by_key(|&(_, retry_at)| retry_at);
        passed_over.clear();
        for (idx, _) in skipped {
            let (name, provider) = &self.candidates[idx];
            let reservation = self.reserve_budget(name, provider, messages, opts)?;
            match self
                .chat_one(name, provider, messages, opts, 0, reservation)
                .await
            {
                Ok(mut c) => {
                    self.health.record_success(idx);
                    c.fell_back_from = passed_over;
                    return Ok(c);
                }
                Err(err) => {
                    let (e, retry_after) = *err;
                    if e.is_transport() {
                        self.health.record_failure(
                            idx,
                            &e,
                            retry_after,
                            Instant::now(),
                            cooldown_override,
                        );
                        passed_over.push(name.clone());
                        attempts.push((name.clone(), e));
                    } else {
                        return Err(e);
                    }
                }
            }
        }

        match attempts.len() {
            0 => unreachable!("at least one candidate provider is always attempted"),
            1 => Err(attempts.pop().expect("one failure").1),
            _ => Err(ProviderError::AllFailed { attempts }),
        }
    }

    pub fn build_body(provider: &Provider, messages: &[Message], opts: &ChatOptions) -> Value {
        let mut body = json!({
            "model": provider.model,
            "messages": messages,
            "stream": false,
        });
        let obj = body.as_object_mut().expect("object");
        if let Some(m) = opts.max_tokens {
            obj.insert("max_tokens".into(), json!(m));
        }
        if let Some(t) = opts.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if !opts.stop.is_empty() {
            obj.insert("stop".into(), json!(opts.stop));
        }
        if provider.request_usage_cost {
            obj.insert("usage".into(), json!({ "include": true }));
        }
        for (k, v) in &provider.extra {
            obj.insert(k.clone(), toml_to_json(v));
        }
        for (k, v) in &opts.extra {
            obj.insert(k.clone(), v.clone());
        }
        body
    }

    async fn chat_one(
        &self,
        name: &str,
        provider: &Provider,
        messages: &[Message],
        opts: &ChatOptions,
        max_retries: u32,
        reservation: Option<Reservation<'_>>,
    ) -> Result<Completion, Box<(ProviderError, Option<Duration>)>> {
        let url = format!(
            "{}/chat/completions",
            provider.base_url.trim_end_matches('/')
        );
        let body = if self.extra.is_empty() {
            Self::build_body(provider, messages, opts)
        } else {
            let mut merged = opts.clone();
            let mut extra = self.extra.clone();
            extra.extend(opts.extra.clone());
            merged.extra = extra;
            Self::build_body(provider, messages, &merged)
        };
        let timeout = Duration::from_secs(provider.timeout_secs.unwrap_or(120));
        let mut attempt = 0u32;
        loop {
            let started = Instant::now();
            let mut req = self.http.post(&url).timeout(timeout).json(&body);
            let api_key = provider.api_key();
            if let Some(key) = api_key.as_deref() {
                req = req.bearer_auth(key);
            }
            let result = req.send().await;
            let (err, wait) = match result {
                Err(e) => {
                    let fast_fail = e.is_connect();
                    let err = ProviderError::Connect {
                        provider: name.into(),
                        url: url.clone(),
                        model: provider.model.clone(),
                        api_key_env: provider.api_key_env.clone(),
                        kind: ConnectKind::from_reqwest(&e),
                    };
                    // A refused connection will not heal in a few hundred ms; fail over fast.
                    if fast_fail {
                        return Err(Box::new((err, None)));
                    }
                    (err, None)
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if resp.status().is_success() {
                        let bytes = resp.bytes().await.map_err(|e| {
                            Box::new((
                                ProviderError::Malformed {
                                    provider: name.into(),
                                    base_url: provider.base_url.clone(),
                                    detail: collapse_whitespace(&e.to_string()),
                                },
                                None,
                            ))
                        })?;
                        let latency_ms = started.elapsed().as_millis() as u64;
                        return self
                            .parse(name, provider, &bytes, latency_ms, reservation)
                            .map_err(|e| Box::new((e, None)));
                    }
                    let wait = retry_after(&resp);
                    let text = resp.text().await.unwrap_or_default();
                    let err = ProviderError::Http {
                        provider: name.into(),
                        status,
                        body: summarize_http_body(&text, api_key.as_deref()),
                        base_url: provider.base_url.clone(),
                        model: provider.model.clone(),
                        api_key_env: provider.api_key_env.clone(),
                    };
                    if !(status == 408 || status == 429 || status >= 500) {
                        return Err(Box::new((err, wait)));
                    }
                    (err, wait)
                }
            };
            if attempt >= max_retries {
                return Err(Box::new((err, wait)));
            }
            attempt += 1;
            let backoff = self.base_backoff_ms * 2u64.pow(attempt - 1);
            let jitter = rand::random_range(0..=backoff / 2 + 1);
            let delay = wait.unwrap_or(Duration::from_millis(backoff + jitter));
            tokio::time::sleep(delay).await;
        }
    }

    fn parse(
        &self,
        name: &str,
        provider: &Provider,
        bytes: &[u8],
        latency_ms: u64,
        reservation: Option<Reservation<'_>>,
    ) -> Result<Completion, ProviderError> {
        let wire: WireResponse =
            serde_json::from_slice(bytes).map_err(|e| ProviderError::Malformed {
                provider: name.into(),
                base_url: provider.base_url.clone(),
                detail: format!(
                    "{e}; body starts: {}",
                    truncate(&collapse_whitespace(&String::from_utf8_lossy(bytes)), 120)
                ),
            })?;
        let choice = wire
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| ProviderError::Malformed {
                provider: name.into(),
                base_url: provider.base_url.clone(),
                detail: "no choices in response".into(),
            })?;
        let text = choice
            .message
            .and_then(|m| m.content)
            .or(choice.text)
            .unwrap_or_default();
        let usage = match wire.usage {
            Some(u) => Usage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                cost_usd: u
                    .cost
                    .or_else(|| provider.estimate_cost(u.prompt_tokens, u.completion_tokens)),
            },
            None => Usage::default(),
        };
        match (reservation, usage.cost_usd) {
            (Some(res), Some(c)) => res.commit(c),
            (Some(_), None) => {
                return Err(ProviderError::UnpricedBudget {
                    provider: name.into(),
                });
            }
            (None, Some(c)) => self.ledger.record(c),
            (None, None) => {}
        }
        Ok(Completion {
            text,
            finish_reason: choice.finish_reason,
            provider: name.into(),
            model: wire.model.unwrap_or_else(|| provider.model.clone()),
            diffusion: provider.diffusion,
            usage,
            latency_ms,
            fell_back_from: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn provider() -> Provider {
        let mut extra = BTreeMap::new();
        extra.insert("steps".into(), toml::Value::Integer(32));
        Provider {
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra,
            timeout_secs: None,
            request_usage_cost: true,
        }
    }

    #[test]
    fn body_merges_extras() {
        let mut opts = ChatOptions {
            max_tokens: Some(10),
            ..Default::default()
        };
        opts.extra.insert("steps".into(), json!(64));
        let body = Client::build_body(&provider(), &[Message::user("hi")], &opts);
        assert_eq!(body["steps"], 64);
        assert_eq!(body["max_tokens"], 10);
        assert_eq!(body["usage"]["include"], true);
    }

    #[test]
    fn ledger_enforces_limit() {
        let l = Ledger::new(Some(0.01));
        assert!(l.check().is_ok());
        let r = l.reserve(0.006).unwrap();
        assert!((l.reserved() - 0.006).abs() < 1e-9);
        assert!(matches!(
            l.reserve(0.005),
            Err(ProviderError::Budget { .. })
        ));
        r.commit(0.004);
        assert!((l.reserved() - 0.0).abs() < 1e-9);
        assert!((l.spent() - 0.004).abs() < 1e-9);
        l.record(0.006);
        assert!(matches!(l.check(), Err(ProviderError::Budget { .. })));
        assert!(matches!(
            l.reserve(0.001),
            Err(ProviderError::Budget { .. })
        ));
    }

    #[test]
    fn ledger_reservation_releases_on_drop() {
        let l = Ledger::new(Some(0.01));
        {
            let _r = l.reserve(0.008).unwrap();
            assert!((l.reserved() - 0.008).abs() < 1e-9);
            assert!(matches!(
                l.reserve(0.005),
                Err(ProviderError::Budget { .. })
            ));
        }
        assert!((l.reserved() - 0.0).abs() < 1e-9);
        let r = l.reserve(0.005).unwrap();
        r.commit(0.005);
        assert!((l.spent() - 0.005).abs() < 1e-9);
    }

    #[test]
    fn ledger_concurrent_reservations_never_exceed_limit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let l = Ledger::new(Some(0.01));
        let threads = 16;
        let start = Barrier::new(threads);
        let hold = Barrier::new(threads);
        let acquired = AtomicUsize::new(0);

        std::thread::scope(|s| {
            for _ in 0..threads {
                let l = &l;
                let start = &start;
                let hold = &hold;
                let acquired = &acquired;
                s.spawn(move || {
                    start.wait();
                    let guard = l.reserve(0.003).ok();
                    if guard.is_some() {
                        acquired.fetch_add(1, Ordering::Relaxed);
                    }
                    hold.wait();
                    drop(guard);
                });
            }
        });

        assert_eq!(acquired.load(Ordering::Relaxed), 3);
        assert!((l.reserved() - 0.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn unpriced_provider_rejected_under_budget_cap() {
        let client = Client::new(vec![("custom".into(), provider())], Ledger::new(Some(1.0)));
        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::UnpricedBudget { ref provider } if provider == "custom"
        ));
        assert!(!err.is_transport());
    }

    #[test]
    fn parse_rejects_missing_usage_cost_under_budget_cap() {
        let mut p = provider();
        p.price_in_per_mtok = Some(1.0);
        p.price_out_per_mtok = Some(2.0);
        let ledger = Ledger::new(Some(1.0));
        let res = ledger.reserve(0.01).unwrap();
        let client = Client::new(vec![("p".into(), p.clone())], ledger.clone());
        let body = br#"{"choices":[{"message":{"content":"hi"}}]}"#;
        let err = client.parse("p", &p, body, 10, Some(res)).unwrap_err();
        assert!(matches!(err, ProviderError::UnpricedBudget { .. }));
        assert!((ledger.reserved() - 0.0).abs() < 1e-9);
        assert!((ledger.spent() - 0.0).abs() < 1e-9);
    }

    #[test]
    fn zero_priced_provider_allowed_under_budget_cap() {
        let mut p = provider();
        p.price_in_per_mtok = Some(0.0);
        p.price_out_per_mtok = Some(0.0);
        let est =
            Client::estimate_request_cost(&p, &[Message::user("hi")], &ChatOptions::default())
                .unwrap();
        assert!((est - 0.0).abs() < 1e-12);
        let l = Ledger::new(Some(0.01));
        let r = l.reserve(est).unwrap();
        assert!((l.reserved() - 0.0).abs() < 1e-9);
        r.commit(0.0);
        assert!((l.spent() - 0.0).abs() < 1e-9);
    }

    #[test]
    fn estimate_request_cost_uses_fallback_when_max_tokens_unset() {
        let mut p = provider();
        p.price_in_per_mtok = Some(0.0);
        p.price_out_per_mtok = Some(1.0);
        let est =
            Client::estimate_request_cost(&p, &[Message::user("hi")], &ChatOptions::default())
                .unwrap();
        // Floor completion budget is 1024 tokens at $1/Mtok = $0.001024.
        assert!((est - 0.001024).abs() < 1e-9);
    }

    #[test]
    fn client_with_fresh_ledger_resets_spend_and_preserves_limit() {
        let ledger = Ledger::new(Some(0.05));
        ledger.record(0.04);
        let client = Client::new(vec![("p".into(), provider())], ledger);
        let fresh = client.with_fresh_ledger();
        assert_eq!(fresh.ledger.limit_usd, Some(0.05));
        assert_eq!(fresh.ledger.spent(), 0.0);
        assert!(fresh.ledger.check().is_ok());
        assert_eq!(fresh.candidates().len(), 1);
        assert_eq!(fresh.max_retries, client.max_retries);
        assert_eq!(fresh.base_backoff_ms, client.base_backoff_ms);
        // Recording on the fresh ledger does not affect the original.
        fresh.ledger.record(0.02);
        assert!((client.ledger.spent() - 0.04).abs() < 1e-9);
        assert!((fresh.ledger.spent() - 0.02).abs() < 1e-9);
    }

    #[test]
    fn transport_classification() {
        let e = ProviderError::Http {
            provider: "p".into(),
            status: 400,
            body: String::new(),
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
        };
        assert!(!e.is_transport());
        let e = ProviderError::Http {
            provider: "p".into(),
            status: 503,
            body: String::new(),
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
        };
        assert!(e.is_transport());
        let e = ProviderError::UnpricedBudget {
            provider: "p".into(),
        };
        assert!(!e.is_transport());
    }

    #[test]
    fn truncate_respects_char_boundaries() {
        assert_eq!(truncate("héllo", 2), "h…");
    }

    #[test]
    fn cooldown_policy_by_error_class() {
        let cb = CircuitBreaker::new(2, CircuitConfig::default());

        for status in [401, 402, 403, 404] {
            let err = ProviderError::Http {
                provider: "p".into(),
                status,
                body: String::new(),
                base_url: "http://x/v1".into(),
                model: "m".into(),
                api_key_env: None,
            };
            assert_eq!(
                cb.cooldown_for(&err, None, 1, None),
                Duration::from_secs(300)
            );
            assert_eq!(
                cb.cooldown_for(&err, None, 5, None),
                Duration::from_secs(300)
            );
        }

        let rate_err = ProviderError::Http {
            provider: "p".into(),
            status: 429,
            body: String::new(),
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
        };
        assert_eq!(
            cb.cooldown_for(&rate_err, None, 1, None),
            Duration::from_secs(30)
        );
        assert_eq!(
            cb.cooldown_for(&rate_err, Some(Duration::from_secs(12)), 1, None),
            Duration::from_secs(12)
        );

        let transient = ProviderError::Http {
            provider: "p".into(),
            status: 503,
            body: String::new(),
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
        };
        assert_eq!(
            cb.cooldown_for(&transient, None, 1, None),
            Duration::from_secs(30)
        );
        assert_eq!(
            cb.cooldown_for(&transient, None, 2, None),
            Duration::from_secs(60)
        );
        assert_eq!(
            cb.cooldown_for(&transient, None, 3, None),
            Duration::from_secs(120)
        );
        assert_eq!(
            cb.cooldown_for(&transient, None, 4, None),
            Duration::from_secs(120)
        );

        let malformed = ProviderError::Malformed {
            provider: "p".into(),
            base_url: "http://x/v1".into(),
            detail: "bad".into(),
        };
        assert_eq!(
            cb.cooldown_for(&malformed, None, 1, None),
            Duration::from_secs(30)
        );
        assert_eq!(
            cb.cooldown_for(&malformed, None, 2, None),
            Duration::from_secs(60)
        );
    }

    struct MockServer {
        url: String,
        hits: Arc<AtomicU64>,
    }

    impl MockServer {
        async fn start<F, Fut>(handler: F) -> Self
        where
            F: Fn(u64) -> Fut + Send + Sync + 'static,
            Fut: std::future::Future<Output = (u16, Option<String>, String)> + Send + 'static,
        {
            use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
            use tokio::net::TcpListener;

            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/v1", listener.local_addr().unwrap());
            let hits = Arc::new(AtomicU64::new(0));
            let hits_clone = Arc::clone(&hits);
            let handler = Arc::new(handler);

            tokio::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    let hits = Arc::clone(&hits_clone);
                    let handler = Arc::clone(&handler);
                    tokio::spawn(async move {
                        let (read_half, mut write_half) = stream.into_split();
                        let mut reader = BufReader::new(read_half);
                        let mut content_len = 0usize;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                                return;
                            }
                            let lower = line.to_ascii_lowercase();
                            if let Some(v) = lower.strip_prefix("content-length:") {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                            if line == "\r\n" {
                                break;
                            }
                        }
                        if content_len > 0 {
                            let mut body = vec![0u8; content_len];
                            let _ = reader.read_exact(&mut body).await;
                        }
                        let n = hits.fetch_add(1, Ordering::SeqCst) + 1;
                        let (status, extra_header, body) = handler(n).await;
                        let header = extra_header.map(|h| format!("{h}\r\n")).unwrap_or_default();
                        let resp = format!(
                            "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n{header}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = write_half.write_all(resp.as_bytes()).await;
                    });
                }
            });

            Self { url, hits }
        }

        fn hits(&self) -> u64 {
            self.hits.load(Ordering::SeqCst)
        }
    }

    struct MiniStub {
        url: String,
        hits: Arc<AtomicU64>,
    }

    impl MiniStub {
        fn start(handler: impl Fn(u64) -> (u16, Value) + Send + Sync + 'static) -> Self {
            use std::io::{BufRead, BufReader, Read, Write};
            use std::net::TcpListener;

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/v1", listener.local_addr().unwrap());
            let hits = Arc::new(AtomicU64::new(0));
            let hits_bg = hits.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            break;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0; len];
                    let _ = reader.read_exact(&mut body);
                    let n = hits_bg.fetch_add(1, Ordering::SeqCst) + 1;
                    let (status, resp) = handler(n);
                    let text = resp.to_string();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                        text.len()
                    );
                }
            });
            Self { url, hits }
        }

        fn count(&self) -> u64 {
            self.hits.load(Ordering::SeqCst)
        }
    }

    fn ok_body_str(text: &str) -> String {
        ok_body(text).to_string()
    }

    fn provider_at(url: &str) -> Provider {
        stub_provider(url)
    }

    fn stub_provider(url: &str) -> Provider {
        Provider {
            base_url: url.into(),
            model: "m".into(),
            api_key_env: None,
            diffusion: false,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: BTreeMap::new(),
            timeout_secs: Some(5),
            request_usage_cost: false,
        }
    }

    #[tokio::test]
    async fn failover_batch_skips_tripped_primary_in_wave_2_and_cuts_latency() {
        use futures::stream::{self, StreamExt};

        let primary = MockServer::start(|_| async {
            (503, None, json!({"error": "unavailable"}).to_string())
        })
        .await;
        let fallback = MockServer::start(|_| async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            (200, None, ok_body_str("ok"))
        })
        .await;

        let mut client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("fallback".into(), provider_at(&fallback.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 2;
        client.base_backoff_ms = 60;

        let started = Instant::now();
        let results: Vec<Completion> = stream::iter(0..16)
            .map(|_| {
                let c = client.clone();
                async move {
                    c.chat(&[Message::user("hi")], &ChatOptions::default())
                        .await
                        .unwrap()
                }
            })
            .buffer_unordered(8)
            .collect()
            .await;
        let elapsed = started.elapsed();

        assert_eq!(results.len(), 16);
        for c in &results {
            assert_eq!(c.provider, "fallback");
            assert_eq!(c.fell_back_from, vec!["primary"]);
        }

        // Wave 1 (8 concurrent jobs) sends at most 8 * 3 = 24 requests to primary.
        // Wave 2 (remaining 8 jobs) sends 0 requests to primary.
        let primary_hits = primary.hits();
        assert!(
            primary_hits <= 24,
            "expected Wave 2+ to send zero primary requests (<= 24 total), got {primary_hits}"
        );
        assert_eq!(fallback.hits(), 16);

        // Compare against a 2-wave baseline without circuit reuse (two separate clients).
        let primary_baseline = MockServer::start(|_| async {
            (503, None, json!({"error": "unavailable"}).to_string())
        })
        .await;
        let fallback_baseline = MockServer::start(|_| async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            (200, None, ok_body_str("ok"))
        })
        .await;
        let baseline_started = Instant::now();
        for _ in 0..2 {
            let mut wave_client = Client::new(
                vec![
                    ("primary".into(), provider_at(&primary_baseline.url)),
                    ("fallback".into(), provider_at(&fallback_baseline.url)),
                ],
                Ledger::new(None),
            );
            wave_client.max_retries = 2;
            wave_client.base_backoff_ms = 60;
            let _: Vec<Completion> = stream::iter(0..8)
                .map(|_| {
                    let c = wave_client.clone();
                    async move {
                        c.chat(&[Message::user("hi")], &ChatOptions::default())
                            .await
                            .unwrap()
                    }
                })
                .buffer_unordered(8)
                .collect()
                .await;
        }
        let baseline_elapsed = baseline_started.elapsed();
        assert_eq!(primary_baseline.hits(), 48);
        assert!(
            elapsed.as_secs_f64() < baseline_elapsed.as_secs_f64() * 0.55,
            "expected >45% latency reduction: circuit={elapsed:?} vs baseline={baseline_elapsed:?}"
        );
    }

    #[tokio::test]
    async fn auth_errors_stay_bypassed_longer_than_transient_errors() {
        let mode = Arc::new(AtomicU64::new(503));
        let mode_clone = Arc::clone(&mode);
        let primary = MockServer::start(move |_| {
            let status = mode_clone.load(Ordering::SeqCst) as u16;
            async move {
                if status == 200 {
                    (200, None, ok_body_str("primary-ok"))
                } else {
                    (status, None, json!({"error": "fail"}).to_string())
                }
            }
        })
        .await;
        let fallback =
            MockServer::start(|_| async { (200, None, ok_body_str("fallback-ok")) }).await;

        let mut client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("fallback".into(), provider_at(&fallback.url)),
            ],
            Ledger::new(None),
        )
        .with_circuit_config(CircuitConfig {
            auth_cooldown: Duration::from_millis(450),
            rate_limit_default_cooldown: Duration::from_millis(80),
            transient_base_cooldown: Duration::from_millis(80),
            transient_max_cooldown: Duration::from_millis(320),
        });
        client.max_retries = 0;

        // 1) Trip with transient 503.
        let c = client
            .chat(&[Message::user("1")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");
        assert_eq!(primary.hits(), 1);

        // Wait past transient cooldown (80ms) -> primary recovers.
        mode.store(200, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(110)).await;
        let c = client
            .chat(&[Message::user("2")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "primary");
        assert!(c.fell_back_from.is_empty());
        assert_eq!(primary.hits(), 2);

        // 2) Trip with persistent 401.
        mode.store(401, Ordering::SeqCst);
        let c = client
            .chat(&[Message::user("3")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");
        assert_eq!(primary.hits(), 3);

        // Even if primary becomes healthy, after 110ms (longer than transient cooldown)
        // it must still be bypassed because auth_cooldown is 450ms.
        mode.store(200, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(110)).await;
        let c = client
            .chat(&[Message::user("4")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");
        assert_eq!(c.fell_back_from, vec!["primary"]);
        assert_eq!(primary.hits(), 3);

        // After auth cooldown expires, probe succeeds and restores primary.
        tokio::time::sleep(Duration::from_millis(380)).await;
        let c = client
            .chat(&[Message::user("5")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "primary");
        assert_eq!(primary.hits(), 4);
    }

    #[tokio::test]
    async fn rate_limit_honors_retry_after_cooldown() {
        let mode = Arc::new(AtomicU64::new(429));
        let mode_clone = Arc::clone(&mode);
        let primary = MockServer::start(move |_| {
            let status = mode_clone.load(Ordering::SeqCst) as u16;
            async move {
                if status == 429 {
                    (
                        429,
                        Some("retry-after: 0.25".into()),
                        json!({"error": "rate limited"}).to_string(),
                    )
                } else {
                    (200, None, ok_body_str("primary-ok"))
                }
            }
        })
        .await;
        let fallback =
            MockServer::start(|_| async { (200, None, ok_body_str("fallback-ok")) }).await;

        let mut client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("fallback".into(), provider_at(&fallback.url)),
            ],
            Ledger::new(None),
        )
        .with_circuit_config(CircuitConfig {
            auth_cooldown: Duration::from_secs(300),
            rate_limit_default_cooldown: Duration::from_secs(30),
            transient_base_cooldown: Duration::from_secs(30),
            transient_max_cooldown: Duration::from_secs(120),
        });
        client.max_retries = 0;

        let c = client
            .chat(&[Message::user("1")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");
        assert_eq!(primary.hits(), 1);

        // Still inside 250ms Retry-After window -> skipped.
        mode.store(200, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let c = client
            .chat(&[Message::user("2")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");
        assert_eq!(primary.hits(), 1);

        // After 250ms Retry-After expires (even though default is 30s) -> probes and recovers.
        tokio::time::sleep(Duration::from_millis(230)).await;
        let c = client
            .chat(&[Message::user("3")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "primary");
        assert_eq!(primary.hits(), 2);
    }

    #[tokio::test]
    async fn concurrent_recovery_runs_single_flight_probe_then_restores_primary() {
        let mode = Arc::new(AtomicU64::new(503));
        let mode_clone = Arc::clone(&mode);
        let primary = MockServer::start(move |_| {
            let status = mode_clone.load(Ordering::SeqCst) as u16;
            async move {
                if status == 503 {
                    (503, None, json!({"error": "down"}).to_string())
                } else {
                    // Hold the probe open briefly so the other 7 concurrent callers see HalfOpen.
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    (200, None, ok_body_str("primary-recovered"))
                }
            }
        })
        .await;
        let fallback =
            MockServer::start(|_| async { (200, None, ok_body_str("fallback-ok")) }).await;

        let mut client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("fallback".into(), provider_at(&fallback.url)),
            ],
            Ledger::new(None),
        )
        .with_circuit_config(CircuitConfig {
            auth_cooldown: Duration::from_secs(300),
            rate_limit_default_cooldown: Duration::from_millis(60),
            transient_base_cooldown: Duration::from_millis(60),
            transient_max_cooldown: Duration::from_millis(240),
        });
        client.max_retries = 0;

        // Trip primary.
        let c = client
            .chat(&[Message::user("trip")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");
        assert_eq!(primary.hits(), 1);

        // Wait for cooldown expiry, then fire 8 parallel requests.
        mode.store(200, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(80)).await;

        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = client.clone();
            handles.push(tokio::spawn(async move {
                c.chat(&[Message::user("recover")], &ChatOptions::default())
                    .await
                    .unwrap()
            }));
        }
        let mut primary_answers = 0usize;
        let mut fallback_answers = 0usize;
        for h in handles {
            let comp = h.await.unwrap();
            if comp.provider == "primary" {
                primary_answers += 1;
                assert!(comp.fell_back_from.is_empty());
            } else {
                fallback_answers += 1;
                assert_eq!(comp.provider, "fallback");
                assert_eq!(comp.fell_back_from, vec!["primary"]);
            }
        }
        assert_eq!(primary_answers, 1, "exactly 1 request should probe primary");
        assert_eq!(
            fallback_answers, 7,
            "remaining 7 requests should use fallback while probe is in flight"
        );
        assert_eq!(primary.hits(), 2);

        // Subsequent requests now return to primary cleanly.
        let c = client
            .chat(&[Message::user("after")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "primary");
        assert!(c.fell_back_from.is_empty());
        assert_eq!(primary.hits(), 3);
    }

    #[tokio::test]
    async fn cancelled_probe_releases_half_open_slot_via_drop_guard() {
        let mode = Arc::new(AtomicU64::new(503));
        let mode_clone = Arc::clone(&mode);
        let probe_started = Arc::new(tokio::sync::Notify::new());
        let probe_started_clone = Arc::clone(&probe_started);
        let release_gate = Arc::new(tokio::sync::Notify::new());
        let release_gate_clone = Arc::clone(&release_gate);

        let primary = MockServer::start(move |n| {
            let status = mode_clone.load(Ordering::SeqCst) as u16;
            let probe_started = Arc::clone(&probe_started_clone);
            let release_gate = Arc::clone(&release_gate_clone);
            async move {
                if status == 503 {
                    (503, None, json!({"error": "down"}).to_string())
                } else if n == 2 {
                    // First probe hangs until released (we will cancel the caller future).
                    probe_started.notify_one();
                    release_gate.notified().await;
                    (200, None, ok_body_str("late"))
                } else {
                    (200, None, ok_body_str("recovered"))
                }
            }
        })
        .await;
        let fallback =
            MockServer::start(|_| async { (200, None, ok_body_str("fallback-ok")) }).await;

        let mut client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("fallback".into(), provider_at(&fallback.url)),
            ],
            Ledger::new(None),
        )
        .with_circuit_config(CircuitConfig {
            auth_cooldown: Duration::from_secs(300),
            rate_limit_default_cooldown: Duration::from_millis(50),
            transient_base_cooldown: Duration::from_millis(50),
            transient_max_cooldown: Duration::from_millis(200),
        });
        client.max_retries = 0;

        // Trip primary.
        let c = client
            .chat(&[Message::user("trip")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c.provider, "fallback");

        // Wait for cooldown to expire.
        mode.store(200, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(70)).await;

        // Start caller 1 (the probe) and wait until it actually reaches the primary server.
        let c1 = client.clone();
        let probe_task = tokio::spawn(async move {
            c1.chat(&[Message::user("probe")], &ChatOptions::default())
                .await
        });
        probe_started.notified().await;

        // While caller 1 is mid-probe, caller 2 must skip primary and use fallback.
        let c2 = client
            .chat(&[Message::user("concurrent")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c2.provider, "fallback");
        assert_eq!(c2.fell_back_from, vec!["primary"]);

        // Cancel caller 1 mid-probe and wait for task cancellation to drop ProbeGuard.
        probe_task.abort();
        let _ = probe_task.await;
        release_gate.notify_one();

        // Caller 3 must now be able to acquire the probe slot and recover primary.
        let c3 = client
            .chat(&[Message::user("next")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c3.provider, "primary");
        assert!(c3.fell_back_from.is_empty());
    }

    #[tokio::test]
    async fn all_candidates_open_attempts_earliest_expiring_first_without_panicking() {
        let p2_ok = Arc::new(AtomicU64::new(0));
        let p2_ok_clone = Arc::clone(&p2_ok);

        // Primary fails with 401 (long 5s cooldown).
        let primary =
            MockServer::start(|_| async { (401, None, json!({"error": "auth"}).to_string()) })
                .await;
        // Secondary fails with 503 (short 500ms cooldown), then recovers when flipped.
        let secondary = MockServer::start(move |_| {
            let ok = p2_ok_clone.load(Ordering::SeqCst) == 1;
            async move {
                if ok {
                    (200, None, ok_body_str("secondary-recovered"))
                } else {
                    (503, None, json!({"error": "down"}).to_string())
                }
            }
        })
        .await;

        let mut client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("secondary".into(), provider_at(&secondary.url)),
            ],
            Ledger::new(None),
        )
        .with_circuit_config(CircuitConfig {
            auth_cooldown: Duration::from_secs(5),
            rate_limit_default_cooldown: Duration::from_millis(500),
            transient_base_cooldown: Duration::from_millis(500),
            transient_max_cooldown: Duration::from_secs(2),
        });
        client.max_retries = 0;

        // First call trips both primary (5s) and secondary (500ms).
        let err = client
            .chat(&[Message::user("1")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::AllFailed { ref attempts } if attempts.len() == 2
        ));
        assert_eq!(primary.hits(), 1);
        assert_eq!(secondary.hits(), 1);

        // Both are now Open; secondary expires sooner than primary.
        // Flip secondary to healthy and verify Client attempts secondary first without hitting primary.
        p2_ok.store(1, Ordering::SeqCst);
        let comp = client
            .chat(&[Message::user("2")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(comp.provider, "secondary");
        assert_eq!(secondary.hits(), 2);
        assert_eq!(
            primary.hits(),
            1,
            "earliest-expiring candidate should be attempted first"
        );
    }

    #[tokio::test]
    async fn single_provider_bypasses_circuit_and_non_transport_propagates() {
        let solo = MockServer::start(|n| async move {
            if n == 1 || n == 2 {
                (503, None, json!({"error": "busy"}).to_string())
            } else {
                (200, None, ok_body_str("ok"))
            }
        })
        .await;

        let mut solo_client = Client::new(
            vec![("solo".into(), provider_at(&solo.url))],
            Ledger::new(None),
        );
        solo_client.max_retries = 0;
        assert!(solo_client
            .chat(&[Message::user("1")], &ChatOptions::default())
            .await
            .is_err());
        assert!(solo_client
            .chat(&[Message::user("2")], &ChatOptions::default())
            .await
            .is_err());
        let ok = solo_client
            .chat(&[Message::user("3")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(ok.provider, "solo");
        assert_eq!(solo.hits(), 3);

        // Non-transport HTTP 400 propagates immediately without tripping circuit or falling back.
        let primary =
            MockServer::start(|_| async { (400, None, json!({"error": "bad"}).to_string()) }).await;
        let fallback = MockServer::start(|_| async { (200, None, ok_body_str("fallback")) }).await;
        let client = Client::new(
            vec![
                ("primary".into(), provider_at(&primary.url)),
                ("fallback".into(), provider_at(&fallback.url)),
            ],
            Ledger::new(None),
        );
        let err = client
            .chat(&[Message::user("bad")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::Http { status: 400, .. }));
        assert_eq!(primary.hits(), 1);
        assert_eq!(fallback.hits(), 0);
    }

    fn ok_body(text: &str) -> Value {
        json!({
            "model": "m",
            "choices": [{ "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
        })
    }

    #[tokio::test]
    async fn expired_cooldown_retries_recovered_primary() {
        let primary = MiniStub::start(|n| {
            if n == 1 {
                (503, json!({"error": "down"}))
            } else {
                (200, ok_body("from primary"))
            }
        });
        let secondary = MiniStub::start(|_| (200, ok_body("from secondary")));

        let mut client = Client::new(
            vec![
                ("primary".into(), stub_provider(&primary.url)),
                ("secondary".into(), stub_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_millis(50);

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // First call fails on primary and falls back to secondary.
        let c1 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c1.provider, "secondary");
        assert_eq!(c1.fell_back_from, vec!["primary"]);
        assert_eq!(primary.count(), 1);
        assert_eq!(secondary.count(), 1);

        // Second call via cloned Client during cooldown skips primary completely.
        let cloned = client.clone();
        let c2 = cloned.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c2.provider, "secondary");
        assert_eq!(c2.fell_back_from, vec!["primary"]);
        assert_eq!(primary.count(), 1);
        assert_eq!(secondary.count(), 2);

        // After cooldown expires, Client retries and returns to the recovered primary.
        tokio::time::sleep(Duration::from_millis(75)).await;
        let c3 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c3.provider, "primary");
        assert!(c3.fell_back_from.is_empty());
        assert_eq!(primary.count(), 2);
        assert_eq!(secondary.count(), 2);

        // Subsequent calls continue using primary with cleared cooldown.
        let c4 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c4.provider, "primary");
        assert!(c4.fell_back_from.is_empty());
        assert_eq!(primary.count(), 3);
    }

    #[tokio::test]
    async fn all_candidates_in_cooldown_still_attempts_and_returns_error() {
        let p1 = MiniStub::start(|_| (503, json!({"error": "p1 down"})));
        let p2 = MiniStub::start(|_| (503, json!({"error": "p2 down"})));

        let mut client = Client::new(
            vec![
                ("p1".into(), stub_provider(&p1.url)),
                ("p2".into(), stub_provider(&p2.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_secs(30);

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // First call puts both candidates in cooldown.
        let err1 = client.chat(&msgs, &opts).await.unwrap_err();
        assert!(matches!(&err1, ProviderError::AllFailed { attempts } if attempts.len() == 2));
        assert_eq!(p1.count(), 1);
        assert_eq!(p2.count(), 1);

        // Second call with all candidates in cooldown ignores filtering and tries both.
        let err2 = client.chat(&msgs, &opts).await.unwrap_err();
        assert!(matches!(&err2, ProviderError::AllFailed { attempts } if attempts.len() == 2));
        assert_eq!(p1.count(), 2);
        assert_eq!(p2.count(), 2);
    }

    #[tokio::test]
    async fn non_transport_error_does_not_trigger_cooldown() {
        let primary = MiniStub::start(|n| {
            if n == 1 {
                (400, json!({"error": "bad request"}))
            } else {
                (200, ok_body("ok"))
            }
        });
        let secondary = MiniStub::start(|_| (200, ok_body("secondary")));

        let mut client = Client::new(
            vec![
                ("primary".into(), stub_provider(&primary.url)),
                ("secondary".into(), stub_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_secs(30);

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        let err = client.chat(&msgs, &opts).await.unwrap_err();
        assert!(matches!(err, ProviderError::Http { status: 400, .. }));
        assert_eq!(primary.count(), 1);
        assert_eq!(secondary.count(), 0);

        // Next call still hits primary because 400 did not cool it down.
        let c = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c.provider, "primary");
        assert!(c.fell_back_from.is_empty());
        assert_eq!(primary.count(), 2);
        assert_eq!(secondary.count(), 0);
    }

    #[test]
    fn summarize_http_body_extracts_json_and_strips_html_and_redacts_secrets() {
        assert_eq!(
            summarize_http_body(
                r#"{"error":{"message":"Invalid API key: sk-secret-9999","type":"auth"}}"#,
                Some("sk-secret-9999")
            ),
            "Invalid API key: [REDACTED]"
        );
        assert_eq!(summarize_http_body(r#"{"error":"busy"}"#, None), "busy");
        assert_eq!(
            summarize_http_body(r#"{"message":"Rate limit\n  exceeded"}"#, None),
            "Rate limit exceeded"
        );
        assert_eq!(
            summarize_http_body(
                "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
                None
            ),
            "502 Bad Gateway"
        );
        assert_eq!(
            summarize_http_body("<html><body><p>Oops</p></body></html>", None),
            "HTML error page"
        );
        assert_eq!(
            summarize_http_body("  plain\n\ttext   body  ", None),
            "plain text body"
        );
        assert_eq!(summarize_http_body("   ", None), "");
    }

    #[test]
    fn http_status_display_includes_plain_cause_and_hint() {
        let mk = |status: u16, body: &str| {
            ProviderError::Http {
                provider: "zenmux".into(),
                status,
                body: body.into(),
                base_url: "https://zenmux.ai/api/v1".into(),
                model: "inclusionai/llada2.1-flash".into(),
                api_key_env: Some("ZENMUX_API_KEY".into()),
            }
            .to_string()
        };

        let s401 = mk(401, "Invalid API key");
        assert!(s401.contains("HTTP 401"));
        assert!(s401.contains("authentication failed"));
        assert!(s401.contains("ZENMUX_API_KEY"));
        assert!(s401.contains("Invalid API key"));

        let s403 = mk(403, "Forbidden");
        assert!(s403.contains("HTTP 403"));
        assert!(s403.contains("ZENMUX_API_KEY"));

        let s402 = mk(402, "Insufficient credits");
        assert!(s402.contains("HTTP 402"));
        assert!(s402.contains("credits") || s402.contains("billing"));

        let s404 = mk(404, "No such model");
        assert!(s404.contains("HTTP 404"));
        assert!(s404.contains("inclusionai/llada2.1-flash"));
        assert!(s404.contains("https://zenmux.ai/api/v1"));

        let s429 = mk(429, "Too many requests");
        assert!(s429.contains("HTTP 429"));
        assert!(s429.contains("-j"));
        assert!(s429.contains("fallback"));

        let s408 = mk(408, "");
        assert!(s408.contains("HTTP 408"));
        assert!(s408.contains("timed out"));

        let s503 = mk(503, "Overloaded");
        assert!(s503.contains("HTTP 503"));
        assert!(s503.contains("Retry"));

        let s400 = mk(400, "context too long");
        assert!(s400.contains("HTTP 400"));
        assert!(s400.contains("prompt size"));
        assert!(s400.contains("extra"));
    }

    #[test]
    fn connect_malformed_and_budget_display_include_hints() {
        let local_refused = ProviderError::Connect {
            provider: "local".into(),
            url: "http://127.0.0.1:30000/v1/chat/completions".into(),
            model: "m".into(),
            api_key_env: None,
            kind: ConnectKind::Refused,
        }
        .to_string();
        assert!(local_refused.contains("connection refused"));
        assert!(local_refused.contains("MERCURY_LOCAL_URL"));
        assert!(!local_refused.contains("/chat/completions"));

        let dns = ProviderError::Connect {
            provider: "zenmux".into(),
            url: "https://zenmux.ai/api/v1/chat/completions".into(),
            model: "m".into(),
            api_key_env: Some("ZENMUX_API_KEY".into()),
            kind: ConnectKind::Dns,
        }
        .to_string();
        assert!(dns.contains("DNS"));
        assert!(dns.contains("base_url"));

        let tls = ProviderError::Connect {
            provider: "zenmux".into(),
            url: "https://zenmux.ai/api/v1/chat/completions".into(),
            model: "m".into(),
            api_key_env: Some("ZENMUX_API_KEY".into()),
            kind: ConnectKind::Tls,
        }
        .to_string();
        assert!(tls.contains("TLS"));
        assert!(tls.contains("certificates"));

        let timeout = ProviderError::Connect {
            provider: "zenmux".into(),
            url: "https://zenmux.ai/api/v1/chat/completions".into(),
            model: "m".into(),
            api_key_env: Some("ZENMUX_API_KEY".into()),
            kind: ConnectKind::Timeout,
        }
        .to_string();
        assert!(timeout.contains("timed out"));
        assert!(timeout.contains("timeout_secs"));

        let malformed = ProviderError::Malformed {
            provider: "zenmux".into(),
            base_url: "https://zenmux.ai/api/v1".into(),
            detail: "no choices in response".into(),
        }
        .to_string();
        assert!(malformed.contains("base_url"));
        assert!(malformed.contains("mercury doctor"));

        let budget = ProviderError::Budget {
            spent: 0.50,
            limit: 0.50,
        }
        .to_string();
        assert!(budget.contains("spend limit"));
        assert!(budget.contains("--max-cost"));
        assert!(budget.contains("max_cost_usd"));
    }

    #[test]
    fn all_failed_lists_every_attempt_in_order_without_duplicate_prefix() {
        let err = ProviderError::AllFailed {
            attempts: vec![
                (
                    "local".into(),
                    ProviderError::Connect {
                        provider: "local".into(),
                        url: "http://127.0.0.1:30000/v1/chat/completions".into(),
                        model: "m".into(),
                        api_key_env: None,
                        kind: ConnectKind::Refused,
                    },
                ),
                (
                    "zenmux".into(),
                    ProviderError::Http {
                        provider: "zenmux".into(),
                        status: 401,
                        body: "Invalid key".into(),
                        base_url: "https://zenmux.ai/api/v1".into(),
                        model: "m".into(),
                        api_key_env: Some("ZENMUX_API_KEY".into()),
                    },
                ),
            ],
        };
        let msg = err.to_string();
        assert!(msg.starts_with("all 2 providers failed:"));
        let local_pos = msg.find("- local: ").expect("local line");
        let zenmux_pos = msg.find("- zenmux: ").expect("zenmux line");
        assert!(local_pos < zenmux_pos);
        assert!(!msg.contains("- zenmux: zenmux:"));
        assert!(msg.contains("MERCURY_LOCAL_URL"));
        assert!(msg.contains("ZENMUX_API_KEY"));
    }

    #[tokio::test]
    async fn chat_returns_direct_error_for_single_provider_and_all_failed_for_multiple() {
        let dead1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url1 = format!("http://{}/v1", dead1.local_addr().unwrap());
        drop(dead1);

        let dead2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url2 = format!("http://{}/v1", dead2.local_addr().unwrap());
        drop(dead2);

        let mut p1 = provider();
        p1.base_url = url1;
        let mut p2 = provider();
        p2.base_url = url2;

        let mut single = Client::new(vec![("local".into(), p1.clone())], Ledger::new(None));
        single.max_retries = 0;
        let err = single
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::Connect {
                kind: ConnectKind::Refused,
                ..
            }
        ));

        let mut multi = Client::new(
            vec![("local".into(), p1), ("backup".into(), p2)],
            Ledger::new(None),
        );
        multi.max_retries = 0;
        let err = multi
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        match err {
            ProviderError::AllFailed { attempts } => {
                assert_eq!(attempts.len(), 2);
                assert_eq!(attempts[0].0, "local");
                assert_eq!(attempts[1].0, "backup");
            }
            other => panic!("expected AllFailed, got {other:?}"),
        }
    }
}
