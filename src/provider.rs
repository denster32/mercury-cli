//! OpenAI-compatible chat client with timeouts, jittered retries, `Retry-After`
//! support, provider fallback and a shared spend ledger.
#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use tokio::sync::Notify;

use crate::config::{Config, Provider};
use crate::keys::KeySource;
use crate::ops::ExecOverrides;
use crate::UsageError;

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
    #[error("{provider}: {}", fmt_http(provider, *status, body, base_url, model, api_key_env.as_deref(), *api_key_source))]
    Http {
        provider: String,
        status: u16,
        body: String,
        base_url: String,
        model: String,
        api_key_env: Option<String>,
        api_key_source: Option<KeySource>,
        structured_output_rejection: bool,
        retry_after_ms: Option<u64>,
    },
    #[error("{provider}: {}", fmt_malformed(base_url, detail))]
    Malformed {
        provider: String,
        base_url: String,
        detail: String,
    },
    #[error("{}", fmt_budget(*spent, *limit, *estimated))]
    Budget {
        spent: f64,
        limit: f64,
        estimated: Option<f64>,
    },
    #[error("cannot enforce spend limit for provider `{provider}`: token pricing or usage cost is unavailable")]
    UnpricedBudget { provider: String },
    #[error("{}", fmt_all_failed(attempts))]
    AllFailed {
        attempts: Vec<(String, ProviderError)>,
    },
    #[error("interrupted by {}", crate::ops::signal_label(*signal))]
    Cancelled { signal: u8 },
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
    url.strip_suffix("/chat/completions")
        .or_else(|| url.strip_suffix("/models"))
        .unwrap_or(url)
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
    api_key_source: Option<KeySource>,
) -> String {
    let detail = body.trim().trim_end_matches('.');
    let suffix = if detail.is_empty() {
        String::new()
    } else {
        format!(": {detail}")
    };
    match status {
        401 | 403 => {
            let hint = match (api_key_source, api_key_env) {
                (Some(KeySource::Store), _) => format!(
                    "The key from keys.json was rejected. Update it with `mercury keys set {provider}`."
                ),
                (Some(KeySource::Env) | None, Some(env_name)) => format!("Check ${env_name}."),
                (_, None) => format!("Configure api_key_env for {provider}."),
            };
            format!("authentication failed (HTTP {status}){suffix}. {hint}")
        }
        402 => format!(
            "account lacks credits or billing access (HTTP 402){suffix}. Top up your {provider} account or switch providers."
        ),
        404 => {
            let base_url = crate::config::redact_url(base_url);
            format!(
                "model or endpoint not found (HTTP 404){suffix}. Check model `{model}` and base_url `{base_url}`."
            )
        }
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
            "rejected the request (HTTP 400){suffix}. Check prompt size, `--schema` / `response_format` support, or `extra` fields."
        ),
        _ => format!(
            "returned HTTP {status}{suffix}. Check provider config or run `mercury doctor`."
        ),
    }
}

fn fmt_malformed(base_url: &str, detail: &str) -> String {
    let base_url = crate::config::redact_url(base_url);
    let d = detail.trim().trim_end_matches('.');
    format!(
        "returned an unreadable response ({d}). Check base_url `{base_url}` or run `mercury doctor`."
    )
}

fn fmt_budget(spent: f64, limit: f64, estimated: Option<f64>) -> String {
    match estimated {
        Some(est) => format!(
            "spend limit exceeded: estimated request cost ${est:.4} plus ${spent:.4} used exceeds ${limit:.4} limit. Raise --max-cost or max_cost_usd, or lower --max-tokens."
        ),
        None => format!(
            "spend limit reached: ${spent:.4} of ${limit:.4} used. Raise --max-cost or max_cost_usd to continue."
        ),
    }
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
            | ProviderError::AllFailed { .. }
            | ProviderError::Cancelled { .. } => false,
        }
    }

    /// Whether this error is an HTTP 400 rejecting `response_format` or structured outputs.
    pub fn is_structured_output_rejection(&self) -> bool {
        matches!(
            self,
            ProviderError::Http {
                status: 400,
                structured_output_rejection: true,
                ..
            }
        )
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
                api_key_source,
                ..
            } => fmt_http(
                provider,
                *status,
                body,
                base_url,
                model,
                api_key_env.as_deref(),
                *api_key_source,
            ),
            ProviderError::Malformed {
                base_url, detail, ..
            } => fmt_malformed(base_url, detail),
            ProviderError::Budget { .. }
            | ProviderError::UnpricedBudget { .. }
            | ProviderError::AllFailed { .. }
            | ProviderError::Cancelled { .. } => self.to_string(),
        }
    }
}

/// Receives text deltas as a streamed completion arrives.
///
/// `push` returns `true` when the delta produced visible output to the caller;
/// once visible output has been emitted, provider fallback is disabled so
/// output is never duplicated. `reset` clears any buffered filter state before
/// retrying with a fallback provider.
pub trait StreamSink: Send {
    fn push(&mut self, delta: &str) -> bool;

    fn reset(&mut self) {}
}

impl<F> StreamSink for F
where
    F: FnMut(&str) + Send,
{
    fn push(&mut self, delta: &str) -> bool {
        self(delta);
        !delta.is_empty()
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
    pub fn assistant(c: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: c.into(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ChatOptions {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stop: Vec<String>,
    pub response_format: Option<Value>,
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RequestEstimate {
    pub provider: String,
    pub model: String,
    pub diffusion: bool,
    pub prompt_tokens: u64,
    pub max_completion_tokens: u64,
    pub cost_usd: Option<f64>,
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
    /// True when this completion was served from the disk response cache.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached: bool,
}

impl Completion {
    pub fn truncated(&self) -> bool {
        self.finish_reason.as_deref() == Some("length")
    }
    pub fn tokens_per_sec(&self) -> Option<f64> {
        (self.latency_ms > 0 && self.usage.completion_tokens > 0)
            .then_some(self.usage.completion_tokens as f64 * 1000.0 / self.latency_ms as f64)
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
    parent: Option<Box<Reservation<'a>>>,
}

impl Reservation<'_> {
    pub fn commit(mut self, actual_usd: f64) {
        self.committed = true;
        if let Some(parent) = self.parent.take() {
            parent.commit(actual_usd);
        }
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
    parent: Option<Arc<Ledger>>,
}

impl Ledger {
    pub fn new(limit_usd: Option<f64>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(LedgerState::default()),
            limit_usd,
            parent: None,
        })
    }

    pub fn with_parent(limit_usd: Option<f64>, parent: Arc<Ledger>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(LedgerState::default()),
            limit_usd,
            parent: Some(parent),
        })
    }

    /// Effective finite spend ceiling across this ledger and any parent ledgers.
    pub fn ceiling_usd(&self) -> Option<f64> {
        let own = self
            .limit_usd
            .filter(|limit| !(limit.is_infinite() && limit.is_sign_positive()));
        let parent = self.parent.as_deref().and_then(Self::ceiling_usd);
        match (own, parent) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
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
        if let Some(parent) = &self.parent {
            parent.record(usd);
        }
    }
    pub fn check(&self) -> Result<(), ProviderError> {
        if let Some(limit) = self.limit_usd {
            let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let used = s.spent_micro_usd.saturating_add(s.reserved_micro_usd);
            if !crate::config::is_valid_positive_usd(limit) {
                return Err(ProviderError::Budget {
                    spent: used as f64 / 1e6,
                    limit,
                    estimated: None,
                });
            }
            let limit_micro = usd_to_micro(limit);
            if used >= limit_micro {
                return Err(ProviderError::Budget {
                    spent: used as f64 / 1e6,
                    limit,
                    estimated: None,
                });
            }
        }
        if let Some(parent) = &self.parent {
            parent.check()?;
        }
        Ok(())
    }
    pub fn reserve(&self, estimated_usd: f64) -> Result<Reservation<'_>, ProviderError> {
        let reserved_micro_usd = if let Some(limit) = self.limit_usd {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let used = s.spent_micro_usd.saturating_add(s.reserved_micro_usd);
            if !crate::config::is_valid_positive_usd(limit) {
                return Err(ProviderError::Budget {
                    spent: used as f64 / 1e6,
                    limit,
                    estimated: Some(estimated_usd),
                });
            }
            let limit_micro = usd_to_micro(limit);
            let est_micro = estimated_to_micro(estimated_usd);
            if used >= limit_micro
                || (used as u128).saturating_add(est_micro as u128) > limit_micro as u128
            {
                return Err(ProviderError::Budget {
                    spent: used as f64 / 1e6,
                    limit,
                    estimated: Some(estimated_usd),
                });
            }
            s.reserved_micro_usd = s.reserved_micro_usd.saturating_add(est_micro);
            est_micro
        } else {
            0
        };
        let mut res = Reservation {
            ledger: self,
            reserved_micro_usd,
            committed: false,
            parent: None,
        };
        if let Some(parent) = &self.parent {
            let parent_res = parent.reserve(estimated_usd)?;
            res.parent = Some(Box::new(parent_res));
        }
        Ok(res)
    }
}

/// Default duration to keep a provider circuit open after transport failures.
pub const DEFAULT_COOLDOWN: Duration = Duration::from_secs(30);

/// Consecutive transport failures required to trip a `Closed` circuit to `Open`
/// when a healthy fallback candidate is available.
const CIRCUIT_FAILURE_THRESHOLD: u32 = 2;

#[derive(Debug, Clone, Copy)]
enum CircuitState {
    Closed { consecutive_failures: u32 },
    Open { until: Instant },
    HalfOpen { probe_in_flight: bool },
}

struct CircuitTable {
    states: Mutex<Vec<CircuitState>>,
    notify: Vec<Notify>,
}

impl CircuitTable {
    fn new(len: usize) -> Self {
        Self {
            states: Mutex::new(vec![
                CircuitState::Closed {
                    consecutive_failures: 0
                };
                len
            ]),
            notify: (0..len).map(|_| Notify::new()).collect(),
        }
    }
}

/// RAII guard for a `HalfOpen` recovery probe permit.
///
/// Clearing `probe_in_flight` on drop guarantees that cancelled or dropped
/// futures never strand a provider in `HalfOpen`.
struct ProbeGuard {
    circuits: Option<Arc<CircuitTable>>,
    idx: usize,
}

impl ProbeGuard {
    fn none() -> Self {
        Self {
            circuits: None,
            idx: 0,
        }
    }

    fn probe(circuits: Arc<CircuitTable>, idx: usize) -> Self {
        Self {
            circuits: Some(circuits),
            idx,
        }
    }

    fn is_probe(&self) -> bool {
        self.circuits.is_some()
    }

    fn disarm(&mut self) {
        self.circuits = None;
    }
}

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        if let Some(circuits) = self.circuits.take() {
            let mut states = circuits.states.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(CircuitState::HalfOpen { probe_in_flight }) = states.get_mut(self.idx) {
                *probe_in_flight = false;
            }
        }
    }
}

enum AcquireOutcome {
    Skip,
    Attempt(ProbeGuard),
}

/// Default duration to retain learned provider capability downgrades.
pub const DEFAULT_CAPABILITY_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RfStage {
    None,
    JsonObject,
    JsonSchema,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CapabilityKey {
    base_url: String,
    model: String,
}

impl CapabilityKey {
    fn from_provider(provider: &Provider) -> Self {
        Self {
            base_url: provider.base_url.trim_end_matches('/').to_string(),
            model: provider.model.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CachedCapabilities {
    stream_options_supported: bool,
    max_rf_stage: RfStage,
    expires_at: Instant,
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    candidates: Vec<(String, Provider)>,
    config: Option<Arc<Config>>,
    candidate_keys: Arc<[Option<String>]>,
    candidate_key_sources: Arc<[Option<KeySource>]>,
    candidate_secrets: Arc<[String]>,
    pub ledger: Arc<Ledger>,
    pub max_retries: u32,
    pub base_backoff_ms: u64,
    pub extra: serde_json::Map<String, Value>,
    profile: Option<String>,
    pub cooldown: Duration,
    pub capability_ttl: Duration,
    circuits: Arc<CircuitTable>,
    logger: Option<Arc<crate::logs::RequestLogger>>,
    cache: Option<Arc<crate::cache::ResponseCache>>,
    pub verbose: bool,
    structured_cooldowns: Arc<Mutex<Vec<Option<Instant>>>>,
    capabilities: Arc<Mutex<HashMap<CapabilityKey, CachedCapabilities>>>,
    shutdown: Option<crate::ops::ShutdownRx>,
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
struct StreamEvent {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: Option<WireMessage>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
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

#[derive(Default)]
struct ParsedResponse {
    text: String,
    finish_reason: Option<String>,
    usage: Option<WireUsage>,
    model: Option<String>,
}

struct ErrorLogContext<'a> {
    provider: &'a str,
    model: &'a str,
    diffusion: bool,
    latency_ms: u64,
    fell_back_from: Vec<String>,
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

/// The API key (already resolved) plus any secret-bearing custom header
/// values configured for `provider`, for redaction.
fn provider_secrets(api_key: Option<&str>, provider: &Provider) -> Vec<String> {
    api_key
        .map(str::to_string)
        .into_iter()
        .chain(provider.header_secret_values())
        .collect()
}

/// Attach `provider`'s custom headers and its API key (in its configured
/// auth header and prefix, `Authorization: Bearer` by default) to `req`.
fn apply_provider_auth(
    mut req: reqwest::RequestBuilder,
    provider: &Provider,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    let mut header_map = reqwest::header::HeaderMap::new();
    for (k, v) in &provider.headers {
        if let (Ok(hname), Ok(mut hval)) = (
            reqwest::header::HeaderName::from_bytes(k.as_bytes()),
            reqwest::header::HeaderValue::from_str(v),
        ) {
            if crate::config::is_secret_key(k) {
                hval.set_sensitive(true);
            }
            header_map.insert(hname, hval);
        }
    }
    if let Some(key) = api_key {
        let auth_name = provider.effective_auth_header();
        let auth_raw = format!("{}{key}", provider.effective_auth_prefix());
        if let (Ok(hname), Ok(mut hval)) = (
            reqwest::header::HeaderName::from_bytes(auth_name.as_bytes()),
            reqwest::header::HeaderValue::from_str(&auth_raw),
        ) {
            hval.set_sensitive(true);
            header_map.insert(hname, hval);
        } else {
            if let Ok(hname) = reqwest::header::HeaderName::from_bytes(auth_name.as_bytes()) {
                header_map.remove(&hname);
            }
            req = req.header(auth_name, auth_raw);
        }
    }
    if !header_map.is_empty() {
        req = req.headers(header_map);
    }
    req
}

pub(crate) fn redact_secrets(mut text: String, secrets: &[String]) -> String {
    for secret in secrets {
        if secret.len() >= 4 && text.contains(secret.as_str()) {
            text = text.replace(secret.as_str(), "[REDACTED]");
        }
    }
    text
}

/// Maximum byte length for redacted upstream HTTP error bodies emitted in
/// `--verbose` mode on stderr.
const VERBOSE_BODY_MAX_BYTES: usize = 4096;

/// Redact URL userinfo, secret query parameters, and any configured provider secrets
/// before emitting a request URL in verbose traces or connection errors.
fn redact_trace_url(url: &str, secrets: &[String]) -> String {
    redact_secrets(crate::config::redact_url(url), secrets)
}

/// Redacted raw non-2xx HTTP error body paired with its concise single-line summary.
struct RedactedHttpBody {
    raw: String,
    summary: String,
}

/// Redact configured provider secrets from a raw non-2xx HTTP error body and produce
/// its single-line summary.
fn redact_http_error_body(raw_body: String, secrets: &[String]) -> RedactedHttpBody {
    let raw = redact_secrets(raw_body, secrets);
    let summary = summarize_http_body(&raw, secrets);
    RedactedHttpBody { raw, summary }
}

/// Redact any echoed API key, secret header values, or secret token patterns from a
/// raw upstream HTTP error body and cap its byte length for `--verbose` stderr diagnostics.
fn verbose_http_body(raw: &str, secrets: &[String]) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let redacted = crate::logs::redact_text(trimmed, secrets);
    truncate(&redacted, VERBOSE_BODY_MAX_BYTES)
}

/// Extract a concise, single-line summary from an upstream HTTP error body,
/// stripping JSON envelopes and HTML pages and redacting any echoed secrets.
fn summarize_http_body(raw: &str, secrets: &[String]) -> String {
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
    truncate(&redact_secrets(summary, secrets), 160)
}

const STRUCTURED_OUTPUT_SIGNALS: &[&str] = &[
    "response_format",
    "json_schema",
    "json_object",
    "structured output",
    "structured_output",
    "structured request",
    "guided_json",
    "grammar",
];

const STREAM_OPTIONS_SIGNALS: &[&str] = &[
    "stream_options",
    "stream options",
    "include_usage",
    "include usage",
];

fn contains_any_signal(text: &str, signals: &[&str]) -> bool {
    let lower = text.to_ascii_lowercase();
    signals.iter().any(|signal| lower.contains(signal))
}

fn http_400_matches_signals(redacted_raw: &str, summary: &str, signals: &[&str]) -> bool {
    if contains_any_signal(summary, signals) {
        return true;
    }
    let trimmed = redacted_raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        let mut fields: Vec<&str> = Vec::new();
        if let Some(err) = v.get("error") {
            if let Some(s) = err.as_str() {
                fields.push(s);
            } else {
                for key in ["param", "code", "type", "message"] {
                    if let Some(s) = err.get(key).and_then(Value::as_str) {
                        fields.push(s);
                    }
                }
            }
        }
        for key in ["param", "code", "type", "message", "detail"] {
            if let Some(s) = v.get(key).and_then(Value::as_str) {
                fields.push(s);
            }
        }
        if let Some(details) = v.get("detail").and_then(Value::as_array) {
            for item in details {
                if let Some(msg) = item.get("msg").and_then(Value::as_str) {
                    fields.push(msg);
                }
                if let Some(loc) = item.get("loc").and_then(Value::as_array) {
                    for part in loc {
                        if let Some(s) = part.as_str() {
                            fields.push(s);
                        }
                    }
                }
            }
        }
        return fields
            .into_iter()
            .any(|field| contains_any_signal(field, signals));
    }
    if !looks_like_html(trimmed) {
        return contains_any_signal(trimmed, signals);
    }
    false
}

/// Classify whether a redacted HTTP 400 error body indicates a `response_format`
/// or structured-output incompatibility (as opposed to an unrelated client error).
fn is_structured_output_http_400(redacted_raw: &str, summary: &str) -> bool {
    http_400_matches_signals(redacted_raw, summary, STRUCTURED_OUTPUT_SIGNALS)
}

/// Classify whether a redacted HTTP 400 error body indicates a `stream_options`
/// or `include_usage` incompatibility (as opposed to an unrelated client error).
fn is_stream_options_http_400(redacted_raw: &str, summary: &str) -> bool {
    http_400_matches_signals(redacted_raw, summary, STREAM_OPTIONS_SIGNALS)
}

struct ResolvedCandidateKeys {
    keys: Arc<[Option<String>]>,
    sources: Arc<[Option<KeySource>]>,
    secrets: Arc<[String]>,
}

impl Client {
    fn resolve_candidate_keys(candidates: &[(String, Provider)]) -> ResolvedCandidateKeys {
        let mut store: Option<std::collections::BTreeMap<String, String>> = None;
        let mut keys = Vec::with_capacity(candidates.len());
        let mut key_sources = Vec::with_capacity(candidates.len());
        let mut secrets = Vec::new();
        for (_, provider) in candidates {
            let resolved = provider.api_key_env.as_deref().and_then(|name| {
                if let Some(val) = std::env::var(name).ok().filter(|v| !v.trim().is_empty()) {
                    return Some((val, KeySource::Env));
                }
                let map = store.get_or_insert_with(crate::keys::load_default_keys);
                map.get(name)
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
                    .map(|v| (v, KeySource::Store))
            });
            let (key, source) = match resolved {
                Some((k, src)) => (Some(k), Some(src)),
                None => (None, None),
            };
            for secret in key.iter().cloned().chain(provider.header_secret_values()) {
                if !secret.is_empty() && !secrets.contains(&secret) {
                    secrets.push(secret);
                }
            }
            keys.push(key);
            key_sources.push(source);
        }
        ResolvedCandidateKeys {
            keys: Arc::from(keys),
            sources: Arc::from(key_sources),
            secrets: Arc::from(secrets),
        }
    }

    /// Build the default pooled HTTP client used by [`Client::new`].
    pub fn default_http_client() -> reqwest::Client {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .user_agent(concat!("mercury-cli/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("building HTTP client")
    }

    pub fn new(candidates: Vec<(String, Provider)>, ledger: Arc<Ledger>) -> Self {
        Self::new_with_http(Self::default_http_client(), candidates, ledger)
    }

    /// Build a client reusing an existing pooled `reqwest::Client`.
    pub fn new_with_http(
        http: reqwest::Client,
        candidates: Vec<(String, Provider)>,
        ledger: Arc<Ledger>,
    ) -> Self {
        let resolved = Self::resolve_candidate_keys(&candidates);
        let circuits = Arc::new(CircuitTable::new(candidates.len()));
        let structured_cooldowns = Arc::new(Mutex::new(vec![None; candidates.len()]));
        let capabilities = Arc::new(Mutex::new(HashMap::new()));
        Self {
            http,
            candidates,
            config: None,
            candidate_keys: resolved.keys,
            candidate_key_sources: resolved.sources,
            candidate_secrets: resolved.secrets,
            ledger,
            max_retries: 2,
            base_backoff_ms: 400,
            extra: serde_json::Map::new(),
            profile: None,
            cooldown: DEFAULT_COOLDOWN,
            capability_ttl: DEFAULT_CAPABILITY_TTL,
            circuits,
            logger: None,
            cache: None,
            verbose: false,
            structured_cooldowns,
            capabilities,
            shutdown: None,
        }
    }

    /// Attach shared configuration to this client for per-call provider resolution and status reporting.
    pub fn with_config(mut self, config: Arc<Config>) -> Self {
        self.config = Some(config);
        self
    }

    /// Shared configuration attached to this client, if any.
    pub fn config(&self) -> Option<&Config> {
        self.config.as_deref()
    }

    /// Attach an append-only JSONL request logger to this client.
    pub fn with_logger(mut self, logger: Option<Arc<crate::logs::RequestLogger>>) -> Self {
        self.logger = logger;
        self
    }

    /// Attach an opt-in disk response cache to this client.
    pub fn with_cache(mut self, cache: Option<Arc<crate::cache::ResponseCache>>) -> Self {
        self.cache = cache;
        self
    }

    /// Attach a shutdown channel so in-flight HTTP requests, response streams,
    /// and retry backoffs abort promptly on termination signals.
    pub fn with_shutdown(mut self, shutdown: Option<crate::ops::ShutdownRx>) -> Self {
        self.shutdown = shutdown;
        self
    }

    fn check_shutdown(&self) -> Result<(), ProviderError> {
        if let Some(signal) = crate::ops::shutdown_signal(self.shutdown.as_ref()) {
            return Err(ProviderError::Cancelled { signal });
        }
        Ok(())
    }

    async fn or_shutdown<F, T>(&self, fut: F) -> Result<T, ProviderError>
    where
        F: std::future::Future<Output = T>,
    {
        self.check_shutdown()?;
        let mut rx = self.shutdown.clone();
        tokio::select! {
            biased;
            signal = crate::ops::wait_for_shutdown(&mut rx) => Err(ProviderError::Cancelled { signal }),
            val = fut => Ok(val),
        }
    }

    fn trace(&self, args: std::fmt::Arguments<'_>) {
        if self.verbose {
            eprintln!("mercury: verbose: {args}");
        }
    }

    /// Build a single-provider, zero-retry client for diagnostic probes (`doctor`, `bench`).
    pub fn for_probe(
        name: String,
        provider: Provider,
        ledger: Arc<Ledger>,
        extra: &serde_json::Map<String, Value>,
        profile: Option<&str>,
    ) -> Self {
        let mut client = Self::new(vec![(name, provider)], ledger);
        client.max_retries = 0;
        client.extra = extra.clone();
        client.with_optional_profile(profile).unwrap_or(client)
    }

    pub fn candidates(&self) -> &[(String, Provider)] {
        &self.candidates
    }

    fn estimate_prompt_tokens(messages: &[Message]) -> u64 {
        let input_bytes: usize = messages
            .iter()
            .map(|m| m.role.len() + m.content.len())
            .sum();
        ((input_bytes as f64 / 3.5).ceil() as u64) + messages.len() as u64 * 4
    }

    fn estimate_completion_tokens(messages: &[Message], opts: &ChatOptions) -> u64 {
        let input_bytes: usize = messages
            .iter()
            .map(|m| m.role.len() + m.content.len())
            .sum();
        opts.max_tokens.unwrap_or_else(|| {
            // Match `tasks::completion_budget` when no explicit max_tokens cap is provided.
            let est = (input_bytes as f64 / 3.5 * 1.5) as u32 + 256;
            est.clamp(1024, 32_000)
        }) as u64
    }

    pub fn profile(&self) -> Option<&str> {
        self.profile.as_deref()
    }

    /// Return a scoped clone of this client that applies `profile` per request,
    /// sharing the HTTP pool, spend ledger, and provider cooldowns.
    pub fn with_profile(&self, profile: &str) -> anyhow::Result<Self> {
        crate::config::validate_profile(&self.candidates, profile)?;
        let mut next = self.clone();
        next.profile = Some(profile.to_string());
        Ok(next)
    }

    /// Return a scoped clone of this client when `profile` is present and
    /// non-empty, or a clone preserving the current profile otherwise.
    pub fn with_optional_profile(&self, profile: Option<&str>) -> anyhow::Result<Self> {
        match crate::config::normalize_profile(profile) {
            Some(p) => self.with_profile(p),
            None => Ok(self.clone()),
        }
    }

    /// Estimate worst-case USD cost for a request before dispatch.
    /// Returns `None` when the provider has no configured token prices.
    fn estimate_request_cost(
        provider: &Provider,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Option<f64> {
        let prompt_tokens = Self::estimate_prompt_tokens(messages);
        let completion_tokens = Self::estimate_completion_tokens(messages, opts);
        provider.estimate_cost(prompt_tokens, completion_tokens)
    }

    /// Estimate prompt tokens, max completion tokens, and worst-case USD cost
    /// for the first candidate provider without mutating the ledger or sending HTTP.
    pub fn estimate(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<RequestEstimate, ProviderError> {
        let (name, provider) = self
            .candidates
            .first()
            .ok_or_else(|| ProviderError::AllFailed {
                attempts: Vec::new(),
            })?;
        let prompt_tokens = Self::estimate_prompt_tokens(messages);
        let max_completion_tokens = Self::estimate_completion_tokens(messages, opts);
        let cost_usd = Self::estimate_request_cost(provider, messages, opts);
        Ok(RequestEstimate {
            provider: name.clone(),
            model: provider.model.clone(),
            diffusion: provider.diffusion,
            prompt_tokens,
            max_completion_tokens,
            cost_usd,
        })
    }

    /// Estimate a request and charge its worst-case cost against the spend ledger,
    /// enforcing `--max-cost` / `max_cost_usd` without sending any network request.
    pub fn dry_run_charge(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<RequestEstimate, ProviderError> {
        let est = self.estimate(messages, opts)?;
        let (name, provider) = &self.candidates[0];
        if self.ledger.limit_usd.is_some() {
            if let Some(estimated) = est.cost_usd {
                let res = self.ledger.reserve(estimated)?;
                res.commit(estimated);
            } else if provider.request_usage_cost {
                self.ledger.check()?;
            } else {
                return Err(ProviderError::UnpricedBudget {
                    provider: name.clone(),
                });
            }
        } else if let Some(estimated) = est.cost_usd {
            self.ledger.record(estimated);
        }
        Ok(est)
    }

    /// Estimate USD cost for a completed response when the server omitted `usage`.
    /// Returns `None` when the provider has no configured token prices.
    fn estimate_completion_cost(
        provider: &Provider,
        messages: &[Message],
        text: &str,
    ) -> Option<f64> {
        let prompt_tokens = Self::estimate_prompt_tokens(messages);
        let completion_tokens = (text.len() as f64 / 3.5).ceil() as u64;
        provider.estimate_cost(prompt_tokens, completion_tokens)
    }

    /// Mark `body` as streaming. Asks for usage in the final chunk unless the
    /// caller set `stream_options` themselves; `null` or `false` drops the field
    /// so it is never sent as a literal. Returns whether it was injected here.
    #[cfg_attr(not(test), allow(dead_code))]
    fn apply_stream_body(body: &mut Value) -> bool {
        Self::apply_stream_body_with_options(body, true)
    }

    fn apply_stream_body_with_options(body: &mut Value, inject_stream_options: bool) -> bool {
        let Some(obj) = body.as_object_mut() else {
            return false;
        };
        obj.insert("stream".into(), json!(true));
        match obj.get("stream_options") {
            None if inject_stream_options => {
                obj.insert("stream_options".into(), json!({ "include_usage": true }));
                true
            }
            None => false,
            Some(Value::Null) | Some(Value::Bool(false)) => {
                obj.remove("stream_options");
                false
            }
            Some(_) => false,
        }
    }

    /// Clone this client with a fresh spend ledger preserving `limit_usd`.
    pub fn with_fresh_ledger(&self) -> Self {
        Self {
            http: self.http.clone(),
            candidates: self.candidates.clone(),
            config: self.config.clone(),
            candidate_keys: self.candidate_keys.clone(),
            candidate_key_sources: self.candidate_key_sources.clone(),
            candidate_secrets: self.candidate_secrets.clone(),
            ledger: Ledger::new(self.ledger.limit_usd),
            max_retries: self.max_retries,
            base_backoff_ms: self.base_backoff_ms,
            extra: self.extra.clone(),
            profile: self.profile.clone(),
            cooldown: self.cooldown,
            capability_ttl: self.capability_ttl,
            circuits: self.circuits.clone(),
            logger: self.logger.clone(),
            cache: self.cache.clone(),
            verbose: self.verbose,
            structured_cooldowns: self.structured_cooldowns.clone(),
            capabilities: self.capabilities.clone(),
            shutdown: self.shutdown.clone(),
        }
    }

    /// Validate a per-call or per-job `max_cost` override against positivity,
    /// finiteness, and any explicit operator/server spend ceiling.
    pub fn validate_max_cost(requested: f64, ceiling: Option<f64>) -> anyhow::Result<()> {
        if !requested.is_finite() || requested <= 0.0 {
            return Err(
                UsageError::new("`max_cost` must be a finite number greater than 0").into(),
            );
        }
        if let Some(ceiling) = ceiling {
            if ceiling.is_finite() && requested > ceiling {
                return Err(UsageError::new(format!(
                    "`max_cost` (${requested:.4}) exceeds the configured spend ceiling (${ceiling:.4})"
                ))
                .into());
            }
        }
        Ok(())
    }

    /// Build a scoped client applying optional per-call `provider`, `model`, and
    /// `max_cost` overrides while reusing the HTTP pool, capability cache,
    /// response cache, and request logger. When `share_parent_ledger` is true,
    /// a per-job `max_cost` attaches a child ledger that also rolls spend up
    /// into `self.ledger`.
    pub fn with_routing_and_budget(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
        max_cost: Option<f64>,
        share_parent_ledger: bool,
    ) -> anyhow::Result<Self> {
        if let Some(limit) = max_cost {
            Self::validate_max_cost(limit, self.ledger.ceiling_usd())?;
        }
        if let Some(m) = model {
            if m.trim().is_empty() {
                return Err(UsageError::new("`model` must not be empty").into());
            }
        }
        if provider.is_none() && model.is_none() && max_cost.is_none() {
            return Ok(self.clone());
        }

        let (
            mut candidates,
            candidate_keys,
            candidate_key_sources,
            candidate_secrets,
            structured_cooldowns,
        ) = if let Some(name) = provider {
            let resolved = if let Some(cfg) = &self.config {
                cfg.candidates(Some(name))?
            } else if name == "auto" {
                self.candidates.clone()
            } else if let Some(found) = self.candidates.iter().find(|(n, _)| n == name) {
                vec![found.clone()]
            } else {
                return Err(UsageError::new(format!(
                    "unknown provider `{name}` (see `mercury providers`)"
                ))
                .into());
            };
            let resolved_keys = Self::resolve_candidate_keys(&resolved);
            let len = resolved.len();
            (
                resolved,
                resolved_keys.keys,
                resolved_keys.sources,
                resolved_keys.secrets,
                Arc::new(Mutex::new(vec![None; len])),
            )
        } else {
            (
                self.candidates.clone(),
                self.candidate_keys.clone(),
                self.candidate_key_sources.clone(),
                self.candidate_secrets.clone(),
                self.structured_cooldowns.clone(),
            )
        };

        if let Some(m) = model {
            for (_, p) in candidates.iter_mut() {
                p.apply_model_override(Some(m));
            }
        }

        let ledger = match max_cost {
            Some(limit) if share_parent_ledger => {
                Ledger::with_parent(Some(limit), Arc::clone(&self.ledger))
            }
            Some(limit) => Ledger::new(Some(limit)),
            None => Arc::clone(&self.ledger),
        };

        Ok(Self {
            http: self.http.clone(),
            candidates,
            config: self.config.clone(),
            candidate_keys,
            candidate_key_sources,
            candidate_secrets,
            ledger,
            max_retries: self.max_retries,
            base_backoff_ms: self.base_backoff_ms,
            extra: self.extra.clone(),
            profile: self.profile.clone(),
            cooldown: self.cooldown,
            capability_ttl: self.capability_ttl,
            circuits: self.circuits.clone(),
            logger: self.logger.clone(),
            cache: self.cache.clone(),
            verbose: self.verbose,
            structured_cooldowns,
            capabilities: self.capabilities.clone(),
            shutdown: self.shutdown.clone(),
        })
    }

    /// Build a scoped client for a single call applying `provider`, `model`,
    /// `max_cost`, and `profile` overrides.
    pub fn with_overrides(&self, overrides: &ExecOverrides) -> anyhow::Result<Self> {
        self.with_routing_and_budget(
            overrides.provider.as_deref(),
            overrides.model.as_deref(),
            overrides.max_cost,
            false,
        )?
        .with_optional_profile(overrides.profile.as_deref())
    }

    /// Build a scoped client for a batch job applying `provider`, `model`,
    /// `max_cost`, and `profile` overrides, rolling any per-job budget spend up
    /// into the parent batch ledger.
    pub fn with_job_overrides(&self, overrides: &ExecOverrides) -> anyhow::Result<Self> {
        self.with_routing_and_budget(
            overrides.provider.as_deref(),
            overrides.model.as_deref(),
            overrides.max_cost,
            true,
        )?
        .with_optional_profile(overrides.profile.as_deref())
    }

    fn candidate_secrets(&self) -> &[String] {
        &self.candidate_secrets
    }

    fn log_prompt_text(messages: &[Message]) -> String {
        let user_parts: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .collect();
        if !user_parts.is_empty() {
            user_parts.join("\n\n")
        } else {
            messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n\n")
        }
    }

    fn log_prompt_prefix(messages: &[Message], max_chars: usize) -> String {
        if max_chars == 0 {
            return String::new();
        }
        let has_user = messages.iter().any(|m| m.role == "user");
        let mut out = String::new();
        let mut remaining = max_chars;
        let mut first = true;
        for msg in messages.iter().filter(|m| !has_user || m.role == "user") {
            if !first {
                if remaining == 0 {
                    break;
                }
                let sep_chars = remaining.min(2);
                out.push_str(&"\n\n"[..sep_chars]);
                remaining -= sep_chars;
            }
            first = false;
            if remaining == 0 {
                break;
            }
            if let Some((idx, _)) = msg.content.char_indices().nth(remaining) {
                out.push_str(&msg.content[..idx]);
                break;
            }
            out.push_str(&msg.content);
            remaining -= msg.content.chars().count();
        }
        out
    }

    fn capture_prompt(
        logger: &crate::logs::RequestLogger,
        messages: &[Message],
        secrets: &[String],
    ) -> Option<String> {
        match logger.content_mode() {
            crate::config::LogContentMode::None => None,
            crate::config::LogContentMode::Preview => {
                let window = logger.preview_window_chars(secrets);
                if window == 0 {
                    logger.capture_text("", secrets)
                } else {
                    let prefix = Self::log_prompt_prefix(messages, window.saturating_add(1));
                    logger.capture_text(&prefix, secrets)
                }
            }
            crate::config::LogContentMode::Full => {
                logger.capture_text(&Self::log_prompt_text(messages), secrets)
            }
        }
    }

    fn log_completion(&self, messages: &[Message], c: &Completion) {
        let Some(logger) = &self.logger else {
            return;
        };
        let (prompt, response) = match logger.content_mode() {
            crate::config::LogContentMode::None => (None, None),
            _ => {
                let secrets = self.candidate_secrets();
                let prompt = Self::capture_prompt(logger, messages, secrets);
                let response = logger.capture_text(&c.text, secrets);
                (prompt, response)
            }
        };
        logger.record(&crate::logs::LogEntry {
            timestamp: crate::logs::now_utc_iso(),
            source: logger.source(),
            provider: c.provider.clone(),
            model: c.model.clone(),
            diffusion: c.diffusion,
            latency_ms: c.latency_ms,
            prompt_tokens: c.usage.prompt_tokens,
            completion_tokens: c.usage.completion_tokens,
            cost_usd: c.usage.cost_usd,
            finish_reason: c.finish_reason.clone(),
            fell_back_from: c.fell_back_from.clone(),
            cached: c.cached,
            status: crate::logs::LogStatus::Ok,
            error: None,
            error_code: None,
            retryable: None,
            http_status: None,
            retry_after_ms: None,
            prompt,
            response,
        });
    }

    fn log_error(&self, messages: &[Message], ctx: ErrorLogContext<'_>, err: &ProviderError) {
        let Some(logger) = &self.logger else {
            return;
        };
        let secrets = self.candidate_secrets();
        let prompt = Self::capture_prompt(logger, messages, secrets);
        let summary = truncate(
            &crate::logs::redact_text(&collapse_whitespace(&err.to_string()), secrets),
            512,
        );
        let info = crate::ErrorInfo::from_provider(err);
        logger.record(&crate::logs::LogEntry {
            timestamp: crate::logs::now_utc_iso(),
            source: logger.source(),
            provider: ctx.provider.to_string(),
            model: ctx.model.to_string(),
            diffusion: ctx.diffusion,
            latency_ms: ctx.latency_ms,
            prompt_tokens: 0,
            completion_tokens: 0,
            cost_usd: None,
            finish_reason: None,
            fell_back_from: ctx.fell_back_from,
            cached: false,
            status: crate::logs::LogStatus::Error,
            error: Some(summary),
            error_code: Some(info.error_code),
            retryable: Some(info.retryable),
            http_status: info.http_status,
            retry_after_ms: info.retry_after_ms,
            prompt,
            response: None,
        });
    }

    fn cached_capabilities(&self, key: &CapabilityKey) -> (bool, RfStage) {
        let now = Instant::now();
        let mut map = self.capabilities.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(key).copied() {
            if entry.expires_at > now {
                return (entry.stream_options_supported, entry.max_rf_stage);
            }
            map.remove(key);
        }
        (true, RfStage::JsonSchema)
    }

    fn record_stream_options_unsupported(&self, key: CapabilityKey) {
        if self.capability_ttl.is_zero() {
            return;
        }
        let now = Instant::now();
        let expires_at = now + self.capability_ttl;
        let mut map = self.capabilities.lock().unwrap_or_else(|e| e.into_inner());
        let max_rf_stage = map
            .get(&key)
            .filter(|e| e.expires_at > now)
            .map_or(RfStage::JsonSchema, |e| e.max_rf_stage);
        map.insert(
            key,
            CachedCapabilities {
                stream_options_supported: false,
                max_rf_stage,
                expires_at,
            },
        );
    }

    fn record_max_rf_stage(&self, key: CapabilityKey, stage: RfStage) {
        if self.capability_ttl.is_zero() {
            return;
        }
        let now = Instant::now();
        let expires_at = now + self.capability_ttl;
        let mut map = self.capabilities.lock().unwrap_or_else(|e| e.into_inner());
        let (stream_options_supported, prev_stage) = map
            .get(&key)
            .filter(|e| e.expires_at > now)
            .map_or((true, RfStage::JsonSchema), |e| {
                (e.stream_options_supported, e.max_rf_stage)
            });
        map.insert(
            key,
            CachedCapabilities {
                stream_options_supported,
                max_rf_stage: prev_stage.min(stage),
                expires_at,
            },
        );
    }

    fn structured_cooling_flags(&self, structured: bool, now: Instant) -> Vec<bool> {
        if !structured {
            return vec![false; self.candidates.len()];
        }
        let slots = self
            .structured_cooldowns
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .map(|until| until.is_some_and(|t| t > now))
            .collect()
    }

    fn is_available(state: CircuitState, now: Instant) -> bool {
        match state {
            CircuitState::Closed { .. } => true,
            CircuitState::Open { until } => until <= now,
            CircuitState::HalfOpen { probe_in_flight } => !probe_in_flight,
        }
    }

    fn is_available_for(state: CircuitState, structured_cooling: bool, now: Instant) -> bool {
        !structured_cooling && Self::is_available(state, now)
    }

    fn has_healthy_fallback(states: &[CircuitState], exclude_idx: usize, now: Instant) -> bool {
        states
            .iter()
            .enumerate()
            .any(|(j, &st)| j != exclude_idx && Self::is_available(st, now))
    }

    fn has_healthy_fallback_for(
        states: &[CircuitState],
        structured_cooling: &[bool],
        exclude_idx: usize,
        now: Instant,
    ) -> bool {
        states.iter().enumerate().any(|(j, &st)| {
            j != exclude_idx
                && Self::is_available_for(
                    st,
                    structured_cooling.get(j).copied().unwrap_or(false),
                    now,
                )
        })
    }

    fn has_healthy_after_for(
        states: &[CircuitState],
        structured_cooling: &[bool],
        idx: usize,
        now: Instant,
    ) -> bool {
        states.get(idx + 1..).is_some_and(|rest| {
            rest.iter().enumerate().any(|(offset, &st)| {
                Self::is_available_for(
                    st,
                    structured_cooling
                        .get(idx + 1 + offset)
                        .copied()
                        .unwrap_or(false),
                    now,
                )
            })
        })
    }

    fn next_fallback_candidate(&self, idx: usize, structured: bool) -> Option<&str> {
        let now = Instant::now();
        let structured_cooling = self.structured_cooling_flags(structured, now);
        let states = self
            .circuits
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.candidates[idx + 1..]
            .iter()
            .enumerate()
            .find(|(offset, _)| {
                let next_idx = idx + 1 + offset;
                let sc = structured_cooling.get(next_idx).copied().unwrap_or(false);
                states.get(next_idx).is_none_or(|&st| {
                    Self::is_available_for(st, sc, now)
                        || !Self::has_healthy_fallback_for(
                            &states,
                            &structured_cooling,
                            next_idx,
                            now,
                        )
                })
            })
            .map(|(_, (n, _))| n.as_str())
    }

    fn acquire_candidate(
        &self,
        idx: usize,
        has_attempted: bool,
        structured: bool,
    ) -> AcquireOutcome {
        if self.candidates.len() <= 1 {
            return AcquireOutcome::Attempt(ProbeGuard::none());
        }
        let now = Instant::now();
        let structured_cooling = self.structured_cooling_flags(structured, now);
        let mut states = self
            .circuits
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(&state) = states.get(idx) else {
            return AcquireOutcome::Attempt(ProbeGuard::none());
        };
        if structured_cooling.get(idx).copied().unwrap_or(false) {
            let can_skip = Self::has_healthy_fallback_for(&states, &structured_cooling, idx, now)
                && (Self::has_healthy_after_for(&states, &structured_cooling, idx, now)
                    || has_attempted);
            return if can_skip {
                AcquireOutcome::Skip
            } else {
                AcquireOutcome::Attempt(ProbeGuard::none())
            };
        }
        match state {
            CircuitState::Closed { .. } => AcquireOutcome::Attempt(ProbeGuard::none()),
            CircuitState::Open { until } if until <= now => {
                states[idx] = CircuitState::HalfOpen {
                    probe_in_flight: true,
                };
                AcquireOutcome::Attempt(ProbeGuard::probe(self.circuits.clone(), idx))
            }
            CircuitState::HalfOpen {
                probe_in_flight: false,
            } => {
                states[idx] = CircuitState::HalfOpen {
                    probe_in_flight: true,
                };
                AcquireOutcome::Attempt(ProbeGuard::probe(self.circuits.clone(), idx))
            }
            CircuitState::Open { .. }
            | CircuitState::HalfOpen {
                probe_in_flight: true,
            } => {
                let can_skip =
                    Self::has_healthy_fallback_for(&states, &structured_cooling, idx, now)
                        && (Self::has_healthy_after_for(&states, &structured_cooling, idx, now)
                            || has_attempted);
                if can_skip {
                    AcquireOutcome::Skip
                } else {
                    AcquireOutcome::Attempt(ProbeGuard::none())
                }
            }
        }
    }

    fn should_abort_retry(&self, idx: usize) -> bool {
        if self.candidates.len() <= 1 {
            return false;
        }
        let now = Instant::now();
        let states = self
            .circuits
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let is_open = matches!(states.get(idx), Some(CircuitState::Open { until }) if *until > now);
        is_open && Self::has_healthy_fallback(&states, idx, now)
    }

    fn record_attempt_failure(&self, idx: usize) {
        if self.candidates.len() <= 1 {
            return;
        }
        let now = Instant::now();
        let should_notify = {
            let mut states = self
                .circuits
                .states
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let has_fallback = Self::has_healthy_fallback(&states, idx, now);
            match states.get_mut(idx) {
                Some(CircuitState::Closed {
                    consecutive_failures,
                }) => {
                    *consecutive_failures = consecutive_failures.saturating_add(1);
                    if *consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD && has_fallback {
                        states[idx] = CircuitState::Open {
                            until: now + self.cooldown,
                        };
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };
        if should_notify {
            if let Some(notify) = self.circuits.notify.get(idx) {
                notify.notify_waiters();
            }
        }
    }

    fn open_circuit(&self, idx: usize) {
        if self.candidates.len() <= 1 {
            return;
        }
        let now = Instant::now();
        let should_notify = {
            let mut states = self
                .circuits
                .states
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match states.get(idx).copied() {
                Some(CircuitState::Open { until }) if until > now => false,
                Some(_) => {
                    states[idx] = CircuitState::Open {
                        until: now + self.cooldown,
                    };
                    true
                }
                None => false,
            }
        };
        if should_notify {
            if let Some(notify) = self.circuits.notify.get(idx) {
                notify.notify_waiters();
            }
        }
    }

    fn record_success(&self, idx: usize) {
        let mut states = self
            .circuits
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = states.get_mut(idx) {
            *slot = CircuitState::Closed {
                consecutive_failures: 0,
            };
        }
    }

    fn record_structured_cooldown(&self, idx: usize) {
        let until = Instant::now() + self.cooldown;
        let mut slots = self
            .structured_cooldowns
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.get_mut(idx) {
            *slot = Some(until);
        }
    }

    fn clear_structured_cooldown(&self, idx: usize) {
        let mut slots = self
            .structured_cooldowns
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.get_mut(idx) {
            *slot = None;
        }
    }

    /// Send one chat request, walking the provider list on transport failures.
    pub async fn chat(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Completion, ProviderError> {
        self.chat_inner(messages, opts, None).await
    }

    /// Like [`Client::chat`], but streams the reply (`stream: true`) and hands
    /// each text delta to `sink` as it arrives. Fallback to the next provider
    /// only happens before the first visible delta; once visible text has been
    /// emitted, a failure is returned as-is so output is never duplicated.
    /// Providers that ignore `stream` and answer with plain JSON are handled:
    /// the whole text is delivered to `sink` at once.
    pub async fn chat_stream(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
        sink: &mut dyn StreamSink,
    ) -> Result<Completion, ProviderError> {
        self.chat_inner(messages, opts, Some(sink)).await
    }

    async fn chat_inner(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
        mut sink: Option<&mut dyn StreamSink>,
    ) -> Result<Completion, ProviderError> {
        let started = Instant::now();
        self.check_shutdown()?;
        let structured = opts.response_format.is_some();
        let mut passed_over: Vec<String> = Vec::new();
        let mut failed: Vec<(String, ProviderError)> = Vec::new();
        let mut last_attempt: Option<(String, String, bool)> = None;
        for (idx, (name, provider)) in self.candidates.iter().enumerate() {
            self.check_shutdown()?;
            let mut guard = match self.acquire_candidate(idx, !failed.is_empty(), structured) {
                AcquireOutcome::Skip => {
                    self.trace(format_args!("skipping provider `{name}` (cooling down)"));
                    passed_over.push(name.clone());
                    continue;
                }
                AcquireOutcome::Attempt(g) => g,
            };
            let is_probe = guard.is_probe();
            last_attempt = Some((name.clone(), provider.model.clone(), provider.diffusion));
            let api_key = self.candidate_keys.get(idx).and_then(Option::as_deref);
            let cache_key = self.cache.as_ref().map(|cache| {
                cache.key_for_with_api_key(
                    name,
                    provider,
                    api_key,
                    messages,
                    opts,
                    self.profile.as_deref(),
                    &self.extra,
                )
            });
            if let (Some(cache), Some(key)) = (self.cache.as_ref(), cache_key.as_deref()) {
                if let Some(entry) = cache.get(key).await {
                    if let Some(outer) = sink.as_deref_mut() {
                        if !entry.text.is_empty() {
                            outer.push(&entry.text);
                        }
                    }
                    self.trace(format_args!(
                        "cache hit for provider `{name}` model={} key={}",
                        entry.model,
                        &key[..12.min(key.len())]
                    ));
                    guard.disarm();
                    self.record_success(idx);
                    if structured {
                        self.clear_structured_cooldown(idx);
                    }
                    let completion = Completion {
                        text: entry.text,
                        finish_reason: entry.finish_reason,
                        provider: name.clone(),
                        model: entry.model,
                        diffusion: provider.diffusion,
                        usage: Usage {
                            prompt_tokens: entry.prompt_tokens,
                            completion_tokens: entry.completion_tokens,
                            cost_usd: Some(0.0),
                        },
                        latency_ms: 0,
                        fell_back_from: passed_over,
                        cached: true,
                    };
                    self.log_completion(messages, &completion);
                    return Ok(completion);
                }
            }
            let preflight = if self.ledger.limit_usd.is_some() {
                if let Some(estimated) = Self::estimate_request_cost(provider, messages, opts) {
                    self.ledger.reserve(estimated).map(Some)
                } else if provider.request_usage_cost {
                    self.ledger.check().map(|()| None)
                } else {
                    Err(ProviderError::UnpricedBudget {
                        provider: name.clone(),
                    })
                }
            } else {
                Ok(None)
            };
            let reservation = match preflight {
                Ok(res) => res,
                Err(e) => {
                    passed_over.push(name.clone());
                    failed.push((name.clone(), e));
                    continue;
                }
            };
            let api_key_source = self.candidate_key_sources.get(idx).copied().flatten();
            let mut emitted = false;
            let result = match sink.as_deref_mut() {
                Some(outer) => {
                    struct TrackingSink<'a> {
                        inner: &'a mut dyn StreamSink,
                        emitted: &'a mut bool,
                    }
                    impl StreamSink for TrackingSink<'_> {
                        fn push(&mut self, delta: &str) -> bool {
                            let visible = self.inner.push(delta);
                            *self.emitted |= visible;
                            visible
                        }

                        fn reset(&mut self) {
                            self.inner.reset();
                        }
                    }
                    let mut track = TrackingSink {
                        inner: outer,
                        emitted: &mut emitted,
                    };
                    self.chat_one(
                        idx,
                        is_probe,
                        name,
                        provider,
                        api_key,
                        api_key_source,
                        messages,
                        opts,
                        reservation,
                        Some(&mut track),
                    )
                    .await
                }
                None => {
                    self.chat_one(
                        idx,
                        is_probe,
                        name,
                        provider,
                        api_key,
                        api_key_source,
                        messages,
                        opts,
                        reservation,
                        None,
                    )
                    .await
                }
            };
            match result {
                Ok(mut c) => {
                    guard.disarm();
                    self.record_success(idx);
                    if structured {
                        self.clear_structured_cooldown(idx);
                    }
                    if let (Some(cache), Some(key)) = (self.cache.as_ref(), cache_key.as_deref()) {
                        if !c.text.is_empty() && !c.truncated() {
                            if let Err(err) = cache.put(key, &c).await {
                                self.trace(format_args!(
                                    "cache write failed for provider `{name}`: {err}"
                                ));
                            }
                        }
                    }
                    c.fell_back_from = passed_over;
                    self.log_completion(messages, &c);
                    return Ok(c);
                }
                Err(e)
                    if (e.is_transport() || (structured && e.is_structured_output_rejection()))
                        && !emitted =>
                {
                    if let Some(outer) = sink.as_deref_mut() {
                        outer.reset();
                    }
                    if e.is_transport() {
                        guard.disarm();
                        self.open_circuit(idx);
                    } else if structured && e.is_structured_output_rejection() {
                        self.record_structured_cooldown(idx);
                    }
                    if self.verbose {
                        let next = self.next_fallback_candidate(idx, structured);
                        let reason =
                            redact_secrets(e.to_string(), &provider_secrets(api_key, provider));
                        match next {
                            Some(next_name) => self.trace(format_args!(
                                "provider `{name}` failed ({reason}); falling back to `{next_name}`"
                            )),
                            None => self.trace(format_args!(
                                "provider `{name}` failed ({reason}); no more fallback providers"
                            )),
                        }
                    }
                    passed_over.push(name.clone());
                    failed.push((name.clone(), e));
                }
                Err(e) => {
                    self.log_error(
                        messages,
                        ErrorLogContext {
                            provider: name,
                            model: &provider.model,
                            diffusion: provider.diffusion,
                            latency_ms: started.elapsed().as_millis() as u64,
                            fell_back_from: passed_over,
                        },
                        &e,
                    );
                    return Err(e);
                }
            }
        }
        let err = match failed.len() {
            0 => ProviderError::AllFailed { attempts: vec![] },
            1 => failed.pop().expect("one failure").1,
            _ => ProviderError::AllFailed { attempts: failed },
        };
        let (prov, model, diffusion) = last_attempt.unwrap_or_else(|| {
            self.candidates
                .first()
                .map(|(n, p)| (n.clone(), p.model.clone(), p.diffusion))
                .unwrap_or_else(|| ("unknown".into(), "unknown".into(), false))
        });
        if passed_over.last().is_some_and(|p| p == &prov) {
            passed_over.pop();
        }
        self.log_error(
            messages,
            ErrorLogContext {
                provider: &prov,
                model: &model,
                diffusion,
                latency_ms: started.elapsed().as_millis() as u64,
                fell_back_from: passed_over,
            },
            &err,
        );
        Err(err)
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
        if let Some(rf) = &opts.response_format {
            obj.insert("response_format".into(), rf.clone());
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

    fn map_connect_error(
        &self,
        name: &str,
        provider: &Provider,
        safe_url: String,
        secrets: &[String],
        err: &reqwest::Error,
    ) -> ProviderError {
        let err = ProviderError::Connect {
            provider: name.into(),
            url: safe_url,
            model: provider.model.clone(),
            api_key_env: provider.api_key_env.clone(),
            kind: ConnectKind::from_reqwest(err),
        };
        if self.verbose {
            let safe_err = redact_secrets(err.to_string(), secrets);
            self.trace(format_args!("request to `{name}` failed: {safe_err}"));
        }
        err
    }

    #[allow(clippy::too_many_arguments)]
    fn build_http_error(
        &self,
        name: &str,
        provider: &Provider,
        status: u16,
        body: RedactedHttpBody,
        secrets: &[String],
        api_key_source: Option<KeySource>,
        structured_output_rejection: bool,
        retry_after: Option<Duration>,
    ) -> ProviderError {
        if self.verbose {
            let detail = verbose_http_body(&body.raw, secrets);
            if !detail.is_empty() {
                self.trace(format_args!("HTTP {status} body from `{name}`: {detail}"));
            }
        }
        ProviderError::Http {
            provider: name.into(),
            status,
            body: body.summary,
            base_url: redact_trace_url(&provider.base_url, secrets),
            model: provider.model.clone(),
            api_key_env: provider.api_key_env.clone(),
            api_key_source,
            structured_output_rejection,
            retry_after_ms: retry_after.map(|d| d.as_millis() as u64),
        }
    }

    fn build_malformed_error(
        name: &str,
        provider: &Provider,
        secrets: &[String],
        detail: String,
    ) -> ProviderError {
        ProviderError::Malformed {
            provider: name.into(),
            base_url: redact_trace_url(&provider.base_url, secrets),
            detail: redact_secrets(detail, secrets),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn chat_one(
        &self,
        idx: usize,
        is_probe: bool,
        name: &str,
        provider: &Provider,
        api_key: Option<&str>,
        api_key_source: Option<KeySource>,
        messages: &[Message],
        opts: &ChatOptions,
        reservation: Option<Reservation<'_>>,
        mut sink: Option<&mut dyn StreamSink>,
    ) -> Result<Completion, ProviderError> {
        let url = format!(
            "{}/chat/completions",
            provider.base_url.trim_end_matches('/')
        );
        let profile_fields = self
            .profile
            .as_deref()
            .and_then(|name| provider.profiles.get(name));
        let mut body = if profile_fields.is_none() && self.extra.is_empty() {
            Self::build_body(provider, messages, opts)
        } else {
            let mut merged = opts.clone();
            let mut extra = serde_json::Map::new();
            if let Some(fields) = profile_fields {
                for (k, v) in fields {
                    extra.insert(k.clone(), toml_to_json(v));
                }
            }
            extra.extend(self.extra.clone());
            extra.extend(opts.extra.clone());
            merged.extra = extra;
            Self::build_body(provider, messages, &merged)
        };
        let cap_key = CapabilityKey::from_provider(provider);
        let (stream_options_supported, max_rf_stage) = self.cached_capabilities(&cap_key);
        let mut injected_stream_options = false;
        if sink.is_some() {
            injected_stream_options =
                Self::apply_stream_body_with_options(&mut body, stream_options_supported);
        }
        let mut rf_stage = if opts.response_format.is_some() {
            let requested_stage = match body
                .get("response_format")
                .and_then(|v| v.get("type"))
                .and_then(Value::as_str)
            {
                Some("json_schema") => RfStage::JsonSchema,
                Some(_) => RfStage::JsonObject,
                None => RfStage::None,
            };
            let clamped = requested_stage.min(max_rf_stage);
            if clamped != requested_stage {
                if let Some(obj) = body.as_object_mut() {
                    match clamped {
                        RfStage::JsonObject => {
                            obj.insert("response_format".into(), json!({ "type": "json_object" }));
                        }
                        RfStage::None => {
                            obj.remove("response_format");
                        }
                        RfStage::JsonSchema => {}
                    }
                }
            }
            clamped
        } else {
            RfStage::None
        };
        let timeout = Duration::from_secs(provider.timeout_secs.unwrap_or(120));
        let mut attempt = 0u32;
        loop {
            self.check_shutdown()?;
            let started = Instant::now();
            let secrets = provider_secrets(api_key, provider);
            let safe_url = redact_trace_url(&url, &secrets);
            if self.verbose {
                self.trace(format_args!(
                    "POST {safe_url} provider={name} model={} attempt={}",
                    provider.model,
                    attempt + 1
                ));
            }
            let req = apply_provider_auth(
                self.http.post(&url).timeout(timeout).json(&body),
                provider,
                api_key,
            );
            let result = self.or_shutdown(req.send()).await?;
            let (err, wait) = match result {
                Err(e) => {
                    let fast_fail = e.is_connect();
                    let err = self.map_connect_error(name, provider, safe_url, &secrets, &e);
                    // A refused connection will not heal in a few hundred ms; fail over fast.
                    if fast_fail {
                        return Err(err);
                    }
                    (err, None)
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let elapsed_ms = started.elapsed().as_millis();
                    self.trace(format_args!("HTTP {status} from `{name}` ({elapsed_ms}ms)"));
                    if resp.status().is_success() {
                        let is_sse = resp
                            .headers()
                            .get(reqwest::header::CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.contains("text/event-stream"));
                        if let (true, Some(sink)) = (is_sse, sink.as_deref_mut()) {
                            let parsed = self
                                .read_stream(name, provider, &secrets, resp, sink)
                                .await?;
                            let latency_ms = started.elapsed().as_millis() as u64;
                            return self.finish(
                                name,
                                provider,
                                Some(messages),
                                parsed,
                                latency_ms,
                                reservation,
                            );
                        }
                        let bytes = self.or_shutdown(resp.bytes()).await?.map_err(|e| {
                            Self::build_malformed_error(
                                name,
                                provider,
                                &secrets,
                                collapse_whitespace(&e.without_url().to_string()),
                            )
                        })?;
                        let latency_ms = started.elapsed().as_millis() as u64;
                        let c =
                            self.parse(name, provider, &secrets, &bytes, latency_ms, reservation)?;
                        if let Some(sink) = sink.as_deref_mut() {
                            if !c.text.is_empty() {
                                sink.push(&c.text);
                            }
                        }
                        return Ok(c);
                    }
                    let wait = retry_after(&resp);
                    let text = self.or_shutdown(resp.text()).await?.unwrap_or_default();
                    let err_body = redact_http_error_body(text, &secrets);
                    if status == 400
                        && injected_stream_options
                        && is_stream_options_http_400(&err_body.raw, &err_body.summary)
                    {
                        self.trace(format_args!(
                            "provider `{name}` returned HTTP 400; stripping `stream_options` and retrying"
                        ));
                        self.record_stream_options_unsupported(cap_key.clone());
                        if let Some(obj) = body.as_object_mut() {
                            obj.remove("stream_options");
                        }
                        injected_stream_options = false;
                        continue;
                    }
                    let structured_output_rejection = status == 400
                        && is_structured_output_http_400(&err_body.raw, &err_body.summary);
                    if structured_output_rejection && rf_stage != RfStage::None {
                        if let Some(obj) = body.as_object_mut() {
                            match rf_stage {
                                RfStage::JsonSchema => {
                                    self.trace(format_args!(
                                        "provider `{name}` returned HTTP 400; downgrading `response_format` from `json_schema` to `json_object` and retrying"
                                    ));
                                    obj.insert(
                                        "response_format".into(),
                                        json!({ "type": "json_object" }),
                                    );
                                    rf_stage = RfStage::JsonObject;
                                }
                                RfStage::JsonObject => {
                                    self.trace(format_args!(
                                        "provider `{name}` returned HTTP 400; removing `response_format` and retrying"
                                    ));
                                    obj.remove("response_format");
                                    rf_stage = RfStage::None;
                                }
                                RfStage::None => {}
                            }
                        }
                        self.record_max_rf_stage(cap_key.clone(), rf_stage);
                        continue;
                    }
                    let err = self.build_http_error(
                        name,
                        provider,
                        status,
                        err_body,
                        &secrets,
                        api_key_source,
                        structured_output_rejection,
                        wait,
                    );
                    if !(status == 408 || status == 429 || status >= 500) {
                        return Err(err);
                    }
                    (err, wait)
                }
            };
            if is_probe {
                return Err(err);
            }
            self.record_attempt_failure(idx);
            if attempt >= self.max_retries || self.should_abort_retry(idx) {
                return Err(err);
            }
            attempt += 1;
            let backoff = self.base_backoff_ms * 2u64.pow(attempt - 1);
            let jitter = rand::random_range(0..=backoff / 2 + 1);
            let delay = wait.unwrap_or(Duration::from_millis(backoff + jitter));
            let notified = self.circuits.notify[idx].notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.should_abort_retry(idx) {
                return Err(err);
            }
            self.trace(format_args!(
                "retrying `{name}` (attempt {attempt}/{}) after {}ms{}",
                self.max_retries,
                delay.as_millis(),
                if wait.is_some() { " (Retry-After)" } else { "" }
            ));
            self.or_shutdown(async {
                tokio::select! {
                    _ = tokio::time::sleep(delay) => {}
                    _ = &mut notified => {}
                }
            })
            .await?;
            if self.should_abort_retry(idx) {
                return Err(err);
            }
        }
    }

    fn parse(
        &self,
        name: &str,
        provider: &Provider,
        secrets: &[String],
        bytes: &[u8],
        latency_ms: u64,
        reservation: Option<Reservation<'_>>,
    ) -> Result<Completion, ProviderError> {
        let wire: WireResponse = serde_json::from_slice(bytes).map_err(|e| {
            Self::build_malformed_error(
                name,
                provider,
                secrets,
                format!(
                    "{e}; body starts: {}",
                    truncate(&collapse_whitespace(&String::from_utf8_lossy(bytes)), 120)
                ),
            )
        })?;
        let choice = wire.choices.into_iter().next().ok_or_else(|| {
            Self::build_malformed_error(name, provider, secrets, "no choices in response".into())
        })?;
        let parsed = ParsedResponse {
            text: choice
                .message
                .and_then(|m| m.content)
                .or(choice.text)
                .unwrap_or_default(),
            finish_reason: choice.finish_reason,
            usage: wire.usage,
            model: wire.model,
        };
        self.finish(name, provider, None, parsed, latency_ms, reservation)
    }

    /// Read a `text/event-stream` completion, forwarding deltas to `sink`.
    async fn read_stream(
        &self,
        name: &str,
        provider: &Provider,
        secrets: &[String],
        mut resp: reqwest::Response,
        sink: &mut dyn StreamSink,
    ) -> Result<ParsedResponse, ProviderError> {
        let malformed =
            |detail: String| Self::build_malformed_error(name, provider, secrets, detail);
        let mut buf: Vec<u8> = Vec::new();
        let mut parsed = ParsedResponse::default();
        let mut done = false;
        let mut saw_done = false;
        while !done {
            let chunk = self.or_shutdown(resp.chunk()).await?.map_err(|e| {
                malformed(format!(
                    "stream interrupted: {}",
                    collapse_whitespace(&e.without_url().to_string())
                ))
            })?;
            let at_eof = chunk.is_none();
            if let Some(chunk) = chunk {
                buf.extend_from_slice(&chunk);
            } else if !buf.is_empty() {
                buf.push(b'\n');
            }
            let mut cursor = 0;
            while let Some(rel) = buf[cursor..].iter().position(|&b| b == b'\n') {
                let raw = &buf[cursor..cursor + rel];
                cursor += rel + 1;
                let line = String::from_utf8_lossy(raw);
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    saw_done = true;
                    done = true;
                    break;
                }
                if data.is_empty() {
                    continue;
                }
                let ev: StreamEvent = serde_json::from_str(data).map_err(|e| {
                    malformed(format!(
                        "bad stream event ({e}): {}",
                        truncate(&collapse_whitespace(data), 120)
                    ))
                })?;
                if let Some(err) = ev.error {
                    let msg = err
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| err.to_string());
                    return Err(malformed(format!(
                        "stream error: {}",
                        truncate(&collapse_whitespace(&msg), 160)
                    )));
                }
                if ev.model.is_some() {
                    parsed.model = ev.model;
                }
                if ev.usage.is_some() {
                    parsed.usage = ev.usage;
                }
                for choice in ev.choices {
                    let delta = choice.delta.and_then(|d| d.content).or(choice.text);
                    if let Some(delta) = delta.filter(|d| !d.is_empty()) {
                        sink.push(&delta);
                        parsed.text.push_str(&delta);
                    }
                    if choice.finish_reason.is_some() {
                        parsed.finish_reason = choice.finish_reason;
                    }
                }
            }
            if cursor == buf.len() {
                buf.clear();
            } else if cursor > 0 {
                buf.drain(..cursor);
            }
            done |= at_eof;
        }
        if !saw_done && parsed.finish_reason.is_none() {
            return Err(malformed(
                "stream ended prematurely without [DONE] or finish_reason".into(),
            ));
        }
        Ok(parsed)
    }

    fn finish(
        &self,
        name: &str,
        provider: &Provider,
        messages: Option<&[Message]>,
        parsed: ParsedResponse,
        latency_ms: u64,
        reservation: Option<Reservation<'_>>,
    ) -> Result<Completion, ProviderError> {
        let usage = match parsed.usage {
            Some(u) => Usage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                cost_usd: u
                    .cost
                    .or_else(|| provider.estimate_cost(u.prompt_tokens, u.completion_tokens)),
            },
            None => Usage {
                cost_usd: messages
                    .and_then(|msgs| Self::estimate_completion_cost(provider, msgs, &parsed.text))
                    // A provider priced at zero costs nothing even when it omits usage.
                    .or_else(|| (provider.estimate_cost(1, 1) == Some(0.0)).then_some(0.0)),
                ..Usage::default()
            },
        };
        match (reservation, usage.cost_usd) {
            (Some(res), Some(c)) => res.commit(c),
            (Some(_), None) => {
                return Err(ProviderError::UnpricedBudget {
                    provider: name.into(),
                });
            }
            (None, Some(c)) => self.ledger.record(c),
            (None, None) if self.ledger.limit_usd.is_some() => {
                return Err(ProviderError::UnpricedBudget {
                    provider: name.into(),
                });
            }
            (None, None) => {}
        }
        Ok(Completion {
            text: parsed.text,
            finish_reason: parsed.finish_reason,
            provider: name.into(),
            model: parsed.model.unwrap_or_else(|| provider.model.clone()),
            diffusion: provider.diffusion,
            usage,
            latency_ms,
            fell_back_from: Vec::new(),
            cached: false,
        })
    }

    /// Query `GET {base_url}/models` on a single OpenAI-compatible provider.
    ///
    /// Applies a bounded 20-second default timeout unless `provider.timeout_secs` is set,
    /// attaches bearer authentication when configured, and redacts credentials from
    /// error messages and `--verbose` trace logs.
    pub async fn list_models(
        &self,
        name: &str,
        provider: &Provider,
    ) -> Result<ModelList, ProviderError> {
        let url = format!("{}/models", provider.base_url.trim_end_matches('/'));
        let timeout = Duration::from_secs(provider.timeout_secs.unwrap_or(20));
        let started = Instant::now();
        let (api_key, api_key_source) = match provider.api_key_with_source() {
            Some((key, source)) => (Some(key), Some(source)),
            None => (None, None),
        };
        let secrets = provider_secrets(api_key.as_deref(), provider);
        let safe_url = redact_trace_url(&url, &secrets);
        if self.verbose {
            self.trace(format_args!("GET {safe_url} provider={name}"));
        }
        let req = apply_provider_auth(
            self.http.get(&url).timeout(timeout),
            provider,
            api_key.as_deref(),
        );
        let resp = match self.or_shutdown(req.send()).await? {
            Ok(resp) => resp,
            Err(e) => {
                return Err(self.map_connect_error(name, provider, safe_url, &secrets, &e));
            }
        };
        let status = resp.status().as_u16();
        let latency_ms = started.elapsed().as_millis() as u64;
        self.trace(format_args!("HTTP {status} from `{name}` ({latency_ms}ms)"));
        if !resp.status().is_success() {
            let wait = retry_after(&resp);
            let text = self.or_shutdown(resp.text()).await?.unwrap_or_default();
            let err_body = redact_http_error_body(text, &secrets);
            return Err(self.build_http_error(
                name,
                provider,
                status,
                err_body,
                &secrets,
                api_key_source,
                false,
                wait,
            ));
        }
        let bytes = self.or_shutdown(resp.bytes()).await?.map_err(|e| {
            Self::build_malformed_error(
                name,
                provider,
                &secrets,
                collapse_whitespace(&e.without_url().to_string()),
            )
        })?;
        let parsed: ModelsResponse = serde_json::from_slice(&bytes).map_err(|e| {
            Self::build_malformed_error(
                name,
                provider,
                &secrets,
                format!("invalid /models response: {e}"),
            )
        })?;
        let mut models: Vec<String> = parsed
            .data
            .into_iter()
            .map(|entry| entry.id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect();
        models.sort();
        models.dedup();
        Ok(ModelList { models, latency_ms })
    }
}

/// Result of querying a provider's OpenAI-compatible `GET /models` endpoint.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelList {
    pub models: Vec<String>,
    pub latency_ms: u64,
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{ok_completion_body, stub_provider, MockServer};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn provider() -> Provider {
        let mut p = stub_provider("http://x/v1");
        p.model = "m".into();
        p.extra.insert("steps".into(), toml::Value::Integer(32));
        p.request_usage_cost = true;
        p
    }

    #[test]
    fn stream_body_respects_stream_options_overrides() {
        let msgs = [Message::user("hi")];

        let mut body = Client::build_body(&provider(), &msgs, &ChatOptions::default());
        assert!(Client::apply_stream_body(&mut body));
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"], json!({ "include_usage": true }));

        let mut opts = ChatOptions::default();
        opts.extra.insert("stream_options".into(), Value::Null);
        let mut body = Client::build_body(&provider(), &msgs, &opts);
        assert!(!Client::apply_stream_body(&mut body));
        assert_eq!(body["stream"], true);
        assert!(body.get("stream_options").is_none());

        let mut p = provider();
        p.extra
            .insert("stream_options".into(), toml::Value::Boolean(false));
        let mut body = Client::build_body(&p, &msgs, &ChatOptions::default());
        assert!(!Client::apply_stream_body(&mut body));
        assert!(body.get("stream_options").is_none());

        let mut opts = ChatOptions::default();
        opts.extra
            .insert("stream_options".into(), json!({ "include_usage": false }));
        let mut body = Client::build_body(&p, &msgs, &opts);
        assert!(!Client::apply_stream_body(&mut body));
        assert_eq!(body["stream_options"], json!({ "include_usage": false }));
    }

    #[test]
    fn zero_priced_finish_without_usage_commits_zero() {
        let mut p = provider();
        p.price_in_per_mtok = Some(0.0);
        p.price_out_per_mtok = Some(0.0);
        let ledger = Ledger::new(Some(0.01));
        let res = ledger.reserve(0.0).unwrap();
        let client = Client::new(vec![("local".into(), p.clone())], ledger.clone());
        let c = client
            .finish(
                "local",
                &p,
                None,
                ParsedResponse {
                    text: "hi".into(),
                    finish_reason: Some("stop".into()),
                    usage: None,
                    model: None,
                },
                10,
                Some(res),
            )
            .unwrap();
        assert_eq!(c.usage.cost_usd, Some(0.0));
        assert!(ledger.reserved().abs() < 1e-9);
        assert!(ledger.spent().abs() < 1e-9);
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
        assert!(body.get("response_format").is_none());
    }

    #[test]
    fn body_serializes_response_format_when_present() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "output",
                "strict": true,
                "schema": { "type": "object" }
            }
        });
        let opts = ChatOptions {
            response_format: Some(rf.clone()),
            ..Default::default()
        };
        let body = Client::build_body(&provider(), &[Message::user("hi")], &opts);
        assert_eq!(body["response_format"], rf);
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
    fn ledger_fails_closed_on_non_finite_and_non_positive_limits() {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -1.0] {
            let l = Ledger::new(Some(bad));
            assert!(
                matches!(l.check(), Err(ProviderError::Budget { .. })),
                "expected check() Budget error for limit {bad:?}"
            );
            assert!(
                matches!(l.reserve(0.0), Err(ProviderError::Budget { .. })),
                "expected reserve() Budget error for limit {bad:?}"
            );
        }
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
        let mut p = provider();
        p.request_usage_cost = false;
        let client = Client::new(vec![("custom".into(), p)], Ledger::new(Some(1.0)));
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
        let err = client.parse("p", &p, &[], body, 10, Some(res)).unwrap_err();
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
        let mut p = provider();
        let mut fast = std::collections::BTreeMap::new();
        fast.insert("steps".into(), toml::Value::Integer(8));
        p.profiles.insert("fast".into(), fast);
        let client = Client::new(vec![("p".into(), p)], ledger)
            .with_profile("fast")
            .unwrap();
        let fresh = client.with_fresh_ledger();
        assert_eq!(fresh.ledger.limit_usd, Some(0.05));
        assert_eq!(fresh.ledger.spent(), 0.0);
        assert!(fresh.ledger.check().is_ok());
        assert_eq!(fresh.candidates().len(), 1);
        assert_eq!(fresh.profile(), Some("fast"));
        assert_eq!(fresh.max_retries, client.max_retries);
        assert_eq!(fresh.base_backoff_ms, client.base_backoff_ms);
        // Recording on the fresh ledger does not affect the original.
        fresh.ledger.record(0.02);
        assert!((client.ledger.spent() - 0.04).abs() < 1e-9);
        assert!((fresh.ledger.spent() - 0.02).abs() < 1e-9);
    }

    #[test]
    fn client_with_profile_validates_and_shares_ledger_without_mutating_candidates() {
        let mut p = provider();
        p.extra.insert("steps".into(), toml::Value::Integer(32));
        let mut fast = std::collections::BTreeMap::new();
        fast.insert("steps".into(), toml::Value::Integer(8));
        p.profiles.insert("fast".into(), fast);
        let mut careful = std::collections::BTreeMap::new();
        careful.insert("steps".into(), toml::Value::Integer(64));
        p.profiles.insert("careful".into(), careful);

        let base = Client::new(vec![("p".into(), p)], Ledger::new(Some(1.0)));
        assert_eq!(base.profile(), None);

        let fast_client = base.with_profile("fast").unwrap();
        assert_eq!(fast_client.profile(), Some("fast"));
        // Base candidate extra remains unmutated.
        assert_eq!(
            fast_client.candidates()[0].1.extra.get("steps"),
            Some(&toml::Value::Integer(32))
        );
        // Switching from one profile to another shares the ledger and replaces the profile.
        let careful_client = fast_client.with_profile("careful").unwrap();
        assert_eq!(careful_client.profile(), Some("careful"));
        assert_eq!(base.profile(), None);
        careful_client.ledger.record(0.10);
        assert!((base.ledger.spent() - 0.10).abs() < 1e-9);

        let err = base.with_profile("turbo").err().unwrap().to_string();
        assert!(err.contains("unknown profile `turbo`"), "got: {err}");
        assert!(err.contains("p.careful"), "got: {err}");
        assert!(err.contains("p.fast"), "got: {err}");
    }

    #[test]
    fn client_with_optional_profile_handles_none_empty_override_and_unknown() {
        let mut p = provider();
        let mut fast = std::collections::BTreeMap::new();
        fast.insert("steps".into(), toml::Value::Integer(8));
        p.profiles.insert("fast".into(), fast);
        let mut careful = std::collections::BTreeMap::new();
        careful.insert("steps".into(), toml::Value::Integer(64));
        p.profiles.insert("careful".into(), careful);

        let base = Client::new(vec![("p".into(), p)], Ledger::new(Some(1.0)));

        // None and empty strings keep the current profile (None on base) and share the ledger.
        let from_none = base.with_optional_profile(None).unwrap();
        assert_eq!(from_none.profile(), None);
        let from_empty = base.with_optional_profile(Some("")).unwrap();
        assert_eq!(from_empty.profile(), None);
        from_empty.ledger.record(0.05);
        assert!((base.ledger.spent() - 0.05).abs() < 1e-9);

        // Non-empty valid profile scopes the client; None and "" inherit that parent profile.
        let fast_client = base.with_optional_profile(Some("fast")).unwrap();
        assert_eq!(fast_client.profile(), Some("fast"));
        assert_eq!(
            fast_client.with_optional_profile(None).unwrap().profile(),
            Some("fast")
        );
        assert_eq!(
            fast_client
                .with_optional_profile(Some(""))
                .unwrap()
                .profile(),
            Some("fast")
        );

        // A valid override replaces the parent profile without mutating it and shares the ledger.
        let careful_client = fast_client.with_optional_profile(Some("careful")).unwrap();
        assert_eq!(careful_client.profile(), Some("careful"));
        assert_eq!(fast_client.profile(), Some("fast"));
        careful_client.ledger.record(0.10);
        assert!((base.ledger.spent() - 0.15).abs() < 1e-9);

        // Unknown non-empty profile fails with the same validation error.
        let err = base
            .with_optional_profile(Some("turbo"))
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("unknown profile `turbo`"), "got: {err}");
        assert!(err.contains("p.careful"), "got: {err}");
        assert!(err.contains("p.fast"), "got: {err}");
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
            api_key_source: None,
            structured_output_rejection: false,
            retry_after_ms: None,
        };
        assert!(!e.is_transport());
        assert!(!e.is_structured_output_rejection());
        let e = ProviderError::Http {
            provider: "p".into(),
            status: 400,
            body: "response_format unsupported".into(),
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
            api_key_source: None,
            structured_output_rejection: true,
            retry_after_ms: None,
        };
        assert!(!e.is_transport());
        assert!(e.is_structured_output_rejection());
        let e = ProviderError::Http {
            provider: "p".into(),
            status: 503,
            body: String::new(),
            base_url: "http://x/v1".into(),
            model: "m".into(),
            api_key_env: None,
            api_key_source: None,
            structured_output_rejection: false,
            retry_after_ms: None,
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

    fn cooldown_provider(url: &str) -> Provider {
        let mut p = stub_provider(url);
        p.model = "m".into();
        p.diffusion = false;
        p.timeout_secs = Some(5);
        p
    }

    #[tokio::test]
    async fn expired_cooldown_retries_recovered_primary() {
        let primary = MockServer::start(|n| {
            if n == 1 {
                (503, json!({"error": "down"}))
            } else {
                (200, ok_completion_body("from primary"))
            }
        });
        let secondary = MockServer::start_ok("from secondary");

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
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
        let p1 = MockServer::start(|_| (503, json!({"error": "p1 down"})));
        let p2 = MockServer::start(|_| (503, json!({"error": "p2 down"})));

        let mut client = Client::new(
            vec![
                ("p1".into(), cooldown_provider(&p1.url)),
                ("p2".into(), cooldown_provider(&p2.url)),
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
        let primary = MockServer::start(|n| {
            if n == 1 {
                (400, json!({"error": "bad request"}))
            } else {
                (200, ok_completion_body("ok"))
            }
        });
        let secondary = MockServer::start_ok("secondary");

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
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

    struct ConcurrentStub {
        url: String,
        hits: Arc<AtomicU64>,
    }

    impl ConcurrentStub {
        fn start_raw(
            handler: impl Fn(u64) -> (u16, &'static str, String) + Send + Sync + 'static,
        ) -> Self {
            use std::io::{BufRead, BufReader, Read, Write};
            use std::net::TcpListener;

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/v1", listener.local_addr().unwrap());
            let hits = Arc::new(AtomicU64::new(0));
            let hits_bg = hits.clone();
            let handler = Arc::new(handler);
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    let hits_conn = hits_bg.clone();
                    let handler_conn = handler.clone();
                    std::thread::spawn(move || {
                        let Ok(cloned) = stream.try_clone() else {
                            return;
                        };
                        let mut reader = BufReader::new(cloned);
                        let mut len = 0usize;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                                break;
                            }
                            if let Some(v) =
                                line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                len = v.trim().parse().unwrap_or(0);
                            }
                            if line == "\r\n" {
                                break;
                            }
                        }
                        let mut body = vec![0; len];
                        let _ = reader.read_exact(&mut body);
                        let n = hits_conn.fetch_add(1, Ordering::SeqCst) + 1;
                        let (status, content_type, text) = handler_conn(n);
                        let _ = write!(
                            stream,
                            "HTTP/1.1 {status} X\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                            text.len()
                        );
                    });
                }
            });
            Self { url, hits }
        }

        fn start(handler: impl Fn(u64) -> (u16, Value) + Send + Sync + 'static) -> Self {
            Self::start_raw(move |n| {
                let (status, val) = handler(n);
                (status, "application/json", val.to_string())
            })
        }

        fn count(&self) -> u64 {
            self.hits.load(Ordering::SeqCst)
        }
    }

    #[tokio::test]
    async fn concurrent_chat_failover_bounds_primary_hits_and_aborts_backoff() {
        let primary = ConcurrentStub::start(|_| (503, json!({"error": "unavailable"})));
        let secondary = ConcurrentStub::start(|_| (200, ok_completion_body("from secondary")));

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 2;
        client.base_backoff_ms = 500;
        client.cooldown = Duration::from_secs(30);

        let started = Instant::now();
        let tasks = (0..8).map(|_| {
            let c = client.with_fresh_ledger();
            async move {
                c.chat(&[Message::user("hi")], &ChatOptions::default())
                    .await
                    .unwrap()
            }
        });
        let results = futures::future::join_all(tasks).await;
        let elapsed = started.elapsed();

        for r in results {
            assert_eq!(r.provider, "secondary");
            assert_eq!(r.fell_back_from, vec!["primary"]);
        }
        assert!(
            primary.count() >= 2 && primary.count() <= 8,
            "expected 2..=8 primary hits, got {}",
            primary.count()
        );
        assert_eq!(secondary.count(), 8);
        assert!(
            elapsed < Duration::from_millis(450),
            "expected sleeping retries to abort immediately, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn concurrent_chat_stream_failover_bounds_primary_hits_without_duplicate_deltas() {
        let primary = ConcurrentStub::start(|_| (503, json!({"error": "unavailable"})));
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let secondary =
            ConcurrentStub::start_raw(move |_| (200, "text/event-stream", sse_body.to_string()));

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 2;
        client.base_backoff_ms = 500;
        client.cooldown = Duration::from_secs(30);

        let started = Instant::now();
        let tasks = (0..8).map(|_| {
            let c = client.with_fresh_ledger();
            async move {
                let mut streamed = String::new();
                let mut sink = |d: &str| streamed.push_str(d);
                let comp = c
                    .chat_stream(&[Message::user("hi")], &ChatOptions::default(), &mut sink)
                    .await
                    .unwrap();
                (comp, streamed)
            }
        });
        let results = futures::future::join_all(tasks).await;
        let elapsed = started.elapsed();

        for (comp, streamed) in results {
            assert_eq!(comp.provider, "secondary");
            assert_eq!(comp.fell_back_from, vec!["primary"]);
            assert_eq!(comp.text, "hello world");
            assert_eq!(streamed, "hello world");
        }
        assert!(
            primary.count() >= 2 && primary.count() <= 8,
            "expected 2..=8 primary hits, got {}",
            primary.count()
        );
        assert_eq!(secondary.count(), 8);
        assert!(
            elapsed < Duration::from_millis(450),
            "expected streaming retries to abort immediately, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn post_cooldown_expiry_sends_single_half_open_probe_at_concurrency_8() {
        let primary = ConcurrentStub::start(|n| match n {
            1 | 2 => (503, json!({"error": "down"})),
            3 => {
                // Hold the single HalfOpen probe briefly so all 7 siblings arrive concurrently.
                std::thread::sleep(Duration::from_millis(40));
                (503, json!({"error": "still down"}))
            }
            _ => (200, ok_completion_body("recovered")),
        });
        let secondary = ConcurrentStub::start(|_| (200, ok_completion_body("from secondary")));

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 2;
        client.base_backoff_ms = 5;
        client.cooldown = Duration::from_millis(60);

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // Trip primary circuit open with 2 consecutive failures.
        let c1 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c1.provider, "secondary");
        assert_eq!(primary.count(), 2);
        assert_eq!(secondary.count(), 1);

        // Wait for cooldown expiry, then fire 8 concurrent requests.
        tokio::time::sleep(Duration::from_millis(80)).await;
        let wave2 = futures::future::join_all((0..8).map(|_| {
            let c = client.with_fresh_ledger();
            async move {
                c.chat(&[Message::user("hi")], &ChatOptions::default())
                    .await
                    .unwrap()
            }
        }))
        .await;
        for r in wave2 {
            assert_eq!(r.provider, "secondary");
            assert_eq!(r.fell_back_from, vec!["primary"]);
        }
        // Exactly 1 probe hit primary; the other 7 siblings routed directly to secondary.
        assert_eq!(primary.count(), 3);
        assert_eq!(secondary.count(), 9);

        // After the re-opened cooldown expires, a successful probe closes the circuit.
        tokio::time::sleep(Duration::from_millis(80)).await;
        let c3 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c3.provider, "primary");
        assert!(c3.fell_back_from.is_empty());
        assert_eq!(primary.count(), 4);

        let c4 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c4.provider, "primary");
        assert!(c4.fell_back_from.is_empty());
        assert_eq!(primary.count(), 5);
    }

    #[tokio::test]
    async fn cancelled_half_open_probe_releases_permit_for_subsequent_probe() {
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let tx = Arc::new(Mutex::new(Some(tx)));
        let primary = ConcurrentStub::start(move |n| match n {
            1 => (503, json!({"error": "down"})),
            2 => {
                if let Some(sender) = tx.lock().unwrap().take() {
                    let _ = sender.send(());
                }
                std::thread::sleep(Duration::from_secs(2));
                (503, json!({"error": "slow"}))
            }
            _ => (200, ok_completion_body("recovered")),
        });
        let secondary = ConcurrentStub::start(|_| (200, ok_completion_body("from secondary")));

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_millis(40);

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // Open primary circuit.
        let c1 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c1.provider, "secondary");
        assert_eq!(primary.count(), 1);

        // Wait for cooldown to expire, then start a HalfOpen probe and cancel it mid-flight.
        tokio::time::sleep(Duration::from_millis(60)).await;
        let probe_client = client.clone();
        let probe_task = tokio::spawn(async move {
            probe_client
                .chat(&[Message::user("hi")], &ChatOptions::default())
                .await
        });
        rx.await.unwrap();
        assert_eq!(primary.count(), 2);

        // While the probe is active, another caller skips primary and uses secondary.
        let sibling = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(sibling.provider, "secondary");
        assert_eq!(primary.count(), 2);

        // Cancel the in-flight probe; its RAII guard must release the HalfOpen permit.
        probe_task.abort();
        let _ = probe_task.await;

        // A subsequent call can now probe primary and recover it.
        let recovered = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(recovered.provider, "primary");
        assert!(recovered.fell_back_from.is_empty());
        assert_eq!(primary.count(), 3);
    }

    #[tokio::test]
    async fn single_provider_runs_all_max_retries() {
        let primary = ConcurrentStub::start(|_| (503, json!({"error": "unavailable"})));

        let mut client = Client::new(
            vec![("primary".into(), cooldown_provider(&primary.url))],
            Ledger::new(None),
        );
        client.max_retries = 2;
        client.base_backoff_ms = 5;

        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::Http { status: 503, .. }));
        assert_eq!(primary.count(), 3);
    }

    #[tokio::test]
    async fn single_transient_failure_retries_primary_without_opening_circuit() {
        let primary = ConcurrentStub::start(|n| {
            if n == 1 {
                (503, json!({"error": "transient"}))
            } else {
                (200, ok_completion_body("from primary"))
            }
        });
        let secondary = ConcurrentStub::start(|_| (200, ok_completion_body("from secondary")));

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 2;
        client.base_backoff_ms = 5;
        client.cooldown = Duration::from_secs(30);

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // Single 503 stays below threshold=2, retries once on primary, and succeeds.
        let c1 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c1.provider, "primary");
        assert!(c1.fell_back_from.is_empty());
        assert_eq!(primary.count(), 2);
        assert_eq!(secondary.count(), 0);

        // Next call still uses primary directly (circuit was never opened).
        let c2 = client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(c2.provider, "primary");
        assert!(c2.fell_back_from.is_empty());
        assert_eq!(primary.count(), 3);
        assert_eq!(secondary.count(), 0);
    }

    #[test]
    fn summarize_http_body_extracts_json_and_strips_html_and_redacts_secrets() {
        assert_eq!(
            summarize_http_body(
                r#"{"error":{"message":"Invalid API key: sk-secret-9999","type":"auth"}}"#,
                &["sk-secret-9999".to_string()]
            ),
            "Invalid API key: [REDACTED]"
        );
        assert_eq!(summarize_http_body(r#"{"error":"busy"}"#, &[]), "busy");
        assert_eq!(
            summarize_http_body(r#"{"message":"Rate limit\n  exceeded"}"#, &[]),
            "Rate limit exceeded"
        );
        assert_eq!(
            summarize_http_body(
                "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
                &[]
            ),
            "502 Bad Gateway"
        );
        assert_eq!(
            summarize_http_body("<html><body><p>Oops</p></body></html>", &[]),
            "HTML error page"
        );
        assert_eq!(
            summarize_http_body("  plain\n\ttext   body  ", &[]),
            "plain text body"
        );
        assert_eq!(summarize_http_body("   ", &[]), "");
    }

    #[test]
    fn verbose_http_body_redacts_secrets_and_caps_at_4096_bytes() {
        assert_eq!(verbose_http_body("   \n\t  ", &[]), "");

        let secret = "sk-verbose-secret-12345";
        let raw = format!(
            "{{\"error\":{{\"message\":\"bad key {secret}\",\"detail\":\"{}\"}}}}",
            "x".repeat(5000)
        );
        let out = verbose_http_body(&raw, &[secret.to_string()]);
        assert!(!out.contains(secret), "secret leaked: {out}");
        assert!(out.contains("[REDACTED]"));
        assert!(out.ends_with('…'));
        // Truncated to at most 4096 bytes + 3-byte UTF-8 ellipsis.
        assert!(out.len() <= VERBOSE_BODY_MAX_BYTES + '…'.len_utf8());
        assert!(
            out.len() > 200,
            "verbose body should exceed 160-char summary"
        );

        // Multi-byte UTF-8 boundary safety around 4096 bytes.
        let utf8_body = "é".repeat(3000);
        let utf8_out = verbose_http_body(&utf8_body, &[]);
        assert!(utf8_out.ends_with('…'));
        assert!(utf8_out.len() <= VERBOSE_BODY_MAX_BYTES + '…'.len_utf8());
    }

    #[test]
    fn verbose_http_body_redacts_token_patterns_before_truncation() {
        let bearer = "bearer_echoed_secret_987654321";
        let sk_key = "sk-proj-echoedSecretKey1234567890";
        let header_key = "header_api_key_secret_12345";
        let raw = format!(
            "Authorization: Bearer {bearer}; key={sk_key}; x-api-key: {header_key}; api_key={header_key}"
        );
        let out = verbose_http_body(&raw, &[]);
        assert!(!out.contains(bearer), "Bearer token leaked: {out}");
        assert!(!out.contains(sk_key), "sk- key leaked: {out}");
        assert!(!out.contains(header_key), "x-api-key leaked: {out}");
        assert!(out.contains("Bearer [REDACTED]"), "{out}");
        assert!(out.contains("x-api-key: [REDACTED]"), "{out}");
        assert!(out.contains("api_key=[REDACTED]"), "{out}");

        // A token straddling the 4096-byte boundary must be redacted before truncation.
        let boundary_token = "sk-boundarySecretToken1234567890";
        let boundary_raw = format!("{}{boundary_token}", "a".repeat(VERBOSE_BODY_MAX_BYTES - 8));
        let boundary_out = verbose_http_body(&boundary_raw, &[]);
        assert!(
            !boundary_out.contains("sk-boundary"),
            "partial boundary token leaked: {boundary_out}"
        );
        assert!(boundary_out.ends_with('…'));
        assert!(boundary_out.len() <= VERBOSE_BODY_MAX_BYTES + '…'.len_utf8());
    }

    #[test]
    fn redact_trace_url_strips_userinfo_query_secrets_and_api_key() {
        assert_eq!(
            redact_trace_url(
                "https://alice:topsecret@api.example.com:8443/v1/chat/completions?api_key=querysecret&model=foo#frag",
                &[],
            ),
            "https://[REDACTED]@api.example.com:8443/v1/chat/completions?api_key=[REDACTED]&model=foo#frag"
        );
        assert_eq!(
            redact_trace_url(
                "https://alice:topsecret@api.example.com/v1/my-configured-secret/chat/completions?token=qtok&model=foo",
                &["my-configured-secret".to_string()],
            ),
            "https://[REDACTED]@api.example.com/v1/[REDACTED]/chat/completions?token=[REDACTED]&model=foo"
        );
    }

    #[test]
    fn with_fresh_ledger_preserves_verbose_flag() {
        let p = Provider {
            base_url: "http://127.0.0.1:1/v1".into(),
            model: "test-model".into(),
            api_key_env: None,
            diffusion: false,
            timeout_secs: Some(1),
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            request_usage_cost: false,
            extra: Default::default(),
            profiles: Default::default(),
            headers: Default::default(),
            auth_header: None,
            auth_prefix: None,
        };
        let mut client = Client::new(vec![("p".into(), p)], Ledger::new(None));
        assert!(!client.verbose);
        client.verbose = true;
        assert!(client.with_fresh_ledger().verbose);
    }

    #[test]
    fn http_400_classifier_matches_structured_output_rejections_and_ignores_unrelated_errors() {
        let classify = |raw: &str, secret: Option<&str>| {
            let secrets: Vec<String> = secret.into_iter().map(str::to_string).collect();
            let redacted = redact_secrets(raw.to_string(), &secrets);
            let summary = summarize_http_body(&redacted, &secrets);
            is_structured_output_http_400(&redacted, &summary)
        };

        // Positive cases: JSON error messages, param/code fields, FastAPI detail arrays, plain text.
        for raw in [
            r#"{"error":{"message":"json_schema not supported"}}"#,
            r#"{"error":{"message":"response_format unsupported"}}"#,
            r#"{"error":{"message":"JSON_OBJECT mode is unavailable for this model"}}"#,
            r#"{"error":{"message":"Structured outputs are not supported"}}"#,
            r#"{"error":{"message":"structured_output disabled"}}"#,
            r#"{"error":{"message":"structured request rejected"}}"#,
            r#"{"error":{"message":"guided_json compilation failed"}}"#,
            r#"{"error":{"message":"Failed to build grammar for schema"}}"#,
            r#"{"error":{"message":"Invalid value","param":"response_format"}}"#,
            r#"{"error":{"message":"Unsupported parameter","code":"invalid_json_schema"}}"#,
            r#"{"param":"response_format","message":"bad request"}"#,
            r#"{"detail":[{"loc":["body","response_format"],"msg":"Extra inputs are not permitted"}]}"#,
            "Bad Request: response_format is not allowed",
        ] {
            assert!(
                classify(raw, None),
                "expected structured-output match: {raw}"
            );
        }

        // Signal appearing past summarize_http_body's 160-char truncation still matches raw JSON.
        let long_json = format!(
            r#"{{"error":{{"message":"{} response_format is unsupported"}}}}"#,
            "x".repeat(200)
        );
        assert!(classify(&long_json, None));

        // Negative cases: unrelated 400 errors, empty bodies, HTML pages, redacted secret false-positive.
        for raw in [
            r#"{"error":{"message":"prompt too long"}}"#,
            r#"{"error":{"message":"This model's maximum context length is 8192 tokens"}}"#,
            r#"{"error":{"message":"Unknown parameter: steps","param":"steps","code":"unknown_parameter"}}"#,
            r#"{"detail":[{"loc":["body","temperature"],"msg":"Input should be less than or equal to 2"}]}"#,
            "context length exceeded",
            "<!DOCTYPE html><html><head><title>400 Bad Request</title></head><body>grammar</body></html>",
            "",
            "   ",
        ] {
            assert!(
                !classify(raw, None),
                "expected unrelated 400 not to match: {raw}"
            );
        }

        // Secret containing a signal word is redacted before classification.
        assert!(!classify(
            r#"{"error":{"message":"Invalid key sk-grammar-secret","param":"api_key"}}"#,
            Some("sk-grammar-secret")
        ));
    }

    #[test]
    fn http_400_classifier_matches_stream_options_rejections_and_ignores_unrelated_errors() {
        let classify = |raw: &str, secret: Option<&str>| {
            let secrets: Vec<String> = secret.into_iter().map(str::to_string).collect();
            let redacted = redact_secrets(raw.to_string(), &secrets);
            let summary = summarize_http_body(&redacted, &secrets);
            is_stream_options_http_400(&redacted, &summary)
        };

        // Positive cases: JSON error messages, param/code fields, FastAPI detail arrays, plain text.
        for raw in [
            r#"{"error":{"message":"unknown field: stream_options"}}"#,
            r#"{"error":{"message":"STREAM_OPTIONS is not supported"}}"#,
            r#"{"error":{"message":"stream options are not allowed"}}"#,
            r#"{"error":{"message":"include_usage true unsupported"}}"#,
            r#"{"error":{"message":"include usage is unavailable for this model"}}"#,
            r#"{"error":{"message":"Invalid value","param":"stream_options"}}"#,
            r#"{"error":{"message":"Unsupported parameter","code":"invalid_include_usage"}}"#,
            r#"{"param":"stream_options","message":"bad request"}"#,
            r#"{"detail":[{"loc":["body","stream_options"],"msg":"Extra inputs are not permitted"}]}"#,
            r#"{"detail":[{"loc":["body","stream_options","include_usage"],"msg":"not supported"}]}"#,
            "Bad Request: stream_options is not allowed",
        ] {
            assert!(classify(raw, None), "expected stream_options match: {raw}");
        }

        // Signal appearing past summarize_http_body's 160-char truncation still matches raw JSON.
        let long_json = format!(
            r#"{{"error":{{"message":"{} stream_options is unsupported"}}}}"#,
            "x".repeat(200)
        );
        assert!(classify(&long_json, None));

        // Negative cases: unrelated 400 errors, response_format errors, empty bodies, HTML pages.
        for raw in [
            r#"{"error":{"message":"invalid prompt"}}"#,
            r#"{"error":{"message":"This model's maximum context length is 8192 tokens"}}"#,
            r#"{"error":{"message":"response_format unsupported"}}"#,
            r#"{"error":{"message":"json_schema not supported","param":"response_format"}}"#,
            r#"{"detail":[{"loc":["body","temperature"],"msg":"Input should be less than or equal to 2"}]}"#,
            "context length exceeded",
            "<!DOCTYPE html><html><head><title>400 Bad Request</title></head><body>stream_options</body></html>",
            "",
            "   ",
        ] {
            assert!(
                !classify(raw, None),
                "expected unrelated 400 not to match stream_options: {raw}"
            );
        }

        // Secret containing a signal word is redacted before classification.
        assert!(!classify(
            r#"{"error":{"message":"Invalid key sk-stream_options-secret","param":"api_key"}}"#,
            Some("sk-stream_options-secret")
        ));
    }

    #[tokio::test]
    async fn structured_output_400_failover_does_not_trigger_cooldown() {
        let primary = MockServer::start(|n| {
            if n <= 3 {
                (
                    400,
                    json!({"error": {"message": "response_format unsupported"}}),
                )
            } else {
                (200, ok_completion_body("plain ok from primary"))
            }
        });
        let secondary = MockServer::start_ok(r#"{"ok":true}"#);

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_secs(30);

        let msgs = [Message::user("hi")];
        let schema_opts = ChatOptions {
            response_format: Some(json!({
                "type": "json_schema",
                "json_schema": { "name": "test", "schema": { "type": "object" } }
            })),
            ..Default::default()
        };

        // Schema request exhausts 3 stages on primary and fails over to secondary.
        let c1 = client.chat(&msgs, &schema_opts).await.unwrap();
        assert_eq!(c1.provider, "secondary");
        assert_eq!(c1.fell_back_from, vec!["primary"]);
        assert_eq!(primary.count(), 3);
        assert_eq!(secondary.count(), 1);

        // Next non-schema request still hits primary because structured-output 400 did not cool it down.
        let c2 = client.chat(&msgs, &ChatOptions::default()).await.unwrap();
        assert_eq!(c2.provider, "primary");
        assert!(c2.fell_back_from.is_empty());
        assert_eq!(primary.count(), 4);
        assert_eq!(secondary.count(), 1);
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
                api_key_source: None,
                structured_output_rejection: false,
                retry_after_ms: None,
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
        assert!(s400.contains("--schema"));
        assert!(s400.contains("response_format"));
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
            estimated: None,
        }
        .to_string();
        assert!(budget.contains("spend limit"));
        assert!(budget.contains("--max-cost"));
        assert!(budget.contains("max_cost_usd"));

        let preflight_budget = ProviderError::Budget {
            spent: 0.0,
            limit: 0.01,
            estimated: Some(0.0117),
        }
        .to_string();
        assert!(preflight_budget.contains("$0.0117"));
        assert!(preflight_budget.contains("$0.0000"));
        assert!(preflight_budget.contains("$0.0100"));
        assert!(preflight_budget.contains("--max-cost"));
        assert!(preflight_budget.contains("max_cost_usd"));
        assert!(preflight_budget.contains("--max-tokens"));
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
                        api_key_source: None,
                        structured_output_rejection: false,
                        retry_after_ms: None,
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

    #[tokio::test]
    async fn request_usage_cost_provider_succeeds_and_enforces_cap_post_response() {
        let stub = MockServer::start(|_| {
            (
                200,
                json!({
                    "model": "m",
                    "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 5, "cost": 0.006 }
                }),
            )
        });
        let mut p = stub_provider(&stub.url);
        p.request_usage_cost = true;
        let ledger = Ledger::new(Some(0.01));
        let client = Client::new(vec![("fast".into(), p)], ledger.clone());

        let c1 = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c1.text, "ok");
        assert_eq!(c1.usage.cost_usd, Some(0.006));
        assert!((ledger.spent() - 0.006).abs() < 1e-9);

        // Second call still under 0.01 pre-flight, succeeds and brings spent to 0.012.
        let c2 = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(c2.usage.cost_usd, Some(0.006));
        assert!((ledger.spent() - 0.012).abs() < 1e-9);

        // Third call is blocked pre-flight by Ledger::check.
        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::Budget {
                estimated: None,
                ..
            }
        ));
        assert_eq!(stub.count(), 2);
    }

    #[tokio::test]
    async fn request_usage_cost_provider_rejects_missing_cost_under_budget_cap() {
        let stub = MockServer::start_ok("no cost");
        let mut p = stub_provider(&stub.url);
        p.request_usage_cost = true;
        let client = Client::new(vec![("fast".into(), p)], Ledger::new(Some(0.50)));

        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::UnpricedBudget { ref provider } if provider == "fast"
        ));
        assert_eq!(stub.count(), 1);
    }

    #[tokio::test]
    async fn budget_fallback_skips_expensive_provider_without_cooldown() {
        let expensive_stub = MockServer::start_ok("from expensive");
        let cheap_stub = MockServer::start_ok("from cheap");

        let mut expensive = stub_provider(&expensive_stub.url);
        expensive.price_in_per_mtok = Some(0.28);
        expensive.price_out_per_mtok = Some(2.85);

        let mut cheap = stub_provider(&cheap_stub.url);
        cheap.price_in_per_mtok = Some(0.09);
        cheap.price_out_per_mtok = Some(0.18);

        let mut client = Client::new(
            vec![("zenmux".into(), expensive), ("openrouter".into(), cheap)],
            Ledger::new(Some(0.01)),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_secs(30);

        let msgs = [Message::user("hello")];
        // With max_tokens = 4096, zenmux estimates ~$0.0117 (> $0.01), openrouter ~$0.0007 (<= $0.01).
        let big_opts = ChatOptions {
            max_tokens: Some(4096),
            ..Default::default()
        };
        let c1 = client.chat(&msgs, &big_opts).await.unwrap();
        assert_eq!(c1.provider, "openrouter");
        assert_eq!(c1.fell_back_from, vec!["zenmux"]);
        assert_eq!(expensive_stub.count(), 0);
        assert_eq!(cheap_stub.count(), 1);

        // Smaller max_tokens fits within the remaining budget on zenmux — proves no cooldown was set.
        let small_opts = ChatOptions {
            max_tokens: Some(256),
            ..Default::default()
        };
        let c2 = client.chat(&msgs, &small_opts).await.unwrap();
        assert_eq!(c2.provider, "zenmux");
        assert!(c2.fell_back_from.is_empty());
        assert_eq!(expensive_stub.count(), 1);
    }

    #[tokio::test]
    async fn unpriced_candidate_is_skipped_in_auto_mode_and_all_budget_failures_list_estimates() {
        let cheap_stub = MockServer::start_ok("from cheap");

        let mut unpriced = stub_provider("http://127.0.0.1:9/v1");
        unpriced.request_usage_cost = false;

        let mut cheap = stub_provider(&cheap_stub.url);
        cheap.price_in_per_mtok = Some(0.09);
        cheap.price_out_per_mtok = Some(0.18);

        let client = Client::new(
            vec![
                ("unpriced".into(), unpriced),
                ("cheap".into(), cheap.clone()),
            ],
            Ledger::new(Some(0.01)),
        );
        let c = client
            .chat(
                &[Message::user("hi")],
                &ChatOptions {
                    max_tokens: Some(1024),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(c.provider, "cheap");
        assert_eq!(c.fell_back_from, vec!["unpriced"]);

        // When every candidate exceeds the budget, AllFailed lists each candidate's estimated cost.
        let mut expensive = stub_provider("http://127.0.0.1:9/v1");
        expensive.price_in_per_mtok = Some(0.28);
        expensive.price_out_per_mtok = Some(2.85);
        let all_over = Client::new(
            vec![("zenmux".into(), expensive), ("openrouter".into(), cheap)],
            Ledger::new(Some(0.0001)),
        );
        let err = all_over
            .chat(
                &[Message::user("hello")],
                &ChatOptions {
                    max_tokens: Some(4096),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(matches!(err, ProviderError::AllFailed { attempts } if attempts.len() == 2));
        assert!(msg.contains("- zenmux: spend limit exceeded:"));
        assert!(msg.contains("- openrouter: spend limit exceeded:"));
        assert!(msg.contains("$0.0117"));
        assert!(msg.contains("$0.0007"));
        assert!(msg.contains("$0.0001"));
    }

    async fn serve_sse_chunks(chunks: Vec<Vec<u8>>) -> (Client, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf).await;
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            sock.write_all(header.as_bytes()).await.unwrap();
            for chunk in chunks {
                if chunk.is_empty() {
                    continue;
                }
                let size_line = format!("{:x}\r\n", chunk.len());
                sock.write_all(size_line.as_bytes()).await.unwrap();
                sock.write_all(&chunk).await.unwrap();
                sock.write_all(b"\r\n").await.unwrap();
                sock.flush().await.unwrap();
            }
            sock.write_all(b"0\r\n\r\n").await.unwrap();
            sock.shutdown().await.unwrap();
        });

        let mut p = provider();
        p.base_url = format!("http://{addr}/v1");
        p.diffusion = false;
        p.request_usage_cost = false;
        let mut client = Client::new(vec![("sse".into(), p)], Ledger::new(None));
        client.max_retries = 0;
        (client, server)
    }

    #[tokio::test]
    async fn read_stream_handles_chunk_split_lines_and_split_utf8() {
        // Split a JSON event mid-line and split a 4-byte UTF-8 sequence ("🦀" = F0 9F A6 80)
        // across HTTP chunk boundaries.
        let crab_event = "data: {\"choices\":[{\"delta\":{\"content\":\"🦀\"}}]}\n\n".as_bytes();
        let crab_pos = crab_event
            .windows(4)
            .position(|w| w == "🦀".as_bytes())
            .unwrap();
        let chunks = vec![
            b"data: {\"model\":\"stream-m\",\"choices\":[{\"delta\":{\"con".to_vec(),
            b"tent\":\"hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo \"}}]}\n"
                .to_vec(),
            crab_event[..crab_pos + 2].to_vec(),
            crab_event[crab_pos + 2..].to_vec(),
            b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                .to_vec(),
            // Trailing malformed line after [DONE] must be ignored.
            b"data: {not-json}\n".to_vec(),
        ];

        let (client, server) = serve_sse_chunks(chunks).await;
        let mut deltas = Vec::new();
        let completion = client
            .chat_stream(
                &[Message::user("hi")],
                &ChatOptions::default(),
                &mut |d: &str| {
                    deltas.push(d.to_string());
                },
            )
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(deltas, vec!["hel", "lo ", "🦀"]);
        assert_eq!(completion.text, "hello 🦀");
        assert_eq!(completion.model, "stream-m");
        assert_eq!(completion.finish_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn read_stream_handles_crlf_and_invalid_utf8_bytes() {
        let mut bad_utf8_event = b"data: {\"choices\":[{\"delta\":{\"content\":\"a".to_vec();
        bad_utf8_event.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8_event.extend_from_slice(b"b\"}}]}\r\n\r\n");

        let mut bad_comment = b": comment with invalid bytes ".to_vec();
        bad_comment.extend_from_slice(&[0x80, 0xFF]);
        bad_comment.extend_from_slice(b"\r\n");

        let chunks = vec![
            bad_comment,
            b"event: message\r\n".to_vec(),
            bad_utf8_event,
            b"data: \r\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\" ok\"},\"finish_reason\":\"stop\"}]}\r\n\r\n".to_vec(),
            b"data: [DONE]\r\n\r\n".to_vec(),
        ];

        let (client, server) = serve_sse_chunks(chunks).await;
        let mut deltas = Vec::new();
        let completion = client
            .chat_stream(
                &[Message::user("hi")],
                &ChatOptions::default(),
                &mut |d: &str| {
                    deltas.push(d.to_string());
                },
            )
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(deltas, vec!["a\u{FFFD}\u{FFFD}b", " ok"]);
        assert_eq!(completion.text, "a\u{FFFD}\u{FFFD}b ok");
        assert_eq!(completion.finish_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn read_stream_flushes_trailing_line_without_done_or_newline() {
        let chunks = vec![
            b"data: {\"choices\":[{\"delta\":{\"content\":\"first \"}}]}\n\n".to_vec(),
            // No trailing newline and no [DONE] marker before EOF.
            b"data: {\"choices\":[{\"delta\":{\"content\":\"last\"},\"finish_reason\":\"stop\"}]}"
                .to_vec(),
        ];

        let (client, server) = serve_sse_chunks(chunks).await;
        let mut deltas = Vec::new();
        let completion = client
            .chat_stream(
                &[Message::user("hi")],
                &ChatOptions::default(),
                &mut |d: &str| {
                    deltas.push(d.to_string());
                },
            )
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(deltas, vec!["first ", "last"]);
        assert_eq!(completion.text, "first last");
        assert_eq!(completion.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn estimate_and_dry_run_charge_match_internal_budget_math() {
        let mut priced = Provider {
            base_url: "http://127.0.0.1:1/v1".into(),
            model: "test-model".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: Some(1.0),
            price_out_per_mtok: Some(2.0),
            request_usage_cost: false,
            timeout_secs: None,
            extra: std::collections::BTreeMap::new(),
            profiles: std::collections::BTreeMap::new(),
            headers: std::collections::BTreeMap::new(),
            auth_header: None,
            auth_prefix: None,
        };
        let messages = vec![
            Message::system("You are a helper."),
            Message::user("Rewrite foo to bar."),
        ];
        let opts = ChatOptions {
            max_tokens: Some(1000),
            ..Default::default()
        };

        let expected_prompt = Client::estimate_prompt_tokens(&messages);
        let expected_cost = Client::estimate_request_cost(&priced, &messages, &opts).unwrap();

        // Single request within limit succeeds and matches internal estimate exactly.
        let client = Client::new(
            vec![("stub".into(), priced.clone())],
            Ledger::new(Some(expected_cost * 1.5)),
        );
        let est = client.estimate(&messages, &opts).unwrap();
        assert_eq!(est.provider, "stub");
        assert_eq!(est.model, "test-model");
        assert!(est.diffusion);
        assert_eq!(est.prompt_tokens, expected_prompt);
        assert_eq!(est.max_completion_tokens, 1000);
        assert_eq!(est.cost_usd, Some(expected_cost));
        assert_eq!(client.ledger.spent(), 0.0);

        // First dry_run_charge fits under 1.5x limit; second breaches cumulative limit.
        let charged = client.dry_run_charge(&messages, &opts).unwrap();
        assert_eq!(charged, est);
        let err = client.dry_run_charge(&messages, &opts).unwrap_err();
        assert!(matches!(err, ProviderError::Budget { .. }));

        // Unpriced provider reports cost_usd: None without a budget, and UnpricedBudget with one.
        priced.price_in_per_mtok = None;
        priced.price_out_per_mtok = None;
        let unpriced_open = Client::new(vec![("local".into(), priced.clone())], Ledger::new(None));
        let est_unpriced = unpriced_open.dry_run_charge(&messages, &opts).unwrap();
        assert_eq!(est_unpriced.cost_usd, None);

        let unpriced_capped = Client::new(vec![("local".into(), priced)], Ledger::new(Some(1.0)));
        let err = unpriced_capped
            .dry_run_charge(&messages, &opts)
            .unwrap_err();
        assert!(matches!(err, ProviderError::UnpricedBudget { .. }));
    }

    #[test]
    fn for_probe_builds_zero_retry_single_provider_client_with_optional_profile() {
        let mut provider = Provider {
            base_url: "http://127.0.0.1:1/v1".into(),
            model: "test-model".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            request_usage_cost: false,
            timeout_secs: Some(20),
            extra: std::collections::BTreeMap::new(),
            profiles: std::collections::BTreeMap::new(),
            headers: std::collections::BTreeMap::new(),
            auth_header: None,
            auth_prefix: None,
        };
        provider.profiles.insert(
            "fast".into(),
            [("steps".into(), toml::Value::Integer(16))]
                .into_iter()
                .collect(),
        );
        let mut extra = serde_json::Map::new();
        extra.insert("temperature".into(), serde_json::json!(0.1));

        let with_known = Client::for_probe(
            "local".into(),
            provider.clone(),
            Ledger::new(None),
            &extra,
            Some("fast"),
        );
        assert_eq!(with_known.candidates().len(), 1);
        assert_eq!(with_known.candidates()[0].0, "local");
        assert_eq!(with_known.max_retries, 0);
        assert_eq!(with_known.extra, extra);
        assert_eq!(with_known.profile(), Some("fast"));

        // Providers lacking the requested profile fall back cleanly to no profile.
        let with_unknown = Client::for_probe(
            "local".into(),
            provider,
            Ledger::new(None),
            &extra,
            Some("missing"),
        );
        assert_eq!(with_unknown.max_retries, 0);
        assert_eq!(with_unknown.extra, extra);
        assert_eq!(with_unknown.profile(), None);
    }

    fn schema_chat_options() -> ChatOptions {
        ChatOptions {
            response_format: Some(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "output",
                    "strict": true,
                    "schema": { "type": "object", "properties": { "ok": { "type": "boolean" } } }
                }
            })),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn capability_cache_remembers_stream_options_across_profile_and_ledger_clones() {
        let server = MockServer::start_with_handler(|_, raw| {
            let req: Value = serde_json::from_str(raw).unwrap();
            if req.get("stream_options").is_some() {
                (
                    400,
                    json!({"error": {"message": "stream_options unsupported"}}),
                )
            } else {
                (200, ok_completion_body("streamed"))
            }
        });
        let mut p = cooldown_provider(&server.url);
        let mut fast = std::collections::BTreeMap::new();
        fast.insert("temperature".into(), toml::Value::Float(0.2));
        p.profiles.insert("fast".into(), fast);

        let mut client = Client::new(vec![("primary".into(), p)], Ledger::new(None));
        client.max_retries = 0;

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // First call probes stream_options -> 400 -> retries without stream_options -> 200.
        let mut sink = |_: &str| {};
        let c1 = client.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(c1.text, "streamed");
        assert_eq!(server.count(), 2);

        // Second call through with_profile shares the capability cache: 1 POST, no stream_options.
        let profiled = client.with_profile("fast").unwrap();
        let c2 = profiled.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(c2.text, "streamed");
        assert_eq!(server.count(), 3);

        // Third call through with_fresh_ledger shares the capability cache: 1 POST, no stream_options.
        let fresh = client.with_fresh_ledger();
        let c3 = fresh.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(c3.text, "streamed");
        assert_eq!(server.count(), 4);

        let reqs = server.recorded.lock().unwrap();
        assert!(reqs[0].get("stream_options").is_some());
        assert!(reqs[1].get("stream_options").is_none());
        assert!(reqs[2].get("stream_options").is_none());
        assert!(reqs[3].get("stream_options").is_none());
    }

    #[tokio::test]
    async fn capability_cache_clamps_response_format_to_json_object_and_none() {
        // 1. Server rejects json_schema, accepts json_object.
        let obj_server = MockServer::start_with_handler(|_, raw| {
            let req: Value = serde_json::from_str(raw).unwrap();
            let rf_type = req
                .get("response_format")
                .and_then(|v| v.get("type"))
                .and_then(Value::as_str);
            if rf_type == Some("json_schema") {
                (
                    400,
                    json!({"error": {"message": "json_schema unsupported"}}),
                )
            } else {
                (200, ok_completion_body(r#"{"ok":true}"#))
            }
        });
        let mut client = Client::new(
            vec![("primary".into(), cooldown_provider(&obj_server.url))],
            Ledger::new(None),
        );
        client.max_retries = 0;

        let msgs = [Message::user("hi")];
        let opts = schema_chat_options();
        client.chat(&msgs, &opts).await.unwrap();
        assert_eq!(obj_server.count(), 2);

        // Second call via with_fresh_ledger starts directly at json_object (1 POST).
        client.with_fresh_ledger().chat(&msgs, &opts).await.unwrap();
        assert_eq!(obj_server.count(), 3);
        {
            let reqs = obj_server.recorded.lock().unwrap();
            assert_eq!(reqs[0]["response_format"]["type"], "json_schema");
            assert_eq!(reqs[1]["response_format"]["type"], "json_object");
            assert_eq!(reqs[2]["response_format"]["type"], "json_object");
        }

        // 2. Server rejects all response_format.
        let strip_server = MockServer::start_with_handler(|_, raw| {
            let req: Value = serde_json::from_str(raw).unwrap();
            if req.get("response_format").is_some() {
                (
                    400,
                    json!({"error": {"message": "response_format unsupported"}}),
                )
            } else {
                (200, ok_completion_body(r#"{"ok":true}"#))
            }
        });
        let mut p = cooldown_provider(&strip_server.url);
        p.profiles
            .insert("p".into(), std::collections::BTreeMap::new());
        let mut client2 = Client::new(vec![("primary".into(), p)], Ledger::new(None));
        client2.max_retries = 0;

        client2.chat(&msgs, &opts).await.unwrap();
        assert_eq!(strip_server.count(), 3);

        // Second call via with_profile starts directly at RfStage::None (1 POST, omitted).
        client2
            .with_profile("p")
            .unwrap()
            .chat(&msgs, &opts)
            .await
            .unwrap();
        assert_eq!(strip_server.count(), 4);
        {
            let reqs = strip_server.recorded.lock().unwrap();
            assert_eq!(reqs[0]["response_format"]["type"], "json_schema");
            assert_eq!(reqs[1]["response_format"]["type"], "json_object");
            assert!(reqs[2].get("response_format").is_none());
            assert!(reqs[3].get("response_format").is_none());
        }
    }

    #[tokio::test]
    async fn negative_stream_options_cache_preserves_explicit_provider_and_opts_stream_options() {
        let server = MockServer::start_with_handler(|_, raw| {
            let req: Value = serde_json::from_str(raw).unwrap();
            if req.get("stream_options") == Some(&json!({ "include_usage": true })) {
                (
                    400,
                    json!({"error": {"message": "include_usage true unsupported"}}),
                )
            } else {
                (200, ok_completion_body("ok"))
            }
        });

        let mut client = Client::new(
            vec![("primary".into(), cooldown_provider(&server.url))],
            Ledger::new(None),
        );
        client.max_retries = 0;
        let msgs = [Message::user("hi")];
        let mut sink = |_: &str| {};

        // Populate negative cache for auto-injected stream_options.
        client
            .chat_stream(&msgs, &ChatOptions::default(), &mut sink)
            .await
            .unwrap();
        assert_eq!(server.count(), 2);

        // Explicit opts.extra["stream_options"] must still be sent despite negative cache.
        let mut explicit_opts = ChatOptions::default();
        explicit_opts
            .extra
            .insert("stream_options".into(), json!({ "include_usage": false }));
        client
            .chat_stream(&msgs, &explicit_opts, &mut sink)
            .await
            .unwrap();
        assert_eq!(server.count(), 3);
        {
            let reqs = server.recorded.lock().unwrap();
            assert_eq!(reqs[2]["stream_options"], json!({ "include_usage": false }));
        }

        // Explicit provider.extra["stream_options"] must also be preserved and never auto-stripped on 400.
        let strict_server = MockServer::start(|_| (400, json!({"error": {"message": "bad"}})));
        let mut p = cooldown_provider(&strict_server.url);
        let mut tbl = toml::map::Map::new();
        tbl.insert("include_usage".into(), toml::Value::Boolean(true));
        p.extra
            .insert("stream_options".into(), toml::Value::Table(tbl));
        let mut p_client = Client::new(vec![("primary".into(), p)], Ledger::new(None));
        p_client.max_retries = 0;
        let err = p_client
            .chat_stream(&msgs, &ChatOptions::default(), &mut sink)
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::Http { status: 400, .. }));
        assert_eq!(
            strict_server.count(),
            1,
            "caller-supplied provider.extra stream_options must not trigger auto-strip retry"
        );
        let reqs = strict_server.recorded.lock().unwrap();
        assert_eq!(reqs[0]["stream_options"], json!({ "include_usage": true }));
    }

    #[tokio::test]
    async fn unrelated_streaming_http_400_fails_fast_without_poisoning_stream_options_cache() {
        let server = MockServer::start_with_handler(|n, _| {
            if n == 1 {
                (400, json!({"error": {"message": "invalid prompt"}}))
            } else {
                (200, ok_completion_body("healthy"))
            }
        });

        let mut client = Client::new(
            vec![("primary".into(), cooldown_provider(&server.url))],
            Ledger::new(None),
        );
        client.max_retries = 0;
        let msgs = [Message::user("hi")];
        let mut sink = |_: &str| {};

        // Unrelated HTTP 400 fails fast in a single POST without stripping stream_options.
        let err = client
            .chat_stream(&msgs, &ChatOptions::default(), &mut sink)
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::Http { status: 400, .. }));
        assert_eq!(server.count(), 1);

        // Subsequent healthy streaming request on a shared-cache client still sends stream_options.
        let c = client
            .with_fresh_ledger()
            .chat_stream(&msgs, &ChatOptions::default(), &mut sink)
            .await
            .unwrap();
        assert_eq!(c.text, "healthy");
        assert_eq!(server.count(), 2);

        let reqs = server.recorded.lock().unwrap();
        assert_eq!(reqs[0]["stream_options"], json!({ "include_usage": true }));
        assert_eq!(reqs[1]["stream_options"], json!({ "include_usage": true }));
    }

    #[tokio::test]
    async fn streaming_structured_output_http_400_downgrades_response_format_without_stripping_stream_options(
    ) {
        let server = MockServer::start_with_handler(|_, raw| {
            let req: Value = serde_json::from_str(raw).unwrap();
            let rf_type = req
                .get("response_format")
                .and_then(|v| v.get("type"))
                .and_then(Value::as_str);
            if rf_type == Some("json_schema") {
                (
                    400,
                    json!({"error": {"message": "json_schema not supported"}}),
                )
            } else {
                (200, ok_completion_body(r#"{"ok":true}"#))
            }
        });

        let mut client = Client::new(
            vec![("primary".into(), cooldown_provider(&server.url))],
            Ledger::new(None),
        );
        client.max_retries = 0;
        let msgs = [Message::user("hi")];
        let opts = schema_chat_options();
        let mut sink = |_: &str| {};

        // First call downgrades json_schema -> json_object directly in 2 POSTs while preserving stream_options.
        client.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(server.count(), 2);

        // Follow-up call starts at json_object and still sends stream_options.
        client
            .with_fresh_ledger()
            .chat_stream(&msgs, &opts, &mut sink)
            .await
            .unwrap();
        assert_eq!(server.count(), 3);

        let reqs = server.recorded.lock().unwrap();
        assert_eq!(reqs[0]["stream_options"], json!({ "include_usage": true }));
        assert_eq!(reqs[0]["response_format"]["type"], "json_schema");
        assert_eq!(reqs[1]["stream_options"], json!({ "include_usage": true }));
        assert_eq!(reqs[1]["response_format"]["type"], "json_object");
        assert_eq!(reqs[2]["stream_options"], json!({ "include_usage": true }));
        assert_eq!(reqs[2]["response_format"]["type"], "json_object");
    }

    #[tokio::test]
    async fn capability_cache_expires_after_ttl_and_reprobes() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let upgraded = Arc::new(AtomicBool::new(false));
        let upgraded_bg = upgraded.clone();
        let server = MockServer::start_with_handler(move |_, raw| {
            if upgraded_bg.load(Ordering::SeqCst) {
                return (200, ok_completion_body(r#"{"ok":true}"#));
            }
            let req: Value = serde_json::from_str(raw).unwrap();
            if req.get("stream_options").is_some() {
                return (400, json!({"error": {"message": "no stream_options"}}));
            }
            let rf_type = req
                .get("response_format")
                .and_then(|v| v.get("type"))
                .and_then(Value::as_str);
            if rf_type == Some("json_schema") {
                return (400, json!({"error": {"message": "no json_schema"}}));
            }
            (200, ok_completion_body(r#"{"ok":true}"#))
        });

        let mut client = Client::new(
            vec![("primary".into(), cooldown_provider(&server.url))],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.capability_ttl = Duration::from_millis(50);

        let msgs = [Message::user("hi")];
        let opts = schema_chat_options();
        let mut sink = |_: &str| {};

        // Call 1: 400 on stream_options, 400 on json_schema, 200 on json_object -> 3 POSTs.
        client.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(server.count(), 3);

        // Call 2 within TTL: skips stream_options and starts at json_object -> 1 POST.
        client.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(server.count(), 4);

        // Simulate backend upgrade and wait for TTL to expire.
        upgraded.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(75)).await;

        // Call 3 after TTL: re-probes full capabilities (stream_options + json_schema) in 1 POST.
        client.chat_stream(&msgs, &opts, &mut sink).await.unwrap();
        assert_eq!(server.count(), 5);

        let reqs = server.recorded.lock().unwrap();
        assert!(reqs[3].get("stream_options").is_none());
        assert_eq!(reqs[3]["response_format"]["type"], "json_object");
        assert_eq!(reqs[4]["stream_options"], json!({ "include_usage": true }));
        assert_eq!(reqs[4]["response_format"]["type"], "json_schema");
    }

    #[tokio::test]
    async fn structured_400_cooldown_skips_primary_for_structured_only_and_recovers() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let primary_accepts_structured = Arc::new(AtomicBool::new(false));
        let flag = primary_accepts_structured.clone();
        let primary = MockServer::start_with_handler(move |_, raw| {
            let req: Value = serde_json::from_str(raw).unwrap();
            let prompt = req["messages"][0]["content"].as_str().unwrap_or("");
            if prompt.contains("structured") && !flag.load(Ordering::SeqCst) {
                (
                    400,
                    json!({"error": {"message": "structured request rejected"}}),
                )
            } else {
                (200, ok_completion_body(r#"{"ok":true}"#))
            }
        });
        let secondary = MockServer::start_ok(r#"{"ok":true}"#);

        let mut client = Client::new(
            vec![
                ("primary".into(), cooldown_provider(&primary.url)),
                ("secondary".into(), cooldown_provider(&secondary.url)),
            ],
            Ledger::new(None),
        );
        client.max_retries = 0;
        client.cooldown = Duration::from_millis(50);

        let structured_msgs = [Message::user("structured request")];
        let unstructured_msgs = [Message::user("plain edit")];
        let structured_opts = schema_chat_options();
        let plain_opts = ChatOptions::default();

        // 1. First structured call fails all 3 stages on primary (3 POSTs) and falls back to secondary.
        let c1 = client
            .chat(&structured_msgs, &structured_opts)
            .await
            .unwrap();
        assert_eq!(c1.provider, "secondary");
        assert_eq!(c1.fell_back_from, vec!["primary"]);
        assert_eq!(primary.count(), 3);
        assert_eq!(secondary.count(), 1);

        // 2. Second structured call via cloned Client skips primary during cooldown (0 POSTs to primary).
        let c2 = client
            .with_fresh_ledger()
            .chat(&structured_msgs, &structured_opts)
            .await
            .unwrap();
        assert_eq!(c2.provider, "secondary");
        assert_eq!(c2.fell_back_from, vec!["primary"]);
        assert_eq!(primary.count(), 3);
        assert_eq!(secondary.count(), 2);

        // 3. Unstructured call during structured cooldown still targets primary directly.
        let c_plain = client.chat(&unstructured_msgs, &plain_opts).await.unwrap();
        assert_eq!(c_plain.provider, "primary");
        assert!(c_plain.fell_back_from.is_empty());
        assert_eq!(primary.count(), 4);
        assert_eq!(secondary.count(), 2);

        // 4. After cooldown expires and primary recovers, structured call retries primary and clears cooldown.
        primary_accepts_structured.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(75)).await;
        let c3 = client
            .chat(&structured_msgs, &structured_opts)
            .await
            .unwrap();
        assert_eq!(c3.provider, "primary");
        assert!(c3.fell_back_from.is_empty());
        assert_eq!(primary.count(), 5);
        assert_eq!(secondary.count(), 2);

        // 5. All candidates in structured cooldown still attempts all candidates.
        let p1 = MockServer::start(|_| (400, json!({"error": "p1 structured output unsupported"})));
        let p2 = MockServer::start(|_| (400, json!({"error": "p2 structured output unsupported"})));
        let mut all_bad = Client::new(
            vec![
                ("p1".into(), cooldown_provider(&p1.url)),
                ("p2".into(), cooldown_provider(&p2.url)),
            ],
            Ledger::new(None),
        );
        all_bad.max_retries = 0;
        all_bad.cooldown = Duration::from_secs(30);
        let e1 = all_bad
            .chat(&structured_msgs, &structured_opts)
            .await
            .unwrap_err();
        assert!(matches!(e1, ProviderError::AllFailed { attempts } if attempts.len() == 2));
        let p1_after_first = p1.count();
        let p2_after_first = p2.count();
        let e2 = all_bad
            .chat(&structured_msgs, &structured_opts)
            .await
            .unwrap_err();
        assert!(matches!(e2, ProviderError::AllFailed { attempts } if attempts.len() == 2));
        assert!(p1.count() > p1_after_first);
        assert!(p2.count() > p2_after_first);
    }

    #[test]
    fn client_with_overrides_routes_provider_model_and_enforces_max_cost_ceiling() {
        let cfg_toml = r#"
default = "fast"
fallback = ["fast", "cheap"]

[providers.fast]
base_url = "http://127.0.0.1:9/v1"
model = "fast-model"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 1.0

[providers.cheap]
base_url = "http://127.0.0.1:10/v1"
model = "cheap-model"
diffusion = false
price_in_per_mtok = 0.10
price_out_per_mtok = 0.10
"#;
        let file: crate::config::ConfigFile = toml::from_str(cfg_toml).unwrap();
        let cfg = Config::from_file(file, Vec::new()).unwrap();
        let candidates = cfg.candidates(Some("fast")).unwrap();
        let base = Client::new(candidates, Ledger::new(Some(0.50))).with_config(Arc::new(cfg));

        let scoped = base
            .with_overrides(&ExecOverrides {
                provider: Some("cheap".into()),
                model: Some("cheap-v2".into()),
                max_cost: Some(0.05),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(scoped.candidates().len(), 1);
        assert_eq!(scoped.candidates()[0].0, "cheap");
        assert_eq!(scoped.candidates()[0].1.model, "cheap-v2");
        assert_eq!(scoped.ledger.limit_usd, Some(0.05));
        // Capability cache is shared across scoped clients.
        assert!(Arc::ptr_eq(&base.capabilities, &scoped.capabilities));
        // Shared circuit breaker table is preserved; index-keyed structured cooldowns are decoupled.
        assert!(Arc::ptr_eq(&base.circuits, &scoped.circuits));
        assert!(!Arc::ptr_eq(
            &base.structured_cooldowns,
            &scoped.structured_cooldowns
        ));
        // Base client is unchanged.
        assert_eq!(base.candidates()[0].0, "fast");
        assert_eq!(base.ledger.limit_usd, Some(0.50));

        // Reject invalid max_cost values (zero, negative, NaN, inf, above ceiling).
        for bad in [0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.51] {
            let err = base
                .with_overrides(&ExecOverrides {
                    max_cost: Some(bad),
                    ..Default::default()
                })
                .err()
                .expect("expected invalid max_cost error");
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError for {bad}, got: {err:#}"
            );
        }

        // Reject unknown provider and empty model.
        assert!(base
            .with_overrides(&ExecOverrides {
                provider: Some("unknown".into()),
                ..Default::default()
            })
            .is_err());
        assert!(base
            .with_overrides(&ExecOverrides {
                model: Some("   ".into()),
                ..Default::default()
            })
            .is_err());
    }

    #[test]
    fn ledger_with_parent_enforces_child_and_parent_budgets_and_rolls_up_spend() {
        let parent = Ledger::new(Some(0.10));
        let child = Ledger::with_parent(Some(0.06), Arc::clone(&parent));
        assert_eq!(child.ceiling_usd(), Some(0.06));

        // Exceeds child cap (0.07 > 0.06) even though parent has 0.10.
        assert!(matches!(
            child.reserve(0.07),
            Err(ProviderError::Budget { .. })
        ));
        assert_eq!(parent.reserved(), 0.0);

        // Commit 0.05 on child -> rolls up into parent.
        let r1 = child.reserve(0.05).unwrap();
        assert!(parent.reserved() > 0.0);
        r1.commit(0.05);
        assert!((child.spent() - 0.05).abs() < 1e-6);
        assert!((parent.spent() - 0.05).abs() < 1e-6);

        // Second child has 0.06 cap, but parent only has 0.05 left -> 0.055 fails parent reserve and rolls back child reservation.
        let child2 = Ledger::with_parent(Some(0.06), Arc::clone(&parent));
        assert!(matches!(
            child2.reserve(0.055),
            Err(ProviderError::Budget { .. })
        ));
        assert_eq!(child2.reserved(), 0.0);
    }

    #[test]
    fn provider_error_redacts_base_url_credentials_in_404_malformed_and_all_failed() {
        let cred_url =
            "https://alice:topsecret@api.example.com/v1?api_key=sk-query-1234&token=tok-5678&model=llada";

        let http_404 = ProviderError::Http {
            provider: "custom".into(),
            status: 404,
            body: "not found".into(),
            base_url: cred_url.into(),
            model: "llada".into(),
            api_key_env: None,
            api_key_source: None,
            structured_output_rejection: false,
            retry_after_ms: None,
        };
        let http_msg = http_404.to_string();
        assert!(!http_msg.contains("alice"));
        assert!(!http_msg.contains("topsecret"));
        assert!(!http_msg.contains("sk-query-1234"));
        assert!(!http_msg.contains("tok-5678"));
        assert!(http_msg.contains(
            "base_url `https://[REDACTED]@api.example.com/v1?api_key=[REDACTED]&token=[REDACTED]&model=llada`"
        ));

        let malformed = ProviderError::Malformed {
            provider: "custom".into(),
            base_url: cred_url.into(),
            detail: "expected value at line 1 column 1".into(),
        };
        let malformed_msg = malformed.to_string();
        assert!(!malformed_msg.contains("alice"));
        assert!(!malformed_msg.contains("topsecret"));
        assert!(!malformed_msg.contains("sk-query-1234"));
        assert!(!malformed_msg.contains("tok-5678"));
        assert!(malformed_msg.contains(
            "base_url `https://[REDACTED]@api.example.com/v1?api_key=[REDACTED]&token=[REDACTED]&model=llada`"
        ));

        let all_failed = ProviderError::AllFailed {
            attempts: vec![("p1".into(), http_404), ("p2".into(), malformed)],
        };
        let all_msg = all_failed.to_string();
        assert!(!all_msg.contains("alice"));
        assert!(!all_msg.contains("topsecret"));
        assert!(!all_msg.contains("sk-query-1234"));
        assert!(!all_msg.contains("tok-5678"));
        assert!(all_msg.contains(
            "https://[REDACTED]@api.example.com/v1?api_key=[REDACTED]&token=[REDACTED]&model=llada"
        ));

        // Uncredentialed URLs remain verbatim.
        let clean = ProviderError::Http {
            provider: "local".into(),
            status: 404,
            body: String::new(),
            base_url: "http://127.0.0.1:30000/v1?model=llada".into(),
            model: "llada".into(),
            api_key_env: None,
            api_key_source: None,
            structured_output_rejection: false,
            retry_after_ms: None,
        };
        assert!(clean
            .to_string()
            .contains("base_url `http://127.0.0.1:30000/v1?model=llada`"));
    }

    #[test]
    fn log_prompt_prefix_bounds_single_and_multi_message_prompts() {
        // Single user message stops at the exact char bound (including multi-byte UTF-8).
        let single = [
            Message::system("system prompt ignored when user exists"),
            Message::user("héllo 🚀 world"),
        ];
        assert_eq!(Client::log_prompt_prefix(&single, 0), "");
        assert_eq!(Client::log_prompt_prefix(&single, 5), "héllo");
        assert_eq!(Client::log_prompt_prefix(&single, 7), "héllo 🚀");
        assert_eq!(
            Client::log_prompt_prefix(&single, 100),
            Client::log_prompt_text(&single)
        );

        // Multiple user messages match prefixes of `log_prompt_text` across "\n\n" boundaries.
        let multi = [
            Message::system("ignored"),
            Message::user("abc"),
            Message {
                role: "assistant".into(),
                content: "ignored".into(),
            },
            Message::user("defg"),
            Message::user("hij"),
        ];
        let full = Client::log_prompt_text(&multi);
        assert_eq!(full, "abc\n\ndefg\n\nhij");
        for limit in 0..=full.chars().count() + 2 {
            let expected: String = full.chars().take(limit).collect();
            assert_eq!(
                Client::log_prompt_prefix(&multi, limit),
                expected,
                "limit={limit}"
            );
        }

        // Fallback when no user messages exist includes all messages in order.
        let no_user = [
            Message::system("sys1"),
            Message {
                role: "assistant".into(),
                content: "asst2".into(),
            },
        ];
        assert_eq!(Client::log_prompt_prefix(&no_user, 7), "sys1\n\na");
        assert_eq!(
            Client::log_prompt_prefix(&no_user, 50),
            Client::log_prompt_text(&no_user)
        );
    }

    static KEY_ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        prev: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl EnvGuard {
        fn set(vars: &[(&'static str, Option<&str>)]) -> Self {
            let mut prev = Vec::with_capacity(vars.len());
            for &(key, val) in vars {
                prev.push((key, std::env::var_os(key)));
                match val {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
            Self { prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, val) in self.prev.drain(..).rev() {
                match val {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    fn write_test_keys_file(path: &std::path::Path, entries: &[(&str, &str)]) {
        let map: std::collections::BTreeMap<&str, &str> = entries.iter().copied().collect();
        std::fs::write(path, serde_json::to_string(&map).unwrap()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    #[tokio::test]
    async fn client_snapshots_keys_file_for_auth_and_log_redaction_without_rereading() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let dir = tempfile::tempdir().unwrap();
        let keys_path = dir.path().join("keys.json");
        let log_path = dir.path().join("logs.jsonl");
        let secret = "sk-snap-secret-9999";
        write_test_keys_file(&keys_path, &[("MERCURY_TEST_SNAP_KEY", secret)]);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let expected_auth = format!("authorization: bearer {secret}");
        let server = tokio::spawn(async move {
            let responses = [
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{{\"choices\":[{{\"message\":{{\"content\":\"echo {secret}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":3,\"completion_tokens\":2}}}}"
                ),
                format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nrejected key {secret}"
                ),
            ];
            for resp in responses {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
                assert!(
                    req.contains(&expected_auth),
                    "expected snapshotted bearer token in request, got:\n{req}"
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let logger = Arc::new(crate::logs::RequestLogger::new(
            log_path.clone(),
            crate::logs::LogSource::Cli,
            crate::config::LogContentMode::Full,
            512,
            true,
        ));
        let mut p = stub_provider(&format!("http://{addr}/v1"));
        p.api_key_env = Some("MERCURY_TEST_SNAP_KEY".into());

        let mut client = {
            let _lock = KEY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _env = EnvGuard::set(&[
                ("MERCURY_KEYS_FILE", Some(keys_path.to_str().unwrap())),
                ("MERCURY_TEST_SNAP_KEY", None),
            ]);
            let client =
                Client::new(vec![("p".into(), p)], Ledger::new(None)).with_logger(Some(logger));
            // Remove keys.json after Client::new; subsequent chat/logging must use the snapshot.
            std::fs::remove_file(&keys_path).unwrap();
            client
        };
        client.max_retries = 0;

        let ok = client
            .chat(
                &[Message::user(format!("prompt with {secret}"))],
                &ChatOptions::default(),
            )
            .await
            .unwrap();
        assert!(ok.text.contains(secret));

        let err = client
            .chat(
                &[Message::user(format!("error prompt {secret}"))],
                &ChatOptions::default(),
            )
            .await
            .unwrap_err();
        assert!(!err.to_string().contains(secret));

        server.await.unwrap();
        // Drop client (the sole owner of the logger Arc) so RequestLogger flushes to disk.
        drop(client);

        let entries = crate::logs::read_entries(&log_path).unwrap();
        assert_eq!(entries.len(), 2);

        let ok_entry = &entries[0];
        assert_eq!(ok_entry.status, crate::logs::LogStatus::Ok);
        let ok_prompt = ok_entry.prompt.as_deref().unwrap();
        let ok_response = ok_entry.response.as_deref().unwrap();
        assert!(
            !ok_prompt.contains(secret),
            "prompt leaked secret: {ok_prompt}"
        );
        assert!(ok_prompt.contains("[REDACTED]"));
        assert!(
            !ok_response.contains(secret),
            "response leaked secret: {ok_response}"
        );
        assert!(ok_response.contains("[REDACTED]"));

        let err_entry = &entries[1];
        assert_eq!(err_entry.status, crate::logs::LogStatus::Error);
        let err_prompt = err_entry.prompt.as_deref().unwrap();
        let err_summary = err_entry.error.as_deref().unwrap();
        assert!(
            !err_prompt.contains(secret),
            "error prompt leaked secret: {err_prompt}"
        );
        assert!(err_prompt.contains("[REDACTED]"));
        assert!(
            !err_summary.contains(secret),
            "error summary leaked secret: {err_summary}"
        );
    }

    #[test]
    fn client_snapshots_env_var_over_keys_file_and_deduplicates_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let keys_path = dir.path().join("keys.json");
        write_test_keys_file(
            &keys_path,
            &[
                ("MERCURY_TEST_PREC_ENV", "sk-from-store-1111"),
                ("MERCURY_TEST_PREC_STORE", "  sk-from-store-2222  "),
                ("MERCURY_TEST_PREC_DUP", "sk-from-env-1111"),
            ],
        );

        let mut p_env = provider();
        p_env.api_key_env = Some("MERCURY_TEST_PREC_ENV".into());
        let mut p_store = provider();
        p_store.api_key_env = Some("MERCURY_TEST_PREC_STORE".into());
        let mut p_dup = provider();
        p_dup.api_key_env = Some("MERCURY_TEST_PREC_DUP".into());
        let p_none = provider();

        let _lock = KEY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::set(&[
            ("MERCURY_KEYS_FILE", Some(keys_path.to_str().unwrap())),
            ("MERCURY_TEST_PREC_ENV", Some("sk-from-env-1111")),
            ("MERCURY_TEST_PREC_STORE", Some("   ")),
            ("MERCURY_TEST_PREC_DUP", None),
        ]);

        let client = Client::new(
            vec![
                ("p_env".into(), p_env),
                ("p_store".into(), p_store),
                ("p_dup".into(), p_dup),
                ("p_none".into(), p_none),
            ],
            Ledger::new(None),
        );

        assert_eq!(
            client.candidate_keys.as_ref(),
            &[
                Some("sk-from-env-1111".to_string()),
                Some("sk-from-store-2222".to_string()),
                Some("sk-from-env-1111".to_string()),
                None,
            ]
        );
        assert_eq!(
            client.candidate_secrets(),
            &[
                "sk-from-env-1111".to_string(),
                "sk-from-store-2222".to_string()
            ]
        );
    }

    #[test]
    fn client_clone_profile_and_fresh_ledger_preserve_snapshotted_keys() {
        let dir = tempfile::tempdir().unwrap();
        let keys_path = dir.path().join("keys.json");
        write_test_keys_file(&keys_path, &[("MERCURY_TEST_CLONE_KEY", "sk-clone-3333")]);

        let mut p = provider();
        p.api_key_env = Some("MERCURY_TEST_CLONE_KEY".into());
        let mut fast = std::collections::BTreeMap::new();
        fast.insert("steps".into(), toml::Value::Integer(8));
        p.profiles.insert("fast".into(), fast);

        let client = {
            let _lock = KEY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _env = EnvGuard::set(&[
                ("MERCURY_KEYS_FILE", Some(keys_path.to_str().unwrap())),
                ("MERCURY_TEST_CLONE_KEY", None),
            ]);
            let client = Client::new(vec![("p".into(), p)], Ledger::new(Some(1.0)));
            std::fs::remove_file(&keys_path).unwrap();
            client
        };

        let derived = [
            client.clone(),
            client.with_profile("fast").unwrap(),
            client.with_optional_profile(Some("fast")).unwrap(),
            client.with_fresh_ledger(),
        ];
        for next in derived {
            assert_eq!(
                next.candidate_keys.as_ref(),
                &[Some("sk-clone-3333".to_string())]
            );
            assert_eq!(next.candidate_secrets(), &["sk-clone-3333".to_string()]);
            assert!(Arc::ptr_eq(&client.candidate_keys, &next.candidate_keys));
            assert!(Arc::ptr_eq(
                &client.candidate_secrets,
                &next.candidate_secrets
            ));
        }
    }

    type RecordedModelRequests = Arc<Mutex<Vec<(String, Option<String>)>>>;

    fn start_models_server(status: u16, body: &'static str) -> (String, RecordedModelRequests) {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let seen: RecordedModelRequests = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let Ok(clone) = stream.try_clone() else {
                    continue;
                };
                let mut reader = BufReader::new(clone);
                let mut request_line = String::new();
                let _ = reader.read_line(&mut request_line);
                let mut auth = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    if let Some(v) = line.strip_prefix("authorization:").or_else(|| {
                        let lower = line.to_ascii_lowercase();
                        lower
                            .starts_with("authorization:")
                            .then(|| &line["authorization:".len()..])
                    }) {
                        auth = Some(v.trim().to_string());
                    }
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                seen_bg
                    .lock()
                    .unwrap()
                    .push((request_line.trim().to_string(), auth));
                let reason = if status == 200 { "OK" } else { "ERR" };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (url, seen)
    }

    #[tokio::test]
    async fn list_models_parses_sorts_dedups_and_sends_bearer_auth() {
        let (url, seen) = start_models_server(
            200,
            r#"{"object":"list","data":[{"id":"z-model"},{"id":"a-model"},{"id":"a-model"},{"id":"   "}]}"#,
        );
        let env_var = "MERCURY_TEST_LIST_MODELS_KEY";
        std::env::set_var(env_var, "sk-test-models-secret");
        let mut provider = stub_provider(&format!("{url}/"));
        provider.api_key_env = Some(env_var.into());

        let client = Client::new(vec![("stub".into(), provider.clone())], Ledger::new(None));
        let list = client.list_models("stub", &provider).await.unwrap();
        std::env::remove_var(env_var);

        assert_eq!(list.models, vec!["a-model", "z-model"]);
        let requests = seen.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].0.starts_with("GET /v1/models "),
            "unexpected request line: {}",
            requests[0].0
        );
        assert_eq!(
            requests[0].1.as_deref(),
            Some("Bearer sk-test-models-secret")
        );
    }

    #[tokio::test]
    async fn list_models_handles_http_404_500_malformed_and_redacts_secrets() {
        let (url_404, _) = start_models_server(404, r#"{"error":{"message":"not found"}}"#);
        let p404 = stub_provider(&url_404);
        let client = Client::new(vec![("p404".into(), p404.clone())], Ledger::new(None));
        let err = client.list_models("p404", &p404).await.unwrap_err();
        assert!(matches!(err, ProviderError::Http { status: 404, .. }));

        let (url_500, _) =
            start_models_server(500, r#"{"error":{"message":"leaked sk-secret-5000 boom"}}"#);
        let env_var = "MERCURY_TEST_LIST_MODELS_REDACT_KEY";
        std::env::set_var(env_var, "sk-secret-5000");
        let mut p500 = stub_provider(&url_500.replace("http://", "http://user:topsecret@"));
        p500.api_key_env = Some(env_var.into());
        let err500 = client.list_models("p500", &p500).await.unwrap_err();
        std::env::remove_var(env_var);
        let msg = err500.to_string();
        assert!(matches!(err500, ProviderError::Http { status: 500, .. }));
        assert!(!msg.contains("sk-secret-5000"), "secret leaked: {msg}");
        assert!(!msg.contains("topsecret"), "url creds leaked: {msg}");

        let (url_bad, _) = start_models_server(200, r#"{"unexpected": true}"#);
        let pbad = stub_provider(&url_bad);
        let err_bad = client.list_models("pbad", &pbad).await.unwrap_err();
        assert!(matches!(err_bad, ProviderError::Malformed { .. }));

        let (url_header_leak, _) = start_models_server(
            200,
            r#"{"data": "leaked gw-secret-token-9999 and bearer-gw-token-8888"}"#,
        );
        let mut p_hdr = stub_provider(&url_header_leak);
        p_hdr
            .headers
            .insert("X-Gateway-Token".into(), "gw-secret-token-9999".into());
        p_hdr.headers.insert(
            "X-Proxy-Authorization".into(),
            "Bearer bearer-gw-token-8888".into(),
        );
        let err_hdr = client.list_models("phdr", &p_hdr).await.unwrap_err();
        let hdr_msg = err_hdr.to_string();
        assert!(matches!(err_hdr, ProviderError::Malformed { .. }));
        assert!(
            !hdr_msg.contains("gw-secret-token-9999"),
            "custom header secret leaked in malformed /models error: {hdr_msg}"
        );
        assert!(
            !hdr_msg.contains("bearer-gw-token-8888"),
            "bearer header secret leaked in malformed /models error: {hdr_msg}"
        );
        assert!(
            hdr_msg.contains("[REDACTED]"),
            "expected [REDACTED] marker in malformed /models error: {hdr_msg}"
        );
        let info = crate::ErrorInfo::from_provider(&err_hdr);
        assert_eq!(info.error_code, "malformed_response");
        assert!(!info.retryable);
        assert_eq!(info.http_status, None);
    }

    #[tokio::test]
    async fn chat_one_and_list_models_redact_urls_and_secrets_in_http_and_malformed_errors() {
        use std::io::Write;
        use std::net::TcpListener;

        fn start_raw_server(status: u16, content_type: &'static str, body: &'static str) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/v1", listener.local_addr().unwrap());
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    let mut buf = [0u8; 4096];
                    let _ = std::io::Read::read(&mut stream, &mut buf);
                    let reason = if status == 200 { "OK" } else { "ERR" };
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status} {reason}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                }
            });
            url
        }

        let env_var = "MERCURY_TEST_ERROR_REDACTION_PARITY_KEY";
        let api_key = "sk-parity-secret-1111";
        let header_secret = "hdr-parity-secret-2222";
        let leaked_markers = ["alice", "urlpass", "sk-query-3333", api_key, header_secret];

        let make_provider = |base: &str| {
            let cred_url = format!(
                "{}?api_key=sk-query-3333&model=llada",
                base.replace("http://", "http://alice:urlpass@")
            );
            let mut p = stub_provider(&cred_url);
            p.api_key_env = Some(env_var.into());
            p.headers
                .insert("x-api-key".into(), header_secret.to_string());
            p
        };

        let assert_redacted = |label: &str, err: &ProviderError| {
            let display = err.to_string();
            let debug = format!("{err:?}");
            let (base_url, detail_or_body) = match err {
                ProviderError::Http { base_url, body, .. } => (base_url.as_str(), body.as_str()),
                ProviderError::Malformed {
                    base_url, detail, ..
                } => (base_url.as_str(), detail.as_str()),
                other => panic!("{label}: unexpected error variant: {other:?}"),
            };
            for marker in leaked_markers {
                assert!(
                    !base_url.contains(marker),
                    "{label}: base_url leaked `{marker}`: {base_url}"
                );
                assert!(
                    !detail_or_body.contains(marker),
                    "{label}: body/detail leaked `{marker}`: {detail_or_body}"
                );
                assert!(
                    !debug.contains(marker),
                    "{label}: Debug leaked `{marker}`: {debug}"
                );
                assert!(
                    !display.contains(marker),
                    "{label}: Display leaked `{marker}`: {display}"
                );
            }
            assert!(
                base_url.contains("http://[REDACTED]@") && base_url.contains("api_key=[REDACTED]"),
                "{label}: expected redacted base_url, got: {base_url}"
            );
            assert!(
                detail_or_body.contains("[REDACTED]"),
                "{label}: expected redacted secret in body/detail, got: {detail_or_body}"
            );
        };

        std::env::set_var(env_var, api_key);

        let http_url = start_raw_server(
            404,
            "application/json",
            r#"{"error":{"message":"missing sk-parity-secret-1111 and hdr-parity-secret-2222"}}"#,
        );
        let malformed_json_url = start_raw_server(
            200,
            "application/json",
            r#"{"data":"sk-parity-secret-1111 hdr-parity-secret-2222"}"#,
        );
        let malformed_sse_url = start_raw_server(
            200,
            "text/event-stream",
            "data: {\"error\":{\"message\":\"sse sk-parity-secret-1111 hdr-parity-secret-2222\"}}\n\n",
        );

        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();

        // 1. chat_one HTTP error
        let p_chat_http = make_provider(&http_url);
        let mut c_chat_http =
            Client::new(vec![("p".into(), p_chat_http.clone())], Ledger::new(None));
        c_chat_http.max_retries = 0;
        let err_chat_http = c_chat_http
            .chat_one(
                0,
                false,
                "p",
                &p_chat_http,
                Some(api_key),
                None,
                &msgs,
                &opts,
                None,
                None,
            )
            .await
            .unwrap_err();

        // 2. list_models HTTP error
        let err_models_http = c_chat_http
            .list_models("p", &p_chat_http)
            .await
            .unwrap_err();

        // 3. chat_one -> parse Malformed error (non-JSON echoing secrets)
        let malformed_chat_url = start_raw_server(
            200,
            "application/json",
            "not-json sk-parity-secret-1111 hdr-parity-secret-2222",
        );
        let p_chat_bad = make_provider(&malformed_chat_url);
        let err_chat_malformed = c_chat_http
            .chat_one(
                0,
                false,
                "p",
                &p_chat_bad,
                Some(api_key),
                None,
                &msgs,
                &opts,
                None,
                None,
            )
            .await
            .unwrap_err();

        // 4. chat_one -> read_stream Malformed error (SSE error echoing secrets)
        let p_sse_bad = make_provider(&malformed_sse_url);
        let mut sink = |_: &str| {};
        let err_sse_malformed = c_chat_http
            .chat_one(
                0,
                false,
                "p",
                &p_sse_bad,
                Some(api_key),
                None,
                &msgs,
                &opts,
                None,
                Some(&mut sink),
            )
            .await
            .unwrap_err();

        // 5. list_models Malformed error (invalid /models JSON echoing secrets in serde error)
        let p_models_bad = make_provider(&malformed_json_url);
        let err_models_malformed = c_chat_http
            .list_models("p", &p_models_bad)
            .await
            .unwrap_err();

        std::env::remove_var(env_var);

        assert!(matches!(
            err_chat_http,
            ProviderError::Http { status: 404, .. }
        ));
        assert_redacted("chat_one Http", &err_chat_http);

        assert!(matches!(
            err_models_http,
            ProviderError::Http { status: 404, .. }
        ));
        assert_redacted("list_models Http", &err_models_http);

        assert!(matches!(
            err_chat_malformed,
            ProviderError::Malformed { .. }
        ));
        assert_redacted("chat_one parse Malformed", &err_chat_malformed);

        assert!(matches!(err_sse_malformed, ProviderError::Malformed { .. }));
        assert_redacted("chat_one read_stream Malformed", &err_sse_malformed);

        assert!(matches!(
            err_models_malformed,
            ProviderError::Malformed { .. }
        ));
        assert_redacted("list_models Malformed", &err_models_malformed);
    }

    #[tokio::test]
    async fn shutdown_cancels_inflight_http_without_fallback_or_cooldown() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let slow_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_addr = slow_listener.local_addr().unwrap();
        let slow_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let slow_hits_bg = slow_hits.clone();
        let (req_seen_tx, req_seen_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let mut tx = Some(req_seen_tx);
            if let Ok((mut sock, _)) = slow_listener.accept().await {
                slow_hits_bg.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                if let Some(t) = tx.take() {
                    let _ = t.send(());
                }
                tokio::time::sleep(Duration::from_secs(30)).await;
                let _ = sock.shutdown().await;
            }
        });

        let fallback_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fallback_addr = fallback_listener.local_addr().unwrap();
        let fallback_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fallback_hits_bg = fallback_hits.clone();
        tokio::spawn(async move {
            if let Ok((_sock, _)) = fallback_listener.accept().await {
                fallback_hits_bg.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let mut primary = crate::test_support::stub_provider(&format!("http://{slow_addr}/v1"));
        primary.timeout_secs = Some(30);
        let fallback = crate::test_support::stub_provider(&format!("http://{fallback_addr}/v1"));
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(None);
        let client = Client::new(
            vec![("primary".into(), primary), ("fallback".into(), fallback)],
            Ledger::new(None),
        )
        .with_shutdown(Some(shutdown_rx));

        let started = Instant::now();
        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();
        let chat_fut = client.chat(&msgs, &opts);
        tokio::pin!(chat_fut);

        let err = tokio::select! {
            res = &mut chat_fut => res.unwrap_err(),
            _ = req_seen_rx => {
                let _ = shutdown_tx.send(Some(143));
                chat_fut.await.unwrap_err()
            }
        };

        assert!(
            matches!(err, ProviderError::Cancelled { signal: 143 }),
            "expected Cancelled(143), got {err:?}"
        );
        assert!(!err.is_transport());
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(slow_hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(fallback_hits.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(
            matches!(
                client.circuits.states.lock().unwrap()[0],
                CircuitState::Closed {
                    consecutive_failures: 0
                }
            ),
            "cancellation must not record a provider cooldown"
        );
    }

    #[tokio::test]
    async fn shutdown_cancels_retry_backoff_and_sse_stream() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Retry backoff cancellation on HTTP 503 with long Retry-After.
        let retry_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let retry_addr = retry_listener.local_addr().unwrap();
        let (retry_seen_tx, retry_seen_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = retry_listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 503 Service Unavailable\r\nretry-after: 30\r\ncontent-length: 4\r\nconnection: close\r\n\r\nbusy";
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
                let _ = retry_seen_tx.send(());
            }
        });
        let p_retry = crate::test_support::stub_provider(&format!("http://{retry_addr}/v1"));
        let (tx1, rx1) = tokio::sync::watch::channel(None);
        let client1 =
            Client::new(vec![("p".into(), p_retry)], Ledger::new(None)).with_shutdown(Some(rx1));
        let started1 = Instant::now();
        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();
        let fut1 = client1.chat(&msgs, &opts);
        tokio::pin!(fut1);
        let err1 = tokio::select! {
            res = &mut fut1 => res.unwrap_err(),
            _ = retry_seen_rx => {
                tokio::time::sleep(Duration::from_millis(20)).await;
                let _ = tx1.send(Some(130));
                fut1.await.unwrap_err()
            }
        };
        assert!(matches!(err1, ProviderError::Cancelled { signal: 130 }));
        assert!(started1.elapsed() < Duration::from_secs(1));

        // 2. SSE stream chunk cancellation.
        let sse_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sse_addr = sse_listener.local_addr().unwrap();
        let (sse_seen_tx, sse_seen_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = sse_listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
                let _ = sock.write_all(head.as_bytes()).await;
                let ev = "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n";
                let _ = sock.write_all(ev.as_bytes()).await;
                let _ = sock.flush().await;
                let _ = sse_seen_tx.send(());
                tokio::time::sleep(Duration::from_secs(30)).await;
            }
        });
        struct CollectSink(String);
        impl StreamSink for CollectSink {
            fn push(&mut self, delta: &str) -> bool {
                self.0.push_str(delta);
                !delta.is_empty()
            }
        }
        let p_sse = crate::test_support::stub_provider(&format!("http://{sse_addr}/v1"));
        let (tx2, rx2) = tokio::sync::watch::channel(None);
        let client2 =
            Client::new(vec![("sse".into(), p_sse)], Ledger::new(None)).with_shutdown(Some(rx2));
        let mut sink = CollectSink(String::new());
        let started2 = Instant::now();
        let fut2 = client2.chat_stream(&msgs, &opts, &mut sink);
        tokio::pin!(fut2);
        let err2 = tokio::select! {
            res = &mut fut2 => res.unwrap_err(),
            _ = sse_seen_rx => {
                tokio::time::sleep(Duration::from_millis(20)).await;
                let _ = tx2.send(Some(143));
                fut2.await.unwrap_err()
            }
        };
        assert!(matches!(err2, ProviderError::Cancelled { signal: 143 }));
        assert!(started2.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn http_401_and_403_distinguish_key_store_from_env_source() {
        for status in [401u16, 403u16] {
            let from_store = ProviderError::Http {
                provider: "zenmux".into(),
                status,
                body: "Invalid API key".into(),
                base_url: "https://zenmux.ai/api/v1".into(),
                model: "inclusionai/llada2.1-flash".into(),
                api_key_env: Some("ZENMUX_API_KEY".into()),
                api_key_source: Some(KeySource::Store),
                structured_output_rejection: false,
                retry_after_ms: None,
            }
            .to_string();
            assert!(
                from_store.contains("keys.json")
                    && from_store.contains("mercury keys set zenmux")
                    && !from_store.contains("Check $ZENMUX_API_KEY"),
                "unexpected store 401/403 message: {from_store}"
            );

            let from_env = ProviderError::Http {
                provider: "zenmux".into(),
                status,
                body: "Invalid API key".into(),
                base_url: "https://zenmux.ai/api/v1".into(),
                model: "inclusionai/llada2.1-flash".into(),
                api_key_env: Some("ZENMUX_API_KEY".into()),
                api_key_source: Some(KeySource::Env),
                structured_output_rejection: false,
                retry_after_ms: None,
            }
            .to_string();
            assert!(
                from_env.contains("Check $ZENMUX_API_KEY.")
                    && !from_env.contains("keys.json")
                    && !from_env.contains("mercury keys set"),
                "unexpected env 401/403 message: {from_env}"
            );
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn client_chat_and_list_models_attach_key_source_on_http_401() {
        let dir = tempfile::tempdir().unwrap();
        let keys_path = dir.path().join("keys.json");
        write_test_keys_file(&keys_path, &[("MERCURY_TEST_401_KEY", "sk-store-bad-1234")]);

        let (models_url, _) = start_models_server(401, r#"{"error":{"message":"bad key"}}"#);
        let (chat_store_url, _) = start_models_server(401, r#"{"error":{"message":"bad key"}}"#);
        let (chat_env_url, _) = start_models_server(401, r#"{"error":{"message":"bad key"}}"#);

        let mut p_chat_store = stub_provider(&chat_store_url);
        p_chat_store.api_key_env = Some("MERCURY_TEST_401_KEY".into());
        let mut p_chat_env = stub_provider(&chat_env_url);
        p_chat_env.api_key_env = Some("MERCURY_TEST_401_KEY".into());
        let mut p_models = stub_provider(&models_url);
        p_models.api_key_env = Some("MERCURY_TEST_401_KEY".into());

        // 1. Key from keys.json -> error points to keys.json and `mercury keys set`.
        let (chat_client, models_client) = {
            let _lock = KEY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _env = EnvGuard::set(&[
                ("MERCURY_KEYS_FILE", Some(keys_path.to_str().unwrap())),
                ("MERCURY_TEST_401_KEY", None),
            ]);
            let chat_client = Client::new(vec![("zenmux".into(), p_chat_store)], Ledger::new(None));
            let models_client = Client::new(vec![], Ledger::new(None));
            (chat_client, models_client)
        };

        let chat_err = chat_client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            chat_err,
            ProviderError::Http {
                status: 401,
                api_key_source: Some(KeySource::Store),
                ..
            }
        ));
        let chat_msg = chat_err.to_string();
        assert!(chat_msg.contains("keys.json"), "{chat_msg}");
        assert!(chat_msg.contains("mercury keys set zenmux"), "{chat_msg}");

        // list_models resolves key_with_source at call time.
        let models_err = {
            let _lock = KEY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _env = EnvGuard::set(&[
                ("MERCURY_KEYS_FILE", Some(keys_path.to_str().unwrap())),
                ("MERCURY_TEST_401_KEY", None),
            ]);
            models_client
                .list_models("zenmux", &p_models)
                .await
                .unwrap_err()
        };
        assert!(matches!(
            models_err,
            ProviderError::Http {
                status: 401,
                api_key_source: Some(KeySource::Store),
                ..
            }
        ));
        assert!(models_err.to_string().contains("mercury keys set zenmux"));

        // 2. Key from env -> error keeps `Check $MERCURY_TEST_401_KEY.`.
        let env_client = {
            let _lock = KEY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _env = EnvGuard::set(&[
                ("MERCURY_KEYS_FILE", Some(keys_path.to_str().unwrap())),
                ("MERCURY_TEST_401_KEY", Some("sk-env-bad-5678")),
            ]);
            Client::new(vec![("zenmux".into(), p_chat_env)], Ledger::new(None))
        };
        let env_err = env_client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            env_err,
            ProviderError::Http {
                status: 401,
                api_key_source: Some(KeySource::Env),
                ..
            }
        ));
        assert!(env_err.to_string().contains("Check $MERCURY_TEST_401_KEY."));
    }

    #[tokio::test]
    async fn shutdown_cancels_list_models() {
        use tokio::io::AsyncReadExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (seen_tx, seen_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let _ = seen_tx.send(());
                tokio::time::sleep(Duration::from_secs(30)).await;
            }
        });

        let provider = crate::test_support::stub_provider(&format!("http://{addr}/v1"));
        let (tx, rx) = tokio::sync::watch::channel(None);
        let client = Client::new(Vec::new(), Ledger::new(None)).with_shutdown(Some(rx));
        let started = Instant::now();
        let fut = client.list_models("slow", &provider);
        tokio::pin!(fut);
        let err = tokio::select! {
            res = &mut fut => res.unwrap_err(),
            _ = seen_rx => {
                let _ = tx.send(Some(130));
                fut.await.unwrap_err()
            }
        };

        assert!(
            matches!(err, ProviderError::Cancelled { signal: 130 }),
            "expected Cancelled(130), got {err:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn chat_inner_with_empty_candidates_returns_all_failed_without_panicking() {
        let client = Client::new(vec![], Ledger::new(None));
        let msgs = vec![Message::user("hello")];
        let err = client
            .chat(&msgs, &ChatOptions::default())
            .await
            .expect_err("empty candidate list must return an error");
        match err {
            ProviderError::AllFailed { attempts } => assert!(attempts.is_empty()),
            other => panic!("expected ProviderError::AllFailed with empty attempts, got {other:?}"),
        }
    }
}
