//! OpenAI-compatible chat client with timeouts, jittered retries, `Retry-After`
//! support, provider fallback and a shared spend ledger.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

use crate::config::Provider;

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("could not reach {provider} at {url}: {source}")]
    Connect {
        provider: String,
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("{provider} returned HTTP {status}: {body}")]
    Http {
        provider: String,
        status: u16,
        body: String,
    },
    #[error("{provider} returned an unreadable response: {detail}")]
    Malformed { provider: String, detail: String },
    #[error("spend limit reached: ${spent:.4} of ${limit:.4} used")]
    Budget { spent: f64, limit: f64 },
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
            ProviderError::Budget { .. } => false,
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

/// Lock-free USD spend counter shared by every request in one invocation.
#[derive(Debug, Default)]
pub struct Ledger {
    micro_usd: AtomicU64,
    pub limit_usd: Option<f64>,
}

impl Ledger {
    pub fn new(limit_usd: Option<f64>) -> Arc<Self> {
        Arc::new(Self {
            micro_usd: AtomicU64::new(0),
            limit_usd,
        })
    }
    pub fn spent(&self) -> f64 {
        self.micro_usd.load(Ordering::Relaxed) as f64 / 1e6
    }
    pub fn record(&self, usd: f64) {
        if usd > 0.0 {
            self.micro_usd
                .fetch_add((usd * 1e6).round() as u64, Ordering::Relaxed);
        }
    }
    pub fn check(&self) -> Result<(), ProviderError> {
        match self.limit_usd {
            Some(limit) if self.spent() >= limit => Err(ProviderError::Budget {
                spent: self.spent(),
                limit,
            }),
            _ => Ok(()),
        }
    }
}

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
            rate_limit_default_cooldown: Duration::from_secs(30),
            transient_base_cooldown: Duration::from_secs(30),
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
    ) -> Duration {
        match err {
            ProviderError::Http { status, .. } if matches!(*status, 401..=404) => {
                self.config.auth_cooldown
            }
            ProviderError::Http { status: 429, .. } => {
                retry_after.unwrap_or(self.config.rate_limit_default_cooldown)
            }
            _ => {
                let shift = trips.saturating_sub(1).min(16);
                let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
                self.config
                    .transient_base_cooldown
                    .saturating_mul(factor)
                    .min(self.config.transient_max_cooldown)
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
    ) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut states[index];
        match *state {
            ProviderState::Closed => {
                let trips = 1;
                let until = now + self.cooldown_for(err, retry_after, trips);
                *state = ProviderState::Open { until, trips };
            }
            ProviderState::HalfOpen { trips, .. } => {
                let next_trips = trips.saturating_add(1);
                let until = now + self.cooldown_for(err, retry_after, next_trips);
                *state = ProviderState::Open {
                    until,
                    trips: next_trips,
                };
            }
            ProviderState::Open { until, trips } => {
                if now >= until {
                    let next_trips = trips.saturating_add(1);
                    let next_until = now + self.cooldown_for(err, retry_after, next_trips);
                    *state = ProviderState::Open {
                        until: next_until,
                        trips: next_trips,
                    };
                } else {
                    // Concurrent failure from the same wave that already tripped the circuit:
                    // do not inflate consecutive trips, but honor a longer error-class cooldown.
                    let candidate_until = now + self.cooldown_for(err, retry_after, trips.max(1));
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
        }
    }

    pub fn with_circuit_config(mut self, config: CircuitConfig) -> Self {
        self.health = CircuitBreaker::new(self.candidates.len(), config);
        self
    }

    pub fn candidates(&self) -> &[(String, Provider)] {
        &self.candidates
    }

    /// Send one chat request, walking the provider list on transport failures.
    pub async fn chat(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Completion, ProviderError> {
        if self.candidates.len() <= 1 {
            let mut failed = Vec::new();
            let mut last_err = None;
            for (name, provider) in &self.candidates {
                self.ledger.check()?;
                match self
                    .chat_one(name, provider, messages, opts, self.max_retries)
                    .await
                {
                    Ok(mut c) => {
                        c.fell_back_from = failed;
                        return Ok(c);
                    }
                    Err((e, _)) if e.is_transport() => {
                        failed.push(name.clone());
                        last_err = Some(e);
                    }
                    Err((e, _)) => return Err(e),
                }
            }
            return Err(last_err.expect("at least one candidate provider"));
        }

        let mut failed = Vec::new();
        let mut skipped: Vec<(usize, Instant)> = Vec::new();
        let mut last_err = None;

        for (idx, (name, provider)) in self.candidates.iter().enumerate() {
            self.ledger.check()?;
            let now = Instant::now();
            let (mut probe_guard, max_retries) = match self.health.acquire(idx, now) {
                CandidateDecision::Attempt => (None, self.max_retries),
                CandidateDecision::Probe(guard) => (Some(guard), 0),
                CandidateDecision::Skip { retry_at } => {
                    failed.push(name.clone());
                    skipped.push((idx, retry_at));
                    continue;
                }
            };

            match self
                .chat_one(name, provider, messages, opts, max_retries)
                .await
            {
                Ok(mut c) => {
                    self.health.record_success(idx);
                    if let Some(guard) = probe_guard.as_mut() {
                        guard.disarm();
                    }
                    c.fell_back_from = failed;
                    return Ok(c);
                }
                Err((e, retry_after)) if e.is_transport() => {
                    self.health
                        .record_failure(idx, &e, retry_after, Instant::now());
                    if let Some(guard) = probe_guard.as_mut() {
                        guard.disarm();
                    }
                    failed.push(name.clone());
                    last_err = Some(e);
                }
                Err((e, _)) => return Err(e),
            }
        }

        if let Some(err) = last_err {
            return Err(err);
        }

        // Every candidate was Open or HalfOpen (busy): attempt recovery ordered by
        // earliest cooldown expiration so chat always performs a real attempt.
        skipped.sort_by_key(|&(_, retry_at)| retry_at);
        failed.clear();
        for (idx, _) in skipped {
            self.ledger.check()?;
            let (name, provider) = &self.candidates[idx];
            match self.chat_one(name, provider, messages, opts, 0).await {
                Ok(mut c) => {
                    self.health.record_success(idx);
                    c.fell_back_from = failed;
                    return Ok(c);
                }
                Err((e, retry_after)) if e.is_transport() => {
                    self.health
                        .record_failure(idx, &e, retry_after, Instant::now());
                    failed.push(name.clone());
                    last_err = Some(e);
                }
                Err((e, _)) => return Err(e),
            }
        }

        Err(last_err.expect("at least one candidate provider"))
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
    ) -> Result<Completion, (ProviderError, Option<Duration>)> {
        let url = format!(
            "{}/chat/completions",
            provider.base_url.trim_end_matches('/')
        );
        let body = Self::build_body(provider, messages, opts);
        let timeout = Duration::from_secs(provider.timeout_secs.unwrap_or(120));
        let mut attempt = 0u32;
        loop {
            let started = Instant::now();
            let mut req = self.http.post(&url).timeout(timeout).json(&body);
            if let Some(key) = provider.api_key() {
                req = req.bearer_auth(key);
            }
            let result = req.send().await;
            let (err, wait) = match result {
                Err(e) => {
                    let err = ProviderError::Connect {
                        provider: name.into(),
                        url: url.clone(),
                        source: e,
                    };
                    // A refused connection will not heal in a few hundred ms; fail over fast.
                    if let ProviderError::Connect { source, .. } = &err {
                        if source.is_connect() {
                            return Err((err, None));
                        }
                    }
                    (err, None)
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if resp.status().is_success() {
                        let bytes = resp.bytes().await.map_err(|e| {
                            (
                                ProviderError::Malformed {
                                    provider: name.into(),
                                    detail: e.to_string(),
                                },
                                None,
                            )
                        })?;
                        let latency_ms = started.elapsed().as_millis() as u64;
                        return self
                            .parse(name, provider, &bytes, latency_ms)
                            .map_err(|e| (e, None));
                    }
                    let wait = retry_after(&resp);
                    let text = resp.text().await.unwrap_or_default();
                    let err = ProviderError::Http {
                        provider: name.into(),
                        status,
                        body: truncate(text.trim(), 400),
                    };
                    if !(status == 408 || status == 429 || status >= 500) {
                        return Err((err, wait));
                    }
                    (err, wait)
                }
            };
            if attempt >= max_retries {
                return Err((err, wait));
            }
            attempt += 1;
            let backoff = self.base_backoff_ms * 2u64.pow(attempt - 1);
            let jitter = rand::thread_rng().gen_range(0..=backoff / 2 + 1);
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
    ) -> Result<Completion, ProviderError> {
        let wire: WireResponse =
            serde_json::from_slice(bytes).map_err(|e| ProviderError::Malformed {
                provider: name.into(),
                detail: format!(
                    "{e}; body starts: {}",
                    truncate(&String::from_utf8_lossy(bytes), 200)
                ),
            })?;
        let choice = wire
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| ProviderError::Malformed {
                provider: name.into(),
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
        if let Some(c) = usage.cost_usd {
            self.ledger.record(c);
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
        l.record(0.02);
        assert!(matches!(l.check(), Err(ProviderError::Budget { .. })));
    }

    #[test]
    fn transport_classification() {
        let e = ProviderError::Http {
            provider: "p".into(),
            status: 400,
            body: String::new(),
        };
        assert!(!e.is_transport());
        let e = ProviderError::Http {
            provider: "p".into(),
            status: 503,
            body: String::new(),
        };
        assert!(e.is_transport());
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
            };
            assert_eq!(cb.cooldown_for(&err, None, 1), Duration::from_secs(300));
            assert_eq!(cb.cooldown_for(&err, None, 5), Duration::from_secs(300));
        }

        let rate_err = ProviderError::Http {
            provider: "p".into(),
            status: 429,
            body: String::new(),
        };
        assert_eq!(cb.cooldown_for(&rate_err, None, 1), Duration::from_secs(30));
        assert_eq!(
            cb.cooldown_for(&rate_err, Some(Duration::from_secs(12)), 1),
            Duration::from_secs(12)
        );

        let transient = ProviderError::Http {
            provider: "p".into(),
            status: 503,
            body: String::new(),
        };
        assert_eq!(
            cb.cooldown_for(&transient, None, 1),
            Duration::from_secs(30)
        );
        assert_eq!(
            cb.cooldown_for(&transient, None, 2),
            Duration::from_secs(60)
        );
        assert_eq!(
            cb.cooldown_for(&transient, None, 3),
            Duration::from_secs(120)
        );
        assert_eq!(
            cb.cooldown_for(&transient, None, 4),
            Duration::from_secs(120)
        );

        let malformed = ProviderError::Malformed {
            provider: "p".into(),
            detail: "bad".into(),
        };
        assert_eq!(
            cb.cooldown_for(&malformed, None, 1),
            Duration::from_secs(30)
        );
        assert_eq!(
            cb.cooldown_for(&malformed, None, 2),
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

    fn ok_body(text: &str) -> String {
        json!({
            "model": "m",
            "choices": [{ "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
        })
        .to_string()
    }

    fn provider_at(url: &str) -> Provider {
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
            (200, None, ok_body("ok"))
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
            (200, None, ok_body("ok"))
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
                    (200, None, ok_body("primary-ok"))
                } else {
                    (status, None, json!({"error": "fail"}).to_string())
                }
            }
        })
        .await;
        let fallback = MockServer::start(|_| async { (200, None, ok_body("fallback-ok")) }).await;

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
                    (200, None, ok_body("primary-ok"))
                }
            }
        })
        .await;
        let fallback = MockServer::start(|_| async { (200, None, ok_body("fallback-ok")) }).await;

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
                    (200, None, ok_body("primary-recovered"))
                }
            }
        })
        .await;
        let fallback = MockServer::start(|_| async { (200, None, ok_body("fallback-ok")) }).await;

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
                    (200, None, ok_body("late"))
                } else {
                    (200, None, ok_body("recovered"))
                }
            }
        })
        .await;
        let fallback = MockServer::start(|_| async { (200, None, ok_body("fallback-ok")) }).await;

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
                    (200, None, ok_body("secondary-recovered"))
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
        assert!(matches!(err, ProviderError::Http { status: 503, .. }));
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
                (200, None, ok_body("ok"))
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
        let fallback = MockServer::start(|_| async { (200, None, ok_body("fallback")) }).await;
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
}
