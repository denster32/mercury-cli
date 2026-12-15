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

/// Default duration to skip a provider after a transport failure.
pub const DEFAULT_COOLDOWN: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    candidates: Vec<(String, Provider)>,
    pub ledger: Arc<Ledger>,
    pub max_retries: u32,
    pub base_backoff_ms: u64,
    pub cooldown: Duration,
    cooldowns: Arc<Mutex<Vec<Option<Instant>>>>,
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
        let cooldowns = Arc::new(Mutex::new(vec![None; candidates.len()]));
        Self {
            http,
            candidates,
            ledger,
            max_retries: 2,
            base_backoff_ms: 400,
            cooldown: DEFAULT_COOLDOWN,
            cooldowns,
        }
    }

    pub fn candidates(&self) -> &[(String, Provider)] {
        &self.candidates
    }

    fn cooldown_skip_mask(&self) -> Vec<bool> {
        if self.candidates.len() <= 1 {
            return vec![false; self.candidates.len()];
        }
        let now = Instant::now();
        let slots = self.cooldowns.lock().unwrap_or_else(|e| e.into_inner());
        let flags: Vec<bool> = slots
            .iter()
            .map(|until| until.is_some_and(|t| t > now))
            .collect();
        if flags.iter().all(|&s| s) {
            vec![false; self.candidates.len()]
        } else {
            flags
        }
    }

    fn record_cooldown(&self, idx: usize) {
        let until = Instant::now() + self.cooldown;
        let mut slots = self.cooldowns.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.get_mut(idx) {
            *slot = Some(until);
        }
    }

    fn clear_cooldown(&self, idx: usize) {
        let mut slots = self.cooldowns.lock().unwrap_or_else(|e| e.into_inner());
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
        let skip = self.cooldown_skip_mask();
        let mut failed = Vec::new();
        let mut last_err = None;
        for (idx, (name, provider)) in self.candidates.iter().enumerate() {
            if skip[idx] {
                failed.push(name.clone());
                continue;
            }
            self.ledger.check()?;
            match self.chat_one(name, provider, messages, opts).await {
                Ok(mut c) => {
                    self.clear_cooldown(idx);
                    c.fell_back_from = failed;
                    return Ok(c);
                }
                Err(e) if e.is_transport() => {
                    self.record_cooldown(idx);
                    failed.push(name.clone());
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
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
    ) -> Result<Completion, ProviderError> {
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
                            return Err(err);
                        }
                    }
                    (err, None)
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if resp.status().is_success() {
                        let bytes = resp.bytes().await.map_err(|e| ProviderError::Malformed {
                            provider: name.into(),
                            detail: e.to_string(),
                        })?;
                        let latency_ms = started.elapsed().as_millis() as u64;
                        return self.parse(name, provider, &bytes, latency_ms);
                    }
                    let wait = retry_after(&resp);
                    let text = resp.text().await.unwrap_or_default();
                    let err = ProviderError::Http {
                        provider: name.into(),
                        status,
                        body: truncate(text.trim(), 400),
                    };
                    if !(status == 408 || status == 429 || status >= 500) {
                        return Err(err);
                    }
                    (err, wait)
                }
            };
            if attempt >= self.max_retries {
                return Err(err);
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
        assert!(matches!(err1, ProviderError::Http { status: 503, .. }));
        assert_eq!(p1.count(), 1);
        assert_eq!(p2.count(), 1);

        // Second call with all candidates in cooldown ignores filtering and tries both.
        let err2 = client.chat(&msgs, &opts).await.unwrap_err();
        assert!(matches!(err2, ProviderError::Http { status: 503, .. }));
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
}
