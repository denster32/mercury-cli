//! OpenAI-compatible chat client with timeouts, jittered retries, `Retry-After`
//! support, provider fallback and a shared spend ledger.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use tokio::sync::Mutex;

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
    #[error(
        "spend limit (${limit:.4}) cannot be enforced for provider `{provider}`: no token prices or server-reported cost available"
    )]
    UnpricedBudget { provider: String, limit: f64 },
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
            ProviderError::Budget { .. } | ProviderError::UnpricedBudget { .. } => false,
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

/// Shared USD spend counter for one invocation, with an async gate when capped.
#[derive(Debug, Default)]
pub struct Ledger {
    micro_usd: AtomicU64,
    pub limit_usd: Option<f64>,
    gate: Mutex<()>,
}

impl Ledger {
    pub fn new(limit_usd: Option<f64>) -> Arc<Self> {
        Arc::new(Self {
            micro_usd: AtomicU64::new(0),
            limit_usd,
            gate: Mutex::new(()),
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

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    candidates: Vec<(String, Provider)>,
    pub ledger: Arc<Ledger>,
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
        Self {
            http,
            candidates,
            ledger,
            max_retries: 2,
            base_backoff_ms: 400,
        }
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
        let _guard = if self.ledger.limit_usd.is_some() {
            Some(self.ledger.gate.lock().await)
        } else {
            None
        };
        let mut failed = Vec::new();
        let mut last_err = None;
        for (name, provider) in &self.candidates {
            self.ledger.check()?;
            if let Some(limit) = self.ledger.limit_usd {
                if provider.price_in_per_mtok.is_none()
                    && provider.price_out_per_mtok.is_none()
                    && !provider.request_usage_cost
                {
                    return Err(ProviderError::UnpricedBudget {
                        provider: name.clone(),
                        limit,
                    });
                }
            }
            match self.chat_one(name, provider, messages, opts).await {
                Ok(mut c) => {
                    c.fell_back_from = failed;
                    return Ok(c);
                }
                Err(e) if e.is_transport() => {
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
        } else if let Some(limit) = self.ledger.limit_usd {
            return Err(ProviderError::UnpricedBudget {
                provider: name.into(),
                limit,
            });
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
    fn unpriced_budget_is_not_transport() {
        let e = ProviderError::UnpricedBudget {
            provider: "custom".into(),
            limit: 0.5,
        };
        assert!(!e.is_transport());
    }

    struct TestServer {
        url: String,
        requests: Arc<std::sync::atomic::AtomicUsize>,
        max_in_flight: Arc<std::sync::atomic::AtomicUsize>,
    }

    async fn spawn_test_server(
        delay: Duration,
        barrier: Option<Arc<tokio::sync::Barrier>>,
        body_json: Value,
    ) -> TestServer {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));

        let reqs = requests.clone();
        let cur = in_flight.clone();
        let max = max_in_flight.clone();
        let payload = body_json.to_string();

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let reqs = reqs.clone();
                let cur = cur.clone();
                let max = max.clone();
                let barrier = barrier.clone();
                let payload = payload.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    reqs.fetch_add(1, Ordering::SeqCst);
                    let active = cur.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(active, Ordering::SeqCst);
                    if let Some(b) = barrier {
                        let _ = tokio::time::timeout(Duration::from_secs(2), b.wait()).await;
                    }
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    cur.fetch_sub(1, Ordering::SeqCst);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        TestServer {
            url,
            requests,
            max_in_flight,
        }
    }

    fn priced_provider(url: &str) -> Provider {
        Provider {
            base_url: url.into(),
            model: "m".into(),
            api_key_env: None,
            diffusion: false,
            price_in_per_mtok: Some(1.0),
            price_out_per_mtok: Some(2.0),
            extra: BTreeMap::new(),
            timeout_secs: Some(5),
            request_usage_cost: false,
        }
    }

    #[tokio::test]
    async fn capped_requests_serialize_and_stop_at_limit() {
        let server = spawn_test_server(
            Duration::from_millis(25),
            None,
            json!({
                "model": "m",
                "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
            }),
        )
        .await;
        // Each request costs $0.0002; cap at $0.0001 stops after the first call.
        let client = Client::new(
            vec![("p".into(), priced_provider(&server.url))],
            Ledger::new(Some(0.0001)),
        );
        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();
        let results = futures::future::join_all((0..4).map(|_| client.chat(&msgs, &opts))).await;
        let ok_count = results.iter().filter(|r| r.is_ok()).count();
        let budget_err_count = results
            .iter()
            .filter(|r| matches!(r, Err(ProviderError::Budget { .. })))
            .count();
        assert_eq!(ok_count, 1);
        assert_eq!(budget_err_count, 3);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        assert_eq!(server.max_in_flight.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn uncapped_requests_run_concurrently() {
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let server = spawn_test_server(
            Duration::ZERO,
            Some(barrier),
            json!({
                "model": "m",
                "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            }),
        )
        .await;
        let client = Client::new(
            vec![("p".into(), priced_provider(&server.url))],
            Ledger::new(None),
        );
        let msgs = [Message::user("hi")];
        let opts = ChatOptions::default();
        let results = futures::future::join_all((0..2).map(|_| client.chat(&msgs, &opts))).await;
        assert!(results.iter().all(|r| r.is_ok()));
        assert_eq!(server.max_in_flight.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn capped_rejects_unpriced_provider_before_dispatch() {
        let server = spawn_test_server(
            Duration::ZERO,
            None,
            json!({
                "model": "m",
                "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }]
            }),
        )
        .await;
        let mut p = priced_provider(&server.url);
        p.price_in_per_mtok = None;
        p.price_out_per_mtok = None;
        p.request_usage_cost = false;
        let client = Client::new(vec![("custom".into(), p)], Ledger::new(Some(0.50)));
        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::UnpricedBudget { ref provider, .. } if provider == "custom"
        ));
        assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn capped_rejects_missing_usage_cost_in_response() {
        let server = spawn_test_server(
            Duration::ZERO,
            None,
            json!({
                "model": "m",
                "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
            }),
        )
        .await;
        let mut p = priced_provider(&server.url);
        p.price_in_per_mtok = None;
        p.price_out_per_mtok = None;
        p.request_usage_cost = true;
        let client = Client::new(vec![("custom".into(), p)], Ledger::new(Some(0.50)));
        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ProviderError::UnpricedBudget { ref provider, .. } if provider == "custom"
        ));
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }
}
