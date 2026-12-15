//! OpenAI-compatible chat client with timeouts, jittered retries, `Retry-After`
//! support, provider fallback and a shared spend ledger.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rand::Rng;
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
            ProviderError::Budget { .. } | ProviderError::AllFailed { .. } => false,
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
            ProviderError::Budget { .. } | ProviderError::AllFailed { .. } => self.to_string(),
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
        let mut failed: Vec<(String, ProviderError)> = Vec::new();
        for (name, provider) in &self.candidates {
            self.ledger.check()?;
            match self.chat_one(name, provider, messages, opts).await {
                Ok(mut c) => {
                    c.fell_back_from = failed.into_iter().map(|(n, _)| n).collect();
                    return Ok(c);
                }
                Err(e) if e.is_transport() => {
                    failed.push((name.clone(), e));
                }
                Err(e) => return Err(e),
            }
        }
        match failed.len() {
            0 => unreachable!("at least one candidate provider"),
            1 => Err(failed.pop().unwrap().1),
            _ => Err(ProviderError::AllFailed { attempts: failed }),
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
                        return Err(err);
                    }
                    (err, None)
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if resp.status().is_success() {
                        let bytes = resp.bytes().await.map_err(|e| ProviderError::Malformed {
                            provider: name.into(),
                            base_url: provider.base_url.clone(),
                            detail: collapse_whitespace(&e.to_string()),
                        })?;
                        let latency_ms = started.elapsed().as_millis() as u64;
                        return self.parse(name, provider, &bytes, latency_ms);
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
        let e = ProviderError::AllFailed { attempts: vec![] };
        assert!(!e.is_transport());
    }

    #[test]
    fn truncate_respects_char_boundaries() {
        assert_eq!(truncate("héllo", 2), "h…");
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
