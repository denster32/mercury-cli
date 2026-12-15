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

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("could not reach {provider} at {url}: {source}")]
    Connect {
        provider: String,
        url: String,
        model: String,
        api_key_env: Option<String>,
        #[source]
        source: reqwest::Error,
    },
    #[error("{provider} returned HTTP {status}: {body}")]
    Http {
        provider: String,
        model: String,
        api_key_env: Option<String>,
        status: u16,
        body: String,
    },
    #[error("{provider} returned an unreadable response: {detail}")]
    Malformed { provider: String, detail: String },
    #[error("spend limit reached: ${spent:.4} of ${limit:.4} used")]
    Budget { spent: f64, limit: f64 },
    #[error("all providers failed: {}", format_attempts_inline(attempts))]
    AllFailed {
        attempts: Vec<(String, ProviderError)>,
    },
}

fn format_attempts_inline(attempts: &[(String, ProviderError)]) -> String {
    attempts
        .iter()
        .map(|(name, err)| format!("{name} ({err})"))
        .collect::<Vec<_>>()
        .join("; ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    Auth,
    Billing,
    NotFound,
    RateLimit,
    Upstream,
    BadRequest,
    Connect,
    Timeout,
    Malformed,
    Budget,
    AllFailed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptDiagnostic {
    pub provider: String,
    pub error_code: ErrorKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    pub cause: String,
    pub hint: String,
    pub retryable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorDiagnostic {
    pub error_code: ErrorKind,
    pub summary: String,
    pub hint: String,
    pub retryable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<AttemptDiagnostic>,
}

fn normalize_single_line(s: &str, max: usize) -> Option<String> {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(truncate(&collapsed, max))
    }
}

fn extract_upstream_message(body: &str) -> Option<String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        let extracted = v
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .or_else(|| v.get("error").and_then(Value::as_str))
            .or_else(|| v.get("message").and_then(Value::as_str))
            .or_else(|| v.get("detail").and_then(Value::as_str));
        if let Some(msg) = extracted {
            if let Some(clean) = normalize_single_line(msg, 200) {
                return Some(clean);
            }
        }
    }
    normalize_single_line(trimmed, 200)
}

impl ErrorDiagnostic {
    pub fn from_anyhow(err: &anyhow::Error) -> Option<Self> {
        err.downcast_ref::<ProviderError>()
            .map(ProviderError::diagnostic)
    }

    /// Human-readable multi-line rendering for terminal output and MCP text content.
    pub fn format_terminal(&self) -> String {
        let mut out = self.summary.clone();
        for attempt in &self.attempts {
            out.push_str(&format!("\n  - {}: {}", attempt.provider, attempt.cause));
            if !attempt.hint.is_empty() {
                out.push_str(&format!("\n    hint: {}", attempt.hint));
            }
        }
        if !self.hint.is_empty() {
            out.push_str(&format!("\n  hint: {}", self.hint));
        }
        out
    }
}

impl From<&ProviderError> for ErrorDiagnostic {
    fn from(err: &ProviderError) -> Self {
        err.diagnostic()
    }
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

    pub fn diagnostic(&self) -> ErrorDiagnostic {
        match self {
            ProviderError::Connect {
                provider,
                url,
                source,
                ..
            } => {
                if source.is_timeout() {
                    ErrorDiagnostic {
                        error_code: ErrorKind::Timeout,
                        summary: format!("timed out connecting to {provider} at {url}"),
                        hint: format!(
                            "`{provider}` did not respond in time. Check network connectivity or increase `timeout_secs` for `{provider}`."
                        ),
                        retryable: true,
                        http_status: None,
                        attempts: Vec::new(),
                    }
                } else {
                    let is_local = provider == "local"
                        || url.contains("127.0.0.1")
                        || url.contains("localhost");
                    let hint = if is_local {
                        format!(
                            "Start the local server at {url}, or set a hosted provider key (e.g. ZENMUX_API_KEY or OPENROUTER_API_KEY)."
                        )
                    } else {
                        format!(
                            "Check your network connection and `base_url` ({url}) for `{provider}`."
                        )
                    };
                    ErrorDiagnostic {
                        error_code: ErrorKind::Connect,
                        summary: format!("could not reach {provider} at {url}"),
                        hint,
                        retryable: true,
                        http_status: None,
                        attempts: Vec::new(),
                    }
                }
            }
            ProviderError::Http {
                provider,
                model,
                api_key_env,
                status,
                body,
            } => {
                let detail = extract_upstream_message(body);
                let summary = match detail {
                    Some(msg) => format!("{provider} returned HTTP {status}: {msg}"),
                    None => format!("{provider} returned HTTP {status}"),
                };
                let (error_code, retryable, hint) = match *status {
                    401 | 403 => {
                        let hint = match api_key_env.as_deref() {
                            Some(env) => {
                                format!("Check that ${env} is set and valid for `{provider}`.")
                            }
                            None => format!(
                                "Check authentication credentials configured for `{provider}`."
                            ),
                        };
                        (ErrorKind::Auth, false, hint)
                    }
                    402 => (
                        ErrorKind::Billing,
                        false,
                        format!(
                            "Add credits or check billing on your `{provider}` account, or switch providers with `--provider`."
                        ),
                    ),
                    404 => (
                        ErrorKind::NotFound,
                        false,
                        format!(
                            "Model `{model}` or endpoint was not found on `{provider}`. Check `model` and `base_url` in your config or pass `--model`."
                        ),
                    ),
                    408 => (
                        ErrorKind::Timeout,
                        true,
                        format!(
                            "`{provider}` timed out. Retry the request or increase `timeout_secs` for `{provider}` in your config."
                        ),
                    ),
                    429 => (
                        ErrorKind::RateLimit,
                        true,
                        format!(
                            "Rate limited by `{provider}`. Wait briefly and retry, lower `--concurrency`, or try another provider."
                        ),
                    ),
                    500..=599 => (
                        ErrorKind::Upstream,
                        true,
                        format!(
                            "`{provider}` had a server error (HTTP {status}). Retry shortly or switch providers with `--provider`."
                        ),
                    ),
                    400..=499 => (
                        ErrorKind::BadRequest,
                        false,
                        format!(
                            "`{provider}` rejected the request (model `{model}`). Check the prompt size, `--extra` parameters, or model compatibility."
                        ),
                    ),
                    _ => (
                        ErrorKind::Upstream,
                        false,
                        format!("Check `{provider}` status and configuration, or run `mercury doctor`."),
                    ),
                };
                ErrorDiagnostic {
                    error_code,
                    summary,
                    hint,
                    retryable,
                    http_status: Some(*status),
                    attempts: Vec::new(),
                }
            }
            ProviderError::Malformed { provider, detail } => {
                let clean = normalize_single_line(detail, 200).unwrap_or_default();
                let summary = if clean.is_empty() {
                    format!("{provider} returned an unreadable response")
                } else {
                    format!("{provider} returned an unreadable response: {clean}")
                };
                ErrorDiagnostic {
                    error_code: ErrorKind::Malformed,
                    summary,
                    hint: format!(
                        "Verify `{provider}` serves an OpenAI-compatible `/chat/completions` endpoint and retry."
                    ),
                    retryable: true,
                    http_status: None,
                    attempts: Vec::new(),
                }
            }
            ProviderError::Budget { spent, limit } => ErrorDiagnostic {
                error_code: ErrorKind::Budget,
                summary: format!("spend limit reached: ${spent:.4} of ${limit:.4} used"),
                hint: "Raise or remove `--max-cost` (or `max_cost_usd` in config) to continue."
                    .into(),
                retryable: false,
                http_status: None,
                attempts: Vec::new(),
            },
            ProviderError::AllFailed { attempts } => {
                let attempt_diags: Vec<AttemptDiagnostic> = attempts
                    .iter()
                    .map(|(name, err)| {
                        let d = err.diagnostic();
                        AttemptDiagnostic {
                            provider: name.clone(),
                            error_code: d.error_code,
                            http_status: d.http_status,
                            cause: d.summary,
                            hint: d.hint,
                            retryable: d.retryable,
                        }
                    })
                    .collect();
                let names: Vec<&str> = attempt_diags.iter().map(|a| a.provider.as_str()).collect();
                let retryable = attempt_diags.iter().any(|a| a.retryable);
                ErrorDiagnostic {
                    error_code: ErrorKind::AllFailed,
                    summary: format!(
                        "all {} providers failed ({})",
                        attempt_diags.len(),
                        names.join(", ")
                    ),
                    hint: "Run `mercury doctor` to inspect provider health and fix the failed provider configurations above."
                        .into(),
                    retryable,
                    http_status: None,
                    attempts: attempt_diags,
                }
            }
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
        if failed.len() == 1 {
            Err(failed.pop().expect("one failed provider").1)
        } else {
            Err(ProviderError::AllFailed { attempts: failed })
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
            if let Some(key) = provider.api_key() {
                req = req.bearer_auth(key);
            }
            let result = req.send().await;
            let (err, wait) = match result {
                Err(e) => {
                    let err = ProviderError::Connect {
                        provider: name.into(),
                        url: url.clone(),
                        model: provider.model.clone(),
                        api_key_env: provider.api_key_env.clone(),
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
                        model: provider.model.clone(),
                        api_key_env: provider.api_key_env.clone(),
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
            model: "m".into(),
            api_key_env: None,
            status: 400,
            body: String::new(),
        };
        assert!(!e.is_transport());
        let e = ProviderError::Http {
            provider: "p".into(),
            model: "m".into(),
            api_key_env: None,
            status: 503,
            body: String::new(),
        };
        assert!(e.is_transport());
        let all = ProviderError::AllFailed { attempts: vec![] };
        assert!(!all.is_transport());
    }

    #[test]
    fn truncate_respects_char_boundaries() {
        assert_eq!(truncate("héllo", 2), "h…");
    }

    #[test]
    fn http_diagnostics_classify_status_and_extract_json_message() {
        let auth = ProviderError::Http {
            provider: "zenmux".into(),
            model: "inclusionai/llada2.1-flash".into(),
            api_key_env: Some("ZENMUX_API_KEY".into()),
            status: 401,
            body: r#"{"error":{"message":"Invalid API key provided"}}"#.into(),
        }
        .diagnostic();
        assert_eq!(auth.error_code, ErrorKind::Auth);
        assert_eq!(auth.http_status, Some(401));
        assert!(!auth.retryable);
        assert!(auth.summary.contains("HTTP 401"));
        assert!(auth.summary.contains("Invalid API key provided"));
        assert!(auth.hint.contains("$ZENMUX_API_KEY"));

        let billing = ProviderError::Http {
            provider: "openrouter".into(),
            model: "deepseek/deepseek-v4-flash".into(),
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            status: 402,
            body: r#"{"error":{"message":"Insufficient credits"}}"#.into(),
        }
        .diagnostic();
        assert_eq!(billing.error_code, ErrorKind::Billing);
        assert!(!billing.retryable);
        assert!(billing.hint.contains("credits"));

        let not_found = ProviderError::Http {
            provider: "openrouter".into(),
            model: "bad/model".into(),
            api_key_env: Some("OPENROUTER_API_KEY".into()),
            status: 404,
            body: r#"{"detail":"Model not found"}"#.into(),
        }
        .diagnostic();
        assert_eq!(not_found.error_code, ErrorKind::NotFound);
        assert!(not_found.hint.contains("bad/model"));

        let rate_limit = ProviderError::Http {
            provider: "openrouter".into(),
            model: "m".into(),
            api_key_env: None,
            status: 429,
            body: r#"{"message":"Too many requests"}"#.into(),
        }
        .diagnostic();
        assert_eq!(rate_limit.error_code, ErrorKind::RateLimit);
        assert!(rate_limit.retryable);

        let upstream = ProviderError::Http {
            provider: "openrouter".into(),
            model: "m".into(),
            api_key_env: None,
            status: 503,
            body: "service\n  unavailable".into(),
        }
        .diagnostic();
        assert_eq!(upstream.error_code, ErrorKind::Upstream);
        assert!(upstream.retryable);
        assert!(!upstream.summary.contains('\n'));

        let bad_req = ProviderError::Http {
            provider: "stub".into(),
            model: "m".into(),
            api_key_env: None,
            status: 400,
            body: r#"{"error":"bad"}"#.into(),
        }
        .diagnostic();
        assert_eq!(bad_req.error_code, ErrorKind::BadRequest);
        assert!(!bad_req.retryable);
        assert!(bad_req.summary.contains("HTTP 400"));
    }

    #[test]
    fn budget_and_malformed_diagnostics() {
        let budget = ProviderError::Budget {
            spent: 0.1234,
            limit: 0.1,
        }
        .diagnostic();
        assert_eq!(budget.error_code, ErrorKind::Budget);
        assert!(!budget.retryable);
        assert!(budget.summary.contains("spend limit"));
        assert!(budget.hint.contains("--max-cost"));

        let malformed = ProviderError::Malformed {
            provider: "local".into(),
            detail: "no choices in response".into(),
        }
        .diagnostic();
        assert_eq!(malformed.error_code, ErrorKind::Malformed);
        assert!(malformed.retryable);
    }

    #[test]
    fn all_failed_preserves_order_and_anyhow_downcast() {
        let err = ProviderError::AllFailed {
            attempts: vec![
                (
                    "zenmux".into(),
                    ProviderError::Http {
                        provider: "zenmux".into(),
                        model: "llada".into(),
                        api_key_env: Some("ZENMUX_API_KEY".into()),
                        status: 401,
                        body: r#"{"error":{"message":"bad key"}}"#.into(),
                    },
                ),
                (
                    "openrouter".into(),
                    ProviderError::Http {
                        provider: "openrouter".into(),
                        model: "deepseek".into(),
                        api_key_env: Some("OPENROUTER_API_KEY".into()),
                        status: 429,
                        body: r#"{"error":"rate limit"}"#.into(),
                    },
                ),
            ],
        };
        let anyhow_err: anyhow::Error = err.into();
        let diag = ErrorDiagnostic::from_anyhow(&anyhow_err).expect("downcast succeeds");
        assert_eq!(diag.error_code, ErrorKind::AllFailed);
        assert!(diag.retryable);
        assert_eq!(diag.attempts.len(), 2);
        assert_eq!(diag.attempts[0].provider, "zenmux");
        assert_eq!(diag.attempts[0].error_code, ErrorKind::Auth);
        assert_eq!(diag.attempts[1].provider, "openrouter");
        assert_eq!(diag.attempts[1].error_code, ErrorKind::RateLimit);

        let rendered = diag.format_terminal();
        assert!(rendered.contains("all 2 providers failed (zenmux, openrouter)"));
        assert!(rendered.contains("- zenmux:"));
        assert!(rendered.contains("$ZENMUX_API_KEY"));
        assert!(rendered.contains("- openrouter:"));
    }

    #[tokio::test]
    async fn chat_fallback_exhaustion_returns_all_failed_with_connect_hint() {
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

        let mut client = Client::new(
            vec![("local".into(), p1), ("backup".into(), p2)],
            Ledger::new(None),
        );
        client.max_retries = 0;

        let err = client
            .chat(&[Message::user("hi")], &ChatOptions::default())
            .await
            .unwrap_err();
        let diag = err.diagnostic();
        assert_eq!(diag.error_code, ErrorKind::AllFailed);
        assert_eq!(diag.attempts.len(), 2);
        assert_eq!(diag.attempts[0].provider, "local");
        assert_eq!(diag.attempts[0].error_code, ErrorKind::Connect);
        assert!(diag.attempts[0].hint.contains("local server"));
        assert_eq!(diag.attempts[1].provider, "backup");
        assert_eq!(diag.attempts[1].error_code, ErrorKind::Connect);
    }
}
