//! Mercury: a fast, cheap code-generation worker for AI agents.
//!
//! Agents (Claude Code, Codex, Cursor, scripts) call `mercury` from a shell or
//! over MCP to delegate mechanical work: edits, infills, boilerplate and bulk
//! fan-out. Diffusion LLMs generate whole spans in parallel, which makes them
//! much faster per call than autoregressive models for this kind of work; any
//! OpenAI-compatible endpoint can serve as a fallback.

use std::fmt;

pub mod batch;
pub mod bench;
pub mod cache;
pub mod chat;
pub mod config;
pub mod conversations;
pub mod init_wizard;
pub mod keys;
pub mod logs;
pub mod mcp;
pub mod mcp_setup;
pub mod ops;
pub mod provider;
pub mod tasks;
#[cfg(test)]
pub(crate) mod test_support;
pub mod undo;
pub mod watch;

/// Typed error for CLI and input usage mistakes (malformed flags, invalid
/// batch JSONL, empty prompts/instructions). `main()` downcasts this to emit
/// a usage error and exit with code 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageError(pub String);

impl UsageError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

/// Typed error for missing provider credentials / readiness failures.
/// Surfaced as `error_code: "provider_not_configured"` in CLI `--json` and MCP
/// `structuredContent` while keeping exit code 1 for non-MCP CLI commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderNotConfiguredError(pub String);

impl ProviderNotConfiguredError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for ProviderNotConfiguredError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProviderNotConfiguredError {}

/// Machine-readable error metadata surfaced across CLI `--json`, `FileReport`,
/// `batch` JSONL, MCP `structuredContent`, and JSONL request logs.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ErrorInfo {
    pub error_code: String,
    pub retryable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

/// Canonical error message emitted when generation output is cut off at `max_tokens`.
pub const OUTPUT_TRUNCATED_MSG: &str = "model output was cut off (finish_reason=length)";

impl ErrorInfo {
    pub fn new(error_code: impl Into<String>, retryable: bool) -> Self {
        Self {
            error_code: error_code.into(),
            retryable,
            retry_after_ms: None,
            http_status: None,
            provider: None,
        }
    }

    pub fn usage() -> Self {
        Self::new("usage_error", false)
    }
    pub fn io() -> Self {
        Self::new("io_error", false)
    }
    pub fn cancelled() -> Self {
        Self::new("cancelled", false)
    }
    pub fn output_truncated() -> Self {
        Self::new("output_truncated", false)
    }
    pub fn provider_not_configured() -> Self {
        Self::new("provider_not_configured", false)
    }

    pub fn from_provider(err: &provider::ProviderError) -> Self {
        use provider::{ConnectKind, ProviderError};
        match err {
            ProviderError::Connect { provider, kind, .. } => {
                let (code, retryable) = match kind {
                    ConnectKind::Timeout => ("timeout", true),
                    ConnectKind::Dns => ("dns_error", true),
                    ConnectKind::Tls => ("tls_error", false),
                    ConnectKind::Refused => ("connection_refused", true),
                    ConnectKind::Other => ("connection_error", true),
                };
                Self {
                    provider: Some(provider.clone()),
                    ..Self::new(code, retryable)
                }
            }
            ProviderError::Http {
                provider,
                status,
                retry_after_ms,
                ..
            } => {
                let (code, retryable) = match *status {
                    401 | 403 => ("auth_failed", false),
                    402 => ("payment_required", false),
                    404 => ("not_found", false),
                    408 => ("timeout", true),
                    429 => ("rate_limited", true),
                    500..=599 => ("server_error", true),
                    400..=499 => ("invalid_request", false),
                    _ => ("http_error", false),
                };
                Self {
                    error_code: code.into(),
                    retryable,
                    retry_after_ms: *retry_after_ms,
                    http_status: Some(*status),
                    provider: Some(provider.clone()),
                }
            }
            ProviderError::Malformed { provider, .. } => Self {
                provider: Some(provider.clone()),
                ..Self::new("malformed_response", false)
            },
            ProviderError::Budget { .. } => Self::new("budget_exceeded", false),
            ProviderError::UnpricedBudget { provider } => Self {
                provider: Some(provider.clone()),
                ..Self::new("budget_unpriced", false)
            },
            ProviderError::Cancelled { .. } => Self::cancelled(),
            ProviderError::AllFailed { attempts } => {
                let infos: Vec<Self> = attempts
                    .iter()
                    .map(|(_, e)| Self::from_provider(e))
                    .collect();
                Self::aggregate(&infos)
            }
        }
    }

    /// Aggregate multiple probe or attempt failures into a single top-level
    /// `ErrorInfo`, preferring retryable failures and prioritizing by
    /// `error_code_priority`. Returns `provider_not_configured` when empty.
    pub fn aggregate(infos: &[Self]) -> Self {
        if infos.is_empty() {
            return Self::new("provider_not_configured", false);
        }
        let any_retryable = infos.iter().any(|i| i.retryable);
        let retry_after_ms = infos
            .iter()
            .filter(|i| !any_retryable || i.retryable)
            .filter_map(|i| i.retry_after_ms)
            .min();
        let chosen = infos
            .iter()
            .filter(|i| !any_retryable || i.retryable)
            .min_by_key(|i| error_code_priority(&i.error_code))
            .cloned()
            .unwrap_or_else(|| Self::new("internal_error", false));
        Self {
            retryable: any_retryable,
            retry_after_ms: retry_after_ms.or(chosen.retry_after_ms),
            ..chosen
        }
    }

    pub fn from_anyhow(err: &anyhow::Error) -> Self {
        if err.chain().any(|c| c.is::<UsageError>()) {
            return Self::usage();
        }
        if err.chain().any(|c| c.is::<ProviderNotConfiguredError>()) {
            return Self::provider_not_configured();
        }
        if err.chain().any(|c| {
            c.is::<tasks::TruncatedError>()
                || c.is::<tasks::TruncatedMessage>()
                || c.downcast_ref::<tasks::TaskError>()
                    .is_some_and(|t| t.truncated)
        }) {
            return Self::output_truncated();
        }
        if let Some(ue) = err
            .chain()
            .find_map(|c| c.downcast_ref::<undo::UndoError>())
        {
            return Self::new(ue.error_code(), false);
        }
        if let Some(pe) = err
            .chain()
            .find_map(|c| c.downcast_ref::<provider::ProviderError>())
        {
            return Self::from_provider(pe);
        }
        if err.chain().any(|c| c.is::<std::io::Error>()) {
            return Self::io();
        }
        Self::new("internal_error", false)
    }

    pub fn insert_into(&self, map: &mut serde_json::Map<String, serde_json::Value>) {
        if let Ok(serde_json::Value::Object(fields)) = serde_json::to_value(self) {
            map.extend(fields);
        }
    }

    pub fn to_error_envelope(&self, msg: &str) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert("ok".into(), serde_json::json!(false));
        map.insert("error".into(), serde_json::json!(msg));
        self.insert_into(&mut map);
        serde_json::Value::Object(map)
    }
}

fn error_code_priority(code: &str) -> u8 {
    match code {
        "rate_limited" => 0,
        "timeout" => 1,
        "server_error" => 2,
        "connection_refused" => 3,
        "dns_error" => 4,
        "connection_error" => 5,
        "budget_exceeded" => 6,
        "budget_unpriced" => 7,
        "auth_failed" => 8,
        "payment_required" => 9,
        "invalid_request" => 10,
        "not_found" => 11,
        "tls_error" => 12,
        "malformed_response" => 13,
        _ => 14,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{ConnectKind, ProviderError};

    #[test]
    fn task_errors_classify_truncation_and_keep_other_failures_internal() {
        let meta = tasks::Meta {
            provider: "stub".into(),
            model: "m".into(),
            diffusion: false,
            latency_ms: 1,
            tokens_per_sec: None,
            usage: Default::default(),
            fell_back_from: vec![],
            cached: false,
        };
        let cut = anyhow::Error::from(tasks::TaskError::truncated("cut off", meta.clone()));
        assert_eq!(ErrorInfo::from_anyhow(&cut).error_code, "output_truncated");
        let other = anyhow::Error::from(tasks::TaskError::new("empty fill", meta));
        assert_eq!(ErrorInfo::from_anyhow(&other).error_code, "internal_error");
    }

    fn http_err(provider: &str, status: u16, retry_after_ms: Option<u64>) -> ProviderError {
        ProviderError::Http {
            provider: provider.into(),
            status,
            body: "err".into(),
            base_url: "http://127.0.0.1:1/v1".into(),
            model: "m".into(),
            api_key_env: None,
            structured_output_rejection: false,
            retry_after_ms,
        }
    }

    #[test]
    fn error_info_classifies_provider_and_anyhow_errors() {
        let rate = ErrorInfo::from_provider(&http_err("zenmux", 429, Some(1000)));
        assert_eq!(rate.error_code, "rate_limited");
        assert!(rate.retryable);
        assert_eq!(rate.http_status, Some(429));
        assert_eq!(rate.retry_after_ms, Some(1000));
        assert_eq!(rate.provider.as_deref(), Some("zenmux"));

        let auth = ErrorInfo::from_provider(&http_err("zenmux", 401, None));
        assert_eq!(auth.error_code, "auth_failed");
        assert!(!auth.retryable);
        assert_eq!(auth.http_status, Some(401));
        assert_eq!(auth.retry_after_ms, None);

        let srv = ErrorInfo::from_provider(&http_err("local", 503, Some(2500)));
        assert_eq!(srv.error_code, "server_error");
        assert!(srv.retryable);
        assert_eq!(srv.retry_after_ms, Some(2500));

        let refused = ErrorInfo::from_provider(&ProviderError::Connect {
            provider: "local".into(),
            url: "http://127.0.0.1:1/v1".into(),
            model: "m".into(),
            api_key_env: None,
            kind: ConnectKind::Refused,
        });
        assert_eq!(refused.error_code, "connection_refused");
        assert!(refused.retryable);
        assert_eq!(refused.provider.as_deref(), Some("local"));

        let tls = ErrorInfo::from_provider(&ProviderError::Connect {
            provider: "zenmux".into(),
            url: "https://zenmux.ai/v1".into(),
            model: "m".into(),
            api_key_env: None,
            kind: ConnectKind::Tls,
        });
        assert_eq!(tls.error_code, "tls_error");
        assert!(!tls.retryable);

        let budget = ErrorInfo::from_provider(&ProviderError::Budget {
            spent: 1.0,
            limit: 0.5,
            estimated: None,
        });
        assert_eq!(budget.error_code, "budget_exceeded");
        assert!(!budget.retryable);

        let unpriced = ErrorInfo::from_provider(&ProviderError::UnpricedBudget {
            provider: "custom".into(),
        });
        assert_eq!(unpriced.error_code, "budget_unpriced");
        assert!(!unpriced.retryable);
        assert_eq!(unpriced.provider.as_deref(), Some("custom"));

        let empty_all = ErrorInfo::from_provider(&ProviderError::AllFailed { attempts: vec![] });
        assert_eq!(empty_all.error_code, "provider_not_configured");
        assert!(!empty_all.retryable);

        let mixed_all = ErrorInfo::from_provider(&ProviderError::AllFailed {
            attempts: vec![
                ("p1".into(), http_err("p1", 401, None)),
                ("p2".into(), http_err("p2", 429, Some(3000))),
                ("p3".into(), http_err("p3", 503, Some(1000))),
            ],
        });
        assert_eq!(mixed_all.error_code, "rate_limited");
        assert!(mixed_all.retryable);
        assert_eq!(mixed_all.retry_after_ms, Some(1000));
        assert_eq!(mixed_all.provider.as_deref(), Some("p2"));

        let usage = ErrorInfo::from_anyhow(&anyhow::Error::new(UsageError::new("bad flag")));
        assert_eq!(usage.error_code, "usage_error");
        assert!(!usage.retryable);

        let trunc = ErrorInfo::from_anyhow(&anyhow::Error::new(tasks::TruncatedError));
        assert_eq!(trunc.error_code, "output_truncated");
        assert!(!trunc.retryable);

        let io = ErrorInfo::from_anyhow(&anyhow::Error::new(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "missing",
        )));
        assert_eq!(io.error_code, "io_error");
        assert!(!io.retryable);

        let wrapped_provider =
            anyhow::Error::new(http_err("local", 429, Some(500))).context("outer context");
        let wrapped = ErrorInfo::from_anyhow(&wrapped_provider);
        assert_eq!(wrapped.error_code, "rate_limited");
        assert_eq!(wrapped.retry_after_ms, Some(500));

        let cancelled = ErrorInfo::from_provider(&ProviderError::Cancelled { signal: 143 });
        assert_eq!(cancelled, ErrorInfo::cancelled());
        assert_eq!(
            ErrorInfo::from_anyhow(&anyhow::Error::new(ProviderError::Cancelled {
                signal: 130
            })),
            ErrorInfo::cancelled()
        );

        let fallback = ErrorInfo::from_anyhow(&anyhow::anyhow!("unexpected boom"));
        assert_eq!(fallback.error_code, "internal_error");
        assert!(!fallback.retryable);
        let env = fallback.to_error_envelope("unexpected boom");
        assert_eq!(env["ok"], false);
        assert_eq!(env["error"], "unexpected boom");
        assert_eq!(env["error_code"], "internal_error");
        assert_eq!(env["retryable"], false);
        assert!(env.get("retry_after_ms").is_none());
        assert!(env.get("http_status").is_none());
        assert!(env.get("provider").is_none());
    }

    #[test]
    fn error_info_classifies_undo_safety_refusals_and_output_truncated_helper() {
        let trunc = ErrorInfo::output_truncated();
        assert_eq!(trunc.error_code, "output_truncated");
        assert!(!trunc.retryable);
        assert_eq!(trunc.retry_after_ms, None);
        assert_eq!(trunc.http_status, None);
        assert_eq!(trunc.provider, None);

        let no_snap = ErrorInfo::from_anyhow(&anyhow::Error::new(undo::UndoError::NoSnapshot {
            workspace: "/tmp/ws".into(),
        }));
        assert_eq!(no_snap.error_code, "no_undo_snapshot");
        assert!(!no_snap.retryable);

        let drift = ErrorInfo::from_anyhow(
            &anyhow::Error::new(undo::UndoError::Drift {
                count: 1,
                details: "a.rs (modified)".into(),
            })
            .context("undo failed"),
        );
        assert_eq!(drift.error_code, "undo_drift");
        assert!(!drift.retryable);

        let dirty = ErrorInfo::from_anyhow(&anyhow::Error::new(undo::UndoError::DirtyGit {
            count: 2,
            details: "a.rs\n  b.rs".into(),
        }));
        assert_eq!(dirty.error_code, "dirty_git");
        assert!(!dirty.retryable);
    }

    #[test]
    fn error_info_aggregate_handles_empty_single_mixed_and_non_retryable() {
        // Empty slice -> provider_not_configured, non-retryable.
        let empty = ErrorInfo::aggregate(&[]);
        assert_eq!(empty.error_code, "provider_not_configured");
        assert!(!empty.retryable);
        assert_eq!(empty.http_status, None);
        assert_eq!(empty.retry_after_ms, None);
        assert_eq!(empty.provider, None);

        // Single failure preserves all fields.
        let auth = ErrorInfo::from_provider(&http_err("local", 401, None));
        assert_eq!(ErrorInfo::aggregate(std::slice::from_ref(&auth)), auth);

        // Mixed non-retryable and retryable prefers retryable and picks minimum retry_after_ms.
        let srv_500 = ErrorInfo::from_provider(&http_err("p_srv", 500, Some(5000)));
        let rate_429 = ErrorInfo::from_provider(&http_err("p_rate", 429, Some(8000)));
        let mixed = ErrorInfo::aggregate(&[auth.clone(), srv_500.clone(), rate_429]);
        assert_eq!(mixed.error_code, "rate_limited");
        assert!(mixed.retryable);
        assert_eq!(mixed.http_status, Some(429));
        assert_eq!(mixed.retry_after_ms, Some(5000));
        assert_eq!(mixed.provider.as_deref(), Some("p_rate"));

        // Non-retryable only prioritizes by error_code_priority (auth_failed < not_found < malformed_response).
        let not_found = ErrorInfo::from_provider(&http_err("p_nf", 404, None));
        let malformed = ErrorInfo::from_provider(&ProviderError::Malformed {
            provider: "p_bad".into(),
            base_url: "http://127.0.0.1:1/v1".into(),
            detail: "bad json".into(),
        });
        let non_retryable = ErrorInfo::aggregate(&[malformed, not_found, auth]);
        assert_eq!(non_retryable.error_code, "auth_failed");
        assert!(!non_retryable.retryable);
        assert_eq!(non_retryable.http_status, Some(401));
        assert_eq!(non_retryable.retry_after_ms, None);
        assert_eq!(non_retryable.provider.as_deref(), Some("local"));
    }

    #[test]
    fn error_info_classifies_provider_not_configured_error() {
        let direct = ErrorInfo::from_anyhow(&anyhow::Error::new(ProviderNotConfiguredError::new(
            "no provider is ready",
        )));
        assert_eq!(direct.error_code, "provider_not_configured");
        assert!(!direct.retryable);

        let wrapped = ErrorInfo::from_anyhow(
            &anyhow::Error::new(ProviderNotConfiguredError::new(
                "provider `zenmux` needs key",
            ))
            .context("resolving MCP client"),
        );
        assert_eq!(wrapped.error_code, "provider_not_configured");
        assert!(!wrapped.retryable);
    }
}
