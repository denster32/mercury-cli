//! Structured JSON output envelope and stdout/stderr writers for `--json` mode.

use std::io::Write;
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::api::ApiError;
use crate::db::DbError;
use crate::engine::EngineError;
use crate::repo::RepoError;
use crate::swarm::SwarmError;

/// Current schema version for machine-readable `--json` CLI envelopes.
pub const JSON_SCHEMA_VERSION: &str = "1.0";

/// Structured error payload embedded in [`JsonEnvelope`] when `ok == false`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JsonError {
    /// Machine-readable error category code.
    pub code: String,
    /// Human-readable error message.
    pub message: String,
    /// Whether retrying the command may succeed without manual changes.
    pub retryable: bool,
}

impl JsonError {
    /// Construct a new structured error payload.
    pub fn new(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }
}

/// Optional execution metadata attached to [`JsonEnvelope`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct JsonMeta {
    /// Prompt / input tokens consumed, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_in: Option<i64>,
    /// Completion / output tokens consumed, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_out: Option<i64>,
    /// Estimated total API cost in USD, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    /// End-to-end command duration in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Run identifier (e.g. artifact bundle directory name), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
}

impl JsonMeta {
    /// Create metadata populated with elapsed duration since `started`.
    pub fn with_duration(started: Instant) -> Self {
        Self {
            duration_ms: Some(started.elapsed().as_millis() as u64),
            ..Self::default()
        }
    }

    /// Returns true if no metadata fields are populated.
    pub fn is_empty(&self) -> bool {
        self.tokens_in.is_none()
            && self.tokens_out.is_none()
            && self.cost_usd.is_none()
            && self.duration_ms.is_none()
            && self.run_id.is_none()
    }
}

/// Versioned top-level JSON envelope emitted on stdout when `--json` is set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JsonEnvelope<T> {
    /// Schema version string (currently `"1.0"`).
    pub schema_version: String,
    /// `true` on success, `false` on failure.
    pub ok: bool,
    /// Canonical subcommand identifier (e.g. `"fix"` or `"edit.apply"`).
    pub command: String,
    /// Command-specific typed payload on success.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<T>,
    /// Structured error payload on failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonError>,
    /// Optional execution metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub meta: Option<JsonMeta>,
}

impl<T: Serialize> JsonEnvelope<T> {
    /// Build a success envelope for `command` with typed `data` and optional `meta`.
    pub fn success(command: impl Into<String>, data: T, meta: Option<JsonMeta>) -> Self {
        let meta = meta.filter(|m| !m.is_empty());
        Self {
            schema_version: JSON_SCHEMA_VERSION.to_string(),
            ok: true,
            command: command.into(),
            data: Some(data),
            error: None,
            meta,
        }
    }
}

impl JsonEnvelope<serde_json::Value> {
    /// Build an error envelope for `command` with structured `error` and optional `meta`.
    pub fn error(command: impl Into<String>, error: JsonError, meta: Option<JsonMeta>) -> Self {
        let meta = meta.filter(|m| !m.is_empty());
        Self {
            schema_version: JSON_SCHEMA_VERSION.to_string(),
            ok: false,
            command: command.into(),
            data: None,
            error: Some(error),
            meta,
        }
    }
}

/// Write a [`JsonEnvelope`] as a single compact JSON line to `writer`.
pub fn write_json_to_writer<W: Write, T: Serialize>(
    mut writer: W,
    envelope: &JsonEnvelope<T>,
) -> Result<()> {
    serde_json::to_writer(&mut writer, envelope)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

/// Write a [`JsonEnvelope`] to stdout.
pub fn write_json_stdout<T: Serialize>(envelope: &JsonEnvelope<T>) -> Result<()> {
    let stdout = std::io::stdout();
    let lock = stdout.lock();
    write_json_to_writer(lock, envelope)
}

/// Write a single diagnostic or progress line to stderr.
pub fn write_stderr_line(line: &str) {
    let stderr = std::io::stderr();
    let mut lock = stderr.lock();
    let _ = writeln!(lock, "{line}");
}

/// Write a serialized JSONL progress/runtime event to stderr.
pub fn write_stderr_json_event(event: &str, payload: &serde_json::Value) {
    match serde_json::to_string(payload) {
        Ok(line) => write_stderr_line(&line),
        Err(err) => write_stderr_line(&format!("failed to serialize runtime event {event}: {err}")),
    }
}

/// Classify an [`anyhow::Error`] into a structured [`JsonError`].
///
/// The caller may provide a `redact` function to scrub secrets from the error message.
pub fn classify_anyhow_error<F>(err: &anyhow::Error, redact: F) -> JsonError
where
    F: Fn(&str) -> String,
{
    let message = redact(&format!("{err:#}"));

    if let Some(api_err) = err.downcast_ref::<ApiError>() {
        return match api_err {
            ApiError::Http(_) => JsonError::new("api_http_error", message, true),
            ApiError::ApiStatus { status, .. } => {
                let retryable = *status == 429 || *status >= 500;
                JsonError::new("api_status_error", message, retryable)
            }
            ApiError::JsonParse(_) => JsonError::new("api_json_parse_error", message, false),
            ApiError::SchemaViolation(_) => JsonError::new("api_schema_violation", message, false),
            ApiError::BudgetExceeded { .. } => JsonError::new("budget_exceeded", message, false),
            ApiError::MaxRetries(_) => JsonError::new("api_max_retries", message, true),
            ApiError::MissingApiKey(_) => JsonError::new("missing_api_key", message, false),
        };
    }

    if let Some(db_err) = err.downcast_ref::<DbError>() {
        return match db_err {
            DbError::LockConflict { .. } => JsonError::new("lock_conflict", message, true),
            DbError::ScoreOutOfRange { .. } => JsonError::new("invalid_score", message, false),
            DbError::Sqlite(_) => JsonError::new("database_error", message, false),
        };
    }

    if let Some(repo_err) = err.downcast_ref::<RepoError>() {
        return match repo_err {
            RepoError::Io(_) => JsonError::new("io_error", message, false),
            _ => JsonError::new("repo_error", message, false),
        };
    }

    if let Some(engine_err) = err.downcast_ref::<EngineError>() {
        return match engine_err {
            EngineError::Api(api_err) => {
                let retryable = matches!(
                    api_err,
                    ApiError::Http(_)
                        | ApiError::MaxRetries(_)
                        | ApiError::ApiStatus { status: 429, .. }
                        | ApiError::ApiStatus {
                            status: 500..=599,
                            ..
                        }
                );
                let code = match api_err {
                    ApiError::MissingApiKey(_) => "missing_api_key",
                    ApiError::BudgetExceeded { .. } => "budget_exceeded",
                    _ => "engine_api_error",
                };
                JsonError::new(code, message, retryable)
            }
            EngineError::BudgetExceeded { .. } => JsonError::new("budget_exceeded", message, false),
            _ => JsonError::new("engine_error", message, false),
        };
    }

    if err.downcast_ref::<SwarmError>().is_some() {
        return JsonError::new("swarm_error", message, false);
    }

    if let Some(io_err) = err.downcast_ref::<std::io::Error>() {
        let retryable = matches!(
            io_err.kind(),
            std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::Interrupted
                | std::io::ErrorKind::WouldBlock
        );
        return JsonError::new("io_error", message, retryable);
    }

    let lower = message.to_ascii_lowercase();
    if lower.contains("not initialized") || lower.contains("mercury init") {
        return JsonError::new("not_initialized", message, false);
    }
    if lower.contains("key not found") {
        return JsonError::new("config_key_not_found", message, false);
    }
    if lower.contains("config") {
        return JsonError::new("config_error", message, false);
    }
    if lower.contains("watch command rejected") || lower.contains("allowlist") {
        return JsonError::new("verifier_rejected", message, false);
    }
    if lower.contains("watch cycle failed") {
        return JsonError::new("watch_cycle_failed", message, false);
    }
    if lower.contains("invalid") || lower.contains("unsupported") {
        return JsonError::new("invalid_argument", message, false);
    }

    JsonError::new("command_failed", message, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn success_envelope_serializes_with_schema_version_and_no_error() {
        let meta = JsonMeta {
            tokens_in: Some(120),
            tokens_out: Some(45),
            cost_usd: Some(0.0012),
            duration_ms: Some(250),
            run_id: Some("run-123".to_string()),
        };
        let env =
            JsonEnvelope::success("config.get", json!({ "key": "a", "value": 1 }), Some(meta));
        let mut buf = Vec::new();
        write_json_to_writer(&mut buf, &env).unwrap();

        let parsed: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(parsed["schema_version"], "1.0");
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["command"], "config.get");
        assert_eq!(parsed["data"]["key"], "a");
        assert!(parsed.get("error").is_none());
        assert_eq!(parsed["meta"]["tokens_in"], 120);
        assert_eq!(parsed["meta"]["tokens_out"], 45);
        assert_eq!(parsed["meta"]["duration_ms"], 250);
        assert_eq!(parsed["meta"]["run_id"], "run-123");
    }

    #[test]
    fn error_envelope_serializes_without_data_and_omits_empty_meta() {
        let err = JsonError::new("config_key_not_found", "Key not found: foo", false);
        let env = JsonEnvelope::error("config.get", err, Some(JsonMeta::default()));
        let mut buf = Vec::new();
        write_json_to_writer(&mut buf, &env).unwrap();

        let parsed: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(parsed["schema_version"], "1.0");
        assert_eq!(parsed["ok"], false);
        assert_eq!(parsed["command"], "config.get");
        assert!(parsed.get("data").is_none());
        assert!(parsed.get("meta").is_none());
        assert_eq!(parsed["error"]["code"], "config_key_not_found");
        assert_eq!(parsed["error"]["message"], "Key not found: foo");
        assert_eq!(parsed["error"]["retryable"], false);
    }

    #[test]
    fn classify_api_errors_marks_transient_failures_retryable() {
        let rate_limit = anyhow::Error::new(ApiError::ApiStatus {
            status: 429,
            body: "too many requests".to_string(),
        });
        let classified = classify_anyhow_error(&rate_limit, |s| s.to_string());
        assert_eq!(classified.code, "api_status_error");
        assert!(classified.retryable);

        let missing_key = anyhow::Error::new(ApiError::MissingApiKey("INCEPTION_API_KEY".into()));
        let classified = classify_anyhow_error(&missing_key, |s| s.to_string());
        assert_eq!(classified.code, "missing_api_key");
        assert!(!classified.retryable);
    }
}
