use std::env;

use serde_json::{json, Value};

use crate::failure_parser::ParsedFailureReport;

pub const SENSITIVE_ENV_VARS: &[&str] = &[
    "INCEPTION_API_KEY",
    "MERCURY_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
];

pub const SENSITIVE_MARKERS: &[&str] = &[
    "token",
    "api_key",
    "apikey",
    "authorization",
    "password",
    "secret",
];

const SENSITIVE_KEY_SUFFIXES: &[&str] = &[
    "_token",
    "_api_key",
    "_apikey",
    "_password",
    "_secret",
    "-token",
    "-api-key",
    "-apikey",
    "-password",
    "-secret",
];

const AUTH_SCHEMES: &[&str] = &["bearer", "basic", "token"];

/// Shared secret redactor supporting built-in sensitive environment variables,
/// sensitive markers/keys, and an optional configured API key env var name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Redactor {
    extra_env_vars: Vec<String>,
}

impl Redactor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_api_key_env(api_key_env: Option<&str>) -> Self {
        let mut redactor = Self::new();
        if let Some(env_var) = api_key_env {
            redactor = redactor.with_extra_env_var(env_var);
        }
        redactor
    }

    pub fn with_extra_env_var(mut self, env_var: impl AsRef<str>) -> Self {
        let trimmed = env_var.as_ref().trim();
        if !trimmed.is_empty()
            && !SENSITIVE_ENV_VARS
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(trimmed))
            && !self
                .extra_env_vars
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(trimmed))
        {
            self.extra_env_vars.push(trimmed.to_string());
        }
        self
    }

    pub fn is_sensitive_key(&self, key: &str) -> bool {
        let normalized = key.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return false;
        }

        let exact_marker = SENSITIVE_MARKERS
            .iter()
            .any(|marker| normalized == *marker || normalized == format!("{marker}_value"));
        let suffixed_marker = SENSITIVE_KEY_SUFFIXES
            .iter()
            .any(|suffix| normalized.ends_with(suffix));
        let builtin_env = SENSITIVE_ENV_VARS
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(key.trim()));
        let extra_env = self
            .extra_env_vars
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(key.trim()));

        builtin_env || extra_env || exact_marker || suffixed_marker
    }

    pub fn redact_text(&self, text: &str) -> String {
        let mut redacted = text.to_string();

        // Collect active secret env var values (>= 4 chars) and replace longest first
        // to avoid partial-match corruption when one secret is a substring of another.
        let mut active_secrets: Vec<(&str, String)> = Vec::new();
        for key in SENSITIVE_ENV_VARS
            .iter()
            .copied()
            .chain(self.extra_env_vars.iter().map(String::as_str))
        {
            if let Ok(value) = env::var(key) {
                let trimmed = value.trim();
                if trimmed.len() >= 4 {
                    active_secrets.push((key, trimmed.to_string()));
                }
            }
        }
        active_secrets.sort_by_key(|a| std::cmp::Reverse(a.1.len()));

        for (key, value) in active_secrets {
            if redacted.contains(&value) {
                redacted = redacted.replace(&value, &format!("[REDACTED:{key}]"));
            }
        }

        let mut sanitized_lines = Vec::new();
        for line in redacted.lines() {
            let mut sanitized = String::with_capacity(line.len());
            let mut idx = 0usize;
            let mut redact_next_token = false;
            let mut expect_auth_scheme = false;

            while idx < line.len() {
                let ch = line[idx..].chars().next().unwrap();
                if ch.is_whitespace() {
                    sanitized.push(ch);
                    idx += ch.len_utf8();
                    continue;
                }

                let start = idx;
                while idx < line.len() {
                    let current = line[idx..].chars().next().unwrap();
                    if current.is_whitespace() {
                        break;
                    }
                    idx += current.len_utf8();
                }
                let token = &line[start..idx];

                if redact_next_token {
                    redact_next_token = false;
                    if expect_auth_scheme && is_auth_scheme(token) {
                        expect_auth_scheme = false;
                        sanitized.push_str(token);
                        redact_next_token = true;
                        continue;
                    }
                    expect_auth_scheme = false;
                    sanitized.push_str("[REDACTED]");
                    continue;
                }

                if is_bearer_scheme(token) {
                    sanitized.push_str(token);
                    redact_next_token = true;
                    expect_auth_scheme = false;
                    continue;
                }

                let (redacted_token, expects_following_secret, is_auth_header) =
                    self.redact_sensitive_token(token);
                sanitized.push_str(&redacted_token);
                if expects_following_secret {
                    redact_next_token = true;
                    expect_auth_scheme = is_auth_header;
                }
            }

            if !line.contains('=') {
                if let Some(key) = self.sensitive_colon_prefix(&sanitized) {
                    sanitized_lines.push(format!("{key}: [REDACTED]"));
                    continue;
                }
            }
            sanitized_lines.push(sanitized);
        }

        let mut joined = sanitized_lines.join("\n");
        if text.ends_with('\n') && !joined.ends_with('\n') {
            joined.push('\n');
        }
        joined
    }

    pub fn redact_json_value(&self, value: Value) -> Value {
        match value {
            Value::String(text) => Value::String(self.redact_text(&text)),
            Value::Array(items) => Value::Array(
                items
                    .into_iter()
                    .map(|item| self.redact_json_value(item))
                    .collect(),
            ),
            Value::Object(map) => Value::Object(
                map.into_iter()
                    .map(|(key, value)| {
                        let value = if self.is_sensitive_key(&key) {
                            redacted_secret_value()
                        } else {
                            self.redact_json_value(value)
                        };
                        (key, value)
                    })
                    .collect(),
            ),
            other => other,
        }
    }

    pub fn redact_parsed_failure_report(&self, report: ParsedFailureReport) -> ParsedFailureReport {
        let redacted = self.redact_json_value(json!(report.clone()));
        serde_json::from_value(redacted).unwrap_or(report)
    }

    fn redact_sensitive_token(&self, token: &str) -> (String, bool, bool) {
        if let Some((key, _)) = token.split_once('=') {
            if self.is_sensitive_key(key) {
                return (format!("{key}=[REDACTED]"), false, false);
            }
        }
        if let Some((key, rest)) = token.split_once(':') {
            if self.is_sensitive_key(key) {
                if rest.is_empty() {
                    let is_auth = key.trim().eq_ignore_ascii_case("authorization");
                    return (format!("{key}:"), true, is_auth);
                }
                return (format!("{key}:[REDACTED]"), false, false);
            }
        }
        (token.to_string(), false, false)
    }

    fn sensitive_colon_prefix<'a>(&self, line: &'a str) -> Option<&'a str> {
        let (prefix, _) = line.split_once(':')?;
        let key = prefix.trim();
        if self.is_sensitive_key(key) {
            Some(key)
        } else {
            None
        }
    }
}

fn redacted_secret_value() -> Value {
    Value::String("[REDACTED]".to_string())
}

fn is_auth_scheme(token: &str) -> bool {
    let lower = token.trim().to_ascii_lowercase();
    AUTH_SCHEMES.contains(&lower.as_str())
}

fn is_bearer_scheme(token: &str) -> bool {
    token.trim().eq_ignore_ascii_case("bearer")
}

pub fn is_sensitive_key(key: &str) -> bool {
    Redactor::new().is_sensitive_key(key)
}

pub fn redact_sensitive_text(text: &str) -> String {
    Redactor::new().redact_text(text)
}

pub fn redact_sensitive_value(value: Value) -> Value {
    Redactor::new().redact_json_value(value)
}

pub fn redact_parsed_failure_report(report: ParsedFailureReport) -> ParsedFailureReport {
    Redactor::new().redact_parsed_failure_report(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_builtin_markers_and_bearer_tokens() {
        let redactor = Redactor::new();
        let input = concat!(
            "Authorization: Bearer abcdef-secret\n",
            "status=401 Authorization: Bearer inline-bearer-secret\n",
            "api_key=12345\n",
            "normal=value\n",
        );
        let output = redactor.redact_text(input);
        assert!(output.contains("Authorization: [REDACTED]"));
        assert!(output.contains("Bearer [REDACTED]"));
        assert!(!output.contains("abcdef-secret"));
        assert!(!output.contains("inline-bearer-secret"));
        assert!(output.contains("api_key=[REDACTED]"));
        assert!(output.contains("normal=value"));
    }

    #[test]
    fn redacts_custom_api_key_env_key_and_json() {
        let redactor = Redactor::with_api_key_env(Some("CUSTOM_MERCURY_KEY"));
        assert!(redactor.is_sensitive_key("CUSTOM_MERCURY_KEY"));
        assert!(redactor.is_sensitive_key("custom_mercury_key"));
        assert!(!redactor.is_sensitive_key("tokens_used"));
        assert!(!redactor.is_sensitive_key("secret_redaction_enabled"));

        let value = json!({
            "CUSTOM_MERCURY_KEY": "raw-value",
            "nested": {
                "api_key": "should-be-redacted",
                "tokens_used": 42,
                "message": "CUSTOM_MERCURY_KEY=inline-val"
            }
        });
        let redacted = redactor.redact_json_value(value);
        assert_eq!(redacted["CUSTOM_MERCURY_KEY"], json!("[REDACTED]"));
        assert_eq!(redacted["nested"]["api_key"], json!("[REDACTED]"));
        assert_eq!(redacted["nested"]["tokens_used"], json!(42));
        assert_eq!(
            redacted["nested"]["message"],
            json!("CUSTOM_MERCURY_KEY=[REDACTED]")
        );
    }
}
