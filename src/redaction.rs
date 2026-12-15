use std::env;

use serde_json::Value;

const SENSITIVE_ENV_VARS: &[&str] = &[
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

const SENSITIVE_MARKERS: &[&str] = &[
    "token",
    "api_key",
    "apikey",
    "authorization",
    "password",
    "secret",
];

pub fn redact_sensitive_text(text: &str) -> String {
    let mut redacted = text.to_string();

    for key in SENSITIVE_ENV_VARS {
        if let Ok(value) = env::var(key) {
            let trimmed = value.trim();
            if trimmed.len() >= 4 && redacted.contains(trimmed) {
                redacted = redacted.replace(trimmed, &format!("[REDACTED:{key}]"));
            }
        }
    }

    let mut sanitized_lines = Vec::new();
    for line in redacted.lines() {
        let mut sanitized = String::with_capacity(line.len());
        let mut idx = 0usize;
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
            sanitized.push_str(&redact_sensitive_token(token));
        }

        if !line.contains('=') {
            if let Some(key) = sensitive_colon_prefix(&sanitized) {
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

pub fn is_sensitive_key(key: &str) -> bool {
    let normalized = key.trim().to_ascii_lowercase();
    let exact_marker = SENSITIVE_MARKERS
        .iter()
        .any(|marker| normalized == *marker || normalized == format!("{}_value", marker));
    let suffixed_marker = [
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
    ]
    .iter()
    .any(|suffix| normalized.ends_with(suffix));

    SENSITIVE_ENV_VARS
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(key))
        || exact_marker
        || suffixed_marker
}

fn redacted_secret_value() -> Value {
    Value::String("[REDACTED]".to_string())
}

fn redact_sensitive_token(token: &str) -> String {
    if let Some((key, _)) = token.split_once('=') {
        if is_sensitive_key(key) {
            return format!("{key}=[REDACTED]");
        }
    }
    if let Some((key, _)) = token.split_once(':') {
        if is_sensitive_key(key) {
            return format!("{key}:[REDACTED]");
        }
    }
    token.to_string()
}

fn sensitive_colon_prefix(line: &str) -> Option<&str> {
    let (prefix, _) = line.split_once(':')?;
    let key = prefix.trim();
    if is_sensitive_key(key) {
        Some(key)
    } else {
        None
    }
}

pub fn redact_sensitive_value(value: Value) -> Value {
    match value {
        Value::String(text) => Value::String(redact_sensitive_text(&text)),
        Value::Array(items) => {
            Value::Array(items.into_iter().map(redact_sensitive_value).collect())
        }
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    let value = if is_sensitive_key(&key) {
                        redacted_secret_value()
                    } else {
                        redact_sensitive_value(value)
                    };
                    (key, value)
                })
                .collect(),
        ),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use serde_json::json;

    use super::*;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn redact_sensitive_text_scrubs_env_var_values() {
        let _guard = ENV_LOCK.lock().unwrap();
        let prior = env::var("INCEPTION_API_KEY").ok();
        let secret = "mercury-unit-test-secret-value";
        // SAFETY: serialized by ENV_LOCK for the full env mutation window.
        unsafe { env::set_var("INCEPTION_API_KEY", secret) };

        let output = redact_sensitive_text(&format!("leaked {secret} in logs"));

        match prior {
            Some(value) => {
                // SAFETY: guarded by ENV_LOCK above.
                unsafe { env::set_var("INCEPTION_API_KEY", value) }
            }
            None => {
                // SAFETY: guarded by ENV_LOCK above.
                unsafe { env::remove_var("INCEPTION_API_KEY") }
            }
        }

        assert_eq!(output, "leaked [REDACTED:INCEPTION_API_KEY] in logs");
        assert!(!output.contains(secret));
    }

    #[test]
    fn redact_sensitive_text_preserves_surrounding_command_tokens() {
        let input = "env INCEPTION_API_KEY=secret-1234 cargo test --quiet --nocapture";
        let output = redact_sensitive_text(input);
        assert_eq!(
            output,
            "env INCEPTION_API_KEY=[REDACTED] cargo test --quiet --nocapture"
        );
    }

    #[test]
    fn is_sensitive_key_and_text_redaction_cover_aws_access_key_id() {
        assert!(is_sensitive_key("AWS_ACCESS_KEY_ID"));
        assert!(is_sensitive_key("aws_access_key_id"));
        assert!(is_sensitive_key("custom_api_key"));
        assert!(is_sensitive_key("x-auth-token"));
        assert!(!is_sensitive_key("normal_key"));
        assert!(!is_sensitive_key("token_line"));

        let output = redact_sensitive_text("env AWS_ACCESS_KEY_ID=AKIAEXAMPLE123 cargo test");
        assert_eq!(output, "env AWS_ACCESS_KEY_ID=[REDACTED] cargo test");
    }

    #[test]
    fn redact_sensitive_text_handles_colon_prefixes_and_tokens() {
        let input = "Authorization: Bearer super-secret-token\npassword: hunter2\ntoken:abc123 ok\nnormal: value\n";
        let output = redact_sensitive_text(input);
        assert_eq!(
            output,
            "Authorization: [REDACTED]\npassword: [REDACTED]\ntoken: [REDACTED]\nnormal: value\n"
        );

        let mixed = "cmd=run token:abc123 --flag";
        assert_eq!(
            redact_sensitive_text(mixed),
            "cmd=run token:[REDACTED] --flag"
        );
    }

    #[test]
    fn redact_sensitive_value_redacts_keys_and_nested_strings() {
        let input = json!({
            "api_key": "raw-secret",
            "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE123",
            "nested": {
                "client_secret": 12345,
                "command": "env GITHUB_TOKEN=ghp_123456 cargo test --quiet",
            },
            "items": [
                "normal=value",
                "Authorization: Bearer xyz",
                {
                    "password": "hunter2",
                    "safe": "visible"
                }
            ]
        });

        let output = redact_sensitive_value(input);
        assert_eq!(output["api_key"], Value::String("[REDACTED]".to_string()));
        assert_eq!(
            output["AWS_ACCESS_KEY_ID"],
            Value::String("[REDACTED]".to_string())
        );
        assert_eq!(
            output["nested"]["client_secret"],
            Value::String("[REDACTED]".to_string())
        );
        assert_eq!(
            output["nested"]["command"],
            Value::String("env GITHUB_TOKEN=[REDACTED] cargo test --quiet".to_string())
        );
        assert_eq!(
            output["items"][0],
            Value::String("normal=value".to_string())
        );
        assert_eq!(
            output["items"][1],
            Value::String("Authorization: [REDACTED]".to_string())
        );
        assert_eq!(
            output["items"][2]["password"],
            Value::String("[REDACTED]".to_string())
        );
        assert_eq!(
            output["items"][2]["safe"],
            Value::String("visible".to_string())
        );
    }
}
