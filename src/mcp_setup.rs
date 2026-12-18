//! Programmatic MCP host configuration for `mercury init --mcp <HOST>`.

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::{ops, tasks};

/// Provider environment variables forwarded into generated MCP server configs.
pub const FORWARDED_ENV_VARS: &[&str] = &[
    "ZENMUX_API_KEY",
    "OPENROUTER_API_KEY",
    "MERCURY_LOCAL_URL",
    "MERCURY_LOCAL_MODEL",
];

const REDACTED_VALUE: &str = "<redacted>";
const REDACTED_PREVIOUS_VALUE: &str = "<redacted (previous)>";

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum McpHost {
    Claude,
    Codex,
    Cursor,
}

impl McpHost {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
        }
    }

    pub fn config_path(self, global: bool) -> Result<PathBuf> {
        match self {
            Self::Codex => Ok(home_dir()?.join(".codex").join("config.toml")),
            Self::Cursor if global => Ok(home_dir()?.join(".cursor").join("mcp.json")),
            Self::Cursor => Ok(PathBuf::from(".cursor").join("mcp.json")),
            Self::Claude if global => Ok(home_dir()?.join(".claude.json")),
            Self::Claude => Ok(PathBuf::from(".mcp.json")),
        }
    }
}

fn home_dir() -> Result<PathBuf> {
    env::var("HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| env::var("USERPROFILE").ok().filter(|s| !s.is_empty()))
        .map(PathBuf::from)
        .context("cannot locate a home directory")
}

/// Collect non-empty provider environment variables from the current environment.
pub fn collect_forwarded_env() -> BTreeMap<String, String> {
    FORWARDED_ENV_VARS
        .iter()
        .filter_map(|&name| {
            env::var(name)
                .ok()
                .filter(|v| !v.is_empty())
                .map(|v| (name.to_string(), v))
        })
        .collect()
}

/// Project-scoped host files (`.mcp.json`, `.cursor/mcp.json`) are often committed,
/// so API keys are written there as references the host expands at launch
/// (`${NAME}` for Claude Code, `${env:NAME}` for Cursor), never as literal values.
/// User-wide configs (`--global`, and Codex's `~/.codex/config.toml`) keep the values.
pub fn scope_forwarded_env(
    host: McpHost,
    global: bool,
    env_vars: BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    if global || host == McpHost::Codex {
        return env_vars;
    }
    env_vars
        .into_iter()
        .map(|(name, value)| {
            if !is_secret_var(&name) {
                return (name, value);
            }
            let reference = match host {
                McpHost::Cursor => format!("${{env:{name}}}"),
                McpHost::Claude | McpHost::Codex => format!("${{{name}}}"),
            };
            (name, reference)
        })
        .collect()
}

fn is_secret_var(name: &str) -> bool {
    name.ends_with("_API_KEY")
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct McpSetupReport {
    pub ok: bool,
    pub host: &'static str,
    pub path: String,
    pub command: String,
    pub args: Vec<String>,
    pub env_keys: Vec<String>,
    pub dry_run: bool,
    pub changed: bool,
    pub written: bool,
}

#[derive(Serialize)]
struct McpServerEntry<'a> {
    command: &'a str,
    args: [&'static str; 1],
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    env: &'a BTreeMap<String, String>,
}

struct PlannedWrite {
    rendered: String,
    preview_diff: String,
    changed: bool,
}

/// Plan (and unless `dry_run`, atomically write) the `mercury` MCP server entry
/// into the target host config file. Returns the structured report and a
/// secret-redacted unified diff for `--dry-run` display.
pub async fn run_mcp_setup(
    host: McpHost,
    global: bool,
    force: bool,
    dry_run: bool,
) -> Result<(McpSetupReport, String)> {
    let path = host.config_path(global)?;
    let command = env::current_exe()
        .context("cannot determine path to mercury executable")?
        .to_string_lossy()
        .into_owned();
    let forwarded_env = scope_forwarded_env(host, global, collect_forwarded_env());

    let existing = match tokio::fs::read_to_string(&path).await {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };

    let plan = match host {
        McpHost::Codex => {
            plan_toml_merge(&path, existing.as_deref(), &command, &forwarded_env, force)?
        }
        McpHost::Cursor | McpHost::Claude => {
            plan_json_merge(&path, existing.as_deref(), &command, &forwarded_env, force)?
        }
    };

    let written = if !dry_run && plan.changed {
        ops::write_atomic(&path, &plan.rendered).await?;
        true
    } else {
        false
    };

    let report = McpSetupReport {
        ok: true,
        host: host.as_str(),
        path: path.display().to_string(),
        command,
        args: vec!["mcp".into()],
        env_keys: forwarded_env.keys().cloned().collect(),
        dry_run,
        changed: plan.changed,
        written,
    };
    Ok((report, plan.preview_diff))
}

fn redacted_env_map(env_vars: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    env_vars
        .keys()
        .map(|k| (k.clone(), REDACTED_VALUE.into()))
        .collect()
}

fn redacted_replacement(old: Option<&str>, new: Option<&String>) -> &'static str {
    match (old, new) {
        (Some(o), Some(n)) if o != n => REDACTED_PREVIOUS_VALUE,
        _ => REDACTED_VALUE,
    }
}

fn make_entry<'a>(command: &'a str, env: &'a BTreeMap<String, String>) -> McpServerEntry<'a> {
    McpServerEntry {
        command,
        args: ["mcp"],
        env,
    }
}

fn plan_toml_merge(
    path: &Path,
    existing: Option<&str>,
    command: &str,
    env_vars: &BTreeMap<String, String>,
    force: bool,
) -> Result<PlannedWrite> {
    let mut root: toml::Table = match existing {
        Some(text) if !text.trim().is_empty() => {
            toml::from_str(text).with_context(|| format!("parsing {}", path.display()))?
        }
        _ => toml::Table::new(),
    };
    let mut before = root.clone();
    let desired = toml::Value::try_from(make_entry(command, env_vars))?;
    let servers = root
        .entry("mcp_servers".to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()))
        .as_table_mut()
        .with_context(|| format!("{}: `mcp_servers` must be a TOML table", path.display()))?;

    let changed = match servers.get("mercury") {
        Some(cur) if *cur == desired => false,
        Some(_) if !force => bail!(
            "{} already contains a different `mercury` MCP server entry (use --force to overwrite)",
            path.display()
        ),
        _ => {
            servers.insert("mercury".into(), desired);
            true
        }
    };

    let rendered =
        toml::to_string_pretty(&root).with_context(|| format!("serializing {}", path.display()))?;
    let preview_diff = if changed {
        if let Some(env_tbl) = before
            .get_mut("mcp_servers")
            .and_then(toml::Value::as_table_mut)
            .and_then(|s| s.get_mut("mercury"))
            .and_then(toml::Value::as_table_mut)
            .and_then(|m| m.get_mut("env"))
            .and_then(toml::Value::as_table_mut)
        {
            for (k, v) in env_tbl.iter_mut() {
                *v = toml::Value::String(redacted_replacement(v.as_str(), env_vars.get(k)).into());
            }
        }
        let before_str = if before.is_empty() {
            String::new()
        } else {
            toml::to_string_pretty(&before).unwrap_or_default()
        };
        let redacted = redacted_env_map(env_vars);
        if let Some(s) = root
            .get_mut("mcp_servers")
            .and_then(toml::Value::as_table_mut)
        {
            s.insert(
                "mercury".into(),
                toml::Value::try_from(make_entry(command, &redacted))?,
            );
        }
        let after_str = toml::to_string_pretty(&root).unwrap_or_default();
        tasks::unified_diff(&path.display().to_string(), &before_str, &after_str)
    } else {
        String::new()
    };

    Ok(PlannedWrite {
        rendered,
        preview_diff,
        changed,
    })
}

fn plan_json_merge(
    path: &Path,
    existing: Option<&str>,
    command: &str,
    env_vars: &BTreeMap<String, String>,
    force: bool,
) -> Result<PlannedWrite> {
    let mut root: JsonMap<String, JsonValue> = match existing {
        Some(text) if !text.trim().is_empty() => match serde_json::from_str::<JsonValue>(text)
            .with_context(|| format!("parsing {}", path.display()))?
        {
            JsonValue::Object(map) => map,
            _ => bail!("{}: root JSON value must be an object", path.display()),
        },
        _ => JsonMap::new(),
    };
    let mut before = root.clone();
    let desired = serde_json::to_value(make_entry(command, env_vars))?;
    let servers = root
        .entry("mcpServers".to_string())
        .or_insert_with(|| JsonValue::Object(JsonMap::new()))
        .as_object_mut()
        .with_context(|| format!("{}: `mcpServers` must be a JSON object", path.display()))?;

    let changed = match servers.get("mercury") {
        Some(cur) if *cur == desired => false,
        Some(_) if !force => bail!(
            "{} already contains a different `mercury` MCP server entry (use --force to overwrite)",
            path.display()
        ),
        _ => {
            servers.insert("mercury".into(), desired);
            true
        }
    };

    let mut rendered = serde_json::to_string_pretty(&JsonValue::Object(root.clone()))
        .with_context(|| format!("serializing {}", path.display()))?;
    rendered.push('\n');

    let preview_diff = if changed {
        if let Some(env_obj) = before
            .get_mut("mcpServers")
            .and_then(JsonValue::as_object_mut)
            .and_then(|s| s.get_mut("mercury"))
            .and_then(JsonValue::as_object_mut)
            .and_then(|m| m.get_mut("env"))
            .and_then(JsonValue::as_object_mut)
        {
            for (k, v) in env_obj.iter_mut() {
                *v = JsonValue::String(redacted_replacement(v.as_str(), env_vars.get(k)).into());
            }
        }
        let before_str = if before.is_empty() {
            String::new()
        } else {
            format!(
                "{}\n",
                serde_json::to_string_pretty(&JsonValue::Object(before)).unwrap_or_default()
            )
        };
        let redacted = redacted_env_map(env_vars);
        if let Some(s) = root
            .get_mut("mcpServers")
            .and_then(JsonValue::as_object_mut)
        {
            s.insert(
                "mercury".into(),
                serde_json::to_value(make_entry(command, &redacted))?,
            );
        }
        let after_str = format!(
            "{}\n",
            serde_json::to_string_pretty(&JsonValue::Object(root)).unwrap_or_default()
        );
        tasks::unified_diff(&path.display().to_string(), &before_str, &after_str)
    } else {
        String::new()
    };

    Ok(PlannedWrite {
        rendered,
        preview_diff,
        changed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_merge_preserves_other_settings_and_is_idempotent() {
        let existing = r#"model = "gpt-5"

[mcp_servers.other]
command = "/usr/bin/other"
args = ["serve"]
"#;
        let mut env = BTreeMap::new();
        env.insert("ZENMUX_API_KEY".into(), "sk-secret-value".into());

        let p = Path::new("/tmp/config.toml");
        let plan =
            plan_toml_merge(p, Some(existing), "/usr/local/bin/mercury", &env, false).unwrap();
        assert!(plan.changed);
        assert!(plan.rendered.contains("sk-secret-value"));
        assert!(!plan.preview_diff.contains("sk-secret-value"));
        assert!(plan.preview_diff.contains(REDACTED_VALUE));

        let parsed: toml::Table = toml::from_str(&plan.rendered).unwrap();
        assert_eq!(parsed["model"].as_str(), Some("gpt-5"));
        assert_eq!(
            parsed["mcp_servers"]["other"]["command"].as_str(),
            Some("/usr/bin/other")
        );
        assert_eq!(
            parsed["mcp_servers"]["mercury"]["command"].as_str(),
            Some("/usr/local/bin/mercury")
        );
        assert_eq!(
            parsed["mcp_servers"]["mercury"]["env"]["ZENMUX_API_KEY"].as_str(),
            Some("sk-secret-value")
        );

        let second = plan_toml_merge(
            p,
            Some(&plan.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);
        assert!(second.preview_diff.is_empty());

        let err = plan_toml_merge(p, Some(&plan.rendered), "/opt/bin/mercury", &env, false)
            .err()
            .expect("expected conflict error");
        assert!(err.to_string().contains("--force"));

        let mut new_env = BTreeMap::new();
        new_env.insert("ZENMUX_API_KEY".into(), "sk-new-secret".into());
        let forced =
            plan_toml_merge(p, Some(&plan.rendered), "/opt/bin/mercury", &new_env, true).unwrap();
        assert!(forced.changed);
        assert!(!forced.preview_diff.contains("sk-secret-value"));
        assert!(!forced.preview_diff.contains("sk-new-secret"));
        assert!(forced.preview_diff.contains(REDACTED_PREVIOUS_VALUE));
    }

    #[test]
    fn json_merge_preserves_other_keys_and_servers() {
        let existing = r#"{
  "theme": "dark",
  "mcpServers": {
    "other": {
      "command": "other-mcp",
      "args": []
    }
  }
}"#;
        let mut env = BTreeMap::new();
        env.insert("OPENROUTER_API_KEY".into(), "or-secret-123".into());

        let p = Path::new("/tmp/mcp.json");
        let plan =
            plan_json_merge(p, Some(existing), "/usr/local/bin/mercury", &env, false).unwrap();
        assert!(plan.changed);
        assert!(!plan.preview_diff.contains("or-secret-123"));
        assert!(plan.preview_diff.contains(REDACTED_VALUE));

        let parsed: JsonValue = serde_json::from_str(&plan.rendered).unwrap();
        assert_eq!(parsed["theme"], "dark");
        assert_eq!(parsed["mcpServers"]["other"]["command"], "other-mcp");
        assert_eq!(
            parsed["mcpServers"]["mercury"]["command"],
            "/usr/local/bin/mercury"
        );
        assert_eq!(
            parsed["mcpServers"]["mercury"]["args"],
            serde_json::json!(["mcp"])
        );
        assert_eq!(
            parsed["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
            "or-secret-123"
        );

        let second = plan_json_merge(
            p,
            Some(&plan.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);

        let err = plan_json_merge(p, Some(&plan.rendered), "/other/mercury", &env, false)
            .err()
            .expect("expected conflict error");
        assert!(err.to_string().contains("--force"));
    }

    #[test]
    fn project_scoped_configs_reference_api_keys_instead_of_storing_them() {
        let env: BTreeMap<String, String> = [
            ("OPENROUTER_API_KEY", "or-secret"),
            ("MERCURY_LOCAL_URL", "http://127.0.0.1:30000/v1"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();

        let claude = scope_forwarded_env(McpHost::Claude, false, env.clone());
        assert_eq!(claude["OPENROUTER_API_KEY"], "${OPENROUTER_API_KEY}");
        assert_eq!(claude["MERCURY_LOCAL_URL"], "http://127.0.0.1:30000/v1");

        let cursor = scope_forwarded_env(McpHost::Cursor, false, env.clone());
        assert_eq!(cursor["OPENROUTER_API_KEY"], "${env:OPENROUTER_API_KEY}");

        for (host, global) in [
            (McpHost::Claude, true),
            (McpHost::Cursor, true),
            (McpHost::Codex, false),
        ] {
            let scoped = scope_forwarded_env(host, global, env.clone());
            assert_eq!(scoped["OPENROUTER_API_KEY"], "or-secret");
        }
    }

    #[test]
    fn json_merge_omits_env_when_empty() {
        let p = Path::new("/tmp/mcp.json");
        let env = BTreeMap::new();
        let plan = plan_json_merge(p, None, "/usr/local/bin/mercury", &env, false).unwrap();
        let parsed: JsonValue = serde_json::from_str(&plan.rendered).unwrap();
        assert!(parsed["mcpServers"]["mercury"].get("env").is_none());
    }
}
