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
        McpHost::Codex => plan_config_merge::<TomlFormat>(
            &path,
            existing.as_deref(),
            &command,
            &forwarded_env,
            force,
        )?,
        McpHost::Cursor | McpHost::Claude => plan_config_merge::<JsonFormat>(
            &path,
            existing.as_deref(),
            &command,
            &forwarded_env,
            force,
        )?,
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

trait ConfigFormat {
    type Map: Clone + Default;
    type Value: PartialEq;

    fn parse_root(path: &Path, text: &str) -> Result<Self::Map>;
    fn is_empty(map: &Self::Map) -> bool;
    fn servers_mut<'a>(root: &'a mut Self::Map, path: &Path) -> Result<&'a mut Self::Map>;
    fn get_server<'a>(servers: &'a Self::Map, key: &str) -> Option<&'a Self::Value>;
    fn insert_server(servers: &mut Self::Map, key: String, value: Self::Value);
    fn serialize_entry(entry: McpServerEntry<'_>) -> Result<Self::Value>;
    fn redact_env_entries(
        root: &mut Self::Map,
        replace: impl FnMut(&str, Option<&str>) -> &'static str,
    );
    fn render_pretty(root: &Self::Map, path: &Path) -> Result<String>;
}

struct TomlFormat;

impl ConfigFormat for TomlFormat {
    type Map = toml::Table;
    type Value = toml::Value;

    fn parse_root(path: &Path, text: &str) -> Result<Self::Map> {
        toml::from_str(text).with_context(|| format!("parsing {}", path.display()))
    }

    fn is_empty(map: &Self::Map) -> bool {
        map.is_empty()
    }

    fn servers_mut<'a>(root: &'a mut Self::Map, path: &Path) -> Result<&'a mut Self::Map> {
        root.entry("mcp_servers".to_string())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()))
            .as_table_mut()
            .with_context(|| format!("{}: `mcp_servers` must be a TOML table", path.display()))
    }

    fn get_server<'a>(servers: &'a Self::Map, key: &str) -> Option<&'a Self::Value> {
        servers.get(key)
    }

    fn insert_server(servers: &mut Self::Map, key: String, value: Self::Value) {
        servers.insert(key, value);
    }

    fn serialize_entry(entry: McpServerEntry<'_>) -> Result<Self::Value> {
        Ok(toml::Value::try_from(entry)?)
    }

    fn redact_env_entries(
        root: &mut Self::Map,
        mut replace: impl FnMut(&str, Option<&str>) -> &'static str,
    ) {
        if let Some(env_tbl) = root
            .get_mut("mcp_servers")
            .and_then(toml::Value::as_table_mut)
            .and_then(|s| s.get_mut("mercury"))
            .and_then(toml::Value::as_table_mut)
            .and_then(|m| m.get_mut("env"))
            .and_then(toml::Value::as_table_mut)
        {
            for (k, v) in env_tbl.iter_mut() {
                *v = toml::Value::String(replace(k, v.as_str()).into());
            }
        }
    }

    fn render_pretty(root: &Self::Map, path: &Path) -> Result<String> {
        toml::to_string_pretty(root).with_context(|| format!("serializing {}", path.display()))
    }
}

struct JsonFormat;

impl ConfigFormat for JsonFormat {
    type Map = JsonMap<String, JsonValue>;
    type Value = JsonValue;

    fn parse_root(path: &Path, text: &str) -> Result<Self::Map> {
        match serde_json::from_str::<JsonValue>(text)
            .with_context(|| format!("parsing {}", path.display()))?
        {
            JsonValue::Object(map) => Ok(map),
            _ => bail!("{}: root JSON value must be an object", path.display()),
        }
    }

    fn is_empty(map: &Self::Map) -> bool {
        map.is_empty()
    }

    fn servers_mut<'a>(root: &'a mut Self::Map, path: &Path) -> Result<&'a mut Self::Map> {
        root.entry("mcpServers".to_string())
            .or_insert_with(|| JsonValue::Object(JsonMap::new()))
            .as_object_mut()
            .with_context(|| format!("{}: `mcpServers` must be a JSON object", path.display()))
    }

    fn get_server<'a>(servers: &'a Self::Map, key: &str) -> Option<&'a Self::Value> {
        servers.get(key)
    }

    fn insert_server(servers: &mut Self::Map, key: String, value: Self::Value) {
        servers.insert(key, value);
    }

    fn serialize_entry(entry: McpServerEntry<'_>) -> Result<Self::Value> {
        Ok(serde_json::to_value(entry)?)
    }

    fn redact_env_entries(
        root: &mut Self::Map,
        mut replace: impl FnMut(&str, Option<&str>) -> &'static str,
    ) {
        if let Some(env_obj) = root
            .get_mut("mcpServers")
            .and_then(JsonValue::as_object_mut)
            .and_then(|s| s.get_mut("mercury"))
            .and_then(JsonValue::as_object_mut)
            .and_then(|m| m.get_mut("env"))
            .and_then(JsonValue::as_object_mut)
        {
            for (k, v) in env_obj.iter_mut() {
                *v = JsonValue::String(replace(k, v.as_str()).into());
            }
        }
    }

    fn render_pretty(root: &Self::Map, path: &Path) -> Result<String> {
        let mut rendered = serde_json::to_string_pretty(root)
            .with_context(|| format!("serializing {}", path.display()))?;
        rendered.push('\n');
        Ok(rendered)
    }
}

fn plan_config_merge<F: ConfigFormat>(
    path: &Path,
    existing: Option<&str>,
    command: &str,
    env_vars: &BTreeMap<String, String>,
    force: bool,
) -> Result<PlannedWrite> {
    let mut root = match existing {
        Some(text) if !text.trim().is_empty() => F::parse_root(path, text)?,
        _ => F::Map::default(),
    };
    let mut before = root.clone();
    let desired = F::serialize_entry(make_entry(command, env_vars))?;
    let servers = F::servers_mut(&mut root, path)?;

    let changed = match F::get_server(servers, "mercury") {
        Some(cur) if *cur == desired => false,
        Some(_) if !force => bail!(
            "{} already contains a different `mercury` MCP server entry (use --force to overwrite)",
            path.display()
        ),
        _ => {
            F::insert_server(servers, "mercury".into(), desired);
            true
        }
    };

    let rendered = F::render_pretty(&root, path)?;
    let preview_diff = if changed {
        F::redact_env_entries(&mut before, |k, old| {
            redacted_replacement(old, env_vars.get(k))
        });
        let before_str = if F::is_empty(&before) {
            String::new()
        } else {
            F::render_pretty(&before, path).unwrap_or_default()
        };
        let redacted = redacted_env_map(env_vars);
        if let Ok(servers) = F::servers_mut(&mut root, path) {
            F::insert_server(
                servers,
                "mercury".into(),
                F::serialize_entry(make_entry(command, &redacted))?,
            );
        }
        let after_str = F::render_pretty(&root, path).unwrap_or_default();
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
        let plan = plan_config_merge::<TomlFormat>(
            p,
            Some(existing),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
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

        let second = plan_config_merge::<TomlFormat>(
            p,
            Some(&plan.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);
        assert!(second.preview_diff.is_empty());

        let err = plan_config_merge::<TomlFormat>(
            p,
            Some(&plan.rendered),
            "/opt/bin/mercury",
            &env,
            false,
        )
        .err()
        .expect("expected conflict error");
        assert!(err.to_string().contains("--force"));

        let mut new_env = BTreeMap::new();
        new_env.insert("ZENMUX_API_KEY".into(), "sk-new-secret".into());
        let forced = plan_config_merge::<TomlFormat>(
            p,
            Some(&plan.rendered),
            "/opt/bin/mercury",
            &new_env,
            true,
        )
        .unwrap();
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
        let plan = plan_config_merge::<JsonFormat>(
            p,
            Some(existing),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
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

        let second = plan_config_merge::<JsonFormat>(
            p,
            Some(&plan.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);

        let err =
            plan_config_merge::<JsonFormat>(p, Some(&plan.rendered), "/other/mercury", &env, false)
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
        let plan = plan_config_merge::<JsonFormat>(p, None, "/usr/local/bin/mercury", &env, false)
            .unwrap();
        assert!(plan.rendered.ends_with('\n'));
        let parsed: JsonValue = serde_json::from_str(&plan.rendered).unwrap();
        assert!(parsed["mcpServers"]["mercury"].get("env").is_none());
    }

    #[test]
    fn merge_rejects_invalid_root_and_container_types_with_exact_messages() {
        let env = BTreeMap::new();

        let json_root_err = plan_config_merge::<JsonFormat>(
            Path::new("/tmp/mcp.json"),
            Some("[]"),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .err()
        .expect("expected non-object JSON root error");
        assert!(json_root_err
            .to_string()
            .contains("root JSON value must be an object"));

        let json_container_err = plan_config_merge::<JsonFormat>(
            Path::new("/tmp/mcp.json"),
            Some(r#"{"mcpServers": []}"#),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .err()
        .expect("expected non-object mcpServers error");
        assert!(json_container_err
            .to_string()
            .contains("`mcpServers` must be a JSON object"));

        let toml_container_err = plan_config_merge::<TomlFormat>(
            Path::new("/tmp/config.toml"),
            Some("mcp_servers = \"invalid\""),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .err()
        .expect("expected non-table mcp_servers error");
        assert!(toml_container_err
            .to_string()
            .contains("`mcp_servers` must be a TOML table"));
    }

    #[test]
    fn merge_handles_whitespace_only_files_without_spurious_diff_lines() {
        let env = BTreeMap::new();

        let json_plan = plan_config_merge::<JsonFormat>(
            Path::new("/tmp/mcp.json"),
            Some("   \n\t  "),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(json_plan.changed);
        assert!(json_plan.rendered.ends_with('\n'));
        assert!(!json_plan.preview_diff.contains("\n-\n"));

        let toml_plan = plan_config_merge::<TomlFormat>(
            Path::new("/tmp/config.toml"),
            Some("   \n\t  "),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(toml_plan.changed);
        assert!(!toml_plan.preview_diff.contains("\n-\n"));
    }
}
