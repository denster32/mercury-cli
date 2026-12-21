//! Programmatic MCP host configuration for `mercury init --mcp <HOST>`.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::config::Config;
use crate::{ops, tasks};

/// Built-in provider environment variables forwarded into generated MCP server configs.
pub const FORWARDED_ENV_VARS: &[&str] = &[
    "ZENMUX_API_KEY",
    "OPENROUTER_API_KEY",
    "MERCURY_LOCAL_URL",
    "MERCURY_LOCAL_MODEL",
];

const LOCAL_ENV_VARS: &[&str] = &["MERCURY_LOCAL_URL", "MERCURY_LOCAL_MODEL"];
const RUNTIME_OVERRIDE_ENV_VARS: &[&str] = &[
    "MERCURY_PROVIDER",
    "MERCURY_MODEL",
    "MERCURY_PROFILE",
    "MERCURY_CONFIG",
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

/// Return the set of configured provider API key environment variable names.
pub fn configured_secret_env_vars(config: &Config) -> BTreeSet<String> {
    config
        .providers
        .values()
        .filter_map(|p| p.api_key_env.as_deref())
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect()
}

/// Collect non-empty provider API key, local, and runtime override environment
/// variables from the current environment based on the merged Mercury config.
pub fn collect_forwarded_env(config: &Config) -> BTreeMap<String, String> {
    collect_forwarded_env_with(config, |name| env::var(name).ok())
}

fn collect_forwarded_env_with<F>(config: &Config, mut get_var: F) -> BTreeMap<String, String>
where
    F: FnMut(&str) -> Option<String>,
{
    let mut forwarded = BTreeMap::new();
    let names = config
        .providers
        .values()
        .filter_map(|p| p.api_key_env.as_deref())
        .filter(|name| !name.is_empty())
        .chain(LOCAL_ENV_VARS.iter().copied())
        .chain(RUNTIME_OVERRIDE_ENV_VARS.iter().copied());
    for name in names {
        if forwarded.contains_key(name) {
            continue;
        }
        if let Some(value) = get_var(name).filter(|v| !v.is_empty()) {
            forwarded.insert(name.to_string(), value);
        }
    }
    forwarded
}

/// Project-scoped host files (`.mcp.json`, `.cursor/mcp.json`) are often committed,
/// so API keys are written there as references the host expands at launch
/// (`${NAME}` for Claude Code, `${env:NAME}` for Cursor), never as literal values.
/// User-wide configs (`--global`, and Codex's `~/.codex/config.toml`) keep the values.
pub fn scope_forwarded_env(
    host: McpHost,
    global: bool,
    env_vars: BTreeMap<String, String>,
    secret_vars: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    if global || host == McpHost::Codex {
        return env_vars;
    }
    env_vars
        .into_iter()
        .map(|(name, value)| {
            if !is_secret_var(&name, secret_vars) {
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

fn is_secret_var(name: &str, secret_vars: &BTreeSet<String>) -> bool {
    secret_vars.contains(name) || name.ends_with("_API_KEY")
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

fn resolve_config_path(path: &Path) -> Result<PathBuf> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()
            .context("cannot determine current working directory")?
            .join(path)
    };
    Ok(joined.components().collect())
}

/// Plan (and unless `dry_run`, atomically write) the `mercury` MCP server entry
/// into the target host config file. Returns the structured report and a
/// secret-redacted unified diff for `--dry-run` display.
pub async fn run_mcp_setup(
    host: McpHost,
    global: bool,
    force: bool,
    dry_run: bool,
    config: &Config,
    config_path: Option<&Path>,
) -> Result<(McpSetupReport, String)> {
    let path = host.config_path(global)?;
    let command = env::current_exe()
        .context("cannot determine path to mercury executable")?
        .to_string_lossy()
        .into_owned();
    let secret_vars = configured_secret_env_vars(config);
    let mut raw_env = collect_forwarded_env(config);
    if let Some(explicit_config) = config_path {
        let resolved = resolve_config_path(explicit_config)?;
        raw_env.insert(
            "MERCURY_CONFIG".to_string(),
            resolved.to_string_lossy().into_owned(),
        );
    }
    let forwarded_env = scope_forwarded_env(host, global, raw_env, &secret_vars);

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
        if global || host == McpHost::Codex {
            ops::write_atomic_private(&path, &plan.rendered).await?;
        } else {
            ops::write_atomic(&path, &plan.rendered).await?;
        }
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

fn build_mercury_toml_table(
    command: &str,
    env_vars: &BTreeMap<String, String>,
) -> toml_edit::Table {
    let mut table = toml_edit::Table::new();
    table.insert("command", toml_edit::value(command));
    let mut args = toml_edit::Array::new();
    args.push("mcp");
    table.insert("args", toml_edit::value(args));
    if !env_vars.is_empty() {
        let mut env_table = toml_edit::Table::new();
        for (k, v) in env_vars {
            env_table.insert(k, toml_edit::value(v.as_str()));
        }
        table.insert("env", toml_edit::Item::Table(env_table));
    }
    table
}

fn toml_item_to_value(item: &toml_edit::Item) -> Option<toml::Value> {
    let mut tmp = toml_edit::DocumentMut::new();
    tmp.insert("mercury", item.clone());
    toml::from_str::<toml::Table>(&tmp.to_string())
        .ok()
        .and_then(|mut t| t.remove("mercury"))
}

fn redact_toml_server_envs(
    doc: &mut toml_edit::DocumentMut,
    mercury_new_env: Option<&BTreeMap<String, String>>,
) {
    let Some(servers) = doc
        .get_mut("mcp_servers")
        .and_then(toml_edit::Item::as_table_like_mut)
    else {
        return;
    };
    for (server_name, server_item) in servers.iter_mut() {
        let is_mercury = server_name.get() == "mercury";
        let Some(env_tbl) = server_item
            .as_table_like_mut()
            .and_then(|t| t.get_mut("env"))
            .and_then(toml_edit::Item::as_table_like_mut)
        else {
            continue;
        };
        for (k, v) in env_tbl.iter_mut() {
            let replacement = if is_mercury {
                if let Some(new_env) = mercury_new_env {
                    redacted_replacement(v.as_str(), new_env.get(k.get()))
                } else {
                    REDACTED_VALUE
                }
            } else {
                REDACTED_VALUE
            };
            if let Some(val) = v.as_value_mut() {
                let decor = val.decor().clone();
                *val = toml_edit::Value::from(replacement);
                *val.decor_mut() = decor;
            } else {
                *v = toml_edit::value(replacement);
            }
        }
    }
}

fn redact_json_server_envs(
    root: &mut JsonMap<String, JsonValue>,
    mercury_new_env: Option<&BTreeMap<String, String>>,
) {
    let Some(servers) = root
        .get_mut("mcpServers")
        .and_then(JsonValue::as_object_mut)
    else {
        return;
    };
    for (server_name, server_val) in servers.iter_mut() {
        let is_mercury = server_name == "mercury";
        let Some(env_obj) = server_val
            .as_object_mut()
            .and_then(|m| m.get_mut("env"))
            .and_then(JsonValue::as_object_mut)
        else {
            continue;
        };
        for (k, v) in env_obj.iter_mut() {
            let replacement = if is_mercury {
                if let Some(new_env) = mercury_new_env {
                    redacted_replacement(v.as_str(), new_env.get(k))
                } else {
                    REDACTED_VALUE
                }
            } else {
                REDACTED_VALUE
            };
            *v = JsonValue::String(replacement.into());
        }
    }
}

fn plan_toml_merge(
    path: &Path,
    existing: Option<&str>,
    command: &str,
    env_vars: &BTreeMap<String, String>,
    force: bool,
) -> Result<PlannedWrite> {
    let has_existing = existing.is_some_and(|t| !t.trim().is_empty());
    let mut doc: toml_edit::DocumentMut = match existing {
        Some(text) if !text.trim().is_empty() => {
            let normalized = if text.ends_with('\n') {
                std::borrow::Cow::Borrowed(text)
            } else {
                std::borrow::Cow::Owned(format!("{text}\n"))
            };
            normalized
                .parse()
                .with_context(|| format!("parsing {}", path.display()))?
        }
        _ => toml_edit::DocumentMut::new(),
    };
    let mut before = doc.clone();
    let desired = toml::Value::try_from(make_entry(command, env_vars))?;

    if !doc.contains_key("mcp_servers") {
        let mut servers = toml_edit::Table::new();
        servers.set_implicit(true);
        doc.insert("mcp_servers", toml_edit::Item::Table(servers));
    }

    let servers_item = doc
        .get_mut("mcp_servers")
        .expect("mcp_servers was just ensured");
    if !servers_item.is_table_like() {
        bail!("{}: `mcp_servers` must be a TOML table", path.display());
    }

    let existing_mercury = servers_item
        .as_table_like()
        .and_then(|s| s.get("mercury"))
        .map(toml_item_to_value);

    let changed = match existing_mercury {
        Some(Some(cur)) if cur == desired => false,
        Some(_) if !force => bail!(
            "{} already contains a different `mercury` MCP server entry (use --force to overwrite)",
            path.display()
        ),
        _ => {
            let mut mercury_table = build_mercury_toml_table(command, env_vars);
            if let Some(servers) = servers_item.as_table_mut() {
                if let Some(old_decor) = servers
                    .get("mercury")
                    .and_then(toml_edit::Item::as_table)
                    .map(|t| t.decor().clone())
                {
                    *mercury_table.decor_mut() = old_decor;
                }
                servers.insert("mercury", toml_edit::Item::Table(mercury_table));
            } else if let Some(servers) = servers_item
                .as_value_mut()
                .and_then(toml_edit::Value::as_inline_table_mut)
            {
                servers.insert(
                    "mercury",
                    toml_edit::Value::InlineTable(mercury_table.into_inline_table()),
                );
            }
            true
        }
    };

    let rendered = doc.to_string();
    let preview_diff = if changed {
        redact_toml_server_envs(&mut before, Some(env_vars));
        let before_str = if has_existing {
            before.to_string()
        } else {
            String::new()
        };
        redact_toml_server_envs(&mut doc, None);
        let after_str = doc.to_string();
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
        redact_json_server_envs(&mut before, Some(env_vars));
        let before_str = if before.is_empty() {
            String::new()
        } else {
            format!(
                "{}\n",
                serde_json::to_string_pretty(&JsonValue::Object(before)).unwrap_or_default()
            )
        };
        redact_json_server_envs(&mut root, None);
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
            ("CORP_AUTH_TOKEN", "corp-token-secret"),
            ("MERCURY_LOCAL_URL", "http://127.0.0.1:30000/v1"),
            ("MERCURY_PROVIDER", "custom"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let secret_vars: BTreeSet<String> = ["CORP_AUTH_TOKEN".to_string()].into_iter().collect();

        let claude = scope_forwarded_env(McpHost::Claude, false, env.clone(), &secret_vars);
        assert_eq!(claude["OPENROUTER_API_KEY"], "${OPENROUTER_API_KEY}");
        assert_eq!(claude["CORP_AUTH_TOKEN"], "${CORP_AUTH_TOKEN}");
        assert_eq!(claude["MERCURY_LOCAL_URL"], "http://127.0.0.1:30000/v1");
        assert_eq!(claude["MERCURY_PROVIDER"], "custom");

        let cursor = scope_forwarded_env(McpHost::Cursor, false, env.clone(), &secret_vars);
        assert_eq!(cursor["OPENROUTER_API_KEY"], "${env:OPENROUTER_API_KEY}");
        assert_eq!(cursor["CORP_AUTH_TOKEN"], "${env:CORP_AUTH_TOKEN}");
        assert_eq!(cursor["MERCURY_PROVIDER"], "custom");

        for (host, global) in [
            (McpHost::Claude, true),
            (McpHost::Cursor, true),
            (McpHost::Codex, false),
        ] {
            let scoped = scope_forwarded_env(host, global, env.clone(), &secret_vars);
            assert_eq!(scoped["OPENROUTER_API_KEY"], "or-secret");
            assert_eq!(scoped["CORP_AUTH_TOKEN"], "corp-token-secret");
        }
    }

    #[test]
    fn collect_forwarded_env_discovers_custom_provider_keys_and_runtime_overrides() {
        let mut cfg = Config::from_file(crate::config::ConfigFile::default(), vec![]).unwrap();
        cfg.providers.insert(
            "custom".into(),
            crate::config::Provider {
                base_url: "https://gateway.example.com/v1".into(),
                model: "custom-model".into(),
                api_key_env: Some("CORP_GATEWAY_TOKEN".into()),
                diffusion: false,
                price_in_per_mtok: None,
                price_out_per_mtok: None,
                extra: BTreeMap::new(),
                profiles: BTreeMap::new(),
                timeout_secs: None,
                request_usage_cost: false,
            },
        );
        cfg.providers.insert(
            "empty_key_name".into(),
            crate::config::Provider {
                base_url: "https://noop.example.com/v1".into(),
                model: "noop-model".into(),
                api_key_env: Some(String::new()),
                diffusion: false,
                price_in_per_mtok: None,
                price_out_per_mtok: None,
                extra: BTreeMap::new(),
                profiles: BTreeMap::new(),
                timeout_secs: None,
                request_usage_cost: false,
            },
        );

        let fake_env: BTreeMap<&str, &str> = [
            ("CORP_GATEWAY_TOKEN", "gw-secret-123"),
            ("ZENMUX_API_KEY", ""),
            ("MERCURY_LOCAL_URL", "http://127.0.0.1:30000/v1"),
            ("MERCURY_LOCAL_MODEL", "llada"),
            ("MERCURY_PROVIDER", "custom"),
            ("MERCURY_MODEL", "override-model"),
            ("MERCURY_PROFILE", "fast"),
            ("MERCURY_CONFIG", "/tmp/mercury.toml"),
            ("UNRELATED_SECRET", "do-not-forward"),
        ]
        .into_iter()
        .collect();

        let collected =
            collect_forwarded_env_with(&cfg, |name| fake_env.get(name).map(|v| (*v).to_string()));
        assert_eq!(
            collected.keys().cloned().collect::<Vec<_>>(),
            vec![
                "CORP_GATEWAY_TOKEN",
                "MERCURY_CONFIG",
                "MERCURY_LOCAL_MODEL",
                "MERCURY_LOCAL_URL",
                "MERCURY_MODEL",
                "MERCURY_PROFILE",
                "MERCURY_PROVIDER",
            ]
        );
        assert_eq!(collected["CORP_GATEWAY_TOKEN"], "gw-secret-123");
        assert_eq!(collected["MERCURY_PROVIDER"], "custom");
        assert!(!collected.contains_key("ZENMUX_API_KEY"));
        assert!(!collected.contains_key("UNRELATED_SECRET"));

        let secrets = configured_secret_env_vars(&cfg);
        assert!(secrets.contains("CORP_GATEWAY_TOKEN"));
        assert!(secrets.contains("ZENMUX_API_KEY"));
        assert!(secrets.contains("OPENROUTER_API_KEY"));
        assert!(!secrets.contains(""));
    }

    #[test]
    fn json_merge_omits_env_when_empty() {
        let p = Path::new("/tmp/mcp.json");
        let env = BTreeMap::new();
        let plan = plan_json_merge(p, None, "/usr/local/bin/mercury", &env, false).unwrap();
        let parsed: JsonValue = serde_json::from_str(&plan.rendered).unwrap();
        assert!(parsed["mcpServers"]["mercury"].get("env").is_none());
    }

    #[test]
    fn toml_merge_preserves_comments_blank_lines_and_key_order() {
        let existing = "\
# Personal Codex configuration
z_setting = \"last-alpha-first-in-file\"

# Keep this comment above model
a_setting = \"first-alpha-second-in-file\" # inline comment

# Existing neighboring server
[mcp_servers.other]
command = \"/usr/bin/other\"
args = [\"serve\"]";
        let mut env = BTreeMap::new();
        env.insert("ZENMUX_API_KEY".into(), "sk-first".into());

        let p = Path::new("/tmp/config.toml");
        let first =
            plan_toml_merge(p, Some(existing), "/usr/local/bin/mercury", &env, false).unwrap();
        assert!(first.changed);
        assert!(first.rendered.contains("# Personal Codex configuration"));
        assert!(first.rendered.contains("# Keep this comment above model"));
        assert!(first.rendered.contains("# inline comment"));
        assert!(first.rendered.contains("# Existing neighboring server"));
        assert!(first
            .rendered
            .contains("z_setting = \"last-alpha-first-in-file\"\n\n# Keep this comment"));
        let z_pos = first.rendered.find("z_setting").unwrap();
        let a_pos = first.rendered.find("a_setting").unwrap();
        assert!(z_pos < a_pos, "key order should be preserved");

        // Idempotent rerun keeps everything intact.
        let second = plan_toml_merge(
            p,
            Some(&first.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);
        assert_eq!(second.rendered, first.rendered);

        // --force update preserves all unrelated comments, blank lines, and key order.
        let mut new_env = BTreeMap::new();
        new_env.insert("ZENMUX_API_KEY".into(), "sk-second".into());
        let forced =
            plan_toml_merge(p, Some(&first.rendered), "/opt/bin/mercury", &new_env, true).unwrap();
        assert!(forced.changed);
        assert!(forced.rendered.contains("# Personal Codex configuration"));
        assert!(forced.rendered.contains("# Keep this comment above model"));
        assert!(forced.rendered.contains("# inline comment"));
        assert!(forced.rendered.contains("# Existing neighboring server"));
        assert!(forced
            .rendered
            .contains("z_setting = \"last-alpha-first-in-file\"\n\n# Keep this comment"));
        assert!(
            forced.rendered.find("z_setting").unwrap() < forced.rendered.find("a_setting").unwrap()
        );
        let parsed: toml::Table = toml::from_str(&forced.rendered).unwrap();
        assert_eq!(
            parsed["mcp_servers"]["mercury"]["command"].as_str(),
            Some("/opt/bin/mercury")
        );
        assert_eq!(
            parsed["mcp_servers"]["mercury"]["env"]["ZENMUX_API_KEY"].as_str(),
            Some("sk-second")
        );
    }

    #[test]
    fn dry_run_diffs_redact_neighboring_server_envs_in_toml_and_json() {
        let toml_existing = r#"[mcp_servers.alpha]
command = "/usr/bin/alpha"
args = ["run"]
env = { INLINE_SECRET = "neighbor-inline-secret" }

[mcp_servers.beta]
command = "/usr/bin/beta"
args = ["serve"]

[mcp_servers.beta.env]
BETA_TOKEN = "neighbor-table-secret"
"#;
        let mut env = BTreeMap::new();
        env.insert("ZENMUX_API_KEY".into(), "sk-mercury-1".into());
        let p_toml = Path::new("/tmp/config.toml");

        let toml_plan =
            plan_toml_merge(p_toml, Some(toml_existing), "/bin/mercury", &env, false).unwrap();
        assert!(toml_plan.changed);
        assert!(!toml_plan.preview_diff.contains("neighbor-inline-secret"));
        assert!(!toml_plan.preview_diff.contains("neighbor-table-secret"));
        assert!(!toml_plan.preview_diff.contains("sk-mercury-1"));
        assert!(toml_plan.preview_diff.contains(REDACTED_VALUE));

        let mut env2 = BTreeMap::new();
        env2.insert("ZENMUX_API_KEY".into(), "sk-mercury-2".into());
        let toml_force = plan_toml_merge(
            p_toml,
            Some(&toml_plan.rendered),
            "/bin/mercury",
            &env2,
            true,
        )
        .unwrap();
        assert!(toml_force.changed);
        assert!(!toml_force.preview_diff.contains("neighbor-inline-secret"));
        assert!(!toml_force.preview_diff.contains("neighbor-table-secret"));
        assert!(!toml_force.preview_diff.contains("sk-mercury-1"));
        assert!(!toml_force.preview_diff.contains("sk-mercury-2"));
        assert!(toml_force.preview_diff.contains(REDACTED_PREVIOUS_VALUE));
        assert!(toml_force.preview_diff.contains(REDACTED_VALUE));

        let json_existing = r#"{
  "mcpServers": {
    "neighbor": {
      "command": "neighbor-mcp",
      "args": [],
      "env": {
        "NEIGHBOR_API_KEY": "neighbor-json-secret"
      }
    }
  }
}"#;
        let p_json = Path::new("/tmp/claude.json");
        let json_plan =
            plan_json_merge(p_json, Some(json_existing), "/bin/mercury", &env, false).unwrap();
        assert!(json_plan.changed);
        assert!(!json_plan.preview_diff.contains("neighbor-json-secret"));
        assert!(!json_plan.preview_diff.contains("sk-mercury-1"));
        assert!(json_plan.preview_diff.contains(REDACTED_VALUE));

        let json_force = plan_json_merge(
            p_json,
            Some(&json_plan.rendered),
            "/bin/mercury",
            &env2,
            true,
        )
        .unwrap();
        assert!(json_force.changed);
        assert!(!json_force.preview_diff.contains("neighbor-json-secret"));
        assert!(!json_force.preview_diff.contains("sk-mercury-1"));
        assert!(!json_force.preview_diff.contains("sk-mercury-2"));
        assert!(json_force.preview_diff.contains(REDACTED_PREVIOUS_VALUE));
        assert!(json_force.preview_diff.contains(REDACTED_VALUE));
    }

    #[test]
    fn resolve_config_path_normalizes_relative_and_absolute_paths() {
        let cwd = env::current_dir().unwrap();
        let expected = cwd.join("configs").join("custom.toml");
        let expected_str = expected.to_string_lossy().into_owned();

        assert_eq!(
            resolve_config_path(Path::new("configs/custom.toml"))
                .unwrap()
                .to_string_lossy(),
            expected_str
        );
        assert_eq!(
            resolve_config_path(Path::new("./configs/./custom.toml"))
                .unwrap()
                .to_string_lossy(),
            expected_str
        );
        assert_eq!(
            resolve_config_path(&expected).unwrap().to_string_lossy(),
            expected_str
        );
    }
}
