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
    "MERCURY_KEYS_FILE",
];

const REDACTED_VALUE: &str = "<redacted>";
const REDACTED_PREVIOUS_VALUE: &str = "<redacted (previous)>";

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum McpHost {
    Claude,
    Codex,
    Cursor,
    Vscode,
    Windsurf,
    Gemini,
    Zed,
}

impl McpHost {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
            Self::Vscode => "vscode",
            Self::Windsurf => "windsurf",
            Self::Gemini => "gemini",
            Self::Zed => "zed",
        }
    }

    /// Returns true when the target config file is user-scoped (rather than a
    /// project-scoped file that may be committed to version control).
    pub fn is_user_scoped(self, global: bool) -> bool {
        global || matches!(self, Self::Codex | Self::Windsurf)
    }

    /// Returns the JSON root object key for JSON-configured MCP hosts, or `None`
    /// for TOML-configured hosts (`Codex`).
    pub fn json_root_key(self) -> Option<&'static str> {
        match self {
            Self::Codex => None,
            Self::Vscode => Some("servers"),
            Self::Zed => Some("context_servers"),
            Self::Claude | Self::Cursor | Self::Windsurf | Self::Gemini => Some("mcpServers"),
        }
    }

    pub fn config_path(self, global: bool) -> Result<PathBuf> {
        self.config_path_with(global, |name| env::var(name).ok())
    }

    fn config_path_with<F>(self, global: bool, get_var: F) -> Result<PathBuf>
    where
        F: Fn(&str) -> Option<String>,
    {
        match self {
            Self::Codex => Ok(crate::config::home_dir_with(&get_var)
                .context("cannot locate a home directory")?
                .join(".codex")
                .join("config.toml")),
            Self::Cursor if global => Ok(crate::config::home_dir_with(&get_var)
                .context("cannot locate a home directory")?
                .join(".cursor")
                .join("mcp.json")),
            Self::Cursor => Ok(PathBuf::from(".cursor").join("mcp.json")),
            Self::Claude if global => Ok(crate::config::home_dir_with(&get_var)
                .context("cannot locate a home directory")?
                .join(".claude.json")),
            Self::Claude => Ok(PathBuf::from(".mcp.json")),
            Self::Vscode if global => bail!(
                "init --mcp vscode does not support --global (VS Code user MCP paths vary by OS; use project-scoped .vscode/mcp.json)"
            ),
            Self::Vscode => Ok(PathBuf::from(".vscode").join("mcp.json")),
            Self::Windsurf => Ok(crate::config::home_dir_with(&get_var)
                .context("cannot locate a home directory")?
                .join(".codeium")
                .join("windsurf")
                .join("mcp_config.json")),
            Self::Gemini if global => Ok(crate::config::home_dir_with(&get_var)
                .context("cannot locate a home directory")?
                .join(".gemini")
                .join("settings.json")),
            Self::Gemini => Ok(PathBuf::from(".gemini").join("settings.json")),
            Self::Zed if global => Ok(crate::config::xdg_config_dir_with(&get_var)
                .context("cannot locate a home directory")?
                .join("zed")
                .join("settings.json")),
            Self::Zed => Ok(PathBuf::from(".zed").join("settings.json")),
        }
    }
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

/// Project-scoped host files (`.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`,
/// `.gemini/settings.json`, `.zed/settings.json`) are often committed, so API keys
/// are never written there as literal values: Claude Code and Gemini CLI expand
/// `${NAME}`, Cursor and VS Code expand `${env:NAME}`, and Zed omits secret keys so
/// they are inherited from the shell environment. User-wide configs (`--global`,
/// Codex's `~/.codex/config.toml`, and Windsurf's `~/.codeium/windsurf/mcp_config.json`)
/// keep the literal values.
pub fn scope_forwarded_env(
    host: McpHost,
    global: bool,
    env_vars: BTreeMap<String, String>,
    secret_vars: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    if host.is_user_scoped(global) {
        return env_vars;
    }
    env_vars
        .into_iter()
        .filter_map(|(name, value)| {
            if !is_secret_var(&name, secret_vars) {
                return Some((name, value));
            }
            let reference = match host {
                McpHost::Cursor | McpHost::Vscode => format!("${{env:{name}}}"),
                McpHost::Claude | McpHost::Gemini => format!("${{{name}}}"),
                McpHost::Zed => return None,
                McpHost::Codex | McpHost::Windsurf => {
                    unreachable!("user-scoped hosts return early")
                }
            };
            Some((name, reference))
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

    let plan = match host.json_root_key() {
        None => plan_config_merge(
            &TomlFormat,
            &path,
            existing.as_deref(),
            &command,
            &forwarded_env,
            force,
        )?,
        Some(root_key) => plan_config_merge(
            &JsonFormat { root_key },
            &path,
            existing.as_deref(),
            &command,
            &forwarded_env,
            force,
        )?,
    };

    let written = if !dry_run && plan.changed {
        if host.is_user_scoped(global) {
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

fn redact_env_value(
    server_name: &str,
    key: &str,
    old_val: Option<&str>,
    mercury_new_env: Option<&BTreeMap<String, String>>,
) -> &'static str {
    if server_name == "mercury" {
        if let Some(new_env) = mercury_new_env {
            return redacted_replacement(old_val, new_env.get(key));
        }
    }
    REDACTED_VALUE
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

enum ExistingEntry {
    Missing,
    Matches,
    Differs,
}

trait ConfigFormat {
    type Doc: Clone + Default;

    fn parse_doc(&self, path: &Path, text: &str) -> Result<Self::Doc>;
    fn is_before_empty(&self, before: &Self::Doc, has_existing: bool) -> bool;
    fn check_entry(
        &self,
        doc: &Self::Doc,
        path: &Path,
        command: &str,
        env_vars: &BTreeMap<String, String>,
    ) -> Result<ExistingEntry>;
    fn upsert_entry(
        &self,
        doc: &mut Self::Doc,
        command: &str,
        env_vars: &BTreeMap<String, String>,
    ) -> Result<()>;
    fn redact_server_envs(
        &self,
        doc: &mut Self::Doc,
        mercury_new_env: Option<&BTreeMap<String, String>>,
    );
    fn render(&self, doc: &Self::Doc, path: &Path) -> Result<String>;
}

struct TomlFormat;

impl ConfigFormat for TomlFormat {
    type Doc = toml_edit::DocumentMut;

    fn parse_doc(&self, path: &Path, text: &str) -> Result<Self::Doc> {
        let normalized = if text.ends_with('\n') {
            std::borrow::Cow::Borrowed(text)
        } else {
            std::borrow::Cow::Owned(format!("{text}\n"))
        };
        normalized
            .parse()
            .with_context(|| format!("parsing {}", path.display()))
    }

    fn is_before_empty(&self, _before: &Self::Doc, has_existing: bool) -> bool {
        !has_existing
    }

    fn check_entry(
        &self,
        doc: &Self::Doc,
        path: &Path,
        command: &str,
        env_vars: &BTreeMap<String, String>,
    ) -> Result<ExistingEntry> {
        let desired = toml::Value::try_from(make_entry(command, env_vars))?;
        let Some(servers_item) = doc.get("mcp_servers") else {
            return Ok(ExistingEntry::Missing);
        };
        let Some(servers) = servers_item.as_table_like() else {
            bail!("{}: `mcp_servers` must be a TOML table", path.display());
        };
        Ok(match servers.get("mercury") {
            None => ExistingEntry::Missing,
            Some(item) if toml_item_to_value(item).as_ref() == Some(&desired) => {
                ExistingEntry::Matches
            }
            Some(_) => ExistingEntry::Differs,
        })
    }

    fn upsert_entry(
        &self,
        doc: &mut Self::Doc,
        command: &str,
        env_vars: &BTreeMap<String, String>,
    ) -> Result<()> {
        if !doc.contains_key("mcp_servers") {
            let mut servers = toml_edit::Table::new();
            servers.set_implicit(true);
            doc.insert("mcp_servers", toml_edit::Item::Table(servers));
        }

        let servers_item = doc
            .get_mut("mcp_servers")
            .expect("mcp_servers was just ensured");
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
        Ok(())
    }

    fn redact_server_envs(
        &self,
        doc: &mut Self::Doc,
        mercury_new_env: Option<&BTreeMap<String, String>>,
    ) {
        let Some(servers) = doc
            .get_mut("mcp_servers")
            .and_then(toml_edit::Item::as_table_like_mut)
        else {
            return;
        };
        for (server_name, server_item) in servers.iter_mut() {
            let Some(env_tbl) = server_item
                .as_table_like_mut()
                .and_then(|t| t.get_mut("env"))
                .and_then(toml_edit::Item::as_table_like_mut)
            else {
                continue;
            };
            for (k, v) in env_tbl.iter_mut() {
                let replacement =
                    redact_env_value(server_name.get(), k.get(), v.as_str(), mercury_new_env);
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

    fn render(&self, doc: &Self::Doc, _path: &Path) -> Result<String> {
        Ok(doc.to_string())
    }
}

struct JsonFormat<'a> {
    root_key: &'a str,
}

impl ConfigFormat for JsonFormat<'_> {
    type Doc = JsonMap<String, JsonValue>;

    fn parse_doc(&self, path: &Path, text: &str) -> Result<Self::Doc> {
        match serde_json::from_str::<JsonValue>(text)
            .with_context(|| format!("parsing {}", path.display()))?
        {
            JsonValue::Object(map) => Ok(map),
            _ => bail!("{}: root JSON value must be an object", path.display()),
        }
    }

    fn is_before_empty(&self, before: &Self::Doc, _has_existing: bool) -> bool {
        before.is_empty()
    }

    fn check_entry(
        &self,
        doc: &Self::Doc,
        path: &Path,
        command: &str,
        env_vars: &BTreeMap<String, String>,
    ) -> Result<ExistingEntry> {
        let desired = serde_json::to_value(make_entry(command, env_vars))?;
        let Some(servers_val) = doc.get(self.root_key) else {
            return Ok(ExistingEntry::Missing);
        };
        let Some(servers) = servers_val.as_object() else {
            bail!(
                "{}: `{}` must be a JSON object",
                path.display(),
                self.root_key
            );
        };
        Ok(match servers.get("mercury") {
            None => ExistingEntry::Missing,
            Some(cur) if *cur == desired => ExistingEntry::Matches,
            Some(_) => ExistingEntry::Differs,
        })
    }

    fn upsert_entry(
        &self,
        doc: &mut Self::Doc,
        command: &str,
        env_vars: &BTreeMap<String, String>,
    ) -> Result<()> {
        let desired = serde_json::to_value(make_entry(command, env_vars))?;
        let servers = doc
            .entry(self.root_key.to_string())
            .or_insert_with(|| JsonValue::Object(JsonMap::new()))
            .as_object_mut()
            .expect("root key was validated as a JSON object");
        servers.insert("mercury".into(), desired);
        Ok(())
    }

    fn redact_server_envs(
        &self,
        doc: &mut Self::Doc,
        mercury_new_env: Option<&BTreeMap<String, String>>,
    ) {
        let Some(servers) = doc
            .get_mut(self.root_key)
            .and_then(JsonValue::as_object_mut)
        else {
            return;
        };
        for (server_name, server_val) in servers.iter_mut() {
            let Some(env_obj) = server_val
                .as_object_mut()
                .and_then(|m| m.get_mut("env"))
                .and_then(JsonValue::as_object_mut)
            else {
                continue;
            };
            for (k, v) in env_obj.iter_mut() {
                let replacement = redact_env_value(server_name, k, v.as_str(), mercury_new_env);
                *v = JsonValue::String(replacement.into());
            }
        }
    }

    fn render(&self, doc: &Self::Doc, path: &Path) -> Result<String> {
        let mut rendered = serde_json::to_string_pretty(doc)
            .with_context(|| format!("serializing {}", path.display()))?;
        rendered.push('\n');
        Ok(rendered)
    }
}

fn plan_config_merge<F: ConfigFormat>(
    format: &F,
    path: &Path,
    existing: Option<&str>,
    command: &str,
    env_vars: &BTreeMap<String, String>,
    force: bool,
) -> Result<PlannedWrite> {
    let has_existing = existing.is_some_and(|t| !t.trim().is_empty());
    let mut doc = match existing {
        Some(text) if !text.trim().is_empty() => format.parse_doc(path, text)?,
        _ => F::Doc::default(),
    };
    let mut before = doc.clone();

    let changed = match format.check_entry(&doc, path, command, env_vars)? {
        ExistingEntry::Matches => false,
        ExistingEntry::Differs if !force => bail!(
            "{} already contains a different `mercury` MCP server entry (use --force to overwrite)",
            path.display()
        ),
        ExistingEntry::Missing | ExistingEntry::Differs => {
            format.upsert_entry(&mut doc, command, env_vars)?;
            true
        }
    };

    let rendered = format.render(&doc, path)?;
    let preview_diff = if changed {
        format.redact_server_envs(&mut before, Some(env_vars));
        let before_str = if format.is_before_empty(&before, has_existing) {
            String::new()
        } else {
            format.render(&before, path).unwrap_or_default()
        };
        format.redact_server_envs(&mut doc, None);
        let after_str = format.render(&doc, path).unwrap_or_default();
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
        let plan = plan_config_merge(
            &TomlFormat,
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

        let second = plan_config_merge(
            &TomlFormat,
            p,
            Some(&plan.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);
        assert!(second.preview_diff.is_empty());

        let err = plan_config_merge(
            &TomlFormat,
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
        let forced = plan_config_merge(
            &TomlFormat,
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
        let json = JsonFormat {
            root_key: "mcpServers",
        };
        let plan = plan_config_merge(
            &json,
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

        let second = plan_config_merge(
            &json,
            p,
            Some(&plan.rendered),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(!second.changed);

        let err = plan_config_merge(
            &json,
            p,
            Some(&plan.rendered),
            "/other/mercury",
            &env,
            false,
        )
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
                headers: BTreeMap::new(),
                auth_header: None,
                auth_prefix: None,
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
                headers: BTreeMap::new(),
                auth_header: None,
                auth_prefix: None,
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
        let plan = plan_config_merge(
            &JsonFormat {
                root_key: "mcpServers",
            },
            p,
            None,
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(plan.rendered.ends_with('\n'));
        let parsed: JsonValue = serde_json::from_str(&plan.rendered).unwrap();
        assert!(parsed["mcpServers"]["mercury"].get("env").is_none());
    }

    #[test]
    fn merge_rejects_invalid_root_and_container_types_with_exact_messages() {
        let env = BTreeMap::new();
        let json = JsonFormat {
            root_key: "mcpServers",
        };

        let json_root_err = plan_config_merge(
            &json,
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

        let json_container_err = plan_config_merge(
            &json,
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

        let toml_container_err = plan_config_merge(
            &TomlFormat,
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

        let json_plan = plan_config_merge(
            &JsonFormat {
                root_key: "mcpServers",
            },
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

        let toml_plan = plan_config_merge(
            &TomlFormat,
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
        let first = plan_config_merge(
            &TomlFormat,
            p,
            Some(existing),
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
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
        let second = plan_config_merge(
            &TomlFormat,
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
        let forced = plan_config_merge(
            &TomlFormat,
            p,
            Some(&first.rendered),
            "/opt/bin/mercury",
            &new_env,
            true,
        )
        .unwrap();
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

        let toml_plan = plan_config_merge(
            &TomlFormat,
            p_toml,
            Some(toml_existing),
            "/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(toml_plan.changed);
        assert!(!toml_plan.preview_diff.contains("neighbor-inline-secret"));
        assert!(!toml_plan.preview_diff.contains("neighbor-table-secret"));
        assert!(!toml_plan.preview_diff.contains("sk-mercury-1"));
        assert!(toml_plan.preview_diff.contains(REDACTED_VALUE));

        let mut env2 = BTreeMap::new();
        env2.insert("ZENMUX_API_KEY".into(), "sk-mercury-2".into());
        let toml_force = plan_config_merge(
            &TomlFormat,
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
        let json = JsonFormat {
            root_key: "mcpServers",
        };
        let json_plan = plan_config_merge(
            &json,
            p_json,
            Some(json_existing),
            "/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(json_plan.changed);
        assert!(!json_plan.preview_diff.contains("neighbor-json-secret"));
        assert!(!json_plan.preview_diff.contains("sk-mercury-1"));
        assert!(json_plan.preview_diff.contains(REDACTED_VALUE));

        let json_force = plan_config_merge(
            &json,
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

    #[test]
    fn config_paths_for_all_hosts_and_xdg_fallback() {
        let env_with_xdg = |name: &str| match name {
            "HOME" => Some("/home/tester".to_string()),
            "XDG_CONFIG_HOME" => Some("/custom/xdg".to_string()),
            _ => None,
        };
        let env_without_xdg = |name: &str| match name {
            "HOME" => Some("/home/tester".to_string()),
            _ => None,
        };

        assert_eq!(
            McpHost::Vscode
                .config_path_with(false, env_with_xdg)
                .unwrap(),
            PathBuf::from(".vscode/mcp.json")
        );
        let vscode_global_err = McpHost::Vscode
            .config_path_with(true, env_with_xdg)
            .unwrap_err();
        assert!(vscode_global_err.to_string().contains("--global"));

        assert_eq!(
            McpHost::Windsurf
                .config_path_with(false, env_with_xdg)
                .unwrap(),
            PathBuf::from("/home/tester/.codeium/windsurf/mcp_config.json")
        );
        assert_eq!(
            McpHost::Windsurf
                .config_path_with(true, env_with_xdg)
                .unwrap(),
            PathBuf::from("/home/tester/.codeium/windsurf/mcp_config.json")
        );

        assert_eq!(
            McpHost::Gemini
                .config_path_with(false, env_with_xdg)
                .unwrap(),
            PathBuf::from(".gemini/settings.json")
        );
        assert_eq!(
            McpHost::Gemini
                .config_path_with(true, env_with_xdg)
                .unwrap(),
            PathBuf::from("/home/tester/.gemini/settings.json")
        );

        assert_eq!(
            McpHost::Zed.config_path_with(false, env_with_xdg).unwrap(),
            PathBuf::from(".zed/settings.json")
        );
        assert_eq!(
            McpHost::Zed.config_path_with(true, env_with_xdg).unwrap(),
            PathBuf::from("/custom/xdg/zed/settings.json")
        );
        assert_eq!(
            McpHost::Zed
                .config_path_with(true, env_without_xdg)
                .unwrap(),
            PathBuf::from("/home/tester/.config/zed/settings.json")
        );

        let env_with_blank_xdg = |name: &str| match name {
            "HOME" => Some("  /home/tester  ".to_string()),
            "XDG_CONFIG_HOME" => Some("   \t\n ".to_string()),
            _ => None,
        };
        assert_eq!(
            McpHost::Zed
                .config_path_with(true, env_with_blank_xdg)
                .unwrap(),
            PathBuf::from("/home/tester/.config/zed/settings.json")
        );

        let missing_home_err = McpHost::Zed
            .config_path_with(true, |_| None)
            .unwrap_err()
            .to_string();
        assert!(
            missing_home_err.contains("cannot locate a home directory"),
            "unexpected error: {missing_home_err}"
        );
    }

    #[test]
    fn scope_forwarded_env_for_vscode_windsurf_gemini_and_zed() {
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

        let vscode = scope_forwarded_env(McpHost::Vscode, false, env.clone(), &secret_vars);
        assert_eq!(vscode["OPENROUTER_API_KEY"], "${env:OPENROUTER_API_KEY}");
        assert_eq!(vscode["CORP_AUTH_TOKEN"], "${env:CORP_AUTH_TOKEN}");
        assert_eq!(vscode["MERCURY_LOCAL_URL"], "http://127.0.0.1:30000/v1");
        assert_eq!(vscode["MERCURY_PROVIDER"], "custom");

        let gemini = scope_forwarded_env(McpHost::Gemini, false, env.clone(), &secret_vars);
        assert_eq!(gemini["OPENROUTER_API_KEY"], "${OPENROUTER_API_KEY}");
        assert_eq!(gemini["CORP_AUTH_TOKEN"], "${CORP_AUTH_TOKEN}");
        assert_eq!(gemini["MERCURY_PROVIDER"], "custom");

        let zed = scope_forwarded_env(McpHost::Zed, false, env.clone(), &secret_vars);
        assert!(!zed.contains_key("OPENROUTER_API_KEY"));
        assert!(!zed.contains_key("CORP_AUTH_TOKEN"));
        assert_eq!(zed["MERCURY_LOCAL_URL"], "http://127.0.0.1:30000/v1");
        assert_eq!(zed["MERCURY_PROVIDER"], "custom");

        for (host, global) in [
            (McpHost::Windsurf, false),
            (McpHost::Windsurf, true),
            (McpHost::Gemini, true),
            (McpHost::Zed, true),
        ] {
            let scoped = scope_forwarded_env(host, global, env.clone(), &secret_vars);
            assert_eq!(scoped["OPENROUTER_API_KEY"], "or-secret");
            assert_eq!(scoped["CORP_AUTH_TOKEN"], "corp-token-secret");
        }
    }

    #[test]
    fn json_merge_supports_servers_and_context_servers_root_keys() {
        for (root_key, path_str) in [
            ("servers", "/tmp/.vscode/mcp.json"),
            ("context_servers", "/tmp/.zed/settings.json"),
        ] {
            let existing = format!(
                r#"{{
  "editor.fontSize": 14,
  "{root_key}": {{
    "neighbor": {{
      "command": "neighbor-mcp",
      "args": [],
      "env": {{
        "NEIGHBOR_KEY": "neighbor-secret-value"
      }}
    }}
  }}
}}"#
            );
            let mut env = BTreeMap::new();
            env.insert("OPENROUTER_API_KEY".into(), "or-secret-1".into());
            let p = Path::new(path_str);
            let json = JsonFormat { root_key };

            let plan = plan_config_merge(
                &json,
                p,
                Some(&existing),
                "/usr/local/bin/mercury",
                &env,
                false,
            )
            .unwrap();
            assert!(plan.changed);
            assert!(!plan.preview_diff.contains("neighbor-secret-value"));
            assert!(!plan.preview_diff.contains("or-secret-1"));
            assert!(plan.preview_diff.contains(REDACTED_VALUE));

            let parsed: JsonValue = serde_json::from_str(&plan.rendered).unwrap();
            assert_eq!(parsed["editor.fontSize"], 14);
            assert_eq!(parsed[root_key]["neighbor"]["command"], "neighbor-mcp");
            assert_eq!(
                parsed[root_key]["mercury"]["command"],
                "/usr/local/bin/mercury"
            );
            assert_eq!(
                parsed[root_key]["mercury"]["args"],
                serde_json::json!(["mcp"])
            );
            assert_eq!(
                parsed[root_key]["mercury"]["env"]["OPENROUTER_API_KEY"],
                "or-secret-1"
            );

            // Idempotent rerun.
            let second = plan_config_merge(
                &json,
                p,
                Some(&plan.rendered),
                "/usr/local/bin/mercury",
                &env,
                false,
            )
            .unwrap();
            assert!(!second.changed);

            // Conflict without --force.
            let err = plan_config_merge(
                &json,
                p,
                Some(&plan.rendered),
                "/opt/bin/mercury",
                &env,
                false,
            )
            .err()
            .expect("expected conflict error");
            assert!(err.to_string().contains("--force"));

            // Overwrite with --force redacts both previous and new secrets.
            let mut env2 = BTreeMap::new();
            env2.insert("OPENROUTER_API_KEY".into(), "or-secret-2".into());
            let forced = plan_config_merge(
                &json,
                p,
                Some(&plan.rendered),
                "/opt/bin/mercury",
                &env2,
                true,
            )
            .unwrap();
            assert!(forced.changed);
            assert!(!forced.preview_diff.contains("neighbor-secret-value"));
            assert!(!forced.preview_diff.contains("or-secret-1"));
            assert!(!forced.preview_diff.contains("or-secret-2"));
            assert!(forced.preview_diff.contains(REDACTED_PREVIOUS_VALUE));
            assert!(forced.preview_diff.contains(REDACTED_VALUE));
        }
    }

    #[test]
    fn mcp_setup_preview_diffs_normalize_absolute_paths_without_double_slashes() {
        let env = BTreeMap::new();
        let toml_plan = plan_config_merge(
            &TomlFormat,
            Path::new("/tmp/codex/config.toml"),
            None,
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(
            toml_plan
                .preview_diff
                .starts_with("--- a/tmp/codex/config.toml\n+++ b/tmp/codex/config.toml\n"),
            "unexpected TOML diff header:\n{}",
            toml_plan.preview_diff
        );
        assert!(!toml_plan.preview_diff.contains("a//"));
        assert!(!toml_plan.preview_diff.contains("b//"));

        let json_plan = plan_config_merge(
            &JsonFormat {
                root_key: "mcpServers",
            },
            Path::new("/tmp/cursor/mcp.json"),
            None,
            "/usr/local/bin/mercury",
            &env,
            false,
        )
        .unwrap();
        assert!(
            json_plan
                .preview_diff
                .starts_with("--- a/tmp/cursor/mcp.json\n+++ b/tmp/cursor/mcp.json\n"),
            "unexpected JSON diff header:\n{}",
            json_plan.preview_diff
        );
        assert!(!json_plan.preview_diff.contains("a//"));
        assert!(!json_plan.preview_diff.contains("b//"));
    }

    #[test]
    fn collect_and_scope_forwarded_env_preserves_mercury_keys_file() {
        let cfg = Config::from_file(crate::config::ConfigFile::default(), vec![]).unwrap();
        let raw = collect_forwarded_env_with(&cfg, |name| match name {
            "MERCURY_KEYS_FILE" => Some("/custom/path/keys.json".into()),
            _ => None,
        });
        assert_eq!(
            raw.get("MERCURY_KEYS_FILE").map(String::as_str),
            Some("/custom/path/keys.json")
        );

        let secrets = configured_secret_env_vars(&cfg);
        for host in [
            McpHost::Claude,
            McpHost::Codex,
            McpHost::Cursor,
            McpHost::Vscode,
            McpHost::Windsurf,
            McpHost::Gemini,
            McpHost::Zed,
        ] {
            let scoped = scope_forwarded_env(host, false, raw.clone(), &secrets);
            assert_eq!(
                scoped.get("MERCURY_KEYS_FILE").map(String::as_str),
                Some("/custom/path/keys.json"),
                "host {:?} should preserve MERCURY_KEYS_FILE as a literal path",
                host
            );
        }
    }
}
