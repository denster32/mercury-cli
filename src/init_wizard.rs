//! Zero-dependency interactive setup wizard for `mercury init`.
//!
//! Uses only `std::io::{BufRead, Write}` so it adds no external crates and can
//! be unit-tested with injected streams and environment lookups.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::future::Future;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

use crate::config::{self, Config, ConfigFile, Provider};
use crate::keys::{self, KeySource};
use crate::ops::{self, ShutdownRx};

/// Result of a completed interactive `mercury init` session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WizardResult {
    /// Rendered, validated TOML ready to write to disk.
    pub toml: String,
    /// Chosen provider table name (e.g. `local`, `zenmux`, `openrouter`, or a custom name).
    pub provider_name: String,
    /// Environment variable name for the API key, if any (never a literal secret).
    pub api_key_env: Option<String>,
    /// Whether `api_key_env` is set in the environment or `keys.json` (including keys saved during the wizard).
    pub api_key_is_set: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresetChoice {
    Local,
    Zenmux,
    OpenRouter,
    Custom,
}

impl PresetChoice {
    fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Zenmux => "zenmux",
            Self::OpenRouter => "openrouter",
            Self::Custom => "custom",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "local" => Some(Self::Local),
            "2" | "zenmux" => Some(Self::Zenmux),
            "3" | "openrouter" => Some(Self::OpenRouter),
            "4" | "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Run the interactive init wizard against real process environment variables and `keys.json`.
pub async fn run_wizard(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    shutdown: Option<ShutdownRx>,
) -> Result<WizardResult> {
    let presets = config::presets();
    run_wizard_inner(
        reader,
        writer,
        &presets,
        shutdown,
        |name| env::var(name).ok().filter(|v| !v.trim().is_empty()),
        keys::lookup_key,
        |key_name, rx| async move { keys::read_secret_tty(&key_name, rx).await },
        |key_name, secret| async move { save_key_to_default_store(&key_name, &secret).await },
    )
    .await
}

/// Run the interactive init wizard with injected presets and environment lookup.
pub async fn run_wizard_with_env<F>(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    presets: &BTreeMap<String, Provider>,
    shutdown: Option<ShutdownRx>,
    env_var: F,
) -> Result<WizardResult>
where
    F: Fn(&str) -> Option<String>,
{
    run_wizard_inner(
        reader,
        writer,
        presets,
        shutdown,
        env_var,
        |_| None,
        |key_name, rx| async move { keys::read_secret_tty(&key_name, rx).await },
        |key_name, secret| async move { save_key_to_default_store(&key_name, &secret).await },
    )
    .await
}

/// Run the interactive init wizard with injected presets, environment lookup, and key-store lookup.
pub async fn run_wizard_with_sources<F, G>(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    presets: &BTreeMap<String, Provider>,
    shutdown: Option<ShutdownRx>,
    env_var: F,
    key_store: G,
) -> Result<WizardResult>
where
    F: Fn(&str) -> Option<String>,
    G: Fn(&str) -> Option<String>,
{
    run_wizard_inner(
        reader,
        writer,
        presets,
        shutdown,
        env_var,
        key_store,
        |key_name, rx| async move { keys::read_secret_tty(&key_name, rx).await },
        |key_name, secret| async move { save_key_to_default_store(&key_name, &secret).await },
    )
    .await
}

/// Run the interactive init wizard with injected presets, key lookup, hidden secret reader,
/// and persistent key saver.
pub async fn run_wizard_with_key_store<F, RS, RSFut, SK, SKFut>(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    presets: &BTreeMap<String, Provider>,
    shutdown: Option<ShutdownRx>,
    env_var: F,
    read_secret: RS,
    save_key: SK,
) -> Result<WizardResult>
where
    F: Fn(&str) -> Option<String>,
    RS: FnMut(String, Option<ShutdownRx>) -> RSFut,
    RSFut: Future<Output = Result<String>>,
    SK: FnMut(String, String) -> SKFut,
    SKFut: Future<Output = Result<()>>,
{
    run_wizard_inner(
        reader,
        writer,
        presets,
        shutdown,
        env_var,
        |_| None,
        read_secret,
        save_key,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_wizard_inner<F, G, RS, RSFut, SK, SKFut>(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    presets: &BTreeMap<String, Provider>,
    mut shutdown: Option<ShutdownRx>,
    env_var: F,
    key_store: G,
    mut read_secret: RS,
    mut save_key: SK,
) -> Result<WizardResult>
where
    F: Fn(&str) -> Option<String>,
    G: Fn(&str) -> Option<String>,
    RS: FnMut(String, Option<ShutdownRx>) -> RSFut,
    RSFut: Future<Output = Result<String>>,
    SK: FnMut(String, String) -> SKFut,
    SKFut: Future<Output = Result<()>>,
{
    let lookup_key_source = |name: &str| -> Option<KeySource> {
        if env_var(name).is_some_and(|v| !v.trim().is_empty()) {
            Some(KeySource::Env)
        } else if key_store(name).is_some_and(|v| !v.trim().is_empty()) {
            Some(KeySource::Store)
        } else {
            None
        }
    };
    let local_set = env_var("MERCURY_LOCAL_URL").is_some_and(|v| !v.trim().is_empty());
    let zenmux_source = lookup_key_source("ZENMUX_API_KEY");
    let openrouter_source = lookup_key_source("OPENROUTER_API_KEY");
    let default_choice = if local_set {
        PresetChoice::Local
    } else if zenmux_source.is_some() {
        PresetChoice::Zenmux
    } else if openrouter_source.is_some() {
        PresetChoice::OpenRouter
    } else {
        PresetChoice::Zenmux
    };
    let local_status = if local_set { "set" } else { "unset" };
    let key_status = |src: Option<KeySource>| match src {
        Some(KeySource::Env) => "set via env",
        Some(KeySource::Store) => "set via keys.json",
        None => "unset",
    };

    writeln!(
        writer,
        "Mercury interactive setup\n\
         Choose a provider preset:\n\
           1. local       Local OpenAI-compatible / SGLang server (MERCURY_LOCAL_URL: {})\n\
           2. zenmux      Hosted LLaDA 2.1 diffusion LLM          (ZENMUX_API_KEY: {})\n\
           3. openrouter  Fast autoregressive fallback            (OPENROUTER_API_KEY: {})\n\
           4. custom      Any OpenAI-compatible /v1 endpoint",
        local_status,
        key_status(zenmux_source),
        key_status(openrouter_source),
    )?;

    let choice = prompt_loop(
        reader,
        writer,
        &mut shutdown,
        &format!("Provider [{}]: ", default_choice.as_str()),
        |input| {
            if input.is_empty() {
                Ok(default_choice)
            } else {
                PresetChoice::parse(input).ok_or_else(|| {
                    format!(
                        "Invalid choice `{input}`. Enter 1-4 or one of: local, zenmux, openrouter, custom."
                    )
                })
            }
        },
    )
    .await?;

    let preset = presets.get(choice.as_str());
    let provider_name = match choice {
        PresetChoice::Custom => prompt_loop(
            reader,
            writer,
            &mut shutdown,
            "Provider name [custom]: ",
            |input| {
                let name = if input.is_empty() { "custom" } else { input };
                if is_valid_provider_name(name) {
                    Ok(name.to_string())
                } else {
                    Err(format!(
                        "Invalid provider name `{name}`. Use letters, digits, `_`, or `-` (and not `auto`)."
                    ))
                }
            },
        )
        .await?,
        _ => choice.as_str().to_string(),
    };

    let default_url = preset.map(|p| p.base_url.as_str());
    let url_label = match default_url {
        Some(d) => format!("Base URL [{d}]: "),
        None => "Base URL (e.g. https://api.example.com/v1): ".to_string(),
    };
    let base_url = prompt_loop(reader, writer, &mut shutdown, &url_label, |input| {
        let val = if input.is_empty() {
            default_url.unwrap_or("")
        } else {
            input
        };
        if val.starts_with("http://") || val.starts_with("https://") {
            Ok(val.to_string())
        } else {
            Err(format!(
                "Invalid base_url `{val}`: must start with `http://` or `https://`."
            ))
        }
    })
    .await?;

    let default_model = preset.map(|p| p.model.as_str());
    let model_label = match default_model {
        Some(d) => format!("Model [{d}]: "),
        None => "Model: ".to_string(),
    };
    let model = prompt_loop(reader, writer, &mut shutdown, &model_label, |input| {
        let val = if input.is_empty() {
            default_model.unwrap_or("")
        } else {
            input
        };
        if !val.is_empty() {
            Ok(val.to_string())
        } else {
            Err("Model cannot be empty.".to_string())
        }
    })
    .await?;

    let default_key_env = preset.and_then(|p| p.api_key_env.as_deref());
    let key_label = match default_key_env {
        Some(d) => format!("API key env var [{d}] (type `none` for no auth): "),
        None => "API key env var [none]: ".to_string(),
    };
    let api_key_env = prompt_loop(reader, writer, &mut shutdown, &key_label, |input| {
        if input.is_empty() {
            Ok(default_key_env.map(str::to_string))
        } else if matches!(input.to_ascii_lowercase().as_str(), "none" | "-") {
            Ok(None)
        } else if is_valid_env_var_name(input) {
            Ok(Some(input.to_string()))
        } else {
            Err(format!(
                "Invalid env var name `{input}`. Enter an environment variable name (e.g. ZENMUX_API_KEY), not a raw API key."
            ))
        }
    })
    .await?;

    let diffusion = match choice {
        PresetChoice::Local | PresetChoice::Custom => {
            prompt_bool(
                reader,
                writer,
                &mut shutdown,
                "Is this a diffusion model?",
                config::looks_like_diffusion(&model),
            )
            .await?
        }
        PresetChoice::Zenmux | PresetChoice::OpenRouter => {
            preset.map(|p| p.diffusion).unwrap_or(false)
        }
    };

    let set_as_default = prompt_bool(
        reader,
        writer,
        &mut shutdown,
        &format!("Set `{provider_name}` as default provider? (n keeps \"auto\" fallback)"),
        true,
    )
    .await?;

    let clear_preset_key = default_key_env.is_some() && api_key_env.is_none();
    let toml = render_config(
        &provider_name,
        &base_url,
        &model,
        api_key_env.as_deref(),
        clear_preset_key,
        diffusion,
        set_as_default,
        choice == PresetChoice::Custom,
    );

    let parsed: ConfigFile = toml::from_str(&toml).context("generated config is not valid TOML")?;
    Config::from_file(parsed, vec![]).context("generated config failed validation")?;

    let mut api_key_is_set = api_key_env
        .as_deref()
        .is_some_and(|name| lookup_key_source(name).is_some());

    if let Some(env_name) = api_key_env.as_deref() {
        if !api_key_is_set
            && prompt_bool(
                reader,
                writer,
                &mut shutdown,
                &format!("Save `{env_name}` to `keys.json` now?"),
                false,
            )
            .await?
        {
            if let Some(sig) = ops::shutdown_signal(shutdown.as_ref()) {
                bail!("interrupted by {}", ops::signal_label(sig));
            }
            let raw = read_secret(env_name.to_string(), shutdown.clone()).await?;
            let secret = keys::validate_secret_input(&raw)?;
            save_key(env_name.to_string(), secret).await?;
            api_key_is_set = true;
            writeln!(writer, "Saved `{env_name}` to `keys.json`.")?;
        }
    }

    Ok(WizardResult {
        toml,
        provider_name,
        api_key_env,
        api_key_is_set,
    })
}

#[cfg(test)]
fn lookup_env_or_keys(
    name: &str,
    env_var: impl Fn(&str) -> Option<String>,
    store_lookup: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    if let Some(val) = env_var(name) {
        return Some(val);
    }
    if name == "MERCURY_LOCAL_URL" {
        return None;
    }
    store_lookup(name)
}

async fn save_key_to_path(path: &Path, key_name: &str, secret: &str) -> Result<()> {
    let mut stored = keys::load_keys(path)?;
    stored.insert(key_name.to_string(), secret.to_string());
    keys::save_keys(path, &stored).await
}

async fn save_key_to_default_store(key_name: &str, secret: &str) -> Result<()> {
    let path = keys::default_keys_path()
        .context("cannot resolve key store path (set MERCURY_KEYS_FILE or HOME)")?;
    save_key_to_path(&path, key_name, secret).await
}

/// Format the post-write next-steps guidance for interactive `mercury init`.
pub fn format_next_steps(path: &Path, result: &WizardResult) -> String {
    let mut out = format!("wrote {}\n", path.display());
    match result.api_key_env.as_deref() {
        Some(env_name) if !result.api_key_is_set => {
            let _ = write!(
                out,
                "\nNext steps:\n  1. Save your API key:\n     mercury keys set {}\n     export {env_name}=...  # or set via environment variable for temporary/headless sessions\n  2. Run `mercury doctor` to verify your setup.\n",
                result.provider_name
            );
        }
        _ => out.push_str("\nNext steps:\n  Run `mercury doctor` to verify your setup.\n"),
    }
    out
}

async fn prompt_loop<T>(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    shutdown: &mut Option<ShutdownRx>,
    label: &str,
    mut parse: impl FnMut(&str) -> std::result::Result<T, String>,
) -> Result<T> {
    loop {
        if let Some(sig) = ops::shutdown_signal(shutdown.as_ref()) {
            bail!("interrupted by {}", ops::signal_label(sig));
        }
        write!(writer, "{label}")?;
        writer.flush()?;
        let mut line = String::new();
        let n = tokio::select! {
            biased;
            sig = ops::wait_for_shutdown(shutdown) => {
                bail!("interrupted by {}", ops::signal_label(sig));
            }
            res = reader.read_line(&mut line) => res?,
        };
        if n == 0 {
            bail!("init cancelled");
        }
        match parse(line.trim()) {
            Ok(val) => return Ok(val),
            Err(msg) => writeln!(writer, "{msg}")?,
        }
    }
}

async fn prompt_bool(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    shutdown: &mut Option<ShutdownRx>,
    question: &str,
    default: bool,
) -> Result<bool> {
    let hint = if default { "Y/n" } else { "y/N" };
    prompt_loop(
        reader,
        writer,
        shutdown,
        &format!("{question} [{hint}]: "),
        |input| match input.to_ascii_lowercase().as_str() {
            "" => Ok(default),
            "y" | "yes" | "true" => Ok(true),
            "n" | "no" | "false" => Ok(false),
            _ => Err("Please answer `y` or `n`.".to_string()),
        },
    )
    .await
}

fn is_valid_provider_name(name: &str) -> bool {
    !name.is_empty()
        && !name.eq_ignore_ascii_case("auto")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_valid_env_var_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

#[allow(clippy::too_many_arguments)]
fn render_config(
    provider_name: &str,
    base_url: &str,
    model: &str,
    api_key_env: Option<&str>,
    clear_preset_key: bool,
    diffusion: bool,
    set_as_default: bool,
    is_custom: bool,
) -> String {
    let default_val = if set_as_default {
        provider_name
    } else {
        "auto"
    };
    let mut out = String::from(
        "# Mercury config. Generated by `mercury init`.\n\
         # Every provider is an OpenAI-compatible /chat/completions endpoint; API keys live in `mercury keys` (keys.json) or env vars.\n\n",
    );
    let _ = writeln!(out, "default = {}", toml_str(default_val));
    if !set_as_default && is_custom && !matches!(provider_name, "local" | "zenmux" | "openrouter") {
        let _ = writeln!(
            out,
            "fallback = [{}, \"local\", \"zenmux\", \"openrouter\"]",
            toml_str(provider_name)
        );
    }
    let _ = writeln!(
        out,
        "concurrency = 8\n\n[providers.{provider_name}]\nbase_url = {}\nmodel = {}",
        toml_str(base_url),
        toml_str(model)
    );
    if let Some(env_name) = api_key_env {
        let _ = writeln!(out, "api_key_env = {}", toml_str(env_name));
    } else if clear_preset_key {
        out.push_str("api_key_env = \"\"\n");
    }
    let _ = writeln!(out, "diffusion = {diffusion}");
    out
}

fn toml_str(s: &str) -> String {
    toml::Value::String(s.to_string()).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn test_presets() -> BTreeMap<String, Provider> {
        let mut map = BTreeMap::new();
        map.insert(
            "local".to_string(),
            Provider {
                base_url: "http://127.0.0.1:30000/v1".to_string(),
                model: "inclusionAI/LLaDA2.1-mini".to_string(),
                api_key_env: None,
                diffusion: true,
                price_in_per_mtok: Some(0.0),
                price_out_per_mtok: Some(0.0),
                extra: BTreeMap::new(),
                profiles: BTreeMap::new(),
                timeout_secs: Some(300),
                request_usage_cost: false,
                headers: BTreeMap::new(),
                auth_header: None,
                auth_prefix: None,
            },
        );
        map.insert(
            "zenmux".to_string(),
            Provider {
                base_url: "https://zenmux.ai/api/v1".to_string(),
                model: "inclusionai/llada2.1-flash".to_string(),
                api_key_env: Some("ZENMUX_API_KEY".to_string()),
                diffusion: true,
                price_in_per_mtok: Some(0.28),
                price_out_per_mtok: Some(2.85),
                extra: BTreeMap::new(),
                profiles: BTreeMap::new(),
                timeout_secs: None,
                request_usage_cost: false,
                headers: BTreeMap::new(),
                auth_header: None,
                auth_prefix: None,
            },
        );
        map.insert(
            "openrouter".to_string(),
            Provider {
                base_url: "https://openrouter.ai/api/v1".to_string(),
                model: "deepseek/deepseek-v4-flash".to_string(),
                api_key_env: Some("OPENROUTER_API_KEY".to_string()),
                diffusion: false,
                price_in_per_mtok: Some(0.09),
                price_out_per_mtok: Some(0.18),
                extra: BTreeMap::new(),
                profiles: BTreeMap::new(),
                timeout_secs: None,
                request_usage_cost: true,
                headers: BTreeMap::new(),
                auth_header: None,
                auth_prefix: None,
            },
        );
        map
    }

    #[tokio::test]
    async fn enter_accepts_default_zenmux_preset_when_no_env_set() {
        let input = "\n\n\n\n\n\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), None, |_| None)
            .await
            .unwrap();

        assert_eq!(res.provider_name, "zenmux");
        assert_eq!(res.api_key_env.as_deref(), Some("ZENMUX_API_KEY"));
        assert!(!res.api_key_is_set);
        assert!(res.toml.contains("default = \"zenmux\""));
        assert!(res.toml.contains("[providers.zenmux]"));
        assert!(res.toml.contains("api_key_env = \"ZENMUX_API_KEY\""));
        assert!(res.toml.contains("diffusion = true"));

        let parsed: ConfigFile = toml::from_str(&res.toml).unwrap();
        let cfg = Config::from_file(parsed, vec![]).unwrap();
        assert_eq!(cfg.default, "zenmux");
        assert_eq!(cfg.providers["zenmux"].model, "inclusionai/llada2.1-flash");

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        assert!(steps.starts_with("wrote .mercury.toml\n"));
        let keys_set_idx = steps
            .find("mercury keys set zenmux")
            .expect("expected mercury keys set recommendation");
        let export_idx = steps
            .find("export ZENMUX_API_KEY=...")
            .expect("expected secondary export option");
        assert!(
            keys_set_idx < export_idx,
            "expected `mercury keys set` before `export`: {steps}"
        );
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn env_detection_selects_ready_preset_and_omits_export_reminder() {
        let input = "\n\n\n\n\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), None, |k| {
            (k == "OPENROUTER_API_KEY").then(|| "sk-test".to_string())
        })
        .await
        .unwrap();

        let prompt_output = String::from_utf8(writer).unwrap();
        assert!(prompt_output.contains("OPENROUTER_API_KEY: set"));
        assert!(prompt_output.contains("ZENMUX_API_KEY: unset"));
        assert_eq!(res.provider_name, "openrouter");
        assert!(res.api_key_is_set);

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        assert!(!steps.contains("mercury keys set"));
        assert!(!steps.contains("export OPENROUTER_API_KEY"));
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn local_preset_prompts_for_diffusion_and_accepts_auto_fallback() {
        let input = "1\n\nqwen3-coder\n\n\nn\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), None, |_| None)
            .await
            .unwrap();

        assert_eq!(res.provider_name, "local");
        assert_eq!(res.api_key_env, None);
        assert!(res.toml.contains("default = \"auto\""));
        assert!(res.toml.contains("[providers.local]"));
        assert!(res.toml.contains("model = \"qwen3-coder\""));
        assert!(res.toml.contains("diffusion = false"));
        assert!(!res.toml.contains("api_key_env"));

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        assert!(!steps.contains("export "));
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn custom_provider_reprompts_on_invalid_inputs_and_rejects_raw_api_key() {
        let input = concat!(
            "bogus\n",
            "4\n",
            "auto\n",
            "my-llm\n",
            "api.example.com/v1\n",
            "https://api.example.com/v1\n",
            "\n",
            "my-diffusion-v1\n",
            "sk-secret-123\n",
            "MY_LLM_KEY\n",
            "y\n",
            "n\n",
            "n\n",
        );
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), None, |_| None)
            .await
            .unwrap();

        let prompt_output = String::from_utf8(writer).unwrap();
        assert!(prompt_output.contains("Invalid choice `bogus`"));
        assert!(prompt_output.contains("Invalid provider name `auto`"));
        assert!(prompt_output.contains("must start with `http://` or `https://`"));
        assert!(prompt_output.contains("Model cannot be empty."));
        assert!(prompt_output.contains("not a raw API key"));

        assert_eq!(res.provider_name, "my-llm");
        assert_eq!(res.api_key_env.as_deref(), Some("MY_LLM_KEY"));
        assert!(!res.toml.contains("sk-secret-123"));
        assert!(res.toml.contains("default = \"auto\""));
        assert!(res
            .toml
            .contains("fallback = [\"my-llm\", \"local\", \"zenmux\", \"openrouter\"]"));
        assert!(res.toml.contains("[providers.my-llm]"));
        assert!(res.toml.contains("diffusion = true"));

        let parsed: ConfigFile = toml::from_str(&res.toml).unwrap();
        let cfg = Config::from_file(parsed, vec![]).unwrap();
        assert_eq!(cfg.default, "auto");
        assert_eq!(cfg.fallback[0], "my-llm");
        assert_eq!(
            cfg.providers["my-llm"].api_key_env.as_deref(),
            Some("MY_LLM_KEY")
        );
    }

    #[tokio::test]
    async fn eof_cancels_wizard_cleanly() {
        let input = "2\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let err = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), None, |_| None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("init cancelled"));
    }

    #[tokio::test]
    async fn clearing_preset_api_key_env_writes_empty_override() {
        let input = "2\n\n\nnone\n\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), None, |_| None)
            .await
            .unwrap();

        assert_eq!(res.api_key_env, None);
        assert!(res.toml.contains("api_key_env = \"\""));
        let parsed: ConfigFile = toml::from_str(&res.toml).unwrap();
        let cfg = Config::from_file(parsed, vec![]).unwrap();
        assert_eq!(cfg.providers["zenmux"].api_key_env, None);
    }

    #[tokio::test]
    async fn shutdown_cancels_pending_wizard_prompt() {
        let (_writer_end, reader_end) = tokio::io::duplex(64);
        let mut reader = tokio::io::BufReader::new(reader_end);
        let mut writer = Vec::new();
        let (tx, rx) = tokio::sync::watch::channel(None);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            let _ = tx.send(Some(130));
        });
        let err = run_wizard_with_env(&mut reader, &mut writer, &test_presets(), Some(rx), |_| {
            None
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("interrupted by SIGINT"));
    }

    #[tokio::test]
    async fn key_store_marks_preset_ready_drives_default_and_suppresses_unset_next_steps() {
        let input = "\n\n\n\n\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_sources(
            &mut reader,
            &mut writer,
            &test_presets(),
            None,
            |_| None,
            |k| (k == "OPENROUTER_API_KEY").then(|| "sk-stored-key".to_string()),
        )
        .await
        .unwrap();

        let prompt_output = String::from_utf8(writer).unwrap();
        assert!(prompt_output.contains("OPENROUTER_API_KEY: set via keys.json"));
        assert!(prompt_output.contains("ZENMUX_API_KEY: unset"));
        assert_eq!(res.provider_name, "openrouter");
        assert!(res.api_key_is_set);
        assert!(res.toml.contains("mercury keys"));

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        assert!(!steps.contains("mercury keys set"));
        assert!(!steps.contains("export OPENROUTER_API_KEY"));
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn env_takes_precedence_over_key_store_and_unset_next_steps_suggest_keys_set() {
        let input = "\n\n\n\n\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_sources(
            &mut reader,
            &mut writer,
            &test_presets(),
            None,
            |k| (k == "ZENMUX_API_KEY").then(|| "sk-env-key".to_string()),
            |k| {
                matches!(k, "ZENMUX_API_KEY" | "OPENROUTER_API_KEY")
                    .then(|| "sk-stored-key".to_string())
            },
        )
        .await
        .unwrap();

        let prompt_output = String::from_utf8(writer).unwrap();
        assert!(prompt_output.contains("ZENMUX_API_KEY: set via env"));
        assert!(prompt_output.contains("OPENROUTER_API_KEY: set via keys.json"));
        assert_eq!(res.provider_name, "zenmux");
        assert!(res.api_key_is_set);

        let unset = WizardResult {
            toml: res.toml,
            provider_name: "zenmux".into(),
            api_key_env: Some("ZENMUX_API_KEY".into()),
            api_key_is_set: false,
        };
        let steps = format_next_steps(Path::new(".mercury.toml"), &unset);
        let keys_pos = steps
            .find("mercury keys set zenmux")
            .expect("expected mercury keys set hint");
        let export_pos = steps
            .find("export ZENMUX_API_KEY=...")
            .expect("expected export hint");
        assert!(keys_pos < export_pos);
    }

    #[test]
    fn lookup_env_or_keys_prefers_env_falls_back_to_store_and_keeps_local_url_env_only() {
        let env = |k: &str| (k == "ZENMUX_API_KEY").then(|| "from-env".to_string());
        let store = |k: &str| match k {
            "ZENMUX_API_KEY" => Some("from-store".to_string()),
            "OPENROUTER_API_KEY" => Some("or-from-store".to_string()),
            "MERCURY_LOCAL_URL" => Some("http://127.0.0.1:30000/v1".to_string()),
            _ => None,
        };

        assert_eq!(
            lookup_env_or_keys("ZENMUX_API_KEY", env, store).as_deref(),
            Some("from-env")
        );
        assert_eq!(
            lookup_env_or_keys("OPENROUTER_API_KEY", env, store).as_deref(),
            Some("or-from-store")
        );
        assert_eq!(lookup_env_or_keys("MERCURY_LOCAL_URL", env, store), None);
    }

    #[tokio::test]
    async fn stored_key_in_keys_json_selects_ready_preset_and_skips_key_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let keys_path = dir.path().join("keys.json");
        let mut existing = BTreeMap::new();
        existing.insert("OPENROUTER_API_KEY".to_string(), "sk-stored-or".to_string());
        keys::save_keys(&keys_path, &existing).await.unwrap();

        let input = "\n\n\n\n\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_key_store(
            &mut reader,
            &mut writer,
            &test_presets(),
            None,
            |name| {
                lookup_env_or_keys(
                    name,
                    |_| None,
                    |k| keys::load_keys(&keys_path).ok()?.get(k).cloned(),
                )
            },
            |_, _| async { panic!("secret reader should not be called when key is already set") },
            |_, _| async { panic!("key saver should not be called when key is already set") },
        )
        .await
        .unwrap();

        let prompt_output = String::from_utf8(writer).unwrap();
        assert!(prompt_output.contains("OPENROUTER_API_KEY: set"));
        assert!(prompt_output.contains("ZENMUX_API_KEY: unset"));
        assert!(!prompt_output.contains("Save `OPENROUTER_API_KEY` to `keys.json` now?"));
        assert_eq!(res.provider_name, "openrouter");
        assert!(res.api_key_is_set);

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        assert!(!steps.contains("mercury keys set"));
        assert!(!steps.contains("export OPENROUTER_API_KEY"));
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn wizard_saves_missing_key_to_keys_json_preserving_existing_entries_without_leaking_secret(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let keys_path = dir.path().join("nested").join("keys.json");
        let mut existing = BTreeMap::new();
        existing.insert(
            "OPENROUTER_API_KEY".to_string(),
            "sk-existing-or".to_string(),
        );
        keys::save_keys(&keys_path, &existing).await.unwrap();

        // Pick zenmux (2), accept default URL, model, env var, default provider, then `y` to save key.
        let input = "2\n\n\n\n\ny\n";
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let secret_val = "sk-zenmux-super-secret-9876";
        let keys_path_for_save = keys_path.clone();

        let res = run_wizard_with_key_store(
            &mut reader,
            &mut writer,
            &test_presets(),
            None,
            |_| None,
            |key_name, _| async move {
                assert_eq!(key_name, "ZENMUX_API_KEY");
                Ok(format!("  {secret_val}\n"))
            },
            move |key_name, secret| {
                let path = keys_path_for_save.clone();
                async move { save_key_to_path(&path, &key_name, &secret).await }
            },
        )
        .await
        .unwrap();

        assert_eq!(res.provider_name, "zenmux");
        assert_eq!(res.api_key_env.as_deref(), Some("ZENMUX_API_KEY"));
        assert!(res.api_key_is_set);
        assert!(!res.toml.contains(secret_val));

        let prompt_output = String::from_utf8(writer).unwrap();
        assert!(prompt_output.contains("Save `ZENMUX_API_KEY` to `keys.json` now?"));
        assert!(prompt_output.contains("Saved `ZENMUX_API_KEY` to `keys.json`."));
        assert!(!prompt_output.contains(secret_val));

        let stored = keys::load_keys(&keys_path).unwrap();
        assert_eq!(
            stored.get("OPENROUTER_API_KEY").map(String::as_str),
            Some("sk-existing-or")
        );
        assert_eq!(
            stored.get("ZENMUX_API_KEY").map(String::as_str),
            Some(secret_val)
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(&keys_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
        }

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        assert!(!steps.contains("mercury keys set"));
        assert!(!steps.contains("export ZENMUX_API_KEY"));
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn skipping_key_save_recommends_mercury_keys_set_for_custom_provider() {
        let input = concat!(
            "4\n",
            "my-llm\n",
            "https://api.example.com/v1\n",
            "my-model\n",
            "MY_LLM_KEY\n",
            "n\n",
            "y\n",
            "n\n",
        );
        let mut reader = Cursor::new(input.as_bytes());
        let mut writer = Vec::new();
        let res = run_wizard_with_key_store(
            &mut reader,
            &mut writer,
            &test_presets(),
            None,
            |_| None,
            |_, _| async { panic!("secret reader should not be called when user declines") },
            |_, _| async { panic!("key saver should not be called when user declines") },
        )
        .await
        .unwrap();

        assert_eq!(res.provider_name, "my-llm");
        assert_eq!(res.api_key_env.as_deref(), Some("MY_LLM_KEY"));
        assert!(!res.api_key_is_set);

        let steps = format_next_steps(Path::new(".mercury.toml"), &res);
        let keys_set_idx = steps
            .find("mercury keys set my-llm")
            .expect("expected mercury keys set hint for custom provider");
        let export_idx = steps
            .find("export MY_LLM_KEY=...")
            .expect("expected secondary export hint");
        assert!(keys_set_idx < export_idx);
        assert!(steps.contains("mercury doctor"));
    }

    #[tokio::test]
    async fn wizard_rejects_empty_and_multiline_secret_input_without_saving_or_leaking() {
        for (bad_secret, expected_msg) in [
            ("   \n", "API key cannot be empty"),
            ("sk-line1\nsk-line2", "API key must not contain newlines"),
        ] {
            let input = "2\n\n\n\n\ny\n";
            let mut reader = Cursor::new(input.as_bytes());
            let mut writer = Vec::new();
            let err = run_wizard_with_key_store(
                &mut reader,
                &mut writer,
                &test_presets(),
                None,
                |_| None,
                |_, _| async move { Ok(bad_secret.to_string()) },
                |_, _| async { panic!("save_key must not be called for invalid secret input") },
            )
            .await
            .unwrap_err();

            assert!(
                err.chain().any(|c| c.is::<crate::UsageError>()),
                "expected UsageError for invalid secret: {err:#}"
            );
            assert!(
                err.to_string().contains(expected_msg),
                "unexpected error message: {err:#}"
            );
            let output = String::from_utf8(writer).unwrap();
            assert!(!output.contains("sk-line1"));
            assert!(!output.contains("sk-line2"));
        }
    }
}
