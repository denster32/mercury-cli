//! Zero-dependency interactive setup wizard for `mercury init`.
//!
//! Uses only `std::io::{BufRead, Write}` so it adds no external crates and can
//! be unit-tested with injected streams and environment lookups.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

use crate::config::{self, Config, ConfigFile, Provider};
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
    /// Whether `api_key_env` is already set and non-empty in the environment.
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

/// Run the interactive init wizard against real process environment variables.
pub async fn run_wizard(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    shutdown: Option<ShutdownRx>,
) -> Result<WizardResult> {
    let presets = config::presets();
    run_wizard_with_env(reader, writer, &presets, shutdown, |name| {
        env::var(name).ok().filter(|v| !v.trim().is_empty())
    })
    .await
}

/// Run the interactive init wizard with injected presets and environment lookup.
pub async fn run_wizard_with_env<F>(
    reader: &mut (impl AsyncBufRead + Unpin),
    writer: &mut impl Write,
    presets: &BTreeMap<String, Provider>,
    mut shutdown: Option<ShutdownRx>,
    env_var: F,
) -> Result<WizardResult>
where
    F: Fn(&str) -> Option<String>,
{
    let local_set = env_var("MERCURY_LOCAL_URL").is_some();
    let zenmux_set = env_var("ZENMUX_API_KEY").is_some();
    let openrouter_set = env_var("OPENROUTER_API_KEY").is_some();
    let default_choice = if local_set {
        PresetChoice::Local
    } else if zenmux_set {
        PresetChoice::Zenmux
    } else if openrouter_set {
        PresetChoice::OpenRouter
    } else {
        PresetChoice::Zenmux
    };
    let status = |set| if set { "set" } else { "unset" };

    writeln!(
        writer,
        "Mercury interactive setup\n\
         Choose a provider preset:\n\
           1. local       Local OpenAI-compatible / SGLang server (MERCURY_LOCAL_URL: {})\n\
           2. zenmux      Hosted LLaDA 2.1 diffusion LLM          (ZENMUX_API_KEY: {})\n\
           3. openrouter  Fast autoregressive fallback            (OPENROUTER_API_KEY: {})\n\
           4. custom      Any OpenAI-compatible /v1 endpoint",
        status(local_set),
        status(zenmux_set),
        status(openrouter_set),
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

    let api_key_is_set = api_key_env
        .as_deref()
        .is_some_and(|name| env_var(name).is_some());

    Ok(WizardResult {
        toml,
        provider_name,
        api_key_env,
        api_key_is_set,
    })
}

/// Format the post-write next-steps guidance for interactive `mercury init`.
pub fn format_next_steps(path: &Path, result: &WizardResult) -> String {
    let mut out = format!("wrote {}\n", path.display());
    match result.api_key_env.as_deref() {
        Some(env_name) if !result.api_key_is_set => {
            let _ = write!(
                out,
                "\nNext steps:\n  1. Export your API key:\n     export {env_name}=...\n  2. Run `mercury doctor` to verify your setup.\n"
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
         # Every provider is an OpenAI-compatible /chat/completions endpoint; API keys stay in env vars.\n\n",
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
        let input = "\n\n\n\n\n";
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
        assert!(steps.contains("export ZENMUX_API_KEY=..."));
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
}
