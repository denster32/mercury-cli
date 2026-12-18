//! Configuration: built-in provider presets, merged with an optional global
//! config (`~/.config/mercury/config.toml`) and an optional project config
//! (`./.mercury.toml`, searched upward from the working directory).
//!
//! Every provider speaks the OpenAI-compatible `/chat/completions` protocol, so
//! anything from a local SGLang server running a diffusion LLM to OpenRouter
//! can be plugged in without code changes.

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// One OpenAI-compatible endpoint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    /// Base URL up to and including `/v1` (the client appends `/chat/completions`).
    pub base_url: String,
    /// Model id sent in every request.
    pub model: String,
    /// Environment variable that holds the API key. `None` means no auth (local servers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// True when the model is a diffusion LLM. Used for reporting and provider ordering.
    #[serde(default)]
    pub diffusion: bool,
    /// USD per million prompt tokens, used when the server does not report cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_in_per_mtok: Option<f64>,
    /// USD per million completion tokens, used when the server does not report cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_out_per_mtok: Option<f64>,
    /// Extra JSON fields merged into every request body, e.g. diffusion
    /// sampler knobs (`steps`, `block_length`, `threshold`) or OpenRouter routing.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, toml::Value>,
    /// Named bundles of `extra` fields selected with `--profile NAME`, e.g.
    /// `[providers.local.profiles.fast] steps = 16`. A profile's fields
    /// override `extra` on this provider only.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, BTreeMap<String, toml::Value>>,
    /// Per-request timeout in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// Ask the server to include cost in the usage block (OpenRouter-style `usage: {include: true}`).
    #[serde(default)]
    pub request_usage_cost: bool,
}

impl Provider {
    pub fn api_key(&self) -> Option<String> {
        self.api_key_env
            .as_ref()
            .and_then(|name| env::var(name).ok())
            .filter(|v| !v.trim().is_empty())
    }

    /// A provider is usable when it needs no key, or its key is present.
    pub fn is_ready(&self) -> bool {
        self.api_key_env.is_none() || self.api_key().is_some()
    }

    pub fn estimate_cost(&self, prompt_tokens: u64, completion_tokens: u64) -> Option<f64> {
        match (self.price_in_per_mtok, self.price_out_per_mtok) {
            (None, None) => None,
            (pin, pout) => Some(
                pin.unwrap_or(0.0) * prompt_tokens as f64 / 1e6
                    + pout.unwrap_or(0.0) * completion_tokens as f64 / 1e6,
            ),
        }
    }
}

/// On-disk config file shape. Every field is optional so files can be partial.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigFile {
    /// Provider used when none is named. `"auto"` walks `fallback` in order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    /// Ordered provider names tried by `auto` (and on transport failure).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<Vec<String>>,
    /// Max concurrent requests for multi-file and batch work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<usize>,
    /// Hard ceiling on spend for a single invocation (USD).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    #[serde(default)]
    pub providers: BTreeMap<String, Provider>,
}

/// Effective configuration after merging presets, files and environment.
#[derive(Debug, Clone, Serialize)]
pub struct Config {
    pub default: String,
    pub fallback: Vec<String>,
    pub concurrency: usize,
    pub max_cost_usd: Option<f64>,
    pub providers: BTreeMap<String, Provider>,
    #[serde(skip)]
    pub sources: Vec<PathBuf>,
    /// The user configured the `local` provider.
    #[serde(skip)]
    pub local_configured: bool,
}

pub const PROJECT_CONFIG_NAME: &str = ".mercury.toml";

/// Best-effort guess whether a model id names a diffusion LLM. Only used for
/// the `local` preset when `MERCURY_LOCAL_MODEL` overrides the model; config
/// entries state `diffusion` explicitly.
pub fn looks_like_diffusion(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    ["llada", "dream", "diffu", "dllm", "sdar", "mercury"]
        .iter()
        .any(|k| m.contains(k))
}

/// Built-in providers. Diffusion backends come first: they are why this tool exists.
pub fn presets() -> BTreeMap<String, Provider> {
    let mut map = BTreeMap::new();
    // Local diffusion LLM, e.g. `python -m sglang.launch_server --model-path
    // inclusionAI/LLaDA2.1-mini --dllm-algorithm LowConfidence --port 30000`.
    // Also works unchanged for vLLM, llama.cpp `llama-server`, LM Studio or Ollama
    // (`http://127.0.0.1:11434/v1`) with an autoregressive model.
    let local_model = env::var("MERCURY_LOCAL_MODEL")
        .ok()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| "inclusionAI/LLaDA2.1-mini".to_string());
    map.insert(
        "local".to_string(),
        Provider {
            base_url: env::var("MERCURY_LOCAL_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:30000/v1".to_string()),
            diffusion: looks_like_diffusion(&local_model),
            model: local_model,
            api_key_env: None,
            price_in_per_mtok: Some(0.0),
            price_out_per_mtok: Some(0.0),
            extra: BTreeMap::new(),
            profiles: BTreeMap::new(),
            timeout_secs: Some(300),
            request_usage_cost: false,
        },
    );
    // Hosted diffusion LLM (LLaDA 2.1 flash) through ZenMux's OpenAI-compatible API.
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
        },
    );
    // Cheap, fast autoregressive fallback. OpenRouter reports the real cost per call.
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
        },
    );
    map
}

fn default_fallback() -> Vec<String> {
    vec![
        "local".to_string(),
        "zenmux".to_string(),
        "openrouter".to_string(),
    ]
}

/// Merge `over` onto `base`: scalar settings replace, providers merge by name.
fn merge(base: &mut ConfigFile, over: ConfigFile) {
    if over.default.is_some() {
        base.default = over.default;
    }
    if over.fallback.is_some() {
        base.fallback = over.fallback;
    }
    if over.concurrency.is_some() {
        base.concurrency = over.concurrency;
    }
    if over.max_cost_usd.is_some() {
        base.max_cost_usd = over.max_cost_usd;
    }
    base.providers.extend(over.providers);
}

pub fn global_config_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("MERCURY_CONFIG") {
        return Some(PathBuf::from(p));
    }
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("mercury").join("config.toml"));
        }
    }
    let home = env::var("HOME")
        .ok()
        .or_else(|| env::var("USERPROFILE").ok())?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("mercury")
            .join("config.toml"),
    )
}

pub fn find_project_config(start: &Path) -> Option<PathBuf> {
    let mut dir = Some(start);
    while let Some(d) = dir {
        let candidate = d.join(PROJECT_CONFIG_NAME);
        if candidate.is_file() {
            return Some(candidate);
        }
        dir = d.parent();
    }
    None
}

fn read_file(path: &Path) -> Result<ConfigFile> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading config {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
}

impl Config {
    /// Load presets + global config + project config (+ an explicit file, if given).
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let mut merged = ConfigFile::default();
        let mut sources = Vec::new();

        if let Some(path) = explicit {
            merged = read_file(path)?;
            sources.push(path.to_path_buf());
        } else {
            if let Some(global) = global_config_path().filter(|p| p.is_file()) {
                merge(&mut merged, read_file(&global)?);
                sources.push(global);
            }
            if let Ok(cwd) = env::current_dir() {
                if let Some(project) = find_project_config(&cwd) {
                    merge(&mut merged, read_file(&project)?);
                    sources.push(project);
                }
            }
        }
        Self::from_file(merged, sources)
    }

    pub fn from_file(file: ConfigFile, sources: Vec<PathBuf>) -> Result<Self> {
        let local_configured = file.providers.contains_key("local");
        let mut providers = presets();
        for (name, mut provider) in file.providers {
            if let Some(preset) = providers.get(&name) {
                if provider.model == preset.model {
                    if provider.price_in_per_mtok.is_none() {
                        provider.price_in_per_mtok = preset.price_in_per_mtok;
                    }
                    if provider.price_out_per_mtok.is_none() {
                        provider.price_out_per_mtok = preset.price_out_per_mtok;
                    }
                    if !provider.request_usage_cost {
                        provider.request_usage_cost = preset.request_usage_cost;
                    }
                }
            }
            providers.insert(name, provider);
        }

        let default = env::var("MERCURY_PROVIDER")
            .ok()
            .filter(|s| !s.is_empty())
            .or(file.default)
            .unwrap_or_else(|| "auto".to_string());
        let fallback = file.fallback.unwrap_or_else(default_fallback);
        for name in fallback.iter().chain(std::iter::once(&default)) {
            if name != "auto" && !providers.contains_key(name) {
                bail!("config names unknown provider `{name}`");
            }
        }
        Ok(Self {
            default,
            fallback,
            concurrency: file.concurrency.unwrap_or(8).max(1),
            max_cost_usd: file.max_cost_usd,
            providers,
            sources,
            local_configured,
        })
    }

    pub fn is_local_configured(&self) -> bool {
        self.local_configured || env::var("MERCURY_LOCAL_URL").is_ok()
    }

    pub fn is_provider_ready(&self, name: &str) -> bool {
        let Some(p) = self.providers.get(name) else {
            return false;
        };
        if name == "local" && !self.is_local_configured() {
            return false;
        }
        p.is_ready()
    }

    /// Providers to try, in order, for a request. A named provider is tried alone;
    /// `auto` yields every ready provider in fallback order. The `local` preset
    /// is only included in `auto` when the user opted in (config or env), so a
    /// machine without a local server does not pay a connection timeout per call.
    pub fn candidates(&self, requested: Option<&str>) -> Result<Vec<(String, Provider)>> {
        let name = requested.unwrap_or(&self.default);
        if name != "auto" {
            let p = self
                .providers
                .get(name)
                .with_context(|| format!("unknown provider `{name}` (see `mercury providers`)"))?;
            if !p.is_ready() {
                bail!(
                    "provider `{name}` needs ${} to be set",
                    p.api_key_env.as_deref().unwrap_or("?")
                );
            }
            return Ok(vec![(name.to_string(), p.clone())]);
        }

        let local_opt_in = self.is_local_configured();

        let list: Vec<_> = self
            .fallback
            .iter()
            .filter(|n| n.as_str() != "local" || local_opt_in)
            .filter_map(|n| self.providers.get(n).map(|p| (n.clone(), p.clone())))
            .filter(|(_, p)| p.is_ready())
            .collect();
        if list.is_empty() {
            bail!(
                "no provider is ready. Set ZENMUX_API_KEY (hosted diffusion LLM), \
                 OPENROUTER_API_KEY (fast fallback), or MERCURY_LOCAL_URL for a local \
                 server. Run `mercury doctor` for details."
            );
        }
        Ok(list)
    }
}

/// Merge the named profile's fields into `extra` for every candidate that
/// defines it. Fails if none of them do, listing the profiles that exist.
pub fn apply_profile(candidates: &mut [(String, Provider)], profile: &str) -> Result<()> {
    let mut applied = false;
    for (_, p) in candidates.iter_mut() {
        if let Some(fields) = p.profiles.get(profile) {
            p.extra
                .extend(fields.iter().map(|(k, v)| (k.clone(), v.clone())));
            applied = true;
        }
    }
    if !applied {
        let mut known: Vec<String> = candidates
            .iter()
            .flat_map(|(name, p)| p.profiles.keys().map(move |k| format!("{name}.{k}")))
            .collect();
        known.sort();
        let names: Vec<&str> = candidates.iter().map(|(n, _)| n.as_str()).collect();
        if known.is_empty() {
            bail!(
                "unknown profile `{profile}`: no profiles are defined for {}",
                names.join(", ")
            );
        }
        bail!(
            "unknown profile `{profile}` for {} (defined: {})",
            names.join(", "),
            known.join(", ")
        );
    }
    Ok(())
}

/// Starter config written by `mercury init`.
pub const STARTER_CONFIG: &str = r#"# Mercury config. Every provider is an OpenAI-compatible /chat/completions endpoint.
# Built-in presets: local, zenmux, openrouter. Entries here override or extend them.

# Provider used when --provider is not given. "auto" tries `fallback` in order,
# skipping providers whose API key env var is unset.
default = "auto"
# fallback = ["local", "zenmux", "openrouter"]

# Parallel requests for multi-file edits and `mercury batch`.
concurrency = 8

# Refuse to start new requests once a single invocation has spent this much.
# Static price_in_per_mtok / price_out_per_mtok enable pre-flight reservation;
# request_usage_cost = true enforces the cap after each response using server-reported cost.
# max_cost_usd = 0.50

# Local diffusion LLM served by SGLang:
#   python -m sglang.launch_server --model-path inclusionAI/LLaDA2.1-mini \
#     --dllm-algorithm LowConfidence --port 30000
# [providers.local]
# base_url = "http://127.0.0.1:30000/v1"
# model = "inclusionAI/LLaDA2.1-mini"
# diffusion = true

# Hosted diffusion LLM.
# [providers.zenmux]
# base_url = "https://zenmux.ai/api/v1"
# model = "inclusionai/llada2.1-flash"
# api_key_env = "ZENMUX_API_KEY"
# diffusion = true
# price_in_per_mtok = 0.28
# price_out_per_mtok = 2.85

# Sampler profiles: named bundles of extra request fields, picked with
# `--profile NAME` (or MERCURY_PROFILE). Field names depend on your server.
# [providers.local.profiles.fast]
# steps = 16
# [providers.local.profiles.careful]
# steps = 64

# Any other OpenAI-compatible endpoint works the same way:
# [providers.fast]
# base_url = "https://openrouter.ai/api/v1"
# model = "qwen/qwen3.7-flash"
# api_key_env = "OPENROUTER_API_KEY"
# request_usage_cost = true                 # enforces spend caps after each response; add static prices for pre-flight reservation
# extra = { provider = { sort = "throughput" } }
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_config_parses() {
        let file: ConfigFile = toml::from_str(STARTER_CONFIG).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert_eq!(cfg.concurrency, 8);
        assert!(cfg.providers.contains_key("zenmux"));
    }

    #[test]
    fn diffusion_heuristic() {
        assert!(looks_like_diffusion("inclusionAI/LLaDA2.1-mini"));
        assert!(looks_like_diffusion("Dream-org/Dream-v0-Instruct-7B"));
        assert!(!looks_like_diffusion("qwen3-coder"));
    }

    #[test]
    fn unknown_fallback_rejected() {
        let file: ConfigFile = toml::from_str(r#"fallback = ["nope"]"#).unwrap();
        assert!(Config::from_file(file, vec![]).is_err());
    }

    #[test]
    fn cost_estimate() {
        let p = &presets()["zenmux"];
        let c = p.estimate_cost(1_000_000, 1_000_000).unwrap();
        assert!((c - 3.13).abs() < 1e-9);
    }

    #[test]
    fn named_provider_without_key_errors() {
        let mut file = ConfigFile::default();
        file.providers.insert(
            "x".into(),
            Provider {
                base_url: "http://h/v1".into(),
                model: "m".into(),
                api_key_env: Some("MERCURY_TEST_SURELY_UNSET_KEY".into()),
                diffusion: false,
                price_in_per_mtok: None,
                price_out_per_mtok: None,
                extra: BTreeMap::new(),
                profiles: BTreeMap::new(),
                timeout_secs: None,
                request_usage_cost: false,
            },
        );
        let cfg = Config::from_file(file, vec![]).unwrap();
        let err = cfg.candidates(Some("x")).unwrap_err().to_string();
        assert!(err.contains("MERCURY_TEST_SURELY_UNSET_KEY"));
    }

    #[test]
    fn starter_config_does_not_enable_local() {
        let file: ConfigFile = toml::from_str(STARTER_CONFIG).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(!cfg.local_configured);
        if env::var("MERCURY_LOCAL_URL").is_err() {
            assert!(!cfg.is_provider_ready("local"));
        }
    }

    #[test]
    fn fallback_mentioning_local_does_not_configure_local() {
        let file: ConfigFile =
            toml::from_str(r#"fallback = ["local", "zenmux", "openrouter"]"#).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(!cfg.local_configured);
    }

    #[test]
    fn preset_override_same_model_backfills_pricing() {
        let toml_str = r#"
[providers.zenmux]
base_url = "https://zenmux.ai/api/v1"
model = "inclusionai/llada2.1-flash"
api_key_env = "ZENMUX_API_KEY"
diffusion = true

[providers.openrouter]
base_url = "https://openrouter.ai/api/v1"
model = "deepseek/deepseek-v4-flash"
api_key_env = "OPENROUTER_API_KEY"
"#;
        let file: ConfigFile = toml::from_str(toml_str).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        let zenmux = &cfg.providers["zenmux"];
        assert_eq!(zenmux.price_in_per_mtok, Some(0.28));
        assert_eq!(zenmux.price_out_per_mtok, Some(2.85));
        let cost = zenmux.estimate_cost(1_000_000, 1_000_000).unwrap();
        assert!((cost - 3.13).abs() < 1e-9);

        let openrouter = &cfg.providers["openrouter"];
        assert_eq!(openrouter.price_in_per_mtok, Some(0.09));
        assert_eq!(openrouter.price_out_per_mtok, Some(0.18));
        assert!(openrouter.request_usage_cost);
    }

    #[test]
    fn preset_override_different_model_does_not_backfill_pricing() {
        let toml_str = r#"
[providers.zenmux]
base_url = "https://zenmux.ai/api/v1"
model = "custom/other-model"
api_key_env = "ZENMUX_API_KEY"
diffusion = true
"#;
        let file: ConfigFile = toml::from_str(toml_str).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        let zenmux = &cfg.providers["zenmux"];
        assert_eq!(zenmux.price_in_per_mtok, None);
        assert_eq!(zenmux.price_out_per_mtok, None);
        assert_eq!(zenmux.estimate_cost(1_000_000, 1_000_000), None);
    }

    #[test]
    fn explicit_local_provider_marks_local_ready() {
        let toml_str = r#"
[providers.local]
base_url = "http://127.0.0.1:30000/v1"
model = "inclusionAI/LLaDA2.1-mini"
diffusion = true
"#;
        let file: ConfigFile = toml::from_str(toml_str).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(cfg.local_configured);
        assert!(cfg.is_provider_ready("local"));
    }
}
