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

    /// Overlay a partial `ProviderPatch` onto this provider, replacing only
    /// fields explicitly set in the patch and merging `extra` key-by-key.
    /// Returns an optional warning if the model changed on a preset with fixed pricing.
    pub fn apply_patch(&mut self, name: &str, patch: ProviderPatch) -> Option<String> {
        let mut warning = None;
        let has_fixed_pricing = self.price_in_per_mtok.unwrap_or(0.0) > 0.0
            || self.price_out_per_mtok.unwrap_or(0.0) > 0.0;
        let overrides_pricing =
            patch.price_in_per_mtok.is_some() || patch.price_out_per_mtok.is_some();

        if let Some(base_url) = patch.base_url {
            self.base_url = base_url;
        }
        if let Some(model) = patch.model {
            if model != self.model && has_fixed_pricing && !overrides_pricing {
                warning = Some(format!(
                    "provider `{name}` model changed from `{}` to `{model}` while keeping \
                     built-in pricing; set `price_in_per_mtok`/`price_out_per_mtok` to update cost estimates",
                    self.model
                ));
            }
            self.model = model;
        }
        if let Some(api_key_env) = patch.api_key_env {
            self.api_key_env = Some(api_key_env);
        }
        if let Some(diffusion) = patch.diffusion {
            self.diffusion = diffusion;
        }
        if overrides_pricing {
            self.price_in_per_mtok = patch.price_in_per_mtok;
            self.price_out_per_mtok = patch.price_out_per_mtok;
        }
        self.extra.extend(patch.extra);
        if let Some(timeout_secs) = patch.timeout_secs {
            self.timeout_secs = Some(timeout_secs);
        }
        if let Some(request_usage_cost) = patch.request_usage_cost {
            self.request_usage_cost = request_usage_cost;
        }
        warning
    }
}

/// Readiness state of a configured or built-in provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderStatus {
    /// Ready to send requests.
    Ready,
    /// Requires an API key environment variable that is currently unset or empty.
    MissingKey(String),
    /// Built-in `local` preset that has not been configured via config or `MERCURY_LOCAL_URL`.
    NotConfigured,
}

impl ProviderStatus {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Machine-readable status string for JSON output.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::MissingKey(_) => "missing_key",
            Self::NotConfigured => "not_configured",
        }
    }

    /// Human-readable status label for table output.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::MissingKey(_) => "no key",
            Self::NotConfigured => "not configured",
        }
    }
}

/// Partial provider configuration used in on-disk config files.
/// Every field is optional so config layers can override individual settings
/// on built-in presets or earlier config files without wiping other fields.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProviderPatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diffusion: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_in_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub price_out_per_mtok: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, toml::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_usage_cost: Option<bool>,
}

impl ProviderPatch {
    /// Merge `over` onto `self`: set scalar fields replace, `extra` merges key-by-key.
    pub fn merge(&mut self, over: ProviderPatch) {
        if over.base_url.is_some() {
            self.base_url = over.base_url;
        }
        if over.model.is_some() {
            self.model = over.model;
        }
        if over.api_key_env.is_some() {
            self.api_key_env = over.api_key_env;
        }
        if over.diffusion.is_some() {
            self.diffusion = over.diffusion;
        }
        if over.price_in_per_mtok.is_some() {
            self.price_in_per_mtok = over.price_in_per_mtok;
        }
        if over.price_out_per_mtok.is_some() {
            self.price_out_per_mtok = over.price_out_per_mtok;
        }
        self.extra.extend(over.extra);
        if over.timeout_secs.is_some() {
            self.timeout_secs = over.timeout_secs;
        }
        if over.request_usage_cost.is_some() {
            self.request_usage_cost = over.request_usage_cost;
        }
    }

    /// Materialize a custom (non-preset) provider, requiring `base_url` and `model`.
    pub fn into_provider(self, name: &str) -> Result<Provider> {
        let base_url = self
            .base_url
            .filter(|s| !s.trim().is_empty())
            .with_context(|| format!("provider `{name}` is missing required field `base_url`"))?;
        let model = self
            .model
            .filter(|s| !s.trim().is_empty())
            .with_context(|| format!("provider `{name}` is missing required field `model`"))?;
        Ok(Provider {
            base_url,
            model,
            api_key_env: self.api_key_env,
            diffusion: self.diffusion.unwrap_or(false),
            price_in_per_mtok: self.price_in_per_mtok,
            price_out_per_mtok: self.price_out_per_mtok,
            extra: self.extra,
            timeout_secs: self.timeout_secs,
            request_usage_cost: self.request_usage_cost.unwrap_or(false),
        })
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
    pub providers: BTreeMap<String, ProviderPatch>,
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
    /// The user explicitly configured `[providers.local]` in a config file.
    #[serde(skip)]
    pub local_configured: bool,
    /// Non-fatal configuration warnings collected while merging layers.
    #[serde(skip)]
    pub warnings: Vec<String>,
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
                .ok()
                .filter(|u| !u.trim().is_empty())
                .unwrap_or_else(|| "http://127.0.0.1:30000/v1".to_string()),
            diffusion: looks_like_diffusion(&local_model),
            model: local_model,
            api_key_env: None,
            price_in_per_mtok: Some(0.0),
            price_out_per_mtok: Some(0.0),
            extra: BTreeMap::new(),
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

/// Merge `over` onto `base`: scalar settings replace, providers merge field-by-field.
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
    for (name, patch) in over.providers {
        match base.providers.get_mut(&name) {
            Some(existing) => existing.merge(patch),
            None => {
                base.providers.insert(name, patch);
            }
        }
    }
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
        let mut warnings = Vec::new();
        for (name, patch) in file.providers {
            if let Some(preset) = providers.get_mut(&name) {
                if let Some(w) = preset.apply_patch(&name, patch) {
                    warnings.push(w);
                }
            } else {
                let provider = patch.into_provider(&name)?;
                providers.insert(name, provider);
            }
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
            warnings,
        })
    }

    /// True when the `local` preset was opted into via `[providers.local]` or `MERCURY_LOCAL_URL`.
    pub fn is_local_configured(&self) -> bool {
        self.local_configured
            || env::var("MERCURY_LOCAL_URL")
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
    }

    /// Shared readiness status for a provider, used consistently by `candidates`,
    /// `mercury providers`, and `mercury doctor`.
    pub fn provider_status(&self, name: &str) -> Option<ProviderStatus> {
        let p = self.providers.get(name)?;
        Some(if name == "local" && !self.is_local_configured() {
            ProviderStatus::NotConfigured
        } else if p.is_ready() {
            ProviderStatus::Ready
        } else {
            ProviderStatus::MissingKey(p.api_key_env.clone().unwrap_or_default())
        })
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
            match self.provider_status(name) {
                Some(ProviderStatus::Ready) => return Ok(vec![(name.to_string(), p.clone())]),
                Some(ProviderStatus::MissingKey(env_var)) => {
                    bail!("provider `{name}` needs ${env_var} to be set");
                }
                Some(ProviderStatus::NotConfigured) => {
                    bail!(
                        "provider `{name}` is not configured (set MERCURY_LOCAL_URL or add [providers.{name}] in config)"
                    );
                }
                None => bail!("unknown provider `{name}` (see `mercury providers`)"),
            }
        }

        let list: Vec<_> = self
            .fallback
            .iter()
            .filter(|n| self.provider_status(n).is_some_and(|s| s.is_ready()))
            .filter_map(|n| self.providers.get(n).map(|p| (n.clone(), p.clone())))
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

/// Starter config written by `mercury init`.
pub const STARTER_CONFIG: &str = r#"# Mercury config. Every provider is an OpenAI-compatible /chat/completions endpoint.
# Built-in presets: local, zenmux, openrouter. Partial tables here merge onto them.

# Provider used when --provider is not given. "auto" tries `fallback` in order,
# skipping providers whose API key env var is unset (and unconfigured `local`).
default = "auto"
# fallback = ["local", "zenmux", "openrouter"]

# Parallel requests for multi-file edits and `mercury batch`.
concurrency = 8

# Refuse to start new requests once a single invocation has spent this much.
# max_cost_usd = 0.50

# Local diffusion LLM served by SGLang (uncomment to opt into `local`, or set MERCURY_LOCAL_URL):
#   python -m sglang.launch_server --model-path inclusionAI/LLaDA2.1-mini \
#     --dllm-algorithm LowConfidence --port 30000
# [providers.local]
# base_url = "http://127.0.0.1:30000/v1"
# model = "inclusionAI/LLaDA2.1-mini"
# diffusion = true

# Hosted diffusion LLM (set ZENMUX_API_KEY; override individual fields without losing built-in pricing):
# [providers.zenmux]
# timeout_secs = 60
# extra = { steps = 32 }

# Any other OpenAI-compatible endpoint works the same way (base_url and model required):
# [providers.fast]
# base_url = "https://openrouter.ai/api/v1"
# model = "qwen/qwen3.7-flash"
# api_key_env = "OPENROUTER_API_KEY"
# request_usage_cost = true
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
            ProviderPatch {
                base_url: Some("http://h/v1".into()),
                model: Some("m".into()),
                api_key_env: Some("MERCURY_TEST_SURELY_UNSET_KEY".into()),
                ..Default::default()
            },
        );
        let cfg = Config::from_file(file, vec![]).unwrap();
        let err = cfg.candidates(Some("x")).unwrap_err().to_string();
        assert!(err.contains("MERCURY_TEST_SURELY_UNSET_KEY"));
    }

    #[test]
    fn starter_config_keeps_local_unconfigured() {
        let file: ConfigFile = toml::from_str(STARTER_CONFIG).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(!cfg.local_configured);
        assert_eq!(cfg.default, "auto");
        assert_eq!(cfg.concurrency, 8);
    }

    #[test]
    fn fallback_listing_local_does_not_configure_local() {
        let file: ConfigFile =
            toml::from_str(r#"fallback = ["local", "zenmux", "openrouter"]"#).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(!cfg.local_configured);
    }

    #[test]
    fn partial_preset_override_preserves_fields_and_pricing() {
        let file: ConfigFile = toml::from_str(
            r#"
[providers.zenmux]
timeout_secs = 60
"#,
        )
        .unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        let z = &cfg.providers["zenmux"];
        assert_eq!(z.base_url, "https://zenmux.ai/api/v1");
        assert_eq!(z.model, "inclusionai/llada2.1-flash");
        assert_eq!(z.api_key_env.as_deref(), Some("ZENMUX_API_KEY"));
        assert_eq!(z.timeout_secs, Some(60));
        assert_eq!(z.price_in_per_mtok, Some(0.28));
        assert_eq!(z.price_out_per_mtok, Some(2.85));
        assert!(cfg.warnings.is_empty());
    }

    #[test]
    fn layered_merge_preserves_global_and_project_overrides_and_extra_keys() {
        let mut base: ConfigFile = toml::from_str(
            r#"
[providers.zenmux]
timeout_secs = 60
extra = { temperature_scale = 0.5, steps = 16 }
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[providers.zenmux]
extra = { steps = 32, block_length = 64 }
"#,
        )
        .unwrap();
        merge(&mut base, project);
        let cfg = Config::from_file(base, vec![]).unwrap();
        let z = &cfg.providers["zenmux"];
        assert_eq!(z.timeout_secs, Some(60));
        assert_eq!(z.price_in_per_mtok, Some(0.28));
        assert_eq!(z.price_out_per_mtok, Some(2.85));
        assert_eq!(z.extra.get("steps"), Some(&toml::Value::Integer(32)));
        assert_eq!(z.extra.get("block_length"), Some(&toml::Value::Integer(64)));
        assert_eq!(
            z.extra.get("temperature_scale"),
            Some(&toml::Value::Float(0.5))
        );
    }

    #[test]
    fn custom_provider_requires_base_url_and_model() {
        let missing_model: ConfigFile = toml::from_str(
            r#"
[providers.custom]
base_url = "http://localhost:8000/v1"
"#,
        )
        .unwrap();
        let err = Config::from_file(missing_model, vec![])
            .unwrap_err()
            .to_string();
        assert!(err.contains("custom") && err.contains("model"), "{err}");

        let missing_url: ConfigFile = toml::from_str(
            r#"
[providers.custom]
model = "my-model"
"#,
        )
        .unwrap();
        let err = Config::from_file(missing_url, vec![])
            .unwrap_err()
            .to_string();
        assert!(err.contains("custom") && err.contains("base_url"), "{err}");
    }

    #[test]
    fn pricing_override_and_model_change_warning() {
        let model_only: ConfigFile = toml::from_str(
            r#"
[providers.zenmux]
model = "custom/model"
"#,
        )
        .unwrap();
        let cfg = Config::from_file(model_only, vec![]).unwrap();
        assert_eq!(cfg.providers["zenmux"].price_in_per_mtok, Some(0.28));
        assert_eq!(cfg.warnings.len(), 1);
        assert!(cfg.warnings[0].contains("zenmux"));

        let partial_price: ConfigFile = toml::from_str(
            r#"
[providers.zenmux]
price_in_per_mtok = 1.0
"#,
        )
        .unwrap();
        let cfg = Config::from_file(partial_price, vec![]).unwrap();
        assert_eq!(cfg.providers["zenmux"].price_in_per_mtok, Some(1.0));
        assert_eq!(cfg.providers["zenmux"].price_out_per_mtok, None);
        assert!(cfg.warnings.is_empty());
    }
}
