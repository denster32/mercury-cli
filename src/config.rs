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

fn default_true() -> bool {
    true
}

/// Readiness state of a configured provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderStatus {
    Ready,
    MissingKey,
    Disabled,
}

impl ProviderStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ProviderStatus::Ready => "ready",
            ProviderStatus::MissingKey => "missing_key",
            ProviderStatus::Disabled => "disabled",
        }
    }
}

/// One OpenAI-compatible endpoint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    /// Whether this provider is enabled for selection and diagnostics.
    #[serde(default = "default_true")]
    pub enabled: bool,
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

    /// Unified readiness status across `auto`, `providers`, and `doctor`.
    pub fn status(&self) -> ProviderStatus {
        if !self.enabled {
            ProviderStatus::Disabled
        } else if self.api_key_env.is_none() || self.api_key().is_some() {
            ProviderStatus::Ready
        } else {
            ProviderStatus::MissingKey
        }
    }

    /// A provider is usable when it is enabled and needs no key, or its key is present.
    pub fn is_ready(&self) -> bool {
        self.status() == ProviderStatus::Ready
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

/// Partial provider entry in a TOML config file. Can override a built-in preset
/// by name, inherit from any built-in or custom provider via `extends`, or define
/// a standalone provider from scratch.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProviderPatch {
    /// Inherit fields from another provider (built-in or custom).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extends: Option<String>,
    /// Explicitly enable or disable this provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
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
    // Disabled by default until MERCURY_LOCAL_URL is set or enabled in config.
    let local_url_env = env::var("MERCURY_LOCAL_URL")
        .ok()
        .filter(|u| !u.trim().is_empty());
    let local_model = env::var("MERCURY_LOCAL_MODEL")
        .ok()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| "inclusionAI/LLaDA2.1-mini".to_string());
    map.insert(
        "local".to_string(),
        Provider {
            enabled: local_url_env.is_some(),
            base_url: local_url_env.unwrap_or_else(|| "http://127.0.0.1:30000/v1".to_string()),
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
            enabled: true,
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
            enabled: true,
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

fn merge_toml_value(base: &mut toml::Value, over: toml::Value) {
    match (base, over) {
        (toml::Value::Table(base_tbl), toml::Value::Table(over_tbl)) => {
            for (k, v) in over_tbl {
                match base_tbl.get_mut(&k) {
                    Some(existing) => merge_toml_value(existing, v),
                    None => {
                        base_tbl.insert(k, v);
                    }
                }
            }
        }
        (slot, over) => *slot = over,
    }
}

fn merge_extra(base: &mut BTreeMap<String, toml::Value>, over: BTreeMap<String, toml::Value>) {
    for (k, v) in over {
        match base.get_mut(&k) {
            Some(existing) => merge_toml_value(existing, v),
            None => {
                base.insert(k, v);
            }
        }
    }
}

fn merge_patch(base: &mut ProviderPatch, over: ProviderPatch) {
    if over.extends.is_some() {
        base.extends = over.extends;
    }
    if over.enabled.is_some() {
        base.enabled = over.enabled;
    }
    if over.base_url.is_some() {
        base.base_url = over.base_url;
    }
    if over.model.is_some() {
        base.model = over.model;
    }
    if over.api_key_env.is_some() {
        base.api_key_env = over.api_key_env;
    }
    if over.diffusion.is_some() {
        base.diffusion = over.diffusion;
    }
    if over.price_in_per_mtok.is_some() {
        base.price_in_per_mtok = over.price_in_per_mtok;
    }
    if over.price_out_per_mtok.is_some() {
        base.price_out_per_mtok = over.price_out_per_mtok;
    }
    merge_extra(&mut base.extra, over.extra);
    if over.timeout_secs.is_some() {
        base.timeout_secs = over.timeout_secs;
    }
    if over.request_usage_cost.is_some() {
        base.request_usage_cost = over.request_usage_cost;
    }
}

fn apply_patch(mut base: Provider, patch: &ProviderPatch) -> Provider {
    base.enabled = patch.enabled.unwrap_or(true);
    if let Some(ref base_url) = patch.base_url {
        base.base_url = base_url.clone();
    }
    if let Some(ref model) = patch.model {
        base.model = model.clone();
    }
    if let Some(ref api_key_env) = patch.api_key_env {
        base.api_key_env = Some(api_key_env.clone());
    }
    if let Some(diffusion) = patch.diffusion {
        base.diffusion = diffusion;
    }
    if let Some(price_in) = patch.price_in_per_mtok {
        base.price_in_per_mtok = Some(price_in);
    }
    if let Some(price_out) = patch.price_out_per_mtok {
        base.price_out_per_mtok = Some(price_out);
    }
    merge_extra(&mut base.extra, patch.extra.clone());
    if let Some(timeout_secs) = patch.timeout_secs {
        base.timeout_secs = Some(timeout_secs);
    }
    if let Some(request_usage_cost) = patch.request_usage_cost {
        base.request_usage_cost = request_usage_cost;
    }
    base
}

fn resolve_provider(
    name: &str,
    builtins: &BTreeMap<String, Provider>,
    patches: &BTreeMap<String, ProviderPatch>,
    resolved: &mut BTreeMap<String, Provider>,
    visiting: &mut Vec<String>,
) -> Result<Provider> {
    if let Some(existing) = resolved.get(name) {
        return Ok(existing.clone());
    }

    let Some(patch) = patches.get(name) else {
        let builtin = builtins
            .get(name)
            .cloned()
            .with_context(|| format!("unknown provider `{name}`"))?;
        resolved.insert(name.to_string(), builtin.clone());
        return Ok(builtin);
    };

    visiting.push(name.to_string());

    let provider = if let Some(ref parent_name) = patch.extends {
        if let Some(pos) = visiting.iter().position(|n| n == parent_name) {
            let mut cycle: Vec<&str> = visiting[pos..].iter().map(String::as_str).collect();
            cycle.push(parent_name.as_str());
            bail!(
                "circular provider `extends` detected: {}",
                cycle.join(" -> ")
            );
        }
        if !patches.contains_key(parent_name) && !builtins.contains_key(parent_name) {
            bail!("provider `{name}` extends unknown provider `{parent_name}`");
        }
        let parent = resolve_provider(parent_name, builtins, patches, resolved, visiting)?;
        apply_patch(parent, patch)
    } else if let Some(builtin) = builtins.get(name) {
        apply_patch(builtin.clone(), patch)
    } else {
        let base_url = patch
            .base_url
            .clone()
            .filter(|s| !s.trim().is_empty())
            .with_context(|| format!("provider `{name}` is missing required field `base_url`"))?;
        let model = patch
            .model
            .clone()
            .filter(|s| !s.trim().is_empty())
            .with_context(|| format!("provider `{name}` is missing required field `model`"))?;
        Provider {
            enabled: patch.enabled.unwrap_or(true),
            base_url,
            model,
            api_key_env: patch.api_key_env.clone(),
            diffusion: patch.diffusion.unwrap_or(false),
            price_in_per_mtok: patch.price_in_per_mtok,
            price_out_per_mtok: patch.price_out_per_mtok,
            extra: patch.extra.clone(),
            timeout_secs: patch.timeout_secs,
            request_usage_cost: patch.request_usage_cost.unwrap_or(false),
        }
    };

    visiting.pop();

    if provider.base_url.trim().is_empty() {
        bail!("provider `{name}` is missing required field `base_url`");
    }
    if provider.model.trim().is_empty() {
        bail!("provider `{name}` is missing required field `model`");
    }

    resolved.insert(name.to_string(), provider.clone());
    Ok(provider)
}

/// Merge `over` onto `base`: scalar settings replace, provider patches merge by name.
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
            Some(existing) => merge_patch(existing, patch),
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
        let builtins = presets();
        let mut providers = BTreeMap::new();
        let mut visiting = Vec::new();

        for name in builtins.keys().chain(file.providers.keys()) {
            resolve_provider(
                name,
                &builtins,
                &file.providers,
                &mut providers,
                &mut visiting,
            )?;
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
        })
    }

    /// Providers to try, in order, for a request. A named provider is tried alone;
    /// `auto` yields every enabled and ready provider in fallback order.
    pub fn candidates(&self, requested: Option<&str>) -> Result<Vec<(String, Provider)>> {
        let name = requested.unwrap_or(&self.default);
        if name != "auto" {
            let p = self
                .providers
                .get(name)
                .with_context(|| format!("unknown provider `{name}` (see `mercury providers`)"))?;
            match p.status() {
                ProviderStatus::Disabled => {
                    bail!(
                        "provider `{name}` is disabled (enable it in config or choose another --provider)"
                    );
                }
                ProviderStatus::MissingKey => {
                    bail!(
                        "provider `{name}` needs ${} to be set",
                        p.api_key_env.as_deref().unwrap_or("?")
                    );
                }
                ProviderStatus::Ready => return Ok(vec![(name.to_string(), p.clone())]),
            }
        }

        let list: Vec<_> = self
            .fallback
            .iter()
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

/// Backend template choices for `mercury init`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitBackend {
    Local,
    Zenmux,
    Openrouter,
    Minimal,
}

impl InitBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            InitBackend::Local => "local",
            InitBackend::Zenmux => "zenmux",
            InitBackend::Openrouter => "openrouter",
            InitBackend::Minimal => "minimal",
        }
    }
}

/// Render a minimal, backend-specific starter TOML configuration for `mercury init`.
pub fn render_init_config(backend: InitBackend) -> &'static str {
    match backend {
        InitBackend::Minimal => STARTER_CONFIG,
        InitBackend::Zenmux => INIT_ZENMUX_CONFIG,
        InitBackend::Openrouter => INIT_OPENROUTER_CONFIG,
        InitBackend::Local => INIT_LOCAL_CONFIG,
    }
}

/// Safe minimal starter config written by `mercury init` (keeps `local` disabled).
pub const STARTER_CONFIG: &str = r#"# Mercury config. Every provider is an OpenAI-compatible /chat/completions endpoint.
# Built-in presets: local (disabled by default), zenmux, openrouter.
# Provider tables override built-in presets by name or inherit via `extends = "<parent>"`.

default = "auto"
fallback = ["local", "zenmux", "openrouter"]
concurrency = 8
# max_cost_usd = 0.50

# Enable a local diffusion LLM server (SGLang, vLLM, llama-server, Ollama):
# [providers.local]
# enabled = true
# base_url = "http://127.0.0.1:30000/v1"
# model = "inclusionAI/LLaDA2.1-mini"

# Create a custom variant inheriting pricing and defaults from a built-in preset:
# [providers.zenmux-fast]
# extends = "zenmux"
# extra = { steps = 16 }
"#;

const INIT_ZENMUX_CONFIG: &str = r#"# Mercury config tailored for ZenMux (hosted LLaDA 2.1 diffusion LLM).
# Set ZENMUX_API_KEY in your environment, then run `mercury doctor`.

default = "zenmux"
fallback = ["zenmux"]
concurrency = 8
# max_cost_usd = 0.50

[providers.zenmux]
enabled = true

[providers.openrouter]
enabled = false
"#;

const INIT_OPENROUTER_CONFIG: &str = r#"# Mercury config tailored for OpenRouter.
# Set OPENROUTER_API_KEY in your environment, then run `mercury doctor`.

default = "openrouter"
fallback = ["openrouter"]
concurrency = 8
# max_cost_usd = 0.50

[providers.openrouter]
enabled = true

[providers.zenmux]
enabled = false
"#;

const INIT_LOCAL_CONFIG: &str = r#"# Mercury config tailored for a local OpenAI-compatible server.
# Start your server (or set MERCURY_LOCAL_URL), then run `mercury doctor`.

default = "local"
fallback = ["local"]
concurrency = 8

[providers.local]
enabled = true
# base_url = "http://127.0.0.1:30000/v1"
# model = "inclusionAI/LLaDA2.1-mini"

[providers.zenmux]
enabled = false

[providers.openrouter]
enabled = false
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
    fn all_init_templates_parse() {
        for backend in [
            InitBackend::Minimal,
            InitBackend::Zenmux,
            InitBackend::Openrouter,
            InitBackend::Local,
        ] {
            let text = render_init_config(backend);
            let file: ConfigFile = toml::from_str(text).unwrap();
            let cfg = Config::from_file(file, vec![]).unwrap();
            match backend {
                InitBackend::Minimal => {
                    assert_eq!(cfg.default, "auto");
                }
                InitBackend::Zenmux => {
                    assert_eq!(cfg.default, "zenmux");
                    assert!(cfg.providers["zenmux"].enabled);
                    assert!(!cfg.providers["openrouter"].enabled);
                }
                InitBackend::Openrouter => {
                    assert_eq!(cfg.default, "openrouter");
                    assert!(cfg.providers["openrouter"].enabled);
                    assert!(!cfg.providers["zenmux"].enabled);
                }
                InitBackend::Local => {
                    assert_eq!(cfg.default, "local");
                    assert!(cfg.providers["local"].enabled);
                    assert!(!cfg.providers["zenmux"].enabled);
                    assert!(!cfg.providers["openrouter"].enabled);
                }
            }
        }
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
    fn extends_inherits_preset_fields_and_pricing_and_merges_extra_recursively() {
        let toml = r#"
[providers.zenmux]
extra = { sampler = { steps = 32, threshold = 0.8 }, top_p = 0.9 }

[providers.zenmux-fast]
extends = "zenmux"
extra = { sampler = { steps = 16 }, custom = true }
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        let fast = &cfg.providers["zenmux-fast"];
        assert!(fast.enabled);
        assert_eq!(fast.base_url, "https://zenmux.ai/api/v1");
        assert_eq!(fast.model, "inclusionai/llada2.1-flash");
        assert_eq!(fast.api_key_env.as_deref(), Some("ZENMUX_API_KEY"));
        assert!(fast.diffusion);
        assert_eq!(fast.price_in_per_mtok, Some(0.28));
        assert_eq!(fast.price_out_per_mtok, Some(2.85));
        let cost = fast.estimate_cost(1_000_000, 1_000_000).unwrap();
        assert!((cost - 3.13).abs() < 1e-9);
        let sampler = fast.extra["sampler"].as_table().unwrap();
        assert_eq!(sampler["steps"].as_integer(), Some(16));
        assert_eq!(sampler["threshold"].as_float(), Some(0.8));
        assert_eq!(fast.extra["top_p"].as_float(), Some(0.9));
        assert_eq!(fast.extra["custom"].as_bool(), Some(true));
    }

    #[test]
    fn preset_override_by_name_preserves_pricing() {
        let toml = r#"
[providers.zenmux]
model = "inclusionai/llada2.1-custom"
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        let z = &cfg.providers["zenmux"];
        assert_eq!(z.model, "inclusionai/llada2.1-custom");
        assert_eq!(z.base_url, "https://zenmux.ai/api/v1");
        assert_eq!(z.price_in_per_mtok, Some(0.28));
        assert_eq!(z.price_out_per_mtok, Some(2.85));
    }

    #[test]
    fn circular_extends_fails_with_clear_cycle_message() {
        let toml = r#"
[providers.a]
extends = "b"

[providers.b]
extends = "a"
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let err = Config::from_file(file, vec![]).unwrap_err().to_string();
        assert!(
            err.contains("a -> b -> a") || err.contains("b -> a -> b"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn self_extends_fails_with_cycle_message() {
        let toml = r#"
[providers.a]
extends = "a"
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let err = Config::from_file(file, vec![]).unwrap_err().to_string();
        assert!(err.contains("a -> a"), "unexpected error: {err}");
    }

    #[test]
    fn missing_extends_parent_fails() {
        let toml = r#"
[providers.a]
extends = "nonexistent"
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let err = Config::from_file(file, vec![]).unwrap_err().to_string();
        assert!(err.contains("nonexistent"), "unexpected error: {err}");
    }

    #[test]
    fn standalone_provider_requires_base_url_and_model() {
        let no_url: ConfigFile = toml::from_str(
            r#"
[providers.custom]
model = "m"
"#,
        )
        .unwrap();
        assert!(Config::from_file(no_url, vec![])
            .unwrap_err()
            .to_string()
            .contains("base_url"));

        let no_model: ConfigFile = toml::from_str(
            r#"
[providers.custom]
base_url = "http://localhost:8000/v1"
"#,
        )
        .unwrap();
        assert!(Config::from_file(no_model, vec![])
            .unwrap_err()
            .to_string()
            .contains("model"));
    }

    #[test]
    fn disabled_provider_status_and_candidate_rejection() {
        let toml = r#"
[providers.local]
enabled = false
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert_eq!(cfg.providers["local"].status(), ProviderStatus::Disabled);
        assert!(!cfg.providers["local"].is_ready());
        let err = cfg.candidates(Some("local")).unwrap_err().to_string();
        assert!(err.contains("disabled"), "unexpected error: {err}");
    }

    #[test]
    fn defining_local_section_enables_local() {
        let toml = r#"
[providers.local]
base_url = "http://127.0.0.1:30000/v1"
"#;
        let file: ConfigFile = toml::from_str(toml).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert_eq!(cfg.providers["local"].status(), ProviderStatus::Ready);
        assert!(cfg.providers["local"].enabled);
    }

    #[test]
    fn starter_config_does_not_enable_local() {
        let file: ConfigFile = toml::from_str(STARTER_CONFIG).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        if env::var("MERCURY_LOCAL_URL").is_err() {
            assert!(!cfg.providers["local"].enabled);
            assert!(!cfg.providers["local"].is_ready());
        }
    }

    #[test]
    fn fallback_mentioning_local_does_not_configure_local() {
        let file: ConfigFile =
            toml::from_str(r#"fallback = ["local", "zenmux", "openrouter"]"#).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        if env::var("MERCURY_LOCAL_URL").is_err() {
            assert!(!cfg.providers["local"].enabled);
        }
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
}
