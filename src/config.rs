//! Configuration: built-in provider presets, merged with an optional global
//! config (`~/.config/mercury/config.toml`) and an optional project config
//! (`./.mercury.toml`, searched upward from the working directory).
//!
//! Every provider speaks the OpenAI-compatible `/chat/completions` protocol, so
//! anything from a local SGLang server running a diffusion LLM to OpenRouter
//! can be plugged in without code changes.

use std::collections::{btree_map::Entry, BTreeMap};
use std::env;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::keys::KeySource;
use crate::{ProviderNotConfiguredError, UsageError};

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
    /// Custom HTTP headers sent on every request to this provider.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// HTTP header name used to send the API key (default: `Authorization`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_header: Option<String>,
    /// Prefix prepended to the API key in `auth_header`
    /// (default: `"Bearer "` for `Authorization`, `""` for a custom `auth_header`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_prefix: Option<String>,
}

impl Provider {
    /// Resolve the active API key and its source (`env` takes precedence over `keys.json`).
    pub fn api_key_with_source(&self) -> Option<(String, KeySource)> {
        let name = self.api_key_env.as_deref()?;
        if let Some(val) = env::var(name).ok().filter(|v| !v.trim().is_empty()) {
            return Some((val, KeySource::Env));
        }
        crate::keys::lookup_key(name).map(|v| (v, KeySource::Store))
    }

    pub fn api_key(&self) -> Option<String> {
        self.api_key_with_source().map(|(v, _)| v)
    }

    pub fn api_key_source(&self) -> Option<KeySource> {
        self.api_key_with_source().map(|(_, src)| src)
    }

    /// HTTP header name used to transmit the API key.
    pub fn effective_auth_header(&self) -> &str {
        self.auth_header.as_deref().unwrap_or("Authorization")
    }

    /// Prefix prepended to the API key in `effective_auth_header()`.
    /// Defaults to `"Bearer "` when using `Authorization`, and `""` for custom auth headers.
    pub fn effective_auth_prefix(&self) -> &str {
        if let Some(prefix) = self.auth_prefix.as_deref() {
            return prefix;
        }
        match self.auth_header.as_deref() {
            None => "Bearer ",
            Some(h) if h.eq_ignore_ascii_case("authorization") => "Bearer ",
            Some(_) => "",
        }
    }

    /// Collect all secret values configured on this provider (API key plus
    /// values of custom headers whose names match `is_secret_key`).
    pub fn secret_values(&self) -> Vec<String> {
        let mut secrets = Vec::new();
        if let Some(key) = self.api_key() {
            secrets.push(key);
        }
        secrets.extend(self.header_secret_values());
        secrets
    }

    /// Values of secret-named custom headers (and their bare token after a
    /// `Bearer`/`Basic`/`Token`/`ApiKey` scheme), for redaction.
    pub fn header_secret_values(&self) -> Vec<String> {
        let mut secrets = Vec::new();
        for (k, v) in &self.headers {
            if is_secret_key(k) && !v.trim().is_empty() {
                secrets.push(v.clone());
                if let Some((scheme, rest)) = v.split_once(char::is_whitespace) {
                    let rest = rest.trim();
                    if rest.len() >= 4
                        && (scheme.eq_ignore_ascii_case("bearer")
                            || scheme.eq_ignore_ascii_case("basic")
                            || scheme.eq_ignore_ascii_case("token")
                            || scheme.eq_ignore_ascii_case("apikey"))
                    {
                        secrets.push(rest.to_string());
                    }
                }
            }
        }
        secrets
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

    /// Apply a CLI `--model` override. No-op when `model` is absent or matches
    /// the configured model. When switching models, preserves explicit zero
    /// pricing (e.g. local servers), clears non-zero pricing so stale rates are
    /// not applied to another model, and recomputes `diffusion`.
    pub fn apply_model_override(&mut self, model: Option<&str>) {
        let Some(m) = model.filter(|m| self.model != *m) else {
            return;
        };
        if !(self.price_in_per_mtok == Some(0.0) && self.price_out_per_mtok == Some(0.0)) {
            self.price_in_per_mtok = None;
            self.price_out_per_mtok = None;
        }
        self.model = m.to_string();
        self.diffusion = looks_like_diffusion(m);
    }
}

/// Readiness state of a configured provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderReadiness {
    Ready,
    NotConfigured,
    MissingKey,
}

impl ProviderReadiness {
    pub fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }

    /// Machine-readable status code and setup hint for unready providers.
    /// Returns `None` when the provider is ready.
    pub fn unready_status(self, provider: &Provider) -> Option<(&'static str, String)> {
        match self {
            Self::Ready => None,
            Self::NotConfigured => Some((
                "not_configured",
                "set MERCURY_LOCAL_URL or add [providers.local] in config".to_string(),
            )),
            Self::MissingKey => {
                let var = provider.api_key_env.as_deref().unwrap_or("");
                Some((
                    "missing_key",
                    format!("set ${var} or run `mercury keys set {var}`"),
                ))
            }
        }
    }
}

/// Partial provider definition from a config file. Every field is optional so
/// global and project configs can override or extend presets and lower layers.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProviderOverride {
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, BTreeMap<String, toml::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_usage_cost: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_header: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_prefix: Option<String>,
}

fn merge_headers(base: &mut BTreeMap<String, String>, over: BTreeMap<String, String>) {
    if over.is_empty() {
        return;
    }
    let over_keys: Vec<String> = over.keys().cloned().collect();
    base.retain(|existing, _| !over_keys.iter().any(|k| existing.eq_ignore_ascii_case(k)));
    base.extend(over);
}

fn resolve_api_key_env(override_val: Option<String>, inherited: Option<String>) -> Option<String> {
    match override_val {
        Some(s) if s.trim().is_empty() => None,
        Some(s) => Some(s),
        None => inherited,
    }
}

impl ProviderOverride {
    fn merge(&mut self, over: Self) {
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
        if over.timeout_secs.is_some() {
            self.timeout_secs = over.timeout_secs;
        }
        if over.request_usage_cost.is_some() {
            self.request_usage_cost = over.request_usage_cost;
        }
        if over.auth_header.is_some() {
            self.auth_header = over.auth_header;
        }
        if over.auth_prefix.is_some() {
            self.auth_prefix = over.auth_prefix;
        }
        merge_headers(&mut self.headers, over.headers);
        self.extra.extend(over.extra);
        for (profile, fields) in over.profiles {
            self.profiles.entry(profile).or_default().extend(fields);
        }
    }

    fn apply_to(self, mut base: Provider) -> Provider {
        let model_changed = self.model.as_deref().is_some_and(|m| m != base.model);
        if let Some(base_url) = self.base_url {
            base.base_url = base_url;
        }
        if let Some(model) = self.model {
            base.model = model;
        }
        base.api_key_env = resolve_api_key_env(self.api_key_env, base.api_key_env);
        if let Some(diffusion) = self.diffusion {
            base.diffusion = diffusion;
        }
        if model_changed {
            base.price_in_per_mtok = self.price_in_per_mtok;
            base.price_out_per_mtok = self.price_out_per_mtok;
        } else {
            if self.price_in_per_mtok.is_some() {
                base.price_in_per_mtok = self.price_in_per_mtok;
            }
            if self.price_out_per_mtok.is_some() {
                base.price_out_per_mtok = self.price_out_per_mtok;
            }
        }
        base.extra.extend(self.extra);
        for (profile, fields) in self.profiles {
            base.profiles.entry(profile).or_default().extend(fields);
        }
        if self.timeout_secs.is_some() {
            base.timeout_secs = self.timeout_secs;
        }
        if let Some(request_usage_cost) = self.request_usage_cost {
            base.request_usage_cost = request_usage_cost;
        }
        merge_headers(&mut base.headers, self.headers);
        if self.auth_header.is_some() {
            base.auth_header = self.auth_header;
        }
        if self.auth_prefix.is_some() {
            base.auth_prefix = self.auth_prefix;
        }
        base
    }

    fn into_provider(self, name: &str) -> Result<Provider> {
        let base_url = self
            .base_url
            .with_context(|| format!("provider `{name}` is missing required field `base_url`"))?;
        let model = self
            .model
            .with_context(|| format!("provider `{name}` is missing required field `model`"))?;
        Ok(Provider {
            base_url,
            model,
            api_key_env: resolve_api_key_env(self.api_key_env, None),
            diffusion: self.diffusion.unwrap_or(false),
            price_in_per_mtok: self.price_in_per_mtok,
            price_out_per_mtok: self.price_out_per_mtok,
            extra: self.extra,
            profiles: self.profiles,
            timeout_secs: self.timeout_secs,
            request_usage_cost: self.request_usage_cost.unwrap_or(false),
            headers: self.headers,
            auth_header: self.auth_header,
            auth_prefix: self.auth_prefix,
        })
    }
}

/// Controls whether prompt and response text are persisted in request logs.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LogContentMode {
    /// Metadata only (model, provider, tokens, cost, timing); no prompt or response text.
    #[default]
    None,
    Preview,
    Full,
}

impl std::fmt::Display for LogContentMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::Preview => "preview",
            Self::Full => "full",
        })
    }
}

/// Partial `[logging]` table from a config file.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct LoggingConfigOverride {
    /// Enable or disable append-only JSONL request logging (default: true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Override the default JSONL log file path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// Capture mode for prompt/response text: `"none"` (default, metadata only), `"preview"`, or `"full"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<LogContentMode>,
    /// Maximum characters stored for prompt/response when `content = "preview"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_chars: Option<usize>,
}

impl LoggingConfigOverride {
    fn merge(&mut self, over: Self) {
        if over.enabled.is_some() {
            self.enabled = over.enabled;
        }
        if over.path.is_some() {
            self.path = over.path;
        }
        if over.content.is_some() {
            self.content = over.content;
        }
        if over.max_chars.is_some() {
            self.max_chars = over.max_chars;
        }
    }
}

/// Resolved request logging configuration.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct LoggingConfig {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    pub content: LogContentMode,
    pub max_chars: usize,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: None,
            content: LogContentMode::None,
            max_chars: 512,
        }
    }
}

/// Reusable prompt template defined under `[templates.<name>]` in config.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TemplateConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_instructions: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub defaults: BTreeMap<String, String>,
}

/// Partial `[cache]` table from a config file.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CacheConfigOverride {
    /// Enable or disable the opt-in disk response cache (default: false).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Override cache directory path (default: `$XDG_CACHE_HOME/mercury/responses` or `$HOME/.cache/mercury/responses`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    /// Cache entry TTL in seconds (default: 1_209_600 = 14 days; 0 disables expiration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
}

impl CacheConfigOverride {
    fn merge(&mut self, over: Self) {
        if over.enabled.is_some() {
            self.enabled = over.enabled;
        }
        if over.dir.is_some() {
            self.dir = over.dir;
        }
        if over.ttl_secs.is_some() {
            self.ttl_secs = over.ttl_secs;
        }
    }
}

/// Resolved disk response cache configuration.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CacheConfig {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    pub ttl_secs: u64,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dir: None,
            ttl_secs: crate::cache::DEFAULT_CACHE_TTL_SECS,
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
    /// Append-only JSONL request log settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logging: Option<LoggingConfigOverride>,
    /// Opt-in disk response cache settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<CacheConfigOverride>,
    /// Persistent project or user instructions appended to system prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Path to a file containing persistent instructions (resolved relative to this config file).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_file: Option<String>,
    /// Refuse to write if any target file has uncommitted or untracked git changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub require_clean_git: Option<bool>,
    /// Automatically stage and commit written files after verified writes (default: false).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_commit: Option<bool>,
    /// Save pre-write undo snapshots on `--write` runs (default: true).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo: Option<bool>,
    /// Keep `mercury gen` conversation history on disk for `--continue` /
    /// `--cid` (default: false; nothing is saved unless this is turned on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<bool>,
    /// Model aliases mapping short names to `provider:model` or bare `model` targets.
    /// An empty string value unsets a lower-layer or built-in alias.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderOverride>,
    /// Named prompt templates (`[templates.<name>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub templates: BTreeMap<String, TemplateConfig>,
}

/// Origin layer of an effective configuration value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigSource {
    Preset,
    Global,
    Project,
    Explicit,
    Env,
}

impl std::fmt::Display for ConfigSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Preset => "preset",
            Self::Global => "global",
            Self::Project => "project",
            Self::Explicit => "explicit",
            Self::Env => "env",
        })
    }
}

/// Effective configuration after merging presets, files and environment.
#[derive(Debug, Clone, Serialize)]
pub struct Config {
    pub default: String,
    pub fallback: Vec<String>,
    pub concurrency: usize,
    pub max_cost_usd: Option<f64>,
    pub logging: LoggingConfig,
    pub cache: CacheConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions_file: Option<String>,
    pub require_clean_git: bool,
    pub auto_commit: bool,
    pub undo: bool,
    /// Whether `mercury gen` keeps conversation history on disk (default: false).
    pub history: bool,
    /// Effective model aliases (`name` -> `provider:model` or bare `model`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    pub providers: BTreeMap<String, Provider>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub templates: BTreeMap<String, TemplateConfig>,
    #[serde(skip)]
    pub sources: Vec<PathBuf>,
    /// The user configured the `local` provider.
    #[serde(skip)]
    pub local_configured: bool,
    /// Effective origin layer for each top-level setting and provider field.
    #[serde(skip)]
    pub setting_sources: BTreeMap<String, ConfigSource>,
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

fn normalize_env_value(val: Option<String>) -> Option<String> {
    val.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

pub(crate) fn non_empty_env(name: &str) -> Option<String> {
    normalize_env_value(env::var(name).ok())
}

fn mercury_config_env() -> Option<PathBuf> {
    non_empty_env("MERCURY_CONFIG").map(PathBuf::from)
}

fn local_url_env() -> Option<String> {
    non_empty_env("MERCURY_LOCAL_URL")
}

/// Returns true when `MERCURY_NO_LOG` is set to a truthy value (`1`, `true`, `yes`, `on`).
pub fn no_log_env() -> bool {
    env::var("MERCURY_NO_LOG").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn log_file_env() -> Option<String> {
    non_empty_env("MERCURY_LOG_FILE")
}

/// Parses `MERCURY_CACHE` as an optional boolean (`1`/`true`/`yes`/`on` => `Some(true)`,
/// `0`/`false`/`no`/`off` => `Some(false)`, unset or empty => `None`).
pub fn cache_env() -> Option<bool> {
    let val = non_empty_env("MERCURY_CACHE")?;
    match val.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn cache_dir_env() -> Option<String> {
    non_empty_env("MERCURY_CACHE_DIR")
}

/// Returns true when a USD budget limit is a finite number strictly greater than 0.
pub fn is_valid_positive_usd(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// Validate that a USD budget limit is a finite number strictly greater than 0.
pub fn validate_positive_usd(value: f64, label: &str) -> Result<f64> {
    if !is_valid_positive_usd(value) {
        bail!("{label} must be a finite number greater than 0");
    }
    Ok(value)
}

fn validate_non_negative_price(name: &str, field: &str, value: Option<f64>) -> Result<()> {
    if let Some(price) = value {
        if !price.is_finite() || price < 0.0 {
            bail!(
                "provider `{name}` has invalid `{field}`: must be a finite number greater than or equal to 0"
            );
        }
    }
    Ok(())
}

fn validate_header_name(
    provider_name: &str,
    field: &str,
    raw: &str,
) -> Result<reqwest::header::HeaderName> {
    if raw.trim().is_empty() {
        bail!("provider `{provider_name}` has empty header name in `{field}`");
    }
    let parsed = reqwest::header::HeaderName::from_bytes(raw.as_bytes()).with_context(|| {
        format!("provider `{provider_name}` has invalid header name `{raw}` in `{field}`")
    })?;
    if parsed == reqwest::header::HOST || parsed == reqwest::header::CONTENT_LENGTH {
        bail!(
            "provider `{provider_name}` cannot set reserved transport header `{raw}` in `{field}`"
        );
    }
    Ok(parsed)
}

fn validate_provider(name: &str, provider: &Provider) -> Result<()> {
    let base_url = provider.base_url.trim();
    if base_url.is_empty() {
        bail!("provider `{name}` has empty `base_url`");
    }
    if !base_url.starts_with("http://") && !base_url.starts_with("https://") {
        bail!(
            "provider `{name}` has invalid `base_url` `{base_url}`: must start with `http://` or `https://`"
        );
    }
    if provider.model.trim().is_empty() {
        bail!("provider `{name}` has empty `model`");
    }
    if provider.timeout_secs == Some(0) {
        bail!("provider `{name}` has invalid `timeout_secs`: must be greater than 0");
    }
    validate_non_negative_price(name, "price_in_per_mtok", provider.price_in_per_mtok)?;
    validate_non_negative_price(name, "price_out_per_mtok", provider.price_out_per_mtok)?;
    let mut seen_headers = std::collections::HashSet::new();
    for (header_name, header_val) in &provider.headers {
        let parsed = validate_header_name(name, "headers", header_name)?;
        if !seen_headers.insert(parsed.as_str().to_string()) {
            bail!(
                "provider `{name}` defines duplicate HTTP header `{header_name}` (header names are case-insensitive)"
            );
        }
        reqwest::header::HeaderValue::from_str(header_val).with_context(|| {
            format!("provider `{name}` has invalid HTTP header value for `{header_name}`")
        })?;
    }
    if let Some(ref auth_header) = provider.auth_header {
        validate_header_name(name, "auth_header", auth_header)?;
    }
    if let Some(ref auth_prefix) = provider.auth_prefix {
        reqwest::header::HeaderValue::from_str(auth_prefix)
            .with_context(|| format!("provider `{name}` has invalid `auth_prefix`"))?;
    }
    Ok(())
}

const DEFAULT_LOCAL_MODEL: &str = "inclusionAI/LLaDA2.1-mini";
const DEFAULT_ZENMUX_MODEL: &str = "inclusionai/llada2.1-flash";
const DEFAULT_OPENROUTER_MODEL: &str = "deepseek/deepseek-v4-flash";

/// Built-in model aliases derived from the built-in provider presets.
pub fn preset_aliases() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("mini".to_string(), format!("local:{DEFAULT_LOCAL_MODEL}")),
        (
            "flash".to_string(),
            format!("zenmux:{DEFAULT_ZENMUX_MODEL}"),
        ),
        (
            "deepseek".to_string(),
            format!("openrouter:{DEFAULT_OPENROUTER_MODEL}"),
        ),
    ])
}

/// Parse an alias target into `(optional_provider, model)`, validating that any
/// `provider:model` prefix refers to a configured provider and has a non-empty model.
fn parse_alias_target<'a>(
    providers: &BTreeMap<String, Provider>,
    alias: &str,
    target: &'a str,
) -> Result<(Option<&'a str>, &'a str)> {
    if let Some((prefix, rest)) = target.split_once(':') {
        if providers.contains_key(prefix) {
            if rest.trim().is_empty() || rest != rest.trim() {
                return Err(UsageError::new(format!(
                    "config alias `{alias}` has invalid target `{target}`: model id after `{prefix}:` cannot be empty or have surrounding whitespace"
                ))
                .into());
            }
            return Ok((Some(prefix), rest));
        }
        if prefix.is_empty() {
            return Err(UsageError::new(format!(
                "config alias `{alias}` has invalid target `{target}`: provider prefix before `:` cannot be empty"
            ))
            .into());
        }
        if !prefix.contains('/') {
            return Err(UsageError::new(format!(
                "config alias `{alias}` references unknown provider `{prefix}` (see `mercury providers`)"
            ))
            .into());
        }
    }
    Ok((None, target))
}

fn validate_layer_aliases(aliases: &BTreeMap<String, String>) -> Result<()> {
    for (name, target) in aliases {
        if name.trim().is_empty() {
            return Err(UsageError::new("config `[aliases]` contains an empty alias name").into());
        }
        if !target.is_empty() && target.trim().is_empty() {
            return Err(UsageError::new(format!(
                "config alias `{name}` has whitespace-only target (use \"\" to unset an alias)"
            ))
            .into());
        }
    }
    Ok(())
}

/// Built-in providers. Diffusion backends come first: they are why this tool exists.
pub fn presets() -> BTreeMap<String, Provider> {
    let local_url = local_url_env();
    let local_model = env::var("MERCURY_LOCAL_MODEL")
        .ok()
        .filter(|m| !m.is_empty());
    presets_with_env(local_url.as_deref(), local_model.as_deref())
}

fn presets_with_env(
    local_url: Option<&str>,
    local_model: Option<&str>,
) -> BTreeMap<String, Provider> {
    let mut map = BTreeMap::new();
    // Local diffusion LLM, e.g. `python -m sglang.launch_server --model-path
    // inclusionAI/LLaDA2.1-mini --dllm-algorithm LowConfidence --port 30000`.
    // Also works unchanged for vLLM, llama.cpp `llama-server`, LM Studio or Ollama
    // (`http://127.0.0.1:11434/v1`) with an autoregressive model.
    let local_model = local_model
        .map(str::to_string)
        .unwrap_or_else(|| DEFAULT_LOCAL_MODEL.to_string());
    map.insert(
        "local".to_string(),
        Provider {
            base_url: local_url
                .map(str::to_string)
                .unwrap_or_else(|| "http://127.0.0.1:30000/v1".to_string()),
            diffusion: looks_like_diffusion(&local_model),
            model: local_model,
            api_key_env: None,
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
    // Hosted diffusion LLM (LLaDA 2.1 flash) through ZenMux's OpenAI-compatible API.
    map.insert(
        "zenmux".to_string(),
        Provider {
            base_url: "https://zenmux.ai/api/v1".to_string(),
            model: DEFAULT_ZENMUX_MODEL.to_string(),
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
    // Cheap, fast autoregressive fallback. OpenRouter reports the real cost per call.
    map.insert(
        "openrouter".to_string(),
        Provider {
            base_url: "https://openrouter.ai/api/v1".to_string(),
            model: DEFAULT_OPENROUTER_MODEL.to_string(),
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
    if let Some(over_logging) = over.logging {
        match &mut base.logging {
            Some(base_logging) => base_logging.merge(over_logging),
            None => base.logging = Some(over_logging),
        }
    }
    if let Some(over_cache) = over.cache {
        match &mut base.cache {
            Some(base_cache) => base_cache.merge(over_cache),
            None => base.cache = Some(over_cache),
        }
    }
    if over.instructions.is_some() || over.instructions_file.is_some() {
        base.instructions = over.instructions;
        base.instructions_file = over.instructions_file;
    }
    if over.require_clean_git.is_some() {
        base.require_clean_git = over.require_clean_git;
    }
    if over.auto_commit.is_some() {
        base.auto_commit = over.auto_commit;
    }
    if over.undo.is_some() {
        base.undo = over.undo;
    }
    if over.history.is_some() {
        base.history = over.history;
    }
    for (name, target) in over.aliases {
        base.aliases.insert(name, target);
    }
    for (name, override_cfg) in over.providers {
        match base.providers.entry(name) {
            Entry::Occupied(mut e) => e.get_mut().merge(override_cfg),
            Entry::Vacant(e) => {
                e.insert(override_cfg);
            }
        }
    }
    for (name, template) in over.templates {
        base.templates.insert(name, template);
    }
}

pub(crate) fn home_dir_with<F>(get_var: F) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    normalize_env_value(get_var("HOME"))
        .or_else(|| normalize_env_value(get_var("USERPROFILE")))
        .map(PathBuf::from)
}

pub(crate) fn home_dir() -> Option<PathBuf> {
    home_dir_with(|name| env::var(name).ok())
}

pub(crate) fn xdg_config_dir_with<F>(get_var: F) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(xdg) = normalize_env_value(get_var("XDG_CONFIG_HOME")) {
        return Some(PathBuf::from(xdg));
    }
    home_dir_with(get_var).map(|home| home.join(".config"))
}

pub(crate) fn xdg_config_dir() -> Option<PathBuf> {
    xdg_config_dir_with(|name| env::var(name).ok())
}

pub fn global_config_path() -> Option<PathBuf> {
    if let Some(p) = mercury_config_env() {
        return Some(p);
    }
    Some(xdg_config_dir()?.join("mercury").join("config.toml"))
}

/// Default state directory following `XDG_STATE_HOME` or `$HOME/.local/state/mercury`
/// (`%USERPROFILE%\.local\state\mercury` on Windows).
pub fn default_state_dir() -> Option<PathBuf> {
    if let Some(xdg) = non_empty_env("XDG_STATE_HOME") {
        return Some(PathBuf::from(xdg).join("mercury"));
    }
    let home = home_dir()?;
    Some(home.join(".local").join("state").join("mercury"))
}

/// Default undo snapshot directory (`$XDG_STATE_HOME/mercury/undo` or
/// `$HOME/.local/state/mercury/undo`).
pub fn default_undo_dir() -> Option<PathBuf> {
    default_state_dir().map(|dir| dir.join("undo"))
}

/// Default JSONL request log path following `MERCURY_LOG_FILE`, `XDG_STATE_HOME`,
/// or `$HOME/.local/state/mercury/logs.jsonl` (`%USERPROFILE%` on Windows).
pub fn default_log_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("MERCURY_LOG_FILE") {
        if !p.trim().is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    default_state_dir().map(|dir| dir.join("logs.jsonl"))
}

/// Default JSONL conversation store path following `MERCURY_CONVERSATIONS_FILE`,
/// `XDG_STATE_HOME`, or `$HOME/.local/state/mercury/conversations.jsonl`
/// (`%USERPROFILE%` on Windows).
pub fn default_conversations_path() -> Option<PathBuf> {
    if let Some(p) = non_empty_env("MERCURY_CONVERSATIONS_FILE") {
        return Some(PathBuf::from(p));
    }
    default_state_dir().map(|dir| dir.join("conversations.jsonl"))
}

/// Resolve the effective JSONL conversation store path, expanding leading `~/`
/// on `MERCURY_CONVERSATIONS_FILE`.
pub fn resolve_conversations_path() -> Result<Option<PathBuf>> {
    if let Some(p) = non_empty_env("MERCURY_CONVERSATIONS_FILE") {
        return Ok(Some(resolve_config_path(
            &p,
            None,
            "MERCURY_CONVERSATIONS_FILE",
        )?));
    }
    Ok(default_state_dir().map(|dir| dir.join("conversations.jsonl")))
}

/// Default response cache directory following `MERCURY_CACHE_DIR`,
/// `XDG_CACHE_HOME`, or `$HOME/.cache/mercury/responses`
/// (`%USERPROFILE%\.cache\mercury\responses` on Windows).
pub fn default_cache_dir() -> Option<PathBuf> {
    if let Some(p) = non_empty_env("MERCURY_CACHE_DIR") {
        return Some(PathBuf::from(p));
    }
    if let Some(xdg) = non_empty_env("XDG_CACHE_HOME") {
        return Some(PathBuf::from(xdg).join("mercury").join("responses"));
    }
    let home = home_dir()?;
    Some(home.join(".cache").join("mercury").join("responses"))
}

fn resolve_path_with_override(
    env_var: &str,
    configured: Option<&Path>,
    config_label: &str,
    default: impl FnOnce() -> Option<PathBuf>,
) -> Result<Option<PathBuf>> {
    if let Some(p) = non_empty_env(env_var) {
        return Ok(Some(resolve_config_path(&p, None, env_var)?));
    }
    if let Some(p) = configured {
        let raw = p.to_string_lossy();
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(Some(resolve_config_path(trimmed, None, config_label)?));
        }
    }
    Ok(default())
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

fn resolve_relative_path(raw: &str, base_dir: Option<&Path>) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    let Some(dir) = base_dir.filter(|d| !d.as_os_str().is_empty()) else {
        return path.to_path_buf();
    };
    let mut out = dir.to_path_buf();
    for component in path.components() {
        if matches!(component, std::path::Component::CurDir) {
            continue;
        }
        out.push(component);
    }
    out
}

fn expand_tilde_with_home(raw: &str, home: Option<&Path>, field: &str) -> Result<Option<PathBuf>> {
    let rest = if raw == "~" {
        Some("")
    } else {
        raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\"))
    };
    let Some(rest) = rest else {
        return Ok(None);
    };
    let home = home.ok_or_else(|| {
        anyhow::anyhow!(
            "cannot expand `{raw}` in {field}: neither HOME nor USERPROFILE is set (set HOME/USERPROFILE or use an absolute or relative path)"
        )
    })?;
    let rest = rest.trim_start_matches(['/', '\\']);
    if rest.is_empty() {
        Ok(Some(home.to_path_buf()))
    } else {
        Ok(Some(resolve_relative_path(rest, Some(home))))
    }
}

fn resolve_config_path_with_home(
    raw: &str,
    base_dir: Option<&Path>,
    home: Option<&Path>,
    field: &str,
) -> Result<PathBuf> {
    if let Some(expanded) = expand_tilde_with_home(raw, home, field)? {
        return Ok(expanded);
    }
    Ok(resolve_relative_path(raw, base_dir))
}

fn resolve_config_path(raw: &str, base_dir: Option<&Path>, field: &str) -> Result<PathBuf> {
    let home = home_dir();
    resolve_config_path_with_home(raw, base_dir, home.as_deref(), field)
}

fn resolve_layer_paths(cfg: &mut ConfigFile, base_dir: Option<&Path>) -> Result<()> {
    if let Some(raw) = cfg.instructions_file.as_deref() {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let resolved = resolve_config_path(trimmed, base_dir, "instructions_file")?;
            cfg.instructions_file = Some(resolved.to_string_lossy().into_owned());
        }
    }
    if let Some(logging) = cfg.logging.as_mut() {
        if let Some(raw_path) = logging.path.as_ref() {
            let raw = raw_path.to_string_lossy();
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                logging.path = None;
            } else {
                logging.path = Some(resolve_config_path(trimmed, base_dir, "[logging].path")?);
            }
        }
    }
    for (name, tpl) in &mut cfg.templates {
        if let Some(raw) = tpl.schema.as_deref().map(str::trim) {
            if !raw.is_empty() && !raw.starts_with('{') {
                let resolved =
                    resolve_config_path(raw, base_dir, &format!("templates.{name}.schema"))?;
                tpl.schema = Some(resolved.to_string_lossy().into_owned());
            }
        }
    }
    if let Some(cache) = cfg.cache.as_mut() {
        if let Some(raw_dir) = cache.dir.as_ref() {
            let raw = raw_dir.to_string_lossy();
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                cache.dir = None;
            } else {
                cache.dir = Some(resolve_config_path(trimmed, base_dir, "[cache].dir")?);
            }
        }
    }
    Ok(())
}

fn read_file(path: &Path) -> Result<ConfigFile> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading config {}", path.display()))?;
    let mut cfg: ConfigFile =
        toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))?;
    resolve_layer_paths(&mut cfg, path.parent())?;
    Ok(cfg)
}

fn record_layer_sources(
    setting_sources: &mut BTreeMap<String, ConfigSource>,
    file: &ConfigFile,
    source: ConfigSource,
) {
    if file.default.is_some() {
        setting_sources.insert("default".to_string(), source);
    }
    if file.fallback.is_some() {
        setting_sources.insert("fallback".to_string(), source);
    }
    if file.concurrency.is_some() {
        setting_sources.insert("concurrency".to_string(), source);
    }
    if file.max_cost_usd.is_some() {
        setting_sources.insert("max_cost_usd".to_string(), source);
    }
    if let Some(logging) = &file.logging {
        if logging.enabled.is_some() {
            setting_sources.insert("logging.enabled".to_string(), source);
        }
        if let Some(p) = &logging.path {
            if p.as_os_str().is_empty() {
                setting_sources.insert("logging.path".to_string(), ConfigSource::Preset);
            } else {
                setting_sources.insert("logging.path".to_string(), source);
            }
        }
        if logging.content.is_some() {
            setting_sources.insert("logging.content".to_string(), source);
        }
        if logging.max_chars.is_some() {
            setting_sources.insert("logging.max_chars".to_string(), source);
        }
    }
    if let Some(cache) = &file.cache {
        if cache.enabled.is_some() {
            setting_sources.insert("cache.enabled".to_string(), source);
        }
        if let Some(d) = &cache.dir {
            if d.as_os_str().is_empty() {
                setting_sources.insert("cache.dir".to_string(), ConfigSource::Preset);
            } else {
                setting_sources.insert("cache.dir".to_string(), source);
            }
        }
        if cache.ttl_secs.is_some() {
            setting_sources.insert("cache.ttl_secs".to_string(), source);
        }
    }
    if file.instructions.is_some() || file.instructions_file.is_some() {
        if file.instructions.is_some() {
            setting_sources.insert("instructions".to_string(), source);
        } else {
            setting_sources.remove("instructions");
        }
        if file.instructions_file.is_some() {
            setting_sources.insert("instructions_file".to_string(), source);
        } else {
            setting_sources.remove("instructions_file");
        }
    }
    if file.require_clean_git.is_some() {
        setting_sources.insert("require_clean_git".to_string(), source);
    }
    if file.auto_commit.is_some() {
        setting_sources.insert("auto_commit".to_string(), source);
    }
    if file.undo.is_some() {
        setting_sources.insert("undo".to_string(), source);
    }
    if file.history.is_some() {
        setting_sources.insert("history".to_string(), source);
    }
    for (name, target) in &file.aliases {
        let key = format!("aliases.{name}");
        if target.is_empty() {
            setting_sources.remove(&key);
        } else {
            setting_sources.insert(key, source);
        }
    }
    for (name, p) in &file.providers {
        setting_sources.insert(format!("providers.{name}"), source);
        let fields = [
            ("base_url", p.base_url.is_some()),
            ("model", p.model.is_some()),
            ("api_key_env", p.api_key_env.is_some()),
            ("diffusion", p.diffusion.is_some()),
            ("price_in_per_mtok", p.price_in_per_mtok.is_some()),
            ("price_out_per_mtok", p.price_out_per_mtok.is_some()),
            ("timeout_secs", p.timeout_secs.is_some()),
            ("request_usage_cost", p.request_usage_cost.is_some()),
            ("headers", !p.headers.is_empty()),
            ("auth_header", p.auth_header.is_some()),
            ("auth_prefix", p.auth_prefix.is_some()),
            ("extra", !p.extra.is_empty()),
            ("profiles", !p.profiles.is_empty()),
        ];
        for (field, present) in fields {
            if present {
                setting_sources.insert(format!("providers.{name}.{field}"), source);
            }
        }
    }
    for name in file.templates.keys() {
        setting_sources.insert(format!("templates.{name}"), source);
    }
}

impl Config {
    /// Load presets + global config + project config (+ an explicit file, if given).
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let mut layers = Vec::new();
        if let Some(path) = explicit {
            layers.push((
                ConfigSource::Explicit,
                Some(path.to_path_buf()),
                read_file(path)?,
            ));
        } else {
            if let Some(env_path) = mercury_config_env() {
                layers.push((
                    ConfigSource::Global,
                    Some(env_path.clone()),
                    read_file(&env_path)?,
                ));
            } else if let Some(global) = global_config_path().filter(|p| p.is_file()) {
                layers.push((
                    ConfigSource::Global,
                    Some(global.clone()),
                    read_file(&global)?,
                ));
            }
            if let Ok(cwd) = env::current_dir() {
                if let Some(project) = find_project_config(&cwd) {
                    layers.push((
                        ConfigSource::Project,
                        Some(project.clone()),
                        read_file(&project)?,
                    ));
                }
            }
        }
        let env_provider = env::var("MERCURY_PROVIDER").ok().filter(|s| !s.is_empty());
        let env_local_url = local_url_env();
        let env_local_model = env::var("MERCURY_LOCAL_MODEL")
            .ok()
            .filter(|s| !s.is_empty());
        let env_no_log = no_log_env();
        let env_log_file = log_file_env();
        Self::from_layers_with_env(
            layers,
            env_provider.as_deref(),
            env_local_url.as_deref(),
            env_local_model.as_deref(),
            env_no_log,
            env_log_file.as_deref(),
        )
    }

    pub fn from_file(file: ConfigFile, sources: Vec<PathBuf>) -> Result<Self> {
        let env_provider = env::var("MERCURY_PROVIDER").ok().filter(|s| !s.is_empty());
        let env_local_url = local_url_env();
        let env_local_model = env::var("MERCURY_LOCAL_MODEL")
            .ok()
            .filter(|s| !s.is_empty());
        let env_no_log = no_log_env();
        let env_log_file = log_file_env();
        let mut cfg = Self::from_layers_with_env(
            vec![(ConfigSource::Explicit, None, file)],
            env_provider.as_deref(),
            env_local_url.as_deref(),
            env_local_model.as_deref(),
            env_no_log,
            env_log_file.as_deref(),
        )?;
        cfg.sources = sources;
        Ok(cfg)
    }

    fn from_layers_with_env(
        layers: Vec<(ConfigSource, Option<PathBuf>, ConfigFile)>,
        env_provider: Option<&str>,
        env_local_url: Option<&str>,
        env_local_model: Option<&str>,
        env_no_log: bool,
        env_log_file: Option<&str>,
    ) -> Result<Self> {
        let mut setting_sources = BTreeMap::new();
        for key in [
            "default",
            "fallback",
            "concurrency",
            "max_cost_usd",
            "require_clean_git",
            "auto_commit",
            "undo",
            "history",
            "logging.enabled",
            "logging.path",
            "logging.content",
            "logging.max_chars",
            "cache.enabled",
            "cache.dir",
            "cache.ttl_secs",
        ] {
            setting_sources.insert(key.to_string(), ConfigSource::Preset);
        }
        let mut providers = presets_with_env(env_local_url, env_local_model);
        for name in providers.keys() {
            setting_sources.insert(format!("providers.{name}"), ConfigSource::Preset);
            for field in [
                "base_url",
                "model",
                "api_key_env",
                "diffusion",
                "price_in_per_mtok",
                "price_out_per_mtok",
                "timeout_secs",
                "request_usage_cost",
            ] {
                setting_sources.insert(format!("providers.{name}.{field}"), ConfigSource::Preset);
            }
        }
        if env_local_url.is_some() {
            setting_sources.insert("providers.local".to_string(), ConfigSource::Env);
            setting_sources.insert("providers.local.base_url".to_string(), ConfigSource::Env);
        }
        if env_local_model.is_some() {
            setting_sources.insert("providers.local".to_string(), ConfigSource::Env);
            setting_sources.insert("providers.local.model".to_string(), ConfigSource::Env);
            setting_sources.insert("providers.local.diffusion".to_string(), ConfigSource::Env);
        }

        let mut aliases = preset_aliases();
        for name in aliases.keys() {
            setting_sources.insert(format!("aliases.{name}"), ConfigSource::Preset);
        }

        let mut merged = ConfigFile::default();
        let mut sources = Vec::new();
        for (layer_source, path, mut layer_file) in layers {
            validate_layer_aliases(&layer_file.aliases)?;
            // Resolve tilde and relative paths (`instructions_file`, `[logging].path`,
            // and `[templates.<name>].schema`) against the config file that declares them.
            resolve_layer_paths(&mut layer_file, path.as_deref().and_then(Path::parent))?;
            record_layer_sources(&mut setting_sources, &layer_file, layer_source);
            merge(&mut merged, layer_file);
            if let Some(p) = path {
                sources.push(p);
            }
        }

        if let Some(limit) = merged.max_cost_usd {
            validate_positive_usd(limit, "config field `max_cost_usd`")?;
        }

        let local_configured = merged.providers.contains_key("local");
        for (name, override_cfg) in merged.providers {
            let resolved = if let Some(preset) = providers.remove(&name) {
                override_cfg.apply_to(preset)
            } else {
                override_cfg.into_provider(&name)?
            };
            providers.insert(name, resolved);
        }
        for (name, provider) in &providers {
            validate_provider(name, provider)?;
        }
        for (name, target) in merged.aliases {
            if target.is_empty() {
                aliases.remove(&name);
            } else {
                let trimmed = target.trim();
                parse_alias_target(&providers, &name, trimmed)?;
                aliases.insert(name, trimmed.to_string());
            }
        }

        let default = if let Some(p) = env_provider.filter(|s| !s.is_empty()) {
            setting_sources.insert("default".to_string(), ConfigSource::Env);
            p.to_string()
        } else {
            merged.default.unwrap_or_else(|| "auto".to_string())
        };
        let fallback = merged.fallback.unwrap_or_else(default_fallback);
        if default == "auto" && fallback.is_empty() {
            bail!("config field `fallback` cannot be empty when `default = \"auto\"`");
        }
        for name in fallback.iter().chain(std::iter::once(&default)) {
            if name != "auto" && !providers.contains_key(name) {
                bail!("config names unknown provider `{name}`");
            }
        }
        let logging_over = merged.logging.unwrap_or_default();
        let defaults = LoggingConfig::default();
        let mut logging = LoggingConfig {
            enabled: logging_over.enabled.unwrap_or(defaults.enabled),
            path: logging_over.path.filter(|p| !p.as_os_str().is_empty()),
            content: logging_over.content.unwrap_or(defaults.content),
            max_chars: logging_over.max_chars.unwrap_or(defaults.max_chars),
        };
        if env_no_log {
            logging.enabled = false;
            setting_sources.insert("logging.enabled".to_string(), ConfigSource::Env);
        }
        if let Some(p) = env_log_file.map(str::trim).filter(|s| !s.is_empty()) {
            logging.path = Some(resolve_config_path(p, None, "MERCURY_LOG_FILE")?);
            setting_sources.insert("logging.path".to_string(), ConfigSource::Env);
        }
        let cache_over = merged.cache.unwrap_or_default();
        let cache_defaults = CacheConfig::default();
        let mut cache = CacheConfig {
            enabled: cache_over.enabled.unwrap_or(cache_defaults.enabled),
            dir: cache_over.dir.filter(|p| !p.as_os_str().is_empty()),
            ttl_secs: cache_over.ttl_secs.unwrap_or(cache_defaults.ttl_secs),
        };
        if let Some(enabled) = cache_env() {
            cache.enabled = enabled;
            setting_sources.insert("cache.enabled".to_string(), ConfigSource::Env);
        }
        if let Some(d) = cache_dir_env() {
            cache.dir = Some(resolve_config_path(&d, None, "MERCURY_CACHE_DIR")?);
            setting_sources.insert("cache.dir".to_string(), ConfigSource::Env);
        }
        let instructions_file = match merged
            .instructions_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(raw) => Some(resolve_config_path(
                raw,
                sources.last().and_then(|p| p.parent()),
                "instructions_file",
            )?),
            None => None,
        };
        let file_instructions = match &instructions_file {
            Some(path) => {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("reading instructions_file {}", path.display()))?;
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            }
            None => None,
        };
        let inline_instructions = merged
            .instructions
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let instructions = match (file_instructions, inline_instructions) {
            (Some(a), Some(b)) => Some(format!("{a}\n\n{b}")),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Ok(Self {
            default,
            fallback,
            concurrency: merged.concurrency.unwrap_or(8).max(1),
            max_cost_usd: merged.max_cost_usd,
            logging,
            cache,
            instructions,
            instructions_file: instructions_file.map(|p| p.to_string_lossy().into_owned()),
            require_clean_git: merged.require_clean_git.unwrap_or(false),
            auto_commit: merged.auto_commit.unwrap_or(false),
            undo: merged.undo.unwrap_or(true),
            history: merged.history.unwrap_or(false),
            aliases,
            providers,
            templates: merged.templates,
            sources,
            local_configured,
            setting_sources,
        })
    }

    /// Resolve the effective JSONL log path: `MERCURY_LOG_FILE` > `[logging].path` > default state path.
    pub fn resolve_log_path(&self) -> Result<Option<PathBuf>> {
        resolve_path_with_override(
            "MERCURY_LOG_FILE",
            self.logging.path.as_deref(),
            "[logging].path",
            default_log_path,
        )
    }

    /// Resolve the effective response cache directory:
    /// `MERCURY_CACHE_DIR` > `[cache].dir` > `$XDG_CACHE_HOME/mercury/responses` > `$HOME/.cache/mercury/responses`.
    pub fn resolve_cache_dir(&self) -> Result<Option<PathBuf>> {
        resolve_path_with_override(
            "MERCURY_CACHE_DIR",
            self.cache.dir.as_deref(),
            "[cache].dir",
            default_cache_dir,
        )
    }

    pub fn is_local_configured(&self) -> bool {
        self.local_configured || local_url_env().is_some()
    }

    pub fn provider_readiness(&self, name: &str) -> ProviderReadiness {
        self.provider_readiness_for(name, false)
    }

    /// Readiness of a provider for use or probing. When `explicit` is true
    /// (the user named this provider via `--provider` or `MERCURY_PROVIDER`),
    /// the built-in `local` preset does not require `MERCURY_LOCAL_URL` or
    /// `[providers.local]` in config, matching [`Self::candidates`].
    pub fn provider_readiness_for(&self, name: &str, explicit: bool) -> ProviderReadiness {
        let Some(p) = self.providers.get(name) else {
            return ProviderReadiness::NotConfigured;
        };
        if !explicit && name == "local" && !self.is_local_configured() {
            return ProviderReadiness::NotConfigured;
        }
        if p.is_ready() {
            ProviderReadiness::Ready
        } else {
            ProviderReadiness::MissingKey
        }
    }

    pub fn is_provider_ready(&self, name: &str) -> bool {
        self.provider_readiness(name).is_ready()
    }

    pub fn is_provider_ready_for(&self, name: &str, explicit: bool) -> bool {
        self.provider_readiness_for(name, explicit).is_ready()
    }

    /// Resolve a single named provider (when `requested` is `Some(name)` and
    /// not `"auto"`), or all configured providers otherwise.
    pub fn select_providers(&self, requested: Option<&str>) -> Result<Vec<(String, Provider)>> {
        match requested {
            Some(name) if name != "auto" => {
                let p = self.get_provider(name)?;
                Ok(vec![(name.to_string(), p.clone())])
            }
            _ => Ok(self
                .providers
                .iter()
                .map(|(k, p)| (k.clone(), p.clone()))
                .collect()),
        }
    }

    /// Look up a configured provider by name, returning [`UsageError`] when unknown.
    pub fn get_provider(&self, name: &str) -> Result<&Provider> {
        self.providers.get(name).ok_or_else(|| {
            UsageError::new(format!(
                "unknown provider `{name}` (see `mercury providers`)"
            ))
            .into()
        })
    }

    /// Look up a configured prompt template by name, returning [`UsageError`] when unknown.
    pub fn get_template(&self, name: &str) -> Result<&TemplateConfig> {
        self.templates.get(name).ok_or_else(|| {
            UsageError::new(format!(
                "unknown template `{name}` (see `mercury templates`)"
            ))
            .into()
        })
    }

    /// Return the config layer that defined a template, if known.
    pub fn template_source(&self, name: &str) -> Option<ConfigSource> {
        self.setting_sources
            .get(&format!("templates.{name}"))
            .copied()
    }

    /// Providers to try, in order, for a request. A named provider is tried alone;
    /// `auto` yields every ready provider in fallback order. The `local` preset
    /// is only included in `auto` when the user opted in (config or env), so a
    /// machine without a local server does not pay a connection timeout per call.
    pub fn candidates(&self, requested: Option<&str>) -> Result<Vec<(String, Provider)>> {
        let name = requested.unwrap_or(&self.default);
        if name != "auto" {
            let p = self.get_provider(name)?;
            if !p.is_ready() {
                return Err(ProviderNotConfiguredError::new(format!(
                    "provider `{name}` needs ${} to be set (or run `mercury keys set {name}`)",
                    p.api_key_env.as_deref().unwrap_or("?")
                ))
                .into());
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
            return Err(ProviderNotConfiguredError::new(
                "no provider is ready. Run `mercury keys set zenmux` (hosted diffusion LLM) \
                 or `mercury keys set openrouter` (fast fallback), or set ZENMUX_API_KEY, \
                 OPENROUTER_API_KEY, or MERCURY_LOCAL_URL for a local server. Run `mercury doctor` \
                 for details.",
            )
            .into());
        }
        Ok(list)
    }

    /// Resolve a CLI/env `--provider` and `--model` pair against `[aliases]`
    /// using a single-step lookup (no recursive chaining). An explicit
    /// `requested_provider` always takes precedence over any provider prefix
    /// inside an alias target while still expanding the model id. Unmatched
    /// `--model` values pass through verbatim.
    pub fn resolve_model_target<'a>(
        &'a self,
        requested_provider: Option<&'a str>,
        requested_model: Option<&'a str>,
    ) -> ResolvedModelTarget<'a> {
        let explicit_provider = requested_provider.filter(|p| !p.is_empty());
        let Some(raw_model) = requested_model else {
            return ResolvedModelTarget {
                provider: explicit_provider,
                model: None,
                alias: None,
            };
        };
        let Some(target) = self.aliases.get(raw_model) else {
            return ResolvedModelTarget {
                provider: explicit_provider,
                model: Some(raw_model),
                alias: None,
            };
        };
        let (alias_provider, alias_model) = parse_alias_target(&self.providers, raw_model, target)
            .unwrap_or((None, target.as_str()));
        ResolvedModelTarget {
            provider: explicit_provider.or(alias_provider),
            model: Some(alias_model),
            alias: Some(raw_model),
        }
    }

    /// Build a redacted, offline inspection report of the merged configuration.
    pub fn inspect(&self, explicit: Option<&Path>, cwd: Option<&Path>) -> ConfigReport {
        let paths = resolve_paths(explicit, cwd);
        let sources = self
            .sources
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let top_keys = [
            "default",
            "fallback",
            "concurrency",
            "max_cost_usd",
            "require_clean_git",
            "auto_commit",
            "undo",
            "history",
        ];
        let setting_sources = top_keys
            .iter()
            .filter_map(|k| self.setting_sources.get(*k).map(|v| ((*k).to_string(), *v)))
            .collect();
        let providers = self
            .providers
            .iter()
            .map(|(name, p)| {
                let prefix = format!("providers.{name}.");
                let field_sources = self
                    .setting_sources
                    .iter()
                    .filter_map(|(k, v)| k.strip_prefix(&prefix).map(|f| (f.to_string(), *v)))
                    .collect();
                let api_key_source = p.api_key_source();
                let report = ProviderReport {
                    name: name.clone(),
                    source: self
                        .setting_sources
                        .get(&format!("providers.{name}"))
                        .copied()
                        .unwrap_or(ConfigSource::Preset),
                    base_url: redact_url(&p.base_url),
                    model: p.model.clone(),
                    diffusion: p.diffusion,
                    api_key_env: p.api_key_env.clone(),
                    api_key_set: api_key_source.is_some(),
                    api_key_source,
                    ready: self.is_provider_ready(name),
                    price_in_per_mtok: p.price_in_per_mtok,
                    price_out_per_mtok: p.price_out_per_mtok,
                    timeout_secs: p.timeout_secs,
                    request_usage_cost: p.request_usage_cost,
                    auth_header: p.auth_header.clone(),
                    auth_prefix: p.auth_prefix.clone(),
                    headers: redact_headers_map(&p.headers),
                    extra: redact_toml_map(&p.extra),
                    profiles: p
                        .profiles
                        .iter()
                        .map(|(k, v)| (k.clone(), redact_toml_map(v)))
                        .collect(),
                    field_sources,
                };
                (name.clone(), report)
            })
            .collect();
        let mut logging_field_sources: BTreeMap<String, ConfigSource> =
            ["enabled", "path", "content", "max_chars"]
                .iter()
                .map(|field| {
                    let src = self
                        .setting_sources
                        .get(&format!("logging.{field}"))
                        .copied()
                        .unwrap_or(ConfigSource::Preset);
                    ((*field).to_string(), src)
                })
                .collect();
        let mut logging_enabled = self.logging.enabled;
        if no_log_env() {
            logging_enabled = false;
            logging_field_sources.insert("enabled".to_string(), ConfigSource::Env);
        }
        let mut logging_path = self
            .resolve_log_path()
            .ok()
            .flatten()
            .map(|p| redact_url(&p.display().to_string()));
        if let Some(p) = log_file_env() {
            if logging_path.is_none() {
                logging_path = Some(redact_url(&p));
            }
            logging_field_sources.insert("path".to_string(), ConfigSource::Env);
        }
        let logging = LoggingReport {
            enabled: logging_enabled,
            path: logging_path,
            content: self.logging.content,
            max_chars: self.logging.max_chars,
            field_sources: logging_field_sources,
        };
        let mut cache_field_sources: BTreeMap<String, ConfigSource> =
            ["enabled", "dir", "ttl_secs"]
                .iter()
                .map(|field| {
                    let src = self
                        .setting_sources
                        .get(&format!("cache.{field}"))
                        .copied()
                        .unwrap_or(ConfigSource::Preset);
                    ((*field).to_string(), src)
                })
                .collect();
        let mut cache_enabled = self.cache.enabled;
        if let Some(enabled) = cache_env() {
            cache_enabled = enabled;
            cache_field_sources.insert("enabled".to_string(), ConfigSource::Env);
        }
        let mut cache_dir = self
            .resolve_cache_dir()
            .ok()
            .flatten()
            .map(|p| redact_url(&p.display().to_string()));
        if let Some(d) = cache_dir_env() {
            if cache_dir.is_none() {
                cache_dir = Some(redact_url(&d));
            }
            cache_field_sources.insert("dir".to_string(), ConfigSource::Env);
        }
        let cache = CacheReport {
            enabled: cache_enabled,
            dir: cache_dir,
            ttl_secs: self.cache.ttl_secs,
            field_sources: cache_field_sources,
        };
        let instructions_configured =
            self.instructions.is_some() || self.instructions_file.is_some();
        let instructions = InstructionsReport {
            configured: instructions_configured,
            file: self.instructions_file.as_deref().map(redact_url),
            char_count: self
                .instructions
                .as_deref()
                .map_or(0, |s| s.chars().count()),
            preview: self
                .instructions
                .as_deref()
                .map(|s| single_line_preview(s, INSTRUCTIONS_PREVIEW_MAX_CHARS)),
            text: self.instructions.clone(),
            source: if instructions_configured {
                self.setting_sources
                    .get("instructions")
                    .or_else(|| self.setting_sources.get("instructions_file"))
                    .copied()
            } else {
                None
            },
        };
        let aliases = self
            .aliases
            .iter()
            .map(|(name, target)| {
                let (provider, model) = parse_alias_target(&self.providers, name, target)
                    .unwrap_or((None, target.as_str()));
                let report = AliasReport {
                    target: target.clone(),
                    provider: provider.map(str::to_string),
                    model: model.to_string(),
                    source: self
                        .setting_sources
                        .get(&format!("aliases.{name}"))
                        .copied()
                        .unwrap_or(ConfigSource::Preset),
                };
                (name.clone(), report)
            })
            .collect();
        ConfigReport {
            default: self.default.clone(),
            fallback: self.fallback.clone(),
            concurrency: self.concurrency,
            max_cost_usd: self.max_cost_usd,
            require_clean_git: self.require_clean_git,
            auto_commit: self.auto_commit,
            undo: self.undo,
            history: self.history,
            local_configured: self.is_local_configured(),
            logging,
            cache,
            instructions,
            paths,
            sources,
            setting_sources,
            aliases,
            providers,
        }
    }
}

pub const REDACTED: &str = "[REDACTED]";
const INSTRUCTIONS_PREVIEW_MAX_CHARS: usize = 120;

fn single_line_preview(s: &str, max_chars: usize) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut iter = collapsed.char_indices();
    if let Some((idx, _)) = iter.nth(max_chars) {
        format!("{}…", &collapsed[..idx])
    } else {
        collapsed
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ConfigPathEntry {
    pub path: Option<String>,
    pub exists: bool,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ConfigPathsReport {
    pub global: ConfigPathEntry,
    pub project: ConfigPathEntry,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explicit: Option<ConfigPathEntry>,
    pub active_sources: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderReport {
    pub name: String,
    pub source: ConfigSource,
    pub base_url: String,
    pub model: String,
    pub diffusion: bool,
    pub api_key_env: Option<String>,
    pub api_key_set: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_source: Option<KeySource>,
    pub ready: bool,
    pub price_in_per_mtok: Option<f64>,
    pub price_out_per_mtok: Option<f64>,
    pub timeout_secs: Option<u64>,
    pub request_usage_cost: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auth_header: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auth_prefix: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub extra: BTreeMap<String, serde_json::Value>,
    pub profiles: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    pub field_sources: BTreeMap<String, ConfigSource>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct LoggingReport {
    pub enabled: bool,
    pub path: Option<String>,
    pub content: LogContentMode,
    pub max_chars: usize,
    pub field_sources: BTreeMap<String, ConfigSource>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CacheReport {
    pub enabled: bool,
    pub dir: Option<String>,
    pub ttl_secs: u64,
    pub field_sources: BTreeMap<String, ConfigSource>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct InstructionsReport {
    pub configured: bool,
    pub file: Option<String>,
    pub char_count: usize,
    pub preview: Option<String>,
    pub text: Option<String>,
    pub source: Option<ConfigSource>,
}

/// Resolved provider and model override after single-step `[aliases]` lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModelTarget<'a> {
    pub provider: Option<&'a str>,
    pub model: Option<&'a str>,
    pub alias: Option<&'a str>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct AliasReport {
    pub target: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    pub model: String,
    pub source: ConfigSource,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConfigReport {
    pub default: String,
    pub fallback: Vec<String>,
    pub concurrency: usize,
    pub max_cost_usd: Option<f64>,
    pub require_clean_git: bool,
    pub auto_commit: bool,
    pub undo: bool,
    pub history: bool,
    pub local_configured: bool,
    pub logging: LoggingReport,
    pub cache: CacheReport,
    pub instructions: InstructionsReport,
    pub paths: ConfigPathsReport,
    pub sources: Vec<String>,
    pub setting_sources: BTreeMap<String, ConfigSource>,
    pub aliases: BTreeMap<String, AliasReport>,
    pub providers: BTreeMap<String, ProviderReport>,
}

/// Resolve candidate global, project, and explicit config paths without reading them.
pub fn resolve_paths(explicit: Option<&Path>, cwd: Option<&Path>) -> ConfigPathsReport {
    let global_path = global_config_path();
    let global_exists = global_path.as_ref().is_some_and(|p| p.is_file());
    let global = ConfigPathEntry {
        path: global_path.map(|p| p.display().to_string()),
        exists: global_exists,
        active: explicit.is_none() && global_exists,
    };

    let project = if let Some(found) = cwd.and_then(find_project_config) {
        ConfigPathEntry {
            path: Some(found.display().to_string()),
            exists: true,
            active: explicit.is_none(),
        }
    } else {
        ConfigPathEntry {
            path: cwd.map(|d| d.join(PROJECT_CONFIG_NAME).display().to_string()),
            exists: false,
            active: false,
        }
    };

    let explicit_entry = explicit.map(|p| {
        let exists = p.is_file();
        ConfigPathEntry {
            path: Some(p.display().to_string()),
            exists,
            active: exists,
        }
    });

    let mut active_sources = Vec::new();
    if let Some(ref e) = explicit_entry {
        if e.active {
            if let Some(ref p) = e.path {
                active_sources.push(p.clone());
            }
        }
    } else {
        if global.active {
            if let Some(ref p) = global.path {
                active_sources.push(p.clone());
            }
        }
        if project.active {
            if let Some(ref p) = project.path {
                active_sources.push(p.clone());
            }
        }
    }

    ConfigPathsReport {
        global,
        project,
        explicit: explicit_entry,
        active_sources,
    }
}

/// Returns true when a key name looks like it holds credentials or secrets.
pub fn is_secret_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    if [
        "secret",
        "password",
        "passwd",
        "authorization",
        "credential",
        "bearer",
        "cookie",
        "apikey",
        "api_key",
        "api-key",
        "private_key",
        "private-key",
        "access_key",
        "access-key",
        "signing_key",
        "signing-key",
        "x-api-key",
        "x_api_key",
    ]
    .iter()
    .any(|s| lower.contains(s))
    {
        return true;
    }
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.contains(&"auth") || words.contains(&"pwd") {
        return true;
    }
    lower == "token" || words.last() == Some(&"token")
}

/// Redact URL userinfo (`https://user:pass@host`) and secret-like query parameters.
pub fn redact_url(url: &str) -> String {
    let mut out = if let Some(scheme_end) = url.find("://") {
        let after_scheme = &url[scheme_end + 3..];
        let auth_end = after_scheme
            .find(['/', '?', '#'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..auth_end];
        if let Some(at_pos) = authority.rfind('@') {
            format!(
                "{}{REDACTED}{}",
                &url[..scheme_end + 3],
                &after_scheme[at_pos..]
            )
        } else {
            url.to_string()
        }
    } else {
        url.to_string()
    };

    if let Some(q_pos) = out.find('?') {
        let after_q = &out[q_pos + 1..];
        let (query, frag) = match after_q.find('#') {
            Some(f) => (&after_q[..f], &after_q[f..]),
            None => (after_q, ""),
        };
        let mut changed = false;
        let parts: Vec<String> = query
            .split('&')
            .map(|pair| {
                if let Some((k, _)) = pair.split_once('=') {
                    if is_secret_key(k) {
                        changed = true;
                        return format!("{k}={REDACTED}");
                    }
                }
                pair.to_string()
            })
            .collect();
        if changed {
            out = format!("{}?{}{}", &out[..q_pos], parts.join("&"), frag);
        }
    }
    out
}

fn redact_toml_value(val: &toml::Value) -> serde_json::Value {
    match val {
        toml::Value::String(s) => serde_json::Value::String(s.clone()),
        toml::Value::Integer(i) => serde_json::json!(i),
        toml::Value::Float(f) => serde_json::json!(f),
        toml::Value::Boolean(b) => serde_json::json!(b),
        toml::Value::Datetime(dt) => serde_json::Value::String(dt.to_string()),
        toml::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(redact_toml_value).collect())
        }
        toml::Value::Table(tbl) => {
            let map = tbl
                .iter()
                .map(|(k, v)| {
                    let rv = if is_secret_key(k) {
                        serde_json::Value::String(REDACTED.to_string())
                    } else {
                        redact_toml_value(v)
                    };
                    (k.clone(), rv)
                })
                .collect();
            serde_json::Value::Object(map)
        }
    }
}

pub fn redact_toml_map(map: &BTreeMap<String, toml::Value>) -> BTreeMap<String, serde_json::Value> {
    map.iter()
        .map(|(k, v)| {
            let rv = if is_secret_key(k) {
                serde_json::Value::String(REDACTED.to_string())
            } else {
                redact_toml_value(v)
            };
            (k.clone(), rv)
        })
        .collect()
}

pub fn redact_headers_map(map: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    map.iter()
        .map(|(k, v)| {
            let rv = if is_secret_key(k) {
                REDACTED.to_string()
            } else {
                v.clone()
            };
            (k.clone(), rv)
        })
        .collect()
}

/// Normalize an optional profile name, treating empty strings as absent.
pub fn normalize_profile(profile: Option<&str>) -> Option<&str> {
    profile.filter(|p| !p.is_empty())
}

/// Ensure at least one candidate defines `profile`, failing with a list of
/// defined profiles otherwise.
pub fn validate_profile(candidates: &[(String, Provider)], profile: &str) -> Result<()> {
    if candidates
        .iter()
        .any(|(_, p)| p.profiles.contains_key(profile))
    {
        return Ok(());
    }
    let mut known: Vec<String> = candidates
        .iter()
        .flat_map(|(name, p)| p.profiles.keys().map(move |k| format!("{name}.{k}")))
        .collect();
    known.sort();
    let names: Vec<&str> = candidates.iter().map(|(n, _)| n.as_str()).collect();
    if known.is_empty() {
        return Err(UsageError::new(format!(
            "unknown profile `{profile}`: no profiles are defined for {}",
            names.join(", ")
        ))
        .into());
    }
    Err(UsageError::new(format!(
        "unknown profile `{profile}` for {} (defined: {})",
        names.join(", "),
        known.join(", ")
    ))
    .into())
}

/// Merge the named profile's fields into `extra` for every candidate that
/// defines it. Fails if none of them do, listing the profiles that exist.
pub fn apply_profile(candidates: &mut [(String, Provider)], profile: &str) -> Result<()> {
    validate_profile(candidates, profile)?;
    for (_, p) in candidates.iter_mut() {
        if let Some(fields) = p.profiles.get(profile) {
            p.extra
                .extend(fields.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
    }
    Ok(())
}

/// Starter config written by `mercury init`.
pub const STARTER_CONFIG: &str = r#"# Mercury config. Every provider is an OpenAI-compatible /chat/completions endpoint.
# Built-in presets: local, zenmux, openrouter. Entries here override or extend them.

# Provider used when --provider is not given. "auto" tries `fallback` in order,
# skipping providers whose API key is not set (via `mercury keys set <provider>` or env var).
default = "auto"
# fallback = ["local", "zenmux", "openrouter"]

# Parallel requests for multi-file edits and `mercury batch`.
concurrency = 8

# Refuse to start new requests once a single invocation has spent this much.
# Static price_in_per_mtok / price_out_per_mtok enable pre-flight reservation;
# request_usage_cost = true enforces the cap after each response using server-reported cost.
# max_cost_usd = 0.50

# Append-only JSONL request log (inspected with `mercury logs`; disable per call with `--no-log`).
# [logging]
# enabled = true
# path = "~/.local/state/mercury/logs.jsonl"
# content = "none"                          # "none" (metadata only) | "preview" | "full"
# max_chars = 512                           # preview length limit when content = "preview"
#
# Persistent project instructions appended to every edit/fill/gen system prompt
# (skip per call with --no-instructions). Relative instructions_file paths
# resolve against this config file's directory.
# instructions = "Follow repository conventions and avoid unnecessary refactors."
# instructions_file = "CONVENTIONS.md"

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

/// Dot-separated configuration key supported by `mercury config get|set|unset`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigKey {
    Default,
    Fallback,
    Concurrency,
    MaxCostUsd,
    RequireCleanGit,
    Undo,
    History,
    Instructions,
    InstructionsFile,
    LoggingEnabled,
    LoggingPath,
    LoggingContent,
    LoggingMaxChars,
    CacheEnabled,
    CacheDir,
    CacheTtlSecs,
    Provider { name: String, field: ProviderField },
}

/// Supported fields under `[providers.<name>]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderField {
    BaseUrl,
    Model,
    ApiKeyEnv,
    Diffusion,
    PriceInPerMtok,
    PriceOutPerMtok,
    TimeoutSecs,
    RequestUsageCost,
    AuthHeader,
    AuthPrefix,
    Headers,
    Extra,
    Profiles,
}

impl ProviderField {
    fn as_str(self) -> &'static str {
        match self {
            Self::BaseUrl => "base_url",
            Self::Model => "model",
            Self::ApiKeyEnv => "api_key_env",
            Self::Diffusion => "diffusion",
            Self::PriceInPerMtok => "price_in_per_mtok",
            Self::PriceOutPerMtok => "price_out_per_mtok",
            Self::TimeoutSecs => "timeout_secs",
            Self::RequestUsageCost => "request_usage_cost",
            Self::AuthHeader => "auth_header",
            Self::AuthPrefix => "auth_prefix",
            Self::Headers => "headers",
            Self::Extra => "extra",
            Self::Profiles => "profiles",
        }
    }

    fn is_nested_table(self) -> bool {
        matches!(self, Self::Headers | Self::Extra | Self::Profiles)
    }
}

impl ConfigKey {
    /// Parse a dot-separated config key. Returns [`UsageError`] on unknown or
    /// secret-like keys.
    pub fn parse(raw: &str) -> Result<Self> {
        let key = raw.trim();
        if key.is_empty() {
            return Err(UsageError::new("config key cannot be empty").into());
        }
        match key {
            "default" => return Ok(Self::Default),
            "fallback" => return Ok(Self::Fallback),
            "concurrency" => return Ok(Self::Concurrency),
            "max_cost_usd" => return Ok(Self::MaxCostUsd),
            "require_clean_git" => return Ok(Self::RequireCleanGit),
            "undo" => return Ok(Self::Undo),
            "history" => return Ok(Self::History),
            "instructions" => return Ok(Self::Instructions),
            "instructions_file" => return Ok(Self::InstructionsFile),
            "logging.enabled" => return Ok(Self::LoggingEnabled),
            "logging.path" => return Ok(Self::LoggingPath),
            "logging.content" => return Ok(Self::LoggingContent),
            "logging.max_chars" => return Ok(Self::LoggingMaxChars),
            "cache.enabled" => return Ok(Self::CacheEnabled),
            "cache.dir" => return Ok(Self::CacheDir),
            "cache.ttl_secs" => return Ok(Self::CacheTtlSecs),
            _ => {}
        }

        if let Some(rest) = key.strip_prefix("providers.") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() < 2 {
                return Err(UsageError::new(format!(
                    "invalid provider config key `{key}`: expected `providers.<name>.<field>`"
                ))
                .into());
            }
            let name = parts[0];
            if name.is_empty()
                || name == "auto"
                || name.chars().any(|c| c.is_whitespace() || c.is_control())
            {
                return Err(UsageError::new(format!(
                    "invalid provider name `{name}` in config key `{key}`"
                ))
                .into());
            }
            if parts.len() > 2 && matches!(parts[1], "headers" | "extra" | "profiles") {
                return Err(UsageError::new(format!(
                    "nested provider table `{}` cannot be edited with `mercury config`; edit the TOML file directly",
                    parts[1]
                ))
                .into());
            }
            if parts.len() != 2 {
                return Err(UsageError::new(format!(
                    "unknown config key `{key}`: expected `providers.<name>.<field>`"
                ))
                .into());
            }
            let field = match parts[1] {
                "base_url" => ProviderField::BaseUrl,
                "model" => ProviderField::Model,
                "api_key_env" => ProviderField::ApiKeyEnv,
                "diffusion" => ProviderField::Diffusion,
                "price_in_per_mtok" => ProviderField::PriceInPerMtok,
                "price_out_per_mtok" => ProviderField::PriceOutPerMtok,
                "timeout_secs" => ProviderField::TimeoutSecs,
                "request_usage_cost" => ProviderField::RequestUsageCost,
                "auth_header" => ProviderField::AuthHeader,
                "auth_prefix" => ProviderField::AuthPrefix,
                "headers" => ProviderField::Headers,
                "extra" => ProviderField::Extra,
                "profiles" => ProviderField::Profiles,
                other if is_secret_key(other) => {
                    return Err(UsageError::new(format!(
                        "refusing to manage secret key `{key}` in config files; use `mercury keys set {name}` instead"
                    ))
                    .into());
                }
                other => {
                    return Err(UsageError::new(format!(
                        "unknown provider config field `{other}` in `{key}` (supported: base_url, model, api_key_env, diffusion, price_in_per_mtok, price_out_per_mtok, timeout_secs, request_usage_cost, auth_header, auth_prefix)"
                    ))
                    .into());
                }
            };
            return Ok(Self::Provider {
                name: name.to_string(),
                field,
            });
        }

        if is_secret_key(key) {
            return Err(UsageError::new(format!(
                "refusing to manage secret key `{key}` in config files; use `mercury keys set <provider>` instead"
            ))
            .into());
        }

        Err(UsageError::new(format!(
            "unknown config key `{key}` (supported: default, fallback, concurrency, max_cost_usd, require_clean_git, undo, history, instructions, instructions_file, logging.<enabled|path|content|max_chars>, cache.<enabled|dir|ttl_secs>, providers.<name>.<field>)"
        ))
        .into())
    }

    /// Canonical dot-separated name.
    pub fn canonical(&self) -> String {
        match self {
            Self::Default => "default".to_string(),
            Self::Fallback => "fallback".to_string(),
            Self::Concurrency => "concurrency".to_string(),
            Self::MaxCostUsd => "max_cost_usd".to_string(),
            Self::RequireCleanGit => "require_clean_git".to_string(),
            Self::Undo => "undo".to_string(),
            Self::History => "history".to_string(),
            Self::Instructions => "instructions".to_string(),
            Self::InstructionsFile => "instructions_file".to_string(),
            Self::LoggingEnabled => "logging.enabled".to_string(),
            Self::LoggingPath => "logging.path".to_string(),
            Self::LoggingContent => "logging.content".to_string(),
            Self::LoggingMaxChars => "logging.max_chars".to_string(),
            Self::CacheEnabled => "cache.enabled".to_string(),
            Self::CacheDir => "cache.dir".to_string(),
            Self::CacheTtlSecs => "cache.ttl_secs".to_string(),
            Self::Provider { name, field } => format!("providers.{name}.{}", field.as_str()),
        }
    }

    fn ensure_writable(&self) -> Result<()> {
        if let Self::Provider { field, .. } = self {
            if field.is_nested_table() {
                return Err(UsageError::new(format!(
                    "nested provider table `{}` cannot be modified with `mercury config set/unset`; edit the TOML file directly",
                    self.canonical()
                ))
                .into());
            }
        }
        Ok(())
    }
}

/// Validated typed value ready to be written to a TOML config file.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    StringList(Vec<String>),
}

impl ConfigValue {
    /// Parse and validate CLI value argument(s) for `key`.
    pub fn parse_for_key(key: &ConfigKey, raw_args: &[String]) -> Result<Self> {
        key.ensure_writable()?;
        if raw_args.is_empty() {
            return Err(UsageError::new(format!(
                "missing value for config key `{}`",
                key.canonical()
            ))
            .into());
        }
        if matches!(key, ConfigKey::Fallback) {
            let mut items = Vec::new();
            for arg in raw_args {
                for part in arg.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        return Err(UsageError::new(
                            "invalid value for `fallback`: provider names cannot be empty",
                        )
                        .into());
                    }
                    items.push(trimmed.to_string());
                }
            }
            if items.is_empty() {
                return Err(UsageError::new(
                    "invalid value for `fallback`: expected one or more provider names",
                )
                .into());
            }
            return Ok(Self::StringList(items));
        }
        if raw_args.len() != 1 {
            return Err(UsageError::new(format!(
                "config key `{}` expects a single value (quote strings containing spaces)",
                key.canonical()
            ))
            .into());
        }
        let raw = raw_args[0].as_str();
        match key {
            ConfigKey::Default => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(UsageError::new("`default` cannot be empty").into());
                }
                Ok(Self::String(trimmed.to_string()))
            }
            ConfigKey::Fallback => unreachable!(),
            ConfigKey::Concurrency => {
                let n = parse_usize_arg("concurrency", raw)?;
                if n == 0 {
                    return Err(UsageError::new("`concurrency` must be at least 1").into());
                }
                Ok(Self::Int(i64::try_from(n).map_err(|_| {
                    UsageError::new(format!("`concurrency` value `{raw}` is out of range"))
                })?))
            }
            ConfigKey::MaxCostUsd => {
                let v = parse_f64_arg("max_cost_usd", raw)?;
                validate_positive_usd(v, "max_cost_usd")
                    .map_err(|e| UsageError::new(e.to_string()))?;
                Ok(Self::Float(v))
            }
            ConfigKey::RequireCleanGit
            | ConfigKey::Undo
            | ConfigKey::History
            | ConfigKey::LoggingEnabled
            | ConfigKey::CacheEnabled => Ok(Self::Bool(parse_bool_arg(&key.canonical(), raw)?)),
            ConfigKey::Instructions => Ok(Self::String(raw.to_string())),
            ConfigKey::InstructionsFile | ConfigKey::LoggingPath | ConfigKey::CacheDir => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(UsageError::new(format!(
                        "`{}` cannot be empty (use `mercury config unset {}` to clear it)",
                        key.canonical(),
                        key.canonical()
                    ))
                    .into());
                }
                Ok(Self::String(trimmed.to_string()))
            }
            ConfigKey::LoggingContent => {
                let mode = match raw.trim().to_ascii_lowercase().as_str() {
                    "none" => LogContentMode::None,
                    "preview" => LogContentMode::Preview,
                    "full" => LogContentMode::Full,
                    _ => {
                        return Err(UsageError::new(format!(
                            "invalid value `{raw}` for `logging.content`: expected `none`, `preview`, or `full`"
                        ))
                        .into());
                    }
                };
                Ok(Self::String(mode.to_string()))
            }
            ConfigKey::LoggingMaxChars => {
                let n = parse_usize_arg("logging.max_chars", raw)?;
                Ok(Self::Int(i64::try_from(n).map_err(|_| {
                    UsageError::new(format!("`logging.max_chars` value `{raw}` is out of range"))
                })?))
            }
            ConfigKey::CacheTtlSecs => {
                let n = parse_u64_arg("cache.ttl_secs", raw)?;
                Ok(Self::Int(i64::try_from(n).map_err(|_| {
                    UsageError::new(format!("`cache.ttl_secs` value `{raw}` is out of range"))
                })?))
            }
            ConfigKey::Provider { name, field } => match field {
                ProviderField::BaseUrl => {
                    let trimmed = raw.trim();
                    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
                        return Err(UsageError::new(format!(
                            "invalid `base_url` `{}`: must start with `http://` or `https://`",
                            redact_url(trimmed)
                        ))
                        .into());
                    }
                    Ok(Self::String(trimmed.to_string()))
                }
                ProviderField::Model => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(UsageError::new(format!(
                            "`{}` cannot be empty",
                            key.canonical()
                        ))
                        .into());
                    }
                    Ok(Self::String(trimmed.to_string()))
                }
                ProviderField::ApiKeyEnv => {
                    let trimmed = raw.trim();
                    let valid = !trimmed.is_empty()
                        && trimmed.chars().enumerate().all(|(i, c)| {
                            if i == 0 {
                                c.is_ascii_alphabetic() || c == '_'
                            } else {
                                c.is_ascii_alphanumeric() || c == '_'
                            }
                        });
                    if !valid {
                        return Err(UsageError::new(format!(
                            "invalid `api_key_env` for provider `{name}`: expected an environment variable name (e.g. `OPENAI_API_KEY`), not a raw secret"
                        ))
                        .into());
                    }
                    Ok(Self::String(trimmed.to_string()))
                }
                ProviderField::Diffusion | ProviderField::RequestUsageCost => {
                    Ok(Self::Bool(parse_bool_arg(&key.canonical(), raw)?))
                }
                ProviderField::PriceInPerMtok | ProviderField::PriceOutPerMtok => {
                    let v = parse_f64_arg(&key.canonical(), raw)?;
                    validate_non_negative_price(name, field.as_str(), Some(v))
                        .map_err(|e| UsageError::new(e.to_string()))?;
                    Ok(Self::Float(v))
                }
                ProviderField::TimeoutSecs => {
                    let n = parse_u64_arg(&key.canonical(), raw)?;
                    if n == 0 {
                        return Err(UsageError::new(format!(
                            "`{}` must be greater than 0",
                            key.canonical()
                        ))
                        .into());
                    }
                    Ok(Self::Int(i64::try_from(n).map_err(|_| {
                        UsageError::new(format!(
                            "`{}` value `{raw}` is out of range",
                            key.canonical()
                        ))
                    })?))
                }
                ProviderField::AuthHeader => {
                    validate_header_name(name, "auth_header", raw)
                        .map_err(|e| UsageError::new(e.to_string()))?;
                    Ok(Self::String(raw.to_string()))
                }
                ProviderField::AuthPrefix => {
                    reqwest::header::HeaderValue::from_str(raw).map_err(|_| {
                        UsageError::new(format!(
                            "provider `{name}` has invalid `auth_prefix` (contains invalid HTTP header characters)"
                        ))
                    })?;
                    Ok(Self::String(raw.to_string()))
                }
                ProviderField::Headers | ProviderField::Extra | ProviderField::Profiles => {
                    unreachable!("ensure_writable rejects nested provider tables")
                }
            },
        }
    }

    fn to_toml_value(&self) -> toml_edit::Value {
        match self {
            Self::Bool(b) => toml_edit::Value::from(*b),
            Self::Int(i) => toml_edit::Value::from(*i),
            Self::Float(f) => toml_edit::Value::from(*f),
            Self::String(s) => toml_edit::Value::from(s.as_str()),
            Self::StringList(list) => {
                let mut arr = toml_edit::Array::new();
                for item in list {
                    arr.push(item.as_str());
                }
                toml_edit::Value::Array(arr)
            }
        }
    }

    /// Convert to a JSON value with URL/path credentials redacted when applicable.
    pub fn to_redacted_json(&self, key: &ConfigKey) -> serde_json::Value {
        match self {
            Self::Bool(b) => serde_json::Value::Bool(*b),
            Self::Int(i) => serde_json::json!(i),
            Self::Float(f) => serde_json::json!(f),
            Self::String(s) => {
                if matches!(
                    key,
                    ConfigKey::LoggingPath
                        | ConfigKey::CacheDir
                        | ConfigKey::InstructionsFile
                        | ConfigKey::Provider {
                            field: ProviderField::BaseUrl,
                            ..
                        }
                ) {
                    serde_json::Value::String(redact_url(s))
                } else {
                    serde_json::Value::String(s.clone())
                }
            }
            Self::StringList(list) => serde_json::json!(list),
        }
    }

    /// Format a redacted human-readable value string.
    pub fn display_redacted(&self, key: &ConfigKey) -> String {
        match self.to_redacted_json(key) {
            serde_json::Value::String(s) => s,
            serde_json::Value::Array(arr) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            other => other.to_string(),
        }
    }
}

fn parse_bool_arg(key: &str, raw: &str) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(UsageError::new(format!(
            "invalid boolean value `{raw}` for `{key}`: expected `true` or `false`"
        ))
        .into()),
    }
}

fn parse_usize_arg(key: &str, raw: &str) -> Result<usize> {
    raw.trim().parse::<usize>().map_err(|_| {
        UsageError::new(format!(
            "invalid integer value `{raw}` for `{key}`: expected a non-negative integer"
        ))
        .into()
    })
}

fn parse_u64_arg(key: &str, raw: &str) -> Result<u64> {
    raw.trim().parse::<u64>().map_err(|_| {
        UsageError::new(format!(
            "invalid integer value `{raw}` for `{key}`: expected a non-negative integer"
        ))
        .into()
    })
}

fn parse_f64_arg(key: &str, raw: &str) -> Result<f64> {
    raw.trim().parse::<f64>().map_err(|_| {
        UsageError::new(format!(
            "invalid numeric value `{raw}` for `{key}`: expected a finite number"
        ))
        .into()
    })
}

/// Result of `mercury config get <key>`.
#[derive(Debug, Clone, Serialize)]
pub struct ConfigGetResult {
    pub key: String,
    pub value: serde_json::Value,
    pub source: Option<ConfigSource>,
}

impl ConfigGetResult {
    /// Human-readable representation of `value`.
    pub fn display_value(&self) -> String {
        match &self.value {
            serde_json::Value::Null => "none".to_string(),
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Array(arr) => arr
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| v.to_string())
                })
                .collect::<Vec<_>>()
                .join(", "),
            other => other.to_string(),
        }
    }
}

impl Config {
    /// Read a single redacted effective setting and its source layer.
    pub fn get_setting(
        &self,
        key: &ConfigKey,
        explicit: Option<&Path>,
        cwd: Option<&Path>,
    ) -> Result<ConfigGetResult> {
        let report = self.inspect(explicit, cwd);
        let top_src = |k: &str| {
            report
                .setting_sources
                .get(k)
                .copied()
                .or(Some(ConfigSource::Preset))
        };
        let (value, source) = match key {
            ConfigKey::Default => (serde_json::json!(report.default), top_src("default")),
            ConfigKey::Fallback => (serde_json::json!(report.fallback), top_src("fallback")),
            ConfigKey::Concurrency => (
                serde_json::json!(report.concurrency),
                top_src("concurrency"),
            ),
            ConfigKey::MaxCostUsd => (
                serde_json::json!(report.max_cost_usd),
                top_src("max_cost_usd"),
            ),
            ConfigKey::RequireCleanGit => (
                serde_json::json!(report.require_clean_git),
                top_src("require_clean_git"),
            ),
            ConfigKey::Undo => (serde_json::json!(report.undo), top_src("undo")),
            ConfigKey::History => (serde_json::json!(report.history), top_src("history")),
            ConfigKey::Instructions => (
                serde_json::json!(report.instructions.text),
                report.instructions.source,
            ),
            ConfigKey::InstructionsFile => (
                serde_json::json!(report.instructions.file),
                self.setting_sources.get("instructions_file").copied(),
            ),
            ConfigKey::LoggingEnabled => (
                serde_json::json!(report.logging.enabled),
                report.logging.field_sources.get("enabled").copied(),
            ),
            ConfigKey::LoggingPath => (
                serde_json::json!(report.logging.path),
                report.logging.field_sources.get("path").copied(),
            ),
            ConfigKey::LoggingContent => (
                serde_json::json!(report.logging.content),
                report.logging.field_sources.get("content").copied(),
            ),
            ConfigKey::LoggingMaxChars => (
                serde_json::json!(report.logging.max_chars),
                report.logging.field_sources.get("max_chars").copied(),
            ),
            ConfigKey::CacheEnabled => (
                serde_json::json!(report.cache.enabled),
                report.cache.field_sources.get("enabled").copied(),
            ),
            ConfigKey::CacheDir => (
                serde_json::json!(report.cache.dir),
                report.cache.field_sources.get("dir").copied(),
            ),
            ConfigKey::CacheTtlSecs => (
                serde_json::json!(report.cache.ttl_secs),
                report.cache.field_sources.get("ttl_secs").copied(),
            ),
            ConfigKey::Provider { name, field } => {
                let p = report.providers.get(name).ok_or_else(|| {
                    UsageError::new(format!(
                        "unknown provider `{name}` (see `mercury providers`)"
                    ))
                })?;
                let field_src = p
                    .field_sources
                    .get(field.as_str())
                    .copied()
                    .or(Some(p.source));
                let val = match field {
                    ProviderField::BaseUrl => serde_json::json!(p.base_url),
                    ProviderField::Model => serde_json::json!(p.model),
                    ProviderField::ApiKeyEnv => serde_json::json!(p.api_key_env),
                    ProviderField::Diffusion => serde_json::json!(p.diffusion),
                    ProviderField::PriceInPerMtok => serde_json::json!(p.price_in_per_mtok),
                    ProviderField::PriceOutPerMtok => serde_json::json!(p.price_out_per_mtok),
                    ProviderField::TimeoutSecs => serde_json::json!(p.timeout_secs),
                    ProviderField::RequestUsageCost => serde_json::json!(p.request_usage_cost),
                    ProviderField::AuthHeader => serde_json::json!(p.auth_header),
                    ProviderField::AuthPrefix => serde_json::json!(p.auth_prefix),
                    ProviderField::Headers => serde_json::json!(p.headers),
                    ProviderField::Extra => serde_json::json!(p.extra),
                    ProviderField::Profiles => serde_json::json!(p.profiles),
                };
                (val, field_src)
            }
        };
        Ok(ConfigGetResult {
            key: key.canonical(),
            value,
            source,
        })
    }
}

/// Resolve the target config file path for `mercury config set` and `unset`.
///
/// Precedence: `--config PATH` > `--project` > `MERCURY_CONFIG` > global config path.
/// Combining `--config` with `--project` is rejected as a [`UsageError`].
pub fn resolve_edit_target(
    explicit: Option<&Path>,
    global: bool,
    project: bool,
    cwd: Option<&Path>,
) -> Result<PathBuf> {
    if global && project {
        return Err(UsageError::new("cannot combine `--global` and `--project`").into());
    }
    if let Some(path) = explicit {
        if project {
            return Err(UsageError::new("cannot combine `--project` with `--config`").into());
        }
        return Ok(path.to_path_buf());
    }
    if project {
        let dir = cwd.context("cannot determine current working directory for `--project`")?;
        return Ok(find_project_config(dir).unwrap_or_else(|| dir.join(PROJECT_CONFIG_NAME)));
    }
    if let Some(env_path) = mercury_config_env() {
        return Ok(env_path);
    }
    global_config_path().context("cannot locate a home directory for global config")
}

fn ensure_table<'a>(
    parent: &'a mut dyn toml_edit::TableLike,
    key: &str,
    implicit: bool,
) -> Result<&'a mut dyn toml_edit::TableLike> {
    if !parent.contains_key(key) {
        let mut tbl = toml_edit::Table::new();
        tbl.set_implicit(implicit);
        parent.insert(key, toml_edit::Item::Table(tbl));
    }
    parent
        .get_mut(key)
        .and_then(toml_edit::Item::as_table_like_mut)
        .ok_or_else(|| anyhow::anyhow!("existing config entry `{key}` is not a TOML table"))
}

fn set_table_value(table: &mut dyn toml_edit::TableLike, key: &str, mut val: toml_edit::Value) {
    if let Some(existing_item) = table.get_mut(key) {
        if let Some(existing_val) = existing_item.as_value() {
            *val.decor_mut() = existing_val.decor().clone();
        }
        *existing_item = toml_edit::Item::Value(val);
    } else {
        table.insert(key, toml_edit::Item::Value(val));
    }
}

fn validate_rendered_config_file(rendered: &str) -> Result<ConfigFile> {
    let parsed: ConfigFile =
        toml::from_str(rendered).context("updated config failed schema validation")?;
    if let Some(limit) = parsed.max_cost_usd {
        validate_positive_usd(limit, "config field `max_cost_usd`")?;
    }
    Ok(parsed)
}

/// Apply a typed `config set` edit to `existing_toml` using `toml_edit`,
/// preserving existing comments and formatting, and validate against [`ConfigFile`].
pub fn apply_config_set(
    existing_toml: &str,
    key: &ConfigKey,
    value: &ConfigValue,
) -> Result<String> {
    key.ensure_writable()?;
    let mut doc: toml_edit::DocumentMut = existing_toml
        .parse()
        .context("parsing existing config file as TOML")?;
    let toml_val = value.to_toml_value();
    match key {
        ConfigKey::Default
        | ConfigKey::Fallback
        | ConfigKey::Concurrency
        | ConfigKey::MaxCostUsd
        | ConfigKey::RequireCleanGit
        | ConfigKey::Undo
        | ConfigKey::History
        | ConfigKey::Instructions
        | ConfigKey::InstructionsFile => {
            set_table_value(doc.as_table_mut(), &key.canonical(), toml_val);
        }
        ConfigKey::LoggingEnabled
        | ConfigKey::LoggingPath
        | ConfigKey::LoggingContent
        | ConfigKey::LoggingMaxChars => {
            let field = key.canonical();
            let field = field.strip_prefix("logging.").unwrap_or(&field);
            let tbl = ensure_table(doc.as_table_mut(), "logging", false)?;
            set_table_value(tbl, field, toml_val);
        }
        ConfigKey::CacheEnabled | ConfigKey::CacheDir | ConfigKey::CacheTtlSecs => {
            let field = key.canonical();
            let field = field.strip_prefix("cache.").unwrap_or(&field);
            let tbl = ensure_table(doc.as_table_mut(), "cache", false)?;
            set_table_value(tbl, field, toml_val);
        }
        ConfigKey::Provider { name, field } => {
            let providers = ensure_table(doc.as_table_mut(), "providers", true)?;
            let prov_tbl = ensure_table(providers, name, false)?;
            set_table_value(prov_tbl, field.as_str(), toml_val);
        }
    }
    let rendered = doc.to_string();
    validate_rendered_config_file(&rendered)?;
    Ok(rendered)
}

/// Remove `key` from `existing_toml` using `toml_edit`, cleaning up empty parent
/// tables and validating the result against [`ConfigFile`].
/// Returns `(rendered_toml, changed)`.
pub fn apply_config_unset(existing_toml: &str, key: &ConfigKey) -> Result<(String, bool)> {
    key.ensure_writable()?;
    let mut doc: toml_edit::DocumentMut = existing_toml
        .parse()
        .context("parsing existing config file as TOML")?;
    let removed = match key {
        ConfigKey::Default
        | ConfigKey::Fallback
        | ConfigKey::Concurrency
        | ConfigKey::MaxCostUsd
        | ConfigKey::RequireCleanGit
        | ConfigKey::Undo
        | ConfigKey::History
        | ConfigKey::Instructions
        | ConfigKey::InstructionsFile => doc.as_table_mut().remove(&key.canonical()).is_some(),
        ConfigKey::LoggingEnabled
        | ConfigKey::LoggingPath
        | ConfigKey::LoggingContent
        | ConfigKey::LoggingMaxChars => {
            let field = key.canonical();
            let field = field.strip_prefix("logging.").unwrap_or(&field);
            let mut removed = false;
            let mut empty = false;
            if let Some(tbl) = doc
                .get_mut("logging")
                .and_then(toml_edit::Item::as_table_like_mut)
            {
                removed = tbl.remove(field).is_some();
                empty = tbl.is_empty();
            }
            if removed && empty {
                doc.as_table_mut().remove("logging");
            }
            removed
        }
        ConfigKey::CacheEnabled | ConfigKey::CacheDir | ConfigKey::CacheTtlSecs => {
            let field = key.canonical();
            let field = field.strip_prefix("cache.").unwrap_or(&field);
            let mut removed = false;
            let mut empty = false;
            if let Some(tbl) = doc
                .get_mut("cache")
                .and_then(toml_edit::Item::as_table_like_mut)
            {
                removed = tbl.remove(field).is_some();
                empty = tbl.is_empty();
            }
            if removed && empty {
                doc.as_table_mut().remove("cache");
            }
            removed
        }
        ConfigKey::Provider { name, field } => {
            let mut removed = false;
            let mut providers_empty = false;
            if let Some(providers) = doc
                .get_mut("providers")
                .and_then(toml_edit::Item::as_table_like_mut)
            {
                let mut prov_empty = false;
                if let Some(prov_tbl) = providers
                    .get_mut(name)
                    .and_then(toml_edit::Item::as_table_like_mut)
                {
                    removed = prov_tbl.remove(field.as_str()).is_some();
                    prov_empty = prov_tbl.is_empty();
                }
                if removed && prov_empty {
                    providers.remove(name);
                }
                providers_empty = providers.is_empty();
            }
            if removed && providers_empty {
                doc.as_table_mut().remove("providers");
            }
            removed
        }
    };
    if !removed {
        return Ok((existing_toml.to_string(), false));
    }
    let rendered = doc.to_string();
    validate_rendered_config_file(&rendered)?;
    Ok((rendered, true))
}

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
            ProviderOverride {
                base_url: Some("http://h/v1".into()),
                model: Some("m".into()),
                api_key_env: Some("MERCURY_TEST_SURELY_UNSET_KEY".into()),
                ..ProviderOverride::default()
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

    #[test]
    fn uncommented_starter_profile_inherits_local_preset() {
        let uncommented = STARTER_CONFIG
            .replace(
                "# [providers.local.profiles.fast]",
                "[providers.local.profiles.fast]",
            )
            .replace("# steps = 16", "steps = 16");
        let file: ConfigFile = toml::from_str(&uncommented).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(cfg.local_configured);
        assert!(cfg.is_provider_ready("local"));

        let preset = &presets()["local"];
        let local = &cfg.providers["local"];
        assert_eq!(local.base_url, preset.base_url);
        assert_eq!(local.model, preset.model);
        assert_eq!(local.diffusion, preset.diffusion);
        assert_eq!(local.price_in_per_mtok, Some(0.0));
        assert_eq!(local.price_out_per_mtok, Some(0.0));
        assert_eq!(local.timeout_secs, Some(300));
        assert_eq!(
            local.profiles["fast"].get("steps"),
            Some(&toml::Value::Integer(16))
        );
    }

    #[test]
    fn partial_preset_override_inherits_auth_diffusion_and_clears_stale_prices() {
        let toml_str = r#"
[providers.zenmux]
model = "custom/other-model"

[providers.openrouter]
extra = { provider = { sort = "throughput" } }
"#;
        let file: ConfigFile = toml::from_str(toml_str).unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();

        let zenmux = &cfg.providers["zenmux"];
        assert_eq!(zenmux.base_url, "https://zenmux.ai/api/v1");
        assert_eq!(zenmux.model, "custom/other-model");
        assert_eq!(zenmux.api_key_env.as_deref(), Some("ZENMUX_API_KEY"));
        assert!(zenmux.diffusion);
        assert_eq!(zenmux.price_in_per_mtok, None);
        assert_eq!(zenmux.price_out_per_mtok, None);

        let openrouter = &cfg.providers["openrouter"];
        assert_eq!(openrouter.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(openrouter.model, "deepseek/deepseek-v4-flash");
        assert_eq!(
            openrouter.api_key_env.as_deref(),
            Some("OPENROUTER_API_KEY")
        );
        assert!(!openrouter.diffusion);
        assert_eq!(openrouter.price_in_per_mtok, Some(0.09));
        assert_eq!(openrouter.price_out_per_mtok, Some(0.18));
        assert!(openrouter.request_usage_cost);
        assert!(openrouter.extra.contains_key("provider"));
    }

    #[test]
    fn empty_api_key_env_clears_inherited_auth() {
        let preset_override: ConfigFile = toml::from_str(
            r#"
[providers.zenmux]
base_url = "http://127.0.0.1:4000/v1"
api_key_env = ""
"#,
        )
        .unwrap();
        let cfg = Config::from_file(preset_override, vec![]).unwrap();
        let zenmux = &cfg.providers["zenmux"];
        assert_eq!(zenmux.api_key_env, None);
        assert!(zenmux.is_ready());

        let mut global: ConfigFile = toml::from_str(
            r#"
[providers.custom]
base_url = "https://example.com/v1"
model = "m"
api_key_env = "CUSTOM_KEY"
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[providers.custom]
api_key_env = ""
"#,
        )
        .unwrap();
        merge(&mut global, project);
        let cfg = Config::from_file(global, vec![]).unwrap();
        assert_eq!(cfg.providers["custom"].api_key_env, None);
        assert!(cfg.providers["custom"].is_ready());
    }

    #[test]
    fn merge_preserves_untouched_fields_and_deep_merges_extra_and_profiles() {
        let mut global: ConfigFile = toml::from_str(
            r#"
[providers.custom]
base_url = "https://example.com/v1"
model = "model-a"
api_key_env = "CUSTOM_KEY"
diffusion = true
timeout_secs = 120
extra = { steps = 32, threshold = 0.9 }

[providers.custom.profiles.fast]
steps = 16
block_length = 4

[providers.custom.profiles.careful]
steps = 64
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[providers.custom]
model = "model-b"
extra = { steps = 24, temperature = 0.2 }

[providers.custom.profiles.fast]
steps = 8
"#,
        )
        .unwrap();
        merge(&mut global, project);
        let cfg = Config::from_file(global, vec![]).unwrap();
        let custom = &cfg.providers["custom"];
        assert_eq!(custom.base_url, "https://example.com/v1");
        assert_eq!(custom.model, "model-b");
        assert_eq!(custom.api_key_env.as_deref(), Some("CUSTOM_KEY"));
        assert!(custom.diffusion);
        assert_eq!(custom.timeout_secs, Some(120));
        assert_eq!(custom.extra.get("steps"), Some(&toml::Value::Integer(24)));
        assert_eq!(
            custom.extra.get("threshold"),
            Some(&toml::Value::Float(0.9))
        );
        assert_eq!(
            custom.extra.get("temperature"),
            Some(&toml::Value::Float(0.2))
        );
        assert_eq!(
            custom.profiles["fast"].get("steps"),
            Some(&toml::Value::Integer(8))
        );
        assert_eq!(
            custom.profiles["fast"].get("block_length"),
            Some(&toml::Value::Integer(4))
        );
        assert_eq!(
            custom.profiles["careful"].get("steps"),
            Some(&toml::Value::Integer(64))
        );
    }

    #[test]
    fn custom_provider_requires_base_url_and_model() {
        let missing_model: ConfigFile = toml::from_str(
            r#"
[providers.fast]
base_url = "https://openrouter.ai/api/v1"
"#,
        )
        .unwrap();
        let err = Config::from_file(missing_model, vec![])
            .unwrap_err()
            .to_string();
        assert!(err.contains("fast"), "expected provider name in: {err}");
        assert!(err.contains("model"), "expected field name in: {err}");

        let missing_url: ConfigFile = toml::from_str(
            r#"
[providers.fast]
model = "qwen/qwen3.7-flash"
"#,
        )
        .unwrap();
        let err = Config::from_file(missing_url, vec![])
            .unwrap_err()
            .to_string();
        assert!(err.contains("fast"), "expected provider name in: {err}");
        assert!(err.contains("base_url"), "expected field name in: {err}");

        // Assembling base_url in global and model in project succeeds.
        let mut global: ConfigFile = toml::from_str(
            r#"
[providers.fast]
base_url = "https://openrouter.ai/api/v1"
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[providers.fast]
model = "qwen/qwen3.7-flash"
"#,
        )
        .unwrap();
        merge(&mut global, project);
        let cfg = Config::from_file(global, vec![]).unwrap();
        assert_eq!(
            cfg.providers["fast"].base_url,
            "https://openrouter.ai/api/v1"
        );
        assert_eq!(cfg.providers["fast"].model, "qwen/qwen3.7-flash");
    }

    #[test]
    fn provider_override_rejects_unknown_fields() {
        let res: Result<ConfigFile, _> = toml::from_str(
            r#"
[providers.local]
modle = "typo"
"#,
        );
        assert!(res.is_err());
    }

    #[test]
    fn normalize_profile_filters_empty_strings() {
        assert_eq!(normalize_profile(None), None);
        assert_eq!(normalize_profile(Some("")), None);
        assert_eq!(normalize_profile(Some("fast")), Some("fast"));
    }

    #[test]
    fn unknown_provider_and_profile_return_usage_error() {
        let cfg = Config::from_file(ConfigFile::default(), vec![]).unwrap();

        let err = cfg.get_provider("nope").unwrap_err();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError for unknown provider, got: {err:#}"
        );
        assert!(err.to_string().contains("unknown provider `nope`"));

        let err = cfg.candidates(Some("nope")).unwrap_err();
        assert!(
            err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError from candidates, got: {err:#}"
        );

        let mut provider = cfg.providers["local"].clone();
        provider.api_key_env = Some("MERCURY_TEST_DEFINITELY_UNSET_KEY".into());
        let mut cfg_with_key = cfg.clone();
        cfg_with_key
            .providers
            .insert("needs_key".into(), provider.clone());
        let missing_key_err = cfg_with_key.candidates(Some("needs_key")).unwrap_err();
        assert!(
            !missing_key_err.chain().any(|c| c.is::<UsageError>()),
            "missing API key should remain a runtime error, got: {missing_key_err:#}"
        );

        let candidates = vec![("local".to_string(), provider)];
        let profile_err = validate_profile(&candidates, "turbo").unwrap_err();
        assert!(
            profile_err.chain().any(|c| c.is::<UsageError>()),
            "expected UsageError for unknown profile, got: {profile_err:#}"
        );
        assert!(profile_err.to_string().contains("unknown profile `turbo`"));
    }

    #[test]
    fn four_layer_source_attribution_tracks_preset_global_project_and_env() {
        let global: ConfigFile = toml::from_str(
            r#"
default = "zenmux"
concurrency = 4
max_cost_usd = 1.50

[providers.zenmux]
timeout_secs = 90
extra = { steps = 32 }
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
concurrency = 12

[providers.zenmux]
model = "custom/project-model"

[providers.custom]
base_url = "https://custom.example/v1"
model = "custom-m"
"#,
        )
        .unwrap();

        let cfg = Config::from_layers_with_env(
            vec![
                (ConfigSource::Global, Some(PathBuf::from("/g.toml")), global),
                (
                    ConfigSource::Project,
                    Some(PathBuf::from("/p/.mercury.toml")),
                    project,
                ),
            ],
            Some("openrouter"),
            Some("http://127.0.0.1:40000/v1"),
            None,
            false,
            None,
        )
        .unwrap();

        assert_eq!(cfg.default, "openrouter");
        assert_eq!(cfg.setting_sources["default"], ConfigSource::Env);
        assert_eq!(cfg.setting_sources["fallback"], ConfigSource::Preset);
        assert_eq!(cfg.setting_sources["concurrency"], ConfigSource::Project);
        assert_eq!(cfg.setting_sources["max_cost_usd"], ConfigSource::Global);
        assert_eq!(
            cfg.setting_sources["providers.local.base_url"],
            ConfigSource::Env
        );
        assert_eq!(
            cfg.setting_sources["providers.local.model"],
            ConfigSource::Preset
        );
        assert_eq!(
            cfg.setting_sources["providers.zenmux.timeout_secs"],
            ConfigSource::Global
        );
        assert_eq!(
            cfg.setting_sources["providers.zenmux.extra"],
            ConfigSource::Global
        );
        assert_eq!(
            cfg.setting_sources["providers.zenmux.model"],
            ConfigSource::Project
        );
        assert_eq!(
            cfg.setting_sources["providers.zenmux.base_url"],
            ConfigSource::Preset
        );
        assert_eq!(
            cfg.setting_sources["providers.custom"],
            ConfigSource::Project
        );
        assert_eq!(
            cfg.setting_sources["providers.openrouter"],
            ConfigSource::Preset
        );
        assert_eq!(
            cfg.sources,
            vec![PathBuf::from("/g.toml"), PathBuf::from("/p/.mercury.toml")]
        );
    }

    #[test]
    fn explicit_config_source_attribution() {
        let explicit: ConfigFile = toml::from_str(
            r#"
default = "openrouter"
concurrency = 2
"#,
        )
        .unwrap();
        let cfg = Config::from_layers_with_env(
            vec![(
                ConfigSource::Explicit,
                Some(PathBuf::from("/explicit.toml")),
                explicit,
            )],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(cfg.setting_sources["default"], ConfigSource::Explicit);
        assert_eq!(cfg.setting_sources["concurrency"], ConfigSource::Explicit);
        assert_eq!(cfg.setting_sources["fallback"], ConfigSource::Preset);
    }

    #[test]
    fn redact_url_strips_userinfo_and_secret_query_params() {
        assert_eq!(
            redact_url("https://user:supersecret@api.example.com:8443/v1"),
            "https://[REDACTED]@api.example.com:8443/v1"
        );
        assert_eq!(
            redact_url("https://sk-live-123@api.example.com/v1"),
            "https://[REDACTED]@api.example.com/v1"
        );
        assert_eq!(
            redact_url("https://api.example.com/v1?api_key=sk-secret&model=foo#frag"),
            "https://api.example.com/v1?api_key=[REDACTED]&model=foo#frag"
        );
        assert_eq!(
            redact_url("http://127.0.0.1:30000/v1"),
            "http://127.0.0.1:30000/v1"
        );
    }

    #[test]
    fn inspect_redacts_secrets_in_extra_profiles_and_urls_while_keeping_llm_params() {
        let file: ConfigFile = toml::from_str(
            r#"
[providers.custom]
base_url = "https://alice:hunter2@api.example.com/v1?access_token=tok-123"
model = "test-model"
api_key_env = "MERCURY_TEST_SURELY_UNSET_KEY"
extra = { max_tokens = 256, api_key = "sk-raw", headers = { Authorization = "Bearer xyz", "X-Trace" = "ok" } }

[providers.custom.profiles.fast]
steps = 16
client_secret = "shh"
auth_token = "tok-secret"
"#,
        )
        .unwrap();
        let cfg = Config::from_layers_with_env(
            vec![(ConfigSource::Explicit, None, file)],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        let report = cfg.inspect(None, None);
        let custom = &report.providers["custom"];
        assert_eq!(
            custom.base_url,
            "https://[REDACTED]@api.example.com/v1?access_token=[REDACTED]"
        );
        assert_eq!(
            custom.api_key_env.as_deref(),
            Some("MERCURY_TEST_SURELY_UNSET_KEY")
        );
        assert!(!custom.api_key_set);
        assert_eq!(custom.extra["max_tokens"], serde_json::json!(256));
        assert_eq!(custom.extra["api_key"], serde_json::json!(REDACTED));
        assert_eq!(
            custom.extra["headers"]["Authorization"],
            serde_json::json!(REDACTED)
        );
        assert_eq!(custom.extra["headers"]["X-Trace"], serde_json::json!("ok"));
        assert_eq!(custom.profiles["fast"]["steps"], serde_json::json!(16));
        assert_eq!(
            custom.profiles["fast"]["client_secret"],
            serde_json::json!(REDACTED)
        );
        assert_eq!(
            custom.profiles["fast"]["auth_token"],
            serde_json::json!(REDACTED)
        );
    }

    #[test]
    fn resolve_paths_reports_missing_candidates_and_explicit_override() {
        let dir = tempfile::tempdir().unwrap();
        let missing_report = resolve_paths(None, Some(dir.path()));
        assert!(!missing_report.project.exists);
        assert!(!missing_report.project.active);
        assert_eq!(
            missing_report.project.path.as_deref(),
            Some(
                dir.path()
                    .join(PROJECT_CONFIG_NAME)
                    .to_string_lossy()
                    .as_ref()
            )
        );

        let project_file = dir.path().join(PROJECT_CONFIG_NAME);
        std::fs::write(&project_file, "concurrency = 4\n").unwrap();
        let found_report = resolve_paths(None, Some(dir.path()));
        assert!(found_report.project.exists);
        assert!(found_report.project.active);

        let explicit_file = dir.path().join("custom.toml");
        std::fs::write(&explicit_file, "concurrency = 2\n").unwrap();
        let explicit_report = resolve_paths(Some(&explicit_file), Some(dir.path()));
        assert!(explicit_report.project.exists);
        assert!(!explicit_report.project.active);
        let explicit = explicit_report.explicit.as_ref().unwrap();
        assert!(explicit.exists);
        assert!(explicit.active);
        assert_eq!(
            explicit_report.active_sources,
            vec![explicit_file.display().to_string()]
        );
    }

    #[test]
    fn instructions_and_instructions_file_resolve_and_combine() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("rules");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("CONVENTIONS.md"), "  Use anyhow::Context.  \n").unwrap();
        let cfg_path = dir.path().join(".mercury.toml");
        std::fs::write(
            &cfg_path,
            r#"
instructions_file = "rules/CONVENTIONS.md"
instructions = "  Keep functions small. "
"#,
        )
        .unwrap();

        let cfg = Config::load(Some(&cfg_path)).unwrap();
        assert_eq!(
            cfg.instructions.as_deref(),
            Some("Use anyhow::Context.\n\nKeep functions small.")
        );
        let expected_path = sub.join("CONVENTIONS.md");
        assert_eq!(
            cfg.instructions_file.as_deref().map(Path::new),
            Some(expected_path.as_path())
        );
        assert_eq!(
            cfg.instructions_file.as_deref(),
            Some(expected_path.to_string_lossy().as_ref())
        );
    }

    #[test]
    fn instructions_merge_overrides_global_with_project() {
        let dir = tempfile::tempdir().unwrap();
        let global_dir = dir.path().join("global");
        let project_dir = dir.path().join("project");
        std::fs::create_dir_all(&global_dir).unwrap();
        std::fs::create_dir_all(&project_dir).unwrap();
        std::fs::write(global_dir.join("global.md"), "Global rule").unwrap();
        std::fs::write(project_dir.join("project.md"), "Project rule").unwrap();

        let global_path = global_dir.join("config.toml");
        std::fs::write(&global_path, r#"instructions_file = "global.md""#).unwrap();

        // Inherited when project defines no instructions.
        let mut merged = read_file(&global_path).unwrap();
        let empty_project: ConfigFile = toml::from_str("concurrency = 4").unwrap();
        merge(&mut merged, empty_project);
        let cfg = Config::from_file(merged, vec![global_path.clone()]).unwrap();
        assert_eq!(cfg.instructions.as_deref(), Some("Global rule"));

        // Overridden cleanly when project sets inline instructions (drops global file).
        let mut merged = read_file(&global_path).unwrap();
        let inline_project: ConfigFile =
            toml::from_str(r#"instructions = "Project inline only""#).unwrap();
        merge(&mut merged, inline_project);
        let cfg = Config::from_file(merged, vec![global_path.clone()]).unwrap();
        assert_eq!(cfg.instructions.as_deref(), Some("Project inline only"));
        assert_eq!(cfg.instructions_file, None);

        // Overridden cleanly when project sets instructions_file.
        let project_path = project_dir.join(".mercury.toml");
        std::fs::write(&project_path, r#"instructions_file = "project.md""#).unwrap();
        let mut merged = read_file(&global_path).unwrap();
        merge(&mut merged, read_file(&project_path).unwrap());
        let cfg = Config::from_file(merged, vec![global_path, project_path]).unwrap();
        assert_eq!(cfg.instructions.as_deref(), Some("Project rule"));
    }

    #[test]
    fn layered_instructions_file_resolves_against_declaring_config() {
        let dir = tempfile::tempdir().unwrap();
        let global_dir = dir.path().join("global");
        let project_dir = dir.path().join("project");
        std::fs::create_dir_all(&global_dir).unwrap();
        std::fs::create_dir_all(&project_dir).unwrap();
        std::fs::write(global_dir.join("rules.md"), "Global rule").unwrap();

        let global: ConfigFile = toml::from_str(r#"instructions_file = "rules.md""#).unwrap();
        let project: ConfigFile = toml::from_str("concurrency = 4").unwrap();
        let cfg = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(global_dir.join("config.toml")),
                    global,
                ),
                (
                    ConfigSource::Project,
                    Some(project_dir.join(".mercury.toml")),
                    project,
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(cfg.instructions.as_deref(), Some("Global rule"));
    }

    #[test]
    fn missing_instructions_file_fails_with_path() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_path = dir.path().join(".mercury.toml");
        std::fs::write(&cfg_path, r#"instructions_file = "NO_SUCH_RULES.md""#).unwrap();

        let err = Config::load(Some(&cfg_path)).unwrap_err().to_string();
        assert!(
            err.contains("NO_SUCH_RULES.md"),
            "expected missing path in error, got: {err}"
        );
    }

    #[test]
    fn normalize_env_value_trims_and_ignores_blank() {
        assert_eq!(normalize_env_value(None), None);
        assert_eq!(normalize_env_value(Some(String::new())), None);
        assert_eq!(normalize_env_value(Some("   \t\n ".to_string())), None);
        assert_eq!(
            normalize_env_value(Some("  /tmp/mercury.toml  ".to_string())),
            Some("/tmp/mercury.toml".to_string())
        );
    }

    #[test]
    fn home_dir_with_trims_and_falls_back_to_userprofile() {
        let padded_home = |name: &str| match name {
            "HOME" => Some("  /home/alice \t".to_string()),
            "USERPROFILE" => Some("C:\\Users\\Alice".to_string()),
            _ => None,
        };
        assert_eq!(
            home_dir_with(padded_home),
            Some(PathBuf::from("/home/alice"))
        );

        let blank_home_with_userprofile = |name: &str| match name {
            "HOME" => Some("   \n\t ".to_string()),
            "USERPROFILE" => Some("  C:\\Users\\Alice  ".to_string()),
            _ => None,
        };
        assert_eq!(
            home_dir_with(blank_home_with_userprofile),
            Some(PathBuf::from("C:\\Users\\Alice"))
        );

        let all_blank = |name: &str| match name {
            "HOME" => Some("   ".to_string()),
            "USERPROFILE" => Some("".to_string()),
            _ => None,
        };
        assert_eq!(home_dir_with(all_blank), None);
        assert_eq!(home_dir_with(|_| None), None);
    }

    #[test]
    fn xdg_config_dir_with_trims_and_falls_back() {
        let padded_xdg = |name: &str| match name {
            "XDG_CONFIG_HOME" => Some("  /custom/xdg  ".to_string()),
            "HOME" => Some("/home/alice".to_string()),
            _ => None,
        };
        assert_eq!(
            xdg_config_dir_with(padded_xdg),
            Some(PathBuf::from("/custom/xdg"))
        );

        let blank_xdg_with_home = |name: &str| match name {
            "XDG_CONFIG_HOME" => Some("  \t\n ".to_string()),
            "HOME" => Some("  /home/alice ".to_string()),
            _ => None,
        };
        assert_eq!(
            xdg_config_dir_with(blank_xdg_with_home),
            Some(PathBuf::from("/home/alice").join(".config"))
        );

        let blank_xdg_and_home_with_userprofile = |name: &str| match name {
            "XDG_CONFIG_HOME" => Some("   ".to_string()),
            "HOME" => Some("".to_string()),
            "USERPROFILE" => Some(" C:\\Users\\Alice ".to_string()),
            _ => None,
        };
        assert_eq!(
            xdg_config_dir_with(blank_xdg_and_home_with_userprofile),
            Some(PathBuf::from("C:\\Users\\Alice").join(".config"))
        );

        let all_blank = |name: &str| match name {
            "XDG_CONFIG_HOME" => Some("   ".to_string()),
            "HOME" => Some("   ".to_string()),
            "USERPROFILE" => Some("\t".to_string()),
            _ => None,
        };
        assert_eq!(xdg_config_dir_with(all_blank), None);
        assert_eq!(xdg_config_dir_with(|_| None), None);
    }

    #[test]
    fn max_cost_usd_rejects_non_positive_and_non_finite() {
        for raw in [
            "max_cost_usd = 0",
            "max_cost_usd = 0.0",
            "max_cost_usd = -1",
            "max_cost_usd = nan",
            "max_cost_usd = inf",
            "max_cost_usd = -inf",
        ] {
            let file: ConfigFile = toml::from_str(raw).unwrap();
            let err = Config::from_file(file, vec![]).unwrap_err().to_string();
            assert!(
                err.contains("max_cost_usd"),
                "expected max_cost_usd in error for `{raw}`, got: {err}"
            );
        }

        let valid: ConfigFile = toml::from_str("max_cost_usd = 0.25").unwrap();
        let cfg = Config::from_file(valid, vec![]).unwrap();
        assert_eq!(cfg.max_cost_usd, Some(0.25));
    }

    #[test]
    fn provider_rejects_blank_or_non_http_base_url_and_blank_model() {
        let cases = [
            (
                "preset blank base_url",
                r#"
[providers.zenmux]
base_url = "   "
"#,
                "zenmux",
                "base_url",
            ),
            (
                "preset non-http base_url",
                r#"
[providers.zenmux]
base_url = "ftp://zenmux.ai/api/v1"
"#,
                "zenmux",
                "base_url",
            ),
            (
                "preset blank model",
                r#"
[providers.zenmux]
model = "   "
"#,
                "zenmux",
                "model",
            ),
            (
                "custom blank base_url",
                r#"
[providers.custom]
base_url = ""
model = "m"
"#,
                "custom",
                "base_url",
            ),
            (
                "custom non-http base_url",
                r#"
[providers.custom]
base_url = "example.com/v1"
model = "m"
"#,
                "custom",
                "base_url",
            ),
            (
                "custom blank model",
                r#"
[providers.custom]
base_url = "https://example.com/v1"
model = "  "
"#,
                "custom",
                "model",
            ),
        ];

        for (label, raw, provider, field) in cases {
            let file: ConfigFile = toml::from_str(raw).unwrap();
            let err = Config::from_file(file, vec![]).unwrap_err().to_string();
            assert!(
                err.contains(provider) && err.contains(field),
                "{label}: expected `{provider}` and `{field}` in error, got: {err}"
            );
        }
    }

    #[test]
    fn empty_fallback_rejected_under_auto_and_allowed_for_named_default() {
        for raw in [
            r#"fallback = []"#,
            r#"
default = "auto"
fallback = []
"#,
        ] {
            let file: ConfigFile = toml::from_str(raw).unwrap();
            let err = Config::from_file(file, vec![]).unwrap_err().to_string();
            assert!(
                err.contains("fallback"),
                "expected fallback in error for `{raw}`, got: {err}"
            );
        }

        let named: ConfigFile = toml::from_str(
            r#"
default = "zenmux"
fallback = []
"#,
        )
        .unwrap();
        let cfg = Config::from_file(named, vec![]).unwrap();
        assert_eq!(cfg.default, "zenmux");
        assert!(cfg.fallback.is_empty());
    }

    #[test]
    fn apply_model_override_skips_unchanged_and_handles_pricing_and_diffusion() {
        // None or identical model is a no-op, preserving explicit diffusion flag and prices.
        let mut p = presets()["zenmux"].clone();
        p.diffusion = false;
        p.apply_model_override(None);
        assert_eq!(p.model, "inclusionai/llada2.1-flash");
        assert!(!p.diffusion);
        assert_eq!(p.price_in_per_mtok, Some(0.28));
        assert_eq!(p.price_out_per_mtok, Some(2.85));

        p.apply_model_override(Some("inclusionai/llada2.1-flash"));
        assert!(!p.diffusion);
        assert_eq!(p.price_in_per_mtok, Some(0.28));
        assert_eq!(p.price_out_per_mtok, Some(2.85));

        // Different non-diffusion model clears non-zero prices and updates diffusion.
        let mut paid = presets()["zenmux"].clone();
        paid.apply_model_override(Some("qwen/qwen3-coder"));
        assert_eq!(paid.model, "qwen/qwen3-coder");
        assert!(!paid.diffusion);
        assert_eq!(paid.price_in_per_mtok, None);
        assert_eq!(paid.price_out_per_mtok, None);

        // Different diffusion model clears non-zero prices and enables diffusion.
        let mut autoreg = presets()["openrouter"].clone();
        autoreg.apply_model_override(Some("inclusionai/llada2.1-flash"));
        assert_eq!(autoreg.model, "inclusionai/llada2.1-flash");
        assert!(autoreg.diffusion);
        assert_eq!(autoreg.price_in_per_mtok, None);
        assert_eq!(autoreg.price_out_per_mtok, None);

        // Zero-priced provider (e.g. local) preserves zero pricing across model override.
        let mut local = presets()["local"].clone();
        local.apply_model_override(Some("qwen3-coder"));
        assert_eq!(local.model, "qwen3-coder");
        assert!(!local.diffusion);
        assert_eq!(local.price_in_per_mtok, Some(0.0));
        assert_eq!(local.price_out_per_mtok, Some(0.0));
    }

    #[test]
    fn provider_readiness_classifies_states_and_unready_status() {
        let mut file = ConfigFile::default();
        file.providers.insert(
            "no_auth".into(),
            ProviderOverride {
                base_url: Some("http://127.0.0.1:4000/v1".into()),
                model: Some("m".into()),
                ..ProviderOverride::default()
            },
        );
        file.providers.insert(
            "needs_key".into(),
            ProviderOverride {
                base_url: Some("https://example.com/v1".into()),
                model: Some("m".into()),
                api_key_env: Some("MERCURY_TEST_SURELY_UNSET_READINESS_KEY".into()),
                ..ProviderOverride::default()
            },
        );
        let cfg = Config::from_file(file, vec![]).unwrap();

        assert_eq!(cfg.provider_readiness("no_auth"), ProviderReadiness::Ready);
        assert!(cfg.provider_readiness("no_auth").is_ready());
        assert_eq!(
            cfg.provider_readiness("no_auth")
                .unready_status(&cfg.providers["no_auth"]),
            None
        );

        assert_eq!(
            cfg.provider_readiness("needs_key"),
            ProviderReadiness::MissingKey
        );
        assert!(!cfg.provider_readiness("needs_key").is_ready());
        assert_eq!(
            cfg.provider_readiness("needs_key")
                .unready_status(&cfg.providers["needs_key"]),
            Some((
                "missing_key",
                "set $MERCURY_TEST_SURELY_UNSET_READINESS_KEY or run `mercury keys set MERCURY_TEST_SURELY_UNSET_READINESS_KEY`".to_string()
            ))
        );

        if env::var("MERCURY_LOCAL_URL").is_err() {
            assert_eq!(
                cfg.provider_readiness("local"),
                ProviderReadiness::NotConfigured
            );
            assert_eq!(
                cfg.provider_readiness("local")
                    .unready_status(&cfg.providers["local"]),
                Some((
                    "not_configured",
                    "set MERCURY_LOCAL_URL or add [providers.local] in config".to_string()
                ))
            );
        }

        assert_eq!(
            cfg.provider_readiness("unknown"),
            ProviderReadiness::NotConfigured
        );
    }

    #[test]
    fn select_providers_resolves_named_all_and_unknown() {
        let cfg = Config::from_file(ConfigFile::default(), vec![]).unwrap();

        let all_none = cfg.select_providers(None).unwrap();
        let all_auto = cfg.select_providers(Some("auto")).unwrap();
        let expected_names: Vec<String> = cfg.providers.keys().cloned().collect();
        assert_eq!(
            all_none.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
            expected_names
        );
        assert_eq!(all_none, all_auto);

        let single = cfg.select_providers(Some("zenmux")).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].0, "zenmux");
        assert_eq!(single[0].1, cfg.providers["zenmux"]);

        let err = cfg.select_providers(Some("nope")).unwrap_err().to_string();
        assert_eq!(err, "unknown provider `nope` (see `mercury providers`)");
    }

    #[test]
    fn is_provider_ready_for_allows_explicit_unconfigured_local() {
        let mut file = ConfigFile::default();
        file.providers.insert(
            "needs_key".into(),
            ProviderOverride {
                base_url: Some("http://127.0.0.1:9/v1".into()),
                model: Some("m".into()),
                api_key_env: Some("MERCURY_TEST_SURELY_UNSET_KEY".into()),
                ..ProviderOverride::default()
            },
        );
        let cfg = Config::from_file(file, vec![]).unwrap();
        assert!(!cfg.local_configured);
        if env::var("MERCURY_LOCAL_URL").is_err() {
            assert!(!cfg.is_provider_ready("local"));
            assert!(!cfg.is_provider_ready_for("local", false));
        }
        assert!(cfg.is_provider_ready_for("local", true));
        assert!(!cfg.is_provider_ready_for("needs_key", false));
        assert!(!cfg.is_provider_ready_for("needs_key", true));
        assert!(!cfg.is_provider_ready_for("nonexistent", true));
    }

    #[test]
    fn expand_tilde_and_relative_config_paths() {
        let home = PathBuf::from("/fake/home");
        let base = PathBuf::from("/repo/dir");

        assert_eq!(
            resolve_config_path_with_home("~", Some(&home), Some(&home), "[logging].path").unwrap(),
            home
        );
        assert_eq!(
            resolve_config_path_with_home(
                "~/.local/state/mercury/logs.jsonl",
                Some(&base),
                Some(&home),
                "[logging].path",
            )
            .unwrap(),
            home.join(".local/state/mercury/logs.jsonl")
        );
        assert_eq!(
            resolve_config_path_with_home(
                "~\\logs.jsonl",
                Some(&base),
                Some(&home),
                "MERCURY_LOG_FILE",
            )
            .unwrap(),
            home.join("logs.jsonl")
        );
        // `~other/` must not expand to the current user's home directory.
        assert_eq!(
            resolve_config_path_with_home(
                "~other/logs.jsonl",
                Some(&base),
                Some(&home),
                "[logging].path",
            )
            .unwrap(),
            base.join("~other/logs.jsonl")
        );
        assert_eq!(
            resolve_config_path_with_home(
                ".mercury/logs.jsonl",
                Some(&base),
                Some(&home),
                "[logging].path",
            )
            .unwrap(),
            base.join(".mercury/logs.jsonl")
        );

        let err = resolve_config_path_with_home(
            "~/.local/state/mercury/logs.jsonl",
            Some(&base),
            None,
            "[logging].path",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("HOME"), "{err}");
        assert!(err.contains("USERPROFILE"), "{err}");
        assert!(err.contains("[logging].path"), "{err}");
    }

    #[test]
    fn layered_logging_path_resolves_against_declaring_config() {
        let dir = tempfile::tempdir().unwrap();
        let global_dir = dir.path().join("global");
        let project_dir = dir.path().join("project");
        std::fs::create_dir_all(&global_dir).unwrap();
        std::fs::create_dir_all(&project_dir).unwrap();

        let global: ConfigFile = toml::from_str(
            r#"[logging]
path = "global-logs.jsonl"
"#,
        )
        .unwrap();
        let project_only_content: ConfigFile = toml::from_str(
            r#"[logging]
content = "preview"
"#,
        )
        .unwrap();

        let cfg = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(global_dir.join("config.toml")),
                    global.clone(),
                ),
                (
                    ConfigSource::Project,
                    Some(project_dir.join(".mercury.toml")),
                    project_only_content,
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            cfg.logging.path.as_deref(),
            Some(global_dir.join("global-logs.jsonl").as_path())
        );

        let project_override: ConfigFile = toml::from_str(
            r#"[logging]
path = ".mercury/logs.jsonl"
"#,
        )
        .unwrap();
        let cfg2 = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(global_dir.join("config.toml")),
                    global,
                ),
                (
                    ConfigSource::Project,
                    Some(project_dir.join(".mercury.toml")),
                    project_override,
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            cfg2.logging.path.as_deref(),
            Some(project_dir.join(".mercury/logs.jsonl").as_path())
        );
    }

    #[test]
    fn inspect_logging_merges_layers_and_tracks_env_overrides() {
        let global: ConfigFile = toml::from_str(
            r#"
[logging]
enabled = true
content = "preview"
max_chars = 1024
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[logging]
path = "/tmp/project-mercury.jsonl"
max_chars = 256
"#,
        )
        .unwrap();

        let cfg = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(PathBuf::from("/g/config.toml")),
                    global.clone(),
                ),
                (
                    ConfigSource::Project,
                    Some(PathBuf::from("/p/.mercury.toml")),
                    project.clone(),
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        let report = cfg.inspect(None, None);
        assert!(report.logging.enabled);
        // `/tmp/...` is root-relative (not absolute) on Windows, so it resolves
        // against the declaring config's directory there.
        let expected_path =
            resolve_relative_path("/tmp/project-mercury.jsonl", Some(Path::new("/p")))
                .display()
                .to_string();
        assert_eq!(report.logging.path.as_deref(), Some(expected_path.as_str()));
        assert_eq!(report.logging.content, LogContentMode::Preview);
        assert_eq!(report.logging.max_chars, 256);
        assert_eq!(
            report.logging.field_sources["enabled"],
            ConfigSource::Global
        );
        assert_eq!(report.logging.field_sources["path"], ConfigSource::Project);
        assert_eq!(
            report.logging.field_sources["content"],
            ConfigSource::Global
        );
        assert_eq!(
            report.logging.field_sources["max_chars"],
            ConfigSource::Project
        );

        let cfg_env = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(PathBuf::from("/g/config.toml")),
                    global,
                ),
                (
                    ConfigSource::Project,
                    Some(PathBuf::from("/p/.mercury.toml")),
                    project,
                ),
            ],
            None,
            None,
            None,
            true,
            Some("https://alice:topsecret@logs.example.com/mercury.jsonl?api_key=tok123"),
        )
        .unwrap();
        let report_env = cfg_env.inspect(None, None);
        assert!(!report_env.logging.enabled);
        assert_eq!(
            report_env.logging.path.as_deref(),
            Some("https://[REDACTED]@logs.example.com/mercury.jsonl?api_key=[REDACTED]")
        );
        assert_eq!(
            report_env.logging.field_sources["enabled"],
            ConfigSource::Env
        );
        assert_eq!(report_env.logging.field_sources["path"], ConfigSource::Env);
        assert_eq!(
            report_env.logging.field_sources["content"],
            ConfigSource::Global
        );
        assert_eq!(
            report_env.logging.field_sources["max_chars"],
            ConfigSource::Project
        );
    }

    #[test]
    fn inspect_instructions_replaces_stale_layer_sources_and_truncates_preview() {
        let dir = tempfile::tempdir().unwrap();
        let global_dir = dir.path().join("global");
        let project_dir = dir.path().join("project");
        std::fs::create_dir_all(&global_dir).unwrap();
        std::fs::create_dir_all(&project_dir).unwrap();
        std::fs::write(global_dir.join("global.md"), "Global file rule").unwrap();
        std::fs::write(project_dir.join("project.md"), "Project file rule").unwrap();

        // Default: no instructions configured, logging defaults are preset.
        let default_cfg =
            Config::from_layers_with_env(vec![], None, None, None, false, None).unwrap();
        let default_report = default_cfg.inspect(None, None);
        assert!(!default_report.instructions.configured);
        assert_eq!(default_report.instructions.file, None);
        assert_eq!(default_report.instructions.char_count, 0);
        assert_eq!(default_report.instructions.preview, None);
        assert_eq!(default_report.instructions.text, None);
        assert_eq!(default_report.instructions.source, None);
        for key in ["enabled", "path", "content", "max_chars"] {
            assert_eq!(
                default_report.logging.field_sources[key],
                ConfigSource::Preset
            );
        }

        // Project inline instructions replaces global instructions_file + inline instructions.
        let global: ConfigFile = toml::from_str(
            r#"
instructions_file = "global.md"
instructions = "Global inline rule"
"#,
        )
        .unwrap();
        let long_tail = "é".repeat(140);
        let project_inline: ConfigFile = toml::from_str(&format!(
            "instructions = \"Line one.\\n\\nLine two {long_tail}\""
        ))
        .unwrap();
        let cfg_inline = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(global_dir.join("config.toml")),
                    global.clone(),
                ),
                (
                    ConfigSource::Project,
                    Some(project_dir.join(".mercury.toml")),
                    project_inline,
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            cfg_inline.setting_sources.get("instructions"),
            Some(&ConfigSource::Project)
        );
        assert!(!cfg_inline.setting_sources.contains_key("instructions_file"));
        let report_inline = cfg_inline.inspect(None, None);
        assert!(report_inline.instructions.configured);
        assert_eq!(report_inline.instructions.file, None);
        assert_eq!(
            report_inline.instructions.source,
            Some(ConfigSource::Project)
        );
        let preview = report_inline.instructions.preview.as_deref().unwrap();
        assert!(!preview.contains('\n'));
        assert!(preview.starts_with("Line one. Line two "));
        assert!(preview.ends_with('…'));
        assert_eq!(preview.chars().count(), INSTRUCTIONS_PREVIEW_MAX_CHARS + 1);
        assert!(report_inline
            .instructions
            .text
            .as_deref()
            .unwrap()
            .contains("Line one.\n\nLine two "));

        // Project instructions_file replaces global inline instructions without stale source.
        let project_file: ConfigFile =
            toml::from_str(r#"instructions_file = "project.md""#).unwrap();
        let cfg_file = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(global_dir.join("config.toml")),
                    global,
                ),
                (
                    ConfigSource::Project,
                    Some(project_dir.join(".mercury.toml")),
                    project_file,
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        assert!(!cfg_file.setting_sources.contains_key("instructions"));
        assert_eq!(
            cfg_file.setting_sources.get("instructions_file"),
            Some(&ConfigSource::Project)
        );
        let report_file = cfg_file.inspect(None, None);
        assert!(report_file.instructions.configured);
        assert_eq!(
            report_file.instructions.file.as_deref(),
            Some(project_dir.join("project.md").to_string_lossy().as_ref())
        );
        assert_eq!(report_file.instructions.source, Some(ConfigSource::Project));
        assert_eq!(
            report_file.instructions.text.as_deref(),
            Some("Project file rule")
        );
        assert_eq!(
            report_file.instructions.preview.as_deref(),
            Some("Project file rule")
        );
        assert_eq!(
            report_file.instructions.char_count,
            "Project file rule".chars().count()
        );
    }

    #[test]
    fn validate_positive_usd_accepts_positive_and_rejects_invalid() {
        assert_eq!(validate_positive_usd(0.0001, "--max-cost").unwrap(), 0.0001);
        assert_eq!(validate_positive_usd(1.5, "--max-cost").unwrap(), 1.5);
        for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_positive_usd(bad, "--max-cost")
                .unwrap_err()
                .to_string();
            assert!(err.contains("--max-cost"), "got: {err}");
            assert!(err.contains("finite number greater than 0"), "got: {err}");
        }
    }

    #[test]
    fn validate_provider_checks_timeout_and_price_bounds() {
        let make_provider = |timeout_secs, price_in, price_out| {
            let mut file = ConfigFile::default();
            file.providers.insert(
                "custom".into(),
                ProviderOverride {
                    base_url: Some("https://example.com/v1".into()),
                    model: Some("m".into()),
                    timeout_secs,
                    price_in_per_mtok: price_in,
                    price_out_per_mtok: price_out,
                    ..ProviderOverride::default()
                },
            );
            Config::from_file(file, vec![])
        };

        // Zero pricing and positive timeout are valid (matches local preset).
        assert!(make_provider(Some(1), Some(0.0), Some(0.0)).is_ok());

        let err = make_provider(Some(0), None, None).unwrap_err().to_string();
        assert!(
            err.contains("custom") && err.contains("timeout_secs"),
            "got: {err}"
        );

        for bad in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err_in = make_provider(Some(10), Some(bad), Some(0.0))
                .unwrap_err()
                .to_string();
            assert!(
                err_in.contains("custom") && err_in.contains("price_in_per_mtok"),
                "got: {err_in}"
            );

            let err_out = make_provider(Some(10), Some(0.0), Some(bad))
                .unwrap_err()
                .to_string();
            assert!(
                err_out.contains("custom") && err_out.contains("price_out_per_mtok"),
                "got: {err_out}"
            );
        }
    }

    #[test]
    fn templates_merge_across_layers_and_resolve_relative_schema() {
        let global_dir = PathBuf::from("/tmp/global-cfg");
        let project_dir = PathBuf::from("/tmp/project-cfg");
        let global: ConfigFile = toml::from_str(
            r#"
[templates.shared]
description = "global shared"
prompt = "Global {{x}}"
schema = "schemas/global.json"

[templates.global_only]
prompt = "Inline"
schema = '{"type":"object"}'
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[templates.shared]
description = "project shared"
prompt = "Project {{y}}"
schema = "./schemas/project.json"
temperature = 0.1
max_tokens = 256
no_instructions = true
[templates.shared.defaults]
y = "default-y"
"#,
        )
        .unwrap();

        let cfg = Config::from_layers_with_env(
            vec![
                (
                    ConfigSource::Global,
                    Some(global_dir.join("config.toml")),
                    global,
                ),
                (
                    ConfigSource::Project,
                    Some(project_dir.join(".mercury.toml")),
                    project,
                ),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();

        let shared = cfg.get_template("shared").unwrap();
        assert_eq!(shared.description.as_deref(), Some("project shared"));
        assert_eq!(shared.prompt.as_deref(), Some("Project {{y}}"));
        assert_eq!(
            shared.schema.as_deref(),
            Some(
                project_dir
                    .join("schemas")
                    .join("project.json")
                    .to_string_lossy()
                    .as_ref()
            )
        );
        assert_eq!(shared.temperature, Some(0.1));
        assert_eq!(shared.max_tokens, Some(256));
        assert_eq!(shared.no_instructions, Some(true));
        assert_eq!(
            shared.defaults.get("y").map(String::as_str),
            Some("default-y")
        );
        assert_eq!(cfg.template_source("shared"), Some(ConfigSource::Project));

        let global_only = cfg.get_template("global_only").unwrap();
        assert_eq!(global_only.schema.as_deref(), Some(r#"{"type":"object"}"#));
        assert_eq!(
            cfg.template_source("global_only"),
            Some(ConfigSource::Global)
        );

        let err = cfg.get_template("unknown").unwrap_err();
        assert!(err.is::<UsageError>());

        // Unknown field in [templates.<name>] must fail deserialization.
        let bad: Result<ConfigFile, _> = toml::from_str(
            r#"
[templates.bad]
unknown_knob = 123
"#,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn provider_headers_and_auth_header_parse_merge_and_attribute_sources() {
        let global: ConfigFile = toml::from_str(
            r#"
[providers.openrouter]
headers = { "HTTP-Referer" = "https://global.example", "X-Title" = "GlobalApp" }

[providers.azure]
base_url = "https://azure.example/openai/deployments/gpt/v1"
model = "gpt-4o"
api_key_env = "AZURE_OPENAI_API_KEY"
auth_header = "api-key"
headers = { "X-Tenant" = "global-tenant", "X-API-Key" = "hdr-secret-global" }
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[providers.openrouter]
headers = { "x-title" = "ProjectApp" }

[providers.azure]
auth_prefix = "ApiKey "
headers = { "x-tenant" = "project-tenant" }
"#,
        )
        .unwrap();

        let cfg = Config::from_layers_with_env(
            vec![
                (ConfigSource::Global, None, global),
                (ConfigSource::Project, None, project),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();

        let openrouter = &cfg.providers["openrouter"];
        assert_eq!(openrouter.headers.len(), 2);
        assert_eq!(
            openrouter.headers.get("HTTP-Referer").map(String::as_str),
            Some("https://global.example")
        );
        assert!(
            !openrouter.headers.contains_key("X-Title"),
            "project `x-title` should replace global `X-Title` case-insensitively"
        );
        assert_eq!(
            openrouter.headers.get("x-title").map(String::as_str),
            Some("ProjectApp")
        );
        assert_eq!(openrouter.effective_auth_header(), "Authorization");
        assert_eq!(openrouter.effective_auth_prefix(), "Bearer ");

        let azure = &cfg.providers["azure"];
        assert_eq!(azure.effective_auth_header(), "api-key");
        assert_eq!(azure.effective_auth_prefix(), "ApiKey ");
        assert_eq!(
            azure.headers.get("x-tenant").map(String::as_str),
            Some("project-tenant")
        );
        assert!(!azure.headers.contains_key("X-Tenant"));

        // Custom auth_header without explicit auth_prefix defaults to empty prefix.
        let mut custom_no_prefix = azure.clone();
        custom_no_prefix.auth_prefix = None;
        assert_eq!(custom_no_prefix.effective_auth_prefix(), "");

        // Explicit Authorization header still defaults to "Bearer ", unless auth_prefix = "".
        let mut explicit_auth = openrouter.clone();
        explicit_auth.auth_header = Some("Authorization".into());
        assert_eq!(explicit_auth.effective_auth_prefix(), "Bearer ");
        explicit_auth.auth_prefix = Some(String::new());
        assert_eq!(explicit_auth.effective_auth_prefix(), "");

        let report = cfg.inspect(None, None);
        let azure_report = &report.providers["azure"];
        assert_eq!(azure_report.auth_header.as_deref(), Some("api-key"));
        assert_eq!(azure_report.auth_prefix.as_deref(), Some("ApiKey "));
        assert_eq!(
            azure_report.headers.get("x-tenant").map(String::as_str),
            Some("project-tenant")
        );
        assert_eq!(
            azure_report.headers.get("X-API-Key").map(String::as_str),
            Some(REDACTED)
        );
        assert_eq!(
            azure_report.field_sources.get("auth_header"),
            Some(&ConfigSource::Global)
        );
        assert_eq!(
            azure_report.field_sources.get("auth_prefix"),
            Some(&ConfigSource::Project)
        );
        assert_eq!(
            azure_report.field_sources.get("headers"),
            Some(&ConfigSource::Project)
        );
    }

    #[test]
    fn validate_provider_rejects_invalid_reserved_and_duplicate_headers() {
        let load = |toml_str: &str| -> Result<Config> {
            let file: ConfigFile = toml::from_str(toml_str)?;
            Config::from_file(file, vec![])
        };

        // Empty header name
        let err = load(
            r#"
[providers.openrouter]
headers = { "" = "val" }
"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("empty header name"), "got: {err}");

        // Invalid header name characters
        let err = load(
            r#"
[providers.openrouter]
headers = { "Bad Header" = "val" }
"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("invalid header name"), "got: {err}");

        // Control character in header value
        let err = load(
            r#"
[providers.openrouter]
headers = { "X-Title" = "bad\r\nInjected: 1" }
"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("invalid HTTP header value"), "got: {err}");

        // Reserved transport headers in `headers`
        for reserved in ["Host", "host", "Content-Length", "content-length"] {
            let err = load(&format!(
                "[providers.openrouter]\nheaders = {{ \"{reserved}\" = \"123\" }}\n"
            ))
            .unwrap_err()
            .to_string();
            assert!(err.contains("reserved transport header"), "got: {err}");
        }

        // Duplicate case-insensitive header names in the same table
        let err = load(
            r#"
[providers.openrouter]
headers = { "X-Title" = "A", "x-title" = "B" }
"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("duplicate HTTP header"), "got: {err}");

        // Invalid / empty / reserved auth_header
        for bad_auth in ["", "Bad Header", "Host", "Content-Length"] {
            let err = load(&format!(
                "[providers.openrouter]\nauth_header = \"{bad_auth}\"\n"
            ))
            .unwrap_err()
            .to_string();
            assert!(err.contains("auth_header"), "got: {err}");
        }

        // Control character in auth_prefix
        let err = load(
            r#"
[providers.openrouter]
auth_prefix = "Bearer \n"
"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("auth_prefix"), "got: {err}");
    }

    #[test]
    fn redact_headers_map_and_secret_values_mask_sensitive_headers() {
        let mut headers = BTreeMap::new();
        headers.insert(
            "HTTP-Referer".to_string(),
            "https://mercury.dev".to_string(),
        );
        headers.insert("X-Title".to_string(), "Mercury".to_string());
        headers.insert(
            "Authorization".to_string(),
            "Bearer top-secret-token-999".to_string(),
        );
        headers.insert("X-API-Key".to_string(), "gw-key-secret-123".to_string());
        headers.insert("X-Gateway-Token".to_string(), "tok-secret-456".to_string());

        let redacted = redact_headers_map(&headers);
        assert_eq!(redacted["HTTP-Referer"], "https://mercury.dev");
        assert_eq!(redacted["X-Title"], "Mercury");
        assert_eq!(redacted["Authorization"], REDACTED);
        assert_eq!(redacted["X-API-Key"], REDACTED);
        assert_eq!(redacted["X-Gateway-Token"], REDACTED);

        let mut p = presets_with_env(None, None).remove("local").unwrap();
        p.headers = headers;
        let secrets = p.secret_values();
        assert!(secrets.contains(&"Bearer top-secret-token-999".to_string()));
        assert!(secrets.contains(&"top-secret-token-999".to_string()));
        assert!(secrets.contains(&"gw-key-secret-123".to_string()));
        assert!(secrets.contains(&"tok-secret-456".to_string()));
        assert!(!secrets.contains(&"https://mercury.dev".to_string()));
        assert!(!secrets.contains(&"Mercury".to_string()));
    }

    #[test]
    fn aliases_include_builtin_presets_and_merge_across_layers_with_sources() {
        let global: ConfigFile = toml::from_str(
            r#"
[aliases]
fast = "openrouter:qwen/qwen3-coder"
flash = "openrouter:custom-flash"
mini = ""
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[aliases]
fast = "zenmux:inclusionai/llada2.1-flash"
review = "deepseek/deepseek-v4-flash:free"
deepseek = ""
"#,
        )
        .unwrap();
        let explicit: ConfigFile = toml::from_str(
            r#"
[aliases]
mini = "local:qwen2.5-coder:7b"
"#,
        )
        .unwrap();

        let cfg = Config::from_layers_with_env(
            vec![
                (ConfigSource::Global, None, global),
                (ConfigSource::Project, None, project),
                (ConfigSource::Explicit, None, explicit),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();

        // `deepseek` was unset in project; `mini` was unset in global then re-set in explicit.
        assert!(!cfg.aliases.contains_key("deepseek"));
        assert_eq!(cfg.aliases["mini"], "local:qwen2.5-coder:7b");
        assert_eq!(cfg.aliases["flash"], "openrouter:custom-flash");
        assert_eq!(cfg.aliases["fast"], "zenmux:inclusionai/llada2.1-flash");
        assert_eq!(cfg.aliases["review"], "deepseek/deepseek-v4-flash:free");

        // Provenance in setting_sources and Config::inspect
        assert!(!cfg.setting_sources.contains_key("aliases.deepseek"));
        assert_eq!(cfg.setting_sources["aliases.mini"], ConfigSource::Explicit);
        assert_eq!(cfg.setting_sources["aliases.flash"], ConfigSource::Global);
        assert_eq!(cfg.setting_sources["aliases.fast"], ConfigSource::Project);
        assert_eq!(cfg.setting_sources["aliases.review"], ConfigSource::Project);

        let report = cfg.inspect(None, None);
        assert!(!report.aliases.contains_key("deepseek"));
        assert_eq!(report.aliases["mini"].provider.as_deref(), Some("local"));
        assert_eq!(report.aliases["mini"].model, "qwen2.5-coder:7b");
        assert_eq!(report.aliases["mini"].source, ConfigSource::Explicit);
        assert_eq!(report.aliases["review"].provider, None);
        assert_eq!(
            report.aliases["review"].model,
            "deepseek/deepseek-v4-flash:free"
        );
        assert_eq!(report.aliases["review"].source, ConfigSource::Project);
    }

    #[test]
    fn resolve_model_target_handles_presets_explicit_provider_non_recursive_and_passthrough() {
        let file: ConfigFile = toml::from_str(
            r#"
[aliases]
chain = "flash"
bare = "qwen/qwen3-coder"
"#,
        )
        .unwrap();
        let cfg = Config::from_file(file, vec![]).unwrap();

        // Built-in alias resolves both provider and model when --provider is absent.
        assert_eq!(
            cfg.resolve_model_target(None, Some("flash")),
            ResolvedModelTarget {
                provider: Some("zenmux"),
                model: Some("inclusionai/llada2.1-flash"),
                alias: Some("flash"),
            }
        );
        assert_eq!(
            cfg.resolve_model_target(None, Some("mini")),
            ResolvedModelTarget {
                provider: Some("local"),
                model: Some("inclusionAI/LLaDA2.1-mini"),
                alias: Some("mini"),
            }
        );
        assert_eq!(
            cfg.resolve_model_target(None, Some("deepseek")),
            ResolvedModelTarget {
                provider: Some("openrouter"),
                model: Some("deepseek/deepseek-v4-flash"),
                alias: Some("deepseek"),
            }
        );

        // Explicit --provider keeps precedence while model still expands.
        assert_eq!(
            cfg.resolve_model_target(Some("openrouter"), Some("flash")),
            ResolvedModelTarget {
                provider: Some("openrouter"),
                model: Some("inclusionai/llada2.1-flash"),
                alias: Some("flash"),
            }
        );

        // Bare alias leaves provider untouched.
        assert_eq!(
            cfg.resolve_model_target(None, Some("bare")),
            ResolvedModelTarget {
                provider: None,
                model: Some("qwen/qwen3-coder"),
                alias: Some("bare"),
            }
        );

        // Single-step lookup: `chain` -> `"flash"` does NOT recursively expand `flash`.
        assert_eq!(
            cfg.resolve_model_target(None, Some("chain")),
            ResolvedModelTarget {
                provider: None,
                model: Some("flash"),
                alias: Some("chain"),
            }
        );

        // Unmatched model passes through verbatim.
        assert_eq!(
            cfg.resolve_model_target(Some("openrouter"), Some("openai/gpt-4o-mini")),
            ResolvedModelTarget {
                provider: Some("openrouter"),
                model: Some("openai/gpt-4o-mini"),
                alias: None,
            }
        );
    }

    #[test]
    fn alias_validation_rejects_empty_names_whitespace_targets_and_unknown_providers() {
        let load = |toml_str: &str| -> Result<Config> {
            let file: ConfigFile = toml::from_str(toml_str)?;
            Config::from_file(file, vec![])
        };

        for (case, snippet, expected) in [
            (
                "empty key",
                "[aliases]\n\"\" = \"openrouter:foo\"\n",
                "empty alias name",
            ),
            (
                "whitespace key",
                "[aliases]\n\"   \" = \"openrouter:foo\"\n",
                "empty alias name",
            ),
            (
                "whitespace target",
                "[aliases]\nfast = \"   \"\n",
                "whitespace-only target",
            ),
            (
                "unknown provider",
                "[aliases]\nfast = \"bogus:model-x\"\n",
                "unknown provider `bogus`",
            ),
            (
                "empty provider prefix",
                "[aliases]\nfast = \":model-x\"\n",
                "provider prefix before `:` cannot be empty",
            ),
            (
                "empty model after colon",
                "[aliases]\nfast = \"openrouter:\"\n",
                "model id after `openrouter:` cannot be empty",
            ),
        ] {
            let err = load(snippet).unwrap_err();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "case `{case}` should return UsageError, got: {err:#}"
            );
            assert!(
                err.to_string().contains(expected),
                "case `{case}` expected `{expected}`, got: {err}"
            );
        }
    }

    #[test]
    fn inspect_includes_cache_report_and_sources() {
        let global: ConfigFile = toml::from_str(
            r#"
history = true

[cache]
enabled = true
ttl_secs = 3600
"#,
        )
        .unwrap();
        let project: ConfigFile = toml::from_str(
            r#"
[cache]
dir = "/tmp/mercury-test-cache"
"#,
        )
        .unwrap();
        let cfg = Config::from_layers_with_env(
            vec![
                (ConfigSource::Global, None, global),
                (ConfigSource::Project, None, project),
            ],
            None,
            None,
            None,
            false,
            None,
        )
        .unwrap();
        let report = cfg.inspect(None, None);
        assert!(report.history);
        assert_eq!(report.setting_sources["history"], ConfigSource::Global);
        assert!(report.cache.enabled);
        assert_eq!(report.cache.ttl_secs, 3600);
        assert_eq!(report.cache.dir.as_deref(), Some("/tmp/mercury-test-cache"));
        assert_eq!(report.cache.field_sources["enabled"], ConfigSource::Global);
        assert_eq!(report.cache.field_sources["ttl_secs"], ConfigSource::Global);
        assert_eq!(report.cache.field_sources["dir"], ConfigSource::Project);
    }

    #[test]
    fn config_key_parse_supports_all_fields_and_rejects_unknown_and_secret_keys() {
        for key in [
            "default",
            "fallback",
            "concurrency",
            "max_cost_usd",
            "require_clean_git",
            "undo",
            "history",
            "instructions",
            "instructions_file",
            "logging.enabled",
            "logging.path",
            "logging.content",
            "logging.max_chars",
            "cache.enabled",
            "cache.dir",
            "cache.ttl_secs",
            "providers.zenmux.base_url",
            "providers.zenmux.model",
            "providers.zenmux.api_key_env",
            "providers.zenmux.diffusion",
            "providers.zenmux.price_in_per_mtok",
            "providers.zenmux.price_out_per_mtok",
            "providers.zenmux.timeout_secs",
            "providers.zenmux.request_usage_cost",
            "providers.zenmux.auth_header",
            "providers.zenmux.auth_prefix",
            "providers.zenmux.headers",
            "providers.zenmux.extra",
            "providers.zenmux.profiles",
        ] {
            let parsed = ConfigKey::parse(key).unwrap_or_else(|e| panic!("failed on {key}: {e}"));
            assert_eq!(parsed.canonical(), key);
        }

        for bad in [
            "",
            "unknown_key",
            "cache.unknown",
            "logging.level",
            "providers.zenmux",
            "providers.auto.model",
            "providers.zenmux.unknown",
            "providers.zenmux.headers.X-Test",
            "api_key",
            "providers.zenmux.api_key",
            "providers.zenmux.secret_token",
        ] {
            let err = ConfigKey::parse(bad).unwrap_err();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError for {bad:?}, got: {err:#}"
            );
        }

        let secret_err = ConfigKey::parse("providers.zenmux.api_key")
            .unwrap_err()
            .to_string();
        assert!(
            secret_err.contains("mercury keys set zenmux"),
            "{secret_err}"
        );
    }

    #[test]
    fn config_value_parse_validates_types_and_domain_invariants() {
        let bool_val = ConfigValue::parse_for_key(&ConfigKey::History, &["true".into()]).unwrap();
        assert_eq!(bool_val, ConfigValue::Bool(true));

        let fallback = ConfigValue::parse_for_key(
            &ConfigKey::Fallback,
            &["zenmux, openrouter".into(), "local".into()],
        )
        .unwrap();
        assert_eq!(
            fallback,
            ConfigValue::StringList(vec!["zenmux".into(), "openrouter".into(), "local".into()])
        );

        let ttl_zero = ConfigValue::parse_for_key(&ConfigKey::CacheTtlSecs, &["0".into()]).unwrap();
        assert_eq!(ttl_zero, ConfigValue::Int(0));

        let env_var = ConfigValue::parse_for_key(
            &ConfigKey::Provider {
                name: "custom".into(),
                field: ProviderField::ApiKeyEnv,
            },
            &["MY_CUSTOM_API_KEY".into()],
        )
        .unwrap();
        assert_eq!(env_var, ConfigValue::String("MY_CUSTOM_API_KEY".into()));

        for (key, vals) in [
            ("history", vec!["yes"]),
            ("concurrency", vec!["0"]),
            ("concurrency", vec!["abc"]),
            ("max_cost_usd", vec!["0"]),
            ("max_cost_usd", vec!["-1.5"]),
            ("logging.content", vec!["verbose"]),
            ("fallback", vec!["zenmux,"]),
            ("providers.custom.base_url", vec!["ftp://example.com"]),
            ("providers.custom.api_key_env", vec!["sk-live-secret-123"]),
            ("providers.custom.timeout_secs", vec!["0"]),
            ("providers.custom.price_in_per_mtok", vec!["-0.1"]),
            ("providers.custom.auth_header", vec!["Host"]),
            ("providers.custom.headers", vec!["foo"]),
        ] {
            let parsed_key = ConfigKey::parse(key).unwrap();
            let raw: Vec<String> = vals.into_iter().map(str::to_string).collect();
            let err = ConfigValue::parse_for_key(&parsed_key, &raw).unwrap_err();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError for {key}={raw:?}, got: {err:#}"
            );
        }
    }

    #[test]
    fn apply_config_set_and_unset_preserve_comments_and_clean_empty_tables() {
        let initial = r#"# User config header
default = "zenmux" # primary provider

[cache]
# Keep cache off by default
enabled = false # inline comment
"#;
        let updated =
            apply_config_set(initial, &ConfigKey::CacheEnabled, &ConfigValue::Bool(true)).unwrap();
        assert!(updated.contains("# User config header"), "{updated}");
        assert!(updated.contains("# primary provider"), "{updated}");
        assert!(updated.contains("# Keep cache off by default"), "{updated}");
        assert!(
            updated.contains("enabled = true # inline comment"),
            "{updated}"
        );

        let with_prov = apply_config_set(
            &updated,
            &ConfigKey::Provider {
                name: "zenmux".into(),
                field: ProviderField::TimeoutSecs,
            },
            &ConfigValue::Int(45),
        )
        .unwrap();
        assert!(with_prov.contains("[providers.zenmux]"), "{with_prov}");
        assert!(with_prov.contains("timeout_secs = 45"), "{with_prov}");

        // Unsetting the only field in [providers.zenmux] removes both empty tables.
        let (after_unset_prov, changed) = apply_config_unset(
            &with_prov,
            &ConfigKey::Provider {
                name: "zenmux".into(),
                field: ProviderField::TimeoutSecs,
            },
        )
        .unwrap();
        assert!(changed);
        assert!(
            !after_unset_prov.contains("timeout_secs"),
            "{after_unset_prov}"
        );
        assert!(
            !after_unset_prov.contains("[providers.zenmux]"),
            "{after_unset_prov}"
        );
        assert!(
            !after_unset_prov.contains("[providers]"),
            "{after_unset_prov}"
        );

        // Unsetting again is an idempotent no-op.
        let (_, changed_again) = apply_config_unset(
            &after_unset_prov,
            &ConfigKey::Provider {
                name: "zenmux".into(),
                field: ProviderField::TimeoutSecs,
            },
        )
        .unwrap();
        assert!(!changed_again);
    }

    #[test]
    fn resolve_edit_target_precedence_and_conflicts() {
        let root = tempfile::tempdir().unwrap();
        let explicit = root.path().join("explicit.toml");
        let project_dir = root.path().join("proj");
        std::fs::create_dir_all(&project_dir).unwrap();

        // --config takes precedence when --project is not set.
        let target =
            resolve_edit_target(Some(&explicit), false, false, Some(&project_dir)).unwrap();
        assert_eq!(target, explicit);

        // --project resolves to ./.mercury.toml when no ancestor exists.
        let target = resolve_edit_target(None, false, true, Some(&project_dir)).unwrap();
        assert_eq!(target, project_dir.join(PROJECT_CONFIG_NAME));

        // --global + --project fails with UsageError.
        let err = resolve_edit_target(None, true, true, Some(&project_dir)).unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));

        // --config + --project fails with UsageError.
        let err =
            resolve_edit_target(Some(&explicit), false, true, Some(&project_dir)).unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));
    }
    /// Runs an environment-mutating unit test in an isolated single-threaded child
    /// process so setting/removing `MERCURY_*`, `XDG_*`, `HOME`, or `USERPROFILE`
    /// cannot race with other parallel `config::tests` tests.
    fn run_isolated_env_test(test_name: &str, body: impl FnOnce()) {
        const CHILD_ENV: &str = "MERCURY_CONFIG_PATH_TEST_CHILD";
        if env::var_os(CHILD_ENV).as_deref() == Some(std::ffi::OsStr::new(test_name)) {
            body();
            return;
        }
        let exe = env::current_exe().expect("current_exe");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                &format!("config::tests::{test_name}"),
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, test_name)
            .output()
            .expect("spawn isolated config path test");
        assert!(
            output.status.success(),
            "isolated test `{test_name}` failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    fn clear_path_env() {
        for key in [
            "MERCURY_LOG_FILE",
            "MERCURY_CACHE_DIR",
            "MERCURY_CONVERSATIONS_FILE",
            "XDG_STATE_HOME",
            "XDG_CACHE_HOME",
            "HOME",
            "USERPROFILE",
        ] {
            env::remove_var(key);
        }
    }

    #[test]
    fn resolve_log_path_precedence_whitespace_and_tilde_errors() {
        run_isolated_env_test(
            "resolve_log_path_precedence_whitespace_and_tilde_errors",
            || {
                clear_path_env();
                let mut cfg = Config::from_file(ConfigFile::default(), vec![]).unwrap();
                env::set_var("HOME", "/home/alice");
                env::set_var("XDG_STATE_HOME", "/xdg/state");
                cfg.logging.path = Some(PathBuf::from("  ~/cfg/logs.jsonl  "));

                // Env override beats config field and trims whitespace + expands tilde.
                env::set_var("MERCURY_LOG_FILE", "  ~/env/logs.jsonl  ");
                assert_eq!(
                    cfg.resolve_log_path().unwrap(),
                    Some(PathBuf::from("/home/alice").join("env").join("logs.jsonl"))
                );

                // Whitespace-only env falls through to config field (trimmed + tilde-expanded).
                env::set_var("MERCURY_LOG_FILE", "   \t  ");
                assert_eq!(
                    cfg.resolve_log_path().unwrap(),
                    Some(PathBuf::from("/home/alice").join("cfg").join("logs.jsonl"))
                );

                // Whitespace-only config field falls through to default_log_path -> XDG_STATE_HOME.
                cfg.logging.path = Some(PathBuf::from("  \t "));
                assert_eq!(
                    cfg.resolve_log_path().unwrap(),
                    Some(
                        PathBuf::from("/xdg/state")
                            .join("mercury")
                            .join("logs.jsonl")
                    )
                );

                // Missing HOME/USERPROFILE reports exact error label for MERCURY_LOG_FILE.
                clear_path_env();
                env::set_var("MERCURY_LOG_FILE", " ~/env/logs.jsonl ");
                let env_err = cfg.resolve_log_path().unwrap_err().to_string();
                assert!(env_err.contains("MERCURY_LOG_FILE"), "{env_err}");
                assert!(env_err.contains("HOME"), "{env_err}");
                assert!(env_err.contains("USERPROFILE"), "{env_err}");

                // Missing HOME/USERPROFILE reports exact error label for [logging].path.
                env::set_var("MERCURY_LOG_FILE", "   ");
                cfg.logging.path = Some(PathBuf::from(" ~/cfg/logs.jsonl "));
                let cfg_err = cfg.resolve_log_path().unwrap_err().to_string();
                assert!(cfg_err.contains("[logging].path"), "{cfg_err}");
                assert!(cfg_err.contains("HOME"), "{cfg_err}");
                assert!(cfg_err.contains("USERPROFILE"), "{cfg_err}");
            },
        );
    }

    #[test]
    fn resolve_cache_dir_precedence_whitespace_and_tilde_errors() {
        run_isolated_env_test(
            "resolve_cache_dir_precedence_whitespace_and_tilde_errors",
            || {
                clear_path_env();
                let mut cfg = Config::from_file(ConfigFile::default(), vec![]).unwrap();
                env::set_var("HOME", "/home/alice");
                env::set_var("XDG_CACHE_HOME", "  /xdg/cache  ");
                cfg.cache.dir = Some(PathBuf::from("  ~/cfg/cache  "));

                // Env override beats config field and trims whitespace + expands tilde.
                env::set_var("MERCURY_CACHE_DIR", "  ~/env/cache  ");
                assert_eq!(
                    cfg.resolve_cache_dir().unwrap(),
                    Some(PathBuf::from("/home/alice").join("env").join("cache"))
                );
                assert_eq!(default_cache_dir(), Some(PathBuf::from("~/env/cache")));

                // Whitespace-only env falls through to config field (trimmed + tilde-expanded).
                env::set_var("MERCURY_CACHE_DIR", "   \n ");
                assert_eq!(
                    cfg.resolve_cache_dir().unwrap(),
                    Some(PathBuf::from("/home/alice").join("cfg").join("cache"))
                );

                // Whitespace-only config field falls through to default_cache_dir -> trimmed XDG_CACHE_HOME.
                cfg.cache.dir = Some(PathBuf::from("   "));
                assert_eq!(
                    cfg.resolve_cache_dir().unwrap(),
                    Some(
                        PathBuf::from("/xdg/cache")
                            .join("mercury")
                            .join("responses")
                    )
                );

                // Whitespace-only XDG_CACHE_HOME falls through to HOME/.cache/mercury/responses.
                env::set_var("XDG_CACHE_HOME", " \t ");
                assert_eq!(
                    cfg.resolve_cache_dir().unwrap(),
                    Some(
                        PathBuf::from("/home/alice")
                            .join(".cache")
                            .join("mercury")
                            .join("responses")
                    )
                );

                // Missing HOME/USERPROFILE reports exact error label for MERCURY_CACHE_DIR.
                clear_path_env();
                env::set_var("MERCURY_CACHE_DIR", " ~/env/cache ");
                let env_err = cfg.resolve_cache_dir().unwrap_err().to_string();
                assert!(env_err.contains("MERCURY_CACHE_DIR"), "{env_err}");
                assert!(env_err.contains("HOME"), "{env_err}");
                assert!(env_err.contains("USERPROFILE"), "{env_err}");

                // Missing HOME/USERPROFILE reports exact error label for [cache].dir.
                env::set_var("MERCURY_CACHE_DIR", "   ");
                cfg.cache.dir = Some(PathBuf::from(" ~/cfg/cache "));
                let cfg_err = cfg.resolve_cache_dir().unwrap_err().to_string();
                assert!(cfg_err.contains("[cache].dir"), "{cfg_err}");
                assert!(cfg_err.contains("HOME"), "{cfg_err}");
                assert!(cfg_err.contains("USERPROFILE"), "{cfg_err}");
            },
        );
    }

    #[test]
    fn conversations_and_default_log_path_env_handling() {
        run_isolated_env_test("conversations_and_default_log_path_env_handling", || {
            clear_path_env();
            env::set_var("HOME", "/home/alice");
            env::set_var("XDG_STATE_HOME", "  /xdg/state  ");

            // default_log_path preserves untrimmed MERCURY_LOG_FILE when non-empty.
            env::set_var("MERCURY_LOG_FILE", "  /tmp/untrimmed-logs.jsonl  ");
            assert_eq!(
                default_log_path(),
                Some(PathBuf::from("  /tmp/untrimmed-logs.jsonl  "))
            );

            // Whitespace-only MERCURY_LOG_FILE falls back to default_state_dir.
            env::set_var("MERCURY_LOG_FILE", "   \t ");
            assert_eq!(
                default_log_path(),
                Some(
                    PathBuf::from("/xdg/state")
                        .join("mercury")
                        .join("logs.jsonl")
                )
            );

            // default_conversations_path and resolve_conversations_path trim MERCURY_CONVERSATIONS_FILE.
            env::set_var("MERCURY_CONVERSATIONS_FILE", "  ~/conv/store.jsonl  ");
            assert_eq!(
                default_conversations_path(),
                Some(PathBuf::from("~/conv/store.jsonl"))
            );
            assert_eq!(
                resolve_conversations_path().unwrap(),
                Some(
                    PathBuf::from("/home/alice")
                        .join("conv")
                        .join("store.jsonl")
                )
            );

            // Whitespace-only MERCURY_CONVERSATIONS_FILE falls back to default_state_dir.
            env::set_var("MERCURY_CONVERSATIONS_FILE", "  \t  ");
            let expected_default = PathBuf::from("/xdg/state")
                .join("mercury")
                .join("conversations.jsonl");
            assert_eq!(default_conversations_path(), Some(expected_default.clone()));
            assert_eq!(
                resolve_conversations_path().unwrap(),
                Some(expected_default)
            );

            // Missing HOME/USERPROFILE reports exact error label for MERCURY_CONVERSATIONS_FILE.
            clear_path_env();
            env::set_var("MERCURY_CONVERSATIONS_FILE", " ~/conv/store.jsonl ");
            let err = resolve_conversations_path().unwrap_err().to_string();
            assert!(err.contains("MERCURY_CONVERSATIONS_FILE"), "{err}");
            assert!(err.contains("HOME"), "{err}");
            assert!(err.contains("USERPROFILE"), "{err}");
        });
    }
}
