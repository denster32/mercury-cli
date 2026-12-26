//! Opt-in content-addressed disk response cache.
//!
//! Stores non-empty, non-truncated chat completions as atomic `0o600` JSON files
//! inside a `0o700` directory, keyed by a pure-Rust FIPS 180-4 SHA-256 digest of
//! the canonical request parameters.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::OnceCell;

use crate::config::Provider;
use crate::ops;
use crate::provider::{redact_secrets, ChatOptions, Completion, Message};

/// On-disk cache entry format version. Bump when the entry schema or key layout changes.
pub const CACHE_VERSION: u32 = 2;

/// Default cache entry time-to-live: 14 days (in seconds). `0` disables expiration.
pub const DEFAULT_CACHE_TTL_SECS: u64 = 1_209_600;

/// Serializable completion record persisted on disk (contains no API keys or secrets).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheEntry {
    pub version: u32,
    pub created_at_secs: u64,
    pub provider: String,
    pub model: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
}

/// Summary statistics for `mercury cache stats`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CacheStats {
    pub path: String,
    pub exists: bool,
    pub enabled: bool,
    pub ttl_secs: u64,
    pub entries: usize,
    pub valid_entries: usize,
    pub expired_entries: usize,
    pub invalid_entries: usize,
    pub bytes: u64,
}

/// Result of `mercury cache clear`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ClearReport {
    pub path: String,
    pub cleared: bool,
    pub removed_entries: usize,
    pub freed_bytes: u64,
}

/// Result of `mercury cache prune`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PruneReport {
    pub path: String,
    pub pruned: bool,
    pub removed_entries: usize,
    pub removed_expired: usize,
    pub removed_invalid: usize,
    pub kept_entries: usize,
    pub freed_bytes: u64,
}

/// Content-addressed disk cache for chat completions.
#[derive(Debug, Clone)]
pub struct ResponseCache {
    dir: PathBuf,
    ttl_secs: u64,
    dir_ready: Arc<OnceCell<()>>,
}

impl ResponseCache {
    pub fn new(dir: PathBuf, ttl_secs: u64) -> Self {
        Self {
            dir,
            ttl_secs,
            dir_ready: Arc::new(OnceCell::new()),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn ttl_secs(&self) -> u64 {
        self.ttl_secs
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    /// Compute the deterministic SHA-256 hex cache key for a request.
    pub fn key_for(
        &self,
        provider_name: &str,
        provider: &Provider,
        messages: &[Message],
        opts: &ChatOptions,
        profile: Option<&str>,
        client_extra: &Map<String, Value>,
    ) -> String {
        compute_cache_key(
            provider_name,
            provider,
            messages,
            opts,
            profile,
            client_extra,
        )
    }

    /// Compute the deterministic SHA-256 hex cache key using a pre-resolved
    /// API key snapshot instead of querying the environment or key store.
    #[allow(clippy::too_many_arguments)]
    pub fn key_for_with_api_key(
        &self,
        provider_name: &str,
        provider: &Provider,
        api_key: Option<&str>,
        messages: &[Message],
        opts: &ChatOptions,
        profile: Option<&str>,
        client_extra: &Map<String, Value>,
    ) -> String {
        compute_cache_key_with_api_key(
            provider_name,
            provider,
            api_key,
            messages,
            opts,
            profile,
            client_extra,
        )
    }

    /// Look up a cached completion. Returns `None` on miss, expiration,
    /// corruption, or any I/O error (lazily removing expired or invalid files).
    pub async fn get(&self, key: &str) -> Option<CacheEntry> {
        let path = self.entry_path(key);
        let raw = match tokio::fs::read_to_string(&path).await {
            Ok(s) => s,
            Err(_) => return None,
        };
        let entry: CacheEntry = match serde_json::from_str(&raw) {
            Ok(e) => e,
            Err(_) => {
                let _ = tokio::fs::remove_file(&path).await;
                return None;
            }
        };
        if !is_entry_usable(&entry) || is_expired(entry.created_at_secs, self.ttl_secs, now_secs())
        {
            let _ = tokio::fs::remove_file(&path).await;
            return None;
        }
        Some(entry)
    }

    /// Persist a successful, non-empty, non-truncated completion atomically with
    /// `0o700` directory permissions and `0o600` file permissions on Unix.
    pub async fn put(&self, key: &str, completion: &Completion) -> Result<()> {
        if completion.text.is_empty() || completion.truncated() {
            return Ok(());
        }
        self.dir_ready
            .get_or_try_init(|| ensure_private_dir_async(&self.dir))
            .await?;
        let entry = CacheEntry {
            version: CACHE_VERSION,
            created_at_secs: now_secs(),
            provider: completion.provider.clone(),
            model: completion.model.clone(),
            text: completion.text.clone(),
            finish_reason: completion.finish_reason.clone(),
            prompt_tokens: completion.usage.prompt_tokens,
            completion_tokens: completion.usage.completion_tokens,
        };
        let mut rendered = serde_json::to_string(&entry)?;
        rendered.push('\n');
        let path = self.entry_path(key);
        match ops::write_atomic_private_in_existing_dir(&path, &rendered).await {
            Ok(()) => Ok(()),
            Err(err) if is_not_found_error(&err) => {
                ensure_private_dir_async(&self.dir).await?;
                ops::write_atomic_private_in_existing_dir(&path, &rendered).await
            }
            Err(err) => Err(err),
        }
    }

    /// Inspect cache directory contents and return entry counts and disk usage.
    pub fn stats(&self, enabled: bool) -> Result<CacheStats> {
        let exists = self.dir.is_dir();
        let mut entries = 0usize;
        let mut valid_entries = 0usize;
        let mut expired_entries = 0usize;
        let mut invalid_entries = 0usize;
        let mut bytes = 0u64;

        if exists {
            let now = now_secs();
            let rd = std::fs::read_dir(&self.dir)
                .with_context(|| format!("reading cache directory {}", self.dir.display()))?;
            for item in rd {
                let Ok(dir_entry) = item else {
                    continue;
                };
                let path = dir_entry.path();
                if !is_cache_json_file(&path) {
                    continue;
                }
                let Ok(meta) = dir_entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                entries += 1;
                bytes = bytes.saturating_add(meta.len());
                match std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|raw| serde_json::from_str::<CacheEntry>(&raw).ok())
                {
                    Some(entry) if is_entry_usable(&entry) => {
                        if is_expired(entry.created_at_secs, self.ttl_secs, now) {
                            expired_entries += 1;
                        } else {
                            valid_entries += 1;
                        }
                    }
                    _ => invalid_entries += 1,
                }
            }
        }

        Ok(CacheStats {
            path: self.dir.display().to_string(),
            exists,
            enabled,
            ttl_secs: self.ttl_secs,
            entries,
            valid_entries,
            expired_entries,
            invalid_entries,
            bytes,
        })
    }

    /// Remove all cached `.json` response files from the cache directory.
    pub fn clear(&self) -> Result<ClearReport> {
        let mut removed_entries = 0usize;
        let mut freed_bytes = 0u64;

        if self.dir.is_dir() {
            let rd = std::fs::read_dir(&self.dir)
                .with_context(|| format!("reading cache directory {}", self.dir.display()))?;
            for item in rd {
                let dir_entry = item
                    .with_context(|| format!("iterating cache directory {}", self.dir.display()))?;
                let path = dir_entry.path();
                if !is_cache_json_file(&path) {
                    continue;
                }
                let Ok(meta) = dir_entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                std::fs::remove_file(&path)
                    .with_context(|| format!("removing cache file {}", path.display()))?;
                removed_entries += 1;
                freed_bytes = freed_bytes.saturating_add(meta.len());
            }
        }

        Ok(ClearReport {
            path: self.dir.display().to_string(),
            cleared: removed_entries > 0,
            removed_entries,
            freed_bytes,
        })
    }

    /// Remove only expired and invalid `.json` response files from the cache directory,
    /// leaving all valid cached completions intact.
    pub fn prune(&self) -> Result<PruneReport> {
        let mut removed_expired = 0usize;
        let mut removed_invalid = 0usize;
        let mut kept_entries = 0usize;
        let mut freed_bytes = 0u64;

        if self.dir.is_dir() {
            let now = now_secs();
            let rd = std::fs::read_dir(&self.dir)
                .with_context(|| format!("reading cache directory {}", self.dir.display()))?;
            for item in rd {
                let dir_entry = item
                    .with_context(|| format!("iterating cache directory {}", self.dir.display()))?;
                let path = dir_entry.path();
                if !is_cache_json_file(&path) {
                    continue;
                }
                let Ok(meta) = dir_entry.metadata() else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let status = match std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|raw| serde_json::from_str::<CacheEntry>(&raw).ok())
                {
                    Some(entry) if is_entry_usable(&entry) => {
                        if is_expired(entry.created_at_secs, self.ttl_secs, now) {
                            PruneDisposition::Expired
                        } else {
                            PruneDisposition::Valid
                        }
                    }
                    _ => PruneDisposition::Invalid,
                };
                match status {
                    PruneDisposition::Valid => {
                        kept_entries += 1;
                    }
                    PruneDisposition::Expired => {
                        std::fs::remove_file(&path)
                            .with_context(|| format!("removing cache file {}", path.display()))?;
                        removed_expired += 1;
                        freed_bytes = freed_bytes.saturating_add(meta.len());
                    }
                    PruneDisposition::Invalid => {
                        std::fs::remove_file(&path)
                            .with_context(|| format!("removing cache file {}", path.display()))?;
                        removed_invalid += 1;
                        freed_bytes = freed_bytes.saturating_add(meta.len());
                    }
                }
            }
        }

        let removed_entries = removed_expired + removed_invalid;
        Ok(PruneReport {
            path: self.dir.display().to_string(),
            pruned: removed_entries > 0,
            removed_entries,
            removed_expired,
            removed_invalid,
            kept_entries,
            freed_bytes,
        })
    }
}

enum PruneDisposition {
    Valid,
    Expired,
    Invalid,
}

/// Format a byte count for human-readable output using binary units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// Compute the canonical SHA-256 hex digest for a chat request.
///
/// Includes cache format version, provider name, redacted `base_url`, resolved
/// `model`, `messages`, `temperature`, `max_tokens`, `stop`, `response_format`,
/// normalized custom `headers` (excluding `provider.effective_auth_header()`),
/// and merged `profile` + `extra` fields. Excludes API keys, `stream`,
/// `stream_options`, and `usage`.
pub fn compute_cache_key(
    provider_name: &str,
    provider: &Provider,
    messages: &[Message],
    opts: &ChatOptions,
    profile: Option<&str>,
    client_extra: &Map<String, Value>,
) -> String {
    let api_key = provider.api_key();
    compute_cache_key_with_api_key(
        provider_name,
        provider,
        api_key.as_deref(),
        messages,
        opts,
        profile,
        client_extra,
    )
}

/// Compute the canonical SHA-256 hex digest for a chat request using a
/// caller-supplied API key snapshot to redact secrets from `base_url`.
#[allow(clippy::too_many_arguments)]
pub fn compute_cache_key_with_api_key(
    provider_name: &str,
    provider: &Provider,
    api_key: Option<&str>,
    messages: &[Message],
    opts: &ChatOptions,
    profile: Option<&str>,
    client_extra: &Map<String, Value>,
) -> String {
    let mut secrets = Vec::new();
    if let Some(key) = api_key {
        secrets.push(key.to_string());
    }
    secrets.extend(provider.header_secret_values());
    let base_url = redact_secrets(
        crate::config::redact_url(provider.base_url.trim_end_matches('/')),
        &secrets,
    );

    let auth_header = provider.effective_auth_header();
    let mut custom_headers = BTreeMap::<String, String>::new();
    for (k, v) in &provider.headers {
        if k.eq_ignore_ascii_case(auth_header) {
            continue;
        }
        // Header names and non-secret values shape the key; secret values are
        // redacted so rotating a gateway token keeps the same cache entries.
        custom_headers.insert(k.to_ascii_lowercase(), redact_secrets(v.clone(), &secrets));
    }

    let mut merged_extra = BTreeMap::<String, Value>::new();
    for (k, v) in &provider.extra {
        merged_extra.insert(k.clone(), serde_json::to_value(v).unwrap_or(Value::Null));
    }
    if let Some(fields) = profile.and_then(|p| provider.profiles.get(p)) {
        for (k, v) in fields {
            merged_extra.insert(k.clone(), serde_json::to_value(v).unwrap_or(Value::Null));
        }
    }
    for (k, v) in client_extra {
        merged_extra.insert(k.clone(), v.clone());
    }
    for (k, v) in &opts.extra {
        merged_extra.insert(k.clone(), v.clone());
    }
    merged_extra.remove("stream");
    merged_extra.remove("stream_options");
    merged_extra.remove("usage");

    let temperature = opts.temperature.map(|t| if t == 0.0 { 0.0 } else { t });

    let payload = json!({
        "version": CACHE_VERSION,
        "provider": provider_name,
        "base_url": base_url,
        "model": provider.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": opts.max_tokens,
        "stop": opts.stop,
        "response_format": opts.response_format,
        "headers": custom_headers,
        "extra": merged_extra,
    });
    let canonical = canonical_json(&payload);
    sha256_hex(canonical.as_bytes())
}

fn is_cache_json_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("json")
}

fn is_entry_usable(entry: &CacheEntry) -> bool {
    entry.version == CACHE_VERSION
        && !entry.text.is_empty()
        && entry.finish_reason.as_deref() != Some("length")
}

fn is_expired(created_at_secs: u64, ttl_secs: u64, now: u64) -> bool {
    ttl_secs > 0 && now.saturating_sub(created_at_secs) >= ttl_secs
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn is_not_found_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
    })
}

async fn ensure_private_dir_async(dir: &Path) -> Result<()> {
    let mut builder = tokio::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    builder.mode(0o700);
    builder
        .create(dir)
        .await
        .with_context(|| format!("creating cache directory {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tokio::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .await
            .with_context(|| format!("setting 0700 permissions on {}", dir.display()))?;
    }
    Ok(())
}

/// Serialize a JSON value with recursively sorted object keys for deterministic hashing.
fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical_json(value, &mut out);
    out
}

fn write_canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            out.push('{');
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(a, _)| *a);
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).expect("string key"));
                out.push(':');
                write_canonical_json(v, out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        _ => {
            out.push_str(&serde_json::to_string(value).expect("primitive JSON value"));
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 returning a lowercase 64-character hex digest.
pub fn sha256_hex(input: &[u8]) -> String {
    let digest = sha256(input);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 digest.
pub fn sha256(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut chunks = input.chunks_exact(64);
    for block in &mut chunks {
        compress(&mut state, block, &K);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_tail = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail - 8..total_tail].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut state, &tail[..64], &K);
    if total_tail == 128 {
        compress(&mut state, &tail[64..128], &K);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn compress(state: &mut [u32; 8], block: &[u8], k: &[u32; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Usage;
    use crate::test_support::stub_provider;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn cache_key_excludes_stream_usage_and_secrets_and_includes_request_fields() {
        let mut p1 = stub_provider("https://user:secret@example.com/v1/");
        p1.model = "llada-2".into();
        let mut p2 = stub_provider("https://other:pw@example.com/v1");
        p2.model = "llada-2".into();

        let msgs = [Message::user("hello")];
        let mut opts1 = ChatOptions {
            temperature: Some(0.2),
            max_tokens: Some(128),
            stop: vec!["END".into()],
            response_format: Some(json!({"type": "json_object"})),
            extra: Map::new(),
        };
        opts1.extra.insert("stream".into(), json!(true));
        opts1
            .extra
            .insert("stream_options".into(), json!({"include_usage": true}));
        opts1.extra.insert("usage".into(), json!({"include": true}));

        let opts2 = ChatOptions {
            temperature: Some(0.2),
            max_tokens: Some(128),
            stop: vec!["END".into()],
            response_format: Some(json!({"type": "json_object"})),
            extra: Map::new(),
        };

        let k1 = compute_cache_key("stub", &p1, &msgs, &opts1, None, &Map::new());
        let k2 = compute_cache_key("stub", &p2, &msgs, &opts2, None, &Map::new());
        assert_eq!(
            k1, k2,
            "redacted base_url, stream, stream_options, and usage must not alter cache key"
        );

        let mut opts3 = opts2.clone();
        opts3.temperature = Some(0.7);
        let k3 = compute_cache_key("stub", &p1, &msgs, &opts3, None, &Map::new());
        assert_ne!(k1, k3, "temperature change must alter cache key");

        let mut extra = Map::new();
        extra.insert("steps".into(), json!(32));
        let k4 = compute_cache_key("stub", &p1, &msgs, &opts2, None, &extra);
        assert_ne!(k1, k4, "extra field must alter cache key");
    }

    #[test]
    fn cache_key_redacts_custom_header_secrets_in_base_url() {
        let mut p1 =
            stub_provider("https://gateway.example.com/tok-gw-alpha-1111/tok-bearer-alpha-2222/v1");
        p1.model = "llada-2".into();
        p1.headers
            .insert("X-Gateway-Token".into(), "tok-gw-alpha-1111".into());
        p1.headers.insert(
            "X-Proxy-Authorization".into(),
            "Bearer tok-bearer-alpha-2222".into(),
        );

        let mut p2 =
            stub_provider("https://gateway.example.com/tok-gw-beta-3333/tok-bearer-beta-4444/v1");
        p2.model = "llada-2".into();
        p2.headers
            .insert("X-Gateway-Token".into(), "tok-gw-beta-3333".into());
        p2.headers.insert(
            "X-Proxy-Authorization".into(),
            "Bearer tok-bearer-beta-4444".into(),
        );

        let msgs = [Message::user("hello")];
        let opts = ChatOptions::default();
        let k1 = compute_cache_key("stub", &p1, &msgs, &opts, None, &Map::new());
        let k2 = compute_cache_key("stub", &p2, &msgs, &opts, None, &Map::new());
        assert_eq!(
            k1, k2,
            "custom header secrets embedded in base_url must normalize identically"
        );
    }

    #[tokio::test]
    async fn cache_put_get_ttl_corruption_and_permissions() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("responses");
        let cache = ResponseCache::new(dir.clone(), 60);

        let completion = Completion {
            text: "cached answer".into(),
            finish_reason: Some("stop".into()),
            provider: "stub".into(),
            model: "m1".into(),
            diffusion: false,
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                cached_tokens: None,
                cost_usd: Some(0.01),
            },
            latency_ms: 42,
            fell_back_from: vec![],
            cached: false,
        };

        let key = sha256_hex(b"test-key");
        cache.put(&key, &completion).await.unwrap();

        let hit = cache.get(&key).await.expect("expected cache hit");
        assert_eq!(hit.text, "cached answer");
        assert_eq!(hit.model, "m1");
        assert_eq!(hit.prompt_tokens, 10);
        assert_eq!(hit.completion_tokens, 5);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "expected 0700 cache dir");
            let file_mode = std::fs::metadata(dir.join(format!("{key}.json")))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600, "expected 0600 cache file");
        }

        // Empty and truncated completions must not be stored.
        let mut empty = completion.clone();
        empty.text.clear();
        let empty_key = sha256_hex(b"empty-key");
        cache.put(&empty_key, &empty).await.unwrap();
        assert!(cache.get(&empty_key).await.is_none());

        let mut trunc = completion.clone();
        trunc.finish_reason = Some("length".into());
        let trunc_key = sha256_hex(b"trunc-key");
        cache.put(&trunc_key, &trunc).await.unwrap();
        assert!(cache.get(&trunc_key).await.is_none());

        // Corrupted JSON file is treated as miss and lazily removed.
        let bad_key = sha256_hex(b"bad-key");
        let bad_path = dir.join(format!("{bad_key}.json"));
        std::fs::write(&bad_path, "{not valid json").unwrap();
        assert!(cache.get(&bad_key).await.is_none());
        assert!(!bad_path.exists(), "corrupted file should be removed");

        // Expired entry is treated as miss and lazily removed.
        let expired_key = sha256_hex(b"expired-key");
        let expired_path = dir.join(format!("{expired_key}.json"));
        let expired_entry = CacheEntry {
            version: CACHE_VERSION,
            created_at_secs: 1,
            provider: "stub".into(),
            model: "m1".into(),
            text: "old".into(),
            finish_reason: Some("stop".into()),
            prompt_tokens: 1,
            completion_tokens: 1,
        };
        std::fs::write(
            &expired_path,
            serde_json::to_string(&expired_entry).unwrap(),
        )
        .unwrap();
        assert!(cache.get(&expired_key).await.is_none());
        assert!(!expired_path.exists(), "expired file should be removed");

        // ttl_secs = 0 disables expiration.
        let immortal = ResponseCache::new(dir.clone(), 0);
        std::fs::write(
            &expired_path,
            serde_json::to_string(&expired_entry).unwrap(),
        )
        .unwrap();
        assert!(immortal.get(&expired_key).await.is_some());

        // Stats and clear.
        let stats = cache.stats(true).unwrap();
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.valid_entries, 1);
        assert_eq!(stats.expired_entries, 1);

        let cleared = cache.clear().unwrap();
        assert!(cleared.cleared);
        assert_eq!(cleared.removed_entries, 2);
        assert_eq!(cache.stats(true).unwrap().entries, 0);
    }

    #[test]
    fn cache_key_includes_normalized_custom_headers_and_excludes_auth_header() {
        let msgs = [Message::user("hello")];
        let opts = ChatOptions::default();

        let mut p1 = stub_provider("https://example.com/v1");
        p1.headers.insert("X-Tenant-Id".into(), "tenant-a".into());
        p1.headers.insert("X-Route".into(), "us-east".into());

        // Different header-name casing must normalize to the same key.
        let mut p1_case = stub_provider("https://example.com/v1");
        p1_case
            .headers
            .insert("x-tenant-id".into(), "tenant-a".into());
        p1_case.headers.insert("x-route".into(), "us-east".into());

        // Changing a custom header value must change the key.
        let mut p2 = stub_provider("https://example.com/v1");
        p2.headers.insert("X-Tenant-Id".into(), "tenant-b".into());
        p2.headers.insert("X-Route".into(), "us-east".into());

        // Adding the provider's effective auth header must be ignored.
        let mut p1_with_auth = p1.clone();
        p1_with_auth
            .headers
            .insert("authorization".into(), "Bearer secret-token".into());

        let k1 = compute_cache_key("stub", &p1, &msgs, &opts, None, &Map::new());
        let k1_case = compute_cache_key("stub", &p1_case, &msgs, &opts, None, &Map::new());
        let k2 = compute_cache_key("stub", &p2, &msgs, &opts, None, &Map::new());
        let k1_with_auth =
            compute_cache_key("stub", &p1_with_auth, &msgs, &opts, None, &Map::new());

        assert_eq!(k1, k1_case, "header-name casing must normalize");
        assert_ne!(k1, k2, "changing custom header value must alter cache key");
        assert_eq!(
            k1, k1_with_auth,
            "effective_auth_header must be excluded from cache key"
        );

        // Custom auth_header is also excluded case-insensitively.
        let mut custom_auth = p1.clone();
        custom_auth.auth_header = Some("X-Api-Key".into());
        let k_custom_base =
            compute_cache_key("stub", &custom_auth, &msgs, &opts, None, &Map::new());
        custom_auth
            .headers
            .insert("x-api-key".into(), "top-secret".into());
        let k_custom_with_key =
            compute_cache_key("stub", &custom_auth, &msgs, &opts, None, &Map::new());
        assert_eq!(
            k_custom_base, k_custom_with_key,
            "custom effective_auth_header must be excluded from cache key"
        );
    }

    #[test]
    fn compute_cache_key_with_api_key_matches_default_and_redacts_embedded_secret() {
        let mut p1 = stub_provider("https://example.com/v1/sk-secret-alpha/");
        p1.model = "llada-2".into();
        let mut p2 = stub_provider("https://example.com/v1/sk-secret-beta");
        p2.model = "llada-2".into();
        let mut p_plain = stub_provider("https://example.com/v1");
        p_plain.model = "llada-2".into();

        let msgs = [Message::user("hello")];
        let opts = ChatOptions::default();

        // Explicit None matches default compute_cache_key when provider has no api_key_env.
        let default_plain = compute_cache_key("stub", &p_plain, &msgs, &opts, None, &Map::new());
        let explicit_plain =
            compute_cache_key_with_api_key("stub", &p_plain, None, &msgs, &opts, None, &Map::new());
        assert_eq!(default_plain, explicit_plain);

        let cache = ResponseCache::new(PathBuf::from("/tmp/unused-cache"), 60);
        assert_eq!(
            cache.key_for_with_api_key("stub", &p_plain, None, &msgs, &opts, None, &Map::new()),
            default_plain
        );

        // Passing each provider's embedded secret redacts it identically.
        let k1 = compute_cache_key_with_api_key(
            "stub",
            &p1,
            Some("sk-secret-alpha"),
            &msgs,
            &opts,
            None,
            &Map::new(),
        );
        let k2 = compute_cache_key_with_api_key(
            "stub",
            &p2,
            Some("sk-secret-beta"),
            &msgs,
            &opts,
            None,
            &Map::new(),
        );
        let unredacted =
            compute_cache_key_with_api_key("stub", &p1, None, &msgs, &opts, None, &Map::new());
        assert_eq!(
            k1, k2,
            "redacting distinct embedded secrets should yield identical cache keys"
        );
        assert_ne!(
            k1, unredacted,
            "passing the embedded secret must redact it from base_url"
        );
    }

    #[tokio::test]
    async fn cache_prune_removes_only_expired_and_invalid_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("prune-cache");
        let cache = ResponseCache::new(dir.clone(), 60);

        let completion = Completion {
            text: "valid cached answer".into(),
            finish_reason: Some("stop".into()),
            provider: "stub".into(),
            model: "m1".into(),
            diffusion: false,
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                cached_tokens: None,
                cost_usd: Some(0.01),
            },
            latency_ms: 42,
            fell_back_from: vec![],
            cached: false,
        };
        let valid_key = sha256_hex(b"valid-key");
        cache.put(&valid_key, &completion).await.unwrap();

        // Expired entry.
        let expired_path = dir.join(format!("{}.json", sha256_hex(b"expired")));
        let expired_entry = CacheEntry {
            version: CACHE_VERSION,
            created_at_secs: 1,
            provider: "stub".into(),
            model: "m1".into(),
            text: "stale".into(),
            finish_reason: Some("stop".into()),
            prompt_tokens: 1,
            completion_tokens: 1,
        };
        let expired_raw = serde_json::to_string(&expired_entry).unwrap();
        std::fs::write(&expired_path, &expired_raw).unwrap();

        // Malformed JSON entry.
        let corrupt_path = dir.join(format!("{}.json", sha256_hex(b"corrupt")));
        let corrupt_raw = "{not valid json";
        std::fs::write(&corrupt_path, corrupt_raw).unwrap();

        // Wrong-version entry (v1 -> invalid under v2).
        let old_ver_path = dir.join(format!("{}.json", sha256_hex(b"old-version")));
        let old_ver_entry = CacheEntry {
            version: 1,
            created_at_secs: now_secs(),
            provider: "stub".into(),
            model: "m1".into(),
            text: "legacy".into(),
            finish_reason: Some("stop".into()),
            prompt_tokens: 1,
            completion_tokens: 1,
        };
        let old_ver_raw = serde_json::to_string(&old_ver_entry).unwrap();
        std::fs::write(&old_ver_path, &old_ver_raw).unwrap();

        // Non-JSON file should be ignored and untouched.
        let note_path = dir.join("README.txt");
        std::fs::write(&note_path, "keep me").unwrap();

        let expected_freed =
            expired_raw.len() as u64 + corrupt_raw.len() as u64 + old_ver_raw.len() as u64;
        let report = cache.prune().unwrap();
        assert!(report.pruned);
        assert_eq!(report.removed_entries, 3);
        assert_eq!(report.removed_expired, 1);
        assert_eq!(report.removed_invalid, 2);
        assert_eq!(report.kept_entries, 1);
        assert_eq!(report.freed_bytes, expected_freed);

        assert!(!expired_path.exists());
        assert!(!corrupt_path.exists());
        assert!(!old_ver_path.exists());
        assert!(note_path.exists());
        assert!(cache.get(&valid_key).await.is_some());

        // Second prune is a no-op.
        let second = cache.prune().unwrap();
        assert!(!second.pruned);
        assert_eq!(second.removed_entries, 0);
        assert_eq!(second.kept_entries, 1);
        assert_eq!(second.freed_bytes, 0);
    }

    #[test]
    fn format_bytes_uses_human_units() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1024), "1.0 KiB");
        assert_eq!(format_bytes(1536), "1.5 KiB");
        assert_eq!(format_bytes(1024 * 1024), "1.0 MiB");
        assert_eq!(format_bytes(3 * 1024 * 1024 / 2), "1.5 MiB");
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1.0 GiB");
    }

    #[tokio::test]
    async fn cache_put_recreates_deleted_directory_with_private_permissions() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("responses");
        let cache = ResponseCache::new(dir.clone(), 60);

        let completion = Completion {
            text: "first answer".into(),
            finish_reason: Some("stop".into()),
            provider: "stub".into(),
            model: "m1".into(),
            diffusion: false,
            usage: Usage {
                prompt_tokens: 4,
                completion_tokens: 2,
                cached_tokens: None,
                cost_usd: Some(0.0),
            },
            latency_ms: 10,
            fell_back_from: vec![],
            cached: false,
        };

        let k1 = sha256_hex(b"before-delete");
        cache.put(&k1, &completion).await.unwrap();
        assert!(cache.get(&k1).await.is_some());

        // Simulate external deletion of the cache directory after OnceCell init.
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!dir.exists());

        let k2 = sha256_hex(b"after-delete");
        cache.put(&k2, &completion).await.unwrap();
        let hit = cache
            .get(&k2)
            .await
            .expect("expected cache hit after directory recreation");
        assert_eq!(hit.text, "first answer");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "recreated cache dir must be 0700");
            let file_mode = std::fs::metadata(dir.join(format!("{k2}.json")))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600, "cache file must be 0600");
        }
    }
}
