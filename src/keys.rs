//! User-scoped API key store (`keys.json`) with `0o600` permissions on Unix.
//!
//! Credentials saved via `mercury keys set <NAME>` are stored in a JSON object
//! mapping environment variable names (e.g. `ZENMUX_API_KEY`) to secret strings.
//! Process environment variables always take precedence over stored keys.

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use tokio::io::{AsyncBufReadExt, AsyncReadExt};

use crate::config::Config;
use crate::ops;
use crate::UsageError;

/// Source of an active API key for a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeySource {
    Env,
    Store,
}

impl std::fmt::Display for KeySource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Env => "env",
            Self::Store => "store",
        })
    }
}

/// Normalized target for `mercury keys set` and `mercury keys remove`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedKeyName {
    /// Environment variable / store key name (e.g. `ZENMUX_API_KEY`).
    pub key: String,
    /// Matched configured provider name, if the user passed a provider name.
    pub provider: Option<String>,
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Resolve the default key store path:
/// `MERCURY_KEYS_FILE` > `$XDG_CONFIG_HOME/mercury/keys.json` > `$HOME/.config/mercury/keys.json`
/// (`%USERPROFILE%` on Windows).
pub fn default_keys_path() -> Option<PathBuf> {
    if let Some(p) = non_empty_env("MERCURY_KEYS_FILE") {
        return Some(PathBuf::from(p));
    }
    if let Some(xdg) = non_empty_env("XDG_CONFIG_HOME") {
        return Some(PathBuf::from(xdg).join("mercury").join("keys.json"));
    }
    let home = non_empty_env("HOME").or_else(|| non_empty_env("USERPROFILE"))?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("mercury")
            .join("keys.json"),
    )
}

/// Normalize a provider name (e.g. `zenmux`) or environment variable name
/// (e.g. `ZENMUX_API_KEY`) to the canonical key name stored in `keys.json`.
pub fn resolve_key_name(cfg: &Config, raw: &str) -> Result<ResolvedKeyName> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(UsageError::new("key name cannot be empty").into());
    }
    if let Some(provider) = cfg.providers.get(trimmed) {
        match provider
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(env_name) => {
                return Ok(ResolvedKeyName {
                    key: env_name.to_string(),
                    provider: Some(trimmed.to_string()),
                });
            }
            None => {
                return Err(UsageError::new(format!(
                    "provider `{trimmed}` does not use an API key (no `api_key_env` configured)"
                ))
                .into());
            }
        }
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(UsageError::new(format!(
            "invalid key name `{trimmed}`: expected a provider name or environment variable name"
        ))
        .into());
    }
    Ok(ResolvedKeyName {
        key: trimmed.to_string(),
        provider: None,
    })
}

/// Mask a secret for safe display in CLI text and `--json` output.
/// Short secrets (< 10 chars) are fully masked as `****`; longer secrets show
/// only a brief prefix and suffix (`xxx...xxxx`) without exposing the full value.
pub fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() < 10 {
        return "****".to_string();
    }
    let prefix: String = chars[..3].iter().collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}...{suffix}")
}

#[cfg(unix)]
fn is_mode_too_open(mode: u32) -> bool {
    (mode & 0o077) != 0
}

#[cfg(unix)]
fn warn_if_loose_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let mode = meta.permissions().mode() & 0o777;
    if !is_mode_too_open(mode) {
        return;
    }
    static WARNED: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let set = WARNED.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    if guard.insert(path.to_path_buf()) {
        eprintln!(
            "mercury: warning: {} has permissions {:04o}; expected 0600 (run `chmod 600 {}`)",
            path.display(),
            mode,
            path.display()
        );
    }
}

#[cfg(not(unix))]
fn warn_if_loose_permissions(_path: &Path) {}

/// Load stored keys from `path`. Returns an empty map when the file does not exist.
/// Warns on stderr on Unix if the existing file has permissions looser than `0o600`.
pub fn load_keys(path: &Path) -> Result<BTreeMap<String, String>> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    warn_if_loose_permissions(path);
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading key store {}", path.display()))?;
    if text.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    let map: BTreeMap<String, String> = serde_json::from_str(&text)
        .with_context(|| format!("parsing key store {}", path.display()))?;
    Ok(map)
}

/// Look up a single key by name from the default user key store.
/// Returns `None` when the store is missing, unreadable, or lacks a non-empty entry.
pub fn lookup_key(name: &str) -> Option<String> {
    let path = default_keys_path()?;
    match load_keys(&path) {
        Ok(map) => map
            .get(name)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty()),
        Err(err) => {
            static WARNED_ERR: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
            let set = WARNED_ERR.get_or_init(|| Mutex::new(HashSet::new()));
            let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
            if guard.insert(path) {
                eprintln!("mercury: warning: {err:#}");
            }
            None
        }
    }
}

/// Create missing parent directories with `0o700` permissions on Unix.
fn ensure_private_parent_dir(path: &Path) -> Result<()> {
    let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    if dir.exists() {
        return Ok(());
    }
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(dir)
        .with_context(|| format!("creating key store directory {}", dir.display()))?;
    Ok(())
}

/// Atomically persist `keys` to `path` with `0o700` parent directories and `0o600`
/// file permissions on Unix.
pub async fn save_keys(path: &Path, keys: &BTreeMap<String, String>) -> Result<()> {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.is_dir() {
            bail!("{}: key store path is a directory", path.display());
        }
    }
    ensure_private_parent_dir(path)?;
    let mut rendered = serde_json::to_string_pretty(keys)?;
    rendered.push('\n');
    ops::write_atomic_private(path, &rendered).await?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting 0600 permissions on {}", path.display()))?;
    }
    Ok(())
}

/// Read an API key from hidden TTY input or piped stdin, aborting promptly if
/// `shutdown` fires.
pub async fn read_secret_from_stdin(
    key_name: &str,
    shutdown: Option<ops::ShutdownRx>,
) -> Result<String> {
    let raw = if std::io::stdin().is_terminal() {
        read_secret_tty(key_name, shutdown).await?
    } else {
        let mut rx = shutdown;
        let mut buf = String::new();
        let mut stdin = tokio::io::stdin();
        tokio::select! {
            biased;
            sig = ops::wait_for_shutdown(&mut rx) => {
                bail!("interrupted by {}", ops::signal_label(sig));
            }
            res = stdin.read_to_string(&mut buf) => {
                res.context("reading API key from stdin")?;
            }
        }
        buf
    };
    validate_secret_input(&raw)
}

fn validate_secret_input(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(UsageError::new("API key cannot be empty").into());
    }
    if trimmed.contains('\n') || trimmed.contains('\r') {
        return Err(UsageError::new("API key must not contain newlines").into());
    }
    Ok(trimmed.to_string())
}

#[cfg(unix)]
static SAVED_TERMIOS: Mutex<Option<(libc::c_int, libc::termios)>> = Mutex::new(None);

/// Restore saved terminal attributes if hidden secret entry is currently active.
/// Safe to call from both `EchoGuard::drop` and pre-exit signal handlers.
#[cfg(unix)]
pub fn restore_terminal_echo() {
    if let Ok(mut guard) = SAVED_TERMIOS.lock() {
        if let Some((fd, orig)) = guard.take() {
            // SAFETY: `fd` is STDIN_FILENO and `orig` was obtained from `tcgetattr`.
            unsafe {
                libc::tcsetattr(fd, libc::TCSANOW, &orig);
            }
        }
    }
}

/// Restore saved terminal attributes (no-op on non-Unix platforms).
#[cfg(not(unix))]
pub fn restore_terminal_echo() {}

#[cfg(unix)]
struct EchoGuard;

#[cfg(unix)]
impl Drop for EchoGuard {
    fn drop(&mut self) {
        restore_terminal_echo();
    }
}

#[cfg(unix)]
async fn read_secret_tty(key_name: &str, mut shutdown: Option<ops::ShutdownRx>) -> Result<String> {
    if let Some(sig) = ops::shutdown_signal(shutdown.as_ref()) {
        bail!("interrupted by {}", ops::signal_label(sig));
    }
    eprint!("Enter API key for {key_name}: ");
    let _ = std::io::stderr().flush();

    let fd = libc::STDIN_FILENO;
    let mut orig: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: `orig` is a valid mutable pointer to `termios` and `fd` is STDIN_FILENO.
    if unsafe { libc::tcgetattr(fd, &mut orig) } != 0 {
        return Err(std::io::Error::last_os_error()).context("reading terminal attributes");
    }
    let mut no_echo = orig;
    no_echo.c_lflag &= !libc::ECHO;
    if let Ok(mut guard) = SAVED_TERMIOS.lock() {
        *guard = Some((fd, orig));
    }
    // SAFETY: `no_echo` is a modified copy of `orig` from `tcgetattr`.
    if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &no_echo) } != 0 {
        if let Ok(mut guard) = SAVED_TERMIOS.lock() {
            *guard = None;
        }
        return Err(std::io::Error::last_os_error()).context("disabling terminal echo");
    }
    let _guard = EchoGuard;

    let mut line = String::new();
    let mut reader = tokio::io::BufReader::new(tokio::io::stdin());
    let read_res = tokio::select! {
        biased;
        sig = ops::wait_for_shutdown(&mut shutdown) => {
            drop(_guard);
            eprintln!();
            bail!("interrupted by {}", ops::signal_label(sig));
        }
        res = reader.read_line(&mut line) => res,
    };
    drop(_guard);
    eprintln!();
    read_res.context("reading API key from terminal")?;
    Ok(line)
}

#[cfg(not(unix))]
async fn read_secret_tty(key_name: &str, mut shutdown: Option<ops::ShutdownRx>) -> Result<String> {
    if let Some(sig) = ops::shutdown_signal(shutdown.as_ref()) {
        bail!("interrupted by {}", ops::signal_label(sig));
    }
    eprint!("Enter API key for {key_name}: ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let mut reader = tokio::io::BufReader::new(tokio::io::stdin());
    tokio::select! {
        biased;
        sig = ops::wait_for_shutdown(&mut shutdown) => {
            eprintln!();
            bail!("interrupted by {}", ops::signal_label(sig));
        }
        res = reader.read_line(&mut line) => {
            res.context("reading API key from terminal")?;
        }
    }
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ConfigFile, ProviderOverride};

    fn test_config() -> Config {
        let mut file = ConfigFile::default();
        file.providers.insert(
            "custom".into(),
            ProviderOverride {
                base_url: Some("https://example.invalid/v1".into()),
                model: Some("m".into()),
                api_key_env: Some("CUSTOM_API_KEY".into()),
                ..ProviderOverride::default()
            },
        );
        Config::from_file(file, vec![]).unwrap()
    }

    #[test]
    fn resolve_key_name_normalizes_provider_and_accepts_env_var() {
        let cfg = test_config();
        assert_eq!(
            resolve_key_name(&cfg, "zenmux").unwrap(),
            ResolvedKeyName {
                key: "ZENMUX_API_KEY".into(),
                provider: Some("zenmux".into()),
            }
        );
        assert_eq!(
            resolve_key_name(&cfg, "custom").unwrap(),
            ResolvedKeyName {
                key: "CUSTOM_API_KEY".into(),
                provider: Some("custom".into()),
            }
        );
        assert_eq!(
            resolve_key_name(&cfg, "ZENMUX_API_KEY").unwrap(),
            ResolvedKeyName {
                key: "ZENMUX_API_KEY".into(),
                provider: None,
            }
        );
    }

    #[test]
    fn resolve_key_name_rejects_no_auth_provider_and_invalid_names() {
        let cfg = test_config();
        let err = resolve_key_name(&cfg, "local").unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));
        assert!(err.to_string().contains("does not use an API key"));

        let err = resolve_key_name(&cfg, "   ").unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));

        let err = resolve_key_name(&cfg, "BAD KEY=1").unwrap_err();
        assert!(err.chain().any(|c| c.is::<UsageError>()));
    }

    #[test]
    fn mask_secret_hides_short_and_long_values() {
        assert_eq!(mask_secret(""), "****");
        assert_eq!(mask_secret("short"), "****");
        assert_eq!(mask_secret("123456789"), "****");
        assert_eq!(mask_secret("sk-test-1234"), "sk-...1234");
        assert!(!mask_secret("sk-test-1234").contains("sk-test-1234"));
        assert_eq!(mask_secret("αβγδεζηθικλμ"), "αβγ...ικλμ");
    }

    #[test]
    fn validate_secret_input_rejects_empty_and_multiline() {
        assert_eq!(
            validate_secret_input("  sk-test-1234\n").unwrap(),
            "sk-test-1234"
        );
        assert!(validate_secret_input("   \n").is_err());
        assert!(validate_secret_input("line1\nline2").is_err());
    }

    #[tokio::test]
    async fn save_and_load_keys_atomic_with_strict_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let nested_dir = dir.path().join("mercury-keys");
        let path = nested_dir.join("keys.json");

        let mut map = BTreeMap::new();
        map.insert("ZENMUX_API_KEY".into(), "sk-test-1234".into());
        save_keys(&path, &map).await.unwrap();

        assert_eq!(load_keys(&path).unwrap(), map);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&nested_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "expected 0700 parent dir");
            let file_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600, "expected 0600 keys.json");

            // Tightens looser existing permissions on subsequent save.
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
            assert!(is_mode_too_open(0o644));
            assert!(is_mode_too_open(0o640));
            assert!(is_mode_too_open(0o604));
            assert!(!is_mode_too_open(0o600));

            map.insert("OPENROUTER_API_KEY".into(), "sk-or-9999".into());
            save_keys(&path, &map).await.unwrap();
            let tightened = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(tightened, 0o600, "save_keys must enforce 0600 on overwrite");
        }
    }
}
