//! Transactional file-mutation subsystem with durable rollback journals.
//!
//! Before mutating target files, Mercury creates a run-scoped journal directory
//! outside tracked source trees (with restrictive `0700` permissions on Unix),
//! validates and deduplicates canonical target paths, acquires per-target locks,
//! persists original file snapshots and a manifest, and applies changes via
//! hardened atomic writes.
//!
//! If verification fails, rollback restores files from the durable on-disk
//! backups. The journal is deleted automatically only when the run succeeds or
//! every written file reverts cleanly; otherwise it is retained so the user or
//! agent can replay pending rollbacks with `mercury recover <tx-id>`.

use std::collections::{HashMap, HashSet};
use std::env;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

/// Environment variable overriding the journal root directory (useful for tests
/// or custom cache locations).
pub const JOURNAL_DIR_ENV: &str = "MERCURY_JOURNAL_DIR";

/// Abandoned journals older than this are pruned automatically.
const MAX_JOURNAL_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// Maximum number of abandoned journals kept on disk before oldest are pruned.
const MAX_RETAINED_JOURNALS: usize = 100;

/// Maximum symlink hops to follow when resolving a dangling symlink target.
const MAX_SYMLINK_HOPS: usize = 40;

static IN_PROCESS_LOCKS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();

fn in_process_locks() -> &'static Mutex<HashSet<PathBuf>> {
    IN_PROCESS_LOCKS.get_or_init(|| Mutex::new(HashSet::new()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransactionStatus {
    Prepared,
    Applying,
    Committed,
    RollingBack,
    RolledBack,
    RollbackIncomplete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryState {
    BackedUp,
    Written,
    WriteFailed,
    Reverted,
    RevertFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalEntry {
    pub original_path: PathBuf,
    pub canonical_path: PathBuf,
    pub backup_file: String,
    pub state: EntryState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unix_mode: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub tx_id: String,
    pub created_at_unix_ms: u64,
    pub pid: u32,
    pub status: TransactionStatus,
    pub entries: Vec<JournalEntry>,
}

/// Summary of a transaction attached to CLI/MCP reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransactionReport {
    pub id: String,
    pub status: TransactionStatus,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rollback_incomplete: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreverted_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_command: Option<String>,
}

/// Result of replaying pending rollbacks for one entry during `recover`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryFileResult {
    pub path: String,
    pub canonical_path: String,
    pub reverted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of `recover_transaction`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub ok: bool,
    pub tx_id: String,
    pub status: TransactionStatus,
    pub journal_cleaned: bool,
    pub files: Vec<RecoveryFileResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unreverted_files: Vec<String>,
}

/// Summary of a retained journal returned by `list_transactions`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransactionSummary {
    pub tx_id: String,
    pub created_at_unix_ms: u64,
    pub pid: u32,
    pub status: TransactionStatus,
    pub total_files: usize,
    pub unreverted_files: Vec<String>,
}

/// Resolve the root directory where transaction journals are stored (always
/// outside tracked project working trees).
pub fn journal_root() -> PathBuf {
    if let Ok(dir) = env::var(JOURNAL_DIR_ENV) {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    #[cfg(windows)]
    {
        if let Ok(local) = env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("mercury").join("transactions");
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("mercury").join("transactions");
            }
        }
        if let Ok(home) = env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".cache")
                    .join("mercury")
                    .join("transactions");
            }
        }
    }
    env::temp_dir().join("mercury-transactions")
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn generate_tx_id() -> String {
    let ts = now_unix_ms();
    let pid = std::process::id();
    let rand_bits: u64 = rand::random();
    format!("tx-{ts}-{pid}-{rand_bits:016x}")
}

/// Validate a transaction ID to prevent path traversal.
pub fn validate_tx_id(tx_id: &str) -> Result<()> {
    if tx_id.is_empty()
        || tx_id.contains('/')
        || tx_id.contains('\\')
        || tx_id.contains("..")
        || !tx_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        bail!("invalid transaction id `{tx_id}`");
    }
    Ok(())
}

/// Set restrictive directory permissions (`0700` on Unix).
fn set_dir_private(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("setting 0700 permissions on {}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Set restrictive file permissions (`0600` on Unix).
fn set_file_private(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting 0600 permissions on {}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Create a directory (and parents if needed) and enforce `0700` permissions on
/// the created directory.
fn create_private_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path)
        .with_context(|| format!("creating directory {}", path.display()))?;
    set_dir_private(path)?;
    Ok(())
}

/// Guard that removes a temporary file on drop unless disarmed after rename.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Resolve `path` by following symlinks so atomic writes update the symlink
/// target in-place rather than replacing the symlink itself.
pub async fn resolve_target_path(path: &Path) -> Result<PathBuf> {
    if let Ok(canon) = tokio::fs::canonicalize(path).await {
        return Ok(canon);
    }

    // Handle dangling symlinks by following the link chain.
    let mut current = path.to_path_buf();
    for _ in 0..MAX_SYMLINK_HOPS {
        match tokio::fs::symlink_metadata(&current).await {
            Ok(meta) if meta.file_type().is_symlink() => {
                let link_target = tokio::fs::read_link(&current)
                    .await
                    .with_context(|| format!("reading symlink {}", current.display()))?;
                current = if link_target.is_absolute() {
                    link_target
                } else {
                    current
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(|p| p.join(&link_target))
                        .unwrap_or(link_target)
                };
                if let Ok(canon) = tokio::fs::canonicalize(&current).await {
                    return Ok(canon);
                }
            }
            _ => break,
        }
    }

    // Target does not exist yet: canonicalize the parent directory if possible.
    let file_name = current
        .file_name()
        .with_context(|| format!("path has no file name: {}", current.display()))?;
    let parent = current
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let resolved_parent = tokio::fs::canonicalize(parent)
        .await
        .unwrap_or_else(|_| parent.to_path_buf());
    Ok(resolved_parent.join(file_name))
}

/// Write raw bytes atomically:
/// - Resolves symlinks so symlink targets are updated in-place.
/// - Creates a unique temp file (`O_EXCL`) in the resolved target's parent dir.
/// - Copies existing target permissions (or applies `fallback_unix_mode`).
/// - Flushes/syncs data before renaming.
/// - Always removes the temp file on any error.
pub async fn write_atomic_bytes(
    path: &Path,
    bytes: &[u8],
    fallback_unix_mode: Option<u32>,
) -> Result<()> {
    let target = resolve_target_path(path).await?;
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = target
        .file_name()
        .with_context(|| format!("path has no file name: {}", target.display()))?
        .to_string_lossy();

    let existing_perms = tokio::fs::metadata(&target)
        .await
        .ok()
        .map(|m| m.permissions());

    let pid = std::process::id();
    let (mut file, tmp_path) = {
        let mut attempts = 0usize;
        loop {
            attempts += 1;
            let rand_bits: u64 = rand::random();
            let candidate = parent.join(format!(".{name}.mercury-tmp-{pid}-{rand_bits:016x}"));
            match tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
                .await
            {
                Ok(f) => break (f, candidate),
                Err(e) if e.kind() == ErrorKind::AlreadyExists && attempts < 32 => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "creating temporary file in {} for {}",
                            parent.display(),
                            target.display()
                        )
                    });
                }
            }
        }
    };

    let mut guard = TempFileGuard::new(tmp_path.clone());

    file.write_all(bytes)
        .await
        .with_context(|| format!("writing temporary file for {}", target.display()))?;
    file.flush()
        .await
        .with_context(|| format!("flushing temporary file for {}", target.display()))?;
    let _ = file.sync_data().await;
    drop(file);

    if let Some(perms) = existing_perms {
        tokio::fs::set_permissions(&tmp_path, perms)
            .await
            .with_context(|| format!("preserving permissions for {}", target.display()))?;
    } else if let Some(mode) = fallback_unix_mode {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                tokio::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(mode)).await;
        }
        #[cfg(not(unix))]
        {
            let _ = mode;
        }
    }

    tokio::fs::rename(&tmp_path, &target)
        .await
        .with_context(|| format!("renaming temporary file into {}", target.display()))?;

    guard.disarm();
    Ok(())
}

/// Write UTF-8 text atomically.
pub async fn write_atomic(path: &Path, content: &str) -> Result<()> {
    write_atomic_bytes(path, content.as_bytes(), None).await
}

/// Validate that no two existing paths resolve to the same canonical target.
/// Paths that do not exist yet are skipped here so per-file missing-file errors
/// can still be reported individually.
pub async fn check_duplicate_targets(paths: &[PathBuf]) -> Result<Vec<Option<PathBuf>>> {
    let mut seen: HashMap<PathBuf, PathBuf> = HashMap::new();
    let mut resolved = Vec::with_capacity(paths.len());

    for path in paths {
        match tokio::fs::canonicalize(path).await {
            Ok(canon) => {
                if let Some(first) = seen.get(&canon) {
                    bail!(
                        "duplicate target path: `{}` and `{}` both resolve to `{}`",
                        first.display(),
                        path.display(),
                        canon.display()
                    );
                }
                seen.insert(canon.clone(), path.clone());
                resolved.push(Some(canon));
            }
            Err(_) => {
                resolved.push(None);
            }
        }
    }

    Ok(resolved)
}

/// Deterministic 128-bit FNV-1a hex hash of a canonical path for lock filenames.
fn path_lock_key(path: &Path) -> String {
    let bytes = path.as_os_str().as_encoded_bytes();
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0xaf63dc4c8601ec8c;
    for &b in bytes {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0x100000001b3);
        h2 ^= u64::from(b);
    }
    format!("{h1:016x}{h2:016x}")
}

#[derive(Debug, Serialize, Deserialize)]
struct LockInfo {
    tx_id: String,
    pid: u32,
    canonical_path: PathBuf,
}

fn is_pid_stale(pid: u32) -> bool {
    if pid == std::process::id() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        !Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        false
    }
}

/// RAII lock guard for a set of canonical target paths (in-process + lockfiles).
struct TargetLocks {
    canonical_paths: Vec<PathBuf>,
    lock_files: Vec<PathBuf>,
}

impl TargetLocks {
    fn acquire(root: &Path, tx_id: &str, canonical_paths: &[PathBuf]) -> Result<Self> {
        let mut sorted: Vec<PathBuf> = canonical_paths.to_vec();
        sorted.sort();
        sorted.dedup();

        let locks_dir = root.join("locks");
        create_private_dir(&locks_dir)?;

        let mut acquired_mem = Vec::new();
        let mut acquired_files = Vec::new();

        // Acquire in-process locks first.
        {
            let mut set = in_process_locks().lock().unwrap_or_else(|e| e.into_inner());
            for p in &sorted {
                if set.contains(p) {
                    for prev in &acquired_mem {
                        set.remove(prev);
                    }
                    bail!(
                        "target `{}` is already locked by an active transaction",
                        p.display()
                    );
                }
                set.insert(p.clone());
                acquired_mem.push(p.clone());
            }
        }

        let guard = Self {
            canonical_paths: acquired_mem,
            lock_files: Vec::new(),
        };

        // Acquire cross-process lockfiles.
        let mut guard = guard;
        let pid = std::process::id();
        for p in &sorted {
            let lock_path = locks_dir.join(format!("{}.lock", path_lock_key(p)));
            let info = LockInfo {
                tx_id: tx_id.to_string(),
                pid,
                canonical_path: p.clone(),
            };
            let payload = serde_json::to_vec(&info)?;

            let mut locked = false;
            for attempt in 0..2 {
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&lock_path)
                {
                    Ok(mut f) => {
                        use std::io::Write;
                        let _ = set_file_private(&lock_path);
                        let _ = f.write_all(&payload);
                        let _ = f.flush();
                        acquired_files.push(lock_path.clone());
                        guard.lock_files.push(lock_path.clone());
                        locked = true;
                        break;
                    }
                    Err(e) if e.kind() == ErrorKind::AlreadyExists && attempt == 0 => {
                        // Check whether the lockfile is stale (dead process or missing journal).
                        let stale = match std::fs::read(&lock_path)
                            .ok()
                            .and_then(|b| serde_json::from_slice::<LockInfo>(&b).ok())
                        {
                            Some(existing) => {
                                is_pid_stale(existing.pid) || !root.join(&existing.tx_id).exists()
                            }
                            None => true,
                        };
                        if stale {
                            let _ = std::fs::remove_file(&lock_path);
                            continue;
                        }
                        if let Some(existing) = std::fs::read(&lock_path)
                            .ok()
                            .and_then(|b| serde_json::from_slice::<LockInfo>(&b).ok())
                        {
                            bail!(
                                "target `{}` is locked by active transaction `{}` (pid {})",
                                p.display(),
                                existing.tx_id,
                                existing.pid
                            );
                        }
                        bail!("target `{}` is locked by another transaction", p.display());
                    }
                    Err(e) => {
                        return Err(e)
                            .with_context(|| format!("acquiring lock file for {}", p.display()));
                    }
                }
            }
            if !locked {
                bail!("target `{}` is locked by another transaction", p.display());
            }
        }

        let _ = acquired_files;
        Ok(guard)
    }
}

impl Drop for TargetLocks {
    fn drop(&mut self) {
        for f in &self.lock_files {
            let _ = std::fs::remove_file(f);
        }
        let mut set = in_process_locks().lock().unwrap_or_else(|e| e.into_inner());
        for p in &self.canonical_paths {
            set.remove(p);
        }
    }
}

/// Write a manifest file atomically with `0600` permissions on Unix.
async fn write_manifest(tx_dir: &Path, manifest: &Manifest) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(manifest).context("serializing transaction manifest")?;
    let path = tx_dir.join("manifest.json");
    write_atomic_bytes(&path, &bytes, Some(0o600)).await?;
    set_file_private(&path)?;
    Ok(())
}

/// Prune old abandoned journals in `root` to bound disk usage.
pub fn prune_abandoned_journals(root: &Path, exclude_tx_id: Option<&str>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let now = SystemTime::now();
    let mut retained: Vec<(SystemTime, PathBuf)> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "locks" || !name.starts_with("tx-") {
            continue;
        }
        if exclude_tx_id.is_some_and(|ex| ex == name) {
            continue;
        }

        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);

        if let Ok(age) = now.duration_since(mtime) {
            if age > MAX_JOURNAL_AGE {
                let _ = std::fs::remove_dir_all(&path);
                continue;
            }
        }
        retained.push((mtime, path));
    }

    if retained.len() > MAX_RETAINED_JOURNALS {
        retained.sort_by_key(|(mtime, _)| *mtime);
        let to_remove = retained.len() - MAX_RETAINED_JOURNALS;
        for (_, path) in retained.into_iter().take(to_remove) {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

/// An active file transaction backed by an on-disk rollback journal.
pub struct Transaction {
    tx_dir: PathBuf,
    manifest: Manifest,
    _locks: TargetLocks,
}

impl Transaction {
    /// Begin a transaction for the given `(original_path, canonical_path)` pairs:
    /// - Rejects duplicate canonical target paths.
    /// - Acquires per-target locks.
    /// - Creates a private (`0700`) journal directory outside the working tree.
    /// - Persists original file backups (`0600`) and `manifest.json` (`0600`).
    pub async fn begin(targets: &[(PathBuf, PathBuf)]) -> Result<Self> {
        let root = journal_root();
        Self::begin_in(&root, targets).await
    }

    pub(crate) async fn begin_in(root: &Path, targets: &[(PathBuf, PathBuf)]) -> Result<Self> {
        // Deduplicate check before creating anything on disk.
        let mut seen: HashMap<&Path, &Path> = HashMap::new();
        for (orig, canon) in targets {
            if let Some(prev) = seen.insert(canon.as_path(), orig.as_path()) {
                bail!(
                    "duplicate target path: `{}` and `{}` both resolve to `{}`",
                    prev.display(),
                    orig.display(),
                    canon.display()
                );
            }
        }

        create_private_dir(root)?;

        let tx_id = generate_tx_id();
        prune_abandoned_journals(root, Some(&tx_id));

        let canonical_paths: Vec<PathBuf> = targets.iter().map(|(_, c)| c.clone()).collect();
        let locks = TargetLocks::acquire(root, &tx_id, &canonical_paths)?;

        let tx_dir = root.join(&tx_id);
        let backups_dir = tx_dir.join("backups");
        create_private_dir(&tx_dir)?;
        create_private_dir(&backups_dir)?;

        let mut entries = Vec::with_capacity(targets.len());
        for (idx, (orig, canon)) in targets.iter().enumerate() {
            let backup_rel = format!("backups/{idx:04}.bak");
            let backup_path = tx_dir.join(&backup_rel);

            let bytes = match tokio::fs::read(canon).await {
                Ok(b) => b,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&tx_dir);
                    return Err(e).with_context(|| {
                        format!("reading original file {} for backup", canon.display())
                    });
                }
            };

            let unix_mode = {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    tokio::fs::metadata(canon)
                        .await
                        .ok()
                        .map(|m| m.permissions().mode())
                }
                #[cfg(not(unix))]
                {
                    None
                }
            };

            if let Err(e) = write_atomic_bytes(&backup_path, &bytes, Some(0o600)).await {
                let _ = std::fs::remove_dir_all(&tx_dir);
                return Err(e)
                    .with_context(|| format!("writing backup snapshot for {}", canon.display()));
            }
            let _ = set_file_private(&backup_path);

            entries.push(JournalEntry {
                original_path: orig.clone(),
                canonical_path: canon.clone(),
                backup_file: backup_rel,
                state: EntryState::BackedUp,
                error: None,
                unix_mode,
            });
        }

        let manifest = Manifest {
            tx_id,
            created_at_unix_ms: now_unix_ms(),
            pid: std::process::id(),
            status: TransactionStatus::Prepared,
            entries,
        };

        if let Err(e) = write_manifest(&tx_dir, &manifest).await {
            let _ = std::fs::remove_dir_all(&tx_dir);
            return Err(e);
        }

        Ok(Self {
            tx_dir,
            manifest,
            _locks: locks,
        })
    }

    pub fn id(&self) -> &str {
        &self.manifest.tx_id
    }

    pub fn journal_dir(&self) -> &Path {
        &self.tx_dir
    }

    /// Transition the transaction into `Applying` before mutating targets.
    pub async fn mark_applying(&mut self) -> Result<()> {
        self.manifest.status = TransactionStatus::Applying;
        write_manifest(&self.tx_dir, &self.manifest).await
    }

    /// Atomically write the new content for entry `idx` and record the outcome
    /// in the manifest.
    pub async fn write_entry(&mut self, idx: usize, content: &str) -> Result<()> {
        let target = self.manifest.entries[idx].canonical_path.clone();
        let mode = self.manifest.entries[idx].unix_mode;
        match write_atomic_bytes(&target, content.as_bytes(), mode).await {
            Ok(()) => {
                self.manifest.entries[idx].state = EntryState::Written;
                self.manifest.entries[idx].error = None;
                let _ = write_manifest(&self.tx_dir, &self.manifest).await;
                Ok(())
            }
            Err(e) => {
                let msg = format!("{e:#}");
                self.manifest.entries[idx].state = EntryState::WriteFailed;
                self.manifest.entries[idx].error = Some(msg);
                let _ = write_manifest(&self.tx_dir, &self.manifest).await;
                Err(e)
            }
        }
    }

    /// Roll back every written entry using its durable on-disk backup.
    /// Returns a list of `(entry_index, Result<(), String>)` for each entry
    /// that was attempted.
    pub async fn rollback(&mut self) -> Vec<(usize, std::result::Result<(), String>)> {
        self.manifest.status = TransactionStatus::RollingBack;
        let _ = write_manifest(&self.tx_dir, &self.manifest).await;

        let mut outcomes = Vec::new();
        let mut any_failed = false;

        for idx in 0..self.manifest.entries.len() {
            if !matches!(
                self.manifest.entries[idx].state,
                EntryState::Written | EntryState::RevertFailed
            ) {
                continue;
            }
            let backup_path = self.tx_dir.join(&self.manifest.entries[idx].backup_file);
            let target = self.manifest.entries[idx].canonical_path.clone();
            let mode = self.manifest.entries[idx].unix_mode;

            let res = match tokio::fs::read(&backup_path).await {
                Ok(bytes) => write_atomic_bytes(&target, &bytes, mode)
                    .await
                    .map_err(|e| format!("{e:#}")),
                Err(e) => Err(format!(
                    "reading backup snapshot {}: {e}",
                    backup_path.display()
                )),
            };

            match &res {
                Ok(()) => {
                    self.manifest.entries[idx].state = EntryState::Reverted;
                    self.manifest.entries[idx].error = None;
                }
                Err(err_msg) => {
                    any_failed = true;
                    self.manifest.entries[idx].state = EntryState::RevertFailed;
                    self.manifest.entries[idx].error = Some(err_msg.clone());
                }
            }
            outcomes.push((idx, res));
        }

        self.manifest.status = if any_failed {
            TransactionStatus::RollbackIncomplete
        } else {
            TransactionStatus::RolledBack
        };
        let _ = write_manifest(&self.tx_dir, &self.manifest).await;
        outcomes
    }

    /// Mark the transaction committed and delete the journal directory.
    pub async fn commit_and_cleanup(&mut self) {
        self.manifest.status = TransactionStatus::Committed;
        let _ = tokio::fs::remove_dir_all(&self.tx_dir).await;
    }

    /// Delete the journal directory (used after a completely clean rollback or
    /// when no files were mutated).
    pub async fn cleanup(&self) {
        let _ = tokio::fs::remove_dir_all(&self.tx_dir).await;
    }

    /// Build a `TransactionReport` reflecting the current manifest state.
    pub fn report(&self) -> TransactionReport {
        let unreverted_files: Vec<String> = self
            .manifest
            .entries
            .iter()
            .filter(|e| matches!(e.state, EntryState::Written | EntryState::RevertFailed))
            .map(|e| e.original_path.display().to_string())
            .collect();
        let rollback_incomplete = self.manifest.status == TransactionStatus::RollbackIncomplete;
        let retained = rollback_incomplete
            || (self.manifest.status == TransactionStatus::Applying
                && !unreverted_files.is_empty());
        TransactionReport {
            id: self.manifest.tx_id.clone(),
            status: self.manifest.status,
            rollback_incomplete,
            unreverted_files,
            recovery_command: retained.then(|| format!("mercury recover {}", self.manifest.tx_id)),
        }
    }
}

/// Replay pending rollbacks from a retained journal directory.
/// Restores any entries still in `Written` or `RevertFailed` (and `BackedUp` if
/// the transaction was interrupted in `Applying`/`Prepared` state).
/// Deletes the journal directory automatically once every pending file reverts
/// cleanly.
pub async fn recover_transaction(tx_id: &str) -> Result<RecoveryReport> {
    let root = journal_root();
    recover_transaction_in(&root, tx_id).await
}

pub(crate) async fn recover_transaction_in(root: &Path, tx_id: &str) -> Result<RecoveryReport> {
    validate_tx_id(tx_id)?;
    let tx_dir = root.join(tx_id);
    let manifest_path = tx_dir.join("manifest.json");
    if !manifest_path.is_file() {
        bail!("transaction `{tx_id}` not found in {}", root.display());
    }

    let raw = tokio::fs::read(&manifest_path)
        .await
        .with_context(|| format!("reading manifest {}", manifest_path.display()))?;
    let mut manifest: Manifest = serde_json::from_slice(&raw)
        .with_context(|| format!("parsing manifest {}", manifest_path.display()))?;

    let canonical_paths: Vec<PathBuf> = manifest
        .entries
        .iter()
        .map(|e| e.canonical_path.clone())
        .collect();
    let _locks = TargetLocks::acquire(root, &manifest.tx_id, &canonical_paths)?;

    let was_interrupted = matches!(
        manifest.status,
        TransactionStatus::Prepared | TransactionStatus::Applying
    );
    manifest.status = TransactionStatus::RollingBack;
    write_manifest(&tx_dir, &manifest).await?;

    let mut files = Vec::new();
    let mut any_failed = false;

    for entry in &mut manifest.entries {
        let needs_restore = match entry.state {
            EntryState::Written | EntryState::RevertFailed => true,
            EntryState::BackedUp => was_interrupted,
            EntryState::WriteFailed | EntryState::Reverted => false,
        };
        if !needs_restore {
            continue;
        }

        let backup_path = tx_dir.join(&entry.backup_file);
        let res = match tokio::fs::read(&backup_path).await {
            Ok(bytes) => write_atomic_bytes(&entry.canonical_path, &bytes, entry.unix_mode)
                .await
                .map_err(|e| format!("{e:#}")),
            Err(e) => Err(format!(
                "reading backup snapshot {}: {e}",
                backup_path.display()
            )),
        };

        match res {
            Ok(()) => {
                entry.state = EntryState::Reverted;
                entry.error = None;
                files.push(RecoveryFileResult {
                    path: entry.original_path.display().to_string(),
                    canonical_path: entry.canonical_path.display().to_string(),
                    reverted: true,
                    error: None,
                });
            }
            Err(err_msg) => {
                any_failed = true;
                entry.state = EntryState::RevertFailed;
                entry.error = Some(err_msg.clone());
                files.push(RecoveryFileResult {
                    path: entry.original_path.display().to_string(),
                    canonical_path: entry.canonical_path.display().to_string(),
                    reverted: false,
                    error: Some(err_msg),
                });
            }
        }
    }

    let unreverted_files: Vec<String> = manifest
        .entries
        .iter()
        .filter(|e| matches!(e.state, EntryState::Written | EntryState::RevertFailed))
        .map(|e| e.original_path.display().to_string())
        .collect();

    let journal_cleaned = if !any_failed && unreverted_files.is_empty() {
        manifest.status = TransactionStatus::RolledBack;
        let _ = tokio::fs::remove_dir_all(&tx_dir).await;
        true
    } else {
        manifest.status = TransactionStatus::RollbackIncomplete;
        write_manifest(&tx_dir, &manifest).await?;
        false
    };

    Ok(RecoveryReport {
        ok: !any_failed && unreverted_files.is_empty(),
        tx_id: manifest.tx_id,
        status: manifest.status,
        journal_cleaned,
        files,
        unreverted_files,
    })
}

/// List all retained transaction journals in the journal root.
pub fn list_transactions() -> Result<Vec<TransactionSummary>> {
    let root = journal_root();
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut summaries = Vec::new();
    for entry in std::fs::read_dir(&root)
        .with_context(|| format!("reading journal directory {}", root.display()))?
        .flatten()
    {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let manifest_path = path.join("manifest.json");
        if !manifest_path.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read(&manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_slice::<Manifest>(&raw) else {
            continue;
        };
        let unreverted_files = manifest
            .entries
            .iter()
            .filter(|e| {
                matches!(
                    e.state,
                    EntryState::Written | EntryState::RevertFailed | EntryState::BackedUp
                )
            })
            .map(|e| e.original_path.display().to_string())
            .collect();
        summaries.push(TransactionSummary {
            tx_id: manifest.tx_id,
            created_at_unix_ms: manifest.created_at_unix_ms,
            pid: manifest.pid,
            status: manifest.status,
            total_files: manifest.entries.len(),
            unreverted_files,
        });
    }
    summaries.sort_by_key(|s| s.created_at_unix_ms);
    Ok(summaries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn atomic_write_resolves_symlink_and_preserves_link() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.txt");
        let link = dir.path().join("link.txt");
        std::fs::write(&target, "before\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &link).unwrap();
        #[cfg(windows)]
        std::os::windows::fs::symlink_file(&target, &link).unwrap();

        write_atomic(&link, "after\n").await.unwrap();

        assert!(std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "after\n");
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "after\n");
        // No leaked temp files.
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[tokio::test]
    async fn atomic_write_concurrent_no_temp_collision() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("shared.txt");
        std::fs::write(&target, "init").unwrap();

        let mut handles = Vec::new();
        for i in 0..16 {
            let p = target.clone();
            handles.push(tokio::spawn(async move {
                write_atomic(&p, &format!("val-{i}")).await
            }));
        }
        for h in handles {
            h.await.unwrap().unwrap();
        }
        let final_content = std::fs::read_to_string(&target).unwrap();
        assert!(final_content.starts_with("val-"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_write_preserves_permissions_and_cleans_up_on_error() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("script.sh");
        std::fs::write(&target, "#!/bin/sh\necho old\n").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();

        write_atomic(&target, "#!/bin/sh\necho new\n")
            .await
            .unwrap();
        let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);

        // Now make directory read-only so write_atomic fails and verify no temp files exist.
        let ro_dir = tempfile::tempdir().unwrap();
        let ro_file = ro_dir.path().join("locked.txt");
        std::fs::write(&ro_file, "orig").unwrap();
        std::fs::set_permissions(ro_dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();

        let err = write_atomic(&ro_file, "new").await;
        assert!(err.is_err());

        std::fs::set_permissions(ro_dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(std::fs::read_to_string(&ro_file).unwrap(), "orig");
        assert_eq!(std::fs::read_dir(ro_dir.path()).unwrap().count(), 1);
    }

    #[tokio::test]
    async fn duplicate_canonical_paths_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "hello").unwrap();
        let alias = dir.path().join("./a.txt");

        let err = check_duplicate_targets(&[a.clone(), alias]).await;
        assert!(err.is_err());
        assert!(err
            .unwrap_err()
            .to_string()
            .contains("duplicate target path"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn duplicate_symlink_and_real_path_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real.txt");
        let link = dir.path().join("link.txt");
        std::fs::write(&real, "hello").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let err = check_duplicate_targets(&[real, link]).await;
        assert!(err.is_err());
    }

    #[test]
    fn validate_tx_id_rejects_traversal() {
        assert!(validate_tx_id("tx-123-456-abcdef").is_ok());
        assert!(validate_tx_id("../etc").is_err());
        assert!(validate_tx_id("a/b").is_err());
        assert!(validate_tx_id("").is_err());
    }

    #[tokio::test]
    async fn journal_persists_manifest_and_backups_with_restrictive_permissions_before_mutation() {
        let project_dir = tempfile::tempdir().unwrap();
        let journal_dir = tempfile::tempdir().unwrap();
        let file_a = project_dir.path().join("a.txt");
        let file_b = project_dir.path().join("b.txt");
        std::fs::write(&file_a, "original-a\n").unwrap();
        std::fs::write(&file_b, "original-b\n").unwrap();

        let targets = vec![
            (file_a.clone(), std::fs::canonicalize(&file_a).unwrap()),
            (file_b.clone(), std::fs::canonicalize(&file_b).unwrap()),
        ];

        let tx = Transaction::begin_in(journal_dir.path(), &targets)
            .await
            .unwrap();

        // Target files are untouched before mutation begins.
        assert_eq!(std::fs::read_to_string(&file_a).unwrap(), "original-a\n");
        assert_eq!(std::fs::read_to_string(&file_b).unwrap(), "original-b\n");
        // No journal artifacts inside the project working tree.
        assert_eq!(std::fs::read_dir(project_dir.path()).unwrap().count(), 2);

        let tx_dir = tx.journal_dir().to_path_buf();
        assert!(tx_dir.starts_with(journal_dir.path()));
        let manifest_path = tx_dir.join("manifest.json");
        let bak0 = tx_dir.join("backups/0000.bak");
        let bak1 = tx_dir.join("backups/0001.bak");
        assert!(manifest_path.is_file());
        assert_eq!(std::fs::read_to_string(&bak0).unwrap(), "original-a\n");
        assert_eq!(std::fs::read_to_string(&bak1).unwrap(), "original-b\n");

        let manifest: Manifest =
            serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
        assert_eq!(manifest.status, TransactionStatus::Prepared);
        assert_eq!(manifest.entries.len(), 2);
        assert!(manifest
            .entries
            .iter()
            .all(|e| e.state == EntryState::BackedUp));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(&tx_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            let manifest_mode = std::fs::metadata(&manifest_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(manifest_mode, 0o600);
            let bak_mode = std::fs::metadata(&bak0).unwrap().permissions().mode() & 0o777;
            assert_eq!(bak_mode, 0o600);
        }

        // Overlapping transaction on the same target is rejected while active.
        let lock_err = Transaction::begin_in(journal_dir.path(), &targets[..1]).await;
        assert!(lock_err.is_err());

        tx.cleanup().await;
        assert!(!tx_dir.exists());
    }

    #[tokio::test]
    async fn interrupted_applying_transaction_can_be_recovered() {
        let project_dir = tempfile::tempdir().unwrap();
        let journal_dir = tempfile::tempdir().unwrap();
        let file_a = project_dir.path().join("a.txt");
        let file_b = project_dir.path().join("b.txt");
        std::fs::write(&file_a, "orig-a\n").unwrap();
        std::fs::write(&file_b, "orig-b\n").unwrap();

        let targets = vec![
            (file_a.clone(), std::fs::canonicalize(&file_a).unwrap()),
            (file_b.clone(), std::fs::canonicalize(&file_b).unwrap()),
        ];

        let tx_id = {
            let mut tx = Transaction::begin_in(journal_dir.path(), &targets)
                .await
                .unwrap();
            tx.mark_applying().await.unwrap();
            tx.write_entry(0, "mutated-a\n").await.unwrap();
            // Simulate abrupt termination (SIGKILL) before writing file_b or cleaning up.
            tx.id().to_string()
        };

        assert_eq!(std::fs::read_to_string(&file_a).unwrap(), "mutated-a\n");

        let report = recover_transaction_in(journal_dir.path(), &tx_id)
            .await
            .unwrap();
        assert!(report.ok);
        assert!(report.journal_cleaned);
        assert_eq!(std::fs::read_to_string(&file_a).unwrap(), "orig-a\n");
        assert_eq!(std::fs::read_to_string(&file_b).unwrap(), "orig-b\n");
        assert!(!journal_dir.path().join(&tx_id).exists());
    }

    #[test]
    fn prune_abandoned_journals_bounds_retention() {
        let root = tempfile::tempdir().unwrap();
        for i in 0..(MAX_RETAINED_JOURNALS + 5) {
            let d = root.path().join(format!("tx-{i:06}-1-aaaa"));
            std::fs::create_dir(&d).unwrap();
        }
        prune_abandoned_journals(root.path(), None);
        let remaining = std::fs::read_dir(root.path()).unwrap().count();
        assert_eq!(remaining, MAX_RETAINED_JOURNALS);
    }
}
