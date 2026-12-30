//! Dedicated private per-conversation JSONL store for multi-turn `mercury gen`.
//!
//! Stores redacted prompt/response turns as append-only `<cid>.jsonl` files (`0o600`)
//! inside a private `0o700` directory (`$XDG_STATE_HOME/mercury/conversations/` or
//! sibling directory of `MERCURY_CONVERSATIONS_FILE`), with lazy migration from any
//! legacy monolithic `conversations.jsonl` file.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::provider::Message;
use crate::{logs, ops, UsageError};

/// Maximum number of distinct conversations retained in the conversation store.
pub const MAX_CONVERSATIONS: usize = 50;
const INDEX_FILE: &str = "index.json";
const LOCK_FILE: &str = ".lock";

/// Maximum character length of a single-line prompt preview in conversation listings.
const PREVIEW_MAX_CHARS: usize = 72;

/// Summary of one saved conversation thread, ordered by most recent activity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ConversationSummary {
    pub conversation_id: String,
    pub updated_at: String,
    pub turns: usize,
    pub provider: String,
    pub model: String,
    pub preview: String,
}

/// Result of listing saved conversations from the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationList {
    pub exists: bool,
    pub total_conversations: usize,
    pub conversations: Vec<ConversationSummary>,
}

/// One persisted turn in a `mercury gen` conversation thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub conversation_id: String,
    pub timestamp: String,
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub user: String,
    pub assistant: String,
}

/// Resolved prior conversation history for `--continue` or `--cid`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedConversation {
    pub conversation_id: String,
    pub history: Vec<Message>,
    pub last_system: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ConversationIndex {
    order: Vec<String>,
}

/// Resolve the private per-conversation store directory from a configured path.
pub fn store_dir(path: &Path) -> PathBuf {
    if path.is_dir() {
        return path.to_path_buf();
    }
    if path.extension().is_some() {
        let stem = path.with_extension("");
        if stem != path {
            return stem;
        }
    }
    let mut os = path.as_os_str().to_os_string();
    os.push(".d");
    PathBuf::from(os)
}

fn conversation_file_name(cid: &str) -> String {
    let safe = !cid.is_empty()
        && cid.len() <= 64
        && cid
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if safe {
        return format!("{cid}.jsonl");
    }
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in cid.as_bytes() {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    format!("cid-{hash:016x}.jsonl")
}

/// Return the per-conversation JSONL file path inside the store directory for `cid`.
pub fn conversation_file_path(path: &Path, cid: &str) -> PathBuf {
    store_dir(path).join(conversation_file_name(cid))
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    if !dir.exists() {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(dir)
            .with_context(|| format!("creating conversations directory {}", dir.display()))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("setting 0700 permissions on {}", dir.display()))?;
    }
    Ok(())
}

fn open_private_file(file_path: &Path, append: bool) -> Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.create(true);
    if append {
        opts.append(true);
    } else {
        opts.write(true).truncate(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts
        .open(file_path)
        .with_context(|| format!("opening conversation file {}", file_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(file_path, fs::Permissions::from_mode(0o600))
            .with_context(|| format!("setting 0600 permissions on {}", file_path.display()))?;
    }
    Ok(file)
}

fn read_turns_file(file_path: &Path) -> Result<Vec<ConversationTurn>> {
    let raw = match fs::read_to_string(file_path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(e)
                .with_context(|| format!("reading conversations file {}", file_path.display()))
        }
    };
    Ok(raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .filter_map(|l| serde_json::from_str::<ConversationTurn>(l).ok())
        .collect())
}

fn scan_order_by_mtime(dir: &Path) -> Result<Vec<String>> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(e)
                .with_context(|| format!("scanning conversations directory {}", dir.display()))
        }
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        if let Some(last) = read_turns_file(&p)?.last() {
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            found.push((mtime, last.conversation_id.clone()));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut seen = HashSet::new();
    Ok(found
        .into_iter()
        .filter_map(|(_, id)| seen.insert(id.clone()).then_some(id))
        .collect())
}

fn load_index(dir: &Path) -> Result<(Vec<String>, bool)> {
    if let Ok(raw) = fs::read_to_string(dir.join(INDEX_FILE)) {
        if let Ok(idx) = serde_json::from_str::<ConversationIndex>(&raw) {
            return Ok((idx.order, true));
        }
    }
    Ok((scan_order_by_mtime(dir)?, false))
}

fn migrate_legacy_sync(path: &Path, dir: &Path) -> Result<Option<(Vec<String>, String)>> {
    if dir == path || !fs::metadata(path).map(|m| m.is_file()).unwrap_or(false) {
        return Ok(None);
    }
    let retained = prune_turns(read_turns_file(path)?, MAX_CONVERSATIONS);
    if retained.is_empty() {
        let _ = fs::remove_file(path);
        return Ok(None);
    }
    ensure_private_dir(dir)?;
    let mut grouped: HashMap<String, Vec<ConversationTurn>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for turn in retained {
        order.retain(|id| id != &turn.conversation_id);
        order.push(turn.conversation_id.clone());
        grouped
            .entry(turn.conversation_id.clone())
            .or_default()
            .push(turn);
    }
    for (cid, turns) in grouped {
        let mut file = open_private_file(&dir.join(conversation_file_name(&cid)), false)?;
        for entry in &turns {
            writeln!(file, "{}", serde_json::to_string(entry)?)?;
        }
        file.flush()?;
    }
    let json = serde_json::to_string(&ConversationIndex {
        order: order.clone(),
    })?;
    Ok(Some((order, json)))
}

fn build_resolved(target_id: String, turns: Vec<ConversationTurn>) -> Option<ResolvedConversation> {
    let mut history = Vec::new();
    let mut last_system = None;
    for turn in turns.into_iter().filter(|t| t.conversation_id == target_id) {
        if turn.system.is_some() {
            last_system = turn.system;
        }
        history.push(Message::user(turn.user));
        history.push(Message::assistant(turn.assistant));
    }
    (!history.is_empty()).then_some(ResolvedConversation {
        conversation_id: target_id,
        history,
        last_system,
    })
}

/// Load all valid conversation turns from the store at `path`.
pub fn load_turns(path: &Path) -> Result<Vec<ConversationTurn>> {
    let dir = store_dir(path);
    let mut turns = Vec::new();
    if dir.is_dir() {
        for cid in load_index(&dir)?.0 {
            for turn in read_turns_file(&dir.join(conversation_file_name(&cid)))? {
                if turn.conversation_id == cid {
                    turns.push(turn);
                }
            }
        }
    }
    if dir != path && fs::metadata(path).map(|m| m.is_file()).unwrap_or(false) {
        turns.extend(read_turns_file(path)?);
    }
    Ok(turns)
}

/// Resolve prior conversation turns for `--continue` or `--cid`.
pub async fn resolve_history(
    path: &Path,
    continue_last: bool,
    cid: Option<&str>,
) -> Result<Option<ResolvedConversation>> {
    if continue_last && cid.is_some() {
        return Err(UsageError::new("cannot combine --continue and --cid").into());
    }
    if !continue_last && cid.is_none() {
        return Ok(None);
    }
    let target_cid = match cid {
        Some(raw) if raw.trim().is_empty() => {
            return Err(UsageError::new("--cid cannot be empty").into())
        }
        Some(raw) => Some(raw.trim().to_string()),
        None => None,
    };

    let store = store_dir(path);
    let _migration_lock = if store != path
        && tokio::fs::metadata(path)
            .await
            .map(|m| m.is_file())
            .unwrap_or(false)
    {
        Some(acquire_store_lock(&store).await?)
    } else {
        None
    };

    let path_buf = path.to_path_buf();
    let (resolved, migrated_json, dir) = tokio::task::spawn_blocking(move || -> Result<_> {
        let dir = store_dir(&path_buf);
        let (migrated_order, migrated_json) = migrate_legacy_sync(&path_buf, &dir)?.unzip();
        let resolved = if let Some(target_id) = target_cid {
            let turns = read_turns_file(&dir.join(conversation_file_name(&target_id)))?;
            build_resolved(target_id.clone(), turns).ok_or_else(|| {
                anyhow::Error::from(UsageError::new(format!(
                    "unknown conversation id `{target_id}`"
                )))
            })?
        } else {
            let (order, from_idx) = match migrated_order {
                Some(o) => (o, false),
                None => load_index(&dir)?,
            };
            let pick = |ids: &[String]| -> Result<Option<ResolvedConversation>> {
                for id in ids.iter().rev() {
                    let turns = read_turns_file(&dir.join(conversation_file_name(id)))?;
                    if let Some(conv) = build_resolved(id.clone(), turns) {
                        return Ok(Some(conv));
                    }
                }
                Ok(None)
            };
            let found = match pick(&order)? {
                Some(conv) => Some(conv),
                None if from_idx => pick(&scan_order_by_mtime(&dir)?)?,
                None => None,
            };
            found.ok_or_else(|| {
                anyhow::Error::from(UsageError::new(
                    "no saved conversations to continue (run `mercury gen` first)",
                ))
            })?
        };
        Ok((resolved, migrated_json, dir))
    })
    .await
    .context("conversation history lookup task failed")??;

    if let Some(index_json) = migrated_json {
        ops::write_atomic_private(&dir.join(INDEX_FILE), &index_json).await?;
        let _ = tokio::fs::remove_file(path).await;
    }
    Ok(Some(resolved))
}

fn generate_id_not_in(used: &HashSet<&str>) -> String {
    loop {
        let candidate = format!("{:08x}", rand::random::<u32>());
        if !used.contains(candidate.as_str()) {
            return candidate;
        }
    }
}

/// Generate a short 8-hex-character conversation ID not colliding with `existing`.
pub fn generate_conversation_id(existing: &[ConversationTurn]) -> String {
    let used = existing
        .iter()
        .map(|t| t.conversation_id.as_str())
        .collect();
    generate_id_not_in(&used)
}

/// Retain all turns belonging to the `max_conversations` most recently active conversations.
pub fn prune_turns(
    turns: Vec<ConversationTurn>,
    max_conversations: usize,
) -> Vec<ConversationTurn> {
    if max_conversations == 0 {
        return Vec::new();
    }
    let mut keep_ids = HashSet::new();
    for turn in turns.iter().rev() {
        if keep_ids.len() >= max_conversations {
            break;
        }
        keep_ids.insert(turn.conversation_id.clone());
    }
    turns
        .into_iter()
        .filter(|t| keep_ids.contains(&t.conversation_id))
        .collect()
}

/// Return `true` if either the per-conversation store directory or a legacy
/// monolithic file exists at `path`.
pub fn store_exists(path: &Path) -> bool {
    store_dir(path).is_dir() || path.is_file()
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let single_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= max_chars {
        return single_line;
    }
    let keep = max_chars.saturating_sub(3);
    let prefix: String = single_line.chars().take(keep).collect();
    format!("{prefix}...")
}

/// List saved conversation threads ordered by most recent activity first.
///
/// When `query` is provided, matches threads where any turn's user prompt,
/// assistant reply, or system prompt contains `query` (case-insensitive).
pub fn list_conversations(
    path: &Path,
    query: Option<&str>,
    limit: Option<usize>,
) -> Result<ConversationList> {
    let exists = store_exists(path);
    let turns = load_turns(path)?;
    let needle = query
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_lowercase);

    struct ThreadAcc {
        last_index: usize,
        updated_at: String,
        turns: usize,
        provider: String,
        model: String,
        first_user: String,
        matched: bool,
    }

    let mut threads: HashMap<String, ThreadAcc> = HashMap::new();
    for (idx, turn) in turns.into_iter().enumerate() {
        let turn_matches = needle.as_deref().is_none_or(|q| {
            turn.user.to_lowercase().contains(q)
                || turn.assistant.to_lowercase().contains(q)
                || turn
                    .system
                    .as_deref()
                    .is_some_and(|s| s.to_lowercase().contains(q))
        });
        threads
            .entry(turn.conversation_id)
            .and_modify(|acc| {
                acc.last_index = idx;
                acc.updated_at = turn.timestamp.clone();
                acc.turns += 1;
                acc.provider = turn.provider.clone();
                acc.model = turn.model.clone();
                if acc.first_user.trim().is_empty() && !turn.user.trim().is_empty() {
                    acc.first_user = turn.user.clone();
                }
                acc.matched |= turn_matches;
            })
            .or_insert_with(|| ThreadAcc {
                last_index: idx,
                updated_at: turn.timestamp,
                turns: 1,
                provider: turn.provider,
                model: turn.model,
                first_user: turn.user,
                matched: turn_matches,
            });
    }

    let total_conversations = threads.len();
    let mut ordered: Vec<(usize, ConversationSummary)> = threads
        .into_iter()
        .filter(|(_, acc)| acc.matched)
        .map(|(conversation_id, acc)| {
            (
                acc.last_index,
                ConversationSummary {
                    conversation_id,
                    updated_at: acc.updated_at,
                    turns: acc.turns,
                    provider: acc.provider,
                    model: acc.model,
                    preview: truncate_preview(&acc.first_user, PREVIEW_MAX_CHARS),
                },
            )
        })
        .collect();
    ordered.sort_by_key(|a| std::cmp::Reverse(a.0));
    if let Some(n) = limit {
        ordered.truncate(n);
    }

    Ok(ConversationList {
        exists,
        total_conversations,
        conversations: ordered.into_iter().map(|(_, s)| s).collect(),
    })
}

/// Return all turns of a saved conversation in chronological order.
///
/// Pass either `id = Some(...)` or `last = true`. Returns [`UsageError`] (exit
/// code 2) when neither or both are specified, when `id` is empty or unknown,
/// or when `--last` is requested on an empty store.
pub fn get_conversation(
    path: &Path,
    id: Option<&str>,
    last: bool,
) -> Result<(String, Vec<ConversationTurn>)> {
    if last && id.is_some() {
        return Err(UsageError::new("cannot combine a conversation ID with --last").into());
    }
    if !last && id.is_none() {
        return Err(UsageError::new("specify a conversation ID or --last").into());
    }
    let turns = load_turns(path)?;
    let target_id = if let Some(raw_id) = id {
        let trimmed = raw_id.trim();
        if trimmed.is_empty() {
            return Err(UsageError::new("conversation id cannot be empty").into());
        }
        trimmed.to_string()
    } else {
        match turns.last() {
            Some(turn) => turn.conversation_id.clone(),
            None => {
                return Err(UsageError::new(
                    "no saved conversations (run `mercury gen` with `history = true` first)",
                )
                .into());
            }
        }
    };

    let matched: Vec<ConversationTurn> = turns
        .into_iter()
        .filter(|t| t.conversation_id == target_id)
        .collect();
    if matched.is_empty() {
        return Err(UsageError::new(format!("unknown conversation id `{target_id}`")).into());
    }
    Ok((target_id, matched))
}

/// Remove all turns matching `id` from the conversation store, updating
/// `index.json` atomically with `0o600` Unix permissions. Returns the number
/// of removed turns, or a [`UsageError`] (exit code 2) if `id` is empty or
/// does not exist.
pub async fn delete_conversation(path: &Path, id: &str) -> Result<usize> {
    let target_id = id.trim().to_string();
    if target_id.is_empty() {
        return Err(UsageError::new("conversation id cannot be empty").into());
    }
    if !store_exists(path) {
        return Err(UsageError::new(format!("unknown conversation id `{target_id}`")).into());
    }

    let store = store_dir(path);
    let _lock = acquire_store_lock(&store).await?;

    let path_buf = path.to_path_buf();
    let (removed, dir, index_json, migrated) = tokio::task::spawn_blocking(move || -> Result<_> {
        let dir = store_dir(&path_buf);
        let migrated = migrate_legacy_sync(&path_buf, &dir)?;
        let (mut order, did_migrate) = match migrated {
            Some((o, _)) => (o, true),
            None => (load_index(&dir)?.0, false),
        };
        let conv_file = dir.join(conversation_file_name(&target_id));
        let turns = read_turns_file(&conv_file)?;
        let before = turns.len();
        let remaining: Vec<ConversationTurn> = turns
            .into_iter()
            .filter(|t| t.conversation_id != target_id)
            .collect();
        let removed = before - remaining.len();
        if removed == 0 {
            return Err(UsageError::new(format!("unknown conversation id `{target_id}`")).into());
        }
        if remaining.is_empty() {
            match fs::remove_file(&conv_file) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("removing conversation file {}", conv_file.display())
                    });
                }
            }
        } else {
            let mut file = open_private_file(&conv_file, false)?;
            for entry in &remaining {
                writeln!(file, "{}", serde_json::to_string(entry)?)?;
            }
            file.flush()?;
        }
        order.retain(|cid| cid != &target_id);
        let index_json = serde_json::to_string(&ConversationIndex { order })?;
        Ok((removed, dir, index_json, did_migrate))
    })
    .await
    .context("conversation delete task failed")??;

    ops::write_atomic_private(&dir.join(INDEX_FILE), &index_json)
        .await
        .with_context(|| format!("writing conversation index in {}", dir.display()))?;
    if migrated {
        let _ = tokio::fs::remove_file(path).await;
    }
    Ok(removed)
}

/// Delete the conversation store directory and any legacy monolithic file
/// cleanly; returns `Ok(false)` when neither exists.
pub fn clear_conversations(path: &Path) -> Result<bool> {
    let mut removed = false;
    let dir = store_dir(path);
    if dir.is_dir() {
        fs::remove_dir_all(&dir)
            .with_context(|| format!("removing conversations directory {}", dir.display()))?;
        removed = true;
    }
    if dir != path {
        match fs::remove_file(path) {
            Ok(()) => removed = true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("removing conversations file {}", path.display()))
            }
        }
    }
    Ok(removed)
}

fn store_lock_path(dir: &Path) -> Result<PathBuf> {
    let target = match fs::canonicalize(dir) {
        Ok(resolved) => resolved,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => dir.to_path_buf(),
        Err(e) => return Err(e).with_context(|| format!("resolving {}", dir.display())),
    };
    Ok(target.join(LOCK_FILE))
}

#[cfg(unix)]
struct StoreLock {
    file: fs::File,
}

#[cfg(unix)]
impl Drop for StoreLock {
    fn drop(&mut self) {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `self.file` is an open file descriptor owned by `StoreLock`.
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

#[cfg(unix)]
fn acquire_store_lock_blocking(dir: &Path) -> Result<StoreLock> {
    use std::fs::Permissions;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::os::unix::io::AsRawFd;

    ensure_private_dir(dir)?;
    let lock_path = store_lock_path(dir)?;
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(&lock_path)
        .with_context(|| format!("opening conversations lock file {}", lock_path.display()))?;
    file.set_permissions(Permissions::from_mode(0o600))
        .with_context(|| format!("setting permissions on lock file {}", lock_path.display()))?;

    loop {
        // SAFETY: `file` is an open file descriptor owned by this function.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc == 0 {
            return Ok(StoreLock { file });
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err)
            .with_context(|| format!("acquiring advisory lock on {}", lock_path.display()));
    }
}

#[cfg(not(unix))]
struct StoreLock {
    path: PathBuf,
}

#[cfg(not(unix))]
impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(not(unix))]
fn acquire_store_lock_blocking(dir: &Path) -> Result<StoreLock> {
    use std::time::{Duration, Instant};

    const LOCK_RETRY_TIMEOUT: Duration = Duration::from_secs(15);
    const LOCK_STALE_AGE: Duration = Duration::from_secs(30);
    const INITIAL_BACKOFF: Duration = Duration::from_millis(5);
    const MAX_BACKOFF: Duration = Duration::from_millis(50);

    ensure_private_dir(dir)?;
    let lock_path = store_lock_path(dir)?;

    let deadline = Instant::now() + LOCK_RETRY_TIMEOUT;
    let mut backoff = INITIAL_BACKOFF;
    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "{}", std::process::id());
                return Ok(StoreLock { path: lock_path });
            }
            // While the previous holder's file is being deleted, Windows
            // answers "access denied" rather than "already exists".
            Err(e)
                if e.kind() == std::io::ErrorKind::AlreadyExists
                    || (e.kind() == std::io::ErrorKind::PermissionDenied
                        && Instant::now() < deadline) =>
            {
                let is_stale = fs::metadata(&lock_path)
                    .and_then(|meta| meta.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age >= LOCK_STALE_AGE);
                if is_stale {
                    let _ = fs::remove_file(&lock_path);
                    continue;
                }
                if Instant::now() >= deadline {
                    anyhow::bail!(
                        "timed out waiting for conversations lock file {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(MAX_BACKOFF);
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("creating conversations lock file {}", lock_path.display())
                });
            }
        }
    }
}

async fn acquire_store_lock(dir: &Path) -> Result<StoreLock> {
    let owned_dir = dir.to_path_buf();
    tokio::task::spawn_blocking(move || acquire_store_lock_blocking(&owned_dir))
        .await
        .context("conversations lock task failed")?
}

/// Redact secrets in `turn`, append it to its per-conversation JSONL file (`0o600`),
/// prune old conversation files beyond `max_conversations`, and update `index.json`.
pub async fn save_turn(
    path: &Path,
    mut turn: ConversationTurn,
    secrets: &[String],
    max_conversations: usize,
) -> Result<ConversationTurn> {
    turn.system = turn
        .system
        .map(|s| logs::redact_text(&s, secrets))
        .filter(|s| !s.trim().is_empty());
    turn.user = logs::redact_text(&turn.user, secrets);
    turn.assistant = logs::redact_text(&turn.assistant, secrets);

    let store = store_dir(path);
    let _lock = acquire_store_lock(&store).await?;

    let path_buf = path.to_path_buf();
    let (saved_turn, dir, index_update, migrated) =
        tokio::task::spawn_blocking(move || -> Result<_> {
            let dir = store_dir(&path_buf);
            let migrated = migrate_legacy_sync(&path_buf, &dir)?;
            ensure_private_dir(&dir)?;
            let (mut order, from_idx, did_migrate) = match migrated {
                Some((o, _)) => (o, false, true),
                None => {
                    let (o, from_idx) = load_index(&dir)?;
                    (o, from_idx, false)
                }
            };
            if turn.conversation_id.trim().is_empty() {
                let used = order.iter().map(String::as_str).collect();
                turn.conversation_id = generate_id_not_in(&used);
            }
            let index_update = if max_conversations == 0 {
                for evicted in order.drain(..) {
                    let _ = fs::remove_file(dir.join(conversation_file_name(&evicted)));
                }
                Some(serde_json::to_string(&ConversationIndex { order })?)
            } else {
                let mut file = open_private_file(
                    &dir.join(conversation_file_name(&turn.conversation_id)),
                    true,
                )?;
                writeln!(file, "{}", serde_json::to_string(&turn)?)?;
                file.flush()?;
                let already_latest = order.last().map(String::as_str)
                    == Some(turn.conversation_id.as_str())
                    && order.len() <= max_conversations;
                if !already_latest {
                    order.retain(|id| id != &turn.conversation_id);
                    order.push(turn.conversation_id.clone());
                    while order.len() > max_conversations {
                        let evicted = order.remove(0);
                        let _ = fs::remove_file(dir.join(conversation_file_name(&evicted)));
                    }
                }
                (!from_idx || !already_latest || did_migrate)
                    .then(|| serde_json::to_string(&ConversationIndex { order }))
                    .transpose()?
            };
            Ok((turn, dir, index_update, did_migrate))
        })
        .await
        .context("conversation save task failed")??;

    if let Some(index_json) = index_update {
        ops::write_atomic_private(&dir.join(INDEX_FILE), &index_json)
            .await
            .with_context(|| format!("writing conversation index in {}", dir.display()))?;
    }
    if migrated {
        let _ = tokio::fs::remove_file(path).await;
    }
    Ok(saved_turn)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_turn(cid: &str, user: &str, assistant: &str) -> ConversationTurn {
        ConversationTurn {
            conversation_id: cid.into(),
            timestamp: logs::now_utc_iso(),
            provider: "stub".into(),
            model: "stub-dllm".into(),
            system: None,
            user: user.into(),
            assistant: assistant.into(),
        }
    }

    #[tokio::test]
    async fn save_and_resolve_continue_and_cid_preserve_turn_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        let t1 = save_turn(
            &path,
            sample_turn("", "First prompt", "First reply"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();
        assert_eq!(t1.conversation_id.len(), 8);

        let t2 = save_turn(
            &path,
            sample_turn(&t1.conversation_id, "Second prompt", "Second reply"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();
        assert_eq!(t2.conversation_id, t1.conversation_id);

        let t3 = save_turn(
            &path,
            sample_turn("named-thread", "Other prompt", "Other reply"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();
        assert_eq!(t3.conversation_id, "named-thread");

        let latest = resolve_history(&path, true, None).await.unwrap().unwrap();
        assert_eq!(latest.conversation_id, "named-thread");
        assert_eq!(
            latest.history,
            vec![
                Message::user("Other prompt"),
                Message::assistant("Other reply")
            ]
        );

        let earlier = resolve_history(&path, false, Some(&t1.conversation_id))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(earlier.conversation_id, t1.conversation_id);
        assert_eq!(
            earlier.history,
            vec![
                Message::user("First prompt"),
                Message::assistant("First reply"),
                Message::user("Second prompt"),
                Message::assistant("Second reply"),
            ]
        );
    }

    #[tokio::test]
    async fn resolve_history_returns_usage_errors_for_invalid_requests() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        let err_both = resolve_history(&path, true, Some("abc")).await.unwrap_err();
        assert!(err_both.is::<UsageError>());

        let err_empty = resolve_history(&path, true, None).await.unwrap_err();
        assert!(err_empty.is::<UsageError>());

        let err_unknown = resolve_history(&path, false, Some("missing"))
            .await
            .unwrap_err();
        assert!(err_unknown.is::<UsageError>());

        let err_blank_cid = resolve_history(&path, false, Some("   "))
            .await
            .unwrap_err();
        assert!(err_blank_cid.is::<UsageError>());
    }

    #[tokio::test]
    async fn save_turn_prunes_oldest_conversations_beyond_cap() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        save_turn(&path, sample_turn("c1", "u1", "a1"), &[], 2)
            .await
            .unwrap();
        save_turn(&path, sample_turn("c2", "u2", "a2"), &[], 2)
            .await
            .unwrap();
        // Touch c1 again so c2 becomes the oldest inactive thread.
        save_turn(&path, sample_turn("c1", "u1b", "a1b"), &[], 2)
            .await
            .unwrap();
        save_turn(&path, sample_turn("c3", "u3", "a3"), &[], 2)
            .await
            .unwrap();

        let loaded = load_turns(&path).unwrap();
        let ids: Vec<&str> = loaded.iter().map(|t| t.conversation_id.as_str()).collect();
        assert_eq!(ids, vec!["c1", "c1", "c3"]);
        assert!(!conversation_file_path(&path, "c2").exists());
        assert!(conversation_file_path(&path, "c1").exists());
        assert!(conversation_file_path(&path, "c3").exists());
    }

    #[tokio::test]
    async fn save_turn_redacts_secrets_and_enforces_private_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        let secret = "super-secret-provider-key-12345".to_string();
        let mut turn = sample_turn(
            "sec1",
            "Use key super-secret-provider-key-12345 and Bearer tok_abcdefghij",
            "Echoed sk-or-v1-abcdefghijklmno and super-secret-provider-key-12345",
        );
        turn.system = Some("System super-secret-provider-key-12345".into());

        save_turn(
            &path,
            turn,
            std::slice::from_ref(&secret),
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();

        let conv_dir = store_dir(&path);
        let conv_file = conversation_file_path(&path, "sec1");
        assert!(conv_dir.is_dir());
        assert!(conv_dir.join(INDEX_FILE).is_file());
        let raw = fs::read_to_string(&conv_file).unwrap();
        assert!(!raw.contains(&secret));
        assert!(!raw.contains("tok_abcdefghij"));
        assert!(!raw.contains("sk-or-v1-abcdefghijklmno"));
        assert!(raw.contains("[REDACTED]"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&conv_dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            let file_mode = fs::metadata(&conv_file).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
            let index_mode = fs::metadata(conv_dir.join(INDEX_FILE))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(index_mode, 0o600);
            let lock_mode = fs::metadata(conv_dir.join(LOCK_FILE))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(lock_mode, 0o600);
        }
    }

    #[tokio::test]
    async fn list_show_delete_and_clear_conversations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        // Empty / missing store
        let empty = list_conversations(&path, None, None).unwrap();
        assert!(!empty.exists);
        assert_eq!(empty.total_conversations, 0);
        assert!(empty.conversations.is_empty());
        assert!(!clear_conversations(&path).unwrap());
        assert!(get_conversation(&path, None, true)
            .unwrap_err()
            .is::<UsageError>());
        assert!(delete_conversation(&path, "missing")
            .await
            .unwrap_err()
            .is::<UsageError>());

        // Save 3 turns across 2 threads; c1 is continued last so it becomes most recent.
        let mut t1 = sample_turn("c1", "First   line\nsecond line prompt", "First reply");
        t1.system = Some("Be concise".into());
        save_turn(&path, t1, &[], MAX_CONVERSATIONS).await.unwrap();
        save_turn(
            &path,
            sample_turn("c2", "Alpha topic", "Contains Needle response"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();
        save_turn(
            &path,
            sample_turn("c1", "Follow-up prompt", "Second reply"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();

        // List: c1 first (2 turns), then c2 (1 turn)
        let listed = list_conversations(&path, None, None).unwrap();
        assert!(listed.exists);
        assert_eq!(listed.total_conversations, 2);
        assert_eq!(listed.conversations.len(), 2);
        assert_eq!(listed.conversations[0].conversation_id, "c1");
        assert_eq!(listed.conversations[0].turns, 2);
        assert_eq!(
            listed.conversations[0].preview,
            "First line second line prompt"
        );
        assert_eq!(listed.conversations[1].conversation_id, "c2");
        assert_eq!(listed.conversations[1].turns, 1);

        // Limit & query filtering (matches assistant text case-insensitively)
        let limited = list_conversations(&path, None, Some(1)).unwrap();
        assert_eq!(limited.conversations.len(), 1);
        assert_eq!(limited.conversations[0].conversation_id, "c1");

        let queried = list_conversations(&path, Some("needle"), None).unwrap();
        assert_eq!(queried.conversations.len(), 1);
        assert_eq!(queried.conversations[0].conversation_id, "c2");

        // Show --last and show <id>
        let (last_id, last_turns) = get_conversation(&path, None, true).unwrap();
        assert_eq!(last_id, "c1");
        assert_eq!(last_turns.len(), 2);
        assert_eq!(last_turns[0].system.as_deref(), Some("Be concise"));
        assert_eq!(last_turns[1].user, "Follow-up prompt");

        let (c2_id, c2_turns) = get_conversation(&path, Some("c2"), false).unwrap();
        assert_eq!(c2_id, "c2");
        assert_eq!(c2_turns.len(), 1);

        // Delete c1 preserves c2 and 0o600 permissions
        let removed = delete_conversation(&path, "c1").await.unwrap();
        assert_eq!(removed, 2);
        assert!(!conversation_file_path(&path, "c1").exists());
        assert!(conversation_file_path(&path, "c2").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let idx_mode = fs::metadata(store_dir(&path).join(INDEX_FILE))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(idx_mode, 0o600);
            let c2_mode = fs::metadata(conversation_file_path(&path, "c2"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(c2_mode, 0o600);
        }
        let after_del = list_conversations(&path, None, None).unwrap();
        assert_eq!(after_del.conversations.len(), 1);
        assert_eq!(after_del.conversations[0].conversation_id, "c2");

        // Deleting c1 again -> UsageError
        assert!(delete_conversation(&path, "c1")
            .await
            .unwrap_err()
            .is::<UsageError>());

        // Clear removes store and is idempotent
        assert!(clear_conversations(&path).unwrap());
        assert!(!store_exists(&path));
        assert!(!clear_conversations(&path).unwrap());
    }

    #[test]
    fn truncate_preview_handles_multibyte_and_whitespace() {
        let long = "héllo   wörld\n".repeat(10);
        let p = truncate_preview(&long, 20);
        assert_eq!(p.chars().count(), 20);
        assert!(p.ends_with("..."));
        assert!(!p.contains('\n'));
    }

    #[tokio::test]
    async fn unsafe_cid_is_sanitized_inside_store_dir() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");
        let evil_cid = "../../escape/attempt";

        save_turn(&path, sample_turn(evil_cid, "hi", "hello"), &[], 50)
            .await
            .unwrap();

        let file_path = conversation_file_path(&path, evil_cid);
        assert_eq!(file_path.parent(), Some(store_dir(&path).as_path()));
        assert!(file_path.exists());

        let resolved = resolve_history(&path, false, Some(evil_cid))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved.conversation_id, evil_cid);
        assert_eq!(
            resolved.history,
            vec![Message::user("hi"), Message::assistant("hello")]
        );
    }

    #[tokio::test]
    async fn lazy_migration_from_legacy_monolithic_file_preserves_order_and_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let legacy_path = dir.path().join("conversations.jsonl");
        let lines = [
            serde_json::to_string(&sample_turn("t1", "u1a", "a1a")).unwrap(),
            "not valid json".to_string(),
            serde_json::to_string(&sample_turn("t2", "u2a", "a2a")).unwrap(),
            serde_json::to_string(&sample_turn("t1", "u1b", "a1b")).unwrap(),
        ];
        fs::write(&legacy_path, format!("{}\n", lines.join("\n"))).unwrap();

        let latest = resolve_history(&legacy_path, true, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(latest.conversation_id, "t1");
        assert_eq!(
            latest.history,
            vec![
                Message::user("u1a"),
                Message::assistant("a1a"),
                Message::user("u1b"),
                Message::assistant("a1b"),
            ]
        );
        assert!(
            !legacy_path.exists(),
            "legacy file should be removed after migration"
        );
        assert!(conversation_file_path(&legacy_path, "t1").exists());
        assert!(conversation_file_path(&legacy_path, "t2").exists());

        let other = resolve_history(&legacy_path, false, Some("t2"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(other.conversation_id, "t2");
        assert_eq!(
            other.history,
            vec![Message::user("u2a"), Message::assistant("a2a")]
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(conversation_file_path(&legacy_path, "t1"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
            let lock_mode = fs::metadata(store_dir(&legacy_path).join(LOCK_FILE))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(lock_mode, 0o600);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn save_turn_serializes_concurrent_writers_without_losing_turns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        let mut handles = Vec::new();
        for i in 0..16 {
            let path = path.clone();
            handles.push(tokio::spawn(async move {
                save_turn(
                    &path,
                    sample_turn("", &format!("prompt-{i}"), &format!("reply-{i}")),
                    &[],
                    MAX_CONVERSATIONS,
                )
                .await
                .unwrap()
            }));
        }

        let mut saved_ids = Vec::new();
        for handle in handles {
            saved_ids.push(handle.await.unwrap().conversation_id);
        }

        let loaded = load_turns(&path).unwrap();
        assert_eq!(loaded.len(), 16, "all 16 concurrent turns must survive");
        for cid in &saved_ids {
            let resolved = resolve_history(&path, false, Some(cid))
                .await
                .unwrap()
                .expect("saved conversation id must resolve");
            assert_eq!(resolved.conversation_id, *cid);
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let lock_mode = fs::metadata(store_dir(&path).join(LOCK_FILE))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(lock_mode, 0o600);
        }
    }

    #[tokio::test]
    async fn lazy_migration_runs_on_first_save_turn() {
        let dir = tempfile::tempdir().unwrap();
        let legacy_path = dir.path().join("conversations.jsonl");
        let line = serde_json::to_string(&sample_turn("old1", "u0", "a0")).unwrap();
        fs::write(&legacy_path, format!("{line}\n")).unwrap();

        save_turn(&legacy_path, sample_turn("new1", "u1", "a1"), &[], 50)
            .await
            .unwrap();

        assert!(!legacy_path.exists());
        let old = resolve_history(&legacy_path, false, Some("old1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            old.history,
            vec![Message::user("u0"), Message::assistant("a0")]
        );
        let latest = resolve_history(&legacy_path, true, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(latest.conversation_id, "new1");
    }

    #[tokio::test]
    async fn resolve_continue_falls_back_to_mtime_scan_when_index_is_corrupt_or_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        save_turn(&path, sample_turn("older", "u1", "a1"), &[], 50)
            .await
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        save_turn(&path, sample_turn("newer", "u2", "a2"), &[], 50)
            .await
            .unwrap();

        let index_path = store_dir(&path).join(INDEX_FILE);
        fs::write(&index_path, "{corrupt json").unwrap();
        let resolved = resolve_history(&path, true, None).await.unwrap().unwrap();
        assert_eq!(resolved.conversation_id, "newer");

        fs::remove_file(&index_path).unwrap();
        let resolved = resolve_history(&path, true, None).await.unwrap().unwrap();
        assert_eq!(resolved.conversation_id, "newer");
    }

    #[tokio::test]
    async fn save_turn_does_not_rewrite_unrelated_files_and_resolve_ignores_other_threads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        save_turn(&path, sample_turn("thread-a", "ua1", "aa1"), &[], 50)
            .await
            .unwrap();
        save_turn(&path, sample_turn("thread-b", "ub1", "ab1"), &[], 50)
            .await
            .unwrap();

        let file_a = conversation_file_path(&path, "thread-a");
        let meta_before = fs::metadata(&file_a).unwrap();
        let mtime_before = meta_before.modified().unwrap();
        #[cfg(unix)]
        let ino_before = {
            use std::os::unix::fs::MetadataExt;
            meta_before.ino()
        };

        std::thread::sleep(std::time::Duration::from_millis(50));
        save_turn(&path, sample_turn("thread-b", "ub2", "ab2"), &[], 50)
            .await
            .unwrap();

        let meta_after = fs::metadata(&file_a).unwrap();
        assert_eq!(meta_after.modified().unwrap(), mtime_before);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(meta_after.ino(), ino_before);
        }

        // Remove thread-a on disk and ensure resolving thread-b still succeeds.
        fs::remove_file(&file_a).unwrap();
        let resolved_b = resolve_history(&path, false, Some("thread-b"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved_b.history.len(), 4);
    }
}
