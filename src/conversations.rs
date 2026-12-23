//! Dedicated private JSONL conversation store for multi-turn `mercury gen`.
//!
//! Stores redacted prompt/response turns in `$XDG_STATE_HOME/mercury/conversations.jsonl`
//! (or `$HOME/.local/state/mercury/conversations.jsonl`, overridable via
//! `MERCURY_CONVERSATIONS_FILE`), independent of `[logging] content` and `--no-log`.

use std::collections::HashSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::provider::Message;
use crate::{logs, ops, UsageError};

/// Maximum number of distinct conversations retained in `conversations.jsonl`.
pub const MAX_CONVERSATIONS: usize = 50;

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

/// Load all valid conversation turns from `path`.
/// Returns an empty list if the file does not exist; skips blank or malformed lines.
pub fn load_turns(path: &Path) -> Result<Vec<ConversationTurn>> {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(e).with_context(|| format!("reading conversations file {}", path.display()))
        }
    };
    let mut turns = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(turn) = serde_json::from_str::<ConversationTurn>(trimmed) {
            turns.push(turn);
        }
    }
    Ok(turns)
}

/// Resolve prior conversation turns for `--continue` or `--cid`.
///
/// Returns `Ok(None)` when neither flag is set. Returns a [`UsageError`] (exit
/// code 2) when both flags are combined, when `--continue` is used with no
/// saved conversations, or when `--cid` is empty or unknown.
pub fn resolve_history(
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

    let turns = load_turns(path)?;
    let target_id = if let Some(raw_id) = cid {
        let trimmed = raw_id.trim();
        if trimmed.is_empty() {
            return Err(UsageError::new("--cid cannot be empty").into());
        }
        trimmed.to_string()
    } else {
        match turns.last() {
            Some(last) => last.conversation_id.clone(),
            None => {
                return Err(UsageError::new(
                    "no saved conversations to continue (run `mercury gen` first)",
                )
                .into());
            }
        }
    };

    let mut history = Vec::new();
    let mut last_system = None;
    for turn in turns.into_iter().filter(|t| t.conversation_id == target_id) {
        if turn.system.is_some() {
            last_system = turn.system;
        }
        history.push(Message::user(turn.user));
        history.push(Message::assistant(turn.assistant));
    }

    if history.is_empty() {
        return Err(UsageError::new(format!("unknown conversation id `{target_id}`")).into());
    }

    Ok(Some(ResolvedConversation {
        conversation_id: target_id,
        history,
        last_system,
    }))
}

/// Generate a short 8-hex-character conversation ID that does not collide with
/// any existing conversation ID in `existing`.
pub fn generate_conversation_id(existing: &[ConversationTurn]) -> String {
    let used: HashSet<&str> = existing
        .iter()
        .map(|t| t.conversation_id.as_str())
        .collect();
    loop {
        let candidate = format!("{:08x}", rand::random::<u32>());
        if !used.contains(candidate.as_str()) {
            return candidate;
        }
    }
}

/// Retain all turns belonging to the `max_conversations` most recently active
/// conversations, preserving chronological turn order.
pub fn prune_turns(
    turns: Vec<ConversationTurn>,
    max_conversations: usize,
) -> Vec<ConversationTurn> {
    if max_conversations == 0 {
        return Vec::new();
    }
    let mut keep_ids: HashSet<String> = HashSet::new();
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

fn store_lock_path(path: &Path) -> Result<PathBuf> {
    let target = match std::fs::canonicalize(path) {
        Ok(resolved) => resolved,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_path_buf(),
        Err(e) => return Err(e).with_context(|| format!("resolving {}", path.display())),
    };
    let mut os: OsString = target.into_os_string();
    os.push(".lock");
    Ok(PathBuf::from(os))
}

#[cfg(unix)]
struct StoreLock {
    file: std::fs::File,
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
fn acquire_store_lock_blocking(path: &Path) -> Result<StoreLock> {
    use std::fs::{OpenOptions, Permissions};
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    use std::os::unix::io::AsRawFd;

    let lock_path = store_lock_path(path)?;
    if let Some(dir) = lock_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating parent directory {}", dir.display()))?;
    }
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
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(not(unix))]
fn acquire_store_lock_blocking(path: &Path) -> Result<StoreLock> {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::time::{Duration, Instant};

    const LOCK_RETRY_TIMEOUT: Duration = Duration::from_secs(15);
    const LOCK_STALE_AGE: Duration = Duration::from_secs(30);
    const INITIAL_BACKOFF: Duration = Duration::from_millis(5);
    const MAX_BACKOFF: Duration = Duration::from_millis(50);

    let lock_path = store_lock_path(path)?;
    if let Some(dir) = lock_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating parent directory {}", dir.display()))?;
    }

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
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let is_stale = std::fs::metadata(&lock_path)
                    .and_then(|meta| meta.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age >= LOCK_STALE_AGE);
                if is_stale {
                    let _ = std::fs::remove_file(&lock_path);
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

async fn acquire_store_lock(path: &Path) -> Result<StoreLock> {
    let owned_path = path.to_path_buf();
    tokio::task::spawn_blocking(move || acquire_store_lock_blocking(&owned_path))
        .await
        .context("conversations lock task failed")?
}

/// Redact secrets in `turn`, append it to `path`, prune old conversations
/// beyond `max_conversations`, and write the JSONL store atomically with
/// `0o600` permissions on Unix.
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

    let _lock = acquire_store_lock(path).await?;

    let mut turns = load_turns(path)?;
    if turn.conversation_id.trim().is_empty() {
        turn.conversation_id = generate_conversation_id(&turns);
    }
    turns.push(turn.clone());
    let retained = prune_turns(turns, max_conversations);

    let mut body = String::new();
    for entry in &retained {
        let line = serde_json::to_string(entry).context("serializing conversation turn")?;
        body.push_str(&line);
        body.push('\n');
    }

    ops::write_atomic_private(path, &body)
        .await
        .with_context(|| format!("writing conversations file {}", path.display()))?;

    Ok(turn)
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

        let latest = resolve_history(&path, true, None).unwrap().unwrap();
        assert_eq!(latest.conversation_id, "named-thread");
        assert_eq!(
            latest.history,
            vec![
                Message::user("Other prompt"),
                Message::assistant("Other reply")
            ]
        );

        let earlier = resolve_history(&path, false, Some(&t1.conversation_id))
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

    #[test]
    fn resolve_history_returns_usage_errors_for_invalid_requests() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        let err_both = resolve_history(&path, true, Some("abc")).unwrap_err();
        assert!(err_both.is::<UsageError>());

        let err_empty = resolve_history(&path, true, None).unwrap_err();
        assert!(err_empty.is::<UsageError>());

        let err_unknown = resolve_history(&path, false, Some("missing")).unwrap_err();
        assert!(err_unknown.is::<UsageError>());

        let err_blank_cid = resolve_history(&path, false, Some("   ")).unwrap_err();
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

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains(&secret));
        assert!(!raw.contains("tok_abcdefghij"));
        assert!(!raw.contains("sk-or-v1-abcdefghijklmno"));
        assert!(raw.contains("[REDACTED]"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            let lock_mode = std::fs::metadata(dir.path().join("conversations.jsonl.lock"))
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
                .unwrap()
                .expect("saved conversation id must resolve");
            assert_eq!(resolved.conversation_id, *cid);
        }
    }
}
