//! Dedicated private JSONL conversation store for multi-turn `mercury gen`.
//!
//! Stores redacted prompt/response turns in `$XDG_STATE_HOME/mercury/conversations.jsonl`
//! (or `$HOME/.local/state/mercury/conversations.jsonl`, overridable via
//! `MERCURY_CONVERSATIONS_FILE`), independent of `[logging] content` and `--no-log`.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::provider::Message;
use crate::{logs, ops, UsageError};

/// Maximum number of distinct conversations retained in `conversations.jsonl`.
pub const MAX_CONVERSATIONS: usize = 50;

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

fn serialize_turns(turns: &[ConversationTurn]) -> Result<String> {
    let mut body = String::new();
    for entry in turns {
        let line = serde_json::to_string(entry).context("serializing conversation turn")?;
        body.push_str(&line);
        body.push('\n');
    }
    Ok(body)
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
    let exists = path.is_file();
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

/// Remove all turns matching `id` from `path` and rewrite the store atomically
/// with `0o600` Unix permissions. Returns the number of removed turns, or a
/// [`UsageError`] (exit code 2) if `id` is empty or does not exist.
pub async fn delete_conversation(path: &Path, id: &str) -> Result<usize> {
    let target_id = id.trim();
    if target_id.is_empty() {
        return Err(UsageError::new("conversation id cannot be empty").into());
    }
    let turns = load_turns(path)?;
    let before = turns.len();
    let remaining: Vec<ConversationTurn> = turns
        .into_iter()
        .filter(|t| t.conversation_id != target_id)
        .collect();
    let removed = before - remaining.len();
    if removed == 0 {
        return Err(UsageError::new(format!("unknown conversation id `{target_id}`")).into());
    }
    let body = serialize_turns(&remaining)?;
    ops::write_atomic_private(path, &body)
        .await
        .with_context(|| format!("writing conversations file {}", path.display()))?;
    Ok(removed)
}

/// Delete the conversation store file cleanly; returns `Ok(false)` when the file
/// is already absent.
pub fn clear_conversations(path: &Path) -> Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("removing conversations file {}", path.display())),
    }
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

    let mut turns = load_turns(path)?;
    if turn.conversation_id.trim().is_empty() {
        turn.conversation_id = generate_conversation_id(&turns);
    }
    turns.push(turn.clone());
    let retained = prune_turns(turns, max_conversations);

    let body = serialize_turns(&retained)?;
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
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let after_del = list_conversations(&path, None, None).unwrap();
        assert_eq!(after_del.conversations.len(), 1);
        assert_eq!(after_del.conversations[0].conversation_id, "c2");

        // Deleting c1 again -> UsageError
        assert!(delete_conversation(&path, "c1")
            .await
            .unwrap_err()
            .is::<UsageError>());

        // Clear removes file and is idempotent
        assert!(clear_conversations(&path).unwrap());
        assert!(!path.exists());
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
}
