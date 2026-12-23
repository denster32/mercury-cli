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

/// Default maximum number of conversations returned by `mercury conversations list`.
pub const DEFAULT_LIST_LIMIT: usize = 20;

const PREVIEW_MAX_CHARS: usize = 72;

/// One persisted turn in a `mercury gen` conversation thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub conversation_id: String,
    pub timestamp: String,
    pub provider: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_system: Option<String>,
    pub user: String,
    pub assistant: String,
}

/// Summary row for a saved conversation thread returned by `conversations list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationSummary {
    pub conversation_id: String,
    pub turns: usize,
    pub timestamp: String,
    pub provider: String,
    pub model: String,
    pub preview: String,
}

/// Resolved prior conversation history for `--continue` or `--cid`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedConversation {
    pub conversation_id: String,
    pub history: Vec<Message>,
    pub last_system: Option<String>,
    pub last_user_system: Option<String>,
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
    let mut last_user_system = None;
    for turn in turns.into_iter().filter(|t| t.conversation_id == target_id) {
        if turn.system.is_some() {
            last_system = turn.system;
        }
        if turn.user_system.is_some() {
            last_user_system = turn.user_system;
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
        last_user_system,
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
    turn.user_system = turn
        .user_system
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
    write_turns(path, &retained).await?;

    Ok(turn)
}

async fn write_turns(path: &Path, turns: &[ConversationTurn]) -> Result<()> {
    let mut body = String::new();
    for entry in turns {
        let line = serde_json::to_string(entry).context("serializing conversation turn")?;
        body.push_str(&line);
        body.push('\n');
    }
    ops::write_atomic_private(path, &body)
        .await
        .with_context(|| format!("writing conversations file {}", path.display()))
}

/// Collapse whitespace to single spaces and truncate to at most `max_chars` characters.
pub fn format_preview(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_chars == 0 {
        return String::new();
    }
    let mut chars = collapsed.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        let truncated: String = prefix.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{truncated}...")
    } else {
        prefix
    }
}

/// Summarize distinct conversations in newest-first order (by latest turn),
/// returning `(total_conversations, limited_summaries)`.
pub fn summarize_conversations(
    turns: &[ConversationTurn],
    limit: usize,
) -> (usize, Vec<ConversationSummary>) {
    let mut by_id: HashMap<&str, (usize, ConversationSummary)> = HashMap::new();
    for (idx, turn) in turns.iter().enumerate() {
        by_id
            .entry(turn.conversation_id.as_str())
            .and_modify(|(last_idx, summary)| {
                *last_idx = idx;
                summary.turns += 1;
                summary.timestamp = turn.timestamp.clone();
                summary.provider = turn.provider.clone();
                summary.model = turn.model.clone();
            })
            .or_insert_with(|| {
                (
                    idx,
                    ConversationSummary {
                        conversation_id: turn.conversation_id.clone(),
                        turns: 1,
                        timestamp: turn.timestamp.clone(),
                        provider: turn.provider.clone(),
                        model: turn.model.clone(),
                        preview: format_preview(&turn.user, PREVIEW_MAX_CHARS),
                    },
                )
            });
    }
    let total = by_id.len();
    let mut rows: Vec<(usize, ConversationSummary)> = by_id.into_values().collect();
    rows.sort_by_key(|a| std::cmp::Reverse(a.0));
    let summaries = rows.into_iter().take(limit).map(|(_, s)| s).collect();
    (total, summaries)
}

/// Return all turns for `id` in chronological order, or a [`UsageError`] if
/// `id` is blank or does not exist.
pub fn get_conversation_turns(path: &Path, id: &str) -> Result<(String, Vec<ConversationTurn>)> {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(UsageError::new("conversation id cannot be empty").into());
    }
    let turns: Vec<ConversationTurn> = load_turns(path)?
        .into_iter()
        .filter(|t| t.conversation_id == trimmed)
        .collect();
    if turns.is_empty() {
        return Err(UsageError::new(format!("unknown conversation id `{trimmed}`")).into());
    }
    Ok((trimmed.to_string(), turns))
}

/// Remove all turns for `id` and rewrite `path` atomically with `0o600`
/// permissions. Returns `(trimmed_id, removed_turns)` or a [`UsageError`] if
/// `id` is blank or does not exist.
pub async fn delete_conversation(path: &Path, id: &str) -> Result<(String, usize)> {
    let trimmed = id.trim();
    if trimmed.is_empty() {
        return Err(UsageError::new("conversation id cannot be empty").into());
    }
    let turns = load_turns(path)?;
    let before = turns.len();
    let remaining: Vec<ConversationTurn> = turns
        .into_iter()
        .filter(|t| t.conversation_id != trimmed)
        .collect();
    let removed = before - remaining.len();
    if removed == 0 {
        return Err(UsageError::new(format!("unknown conversation id `{trimmed}`")).into());
    }
    write_turns(path, &remaining).await?;
    Ok((trimmed.to_string(), removed))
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
            user_system: None,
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
        turn.user_system = Some("UserSystem super-secret-provider-key-12345".into());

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
    async fn legacy_turns_without_user_system_deserialize_and_resolve_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");
        let legacy_line = serde_json::json!({
            "conversation_id": "legacy01",
            "timestamp": "2026-01-01T00:00:00Z",
            "provider": "stub",
            "model": "stub-dllm",
            "system": "Legacy system prompt",
            "user": "Hi",
            "assistant": "Hello"
        });
        std::fs::write(&path, format!("{legacy_line}\n")).unwrap();

        let loaded = load_turns(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].user_system, None);
        assert_eq!(loaded[0].system.as_deref(), Some("Legacy system prompt"));

        let resolved = resolve_history(&path, false, Some("legacy01"))
            .unwrap()
            .unwrap();
        assert_eq!(
            resolved.last_system.as_deref(),
            Some("Legacy system prompt")
        );
        assert_eq!(resolved.last_user_system, None);
    }

    #[tokio::test]
    async fn summarize_show_and_delete_conversations_work_and_enforce_usage_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("conversations.jsonl");

        let mut t1 = sample_turn("c1", "First\n   prompt   with   spaces", "a1");
        t1.user_system = Some("Be terse".into());
        save_turn(&path, t1, &[], MAX_CONVERSATIONS).await.unwrap();
        save_turn(
            &path,
            sample_turn("c2", "Second thread", "a2"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();
        save_turn(
            &path,
            sample_turn("c1", "Follow-up on c1", "a1b"),
            &[],
            MAX_CONVERSATIONS,
        )
        .await
        .unwrap();

        let turns = load_turns(&path).unwrap();
        let (total, summaries) = summarize_conversations(&turns, 1);
        assert_eq!(total, 2);
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].conversation_id, "c1");
        assert_eq!(summaries[0].turns, 2);
        assert_eq!(summaries[0].preview, "First prompt with spaces");

        let (_, all_summaries) = summarize_conversations(&turns, DEFAULT_LIST_LIMIT);
        assert_eq!(all_summaries.len(), 2);
        assert_eq!(all_summaries[0].conversation_id, "c1");
        assert_eq!(all_summaries[1].conversation_id, "c2");

        let (cid, c1_turns) = get_conversation_turns(&path, " c1 ").unwrap();
        assert_eq!(cid, "c1");
        assert_eq!(c1_turns.len(), 2);
        assert_eq!(c1_turns[0].user_system.as_deref(), Some("Be terse"));
        assert_eq!(c1_turns[1].user, "Follow-up on c1");

        assert!(get_conversation_turns(&path, "   ")
            .unwrap_err()
            .is::<UsageError>());
        assert!(get_conversation_turns(&path, "missing")
            .unwrap_err()
            .is::<UsageError>());

        assert!(delete_conversation(&path, "   ")
            .await
            .unwrap_err()
            .is::<UsageError>());
        assert!(delete_conversation(&path, "missing")
            .await
            .unwrap_err()
            .is::<UsageError>());

        let (del_id, removed) = delete_conversation(&path, "c1").await.unwrap();
        assert_eq!(del_id, "c1");
        assert_eq!(removed, 2);
        let remaining = load_turns(&path).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].conversation_id, "c2");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }
}
