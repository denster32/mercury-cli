//! Local pre-write undo snapshots and opt-in dirty-git guard.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::{logs, ops};

/// Maximum number of undo snapshots retained per workspace directory.
pub const MAX_SNAPSHOTS_PER_WORKSPACE: usize = 20;

const SNAPSHOT_VERSION: u32 = 1;

/// Typed safety refusal errors emitted by undo and dirty-git checks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UndoError {
    #[error("no undo snapshot found for workspace {workspace}")]
    NoSnapshot { workspace: String },
    #[error("no undo snapshot found for workspace {workspace} (outside a git repository, undo snapshots are scoped to the exact working directory where the write ran)")]
    NoSnapshotNonGit { workspace: String },
    #[error("no undo snapshot found with id `{id}` for workspace {workspace}{non_git_hint}")]
    SnapshotNotFound {
        id: String,
        workspace: String,
        non_git_hint: String,
    },
    #[error("refusing to undo: {count} file(s) changed since mercury wrote them (re-run with --force to overwrite):\n  {details}")]
    Drift { count: usize, details: String },
    #[error("refusing to write: {count} target file(s) have uncommitted or untracked git changes (--require-clean-git):\n  {details}")]
    DirtyGit { count: usize, details: String },
}

impl UndoError {
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::NoSnapshot { .. }
            | Self::NoSnapshotNonGit { .. }
            | Self::SnapshotNotFound { .. } => "no_undo_snapshot",
            Self::Drift { .. } => "undo_drift",
            Self::DirtyGit { .. } => "dirty_git",
        }
    }
}

/// One file recorded in a pre-write undo snapshot.
///
/// `original` is `Some(text)` when the file existed before the write and `None`
/// when mercury created a brand-new file (so undo removes it).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoFileEntry {
    pub path: PathBuf,
    #[serde(default)]
    pub original: Option<String>,
    pub post_write_hash: String,
}

/// Persisted pre-write snapshot for a single `edit`, `fill`, `batch`, or `gen` write run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoSnapshot {
    pub version: u32,
    pub id: String,
    pub timestamp: String,
    pub workspace: String,
    pub command: String,
    pub files: Vec<UndoFileEntry>,
}

/// Summary metadata for one retained snapshot returned by [`list_snapshots`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UndoSnapshotSummary {
    pub id: String,
    pub timestamp: String,
    pub command: String,
    pub files: Vec<String>,
}

/// Result returned by [`list_snapshots`] for CLI and `--json` output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UndoListReport {
    pub ok: bool,
    pub workspace: String,
    pub snapshots: Vec<UndoSnapshotSummary>,
}

/// Unified revert diff for a single file in an undo preview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UndoFileDiff {
    pub path: String,
    pub diff: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub created: bool,
}

/// Result returned by [`restore_latest`] and [`restore_snapshot`] for CLI and `--json` output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UndoReport {
    pub ok: bool,
    pub dry_run: bool,
    pub snapshot_id: String,
    pub command: String,
    pub timestamp: String,
    pub restored: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diffs: Option<Vec<UndoFileDiff>>,
}

/// Summary of a git commit created by `--auto-commit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CommitReport {
    pub hash: String,
    pub message: String,
}

const MAX_COMMIT_SUBJECT_CHARS: usize = 72;

/// Build a deterministic git commit subject line capped at 72 characters.
pub fn build_commit_message(command: &str, detail: Option<&str>, written_count: usize) -> String {
    let summary = detail
        .and_then(|raw| raw.lines().map(str::trim).find(|line| !line.is_empty()))
        .map(str::to_string)
        .unwrap_or_else(|| {
            if written_count == 1 {
                "update 1 file".to_string()
            } else {
                format!("update {written_count} files")
            }
        });
    let full = format!("mercury {command}: {summary}");
    if full.chars().count() <= MAX_COMMIT_SUBJECT_CHARS {
        return full;
    }
    let truncated: String = full.chars().take(MAX_COMMIT_SUBJECT_CHARS - 3).collect();
    format!("{}...", truncated.trim_end())
}

/// Deterministic 128-bit FNV-1a hash formatted as `fnv1a128:<32-hex>`.
pub fn content_hash(bytes: &[u8]) -> String {
    const OFFSET_BASIS: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u128::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("fnv1a128:{hash:032x}")
}

fn workspace_hash(workspace_root: &Path) -> String {
    let raw = content_hash(workspace_root.to_string_lossy().as_bytes());
    raw.strip_prefix("fnv1a128:").unwrap_or(&raw).to_string()
}

/// Resolve the workspace root for `cwd`: the nearest enclosing git repository
/// root (supporting both `.git` directories and worktree `.git` files), or the
/// canonicalized `cwd` when outside a git repository.
pub fn resolve_workspace_root(cwd: &Path) -> PathBuf {
    let canonical = ops::normalize_target_path(cwd);
    for ancestor in canonical.ancestors() {
        if ancestor.join(".git").exists() {
            return ancestor.to_path_buf();
        }
    }
    canonical
}

fn workspace_undo_dir(state_undo_dir: &Path, workspace_root: &Path) -> PathBuf {
    state_undo_dir.join(workspace_hash(workspace_root))
}

/// Persist a pre-write undo snapshot atomically under `state_undo_dir` and
/// prune snapshots beyond [`MAX_SNAPSHOTS_PER_WORKSPACE`].
pub async fn save_snapshot(
    state_undo_dir: &Path,
    workspace_root: &Path,
    command: &str,
    files: Vec<UndoFileEntry>,
) -> Result<UndoSnapshot> {
    if files.is_empty() {
        bail!("cannot save an empty undo snapshot");
    }
    let dir = workspace_undo_dir(state_undo_dir, workspace_root);
    let epoch_ms = logs::now_epoch_ms();
    let timestamp = logs::format_utc_millis(epoch_ms);
    let suffix: u32 = rand::random();
    let id = format!("{:020}-{suffix:08x}", epoch_ms.max(0));
    let snapshot = UndoSnapshot {
        version: SNAPSHOT_VERSION,
        id: id.clone(),
        timestamp,
        workspace: workspace_root.display().to_string(),
        command: command.to_string(),
        files,
    };
    let body = serde_json::to_string_pretty(&snapshot).context("serializing undo snapshot")?;
    let path = dir.join(format!("{id}.json"));
    ops::write_atomic_private(&path, &body)
        .await
        .with_context(|| format!("writing undo snapshot {}", path.display()))?;
    let _ = prune_snapshots(&dir, MAX_SNAPSHOTS_PER_WORKSPACE).await;
    Ok(snapshot)
}

async fn list_snapshot_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut rd = match tokio::fs::read_dir(dir).await {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(e).with_context(|| format!("reading undo directory {}", dir.display()))
        }
    };
    let mut paths = Vec::new();
    while let Some(entry) = rd
        .next_entry()
        .await
        .with_context(|| format!("iterating undo directory {}", dir.display()))?
    {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

async fn prune_snapshots(dir: &Path, keep: usize) -> Result<()> {
    let files = list_snapshot_files(dir).await?;
    if files.len() <= keep {
        return Ok(());
    }
    let excess = files.len() - keep;
    for path in files.into_iter().take(excess) {
        let _ = tokio::fs::remove_file(&path).await;
    }
    Ok(())
}

/// Return true if `workspace_root` (or any ancestor) contains a `.git` entry.
pub fn is_git_workspace(workspace_root: &Path) -> bool {
    workspace_root
        .ancestors()
        .any(|ancestor| ancestor.join(".git").exists())
}

/// List all retained undo snapshots for `workspace_root` in reverse
/// chronological order (newest first).
pub async fn list_snapshots(
    state_undo_dir: &Path,
    workspace_root: &Path,
) -> Result<UndoListReport> {
    let dir = workspace_undo_dir(state_undo_dir, workspace_root);
    let files = list_snapshot_files(&dir).await?;
    let mut snapshots = Vec::with_capacity(files.len());
    for snapshot_path in files.into_iter().rev() {
        let raw = tokio::fs::read_to_string(&snapshot_path)
            .await
            .with_context(|| format!("reading undo snapshot {}", snapshot_path.display()))?;
        let snapshot: UndoSnapshot = serde_json::from_str(&raw)
            .with_context(|| format!("parsing undo snapshot {}", snapshot_path.display()))?;
        snapshots.push(UndoSnapshotSummary {
            id: snapshot.id,
            timestamp: snapshot.timestamp,
            command: snapshot.command,
            files: snapshot
                .files
                .into_iter()
                .map(|f| f.path.display().to_string())
                .collect(),
        });
    }
    Ok(UndoListReport {
        ok: true,
        workspace: workspace_root.display().to_string(),
        snapshots,
    })
}

/// Restore the most recent unconsumed undo snapshot for `workspace_root`.
///
/// Unless `force` is true, verifies every target file on disk still matches its
/// recorded `post_write_hash` (or is already in its pre-write state for
/// idempotent retry) before writing anything. When `dry_run` is true, validates
/// and returns the report without modifying files or consuming the snapshot.
pub async fn restore_latest(
    state_undo_dir: &Path,
    workspace_root: &Path,
    force: bool,
    dry_run: bool,
    concurrency: usize,
) -> Result<UndoReport> {
    restore_snapshot(
        state_undo_dir,
        workspace_root,
        None,
        force,
        dry_run,
        false,
        concurrency,
    )
    .await
}

/// Restore either a specific retained snapshot by `snapshot_id` or the most
/// recent snapshot when `snapshot_id` is `None`.
///
/// When `include_diffs` is true, attaches unified revert diffs to the returned
/// [`UndoReport`].
pub async fn restore_snapshot(
    state_undo_dir: &Path,
    workspace_root: &Path,
    snapshot_id: Option<&str>,
    force: bool,
    dry_run: bool,
    include_diffs: bool,
    concurrency: usize,
) -> Result<UndoReport> {
    restore_snapshot_with_writer(
        state_undo_dir,
        workspace_root,
        snapshot_id,
        force,
        dry_run,
        include_diffs,
        concurrency,
        |items, conc| Box::pin(ops::write_atomic_many(items, conc)),
    )
    .await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryAction {
    AlreadyRestored,
    WriteOriginal,
    RemoveCreated,
}

#[allow(clippy::too_many_arguments)]
async fn restore_snapshot_with_writer<W>(
    state_undo_dir: &Path,
    workspace_root: &Path,
    snapshot_id: Option<&str>,
    force: bool,
    dry_run: bool,
    include_diffs: bool,
    concurrency: usize,
    writer: W,
) -> Result<UndoReport>
where
    W: for<'a> FnOnce(
        &'a [(&'a Path, &'a str)],
        usize,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Vec<Result<()>>> + Send + 'a>,
    >,
{
    let dir = workspace_undo_dir(state_undo_dir, workspace_root);
    let files = list_snapshot_files(&dir).await?;
    let is_git = is_git_workspace(workspace_root);
    let snapshot_path = match snapshot_id {
        Some(target_id) => {
            let found = files
                .iter()
                .find(|p| p.file_stem().and_then(|s| s.to_str()) == Some(target_id))
                .cloned();
            match found {
                Some(path) => path,
                None => {
                    let non_git_hint = if is_git {
                        String::new()
                    } else {
                        " (outside a git repository, undo snapshots are scoped to the exact working directory where the write ran)".to_string()
                    };
                    return Err(UndoError::SnapshotNotFound {
                        id: target_id.to_string(),
                        workspace: workspace_root.display().to_string(),
                        non_git_hint,
                    }
                    .into());
                }
            }
        }
        None => match files.last().cloned() {
            Some(path) => path,
            None => {
                let workspace = workspace_root.display().to_string();
                let err = if is_git {
                    UndoError::NoSnapshot { workspace }
                } else {
                    UndoError::NoSnapshotNonGit { workspace }
                };
                return Err(err.into());
            }
        },
    };

    let raw = tokio::fs::read_to_string(&snapshot_path)
        .await
        .with_context(|| format!("reading undo snapshot {}", snapshot_path.display()))?;
    let snapshot: UndoSnapshot = serde_json::from_str(&raw)
        .with_context(|| format!("parsing undo snapshot {}", snapshot_path.display()))?;

    let mut actions = Vec::with_capacity(snapshot.files.len());
    let mut drifted = Vec::new();
    let mut diffs = if include_diffs {
        Some(Vec::with_capacity(snapshot.files.len()))
    } else {
        None
    };

    for entry in &snapshot.files {
        let disk = tokio::fs::read(&entry.path).await;
        let action = match entry.original.as_deref() {
            None => match &disk {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => EntryAction::AlreadyRestored,
                Ok(bytes) => {
                    if !force && content_hash(bytes) != entry.post_write_hash {
                        drifted.push(format!("{} (modified)", entry.path.display()));
                    }
                    EntryAction::RemoveCreated
                }
                Err(e) => {
                    if !force {
                        drifted.push(format!("{} ({e})", entry.path.display()));
                    }
                    EntryAction::RemoveCreated
                }
            },
            Some(orig) => match &disk {
                Ok(bytes) => {
                    if bytes.as_slice() == orig.as_bytes() {
                        EntryAction::AlreadyRestored
                    } else {
                        if !force && content_hash(bytes) != entry.post_write_hash {
                            drifted.push(format!("{} (modified)", entry.path.display()));
                        }
                        EntryAction::WriteOriginal
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if !force {
                        drifted.push(format!("{} (missing)", entry.path.display()));
                    }
                    EntryAction::WriteOriginal
                }
                Err(e) => {
                    if !force {
                        drifted.push(format!("{} ({e})", entry.path.display()));
                    }
                    EntryAction::WriteOriginal
                }
            },
        };
        actions.push(action);

        if let Some(ref mut diff_list) = diffs {
            let current = match &disk {
                Ok(bytes) => String::from_utf8_lossy(bytes).into_owned(),
                Err(_) => String::new(),
            };
            let target = entry.original.as_deref().unwrap_or("");
            let path_str = entry.path.display().to_string();
            let diff = crate::tasks::unified_diff(&path_str, &current, target);
            diff_list.push(UndoFileDiff {
                path: path_str,
                diff,
                created: entry.original.is_none(),
            });
        }
    }

    if !drifted.is_empty() {
        return Err(UndoError::Drift {
            count: drifted.len(),
            details: drifted.join("\n  "),
        }
        .into());
    }

    let mut restored = Vec::new();
    let mut removed = Vec::new();
    for entry in &snapshot.files {
        let display = entry.path.display().to_string();
        if entry.original.is_some() {
            restored.push(display);
        } else {
            removed.push(display);
        }
    }

    if !dry_run {
        let mut errors = Vec::new();
        let write_entries: Vec<&UndoFileEntry> = snapshot
            .files
            .iter()
            .zip(actions.iter())
            .filter_map(|(entry, action)| {
                matches!(action, EntryAction::WriteOriginal).then_some(entry)
            })
            .collect();
        if !write_entries.is_empty() {
            let items: Vec<(&Path, &str)> = write_entries
                .iter()
                .filter_map(|f| f.original.as_deref().map(|orig| (f.path.as_path(), orig)))
                .collect();
            let results = writer(&items, concurrency).await;
            for (entry, res) in write_entries.iter().zip(results) {
                if let Err(e) = res {
                    errors.push(format!("{}: {e:#}", entry.path.display()));
                }
            }
        }
        for (entry, action) in snapshot.files.iter().zip(actions.iter()) {
            if matches!(action, EntryAction::RemoveCreated) {
                match tokio::fs::remove_file(&entry.path).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        errors.push(format!("{}: {e:#}", entry.path.display()));
                    }
                }
            }
        }
        if !errors.is_empty() {
            bail!(
                "undo failed for {} file(s) (snapshot preserved for retry):\n  {}",
                errors.len(),
                errors.join("\n  ")
            );
        }
        tokio::fs::remove_file(&snapshot_path)
            .await
            .with_context(|| format!("consuming undo snapshot {}", snapshot_path.display()))?;
    }

    Ok(UndoReport {
        ok: true,
        dry_run,
        snapshot_id: snapshot.id,
        command: snapshot.command,
        timestamp: snapshot.timestamp,
        restored,
        removed,
        diffs,
    })
}

/// Verify via `git status --porcelain -- <targets>` that none of `targets` have
/// uncommitted or untracked git changes.
pub async fn check_clean_git(targets: &[PathBuf]) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let output = Command::new("git")
        .arg("status")
        .arg("--porcelain")
        .arg("--")
        .args(targets)
        .stdin(Stdio::null())
        .output()
        .await
        .context("--require-clean-git failed to run `git status`")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if stderr.is_empty() {
            bail!(
                "--require-clean-git failed: `git status` exited with {}",
                output.status
            );
        }
        bail!("--require-clean-git failed: {stderr}");
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let dirty: Vec<String> = stdout
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let path = line.get(3..).unwrap_or(line).trim();
            path.trim_matches('"').to_string()
        })
        .collect();

    if !dirty.is_empty() {
        return Err(UndoError::DirtyGit {
            count: dirty.len(),
            details: dirty.join("\n  "),
        }
        .into());
    }

    Ok(())
}

fn git_output_detail(output: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !stderr.is_empty() {
        return stderr;
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if !stdout.is_empty() {
        return stdout;
    }
    format!("exited with {}", output.status)
}

async fn auto_commit_files_in(
    cwd: Option<&Path>,
    paths: &[PathBuf],
    message: &str,
) -> Result<CommitReport> {
    if paths.is_empty() {
        bail!("auto-commit failed: no written files to commit");
    }

    let mut add_cmd = Command::new("git");
    if let Some(dir) = cwd {
        add_cmd.current_dir(dir);
    }
    let add_out = add_cmd
        .arg("add")
        .arg("--")
        .args(paths)
        .stdin(Stdio::null())
        .output()
        .await
        .context("auto-commit failed to run `git add`")?;
    if !add_out.status.success() {
        bail!(
            "auto-commit failed (`git add`): {}",
            git_output_detail(&add_out)
        );
    }

    let mut commit_cmd = Command::new("git");
    if let Some(dir) = cwd {
        commit_cmd.current_dir(dir);
    }
    let commit_out = commit_cmd
        .arg("commit")
        .arg("--only")
        .arg("-m")
        .arg(message)
        .arg("--")
        .args(paths)
        .stdin(Stdio::null())
        .output()
        .await
        .context("auto-commit failed to run `git commit`")?;
    if !commit_out.status.success() {
        bail!(
            "auto-commit failed (`git commit`): {}",
            git_output_detail(&commit_out)
        );
    }

    let mut rev_cmd = Command::new("git");
    if let Some(dir) = cwd {
        rev_cmd.current_dir(dir);
    }
    let rev_out = rev_cmd
        .args(["rev-parse", "HEAD"])
        .stdin(Stdio::null())
        .output()
        .await
        .context("auto-commit failed to run `git rev-parse HEAD`")?;
    if !rev_out.status.success() {
        bail!(
            "auto-commit failed (`git rev-parse HEAD`): {}",
            git_output_detail(&rev_out)
        );
    }
    let hash = String::from_utf8_lossy(&rev_out.stdout).trim().to_string();
    Ok(CommitReport {
        hash,
        message: message.to_string(),
    })
}

/// Stage and commit only the exact `paths` written by Mercury, leaving
/// unrelated staged and unstaged changes untouched.
pub async fn auto_commit_files(paths: &[PathBuf], message: &str) -> Result<CommitReport> {
    auto_commit_files_in(None, paths, message).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_hash_is_deterministic_and_sensitive() {
        let h1 = content_hash(b"hello world");
        let h2 = content_hash(b"hello world");
        let h3 = content_hash(b"hello world!");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert!(h1.starts_with("fnv1a128:"));
        assert_eq!(h1.len(), "fnv1a128:".len() + 32);
    }

    #[test]
    fn resolve_workspace_root_prefers_git_root_and_falls_back_to_cwd() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("a").join("b");
        std::fs::create_dir_all(&nested).unwrap();

        let outside = resolve_workspace_root(&nested);
        assert_eq!(outside, ops::normalize_target_path(&nested));

        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        let inside = resolve_workspace_root(&nested);
        assert_eq!(inside, ops::normalize_target_path(dir.path()));
    }

    #[tokio::test]
    async fn save_restore_drift_force_dry_run_and_pruning() {
        let state_dir = tempfile::tempdir().unwrap();
        let work_dir = tempfile::tempdir().unwrap();
        let file = ops::normalize_target_path(&work_dir.path().join("demo.rs"));
        std::fs::write(&file, "fn after() {}\n").unwrap();

        let snap = save_snapshot(
            state_dir.path(),
            work_dir.path(),
            "edit",
            vec![UndoFileEntry {
                path: file.clone(),
                original: Some("fn before() {}\n".to_string()),
                post_write_hash: content_hash(b"fn after() {}\n"),
            }],
        )
        .await
        .unwrap();
        assert_eq!(snap.command, "edit");

        // Dry-run does not modify disk or consume the snapshot.
        let dry = restore_latest(state_dir.path(), work_dir.path(), false, true, 4)
            .await
            .unwrap();
        assert!(dry.dry_run);
        assert_eq!(dry.restored, vec![file.display().to_string()]);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "fn after() {}\n");

        // Manual modification triggers drift refusal without --force.
        std::fs::write(&file, "fn manual() {}\n").unwrap();
        let err = restore_latest(state_dir.path(), work_dir.path(), false, false, 4)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("changed since mercury wrote them"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "fn manual() {}\n");

        // --force overrides drift and consumes the snapshot.
        let forced = restore_latest(state_dir.path(), work_dir.path(), true, false, 4)
            .await
            .unwrap();
        assert!(!forced.dry_run);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "fn before() {}\n");

        // Second undo fails because the snapshot was consumed.
        let none = restore_latest(state_dir.path(), work_dir.path(), false, false, 4)
            .await
            .unwrap_err();
        assert!(none.to_string().contains("no undo snapshot found"));
        // Outside a git repository, error explains exact working directory scoping.
        assert!(none.to_string().contains("exact working directory"));

        // Pruning keeps at most MAX_SNAPSHOTS_PER_WORKSPACE entries.
        for i in 0..(MAX_SNAPSHOTS_PER_WORKSPACE + 5) {
            save_snapshot(
                state_dir.path(),
                work_dir.path(),
                "edit",
                vec![UndoFileEntry {
                    path: file.clone(),
                    original: Some(format!("v{i}\n")),
                    post_write_hash: content_hash(b"fn before() {}\n"),
                }],
            )
            .await
            .unwrap();
        }
        let ws_dir = workspace_undo_dir(state_dir.path(), work_dir.path());
        let remaining = list_snapshot_files(&ws_dir).await.unwrap();
        assert_eq!(remaining.len(), MAX_SNAPSHOTS_PER_WORKSPACE);
    }

    #[test]
    fn build_commit_message_formats_and_caps_at_72_chars() {
        assert_eq!(
            build_commit_message("edit", Some("  rename foo to bar\nsecond line"), 1),
            "mercury edit: rename foo to bar"
        );
        assert_eq!(
            build_commit_message("fill", Some("\n\n  validate input  \n"), 2),
            "mercury fill: validate input"
        );
        assert_eq!(
            build_commit_message("fill", None, 1),
            "mercury fill: update 1 file"
        );
        assert_eq!(
            build_commit_message("batch", Some("   "), 3),
            "mercury batch: update 3 files"
        );
        let long = "a".repeat(100);
        let capped = build_commit_message("edit", Some(&long), 1);
        assert!(capped.chars().count() <= 72);
        assert!(capped.ends_with("..."));
    }

    #[tokio::test]
    async fn auto_commit_files_commits_only_targets_and_preserves_unrelated_changes() {
        let dir = tempfile::tempdir().unwrap();
        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .current_dir(dir.path())
                .args(args)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test User"]);
        run_git(&["config", "user.email", "test@example.com"]);
        std::fs::write(dir.path().join("a.rs"), "fn a() -> i32 { 1 }\n").unwrap();
        std::fs::write(dir.path().join("staged.rs"), "fn s() -> i32 { 1 }\n").unwrap();
        std::fs::write(dir.path().join("unstaged.rs"), "fn u() -> i32 { 1 }\n").unwrap();
        run_git(&["add", "a.rs", "staged.rs", "unstaged.rs"]);
        run_git(&["commit", "-q", "-m", "init"]);

        std::fs::write(dir.path().join("staged.rs"), "fn s() -> i32 { 2 }\n").unwrap();
        run_git(&["add", "staged.rs"]);
        std::fs::write(dir.path().join("unstaged.rs"), "fn u() -> i32 { 2 }\n").unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn a() -> i32 { 2 }\n").unwrap();

        let report = auto_commit_files_in(
            Some(dir.path()),
            &[PathBuf::from("a.rs")],
            "mercury edit: return 2",
        )
        .await
        .unwrap();
        assert_eq!(report.message, "mercury edit: return 2");
        assert_eq!(report.hash.len(), 40);

        let show = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(["show", "--name-only", "--format=%s", "HEAD"])
            .output()
            .unwrap();
        let show_str = String::from_utf8_lossy(&show.stdout);
        assert!(show_str.contains("mercury edit: return 2"));
        assert!(show_str.contains("a.rs"));
        assert!(!show_str.contains("staged.rs"));
        assert!(!show_str.contains("unstaged.rs"));

        let status = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(["status", "--porcelain"])
            .output()
            .unwrap();
        let status_str = String::from_utf8_lossy(&status.stdout);
        assert!(status_str.contains("M  staged.rs"), "status: {status_str}");
        assert!(
            status_str.contains(" M unstaged.rs"),
            "status: {status_str}"
        );
        assert!(!status_str.contains("a.rs"), "status: {status_str}");

        // Outside a git repo returns an actionable error.
        let non_git = tempfile::tempdir().unwrap();
        std::fs::write(non_git.path().join("x.rs"), "fn x() {}\n").unwrap();
        let err = auto_commit_files_in(Some(non_git.path()), &[PathBuf::from("x.rs")], "msg")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("auto-commit failed"));
    }

    #[tokio::test]
    async fn list_snapshots_returns_reverse_chronological_and_restore_by_id_targets_specific() {
        let state_dir = tempfile::tempdir().unwrap();
        let work_dir = tempfile::tempdir().unwrap();
        let a = ops::normalize_target_path(&work_dir.path().join("a.rs"));
        let b = ops::normalize_target_path(&work_dir.path().join("b.rs"));
        std::fs::write(&a, "a_after\n").unwrap();
        std::fs::write(&b, "b_after\n").unwrap();

        let snap1 = save_snapshot(
            state_dir.path(),
            work_dir.path(),
            "edit",
            vec![UndoFileEntry {
                path: a.clone(),
                original: Some("a_before\n".into()),
                post_write_hash: content_hash(b"a_after\n"),
            }],
        )
        .await
        .unwrap();
        // Ensure distinct millisecond timestamp ordering.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let snap2 = save_snapshot(
            state_dir.path(),
            work_dir.path(),
            "fill",
            vec![UndoFileEntry {
                path: b.clone(),
                original: Some("b_before\n".into()),
                post_write_hash: content_hash(b"b_after\n"),
            }],
        )
        .await
        .unwrap();

        let listed = list_snapshots(state_dir.path(), work_dir.path())
            .await
            .unwrap();
        assert!(listed.ok);
        assert_eq!(listed.snapshots.len(), 2);
        assert_eq!(listed.snapshots[0].id, snap2.id);
        assert_eq!(listed.snapshots[0].command, "fill");
        assert_eq!(listed.snapshots[1].id, snap1.id);
        assert_eq!(listed.snapshots[1].command, "edit");

        // Restore older snapshot by ID; newer snapshot remains intact.
        let report = restore_snapshot(
            state_dir.path(),
            work_dir.path(),
            Some(&snap1.id),
            false,
            false,
            false,
            4,
        )
        .await
        .unwrap();
        assert_eq!(report.snapshot_id, snap1.id);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "a_before\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b_after\n");

        let remaining = list_snapshots(state_dir.path(), work_dir.path())
            .await
            .unwrap();
        assert_eq!(remaining.snapshots.len(), 1);
        assert_eq!(remaining.snapshots[0].id, snap2.id);

        // Unknown ID returns no_undo_snapshot error.
        let err = restore_snapshot(
            state_dir.path(),
            work_dir.path(),
            Some("nonexistent-id"),
            false,
            false,
            false,
            4,
        )
        .await
        .unwrap_err();
        let ue = err
            .chain()
            .find_map(|c| c.downcast_ref::<UndoError>())
            .unwrap();
        assert_eq!(ue.error_code(), "no_undo_snapshot");
    }

    #[tokio::test]
    async fn partial_multi_file_failure_retry_succeeds_without_force_and_skips_restored() {
        let state_dir = tempfile::tempdir().unwrap();
        let work_dir = tempfile::tempdir().unwrap();
        let a = ops::normalize_target_path(&work_dir.path().join("a.rs"));
        let b = ops::normalize_target_path(&work_dir.path().join("b.rs"));
        std::fs::write(&a, "a_new\n").unwrap();
        std::fs::write(&b, "b_new\n").unwrap();

        save_snapshot(
            state_dir.path(),
            work_dir.path(),
            "edit",
            vec![
                UndoFileEntry {
                    path: a.clone(),
                    original: Some("a_orig\n".into()),
                    post_write_hash: content_hash(b"a_new\n"),
                },
                UndoFileEntry {
                    path: b.clone(),
                    original: Some("b_orig\n".into()),
                    post_write_hash: content_hash(b"b_new\n"),
                },
            ],
        )
        .await
        .unwrap();

        // Simulate partial failure: file `a` is written, file `b` fails.
        let err = restore_snapshot_with_writer(
            state_dir.path(),
            work_dir.path(),
            None,
            false,
            false,
            false,
            4,
            |items, _| {
                let owned: Vec<(PathBuf, String)> = items
                    .iter()
                    .map(|(p, c)| (p.to_path_buf(), (*c).to_string()))
                    .collect();
                Box::pin(async move {
                    let mut out = Vec::with_capacity(owned.len());
                    for (idx, (p, c)) in owned.into_iter().enumerate() {
                        if idx == 0 {
                            out.push(ops::write_atomic(&p, &c).await);
                        } else {
                            out.push(Err(anyhow::anyhow!("simulated permission denied")));
                        }
                    }
                    out
                })
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("snapshot preserved for retry"));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "a_orig\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b_new\n");

        // Retry without `--force`: `a` is already restored and must NOT be rewritten; `b` is restored.
        let rewritten = std::sync::Arc::new(std::sync::Mutex::new(Vec::<PathBuf>::new()));
        let rewritten_clone = std::sync::Arc::clone(&rewritten);
        let retry = restore_snapshot_with_writer(
            state_dir.path(),
            work_dir.path(),
            None,
            false,
            false,
            false,
            4,
            move |items, conc| {
                {
                    let mut guard = rewritten_clone.lock().unwrap();
                    for (p, _) in items {
                        guard.push(p.to_path_buf());
                    }
                }
                Box::pin(ops::write_atomic_many(items, conc))
            },
        )
        .await
        .unwrap();
        assert!(retry.ok);
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "a_orig\n");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "b_orig\n");
        assert_eq!(*rewritten.lock().unwrap(), vec![b.clone()]);

        // Snapshot is now consumed.
        let remaining = list_snapshots(state_dir.path(), work_dir.path())
            .await
            .unwrap();
        assert!(remaining.snapshots.is_empty());
    }

    #[tokio::test]
    async fn v1_snapshot_deserializes_and_restores_without_regression() {
        let state_dir = tempfile::tempdir().unwrap();
        let work_dir = tempfile::tempdir().unwrap();
        let file = ops::normalize_target_path(&work_dir.path().join("legacy.rs"));
        std::fs::write(&file, "fn after_v1() {}\n").unwrap();

        let ws_dir = workspace_undo_dir(state_dir.path(), work_dir.path());
        std::fs::create_dir_all(&ws_dir).unwrap();
        let v1_json = serde_json::json!({
            "version": 1,
            "id": "00000000000000000001-deadbeef",
            "timestamp": "2026-01-01T00:00:00.000Z",
            "workspace": work_dir.path().display().to_string(),
            "command": "edit",
            "files": [{
                "path": file,
                "original": "fn before_v1() {}\n",
                "post_write_hash": content_hash(b"fn after_v1() {}\n"),
            }]
        });
        std::fs::write(
            ws_dir.join("00000000000000000001-deadbeef.json"),
            serde_json::to_string_pretty(&v1_json).unwrap(),
        )
        .unwrap();

        let report = restore_latest(state_dir.path(), work_dir.path(), false, false, 4)
            .await
            .unwrap();
        assert_eq!(report.restored, vec![file.display().to_string()]);
        assert!(report.removed.is_empty());
        let serialized = serde_json::to_value(&report).unwrap();
        assert!(
            serialized.get("removed").is_none(),
            "empty removed array must be omitted from JSON: {serialized}"
        );
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "fn before_v1() {}\n"
        );
    }

    #[tokio::test]
    async fn create_file_snapshot_removes_file_and_preserves_parent_dir() {
        let state_dir = tempfile::tempdir().unwrap();
        let work_dir = tempfile::tempdir().unwrap();
        let nested_dir = work_dir.path().join("nested");
        std::fs::create_dir_all(&nested_dir).unwrap();
        let file = ops::normalize_target_path(&nested_dir.join("generated.txt"));
        std::fs::write(&file, "generated content\n").unwrap();

        let snap = save_snapshot(
            state_dir.path(),
            work_dir.path(),
            "gen",
            vec![UndoFileEntry {
                path: file.clone(),
                original: None,
                post_write_hash: content_hash(b"generated content\n"),
            }],
        )
        .await
        .unwrap();
        assert_eq!(snap.command, "gen");

        // Preview diff shows removal of created file content without deleting it.
        let preview = restore_snapshot(
            state_dir.path(),
            work_dir.path(),
            None,
            false,
            true,
            true,
            4,
        )
        .await
        .unwrap();
        assert!(preview.restored.is_empty());
        assert_eq!(preview.removed, vec![file.display().to_string()]);
        let diffs = preview.diffs.unwrap();
        assert_eq!(diffs.len(), 1);
        assert!(diffs[0].created);
        assert!(diffs[0].diff.contains("-generated content"));
        assert!(file.exists());

        // Drift detection refuses removal if the created file changed after gen.
        std::fs::write(&file, "edited by user\n").unwrap();
        let drift = restore_latest(state_dir.path(), work_dir.path(), false, false, 4)
            .await
            .unwrap_err();
        let undo_err = drift.downcast_ref::<UndoError>().expect("UndoError::Drift");
        assert_eq!(undo_err.error_code(), "undo_drift");
        assert!(file.exists());

        // --force removes the file while preserving its parent directory.
        let forced = restore_latest(state_dir.path(), work_dir.path(), true, false, 4)
            .await
            .unwrap();
        assert!(forced.restored.is_empty());
        assert_eq!(forced.removed, vec![file.display().to_string()]);
        assert!(!file.exists());
        assert!(nested_dir.is_dir());
    }
}
