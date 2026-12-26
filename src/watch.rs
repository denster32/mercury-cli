//! Stateless polling watch loop state machine for `mercury fill --watch`.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{bail, Result};

use crate::ops::{self, RunReport};

pub const DEFAULT_INTERVAL_MS: u64 = 400;
pub const MIN_INTERVAL_MS: u64 = 100;
pub const MAX_WATCH_FILE_BYTES: u64 = 1024 * 1024;

type FileStamp = (Option<SystemTime>, u64);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriggeredFile {
    pub path: PathBuf,
    pub hash: u64,
}

/// Returns true for editor swap/backup/temp files and Mercury's own atomic temp files.
pub fn is_editor_temp_name(name: &OsStr) -> bool {
    let s = name.to_string_lossy();
    s.ends_with(".swp") || s.ends_with('~') || s.ends_with(".tmp") || s.contains(".mercury-tmp.")
}

pub fn content_hash(content: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    content.len().hash(&mut hasher);
    content.hash(&mut hasher);
    hasher.finish()
}

fn file_stamp_from_meta(meta: &std::fs::Metadata) -> Option<FileStamp> {
    (meta.is_file() && meta.len() <= MAX_WATCH_FILE_BYTES)
        .then(|| (meta.modified().ok(), meta.len()))
}

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    file_stamp_from_meta(&meta)
}

fn read_utf8_if_text(path: &Path) -> Option<String> {
    let ops::TextPrefixOutcome::Text { file, mut buf } = ops::open_and_sniff_text_prefix(path)
    else {
        return None;
    };
    let rem = (MAX_WATCH_FILE_BYTES as usize).saturating_sub(buf.len()) + 1;
    file.take(rem as u64).read_to_end(&mut buf).ok()?;
    if buf.len() as u64 > MAX_WATCH_FILE_BYTES || buf.contains(&0) {
        return None;
    }
    String::from_utf8(buf).ok()
}

enum WatchTarget {
    File(PathBuf),
    Dir(PathBuf),
    Glob { root: PathBuf, plan: ops::GlobPlan },
}

fn scan_watched_paths(
    targets: &[WatchTarget],
    options: &ops::ContextOptions,
) -> HashMap<PathBuf, FileStamp> {
    scan_watched_paths_with(targets, options, ops::normalize_target_path)
}

fn scan_watched_paths_with<F>(
    targets: &[WatchTarget],
    options: &ops::ContextOptions,
    mut canonicalize_root: F,
) -> HashMap<PathBuf, FileStamp>
where
    F: FnMut(&Path) -> PathBuf,
{
    let mut out = HashMap::new();
    let mut seen_canon = HashSet::new();
    for target in targets {
        match target {
            WatchTarget::File(path) => {
                if path.is_file() && !path.file_name().is_some_and(is_editor_temp_name) {
                    if let Some(stamp) = file_stamp(path) {
                        if seen_canon.insert(canonicalize_root(path)) {
                            out.insert(path.to_path_buf(), stamp);
                        }
                    }
                }
            }
            WatchTarget::Dir(root) => {
                scan_dir_target(
                    root,
                    None,
                    options.include_ignored,
                    options,
                    &mut canonicalize_root,
                    &mut seen_canon,
                    &mut out,
                );
            }
            WatchTarget::Glob { root, plan } => {
                let allow_hidden = plan.allow_hidden() || options.include_ignored;
                scan_dir_target(
                    root,
                    Some(plan),
                    allow_hidden,
                    options,
                    &mut canonicalize_root,
                    &mut seen_canon,
                    &mut out,
                );
            }
        }
    }
    out
}

fn scan_dir_target<F>(
    root: &Path,
    plan: Option<&ops::GlobPlan>,
    allow_hidden: bool,
    options: &ops::ContextOptions,
    canonicalize_root: &mut F,
    seen_canon: &mut HashSet<PathBuf>,
    out: &mut HashMap<PathBuf, FileStamp>,
) where
    F: FnMut(&Path) -> PathBuf,
{
    if !root.is_dir() {
        return;
    }
    let canon_root = canonicalize_root(root);
    let Ok(builder) = ops::build_context_walker_with_options(root, plan, allow_hidden, options)
    else {
        return;
    };
    for entry in builder.build().flatten() {
        if entry.depth() == 0 {
            continue;
        }
        if ops::match_walk_entry(&entry, root, plan).is_none() {
            continue;
        }
        if is_editor_temp_name(entry.file_name()) {
            continue;
        }
        let stamp = if entry.file_type().is_some_and(|ft| ft.is_symlink()) {
            file_stamp(entry.path())
        } else {
            entry
                .metadata()
                .ok()
                .as_ref()
                .and_then(file_stamp_from_meta)
        };
        let Some(stamp) = stamp else {
            continue;
        };
        let path = entry.path();
        let canon = match path.strip_prefix(root) {
            Ok(rel) => canon_root.join(rel),
            Err(_) => canonicalize_root(path),
        };
        if seen_canon.insert(canon) {
            out.insert(path.to_path_buf(), stamp);
        }
    }
}

pub struct WatchState {
    targets: Vec<WatchTarget>,
    options: ops::ContextOptions,
    marker: String,
    seen: HashMap<PathBuf, FileStamp>,
    pending: HashMap<PathBuf, u64>,
    suppressed: HashMap<PathBuf, u64>,
}

impl WatchState {
    pub fn new(roots: Vec<PathBuf>, include_ignored: bool, marker: String) -> Result<Self> {
        Self::with_options(
            roots,
            ops::ContextOptions {
                include_ignored,
                ..Default::default()
            },
            marker,
        )
    }

    pub fn with_options(
        roots: Vec<PathBuf>,
        options: ops::ContextOptions,
        marker: String,
    ) -> Result<Self> {
        ops::validate_walk_filters(&options.exclude, options.ignore_file.as_deref())?;
        let mut targets = Vec::with_capacity(roots.len());
        for root in roots {
            let meta = std::fs::metadata(&root).ok();
            if meta.as_ref().is_some_and(|m| m.is_file()) {
                targets.push(WatchTarget::File(root));
            } else if meta.as_ref().is_some_and(|m| m.is_dir()) {
                targets.push(WatchTarget::Dir(root));
            } else if ops::has_glob_meta(&root.to_string_lossy()) {
                let (base_dir, _synthesized_dot, rel_glob) = ops::split_glob_path(&root);
                let plan = ops::GlobPlan::compile_with_dot_wildcards(
                    &rel_glob,
                    &root,
                    options.include_ignored,
                    "watch",
                )?;
                if !base_dir.exists() {
                    bail!("watch path does not exist: {}", base_dir.display());
                }
                if !base_dir.is_dir() {
                    bail!("watch glob base is not a directory: {}", base_dir.display());
                }
                targets.push(WatchTarget::Glob {
                    root: base_dir,
                    plan,
                });
            } else {
                bail!("watch path does not exist: {}", root.display());
            }
        }
        let seen = scan_watched_paths(&targets, &options);
        Ok(Self {
            targets,
            options,
            marker,
            seen,
            pending: HashMap::new(),
            suppressed: HashMap::new(),
        })
    }

    pub fn tracked_count(&self) -> usize {
        self.seen.len()
    }

    /// Poll watched paths once. Changes enter `pending` and are dispatched after
    /// one quiet poll cycle (debounce). Files without `marker` are skipped silently.
    pub fn poll(&mut self) -> Vec<TriggeredFile> {
        let current = scan_watched_paths(&self.targets, &self.options);
        self.seen.retain(|p, _| current.contains_key(p));
        self.pending.retain(|p, _| current.contains_key(p));
        self.suppressed.retain(|p, _| current.contains_key(p));

        let mut ready = Vec::new();
        for (path, stamp) in current {
            if self.seen.get(&path) == Some(&stamp) {
                if let Some(hash) = self.pending.remove(&path) {
                    ready.push(TriggeredFile { path, hash });
                }
                continue;
            }
            self.seen.insert(path.clone(), stamp);
            let Some(content) = read_utf8_if_text(&path) else {
                self.pending.remove(&path);
                continue;
            };
            let hash = content_hash(&content);
            if self.suppressed.get(&path) == Some(&hash) {
                self.pending.remove(&path);
                continue;
            }
            self.suppressed.remove(&path);
            if content.contains(&self.marker) {
                self.pending.insert(path, hash);
            } else {
                self.pending.remove(&path);
            }
        }
        ready.sort_by(|a, b| a.path.cmp(&b.path));
        ready
    }

    /// Record post-run metadata and content hashes to suppress self-triggers on
    /// writes/reverts and repeat failures on unchanged invalid-marker files.
    pub fn record_report(&mut self, triggered: &[TriggeredFile], report: &RunReport) {
        for (trig, rep) in triggered.iter().zip(report.files.iter()) {
            if rep.written || rep.reverted {
                if let Some(stamp) = file_stamp(&trig.path) {
                    self.seen.insert(trig.path.clone(), stamp);
                }
            }
            let hash = if rep.written && !rep.reverted {
                rep.new_content
                    .as_deref()
                    .map(content_hash)
                    .or_else(|| read_utf8_if_text(&trig.path).map(|s| content_hash(&s)))
            } else if rep.reverted || !rep.ok {
                Some(trig.hash)
            } else {
                None
            };
            if let Some(h) = hash {
                self.suppressed.insert(trig.path.clone(), h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::FileReport;
    use crate::provider::Usage;

    fn dummy_report(
        path: &Path,
        ok: bool,
        written: bool,
        reverted: bool,
        new_content: Option<&str>,
    ) -> RunReport {
        RunReport {
            ok,
            dry_run: false,
            files: vec![FileReport {
                path: path.display().to_string(),
                ok,
                changed: written,
                written,
                reverted,
                diff: String::new(),
                error: (!ok).then(|| "invalid marker".to_string()),
                error_info: None,
                meta: None,
                dry_run: None,
                new_content: new_content.map(str::to_string),
                original: None,
            }],
            verify: None,
            commit: None,
            error: None,
            usage: Usage::default(),
            wall_ms: 1,
            undo_saved: false,
        }
    }

    #[test]
    fn editor_temp_name_filtering() {
        assert!(is_editor_temp_name(OsStr::new("foo.rs.swp")));
        assert!(is_editor_temp_name(OsStr::new("foo.rs~")));
        assert!(is_editor_temp_name(OsStr::new("draft.tmp")));
        assert!(is_editor_temp_name(OsStr::new(".mercury-tmp.123")));
        assert!(is_editor_temp_name(OsStr::new(
            ".foo.rs.mercury-tmp.1234.0011223344556677"
        )));
        assert!(!is_editor_temp_name(OsStr::new("main.rs")));
        assert!(!is_editor_temp_name(OsStr::new("template.txt")));
    }

    #[test]
    fn poll_detects_new_file_after_one_quiet_cycle_and_skips_no_marker() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = WatchState::new(
            vec![dir.path().to_path_buf()],
            false,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();

        // File without marker is ignored silently.
        std::fs::write(dir.path().join("plain.rs"), "fn main() {}\n").unwrap();
        assert!(state.poll().is_empty());
        assert!(state.poll().is_empty());

        // File with marker enters pending on first poll, triggers on next quiet poll.
        let target = dir.path().join("hole.rs");
        std::fs::write(&target, "fn f() {\n    // MERCURY:FILL return 1\n}\n").unwrap();
        assert!(state.poll().is_empty(), "first poll should debounce");
        let ready = state.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, target);
        // Subsequent quiet polls should not re-trigger.
        assert!(state.poll().is_empty());
    }

    #[test]
    fn debounce_resets_on_consecutive_saves() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = WatchState::new(
            vec![dir.path().to_path_buf()],
            false,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();

        let target = dir.path().join("edit.rs");
        std::fs::write(&target, "// MERCURY:FILL v1\n").unwrap();
        assert!(state.poll().is_empty());

        // Save again with different size before quiet cycle finishes -> resets debounce.
        std::fs::write(&target, "// MERCURY:FILL version two longer\n").unwrap();
        assert!(
            state.poll().is_empty(),
            "consecutive save must reset debounce"
        );

        let ready = state.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, target);
        assert_eq!(
            ready[0].hash,
            content_hash("// MERCURY:FILL version two longer\n")
        );
    }

    #[test]
    fn ignores_gitignore_binary_temp_and_oversized_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".gitignore"), "ignored.rs\n").unwrap();
        let mut state = WatchState::new(
            vec![dir.path().to_path_buf()],
            false,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();

        // Ignored by .gitignore
        std::fs::write(dir.path().join("ignored.rs"), "// MERCURY:FILL\n").unwrap();
        // Editor temp files
        std::fs::write(dir.path().join("a.rs.swp"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(dir.path().join("a.rs~"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(dir.path().join("a.tmp"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(
            dir.path().join(".a.rs.mercury-tmp.1.abc"),
            "// MERCURY:FILL\n",
        )
        .unwrap();
        // Binary file containing NUL byte
        std::fs::write(dir.path().join("bin.dat"), b"\0MERCURY:FILL\n").unwrap();
        // File larger than 1 MB
        let mut big = "// MERCURY:FILL\n".to_string();
        big.push_str(&"a".repeat(MAX_WATCH_FILE_BYTES as usize + 16));
        std::fs::write(dir.path().join("huge.rs"), big).unwrap();

        assert!(state.poll().is_empty());
        assert!(state.poll().is_empty());

        // With include_ignored = true, ignored.rs IS picked up.
        let mut state_inc = WatchState::new(
            vec![dir.path().to_path_buf()],
            true,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();
        std::fs::write(dir.path().join("ignored.rs"), "// MERCURY:FILL updated\n").unwrap();
        assert!(state_inc.poll().is_empty());
        let ready = state_inc.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, dir.path().join("ignored.rs"));
    }

    #[test]
    fn suppresses_self_write_and_repeat_failure_until_content_changes() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = WatchState::new(
            vec![dir.path().to_path_buf()],
            false,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();

        let target = dir.path().join("self_write.rs");
        std::fs::write(&target, "// MERCURY:FILL\n").unwrap();
        assert!(state.poll().is_empty());
        let ready = state.poll();
        assert_eq!(ready.len(), 1);

        // Simulate ops::run_jobs writing content that even still contains the marker text
        // (e.g. a comment mentioning MERCURY:FILL) -> must NOT re-trigger.
        let filled = "// filled MERCURY:FILL done\n";
        std::fs::write(&target, filled).unwrap();
        let report = dummy_report(&target, true, true, false, Some(filled));
        state.record_report(&ready, &report);

        assert!(state.poll().is_empty());
        assert!(state.poll().is_empty());

        // Simulate invalid marker failure -> suppressed until content changes.
        let bad = "let x = 1; // MERCURY:FILL\n";
        std::fs::write(&target, bad).unwrap();
        assert!(state.poll().is_empty());
        let ready_bad = state.poll();
        assert_eq!(ready_bad.len(), 1);
        let fail_report = dummy_report(&target, false, false, false, None);
        state.record_report(&ready_bad, &fail_report);

        // Even if touched/rewritten with same content, suppressed hash blocks re-trigger.
        std::fs::write(&target, bad).unwrap();
        assert!(state.poll().is_empty());
        assert!(state.poll().is_empty());

        // Fixing the file (different content hash) clears suppression and triggers.
        std::fs::write(&target, "// MERCURY:FILL fixed\n").unwrap();
        assert!(state.poll().is_empty());
        let ready_fixed = state.poll();
        assert_eq!(ready_fixed.len(), 1);
    }

    #[test]
    fn watch_honors_mercuryignore_exclude_and_ignore_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join(".mercuryignore"), "gen.rs\n").unwrap();
        let extra_ignore = root.join(".mercuryignore.ci");
        std::fs::write(&extra_ignore, "ci_skip.rs\n").unwrap();

        let mut state = WatchState::with_options(
            vec![root.to_path_buf()],
            ops::ContextOptions {
                include_ignored: false,
                exclude: vec!["*_test.rs".into()],
                ignore_file: Some(extra_ignore),
                ..Default::default()
            },
            "MERCURY:FILL".to_string(),
        )
        .unwrap();

        std::fs::write(root.join("gen.rs"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(root.join("ci_skip.rs"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(root.join("foo_test.rs"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(root.join("keep.rs"), "// MERCURY:FILL\n").unwrap();

        assert!(state.poll().is_empty());
        let ready = state.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, root.join("keep.rs"));

        // With include_ignored = true, .mercuryignore is bypassed while --exclude still applies.
        let mut state_inc = WatchState::with_options(
            vec![root.to_path_buf()],
            ops::ContextOptions {
                include_ignored: true,
                exclude: vec!["*_test.rs".into()],
                ignore_file: None,
                ..Default::default()
            },
            "MERCURY:FILL".to_string(),
        )
        .unwrap();
        std::fs::write(root.join("gen.rs"), "// MERCURY:FILL updated\n").unwrap();
        std::fs::write(root.join("foo_test.rs"), "// MERCURY:FILL updated\n").unwrap();
        assert!(state_inc.poll().is_empty());
        let ready_inc = state_inc.poll();
        assert_eq!(ready_inc.len(), 1);
        assert_eq!(ready_inc[0].path, root.join("gen.rs"));

        // Invalid --exclude glob fails fast in WatchState::with_options.
        assert!(WatchState::with_options(
            vec![root.to_path_buf()],
            ops::ContextOptions {
                exclude: vec!["[bad".into()],
                ..Default::default()
            },
            "MERCURY:FILL".to_string(),
        )
        .is_err());
    }

    #[test]
    fn glob_watching_matches_existing_new_files_and_respects_gitignore() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(src.join("nested")).unwrap();
        std::fs::write(dir.path().join(".gitignore"), "ignored.rs\n").unwrap();
        let existing = src.join("existing.rs");
        std::fs::write(&existing, "fn existing() {}\n").unwrap();
        std::fs::write(src.join("notes.txt"), "// MERCURY:FILL ignored ext\n").unwrap();

        let pattern = src.join("**").join("*.rs");
        let mut state =
            WatchState::new(vec![pattern.clone()], false, "MERCURY:FILL".to_string()).unwrap();
        assert_eq!(state.tracked_count(), 1);

        // Non-matching extension and gitignored .rs file must not trigger.
        std::fs::write(src.join("nested").join("other.txt"), "// MERCURY:FILL\n").unwrap();
        std::fs::write(src.join("ignored.rs"), "// MERCURY:FILL\n").unwrap();
        assert!(state.poll().is_empty());
        assert!(state.poll().is_empty());

        // Existing and newly created matching .rs files trigger after one quiet poll.
        std::fs::write(&existing, "// MERCURY:FILL existing\n").unwrap();
        let created = src.join("nested").join("new.rs");
        std::fs::write(&created, "// MERCURY:FILL created\n").unwrap();
        assert!(state.poll().is_empty());
        let ready = state.poll();
        let ready_paths: Vec<PathBuf> = ready.into_iter().map(|t| t.path).collect();
        assert_eq!(ready_paths, vec![existing, created]);

        // With include_ignored = true, gitignored matching files are watched and triggered.
        let mut state_inc =
            WatchState::new(vec![pattern], true, "MERCURY:FILL".to_string()).unwrap();
        std::fs::write(src.join("ignored.rs"), "// MERCURY:FILL updated\n").unwrap();
        assert!(state_inc.poll().is_empty());
        let ready_inc = state_inc.poll();
        assert_eq!(ready_inc.len(), 1);
        assert_eq!(ready_inc[0].path, src.join("ignored.rs"));
    }

    #[test]
    fn glob_allows_zero_initial_matches_and_validates_syntax_and_base_dir() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(&src).unwrap();

        // Valid glob with zero initial matches succeeds and detects later matching files.
        let mut state = WatchState::new(
            vec![src.join("**").join("*.rs")],
            false,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();
        assert_eq!(state.tracked_count(), 0);
        let later = src.join("later.rs");
        std::fs::write(&later, "// MERCURY:FILL later\n").unwrap();
        assert!(state.poll().is_empty());
        let ready = state.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, later);

        // Invalid glob syntax returns UsageError at startup.
        let bad_glob = WatchState::new(
            vec![src.join("[z-a].rs")],
            false,
            "MERCURY:FILL".to_string(),
        );
        let err = match bad_glob {
            Ok(_) => panic!("invalid glob syntax must fail"),
            Err(e) => e,
        };
        assert!(err.downcast_ref::<crate::UsageError>().is_some());
        assert!(err.to_string().contains("invalid watch glob pattern"));

        // Missing glob base directory fails at startup.
        let missing_base = WatchState::new(
            vec![dir.path().join("missing").join("**").join("*.rs")],
            false,
            "MERCURY:FILL".to_string(),
        );
        assert!(missing_base
            .err()
            .expect("missing glob base must fail")
            .to_string()
            .contains("watch path does not exist"));

        // Missing literal path fails at startup.
        let missing_literal = WatchState::new(
            vec![dir.path().join("missing.rs")],
            false,
            "MERCURY:FILL".to_string(),
        );
        assert!(missing_literal
            .err()
            .expect("missing literal path must fail")
            .to_string()
            .contains("watch path does not exist"));

        // Existing literal file containing glob characters is watched literally.
        let bracket_dir = dir.path().join("app").join("[id]");
        std::fs::create_dir_all(&bracket_dir).unwrap();
        let literal = bracket_dir.join("page.tsx");
        std::fs::write(&literal, "export const x = 1;\n").unwrap();
        let mut literal_state =
            WatchState::new(vec![literal.clone()], false, "MERCURY:FILL".to_string()).unwrap();
        assert_eq!(literal_state.tracked_count(), 1);
        std::fs::write(&literal, "// MERCURY:FILL page\n").unwrap();
        assert!(literal_state.poll().is_empty());
        let ready_lit = literal_state.poll();
        assert_eq!(ready_lit.len(), 1);
        assert_eq!(ready_lit[0].path, literal);
    }

    #[test]
    fn overlapping_roots_deduplicate_and_preserve_first_root_path() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        let target = src.join("lib.rs");
        std::fs::write(&target, "pub fn init() {}\n").unwrap();

        // Watch parent directory and overlapping `src` subdirectory plus direct file root.
        let roots = vec![dir.path().to_path_buf(), src.clone(), target.clone()];
        let mut state = WatchState::new(roots, false, "MERCURY:FILL".to_string()).unwrap();
        assert_eq!(state.tracked_count(), 1);

        std::fs::write(&target, "pub fn init() {\n    // MERCURY:FILL\n}\n").unwrap();
        assert!(state.poll().is_empty());
        let ready = state.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, dir.path().join("src").join("lib.rs"));

        // Reverse order: `src` first, then parent dir; first root's path format wins.
        let dot_src = src.join(".").join("lib.rs");
        let roots_rev = vec![src.join("."), dir.path().to_path_buf()];
        let mut state_rev = WatchState::new(roots_rev, false, "MERCURY:FILL".to_string()).unwrap();
        assert_eq!(state_rev.tracked_count(), 1);

        std::fs::write(&target, "pub fn init() {\n    // MERCURY:FILL v2\n}\n").unwrap();
        assert!(state_rev.poll().is_empty());
        let ready_rev = state_rev.poll();
        assert_eq!(ready_rev.len(), 1);
        assert_eq!(ready_rev[0].path, dot_src);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_directory_root_deduplicates_and_preserves_root_relative_path() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real_src = dir.path().join("real_src");
        let link_src = dir.path().join("link_src");
        std::fs::create_dir_all(&real_src).unwrap();
        let target = real_src.join("mod.rs");
        std::fs::write(&target, "pub fn a() {}\n").unwrap();
        symlink(&real_src, &link_src).unwrap();

        // Watch symlinked directory root first, followed by the real directory root.
        let mut state = WatchState::new(
            vec![link_src.clone(), real_src.clone()],
            false,
            "MERCURY:FILL".to_string(),
        )
        .unwrap();
        assert_eq!(state.tracked_count(), 1);

        std::fs::write(&target, "pub fn a() {\n    // MERCURY:FILL\n}\n").unwrap();
        assert!(state.poll().is_empty());
        let ready = state.poll();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].path, link_src.join("mod.rs"));
    }

    #[test]
    fn scan_watched_paths_canonicalizes_only_roots_not_each_file() {
        let dir = tempfile::tempdir().unwrap();
        let sub_a = dir.path().join("a").join("b");
        let sub_b = dir.path().join("c").join("d");
        std::fs::create_dir_all(&sub_a).unwrap();
        std::fs::create_dir_all(&sub_b).unwrap();
        for i in 0..25 {
            std::fs::write(sub_a.join(format!("f{i}.rs")), format!("// {i}\n")).unwrap();
            std::fs::write(sub_b.join(format!("g{i}.rs")), format!("// {i}\n")).unwrap();
        }
        let single = dir.path().join("single.rs");
        std::fs::write(&single, "// single\n").unwrap();

        let mut canon_calls = 0usize;
        let scanned = scan_watched_paths_with(
            &[
                WatchTarget::Dir(dir.path().to_path_buf()),
                WatchTarget::Dir(sub_a.clone()),
                WatchTarget::File(single.clone()),
            ],
            &ops::ContextOptions::default(),
            |p| {
                canon_calls += 1;
                ops::normalize_target_path(p)
            },
        );
        assert_eq!(scanned.len(), 51);
        assert_eq!(
            canon_calls, 3,
            "expected exactly one canonicalization per watch root (O(R)), got {canon_calls}"
        );
    }
}
