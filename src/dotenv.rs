//! Layered `.env` file discovery, parsing, and process-environment loading.
//!
//! Files are loaded in ascending priority order:
//! 1. Home directory (`HOME` or `USERPROFILE`): `<home>/.env`
//! 2. Nearest git repository root (directory containing `.git`): `<git_root>/.env`
//! 3. Current working directory: `<cwd>/.env`
//! 4. Optional explicit `--env-file <PATH>`
//!
//! Later files override earlier files, and variables already present in the
//! process environment always take highest priority.

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

/// Load `.env` files in layered priority order and apply any keys that are not
/// already present in the process environment.
///
/// Must be called while the process is still single-threaded (before spawning
/// worker threads or starting the Tokio runtime).
pub fn load_and_apply(explicit: Option<&Path>) -> Result<()> {
    let home = home_dir();
    let cwd = env::current_dir().ok();
    let vars = load_files(home.as_deref(), cwd.as_deref(), explicit)?;
    for (key, value) in vars {
        if env::var_os(&key).is_none() {
            env::set_var(&key, &value);
        }
    }
    Ok(())
}

/// Discover, read, parse, and merge `.env` files in ascending priority order.
pub fn load_files(
    home: Option<&Path>,
    cwd: Option<&Path>,
    explicit: Option<&Path>,
) -> Result<BTreeMap<String, String>> {
    let candidates = candidate_files(home, cwd, explicit);
    let mut merged = BTreeMap::new();
    for candidate in candidates {
        if !candidate.required && !candidate.path.is_file() {
            continue;
        }
        let content = std::fs::read_to_string(&candidate.path)
            .with_context(|| format!("reading env file {}", candidate.path.display()))?;
        let parsed = parse(&content)
            .with_context(|| format!("parsing env file {}", candidate.path.display()))?;
        merged.extend(parsed);
    }
    Ok(merged)
}

/// Walk upward from `start` to locate the nearest directory containing a `.git`
/// entry (either a directory or a worktree/submodule file).
pub fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut dir = Some(start);
    while let Some(d) = dir {
        if d.join(".git").exists() {
            return Some(d.to_path_buf());
        }
        dir = d.parent();
    }
    None
}

/// Parse the contents of a `.env` file into key-value pairs.
///
/// Supports blank lines, `#` comments, optional `export ` prefixes, unquoted
/// values (with whitespace-preceded inline `#` comments), and single- or
/// double-quoted values. Later entries for the same key override earlier ones.
pub fn parse(input: &str) -> Result<BTreeMap<String, String>> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut vars = BTreeMap::new();

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let line = match line.strip_prefix("export") {
            Some(rest) if rest.starts_with(|c: char| c.is_ascii_whitespace()) => rest.trim_start(),
            _ => line,
        };

        let Some((raw_key, raw_val)) = line.split_once('=') else {
            bail!("line {line_no}: expected KEY=VALUE");
        };

        let key = raw_key.trim();
        if !is_valid_key(key) {
            bail!("line {line_no}: invalid environment variable name `{key}`");
        }

        let value = parse_value(raw_val, line_no)?;
        vars.insert(key.to_string(), value);
    }

    Ok(vars)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CandidateFile {
    path: PathBuf,
    required: bool,
}

fn candidate_files(
    home: Option<&Path>,
    cwd: Option<&Path>,
    explicit: Option<&Path>,
) -> Vec<CandidateFile> {
    let mut ordered: Vec<(PathBuf, CandidateFile)> = Vec::new();

    if let Some(home) = home {
        push_dedup(&mut ordered, home.join(".env"), false);
    }
    if let Some(cwd) = cwd {
        if let Some(git_root) = find_git_root(cwd) {
            push_dedup(&mut ordered, git_root.join(".env"), false);
        }
        push_dedup(&mut ordered, cwd.join(".env"), false);
    }
    if let Some(explicit) = explicit {
        let resolved = match cwd {
            Some(cwd) if explicit.is_relative() => cwd.join(explicit),
            _ => explicit.to_path_buf(),
        };
        push_dedup(&mut ordered, resolved, true);
    }

    ordered.into_iter().map(|(_, c)| c).collect()
}

/// Append a candidate path, keeping the *last* occurrence if an identical path
/// was already queued so higher-priority layers (such as `--env-file`) retain
/// their precedence.
fn push_dedup(ordered: &mut Vec<(PathBuf, CandidateFile)>, path: PathBuf, required: bool) {
    let key = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    ordered.retain(|(existing_key, _)| existing_key != &key);
    ordered.push((key, CandidateFile { path, required }));
}

fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .or_else(|| env::var_os("USERPROFILE").filter(|s| !s.is_empty()))
        .map(PathBuf::from)
}

fn is_valid_key(key: &str) -> bool {
    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_value(raw: &str, line_no: usize) -> Result<String> {
    let trimmed_start = raw.trim_start();
    if let Some(rest) = trimmed_start.strip_prefix('"') {
        return parse_double_quoted(rest, line_no);
    }
    if let Some(rest) = trimmed_start.strip_prefix('\'') {
        return parse_single_quoted(rest, line_no);
    }

    // Unquoted value: an inline `#` starts a comment only when preceded by
    // whitespace (so values like `foo#bar` or URLs with fragments stay intact).
    let mut end = raw.len();
    let mut prev_was_ws = false;
    for (i, ch) in raw.char_indices() {
        if ch == '#' && prev_was_ws {
            end = i;
            break;
        }
        prev_was_ws = ch.is_ascii_whitespace();
    }
    Ok(raw[..end].trim().to_string())
}

fn parse_double_quoted(rest: &str, line_no: usize) -> Result<String> {
    let mut out = String::new();
    let mut chars = rest.char_indices();
    let mut closed = false;
    let mut trailing = "";

    while let Some((_, ch)) = chars.next() {
        match ch {
            '"' => {
                closed = true;
                trailing = chars.as_str();
                break;
            }
            '\\' => match chars.next() {
                Some((_, 'n')) => out.push('\n'),
                Some((_, 'r')) => out.push('\r'),
                Some((_, 't')) => out.push('\t'),
                Some((_, '"')) => out.push('"'),
                Some((_, '\\')) => out.push('\\'),
                Some((_, other)) => {
                    out.push('\\');
                    out.push(other);
                }
                None => bail!("line {line_no}: unterminated double-quoted value"),
            },
            other => out.push(other),
        }
    }

    if !closed {
        bail!("line {line_no}: unterminated double-quoted value");
    }
    check_trailing(trailing, line_no)?;
    Ok(out)
}

fn parse_single_quoted(rest: &str, line_no: usize) -> Result<String> {
    let Some((value, trailing)) = rest.split_once('\'') else {
        bail!("line {line_no}: unterminated single-quoted value");
    };
    check_trailing(trailing, line_no)?;
    Ok(value.to_string())
}

fn check_trailing(trailing: &str, line_no: usize) -> Result<()> {
    let trimmed = trailing.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        Ok(())
    } else {
        bail!("line {line_no}: unexpected characters after closing quote");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_handles_comments_blank_lines_export_and_quotes() {
        let input = "\u{feff}\
# leading comment

PLAIN=hello world
  INDENTED = spaced  
export EXPORTED=from-export
export\tTAB_EXPORT=tabbed
exported=not-a-prefix
SINGLE='keep # hash and \\n literal' # inline comment
DOUBLE=\"line1\\nline2\\t\\\"quoted\\\"\\\\end\" # trailing comment
UNQUOTED_HASH=foo#bar # real comment
EMPTY=
EMPTY_COMMENT=   # comment only
DUP=first
DUP=second
CRLF=value\r\n";

        let vars = parse(input).unwrap();
        assert_eq!(vars.get("PLAIN").map(String::as_str), Some("hello world"));
        assert_eq!(vars.get("INDENTED").map(String::as_str), Some("spaced"));
        assert_eq!(
            vars.get("EXPORTED").map(String::as_str),
            Some("from-export")
        );
        assert_eq!(vars.get("TAB_EXPORT").map(String::as_str), Some("tabbed"));
        assert_eq!(
            vars.get("exported").map(String::as_str),
            Some("not-a-prefix")
        );
        assert_eq!(
            vars.get("SINGLE").map(String::as_str),
            Some("keep # hash and \\n literal")
        );
        assert_eq!(
            vars.get("DOUBLE").map(String::as_str),
            Some("line1\nline2\t\"quoted\"\\end")
        );
        assert_eq!(
            vars.get("UNQUOTED_HASH").map(String::as_str),
            Some("foo#bar")
        );
        assert_eq!(vars.get("EMPTY").map(String::as_str), Some(""));
        assert_eq!(vars.get("EMPTY_COMMENT").map(String::as_str), Some(""));
        assert_eq!(vars.get("DUP").map(String::as_str), Some("second"));
        assert_eq!(vars.get("CRLF").map(String::as_str), Some("value"));
    }

    #[test]
    fn parse_rejects_malformed_lines() {
        assert!(parse("NO_EQUALS_HERE").is_err());
        assert!(parse("=missing_key").is_err());
        assert!(parse("1BAD_KEY=val").is_err());
        assert!(parse("BAD-KEY=val").is_err());
        assert!(parse("A=\"unterminated").is_err());
        assert!(parse("A='unterminated").is_err());
        assert!(parse("A=\"closed\" trailing").is_err());
        assert!(parse("A='closed' trailing").is_err());
    }

    #[test]
    fn find_git_root_detects_dir_and_worktree_file() {
        let dir = tempfile::tempdir().unwrap();
        let repo_dir = dir.path().join("repo-dir");
        let sub_dir = repo_dir.join("a").join("b");
        std::fs::create_dir_all(repo_dir.join(".git")).unwrap();
        std::fs::create_dir_all(&sub_dir).unwrap();
        assert_eq!(find_git_root(&sub_dir), Some(repo_dir));

        let wt_dir = dir.path().join("worktree");
        let wt_sub = wt_dir.join("nested");
        std::fs::create_dir_all(&wt_sub).unwrap();
        std::fs::write(
            wt_dir.join(".git"),
            "gitdir: /some/path/.git/worktrees/wt\n",
        )
        .unwrap();
        assert_eq!(find_git_root(&wt_sub), Some(wt_dir));
    }

    #[test]
    fn load_files_merges_layers_in_priority_order_and_deduplicates() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = tmp.path().join("repo");
        let cwd = repo.join("sub");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(&cwd).unwrap();

        std::fs::write(
            home.join(".env"),
            "ONLY_HOME=h\nSHARED=home\nGIT_WIN=home\nCWD_WIN=home\nEXP_WIN=home\n",
        )
        .unwrap();
        std::fs::write(
            repo.join(".env"),
            "ONLY_GIT=g\nSHARED=git\nGIT_WIN=git\nCWD_WIN=git\nEXP_WIN=git\n",
        )
        .unwrap();
        std::fs::write(
            cwd.join(".env"),
            "ONLY_CWD=c\nSHARED=cwd\nCWD_WIN=cwd\nEXP_WIN=cwd\n",
        )
        .unwrap();
        let explicit = tmp.path().join("custom.env");
        std::fs::write(&explicit, "ONLY_EXP=e\nEXP_WIN=explicit\n").unwrap();

        let vars = load_files(Some(&home), Some(&cwd), Some(&explicit)).unwrap();
        assert_eq!(vars.get("ONLY_HOME").map(String::as_str), Some("h"));
        assert_eq!(vars.get("ONLY_GIT").map(String::as_str), Some("g"));
        assert_eq!(vars.get("ONLY_CWD").map(String::as_str), Some("c"));
        assert_eq!(vars.get("ONLY_EXP").map(String::as_str), Some("e"));
        assert_eq!(vars.get("GIT_WIN").map(String::as_str), Some("git"));
        assert_eq!(vars.get("CWD_WIN").map(String::as_str), Some("cwd"));
        assert_eq!(vars.get("SHARED").map(String::as_str), Some("cwd"));
        assert_eq!(vars.get("EXP_WIN").map(String::as_str), Some("explicit"));

        // Explicit --env-file pointing to home/.env should override cwd/.env.
        let explicit_home = load_files(Some(&home), Some(&cwd), Some(&home.join(".env"))).unwrap();
        assert_eq!(
            explicit_home.get("SHARED").map(String::as_str),
            Some("home")
        );
    }

    #[test]
    fn candidate_files_deduplicates_identical_implicit_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("same");
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join(".env"), "A=1\n").unwrap();

        let files = candidate_files(Some(&root), Some(&root), None);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, root.join(".env"));
        assert!(!files[0].required);
    }

    #[test]
    fn load_files_ignores_missing_implicit_and_errors_on_missing_explicit() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("no-home-env");
        let cwd = tmp.path().join("no-cwd-env");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&cwd).unwrap();

        let vars = load_files(Some(&home), Some(&cwd), None).unwrap();
        assert!(vars.is_empty());

        let missing = tmp.path().join("does-not-exist.env");
        let err = load_files(Some(&home), Some(&cwd), Some(&missing)).unwrap_err();
        assert!(format!("{err:#}").contains("reading env file"));
    }
}
