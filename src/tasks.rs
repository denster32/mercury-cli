//! Prompt construction and output handling for the three primitive tasks:
//! `gen` (free generation), `edit` (rewrite a file or a line range to an
//! instruction) and `fill` (infill a marked hole). These are deliberately
//! "whole block" tasks: a diffusion LLM denoises a whole span in parallel, so
//! regenerating a complete file or region is its sweet spot.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use similar::TextDiff;
use tokio::sync::Semaphore;

use crate::patch;
use crate::provider::{ChatOptions, Client, Completion, Message, StreamSink, Usage};
use crate::UsageError;

pub const DEFAULT_FILL_MARKER: &str = "MERCURY:FILL";

const EDIT_SYSTEM: &str = "You are a precise code-editing engine called by another AI agent. \
Apply the requested change and nothing else. Preserve formatting, comments, ordering and \
style of untouched code exactly. Do not add explanations. Output the complete result in a \
single fenced code block.";

const PATCH_SYSTEM: &str = "You are a precise code-editing engine called by another AI agent. \
Apply the requested change and nothing else. Keep the file's style. Answer with \
SEARCH/REPLACE blocks only, without explanations.";

const FILL_SYSTEM: &str = "You are a code infilling engine called by another AI agent. You \
receive the code before and after a hole and write only the code that belongs in the hole, \
matching the surrounding indentation and style. Output only that code in a single fenced \
code block, with no explanation and without repeating the surrounding code.";

fn normalize_text(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|s| !s.is_empty())
}

fn compose_system(
    base: Option<&str>,
    instructions: Option<&str>,
    system: Option<&str>,
) -> Option<String> {
    let instructions = normalize_text(instructions);
    let system = normalize_text(system);
    match (base, instructions, system) {
        (None, None, None) => None,
        (Some(b), None, None) => Some(b.to_string()),
        (None, Some(inst), None) => Some(inst.to_string()),
        (None, None, Some(sys)) => Some(sys.to_string()),
        (None, Some(inst), Some(sys)) => Some(format!(
            "Project instructions:\n{inst}\n\nAdditional instructions:\n{sys}"
        )),
        (Some(b), inst, sys) => {
            let mut out = String::from(b);
            if let Some(inst) = inst {
                out.push_str("\n\nProject instructions:\n");
                out.push_str(inst);
            }
            if let Some(sys) = sys {
                out.push_str("\n\nAdditional instructions:\n");
                out.push_str(sys);
            }
            Some(out)
        }
    }
}

fn parse_fence(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return None;
    }
    let info = trimmed[ticks..].trim();
    if info.contains('`') {
        return None;
    }
    Some((ticks, info))
}

/// A backtick fence longer than any fence inside `bodies`, so prompt sections
/// that contain Markdown stay unambiguous. Plain code keeps the usual three.
pub(crate) fn fence_around<'a>(bodies: impl IntoIterator<Item = &'a str>) -> String {
    let longest = bodies
        .into_iter()
        .flat_map(str::lines)
        .filter_map(|l| {
            let ticks = l.trim_start().bytes().take_while(|&b| b == b'`').count();
            (ticks >= 3).then_some(ticks)
        })
        .max();
    "`".repeat(longest.map_or(3, |n| n + 1))
}

/// Whether a generated file should hold only the code of the answer. A fence or
/// an introduction has no place in source, but text files want all of it.
pub fn holds_code(path: &Path) -> bool {
    let Some(extension) = path.extension().and_then(|e| e.to_str()) else {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        return name.ends_with("file"); // Makefile, Dockerfile, Justfile
    };
    let prose = ["txt", "text", "rst", "adoc", "org", "tex"];
    !may_contain_fences(path, "") && !prose.iter().any(|p| p.eq_ignore_ascii_case(extension))
}

/// Whether the text a model writes for this file may itself contain fences.
fn may_contain_fences(path: &Path, original: &str) -> bool {
    let markdown = path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "md" | "mdx" | "markdown" | "mdc" | "qmd" | "rmd"
        )
    });
    markdown || original.lines().any(|l| parse_fence(l).is_some())
}

fn answer_fence_rule(fence: &str) -> String {
    format!(
        "\n\nThe content can hold ``` lines of its own, so open and close your answer with \
         {} backticks ({fence}).",
        fence.len()
    )
}

/// True when every fenced block opened in `text` is closed again.
fn fences_balanced(text: &str) -> bool {
    let mut open: Option<usize> = None;
    for (ticks, info) in text.lines().filter_map(parse_fence) {
        match open {
            None => open = Some(ticks),
            Some(n) if ticks >= n && info.is_empty() => open = None,
            Some(_) => {}
        }
    }
    open.is_none()
}

/// Like [`extract_code`], for content that has fences of its own. The outer
/// block then ends at the *last* fence able to close it: stopping at the first
/// bare ``` would cut a Markdown file off at its first code sample.
fn extract_fenced_document(raw: &str, original: &str) -> String {
    let text = strip_think(raw);
    let lines: Vec<&str> = text.lines().collect();
    // Some models skip the outer fence and return the document as it is.
    let first = |s: &str| {
        s.lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .map(str::to_string)
    };
    let unfenced = first(&text)
        .is_some_and(|l| first(original).as_ref() == Some(&l) && parse_fence(&l).is_none());
    let open = lines
        .iter()
        .enumerate()
        .find_map(|(i, l)| parse_fence(l).map(|(ticks, _)| (i, ticks)));
    let (false, Some((open_idx, ticks))) = (unfenced, open) else {
        return text.trim_matches(['\r', '\n']).to_string();
    };
    let close = lines
        .iter()
        .enumerate()
        .skip(open_idx + 1)
        .rfind(|(_, l)| parse_fence(l).is_some_and(|(n, info)| n >= ticks && info.is_empty()))
        .map_or(lines.len(), |(i, _)| i);
    lines[open_idx + 1..close].join("\n")
}

fn extract_file_code(raw: &str, original: &str, fenced: bool) -> String {
    if fenced {
        extract_fenced_document(raw, original)
    } else {
        extract_code(raw)
    }
}

/// Extract model output from the first complete fenced code block, tracking
/// opening backtick count and nested fence depth so files that themselves
/// contain fences survive. Text without fences is returned trimmed of
/// surrounding blank lines.
pub fn extract_code(raw: &str) -> String {
    let text = strip_think(raw);
    let lines: Vec<&str> = text.lines().collect();
    let Some((open_idx, open_ticks)) = lines
        .iter()
        .enumerate()
        .find_map(|(i, l)| parse_fence(l).map(|(ticks, _)| (i, ticks)))
    else {
        return text.trim_matches(['\r', '\n']).to_string();
    };

    let mut depth = 1usize;
    let mut close_idx = None;
    for (i, line) in lines.iter().enumerate().skip(open_idx + 1) {
        if let Some((ticks, info)) = parse_fence(line) {
            if !info.is_empty() {
                depth += 1;
            } else if depth > 1 {
                depth -= 1;
            } else if ticks >= open_ticks {
                close_idx = Some(i);
                break;
            }
        }
    }

    match close_idx {
        Some(c) => lines[open_idx + 1..c].join("\n"),
        None => lines[open_idx + 1..].join("\n"),
    }
}

/// Some reasoning models wrap thoughts in <think>…</think>; never treat those as output.
fn strip_think(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + "<think>".len()..];
        match after_open.find("</think>") {
            Some(end) => {
                rest = &after_open[end + "</think>".len()..];
            }
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

fn fence_lang(path: &Path) -> &str {
    path.extension().and_then(|e| e.to_str()).unwrap_or("")
}

fn detect_line_ending(original: &str) -> &'static str {
    if original.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

fn normalize_line_endings(text: &str, eol: &str) -> String {
    let lf = text.replace("\r\n", "\n");
    if eol == "\n" {
        lf
    } else {
        lf.replace('\n', eol)
    }
}

/// Keep the original file's trailing-newline and line-ending convention.
fn match_trailing_newline(original: &str, mut new: String) -> String {
    let eol = detect_line_ending(original);
    let had = original.ends_with('\n');
    while new.ends_with(['\r', '\n']) {
        new.pop();
    }
    if had {
        new.push_str(eol);
    }
    new
}

fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut cur = if start.is_file() {
        start.parent()?
    } else {
        start
    };
    loop {
        if cur.join(".git").exists() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

fn canonicalize_best_effort(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }
    let mut tail = Vec::new();
    let mut cursor = path;
    while let Some(parent) = cursor.parent() {
        if let Some(name) = cursor.file_name() {
            tail.push(name.to_os_string());
        }
        if let Ok(mut resolved) = std::fs::canonicalize(parent) {
            for part in tail.into_iter().rev() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        cursor = parent;
    }
    None
}

fn strip_root(path: &Path, root: &Path) -> Option<PathBuf> {
    if let Ok(rel) = path.strip_prefix(root) {
        return Some(rel.to_path_buf());
    }
    let canon_root = std::fs::canonicalize(root).ok()?;
    let canon_path = canonicalize_best_effort(path)?;
    canon_path
        .strip_prefix(&canon_root)
        .ok()
        .map(Path::to_path_buf)
}

fn clean_diff_segments(raw: &str) -> String {
    let slash = raw.replace('\\', "/");
    let stripped = slash.strip_prefix("//?/").unwrap_or(&slash);
    let trimmed = stripped.trim_start_matches('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in trimmed.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if matches!(parts.last(), Some(last) if *last != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        trimmed.to_string()
    } else {
        parts.join("/")
    }
}

fn normalize_diff_path_with_roots(raw: &str, roots: &[&Path]) -> String {
    let path = Path::new(raw);
    if path.is_absolute() {
        for root in roots {
            if let Some(rel) = strip_root(path, root) {
                return clean_diff_segments(&rel.to_string_lossy());
            }
        }
    }
    clean_diff_segments(raw)
}

/// Normalize a path for unified diff headers (`a/<path>` / `b/<path>`):
/// resolve in-repo or in-cwd absolute paths to relative paths, convert
/// backslashes to `/`, strip leading `./` segments, and strip leading `/`
/// from out-of-tree absolute paths so `a//` never appears.
pub fn normalize_diff_path(path: &str) -> String {
    let cwd = std::env::current_dir().ok();
    let p = Path::new(path);
    let cwd_git = cwd.as_deref().and_then(find_git_root);
    let path_git = p.is_absolute().then(|| find_git_root(p)).flatten();
    let mut roots: Vec<&Path> = Vec::with_capacity(3);
    if let Some(root) = cwd_git.as_deref() {
        roots.push(root);
    }
    if let Some(root) = path_git.as_deref() {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    if let Some(dir) = cwd.as_deref() {
        if !roots.contains(&dir) {
            roots.push(dir);
        }
    }
    normalize_diff_path_with_roots(path, &roots)
}

pub fn unified_diff(path: &str, old: &str, new: &str) -> String {
    let normalized = normalize_diff_path(path);
    TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{normalized}"), &format!("b/{normalized}"))
        .to_string()
}

/// Count added (`+`) and removed (`-`) lines inside hunks of a unified diff.
/// File header lines (`--- ` / `+++ `) before the first `@@ ` header are ignored.
pub fn diff_stats(diff: &str) -> (usize, usize) {
    let mut added = 0;
    let mut removed = 0;
    let mut in_hunk = false;
    for line in diff.lines() {
        if line.starts_with("@@ ") {
            in_hunk = true;
            continue;
        }
        if !in_hunk {
            continue;
        }
        if line.starts_with('+') {
            added += 1;
        } else if line.starts_with('-') {
            removed += 1;
        }
    }
    (added, removed)
}

/// Apply ANSI styling to a unified diff while preserving `\r\n` and `\n` line endings.
/// File headers are bold, hunk headers are cyan, additions are green, and deletions are red.
pub fn colorize_diff(diff: &str) -> String {
    const BOLD: &str = "\x1b[1m";
    const RED: &str = "\x1b[31m";
    const GREEN: &str = "\x1b[32m";
    const CYAN: &str = "\x1b[36m";
    const RESET: &str = "\x1b[0m";

    let mut out = String::with_capacity(diff.len());
    let mut in_hunk = false;
    for raw in diff.split_inclusive('\n') {
        let (body, eol) = if let Some(b) = raw.strip_suffix("\r\n") {
            (b, "\r\n")
        } else if let Some(b) = raw.strip_suffix('\n') {
            (b, "\n")
        } else {
            (raw, "")
        };
        let style = if body.starts_with("@@ ") {
            in_hunk = true;
            Some(CYAN)
        } else if !in_hunk && (body.starts_with("--- ") || body.starts_with("+++ ")) {
            Some(BOLD)
        } else if in_hunk && body.starts_with('+') {
            Some(GREEN)
        } else if in_hunk && body.starts_with('-') {
            Some(RED)
        } else {
            None
        };
        match style {
            Some(code) => {
                out.push_str(code);
                out.push_str(body);
                out.push_str(RESET);
                out.push_str(eol);
            }
            None => out.push_str(raw),
        }
    }
    out
}

/// Line range, 1-based and inclusive, parsed from `START:END`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LineRange {
    pub start: usize,
    pub end: usize,
}

impl std::str::FromStr for LineRange {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (a, b) = s
            .split_once(':')
            .or_else(|| s.split_once('-'))
            .ok_or("expected START:END")?;
        let start: usize = a.trim().parse().map_err(|_| "bad start line")?;
        let end: usize = b.trim().parse().map_err(|_| "bad end line")?;
        if start == 0 || end < start {
            return Err("range must be 1-based with START <= END".into());
        }
        Ok(Self { start, end })
    }
}

/// Error message when `lines` is combined with more than one target file.
pub const MULTI_FILE_LINES_ERR: &str = "--lines applies to a single file";

/// Validate that `lines` is not applied across multiple target files.
pub fn validate_lines_target_count(lines: Option<&str>, file_count: usize) -> Result<()> {
    if lines.is_some() && file_count > 1 {
        return Err(UsageError::new(MULTI_FILE_LINES_ERR).into());
    }
    Ok(())
}

/// Validate edit selector mutual exclusion and syntax (`lines`, `regex`, or
/// `symbol`), returning [`UsageError`] on deterministic input errors.
pub fn validate_edit_selectors(
    lines: Option<&str>,
    regex: Option<&str>,
    symbol: Option<&str>,
    patch: bool,
) -> Result<()> {
    if patch && (lines.is_some() || regex.is_some() || symbol.is_some()) {
        return Err(UsageError::new(
            "`patch` edits the whole file; do not combine it with `lines`, `regex`, or `symbol`",
        )
        .into());
    }
    if usize::from(lines.is_some()) + usize::from(regex.is_some()) + usize::from(symbol.is_some())
        > 1
    {
        return Err(UsageError::new("specify at most one of `lines`, `regex`, or `symbol`").into());
    }
    if let Some(spec) = lines {
        spec.parse::<LineRange>()
            .map_err(|e| UsageError::new(format!("bad line range: {e}")))?;
    }
    if let Some(pattern) = regex {
        if pattern.is_empty() {
            return Err(UsageError::new("regex pattern cannot be empty").into());
        }
        regex_lite::Regex::new(pattern)
            .map_err(|e| UsageError::new(format!("invalid regex `{pattern}`: {e}")))?;
    }
    if let Some(name) = symbol {
        if name.trim().is_empty() {
            return Err(UsageError::new("symbol name cannot be empty").into());
        }
    }
    Ok(())
}

/// Validate that a fill marker is not empty or whitespace-only, returning
/// [`UsageError`] on deterministic input errors.
pub fn validate_fill_marker(marker: &str) -> Result<()> {
    if marker.trim().is_empty() {
        return Err(UsageError::new("marker cannot be empty or whitespace-only").into());
    }
    Ok(())
}

/// Resolve an optional `lines`, `regex`, or `symbol` selector into a 1-based
/// inclusive [`LineRange`]. Rejects conflicting selectors, invalid patterns,
/// and zero or ambiguous matches before any model call.
pub fn resolve_edit_range(
    original: &str,
    lines: Option<&str>,
    regex: Option<&str>,
    symbol: Option<&str>,
) -> Result<Option<LineRange>> {
    resolve_edit_range_for_path(None, original, lines, regex, symbol)
}

/// Like [`resolve_edit_range`], using an optional file path to disambiguate
/// language-specific lexical rules such as `#` line comments.
pub fn resolve_edit_range_for_path(
    path: Option<&Path>,
    original: &str,
    lines: Option<&str>,
    regex: Option<&str>,
    symbol: Option<&str>,
) -> Result<Option<LineRange>> {
    validate_edit_selectors(lines, regex, symbol, false)?;
    if let Some(spec) = lines {
        return Ok(Some(
            spec.parse::<LineRange>()
                .map_err(|e| anyhow!("bad line range: {e}"))?,
        ));
    }
    if let Some(pattern) = regex {
        return Ok(Some(resolve_regex_range(original, pattern)?));
    }
    if let Some(name) = symbol {
        return Ok(Some(resolve_symbol_range(original, name, path)?));
    }
    Ok(None)
}

fn resolve_regex_range(original: &str, pattern: &str) -> Result<LineRange> {
    if pattern.is_empty() {
        bail!("regex pattern cannot be empty");
    }
    let re =
        regex_lite::Regex::new(pattern).map_err(|e| anyhow!("invalid regex `{pattern}`: {e}"))?;
    let matches: Vec<LineRange> = if original.is_empty() {
        Vec::new()
    } else {
        let bytes = original.as_bytes();
        let mut cursor_byte = 0usize;
        let mut cursor_line = 1usize;
        let mut advance_to = |target_byte: usize| -> usize {
            debug_assert!(target_byte >= cursor_byte);
            cursor_line += bytes[cursor_byte..target_byte]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            cursor_byte = target_byte;
            cursor_line
        };
        re.find_iter(original)
            .map(|m| {
                let start = advance_to(m.start());
                let end = if m.end() > m.start() {
                    advance_to(m.end() - 1)
                } else {
                    start
                };
                LineRange { start, end }
            })
            .collect()
    };
    match matches.as_slice() {
        [] => bail!("regex `{pattern}` matched 0 times"),
        [r] => Ok(*r),
        many => {
            let lines = many
                .iter()
                .map(|r| match r.start == r.end {
                    true => r.start.to_string(),
                    false => format!("{}:{}", r.start, r.end),
                })
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "regex `{pattern}` matched {} times (lines {lines}); narrow the pattern or use `lines`",
                many.len()
            )
        }
    }
}

fn resolve_symbol_range(original: &str, name: &str, path: Option<&Path>) -> Result<LineRange> {
    let name = name.trim();
    if name.is_empty() {
        bail!("symbol name cannot be empty");
    }
    let escaped = regex_lite::escape(name);
    let pat = format!(
        r#"^\s*(?:(?:pub(?:\([^)]*\))?|export|default|declare|async|unsafe|abstract|static|readonly|extern(?:\s+"[^"]*")?)\s+)*(?:(?:fn|def|function|class|struct|enum|trait|type|interface|const|let|var)\s+|func\s+(?:\([^)]*\)\s+)?|impl(?:<[^>]*>)?\s+){escaped}(?:$|[^A-Za-z0-9_])"#
    );
    let re = regex_lite::Regex::new(&pat)?;
    let lines: Vec<&str> = original.lines().collect();
    let cfg = ScanConfig::from_path(path);
    let mut scan = BlockScanState::default();
    let mut hits = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let started_normal = scan.lex == LexState::Normal;
        scan_code_line(line, &mut scan, cfg);
        if started_normal && re.is_match(line) {
            hits.push(i);
        }
    }
    match hits.as_slice() {
        [] => bail!("symbol `{name}` matched 0 declarations"),
        [start] => Ok(LineRange {
            start: start + 1,
            end: expand_symbol_block(&lines, *start, name, cfg)? + 1,
        }),
        many => {
            let nums = many
                .iter()
                .map(|i| (i + 1).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "symbol `{name}` matched {} declarations (lines {nums}); use `regex` or `lines` to disambiguate",
                many.len()
            )
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum LexState {
    #[default]
    Normal,
    BlockComment,
    TripleQuote(u8),
    TemplateLiteral,
    RustRawString(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HashMode {
    Always,
    Never,
    Auto,
}

#[derive(Clone, Copy)]
struct ScanConfig {
    hash: HashMode,
    escape_backtick: bool,
    python_blocks: bool,
}

impl ScanConfig {
    fn from_path(path: Option<&Path>) -> Self {
        let ext = path
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        let hash = match ext.as_deref() {
            Some(
                "py" | "pyi" | "rb" | "sh" | "bash" | "zsh" | "pl" | "r" | "yml" | "yaml" | "toml",
            ) => HashMode::Always,
            Some(
                "rs" | "go" | "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" | "c" | "h" | "cc"
                | "cpp" | "cxx" | "hh" | "hpp" | "hxx" | "java" | "kt" | "swift" | "cs",
            ) => HashMode::Never,
            _ => HashMode::Auto,
        };
        Self {
            hash,
            escape_backtick: ext.as_deref() != Some("go"),
            python_blocks: hash != HashMode::Never,
        }
    }

    fn is_hash_comment(self, bytes: &[u8], i: usize) -> bool {
        match self.hash {
            HashMode::Always => true,
            HashMode::Never => false,
            HashMode::Auto => {
                let (prev, next, next2) = (
                    i.checked_sub(1).map(|p| bytes[p]),
                    bytes.get(i + 1).copied(),
                    bytes.get(i + 2).copied(),
                );
                let rust_attr = next == Some(b'[') || (next == Some(b'!') && next2 == Some(b'['));
                let rust_raw_id = prev == Some(b'r')
                    && i.checked_sub(2).is_none_or(|p| !is_ident_byte(bytes[p]))
                    && next.is_some_and(is_ident_byte);
                !rust_attr && !rust_raw_id && prev != Some(b'.')
            }
        }
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn try_rust_raw_string(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    if i > 0 && is_ident_byte(bytes[i - 1]) {
        return None;
    }
    let after_r = match bytes[i] {
        b'r' => i + 1,
        b'b' | b'c' if bytes.get(i + 1) == Some(&b'r') => i + 2,
        _ => return None,
    };
    let mut j = after_r;
    while bytes.get(j) == Some(&b'#') {
        j += 1;
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
    let hashes = j - after_r;
    if hashes == 0 && bytes.get(j + 1) == Some(&b'"') && bytes.get(j + 2) == Some(&b'"') {
        return None;
    }
    Some((j + 1, hashes))
}

#[derive(Default)]
struct BlockScanState {
    lex: LexState,
    body_opened: bool,
    body_brace_depth: isize,
    paren_depth: isize,
    param_brace_depth: isize,
    angle_depth: isize,
    in_where: bool,
}

/// Scan one line carrying multi-line lexical state (`/* ... */`, `"""`/`'''`,
/// `` `...` ``, Rust raw strings) and tracking brace/paren/angle depths.
/// Returns `(ends_semi, ends_colon, ends_continuation)`.
fn scan_code_line(line: &str, state: &mut BlockScanState, cfg: ScanConfig) -> (bool, bool, bool) {
    let bytes = line.as_bytes();
    let (mut i, mut line_quote) = (0usize, None::<u8>);
    let (mut last, mut prev) = (None::<u8>, None::<u8>);
    let mut record = |b: u8| {
        prev = last;
        last = Some(b);
    };

    while i < bytes.len() {
        let b = bytes[i];
        match state.lex {
            LexState::BlockComment => {
                if b == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    state.lex = LexState::Normal;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            LexState::TripleQuote(q) => {
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if b == q && bytes.get(i + 1) == Some(&q) && bytes.get(i + 2) == Some(&q) {
                    state.lex = LexState::Normal;
                    i += 3;
                } else {
                    i += 1;
                }
                continue;
            }
            LexState::TemplateLiteral => {
                if cfg.escape_backtick && b == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else if b == b'`' {
                    state.lex = LexState::Normal;
                    i += 1;
                } else {
                    i += 1;
                }
                continue;
            }
            LexState::RustRawString(hashes) => {
                if b == b'"'
                    && i + 1 + hashes <= bytes.len()
                    && bytes[i + 1..i + 1 + hashes].iter().all(|&c| c == b'#')
                {
                    state.lex = LexState::Normal;
                    i += 1 + hashes;
                } else {
                    i += 1;
                }
                continue;
            }
            LexState::Normal => {}
        }

        if let Some(q) = line_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
            } else {
                if b == q {
                    line_quote = None;
                }
                i += 1;
            }
            continue;
        }

        if b == b'/' && bytes.get(i + 1) == Some(&b'/')
            || b == b'#' && cfg.is_hash_comment(bytes, i)
        {
            break;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            state.lex = LexState::BlockComment;
            i += 2;
            continue;
        }
        if cfg.hash != HashMode::Always {
            if let Some((next_i, hashes)) = try_rust_raw_string(bytes, i) {
                state.lex = LexState::RustRawString(hashes);
                record(b'"');
                i = next_i;
                continue;
            }
        }
        if (b == b'"' || b == b'\'') && bytes.get(i + 1) == Some(&b) && bytes.get(i + 2) == Some(&b)
        {
            state.lex = LexState::TripleQuote(b);
            record(b);
            i += 3;
            continue;
        }
        if b == b'`' || b == b'"' {
            if b == b'`' {
                state.lex = LexState::TemplateLiteral;
            } else {
                line_quote = Some(b'"');
            }
            record(b);
            i += 1;
            continue;
        }
        if b == b'\'' {
            let prev_raw = i.checked_sub(1).map(|p| bytes[p]);
            if bytes.get(i + 1) == Some(&b'\\') {
                line_quote = Some(b'\'');
            } else if bytes.get(i + 2) == Some(&b'\'') {
                record(b'\'');
                i += 3;
                continue;
            } else if !matches!(prev_raw, Some(b'<') | Some(b'&')) {
                let mut j = i + 1;
                while j < bytes.len() {
                    if bytes[j] == b'\\' {
                        j += 2;
                    } else if bytes[j] == b'\'' {
                        line_quote = Some(b'\'');
                        break;
                    } else {
                        j += 1;
                    }
                }
            }
            record(b'\'');
            i += 1;
            continue;
        }

        let (prev_raw, next_raw) = (
            i.checked_sub(1).map(|p| bytes[p]),
            bytes.get(i + 1).copied(),
        );
        match b {
            b'(' | b'[' => state.paren_depth += 1,
            b')' | b']' => state.paren_depth -= 1,
            b'{' if state.body_opened => state.body_brace_depth += 1,
            b'{' if state.paren_depth > 0 => state.param_brace_depth += 1,
            b'{' => {
                state.body_opened = true;
                state.body_brace_depth = 1;
                state.in_where = false;
                state.angle_depth = 0;
            }
            b'}' if state.body_opened || state.paren_depth <= 0 => state.body_brace_depth -= 1,
            b'}' => state.param_brace_depth -= 1,
            b'<' if !state.body_opened
                && state.paren_depth == 0
                && next_raw != Some(b'=')
                && next_raw != Some(b'<')
                && prev_raw != Some(b'<')
                && !(prev_raw == Some(b' ') && next_raw == Some(b' ')) =>
            {
                state.angle_depth += 1;
            }
            b'>' if !state.body_opened
                && state.paren_depth == 0
                && !matches!(prev_raw, Some(b'-' | b'='))
                && next_raw != Some(b'=')
                && state.angle_depth > 0 =>
            {
                state.angle_depth -= 1;
            }
            _ => {}
        }
        if !b.is_ascii_whitespace() {
            record(b);
        }
        i += 1;
    }

    let ends_arrow = matches!((prev, last), (Some(b'-' | b'='), Some(b'>')));
    (
        last == Some(b';'),
        last == Some(b':') && prev != Some(b':'),
        ends_arrow || matches!(last, Some(b',' | b'<' | b'=' | b'+' | b'&' | b'|')),
    )
}

fn indent_width(line: &str) -> usize {
    line.bytes()
        .take_while(|b| matches!(b, b' ' | b'\t'))
        .map(|b| if b == b'\t' { 4 } else { 1 })
        .sum()
}

fn starts_with_kw(line: &str, kw: &str) -> bool {
    line.trim_start()
        .strip_prefix(kw)
        .is_some_and(|r| r.starts_with(char::is_whitespace))
}

fn is_python_def_line(line: &str) -> bool {
    let t = line.trim_start();
    starts_with_kw(t, "def")
        || t.strip_prefix("async")
            .is_some_and(|r| r.starts_with(char::is_whitespace) && starts_with_kw(r, "def"))
}

fn expand_symbol_block(
    lines: &[&str],
    start_idx: usize,
    name: &str,
    mut cfg: ScanConfig,
) -> Result<usize> {
    let py_def = is_python_def_line(lines[start_idx]);
    if cfg.hash == HashMode::Auto && py_def {
        cfg.hash = HashMode::Always;
    }
    let py_decl = py_def || (cfg.python_blocks && starts_with_kw(lines[start_idx], "class"));
    let (mut state, mut last_continued) = (BlockScanState::default(), false);

    for (idx, line) in lines.iter().enumerate().skip(start_idx) {
        let (ends_semi, ends_colon, ends_cont) = scan_code_line(line, &mut state, cfg);
        if state.body_opened {
            if state.body_brace_depth <= 0
                && state.paren_depth == 0
                && state.param_brace_depth == 0
                && state.lex == LexState::Normal
            {
                return Ok(idx);
            }
            continue;
        }
        if state.lex != LexState::Normal {
            continue;
        }
        state.in_where |= line.trim_start().starts_with("where");
        if state.paren_depth <= 0 {
            if state.paren_depth < 0 || state.param_brace_depth != 0 || state.body_brace_depth < 0 {
                bail!("unbalanced delimiters in symbol `{name}`");
            }
            if ends_colon && !state.in_where && py_decl {
                let base = indent_width(lines[start_idx]);
                let mut last = idx;
                for (j, body) in lines.iter().enumerate().skip(idx + 1) {
                    let started_multiline = state.lex != LexState::Normal;
                    if !started_multiline && !body.trim().is_empty() && indent_width(body) <= base {
                        break;
                    }
                    scan_code_line(body, &mut state, cfg);
                    if started_multiline || !body.trim().is_empty() {
                        last = j;
                    }
                }
                check_balanced(&state, name, false)?;
                return Ok(last);
            }
            if ends_semi {
                return Ok(idx);
            }
            let next = lines[idx + 1..]
                .iter()
                .map(|l| l.trim())
                .find(|l| !l.is_empty())
                .unwrap_or("");
            let next_cont = [
                "{",
                "where",
                "->",
                "=>",
                ">",
                ":",
                "extends",
                "implements",
                "|",
                "&",
            ]
            .iter()
            .any(|p| next.starts_with(p));
            if state.in_where || state.angle_depth > 0 || ends_cont || ends_colon || next_cont {
                last_continued = true;
                continue;
            }
            return Ok(idx);
        }
    }

    check_balanced(&state, name, last_continued)?;
    Ok(lines.len().saturating_sub(1))
}

fn check_balanced(state: &BlockScanState, name: &str, last_continued: bool) -> Result<()> {
    if state.lex != LexState::Normal {
        bail!("unterminated string or comment in symbol `{name}`");
    }
    if state.body_brace_depth != 0 || state.param_brace_depth != 0 {
        bail!("unbalanced braces in symbol `{name}`");
    }
    if state.paren_depth != 0 {
        bail!("unbalanced parentheses in symbol `{name}`");
    }
    if state.in_where || state.angle_depth > 0 || last_continued {
        bail!("unterminated declaration for symbol `{name}`");
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct Meta {
    pub provider: String,
    pub model: String,
    pub diffusion: bool,
    pub latency_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fell_back_from: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cached: bool,
}

impl From<&Completion> for Meta {
    fn from(c: &Completion) -> Self {
        Self {
            provider: c.provider.clone(),
            model: c.model.clone(),
            diffusion: c.diffusion,
            latency_ms: c.latency_ms,
            tokens_per_sec: c.tokens_per_sec().map(|t| (t * 10.0).round() / 10.0),
            usage: c.usage.clone(),
            fell_back_from: c.fell_back_from.clone(),
            cached: c.cached,
        }
    }
}

/// Error carrying completion metadata from provider calls that finished before
/// a post-LLM check or sibling marker failed.
#[derive(Debug)]
pub struct TaskError {
    pub message: String,
    pub meta: Meta,
    /// True when the failure is a cut-off (`finish_reason=length`) completion.
    pub truncated: bool,
}

impl TaskError {
    pub fn new(message: impl Into<String>, meta: Meta) -> Self {
        Self {
            message: message.into(),
            meta,
            truncated: false,
        }
    }

    pub fn truncated(message: impl Into<String>, meta: Meta) -> Self {
        Self {
            truncated: true,
            ..Self::new(message, meta)
        }
    }
}

impl std::fmt::Display for TaskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TaskError {}

pub(crate) fn error_meta(err: &anyhow::Error) -> Option<&Meta> {
    err.downcast_ref::<TaskError>().map(|e| &e.meta)
}

/// The most completion tokens a request asks for unless told otherwise.
const MAX_COMPLETION_TOKENS: u32 = 32_000;
/// A patch holds only what changes; one longer than this is a rewrite.
const MAX_PATCH_TOKENS: u32 = 8_192;

/// Whether rewriting `original` as a whole needs more than one answer can hold.
fn too_long_to_rewrite(original: &str) -> bool {
    // Same estimate as `completion_budget`, without the room to grow.
    original.len() as f64 / 3.5 > f64::from(MAX_COMPLETION_TOKENS)
}

fn completion_budget(input: &str, floor: u32) -> u32 {
    // ~3.5 chars/token, plus headroom for growth; capped to something servers accept.
    let est = (input.len() as f64 / 3.5 * 1.5) as u32 + 256;
    est.clamp(floor, MAX_COMPLETION_TOKENS)
}

// ---------------------------------------------------------------- gen

/// A validated, compiled JSON Schema paired with its original JSON value and
/// pre-formatted pretty-printed representation for prompt embedding.
#[derive(Debug, Clone)]
pub struct CompiledSchema {
    value: Arc<Value>,
    validator: Arc<jsonschema::Validator>,
    pretty: Arc<str>,
}

impl CompiledSchema {
    /// Validate and compile a JSON Schema value once, caching both the
    /// compiled validator and pretty-printed JSON prompt representation.
    pub fn from_value(value: Value) -> Result<Self> {
        let validator = compile_schema(&value)?;
        let pretty = serde_json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string());
        Ok(Self {
            value: Arc::new(value),
            validator: Arc::new(validator),
            pretty: Arc::from(pretty),
        })
    }

    pub fn value(&self) -> &Value {
        &self.value
    }

    pub fn validator(&self) -> &jsonschema::Validator {
        &self.validator
    }

    pub fn pretty(&self) -> &str {
        &self.pretty
    }

    #[cfg(test)]
    pub(crate) fn validator_arc(&self) -> &Arc<jsonschema::Validator> {
        &self.validator
    }

    #[cfg(test)]
    pub(crate) fn pretty_arc(&self) -> &Arc<str> {
        &self.pretty
    }
}

pub struct GenRequest {
    pub prompt: String,
    pub system: Option<String>,
    pub instructions: Option<String>,
    pub context: Vec<(String, String)>,
    pub history: Vec<Message>,
    pub code_only: bool,
    pub schema: Option<CompiledSchema>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct GenResult {
    pub output: String,
    pub truncated: bool,
    pub meta: Meta,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("model output was cut off (finish_reason=length); refusing truncated JSON")]
pub struct TruncatedError;

#[derive(Debug, Clone, thiserror::Error)]
#[error("{0}")]
pub(crate) struct TruncatedMessage(pub String);

#[cfg(test)]
thread_local! {
    static SCHEMA_COMPILE_COUNT: std::cell::RefCell<Arc<std::sync::atomic::AtomicUsize>> =
        std::cell::RefCell::new(Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    static EXTRACT_JSON_PARSE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_schema_compile_count() {
    SCHEMA_COMPILE_COUNT.with(|c| {
        c.replace(Arc::new(std::sync::atomic::AtomicUsize::new(0)));
    });
}

#[cfg(test)]
pub(crate) fn schema_compile_count() -> usize {
    SCHEMA_COMPILE_COUNT.with(|c| c.borrow().load(std::sync::atomic::Ordering::SeqCst))
}

#[cfg(test)]
fn reset_extract_json_parse_count() {
    EXTRACT_JSON_PARSE_COUNT.with(|c| c.set(0));
}

#[cfg(test)]
fn extract_json_parse_count() -> usize {
    EXTRACT_JSON_PARSE_COUNT.with(std::cell::Cell::get)
}

/// Compile a JSON Schema value using Draft 2020-12 by default (with external
/// network/file resolution disabled at the crate level).
pub fn compile_schema(schema: &Value) -> Result<jsonschema::Validator> {
    #[cfg(test)]
    SCHEMA_COMPILE_COUNT.with(|c| {
        c.borrow().fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    });

    if !schema.is_object() {
        bail!("schema must be a JSON object");
    }
    jsonschema::validator_for(schema).map_err(|e| anyhow!("invalid JSON schema: {e}"))
}

/// A JSON Schema supplied either as an inline JSON object or as a string
/// (file path or inline JSON object string), resolved through [`load_schema`].
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum SchemaInput {
    Object(serde_json::Map<String, Value>),
    String(String),
}

impl<'de> Deserialize<'de> for SchemaInput {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        match Value::deserialize(deserializer)? {
            Value::Object(map) => Ok(Self::Object(map)),
            Value::String(s) => Ok(Self::String(s)),
            _ => Err(serde::de::Error::custom(
                "must be a JSON object or path to a JSON schema file",
            )),
        }
    }
}

impl SchemaInput {
    /// Resolve this input into a validated JSON Schema object via [`load_schema`].
    pub fn resolve(self) -> Result<Value> {
        match self {
            Self::Object(map) => {
                let v = Value::Object(map);
                compile_schema(&v)?;
                Ok(v)
            }
            Self::String(s) => load_schema(&s),
        }
    }

    /// Resolve this input into a reusable [`CompiledSchema`].
    pub fn resolve_compiled(self) -> Result<CompiledSchema> {
        match self {
            Self::Object(map) => CompiledSchema::from_value(Value::Object(map)),
            Self::String(s) => load_compiled_schema(&s),
        }
    }

    /// Resolve this input into a reusable [`CompiledSchema`] on Tokio's blocking pool.
    pub async fn resolve_compiled_async(self) -> Result<CompiledSchema> {
        #[cfg(test)]
        let counter = SCHEMA_COMPILE_COUNT.with(|c| Arc::clone(&c.borrow()));
        tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            {
                struct Restore(Option<Arc<std::sync::atomic::AtomicUsize>>);
                impl Drop for Restore {
                    fn drop(&mut self) {
                        if let Some(prev) = self.0.take() {
                            SCHEMA_COMPILE_COUNT.with(|c| {
                                c.replace(prev);
                            });
                        }
                    }
                }
                let prev = SCHEMA_COMPILE_COUNT.with(|c| c.replace(counter));
                let _restore = Restore(Some(prev));
                self.resolve_compiled()
            }
            #[cfg(not(test))]
            {
                self.resolve_compiled()
            }
        })
        .await
        .context("schema resolution task panicked")?
    }
}

fn read_schema_value(input: &str) -> Result<Value> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        bail!("schema cannot be empty");
    }
    let value: Value = if trimmed.starts_with('{') {
        serde_json::from_str(trimmed).context("invalid JSON schema")?
    } else {
        let path = Path::new(input);
        if path.exists() {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading schema file `{input}`"))?;
            serde_json::from_str(&text)
                .with_context(|| format!("invalid JSON in schema file `{input}`"))?
        } else if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            v
        } else {
            bail!("schema file `{input}` not found (and input is not a JSON object)");
        }
    };
    Ok(value)
}

/// Load and compile a JSON Schema from an inline JSON object string or a file path.
pub fn load_schema(input: &str) -> Result<Value> {
    let value = read_schema_value(input)?;
    compile_schema(&value)?;
    Ok(value)
}

/// Load and compile a JSON Schema from an inline JSON object string or a file
/// path, returning a reusable [`CompiledSchema`].
pub fn load_compiled_schema(input: &str) -> Result<CompiledSchema> {
    let value = read_schema_value(input)?;
    CompiledSchema::from_value(value)
}

fn parse_json_value(s: &str) -> std::result::Result<Value, serde_json::Error> {
    #[cfg(test)]
    EXTRACT_JSON_PARSE_COUNT.with(|c| c.set(c.get() + 1));

    serde_json::from_str::<Value>(s)
}

fn extract_json_with_value(raw: &str) -> Result<(String, Value)> {
    let stripped = strip_think(raw);
    let trimmed = stripped.trim();
    if trimmed.is_empty() {
        bail!("model returned empty output when JSON was expected");
    }
    let first_err = match parse_json_value(trimmed) {
        Ok(value) => return Ok((trimmed.to_string(), value)),
        Err(err) => err,
    };
    let fenced = extract_code(raw);
    let candidate = fenced.trim();
    if !candidate.is_empty() && candidate != trimmed {
        match parse_json_value(candidate) {
            Ok(value) => return Ok((candidate.to_string(), value)),
            Err(e) => bail!("model did not return valid JSON: {e}"),
        }
    }
    bail!("model did not return valid JSON: {first_err}");
}

pub fn extract_json(raw: &str) -> Result<String> {
    extract_json_with_value(raw).map(|(extracted, _)| extracted)
}

/// Extract JSON from raw model output and validate it against a compiled schema.
pub fn extract_and_validate_json(raw: &str, validator: &jsonschema::Validator) -> Result<String> {
    let (extracted, parsed) = extract_json_with_value(raw)?;
    if let Err(err) = validator.validate(&parsed) {
        let path = err.instance_path().as_str();
        let loc = if path.is_empty() { "/" } else { path };
        bail!("model JSON does not match schema at {loc}: {err}");
    }
    Ok(extracted)
}

pub fn prepare_gen(req: &GenRequest) -> (Vec<Message>, ChatOptions) {
    let context: Vec<(&str, &str)> = req
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    prepare_gen_with_context(req, &context)
}

pub(crate) fn prepare_gen_with_context(
    req: &GenRequest,
    context: &[(&str, &str)],
) -> (Vec<Message>, ChatOptions) {
    let mut user = String::new();
    let fence = fence_around(context.iter().map(|(_, b)| *b));
    for (path, body) in context {
        user.push_str(&format!("File `{path}`:\n{fence}\n{body}\n{fence}\n\n"));
    }
    user.push_str(&req.prompt);
    if req.code_only {
        user.push_str("\n\nRespond with code only, in a single fenced code block.");
    } else if let Some(schema) = &req.schema {
        let schema_json = schema.pretty();
        user.push_str(&format!(
            "\n\nRespond with valid JSON only, matching this JSON Schema, with no surrounding prose or markdown:\n```json\n{schema_json}\n```"
        ));
    }
    let mut messages = Vec::with_capacity(req.history.len() + 2);
    if let Some(s) = compose_system(None, req.instructions.as_deref(), req.system.as_deref()) {
        messages.push(Message::system(s));
    }
    messages.extend(req.history.iter().cloned());
    messages.push(Message::user(user));
    let response_format = req.schema.as_ref().map(|schema| {
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "output",
                "strict": true,
                "schema": schema.value(),
            }
        })
    });
    let opts = ChatOptions {
        max_tokens: Some(req.max_tokens.unwrap_or(4096)),
        temperature: req.temperature,
        response_format,
        ..Default::default()
    };
    (messages, opts)
}

/// [`generate_with_context`] for an answer that becomes a file: cut-off and
/// empty answers are errors, and the text ends in a newline.
pub(crate) async fn generate_file_with_context(
    client: &Client,
    req: &GenRequest,
    context: &[(&str, &str)],
) -> Result<EditOutcome> {
    let res = generate_with_context(client, req, context).await?;
    if res.truncated {
        return Err(TaskError::truncated(crate::OUTPUT_TRUNCATED_MSG, res.meta).into());
    }
    if res.output.trim().is_empty() {
        return Err(TaskError::new("model returned empty output", res.meta).into());
    }
    let mut new_content = res.output;
    if !new_content.ends_with('\n') {
        new_content.push('\n');
    }
    Ok(EditOutcome {
        new_content,
        meta: res.meta,
    })
}

pub async fn generate(client: &Client, req: &GenRequest) -> Result<GenResult> {
    let context: Vec<(&str, &str)> = req
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    generate_with_context(client, req, &context).await
}

pub(crate) async fn generate_with_context(
    client: &Client,
    req: &GenRequest,
    context: &[(&str, &str)],
) -> Result<GenResult> {
    let (messages, opts) = prepare_gen_with_context(req, context);
    let c = client.chat(&messages, &opts).await?;
    let output = if let Some(schema) = &req.schema {
        if c.truncated() {
            return Err(TruncatedError.into());
        }
        extract_and_validate_json(&c.text, schema.validator())?
    } else if req.code_only {
        extract_code(&c.text)
    } else {
        strip_think(&c.text).trim().to_string()
    };
    Ok(GenResult {
        output,
        truncated: c.truncated(),
        meta: Meta::from(&c),
    })
}

/// Stream a generation: `<think>` blocks are filtered out and leading
/// whitespace is dropped before text reaches `sink`. `output` in the result
/// holds the same text that was streamed.
pub async fn generate_stream(
    client: &Client,
    req: &GenRequest,
    sink: &mut (dyn FnMut(&str) + Send),
) -> Result<GenResult> {
    let (messages, opts) = prepare_gen(req);
    struct ThinkSink<'a> {
        filter: ThinkFilter,
        output: String,
        sink: &'a mut (dyn FnMut(&str) + Send),
    }
    impl StreamSink for ThinkSink<'_> {
        fn push(&mut self, delta: &str) -> bool {
            let visible = self.filter.push(delta);
            if visible.is_empty() {
                false
            } else {
                self.output.push_str(&visible);
                (self.sink)(&visible);
                true
            }
        }

        fn reset(&mut self) {
            self.filter.reset();
        }
    }
    let mut think_sink = ThinkSink {
        filter: ThinkFilter::default(),
        output: String::new(),
        sink,
    };
    let c = client
        .chat_stream(&messages, &opts, &mut think_sink)
        .await?;
    let rest = think_sink.filter.finish();
    if !rest.is_empty() {
        think_sink.output.push_str(&rest);
        (think_sink.sink)(&rest);
    }
    Ok(GenResult {
        output: think_sink.output,
        truncated: c.truncated(),
        meta: Meta::from(&c),
    })
}

/// Incremental `<think>…</think>` remover for streamed text. Tags may be
/// split across deltas; an unclosed block hides the rest of the stream,
/// matching [`strip_think`]. Leading whitespace of the visible text is dropped.
#[derive(Default)]
pub struct ThinkFilter {
    pending: String,
    in_think: bool,
    started: bool,
}

impl ThinkFilter {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    /// Feed a delta; returns the text that is now safe to show.
    pub fn push(&mut self, delta: &str) -> String {
        self.pending.push_str(delta);
        let mut out = String::new();
        loop {
            let tag = if self.in_think {
                Self::CLOSE
            } else {
                Self::OPEN
            };
            if let Some(pos) = self.pending.find(tag) {
                if !self.in_think {
                    out.push_str(&self.pending[..pos]);
                }
                self.pending.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                continue;
            }
            // Hold back a suffix that could be the start of `tag`.
            let keep = (1..tag.len())
                .rev()
                .find(|&k| self.pending.ends_with(&tag[..k]))
                .unwrap_or(0);
            let cut = self.pending.len() - keep;
            if !self.in_think {
                out.push_str(&self.pending[..cut]);
            }
            self.pending.drain(..cut);
            break;
        }
        self.visible(out)
    }

    /// Clear all buffered state before retrying with a fallback provider.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.in_think = false;
        self.started = false;
    }

    /// Flush whatever is held back at the end of the stream.
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.pending);
        if self.in_think {
            String::new()
        } else {
            self.visible(rest)
        }
    }

    fn visible(&mut self, text: String) -> String {
        if self.started {
            return text;
        }
        let trimmed = text.trim_start();
        if !trimmed.is_empty() {
            self.started = true;
        }
        trimmed.to_string()
    }
}

// ---------------------------------------------------------------- edit

pub struct EditRequest<'a> {
    pub path: &'a Path,
    pub original: &'a str,
    pub instruction: &'a str,
    pub range: Option<LineRange>,
    pub context: &'a [(String, String)],
    pub instructions: Option<&'a str>,
    pub system: Option<&'a str>,
    pub temperature: Option<f32>,
    /// Completion cap; defaults to a budget sized from the region being rewritten.
    pub max_tokens: Option<u32>,
    /// Bypass post-merge safety guards (placeholder markers, truncation, dropped imports).
    pub skip_safety_guards: bool,
    /// Ask for SEARCH/REPLACE blocks instead of the whole file. Files too long
    /// to rewrite in one answer are patched either way.
    pub patch: bool,
}

const GUARD_HINT: &str =
    "file left untouched. Try --lines, --regex, or --symbol, or pass --no-edit-guards \
     (skip_safety_guards: true) to override.";

fn is_placeholder_comment(line: &str) -> bool {
    static RE_ELLIPSIS_FIRST: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(
            r"(?i)^\s*(?://|#|/\*|--|<!--)\s*(?:\.{3}|…)\s*[(\[]?\s*(?:existing|rest|remaining|unchanged|omitted|elided|other|more|previous|original|same|keep|snip|truncated|code|file|content|methods|functions|imports|implementation)\b",
        )
        .expect("valid placeholder regex")
    });
    static RE_KEYWORD_FIRST: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(
            r"(?i)^\s*(?://|#|/\*|--|<!--)\s*[(\[]?\s*(?:existing\s+code|rest\s+of\s+(?:the\s+)?(?:file|code)|remaining\s+(?:code|file|lines|methods|functions)|unchanged\s+(?:code|lines)|code\s+(?:omitted|unchanged|elided|truncated))\s*[)\]]?\s*(?:\.{3}|…|\*/|-->|$)",
        )
        .expect("valid placeholder regex")
    });
    RE_ELLIPSIS_FIRST.is_match(line) || RE_KEYWORD_FIRST.is_match(line)
}

fn introduced_placeholder_marker(original: &str, new_content: &str) -> Option<String> {
    let mut orig_counts: HashMap<String, usize> = HashMap::new();
    for line in original.lines().filter(|l| is_placeholder_comment(l)) {
        *orig_counts
            .entry(line.trim().to_ascii_lowercase())
            .or_insert(0) += 1;
    }
    let mut new_counts: HashMap<String, usize> = HashMap::new();
    for line in new_content.lines().filter(|l| is_placeholder_comment(l)) {
        let key = line.trim().to_ascii_lowercase();
        let count = new_counts.entry(key.clone()).or_insert(0);
        *count += 1;
        if *count > orig_counts.get(&key).copied().unwrap_or(0) {
            return Some(line.trim().to_string());
        }
    }
    None
}

fn top_level_import_count(path: &Path, content: &str) -> Option<usize> {
    static RE_RS: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(r"^(?:pub(?:\([^)]*\))?\s+)?(?:use|extern\s+crate)\s+")
            .expect("valid rs import regex")
    });
    static RE_JS: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(r"^(?:import\s+|(?:const|let|var)\s+.+=\s*require\s*\()")
            .expect("valid js import regex")
    });
    static RE_PY: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(r"^(?:import\s+|from\s+\S+\s+import\s+)")
            .expect("valid py import regex")
    });
    static RE_GO: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(r"^import(?:\s+|\()").expect("valid go import regex")
    });
    static RE_JAVA: LazyLock<regex_lite::Regex> =
        LazyLock::new(|| regex_lite::Regex::new(r"^import\s+").expect("valid java import regex"));

    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let re = match ext.as_str() {
        "rs" => &*RE_RS,
        "ts" | "tsx" | "js" | "jsx" => &*RE_JS,
        "py" => &*RE_PY,
        "go" => &*RE_GO,
        "java" => &*RE_JAVA,
        _ => return None,
    };
    Some(content.lines().filter(|l| re.is_match(l)).count())
}

fn instruction_mentions_removing_imports(instruction: &str) -> bool {
    static RE_IMPORT: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(
            r"(?i)\b(?:imports?|use\s+(?:statements?|declarations?|items?|lines?)|unused\s+uses?|extern\s+crate|requires?|dependenc(?:y|ies))\b",
        )
        .expect("valid import intent regex")
    });
    static RE_REMOVE: LazyLock<regex_lite::Regex> = LazyLock::new(|| {
        regex_lite::Regex::new(
            r"(?i)\b(?:remov\w*|delet\w*|drop\w*|strip\w*|clean\w*|prun\w*|unused|clear\w*|eliminat\w*)\b",
        )
        .expect("valid removal intent regex")
    });
    RE_IMPORT.is_match(instruction) && RE_REMOVE.is_match(instruction)
}

fn check_edit_guards(req: &EditRequest<'_>, new_content: &str) -> Result<()> {
    let display = req.path.display();
    if let Some(marker) = introduced_placeholder_marker(req.original, new_content) {
        bail!(
            "{display}: edit safety guard (placeholder marker) rejected output introducing `{marker}`; {GUARD_HINT}"
        );
    }
    if may_contain_fences(req.path, req.original)
        && fences_balanced(req.original)
        && !fences_balanced(new_content)
    {
        bail!(
            "{display}: edit safety guard (unclosed code block) rejected output that leaves a ``` block open; {GUARD_HINT}"
        );
    }
    if req.range.is_some() {
        return Ok(());
    }

    let orig_lines = req.original.lines().count();
    let orig_chars = req.original.chars().count();
    if orig_lines >= 20 && orig_chars >= 400 {
        let new_lines = new_content.lines().count();
        let new_chars = new_content.chars().count();
        let lost_chars = orig_chars.saturating_sub(new_chars);
        let lost_lines = orig_lines.saturating_sub(new_lines);
        if lost_chars * 100 > orig_chars * 60 && lost_lines * 100 > orig_lines * 50 {
            let char_pct = (lost_chars * 100) / orig_chars;
            let line_pct = (lost_lines * 100) / orig_lines;
            bail!(
                "{display}: edit safety guard (truncation) rejected output that lost {char_pct}% of characters and {line_pct}% of lines ({orig_lines} -> {new_lines} lines); {GUARD_HINT}"
            );
        }
    }

    if let Some(orig_imports) = top_level_import_count(req.path, req.original) {
        if orig_imports > 0 && !instruction_mentions_removing_imports(req.instruction) {
            let new_imports = top_level_import_count(req.path, new_content).unwrap_or(0);
            if new_imports == 0 {
                bail!(
                    "{display}: edit safety guard (dropped imports) rejected output that removed all {orig_imports} top-level import/use statement(s); {GUARD_HINT}"
                );
            }
        }
    }

    Ok(())
}

#[derive(Debug, Serialize)]
pub struct EditOutcome {
    pub new_content: String,
    pub meta: Meta,
}

/// The fence for every section of an edit or fill prompt.
fn prompt_fence(context: &[(&str, &str)], original: &str, fenced: bool) -> String {
    let bodies = context.iter().map(|(_, b)| *b);
    let fence = fence_around(bodies.chain(std::iter::once(original)));
    if fenced && fence.len() < 4 {
        "`".repeat(4)
    } else {
        fence
    }
}

fn context_block(context: &[(&str, &str)], fence: &str) -> String {
    let mut s = String::new();
    for (path, body) in context {
        s.push_str(&format!(
            "Reference file `{path}` (read-only):\n{fence}\n{body}\n{fence}\n\n"
        ));
    }
    s
}

/// Lines before and after an edited region.
type Splice<'a> = (Vec<&'a str>, Vec<&'a str>);

pub struct PreparedEdit<'a> {
    pub messages: Vec<Message>,
    pub opts: ChatOptions,
    pub range: Option<LineRange>,
    splice: Option<Splice<'a>>,
    /// The answer may hold Markdown fences of its own.
    fenced: bool,
    /// The answer is a list of SEARCH/REPLACE blocks.
    pub patch: bool,
}

pub fn prepare_edit<'a>(req: &EditRequest<'a>) -> Result<PreparedEdit<'a>> {
    let context: Vec<(&str, &str)> = req
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    prepare_edit_with_context(req, &context)
}

pub(crate) fn prepare_edit_with_context<'a>(
    req: &EditRequest<'a>,
    context: &[(&str, &str)],
) -> Result<PreparedEdit<'a>> {
    let display = req.path.display().to_string();
    let lang = fence_lang(req.path);
    let fenced = may_contain_fences(req.path, req.original);
    let fence = prompt_fence(context, req.original, fenced);
    let ctx = context_block(context, &fence);

    let patch = req.range.is_none() && (req.patch || too_long_to_rewrite(req.original));
    let (mut user, splice, budget): (String, Option<Splice<'a>>, u32) = match req.range {
        None if patch => (
            format!(
                "{ctx}File `{display}`:\n{fence}{lang}\n{}\n{fence}\n\nInstruction: {}\n\n{}",
                req.original.trim_end_matches(['\r', '\n']),
                req.instruction,
                patch::RULES
            ),
            None,
            completion_budget(req.original, 1024).min(MAX_PATCH_TOKENS),
        ),
        None => (
            format!(
                "{ctx}File `{display}`:\n{fence}{lang}\n{}\n{fence}\n\nInstruction: {}\n\n\
                 Return the entire updated file.",
                req.original.trim_end_matches(['\r', '\n']),
                req.instruction
            ),
            None,
            completion_budget(req.original, 1024),
        ),
        Some(r) => {
            let lines: Vec<&str> = req.original.lines().collect();
            if r.end > lines.len() {
                bail!(
                    "{display}: range {}:{} is past end of file ({} lines)",
                    r.start,
                    r.end,
                    lines.len()
                );
            }
            let before = lines[..r.start - 1].to_vec();
            let region = lines[r.start - 1..r.end].join("\n");
            let after = lines[r.end..].to_vec();
            let budget = completion_budget(&region, 1024);
            (
                format!(
                    "{ctx}File `{display}`, code before the region:\n{fence}{lang}\n{}\n{fence}\n\n\
                     REGION to rewrite (lines {}-{}):\n{fence}{lang}\n{region}\n{fence}\n\n\
                     Code after the region:\n{fence}{lang}\n{}\n{fence}\n\nInstruction: {}\n\n\
                     Return only the rewritten REGION.",
                    before.join("\n"),
                    r.start,
                    r.end,
                    after.join("\n"),
                    req.instruction
                ),
                Some((before, after)),
                budget,
            )
        }
    };

    if fenced && !patch {
        user.push_str(&answer_fence_rule(&fence));
    }
    let opts = ChatOptions {
        max_tokens: Some(req.max_tokens.unwrap_or(budget)),
        temperature: Some(req.temperature.unwrap_or(0.0)),
        ..Default::default()
    };
    let system = compose_system(
        Some(if patch { PATCH_SYSTEM } else { EDIT_SYSTEM }),
        req.instructions,
        req.system,
    )
    .expect("the base system prompt is always present");
    Ok(PreparedEdit {
        messages: vec![Message::system(system), Message::user(user)],
        opts,
        range: req.range,
        splice,
        fenced,
        patch,
    })
}

pub async fn edit(client: &Client, req: &EditRequest<'_>) -> Result<EditOutcome> {
    let context: Vec<(&str, &str)> = req
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    edit_with_context(client, req, &context).await
}

pub(crate) async fn edit_with_context(
    client: &Client,
    req: &EditRequest<'_>,
    context: &[(&str, &str)],
) -> Result<EditOutcome> {
    let display = req.path.display().to_string();
    let prepared = prepare_edit_with_context(req, context)?;
    if prepared.patch {
        return patch_edit(client, req, prepared).await;
    }
    let c = client.chat(&prepared.messages, &prepared.opts).await?;
    let meta = Meta::from(&c);
    if c.truncated() {
        return Err(TaskError::truncated(
            format!("{display}: model output was cut off (finish_reason=length); file left untouched. Try --lines, --regex, or --symbol."),
            meta,
        )
        .into());
    }
    let region = match &prepared.splice {
        None => req.original.to_string(),
        Some((before, after)) => {
            let lines: Vec<&str> = req.original.lines().collect();
            lines[before.len()..lines.len() - after.len()].join("\n")
        }
    };
    let body = extract_file_code(&c.text, &region, prepared.fenced);
    if body.trim().is_empty() && !req.original.trim().is_empty() && prepared.splice.is_none() {
        return Err(TaskError::new(
            format!("{display}: model returned an empty file; refusing to apply"),
            meta,
        )
        .into());
    }
    let eol = detect_line_ending(req.original);
    let body = normalize_line_endings(&body, eol);
    let new_content = match prepared.splice {
        None => match_trailing_newline(req.original, body),
        Some((before, after)) => {
            let mut parts: Vec<String> = before.iter().map(|s| s.to_string()).collect();
            if !body.is_empty() {
                parts.push(body);
            }
            parts.extend(after.iter().map(|s| s.to_string()));
            match_trailing_newline(req.original, parts.join(eol))
        }
    };
    if !req.skip_safety_guards {
        if let Err(e) = check_edit_guards(req, &new_content) {
            return Err(TaskError::new(format!("{e:#}"), meta).into());
        }
    }
    Ok(EditOutcome { new_content, meta })
}

/// Apply a SEARCH/REPLACE answer. A block that does not fit the file gets one
/// more try, with the reason, before the edit fails.
async fn patch_edit(
    client: &Client,
    req: &EditRequest<'_>,
    prepared: PreparedEdit<'_>,
) -> Result<EditOutcome> {
    let display = req.path.display();
    let mut messages = prepared.messages;
    let mut completions: Vec<Completion> = Vec::new();
    loop {
        let c = match client.chat(&messages, &prepared.opts).await {
            Ok(c) => c,
            Err(e) if completions.is_empty() => return Err(e.into()),
            Err(e) => {
                return Err(TaskError::new(format!("{e:#}"), aggregate_meta(&completions)).into())
            }
        };
        let answer = strip_think(&c.text);
        let truncated = c.truncated();
        completions.push(c);
        if truncated {
            return Err(TaskError::truncated(
                format!("{display}: model output was cut off (finish_reason=length); file left untouched. Raise --max-tokens, or narrow the edit with --lines, --regex, or --symbol."),
                aggregate_meta(&completions),
            )
            .into());
        }
        let applied = patch::parse(&answer).and_then(|blocks| {
            if blocks.is_empty() {
                Ok(None)
            } else {
                patch::apply(req.original, &blocks).map(Some)
            }
        });
        let meta = aggregate_meta(&completions);
        match applied {
            Ok(None) => {
                return Ok(EditOutcome {
                    new_content: req.original.to_string(),
                    meta,
                })
            }
            Ok(Some(text)) => {
                let eol = detect_line_ending(req.original);
                let new_content =
                    match_trailing_newline(req.original, normalize_line_endings(&text, eol));
                if !req.skip_safety_guards {
                    if let Err(e) = check_edit_guards(req, &new_content) {
                        return Err(TaskError::new(format!("{e:#}"), meta).into());
                    }
                }
                return Ok(EditOutcome { new_content, meta });
            }
            Err(e) if completions.len() == 1 => {
                messages.push(Message::assistant(answer));
                messages.push(Message::user(format!(
                    "That could not be applied: {e}. Send all the blocks again, corrected."
                )));
            }
            Err(e) => {
                return Err(TaskError::new(
                    format!("{display}: could not apply the model's patch: {e}; file left untouched. Try --lines, --regex, or --symbol."),
                    meta,
                )
                .into())
            }
        }
    }
}

// ---------------------------------------------------------------- fill

pub struct FillRequest<'a> {
    pub path: &'a Path,
    pub original: &'a str,
    pub marker: &'a str,
    pub hint: Option<&'a str>,
    pub context: &'a [(String, String)],
    pub instructions: Option<&'a str>,
    pub system: Option<&'a str>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct FillOutcome {
    pub new_content: String,
    pub filled: String,
    pub line: usize,
    pub meta: Meta,
}

pub struct PreparedFillHole {
    pub messages: Vec<Message>,
    pub opts: ChatOptions,
    pub line: usize,
    indent: String,
    idx: usize,
}

pub struct PreparedFill<'a> {
    pub holes: Vec<PreparedFillHole>,
    lines: Vec<&'a str>,
    fenced: bool,
}

pub fn prepare_fill<'a>(req: &FillRequest<'a>) -> Result<PreparedFill<'a>> {
    let context: Vec<(&str, &str)> = req
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    prepare_fill_with_context(req, &context)
}

pub(crate) fn prepare_fill_with_context<'a>(
    req: &FillRequest<'a>,
    context: &[(&str, &str)],
) -> Result<PreparedFill<'a>> {
    let display = req.path.display().to_string();
    validate_fill_marker(req.marker).map_err(|e| UsageError::new(format!("{display}: {e}")))?;
    let lines: Vec<&str> = req.original.lines().collect();
    let hits: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains(req.marker))
        .map(|(i, _)| i)
        .collect();
    if hits.is_empty() {
        bail!("{display}: marker `{}` not found", req.marker);
    }

    let lang = fence_lang(req.path);
    let fenced = may_contain_fences(req.path, req.original);
    let fence = prompt_fence(context, req.original, fenced);
    let ctx = context_block(context, &fence);
    let mut holes = Vec::with_capacity(hits.len());
    let system = compose_system(Some(FILL_SYSTEM), req.instructions, req.system)
        .expect("FILL_SYSTEM is always present");
    for idx in hits {
        let line_num = idx + 1;
        let marker_line = lines[idx];
        let (before, after) = marker_line
            .split_once(req.marker)
            .expect("matched line must contain marker");
        if !is_valid_marker_prefix(before) {
            bail!(
                "{display}:{line_num}: marker `{}` must be on its own comment line (found code before marker); move the marker to a standalone line or use `edit`",
                req.marker
            );
        }
        if has_code_after_block_closer(before, after) {
            bail!(
                "{display}:{line_num}: marker `{}` must be on its own comment line (found code after comment closer); move the marker to a standalone line or use `edit`",
                req.marker
            );
        }
        let indent: String = marker_line
            .chars()
            .take_while(|c| c.is_whitespace())
            .collect();
        let inline_hint = extract_inline_hint(after);
        let hint = req.hint.or(inline_hint);

        let prefix = lines[..idx].join("\n");
        let suffix = lines[idx + 1..].join("\n");
        let mut user = format!(
            "{ctx}File `{display}`.\n\nCode BEFORE the hole:\n{fence}{lang}\n{prefix}\n{fence}\n\n\
             Code AFTER the hole:\n{fence}{lang}\n{suffix}\n{fence}\n\n\
             The hole is at indentation {:?}.",
            indent
        );
        if let Some(h) = hint {
            user.push_str(&format!("\nWhat belongs in the hole: {h}"));
        }
        if fenced {
            user.push_str(&answer_fence_rule(&fence));
        }
        let opts = ChatOptions {
            max_tokens: Some(req.max_tokens.unwrap_or(2048)),
            temperature: Some(req.temperature.unwrap_or(0.0)),
            ..Default::default()
        };
        holes.push(PreparedFillHole {
            messages: vec![Message::system(system.clone()), Message::user(user)],
            opts,
            line: line_num,
            indent,
            idx,
        });
    }
    Ok(PreparedFill {
        holes,
        lines,
        fenced,
    })
}

fn aggregate_meta(completions: &[Completion]) -> Meta {
    if completions.len() == 1 {
        return Meta::from(&completions[0]);
    }
    let first = &completions[0];
    let mut usage = Usage::default();
    let mut latency_ms = 0u64;
    let mut fell_back_from = Vec::new();
    for c in completions {
        usage.add(&c.usage);
        latency_ms = latency_ms.saturating_add(c.latency_ms);
        for provider in &c.fell_back_from {
            if !fell_back_from.contains(provider) {
                fell_back_from.push(provider.clone());
            }
        }
    }
    let tokens_per_sec = if usage.completion_tokens > 0 && latency_ms > 0 {
        let tps = usage.completion_tokens as f64 / (latency_ms as f64 / 1000.0);
        Some((tps * 10.0).round() / 10.0)
    } else {
        None
    };
    Meta {
        provider: first.provider.clone(),
        model: first.model.clone(),
        diffusion: first.diffusion,
        latency_ms,
        tokens_per_sec,
        usage,
        fell_back_from,
        cached: !completions.is_empty() && completions.iter().all(|c| c.cached),
    }
}

pub async fn fill(client: &Client, req: &FillRequest<'_>) -> Result<FillOutcome> {
    let context: Vec<(&str, &str)> = req
        .context
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_str()))
        .collect();
    fill_with_context(
        client,
        req,
        &context,
        crate::ops::RunOptions::default().concurrency,
        None,
    )
    .await
}

pub(crate) async fn fill_with_context(
    client: &Client,
    req: &FillRequest<'_>,
    context: &[(&str, &str)],
    concurrency: usize,
    permits: Option<Arc<Semaphore>>,
) -> Result<FillOutcome> {
    let display = req.path.display().to_string();
    let prepared = prepare_fill_with_context(req, context)?;
    let multi = prepared.holes.len() > 1;
    struct HoleResult {
        completion: Option<Completion>,
        outcome: std::result::Result<String, String>,
        truncated: bool,
        source: Option<anyhow::Error>,
    }

    let hole_results =
        crate::ops::run_unordered_in_order(0..prepared.holes.len(), concurrency, |i| {
            let hole = &prepared.holes[i];
            let fenced = prepared.fenced;
            let display = &display;
            let permits = permits.clone();
            async move {
                let loc = if multi {
                    format!("{display}:{}", hole.line)
                } else {
                    display.clone()
                };
                let _permit = match permits {
                    Some(sem) => Some(sem.acquire_owned().await.expect("semaphore open")),
                    None => None,
                };
                let c = client.chat(&hole.messages, &hole.opts).await;
                drop(_permit);
                let c = match c {
                    Ok(c) => c,
                    Err(e) => {
                        let msg = if multi {
                            format!("{loc}: {e:#}")
                        } else {
                            format!("{e:#}")
                        };
                        return HoleResult {
                            completion: None,
                            outcome: Err(msg),
                            truncated: false,
                            source: Some(e.into()),
                        };
                    }
                };
                if c.truncated() {
                    return HoleResult {
                        completion: Some(c),
                        outcome: Err(format!(
                            "{loc}: fill output was cut off (finish_reason=length); raise --max-tokens"
                        )),
                        truncated: true,
                        source: None,
                    };
                }
                let filled = extract_file_code(&c.text, "", fenced);
                if filled.trim().is_empty() {
                    return HoleResult {
                        completion: Some(c),
                        outcome: Err(format!("{loc}: model returned an empty fill")),
                        truncated: false,
                        source: None,
                    };
                }
                HoleResult {
                    completion: Some(c),
                    outcome: Ok(filled),
                    truncated: false,
                    source: None,
                }
            }
        })
        .await;

    let mut completions = Vec::with_capacity(hole_results.len());
    let mut filled_snippets = Vec::with_capacity(hole_results.len());
    let mut errors = Vec::new();
    let mut any_truncated = false;
    let mut first_source = None;
    for res in hole_results {
        if let Some(c) = res.completion {
            completions.push(c);
        }
        any_truncated |= res.truncated;
        if first_source.is_none() {
            first_source = res.source;
        }
        match res.outcome {
            Ok(filled) => filled_snippets.push(filled),
            Err(msg) => errors.push(msg),
        }
    }

    if !errors.is_empty() {
        let message = errors.join("\n");
        if !completions.is_empty() {
            let meta = aggregate_meta(&completions);
            let err = if any_truncated {
                TaskError::truncated(message, meta)
            } else {
                TaskError::new(message, meta)
            };
            return Err(err.into());
        }
        // A lone provider failure keeps its original error so callers can
        // classify it (rate limit, timeout, budget, ...).
        if let (Some(src), 1) = (first_source, errors.len()) {
            if !multi {
                return Err(src);
            }
        }
        return Err(anyhow!(message));
    }

    let eol = detect_line_ending(req.original);
    let mut parts: Vec<String> = prepared.lines.iter().map(|s| (*s).to_string()).collect();
    let mut normalized_snippets = Vec::with_capacity(filled_snippets.len());
    for (hole, filled) in prepared.holes.iter().zip(filled_snippets.iter()).rev() {
        let replacement = normalize_line_endings(&reindent(filled, &hole.indent), eol);
        parts[hole.idx] = replacement.clone();
        normalized_snippets.push(replacement);
    }
    normalized_snippets.reverse();

    Ok(FillOutcome {
        new_content: match_trailing_newline(req.original, parts.join(eol)),
        filled: normalized_snippets.join(eol),
        line: prepared.holes[0].line,
        meta: aggregate_meta(&completions),
    })
}

/// Comment openers that may precede the marker, alone or followed by a space
/// and more comment text (`// TODO: MERCURY:FILL`).
const MARKER_COMMENT_OPENERS: &[&str] = &[
    "//", "///", "//!", "#", "##", "--", "---", "/*", "/**", "/*!", "<!--", "{/*", "{#", "(*", ";",
    ";;", "%", "%%",
];

fn marker_comment_opener(prefix: &str) -> Option<&'static str> {
    let trimmed = prefix.trim();
    MARKER_COMMENT_OPENERS
        .iter()
        .copied()
        .filter(|op| {
            trimmed == *op
                || trimmed
                    .strip_prefix(op)
                    .is_some_and(|rest| rest.starts_with(char::is_whitespace))
        })
        .max_by_key(|op| op.len())
}

fn is_valid_marker_prefix(prefix: &str) -> bool {
    if prefix.trim().is_empty() {
        return true;
    }
    if marker_comment_opener(prefix).is_none() {
        return false;
    }
    // A block comment that already closed before the marker means the marker
    // sits after code or another comment, not inside a standalone comment.
    block_comment_closer(prefix).is_none_or(|closer| !prefix.contains(closer))
}

fn block_comment_closer(prefix: &str) -> Option<&'static str> {
    match marker_comment_opener(prefix)? {
        "/*" | "/**" | "/*!" => Some("*/"),
        "<!--" => Some("-->"),
        "{/*" => Some("*/}"),
        "{#" => Some("#}"),
        "(*" => Some("*)"),
        _ => None,
    }
}

fn has_code_after_block_closer(before: &str, after: &str) -> bool {
    let Some(closer) = block_comment_closer(before) else {
        return false;
    };
    let Some((_, trailing)) = after.split_once(closer) else {
        return false;
    };
    !trailing.trim().is_empty()
}

fn extract_inline_hint(after_marker: &str) -> Option<&str> {
    let mut s = after_marker.trim();
    for closer in ["*/}", "-->", "#}", "*)", "*/"] {
        if let Some(stripped) = s.strip_suffix(closer) {
            s = stripped.trim();
            break;
        }
    }
    (!s.is_empty()).then_some(s)
}

/// Shift the model's fill to the hole's indentation unless every non-empty line
/// already starts with `indent`.
fn reindent(code: &str, indent: &str) -> String {
    if indent.is_empty() {
        return code.to_string();
    }
    let mut non_empty = code.lines().filter(|l| !l.trim().is_empty()).peekable();
    if non_empty.peek().is_none() {
        return code.to_string();
    }
    if non_empty.clone().all(|l| l.starts_with(indent)) {
        return code.to_string();
    }
    let common_ws = non_empty
        .map(leading_whitespace)
        .reduce(common_prefix)
        .unwrap_or("");
    code.lines()
        .map(|l| {
            if l.trim().is_empty() {
                String::new()
            } else {
                let stripped = l.strip_prefix(common_ws).unwrap_or(l);
                format!("{indent}{stripped}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn leading_whitespace(line: &str) -> &str {
    let end = line
        .char_indices()
        .find(|&(_, c)| !c.is_whitespace())
        .map_or(line.len(), |(i, _)| i);
    &line[..end]
}

fn common_prefix<'a>(a: &'a str, b: &str) -> &'a str {
    let end = a
        .char_indices()
        .zip(b.chars())
        .take_while(|&((_, ca), cb)| ca == cb)
        .last()
        .map_or(0, |((i, ca), _)| i + ca.len_utf8());
    &a[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_fenced_block() {
        assert_eq!(
            extract_code("Sure!\n```rust\nfn a() {}\n```\nDone"),
            "fn a() {}"
        );
    }

    #[test]
    fn extracts_nested_fences_using_last_close() {
        let raw = "```md\n# T\n```sh\nls\n```\nend\n```";
        assert_eq!(extract_code(raw), "# T\n```sh\nls\n```\nend");
    }

    #[test]
    fn unfenced_text_passes_through() {
        assert_eq!(extract_code("\nx = 1\n\n"), "x = 1");
    }

    #[test]
    fn think_blocks_dropped() {
        assert_eq!(extract_code("<think>hmm```x```</think>```\ny\n```"), "y");
    }

    #[test]
    fn trailing_newline_kept() {
        assert_eq!(match_trailing_newline("a\n", "b".into()), "b\n");
        assert_eq!(match_trailing_newline("a", "b\n\n".into()), "b");
    }

    #[test]
    fn line_range_parsing() {
        assert_eq!(
            "3:7".parse::<LineRange>().unwrap(),
            LineRange { start: 3, end: 7 }
        );
        assert!("0:2".parse::<LineRange>().is_err());
        assert!("5:2".parse::<LineRange>().is_err());
    }

    #[test]
    fn reindent_shifts_flush_left_code() {
        assert_eq!(reindent("a\n  b", "    "), "    a\n      b");
        assert_eq!(reindent("    a", "    "), "    a");
    }

    #[test]
    fn diff_has_headers() {
        let d = unified_diff("x.rs", "a\n", "b\n");
        assert!(d.contains("--- a/x.rs") && d.contains("+b"));
    }

    #[test]
    fn completion_budget_applies_floor_scales_and_clamps() {
        assert_eq!(completion_budget("", 1024), 1024);
        assert_eq!(completion_budget(&"a".repeat(500), 1024), 1024);

        let small = completion_budget(&"a".repeat(10_000), 1024);
        let medium = completion_budget(&"a".repeat(50_000), 1024);
        assert_eq!(small, 4_541);
        assert_eq!(medium, 21_684);
        assert!(medium > small);

        assert_eq!(completion_budget(&"a".repeat(100_000), 1024), 32_000);
    }

    fn run_filter(chunks: &[&str]) -> String {
        let mut f = ThinkFilter::default();
        let mut out: String = chunks.iter().map(|c| f.push(c)).collect();
        out.push_str(&f.finish());
        out
    }

    #[test]
    fn think_filter_matches_strip_think_across_split_tags() {
        let cases = [
            "<think>a</think>hello<think>b</think> world",
            "before<think>unclosed tail",
            "<think>one</think>keep<think>two",
            "no tags at all, a < b and c <th d",
            "\n\n<think>x</think>\n  answer\n",
        ];
        for case in cases {
            let expected = strip_think(case).trim_start().to_string();
            // Feed it one char at a time and in two halves.
            let chars: Vec<String> = case.chars().map(String::from).collect();
            let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
            assert_eq!(run_filter(&refs), expected, "char-split {case:?}");
            let mid = case.len() / 2;
            if case.is_char_boundary(mid) {
                assert_eq!(
                    run_filter(&[&case[..mid], &case[mid..]]),
                    expected,
                    "halves {case:?}"
                );
            }
        }
    }

    #[test]
    fn think_filter_releases_partial_tag_text_at_end() {
        assert_eq!(run_filter(&["value <thi"]), "value <thi");
        assert_eq!(run_filter(&["é<", "think>x</thi", "nk>ü"]), "éü");
    }

    #[test]
    fn strip_think_removes_multiple_and_unclosed_blocks() {
        assert_eq!(
            strip_think("<think>a</think>hello<think>b</think> world"),
            "hello world"
        );
        assert_eq!(strip_think("before<think>unclosed tail"), "before");
        assert_eq!(strip_think("<think>one</think>keep<think>two"), "keep");
    }

    #[test]
    fn fenced_documents_end_at_the_last_closing_fence() {
        let doc = "# T\n\n```\na\n```\n\n```sh\nb\n```\nend";
        let orig = "# Old\n\n```\na\n```\n";
        for ticks in ["```", "````"] {
            let raw = format!("Here you go:\n{ticks}md\n{doc}\n{ticks}\nDone.");
            assert_eq!(extract_fenced_document(&raw, orig), doc);
        }
        // No outer fence at all: the document is the answer.
        assert_eq!(extract_fenced_document(doc, "# T\nold"), doc);
        // A region that opens a block it does not close (fence split by --lines).
        assert_eq!(
            extract_fenced_document("````\n```sh\nls\n````", "```sh\nold"),
            "```sh\nls"
        );
    }

    #[test]
    fn fences_grow_past_the_content_and_stay_at_three_for_code() {
        assert_eq!(fence_around(["fn a() {}", "x"]), "```");
        assert_eq!(fence_around(["a\n````md\n````"]), "`````");
        assert_eq!(prompt_fence(&[], "no fences yet", true), "````");
        assert!(may_contain_fences(Path::new("README.md"), "plain"));
        assert!(may_contain_fences(
            Path::new("a.py"),
            "\"\"\"\n```\nx\n```\n\"\"\""
        ));
        assert!(!may_contain_fences(Path::new("a.rs"), "/// ```\nfn a() {}"));
        assert!(fences_balanced("```\na\n```\n````\n```\n````"));
        assert!(!fences_balanced("```\na\n```\n```sh\nb"));
    }

    #[test]
    fn extract_code_stops_at_first_complete_fence() {
        let raw = "Here:\n```rust\nfn first() {}\n```\nExample:\n```sh\ncargo test\n```";
        assert_eq!(extract_code(raw), "fn first() {}");
    }

    #[test]
    fn extract_code_handles_four_tick_outer_and_unclosed_fence() {
        let nested = "````md\n```\nplain\n```\n````\nTrailing:\n```\nother\n```";
        assert_eq!(extract_code(nested), "```\nplain\n```");

        let unclosed = "```rust\nfn a() {}\nfn b() {}";
        assert_eq!(extract_code(unclosed), "fn a() {}\nfn b() {}");
    }

    #[test]
    fn trailing_newline_preserves_crlf() {
        assert_eq!(match_trailing_newline("a\r\n", "b".into()), "b\r\n");
        assert_eq!(match_trailing_newline("a\r\n", "b\r\n\r\n".into()), "b\r\n");
        assert_eq!(match_trailing_newline("a\r\nb", "c\r\n".into()), "c");
    }

    #[tokio::test]
    async fn edit_preserves_crlf_whole_file_and_range() {
        let (client, recorded) =
            crate::test_support::mock_client("```rs\nline1\nline2_new\nline3\n```");
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("test.rs"),
                original: "line1\r\nline2\r\nline3\r\n",
                instruction: "update",
                range: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
                skip_safety_guards: false,
                patch: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "line1\r\nline2_new\r\nline3\r\n");
        let prompt = recorded.lock().unwrap()[0]["messages"][1]["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            !prompt.contains("line3\r\n```"),
            "prompt had trailing CR: {prompt:?}"
        );

        let (client, _) = crate::test_support::mock_client("```rs\nline2_a\nline2_b\n```");
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("test.rs"),
                original: "line1\r\nline2\r\nline3\r\n",
                instruction: "update line 2",
                range: Some(LineRange { start: 2, end: 2 }),
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
                skip_safety_guards: false,
                patch: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "line1\r\nline2_a\r\nline2_b\r\nline3\r\n");
    }

    #[tokio::test]
    async fn fill_preserves_crlf() {
        let (client, _) = crate::test_support::mock_client("```rs\nlet a = 1;\nlet b = 2;\n```");
        let out = fill(
            &client,
            &FillRequest {
                path: Path::new("test.rs"),
                original: "fn f() {\r\n    // MERCURY:FILL\r\n}\r\n",
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(
            out.new_content,
            "fn f() {\r\n    let a = 1;\r\n    let b = 2;\r\n}\r\n"
        );
        assert_eq!(out.filled, "    let a = 1;\r\n    let b = 2;");
    }

    #[test]
    fn resolve_edit_range_handles_regex_and_errors() {
        let src = "line 1\nalpha = 1\nbeta = 2\ngamma = 3\n";
        assert_eq!(
            resolve_edit_range(src, None, Some(r"beta = \d+"), None).unwrap(),
            Some(LineRange { start: 3, end: 3 })
        );
        assert_eq!(
            resolve_edit_range(src, None, Some(r"alpha = 1\nbeta = 2"), None).unwrap(),
            Some(LineRange { start: 2, end: 3 })
        );
        // CRLF multi-line regex match.
        let crlf = "line 1\r\nalpha = 1\r\nbeta = 2\r\ngamma = 3\r\n";
        assert_eq!(
            resolve_edit_range(crlf, None, Some(r"alpha = 1\r\nbeta = 2"), None).unwrap(),
            Some(LineRange { start: 2, end: 3 })
        );
        // Invalid regex.
        let err = resolve_edit_range(src, None, Some("[unclosed"), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid regex"), "got: {err}");
        // Zero matches.
        let err = resolve_edit_range(src, None, Some("missing"), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("matched 0 times"), "got: {err}");
        // Multiple matches report count and 1-based line numbers.
        let err = resolve_edit_range(src, None, Some(r"= \d+"), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("matched 3 times") && err.contains("2, 3, 4"),
            "got: {err}"
        );
        // Conflicting selectors.
        assert!(resolve_edit_range(src, Some("1:2"), Some("alpha"), None).is_err());
        assert!(resolve_edit_range(src, None, Some("alpha"), Some("foo")).is_err());
        assert!(resolve_edit_range(src, Some("1:2"), None, Some("foo")).is_err());
    }

    #[test]
    fn resolve_regex_range_handles_empty_multiline_trailing_newline_utf8_and_large_inputs() {
        // Empty input with empty-matching pattern still yields 0 matches.
        let err = resolve_edit_range("", None, Some("^"), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("matched 0 times"), "got: {err}");

        // Empty single match at start of file (m.start() == m.end() == 0).
        assert_eq!(
            resolve_edit_range("alpha\nbeta\n", None, Some("^"), None).unwrap(),
            Some(LineRange { start: 1, end: 1 })
        );

        // Multiple empty matches across lines do not underflow and advance line numbers.
        let err = resolve_edit_range("a\nb\nc", None, Some("(?m)^"), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("matched 3 times (lines 1, 2, 3)"),
            "got: {err}"
        );

        // Trailing-newline matches keep the match on its own line and leave '\n' for the next match.
        let err = resolve_edit_range("a\nb\nc\n", None, Some(r"[a-z]\n"), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("matched 3 times (lines 1, 2, 3)"),
            "got: {err}"
        );

        // Single-byte newline matches leave '\n' to advance subsequent matches.
        let err = resolve_edit_range("a\nb\nc\n", None, Some(r"\n"), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("matched 3 times (lines 1, 2, 3)"),
            "got: {err}"
        );

        // Multi-line LF and CRLF matches including trailing newlines.
        assert_eq!(
            resolve_edit_range("l1\nl2\nl3\nl4\n", None, Some(r"l2\nl3\n"), None).unwrap(),
            Some(LineRange { start: 2, end: 3 })
        );
        assert_eq!(
            resolve_edit_range(
                "l1\r\nl2\r\nl3\r\nl4\r\n",
                None,
                Some(r"l2\r\nl3\r\n"),
                None
            )
            .unwrap(),
            Some(LineRange { start: 2, end: 3 })
        );
        let err = resolve_edit_range(
            "a1\r\nb1\r\na2\r\nb2\r\n",
            None,
            Some(r"a\d\r\nb\d\r\n"),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("matched 2 times (lines 1:2, 3:4)"),
            "got: {err}"
        );

        // Multi-byte UTF-8 match endings must not panic on non-char boundaries and must track lines.
        let utf8_src = "line 1\ncafé\nnaïve — 🚀\ncafé\n";
        assert_eq!(
            resolve_edit_range(utf8_src, None, Some("🚀"), None).unwrap(),
            Some(LineRange { start: 3, end: 3 })
        );
        let err = resolve_edit_range(utf8_src, None, Some("café"), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("matched 2 times (lines 2, 4)"), "got: {err}");

        // Large multi-match input resolves linearly with exact count and line numbers.
        let line_count = 25_000usize;
        let large: String = (1..=line_count)
            .map(|i| format!("let item_{i} = value;\n"))
            .collect();
        let err = resolve_edit_range(&large, None, Some("value"), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!("matched {line_count} times (lines 1, 2, 3, ")),
            "unexpected prefix: {}",
            &err[..err.len().min(120)]
        );
        assert!(
            err.contains(", 24999, 25000); narrow the pattern or use `lines`"),
            "unexpected suffix: {}",
            &err[err.len().saturating_sub(120)..]
        );
    }

    #[test]
    fn resolve_symbol_handles_rust_braces_strings_comments_and_lifetimes() {
        let rust_src = r#"// fn parse_config() should not match in a comment
struct Header;

pub(crate) async fn parse_config<'a>(
    input: &'a str,
) -> Result<&'a str, ()>
where
    'a: 'static,
{
    let fake_open = "{ not a brace";
    let fake_close = '}'; // } in comment
    /* { block comment } */
    if input.is_empty() {
        return Err(());
    }
    Ok(input)
}

fn parse_config_v2() {}
"#;
        assert_eq!(
            resolve_edit_range(rust_src, None, None, Some("parse_config")).unwrap(),
            Some(LineRange { start: 4, end: 17 })
        );
        assert_eq!(
            resolve_edit_range(rust_src, None, None, Some("Header")).unwrap(),
            Some(LineRange { start: 2, end: 2 })
        );
        assert_eq!(
            resolve_edit_range(rust_src, None, None, Some("parse_config_v2")).unwrap(),
            Some(LineRange { start: 19, end: 19 })
        );
    }

    #[test]
    fn resolve_symbol_handles_go_ts_and_python_blocks() {
        let go_src = r#"package main

type Config struct {
	Host string
}

func (c *Config) Load(path string) error {
	if path == "}" {
		return nil
	}
	return nil
}
"#;
        assert_eq!(
            resolve_edit_range(go_src, None, None, Some("Config")).unwrap(),
            Some(LineRange { start: 3, end: 5 })
        );
        assert_eq!(
            resolve_edit_range(go_src, None, None, Some("Load")).unwrap(),
            Some(LineRange { start: 7, end: 12 })
        );

        let ts_src = r#"export interface Config {
  host: string;
}

export const parseConfig = (raw: string): Config => {
  const note = `ignore } inside template`;
  return { host: raw };
};
"#;
        assert_eq!(
            resolve_edit_range(ts_src, None, None, Some("Config")).unwrap(),
            Some(LineRange { start: 1, end: 3 })
        );
        assert_eq!(
            resolve_edit_range(ts_src, None, None, Some("parseConfig")).unwrap(),
            Some(LineRange { start: 5, end: 8 })
        );

        let py_src = r#"# def parse_config(): comment
def parse_config(
    path: str,
    strict: bool = False,
) -> dict:  # load config
    if not path:
        return {}

    return {"path": path}

class Loader:
    def run(self):
        return 1
"#;
        assert_eq!(
            resolve_edit_range(py_src, None, None, Some("parse_config")).unwrap(),
            Some(LineRange { start: 2, end: 9 })
        );
        assert_eq!(
            resolve_edit_range(py_src, None, None, Some("Loader")).unwrap(),
            Some(LineRange { start: 11, end: 13 })
        );
        assert_eq!(
            resolve_edit_range(py_src, None, None, Some("run")).unwrap(),
            Some(LineRange { start: 12, end: 13 })
        );
    }

    #[test]
    fn validate_edit_selectors_allows_zero_or_one_and_rejects_conflicts() {
        assert!(validate_edit_selectors(None, None, None, false).is_ok());
        assert!(validate_edit_selectors(Some("1:2"), None, None, false).is_ok());
        assert!(validate_edit_selectors(None, Some("foo"), None, false).is_ok());
        assert!(validate_edit_selectors(None, None, Some("bar"), false).is_ok());

        for (lines, regex, symbol) in [
            (Some("1:2"), Some("foo"), None),
            (Some("1:2"), None, Some("bar")),
            (None, Some("foo"), Some("bar")),
            (Some("1:2"), Some("foo"), Some("bar")),
        ] {
            let err = validate_edit_selectors(lines, regex, symbol, false).unwrap_err();
            assert!(err.chain().any(|c| c.is::<UsageError>()));
            assert_eq!(
                err.to_string(),
                "specify at most one of `lines`, `regex`, or `symbol`"
            );
        }

        for (lines, regex, symbol, expected) in [
            (Some("bad"), None, None, "bad line range"),
            (Some("5:2"), None, None, "bad line range"),
            (Some("0:2"), None, None, "bad line range"),
            (None, Some(""), None, "regex pattern cannot be empty"),
            (None, Some("[unclosed"), None, "invalid regex `[unclosed`"),
            (None, None, Some(""), "symbol name cannot be empty"),
            (None, None, Some("   "), "symbol name cannot be empty"),
        ] {
            let err = validate_edit_selectors(lines, regex, symbol, false).unwrap_err();
            assert!(
                err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError for ({lines:?}, {regex:?}, {symbol:?}), got: {err:#}"
            );
            assert!(
                err.to_string().contains(expected),
                "expected `{expected}` in `{err}`"
            );
        }
    }

    #[test]
    fn validate_lines_target_count_rejects_multiple_files() {
        assert!(validate_lines_target_count(None, 0).is_ok());
        assert!(validate_lines_target_count(None, 3).is_ok());
        assert!(validate_lines_target_count(Some("1:2"), 0).is_ok());
        assert!(validate_lines_target_count(Some("1:2"), 1).is_ok());

        let err = validate_lines_target_count(Some("1:2"), 2)
            .unwrap_err()
            .to_string();
        assert_eq!(err, MULTI_FILE_LINES_ERR);
    }

    #[test]
    fn resolve_symbol_reports_zero_and_ambiguous_matches() {
        let src = "struct A {}\nimpl A {\n    fn new() {}\n}\nimpl B {\n    fn new() {}\n}\n";
        let zero = resolve_edit_range(src, None, None, Some("missing"))
            .unwrap_err()
            .to_string();
        assert!(zero.contains("matched 0 declarations"), "got: {zero}");

        let many = resolve_edit_range(src, None, None, Some("new"))
            .unwrap_err()
            .to_string();
        assert!(
            many.contains("matched 2 declarations")
                && many.contains("3, 6")
                && many.contains("use `regex` or `lines` to disambiguate")
                && !many.contains("--regex")
                && !many.contains("--lines"),
            "got: {many}"
        );
    }

    #[test]
    fn resolve_symbol_expands_multiline_signatures_and_python_blocks() {
        // Python: default dict parameter, `#` comment with braces/parens, unindented triple-quoted string.
        let py_src = r#"def render(
    opts={"a": 1, "b": 2},  # { stray brace in comment
) -> str:  # ( stray paren and { brace
    doc = """
unindented line inside docstring
def fake_inner():
    pass
"""
    note = '''
another unindented line
'''
    return doc + note

def other(opts={}):
    return opts
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("app.py")),
                py_src,
                None,
                None,
                Some("render"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 12 })
        );
        assert_eq!(
            resolve_edit_range(py_src, None, None, Some("other")).unwrap(),
            Some(LineRange { start: 14, end: 15 })
        );

        // TypeScript: destructured / inline-typed parameters and multi-line arrow function.
        let ts_src = r#"export function render(
  { title, count }: { title: string; count: number },
): string {
  return `${title}: ${count}`;
}

export const fetchUser = async (
  { id }: { id: string },
): Promise<
  User | null
> => {
  const tmpl = `
} not a closing brace
`;
  return await load(id);
};
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("ui.ts")),
                ts_src,
                None,
                None,
                Some("render"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 5 })
        );
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("ui.ts")),
                ts_src,
                None,
                None,
                Some("fetchUser"),
            )
            .unwrap(),
            Some(LineRange { start: 7, end: 16 })
        );

        // Go: interface{} parameter and return type.
        let go_src = r#"package main

func Handle(v interface{}) error {
	if v == nil {
		return nil
	}
	return nil
}

func Wrap(v interface{}) interface{} {
	return v
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("main.go")),
                go_src,
                None,
                None,
                Some("Handle"),
            )
            .unwrap(),
            Some(LineRange { start: 3, end: 8 })
        );
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("main.go")),
                go_src,
                None,
                None,
                Some("Wrap"),
            )
            .unwrap(),
            Some(LineRange { start: 10, end: 12 })
        );

        // Rust: multi-line `-> Result<...>` return type, attribute `#[...]`, and raw string.
        let rust_src = r##"#[allow(dead_code)]
pub fn load(
    path: &str,
) -> Result<
    Vec<String>,
    String,
> {
    let raw = r#"
} not closing the function
"#;
    #[cfg(test)]
    let _ = raw;
    Ok(vec![path.to_string()])
}
"##;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("lib.rs")),
                rust_src,
                None,
                None,
                Some("load"),
            )
            .unwrap(),
            Some(LineRange { start: 2, end: 14 })
        );
        // Also works without a path hint (auto-detect preserves `#[...]` and `r#""#`).
        assert_eq!(
            resolve_edit_range(rust_src, None, None, Some("load")).unwrap(),
            Some(LineRange { start: 2, end: 14 })
        );
    }

    #[test]
    fn resolve_symbol_ignores_declarations_in_comments_and_multiline_strings() {
        let rust_src = r##"/*
fn target() {
    0
}
*/
const DOC: &str = r#"
fn target() {
    1
}
"#;

fn target() -> i32 {
    2
}
"##;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("a.rs")),
                rust_src,
                None,
                None,
                Some("target"),
            )
            .unwrap(),
            Some(LineRange { start: 12, end: 14 })
        );

        let py_src = r#""""
def target():
    return 0
"""

'''
def target():
    return 1
'''

def target():
    return 2
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("a.py")),
                py_src,
                None,
                None,
                Some("target"),
            )
            .unwrap(),
            Some(LineRange { start: 11, end: 12 })
        );

        let ts_src = r#"const example = `
export function target() {
  return 0;
}
`;

export function target() {
  return 1;
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("a.ts")),
                ts_src,
                None,
                None,
                Some("target"),
            )
            .unwrap(),
            Some(LineRange { start: 7, end: 9 })
        );
    }

    #[test]
    fn resolve_symbol_errors_on_unbalanced_or_unterminated_declarations() {
        let unclosed_brace = "fn broken() {\n    let x = 1;\n";
        let err = resolve_edit_range(unclosed_brace, None, None, Some("broken"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unbalanced braces"), "got: {err}");

        let unclosed_paren = "fn broken(\n    x: i32,\n";
        let err = resolve_edit_range(unclosed_paren, None, None, Some("broken"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unbalanced parentheses"), "got: {err}");

        let unclosed_param_brace = "def broken(opts={\n    'a': 1,\n";
        assert!(resolve_edit_range(unclosed_param_brace, None, None, Some("broken")).is_err());

        let unterminated_docstring = "def broken():\n    s = \"\"\"\nunterminated\n";
        let err = resolve_edit_range(unterminated_docstring, None, None, Some("broken"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unterminated string or comment"), "got: {err}");

        let unterminated_raw = "fn broken() {\n    let s = r#\"\nunterminated\n}\n";
        let err = resolve_edit_range(unterminated_raw, None, None, Some("broken"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unterminated string or comment"), "got: {err}");

        let unterminated_header = "fn broken(x: i32) -> Result<\n    i32,\n    String,\n";
        let err = resolve_edit_range(unterminated_header, None, None, Some("broken"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("unterminated declaration"), "got: {err}");
    }

    #[test]
    fn diff_stats_counts_hunk_additions_and_deletions() {
        assert_eq!(diff_stats(""), (0, 0));

        let d = unified_diff("a.rs", "one\ntwo\nthree\n", "one\ntwo_new\nthree\nfour\n");
        assert_eq!(diff_stats(&d), (2, 1));

        // Content lines starting with `-- ` / `++ ` become `--- ` / `+++ ` inside hunks
        // and must be counted rather than mistaken for file headers.
        let tricky = unified_diff("a.txt", "-- old\n", "++ new\n++ extra\n");
        assert_eq!(diff_stats(&tricky), (2, 1));

        // CRLF diffs and no-newline markers are handled cleanly.
        let crlf = unified_diff("a.txt", "a\r\nb", "a\r\nc\r\nd");
        assert_eq!(diff_stats(&crlf), (2, 1));
    }

    #[test]
    fn colorize_diff_styles_headers_hunks_and_preserves_line_endings() {
        assert_eq!(colorize_diff(""), "");

        let d = unified_diff("x.rs", "keep\nold\n", "keep\nnew\n");
        let colored = colorize_diff(&d);
        assert!(colored.contains("\x1b[1m--- a/x.rs\x1b[0m\n"));
        assert!(colored.contains("\x1b[1m+++ b/x.rs\x1b[0m\n"));
        assert!(colored.contains("\x1b[36m@@ "));
        assert!(colored.contains("@@\x1b[0m\n"));
        assert!(colored.contains("\x1b[31m-old\x1b[0m\n"));
        assert!(colored.contains("\x1b[32m+new\x1b[0m\n"));
        // Context lines stay uncolored.
        assert!(colored.contains("\n keep\n"));

        // CRLF: ANSI reset must appear before `\r\n`.
        let crlf = "--- a/f\r\n+++ b/f\r\n@@ -1 +1 @@\r\n--- old\r\n+++ new\r\n";
        let colored_crlf = colorize_diff(crlf);
        assert_eq!(
            colored_crlf,
            "\x1b[1m--- a/f\x1b[0m\r\n\
             \x1b[1m+++ b/f\x1b[0m\r\n\
             \x1b[36m@@ -1 +1 @@\x1b[0m\r\n\
             \x1b[31m--- old\x1b[0m\r\n\
             \x1b[32m+++ new\x1b[0m\r\n"
        );

        // Missing trailing newline on the final line is preserved.
        let no_eof_nl = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new";
        assert!(colorize_diff(no_eof_nl).ends_with("\x1b[32m+new\x1b[0m"));
    }

    #[test]
    fn load_schema_accepts_inline_and_file_and_rejects_invalid() {
        let inline =
            load_schema(r#"{"type":"object","properties":{"id":{"type":"integer"}}}"#).unwrap();
        assert_eq!(inline["type"], "object");

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("user.schema.json");
        std::fs::write(&file, r#"{"type":"object","required":["name"]}"#).unwrap();
        let loaded = load_schema(file.to_str().unwrap()).unwrap();
        assert_eq!(loaded["required"], json!(["name"]));

        let arr_file = dir.path().join("arr.json");
        std::fs::write(&arr_file, "[1, 2]").unwrap();
        assert!(load_schema(arr_file.to_str().unwrap())
            .unwrap_err()
            .to_string()
            .contains("JSON object"));

        assert!(load_schema("[1, 2, 3]")
            .unwrap_err()
            .to_string()
            .contains("JSON object"));
        assert!(load_schema("123")
            .unwrap_err()
            .to_string()
            .contains("JSON object"));
        assert!(load_schema("{bad json").is_err());
        assert!(load_schema("/nonexistent/does_not_exist.schema.json").is_err());
        assert!(load_schema("   ").is_err());
        // Semantically invalid JSON Schemas fail fast at compile time.
        assert!(load_schema(r#"{"type": "bogus"}"#).is_err());
        assert!(load_schema(r#"{"type": "object", "required": "name"}"#).is_err());
        // External $ref fails fast without network access.
        assert!(load_schema(r#"{"$ref": "https://example.com/schema.json"}"#).is_err());
    }

    #[test]
    fn extract_and_validate_json_enforces_draft_2020_12_defs_ref_and_reports_path() {
        let schema = json!({
            "$defs": {
                "address": {
                    "type": "object",
                    "properties": {
                        "zip": { "type": "string", "pattern": "^[0-9]{5}$" }
                    },
                    "required": ["zip"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "address": { "$ref": "#/$defs/address" }
            },
            "required": ["name", "address"]
        });
        let validator = compile_schema(&schema).unwrap();

        let ok = extract_and_validate_json(
            "```json\n{\"name\":\"Ada\",\"address\":{\"zip\":\"12345\"}}\n```",
            &validator,
        )
        .unwrap();
        assert_eq!(ok, r#"{"name":"Ada","address":{"zip":"12345"}}"#);

        let err =
            extract_and_validate_json(r#"{"name":"Ada","address":{"zip":"abc"}}"#, &validator)
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("/address/zip"),
            "expected instance path /address/zip in error: {err}"
        );
    }

    #[test]
    fn gen_messages_sets_openai_json_schema_response_format() {
        let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
        let compiled = CompiledSchema::from_value(schema.clone()).unwrap();
        let req = GenRequest {
            prompt: "emit status".into(),
            system: None,
            instructions: None,
            context: Vec::new(),
            history: Vec::new(),
            code_only: false,
            schema: Some(compiled),
            max_tokens: None,
            temperature: None,
        };
        let (msgs, opts) = prepare_gen(&req);
        assert!(msgs[0].content.contains("valid JSON only"));
        assert!(msgs[0].content.contains("\"boolean\""));
        assert_eq!(
            opts.response_format,
            Some(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "output",
                    "strict": true,
                    "schema": schema,
                }
            }))
        );
    }

    #[test]
    fn extract_json_handles_raw_think_fenced_and_invalid() {
        assert_eq!(extract_json(r#"  {"a": 1}  "#).unwrap(), r#"{"a": 1}"#);
        assert_eq!(
            extract_json("<think>hmm</think>\n{\"a\": 1}").unwrap(),
            r#"{"a": 1}"#
        );
        assert_eq!(
            extract_json("```json\n{\"a\": 1}\n```").unwrap(),
            r#"{"a": 1}"#
        );
        assert_eq!(
            extract_json("<think>plan</think>\n```json\n[1, 2]\n```").unwrap(),
            "[1, 2]"
        );
        // Valid JSON containing triple backticks should not be corrupted by fence extraction.
        let with_ticks = "{\"snippet\": \"```\\nhi\\n```\"}";
        assert_eq!(extract_json(with_ticks).unwrap(), with_ticks);

        assert!(extract_json("").is_err());
        assert!(extract_json("<think>only thinking</think>").is_err());
        assert!(extract_json("Here is some prose").is_err());
        assert!(extract_json("{\"a\": ").is_err());
        assert!(extract_json("```json\n{\"a\": }\n```").is_err());
    }

    #[test]
    fn extract_and_validate_json_parses_once_and_preserves_error_messages() {
        let schema = json!({
            "type": "object",
            "properties": { "id": { "type": "integer" } },
            "required": ["id"],
            "additionalProperties": false
        });
        let compiled = CompiledSchema::from_value(schema).unwrap();

        reset_extract_json_parse_count();
        let ok = extract_and_validate_json(r#"  {"id": 7}  "#, compiled.validator()).unwrap();
        assert_eq!(ok, r#"{"id": 7}"#);
        assert_eq!(
            extract_json_parse_count(),
            1,
            "raw valid JSON must be parsed exactly once"
        );

        reset_extract_json_parse_count();
        let fenced_ok =
            extract_and_validate_json("```json\n{\"id\": 9}\n```", compiled.validator()).unwrap();
        assert_eq!(fenced_ok, r#"{"id": 9}"#);
        assert_eq!(
            extract_json_parse_count(),
            2,
            "fenced valid JSON should parse raw once (fail) and fenced once (succeed), never re-parsing the extracted string"
        );

        assert_eq!(
            extract_and_validate_json("", compiled.validator())
                .unwrap_err()
                .to_string(),
            "model returned empty output when JSON was expected"
        );
        assert!(extract_and_validate_json("{\"id\": ", compiled.validator())
            .unwrap_err()
            .to_string()
            .starts_with("model did not return valid JSON:"));
        assert!(
            extract_and_validate_json("```json\n{\"id\": }\n```", compiled.validator())
                .unwrap_err()
                .to_string()
                .starts_with("model did not return valid JSON:")
        );
        let mismatch = extract_and_validate_json(r#"{"id": "nope"}"#, compiled.validator())
            .unwrap_err()
            .to_string();
        assert!(
            mismatch.starts_with("model JSON does not match schema at /id:"),
            "unexpected mismatch error: {mismatch}"
        );
    }

    #[test]
    fn generated_source_files_hold_code_and_text_files_the_answer() {
        for code in [
            "a.rs",
            "x/b.test.ts",
            "c.json",
            "Makefile",
            "docker/Dockerfile",
        ] {
            assert!(holds_code(Path::new(code)), "{code}");
        }
        for text in [
            "README.md",
            "notes.txt",
            "a.RST",
            "COMMIT_MSG",
            "/dev/stdout",
        ] {
            assert!(!holds_code(Path::new(text)), "{text}");
        }
    }

    #[test]
    fn prepare_gen_emits_byte_identical_prompt_and_response_format() {
        let schema = json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "count": { "type": "integer" }
            },
            "required": ["ok", "count"]
        });
        let expected_pretty = serde_json::to_string_pretty(&schema).unwrap();
        let compiled = CompiledSchema::from_value(schema.clone()).unwrap();
        let req = GenRequest {
            prompt: "emit status".into(),
            instructions: None,
            system: Some("sys".into()),
            context: vec![("ctx.txt".into(), "hello".into())],
            history: Vec::new(),
            code_only: false,
            schema: Some(compiled),
            max_tokens: Some(128),
            temperature: Some(0.2),
        };
        let (msgs, opts) = prepare_gen(&req);
        assert_eq!(msgs.len(), 2);
        let expected_user = format!(
            "File `ctx.txt`:\n```\nhello\n```\n\nemit status\n\nRespond with valid JSON only, matching this JSON Schema, with no surrounding prose or markdown:\n```json\n{expected_pretty}\n```"
        );
        assert_eq!(msgs[1].content, expected_user);
        assert_eq!(
            opts.response_format,
            Some(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "output",
                    "strict": true,
                    "schema": schema,
                }
            }))
        );
    }

    #[tokio::test]
    async fn generate_reuses_compiled_schema_without_recompiling() {
        let schema = json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"]
        });
        reset_schema_compile_count();
        let compiled = CompiledSchema::from_value(schema).unwrap();
        assert_eq!(schema_compile_count(), 1);

        let (client, _) = crate::test_support::mock_client(r#"{"ok":true}"#);
        let req = GenRequest {
            prompt: "emit status".into(),
            instructions: None,
            system: None,
            context: Vec::new(),
            history: Vec::new(),
            code_only: false,
            schema: Some(compiled),
            max_tokens: None,
            temperature: None,
        };

        reset_schema_compile_count();
        let res = generate(&client, &req).await.unwrap();
        assert_eq!(res.output, r#"{"ok":true}"#);
        assert_eq!(
            schema_compile_count(),
            0,
            "tasks::generate must not recompile a pre-compiled schema"
        );
    }

    fn make_req<'a>(
        path: &'a Path,
        original: &'a str,
        instruction: &'a str,
        range: Option<LineRange>,
        skip_safety_guards: bool,
    ) -> EditRequest<'a> {
        EditRequest {
            path,
            original,
            instruction,
            range,
            context: &[],
            instructions: None,
            system: None,
            temperature: None,
            max_tokens: None,
            skip_safety_guards,
            patch: false,
        }
    }

    #[test]
    fn guard_placeholder_rejects_new_markers_and_allows_existing() {
        let orig = "fn a() {}\nfn b() {}\n";
        for marker in [
            "// ... existing code ...",
            "# ... existing code ...",
            "/* ... rest of file ... */",
            "-- ... unchanged code ...",
            "<!-- ... omitted ... -->",
            "// existing code ...",
        ] {
            let new_body = format!("fn a() {{}}\n{marker}\n");
            let req = make_req(Path::new("lib.rs"), orig, "update a", None, false);
            let err = check_edit_guards(&req, &new_body).unwrap_err().to_string();
            assert!(
                err.contains("placeholder marker")
                    && err.contains("--lines")
                    && err.contains("--regex")
                    && err.contains("--symbol")
                    && err.contains("--no-edit-guards"),
                "marker `{marker}` error: {err}"
            );
        }

        // Ranged edit introducing a new placeholder marker is also rejected.
        let ranged_req = make_req(
            Path::new("lib.rs"),
            orig,
            "update a",
            Some(LineRange { start: 1, end: 1 }),
            false,
        );
        assert!(check_edit_guards(&ranged_req, "// ... existing code ...\nfn b() {}\n").is_err());

        // Existing marker preserved in output is exempt.
        let with_existing = "// ... existing code ...\nfn a() {}\n";
        let req = make_req(Path::new("lib.rs"), with_existing, "update a", None, false);
        assert!(check_edit_guards(&req, "// ... existing code ...\nfn a() { 1 }\n").is_ok());

        // Introducing a second copy of an existing marker is still rejected.
        let doubled = "// ... existing code ...\nfn a() {}\n// ... existing code ...\n";
        assert!(check_edit_guards(&req, doubled).is_err());

        // Legitimate comments are not flagged.
        let legit = "// TODO: handle errors\n// Keep existing behavior\nfn a() {}\n";
        let req = make_req(Path::new("lib.rs"), orig, "add comment", None, false);
        assert!(check_edit_guards(&req, legit).is_ok());
    }

    #[test]
    fn guard_truncation_checks_thresholds_small_files_and_ranges() {
        let big: String = (1..=50)
            .map(|i| format!("let line_{i:02} = \"value_{i:02}\";\n"))
            .collect();
        assert!(big.lines().count() == 50 && big.chars().count() >= 400);

        // Drop >60% chars and >50% lines (keep 15 of 50 lines = 70% loss).
        let truncated: String = big.lines().take(15).map(|l| format!("{l}\n")).collect();
        let req = make_req(Path::new("big.rs"), &big, "edit one line", None, false);
        let err = check_edit_guards(&req, &truncated).unwrap_err().to_string();
        assert!(
            err.contains("truncation") && err.contains("--no-edit-guards"),
            "got: {err}"
        );

        // Ranged edit is exempt from truncation guard.
        let ranged = make_req(
            Path::new("big.rs"),
            &big,
            "delete block",
            Some(LineRange { start: 16, end: 50 }),
            false,
        );
        assert!(check_edit_guards(&ranged, &truncated).is_ok());

        // Small file (< 20 lines) is exempt even with >= 400 chars.
        let few_lines: String = (1..=10)
            .map(|i| format!("let v_{i} = \"{}\";\n", "a".repeat(50)))
            .collect();
        assert!(few_lines.lines().count() < 20 && few_lines.chars().count() >= 400);
        let req = make_req(Path::new("small.rs"), &few_lines, "shrink", None, false);
        assert!(check_edit_guards(&req, "let v_1 = 1;\n").is_ok());

        // Short file (< 400 chars) is exempt even with >= 20 lines.
        let short_chars: String = (1..=25).map(|i| format!("x{i}\n")).collect();
        assert!(short_chars.lines().count() >= 20 && short_chars.chars().count() < 400);
        let req = make_req(Path::new("short.txt"), &short_chars, "shrink", None, false);
        assert!(check_edit_guards(&req, "x1\n").is_ok());

        // Dropping >50% lines but <=60% chars passes (both thresholds required).
        let compact: String = (1..=20)
            .map(|i| format!("let dense_{i:02} = \"{}\";\n", "b".repeat(45)))
            .collect();
        let req = make_req(Path::new("big.rs"), &big, "compact", None, false);
        assert!(check_edit_guards(&req, &compact).is_ok());
    }

    #[test]
    fn guard_dropped_imports_covers_languages_and_exemptions() {
        let cases = [
            ("a.rs", "use std::fs;\nfn main() {}\n", "fn main() {}\n"),
            (
                "a.ts",
                "import { foo } from './foo';\nexport const x = 1;\n",
                "export const x = 2;\n",
            ),
            (
                "a.js",
                "const fs = require('fs');\nconsole.log(1);\n",
                "console.log(2);\n",
            ),
            (
                "a.py",
                "from pathlib import Path\ndef run():\n    return 1\n",
                "def run():\n    return 2\n",
            ),
            (
                "a.go",
                "package main\nimport \"fmt\"\nfunc main() {}\n",
                "package main\nfunc main() {}\n",
            ),
            (
                "A.java",
                "import java.util.List;\nclass A {}\n",
                "class A {}\n",
            ),
        ];

        for (file, orig, dropped) in cases {
            let req = make_req(Path::new(file), orig, "update body", None, false);
            let err = check_edit_guards(&req, dropped).unwrap_err().to_string();
            assert!(
                err.contains("dropped imports") && err.contains("--no-edit-guards"),
                "file `{file}` error: {err}"
            );

            // Instruction mentioning removing imports is exempt.
            let allowed = make_req(Path::new(file), orig, "remove unused imports", None, false);
            assert!(
                check_edit_guards(&allowed, dropped).is_ok(),
                "file `{file}` should allow explicit import removal"
            );

            // Ranged edit is exempt.
            let ranged = make_req(
                Path::new(file),
                orig,
                "update body",
                Some(LineRange { start: 1, end: 1 }),
                false,
            );
            assert!(check_edit_guards(&ranged, dropped).is_ok());
        }

        // Unrelated "remove" + English verb "use" does NOT bypass the guard.
        let rs_req = make_req(
            Path::new("a.rs"),
            "use std::fs;\nfn main() {}\n",
            "remove helper and use a constant",
            None,
            false,
        );
        assert!(check_edit_guards(&rs_req, "fn main() {}\n").is_err());

        // Non-source extensions are exempt.
        let txt_req = make_req(
            Path::new("notes.txt"),
            "import something\nhello\n",
            "update",
            None,
            false,
        );
        assert!(check_edit_guards(&txt_req, "hello\n").is_ok());
    }

    #[tokio::test]
    async fn skip_safety_guards_bypasses_post_merge_but_keeps_empty_and_length_checks() {
        let orig = "use std::fs;\nfn main() {}\n";

        // Guard rejects by default.
        let (client, _) =
            crate::test_support::mock_client("```rs\n// ... existing code ...\nfn main() {}\n```");
        let err = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, false),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("placeholder marker"), "got: {err}");

        // Opt-out allows it.
        let (client, _) =
            crate::test_support::mock_client("```rs\n// ... existing code ...\nfn main() {}\n```");
        let out = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, true),
        )
        .await
        .unwrap();
        assert!(out.new_content.contains("// ... existing code ..."));

        // Opt-out still rejects empty whole-file output.
        let (client, _) = crate::test_support::mock_client("```rs\n\n```");
        let err = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, true),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("empty file"), "got: {err}");
    }

    #[test]
    fn schema_input_accepts_object_file_and_inline_string_and_rejects_other_types() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("schema.json");
        std::fs::write(
            &file,
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#,
        )
        .unwrap();

        let obj: SchemaInput = serde_json::from_value(json!({"type": "object"})).unwrap();
        assert_eq!(obj.resolve().unwrap(), json!({"type": "object"}));

        let from_file: SchemaInput = serde_json::from_value(json!(file.to_string_lossy())).unwrap();
        assert_eq!(
            from_file.resolve().unwrap(),
            json!({"type": "object", "properties": {"ok": {"type": "boolean"}}})
        );

        let inline_str: SchemaInput =
            serde_json::from_value(json!(r#"{"type":"object"}"#)).unwrap();
        assert_eq!(inline_str.resolve().unwrap(), json!({"type": "object"}));

        let missing: SchemaInput =
            serde_json::from_value(json!(dir.path().join("missing.json").to_string_lossy()))
                .unwrap();
        assert!(missing
            .resolve()
            .unwrap_err()
            .to_string()
            .contains("not found"));

        for bad in [json!([1, 2]), json!(42), json!(true)] {
            let err = serde_json::from_value::<SchemaInput>(bad)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("JSON object or path"),
                "expected clear schema type error, got: {err}"
            );
        }

        let none: Option<SchemaInput> = serde_json::from_value(Value::Null).unwrap();
        assert!(none.is_none());
    }

    #[test]
    fn prepare_fill_rejects_empty_and_whitespace_markers() {
        for marker in ["", " ", "\t  "] {
            let err = prepare_fill(&FillRequest {
                path: Path::new("a.rs"),
                original: "fn main() {\n    // MERCURY:FILL\n}\n",
                marker,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            })
            .err()
            .expect("empty/whitespace marker should fail")
            .to_string();
            assert!(err.contains("empty"), "got: {err}");
        }
    }

    #[test]
    fn validate_fill_marker_checks_empty_and_preserves_usage_error() {
        assert!(validate_fill_marker(DEFAULT_FILL_MARKER).is_ok());
        assert!(validate_fill_marker("TODO:FILL").is_ok());
        for bad in ["", " ", "\t\n"] {
            let err = validate_fill_marker(bad).unwrap_err();
            assert!(err.chain().any(|c| c.is::<UsageError>()), "got: {err:#}");
            assert!(err.to_string().contains("empty"), "got: {err}");

            let prep_err = prepare_fill(&FillRequest {
                path: Path::new("a.rs"),
                original: "fn main() {}\n",
                marker: bad,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            })
            .err()
            .expect("empty/whitespace marker should fail");
            assert!(
                prep_err.chain().any(|c| c.is::<UsageError>()),
                "expected UsageError in chain, got: {prep_err:#}"
            );
        }
    }

    #[test]
    fn prepare_fill_collects_multiple_markers_with_independent_indents_and_hints() {
        let prepared = prepare_fill(&FillRequest {
            path: Path::new("a.rs"),
            original: "fn a() {\n    // MERCURY:FILL return one\n}\nfn b() {\n\t// MERCURY:FILL return two\n}\n",
            marker: DEFAULT_FILL_MARKER,
            hint: None,
            context: &[],
            instructions: None,
            system: None,
            temperature: None,
            max_tokens: None,
        })
        .expect("multiple markers should succeed");
        assert_eq!(prepared.holes.len(), 2);
        assert_eq!(prepared.holes[0].line, 2);
        assert_eq!(prepared.holes[0].indent, "    ");
        assert!(prepared.holes[0].messages[1]
            .content
            .ends_with("What belongs in the hole: return one"));
        assert_eq!(prepared.holes[1].line, 5);
        assert_eq!(prepared.holes[1].indent, "\t");
        assert!(prepared.holes[1].messages[1]
            .content
            .ends_with("What belongs in the hole: return two"));
    }

    #[test]
    fn prepare_fill_rejects_inline_code_and_accepts_standalone_comment_openers() {
        // Inline code before marker is rejected with 1-based line number.
        let err = prepare_fill(&FillRequest {
            path: Path::new("a.rs"),
            original: "fn f() {\n    let x = 1; // MERCURY:FILL\n}\n",
            marker: DEFAULT_FILL_MARKER,
            hint: None,
            context: &[],
            instructions: None,
            system: None,
            temperature: None,
            max_tokens: None,
        })
        .err()
        .expect("inline marker should fail")
        .to_string();
        assert!(err.contains("a.rs:2"), "got: {err}");
        assert!(err.contains("standalone"), "got: {err}");

        // Invalid second marker in a multi-marker file fails with its exact 1-based line number.
        let err = prepare_fill(&FillRequest {
            path: Path::new("multi.rs"),
            original: "fn a() {\n    // MERCURY:FILL ok\n}\nfn b() {\n    let y = 2; // MERCURY:FILL bad\n}\n",
            marker: DEFAULT_FILL_MARKER,
            hint: None,
            context: &[],
            instructions: None,
            system: None,
            temperature: None,
            max_tokens: None,
        })
        .err()
        .expect("invalid second marker should fail")
        .to_string();
        assert!(err.contains("multi.rs:5"), "got: {err}");
        assert!(err.contains("standalone"), "got: {err}");

        // Inline code after block-comment closer is also rejected.
        let err = prepare_fill(&FillRequest {
            path: Path::new("a.c"),
            original: "int f() {\n    /* MERCURY:FILL */ return 0;\n}\n",
            marker: DEFAULT_FILL_MARKER,
            hint: None,
            context: &[],
            instructions: None,
            system: None,
            temperature: None,
            max_tokens: None,
        })
        .err()
        .expect("code after block closer should fail")
        .to_string();
        assert!(err.contains("a.c:2"), "got: {err}");

        // Comment-looking code, or a block comment closed before the marker,
        // is not a standalone comment line.
        for line in [
            "    #[cfg(test)] MERCURY:FILL",
            "    /* note */ let x = 1; // MERCURY:FILL",
            "    x-- MERCURY:FILL",
        ] {
            let src = format!("before\n{line}\nafter\n");
            assert!(
                prepare_fill(&FillRequest {
                    path: Path::new("a.txt"),
                    original: &src,
                    marker: DEFAULT_FILL_MARKER,
                    hint: None,
                    context: &[],
                    instructions: None,
                    system: None,
                    temperature: None,
                    max_tokens: None,
                })
                .is_err(),
                "expected {line:?} to be rejected"
            );
        }

        // Standalone comment openers remain valid.
        for line in [
            "    MERCURY:FILL",
            "    // MERCURY:FILL",
            "    # MERCURY:FILL",
            "    -- MERCURY:FILL",
            "    /* MERCURY:FILL */",
            "    <!-- MERCURY:FILL -->",
            "    {/* MERCURY:FILL */}",
            "    {# MERCURY:FILL #}",
            "    (* MERCURY:FILL *)",
            "    // TODO: MERCURY:FILL",
            "    # note MERCURY:FILL",
            "    /* see below MERCURY:FILL */",
        ] {
            let src = format!("before\n{line}\nafter\n");
            let prepared = prepare_fill(&FillRequest {
                path: Path::new("a.txt"),
                original: &src,
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            })
            .unwrap_or_else(|e| panic!("expected valid marker line {line:?}, got: {e}"));
            assert_eq!(prepared.holes.len(), 1);
            assert_eq!(prepared.holes[0].line, 2);
            assert_eq!(prepared.holes[0].indent, "    ");
        }
    }

    #[test]
    fn prepare_fill_strips_common_comment_closers_from_inline_hint() {
        let cases = [
            ("    {/* MERCURY:FILL render button */}", "render button"),
            ("    <!-- MERCURY:FILL add nav -->", "add nav"),
            ("    {# MERCURY:FILL loop items #}", "loop items"),
            ("    (* MERCURY:FILL compute x *)", "compute x"),
            ("    /* MERCURY:FILL return sum */", "return sum"),
        ];
        for (line, expected) in cases {
            let src = format!("before\n{line}\nafter\n");
            let prepared = prepare_fill(&FillRequest {
                path: Path::new("a.txt"),
                original: &src,
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            })
            .unwrap();
            let prompt = &prepared.holes[0].messages[1].content;
            assert!(
                prompt.ends_with(&format!("What belongs in the hole: {expected}")),
                "for {line:?}, got prompt: {prompt:?}"
            );
        }

        // Comment closer with no hint text produces no hint line.
        let prepared = prepare_fill(&FillRequest {
            path: Path::new("a.html"),
            original: "<div>\n  <!-- MERCURY:FILL -->\n</div>\n",
            marker: DEFAULT_FILL_MARKER,
            hint: None,
            context: &[],
            instructions: None,
            system: None,
            temperature: None,
            max_tokens: None,
        })
        .unwrap();
        assert!(
            !prepared.holes[0].messages[1]
                .content
                .contains("What belongs in the hole:"),
            "unexpected hint in: {:?}",
            prepared.holes[0].messages[1].content
        );
    }

    #[test]
    fn reindent_handles_tabs_utf8_whitespace_and_blank_lines() {
        // 4-space model output into a 2-tab hole is reindented to tabs while keeping relative indent.
        assert_eq!(reindent("    a\n      b", "\t\t"), "\t\ta\n\t\t  b");
        // Output that already starts with the target tab indent is left unchanged.
        assert_eq!(reindent("\t\ta\n\t\t\tb", "\t\t"), "\t\ta\n\t\t\tb");
        // Mixed U+3000 (3-byte UTF-8 whitespace) and ASCII spaces never panics.
        assert_eq!(reindent("\u{3000}a\n  b", "    "), "    \u{3000}a\n      b");
        // Shared U+3000 leading whitespace is stripped cleanly on char boundaries.
        assert_eq!(reindent("\u{3000}a\n\u{3000}  b", "    "), "    a\n      b");
        // Empty and whitespace-only interior lines stay empty without trailing spaces or tabs.
        assert_eq!(reindent("  a\n   \n\n  b", "\t"), "\ta\n\n\n\tb");
    }

    #[test]
    fn compose_system_prompts_for_edit_fill_and_gen() {
        // Edit: preserves EDIT_SYSTEM first and appends headings; whitespace-only treated as absent.
        let base_edit = prepare_edit(&EditRequest {
            path: Path::new("a.rs"),
            original: "fn a() {}\n",
            instruction: "noop",
            range: None,
            context: &[],
            instructions: Some("   "),
            system: Some("\t\n "),
            temperature: None,
            max_tokens: None,
            skip_safety_guards: false,
            patch: false,
        })
        .unwrap();
        assert_eq!(base_edit.messages[0].content, EDIT_SYSTEM);

        let full_edit = prepare_edit(&EditRequest {
            path: Path::new("a.rs"),
            original: "fn a() {}\n",
            instruction: "noop",
            range: None,
            context: &[],
            instructions: Some("Follow repo style."),
            system: Some("Use anyhow::Context."),
            temperature: None,
            max_tokens: None,
            skip_safety_guards: false,
            patch: false,
        })
        .unwrap();
        assert_eq!(
            full_edit.messages[0].content,
            format!(
                "{EDIT_SYSTEM}\n\nProject instructions:\nFollow repo style.\n\nAdditional instructions:\nUse anyhow::Context."
            )
        );

        // Fill: preserves FILL_SYSTEM first.
        let full_fill = prepare_fill(&FillRequest {
            path: Path::new("a.rs"),
            original: "fn a() {\n    // MERCURY:FILL\n}\n",
            marker: DEFAULT_FILL_MARKER,
            hint: None,
            context: &[],
            instructions: Some("No unwrap()."),
            system: Some("Return Result."),
            temperature: None,
            max_tokens: None,
        })
        .unwrap();
        assert_eq!(
            full_fill.holes[0].messages[0].content,
            format!(
                "{FILL_SYSTEM}\n\nProject instructions:\nNo unwrap().\n\nAdditional instructions:\nReturn Result."
            )
        );

        // Gen: omits system message when both absent/whitespace; prepends project instructions before system.
        let (empty_gen, _) = prepare_gen(&GenRequest {
            prompt: "hi".into(),
            system: Some("   ".into()),
            instructions: Some("".into()),
            context: Vec::new(),
            history: Vec::new(),
            code_only: false,
            schema: None,
            max_tokens: None,
            temperature: None,
        });
        assert_eq!(empty_gen.len(), 1);
        assert_eq!(empty_gen[0].role, "user");

        let (both_gen, _) = prepare_gen(&GenRequest {
            prompt: "hi".into(),
            system: Some("One-off rule.".into()),
            instructions: Some("Repo rule.".into()),
            context: Vec::new(),
            history: Vec::new(),
            code_only: false,
            schema: None,
            max_tokens: None,
            temperature: None,
        });
        assert_eq!(both_gen.len(), 2);
        assert_eq!(both_gen[0].role, "system");
        assert_eq!(
            both_gen[0].content,
            "Project instructions:\nRepo rule.\n\nAdditional instructions:\nOne-off rule."
        );

        let (multi_turn, _) = prepare_gen(&GenRequest {
            prompt: "Add pagination".into(),
            system: Some("Be concise.".into()),
            instructions: None,
            context: Vec::new(),
            history: vec![
                Message::user("Write SQL"),
                Message::assistant("SELECT * FROM users;"),
            ],
            code_only: false,
            schema: None,
            max_tokens: None,
            temperature: None,
        });
        assert_eq!(
            multi_turn,
            vec![
                Message::system("Be concise."),
                Message::user("Write SQL"),
                Message::assistant("SELECT * FROM users;"),
                Message::user("Add pagination"),
            ]
        );
    }

    #[test]
    fn resolve_symbol_gates_python_blocks_for_brace_language_class_inheritance() {
        // C++ Allman and K&R multi-line inheritance across .cpp, .hpp, .hh, and .hxx.
        let cpp_allman = r#"class Widget :
    public Base,
    private Mixin
{
    int value;
};

int helper() { return 0; }
"#;
        for file in ["widget.cpp", "widget.hpp", "widget.hh", "widget.hxx"] {
            assert_eq!(
                resolve_edit_range_for_path(
                    Some(Path::new(file)),
                    cpp_allman,
                    None,
                    None,
                    Some("Widget"),
                )
                .unwrap(),
                Some(LineRange { start: 1, end: 6 }),
                "Allman C++ class failed for {file}"
            );
        }

        let cpp_kr = r#"class Widget :
    public Base,
    private Mixin {
    int value;
};

int helper() { return 0; }
"#;
        for file in ["widget.cpp", "widget.hpp", "widget.hh", "widget.hxx"] {
            assert_eq!(
                resolve_edit_range_for_path(
                    Some(Path::new(file)),
                    cpp_kr,
                    None,
                    None,
                    Some("Widget"),
                )
                .unwrap(),
                Some(LineRange { start: 1, end: 5 }),
                "K&R C++ class failed for {file}"
            );
        }

        // C# Allman and K&R multi-line inheritance.
        let cs_allman = r#"class Service :
    IBaseService,
    IDisposable
{
    public void Dispose() {}
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("Service.cs")),
                cs_allman,
                None,
                None,
                Some("Service"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 6 })
        );

        let cs_kr = r#"class Service :
    IBaseService,
    IDisposable {
    public void Dispose() {}
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("Service.cs")),
                cs_kr,
                None,
                None,
                Some("Service"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 5 })
        );

        // Kotlin Allman and K&R multi-line inheritance.
        let kt_allman = r#"class Service :
    BaseService(),
    Runnable
{
    override fun run() {}
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("Service.kt")),
                kt_allman,
                None,
                None,
                Some("Service"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 6 })
        );

        let kt_kr = r#"class Service :
    BaseService(),
    Runnable {
    override fun run() {}
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("Service.kt")),
                kt_kr,
                None,
                None,
                Some("Service"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 5 })
        );

        // Swift Allman and K&R multi-line inheritance.
        let swift_allman = r#"class ViewModel :
    ObservableObject,
    Sendable
{
    var count = 0
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("ViewModel.swift")),
                swift_allman,
                None,
                None,
                Some("ViewModel"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 6 })
        );

        let swift_kr = r#"class ViewModel:
    ObservableObject,
    Sendable {
    var count = 0
}
"#;
        assert_eq!(
            resolve_edit_range_for_path(
                Some(Path::new("ViewModel.swift")),
                swift_kr,
                None,
                None,
                Some("ViewModel"),
            )
            .unwrap(),
            Some(LineRange { start: 1, end: 5 })
        );

        // Regression: Python class blocks work both with a .py/.pyi path and without a path.
        let py_src = r#"class Loader(
    BaseLoader,
):
    def run(self):
        return 1

def after():
    return 2
"#;
        for path in [
            Some(Path::new("loader.py")),
            Some(Path::new("loader.pyi")),
            None,
        ] {
            assert_eq!(
                resolve_edit_range_for_path(path, py_src, None, None, Some("Loader")).unwrap(),
                Some(LineRange { start: 1, end: 5 }),
                "Python class failed for path {path:?}"
            );
        }

        // Unterminated colon header in a brace-delimited language errors instead of truncating.
        let err = resolve_edit_range_for_path(
            Some(Path::new("broken.cpp")),
            "class Broken :\n",
            None,
            None,
            Some("Broken"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unterminated declaration for symbol `Broken`"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn fill_multi_marker_aggregates_errors_in_line_order_and_preserves_meta() {
        let server = crate::test_support::MockServer::start_with_handler(|_, body| {
            let (content, finish, prompt_tok, comp_tok) =
                if body.contains("What belongs in the hole: hint-first") {
                    ("```rs\n\n```", "stop", 10, 5)
                } else if body.contains("What belongs in the hole: hint-second") {
                    ("```rs\nlet ok = 2;\n```", "stop", 20, 15)
                } else {
                    ("```rs\nlet cut = 3", "length", 30, 25)
                };
            (
                200,
                json!({
                    "model": "test-model",
                    "choices": [{
                        "message": { "role": "assistant", "content": content },
                        "finish_reason": finish,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                    }
                }),
            )
        });
        let client = crate::test_support::mock_client_for_url(&server.url);
        let original = "\
fn demo() {
    // MERCURY:FILL hint-first
    let mid = 0;
    // MERCURY:FILL hint-second
    let end = 0;
    // MERCURY:FILL hint-third
}
";
        let err = fill(
            &client,
            &FillRequest {
                path: Path::new("test.rs"),
                original,
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            },
        )
        .await
        .unwrap_err();

        let msg = format!("{err:#}");
        let pos_line2 = msg
            .find("test.rs:2: model returned an empty fill")
            .unwrap_or_else(|| panic!("missing line 2 error in: {msg}"));
        let pos_line6 = msg
            .find("test.rs:6: fill output was cut off (finish_reason=length)")
            .unwrap_or_else(|| panic!("missing line 6 error in: {msg}"));
        assert!(
            pos_line2 < pos_line6,
            "expected errors in line order, got: {msg}"
        );
        assert!(
            !msg.contains("test.rs:4:"),
            "succeeded marker should not appear in errors: {msg}"
        );

        let meta = error_meta(&err).expect("expected aggregated Meta on failed fill");
        assert_eq!(meta.usage.prompt_tokens, 60);
        assert_eq!(meta.usage.completion_tokens, 45);
    }

    #[tokio::test]
    async fn fill_multi_marker_all_provider_errors_has_no_meta() {
        let server = crate::test_support::MockServer::start(|_| (400, json!({"error": "bad"})));
        let client = crate::test_support::mock_client_for_url(&server.url);
        let original =
            "fn f() {\n    // MERCURY:FILL one\n    let x = 1;\n    // MERCURY:FILL two\n}\n";
        let err = fill(
            &client,
            &FillRequest {
                path: Path::new("bad.rs"),
                original,
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                context: &[],
                instructions: None,
                system: None,
                temperature: None,
                max_tokens: None,
            },
        )
        .await
        .unwrap_err();

        let msg = format!("{err:#}");
        let pos2 = msg
            .find("bad.rs:2:")
            .unwrap_or_else(|| panic!("missing line 2 error in: {msg}"));
        let pos4 = msg
            .find("bad.rs:4:")
            .unwrap_or_else(|| panic!("missing line 4 error in: {msg}"));
        assert!(pos2 < pos4, "expected line order, got: {msg}");
        assert!(
            error_meta(&err).is_none(),
            "expected no Meta when no provider call succeeded"
        );
    }

    #[tokio::test]
    async fn edit_post_llm_failures_preserve_meta_while_pre_llm_errors_do_not() {
        let orig = "use std::fs;\nfn main() {}\n";

        // Truncated response
        let server = crate::test_support::MockServer::start(|_| {
            (
                200,
                json!({
                    "model": "test-model",
                    "choices": [{
                        "message": { "role": "assistant", "content": "```rs\nfn main(" },
                        "finish_reason": "length",
                    }],
                    "usage": { "prompt_tokens": 12, "completion_tokens": 34 }
                }),
            )
        });
        let client = crate::test_support::mock_client_for_url(&server.url);
        let err = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, false),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("finish_reason=length"));
        let meta = error_meta(&err).expect("expected Meta on truncated edit");
        assert_eq!(meta.usage.prompt_tokens, 12);
        assert_eq!(meta.usage.completion_tokens, 34);

        // Empty whole-file response
        let server = crate::test_support::MockServer::start(|_| {
            (
                200,
                json!({
                    "model": "test-model",
                    "choices": [{
                        "message": { "role": "assistant", "content": "```rs\n\n```" },
                        "finish_reason": "stop",
                    }],
                    "usage": { "prompt_tokens": 14, "completion_tokens": 2 }
                }),
            )
        });
        let client = crate::test_support::mock_client_for_url(&server.url);
        let err = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, false),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("empty file"));
        let meta = error_meta(&err).expect("expected Meta on empty edit");
        assert_eq!(meta.usage.prompt_tokens, 14);
        assert_eq!(meta.usage.completion_tokens, 2);

        // Safety-guard rejection
        let server = crate::test_support::MockServer::start(|_| {
            (
                200,
                json!({
                    "model": "test-model",
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "```rs\n// ... existing code ...\nfn main() {}\n```"
                        },
                        "finish_reason": "stop",
                    }],
                    "usage": { "prompt_tokens": 18, "completion_tokens": 9 }
                }),
            )
        });
        let client = crate::test_support::mock_client_for_url(&server.url);
        let err = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, false),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("placeholder marker"));
        let meta = error_meta(&err).expect("expected Meta on safety-guard edit failure");
        assert_eq!(meta.usage.prompt_tokens, 18);
        assert_eq!(meta.usage.completion_tokens, 9);

        // Pre-LLM provider error has no Meta
        let server = crate::test_support::MockServer::start(|_| (400, json!({"error": "bad"})));
        let client = crate::test_support::mock_client_for_url(&server.url);
        let err = edit(
            &client,
            &make_req(Path::new("a.rs"), orig, "edit", None, false),
        )
        .await
        .unwrap_err();
        assert!(error_meta(&err).is_none());
    }

    #[test]
    fn normalize_diff_path_handles_relative_dot_backslash_and_absolute_paths() {
        assert_eq!(
            normalize_diff_path_with_roots("src/foo.rs", &[]),
            "src/foo.rs"
        );
        assert_eq!(
            normalize_diff_path_with_roots("./src/foo.rs", &[]),
            "src/foo.rs"
        );
        assert_eq!(
            normalize_diff_path_with_roots("././src/./foo.rs", &[]),
            "src/foo.rs"
        );
        assert_eq!(
            normalize_diff_path_with_roots(r"src\foo.rs", &[]),
            "src/foo.rs"
        );
        assert_eq!(
            normalize_diff_path_with_roots(r".\src\foo.rs", &[]),
            "src/foo.rs"
        );
        assert_eq!(normalize_diff_path_with_roots("-", &[]), "-");
        assert_eq!(
            normalize_diff_path_with_roots("/tmp/codex/config.toml", &[]),
            "tmp/codex/config.toml"
        );
        assert_eq!(
            normalize_diff_path_with_roots("///tmp/codex/config.toml", &[]),
            "tmp/codex/config.toml"
        );

        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let sub = repo.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        let file_in_repo = repo.join("src").join("foo.rs");
        std::fs::create_dir_all(file_in_repo.parent().unwrap()).unwrap();
        std::fs::write(&file_in_repo, "fn a() {}\n").unwrap();

        assert_eq!(
            normalize_diff_path_with_roots(
                &file_in_repo.display().to_string(),
                &[repo.as_path(), sub.as_path()]
            ),
            "src/foo.rs"
        );

        let diff = unified_diff(
            &file_in_repo.display().to_string(),
            "fn a() {}\n",
            "fn b() {}\n",
        );
        assert!(
            diff.starts_with("--- a/src/foo.rs\n+++ b/src/foo.rs\n"),
            "unexpected diff headers:\n{diff}"
        );

        let dot_diff = unified_diff("./src/foo.rs", "fn a() {}\n", "fn b() {}\n");
        assert!(
            dot_diff.starts_with("--- a/src/foo.rs\n+++ b/src/foo.rs\n"),
            "unexpected dot-relative diff headers:\n{dot_diff}"
        );

        let out_of_tree = dir.path().join("outside").join("config.toml");
        let out_diff = unified_diff(&out_of_tree.display().to_string(), "a = 1\n", "a = 2\n");
        assert!(
            !out_diff.contains("a//") && !out_diff.contains("b//"),
            "out-of-tree diff should not contain double slashes:\n{out_diff}"
        );
    }
}
