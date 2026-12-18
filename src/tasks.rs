//! Prompt construction and output handling for the three primitive tasks:
//! `gen` (free generation), `edit` (rewrite a file or a line range to an
//! instruction) and `fill` (infill a marked hole). These are deliberately
//! "whole block" tasks: a diffusion LLM denoises a whole span in parallel, so
//! regenerating a complete file or region is its sweet spot.

use std::path::Path;

use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use similar::TextDiff;

use crate::provider::{ChatOptions, Client, Completion, Message, Usage};

pub const DEFAULT_FILL_MARKER: &str = "MERCURY:FILL";

const EDIT_SYSTEM: &str = "You are a precise code-editing engine called by another AI agent. \
Apply the requested change and nothing else. Preserve formatting, comments, ordering and \
style of untouched code exactly. Do not add explanations. Output the complete result in a \
single fenced code block.";

const FILL_SYSTEM: &str = "You are a code infilling engine called by another AI agent. You \
receive the code before and after a hole and write only the code that belongs in the hole, \
matching the surrounding indentation and style. Output only that code in a single fenced \
code block, with no explanation and without repeating the surrounding code.";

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

pub fn unified_diff(path: &str, old: &str, new: &str) -> String {
    TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{path}"), &format!("b/{path}"))
        .to_string()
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

fn byte_to_line(content: &str, byte_idx: usize) -> usize {
    1 + content.as_bytes()[..byte_idx]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
}

/// Resolve a regular expression to a 1-based inclusive line range covering the
/// unique match, expanded to full enclosing lines.
pub fn resolve_regex_range(content: &str, pattern: &str) -> Result<LineRange> {
    let re = regex::Regex::new(pattern).map_err(|e| anyhow!("invalid regex `{pattern}`: {e}"))?;
    let line_count = content.lines().count();
    if line_count == 0 {
        bail!("regex `{pattern}` matched 0 times (file is empty)");
    }
    let matches: Vec<regex::Match<'_>> = re.find_iter(content).collect();
    match matches.as_slice() {
        [] => bail!("regex `{pattern}` matched 0 times"),
        [m] => {
            let start = byte_to_line(content, m.start()).min(line_count);
            let end_byte = m.end().saturating_sub(1).max(m.start());
            let end = byte_to_line(content, end_byte).min(line_count);
            Ok(LineRange { start, end })
        }
        many => {
            let lines: Vec<String> = many
                .iter()
                .map(|m| byte_to_line(content, m.start()).min(line_count).to_string())
                .collect();
            bail!(
                "regex `{pattern}` matched {} times (lines {}); narrow the pattern or use --lines",
                many.len(),
                lines.join(", ")
            )
        }
    }
}

const CONTROL_KEYWORDS: &[&str] = &[
    "if", "else", "elif", "for", "while", "switch", "case", "catch", "except", "return", "throw",
    "new", "delete", "match", "await", "yield", "do", "try", "with", "sizeof", "typeof",
];

fn indent_len(line: &str) -> usize {
    line.bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .map(|b| if b == b'\t' { 4 } else { 1 })
        .sum()
}

fn is_python_decl(line: &str) -> bool {
    let t = line.trim();
    t.starts_with("def ") || t.starts_with("async def ") || t.starts_with("class ")
}

fn signature_opens_brace(lines: &[&str], start: usize) -> bool {
    let mut paren = 0i32;
    let mut seen_paren = false;
    for line in lines.iter().skip(start).take(12) {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                break;
            }
            match bytes[i] {
                b'(' => {
                    paren += 1;
                    seen_paren = true;
                }
                b')' if seen_paren => paren -= 1,
                b'{' if seen_paren && paren <= 0 => return true,
                b';' if seen_paren && paren <= 0 => return false,
                _ => {}
            }
            i += 1;
        }
    }
    false
}

fn attached_leading_start(lines: &[&str], decl_idx: usize) -> usize {
    let mut start = decl_idx;
    while start > 0 {
        let prev = lines[start - 1].trim();
        if prev.is_empty() {
            break;
        }
        if prev.starts_with("///")
            || prev.starts_with("//")
            || prev.starts_with("#[")
            || prev.starts_with('@')
            || prev.starts_with("[[")
            || prev.starts_with("template<")
            || prev.starts_with("template <")
            || (prev.starts_with('#') && !prev.starts_with("#![") && !prev.starts_with("#include"))
        {
            start -= 1;
            continue;
        }
        if prev.ends_with("*/") {
            let mut k = start - 1;
            let mut found = false;
            loop {
                if lines[k].trim().starts_with("/*") {
                    found = true;
                    break;
                }
                if k == 0 {
                    break;
                }
                k -= 1;
            }
            if found {
                start = k;
                continue;
            }
        }
        break;
    }
    start
}

fn scan_python_end(lines: &[&str], decl_idx: usize) -> usize {
    let base_indent = indent_len(lines[decl_idx]);
    let mut paren = 0i32;
    let mut header_end = decl_idx;
    for (i, line) in lines.iter().enumerate().skip(decl_idx) {
        header_end = i;
        for b in line.bytes() {
            match b {
                b'(' | b'[' => paren += 1,
                b')' | b']' => paren -= 1,
                b':' if paren <= 0 => {
                    paren = i32::MIN;
                    break;
                }
                b'#' => break,
                _ => {}
            }
        }
        if paren == i32::MIN {
            break;
        }
    }
    let mut end = header_end;
    for (i, line) in lines.iter().enumerate().skip(header_end + 1) {
        if line.trim().is_empty() {
            continue;
        }
        if indent_len(line) > base_indent {
            end = i;
        } else {
            break;
        }
    }
    end
}

fn skip_quoted(bytes: &[u8], start: usize, quote: u8) -> Option<usize> {
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn scan_brace_end(lines: &[&str], decl_idx: usize) -> usize {
    let (mut depth, mut seen_open, mut in_block_comment) = (0i32, false, false);
    for (line_idx, line) in lines.iter().enumerate().skip(decl_idx) {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if in_block_comment {
                if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                break;
            }
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                in_block_comment = true;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' || bytes[i] == b'`' {
                i = skip_quoted(bytes, i, bytes[i]).unwrap_or(bytes.len());
                continue;
            }
            if bytes[i] == b'\'' {
                let is_char_lit = (bytes.get(i + 1) == Some(&b'\\')
                    && bytes.get(i + 3) == Some(&b'\''))
                    || (bytes.get(i + 1).is_some_and(|&b| b != b'\'')
                        && bytes.get(i + 2) == Some(&b'\''));
                let looks_like_lifetime =
                    i > 0 && matches!(bytes[i - 1], b'&' | b'<' | b'+' | b',' | b'(');
                if is_char_lit {
                    i += if bytes.get(i + 1) == Some(&b'\\') {
                        4
                    } else {
                        3
                    };
                    continue;
                } else if !looks_like_lifetime {
                    if let Some(next) = skip_quoted(bytes, i, b'\'') {
                        i = next;
                        continue;
                    }
                }
            }
            match bytes[i] {
                b'{' => {
                    depth += 1;
                    seen_open = true;
                }
                b'}' if seen_open => {
                    depth -= 1;
                    if depth == 0 {
                        return line_idx;
                    }
                }
                b';' if !seen_open => return line_idx,
                _ => {}
            }
            i += 1;
        }
    }
    if seen_open {
        lines.len().saturating_sub(1)
    } else {
        decl_idx
    }
}

/// Resolve a plain-text symbol declaration (function, class, struct, type, etc.)
/// to a 1-based inclusive line range, including directly attached leading doc
/// comments or attributes.
pub fn resolve_symbol_range(content: &str, name: &str) -> Result<LineRange> {
    let name = name.trim();
    if name.is_empty() {
        bail!("symbol name must not be empty");
    }
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        bail!("symbol `{name}` not found (0 matches; file is empty)");
    }
    let escaped = regex::escape(name);
    let kw_re = regex::Regex::new(&format!(
        r#"^(?:(?:pub(?:\([^)]*\))?|export|default|declare|async|unsafe|const|static|extern(?:\s+"[^"]*")?|abstract|final|sealed|public|private|protected|internal|typedef|inline|virtual|override|readonly)\s+)*(?:(?:fn|def|function\*?|struct|enum|trait|union|class|interface|type|namespace|record|mod|macro_rules!)\s+{escaped}\b|func\s+(?:\([^)]*\)\s+)?{escaped}\b|(?:const|static)\s+{escaped}\b|(?:let|var)\s+{escaped}\b[^=]*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>))"#
    ))?;
    let sig_re = regex::Regex::new(&format!(
        r"^(?:[\w:<>,*&\[\]\s]+\s+)?(?:[\w:]+::)?{escaped}\s*(?:<[^>]*>)?\s*\("
    ))?;

    let mut hits = Vec::new();
    let mut in_block_comment = false;
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if in_block_comment {
            if trimmed.contains("*/") {
                in_block_comment = false;
            }
            continue;
        }
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("--")
        {
            continue;
        }
        if trimmed.starts_with("/*") {
            if !trimmed.contains("*/") {
                in_block_comment = true;
            }
            continue;
        }
        let is_decl = if kw_re.is_match(trimmed) {
            true
        } else if sig_re.is_match(trimmed) {
            let first_word = trimmed
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or("");
            !CONTROL_KEYWORDS.contains(&first_word) && signature_opens_brace(&lines, i)
        } else {
            false
        };
        if is_decl {
            hits.push(i);
        }
    }

    match hits.as_slice() {
        [] => bail!("symbol `{name}` not found (0 matches)"),
        [decl_idx] => {
            let start_idx = attached_leading_start(&lines, *decl_idx);
            let end_idx = if is_python_decl(lines[*decl_idx]) {
                scan_python_end(&lines, *decl_idx)
            } else {
                scan_brace_end(&lines, *decl_idx)
            };
            Ok(LineRange {
                start: start_idx + 1,
                end: end_idx + 1,
            })
        }
        many => {
            let hit_lines: Vec<String> = many.iter().map(|i| (i + 1).to_string()).collect();
            bail!(
                "symbol `{name}` matched {} times (lines {}); use --lines or --regex to disambiguate",
                many.len(),
                hit_lines.join(", ")
            )
        }
    }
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
        }
    }
}

fn completion_budget(input: &str, floor: u32) -> u32 {
    // ~3.5 chars/token, plus headroom for growth; capped to something servers accept.
    let est = (input.len() as f64 / 3.5 * 1.5) as u32 + 256;
    est.clamp(floor, 32_000)
}

// ---------------------------------------------------------------- gen

pub struct GenRequest {
    pub prompt: String,
    pub system: Option<String>,
    pub context: Vec<(String, String)>,
    pub code_only: bool,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct GenResult {
    pub output: String,
    pub truncated: bool,
    pub meta: Meta,
}

fn gen_messages(req: &GenRequest) -> (Vec<Message>, ChatOptions) {
    let mut user = String::new();
    for (path, body) in &req.context {
        user.push_str(&format!("File `{path}`:\n```\n{body}\n```\n\n"));
    }
    user.push_str(&req.prompt);
    if req.code_only {
        user.push_str("\n\nRespond with code only, in a single fenced code block.");
    }
    let mut messages = Vec::new();
    if let Some(s) = &req.system {
        messages.push(Message::system(s.clone()));
    }
    messages.push(Message::user(user));
    let opts = ChatOptions {
        max_tokens: Some(req.max_tokens.unwrap_or(4096)),
        temperature: req.temperature,
        ..Default::default()
    };
    (messages, opts)
}

pub async fn generate(client: &Client, req: &GenRequest) -> Result<GenResult> {
    let (messages, opts) = gen_messages(req);
    let c = client.chat(&messages, &opts).await?;
    let output = if req.code_only {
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
    let (messages, opts) = gen_messages(req);
    let mut filter = ThinkFilter::default();
    let mut output = String::new();
    let c = {
        let mut forward = |delta: &str| {
            let visible = filter.push(delta);
            if !visible.is_empty() {
                output.push_str(&visible);
                sink(&visible);
            }
        };
        client.chat_stream(&messages, &opts, &mut forward).await?
    };
    let rest = filter.finish();
    if !rest.is_empty() {
        output.push_str(&rest);
        sink(&rest);
    }
    Ok(GenResult {
        output,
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
    pub temperature: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct EditOutcome {
    pub new_content: String,
    pub meta: Meta,
}

fn context_block(context: &[(String, String)]) -> String {
    let mut s = String::new();
    for (path, body) in context {
        s.push_str(&format!(
            "Reference file `{path}` (read-only):\n```\n{body}\n```\n\n"
        ));
    }
    s
}

/// Lines before and after an edited region.
type Splice<'a> = (Vec<&'a str>, Vec<&'a str>);

pub async fn edit(client: &Client, req: &EditRequest<'_>) -> Result<EditOutcome> {
    let display = req.path.display().to_string();
    let lang = fence_lang(req.path);
    let ctx = context_block(req.context);

    let (user, splice, max_tokens): (String, Option<Splice>, u32) = match req.range {
        None => (
            format!(
                "{ctx}File `{display}`:\n```{lang}\n{}\n```\n\nInstruction: {}\n\n\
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
                    "{ctx}File `{display}`, code before the region:\n```{lang}\n{}\n```\n\n\
                     REGION to rewrite (lines {}-{}):\n```{lang}\n{region}\n```\n\n\
                     Code after the region:\n```{lang}\n{}\n```\n\nInstruction: {}\n\n\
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

    let opts = ChatOptions {
        max_tokens: Some(max_tokens),
        temperature: Some(req.temperature.unwrap_or(0.0)),
        ..Default::default()
    };
    let c = client
        .chat(&[Message::system(EDIT_SYSTEM), Message::user(user)], &opts)
        .await?;
    if c.truncated() {
        bail!("{display}: model output was cut off (finish_reason=length); file left untouched. Try --lines, --regex, or --symbol to target a smaller region.");
    }
    let body = extract_code(&c.text);
    if body.trim().is_empty() && !req.original.trim().is_empty() && splice.is_none() {
        bail!("{display}: model returned an empty file; refusing to apply");
    }
    let eol = detect_line_ending(req.original);
    let body = normalize_line_endings(&body, eol);
    let new_content = match splice {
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
    Ok(EditOutcome {
        new_content,
        meta: Meta::from(&c),
    })
}

// ---------------------------------------------------------------- fill

pub struct FillRequest<'a> {
    pub path: &'a Path,
    pub original: &'a str,
    pub marker: &'a str,
    pub hint: Option<&'a str>,
    pub context: &'a [(String, String)],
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

pub async fn fill(client: &Client, req: &FillRequest<'_>) -> Result<FillOutcome> {
    let display = req.path.display().to_string();
    let lines: Vec<&str> = req.original.lines().collect();
    let hits: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.contains(req.marker))
        .map(|(i, _)| i)
        .collect();
    let idx = match hits.as_slice() {
        [i] => *i,
        [] => bail!("{display}: marker `{}` not found", req.marker),
        _ => bail!(
            "{display}: marker `{}` appears {} times; fill one hole per call",
            req.marker,
            hits.len()
        ),
    };
    let marker_line = lines[idx];
    let indent: String = marker_line
        .chars()
        .take_while(|c| c.is_whitespace())
        .collect();
    let inline_hint = marker_line
        .split_once(req.marker)
        .map(|(_, rest)| rest.trim().trim_end_matches("*/").trim())
        .filter(|s| !s.is_empty());
    let hint = req.hint.or(inline_hint);

    let lang = fence_lang(req.path);
    let ctx = context_block(req.context);
    let prefix = lines[..idx].join("\n");
    let suffix = lines[idx + 1..].join("\n");
    let mut user = format!(
        "{ctx}File `{display}`.\n\nCode BEFORE the hole:\n```{lang}\n{prefix}\n```\n\n\
         Code AFTER the hole:\n```{lang}\n{suffix}\n```\n\n\
         The hole is at indentation {:?}.",
        indent
    );
    if let Some(h) = hint {
        user.push_str(&format!("\nWhat belongs in the hole: {h}"));
    }
    let opts = ChatOptions {
        max_tokens: Some(req.max_tokens.unwrap_or(2048)),
        temperature: Some(req.temperature.unwrap_or(0.0)),
        ..Default::default()
    };
    let c = client
        .chat(&[Message::system(FILL_SYSTEM), Message::user(user)], &opts)
        .await?;
    if c.truncated() {
        bail!("{display}: fill output was cut off (finish_reason=length); raise --max-tokens");
    }
    let filled = extract_code(&c.text);
    if filled.trim().is_empty() {
        return Err(anyhow!("{display}: model returned an empty fill"));
    }
    let eol = detect_line_ending(req.original);
    let filled = normalize_line_endings(&reindent(&filled, &indent), eol);
    let mut parts: Vec<String> = lines[..idx].iter().map(|s| s.to_string()).collect();
    parts.push(filled.clone());
    parts.extend(lines[idx + 1..].iter().map(|s| s.to_string()));
    Ok(FillOutcome {
        new_content: match_trailing_newline(req.original, parts.join(eol)),
        filled,
        line: idx + 1,
        meta: Meta::from(&c),
    })
}

/// If the model returned the fill flush-left, shift it to the hole's indentation.
fn reindent(code: &str, indent: &str) -> String {
    if indent.is_empty() {
        return code.to_string();
    }
    let min = code
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.len() - l.trim_start().len())
        .min()
        .unwrap_or(0);
    if min >= indent.len() {
        return code.to_string();
    }
    code.lines()
        .map(|l| {
            if l.trim().is_empty() {
                String::new()
            } else {
                format!("{indent}{}", &l[min..])
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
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

    async fn mock_client(
        reply_text: &'static str,
    ) -> (
        Client,
        std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    ) {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        use crate::config::Provider;
        use crate::provider::Ledger;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let recorded: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_srv = recorded.clone();

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap_or(0);
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).await.unwrap();
            let req: serde_json::Value = serde_json::from_slice(&body).unwrap();
            recorded_srv.lock().unwrap().push(req);
            let resp = serde_json::json!({
                "model": "stub",
                "choices": [{ "message": { "role": "assistant", "content": reply_text }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
            })
            .to_string();
            let http = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{resp}",
                resp.len()
            );
            stream.write_all(http.as_bytes()).await.unwrap();
        });

        let provider = Provider {
            base_url: url,
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: BTreeMap::new(),
            profiles: BTreeMap::new(),
            timeout_secs: None,
            request_usage_cost: false,
        };
        (
            Client::new(vec![("stub".into(), provider)], Ledger::new(None)),
            recorded,
        )
    }

    #[tokio::test]
    async fn edit_preserves_crlf_whole_file_and_range() {
        let (client, recorded) = mock_client("```rs\nline1\nline2_new\nline3\n```").await;
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("test.rs"),
                original: "line1\r\nline2\r\nline3\r\n",
                instruction: "update",
                range: None,
                context: &[],
                temperature: None,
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

        let (client, _) = mock_client("```rs\nline2_a\nline2_b\n```").await;
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("test.rs"),
                original: "line1\r\nline2\r\nline3\r\n",
                instruction: "update line 2",
                range: Some(LineRange { start: 2, end: 2 }),
                context: &[],
                temperature: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "line1\r\nline2_a\r\nline2_b\r\nline3\r\n");
    }

    #[tokio::test]
    async fn fill_preserves_crlf() {
        let (client, _) = mock_client("```rs\nlet a = 1;\nlet b = 2;\n```").await;
        let out = fill(
            &client,
            &FillRequest {
                path: Path::new("test.rs"),
                original: "fn f() {\r\n    // MERCURY:FILL\r\n}\r\n",
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                context: &[],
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
    fn regex_range_single_and_multiline_matches() {
        let src = "line one\nstruct Config {\n    timeout: u64,\n}\nline five\n";
        assert_eq!(
            resolve_regex_range(src, "timeout: u64").unwrap(),
            LineRange { start: 3, end: 3 }
        );
        assert_eq!(
            resolve_regex_range(src, r"struct Config \{[\s\S]*?\}").unwrap(),
            LineRange { start: 2, end: 4 }
        );
        // Trailing newline in match must not pull in the following line.
        assert_eq!(
            resolve_regex_range(src, "line one\n").unwrap(),
            LineRange { start: 1, end: 1 }
        );
    }

    #[test]
    fn regex_range_errors_on_invalid_zero_and_ambiguous() {
        let src = "alpha\nbeta\nalpha\n";
        let inv = resolve_regex_range(src, "[unclosed")
            .unwrap_err()
            .to_string();
        assert!(inv.contains("invalid regex"), "got: {inv}");

        let zero = resolve_regex_range(src, "gamma").unwrap_err().to_string();
        assert!(zero.contains("0 times"), "got: {zero}");

        let dup = resolve_regex_range(src, "alpha").unwrap_err().to_string();
        assert!(
            dup.contains("2 times") && dup.contains("1, 3"),
            "got: {dup}"
        );
    }

    #[test]
    fn symbol_range_brace_delimited_and_attached_docs() {
        let rust_src = "\
// unrelated file header

/// Verifies a token.
/// Checks expiry too.
#[inline]
pub async fn verify_token<'a>(tok: &'a str) -> bool {
    let brace = \"}\"; // }
    !tok.is_empty() && !brace.is_empty()
}

fn other() {}
";
        assert_eq!(
            resolve_symbol_range(rust_src, "verify_token").unwrap(),
            LineRange { start: 3, end: 9 }
        );
        assert_eq!(
            resolve_symbol_range(rust_src, "other").unwrap(),
            LineRange { start: 11, end: 11 }
        );

        let go_src = "\
package auth

// Verify checks a token.
func (s *Server) Verify(tok string) bool {
    return len(tok) > 0
}
";
        assert_eq!(
            resolve_symbol_range(go_src, "Verify").unwrap(),
            LineRange { start: 3, end: 6 }
        );

        let ts_src = "\
/** Formats a user. */
export const formatUser = (name: string) => {
    return `{${name}}`;
};
";
        assert_eq!(
            resolve_symbol_range(ts_src, "formatUser").unwrap(),
            LineRange { start: 1, end: 4 }
        );

        let c_src = "\
int helper(int x);

static int compute(int x) {
    if (helper(x)) {
        return x + 1;
    }
    return 0;
}
";
        assert_eq!(
            resolve_symbol_range(c_src, "compute").unwrap(),
            LineRange { start: 3, end: 8 }
        );

        let java_src = "\
public class Auth {
    @Override
    public boolean verify(String tok) {
        return tok != null;
    }
}
";
        assert_eq!(
            resolve_symbol_range(java_src, "verify").unwrap(),
            LineRange { start: 2, end: 5 }
        );
    }

    #[test]
    fn symbol_range_python_indentation_and_decorators() {
        let py_src = "\
# module comment

# Validates payload
@staticmethod
def verify_token(
    token: str,
) -> bool:
    if not token:
        return False

    return True


def next_fn():
    pass
";
        assert_eq!(
            resolve_symbol_range(py_src, "verify_token").unwrap(),
            LineRange { start: 3, end: 11 }
        );
        assert_eq!(
            resolve_symbol_range(py_src, "next_fn").unwrap(),
            LineRange { start: 14, end: 15 }
        );
    }

    #[test]
    fn symbol_range_errors_on_missing_and_duplicate() {
        let src = "fn dup() {\n    1\n}\n\nfn dup() {\n    2\n}\n";
        let miss = resolve_symbol_range(src, "absent").unwrap_err().to_string();
        assert!(miss.contains("0 matches"), "got: {miss}");

        let dup = resolve_symbol_range(src, "dup").unwrap_err().to_string();
        assert!(
            dup.contains("2 times") && dup.contains("1, 5"),
            "got: {dup}"
        );
    }
}
