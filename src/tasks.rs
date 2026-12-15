//! Prompt construction and output handling for the three primitive tasks:
//! `gen` (free generation), `edit` (rewrite a file or a line range to an
//! instruction) and `fill` (infill a marked hole). These are deliberately
//! "whole block" tasks: a diffusion LLM denoises a whole span in parallel, so
//! regenerating a complete file or region is its sweet spot.

use std::path::Path;

use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use similar::TextDiff;
use thiserror::Error;

use crate::provider::{ChatOptions, Client, Completion, Message, Usage};

pub const DEFAULT_FILL_MARKER: &str = "MERCURY:FILL";

/// Returned when a model stops with `finish_reason=length` so callers can
/// reliably distinguish truncation (exit 4) from other errors (exit 1).
#[derive(Debug, Error)]
#[error("{message}")]
pub struct TruncatedError {
    pub message: String,
}

const EDIT_SYSTEM: &str = "You are a precise code-editing engine called by another AI agent. \
Apply the requested change and nothing else. Preserve formatting, comments, ordering and \
style of untouched code exactly. Do not add explanations. Output the complete result in a \
single fenced code block.";

const FILL_SYSTEM: &str = "You are a code infilling engine called by another AI agent. You \
receive the code before and after a hole and write only the code that belongs in the hole, \
matching the surrounding indentation and style. Output only that code in a single fenced \
code block, with no explanation and without repeating the surrounding code.";

/// Extract model output from a fenced code block. Uses the first opening fence
/// and the *last* closing fence so files that themselves contain fences survive.
/// Text without fences is returned trimmed of surrounding blank lines.
pub fn extract_code(raw: &str) -> String {
    let text = strip_think(raw);
    let lines: Vec<&str> = text.lines().collect();
    let open = lines.iter().position(|l| l.trim_start().starts_with("```"));
    let close = lines.iter().rposition(|l| l.trim() == "```");
    match (open, close) {
        (Some(o), Some(c)) if c > o => lines[o + 1..c].join("\n"),
        (Some(o), _) => lines[o + 1..].join("\n"),
        _ => text.trim_matches('\n').to_string(),
    }
}

/// Some reasoning models wrap thoughts in <think>…</think>; never treat those as output.
fn strip_think(raw: &str) -> String {
    match (raw.find("<think>"), raw.find("</think>")) {
        (Some(s), Some(e)) if e > s => format!("{}{}", &raw[..s], &raw[e + "</think>".len()..]),
        _ => raw.to_string(),
    }
}

fn fence_lang(path: &Path) -> &str {
    path.extension().and_then(|e| e.to_str()).unwrap_or("")
}

/// Keep the original file's trailing-newline convention.
fn match_trailing_newline(original: &str, mut new: String) -> String {
    let had = original.ends_with('\n');
    while new.ends_with('\n') {
        new.pop();
    }
    if had {
        new.push('\n');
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

pub async fn generate(client: &Client, req: &GenRequest) -> Result<GenResult> {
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

// ---------------------------------------------------------------- edit

pub struct EditRequest<'a> {
    pub path: &'a Path,
    pub original: &'a str,
    pub instruction: &'a str,
    pub range: Option<LineRange>,
    pub context: &'a [(String, String)],
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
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

    let (user, splice): (String, Option<Splice>) = match req.range {
        None => (
            format!(
                "{ctx}File `{display}`:\n```{lang}\n{}\n```\n\nInstruction: {}\n\n\
                 Return the entire updated file.",
                req.original.trim_end_matches('\n'),
                req.instruction
            ),
            None,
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
            )
        }
    };

    let opts = ChatOptions {
        max_tokens: Some(
            req.max_tokens
                .unwrap_or_else(|| completion_budget(req.original, 1024)),
        ),
        temperature: Some(req.temperature.unwrap_or(0.0)),
        ..Default::default()
    };
    let c = client
        .chat(&[Message::system(EDIT_SYSTEM), Message::user(user)], &opts)
        .await?;
    if c.truncated() {
        return Err(TruncatedError {
            message: format!(
                "{display}: model output was cut off (finish_reason=length); file left untouched. Try a --lines range."
            ),
        }
        .into());
    }
    let body = extract_code(&c.text);
    if body.trim().is_empty() && !req.original.trim().is_empty() && splice.is_none() {
        bail!("{display}: model returned an empty file; refusing to apply");
    }
    let new_content = match splice {
        None => match_trailing_newline(req.original, body),
        Some((before, after)) => {
            let mut parts: Vec<String> = before.iter().map(|s| s.to_string()).collect();
            if !body.is_empty() {
                parts.push(body);
            }
            parts.extend(after.iter().map(|s| s.to_string()));
            match_trailing_newline(req.original, parts.join("\n"))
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
        return Err(TruncatedError {
            message: format!(
                "{display}: fill output was cut off (finish_reason=length); raise --max-tokens"
            ),
        }
        .into());
    }
    let filled = extract_code(&c.text);
    if filled.trim().is_empty() {
        return Err(anyhow!("{display}: model returned an empty fill"));
    }
    let filled = reindent(&filled, &indent);
    let mut parts: Vec<String> = lines[..idx].iter().map(|s| s.to_string()).collect();
    parts.push(filled.clone());
    parts.extend(lines[idx + 1..].iter().map(|s| s.to_string()));
    Ok(FillOutcome {
        new_content: match_trailing_newline(req.original, parts.join("\n")),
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
}
