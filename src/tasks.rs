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

/// Parse an opening backtick fence line (3+ leading backticks, no backticks in info string).
fn parse_open_fence(line: &str) -> Option<usize> {
    let trimmed = line.trim_start();
    let ticks = trimmed.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 || trimmed[ticks..].contains('`') {
        return None;
    }
    Some(ticks)
}

/// True when `line` is a closing fence with at least `min_ticks` backticks.
fn is_close_fence(line: &str, min_ticks: usize) -> bool {
    let t = line.trim();
    t.len() >= min_ticks && t.bytes().all(|b| b == b'`')
}

/// Heuristic for brief conversational filler around a fenced block (e.g. "Sure!", "Done").
/// Rejects Markdown structural lines (headings, lists, blockquotes, tables, rules) and long prose.
fn is_short_filler_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.len() > 120 {
        return false;
    }
    !(t.starts_with('#')
        || t.starts_with("- ")
        || t.starts_with("* ")
        || t.starts_with("+ ")
        || t.starts_with("> ")
        || t.starts_with('|')
        || t.starts_with("---")
        || t.starts_with("***"))
}

/// Extract model output from a fenced code block. Only unwraps an outer fence
/// when it wraps the reply (optionally with brief one-line filler around a
/// single fenced block), leaving unfenced Markdown with embedded blocks intact.
/// Closing fences must be at least as long as the opening fence so nested
/// fences survive. Text without an outer fence is returned trimmed of
/// surrounding blank lines.
pub fn extract_code(raw: &str) -> String {
    let text = strip_think(raw);
    let lines: Vec<&str> = text.lines().collect();
    let first_non_empty = lines.iter().position(|l| !l.trim().is_empty());
    let last_non_empty = lines.iter().rposition(|l| !l.trim().is_empty());
    let open = lines
        .iter()
        .enumerate()
        .find_map(|(i, l)| parse_open_fence(l).map(|n| (i, n)));

    if let (Some((o, fence_len)), Some(first), Some(last)) = (open, first_non_empty, last_non_empty)
    {
        let close = lines
            .iter()
            .enumerate()
            .skip(o + 1)
            .rev()
            .find_map(|(i, l)| is_close_fence(l, fence_len).then_some(i));

        // Exact outer wrapper: the reply starts (and, if closed, ends) with the fence.
        if o == first {
            match close {
                Some(c) if c == last => return lines[o + 1..c].join("\n"),
                None => return lines[o + 1..].join("\n"),
                _ => {}
            }
        }

        // Single fenced block surrounded by at most one short filler line before/after.
        if let Some(c) = close {
            let before_non_empty: Vec<&str> = lines[..o]
                .iter()
                .copied()
                .filter(|l| !l.trim().is_empty())
                .collect();
            let after_non_empty: Vec<&str> = lines[c + 1..]
                .iter()
                .copied()
                .filter(|l| !l.trim().is_empty())
                .collect();
            let has_inner_close = lines[o + 1..c].iter().any(|l| is_close_fence(l, fence_len));

            if !has_inner_close
                && before_non_empty.len() <= 1
                && after_non_empty.len() <= 1
                && before_non_empty.iter().all(|l| is_short_filler_line(l))
                && after_non_empty.iter().all(|l| is_short_filler_line(l))
            {
                return lines[o + 1..c].join("\n");
            }
        }
    }

    text.trim_matches(['\r', '\n']).to_string()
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

/// Detect whether `original` uses CRLF or LF line endings.
/// Mixed-ending files preserve CRLF when any `\r\n` appears.
fn detect_line_ending(original: &str) -> &'static str {
    if original.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

/// Normalize all line endings in `text` to `eol`.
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
    while new.ends_with('\n') || new.ends_with('\r') {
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

    let eol = detect_line_ending(req.original);

    let (user, splice, target_non_empty): (String, Option<Splice>, bool) = match req.range {
        None => (
            format!(
                "{ctx}File `{display}`:\n```{lang}\n{}\n```\n\nInstruction: {}\n\n\
                 Return the entire updated file.",
                req.original.trim_end_matches(['\r', '\n']),
                req.instruction
            ),
            None,
            !req.original.trim().is_empty(),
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
            let region_non_empty = !region.trim().is_empty();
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
                region_non_empty,
            )
        }
    };

    let opts = ChatOptions {
        max_tokens: Some(completion_budget(req.original, 1024)),
        temperature: Some(req.temperature.unwrap_or(0.0)),
        ..Default::default()
    };
    let c = client
        .chat(&[Message::system(EDIT_SYSTEM), Message::user(user)], &opts)
        .await?;
    if c.truncated() {
        bail!("{display}: model output was cut off (finish_reason=length); file left untouched. Try a --lines range.");
    }
    let body = normalize_line_endings(&extract_code(&c.text), eol);
    if body.trim().is_empty() && target_non_empty {
        if splice.is_some() {
            bail!("{display}: model returned an empty region; refusing to apply");
        }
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
    let prefix = lines[..idx].join("\n");
    let suffix = lines[idx + 1..].join("\n");
    let mut user = format!(
        "File `{display}`.\n\nCode BEFORE the hole:\n```{lang}\n{prefix}\n```\n\n\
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
    let eol = detect_line_ending(req.original);
    let filled = extract_code(&c.text);
    if filled.trim().is_empty() {
        return Err(anyhow!("{display}: model returned an empty fill"));
    }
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
    fn unfenced_markdown_with_embedded_blocks_preserved() {
        let md = "# Guide\n\nInstall with:\n\n```sh\ncargo install mercury\n```\n\nRun tests:\n\n```sh\ncargo test\n```";
        assert_eq!(extract_code(md), md);

        let heading_single_block = "# Install\n\n```sh\ncargo install mercury\n```";
        assert_eq!(extract_code(heading_single_block), heading_single_block);

        let two_blocks_short_intro = "Intro\n```sh\na\n```\nMiddle\n```sh\nb\n```";
        assert_eq!(extract_code(two_blocks_short_intro), two_blocks_short_intro);
    }

    #[test]
    fn four_backtick_outer_fence_preserves_nested_three_backtick_fences() {
        let raw = "````markdown\n# Title\n```rust\nfn main() {}\n```\n````";
        assert_eq!(extract_code(raw), "# Title\n```rust\nfn main() {}\n```");

        let with_filler =
            "Here is the updated file:\n````markdown\n# Title\n```rust\nfn main() {}\n```\n````\nDone";
        assert_eq!(
            extract_code(with_filler),
            "# Title\n```rust\nfn main() {}\n```"
        );
    }

    #[test]
    fn line_ending_helpers_preserve_crlf_and_lf() {
        assert_eq!(detect_line_ending("a\r\nb\r\n"), "\r\n");
        assert_eq!(detect_line_ending("a\r\nb\n"), "\r\n");
        assert_eq!(detect_line_ending("a\nb\n"), "\n");
        assert_eq!(detect_line_ending("plain"), "\n");

        assert_eq!(normalize_line_endings("a\nb\n", "\r\n"), "a\r\nb\r\n");
        assert_eq!(normalize_line_endings("a\r\nb\r\n", "\r\n"), "a\r\nb\r\n");
        assert_eq!(normalize_line_endings("a\r\nb\r\n", "\n"), "a\nb\n");

        assert_eq!(match_trailing_newline("a\r\n", "b".into()), "b\r\n");
        assert_eq!(match_trailing_newline("a\r\n", "b\r\n\r\n".into()), "b\r\n");
        assert_eq!(
            match_trailing_newline("a\r\nb", "c\r\nd\r\n".into()),
            "c\r\nd"
        );
    }

    async fn stub_client(reply_text: &str) -> Client {
        use std::collections::BTreeMap;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        use crate::config::Provider;
        use crate::provider::Ledger;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let body = serde_json::json!({
            "model": "stub",
            "choices": [{
                "message": { "role": "assistant", "content": reply_text },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
        })
        .to_string();

        tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                let (read_half, mut write_half) = stream.into_split();
                let mut reader = BufReader::new(read_half);
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(v) = lower.strip_prefix("content-length:") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut req_body = vec![0u8; content_len];
                let _ = reader.read_exact(&mut req_body).await;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = write_half.write_all(resp.as_bytes()).await;
            }
        });

        let provider = Provider {
            base_url: url,
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: BTreeMap::new(),
            timeout_secs: Some(5),
            request_usage_cost: false,
        };
        Client::new(vec![("stub".into(), provider)], Ledger::new(None))
    }

    #[tokio::test]
    async fn edit_rejects_empty_reply_for_non_empty_line_range() {
        let client = stub_client("```\n\n```").await;
        let err = edit(
            &client,
            &EditRequest {
                path: Path::new("a.rs"),
                original: "line1\nline2\nline3\n",
                instruction: "update line 2",
                range: Some(LineRange { start: 2, end: 2 }),
                context: &[],
                temperature: None,
            },
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("empty"));
    }

    #[tokio::test]
    async fn edit_allows_empty_reply_for_whitespace_range_and_empty_file() {
        let client = stub_client("```\n\n```").await;
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("a.rs"),
                original: "line1\n   \nline3\n",
                instruction: "remove blank line",
                range: Some(LineRange { start: 2, end: 2 }),
                context: &[],
                temperature: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "line1\nline3\n");

        let client = stub_client("").await;
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("empty.rs"),
                original: "",
                instruction: "leave empty",
                range: None,
                context: &[],
                temperature: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "");
    }

    #[tokio::test]
    async fn edit_preserves_crlf_line_endings() {
        let client = stub_client("```txt\nONE\nTWO\n```").await;
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("a.txt"),
                original: "one\r\ntwo\r\n",
                instruction: "upper",
                range: None,
                context: &[],
                temperature: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "ONE\r\nTWO\r\n");

        let client = stub_client("```txt\nTWO\nTHREE\n```").await;
        let out = edit(
            &client,
            &EditRequest {
                path: Path::new("a.txt"),
                original: "1\r\n2\r\n3\r\n4\r\n",
                instruction: "upper",
                range: Some(LineRange { start: 2, end: 3 }),
                context: &[],
                temperature: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.new_content, "1\r\nTWO\r\nTHREE\r\n4\r\n");
    }

    #[tokio::test]
    async fn fill_preserves_crlf_line_endings() {
        let client = stub_client("```python\nx = a + b\nreturn x\n```").await;
        let out = fill(
            &client,
            &FillRequest {
                path: Path::new("m.py"),
                original: "def add(a, b):\r\n    # MERCURY:FILL sum\r\n\r\nprint(add(1, 2))\r\n",
                marker: DEFAULT_FILL_MARKER,
                hint: None,
                temperature: None,
                max_tokens: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(out.filled, "    x = a + b\r\n    return x");
        assert_eq!(
            out.new_content,
            "def add(a, b):\r\n    x = a + b\r\n    return x\r\n\r\nprint(add(1, 2))\r\n"
        );
    }
}
