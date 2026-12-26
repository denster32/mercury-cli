//! Interactive zero-dependency multi-turn chat REPL for `mercury chat`.

use std::io::Write;
use std::path::PathBuf;

use anyhow::{bail, Result};
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

use crate::conversations::{self, ConversationTurn, MAX_CONVERSATIONS};
use crate::logs;
use crate::ops::{self, ShutdownRx};
use crate::provider::{Client, Message, ProviderError};
use crate::tasks::{self, GenRequest};

const HELP_TEXT: &str = "\
Commands:
  /help          Show this help message
  /reset         Clear conversation history and start a new thread
  /multi         Enter multi-line input mode (end with /multi, /end, or \"\"\")
  \"\"\"            Start/end a multi-line prompt block
  /exit, /quit   Exit the chat session (or press Ctrl-D)";

/// Session configuration for [`run_repl`].
pub struct ChatConfig {
    pub base_system: Option<String>,
    pub initial_system: Option<String>,
    pub instructions: Option<String>,
    pub initial_context: Vec<(String, String)>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub stream: bool,
    pub quiet: bool,
    pub history: Vec<Message>,
    pub conversation_id: Option<String>,
    pub conversations_path: Option<PathBuf>,
    pub secrets: Vec<String>,
}

async fn prompt_line<R: AsyncBufRead + Unpin, W: Write>(
    reader: &mut R,
    err: &mut W,
    shutdown: &mut Option<ShutdownRx>,
    prompt: &str,
    buf: &mut String,
) -> Result<usize> {
    if let Some(sig) = ops::shutdown_signal(shutdown.as_ref()) {
        bail!("interrupted by {}", ops::signal_label(sig));
    }
    write!(err, "{prompt}")?;
    err.flush()?;
    buf.clear();
    tokio::select! {
        biased;
        sig = ops::wait_for_shutdown(shutdown) => bail!("interrupted by {}", ops::signal_label(sig)),
        res = reader.read_line(buf) => Ok(res?),
    }
}

async fn read_multiline<R: AsyncBufRead + Unpin, W: Write>(
    reader: &mut R,
    err: &mut W,
    shutdown: &mut Option<ShutdownRx>,
    initial: Option<&str>,
    slash_mode: bool,
) -> Result<Option<String>> {
    let mut lines: Vec<String> = initial
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .into_iter()
        .collect();
    let mut line = String::new();
    while prompt_line(reader, err, shutdown, "... ", &mut line).await? > 0 {
        let raw = line.trim_end_matches(['\r', '\n']);
        let trimmed = raw.trim();
        if trimmed == "\"\"\"" || (slash_mode && matches!(trimmed, "/multi" | "/end")) {
            break;
        }
        if !slash_mode && trimmed.ends_with("\"\"\"") {
            if let Some(prefix) = raw.trim_end().strip_suffix("\"\"\"") {
                if !prefix.is_empty() {
                    lines.push(prefix.to_string());
                }
            }
            break;
        }
        lines.push(raw.to_string());
    }
    let joined = lines.join("\n");
    Ok((!joined.trim().is_empty()).then_some(joined))
}

fn format_turn_stats(meta: &tasks::Meta, cid: Option<&str>) -> String {
    let cost = meta
        .usage
        .cost_usd
        .map(|c| format!("${c:.4}"))
        .unwrap_or_else(|| "cost n/a".into());
    format!(
        "{}/{}{} · {} out tok · {:.1}s{} · {}{}",
        meta.provider,
        meta.model,
        if meta.diffusion { " (diffusion)" } else { "" },
        meta.usage.completion_tokens,
        meta.latency_ms as f64 / 1000.0,
        meta.tokens_per_sec
            .map(|t| format!(" · {t:.0} tok/s"))
            .unwrap_or_default(),
        cost,
        cid.map(|id| format!(" · cid {id}")).unwrap_or_default(),
    )
}

/// Run the interactive multi-turn chat REPL until `/exit`, `/quit`, EOF, or shutdown.
pub async fn run_repl<R: AsyncBufRead + Unpin, WOut: Write + Send, WErr: Write>(
    client: &Client,
    cfg: ChatConfig,
    reader: &mut R,
    out: &mut WOut,
    err: &mut WErr,
    mut shutdown: Option<ShutdownRx>,
) -> Result<u8> {
    let mut history = cfg.history;
    let mut conversation_id = cfg.conversation_id;
    let mut active_system = cfg.initial_system;
    let mut context_attached = false;
    let mut line = String::new();

    while prompt_line(reader, err, &mut shutdown, "> ", &mut line).await? > 0 {
        let raw = line.trim_end_matches(['\r', '\n']);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }

        let prompt = match trimmed {
            "/exit" | "/quit" => break,
            "/help" => {
                writeln!(err, "{HELP_TEXT}")?;
                continue;
            }
            "/reset" => {
                history.clear();
                conversation_id = None;
                active_system = cfg.base_system.clone();
                context_attached = false;
                writeln!(err, "mercury: conversation reset")?;
                continue;
            }
            "/multi" => match read_multiline(reader, err, &mut shutdown, None, true).await? {
                Some(block) => block,
                None => continue,
            },
            _ if trimmed.starts_with("\"\"\"") => {
                let after = &trimmed[3..];
                if let Some(inline) = after.strip_suffix("\"\"\"") {
                    if inline.trim().is_empty() {
                        continue;
                    }
                    inline.to_string()
                } else {
                    match read_multiline(reader, err, &mut shutdown, Some(after), false).await? {
                        Some(block) => block,
                        None => continue,
                    }
                }
            }
            _ => raw.to_string(),
        };

        let req = GenRequest {
            prompt,
            system: active_system.clone(),
            instructions: cfg.instructions.clone(),
            context: if context_attached {
                Vec::new()
            } else {
                cfg.initial_context.clone()
            },
            history: history.clone(),
            code_only: false,
            schema: None,
            max_tokens: cfg.max_tokens,
            temperature: cfg.temperature,
        };
        let (prepared, _) = tasks::prepare_gen(&req);
        let sent_system = prepared
            .first()
            .filter(|m| m.role == "system")
            .map(|m| m.content.clone());
        let sent_user = prepared
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_else(|| req.prompt.clone());

        let result = if cfg.stream {
            let mut ends_with_newline = true;
            let mut sink = |delta: &str| {
                let _ = out.write_all(delta.as_bytes());
                let _ = out.flush();
                ends_with_newline = delta.ends_with('\n');
            };
            let res = tasks::generate_stream(client, &req, &mut sink).await;
            if !ends_with_newline {
                let _ = writeln!(out);
                let _ = out.flush();
            }
            res
        } else {
            let res = tasks::generate(client, &req).await;
            if let Ok(ref r) = res {
                writeln!(out, "{}", r.output)?;
                out.flush()?;
            }
            res
        };

        let r = match result {
            Ok(r) => r,
            Err(e) => {
                let cancelled = ops::shutdown_signal(shutdown.as_ref()).is_some()
                    || e.chain().any(|c| {
                        matches!(
                            c.downcast_ref::<ProviderError>(),
                            Some(ProviderError::Cancelled { .. })
                        )
                    });
                if cancelled {
                    return Err(e);
                }
                writeln!(err, "mercury: error: {e:#}")?;
                continue;
            }
        };

        let mut saved_cid = None;
        if r.truncated {
            writeln!(
                err,
                "mercury: warning: output hit max_tokens and was cut off"
            )?;
        } else if !r.output.trim().is_empty() {
            history.push(Message::user(sent_user.clone()));
            history.push(Message::assistant(r.output.clone()));
            context_attached = true;
            if let Some(conv_path) = cfg.conversations_path.as_deref() {
                let turn = ConversationTurn {
                    conversation_id: conversation_id.clone().unwrap_or_default(),
                    timestamp: logs::now_utc_iso(),
                    provider: r.meta.provider.clone(),
                    model: r.meta.model.clone(),
                    system: sent_system,
                    user_system: active_system.clone(),
                    user: sent_user,
                    assistant: r.output.clone(),
                };
                match conversations::save_turn(conv_path, turn, &cfg.secrets, MAX_CONVERSATIONS)
                    .await
                {
                    Ok(saved) => {
                        conversation_id = Some(saved.conversation_id.clone());
                        saved_cid = Some(saved.conversation_id);
                    }
                    Err(e) => {
                        writeln!(err, "mercury: warning: failed to save conversation: {e:#}")?
                    }
                }
            }
        }
        if !cfg.quiet {
            writeln!(
                err,
                "mercury: {}",
                format_turn_stats(&r.meta, saved_cid.as_deref())
            )?;
        }
    }

    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Ledger;

    fn empty_config() -> ChatConfig {
        ChatConfig {
            base_system: None,
            initial_system: None,
            instructions: None,
            initial_context: Vec::new(),
            max_tokens: None,
            temperature: None,
            stream: true,
            quiet: false,
            history: Vec::new(),
            conversation_id: None,
            conversations_path: None,
            secrets: Vec::new(),
        }
    }

    #[tokio::test]
    async fn repl_handles_help_reset_and_exit_without_calling_provider() {
        let client = Client::new(Vec::new(), Ledger::new(None));
        let input = b"\n/help\n/reset\n/exit\n";
        let mut reader = tokio::io::BufReader::new(&input[..]);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let code = run_repl(
            &client,
            empty_config(),
            &mut reader,
            &mut out,
            &mut err,
            None,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);
        assert!(out.is_empty());
        let err_text = String::from_utf8(err).unwrap();
        assert!(err_text.contains("/help"));
        assert!(err_text.contains("/reset"));
        assert!(err_text.contains("/multi"));
        assert!(err_text.contains("conversation reset"));
    }

    #[tokio::test]
    async fn repl_exits_cleanly_on_quit_and_eof() {
        let client = Client::new(Vec::new(), Ledger::new(None));
        for input in [&b"/quit\n"[..], &b""[..]] {
            let mut reader = tokio::io::BufReader::new(input);
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = run_repl(
                &client,
                empty_config(),
                &mut reader,
                &mut out,
                &mut err,
                None,
            )
            .await
            .unwrap();
            assert_eq!(code, 0);
        }
    }

    #[tokio::test]
    async fn repl_honors_shutdown_signal_before_reading() {
        let client = Client::new(Vec::new(), Ledger::new(None));
        let (tx, rx) = tokio::sync::watch::channel(Some(130u8));
        drop(tx);
        let input = b"hello\n";
        let mut reader = tokio::io::BufReader::new(&input[..]);
        let mut out = Vec::new();
        let mut err = Vec::new();

        let res = run_repl(
            &client,
            empty_config(),
            &mut reader,
            &mut out,
            &mut err,
            Some(rx),
        )
        .await;
        let msg = format!("{:#}", res.unwrap_err());
        assert!(msg.contains("SIGINT"), "got: {msg}");
    }

    #[tokio::test]
    async fn read_multiline_supports_slash_and_triple_quote_delimiters() {
        let input = b"line one\n  line two\n/end\n";
        let mut reader = tokio::io::BufReader::new(&input[..]);
        let mut err = Vec::new();
        let block = read_multiline(&mut reader, &mut err, &mut None, None, true)
            .await
            .unwrap();
        assert_eq!(block.as_deref(), Some("line one\n  line two"));

        let input2 = b"alpha\nbeta\"\"\"\n";
        let mut reader2 = tokio::io::BufReader::new(&input2[..]);
        let mut err2 = Vec::new();
        let block2 = read_multiline(&mut reader2, &mut err2, &mut None, Some("first"), false)
            .await
            .unwrap();
        assert_eq!(block2.as_deref(), Some("first\nalpha\nbeta"));
    }
}
