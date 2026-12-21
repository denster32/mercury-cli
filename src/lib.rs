//! Mercury: a fast, cheap code-generation worker for AI agents.
//!
//! Agents (Claude Code, Codex, Cursor, scripts) call `mercury` from a shell or
//! over MCP to delegate mechanical work: edits, infills, boilerplate and bulk
//! fan-out. Diffusion LLMs generate whole spans in parallel, which makes them
//! much faster per call than autoregressive models for this kind of work; any
//! OpenAI-compatible endpoint can serve as a fallback.

use std::fmt;

pub mod batch;
pub mod bench;
pub mod config;
pub mod init_wizard;
pub mod logs;
pub mod mcp;
pub mod mcp_setup;
pub mod ops;
pub mod provider;
pub mod tasks;
#[cfg(test)]
pub(crate) mod test_support;

/// Typed error for CLI and input usage mistakes (malformed flags, invalid
/// batch JSONL, empty prompts/instructions). `main()` downcasts this to emit
/// a usage error and exit with code 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageError(pub String);

impl UsageError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}
