//! Mercury: a fast, cheap code-generation worker for AI agents.
//!
//! Agents (Claude Code, Codex, Cursor, scripts) call `mercury` from a shell or
//! over MCP to delegate mechanical work: edits, infills, boilerplate and bulk
//! fan-out. Diffusion LLMs generate whole spans in parallel, which makes them
//! much faster per call than autoregressive models for this kind of work; any
//! OpenAI-compatible endpoint can serve as a fallback.

pub mod batch;
pub mod bench;
pub mod config;
pub mod dotenv;
pub mod mcp;
pub mod ops;
pub mod provider;
pub mod tasks;
#[cfg(test)]
pub(crate) mod test_support;
