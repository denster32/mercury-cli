//! Model Context Protocol server over stdio powered by `rmcp`, so agents such
//! as Claude Code, Codex or Cursor can call Mercury as native tools:
//!
//! ```text
//! claude mcp add mercury -- mercury mcp
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::tool::ToolCallContext;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, Content, Implementation, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerInfo, Tool,
};
use rmcp::service::RequestContext;
use rmcp::{tool, tool_router, ErrorData as McpError, RoleServer, ServerHandler, ServiceExt};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::Semaphore;

use crate::batch;
use crate::ops::{self, FileJob, FileTask, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

const SERVER_INSTRUCTIONS: &str =
    "Mercury is a fast, cheap worker model (diffusion LLM when available). \
Delegate well-specified mechanical edits, infills, boilerplate and bulk fan-out to it; keep \
planning and hard reasoning yourself. Review returned diffs before relying on them.";

const TOOL_ORDER: &[&str] = &[
    "mercury_edit",
    "mercury_fill",
    "mercury_generate",
    "mercury_batch",
];

/// Shared write/verify options for file-mutating tools (`mercury_edit`, `mercury_fill`, `mercury_batch`).
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct ApplyParams {
    /// Write changes to disk (default: false; implied when `verify` is set).
    #[serde(default)]
    pub write: bool,
    /// Shell command run after writing; non-zero exit reverts every file. Implies write=true.
    #[serde(default)]
    pub verify: Option<String>,
}

impl ApplyParams {
    /// Returns `true` when changes should be written to disk (`write` or `verify` set).
    pub fn should_write(&self) -> bool {
        self.write || self.verify.is_some()
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct EditParams {
    /// Paths to edit (relative to the server's working directory).
    pub files: Vec<PathBuf>,
    /// Precise description of the change.
    pub instruction: String,
    /// Optional 1-based inclusive START:END range; only that region is rewritten (cheaper and safer for big files).
    #[serde(default)]
    pub lines: Option<String>,
    /// Read-only reference files to include.
    #[serde(default)]
    pub context_files: Vec<PathBuf>,
    #[serde(flatten)]
    pub apply: ApplyParams,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FillParams {
    /// Path to the file containing the fill marker.
    pub file: PathBuf,
    /// Optional description of what belongs in the hole (else: text after the marker on its line).
    #[serde(default)]
    pub hint: Option<String>,
    /// Marker string locating the hole (default: MERCURY:FILL).
    #[serde(default)]
    pub marker: Option<String>,
    /// Read-only reference files to include.
    #[serde(default)]
    pub context_files: Vec<PathBuf>,
    /// Maximum tokens to generate for the fill.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(flatten)]
    pub apply: ApplyParams,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GenerateParams {
    /// Prompt describing the text or code to generate.
    pub prompt: String,
    /// Optional system prompt.
    #[serde(default)]
    pub system: Option<String>,
    /// Read-only reference files to include.
    #[serde(default)]
    pub context_files: Vec<PathBuf>,
    /// Return only the code from the first fenced code block.
    #[serde(default)]
    pub code_only: bool,
    /// Maximum tokens to generate.
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct BatchParams {
    /// List of edit/fill/gen job objects to run concurrently.
    pub jobs: Vec<Map<String, Value>>,
    #[serde(flatten)]
    pub apply: ApplyParams,
}

fn structured_result(value: Value, ok: bool) -> CallToolResult {
    let pretty = serde_json::to_string_pretty(&value).unwrap_or_default();
    let mut res = if ok {
        CallToolResult::structured(value)
    } else {
        CallToolResult::structured_error(value)
    };
    res.content = vec![Content::text(pretty)];
    res
}

fn tool_error(err: impl std::fmt::Display) -> CallToolResult {
    CallToolResult::error(vec![Content::text(format!("{err}"))])
}

#[derive(Clone)]
pub struct MercuryServer {
    client: Client,
    base: RunOptions,
    sem: Arc<Semaphore>,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl MercuryServer {
    pub fn new(client: Client, base: RunOptions) -> Self {
        let sem = Arc::new(Semaphore::new(base.concurrency.max(1)));
        Self {
            client,
            base,
            sem,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        name = "mercury_edit",
        description = "Delegate a mechanical code edit to a fast, cheap diffusion LLM worker. \
Applies one instruction to each listed file in parallel. Returns unified diffs. Best for \
well-specified, local changes (renames, signature changes, adding fields, boilerplate, \
converting styles, adding docs/tests) where you already know what to do and want it done fast \
and cheaply. Set write=true to apply; add verify (a shell command such as `cargo check`) to \
roll back all files automatically if it fails."
    )]
    async fn mercury_edit(&self, Parameters(params): Parameters<EditParams>) -> CallToolResult {
        if params.files.is_empty() {
            return tool_error("`files` must list at least one path");
        }
        let context = match ops::read_context(&params.context_files) {
            Ok(c) => c,
            Err(e) => return tool_error(format!("{e:#}")),
        };
        let jobs: Vec<FileJob> = params
            .files
            .into_iter()
            .map(|path| FileJob {
                path,
                task: FileTask::Edit {
                    instruction: params.instruction.clone(),
                    lines: params.lines.clone(),
                },
            })
            .collect();
        let opts = RunOptions {
            write: params.apply.should_write(),
            verify: params.apply.verify,
            context,
            ..self.base.clone()
        };
        let client = self.client.with_fresh_ledger();
        let report = ops::run_jobs(&client, &jobs, &opts).await;
        match serde_json::to_value(&report) {
            Ok(v) => structured_result(v, report.ok),
            Err(e) => tool_error(e),
        }
    }

    #[tool(
        name = "mercury_fill",
        description = "Infill a hole in a file. Put a line containing MERCURY:FILL (optionally \
followed by a hint, e.g. `// MERCURY:FILL validate the input and return errors`) where code \
should go; the worker writes the code for that line using the surrounding file as context."
    )]
    async fn mercury_fill(&self, Parameters(params): Parameters<FillParams>) -> CallToolResult {
        let context = match ops::read_context(&params.context_files) {
            Ok(c) => c,
            Err(e) => return tool_error(format!("{e:#}")),
        };
        let job = FileJob {
            path: params.file,
            task: FileTask::Fill {
                marker: params.marker,
                hint: params.hint,
            },
        };
        let opts = RunOptions {
            write: params.apply.should_write(),
            verify: params.apply.verify,
            context,
            max_tokens: params.max_tokens.or(self.base.max_tokens),
            ..self.base.clone()
        };
        let client = self.client.with_fresh_ledger();
        let report = ops::run_jobs(&client, &[job], &opts).await;
        match serde_json::to_value(&report) {
            Ok(v) => structured_result(v, report.ok),
            Err(e) => tool_error(e),
        }
    }

    #[tool(
        name = "mercury_generate",
        description = "Generate text or code with a fast, cheap diffusion LLM worker \
(boilerplate, fixtures, test data, docstrings, first drafts). Not for hard reasoning."
    )]
    async fn mercury_generate(
        &self,
        Parameters(params): Parameters<GenerateParams>,
    ) -> CallToolResult {
        let context = match ops::read_context(&params.context_files) {
            Ok(c) => c,
            Err(e) => return tool_error(format!("{e:#}")),
        };
        let req = GenRequest {
            prompt: params.prompt,
            system: params.system,
            context,
            code_only: params.code_only,
            max_tokens: params.max_tokens.or(self.base.max_tokens),
            temperature: self.base.temperature,
        };
        let client = self.client.with_fresh_ledger();
        match tasks::generate(&client, &req).await {
            Ok(r) => {
                let ok = !r.truncated;
                match serde_json::to_value(&r) {
                    Ok(v) => structured_result(v, ok),
                    Err(e) => tool_error(e),
                }
            }
            Err(e) => tool_error(format!("{e:#}")),
        }
    }

    #[tool(
        name = "mercury_batch",
        description = "Run many independent edit/fill/gen jobs concurrently. Each job is an \
object like {\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"...\"}, \
{\"op\":\"fill\",\"file\":\"b.rs\"} or {\"op\":\"gen\",\"prompt\":\"...\"}."
    )]
    async fn mercury_batch(&self, Parameters(params): Parameters<BatchParams>) -> CallToolResult {
        let jsonl = params
            .jobs
            .into_iter()
            .map(|j| Value::Object(j).to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let parsed = match batch::parse(&jsonl) {
            Ok(p) => p,
            Err(e) => return tool_error(format!("{e:#}")),
        };
        let opts = RunOptions {
            write: params.apply.should_write(),
            verify: params.apply.verify,
            ..self.base.clone()
        };
        let client = self.client.with_fresh_ledger();
        let report = batch::run_with_report(&client, parsed, &opts).await;
        let verify_ok = report.verify.as_ref().is_none_or(|v| v.passed);
        let ok = verify_ok
            && report
                .results
                .iter()
                .all(|r| r["ok"].as_bool().unwrap_or(false));
        let mut body = json!({ "results": report.results });
        if let Some(v) = report.verify {
            match serde_json::to_value(v) {
                Ok(val) => body["verify"] = val,
                Err(e) => return tool_error(e),
            }
        }
        structured_result(body, ok)
    }
}

impl ServerHandler for MercuryServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("mercury", env!("CARGO_PKG_VERSION")))
            .with_instructions(SERVER_INSTRUCTIONS)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, McpError> {
        let _permit = self.sem.acquire().await.expect("semaphore open");
        let tcc = ToolCallContext::new(self, request, context);
        self.tool_router.call(tcc).await
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        let mut tools = self.tool_router.list_all();
        tools.sort_by_key(|t| {
            TOOL_ORDER
                .iter()
                .position(|&name| name == t.name.as_ref())
                .unwrap_or(usize::MAX)
        });
        Ok(ListToolsResult {
            tools,
            ..Default::default()
        })
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.tool_router.get(name).cloned()
    }
}

pub async fn serve(client: Client, base: RunOptions) -> Result<()> {
    let service = MercuryServer::new(client, base)
        .serve(rmcp::transport::stdio())
        .await?;
    service.waiting().await?;
    Ok(())
}

/// Defaults for tool calls made through MCP.
pub fn default_options(concurrency: usize) -> RunOptions {
    RunOptions {
        concurrency,
        verify_timeout: Duration::from_secs(600),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_params_verify_implies_write() {
        assert!(!ApplyParams::default().should_write());
        assert!(ApplyParams {
            write: true,
            verify: None,
        }
        .should_write());
        assert!(ApplyParams {
            write: false,
            verify: Some("cargo check".into()),
        }
        .should_write());
    }

    #[test]
    fn generated_schemas_include_expected_properties() {
        let router = MercuryServer::tool_router();
        let edit = router.get("mercury_edit").expect("mercury_edit registered");
        let edit_props = edit.input_schema["properties"].as_object().unwrap();
        for key in [
            "files",
            "instruction",
            "lines",
            "context_files",
            "write",
            "verify",
        ] {
            assert!(edit_props.contains_key(key), "mercury_edit missing {key}");
        }

        let fill = router.get("mercury_fill").expect("mercury_fill registered");
        let fill_props = fill.input_schema["properties"].as_object().unwrap();
        for key in [
            "file",
            "hint",
            "marker",
            "context_files",
            "max_tokens",
            "write",
            "verify",
        ] {
            assert!(fill_props.contains_key(key), "mercury_fill missing {key}");
        }

        let gen = router
            .get("mercury_generate")
            .expect("mercury_generate registered");
        let gen_props = gen.input_schema["properties"].as_object().unwrap();
        for key in [
            "prompt",
            "system",
            "context_files",
            "code_only",
            "max_tokens",
        ] {
            assert!(
                gen_props.contains_key(key),
                "mercury_generate missing {key}"
            );
        }

        let batch = router
            .get("mercury_batch")
            .expect("mercury_batch registered");
        let batch_props = batch.input_schema["properties"].as_object().unwrap();
        for key in ["jobs", "write", "verify"] {
            assert!(batch_props.contains_key(key), "mercury_batch missing {key}");
        }
    }
}
