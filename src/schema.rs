//! Machine-readable JSON Schema and agent tool-manifest generation for Mercury CLI.
//!
//! Powered by `schemars`, this module defines typed CLI input/output contracts,
//! the standard [`JsonEnvelope`] wrapper, exit-code metadata, and deterministic
//! rendering for `mercury schema [command] [--format json-schema|tool-manifest]`.

use std::collections::BTreeMap;

use anyhow::{bail, Result};
use clap::ValueEnum;
use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::{ApiUsage, ThermalAssessment};
use crate::db::{AgentLogEntry, SwarmState, ThermalAggregate};
use crate::engine::{ExecutionPlan, StepExecutionSummary, VerifierCommandResult};

/// JSON Schema draft identifier emitted by `schemars`.
pub const JSON_SCHEMA_DRAFT: &str = "http://json-schema.org/draft-07/schema#";

/// Schema contract version for Mercury CLI schemas and tool manifests.
pub const SCHEMA_CONTRACT_VERSION: &str = "1.0.0";

/// Envelope format version for [`JsonEnvelope`].
pub const ENVELOPE_SCHEMA_VERSION: &str = "1";

/// Canonical list of all leaf CLI subcommands in deterministic order.
pub const LEAF_COMMANDS: &[&str] = &[
    "ask",
    "config.get",
    "config.set",
    "config.validate",
    "edit.apply",
    "edit.complete",
    "edit.next",
    "fix",
    "init",
    "plan",
    "schema",
    "status",
    "watch",
];

// ---------------------------------------------------------------------------
// Output format selector
// ---------------------------------------------------------------------------

/// Output format for `mercury schema`.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum SchemaFormat {
    /// Emit JSON Schema documents describing inputs, outputs, and the JSON envelope.
    #[default]
    JsonSchema,
    /// Emit an agent tool-calling manifest describing all leaf CLI subcommands.
    ToolManifest,
}

// ---------------------------------------------------------------------------
// Standard JSON Envelope & Exit Code Contracts
// ---------------------------------------------------------------------------

/// Standard machine-readable JSON envelope contract for Mercury CLI responses.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct JsonEnvelope<T> {
    /// Envelope schema version (currently `"1"`).
    pub schema_version: String,
    /// Whether the command completed successfully.
    pub ok: bool,
    /// Canonical dot-separated command identifier (e.g. `"fix"`, `"edit.apply"`).
    pub command: String,
    /// Process exit code associated with this outcome.
    pub exit_code: i32,
    /// Structured command payload when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<T>,
    /// Structured error details when `ok` is `false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonEnvelopeError>,
}

/// Structured error object inside [`JsonEnvelope`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct JsonEnvelopeError {
    /// Stable machine-readable error code (e.g. `"usage_error"`, `"missing_api_key"`).
    pub code: String,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Whether an automated caller may safely retry the invocation with backoff.
    pub retryable: bool,
}

/// Machine-readable specification for a CLI process exit code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExitCodeSpec {
    /// Numeric POSIX/Windows process exit code.
    pub code: i32,
    /// Stable symbolic identifier.
    pub name: String,
    /// Explanation of when the CLI exits with this code.
    pub description: String,
    /// Whether callers should consider retrying after this exit code.
    pub retryable: bool,
}

/// Canonical process exit codes emitted by Mercury CLI.
pub fn exit_code_specs() -> Vec<ExitCodeSpec> {
    vec![
        ExitCodeSpec {
            code: 0,
            name: "success".to_string(),
            description: "Command completed successfully.".to_string(),
            retryable: false,
        },
        ExitCodeSpec {
            code: 1,
            name: "runtime_error".to_string(),
            description: "Runtime, I/O, database, configuration, API, or verification failure."
                .to_string(),
            retryable: true,
        },
        ExitCodeSpec {
            code: 2,
            name: "usage_error".to_string(),
            description: "Invalid CLI arguments, unknown subcommand, or flag validation failure."
                .to_string(),
            retryable: false,
        },
        ExitCodeSpec {
            code: 130,
            name: "interrupted".to_string(),
            description:
                "Process interrupted by SIGINT (Ctrl-C), e.g. during watch or status --live."
                    .to_string(),
            retryable: true,
        },
    ]
}

// ---------------------------------------------------------------------------
// Per-Command Input & Output Types
// ---------------------------------------------------------------------------

/// Reasoning effort levels supported by `mercury ask --reasoning-effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffortInput {
    Instant,
    Low,
    Medium,
    High,
}

/// Input arguments for `mercury init`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct InitInput {}

/// Structured output for `mercury init`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct InitOutput {
    /// Path to the `.mercury` directory.
    pub mercury_dir: String,
    /// Path to `.mercury/config.toml`.
    pub config_path: String,
    /// Path to `.mercury/thermal.db`.
    pub database_path: String,
    /// Whether `.mercury/` already existed prior to this invocation.
    pub already_initialized: bool,
}

/// Input arguments for `mercury plan`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PlanInput {
    /// The goal or description of what to accomplish.
    pub goal: String,
    /// Optional file path to write the serialized execution plan JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

/// Structured output for `mercury plan`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PlanOutput {
    /// Generated execution plan from Mercury 2.
    pub plan: ExecutionPlan,
    /// Per-step thermal assessments produced alongside the plan.
    pub assessments: Vec<ThermalAssessment>,
    /// File path where the plan JSON was written, if `--output` was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
}

/// Input arguments for `mercury status`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct StatusInput {
    /// Render the thermal heatmap.
    #[serde(default)]
    pub heatmap: bool,
    /// Stream live status in a TTY dashboard or JSONL event feed until Ctrl-C.
    #[serde(default)]
    pub live: bool,
    /// Live refresh interval in milliseconds (minimum 250 when `live` is true).
    #[serde(default = "default_interval_ms")]
    pub interval_ms: u64,
    /// Show active agents.
    #[serde(default)]
    pub agents: bool,
    /// Show budget consumption.
    #[serde(default)]
    pub budget: bool,
}

fn default_interval_ms() -> u64 {
    1500
}

/// Structured output for `mercury status`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct StatusOutput {
    /// Per-file thermal aggregate rows.
    pub aggregates: Vec<ThermalAggregate>,
    /// Currently active agent execution log entries.
    pub active_agents: Vec<AgentLogEntry>,
    /// Global swarm state snapshot, if initialized.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swarm_state: Option<SwarmState>,
}

/// Input arguments for `mercury ask`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AskInput {
    /// The question to ask Mercury 2 about the codebase.
    pub query: String,
    /// Optional reasoning effort: `instant`, `low`, `medium`, or `high`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffortInput>,
}

/// Structured output for `mercury ask`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AskOutput {
    /// Markdown/text answer returned by Mercury 2.
    pub answer: String,
    /// Token and USD cost usage for the request.
    pub usage: ApiUsage,
}

/// Input arguments for `mercury edit apply`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditApplyInput {
    /// Repository-relative path to the file to edit.
    pub file: String,
    /// Concrete replacement code or patch snippet for Mercury Edit apply.
    pub update_snippet: String,
    /// Dry run — show unified diff without writing to disk.
    #[serde(default)]
    pub dry_run: bool,
    /// Bypass verification checks and force-write the patch.
    #[serde(default)]
    pub force: bool,
}

/// Structured output for `mercury edit apply`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditApplyOutput {
    /// Repository-relative path to the target file.
    pub file: String,
    /// Whether the patch was written to disk.
    pub applied: bool,
    /// Whether this invocation was a dry run.
    pub dry_run: bool,
    /// Whether verification was bypassed via `--force`.
    pub verification_bypassed: bool,
    /// Unified diff when `dry_run` is true.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    /// Token and USD cost usage for the request.
    pub usage: ApiUsage,
}

/// Input arguments for `mercury edit complete`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditCompleteInput {
    /// Repository-relative file path with optional `:line` suffix (e.g. `src/lib.rs:42`).
    pub file: String,
}

/// Structured output for `mercury edit complete`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditCompleteOutput {
    /// Repository-relative file path.
    pub file: String,
    /// Completion text generated by Mercury Edit FIM.
    pub completion: String,
    /// Token and USD cost usage for the request.
    pub usage: ApiUsage,
}

/// Input arguments for `mercury edit next`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditNextInput {
    /// Repository-relative file path with optional `:line` suffix (e.g. `src/lib.rs:42`).
    pub file: String,
}

/// Structured output for `mercury edit next`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditNextOutput {
    /// Repository-relative file path.
    pub file: String,
    /// Predicted next edit returned by Mercury Edit.
    pub prediction: String,
    /// Token and USD cost usage for the request.
    pub usage: ApiUsage,
}

/// Input arguments for `mercury fix`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FixInput {
    /// Issue or description of what to fix.
    pub description: String,
    /// Maximum number of agents to spawn.
    #[serde(default = "default_max_agents")]
    pub max_agents: usize,
    /// Maximum cost budget in USD.
    #[serde(default = "default_max_cost")]
    pub max_cost: f64,
    /// Emit compact CI-safe runtime events instead of interactive progress output.
    #[serde(default)]
    pub noninteractive: bool,
}

fn default_max_agents() -> usize {
    20
}

fn default_max_cost() -> f64 {
    0.50
}

/// Structured output for `mercury fix`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct FixOutput {
    /// Path to the persisted `.mercury/runs/<run-id>` artifact bundle.
    pub artifact_root: String,
    /// Aggregate step execution and verification summary.
    pub execution_summary: StepExecutionSummary,
    /// Total USD cost consumed during the fix run.
    pub total_cost_usd: f64,
    /// Remaining USD budget after the fix run.
    pub budget_remaining_usd: f64,
}

/// Input arguments for `mercury watch`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WatchInput {
    /// Direct allowlisted verifier command to watch (e.g. `"cargo test"`).
    pub command: String,
    /// Auto-repair failures for supported direct Rust verifier commands.
    #[serde(default)]
    pub repair: bool,
    /// Run a single CI-safe watch cycle with compact runtime events.
    #[serde(default)]
    pub noninteractive: bool,
}

/// Nested repair outcome inside [`WatchOutput`].
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct WatchRepairOutput {
    /// Whether the watched command was eligible for auto-repair.
    pub supported: bool,
    /// Resolved verifier command used for repair, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verifier_command: Option<String>,
    /// Path to the nested `fix` artifact bundle, if repair ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix_artifact_root: Option<String>,
    /// Path to the isolated candidate sandbox root, if created.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sandbox_run_root: Option<String>,
    /// Number of accepted repair steps.
    pub accepted_steps: usize,
    /// Number of rejected repair steps.
    pub rejected_steps: usize,
    /// Number of verification failures observed during repair.
    pub verification_failures: usize,
    /// Whether the final accepted bundle passed verification.
    pub final_bundle_verified: bool,
    /// Whether verified changes were applied back to the workspace.
    pub applied: bool,
    /// Error message if repair encountered a runtime failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Structured output for a `mercury watch` cycle.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct WatchOutput {
    /// Path to the persisted `.mercury/runs/<watch-id>` artifact bundle.
    pub artifact_root: String,
    /// Watched verifier command.
    pub command: String,
    /// Whether `--repair` was enabled.
    pub repair_requested: bool,
    /// Final watch cycle decision (e.g. `"green"`, `"repaired"`, `"repair_failed"`, `"report_only"`).
    pub decision: String,
    /// Initial verifier execution result.
    pub initial_run: VerifierCommandResult,
    /// Post-repair confirmation verifier result, if repair was applied.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirmation_run: Option<VerifierCommandResult>,
    /// Nested repair summary, if repair was attempted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repair: Option<WatchRepairOutput>,
    /// Total watch cycle duration in milliseconds.
    pub duration_ms: u64,
}

/// Input arguments for `mercury config get`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ConfigGetInput {
    /// Dotted configuration key (e.g. `"scheduler.max_concurrency"`).
    pub key: String,
}

/// Structured output for `mercury config get`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ConfigGetOutput {
    /// Dotted configuration key requested.
    pub key: String,
    /// Whether the key was found in `.mercury/config.toml`.
    pub found: bool,
    /// Resolved TOML value converted to JSON, if found.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

/// Input arguments for `mercury config set`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ConfigSetInput {
    /// Supported dotted scalar configuration key.
    pub key: String,
    /// New string-encoded value to validate and persist.
    pub value: String,
}

/// Structured output for `mercury config set`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ConfigSetOutput {
    /// Path to the updated `.mercury/config.toml`.
    pub config_path: String,
    /// Dotted configuration key that was updated.
    pub key: String,
    /// Persisted value.
    pub value: String,
}

/// Input arguments for `mercury config validate`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ConfigValidateInput {}

/// Structured output for `mercury config validate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ConfigValidateOutput {
    /// Path to `.mercury/config.toml`.
    pub config_path: String,
    /// Whether the configuration parsed and validated cleanly.
    pub valid: bool,
    /// Validation error message when `valid` is `false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Input arguments for `mercury schema`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SchemaInput {
    /// Optional command name or path (e.g. `"fix"`, `"edit.apply"`, `"envelope"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Output format (`json-schema` or `tool-manifest`).
    #[serde(default = "default_schema_format")]
    pub format: SchemaFormat,
}

fn default_schema_format() -> SchemaFormat {
    SchemaFormat::JsonSchema
}

/// Structured output for `mercury schema`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SchemaOutput {
    /// Selected schema output format.
    pub format: SchemaFormat,
    /// Requested command filter, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Emitted JSON Schema or tool manifest payload.
    pub payload: Value,
}

// ---------------------------------------------------------------------------
// Schema Bundle & Tool Manifest Structures
// ---------------------------------------------------------------------------

/// Metadata and JSON Schemas for a single leaf CLI command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandSchemaEntry {
    /// Canonical dot-separated command name (e.g. `"edit.apply"`).
    pub command: String,
    /// CLI subcommand argv path (e.g. `["edit", "apply"]`).
    pub cli_path: Vec<String>,
    /// Human- and agent-readable command description.
    pub description: String,
    /// Whether the command may modify files in the repository workspace.
    pub mutates_workspace: bool,
    /// Whether the command requires an initialized `.mercury/` directory.
    pub requires_project: bool,
    /// Whether the command requires an Inception/Mercury API key.
    pub requires_api_key: bool,
    /// Whether the command can be invoked non-interactively in CI/agent loops.
    pub supports_noninteractive: bool,
    /// Whether the command supports a `--dry-run` preview flag.
    pub supports_dry_run: bool,
    /// Process exit codes this command can emit.
    pub exit_codes: Vec<i32>,
    /// JSON Schema for the command's input arguments and flags.
    pub input_schema: Value,
    /// JSON Schema for the command's raw output data payload.
    pub data_schema: Value,
    /// JSON Schema for the command's [`JsonEnvelope`] wrapped response.
    pub output_schema: Value,
}

/// Top-level document emitted by `mercury schema --format json-schema`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliSchemaBundle {
    #[serde(rename = "$schema")]
    pub json_schema: String,
    pub schema_version: String,
    pub cli_name: String,
    pub cli_version: String,
    pub envelope_schema: Value,
    pub exit_codes: Vec<ExitCodeSpec>,
    pub commands: BTreeMap<String, CommandSchemaEntry>,
}

/// Document emitted by `mercury schema <command> --format json-schema`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleCommandSchemaDocument {
    #[serde(rename = "$schema")]
    pub json_schema: String,
    pub schema_version: String,
    pub cli_name: String,
    pub cli_version: String,
    pub exit_code_specs: Vec<ExitCodeSpec>,
    #[serde(flatten)]
    pub entry: CommandSchemaEntry,
}

/// Tool definition emitted inside a `tool-manifest` document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool function name suitable for LLM tool-calling APIs (e.g. `"mercury_edit_apply"`).
    pub name: String,
    /// Canonical dot-separated command name (e.g. `"edit.apply"`).
    pub command: String,
    /// Base command argv vector (e.g. `["mercury", "edit", "apply"]`).
    pub argv: Vec<String>,
    /// Concise description for tool selection prompts.
    pub description: String,
    /// Whether the tool can mutate files in the workspace.
    pub mutates_workspace: bool,
    /// Whether the tool requires `.mercury/` to be initialized.
    pub requires_project: bool,
    /// Whether the tool requires an API key in the environment.
    pub requires_api_key: bool,
    /// Whether the tool supports non-interactive invocation.
    pub supports_noninteractive: bool,
    /// Whether the tool supports `--dry-run`.
    pub supports_dry_run: bool,
    /// Process exit codes this tool can return.
    pub exit_codes: Vec<i32>,
    /// Draft-07 JSON Schema for tool input arguments.
    pub input_schema: Value,
    /// Draft-07 JSON Schema for the wrapped [`JsonEnvelope`] output.
    pub output_schema: Value,
}

/// Top-level document emitted by `mercury schema --format tool-manifest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolManifest {
    pub schema_version: String,
    pub cli_name: String,
    pub cli_version: String,
    pub exit_codes: Vec<ExitCodeSpec>,
    pub tools: Vec<ToolDefinition>,
}

// ---------------------------------------------------------------------------
// Schema Construction Helpers
// ---------------------------------------------------------------------------

fn root_schema_value<T: JsonSchema>() -> Result<Value> {
    let schema = schema_for!(T);
    Ok(serde_json::to_value(schema)?)
}

#[allow(clippy::too_many_arguments)]
fn build_entry<I: JsonSchema, O: JsonSchema>(
    command: &str,
    cli_path: &[&str],
    description: &str,
    mutates_workspace: bool,
    requires_project: bool,
    requires_api_key: bool,
    supports_noninteractive: bool,
    supports_dry_run: bool,
    exit_codes: &[i32],
) -> Result<CommandSchemaEntry> {
    Ok(CommandSchemaEntry {
        command: command.to_string(),
        cli_path: cli_path.iter().map(|s| (*s).to_string()).collect(),
        description: description.to_string(),
        mutates_workspace,
        requires_project,
        requires_api_key,
        supports_noninteractive,
        supports_dry_run,
        exit_codes: exit_codes.to_vec(),
        input_schema: root_schema_value::<I>()?,
        data_schema: root_schema_value::<O>()?,
        output_schema: root_schema_value::<JsonEnvelope<O>>()?,
    })
}

fn build_all_entries() -> Result<BTreeMap<String, CommandSchemaEntry>> {
    let entries = vec![
        build_entry::<AskInput, AskOutput>(
            "ask",
            &["ask"],
            "Ask Mercury 2 a question about the codebase.",
            false,
            true,
            true,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<ConfigGetInput, ConfigGetOutput>(
            "config.get",
            &["config", "get"],
            "Get a configuration value from .mercury/config.toml.",
            false,
            true,
            false,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<ConfigSetInput, ConfigSetOutput>(
            "config.set",
            &["config", "set"],
            "Safely validate and set a documented scalar configuration key in .mercury/config.toml.",
            true,
            true,
            false,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<ConfigValidateInput, ConfigValidateOutput>(
            "config.validate",
            &["config", "validate"],
            "Validate .mercury/config.toml against the Mercury configuration schema.",
            false,
            true,
            false,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<EditApplyInput, EditApplyOutput>(
            "edit.apply",
            &["edit", "apply"],
            "Apply a concrete replacement snippet or patch to a file using Mercury Edit.",
            true,
            true,
            true,
            true,
            true,
            &[0, 1, 2],
        )?,
        build_entry::<EditCompleteInput, EditCompleteOutput>(
            "edit.complete",
            &["edit", "complete"],
            "Autocomplete code at a file cursor position using Mercury Edit FIM.",
            false,
            true,
            true,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<EditNextInput, EditNextOutput>(
            "edit.next",
            &["edit", "next"],
            "Predict the next edit based on current file content and cursor context.",
            false,
            true,
            true,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<FixInput, FixOutput>(
            "fix",
            &["fix"],
            "Plan, generate, isolate-verify, and apply bounded repairs for a described issue.",
            true,
            true,
            true,
            true,
            false,
            &[0, 1, 2, 130],
        )?,
        build_entry::<InitInput, InitOutput>(
            "init",
            &["init"],
            "Initialize .mercury/ configuration and thermal database in the current repository.",
            true,
            false,
            false,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<PlanInput, PlanOutput>(
            "plan",
            &["plan"],
            "Generate a thermal heat map and structured execution plan with Mercury 2.",
            false,
            true,
            true,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<SchemaInput, SchemaOutput>(
            "schema",
            &["schema"],
            "Emit machine-readable JSON Schemas or agent tool manifests for Mercury CLI commands.",
            false,
            false,
            false,
            true,
            false,
            &[0, 1, 2],
        )?,
        build_entry::<StatusInput, StatusOutput>(
            "status",
            &["status"],
            "Show thermal state, active agents, budget consumption, or live status stream.",
            false,
            true,
            false,
            true,
            false,
            &[0, 1, 2, 130],
        )?,
        build_entry::<WatchInput, WatchOutput>(
            "watch",
            &["watch"],
            "Watch an allowlisted direct verifier command and optionally auto-repair failures.",
            true,
            true,
            false,
            true,
            false,
            &[0, 1, 2, 130],
        )?,
    ];

    let mut map = BTreeMap::new();
    for entry in entries {
        map.insert(entry.command.clone(), entry);
    }
    Ok(map)
}

fn to_tool_definition(entry: &CommandSchemaEntry) -> ToolDefinition {
    let mut argv = vec!["mercury".to_string()];
    argv.extend(entry.cli_path.iter().cloned());
    ToolDefinition {
        name: format!("mercury_{}", entry.command.replace('.', "_")),
        command: entry.command.clone(),
        argv,
        description: entry.description.clone(),
        mutates_workspace: entry.mutates_workspace,
        requires_project: entry.requires_project,
        requires_api_key: entry.requires_api_key,
        supports_noninteractive: entry.supports_noninteractive,
        supports_dry_run: entry.supports_dry_run,
        exit_codes: entry.exit_codes.clone(),
        input_schema: entry.input_schema.clone(),
        output_schema: entry.output_schema.clone(),
    }
}

/// Normalize a user-supplied command selector such as `"edit apply"`, `"edit.apply"`,
/// or `"edit-apply"` into the canonical dot-separated key.
pub fn normalize_command_selector(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = trimmed
        .split(|c: char| c.is_whitespace() || c == '.' || c == '-' || c == '_')
        .filter(|segment| !segment.is_empty())
        .collect();
    tokens.join(".")
}

/// Build the full [`CliSchemaBundle`].
pub fn build_cli_schema_bundle() -> Result<CliSchemaBundle> {
    Ok(CliSchemaBundle {
        json_schema: JSON_SCHEMA_DRAFT.to_string(),
        schema_version: SCHEMA_CONTRACT_VERSION.to_string(),
        cli_name: "mercury".to_string(),
        cli_version: env!("CARGO_PKG_VERSION").to_string(),
        envelope_schema: root_schema_value::<JsonEnvelope<Value>>()?,
        exit_codes: exit_code_specs(),
        commands: build_all_entries()?,
    })
}

/// Build the [`ToolManifest`] for all leaf commands (or a single command when specified).
pub fn build_tool_manifest(command: Option<&str>) -> Result<ToolManifest> {
    let entries = build_all_entries()?;
    let tools = match command {
        None => entries.values().map(to_tool_definition).collect(),
        Some(raw) => {
            let normalized = normalize_command_selector(raw);
            if normalized == "envelope" {
                bail!(
                    "`envelope` is a JSON output contract, not an invocable CLI tool. Use `mercury schema envelope --format json-schema` instead."
                );
            }
            let Some(entry) = entries.get(&normalized) else {
                bail!(
                    "unknown command `{raw}`. Valid commands: {}",
                    LEAF_COMMANDS.join(", ")
                );
            };
            vec![to_tool_definition(entry)]
        }
    };

    Ok(ToolManifest {
        schema_version: SCHEMA_CONTRACT_VERSION.to_string(),
        cli_name: "mercury".to_string(),
        cli_version: env!("CARGO_PKG_VERSION").to_string(),
        exit_codes: exit_code_specs(),
        tools,
    })
}

/// Render the pretty-printed JSON output for `mercury schema [command] [--format ...]`.
pub fn render_schema_output(command: Option<&str>, format: SchemaFormat) -> Result<String> {
    let rendered = match format {
        SchemaFormat::JsonSchema => match command {
            None => serde_json::to_string_pretty(&build_cli_schema_bundle()?)?,
            Some(raw) => {
                let normalized = normalize_command_selector(raw);
                if normalized == "envelope" {
                    serde_json::to_string_pretty(&root_schema_value::<JsonEnvelope<Value>>()?)?
                } else {
                    let entries = build_all_entries()?;
                    let Some(entry) = entries.get(&normalized) else {
                        bail!(
                            "unknown command `{raw}`. Valid commands: {}, envelope",
                            LEAF_COMMANDS.join(", ")
                        );
                    };
                    let doc = SingleCommandSchemaDocument {
                        json_schema: JSON_SCHEMA_DRAFT.to_string(),
                        schema_version: SCHEMA_CONTRACT_VERSION.to_string(),
                        cli_name: "mercury".to_string(),
                        cli_version: env!("CARGO_PKG_VERSION").to_string(),
                        exit_code_specs: exit_code_specs(),
                        entry: entry.clone(),
                    };
                    serde_json::to_string_pretty(&doc)?
                }
            }
        },
        SchemaFormat::ToolManifest => serde_json::to_string_pretty(&build_tool_manifest(command)?)?,
    };

    Ok(format!("{rendered}\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_selector_handles_variants() {
        assert_eq!(normalize_command_selector("fix"), "fix");
        assert_eq!(normalize_command_selector("edit.apply"), "edit.apply");
        assert_eq!(normalize_command_selector("edit apply"), "edit.apply");
        assert_eq!(normalize_command_selector("edit-apply"), "edit.apply");
        assert_eq!(normalize_command_selector("  CONFIG_GET "), "config.get");
    }

    #[test]
    fn leaf_commands_constant_matches_schema_bundle() {
        let bundle = build_cli_schema_bundle().expect("bundle should build");
        let keys: Vec<&str> = bundle.commands.keys().map(String::as_str).collect();
        assert_eq!(keys, LEAF_COMMANDS);
    }

    #[test]
    fn tool_manifest_contains_all_leaf_commands() {
        let manifest = build_tool_manifest(None).expect("manifest should build");
        assert_eq!(manifest.tools.len(), LEAF_COMMANDS.len());
        let names: Vec<&str> = manifest.tools.iter().map(|t| t.command.as_str()).collect();
        assert_eq!(names, LEAF_COMMANDS);
    }

    #[test]
    fn unknown_command_returns_error() {
        let err = render_schema_output(Some("nonexistent"), SchemaFormat::JsonSchema)
            .expect_err("unknown command must fail");
        assert!(err.to_string().contains("unknown command"));
    }
}
