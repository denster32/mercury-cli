//! Canonical serde-backed request, policy, and exit-code contracts shared across
//! the CLI, JSONL `batch`, and MCP surfaces.

use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default timeout in seconds for `--verify` / `verify_timeout`.
pub const DEFAULT_VERIFY_TIMEOUT_SECS: u64 = 600;

/// Exit codes are part of the agent-facing contract.
pub mod exit_code {
    pub const OK: u8 = 0;
    pub const ERROR: u8 = 1;
    pub const USAGE: u8 = 2;
    pub const VERIFY_FAILED: u8 = 3;
    pub const PARTIAL: u8 = 4;
}

/// Shared exit-code classifier for `RunReport` and `BatchReport`.
///
/// - `3` when verification fails (all written files were rolled back)
/// - `0` when every job succeeds and no output was truncated
/// - `4` when some jobs succeed and others fail, or when any output was truncated
/// - `1` when every job fails with a non-truncation error
pub fn classify_exit_code(
    total: usize,
    succeeded: usize,
    any_truncated: bool,
    verify_failed: bool,
) -> u8 {
    if verify_failed {
        return exit_code::VERIFY_FAILED;
    }
    if succeeded == total && !any_truncated {
        return exit_code::OK;
    }
    if succeeded > 0 || any_truncated {
        return exit_code::PARTIAL;
    }
    exit_code::ERROR
}

/// Write and verification policy shared by file-mutating operations across CLI,
/// batch, and MCP. Setting `verify` always implies `write: true`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ApplyPolicy {
    #[serde(default)]
    pub write: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_timeout: Option<u64>,
}

impl ApplyPolicy {
    /// Whether changes should be written to disk (`verify` implies `write`).
    pub fn effective_write(&self) -> bool {
        self.write || self.verify.is_some()
    }

    /// Effective timeout for the verification command.
    pub fn effective_timeout(&self, default: Duration) -> Duration {
        self.verify_timeout
            .map(Duration::from_secs)
            .unwrap_or(default)
    }
}

/// Per-task overrides supported uniformly by `edit`, `fill`, `gen`, and batch jobs.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TaskOverrides {
    #[serde(default, alias = "context", skip_serializing_if = "Vec::is_empty")]
    pub context_files: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
}

/// Canonical request contract for `edit` (CLI `mercury edit` and MCP `mercury_edit`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditRequestSpec {
    pub files: Vec<PathBuf>,
    pub instruction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lines: Option<String>,
    #[serde(flatten)]
    pub overrides: TaskOverrides,
    #[serde(flatten)]
    pub apply: ApplyPolicy,
}

/// Canonical request contract for `fill` (CLI `mercury fill` and MCP `mercury_fill`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillRequestSpec {
    pub file: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(flatten)]
    pub overrides: TaskOverrides,
    #[serde(flatten)]
    pub apply: ApplyPolicy,
}

/// Canonical request contract for `gen` (CLI `mercury gen`, MCP `mercury_generate`, and batch `gen`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenRequestSpec {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, alias = "code")]
    pub code_only: bool,
    #[serde(flatten)]
    pub overrides: TaskOverrides,
}

/// Single-file edit job inside a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchEditSpec {
    pub file: PathBuf,
    pub instruction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lines: Option<String>,
    #[serde(flatten)]
    pub overrides: TaskOverrides,
}

/// Single-file fill job inside a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchFillSpec {
    pub file: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    #[serde(flatten)]
    pub overrides: TaskOverrides,
}

/// Tagged task variant for JSONL batch lines and MCP `mercury_batch` jobs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum BatchTask {
    Edit(BatchEditSpec),
    Fill(BatchFillSpec),
    Gen(GenRequestSpec),
}

/// One job entry in a batch (JSONL line or MCP `jobs` array element).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchJobSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<Value>,
    #[serde(flatten)]
    pub task: BatchTask,
}

/// Canonical request contract for `batch` (CLI `mercury batch` and MCP `mercury_batch`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchRequestSpec {
    pub jobs: Vec<BatchJobSpec>,
    #[serde(flatten)]
    pub apply: ApplyPolicy,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn apply_policy_verify_implies_write() {
        let p = ApplyPolicy {
            write: false,
            verify: Some("cargo check".into()),
            verify_timeout: Some(30),
        };
        assert!(p.effective_write());
        assert_eq!(
            p.effective_timeout(Duration::from_secs(600)),
            Duration::from_secs(30)
        );
    }

    #[test]
    fn batch_job_deserializes_context_aliases_and_overrides() {
        let edit: BatchJobSpec = serde_json::from_value(json!({
            "id": "e1",
            "op": "edit",
            "file": "a.rs",
            "instruction": "fix",
            "context": ["ref.rs"],
            "max_tokens": 512,
            "temperature": 0.2
        }))
        .unwrap();
        assert_eq!(edit.id, Some(json!("e1")));
        match edit.task {
            BatchTask::Edit(spec) => {
                assert_eq!(spec.overrides.context_files, vec![PathBuf::from("ref.rs")]);
                assert_eq!(spec.overrides.max_tokens, Some(512));
                assert_eq!(spec.overrides.temperature, Some(0.2));
            }
            _ => panic!("expected edit"),
        }

        let fill: BatchJobSpec = serde_json::from_value(json!({
            "op": "fill",
            "file": "b.rs",
            "context_files": ["types.rs"],
            "max_tokens": 256,
            "temperature": 0.1
        }))
        .unwrap();
        match fill.task {
            BatchTask::Fill(spec) => {
                assert_eq!(
                    spec.overrides.context_files,
                    vec![PathBuf::from("types.rs")]
                );
                assert_eq!(spec.overrides.max_tokens, Some(256));
                assert_eq!(spec.overrides.temperature, Some(0.1));
            }
            _ => panic!("expected fill"),
        }

        let gen_job: BatchJobSpec = serde_json::from_value(json!({
            "op": "gen",
            "prompt": "hi",
            "code": true,
            "context": ["ctx.rs"],
            "max_tokens": 128,
            "temperature": 0.5
        }))
        .unwrap();
        match gen_job.task {
            BatchTask::Gen(spec) => {
                assert!(spec.code_only);
                assert_eq!(spec.overrides.context_files, vec![PathBuf::from("ctx.rs")]);
                assert_eq!(spec.overrides.max_tokens, Some(128));
                assert_eq!(spec.overrides.temperature, Some(0.5));
            }
            _ => panic!("expected gen"),
        }
    }

    #[test]
    fn exit_code_classification() {
        assert_eq!(classify_exit_code(0, 0, false, false), exit_code::OK);
        assert_eq!(classify_exit_code(2, 2, false, false), exit_code::OK);
        assert_eq!(
            classify_exit_code(2, 2, false, true),
            exit_code::VERIFY_FAILED
        );
        assert_eq!(
            classify_exit_code(2, 1, false, true),
            exit_code::VERIFY_FAILED
        );
        assert_eq!(classify_exit_code(2, 1, false, false), exit_code::PARTIAL);
        assert_eq!(classify_exit_code(1, 0, true, false), exit_code::PARTIAL);
        assert_eq!(classify_exit_code(1, 1, true, false), exit_code::PARTIAL);
        assert_eq!(classify_exit_code(1, 0, false, false), exit_code::ERROR);
        assert_eq!(classify_exit_code(3, 0, false, false), exit_code::ERROR);
    }
}
