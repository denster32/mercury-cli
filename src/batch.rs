//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use futures::stream::{self, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ops::{self, FileJob, FileTask, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

#[derive(Debug, Deserialize)]
struct RawJob {
    #[serde(default)]
    id: Option<Value>,
    op: String,
    #[serde(default)]
    file: Option<PathBuf>,
    #[serde(default)]
    instruction: Option<String>,
    #[serde(default)]
    lines: Option<String>,
    #[serde(default)]
    marker: Option<String>,
    #[serde(default)]
    hint: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    code: bool,
}

pub enum Job {
    File { id: Value, job: FileJob },
    Gen { id: Value, req: GenRequest },
}

pub fn parse(input: &str) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let raw: RawJob =
            serde_json::from_str(line).with_context(|| format!("batch line {}", n + 1))?;
        let id = raw.id.unwrap_or_else(|| json!(jobs.len()));
        let need_file = || {
            raw.file
                .clone()
                .with_context(|| format!("batch line {}: `{}` needs `file`", n + 1, raw.op))
        };
        let job = match raw.op.as_str() {
            "edit" => Job::File {
                id,
                job: FileJob {
                    path: need_file()?,
                    task: FileTask::Edit {
                        instruction: raw.instruction.clone().with_context(|| {
                            format!("batch line {}: edit needs `instruction`", n + 1)
                        })?,
                        lines: raw.lines.clone(),
                    },
                },
            },
            "fill" => Job::File {
                id,
                job: FileJob {
                    path: need_file()?,
                    task: FileTask::Fill {
                        marker: raw.marker.clone(),
                        hint: raw.hint.clone(),
                    },
                },
            },
            "gen" => Job::Gen {
                id,
                req: GenRequest {
                    prompt: raw
                        .prompt
                        .clone()
                        .with_context(|| format!("batch line {}: gen needs `prompt`", n + 1))?,
                    system: raw.system.clone(),
                    context: Vec::new(),
                    code_only: raw.code,
                    max_tokens: None,
                    temperature: None,
                },
            },
            other => bail!(
                "batch line {}: unknown op `{other}` (expected edit, fill or gen)",
                n + 1
            ),
        };
        jobs.push(job);
    }
    Ok(jobs)
}

/// Run all jobs; returns one JSON value per job in input order.
/// File jobs never write here unless `opts.write` is set; verification is not
/// run per job (use `mercury edit --verify` for verified multi-file changes).
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Result<Vec<Value>> {
    ops::validate_unique_targets(jobs.iter().filter_map(|job| match job {
        Job::File { job, .. } => Some(job.path.as_path()),
        Job::Gen { .. } => None,
    }))?;

    let per_job = RunOptions {
        verify: None,
        concurrency: 1,
        ..opts.clone()
    };
    let results = stream::iter(jobs)
        .map(|job| {
            let per_job = per_job.clone();
            async move {
                match job {
                    Job::File { id, job } => match ops::run_jobs(client, &[job], &per_job).await {
                        Ok(mut report) => {
                            let file = report.files.remove(0);
                            let mut v = serde_json::to_value(&file).unwrap_or_default();
                            v["id"] = id;
                            v
                        }
                        Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                    },
                    Job::Gen { id, req } => match tasks::generate(client, &req).await {
                        Ok(r) => json!({
                            "id": id, "ok": !r.truncated, "output": r.output,
                            "truncated": r.truncated, "meta": r.meta
                        }),
                        Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                    },
                }
            }
        })
        .buffered(opts.concurrency.max(1))
        .collect()
        .await;
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_jobs() {
        let jobs = parse(
            "# comment\n{\"op\":\"edit\",\"file\":\"a\",\"instruction\":\"x\"}\n\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\"}\n{\"op\":\"fill\",\"file\":\"b\"}",
        )
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[1], Job::Gen { id, .. } if id == "g"));
    }

    #[test]
    fn rejects_missing_fields() {
        assert!(parse("{\"op\":\"edit\",\"file\":\"a\"}").is_err());
        assert!(parse("{\"op\":\"nope\"}").is_err());
    }

    #[tokio::test]
    async fn run_rejects_duplicate_file_targets_upfront() {
        use crate::config::Provider;
        use crate::provider::Ledger;

        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.txt");
        std::fs::write(&a, "hello\n").unwrap();

        let jobs = vec![
            Job::File {
                id: json!("1"),
                job: FileJob {
                    path: a.clone(),
                    task: FileTask::Edit {
                        instruction: "first".into(),
                        lines: None,
                    },
                },
            },
            Job::File {
                id: json!("2"),
                job: FileJob {
                    path: dir.path().join(".").join("a.txt"),
                    task: FileTask::Fill {
                        marker: None,
                        hint: None,
                    },
                },
            },
        ];

        let client = Client::new(
            vec![(
                "dummy".into(),
                Provider {
                    base_url: "http://127.0.0.1:1/v1".into(),
                    model: "dummy".into(),
                    api_key_env: None,
                    diffusion: false,
                    timeout_secs: Some(2),
                    price_in_per_mtok: None,
                    price_out_per_mtok: None,
                    request_usage_cost: false,
                    extra: Default::default(),
                },
            )],
            Ledger::new(None),
        );

        let err = run(&client, jobs, &RunOptions::default())
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<ops::DuplicateTargetError>().is_some());
    }
}
