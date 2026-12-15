//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job conforming to [`crate::contract::BatchJobParams`]:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use futures::stream::{self, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};

use crate::contract::BatchJobParams;
use crate::ops::{self, FileJob, FileReport, FileTask, RunOptions, VerifyReport};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

pub enum Job {
    File {
        id: Value,
        job: FileJob,
        context_files: Vec<PathBuf>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
    },
    Gen {
        id: Value,
        prompt: String,
        system: Option<String>,
        context_files: Vec<PathBuf>,
        code_only: bool,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchReport {
    pub ok: bool,
    pub results: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<VerifyReport>,
}

fn from_param(raw: BatchJobParams, index: usize) -> Job {
    match raw {
        BatchJobParams::Edit {
            id,
            file,
            instruction,
            lines,
            context_files,
            max_tokens,
            temperature,
        } => Job::File {
            id: id.unwrap_or_else(|| json!(index)),
            job: FileJob {
                path: file,
                task: FileTask::Edit { instruction, lines },
            },
            context_files,
            max_tokens,
            temperature,
        },
        BatchJobParams::Fill {
            id,
            file,
            marker,
            hint,
            context_files,
            max_tokens,
            temperature,
        } => Job::File {
            id: id.unwrap_or_else(|| json!(index)),
            job: FileJob {
                path: file,
                task: FileTask::Fill { marker, hint },
            },
            context_files,
            max_tokens,
            temperature,
        },
        BatchJobParams::Gen {
            id,
            prompt,
            system,
            context_files,
            code,
            max_tokens,
            temperature,
        } => Job::Gen {
            id: id.unwrap_or_else(|| json!(index)),
            prompt,
            system,
            context_files,
            code_only: code,
            max_tokens,
            temperature,
        },
    }
}

pub fn from_params(items: Vec<BatchJobParams>) -> Vec<Job> {
    items
        .into_iter()
        .enumerate()
        .map(|(idx, raw)| from_param(raw, idx))
        .collect()
}

pub fn parse(input: &str) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let raw: BatchJobParams =
            serde_json::from_str(line).with_context(|| format!("batch line {}", n + 1))?;
        jobs.push(from_param(raw, jobs.len()));
    }
    Ok(jobs)
}

enum JobOutcome {
    File { id: Value, report: Box<FileReport> },
    Json(Value),
}

/// Run all jobs concurrently; returns results in input order plus optional
/// batch-level verification. When `opts.verify` is set (which implies `write`),
/// all changed files are written atomically, verified once, and rolled back on
/// verification failure.
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    let write = opts.write || opts.verify.is_some();
    let base = opts.clone();

    let mut outcomes: Vec<JobOutcome> = stream::iter(jobs)
        .map(|job| {
            let base = base.clone();
            async move {
                match job {
                    Job::File {
                        id,
                        job,
                        context_files,
                        max_tokens,
                        temperature,
                    } => {
                        let mut context = base.context.clone();
                        match ops::read_context(&context_files) {
                            Ok(extra_ctx) => context.extend(extra_ctx),
                            Err(e) => {
                                return JobOutcome::Json(json!({
                                    "id": id,
                                    "path": job.path.display().to_string(),
                                    "ok": false,
                                    "changed": false,
                                    "written": false,
                                    "error": format!("{e:#}"),
                                }));
                            }
                        }
                        let per_job = RunOptions {
                            write: false,
                            verify: None,
                            concurrency: 1,
                            context,
                            temperature: temperature.or(base.temperature),
                            max_tokens: max_tokens.or(base.max_tokens),
                            ..base
                        };
                        let mut report = ops::run_jobs(client, &[job], &per_job).await;
                        let file = report.files.remove(0);
                        JobOutcome::File {
                            id,
                            report: Box::new(file),
                        }
                    }
                    Job::Gen {
                        id,
                        prompt,
                        system,
                        context_files,
                        code_only,
                        max_tokens,
                        temperature,
                    } => {
                        let mut context = base.context.clone();
                        match ops::read_context(&context_files) {
                            Ok(extra_ctx) => context.extend(extra_ctx),
                            Err(e) => {
                                return JobOutcome::Json(json!({
                                    "id": id,
                                    "ok": false,
                                    "error": format!("{e:#}"),
                                }));
                            }
                        }
                        let req = GenRequest {
                            prompt,
                            system,
                            context,
                            code_only,
                            max_tokens: max_tokens.or(base.max_tokens),
                            temperature: temperature.or(base.temperature),
                        };
                        let v = match tasks::generate(client, &req).await {
                            Ok(r) => json!({
                                "id": id,
                                "ok": !r.truncated,
                                "output": r.output,
                                "truncated": r.truncated,
                                "meta": r.meta,
                            }),
                            Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                        };
                        JobOutcome::Json(v)
                    }
                }
            }
        })
        .buffered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut verify = None;
    if write {
        let mut originals: BTreeMap<PathBuf, String> = BTreeMap::new();
        let mut written_indices: Vec<usize> = Vec::new();
        for (idx, outcome) in outcomes.iter_mut().enumerate() {
            if let JobOutcome::File { report, .. } = outcome {
                if report.ok && report.changed {
                    let path = PathBuf::from(&report.path);
                    originals
                        .entry(path.clone())
                        .or_insert_with(|| report.original.clone().unwrap_or_default());
                    let content = report.new_content.as_deref().unwrap_or_default();
                    match ops::write_atomic(&path, content).await {
                        Ok(()) => {
                            report.written = true;
                            written_indices.push(idx);
                        }
                        Err(e) => {
                            report.ok = false;
                            report.error = Some(format!("{e:#}"));
                        }
                    }
                }
            }
        }
        if let Some(cmd) = &opts.verify {
            if !written_indices.is_empty() {
                let timeout = if opts.verify_timeout.is_zero() {
                    Duration::from_secs(600)
                } else {
                    opts.verify_timeout
                };
                let v = ops::run_verify(cmd, timeout).await;
                if !v.passed {
                    for (path, original) in &originals {
                        let _ = ops::write_atomic(Path::new(path), original).await;
                    }
                    for idx in written_indices {
                        if let JobOutcome::File { report, .. } = &mut outcomes[idx] {
                            report.written = false;
                            report.reverted = true;
                        }
                    }
                }
                verify = Some(v);
            }
        }
    }

    let results: Vec<Value> = outcomes
        .into_iter()
        .map(|o| match o {
            JobOutcome::File { id, report } => {
                let mut v = serde_json::to_value(&report).unwrap_or_default();
                v["id"] = id;
                v
            }
            JobOutcome::Json(v) => v,
        })
        .collect();

    let ok = results.iter().all(|r| r["ok"].as_bool().unwrap_or(false))
        && verify.as_ref().is_none_or(|v| v.passed);
    BatchReport {
        ok,
        results,
        verify,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mixed_jobs() {
        let jobs = parse(
            "# comment\n{\"op\":\"edit\",\"file\":\"a\",\"instruction\":\"x\",\"context_files\":[\"c.rs\"],\"temperature\":0.2,\"max_tokens\":512}\n\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\",\"code\":true}\n{\"op\":\"fill\",\"file\":\"b\",\"context\":[\"d.rs\"]}",
        )
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[1], Job::Gen { id, code_only: true, .. } if id == "g"));
    }

    #[test]
    fn rejects_missing_fields() {
        assert!(parse("{\"op\":\"edit\",\"file\":\"a\"}").is_err());
        assert!(parse("{\"op\":\"nope\"}").is_err());
    }
}
