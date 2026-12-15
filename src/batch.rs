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

use crate::ops::{self, FileJob, FileReport, FileTask, RunOptions};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};
use crate::tx::{self, Transaction};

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

enum JobOutcome {
    File { id: Value, report: Box<FileReport> },
    Gen(Value),
}

/// Run all jobs; returns one JSON value per job in input order.
/// File jobs never write here unless `opts.write` is set; when writing, all
/// file targets are deduplicated and backed up in a single transaction journal
/// before any file is mutated.
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Vec<Value> {
    if opts.write {
        let file_paths: Vec<PathBuf> = jobs
            .iter()
            .filter_map(|j| match j {
                Job::File { job, .. } => Some(job.path.clone()),
                Job::Gen { .. } => None,
            })
            .collect();
        if let Err(e) = tx::check_duplicate_targets(&file_paths).await {
            let msg = format!("{e:#}");
            return jobs
                .into_iter()
                .map(|job| match job {
                    Job::File { id, job } => json!({
                        "id": id,
                        "path": job.path.display().to_string(),
                        "ok": false,
                        "changed": false,
                        "written": false,
                        "error": msg,
                    }),
                    Job::Gen { id, .. } => json!({
                        "id": id,
                        "ok": false,
                        "error": format!("batch aborted: {msg}"),
                    }),
                })
                .collect();
        }
    }

    // Compute all job outputs concurrently without mutating disk yet.
    let per_job = RunOptions {
        write: false,
        verify: None,
        concurrency: 1,
        ..opts.clone()
    };
    let mut outcomes: Vec<JobOutcome> = stream::iter(jobs)
        .map(|job| {
            let per_job = per_job.clone();
            async move {
                match job {
                    Job::File { id, job } => {
                        let mut report = ops::run_jobs(client, &[job], &per_job).await;
                        let file = report.files.remove(0);
                        JobOutcome::File {
                            id,
                            report: Box::new(file),
                        }
                    }
                    Job::Gen { id, req } => match tasks::generate(client, &req).await {
                        Ok(r) => JobOutcome::Gen(json!({
                            "id": id, "ok": !r.truncated, "output": r.output,
                            "truncated": r.truncated, "meta": r.meta
                        })),
                        Err(e) => JobOutcome::Gen(
                            json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                        ),
                    },
                }
            }
        })
        .buffered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut retained_tx = None;

    if opts.write {
        let changed_indices: Vec<usize> = outcomes
            .iter()
            .enumerate()
            .filter_map(|(i, o)| match o {
                JobOutcome::File { report, .. } if report.ok && report.changed => Some(i),
                _ => None,
            })
            .collect();

        if !changed_indices.is_empty() {
            let mut targets = Vec::with_capacity(changed_indices.len());
            let mut resolve_err = None;
            for &idx in &changed_indices {
                if let JobOutcome::File { report, .. } = &outcomes[idx] {
                    let orig = PathBuf::from(&report.path);
                    match tokio::fs::canonicalize(&orig).await {
                        Ok(canon) => targets.push((orig, canon)),
                        Err(e) => {
                            resolve_err = Some(format!("resolving {}: {e}", orig.display()));
                            break;
                        }
                    }
                }
            }

            if let Some(msg) = resolve_err {
                for &idx in &changed_indices {
                    if let JobOutcome::File { report, .. } = &mut outcomes[idx] {
                        report.ok = false;
                        report.error = Some(msg.clone());
                    }
                }
            } else {
                match Transaction::begin(&targets).await {
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for &idx in &changed_indices {
                            if let JobOutcome::File { report, .. } = &mut outcomes[idx] {
                                report.ok = false;
                                report.error = Some(msg.clone());
                            }
                        }
                    }
                    Ok(mut tx) => {
                        if let Err(e) = tx.mark_applying().await {
                            let msg = format!("{e:#}");
                            tx.cleanup().await;
                            for &idx in &changed_indices {
                                if let JobOutcome::File { report, .. } = &mut outcomes[idx] {
                                    report.ok = false;
                                    report.error = Some(msg.clone());
                                }
                            }
                        } else {
                            let mut all_writes_ok = true;
                            let mut any_written = false;
                            for (entry_idx, &outcome_idx) in changed_indices.iter().enumerate() {
                                if let JobOutcome::File { report, .. } = &mut outcomes[outcome_idx]
                                {
                                    let content = report.new_content.as_deref().unwrap_or_default();
                                    match tx.write_entry(entry_idx, content).await {
                                        Ok(()) => {
                                            report.written = true;
                                            any_written = true;
                                        }
                                        Err(e) => {
                                            all_writes_ok = false;
                                            report.ok = false;
                                            report.error = Some(format!("{e:#}"));
                                        }
                                    }
                                }
                            }
                            if all_writes_ok {
                                tx.commit_and_cleanup().await;
                            } else if !any_written {
                                tx.cleanup().await;
                            } else {
                                retained_tx = Some(tx.report());
                            }
                        }
                    }
                }
            }
        }
    }

    outcomes
        .into_iter()
        .map(|o| match o {
            JobOutcome::File { id, report } => {
                let mut v = serde_json::to_value(&report).unwrap_or_default();
                v["id"] = id;
                if let Some(tx_report) = &retained_tx {
                    if let Ok(tx_val) = serde_json::to_value(tx_report) {
                        v["transaction"] = tx_val;
                    }
                }
                v
            }
            JobOutcome::Gen(v) => v,
        })
        .collect()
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
}
