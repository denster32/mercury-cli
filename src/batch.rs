//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use futures::stream::{self, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ops::{self, FileJob, FileTask, RunOptions, VerifyReport};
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
    #[serde(default, alias = "context_files")]
    context: Vec<PathBuf>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
}

pub enum Job {
    File {
        id: Value,
        job: FileJob,
        context: Vec<PathBuf>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
    },
    Gen {
        id: Value,
        req: GenRequest,
        context_files: Vec<PathBuf>,
    },
}

pub struct BatchReport {
    pub results: Vec<Value>,
    pub verify: Option<VerifyReport>,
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
                context: raw.context,
                max_tokens: raw.max_tokens,
                temperature: raw.temperature,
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
                context: raw.context,
                max_tokens: raw.max_tokens,
                temperature: raw.temperature,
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
                    max_tokens: raw.max_tokens,
                    temperature: raw.temperature,
                },
                context_files: raw.context,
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

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    let base_per_job = RunOptions {
        verify: None,
        concurrency: 1,
        ..opts.clone()
    };
    let outcomes: Vec<(Value, Option<(PathBuf, String)>)> = stream::iter(jobs)
        .map(|job| {
            let mut per_job = base_per_job.clone();
            async move {
                match job {
                    Job::File {
                        id,
                        job,
                        context,
                        max_tokens,
                        temperature,
                    } => {
                        if !context.is_empty() {
                            match ops::read_context(&context) {
                                Ok(ctx) => per_job.context.extend(ctx),
                                Err(e) => {
                                    return (
                                        json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                        None,
                                    );
                                }
                            }
                        }
                        if max_tokens.is_some() {
                            per_job.max_tokens = max_tokens;
                        }
                        if temperature.is_some() {
                            per_job.temperature = temperature;
                        }
                        let path = job.path.clone();
                        let mut report = ops::run_jobs(client, &[job], &per_job).await;
                        let file = report.files.remove(0);
                        let written_original = if file.written {
                            file.original().map(|o| (path, o.to_string()))
                        } else {
                            None
                        };
                        let mut v = serde_json::to_value(&file).unwrap_or_default();
                        v["id"] = id;
                        (v, written_original)
                    }
                    Job::Gen {
                        id,
                        mut req,
                        context_files,
                    } => {
                        if !opts.context.is_empty() {
                            req.context.extend(opts.context.iter().cloned());
                        }
                        if !context_files.is_empty() {
                            match ops::read_context(&context_files) {
                                Ok(ctx) => req.context.extend(ctx),
                                Err(e) => {
                                    return (
                                        json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                        None,
                                    );
                                }
                            }
                        }
                        if req.temperature.is_none() {
                            req.temperature = opts.temperature;
                        }
                        if req.max_tokens.is_none() {
                            req.max_tokens = opts.max_tokens;
                        }
                        let v = match tasks::generate(client, &req).await {
                            Ok(r) => json!({
                                "id": id, "ok": !r.truncated, "output": r.output,
                                "truncated": r.truncated, "meta": r.meta
                            }),
                            Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                        };
                        (v, None)
                    }
                }
            }
        })
        .buffered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut results = Vec::with_capacity(outcomes.len());
    let mut originals: HashMap<PathBuf, String> = HashMap::new();
    let mut written_indices: Vec<(usize, PathBuf)> = Vec::new();
    for (idx, (val, orig)) in outcomes.into_iter().enumerate() {
        results.push(val);
        if let Some((path, content)) = orig {
            originals.entry(path.clone()).or_insert(content);
            written_indices.push((idx, path));
        }
    }

    let mut verify = None;
    if opts.write {
        if let Some(cmd) = &opts.verify {
            if !written_indices.is_empty() {
                let report = ops::run_verify(cmd, opts.verify_timeout).await;
                if !report.passed {
                    let mut reverted_paths = HashSet::new();
                    for (path, original) in &originals {
                        if ops::write_atomic(path, original).await.is_ok() {
                            reverted_paths.insert(path.clone());
                        }
                    }
                    for (idx, path) in &written_indices {
                        if reverted_paths.contains(path) {
                            if let Some(obj) = results[*idx].as_object_mut() {
                                obj.insert("written".into(), json!(false));
                                obj.insert("reverted".into(), json!(true));
                            }
                        }
                    }
                }
                verify = Some(report);
            }
        }
    }

    BatchReport { results, verify }
}

/// Run all jobs; returns one JSON value per job in input order.
/// File jobs never write here unless `opts.write` is set. If `opts.verify` is set,
/// verification runs once after all jobs finish and rolls back written files on failure.
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Vec<Value> {
    run_with_report(client, jobs, opts).await.results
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
