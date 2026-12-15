//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::HashMap;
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

enum Lane {
    FileChain(Vec<(usize, Value, FileJob)>),
    Gen(usize, Value, GenRequest),
}

/// Run all jobs; returns one JSON value per job in input order.
/// Jobs targeting the same canonical file path run sequentially in input order
/// (chaining writes or in-memory dry-run diffs and propagating failures), while
/// distinct file paths and `gen` jobs run concurrently up to `opts.concurrency`.
/// File jobs never write here unless `opts.write` is set; verification is not
/// run per job (use `mercury edit --verify` for verified multi-file changes).
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Vec<Value> {
    let total = jobs.len();
    let mut lanes: Vec<Lane> = Vec::new();
    let mut file_lane_idx: HashMap<PathBuf, usize> = HashMap::new();

    for (idx, job) in jobs.into_iter().enumerate() {
        match job {
            Job::File { id, job } => {
                let key = ops::canonical_key(&job.path).await;
                if let Some(&lane_i) = file_lane_idx.get(&key) {
                    if let Lane::FileChain(items) = &mut lanes[lane_i] {
                        items.push((idx, id, job));
                    }
                } else {
                    let lane_i = lanes.len();
                    file_lane_idx.insert(key, lane_i);
                    lanes.push(Lane::FileChain(vec![(idx, id, job)]));
                }
            }
            Job::Gen { id, req } => {
                lanes.push(Lane::Gen(idx, id, req));
            }
        }
    }

    let per_chain = RunOptions {
        verify: None,
        concurrency: 1,
        ..opts.clone()
    };

    let lane_outputs: Vec<Vec<(usize, Value)>> = stream::iter(lanes)
        .map(|lane| {
            let per_chain = per_chain.clone();
            async move {
                match lane {
                    Lane::FileChain(items) => {
                        let (meta_ids, file_jobs): (Vec<(usize, Value)>, Vec<FileJob>) = items
                            .into_iter()
                            .map(|(idx, id, job)| ((idx, id), job))
                            .unzip();
                        let report = ops::run_jobs(client, &file_jobs, &per_chain).await;
                        meta_ids
                            .into_iter()
                            .zip(report.files)
                            .map(|((idx, id), file)| {
                                let mut v = serde_json::to_value(&file).unwrap_or_default();
                                v["id"] = id;
                                (idx, v)
                            })
                            .collect()
                    }
                    Lane::Gen(idx, id, req) => {
                        let v = match tasks::generate(client, &req).await {
                            Ok(r) => json!({
                                "id": id, "ok": !r.truncated, "output": r.output,
                                "truncated": r.truncated, "meta": r.meta
                            }),
                            Err(e) => {
                                json!({ "id": id, "ok": false, "error": format!("{e:#}") })
                            }
                        };
                        vec![(idx, v)]
                    }
                }
            }
        })
        .buffer_unordered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut ordered: Vec<Option<Value>> = vec![None; total];
    for group in lane_outputs {
        for (idx, val) in group {
            ordered[idx] = Some(val);
        }
    }
    ordered.into_iter().map(Option::unwrap).collect()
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
