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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ops::{self, CancelSignal, FileJob, FileTask, RunOptions, VerifyReport};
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
                    context: ops::read_context(&raw.context)
                        .with_context(|| format!("batch line {}", n + 1))?,
                    code_only: raw.code,
                    max_tokens: raw.max_tokens,
                    temperature: raw.temperature,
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

fn job_label(id: &Value) -> String {
    id.as_str()
        .map(String::from)
        .unwrap_or_else(|| id.to_string())
}

async fn revert_batch_files(
    originals: &HashMap<PathBuf, String>,
    written_indices: &[(usize, PathBuf)],
    results: &mut [Value],
) {
    let mut reverted_paths = HashSet::new();
    for (path, original) in originals {
        if ops::write_atomic(path, original).await.is_ok() {
            reverted_paths.insert(path.clone());
        }
    }
    for (idx, path) in written_indices {
        if reverted_paths.contains(path) {
            if let Some(obj) = results[*idx].as_object_mut() {
                obj.insert("written".into(), json!(false));
                obj.insert("reverted".into(), json!(true));
            }
        }
    }
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    let cancel = opts.cancel.as_ref();
    let is_cancelled = || cancel.is_some_and(CancelSignal::is_cancelled);
    let base_per_job = RunOptions {
        write: false,
        verify: None,
        concurrency: 1,
        progress: None,
        ..opts.clone()
    };
    // Two jobs writing the same file would race; refuse the later duplicates.
    let mut dup_iter = if opts.write {
        ops::duplicate_targets(jobs.iter().filter_map(|j| match j {
            Job::File { job, .. } => Some(job.path.as_path()),
            Job::Gen { .. } => None,
        }))
    } else {
        Vec::new()
    }
    .into_iter();
    let dups: Vec<Option<ops::DuplicateTargetError>> = jobs
        .iter()
        .map(|j| match j {
            Job::File { .. } => dup_iter.next().flatten(),
            Job::Gen { .. } => None,
        })
        .collect();
    let total = jobs.len() as u64 + u64::from(opts.write && opts.verify.is_some());
    let completed = Arc::new(AtomicU64::new(0));
    let outcomes_fut = ops::run_unordered_in_order(
        jobs.into_iter().zip(dups),
        opts.concurrency,
        |(job, dup)| {
            let mut per_job = base_per_job.clone();
            let completed = Arc::clone(&completed);
            let progress = opts.progress.clone();
            let cancel_clone = opts.cancel.clone();
            let should_write = opts.write;
            async move {
                let (v, pending_write, label, ok) = match job {
                    Job::File { id, .. } if dup.is_some() => (
                        json!({ "id": id, "ok": false, "error": dup.map(|e| e.to_string()) }),
                        None,
                        job_label(&id),
                        false,
                    ),
                    Job::File {
                        id,
                        job,
                        context,
                        max_tokens,
                        temperature,
                    } => {
                        let label = job_label(&id);
                        let ctx_err = if context.is_empty() {
                            None
                        } else {
                            match ops::read_context(&context) {
                                Ok(ctx) => {
                                    per_job.context.extend(ctx);
                                    None
                                }
                                Err(e) => Some(format!("{e:#}")),
                            }
                        };
                        if let Some(err) = ctx_err {
                            (
                                json!({ "id": id, "ok": false, "error": err }),
                                None,
                                label,
                                false,
                            )
                        } else {
                            if max_tokens.is_some() {
                                per_job.max_tokens = max_tokens;
                            }
                            if temperature.is_some() {
                                per_job.temperature = temperature;
                            }
                            let path = job.path.clone();
                            let mut report = ops::run_jobs(client, &[job], &per_job).await;
                            if report.files.is_empty() {
                                return (
                                    json!({ "id": id, "ok": false, "error": "cancelled" }),
                                    None,
                                );
                            }
                            let file = report.files.remove(0);
                            let ok = file.ok;
                            let pending = (should_write && file.ok && file.changed).then(|| {
                                (
                                    path,
                                    file.new_content.clone().unwrap_or_default(),
                                    file.original().unwrap_or_default().to_string(),
                                )
                            });
                            let mut v = serde_json::to_value(&file).unwrap_or_default();
                            v["id"] = id;
                            (v, pending, label, ok)
                        }
                    }
                    Job::Gen { id, mut req } => {
                        let label = job_label(&id);
                        if !opts.context.is_empty() {
                            req.context.extend(opts.context.iter().cloned());
                        }
                        if req.temperature.is_none() {
                            req.temperature = opts.temperature;
                        }
                        if req.max_tokens.is_none() {
                            req.max_tokens = opts.max_tokens;
                        }
                        let (v, ok) = match tasks::generate(client, &req).await {
                            Ok(r) => (
                                json!({
                                    "id": id, "ok": !r.truncated, "output": r.output,
                                    "truncated": r.truncated, "meta": r.meta
                                }),
                                !r.truncated,
                            ),
                            Err(e) => (
                                json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                false,
                            ),
                        };
                        (v, None, label, ok)
                    }
                };
                if let Some(sink) = progress {
                    if !cancel_clone
                        .as_ref()
                        .is_some_and(CancelSignal::is_cancelled)
                    {
                        let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                        let status = if ok { "completed" } else { "failed" };
                        sink.emit(done, Some(total), format!("{status} job {label}"));
                    }
                }
                (v, pending_write)
            }
        },
    );
    let outcomes = tokio::select! {
        biased;
        _ = ops::wait_cancelled(cancel) => return BatchReport { results: Vec::new(), verify: None },
        outcomes = outcomes_fut => outcomes,
    };

    let mut results = Vec::with_capacity(outcomes.len());
    let mut pending_writes: Vec<(usize, PathBuf, String, String)> = Vec::new();
    for (idx, (val, pending)) in outcomes.into_iter().enumerate() {
        results.push(val);
        if let Some((path, new_content, original)) = pending {
            pending_writes.push((idx, path, new_content, original));
        }
    }

    let mut originals: HashMap<PathBuf, String> = HashMap::new();
    let mut written_indices: Vec<(usize, PathBuf)> = Vec::new();
    let mut verify = None;
    if opts.write && !is_cancelled() {
        for (idx, path, new_content, original) in pending_writes {
            if is_cancelled() {
                break;
            }
            match ops::write_atomic(&path, &new_content).await {
                Ok(()) => {
                    if let Some(obj) = results[idx].as_object_mut() {
                        obj.insert("written".into(), json!(true));
                    }
                    originals.entry(path.clone()).or_insert(original);
                    written_indices.push((idx, path));
                }
                Err(e) => {
                    if let Some(obj) = results[idx].as_object_mut() {
                        obj.insert("ok".into(), json!(false));
                        obj.insert("error".into(), json!(format!("{e:#}")));
                    }
                }
            }
        }
        if is_cancelled() {
            revert_batch_files(&originals, &written_indices, &mut results).await;
        } else if let Some(cmd) = &opts.verify {
            if !written_indices.is_empty() {
                if let Some(sink) = &opts.progress {
                    sink.emit(total, Some(total), format!("running verify: {cmd}"));
                }
                let report = ops::run_verify_with_cancel(cmd, opts.verify_timeout, cancel).await;
                if !report.passed || is_cancelled() {
                    revert_batch_files(&originals, &written_indices, &mut results).await;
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

    #[test]
    fn parses_gen_options_and_context() {
        let dir = tempfile::tempdir().unwrap();
        let ctx_path = dir.path().join("ctx.txt");
        std::fs::write(&ctx_path, "context body").unwrap();
        let line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "do it",
            "context": [ctx_path],
            "max_tokens": 512,
            "temperature": 0.25
        })
        .to_string();
        let jobs = parse(&line).unwrap();
        assert_eq!(jobs.len(), 1);
        match &jobs[0] {
            Job::Gen { id, req } => {
                assert_eq!(id, "g1");
                assert_eq!(req.context.len(), 1);
                assert_eq!(req.context[0].1, "context body");
                assert_eq!(req.max_tokens, Some(512));
                assert_eq!(req.temperature, Some(0.25));
            }
            _ => panic!("expected Job::Gen"),
        }
    }

    #[test]
    fn rejects_missing_gen_context_with_line_number() {
        let line = "\n{\"id\":\"g1\",\"op\":\"gen\",\"prompt\":\"p\",\"context\":[\"/nonexistent/path/ctx.txt\"]}";
        let err = parse(line).err().unwrap();
        let msg = format!("{err:#}");
        assert!(msg.contains("batch line 2"), "got: {msg}");
    }

    #[tokio::test]
    async fn run_merges_opts_fallbacks_for_gen_jobs() {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        use crate::config::Provider;
        use crate::provider::Ledger;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let recorded: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_srv = recorded.clone();

        tokio::spawn(async move {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut body = vec![0; len];
                reader.read_exact(&mut body).await.unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                recorded_srv.lock().unwrap().push(req);
                let resp = json!({
                    "model": "stub",
                    "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
                })
                .to_string();
                let http = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{resp}",
                    resp.len()
                );
                stream.write_all(http.as_bytes()).await.unwrap();
            }
        });

        let provider = Provider {
            base_url: url,
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: BTreeMap::new(),
            profiles: BTreeMap::new(),
            timeout_secs: None,
            request_usage_cost: false,
        };
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None));

        let jobs = parse(
            "{\"id\":\"fallback\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
             {\"id\":\"override\",\"op\":\"gen\",\"prompt\":\"p2\",\"temperature\":0.9,\"max_tokens\":128}",
        )
        .unwrap();
        let opts = RunOptions {
            concurrency: 1,
            temperature: Some(0.2),
            max_tokens: Some(256),
            ..Default::default()
        };

        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[1]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-5);
        assert_eq!(reqs[0]["max_tokens"], 256);
        assert!((reqs[1]["temperature"].as_f64().unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(reqs[1]["max_tokens"], 128);
    }
}
