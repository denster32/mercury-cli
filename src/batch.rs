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
use serde::Deserialize;
use serde_json::{json, Value};

use std::sync::Arc;

use crate::ops::{self, FileJob, FileTask, RunOptions, SharedRunOptions, VerifyReport};
use crate::pool::{format_join_error, OrderedBuffer, WorkerPool};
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

impl Job {
    fn id(&self) -> &Value {
        match self {
            Job::File { id, .. } | Job::Gen { id, .. } => id,
        }
    }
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

type JobOutcome = (Value, Option<(PathBuf, String)>);

fn value_from_join_result(
    id: &Value,
    result: std::result::Result<Value, tokio::task::JoinError>,
) -> Value {
    match result {
        Ok(value) => value,
        Err(err) => json!({
            "id": id,
            "ok": false,
            "error": format_join_error(&err),
        }),
    }
}

fn outcome_from_join_result(
    id: &Value,
    result: std::result::Result<JobOutcome, tokio::task::JoinError>,
) -> JobOutcome {
    match result {
        Ok(outcome) => outcome,
        Err(err) => (value_from_join_result(id, Err(err)), None),
    }
}

/// Run all jobs on the bounded worker pool, invoking `on_result` in strict
/// input order. When `opts.verify` is unset, contiguous completed prefixes are
/// emitted immediately as they finish; when `opts.verify` is set (which implies
/// `opts.write`), verification runs once after all jobs finish and rolls back
/// all written files on failure before emitting the final per-job results.
pub async fn run_stream_with_report<F>(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    mut on_result: F,
) -> Option<VerifyReport>
where
    F: FnMut(Value),
{
    let ids: Vec<Value> = jobs.iter().map(|j| j.id().clone()).collect();
    let shared_opts = SharedRunOptions::from(opts);
    let write = opts.write;
    let will_verify = opts.write && opts.verify.is_some();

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

    let job_count = jobs.len();
    let mut pool = WorkerPool::new(jobs.into_iter().zip(dups), opts.concurrency, {
        let client = client.clone();
        let shared_opts = shared_opts.clone();
        move |_idx, (job, dup)| {
            let client = client.clone();
            let shared_opts = shared_opts.clone();
            async move {
                match job {
                    Job::File { id, .. } if dup.is_some() => (
                        json!({ "id": id, "ok": false, "error": dup.map(|e| e.to_string()) }),
                        None,
                    ),
                    Job::File {
                        id,
                        job,
                        context,
                        max_tokens,
                        temperature,
                    } => {
                        let job_opts = if context.is_empty()
                            && max_tokens.is_none()
                            && temperature.is_none()
                        {
                            shared_opts
                        } else {
                            let merged_context = if context.is_empty() {
                                shared_opts.context
                            } else {
                                match ops::read_context(&context) {
                                    Ok(extra_ctx) => {
                                        let mut combined = Vec::with_capacity(
                                            shared_opts.context.len() + extra_ctx.len(),
                                        );
                                        combined.extend(shared_opts.context.iter().cloned());
                                        combined.extend(extra_ctx);
                                        Arc::from(combined)
                                    }
                                    Err(e) => {
                                        return (
                                            json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                            None,
                                        );
                                    }
                                }
                            };
                            SharedRunOptions {
                                context: merged_context,
                                temperature: temperature.or(shared_opts.temperature),
                                max_tokens: max_tokens.or(shared_opts.max_tokens),
                            }
                        };
                        let path = job.path.clone();
                        let file = ops::run_file_job(&client, &job, &job_opts, write).await;
                        let written_original = if file.written {
                            file.original().map(|o| (path, o.to_string()))
                        } else {
                            None
                        };
                        let mut v = serde_json::to_value(&file).unwrap_or_default();
                        v["id"] = id;
                        (v, written_original)
                    }
                    Job::Gen { id, mut req } => {
                        if !shared_opts.context.is_empty() {
                            req.context.extend(shared_opts.context.iter().cloned());
                        }
                        if req.temperature.is_none() {
                            req.temperature = shared_opts.temperature;
                        }
                        if req.max_tokens.is_none() {
                            req.max_tokens = shared_opts.max_tokens;
                        }
                        let v = match tasks::generate(&client, &req).await {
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
        }
    });

    if !will_verify {
        let mut ordered = OrderedBuffer::new();
        while let Some((idx, result)) = pool.next().await {
            let (value, _) = outcome_from_join_result(&ids[idx], result);
            ordered.push_and_drain(idx, value, &mut on_result);
        }
        return None;
    }

    let mut ordered = OrderedBuffer::new();
    let mut results = Vec::with_capacity(job_count);
    let mut originals: HashMap<PathBuf, String> = HashMap::new();
    let mut written_indices: Vec<(usize, PathBuf)> = Vec::new();
    while let Some((idx, result)) = pool.next().await {
        let outcome = outcome_from_join_result(&ids[idx], result);
        ordered.push_and_drain(idx, outcome, |(val, orig)| {
            let out_idx = results.len();
            results.push(val);
            if let Some((path, content)) = orig {
                originals.entry(path.clone()).or_insert(content);
                written_indices.push((out_idx, path));
            }
        });
    }

    let mut verify = None;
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

    for val in results {
        on_result(val);
    }
    verify
}

/// Run all jobs on the bounded worker pool, invoking `on_result` in strict
/// input order as soon as each contiguous prefix of jobs completes.
pub async fn run_stream<F>(client: &Client, jobs: Vec<Job>, opts: &RunOptions, on_result: F)
where
    F: FnMut(Value),
{
    let _ = run_stream_with_report(client, jobs, opts, on_result).await;
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    let mut results = Vec::with_capacity(jobs.len());
    let verify = run_stream_with_report(client, jobs, opts, |v| results.push(v)).await;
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

    #[tokio::test]
    async fn value_from_join_result_converts_panic() {
        let handle: tokio::task::JoinHandle<Value> = tokio::spawn(async {
            panic!("batch worker panic");
        });
        let err = handle.await.unwrap_err();
        let v = value_from_join_result(&json!("job-7"), Err(err));
        assert_eq!(v["id"], "job-7");
        assert_eq!(v["ok"], false);
        assert!(v["error"]
            .as_str()
            .unwrap_or_default()
            .contains("batch worker panic"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn run_stream_emits_prefixes_before_slow_tail_and_preserves_order() {
        use std::sync::Arc;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;
        use tokio::sync::Notify;

        let release_tail = Arc::new(Notify::new());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_notify = release_tail.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let notify = server_notify.clone();
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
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
                    let mut body = vec![0u8; len];
                    let _ = reader.read_exact(&mut body).await;
                    let text = String::from_utf8_lossy(&body);
                    let content = if text.contains("job-0") {
                        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                        "res-0"
                    } else if text.contains("job-1") {
                        // Finishes before job-0 to exercise out-of-order buffering.
                        "res-1"
                    } else {
                        // Blocks until callback proves job-0 and job-1 already streamed.
                        notify.notified().await;
                        "res-2"
                    };
                    let reply = serde_json::json!({
                        "model": "stub",
                        "choices": [{
                            "message": { "role": "assistant", "content": content },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                    let _ = write_half.write_all(resp.as_bytes()).await;
                });
            }
        });

        let provider = crate::config::Provider {
            base_url: format!("http://{addr}/v1"),
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra: Default::default(),
            timeout_secs: Some(10),
            request_usage_cost: false,
        };
        let client = Client::new(
            vec![("stub".into(), provider)],
            crate::provider::Ledger::new(None),
        );
        let jobs = parse(
            r#"{"id":"0","op":"gen","prompt":"job-0"}
{"id":"1","op":"gen","prompt":"job-1"}
{"id":"2","op":"gen","prompt":"job-2"}"#,
        )
        .unwrap();
        let opts = RunOptions {
            concurrency: 3,
            ..Default::default()
        };

        let mut seen = Vec::new();
        run_stream(&client, jobs, &opts, |v| {
            seen.push(v);
            // Only release job-2 once both job-0 and job-1 have been emitted in order.
            if seen.len() == 2 {
                release_tail.notify_one();
            }
        })
        .await;
        server.abort();

        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0]["id"], "0");
        assert_eq!(seen[0]["output"], "res-0");
        assert_eq!(seen[1]["id"], "1");
        assert_eq!(seen[1]["output"], "res-1");
        assert_eq!(seen[2]["id"], "2");
        assert_eq!(seen[2]["output"], "res-2");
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
