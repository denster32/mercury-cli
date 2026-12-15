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
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ops::{self, FileJob, FileTask, RunOptions, SharedRunOptions};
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
}

pub enum Job {
    File { id: Value, job: FileJob },
    Gen { id: Value, req: GenRequest },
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

/// Run all jobs on the bounded worker pool, invoking `on_result` in strict
/// input order as soon as each contiguous prefix of jobs completes.
/// File jobs never write here unless `opts.write` is set; verification is not
/// run per job (use `mercury edit --verify` for verified multi-file changes).
pub async fn run_stream<F>(client: &Client, jobs: Vec<Job>, opts: &RunOptions, mut on_result: F)
where
    F: FnMut(Value),
{
    let ids: Vec<Value> = jobs.iter().map(|j| j.id().clone()).collect();
    let shared_opts = SharedRunOptions::from(opts);
    let write = opts.write;
    let mut pool = WorkerPool::new(jobs, opts.concurrency, {
        let client = client.clone();
        let shared_opts = shared_opts.clone();
        move |_idx, job| {
            let client = client.clone();
            let shared_opts = shared_opts.clone();
            async move {
                match job {
                    Job::File { id, job } => {
                        let file = ops::run_file_job(&client, &job, &shared_opts, write).await;
                        let mut v = serde_json::to_value(&file).unwrap_or_default();
                        v["id"] = id;
                        v
                    }
                    Job::Gen { id, req } => match tasks::generate(&client, &req).await {
                        Ok(r) => json!({
                            "id": id, "ok": !r.truncated, "output": r.output,
                            "truncated": r.truncated, "meta": r.meta
                        }),
                        Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                    },
                }
            }
        }
    });

    let mut ordered = OrderedBuffer::new();
    while let Some((idx, result)) = pool.next().await {
        let value = value_from_join_result(&ids[idx], result);
        ordered.push_and_drain(idx, value, &mut on_result);
    }
}

/// Run all jobs; returns one JSON value per job in input order.
/// File jobs never write here unless `opts.write` is set; verification is not
/// run per job (use `mercury edit --verify` for verified multi-file changes).
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Vec<Value> {
    let mut results = Vec::with_capacity(jobs.len());
    run_stream(client, jobs, opts, |v| results.push(v)).await;
    results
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
}
