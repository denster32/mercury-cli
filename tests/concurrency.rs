//! Concurrency, straggler throughput, and input-order preservation tests for
//! `ops::run_jobs` and `batch::run`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mercury::batch::{self, Job};
use mercury::config::Provider;
use mercury::ops::{self, FileJob, FileTask, RunOptions};
use mercury::provider::{Client, Ledger};
use mercury::tasks::GenRequest;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

struct AsyncStub {
    url: String,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for AsyncStub {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl AsyncStub {
    async fn start<F, Fut>(handler: F) -> Self
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = (u16, Value)> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let handler = Arc::new(handler);
        let handle = tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = socket.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                            break;
                        }
                        let lower = line.to_ascii_lowercase();
                        if let Some(v) = lower.strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0u8; len];
                    if len > 0 {
                        let _ = reader.read_exact(&mut body).await;
                    }
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let (status, resp) = handler(req).await;
                    let text = resp.to_string();
                    let raw = format!(
                        "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                        text.len()
                    );
                    let _ = write_half.write_all(raw.as_bytes()).await;
                    let _ = write_half.shutdown().await;
                });
            }
        });
        Self { url, handle }
    }
}

fn reply(text: &str) -> Value {
    json!({
        "model": "stub-dllm",
        "choices": [{ "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
    })
}

fn user_prompt(req: &Value) -> String {
    req["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "user")
        .map(|m| m["content"].as_str().unwrap().to_string())
        .collect()
}

fn test_client(url: &str) -> Client {
    let provider = Provider {
        base_url: url.to_string(),
        model: "stub-dllm".to_string(),
        api_key_env: None,
        diffusion: true,
        price_in_per_mtok: Some(1.0),
        price_out_per_mtok: Some(2.0),
        extra: BTreeMap::new(),
        timeout_secs: Some(10),
        request_usage_cost: false,
    };
    Client::new(vec![("stub".to_string(), provider)], Ledger::new(None))
}

#[tokio::test]
async fn run_jobs_straggler_does_not_block_other_slots_and_preserves_order() {
    let dir = tempfile::tempdir().unwrap();
    let job_count = 20usize;
    let concurrency = 4usize;

    let mut jobs = Vec::with_capacity(job_count);
    for i in 0..job_count {
        let path = dir.path().join(format!("file_{i:02}.txt"));
        std::fs::write(&path, format!("old_{i:02}\n")).unwrap();
        jobs.push(FileJob {
            path,
            task: FileTask::Edit {
                instruction: format!("marker-{i:02}"),
                lines: None,
            },
        });
    }

    let fast_completed = Arc::new(AtomicUsize::new(0));
    let completed_before_straggler = Arc::new(AtomicUsize::new(0));

    let stub = AsyncStub::start({
        let fast_completed = Arc::clone(&fast_completed);
        let completed_before_straggler = Arc::clone(&completed_before_straggler);
        move |req| {
            let fast_completed = Arc::clone(&fast_completed);
            let completed_before_straggler = Arc::clone(&completed_before_straggler);
            async move {
                let prompt = user_prompt(&req);
                let idx = (0..job_count)
                    .find(|i| prompt.contains(&format!("marker-{i:02}")))
                    .expect("request should contain job marker");
                if idx == 0 {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    completed_before_straggler
                        .store(fast_completed.load(Ordering::SeqCst), Ordering::SeqCst);
                } else {
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    fast_completed.fetch_add(1, Ordering::SeqCst);
                }
                (200, reply(&format!("```\nnew_{idx:02}\n```")))
            }
        }
    })
    .await;

    let client = test_client(&stub.url);
    let opts = RunOptions {
        write: true,
        concurrency,
        ..Default::default()
    };

    let started = Instant::now();
    let report = ops::run_jobs(&client, &jobs, &opts).await;
    let elapsed = started.elapsed();

    assert!(report.ok);
    assert_eq!(report.files.len(), job_count);
    for (i, file) in report.files.iter().enumerate() {
        let expected_path = dir.path().join(format!("file_{i:02}.txt"));
        assert_eq!(file.path, expected_path.display().to_string());
        assert!(file.ok);
        assert!(file.written);
        assert_eq!(
            std::fs::read_to_string(&expected_path).unwrap(),
            format!("new_{i:02}\n")
        );
    }

    // Under ordered `buffered(4)`, at most `concurrency - 1 = 3` fast jobs can
    // complete while job 0 is stalled. With `buffer_unordered(4)`, the other 3
    // worker slots keep draining queued jobs so many more finish before job 0.
    let before = completed_before_straggler.load(Ordering::SeqCst);
    assert!(
        before >= 10,
        "expected >= 10 fast jobs to finish while straggler job 0 was in flight (got {before}; elapsed {elapsed:?})"
    );
    assert!(
        elapsed < Duration::from_millis(620),
        "expected straggler run to finish near 500ms floor, took {elapsed:?}"
    );
}

#[tokio::test]
async fn batch_run_straggler_does_not_block_other_slots_and_preserves_order() {
    let dir = tempfile::tempdir().unwrap();
    let job_count = 20usize;
    let concurrency = 4usize;

    let mut jobs = Vec::with_capacity(job_count);
    for i in 0..job_count {
        if i % 2 == 0 {
            let path = dir.path().join(format!("batch_{i:02}.txt"));
            std::fs::write(&path, format!("old_{i:02}\n")).unwrap();
            jobs.push(Job::File {
                id: json!(format!("job-{i:02}")),
                job: FileJob {
                    path,
                    task: FileTask::Edit {
                        instruction: format!("batch-marker-{i:02}"),
                        lines: None,
                    },
                },
            });
        } else {
            jobs.push(Job::Gen {
                id: json!(format!("job-{i:02}")),
                req: GenRequest {
                    prompt: format!("batch-marker-{i:02}"),
                    system: None,
                    context: Vec::new(),
                    code_only: false,
                    max_tokens: None,
                    temperature: None,
                },
            });
        }
    }

    let fast_completed = Arc::new(AtomicUsize::new(0));
    let completed_before_straggler = Arc::new(AtomicUsize::new(0));

    let stub = AsyncStub::start({
        let fast_completed = Arc::clone(&fast_completed);
        let completed_before_straggler = Arc::clone(&completed_before_straggler);
        move |req| {
            let fast_completed = Arc::clone(&fast_completed);
            let completed_before_straggler = Arc::clone(&completed_before_straggler);
            async move {
                let prompt = user_prompt(&req);
                let idx = (0..job_count)
                    .find(|i| prompt.contains(&format!("batch-marker-{i:02}")))
                    .expect("request should contain batch job marker");
                if idx == 0 {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    completed_before_straggler
                        .store(fast_completed.load(Ordering::SeqCst), Ordering::SeqCst);
                } else {
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    fast_completed.fetch_add(1, Ordering::SeqCst);
                }
                if idx % 2 == 0 {
                    (200, reply(&format!("```\nupdated_{idx:02}\n```")))
                } else {
                    (200, reply(&format!("gen_{idx:02}")))
                }
            }
        }
    })
    .await;

    let client = test_client(&stub.url);
    let opts = RunOptions {
        write: true,
        concurrency,
        ..Default::default()
    };

    let started = Instant::now();
    let results = batch::run(&client, jobs, &opts).await;
    let elapsed = started.elapsed();

    assert_eq!(results.len(), job_count);
    for (i, result) in results.iter().enumerate() {
        assert_eq!(result["id"], json!(format!("job-{i:02}")));
        assert_eq!(result["ok"], json!(true));
        if i % 2 == 0 {
            assert_eq!(result["written"], json!(true));
            let path = dir.path().join(format!("batch_{i:02}.txt"));
            assert_eq!(
                std::fs::read_to_string(&path).unwrap(),
                format!("updated_{i:02}\n")
            );
        } else {
            assert_eq!(result["output"], json!(format!("gen_{i:02}")));
        }
    }

    let before = completed_before_straggler.load(Ordering::SeqCst);
    assert!(
        before >= 10,
        "expected >= 10 fast batch jobs to finish while straggler job 0 was in flight (got {before}; elapsed {elapsed:?})"
    );
    assert!(
        elapsed < Duration::from_millis(620),
        "expected batch straggler run to finish near 500ms floor, took {elapsed:?}"
    );
}

#[tokio::test]
async fn concurrency_zero_and_one_execute_sequentially_in_input_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut jobs = Vec::new();
    for i in 0..4 {
        let path = dir.path().join(format!("seq_{i}.txt"));
        std::fs::write(&path, format!("v{i}\n")).unwrap();
        jobs.push(FileJob {
            path,
            task: FileTask::Edit {
                instruction: format!("seq-marker-{i}"),
                lines: None,
            },
        });
    }

    for concurrency in [0usize, 1usize] {
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));
        let stub = AsyncStub::start({
            let order = Arc::clone(&order);
            move |req| {
                let order = Arc::clone(&order);
                async move {
                    let prompt = user_prompt(&req);
                    let idx = (0..4)
                        .find(|i| prompt.contains(&format!("seq-marker-{i}")))
                        .unwrap();
                    // Earlier jobs take longer; if executed concurrently, later
                    // jobs would start before earlier ones finish.
                    let delay_ms = (4 - idx) as u64 * 15;
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    order.lock().unwrap().push(idx);
                    (200, reply(&format!("```\ndone_{idx}\n```")))
                }
            }
        })
        .await;

        let client = test_client(&stub.url);
        let opts = RunOptions {
            write: false,
            concurrency,
            ..Default::default()
        };

        let report = ops::run_jobs(&client, &jobs, &opts).await;
        assert!(report.ok);
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
    }
}
