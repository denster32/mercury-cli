//! `mercury batch`: fan many small jobs out concurrently from a JSONL file or MCP.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{json, Value};

use crate::contract::{self, BatchJobSpec, BatchRequestSpec, BatchTask, TaskOverrides};
use crate::ops::{self, FileJob, FileReport, FileTask, RunOptions, VerifyReport};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

/// Structured result of a batch run, shared by CLI `mercury batch` and MCP `mercury_batch`.
#[derive(Debug, Clone, Serialize)]
pub struct BatchReport {
    pub ok: bool,
    pub results: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<VerifyReport>,
    #[serde(skip)]
    pub succeeded: usize,
    #[serde(skip)]
    pub any_truncated: bool,
}

impl BatchReport {
    pub fn exit_code(&self) -> u8 {
        let verify_failed = self.verify.as_ref().is_some_and(|v| !v.passed);
        contract::classify_exit_code(
            self.results.len(),
            self.succeeded,
            self.any_truncated,
            verify_failed,
        )
    }
}

/// Deserialize JSONL lines directly into the canonical `BatchJobSpec` contract.
pub fn parse(input: &str) -> Result<Vec<BatchJobSpec>> {
    let mut jobs = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let mut spec: BatchJobSpec =
            serde_json::from_str(line).with_context(|| format!("batch line {}", n + 1))?;
        if spec.id.is_none() {
            spec.id = Some(json!(jobs.len()));
        }
        jobs.push(spec);
    }
    Ok(jobs)
}

enum JobOutcome {
    File {
        id: Value,
        report: Box<FileReport>,
    },
    Gen {
        ok: bool,
        truncated: bool,
        value: Value,
    },
}

fn job_options(base: &RunOptions, overrides: &TaskOverrides) -> Result<RunOptions> {
    let mut context = base.context.clone();
    context.extend(ops::read_context(&overrides.context_files)?);
    Ok(RunOptions {
        write: false,
        verify: None,
        verify_timeout: base.verify_timeout,
        concurrency: 1,
        context,
        temperature: overrides.temperature.or(base.temperature),
        max_tokens: overrides.max_tokens.or(base.max_tokens),
    })
}

async fn run_one_job(
    client: &Client,
    index: usize,
    spec: BatchJobSpec,
    base: &RunOptions,
) -> JobOutcome {
    let id = spec.id.unwrap_or_else(|| json!(index));
    match spec.task {
        BatchTask::Edit(edit) => match job_options(base, &edit.overrides) {
            Ok(opts) => {
                let job = FileJob {
                    path: edit.file,
                    task: FileTask::Edit {
                        instruction: edit.instruction,
                        lines: edit.lines,
                    },
                };
                let report = ops::run_one(client, &job, &opts).await;
                JobOutcome::File {
                    id,
                    report: Box::new(report),
                }
            }
            Err(e) => JobOutcome::Gen {
                ok: false,
                truncated: false,
                value: json!({
                    "id": id,
                    "path": edit.file.display().to_string(),
                    "ok": false,
                    "changed": false,
                    "written": false,
                    "error": format!("{e:#}")
                }),
            },
        },
        BatchTask::Fill(fill) => match job_options(base, &fill.overrides) {
            Ok(opts) => {
                let job = FileJob {
                    path: fill.file,
                    task: FileTask::Fill {
                        marker: fill.marker,
                        hint: fill.hint,
                    },
                };
                let report = ops::run_one(client, &job, &opts).await;
                JobOutcome::File {
                    id,
                    report: Box::new(report),
                }
            }
            Err(e) => JobOutcome::Gen {
                ok: false,
                truncated: false,
                value: json!({
                    "id": id,
                    "path": fill.file.display().to_string(),
                    "ok": false,
                    "changed": false,
                    "written": false,
                    "error": format!("{e:#}")
                }),
            },
        },
        BatchTask::Gen(gen_spec) => {
            let mut context = base.context.clone();
            if let Err(e) = ops::read_context(&gen_spec.overrides.context_files)
                .map(|extra| context.extend(extra))
            {
                return JobOutcome::Gen {
                    ok: false,
                    truncated: false,
                    value: json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                };
            }
            let req = GenRequest {
                prompt: gen_spec.prompt,
                system: gen_spec.system,
                context,
                code_only: gen_spec.code_only,
                max_tokens: gen_spec.overrides.max_tokens.or(base.max_tokens),
                temperature: gen_spec.overrides.temperature.or(base.temperature),
            };
            match tasks::generate(client, &req).await {
                Ok(r) => {
                    let ok = !r.truncated;
                    let truncated = r.truncated;
                    let value = json!({
                        "id": id,
                        "ok": ok,
                        "output": r.output,
                        "truncated": r.truncated,
                        "meta": r.meta
                    });
                    JobOutcome::Gen {
                        ok,
                        truncated,
                        value,
                    }
                }
                Err(e) => JobOutcome::Gen {
                    ok: false,
                    truncated: false,
                    value: json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                },
            }
        }
    }
}

/// Shared core dispatcher for `batch` across CLI and MCP.
pub async fn dispatch_batch(
    client: &Client,
    spec: BatchRequestSpec,
    base: &RunOptions,
) -> BatchReport {
    let default_timeout = if base.verify_timeout.is_zero() {
        Duration::from_secs(contract::DEFAULT_VERIFY_TIMEOUT_SECS)
    } else {
        base.verify_timeout
    };
    let write = spec.apply.effective_write();
    let verify_timeout = spec.apply.effective_timeout(default_timeout);
    let opts = RunOptions {
        write,
        verify: spec.apply.verify,
        verify_timeout,
        ..base.clone()
    };
    run(client, spec.jobs, &opts).await
}

/// Run all jobs concurrently in input order, optionally write all changed files
/// atomically, run `opts.verify` once after writes, and revert every written
/// file if verification fails.
pub async fn run(client: &Client, jobs: Vec<BatchJobSpec>, opts: &RunOptions) -> BatchReport {
    let write = opts.write || opts.verify.is_some();
    // Two jobs writing the same file would race; refuse the later duplicates.
    let mut dup_iter = if write {
        ops::duplicate_targets(jobs.iter().filter_map(|j| match &j.task {
            BatchTask::Edit(e) => Some(e.file.as_path()),
            BatchTask::Fill(f) => Some(f.file.as_path()),
            BatchTask::Gen(_) => None,
        }))
    } else {
        Vec::new()
    }
    .into_iter();
    let dups: Vec<Option<ops::DuplicateTargetError>> = jobs
        .iter()
        .map(|j| match &j.task {
            BatchTask::Edit(_) | BatchTask::Fill(_) => dup_iter.next().flatten(),
            BatchTask::Gen(_) => None,
        })
        .collect();

    let mut outcomes: Vec<JobOutcome> = ops::run_unordered_in_order(
        jobs.into_iter().enumerate().zip(dups),
        opts.concurrency,
        |((idx, spec), dup)| async move {
            if let Some(err) = dup {
                let id = spec.id.unwrap_or_else(|| json!(idx));
                let path = match &spec.task {
                    BatchTask::Edit(e) => e.file.display().to_string(),
                    BatchTask::Fill(f) => f.file.display().to_string(),
                    BatchTask::Gen(_) => String::new(),
                };
                return JobOutcome::Gen {
                    ok: false,
                    truncated: false,
                    value: json!({
                        "id": id,
                        "path": path,
                        "ok": false,
                        "changed": false,
                        "written": false,
                        "error": err.to_string(),
                    }),
                };
            }
            run_one_job(client, idx, spec, opts).await
        },
    )
    .await;

    let mut originals: HashMap<PathBuf, String> = HashMap::new();
    let mut any_written = false;

    if write {
        for outcome in &mut outcomes {
            if let JobOutcome::File { report, .. } = outcome {
                if report.ok && report.changed {
                    let path = PathBuf::from(&report.path);
                    if let Some(orig) = report.original() {
                        originals
                            .entry(path.clone())
                            .or_insert_with(|| orig.to_string());
                    }
                    let content = report.new_content.as_deref().unwrap_or_default();
                    match ops::write_atomic(&path, content).await {
                        Ok(()) => {
                            report.written = true;
                            any_written = true;
                        }
                        Err(e) => {
                            report.ok = false;
                            report.error = Some(format!("{e:#}"));
                        }
                    }
                }
            }
        }
    }

    let mut verify = None;
    if write {
        if let Some(cmd) = &opts.verify {
            if any_written {
                let timeout = if opts.verify_timeout.is_zero() {
                    Duration::from_secs(contract::DEFAULT_VERIFY_TIMEOUT_SECS)
                } else {
                    opts.verify_timeout
                };
                let report = ops::run_verify(cmd, timeout).await;
                if !report.passed {
                    let mut reverted_paths = HashSet::new();
                    for (path, original) in &originals {
                        if ops::write_atomic(path, original).await.is_ok() {
                            reverted_paths.insert(path.clone());
                        }
                    }
                    for outcome in &mut outcomes {
                        if let JobOutcome::File { report: f, .. } = outcome {
                            if f.written && reverted_paths.contains(Path::new(&f.path)) {
                                f.written = false;
                                f.reverted = true;
                            }
                        }
                    }
                }
                verify = Some(report);
            }
        }
    }

    let mut results = Vec::with_capacity(outcomes.len());
    let mut succeeded = 0usize;
    let mut any_truncated = false;
    for outcome in outcomes {
        match outcome {
            JobOutcome::File { id, report } => {
                if report.ok {
                    succeeded += 1;
                }
                if report.truncated {
                    any_truncated = true;
                }
                let mut v = serde_json::to_value(&report).unwrap_or_default();
                v["id"] = id;
                results.push(v);
            }
            JobOutcome::Gen {
                ok,
                truncated,
                value,
            } => {
                if ok {
                    succeeded += 1;
                }
                if truncated {
                    any_truncated = true;
                }
                results.push(value);
            }
        }
    }

    let verify_passed = verify.as_ref().is_none_or(|v| v.passed);
    let ok = succeeded == results.len() && !any_truncated && verify_passed;

    BatchReport {
        ok,
        results,
        verify,
        succeeded,
        any_truncated,
    }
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
        assert!(matches!(
            &jobs[1],
            BatchJobSpec {
                id: Some(id),
                task: BatchTask::Gen(_),
            } if id == "g"
        ));
    }

    #[test]
    fn rejects_missing_fields() {
        assert!(parse("{\"op\":\"edit\",\"file\":\"a\"}").is_err());
        assert!(parse("{\"op\":\"nope\"}").is_err());
    }

    #[test]
    fn parses_per_job_context_and_sampling_options() {
        let jobs = parse(
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"context\":[\"ref.rs\"],\"max_tokens\":200,\"temperature\":0.3}\n\
             {\"op\":\"fill\",\"file\":\"b.rs\",\"context_files\":[\"types.rs\"],\"max_tokens\":150,\"temperature\":0.1}\n\
             {\"op\":\"gen\",\"prompt\":\"p\",\"context\":[\"ctx.rs\"],\"max_tokens\":100,\"temperature\":0.7,\"code\":true}",
        )
        .unwrap();
        assert_eq!(jobs.len(), 3);
        match &jobs[0].task {
            BatchTask::Edit(e) => {
                assert_eq!(e.overrides.context_files, vec![PathBuf::from("ref.rs")]);
                assert_eq!(e.overrides.max_tokens, Some(200));
                assert_eq!(e.overrides.temperature, Some(0.3));
            }
            _ => panic!("expected edit"),
        }
        match &jobs[1].task {
            BatchTask::Fill(f) => {
                assert_eq!(f.overrides.context_files, vec![PathBuf::from("types.rs")]);
                assert_eq!(f.overrides.max_tokens, Some(150));
                assert_eq!(f.overrides.temperature, Some(0.1));
            }
            _ => panic!("expected fill"),
        }
        match &jobs[2].task {
            BatchTask::Gen(g) => {
                assert_eq!(g.overrides.context_files, vec![PathBuf::from("ctx.rs")]);
                assert_eq!(g.overrides.max_tokens, Some(100));
                assert_eq!(g.overrides.temperature, Some(0.7));
                assert!(g.code_only);
            }
            _ => panic!("expected gen"),
        }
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

        let report = run(&client, jobs, &opts).await;
        assert_eq!(report.results.len(), 2);
        assert_eq!(report.results[0]["ok"], true);
        assert_eq!(report.results[1]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-5);
        assert_eq!(reqs[0]["max_tokens"], 256);
        assert!((reqs[1]["temperature"].as_f64().unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(reqs[1]["max_tokens"], 128);
    }
}
