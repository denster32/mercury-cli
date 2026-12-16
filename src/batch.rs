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

use crate::ops::{self, FileJob, FileReport, FileTask, RunOptions, VerifyReport};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};
use crate::tx::{Transaction, TransactionReport};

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
    pub transaction: Option<TransactionReport>,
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

enum JobOutcome {
    File { id: Value, report: Box<FileReport> },
    Error(Value),
    Gen(Value),
}

/// Run all jobs and optionally verify + roll back all written files via a
/// durable transaction journal if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    // Compute all job outputs concurrently without mutating disk yet.
    let base_per_job = RunOptions {
        write: false,
        verify: None,
        concurrency: 1,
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
    let mut outcomes: Vec<JobOutcome> = ops::run_unordered_in_order(
        jobs.into_iter().zip(dups),
        opts.concurrency,
        |(job, dup)| {
            let mut per_job = base_per_job.clone();
            async move {
                match job {
                    Job::File { id, .. } if dup.is_some() => JobOutcome::Error(
                        json!({ "id": id, "ok": false, "error": dup.map(|e| e.to_string()) }),
                    ),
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
                                    return JobOutcome::Error(
                                        json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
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
                        let mut report = ops::run_jobs(client, &[job], &per_job).await;
                        let file = report.files.remove(0);
                        JobOutcome::File {
                            id,
                            report: Box::new(file),
                        }
                    }
                    Job::Gen { id, mut req } => {
                        if !opts.context.is_empty() {
                            req.context.extend(opts.context.iter().cloned());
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
                        JobOutcome::Gen(v)
                    }
                }
            }
        },
    )
    .await;

    let mut verify = None;
    let mut transaction = None;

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

                            if let Some(cmd) = &opts.verify {
                                if any_written {
                                    let report = ops::run_verify(cmd, opts.verify_timeout).await;
                                    if !report.passed {
                                        let rollback_outcomes = tx.rollback().await;
                                        for (entry_idx, res) in rollback_outcomes {
                                            let outcome_idx = changed_indices[entry_idx];
                                            if let JobOutcome::File { report, .. } =
                                                &mut outcomes[outcome_idx]
                                            {
                                                match res {
                                                    Ok(()) => {
                                                        report.written = false;
                                                        report.reverted = true;
                                                    }
                                                    Err(err_msg) => {
                                                        report.written = true;
                                                        report.reverted = false;
                                                        report.ok = false;
                                                        report.revert_error = Some(err_msg.clone());
                                                        report.error = Some(format!(
                                                            "rollback failed: {err_msg}"
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                        let tx_report = tx.report();
                                        if !tx_report.rollback_incomplete {
                                            tx.cleanup().await;
                                        }
                                        transaction = Some(tx_report);
                                    } else {
                                        if all_writes_ok {
                                            tx.commit_and_cleanup().await;
                                        }
                                        transaction = Some(tx.report());
                                    }
                                    verify = Some(report);
                                } else {
                                    tx.cleanup().await;
                                }
                            } else if all_writes_ok {
                                tx.commit_and_cleanup().await;
                                transaction = Some(tx.report());
                            } else if !any_written {
                                tx.cleanup().await;
                            } else {
                                transaction = Some(tx.report());
                            }
                        }
                    }
                }
            }
        }
    }

    let retained_tx = transaction
        .as_ref()
        .filter(|t| t.rollback_incomplete || t.recovery_command.is_some());

    let results = outcomes
        .into_iter()
        .map(|o| match o {
            JobOutcome::File { id, report } => {
                let mut v = serde_json::to_value(&report).unwrap_or_default();
                v["id"] = id;
                if let Some(tx_report) = retained_tx {
                    if let Ok(tx_val) = serde_json::to_value(tx_report) {
                        v["transaction"] = tx_val;
                    }
                }
                v
            }
            JobOutcome::Error(v) | JobOutcome::Gen(v) => v,
        })
        .collect();

    BatchReport {
        results,
        verify,
        transaction,
    }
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
