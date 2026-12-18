//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ops::{self, DryRunPreview, FileJob, FileTask, RunOptions, VerifyReport};
use crate::provider::Client;
use crate::tasks::{self, GenRequest};

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum RawJob {
    Edit {
        #[serde(default)]
        id: Option<Value>,
        file: PathBuf,
        instruction: String,
        #[serde(default)]
        lines: Option<String>,
        #[serde(default)]
        regex: Option<String>,
        #[serde(default)]
        symbol: Option<String>,
        #[serde(default, alias = "context_files")]
        context: Vec<PathBuf>,
        #[serde(default)]
        max_tokens: Option<u32>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        profile: Option<String>,
        #[serde(default)]
        skip_safety_guards: bool,
    },
    Fill {
        #[serde(default)]
        id: Option<Value>,
        file: PathBuf,
        #[serde(default)]
        marker: Option<String>,
        #[serde(default)]
        hint: Option<String>,
        #[serde(default, alias = "context_files")]
        context: Vec<PathBuf>,
        #[serde(default)]
        max_tokens: Option<u32>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        profile: Option<String>,
    },
    Gen {
        #[serde(default)]
        id: Option<Value>,
        prompt: String,
        #[serde(default)]
        system: Option<String>,
        #[serde(default, alias = "code_only")]
        code: bool,
        #[serde(default)]
        schema: Option<Value>,
        #[serde(default, alias = "context_files")]
        context: Vec<PathBuf>,
        #[serde(default)]
        max_tokens: Option<u32>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        profile: Option<String>,
    },
}

pub enum Job {
    File {
        id: Value,
        job: FileJob,
        context: Vec<PathBuf>,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        profile: Option<String>,
    },
    Gen {
        id: Value,
        req: GenRequest,
        profile: Option<String>,
    },
}

pub struct BatchReport {
    pub results: Vec<Value>,
    pub verify: Option<VerifyReport>,
}

pub async fn parse(input: &str) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for (n, line) in input.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let raw: RawJob =
            serde_json::from_str(line).with_context(|| format!("batch line {}", n + 1))?;
        let default_id = || json!(jobs.len());
        let job = match raw {
            RawJob::Edit {
                id,
                file,
                instruction,
                lines,
                regex,
                symbol,
                context,
                max_tokens,
                temperature,
                profile,
                skip_safety_guards,
            } => {
                if usize::from(lines.is_some())
                    + usize::from(regex.is_some())
                    + usize::from(symbol.is_some())
                    > 1
                {
                    bail!(
                        "batch line {}: specify at most one of `lines`, `regex`, or `symbol`",
                        n + 1
                    );
                }
                Job::File {
                    id: id.unwrap_or_else(default_id),
                    job: FileJob {
                        path: file,
                        task: FileTask::Edit {
                            instruction,
                            lines,
                            regex,
                            symbol,
                            skip_safety_guards,
                        },
                    },
                    context,
                    max_tokens,
                    temperature,
                    profile,
                }
            }
            RawJob::Fill {
                id,
                file,
                marker,
                hint,
                context,
                max_tokens,
                temperature,
                profile,
            } => Job::File {
                id: id.unwrap_or_else(default_id),
                job: FileJob {
                    path: file,
                    task: FileTask::Fill { marker, hint },
                },
                context,
                max_tokens,
                temperature,
                profile,
            },
            RawJob::Gen {
                id,
                prompt,
                system,
                code,
                schema,
                context,
                max_tokens,
                temperature,
                profile,
            } => {
                if code && schema.is_some() {
                    bail!(
                        "batch line {}: `schema` cannot be combined with `code`",
                        n + 1
                    );
                }
                let schema = match schema {
                    None => None,
                    Some(Value::Object(map)) => Some(Value::Object(map)),
                    Some(Value::String(s)) => Some(
                        tasks::load_schema(&s).with_context(|| format!("batch line {}", n + 1))?,
                    ),
                    Some(_) => bail!(
                        "batch line {}: `schema` must be a JSON object or path to a JSON schema file",
                        n + 1
                    ),
                };
                Job::Gen {
                    id: id.unwrap_or_else(default_id),
                    req: GenRequest {
                        prompt,
                        system,
                        context: ops::read_context(&context)
                            .await
                            .with_context(|| format!("batch line {}", n + 1))?,
                        code_only: code,
                        schema,
                        max_tokens,
                        temperature,
                    },
                    profile,
                }
            }
        };
        jobs.push(job);
    }
    Ok(jobs)
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    run_with_report_and_normalized(client, jobs, opts, None).await
}

pub(crate) async fn run_with_report_and_normalized(
    client: &Client,
    jobs: Vec<Job>,
    opts: &RunOptions,
    normalized_file_paths: Option<&[PathBuf]>,
) -> BatchReport {
    let base_per_job = RunOptions {
        verify: None,
        concurrency: 1,
        ..opts.clone()
    };
    // Two jobs writing the same file would race; refuse the later duplicates.
    let mut dup_iter = if opts.write {
        let file_paths: Vec<PathBuf> = jobs
            .iter()
            .filter_map(|j| match j {
                Job::File { job, .. } => Some(job.path.clone()),
                Job::Gen { .. } => None,
            })
            .collect();
        match normalized_file_paths {
            Some(normalized) if normalized.len() == file_paths.len() => {
                ops::duplicate_targets_from_normalized(&file_paths, normalized)
            }
            _ => ops::duplicate_targets(file_paths.iter().map(PathBuf::as_path)).await,
        }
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
    let concurrency = if opts.dry_run { 1 } else { opts.concurrency };
    let outcomes: Vec<(Value, Option<(PathBuf, String)>)> =
        ops::run_unordered_in_order(jobs.into_iter().zip(dups), concurrency, |(job, dup)| {
            let mut per_job = base_per_job.clone();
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
                        profile,
                    } => {
                        let scoped = match profile.as_deref().filter(|p| !p.is_empty()) {
                            Some(p) => match client.with_profile(p) {
                                Ok(c) => Some(c),
                                Err(e) => {
                                    return (
                                        json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                        None,
                                    );
                                }
                            },
                            None => None,
                        };
                        let job_client = scoped.as_ref().unwrap_or(client);
                        if !context.is_empty() {
                            match ops::read_context(&context).await {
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
                        let mut report = ops::run_jobs(job_client, &[job], &per_job).await;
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
                        profile,
                    } => {
                        let scoped = match profile.as_deref().filter(|p| !p.is_empty()) {
                            Some(p) => match client.with_profile(p) {
                                Ok(c) => Some(c),
                                Err(e) => {
                                    return (
                                        json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                        None,
                                    );
                                }
                            },
                            None => None,
                        };
                        let job_client = scoped.as_ref().unwrap_or(client);
                        if !opts.context.is_empty() {
                            req.context.extend(opts.context.iter().cloned());
                        }
                        if req.temperature.is_none() {
                            req.temperature = opts.temperature;
                        }
                        if req.max_tokens.is_none() {
                            req.max_tokens = opts.max_tokens;
                        }
                        let v = if opts.dry_run {
                            let (messages, chat_opts) = tasks::prepare_gen(&req);
                            match job_client.dry_run_charge(&messages, &chat_opts) {
                                Ok(estimate) => json!({
                                    "id": id,
                                    "ok": true,
                                    "dry_run": DryRunPreview {
                                        estimate,
                                        lines: None,
                                        line: None,
                                        messages,
                                    },
                                }),
                                Err(e) => {
                                    json!({ "id": id, "ok": false, "error": format!("{e:#}") })
                                }
                            }
                        } else {
                            match tasks::generate(job_client, &req).await {
                                Ok(r) => json!({
                                    "id": id, "ok": !r.truncated, "output": r.output,
                                    "truncated": r.truncated, "meta": r.meta
                                }),
                                Err(e) => {
                                    json!({ "id": id, "ok": false, "error": format!("{e:#}") })
                                }
                            }
                        };
                        (v, None)
                    }
                }
            }
        })
        .await;

    let mut results = Vec::with_capacity(outcomes.len());
    let mut written_originals: Vec<(PathBuf, String)> = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    let mut written_indices: Vec<(usize, PathBuf)> = Vec::new();
    for (idx, (val, orig)) in outcomes.into_iter().enumerate() {
        results.push(val);
        if let Some((path, content)) = orig {
            if seen_paths.insert(path.clone()) {
                written_originals.push((path.clone(), content));
            }
            written_indices.push((idx, path));
        }
    }

    let verify = if opts.dry_run {
        None
    } else {
        let written: Vec<(&Path, &str)> = written_originals
            .iter()
            .map(|(p, c)| (p.as_path(), c.as_str()))
            .collect();
        ops::verify_and_rollback(opts, &written)
            .await
            .map(|(report, reverted)| {
                for (idx, path) in &written_indices {
                    if reverted.contains(path) {
                        if let Some(obj) = results[*idx].as_object_mut() {
                            obj.insert("written".into(), json!(false));
                            obj.insert("reverted".into(), json!(true));
                        }
                    }
                }
                report
            })
    };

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

    #[tokio::test]
    async fn parses_mixed_jobs() {
        let jobs = parse(
            "# comment\n{\"op\":\"edit\",\"file\":\"a\",\"instruction\":\"x\"}\n\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\"}\n{\"op\":\"fill\",\"file\":\"b\"}",
        )
        .await
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[1], Job::Gen { id, .. } if id == "g"));
    }

    #[tokio::test]
    async fn rejects_missing_fields() {
        assert!(parse("{\"op\":\"edit\",\"file\":\"a\"}").await.is_err());
        assert!(parse("{\"op\":\"nope\"}").await.is_err());
    }

    #[tokio::test]
    async fn parses_gen_options_and_context() {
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
        let jobs = parse(&line).await.unwrap();
        assert_eq!(jobs.len(), 1);
        match &jobs[0] {
            Job::Gen { id, req, profile } => {
                assert_eq!(id, "g1");
                assert_eq!(req.context.len(), 1);
                assert_eq!(req.context[0].1, "context body");
                assert_eq!(req.max_tokens, Some(512));
                assert_eq!(req.temperature, Some(0.25));
                assert_eq!(profile.as_deref(), None);
            }
            _ => panic!("expected Job::Gen"),
        }
    }

    #[tokio::test]
    async fn rejects_missing_gen_context_with_line_number() {
        let line = "\n{\"id\":\"g1\",\"op\":\"gen\",\"prompt\":\"p\",\"context\":[\"/nonexistent/path/ctx.txt\"]}";
        let err = parse(line).await.err().unwrap();
        let msg = format!("{err:#}");
        assert!(msg.contains("batch line 2"), "got: {msg}");
    }

    #[tokio::test]
    async fn rejects_unknown_keys_with_line_number() {
        let cases = [
            (
                "\n{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"line\":\"1:5\"}",
                "batch line 2",
                "line",
            ),
            (
                "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"write\":true}",
                "batch line 1",
                "write",
            ),
            (
                "{\"op\":\"fill\",\"file\":\"a.rs\",\"unknown_key\":1}",
                "batch line 1",
                "unknown_key",
            ),
        ];
        for (input, expected_line, expected_key) in cases {
            let err = parse(input).await.err().unwrap();
            let msg = format!("{err:#}");
            assert!(msg.contains(expected_line), "got: {msg}");
            assert!(msg.contains(expected_key), "got: {msg}");
        }
    }

    #[tokio::test]
    async fn rejects_op_mismatched_keys_with_line_number() {
        let cases = [
            (
                "{\"op\":\"gen\",\"prompt\":\"p\",\"lines\":\"1:5\"}",
                "batch line 1",
                "lines",
            ),
            (
                "# comment\n{\"op\":\"fill\",\"file\":\"a.rs\",\"lines\":\"1:5\"}",
                "batch line 2",
                "lines",
            ),
            (
                "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"prompt\":\"p\"}",
                "batch line 1",
                "prompt",
            ),
            (
                "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"code_only\":true}",
                "batch line 1",
                "code_only",
            ),
        ];
        for (input, expected_line, expected_key) in cases {
            let err = parse(input).await.err().unwrap();
            let msg = format!("{err:#}");
            assert!(msg.contains(expected_line), "got: {msg}");
            assert!(msg.contains(expected_key), "got: {msg}");
        }
    }

    #[tokio::test]
    async fn rejects_mistyped_values_with_line_number() {
        let cases = [
            "{\"op\":\"gen\",\"prompt\":\"p\",\"code\":\"true\"}",
            "{\"op\":\"gen\",\"prompt\":\"p\",\"max_tokens\":\"512\"}",
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"lines\":[1,2]}",
            "{\"op\":\"fill\",\"file\":\"a.rs\",\"context\":\"ref.rs\"}",
        ];
        for input in cases {
            let err = parse(input).await.err().unwrap();
            let msg = format!("{err:#}");
            assert!(msg.contains("batch line 1"), "got: {msg}");
        }
    }

    #[tokio::test]
    async fn accepts_code_only_and_context_files_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let ctx_path = dir.path().join("ctx.txt");
        std::fs::write(&ctx_path, "ctx").unwrap();
        let input = [
            json!({"op": "edit", "file": "a.rs", "instruction": "x", "context_files": [&ctx_path]}),
            json!({"op": "fill", "file": "b.rs", "context_files": [&ctx_path]}),
            json!({"op": "gen", "prompt": "p", "code_only": true, "context_files": [&ctx_path]}),
        ]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        let jobs = parse(&input).await.unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(
            matches!(&jobs[0], Job::File { context, .. } if context == std::slice::from_ref(&ctx_path))
        );
        assert!(
            matches!(&jobs[1], Job::File { context, .. } if context == std::slice::from_ref(&ctx_path))
        );
        assert!(matches!(
            &jobs[2],
            Job::Gen { req, .. } if req.code_only && req.context.len() == 1
        ));
    }

    #[tokio::test]
    async fn run_merges_opts_fallbacks_for_gen_jobs() {
        let (client, recorded) = crate::test_support::mock_client("ok");

        let jobs = parse(
            "{\"id\":\"fallback\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
             {\"id\":\"override\",\"op\":\"gen\",\"prompt\":\"p2\",\"temperature\":0.9,\"max_tokens\":128}",
        )
        .await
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

    #[tokio::test]
    async fn run_with_report_reverts_all_written_files_concurrently_on_failed_verify() {
        use std::collections::BTreeMap;
        use std::time::Duration;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        use crate::config::Provider;
        use crate::provider::Ledger;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let resp = json!({
                "model": "stub",
                "choices": [{ "message": { "role": "assistant", "content": "updated\n" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
            })
            .to_string();
            let http = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{resp}",
                resp.len()
            );
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let http = http.clone();
                tokio::spawn(async move {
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
                    let _ = reader.read_exact(&mut body).await;
                    let _ = stream.write_all(http.as_bytes()).await;
                });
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
            timeout_secs: Some(30),
            request_usage_cost: false,
        };
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None));

        let dir = tempfile::tempdir().unwrap();
        let mut paths = Vec::new();
        let mut jobs = Vec::new();
        for i in 0..12 {
            let p = dir.path().join(format!("batch-{i:02}.txt"));
            std::fs::write(&p, format!("original-{i}\n")).unwrap();
            paths.push(p.clone());
            jobs.push(Job::File {
                id: json!(format!("job-{i}")),
                job: FileJob {
                    path: p,
                    task: FileTask::Edit {
                        instruction: "update".into(),
                        lines: None,
                        regex: None,
                        symbol: None,
                        skip_safety_guards: false,
                    },
                },
                context: Vec::new(),
                max_tokens: None,
                temperature: None,
                profile: None,
            });
        }

        let opts = RunOptions {
            write: true,
            verify: Some("exit 1".into()),
            verify_timeout: Duration::from_secs(10),
            concurrency: 4,
            ..Default::default()
        };

        let report = run_with_report(&client, jobs, &opts).await;
        assert!(!report.verify.as_ref().unwrap().passed);
        assert_eq!(report.results.len(), 12);
        for (i, (p, val)) in paths.iter().zip(report.results.iter()).enumerate() {
            assert_eq!(val["id"], format!("job-{i}"));
            assert_eq!(val["ok"], true);
            assert_eq!(val["written"], false);
            assert_eq!(val["reverted"], true);
            assert_eq!(
                std::fs::read_to_string(p).unwrap(),
                format!("original-{i}\n")
            );
        }
    }

    #[tokio::test]
    async fn parses_profile_for_all_ops() {
        let jobs = parse(
            "{\"id\":\"e\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"profile\":\"fast\"}\n\
             {\"id\":\"f\",\"op\":\"fill\",\"file\":\"b.rs\",\"profile\":\"careful\"}\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\",\"profile\":\"fast\"}",
        )
        .await
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[0], Job::File { profile: Some(p), .. } if p == "fast"));
        assert!(matches!(&jobs[1], Job::File { profile: Some(p), .. } if p == "careful"));
        assert!(matches!(&jobs[2], Job::Gen { profile: Some(p), .. } if p == "fast"));
    }

    #[tokio::test]
    async fn run_resolves_per_job_profiles_and_isolates_unknown_profile() {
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
            for _ in 0..3 {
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

        let mut extra = BTreeMap::new();
        extra.insert("steps".into(), toml::Value::Integer(32));
        extra.insert("threshold".into(), toml::Value::Float(0.9));
        let mut fast = BTreeMap::new();
        fast.insert("steps".into(), toml::Value::Integer(8));
        fast.insert("block_length".into(), toml::Value::Integer(4));
        let mut careful = BTreeMap::new();
        careful.insert("steps".into(), toml::Value::Integer(64));
        let mut profiles = BTreeMap::new();
        profiles.insert("fast".into(), fast);
        profiles.insert("careful".into(), careful);

        let provider = Provider {
            base_url: url,
            model: "stub".into(),
            api_key_env: None,
            diffusion: true,
            price_in_per_mtok: None,
            price_out_per_mtok: None,
            extra,
            profiles,
            timeout_secs: None,
            request_usage_cost: false,
        };
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None))
            .with_profile("fast")
            .unwrap();

        let jobs = parse(
            "{\"id\":\"inherited\",\"op\":\"gen\",\"prompt\":\"p1\"}\n\
             {\"id\":\"careful\",\"op\":\"gen\",\"prompt\":\"p2\",\"profile\":\"careful\"}\n\
             {\"id\":\"bad\",\"op\":\"gen\",\"prompt\":\"p3\",\"profile\":\"turbo\"}\n\
             {\"id\":\"empty\",\"op\":\"gen\",\"prompt\":\"p4\",\"profile\":\"\"}",
        )
        .await
        .unwrap();
        let opts = RunOptions {
            concurrency: 1,
            ..Default::default()
        };

        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 4);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[1]["ok"], true);
        assert_eq!(results[2]["ok"], false);
        assert!(results[2]["error"]
            .as_str()
            .unwrap()
            .contains("unknown profile `turbo`"));
        assert_eq!(results[3]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        // Job 0 inherits startup `fast`.
        assert_eq!(reqs[0]["steps"], 8);
        assert_eq!(reqs[0]["block_length"], 4);
        assert_eq!(reqs[0]["threshold"], 0.9);
        // Job 1 switches to `careful` without leaking `block_length` from `fast`.
        assert_eq!(reqs[1]["steps"], 64);
        assert!(reqs[1].get("block_length").is_none());
        assert_eq!(reqs[1]["threshold"], 0.9);
        // Job 3 has empty profile -> falls back to startup `fast`.
        assert_eq!(reqs[2]["steps"], 8);
        assert_eq!(reqs[2]["block_length"], 4);
    }

    #[tokio::test]
    async fn parses_regex_and_symbol_and_rejects_conflicting_selectors() {
        let jobs = parse(
            "{\"id\":\"r\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"regex\":\"foo\"}\n\
             {\"id\":\"s\",\"op\":\"edit\",\"file\":\"b.rs\",\"instruction\":\"y\",\"symbol\":\"bar\"}",
        )
        .await
        .unwrap();
        assert_eq!(jobs.len(), 2);
        assert!(matches!(
            &jobs[0],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        lines: None,
                        regex: Some(r),
                        symbol: None,
                        ..
                    },
                    ..
                },
                ..
            } if r == "foo"
        ));
        assert!(matches!(
            &jobs[1],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        lines: None,
                        regex: None,
                        symbol: Some(s),
                        ..
                    },
                    ..
                },
                ..
            } if s == "bar"
        ));
        let err = parse(
            "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"lines\":\"1:2\",\"regex\":\"foo\"}",
        )
        .await
        .err()
        .unwrap()
        .to_string();
        assert!(
            err.contains("batch line 1") && err.contains("at most one"),
            "got: {err}"
        );
    }

    #[tokio::test]
    async fn parses_gen_schema_object_and_file_and_rejects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let schema_path = dir.path().join("user.schema.json");
        std::fs::write(
            &schema_path,
            r#"{"type":"object","properties":{"name":{"type":"string"}}}"#,
        )
        .unwrap();

        let input = format!(
            "{}\n{}",
            json!({"id": "obj", "op": "gen", "prompt": "p", "schema": {"type": "object"}}),
            json!({"id": "file", "op": "gen", "prompt": "p", "schema": schema_path}),
        );
        let jobs = parse(&input).await.unwrap();
        assert_eq!(jobs.len(), 2);
        match &jobs[0] {
            Job::Gen { req, .. } => assert_eq!(req.schema, Some(json!({"type": "object"}))),
            _ => panic!("expected Job::Gen"),
        }
        match &jobs[1] {
            Job::Gen { req, .. } => {
                assert_eq!(
                    req.schema.as_ref().unwrap()["properties"]["name"]["type"],
                    "string"
                );
            }
            _ => panic!("expected Job::Gen"),
        }

        let conflict = parse(
            &json!({"op": "gen", "prompt": "p", "code": true, "schema": {"type": "object"}})
                .to_string(),
        )
        .await
        .err()
        .unwrap()
        .to_string();
        assert!(
            conflict.contains("batch line 1") && conflict.contains("schema"),
            "got: {conflict}"
        );

        let bad_type = parse(&json!({"op": "gen", "prompt": "p", "schema": [1, 2]}).to_string())
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(
            bad_type.contains("batch line 1") && bad_type.contains("JSON object"),
            "got: {bad_type}"
        );
    }

    #[tokio::test]
    async fn parses_skip_safety_guards_on_edit_and_rejects_on_other_ops() {
        let jobs = parse(
            "{\"id\":\"a\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\"}\n\
             {\"id\":\"b\",\"op\":\"edit\",\"file\":\"b.rs\",\"instruction\":\"y\",\"skip_safety_guards\":true}",
        )
        .await
        .unwrap();
        assert!(matches!(
            &jobs[0],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        skip_safety_guards: false,
                        ..
                    },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            &jobs[1],
            Job::File {
                job: FileJob {
                    task: FileTask::Edit {
                        skip_safety_guards: true,
                        ..
                    },
                    ..
                },
                ..
            }
        ));
        assert!(
            parse("{\"op\":\"fill\",\"file\":\"a.rs\",\"skip_safety_guards\":true}")
                .await
                .is_err()
        );
        assert!(
            parse("{\"op\":\"gen\",\"prompt\":\"p\",\"skip_safety_guards\":true}")
                .await
                .is_err()
        );
    }
}
