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

use anyhow::{anyhow, bail, Context, Result};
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
                tasks::validate_edit_selectors(
                    lines.as_deref(),
                    regex.as_deref(),
                    symbol.as_deref(),
                )
                .map_err(|e| anyhow!("batch line {}: {e}", n + 1))?;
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

enum PreparedItem {
    File {
        id: Value,
        path: PathBuf,
        report: Box<ops::FileReport>,
    },
    Done(Value),
}

pub(crate) struct PreparedBatch {
    items: Vec<PreparedItem>,
}

impl PreparedBatch {
    pub(crate) fn has_changes(&self) -> bool {
        self.items.iter().any(|item| {
            matches!(
                item,
                PreparedItem::File { report, .. } if report.ok && report.changed
            )
        })
    }

    pub(crate) fn changed_paths(&self) -> Vec<PathBuf> {
        self.items
            .iter()
            .filter_map(|item| match item {
                PreparedItem::File { path, report, .. } if report.ok && report.changed => {
                    Some(path.clone())
                }
                _ => None,
            })
            .collect()
    }

    pub(crate) fn into_report(self) -> BatchReport {
        BatchReport {
            results: self.into_results(),
            verify: None,
        }
    }

    fn into_results(self) -> Vec<Value> {
        self.items
            .into_iter()
            .map(|item| match item {
                PreparedItem::File { id, report, .. } => {
                    let mut v = serde_json::to_value(&report).unwrap_or_default();
                    v["id"] = id;
                    v
                }
                PreparedItem::Done(v) => v,
            })
            .collect()
    }
}

/// Phase 1: run all file-job inference and `Job::Gen` calls concurrently without writing to disk.
pub(crate) async fn prepare(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> PreparedBatch {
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
        ops::duplicate_targets(file_paths.iter().map(PathBuf::as_path)).await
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
    let items: Vec<PreparedItem> =
        ops::run_unordered_in_order(jobs.into_iter().zip(dups), concurrency, |(job, dup)| {
            let mut per_job = base_per_job.clone();
            async move {
                match job {
                    Job::File { id, .. } if dup.is_some() => PreparedItem::Done(
                        json!({ "id": id, "ok": false, "error": dup.map(|e| e.to_string()) }),
                    ),
                    Job::File {
                        id,
                        job,
                        context,
                        max_tokens,
                        temperature,
                        profile,
                    } => {
                        let job_client = match client.with_optional_profile(profile.as_deref()) {
                            Ok(c) => c,
                            Err(e) => {
                                return PreparedItem::Done(
                                    json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                );
                            }
                        };
                        if !context.is_empty() {
                            match ops::read_context(&context).await {
                                Ok(ctx) => per_job.context.extend(ctx),
                                Err(e) => {
                                    return PreparedItem::Done(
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
                        let path = job.path.clone();
                        let mut prepared = ops::prepare_jobs(&job_client, &[job], &per_job).await;
                        let report = prepared.files.remove(0);
                        PreparedItem::File {
                            id,
                            path,
                            report: Box::new(report),
                        }
                    }
                    Job::Gen {
                        id,
                        mut req,
                        profile,
                    } => {
                        let job_client = match client.with_optional_profile(profile.as_deref()) {
                            Ok(c) => c,
                            Err(e) => {
                                return PreparedItem::Done(
                                    json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                                );
                            }
                        };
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
                            match tasks::generate(&job_client, &req).await {
                                Ok(r) => json!({
                                    "id": id, "ok": !r.truncated, "output": r.output,
                                    "truncated": r.truncated, "meta": r.meta
                                }),
                                Err(e) => {
                                    json!({ "id": id, "ok": false, "error": format!("{e:#}") })
                                }
                            }
                        };
                        PreparedItem::Done(v)
                    }
                }
            }
        })
        .await;

    PreparedBatch { items }
}

/// Phase 2: optionally check file freshness, write changed files atomically,
/// run `verify`, and roll back written files on verification failure.
pub(crate) async fn commit(
    mut prepared: PreparedBatch,
    opts: &RunOptions,
    check_stale: bool,
) -> BatchReport {
    let mut verify = None;
    if opts.write && !opts.dry_run {
        if check_stale {
            let mut any_stale = false;
            for item in &mut prepared.items {
                if let PreparedItem::File { path, report, .. } = item {
                    if report.ok && report.changed {
                        if let Some(err) = ops::check_file_stale(path, report.original()).await {
                            report.ok = false;
                            report.error = Some(err);
                            any_stale = true;
                        }
                    }
                }
            }
            if any_stale && opts.verify.is_some() {
                return prepared.into_report();
            }
        }

        let mut written_originals: Vec<(PathBuf, String)> = Vec::new();
        let mut seen_paths: HashSet<PathBuf> = HashSet::new();
        for item in &mut prepared.items {
            if let PreparedItem::File { path, report, .. } = item {
                if report.ok && report.changed {
                    let content = report.new_content.as_deref().unwrap_or_default();
                    match ops::write_atomic(path, content).await {
                        Ok(()) => {
                            report.written = true;
                            if let Some(orig) = report.original() {
                                if seen_paths.insert(path.clone()) {
                                    written_originals.push((path.clone(), orig.to_string()));
                                }
                            }
                        }
                        Err(e) => {
                            report.ok = false;
                            report.error = Some(format!("{e:#}"));
                        }
                    }
                }
            }
        }

        let verify_outcome = {
            let written: Vec<(&Path, &str)> = written_originals
                .iter()
                .map(|(p, c)| (p.as_path(), c.as_str()))
                .collect();
            ops::verify_and_rollback(opts, &written).await
        };
        if let Some((report, reverted)) = verify_outcome {
            for item in &mut prepared.items {
                if let PreparedItem::File {
                    path, report: file, ..
                } = item
                {
                    if file.written && reverted.contains(path) {
                        file.written = false;
                        file.reverted = true;
                    }
                }
            }
            verify = Some(report);
        }
    }

    BatchReport {
        results: prepared.into_results(),
        verify,
    }
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    let prepared = prepare(client, jobs, opts).await;
    commit(prepared, opts, false).await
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
        use std::time::Duration;

        use crate::provider::Ledger;
        use crate::test_support::{stub_provider, MockServer};

        let server = MockServer::start_ok("updated\n");
        let mut provider = stub_provider(&server.url);
        provider.timeout_secs = Some(30);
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

        use crate::provider::Ledger;
        use crate::test_support::{stub_provider, MockServer};

        let server = MockServer::start_ok("ok");
        let recorded = server.recorded;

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

        let mut provider = stub_provider(&server.url);
        provider.extra = extra;
        provider.profiles = profiles;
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
