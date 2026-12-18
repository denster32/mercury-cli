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
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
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
        context: Vec<PathBuf>,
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
                context: raw.context,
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

type ContextCache = HashMap<PathBuf, Result<Arc<(String, String)>, String>>;

async fn load_context_cache<F, Fut>(
    jobs: &[Job],
    dups: &[Option<ops::DuplicateTargetError>],
    mut read_file: F,
) -> ContextCache
where
    F: FnMut(PathBuf) -> Fut,
    Fut: std::future::Future<Output = std::io::Result<String>>,
{
    let mut cache: ContextCache = HashMap::new();
    for (job, dup) in jobs.iter().zip(dups) {
        let paths = match job {
            Job::File { context, .. } if dup.is_none() => context,
            Job::File { .. } => continue,
            Job::Gen { context, .. } => context,
        };
        for path in paths {
            if cache.contains_key(path) {
                continue;
            }
            let entry = read_file(path.clone())
                .await
                .map(|body| Arc::new((path.display().to_string(), body)))
                .with_context(|| format!("reading context file {}", path.display()))
                .map_err(|e| format!("{e:#}"));
            cache.insert(path.clone(), entry);
        }
    }
    cache
}

fn push_cached_context<'a>(
    out: &mut Vec<(&'a str, &'a str)>,
    paths: &[PathBuf],
    cache: &'a ContextCache,
) -> Result<(), String> {
    for path in paths {
        match cache.get(path) {
            Some(Ok(entry)) => out.push((entry.0.as_str(), entry.1.as_str())),
            Some(Err(err)) => return Err(err.clone()),
            None => {
                return Err(format!(
                    "reading context file {}: missing from batch context cache",
                    Path::new(path).display()
                ));
            }
        }
    }
    Ok(())
}

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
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
    let context_cache = load_context_cache(&jobs, &dups, tokio::fs::read_to_string).await;
    let context_cache = &context_cache;
    let outcomes: Vec<(Value, Option<(PathBuf, String)>)> = ops::run_unordered_in_order(
        jobs.into_iter().zip(dups),
        opts.concurrency,
        |(job, dup)| async move {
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
                    let mut ctx = Vec::with_capacity(opts.context.len() + context.len());
                    ctx.extend(opts.context.iter().map(|(p, b)| (p.as_str(), b.as_str())));
                    if let Err(err) = push_cached_context(&mut ctx, &context, context_cache) {
                        return (json!({ "id": id, "ok": false, "error": err }), None);
                    }
                    let path = job.path.clone();
                    let file = ops::run_job_with_context(
                        client,
                        &job,
                        &ctx,
                        opts.write,
                        temperature.or(opts.temperature),
                        max_tokens.or(opts.max_tokens),
                    )
                    .await;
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
                    context,
                } => {
                    let mut ctx =
                        Vec::with_capacity(req.context.len() + context.len() + opts.context.len());
                    ctx.extend(req.context.iter().map(|(p, b)| (p.as_str(), b.as_str())));
                    if let Err(err) = push_cached_context(&mut ctx, &context, context_cache) {
                        return (json!({ "id": id, "ok": false, "error": err }), None);
                    }
                    ctx.extend(opts.context.iter().map(|(p, b)| (p.as_str(), b.as_str())));
                    if req.temperature.is_none() {
                        req.temperature = opts.temperature;
                    }
                    if req.max_tokens.is_none() {
                        req.max_tokens = opts.max_tokens;
                    }
                    let v = match tasks::generate_with_context(client, &req, &ctx).await {
                        Ok(r) => json!({
                            "id": id, "ok": !r.truncated, "output": r.output,
                            "truncated": r.truncated, "meta": r.meta
                        }),
                        Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                    };
                    (v, None)
                }
            }
        },
    )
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

    #[test]
    fn parses_gen_options_and_context() {
        let missing_first = PathBuf::from("/nonexistent/batch-parse-test/first.txt");
        let missing_second = PathBuf::from("/nonexistent/batch-parse-test/second.txt");
        let line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "do it",
            "context": [&missing_first, &missing_second],
            "max_tokens": 512,
            "temperature": 0.25
        })
        .to_string();
        // parse must not read context files from disk; nonexistent paths succeed here.
        let jobs = parse(&line).unwrap();
        assert_eq!(jobs.len(), 1);
        match &jobs[0] {
            Job::Gen { id, req, context } => {
                assert_eq!(id, "g1");
                assert!(req.context.is_empty());
                assert_eq!(context, &vec![missing_first, missing_second]);
                assert_eq!(req.max_tokens, Some(512));
                assert_eq!(req.temperature, Some(0.25));
            }
            _ => panic!("expected Job::Gen"),
        }
    }

    async fn start_stub_client(
        expected_requests: usize,
        reply_content: &'static str,
    ) -> (Client, Arc<std::sync::Mutex<Vec<Value>>>) {
        use std::collections::BTreeMap;
        use std::sync::Mutex;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        use crate::config::Provider;
        use crate::provider::Ledger;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let recorded: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded_srv = recorded.clone();

        tokio::spawn(async move {
            for _ in 0..expected_requests {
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
                    "choices": [{
                        "message": { "role": "assistant", "content": reply_content },
                        "finish_reason": "stop"
                    }],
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
        (client, recorded)
    }

    fn user_message(req: &Value) -> &str {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["role"] == "user")
            .unwrap()["content"]
            .as_str()
            .unwrap()
    }

    #[tokio::test]
    async fn defers_missing_gen_context_until_run() {
        let missing = "/nonexistent/path/ctx.txt";
        let line = json!({
            "id": "g1",
            "op": "gen",
            "prompt": "p",
            "context": [missing]
        })
        .to_string();
        let jobs = parse(&line).unwrap();
        let (client, recorded) = start_stub_client(0, "ok").await;
        let results = run(&client, jobs, &RunOptions::default()).await;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["id"], "g1");
        assert_eq!(results[0]["ok"], false);
        let err = results[0]["error"].as_str().unwrap();
        assert!(err.contains("reading context file"), "got: {err}");
        assert!(err.contains(missing), "got: {err}");
        assert!(recorded.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn run_merges_opts_fallbacks_for_gen_jobs() {
        let (client, recorded) = start_stub_client(2, "ok").await;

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

    #[tokio::test]
    async fn deduplicates_shared_context_reads_and_preserves_prompt_order() {
        let dir = tempfile::tempdir().unwrap();
        let ctx_a = dir.path().join("ctx_a.txt");
        let ctx_b = dir.path().join("ctx_b.txt");
        let dup_only_ctx = dir.path().join("dup_only.txt");
        let edit_file = dir.path().join("edit.txt");
        let fill_file = dir.path().join("fill.txt");
        std::fs::write(&ctx_a, "BODY_A").unwrap();
        std::fs::write(&ctx_b, "BODY_B").unwrap();
        std::fs::write(&dup_only_ctx, "DUP_ONLY").unwrap();
        std::fs::write(&edit_file, "old\n").unwrap();
        std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();

        let input = [
            json!({
                "id": "e1",
                "op": "edit",
                "file": &edit_file,
                "instruction": "change",
                "context": [&ctx_a, &ctx_b]
            }),
            json!({
                "id": "e_dup",
                "op": "edit",
                "file": &edit_file,
                "instruction": "dup",
                "context": [&dup_only_ctx]
            }),
            json!({
                "id": "f1",
                "op": "fill",
                "file": &fill_file,
                "context": [&ctx_a, &ctx_b]
            }),
            json!({
                "id": "g1",
                "op": "gen",
                "prompt": "make something",
                "context": [&ctx_a, &ctx_b]
            }),
        ]
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        // Verify load_context_cache reads each unique non-duplicate path exactly once.
        let jobs_for_cache = parse(&input).unwrap();
        let dups = vec![
            None,
            Some(ops::DuplicateTargetError {
                canonical: edit_file.clone(),
                first: edit_file.clone(),
                second: edit_file.clone(),
            }),
            None,
            None,
        ];
        let mut read_counts: HashMap<PathBuf, usize> = HashMap::new();
        let cache = load_context_cache(&jobs_for_cache, &dups, |path| {
            *read_counts.entry(path.clone()).or_insert(0) += 1;
            async move { tokio::fs::read_to_string(path).await }
        })
        .await;
        assert_eq!(read_counts.get(&ctx_a), Some(&1));
        assert_eq!(read_counts.get(&ctx_b), Some(&1));
        assert_eq!(read_counts.get(&dup_only_ctx), None);
        assert_eq!(cache.len(), 2);

        // Verify end-to-end prompts preserve exact context ordering for edit, fill, and gen.
        let jobs = parse(&input).unwrap();
        let (client, recorded) = start_stub_client(3, "```\nnew\n```").await;
        let opts = RunOptions {
            write: true,
            concurrency: 1,
            context: vec![("shared_opt.txt".into(), "OPT_BODY".into())],
            ..Default::default()
        };
        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 4);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[1]["ok"], false); // duplicate target rejected
        assert_eq!(results[2]["ok"], true);
        assert_eq!(results[3]["ok"], true);

        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);

        // Edit: opts.context followed by per-job context paths.
        let edit_prompt = user_message(&reqs[0]);
        let opt_pos = edit_prompt.find("OPT_BODY").unwrap();
        let a_pos = edit_prompt.find("BODY_A").unwrap();
        let b_pos = edit_prompt.find("BODY_B").unwrap();
        assert!(
            opt_pos < a_pos && a_pos < b_pos,
            "edit prompt: {edit_prompt}"
        );

        // Fill: opts.context followed by per-job context paths.
        let fill_prompt = user_message(&reqs[1]);
        let opt_pos = fill_prompt.find("OPT_BODY").unwrap();
        let a_pos = fill_prompt.find("BODY_A").unwrap();
        let b_pos = fill_prompt.find("BODY_B").unwrap();
        assert!(
            opt_pos < a_pos && a_pos < b_pos,
            "fill prompt: {fill_prompt}"
        );

        // Gen: per-job context paths followed by opts.context.
        let gen_prompt = user_message(&reqs[2]);
        let a_pos = gen_prompt.find("BODY_A").unwrap();
        let b_pos = gen_prompt.find("BODY_B").unwrap();
        let opt_pos = gen_prompt.find("OPT_BODY").unwrap();
        assert!(a_pos < b_pos && b_pos < opt_pos, "gen prompt: {gen_prompt}");
    }

    #[tokio::test]
    async fn missing_context_fails_only_affected_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let valid_ctx = dir.path().join("valid.txt");
        let missing_ctx = dir.path().join("does_not_exist.txt");
        let edit_file = dir.path().join("edit.txt");
        let fill_file = dir.path().join("fill.txt");
        std::fs::write(&valid_ctx, "VALID_CTX").unwrap();
        std::fs::write(&edit_file, "old\n").unwrap();
        std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();

        let input = [
            json!({
                "id": "bad_gen",
                "op": "gen",
                "prompt": "p",
                "context": [&missing_ctx]
            }),
            json!({
                "id": "bad_edit",
                "op": "edit",
                "file": &edit_file,
                "instruction": "x",
                "context": [&missing_ctx]
            }),
            json!({
                "id": "bad_fill",
                "op": "fill",
                "file": &fill_file,
                "context": [&missing_ctx]
            }),
            json!({
                "id": "good_gen",
                "op": "gen",
                "prompt": "p",
                "context": [&valid_ctx]
            }),
            json!({
                "id": "good_edit",
                "op": "edit",
                "file": &edit_file,
                "instruction": "x",
                "context": [&valid_ctx]
            }),
        ]
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");

        let jobs = parse(&input).unwrap();
        let (client, recorded) = start_stub_client(2, "```\nnew\n```").await;
        let opts = RunOptions {
            concurrency: 4,
            ..Default::default()
        };
        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 5);

        for (idx, res) in results.iter().enumerate().take(3) {
            assert_eq!(res["ok"], false, "job {idx} should fail");
            let err = res["error"].as_str().unwrap();
            assert!(err.contains("reading context file"), "got: {err}");
        }
        assert_eq!(results[3]["id"], "good_gen");
        assert_eq!(results[3]["ok"], true);
        assert_eq!(results[4]["id"], "good_edit");
        assert_eq!(results[4]["ok"], true);
        assert_eq!(recorded.lock().unwrap().len(), 2);
    }
}
