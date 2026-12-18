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
    #[serde(default)]
    profile: Option<String>,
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
                profile: raw.profile,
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
                profile: raw.profile,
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
                profile: raw.profile,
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

/// Run all jobs and optionally verify + roll back all written files if `opts.verify` is set.
pub async fn run_with_report(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> BatchReport {
    let base_per_job = RunOptions {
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
    let outcomes: Vec<(Value, Option<(PathBuf, String)>)> = ops::run_unordered_in_order(
        jobs.into_iter().zip(dups),
        opts.concurrency,
        |(job, dup)| {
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
                            match ops::read_context(&context) {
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
                        let v = match tasks::generate(job_client, &req).await {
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

    #[test]
    fn parses_profile_for_all_ops() {
        let jobs = parse(
            "{\"id\":\"e\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"profile\":\"fast\"}\n\
             {\"id\":\"f\",\"op\":\"fill\",\"file\":\"b.rs\",\"profile\":\"careful\"}\n\
             {\"id\":\"g\",\"op\":\"gen\",\"prompt\":\"p\",\"profile\":\"fast\"}",
        )
        .unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(matches!(&jobs[0], Job::File { profile: Some(p), .. } if p == "fast"));
        assert!(matches!(&jobs[1], Job::File { profile: Some(p), .. } if p == "careful"));
        assert!(matches!(&jobs[2], Job::Gen { profile: Some(p), .. } if p == "fast"));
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
}
