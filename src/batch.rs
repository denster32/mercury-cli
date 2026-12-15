//! `mercury batch`: fan many small jobs out concurrently from a JSONL file.
//!
//! Each input line is one job:
//! ```json
//! {"id": "a", "op": "edit", "file": "src/a.rs", "instruction": "rename foo to bar"}
//! {"id": "b", "op": "fill", "file": "src/b.rs", "hint": "parse the header"}
//! {"id": "c", "op": "gen",  "prompt": "Write a haiku about Rust lifetimes"}
//! ```
//! Each output line is the result for one job, in input order.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use futures::stream::{self, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::ops::{self, FileJob, FileTask, RunOptions};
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

fn canonical_or_normalized(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let parent_dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canon_parent) = std::fs::canonicalize(parent_dir) {
            return canon_parent.join(name);
        }
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(
                    normalized.components().next_back(),
                    None | Some(Component::RootDir | Component::Prefix(_) | Component::ParentDir)
                ) {
                    normalized.pop();
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

enum WorkUnit {
    FileGroup(Vec<(usize, Value, FileJob)>),
    Gen(usize, Value, GenRequest),
}

/// Run all jobs; returns one JSON value per job in input order.
/// Same-path file jobs run sequentially in input order while distinct paths and
/// `gen` jobs run concurrently up to `opts.concurrency.max(1)`.
/// File jobs never write here unless `opts.write` is set; verification is not
/// run per job (use `mercury edit --verify` for verified multi-file changes).
pub async fn run(client: &Client, jobs: Vec<Job>, opts: &RunOptions) -> Vec<Value> {
    let total = jobs.len();
    let per_job = RunOptions {
        verify: None,
        concurrency: 1,
        ..opts.clone()
    };

    let mut units: Vec<WorkUnit> = Vec::new();
    let mut path_to_unit: HashMap<PathBuf, usize> = HashMap::new();
    for (idx, job) in jobs.into_iter().enumerate() {
        match job {
            Job::File { id, job } => {
                let key = canonical_or_normalized(&job.path);
                if let Some(&unit_idx) = path_to_unit.get(&key) {
                    if let WorkUnit::FileGroup(group) = &mut units[unit_idx] {
                        group.push((idx, id, job));
                    }
                } else {
                    let unit_idx = units.len();
                    path_to_unit.insert(key, unit_idx);
                    units.push(WorkUnit::FileGroup(vec![(idx, id, job)]));
                }
            }
            Job::Gen { id, req } => {
                units.push(WorkUnit::Gen(idx, id, req));
            }
        }
    }

    let chunks: Vec<Vec<(usize, Value)>> = stream::iter(units)
        .map(|unit| {
            let per_job = per_job.clone();
            async move {
                match unit {
                    WorkUnit::FileGroup(group) => {
                        let mut out = Vec::with_capacity(group.len());
                        for (idx, id, job) in group {
                            let mut report = ops::run_jobs(client, &[job], &per_job).await;
                            let file = report.files.remove(0);
                            let mut v = serde_json::to_value(&file).unwrap_or_default();
                            v["id"] = id;
                            out.push((idx, v));
                        }
                        out
                    }
                    WorkUnit::Gen(idx, id, req) => {
                        let v = match tasks::generate(client, &req).await {
                            Ok(r) => json!({
                                "id": id, "ok": !r.truncated, "output": r.output,
                                "truncated": r.truncated, "meta": r.meta
                            }),
                            Err(e) => json!({ "id": id, "ok": false, "error": format!("{e:#}") }),
                        };
                        vec![(idx, v)]
                    }
                }
            }
        })
        .buffer_unordered(opts.concurrency.max(1))
        .collect()
        .await;

    let mut ordered = vec![Value::Null; total];
    for chunk in chunks {
        for (idx, val) in chunk {
            ordered[idx] = val;
        }
    }
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Provider;
    use crate::provider::Ledger;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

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
    fn canonical_or_normalized_matches_aliases_and_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        std::fs::write(&file, "hi\n").unwrap();

        let alias = dir.path().join(".").join("a.txt");
        assert_eq!(
            canonical_or_normalized(&file),
            canonical_or_normalized(&alias)
        );

        #[cfg(unix)]
        {
            let link = dir.path().join("link.txt");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            assert_eq!(
                canonical_or_normalized(&file),
                canonical_or_normalized(&link)
            );
        }

        let missing1 = dir.path().join("no_such_dir").join("x.txt");
        let missing2 = dir
            .path()
            .join("no_such_dir")
            .join("sub")
            .join("..")
            .join("x.txt");
        assert_eq!(
            canonical_or_normalized(&missing1),
            canonical_or_normalized(&missing2)
        );
    }

    #[tokio::test]
    async fn run_serializes_same_path_file_jobs_in_input_order() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("shared.txt");
        let alias = dir.path().join(".").join("shared.txt");
        std::fs::write(&file, "start\n").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let file_for_stub = Arc::new(file.clone());
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let file_for_stub = file_for_stub.clone();
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut content_len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                            return;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                        if line == "\r\n" {
                            break;
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    let _ = reader.read_exact(&mut body).await;
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let prompt: String = req["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|m| m["role"] == "user")
                        .map(|m| m["content"].as_str().unwrap_or(""))
                        .collect();

                    let reply_text = if prompt.contains("do-first") {
                        tokio::time::sleep(Duration::from_millis(40)).await;
                        let cur = std::fs::read_to_string(&*file_for_stub).unwrap();
                        format!("```\n{cur}line1\n```")
                    } else if prompt.contains("do-second") {
                        assert!(prompt.contains("line1"));
                        let cur = std::fs::read_to_string(&*file_for_stub).unwrap();
                        format!("```\n{cur}line2\n```")
                    } else if prompt.contains("do-third") {
                        assert!(prompt.contains("line2"));
                        let cur = std::fs::read_to_string(&*file_for_stub).unwrap();
                        format!("```\n{cur}line3\n```")
                    } else {
                        "gen-ok".to_string()
                    };

                    let resp = json!({
                        "model": "stub",
                        "choices": [{
                            "message": { "role": "assistant", "content": reply_text },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 10 }
                    })
                    .to_string();
                    let header = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        resp.len()
                    );
                    let _ = write_half.write_all(header.as_bytes()).await;
                    let _ = write_half.write_all(resp.as_bytes()).await;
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
            extra: Default::default(),
            timeout_secs: Some(10),
            request_usage_cost: false,
        };
        let client = Client::new(vec![("stub".into(), provider)], Ledger::new(None));

        let jobs = vec![
            Job::File {
                id: json!("j1"),
                job: FileJob {
                    path: file.clone(),
                    task: FileTask::Edit {
                        instruction: "do-first".into(),
                        lines: None,
                    },
                },
            },
            Job::Gen {
                id: json!("g1"),
                req: GenRequest {
                    prompt: "say hi".into(),
                    system: None,
                    context: Vec::new(),
                    code_only: false,
                    max_tokens: None,
                    temperature: None,
                },
            },
            Job::File {
                id: json!("j2"),
                job: FileJob {
                    path: alias,
                    task: FileTask::Edit {
                        instruction: "do-second".into(),
                        lines: None,
                    },
                },
            },
            Job::File {
                id: json!("j3"),
                job: FileJob {
                    path: file.clone(),
                    task: FileTask::Edit {
                        instruction: "do-third".into(),
                        lines: None,
                    },
                },
            },
        ];

        let opts = RunOptions {
            write: true,
            concurrency: 4,
            ..Default::default()
        };
        let results = run(&client, jobs, &opts).await;
        assert_eq!(results.len(), 4);
        let ids: Vec<&str> = results.iter().map(|r| r["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["j1", "g1", "j2", "j3"]);
        for r in &results {
            assert_eq!(r["ok"], true, "unexpected failure: {r}");
        }
        assert_eq!(results[1]["output"], "gen-ok");
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "start\nline1\nline2\nline3\n"
        );
    }
}
