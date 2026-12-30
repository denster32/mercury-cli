//! End-to-end tests: the real binary against a stub OpenAI-compatible server.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use assert_cmd::Command;
use serde_json::{json, Value};

type Handler = dyn Fn(&Value, usize) -> (u16, Value) + Send + Sync;

struct Stub {
    url: String,
    requests: Arc<Mutex<Vec<Value>>>,
    headers: Arc<Mutex<Vec<std::collections::BTreeMap<String, String>>>>,
}

impl Stub {
    fn start(handler: impl Fn(&Value, usize) -> (u16, Value) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let headers = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        let hdrs = headers.clone();
        let handler: Arc<Handler> = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut len = 0usize;
                let mut req_headers = std::collections::BTreeMap::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim().to_ascii_lowercase();
                        let val = v.trim().to_string();
                        if key == "content-length" {
                            len = val.parse().unwrap_or(0);
                        }
                        req_headers.insert(key, val);
                    }
                }
                let mut body = vec![0; len];
                reader.read_exact(&mut body).ok();
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                hdrs.lock().unwrap().push(req_headers);
                let n = {
                    let mut r = reqs.lock().unwrap();
                    r.push(req.clone());
                    r.len()
                };
                let (status, resp) = handler(&req, n);
                if let Some(events) = resp.get("__sse").and_then(Value::as_array) {
                    // Server-sent events: one `data:` line per event, then [DONE].
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status} X\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
                    );
                    for ev in events {
                        let _ = write!(stream, "data: {ev}\n\n");
                        let _ = stream.flush();
                    }
                    if resp.get("__no_done").is_none() {
                        let _ = write!(stream, "data: [DONE]\n\n");
                    }
                    // Close gracefully: send FIN, then wait for the client to
                    // hang up. Dropping the socket outright can turn into a
                    // reset on Windows, which reads as a transport error rather
                    // than a clean end of stream.
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let _ = std::io::copy(&mut reader, &mut std::io::sink());
                    continue;
                }
                let text = resp.to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        Self {
            url,
            requests,
            headers,
        }
    }

    fn start_concurrent(
        handler: impl Fn(&Value, usize) -> (u16, Value) + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let headers = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        let hdrs = headers.clone();
        let handler: Arc<Handler> = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let reqs = reqs.clone();
                let hdrs = hdrs.clone();
                let handler = handler.clone();
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut len = 0usize;
                    let mut req_headers = std::collections::BTreeMap::new();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            break;
                        }
                        if line == "\r\n" {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':') {
                            let key = k.trim().to_ascii_lowercase();
                            let val = v.trim().to_string();
                            if key == "content-length" {
                                len = val.parse().unwrap_or(0);
                            }
                            req_headers.insert(key, val);
                        }
                    }
                    let mut body = vec![0; len];
                    reader.read_exact(&mut body).ok();
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    hdrs.lock().unwrap().push(req_headers);
                    let n = {
                        let mut r = reqs.lock().unwrap();
                        r.push(req.clone());
                        r.len()
                    };
                    let (status, resp) = handler(&req, n);
                    let text = resp.to_string();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                        text.len()
                    );
                });
            }
        });
        Self {
            url,
            requests,
            headers,
        }
    }

    fn count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn last(&self) -> Value {
        self.requests.lock().unwrap().last().cloned().unwrap()
    }

    fn last_headers(&self) -> std::collections::BTreeMap<String, String> {
        self.headers.lock().unwrap().last().cloned().unwrap()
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

fn write_config(dir: &Path, body: &str) -> PathBuf {
    let p = dir.join("mercury.toml");
    std::fs::write(&p, body).unwrap();
    p
}

fn stub_config(dir: &Path, url: &str) -> PathBuf {
    write_config(
        dir,
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{url}"
model = "stub-dllm"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#
        ),
    )
}

fn stub_config_with_history(dir: &Path, url: &str) -> PathBuf {
    write_config(
        dir,
        &format!(
            r#"history = true
default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{url}"
model = "stub-dllm"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#
        ),
    )
}

fn mercury(dir: &Path, config: &Path) -> Command {
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
    cmd.current_dir(dir)
        .arg("--config")
        .arg(config)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("MERCURY_PROFILE")
        .env("MERCURY_LOG_FILE", dir.join(".mercury-test-logs.jsonl"))
        .env("MERCURY_KEYS_FILE", dir.join(".mercury-test-keys.json"))
        .env(
            "MERCURY_CONVERSATIONS_FILE",
            dir.join(".mercury-test-conversations.jsonl"),
        )
        .env_remove("MERCURY_NO_LOG")
        .env_remove("MERCURY_VERBOSE")
        .env_remove("MERCURY_CACHE")
        .env_remove("MERCURY_CACHE_DIR");
    cmd
}

#[test]
fn edit_prints_diff_without_touching_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn foo() {}\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rust\nfn bar() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let out = mercury(dir.path(), &cfg)
        .args(["edit", "a.rs", "-i", "rename foo to bar"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("-fn foo() {}") && stdout.contains("+fn bar() {}"));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.rs")).unwrap(),
        "fn foo() {}\n"
    );
    let req = stub.last();
    assert_eq!(req["model"], "stub-dllm");
    assert!(user_prompt(&req).contains("rename foo to bar"));
}

#[test]
fn edit_write_many_files_concurrently_with_json_report() {
    let dir = tempfile::tempdir().unwrap();
    for n in 0..5 {
        std::fs::write(dir.path().join(format!("f{n}.txt")), "old\n").unwrap();
    }
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let out = mercury(dir.path(), &cfg)
        .args([
            "--json", "edit", "f0.txt", "f1.txt", "f2.txt", "f3.txt", "f4.txt",
        ])
        .args(["-i", "update", "--write"])
        .assert()
        .success()
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], true);
    assert_eq!(report["files"].as_array().unwrap().len(), 5);
    assert_eq!(report["usage"]["completion_tokens"], 250);
    // 5 * (100 * 1.0 + 50 * 2.0) / 1e6
    let cost = report["usage"]["cost_usd"].as_f64().unwrap();
    assert!((cost - 0.001).abs() < 1e-9);
    for n in 0..5 {
        assert_eq!(
            std::fs::read_to_string(dir.path().join(format!("f{n}.txt"))).unwrap(),
            "new\n"
        );
    }
    assert_eq!(stub.count(), 5);
}

#[test]
fn failed_verify_rolls_back_every_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nbroken\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "a.txt", "b.txt", "-i", "x", "--verify", "exit 7"])
        .assert()
        .code(3);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "b\n"
    );
}

#[cfg(unix)]
#[test]
fn passing_verify_keeps_changes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nfixed\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.txt",
            "-i",
            "x",
            "--verify",
            "grep -q fixed a.txt",
        ])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "fixed\n"
    );
}

#[test]
fn line_range_edit_only_replaces_region() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "1\n2\n3\n4\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nTWO\nTHREE\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "a.txt", "-i", "upper", "--lines", "2:3", "-w"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "1\nTWO\nTHREE\n4\n"
    );
    assert!(user_prompt(&stub.last()).contains("REGION to rewrite (lines 2-3)"));
}

#[test]
fn line_range_edit_uses_region_completion_budget() {
    let dir = tempfile::tempdir().unwrap();
    let lines: Vec<String> = (1..=1000)
        .map(|i| format!("line {i:04}: {}", "x".repeat(39)))
        .collect();
    let original = format!("{}\n", lines.join("\n"));
    let expected_full_budget =
        ((original.len() as f64 / 3.5 * 1.5) as u32 + 256).clamp(1024, 32_000);
    assert!(expected_full_budget > 1024);

    let file = dir.path().join("big.txt");
    std::fs::write(&file, &original).unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nREWRITTEN\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Full-file edit without --lines uses full-file budget (--no-edit-guards because
    // the stub returns a 1-line body for a 1000-line file).
    mercury(dir.path(), &cfg)
        .args(["edit", "big.txt", "-i", "rewrite", "--no-edit-guards"])
        .assert()
        .success();
    assert_eq!(stub.last()["max_tokens"], expected_full_budget);

    // Line-range edit on a small 11-line region uses the region budget (1024 floor)
    // and only splices the target region.
    mercury(dir.path(), &cfg)
        .args(["edit", "big.txt", "-i", "rewrite", "--lines", "10:20", "-w"])
        .assert()
        .success();
    assert_eq!(stub.last()["max_tokens"], 1024);

    let updated = std::fs::read_to_string(&file).unwrap();
    let mut expected_lines: Vec<String> = lines[..9].to_vec();
    expected_lines.push("REWRITTEN".to_string());
    expected_lines.extend(lines[20..].iter().cloned());
    assert_eq!(updated, format!("{}\n", expected_lines.join("\n")));
}

#[test]
fn truncated_output_is_never_applied() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "keep me\n").unwrap();
    let stub = Stub::start(|_, _| {
        let mut r = reply("```\nhalf");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "a.txt", "-i", "x", "--write"])
        .assert()
        .code(4);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "keep me\n"
    );
}

#[test]
fn fill_replaces_marker_line_with_indented_code() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("m.py"),
        "def add(a, b):\n    # MERCURY:FILL return the sum\n\nprint(add(1, 2))\n",
    )
    .unwrap();
    let stub = Stub::start(|_, _| (200, reply("```python\nreturn a + b\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["fill", "m.py", "--write"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("m.py")).unwrap(),
        "def add(a, b):\n    return a + b\n\nprint(add(1, 2))\n"
    );
    let prompt = user_prompt(&stub.last());
    assert!(prompt.contains("return the sum"));
    assert!(!prompt.contains("MERCURY:FILL"));
}

#[test]
fn gen_json_reports_usage_speed_and_cost() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("hello world")));
    let cfg = stub_config(dir.path(), &stub.url);
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "say hi", "--extra", "steps=32"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["output"], "hello world");
    assert_eq!(v["meta"]["diffusion"], true);
    assert_eq!(v["meta"]["usage"]["prompt_tokens"], 100);
    assert_eq!(stub.last()["steps"], 32);
}

#[test]
fn gen_reads_prompt_from_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| (200, reply(&format!("echo:{}", user_prompt(req)))));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["-q", "gen"])
        .write_stdin("from stdin")
        .assert()
        .success()
        .stdout("echo:from stdin\n");
}

#[test]
fn gen_combines_positional_prompt_with_piped_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| (200, reply(&format!("echo:{}", user_prompt(req)))));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["-q", "gen", "write a commit message for this diff"])
        .write_stdin("diff --git a/a.rs b/a.rs\n+fn f() {}\n")
        .assert()
        .success()
        .stdout(
            "echo:write a commit message for this diff\n\ndiff --git a/a.rs b/a.rs\n+fn f() {}\n",
        );
    assert_eq!(
        user_prompt(&stub.last()),
        "write a commit message for this diff\n\ndiff --git a/a.rs b/a.rs\n+fn f() {}\n"
    );
}

#[test]
fn gen_stream_combines_positional_prompt_with_piped_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req).to_string();
        (200, sse(&["streamed:", &prompt], "stop"))
    });
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["-q", "gen", "--stream", "explain this stack trace"])
        .write_stdin("thread 'main' panicked at src/main.rs:1:1\n")
        .assert()
        .success()
        .stdout("streamed:explain this stack trace\n\nthread 'main' panicked at src/main.rs:1:1\n");
    let req = stub.last();
    assert_eq!(req["stream"], true);
    assert_eq!(
        user_prompt(&req),
        "explain this stack trace\n\nthread 'main' panicked at src/main.rs:1:1\n"
    );
}

#[test]
fn gen_ignores_empty_or_whitespace_piped_stdin_with_positional_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| (200, reply(&format!("echo:{}", user_prompt(req)))));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["-q", "gen", "say hi"])
        .write_stdin("")
        .assert()
        .success()
        .stdout("echo:say hi\n");
    mercury(dir.path(), &cfg)
        .args(["-q", "gen", "say hi"])
        .write_stdin("   \n\t\n")
        .assert()
        .success()
        .stdout("echo:say hi\n");
}

#[cfg(unix)]
#[test]
fn gen_with_positional_prompt_does_not_block_on_tty_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| (200, reply(&format!("echo:{}", user_prompt(req)))));
    let cfg = stub_config(dir.path(), &stub.url);
    let bin = assert_cmd::cargo::cargo_bin!("mercury");
    let script = r#"
import os, pty, subprocess, sys
master, slave = pty.openpty()
try:
    p = subprocess.Popen(sys.argv[1:], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.close(slave)
    try:
        out, err = p.communicate(timeout=5)
        sys.stdout.buffer.write(out)
        sys.stderr.buffer.write(err)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        p.kill()
        rc = 124
    sys.exit(rc)
finally:
    os.close(master)
"#;
    let out = std::process::Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(bin)
        .arg("--config")
        .arg(&cfg)
        .args(["-q", "gen", "say hi"])
        .current_dir(dir.path())
        .output()
        .expect("python3 required for pty test");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout), "echo:say hi\n");
    assert_eq!(user_prompt(&stub.last()), "say hi");
}

/// A Markdown file whose code samples use plain ``` fences, which look exactly
/// like the end of the model's own fenced answer.
#[test]
fn edit_and_fill_keep_markdown_after_plain_code_blocks() {
    let doc = "# Guide\n\nIntro.\n\n```\nnpm install\n```\n\nMiddle.\n\n```bash\nnpm test\n```\n\nThe end.\n";
    let want = doc.replace("# Guide", "# User guide");
    for ticks in ["```", "````"] {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("README.md");
        std::fs::write(&file, doc).unwrap();
        let answer = format!("{ticks}markdown\n{want}{ticks}\n");
        let stub = Stub::start(move |_, _| (200, reply(&answer)));
        let cfg = stub_config(dir.path(), &stub.url);
        mercury(dir.path(), &cfg)
            .args(["edit", "README.md", "-i", "rename the heading", "--write"])
            .assert()
            .success();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), want);
        let prompt = user_prompt(&stub.last()).to_string();
        assert!(prompt.contains("````md\n# Guide"), "{prompt}");
        assert!(
            prompt.contains("open and close your answer with 4 backticks"),
            "{prompt}"
        );
    }

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("README.md");
    std::fs::write(&file, "# Guide\n\n<!-- MERCURY:FILL usage -->\n\nEnd.\n").unwrap();
    let stub = Stub::start(|_, _| {
        (
            200,
            reply("```\nRun:\n\n```\nmake\n```\n\nThen:\n\n```\nmake test\n```\n```"),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["fill", "README.md", "--write"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        "# Guide\n\nRun:\n\n```\nmake\n```\n\nThen:\n\n```\nmake test\n```\n\nEnd.\n"
    );
}

#[test]
fn edit_refuses_to_leave_a_markdown_code_block_open() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("README.md");
    let doc = "# Guide\n\n```\nnpm install\n```\n\nThe end.\n";
    std::fs::write(&file, doc).unwrap();
    let stub = Stub::start(|_, _| (200, reply("````\n# Guide\n\n```\nnpm install\n````")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "README.md", "-i", "x", "--write"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("unclosed code block"));
    assert_eq!(std::fs::read_to_string(&file).unwrap(), doc);
}

#[test]
fn falls_back_when_first_provider_is_down() {
    let dir = tempfile::tempdir().unwrap();
    let dead = TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_url = format!("http://{}/v1", dead.local_addr().unwrap());
    drop(dead);
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["down", "up"]
[providers.down]
base_url = "{dead_url}"
model = "x"
[providers.up]
base_url = "{}"
model = "y"
"#,
            stub.url
        ),
    );
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["meta"]["provider"], "up");
    assert_eq!(v["meta"]["fell_back_from"], json!(["down"]));
}

#[test]
fn multi_job_failover_skips_cooled_down_primary() {
    let dir = tempfile::tempdir().unwrap();
    for n in 0..3 {
        std::fs::write(dir.path().join(format!("f{n}.txt")), "old\n").unwrap();
    }
    let primary = Stub::start(|_, _| (503, json!({"error": "unavailable"})));
    let secondary = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "secondary"]
[providers.primary]
base_url = "{}"
model = "p"
[providers.secondary]
base_url = "{}"
model = "s"
"#,
            primary.url, secondary.url
        ),
    );
    let out = mercury(dir.path(), &cfg)
        .args([
            "-j", "1", "--json", "edit", "f0.txt", "f1.txt", "f2.txt", "-i", "update", "--write",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], true);
    let files = report["files"].as_array().unwrap();
    assert_eq!(files.len(), 3);
    for f in files {
        assert_eq!(f["meta"]["provider"], "secondary");
        assert_eq!(f["meta"]["fell_back_from"], json!(["primary"]));
    }
    // Only job 0 hits primary (1 initial + 1 retry before tripping the circuit); jobs 1 and 2 skip it.
    assert_eq!(primary.count(), 2);
    assert_eq!(secondary.count(), 3);
}

#[test]
fn retries_server_errors_but_not_bad_requests() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| {
        if n == 1 {
            (503, json!({"error": "busy"}))
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "hi"])
        .assert()
        .success();
    assert_eq!(stub.count(), 2);

    let bad = Stub::start(|_, _| (400, json!({"error": "bad"})));
    let cfg = stub_config(dir.path(), &bad.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("HTTP 400"));
    assert_eq!(bad.count(), 1);
}

#[test]
fn spend_cap_stops_new_requests() {
    let dir = tempfile::tempdir().unwrap();
    for n in 0..3 {
        std::fs::write(dir.path().join(format!("f{n}.txt")), "x\n").unwrap();
    }
    let stub = Stub::start(|_, _| (200, reply("```\ny\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // When the cap is smaller than even one request's worst-case estimate (~$0.00215),
    // nothing is dispatched at all.
    mercury(dir.path(), &cfg)
        .args([
            "-j",
            "1",
            "--max-cost",
            "0.0001",
            "edit",
            "f0.txt",
            "f1.txt",
            "f2.txt",
            "-i",
            "x",
        ])
        .assert()
        .code(1) // every job refused: total failure
        .stderr(predicates::str::contains("spend limit"));
    assert_eq!(stub.count(), 0);

    // With $0.0023, the first request's reservation (~$0.00215) fits and commits $0.0002;
    // the remaining $0.0021 is below the next request's reservation, stopping further calls.
    mercury(dir.path(), &cfg)
        .args([
            "-j",
            "1",
            "--max-cost",
            "0.0023",
            "edit",
            "f0.txt",
            "f1.txt",
            "f2.txt",
            "-i",
            "x",
        ])
        .assert()
        .code(4)
        .stderr(predicates::str::contains("spend limit"));
    assert_eq!(stub.count(), 1);
}

#[test]
fn parallel_edit_and_batch_enforce_spend_cap() {
    let dir = tempfile::tempdir().unwrap();
    for n in 0..6 {
        std::fs::write(dir.path().join(format!("f{n}.txt")), "x\n").unwrap();
    }

    // Hold each response briefly so all concurrent tasks overlap in flight.
    // Each edit reserves ~$0.00215, so a $0.0045 cap allows at most 2 in flight at once.
    let edit_stub = Stub::start_concurrent(|_, _| {
        thread::sleep(Duration::from_millis(80));
        (200, reply("```\ny\n```"))
    });
    let edit_cfg = stub_config(dir.path(), &edit_stub.url);
    mercury(dir.path(), &edit_cfg)
        .args([
            "-j",
            "6",
            "--max-cost",
            "0.0045",
            "edit",
            "f0.txt",
            "f1.txt",
            "f2.txt",
            "f3.txt",
            "f4.txt",
            "f5.txt",
            "-i",
            "x",
        ])
        .assert()
        .code(4)
        .stderr(predicates::str::contains("spend limit"));
    assert!(
        edit_stub.count() >= 1 && edit_stub.count() <= 2,
        "expected 1..=2 dispatched requests, got {}",
        edit_stub.count()
    );

    // Parallel `mercury batch` mixing edit and gen jobs under the same $0.0045 cap.
    let batch_stub = Stub::start_concurrent(|_, _| {
        thread::sleep(Duration::from_millis(80));
        (200, reply("```\ny\n```"))
    });
    let batch_cfg = stub_config(dir.path(), &batch_stub.url);
    let jobs = r#"{"id":"e0","op":"edit","file":"f0.txt","instruction":"x"}
{"id":"e1","op":"edit","file":"f1.txt","instruction":"x"}
{"id":"e2","op":"edit","file":"f2.txt","instruction":"x"}
{"id":"e3","op":"edit","file":"f3.txt","instruction":"x"}
{"id":"g0","op":"gen","prompt":"hi"}
{"id":"g1","op":"gen","prompt":"hi"}"#;
    let out = mercury(dir.path(), &batch_cfg)
        .args(["-j", "6", "--max-cost", "0.0045", "batch"])
        .write_stdin(jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 6);
    assert!(
        batch_stub.count() >= 1 && batch_stub.count() <= 2,
        "expected 1..=2 dispatched batch requests, got {}",
        batch_stub.count()
    );
    let budget_errors = lines
        .iter()
        .filter(|l| {
            l["ok"] == false
                && l["error"]
                    .as_str()
                    .is_some_and(|e| e.contains("spend limit"))
        })
        .count();
    assert!(
        budget_errors >= 4,
        "expected at least 4 budget-rejected jobs, got {budget_errors}"
    );
}

#[test]
fn spend_cap_rejects_unpriced_provider_before_dispatch() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("hi")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "unpriced"
fallback = ["unpriced"]
[providers.unpriced]
base_url = "{}"
model = "m"
"#,
            stub.url
        ),
    );
    mercury(dir.path(), &cfg)
        .args(["--max-cost", "1.0", "gen", "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("cannot enforce spend limit"));
    assert_eq!(stub.count(), 0);
}

#[test]
fn batch_runs_jsonl_and_preserves_order() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("a.txt") {
            (200, reply("```\nA\n```"))
        } else {
            (200, reply("generated"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"e","op":"edit","file":"a.txt","instruction":"upper"}
{"id":"g","op":"gen","prompt":"anything"}
{"id":"missing","op":"edit","file":"nope.txt","instruction":"x"}"#;
    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--write"])
        .write_stdin(jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["id"], "e");
    assert_eq!(lines[0]["written"], true);
    assert_eq!(lines[1]["output"], "generated");
    assert_eq!(lines[2]["ok"], false);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "A\n"
    );
}

#[test]
fn mcp_server_lists_and_calls_tools() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nb\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":true}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"nope"}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let mut replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Tool calls run concurrently, so replies can arrive out of order.
    replies.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(replies.len(), 4, "notification must not get a reply");
    let by_id = |id: i64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply for id {id}: {replies:?}"))
    };
    assert_eq!(by_id(1)["result"]["serverInfo"]["name"], "mercury");
    let tools: Vec<&str> = by_id(2)["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        tools,
        [
            "mercury_edit",
            "mercury_fill",
            "mercury_generate",
            "mercury_batch",
            "mercury_status",
            "mercury_undo"
        ]
    );
    assert_eq!(by_id(3)["result"]["isError"], false);
    assert_eq!(
        by_id(3)["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(by_id(4)["error"]["code"], -32601);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "b\n"
    );
}

#[test]
fn mcp_verify_implies_write_and_rolls_back_on_failure() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("fail.txt"), "orig\n").unwrap();
    std::fs::write(dir.path().join("pass.txt"), "orig\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nupdated\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    // Run with -j 1 so the two tool calls execute deterministically without racing on disk.
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["fail.txt"],"instruction":"x","verify":"exit 7"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["pass.txt"],"instruction":"x","verify":"exit 0"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();

    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], true);
    assert_eq!(r1["result"]["structuredContent"]["verify"]["passed"], false);
    assert_eq!(
        r1["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("fail.txt")).unwrap(),
        "orig\n"
    );

    let r2 = by_id(2);
    assert_eq!(r2["result"]["isError"], false);
    assert_eq!(r2["result"]["structuredContent"]["verify"]["passed"], true);
    assert_eq!(
        r2["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("pass.txt")).unwrap(),
        "updated\n"
    );
}

#[test]
fn mcp_fill_supports_context_files_max_tokens_and_verify() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ref.txt"), "CONST_FROM_CONTEXT = 42\n").unwrap();
    std::fs::write(
        dir.path().join("ok.py"),
        "def f():\n    # MERCURY:FILL return constant\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("bad.py"),
        "def g():\n    # MERCURY:FILL return constant\n",
    )
    .unwrap();
    let stub = Stub::start(|_, _| (200, reply("```python\nreturn 42\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"ok.py","context_files":["ref.txt"],"max_tokens":123,"verify":"exit 0"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"bad.py","verify":"exit 5"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();

    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], false);
    assert_eq!(r1["result"]["structuredContent"]["verify"]["passed"], true);
    assert_eq!(
        r1["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("ok.py")).unwrap(),
        "def f():\n    return 42\n"
    );

    let r2 = by_id(2);
    assert_eq!(r2["result"]["isError"], true);
    assert_eq!(r2["result"]["structuredContent"]["verify"]["passed"], false);
    assert_eq!(
        r2["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("bad.py")).unwrap(),
        "def g():\n    # MERCURY:FILL return constant\n"
    );

    let reqs = stub.requests.lock().unwrap();
    let ok_req = reqs
        .iter()
        .find(|r| user_prompt(r).contains("ok.py"))
        .expect("request for ok.py");
    assert_eq!(ok_req["max_tokens"], 123);
    assert!(user_prompt(ok_req).contains("CONST_FROM_CONTEXT = 42"));
}

#[test]
fn mcp_per_call_ledger_resets_between_calls_but_enforces_within_call() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["a.txt", "b.txt", "c0.txt", "c1.txt", "c2.txt"] {
        std::fs::write(dir.path().join(name), "old\n").unwrap();
    }
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    // Each stub completion costs $0.0002 (100 * 1.0 + 50 * 2.0) / 1e6, but every
    // request first reserves its worst case (~$0.00215 at the 1024-token floor).
    // With --max-cost 0.0024 and -j 1:
    // - Calls 1 and 2 (1 file each, fresh ledger per call) fit and succeed.
    // - Call 3 (3 files): files 1-2 fit (spent $0.0002, then $0.0004); the third
    //   reservation would take the total past $0.0024, so it is refused.
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["b.txt"],"instruction":"x"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["c0.txt","c1.txt","c2.txt"],"instruction":"x"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "--max-cost", "0.0024", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 3);
    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();

    assert_eq!(by_id(1)["result"]["isError"], false);
    assert_eq!(by_id(2)["result"]["isError"], false);

    let r3 = by_id(3);
    assert_eq!(r3["result"]["isError"], true);
    let files = r3["result"]["structuredContent"]["files"]
        .as_array()
        .unwrap();
    assert_eq!(files.len(), 3);
    assert!(files
        .iter()
        .any(|f| f["error"].as_str().unwrap_or("").contains("spend limit")));
    assert_eq!(stub.count(), 4);
}

#[test]
fn mcp_concurrent_ping_does_not_wait_for_slow_edit() {
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("slow.txt"), "old\n").unwrap();

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let stub = Stub::start(move |_, _| {
        let _ = started_tx.send(());
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10));
        (200, reply("```\nnew\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir.path())
        .arg("--config")
        .arg(&cfg)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .args(["-j", "1", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (line_tx, line_rx) = mpsc::channel();
    let reader_handle = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            let _ = line_tx.send(serde_json::from_str::<Value>(&line).unwrap());
        }
    });

    // Send slow edit and wait until the stub actually receives its HTTP request.
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["slow.txt"],"instruction":"x","write":true}}})
    )
    .unwrap();
    stdin.flush().unwrap();
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("stub should receive slow edit request");

    // Send ping while slow edit is blocked (even with -j 1 semaphore full).
    writeln!(stdin, "{}", json!({"jsonrpc":"2.0","id":2,"method":"ping"})).unwrap();
    stdin.flush().unwrap();

    // Ping must complete before the slow edit is released.
    let first = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("ping reply should arrive while slow edit is still in-flight");
    assert_eq!(first["id"], 2);
    assert_eq!(first["result"], json!({}));

    // Close stdin BEFORE releasing the slow edit to also verify EOF drains in-flight tasks.
    drop(stdin);
    let _ = release_tx.send(());

    let second = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slow edit reply should be flushed before server exits on EOF");
    assert_eq!(second["id"], 1);
    assert_eq!(second["result"]["isError"], false);
    assert_eq!(
        second["result"]["structuredContent"]["files"][0]["written"],
        true
    );

    let status = child.wait().unwrap();
    assert!(status.success());
    reader_handle.join().unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("slow.txt")).unwrap(),
        "new\n"
    );
}

#[test]
fn no_ready_provider_gives_actionable_error() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "fallback = [\"zenmux\", \"openrouter\"]\n");
    mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["gen", "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("ZENMUX_API_KEY"));
}

#[test]
fn providers_lists_presets() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let names: Vec<&str> = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["local", "openrouter", "zenmux"]);
}

#[test]
fn fill_supports_context_and_verify_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let original = "def add(a, b):\n    # MERCURY:FILL return the sum\n";
    std::fs::write(dir.path().join("m.py"), original).unwrap();
    std::fs::write(dir.path().join("ref.py"), "CONST = 42\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```python\nreturn a + b + CONST\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "m.py",
            "-c",
            "ref.py",
            "--max-tokens",
            "321",
            "--verify",
            "exit 7",
        ])
        .assert()
        .code(3);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("m.py")).unwrap(),
        original
    );
    let req = stub.last();
    assert_eq!(req["max_tokens"], 321);
    let prompt = user_prompt(&req);
    assert!(prompt.contains("Reference file `ref.py`"));
    assert!(prompt.contains("CONST = 42"));
}

#[test]
fn batch_forwards_temperature_context_and_max_tokens() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ctx.txt"), "CTX_MARKER\n").unwrap();
    std::fs::write(dir.path().join("e.txt"), "old\n").unwrap();
    std::fs::write(dir.path().join("f.txt"), "before\n# MERCURY:FILL\nafter\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"g","op":"gen","prompt":"hi","context":["ctx.txt"],"max_tokens":123}
{"id":"e","op":"edit","file":"e.txt","instruction":"x","context":["ctx.txt"],"temperature":0.7}
{"id":"f","op":"fill","file":"f.txt","context":["ctx.txt"],"max_tokens":256}"#;
    mercury(dir.path(), &cfg)
        .args(["-j", "1", "-t", "0.4", "batch"])
        .write_stdin(jobs)
        .assert()
        .success();

    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    // Gen job: inherits global temperature 0.4, uses per-job max_tokens 123 and context
    assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-5);
    assert_eq!(reqs[0]["max_tokens"], 123);
    assert!(user_prompt(&reqs[0]).contains("CTX_MARKER"));
    // Edit job: overrides temperature to 0.7 and includes context
    assert!((reqs[1]["temperature"].as_f64().unwrap() - 0.7).abs() < 1e-5);
    assert!(user_prompt(&reqs[1]).contains("CTX_MARKER"));
    // Fill job: inherits global temperature 0.4, uses per-job max_tokens 256 and context
    assert!((reqs[2]["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-5);
    assert_eq!(reqs[2]["max_tokens"], 256);
    assert!(user_prompt(&reqs[2]).contains("CTX_MARKER"));
}

#[test]
fn batch_verify_rolls_back_all_written_files() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig-a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "orig-b\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nbroken\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"a","op":"edit","file":"a.txt","instruction":"x"}
{"id":"b","op":"edit","file":"b.txt","instruction":"x"}"#;
    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--verify", "exit 7"])
        .write_stdin(jobs)
        .assert()
        .code(3)
        .get_output()
        .clone();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "orig-a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "orig-b\n"
    );
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["written"], false);
    assert_eq!(lines[0]["reverted"], true);
    assert_eq!(lines[1]["written"], false);
    assert_eq!(lines[1]["reverted"], true);
}

#[test]
fn batch_stages_writes_until_all_peer_jobs_finish() {
    use std::sync::Condvar;

    let dir = tempfile::tempdir().unwrap();
    let fast_path = dir.path().join("fast.txt");
    let slow_path = dir.path().join("slow.txt");
    std::fs::write(&fast_path, "orig-fast\n").unwrap();
    std::fs::write(&slow_path, "orig-slow\n").unwrap();

    let fast_replied = Arc::new((Mutex::new(false), Condvar::new()));
    let observed_fast_on_disk = Arc::new(Mutex::new(None::<String>));

    let fast_replied_cb = Arc::clone(&fast_replied);
    let observed_cb = Arc::clone(&observed_fast_on_disk);
    let fast_path_cb = fast_path.clone();

    let stub = Stub::start_concurrent(move |req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("orig-fast") {
            let (lock, cvar) = &*fast_replied_cb;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
            (200, reply("```\nupdated-fast\n```"))
        } else {
            let (lock, cvar) = &*fast_replied_cb;
            let guard = lock.lock().unwrap();
            let _ = cvar
                .wait_timeout_while(guard, Duration::from_secs(5), |replied| !*replied)
                .unwrap();
            // Give the fast job time to finish handling its model response.
            thread::sleep(Duration::from_millis(150));
            let on_disk = std::fs::read_to_string(&fast_path_cb).unwrap();
            *observed_cb.lock().unwrap() = Some(on_disk);
            (200, reply("```\nupdated-slow\n```"))
        }
    });

    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"fast","op":"edit","file":"fast.txt","instruction":"update fast"}
{"id":"slow","op":"edit","file":"slow.txt","instruction":"update slow"}"#;

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "2", "batch", "--write"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();

    assert_eq!(
        observed_fast_on_disk.lock().unwrap().as_deref(),
        Some("orig-fast\n"),
        "fast job must not write to disk while slow sibling job is still in flight"
    );
    assert_eq!(
        std::fs::read_to_string(&fast_path).unwrap(),
        "updated-fast\n"
    );
    assert_eq!(
        std::fs::read_to_string(&slow_path).unwrap(),
        "updated-slow\n"
    );

    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], "fast");
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[0]["written"], true);
    assert_eq!(lines[1]["id"], "slow");
    assert_eq!(lines[1]["ok"], true);
    assert_eq!(lines[1]["written"], true);
}

#[test]
fn batch_context_reads_observe_pre_batch_content() {
    let dir = tempfile::tempdir().unwrap();
    let shared_path = dir.path().join("shared.txt");
    let reader_path = dir.path().join("reader.txt");
    std::fs::write(&shared_path, "ORIGINAL_SHARED\n").unwrap();
    std::fs::write(&reader_path, "orig-reader\n").unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("orig-reader") {
            (200, reply("```\nupdated-reader\n```"))
        } else {
            (200, reply("```\nUPDATED_SHARED\n```"))
        }
    });

    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"writer","op":"edit","file":"shared.txt","instruction":"rewrite shared"}
{"id":"reader","op":"edit","file":"reader.txt","instruction":"use shared","context":["shared.txt"]}"#;

    mercury(dir.path(), &cfg)
        .args(["-j", "1", "batch", "--write"])
        .write_stdin(jobs)
        .assert()
        .success();

    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    let reader_prompt = user_prompt(&reqs[1]);
    assert!(
        reader_prompt.contains("ORIGINAL_SHARED"),
        "context read should observe pre-batch content, got: {reader_prompt}"
    );
    assert!(
        !reader_prompt.contains("UPDATED_SHARED"),
        "context read must not observe peer job's staged edit, got: {reader_prompt}"
    );

    assert_eq!(
        std::fs::read_to_string(&shared_path).unwrap(),
        "UPDATED_SHARED\n"
    );
    assert_eq!(
        std::fs::read_to_string(&reader_path).unwrap(),
        "updated-reader\n"
    );
}

#[test]
fn batch_staged_write_error_marks_only_affected_job_failed() {
    let dir = tempfile::tempdir().unwrap();
    let good_path = dir.path().join("good.txt");
    let bad_path = dir.path().join("bad.txt");
    std::fs::write(&good_path, "orig-good\n").unwrap();
    std::fs::write(&bad_path, "orig-bad\n").unwrap();

    let bad_path_cb = bad_path.clone();
    let stub = Stub::start(move |req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("orig-bad") {
            // Turn the target into a directory after read so the staged atomic write fails
            // deterministically on every platform.
            std::fs::remove_file(&bad_path_cb).unwrap();
            std::fs::create_dir(&bad_path_cb).unwrap();
            (200, reply("```\nupdated-bad\n```"))
        } else {
            (200, reply("```\nupdated-good\n```"))
        }
    });

    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"good","op":"edit","file":"good.txt","instruction":"update good"}
{"id":"bad","op":"edit","file":"bad.txt","instruction":"update bad"}"#;

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "batch", "--write"])
        .write_stdin(jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();

    assert_eq!(
        std::fs::read_to_string(&good_path).unwrap(),
        "updated-good\n"
    );
    assert!(bad_path.is_dir());

    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], "good");
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[0]["written"], true);
    assert!(lines[0].get("error").is_none());

    assert_eq!(lines[1]["id"], "bad");
    assert_eq!(lines[1]["ok"], false);
    assert_eq!(lines[1]["written"], false);
    let err = lines[1]["error"].as_str().unwrap_or_default();
    assert!(
        err.contains("directory"),
        "expected directory write error, got: {err}"
    );
}

#[test]
fn mcp_supports_fill_generate_and_batch_options_and_verify_implies_write() {
    let dir = tempfile::tempdir().unwrap();
    let fill_orig = "fn f() {\n    // MERCURY:FILL body\n}\n";
    std::fs::write(dir.path().join("f.rs"), fill_orig).unwrap();
    std::fs::write(dir.path().join("b.txt"), "orig\n").unwrap();
    std::fs::write(dir.path().join("ctx.rs"), "const K: i32 = 9;\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rust\nlet x = K;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"f.rs","context_files":["ctx.rs"],"max_tokens":111,"verify":"exit 7"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi","max_tokens":77}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"id":"b","op":"edit","file":"b.txt","instruction":"x"}],"verify":"exit 7"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let mut replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Concurrent dispatch may reply out of order.
    replies.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(replies.len(), 4);

    // Schema checks
    let tools = replies[0]["result"]["tools"].as_array().unwrap();
    let fill_props = &tools[1]["inputSchema"]["properties"];
    assert!(fill_props.get("verify").is_some());
    assert!(fill_props.get("context_files").is_some());
    assert!(fill_props.get("max_tokens").is_some());
    assert!(tools[2]["inputSchema"]["properties"]
        .get("max_tokens")
        .is_some());
    assert!(tools[3]["inputSchema"]["properties"]
        .get("verify")
        .is_some());

    // mercury_fill: verify implied write, failed verify rolled back f.rs
    assert_eq!(replies[1]["result"]["isError"], true);
    assert_eq!(
        replies[1]["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("f.rs")).unwrap(),
        fill_orig
    );

    // mercury_generate: ok and max_tokens forwarded
    assert_eq!(replies[2]["result"]["isError"], false);

    // mercury_batch: verify implied write, failed verify rolled back b.txt
    assert_eq!(replies[3]["result"]["isError"], true);
    assert_eq!(
        replies[3]["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        replies[3]["result"]["structuredContent"]["results"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "orig\n"
    );

    // Requests arrive concurrently, so find each by content rather than order.
    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    let fill_req = reqs
        .iter()
        .find(|r| user_prompt(r).contains("MERCURY") || user_prompt(r).contains("hole"))
        .expect("fill request");
    assert_eq!(fill_req["max_tokens"], 111);
    assert!(user_prompt(fill_req).contains("const K: i32 = 9;"));
    assert!(reqs.iter().any(|r| r["max_tokens"] == 77));
}

#[test]
fn extra_preserves_null_and_nested_json_values() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "hi",
            "--extra",
            "seed=null",
            "--extra",
            r#"nested={"a":null,"b":[1,null]}"#,
        ])
        .assert()
        .success();
    let req = stub.last();
    assert_eq!(req.get("seed"), Some(&Value::Null));
    assert_eq!(req["nested"], json!({"a": null, "b": [1, null]}));
}

#[test]
fn exit_codes_distinguish_total_failure_from_partial_and_truncation() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (400, json!({"error": "bad"})));
    let cfg = stub_config(dir.path(), &stub.url);

    // Total non-truncation failure on edit -> exit 1
    mercury(dir.path(), &cfg)
        .args(["edit", "missing.txt", "-i", "x"])
        .assert()
        .code(1);

    // Total non-truncation failure on batch -> exit 1
    mercury(dir.path(), &cfg)
        .args(["batch"])
        .write_stdin(r#"{"id":"m","op":"edit","file":"missing.txt","instruction":"x"}"#)
        .assert()
        .code(1);

    // Truncation on single batch gen job -> exit 4
    let trunc_stub = Stub::start(|_, _| {
        let mut r = reply("half");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let trunc_cfg = stub_config(dir.path(), &trunc_stub.url);
    mercury(dir.path(), &trunc_cfg)
        .args(["batch"])
        .write_stdin(r#"{"id":"g","op":"gen","prompt":"hi"}"#)
        .assert()
        .code(4);
}

#[test]
fn preview_unchanged_file_prints_notice_to_stderr() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("same.rs"), "fn same() {}\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rust\nfn same() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "same.rs", "-i", "no-op"])
        .assert()
        .success()
        .stdout("")
        .stderr(predicates::str::contains("mercury: no change to same.rs"));
}

#[cfg(unix)]
#[test]
fn interactive_tty_stdin_exits_with_code_2() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let cfg = write_config(dir.path(), "");
    let bin = assert_cmd::cargo::cargo_bin!("mercury");

    let run_with_pty = |args: &[&str]| -> i32 {
        let script = r#"
import os, pty, subprocess, sys
master, slave = pty.openpty()
try:
    p = subprocess.Popen(sys.argv[1:], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.close(slave)
    try:
        rc = p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = 124
    sys.exit(rc)
finally:
    os.close(master)
"#;
        let status = std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(bin)
            .arg("--config")
            .arg(&cfg)
            .args(args)
            .current_dir(dir.path())
            .status()
            .expect("python3 required for pty test");
        status.code().unwrap_or(-1)
    };

    assert_eq!(run_with_pty(&["edit", "a.txt", "-i", "-"]), 2);
    assert_eq!(run_with_pty(&["batch"]), 2);
    assert_eq!(run_with_pty(&["batch", "-"]), 2);
    assert_eq!(run_with_pty(&["gen"]), 2);
    assert_eq!(run_with_pty(&["gen", "-"]), 2);
}

#[cfg(unix)]
#[test]
fn interactive_tty_stdin_json_emits_envelope_on_stdout() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let cfg = write_config(dir.path(), "");
    let bin = assert_cmd::cargo::cargo_bin!("mercury");

    let run_with_pty = |args: &[&str]| -> (i32, Vec<u8>, Vec<u8>) {
        let script = r#"
import os, pty, subprocess, sys
master, slave = pty.openpty()
try:
    p = subprocess.Popen(sys.argv[1:], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.close(slave)
    try:
        out, err = p.communicate(timeout=5)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        rc = 124
    sys.stdout.buffer.write(out)
    sys.stderr.buffer.write(err)
    sys.exit(rc)
finally:
    os.close(master)
"#;
        let output = std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(bin)
            .arg("--config")
            .arg(&cfg)
            .args(args)
            .current_dir(dir.path())
            .output()
            .expect("python3 required for pty test");
        (
            output.status.code().unwrap_or(-1),
            output.stdout,
            output.stderr,
        )
    };

    for (args, expected_err) in [
        (
            &["--json", "edit", "a.txt", "-i", "-"][..],
            "edit -i - needs instruction text on stdin",
        ),
        (
            &["--json", "batch"][..],
            "batch needs a JSONL file or jobs on stdin",
        ),
        (
            &["--json", "batch", "-"][..],
            "batch needs a JSONL file or jobs on stdin",
        ),
        (
            &["--json", "gen", "-"][..],
            "gen needs a PROMPT argument or text on stdin",
        ),
        (
            &["--json", "keys", "set", "zenmux"][..],
            "keys set --json cannot prompt interactively on a terminal; pipe the API key on stdin",
        ),
        (
            &["keys", "set", "zenmux", "--json"][..],
            "keys set --json cannot prompt interactively on a terminal; pipe the API key on stdin",
        ),
    ] {
        let (code, stdout, stderr) = run_with_pty(args);
        assert_eq!(code, 2, "args: {args:?}");
        assert!(
            stderr.is_empty(),
            "expected empty stderr for {args:?}, got: {}",
            String::from_utf8_lossy(&stderr)
        );
        let v: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error_code"], "usage_error");
        assert_eq!(v["error"], expected_err);
    }
}

#[test]
fn init_json_emits_envelope_and_writes_config() {
    let dir = tempfile::tempdir().unwrap();
    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join("xdg"))
        .env_remove("MERCURY_CONFIG")
        .args(["init", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["path"], ".mercury.toml");
    assert!(dir.path().join(".mercury.toml").exists());

    // Plain text mode writes the file and prints concise next-steps guidance.
    let plain_dir = tempfile::tempdir().unwrap();
    let plain_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(plain_dir.path())
        .env("XDG_CONFIG_HOME", plain_dir.path().join("xdg"))
        .env_remove("MERCURY_CONFIG")
        .args(["init"])
        .assert()
        .success()
        .get_output()
        .clone();
    let plain_stdout = String::from_utf8(plain_out.stdout).unwrap();
    assert!(
        plain_stdout.starts_with("wrote .mercury.toml\n"),
        "expected wrote line first, got: {plain_stdout}"
    );
    assert!(plain_stdout.contains("ZENMUX_API_KEY"));
    assert!(plain_stdout.contains("mercury doctor"));

    // --quiet suppresses next-steps guidance in plain-text mode.
    let quiet_dir = tempfile::tempdir().unwrap();
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(quiet_dir.path())
        .env("XDG_CONFIG_HOME", quiet_dir.path().join("xdg"))
        .env_remove("MERCURY_CONFIG")
        .args(["init", "--quiet"])
        .assert()
        .success()
        .stdout("wrote .mercury.toml\n");
}

#[test]
fn init_recovers_from_malformed_local_and_global_configs() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");
    let global_cfg = xdg.join("mercury").join("config.toml");
    std::fs::create_dir_all(global_cfg.parent().unwrap()).unwrap();

    let malformed_global = "default = \"nonexistent\"\nunknown_field = 123\n";
    let malformed_local = "not valid toml = [[\n";
    std::fs::write(&global_cfg, malformed_global).unwrap();
    let local_cfg = dir.path().join(".mercury.toml");
    std::fs::write(&local_cfg, malformed_local).unwrap();

    let init_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("XDG_CONFIG_HOME", &xdg)
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // Without --force, init fails with exit code 1 and leaves malformed local config intact.
    let err_out = init_cmd()
        .args(["init"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let err_stderr = String::from_utf8_lossy(&err_out.stderr);
    assert!(
        err_stderr.contains("already exists"),
        "expected overwrite guard message, got: {err_stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(&local_cfg).unwrap(),
        malformed_local
    );

    // Without --force in --json mode, error envelope is emitted on stdout with exit code 1.
    let json_err_out = init_cmd()
        .args(["init", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert!(json_err_out.stderr.is_empty());
    let json_err: Value = serde_json::from_slice(&json_err_out.stdout).unwrap();
    assert_eq!(json_err["ok"], false);
    assert!(
        json_err["error"]
            .as_str()
            .unwrap_or("")
            .contains("already exists"),
        "expected overwrite guard in json error, got: {json_err}"
    );
    assert_eq!(
        std::fs::read_to_string(&local_cfg).unwrap(),
        malformed_local
    );

    // `mercury init --force` overwrites the malformed local config even when global is malformed.
    init_cmd()
        .args(["init", "--force"])
        .assert()
        .success()
        .stdout(predicates::str::starts_with("wrote .mercury.toml\n"));
    assert_eq!(
        std::fs::read_to_string(&local_cfg).unwrap(),
        mercury::config::STARTER_CONFIG
    );

    // Corrupt local config again and verify `mercury init --force --json`.
    std::fs::write(&local_cfg, malformed_local).unwrap();
    let force_json_out = init_cmd()
        .args(["init", "--force", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&force_json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["path"], ".mercury.toml");
    assert_eq!(
        std::fs::read_to_string(&local_cfg).unwrap(),
        mercury::config::STARTER_CONFIG
    );

    // Without --force, `mercury init --global` fails with exit code 1 on malformed global config.
    let global_err = init_cmd()
        .args(["init", "--global"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let global_err_stderr = String::from_utf8_lossy(&global_err.stderr);
    assert!(
        global_err_stderr.contains("already exists"),
        "expected overwrite guard for global config, got: {global_err_stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(&global_cfg).unwrap(),
        malformed_global
    );

    // `mercury init --global --force` overwrites the malformed global config.
    init_cmd()
        .args(["init", "--global", "--force"])
        .assert()
        .success()
        .stdout(predicates::str::starts_with(format!(
            "wrote {}\n",
            global_cfg.display()
        )));
    assert_eq!(
        std::fs::read_to_string(&global_cfg).unwrap(),
        mercury::config::STARTER_CONFIG
    );

    // After recovering both configs, normal commands like `providers` succeed.
    init_cmd().args(["providers"]).assert().success();
}

#[test]
fn json_usage_errors_emit_envelope_on_stdout() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let out = mercury(dir.path(), &cfg)
        .args(["--json", "edit"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(out.stderr.is_empty());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(!v["error"].as_str().unwrap_or("").is_empty());

    // --json after the subcommand also formats usage errors as JSON.
    let out = mercury(dir.path(), &cfg)
        .args(["edit", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(out.stderr.is_empty());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(!v["error"].as_str().unwrap_or("").is_empty());

    // --json after "--" must not trigger JSON error mode.
    let out = mercury(dir.path(), &cfg)
        .args(["--bogus", "--", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(out.stdout.is_empty());
    assert!(!out.stderr.is_empty());
}

#[test]
fn empty_gen_prompt_exits_with_usage_code_and_json_envelope() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let plain_arg = mercury(dir.path(), &cfg)
        .args(["gen", "   "])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(plain_arg.stdout.is_empty());
    assert_eq!(
        String::from_utf8(plain_arg.stderr).unwrap(),
        "mercury: empty prompt\n"
    );

    let json_arg = mercury(dir.path(), &cfg)
        .args(["--json", "gen", ""])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(json_arg.stderr.is_empty());
    let v: Value = serde_json::from_slice(&json_arg.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"], "empty prompt");

    for args in [&["--json", "gen"][..], &["--json", "gen", "-"][..]] {
        let out = mercury(dir.path(), &cfg)
            .args(args)
            .write_stdin("   \t\n")
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stderr.is_empty());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "empty prompt");
    }

    let plain_stdin = mercury(dir.path(), &cfg)
        .args(["gen"])
        .write_stdin("  \n")
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(plain_stdin.stdout.is_empty());
    assert_eq!(
        String::from_utf8(plain_stdin.stderr).unwrap(),
        "mercury: empty prompt\n"
    );
}

#[test]
fn multi_file_edit_lines_exits_with_usage_code_and_json_envelope() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();
    let cfg = write_config(dir.path(), "");

    let plain = mercury(dir.path(), &cfg)
        .args(["edit", "a.txt", "b.txt", "-i", "rename", "--lines", "1:1"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(plain.stdout.is_empty());
    assert_eq!(
        String::from_utf8(plain.stderr).unwrap(),
        "mercury: --lines applies to a single file\n"
    );

    let json_out = mercury(dir.path(), &cfg)
        .args([
            "--json", "edit", "a.txt", "b.txt", "-i", "rename", "--lines", "1:1",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(json_out.stderr.is_empty());
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"], "--lines applies to a single file");
}

#[test]
fn help_mentions_exit_code_4_truncated_output() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let help = mercury(dir.path(), &cfg)
        .arg("--help")
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(help.stdout).unwrap();
    assert!(
        stdout.contains("4 some jobs failed or output truncated"),
        "expected exit-4 truncation note in --help, got:\n{stdout}"
    );
}

#[test]
fn json_help_and_version_exit_zero_with_plain_text() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let help = mercury(dir.path(), &cfg)
        .args(["--json", "--help"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(help.stderr.is_empty());
    let help_stdout = String::from_utf8(help.stdout).unwrap();
    assert!(help_stdout.contains("Usage:"));

    let version = mercury(dir.path(), &cfg)
        .args(["--json", "--version"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(version.stderr.is_empty());
    let version_stdout = String::from_utf8(version.stdout).unwrap();
    assert!(version_stdout.contains("mercury"));
}

#[test]
fn gen_quiet_keeps_truncation_warning_while_suppressing_stats() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        let mut r = reply("partial output");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let quiet_out = mercury(dir.path(), &cfg)
        .args(["gen", "-q", "say hi"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(quiet_out.stdout).unwrap(),
        "partial output\n"
    );
    let quiet_stderr = String::from_utf8(quiet_out.stderr).unwrap();
    assert!(
        quiet_stderr.contains("warning: output hit max_tokens and was cut off"),
        "stderr: {quiet_stderr}"
    );
    assert!(
        !quiet_stderr.contains("out tok"),
        "stats line should remain suppressed under -q; stderr: {quiet_stderr}"
    );

    let noisy_out = mercury(dir.path(), &cfg)
        .args(["gen", "say hi"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let noisy_stderr = String::from_utf8(noisy_out.stderr).unwrap();
    assert!(noisy_stderr.contains("warning: output hit max_tokens and was cut off"));
    assert!(noisy_stderr.contains("out tok"));
}

#[test]
fn providers_clean_env_marks_local_not_configured() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let local = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "local")
        .unwrap();
    assert_eq!(local["ready"], false);

    let text_out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let text = String::from_utf8(text_out.stdout).unwrap();
    let local_line = text.lines().find(|l| l.starts_with("local")).unwrap();
    assert!(
        local_line.contains("not configured"),
        "expected `not configured` in: {local_line}"
    );
}

#[test]
fn init_then_doctor_skips_unconfigured_local() {
    let dir = tempfile::tempdir().unwrap();
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join("xdg"))
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .arg("init")
        .assert()
        .success();

    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join("xdg"))
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["--json", "doctor"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let config_files: Vec<&str> = v["config_files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert!(
        config_files.iter().any(|p| p.ends_with(".mercury.toml")),
        "expected .mercury.toml in config_files: {config_files:?}"
    );
    let local = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "local")
        .unwrap();
    assert_eq!(local["status"], "not_configured");
    assert_eq!(local["in_auto"], false);
}

#[test]
fn doctor_respects_provider_and_model_flags() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .args([
            "doctor",
            "--provider",
            "zenmux",
            "--model",
            "custom-model",
            "--json",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["config_files"].as_array().unwrap().len(), 1);
    let providers = v["providers"].as_array().unwrap();
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0]["name"], "zenmux");
    assert_eq!(providers[0]["model"], "custom-model");
    assert_eq!(providers[0]["status"], "missing_key");

    // Also verify against a live stub server that --model is sent in the request.
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg_stub = stub_config(dir.path(), &stub.url);
    let out = mercury(dir.path(), &cfg_stub)
        .args([
            "doctor",
            "--provider",
            "stub",
            "--model",
            "override-model",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let providers = v["providers"].as_array().unwrap();
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0]["name"], "stub");
    assert_eq!(providers[0]["model"], "override-model");
    assert_eq!(providers[0]["status"], "ok");
    assert_eq!(stub.last()["model"], "override-model");
}

#[test]
fn doctor_unknown_provider_errors() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    mercury(dir.path(), &cfg)
        .args(["doctor", "--provider", "nope"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("unknown provider `nope`"));
}

#[test]
fn providers_plain_text_names_missing_key_env_vars() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        r#"
[providers.custom]
base_url = "https://example.invalid/v1"
model = "custom-model"
api_key_env = "MERCURY_TEST_CUSTOM_KEY"
"#,
    );

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("MERCURY_TEST_CUSTOM_KEY")
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let text = String::from_utf8(out.stdout).unwrap();
    let local_line = text.lines().find(|l| l.starts_with("local")).unwrap();
    assert!(
        local_line.contains("not configured"),
        "expected `not configured` in: {local_line}"
    );
    let zenmux_line = text.lines().find(|l| l.starts_with("zenmux")).unwrap();
    assert!(
        zenmux_line.contains("$ZENMUX_API_KEY"),
        "expected `$ZENMUX_API_KEY` in: {zenmux_line}"
    );
    let openrouter_line = text.lines().find(|l| l.starts_with("openrouter")).unwrap();
    assert!(
        openrouter_line.contains("$OPENROUTER_API_KEY"),
        "expected `$OPENROUTER_API_KEY` in: {openrouter_line}"
    );
    let custom_line = text.lines().find(|l| l.starts_with("custom")).unwrap();
    assert!(
        custom_line.contains("$MERCURY_TEST_CUSTOM_KEY"),
        "expected `$MERCURY_TEST_CUSTOM_KEY` in: {custom_line}"
    );
}

#[test]
fn doctor_explicit_local_probes_default_preset_url() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    for use_env in [false, true] {
        let mut cmd = mercury(dir.path(), &cfg);
        if use_env {
            cmd.env("MERCURY_PROVIDER", "local")
                .args(["doctor", "--json"]);
        } else {
            cmd.args(["doctor", "--provider", "local", "--json"]);
        }
        let out = cmd.output().unwrap();
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        let providers = v["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0]["name"], "local");
        assert_eq!(providers[0]["base_url"], "http://127.0.0.1:30000/v1");
        assert_ne!(
            providers[0]["status"], "not_configured",
            "explicit local should probe instead of returning not_configured: {v}"
        );
        assert_eq!(providers[0]["in_auto"], false);
    }
}

#[test]
fn doctor_preserves_configured_timeout_secs() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        std::thread::sleep(std::time::Duration::from_millis(2000));
        (200, reply("ok"))
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"
[providers.slow]
base_url = "{}"
model = "slow-model"
timeout_secs = 1
"#,
            stub.url
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .args(["doctor", "--provider", "slow", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let providers = v["providers"].as_array().unwrap();
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0]["name"], "slow");
    assert_eq!(providers[0]["status"], "error");
    assert!(
        providers[0]["detail"]
            .as_str()
            .unwrap_or("")
            .contains("timed out"),
        "expected timeout detail when timeout_secs = 1 is preserved, got: {v}"
    );
}

#[test]
fn duplicate_write_targets_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nB\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // edit: the same file twice (via an alias) runs once; the duplicate fails.
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "edit", "a.txt", "./a.txt", "-i", "x", "--write"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["files"][0]["written"], true);
    assert!(v["files"][1]["error"]
        .as_str()
        .unwrap()
        .contains("duplicate target"));
    assert_eq!(stub.count(), 1);

    // batch: same rule across jobs.
    let jobs = r#"{"id":"1","op":"edit","file":"a.txt","instruction":"x"}
{"id":"2","op":"edit","file":"a.txt","instruction":"y"}"#;
    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--write"])
        .write_stdin(jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[1]["ok"], false);

    // No temp files are left behind.
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains("mercury-tmp"))
        .collect();
    assert!(leftovers.is_empty());
}

#[cfg(unix)]
#[test]
fn write_through_symlink_keeps_the_link() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("real.txt"), "old\n").unwrap();
    std::os::unix::fs::symlink("real.txt", dir.path().join("link.txt")).unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "link.txt", "-i", "x", "--write"])
        .assert()
        .success();
    assert!(std::fs::symlink_metadata(dir.path().join("link.txt"))
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("real.txt")).unwrap(),
        "new\n"
    );
}

#[test]
fn doctor_probes_providers_concurrently_in_alphabetical_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));

    let make_delayed_stub = |status: u16, body: Value| {
        let in_flight = in_flight.clone();
        let max_in_flight = max_in_flight.clone();
        Stub::start(move |_, _| {
            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            max_in_flight.fetch_max(cur, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(250));
            in_flight.fetch_sub(1, Ordering::SeqCst);
            (status, body.clone())
        })
    };

    let stub_alpha = make_delayed_stub(200, reply("ok"));
    let stub_beta = make_delayed_stub(500, json!({"error": "upstream down"}));
    let stub_local = make_delayed_stub(200, reply("ok"));

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "alpha"
fallback = ["alpha", "beta"]

[providers.beta]
base_url = "{beta}"
model = "beta-model"

[providers.alpha]
base_url = "{alpha}"
model = "alpha-model"

[providers.local]
base_url = "{local}"
model = "local-model"
"#,
            alpha = stub_alpha.url,
            beta = stub_beta.url,
            local = stub_local.url,
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["--json", "doctor"])
        .assert()
        .success()
        .get_output()
        .clone();

    assert_eq!(
        max_in_flight.load(Ordering::SeqCst),
        3,
        "all 3 ready providers should be probed concurrently"
    );

    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let providers = v["providers"].as_array().unwrap();
    let names: Vec<&str> = providers
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    let statuses: Vec<&str> = providers
        .iter()
        .map(|p| p["status"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["alpha", "beta", "local", "openrouter", "zenmux"]);
    assert_eq!(
        statuses,
        ["ok", "error", "ok", "missing_key", "missing_key"]
    );
    assert_eq!(providers[0]["reply"], "ok");
    assert!(providers[0]["latency_ms"].as_u64().is_some());
    assert_eq!(providers[2]["reply"], "ok");
    assert!(providers[1]["detail"].as_str().is_some());
    assert_eq!(
        providers[3]["detail"],
        "set $OPENROUTER_API_KEY or run `mercury keys set OPENROUTER_API_KEY`"
    );
    assert_eq!(
        providers[4]["detail"],
        "set $ZENMUX_API_KEY or run `mercury keys set ZENMUX_API_KEY`"
    );

    // Plain-text output also preserves alphabetical order.
    let plain = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .arg("doctor")
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(plain.stdout).unwrap();
    let row_names: Vec<&str> = stdout
        .lines()
        .skip(1)
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    assert_eq!(
        row_names,
        ["alpha", "beta", "local", "openrouter", "zenmux"]
    );
}

#[test]
fn doctor_exits_with_error_when_no_provider_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let stub_local = Stub::start(|_, _| (503, json!({"error": "unavailable"})));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"[providers.local]
base_url = "{local}"
model = "local-model"
"#,
            local = stub_local.url,
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["--json", "doctor"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let statuses: Vec<&str> = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses, ["error", "missing_key", "missing_key"]);

    mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .arg("doctor")
        .assert()
        .code(1)
        .stdout(predicates::str::contains("No provider answered."));
}

#[test]
fn fallback_exhaustion_lists_all_providers_with_hints_and_redacts_secrets() {
    let dir = tempfile::tempdir().unwrap();
    let dead = TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_url = format!("http://{}/v1", dead.local_addr().unwrap());
    drop(dead);

    let secret = "sk-super-secret-test-key-9999";
    let auth_fail = Stub::start(move |_, _| {
        (
            401,
            json!({"error": {"message": format!("Invalid API key: {secret}")}}),
        )
    });
    let not_found = Stub::start(|_, _| (404, json!({"error": {"message": "Model not found"}})));

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["local", "zenmux", "openrouter"]
[providers.local]
base_url = "{dead_url}"
model = "local-dllm"
[providers.zenmux]
base_url = "{}"
model = "zenmux-dllm"
api_key_env = "MERCURY_TEST_ZENMUX_KEY"
[providers.openrouter]
base_url = "{}"
model = "missing/model-v9"
api_key_env = "MERCURY_TEST_OR_KEY"
"#,
            auth_fail.url, not_found.url
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ZENMUX_KEY", secret)
        .env("MERCURY_TEST_OR_KEY", "or-test-key-1234")
        .args(["gen", "hi"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("all 3 providers failed"),
        "stderr: {stderr}"
    );
    let p_local = stderr.find("- local:").expect("local attempt");
    let p_zenmux = stderr.find("- zenmux:").expect("zenmux attempt");
    let p_or = stderr.find("- openrouter:").expect("openrouter attempt");
    assert!(p_local < p_zenmux && p_zenmux < p_or, "stderr: {stderr}");
    assert!(stderr.contains("connection refused"), "stderr: {stderr}");
    assert!(stderr.contains("MERCURY_LOCAL_URL"), "stderr: {stderr}");
    assert!(
        !stderr.contains("error sending request"),
        "raw reqwest error leaked: {stderr}"
    );
    assert!(stderr.contains("HTTP 401"), "stderr: {stderr}");
    assert!(
        stderr.contains("MERCURY_TEST_ZENMUX_KEY"),
        "stderr: {stderr}"
    );
    assert!(!stderr.contains(secret), "secret leaked: {stderr}");
    assert!(stderr.contains("HTTP 404"), "stderr: {stderr}");
    assert!(stderr.contains("missing/model-v9"), "stderr: {stderr}");
    assert!(stderr.contains(&not_found.url), "stderr: {stderr}");

    // --json preserves {ok: false, error: ...} schema and redacts secrets.
    let json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ZENMUX_KEY", secret)
        .env("MERCURY_TEST_OR_KEY", "or-test-key-1234")
        .args(["--json", "gen", "hi"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    let err = v["error"].as_str().unwrap();
    assert!(err.contains("all 3 providers failed"));
    assert!(!err.contains(secret));
}

#[test]
fn http_status_hints_for_billing_and_rate_limit() {
    let dir = tempfile::tempdir().unwrap();
    let billing = Stub::start(|_, _| (402, json!({"error": {"message": "Insufficient credits"}})));
    let cfg = stub_config(dir.path(), &billing.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("HTTP 402"))
        .stderr(predicates::str::contains("credits"));

    let rate_limit = Stub::start(|_, _| (429, json!({"message": "Too many requests"})));
    let cfg = stub_config(dir.path(), &rate_limit.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("HTTP 429"))
        .stderr(predicates::str::contains("-j"))
        .stderr(predicates::str::contains("fallback"));
}

#[test]
fn doctor_batch_and_mcp_surface_enriched_errors_without_breaking_schemas() {
    let dir = tempfile::tempdir().unwrap();
    let auth_fail = Stub::start(|_, _| (401, json!({"error": {"message": "Bad token"}})));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-dllm"
api_key_env = "MERCURY_TEST_STUB_KEY"
"#,
            auth_fail.url
        ),
    );

    // 1. mercury doctor --json
    let doc_json = mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_STUB_KEY", "sk-doctor-secret-1234")
        .args(["--json", "doctor"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&doc_json.stdout).unwrap();
    let stub_row = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "stub")
        .unwrap();
    assert_eq!(stub_row["status"], "error");
    let detail = stub_row["detail"].as_str().unwrap();
    assert!(detail.contains("HTTP 401"));
    assert!(detail.contains("MERCURY_TEST_STUB_KEY"));
    assert!(
        !detail.contains('\n'),
        "doctor detail must be single-line: {detail}"
    );

    // 2. mercury batch JSONL
    let batch_out = mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_STUB_KEY", "sk-doctor-secret-1234")
        .args(["batch"])
        .write_stdin(r#"{"id":"g1","op":"gen","prompt":"hi"}"#)
        .assert()
        .code(1)
        .get_output()
        .clone();
    let line: Value =
        serde_json::from_str(String::from_utf8(batch_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(line["id"], "g1");
    assert_eq!(line["ok"], false);
    assert!(line["error"]
        .as_str()
        .unwrap()
        .contains("MERCURY_TEST_STUB_KEY"));

    // 3. mercury mcp tools/call
    let mcp_in = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mercury_generate",
            "arguments": { "prompt": "hi" }
        }
    })
    .to_string();
    let mcp_out = mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_STUB_KEY", "sk-doctor-secret-1234")
        .arg("mcp")
        .write_stdin(mcp_in)
        .assert()
        .success()
        .get_output()
        .clone();
    let reply: Value =
        serde_json::from_str(String::from_utf8(mcp_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(reply["result"]["isError"], true);
    let text = reply["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("HTTP 401"));
    assert!(text.contains("MERCURY_TEST_STUB_KEY"));
}

// ---------------------------------------------------------------- gen --stream

fn sse(deltas: &[&str], finish: &str) -> Value {
    let mut events: Vec<Value> = deltas
        .iter()
        .map(|d| json!({ "model": "stub-dllm", "choices": [{ "delta": { "content": d } }] }))
        .collect();
    events.push(json!({ "choices": [{ "delta": {}, "finish_reason": finish }] }));
    events
        .push(json!({ "choices": [], "usage": { "prompt_tokens": 100, "completion_tokens": 50 } }));
    json!({ "__sse": events })
}

fn two_provider_config(dir: &Path, first: &str, second: &str) -> PathBuf {
    write_config(
        dir,
        &format!(
            r#"default = "auto"
fallback = ["first", "second"]
[providers.first]
base_url = "{first}"
model = "m1"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
[providers.second]
base_url = "{second}"
model = "m2"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#
        ),
    )
}

#[test]
fn gen_stream_prints_deltas_strips_think_and_reports_cost() {
    let stub = Stub::start(|_, _| {
        (
            200,
            sse(&["<thi", "nk>plan</think>\n", "Hello", ", world"], "stop"),
        )
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "say hi"])
        .assert()
        .success()
        .stdout("Hello, world\n")
        .stderr(predicates::str::contains("50 out tok"))
        .stderr(predicates::str::contains("$0.0002"));
    let req = stub.last();
    assert_eq!(req["stream"], true);
    assert_eq!(req["stream_options"]["include_usage"], true);
}

#[test]
fn gen_stream_handles_servers_that_ignore_stream() {
    let stub = Stub::start(|_, _| (200, reply("whole answer")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .success()
        .stdout("whole answer\n");
}

#[test]
fn gen_stream_falls_back_before_first_token_only() {
    // Before any text: the next provider takes over.
    let down = Stub::start(|_, _| (503, json!({ "error": "down" })));
    let up = Stub::start(|_, _| (200, sse(&["from second"], "stop")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = two_provider_config(dir.path(), &down.url, &up.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .success()
        .stdout("from second\n");

    // After text was printed: the error is reported and nothing is retried elsewhere.
    let broken = Stub::start(|_, _| {
        (
            200,
            json!({ "__sse": [
                { "choices": [{ "delta": { "content": "partial" } }] },
                { "error": { "message": "upstream overloaded" } }
            ] }),
        )
    });
    let spare = Stub::start(|_, _| (200, sse(&["spare"], "stop")));
    let cfg = two_provider_config(dir.path(), &broken.url, &spare.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .code(1)
        .stdout("partial\n")
        .stderr(predicates::str::contains("upstream overloaded"));
    assert_eq!(spare.requests.lock().unwrap().len(), 0);
}

#[test]
fn gen_stream_truncation_exits_partial() {
    let stub = Stub::start(|_, _| (200, sse(&["cut off"], "length")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .code(4)
        .stdout("cut off\n");
}

#[test]
fn gen_stream_survives_missing_done_marker() {
    let stub = Stub::start(|_, _| {
        let mut v = sse(&["no done"], "stop");
        v["__no_done"] = json!(true);
        (200, v)
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .success()
        .stdout("no done\n");
}

#[test]
fn gen_stream_rejects_json_and_code() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), "http://127.0.0.1:9/v1");
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "--stream", "q"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.contains("\n  \"ok\": false"),
        "expected pretty-printed JSON error, got:\n{stdout}"
    );
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["ok"], false);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "--code", "q"])
        .assert()
        .code(2);
}

#[test]
fn gen_stream_estimates_cost_under_max_cost_when_sse_omits_usage() {
    let stub = Stub::start(|_, _| {
        (
            200,
            json!({ "__sse": [
                { "model": "stub-dllm", "choices": [{ "delta": { "content": "Hello" } }] },
                { "choices": [{ "delta": { "content": " world" } }] },
                { "choices": [{ "delta": {}, "finish_reason": "stop" }] }
            ] }),
        )
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["--max-cost", "0.50", "gen", "--stream", "say hi"])
        .assert()
        .success()
        .stdout("Hello world\n")
        .stderr(predicates::str::contains("$"));
}

#[test]
fn gen_stream_retries_http_400_without_stream_options() {
    let stub = Stub::start(|req, _| {
        if req.get("stream_options").is_some() {
            (
                400,
                json!({ "error": { "message": "unknown field: stream_options" } }),
            )
        } else {
            (
                200,
                json!({ "__sse": [
                    { "model": "stub-dllm", "choices": [{ "delta": { "content": "retried ok" } }] },
                    { "choices": [{ "delta": {}, "finish_reason": "stop" }] }
                ] }),
            )
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["--max-cost", "0.50", "gen", "--stream", "q"])
        .assert()
        .success()
        .stdout("retried ok\n");
    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0]["stream"], true);
    assert!(reqs[0].get("stream_options").is_some());
    assert_eq!(reqs[1]["stream"], true);
    assert!(reqs[1].get("stream_options").is_none());

    // An unrelated HTTP 400 fails fast without stripping stream_options or falling back.
    let bad = Stub::start(|_, _| (400, json!({ "error": { "message": "invalid prompt" } })));
    let spare = Stub::start(|_, _| (200, sse(&["spare"], "stop")));
    let cfg = two_provider_config(dir.path(), &bad.url, &spare.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("invalid prompt"));
    assert_eq!(bad.count(), 1);
    assert_eq!(spare.count(), 0);
}

#[test]
fn gen_stream_fails_on_premature_eof_without_done_or_finish_reason() {
    let stub = Stub::start(|_, _| {
        (
            200,
            json!({
                "__sse": [
                    { "model": "stub-dllm", "choices": [{ "delta": { "content": "halfway" } }] }
                ],
                "__no_done": true
            }),
        )
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .code(1)
        .stdout("halfway\n")
        .stderr(predicates::str::contains("prematurely"));
}

#[test]
fn gen_stream_falls_back_after_failure_inside_think_and_resets_filter() {
    let broken_think = Stub::start(|_, _| {
        (
            200,
            json!({
                "__sse": [
                    { "choices": [{ "delta": { "content": "<think>still thinking" } }] },
                    { "error": { "message": "upstream reset mid-think" } }
                ]
            }),
        )
    });
    let spare = Stub::start(|_, _| (200, sse(&["clean fallback"], "stop")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = two_provider_config(dir.path(), &broken_think.url, &spare.url);
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "q"])
        .assert()
        .success()
        .stdout("clean fallback\n");
    assert_eq!(broken_think.count(), 1);
    assert_eq!(spare.count(), 1);
}

// ---------------------------------------------------------------- --profile

fn profile_config(dir: &Path, first: &str, second: &str) -> PathBuf {
    write_config(
        dir,
        &format!(
            r#"default = "auto"
fallback = ["dllm", "plain"]
[providers.dllm]
base_url = "{first}"
model = "llada"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
extra = {{ steps = 32, threshold = 0.9 }}
[providers.dllm.profiles.fast]
steps = 8
block_length = 4
[providers.plain]
base_url = "{second}"
model = "ar"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#
        ),
    )
}

#[test]
fn profile_overrides_extra_and_cli_extra_wins() {
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = profile_config(dir.path(), &stub.url, "http://127.0.0.1:9/v1");
    mercury(dir.path(), &cfg)
        .args(["--profile", "fast", "gen", "q"])
        .assert()
        .success();
    let req = stub.last();
    assert_eq!(req["steps"], 8);
    assert_eq!(req["block_length"], 4);
    assert_eq!(req["threshold"], 0.9);

    // Same via the environment, and --extra still has the last word.
    mercury(dir.path(), &cfg)
        .env("MERCURY_PROFILE", "fast")
        .args(["--extra", "steps=12", "gen", "q"])
        .assert()
        .success();
    let req = stub.last();
    assert_eq!(req["steps"], 12);
    assert_eq!(req["block_length"], 4);
}

#[test]
fn profile_is_skipped_on_providers_that_do_not_define_it() {
    let down = Stub::start(|_, _| (503, json!({ "error": "down" })));
    let plain = Stub::start(|_, _| (200, reply("ok")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = profile_config(dir.path(), &down.url, &plain.url);
    mercury(dir.path(), &cfg)
        .args(["--profile", "fast", "gen", "q"])
        .assert()
        .success()
        .stdout("ok\n");
    let req = plain.last();
    assert!(req.get("steps").is_none());
    assert!(req.get("block_length").is_none());
}

#[test]
fn unknown_profile_is_an_error_that_lists_profiles() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = profile_config(dir.path(), "http://127.0.0.1:9/v1", "http://127.0.0.1:9/v1");
    mercury(dir.path(), &cfg)
        .args(["--profile", "turbo", "gen", "q"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("unknown profile `turbo`"))
        .stderr(predicates::str::contains("dllm.fast"));
}

#[test]
fn providers_lists_profiles() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = profile_config(dir.path(), "http://127.0.0.1:9/v1", "http://127.0.0.1:9/v1");
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    let dllm = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "dllm")
        .unwrap();
    assert_eq!(dllm["profiles"], json!(["fast"]));
    mercury(dir.path(), &cfg)
        .arg("providers")
        .assert()
        .success()
        .stdout(predicates::str::contains("profiles: fast"));
}

#[test]
fn mcp_concurrent_same_file_edits_preserve_both_updates() {
    let dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    std::fs::write(dir.path().join("target.txt"), "base\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.path().join("target.txt"), dir.path().join("link.txt")).unwrap();

    // Read the current file content from the prompt and append the requested tag.
    // Sleeping inside the stub would cause lost updates without per-path locking.
    let stub = Stub::start_concurrent(|req, _| {
        let prompt = user_prompt(req);
        let tag = if prompt.contains("APPEND_ONE") {
            "one"
        } else if prompt.contains("APPEND_TWO") {
            "two"
        } else {
            "three"
        };
        let mut lines = vec!["base"];
        if prompt.contains("\none\n") {
            lines.push("one");
        }
        if prompt.contains("\ntwo\n") {
            lines.push("two");
        }
        if prompt.contains("\nthree\n") {
            lines.push("three");
        }
        lines.push(tag);
        thread::sleep(Duration::from_millis(60));
        (200, reply(&format!("```\n{}\n```", lines.join("\n"))))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let calls = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["target.txt"],"instruction":"APPEND_ONE","write":true}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["sub/../target.txt"],"instruction":"APPEND_TWO","write":true}}}),
        #[cfg(unix)]
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["link.txt"],"instruction":"APPEND_THREE","write":true}}}),
    ];

    let input = calls
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), calls.len());
    for r in &replies {
        assert_eq!(r["result"]["isError"], false, "unexpected error: {r}");
        assert_eq!(
            r["result"]["structuredContent"]["files"][0]["written"],
            true
        );
    }

    let final_text = std::fs::read_to_string(dir.path().join("target.txt")).unwrap();
    assert!(final_text.contains("base\n"), "final={final_text:?}");
    assert!(final_text.contains("one\n"), "final={final_text:?}");
    assert!(final_text.contains("two\n"), "final={final_text:?}");
    #[cfg(unix)]
    assert!(final_text.contains("three\n"), "final={final_text:?}");
}

#[test]
fn mcp_concurrent_verify_calls_serialize_and_rollback_cleanly() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("fail.txt"), "orig-fail\n").unwrap();
    std::fs::write(dir.path().join("pass.txt"), "orig-pass\n").unwrap();

    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&active);
    let m = Arc::clone(&max_active);
    let stub = Stub::start_concurrent(move |_, _| {
        let now = a.fetch_add(1, Ordering::SeqCst) + 1;
        m.fetch_max(now, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(60));
        a.fetch_sub(1, Ordering::SeqCst);
        (200, reply("```\nupdated\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // On Unix, also prove the two verify shell commands never overlap via an atomic mkdir guard.
    #[cfg(unix)]
    let (fail_cmd, pass_cmd) = (
        "mkdir .verify-guard && sleep 0.08 && rmdir .verify-guard && exit 7",
        "mkdir .verify-guard && sleep 0.08 && rmdir .verify-guard && exit 0",
    );
    #[cfg(not(unix))]
    let (fail_cmd, pass_cmd) = ("exit 7", "exit 0");

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["fail.txt"],"instruction":"x","verify":fail_cmd}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["pass.txt"],"instruction":"x","verify":pass_cmd}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    assert_eq!(
        max_active.load(Ordering::SeqCst),
        1,
        "concurrent verify calls must not overlap"
    );

    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();
    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], true);
    assert_eq!(r1["result"]["structuredContent"]["verify"]["passed"], false);
    assert_eq!(
        r1["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("fail.txt")).unwrap(),
        "orig-fail\n"
    );

    let r2 = by_id(2);
    assert_eq!(r2["result"]["isError"], false);
    assert_eq!(r2["result"]["structuredContent"]["verify"]["passed"], true);
    assert_eq!(
        r2["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("pass.txt")).unwrap(),
        "updated\n"
    );
}

#[test]
fn mcp_concurrent_batch_verify_serializes_with_edit_write() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("batch.txt"), "orig-batch\n").unwrap();
    std::fs::write(dir.path().join("edit.txt"), "orig-edit\n").unwrap();

    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let a = Arc::clone(&active);
    let m = Arc::clone(&max_active);
    let stub = Stub::start_concurrent(move |_, _| {
        let now = a.fetch_add(1, Ordering::SeqCst) + 1;
        m.fetch_max(now, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(60));
        a.fetch_sub(1, Ordering::SeqCst);
        (200, reply("```\nupdated\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"id":"b1","op":"edit","file":"batch.txt","instruction":"x"}],"verify":"exit 7"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["edit.txt"],"instruction":"x","write":true}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    assert_eq!(
        max_active.load(Ordering::SeqCst),
        1,
        "mercury_batch with verify must serialize against concurrent mercury_edit write"
    );

    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();
    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], true);
    assert_eq!(r1["result"]["structuredContent"]["verify"]["passed"], false);
    assert_eq!(
        r1["result"]["structuredContent"]["results"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("batch.txt")).unwrap(),
        "orig-batch\n"
    );

    let r2 = by_id(2);
    assert_eq!(r2["result"]["isError"], false);
    assert_eq!(
        r2["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("edit.txt")).unwrap(),
        "updated\n"
    );
}

#[test]
fn mcp_concurrent_disjoint_writes_overlap() {
    use std::sync::Condvar;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "old-a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "old-b\n").unwrap();

    // Rendezvous in the stub: both disjoint write requests must arrive concurrently
    // before either returns. If they were serialized, this would time out.
    let pair = Arc::new((Mutex::new(0usize), Condvar::new()));
    let p = Arc::clone(&pair);
    let stub = Stub::start_concurrent(move |_, _| {
        let (lock, cvar) = &*p;
        let mut arrived = lock.lock().unwrap();
        *arrived += 1;
        if *arrived >= 2 {
            cvar.notify_all();
        } else {
            let (guard, timeout) = cvar
                .wait_timeout_while(arrived, Duration::from_secs(5), |n| *n < 2)
                .unwrap();
            assert!(
                !timeout.timed_out(),
                "disjoint write calls should overlap in execution"
            );
            arrived = guard;
        }
        drop(arrived);
        (200, reply("```\nupdated\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":true}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["b.txt"],"instruction":"x","write":true}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    for r in &replies {
        assert_eq!(r["result"]["isError"], false);
        assert_eq!(
            r["result"]["structuredContent"]["files"][0]["written"],
            true
        );
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "updated\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "updated\n"
    );
}

#[test]
fn mcp_readonly_calls_bypass_active_verify_lock() {
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::mpsc;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("slow.txt"), "old\n").unwrap();
    std::fs::write(dir.path().join("dry.txt"), "dry\n").unwrap();

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let stub = Stub::start_concurrent(move |req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("SLOW_VERIFY") {
            let _ = started_tx.send(());
            let _ = release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10));
            (200, reply("```\nverified\n```"))
        } else {
            (200, reply("```\nfast\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir.path())
        .arg("--config")
        .arg(&cfg)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (line_tx, line_rx) = mpsc::channel();
    let reader_handle = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            let _ = line_tx.send(serde_json::from_str::<Value>(&line).unwrap());
        }
    });

    // Start a slow verify call and wait until it holds the exclusive workspace lock.
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["slow.txt"],"instruction":"SLOW_VERIFY","verify":"exit 0"}}})
    )
    .unwrap();
    stdin.flush().unwrap();
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("stub should receive slow verify request");

    // Send a mercury_generate call and a dry-run mercury_edit (write=false) while verify is blocked.
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}})
    )
    .unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["dry.txt"],"instruction":"dry","write":false}}})
    )
    .unwrap();
    stdin.flush().unwrap();

    // Both read-only calls must complete before the slow verify call is released.
    let mut early = [
        line_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first read-only reply should arrive while verify is in-flight"),
        line_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("second read-only reply should arrive while verify is in-flight"),
    ];
    early.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(early[0]["id"], 2);
    assert_eq!(early[0]["result"]["isError"], false);
    assert_eq!(early[1]["id"], 3);
    assert_eq!(early[1]["result"]["isError"], false);
    assert_eq!(
        early[1]["result"]["structuredContent"]["files"][0]["written"],
        false
    );

    // Release slow verify and close stdin.
    drop(stdin);
    let _ = release_tx.send(());

    let third = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slow verify reply should arrive after release");
    assert_eq!(third["id"], 1);
    assert_eq!(third["result"]["isError"], false);
    assert_eq!(
        third["result"]["structuredContent"]["verify"]["passed"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("slow.txt")).unwrap(),
        "verified\n"
    );

    let status = child.wait().unwrap();
    assert!(status.success());
    reader_handle.join().unwrap();
}

#[test]
fn mcp_within_call_duplicate_targets_still_rejected() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("dup.txt"), "old\n").unwrap();
    let stub = Stub::start_concurrent(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let input = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["dup.txt","./dup.txt"],"instruction":"x","write":true}}})
        .to_string();
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let reply: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply["result"]["isError"], true);
    let files = reply["result"]["structuredContent"]["files"]
        .as_array()
        .unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["written"], true);
    assert_eq!(files[1]["ok"], false);
    assert!(files[1]["error"]
        .as_str()
        .unwrap_or("")
        .contains("duplicate target path"));
}

#[test]
fn mcp_tools_list_declares_additional_properties_false() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string();
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let reply: Value = serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
    let tools = reply["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 6);
    for tool in tools {
        assert_eq!(
            tool["inputSchema"]["additionalProperties"],
            json!(false),
            "tool {} must set additionalProperties: false",
            tool["name"]
        );
    }
    assert_eq!(stub.count(), 0);
}

#[test]
fn mcp_rejects_unknown_mistyped_and_non_object_arguments_before_provider_call() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nchanged\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        // Unknown key on mercury_edit
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","line":"1:1"}}}),
        // Mistyped lines on mercury_edit
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","lines":[10, 20]}}}),
        // Mistyped verify on mercury_edit
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","verify":["cargo", "check"]}}}),
        // Mistyped write on mercury_edit
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":"true"}}}),
        // Mistyped context_files on mercury_edit
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","context_files":"src/lib.rs"}}}),
        // Mistyped max_tokens on mercury_fill
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"a.txt","max_tokens":"512"}}}),
        // Unknown key on mercury_generate
        json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi","write":true}}}),
        // Unknown key on mercury_batch
        json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[],"extra":1}}}),
        // Op-mismatched key inside mercury_batch job
        json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"op":"gen","prompt":"hi","lines":"1:5"}]}}}),
        // Non-object arguments (array)
        json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mercury_generate","arguments":["hi"]}}),
        // Non-object arguments (null)
        json!({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"mercury_generate","arguments":null}}),
        // Omitted arguments treated as empty object (fails missing required field)
        json!({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"mercury_generate"}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 12);
    for r in &replies {
        assert!(
            r.get("result").is_none(),
            "expected JSON-RPC error without result for reply: {r}"
        );
        assert_eq!(
            r["error"]["code"], -32602,
            "expected -32602 Invalid params for reply: {r}"
        );
        let text = r["error"]["message"].as_str().unwrap_or("");
        assert!(!text.is_empty(), "expected non-empty error message: {r}");
    }
    let text_of = |id: i64| -> String {
        replies.iter().find(|r| r["id"] == id).unwrap()["error"]["message"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert!(text_of(1).contains("unknown field `line`"));
    assert!(text_of(7).contains("unknown field `write`"));
    assert!(text_of(8).contains("unknown field `extra`"));
    assert!(text_of(9).contains("jobs[0]"));
    assert!(!text_of(9).contains("batch line"));
    assert!(text_of(9).contains("unknown field `lines`"));
    assert!(text_of(10).contains("JSON object"));
    assert!(text_of(11).contains("JSON object"));
    assert!(text_of(12).contains("missing field `prompt`"));
    assert_eq!(stub.count(), 0, "no provider calls should be dispatched");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "orig\n"
    );
}

#[test]
fn mcp_batch_supports_fail_fast_no_instructions_oneof_schema_and_jobs_index_errors() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|body, _| {
        if body.to_string().contains("FAIL_TRIGGER") {
            (400, json!({"error": {"message": "bad request"}}))
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            "default = \"stub\"\ninstructions = \"GLOBAL_INSTR_TOKEN\"\n[providers.stub]\nbase_url = \"{}\"\nmodel = \"m\"\n",
            stub.url
        ),
    )
    .unwrap();

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        // Batch with no_instructions: true -> omits GLOBAL_INSTR_TOKEN
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"no_instructions":true,"jobs":[{"id":"g1","op":"gen","prompt":"NO_INSTR_CHECK"}]}}}),
        // Batch with fail_fast: true -> job 0 fails (HTTP 400), jobs 1 and 2 skipped with MCP wording
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"fail_fast":true,"jobs":[{"id":"f0","op":"gen","prompt":"FAIL_TRIGGER"},{"id":"f1","op":"gen","prompt":"SKIPPED_1"},{"id":"f2","op":"gen","prompt":"SKIPPED_2"}]}}}),
        // Invalid field in jobs[1] -> JSON-RPC -32602 referencing jobs[1] without "batch line"
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"op":"gen","prompt":"ok"},{"op":"gen","prompt":"bad","lines":"1:2"}]}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(format!("{input}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 4);
    let reply_of = |id: i64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply id {id} in {replies:?}"))
    };

    // 1. tools/list exposes fail_fast, no_instructions, and jobs.items.oneOf
    let batch_tool = reply_of(1)["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "mercury_batch")
        .unwrap();
    let props = &batch_tool["inputSchema"]["properties"];
    assert_eq!(props["fail_fast"]["type"], "boolean");
    assert_eq!(props["no_instructions"]["type"], "boolean");
    assert_eq!(props["jobs"]["items"]["type"], "object");
    assert_eq!(props["jobs"]["items"]["oneOf"].as_array().unwrap().len(), 3);

    // 2. no_instructions: true omitted GLOBAL_INSTR_TOKEN
    assert_eq!(reply_of(2)["result"]["isError"], false);
    let recorded = stub.requests.lock().unwrap().clone();
    let no_instr_req = recorded
        .iter()
        .find(|r| r.to_string().contains("NO_INSTR_CHECK"))
        .expect("missing NO_INSTR_CHECK request");
    assert!(
        !no_instr_req.to_string().contains("GLOBAL_INSTR_TOKEN"),
        "expected no_instructions=true to omit config instructions: {no_instr_req}"
    );

    // 3. fail_fast: true stopped after job 0 and marked remaining jobs with MCP skip wording
    assert_eq!(
        stub.count(),
        2,
        "fail_fast should not dispatch skipped jobs"
    );
    assert_eq!(reply_of(3)["result"]["isError"], true);
    let results = reply_of(3)["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0]["ok"], false);
    assert_eq!(results[1]["ok"], false);
    assert_eq!(results[1]["error"], "skipped due to fail_fast");
    assert_eq!(results[2]["ok"], false);
    assert_eq!(results[2]["error"], "skipped due to fail_fast");

    // 4. Invalid field in jobs[1] returns -32602 referencing jobs[1]
    assert_eq!(reply_of(4)["error"]["code"], -32602);
    let err_msg = reply_of(4)["error"]["message"].as_str().unwrap();
    assert!(err_msg.contains("jobs[1]"), "got: {err_msg}");
    assert!(!err_msg.contains("batch line"), "got: {err_msg}");
}

#[test]
fn mcp_initialize_negotiates_protocol_version_and_distinguishes_invalid_params_from_runtime_errors()
{
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        // Supported protocolVersion echoes back
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}),
        // Unsupported older protocolVersion falls back to 2025-06-18
        json!({"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}),
        // Missing protocolVersion falls back to 2025-06-18
        json!({"jsonrpc":"2.0","id":3,"method":"initialize","params":{}}),
        // Unknown tool returns JSON-RPC -32602
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_unknown","arguments":{}}}),
        // Missing params.name returns JSON-RPC -32602
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"arguments":{}}}),
        // Runtime error (missing context file in mercury_batch) still returns result.isError: true
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"op":"gen","prompt":"hi","context":["does_not_exist.txt"]}]}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 6);
    let by_id = |id: i64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply for id {id}: {replies:?}"))
    };

    for id in [1, 2, 3] {
        assert_eq!(
            by_id(id)["result"]["protocolVersion"],
            "2025-06-18",
            "initialize reply {id}: {}",
            by_id(id)
        );
    }

    assert!(by_id(4).get("result").is_none());
    assert_eq!(by_id(4)["error"]["code"], -32602);
    assert!(by_id(4)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("unknown tool `mercury_unknown`"));

    assert!(by_id(5).get("result").is_none());
    assert_eq!(by_id(5)["error"]["code"], -32602);
    assert!(by_id(5)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("name"));

    assert!(by_id(6).get("error").is_none());
    assert_eq!(by_id(6)["result"]["isError"], true);
    assert!(by_id(6)["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("does_not_exist.txt"));

    assert_eq!(stub.count(), 0, "no provider calls should be dispatched");
}

#[test]
fn mcp_accepts_context_and_code_aliases() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ref.txt"), "ALIAS_CTX_MARKER\n").unwrap();
    std::fs::write(dir.path().join("e.txt"), "old\n").unwrap();
    std::fs::write(dir.path().join("f.py"), "def f():\n    # MERCURY:FILL\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```python\nreturn 1\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["e.txt"],"instruction":"x","context":["ref.txt"]}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"f.py","context":["ref.txt"]}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"write code","context":["ref.txt"],"code":true}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let mut replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Concurrent dispatch may reply out of order.
    replies.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(replies.len(), 3);
    for r in &replies {
        assert_eq!(r["result"]["isError"], false, "unexpected error: {r}");
    }
    // mercury_generate with code: true strips fences and returns raw code
    assert_eq!(
        replies[2]["result"]["structuredContent"]["output"],
        "return 1"
    );
    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    for req in &reqs {
        assert!(
            user_prompt(req).contains("ALIAS_CTX_MARKER"),
            "expected context alias to be included in prompt"
        );
    }
}

#[test]
fn batch_rejects_unknown_and_op_mismatched_keys_before_provider_call() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nchanged\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Misspelled `line` on line 2
    let jobs_typo = "{\"op\":\"gen\",\"prompt\":\"ok\"}\n\
                     {\"op\":\"edit\",\"file\":\"a.txt\",\"instruction\":\"x\",\"line\":\"1:1\"}";
    mercury(dir.path(), &cfg)
        .args(["batch", "--write"])
        .write_stdin(jobs_typo)
        .assert()
        .code(2)
        .stderr(predicates::str::contains("batch line 2"))
        .stderr(predicates::str::contains("unknown field `line`"));

    // Op-mismatched `lines` on `gen`
    let jobs_mismatch = "{\"op\":\"gen\",\"prompt\":\"ok\",\"lines\":\"1:5\"}";
    mercury(dir.path(), &cfg)
        .args(["batch"])
        .write_stdin(jobs_mismatch)
        .assert()
        .code(2)
        .stderr(predicates::str::contains("batch line 1"))
        .stderr(predicates::str::contains("unknown field `lines`"));

    assert_eq!(stub.count(), 0);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "orig\n"
    );
}

#[test]
fn batch_accepts_code_only_and_context_files_aliases() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ctx.txt"), "BATCH_ALIAS_CTX\n").unwrap();
    std::fs::write(dir.path().join("a.txt"), "old\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rust\nfn hi() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"g","op":"gen","prompt":"hi","code_only":true,"context_files":["ctx.txt"]}
{"id":"e","op":"edit","file":"a.txt","instruction":"x","context_files":["ctx.txt"]}"#;
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "batch"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[0]["output"], "fn hi() {}");
    assert_eq!(lines[1]["ok"], true);
    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 2);
    assert!(user_prompt(&reqs[0]).contains("BATCH_ALIAS_CTX"));
    assert!(user_prompt(&reqs[1]).contains("BATCH_ALIAS_CTX"));
}

#[test]
fn init_uncomment_starter_profile_inherits_local_preset() {
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("MERCURY_LOCAL_MODEL")
        .arg("init")
        .assert()
        .success();

    let project_cfg = dir.path().join(".mercury.toml");
    let starter = std::fs::read_to_string(&project_cfg).unwrap();
    let updated = starter
        .replace(
            "# [providers.local.profiles.fast]",
            "[providers.local.profiles.fast]",
        )
        .replace("# steps = 16", "steps = 16");
    std::fs::write(&project_cfg, updated).unwrap();

    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("MERCURY_LOCAL_MODEL")
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    let local = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "local")
        .unwrap();
    assert_eq!(local["ready"], true);
    assert_eq!(local["diffusion"], true);
    assert_eq!(local["model"], "inclusionAI/LLaDA2.1-mini");
    assert_eq!(local["profiles"], json!(["fast"]));

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("MERCURY_LOCAL_URL", &stub.url)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_MODEL")
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["--profile", "fast", "gen", "q"])
        .assert()
        .success()
        .stdout("ok\n");
    let req = stub.last();
    assert_eq!(req["model"], "inclusionAI/LLaDA2.1-mini");
    assert_eq!(req["steps"], 16);
}

#[test]
fn global_and_project_config_merge_provider_fields_and_profiles() {
    let stub = Stub::start(|_, _| (200, reply("merged")));
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");
    std::fs::create_dir_all(xdg.join("mercury")).unwrap();

    std::fs::write(
        xdg.join("mercury").join("config.toml"),
        format!(
            r#"default = "custom"
[providers.custom]
base_url = "{}"
model = "model-a"
api_key_env = "MERCURY_TEST_CUSTOM_KEY"
diffusion = true
extra = {{ steps = 32, threshold = 0.9 }}

[providers.custom.profiles.fast]
steps = 16
block_length = 4

[providers.custom.profiles.careful]
steps = 64
"#,
            stub.url
        ),
    )
    .unwrap();

    std::fs::write(
        dir.path().join(".mercury.toml"),
        r#"[providers.custom]
model = "model-b"
extra = { steps = 24 }

[providers.custom.profiles.fast]
steps = 8
"#,
    )
    .unwrap();

    // Global api_key_env is preserved across project override.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_TEST_CUSTOM_KEY")
        .args(["gen", "q"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("MERCURY_TEST_CUSTOM_KEY"));

    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("MERCURY_TEST_CUSTOM_KEY", "secret")
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    let custom = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "custom")
        .unwrap();
    assert_eq!(custom["model"], "model-b");
    assert_eq!(custom["diffusion"], true);
    assert_eq!(custom["profiles"], json!(["careful", "fast"]));

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("MERCURY_TEST_CUSTOM_KEY", "secret")
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .args(["--profile", "fast", "gen", "q"])
        .assert()
        .success()
        .stdout("merged\n");
    let req = stub.last();
    assert_eq!(req["model"], "model-b");
    assert_eq!(req["steps"], 8);
    assert_eq!(req["block_length"], 4);
    assert_eq!(req["threshold"], 0.9);
}

#[test]
fn custom_provider_missing_required_field_exits_with_error() {
    let dir = tempfile::tempdir().unwrap();
    let missing_model = write_config(
        dir.path(),
        r#"[providers.fast]
base_url = "https://openrouter.ai/api/v1"
"#,
    );
    mercury(dir.path(), &missing_model)
        .args(["providers"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("fast"))
        .stderr(predicates::str::contains("model"));

    let missing_url = write_config(
        dir.path(),
        r#"[providers.fast]
model = "qwen/qwen3.7-flash"
"#,
    );
    mercury(dir.path(), &missing_url)
        .args(["providers"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("fast"))
        .stderr(predicates::str::contains("base_url"));
}

// ------------------------------------------------ budget fallback & usage billing

#[test]
fn request_usage_cost_preset_runs_under_max_cost_and_rejects_missing_cost() {
    let billed = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "qwen/qwen3.7-flash",
                "choices": [{ "message": { "role": "assistant", "content": "ok" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 10, "cost": 0.0025 }
            }),
        )
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "fast"
fallback = ["fast"]
max_cost_usd = 0.50
[providers.fast]
base_url = "{url}"
model = "qwen/qwen3.7-flash"
request_usage_cost = true
"#,
            url = billed.url
        ),
    );
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "hello"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v["output"], "ok");
    let cost = v["meta"]["usage"]["cost_usd"].as_f64().unwrap();
    assert!((cost - 0.0025).abs() < 1e-9);
    assert_eq!(billed.last()["usage"]["include"], true);

    // If the server omits usage.cost under a spend cap, mercury fails with UnpricedBudget.
    let unbilled = Stub::start(|_, _| (200, reply("missing cost")));
    let cfg_unbilled = write_config(
        dir.path(),
        &format!(
            r#"default = "fast"
fallback = ["fast"]
[providers.fast]
base_url = "{url}"
model = "qwen/qwen3.7-flash"
request_usage_cost = true
"#,
            url = unbilled.url
        ),
    );
    mercury(dir.path(), &cfg_unbilled)
        .args(["--max-cost", "0.50", "gen", "hello"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains(
            "cannot enforce spend limit for provider `fast`",
        ));
    assert_eq!(unbilled.count(), 1);
}

#[test]
fn model_override_clears_hosted_preset_prices_but_preserves_local_zero() {
    let stub =
        Stub::start(|req, _| json_reply_with_model(req["model"].as_str().unwrap_or("m"), "hi"));
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "zenmux"
fallback = ["local", "zenmux", "openrouter"]
[providers.local]
base_url = "{url}"
model = "inclusionAI/LLaDA2.1-mini"
diffusion = true
[providers.zenmux]
base_url = "{url}"
model = "inclusionai/llada2.1-flash"
diffusion = true
[providers.openrouter]
base_url = "{url}"
model = "deepseek/deepseek-v4-flash"
"#,
            url = stub.url
        ),
    );

    // Overriding zenmux with --model clears preset token prices (cost_usd omitted when server omits cost).
    let out = mercury(dir.path(), &cfg)
        .env("ZENMUX_API_KEY", "test-key")
        .args([
            "--provider",
            "zenmux",
            "--model",
            "other/model",
            "--json",
            "gen",
            "hi",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert!(v["meta"]["usage"].get("cost_usd").is_none());

    // Overriding openrouter with MERCURY_MODEL also clears preset token prices.
    let out = mercury(dir.path(), &cfg)
        .env("OPENROUTER_API_KEY", "test-key")
        .env("MERCURY_MODEL", "other/or-model")
        .args(["--provider", "openrouter", "--json", "gen", "hi"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert!(v["meta"]["usage"].get("cost_usd").is_none());

    // Overriding local preserves Some(0.0) pricing and succeeds under --max-cost.
    let out = mercury(dir.path(), &cfg)
        .args([
            "--provider",
            "local",
            "--model",
            "qwen3-coder",
            "--max-cost",
            "0.01",
            "--json",
            "gen",
            "hi",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v["meta"]["usage"]["cost_usd"], json!(0.0));
}

fn json_reply_with_model(model: &str, text: &str) -> (u16, Value) {
    (
        200,
        json!({
            "model": model,
            "choices": [{ "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
        }),
    )
}

#[test]
fn auto_fallback_skips_over_budget_provider_and_reports_estimates_when_all_exceed() {
    let costly = Stub::start(|_, _| (200, reply("from zenmux")));
    let cheap = Stub::start(|_, _| (200, reply("from openrouter")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["zenmux", "openrouter"]
[providers.zenmux]
base_url = "{costly}"
model = "inclusionai/llada2.1-flash"
diffusion = true
price_in_per_mtok = 0.28
price_out_per_mtok = 2.85
[providers.openrouter]
base_url = "{cheap}"
model = "deepseek/deepseek-v4-flash"
price_in_per_mtok = 0.09
price_out_per_mtok = 0.18
"#,
            costly = costly.url,
            cheap = cheap.url
        ),
    );

    // Default gen max_tokens = 4096 -> zenmux estimates ~$0.0117 (> $0.01), openrouter ~$0.0007 (fits).
    let out = mercury(dir.path(), &cfg)
        .env("ZENMUX_API_KEY", "test-key")
        .env("OPENROUTER_API_KEY", "test-key")
        .args(["--max-cost", "0.01", "--json", "gen", "hello"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let v: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v["output"], "from openrouter");
    assert_eq!(v["meta"]["provider"], "openrouter");
    assert_eq!(v["meta"]["fell_back_from"], json!(["zenmux"]));
    assert_eq!(costly.count(), 0);
    assert_eq!(cheap.count(), 1);

    // When every candidate exceeds the cap, stderr reports each provider's estimated cost, spent, and limit.
    mercury(dir.path(), &cfg)
        .env("ZENMUX_API_KEY", "test-key")
        .env("OPENROUTER_API_KEY", "test-key")
        .args(["--max-cost", "0.0001", "gen", "hello"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("zenmux"))
        .stderr(predicates::str::contains("openrouter"))
        .stderr(predicates::str::contains("$0.0117"))
        .stderr(predicates::str::contains("$0.0007"))
        .stderr(predicates::str::contains("$0.0000"))
        .stderr(predicates::str::contains("$0.0001"))
        .stderr(predicates::str::contains("--max-tokens"));
}

fn multi_profile_config(dir: &Path, first: &str, second: &str) -> PathBuf {
    write_config(
        dir,
        &format!(
            r#"default = "auto"
fallback = ["dllm", "plain"]
[providers.dllm]
base_url = "{first}"
model = "llada"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
extra = {{ steps = 32, threshold = 0.9 }}
[providers.dllm.profiles.fast]
steps = 8
block_length = 4
[providers.dllm.profiles.careful]
steps = 64
[providers.plain]
base_url = "{second}"
model = "ar"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#
        ),
    )
}

#[test]
fn batch_per_job_profiles_fallback_and_cli_extra_precedence() {
    let stub = Stub::start_concurrent(|req, _| {
        let echoed = json!({
            "steps": req.get("steps"),
            "block_length": req.get("block_length"),
            "threshold": req.get("threshold"),
        })
        .to_string();
        (200, reply(&echoed))
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = multi_profile_config(dir.path(), &stub.url, "http://127.0.0.1:9/v1");

    let jsonl = [
        json!({"id": "fast", "op": "gen", "prompt": "p1", "profile": "fast"}),
        json!({"id": "careful", "op": "gen", "prompt": "p2", "profile": "careful"}),
        json!({"id": "inherited", "op": "gen", "prompt": "p3"}),
        json!({"id": "empty", "op": "gen", "prompt": "p4", "profile": ""}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["--profile", "fast", "--extra", "threshold=0.5", "batch"])
        .write_stdin(jsonl)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let results: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 4);

    let parse_out = |idx: usize| -> Value {
        assert_eq!(results[idx]["ok"], true);
        serde_json::from_str(results[idx]["output"].as_str().unwrap()).unwrap()
    };

    // Explicit `fast`: steps=8, block_length=4, --extra threshold=0.5 wins.
    let r_fast = parse_out(0);
    assert_eq!(r_fast["steps"], 8);
    assert_eq!(r_fast["block_length"], 4);
    assert_eq!(r_fast["threshold"], 0.5);

    // Explicit `careful`: steps=64, no leaked block_length, --extra threshold=0.5 wins.
    let r_careful = parse_out(1);
    assert_eq!(r_careful["steps"], 64);
    assert!(r_careful["block_length"].is_null());
    assert_eq!(r_careful["threshold"], 0.5);

    // Omitted profile falls back to CLI `--profile fast`.
    let r_inherited = parse_out(2);
    assert_eq!(r_inherited["steps"], 8);
    assert_eq!(r_inherited["block_length"], 4);
    assert_eq!(r_inherited["threshold"], 0.5);

    // Empty string profile falls back to CLI `--profile fast`.
    let r_empty = parse_out(3);
    assert_eq!(r_empty["steps"], 8);
    assert_eq!(r_empty["block_length"], 4);
    assert_eq!(r_empty["threshold"], 0.5);
}

#[test]
fn batch_unknown_per_job_profile_fails_only_that_job() {
    let stub = Stub::start_concurrent(|req, _| {
        let echoed = json!({ "steps": req.get("steps") }).to_string();
        (200, reply(&echoed))
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = multi_profile_config(dir.path(), &stub.url, "http://127.0.0.1:9/v1");
    std::fs::write(dir.path().join("a.txt"), "hello\n").unwrap();

    let jsonl = [
        json!({"id": "ok-fast", "op": "gen", "prompt": "p1", "profile": "fast"}),
        json!({"id": "bad-gen", "op": "gen", "prompt": "p2", "profile": "turbo"}),
        json!({"id": "bad-edit", "op": "edit", "file": "a.txt", "instruction": "x", "profile": "turbo"}),
        json!({"id": "ok-careful", "op": "gen", "prompt": "p3", "profile": "careful"}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("batch")
        .write_stdin(jsonl)
        .assert()
        .code(4)
        .get_output()
        .stdout
        .clone();

    let results: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 4);

    assert_eq!(results[0]["id"], "ok-fast");
    assert_eq!(results[0]["ok"], true);
    let r0: Value = serde_json::from_str(results[0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(r0["steps"], 8);

    assert_eq!(results[1]["id"], "bad-gen");
    assert_eq!(results[1]["ok"], false);
    let err1 = results[1]["error"].as_str().unwrap();
    assert!(err1.contains("unknown profile `turbo`"), "got: {err1}");
    assert!(err1.contains("dllm.fast"), "got: {err1}");

    assert_eq!(results[2]["id"], "bad-edit");
    assert_eq!(results[2]["ok"], false);
    let err2 = results[2]["error"].as_str().unwrap();
    assert!(err2.contains("unknown profile `turbo`"), "got: {err2}");

    assert_eq!(results[3]["id"], "ok-careful");
    assert_eq!(results[3]["ok"], true);
    let r3: Value = serde_json::from_str(results[3]["output"].as_str().unwrap()).unwrap();
    assert_eq!(r3["steps"], 64);
}

#[test]
fn mcp_profiles_switch_without_leaking_and_reject_unknown() {
    let stub = Stub::start_concurrent(|req, _| {
        let echoed = json!({
            "steps": req.get("steps"),
            "block_length": req.get("block_length"),
            "threshold": req.get("threshold"),
        })
        .to_string();
        (200, reply(&echoed))
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = multi_profile_config(dir.path(), &stub.url, "http://127.0.0.1:9/v1");

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        // Inherits startup `--profile fast`.
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"a"}}}),
        // Overrides to `careful`.
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"b","profile":"careful"}}}),
        // Back to startup `--profile fast` (no leak from call 4).
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"c","profile":""}}}),
        // Batch with call-level `careful` and one per-job override to `fast`.
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"profile":"careful","jobs":[
            {"id":"b1","op":"gen","prompt":"x"},
            {"id":"b2","op":"gen","prompt":"y","profile":"fast"}
        ]}}}),
        // Unknown profile returns isError: true.
        json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"d","profile":"turbo"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["--profile", "fast", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let replies: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let by_id = |id: i64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply for id {id}: {replies:?}"))
    };

    // All four model-calling tools expose `profile` in inputSchema.properties; `mercury_status` and `mercury_undo` do not.
    let tools = by_id(2)["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 6);
    for tool in tools
        .iter()
        .filter(|t| t["name"] != "mercury_status" && t["name"] != "mercury_undo")
    {
        assert_eq!(
            tool["inputSchema"]["properties"]["profile"]["type"], "string",
            "tool {} missing string profile property",
            tool["name"]
        );
    }

    let gen_payload = |id: i64| -> Value {
        let res = &by_id(id)["result"];
        assert_eq!(res["isError"], false, "call {id} failed: {res}");
        serde_json::from_str(res["structuredContent"]["output"].as_str().unwrap()).unwrap()
    };

    let p3 = gen_payload(3);
    assert_eq!(p3["steps"], 8);
    assert_eq!(p3["block_length"], 4);

    let p4 = gen_payload(4);
    assert_eq!(p4["steps"], 64);
    assert!(p4["block_length"].is_null());

    let p5 = gen_payload(5);
    assert_eq!(p5["steps"], 8);
    assert_eq!(p5["block_length"], 4);

    let r6 = &by_id(6)["result"];
    assert_eq!(r6["isError"], false, "batch call failed: {r6}");
    let batch_results = r6["structuredContent"]["results"].as_array().unwrap();
    assert_eq!(batch_results.len(), 2);
    let b1: Value = serde_json::from_str(batch_results[0]["output"].as_str().unwrap()).unwrap();
    let b2: Value = serde_json::from_str(batch_results[1]["output"].as_str().unwrap()).unwrap();
    assert_eq!(b1["steps"], 64);
    assert!(b1["block_length"].is_null());
    assert_eq!(b2["steps"], 8);
    assert_eq!(b2["block_length"], 4);

    let r7 = by_id(7);
    assert!(r7.get("result").is_none(), "got: {r7}");
    assert_eq!(r7["error"]["code"], -32602, "got: {r7}");
    let err7 = r7["error"]["message"].as_str().unwrap();
    assert!(err7.contains("unknown profile `turbo`"), "got: {err7}");
    assert!(err7.contains("dllm.fast"), "got: {err7}");
}

#[test]
fn edit_regex_rewrites_only_matching_lines() {
    let dir = tempfile::tempdir().unwrap();
    let original = "header\nconst TIMEOUT = 10;\nconst RETRIES = 3;\nfooter\n";
    std::fs::write(dir.path().join("cfg.ts"), original).unwrap();
    let stub = Stub::start(|_, _| (200, reply("```ts\nconst TIMEOUT = 30;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "cfg.ts",
            "--regex",
            r"const TIMEOUT = \d+;",
            "-i",
            "set timeout to 30",
            "--write",
        ])
        .assert()
        .success();

    assert_eq!(
        std::fs::read_to_string(dir.path().join("cfg.ts")).unwrap(),
        "header\nconst TIMEOUT = 30;\nconst RETRIES = 3;\nfooter\n"
    );
    assert!(user_prompt(&stub.last()).contains("REGION to rewrite (lines 2-2)"));
}

#[test]
fn edit_symbol_targets_blocks_in_rust_go_ts_and_python() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("cfg.rs"),
        "const A: u8 = 1;\n\npub fn parse_config(s: &str) -> bool {\n    let b = \"}\";\n    !s.is_empty()\n}\n\nconst B: u8 = 2;\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("cfg.go"),
        "package cfg\n\nfunc (s *Svc) ParseConfig(x string) bool {\n\treturn x != \"}\"\n}\n\nfunc other() {}\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("cfg.ts"),
        "export const keep = 1;\nexport function parseConfig(x: string): boolean {\n  return x.length > 0;\n}\nexport const tail = 2;\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("cfg.py"),
        "TOP = 1\n\ndef parse_config(path: str) -> dict:\n    if not path:\n        return {}\n\n    return {\"path\": path}\n\nBOTTOM = 2\n",
    )
    .unwrap();

    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("cfg.rs") {
            (
                200,
                reply("```rs\npub fn parse_config(s: &str) -> bool {\n    s.len() > 1\n}\n```"),
            )
        } else if p.contains("cfg.go") {
            (
                200,
                reply("```go\nfunc (s *Svc) ParseConfig(x string) bool {\n\treturn len(x) > 0\n}\n```"),
            )
        } else if p.contains("cfg.ts") {
            (
                200,
                reply("```ts\nexport function parseConfig(x: string): boolean {\n  return x.trim().length > 0;\n}\n```"),
            )
        } else {
            (
                200,
                reply("```py\ndef parse_config(path: str) -> dict:\n    return {\"ok\": bool(path)}\n```"),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    for (file, sym, expected_range, expected_kept) in [
        ("cfg.rs", "parse_config", "lines 3-6", "const B: u8 = 2;\n"),
        ("cfg.go", "ParseConfig", "lines 3-5", "func other() {}\n"),
        (
            "cfg.ts",
            "parseConfig",
            "lines 2-4",
            "export const tail = 2;\n",
        ),
        ("cfg.py", "parse_config", "lines 3-7", "BOTTOM = 2\n"),
    ] {
        mercury(dir.path(), &cfg)
            .args(["edit", file, "--symbol", sym, "-i", "update", "--write"])
            .assert()
            .success();
        assert!(
            user_prompt(&stub.last()).contains(expected_range),
            "{file}: expected {expected_range} in prompt"
        );
        let content = std::fs::read_to_string(dir.path().join(file)).unwrap();
        assert!(content.ends_with(expected_kept), "{file}: {content:?}");
    }
}

#[test]
fn edit_symbol_multi_file_reports_per_file_errors_without_aborting_valid_files() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("good.rs"), "fn target() {\n    1\n}\n").unwrap();
    std::fs::write(dir.path().join("missing.rs"), "fn other() {}\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rs\nfn target() {\n    2\n}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "edit",
            "good.rs",
            "missing.rs",
            "--symbol",
            "target",
            "-i",
            "return 2",
            "--write",
        ])
        .assert()
        .code(4)
        .get_output()
        .stdout
        .clone();
    let report: Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["ok"], true);
    assert_eq!(report["files"][0]["written"], true);
    assert_eq!(report["files"][1]["ok"], false);
    assert!(report["files"][1]["error"]
        .as_str()
        .unwrap()
        .contains("matched 0 declarations"));
    assert_eq!(stub.count(), 1);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("good.rs")).unwrap(),
        "fn target() {\n    2\n}\n"
    );
}

#[test]
fn edit_conflicting_zero_and_ambiguous_selectors_fail_without_calling_provider() {
    use predicates::prelude::PredicateBooleanExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("a.rs"),
        "fn new() {}\nfn keep() {}\nfn new() {}\n",
    )
    .unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rs\nfn x() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Conflicting CLI flags fail fast with exit code 2.
    mercury(dir.path(), &cfg)
        .args([
            "edit", "a.rs", "--lines", "1:1", "--regex", "new", "-i", "x",
        ])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args([
            "edit", "a.rs", "--regex", "new", "--symbol", "new", "-i", "x",
        ])
        .assert()
        .code(2);

    // Ambiguous symbol lists count and candidate line numbers with surface-neutral wording.
    mercury(dir.path(), &cfg)
        .args(["edit", "a.rs", "--symbol", "new", "-i", "x"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("matched 2 declarations"))
        .stderr(predicates::str::contains("1, 3"))
        .stderr(predicates::str::contains("use `regex` or `lines`"))
        .stderr(predicates::str::contains("--regex").not())
        .stderr(predicates::str::contains("--lines").not());

    // Ambiguous regex uses surface-neutral wording.
    mercury(dir.path(), &cfg)
        .args(["edit", "a.rs", "--regex", "fn new", "-i", "x"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("matched 2 times"))
        .stderr(predicates::str::contains("use `lines`"))
        .stderr(predicates::str::contains("--lines").not());

    // Zero regex match fails without calling provider.
    mercury(dir.path(), &cfg)
        .args(["edit", "a.rs", "--regex", "does_not_exist", "-i", "x"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("matched 0 times"));

    // Unbalanced symbol fails before calling provider and leaves file untouched under --write.
    let broken_src = "fn broken() {\n    let x = 1;\n";
    std::fs::write(dir.path().join("broken.rs"), broken_src).unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "broken.rs",
            "--symbol",
            "broken",
            "-i",
            "x",
            "--write",
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("unbalanced braces"));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("broken.rs")).unwrap(),
        broken_src
    );

    assert_eq!(stub.count(), 0);
}

#[test]
fn batch_and_mcp_ambiguity_errors_are_surface_neutral() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn dup() {}\nfn dup() {}\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rs\nfn x() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Batch ambiguity errors for symbol and regex use surface-neutral selector names.
    let jobs = [
        json!({"id": "sym", "op": "edit", "file": "a.rs", "instruction": "x", "symbol": "dup"}),
        json!({"id": "rx", "op": "edit", "file": "a.rs", "instruction": "x", "regex": "fn dup"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("batch")
        .write_stdin(jobs)
        .assert()
        .code(1)
        .get_output()
        .stdout
        .clone();
    let rows: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    let sym_err = rows[0]["error"].as_str().unwrap();
    assert!(
        sym_err.contains("use `regex` or `lines`")
            && !sym_err.contains("--regex")
            && !sym_err.contains("--lines"),
        "batch symbol err: {sym_err}"
    );
    let rx_err = rows[1]["error"].as_str().unwrap();
    assert!(
        rx_err.contains("use `lines`") && !rx_err.contains("--lines"),
        "batch regex err: {rx_err}"
    );

    // MCP ambiguity errors for symbol and regex use surface-neutral selector names.
    let mcp_in = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.rs"],"instruction":"x","symbol":"dup"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.rs"],"instruction":"x","regex":"fn dup"}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(mcp_in)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let replies: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();
    let mcp_sym_err = by_id(1)["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        mcp_sym_err.contains("use `regex` or `lines`")
            && !mcp_sym_err.contains("--regex")
            && !mcp_sym_err.contains("--lines"),
        "mcp symbol err: {mcp_sym_err}"
    );
    let mcp_rx_err = by_id(2)["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        mcp_rx_err.contains("use `lines`") && !mcp_rx_err.contains("--lines"),
        "mcp regex err: {mcp_rx_err}"
    );

    assert_eq!(stub.count(), 0);
}

#[test]
fn batch_and_mcp_support_regex_and_symbol_and_reject_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("a.rs"),
        "const TOP: i32 = 0;\nfn target() {\n    1\n}\nconst BOT: i32 = 9;\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("b.txt"), "one\ntwo = 2\nthree\n").unwrap();
    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("a.rs") {
            (200, reply("```rs\nfn target() {\n    42\n}\n```"))
        } else {
            (200, reply("```\ntwo = 22\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Batch with symbol and regex.
    let jobs = [
        json!({"id": "s", "op": "edit", "file": "a.rs", "instruction": "return 42", "symbol": "target"}),
        json!({"id": "r", "op": "edit", "file": "b.txt", "instruction": "set 22", "regex": r"two = \d+"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--write"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let lines: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[1]["ok"], true);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.rs")).unwrap(),
        "const TOP: i32 = 0;\nfn target() {\n    42\n}\nconst BOT: i32 = 9;\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "one\ntwo = 22\nthree\n"
    );

    // Batch with conflicting selectors fails before provider call.
    let before = stub.count();
    let bad_batch = json!({
        "id": "bad",
        "op": "edit",
        "file": "a.rs",
        "instruction": "x",
        "lines": "1:2",
        "symbol": "target"
    })
    .to_string();
    mercury(dir.path(), &cfg)
        .arg("batch")
        .write_stdin(bad_batch)
        .assert()
        .code(2)
        .stderr(predicates::str::contains("at most one"));
    assert_eq!(stub.count(), before);

    // MCP schema exposes regex/symbol, executes symbol edit, and rejects conflicts.
    let mcp_in = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.rs"],"instruction":"return 42","symbol":"target"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.rs"],"instruction":"x","regex":"target","symbol":"target"}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(mcp_in)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let replies: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap();
    let edit_props = &by_id(1)["result"]["tools"][0]["inputSchema"]["properties"];
    assert!(edit_props.get("regex").is_some());
    assert!(edit_props.get("symbol").is_some());
    assert_eq!(by_id(2)["result"]["isError"], false);
    assert!(by_id(3).get("result").is_none());
    assert_eq!(by_id(3)["error"]["code"], -32602);
    assert!(by_id(3)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("at most one"));
}

#[test]
fn doctor_validates_and_forwards_profile_and_extra() {
    let dir = tempfile::tempdir().unwrap();
    let dllm = Stub::start(|_, _| (200, reply("ok")));
    let plain = Stub::start(|_, _| (200, reply("ok")));
    let cfg = profile_config(dir.path(), &dllm.url, &plain.url);

    // Unknown profile fails before any probe is sent.
    mercury(dir.path(), &cfg)
        .args(["doctor", "--profile", "turbo"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("unknown profile `turbo`"));
    // Malformed --extra fails before any probe is sent.
    mercury(dir.path(), &cfg)
        .args(["doctor", "--extra", "bad"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("KEY=VALUE"));
    assert_eq!(dllm.count() + plain.count(), 0);

    // A valid profile reaches the providers that define it, and --extra wins.
    mercury(dir.path(), &cfg)
        .args([
            "doctor",
            "--profile",
            "fast",
            "--extra",
            "steps=12",
            "--extra",
            "probe_flag=true",
        ])
        .assert()
        .success();
    let req = dllm.last();
    assert_eq!(req["steps"], 12);
    assert_eq!(req["block_length"], 4);
    assert_eq!(req["threshold"], 0.9);
    assert_eq!(req["probe_flag"], true);
    let req = plain.last();
    assert!(req.get("block_length").is_none());
    assert_eq!(req["probe_flag"], true);
}

/// Minimal JSON Schema check for the subset `tool_list` uses: `type`, `properties`,
/// `required` and `items`. It is stricter than the schema in one way: every key in
/// the instance must be declared, so a new report field can't drift out of the schema.
fn assert_matches_schema(value: &Value, schema: &Value, at: &str) {
    if let Some(ty) = schema.get("type") {
        let types: Vec<&str> = match ty {
            Value::String(s) => vec![s.as_str()],
            Value::Array(a) => a.iter().filter_map(|t| t.as_str()).collect(),
            _ => panic!("{at}: unsupported type {ty}"),
        };
        let fits = types.iter().any(|t| match *t {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "boolean" => value.is_boolean(),
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "null" => value.is_null(),
            other => panic!("{at}: unsupported type {other}"),
        });
        assert!(fits, "{at}: {value} is not {ty}");
    }
    if let Some(obj) = value.as_object() {
        let props = schema["properties"].as_object();
        for key in schema["required"].as_array().into_iter().flatten() {
            let key = key.as_str().unwrap();
            assert!(
                obj.contains_key(key),
                "{at}: missing required `{key}` in {value}"
            );
        }
        if let Some(props) = props {
            for (key, v) in obj {
                let sub = props
                    .get(key)
                    .unwrap_or_else(|| panic!("{at}: `{key}` is not in the output schema"));
                assert_matches_schema(v, sub, &format!("{at}.{key}"));
            }
        }
    }
    if let (Some(items), Some(arr)) = (schema.get("items"), value.as_array()) {
        for (i, v) in arr.iter().enumerate() {
            assert_matches_schema(v, items, &format!("{at}[{i}]"));
        }
    }
}

#[test]
fn mcp_tools_declare_annotations_and_output_schemas_that_match_results() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig\n").unwrap();
    std::fs::write(
        dir.path().join("f.rs"),
        "fn f() {\n    // MERCURY:FILL body\n}\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("b.txt"), "orig\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":true,"verify":"exit 0"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"f.rs","verify":"exit 7"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[
            {"id":"e","op":"edit","file":"b.txt","instruction":"x"},
            {"id":7,"op":"gen","prompt":"p"},
            {"id":"missing","op":"edit","file":"nope.txt","instruction":"x"}
        ],"verify":"exit 0"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let mut replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    replies.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(replies.len(), 5);

    let tools = replies[0]["result"]["tools"].as_array().unwrap();
    let tool = |name: &str| {
        tools
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("tool {name}"))
    };
    for name in [
        "mercury_edit",
        "mercury_fill",
        "mercury_batch",
        "mercury_undo",
    ] {
        assert_eq!(tool(name)["annotations"]["readOnlyHint"], false, "{name}");
        assert_eq!(tool(name)["annotations"]["destructiveHint"], true, "{name}");
    }
    assert_eq!(
        tool("mercury_generate")["annotations"]["readOnlyHint"],
        true
    );
    assert_eq!(tool("mercury_status")["annotations"]["readOnlyHint"], true);
    assert_eq!(
        tool("mercury_status")["annotations"]["destructiveHint"],
        false
    );
    assert_eq!(
        tool("mercury_status")["annotations"]["idempotentHint"],
        true
    );
    assert_eq!(
        tool("mercury_status")["annotations"]["openWorldHint"],
        false
    );
    for t in tools {
        assert_eq!(t["outputSchema"]["type"], "object", "{}", t["name"]);
        let expected_open_world = t["name"] != "mercury_status" && t["name"] != "mercury_undo";
        assert_eq!(
            t["annotations"]["openWorldHint"], expected_open_world,
            "{}",
            t["name"]
        );
    }

    for (reply, name) in replies[1..].iter().zip([
        "mercury_edit",
        "mercury_fill",
        "mercury_generate",
        "mercury_batch",
    ]) {
        let content = &reply["result"]["structuredContent"];
        assert!(content.is_object(), "{name}: {reply}");
        assert_matches_schema(content, &tool(name)["outputSchema"], name);
    }
    // The fill's failed verify and the batch's missing file still produce
    // structured results that fit the schema, alongside the successful ones.
    assert_eq!(replies[2]["result"]["isError"], true);
    assert!(replies[4]["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["ok"] == false && r["error"].is_string()));
}

#[test]
fn batch_json_emits_structured_envelope_while_bare_batch_keeps_jsonl() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "old\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = [
        json!({"id": "e1", "op": "edit", "file": "a.txt", "instruction": "update"}),
        json!({"id": "g1", "op": "gen", "prompt": "hi"}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    // 1. `--json --verify` (passing) emits a single JSON object `{ok, results, verify}` on stdout.
    let pass_out = mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--verify", "exit 0"])
        .write_stdin(jobs.clone())
        .assert()
        .success()
        .get_output()
        .clone();
    let pass_body: Value = serde_json::from_slice(&pass_out.stdout).unwrap();
    assert_eq!(pass_body["ok"], true);
    assert_eq!(pass_body["results"].as_array().unwrap().len(), 2);
    assert_eq!(pass_body["verify"]["passed"], true);
    assert_eq!(pass_body["verify"]["command"], "exit 0");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "new\n"
    );

    // 2. `--json --verify` (failing) rolls back, exits 3, and reports `ok: false` + `verify.passed: false`.
    std::fs::write(dir.path().join("a.txt"), "old\n").unwrap();
    let fail_out = mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--verify", "echo boom && exit 1"])
        .write_stdin(jobs.clone())
        .assert()
        .code(3)
        .get_output()
        .clone();
    let fail_body: Value = serde_json::from_slice(&fail_out.stdout).unwrap();
    assert_eq!(fail_body["ok"], false);
    assert_eq!(fail_body["results"][0]["written"], false);
    assert_eq!(fail_body["results"][0]["reverted"], true);
    assert_eq!(fail_body["verify"]["passed"], false);
    assert!(fail_body["verify"]["output_tail"]
        .as_str()
        .unwrap()
        .contains("boom"));
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "old\n"
    );

    // 3. Bare `batch --verify` without `--json` preserves per-job JSONL lines on stdout.
    let jsonl_out = mercury(dir.path(), &cfg)
        .args(["batch", "--verify", "exit 0"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(jsonl_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], "e1");
    assert_eq!(lines[1]["id"], "g1");
    assert!(String::from_utf8(jsonl_out.stderr)
        .unwrap()
        .contains("verify passed"));
}

#[test]
fn edit_safety_guards_reject_placeholder_markers_on_whole_and_ranged_edits() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("app.rs");
    let orig = "fn alpha() {\n    println!(\"a\");\n}\nfn beta() {\n    println!(\"b\");\n}\n";
    std::fs::write(&file, orig).unwrap();

    // Whole-file edit introducing placeholder marker fails before writing.
    let stub = Stub::start(|_, _| {
        (
            200,
            reply("```rust\nfn alpha() {\n    println!(\"a2\");\n}\n// ... existing code ...\n```"),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let out = mercury(dir.path(), &cfg)
        .args(["edit", "app.rs", "-i", "update alpha", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("placeholder marker")
            && stderr.contains("--lines")
            && stderr.contains("--no-edit-guards"),
        "stderr: {stderr}"
    );
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);

    // Ranged edit introducing placeholder marker also fails before writing.
    let ranged_stub = Stub::start(|_, _| {
        (
            200,
            reply("```rust\nfn alpha() {\n    /* ... rest of file ... */\n}\n```"),
        )
    });
    let ranged_cfg = stub_config(dir.path(), &ranged_stub.url);
    mercury(dir.path(), &ranged_cfg)
        .args([
            "edit",
            "app.rs",
            "-i",
            "update alpha",
            "--lines",
            "1:3",
            "--write",
        ])
        .assert()
        .code(1);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);
}

#[test]
fn edit_safety_guards_reject_truncation_and_allow_no_edit_guards() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("large.rs");
    let orig: String = (1..=50)
        .map(|i| format!("pub fn item_{i:02}() -> usize {{ {i} }}\n"))
        .collect();
    std::fs::write(&file, &orig).unwrap();

    let shortened: String = orig.lines().take(15).map(|l| format!("{l}\n")).collect();
    let shortened_reply = format!("```rust\n{shortened}```");
    let stub = Stub::start(move |_, _| (200, reply(&shortened_reply)));
    let cfg = stub_config(dir.path(), &stub.url);

    // Blocked by default.
    let out = mercury(dir.path(), &cfg)
        .args([
            "edit",
            "large.rs",
            "-i",
            "remove deprecated items",
            "--write",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("truncation") && stderr.contains("--no-edit-guards"),
        "stderr: {stderr}"
    );
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);

    // Succeeds with --no-edit-guards.
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "large.rs",
            "-i",
            "remove deprecated items",
            "--write",
            "--no-edit-guards",
        ])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), shortened);

    // --no-edit-guards still rejects finish_reason=length.
    std::fs::write(&file, &orig).unwrap();
    let length_stub = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "stub-dllm",
                "choices": [{ "message": { "role": "assistant", "content": "```rust\nfn cut() {}\n```" }, "finish_reason": "length" }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 10 }
            }),
        )
    });
    let length_cfg = stub_config(dir.path(), &length_stub.url);
    mercury(dir.path(), &length_cfg)
        .args([
            "edit",
            "large.rs",
            "-i",
            "trim",
            "--write",
            "--no-edit-guards",
        ])
        .assert()
        .code(4);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);
}

#[test]
fn edit_safety_guards_reject_dropped_imports_unless_instructed() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("mod.rs");
    let orig = "use std::path::Path;\nuse std::fs;\n\npub fn run() -> usize { 1 }\n";
    std::fs::write(&file, orig).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\npub fn run() -> usize { 2 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Normal edit dropping all imports is blocked.
    let out = mercury(dir.path(), &cfg)
        .args(["edit", "mod.rs", "-i", "return 2 from run", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("dropped imports"), "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);

    // Explicit import-removal instruction is allowed.
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "mod.rs",
            "-i",
            "remove unused imports and return 2",
            "--write",
        ])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        "pub fn run() -> usize { 2 }\n"
    );
}

#[test]
fn batch_edit_safety_guards_isolate_failures_and_support_opt_out() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.rs");
    let bad = dir.path().join("bad.rs");
    let good_orig = "pub fn a() -> i32 { 1 }\n";
    let bad_orig: String = (1..=40)
        .map(|i| format!("pub fn fn_{i:02}() -> usize {{ {i} }}\n"))
        .collect();
    std::fs::write(&good, good_orig).unwrap();
    std::fs::write(&bad, &bad_orig).unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("good.rs") {
            (200, reply("```rust\npub fn a() -> i32 { 2 }\n```"))
        } else {
            (200, reply("```rust\npub fn fn_01() -> usize { 1 }\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let jobs = [
        json!({"id": "ok", "op": "edit", "file": "good.rs", "instruction": "return 2"}).to_string(),
        json!({"id": "cut", "op": "edit", "file": "bad.rs", "instruction": "shrink"}).to_string(),
    ]
    .join("\n");

    // Partial failure (exit 4): good.rs written, bad.rs untouched and reports guard error.
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--write"])
        .write_stdin(jobs.clone())
        .assert()
        .code(4)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["results"][0]["ok"], true);
    assert_eq!(body["results"][0]["written"], true);
    assert_eq!(body["results"][1]["ok"], false);
    assert_eq!(body["results"][1]["written"], false);
    assert!(body["results"][1]["error"]
        .as_str()
        .unwrap()
        .contains("truncation"));
    assert_eq!(
        std::fs::read_to_string(&good).unwrap(),
        "pub fn a() -> i32 { 2 }\n"
    );
    assert_eq!(std::fs::read_to_string(&bad).unwrap(), bad_orig);

    // Per-job skip_safety_guards: true allows the deletion.
    let opt_out_job = json!({
        "id": "cut",
        "op": "edit",
        "file": "bad.rs",
        "instruction": "shrink",
        "skip_safety_guards": true
    })
    .to_string();
    mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--write"])
        .write_stdin(opt_out_job)
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&bad).unwrap(),
        "pub fn fn_01() -> usize { 1 }\n"
    );

    // CLI batch --no-edit-guards also overrides guards for edit jobs.
    std::fs::write(&bad, &bad_orig).unwrap();
    let single_job =
        json!({"id": "cut", "op": "edit", "file": "bad.rs", "instruction": "shrink"}).to_string();
    mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--write", "--no-edit-guards"])
        .write_stdin(single_job)
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&bad).unwrap(),
        "pub fn fn_01() -> usize { 1 }\n"
    );
}

#[test]
fn mcp_edit_safety_guards_and_skip_safety_guards_flag() {
    let dir = tempfile::tempdir().unwrap();
    let guarded = dir.path().join("guarded.py");
    let opt_out = dir.path().join("opt_out.py");
    let orig = "import os\nimport sys\n\ndef greet():\n    return 'hi'\n";
    std::fs::write(&guarded, orig).unwrap();
    std::fs::write(&opt_out, orig).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```py\ndef greet():\n    return 'hello'\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let session = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["guarded.py"],
                    "instruction": "change greeting",
                    "write": true
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["opt_out.py"],
                    "instruction": "change greeting",
                    "write": true,
                    "skip_safety_guards": true
                }
            }
        }),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(session)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 3);

    // 1. tools/list schema exposes skip_safety_guards without altering required args.
    let list_reply = replies.iter().find(|r| r["id"] == 1).unwrap();
    let edit_tool = list_reply["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "mercury_edit")
        .unwrap();
    assert_eq!(
        edit_tool["inputSchema"]["properties"]["skip_safety_guards"]["type"],
        "boolean"
    );
    assert_eq!(
        edit_tool["inputSchema"]["properties"]["skip_safety_guards"]["default"],
        false
    );
    assert_eq!(
        edit_tool["inputSchema"]["required"],
        json!(["files", "instruction"])
    );

    // 2. Guarded call fails before touching disk.
    let r2 = replies.iter().find(|r| r["id"] == 2).unwrap();
    assert_eq!(r2["result"]["isError"], true);
    assert_eq!(r2["result"]["structuredContent"]["ok"], false);
    assert_eq!(
        r2["result"]["structuredContent"]["files"][0]["written"],
        false
    );
    assert!(r2["result"]["structuredContent"]["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("dropped imports"));
    assert_eq!(std::fs::read_to_string(&guarded).unwrap(), orig);

    // 3. Call with skip_safety_guards: true succeeds and writes the file.
    let r3 = replies.iter().find(|r| r["id"] == 3).unwrap();
    assert_eq!(r3["result"]["isError"], false);
    assert_eq!(r3["result"]["structuredContent"]["ok"], true);
    assert_eq!(
        r3["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(&opt_out).unwrap(),
        "def greet():\n    return 'hello'\n"
    );
}

#[test]
fn completions_generates_scripts_for_supported_shells_and_alias() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let cases = [
        ("bash", "_mercury()"),
        ("zsh", "#compdef mercury"),
        ("fish", "complete -c mercury"),
        ("powershell", "Register-ArgumentCompleter"),
    ];

    let mut bash_script = String::new();
    for (shell, expected_marker) in cases {
        let out = mercury(dir.path(), &cfg)
            .args(["completions", shell])
            .assert()
            .success()
            .get_output()
            .clone();
        assert!(
            out.stderr.is_empty(),
            "expected empty stderr for {shell}, got: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains(expected_marker),
            "expected {expected_marker:?} in {shell} completions, got:\n{stdout}"
        );
        if shell == "bash" {
            bash_script = stdout;
        }
    }

    // `mercury completion <SHELL>` alias matches `mercury completions <SHELL>`.
    let alias_out = mercury(dir.path(), &cfg)
        .args(["completion", "bash"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(alias_out.stderr.is_empty());
    assert_eq!(String::from_utf8(alias_out.stdout).unwrap(), bash_script);
}

#[test]
fn completions_rejects_invalid_shell_and_json_flag() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    // Unknown shell exits with usage code 2 in plain mode.
    let invalid_plain = mercury(dir.path(), &cfg)
        .args(["completions", "bogus"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(invalid_plain.stdout.is_empty());
    assert!(!invalid_plain.stderr.is_empty());

    // Unknown shell with --json exits with usage code 2 and emits JSON error envelope on stdout.
    let invalid_json = mercury(dir.path(), &cfg)
        .args(["--json", "completions", "bogus"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(invalid_json.stderr.is_empty());
    let v: Value = serde_json::from_slice(&invalid_json.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(!v["error"].as_str().unwrap_or("").is_empty());

    // Combining completions with --json (before or after subcommand) exits 2 with JSON error envelope.
    for args in [
        &["--json", "completions", "bash"][..],
        &["completions", "bash", "--json"][..],
    ] {
        let out = mercury(dir.path(), &cfg)
            .args(args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stderr.is_empty());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(
            v["error"],
            "completions prints a shell script; it cannot be combined with --json"
        );
    }
}

#[test]
fn completions_succeeds_with_malformed_config() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".mercury.toml"), "not valid toml = [[[").unwrap();
    let bad_cfg = write_config(dir.path(), "also invalid toml = [[[");

    // Works without --config when project .mercury.toml is malformed.
    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join("xdg"))
        .env_remove("MERCURY_CONFIG")
        .args(["completions", "bash"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(out.stderr.is_empty());
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("_mercury()"));

    // Also works when --config points to a malformed file.
    let out_flag = mercury(dir.path(), &bad_cfg)
        .args(["completions", "zsh"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(out_flag.stderr.is_empty());
    assert!(String::from_utf8(out_flag.stdout)
        .unwrap()
        .contains("#compdef mercury"));
}

#[test]
fn gen_output_writes_code_atomically_and_leaves_stdout_empty() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rust\npub fn parse() -> i32 { 42 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let target = dir.path().join("new_module.rs");

    let out = mercury(dir.path(), &cfg)
        .args(["gen", "--code", "-o", "new_module.rs", "Write a parser"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("mercury: wrote new_module.rs"));
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        "pub fn parse() -> i32 { 42 }"
    );

    // `-q` suppresses the `mercury: wrote ...` status line as well as stats.
    let quiet_out = mercury(dir.path(), &cfg)
        .args([
            "-q",
            "gen",
            "--code",
            "--output",
            "new_module.rs",
            "Write a parser",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(quiet_out.stdout.is_empty());
    assert!(quiet_out.stderr.is_empty());
}

#[test]
fn gen_output_refuses_truncated_output_without_touching_file() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        let mut r = reply("partial module");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Non-existent file must not be created.
    let missing = dir.path().join("absent.rs");
    let out = mercury(dir.path(), &cfg)
        .args(["gen", "-o", "absent.rs", "Write a large module"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("warning: output hit max_tokens and was cut off"));
    assert!(!missing.exists());

    // Existing file must remain unmodified.
    let existing = dir.path().join("existing.rs");
    std::fs::write(&existing, "original content\n").unwrap();
    mercury(dir.path(), &cfg)
        .args(["gen", "-o", "existing.rs", "Write a large module"])
        .assert()
        .code(4);
    assert_eq!(
        std::fs::read_to_string(&existing).unwrap(),
        "original content\n"
    );
}

#[test]
fn gen_output_refuses_empty_or_whitespace_output_without_touching_file() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| {
        if n == 1 {
            (200, reply(""))
        } else {
            (200, reply("   \n\t  "))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Empty output does not create target file and exits 1.
    let absent = dir.path().join("empty.rs");
    let out = mercury(dir.path(), &cfg)
        .args(["gen", "-o", "empty.rs", "Write code"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("empty output"));
    assert!(!absent.exists());

    // Whitespace-only output does not modify existing file and exits 1.
    let existing = dir.path().join("keep.rs");
    std::fs::write(&existing, "keep me\n").unwrap();
    mercury(dir.path(), &cfg)
        .args(["gen", "-o", "keep.rs", "Write code"])
        .assert()
        .code(1);
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "keep me\n");
}

#[test]
fn gen_output_conflicts_with_stream_at_parse_time() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), "http://127.0.0.1:9/v1");
    mercury(dir.path(), &cfg)
        .args(["gen", "--stream", "-o", "out.rs", "say hi"])
        .assert()
        .code(2);
}

#[test]
fn gen_output_json_writes_file_and_emits_extended_report() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| {
        if n == 1 {
            (200, reply("```rust\nfn ok() {}\n```"))
        } else {
            let mut r = reply("cut off");
            r["choices"][0]["finish_reason"] = json!("length");
            (200, r)
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Complete output writes the file and reports output_path + written=true.
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "--code", "-o", "out.rs", "Write fn ok"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["output"], "fn ok() {}");
    assert_eq!(v["truncated"], false);
    assert!(v["meta"].is_object());
    assert_eq!(v["output_path"], "out.rs");
    assert_eq!(v["written"], true);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("out.rs")).unwrap(),
        "fn ok() {}"
    );

    // Truncated output leaves file absent, exits 4, and reports written=false.
    let trunc_out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "-o", "trunc.rs", "Write huge"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let tv: Value = serde_json::from_slice(&trunc_out.stdout).unwrap();
    assert_eq!(tv["output"], "cut off");
    assert_eq!(tv["truncated"], true);
    assert!(tv["meta"].is_object());
    assert_eq!(tv["output_path"], "trunc.rs");
    assert_eq!(tv["written"], false);
    assert!(!dir.path().join("trunc.rs").exists());
}

#[test]
fn gen_output_creates_missing_parent_directories_only_on_write() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| match n {
        1 => {
            let mut r = reply("partial");
            r["choices"][0]["finish_reason"] = json!("length");
            (200, r)
        }
        2 => (200, reply("   ")),
        _ => (200, reply("fn hello() {}")),
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Truncated output must not create missing parent directories.
    let trunc_dir = dir.path().join("trunc_parent");
    mercury(dir.path(), &cfg)
        .args(["gen", "-o", "trunc_parent/deep/out.rs", "Write hello"])
        .assert()
        .code(4);
    assert!(!trunc_dir.exists());

    // Empty output must not create missing parent directories.
    let empty_dir = dir.path().join("empty_parent");
    mercury(dir.path(), &cfg)
        .args(["gen", "-o", "empty_parent/deep/out.rs", "Write hello"])
        .assert()
        .code(1);
    assert!(!empty_dir.exists());

    // Complete output creates missing parent directories and writes atomically.
    let target = dir.path().join("no_such_dir").join("nested").join("out.rs");
    let out = mercury(dir.path(), &cfg)
        .args(["gen", "-o", "no_such_dir/nested/out.rs", "Write hello"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(out.stdout.is_empty());
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "fn hello() {}");
}

#[test]
fn gen_output_preflight_rejects_invalid_targets_before_calling_model() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let existing_dir = dir.path().join("existing_dir");
    std::fs::create_dir(&existing_dir).unwrap();
    let regular_file = dir.path().join("blocker.txt");
    std::fs::write(&regular_file, "file").unwrap();

    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    let stub = Stub::start(move |_, _| {
        hits_clone.fetch_add(1, Ordering::SeqCst);
        (200, reply("should never be called"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Existing directory target fails pre-flight in plain mode.
    let dir_out = mercury(dir.path(), &cfg)
        .args(["gen", "-o", "existing_dir", "Write hello"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(dir_out.stdout.is_empty());
    let dir_stderr = String::from_utf8(dir_out.stderr).unwrap();
    assert!(dir_stderr.contains("directory"), "stderr: {dir_stderr}");

    // Existing directory target fails pre-flight in --json mode with valid JSON error.
    let json_out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "-o", "existing_dir", "Write hello"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["error"].as_str().unwrap().contains("directory"));

    // Non-directory parent ancestor fails pre-flight.
    let parent_out = mercury(dir.path(), &cfg)
        .args(["gen", "-o", "blocker.txt/nested/out.rs", "Write hello"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let parent_stderr = String::from_utf8(parent_out.stderr).unwrap();
    assert!(
        parent_stderr.contains("not a directory"),
        "stderr: {parent_stderr}"
    );

    // Symlink pointing to a directory fails pre-flight via metadata lookup.
    #[cfg(unix)]
    {
        let link_dir = dir.path().join("dir_link");
        std::os::unix::fs::symlink(&existing_dir, &link_dir).unwrap();
        let link_out = mercury(dir.path(), &cfg)
            .args(["gen", "-o", "dir_link", "Write hello"])
            .assert()
            .code(2)
            .get_output()
            .clone();
        let link_stderr = String::from_utf8(link_out.stderr).unwrap();
        assert!(link_stderr.contains("directory"), "stderr: {link_stderr}");
    }

    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "pre-flight validation must fail before any HTTP call"
    );
}

#[test]
fn gen_output_quiet_still_prints_truncation_warning_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        let mut r = reply("partial module");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let out = mercury(dir.path(), &cfg)
        .args(["-q", "gen", "-o", "absent.rs", "Write a large module"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("warning: output hit max_tokens and was cut off; absent.rs not written"),
        "stderr: {stderr}"
    );
    assert!(
        !stderr.contains("out tok"),
        "stats line should remain suppressed under -q; stderr: {stderr}"
    );
    assert!(!dir.path().join("absent.rs").exists());
}

#[test]
fn edit_color_flag_no_color_and_diff_stats() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn a() {}\nfn b() {}\n").unwrap();
    std::fs::write(dir.path().join("b.rs"), "let x = 1;\n").unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("a.rs") {
            (
                200,
                reply("```rust\nfn a() {}\nfn b_new() {}\nfn c() {}\n```"),
            )
        } else {
            (200, reply("```rust\nlet x = 2;\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. `--color always` emits ANSI codes on stdout and +added/-removed stats on stderr.
    let always = mercury(dir.path(), &cfg)
        .env_remove("NO_COLOR")
        .args(["edit", "a.rs", "-i", "update", "--color", "always"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(always.stdout).unwrap();
    let stderr = String::from_utf8(always.stderr).unwrap();
    assert!(stdout.contains("\x1b[1m--- a/a.rs\x1b[0m"));
    assert!(stdout.contains("\x1b[1m+++ b/a.rs\x1b[0m"));
    assert!(stdout.contains("\x1b[36m@@ "));
    assert!(stdout.contains("\x1b[31m-fn b() {}\x1b[0m"));
    assert!(stdout.contains("\x1b[32m+fn b_new() {}\x1b[0m"));
    assert!(stdout.contains("\x1b[32m+fn c() {}\x1b[0m"));
    assert!(stderr.contains("+2/-1"), "stderr: {stderr}");

    // 2. `--color never` suppresses ANSI codes.
    let never = mercury(dir.path(), &cfg)
        .env_remove("NO_COLOR")
        .args(["edit", "a.rs", "-i", "update", "--color", "never"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(never.stdout).unwrap();
    assert!(!stdout.contains("\x1b["));
    assert!(stdout.contains("-fn b() {}") && stdout.contains("+fn b_new() {}"));

    // 3. `NO_COLOR=1` keeps default auto output uncolored.
    let no_color = mercury(dir.path(), &cfg)
        .env("NO_COLOR", "1")
        .args(["edit", "a.rs", "-i", "update"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(no_color.stdout).unwrap();
    assert!(!stdout.contains("\x1b["));
    assert!(stdout.contains("+fn c() {}"));

    // 4. `--json` keeps `files[0].diff` plain even with `--color always`.
    let json_out = mercury(dir.path(), &cfg)
        .env_remove("NO_COLOR")
        .args([
            "--json", "--color", "always", "edit", "a.rs", "-i", "update",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    let json_diff = body["files"][0]["diff"].as_str().unwrap();
    assert!(!json_diff.contains("\x1b["), "json diff: {json_diff:?}");
    assert!(json_diff.contains("+fn b_new() {}"));

    // 5. `--write` prints per-file `wrote` line counts and summed stderr stats across files.
    let write_out = mercury(dir.path(), &cfg)
        .env_remove("NO_COLOR")
        .args(["edit", "a.rs", "b.rs", "-i", "update", "--write"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stderr = String::from_utf8(write_out.stderr).unwrap();
    assert!(
        stderr.contains("mercury: wrote a.rs +2/-1"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("mercury: wrote b.rs +1/-1"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("2 file(s)") && stderr.contains("+3/-2"),
        "stderr: {stderr}"
    );
}

#[test]
fn mcp_generate_streams_progress_notifications_with_progress_token() {
    let dir = tempfile::tempdir().unwrap();

    // 1. String progressToken streams <think>-filtered SSE deltas before final GenResult.
    let sse_stub = Stub::start(|_, _| {
        (
            200,
            sse(&["<thi", "nk>plan</think>\n", "Hello", ", world"], "stop"),
        )
    });
    let cfg = stub_config(dir.path(), &sse_stub.url);
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mercury_generate",
            "arguments": { "prompt": "say hi" },
            "_meta": { "progressToken": "gen-1" }
        }
    });
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(format!("{req}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let frames: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(
        frames.len() >= 2,
        "expected progress notifications + final reply, got: {frames:?}"
    );
    let (reply_frame, notifications) = frames.split_last().unwrap();
    assert_eq!(reply_frame["id"], 1);
    assert_eq!(reply_frame["result"]["isError"], false);
    assert_eq!(
        reply_frame["result"]["structuredContent"]["output"],
        "Hello, world"
    );
    let mut streamed = String::new();
    for (idx, note) in notifications.iter().enumerate() {
        assert_eq!(note["jsonrpc"], "2.0");
        assert!(note.get("id").is_none());
        assert_eq!(note["method"], "notifications/progress");
        assert_eq!(note["params"]["progressToken"], "gen-1");
        assert_eq!(note["params"]["progress"], (idx + 1) as u64);
        streamed.push_str(note["params"]["message"].as_str().unwrap());
    }
    assert_eq!(streamed, "Hello, world");
    assert_eq!(sse_stub.last()["stream"], true);

    // 2. Numeric progressToken + code_only=true still streams progress and extracts fenced code.
    let code_stub = Stub::start(|_, _| (200, sse(&["```rust\n", "fn hi() {}", "\n```"], "stop")));
    let code_cfg = stub_config(dir.path(), &code_stub.url);
    let code_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "mercury_generate",
            "arguments": { "prompt": "rust fn", "code_only": true },
            "_meta": { "progressToken": 7 }
        }
    });
    let code_out = mercury(dir.path(), &code_cfg)
        .arg("mcp")
        .write_stdin(format!("{code_req}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let code_frames: Vec<Value> = String::from_utf8(code_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let (code_reply, code_notes) = code_frames.split_last().unwrap();
    assert!(!code_notes.is_empty());
    for (idx, note) in code_notes.iter().enumerate() {
        assert_eq!(note["method"], "notifications/progress");
        assert_eq!(note["params"]["progressToken"], 7);
        assert_eq!(note["params"]["progress"], (idx + 1) as u64);
    }
    assert_eq!(code_reply["id"], 2);
    assert_eq!(code_reply["result"]["isError"], false);
    assert_eq!(
        code_reply["result"]["structuredContent"]["output"],
        "fn hi() {}"
    );

    // 3. Without _meta.progressToken: zero notifications, non-streaming request, unchanged GenResult.
    let plain_stub = Stub::start(|_, _| (200, reply("plain output")));
    let plain_cfg = stub_config(dir.path(), &plain_stub.url);
    let plain_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "mercury_generate",
            "arguments": { "prompt": "plain" }
        }
    });
    let plain_out = mercury(dir.path(), &plain_cfg)
        .arg("mcp")
        .write_stdin(format!("{plain_req}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let plain_frames: Vec<Value> = String::from_utf8(plain_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(plain_frames.len(), 1, "expected zero notifications");
    assert_eq!(plain_frames[0]["id"], 3);
    assert_eq!(
        plain_frames[0]["result"]["structuredContent"]["output"],
        "plain output"
    );
    assert_ne!(plain_stub.last()["stream"], true);
}

#[test]
fn mcp_generate_streaming_does_not_block_concurrent_ping() {
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let stub = Stub::start(move |_, _| {
        let _ = started_tx.send(());
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10));
        (200, sse(&["chunk1", "chunk2"], "stop"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir.path())
        .arg("--config")
        .arg(&cfg)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .args(["-j", "1", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (line_tx, line_rx) = mpsc::channel();
    let reader_handle = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            let _ = line_tx.send(serde_json::from_str::<Value>(&line).unwrap());
        }
    });

    writeln!(
        stdin,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": "stream me" },
                "_meta": { "progressToken": "stream-1" }
            }
        })
    )
    .unwrap();
    stdin.flush().unwrap();
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("stub should receive streaming generate request");

    writeln!(stdin, "{}", json!({"jsonrpc":"2.0","id":2,"method":"ping"})).unwrap();
    stdin.flush().unwrap();

    let first = line_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("ping reply should arrive while streaming generate is in-flight");
    assert_eq!(first["id"], 2);
    assert_eq!(first["result"], json!({}));

    drop(stdin);
    let _ = release_tx.send(());

    let mut rest = Vec::new();
    while let Ok(frame) = line_rx.recv_timeout(Duration::from_secs(5)) {
        rest.push(frame);
        if rest.last().and_then(|v| v.get("id")) == Some(&json!(1)) {
            break;
        }
    }
    let (reply_frame, notes) = rest.split_last().expect("expected final reply");
    assert_eq!(reply_frame["id"], 1);
    assert_eq!(
        reply_frame["result"]["structuredContent"]["output"],
        "chunk1chunk2"
    );
    assert!(
        !notes.is_empty(),
        "expected at least one progress notification"
    );
    let mut streamed = String::new();
    for (idx, note) in notes.iter().enumerate() {
        assert_eq!(note["method"], "notifications/progress");
        assert_eq!(note["params"]["progressToken"], "stream-1");
        assert_eq!(note["params"]["progress"], (idx + 1) as u64);
        streamed.push_str(note["params"]["message"].as_str().unwrap());
    }
    assert_eq!(streamed, "chunk1chunk2");

    reader_handle.join().unwrap();
    assert!(child.wait().unwrap().success());
}

fn bench_good_reply() -> Value {
    reply("```rust\npub fn sum_pair(a: i32, b: i32) -> i32 {\n    a + b\n}\n```")
}

#[test]
fn bench_table_and_json_report_healthy_and_unready_providers() {
    let dir = tempfile::tempdir().unwrap();
    let fast = Stub::start(|_, _| (200, bench_good_reply()));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "fast"
fallback = ["fast"]
[providers.fast]
base_url = "{}"
model = "llada-stub"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            fast.url
        ),
    );

    // Table mode: prints aligned table with provider, status, latency, tok/s, cost, quality.
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stdout.contains("PROVIDER"));
    assert!(stdout.contains("MODEL"));
    assert!(stdout.contains("STATUS"));
    assert!(stdout.contains("LATENCY"));
    assert!(stdout.contains("TOK/S"));
    assert!(stdout.contains("COST"));
    assert!(stdout.contains("QUALITY"));
    assert!(stdout.contains("fast"));
    assert!(stdout.contains("llada-stub"));
    assert!(stdout.contains("pass"));
    assert!(stdout.contains("not_configured"));
    assert!(stdout.contains("missing_key"));
    assert!(stderr.contains("bench: 1/1 passed"));

    // JSON mode + --quiet: emits structured payload with all required fields and no stderr stats.
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench", "--json", "--quiet"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(out.stderr.is_empty());
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["runs"], 1);
    let providers = body["providers"].as_array().unwrap();
    let fast_row = providers.iter().find(|p| p["name"] == "fast").unwrap();
    assert_eq!(fast_row["model"], "llada-stub");
    assert_eq!(fast_row["diffusion"], true);
    assert!(fast_row["profile"].is_null());
    assert_eq!(fast_row["status"], "ok");
    assert_eq!(fast_row["completed_runs"], 1);
    assert!(fast_row["latency_ms"].is_u64());
    assert!(fast_row.get("tokens_per_sec").is_some());
    assert_eq!(fast_row["prompt_tokens"], 100);
    assert_eq!(fast_row["completion_tokens"], 50);
    assert!((fast_row["cost_usd"].as_f64().unwrap() - 0.0002).abs() < 1e-9);
    assert_eq!(fast_row["quality_ok"], true);
    assert_eq!(fast_row["truncated"], false);

    let local_row = providers.iter().find(|p| p["name"] == "local").unwrap();
    assert_eq!(local_row["status"], "not_configured");
    assert_eq!(local_row["completed_runs"], 0);
    let zen_row = providers.iter().find(|p| p["name"] == "zenmux").unwrap();
    assert_eq!(zen_row["status"], "missing_key");
    assert_eq!(zen_row["completed_runs"], 0);
}

#[test]
fn bench_detects_failed_quality_and_truncated_responses() {
    let dir = tempfile::tempdir().unwrap();
    let bad_quality = Stub::start(|_, _| {
        (
            200,
            reply("```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"),
        )
    });
    let truncated = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "stub-dllm",
                "choices": [{
                    "message": { "role": "assistant", "content": "```rust\npub fn sum_pair(a: i32, b: i32) -> i32 {\n    a + b\n}\n```" },
                    "finish_reason": "length"
                }],
                "usage": { "prompt_tokens": 100, "completion_tokens": 256 }
            }),
        )
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "badq"
fallback = ["badq"]
[providers.badq]
base_url = "{}"
model = "m1"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
[providers.trunc]
base_url = "{}"
model = "m2"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            bad_quality.url, truncated.url
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    let providers = body["providers"].as_array().unwrap();
    let badq_row = providers.iter().find(|p| p["name"] == "badq").unwrap();
    assert_eq!(badq_row["status"], "quality_failed");
    assert_eq!(badq_row["quality_ok"], false);
    assert_eq!(badq_row["truncated"], false);

    let trunc_row = providers.iter().find(|p| p["name"] == "trunc").unwrap();
    assert_eq!(trunc_row["status"], "truncated");
    assert_eq!(trunc_row["quality_ok"], false);
    assert_eq!(trunc_row["truncated"], true);
}

#[test]
fn bench_forwards_profile_extra_model_and_enforces_shared_max_cost() {
    let dir = tempfile::tempdir().unwrap();
    let dllm = Stub::start(|_, _| (200, bench_good_reply()));
    let plain = Stub::start(|_, _| (200, bench_good_reply()));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "dllm"
fallback = ["dllm", "plain"]
[providers.dllm]
base_url = "{}"
model = "llada-base"
diffusion = true
price_in_per_mtok = 0.0
price_out_per_mtok = 0.0
[providers.dllm.profiles.fast]
steps = 16
block_length = 4
[providers.plain]
base_url = "{}"
model = "plain-model"
price_in_per_mtok = 100.0
price_out_per_mtok = 200.0
"#,
            dllm.url, plain.url
        ),
    );

    // Profile, --extra, --model, --temperature, and --provider forwarding.
    let out = mercury(dir.path(), &cfg)
        .args([
            "bench",
            "--provider",
            "dllm",
            "--profile",
            "fast",
            "--extra",
            "steps=12",
            "--model",
            "llada-override",
            "--temperature",
            "0.2",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["providers"].as_array().unwrap().len(), 1);
    assert_eq!(body["providers"][0]["profile"], "fast");
    assert_eq!(body["providers"][0]["model"], "llada-override");
    let req = dllm.last();
    assert_eq!(req["model"], "llada-override");
    assert_eq!(req["steps"], 12);
    assert_eq!(req["block_length"], 4);
    assert_eq!(req["max_tokens"], 256);
    assert!((req["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-5);

    // --max-cost exhaustion fails with budget error and exit code 1 when zero providers succeed.
    let out = mercury(dir.path(), &cfg)
        .args([
            "bench",
            "--provider",
            "plain",
            "--max-cost",
            "0.0001",
            "--json",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["providers"][0]["status"], "error");
    assert!(body["providers"][0]["detail"]
        .as_str()
        .unwrap()
        .to_ascii_lowercase()
        .contains("spend limit"));
    assert_eq!(plain.count(), 0);

    // Shared Ledger across providers: dllm (zero-priced) passes while plain hits spend limit -> exit 4.
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench", "--max-cost", "0.0001", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    let providers = body["providers"].as_array().unwrap();
    assert_eq!(
        providers.iter().find(|p| p["name"] == "dllm").unwrap()["status"],
        "ok"
    );
    assert_eq!(
        providers.iter().find(|p| p["name"] == "plain").unwrap()["status"],
        "error"
    );
}

#[test]
fn bench_runs_flag_repeats_probes_and_rejects_zero() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, bench_good_reply()));
    let cfg = stub_config(dir.path(), &stub.url);

    // --runs 0 returns usage error (exit 2) in both plain and --json modes.
    mercury(dir.path(), &cfg)
        .args(["bench", "--runs", "0"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("--runs must be at least 1"));

    let out = mercury(dir.path(), &cfg)
        .args(["bench", "--runs", "0", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let err_body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(err_body["ok"], false);
    assert_eq!(err_body["error"], "--runs must be at least 1");
    assert_eq!(stub.count(), 0);

    // --runs 3 executes 3 probes and sums tokens and cost.
    let out = mercury(dir.path(), &cfg)
        .args(["bench", "--provider", "stub", "--runs", "3", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(stub.count(), 3);
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["runs"], 3);
    assert_eq!(body["providers"][0]["prompt_tokens"], 300);
    assert_eq!(body["providers"][0]["completion_tokens"], 150);
    assert!((body["providers"][0]["cost_usd"].as_f64().unwrap() - 0.0006).abs() < 1e-9);
}

#[test]
fn bench_exits_with_error_when_zero_providers_ready() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(!stdout.contains("No provider answered. Quickest fixes:"));
    let body: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(body["ok"], false);

    // Plain-text mode prints the status table followed by the shared setup hints and exits 1.
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("PROVIDER"));
    assert!(stdout.contains("MODEL"));
    assert!(stdout.contains("No provider answered. Quickest fixes:"));
    assert!(stdout.contains("ZENMUX_API_KEY"));
    assert!(stdout.contains("OPENROUTER_API_KEY"));
    assert!(stdout.contains("MERCURY_LOCAL_URL"));
}

#[test]
fn bench_mid_run_error_preserves_quality_reports_completed_runs_and_model_override() {
    let dir = tempfile::tempdir().unwrap();
    let pass_then_err = Stub::start(|_, n| {
        if n % 2 == 1 {
            (200, bench_good_reply())
        } else {
            (500, json!({"error": {"message": "upstream boom"}}))
        }
    });
    let fail_then_err = Stub::start(|_, n| {
        if n % 2 == 1 {
            (
                200,
                reply("```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"),
            )
        } else {
            (500, json!({"error": {"message": "second run failed"}}))
        }
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "good"
fallback = ["good"]
[providers.good]
base_url = "{}"
model = "good-model"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
[providers.badq]
base_url = "{}"
model = "badq-model"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            pass_then_err.url, fail_then_err.url
        ),
    );

    // JSON mode: completed_runs is 1, status is "error", quality_ok reflects completed run(s).
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args([
            "bench",
            "--runs",
            "3",
            "--model",
            "override/model",
            "--json",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["runs"], 3);
    let providers = body["providers"].as_array().unwrap();
    let good = providers.iter().find(|p| p["name"] == "good").unwrap();
    assert_eq!(good["model"], "override/model");
    assert_eq!(good["status"], "error");
    assert_eq!(good["completed_runs"], 1);
    assert_eq!(good["quality_ok"], true);
    assert!(good["latency_ms"].is_u64());
    assert!(good["detail"].as_str().unwrap().contains("upstream boom"));

    let badq = providers.iter().find(|p| p["name"] == "badq").unwrap();
    assert_eq!(badq["model"], "override/model");
    assert_eq!(badq["status"], "error");
    assert_eq!(badq["completed_runs"], 1);
    assert_eq!(badq["quality_ok"], false);

    // Plain-text mode: table shows MODEL override, `error (1/3)` in STATUS, and `pass`/`fail` in QUALITY.
    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench", "--runs", "3", "--model", "override/model"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let good_line = stdout.lines().find(|l| l.starts_with("good ")).unwrap();
    assert!(good_line.contains("override/model"));
    assert!(good_line.contains("error (1/3)"));
    assert!(good_line.contains("pass"));
    assert!(good_line.contains("upstream boom"));

    let badq_line = stdout.lines().find(|l| l.starts_with("badq ")).unwrap();
    assert!(badq_line.contains("override/model"));
    assert!(badq_line.contains("error (1/3)"));
    assert!(badq_line.contains("fail"));
}

#[test]
fn bench_respects_concurrency_limit_and_preserves_provider_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let cur = Arc::clone(&in_flight);
    let peak = Arc::clone(&max_in_flight);
    let stub = Stub::start_concurrent(move |_, _| {
        let active = cur.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(active, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(60));
        cur.fetch_sub(1, Ordering::SeqCst);
        (200, bench_good_reply())
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "alpha"
fallback = ["alpha"]
[providers.alpha]
base_url = "{url}"
model = "m-alpha"
[providers.beta]
base_url = "{url}"
model = "m-beta"
[providers.gamma]
base_url = "{url}"
model = "m-gamma"
"#,
            url = stub.url
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["bench", "-j", "1", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(stub.count(), 3);
    assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);

    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    let names: Vec<&str> = body["providers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|p| p["name"].as_str())
        .collect();
    let alpha_pos = names.iter().position(|&n| n == "alpha").unwrap();
    let beta_pos = names.iter().position(|&n| n == "beta").unwrap();
    let gamma_pos = names.iter().position(|&n| n == "gamma").unwrap();
    assert!(alpha_pos < beta_pos && beta_pos < gamma_pos);
}

#[test]
fn bench_explicit_local_probes_default_preset_url() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    for use_env in [false, true] {
        let mut cmd = mercury(dir.path(), &cfg);
        if use_env {
            cmd.env("MERCURY_PROVIDER", "local")
                .args(["bench", "--json"]);
        } else {
            cmd.args(["bench", "--provider", "local", "--json"]);
        }
        let out = cmd.output().unwrap();
        let body: Value = serde_json::from_slice(&out.stdout).unwrap();
        let providers = body["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0]["name"], "local");
        assert_ne!(
            providers[0]["status"], "not_configured",
            "explicit local should probe instead of returning not_configured: {body}"
        );
    }
}

#[test]
fn cli_gen_edit_fill_and_batch_expand_directory_and_glob_context() {
    let dir = tempfile::tempdir().unwrap();
    let types_dir = dir.path().join("types");
    std::fs::create_dir_all(types_dir.join("sub")).unwrap();
    std::fs::create_dir_all(types_dir.join(".git")).unwrap();
    std::fs::write(types_dir.join("a.rs"), "pub struct Alpha;\n").unwrap();
    std::fs::write(types_dir.join("sub/b.rs"), "pub struct Beta;\n").unwrap();
    std::fs::write(types_dir.join("notes.md"), "ignored by *.rs glob\n").unwrap();
    std::fs::write(types_dir.join("bin.dat"), b"bin\0data").unwrap();
    std::fs::write(types_dir.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();

    std::fs::write(dir.path().join("target.rs"), "fn old() {}\n").unwrap();
    std::fs::write(
        dir.path().join("hole.rs"),
        "fn f() {\n    // MERCURY:FILL use Alpha and Beta\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("MERCURY:FILL") || prompt.contains("infill") {
            (200, reply("```rust\n    let _ = (Alpha, Beta);\n```"))
        } else {
            (200, reply("```rust\nfn updated() {}\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. `mercury gen -c types` expands directory recursively, skips .git and binary, sorts paths.
    mercury(dir.path(), &cfg)
        .args(["gen", "-c", "types", "summarize"])
        .assert()
        .success();
    let gen_prompt = user_prompt(&stub.last());
    let pos_a = gen_prompt
        .find("pub struct Alpha;")
        .expect("Alpha in gen prompt");
    let pos_b = gen_prompt
        .find("pub struct Beta;")
        .expect("Beta in gen prompt");
    assert!(
        pos_a < pos_b,
        "context blocks should be sorted: {gen_prompt}"
    );
    assert!(!gen_prompt.contains("refs/heads/main"));
    assert!(!gen_prompt.contains("bin\0data"));

    // 2. `mercury edit -c "types/**/*.rs"` expands glob and skips non-matching files.
    mercury(dir.path(), &cfg)
        .args(["edit", "target.rs", "-i", "rename", "-c", "types/**/*.rs"])
        .assert()
        .success();
    let edit_prompt = user_prompt(&stub.last());
    assert!(edit_prompt.contains("pub struct Alpha;"));
    assert!(edit_prompt.contains("pub struct Beta;"));
    assert!(!edit_prompt.contains("ignored by *.rs glob"));

    // 3. `mercury fill -c "types/**/*.rs"` expands glob.
    mercury(dir.path(), &cfg)
        .args(["fill", "hole.rs", "-c", "types/**/*.rs"])
        .assert()
        .success();
    let fill_prompt = user_prompt(&stub.last());
    assert!(fill_prompt.contains("pub struct Alpha;"));
    assert!(fill_prompt.contains("pub struct Beta;"));

    // 4. `mercury batch` expands directory and glob context entries.
    let jobs = [
        json!({"id":"g1","op":"gen","prompt":"hi","context":["types"]}),
        json!({"id":"e1","op":"edit","file":"target.rs","instruction":"rename","context":["types/**/*.rs"]}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    let batch_out = mercury(dir.path(), &cfg)
        .args(["--json", "batch"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_body: Value = serde_json::from_slice(&batch_out.stdout).unwrap();
    assert_eq!(batch_body["ok"], true);
    let batch_edit_prompt = user_prompt(&stub.last());
    assert!(batch_edit_prompt.contains("pub struct Alpha;"));
    assert!(batch_edit_prompt.contains("pub struct Beta;"));

    // 5. Empty glob fails before any provider request.
    let before = stub.count();
    let err_out = mercury(dir.path(), &cfg)
        .args(["gen", "-c", "types/*.py", "hi"])
        .assert()
        .failure()
        .get_output()
        .clone();
    assert_eq!(stub.count(), before);
    assert!(String::from_utf8_lossy(&err_out.stderr).contains("matched no readable text files"));
}

#[test]
fn mcp_tools_expand_directory_and_glob_context_files() {
    let dir = tempfile::tempdir().unwrap();
    let ctx_dir = dir.path().join("ctx");
    std::fs::create_dir_all(ctx_dir.join("nested")).unwrap();
    std::fs::write(ctx_dir.join("a.rs"), "const A: i32 = 1;\n").unwrap();
    std::fs::write(ctx_dir.join("nested/b.rs"), "const B: i32 = 2;\n").unwrap();
    std::fs::write(ctx_dir.join("skip.txt"), "skip me\n").unwrap();
    std::fs::write(dir.path().join("edit_me.rs"), "fn x() {}\n").unwrap();
    std::fs::write(
        dir.path().join("fill_me.rs"),
        "fn y() {\n    // MERCURY:FILL body\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nfn ok() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["edit_me.rs"],"instruction":"update","context_files":["ctx/**/*.rs"]}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"fill_me.rs","context_files":["ctx"]}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"use ctx","context_files":["ctx/**/*.rs"]}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"empty","context_files":["ctx/*.py"]}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 4);
    for id in [1, 2, 3] {
        let r = replies.iter().find(|v| v["id"] == id).unwrap();
        assert_eq!(r["result"]["isError"], false, "reply {id}: {r}");
    }
    let r4 = replies.iter().find(|v| v["id"] == 4).unwrap();
    assert_eq!(r4["result"]["isError"], true);
    assert!(r4["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("matched no readable text files"));

    // Only the 3 valid calls should have hit the stub provider.
    assert_eq!(stub.count(), 3);
    let reqs = stub.requests.lock().unwrap();
    // MCP calls run concurrently, so match each request by its content rather
    // than by arrival order.
    let prompts: Vec<String> = reqs.iter().map(user_prompt).collect();
    let find = |needle: &str| {
        prompts
            .iter()
            .find(|p| p.contains(needle))
            .unwrap_or_else(|| panic!("no request containing {needle:?}: {prompts:?}"))
            .clone()
    };
    let edit_prompt = find("edit_me.rs");
    assert!(edit_prompt.contains("const A: i32 = 1;"));
    assert!(edit_prompt.contains("const B: i32 = 2;"));
    assert!(!edit_prompt.contains("skip me"));

    let fill_prompt = find("fill_me.rs");
    assert!(fill_prompt.contains("const A: i32 = 1;"));
    assert!(fill_prompt.contains("const B: i32 = 2;"));
    assert!(fill_prompt.contains("skip me"));

    let gen_prompt = find("use ctx");
    assert!(gen_prompt.contains("const A: i32 = 1;"));
    assert!(gen_prompt.contains("const B: i32 = 2;"));
    assert!(!gen_prompt.contains("skip me"));
}

#[test]
fn cli_batch_and_mcp_context_respect_gitignore_dotfiles_large_binary_and_empty_dir() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join(".github/workflows")).unwrap();
    std::fs::create_dir_all(root.join("dist")).unwrap();
    std::fs::create_dir_all(root.join("pkg")).unwrap();
    std::fs::create_dir_all(root.join("empty_dir")).unwrap();

    std::fs::write(root.join(".gitignore"), "dist/\n*.log\n!keep.log\n").unwrap();
    std::fs::write(root.join("pkg/.gitignore"), "gen.rs\n").unwrap();

    std::fs::write(root.join("pkg/lib.rs"), "pub fn visible() {}\n").unwrap();
    std::fs::write(root.join("pkg/gen.rs"), "pub fn nested_ignored() {}\n").unwrap();
    std::fs::write(root.join("dist/out.js"), "ignored_dist_content\n").unwrap();
    std::fs::write(root.join("debug.log"), "ignored_log_content\n").unwrap();
    std::fs::write(root.join("keep.log"), "kept_negated_log\n").unwrap();
    std::fs::write(root.join(".env"), "TOP_SECRET_ENV=1\n").unwrap();
    std::fs::write(root.join(".env.example"), "EXAMPLE_ENV=1\n").unwrap();
    std::fs::write(root.join(".npmrc"), "NPM_TOKEN=secret\n").unwrap();
    std::fs::write(root.join(".github/workflows/ci.yml"), "name: CI\n").unwrap();
    std::fs::write(root.join(".github/workflows/.secret.yml"), "secret: true\n").unwrap();
    std::fs::write(root.join("large_bad.dat"), vec![0xffu8; 1024 * 1024]).unwrap();

    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(root, &stub.url);

    // 1. Directory expansion excludes .env, .npmrc, .gitignore'd files, and 1 MiB invalid UTF-8,
    //    while keeping tracked source and negated !keep.log.
    mercury(root, &cfg)
        .args(["gen", "-c", ".", "summarize"])
        .assert()
        .success();
    let prompt = user_prompt(&stub.last());
    assert!(prompt.contains("pub fn visible()"));
    assert!(prompt.contains("kept_negated_log"));
    assert!(!prompt.contains("TOP_SECRET_ENV"));
    assert!(!prompt.contains("NPM_TOKEN"));
    assert!(!prompt.contains("ignored_dist_content"));
    assert!(!prompt.contains("ignored_log_content"));
    assert!(!prompt.contains("nested_ignored"));

    // 2. Explicit hidden file and explicit dot-glob succeed without leaking unrelated dotfiles.
    mercury(root, &cfg)
        .args([
            "gen",
            "-c",
            ".env.example",
            "-c",
            ".github/**/*.yml",
            "summarize",
        ])
        .assert()
        .success();
    let prompt = user_prompt(&stub.last());
    assert!(prompt.contains("EXAMPLE_ENV=1"));
    assert!(prompt.contains("name: CI"));
    assert!(!prompt.contains("TOP_SECRET_ENV"));
    assert!(!prompt.contains("secret: true"));

    // 3. Empty directory fails before hitting the provider stub.
    let before = stub.count();
    let err_out = mercury(root, &cfg)
        .args(["gen", "-c", "empty_dir", "summarize"])
        .assert()
        .failure()
        .get_output()
        .clone();
    assert_eq!(stub.count(), before);
    assert!(String::from_utf8_lossy(&err_out.stderr).contains("contained no readable text files"));

    // 4. MCP inherits identical filtering and empty-directory error handling.
    let mcp_input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"check","context_files":["**/*"]}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"empty","context_files":["empty_dir"]}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    let out = mercury(root, &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(mcp_input)
        .assert()
        .success()
        .get_output()
        .clone();
    let mut replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    replies.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(replies[0]["result"]["isError"], false);
    assert_eq!(replies[1]["result"]["isError"], true);
    assert!(replies[1]["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("contained no readable text files"));
    let mcp_prompt = user_prompt(&stub.last());
    assert!(mcp_prompt.contains("pub fn visible()"));
    assert!(mcp_prompt.contains("kept_negated_log"));
    assert!(!mcp_prompt.contains("TOP_SECRET_ENV"));
    assert!(!mcp_prompt.contains("ignored_dist_content"));
}

#[test]
fn gen_schema_file_and_inline_send_response_format_and_output_clean_json() {
    let dir = tempfile::tempdir().unwrap();
    let schema = json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" },
            "age": { "type": "integer" }
        },
        "required": ["name", "age"],
        "additionalProperties": false
    });
    let schema_path = dir.path().join("user.schema.json");
    std::fs::write(&schema_path, serde_json::to_string_pretty(&schema).unwrap()).unwrap();

    let stub = Stub::start(|_, n| {
        if n <= 2 {
            (200, reply(r#"{"name":"Ada","age":36}"#))
        } else {
            (
                200,
                reply("<think>drafting</think>\n```json\n{\"name\":\"Grace\",\"age\":85}\n```"),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. File path schema -> clean JSON on stdout
    let out = mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--schema",
            schema_path.to_str().unwrap(),
            "one user fixture",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed, json!({"name": "Ada", "age": 36}));
    let req1 = stub.last();
    assert_eq!(req1["response_format"]["type"], "json_schema");
    assert_eq!(req1["response_format"]["json_schema"]["strict"], true);
    assert_eq!(req1["response_format"]["json_schema"]["schema"], schema);

    // 2. File path schema with global --json -> GenResult envelope preserved
    let json_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "gen",
            "--schema",
            schema_path.to_str().unwrap(),
            "one user fixture",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let env: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(env["output"], r#"{"name":"Ada","age":36}"#);
    assert_eq!(env["truncated"], false);
    assert_eq!(env["meta"]["provider"], "stub");

    // 3. Inline JSON schema string + <think>/fenced JSON reply -> clean JSON on stdout
    let inline_out = mercury(dir.path(), &cfg)
        .args(["gen", "--schema", &schema.to_string(), "another user"])
        .assert()
        .success()
        .get_output()
        .clone();
    let parsed_inline: Value = serde_json::from_slice(&inline_out.stdout).unwrap();
    assert_eq!(parsed_inline, json!({"name": "Grace", "age": 85}));
    let req3 = stub.last();
    assert_eq!(req3["response_format"]["type"], "json_schema");
    assert_eq!(req3["response_format"]["json_schema"]["schema"], schema);
}

#[test]
fn gen_schema_rejects_invalid_empty_and_truncated_model_json() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| match n {
        1 => (200, reply("Sure, here is a user: Ada Lovelace")),
        2 => (200, reply(r#"{"name": "Ada""#)),
        3 => (200, reply("   ")),
        _ => (
            200,
            json!({
                "model": "stub-dllm",
                "choices": [{
                    "message": { "role": "assistant", "content": r#"{"name":"Ada"}"# },
                    "finish_reason": "length"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            }),
        ),
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"}}}"#;

    for (expected, code) in [
        ("valid JSON", 1),
        ("valid JSON", 1),
        ("empty output", 1),
        ("finish_reason=length", 4),
    ] {
        let out = mercury(dir.path(), &cfg)
            .args(["gen", "--schema", schema, "make json"])
            .assert()
            .code(code)
            .get_output()
            .clone();
        assert!(
            out.stdout.is_empty(),
            "must not emit invalid JSON to stdout"
        );
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains(expected),
            "expected `{expected}`, got: {stderr}"
        );
    }
}

#[test]
fn gen_schema_usage_errors_and_conflicts_exit_2_without_calling_provider() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("{}")));
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = r#"{"type":"object"}"#;

    // Conflicts with --code and --stream
    mercury(dir.path(), &cfg)
        .args(["gen", "--schema", schema, "--code", "hi"])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args(["gen", "--schema", schema, "--stream", "hi"])
        .assert()
        .code(2);

    // Missing file path (plain and --json)
    mercury(dir.path(), &cfg)
        .args(["gen", "--schema", "missing.schema.json", "hi"])
        .assert()
        .code(2);
    let json_err = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "--schema", "missing.schema.json", "hi"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let env: Value = serde_json::from_slice(&json_err.stdout).unwrap();
    assert_eq!(env["ok"], false);
    assert!(env["error"]
        .as_str()
        .unwrap()
        .contains("missing.schema.json"));

    // Non-object JSON and malformed JSON
    mercury(dir.path(), &cfg)
        .args(["gen", "--schema", "[1, 2, 3]", "hi"])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args(["gen", "--schema", "{not-json", "hi"])
        .assert()
        .code(2);

    assert_eq!(
        stub.count(),
        0,
        "provider must not be contacted on schema errors"
    );
}

#[test]
fn batch_gen_schema_forwards_response_format_and_fails_invalid_json() {
    let dir = tempfile::tempdir().unwrap();
    let schema_path = dir.path().join("item.schema.json");
    std::fs::write(
        &schema_path,
        r#"{"type":"object","properties":{"id":{"type":"integer"}}}"#,
    )
    .unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("bad") {
            (200, reply("not valid json"))
        } else if prompt.contains("fenced") {
            (200, reply("```json\n{\"id\":2}\n```"))
        } else {
            (200, reply(r#"{"id":1}"#))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let jobs = [
        json!({"id": "g1", "op": "gen", "prompt": "good", "schema": {"type": "object"}}),
        json!({"id": "g2", "op": "gen", "prompt": "fenced", "schema": schema_path}),
        json!({"id": "g3", "op": "gen", "prompt": "bad", "schema": {"type": "object"}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["--json", "batch"])
        .write_stdin(jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["results"][0]["ok"], true);
    assert_eq!(body["results"][0]["output"], r#"{"id":1}"#);
    assert_eq!(body["results"][1]["ok"], true);
    assert_eq!(body["results"][1]["output"], r#"{"id":2}"#);
    assert_eq!(body["results"][2]["ok"], false);
    assert!(body["results"][2]["error"]
        .as_str()
        .unwrap()
        .contains("valid JSON"));

    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    for req in reqs.iter() {
        assert_eq!(req["response_format"]["type"], "json_schema");
        assert_eq!(req["response_format"]["json_schema"]["strict"], true);
    }
}

#[test]
fn mcp_generate_schema_forwards_response_format_and_rejects_invalid_json() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("bad") {
            (200, reply("not json at all"))
        } else {
            (200, reply(r#"{"ok":true}"#))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});

    let messages = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "good json",
                    "schema": schema
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "bad json",
                    "schema": schema
                }
            }
        }),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";

    let out = mercury(dir.path(), &cfg)
        .args(["mcp"])
        .write_stdin(messages)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let r1 = replies.iter().find(|r| r["id"] == 1).unwrap();
    let r2 = replies.iter().find(|r| r["id"] == 2).unwrap();

    assert_eq!(r1["result"]["isError"], false);
    assert_eq!(
        r1["result"]["structuredContent"]["output"],
        r#"{"ok":true}"#
    );

    assert_eq!(r2["result"]["isError"], true);
    assert!(r2["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("valid JSON"));

    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    for req in reqs.iter() {
        assert_eq!(req["response_format"]["type"], "json_schema");
        assert_eq!(req["response_format"]["json_schema"]["strict"], true);
        assert_eq!(req["response_format"]["json_schema"]["schema"], schema);
    }
}

#[test]
fn mcp_generate_schema_with_progress_token_still_validates_json() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        if user_prompt(req).contains("bad") {
            (200, sse(&["not ", "json"], "stop"))
        } else {
            (
                200,
                sse(&["```json\n", r#"{"ok":"#, "true}", "\n```"], "stop"),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
    let call = |id: u64, prompt: &str| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": prompt, "schema": schema },
                "_meta": { "progressToken": format!("p{id}") }
            }
        })
        .to_string()
    };
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(format!(
            "{}\n{}\n",
            call(1, "good json"),
            call(2, "bad json")
        ))
        .assert()
        .success()
        .get_output()
        .clone();
    let frames: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(frames
        .iter()
        .any(|f| f["method"] == "notifications/progress"));
    let r1 = frames.iter().find(|r| r["id"] == 1).unwrap();
    let r2 = frames.iter().find(|r| r["id"] == 2).unwrap();
    assert_eq!(r1["result"]["isError"], false);
    assert_eq!(
        r1["result"]["structuredContent"]["output"],
        r#"{"ok":true}"#
    );
    assert_eq!(r2["result"]["isError"], true);
    assert!(r2["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("valid JSON"));
    for req in stub.requests.lock().unwrap().iter() {
        assert_eq!(req["stream"], true);
        assert_eq!(req["response_format"]["type"], "json_schema");
    }
}

#[test]
fn dry_run_gen_zero_http_json_unpriced_and_budget() {
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let dir = tempfile::tempdir().unwrap();
    let ctx_file = dir.path().join("ref.txt");
    std::fs::write(&ctx_file, "reference context body\n").unwrap();

    let priced_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );

    // 1. Human-readable gen --dry-run
    let out = mercury(dir.path(), &priced_cfg)
        .args(["gen", "--dry-run", "--max-tokens", "512", "hello world"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("dry-run gen"), "stdout: {stdout}");
    assert!(stdout.contains("stub/stub-dllm"), "stdout: {stdout}");
    assert!(stdout.contains("<=512 out tok"), "stdout: {stdout}");
    assert!(stdout.contains('$'), "stdout: {stdout}");
    assert_eq!(stub.count(), 0);

    // 2. JSON gen --dry-run with --context
    let json_out = mercury(dir.path(), &priced_cfg)
        .args([
            "--json",
            "--dry-run",
            "gen",
            "-c",
            "ref.txt",
            "--system",
            "be terse",
            "--max-tokens",
            "256",
            "explain",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["provider"], "stub");
    assert_eq!(body["model"], "stub-dllm");
    assert_eq!(body["diffusion"], true);
    assert!(body["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(body["max_completion_tokens"], 256);
    assert!(body["cost_usd"].as_f64().unwrap() > 0.0);
    let msgs = body["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[0]["content"], "be terse");
    assert!(msgs[1]["content"]
        .as_str()
        .unwrap()
        .contains("reference context body"));
    assert_eq!(stub.count(), 0);

    // 3. Budget violation during gen --dry-run
    let budget_out = mercury(dir.path(), &priced_cfg)
        .args([
            "--json",
            "--dry-run",
            "--max-cost",
            "0.000001",
            "gen",
            "--max-tokens",
            "4096",
            "hello",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let budget_body: Value = serde_json::from_slice(&budget_out.stdout).unwrap();
    assert_eq!(budget_body["ok"], false);
    assert!(budget_body["error"]
        .as_str()
        .unwrap()
        .contains("spend limit exceeded"));
    assert_eq!(stub.count(), 0);

    // 4. Unpriced provider reports cost_usd: null in JSON and `cost n/a` in human output
    let unpriced_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-local"
"#,
            stub.url
        ),
    );
    let unpriced_plain = mercury(dir.path(), &unpriced_cfg)
        .args(["gen", "--dry-run", "hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(unpriced_plain.stdout)
        .unwrap()
        .contains("cost n/a"));

    let unpriced_json = mercury(dir.path(), &unpriced_cfg)
        .args(["--json", "gen", "--dry-run", "hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    let ubody: Value = serde_json::from_slice(&unpriced_json.stdout).unwrap();
    assert!(ubody.get("cost_usd").is_some());
    assert!(ubody["cost_usd"].is_null());
    assert_eq!(stub.count(), 0);
}

#[test]
fn dry_run_edit_selectors_budget_and_no_writes_or_verify() {
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let a_orig = "fn alpha() {\n    let x = 1;\n}\n\nfn beta() {\n    let y = 2;\n}\n";
    let b_orig = "fn beta() {\n    let z = 3;\n}\n";
    std::fs::write(&a, a_orig).unwrap();
    std::fs::write(&b, b_orig).unwrap();
    let marker_file = dir.path().join("verify_ran.txt");

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );

    // 1. --symbol across multiple files with --write and --verify: resolves exact line ranges,
    // writes nothing, never runs --verify, sends 0 HTTP requests.
    let verify_cmd = format!("echo ran > {}", marker_file.display());
    let sym_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "--dry-run",
            "edit",
            "a.rs",
            "b.rs",
            "-i",
            "rename y/z",
            "--symbol",
            "beta",
            "--write",
            "--verify",
            &verify_cmd,
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let sym_body: Value = serde_json::from_slice(&sym_out.stdout).unwrap();
    assert_eq!(sym_body["ok"], true);
    assert_eq!(sym_body["dry_run"], true);
    assert!(sym_body.get("verify").is_none());
    assert_eq!(sym_body["files"][0]["dry_run"]["lines"], "5:7");
    assert_eq!(sym_body["files"][1]["dry_run"]["lines"], "1:3");
    assert_eq!(sym_body["files"][0]["written"], false);
    assert!(
        sym_body["files"][0]["dry_run"]["messages"]
            .as_array()
            .unwrap()
            .len()
            >= 2
    );
    assert!(!marker_file.exists());
    assert_eq!(std::fs::read_to_string(&a).unwrap(), a_orig);
    assert_eq!(std::fs::read_to_string(&b).unwrap(), b_orig);
    assert_eq!(stub.count(), 0);

    // 2. --lines and --regex in human-readable output
    let lines_out = mercury(dir.path(), &cfg)
        .args(["edit", "--dry-run", "a.rs", "-i", "fix", "--lines", "1:3"])
        .assert()
        .success()
        .get_output()
        .clone();
    let lines_str = String::from_utf8(lines_out.stdout).unwrap();
    assert!(lines_str.contains("(lines 1:3)"), "stdout: {lines_str}");

    let regex_out = mercury(dir.path(), &cfg)
        .args(["edit", "--dry-run", "a.rs", "-i", "fix", "--regex", "let y"])
        .assert()
        .success()
        .get_output()
        .clone();
    let regex_str = String::from_utf8(regex_out.stdout).unwrap();
    assert!(regex_str.contains("(lines 6:6)"), "stdout: {regex_str}");

    // 3. Selector error reports local error with exit code 1 and 0 HTTP requests
    let err_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "--dry-run",
            "edit",
            "a.rs",
            "-i",
            "fix",
            "--symbol",
            "nonexistent",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let err_body: Value = serde_json::from_slice(&err_out.stdout).unwrap();
    assert_eq!(err_body["ok"], false);
    assert!(err_body["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("matched 0 declarations"));

    // 4. Cumulative --max-cost allows first file and blocks second (partial exit 4)
    let first_cost = sym_body["files"][0]["dry_run"]["cost_usd"]
        .as_f64()
        .unwrap();
    let tight_limit = format!("{:.6}", first_cost * 1.2);
    let cap_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "--dry-run",
            "--max-cost",
            &tight_limit,
            "edit",
            "a.rs",
            "b.rs",
            "-i",
            "rename",
            "--symbol",
            "beta",
        ])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let cap_body: Value = serde_json::from_slice(&cap_out.stdout).unwrap();
    assert_eq!(cap_body["files"][0]["ok"], true);
    assert_eq!(cap_body["files"][1]["ok"], false);
    assert!(cap_body["files"][1]["error"]
        .as_str()
        .unwrap()
        .contains("spend limit exceeded"));
    assert_eq!(stub.count(), 0);
}

#[test]
fn dry_run_fill_reports_line_and_missing_marker() {
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("f.rs");
    let orig = "fn main() {\n    // MERCURY:FILL print greeting\n}\n";
    std::fs::write(&f, orig).unwrap();
    let no_marker = dir.path().join("empty.rs");
    std::fs::write(&no_marker, "fn main() {}\n").unwrap();

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );

    let plain = mercury(dir.path(), &cfg)
        .args(["fill", "--dry-run", "--write", "f.rs"])
        .assert()
        .success()
        .get_output()
        .clone();
    let plain_str = String::from_utf8(plain.stdout).unwrap();
    assert!(plain_str.contains("(line 2)"), "stdout: {plain_str}");

    let json_out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "--dry-run", "f.rs"])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["files"][0]["dry_run"]["line"], 2);
    assert_eq!(body["files"][0]["written"], false);
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);

    let miss = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "--dry-run", "empty.rs"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let miss_body: Value = serde_json::from_slice(&miss.stdout).unwrap();
    assert_eq!(miss_body["ok"], false);
    assert!(miss_body["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("not found"));
    assert_eq!(stub.count(), 0);
}

#[test]
fn dry_run_batch_jsonl_duplicates_and_budget() {
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.rs");
    let f = dir.path().join("f.rs");
    let a_orig = "fn one() {\n    1\n}\n";
    let f_orig = "fn hole() {\n    // MERCURY:FILL body\n}\n";
    std::fs::write(&a, a_orig).unwrap();
    std::fs::write(&f, f_orig).unwrap();

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );

    let jobs = [
        json!({"id": "e1", "op": "edit", "file": "a.rs", "instruction": "inc", "symbol": "one"}),
        json!({"id": "f1", "op": "fill", "file": "f.rs"}),
        json!({"id": "g1", "op": "gen", "prompt": "say hi", "max_tokens": 128}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    // 1. Bare batch --dry-run emits JSONL in input order
    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--dry-run"])
        .write_stdin(jobs.clone())
        .assert()
        .success()
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["id"], "e1");
    assert_eq!(lines[0]["dry_run"]["lines"], "1:3");
    assert_eq!(lines[1]["id"], "f1");
    assert_eq!(lines[1]["dry_run"]["line"], 2);
    assert_eq!(lines[2]["id"], "g1");
    assert_eq!(lines[2]["dry_run"]["max_completion_tokens"], 128);
    assert!(lines[2]["dry_run"]["messages"].as_array().unwrap().len() == 1);
    assert_eq!(stub.count(), 0);

    // 2. --json batch --dry-run wraps in single object with dry_run: true
    let json_out = mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--dry-run"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["results"].as_array().unwrap().len(), 3);

    // 3. Duplicate targets with --write during --dry-run -> exit 4 (partial)
    let dup_jobs = [
        json!({"id": "d1", "op": "edit", "file": "a.rs", "instruction": "first"}),
        json!({"id": "d2", "op": "edit", "file": "./a.rs", "instruction": "second"}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    let dup_out = mercury(dir.path(), &cfg)
        .args(["batch", "--dry-run", "--write"])
        .write_stdin(dup_jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let dup_lines: Vec<Value> = String::from_utf8(dup_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(dup_lines[0]["ok"], true);
    assert_eq!(dup_lines[1]["ok"], false);
    assert!(dup_lines[1]["error"]
        .as_str()
        .unwrap()
        .contains("duplicate target"));

    // 4. All jobs failing budget -> exit 1
    let fail_jobs =
        json!({"id": "g1", "op": "gen", "prompt": "hi", "max_tokens": 4096}).to_string();
    mercury(dir.path(), &cfg)
        .args(["batch", "--dry-run", "--max-cost", "0.000001"])
        .write_stdin(fail_jobs)
        .assert()
        .code(1);

    assert_eq!(std::fs::read_to_string(&a).unwrap(), a_orig);
    assert_eq!(std::fs::read_to_string(&f).unwrap(), f_orig);
    assert_eq!(stub.count(), 0);
}

#[test]
fn dry_run_rejects_non_model_subcommands_and_stream() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "default = \"local\"\nfallback = []\n");

    for args in [
        vec!["--dry-run", "providers"],
        vec!["--dry-run", "doctor"],
        vec!["--dry-run", "completions", "bash"],
        vec!["--dry-run", "gen", "--stream", "hi"],
    ] {
        mercury(dir.path(), &cfg).args(&args).assert().code(2);
        let mut json_args = vec!["--json"];
        json_args.extend(args);
        let out = mercury(dir.path(), &cfg)
            .args(&json_args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        let body: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(body["ok"], false);
        assert!(body["error"].as_str().unwrap().contains("--dry-run"));
    }
    assert!(!dir.path().join(".mercury.toml").exists());
}

#[test]
fn mcp_supports_verify_timeout_flag_per_call_overrides_and_schema_file_paths() {
    let dir = tempfile::tempdir().unwrap();
    let edit_file = dir.path().join("edit.txt");
    let fill_file = dir.path().join("fill.txt");
    let batch_file = dir.path().join("batch.txt");
    let schema_file = dir.path().join("schema.json");
    std::fs::write(&edit_file, "old edit\n").unwrap();
    std::fs::write(&fill_file, "before\n// MERCURY:FILL\nafter\n").unwrap();
    std::fs::write(&batch_file, "old batch\n").unwrap();
    std::fs::write(
        &schema_file,
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#,
    )
    .unwrap();

    let stub = Stub::start(|_, _| (200, reply(r#"{"answer":"ok"}"#)));
    let cfg = stub_config(dir.path(), &stub.url);

    let slow_verify = if cfg!(windows) {
        "ping -n 6 127.0.0.1 >nul"
    } else {
        "sleep 5"
    };

    let input = [
        // 1. Per-call temperature on mercury_edit + startup --verify-timeout 0 kills slow verify
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["edit.txt"],
                    "instruction": "update",
                    "temperature": 0.35,
                    "verify": slow_verify
                }
            }
        }),
        // 2. Per-call temperature on mercury_fill + per-call verify_timeout override (10s) lets fast verify pass
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "mercury_fill",
                "arguments": {
                    "file": "fill.txt",
                    "temperature": 0.45,
                    "verify": "exit 0",
                    "verify_timeout": 10
                }
            }
        }),
        // 3. Per-call temperature + schema file path on mercury_generate
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "return json",
                    "schema": schema_file.to_string_lossy(),
                    "temperature": 0.55
                }
            }
        }),
        // 4. Missing schema file path fails identically to CLI/batch
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "return json",
                    "schema": "does-not-exist-schema.json"
                }
            }
        }),
        // 5. Batch-level temperature + verify_timeout on mercury_batch
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {
                "name": "mercury_batch",
                "arguments": {
                    "jobs": [{"id": "b1", "op": "edit", "file": "batch.txt", "instruction": "update"}],
                    "temperature": 0.65,
                    "verify": slow_verify,
                    "verify_timeout": 0
                }
            }
        }),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "-t", "0.1", "mcp", "--verify-timeout", "0"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();

    let mut replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    replies.sort_by_key(|r| r["id"].as_i64());
    assert_eq!(replies.len(), 5);

    // 1: startup --verify-timeout 0 timed out and rolled back edit.txt
    assert_eq!(replies[0]["result"]["isError"], true);
    assert!(
        replies[0]["result"]["structuredContent"]["verify"]["output_tail"]
            .as_str()
            .unwrap_or("")
            .contains("timed out after 0s")
    );
    assert_eq!(std::fs::read_to_string(&edit_file).unwrap(), "old edit\n");

    // 2: per-call verify_timeout=10 overrode startup 0s and passed
    assert_eq!(replies[1]["result"]["isError"], false);
    assert_eq!(
        replies[1]["result"]["structuredContent"]["verify"]["passed"],
        true
    );

    // 3: schema file path worked
    assert_eq!(replies[2]["result"]["isError"], false);
    assert_eq!(
        replies[2]["result"]["structuredContent"]["output"],
        r#"{"answer":"ok"}"#
    );

    // 4: missing schema file path failed with -32602 without hitting provider
    assert!(replies[3].get("result").is_none(), "got: {}", replies[3]);
    assert_eq!(replies[3]["error"]["code"], -32602, "got: {}", replies[3]);
    assert!(replies[3]["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("not found"));

    // 5: mercury_batch verify_timeout=0 timed out and rolled back batch.txt
    assert_eq!(replies[4]["result"]["isError"], true);
    assert!(
        replies[4]["result"]["structuredContent"]["verify"]["output_tail"]
            .as_str()
            .unwrap_or("")
            .contains("timed out after 0s")
    );
    assert_eq!(std::fs::read_to_string(&batch_file).unwrap(), "old batch\n");

    // Verify all 4 provider calls received their per-call temperature overrides
    // and the generate call received the loaded schema (order-independent under JoinSet dispatch).
    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 4);
    let mut temps: Vec<i64> = reqs
        .iter()
        .map(|r| (r["temperature"].as_f64().unwrap() * 100.0).round() as i64)
        .collect();
    temps.sort();
    assert_eq!(temps, vec![35, 45, 55, 65]);
    let schema_req = reqs
        .iter()
        .find(|r| r.get("response_format").is_some())
        .expect("expected one request with response_format");
    assert!((schema_req["temperature"].as_f64().unwrap() - 0.55).abs() < 1e-5);
    assert_eq!(
        schema_req["response_format"]["json_schema"]["schema"]["properties"]["answer"]["type"],
        "string"
    );
}

#[test]
fn fill_rejects_empty_marker_and_inline_code() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rs\nunreachable()\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Empty and whitespace-only --marker fail immediately with exit code 2 (plain and --json).
    let single = dir.path().join("single.rs");
    std::fs::write(&single, "fn f() {\n    // MERCURY:FILL\n}\n").unwrap();
    for bad in ["", "   "] {
        mercury(dir.path(), &cfg)
            .args(["fill", "single.rs", "--marker", bad])
            .assert()
            .code(2);
        let out = mercury(dir.path(), &cfg)
            .args(["--json", "fill", "single.rs", "--marker", bad])
            .assert()
            .code(2)
            .get_output()
            .clone();
        let body: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(body["ok"], false);
        assert!(body["error"].as_str().unwrap().contains("empty"));
    }

    // 2. Inline code on a second marker in a multi-marker file fails before any provider call.
    let multi_bad = dir.path().join("multi_bad.rs");
    let multi_bad_orig =
        "fn a() {\n    // MERCURY:FILL ok\n}\nfn b() {\n    let y = 2; // MERCURY:FILL bad\n}\n";
    std::fs::write(&multi_bad, multi_bad_orig).unwrap();
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "multi_bad.rs", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    let err = body["files"][0]["error"].as_str().unwrap();
    assert!(err.contains("multi_bad.rs:5"), "got: {err}");
    assert_eq!(std::fs::read_to_string(&multi_bad).unwrap(), multi_bad_orig);

    // 3. Inline code before the marker is rejected with the 1-based line number and file untouched.
    let inline = dir.path().join("inline.rs");
    let inline_orig = "fn f() {\n    let x = 1; // MERCURY:FILL\n}\n";
    std::fs::write(&inline, inline_orig).unwrap();
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "inline.rs", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    let err = body["files"][0]["error"].as_str().unwrap();
    assert!(err.contains("inline.rs:2"), "got: {err}");
    assert_eq!(std::fs::read_to_string(&inline).unwrap(), inline_orig);
    assert_eq!(stub.count(), 0);
}

#[test]
fn fill_strips_comment_closers_and_reindents_tab_indented_files() {
    let dir = tempfile::tempdir().unwrap();
    let html = dir.path().join("page.html");
    std::fs::write(
        &html,
        "<div>\n\t\t<!-- MERCURY:FILL render greeting -->\n</div>\n",
    )
    .unwrap();
    let stub = Stub::start(|_, _| {
        (
            200,
            reply("```html\n    <p>Hello</p>\n      <span>World</span>\n```"),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["fill", "page.html", "--write"])
        .assert()
        .success();

    assert_eq!(
        std::fs::read_to_string(&html).unwrap(),
        "<div>\n\t\t<p>Hello</p>\n\t\t  <span>World</span>\n</div>\n"
    );
    let prompt = user_prompt(&stub.last());
    assert!(
        prompt.ends_with("What belongs in the hole: render greeting"),
        "prompt was: {prompt:?}"
    );
}

fn parse_help_subcommands(help: &str) -> Vec<String> {
    let mut subcommands = Vec::new();
    let mut in_commands = false;
    for line in help.lines() {
        if line.trim() == "Commands:" {
            in_commands = true;
            continue;
        }
        if !in_commands {
            continue;
        }
        if line.trim().is_empty() {
            break;
        }
        if line.starts_with("  ") && !line.starts_with("   ") {
            if let Some(name) = line.split_whitespace().next() {
                if name != "help" {
                    subcommands.push(name.to_string());
                }
            }
        }
    }
    subcommands
}

fn parse_help_long_flags(help: &str) -> Vec<String> {
    let mut flags = Vec::new();
    let mut in_options = false;
    for line in help.lines() {
        let trimmed_line = line.trim();
        if matches!(trimmed_line, "Options:" | "Global Options:") {
            in_options = true;
            continue;
        }
        if !in_options {
            continue;
        }
        if trimmed_line.is_empty() {
            in_options = false;
            continue;
        }
        for tok in line.split_whitespace() {
            let trimmed = tok.trim_end_matches(',');
            if trimmed.starts_with("--")
                && trimmed.len() > 2
                && trimmed != "--help"
                && trimmed != "--version"
                && trimmed
                    .chars()
                    .skip(2)
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            {
                flags.push(trimmed.to_string());
                break;
            }
        }
    }
    flags
}

fn extract_markdown_section<'a>(doc: &'a str, heading: &str) -> Option<&'a str> {
    let start = doc.find(heading)?;
    let rest = &doc[start + heading.len()..];
    let end = rest
        .find("\n#### ")
        .into_iter()
        .chain(rest.find("\n### "))
        .chain(rest.find("\n## "))
        .min()
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

#[test]
fn docs_mcp_tool_schemas_match_tools_list() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "default = \"local\"\nfallback = []\n");
    let req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).to_string();

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(format!("{req}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let resp: Value = serde_json::from_slice(&out.stdout).unwrap();
    let tools = resp["result"]["tools"]
        .as_array()
        .expect("tools/list should return a tools array");
    assert!(!tools.is_empty(), "tools/list returned no tools");

    let guide_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/AGENT_GUIDE.md");
    let guide = std::fs::read_to_string(&guide_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", guide_path.display()));

    for tool in tools {
        let name = tool["name"].as_str().expect("tool must have a string name");
        let heading = format!("#### `{name}`");
        let section = extract_markdown_section(&guide, &heading).unwrap_or_else(|| {
            panic!("docs/AGENT_GUIDE.md is missing a section headed `{heading}`")
        });

        let documented: std::collections::BTreeSet<&str> = section
            .lines()
            .filter_map(|line| {
                let rest = line.trim().strip_prefix("| `")?;
                let end = rest.find("` |")?;
                Some(&rest[..end])
            })
            .collect();

        let properties = tool["inputSchema"]["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("MCP tool `{name}` missing inputSchema.properties"));

        for param in properties.keys() {
            assert!(
                documented.contains(param.as_str()),
                "docs/AGENT_GUIDE.md is missing MCP parameter `{param}` in the `{name}` table"
            );
        }
        for doc_param in &documented {
            assert!(
                properties.contains_key(*doc_param),
                "docs/AGENT_GUIDE.md documents unknown MCP parameter `{doc_param}` in the `{name}` table"
            );
        }
    }
}

#[test]
fn docs_cli_subcommands_and_flags_match_help() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let docs: [(&str, String); 3] = [
        "README.md",
        "docs/AGENT_GUIDE.md",
        "skills/mercury/SKILL.md",
    ]
    .map(|rel| {
        let body = std::fs::read_to_string(manifest_dir.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        (rel, body)
    });

    let top_help_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .arg("--help")
        .assert()
        .success()
        .get_output()
        .clone();
    let top_help = String::from_utf8(top_help_out.stdout).unwrap();

    let subcommands = parse_help_subcommands(&top_help);
    assert!(
        !subcommands.is_empty(),
        "failed to parse subcommands from `mercury --help`"
    );
    for subcmd in &subcommands {
        let needle = format!("mercury {subcmd}");
        for (rel, body) in &docs {
            assert!(
                body.contains(&needle),
                "{rel} is missing shipped CLI subcommand `{subcmd}` (expected `{needle}`)"
            );
        }
    }

    let global_flags = parse_help_long_flags(&top_help);
    assert!(
        !global_flags.is_empty(),
        "failed to parse global flags from `mercury --help`"
    );
    for flag in &global_flags {
        assert!(
            docs[0].1.contains(flag),
            "README.md is missing shipped global CLI flag `{flag}`"
        );
    }

    let edit_help_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["edit", "--help"])
        .assert()
        .success()
        .get_output()
        .clone();
    let edit_flags = parse_help_long_flags(&String::from_utf8(edit_help_out.stdout).unwrap());

    let gen_help_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["gen", "--help"])
        .assert()
        .success()
        .get_output()
        .clone();
    let gen_flags = parse_help_long_flags(&String::from_utf8(gen_help_out.stdout).unwrap());

    let batch_help_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["batch", "--help"])
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_flags = parse_help_long_flags(&String::from_utf8(batch_help_out.stdout).unwrap());

    let init_help_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["init", "--help"])
        .assert()
        .success()
        .get_output()
        .clone();
    let init_flags = parse_help_long_flags(&String::from_utf8(init_help_out.stdout).unwrap());

    let key_flags = [
        "--filename",
        "--lines",
        "--regex",
        "--symbol",
        "--context",
        "--include-ignored",
        "--max-tokens",
        "--no-edit-guards",
        "--failed-out",
        "--fail-fast",
        "--write",
        "--confirm",
        "--verify",
        "--verify-timeout",
        "--verify-retries",
        "--code",
        "--schema",
        "--stream",
        "--output",
        "--continue",
        "--cid",
        "--profile",
        "--config",
        "--max-cost",
        "--extra",
        "--color",
        "--dry-run",
        "--json",
        "--mcp",
    ];
    for flag in key_flags {
        let flag_str = flag.to_string();
        assert!(
            global_flags.contains(&flag_str)
                || edit_flags.contains(&flag_str)
                || gen_flags.contains(&flag_str)
                || batch_flags.contains(&flag_str)
                || init_flags.contains(&flag_str),
            "expected key flag `{flag}` to be present in CLI --help output"
        );
        for (rel, body) in &docs {
            assert!(
                body.contains(flag),
                "{rel} is missing key CLI flag `{flag}`"
            );
        }
    }

    for (rel, body) in &docs {
        assert!(
            body.contains("`completions`, `gen --stream`, and `mcp`"),
            "{rel} should list `completions`, `gen --stream`, and `mcp` as `--json` exclusions"
        );
    }
}

#[test]
fn gen_providers_and_doctor_json_emit_top_level_ok() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("cut off") {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "partial" },
                        "finish_reason": "length"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 4 }
                }),
            )
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. gen --json complete -> ok: true, keeps existing fields
    let out_file = dir.path().join("gen.txt");
    let ok_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "gen",
            "complete",
            "-o",
            out_file.to_str().unwrap(),
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let ok_json: Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(ok_json["ok"], true);
    assert_eq!(ok_json["output"], "ok");
    assert_eq!(ok_json["truncated"], false);
    assert_eq!(ok_json["written"], true);
    assert!(ok_json["output_path"].is_string());
    assert!(ok_json["meta"].is_object());

    // 2. gen --json truncated -> ok: false, exit 4
    let trunc_out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "cut off"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let trunc_json: Value = serde_json::from_slice(&trunc_out.stdout).unwrap();
    assert_eq!(trunc_json["ok"], false);
    assert_eq!(trunc_json["truncated"], true);
    assert_eq!(trunc_json["output"], "partial");
    assert!(trunc_json["meta"].is_object());

    // 3. providers --json -> ok: true alongside default, fallback, providers
    let prov_out = mercury(dir.path(), &cfg)
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let prov_json: Value = serde_json::from_slice(&prov_out.stdout).unwrap();
    assert_eq!(prov_json["ok"], true);
    assert!(prov_json["default"].is_string());
    assert!(prov_json["fallback"].is_array());
    assert!(prov_json["providers"].is_array());

    // 4. doctor --json healthy -> ok: true; all failing -> ok: false (exit 1)
    let doc_ok = mercury(dir.path(), &cfg)
        .args(["--json", "doctor"])
        .assert()
        .success()
        .get_output()
        .clone();
    let doc_ok_json: Value = serde_json::from_slice(&doc_ok.stdout).unwrap();
    assert_eq!(doc_ok_json["ok"], true);
    assert!(doc_ok_json["config_files"].is_array());
    assert!(doc_ok_json["providers"].is_array());

    let down_cfg = write_config(
        dir.path(),
        "default = \"down\"\nfallback = []\n\n[providers.down]\nbase_url = \"http://127.0.0.1:1/v1\"\nmodel = \"m\"\n",
    );
    let doc_fail = mercury(dir.path(), &down_cfg)
        .args(["--json", "doctor"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let doc_fail_json: Value = serde_json::from_slice(&doc_fail.stdout).unwrap();
    assert_eq!(doc_fail_json["ok"], false);
    assert!(doc_fail_json["config_files"].is_array());
    assert!(doc_fail_json["providers"].is_array());
}

#[test]
fn mcp_generate_and_batch_emit_top_level_ok_matching_is_error() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("cut off") {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "partial" },
                        "finish_reason": "length"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 4 }
                }),
            )
        } else {
            (200, reply("done"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"ok"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"cut off"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"id":"g1","op":"gen","prompt":"ok"}]}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"id":"e1","op":"edit","file":"missing.txt","instruction":"x"}]}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let mut replies: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    replies.sort_by_key(|r| r["id"].as_i64());

    let tools = replies[0]["result"]["tools"].as_array().unwrap();
    let tool = |name: &str| tools.iter().find(|t| t["name"] == name).unwrap();
    for name in ["mercury_generate", "mercury_batch"] {
        let req = tool(name)["outputSchema"]["required"].as_array().unwrap();
        assert!(req.iter().any(|k| k == "ok"), "{name} missing required ok");
    }

    // Complete generate -> ok: true, isError: false
    assert_eq!(replies[1]["result"]["isError"], false);
    assert_eq!(replies[1]["result"]["structuredContent"]["ok"], true);
    assert_matches_schema(
        &replies[1]["result"]["structuredContent"],
        &tool("mercury_generate")["outputSchema"],
        "mercury_generate_ok",
    );

    // Truncated generate -> ok: false, isError: true
    assert_eq!(replies[2]["result"]["isError"], true);
    assert_eq!(replies[2]["result"]["structuredContent"]["ok"], false);
    assert_matches_schema(
        &replies[2]["result"]["structuredContent"],
        &tool("mercury_generate")["outputSchema"],
        "mercury_generate_truncated",
    );

    // Passing batch -> ok: true, isError: false
    assert_eq!(replies[3]["result"]["isError"], false);
    assert_eq!(replies[3]["result"]["structuredContent"]["ok"], true);
    assert_matches_schema(
        &replies[3]["result"]["structuredContent"],
        &tool("mercury_batch")["outputSchema"],
        "mercury_batch_ok",
    );

    // Failing batch -> ok: false, isError: true
    assert_eq!(replies[4]["result"]["isError"], true);
    assert_eq!(replies[4]["result"]["structuredContent"]["ok"], false);
    assert_matches_schema(
        &replies[4]["result"]["structuredContent"],
        &tool("mercury_batch")["outputSchema"],
        "mercury_batch_fail",
    );
}
#[test]
fn usage_errors_for_extra_batch_and_empty_edit_exit_2_with_json_envelope() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn main() {}\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Malformed --extra exits 2 under gen, doctor, and bench
    for args in [
        vec!["--json", "gen", "hi", "--extra", "bad"],
        vec!["--json", "doctor", "--extra", "bad"],
        vec!["--json", "bench", "--extra", "bad"],
    ] {
        let out = mercury(dir.path(), &cfg)
            .args(&args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stderr.is_empty(), "{args:?}");
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert!(v["error"].as_str().unwrap().contains("KEY=VALUE"));
    }

    // 2. Empty edit instructions (inline and piped via `-`) exit 2
    for instruction in ["", "   \t "] {
        let out = mercury(dir.path(), &cfg)
            .args(["--json", "edit", "a.rs", "-i", instruction])
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stderr.is_empty());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error"], "empty instruction");
    }
    let piped_empty = mercury(dir.path(), &cfg)
        .args(["--json", "edit", "a.rs", "-i", "-"])
        .write_stdin("   \n")
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(piped_empty.stderr.is_empty());
    let v: Value = serde_json::from_slice(&piped_empty.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"], "empty instruction");

    // 3. Batch usage errors exit 2 with JSON error envelope
    let batch_usage_cases = [
        "{not valid json",
        "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\",\"lines\":\"1:1\",\"regex\":\"main\"}",
        "{\"op\":\"gen\",\"prompt\":\"p\",\"code\":true,\"schema\":{\"type\":\"object\"}}",
        "{\"op\":\"gen\",\"prompt\":\"p\",\"schema\":[1,2]}",
        "{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"   \"}",
        "{\"op\":\"gen\",\"prompt\":\"\"}",
    ];
    for line in batch_usage_cases {
        let out = mercury(dir.path(), &cfg)
            .args(["--json", "batch"])
            .write_stdin(line)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stderr.is_empty(), "case: {line}");
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], false, "case: {line}");
        assert!(v["error"].as_str().unwrap().contains("batch line 1"));
    }

    // 4. Missing context file in batch remains a runtime error (exit 1)
    let missing_ctx = mercury(dir.path(), &cfg)
        .args(["--json", "batch"])
        .write_stdin("{\"op\":\"gen\",\"prompt\":\"hi\",\"context\":[\"does_not_exist.rs\"]}")
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&missing_ctx.stdout).unwrap();
    assert_eq!(v["ok"], false);

    assert_eq!(stub.count(), 0);
}

#[test]
fn gen_schema_draft_2020_12_defs_ref_validation_and_malformed_schema_fail_fast() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("good-account") {
            (
                200,
                reply(r#"{"kind":"pro","billing":{"plan":"annual","seats":5}}"#),
            )
        } else if prompt.contains("bad-ref") {
            (
                200,
                reply(r#"{"kind":"pro","billing":{"plan":"annual","seats":"five"}}"#),
            )
        } else {
            (200, reply(r#"{"kind":"pro"}"#))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Malformed schemas fail fast with exit code 2 without contacting the provider.
    for bad_schema in [
        r#"{"type":"not-a-type"}"#,
        r#"{"type":"object","required":"name"}"#,
        r#"{"$ref":"https://example.com/external.schema.json"}"#,
    ] {
        mercury(dir.path(), &cfg)
            .args(["gen", "--schema", bad_schema, "valid"])
            .assert()
            .code(2);
    }
    assert_eq!(
        stub.count(),
        0,
        "malformed schemas must fail before any HTTP request"
    );

    // 2. Draft 2020-12 schema with $defs, $ref, and if/then.
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {
            "billing": {
                "type": "object",
                "properties": {
                    "plan": { "enum": ["monthly", "annual"] },
                    "seats": { "type": "integer", "minimum": 1 }
                },
                "required": ["plan", "seats"],
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "kind": { "enum": ["free", "pro"] },
            "billing": { "$ref": "#/$defs/billing" }
        },
        "required": ["kind"],
        "if": { "properties": { "kind": { "const": "pro" } } },
        "then": { "required": ["billing"] }
    });
    let schema_path = dir.path().join("account.schema.json");
    std::fs::write(&schema_path, serde_json::to_string_pretty(&schema).unwrap()).unwrap();

    // Conforming JSON passes and prompt embeds the schema JSON.
    let ok_out = mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--schema",
            schema_path.to_str().unwrap(),
            "good-account",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(parsed["billing"]["seats"], 5);
    assert!(
        user_prompt(&stub.last()).contains("\"$defs\""),
        "prompt should embed schema JSON"
    );

    // Violating $ref field fails with exit 1, reports instance path, and does not write -o.
    let out_file = dir.path().join("account.json");
    let bad_ref = mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--schema",
            schema_path.to_str().unwrap(),
            "-o",
            out_file.to_str().unwrap(),
            "bad-ref account",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert!(bad_ref.stdout.is_empty());
    let stderr = String::from_utf8(bad_ref.stderr).unwrap();
    assert!(
        stderr.contains("/billing/seats"),
        "expected instance path /billing/seats, got: {stderr}"
    );
    assert!(!out_file.exists(), "invalid JSON must not be written to -o");

    // Violating conditional `if`/`then` fails with exit 1.
    let bad_cond = mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--schema",
            schema_path.to_str().unwrap(),
            "missing-billing",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert!(bad_cond.stdout.is_empty());
    let cond_stderr = String::from_utf8(bad_cond.stderr).unwrap();
    assert!(
        cond_stderr.contains("billing"),
        "expected conditional violation mentioning billing, got: {cond_stderr}"
    );
}

#[test]
fn gen_schema_http_400_downgrades_response_format_and_fails_over() {
    let dir = tempfile::tempdir().unwrap();
    let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#;

    // 1. Primary rejects json_schema with HTTP 400, accepts json_object -> succeeds on primary.
    let primary_json_obj = Stub::start(|req, _| {
        let rf_type = req
            .get("response_format")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str);
        if rf_type == Some("json_schema") {
            (
                400,
                json!({ "error": { "message": "json_schema not supported" } }),
            )
        } else {
            (200, reply(r#"{"ok":true}"#))
        }
    });
    let cfg_obj = stub_config(dir.path(), &primary_json_obj.url);
    let out = mercury(dir.path(), &cfg_obj)
        .args(["gen", "--schema", schema, "status"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        json!({"ok": true})
    );
    {
        let reqs = primary_json_obj.requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0]["response_format"]["type"], "json_schema");
        assert_eq!(reqs[1]["response_format"]["type"], "json_object");
    }

    // 2. Primary rejects all response_format with HTTP 400, accepts omitted -> succeeds on primary.
    let primary_strip = Stub::start(|req, _| {
        if req.get("response_format").is_some() {
            (
                400,
                json!({ "error": { "message": "response_format unsupported" } }),
            )
        } else {
            (200, reply(r#"{"ok":true}"#))
        }
    });
    let cfg_strip = stub_config(dir.path(), &primary_strip.url);
    mercury(dir.path(), &cfg_strip)
        .args(["gen", "--schema", schema, "status"])
        .assert()
        .success();
    {
        let reqs = primary_strip.requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[0]["response_format"]["type"], "json_schema");
        assert_eq!(reqs[1]["response_format"]["type"], "json_object");
        assert!(reqs[2].get("response_format").is_none());
    }

    // 3. Primary always returns HTTP 400 -> schema request fails over to healthy fallback.
    let primary_always_400 = Stub::start(|_, _| {
        (
            400,
            json!({ "error": { "message": "structured request rejected" } }),
        )
    });
    let fallback_ok = Stub::start(|_, _| (200, reply(r#"{"ok":true}"#)));
    let cfg_failover = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]

[providers.primary]
base_url = "{}"
model = "p-model"

[providers.backup]
base_url = "{}"
model = "b-model"
"#,
            primary_always_400.url, fallback_ok.url
        ),
    );
    let failover_out = mercury(dir.path(), &cfg_failover)
        .args(["--json", "gen", "--schema", schema, "status"])
        .assert()
        .success()
        .get_output()
        .clone();
    let env: Value = serde_json::from_slice(&failover_out.stdout).unwrap();
    assert_eq!(env["output"], r#"{"ok":true}"#);
    assert_eq!(env["meta"]["provider"], "backup");
    assert_eq!(env["meta"]["fell_back_from"], json!(["primary"]));
    assert_eq!(primary_always_400.count(), 3);
    assert_eq!(fallback_ok.count(), 1);
    assert_eq!(
        fallback_ok.last()["response_format"]["type"],
        "json_schema",
        "fallback provider should receive the original response_format"
    );

    // 4. Non-schema HTTP 400 does NOT fail over to fallback, and mentions --schema/response_format.
    let primary_400_plain =
        Stub::start(|_, _| (400, json!({ "error": { "message": "prompt too long" } })));
    let fallback_unused = Stub::start(|_, _| (200, reply("should not be used")));
    let cfg_plain = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]

[providers.primary]
base_url = "{}"
model = "p-model"

[providers.backup]
base_url = "{}"
model = "b-model"
"#,
            primary_400_plain.url, fallback_unused.url
        ),
    );
    let plain_err = mercury(dir.path(), &cfg_plain)
        .args(["gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert_eq!(primary_400_plain.count(), 1);
    assert_eq!(
        fallback_unused.count(),
        0,
        "non-schema HTTP 400 must not fail over"
    );
    let plain_stderr = String::from_utf8(plain_err.stderr).unwrap();
    assert!(plain_stderr.contains("--schema"));
    assert!(plain_stderr.contains("response_format"));

    // 5. Unrelated HTTP 400 on a --schema request fails fast on primary (1 request),
    // sends 0 requests to fallback, and prints the original error body.
    let primary_unrelated =
        Stub::start(|_, _| (400, json!({ "error": { "message": "prompt too long" } })));
    let fallback_unrelated = Stub::start(|_, _| (200, reply(r#"{"ok":true}"#)));
    let cfg_unrelated = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]

[providers.primary]
base_url = "{}"
model = "p-model"

[providers.backup]
base_url = "{}"
model = "b-model"
"#,
            primary_unrelated.url, fallback_unrelated.url
        ),
    );
    let unrelated_err = mercury(dir.path(), &cfg_unrelated)
        .args(["gen", "--schema", schema, "status"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert_eq!(
        primary_unrelated.count(),
        1,
        "unrelated HTTP 400 on --schema must not downgrade/retry"
    );
    assert_eq!(
        fallback_unrelated.count(),
        0,
        "unrelated HTTP 400 on --schema must not fail over to fallback"
    );
    let unrelated_stderr = String::from_utf8(unrelated_err.stderr).unwrap();
    assert!(
        unrelated_stderr.contains("prompt too long"),
        "expected original HTTP 400 body in stderr, got: {unrelated_stderr}"
    );

    // 6. Primary rejects json_schema with structured-output 400, then returns an unrelated 400
    // after downgrading to json_object -> stops without blind failover and preserves the detail.
    let primary_mixed = Stub::start(|req, _| {
        let rf_type = req
            .get("response_format")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str);
        if rf_type == Some("json_schema") {
            (
                400,
                json!({ "error": { "message": "json_schema not supported" } }),
            )
        } else {
            (
                400,
                json!({ "error": { "message": "unknown extra parameter: steps" } }),
            )
        }
    });
    let fallback_mixed = Stub::start(|_, _| (200, reply(r#"{"ok":true}"#)));
    let cfg_mixed = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]

[providers.primary]
base_url = "{}"
model = "p-model"

[providers.backup]
base_url = "{}"
model = "b-model"
"#,
            primary_mixed.url, fallback_mixed.url
        ),
    );
    let mixed_err = mercury(dir.path(), &cfg_mixed)
        .args(["gen", "--schema", schema, "status"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert_eq!(primary_mixed.count(), 2);
    assert_eq!(fallback_mixed.count(), 0);
    let mixed_stderr = String::from_utf8(mixed_err.stderr).unwrap();
    assert!(
        mixed_stderr.contains("unknown extra parameter: steps"),
        "expected failing response detail in stderr, got: {mixed_stderr}"
    );

    // 7. Primary signals response_format rejection via error.param with generic message -> downgrades and succeeds.
    let primary_param = Stub::start(|req, _| {
        let rf_type = req
            .get("response_format")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str);
        if rf_type == Some("json_schema") {
            (
                400,
                json!({ "error": { "message": "invalid parameter", "param": "response_format" } }),
            )
        } else {
            (200, reply(r#"{"ok":true}"#))
        }
    });
    let cfg_param = stub_config(dir.path(), &primary_param.url);
    mercury(dir.path(), &cfg_param)
        .args(["gen", "--schema", schema, "status"])
        .assert()
        .success();
    assert_eq!(primary_param.count(), 2);
}

#[test]
fn gen_schema_truncated_exits_4_without_writing_output_file() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "stub-dllm",
                "choices": [{
                    "message": { "role": "assistant", "content": r#"{"name":"Ada""# },
                    "finish_reason": "length"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
            }),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = r#"{"type":"object","properties":{"name":{"type":"string"}}}"#;
    let out_file = dir.path().join("result.json");

    // Plain mode -> exit 4, -o not created.
    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--schema",
            schema,
            "-o",
            out_file.to_str().unwrap(),
            "make user",
        ])
        .assert()
        .code(4);
    assert!(
        !out_file.exists(),
        "truncated schema output must not create -o"
    );

    // --json mode with pre-existing file -> exit 4, existing file untouched, JSON error envelope.
    std::fs::write(&out_file, "existing").unwrap();
    let json_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "gen",
            "--schema",
            schema,
            "-o",
            out_file.to_str().unwrap(),
            "make user",
        ])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let env: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(env["ok"], false);
    assert!(env["error"]
        .as_str()
        .unwrap()
        .contains("finish_reason=length"));
    assert_eq!(
        std::fs::read_to_string(&out_file).unwrap(),
        "existing",
        "truncated schema output must leave existing -o untouched"
    );
}

#[test]
fn mcp_generate_schema_buffers_progress_and_validates_against_schema() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("wrong-type") {
            (200, sse(&[r#"{"user":{"age":"#, r#""thirty"}}"#], "stop"))
        } else {
            (
                200,
                sse(
                    &["```json\n", r#"{"user":{"age":"#, "30}}", "\n```"],
                    "stop",
                ),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = json!({
        "$defs": {
            "user": {
                "type": "object",
                "properties": { "age": { "type": "integer" } },
                "required": ["age"]
            }
        },
        "type": "object",
        "properties": { "user": { "$ref": "#/$defs/user" } },
        "required": ["user"]
    });
    let call = |id: u64, prompt: &str, schema_val: &Value| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": prompt, "schema": schema_val },
                "_meta": { "progressToken": format!("tok-{id}") }
            }
        })
        .to_string()
    };
    let bad_schema = json!({"type": "not-a-valid-type"});
    let stdin = format!(
        "{}\n{}\n{}\n",
        call(1, "valid user", &schema),
        call(2, "wrong-type user", &schema),
        call(3, "malformed schema", &bad_schema),
    );
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(stdin)
        .assert()
        .success()
        .get_output()
        .clone();
    let frames: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let progress_notes: Vec<&Value> = frames
        .iter()
        .filter(|f| f["method"] == "notifications/progress")
        .collect();
    assert!(!progress_notes.is_empty());
    for note in &progress_notes {
        let msg = note["params"]["message"].as_str().unwrap();
        assert!(
            msg.contains("bytes"),
            "schema progress notifications should report byte counts, got: {msg}"
        );
        for forbidden in ["```", "user", "age", "thirty", "30", "{"] {
            assert!(
                !msg.contains(forbidden),
                "schema progress notification leaked raw model text `{forbidden}`: {msg}"
            );
        }
    }

    let r1 = frames.iter().find(|r| r["id"] == 1).unwrap();
    assert_eq!(r1["result"]["isError"], false);
    assert_eq!(
        r1["result"]["structuredContent"]["output"],
        r#"{"user":{"age":30}}"#
    );

    let r2 = frames.iter().find(|r| r["id"] == 2).unwrap();
    assert_eq!(r2["result"]["isError"], true);
    let r2_err = r2["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        r2_err.contains("/user/age"),
        "expected instance path /user/age in MCP error, got: {r2_err}"
    );

    let r3 = frames.iter().find(|r| r["id"] == 3).unwrap();
    assert!(r3.get("result").is_none(), "got: {r3}");
    assert_eq!(r3["error"]["code"], -32602, "got: {r3}");
    assert!(r3["error"]["message"]
        .as_str()
        .unwrap()
        .contains("invalid JSON schema"));

    // Only calls 1 and 2 hit the provider; malformed schema call 3 failed fast.
    assert_eq!(stub.count(), 2);
}

#[test]
fn mcp_dry_run_all_tools_zero_http_schema_valid_and_no_side_effects() {
    let dir = tempfile::tempdir().unwrap();
    let edit_path = dir.path().join("a.rs");
    let fill_path = dir.path().join("f.rs");
    let verify_marker = dir.path().join("verify_ran.txt");
    let edit_orig = "fn one() {\n    let x = 1;\n}\n";
    let fill_orig = "fn f() {\n    // MERCURY:FILL body\n}\n";
    std::fs::write(&edit_path, edit_orig).unwrap();
    std::fs::write(&fill_path, fill_orig).unwrap();

    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );
    let touch_cmd = format!("echo ran > {}", verify_marker.display());

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{
                "name":"mercury_edit",
                "arguments":{
                    "files":["a.rs"],
                    "instruction":"update one",
                    "symbol":"one",
                    "write":true,
                    "verify":touch_cmd,
                    "dry_run":true
                }
            }
        }),
        json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{
                "name":"mercury_fill",
                "arguments":{
                    "file":"f.rs",
                    "write":true,
                    "verify":touch_cmd,
                    "dry_run":true
                }
            }
        }),
        json!({
            "jsonrpc":"2.0","id":4,"method":"tools/call",
            "params":{
                "name":"mercury_generate",
                "arguments":{
                    "prompt":"hello",
                    "max_tokens":128,
                    "dry_run":true
                },
                "_meta":{"progressToken":"tok-dry-run"}
            }
        }),
        json!({
            "jsonrpc":"2.0","id":5,"method":"tools/call",
            "params":{
                "name":"mercury_batch",
                "arguments":{
                    "jobs":[
                        {"id":"e1","op":"edit","file":"a.rs","instruction":"inc","symbol":"one"},
                        {"id":"f1","op":"fill","file":"f.rs"},
                        {"id":"g1","op":"gen","prompt":"hi","max_tokens":64}
                    ],
                    "write":true,
                    "verify":touch_cmd,
                    "dry_run":true
                }
            }
        }),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(format!("{input}\n"))
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let frames: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    // No progress notifications should be emitted in dry_run mode.
    assert!(
        frames
            .iter()
            .all(|f| f.get("method").and_then(Value::as_str) != Some("notifications/progress")),
        "dry_run must not stream progress notifications: {frames:?}"
    );

    let reply_by_id = |id: i64| frames.iter().find(|r| r["id"] == id).unwrap();
    let tools = reply_by_id(1)["result"]["tools"].as_array().unwrap();
    let tool = |name: &str| tools.iter().find(|t| t["name"] == name).unwrap();

    for (id, name) in [
        (2, "mercury_edit"),
        (3, "mercury_fill"),
        (4, "mercury_generate"),
        (5, "mercury_batch"),
    ] {
        let r = reply_by_id(id);
        assert_eq!(r["result"]["isError"], false, "{name}: {r}");
        let sc = &r["result"]["structuredContent"];
        assert_eq!(sc["ok"], true, "{name}: {sc}");
        assert_eq!(sc["dry_run"], true, "{name}: {sc}");
        assert_matches_schema(sc, &tool(name)["outputSchema"], name);
    }

    assert_eq!(
        reply_by_id(2)["result"]["structuredContent"]["files"][0]["dry_run"]["lines"],
        "1:3"
    );
    assert_eq!(
        reply_by_id(3)["result"]["structuredContent"]["files"][0]["dry_run"]["line"],
        2
    );
    assert_eq!(
        reply_by_id(4)["result"]["structuredContent"]["max_completion_tokens"],
        128
    );
    assert!(
        reply_by_id(4)["result"]["structuredContent"]["cost_usd"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    let batch_results = reply_by_id(5)["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap();
    assert_eq!(batch_results.len(), 3);
    assert_eq!(batch_results[0]["dry_run"]["lines"], "1:3");
    assert_eq!(batch_results[1]["dry_run"]["line"], 2);
    assert_eq!(batch_results[2]["dry_run"]["max_completion_tokens"], 64);

    assert_eq!(stub.count(), 0);
    assert!(!verify_marker.exists());
    assert_eq!(std::fs::read_to_string(&edit_path).unwrap(), edit_orig);
    assert_eq!(std::fs::read_to_string(&fill_path).unwrap(), fill_orig);
}

#[test]
fn mcp_server_dry_run_flag_forces_dry_run_and_unpriced_schema_matches() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn a() {}\n").unwrap();
    std::fs::write(
        dir.path().join("f.rs"),
        "fn f() {\n    // MERCURY:FILL\n}\n",
    )
    .unwrap();

    // Unpriced provider -> cost_usd is null; verifies schema allows ["number", "null"].
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":"mercury_edit","arguments":{"files":["a.rs"],"instruction":"x","write":true}}
        }),
        json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{"name":"mercury_fill","arguments":{"file":"f.rs","write":true}}
        }),
        json!({
            "jsonrpc":"2.0","id":4,"method":"tools/call",
            "params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}
        }),
        json!({
            "jsonrpc":"2.0","id":5,"method":"tools/call",
            "params":{"name":"mercury_batch","arguments":{"jobs":[{"id":"g1","op":"gen","prompt":"hi"}],"write":true}}
        }),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["mcp", "--dry-run"])
        .write_stdin(format!("{input}\n"))
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let frames: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reply_by_id = |id: i64| frames.iter().find(|r| r["id"] == id).unwrap();
    let tools = reply_by_id(1)["result"]["tools"].as_array().unwrap();
    let tool = |name: &str| tools.iter().find(|t| t["name"] == name).unwrap();

    for (id, name) in [
        (2, "mercury_edit"),
        (3, "mercury_fill"),
        (4, "mercury_generate"),
        (5, "mercury_batch"),
    ] {
        let r = reply_by_id(id);
        assert_eq!(r["result"]["isError"], false, "{name}: {r}");
        let sc = &r["result"]["structuredContent"];
        assert_eq!(sc["dry_run"], true, "{name}: {sc}");
        assert_matches_schema(sc, &tool(name)["outputSchema"], name);
    }
    assert!(reply_by_id(4)["result"]["structuredContent"]["cost_usd"].is_null());
    assert_eq!(stub.count(), 0);
}

#[test]
fn mcp_edit_rejects_multi_file_lines_and_batch_honors_skip_safety_guards() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let big = (0..30)
        .map(|i| format!("let line_{i} = \"boilerplate line content\";\n"))
        .collect::<String>();
    std::fs::write(&a, &big).unwrap();
    std::fs::write(&b, "fn b() {}\n").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```\nlet line_0 = 1;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        // 1. Multi-file lines rejected before HTTP
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{
                "name":"mercury_edit",
                "arguments":{
                    "files":["a.rs","b.rs"],
                    "instruction":"edit",
                    "lines":"1:2"
                }
            }
        }),
        // 2. Batch without skip_safety_guards fails severe-truncation guard
        json!({
            "jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{
                "name":"mercury_batch",
                "arguments":{
                    "jobs":[{"id":"j1","op":"edit","file":"a.rs","instruction":"trim"}]
                }
            }
        }),
        // 3. Batch with top-level skip_safety_guards=true succeeds and writes
        json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{
                "name":"mercury_batch",
                "arguments":{
                    "jobs":[{"id":"j1","op":"edit","file":"a.rs","instruction":"trim"}],
                    "skip_safety_guards":true,
                    "write":true
                }
            }
        }),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(format!("{input}\n"))
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();

    let frames: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let reply_by_id = |id: i64| frames.iter().find(|r| r["id"] == id).unwrap();

    let r1 = reply_by_id(1);
    assert_eq!(r1["error"]["code"], -32602, "got: {r1}");
    assert!(
        r1["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--lines applies to a single file"),
        "got: {r1}"
    );

    let r2 = reply_by_id(2);
    assert_eq!(r2["result"]["isError"], true);
    assert_eq!(r2["result"]["structuredContent"]["results"][0]["ok"], false);

    let r3 = reply_by_id(3);
    assert_eq!(r3["result"]["isError"], false, "got: {r3}");
    assert_eq!(r3["result"]["structuredContent"]["results"][0]["ok"], true);
    assert_eq!(
        r3["result"]["structuredContent"]["results"][0]["written"],
        true
    );
    assert_eq!(std::fs::read_to_string(&a).unwrap(), "let line_0 = 1;\n");
    // Only calls 2 and 3 hit the stub; call 1 was rejected before any provider call.
    assert_eq!(stub.count(), 2);
}

#[test]
fn verbose_flag_and_env_emit_url_status_retry_and_preserve_json_stdout() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| {
        if n == 1 {
            (503, json!({"error": {"message": "temporary overload"}}))
        } else {
            (200, reply("hello world"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // -v with --json: stdout stays valid JSON, stderr gets verbose diagnostics.
    let out = mercury(dir.path(), &cfg)
        .args(["-v", "--json", "gen", "say hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    let parsed: Value = serde_json::from_str(&stdout).expect("stdout must remain valid JSON");
    assert_eq!(parsed["ok"], true);
    assert!(
        !stdout.contains("mercury: verbose:"),
        "stdout must never contain verbose traces: {stdout}"
    );
    assert!(
        stderr.contains(&format!(
            "mercury: verbose: POST {}/chat/completions",
            stub.url
        )),
        "stderr missing request URL: {stderr}"
    );
    assert!(
        stderr.contains("model=stub-dllm"),
        "stderr missing model: {stderr}"
    );
    assert!(
        stderr.contains("mercury: verbose: HTTP 503 from `stub`"),
        "stderr missing HTTP 503 status: {stderr}"
    );
    assert!(
        stderr.contains("mercury: verbose: retrying `stub`"),
        "stderr missing retry backoff trace: {stderr}"
    );
    assert!(
        stderr.contains("mercury: verbose: HTTP 200 from `stub`"),
        "stderr missing HTTP 200 status: {stderr}"
    );

    // MERCURY_VERBOSE=1 enables the same stderr diagnostics.
    let env_out = mercury(dir.path(), &cfg)
        .env("MERCURY_VERBOSE", "1")
        .args(["gen", "say hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    let env_stderr = String::from_utf8(env_out.stderr).unwrap();
    assert!(
        env_stderr.contains("mercury: verbose: POST"),
        "MERCURY_VERBOSE=1 should emit verbose traces: {env_stderr}"
    );

    // Default mode (no -v, no MERCURY_VERBOSE) emits zero verbose lines.
    let quiet_default = mercury(dir.path(), &cfg)
        .args(["gen", "say hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    let default_stderr = String::from_utf8(quiet_default.stderr).unwrap();
    assert!(
        !default_stderr.contains("mercury: verbose:"),
        "default mode must not emit verbose traces: {default_stderr}"
    );
}

#[test]
fn verbose_traces_fallback_cooldown_skip_and_response_format_downgrade() {
    let dir = tempfile::tempdir().unwrap();
    let primary = Stub::start(|_, _| (503, json!({"error": "primary down"})));
    let backup = Stub::start(|req, _| {
        let rf_type = req
            .get("response_format")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str);
        if rf_type == Some("json_schema") {
            (400, json!({"error": "json_schema unsupported"}))
        } else {
            (200, reply(r#"{"name":"alice"}"#))
        }
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]
[providers.primary]
base_url = "{p_url}"
model = "primary-model"
[providers.backup]
base_url = "{b_url}"
model = "backup-model"
"#,
            p_url = primary.url,
            b_url = backup.url
        ),
    );
    let schema = json!({
        "type": "object",
        "properties": { "name": { "type": "string" } },
        "required": ["name"]
    });
    let jobs = format!(
        "{}\n{}\n",
        json!({"id": "j1", "op": "gen", "prompt": "one", "schema": schema}),
        json!({"id": "j2", "op": "gen", "prompt": "two", "schema": schema}),
    );

    let out = mercury(dir.path(), &cfg)
        .args(["-v", "-j", "1", "batch"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("falling back to `backup`"),
        "expected fallback trace in stderr: {stderr}"
    );
    assert!(
        stderr.contains(
            "downgrading `response_format` from `json_schema` to `json_object` and retrying"
        ),
        "expected response_format downgrade trace in stderr: {stderr}"
    );
    assert!(
        stderr.contains("skipping provider `primary` (cooling down)"),
        "expected cooldown skip trace on second job in stderr: {stderr}"
    );
}

#[test]
fn verbose_redacts_api_key_and_prints_up_to_4096_bytes_of_error_body() {
    let dir = tempfile::tempdir().unwrap();
    let secret = "sk-super-secret-token-987654321";
    let body_msg = format!(
        "auth failed for {secret} {} MARKER_PAST_160_BYTES {secret} {} MARKER_PAST_4096_BYTES",
        "a".repeat(220),
        "b".repeat(4200),
    );
    let stub = Stub::start(move |_, _| (422, json!({"error": {"message": body_msg}})));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-dllm"
api_key_env = "STUB_API_KEY"
"#,
            stub.url
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .env("STUB_API_KEY", secret)
        .args(["-v", "--json", "gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();

    let parsed: Value = serde_json::from_str(&stdout).expect("stdout must remain valid JSON");
    assert_eq!(parsed["ok"], false);
    let json_err = parsed["error"].as_str().unwrap();
    assert!(
        !json_err.contains(secret),
        "JSON error must redact secret: {json_err}"
    );
    assert!(
        !json_err.contains("MARKER_PAST_160_BYTES"),
        "JSON error summary must remain capped at 160 chars: {json_err}"
    );

    assert!(
        stderr.contains("mercury: verbose: HTTP 422 body from `stub`:"),
        "stderr missing verbose HTTP body trace: {stderr}"
    );
    assert!(
        stderr.contains("MARKER_PAST_160_BYTES"),
        "stderr verbose body should include details past 160 chars: {stderr}"
    );
    assert!(
        stderr.contains("[REDACTED]"),
        "stderr verbose body should show [REDACTED]: {stderr}"
    );
    assert!(
        !stderr.contains(secret),
        "stderr must never leak API key: {stderr}"
    );
    assert!(
        !stderr.contains("MARKER_PAST_4096_BYTES"),
        "stderr verbose body must be capped at 4096 bytes: {stderr}"
    );
}

#[test]
fn verbose_conflicts_with_quiet_and_exits_2() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);

    mercury(dir.path(), &cfg)
        .args(["-v", "-q", "providers"])
        .assert()
        .code(2);

    mercury(dir.path(), &cfg)
        .env("MERCURY_VERBOSE", "1")
        .args(["-q", "providers"])
        .assert()
        .code(2);

    let json_out = mercury(dir.path(), &cfg)
        .args(["-v", "-q", "--json", "providers"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let parsed: Value =
        serde_json::from_slice(&json_out.stdout).expect("--json conflict error must be valid JSON");
    assert_eq!(parsed["ok"], false);
}

#[test]
fn verbose_propagates_to_doctor_and_bench() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        (
            200,
            reply("```rust\npub fn sum_pair(a: i32, b: i32) -> i32 {\n    a + b\n}\n```"),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let doctor_out = mercury(dir.path(), &cfg)
        .args(["-v", "doctor"])
        .assert()
        .success()
        .get_output()
        .clone();
    let doctor_stderr = String::from_utf8(doctor_out.stderr).unwrap();
    assert!(
        doctor_stderr.contains(&format!(
            "mercury: verbose: POST {}/chat/completions",
            stub.url
        )),
        "doctor -v should emit verbose traces: {doctor_stderr}"
    );

    let bench_out = mercury(dir.path(), &cfg)
        .args(["-v", "bench", "--runs", "1"])
        .assert()
        .success()
        .get_output()
        .clone();
    let bench_stderr = String::from_utf8(bench_out.stderr).unwrap();
    assert!(
        bench_stderr.contains(&format!(
            "mercury: verbose: POST {}/chat/completions",
            stub.url
        )),
        "bench -v should emit verbose traces: {bench_stderr}"
    );
}

#[test]
fn missing_mercury_config_fails_fast_without_falling_back_to_presets() {
    let stub = Stub::start(|_, _| (200, reply("should-not-run")));
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing-config.toml");

    for args in [&["providers"][..], &["gen", "hello"][..]] {
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(dir.path())
            .env("MERCURY_CONFIG", &missing)
            .env("MERCURY_LOCAL_URL", &stub.url)
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .args(args)
            .assert()
            .code(1)
            .stderr(predicates::str::contains("missing-config.toml"));
    }
    assert_eq!(stub.count(), 0);
}

#[test]
fn mcp_fill_supports_file_or_files_and_rejects_invalid_combinations() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    // The preview call gets its own file: MCP calls run concurrently, so a
    // preview of a.rs could otherwise race with the write to a.rs in call 2.
    let c = dir.path().join("c.rs");
    std::fs::write(&a, "fn a() {\n    // MERCURY:FILL a_body\n}\n").unwrap();
    std::fs::write(&c, "fn c() {\n    // MERCURY:FILL c_body\n}\n").unwrap();
    std::fs::write(
        &b,
        "fn b1() {\n    // MERCURY:FILL b1_body\n}\nfn b2() {\n    // MERCURY:FILL b2_body\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|body, _| {
        let prompt = user_prompt(body);
        let code = if prompt.contains("What belongs in the hole: a_body") {
            "```rs\n1\n```"
        } else if prompt.contains("What belongs in the hole: c_body") {
            "```rs\n0\n```"
        } else if prompt.contains("What belongs in the hole: b1_body") {
            "```rs\n2\n```"
        } else if prompt.contains("What belongs in the hole: b2_body") {
            "```rs\n3\n```"
        } else {
            panic!("unexpected prompt: {prompt}");
        };
        (200, reply(code))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        // 1. Single `file` still works (preview only)
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"c.rs"}}}),
        // 2. Multi-file `files` array with write=true fills all markers across both files
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"files":["a.rs","b.rs"],"write":true}}}),
        // 3. Passing both `file` and `files` returns usage error
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"a.rs","files":["b.rs"]}}}),
        // 4. Passing neither `file` nor `files` returns usage error
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_fill","arguments":{}}}),
        // 5. Passing empty `files: []` returns usage error
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"files":[]}}}),
        // 6. Passing empty `marker: ""` fails fast with -32602 before reading context_files or calling the model
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"a.rs","marker":"","context_files":["does-not-exist.rs"]}}}),
        // 7. Passing whitespace-only `marker` fails fast with -32602 before reading context_files or calling the model
        json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"files":["a.rs"],"marker":"   \t ","context_files":["does-not-exist.rs"]}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(format!("{input}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let by_id = |id: i64| replies.iter().find(|r| r["id"] == id).unwrap().clone();

    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], false);
    assert_eq!(r1["result"]["structuredContent"]["ok"], true);
    assert_eq!(
        r1["result"]["structuredContent"]["files"][0]["changed"],
        true
    );
    assert_eq!(
        r1["result"]["structuredContent"]["files"][0]["written"],
        false
    );
    assert_eq!(
        std::fs::read_to_string(&c).unwrap(),
        "fn c() {\n    // MERCURY:FILL c_body\n}\n"
    );

    let r2 = by_id(2);
    assert_eq!(r2["result"]["isError"], false);
    assert_eq!(r2["result"]["structuredContent"]["ok"], true);
    assert_eq!(
        r2["result"]["structuredContent"]["files"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(std::fs::read_to_string(&a).unwrap(), "fn a() {\n    1\n}\n");
    assert_eq!(
        std::fs::read_to_string(&b).unwrap(),
        "fn b1() {\n    2\n}\nfn b2() {\n    3\n}\n"
    );

    for (id, expected) in [
        (3, "not both"),
        (4, "missing required"),
        (5, "at least one"),
        (6, "marker cannot be empty or whitespace-only"),
        (7, "marker cannot be empty or whitespace-only"),
    ] {
        let r = by_id(id);
        assert_eq!(r["error"]["code"], -32602, "id={id} reply={r}");
        let msg = r["error"]["message"].as_str().unwrap();
        assert!(msg.contains(expected), "id={id} msg={msg}");
    }
}

#[test]
fn valid_mercury_config_trims_and_merges_project_config() {
    let stub = Stub::start(|_, _| (200, reply("merged-env")));
    let dir = tempfile::tempdir().unwrap();
    let global_cfg = dir.path().join("custom-global.toml");
    std::fs::write(
        &global_cfg,
        format!(
            r#"default = "custom"
max_cost_usd = 0.50
[providers.custom]
base_url = "{}"
model = "model-from-global"
price_in_per_mtok = 0.1
price_out_per_mtok = 0.2
"#,
            stub.url
        ),
    )
    .unwrap();
    std::fs::write(
        dir.path().join(".mercury.toml"),
        r#"[providers.custom]
model = "model-from-project"
"#,
    )
    .unwrap();

    let padded = format!("  {}  ", global_cfg.display());
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("MERCURY_CONFIG", &padded)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .args(["gen", "q"])
        .assert()
        .success()
        .stdout("merged-env\n");
    assert_eq!(stub.last()["model"], "model-from-project");
}

#[test]
fn empty_mercury_config_init_global_uses_xdg_path() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");
    let expected = xdg.join("mercury").join("config.toml");

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("MERCURY_CONFIG", "")
        .args(["init", "--global"])
        .assert()
        .success();
    assert!(
        expected.is_file(),
        "expected starter config at {}",
        expected.display()
    );

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("MERCURY_CONFIG", "   ")
        .args(["init", "--global", "--force"])
        .assert()
        .success();
    assert!(expected.is_file());
}

#[test]
fn empty_mercury_local_url_leaves_local_unconfigured_with_default_url() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");

    for blank in ["", "   "] {
        let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(dir.path())
            .env("XDG_CONFIG_HOME", &xdg)
            .env("MERCURY_LOCAL_URL", blank)
            .env_remove("MERCURY_CONFIG")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("ZENMUX_API_KEY")
            .env_remove("OPENROUTER_API_KEY")
            .args(["--json", "providers"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let v: Value = serde_json::from_slice(&out).unwrap();
        let local = v["providers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["name"] == "local")
            .unwrap();
        assert_eq!(local["ready"], false);
        assert_eq!(local["base_url"], "http://127.0.0.1:30000/v1");

        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(dir.path())
            .env("XDG_CONFIG_HOME", &xdg)
            .env("MERCURY_LOCAL_URL", blank)
            .env_remove("MERCURY_CONFIG")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("ZENMUX_API_KEY")
            .env_remove("OPENROUTER_API_KEY")
            .args(["gen", "q"])
            .assert()
            .code(1)
            .stderr(predicates::str::contains("no provider is ready"));
    }
}

#[test]
fn batch_write_single_fill_job_fills_multiple_markers_without_duplicate_target_error() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("multi.rs");
    std::fs::write(
        &f,
        "fn first() {\n    // MERCURY:FILL one\n}\nfn second() {\n    // MERCURY:FILL two\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|body, _| {
        let prompt = user_prompt(body);
        let code = if prompt.contains("What belongs in the hole: one") {
            "```rs\nfirst_impl();\n```"
        } else if prompt.contains("What belongs in the hole: two") {
            "```rs\nsecond_impl();\n```"
        } else {
            panic!("unexpected prompt: {prompt}");
        };
        (200, reply(code))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Single fill job fills both markers without triggering DuplicateTargetError.
    let single_job = r#"{"id":"f1","op":"fill","file":"multi.rs"}"#;
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--write"])
        .write_stdin(format!("{single_job}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["results"][0]["ok"], true);
    assert_eq!(body["results"][0]["written"], true);
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn first() {\n    first_impl();\n}\nfn second() {\n    second_impl();\n}\n"
    );

    // Separate jobs targeting the same file still trigger DuplicateTargetError under --write.
    std::fs::write(&f, "fn x() {\n    // MERCURY:FILL one\n}\n").unwrap();
    let dup_jobs = "{\"id\":\"f1\",\"op\":\"fill\",\"file\":\"multi.rs\"}\n{\"id\":\"f2\",\"op\":\"fill\",\"file\":\"multi.rs\"}\n";
    let dup_out = mercury(dir.path(), &cfg)
        .args(["--json", "batch", "--write"])
        .write_stdin(dup_jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let dup_body: Value = serde_json::from_slice(&dup_out.stdout).unwrap();
    assert_eq!(dup_body["ok"], false);
    assert_eq!(dup_body["results"][0]["ok"], true);
    assert_eq!(dup_body["results"][1]["ok"], false);
    assert!(dup_body["results"][1]["error"]
        .as_str()
        .unwrap()
        .contains("duplicate target path"));
}

#[test]
fn invalid_config_fields_fail_fast_at_load_time() {
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        ("max_cost_zero", "max_cost_usd = 0\n", "max_cost_usd"),
        ("max_cost_neg", "max_cost_usd = -1\n", "max_cost_usd"),
        ("max_cost_nan", "max_cost_usd = nan\n", "max_cost_usd"),
        (
            "blank_base_url",
            "[providers.zenmux]\nbase_url = \"   \"\n",
            "base_url",
        ),
        (
            "non_http_base_url",
            "[providers.custom]\nbase_url = \"ftp://example.com/v1\"\nmodel = \"m\"\n",
            "base_url",
        ),
        (
            "blank_model",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"   \"\n",
            "model",
        ),
        (
            "empty_fallback_auto",
            "default = \"auto\"\nfallback = []\n",
            "fallback",
        ),
    ];

    for (name, body, expected_field) in cases {
        let cfg_path = dir.path().join(format!("{name}.toml"));
        std::fs::write(&cfg_path, body).unwrap();
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(dir.path())
            .env_remove("MERCURY_CONFIG")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("MERCURY_LOCAL_URL")
            .args(["--config", cfg_path.to_str().unwrap(), "gen", "hello"])
            .assert()
            .code(1)
            .stderr(predicates::str::contains(expected_field));
    }
}

#[test]
fn providers_exposes_pricing_timeouts_billing_and_missing_key_env() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    let json_out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    let list = v["providers"].as_array().unwrap();
    let find = |name: &str| list.iter().find(|p| p["name"] == name).unwrap();

    let local = find("local");
    assert_eq!(local["price_in_per_mtok"], json!(0.0));
    assert_eq!(local["price_out_per_mtok"], json!(0.0));
    assert_eq!(local["request_usage_cost"], json!(false));
    assert_eq!(local["timeout_secs"], json!(300));
    assert_eq!(local["extra"], json!({}));
    assert_eq!(local["profiles"], json!([]));
    assert_eq!(local["profile_params"], json!({}));

    let zenmux = find("zenmux");
    assert_eq!(zenmux["price_in_per_mtok"], json!(0.28));
    assert_eq!(zenmux["price_out_per_mtok"], json!(2.85));
    assert_eq!(zenmux["request_usage_cost"], json!(false));
    assert_eq!(zenmux["timeout_secs"], Value::Null);
    assert_eq!(zenmux["api_key_env"], json!("ZENMUX_API_KEY"));
    assert_eq!(zenmux["extra"], json!({}));
    assert_eq!(zenmux["profile_params"], json!({}));

    let openrouter = find("openrouter");
    assert_eq!(openrouter["price_in_per_mtok"], json!(0.09));
    assert_eq!(openrouter["price_out_per_mtok"], json!(0.18));
    assert_eq!(openrouter["request_usage_cost"], json!(true));
    assert_eq!(openrouter["timeout_secs"], Value::Null);
    assert_eq!(openrouter["api_key_env"], json!("OPENROUTER_API_KEY"));

    let text_out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let text = String::from_utf8(text_out.stdout).unwrap();

    let local_line = text.lines().find(|l| l.starts_with("local")).unwrap();
    assert!(local_line.contains("not configured"), "{local_line}");
    assert!(local_line.contains("$0.00/$0.00"), "{local_line}");
    assert!(local_line.contains("timeout 300s"), "{local_line}");
    assert!(!local_line.contains("usage-cost"), "{local_line}");

    let zenmux_line = text.lines().find(|l| l.starts_with("zenmux")).unwrap();
    assert!(zenmux_line.contains("no $ZENMUX_API_KEY"), "{zenmux_line}");
    assert!(zenmux_line.contains("$0.28/$2.85"), "{zenmux_line}");
    assert!(!zenmux_line.contains("usage-cost"), "{zenmux_line}");
    assert!(!zenmux_line.contains("timeout "), "{zenmux_line}");

    let or_line = text.lines().find(|l| l.starts_with("openrouter")).unwrap();
    assert!(or_line.contains("no $OPENROUTER_API_KEY"), "{or_line}");
    assert!(or_line.contains("$0.09/$0.18"), "{or_line}");
    assert!(or_line.contains("usage-cost"), "{or_line}");

    // Setting an API key marks the provider ready and never leaks the secret value.
    let secret = "super-secret-zenmux-token-999";
    let ready_text_out = mercury(dir.path(), &cfg)
        .env("ZENMUX_API_KEY", secret)
        .env_remove("OPENROUTER_API_KEY")
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let ready_text = String::from_utf8(ready_text_out.stdout).unwrap();
    let ready_zenmux_line = ready_text
        .lines()
        .find(|l| l.starts_with("zenmux"))
        .unwrap();
    assert!(ready_zenmux_line.contains("ready"), "{ready_zenmux_line}");
    assert!(!ready_text.contains(secret));

    let ready_json_out = mercury(dir.path(), &cfg)
        .env("ZENMUX_API_KEY", secret)
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let ready_json = String::from_utf8(ready_json_out.stdout).unwrap();
    assert!(!ready_json.contains(secret));
}

#[test]
fn providers_handles_unpriced_partial_pricing_and_verbose_params() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        r#"
[providers.unpriced_custom]
base_url = "http://127.0.0.1:9001/v1"
model = "custom-model"
api_key_env = "CUSTOM_UNPRICED_KEY"
timeout_secs = 45

[providers.partial_in]
base_url = "http://127.0.0.1:9002/v1"
model = "partial-in-model"
price_in_per_mtok = 0.5

[providers.partial_out]
base_url = "http://127.0.0.1:9003/v1"
model = "partial-out-model"
price_out_per_mtok = 1.25

[providers.configured_diff]
base_url = "http://127.0.0.1:9004/v1"
model = "diff-model"
diffusion = true
price_in_per_mtok = 0.1
price_out_per_mtok = 0.2
extra = { steps = 32, threshold = 0.9 }

[providers.configured_diff.profiles.fast]
steps = 16

[providers.configured_diff.profiles.careful]
steps = 64
block_length = 8
"#,
    );

    let json_out = mercury(dir.path(), &cfg)
        .env_remove("CUSTOM_UNPRICED_KEY")
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    let list = v["providers"].as_array().unwrap();
    let find = |name: &str| list.iter().find(|p| p["name"] == name).unwrap();

    let unpriced = find("unpriced_custom");
    assert_eq!(unpriced["price_in_per_mtok"], Value::Null);
    assert_eq!(unpriced["price_out_per_mtok"], Value::Null);
    assert_eq!(unpriced["timeout_secs"], json!(45));
    assert_eq!(unpriced["extra"], json!({}));
    assert_eq!(unpriced["profiles"], json!([]));
    assert_eq!(unpriced["profile_params"], json!({}));

    let partial_in = find("partial_in");
    assert_eq!(partial_in["price_in_per_mtok"], json!(0.5));
    assert_eq!(partial_in["price_out_per_mtok"], Value::Null);

    let partial_out = find("partial_out");
    assert_eq!(partial_out["price_in_per_mtok"], Value::Null);
    assert_eq!(partial_out["price_out_per_mtok"], json!(1.25));

    let diff = find("configured_diff");
    assert_eq!(diff["profiles"], json!(["careful", "fast"]));
    assert_eq!(diff["extra"], json!({"steps": 32, "threshold": 0.9}));
    assert_eq!(
        diff["profile_params"],
        json!({
            "careful": {"block_length": 8, "steps": 64},
            "fast": {"steps": 16}
        })
    );

    // Non-verbose text output hides extra and per-profile parameter values.
    let plain_out = mercury(dir.path(), &cfg)
        .env_remove("CUSTOM_UNPRICED_KEY")
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let plain = String::from_utf8(plain_out.stdout).unwrap();
    let unpriced_line = plain
        .lines()
        .find(|l| l.starts_with("unpriced_custom"))
        .unwrap();
    assert!(
        unpriced_line.contains("no $CUSTOM_UNPRICED_KEY"),
        "{unpriced_line}"
    );
    assert!(unpriced_line.contains("unpriced"), "{unpriced_line}");
    assert!(unpriced_line.contains("timeout 45s"), "{unpriced_line}");

    let partial_in_line = plain.lines().find(|l| l.starts_with("partial_in")).unwrap();
    assert!(partial_in_line.contains("$0.50/?"), "{partial_in_line}");

    let partial_out_line = plain
        .lines()
        .find(|l| l.starts_with("partial_out"))
        .unwrap();
    assert!(partial_out_line.contains("?/$1.25"), "{partial_out_line}");

    assert!(plain.contains("profiles: careful, fast"), "{plain}");
    assert!(!plain.contains("extra:"), "{plain}");
    assert!(!plain.contains("profile fast:"), "{plain}");

    // Verbose text output prints extra and per-profile parameter maps and skips empty ones.
    for flag in ["--verbose", "-v"] {
        let verbose_out = mercury(dir.path(), &cfg)
            .env_remove("CUSTOM_UNPRICED_KEY")
            .args(["providers", flag])
            .assert()
            .success()
            .get_output()
            .clone();
        let verbose = String::from_utf8(verbose_out.stdout).unwrap();
        assert!(verbose.contains("profiles: careful, fast"), "{verbose}");
        assert!(
            verbose.contains("extra: steps=32, threshold=0.9"),
            "{verbose}"
        );
        assert!(
            verbose.contains("profile careful: block_length=8, steps=64"),
            "{verbose}"
        );
        assert!(verbose.contains("profile fast: steps=16"), "{verbose}");
        // Only configured_diff has extra fields, so empty providers skip verbose lines cleanly.
        assert_eq!(verbose.matches("extra:").count(), 1, "{verbose}");
    }
}

#[test]
fn deterministic_cli_usage_errors_exit_with_code_2_in_plain_and_json_modes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn demo() {}\n").unwrap();
    std::fs::create_dir(dir.path().join("outdir")).unwrap();
    std::fs::write(dir.path().join("blocker"), "file").unwrap();

    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let cfg = profile_config(dir.path(), &stub.url, &stub.url);

    let cases: &[(&[&str], &str)] = &[
        // 1. Unknown --provider across gen, doctor, bench
        (
            &["--provider", "nope", "gen", "hello"],
            "unknown provider `nope`",
        ),
        (&["--provider", "nope", "doctor"], "unknown provider `nope`"),
        (&["--provider", "nope", "bench"], "unknown provider `nope`"),
        // 2. Unknown --profile across gen, doctor, bench
        (
            &["--profile", "turbo", "gen", "hello"],
            "unknown profile `turbo`",
        ),
        (&["--profile", "turbo", "doctor"], "unknown profile `turbo`"),
        (&["--profile", "turbo", "bench"], "unknown profile `turbo`"),
        // 3. Invalid gen -o paths
        (&["gen", "-o", ".", "hello"], "output path has no file name"),
        (
            &["gen", "-o", "sub/", "hello"],
            "output path is a directory",
        ),
        (
            &["gen", "-o", "outdir", "hello"],
            "output path is a directory",
        ),
        (&["gen", "-o", "blocker/out.rs", "hello"], "not a directory"),
        // 4. Invalid -c context glob
        (
            &["gen", "-c", "[z-a]", "hello"],
            "invalid context glob pattern `[z-a]`",
        ),
        // 5. Malformed edit selectors (normal and --dry-run)
        (
            &["edit", "a.rs", "--lines", "bad", "-i", "x"],
            "bad line range",
        ),
        (
            &["edit", "a.rs", "--lines", "5:2", "-i", "x"],
            "bad line range",
        ),
        (
            &["edit", "a.rs", "--regex", "", "-i", "x"],
            "regex pattern cannot be empty",
        ),
        (
            &["edit", "a.rs", "--regex", "[unclosed", "-i", "x"],
            "invalid regex `[unclosed`",
        ),
        (
            &["edit", "a.rs", "--symbol", "", "-i", "x"],
            "symbol name cannot be empty",
        ),
        (
            &["edit", "a.rs", "--symbol", "   ", "-i", "x"],
            "symbol name cannot be empty",
        ),
        (
            &["--dry-run", "edit", "a.rs", "--lines", "bad", "-i", "x"],
            "bad line range",
        ),
        (
            &[
                "--dry-run",
                "edit",
                "a.rs",
                "--regex",
                "[unclosed",
                "-i",
                "x",
            ],
            "invalid regex `[unclosed`",
        ),
        (
            &["--dry-run", "edit", "a.rs", "--symbol", "   ", "-i", "x"],
            "symbol name cannot be empty",
        ),
    ];

    for (args, expected) in cases {
        let plain = mercury(dir.path(), &cfg)
            .args(*args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(
            plain.stdout.is_empty(),
            "expected empty stdout for plain `{args:?}`, got: {}",
            String::from_utf8_lossy(&plain.stdout)
        );
        let stderr = String::from_utf8(plain.stderr).unwrap();
        assert!(
            stderr.contains(expected),
            "expected `{expected}` in stderr for `{args:?}`, got: {stderr}"
        );

        let mut json_args = vec!["--json"];
        json_args.extend_from_slice(args);
        let json_out = mercury(dir.path(), &cfg)
            .args(&json_args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        let v: Value = serde_json::from_slice(&json_out.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid JSON for `{json_args:?}`: {e}; stdout={}",
                String::from_utf8_lossy(&json_out.stdout)
            )
        });
        assert_eq!(v["ok"], false, "args={json_args:?} json={v}");
        assert!(
            v.get("files").is_none(),
            "expected top-level error envelope (not RunReport) for `{json_args:?}`, got: {v}"
        );
        let err = v["error"].as_str().unwrap_or("");
        assert!(
            err.contains(expected),
            "expected `{expected}` in JSON error for `{json_args:?}`, got: {err}"
        );
    }

    // Malformed edit selector in batch JSONL also fails pre-flight with exit code 2.
    let batch_out = mercury(dir.path(), &cfg)
        .args(["--json", "batch"])
        .write_stdin(r#"{"op":"edit","file":"a.rs","instruction":"x","regex":"[unclosed"}"#)
        .assert()
        .code(2)
        .get_output()
        .clone();
    let bv: Value = serde_json::from_slice(&batch_out.stdout).unwrap();
    assert_eq!(bv["ok"], false);
    assert!(bv["error"]
        .as_str()
        .unwrap()
        .contains("invalid regex `[unclosed`"));

    assert_eq!(
        stub.count(),
        0,
        "deterministic usage errors must fail before any provider request"
    );
}

#[test]
fn batch_dry_run_skips_writing_failed_out() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("unused")));
    let cfg = stub_config(dir.path(), &stub.url);

    let input_path = dir.path().join("jobs.jsonl");
    std::fs::write(
        &input_path,
        r#"{"id":"g1","op":"gen","prompt":"hi"}
{"id":"bad","op":"gen","prompt":"hi","profile":"missing"}
"#,
    )
    .unwrap();

    // 1. Does not create a new file.
    let missing_out = dir.path().join("should-not-exist.jsonl");
    mercury(dir.path(), &cfg)
        .args([
            "--dry-run",
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            missing_out.to_str().unwrap(),
        ])
        .assert()
        .code(4);
    assert!(!missing_out.exists());

    // 2. Does not overwrite an existing file.
    let existing_out = dir.path().join("existing.jsonl");
    std::fs::write(&existing_out, "keep-me\n").unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "--dry-run",
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            existing_out.to_str().unwrap(),
        ])
        .assert()
        .code(4);
    assert_eq!(std::fs::read_to_string(&existing_out).unwrap(), "keep-me\n");
    assert_eq!(stub.count(), 0);
}

#[test]
fn batch_fail_fast_concurrent_waits_for_in_flight_job() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start_concurrent(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("slow-1") {
            std::thread::sleep(std::time::Duration::from_millis(120));
            (200, reply("slow-done"))
        } else if prompt.contains("fail-2") {
            (400, json!({"error": {"message": "boom"}}))
        } else {
            (200, reply("unexpected"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let lines = [
        r#"{"id":"j1","op":"gen","prompt":"slow-1"}"#,
        r#"{"id":"j2","op":"gen","prompt":"fail-2"}"#,
        r#"{"id":"j3","op":"gen","prompt":"queued-3"}"#,
        r#"{"id":"j4","op":"gen","prompt":"queued-4"}"#,
    ];
    let input_path = dir.path().join("concurrent.jsonl");
    std::fs::write(&input_path, format!("{}\n", lines.join("\n"))).unwrap();

    let out = mercury(dir.path(), &cfg)
        .args([
            "-j",
            "2",
            "batch",
            input_path.to_str().unwrap(),
            "--fail-fast",
        ])
        .assert()
        .code(4)
        .get_output()
        .clone();

    assert_eq!(stub.count(), 2);
    let results: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 4);
    assert_eq!(results[0]["id"], "j1");
    assert_eq!(results[0]["ok"], true);
    assert_eq!(results[0]["output"], "slow-done");
    assert_eq!(results[1]["id"], "j2");
    assert_eq!(results[1]["ok"], false);
    assert_eq!(results[2]["error"], "skipped due to --fail-fast");
    assert_eq!(results[3]["error"], "skipped due to --fail-fast");
}

#[test]
fn batch_fail_fast_stops_queued_jobs_and_combines_with_failed_out() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("job-2") {
            (400, json!({"error": {"message": "bad request"}}))
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let lines: Vec<String> = (1..=5)
        .map(|i| format!(r#"{{"id":"j{i}","op":"gen","prompt":"job-{i}"}}"#))
        .collect();
    let input_path = dir.path().join("five.jsonl");
    let failed_path = dir.path().join("failed.jsonl");
    std::fs::write(&input_path, format!("{}\n", lines.join("\n"))).unwrap();

    let out = mercury(dir.path(), &cfg)
        .args([
            "-j",
            "1",
            "--json",
            "batch",
            input_path.to_str().unwrap(),
            "--fail-fast",
            "--failed-out",
            failed_path.to_str().unwrap(),
        ])
        .assert()
        .code(4)
        .get_output()
        .clone();

    // Only jobs 1 and 2 hit the provider.
    assert_eq!(stub.count(), 2);

    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    let results = body["results"].as_array().unwrap();
    assert_eq!(results.len(), 5);
    assert_eq!(results[0]["id"], "j1");
    assert_eq!(results[0]["ok"], true);
    assert_eq!(results[1]["id"], "j2");
    assert_eq!(results[1]["ok"], false);
    for (idx, item) in results.iter().enumerate().skip(2) {
        assert_eq!(item["id"], format!("j{}", idx + 1));
        assert_eq!(item["ok"], false);
        assert_eq!(item["error"], "skipped due to --fail-fast");
    }

    // Jobs 2 through 5 are written to failed.jsonl in input order.
    let expected_failed = format!("{}\n", lines[1..].join("\n"));
    assert_eq!(
        std::fs::read_to_string(&failed_path).unwrap(),
        expected_failed
    );
}

#[test]
fn batch_failed_out_writes_replayable_failed_lines_and_clears_on_clean_run() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let fail_transient = Arc::new(AtomicBool::new(true));
    let fail_flag = fail_transient.clone();
    let stub = Stub::start(move |req, _| {
        let prompt = user_prompt(req);
        if fail_flag.load(Ordering::SeqCst) && prompt.contains("FAIL_ME") {
            (400, json!({"error": {"message": "transient error"}}))
        } else {
            (200, reply("ok-output"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let line1 = r#"{"prompt": "good-1", "id": "j1", "op": "gen"}"#;
    let line2 = r#"{"code_only": true, "prompt": "FAIL_ME-2", "id": "j2", "op": "gen"}"#;
    let line3 = r#"{"id": "j3", "op": "gen", "prompt": "good-3"}"#;
    let line4 = r#"{"prompt": "FAIL_ME-4", "op": "gen", "id": "j4"}"#;
    let input_path = dir.path().join("jobs.jsonl");
    let failed_path = dir.path().join("failed.jsonl");
    std::fs::write(
        &input_path,
        format!("  {line1}  \n\n# comment\n  {line2}\n{line3}\n{line4}\n"),
    )
    .unwrap();

    // Mixed outcome -> exit 4, writes only failed lines in exact trimmed input order.
    let out = mercury(dir.path(), &cfg)
        .args([
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            failed_path.to_str().unwrap(),
        ])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let results: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 4);
    assert_eq!(results[0]["ok"], true);
    assert_eq!(results[1]["ok"], false);
    assert_eq!(results[2]["ok"], true);
    assert_eq!(results[3]["ok"], false);

    let written = std::fs::read_to_string(&failed_path).unwrap();
    assert_eq!(written, format!("{line2}\n{line4}\n"));

    // Replay the generated failed.jsonl directly; now all succeed -> exit 0 and empty failed.jsonl.
    fail_transient.store(false, Ordering::SeqCst);
    let replay_out = mercury(dir.path(), &cfg)
        .args([
            "batch",
            failed_path.to_str().unwrap(),
            "--failed-out",
            failed_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let replay_results: Vec<Value> = String::from_utf8(replay_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replay_results.len(), 2);
    assert_eq!(replay_results[0]["id"], "j2");
    assert_eq!(replay_results[0]["ok"], true);
    assert_eq!(replay_results[1]["id"], "j4");
    assert_eq!(replay_results[1]["ok"], true);
    assert_eq!(std::fs::read_to_string(&failed_path).unwrap(), "");
}

#[test]
fn batch_verify_failure_writes_reverted_jobs_to_failed_out() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("updated content\n")));
    let cfg = stub_config(dir.path(), &stub.url);

    let a_path = dir.path().join("a.txt");
    let b_path = dir.path().join("b.txt");
    std::fs::write(&a_path, "orig a\n").unwrap();
    std::fs::write(&b_path, "orig b\n").unwrap();

    let line1 =
        json!({"id": "e1", "op": "edit", "file": "a.txt", "instruction": "update"}).to_string();
    let line2 =
        json!({"id": "e2", "op": "edit", "file": "b.txt", "instruction": "update"}).to_string();
    let input_path = dir.path().join("verify.jsonl");
    let failed_path = dir.path().join("failed.jsonl");
    std::fs::write(&input_path, format!("{line1}\n{line2}\n")).unwrap();

    mercury(dir.path(), &cfg)
        .args([
            "batch",
            input_path.to_str().unwrap(),
            "--verify",
            "exit 1",
            "--failed-out",
            failed_path.to_str().unwrap(),
        ])
        .assert()
        .code(3);

    // Files were rolled back, and both reverted jobs were written to failed.jsonl.
    assert_eq!(std::fs::read_to_string(&a_path).unwrap(), "orig a\n");
    assert_eq!(std::fs::read_to_string(&b_path).unwrap(), "orig b\n");
    assert_eq!(
        std::fs::read_to_string(&failed_path).unwrap(),
        format!("{line1}\n{line2}\n")
    );
}

#[test]
fn batch_failed_out_preflight_rejects_invalid_targets_before_calling_model() {
    let dir = tempfile::tempdir().unwrap();
    let existing_dir = dir.path().join("existing_dir");
    std::fs::create_dir(&existing_dir).unwrap();
    let regular_file = dir.path().join("blocker.txt");
    std::fs::write(&regular_file, "file").unwrap();
    let target_file = dir.path().join("a.txt");
    std::fs::write(&target_file, "original\n").unwrap();

    let input_path = dir.path().join("jobs.jsonl");
    std::fs::write(
        &input_path,
        r#"{"id":"e1","op":"edit","file":"a.txt","instruction":"update"}
"#,
    )
    .unwrap();

    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Existing directory target fails pre-flight in plain mode with exit code 2.
    let dir_out = mercury(dir.path(), &cfg)
        .args([
            "batch",
            input_path.to_str().unwrap(),
            "--write",
            "--failed-out",
            "existing_dir",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(dir_out.stdout.is_empty());
    let dir_stderr = String::from_utf8(dir_out.stderr).unwrap();
    assert!(dir_stderr.contains("directory"), "stderr: {dir_stderr}");

    // Existing directory target fails pre-flight in --json mode with valid JSON error.
    let json_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "batch",
            input_path.to_str().unwrap(),
            "--write",
            "--failed-out",
            "existing_dir",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v.get("results").is_none(), "expected error envelope: {v}");
    assert!(v["error"].as_str().unwrap().contains("directory"));

    // Trailing slash fails pre-flight even when the directory does not exist yet.
    let slash_out = mercury(dir.path(), &cfg)
        .args([
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            "missing_dir/",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let slash_stderr = String::from_utf8(slash_out.stderr).unwrap();
    assert!(slash_stderr.contains("directory"), "stderr: {slash_stderr}");
    assert!(!dir.path().join("missing_dir").exists());

    // Empty path fails at argument parsing with exit code 2.
    let empty_out = mercury(dir.path(), &cfg)
        .args(["batch", input_path.to_str().unwrap(), "--failed-out", ""])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let empty_stderr = String::from_utf8(empty_out.stderr).unwrap();
    assert!(
        empty_stderr.contains("value is required") || empty_stderr.contains("empty"),
        "stderr: {empty_stderr}"
    );

    // Missing file name (e.g. "..") fails pre-flight with exit code 2.
    let no_name_out = mercury(dir.path(), &cfg)
        .args(["batch", input_path.to_str().unwrap(), "--failed-out", ".."])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let no_name_stderr = String::from_utf8(no_name_out.stderr).unwrap();
    assert!(
        no_name_stderr.contains("no file name"),
        "stderr: {no_name_stderr}"
    );

    // Non-directory parent ancestor fails pre-flight with exit code 2.
    let parent_out = mercury(dir.path(), &cfg)
        .args([
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            "blocker.txt/nested/failed.jsonl",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let parent_stderr = String::from_utf8(parent_out.stderr).unwrap();
    assert!(
        parent_stderr.contains("not a directory"),
        "stderr: {parent_stderr}"
    );

    // Symlink pointing to a directory fails pre-flight via metadata lookup.
    #[cfg(unix)]
    {
        let link_dir = dir.path().join("dir_link");
        std::os::unix::fs::symlink(&existing_dir, &link_dir).unwrap();
        let link_out = mercury(dir.path(), &cfg)
            .args([
                "batch",
                input_path.to_str().unwrap(),
                "--failed-out",
                "dir_link",
            ])
            .assert()
            .code(2)
            .get_output()
            .clone();
        let link_stderr = String::from_utf8(link_out.stderr).unwrap();
        assert!(link_stderr.contains("directory"), "stderr: {link_stderr}");
    }

    // --dry-run validates --failed-out with exit code 2 without touching disk.
    let dry_out = mercury(dir.path(), &cfg)
        .args([
            "--dry-run",
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            "existing_dir",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(dry_out.stdout.is_empty());
    let dry_stderr = String::from_utf8(dry_out.stderr).unwrap();
    assert!(dry_stderr.contains("directory"), "stderr: {dry_stderr}");

    let dry_json = mercury(dir.path(), &cfg)
        .args([
            "--dry-run",
            "--json",
            "batch",
            input_path.to_str().unwrap(),
            "--failed-out",
            "existing_dir",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let dv: Value = serde_json::from_slice(&dry_json.stdout).unwrap();
    assert_eq!(dv["ok"], false);
    assert!(dv["error"].as_str().unwrap().contains("directory"));

    assert_eq!(std::fs::read_to_string(&target_file).unwrap(), "original\n");
    assert_eq!(
        stub.count(),
        0,
        "pre-flight --failed-out validation must fail before any HTTP call"
    );
}

#[test]
fn batch_failed_out_write_error_preserves_jsonl_output_and_verify_status() {
    let dir = tempfile::tempdir().unwrap();
    let a_path = dir.path().join("a.txt");
    std::fs::write(&a_path, "orig a\n").unwrap();

    // Target does not exist at preflight time; stub creates a directory there during execution
    // so ops::write_atomic fails after the batch job and --verify complete.
    let failed_path = dir.path().join("late_collision.jsonl");
    let failed_path_for_stub = failed_path.clone();
    let stub = Stub::start(move |_, _| {
        std::fs::create_dir_all(&failed_path_for_stub).unwrap();
        (200, reply("updated a\n"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input_path = dir.path().join("jobs.jsonl");
    std::fs::write(
        &input_path,
        r#"{"id":"e1","op":"edit","file":"a.txt","instruction":"update"}
"#,
    )
    .unwrap();

    let out = mercury(dir.path(), &cfg)
        .args([
            "batch",
            input_path.to_str().unwrap(),
            "--verify",
            "exit 0",
            "--failed-out",
            failed_path.to_str().unwrap(),
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();

    // Disk edit succeeded and complete JSONL result was printed to stdout.
    assert_eq!(std::fs::read_to_string(&a_path).unwrap(), "updated a\n");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1, "stdout: {stdout}");
    assert_eq!(lines[0]["id"], "e1");
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[0]["written"], true);

    // Stderr contains both verify status and the --failed-out write error.
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("verify passed"), "stderr: {stderr}");
    assert!(
        stderr.contains("writing --failed-out"),
        "expected --failed-out error on stderr, got: {stderr}"
    );
}

#[test]
fn batch_failed_out_write_error_emits_single_json_object_with_error() {
    let dir = tempfile::tempdir().unwrap();
    let a_path = dir.path().join("a.txt");
    std::fs::write(&a_path, "orig a\n").unwrap();

    // 1. With --verify (passing): single JSON object includes ok: false, results, verify, and error.
    let failed_path_verify = dir.path().join("late_json_verify.jsonl");
    let fp1 = failed_path_verify.clone();
    let stub = Stub::start(move |_, _| {
        let _ = std::fs::create_dir_all(&fp1);
        (200, reply("updated a\n"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input_path = dir.path().join("jobs.jsonl");
    std::fs::write(
        &input_path,
        r#"{"id":"e1","op":"edit","file":"a.txt","instruction":"update"}
"#,
    )
    .unwrap();

    let out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "batch",
            input_path.to_str().unwrap(),
            "--verify",
            "exit 0",
            "--failed-out",
            failed_path_verify.to_str().unwrap(),
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();

    let v: Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout must be a single valid JSON object: {e}; stdout={}",
            String::from_utf8_lossy(&out.stdout)
        )
    });
    assert_eq!(v["ok"], false, "json: {v}");
    assert_eq!(v["results"].as_array().unwrap().len(), 1);
    assert_eq!(v["results"][0]["id"], "e1");
    assert_eq!(v["results"][0]["ok"], true);
    assert_eq!(v["verify"]["passed"], true);
    assert!(
        v["error"]
            .as_str()
            .unwrap()
            .contains("writing --failed-out"),
        "json: {v}"
    );

    // 2. Without --verify: single JSON object omits verify and still includes ok: false, results, error.
    let failed_path_plain = dir.path().join("late_json_plain.jsonl");
    let fp2 = failed_path_plain.clone();
    let stub2 = Stub::start(move |_, _| {
        let _ = std::fs::create_dir_all(&fp2);
        (200, reply("generated"))
    });
    let cfg2 = stub_config(dir.path(), &stub2.url);
    let gen_input = dir.path().join("gen.jsonl");
    std::fs::write(&gen_input, r#"{"id":"g1","op":"gen","prompt":"hi"}"#).unwrap();

    let out2 = mercury(dir.path(), &cfg2)
        .args([
            "--json",
            "batch",
            gen_input.to_str().unwrap(),
            "--failed-out",
            failed_path_plain.to_str().unwrap(),
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();

    let v2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(v2["ok"], false, "json: {v2}");
    assert_eq!(v2["results"].as_array().unwrap().len(), 1);
    assert_eq!(v2["results"][0]["id"], "g1");
    assert_eq!(v2["results"][0]["ok"], true);
    assert!(v2.get("verify").is_none(), "json: {v2}");
    assert!(
        v2["error"]
            .as_str()
            .unwrap()
            .contains("writing --failed-out"),
        "json: {v2}"
    );
}

#[test]
fn config_path_reports_missing_active_and_explicit_override() {
    let root = tempfile::tempdir().unwrap();
    let global_path = root.path().join("global.toml");
    let project_dir = {
        let dir = root.path().join("work");
        std::fs::create_dir_all(&dir).unwrap();
        // On macOS (/var -> /private/var) or any symlinked TMPDIR, the child
        // process's std::env::current_dir() returns the canonical path. Avoid
        // canonicalize on Windows, where it adds a `\\?\` verbatim prefix that
        // std::env::current_dir() does not emit.
        #[cfg(unix)]
        {
            std::fs::canonicalize(&dir).unwrap()
        }
        #[cfg(not(unix))]
        {
            dir
        }
    };
    let project_path = project_dir.join(".mercury.toml");

    // 1. Both global and project missing -> reported with exists: false.
    let missing_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["config", "path", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&missing_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["global"]["exists"], false);
    assert_eq!(v["global"]["active"], false);
    assert_eq!(v["global"]["path"], global_path.display().to_string());
    assert_eq!(v["project"]["exists"], false);
    assert_eq!(v["project"]["active"], false);
    assert_eq!(v["project"]["path"], project_path.display().to_string());
    assert!(v.get("explicit").is_none());
    assert_eq!(v["active_sources"], json!([]));

    // 2. Both exist -> both active.
    std::fs::write(&global_path, "concurrency = 4\n").unwrap();
    std::fs::write(&project_path, "concurrency = 6\n").unwrap();
    let active_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["config", "path", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&active_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["global"]["exists"], true);
    assert_eq!(v["global"]["active"], true);
    assert_eq!(v["project"]["exists"], true);
    assert_eq!(v["project"]["active"], true);
    assert_eq!(
        v["active_sources"],
        json!([
            global_path.display().to_string(),
            project_path.display().to_string()
        ])
    );

    // 3. Explicit --config overrides global + project.
    let explicit_path = root.path().join("explicit.toml");
    std::fs::write(&explicit_path, "concurrency = 2\n").unwrap();
    let explicit_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args([
            "--config",
            explicit_path.to_str().unwrap(),
            "config",
            "path",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&explicit_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["explicit"]["exists"], true);
    assert_eq!(v["explicit"]["active"], true);
    assert_eq!(v["global"]["active"], false);
    assert_eq!(v["project"]["active"], false);
    assert_eq!(
        v["active_sources"],
        json!([explicit_path.display().to_string()])
    );

    // And `config show --json` attributes fields from --config as `explicit`.
    let show_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .env_remove("MERCURY_PROVIDER")
        .args([
            "--config",
            explicit_path.to_str().unwrap(),
            "config",
            "show",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let sv: Value = serde_json::from_slice(&show_out.stdout).unwrap();
    assert_eq!(sv["ok"], true);
    assert_eq!(sv["concurrency"], 2);
    assert_eq!(sv["setting_sources"]["concurrency"], "explicit");
    assert_eq!(sv["setting_sources"]["default"], "preset");
}

#[test]
fn config_rejects_dry_run_with_exit_code_2() {
    for args in [
        &["--dry-run", "config"][..],
        &["--dry-run", "config", "show"][..],
        &["--dry-run", "config", "path"][..],
    ] {
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(args)
            .assert()
            .code(2);
    }

    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["--dry-run", "--json", "config", "show"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["error"]
        .as_str()
        .unwrap()
        .contains("--dry-run is only supported"));
}

#[test]
fn config_show_merges_layers_attributes_sources_and_redacts_secrets() {
    let root = tempfile::tempdir().unwrap();
    let global_path = root.path().join("global.toml");
    let project_dir = root.path().join("project");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project_path = project_dir.join(".mercury.toml");

    std::fs::write(
        &global_path,
        r#"
default = "zenmux"
concurrency = 4
max_cost_usd = 2.5

[providers.zenmux]
timeout_secs = 90
"#,
    )
    .unwrap();
    std::fs::write(
        &project_path,
        r#"
concurrency = 12

[providers.custom]
base_url = "https://alice:topsecret@127.0.0.1:1/v1?api_key=querysecret"
model = "custom-model"
api_key_env = "MERCURY_TEST_SECRET_KEY"
extra = { max_tokens = 128, api_key = "extrasecret" }

[providers.custom.profiles.fast]
steps = 16
auth_token = "profilesecret"
"#,
    )
    .unwrap();

    let run = |args: &[&str]| {
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(&project_dir)
            .env("MERCURY_CONFIG", &global_path)
            .env("MERCURY_PROVIDER", "custom")
            .env("MERCURY_TEST_SECRET_KEY", "sk-do-not-leak-999")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .args(args)
            .assert()
            .success()
            .get_output()
            .clone()
    };

    // Default `mercury config` (plain text) behaves like `mercury config show`.
    let plain_out = run(&["config"]);
    let plain = String::from_utf8(plain_out.stdout).unwrap();
    assert!(plain.contains("default:       custom  [env]"), "{plain}");
    assert!(plain.contains("concurrency:   12  [project]"), "{plain}");
    assert!(
        plain.contains("max_cost_usd:  $2.5000  [global]"),
        "{plain}"
    );
    assert!(plain.contains("fallback:"), "{plain}");
    assert!(plain.contains("[preset]"), "{plain}");
    assert!(
        plain.contains("auth: $MERCURY_TEST_SECRET_KEY (set)"),
        "{plain}"
    );
    assert!(plain.contains("[REDACTED]"), "{plain}");
    for secret in [
        "sk-do-not-leak-999",
        "topsecret",
        "querysecret",
        "extrasecret",
        "profilesecret",
    ] {
        assert!(
            !plain.contains(secret),
            "plain config output leaked secret `{secret}`:\n{plain}"
        );
    }

    // `mercury config show --json` emits structured, redacted report.
    let json_out = run(&["config", "show", "--json"]);
    let raw_json = String::from_utf8(json_out.stdout).unwrap();
    for secret in [
        "sk-do-not-leak-999",
        "topsecret",
        "querysecret",
        "extrasecret",
        "profilesecret",
    ] {
        assert!(
            !raw_json.contains(secret),
            "JSON config output leaked secret `{secret}`:\n{raw_json}"
        );
    }
    let v: Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["default"], "custom");
    assert_eq!(v["concurrency"], 12);
    assert_eq!(v["max_cost_usd"], 2.5);
    assert_eq!(v["setting_sources"]["default"], "env");
    assert_eq!(v["setting_sources"]["concurrency"], "project");
    assert_eq!(v["setting_sources"]["max_cost_usd"], "global");
    assert_eq!(v["setting_sources"]["fallback"], "preset");
    assert_eq!(v["providers"]["custom"]["source"], "project");
    assert_eq!(
        v["providers"]["custom"]["api_key_env"],
        "MERCURY_TEST_SECRET_KEY"
    );
    assert_eq!(v["providers"]["custom"]["api_key_set"], true);
    assert_eq!(v["providers"]["custom"]["ready"], true);
    assert_eq!(
        v["providers"]["custom"]["base_url"],
        "https://[REDACTED]@127.0.0.1:1/v1?api_key=[REDACTED]"
    );
    assert_eq!(v["providers"]["custom"]["extra"]["max_tokens"], 128);
    assert_eq!(v["providers"]["custom"]["extra"]["api_key"], "[REDACTED]");
    assert_eq!(v["providers"]["custom"]["profiles"]["fast"]["steps"], 16);
    assert_eq!(
        v["providers"]["custom"]["profiles"]["fast"]["auth_token"],
        "[REDACTED]"
    );
    assert_eq!(
        v["providers"]["zenmux"]["field_sources"]["timeout_secs"],
        "global"
    );
    assert_eq!(
        v["providers"]["zenmux"]["field_sources"]["base_url"],
        "preset"
    );
}

#[test]
fn config_show_reports_default_logging_and_no_instructions() {
    let root = tempfile::tempdir().unwrap();
    let empty_xdg = root.path().join("xdg");
    let project_dir = root.path().join("project");
    std::fs::create_dir_all(&empty_xdg).unwrap();
    std::fs::create_dir_all(&project_dir).unwrap();

    let run = |args: &[&str]| {
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(&project_dir)
            .env("XDG_CONFIG_HOME", &empty_xdg)
            .env("XDG_STATE_HOME", &empty_xdg)
            .env_remove("MERCURY_CONFIG")
            .env_remove("MERCURY_NO_LOG")
            .env_remove("MERCURY_LOG_FILE")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .args(args)
            .assert()
            .success()
            .get_output()
            .clone()
    };

    let plain = String::from_utf8(run(&["config"]).stdout).unwrap();
    let logging_pos = plain.find("\nlogging:\n").expect("missing logging section");
    let instructions_pos = plain
        .find("\ninstructions:  none\n")
        .expect("missing instructions: none");
    let providers_pos = plain
        .find("\nproviders:\n")
        .expect("missing providers section");
    assert!(logging_pos < instructions_pos && instructions_pos < providers_pos);
    assert!(plain.contains("  enabled:     true  [preset]"), "{plain}");
    assert!(plain.contains("  content:     none  [preset]"), "{plain}");
    assert!(plain.contains("  max_chars:   512  [preset]"), "{plain}");
    assert!(plain.contains("[preset]"), "{plain}");

    let raw_json = String::from_utf8(run(&["config", "show", "--json"]).stdout).unwrap();
    let v: Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["logging"]["enabled"], true);
    assert_eq!(v["logging"]["content"], "none");
    assert_eq!(v["logging"]["max_chars"], 512);
    assert_eq!(v["logging"]["field_sources"]["enabled"], "preset");
    assert_eq!(v["logging"]["field_sources"]["path"], "preset");
    assert_eq!(v["logging"]["field_sources"]["content"], "preset");
    assert_eq!(v["logging"]["field_sources"]["max_chars"], "preset");
    assert_eq!(v["instructions"]["configured"], false);
    assert!(v["instructions"]["file"].is_null());
    assert_eq!(v["instructions"]["char_count"], 0);
    assert!(v["instructions"]["preview"].is_null());
    assert!(v["instructions"]["text"].is_null());
    assert!(v["instructions"]["source"].is_null());
}

#[test]
fn config_show_reports_logging_instructions_layers_verbose_and_env_overrides() {
    let root = tempfile::tempdir().unwrap();
    let global_dir = root.path().join("global");
    std::fs::create_dir_all(&global_dir).unwrap();
    let project_dir = {
        let dir = root.path().join("project");
        std::fs::create_dir_all(&dir).unwrap();
        // On macOS (/var -> /private/var) or any symlinked TMPDIR, the child
        // process's std::env::current_dir() returns the canonical path. Avoid
        // canonicalize on Windows, where it adds a `\\?\` verbatim prefix that
        // std::env::current_dir() does not emit.
        #[cfg(unix)]
        {
            std::fs::canonicalize(&dir).unwrap()
        }
        #[cfg(not(unix))]
        {
            dir
        }
    };

    let global_path = global_dir.join("config.toml");
    let project_path = project_dir.join(".mercury.toml");
    let project_log = root.path().join("project-requests.jsonl");
    let env_log = root.path().join("env-requests.jsonl");
    let global_rules = global_dir.join("GLOBAL_RULES.md");
    let project_rules = project_dir.join("CONVENTIONS.md");

    std::fs::write(&global_rules, "Global rule should be replaced.").unwrap();
    let long_instructions = format!(
        "Always use anyhow::Context for IO errors.\n\nKeep helpers focused and pure. {} END_SENTINEL",
        "detail ".repeat(25)
    );
    std::fs::write(&project_rules, &long_instructions).unwrap();

    std::fs::write(
        &global_path,
        r#"
instructions_file = "GLOBAL_RULES.md"
instructions = "Global inline rule."

[logging]
content = "preview"
max_chars = 1024
"#,
    )
    .unwrap();
    std::fs::write(
        &project_path,
        format!(
            r#"
instructions_file = "CONVENTIONS.md"

[logging]
path = "{}"
max_chars = 256
"#,
            project_log.display().to_string().replace('\\', "\\\\")
        ),
    )
    .unwrap();

    let base_cmd = |args: &[&str]| {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(&project_dir)
            .env("MERCURY_CONFIG", &global_path)
            .env_remove("MERCURY_NO_LOG")
            .env_remove("MERCURY_LOG_FILE")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .args(args);
        cmd
    };

    // Default plain text shows merged logging layers and truncated single-line instructions preview.
    let plain = String::from_utf8(
        base_cmd(&["config", "show"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(plain.contains("  enabled:     true  [preset]"), "{plain}");
    assert!(
        plain.contains(&format!(
            "  path:        {}  [project]",
            project_log.display()
        )),
        "{plain}"
    );
    assert!(
        plain.contains("  content:     preview  [global]"),
        "{plain}"
    );
    assert!(plain.contains("  max_chars:   256  [project]"), "{plain}");
    assert!(
        plain.contains(&format!(
            "\ninstructions:  [project]  ({} chars)\n",
            long_instructions.trim().chars().count()
        )),
        "{plain}"
    );
    assert!(
        plain.contains(&format!("  file:        {}", project_rules.display())),
        "{plain}"
    );
    assert!(
        plain.contains("  preview:     Always use anyhow::Context for IO errors. Keep helpers focused and pure."),
        "{plain}"
    );
    assert!(plain.contains('…'), "{plain}");
    assert!(
        !plain.contains("END_SENTINEL"),
        "default config show should truncate long instructions:\n{plain}"
    );
    assert!(!plain.contains("Global rule"), "{plain}");
    assert!(!plain.contains("Global inline"), "{plain}");

    // `--verbose` prints the full merged instructions text.
    let verbose_plain = String::from_utf8(
        base_cmd(&["config", "show", "--verbose"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(verbose_plain.contains("  text:\n"), "{verbose_plain}");
    assert!(
        verbose_plain.contains("    Always use anyhow::Context for IO errors."),
        "{verbose_plain}"
    );
    assert!(
        verbose_plain.contains("END_SENTINEL"),
        "verbose config show should print full instructions:\n{verbose_plain}"
    );

    // `--json` emits full structured logging and instructions objects.
    let raw_json = String::from_utf8(
        base_cmd(&["config", "show", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    let v: Value = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["logging"]["enabled"], true);
    assert_eq!(v["logging"]["path"], project_log.display().to_string());
    assert_eq!(v["logging"]["content"], "preview");
    assert_eq!(v["logging"]["max_chars"], 256);
    assert_eq!(v["logging"]["field_sources"]["enabled"], "preset");
    assert_eq!(v["logging"]["field_sources"]["path"], "project");
    assert_eq!(v["logging"]["field_sources"]["content"], "global");
    assert_eq!(v["logging"]["field_sources"]["max_chars"], "project");
    assert_eq!(v["instructions"]["configured"], true);
    assert_eq!(
        v["instructions"]["file"],
        project_rules.display().to_string()
    );
    assert_eq!(
        v["instructions"]["char_count"],
        long_instructions.trim().chars().count()
    );
    assert_eq!(v["instructions"]["text"], long_instructions.trim());
    assert!(v["instructions"]["preview"]
        .as_str()
        .unwrap()
        .ends_with('…'));
    assert_eq!(v["instructions"]["source"], "project");

    // `MERCURY_NO_LOG=1` and `MERCURY_LOG_FILE` override with `env` attribution in text and JSON.
    let env_plain = String::from_utf8(
        base_cmd(&["config", "show"])
            .env("MERCURY_NO_LOG", "1")
            .env("MERCURY_LOG_FILE", &env_log)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(
        env_plain.contains("  enabled:     false  [env]"),
        "{env_plain}"
    );
    assert!(
        env_plain.contains(&format!("  path:        {}  [env]", env_log.display())),
        "{env_plain}"
    );
    assert!(
        env_plain.contains("  content:     preview  [global]"),
        "{env_plain}"
    );
    assert!(
        env_plain.contains("  max_chars:   256  [project]"),
        "{env_plain}"
    );

    let env_json = String::from_utf8(
        base_cmd(&["config", "show", "--json"])
            .env("MERCURY_NO_LOG", "1")
            .env("MERCURY_LOG_FILE", &env_log)
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    let ev: Value = serde_json::from_str(&env_json).unwrap();
    assert_eq!(ev["logging"]["enabled"], false);
    assert_eq!(ev["logging"]["path"], env_log.display().to_string());
    assert_eq!(ev["logging"]["field_sources"]["enabled"], "env");
    assert_eq!(ev["logging"]["field_sources"]["path"], "env");
    assert_eq!(ev["logging"]["field_sources"]["content"], "global");
    assert_eq!(ev["logging"]["field_sources"]["max_chars"], "project");
}

#[test]
fn dry_run_fill_multi_marker_reports_all_lines_and_summed_estimates() {
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("multi.rs");
    let orig = "fn a() {\n    // MERCURY:FILL first\n}\nfn b() {\n    // MERCURY:FILL second\n}\nfn c() {\n    // MERCURY:FILL third\n}\n";
    std::fs::write(&f, orig).unwrap();

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = []
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );

    let plain = mercury(dir.path(), &cfg)
        .args(["fill", "--dry-run", "--write", "multi.rs"])
        .assert()
        .success()
        .get_output()
        .clone();
    let plain_str = String::from_utf8(plain.stdout).unwrap();
    assert!(plain_str.contains("(lines 2, 5, 8)"), "stdout: {plain_str}");

    let json_out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "--dry-run", "multi.rs"])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["dry_run"], true);
    assert_eq!(body["files"][0]["dry_run"]["lines"], "2, 5, 8");
    assert!(body["files"][0]["dry_run"].get("line").is_none());
    assert_eq!(
        body["files"][0]["dry_run"]["max_completion_tokens"],
        2048 * 3
    );
    assert_eq!(
        body["files"][0]["dry_run"]["messages"]
            .as_array()
            .unwrap()
            .len(),
        6
    );
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);
    assert_eq!(stub.count(), 0);
}

#[test]
fn fill_multi_file_verify_and_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let a_orig =
        "fn a1() {\n    // MERCURY:FILL alpha1\n}\nfn a2() {\n    // MERCURY:FILL alpha2\n}\n";
    let b_orig = "fn b1() {\n    // MERCURY:FILL beta1\n}\n";
    std::fs::write(&a, a_orig).unwrap();
    std::fs::write(&b, b_orig).unwrap();

    let stub = Stub::start(|body, _| {
        let prompt = user_prompt(body);
        let code = if prompt.contains("What belongs in the hole: alpha1") {
            "```rs\nprintln!(\"a1\");\n```"
        } else if prompt.contains("What belongs in the hole: alpha2") {
            "```rs\nprintln!(\"a2\");\n```"
        } else if prompt.contains("What belongs in the hole: beta1") {
            "```rs\nprintln!(\"b1\");\n```"
        } else {
            panic!("unexpected prompt: {prompt}");
        };
        (200, reply(code))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Failed verify rolls back BOTH files and exits with code 3.
    let fail = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "a.rs", "b.rs", "--verify", "exit 7"])
        .assert()
        .code(3)
        .get_output()
        .clone();
    let fail_body: Value = serde_json::from_slice(&fail.stdout).unwrap();
    assert_eq!(fail_body["ok"], false);
    assert_eq!(fail_body["verify"]["passed"], false);
    assert_eq!(fail_body["files"][0]["reverted"], true);
    assert_eq!(fail_body["files"][1]["reverted"], true);
    assert_eq!(std::fs::read_to_string(&a).unwrap(), a_orig);
    assert_eq!(std::fs::read_to_string(&b).unwrap(), b_orig);

    // Passing verify writes BOTH files with all markers filled.
    mercury(dir.path(), &cfg)
        .args(["fill", "a.rs", "b.rs", "--verify", "exit 0"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a1() {\n    println!(\"a1\");\n}\nfn a2() {\n    println!(\"a2\");\n}\n"
    );
    assert_eq!(
        std::fs::read_to_string(&b).unwrap(),
        "fn b1() {\n    println!(\"b1\");\n}\n"
    );
}

#[test]
fn fill_multi_marker_rejects_truncated_or_empty_hole_without_partial_write() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("holes.rs");
    let orig = "fn a() {\n    // MERCURY:FILL good\n}\nfn b() {\n    // MERCURY:FILL bad\n}\n";
    std::fs::write(&f, orig).unwrap();

    // 1. Truncated second hole -> exit code 4, file marked failed, untouched on disk.
    let trunc_stub = Stub::start(|body, _| {
        let prompt = user_prompt(body);
        if prompt.contains("What belongs in the hole: bad") {
            (
                200,
                json!({
                    "model": "stub-dllm",
                    "choices": [{ "message": { "role": "assistant", "content": "```rs\npartial" }, "finish_reason": "length" }],
                    "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
                }),
            )
        } else {
            (200, reply("```rs\nok();\n```"))
        }
    });
    let trunc_cfg = stub_config(dir.path(), &trunc_stub.url);
    let out = mercury(dir.path(), &trunc_cfg)
        .args(["--json", "fill", "holes.rs", "--write"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["files"][0]["ok"], false);
    assert_eq!(body["files"][0]["written"], false);
    assert!(body["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("holes.rs:5"));
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);

    // 2. Empty second hole -> exit code 1, file marked failed, untouched on disk.
    let empty_stub = Stub::start(|body, _| {
        let prompt = user_prompt(body);
        if prompt.contains("What belongs in the hole: bad") {
            (200, reply("```rs\n   \n```"))
        } else {
            (200, reply("```rs\nok();\n```"))
        }
    });
    let empty_cfg = stub_config(dir.path(), &empty_stub.url);
    let out = mercury(dir.path(), &empty_cfg)
        .args(["--json", "fill", "holes.rs", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["files"][0]["ok"], false);
    assert_eq!(body["files"][0]["written"], false);
    assert!(body["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("empty fill"));
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);
}

#[test]
fn fill_multi_marker_single_file_preserves_indents_and_trailing_newline() {
    let dir = tempfile::tempdir().unwrap();
    let f = dir.path().join("lib.rs");
    std::fs::write(
        &f,
        "fn one() -> i32 {\n    // MERCURY:FILL return one\n}\nfn two() -> i32 {\n\t// MERCURY:FILL return two\n}\nfn three() -> i32 {\n    if true {\n        // MERCURY:FILL return three\n    } else {\n        0\n    }\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|body, _| {
        let prompt = user_prompt(body);
        let code = if prompt.contains("What belongs in the hole: return one") {
            "```rs\nlet a = 1;\na\n```"
        } else if prompt.contains("What belongs in the hole: return two") {
            "```rs\n2\n```"
        } else if prompt.contains("What belongs in the hole: return three") {
            "```rs\n3\n```"
        } else {
            panic!("unexpected fill prompt: {prompt}");
        };
        (200, reply(code))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "lib.rs", "--write"])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["files"][0]["written"], true);
    assert_eq!(body["files"][0]["meta"]["usage"]["prompt_tokens"], 300);
    assert_eq!(body["files"][0]["meta"]["usage"]["completion_tokens"], 150);
    assert_eq!(body["usage"]["prompt_tokens"], 300);
    assert_eq!(body["usage"]["completion_tokens"], 150);
    assert_eq!(stub.count(), 3);

    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn one() -> i32 {\n    let a = 1;\n    a\n}\nfn two() -> i32 {\n\t2\n}\nfn three() -> i32 {\n    if true {\n        3\n    } else {\n        0\n    }\n}\n"
    );
}

#[test]
fn help_groups_global_options_and_hides_rejected_flags() {
    let top_help = String::from_utf8(
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .arg("--help")
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    let opts_idx = top_help
        .find("\nOptions:\n")
        .expect("top-level help missing Options:");
    let global_idx = top_help
        .find("\nGlobal Options:\n")
        .expect("top-level help missing Global Options:");
    assert!(opts_idx < global_idx);
    assert!(top_help[global_idx..].contains("--provider"));
    assert!(top_help[global_idx..].contains("--dry-run"));
    assert!(top_help[global_idx..].contains("--json"));

    let edit_help = String::from_utf8(
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(["edit", "--help"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    let edit_opts_idx = edit_help
        .find("\nOptions:\n")
        .expect("edit help missing Options:");
    let edit_global_idx = edit_help
        .find("\nGlobal Options:\n")
        .expect("edit help missing Global Options:");
    assert!(edit_opts_idx < edit_global_idx);
    assert!(edit_help[edit_opts_idx..edit_global_idx].contains("--instruction"));
    assert!(!edit_help[edit_opts_idx..edit_global_idx].contains("--provider"));
    assert!(edit_help[edit_global_idx..].contains("--provider"));
    assert!(edit_help[edit_global_idx..].contains("--dry-run"));

    let init_help = String::from_utf8(
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(["init", "--help"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(init_help.contains("\nOptions:\n"));
    assert!(init_help.contains("\nGlobal Options:\n"));
    let global_line = init_help
        .lines()
        .find(|l| l.contains("--global"))
        .expect("init --help missing --global");
    assert!(
        global_line.trim().len() > "--global".len(),
        "expected description for --global, got: {global_line}"
    );
    let force_line = init_help
        .lines()
        .find(|l| l.contains("--force"))
        .expect("init --help missing --force");
    assert!(
        force_line.trim().len() > "--force".len(),
        "expected description for --force, got: {force_line}"
    );

    let help_expectations: &[(&[&str], bool, bool)] = &[
        (&["gen"], true, true),
        (&["edit"], true, true),
        (&["fill"], true, true),
        (&["batch"], true, true),
        (&["mcp"], true, false),
        (&["init"], true, true),
        (&["providers"], false, true),
        (&["doctor"], false, true),
        (&["bench"], false, true),
        (&["config"], false, true),
        (&["config", "show"], false, true),
        (&["config", "path"], false, true),
        (&["logs"], false, true),
        (&["logs", "path"], false, true),
        (&["logs", "clear"], false, true),
        (&["completions"], false, false),
    ];

    for &(cmd_path, expect_dry_run, expect_json) in help_expectations {
        let mut args = cmd_path.to_vec();
        args.push("--help");
        let help = String::from_utf8(
            assert_cmd::cargo::cargo_bin_cmd!("mercury")
                .args(&args)
                .assert()
                .success()
                .get_output()
                .stdout
                .clone(),
        )
        .unwrap();
        let flags = parse_help_long_flags(&help);
        let label = cmd_path.join(" ");
        assert_eq!(
            flags.contains(&"--dry-run".to_string()),
            expect_dry_run,
            "`mercury {label} --help` --dry-run visibility mismatch, got flags: {flags:?}"
        );
        assert_eq!(
            flags.contains(&"--json".to_string()),
            expect_json,
            "`mercury {label} --help` --json visibility mismatch, got flags: {flags:?}"
        );
    }

    let gen_help = String::from_utf8(
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(["gen", "--help"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    let stream_idx = gen_help
        .find("--stream")
        .expect("gen --help missing --stream");
    let stream_section = &gen_help[stream_idx..];
    assert!(
        stream_section.contains("--dry-run"),
        "`mercury gen --help` --stream help text should list --dry-run, got:\n{stream_section}"
    );

    // Explicit rejected invocations still exit with code 2.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["bench", "--dry-run"])
        .assert()
        .code(2);
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["completions", "bash", "--json"])
        .assert()
        .code(2);
}

#[test]
fn init_honors_config_path_rejects_global_conflict_and_respects_quiet() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");
    let custom = dir.path().join("nested").join("dir").join("custom.toml");

    let run = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("XDG_CONFIG_HOME", &xdg)
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // --config writes starter config to the specified path, creating missing parent dirs.
    let out = run()
        .args(["init", "--config"])
        .arg(&custom)
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.starts_with(&format!("wrote {}\n", custom.display())),
        "expected wrote custom path, got: {stdout}"
    );
    assert!(stdout.contains("Next steps:"));
    assert!(stdout.contains("mercury doctor"));
    assert_eq!(
        std::fs::read_to_string(&custom).unwrap(),
        mercury::config::STARTER_CONFIG
    );
    assert!(
        !dir.path().join(".mercury.toml").exists(),
        "init --config should not write ./.mercury.toml"
    );

    // Without --force, existing --config target fails with exit code 1.
    run()
        .args(["init", "--config"])
        .arg(&custom)
        .assert()
        .code(1);

    // --force with --quiet overwrites and suppresses next-steps guidance.
    run()
        .args(["init", "--force", "--quiet", "--config"])
        .arg(&custom)
        .assert()
        .success()
        .stdout(format!("wrote {}\n", custom.display()));

    // --config with --json emits the JSON envelope and writes to the custom path.
    let json_custom = dir.path().join("more").join("json.toml");
    let json_out = run()
        .args(["--config"])
        .arg(&json_custom)
        .args(["init", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["path"], json_custom.display().to_string());
    assert_eq!(
        std::fs::read_to_string(&json_custom).unwrap(),
        mercury::config::STARTER_CONFIG
    );

    // Combining --config and --global fails with exit code 2 in plain and --json modes without writing files.
    let conflict = dir.path().join("should-not-exist.toml");
    let plain_err = run()
        .args(["init", "--global", "--config"])
        .arg(&conflict)
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(plain_err.stdout.is_empty());
    let plain_stderr = String::from_utf8(plain_err.stderr).unwrap();
    assert!(plain_stderr.contains("--config") && plain_stderr.contains("--global"));

    let json_err = run()
        .args(["init", "--global", "--json", "--config"])
        .arg(&conflict)
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(json_err.stderr.is_empty());
    let err_v: Value = serde_json::from_slice(&json_err.stdout).unwrap();
    assert_eq!(err_v["ok"], false);
    assert!(err_v["error"]
        .as_str()
        .unwrap()
        .contains("init cannot combine --config with --global"));
    assert!(!conflict.exists());
    assert!(!xdg.join("mercury").join("config.toml").exists());
}

#[test]
fn cli_context_filter_diagnostics_and_include_ignored_flag() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(root.join(".gitignore"), "ignored_ctx/**\n").unwrap();
    std::fs::create_dir_all(root.join("ignored_ctx")).unwrap();
    std::fs::write(
        root.join("ignored_ctx/spec.rs"),
        "pub const SPEC: &str = \"IGNORED_SPEC\";\n",
    )
    .unwrap();

    std::fs::create_dir_all(root.join("hidden_ctx")).unwrap();
    std::fs::write(root.join("hidden_ctx/.env"), "HIDDEN_SECRET=42\n").unwrap();

    std::fs::write(root.join("edit_me.rs"), "fn a() {}\n").unwrap();
    std::fs::write(
        root.join("fill_me.rs"),
        "fn b() {\n    // MERCURY:FILL body\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("fn a()") {
            (200, reply("```rust\nfn a() { let _ = 1; }\n```"))
        } else if p.contains("fn b()") {
            (200, reply("```rust\n    let _ = 2;\n```"))
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = stub_config(root, &stub.url);

    // 1. Without --include-ignored, gitignored and hidden context dirs fail fast with diagnostics.
    let err_ignored = mercury(root, &cfg)
        .args(["gen", "-c", "ignored_ctx", "use spec"])
        .assert()
        .failure()
        .get_output()
        .clone();
    let stderr_ignored = String::from_utf8_lossy(&err_ignored.stderr);
    assert!(stderr_ignored.contains(".gitignore"));
    assert!(stderr_ignored.contains("--include-ignored"));

    let err_hidden = mercury(root, &cfg)
        .args(["gen", "-c", "hidden_ctx", "use env"])
        .assert()
        .failure()
        .get_output()
        .clone();
    let stderr_hidden = String::from_utf8_lossy(&err_hidden.stderr);
    assert!(stderr_hidden.contains("hidden dotfiles"));
    assert!(stderr_hidden.contains("--include-ignored"));
    assert_eq!(stub.count(), 0);

    // 2. With --include-ignored, gen, edit, and fill all include ignored and hidden context.
    mercury(root, &cfg)
        .args([
            "gen",
            "-c",
            "ignored_ctx",
            "-c",
            "hidden_ctx",
            "--include-ignored",
            "use both",
        ])
        .assert()
        .success();
    let gen_prompt = user_prompt(&stub.last());
    assert!(gen_prompt.contains("IGNORED_SPEC"));
    assert!(gen_prompt.contains("HIDDEN_SECRET=42"));

    mercury(root, &cfg)
        .args([
            "edit",
            "edit_me.rs",
            "-i",
            "update a",
            "-c",
            "ignored_ctx",
            "--include-ignored",
        ])
        .assert()
        .success();
    assert!(user_prompt(&stub.last()).contains("IGNORED_SPEC"));

    mercury(root, &cfg)
        .args([
            "fill",
            "fill_me.rs",
            "-c",
            "hidden_ctx/*",
            "--include-ignored",
        ])
        .assert()
        .success();
    assert!(user_prompt(&stub.last()).contains("HIDDEN_SECRET=42"));
}

#[test]
fn mcp_and_batch_support_include_ignored_context_option() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(root.join(".gitignore"), "ignored_ctx/**\n").unwrap();
    std::fs::create_dir_all(root.join("ignored_ctx")).unwrap();
    std::fs::write(root.join("ignored_ctx/ref.txt"), "IGNORED_REF_CONTENT\n").unwrap();

    std::fs::create_dir_all(root.join("hidden_ctx")).unwrap();
    std::fs::write(root.join("hidden_ctx/.cfg"), "HIDDEN_CFG_CONTENT\n").unwrap();

    std::fs::write(root.join("edit_me.rs"), "fn a() {}\n").unwrap();
    std::fs::write(
        root.join("fill_me.rs"),
        "fn b() {\n    // MERCURY:FILL body\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("fn a()") {
            (200, reply("```rust\nfn a() { let _ = 1; }\n```"))
        } else if p.contains("fn b()") {
            (200, reply("```rust\n    let _ = 2;\n```"))
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = stub_config(root, &stub.url);

    // 1. MCP: default omits ignored/hidden with diagnostics; include_ignored: true succeeds across all 3 tools.
    let mcp_input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"fail ignored","context_files":["ignored_ctx"]}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"ok ignored","context_files":["ignored_ctx"],"include_ignored":true}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["edit_me.rs"],"instruction":"update a","context_files":["ignored_ctx"],"include_ignored":true}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"fill_me.rs","context_files":["hidden_ctx"],"include_ignored":true}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(root, &cfg)
        .args(["-j", "1", "mcp"])
        .write_stdin(mcp_input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let r1 = replies.iter().find(|r| r["id"] == 1).unwrap();
    assert_eq!(r1["result"]["isError"], true);
    let r1_text = r1["result"]["content"][0]["text"].as_str().unwrap();
    assert!(r1_text.contains(".gitignore"));
    assert!(r1_text.contains("--include-ignored"));

    for id in [2, 3, 4] {
        let r = replies.iter().find(|r| r["id"] == id).unwrap();
        assert_eq!(
            r["result"]["isError"], false,
            "expected MCP call {id} to succeed: {r}"
        );
    }
    {
        let reqs = stub.requests.lock().unwrap();
        let prompts: Vec<String> = reqs.iter().map(user_prompt).collect();
        assert!(prompts
            .iter()
            .any(|p| p.contains("ok ignored") && p.contains("IGNORED_REF_CONTENT")));
        assert!(prompts
            .iter()
            .any(|p| p.contains("fn a()") && p.contains("IGNORED_REF_CONTENT")));
        assert!(prompts
            .iter()
            .any(|p| p.contains("fn b()") && p.contains("HIDDEN_CFG_CONTENT")));
    }

    // 2. Batch: edit, fill, and gen jobs honor include_ignored: true.
    let batch_jobs = [
        json!({"id":"g","op":"gen","prompt":"batch gen","context":["ignored_ctx"],"include_ignored":true}),
        json!({"id":"e","op":"edit","file":"edit_me.rs","instruction":"update a","context":["ignored_ctx"],"include_ignored":true}),
        json!({"id":"f","op":"fill","file":"fill_me.rs","context":["hidden_ctx"],"include_ignored":true}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let batch_out = mercury(root, &cfg)
        .args(["--json", "batch"])
        .write_stdin(batch_jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&batch_out.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    let results = parsed["results"].as_array().unwrap();
    assert_eq!(results.len(), 3);
    assert!(results.iter().all(|r| r["ok"] == true));

    // Batch file job without include_ignored reports filter diagnostic in job error.
    let batch_fail = json!({"id":"fail_e","op":"edit","file":"edit_me.rs","instruction":"update a","context":["hidden_ctx"]}).to_string();
    let fail_out = mercury(root, &cfg)
        .args(["--json", "batch"])
        .write_stdin(batch_fail)
        .assert()
        .failure()
        .get_output()
        .clone();
    let fail_parsed: Value = serde_json::from_slice(&fail_out.stdout).unwrap();
    let err_str = fail_parsed["results"][0]["error"].as_str().unwrap_or("");
    assert!(err_str.contains("hidden dotfiles"), "got: {err_str}");
    assert!(err_str.contains("--include-ignored"), "got: {err_str}");
}

#[test]
fn init_mcp_codex_merges_idempotently_and_honors_dry_run_force_and_json() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let codex_cfg = home.join(".codex").join("config.toml");
    std::fs::create_dir_all(codex_cfg.parent().unwrap()).unwrap();
    let initial = r#"model = "gpt-5"

[mcp_servers.other]
command = "/usr/bin/other"
args = ["serve"]
"#;
    std::fs::write(&codex_cfg, initial).unwrap();

    let secret = "sk-super-secret-zenmux-token";
    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("ZENMUX_API_KEY", secret)
            .env("MERCURY_LOCAL_URL", "http://127.0.0.1:30000/v1")
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // 1. --dry-run previews target path and redacted diff without touching disk or leaking secrets.
    let dry_out = make_cmd()
        .args(["init", "--mcp", "codex", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_stdout = String::from_utf8(dry_out.stdout).unwrap();
    assert!(dry_stdout.contains(&codex_cfg.display().to_string()));
    assert!(dry_stdout.contains("ZENMUX_API_KEY"));
    assert!(dry_stdout.contains("MERCURY_LOCAL_URL"));
    assert!(
        !dry_stdout.contains(secret),
        "dry-run leaked secret to stdout: {dry_stdout}"
    );
    assert_eq!(std::fs::read_to_string(&codex_cfg).unwrap(), initial);

    // 2. --dry-run --json emits structured report without leaking secrets or touching disk.
    let dry_json_out = make_cmd()
        .args(["init", "--mcp", "codex", "--dry-run", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_json_text = String::from_utf8(dry_json_out.stdout).unwrap();
    assert!(!dry_json_text.contains(secret));
    let dry_json: Value = serde_json::from_str(&dry_json_text).unwrap();
    assert_eq!(dry_json["ok"], true);
    assert_eq!(dry_json["host"], "codex");
    assert_eq!(dry_json["path"], codex_cfg.display().to_string());
    assert!(Path::new(dry_json["command"].as_str().unwrap()).is_absolute());
    assert_eq!(
        dry_json["env_keys"],
        json!(["MERCURY_LOCAL_URL", "ZENMUX_API_KEY"])
    );
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["changed"], true);
    assert_eq!(dry_json["written"], false);
    assert_eq!(std::fs::read_to_string(&codex_cfg).unwrap(), initial);

    // 3. Apply for real: preserves unrelated settings & other servers, writes absolute binary path.
    let apply_out = make_cmd()
        .args(["init", "--mcp", "codex", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let apply_text = String::from_utf8(apply_out.stdout).unwrap();
    assert!(!apply_text.contains(secret));
    let apply_json: Value = serde_json::from_str(&apply_text).unwrap();
    assert_eq!(apply_json["ok"], true);
    assert_eq!(apply_json["dry_run"], false);
    assert_eq!(apply_json["written"], true);

    let parsed: toml::Table =
        toml::from_str(&std::fs::read_to_string(&codex_cfg).unwrap()).unwrap();
    assert_eq!(parsed["model"].as_str(), Some("gpt-5"));
    assert_eq!(
        parsed["mcp_servers"]["other"]["command"].as_str(),
        Some("/usr/bin/other")
    );
    let written_cmd = parsed["mcp_servers"]["mercury"]["command"]
        .as_str()
        .unwrap();
    assert!(Path::new(written_cmd).is_absolute());
    assert_eq!(
        parsed["mcp_servers"]["mercury"]["args"],
        toml::Value::Array(vec![toml::Value::String("mcp".into())])
    );
    assert_eq!(
        parsed["mcp_servers"]["mercury"]["env"]["ZENMUX_API_KEY"].as_str(),
        Some(secret)
    );
    assert_eq!(
        parsed["mcp_servers"]["mercury"]["env"]["MERCURY_LOCAL_URL"].as_str(),
        Some("http://127.0.0.1:30000/v1")
    );

    // 4. Re-running identically is idempotent without --force.
    let rerun_out = make_cmd()
        .args(["init", "--mcp", "codex", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let rerun_json: Value = serde_json::from_slice(&rerun_out.stdout).unwrap();
    assert_eq!(rerun_json["ok"], true);
    assert_eq!(rerun_json["changed"], false);
    assert_eq!(rerun_json["written"], false);

    // 5. Conflicting mercury entry refuses overwrite without --force.
    let mut conflict_cmd = make_cmd();
    conflict_cmd.env("ZENMUX_API_KEY", "sk-different-secret");
    let conflict_out = conflict_cmd
        .args(["init", "--mcp", "codex", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let conflict_json: Value = serde_json::from_slice(&conflict_out.stdout).unwrap();
    assert_eq!(conflict_json["ok"], false);
    assert!(conflict_json["error"].as_str().unwrap().contains("--force"));

    // 6. With --force, differing mercury entry is updated cleanly.
    let mut force_cmd = make_cmd();
    force_cmd.env("ZENMUX_API_KEY", "sk-different-secret");
    force_cmd
        .args(["init", "--mcp", "codex", "--force"])
        .assert()
        .success();
    let updated: toml::Table =
        toml::from_str(&std::fs::read_to_string(&codex_cfg).unwrap()).unwrap();
    assert_eq!(
        updated["mcp_servers"]["mercury"]["env"]["ZENMUX_API_KEY"].as_str(),
        Some("sk-different-secret")
    );
}

#[test]
fn init_mcp_cursor_and_claude_support_project_and_global_configs() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    // Seed existing project .cursor/mcp.json with another server.
    let cursor_local = dir.path().join(".cursor").join("mcp.json");
    std::fs::create_dir_all(cursor_local.parent().unwrap()).unwrap();
    std::fs::write(
        &cursor_local,
        r#"{"mcpServers":{"existing":{"command":"foo","args":["bar"]}}}"#,
    )
    .unwrap();

    // Seed existing global ~/.claude.json with unrelated top-level keys.
    let claude_global = home.join(".claude.json");
    std::fs::write(
        &claude_global,
        r#"{"numStartups":42,"mcpServers":{"other":{"command":"baz","args":[]}}}"#,
    )
    .unwrap();

    let secret = "or-secret-key-999";
    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("OPENROUTER_API_KEY", secret)
            .env_remove("ZENMUX_API_KEY")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // 1. Cursor project-local (.cursor/mcp.json)
    let cursor_out = make_cmd()
        .args(["init", "--mcp", "cursor", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cursor_text = String::from_utf8(cursor_out.stdout).unwrap();
    assert!(!cursor_text.contains(secret));
    let cursor_json: Value = serde_json::from_str(&cursor_text).unwrap();
    assert_eq!(cursor_json["ok"], true);
    assert_eq!(cursor_json["host"], "cursor");
    assert_eq!(cursor_json["env_keys"], json!(["OPENROUTER_API_KEY"]));
    assert_eq!(cursor_json["dry_run"], false);

    let cursor_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&cursor_local).unwrap()).unwrap();
    assert_eq!(cursor_file["mcpServers"]["existing"]["command"], "foo");
    assert!(Path::new(
        cursor_file["mcpServers"]["mercury"]["command"]
            .as_str()
            .unwrap()
    )
    .is_absolute());
    assert_eq!(cursor_file["mcpServers"]["mercury"]["args"], json!(["mcp"]));
    // Project-local files are often committed: the key is referenced, not stored.
    assert_eq!(
        cursor_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        "${env:OPENROUTER_API_KEY}"
    );
    assert!(!std::fs::read_to_string(&cursor_local)
        .unwrap()
        .contains(secret));

    // 2. Cursor global (~/.cursor/mcp.json) keeps the value in the user-wide file.
    let cursor_global = home.join(".cursor").join("mcp.json");
    make_cmd()
        .args(["init", "--mcp", "cursor", "--global"])
        .assert()
        .success();
    assert!(cursor_global.is_file());
    let cursor_global_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&cursor_global).unwrap()).unwrap();
    assert_eq!(
        cursor_global_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        secret
    );

    // 3. Claude project-local (.mcp.json) with --dry-run does not create file.
    let claude_local = dir.path().join(".mcp.json");
    let claude_dry = make_cmd()
        .args(["init", "--mcp", "claude", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8_lossy(&claude_dry.stdout).contains(secret));
    assert!(!claude_local.exists());

    // Create .mcp.json for real.
    make_cmd()
        .args(["init", "--mcp", "claude"])
        .assert()
        .success();
    let claude_local_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&claude_local).unwrap()).unwrap();
    assert_eq!(
        claude_local_file["mcpServers"]["mercury"]["args"],
        json!(["mcp"])
    );
    assert_eq!(
        claude_local_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        "${OPENROUTER_API_KEY}"
    );
    assert!(!std::fs::read_to_string(&claude_local)
        .unwrap()
        .contains(secret));

    // 4. Claude global (~/.claude.json) preserves unrelated top-level keys and other servers.
    let claude_global_out = make_cmd()
        .args(["init", "--mcp", "claude", "--global", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let claude_global_json: Value = serde_json::from_slice(&claude_global_out.stdout).unwrap();
    assert_eq!(claude_global_json["ok"], true);
    assert_eq!(claude_global_json["host"], "claude");
    assert_eq!(
        claude_global_json["path"],
        claude_global.display().to_string()
    );

    let claude_global_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&claude_global).unwrap()).unwrap();
    assert_eq!(claude_global_file["numStartups"], 42);
    assert_eq!(claude_global_file["mcpServers"]["other"]["command"], "baz");
    assert_eq!(
        claude_global_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        secret
    );
}

#[test]
fn init_mcp_vscode_windsurf_gemini_and_zed_configs() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let xdg_config = dir.path().join("xdg-config");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&xdg_config).unwrap();

    // Seed existing project .vscode/mcp.json with another server.
    let vscode_local = dir.path().join(".vscode").join("mcp.json");
    std::fs::create_dir_all(vscode_local.parent().unwrap()).unwrap();
    std::fs::write(
        &vscode_local,
        r#"{"servers":{"existing":{"command":"foo","args":["bar"]}}}"#,
    )
    .unwrap();

    // Seed existing project .gemini/settings.json and .zed/settings.json with unrelated keys.
    let gemini_local = dir.path().join(".gemini").join("settings.json");
    std::fs::create_dir_all(gemini_local.parent().unwrap()).unwrap();
    std::fs::write(&gemini_local, r#"{"theme":"dark"}"#).unwrap();

    let zed_local = dir.path().join(".zed").join("settings.json");
    std::fs::create_dir_all(zed_local.parent().unwrap()).unwrap();
    std::fs::write(&zed_local, r#"{"tab_size":4}"#).unwrap();

    let secret = "or-secret-key-4242";
    let local_url = "http://127.0.0.1:30000/v1";
    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("XDG_CONFIG_HOME", &xdg_config)
            .env("OPENROUTER_API_KEY", secret)
            .env("MERCURY_LOCAL_URL", local_url)
            .env_remove("ZENMUX_API_KEY")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // 1. VS Code rejects --global as a usage error (exit code 2).
    let vscode_global_err = make_cmd()
        .args(["init", "--mcp", "vscode", "--global"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(String::from_utf8_lossy(&vscode_global_err.stderr).contains("--global"));

    // VS Code --dry-run does not modify .vscode/mcp.json and does not leak secret.
    let vscode_before = std::fs::read_to_string(&vscode_local).unwrap();
    let vscode_dry = make_cmd()
        .args(["init", "--mcp", "vscode", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8_lossy(&vscode_dry.stdout).contains(secret));
    assert_eq!(
        std::fs::read_to_string(&vscode_local).unwrap(),
        vscode_before
    );

    // VS Code real write uses "servers" root key and ${env:NAME} secret reference.
    let vscode_out = make_cmd()
        .args(["init", "--mcp", "vscode", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let vscode_text = String::from_utf8(vscode_out.stdout).unwrap();
    assert!(!vscode_text.contains(secret));
    let vscode_json: Value = serde_json::from_str(&vscode_text).unwrap();
    assert_eq!(vscode_json["ok"], true);
    assert_eq!(vscode_json["host"], "vscode");
    assert_eq!(vscode_json["changed"], true);
    assert_eq!(vscode_json["written"], true);

    let vscode_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&vscode_local).unwrap()).unwrap();
    assert_eq!(vscode_file["servers"]["existing"]["command"], "foo");
    assert_eq!(vscode_file["servers"]["mercury"]["args"], json!(["mcp"]));
    assert_eq!(
        vscode_file["servers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        "${env:OPENROUTER_API_KEY}"
    );
    assert_eq!(
        vscode_file["servers"]["mercury"]["env"]["MERCURY_LOCAL_URL"],
        local_url
    );
    assert!(!std::fs::read_to_string(&vscode_local)
        .unwrap()
        .contains(secret));

    // VS Code idempotent rerun.
    let vscode_rerun: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "vscode", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(vscode_rerun["changed"], false);
    assert_eq!(vscode_rerun["written"], false);

    // 2. Windsurf writes user-scoped ~/.codeium/windsurf/mcp_config.json with literal secret.
    let windsurf_cfg = home
        .join(".codeium")
        .join("windsurf")
        .join("mcp_config.json");
    let windsurf_dry = make_cmd()
        .args(["init", "--mcp", "windsurf", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8_lossy(&windsurf_dry.stdout).contains(secret));
    assert!(!windsurf_cfg.exists());

    let windsurf_out = make_cmd()
        .args(["init", "--mcp", "windsurf", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let windsurf_text = String::from_utf8(windsurf_out.stdout).unwrap();
    assert!(!windsurf_text.contains(secret));
    let windsurf_json: Value = serde_json::from_str(&windsurf_text).unwrap();
    assert_eq!(windsurf_json["ok"], true);
    assert_eq!(windsurf_json["host"], "windsurf");
    assert_eq!(windsurf_json["path"], windsurf_cfg.display().to_string());
    assert_eq!(windsurf_json["changed"], true);
    assert_eq!(windsurf_json["written"], true);

    let windsurf_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&windsurf_cfg).unwrap()).unwrap();
    assert_eq!(
        windsurf_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        secret
    );

    let windsurf_rerun: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "windsurf", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(windsurf_rerun["changed"], false);
    assert_eq!(windsurf_rerun["written"], false);

    // 3. Gemini CLI project-local (.gemini/settings.json) uses ${NAME} and preserves unrelated keys.
    let gemini_dry = make_cmd()
        .args(["init", "--mcp", "gemini", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8_lossy(&gemini_dry.stdout).contains(secret));

    let gemini_out: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "gemini", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(gemini_out["ok"], true);
    assert_eq!(gemini_out["host"], "gemini");
    assert_eq!(gemini_out["changed"], true);
    assert_eq!(gemini_out["written"], true);

    let gemini_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&gemini_local).unwrap()).unwrap();
    assert_eq!(gemini_file["theme"], "dark");
    assert_eq!(
        gemini_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        "${OPENROUTER_API_KEY}"
    );
    assert!(!std::fs::read_to_string(&gemini_local)
        .unwrap()
        .contains(secret));

    // Gemini CLI global (~/.gemini/settings.json) stores literal secret.
    let gemini_global = home.join(".gemini").join("settings.json");
    let gemini_global_out: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "gemini", "--global", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(
        gemini_global_out["path"],
        gemini_global.display().to_string()
    );
    let gemini_global_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&gemini_global).unwrap()).unwrap();
    assert_eq!(
        gemini_global_file["mcpServers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        secret
    );

    let gemini_rerun: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "gemini", "--global", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(gemini_rerun["changed"], false);
    assert_eq!(gemini_rerun["written"], false);

    // 4. Zed project-local (.zed/settings.json) uses "context_servers" and omits secret keys.
    let zed_dry = make_cmd()
        .args(["init", "--mcp", "zed", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8_lossy(&zed_dry.stdout).contains(secret));

    let zed_out: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "zed", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(zed_out["ok"], true);
    assert_eq!(zed_out["host"], "zed");
    assert_eq!(zed_out["env_keys"], json!(["MERCURY_LOCAL_URL"]));
    assert_eq!(zed_out["changed"], true);
    assert_eq!(zed_out["written"], true);

    let zed_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&zed_local).unwrap()).unwrap();
    assert_eq!(zed_file["tab_size"], 4);
    assert_eq!(
        zed_file["context_servers"]["mercury"]["args"],
        json!(["mcp"])
    );
    assert!(zed_file["context_servers"]["mercury"]["env"]
        .get("OPENROUTER_API_KEY")
        .is_none());
    assert_eq!(
        zed_file["context_servers"]["mercury"]["env"]["MERCURY_LOCAL_URL"],
        local_url
    );
    assert!(!std::fs::read_to_string(&zed_local)
        .unwrap()
        .contains(secret));

    // Zed global ($XDG_CONFIG_HOME/zed/settings.json) stores literal secret.
    let zed_global = xdg_config.join("zed").join("settings.json");
    let zed_global_out: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "zed", "--global", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(zed_global_out["path"], zed_global.display().to_string());
    let zed_global_file: Value =
        serde_json::from_str(&std::fs::read_to_string(&zed_global).unwrap()).unwrap();
    assert_eq!(
        zed_global_file["context_servers"]["mercury"]["env"]["OPENROUTER_API_KEY"],
        secret
    );

    let zed_rerun: Value = serde_json::from_slice(
        &make_cmd()
            .args(["init", "--mcp", "zed", "--global", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(zed_rerun["changed"], false);
    assert_eq!(zed_rerun["written"], false);
}

#[test]
fn init_mcp_codex_preserves_comments_blank_lines_and_key_order() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let codex_cfg = home.join(".codex").join("config.toml");
    std::fs::create_dir_all(codex_cfg.parent().unwrap()).unwrap();
    let initial = "\
# Personal Codex config
z_first = \"keep-order\"

# Model section comment
a_second = \"after-z\" # inline note

# Neighbor server comment
[mcp_servers.other]
command = \"/usr/bin/other\"
args = [\"serve\"]
";
    std::fs::write(&codex_cfg, initial).unwrap();

    let make_cmd = |key: &str| {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("ZENMUX_API_KEY", key)
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // Initial insert
    make_cmd("sk-first")
        .args(["init", "--mcp", "codex"])
        .assert()
        .success();
    let after_insert = std::fs::read_to_string(&codex_cfg).unwrap();
    assert!(after_insert.contains("# Personal Codex config"));
    assert!(after_insert.contains("# Model section comment"));
    assert!(after_insert.contains("# inline note"));
    assert!(after_insert.contains("# Neighbor server comment"));
    assert!(after_insert.contains("z_first = \"keep-order\"\n\n# Model section comment"));
    assert!(after_insert.find("z_first").unwrap() < after_insert.find("a_second").unwrap());

    // Idempotent rerun leaves file unchanged
    make_cmd("sk-first")
        .args(["init", "--mcp", "codex"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&codex_cfg).unwrap(), after_insert);

    // --force update preserves comments, blank lines, and key order
    make_cmd("sk-updated")
        .args(["init", "--mcp", "codex", "--force"])
        .assert()
        .success();
    let after_force = std::fs::read_to_string(&codex_cfg).unwrap();
    assert!(after_force.contains("# Personal Codex config"));
    assert!(after_force.contains("# Model section comment"));
    assert!(after_force.contains("# inline note"));
    assert!(after_force.contains("# Neighbor server comment"));
    assert!(after_force.contains("z_first = \"keep-order\"\n\n# Model section comment"));
    assert!(after_force.find("z_first").unwrap() < after_force.find("a_second").unwrap());
    let parsed: toml::Table = toml::from_str(&after_force).unwrap();
    assert_eq!(
        parsed["mcp_servers"]["mercury"]["env"]["ZENMUX_API_KEY"].as_str(),
        Some("sk-updated")
    );
}

#[test]
fn init_mcp_hardens_new_secret_files_and_redacts_neighbor_diffs() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("ZENMUX_API_KEY", "sk-mercury-secret")
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // Newly created secret-bearing global/Codex configs get mode 0o600 on Unix.
    make_cmd()
        .args(["init", "--mcp", "codex"])
        .assert()
        .success();
    make_cmd()
        .args(["init", "--mcp", "claude", "--global"])
        .assert()
        .success();
    make_cmd()
        .args(["init", "--mcp", "cursor", "--global"])
        .assert()
        .success();

    let codex_cfg = home.join(".codex").join("config.toml");
    let claude_global = home.join(".claude.json");
    let cursor_global = home.join(".cursor").join("mcp.json");
    assert!(codex_cfg.is_file());
    assert!(claude_global.is_file());
    assert!(cursor_global.is_file());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for path in [&codex_cfg, &claude_global, &cursor_global] {
            let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode,
                0o600,
                "expected 0o600 for {}, got {:o}",
                path.display(),
                mode
            );
        }
    }

    // Dry-run diffs never leak neighboring server secrets in TOML or JSON.
    let neighbor_toml_secret = "neighbor-toml-secret-xyz";
    std::fs::write(
        &codex_cfg,
        format!(
            "[mcp_servers.neighbor]\ncommand = \"/usr/bin/neighbor\"\nargs = []\n\n[mcp_servers.neighbor.env]\nNEIGHBOR_KEY = \"{neighbor_toml_secret}\"\n"
        ),
    )
    .unwrap();
    let codex_dry = make_cmd()
        .args(["init", "--mcp", "codex", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let codex_dry_stdout = String::from_utf8(codex_dry.stdout).unwrap();
    assert!(
        !codex_dry_stdout.contains(neighbor_toml_secret),
        "TOML dry-run leaked neighbor secret: {codex_dry_stdout}"
    );
    assert!(
        !codex_dry_stdout.contains("sk-mercury-secret"),
        "TOML dry-run leaked mercury secret: {codex_dry_stdout}"
    );

    let neighbor_json_secret = "neighbor-json-secret-xyz";
    std::fs::write(
        &claude_global,
        format!(
            r#"{{"mcpServers":{{"neighbor":{{"command":"neighbor","args":[],"env":{{"NEIGHBOR_KEY":"{neighbor_json_secret}"}}}}}}}}"#
        ),
    )
    .unwrap();
    let claude_dry = make_cmd()
        .args(["init", "--mcp", "claude", "--global", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let claude_dry_stdout = String::from_utf8(claude_dry.stdout).unwrap();
    assert!(
        !claude_dry_stdout.contains(neighbor_json_secret),
        "JSON dry-run leaked neighbor secret: {claude_dry_stdout}"
    );
    assert!(
        !claude_dry_stdout.contains("sk-mercury-secret"),
        "JSON dry-run leaked mercury secret: {claude_dry_stdout}"
    );
}

#[test]
fn init_mcp_empty_env_prints_guidance_and_respects_quiet_and_json() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("ZENMUX_API_KEY")
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // Normal mode prints warning and next-step guidance.
    let normal_out = make_cmd()
        .args(["init", "--mcp", "codex"])
        .assert()
        .success()
        .get_output()
        .clone();
    let normal_stdout = String::from_utf8(normal_out.stdout).unwrap();
    assert!(normal_stdout.contains("no provider environment variables were forwarded"));
    assert!(normal_stdout.contains("ZENMUX_API_KEY"));
    assert!(normal_stdout.contains("mercury doctor"));

    // --quiet suppresses next-step guidance.
    let quiet_out = make_cmd()
        .args(["init", "--mcp", "codex", "--quiet"])
        .assert()
        .success()
        .get_output()
        .clone();
    let quiet_stdout = String::from_utf8(quiet_out.stdout).unwrap();
    assert!(!quiet_stdout.contains("Next steps:"));
    assert!(!quiet_stdout.contains("mercury doctor"));

    // --json stays pure valid JSON with existing fields unchanged.
    let json_out = make_cmd()
        .args(["init", "--mcp", "codex", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let json_val: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(json_val["ok"], true);
    assert_eq!(json_val["host"], "codex");
    assert_eq!(json_val["env_keys"], json!([]));
    assert_eq!(json_val["changed"], false);
    assert_eq!(json_val["written"], false);
}

#[test]
fn missing_instructions_file_exits_nonzero_with_clear_error() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = dir.path().join(".mercury.toml");
    std::fs::write(&cfg, "instructions_file = \"MISSING_RULES.md\"\n").unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn main() {}\n").unwrap();

    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .args(["--config", cfg.to_str().unwrap(), "edit", "a.rs", "-i", "x"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("MISSING_RULES.md"),
        "expected missing file path in stderr, got: {stderr}"
    );
}

#[test]
fn project_instructions_and_system_flag_across_edit_fill_gen_batch_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = dir.path().join("xdg");
    let sub = dir.path().join("nested");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(
        dir.path().join("CONVENTIONS.md"),
        "Always use anyhow::Context for IO errors.\n",
    )
    .unwrap();
    std::fs::write(sub.join("a.rs"), "fn old() {}\n").unwrap();
    std::fs::write(sub.join("b.rs"), "fn f() {\n    // MERCURY:FILL\n}\n").unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("Code BEFORE the hole") {
            (200, reply("```rs\nlet ok = true;\n```"))
        } else if prompt.contains("Instruction:") {
            (200, reply("```rs\nfn new_fn() {}\n```"))
        } else {
            (200, reply("generated"))
        }
    });

    let cfg_path = dir.path().join(".mercury.toml");
    std::fs::write(
        &cfg_path,
        format!(
            r#"
default = "stub"
fallback = ["stub"]
instructions_file = "CONVENTIONS.md"
instructions = "Keep changes minimal."

[providers.stub]
base_url = "{}"
model = "stub-dllm"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    )
    .unwrap();

    let sys_msg = |req: &Value| -> Option<String> {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["role"] == "system")
            .and_then(|m| m["content"].as_str())
            .map(str::to_string)
    };

    // 1. `edit` from nested subdirectory resolves CONVENTIONS.md relative to `.mercury.toml`,
    //    appends `--system`, and still extracts fenced code cleanly.
    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args([
            "edit",
            "a.rs",
            "-i",
            "rename old to new_fn",
            "--system",
            "Prefer snake_case.",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["files"][0]["changed"], true);
    let edit_sys = sys_msg(&stub.last()).unwrap();
    assert!(edit_sys.starts_with("You are a precise code-editing engine"));
    assert!(edit_sys.contains("Always use anyhow::Context for IO errors."));
    assert!(edit_sys.contains("Keep changes minimal."));
    assert!(edit_sys.contains("Prefer snake_case."));

    // 2. `edit --no-instructions --system "..."` skips config instructions but keeps `--system`.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args([
            "edit",
            "a.rs",
            "-i",
            "rename old to new_fn",
            "--no-instructions",
            "--system",
            "Only one-off rule.",
        ])
        .assert()
        .success();
    let edit_no_inst_sys = sys_msg(&stub.last()).unwrap();
    assert!(edit_no_inst_sys.starts_with("You are a precise code-editing engine"));
    assert!(!edit_no_inst_sys.contains("anyhow::Context"));
    assert!(edit_no_inst_sys.contains("Only one-off rule."));

    // 3. `fill` with project instructions + `--system` (and whitespace-only `--system` ignored).
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args(["fill", "b.rs", "--system", "Use let bindings."])
        .assert()
        .success();
    let fill_sys = sys_msg(&stub.last()).unwrap();
    assert!(fill_sys.starts_with("You are a code infilling engine"));
    assert!(fill_sys.contains("Always use anyhow::Context for IO errors."));
    assert!(fill_sys.contains("Use let bindings."));

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args(["fill", "b.rs", "--no-instructions", "--system", "   "])
        .assert()
        .success();
    let fill_clean_sys = sys_msg(&stub.last()).unwrap();
    assert!(fill_clean_sys.starts_with("You are a code infilling engine"));
    assert!(!fill_clean_sys.contains("Project instructions:"));
    assert!(!fill_clean_sys.contains("Additional instructions:"));

    // 4. `gen` prepends project instructions before `--system`, and `--no-instructions` suppresses them.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args(["gen", "--system", "Be brief.", "hello"])
        .assert()
        .success();
    let gen_sys = sys_msg(&stub.last()).unwrap();
    let proj_idx = gen_sys
        .find("Always use anyhow::Context for IO errors.")
        .unwrap();
    let sys_idx = gen_sys.find("Be brief.").unwrap();
    assert!(proj_idx < sys_idx);

    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args(["gen", "--no-instructions", "hello"])
        .assert()
        .success();
    assert_eq!(sys_msg(&stub.last()), None);

    // 5. `edit --dry-run --json` includes composed system message and reflects its token estimate.
    let dry_with = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args([
            "edit",
            "a.rs",
            "-i",
            "rename",
            "--system",
            "Extra dry-run system rule for token counting.",
            "--dry-run",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_with_v: Value = serde_json::from_slice(&dry_with.stdout).unwrap();
    let dry_sys = dry_with_v["files"][0]["dry_run"]["messages"][0]["content"]
        .as_str()
        .unwrap();
    assert!(dry_sys.contains("Always use anyhow::Context for IO errors."));
    assert!(dry_sys.contains("Extra dry-run system rule for token counting."));
    let tokens_with = dry_with_v["files"][0]["dry_run"]["prompt_tokens"]
        .as_u64()
        .unwrap();

    let dry_without = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args([
            "edit",
            "a.rs",
            "-i",
            "rename",
            "--no-instructions",
            "--dry-run",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_without_v: Value = serde_json::from_slice(&dry_without.stdout).unwrap();
    let tokens_without = dry_without_v["files"][0]["dry_run"]["prompt_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        tokens_with > tokens_without,
        "expected dry-run prompt_tokens with instructions ({tokens_with}) > without ({tokens_without})"
    );

    // 6. `batch` supports per-job `system` and `no_instructions` on edit, fill, and gen.
    let jobs_jsonl = format!(
        "{}\n{}\n{}\n",
        json!({"id": "e1", "op": "edit", "file": "a.rs", "instruction": "rename", "system": "Batch edit rule."}),
        json!({"id": "f1", "op": "fill", "file": "b.rs", "no_instructions": true, "system": "Batch fill rule."}),
        json!({"id": "g1", "op": "gen", "prompt": "hi"}),
    );
    let before_batch = stub.count();
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args(["-j", "1", "batch"])
        .write_stdin(jobs_jsonl)
        .assert()
        .success();
    let batch_reqs: Vec<Value> = {
        let reqs = stub.requests.lock().unwrap();
        reqs[before_batch..].to_vec()
    };
    assert_eq!(batch_reqs.len(), 3);
    let e1_sys = sys_msg(&batch_reqs[0]).unwrap();
    assert!(e1_sys.contains("Always use anyhow::Context for IO errors."));
    assert!(e1_sys.contains("Batch edit rule."));
    let f1_sys = sys_msg(&batch_reqs[1]).unwrap();
    assert!(!f1_sys.contains("anyhow::Context"));
    assert!(f1_sys.contains("Batch fill rule."));
    let g1_sys = sys_msg(&batch_reqs[2]).unwrap();
    assert!(g1_sys.contains("Always use anyhow::Context for IO errors."));

    // 7. `mcp` passes project instructions by default and honors `system` and `no_instructions`.
    let before_mcp = stub.count();
    let mcp_stdin = format!(
        "{}\n{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["a.rs"],
                    "instruction": "rename",
                    "system": "MCP edit rule."
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "mercury_fill",
                "arguments": {
                    "file": "b.rs",
                    "no_instructions": true,
                    "system": "MCP fill rule."
                }
            }
        }),
    );
    let mcp_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&sub)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("MERCURY_CONFIG")
        .args(["-j", "1", "mcp"])
        .write_stdin(mcp_stdin)
        .assert()
        .success()
        .get_output()
        .clone();
    let mcp_frames: Vec<Value> = String::from_utf8(mcp_out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(mcp_frames.len(), 2);
    assert!(mcp_frames.iter().all(|f| f["result"]["isError"] == false));
    let mcp_reqs: Vec<Value> = {
        let reqs = stub.requests.lock().unwrap();
        reqs[before_mcp..].to_vec()
    };
    assert_eq!(mcp_reqs.len(), 2);
    let mcp_edit_req = mcp_reqs
        .iter()
        .find(|r| sys_msg(r).is_some_and(|s| s.contains("MCP edit rule.")))
        .expect("expected MCP edit request");
    assert!(sys_msg(mcp_edit_req)
        .unwrap()
        .contains("Always use anyhow::Context for IO errors."));
    let mcp_fill_req = mcp_reqs
        .iter()
        .find(|r| sys_msg(r).is_some_and(|s| s.contains("MCP fill rule.")))
        .expect("expected MCP fill request");
    assert!(!sys_msg(mcp_fill_req).unwrap().contains("anyhow::Context"));
}

#[test]
fn batch_caches_response_format_downgrades_across_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"]
    });
    let jobs: String = (0..6)
        .map(|i| {
            json!({
                "id": format!("j{i}"),
                "op": "gen",
                "prompt": format!("job {i}"),
                "schema": schema
            })
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    // 1. Provider rejects json_schema with HTTP 400, accepts json_object -> 1 probe + 6 successes = 7 POSTs.
    let stub_obj = Stub::start(|req, _| {
        let rf_type = req
            .get("response_format")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str);
        if rf_type == Some("json_schema") {
            (
                400,
                json!({ "error": { "message": "json_schema unsupported" } }),
            )
        } else {
            (200, reply(r#"{"ok":true}"#))
        }
    });
    let cfg_obj = stub_config(dir.path(), &stub_obj.url);
    let out_obj = mercury(dir.path(), &cfg_obj)
        .args(["-j", "1", "batch"])
        .write_stdin(jobs.clone())
        .assert()
        .success()
        .get_output()
        .clone();
    let lines_obj: Vec<Value> = String::from_utf8(out_obj.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines_obj.len(), 6);
    assert!(lines_obj.iter().all(|r| r["ok"] == true));
    assert_eq!(
        stub_obj.count(),
        7,
        "expected 1 json_schema probe + 6 cached json_object successes"
    );

    // 2. Provider rejects all response_format with HTTP 400 -> 2 probes + 6 successes = 8 POSTs.
    let stub_strip = Stub::start(|req, _| {
        if req.get("response_format").is_some() {
            (
                400,
                json!({ "error": { "message": "response_format unsupported" } }),
            )
        } else {
            (200, reply(r#"{"ok":true}"#))
        }
    });
    let cfg_strip = stub_config(dir.path(), &stub_strip.url);
    let out_strip = mercury(dir.path(), &cfg_strip)
        .args(["-j", "1", "batch"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let lines_strip: Vec<Value> = String::from_utf8(out_strip.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines_strip.len(), 6);
    assert!(lines_strip.iter().all(|r| r["ok"] == true));
    assert_eq!(
        stub_strip.count(),
        8,
        "expected 2 response_format probes + 6 cached stripped successes"
    );
}

#[test]
fn batch_structured_400_cooldown_skips_primary_while_keeping_unstructured_on_primary() {
    let dir = tempfile::tempdir().unwrap();
    let primary = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("structured") || req.get("response_format").is_some() {
            (
                400,
                json!({ "error": { "message": "structured requests rejected" } }),
            )
        } else {
            (200, reply("plain-ok"))
        }
    });
    let backup = Stub::start(|_, _| (200, reply(r#"{"ok":true}"#)));

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]

[providers.primary]
base_url = "{}"
model = "p-model"

[providers.backup]
base_url = "{}"
model = "b-model"
"#,
            primary.url, backup.url
        ),
    );

    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"]
    });
    let jobs = [
        json!({"id": "s1", "op": "gen", "prompt": "structured 1", "schema": schema}),
        json!({"id": "s2", "op": "gen", "prompt": "structured 2", "schema": schema}),
        json!({"id": "u1", "op": "gen", "prompt": "plain 1"}),
        json!({"id": "s3", "op": "gen", "prompt": "structured 3", "schema": schema}),
        json!({"id": "u2", "op": "gen", "prompt": "plain 2"}),
        json!({"id": "s4", "op": "gen", "prompt": "structured 4", "schema": schema}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "batch"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let results: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 6);
    assert!(results.iter().all(|r| r["ok"] == true));

    for id in ["s1", "s2", "s3", "s4"] {
        let r = results.iter().find(|r| r["id"] == id).unwrap();
        assert_eq!(r["meta"]["provider"], "backup");
        assert_eq!(r["meta"]["fell_back_from"], json!(["primary"]));
    }
    for id in ["u1", "u2"] {
        let r = results.iter().find(|r| r["id"] == id).unwrap();
        assert_eq!(r["meta"]["provider"], "primary");
        assert!(r["meta"].get("fell_back_from").is_none());
    }

    // Primary sees 3 probes for s1 + 2 unstructured calls (u1, u2) = 5 POSTs (vs 14 without cooldown).
    assert_eq!(primary.count(), 5);
    assert_eq!(backup.count(), 4);
}

#[test]
fn mcp_caches_stream_options_and_response_format_downgrades_across_calls() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        if req.get("stream_options").is_some() {
            return (
                400,
                json!({ "error": { "message": "stream_options unsupported" } }),
            );
        }
        if req.get("response_format").is_some() {
            return (
                400,
                json!({ "error": { "message": "response_format unsupported" } }),
            );
        }
        (200, sse(&[r#"{"ok":true}"#], "stop"))
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"]
    });

    let mut child = Command::new(assert_cmd::cargo::cargo_bin!("mercury"))
        .current_dir(dir.path())
        // Keep the inherited environment (Windows sockets need SYSTEMROOT) but
        // drop anything that could change provider selection.
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("MERCURY_PROFILE")
        .env_remove("MERCURY_VERBOSE")
        .env("HOME", dir.path())
        .env("MERCURY_CONFIG", &cfg)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    for id in 1..=6u64 {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": format!("call {id}"), "schema": schema },
                "_meta": { "progressToken": format!("tok-{id}") }
            }
        });
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();

        loop {
            let mut line = String::new();
            let n = stdout.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF waiting for MCP response id={id}");
            let frame: Value = serde_json::from_str(&line).unwrap();
            if frame.get("id") == Some(&json!(id)) {
                assert_eq!(frame["result"]["isError"], false, "frame={frame}");
                assert_eq!(
                    frame["result"]["structuredContent"]["output"],
                    r#"{"ok":true}"#
                );
                break;
            }
        }
    }
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());

    // Call 1 probes stream_options (400), json_schema (400), json_object (400), stripped (200) = 4 POSTs.
    // Calls 2..6 reuse cached downgrades = 1 POST each -> 9 POSTs total (vs 24 without cache).
    assert_eq!(
        stub.count(),
        9,
        "expected 3 initial probes + 6 successes across sequential MCP streaming calls"
    );
}

#[test]
fn logs_recorded_for_gen_edit_fill_batch_and_mcp_and_queried_via_mercury_logs() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("requests.jsonl");
    std::fs::write(dir.path().join("edit.rs"), "fn old() {}\n").unwrap();
    std::fs::write(
        dir.path().join("fill.rs"),
        "fn hole() {\n    // MERCURY:FILL return 42\n}\n",
    )
    .unwrap();
    let stub = Stub::start_concurrent(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("MERCURY:FILL") || prompt.contains("return 42") {
            (200, reply("```rust\n    42\n```"))
        } else if prompt.contains("fn old()") {
            (200, reply("```rust\nfn new_fn() {}\n```"))
        } else {
            (200, reply("generated answer"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. gen
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["gen", "say hi"])
        .assert()
        .success();

    // 2. edit
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["edit", "edit.rs", "-i", "rename old to new_fn"])
        .assert()
        .success();

    // 3. fill
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["fill", "fill.rs"])
        .assert()
        .success();

    // 4. batch (2 jobs)
    let batch_input = format!(
        "{}\n{}\n",
        json!({"id": "g1", "op": "gen", "prompt": "batch one"}),
        json!({"id": "g2", "op": "gen", "prompt": "batch two"}),
    );
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["batch"])
        .write_stdin(batch_input)
        .assert()
        .success();

    // 5. mcp (2 tools/call requests — verifies with_fresh_ledger preserves logger)
    let mcp_input = format!(
        "{}\n{}\n",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "mercury_generate", "arguments": {"prompt": "mcp one"}}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "mercury_generate", "arguments": {"prompt": "mcp two"}}
        }),
    );
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .arg("mcp")
        .write_stdin(mcp_input)
        .assert()
        .success();

    // Verify raw JSONL file has 7 valid lines (5 cli + 2 mcp).
    let raw = std::fs::read_to_string(&log_file).unwrap();
    let lines: Vec<Value> = raw
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 7, "expected 7 logged requests, got: {raw}");
    assert_eq!(lines.iter().filter(|e| e["source"] == "cli").count(), 5);
    assert_eq!(lines.iter().filter(|e| e["source"] == "mcp").count(), 2);
    for entry in &lines {
        assert_eq!(entry["provider"], "stub");
        assert_eq!(entry["model"], "stub-dllm");
        assert_eq!(entry["diffusion"], true);
        assert_eq!(entry["status"], "ok");
        assert_eq!(entry["prompt_tokens"], 100);
        assert_eq!(entry["completion_tokens"], 50);
        assert!(entry["cost_usd"].as_f64().unwrap() > 0.0);
        assert!(entry["timestamp"].as_str().unwrap().ends_with('Z'));
    }

    // Verify `mercury logs -n 5 --json`
    let out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "-n", "5", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let json_out: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json_out["ok"], true);
    assert_eq!(json_out["entries"].as_array().unwrap().len(), 5);

    // Verify `mercury logs --stats --json`
    let stats_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--stats", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stats_json: Value = serde_json::from_slice(&stats_out.stdout).unwrap();
    assert_eq!(stats_json["ok"], true);
    assert_eq!(stats_json["total"]["calls"], 7);
    assert_eq!(stats_json["total"]["ok"], 7);
    assert_eq!(stats_json["total"]["errors"], 0);
    assert_eq!(stats_json["total"]["prompt_tokens"], 700);
    assert_eq!(stats_json["total"]["completion_tokens"], 350);
    assert_eq!(stats_json["providers"][0]["provider"], "stub");

    // Verify `mercury logs path`
    let path_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "path"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(path_out.stdout).unwrap().trim(),
        log_file.display().to_string()
    );

    // Verify `mercury logs clear`
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "clear"])
        .assert()
        .success();
    assert!(!log_file.exists());

    // After clear, `mercury logs --json` succeeds with 0 entries.
    let empty_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let empty_json: Value = serde_json::from_slice(&empty_out.stdout).unwrap();
    assert_eq!(empty_json["ok"], true);
    assert_eq!(empty_json["entries"].as_array().unwrap().len(), 0);
}

#[test]
fn logs_no_log_flag_env_and_config_disable_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("no-log.jsonl");
    let stub = Stub::start(|_, _| (200, reply("secret output")));
    let cfg = stub_config(dir.path(), &stub.url);

    // --no-log flag
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["--no-log", "gen", "sensitive prompt"])
        .assert()
        .success();
    assert!(!log_file.exists());

    // MERCURY_NO_LOG=1 env var
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .env("MERCURY_NO_LOG", "1")
        .args(["gen", "sensitive prompt 2"])
        .assert()
        .success();
    assert!(!log_file.exists());

    // [logging] enabled = false in config
    let disabled_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[logging]
enabled = false
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );
    mercury(dir.path(), &disabled_cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["gen", "sensitive prompt 3"])
        .assert()
        .success();
    assert!(!log_file.exists());
}

#[test]
fn logs_fallback_error_and_secret_redaction() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("redacted.jsonl");
    let secret = "super-secret-provider-token-987654";

    let failing_primary = Stub::start(move |_, _| {
        (
            500,
            json!({ "error": { "message": format!("upstream failed for key {secret}") } }),
        )
    });
    let ok_backup = Stub::start(move |_, _| {
        (
            200,
            reply(&format!(
                "ok reply echoing {secret} and Bearer topsecretbearer99"
            )),
        )
    });

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["primary", "backup"]
[providers.primary]
base_url = "{}"
model = "primary-model"
api_key_env = "MERCURY_TEST_LOG_SECRET_KEY"
[providers.backup]
base_url = "{}"
model = "backup-model"
api_key_env = "MERCURY_TEST_LOG_SECRET_KEY"
[logging]
content = "preview"
"#,
            failing_primary.url, ok_backup.url
        ),
    );

    // 1. Succeeds via fallback from primary -> backup.
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .env("MERCURY_TEST_LOG_SECRET_KEY", secret)
        .args(["gen", &format!("prompt mentioning {secret}")])
        .assert()
        .success();

    // 2. Fails when pinned to primary.
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .env("MERCURY_TEST_LOG_SECRET_KEY", secret)
        .args(["--provider", "primary", "gen", "will fail"])
        .assert()
        .code(1);

    let raw = std::fs::read_to_string(&log_file).unwrap();
    assert!(
        !raw.contains(secret),
        "API key leaked into JSONL log file: {raw}"
    );
    assert!(
        !raw.contains("topsecretbearer99"),
        "Bearer token leaked into JSONL log file: {raw}"
    );

    let lines: Vec<Value> = raw
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);

    assert_eq!(lines[0]["status"], "ok");
    assert_eq!(lines[0]["provider"], "backup");
    assert_eq!(lines[0]["fell_back_from"], json!(["primary"]));
    assert!(lines[0]["prompt"].as_str().unwrap().contains("[REDACTED]"));
    assert!(lines[0]["response"]
        .as_str()
        .unwrap()
        .contains("[REDACTED]"));

    assert_eq!(lines[1]["status"], "error");
    assert_eq!(lines[1]["provider"], "primary");
    assert!(lines[1]["error"].as_str().unwrap().contains("[REDACTED]"));
}

#[test]
fn logs_default_to_metadata_only_without_prompt_or_response_text() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("default.jsonl");
    let stub = Stub::start(|_, _| (200, reply("private response text")));
    let cfg = stub_config(dir.path(), &stub.url);

    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["gen", "private prompt text"])
        .assert()
        .success();

    let raw = std::fs::read_to_string(&log_file).unwrap();
    assert!(!raw.contains("private prompt text"), "{raw}");
    assert!(!raw.contains("private response text"), "{raw}");
    let line: Value = serde_json::from_str(raw.lines().next().unwrap()).unwrap();
    assert_eq!(line["status"], "ok");
    assert!(line.get("prompt").is_none_or(Value::is_null), "{line}");
    assert!(line.get("response").is_none_or(Value::is_null), "{line}");
}

#[test]
fn logs_filtering_provider_model_since_and_content_modes() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("filter.jsonl");
    let stub = Stub::start(|req, _| {
        let model = req["model"].as_str().unwrap_or("stub-dllm");
        (
            200,
            json!({
                "model": model,
                "choices": [{ "message": { "role": "assistant", "content": "0123456789abcdefghij" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
            }),
        )
    });

    // Test content = "none" omits prompt and response.
    let cfg_none = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[logging]
content = "none"
[providers.stub]
base_url = "{}"
model = "model-a"
"#,
            stub.url
        ),
    );
    mercury(dir.path(), &cfg_none)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["gen", "hello world"])
        .assert()
        .success();

    // Test content = "preview" with max_chars = 5 truncates prompt/response.
    let cfg_preview = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[logging]
content = "preview"
max_chars = 5
[providers.stub]
base_url = "{}"
model = "model-b"
"#,
            stub.url
        ),
    );
    mercury(dir.path(), &cfg_preview)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["gen", "hello world"])
        .assert()
        .success();

    // Prepend an old entry (2020) for another provider to test --since and --provider.
    let existing = std::fs::read_to_string(&log_file).unwrap();
    let old_line = json!({
        "timestamp": "2020-01-01T00:00:00.000Z",
        "source": "cli",
        "provider": "legacy",
        "model": "old-model",
        "diffusion": false,
        "latency_ms": 50,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cost_usd": 0.001,
        "status": "ok"
    })
    .to_string();
    std::fs::write(&log_file, format!("{old_line}\n{existing}")).unwrap();

    // Filter by --since 1h excludes the 2020 entry.
    let since_out = mercury(dir.path(), &cfg_preview)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--since", "1h", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let since_json: Value = serde_json::from_slice(&since_out.stdout).unwrap();
    let entries = since_json["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    assert!(entries[0].get("prompt").is_none());
    assert!(entries[0].get("response").is_none());
    assert_eq!(entries[1]["prompt"], "hello…");
    assert_eq!(entries[1]["response"], "01234…");

    // Filter by --provider legacy
    let prov_out = mercury(dir.path(), &cfg_preview)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--provider", "legacy", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let prov_json: Value = serde_json::from_slice(&prov_out.stdout).unwrap();
    assert_eq!(prov_json["entries"].as_array().unwrap().len(), 1);
    assert_eq!(prov_json["entries"][0]["provider"], "legacy");

    // Filter by --model model-b
    let model_out = mercury(dir.path(), &cfg_preview)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--model", "model-b", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let model_json: Value = serde_json::from_slice(&model_out.stdout).unwrap();
    assert_eq!(model_json["entries"].as_array().unwrap().len(), 1);
    assert_eq!(model_json["entries"][0]["model"], "model-b");

    // Invalid --since exits with usage error code 2.
    mercury(dir.path(), &cfg_preview)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--since", "not-a-duration"])
        .assert()
        .code(2);
}

#[test]
fn logs_fail_open_on_unwritable_path_and_concurrent_batch_integrity() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start_concurrent(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Point MERCURY_LOG_FILE at an existing directory so appending fails.
    let bad_log_dir = dir.path().join("is-a-dir");
    std::fs::create_dir(&bad_log_dir).unwrap();
    let out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &bad_log_dir)
        .args(["gen", "still works"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("failed to write request log"),
        "expected fail-open warning on stderr, got: {stderr}"
    );

    // Concurrent batch of 12 jobs writes 12 intact JSONL lines.
    let batch_log = dir.path().join("concurrent.jsonl");
    let mut batch_in = String::new();
    for i in 0..12 {
        batch_in.push_str(&format!(
            "{}\n",
            json!({"id": format!("j{i}"), "op": "gen", "prompt": format!("job {i}")})
        ));
    }
    mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &batch_log)
        .args(["-j", "8", "batch"])
        .write_stdin(batch_in)
        .assert()
        .success();

    let raw = std::fs::read_to_string(&batch_log).unwrap();
    let lines: Vec<Value> = raw
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("intact JSONL line"))
        .collect();
    assert_eq!(lines.len(), 12);
}

#[test]
fn mcp_status_reports_redacted_config_profiles_pricing_ceiling_and_instructions() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        r#"
default = "fast"
fallback = ["fast", "unready"]
instructions = "Keep changes minimal."

[providers.fast]
base_url = "https://user:secret-url-pass@127.0.0.1:9/v1?api_key=secret-query-val"
model = "llada-fast"
diffusion = true
price_in_per_mtok = 0.14
price_out_per_mtok = 0.40

[providers.fast.extra]
auth_token = "secret-extra-token"
steps = 16

[providers.fast.profiles.quick]
steps = 8
api_key = "secret-profile-key"

[providers.unready]
base_url = "https://unready.example.test/v1"
model = "unready-model"
diffusion = false
api_key_env = "MERCURY_TEST_UNSET_KEY_STATUS_CLI"
"#,
    )
    .unwrap();

    let input = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": { "name": "mercury_status", "arguments": {} }
        }),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";

    let out = mercury(dir.path(), &cfg)
        .args(["--max-cost", "0.50", "--profile", "quick", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();

    let stdout_text = String::from_utf8(out.stdout).unwrap();
    for secret in [
        "secret-url-pass",
        "secret-query-val",
        "secret-extra-token",
        "secret-profile-key",
    ] {
        assert!(
            !stdout_text.contains(secret),
            "mercury_status leaked secret `{secret}`: {stdout_text}"
        );
    }

    let replies: Vec<Value> = stdout_text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let by_id = |id: i64| {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply {id}: {replies:?}"))
    };

    let tools = by_id(1)["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 6);
    let status_tool = tools
        .iter()
        .find(|t| t["name"] == "mercury_status")
        .unwrap();
    assert_eq!(status_tool["annotations"]["readOnlyHint"], true);
    assert_eq!(status_tool["annotations"]["destructiveHint"], false);
    assert_eq!(status_tool["annotations"]["openWorldHint"], false);
    for exec_name in [
        "mercury_edit",
        "mercury_fill",
        "mercury_generate",
        "mercury_batch",
    ] {
        let t = tools.iter().find(|t| t["name"] == exec_name).unwrap();
        let props = t["inputSchema"]["properties"].as_object().unwrap();
        assert_eq!(props["provider"]["type"], "string", "{exec_name}");
        assert_eq!(props["model"]["type"], "string", "{exec_name}");
        assert_eq!(props["max_cost"]["type"], "number", "{exec_name}");
    }

    let status_res = &by_id(2)["result"];
    assert_eq!(status_res["isError"], false, "status failed: {status_res}");
    let sc = &status_res["structuredContent"];
    assert_matches_schema(sc, &status_tool["outputSchema"], "mercury_status");
    assert_eq!(sc["ok"], true);
    assert_eq!(sc["default"], "fast");
    assert_eq!(sc["fallback"], json!(["fast", "unready"]));
    assert_eq!(sc["active_profile"], "quick");
    assert_eq!(sc["max_cost_usd"], 0.5);
    assert_eq!(sc["instructions_active"], true);
    assert_eq!(sc["ready_providers"], json!(["fast"]));
    assert_eq!(sc["active_chain"][0]["provider"], "fast");
    assert_eq!(sc["active_chain"][0]["model"], "llada-fast");
}

#[test]
fn mcp_per_call_routing_and_budget_overrides_enforce_server_ceiling() {
    let dir = tempfile::tempdir().unwrap();
    let fast_stub = Stub::start_concurrent(|req, _| {
        let payload = json!({ "stub": "fast", "model": req["model"] }).to_string();
        (200, reply(&payload))
    });
    let cheap_stub = Stub::start_concurrent(|req, _| {
        let payload = json!({ "stub": "cheap", "model": req["model"] }).to_string();
        let mut resp = reply(&payload);
        resp["usage"]["cost"] = json!(0.001);
        (200, resp)
    });
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            r#"
default = "fast"
fallback = ["fast", "cheap"]

[providers.fast]
base_url = "{}"
model = "fast-default"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 1.0

[providers.cheap]
base_url = "{}"
model = "cheap-default"
diffusion = false
price_in_per_mtok = 0.10
price_out_per_mtok = 0.10
request_usage_cost = true
"#,
            fast_stub.url, cheap_stub.url
        ),
    )
    .unwrap();

    let input = [
        // 1. Route single call to cheap provider with custom model and tighter max_cost.
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "hello",
                    "provider": "cheap",
                    "model": "cheap-custom",
                    "max_cost": 0.05
                }
            }
        }),
        // 2. Subsequent call without overrides uses default fast provider.
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": "hello again" }
            }
        }),
        // 3. Per-call max_cost above server --max-cost 0.50 ceiling -> -32602 InvalidParams.
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": "too expensive", "max_cost": 2.0 }
            }
        }),
        // 4. Negative max_cost -> -32602 InvalidParams.
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": "negative", "max_cost": -0.5 }
            }
        }),
        // 5. Unknown provider -> -32602 InvalidParams.
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": { "prompt": "ghost", "provider": "nonexistent" }
            }
        }),
        // 6. Tight max_cost smaller than pre-flight estimate -> ToolExecution budget error, no HTTP call.
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "mercury_generate",
                "arguments": {
                    "prompt": "exceeds tiny cap",
                    "provider": "fast",
                    "max_tokens": 10000,
                    "max_cost": 0.000001
                }
            }
        }),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";

    let out = mercury(dir.path(), &cfg)
        .args(["--max-cost", "0.50", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();

    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let by_id = |id: i64| {
        replies
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing reply {id}: {replies:?}"))
    };

    let r1 = &by_id(1)["result"];
    assert_eq!(r1["isError"], false, "call 1 failed: {r1}");
    let p1: Value =
        serde_json::from_str(r1["structuredContent"]["output"].as_str().unwrap()).unwrap();
    assert_eq!(p1["stub"], "cheap");
    assert_eq!(p1["model"], "cheap-custom");

    let r2 = &by_id(2)["result"];
    assert_eq!(r2["isError"], false, "call 2 failed: {r2}");
    let p2: Value =
        serde_json::from_str(r2["structuredContent"]["output"].as_str().unwrap()).unwrap();
    assert_eq!(p2["stub"], "fast");
    assert_eq!(p2["model"], "fast-default");

    assert_eq!(by_id(3)["error"]["code"], -32602);
    assert!(by_id(3)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("ceiling"));

    assert_eq!(by_id(4)["error"]["code"], -32602);
    assert_eq!(by_id(5)["error"]["code"], -32602);
    assert!(by_id(5)["error"]["message"]
        .as_str()
        .unwrap()
        .contains("unknown provider"));

    let r6 = &by_id(6)["result"];
    assert_eq!(r6["isError"], true);
    assert!(r6["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("spend limit"));

    // Only calls 1 and 2 reached upstream stubs; calls 3, 4, 5, 6 sent zero HTTP requests.
    assert_eq!(cheap_stub.count(), 1);
    assert_eq!(fast_stub.count(), 1);
}

#[test]
fn batch_and_mcp_batch_support_per_job_provider_model_and_max_cost() {
    let dir = tempfile::tempdir().unwrap();
    let fast_stub = Stub::start_concurrent(|req, _| {
        let payload = json!({ "stub": "fast", "model": req["model"] }).to_string();
        let mut resp = reply(&payload);
        resp["usage"]["cost"] = json!(0.002);
        (200, resp)
    });
    let cheap_stub = Stub::start_concurrent(|req, _| {
        let payload = json!({ "stub": "cheap", "model": req["model"] }).to_string();
        let mut resp = reply(&payload);
        resp["usage"]["cost"] = json!(0.001);
        (200, resp)
    });
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            r#"
default = "fast"
fallback = ["fast", "cheap"]

[providers.fast]
base_url = "{}"
model = "fast-default"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 1.0
request_usage_cost = true

[providers.cheap]
base_url = "{}"
model = "cheap-default"
diffusion = false
price_in_per_mtok = 0.10
price_out_per_mtok = 0.10
request_usage_cost = true
"#,
            fast_stub.url, cheap_stub.url
        ),
    )
    .unwrap();

    // 1. CLI batch with per-job provider, model, max_cost, ceiling violation, and unknown provider.
    let jsonl = [
        json!({"id": "j-cheap", "op": "gen", "prompt": "p1", "provider": "cheap", "model": "cheap-v2", "max_cost": 0.05}),
        json!({"id": "j-default", "op": "gen", "prompt": "p2"}),
        json!({"id": "j-over-ceiling", "op": "gen", "prompt": "p3", "max_cost": 1.5}),
        json!({"id": "j-unknown", "op": "gen", "prompt": "p4", "provider": "ghost"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";

    let out = mercury(dir.path(), &cfg)
        .args(["--max-cost", "0.50", "batch"])
        .write_stdin(jsonl)
        .assert()
        .code(4)
        .get_output()
        .stdout
        .clone();

    let results: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(results.len(), 4);

    assert_eq!(results[0]["id"], "j-cheap");
    assert_eq!(results[0]["ok"], true);
    let r0: Value = serde_json::from_str(results[0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(r0["stub"], "cheap");
    assert_eq!(r0["model"], "cheap-v2");

    assert_eq!(results[1]["id"], "j-default");
    assert_eq!(results[1]["ok"], true);
    let r1: Value = serde_json::from_str(results[1]["output"].as_str().unwrap()).unwrap();
    assert_eq!(r1["stub"], "fast");
    assert_eq!(r1["model"], "fast-default");

    assert_eq!(results[2]["id"], "j-over-ceiling");
    assert_eq!(results[2]["ok"], false);
    assert!(results[2]["error"].as_str().unwrap().contains("ceiling"));

    assert_eq!(results[3]["id"], "j-unknown");
    assert_eq!(results[3]["ok"], false);
    assert!(results[3]["error"]
        .as_str()
        .unwrap()
        .contains("unknown provider"));

    assert_eq!(cheap_stub.count(), 1);
    assert_eq!(fast_stub.count(), 1);

    // 2. Negative max_cost in batch JSONL fails at parse time with exit code 2.
    mercury(dir.path(), &cfg)
        .arg("batch")
        .write_stdin("{\"op\":\"gen\",\"prompt\":\"hi\",\"max_cost\":-0.1}\n")
        .assert()
        .code(2);

    // 3. MCP mercury_batch with batch-level provider + per-job override.
    let mcp_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mercury_batch",
            "arguments": {
                "provider": "cheap",
                "max_cost": 0.25,
                "jobs": [
                    {"id": "b1", "op": "gen", "prompt": "from batch default"},
                    {"id": "b2", "op": "gen", "prompt": "override to fast", "provider": "fast", "model": "fast-v3", "max_cost": 0.10}
                ]
            }
        }
    });
    let mcp_out = mercury(dir.path(), &cfg)
        .args(["--max-cost", "0.50", "mcp"])
        .write_stdin(format!("{mcp_req}\n"))
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let mcp_reply: Value = serde_json::from_slice(&mcp_out).unwrap();
    assert_eq!(mcp_reply["result"]["isError"], false, "reply: {mcp_reply}");
    let batch_res = mcp_reply["result"]["structuredContent"]["results"]
        .as_array()
        .unwrap();
    let b1: Value = serde_json::from_str(batch_res[0]["output"].as_str().unwrap()).unwrap();
    let b2: Value = serde_json::from_str(batch_res[1]["output"].as_str().unwrap()).unwrap();
    assert_eq!(b1["stub"], "cheap");
    assert_eq!(b1["model"], "cheap-default");
    assert_eq!(b2["stub"], "fast");
    assert_eq!(b2["model"], "fast-v3");
}

#[test]
fn cli_completions_and_runtime_parity_with_help() {
    let fish = String::from_utf8(
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(["completions", "fish"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();

    // Helper: check whether fish completions advertise `--<long_flag>` for a given subcommand line filter.
    let fish_has_flag = |subcmd_needle: &str, long_flag: &str| -> bool {
        let flag_needle = format!(" -l {long_flag} ");
        fish.lines()
            .any(|line| line.contains(subcmd_needle) && line.contains(&flag_needle))
    };

    // Top-level subcommand completion parity.
    let fish_expectations: &[(&str, bool, bool)] = &[
        ("__fish_mercury_using_subcommand gen\"", true, true),
        ("__fish_mercury_using_subcommand edit\"", true, true),
        ("__fish_mercury_using_subcommand fill\"", true, true),
        ("__fish_mercury_using_subcommand batch\"", true, true),
        ("__fish_mercury_using_subcommand mcp\"", true, false),
        ("__fish_mercury_using_subcommand init\"", true, true),
        ("__fish_mercury_using_subcommand providers\"", false, true),
        ("__fish_mercury_using_subcommand models\"", false, true),
        ("__fish_mercury_using_subcommand doctor\"", false, true),
        ("__fish_mercury_using_subcommand bench\"", false, true),
        ("__fish_mercury_using_subcommand config;", false, true),
        (
            "__fish_mercury_using_subcommand config; and __fish_seen_subcommand_from show\"",
            false,
            true,
        ),
        (
            "__fish_mercury_using_subcommand config; and __fish_seen_subcommand_from path\"",
            false,
            true,
        ),
        ("__fish_mercury_using_subcommand logs;", false, true),
        (
            "__fish_mercury_using_subcommand logs; and __fish_seen_subcommand_from path\"",
            false,
            true,
        ),
        (
            "__fish_mercury_using_subcommand logs; and __fish_seen_subcommand_from clear\"",
            false,
            true,
        ),
        ("__fish_mercury_using_subcommand undo\"", true, true),
        (
            "__fish_mercury_using_subcommand completions\"",
            false,
            false,
        ),
    ];

    for &(needle, expect_dry_run, expect_json) in fish_expectations {
        assert!(
            fish.lines().any(|line| line.contains(needle)),
            "expected fish completion lines matching `{needle}`"
        );
        assert_eq!(
            fish_has_flag(needle, "dry-run"),
            expect_dry_run,
            "fish completion for `{needle}` --dry-run mismatch"
        );
        assert_eq!(
            fish_has_flag(needle, "json"),
            expect_json,
            "fish completion for `{needle}` --json mismatch"
        );
    }

    // Runtime rejection: `mercury mcp --json` (and `--json mcp` / `--dry-run --json`) exits 2 on stderr with empty stdout.
    for args in [
        &["mcp", "--json"][..],
        &["--json", "mcp"][..],
        &["mcp", "--dry-run", "--json"][..],
        &["mcp", "--json", "--unknown-flag"][..],
    ] {
        let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(
            out.stdout.is_empty(),
            "`mercury {}` must leave stdout empty, got: {:?}",
            args.join(" "),
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(
            !out.stderr.is_empty(),
            "`mercury {}` should write usage error to stderr",
            args.join(" ")
        );
    }

    // Runtime rejection: `config` and `logs` (and nested actions) reject `--dry-run` with exit code 2.
    for args in [
        &["config", "--dry-run"][..],
        &["--dry-run", "config"][..],
        &["config", "path", "--dry-run"][..],
        &["config", "show", "--dry-run"][..],
        &["logs", "--dry-run"][..],
        &["--dry-run", "logs"][..],
        &["logs", "path", "--dry-run"][..],
        &["logs", "clear", "--dry-run"][..],
    ] {
        let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("--dry-run is only supported"),
            "`mercury {}` unexpected stderr: {stderr}",
            args.join(" ")
        );
    }
}

#[test]
fn logs_path_and_clear_reject_filter_flags_without_modifying_log_file() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    let log_file = dir.path().join("requests.jsonl");
    let original = "{\"ts_ms\":1700000000000,\"source\":\"cli\",\"op\":\"gen\",\"provider\":\"local\",\"model\":\"m\",\"prompt_tokens\":1,\"completion_tokens\":1,\"latency_ms\":10,\"ok\":true}\n";
    std::fs::write(&log_file, original).unwrap();

    for args in [
        &["logs", "--since", "24h", "clear"][..],
        &["logs", "-n", "5", "clear"][..],
        &["logs", "--stats", "clear"][..],
        &["logs", "--since", "24h", "path"][..],
        &["logs", "-n", "5", "path"][..],
        &["logs", "--stats", "path"][..],
    ] {
        let out = mercury(dir.path(), &cfg)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stdout.is_empty());
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("cannot be combined with --limit, --since, or --stats"),
            "`mercury {}` unexpected stderr: {stderr}",
            args.join(" ")
        );
        assert_eq!(
            std::fs::read_to_string(&log_file).unwrap(),
            original,
            "`mercury {}` must not modify or delete the log file",
            args.join(" ")
        );
    }

    // With --json, exits 2 with JSON error envelope and still leaves the log file intact.
    let out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--since", "24h", "clear", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(out.stderr.is_empty());
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["error"]
        .as_str()
        .unwrap()
        .contains("cannot be combined with --limit, --since, or --stats"));
    assert_eq!(std::fs::read_to_string(&log_file).unwrap(), original);
}

#[test]
fn providers_redacts_urls_extra_and_profiles_across_plain_verbose_and_json() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        r#"
default = "secretprov"
fallback = ["secretprov"]

[providers.secretprov]
base_url = "https://alice:supersecretpass@api.example.invalid:8443/v1?api_key=query-secret-val&model=foo#frag"
model = "secret-model"

[providers.secretprov.extra]
steps = 32
api_key = "extra-secret-val"
auth_token = "extra-token-val"

[providers.secretprov.extra.headers]
Authorization = "Bearer nested-secret-val"
X-Region = "us-east"

[providers.secretprov.profiles.fast]
steps = 16
client_secret = "profile-secret-val"
"#,
    );

    let expected_url =
        "https://[REDACTED]@api.example.invalid:8443/v1?api_key=[REDACTED]&model=foo#frag";
    let leaked_values = [
        "alice:supersecretpass",
        "supersecretpass",
        "query-secret-val",
        "extra-secret-val",
        "extra-token-val",
        "nested-secret-val",
        "profile-secret-val",
    ];

    // Plain output redacts base_url while preserving non-secret query params and fragment.
    let plain_out = mercury(dir.path(), &cfg)
        .args(["providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let plain = String::from_utf8(plain_out.stdout).unwrap();
    assert!(
        plain.contains(expected_url),
        "expected redacted URL: {plain}"
    );
    for secret in leaked_values {
        assert!(
            !plain.contains(secret),
            "plain providers leaked {secret}: {plain}"
        );
    }

    // Verbose text output redacts base_url, extra, nested tables, and profile maps.
    let verbose_out = mercury(dir.path(), &cfg)
        .args(["providers", "--verbose"])
        .assert()
        .success()
        .get_output()
        .clone();
    let verbose = String::from_utf8(verbose_out.stdout).unwrap();
    assert!(
        verbose.contains(expected_url),
        "expected redacted URL in verbose output: {verbose}"
    );
    assert!(verbose.contains("steps=32"), "{verbose}");
    assert!(verbose.contains("steps=16"), "{verbose}");
    assert!(verbose.contains("api_key=\"[REDACTED]\""), "{verbose}");
    assert!(verbose.contains("auth_token=\"[REDACTED]\""), "{verbose}");
    assert!(
        verbose.contains("client_secret=\"[REDACTED]\""),
        "{verbose}"
    );
    assert!(verbose.contains("\"X-Region\":\"us-east\""), "{verbose}");
    for secret in leaked_values {
        assert!(
            !verbose.contains(secret),
            "verbose providers leaked {secret}: {verbose}"
        );
    }

    // JSON output preserves schema keys and non-secret values while redacting secrets.
    let json_out = mercury(dir.path(), &cfg)
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let json_raw = String::from_utf8(json_out.stdout).unwrap();
    for secret in leaked_values {
        assert!(
            !json_raw.contains(secret),
            "json providers leaked {secret}: {json_raw}"
        );
    }
    let parsed: Value = serde_json::from_str(&json_raw).unwrap();
    let prov = parsed["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "secretprov")
        .unwrap();
    assert_eq!(prov["base_url"], expected_url);
    assert_eq!(prov["extra"]["steps"], 32);
    assert_eq!(prov["extra"]["api_key"], "[REDACTED]");
    assert_eq!(prov["extra"]["auth_token"], "[REDACTED]");
    assert_eq!(prov["extra"]["headers"]["Authorization"], "[REDACTED]");
    assert_eq!(prov["extra"]["headers"]["X-Region"], "us-east");
    assert_eq!(prov["profile_params"]["fast"]["steps"], 16);
    assert_eq!(
        prov["profile_params"]["fast"]["client_secret"],
        "[REDACTED]"
    );
}

#[test]
fn verbose_http_traces_redact_url_credentials_and_echoed_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let echoed_bearer = "echoed_bearer_token_9999";
    let echoed_sk = "sk-proj-echoedSecretKey123456";
    let echoed_header = "echoed_header_key_8888";
    let body_msg = format!(
        "upstream rejected Authorization: Bearer {echoed_bearer}, key {echoed_sk}, x-api-key: {echoed_header}"
    );
    let stub = Stub::start(move |_, _| (422, json!({"error": {"message": body_msg}})));
    let authed_url = format!(
        "{}?api_key=url-query-secret&model=foo",
        stub.url
            .replacen("http://", "http://traceuser:tracepass@", 1)
    );
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{authed_url}"
model = "stub-dllm"
"#
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .args(["-v", "--json", "gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("mercury: verbose: POST http://[REDACTED]@127.0.0.1:"),
        "POST trace should redact URL userinfo: {stderr}"
    );
    assert!(
        stderr.contains("api_key=[REDACTED]&model=foo"),
        "POST trace should redact secret query param and preserve model=foo: {stderr}"
    );
    assert!(
        stderr.contains("mercury: verbose: HTTP 422 body from `stub`:"),
        "missing verbose HTTP body trace: {stderr}"
    );
    assert!(
        stderr.contains("Bearer [REDACTED]"),
        "verbose body should redact Bearer token: {stderr}"
    );
    assert!(
        stderr.contains("x-api-key: [REDACTED]"),
        "verbose body should redact x-api-key header: {stderr}"
    );
    for secret in [
        "traceuser",
        "tracepass",
        "url-query-secret",
        echoed_bearer,
        echoed_sk,
        echoed_header,
    ] {
        assert!(
            !stderr.contains(secret),
            "verbose stderr leaked {secret}: {stderr}"
        );
    }

    // Connection error traces must also redact URL userinfo and secret query params.
    let closed_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let down_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "down"
fallback = ["down"]
[providers.down]
base_url = "http://connuser:connpass@127.0.0.1:{closed_port}/v1?api_key=conn-query-secret&model=bar"
model = "down-model"
"#
        ),
    );
    let down_out = mercury(dir.path(), &down_cfg)
        .args(["-v", "gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let down_stderr = String::from_utf8(down_out.stderr).unwrap();
    assert!(
        down_stderr.contains(&format!(
            "mercury: verbose: POST http://[REDACTED]@127.0.0.1:{closed_port}/v1?api_key=[REDACTED]&model=bar/chat/completions"
        )),
        "POST trace for connect error missing redacted URL: {down_stderr}"
    );
    assert!(
        down_stderr.contains("mercury: verbose: request to `down` failed:"),
        "missing verbose connect failure trace: {down_stderr}"
    );
    for secret in ["connuser", "connpass", "conn-query-secret"] {
        assert!(
            !down_stderr.contains(secret),
            "connect error stderr leaked {secret}: {down_stderr}"
        );
    }
}

#[test]
fn logs_tilde_path_in_config_and_env_expands_home_and_never_creates_literal_tilde() {
    let dir = tempfile::tempdir().unwrap();
    let fake_home = dir.path().join("home");
    let work_a = dir.path().join("work_a");
    let work_b = dir.path().join("work_b");
    std::fs::create_dir_all(&fake_home).unwrap();
    std::fs::create_dir_all(&work_a).unwrap();
    std::fs::create_dir_all(&work_b).unwrap();
    std::fs::write(fake_home.join("rules.md"), "Always be concise.").unwrap();

    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
instructions_file = "~/rules.md"
[logging]
enabled = true
path = "~/.local/state/mercury/logs.jsonl"
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );
    let expected_log = fake_home
        .join(".local")
        .join("state")
        .join("mercury")
        .join("logs.jsonl");

    // Run from two different working directories; both should write to the same home log file.
    for wd in [&work_a, &work_b] {
        mercury(wd, &cfg)
            .env_remove("MERCURY_LOG_FILE")
            .env("HOME", &fake_home)
            .env("USERPROFILE", &fake_home)
            .args(["gen", "hello"])
            .assert()
            .success();
        assert!(
            !wd.join("~").exists(),
            "literal ./~/ directory was created in {}",
            wd.display()
        );
    }
    assert!(
        expected_log.is_file(),
        "expected {}",
        expected_log.display()
    );

    // `mercury logs path` returns the expanded path.
    let path_out = mercury(&work_a, &cfg)
        .env_remove("MERCURY_LOG_FILE")
        .env("HOME", &fake_home)
        .env("USERPROFILE", &fake_home)
        .args(["logs", "path"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(path_out.stdout).unwrap().trim(),
        expected_log.display().to_string()
    );

    // `mercury logs --json` sees both entries from the shared home file.
    let logs_out = mercury(&work_b, &cfg)
        .env_remove("MERCURY_LOG_FILE")
        .env("HOME", &fake_home)
        .env("USERPROFILE", &fake_home)
        .args(["logs", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let logs_json: Value = serde_json::from_slice(&logs_out.stdout).unwrap();
    assert_eq!(logs_json["entries"].as_array().unwrap().len(), 2);
    assert_eq!(logs_json["total_entries"], 2);

    // `mercury logs clear` removes the expanded file.
    mercury(&work_a, &cfg)
        .env_remove("MERCURY_LOG_FILE")
        .env("HOME", &fake_home)
        .env("USERPROFILE", &fake_home)
        .args(["logs", "clear"])
        .assert()
        .success();
    assert!(!expected_log.exists());

    // `MERCURY_LOG_FILE="~/custom.jsonl"` also expands inside HOME.
    let custom_log = fake_home.join("custom.jsonl");
    mercury(&work_a, &cfg)
        .env("HOME", &fake_home)
        .env("USERPROFILE", &fake_home)
        .env("MERCURY_LOG_FILE", "~/custom.jsonl")
        .args(["gen", "via env"])
        .assert()
        .success();
    assert!(custom_log.is_file());
    assert!(!work_a.join("~").exists());
}

#[test]
fn logs_relative_config_path_resolves_against_config_dir_from_subdirectory() {
    let dir = tempfile::tempdir().unwrap();
    let repo = {
        let dir = dir.path().join("repo");
        std::fs::create_dir_all(&dir).unwrap();
        // On macOS (/var -> /private/var) or any symlinked TMPDIR, the child
        // process's std::env::current_dir() returns the canonical path. Avoid
        // canonicalize on Windows, where it adds a `\\?\` verbatim prefix that
        // std::env::current_dir() does not emit.
        #[cfg(unix)]
        {
            std::fs::canonicalize(&dir).unwrap()
        }
        #[cfg(not(unix))]
        {
            dir
        }
    };
    let subdir = repo.join("src").join("nested");
    std::fs::create_dir_all(&subdir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("ok")));
    std::fs::write(
        repo.join(".mercury.toml"),
        format!(
            r#"default = "stub"
fallback = ["stub"]
[logging]
enabled = true
path = ".mercury/logs.jsonl"
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    )
    .unwrap();

    let expected_log = repo.join(".mercury").join("logs.jsonl");
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
    cmd.current_dir(&subdir)
        .env_remove("MERCURY_LOG_FILE")
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_NO_LOG")
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join("empty-xdg"))
        .args(["gen", "from subdir"])
        .assert()
        .success();

    assert!(
        expected_log.is_file(),
        "expected {}",
        expected_log.display()
    );
    assert!(!subdir.join(".mercury").exists());

    let mut path_cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
    let path_out = path_cmd
        .current_dir(&subdir)
        .env_remove("MERCURY_LOG_FILE")
        .env_remove("MERCURY_CONFIG")
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env("XDG_CONFIG_HOME", dir.path().join("empty-xdg"))
        .args(["logs", "path"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(path_out.stdout).unwrap().trim(),
        expected_log.display().to_string()
    );
}

#[test]
fn logs_tilde_path_without_home_returns_clear_error_without_creating_tilde_dir() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let tilde_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[logging]
path = "~/.local/state/mercury/logs.jsonl"
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );

    let out = mercury(dir.path(), &tilde_cfg)
        .env_remove("MERCURY_LOG_FILE")
        .env_remove("HOME")
        .env_remove("USERPROFILE")
        .args(["logs"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("HOME"), "{stderr}");
    assert!(stderr.contains("USERPROFILE"), "{stderr}");
    assert!(!dir.path().join("~").exists());

    // Also verify MERCURY_LOG_FILE="~/custom.jsonl" fails cleanly without HOME/USERPROFILE.
    let plain_cfg = stub_config(dir.path(), &stub.url);
    let env_out = mercury(dir.path(), &plain_cfg)
        .env("MERCURY_LOG_FILE", "~/custom.jsonl")
        .env_remove("HOME")
        .env_remove("USERPROFILE")
        .args(["logs"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let env_stderr = String::from_utf8(env_out.stderr).unwrap();
    assert!(env_stderr.contains("MERCURY_LOG_FILE"), "{env_stderr}");
    assert!(env_stderr.contains("HOME"), "{env_stderr}");
    assert!(!dir.path().join("~").exists());
}

#[test]
fn logs_diagnostics_text_stderr_and_json_cover_all_states() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("diag.jsonl");
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Missing file
    let missing_txt = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(missing_txt.stdout)
        .unwrap()
        .contains("does not exist"));
    for args in [&["logs", "--json"][..], &["logs", "--stats", "--json"][..]] {
        let out = mercury(dir.path(), &cfg)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(args)
            .assert()
            .success()
            .get_output()
            .clone();
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["logging_enabled"], true);
        assert_eq!(v["exists"], false);
        assert_eq!(v["total_entries"], 0);
        assert_eq!(v["skipped_lines"], 0);
        assert_eq!(v["empty_reason"], "file_missing");
    }

    // 2. Disabled logging (--no-log)
    let disabled_txt = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["--no-log", "logs", "--stats"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(disabled_txt.stdout)
        .unwrap()
        .contains("logging is disabled"));
    let disabled_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["--no-log", "logs", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let disabled_json: Value = serde_json::from_slice(&disabled_json_out.stdout).unwrap();
    assert_eq!(disabled_json["logging_enabled"], false);
    assert_eq!(disabled_json["exists"], false);
    assert_eq!(disabled_json["empty_reason"], "logging_disabled");

    // 3. Empty file
    std::fs::write(&log_file, "").unwrap();
    let empty_txt = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(empty_txt.stdout)
        .unwrap()
        .contains("is empty"));
    let empty_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--stats", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let empty_json: Value = serde_json::from_slice(&empty_json_out.stdout).unwrap();
    assert_eq!(empty_json["exists"], true);
    assert_eq!(empty_json["total_entries"], 0);
    assert_eq!(empty_json["skipped_lines"], 0);
    assert_eq!(empty_json["empty_reason"], "empty_file");

    // 4. All-corrupt file (must remain read-only)
    let corrupt_raw = "not-json\n{\"broken\":true}\n";
    std::fs::write(&log_file, corrupt_raw).unwrap();
    let corrupt_txt = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(corrupt_txt.stdout)
        .unwrap()
        .contains("skipped 2 malformed JSONL line(s)"));
    assert_eq!(std::fs::read_to_string(&log_file).unwrap(), corrupt_raw);
    let corrupt_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let corrupt_json: Value = serde_json::from_slice(&corrupt_json_out.stdout).unwrap();
    assert_eq!(corrupt_json["exists"], true);
    assert_eq!(corrupt_json["total_entries"], 0);
    assert_eq!(corrupt_json["skipped_lines"], 2);
    assert_eq!(corrupt_json["empty_reason"], "all_corrupt");

    // 5. Mixed valid + corrupt lines
    let valid_line = json!({
        "timestamp": "2026-12-18T12:00:00.000Z",
        "source": "cli",
        "provider": "stub",
        "model": "stub-dllm",
        "diffusion": true,
        "latency_ms": 42,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cost_usd": 0.001,
        "status": "ok"
    })
    .to_string();
    let mixed_raw = format!("{corrupt_raw}{valid_line}\n");
    std::fs::write(&log_file, &mixed_raw).unwrap();

    // Text mode prints stderr warning alongside valid output.
    let mixed_txt = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(mixed_txt.stdout)
        .unwrap()
        .contains("stub/stub-dllm"));
    assert!(String::from_utf8(mixed_txt.stderr)
        .unwrap()
        .contains("skipped 2 malformed JSONL line(s)"));

    // --quiet suppresses stderr warning.
    let mixed_quiet = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["--quiet", "logs"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(mixed_quiet.stderr.is_empty());

    // --json and --stats --json suppress stderr warning, omit empty_reason, and report skipped_lines.
    for args in [&["logs", "--json"][..], &["logs", "--stats", "--json"][..]] {
        let out = mercury(dir.path(), &cfg)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(args)
            .assert()
            .success()
            .get_output()
            .clone();
        assert!(out.stderr.is_empty(), "unexpected stderr for {args:?}");
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["logging_enabled"], true);
        assert_eq!(v["exists"], true);
        assert_eq!(v["total_entries"], 1);
        assert_eq!(v["skipped_lines"], 2);
        assert!(v.get("empty_reason").is_none(), "{v}");
    }
    assert_eq!(std::fs::read_to_string(&log_file).unwrap(), mixed_raw);

    // 6. Filter miss shows matched/total counts and `empty_reason: "no_matches"`.
    let miss_txt = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--provider", "other"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(miss_txt.stdout)
        .unwrap()
        .contains("0 of 1"));
    let miss_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--provider", "other", "--stats", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let miss_json: Value = serde_json::from_slice(&miss_json_out.stdout).unwrap();
    assert_eq!(miss_json["total_entries"], 1);
    assert_eq!(miss_json["skipped_lines"], 2);
    assert_eq!(miss_json["total"]["calls"], 0);
    assert_eq!(miss_json["empty_reason"], "no_matches");
}

#[test]
fn doctor_and_gen_redact_base_url_credentials_in_json_and_logs() {
    fn cred_url(stub_url: &str) -> String {
        let addr = stub_url
            .strip_prefix("http://")
            .expect("stub url has http:// prefix");
        format!(
            "http://alice:supersecret99@{addr}?api_key=querysecret88&token=toksecret77&model=stub"
        )
    }

    fn assert_no_leaks(text: &str) {
        for secret in ["alice", "supersecret99", "querysecret88", "toksecret77"] {
            assert!(
                !text.contains(secret),
                "unexpectedly leaked `{secret}` in:\n{text}"
            );
        }
    }

    // 1. doctor --json on healthy provider redacts base_url while preserving non-secret query params.
    let dir = tempfile::tempdir().unwrap();
    let ok_stub = Stub::start(|_, _| (200, reply("ok")));
    let ok_cfg = stub_config(dir.path(), &cred_url(&ok_stub.url));
    let out = mercury(dir.path(), &ok_cfg)
        .args(["doctor", "--provider", "stub", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert_no_leaks(&stdout);
    let doc: Value = serde_json::from_str(&stdout).unwrap();
    let base_url = doc["providers"][0]["base_url"].as_str().unwrap();
    assert!(base_url.starts_with("http://[REDACTED]@127.0.0.1:"));
    assert!(base_url.contains("api_key=[REDACTED]"));
    assert!(base_url.contains("token=[REDACTED]"));
    assert!(base_url.contains("model=stub"));

    // 2. doctor --json and gen --json on HTTP 404 redact base_url in JSON output and logs.jsonl.
    let stub_404 = Stub::start(|_, _| (404, json!({"error": {"message": "model not found"}})));
    let cfg_404 = stub_config(dir.path(), &cred_url(&stub_404.url));
    let log_404 = dir.path().join("logs-404.jsonl");

    let doc_404_out = mercury(dir.path(), &cfg_404)
        .args(["doctor", "--provider", "stub", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let doc_404_stdout = String::from_utf8(doc_404_out.stdout).unwrap();
    assert_no_leaks(&doc_404_stdout);
    let doc_404: Value = serde_json::from_str(&doc_404_stdout).unwrap();
    assert_eq!(doc_404["providers"][0]["status"], "error");
    assert!(doc_404["providers"][0]["detail"]
        .as_str()
        .unwrap()
        .contains("http://[REDACTED]@127.0.0.1:"));

    let gen_404_out = mercury(dir.path(), &cfg_404)
        .env("MERCURY_LOG_FILE", &log_404)
        .args(["--json", "gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let gen_404_stdout = String::from_utf8(gen_404_out.stdout).unwrap();
    assert_no_leaks(&gen_404_stdout);
    let gen_404: Value = serde_json::from_str(&gen_404_stdout).unwrap();
    let gen_404_err = gen_404["error"].as_str().unwrap();
    assert!(gen_404_err.contains("http://[REDACTED]@127.0.0.1:"));
    assert!(gen_404_err.contains("api_key=[REDACTED]"));
    assert!(gen_404_err.contains("token=[REDACTED]"));
    assert!(gen_404_err.contains("model=stub"));

    let log_404_raw = std::fs::read_to_string(&log_404).unwrap();
    assert_no_leaks(&log_404_raw);
    let log_404_entry: Value = serde_json::from_str(log_404_raw.lines().next().unwrap()).unwrap();
    assert!(log_404_entry["error"]
        .as_str()
        .unwrap()
        .contains("http://[REDACTED]@127.0.0.1:"));

    // 3. doctor --json and gen --json on malformed response (empty choices) redact base_url and logs.jsonl.
    let stub_bad = Stub::start(|_, _| (200, json!({"choices": []})));
    let cfg_bad = stub_config(dir.path(), &cred_url(&stub_bad.url));
    let log_bad = dir.path().join("logs-malformed.jsonl");

    let doc_bad_out = mercury(dir.path(), &cfg_bad)
        .args(["doctor", "--provider", "stub", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let doc_bad_stdout = String::from_utf8(doc_bad_out.stdout).unwrap();
    assert_no_leaks(&doc_bad_stdout);
    let doc_bad: Value = serde_json::from_str(&doc_bad_stdout).unwrap();
    assert!(doc_bad["providers"][0]["detail"]
        .as_str()
        .unwrap()
        .contains("http://[REDACTED]@127.0.0.1:"));

    let gen_bad_out = mercury(dir.path(), &cfg_bad)
        .env("MERCURY_LOG_FILE", &log_bad)
        .args(["--json", "gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let gen_bad_stdout = String::from_utf8(gen_bad_out.stdout).unwrap();
    assert_no_leaks(&gen_bad_stdout);
    let gen_bad: Value = serde_json::from_str(&gen_bad_stdout).unwrap();
    let gen_bad_err = gen_bad["error"].as_str().unwrap();
    assert!(gen_bad_err.contains("http://[REDACTED]@127.0.0.1:"));
    assert!(gen_bad_err.contains("model=stub"));

    let log_bad_raw = std::fs::read_to_string(&log_bad).unwrap();
    assert_no_leaks(&log_bad_raw);
    let log_bad_entry: Value = serde_json::from_str(log_bad_raw.lines().next().unwrap()).unwrap();
    assert!(log_bad_entry["error"]
        .as_str()
        .unwrap()
        .contains("http://[REDACTED]@127.0.0.1:"));
}

#[test]
fn preflight_validators_reject_invalid_max_cost_extra_batch_marker_and_provider_config() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("a.rs");
    std::fs::write(&target, "fn main() {\n    // MERCURY:FILL\n}\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Invalid --max-cost values exit 2 before provider calls (plain + --json, gen + bench).
    for bad in ["inf", "-inf", "nan", "0", "-1"] {
        for sub in [["gen", "hi"].as_slice(), ["bench"].as_slice()] {
            let mut plain_args = vec!["--max-cost", bad];
            plain_args.extend_from_slice(sub);
            let plain = mercury(dir.path(), &cfg)
                .args(&plain_args)
                .assert()
                .code(2)
                .get_output()
                .clone();
            let stderr = String::from_utf8(plain.stderr).unwrap();
            assert!(
                stderr.contains("finite number greater than 0"),
                "plain {plain_args:?}: {stderr}"
            );

            let mut json_args = vec!["--json", "--max-cost", bad];
            json_args.extend_from_slice(sub);
            let json_out = mercury(dir.path(), &cfg)
                .args(&json_args)
                .assert()
                .code(2)
                .get_output()
                .clone();
            assert!(json_out.stderr.is_empty(), "json {json_args:?}");
            let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
            assert_eq!(v["ok"], false);
            assert!(
                v["error"]
                    .as_str()
                    .unwrap()
                    .contains("finite number greater than 0"),
                "json {json_args:?}: {v}"
            );
        }
    }

    // 2. Empty or whitespace-only batch fill marker fails during parsing with exit 2 and 0 peer calls.
    for marker in ["", "   "] {
        let batch_input = format!(
            "{}\n{}\n",
            json!({"id": "peer", "op": "gen", "prompt": "do not run"}),
            json!({"id": "bad_fill", "op": "fill", "file": target, "marker": marker})
        );
        let plain = mercury(dir.path(), &cfg)
            .args(["batch"])
            .write_stdin(batch_input.clone())
            .assert()
            .code(2)
            .get_output()
            .clone();
        let stderr = String::from_utf8(plain.stderr).unwrap();
        assert!(stderr.contains("batch line 2"), "got: {stderr}");
        assert!(stderr.contains("marker"), "got: {stderr}");

        let json_out = mercury(dir.path(), &cfg)
            .args(["--json", "batch"])
            .write_stdin(batch_input)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(json_out.stderr.is_empty());
        let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        let err_msg = v["error"].as_str().unwrap();
        assert!(err_msg.contains("batch line 2"), "got: {v}");
        assert!(err_msg.contains("marker"), "got: {v}");
    }

    // 3. Empty --extra keys exit 2 with usage error naming --extra.
    for bad in ["=1", " =1"] {
        let plain = mercury(dir.path(), &cfg)
            .args(["--extra", bad, "gen", "hi"])
            .assert()
            .code(2)
            .get_output()
            .clone();
        let stderr = String::from_utf8(plain.stderr).unwrap();
        assert!(stderr.contains("--extra"), "got: {stderr}");

        let json_out = mercury(dir.path(), &cfg)
            .args(["--json", "--extra", bad, "gen", "hi"])
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(json_out.stderr.is_empty());
        let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert!(v["error"].as_str().unwrap().contains("--extra"), "got: {v}");
    }

    // Confirm zero HTTP requests were ever sent to the stub across all invalid CLI/batch inputs.
    assert_eq!(stub.requests.lock().unwrap().len(), 0);

    // 4. Provider config timeout_secs = 0 and negative/non-finite prices fail at Config::load (exit 1).
    let bad_configs = [
        (
            "zero_timeout",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\ntimeout_secs = 0\n",
            "timeout_secs",
        ),
        (
            "neg_price_in",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\nprice_in_per_mtok = -0.5\n",
            "price_in_per_mtok",
        ),
        (
            "nan_price_in",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\nprice_in_per_mtok = nan\n",
            "price_in_per_mtok",
        ),
        (
            "inf_price_in",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\nprice_in_per_mtok = inf\n",
            "price_in_per_mtok",
        ),
        (
            "neg_price_out",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\nprice_out_per_mtok = -1.0\n",
            "price_out_per_mtok",
        ),
        (
            "nan_price_out",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\nprice_out_per_mtok = nan\n",
            "price_out_per_mtok",
        ),
        (
            "inf_price_out",
            "[providers.custom]\nbase_url = \"https://example.com/v1\"\nmodel = \"m\"\nprice_out_per_mtok = inf\n",
            "price_out_per_mtok",
        ),
    ];

    for (name, body, field) in bad_configs {
        let cfg_path = dir.path().join(format!("{name}.toml"));
        std::fs::write(&cfg_path, body).unwrap();
        let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(dir.path())
            .env_remove("MERCURY_CONFIG")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("MERCURY_LOCAL_URL")
            .args([
                "--json",
                "--config",
                cfg_path.to_str().unwrap(),
                "config",
                "show",
            ])
            .assert()
            .code(1)
            .get_output()
            .clone();
        assert!(out.stderr.is_empty(), "{name}");
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["ok"], false, "{name}: {v}");
        let msg = v["error"].as_str().unwrap();
        assert!(msg.contains("custom"), "{name}: {msg}");
        assert!(msg.contains(field), "{name}: {msg}");
    }

    // Valid boundary: 0.0 pricing and timeout_secs = 1 load cleanly.
    let ok_cfg = dir.path().join("free_local.toml");
    std::fs::write(
        &ok_cfg,
        "[providers.custom]\nbase_url = \"http://127.0.0.1:30000/v1\"\nmodel = \"m\"\ntimeout_secs = 1\nprice_in_per_mtok = 0.0\nprice_out_per_mtok = 0.0\n",
    )
    .unwrap();
    let ok_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .args([
            "--json",
            "--config",
            ok_cfg.to_str().unwrap(),
            "config",
            "show",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(v["providers"]["custom"]["timeout_secs"], 1);
    assert_eq!(v["providers"]["custom"]["price_in_per_mtok"], 0.0);
    assert_eq!(v["providers"]["custom"]["price_out_per_mtok"], 0.0);
}

#[test]
fn init_mcp_discovers_custom_provider_keys_and_runtime_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let project_cfg = dir.path().join(".mercury.toml");
    std::fs::write(
        &project_cfg,
        r#"default = "custom"

[providers.custom]
base_url = "https://custom.example.com/v1"
model = "custom-model"
api_key_env = "CUSTOM_PROVIDER_API_KEY"

[providers.gateway]
base_url = "https://gateway.example.com/v1"
model = "gateway-model"
api_key_env = "CORP_AUTH_TOKEN"
"#,
    )
    .unwrap();

    let custom_key = "sk-custom-provider-secret-value";
    let corp_token = "tok-corp-auth-secret-value";

    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("ZENMUX_API_KEY")
            .env("OPENROUTER_API_KEY", "")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG")
            .env("CUSTOM_PROVIDER_API_KEY", custom_key)
            .env("CORP_AUTH_TOKEN", corp_token)
            .env("MERCURY_PROVIDER", "custom")
            .env("MERCURY_MODEL", "override-model")
            .env("MERCURY_PROFILE", "fast");
        cmd
    };

    // 1. --dry-run --json includes custom provider keys and MERCURY_* overrides,
    //    omits empty variables, and never leaks secret values.
    let dry_json_out = make_cmd()
        .args(["init", "--mcp", "claude", "--dry-run", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_json_text = String::from_utf8(dry_json_out.stdout).unwrap();
    assert!(!dry_json_text.contains(custom_key));
    assert!(!dry_json_text.contains(corp_token));
    let dry_json: Value = serde_json::from_str(&dry_json_text).unwrap();
    assert_eq!(dry_json["ok"], true);
    assert_eq!(
        dry_json["env_keys"],
        json!([
            "CORP_AUTH_TOKEN",
            "CUSTOM_PROVIDER_API_KEY",
            "MERCURY_MODEL",
            "MERCURY_PROFILE",
            "MERCURY_PROVIDER",
        ])
    );

    // 2. Project-scoped Claude (.mcp.json) references non-_API_KEY secrets as ${NAME}
    //    and keeps MERCURY_* overrides literal.
    make_cmd()
        .args(["init", "--mcp", "claude"])
        .assert()
        .success();
    let claude_local = dir.path().join(".mcp.json");
    let claude_raw = std::fs::read_to_string(&claude_local).unwrap();
    assert!(!claude_raw.contains(custom_key));
    assert!(!claude_raw.contains(corp_token));
    let claude_json: Value = serde_json::from_str(&claude_raw).unwrap();
    assert_eq!(
        claude_json["mcpServers"]["mercury"]["env"]["CUSTOM_PROVIDER_API_KEY"],
        "${CUSTOM_PROVIDER_API_KEY}"
    );
    assert_eq!(
        claude_json["mcpServers"]["mercury"]["env"]["CORP_AUTH_TOKEN"],
        "${CORP_AUTH_TOKEN}"
    );
    assert_eq!(
        claude_json["mcpServers"]["mercury"]["env"]["MERCURY_PROVIDER"],
        "custom"
    );
    assert_eq!(
        claude_json["mcpServers"]["mercury"]["env"]["MERCURY_MODEL"],
        "override-model"
    );
    assert_eq!(
        claude_json["mcpServers"]["mercury"]["env"]["MERCURY_PROFILE"],
        "fast"
    );

    // 3. Project-scoped Cursor (.cursor/mcp.json) references non-_API_KEY secrets as ${env:NAME}.
    make_cmd()
        .args(["init", "--mcp", "cursor"])
        .assert()
        .success();
    let cursor_local = dir.path().join(".cursor").join("mcp.json");
    let cursor_raw = std::fs::read_to_string(&cursor_local).unwrap();
    assert!(!cursor_raw.contains(custom_key));
    assert!(!cursor_raw.contains(corp_token));
    let cursor_json: Value = serde_json::from_str(&cursor_raw).unwrap();
    assert_eq!(
        cursor_json["mcpServers"]["mercury"]["env"]["CUSTOM_PROVIDER_API_KEY"],
        "${env:CUSTOM_PROVIDER_API_KEY}"
    );
    assert_eq!(
        cursor_json["mcpServers"]["mercury"]["env"]["CORP_AUTH_TOKEN"],
        "${env:CORP_AUTH_TOKEN}"
    );
    assert_eq!(
        cursor_json["mcpServers"]["mercury"]["env"]["MERCURY_PROVIDER"],
        "custom"
    );

    // 4. Codex (~/.codex/config.toml) redacts custom secrets in --dry-run diffs
    //    and writes literal values on apply.
    let codex_dry = make_cmd()
        .args(["init", "--mcp", "codex", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let codex_dry_stdout = String::from_utf8(codex_dry.stdout).unwrap();
    assert!(!codex_dry_stdout.contains(custom_key));
    assert!(!codex_dry_stdout.contains(corp_token));
    assert!(codex_dry_stdout.contains("CORP_AUTH_TOKEN"));
    assert!(codex_dry_stdout.contains("<redacted>"));

    make_cmd()
        .args(["init", "--mcp", "codex"])
        .assert()
        .success();
    let codex_cfg = home.join(".codex").join("config.toml");
    let codex_parsed: toml::Table =
        toml::from_str(&std::fs::read_to_string(&codex_cfg).unwrap()).unwrap();
    assert_eq!(
        codex_parsed["mcp_servers"]["mercury"]["env"]["CORP_AUTH_TOKEN"].as_str(),
        Some(corp_token)
    );
    assert_eq!(
        codex_parsed["mcp_servers"]["mercury"]["env"]["CUSTOM_PROVIDER_API_KEY"].as_str(),
        Some(custom_key)
    );
    assert_eq!(
        codex_parsed["mcp_servers"]["mercury"]["env"]["MERCURY_PROVIDER"].as_str(),
        Some("custom")
    );

    // 5. Claude --global (~/.claude.json) redacts custom secrets in --dry-run diffs
    //    and writes literal values on apply.
    let global_dry = make_cmd()
        .args(["init", "--mcp", "claude", "--global", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let global_dry_stdout = String::from_utf8(global_dry.stdout).unwrap();
    assert!(!global_dry_stdout.contains(custom_key));
    assert!(!global_dry_stdout.contains(corp_token));
    assert!(global_dry_stdout.contains("<redacted>"));

    make_cmd()
        .args(["init", "--mcp", "claude", "--global"])
        .assert()
        .success();
    let claude_global: Value =
        serde_json::from_str(&std::fs::read_to_string(home.join(".claude.json")).unwrap()).unwrap();
    assert_eq!(
        claude_global["mcpServers"]["mercury"]["env"]["CORP_AUTH_TOKEN"],
        corp_token
    );
    assert_eq!(
        claude_global["mcpServers"]["mercury"]["env"]["CUSTOM_PROVIDER_API_KEY"],
        custom_key
    );

    // 6. MERCURY_CONFIG is forwarded along with providers loaded from that file.
    let external_dir = tempfile::tempdir().unwrap();
    let external_cfg = external_dir.path().join("custom.toml");
    std::fs::write(
        &external_cfg,
        r#"[providers.ext]
base_url = "https://ext.example.com/v1"
model = "ext-model"
api_key_env = "EXT_SERVICE_TOKEN"
"#,
    )
    .unwrap();
    let ext_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(external_dir.path())
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("MERCURY_LOCAL_MODEL")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_PROFILE")
        .env("MERCURY_CONFIG", &external_cfg)
        .env("EXT_SERVICE_TOKEN", "ext-secret-value")
        .args(["init", "--mcp", "claude", "--dry-run", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let ext_json: Value = serde_json::from_slice(&ext_out.stdout).unwrap();
    assert_eq!(
        ext_json["env_keys"],
        json!(["EXT_SERVICE_TOKEN", "MERCURY_CONFIG"])
    );
}

#[test]
fn init_mcp_fails_on_invalid_config_while_plain_init_still_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let cfg_path = dir.path().join(".mercury.toml");
    std::fs::write(&cfg_path, "this is not valid = [ toml\n").unwrap();

    let mcp_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("MERCURY_CONFIG")
        .args(["init", "--mcp", "claude", "--dry-run"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(mcp_out.stderr).unwrap();
    assert!(
        stderr.contains(".mercury.toml"),
        "expected parse error referencing config file, got: {stderr}"
    );

    // Plain `mercury init --force` without `--mcp` bypasses Config::load and succeeds.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("MERCURY_CONFIG")
        .args(["init", "--force"])
        .assert()
        .success();
    let starter = std::fs::read_to_string(&cfg_path).unwrap();
    assert!(starter.contains("default = \"auto\""));
}

#[test]
fn mcp_concurrent_multi_file_fill_respects_concurrency_cap() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let cap = 4usize;
    let dir = tempfile::tempdir().unwrap();
    let mut files = Vec::new();
    for f in 0..4usize {
        let path = dir.path().join(format!("m{f}.rs"));
        let mut src = String::from("fn run() {\n");
        for m in 0..4usize {
            src.push_str(&format!("    // MERCURY:FILL mcp_{f}_{m}\n"));
        }
        src.push_str("}\n");
        std::fs::write(&path, src).unwrap();
        files.push(path);
    }

    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let rate_limited = Arc::new(AtomicUsize::new(0));
    let in_flight_bg = Arc::clone(&in_flight);
    let peak_bg = Arc::clone(&peak);
    let rate_limited_bg = Arc::clone(&rate_limited);

    let stub = Stub::start_concurrent(move |_req, _n| {
        let cur = in_flight_bg.fetch_add(1, Ordering::SeqCst) + 1;
        peak_bg.fetch_max(cur, Ordering::SeqCst);
        if cur > cap {
            rate_limited_bg.fetch_add(1, Ordering::SeqCst);
            in_flight_bg.fetch_sub(1, Ordering::SeqCst);
            return (
                429,
                json!({ "error": { "message": "concurrency limit exceeded" } }),
            );
        }
        thread::sleep(Duration::from_millis(35));
        in_flight_bg.fetch_sub(1, Ordering::SeqCst);
        (200, reply("```rust\nlet filled = 1;\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Dispatch 4 concurrent multi-file mercury_fill tool calls (each 2 files x 4 markers = 32 calls).
    // Without a shared server-wide semaphore, nested MCP x file x marker pools would exceed `cap`.
    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mercury_fill", "arguments": {"files": [files[0], files[1]]}}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mercury_fill", "arguments": {"files": [files[2], files[3]]}}}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mercury_fill", "arguments": {"files": [files[0], files[2]]}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "mercury_fill", "arguments": {"files": [files[1], files[3]]}}}),
    ];
    let mut stdin = String::new();
    for req in &requests {
        stdin.push_str(&req.to_string());
        stdin.push('\n');
    }

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "4", "mcp"])
        .write_stdin(stdin)
        .assert()
        .success()
        .get_output()
        .clone();

    let responses: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("valid JSON-RPC response"))
        .collect();
    assert_eq!(responses.len(), 5, "expected 5 JSON-RPC responses");
    for resp in responses.iter().filter(|r| r["id"] != 1) {
        assert_eq!(
            resp["result"]["isError"], false,
            "mercury_fill tool call failed: {resp}"
        );
    }

    assert_eq!(
        rate_limited.load(Ordering::SeqCst),
        0,
        "concurrent MCP mercury_fill calls exceeded concurrency cap {cap}"
    );
    let observed_peak = peak.load(Ordering::SeqCst);
    assert!(
        observed_peak <= cap,
        "peak in-flight {observed_peak} exceeded cap {cap}"
    );
    assert!(
        observed_peak >= 2,
        "expected concurrent MCP execution, got peak={observed_peak}"
    );
    assert_eq!(stub.count(), 32);
}

#[test]
fn global_flag_capabilities_scope_help_completions_and_runtime_while_allowing_env() {
    let fish = String::from_utf8(
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(["completions", "fish"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();

    // Spot-check extended flags across --help and fish completions.
    let help_checks: &[(&[&str], &[&str], &[&str])] = &[
        (
            &["completions"],
            &["--config"],
            &[
                "--provider",
                "--model",
                "--json",
                "--quiet",
                "--verbose",
                "--max-cost",
                "--concurrency",
                "--temperature",
                "--extra",
                "--profile",
                "--color",
                "--dry-run",
                "--no-log",
            ],
        ),
        (
            &["providers"],
            &["--provider", "--config", "--json", "--verbose"],
            &[
                "--model",
                "--quiet",
                "--max-cost",
                "--concurrency",
                "--temperature",
                "--extra",
                "--profile",
                "--color",
                "--dry-run",
                "--no-log",
            ],
        ),
        (
            &["doctor"],
            &[
                "--provider",
                "--model",
                "--config",
                "--json",
                "--quiet",
                "--verbose",
                "--concurrency",
                "--extra",
                "--profile",
            ],
            &[
                "--max-cost",
                "--temperature",
                "--color",
                "--dry-run",
                "--no-log",
            ],
        ),
        (
            &["init"],
            &["--config", "--json", "--quiet", "--color", "--dry-run"],
            &[
                "--provider",
                "--model",
                "--verbose",
                "--max-cost",
                "--concurrency",
                "--temperature",
                "--extra",
                "--profile",
                "--no-log",
            ],
        ),
        (
            &["gen"],
            &["--provider", "--model", "--temperature", "--no-log"],
            &["--concurrency", "--color"],
        ),
    ];

    for &(cmd_path, expected_present, expected_absent) in help_checks {
        let mut args = cmd_path.to_vec();
        args.push("--help");
        let help = String::from_utf8(
            assert_cmd::cargo::cargo_bin_cmd!("mercury")
                .args(&args)
                .assert()
                .success()
                .get_output()
                .stdout
                .clone(),
        )
        .unwrap();
        let flags = parse_help_long_flags(&help);
        let label = cmd_path.join(" ");
        let fish_needle = format!("__fish_mercury_using_subcommand {label}\"");
        for &flag in expected_present {
            assert!(
                flags.contains(&flag.to_string()),
                "`mercury {label} --help` missing expected flag {flag}"
            );
            let long_name = flag.trim_start_matches("--");
            let fish_flag = format!(" -l {long_name} ");
            assert!(
                fish.lines()
                    .any(|line| line.contains(&fish_needle) && line.contains(&fish_flag)),
                "fish completion for `{label}` missing {flag}"
            );
        }
        for &flag in expected_absent {
            assert!(
                !flags.contains(&flag.to_string()),
                "`mercury {label} --help` unexpectedly advertised {flag}"
            );
            let long_name = flag.trim_start_matches("--");
            let fish_flag = format!(" -l {long_name} ");
            assert!(
                !fish
                    .lines()
                    .any(|line| line.contains(&fish_needle) && line.contains(&fish_flag)),
                "fish completion for `{label}` unexpectedly advertised {flag}"
            );
        }
    }

    // Explicit unsupported flags exit 2 (before or after subcommand).
    for args in [
        &["completions", "bash", "--temperature", "0.2"][..],
        &["--temperature", "0.2", "completions", "bash"][..],
        &["providers", "--color", "always"][..],
        &["gen", "--concurrency", "2", "hi"][..],
        &["doctor", "--max-cost", "0.5"][..],
    ] {
        let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .args(args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        assert!(out.stdout.is_empty());
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("is not supported for"),
            "`mercury {}` unexpected stderr: {stderr}",
            args.join(" ")
        );
    }

    // Unsupported flag with --json emits pretty-printed JSON error envelope on stdout.
    let json_err = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args(["providers", "--temperature", "0.2", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(json_err.stderr.is_empty());
    let json_raw = String::from_utf8(json_err.stdout).unwrap();
    assert!(
        json_raw.contains("\n  \"ok\": false"),
        "expected pretty-printed JSON error, got:\n{json_raw}"
    );
    let parsed: Value = serde_json::from_str(&json_raw).unwrap();
    assert_eq!(parsed["ok"], false);
    assert!(parsed["error"]
        .as_str()
        .unwrap()
        .contains("--temperature is not supported for `providers`"));

    // Ambient environment variables do not break unrelated subcommands.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .env("MERCURY_PROVIDER", "zenmux")
        .env("MERCURY_MODEL", "custom-model")
        .env("MERCURY_PROFILE", "fast")
        .env("MERCURY_VERBOSE", "1")
        .args(["completions", "bash"])
        .assert()
        .success();
}

#[test]
fn providers_honors_provider_filter_and_rejects_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        r#"default = "alpha"
fallback = ["alpha", "beta"]
[providers.alpha]
base_url = "http://127.0.0.1:9/v1"
model = "alpha-model"
[providers.beta]
base_url = "http://127.0.0.1:9/v1"
model = "beta-model"
"#,
    );

    let plain = mercury(dir.path(), &cfg)
        .args(["providers", "-p", "beta"])
        .assert()
        .success()
        .get_output()
        .clone();
    let plain_stdout = String::from_utf8(plain.stdout).unwrap();
    assert!(plain_stdout.contains("beta-model"), "{plain_stdout}");
    assert!(!plain_stdout.contains("alpha-model"), "{plain_stdout}");

    let json_out = mercury(dir.path(), &cfg)
        .args(["providers", "--provider", "alpha", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    let names: Vec<&str> = body["providers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["alpha"]);

    let bad = mercury(dir.path(), &cfg)
        .args(["providers", "-p", "nope", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let bad_raw = String::from_utf8(bad.stdout).unwrap();
    assert!(bad_raw.contains("\n  \"ok\": false"), "{bad_raw}");
    let bad_json: Value = serde_json::from_str(&bad_raw).unwrap();
    assert!(bad_json["error"]
        .as_str()
        .unwrap()
        .contains("unknown provider `nope`"));
}

#[test]
fn doctor_honors_concurrency_and_quiet() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let a1 = Arc::clone(&active);
    let p1 = Arc::clone(&peak);
    let stub = Stub::start_concurrent(move |_, _| {
        let now = a1.fetch_add(1, Ordering::SeqCst) + 1;
        p1.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(80));
        a1.fetch_sub(1, Ordering::SeqCst);
        (200, reply("ok"))
    });

    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["p1", "p2", "p3"]
[providers.p1]
base_url = "{url}"
model = "m1"
[providers.p2]
base_url = "{url}"
model = "m2"
[providers.p3]
base_url = "{url}"
model = "m3"
"#,
            url = stub.url
        ),
    );

    let out = mercury(dir.path(), &cfg)
        .args(["doctor", "-j", "1", "-q"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        !stdout.contains("config files:"),
        "doctor -q should suppress config header, got:\n{stdout}"
    );
    assert!(stdout.contains("p1") && stdout.contains("p2") && stdout.contains("p3"));
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "doctor -j 1 must bound concurrent probes to 1"
    );

    // When no provider answers, doctor -q suppresses setup hints while exiting 1.
    let empty_cfg = write_config(dir.path(), "default = \"auto\"\nfallback = []\n");
    let fail_out = mercury(dir.path(), &empty_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["doctor", "-q"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let fail_stdout = String::from_utf8(fail_out.stdout).unwrap();
    assert!(!fail_stdout.contains("config files:"), "{fail_stdout}");
    assert!(
        !fail_stdout.contains("No provider answered. Quickest fixes:"),
        "doctor -q should suppress setup hints, got:\n{fail_stdout}"
    );
}

#[test]
fn edit_and_fill_quiet_suppresses_status_lines_but_keeps_errors() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn foo() {}\n").unwrap();
    std::fs::write(dir.path().join("b.rs"), "fn same() {}\n").unwrap();
    std::fs::write(
        dir.path().join("c.rs"),
        "fn f() {\n    // MERCURY:FILL return 1\n}\n",
    )
    .unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("fn foo()") {
            (200, reply("```rust\nfn bar() {}\n```"))
        } else if prompt.contains("fn same()") {
            (200, reply("```rust\nfn same() {}\n```"))
        } else {
            (200, reply("```rust\n    1\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let pass_cmd = if cfg!(windows) { "exit /b 0" } else { "true" };
    let fail_cmd = if cfg!(windows) { "exit /b 1" } else { "false" };

    // edit -w -q --verify <pass>: suppresses wrote, no change, and verify passed on stderr.
    let edit_out = mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "b.rs",
            "-i",
            "rename foo to bar",
            "-w",
            "-q",
            "--verify",
            pass_cmd,
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(
        edit_out.stderr.is_empty(),
        "edit -w -q with passing verify should leave stderr empty, got: {:?}",
        String::from_utf8_lossy(&edit_out.stderr)
    );

    // fill -w -q --verify <pass>: suppresses wrote and verify passed on stderr.
    let fill_out = mercury(dir.path(), &cfg)
        .args(["fill", "c.rs", "-w", "-q", "--verify", pass_cmd])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(
        fill_out.stderr.is_empty(),
        "fill -w -q with passing verify should leave stderr empty, got: {:?}",
        String::from_utf8_lossy(&fill_out.stderr)
    );

    // edit -q with failing verify still prints verify failure to stderr and exits 3.
    std::fs::write(dir.path().join("a.rs"), "fn foo() {}\n").unwrap();
    let fail_out = mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "-i",
            "rename foo to bar",
            "-w",
            "-q",
            "--verify",
            fail_cmd,
        ])
        .assert()
        .code(3)
        .get_output()
        .clone();
    let fail_stderr = String::from_utf8(fail_out.stderr).unwrap();
    assert!(
        fail_stderr.contains("verify FAILED"),
        "quiet mode must still print verify failures, got:\n{fail_stderr}"
    );
    assert!(
        !fail_stderr.contains("mercury: reverted"),
        "quiet mode should suppress reverted status line, got:\n{fail_stderr}"
    );
}

#[test]
fn init_dry_run_color_and_json_contract() {
    let dir = tempfile::tempdir().unwrap();
    let run = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("XDG_CONFIG_HOME", dir.path().join("xdg"))
            .env_remove("MERCURY_CONFIG")
            .env_remove("NO_COLOR");
        cmd
    };

    // init --dry-run --color always previews starter config with ANSI escapes without writing.
    let dry_plain = run()
        .args(["init", "--dry-run", "--color", "always"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(dry_plain.stdout).unwrap();
    assert!(
        stdout.contains("dry-run: would write .mercury.toml"),
        "{stdout}"
    );
    assert!(
        stdout.contains("\x1b["),
        "expected ANSI color in diff:\n{stdout}"
    );
    assert!(
        !dir.path().join(".mercury.toml").exists(),
        "init --dry-run must not create .mercury.toml"
    );

    // init --dry-run --json includes ok, path, dry_run, changed, written.
    let dry_json = run()
        .args(["init", "--dry-run", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&dry_json.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["path"], ".mercury.toml");
    assert_eq!(v["dry_run"], true);
    assert_eq!(v["changed"], true);
    assert_eq!(v["written"], false);
    assert!(!dir.path().join(".mercury.toml").exists());

    // Actual init --json writes and reports dry_run=false, changed=true, written=true.
    let write_json = run()
        .args(["init", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&write_json.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["path"], ".mercury.toml");
    assert_eq!(v["dry_run"], false);
    assert_eq!(v["changed"], true);
    assert_eq!(v["written"], true);
    assert!(dir.path().join(".mercury.toml").exists());

    // init --mcp claude --dry-run --color always emits ANSI-colored diff without writing .mcp.json.
    let mcp_color = run()
        .args(["init", "--mcp", "claude", "--dry-run", "--color", "always"])
        .assert()
        .success()
        .get_output()
        .clone();
    let mcp_stdout = String::from_utf8(mcp_color.stdout).unwrap();
    assert!(
        mcp_stdout.contains("\x1b["),
        "init --mcp --dry-run --color always should emit ANSI codes:\n{mcp_stdout}"
    );
    assert!(!dir.path().join(".mcp.json").exists());

    // init --mcp claude --dry-run --color never omits ANSI codes.
    let mcp_plain = run()
        .args(["init", "--mcp", "claude", "--dry-run", "--color", "never"])
        .assert()
        .success()
        .get_output()
        .clone();
    let mcp_plain_stdout = String::from_utf8(mcp_plain.stdout).unwrap();
    assert!(
        !mcp_plain_stdout.contains("\x1b["),
        "init --mcp --dry-run --color never must not emit ANSI codes:\n{mcp_plain_stdout}"
    );
}

#[test]
fn confirm_rejects_invalid_combinations_before_http_requests() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("sample.rs");
    std::fs::write(&file, "fn main() {}\n// MERCURY:FILL body\n").unwrap();
    let jobs_path = dir.path().join("jobs.jsonl");
    std::fs::write(
        &jobs_path,
        format!(
            "{}\n",
            json!({ "id": "1", "op": "edit", "file": file, "instruction": "update" })
        ),
    )
    .unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nfn main() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let cases: &[(&[&str], Option<&str>, &str)] = &[
        (
            &["edit", "sample.rs", "-i", "x", "--confirm", "--write"],
            None,
            "--write",
        ),
        (
            &["fill", "sample.rs", "--confirm", "--write"],
            None,
            "--write",
        ),
        (
            &["batch", "jobs.jsonl", "--confirm", "--write"],
            None,
            "--write",
        ),
        (
            &["edit", "sample.rs", "-i", "x", "--confirm", "--json"],
            None,
            "--json",
        ),
        (
            &["fill", "sample.rs", "--confirm", "--json"],
            None,
            "--json",
        ),
        (
            &["batch", "jobs.jsonl", "--confirm", "--json"],
            None,
            "--json",
        ),
        (
            &["edit", "sample.rs", "-i", "x", "--confirm"],
            None,
            "interactive terminal",
        ),
        (
            &["fill", "sample.rs", "--confirm"],
            None,
            "interactive terminal",
        ),
        (
            &["batch", "jobs.jsonl", "--confirm"],
            None,
            "interactive terminal",
        ),
        (
            &["edit", "sample.rs", "-i", "-", "--confirm"],
            Some("change it\n"),
            "-i -",
        ),
        (
            &["batch", "-", "--confirm"],
            Some("{\"op\":\"gen\",\"prompt\":\"hi\"}\n"),
            "stdin",
        ),
        (
            &["batch", "--confirm"],
            Some("{\"op\":\"gen\",\"prompt\":\"hi\"}\n"),
            "stdin",
        ),
    ];

    for (args, stdin, expected_needle) in cases {
        let mut cmd = mercury(dir.path(), &cfg);
        cmd.args(*args);
        if let Some(input) = stdin {
            cmd.write_stdin(*input);
        }
        let out = cmd.assert().code(2).get_output().clone();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            combined.contains(expected_needle),
            "args={args:?} expected `{expected_needle}` in output: {combined}"
        );
    }
    assert_eq!(
        stub.count(),
        0,
        "invalid --confirm invocations must not call provider"
    );
}

#[cfg(unix)]
#[test]
fn confirm_interactive_pty_edit_fill_verify_and_batch() {
    use std::process::Command;

    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let c = dir.path().join("c.rs");
    std::fs::write(&a, "fn a() {}\n").unwrap();
    std::fs::write(&b, "fn b() {}\n").unwrap();
    std::fs::write(&c, "fn c() {}\n").unwrap();

    let stub = Stub::start(|body, _| {
        let text = body.to_string();
        if text.contains("fn a()") {
            (200, reply("```rust\nfn a() { let v = 1; }\n```"))
        } else if text.contains("fn b()") {
            (200, reply("```rust\nfn b() { let v = 2; }\n```"))
        } else if text.contains("fn c()") {
            (200, reply("```rust\nfn c() { let v = 3; }\n```"))
        } else {
            (200, reply("```rust\nlet filled = 42;\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let bin = assert_cmd::cargo::cargo_bin!("mercury");

    let run_pty = |args: &[&str], replies: &[&str]| -> (i32, String, String) {
        let script = r#"
import json, os, pty, select, subprocess, sys

cwd = sys.argv[1]
replies = json.loads(sys.argv[2])
cmd = sys.argv[3:]
master, slave = pty.openpty()
proc = subprocess.Popen(
    cmd,
    cwd=cwd,
    stdin=slave,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    close_fds=True,
)
os.close(slave)
stdout_chunks = []
stderr_chunks = []
out_fd = proc.stdout.fileno()
err_fd = proc.stderr.fileno()
reply_idx = 0
err_buf = b""
open_fds = [out_fd, err_fd]
while open_fds:
    r, _, _ = select.select(open_fds, [], [], 5.0)
    if not r:
        break
    for fd in r:
        data = os.read(fd, 4096)
        if not data:
            open_fds.remove(fd)
            continue
        if fd == out_fd:
            stdout_chunks.append(data)
        else:
            stderr_chunks.append(data)
            err_buf += data
            while reply_idx < len(replies) and b"[y/N/a/q] " in err_buf:
                _, err_buf = err_buf.split(b"[y/N/a/q] ", 1)
                os.write(master, (replies[reply_idx] + "\n").encode())
                reply_idx += 1
rc = proc.wait(timeout=15)
os.close(master)
print(json.dumps({
    "code": rc,
    "stdout": b"".join(stdout_chunks).decode("utf-8", "replace"),
    "stderr": b"".join(stderr_chunks).decode("utf-8", "replace"),
}))
"#;
        let mut cmd = Command::new("python3");
        cmd.arg("-c")
            .arg(script)
            .arg(dir.path())
            .arg(serde_json::to_string(replies).unwrap())
            .arg(bin)
            .arg("--config")
            .arg(&cfg)
            .args(args)
            .env_remove("MERCURY_CONFIG")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("MERCURY_PROFILE")
            .env("MERCURY_NO_LOG", "1");
        let output = cmd.output().expect("python3 PTY harness failed to run");
        assert!(
            output.status.success(),
            "PTY harness exited with {:?}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let parsed: Value = serde_json::from_slice(&output.stdout).unwrap();
        (
            parsed["code"].as_i64().unwrap() as i32,
            parsed["stdout"].as_str().unwrap().to_string(),
            parsed["stderr"].as_str().unwrap().to_string(),
        )
    };

    // 1. Multi-file edit --confirm: approve a.rs (y), skip b.rs (Enter), approve remaining c.rs (a).
    let (code, _stdout, stderr) = run_pty(
        &["edit", "a.rs", "b.rs", "c.rs", "-i", "update", "--confirm"],
        &["y", "", "a"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(
        stub.count(),
        3,
        "must generate once per file with zero extra LLM calls"
    );
    assert!(stderr.contains("Apply changes to a.rs (+1/-1)? [y/N/a/q] "));
    assert!(stderr.contains("Apply changes to b.rs (+1/-1)? [y/N/a/q] "));
    assert!(stderr.contains("Apply changes to c.rs (+1/-1)? [y/N/a/q] "));
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a() { let v = 1; }\n"
    );
    assert_eq!(std::fs::read_to_string(&b).unwrap(), "fn b() {}\n");
    assert_eq!(
        std::fs::read_to_string(&c).unwrap(),
        "fn c() { let v = 3; }\n"
    );

    // 2. edit --confirm --verify CMD: when user declines all, verify is skipped (exit 0).
    std::fs::write(&a, "fn a() {}\n").unwrap();
    let (code, _stdout, stderr) = run_pty(
        &[
            "edit",
            "a.rs",
            "-i",
            "update",
            "--confirm",
            "--verify",
            "exit 1",
        ],
        &["n"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(&a).unwrap(), "fn a() {}\n");

    // 3. edit --confirm --verify CMD: when user approves a.rs and verify fails -> exit 3 + rollback.
    let (code, _stdout, stderr) = run_pty(
        &[
            "edit",
            "a.rs",
            "b.rs",
            "-i",
            "update",
            "--confirm",
            "--verify",
            "exit 1",
        ],
        &["y", "n"],
    );
    assert_eq!(code, 3, "stderr: {stderr}");
    assert!(stderr.contains("reverted a.rs"), "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(&a).unwrap(), "fn a() {}\n");
    assert_eq!(std::fs::read_to_string(&b).unwrap(), "fn b() {}\n");

    // 4. fill --confirm with `q` skips remaining files without writing.
    let f1 = dir.path().join("f1.rs");
    let f2 = dir.path().join("f2.rs");
    std::fs::write(&f1, "// MERCURY:FILL one\n").unwrap();
    std::fs::write(&f2, "// MERCURY:FILL two\n").unwrap();
    let (code, _stdout, stderr) = run_pty(&["fill", "f1.rs", "f2.rs", "--confirm"], &["q"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stderr.contains("Apply changes to f1.rs"));
    assert!(!stderr.contains("Apply changes to f2.rs"));
    assert_eq!(
        std::fs::read_to_string(&f1).unwrap(),
        "// MERCURY:FILL one\n"
    );
    assert_eq!(
        std::fs::read_to_string(&f2).unwrap(),
        "// MERCURY:FILL two\n"
    );

    // 5. batch --confirm keeps stdout JSONL intact and prompts on stderr.
    std::fs::write(&a, "fn a() {}\n").unwrap();
    std::fs::write(&b, "fn b() {}\n").unwrap();
    let jobs_path = dir.path().join("batch_confirm.jsonl");
    std::fs::write(
        &jobs_path,
        format!(
            "{}\n{}\n",
            json!({ "id": "j1", "op": "edit", "file": "a.rs", "instruction": "update" }),
            json!({ "id": "j2", "op": "edit", "file": "b.rs", "instruction": "update" }),
        ),
    )
    .unwrap();
    let (code, stdout, stderr) =
        run_pty(&["batch", "batch_confirm.jsonl", "--confirm"], &["y", "n"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stderr.contains("Apply changes to a.rs"));
    assert!(stderr.contains("Apply changes to b.rs"));
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("stdout must remain valid JSONL"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], "j1");
    assert_eq!(lines[0]["written"], true);
    assert_eq!(lines[1]["id"], "j2");
    assert_eq!(lines[1]["written"], false);
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a() { let v = 1; }\n"
    );
    assert_eq!(std::fs::read_to_string(&b).unwrap(), "fn b() {}\n");
}

#[cfg(unix)]
mod signal_shutdown_tests {
    use super::*;
    use std::process::{Command as StdCommand, Stdio};
    use std::time::Instant;

    fn mercury_std(dir: &Path, config: &Path) -> StdCommand {
        let mut cmd = StdCommand::new(env!("CARGO_BIN_EXE_mercury"));
        cmd.current_dir(dir)
            .arg("--config")
            .arg(config)
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_PROFILE")
            .env("MERCURY_LOG_FILE", dir.join(".mercury-test-logs.jsonl"))
            .env_remove("MERCURY_NO_LOG")
            .env_remove("MERCURY_VERBOSE");
        cmd
    }

    fn verify_sleep_cmd(dir: &Path) -> (PathBuf, String) {
        let pid_file = dir.join("verify.pid");
        let tmp_pid = dir.join("verify.pid.tmp");
        let cmd = format!(
            "sleep 30 & echo $! > '{}' && mv '{}' '{}' && wait",
            tmp_pid.display(),
            tmp_pid.display(),
            pid_file.display()
        );
        (pid_file, cmd)
    }

    fn wait_for_pid(pid_file: &Path) -> libc::pid_t {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Ok(raw) = std::fs::read_to_string(pid_file) {
                if let Ok(pid) = raw.trim().parse::<libc::pid_t>() {
                    return pid;
                }
            }
            assert!(
                Instant::now() < deadline,
                "verify subprocess did not write PID file {}",
                pid_file.display()
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn assert_process_gone(pid: libc::pid_t) {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            // SAFETY: signal 0 only checks process existence.
            let rc = unsafe { libc::kill(pid, 0) };
            if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "verify descendant PID {pid} was orphaned and is still running"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn assert_no_mercury_tmp_files(dir: &Path) {
        let leftover: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains("mercury-tmp"))
            .collect();
        assert!(
            leftover.is_empty(),
            "leftover .mercury-tmp files remained: {leftover:?}"
        );
    }

    #[test]
    fn sigterm_during_edit_verify_terminates_verify_group_and_rolls_back() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, "original\n").unwrap();
        let stub = Stub::start(|_, _| (200, reply("```\nmodified\n```")));
        let cfg = stub_config(dir.path(), &stub.url);
        let (pid_file, verify_cmd) = verify_sleep_cmd(dir.path());

        let mut child = mercury_std(dir.path(), &cfg)
            .args([
                "edit",
                "target.txt",
                "-i",
                "update",
                "--verify",
                &verify_cmd,
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let verify_pid = wait_for_pid(&pid_file);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "modified\n");

        // SAFETY: sending SIGTERM to the spawned mercury child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(143));

        assert_process_gone(verify_pid);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
        assert_no_mercury_tmp_files(dir.path());
    }

    #[test]
    fn sigint_during_batch_verify_terminates_verify_group_and_rolls_back() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, "original\n").unwrap();
        let stub = Stub::start(|_, _| (200, reply("```\nmodified\n```")));
        let cfg = stub_config(dir.path(), &stub.url);
        let (pid_file, verify_cmd) = verify_sleep_cmd(dir.path());
        let batch_file = dir.path().join("jobs.jsonl");
        std::fs::write(
            &batch_file,
            format!(
                "{}\n",
                json!({"id": "j1", "op": "edit", "file": "target.txt", "instruction": "update"})
            ),
        )
        .unwrap();

        let mut child = mercury_std(dir.path(), &cfg)
            .args([
                "batch",
                batch_file.to_str().unwrap(),
                "--verify",
                &verify_cmd,
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let verify_pid = wait_for_pid(&pid_file);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "modified\n");

        // SAFETY: sending SIGINT to the spawned mercury child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(130));

        assert_process_gone(verify_pid);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
        assert_no_mercury_tmp_files(dir.path());
    }

    #[test]
    fn sigterm_during_mcp_verify_terminates_verify_group_and_rolls_back() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, "original\n").unwrap();
        let stub = Stub::start(|_, _| (200, reply("```\nmodified\n```")));
        let cfg = stub_config(dir.path(), &stub.url);
        let (pid_file, verify_cmd) = verify_sleep_cmd(dir.path());

        let mut child = mercury_std(dir.path(), &cfg)
            .args(["-j", "1", "mcp"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let mut stdin = child.stdin.take().unwrap();
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["target.txt"],
                    "instruction": "update",
                    "verify": verify_cmd
                }
            }
        });
        writeln!(stdin, "{req}").unwrap();
        stdin.flush().unwrap();

        let verify_pid = wait_for_pid(&pid_file);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "modified\n");

        // Keep stdin open to verify mcp::serve breaks out of lines.next_line() on SIGTERM.
        // SAFETY: sending SIGTERM to the spawned mercury mcp process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let status = child.wait().unwrap();
        drop(stdin);
        assert_eq!(status.code(), Some(143));

        assert_process_gone(verify_pid);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
        assert_no_mercury_tmp_files(dir.path());
    }

    fn open_pty_pair() -> (std::os::fd::OwnedFd, std::os::fd::OwnedFd) {
        use std::ffi::CStr;
        use std::os::fd::FromRawFd;

        // SAFETY: POSIX PTY setup using standard libc functions.
        unsafe {
            let master = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
            assert!(master >= 0, "posix_openpt failed");
            assert_eq!(libc::grantpt(master), 0, "grantpt failed");
            assert_eq!(libc::unlockpt(master), 0, "unlockpt failed");
            let name_ptr = libc::ptsname(master);
            assert!(!name_ptr.is_null(), "ptsname failed");
            let name = CStr::from_ptr(name_ptr);
            let slave = libc::open(name.as_ptr(), libc::O_RDWR);
            assert!(slave >= 0, "open slave pty failed");
            (
                std::os::fd::OwnedFd::from_raw_fd(master),
                std::os::fd::OwnedFd::from_raw_fd(slave),
            )
        }
    }

    fn pty_echo_enabled(fd: std::os::fd::RawFd) -> bool {
        let mut termios: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: `termios` is a valid mutable pointer and `fd` is an open PTY fd.
        assert_eq!(unsafe { libc::tcgetattr(fd, &mut termios) }, 0);
        (termios.c_lflag & libc::ECHO) != 0
    }

    fn wait_for_pty_output(master_fd: std::os::fd::RawFd, needle: &str) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut collected = String::new();
        let mut buf = [0u8; 256];
        loop {
            let mut pfd = libc::pollfd {
                fd: master_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` is a valid pointer to a single `pollfd`.
            let rc = unsafe { libc::poll(&mut pfd, 1, 50) };
            if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
                // SAFETY: reading into stack buffer from open master PTY fd.
                let n = unsafe { libc::read(master_fd, buf.as_mut_ptr().cast(), buf.len()) };
                if n > 0 {
                    collected.push_str(&String::from_utf8_lossy(&buf[..n as usize]));
                    if collected.contains(needle) {
                        return;
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for `{needle}` on PTY; got: {collected:?}"
            );
        }
    }

    fn wait_for_pty_echo(slave_fd: std::os::fd::RawFd, expected: bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while pty_echo_enabled(slave_fd) != expected {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for PTY ECHO={expected}"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn sigterm_during_gen_and_edit_aborts_slow_http_under_one_second() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.txt");
        std::fs::write(&target, "original\n").unwrap();

        let (hit_tx, hit_rx) = std::sync::mpsc::channel();
        let hit_tx = Arc::new(Mutex::new(hit_tx));
        let stub = Stub::start_concurrent(move |_, _| {
            let _ = hit_tx.lock().unwrap().send(());
            thread::sleep(Duration::from_secs(30));
            (200, reply("```\nmodified\n```"))
        });
        let cfg = stub_config(dir.path(), &stub.url);

        // 1. mercury gen
        let mut gen_child = mercury_std(dir.path(), &cfg)
            .args(["gen", "write a hello function"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        hit_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let t0 = Instant::now();
        // SAFETY: sending SIGTERM to the spawned mercury gen child process.
        assert_eq!(
            unsafe { libc::kill(gen_child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let status = gen_child.wait().unwrap();
        assert_eq!(status.code(), Some(143));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "gen took {:?} to exit after SIGTERM",
            t0.elapsed()
        );

        // 2. mercury edit --write
        let mut edit_child = mercury_std(dir.path(), &cfg)
            .args(["edit", "target.txt", "-i", "update", "--write"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        hit_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let t1 = Instant::now();
        // SAFETY: sending SIGTERM to the spawned mercury edit child process.
        assert_eq!(
            unsafe { libc::kill(edit_child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let status = edit_child.wait().unwrap();
        assert_eq!(status.code(), Some(143));
        assert!(
            t1.elapsed() < Duration::from_secs(1),
            "edit took {:?} to exit after SIGTERM",
            t1.elapsed()
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "original\n");
        assert_no_mercury_tmp_files(dir.path());
    }

    #[test]
    fn sigterm_during_batch_cancels_inflight_skips_unstarted_and_writes_no_files() {
        let dir = tempfile::tempdir().unwrap();
        let f1 = dir.path().join("a.txt");
        let f2 = dir.path().join("b.txt");
        let f3 = dir.path().join("c.txt");
        std::fs::write(&f1, "orig-a\n").unwrap();
        std::fs::write(&f2, "orig-b\n").unwrap();
        std::fs::write(&f3, "orig-c\n").unwrap();

        let (hit_tx, hit_rx) = std::sync::mpsc::channel();
        let hit_tx = Arc::new(Mutex::new(hit_tx));
        let stub = Stub::start_concurrent(move |_, n| {
            let _ = hit_tx.lock().unwrap().send(n);
            if n == 1 {
                return (200, reply("```\nchanged-a\n```"));
            }
            thread::sleep(Duration::from_secs(30));
            (200, reply("```\nchanged-later\n```"))
        });
        let cfg = stub_config(dir.path(), &stub.url);
        let batch_file = dir.path().join("jobs.jsonl");
        std::fs::write(
            &batch_file,
            format!(
                "{}\n{}\n{}\n",
                json!({"id": "j1", "op": "edit", "file": "a.txt", "instruction": "update"}),
                json!({"id": "j2", "op": "edit", "file": "b.txt", "instruction": "update"}),
                json!({"id": "j3", "op": "edit", "file": "c.txt", "instruction": "update"}),
            ),
        )
        .unwrap();

        let mut child = mercury_std(dir.path(), &cfg)
            .args(["-j", "1", "batch", batch_file.to_str().unwrap(), "--write"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        // Wait for j1 to complete and j2 to start (blocking in stub).
        assert_eq!(hit_rx.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
        assert_eq!(hit_rx.recv_timeout(Duration::from_secs(10)).unwrap(), 2);

        let t0 = Instant::now();
        // SAFETY: sending SIGTERM to the spawned mercury batch child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(143));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "batch took {:?} to exit after SIGTERM",
            t0.elapsed()
        );

        // j3 must never have been dispatched, and staged write for j1 must not be committed.
        assert_eq!(stub.requests.lock().unwrap().len(), 2);
        assert_eq!(std::fs::read_to_string(&f1).unwrap(), "orig-a\n");
        assert_eq!(std::fs::read_to_string(&f2).unwrap(), "orig-b\n");
        assert_eq!(std::fs::read_to_string(&f3).unwrap(), "orig-c\n");
        assert_no_mercury_tmp_files(dir.path());
    }

    /// Node-based agent hosts leave a socket open on stdin and never write to it.
    #[test]
    fn gen_with_prompt_skips_a_silent_socket_but_reads_one_with_data() {
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;

        let dir = tempfile::tempdir().unwrap();
        let stub = Stub::start(|req, _| (200, reply(&format!("echo:{}", user_prompt(req)))));
        let cfg = stub_config(dir.path(), &stub.url);
        let run = |sent: Option<&str>| {
            let (mut ours, theirs) = UnixStream::pair().unwrap();
            if let Some(text) = sent {
                ours.write_all(text.as_bytes()).unwrap();
                ours.shutdown(std::net::Shutdown::Write).unwrap();
            }
            let child = mercury_std(dir.path(), &cfg)
                .args(["-q", "gen", "say hi"])
                .stdin(Stdio::from(OwnedFd::from(theirs)))
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let t0 = std::time::Instant::now();
            let out = child.wait_with_output().unwrap();
            // `ours` stays open until here, so the child never sees EOF on its own.
            drop(ours);
            assert!(out.status.success(), "{out:?}");
            assert!(t0.elapsed() < Duration::from_secs(20));
            String::from_utf8(out.stdout).unwrap()
        };
        assert_eq!(run(None), "echo:say hi\n");
        assert_eq!(run(Some("data")), "echo:say hi\n\ndata\n");
    }

    #[test]
    fn sigterm_and_sigint_during_gen_stdin_pipe_exit_promptly() {
        let dir = tempfile::tempdir().unwrap();
        let stub = Stub::start(|_, _| (200, reply("ok")));
        let cfg = stub_config(dir.path(), &stub.url);

        for (sig, expected_code) in [(libc::SIGTERM, 143), (libc::SIGINT, 130)] {
            let mut child = mercury_std(dir.path(), &cfg)
                .args(["gen", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let _stdin = child.stdin.take().unwrap();
            thread::sleep(Duration::from_millis(150));

            let t0 = Instant::now();
            // SAFETY: sending signal to the spawned mercury child process.
            assert_eq!(unsafe { libc::kill(child.id() as libc::pid_t, sig) }, 0);
            let status = child.wait().unwrap();
            assert_eq!(status.code(), Some(expected_code));
            assert!(
                t0.elapsed() < Duration::from_secs(1),
                "gen - took {:?} to exit after signal {sig}",
                t0.elapsed()
            );
        }
    }

    #[test]
    fn single_and_double_sigint_during_keys_set_in_pty_restore_echo_and_write_no_keys() {
        use std::os::fd::AsRawFd;

        for send_twice in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let keys_file = dir.path().join("keys.json");
            let stub = Stub::start(|_, _| (200, reply("ok")));
            let cfg = stub_config(dir.path(), &stub.url);
            let (master, slave) = open_pty_pair();
            assert!(pty_echo_enabled(slave.as_raw_fd()));

            let mut child = mercury_std(dir.path(), &cfg)
                .env("MERCURY_KEYS_FILE", &keys_file)
                .args(["keys", "set", "ZENMUX_API_KEY"])
                .stdin(Stdio::from(slave.try_clone().unwrap()))
                .stdout(Stdio::from(slave.try_clone().unwrap()))
                .stderr(Stdio::from(slave.try_clone().unwrap()))
                .spawn()
                .unwrap();

            wait_for_pty_output(master.as_raw_fd(), "Enter API key for ZENMUX_API_KEY:");
            wait_for_pty_echo(slave.as_raw_fd(), false);

            let t0 = Instant::now();
            // SAFETY: sending SIGINT to the spawned mercury keys set child process.
            assert_eq!(
                unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
                0
            );
            if send_twice {
                thread::sleep(Duration::from_millis(10));
                // Ignore ESRCH if the process already exited cleanly on the first signal.
                unsafe {
                    libc::kill(child.id() as libc::pid_t, libc::SIGINT);
                }
            }
            let status = child.wait().unwrap();
            assert_eq!(status.code(), Some(130));
            assert!(
                t0.elapsed() < Duration::from_secs(1),
                "keys set (double={send_twice}) took {:?} to exit",
                t0.elapsed()
            );
            assert!(
                pty_echo_enabled(slave.as_raw_fd()),
                "PTY ECHO was left disabled after keys set (double={send_twice})"
            );
            assert!(
                !keys_file.exists(),
                "keys file should not be written when interrupted"
            );
        }
    }

    #[test]
    fn sigint_during_interactive_init_in_pty_exits_130_without_writing_config() {
        use std::os::fd::AsRawFd;

        let dir = tempfile::tempdir().unwrap();
        let cfg_out = dir.path().join(".mercury.toml");
        let (master, slave) = open_pty_pair();

        let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
            .current_dir(dir.path())
            .arg("init")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("ZENMUX_API_KEY")
            .env_remove("OPENROUTER_API_KEY")
            .stdin(Stdio::from(slave.try_clone().unwrap()))
            .stdout(Stdio::from(slave.try_clone().unwrap()))
            .stderr(Stdio::from(slave.try_clone().unwrap()))
            .spawn()
            .unwrap();

        wait_for_pty_output(master.as_raw_fd(), "Provider [");

        let t0 = Instant::now();
        // SAFETY: sending SIGINT to the spawned mercury init child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(130));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "interactive init took {:?} to exit after SIGINT",
            t0.elapsed()
        );
        assert!(
            !cfg_out.exists(),
            "config file should not be written when init is interrupted"
        );
    }

    #[test]
    fn sigint_during_edit_confirm_in_pty_exits_130_without_writing_files() {
        use std::os::fd::AsRawFd;

        let dir = tempfile::tempdir().unwrap();
        let file_a = dir.path().join("a.txt");
        let file_b = dir.path().join("b.txt");
        std::fs::write(&file_a, "orig-a\n").unwrap();
        std::fs::write(&file_b, "orig-b\n").unwrap();
        let stub = Stub::start(|_, _| (200, reply("```\nmodified\n```")));
        let cfg = stub_config(dir.path(), &stub.url);
        let (master, slave) = open_pty_pair();

        let mut child = mercury_std(dir.path(), &cfg)
            .args(["edit", "a.txt", "b.txt", "-i", "update", "--confirm"])
            .stdin(Stdio::from(slave.try_clone().unwrap()))
            .stdout(Stdio::from(slave.try_clone().unwrap()))
            .stderr(Stdio::from(slave.try_clone().unwrap()))
            .spawn()
            .unwrap();

        wait_for_pty_output(master.as_raw_fd(), "Apply changes to a.txt");
        let yes = b"y\n";
        // SAFETY: writing a small literal buffer to open master PTY fd.
        assert_eq!(
            unsafe { libc::write(master.as_raw_fd(), yes.as_ptr().cast(), yes.len()) },
            yes.len() as isize
        );
        wait_for_pty_output(master.as_raw_fd(), "Apply changes to b.txt");

        let t0 = Instant::now();
        // SAFETY: sending SIGINT to the spawned mercury edit --confirm child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(130));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "edit --confirm took {:?} to exit after SIGINT",
            t0.elapsed()
        );
        assert_eq!(std::fs::read_to_string(&file_a).unwrap(), "orig-a\n");
        assert_eq!(std::fs::read_to_string(&file_b).unwrap(), "orig-b\n");
        assert_no_mercury_tmp_files(dir.path());
    }

    #[test]
    fn sigint_during_bench_aborts_slow_http_under_one_second() {
        let dir = tempfile::tempdir().unwrap();
        let (hit_tx, hit_rx) = std::sync::mpsc::channel();
        let hit_tx = Arc::new(Mutex::new(hit_tx));
        let stub = Stub::start_concurrent(move |_, _| {
            let _ = hit_tx.lock().unwrap().send(());
            thread::sleep(Duration::from_secs(30));
            (
                200,
                reply("```rust\npub fn sum_pair(a: i32, b: i32) -> i32 { a + b }\n```"),
            )
        });
        let cfg = stub_config(dir.path(), &stub.url);

        let mut child = mercury_std(dir.path(), &cfg)
            .args(["bench", "--runs", "2"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        hit_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let t0 = Instant::now();
        // SAFETY: sending SIGINT to the spawned mercury bench child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(130));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "bench took {:?} to exit after SIGINT",
            t0.elapsed()
        );
    }

    #[test]
    fn sigint_during_models_aborts_slow_http_under_one_second() {
        let dir = tempfile::tempdir().unwrap();
        let (hit_tx, hit_rx) = std::sync::mpsc::channel();
        let hit_tx = Arc::new(Mutex::new(hit_tx));
        let stub = Stub::start_concurrent(move |_, _| {
            let _ = hit_tx.lock().unwrap().send(());
            thread::sleep(Duration::from_secs(30));
            (
                200,
                json!({"object": "list", "data": [{"id": "stub-model"}]}),
            )
        });
        let cfg = stub_config(dir.path(), &stub.url);

        let mut child = mercury_std(dir.path(), &cfg)
            .args(["models"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        hit_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let t0 = Instant::now();
        // SAFETY: sending SIGINT to the spawned mercury models child process.
        assert_eq!(
            unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) },
            0
        );
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(130));
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "models took {:?} to exit after SIGINT",
            t0.elapsed()
        );
    }
}

#[cfg(unix)]
#[test]
fn init_mcp_tightens_existing_0644_user_wide_configs_to_0600() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let codex_cfg = home.join(".codex").join("config.toml");
    let claude_global = home.join(".claude.json");
    let cursor_global = home.join(".cursor").join("mcp.json");

    std::fs::create_dir_all(codex_cfg.parent().unwrap()).unwrap();
    std::fs::create_dir_all(cursor_global.parent().unwrap()).unwrap();
    std::fs::write(
        &codex_cfg,
        "[mcp_servers.other]\ncommand = \"/usr/bin/other\"\nargs = []\n",
    )
    .unwrap();
    std::fs::write(
        &claude_global,
        "{\n  \"mcpServers\": {\n    \"other\": { \"command\": \"/usr/bin/other\", \"args\": [] }\n  }\n}\n",
    )
    .unwrap();
    std::fs::write(
        &cursor_global,
        "{\n  \"mcpServers\": {\n    \"other\": { \"command\": \"/usr/bin/other\", \"args\": [] }\n  }\n}\n",
    )
    .unwrap();

    for path in [&codex_cfg, &claude_global, &cursor_global] {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644);
    }

    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("XDG_CONFIG_HOME")
            .env("ZENMUX_API_KEY", "sk-existing-secret")
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_CONFIG");
        cmd
    };

    // Dry-run must not modify existing 0o644 permissions.
    for args in [
        &["init", "--mcp", "codex", "--dry-run"][..],
        &["init", "--mcp", "claude", "--global", "--dry-run"][..],
        &["init", "--mcp", "cursor", "--global", "--dry-run"][..],
    ] {
        make_cmd().args(args).assert().success();
    }
    for path in [&codex_cfg, &claude_global, &cursor_global] {
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode,
            0o644,
            "dry-run must not alter permissions for {}",
            path.display()
        );
    }

    // Real updates tighten all three pre-existing 0o644 configs to 0o600.
    for args in [
        &["init", "--mcp", "codex"][..],
        &["init", "--mcp", "claude", "--global"][..],
        &["init", "--mcp", "cursor", "--global"][..],
    ] {
        make_cmd().args(args).assert().success();
    }
    for path in [&codex_cfg, &claude_global, &cursor_global] {
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode,
            0o600,
            "expected 0o600 after updating {}, got {mode:o}",
            path.display()
        );
    }

    // No-op rerun (changed: false) performs no write and must not alter permissions.
    std::fs::set_permissions(&codex_cfg, std::fs::Permissions::from_mode(0o644)).unwrap();
    let noop_out = make_cmd()
        .args(["init", "--mcp", "codex", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let noop_json: Value = serde_json::from_slice(&noop_out.stdout).unwrap();
    assert_eq!(noop_json["changed"], false);
    assert_eq!(noop_json["written"], false);
    let noop_mode = std::fs::metadata(&codex_cfg).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        noop_mode, 0o644,
        "changed=false rerun must not alter permissions"
    );
}

#[test]
fn init_mcp_with_explicit_config_forwards_resolved_mercury_config_and_custom_keys() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let cfg_dir = dir.path().join("configs");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    let custom_cfg = cfg_dir.join("custom.toml");
    std::fs::write(
        &custom_cfg,
        r#"[providers.custom]
base_url = "https://custom.example.com/v1"
model = "custom-model"
api_key_env = "CUSTOM_MCP_TOKEN"
"#,
    )
    .unwrap();

    let ambient_cfg = dir.path().join("ambient.toml");
    std::fs::write(
        &ambient_cfg,
        r#"[providers.ambient]
base_url = "https://ambient.example.com/v1"
model = "ambient-model"
api_key_env = "AMBIENT_TOKEN"
"#,
    )
    .unwrap();

    #[cfg(unix)]
    let expected_resolved = std::fs::canonicalize(&custom_cfg).unwrap();
    #[cfg(not(unix))]
    let expected_resolved = custom_cfg.clone();
    let expected_resolved_str = expected_resolved.to_string_lossy().into_owned();

    let make_cmd = || {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(dir.path())
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("ZENMUX_API_KEY")
            .env_remove("OPENROUTER_API_KEY")
            .env_remove("MERCURY_LOCAL_URL")
            .env_remove("MERCURY_LOCAL_MODEL")
            .env_remove("MERCURY_PROVIDER")
            .env_remove("MERCURY_MODEL")
            .env_remove("MERCURY_PROFILE")
            .env_remove("MERCURY_CONFIG")
            .env("CUSTOM_MCP_TOKEN", "custom-secret-value");
        cmd
    };

    // 1. Project-scoped claude with relative --config resolves against CWD, keeps
    //    secret as host env reference, and writes literal MERCURY_CONFIG.
    let proj_out = make_cmd()
        .args([
            "init",
            "--mcp",
            "claude",
            "--config",
            "./configs/custom.toml",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let proj_report: Value = serde_json::from_slice(&proj_out.stdout).unwrap();
    assert_eq!(proj_report["ok"], true);
    assert_eq!(proj_report["written"], true);
    assert_eq!(
        proj_report["env_keys"],
        json!(["CUSTOM_MCP_TOKEN", "MERCURY_CONFIG"])
    );
    let proj_mcp: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join(".mcp.json")).unwrap())
            .unwrap();
    assert_eq!(
        proj_mcp["mcpServers"]["mercury"]["env"]["CUSTOM_MCP_TOKEN"],
        "${CUSTOM_MCP_TOKEN}"
    );
    assert_eq!(
        proj_mcp["mcpServers"]["mercury"]["env"]["MERCURY_CONFIG"],
        expected_resolved_str
    );

    // 2. --global claude with --config overrides ambient MERCURY_CONFIG and writes
    //    literal API key + resolved MERCURY_CONFIG.
    let global_out = make_cmd()
        .env("MERCURY_CONFIG", &ambient_cfg)
        .env("AMBIENT_TOKEN", "ambient-secret")
        .args([
            "init",
            "--mcp",
            "claude",
            "--global",
            "--config",
            "configs/custom.toml",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let global_report: Value = serde_json::from_slice(&global_out.stdout).unwrap();
    assert_eq!(global_report["ok"], true);
    assert_eq!(global_report["written"], true);
    assert_eq!(
        global_report["env_keys"],
        json!(["CUSTOM_MCP_TOKEN", "MERCURY_CONFIG"])
    );
    let claude_global: Value =
        serde_json::from_str(&std::fs::read_to_string(home.join(".claude.json")).unwrap()).unwrap();
    assert_eq!(
        claude_global["mcpServers"]["mercury"]["env"]["CUSTOM_MCP_TOKEN"],
        "custom-secret-value"
    );
    assert_eq!(
        claude_global["mcpServers"]["mercury"]["env"]["MERCURY_CONFIG"],
        expected_resolved_str
    );

    // 3. --global cursor with absolute --config works without ambient env vars.
    let cursor_out = make_cmd()
        .args([
            "init",
            "--mcp",
            "cursor",
            "--global",
            "--config",
            custom_cfg.to_str().unwrap(),
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let cursor_report: Value = serde_json::from_slice(&cursor_out.stdout).unwrap();
    assert_eq!(cursor_report["ok"], true);
    assert_eq!(cursor_report["written"], true);
    let cursor_global: Value = serde_json::from_str(
        &std::fs::read_to_string(home.join(".cursor").join("mcp.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        cursor_global["mcpServers"]["mercury"]["env"]["CUSTOM_MCP_TOKEN"],
        "custom-secret-value"
    );
    assert_eq!(
        cursor_global["mcpServers"]["mercury"]["env"]["MERCURY_CONFIG"],
        custom_cfg.to_string_lossy().as_ref()
    );

    // 4. Plain `init --config ... --global` without --mcp still fails with exit code 2.
    let conflict = make_cmd()
        .args(["init", "--config", "configs/custom.toml", "--global"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    assert!(
        String::from_utf8_lossy(&conflict.stderr)
            .contains("init cannot combine --config with --global"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&conflict.stderr)
    );
}

#[cfg(unix)]
fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        if cond() {
            return true;
        }
        thread::sleep(Duration::from_millis(25));
    }
    cond()
}

fn spawn_watch(dir: &Path, cfg: &Path, extra_args: &[&str]) -> std::process::Child {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_mercury"));
    cmd.current_dir(dir)
        .env("MERCURY_NO_LOG", "1")
        .env_remove("NO_COLOR")
        .args(["--config", cfg.to_str().unwrap()])
        .args(extra_args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    cmd.spawn().expect("spawn mercury fill --watch")
}

#[cfg(unix)]
fn send_sigint(child: &std::process::Child) {
    // SAFETY: sending SIGINT to our own spawned child process.
    let rc = unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) };
    assert_eq!(rc, 0, "failed to send SIGINT to child");
}

#[test]
fn fill_watch_interval_validation_and_one_shot_regression() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = dir.path().join("cfg.toml");
    std::fs::write(&cfg, "default = \"local\"\n").unwrap();

    // One-shot `mercury fill` still requires at least one file (exit code 2).
    mercury(dir.path(), &cfg).args(["fill"]).assert().code(2);

    // --interval-ms < 100 is rejected with exit code 2.
    mercury(dir.path(), &cfg)
        .args(["fill", "--watch", "--interval-ms", "99", "."])
        .assert()
        .code(2)
        .stderr(predicates::str::contains(
            "--interval-ms must be at least 100",
        ));

    // Same validation under --json emits structured JSON usage error with exit code 2.
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "--watch", "--interval-ms", "50", "."])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid json usage error");
    assert_eq!(parsed["ok"], false);
    assert!(parsed["error"]
        .as_str()
        .unwrap_or("")
        .contains("--interval-ms must be at least 100"));
}

#[test]
fn fill_watch_max_cost_exits_cleanly_with_ndjson() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| {
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "```rust\nlet x = 42;\n```" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 1000, "completion_tokens": 500 }
            }),
        )
    });
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            "default = \"stub\"\n[providers.stub]\nbase_url = \"{}\"\nmodel = \"stub-model\"\nprice_in_per_mtok = 1000.0\nprice_out_per_mtok = 1000.0\n",
            stub.url
        ),
    )
    .unwrap();

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--json",
            "--max-cost",
            "0.50",
            "fill",
            "--watch",
            "--write",
            "--max-tokens",
            "256",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    // Wait briefly for initial baseline scan, then save a file with MERCURY:FILL.
    thread::sleep(Duration::from_millis(200));
    let target = watch_dir.join("main.rs");
    std::fs::write(&target, "fn main() {\n    // MERCURY:FILL set x\n}\n").unwrap();

    let output = child
        .wait_with_output()
        .expect("watch process exits on max-cost");
    assert_eq!(
        output.status.code(),
        Some(4),
        "expected partial exit 4 on --max-cost after 1 succeeded cycle, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let content = std::fs::read_to_string(&target).unwrap();
    assert!(content.contains("let x = 42;"), "got: {content}");
    assert_eq!(stub.count(), 1);

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected 1 NDJSON line, got: {stdout}");
    let report: Value = serde_json::from_str(lines[0]).expect("compact JSON RunReport");
    assert_eq!(report["ok"], true);
    assert_eq!(report["files"][0]["written"], true);
}

#[test]
fn fill_watch_max_cost_first_cycle_failure_exits_1() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet x = 42;\n```")));
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            "default = \"stub\"\n[providers.stub]\nbase_url = \"{}\"\nmodel = \"stub-model\"\nprice_in_per_mtok = 1000.0\nprice_out_per_mtok = 1000.0\n",
            stub.url
        ),
    )
    .unwrap();

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--json",
            "--max-cost",
            "0.001",
            "fill",
            "--watch",
            "--write",
            "--max-tokens",
            "256",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let target = watch_dir.join("main.rs");
    let original = "fn main() {\n    // MERCURY:FILL set x\n}\n";
    std::fs::write(&target, original).unwrap();

    let output = child
        .wait_with_output()
        .expect("watch process exits on first-cycle max-cost failure");
    assert_eq!(
        output.status.code(),
        Some(1),
        "expected exit 1 on first-cycle budget failure, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    assert_eq!(stub.count(), 0);

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected 1 NDJSON line, got: {stdout}");
    let report: Value = serde_json::from_str(lines[0]).expect("compact JSON RunReport");
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["ok"], false);
    assert_eq!(report["files"][0]["error_code"], "budget_exceeded");
}

#[test]
fn fill_watch_pre_cycle_budget_stop_emits_json_error_and_exits_1() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet x = 42;\n```")));
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            "default = \"stub\"\n[providers.stub]\nbase_url = \"{}\"\nmodel = \"stub-model\"\nprice_in_per_mtok = 1000.0\nprice_out_per_mtok = 1000.0\n",
            stub.url
        ),
    )
    .unwrap();

    // --max-cost 0.0000001 rounds to 0 micro-USD, so pre-cycle ledger.check() fails immediately.
    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--json",
            "--max-cost",
            "0.0000001",
            "fill",
            "--watch",
            "--write",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let target = watch_dir.join("main.rs");
    std::fs::write(&target, "fn main() {\n    // MERCURY:FILL set x\n}\n").unwrap();

    let output = child
        .wait_with_output()
        .expect("watch process exits on pre-cycle ledger check");
    assert_eq!(
        output.status.code(),
        Some(1),
        "expected exit 1 on pre-cycle budget stop, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stub.count(), 0);

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        1,
        "expected 1 NDJSON error line on pre-cycle stop, got: {stdout}"
    );
    let err_obj: Value = serde_json::from_str(lines[0]).expect("valid compact JSON error envelope");
    assert_eq!(err_obj["ok"], false);
    assert_eq!(err_obj["error_code"], "budget_exceeded");
    assert_eq!(err_obj["retryable"], false);
    assert!(err_obj["error"]
        .as_str()
        .unwrap_or("")
        .contains("spend limit"));

    // Non-JSON mode prints the pre-cycle budget error to stderr and exits 1.
    let child_text = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--max-cost",
            "0.0000001",
            "fill",
            "--watch",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );
    thread::sleep(Duration::from_millis(200));
    let target2 = watch_dir.join("other.rs");
    std::fs::write(&target2, "fn other() {\n    // MERCURY:FILL set y\n}\n").unwrap();

    let out_text = child_text
        .wait_with_output()
        .expect("non-json watch process exits on pre-cycle ledger check");
    assert_eq!(out_text.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&out_text.stdout).trim().is_empty(),
        "expected empty stdout in non-json pre-cycle stop"
    );
    let stderr_text = String::from_utf8_lossy(&out_text.stderr);
    assert!(
        stderr_text.contains("mercury: error:") && stderr_text.contains("spend limit"),
        "expected mercury: error: spend limit on stderr, got: {stderr_text}"
    );
    assert_eq!(stub.count(), 0);
}

#[test]
fn fill_watch_rejects_confirm_flag_with_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(&cfg, "").unwrap();

    mercury(dir.path(), &cfg)
        .args(["fill", "--watch", "--confirm", "."])
        .assert()
        .code(2)
        .stderr(predicates::str::contains(
            "--confirm cannot be combined with fill --watch",
        ));

    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "--watch", "--confirm", "."])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid json usage error");
    assert_eq!(parsed["ok"], false);
    assert_eq!(parsed["error_code"], "usage_error");
    assert_eq!(parsed["retryable"], false);
}

#[cfg(unix)]
#[test]
fn fill_watch_write_no_self_trigger_and_sigint_clean_exit() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet filled = 1;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "fill",
            "--watch",
            "--write",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let target = watch_dir.join("lib.rs");
    std::fs::write(&target, "fn f() {\n    // MERCURY:FILL return 1\n}\n").unwrap();

    assert!(
        wait_until(Duration::from_secs(5), || {
            std::fs::read_to_string(&target)
                .map(|s| s.contains("let filled = 1;"))
                .unwrap_or(false)
        }),
        "watch did not fill target file in time"
    );

    // Wait several poll intervals to confirm self-write does not re-trigger.
    thread::sleep(Duration::from_millis(450));
    assert_eq!(
        stub.count(),
        1,
        "self-write must not trigger a second request"
    );

    send_sigint(&child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "expected exit code 0 on SIGINT, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let leftover_tmp: Vec<_> = std::fs::read_dir(&watch_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains(".mercury-tmp."))
        .collect();
    assert!(leftover_tmp.is_empty(), "leftover temp files found");
}

#[cfg(unix)]
#[test]
fn fill_watch_preview_prints_diff_without_modifying_disk() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet preview = 7;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "fill",
            "--watch",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let original = "fn f() {\n    // MERCURY:FILL set preview\n}\n";
    let target = watch_dir.join("preview.rs");
    std::fs::write(&target, original).unwrap();

    assert!(
        wait_until(Duration::from_secs(5), || stub.count() >= 1),
        "watch preview did not trigger"
    );
    thread::sleep(Duration::from_millis(250));
    send_sigint(&child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(0));

    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("+    let preview = 7;"),
        "expected unified diff on stdout, got: {stdout}"
    );
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        original,
        "preview mode must leave file untouched on disk"
    );
    assert_eq!(stub.count(), 1);
}

#[cfg(unix)]
#[test]
fn fill_watch_verify_rollback_and_ready_for_next_save() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet v = 99;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "fill",
            "--watch",
            "--verify",
            "exit 7",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let v1 = "fn f() {\n    // MERCURY:FILL first\n}\n";
    let target = watch_dir.join("checked.rs");
    std::fs::write(&target, v1).unwrap();

    assert!(
        wait_until(Duration::from_secs(5), || stub.count() >= 1),
        "first verify cycle did not trigger"
    );
    // Allow verify + rollback + several quiet poll cycles; must not loop infinitely.
    thread::sleep(Duration::from_millis(450));
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        v1,
        "failed verify must roll back file"
    );
    assert_eq!(stub.count(), 1, "rollback must not re-trigger watch loop");

    // A subsequent user save must trigger a new cycle.
    let v2 = "fn f() {\n    // MERCURY:FILL second attempt\n}\n";
    std::fs::write(&target, v2).unwrap();
    assert!(
        wait_until(Duration::from_secs(5), || stub.count() >= 2),
        "watch did not remain ready for next save after verify rollback"
    );
    thread::sleep(Duration::from_millis(250));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), v2);

    send_sigint(&child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(0));
}

#[cfg(unix)]
#[test]
fn fill_watch_json_emits_ndjson_for_multiple_cycles() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, n| (200, reply(&format!("```rust\nlet cycle = {n};\n```"))));
    let cfg = stub_config(dir.path(), &stub.url);

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--json",
            "fill",
            "--watch",
            "--write",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let a = watch_dir.join("a.rs");
    std::fs::write(&a, "fn a() {\n    // MERCURY:FILL a\n}\n").unwrap();
    assert!(wait_until(Duration::from_secs(5), || {
        std::fs::read_to_string(&a)
            .map(|s| s.contains("let cycle = 1;"))
            .unwrap_or(false)
    }));

    let b = watch_dir.join("b.rs");
    std::fs::write(&b, "fn b() {\n    // MERCURY:FILL b\n}\n").unwrap();
    assert!(wait_until(Duration::from_secs(5), || {
        std::fs::read_to_string(&b)
            .map(|s| s.contains("let cycle = 2;"))
            .unwrap_or(false)
    }));

    thread::sleep(Duration::from_millis(200));
    send_sigint(&child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(0));

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2, "expected 2 NDJSON lines, got: {stdout}");
    for line in lines {
        let rep: Value = serde_json::from_str(line).expect("each line must be valid JSON");
        assert_eq!(rep["ok"], true);
        assert_eq!(rep["files"][0]["written"], true);
    }
}

#[test]
fn fill_watch_rejects_confirm_with_usage_exit_code() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("a.rs");
    std::fs::write(&target, "// MERCURY:FILL return 1\n").unwrap();
    let cfg = stub_config(dir.path(), "http://127.0.0.1:1");

    // Plain --watch --confirm fails fast with exit code 2.
    let out = mercury(dir.path(), &cfg)
        .args(["fill", "--watch", "--confirm", "."])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("--confirm cannot be combined with fill --watch"),
        "stderr: {stderr}"
    );

    // --watch --confirm --verify also fails fast with exit code 2 without writing.
    let out_verify = mercury(dir.path(), &cfg)
        .args(["fill", "--watch", "--confirm", "--verify", "true", "."])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let stderr_verify = String::from_utf8(out_verify.stderr).unwrap();
    assert!(
        stderr_verify.contains("--confirm cannot be combined with fill --watch"),
        "stderr: {stderr_verify}"
    );
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        "// MERCURY:FILL return 1\n"
    );

    // Under --json, exits 2 with a structured JSON usage error.
    let out_json = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "--watch", "--confirm", "."])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&out_json.stdout).expect("valid json usage error");
    assert_eq!(parsed["ok"], false);
}

#[test]
fn fill_watch_glob_startup_validation() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    let cfg = stub_config(dir.path(), "http://127.0.0.1:1");

    // Invalid glob syntax exits 2.
    let bad = mercury(dir.path(), &cfg)
        .args(["fill", "--watch", "src/[z-a].rs"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let bad_stderr = String::from_utf8(bad.stderr).unwrap();
    assert!(
        bad_stderr.contains("invalid watch glob pattern"),
        "stderr: {bad_stderr}"
    );

    // Missing glob base directory exits 1.
    let missing = mercury(dir.path(), &cfg)
        .args(["fill", "--watch", "missing/**/*.rs"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let missing_stderr = String::from_utf8(missing.stderr).unwrap();
    assert!(
        missing_stderr.contains("watch path does not exist"),
        "stderr: {missing_stderr}"
    );
}

#[cfg(unix)]
#[test]
fn fill_watch_require_clean_git_refuses_dirty_and_untracked_files() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    std::fs::create_dir_all(&src).unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("git must be installed");
        assert!(status.success(), "git {:?} failed", args);
    };

    run_git(&["init", "-q"]);
    let tracked = src.join("tracked.rs");
    std::fs::write(&tracked, "fn tracked() -> i32 { 1 }\n").unwrap();
    run_git(&["add", "src/tracked.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet filled = 42;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. CLI --require-clean-git refuses dirty tracked and untracked files and suppresses repeats.
    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--json",
            "fill",
            "--watch",
            "--write",
            "--require-clean-git",
            "--interval-ms",
            "100",
            "src",
        ],
    );
    thread::sleep(Duration::from_millis(200));
    let dirty_body = "fn tracked() {\n    // MERCURY:FILL return 42\n}\n";
    let untracked = src.join("untracked.rs");
    let untracked_body = "fn u() {\n    // MERCURY:FILL return 7\n}\n";
    std::fs::write(&tracked, dirty_body).unwrap();
    std::fs::write(&untracked, untracked_body).unwrap();

    // Wait several poll intervals to verify error is reported once and repeats are suppressed.
    thread::sleep(Duration::from_millis(650));
    send_sigint(&child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stub.count(), 0, "dirty git guard must not call model");
    assert_eq!(std::fs::read_to_string(&tracked).unwrap(), dirty_body);
    assert_eq!(std::fs::read_to_string(&untracked).unwrap(), untracked_body);

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(
        lines.len(),
        1,
        "expected exactly 1 suppressed dirty_git cycle, got: {stdout}"
    );
    let rep: Value = serde_json::from_str(lines[0]).expect("valid NDJSON report");
    assert_eq!(rep["ok"], false);
    assert_eq!(rep["files"][0]["written"], false);
    assert_eq!(rep["files"][0]["error_code"], "dirty_git");

    // 2. Config `require_clean_git = true` also enforces the guard without the CLI flag.
    let cfg_guard = dir.path().join("mercury-clean.toml");
    std::fs::write(
        &cfg_guard,
        format!(
            "require_clean_git = true\ndefault = \"stub\"\n[providers.stub]\nbase_url = \"{}\"\nmodel = \"stub-model\"\n",
            stub.url
        ),
    )
    .unwrap();
    let child2 = spawn_watch(
        dir.path(),
        &cfg_guard,
        &[
            "--json",
            "fill",
            "--watch",
            "--write",
            "--interval-ms",
            "100",
            "src",
        ],
    );
    thread::sleep(Duration::from_millis(200));
    let dirty_body2 = "fn tracked() {\n    // MERCURY:FILL return 99\n}\n";
    std::fs::write(&tracked, dirty_body2).unwrap();
    thread::sleep(Duration::from_millis(550));
    send_sigint(&child2);
    let output2 = child2.wait_with_output().unwrap();
    assert_eq!(output2.status.code(), Some(0));
    assert_eq!(stub.count(), 0);
    assert_eq!(std::fs::read_to_string(&tracked).unwrap(), dirty_body2);
    let stdout2 = String::from_utf8(output2.stdout).unwrap();
    let lines2: Vec<&str> = stdout2.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines2.len(), 1, "expected 1 NDJSON line, got: {stdout2}");
    let rep2: Value = serde_json::from_str(lines2[0]).expect("valid NDJSON report");
    assert_eq!(rep2["ok"], false);
    assert_eq!(rep2["files"][0]["error_code"], "dirty_git");
}

#[cfg(unix)]
#[test]
fn fill_watch_glob_triggers_matching_files_and_respects_gitignore() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    std::fs::create_dir_all(src.join("nested")).unwrap();
    std::fs::write(dir.path().join(".gitignore"), "ignored.rs\n").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet glob_filled = 1;\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Glob starts cleanly with zero initial matches, fills new matching .rs, ignores .txt and .gitignore'd .rs.
    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "fill",
            "--watch",
            "--write",
            "--interval-ms",
            "100",
            "src/**/*.rs",
        ],
    );
    thread::sleep(Duration::from_millis(200));
    let notes = src.join("notes.txt");
    let ignored = src.join("ignored.rs");
    let nested = src.join("nested").join("app.rs");
    std::fs::write(&notes, "// MERCURY:FILL skip txt\n").unwrap();
    std::fs::write(&ignored, "// MERCURY:FILL skip ignored\n").unwrap();
    std::fs::write(&nested, "fn app() {\n    // MERCURY:FILL fill app\n}\n").unwrap();

    assert!(
        wait_until(Duration::from_secs(5), || {
            std::fs::read_to_string(&nested)
                .map(|s| s.contains("let glob_filled = 1;"))
                .unwrap_or(false)
        }),
        "glob watch did not fill matching file"
    );
    thread::sleep(Duration::from_millis(350));
    send_sigint(&child);
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(stub.count(), 1, "only matching non-ignored .rs should fill");
    assert_eq!(
        std::fs::read_to_string(&notes).unwrap(),
        "// MERCURY:FILL skip txt\n"
    );
    assert_eq!(
        std::fs::read_to_string(&ignored).unwrap(),
        "// MERCURY:FILL skip ignored\n"
    );

    // 2. With --include-ignored, gitignored matching .rs file IS filled.
    let child2 = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "fill",
            "--watch",
            "--write",
            "--include-ignored",
            "--interval-ms",
            "100",
            "src/**/*.rs",
        ],
    );
    thread::sleep(Duration::from_millis(200));
    std::fs::write(
        &ignored,
        "fn ign() {\n    // MERCURY:FILL fill ignored\n}\n",
    )
    .unwrap();
    assert!(
        wait_until(Duration::from_secs(5), || {
            std::fs::read_to_string(&ignored)
                .map(|s| s.contains("let glob_filled = 1;"))
                .unwrap_or(false)
        }),
        "glob watch with --include-ignored did not fill ignored.rs"
    );
    send_sigint(&child2);
    let output2 = child2.wait_with_output().unwrap();
    assert_eq!(output2.status.code(), Some(0));
}

#[test]
fn fill_watch_max_cost_failed_cycle_exits_nonzero() {
    let dir = tempfile::tempdir().unwrap();
    let watch_dir = dir.path().join("src");
    std::fs::create_dir_all(&watch_dir).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nlet x = 42;\n```")));
    let cfg = dir.path().join("mercury.toml");
    std::fs::write(
        &cfg,
        format!(
            "default = \"stub\"\n[providers.stub]\nbase_url = \"{}\"\nmodel = \"stub-model\"\nprice_in_per_mtok = 1000.0\nprice_out_per_mtok = 1000.0\n",
            stub.url
        ),
    )
    .unwrap();

    let child = spawn_watch(
        dir.path(),
        &cfg,
        &[
            "--json",
            "--max-cost",
            "0.0001",
            "fill",
            "--watch",
            "--write",
            "--max-tokens",
            "256",
            "--interval-ms",
            "100",
            watch_dir.to_str().unwrap(),
        ],
    );

    thread::sleep(Duration::from_millis(200));
    let original = "fn main() {\n    // MERCURY:FILL set x\n}\n";
    let target = watch_dir.join("main.rs");
    std::fs::write(&target, original).unwrap();

    let output = child
        .wait_with_output()
        .expect("watch process exits on budget failure");
    assert_eq!(
        output.status.code(),
        Some(1),
        "expected exit 1 on budget-failed cycle, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(std::fs::read_to_string(&target).unwrap(), original);
    assert_eq!(stub.count(), 0);

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected 1 NDJSON line, got: {stdout}");
    let report: Value = serde_json::from_str(lines[0]).expect("compact JSON RunReport");
    assert_eq!(report["ok"], false);
    assert!(report["files"][0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("spend limit"));
}

#[test]
fn cli_edit_expands_globs_directories_respects_gitignore_and_validates_lines() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join(".gitignore"), "ignored.rs\n").unwrap();
    std::fs::create_dir_all(root.join("src/nested")).unwrap();
    std::fs::create_dir_all(root.join("src/target")).unwrap();
    std::fs::create_dir_all(root.join("app/[id]")).unwrap();
    std::fs::write(root.join("src/a.rs"), "fn a() {}\n").unwrap();
    std::fs::write(root.join("src/nested/b.rs"), "fn b() {}\n").unwrap();
    std::fs::write(root.join("src/ignored.rs"), "fn ignored() {}\n").unwrap();
    std::fs::write(root.join("src/target/gen.rs"), "fn gen() {}\n").unwrap();
    std::fs::write(root.join("src/blob.rs"), [0u8, 1, 2, 3]).unwrap();
    std::fs::write(root.join("app/[id]/page.tsx"), "export const x = 1;\n").unwrap();

    let stub = Stub::start_concurrent(|_, _| (200, reply("```rust\n// updated\n```")));
    let cfg = stub_config(root, &stub.url);

    // 1. Quoted recursive glob expands .gitignore-filtered text files and skips binaries/target.
    let out = mercury(root, &cfg)
        .args(["--json", "edit", "src/**/*.rs", "-i", "update"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    let paths: Vec<String> = v["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap().replace('\\', "/"))
        .collect();
    assert_eq!(paths, vec!["src/a.rs", "src/nested/b.rs"]);

    // 2. Directory expansion + --include-ignored includes gitignored file, still skips target/ and binary.
    let out = mercury(root, &cfg)
        .args(["--json", "edit", "src", "--include-ignored", "-i", "update"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let paths: Vec<String> = v["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap().replace('\\', "/"))
        .collect();
    assert_eq!(paths, vec!["src/a.rs", "src/ignored.rs", "src/nested/b.rs"]);

    // 3. Literal file with brackets works as a literal path.
    let out = mercury(root, &cfg)
        .args(["--json", "edit", "app/[id]/page.tsx", "-i", "update"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["files"].as_array().unwrap().len(), 1);
    assert_eq!(
        v["files"][0]["path"].as_str().unwrap().replace('\\', "/"),
        "app/[id]/page.tsx"
    );

    // 4. --lines with a directory/glob expanding to >=2 files fails with exit code 2 before any LLM call.
    let before = stub.count();
    let out = mercury(root, &cfg)
        .args([
            "--json",
            "edit",
            "src/**/*.rs",
            "--lines",
            "1:1",
            "-i",
            "update",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(stub.count(), before);

    // 5. Invalid glob fails with exit code 2 before any LLM call.
    mercury(root, &cfg)
        .args(["edit", "[z-a].rs", "-i", "update"])
        .assert()
        .code(2);
    assert_eq!(stub.count(), before);
}

#[test]
fn cli_fill_expands_directories_globs_skips_unmarked_and_keeps_explicit_strict() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("src/sub")).unwrap();
    std::fs::write(
        root.join("src/marked.rs"),
        "fn a() {\n    // MERCURY:FILL return 1\n}\n",
    )
    .unwrap();
    std::fs::write(root.join("src/unmarked.rs"), "fn b() {}\n").unwrap();
    std::fs::write(
        root.join("src/sub/custom.rs"),
        "fn c() {\n    // CUSTOM:FILL return 2\n}\n",
    )
    .unwrap();

    let stub = Stub::start_concurrent(|_, _| (200, reply("```rust\nlet x = 1;\n```")));
    let cfg = stub_config(root, &stub.url);

    // 1. Directory fill skips unmarked files and writes only the marked file.
    let out = mercury(root, &cfg)
        .args(["--json", "fill", "src", "--write"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    let paths: Vec<String> = v["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap().replace('\\', "/"))
        .collect();
    assert_eq!(paths, vec!["src/marked.rs"]);
    assert!(std::fs::read_to_string(root.join("src/marked.rs"))
        .unwrap()
        .contains("let x = 1;"));
    assert_eq!(
        std::fs::read_to_string(root.join("src/unmarked.rs")).unwrap(),
        "fn b() {}\n"
    );

    // 2. Glob fill with custom --marker matches only the custom-marked file.
    let out = mercury(root, &cfg)
        .args(["--json", "fill", "src/**/*.rs", "--marker", "CUSTOM:FILL"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["files"].as_array().unwrap().len(), 1);
    assert_eq!(
        v["files"][0]["path"].as_str().unwrap().replace('\\', "/"),
        "src/sub/custom.rs"
    );

    // 3. Directory with zero matching markers fails before any LLM call.
    let before = stub.count();
    let out = mercury(root, &cfg)
        .args(["--json", "fill", "src", "--marker", "NONE:HERE"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["error"].as_str().unwrap().contains("NONE:HERE"));
    assert_eq!(stub.count(), before);

    // 4. Explicit literal unmarked file still fails strictly.
    let out = mercury(root, &cfg)
        .args(["--json", "fill", "src/unmarked.rs"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("not found"));
    assert_eq!(stub.count(), before);
}

#[test]
fn mcp_edit_and_fill_expand_directories_globs_and_validate_lines() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join(".gitignore"), "ignored.rs\n").unwrap();
    std::fs::create_dir_all(root.join("pkg")).unwrap();
    std::fs::write(
        root.join("pkg/a.rs"),
        "fn a() {\n    // MERCURY:FILL body\n}\n",
    )
    .unwrap();
    std::fs::write(root.join("pkg/b.rs"), "fn b() {}\n").unwrap();
    std::fs::write(root.join("pkg/ignored.rs"), "fn ign() {}\n").unwrap();

    let stub = Stub::start_concurrent(|_, _| (200, reply("```rust\nlet ok = true;\n```")));
    let cfg = stub_config(root, &stub.url);

    let requests = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["pkg/**/*.rs"],"instruction":"update"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["pkg"],"instruction":"update","include_ignored":true}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["pkg"],"instruction":"update","lines":"1:1"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"pkg","write":true}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"files":["pkg/b.rs"]}}}),
    ];
    let mut stdin = String::new();
    for req in &requests {
        stdin.push_str(&req.to_string());
        stdin.push('\n');
    }

    let out = mercury(root, &cfg)
        .arg("mcp")
        .write_stdin(stdin)
        .assert()
        .success()
        .get_output()
        .clone();
    let responses: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("valid JSON-RPC response"))
        .collect();
    let by_id = |id: i64| -> &Value {
        responses
            .iter()
            .find(|r| r["id"] == id)
            .unwrap_or_else(|| panic!("missing response for id {id}: {responses:?}"))
    };

    // id 1: glob edit expands pkg/a.rs and pkg/b.rs (skips ignored.rs).
    let r1 = by_id(1);
    assert_eq!(r1["result"]["isError"], false, "r1={r1}");
    let r1_paths: Vec<String> = r1["result"]["structuredContent"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap().replace('\\', "/"))
        .collect();
    assert_eq!(r1_paths, vec!["pkg/a.rs", "pkg/b.rs"]);

    // id 2: directory edit with include_ignored includes pkg/ignored.rs.
    let r2 = by_id(2);
    assert_eq!(r2["result"]["isError"], false, "r2={r2}");
    let r2_paths: Vec<String> = r2["result"]["structuredContent"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap().replace('\\', "/"))
        .collect();
    assert_eq!(r2_paths, vec!["pkg/a.rs", "pkg/b.rs", "pkg/ignored.rs"]);

    // id 3: lines with multi-file directory returns JSON-RPC InvalidParams (-32602).
    let r3 = by_id(3);
    assert_eq!(r3["error"]["code"], -32602, "r3={r3}");

    // id 4: mercury_fill with directory `file` skips unmarked pkg/b.rs and writes pkg/a.rs.
    let r4 = by_id(4);
    assert_eq!(r4["result"]["isError"], false, "r4={r4}");
    let r4_files = r4["result"]["structuredContent"]["files"]
        .as_array()
        .unwrap();
    assert_eq!(r4_files.len(), 1);
    assert_eq!(
        r4_files[0]["path"].as_str().unwrap().replace('\\', "/"),
        "pkg/a.rs"
    );
    assert_eq!(r4_files[0]["written"], true);

    // id 5: explicit unmarked file in mercury_fill still reports missing marker error.
    let r5 = by_id(5);
    assert_eq!(r5["result"]["isError"], true, "r5={r5}");
    assert!(r5["result"]["structuredContent"]["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("not found"));
}

#[test]
fn fill_multi_marker_failure_aggregates_errors_exits_partial_and_reports_usage() {
    let dir = tempfile::tempdir().unwrap();
    let orig = "\
fn demo() {
    // MERCURY:FILL marker-empty
    let a = 1;
    // MERCURY:FILL marker-ok
    let b = 2;
    // MERCURY:FILL marker-trunc
}
";
    std::fs::write(dir.path().join("multi.rs"), orig).unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("What belongs in the hole: marker-empty") {
            (200, reply("```rs\n\n```"))
        } else if prompt.contains("What belongs in the hole: marker-ok") {
            (200, reply("```rs\nlet ok = 42;\n```"))
        } else {
            let mut r = reply("```rs\nlet cut = 99");
            r["choices"][0]["finish_reason"] = json!("length");
            (200, r)
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // JSON mode: exit 4 (PARTIAL), both failing markers in line order, full usage preserved.
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "multi.rs", "--write"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["ok"], false);
    let err = report["files"][0]["error"].as_str().unwrap();
    let pos_empty = err
        .find("multi.rs:2: model returned an empty fill")
        .unwrap_or_else(|| panic!("missing line 2 error: {err}"));
    let pos_trunc = err
        .find("multi.rs:6: fill output was cut off (finish_reason=length)")
        .unwrap_or_else(|| panic!("missing line 6 error: {err}"));
    assert!(
        pos_empty < pos_trunc,
        "expected marker errors in line order, got: {err}"
    );
    assert_eq!(report["files"][0]["meta"]["usage"]["prompt_tokens"], 300);
    assert_eq!(
        report["files"][0]["meta"]["usage"]["completion_tokens"],
        150
    );
    assert_eq!(report["usage"]["prompt_tokens"], 300);
    assert_eq!(report["usage"]["completion_tokens"], 150);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("multi.rs")).unwrap(),
        orig
    );

    // Human mode: stderr prints both marker errors and the combined usage summary.
    let out = mercury(dir.path(), &cfg)
        .args(["fill", "multi.rs", "--write"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("multi.rs:2: model returned an empty fill"));
    assert!(stderr.contains("multi.rs:6: fill output was cut off (finish_reason=length)"));
    assert!(
        stderr.contains("300 in + 150 out tok"),
        "expected stderr usage stats on failed fill, got:\n{stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("multi.rs")).unwrap(),
        orig
    );
}

#[test]
fn fill_multi_marker_two_succeed_one_fails_reports_partial_usage_and_stderr_stats() {
    let dir = tempfile::tempdir().unwrap();
    let orig = "\
fn demo() {
    // MERCURY:FILL marker-1
    // MERCURY:FILL marker-2
    // MERCURY:FILL marker-3
}
";
    std::fs::write(dir.path().join("three.rs"), orig).unwrap();

    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("What belongs in the hole: marker-3") {
            (200, reply("```rs\n\n```"))
        } else {
            (200, reply("```rs\nlet x = 1;\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let out = mercury(dir.path(), &cfg)
        .args(["--json", "fill", "three.rs", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["ok"], false);
    assert!(report["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("three.rs:4: model returned an empty fill"));
    assert_eq!(report["files"][0]["meta"]["usage"]["prompt_tokens"], 300);
    assert_eq!(
        report["files"][0]["meta"]["usage"]["completion_tokens"],
        150
    );
    assert_eq!(report["usage"]["prompt_tokens"], 300);
    assert_eq!(report["usage"]["completion_tokens"], 150);

    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("300 in + 150 out tok"),
        "expected stderr usage stats, got:\n{stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("three.rs")).unwrap(),
        orig
    );
}

#[test]
fn edit_post_llm_failures_preserve_usage_while_pre_llm_keeps_meta_none() {
    let dir = tempfile::tempdir().unwrap();
    let orig = "use std::fs;\nfn main() {}\n";
    std::fs::write(dir.path().join("a.rs"), orig).unwrap();
    std::fs::write(dir.path().join("nomarker.rs"), orig).unwrap();

    // 1. Truncated edit -> exit 4, meta + usage preserved
    let trunc_stub = Stub::start(|_, _| {
        let mut r = reply("```rs\nfn main(");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let trunc_cfg = stub_config(dir.path(), &trunc_stub.url);
    let out = mercury(dir.path(), &trunc_cfg)
        .args(["--json", "edit", "a.rs", "-i", "update", "--write"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["meta"]["usage"]["prompt_tokens"], 100);
    assert_eq!(report["files"][0]["meta"]["usage"]["completion_tokens"], 50);
    assert_eq!(report["usage"]["prompt_tokens"], 100);
    assert_eq!(report["usage"]["completion_tokens"], 50);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.rs")).unwrap(),
        orig
    );

    // 2. Empty edit -> exit 1, meta + usage preserved
    let empty_stub = Stub::start(|_, _| (200, reply("```rs\n\n```")));
    let empty_cfg = stub_config(dir.path(), &empty_stub.url);
    let out = mercury(dir.path(), &empty_cfg)
        .args(["--json", "edit", "a.rs", "-i", "update", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["meta"]["usage"]["prompt_tokens"], 100);
    assert_eq!(report["usage"]["completion_tokens"], 50);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.rs")).unwrap(),
        orig
    );

    // 3. Safety-guard rejection -> exit 1, meta + usage preserved
    let guard_stub = Stub::start(|_, _| {
        (
            200,
            reply("```rs\n// ... existing code ...\nfn main() {}\n```"),
        )
    });
    let guard_cfg = stub_config(dir.path(), &guard_stub.url);
    let out = mercury(dir.path(), &guard_cfg)
        .args(["--json", "edit", "a.rs", "-i", "update", "--write"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["files"][0]["meta"]["usage"]["prompt_tokens"], 100);
    assert_eq!(report["usage"]["completion_tokens"], 50);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.rs")).unwrap(),
        orig
    );

    // 4. Pre-LLM failures (missing file, missing marker) keep meta: None and usage: 0
    for args in [
        vec!["--json", "edit", "missing.rs", "-i", "update"],
        vec!["--json", "fill", "nomarker.rs"],
    ] {
        let out = mercury(dir.path(), &guard_cfg)
            .args(&args)
            .assert()
            .code(1)
            .get_output()
            .clone();
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["ok"], false);
        assert!(
            report["files"][0].get("meta").is_none(),
            "expected meta omitted for {args:?}, got: {report}"
        );
        assert_eq!(report["usage"]["prompt_tokens"], 0);
        assert_eq!(report["usage"]["completion_tokens"], 0);
    }
}

#[test]
fn mcp_and_batch_fill_failure_preserve_partial_usage_and_marker_errors() {
    let dir = tempfile::tempdir().unwrap();
    let orig = "\
fn demo() {
    // MERCURY:FILL ok-one
    // MERCURY:FILL fail-empty
}
";
    std::fs::write(dir.path().join("f.rs"), orig).unwrap();

    let stub = Stub::start(|req, _| {
        if user_prompt(req).contains("What belongs in the hole: fail-empty") {
            (200, reply("```rs\n\n```"))
        } else {
            (200, reply("```rs\nlet a = 1;\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Batch JSONL preserves FileReport.meta and marker error.
    let out = mercury(dir.path(), &cfg)
        .args(["batch"])
        .write_stdin(r#"{"id":"b1","op":"fill","file":"f.rs"}"#)
        .assert()
        .code(1)
        .get_output()
        .clone();
    let line = String::from_utf8(out.stdout).unwrap();
    let row: Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(row["id"], "b1");
    assert_eq!(row["ok"], false);
    assert!(row["error"]
        .as_str()
        .unwrap()
        .contains("f.rs:3: model returned an empty fill"));
    assert_eq!(row["meta"]["usage"]["prompt_tokens"], 200);
    assert_eq!(row["meta"]["usage"]["completion_tokens"], 100);

    // MCP mercury_fill preserves FileReport.meta, RunReport.usage, and marker error.
    let stdin = format!(
        "{}\n{}\n",
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"f.rs"}}}),
    );
    let out = mercury(dir.path(), &cfg)
        .args(["mcp"])
        .write_stdin(stdin)
        .assert()
        .success()
        .get_output()
        .clone();
    let responses: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let call_resp = &responses[1];
    assert_eq!(call_resp["result"]["isError"], true);
    let payload: Value =
        serde_json::from_str(call_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(payload["ok"], false);
    assert!(payload["files"][0]["error"]
        .as_str()
        .unwrap()
        .contains("f.rs:3: model returned an empty fill"));
    assert_eq!(payload["files"][0]["meta"]["usage"]["prompt_tokens"], 200);
    assert_eq!(
        payload["files"][0]["meta"]["usage"]["completion_tokens"],
        100
    );
    assert_eq!(payload["usage"]["prompt_tokens"], 200);
    assert_eq!(payload["usage"]["completion_tokens"], 100);
}

#[test]
fn mcp_concurrent_streaming_generate_keeps_ping_latency_low_and_orders_progress_before_reply() {
    use std::collections::HashMap;
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let dir = tempfile::tempdir().unwrap();
    let delta_count = 200usize;
    let deltas: Vec<String> = (0..delta_count).map(|i| format!("w{i} ")).collect();
    let expected_text: String = deltas.concat();
    let sse_body = {
        let refs: Vec<&str> = deltas.iter().map(String::as_str).collect();
        sse(&refs, "stop")
    };

    let stub = Stub::start(move |_, _| (200, sse_body.clone()));
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir.path())
        .arg("--config")
        .arg(&cfg)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .args(["-j", "8", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (frame_tx, frame_rx) = mpsc::channel();
    let reader_handle = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            let frame: Value = serde_json::from_str(&line).unwrap();
            let _ = frame_tx.send((Instant::now(), frame));
        }
    });

    // Warm up the server with an initial ping so startup time is excluded.
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc": "2.0", "id": 1000, "method": "ping"})
    )
    .unwrap();
    stdin.flush().unwrap();
    let (_, warmup) = frame_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("warmup ping reply");
    assert_eq!(warmup["id"], 1000);

    let stream_count = 8u64;
    for id in 1..=stream_count {
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": "mercury_generate",
                    "arguments": { "prompt": format!("stream-{id}") },
                    "_meta": { "progressToken": format!("tok-{id}") }
                }
            })
        )
        .unwrap();
    }
    let ping_sent = Instant::now();
    for ping_id in 1001..=1004u64 {
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc": "2.0", "id": ping_id, "method": "ping"})
        )
        .unwrap();
    }
    stdin.flush().unwrap();
    drop(stdin);

    let mut ping_latencies = Vec::new();
    let mut progress_by_token: HashMap<String, Vec<Value>> = HashMap::new();
    let mut replies_seen: HashMap<u64, Value> = HashMap::new();

    while let Ok((arrived_at, frame)) = frame_rx.recv_timeout(Duration::from_secs(10)) {
        if frame.get("method").and_then(Value::as_str) == Some("notifications/progress") {
            let token = frame["params"]["progressToken"]
                .as_str()
                .unwrap()
                .to_owned();
            let call_id: u64 = token.strip_prefix("tok-").unwrap().parse().unwrap();
            assert!(
                !replies_seen.contains_key(&call_id),
                "progress notification for {token} arrived after final reply"
            );
            progress_by_token.entry(token).or_default().push(frame);
        } else if let Some(id) = frame.get("id").and_then(Value::as_u64) {
            if id >= 1001 {
                assert_eq!(frame["result"], json!({}));
                ping_latencies.push(arrived_at.duration_since(ping_sent));
            } else {
                replies_seen.insert(id, frame);
            }
        }
    }

    reader_handle.join().unwrap();
    assert!(child.wait().unwrap().success());

    assert_eq!(ping_latencies.len(), 4);
    for latency in &ping_latencies {
        assert!(
            *latency < Duration::from_secs(2),
            "concurrent ping latency too high: {latency:?}"
        );
    }

    assert_eq!(replies_seen.len(), stream_count as usize);
    for id in 1..=stream_count {
        let reply = &replies_seen[&id];
        assert_eq!(reply["result"]["isError"], false, "reply {id}: {reply}");
        assert_eq!(
            reply["result"]["structuredContent"]["output"],
            expected_text
        );

        let token = format!("tok-{id}");
        let notes = progress_by_token
            .get(&token)
            .expect("expected progress notifications for token");
        assert!(
            !notes.is_empty() && notes.len() < delta_count,
            "expected coalesced progress frames for {token}, got {}",
            notes.len()
        );
        let mut combined = String::new();
        for (idx, note) in notes.iter().enumerate() {
            assert_eq!(note["params"]["progress"], (idx + 1) as u64);
            combined.push_str(note["params"]["message"].as_str().unwrap());
        }
        assert_eq!(combined, expected_text);
    }
}

#[test]
fn structured_error_info_across_cli_json_and_logs() {
    // 1. HTTP 429 with Retry-After: 1 -> rate_limited, retryable: true, http_status: 429, retry_after_ms: 1000
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url_429 = format!("http://{}/v1", listener.local_addr().unwrap());
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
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
            let _ = reader.read_exact(&mut body);
            let resp = r#"{"error":{"message":"slow down"}}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after: 1\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{resp}",
                resp.len()
            );
        }
    });

    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), &url_429);
    let out = mercury(dir.path(), &cfg)
        .args(["gen", "--json", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).expect("valid JSON error");
    assert_eq!(v["ok"], false);
    assert!(v["error"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(v["error_code"], "rate_limited");
    assert_eq!(v["retryable"], true);
    assert_eq!(v["http_status"], 429);
    assert_eq!(v["retry_after_ms"], 1000);
    assert_eq!(v["provider"], "stub");

    // Request log should record the same structured error metadata.
    let logs_out = mercury(dir.path(), &cfg)
        .args(["logs", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let logs_v: Value = serde_json::from_slice(&logs_out.stdout).expect("valid logs JSON");
    let entry = logs_v["entries"].as_array().unwrap().last().unwrap();
    assert_eq!(entry["status"], "error");
    assert_eq!(entry["error_code"], "rate_limited");
    assert_eq!(entry["retryable"], true);
    assert_eq!(entry["http_status"], 429);
    assert_eq!(entry["retry_after_ms"], 1000);

    // 2. HTTP 401 -> auth_failed, retryable: false, exit 1
    let stub_401 = Stub::start(|_, _| (401, json!({"error": {"message": "bad key"}})));
    let cfg_401 = stub_config(dir.path(), &stub_401.url);
    let out = mercury(dir.path(), &cfg_401)
        .args(["gen", "--json", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error_code"], "auth_failed");
    assert_eq!(v["retryable"], false);
    assert_eq!(v["http_status"], 401);
    assert_eq!(v["provider"], "stub");

    // 3. Unreachable base_url -> connection_refused, retryable: true, exit 1
    let closed_port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let cfg_refused = stub_config(dir.path(), &format!("http://127.0.0.1:{closed_port}/v1"));
    let out = mercury(dir.path(), &cfg_refused)
        .args(["gen", "--json", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error_code"], "connection_refused");
    assert_eq!(v["retryable"], true);
    assert_eq!(v["provider"], "stub");

    // 4. Budget exceeded -> budget_exceeded, retryable: false, exit 1
    let out = mercury(dir.path(), &cfg_401)
        .args(["gen", "--json", "--max-cost", "0.000001", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error_code"], "budget_exceeded");
    assert_eq!(v["retryable"], false);

    // 5. Usage error -> usage_error, retryable: false, exit 2
    let out = mercury(dir.path(), &cfg_401)
        .args(["gen", "--json", ""])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error_code"], "usage_error");
    assert_eq!(v["retryable"], false);
}

#[test]
fn structured_error_info_across_edit_fill_batch_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("edit.rs"), "fn a() {}\n").unwrap();
    std::fs::write(
        dir.path().join("fill.rs"),
        "fn b() {\n    // MERCURY:FILL body\n}\n",
    )
    .unwrap();

    let stub_401 = Stub::start(|_, _| (401, json!({"error": {"message": "unauthorized"}})));
    let cfg = stub_config(dir.path(), &stub_401.url);

    // edit --json
    let out = mercury(dir.path(), &cfg)
        .args(["edit", "edit.rs", "-i", "rename a", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    let f = &v["files"][0];
    assert_eq!(f["ok"], false);
    assert_eq!(f["error_code"], "auth_failed");
    assert_eq!(f["retryable"], false);
    assert_eq!(f["http_status"], 401);
    assert_eq!(f["provider"], "stub");

    // fill --json
    let out = mercury(dir.path(), &cfg)
        .args(["fill", "fill.rs", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    let f = &v["files"][0];
    assert_eq!(f["error_code"], "auth_failed");
    assert_eq!(f["retryable"], false);
    assert_eq!(f["http_status"], 401);

    // batch with --fail-fast: first fails with auth_failed, second skipped with cancelled
    let jobs = concat!(
        "{\"id\":\"j1\",\"op\":\"gen\",\"prompt\":\"first\"}\n",
        "{\"id\":\"j2\",\"op\":\"gen\",\"prompt\":\"second\"}\n"
    );
    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--fail-fast", "-j", "1", "--json"])
        .write_stdin(jobs)
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["results"][0]["error_code"], "auth_failed");
    assert_eq!(v["results"][0]["retryable"], false);
    assert_eq!(v["results"][0]["http_status"], 401);
    assert_eq!(v["results"][1]["error_code"], "cancelled");
    assert_eq!(v["results"][1]["retryable"], false);

    // edit truncation emits output_truncated and exits with code 4
    let stub_trunc = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "stub-dllm",
                "choices": [{ "message": { "role": "assistant", "content": "partial" }, "finish_reason": "length" }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 10 }
            }),
        )
    });
    let dir_trunc = tempfile::tempdir().unwrap();
    std::fs::write(dir_trunc.path().join("edit.rs"), "fn a() {}\n").unwrap();
    let cfg_trunc = stub_config(dir_trunc.path(), &stub_trunc.url);
    let out = mercury(dir_trunc.path(), &cfg_trunc)
        .args(["edit", "edit.rs", "-i", "rename a", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["files"][0]["error_code"], "output_truncated");
    assert_eq!(v["files"][0]["retryable"], false);

    // MCP tools/list documents optional error fields and ToolExecution emits structuredContent
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
        }),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "mercury_generate", "arguments": {"prompt": "hi"}}
        }),
    ];
    let stdin: String = requests.iter().map(|r| format!("{r}\n")).collect();
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(stdin)
        .assert()
        .success()
        .get_output()
        .clone();
    let responses: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let list_resp = responses.iter().find(|r| r["id"] == 2).unwrap();
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    let edit_tool = tools.iter().find(|t| t["name"] == "mercury_edit").unwrap();
    let file_props = &edit_tool["outputSchema"]["properties"]["files"]["items"]["properties"];
    assert_eq!(file_props["error_code"]["type"], "string");
    assert_eq!(file_props["retryable"]["type"], "boolean");
    assert_eq!(file_props["retry_after_ms"]["type"], "integer");
    assert_eq!(file_props["http_status"]["type"], "integer");
    assert_eq!(file_props["provider"]["type"], "string");

    let batch_tool = tools.iter().find(|t| t["name"] == "mercury_batch").unwrap();
    let batch_props = &batch_tool["outputSchema"]["properties"]["results"]["items"]["properties"];
    assert_eq!(batch_props["error_code"]["type"], "string");
    assert_eq!(batch_props["retryable"]["type"], "boolean");

    let call_resp = responses.iter().find(|r| r["id"] == 3).unwrap();
    let call_res = &call_resp["result"];
    assert_eq!(call_res["isError"], true);
    assert!(call_res["content"][0]["text"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let sc = &call_res["structuredContent"];
    assert_eq!(sc["ok"], false);
    assert!(sc["error"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(sc["error_code"], "auth_failed");
    assert_eq!(sc["retryable"], false);
    assert_eq!(sc["http_status"], 401);
    assert_eq!(sc["provider"], "stub");
}

#[test]
fn non_tty_edit_fill_and_batch_emit_no_ansi_progress_and_accept_no_progress_flag() {
    let dir = tempfile::tempdir().unwrap();
    let edit_file = dir.path().join("edit.rs");
    let fill_file = dir.path().join("fill.rs");
    std::fs::write(&edit_file, "fn main() {}\n").unwrap();
    std::fs::write(&fill_file, "fn fill() {\n    // MERCURY:FILL return 1\n}\n").unwrap();

    let stub = Stub::start(|req, _n| {
        let prompt = req["messages"]
            .as_array()
            .and_then(|m| m.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        if prompt.contains("MERCURY:FILL") {
            (200, reply("```rust\n    let x = 1;\n```"))
        } else {
            (200, reply("fn main() { println!(\"hi\"); }\n"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Non-TTY `edit` without `--no-progress`: no ANSI clear escapes on stderr.
    let edit_out = mercury(dir.path(), &cfg)
        .args(["edit", edit_file.to_str().unwrap(), "-i", "add print"])
        .assert()
        .success()
        .get_output()
        .clone();
    let edit_stderr = String::from_utf8(edit_out.stderr).unwrap();
    assert!(
        !edit_stderr.contains("\x1b[2K"),
        "unexpected ANSI in stderr: {edit_stderr:?}"
    );
    assert!(
        !edit_stderr.contains('\r'),
        "unexpected CR in stderr: {edit_stderr:?}"
    );

    // Global `--no-progress` accepted before subcommand on `fill`.
    let fill_out = mercury(dir.path(), &cfg)
        .args(["--no-progress", "fill", fill_file.to_str().unwrap()])
        .assert()
        .success()
        .get_output()
        .clone();
    let fill_stderr = String::from_utf8(fill_out.stderr).unwrap();
    assert!(
        !fill_stderr.contains("\x1b[2K"),
        "unexpected ANSI in stderr: {fill_stderr:?}"
    );
    assert!(
        !fill_stderr.contains('\r'),
        "unexpected CR in stderr: {fill_stderr:?}"
    );

    // Global `--no-progress` accepted after subcommand on `batch`.
    let jobs = format!(
        "{}\n{}\n",
        json!({ "id": "e1", "op": "edit", "file": edit_file, "instruction": "add print" }),
        json!({ "id": "f1", "op": "fill", "file": fill_file }),
    );
    let batch_out = mercury(dir.path(), &cfg)
        .args(["batch", "--no-progress"])
        .write_stdin(jobs)
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_stdout = String::from_utf8(batch_out.stdout).unwrap();
    let batch_stderr = String::from_utf8(batch_out.stderr).unwrap();
    assert!(
        !batch_stderr.contains("\x1b[2K"),
        "unexpected ANSI in stderr: {batch_stderr:?}"
    );
    assert!(
        !batch_stderr.contains('\r'),
        "unexpected CR in stderr: {batch_stderr:?}"
    );
    let lines: Vec<Value> = batch_stdout
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("valid JSONL line"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["id"], "e1");
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[1]["id"], "f1");
    assert_eq!(lines[1]["ok"], true);
}

#[test]
fn batch_no_progress_with_json_and_fail_fast_preserves_contracts() {
    let dir = tempfile::tempdir().unwrap();
    let ok_file = dir.path().join("ok.rs");
    let missing_file = dir.path().join("missing.rs");
    std::fs::write(&ok_file, "fn main() {}\n").unwrap();

    let stub = Stub::start(|_req, _n| (200, reply("fn main() { println!(\"ok\"); }\n")));
    let cfg = stub_config(dir.path(), &stub.url);

    let jobs = format!(
        "{}\n{}\n{}\n",
        json!({ "id": "j1", "op": "edit", "file": ok_file, "instruction": "add print" }),
        json!({ "id": "j2", "op": "edit", "file": missing_file, "instruction": "add print" }),
        json!({ "id": "j3", "op": "gen", "prompt": "skipped" }),
    );

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "batch", "--json", "--fail-fast", "--no-progress"])
        .write_stdin(jobs)
        .assert()
        .code(4)
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        !stderr.contains("\x1b[2K"),
        "unexpected ANSI in stderr: {stderr:?}"
    );
    assert!(
        !stderr.contains('\r'),
        "unexpected CR in stderr: {stderr:?}"
    );

    let body: Value = serde_json::from_slice(&out.stdout).expect("valid batch --json output");
    assert_eq!(body["ok"], false);
    let results = body["results"].as_array().expect("results array");
    assert_eq!(results.len(), 3);
    assert_eq!(results[0]["id"], "j1");
    assert_eq!(results[0]["ok"], true);
    assert_eq!(results[1]["id"], "j2");
    assert_eq!(results[1]["ok"], false);
    assert_eq!(results[2]["id"], "j3");
    assert_eq!(results[2]["ok"], false);
    assert_eq!(results[2]["error"], "skipped due to --fail-fast");
}

#[test]
fn edit_and_fill_stdin_filter_mode_stdout_json_and_dry_run() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let is_fill = req["messages"]
            .as_array()
            .and_then(|msgs| msgs.first())
            .and_then(|m| m["content"].as_str())
            .is_some_and(|s| s.contains("infilling"));
        if is_fill {
            (200, reply("```rust\nprintln!(\"filled\");\n```"))
        } else {
            (200, reply("```rust\n// added comment\nfn a() {}\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. `mercury edit - --filename src/a.rs -i "..."` writes edited code to stdout and stats to stderr,
    // without touching disk (src/a.rs does not exist).
    let out = mercury(dir.path(), &cfg)
        .args(["edit", "-", "--filename", "src/a.rs", "-i", "add comment"])
        .write_stdin("fn a() {}\n")
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "// added comment\nfn a() {}\n"
    );
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("mercury: 1 file(s)"), "stderr={stderr}");
    assert!(!dir.path().join("src/a.rs").exists());

    // 2. `mercury fill - --filename src/a.rs` writes filled code to stdout.
    let fill_out = mercury(dir.path(), &cfg)
        .args(["fill", "-", "--filename", "src/a.rs"])
        .write_stdin("fn a() {\n    // MERCURY:FILL\n}\n")
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(fill_out.stdout).unwrap(),
        "fn a() {\n    println!(\"filled\");\n}\n"
    );
    assert!(!dir.path().join("src/a.rs").exists());

    // 3. `--json` preserves RunReport / FileReport schema with normalized diff headers.
    let json_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "edit",
            "-",
            "--filename",
            "./src/a.rs",
            "-i",
            "add comment",
        ])
        .write_stdin("fn a() {}\n")
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["files"][0]["path"], "./src/a.rs");
    assert_eq!(v["files"][0]["changed"], true);
    assert_eq!(v["files"][0]["written"], false);
    let diff = v["files"][0]["diff"].as_str().unwrap();
    assert!(
        diff.starts_with("--- a/src/a.rs\n+++ b/src/a.rs\n"),
        "expected normalized diff header, got:\n{diff}"
    );

    // 4. `--json` without `--filename` uses `"-"`.
    let dash_json = mercury(dir.path(), &cfg)
        .args(["--json", "edit", "-", "-i", "add comment"])
        .write_stdin("fn a() {}\n")
        .assert()
        .success()
        .get_output()
        .clone();
    let v_dash: Value = serde_json::from_slice(&dash_json.stdout).unwrap();
    assert_eq!(v_dash["ok"], true);
    assert_eq!(v_dash["files"][0]["path"], "-");
    assert!(v_dash["files"][0]["diff"]
        .as_str()
        .unwrap()
        .starts_with("--- a/-\n+++ b/-\n"));

    // 5. `--dry-run` previews stdin request without calling the provider.
    let calls_before = stub.count();
    let dry_out = mercury(dir.path(), &cfg)
        .args([
            "--dry-run",
            "edit",
            "-",
            "--filename",
            "src/a.rs",
            "-i",
            "add comment",
        ])
        .write_stdin("fn a() {}\n")
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(stub.count(), calls_before);
    assert!(String::from_utf8(dry_out.stdout)
        .unwrap()
        .contains("dry-run src/a.rs"));
}

#[test]
fn edit_and_fill_reject_invalid_stdin_combinations_with_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("unused")));
    let cfg = stub_config(dir.path(), &stub.url);

    let cases: &[(&[&str], &str)] = &[
        (&["edit", "-", "-i", "-"], "both the target file"),
        (&["edit", "-", "--write", "-i", "x"], "--write or --verify"),
        (
            &["edit", "-", "--verify", "true", "-i", "x"],
            "--write or --verify",
        ),
        (&["edit", "-", "a.rs", "-i", "x"], "other file paths"),
        (
            &["edit", "a.rs", "--filename", "b.rs", "-i", "x"],
            "--filename can only be used",
        ),
        (&["fill", "-", "--write"], "--write or --verify"),
        (&["fill", "-", "--verify", "true"], "--write or --verify"),
        (&["fill", "-", "a.rs"], "other file paths"),
        (
            &["fill", "a.rs", "--filename", "b.rs"],
            "--filename can only be used",
        ),
    ];

    for (args, expected_substr) in cases {
        let out = mercury(dir.path(), &cfg)
            .args(*args)
            .write_stdin("fn a() {}\n")
            .assert()
            .code(2)
            .get_output()
            .clone();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains(expected_substr),
            "args={args:?}: expected `{expected_substr}` in stderr, got: {stderr}"
        );
    }
    assert_eq!(stub.count(), 0, "usage errors must not call provider");
}

#[test]
fn edit_diff_headers_pass_git_apply_check_for_relative_dot_and_absolute_paths() {
    let dir = tempfile::tempdir().unwrap();
    let status = std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(dir.path())
        .status()
        .expect("git init");
    assert!(status.success(), "git init failed");

    let src_dir = dir.path().join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    let file = src_dir.join("foo.rs");
    std::fs::write(&file, "fn a() {}\n").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nfn a() {\n    let x = 1;\n}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let abs_path = file.display().to_string();
    for target in ["src/foo.rs", "./src/foo.rs", abs_path.as_str()] {
        let out = mercury(dir.path(), &cfg)
            .args(["edit", target, "-i", "add x"])
            .assert()
            .success()
            .get_output()
            .clone();
        let diff = String::from_utf8(out.stdout).unwrap();
        assert!(
            diff.starts_with("--- a/src/foo.rs\n+++ b/src/foo.rs\n"),
            "target={target}: expected normalized header, got:\n{diff}"
        );

        let mut child = std::process::Command::new("git")
            .args(["apply", "--check", "-"])
            .current_dir(dir.path())
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn git apply");
        use std::io::Write as _;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(diff.as_bytes())
            .unwrap();
        let apply_out = child.wait_with_output().unwrap();
        assert!(
            apply_out.status.success(),
            "git apply --check failed for target={target}: {}",
            String::from_utf8_lossy(&apply_out.stderr)
        );
    }
}

#[test]
fn init_mcp_dry_run_emits_normalized_diff_headers_without_double_slashes() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).unwrap();

    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env_remove("CODEX_HOME")
        .args(["init", "--mcp", "codex", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.contains("--- a/"),
        "expected unified diff:\n{stdout}"
    );
    assert!(
        !stdout.contains("a//") && !stdout.contains("b//"),
        "expected no double slashes in codex dry-run diff:\n{stdout}"
    );

    let cursor_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(dir.path())
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .args(["init", "--mcp", "cursor", "--global", "--dry-run"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cursor_stdout = String::from_utf8(cursor_out.stdout).unwrap();
    assert!(
        cursor_stdout.contains("--- a/"),
        "expected unified diff:\n{cursor_stdout}"
    );
    assert!(
        !cursor_stdout.contains("a//") && !cursor_stdout.contains("b//"),
        "expected no double slashes in cursor dry-run diff:\n{cursor_stdout}"
    );
}

#[test]
fn init_non_interactive_flags_write_starter_config() {
    for flag in ["--non-interactive", "--yes", "-y"] {
        let dir = tempfile::tempdir().unwrap();
        let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(dir.path())
            .env("XDG_CONFIG_HOME", dir.path().join("xdg"))
            .env_remove("MERCURY_CONFIG")
            .args(["init", flag])
            .assert()
            .success()
            .get_output()
            .clone();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.starts_with("wrote .mercury.toml\n"),
            "flag {flag} produced unexpected stdout: {stdout}"
        );
        let written = std::fs::read_to_string(dir.path().join(".mercury.toml")).unwrap();
        assert_eq!(written, mercury::config::STARTER_CONFIG);
    }
}

#[test]
fn undo_restores_edit_fill_and_batch_writes() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let stub = Stub::start(|req, _n| {
        let content = req["messages"][1]["content"].as_str().unwrap_or("");
        if content.contains("fn answer()") {
            (200, reply("```rust\n    42\n```"))
        } else if content.contains("fn alpha()") {
            (200, reply("```rust\nfn alpha() -> i32 { 1 }\n```"))
        } else if content.contains("fn beta()") {
            (200, reply("```rust\nfn beta() -> i32 { 2 }\n```"))
        } else {
            (200, reply("```rust\nfn gamma() -> i32 { 3 }\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let a_orig = "fn alpha() -> i32 { 0 }\n";
    let b_orig = "fn beta() -> i32 { 0 }\n";
    std::fs::write(&a, a_orig).unwrap();
    std::fs::write(&b, b_orig).unwrap();

    // 1. Multi-file `edit --write` -> `mercury undo` restores both files.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "a.rs", "b.rs", "-i", "return non-zero", "--write"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn alpha() -> i32 { 1 }\n"
    );
    assert_eq!(
        std::fs::read_to_string(&b).unwrap(),
        "fn beta() -> i32 { 2 }\n"
    );

    let undo_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .success()
        .get_output()
        .clone();
    let undo_stdout = String::from_utf8(undo_out.stdout).unwrap();
    assert!(undo_stdout.contains("restored 2 file(s) from edit snapshot"));
    assert_eq!(std::fs::read_to_string(&a).unwrap(), a_orig);
    assert_eq!(std::fs::read_to_string(&b).unwrap(), b_orig);

    // 2. `fill --write` -> `mercury undo` restores exact pre-write bytes.
    let fill_file = dir.path().join("fill.rs");
    let fill_orig = "fn answer() -> i32 {\n    // MERCURY:FILL return 42\n}\n";
    std::fs::write(&fill_file, fill_orig).unwrap();
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["fill", "fill.rs", "--write"])
        .assert()
        .success();
    assert!(std::fs::read_to_string(&fill_file).unwrap().contains("42"));

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&fill_file).unwrap(), fill_orig);

    // 3. `batch --write` -> `mercury undo` restores exact pre-write bytes.
    let c = dir.path().join("c.rs");
    let c_orig = "fn gamma() -> i32 { 0 }\n";
    std::fs::write(&c, c_orig).unwrap();
    let batch_jsonl = json!({
        "id": "b1",
        "op": "edit",
        "file": "c.rs",
        "instruction": "return 3"
    })
    .to_string();
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["batch", "--write"])
        .write_stdin(format!("{batch_jsonl}\n"))
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&c).unwrap(),
        "fn gamma() -> i32 { 3 }\n"
    );

    let batch_undo = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&batch_undo.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["dry_run"], false);
    assert_eq!(v["command"], "batch");
    assert_eq!(v["restored"].as_array().unwrap().len(), 1);
    assert_eq!(std::fs::read_to_string(&c).unwrap(), c_orig);
}

#[test]
fn undo_skips_snapshot_when_verify_fails_or_no_undo_passed() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_req, _n| (200, reply("```rust\nfn x() -> i32 { 9 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let f = dir.path().join("x.rs");
    let orig = "fn x() -> i32 { 0 }\n";
    std::fs::write(&f, orig).unwrap();

    // Failing `--verify` rolls back changes and records no undo snapshot.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "x.rs", "-i", "return 9", "--verify", "exit 1"])
        .assert()
        .code(3);
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);

    let err_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    assert!(String::from_utf8(err_out.stderr)
        .unwrap()
        .contains("no undo snapshot found"));

    // `--no-undo` writes the file without recording an undo snapshot.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "x.rs", "-i", "return 9", "--write", "--no-undo"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn x() -> i32 { 9 }\n"
    );

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1);
}

#[test]
fn undo_detects_drift_and_supports_force_dry_run_and_json() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_req, _n| (200, reply("```rust\nfn v() -> i32 { 2 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let f = dir.path().join("v.rs");
    let orig = "fn v() -> i32 { 1 }\n";
    std::fs::write(&f, orig).unwrap();

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "v.rs", "-i", "return 2", "--write"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn v() -> i32 { 2 }\n"
    );

    // `--dry-run --json` previews without touching the file or consuming the snapshot.
    let dry_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--dry-run", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_json: Value = serde_json::from_slice(&dry_out.stdout).unwrap();
    assert_eq!(dry_json["ok"], true);
    assert_eq!(dry_json["dry_run"], true);
    assert_eq!(dry_json["command"], "edit");
    assert_eq!(dry_json["restored"].as_array().unwrap().len(), 1);
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn v() -> i32 { 2 }\n"
    );

    // Manual edit triggers drift refusal without `--force`.
    let manual = "fn v() -> i32 { 99 }\n";
    std::fs::write(&f, manual).unwrap();
    let drift_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let drift_stderr = String::from_utf8(drift_out.stderr).unwrap();
    assert!(drift_stderr.contains("changed since mercury wrote them"));
    assert!(drift_stderr.contains("--force"));
    assert_eq!(std::fs::read_to_string(&f).unwrap(), manual);

    // `--force --json` overrides drift and restores original bytes.
    let force_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--force", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let force_json: Value = serde_json::from_slice(&force_out.stdout).unwrap();
    assert_eq!(force_json["ok"], true);
    assert_eq!(force_json["dry_run"], false);
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);
}

#[test]
fn require_clean_git_blocks_dirty_targets_and_allows_clean_targets() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("git must be installed");
        assert!(status.success(), "git {:?} failed", args);
    };

    run_git(&["init", "-q"]);
    let tracked = dir.path().join("tracked.rs");
    std::fs::write(&tracked, "fn tracked() -> i32 { 1 }\n").unwrap();
    run_git(&["add", "tracked.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    let stub = Stub::start(|_req, _n| (200, reply("```rust\nfn tracked() -> i32 { 2 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Dirty tracked file is refused before calling the model or writing disk.
    let dirty_body = "fn tracked() -> i32 { 42 }\n";
    std::fs::write(&tracked, dirty_body).unwrap();
    let err_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "tracked.rs",
            "-i",
            "return 2",
            "--write",
            "--require-clean-git",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(err_out.stderr).unwrap();
    assert!(stderr.contains("tracked.rs"), "stderr: {stderr}");
    assert!(stderr.contains("--require-clean-git"), "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(&tracked).unwrap(), dirty_body);
    assert_eq!(
        stub.count(),
        0,
        "dirty git guard must abort before model calls"
    );

    // Untracked file is also refused under `--require-clean-git`.
    let untracked = dir.path().join("untracked.rs");
    std::fs::write(&untracked, "fn u() {}\n").unwrap();
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "untracked.rs",
            "-i",
            "change",
            "--write",
            "--require-clean-git",
        ])
        .assert()
        .code(1);
    assert_eq!(std::fs::read_to_string(&untracked).unwrap(), "fn u() {}\n");
    assert_eq!(stub.count(), 0);

    // Config `require_clean_git = true` enforces the guard on `--write` but allows diff-only.
    let cfg_strict = dir.path().join("strict.toml");
    let cfg_body = format!(
        "require_clean_git = true\n{}",
        std::fs::read_to_string(&cfg).unwrap()
    );
    std::fs::write(&cfg_strict, cfg_body).unwrap();

    // Diff-only (no `--write`) still succeeds on dirty file.
    mercury(dir.path(), &cfg_strict)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "tracked.rs", "-i", "return 2"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&tracked).unwrap(), dirty_body);

    // Once clean, `--write --require-clean-git` succeeds.
    run_git(&["checkout", "--", "tracked.rs"]);
    mercury(dir.path(), &cfg_strict)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "tracked.rs", "-i", "return 2", "--write"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&tracked)
            .unwrap()
            .replace("\r\n", "\n"),
        "fn tracked() -> i32 { 2 }\n"
    );
}

#[test]
fn keys_set_list_remove_path_and_permissions() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    let keys_dir = dir.path().join("isolated-keys");
    let keys_file = keys_dir.join("keys.json");

    // 1. `keys path` before creating the file
    let path_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "path", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let path_json: Value = serde_json::from_slice(&path_out.stdout).unwrap();
    assert_eq!(path_json["ok"], true);
    assert_eq!(path_json["path"], keys_file.display().to_string());
    assert_eq!(path_json["exists"], false);

    let path_text = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "path"])
        .assert()
        .success()
        .get_output()
        .clone();
    let path_stdout = String::from_utf8(path_text.stdout).unwrap();
    assert!(path_stdout.contains(&keys_file.display().to_string()));
    assert!(path_stdout.contains("missing"));

    // 2. `keys set zenmux` via piped stdin creates 0o700 dir and 0o600 keys.json
    let raw_secret = "sk-test-1234";
    let set_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["keys", "set", "zenmux", "--json"])
        .write_stdin(format!("{raw_secret}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let set_stdout = String::from_utf8(set_out.stdout).unwrap();
    assert!(
        !set_stdout.contains(raw_secret),
        "keys set --json leaked raw secret: {set_stdout}"
    );
    let set_json: Value = serde_json::from_str(&set_stdout).unwrap();
    assert_eq!(set_json["ok"], true);
    assert_eq!(set_json["key"], "ZENMUX_API_KEY");
    assert_eq!(set_json["provider"], "zenmux");
    assert_eq!(set_json["path"], keys_file.display().to_string());
    assert_eq!(set_json["masked"], "sk-...1234");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&keys_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "expected 0700 parent dir");
        let file_mode = std::fs::metadata(&keys_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600, "expected 0600 keys.json");
    }

    // 3. `keys path` now reports exists: true
    let path_after = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "path", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let path_after_json: Value = serde_json::from_slice(&path_after.stdout).unwrap();
    assert_eq!(path_after_json["exists"], true);

    // 4. `providers` and `config show` see zenmux as ready via stored key
    let prov_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["providers", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let prov_stdout = String::from_utf8(prov_json_out.stdout).unwrap();
    assert!(!prov_stdout.contains(raw_secret));
    let prov_json: Value = serde_json::from_str(&prov_stdout).unwrap();
    let zen = prov_json["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "zenmux")
        .unwrap();
    assert_eq!(zen["ready"], true);
    assert_eq!(zen["api_key_source"], "store");

    let prov_text_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("ZENMUX_API_KEY")
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let prov_text = String::from_utf8(prov_text_out.stdout).unwrap();
    let zen_line = prov_text.lines().find(|l| l.starts_with("zenmux")).unwrap();
    assert!(
        zen_line.contains("ready (keys)"),
        "expected `ready (keys)` in providers line: {zen_line}"
    );

    let cfg_show_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["config", "show"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cfg_show_text = String::from_utf8(cfg_show_out.stdout).unwrap();
    assert!(!cfg_show_text.contains(raw_secret));
    assert!(
        cfg_show_text.contains("auth: $ZENMUX_API_KEY (set via keys.json)"),
        "expected stored key indicator in config show:\n{cfg_show_text}"
    );

    let cfg_show_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["config", "show", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cfg_show_json: Value = serde_json::from_slice(&cfg_show_json_out.stdout).unwrap();
    assert_eq!(cfg_show_json["providers"]["zenmux"]["api_key_set"], true);
    assert_eq!(
        cfg_show_json["providers"]["zenmux"]["api_key_source"],
        "store"
    );
    assert_eq!(cfg_show_json["providers"]["zenmux"]["ready"], true);

    // 5. `keys list` and `keys list --json` mask secrets and show env override status
    let list_json_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["keys", "list", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let list_stdout = String::from_utf8(list_json_out.stdout).unwrap();
    assert!(
        !list_stdout.contains(raw_secret),
        "keys list --json leaked raw secret"
    );
    let list_json: Value = serde_json::from_str(&list_stdout).unwrap();
    assert_eq!(list_json["ok"], true);
    assert_eq!(list_json["exists"], true);
    let keys_arr = list_json["keys"].as_array().unwrap();
    assert_eq!(keys_arr.len(), 1);
    assert_eq!(keys_arr[0]["key"], "ZENMUX_API_KEY");
    assert_eq!(keys_arr[0]["masked"], "sk-...1234");
    assert_eq!(keys_arr[0]["active_source"], "store");
    assert_eq!(keys_arr[0]["overridden_by_env"], false);
    assert_eq!(keys_arr[0]["providers"], json!(["zenmux"]));

    let list_env_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env("ZENMUX_API_KEY", "sk-env-override-9999")
        .args(["keys", "list"])
        .assert()
        .success()
        .get_output()
        .clone();
    let list_env_text = String::from_utf8(list_env_out.stdout).unwrap();
    assert!(!list_env_text.contains(raw_secret));
    assert!(!list_env_text.contains("sk-env-override-9999"));
    assert!(list_env_text.contains("ZENMUX_API_KEY"));
    assert!(list_env_text.contains("sk-...1234"));
    assert!(list_env_text.contains("overridden by $ZENMUX_API_KEY"));

    // 6. `keys remove zenmux` removes atomically, and removing again is idempotent (exit 0)
    let rm_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "remove", "zenmux", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let rm_json: Value = serde_json::from_slice(&rm_out.stdout).unwrap();
    assert_eq!(rm_json["ok"], true);
    assert_eq!(rm_json["key"], "ZENMUX_API_KEY");
    assert_eq!(rm_json["provider"], "zenmux");
    assert_eq!(rm_json["removed"], true);

    let rm_again_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "remove", "zenmux", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let rm_again_json: Value = serde_json::from_slice(&rm_again_out.stdout).unwrap();
    assert_eq!(rm_again_json["ok"], true);
    assert_eq!(rm_again_json["removed"], false);
}

#[test]
fn keys_env_precedence_and_log_and_verbose_redaction() {
    let dir = tempfile::tempdir().unwrap();
    let keys_file = dir.path().join("keys.json");
    let log_file = dir.path().join("requests.jsonl");

    // Capture incoming Authorization headers in a tiny local HTTP stub.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let seen_auth: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_bg = Arc::clone(&seen_auth);
    let stored_secret = "sk-stored-secret-abcd";
    let env_secret = "sk-env-override-wxyz";

    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut len = 0usize;
            let mut auth = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap_or(0);
                } else if lower.starts_with("authorization:") {
                    auth = line
                        .split_once(':')
                        .map(|(_, v)| v.trim().to_string())
                        .unwrap_or_default();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).ok();
            let hit = {
                let mut g = seen_bg.lock().unwrap();
                g.push(auth.clone());
                g.len()
            };
            // On hit 3, return 401 echoing the bearer token so we verify verbose/log redaction.
            let (status, resp) = if hit == 3 {
                (
                    401,
                    json!({ "error": { "message": format!("bad token {stored_secret}") } }),
                )
            } else {
                (200, reply("ok"))
            };
            let text = resp.to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                text.len()
            );
        }
    });

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"
default = "zenmux"
[logging]
enabled = true
content = "full"

[providers.zenmux]
base_url = "{url}"
model = "stub-zenmux"
api_key_env = "ZENMUX_API_KEY"
"#
        ),
    );

    // Save stored key via `mercury keys set zenmux`.
    mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "set", "zenmux"])
        .write_stdin(format!("{stored_secret}\n"))
        .assert()
        .success();

    // Hit 1: no env var -> uses stored key from keys.json.
    mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env("MERCURY_LOG_FILE", &log_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["gen", "hello"])
        .assert()
        .success();

    // Hit 2: ZENMUX_API_KEY env var set -> overrides stored key.
    mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env("MERCURY_LOG_FILE", &log_file)
        .env("ZENMUX_API_KEY", env_secret)
        .args(["gen", "hello"])
        .assert()
        .success();

    // Hit 3: 401 error echoing stored_secret with --verbose -> redacted in stderr and logs.
    let err_out = mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env("MERCURY_LOG_FILE", &log_file)
        .env_remove("ZENMUX_API_KEY")
        .args(["-v", "gen", "hello"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(err_out.stderr).unwrap();
    assert!(
        !stderr.contains(stored_secret),
        "verbose stderr leaked stored secret: {stderr}"
    );
    let log_text = std::fs::read_to_string(&log_file).unwrap();
    assert!(
        !log_text.contains(stored_secret),
        "request log leaked stored secret: {log_text}"
    );
    assert!(
        !log_text.contains(env_secret),
        "request log leaked env secret: {log_text}"
    );

    let auths = seen_auth.lock().unwrap().clone();
    assert_eq!(auths.len(), 3);
    assert_eq!(auths[0], format!("Bearer {stored_secret}"));
    assert_eq!(auths[1], format!("Bearer {env_secret}"));
    assert_eq!(auths[2], format!("Bearer {stored_secret}"));
}

#[test]
fn keys_usage_errors_and_loose_permission_warning() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    let keys_file = dir.path().join("keys.json");

    // Empty stdin -> exit code 2
    mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "set", "zenmux"])
        .write_stdin("   \n")
        .assert()
        .code(2)
        .stderr(predicates::str::contains("API key cannot be empty"));

    // Provider without api_key_env (`local`) -> exit code 2
    mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "set", "local"])
        .write_stdin("sk-ignored-1234\n")
        .assert()
        .code(2)
        .stderr(predicates::str::contains("does not use an API key"));

    // `--dry-run` is rejected with exit code 2
    mercury(dir.path(), &cfg)
        .env("MERCURY_KEYS_FILE", &keys_file)
        .args(["keys", "list", "--dry-run"])
        .assert()
        .code(2);

    // Loose permissions on Unix warn on stderr while keeping `--json` stdout valid
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&keys_file, "{\"ZENMUX_API_KEY\": \"sk-loose-9876\"}\n").unwrap();
        std::fs::set_permissions(&keys_file, std::fs::Permissions::from_mode(0o644)).unwrap();

        let out = mercury(dir.path(), &cfg)
            .env("MERCURY_KEYS_FILE", &keys_file)
            .args(["keys", "list", "--json"])
            .assert()
            .success()
            .get_output()
            .clone();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("expected 0600"),
            "expected loose-permission warning on stderr, got: {stderr}"
        );
        let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["keys"][0]["masked"], "sk-...9876");
    }
}

#[test]
fn logs_status_source_query_response_and_extract() {
    let dir = tempfile::tempdir().unwrap();
    let log_file = dir.path().join("search_extract.jsonl");

    let cfg_full = dir.path().join("full.toml");
    std::fs::write(
        &cfg_full,
        r#"[logging]
content = "full"
"#,
    )
    .unwrap();
    let cfg_none = dir.path().join("none.toml");
    std::fs::write(
        &cfg_none,
        r#"[logging]
content = "none"
"#,
    )
    .unwrap();

    let entries = [
        json!({
            "timestamp": "2026-12-18T10:00:00.000Z",
            "source": "cli",
            "provider": "zenmux",
            "model": "llada",
            "diffusion": true,
            "latency_ms": 120,
            "prompt_tokens": 50,
            "completion_tokens": 30,
            "cost_usd": 0.001,
            "status": "ok",
            "prompt": "Write a Rust add helper",
            "response": "Here is the code:\n```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\nEnjoy!"
        }),
        json!({
            "timestamp": "2026-12-18T10:05:00.000Z",
            "source": "mcp",
            "provider": "openrouter",
            "model": "deepseek",
            "diffusion": false,
            "latency_ms": 200,
            "prompt_tokens": 40,
            "completion_tokens": 0,
            "status": "error",
            "error": "HTTP 429 Too Many Requests",
            "error_code": "rate_limited",
            "retryable": true,
            "http_status": 429
        }),
        json!({
            "timestamp": "2026-12-18T10:10:00.000Z",
            "source": "mcp",
            "provider": "zenmux",
            "model": "llada",
            "diffusion": true,
            "latency_ms": 95,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "cost_usd": 0.0005,
            "status": "ok",
            "prompt": "Plain greeting",
            "response": "\nHello plain world!\n"
        }),
    ];
    let payload: String = entries.iter().map(|e| format!("{e}\n")).collect();
    std::fs::write(&log_file, payload).unwrap();

    // 1) --status error
    let out = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--status", "error", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let list = v["entries"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["error_code"], "rate_limited");

    // 2) --source mcp --status ok
    let out = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--source", "mcp", "--status", "ok", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let list = v["entries"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["prompt"], "Plain greeting");

    // 3) --query (case-insensitive across prompt, response, error, error_code) + --stats
    let out = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--query", "RATE_LIMITED", "--stats", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["total"]["calls"], 1);
    assert_eq!(v["total"]["errors"], 1);
    assert_eq!(v["providers"][0]["provider"], "openrouter");

    // 4) -r / --response prints raw response of most recent matching entry
    let out = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--query", "rust add", "-r"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "Here is the code:\n```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\nEnjoy!\n"
    );

    // 5) -x / --extract prints first fenced code block
    let out = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--query", "rust add", "-x"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
    );

    // 6) -x / --extract on unfenced response returns trimmed response text
    let out = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--extract"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        "Hello plain world!\n"
    );

    // 7) No matching non-empty response exits 2; includes content hint when content = "none"
    let err_none = mercury(dir.path(), &cfg_none)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--status", "error", "-r"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let stderr_none = String::from_utf8(err_none.stderr).unwrap();
    assert!(stderr_none.contains("non-empty response"));
    assert!(stderr_none.contains("content = \"full\""));

    let err_full = mercury(dir.path(), &cfg_full)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["logs", "--status", "error", "-x"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let stderr_full = String::from_utf8(err_full.stderr).unwrap();
    assert!(stderr_full.contains("non-empty response"));
    assert!(!stderr_full.contains("content = \"full\""));

    // 8) Conflict validation exits 2
    for bad_args in [
        &["logs", "-r", "-x"][..],
        &["logs", "-r", "--stats"][..],
        &["logs", "-x", "--stats"][..],
        &["logs", "-r", "--json"][..],
        &["logs", "-x", "--json"][..],
        &["logs", "--status", "error", "path"][..],
        &["logs", "--source", "mcp", "clear"][..],
        &["logs", "--query", "foo", "clear"][..],
        &["logs", "-r", "path"][..],
        &["logs", "-x", "clear"][..],
    ] {
        mercury(dir.path(), &cfg_full)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(bad_args)
            .assert()
            .code(2);
    }
}

#[test]
fn truncated_gen_emits_output_truncated_across_cli_batch_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "stub-dllm",
                "choices": [{
                    "message": { "role": "assistant", "content": "partial output" },
                    "finish_reason": "length"
                }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 16 }
            }),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. CLI `mercury gen --json`
    let out = mercury(dir.path(), &cfg)
        .args(["gen", "write a long poem", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["truncated"], true);
    assert_eq!(v["output"], "partial output");
    assert_eq!(v["error_code"], "output_truncated");
    assert_eq!(v["retryable"], false);
    assert!(v["error"]
        .as_str()
        .is_some_and(|s| s.contains("finish_reason=length")));
    assert_eq!(v["meta"]["provider"], "stub");

    // 2. CLI `mercury gen --json --output <path>` keeps written: false and output_path alongside error fields
    let out_file = dir.path().join("cut.txt");
    let out = mercury(dir.path(), &cfg)
        .args(["gen", "write a long poem", "--json", "--output", "cut.txt"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(!out_file.exists());
    assert_eq!(v["ok"], false);
    assert_eq!(v["truncated"], true);
    assert_eq!(v["output_path"], "cut.txt");
    assert_eq!(v["written"], false);
    assert_eq!(v["error_code"], "output_truncated");
    assert_eq!(v["retryable"], false);
    assert!(v["error"]
        .as_str()
        .is_some_and(|s| s.contains("finish_reason=length")));

    // 3. CLI `mercury batch --json` with truncated `gen` job
    let jobs_path = dir.path().join("jobs.jsonl");
    std::fs::write(
        &jobs_path,
        "{\"id\":\"g1\",\"op\":\"gen\",\"prompt\":\"hi\"}\n",
    )
    .unwrap();
    let out = mercury(dir.path(), &cfg)
        .args(["batch", jobs_path.to_str().unwrap(), "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    let r0 = &v["results"][0];
    assert_eq!(r0["id"], "g1");
    assert_eq!(r0["ok"], false);
    assert_eq!(r0["truncated"], true);
    assert_eq!(r0["output"], "partial output");
    assert_eq!(r0["error_code"], "output_truncated");
    assert_eq!(r0["retryable"], false);
    assert!(r0["error"]
        .as_str()
        .is_some_and(|s| s.contains("finish_reason=length")));
    assert_eq!(r0["meta"]["provider"], "stub");

    // 4. MCP `mercury_generate` schema + truncated structuredContent
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
        }),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "mercury_generate", "arguments": {"prompt": "hi"}}
        }),
    ];
    let stdin: String = requests.iter().map(|r| format!("{r}\n")).collect();
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(stdin)
        .assert()
        .success()
        .get_output()
        .clone();
    let responses: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();

    let list_resp = responses.iter().find(|r| r["id"] == 2).unwrap();
    let gen_tool = list_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "mercury_generate")
        .unwrap();
    let gen_props = &gen_tool["outputSchema"]["properties"];
    assert_eq!(gen_props["error"]["type"], "string");
    assert_eq!(gen_props["error_code"]["type"], "string");
    assert_eq!(gen_props["retryable"]["type"], "boolean");
    assert_eq!(gen_props["retry_after_ms"]["type"], "integer");
    assert_eq!(gen_props["http_status"]["type"], "integer");
    assert_eq!(gen_tool["outputSchema"]["required"], json!(["ok"]));

    let call_resp = responses.iter().find(|r| r["id"] == 3).unwrap();
    assert_eq!(call_resp["result"]["isError"], true);
    let sc = &call_resp["result"]["structuredContent"];
    assert_eq!(sc["ok"], false);
    assert_eq!(sc["truncated"], true);
    assert_eq!(sc["output"], "partial output");
    assert_eq!(sc["error_code"], "output_truncated");
    assert_eq!(sc["retryable"], false);
    assert!(sc["error"]
        .as_str()
        .is_some_and(|s| s.contains("finish_reason=length")));
    assert_matches_schema(sc, &gen_tool["outputSchema"], "mercury_generate_truncated");
}

#[test]
fn safety_refusals_emit_typed_error_codes_for_undo_and_clean_git() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("```rust\nfn v() -> i32 { 2 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Missing undo snapshot -> `no_undo_snapshot`, exit 1
    let no_snap_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let no_snap: Value = serde_json::from_slice(&no_snap_out.stdout).unwrap();
    assert_eq!(no_snap["ok"], false);
    assert_eq!(no_snap["error_code"], "no_undo_snapshot");
    assert_eq!(no_snap["retryable"], false);
    assert!(no_snap["error"]
        .as_str()
        .is_some_and(|s| s.contains("no undo snapshot")));

    // 2. Post-write undo drift -> `undo_drift`, exit 1
    let f = dir.path().join("v.rs");
    std::fs::write(&f, "fn v() -> i32 { 1 }\n").unwrap();
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "v.rs", "-i", "return 2", "--write"])
        .assert()
        .success();
    std::fs::write(&f, "fn v() -> i32 { 99 }\n").unwrap();
    let drift_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let drift: Value = serde_json::from_slice(&drift_out.stdout).unwrap();
    assert_eq!(drift["ok"], false);
    assert_eq!(drift["error_code"], "undo_drift");
    assert_eq!(drift["retryable"], false);
    assert!(drift["error"]
        .as_str()
        .is_some_and(|s| s.contains("changed since mercury wrote them")));

    // 3. `--require-clean-git` outside a git repo stays distinct from `dirty_git`
    let non_git_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "v.rs",
            "-i",
            "return 3",
            "--write",
            "--require-clean-git",
            "--json",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let non_git: Value = serde_json::from_slice(&non_git_out.stdout).unwrap();
    assert_eq!(non_git["ok"], false);
    assert_ne!(non_git["error_code"], "dirty_git");
    assert_eq!(non_git["retryable"], false);

    // 4. Dirty git target -> `dirty_git`, exit 1
    let git_dir = tempfile::tempdir().unwrap();
    let git_cfg = stub_config(git_dir.path(), &stub.url);
    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(git_dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("git must be installed");
        assert!(status.success(), "git {:?} failed", args);
    };
    run_git(&["init", "-q"]);
    let tracked = git_dir.path().join("tracked.rs");
    std::fs::write(&tracked, "fn v() -> i32 { 1 }\n").unwrap();
    run_git(&["add", "tracked.rs"]);
    run_git(&["commit", "-q", "-m", "init"]);
    std::fs::write(&tracked, "fn v() -> i32 { 42 }\n").unwrap();

    let dirty_out = mercury(git_dir.path(), &git_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "tracked.rs",
            "-i",
            "return 2",
            "--write",
            "--require-clean-git",
            "--json",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let dirty: Value = serde_json::from_slice(&dirty_out.stdout).unwrap();
    assert_eq!(dirty["ok"], false);
    assert_eq!(dirty["error_code"], "dirty_git");
    assert_eq!(dirty["retryable"], false);
    assert!(dirty["error"]
        .as_str()
        .is_some_and(|s| s.contains("--require-clean-git")));
}

#[test]
fn disk_cache_reuses_completions_across_gen_edit_fill_and_batch_with_zero_spend() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("resp-cache");
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("GEN_CACHE_PROMPT") {
            (200, reply("generated-value"))
        } else if prompt.contains("rename alpha to beta") {
            (200, reply("```rust\nfn beta() {}\n```"))
        } else if prompt.contains("MERCURY:FILL") {
            (200, reply("42"))
        } else {
            (200, reply("batch-generated"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. gen --cache (twice) + gen --cache --stream (reuses same entry)
    let g1: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["--cache", "--json", "gen", "GEN_CACHE_PROMPT"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(g1["output"], "generated-value");
    assert!(g1["meta"]["usage"]["cost_usd"].as_f64().unwrap() > 0.0);
    assert_eq!(stub.requests.lock().unwrap().len(), 1);

    let g2_out = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["--cache", "--verbose", "--json", "gen", "GEN_CACHE_PROMPT"])
        .assert()
        .success()
        .get_output()
        .clone();
    let g2: Value = serde_json::from_slice(&g2_out.stdout).unwrap();
    assert_eq!(g2["output"], "generated-value");
    assert_eq!(g2["meta"]["usage"]["cost_usd"].as_f64(), Some(0.0));
    assert_eq!(g2["meta"]["latency_ms"], 0);
    assert!(
        String::from_utf8_lossy(&g2_out.stderr).contains("cache hit"),
        "expected verbose cache hit trace"
    );
    assert_eq!(stub.requests.lock().unwrap().len(), 1);

    let stream_out = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["--cache", "gen", "--stream", "GEN_CACHE_PROMPT"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8_lossy(&stream_out.stdout).trim(),
        "generated-value"
    );
    assert_eq!(
        stub.requests.lock().unwrap().len(),
        1,
        "streaming gen should reuse non-streaming cache entry"
    );

    // 2. edit --cache (twice)
    std::fs::write(dir.path().join("edit_target.rs"), "fn alpha() {}\n").unwrap();
    let e1: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args([
                "--cache",
                "--json",
                "edit",
                "edit_target.rs",
                "-i",
                "rename alpha to beta",
            ])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(e1["ok"], true);
    assert_eq!(stub.requests.lock().unwrap().len(), 2);

    let e2: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args([
                "--cache",
                "--json",
                "edit",
                "edit_target.rs",
                "-i",
                "rename alpha to beta",
            ])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(e2["ok"], true);
    assert_eq!(e2["usage"]["cost_usd"].as_f64(), Some(0.0));
    assert_eq!(stub.requests.lock().unwrap().len(), 2);

    // 3. fill --cache (twice)
    std::fs::write(
        dir.path().join("fill_target.rs"),
        "fn answer() -> i32 {\n    // MERCURY:FILL return 42\n}\n",
    )
    .unwrap();
    let f1: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["--cache", "--json", "fill", "fill_target.rs"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(f1["ok"], true);
    assert_eq!(stub.requests.lock().unwrap().len(), 3);

    let f2: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["--cache", "--json", "fill", "fill_target.rs"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(f2["ok"], true);
    assert_eq!(f2["usage"]["cost_usd"].as_f64(), Some(0.0));
    assert_eq!(stub.requests.lock().unwrap().len(), 3);

    // 4. batch --cache (twice)
    let jobs = dir.path().join("jobs.jsonl");
    std::fs::write(
        &jobs,
        "{\"id\":\"j1\",\"op\":\"gen\",\"prompt\":\"BATCH_PROMPT\"}\n",
    )
    .unwrap();
    let b1: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["--cache", "--json", "batch", jobs.to_str().unwrap()])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(b1["ok"], true);
    assert_eq!(stub.requests.lock().unwrap().len(), 4);

    let b2: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["--cache", "--json", "batch", jobs.to_str().unwrap()])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(b2["ok"], true);
    assert_eq!(
        b2["results"][0]["meta"]["usage"]["cost_usd"].as_f64(),
        Some(0.0)
    );
    assert_eq!(stub.requests.lock().unwrap().len(), 4);
}

#[test]
fn disk_cache_no_cache_bypasses_env_and_config_and_bench_always_live() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("cache");
    let stub = Stub::start(|_, n| (200, reply(&format!("resp-{n}"))));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[cache]
enabled = true
dir = "{}"
[providers.stub]
base_url = "{}"
model = "stub-dllm"
diffusion = true
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            cache_dir.display().to_string().replace('\\', "\\\\"),
            stub.url
        ),
    );

    // Config enables cache: first call populates, second call hits cache.
    let r1: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .args(["--json", "gen", "hello"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(r1["output"], "resp-1");
    assert_eq!(stub.requests.lock().unwrap().len(), 1);

    let r2: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .args(["--json", "gen", "hello"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(r2["output"], "resp-1");
    assert_eq!(stub.requests.lock().unwrap().len(), 1);

    // --no-cache overrides both config and MERCURY_CACHE=1.
    let r3: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE", "1")
            .args(["--no-cache", "--json", "gen", "hello"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(r3["output"], "resp-2");
    assert_eq!(stub.requests.lock().unwrap().len(), 2);

    // --cache conflicts with --no-cache (exit 2).
    mercury(dir.path(), &cfg)
        .args(["--cache", "--no-cache", "gen", "hello"])
        .assert()
        .code(2);

    // mercury bench always issues live requests even when MERCURY_CACHE=1 and [cache] enabled = true.
    let before_bench = stub.requests.lock().unwrap().len();
    let bench_out = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE", "1")
        .args(["--provider", "stub", "bench", "--runs", "2", "--json"])
        .output()
        .unwrap();
    let bench_json: Value = serde_json::from_slice(&bench_out.stdout).unwrap();
    assert_eq!(bench_json["providers"][0]["completed_runs"], 2);
    assert!(
        bench_json["spent_usd"].as_f64().unwrap() > 0.0,
        "bench must incur live spend, not cached $0"
    );
    assert_eq!(
        stub.requests.lock().unwrap().len(),
        before_bench + 2,
        "bench must bypass disk cache on every probe run"
    );
}

#[test]
fn disk_cache_expired_malformed_permissions_and_secret_exclusion() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("private-cache");
    let stub = Stub::start(|_, n| (200, reply(&format!("fresh-{n}"))));
    let secret = "sk-super-secret-cache-test-9999";
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
[cache]
enabled = true
ttl_secs = 60
[providers.stub]
base_url = "{}"
model = "stub-dllm"
api_key_env = "STUB_CACHE_KEY"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );

    // Populate cache entry.
    let r1: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .env("STUB_CACHE_KEY", secret)
            .args(["--json", "gen", "secret-check"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(r1["output"], "fresh-1");
    assert_eq!(stub.requests.lock().unwrap().len(), 1);

    let files: Vec<PathBuf> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    assert_eq!(files.len(), 1);
    let cache_file = &files[0];

    // No API key in cached file.
    let raw = std::fs::read_to_string(cache_file).unwrap();
    assert!(
        !raw.contains(secret),
        "cache file must never contain API keys"
    );

    // Unix permissions: 0o700 dir, 0o600 file.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&cache_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "expected 0700 cache dir");
        let file_mode = std::fs::metadata(cache_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600, "expected 0600 cache file");
    }

    // Backdate created_at_secs to expire the entry -> falls back to live request.
    let mut entry: Value = serde_json::from_str(&raw).unwrap();
    entry["created_at_secs"] = json!(1);
    std::fs::write(cache_file, serde_json::to_string(&entry).unwrap()).unwrap();

    let r2: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .env("STUB_CACHE_KEY", secret)
            .args(["--json", "gen", "secret-check"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(r2["output"], "fresh-2");
    assert_eq!(stub.requests.lock().unwrap().len(), 2);

    // Corrupt the cache file -> falls back to live request without error.
    std::fs::write(cache_file, "{corrupt json").unwrap();
    let r3: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .env("STUB_CACHE_KEY", secret)
            .args(["--json", "gen", "secret-check"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(r3["output"], "fresh-3");
    assert_eq!(stub.requests.lock().unwrap().len(), 3);
}

#[test]
fn disk_cache_subcommands_path_stats_and_clear_human_and_json() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("subcmd-cache");
    let stub = Stub::start(|_, _| (200, reply("cached-body")));
    let cfg = stub_config(dir.path(), &stub.url);

    // `mercury cache path` (human and JSON)
    let path_human = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["cache", "path"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    assert_eq!(
        String::from_utf8(path_human).unwrap().trim(),
        cache_dir.display().to_string()
    );

    let path_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "path", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(path_json["ok"], true);
    assert_eq!(path_json["path"], cache_dir.display().to_string());
    assert_eq!(path_json["exists"], false);
    assert_eq!(path_json["enabled"], false);
    assert_eq!(path_json["ttl_secs"], 1_209_600);

    // Populate one entry.
    mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["--cache", "gen", "stats-prompt"])
        .assert()
        .success();

    // `mercury cache stats` (human and JSON)
    let stats_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "stats"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(stats_human.contains("entries: 1 (1 valid, 0 expired, 0 invalid)"));

    let stats_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "stats", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(stats_json["ok"], true);
    assert_eq!(stats_json["exists"], true);
    assert_eq!(stats_json["entries"], 1);
    assert_eq!(stats_json["valid_entries"], 1);
    assert!(stats_json["bytes"].as_u64().unwrap() > 0);

    // `mercury cache clear --json`
    let clear_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "clear", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(clear_json["ok"], true);
    assert_eq!(clear_json["cleared"], true);
    assert_eq!(clear_json["removed_entries"], 1);

    // Clearing again reports empty cache in human mode.
    let clear_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "clear"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(clear_human.contains("already empty"));

    // `--dry-run` is rejected on `mercury cache` with exit code 2.
    mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["cache", "stats", "--dry-run"])
        .assert()
        .code(2);
}

#[test]
fn disk_cache_propagates_cached_flag_to_cli_stderr_json_meta_and_logs_stats() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("prop-cache");
    let log_file = dir.path().join("logs.jsonl");
    let stub = Stub::start(|_, body| {
        std::thread::sleep(std::time::Duration::from_millis(25));
        let txt = body.to_string();
        if txt.contains("EDIT_CACHE_PROP") {
            (200, reply("fn main() { println!(\"edited\"); }\n"))
        } else {
            (200, reply("generated-answer"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Live `gen` call: omits "cached" in JSON meta and omits "(cached)" on stderr.
    let g1 = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .env("MERCURY_LOG_FILE", &log_file)
        .args(["--cache", "--json", "gen", "GEN_PROP_PROMPT"])
        .assert()
        .success()
        .get_output()
        .clone();
    let g1_json: Value = serde_json::from_slice(&g1.stdout).unwrap();
    assert!(
        g1_json["meta"].get("cached").is_none(),
        "live gen JSON meta must omit cached field: {g1_json}"
    );
    let g1_stderr = String::from_utf8_lossy(&g1.stderr);
    assert!(
        !g1_stderr.contains("(cached)"),
        "live gen stderr must not show (cached): {g1_stderr}"
    );
    let live_latency_ms = g1_json["meta"]["latency_ms"].as_u64().unwrap();
    let live_prompt_tokens = g1_json["meta"]["usage"]["prompt_tokens"].as_u64().unwrap();
    let live_completion_tokens = g1_json["meta"]["usage"]["completion_tokens"]
        .as_u64()
        .unwrap();

    // 2. Two cached `gen` hits: emit `"cached": true` in JSON meta and `(cached)` on stderr.
    for _ in 0..2 {
        let hit = mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(["--cache", "--json", "gen", "GEN_PROP_PROMPT"])
            .assert()
            .success()
            .get_output()
            .clone();
        let hit_json: Value = serde_json::from_slice(&hit.stdout).unwrap();
        assert_eq!(hit_json["meta"]["cached"], true);
        let hit_stderr = String::from_utf8_lossy(&hit.stderr);
        assert!(
            hit_stderr.contains("(cached)"),
            "cached gen stderr must include (cached): {hit_stderr}"
        );
    }

    // 3. `mercury logs` marks cached rows with `cached`.
    let logs_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(["logs"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    let cached_lines = logs_human
        .lines()
        .filter(|line| line.contains("  cached"))
        .count();
    assert_eq!(
        cached_lines, 2,
        "expected 2 cached rows in logs:\n{logs_human}"
    );

    // 4. `mercury logs --stats --json` after 1 live call + 2 cached hits.
    let stats_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(["logs", "--stats", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(stats_json["total"]["calls"], 1);
    assert_eq!(stats_json["total"]["ok"], 1);
    assert_eq!(stats_json["total"]["cache_hits"], 2);
    assert_eq!(stats_json["total"]["prompt_tokens"], live_prompt_tokens);
    assert_eq!(
        stats_json["total"]["completion_tokens"],
        live_completion_tokens
    );
    assert_eq!(stats_json["total"]["avg_latency_ms"], live_latency_ms);

    let stats_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_LOG_FILE", &log_file)
            .args(["logs", "--stats"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(
        stats_human.contains("cached"),
        "expected cached column in logs --stats:\n{stats_human}"
    );

    // 5. `mercury edit` live vs cached: live omits `"cached"` and `(cached)`; cached shows both.
    let target = dir.path().join("edit_prop.rs");
    std::fs::write(&target, "fn main() {}\n").unwrap();
    let e1 = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .env("MERCURY_LOG_FILE", &log_file)
        .args([
            "--cache",
            "--json",
            "edit",
            "edit_prop.rs",
            "-i",
            "EDIT_CACHE_PROP",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let e1_json: Value = serde_json::from_slice(&e1.stdout).unwrap();
    assert!(e1_json["files"][0]["meta"].get("cached").is_none());
    assert!(!String::from_utf8_lossy(&e1.stderr).contains("(cached)"));

    let e2 = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .env("MERCURY_LOG_FILE", &log_file)
        .args([
            "--cache",
            "--json",
            "edit",
            "edit_prop.rs",
            "-i",
            "EDIT_CACHE_PROP",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let e2_json: Value = serde_json::from_slice(&e2.stdout).unwrap();
    assert_eq!(e2_json["files"][0]["meta"]["cached"], true);
    assert!(
        String::from_utf8_lossy(&e2.stderr).contains("(cached)"),
        "cached edit stderr must include (cached): {}",
        String::from_utf8_lossy(&e2.stderr)
    );
    assert_eq!(stub.requests.lock().unwrap().len(), 2);
}

#[test]
fn disk_cache_prune_removes_expired_and_malformed_and_formats_human_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("prune-cli-cache");
    let big_body = "x".repeat(2048);
    let body_clone = big_body.clone();
    let stub = Stub::start(move |_, _| (200, reply(&body_clone)));
    let cfg = stub_config(dir.path(), &stub.url);

    // Populate one valid entry (>2 KiB so stats/clear show KiB).
    mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["--cache", "gen", "valid-prune-prompt"])
        .assert()
        .success();

    // Add one expired entry (>1.5 KiB) and one malformed JSON file.
    let expired_path = cache_dir.join("0000expired.json");
    let expired_payload = serde_json::json!({
        "version": mercury::cache::CACHE_VERSION,
        "created_at_secs": 1,
        "provider": "stub",
        "model": "stub-dllm",
        "text": "y".repeat(1600),
        "finish_reason": "stop",
        "prompt_tokens": 10,
        "completion_tokens": 5
    })
    .to_string();
    std::fs::write(&expired_path, &expired_payload).unwrap();

    let corrupt_path = cache_dir.join("0000corrupt.json");
    let corrupt_payload = "{malformed json";
    std::fs::write(&corrupt_path, corrupt_payload).unwrap();
    let expected_freed = expired_payload.len() as u64 + corrupt_payload.len() as u64;

    // `mercury cache stats` shows KiB in text mode and exact integer bytes in JSON.
    let stats_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "stats"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(
        stats_human.contains("KiB"),
        "expected human-readable KiB in cache stats:\n{stats_human}"
    );
    assert!(stats_human.contains("entries: 3 (1 valid, 1 expired, 1 invalid)"));

    let stats_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "stats", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert!(stats_json["bytes"].as_u64().unwrap() > 3500);

    // `mercury cache prune` in human mode removes expired + invalid and prints KiB freed.
    let prune_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "prune"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(
        prune_human.contains("pruned 2 cached response(s)"),
        "unexpected prune output: {prune_human}"
    );
    assert!(
        prune_human.contains("1 expired, 1 invalid"),
        "unexpected prune breakdown: {prune_human}"
    );
    assert!(
        prune_human.contains("KiB freed"),
        "expected KiB freed in prune output: {prune_human}"
    );
    assert!(prune_human.contains("1 kept"));
    assert!(!expired_path.exists());
    assert!(!corrupt_path.exists());

    // Valid entry is still served from cache without calling stub again.
    let hit = mercury(dir.path(), &cfg)
        .env("MERCURY_CACHE_DIR", &cache_dir)
        .args(["--cache", "--json", "gen", "valid-prune-prompt"])
        .assert()
        .success()
        .get_output()
        .clone();
    let hit_json: Value = serde_json::from_slice(&hit.stdout).unwrap();
    assert_eq!(hit_json["meta"]["cached"], true);
    assert_eq!(stub.requests.lock().unwrap().len(), 1);

    // Re-add expired + corrupt to test `mercury cache prune --json` exact integer `freed_bytes`.
    std::fs::write(&expired_path, &expired_payload).unwrap();
    std::fs::write(&corrupt_path, corrupt_payload).unwrap();
    let prune_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "prune", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(prune_json["ok"], true);
    assert_eq!(prune_json["pruned"], true);
    assert_eq!(prune_json["removed_entries"], 2);
    assert_eq!(prune_json["removed_expired"], 1);
    assert_eq!(prune_json["removed_invalid"], 1);
    assert_eq!(prune_json["kept_entries"], 1);
    assert_eq!(prune_json["freed_bytes"], expected_freed);

    // Pruning when nothing is stale reports no-op.
    let noop_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "prune"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(noop_human.contains("nothing to prune (1 valid entry kept"));

    // `mercury cache clear` in human mode prints KiB for the >2 KiB entry.
    let clear_human = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("MERCURY_CACHE_DIR", &cache_dir)
            .args(["cache", "clear"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(
        clear_human.contains("KiB"),
        "expected KiB in clear output: {clear_human}"
    );
}

type RecordedModelRequests = Arc<Mutex<Vec<(String, Option<String>)>>>;

struct ModelsStub {
    url: String,
    seen: RecordedModelRequests,
}

impl ModelsStub {
    fn start(status: u16, body: Value) -> Self {
        Self::start_with_headers(status, &[], body)
    }

    fn start_with_headers(status: u16, extra_headers: &[(&str, &str)], body: Value) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let seen: RecordedModelRequests = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = seen.clone();
        let text = body.to_string();
        let extra_hdrs: String = extra_headers
            .iter()
            .map(|(k, v)| format!("{k}: {v}\r\n"))
            .collect();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                let _ = reader.read_line(&mut req_line);
                let mut auth = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    if line.to_ascii_lowercase().starts_with("authorization:") {
                        auth = Some(line["authorization:".len()..].trim().to_string());
                    }
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                seen_bg
                    .lock()
                    .unwrap()
                    .push((req_line.trim().to_string(), auth));
                let reason = if status == 200 { "OK" } else { "ERR" };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\n{extra_hdrs}content-length: {}\r\nconnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        Self { url, seen }
    }

    fn hits(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

#[test]
fn models_lists_live_models_marks_configured_and_filters_with_repeatable_query() {
    let dir = tempfile::tempdir().unwrap();
    let stub = ModelsStub::start(
        200,
        json!({
            "object": "list",
            "data": [
                { "id": "alpha-foo-bar" },
                { "id": "beta-foo" },
                { "id": "inclusionAI/LLaDA2.1-mini" }
            ]
        }),
    );
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "local"
fallback = ["local"]
[providers.local]
base_url = "{}"
model = "inclusionAI/LLaDA2.1-mini"
diffusion = true
"#,
            stub.url
        ),
    );

    // Human output lists advertised models and marks the configured default.
    let out = mercury(dir.path(), &cfg)
        .args(["models", "-p", "local"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("alpha-foo-bar"), "stdout: {stdout}");
    assert!(stdout.contains("beta-foo"), "stdout: {stdout}");
    assert!(
        stdout.contains("inclusionAI/LLaDA2.1-mini  (configured)"),
        "expected configured marker, got: {stdout}"
    );
    {
        let seen = stub.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].0.starts_with("GET /v1/models "));
        assert_eq!(seen[0].1, None);
    }

    // Repeatable -q filters case-insensitively across all terms.
    let filtered_out = mercury(dir.path(), &cfg)
        .args(["models", "-p", "local", "-q", "FOO", "-q", "bar"])
        .assert()
        .success()
        .get_output()
        .clone();
    let filtered_stdout = String::from_utf8(filtered_out.stdout).unwrap();
    assert!(
        filtered_stdout.contains("alpha-foo-bar"),
        "stdout: {filtered_stdout}"
    );
    assert!(
        !filtered_stdout.contains("beta-foo"),
        "stdout: {filtered_stdout}"
    );
    assert!(
        !filtered_stdout.contains("LLaDA2.1-mini"),
        "stdout: {filtered_stdout}"
    );

    // JSON output preserves configured_model_available against the unfiltered live list.
    let json_out = mercury(dir.path(), &cfg)
        .args(["models", "-p", "local", "-q", "foo", "-q", "BAR", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["queries"], json!(["foo", "BAR"]));
    let prov = &parsed["providers"][0];
    assert_eq!(prov["name"], "local");
    assert_eq!(prov["status"], "ok");
    assert_eq!(prov["configured_model"], "inclusionAI/LLaDA2.1-mini");
    assert_eq!(prov["configured_model_available"], true);
    assert_eq!(prov["models"], json!(["alpha-foo-bar"]));
}

#[test]
fn models_json_partial_and_total_failure_auth_headers_and_unready_providers() {
    let dir = tempfile::tempdir().unwrap();
    let good = ModelsStub::start(
        200,
        json!({ "data": [{ "id": "good-model-1" }, { "id": "good-model-2" }] }),
    );
    let err500 = ModelsStub::start(500, json!({ "error": { "message": "upstream boom" } }));
    let err404 = ModelsStub::start(404, json!({ "error": { "message": "no models endpoint" } }));
    let unready_stub = ModelsStub::start(200, json!({ "data": [{ "id": "should-not-call" }] }));

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["good", "failing", "missing_auth"]

[providers.good]
base_url = "{}"
model = "good-model-1"
api_key_env = "MERCURY_CLI_TEST_GOOD_KEY"

[providers.failing]
base_url = "{}"
model = "bad-model"

[providers.missing_auth]
base_url = "{}"
model = "unready-model"
api_key_env = "MERCURY_CLI_TEST_UNSET_KEY"

[providers.notfound_ep]
base_url = "{}"
model = "ep-model"
"#,
            good.url, err500.url, unready_stub.url, err404.url
        ),
    );

    // Partial failure across all providers: good succeeds, failing/notfound_ep fail, unready skipped -> exit 4.
    let partial = mercury(dir.path(), &cfg)
        .env("MERCURY_CLI_TEST_GOOD_KEY", "sk-live-auth-check")
        .env_remove("MERCURY_CLI_TEST_UNSET_KEY")
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["models", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let parsed: Value = serde_json::from_slice(&partial.stdout).unwrap();
    assert_eq!(parsed["ok"], false);
    let providers = parsed["providers"].as_array().unwrap();
    let find_p = |name: &str| {
        providers
            .iter()
            .find(|p| p["name"] == name)
            .unwrap_or_else(|| panic!("missing provider {name} in {parsed}"))
    };
    assert_eq!(find_p("good")["status"], "ok");
    assert_eq!(
        find_p("good")["models"],
        json!(["good-model-1", "good-model-2"])
    );
    assert_eq!(find_p("good")["configured_model_available"], true);
    assert_eq!(find_p("failing")["status"], "error");
    assert_eq!(find_p("failing")["models"], json!([]));
    assert!(find_p("failing")["error"].as_str().unwrap().contains("500"));
    assert_eq!(find_p("notfound_ep")["status"], "error");
    assert!(find_p("notfound_ep")["error"]
        .as_str()
        .unwrap()
        .contains("404"));
    assert_eq!(find_p("missing_auth")["status"], "missing_key");
    assert_eq!(find_p("missing_auth")["models"], json!([]));
    assert_eq!(find_p("local")["status"], "not_configured");
    assert_eq!(
        unready_stub.hits(),
        0,
        "unready provider must not be queried"
    );
    {
        let seen = good.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].1.as_deref(), Some("Bearer sk-live-auth-check"));
    }

    // All targeted providers fail -> exit 1.
    let fail_404 = mercury(dir.path(), &cfg)
        .args(["models", "-p", "notfound_ep", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let parsed_404: Value = serde_json::from_slice(&fail_404.stdout).unwrap();
    assert_eq!(parsed_404["ok"], false);
    assert_eq!(parsed_404["providers"][0]["status"], "error");

    // Targeting an unready provider alone -> exit 1 without network request.
    mercury(dir.path(), &cfg)
        .env_remove("MERCURY_CLI_TEST_UNSET_KEY")
        .args(["models", "-p", "missing_auth", "--json"])
        .assert()
        .code(1);
    assert_eq!(unready_stub.hits(), 0);

    // Unknown provider or --dry-run -> exit 2.
    mercury(dir.path(), &cfg)
        .args(["models", "-p", "does-not-exist"])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args(["models", "--dry-run"])
        .assert()
        .code(2);
}

#[test]
fn providers_default_is_offline_and_models_flag_fetches_live_models() {
    let dir = tempfile::tempdir().unwrap();
    let stub = ModelsStub::start(
        200,
        json!({ "data": [{ "id": "stub-dllm" }, { "id": "alt-model" }] }),
    );
    let cfg = stub_config(dir.path(), &stub.url);

    // Default `mercury providers --json` must remain offline with the exact existing contract.
    let offline_out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["providers", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        stub.hits(),
        0,
        "default `mercury providers` must not issue network requests"
    );
    let offline_json: Value = serde_json::from_slice(&offline_out.stdout).unwrap();
    assert_eq!(offline_json["ok"], true);
    let stub_row = offline_json["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "stub")
        .unwrap();
    assert!(stub_row.get("live_models").is_none());
    assert!(stub_row.get("models_status").is_none());
    assert!(stub_row.get("configured_model_available").is_none());

    // Opt-in `mercury providers --models --json` queries live models.
    let live_json_out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["providers", "--models", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(stub.hits(), 1);
    let live_json: Value = serde_json::from_slice(&live_json_out.stdout).unwrap();
    let live_stub_row = live_json["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "stub")
        .unwrap();
    assert_eq!(live_stub_row["models_status"], "ok");
    assert_eq!(live_stub_row["configured_model_available"], true);
    assert_eq!(
        live_stub_row["live_models"],
        json!(["alt-model", "stub-dllm"])
    );

    // Human `mercury providers --models` appends live model summary line.
    let live_human_out = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["providers", "--models"])
        .assert()
        .success()
        .get_output()
        .clone();
    let human_stdout = String::from_utf8(live_human_out.stdout).unwrap();
    assert!(
        human_stdout.contains("models: alt-model, stub-dllm*"),
        "expected live models summary in stdout, got: {human_stdout}"
    );
}

#[test]
fn providers_models_and_models_emit_error_info_align_exit_codes_and_warn_missing_model() {
    let dir = tempfile::tempdir().unwrap();
    let ok_many = ModelsStub::start(
        200,
        json!({
            "data": [
                { "id": "m1" },
                { "id": "m2" },
                { "id": "m3" },
                { "id": "m4" },
                { "id": "m5" },
                { "id": "m6" },
                { "id": "z-configured" }
            ]
        }),
    );
    let ok_missing = ModelsStub::start(
        200,
        json!({
            "data": [
                { "id": "a1" },
                { "id": "a2" },
                { "id": "a3" },
                { "id": "a4" },
                { "id": "a5" },
                { "id": "a6" }
            ]
        }),
    );
    let ok_empty = ModelsStub::start(200, json!({ "data": [] }));
    let rate_limited = ModelsStub::start_with_headers(
        429,
        &[("Retry-After", "7")],
        json!({ "error": { "message": "slow down" } }),
    );
    let malformed = ModelsStub::start(200, json!({ "data": "hdr-secret-tok-7777" }));

    // 1. Partial failure (some ready providers succeed, some fail) -> exit 4 and ok: false.
    let partial_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "ok_many"
fallback = ["ok_many", "ok_missing", "ok_empty", "limited", "bad_json"]

[providers.ok_many]
base_url = "{ok_many}"
model = "z-configured"

[providers.ok_missing]
base_url = "{ok_missing}"
model = "absent-model"

[providers.ok_empty]
base_url = "{ok_empty}"
model = "empty-configured"

[providers.limited]
base_url = "{limited}"
model = "limited-model"

[providers.bad_json]
base_url = "{malformed}"
model = "bad-model"
headers = {{ "X-API-Token" = "hdr-secret-tok-7777" }}
"#,
            ok_many = ok_many.url,
            ok_missing = ok_missing.url,
            ok_empty = ok_empty.url,
            limited = rate_limited.url,
            malformed = malformed.url,
        ),
    );

    // `mercury providers --models --json` returns exit 4, ok: false, and structured ErrorInfo fields.
    let prov_partial = mercury(dir.path(), &partial_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["providers", "--models", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let prov_json: Value = serde_json::from_slice(&prov_partial.stdout).unwrap();
    assert_eq!(prov_json["ok"], false);
    let provs = prov_json["providers"].as_array().unwrap();
    let find_prov = |name: &str| {
        provs
            .iter()
            .find(|p| p["name"] == name)
            .unwrap_or_else(|| panic!("missing provider {name} in {prov_json}"))
    };
    let limited_row = find_prov("limited");
    assert_eq!(limited_row["models_status"], "error");
    assert_eq!(limited_row["error_code"], "rate_limited");
    assert_eq!(limited_row["retryable"], true);
    assert_eq!(limited_row["http_status"], 429);
    assert_eq!(limited_row["retry_after_ms"], 7000);
    assert!(limited_row["models_error"]
        .as_str()
        .unwrap()
        .contains("429"));
    assert_eq!(limited_row["models_detail"], limited_row["models_error"]);

    let bad_row = find_prov("bad_json");
    assert_eq!(bad_row["models_status"], "error");
    assert_eq!(bad_row["error_code"], "malformed_response");
    assert_eq!(bad_row["retryable"], false);
    assert!(bad_row.get("http_status").is_none());
    assert!(bad_row.get("retry_after_ms").is_none());
    let bad_err = bad_row["models_error"].as_str().unwrap();
    assert!(
        !bad_err.contains("hdr-secret-tok-7777"),
        "custom header secret leaked in providers --models --json: {bad_err}"
    );
    assert!(bad_err.contains("[REDACTED]"));

    // `mercury models --json` emits the same structured ErrorInfo fields on error rows.
    let models_partial = mercury(dir.path(), &partial_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["models", "--json"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let models_json: Value = serde_json::from_slice(&models_partial.stdout).unwrap();
    assert_eq!(models_json["ok"], false);
    let m_provs = models_json["providers"].as_array().unwrap();
    let find_m = |name: &str| {
        m_provs
            .iter()
            .find(|p| p["name"] == name)
            .unwrap_or_else(|| panic!("missing provider {name} in {models_json}"))
    };
    let m_limited = find_m("limited");
    assert_eq!(m_limited["status"], "error");
    assert_eq!(m_limited["error_code"], "rate_limited");
    assert_eq!(m_limited["retryable"], true);
    assert_eq!(m_limited["http_status"], 429);
    assert_eq!(m_limited["retry_after_ms"], 7000);
    assert!(m_limited["error"].as_str().unwrap().contains("429"));
    assert_eq!(m_limited["detail"], m_limited["error"]);

    let m_bad = find_m("bad_json");
    assert_eq!(m_bad["status"], "error");
    assert_eq!(m_bad["error_code"], "malformed_response");
    assert_eq!(m_bad["retryable"], false);
    assert!(m_bad.get("http_status").is_none());
    assert!(!m_bad["error"]
        .as_str()
        .unwrap()
        .contains("hdr-secret-tok-7777"));

    // Human `providers --models` warns on missing configured models (including empty and >5 truncated)
    // and does NOT warn when configured model is present past the first 5 entries.
    let prov_text = mercury(dir.path(), &partial_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["providers", "--models"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let stdout = String::from_utf8(prov_text.stdout).unwrap();
    assert!(
        stdout.contains("models: m1, m2, m3, m4, m5 (+2 more; 7 total)\n"),
        "configured model past index 5 must not trigger missing warning: {stdout}"
    );
    assert!(
        !stdout.contains("[configured `z-configured` not listed]"),
        "unexpected missing warning for z-configured: {stdout}"
    );
    assert!(
        stdout.contains(
            "models: a1, a2, a3, a4, a5 (+1 more; 6 total)  [configured `absent-model` not listed]"
        ),
        "expected missing warning for truncated list: {stdout}"
    );
    assert!(
        stdout.contains("models: (none)  [configured `empty-configured` not listed]"),
        "expected missing warning for empty list: {stdout}"
    );

    // 2. All ready providers fail -> exit 1 and ok: false.
    let all_fail_cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "limited"
fallback = ["limited"]
[providers.limited]
base_url = "{}"
model = "limited-model"
"#,
            rate_limited.url
        ),
    );
    let all_fail = mercury(dir.path(), &all_fail_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["providers", "--models", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let all_fail_json: Value = serde_json::from_slice(&all_fail.stdout).unwrap();
    assert_eq!(all_fail_json["ok"], false);

    // 3. Zero ready providers -> providers --models exits 1 with ok: false,
    // while offline `providers` still exits 0 with ok: true.
    let unready_cfg = write_config(
        dir.path(),
        r#"default = "unready_only"
fallback = ["unready_only"]
[providers.unready_only]
base_url = "http://127.0.0.1:9/v1"
model = "some-model"
api_key_env = "MERCURY_CLI_TEST_UNSET_PROVIDERS_KEY"
"#,
    );
    let zero_ready_live = mercury(dir.path(), &unready_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("MERCURY_CLI_TEST_UNSET_PROVIDERS_KEY")
        .args(["providers", "--models", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let zero_ready_live_json: Value = serde_json::from_slice(&zero_ready_live.stdout).unwrap();
    assert_eq!(zero_ready_live_json["ok"], false);

    let zero_ready_offline = mercury(dir.path(), &unready_cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("MERCURY_CLI_TEST_UNSET_PROVIDERS_KEY")
        .args(["providers", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let zero_ready_offline_json: Value =
        serde_json::from_slice(&zero_ready_offline.stdout).unwrap();
    assert_eq!(zero_ready_offline_json["ok"], true);
}

#[test]
fn provider_custom_headers_and_auth_header_are_sent_on_chat_and_doctor() {
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "azure"
fallback = ["azure", "prefixed"]

[providers.azure]
base_url = "{url}"
model = "gpt-4o"
api_key_env = "TEST_AZURE_KEY"
auth_header = "api-key"
headers = {{ "HTTP-Referer" = "https://mercury.example", "X-Title" = "MercuryCLI" }}

[providers.prefixed]
base_url = "{url}"
model = "gpt-4o-mini"
api_key_env = "TEST_AZURE_KEY"
auth_header = "X-Gateway-Auth"
auth_prefix = "Token "
headers = {{ "X-Team" = "platform" }}
"#,
            url = stub.url
        ),
    );

    // 1. `mercury gen` sends custom HTTP headers and custom `api-key` header (no Bearer prefix).
    mercury(dir.path(), &cfg)
        .env("TEST_AZURE_KEY", "az-secret-key-9876")
        .args(["gen", "say ok"])
        .assert()
        .success();
    let hdrs = stub.last_headers();
    assert_eq!(
        hdrs.get("http-referer").map(String::as_str),
        Some("https://mercury.example")
    );
    assert_eq!(hdrs.get("x-title").map(String::as_str), Some("MercuryCLI"));
    assert_eq!(
        hdrs.get("api-key").map(String::as_str),
        Some("az-secret-key-9876")
    );
    assert!(
        !hdrs.contains_key("authorization"),
        "custom auth_header should not send Authorization: {hdrs:?}"
    );

    // 2. `mercury doctor` inherits custom headers and custom auth_header automatically.
    mercury(dir.path(), &cfg)
        .env("TEST_AZURE_KEY", "az-secret-key-9876")
        .args(["--provider", "azure", "doctor"])
        .assert()
        .success();
    let doc_hdrs = stub.last_headers();
    assert_eq!(
        doc_hdrs.get("http-referer").map(String::as_str),
        Some("https://mercury.example")
    );
    assert_eq!(
        doc_hdrs.get("api-key").map(String::as_str),
        Some("az-secret-key-9876")
    );

    // 3. Custom `auth_prefix` is prepended to the API key in `auth_header`.
    mercury(dir.path(), &cfg)
        .env("TEST_AZURE_KEY", "az-secret-key-9876")
        .args(["--provider", "prefixed", "gen", "say ok"])
        .assert()
        .success();
    let pref_hdrs = stub.last_headers();
    assert_eq!(
        pref_hdrs.get("x-gateway-auth").map(String::as_str),
        Some("Token az-secret-key-9876")
    );
    assert_eq!(
        pref_hdrs.get("x-team").map(String::as_str),
        Some("platform")
    );
}

#[test]
fn provider_secret_headers_are_redacted_across_config_providers_verbose_and_logs() {
    let secret_hdr = "gw-super-secret-header-value-4242";
    let secret_env = "az-super-secret-env-key-7777";
    let stub = Stub::start(move |_, _| {
        (
            401,
            json!({
                "error": {
                    "message": format!("rejected header {secret_hdr} and key {secret_env}")
                }
            }),
        )
    });
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "gw"
fallback = ["gw"]

[logging]
enabled = true
content = "full"

[providers.gw]
base_url = "{url}"
model = "gw-model"
api_key_env = "TEST_GW_KEY"
auth_header = "api-key"
headers = {{ "X-Title" = "Mercury", "X-API-Key" = "{secret_hdr}" }}
"#,
            url = stub.url
        ),
    );

    // 1. `mercury config show` (text & JSON) redacts secret headers while keeping non-secret ones.
    let show_text = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("TEST_GW_KEY", secret_env)
            .args(["config", "show"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(show_text.contains("auth_header: api-key"), "{show_text}");
    assert!(show_text.contains("X-Title"), "{show_text}");
    assert!(show_text.contains("Mercury"), "{show_text}");
    assert!(show_text.contains("[REDACTED]"), "{show_text}");
    assert!(
        !show_text.contains(secret_hdr),
        "secret leaked: {show_text}"
    );

    let show_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("TEST_GW_KEY", secret_env)
            .args(["config", "show", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    assert_eq!(show_json["providers"]["gw"]["auth_header"], "api-key");
    assert_eq!(
        show_json["providers"]["gw"]["headers"]["X-Title"],
        "Mercury"
    );
    assert_eq!(
        show_json["providers"]["gw"]["headers"]["X-API-Key"],
        "[REDACTED]"
    );

    // 2. `mercury providers --verbose` and `providers --json` redact secret headers.
    let prov_text = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("TEST_GW_KEY", secret_env)
            .args(["providers", "--verbose"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(prov_text.contains("auth_header: api-key"), "{prov_text}");
    assert!(prov_text.contains("X-Title=Mercury"), "{prov_text}");
    assert!(prov_text.contains("X-API-Key=[REDACTED]"), "{prov_text}");
    assert!(
        !prov_text.contains(secret_hdr),
        "secret leaked: {prov_text}"
    );

    let prov_json: Value = serde_json::from_slice(
        &mercury(dir.path(), &cfg)
            .env("TEST_GW_KEY", secret_env)
            .args(["providers", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout,
    )
    .unwrap();
    let gw_row = prov_json["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "gw")
        .unwrap();
    assert_eq!(gw_row["auth_header"], "api-key");
    assert_eq!(gw_row["headers"]["X-Title"], "Mercury");
    assert_eq!(gw_row["headers"]["X-API-Key"], "[REDACTED]");

    // 3. `--verbose` error trace and JSONL logs redact both the secret header value and API key.
    let err_out = mercury(dir.path(), &cfg)
        .env("TEST_GW_KEY", secret_env)
        .args(["--verbose", "gen", "hello"])
        .assert()
        .failure()
        .get_output()
        .clone();
    let stderr = String::from_utf8(err_out.stderr).unwrap();
    assert!(
        !stderr.contains(secret_hdr),
        "header secret leaked in stderr: {stderr}"
    );
    assert!(
        !stderr.contains(secret_env),
        "env key leaked in stderr: {stderr}"
    );
    assert!(
        stderr.contains("[REDACTED]"),
        "expected redaction in stderr: {stderr}"
    );

    let logs_raw = String::from_utf8(
        mercury(dir.path(), &cfg)
            .env("TEST_GW_KEY", secret_env)
            .args(["logs", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone(),
    )
    .unwrap();
    assert!(
        !logs_raw.contains(secret_hdr),
        "header secret leaked in logs: {logs_raw}"
    );
    assert!(
        !logs_raw.contains(secret_env),
        "env key leaked in logs: {logs_raw}"
    );
    assert!(
        logs_raw.contains("[REDACTED]"),
        "expected redaction in logs: {logs_raw}"
    );
}

fn verify_contains_cmd(needle: &str, file: &str) -> String {
    #[cfg(windows)]
    {
        format!("findstr /C:\"{needle}\" {file} >nul || (echo missing {needle} in {file} 1>&2 & exit /b 1)")
    }
    #[cfg(not(windows))]
    {
        format!("grep -q '{needle}' '{file}' || (echo 'missing {needle} in {file}' >&2; exit 1)")
    }
}

#[test]
fn verify_retries_usage_validation() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    std::fs::write(dir.path().join("a.rs"), "fn main() {}\n").unwrap();

    // --verify-retries > 0 without --verify -> exit 2 across edit, fill, batch
    mercury(dir.path(), &cfg)
        .args(["edit", "a.rs", "-i", "noop", "--verify-retries", "1"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains(
            "--verify-retries requires --verify",
        ));

    let json_out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "edit",
            "a.rs",
            "-i",
            "noop",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["error_code"], "usage_error");
    assert!(body["error"]
        .as_str()
        .unwrap_or("")
        .contains("--verify-retries requires --verify"));

    mercury(dir.path(), &cfg)
        .args(["fill", "a.rs", "--verify-retries", "1"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains(
            "--verify-retries requires --verify",
        ));

    mercury(dir.path(), &cfg)
        .args(["batch", "--verify-retries", "1"])
        .write_stdin("{\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"x\"}\n")
        .assert()
        .code(2)
        .stderr(predicates::str::contains(
            "--verify-retries requires --verify",
        ));

    // Above hard upper bound (5) -> exit 2
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "-i",
            "noop",
            "--verify",
            "exit 0",
            "--verify-retries",
            "6",
        ])
        .assert()
        .code(2);
}

#[test]
fn verify_retries_edit_recovers_and_saves_single_pre_run_undo_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let prompts_cap = Arc::clone(&prompts);

    let stub = Stub::start(move |req, n| {
        prompts_cap.lock().unwrap().push(user_prompt(req));
        if n == 1 {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "```rust\nfn v() -> &'static str { \"BROKEN_CANDIDATE\" }\n```" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 5 }
                }),
            )
        } else {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "```rust\nfn v() -> &'static str { \"GOOD_FIXED\" }\n```" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 12, "completion_tokens": 6 }
                }),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let file = dir.path().join("a.rs");
    let orig = "fn v() -> &'static str { \"ORIGINAL\" }\n";
    std::fs::write(&file, orig).unwrap();

    let verify_cmd = verify_contains_cmd("GOOD_FIXED", "a.rs");
    let out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "edit",
            "a.rs",
            "-i",
            "return GOOD_FIXED",
            "--verify",
            &verify_cmd,
            "--verify-retries",
            "2",
        ])
        .assert()
        .success()
        .get_output()
        .clone();

    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["verify"]["passed"], true);
    assert_eq!(body["files"][0]["ok"], true);
    assert_eq!(body["files"][0]["written"], true);
    assert_eq!(body["files"][0]["changed"], true);
    // Diff must be computed against original pre-run content, not attempt 1's failed candidate.
    let diff = body["files"][0]["diff"].as_str().unwrap_or("");
    assert!(
        diff.contains("-fn v() -> &'static str { \"ORIGINAL\" }"),
        "diff: {diff}"
    );
    assert!(
        diff.contains("+fn v() -> &'static str { \"GOOD_FIXED\" }"),
        "diff: {diff}"
    );
    // Usage must accumulate across attempt 1 and attempt 2.
    assert_eq!(body["usage"]["prompt_tokens"], 22);
    assert_eq!(body["usage"]["completion_tokens"], 11);

    assert_eq!(
        std::fs::read_to_string(&file).unwrap(),
        "fn v() -> &'static str { \"GOOD_FIXED\" }\n"
    );

    // Repair prompt must include both the failed candidate and verify output_tail.
    let seen = prompts.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    assert!(
        seen[1].contains("BROKEN_CANDIDATE"),
        "repair prompt missing failed candidate: {}",
        seen[1]
    );
    assert!(
        seen[1].contains("missing GOOD_FIXED in a.rs"),
        "repair prompt missing verify error tail: {}",
        seen[1]
    );

    // Undo restores the original pre-run content from the single saved snapshot.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);
}

#[test]
fn verify_retries_fill_and_batch_recover_from_initial_failure() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    // 1. `mercury fill` with --verify-retries 2
    let fill_stub = Stub::start(|_req, n| {
        if n == 1 {
            (200, reply("```rust\n    \"BROKEN_FILL\"\n```"))
        } else {
            (
                200,
                reply("```rust\nfn answer() -> &'static str {\n    \"GOOD_FILL\"\n}\n```"),
            )
        }
    });
    let fill_cfg = stub_config(dir.path(), &fill_stub.url);
    let fill_file = dir.path().join("fill.rs");
    let fill_orig = "fn answer() -> &'static str {\n    // MERCURY:FILL return GOOD_FILL\n}\n";
    std::fs::write(&fill_file, fill_orig).unwrap();

    let fill_verify = verify_contains_cmd("GOOD_FILL", "fill.rs");
    mercury(dir.path(), &fill_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "fill",
            "fill.rs",
            "--verify",
            &fill_verify,
            "--verify-retries",
            "2",
        ])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&fill_file).unwrap(),
        "fn answer() -> &'static str {\n    \"GOOD_FILL\"\n}\n"
    );

    // Undo restores original marker file.
    mercury(dir.path(), &fill_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&fill_file).unwrap(), fill_orig);

    // 2. `mercury batch` with --verify-retries 2
    let batch_stub = Stub::start(|_req, n| {
        if n == 1 {
            (200, reply("```rust\nfn b() -> i32 { 0 }\n```"))
        } else {
            (200, reply("```rust\nfn b() -> i32 { 42 }\n```"))
        }
    });
    let batch_cfg = stub_config(dir.path(), &batch_stub.url);
    let batch_file = dir.path().join("b.rs");
    std::fs::write(&batch_file, "fn b() -> i32 { 1 }\n").unwrap();

    let batch_verify = verify_contains_cmd("42", "b.rs");
    let out = mercury(dir.path(), &batch_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "batch",
            "--verify",
            &batch_verify,
            "--verify-retries",
            "2",
        ])
        .write_stdin(
            "{\"id\":\"j1\",\"op\":\"edit\",\"file\":\"b.rs\",\"instruction\":\"return 42\"}\n",
        )
        .assert()
        .success()
        .get_output()
        .clone();
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["verify"]["passed"], true);
    assert_eq!(body["results"][0]["written"], true);
    assert_eq!(
        std::fs::read_to_string(&batch_file).unwrap(),
        "fn b() -> i32 { 42 }\n"
    );
}

#[test]
fn verify_retries_exhausted_rolls_back_all_files_without_undo_snapshot() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cap = Arc::clone(&calls);

    let stub = Stub::start(move |_req, n| {
        calls_cap.fetch_add(1, Ordering::SeqCst);
        (
            200,
            reply(&format!("```rust\nfn v() -> i32 {{ {} }}\n```", n + 10)),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let orig_a = "fn v() -> i32 { 1 }\n";
    let orig_b = "fn v() -> i32 { 2 }\n";
    std::fs::write(&a, orig_a).unwrap();
    std::fs::write(&b, orig_b).unwrap();

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "a.rs",
            "b.rs",
            "-i",
            "update",
            "--verify",
            "echo verify_boom && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3)
        .stderr(predicates::str::contains("verify_boom"));

    // 2 files * (1 initial + 2 retries) = 6 provider calls.
    assert_eq!(calls.load(Ordering::SeqCst), 6);
    // Both files restored to exact pre-run contents.
    assert_eq!(std::fs::read_to_string(&a).unwrap(), orig_a);
    assert_eq!(std::fs::read_to_string(&b).unwrap(), orig_b);
    // No undo snapshot saved on failed verify.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1);
}

#[test]
fn verify_retries_max_cost_stops_retries_and_rolls_back() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cap = Arc::clone(&calls);

    let stub = Stub::start(move |_req, _n| {
        calls_cap.fetch_add(1, Ordering::SeqCst);
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "```rust\nfn v() -> i32 { 99 }\n```" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 1000, "completion_tokens": 1000 }
            }),
        )
    });
    // Price at $1000/Mtok in + $1000/Mtok out -> 1000 in + 1000 out = $2.00 actual cost.
    // With --max-tokens 64, pre-flight estimate is small enough for call 1 under --max-cost 1.50,
    // after which actual spend ($2.00) exceeds $1.50 and blocks any retry call.
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"
default = "stub"
fallback = ["stub"]

[providers.stub]
base_url = "{}"
model = "stub-model"
price_in_per_mtok = 1000.0
price_out_per_mtok = 1000.0
"#,
            stub.url
        ),
    );
    let file = dir.path().join("a.rs");
    let orig = "fn v() -> i32 { 1 }\n";
    std::fs::write(&file, orig).unwrap();

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--max-cost",
            "1.50",
            "edit",
            "a.rs",
            "-i",
            "change to 99",
            "--max-tokens",
            "64",
            "--verify",
            "echo budget_verify_fail && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3)
        .stderr(predicates::str::contains("budget_verify_fail"));

    // Spend cap stopped retries immediately after attempt 1.
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1);
}

#[test]
fn verify_retries_truncated_repair_never_applied_and_rolls_back() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cap = Arc::clone(&calls);

    let stub = Stub::start(move |_req, n| {
        calls_cap.fetch_add(1, Ordering::SeqCst);
        if n == 1 {
            (200, reply("```rust\nfn v() -> i32 { 2 }\n```"))
        } else {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "```rust\nfn v() -> i32 { " },
                        "finish_reason": "length"
                    }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 4 }
                }),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let file = dir.path().join("a.rs");
    let orig = "fn v() -> i32 { 1 }\n";
    std::fs::write(&file, orig).unwrap();

    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "-i",
            "return 2",
            "--verify",
            "echo trunc_fail && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3);

    // Stopped immediately on truncated repair attempt without retrying again.
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    // Original pre-run content restored; truncated output never applied.
    assert_eq!(std::fs::read_to_string(&file).unwrap(), orig);
}

#[test]
fn verify_retries_telemetry_in_json_and_stderr_for_budget_provider_and_scope_errors() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Default --verify (verify_retries == 0) omits retry telemetry keys from --json.
    let dir0 = tempfile::tempdir().unwrap();
    let stub0 = Stub::start(|_req, _n| (200, reply("```rust\nfn v() -> i32 { 2 }\n```")));
    let cfg0 = stub_config(dir0.path(), &stub0.url);
    std::fs::write(dir0.path().join("a.rs"), "fn v() -> i32 { 1 }\n").unwrap();
    let verify_ok = verify_contains_cmd("2", "a.rs");
    let out0 = mercury(dir0.path(), &cfg0)
        .args([
            "--json", "edit", "a.rs", "-i", "set 2", "--verify", &verify_ok,
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let body0: Value = serde_json::from_slice(&out0.stdout).unwrap();
    assert_eq!(body0["verify"]["passed"], true);
    assert!(body0["verify"].get("retries_used").is_none());
    assert!(body0["verify"].get("stop_reason").is_none());
    assert!(body0["verify"].get("repair_errors").is_none());

    // 2. Budget limit before attempt 1 surfaces retries_used=0, stop_reason=budget_exceeded, and concrete error in JSON + stderr.
    let dir1 = tempfile::tempdir().unwrap();
    let stub1 = Stub::start(|_req, _n| {
        (
            200,
            json!({
                "choices": [{
                    "message": { "role": "assistant", "content": "```rust\nfn v() -> i32 { 99 }\n```" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 1000, "completion_tokens": 1000 }
            }),
        )
    });
    let cfg1 = write_config(
        dir1.path(),
        &format!(
            r#"
default = "stub"
fallback = ["stub"]

[providers.stub]
base_url = "{}"
model = "stub-model"
price_in_per_mtok = 1000.0
price_out_per_mtok = 1000.0
"#,
            stub1.url
        ),
    );
    let f1 = dir1.path().join("a.rs");
    std::fs::write(&f1, "fn v() -> i32 { 1 }\n").unwrap();
    let out1 = mercury(dir1.path(), &cfg1)
        .args([
            "--json",
            "--max-cost",
            "1.50",
            "edit",
            "a.rs",
            "-i",
            "change to 99",
            "--max-tokens",
            "64",
            "--verify",
            "echo budget_fail && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3)
        .get_output()
        .clone();
    let body1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(body1["verify"]["passed"], false);
    assert_eq!(body1["verify"]["retries_used"], 0);
    assert_eq!(body1["verify"]["stop_reason"], "budget_exceeded");
    assert!(body1["verify"]["repair_errors"][0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("spend limit"));
    assert_eq!(
        std::fs::read_to_string(&f1).unwrap(),
        "fn v() -> i32 { 1 }\n"
    );

    // Same budget failure in human mode prints telemetry on stderr.
    mercury(dir1.path(), &cfg1)
        .args([
            "--max-cost",
            "1.50",
            "edit",
            "a.rs",
            "-i",
            "change to 99",
            "--max-tokens",
            "64",
            "--verify",
            "echo budget_fail && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3)
        .stderr(predicates::str::contains(
            "retries_used=0, stop_reason=budget_exceeded",
        ))
        .stderr(predicates::str::contains("spend limit"));

    // 3. Provider error during repair surfaces retries_used=1, stop_reason=repair_error, and concrete error.
    let dir2 = tempfile::tempdir().unwrap();
    let stub2 = Stub::start(|_req, n| {
        if n == 1 {
            (200, reply("```rust\nfn v() -> i32 { 2 }\n```"))
        } else {
            (400, json!({"error": {"message": "bad repair request"}}))
        }
    });
    let cfg2 = stub_config(dir2.path(), &stub2.url);
    let f2 = dir2.path().join("a.rs");
    std::fs::write(&f2, "fn v() -> i32 { 1 }\n").unwrap();
    let out2 = mercury(dir2.path(), &cfg2)
        .args([
            "--json",
            "edit",
            "a.rs",
            "-i",
            "return 2",
            "--verify",
            "echo prov_fail && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3)
        .get_output()
        .clone();
    let body2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(body2["verify"]["retries_used"], 1);
    assert_eq!(body2["verify"]["stop_reason"], "repair_error");
    assert_eq!(body2["verify"]["repair_errors"][0]["path"], "a.rs");
    assert!(body2["verify"]["repair_errors"][0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("bad repair request"));
    assert_eq!(
        std::fs::read_to_string(&f2).unwrap(),
        "fn v() -> i32 { 1 }\n"
    );

    // 4. Scoped --lines edit preserves untouched lines across repair; unresolvable --symbol aborts without calling provider again.
    let dir3 = tempfile::tempdir().unwrap();
    let stub3 = Stub::start(|_req, n| {
        if n == 1 {
            (200, reply("```rust\nconst MID: i32 = 999;\n```"))
        } else {
            (200, reply("```rust\nconst MID: i32 = 42;\n```"))
        }
    });
    let cfg3 = stub_config(dir3.path(), &stub3.url);
    let f3 = dir3.path().join("scoped.rs");
    std::fs::write(
        &f3,
        "const TOP: i32 = 1;\nconst MID: i32 = 2;\nconst BOT: i32 = 3;\n",
    )
    .unwrap();
    let verify_mid = verify_contains_cmd("MID: i32 = 42", "scoped.rs");
    let out3 = mercury(dir3.path(), &cfg3)
        .args([
            "--json",
            "edit",
            "scoped.rs",
            "--lines",
            "2:2",
            "-i",
            "set MID to 42",
            "--verify",
            &verify_mid,
            "--verify-retries",
            "2",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let body3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(body3["verify"]["passed"], true);
    assert_eq!(body3["verify"]["retries_used"], 1);
    assert_eq!(body3["verify"]["stop_reason"], "passed");
    assert_eq!(
        std::fs::read_to_string(&f3).unwrap(),
        "const TOP: i32 = 1;\nconst MID: i32 = 42;\nconst BOT: i32 = 3;\n"
    );

    let dir4 = tempfile::tempdir().unwrap();
    let calls4 = Arc::new(AtomicUsize::new(0));
    let calls4_cap = Arc::clone(&calls4);
    let stub4 = Stub::start(move |_req, _n| {
        calls4_cap.fetch_add(1, Ordering::SeqCst);
        (200, reply("```rust\nfn renamed_fn() -> i32 { 2 }\n```"))
    });
    let cfg4 = stub_config(dir4.path(), &stub4.url);
    let f4 = dir4.path().join("sym.rs");
    let orig4 = "fn keep() {}\nfn target_fn() -> i32 { 1 }\n";
    std::fs::write(&f4, orig4).unwrap();
    let out4 = mercury(dir4.path(), &cfg4)
        .args([
            "--json",
            "edit",
            "sym.rs",
            "--symbol",
            "target_fn",
            "-i",
            "update target_fn",
            "--verify",
            "echo sym_fail && exit 1",
            "--verify-retries",
            "2",
        ])
        .assert()
        .code(3)
        .get_output()
        .clone();
    assert_eq!(calls4.load(Ordering::SeqCst), 1);
    let body4: Value = serde_json::from_slice(&out4.stdout).unwrap();
    assert_eq!(body4["verify"]["retries_used"], 1);
    assert_eq!(body4["verify"]["stop_reason"], "repair_error");
    assert!(body4["verify"]["repair_errors"][0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("target_fn"));
    assert_eq!(std::fs::read_to_string(&f4).unwrap(), orig4);
}

#[cfg(unix)]
#[test]
fn confirm_with_verify_retries_prompts_for_repairs_and_rolls_back_on_decline() {
    let dir = tempfile::tempdir().unwrap();
    let bin = env!("CARGO_BIN_EXE_mercury");

    let run_pty =
        |cfg: &std::path::Path, args: &[&str], replies: &[&str]| -> (i32, String, String) {
            let script = r#"
import json, os, pty, select, subprocess, sys
cwd = sys.argv[1]
replies = json.loads(sys.argv[2])
cmd = sys.argv[3:]
master, slave = pty.openpty()
proc = subprocess.Popen(
    cmd,
    cwd=cwd,
    stdin=slave,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    close_fds=True,
)
os.close(slave)
stdout_chunks = []
stderr_chunks = []
out_fd = proc.stdout.fileno()
err_fd = proc.stderr.fileno()
reply_idx = 0
err_buf = b""
open_fds = [out_fd, err_fd]
while open_fds:
    r, _, _ = select.select(open_fds, [], [], 5.0)
    if not r:
        break
    for fd in r:
        data = os.read(fd, 4096)
        if not data:
            open_fds.remove(fd)
            continue
        if fd == out_fd:
            stdout_chunks.append(data)
        else:
            stderr_chunks.append(data)
            err_buf += data
            while reply_idx < len(replies) and b"[y/N/a/q] " in err_buf:
                _, err_buf = err_buf.split(b"[y/N/a/q] ", 1)
                os.write(master, (replies[reply_idx] + "\n").encode())
                reply_idx += 1
rc = proc.wait(timeout=15)
os.close(master)
print(json.dumps({
    "code": rc,
    "stdout": b"".join(stdout_chunks).decode("utf-8", "replace"),
    "stderr": b"".join(stderr_chunks).decode("utf-8", "replace"),
}))
"#;
            let mut cmd = std::process::Command::new("python3");
            cmd.arg("-c")
                .arg(script)
                .arg(dir.path())
                .arg(serde_json::to_string(replies).unwrap())
                .arg(bin)
                .arg("--config")
                .arg(cfg)
                .args(args)
                .env_remove("MERCURY_CONFIG")
                .env_remove("MERCURY_PROVIDER")
                .env_remove("MERCURY_MODEL")
                .env_remove("MERCURY_PROFILE")
                .env("MERCURY_NO_LOG", "1");
            let output = cmd.output().expect("python3 PTY harness failed to run");
            assert!(
                output.status.success(),
                "PTY harness exited with {:?}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            let parsed: Value = serde_json::from_slice(&output.stdout).unwrap();
            (
                parsed["code"].as_i64().unwrap() as i32,
                parsed["stdout"].as_str().unwrap().to_string(),
                parsed["stderr"].as_str().unwrap().to_string(),
            )
        };

    // 1. edit --confirm --verify --verify-retries 1: approve a.rs (y), decline b.rs (n), approve repair (y) -> pass.
    let stub1 = Stub::start(|req, _n| {
        let prompt = user_prompt(req);
        if prompt.contains("fn b()") {
            (200, reply("```rust\nfn b() -> i32 { 99 }\n```"))
        } else if prompt.contains("BROKEN_A") {
            (
                200,
                reply("```rust\nfn a() -> &'static str { \"GOOD_A\" }\n```"),
            )
        } else {
            (
                200,
                reply("```rust\nfn a() -> &'static str { \"BROKEN_A\" }\n```"),
            )
        }
    });
    let cfg1 = stub_config(dir.path(), &stub1.url);
    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    std::fs::write(&a, "fn a() -> &'static str { \"ORIG_A\" }\n").unwrap();
    std::fs::write(&b, "fn b() -> i32 { 0 }\n").unwrap();
    let verify_a = verify_contains_cmd("GOOD_A", "a.rs");

    let (code, _stdout, stderr) = run_pty(
        &cfg1,
        &[
            "edit",
            "a.rs",
            "b.rs",
            "-i",
            "return GOOD_A",
            "--confirm",
            "--verify",
            &verify_a,
            "--verify-retries",
            "1",
        ],
        &["y", "n", "y"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(
        stderr.contains("retries_used=1, stop_reason=passed"),
        "stderr: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a() -> &'static str { \"GOOD_A\" }\n"
    );
    assert_eq!(
        std::fs::read_to_string(&b).unwrap(),
        "fn b() -> i32 { 0 }\n"
    );

    // 2. edit --confirm --verify --verify-retries 1: decline repair diff -> rollback + stop_reason=user_declined.
    std::fs::write(&a, "fn a() -> &'static str { \"ORIG_A\" }\n").unwrap();
    let (code, _stdout, stderr) = run_pty(
        &cfg1,
        &[
            "edit",
            "a.rs",
            "-i",
            "return GOOD_A",
            "--confirm",
            "--verify",
            &verify_a,
            "--verify-retries",
            "1",
        ],
        &["y", "n"],
    );
    assert_eq!(code, 3, "stderr: {stderr}");
    assert!(stderr.contains("user_declined"), "stderr: {stderr}");
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a() -> &'static str { \"ORIG_A\" }\n"
    );

    // 3. fill --confirm --verify --verify-retries 1: approve initial + approve repair -> pass.
    let stub2 = Stub::start(|req, _n| {
        let prompt = user_prompt(req);
        if prompt.contains("BROKEN_FILL") {
            (
                200,
                reply("```rust\nfn f() -> &'static str {\n    \"GOOD_FILL\"\n}\n```"),
            )
        } else {
            (200, reply("```rust\n    \"BROKEN_FILL\"\n```"))
        }
    });
    let cfg2 = stub_config(dir.path(), &stub2.url);
    let fill_file = dir.path().join("f.rs");
    std::fs::write(
        &fill_file,
        "fn f() -> &'static str {\n    // MERCURY:FILL return GOOD_FILL\n}\n",
    )
    .unwrap();
    let verify_f = verify_contains_cmd("GOOD_FILL", "f.rs");
    let (code, _stdout, stderr) = run_pty(
        &cfg2,
        &[
            "fill",
            "f.rs",
            "--confirm",
            "--verify",
            &verify_f,
            "--verify-retries",
            "1",
        ],
        &["y", "y"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(
        stderr.contains("retries_used=1, stop_reason=passed"),
        "stderr: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(&fill_file).unwrap(),
        "fn f() -> &'static str {\n    \"GOOD_FILL\"\n}\n"
    );

    // 4. batch --confirm --verify --verify-retries 1: approve repair -> pass; decline repair -> rollback + user_declined.
    let cfg3 = stub_config(dir.path(), &stub1.url);
    std::fs::write(&a, "fn a() -> &'static str { \"ORIG_A\" }\n").unwrap();
    let jobs_path = dir.path().join("confirm_retry.jsonl");
    std::fs::write(
        &jobs_path,
        format!(
            "{}\n{}\n",
            json!({ "id": "j1", "op": "edit", "file": "a.rs", "instruction": "return GOOD_A" }),
            json!({ "id": "j2", "op": "edit", "file": "b.rs", "instruction": "update b" }),
        ),
    )
    .unwrap();
    let (code, stdout, stderr) = run_pty(
        &cfg3,
        &[
            "batch",
            "confirm_retry.jsonl",
            "--confirm",
            "--verify",
            &verify_a,
            "--verify-retries",
            "1",
        ],
        &["y", "n", "y"],
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(
        stderr.contains("retries_used=1, stop_reason=passed"),
        "stderr: {stderr}"
    );
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).expect("valid JSONL"))
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["written"], true);
    assert_eq!(lines[1]["written"], false);
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a() -> &'static str { \"GOOD_A\" }\n"
    );
    assert_eq!(
        std::fs::read_to_string(&b).unwrap(),
        "fn b() -> i32 { 0 }\n"
    );

    std::fs::write(&a, "fn a() -> &'static str { \"ORIG_A\" }\n").unwrap();
    let (code, _stdout, stderr) = run_pty(
        &cfg3,
        &[
            "batch",
            "confirm_retry.jsonl",
            "--confirm",
            "--verify",
            &verify_a,
            "--verify-retries",
            "1",
        ],
        &["y", "n", "n"],
    );
    assert_eq!(code, 3, "stderr: {stderr}");
    assert!(stderr.contains("user_declined"), "stderr: {stderr}");
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn a() -> &'static str { \"ORIG_A\" }\n"
    );
}

#[test]
fn mcp_require_clean_git_config_and_per_call_guards_all_write_tools() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("git must be installed");
        assert!(status.success(), "git {:?} failed", args);
    };

    run_git(&["init", "-q"]);
    let edit_file = dir.path().join("edit.rs");
    let fill_file = dir.path().join("fill.rs");
    let batch_file = dir.path().join("batch.rs");
    std::fs::write(&edit_file, "fn e() -> i32 { 1 }\n").unwrap();
    std::fs::write(
        &fill_file,
        "fn f() -> i32 {\n    // MERCURY:FILL return 1\n}\n",
    )
    .unwrap();
    std::fs::write(&batch_file, "fn b() -> i32 { 1 }\n").unwrap();
    run_git(&["add", "edit.rs", "fill.rs", "batch.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    let stub = Stub::start(|req, _| {
        let text = req.to_string();
        if text.contains("MERCURY:FILL") {
            (200, reply("```rust\n    2\n```"))
        } else {
            (200, reply("```rust\nfn updated() -> i32 { 2 }\n```"))
        }
    });

    // Config with `require_clean_git = true`
    let strict_cfg = write_config(
        dir.path(),
        &format!(
            r#"
default = "stub"
fallback = ["stub"]
require_clean_git = true

[providers.stub]
base_url = "{}"
model = "stub-dllm"
diffusion = true
"#,
            stub.url
        ),
    );

    // Dirty all three tracked files.
    let dirty_edit = "fn e() -> i32 { 42 }\n";
    let dirty_fill = "fn f() -> i32 {\n    // MERCURY:FILL return 42\n}\n";
    let dirty_batch = "fn b() -> i32 { 42 }\n";
    std::fs::write(&edit_file, dirty_edit).unwrap();
    std::fs::write(&fill_file, dirty_fill).unwrap();
    std::fs::write(&batch_file, dirty_batch).unwrap();

    let call_mcp = |cfg_path: &Path, req: Value| -> Value {
        let out = mercury(dir.path(), cfg_path)
            .env("XDG_STATE_HOME", state_dir.path())
            .arg("mcp")
            .write_stdin(format!("{req}\n"))
            .assert()
            .success()
            .get_output()
            .clone();
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap()
    };

    // 1. With `require_clean_git = true` in config, write=true refuses dirty targets for edit/fill/batch without calling the model.
    for (id, name, arguments, expected_file) in [
        (
            1,
            "mercury_edit",
            json!({"files": ["edit.rs"], "instruction": "update", "write": true}),
            "edit.rs",
        ),
        (
            2,
            "mercury_fill",
            json!({"file": "fill.rs", "write": true}),
            "fill.rs",
        ),
        (
            3,
            "mercury_batch",
            json!({"jobs": [{"op": "edit", "file": "batch.rs", "instruction": "update"}], "write": true}),
            "batch.rs",
        ),
    ] {
        let reply = call_mcp(
            &strict_cfg,
            json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}),
        );
        assert_eq!(reply["result"]["isError"], true, "{name}: {reply}");
        let text = reply["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains(expected_file) && text.contains("--require-clean-git"),
            "{name} should name dirty path {expected_file}: {text}"
        );
    }
    assert_eq!(
        stub.count(),
        0,
        "dirty targets must be refused before model calls"
    );
    assert_eq!(std::fs::read_to_string(&edit_file).unwrap(), dirty_edit);
    assert_eq!(std::fs::read_to_string(&fill_file).unwrap(), dirty_fill);
    assert_eq!(std::fs::read_to_string(&batch_file).unwrap(), dirty_batch);

    // 2. dry_run=true and diff-only (write=false) bypass clean-git guard even on dirty files.
    let dry_reply = call_mcp(
        &strict_cfg,
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "mercury_edit", "arguments": {"files": ["edit.rs"], "instruction": "update", "write": true, "dry_run": true}}}),
    );
    assert_eq!(dry_reply["result"]["isError"], false, "{dry_reply}");
    assert_eq!(stub.count(), 0);

    let diff_reply = call_mcp(
        &strict_cfg,
        json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "mercury_edit", "arguments": {"files": ["edit.rs"], "instruction": "update", "write": false}}}),
    );
    assert_eq!(diff_reply["result"]["isError"], false, "{diff_reply}");
    assert_eq!(std::fs::read_to_string(&edit_file).unwrap(), dirty_edit);
    let calls_after_diff = stub.count();
    assert_eq!(calls_after_diff, 1);

    // 3. Per-call `require_clean_git: true` enforces the guard even when config has `require_clean_git = false`.
    let loose_cfg = stub_config(dir.path(), &stub.url);
    for (id, name, arguments, expected_file) in [
        (
            20,
            "mercury_edit",
            json!({"files": ["edit.rs"], "instruction": "update", "write": true, "require_clean_git": true}),
            "edit.rs",
        ),
        (
            21,
            "mercury_fill",
            json!({"file": "fill.rs", "write": true, "require_clean_git": true}),
            "fill.rs",
        ),
        (
            22,
            "mercury_batch",
            json!({"jobs": [{"op": "edit", "file": "batch.rs", "instruction": "update"}], "write": true, "require_clean_git": true}),
            "batch.rs",
        ),
    ] {
        let reply = call_mcp(
            &loose_cfg,
            json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}),
        );
        assert_eq!(reply["result"]["isError"], true, "{name}: {reply}");
        let text = reply["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(text.contains(expected_file), "{name}: {text}");
    }
    assert_eq!(stub.count(), calls_after_diff);

    // 4. Clean targets succeed even with `require_clean_git = true`.
    run_git(&["checkout", "--", "edit.rs"]);
    let ok_reply = call_mcp(
        &strict_cfg,
        json!({"jsonrpc": "2.0", "id": 30, "method": "tools/call", "params": {"name": "mercury_edit", "arguments": {"files": ["edit.rs"], "instruction": "update", "write": true}}}),
    );
    assert_eq!(ok_reply["result"]["isError"], false, "{ok_reply}");
    assert_eq!(
        std::fs::read_to_string(&edit_file)
            .unwrap()
            .replace("\r\n", "\n"),
        "fn updated() -> i32 { 2 }\n"
    );
}

#[test]
fn mcp_undo_records_snapshots_and_supports_dry_run_drift_force_and_no_undo() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let text = req.to_string();
        if text.contains("MERCURY:FILL") {
            (200, reply("```rust\n    99\n```"))
        } else {
            (200, reply("```rust\nfn v() -> i32 { 2 }\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let call_mcp = |cfg_path: &Path, req: Value| -> Value {
        let out = mercury(dir.path(), cfg_path)
            .env("XDG_STATE_HOME", state_dir.path())
            .arg("mcp")
            .write_stdin(format!("{req}\n"))
            .assert()
            .success()
            .get_output()
            .clone();
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap()
    };

    // Fetch mercury_undo outputSchema from tools/list.
    let list_reply = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 0, "method": "tools/list"}),
    );
    let undo_schema = list_reply["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "mercury_undo")
        .expect("mercury_undo tool present")["outputSchema"]
        .clone();

    // 1. `mercury_edit` write -> `mercury_undo` dry_run -> drift refusal -> `force: true` -> consumed.
    let f = dir.path().join("v.rs");
    let orig = "fn v() -> i32 { 1 }\n";
    std::fs::write(&f, orig).unwrap();

    let edit_reply = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "mercury_edit", "arguments": {"files": ["v.rs"], "instruction": "return 2", "write": true}}}),
    );
    assert_eq!(edit_reply["result"]["isError"], false, "{edit_reply}");
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn v() -> i32 { 2 }\n"
    );

    let dry_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {"dry_run": true}}}),
    );
    assert_eq!(dry_undo["result"]["isError"], false, "{dry_undo}");
    let dry_sc = &dry_undo["result"]["structuredContent"];
    assert_matches_schema(dry_sc, &undo_schema, "mercury_undo_dry_run");
    assert_eq!(dry_sc["ok"], true);
    assert_eq!(dry_sc["dry_run"], true);
    assert_eq!(dry_sc["command"], "edit");
    assert_eq!(dry_sc["restored"].as_array().unwrap().len(), 1);
    assert_eq!(
        std::fs::read_to_string(&f).unwrap(),
        "fn v() -> i32 { 2 }\n"
    );

    // External modification triggers drift refusal without force=true.
    let manual = "fn v() -> i32 { 777 }\n";
    std::fs::write(&f, manual).unwrap();
    let drift_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {}}}),
    );
    assert_eq!(drift_undo["result"]["isError"], true, "{drift_undo}");
    assert!(drift_undo["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("changed since mercury wrote them"));
    assert_eq!(std::fs::read_to_string(&f).unwrap(), manual);

    // `force: true` overrides drift and consumes the snapshot.
    let force_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {"force": true}}}),
    );
    assert_eq!(force_undo["result"]["isError"], false, "{force_undo}");
    let force_sc = &force_undo["result"]["structuredContent"];
    assert_matches_schema(force_sc, &undo_schema, "mercury_undo_force");
    assert_eq!(force_sc["ok"], true);
    assert_eq!(force_sc["dry_run"], false);
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);

    // Second undo fails because the snapshot was consumed.
    let empty_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {}}}),
    );
    assert_eq!(empty_undo["result"]["isError"], true, "{empty_undo}");
    assert!(empty_undo["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("no undo snapshot found"));

    // 2. `mercury_fill` and `mercury_batch` also record snapshots restored by `mercury_undo`.
    let fill_file = dir.path().join("fill.rs");
    let fill_orig = "fn hole() -> i32 {\n    // MERCURY:FILL return 99\n}\n";
    std::fs::write(&fill_file, fill_orig).unwrap();
    let fill_reply = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "mercury_fill", "arguments": {"file": "fill.rs", "write": true}}}),
    );
    assert_eq!(fill_reply["result"]["isError"], false, "{fill_reply}");
    let fill_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {}}}),
    );
    assert_eq!(fill_undo["result"]["isError"], false, "{fill_undo}");
    assert_eq!(fill_undo["result"]["structuredContent"]["command"], "fill");
    assert_eq!(std::fs::read_to_string(&fill_file).unwrap(), fill_orig);

    let batch_reply = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "mercury_batch", "arguments": {"jobs": [{"op": "edit", "file": "v.rs", "instruction": "return 2"}], "write": true}}}),
    );
    assert_eq!(batch_reply["result"]["isError"], false, "{batch_reply}");
    let batch_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {}}}),
    );
    assert_eq!(batch_undo["result"]["isError"], false, "{batch_undo}");
    assert_eq!(
        batch_undo["result"]["structuredContent"]["command"],
        "batch"
    );
    assert_eq!(std::fs::read_to_string(&f).unwrap(), orig);

    // 3. `no_undo: true` per-call and `undo = false` in config skip snapshot creation.
    let no_undo_reply = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "mercury_edit", "arguments": {"files": ["v.rs"], "instruction": "return 2", "write": true, "no_undo": true}}}),
    );
    assert_eq!(no_undo_reply["result"]["isError"], false, "{no_undo_reply}");
    let after_no_undo = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {}}}),
    );
    assert_eq!(after_no_undo["result"]["isError"], true, "{after_no_undo}");

    let no_undo_cfg = write_config(
        dir.path(),
        &format!(
            r#"
default = "stub"
fallback = ["stub"]
undo = false

[providers.stub]
base_url = "{}"
model = "stub-dllm"
diffusion = true
"#,
            stub.url
        ),
    );
    std::fs::write(&f, orig).unwrap();
    let cfg_no_undo_reply = call_mcp(
        &no_undo_cfg,
        json!({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "mercury_edit", "arguments": {"files": ["v.rs"], "instruction": "return 2", "write": true}}}),
    );
    assert_eq!(
        cfg_no_undo_reply["result"]["isError"], false,
        "{cfg_no_undo_reply}"
    );
    let after_cfg_no_undo = call_mcp(
        &no_undo_cfg,
        json!({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {}}}),
    );
    assert_eq!(
        after_cfg_no_undo["result"]["isError"], true,
        "{after_cfg_no_undo}"
    );

    // 4. Invalid / unknown params on `mercury_undo` return JSON-RPC -32602.
    let bad_args = call_mcp(
        &cfg,
        json!({"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "mercury_undo", "arguments": {"extra": true}}}),
    );
    assert_eq!(bad_args["error"]["code"], -32602, "{bad_args}");
}

#[test]
fn gen_history_is_opt_in_and_no_log_saves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let conv_file = dir.path().join(".mercury-test-conversations.jsonl");
    let conv_dir = dir.path().join(".mercury-test-conversations");
    let stub = Stub::start(|_, n| match n {
        1 => (200, reply("SELECT * FROM users;")),
        _ => (200, reply("SELECT * FROM users LIMIT 20 OFFSET 0;")),
    });

    // Default config: history is off, so nothing is saved and no cid is reported.
    let cfg = stub_config(dir.path(), &stub.url);
    let out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "First prompt"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert!(v.get("conversation_id").is_none(), "got: {v}");
    assert!(!conv_file.exists(), "history must be off by default");
    assert!(!conv_dir.exists(), "history must be off by default");

    // --continue and --cid explain how to turn history on, with usage exit 2.
    for args in [
        vec!["gen", "--continue", "Follow-up"],
        vec!["gen", "--cid", "abc123", "Follow-up"],
    ] {
        let out = mercury(dir.path(), &cfg)
            .args(&args)
            .assert()
            .code(2)
            .get_output()
            .clone();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(stderr.contains("history = true"), "got: {stderr}");
    }
    assert!(!conv_file.exists());
    assert!(!conv_dir.exists());

    // History on, but --no-log or MERCURY_NO_LOG=1: still nothing saved.
    let cfg = stub_config_with_history(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["--no-log", "gen", "Second prompt"])
        .assert()
        .success();
    mercury(dir.path(), &cfg)
        .env("MERCURY_NO_LOG", "1")
        .args(["gen", "Third prompt"])
        .assert()
        .success();
    assert!(!conv_file.exists(), "--no-log must not save history");
    assert!(!conv_dir.exists(), "--no-log must not save history");
}

#[test]
fn gen_continue_replays_history_when_enabled() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| match n {
        1 => (200, reply("SELECT * FROM users;")),
        _ => (200, reply("SELECT * FROM users LIMIT 20 OFFSET 0;")),
    });
    let cfg = stub_config_with_history(dir.path(), &stub.url);

    let first = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "First prompt"])
        .assert()
        .success()
        .get_output()
        .clone();
    let first_json: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first_json["ok"], true);
    assert_eq!(first_json["output"], "SELECT * FROM users;");
    let cid = first_json["conversation_id"]
        .as_str()
        .expect("expected conversation_id in GenJsonOutput")
        .to_string();
    assert!(!cid.is_empty());
    let first_stderr = String::from_utf8(first.stderr).unwrap();
    assert!(
        first_stderr.contains(&format!("cid {cid}")),
        "expected cid in stderr stats, got: {first_stderr}"
    );
    let conv_dir = dir.path().join(".mercury-test-conversations");
    assert!(conv_dir.is_dir());
    assert!(conv_dir.join(format!("{cid}.jsonl")).is_file());
    assert!(conv_dir.join("index.json").is_file());

    // Reading history works under --no-log; only saving is skipped.
    let second = mercury(dir.path(), &cfg)
        .args(["--no-log", "gen", "--continue", "Follow-up"])
        .assert()
        .success()
        .get_output()
        .clone();
    let second_stdout = String::from_utf8(second.stdout).unwrap();
    assert!(second_stdout.contains("LIMIT 20 OFFSET 0"));

    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(
        reqs[0]["messages"],
        json!([
            {"role": "user", "content": "First prompt"}
        ])
    );
    assert_eq!(
        reqs[1]["messages"],
        json!([
            {"role": "user", "content": "First prompt"},
            {"role": "assistant", "content": "SELECT * FROM users;"},
            {"role": "user", "content": "Follow-up"}
        ])
    );
}

#[test]
fn gen_cid_and_conversation_alias_replay_specific_thread_in_non_stream_and_stream_modes() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, n| {
        if req["stream"] == json!(true) {
            (
                200,
                json!({
                    "__sse": [
                        json!({"model": "stub-dllm", "choices": [{"delta": {"content": "streamed "}}]}),
                        json!({"model": "stub-dllm", "choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}})
                    ]
                }),
            )
        } else {
            (200, reply(&format!("reply-{n}")))
        }
    });
    let cfg = stub_config_with_history(dir.path(), &stub.url);

    // Create thread A
    let out_a = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "Thread A turn 1"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cid_a = serde_json::from_slice::<Value>(&out_a.stdout).unwrap()["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Create thread B (now the latest thread)
    let out_b = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "Thread B turn 1"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cid_b = serde_json::from_slice::<Value>(&out_b.stdout).unwrap()["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(cid_a, cid_b);

    // Resume thread A explicitly via --cid (non-streaming)
    mercury(dir.path(), &cfg)
        .args(["gen", "--cid", &cid_a, "Thread A turn 2"])
        .assert()
        .success();

    // Resume thread A again via --conversation alias in --stream mode
    let stream_out = mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--conversation",
            &cid_a,
            "--stream",
            "Thread A turn 3",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(stream_out.stdout).unwrap().trim(),
        "streamed answer"
    );

    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 4);
    assert_eq!(
        reqs[2]["messages"],
        json!([
            {"role": "user", "content": "Thread A turn 1"},
            {"role": "assistant", "content": "reply-1"},
            {"role": "user", "content": "Thread A turn 2"}
        ])
    );
    assert_eq!(
        reqs[3]["messages"],
        json!([
            {"role": "user", "content": "Thread A turn 1"},
            {"role": "assistant", "content": "reply-1"},
            {"role": "user", "content": "Thread A turn 2"},
            {"role": "assistant", "content": "reply-3"},
            {"role": "user", "content": "Thread A turn 3"}
        ])
    );
}

#[test]
fn gen_continue_dry_run_previews_history_without_modifying_store() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("Initial answer")));
    let cfg = stub_config_with_history(dir.path(), &stub.url);
    let conv_dir = dir.path().join(".mercury-test-conversations");

    let first = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "Start question"])
        .assert()
        .success()
        .get_output()
        .clone();
    let cid = serde_json::from_slice::<Value>(&first.stdout).unwrap()["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    let thread_file = conv_dir.join(format!("{cid}.jsonl"));
    let index_file = conv_dir.join("index.json");
    let before_thread = std::fs::read_to_string(&thread_file).unwrap();
    let before_index = std::fs::read_to_string(&index_file).unwrap();

    let preview_out = mercury(dir.path(), &cfg)
        .args([
            "--dry-run",
            "--json",
            "gen",
            "--continue",
            "Check follow-up",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let preview: Value = serde_json::from_slice(&preview_out.stdout).unwrap();
    assert_eq!(preview["ok"], true);
    assert_eq!(preview["dry_run"], true);
    assert_eq!(
        preview["messages"],
        json!([
            {"role": "user", "content": "Start question"},
            {"role": "assistant", "content": "Initial answer"},
            {"role": "user", "content": "Check follow-up"}
        ])
    );
    assert_eq!(stub.count(), 1, "dry-run must not call the provider");
    assert_eq!(
        std::fs::read_to_string(&thread_file).unwrap(),
        before_thread,
        "dry-run must not modify conversation thread file"
    );
    assert_eq!(
        std::fs::read_to_string(&index_file).unwrap(),
        before_index,
        "dry-run must not modify conversation index"
    );
}

#[test]
fn gen_conversation_usage_errors_and_skip_saving_on_truncated_or_empty() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        if prompt.contains("truncate") {
            (
                200,
                json!({
                    "model": "stub-dllm",
                    "choices": [{ "message": { "role": "assistant", "content": "partial..." }, "finish_reason": "length" }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 10 }
                }),
            )
        } else {
            (200, reply("   "))
        }
    });
    let cfg = stub_config_with_history(dir.path(), &stub.url);
    let conv_file = dir.path().join(".mercury-test-conversations.jsonl");
    let conv_dir = dir.path().join(".mercury-test-conversations");

    // --continue with no saved conversations -> exit code 2
    let no_saved = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "--continue", "Follow-up"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let no_saved_json: Value = serde_json::from_slice(&no_saved.stdout).unwrap();
    assert_eq!(no_saved_json["ok"], false);
    assert_eq!(no_saved_json["error_code"], "usage_error");

    // --cid with unknown ID -> exit code 2
    mercury(dir.path(), &cfg)
        .args(["gen", "--cid", "doesnotexist", "Follow-up"])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("unknown conversation id"));

    // --continue + --cid combined -> exit code 2
    mercury(dir.path(), &cfg)
        .args(["gen", "--continue", "--cid", "abc", "Follow-up"])
        .assert()
        .code(2);

    // Truncated response -> exit code 4, no conversation saved, conversation_id omitted
    let trunc = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "please truncate"])
        .assert()
        .code(4)
        .get_output()
        .clone();
    let trunc_json: Value = serde_json::from_slice(&trunc.stdout).unwrap();
    assert_eq!(trunc_json["ok"], false);
    assert!(trunc_json.get("conversation_id").is_none());
    assert!(!conv_file.exists());
    assert!(!conv_dir.exists());

    // Empty response -> exit code 0, no conversation saved, conversation_id omitted
    let empty = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "empty please"])
        .assert()
        .success()
        .get_output()
        .clone();
    let empty_json: Value = serde_json::from_slice(&empty.stdout).unwrap();
    assert_eq!(empty_json["ok"], true);
    assert!(empty_json.get("conversation_id").is_none());
    assert!(!conv_file.exists());
    assert!(!conv_dir.exists());
}

#[test]
fn gen_conversation_store_redacts_api_keys_and_enforces_private_permissions() {
    let dir = tempfile::tempdir().unwrap();
    let secret = "sk-test-secret-key-987654321";
    let stub = Stub::start(|_, _| (200, reply("Echoed sk-test-secret-key-987654321 back")));
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"history = true
default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-dllm"
api_key_env = "TEST_STUB_API_KEY"
"#,
            stub.url
        ),
    );
    let conv_dir = dir.path().join(".mercury-test-conversations");

    let out = mercury(dir.path(), &cfg)
        .env("TEST_STUB_API_KEY", secret)
        .args([
            "--json",
            "gen",
            "Prompt containing sk-test-secret-key-987654321",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let cid = serde_json::from_slice::<Value>(&out.stdout).unwrap()["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    let conv_file = conv_dir.join(format!("{cid}.jsonl"));

    let raw = std::fs::read_to_string(&conv_file).unwrap();
    assert!(
        !raw.contains(secret),
        "conversation file must not persist raw configured API keys: {raw}"
    );
    assert!(raw.contains("[REDACTED]"));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&conv_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        let file_mode = std::fs::metadata(&conv_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600);
        let index_mode = std::fs::metadata(conv_dir.join("index.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(index_mode, 0o600);
        let lock_mode = std::fs::metadata(conv_dir.join(".lock"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(lock_mode, 0o600);
    }
}

struct ContextStub {
    base_url: String,
    paths: Arc<Mutex<Vec<String>>>,
}

impl ContextStub {
    fn start(
        handler: impl Fn(&str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let paths = Arc::new(Mutex::new(Vec::new()));
        let recorded = paths.clone();
        let handler = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let recorded = recorded.clone();
                let handler = handler.clone();
                thread::spawn(move || {
                    let mut stream = stream;
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        return;
                    }
                    let path = req_line
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .to_string();
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                    }
                    recorded.lock().unwrap().push(path.clone());
                    let (status, headers, body) = handler(&path);
                    let mut head = format!("HTTP/1.1 {status} OK\r\n");
                    for (k, v) in headers {
                        head.push_str(&format!("{k}: {v}\r\n"));
                    }
                    head.push_str(&format!(
                        "Content-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    ));
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                });
            }
        });
        Self { base_url, paths }
    }
}

#[test]
fn context_url_fetch_across_gen_edit_fill_batch_with_order_dedup_and_html() {
    let dir = tempfile::tempdir().unwrap();
    let llm = Stub::start(|req, _| {
        let prompt = req.to_string();
        if prompt.contains("MERCURY:FILL") {
            (200, reply("```rust\n    42\n```"))
        } else if prompt.contains("edit target") {
            (200, reply("```rust\nfn edited() {}\n```"))
        } else {
            (200, reply("ok"))
        }
    });
    let cfg = stub_config(dir.path(), &llm.url);

    let ctx_stub = ContextStub::start(|path| {
        match path {
        "/spec.md" => (
            200,
            vec![("Content-Type".into(), "text/markdown; charset=utf-8".into())],
            b"REMOTE_SPEC_MARKER".to_vec(),
        ),
        "/docs.html" => (
            200,
            vec![("Content-Type".into(), "text/html; charset=utf-8".into())],
            b"<html><head><style>.hide{display:none}</style><script>evil()</script></head><body><h1>HTML_DOC_HEADING</h1><p>Keep &amp; clean</p></body></html>".to_vec(),
        ),
        "/redir" => (
            302,
            vec![("Location".into(), "/spec.md".into())],
            Vec::new(),
        ),
        _ => (404, vec![("Content-Type".into(), "text/plain".into())], b"not found".to_vec()),
    }
    });

    let local_a = dir.path().join("a.txt");
    let local_b = dir.path().join("b.txt");
    std::fs::write(&local_a, "LOCAL_A_MARKER").unwrap();
    std::fs::write(&local_b, "LOCAL_B_MARKER").unwrap();

    let spec_url = format!("{}/spec.md", ctx_stub.base_url);
    let html_url = format!("{}/docs.html", ctx_stub.base_url);
    let redir_url = format!("{}/redir", ctx_stub.base_url);

    // 1. `mercury gen` with mixed local + URL + duplicate URL + HTML URL preserves order and deduplicates.
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args([
            "gen",
            "-c",
            local_a.to_str().unwrap(),
            "-c",
            &spec_url,
            "-c",
            local_b.to_str().unwrap(),
            "-c",
            &spec_url,
            "-c",
            &html_url,
            "summarize",
        ])
        .assert()
        .success();

    let gen_prompt = llm.requests.lock().unwrap()[0].to_string();
    let idx_a = gen_prompt
        .find("LOCAL_A_MARKER")
        .expect("local A in prompt");
    let idx_spec = gen_prompt
        .find("REMOTE_SPEC_MARKER")
        .expect("spec URL in prompt");
    let idx_b = gen_prompt
        .find("LOCAL_B_MARKER")
        .expect("local B in prompt");
    let idx_html = gen_prompt
        .find("HTML_DOC_HEADING")
        .expect("HTML URL in prompt");
    assert!(
        idx_a < idx_spec && idx_spec < idx_b && idx_b < idx_html,
        "argument order must be preserved"
    );
    assert!(
        gen_prompt.contains("Keep & clean"),
        "HTML entities decoded: {gen_prompt}"
    );
    assert!(!gen_prompt.contains("evil()"), "script must be stripped");
    assert!(
        !gen_prompt.contains("display:none"),
        "style must be stripped"
    );
    assert!(!gen_prompt.contains("<h1>"), "HTML tags must be stripped");
    let spec_hits = ctx_stub
        .paths
        .lock()
        .unwrap()
        .iter()
        .filter(|p| p.as_str() == "/spec.md")
        .count();
    assert_eq!(spec_hits, 1, "duplicate URL must be fetched only once");

    // 2. `mercury edit` with redirected URL context
    let edit_file = dir.path().join("edit.rs");
    std::fs::write(&edit_file, "fn original() {} // edit target\n").unwrap();
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args([
            "edit",
            edit_file.to_str().unwrap(),
            "-i",
            "update",
            "-c",
            &redir_url,
        ])
        .assert()
        .success();
    assert!(llm.requests.lock().unwrap()[1]
        .to_string()
        .contains("REMOTE_SPEC_MARKER"));

    // 3. `mercury fill` with URL context
    let fill_file = dir.path().join("fill.rs");
    std::fs::write(
        &fill_file,
        "fn answer() -> i32 {\n    // MERCURY:FILL return 42\n}\n",
    )
    .unwrap();
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args(["fill", fill_file.to_str().unwrap(), "-c", &spec_url])
        .assert()
        .success();
    assert!(llm.requests.lock().unwrap()[2]
        .to_string()
        .contains("REMOTE_SPEC_MARKER"));

    // 4. `mercury batch` with URL context in both `gen` and `edit` jobs
    let jobs_file = dir.path().join("jobs.jsonl");
    std::fs::write(
        &jobs_file,
        format!(
            "{}\n{}\n",
            json!({"id": "g1", "op": "gen", "prompt": "hi", "context": [&spec_url]}),
            json!({"id": "e1", "op": "edit", "file": edit_file.to_str().unwrap(), "instruction": "update", "context": [&html_url]}),
        ),
    )
    .unwrap();
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args(["batch", jobs_file.to_str().unwrap()])
        .assert()
        .success();
    let all_prompts = llm.requests.lock().unwrap()[3..]
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(all_prompts.contains("REMOTE_SPEC_MARKER"));
    assert!(all_prompts.contains("HTML_DOC_HEADING"));
}

#[test]
fn context_url_guards_enforce_size_binary_http_error_redirects_timeout_and_ssrf() {
    let dir = tempfile::tempdir().unwrap();
    let llm = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &llm.url);

    let ctx_stub = ContextStub::start(|path| match path {
        "/big" => (
            200,
            vec![("Content-Type".into(), "text/plain".into())],
            vec![b'a'; 512 * 1024 + 1],
        ),
        "/bin-mime" => (
            200,
            vec![("Content-Type".into(), "application/octet-stream".into())],
            b"hello".to_vec(),
        ),
        "/bin-nul" => (
            200,
            vec![("Content-Type".into(), "text/plain".into())],
            b"abc\0def".to_vec(),
        ),
        "/bad-utf8" => (
            200,
            vec![("Content-Type".into(), "text/plain".into())],
            vec![0xff, 0xfe, 0xfd],
        ),
        "/missing" => (
            404,
            vec![("Content-Type".into(), "text/plain".into())],
            b"nope".to_vec(),
        ),
        "/loop" => (302, vec![("Location".into(), "/loop".into())], Vec::new()),
        "/slow" => {
            thread::sleep(Duration::from_millis(600));
            (
                200,
                vec![("Content-Type".into(), "text/plain".into())],
                b"late".to_vec(),
            )
        }
        "/ssrf-redir" => (
            302,
            vec![(
                "Location".into(),
                "http://169.254.169.254/latest/meta-data/".into(),
            )],
            Vec::new(),
        ),
        _ => (
            200,
            vec![("Content-Type".into(), "text/plain".into())],
            b"ok".to_vec(),
        ),
    });

    // Oversized (> 512 KiB)
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args(["gen", "-c", &format!("{}/big", ctx_stub.base_url), "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("512 KiB"));

    // Binary content-type
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args([
            "gen",
            "-c",
            &format!("{}/bin-mime", ctx_stub.base_url),
            "hi",
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("unsupported content-type"));

    // NUL byte binary payload
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args(["gen", "-c", &format!("{}/bin-nul", ctx_stub.base_url), "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("binary payload"));

    // Non-UTF-8 payload
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args([
            "gen",
            "-c",
            &format!("{}/bad-utf8", ctx_stub.base_url),
            "hi",
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("non-UTF-8"));

    // HTTP 404
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args(["gen", "-c", &format!("{}/missing", ctx_stub.base_url), "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("HTTP 404"));

    // Redirect cap (> 5 redirects)
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args(["gen", "-c", &format!("{}/loop", ctx_stub.base_url), "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("redirects"));

    // Timeout
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .env("MERCURY_TEST_CONTEXT_URL_TIMEOUT_MS", "150")
        .args(["gen", "-c", &format!("{}/slow", ctx_stub.base_url), "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("timed out"));

    // SSRF direct loopback blocked by default (NO loopback override)
    mercury(dir.path(), &cfg)
        .args(["gen", "-c", &format!("{}/ok", ctx_stub.base_url), "hi"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("SSRF guard"));

    // SSRF direct link-local & private blocked
    for blocked in ["http://169.254.169.254/meta", "http://10.0.0.1/internal"] {
        mercury(dir.path(), &cfg)
            .args(["gen", "-c", blocked, "hi"])
            .assert()
            .code(1)
            .stderr(predicates::str::contains("SSRF guard"));
    }

    // SSRF redirect to link-local blocked even when loopback override is enabled for stub server
    mercury(dir.path(), &cfg)
        .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
        .args([
            "gen",
            "-c",
            &format!("{}/ssrf-redir", ctx_stub.base_url),
            "hi",
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("SSRF guard"));
}

#[test]
fn mcp_rejects_remote_context_urls_by_default() {
    let dir = tempfile::tempdir().unwrap();
    let llm = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &llm.url);
    let target = dir.path().join("t.rs");
    std::fs::write(&target, "fn t() {}\n").unwrap();

    let call_mcp = |req: Value| -> Value {
        let out = mercury(dir.path(), &cfg)
            .env("MERCURY_TEST_ALLOW_LOOPBACK_CONTEXT", "1")
            .arg("mcp")
            .write_stdin(format!("{req}\n"))
            .assert()
            .success()
            .get_output()
            .clone();
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap()
    };

    // mercury_generate rejects remote URL in context_files
    let gen_resp = call_mcp(json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {
            "name": "mercury_generate",
            "arguments": {
                "prompt": "hi",
                "context_files": ["https://example.com/spec.md"]
            }
        }
    }));
    assert_eq!(gen_resp["error"]["code"], -32602, "{gen_resp}");
    assert!(gen_resp["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("disabled by policy"));

    // mercury_edit rejects remote URL in context_files
    let edit_resp = call_mcp(json!({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {
            "name": "mercury_edit",
            "arguments": {
                "files": [target.to_str().unwrap()],
                "instruction": "noop",
                "context_files": ["https://example.com/spec.md"]
            }
        }
    }));
    assert_eq!(edit_resp["error"]["code"], -32602, "{edit_resp}");
    assert!(edit_resp["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("disabled by policy"));

    // mercury_batch rejects remote URL in gen job
    let batch_resp = call_mcp(json!({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {
            "name": "mercury_batch",
            "arguments": {
                "jobs": [{"op": "gen", "prompt": "hi", "context_files": ["https://example.com/spec.md"]}]
            }
        }
    }));
    assert_eq!(batch_resp["error"]["code"], -32602, "{batch_resp}");
    assert!(batch_resp["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("disabled by policy"));
}

#[test]
fn gen_conversation_store_redacts_custom_and_bearer_header_secrets() {
    let dir = tempfile::tempdir().unwrap();
    let api_key = "sk-test-api-key-111122223333";
    let gw_secret = "gw-custom-secret-444455556666";
    let bearer_tok = "proxy-bearer-tok-777788889999";
    let stub = Stub::start(move |_, _| {
        (
            200,
            reply(&format!(
                "Assistant echoed {api_key}, {gw_secret}, and {bearer_tok}"
            )),
        )
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"history = true
default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-dllm"
api_key_env = "TEST_STUB_API_KEY"
[providers.stub.headers]
X-Gateway-Token = "{gw_secret}"
X-Proxy-Authorization = "Bearer {bearer_tok}"
"#,
            stub.url
        ),
    );
    let conv_dir = dir.path().join(".mercury-test-conversations");

    let out = mercury(dir.path(), &cfg)
        .env("TEST_STUB_API_KEY", api_key)
        .args([
            "--json",
            "gen",
            "--system",
            &format!("System with {gw_secret} and Bearer {bearer_tok}"),
            &format!("User with {gw_secret} and {bearer_tok} and {api_key}"),
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let cid = serde_json::from_slice::<Value>(&out.stdout).unwrap()["conversation_id"]
        .as_str()
        .unwrap()
        .to_string();
    let conv_file = conv_dir.join(format!("{cid}.jsonl"));

    let raw = std::fs::read_to_string(&conv_file).unwrap();
    for secret in [api_key, gw_secret, bearer_tok] {
        assert!(
            !raw.contains(secret),
            "conversation file must not persist secret {secret}: {raw}"
        );
    }
    let entry: Value = serde_json::from_str(raw.trim()).unwrap();
    for field in ["system", "user", "assistant"] {
        let text = entry[field].as_str().unwrap_or_default();
        assert!(
            text.contains("[REDACTED]"),
            "{field} field should contain [REDACTED]: {text}"
        );
        for secret in [api_key, gw_secret, bearer_tok] {
            assert!(
                !text.contains(secret),
                "{field} field leaked secret {secret}: {text}"
            );
        }
    }
}

#[test]
fn gen_parallel_processes_preserve_all_turns_and_cid_lookups() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|body, _| {
        let user_msg = body["messages"]
            .as_array()
            .and_then(|arr| arr.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("ok");
        (200, reply(&format!("reply-for-{user_msg}")))
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"history = true
default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );
    let conv_dir = dir.path().join(".mercury-test-conversations");
    let worker_count = 12usize;

    let mut handles = Vec::with_capacity(worker_count);
    for i in 0..worker_count {
        let work_dir = dir.path().to_path_buf();
        let cfg_path = cfg.clone();
        handles.push(std::thread::spawn(move || {
            let out = mercury(&work_dir, &cfg_path)
                .args(["--json", "gen", &format!("worker-prompt-{i}")])
                .assert()
                .success()
                .get_output()
                .clone();
            let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
            parsed["conversation_id"]
                .as_str()
                .expect("conversation_id present")
                .to_string()
        }));
    }

    let cids: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(cids.len(), worker_count);

    let index_raw = std::fs::read_to_string(conv_dir.join("index.json")).unwrap();
    let index: Value = serde_json::from_str(&index_raw).unwrap();
    let order = index["order"]
        .as_array()
        .expect("order array in index.json");
    assert_eq!(
        order.len(),
        worker_count,
        "all {worker_count} parallel turns must persist in index.json: {index_raw}"
    );
    for cid in &cids {
        assert!(
            order.iter().any(|v| v.as_str() == Some(cid.as_str())),
            "index.json missing conversation id {cid}: {index_raw}"
        );
        let conv_file = conv_dir.join(format!("{cid}.jsonl"));
        let raw = std::fs::read_to_string(&conv_file).unwrap();
        assert_eq!(raw.lines().filter(|l| !l.trim().is_empty()).count(), 1);
    }

    // Every returned conversation_id must resolve cleanly in a follow-up --cid call.
    for cid in &cids {
        let out = mercury(dir.path(), &cfg)
            .args(["--json", "gen", "--cid", cid, "follow-up"])
            .assert()
            .success()
            .get_output()
            .clone();
        let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["conversation_id"], cid.as_str());
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&conv_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        let index_mode = std::fs::metadata(conv_dir.join("index.json"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(index_mode, 0o600);
        let lock_mode = std::fs::metadata(conv_dir.join(".lock"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(lock_mode, 0o600);
        for cid in &cids {
            let file_mode = std::fs::metadata(conv_dir.join(format!("{cid}.jsonl")))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600);
        }
    }
}

#[test]
fn config_show_displays_history_and_cache_in_text_and_json_with_env_overrides() {
    let root = tempfile::tempdir().unwrap();
    let global_path = root.path().join("global.toml");
    let project_dir = root.path().join("project");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project_path = project_dir.join(".mercury.toml");
    let cache_dir = root.path().join("custom-cache");
    let env_cache_dir = root.path().join("env-cache");

    std::fs::write(
        &global_path,
        r#"
history = true

[cache]
enabled = false
ttl_secs = 7200
"#,
    )
    .unwrap();
    std::fs::write(
        &project_path,
        format!(
            "[cache]\nenabled = true\ndir = {:?}\n",
            cache_dir.display().to_string()
        ),
    )
    .unwrap();

    let run = |args: &[&str], env_cache: Option<&str>, env_dir: Option<&Path>| {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
        cmd.current_dir(&project_dir)
            .env("MERCURY_CONFIG", &global_path)
            .env_remove("MERCURY_CACHE")
            .env_remove("MERCURY_CACHE_DIR")
            .args(args);
        if let Some(v) = env_cache {
            cmd.env("MERCURY_CACHE", v);
        }
        if let Some(d) = env_dir {
            cmd.env("MERCURY_CACHE_DIR", d);
        }
        cmd.assert().success().get_output().clone()
    };

    let plain = String::from_utf8(run(&["config", "show"], None, None).stdout).unwrap();
    assert!(plain.contains("history:       true  [global]"), "{plain}");
    assert!(plain.contains("\ncache:\n"), "{plain}");
    assert!(plain.contains("  enabled:     true  [project]"), "{plain}");
    assert!(
        plain.contains(&format!(
            "  dir:         {}  [project]",
            cache_dir.display()
        )),
        "{plain}"
    );
    assert!(plain.contains("  ttl_secs:    7200  [global]"), "{plain}");

    let json_out = run(&["config", "show", "--json"], None, None);
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["history"], true);
    assert_eq!(v["setting_sources"]["history"], "global");
    assert_eq!(v["cache"]["enabled"], true);
    assert_eq!(v["cache"]["dir"], cache_dir.display().to_string());
    assert_eq!(v["cache"]["ttl_secs"], 7200);
    assert_eq!(v["cache"]["field_sources"]["enabled"], "project");
    assert_eq!(v["cache"]["field_sources"]["dir"], "project");
    assert_eq!(v["cache"]["field_sources"]["ttl_secs"], "global");

    // Env overrides win and are attributed to `env`.
    let env_json = run(
        &["config", "show", "--json"],
        Some("0"),
        Some(&env_cache_dir),
    );
    let ev: Value = serde_json::from_slice(&env_json.stdout).unwrap();
    assert_eq!(ev["cache"]["enabled"], false);
    assert_eq!(ev["cache"]["dir"], env_cache_dir.display().to_string());
    assert_eq!(ev["cache"]["field_sources"]["enabled"], "env");
    assert_eq!(ev["cache"]["field_sources"]["dir"], "env");
}

#[test]
fn config_get_returns_values_sources_json_redacts_urls_and_rejects_unknown() {
    let root = tempfile::tempdir().unwrap();
    let cfg_path = root.path().join("config.toml");
    std::fs::write(
        &cfg_path,
        r#"
history = true
max_cost_usd = 1.25

[cache]
enabled = true
ttl_secs = 600

[providers.custom]
base_url = "https://alice:topsecret@127.0.0.1:9999/v1?api_key=querysecret"
model = "custom-model"
timeout_secs = 45
"#,
    )
    .unwrap();

    // Text mode prints effective value and source layer.
    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "config",
            "get",
            "cache.enabled",
        ])
        .env_remove("MERCURY_CACHE")
        .assert()
        .success()
        .get_output()
        .clone();
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(text.trim(), "true  [explicit]");

    // JSON mode emits structured value and source.
    let json_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "--json",
            "config",
            "get",
            "max_cost_usd",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["key"], "max_cost_usd");
    assert_eq!(v["value"], 1.25);
    assert_eq!(v["source"], "explicit");

    // Provider base_url is redacted.
    let url_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "--json",
            "config",
            "get",
            "providers.custom.base_url",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let uv: Value = serde_json::from_slice(&url_out.stdout).unwrap();
    let redacted = uv["value"].as_str().unwrap();
    assert!(!redacted.contains("topsecret"), "{redacted}");
    assert!(!redacted.contains("querysecret"), "{redacted}");
    assert!(redacted.contains("[REDACTED]"), "{redacted}");

    // Unknown key exits 2 with JSON error envelope.
    let bad = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "--json",
            "config",
            "get",
            "does_not_exist",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let bv: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(bv["ok"], false);
    assert!(bv["error"].as_str().unwrap().contains("unknown config key"));
}

#[test]
fn config_set_and_unset_preserve_comments_create_dirs_respect_scopes_and_reject_invalid() {
    let root = tempfile::tempdir().unwrap();
    let global_path = root.path().join("nested").join("dir").join("global.toml");
    let project_dir = {
        let dir = root.path().join("workspace");
        std::fs::create_dir_all(&dir).unwrap();
        // On macOS (/var -> /private/var) or any symlinked TMPDIR, the child
        // process's std::env::current_dir() returns the canonical path. Avoid
        // canonicalize on Windows, where it adds a `\\?\` verbatim prefix that
        // std::env::current_dir() does not emit.
        #[cfg(unix)]
        {
            std::fs::canonicalize(&dir).unwrap()
        }
        #[cfg(not(unix))]
        {
            dir
        }
    };
    let project_path = project_dir.join(".mercury.toml");

    // `config set` creates missing parent directories for default global (MERCURY_CONFIG) target.
    let out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["config", "set", "cache.enabled", "true"])
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("cache.enabled = true"), "{stdout}");
    assert!(
        stdout.contains(&global_path.display().to_string()),
        "{stdout}"
    );
    assert!(global_path.is_file());

    // Pre-populate project config with comments and update it with `--project --json`.
    let commented = "# Project settings\nconcurrency = 4 # keep low\n";
    std::fs::write(&project_path, commented).unwrap();
    let set_json = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["--json", "config", "set", "--project", "history", "true"])
        .assert()
        .success()
        .get_output()
        .clone();
    let sv: Value = serde_json::from_slice(&set_json.stdout).unwrap();
    assert_eq!(sv["ok"], true);
    assert_eq!(sv["key"], "history");
    assert_eq!(sv["value"], true);
    assert_eq!(sv["path"], project_path.display().to_string());
    assert_eq!(sv["changed"], true);

    let after_set = std::fs::read_to_string(&project_path).unwrap();
    assert!(after_set.contains("# Project settings"), "{after_set}");
    assert!(after_set.contains("# keep low"), "{after_set}");
    assert!(after_set.contains("history = true"), "{after_set}");

    // Invalid key or invalid typed value exits 2 and leaves the file untouched.
    for bad_args in [
        &["config", "set", "--project", "bogus_key", "true"][..],
        &["config", "set", "--project", "concurrency", "0"][..],
        &["config", "set", "--project", "max_cost_usd", "-5"][..],
        &[
            "config",
            "set",
            "--project",
            "providers.zenmux.api_key",
            "sk-secret",
        ][..],
        &["config", "set", "--global", "--project", "history", "false"][..],
    ] {
        assert_cmd::cargo::cargo_bin_cmd!("mercury")
            .current_dir(&project_dir)
            .env("MERCURY_CONFIG", &global_path)
            .args(bad_args)
            .assert()
            .code(2);
    }
    assert_eq!(std::fs::read_to_string(&project_path).unwrap(), after_set);

    // `config unset --project --json` removes the key; unsetting a missing key is an idempotent no-op.
    let unset_json = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["--json", "config", "unset", "--project", "history"])
        .assert()
        .success()
        .get_output()
        .clone();
    let uv: Value = serde_json::from_slice(&unset_json.stdout).unwrap();
    assert_eq!(uv["ok"], true);
    assert_eq!(uv["key"], "history");
    assert_eq!(uv["changed"], true);
    assert!(!std::fs::read_to_string(&project_path)
        .unwrap()
        .contains("history"));

    let unset_again = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["--json", "config", "unset", "--project", "history"])
        .assert()
        .success()
        .get_output()
        .clone();
    let uv2: Value = serde_json::from_slice(&unset_again.stdout).unwrap();
    assert_eq!(uv2["ok"], true);
    assert_eq!(uv2["changed"], false);

    // `config unset` on `[cache]` cleans up the empty `[cache]` table in global config.
    assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .args(["config", "unset", "cache.enabled"])
        .assert()
        .success();
    let global_after = std::fs::read_to_string(&global_path).unwrap();
    assert!(!global_after.contains("[cache]"), "{global_after}");
}

#[test]
fn model_aliases_resolve_across_gen_batch_doctor_models_and_bench() {
    let dir = tempfile::tempdir().unwrap();
    let zenmux_stub = Stub::start_concurrent(|req, _| {
        if req.is_null() {
            // GET /models
            return (
                200,
                json!({
                    "data": [
                        { "id": "inclusionai/llada2.1-flash" },
                        { "id": "other-model" }
                    ]
                }),
            );
        }
        let user_msg = req["messages"]
            .as_array()
            .and_then(|m| m.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        if user_msg.contains("sum_pair") {
            return (
                200,
                reply("pub fn sum_pair(a: i32, b: i32) -> i32 { a + b }\n"),
            );
        }
        (200, reply("zenmux-ok"))
    });
    let openrouter_stub = Stub::start_concurrent(|req, _| {
        if req.is_null() {
            return (
                200,
                json!({
                    "data": [
                        { "id": "inclusionai/llada2.1-flash" },
                        { "id": "deepseek/deepseek-v4-flash" }
                    ]
                }),
            );
        }
        (200, reply("openrouter-ok"))
    });

    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "openrouter"
fallback = ["openrouter", "zenmux"]

[aliases]
custom = "openrouter:my-org/custom-model"

[providers.zenmux]
base_url = "{}"
api_key_env = ""

[providers.openrouter]
base_url = "{}"
api_key_env = ""
"#,
            zenmux_stub.url, openrouter_stub.url
        ),
    );

    // 1. `mercury gen --model flash` resolves to zenmux + inclusionai/llada2.1-flash.
    let gen_out = mercury(dir.path(), &cfg)
        .args(["gen", "--model", "flash", "hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(gen_out.stdout).unwrap().trim(),
        "zenmux-ok"
    );
    assert_eq!(zenmux_stub.last()["model"], "inclusionai/llada2.1-flash");

    // 2. `mercury gen --provider openrouter --model flash` keeps openrouter and expands model.
    let override_out = mercury(dir.path(), &cfg)
        .args(["gen", "--provider", "openrouter", "--model", "flash", "hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert_eq!(
        String::from_utf8(override_out.stdout).unwrap().trim(),
        "openrouter-ok"
    );
    assert_eq!(
        openrouter_stub.last()["model"],
        "inclusionai/llada2.1-flash"
    );

    // 3. `mercury batch` inherits MERCURY_MODEL alias via Ctx::client_with_source.
    let batch_file = dir.path().join("jobs.jsonl");
    std::fs::write(&batch_file, "{\"op\":\"gen\",\"prompt\":\"hello\"}\n").unwrap();
    let batch_out = mercury(dir.path(), &cfg)
        .env("MERCURY_MODEL", "custom")
        .args(["--json", "batch", batch_file.to_str().unwrap()])
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_json: Value = serde_json::from_slice(&batch_out.stdout).unwrap();
    assert_eq!(batch_json["ok"], true);
    assert_eq!(openrouter_stub.last()["model"], "my-org/custom-model");

    // 4. `mercury doctor --model flash --json` targets zenmux with resolved model.
    let doc_out = mercury(dir.path(), &cfg)
        .args(["doctor", "--model", "flash", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let doc_json: Value = serde_json::from_slice(&doc_out.stdout).unwrap();
    assert_eq!(doc_json["ok"], true);
    let doc_providers = doc_json["providers"].as_array().unwrap();
    assert_eq!(doc_providers.len(), 1);
    assert_eq!(doc_providers[0]["name"], "zenmux");
    assert_eq!(doc_providers[0]["model"], "inclusionai/llada2.1-flash");

    // 5. `mercury models --model flash --json` targets zenmux with resolved configured_model.
    let models_out = mercury(dir.path(), &cfg)
        .args(["models", "--model", "flash", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let models_json: Value = serde_json::from_slice(&models_out.stdout).unwrap();
    assert_eq!(models_json["ok"], true);
    let model_providers = models_json["providers"].as_array().unwrap();
    assert_eq!(model_providers.len(), 1);
    assert_eq!(model_providers[0]["name"], "zenmux");
    assert_eq!(
        model_providers[0]["configured_model"],
        "inclusionai/llada2.1-flash"
    );
    assert_eq!(model_providers[0]["configured_model_available"], true);

    // 6. `mercury bench --model flash --json` targets zenmux with resolved model.
    let bench_out = mercury(dir.path(), &cfg)
        .args(["bench", "--model", "flash", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let bench_json: Value = serde_json::from_slice(&bench_out.stdout).unwrap();
    assert_eq!(bench_json["ok"], true);
    let bench_providers = bench_json["providers"].as_array().unwrap();
    assert_eq!(bench_providers.len(), 1);
    assert_eq!(bench_providers[0]["name"], "zenmux");
    assert_eq!(bench_providers[0]["model"], "inclusionai/llada2.1-flash");
}

#[test]
fn config_show_displays_merged_aliases_and_rejects_invalid_aliases_as_usage_error() {
    let root = tempfile::tempdir().unwrap();
    let global_path = root.path().join("global.toml");
    let project_dir = root.path().join("project");
    std::fs::create_dir_all(&project_dir).unwrap();
    let project_path = project_dir.join(".mercury.toml");

    std::fs::write(
        &global_path,
        r#"
[aliases]
fast = "openrouter:qwen/qwen3-coder"
mini = ""
"#,
    )
    .unwrap();
    std::fs::write(
        &project_path,
        r#"
[aliases]
review = "zenmux:inclusionai/llada2.1-flash"
"#,
    )
    .unwrap();

    let plain_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .env_remove("MERCURY_PROVIDER")
        .args(["config", "show"])
        .assert()
        .success()
        .get_output()
        .clone();
    let plain = String::from_utf8(plain_out.stdout).unwrap();
    assert!(plain.contains("aliases:"), "{plain}");
    assert!(
        plain.contains("deepseek     openrouter:deepseek/deepseek-v4-flash  [preset]"),
        "{plain}"
    );
    assert!(
        plain.contains("fast         openrouter:qwen/qwen3-coder  [global]"),
        "{plain}"
    );
    assert!(
        plain.contains("review       zenmux:inclusionai/llada2.1-flash  [project]"),
        "{plain}"
    );
    assert!(
        !plain.contains("  mini "),
        "unset alias should not appear:\n{plain}"
    );

    let json_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .env("MERCURY_CONFIG", &global_path)
        .env_remove("MERCURY_PROVIDER")
        .args(["config", "show", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], true);
    assert!(v["aliases"].get("mini").is_none());
    assert_eq!(v["aliases"]["flash"]["provider"], "zenmux");
    assert_eq!(v["aliases"]["flash"]["model"], "inclusionai/llada2.1-flash");
    assert_eq!(v["aliases"]["flash"]["source"], "preset");
    assert_eq!(v["aliases"]["fast"]["source"], "global");
    assert_eq!(v["aliases"]["review"]["source"], "project");

    // Unknown provider prefix in `[aliases]` fails with exit code 2 (usage error).
    let bad_cfg = root.path().join("bad.toml");
    std::fs::write(&bad_cfg, "[aliases]\nbroken = \"ghost:model-1\"\n").unwrap();
    let err_out = assert_cmd::cargo::cargo_bin_cmd!("mercury")
        .current_dir(&project_dir)
        .args([
            "--config",
            bad_cfg.to_str().unwrap(),
            "--json",
            "config",
            "show",
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let err_json: Value = serde_json::from_slice(&err_out.stdout).unwrap();
    assert_eq!(err_json["ok"], false);
    assert_eq!(err_json["error_code"], "usage_error");
    assert!(err_json["error"]
        .as_str()
        .unwrap()
        .contains("unknown provider `ghost`"));
}

#[test]
fn gen_lazily_migrates_legacy_monolithic_conversations_file() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("Migrated follow-up")));
    let cfg = stub_config_with_history(dir.path(), &stub.url);
    let legacy_file = dir.path().join(".mercury-test-conversations.jsonl");
    let conv_dir = dir.path().join(".mercury-test-conversations");

    let legacy_lines = [
        json!({
            "conversation_id": "legacy01",
            "timestamp": "2026-01-01T00:00:00Z",
            "provider": "stub",
            "model": "stub-dllm",
            "user": "Legacy Q1",
            "assistant": "Legacy A1"
        })
        .to_string(),
        json!({
            "conversation_id": "legacy02",
            "timestamp": "2026-01-01T00:01:00Z",
            "provider": "stub",
            "model": "stub-dllm",
            "user": "Other Q1",
            "assistant": "Other A1"
        })
        .to_string(),
    ];
    std::fs::write(&legacy_file, format!("{}\n", legacy_lines.join("\n"))).unwrap();

    mercury(dir.path(), &cfg)
        .args(["gen", "--continue", "Follow-up after upgrade"])
        .assert()
        .success();

    assert!(!legacy_file.exists(), "legacy file should be migrated away");
    assert!(conv_dir.join("legacy01.jsonl").is_file());
    assert!(conv_dir.join("legacy02.jsonl").is_file());
    assert!(conv_dir.join("index.json").is_file());

    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0]["messages"],
        json!([
            {"role": "user", "content": "Other Q1"},
            {"role": "assistant", "content": "Other A1"},
            {"role": "user", "content": "Follow-up after upgrade"}
        ])
    );
}

#[test]
fn chat_multiturn_streams_passes_history_attaches_context_once_and_exits_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let ctx_file = dir.path().join("notes.txt");
    std::fs::write(&ctx_file, "ctx-payload-unique\n").unwrap();

    let stub = Stub::start(|req, n| {
        if req["stream"] == json!(true) {
            (
                200,
                json!({
                    "__sse": [
                        json!({"model": "stub-dllm", "choices": [{"delta": {"content": format!("reply-{n} ")}}]}),
                        json!({"model": "stub-dllm", "choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 4}})
                    ]
                }),
            )
        } else {
            (200, reply(&format!("nonstream-{n}")))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Default streaming mode with --context and /exit.
    let out = mercury(dir.path(), &cfg)
        .args([
            "chat",
            "-c",
            ctx_file.to_str().unwrap(),
            "--system",
            "Be brief",
        ])
        .write_stdin("First question\nSecond question\n/exit\n")
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stdout.contains("reply-1 done"), "got stdout: {stdout}");
    assert!(stdout.contains("reply-2 done"), "got stdout: {stdout}");
    assert!(
        stderr.contains("out tok"),
        "expected stats on stderr: {stderr}"
    );

    {
        let reqs = stub.requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0]["stream"], json!(true));
        assert_eq!(reqs[1]["stream"], json!(true));
        assert_eq!(reqs[0]["messages"][0]["role"], "system");
        assert_eq!(reqs[0]["messages"][0]["content"], "Be brief");
        let first_user = reqs[0]["messages"][1]["content"].as_str().unwrap();
        assert!(first_user.contains("ctx-payload-unique"));
        assert!(first_user.contains("First question"));

        // Second turn carries history and does not duplicate context on the new user message.
        assert_eq!(reqs[1]["messages"].as_array().unwrap().len(), 4);
        assert_eq!(reqs[1]["messages"][1]["content"], first_user);
        assert_eq!(reqs[1]["messages"][2]["role"], "assistant");
        assert_eq!(reqs[1]["messages"][2]["content"], "reply-1 done");
        assert_eq!(reqs[1]["messages"][3]["role"], "user");
        assert_eq!(reqs[1]["messages"][3]["content"], "Second question");
    }

    // --no-stream + --quiet + /quit and EOF exit cleanly with code 0.
    let out_ns = mercury(dir.path(), &cfg)
        .args(["--quiet", "chat", "--no-stream"])
        .write_stdin("Third question\n/quit\n")
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(out_ns.stdout)
        .unwrap()
        .contains("nonstream-3"));
    assert!(
        !String::from_utf8(out_ns.stderr)
            .unwrap()
            .contains("out tok"),
        "--quiet should suppress per-turn stats"
    );

    // EOF exits cleanly with code 0.
    mercury(dir.path(), &cfg)
        .args(["chat", "--no-stream"])
        .write_stdin("Fourth question\n")
        .assert()
        .success();
}

/// Read every saved conversation turn from the per-conversation store that
/// sits beside `conv_file`, oldest conversation first, turns in file order.
fn stored_conversation_turns(conv_file: &Path) -> Vec<Value> {
    let dir = conv_file.with_extension("");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut convs: Vec<Vec<Value>> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .map(|p| {
            std::fs::read_to_string(p)
                .unwrap()
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).unwrap())
                .collect()
        })
        .collect();
    convs.sort_by(|a: &Vec<Value>, b: &Vec<Value>| {
        let ts = |c: &Vec<Value>| {
            c.first()
                .and_then(|t| t["timestamp"].as_str())
                .unwrap_or("")
                .to_string()
        };
        ts(a).cmp(&ts(b))
    });
    convs.into_iter().flatten().collect()
}

#[test]
fn chat_multiline_slash_and_triple_quotes_and_reset_and_help() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| (200, reply(&format!("ans-{n}"))));
    let cfg = stub_config_with_history(dir.path(), &stub.url);
    let conv_file = dir.path().join(".mercury-test-conversations.jsonl");

    let input = concat!(
        "/help\n",
        "/multi\n",
        "line one\n",
        "line two\n",
        "/end\n",
        "\"\"\"\n",
        "alpha\n",
        "beta\n",
        "\"\"\"\n",
        "/reset\n",
        "fresh turn\n",
        "/exit\n",
    );

    let out = mercury(dir.path(), &cfg)
        .args(["chat", "--no-stream"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("/help"), "got stderr: {stderr}");
    assert!(
        stderr.contains("conversation reset"),
        "got stderr: {stderr}"
    );

    let reqs = stub.requests.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    assert_eq!(
        reqs[0]["messages"],
        json!([{"role": "user", "content": "line one\nline two"}])
    );
    assert_eq!(
        reqs[1]["messages"],
        json!([
            {"role": "user", "content": "line one\nline two"},
            {"role": "assistant", "content": "ans-1"},
            {"role": "user", "content": "alpha\nbeta"}
        ])
    );
    // After /reset, in-memory history is cleared.
    assert_eq!(
        reqs[2]["messages"],
        json!([{"role": "user", "content": "fresh turn"}])
    );

    // Persisted conversations should have a new conversation_id after /reset.
    let turns: Vec<Value> = stored_conversation_turns(&conv_file);
    assert_eq!(turns.len(), 3);
    assert_eq!(turns[0]["conversation_id"], turns[1]["conversation_id"]);
    assert_ne!(turns[1]["conversation_id"], turns[2]["conversation_id"]);
}

#[test]
fn chat_continue_and_cid_resume_and_persist_with_history_and_skip_truncated() {
    let dir = tempfile::tempdir().unwrap();
    let conv_file = dir.path().join(".mercury-test-conversations.jsonl");
    let stub = Stub::start(|req, n| {
        let prompt = user_prompt(req);
        if prompt.contains("truncate-me") {
            (
                200,
                json!({
                    "choices": [{
                        "message": { "role": "assistant", "content": "cut-off" },
                        "finish_reason": "length"
                    }],
                    "usage": { "prompt_tokens": 5, "completion_tokens": 4 }
                }),
            )
        } else {
            (200, reply(&format!("turn-{n}")))
        }
    });

    // History off: --continue and --cid fail with exit code 2.
    let cfg_off = stub_config(dir.path(), &stub.url);
    for args in [vec!["chat", "--continue"], vec!["chat", "--cid", "abc123"]] {
        mercury(dir.path(), &cfg_off)
            .args(&args)
            .write_stdin("/exit\n")
            .assert()
            .code(2);
    }

    // History on: seed a conversation via `mercury gen`, then resume via `mercury chat --continue`.
    let cfg = stub_config_with_history(dir.path(), &stub.url);
    let gen_out = mercury(dir.path(), &cfg)
        .args(["--json", "gen", "Initial gen prompt"])
        .assert()
        .success()
        .get_output()
        .clone();
    let gen_json: Value = serde_json::from_slice(&gen_out.stdout).unwrap();
    let cid = gen_json["conversation_id"].as_str().unwrap().to_string();

    // Resume via --continue and send one normal turn + one truncated turn.
    let chat_out = mercury(dir.path(), &cfg)
        .args(["chat", "--no-stream", "--continue"])
        .write_stdin("Chat follow-up\ntruncate-me\n/exit\n")
        .assert()
        .success()
        .get_output()
        .clone();
    let chat_stderr = String::from_utf8(chat_out.stderr).unwrap();
    assert!(chat_stderr.contains("cut off"), "got stderr: {chat_stderr}");

    // Only the initial gen turn and the non-truncated chat turn should be saved.
    let turns: Vec<Value> = stored_conversation_turns(&conv_file);
    assert_eq!(
        turns.len(),
        2,
        "truncated output must not be saved: {turns:?}"
    );
    assert_eq!(turns[0]["conversation_id"], cid);
    assert_eq!(turns[1]["conversation_id"], cid);
    assert_eq!(turns[1]["user"], "Chat follow-up");

    // Resume explicitly via --cid with --no-log (reads history, does not save new turn).
    mercury(dir.path(), &cfg)
        .args(["--no-log", "chat", "--no-stream", "--cid", &cid])
        .write_stdin("No-log follow-up\n/exit\n")
        .assert()
        .success();

    let turns_after: Vec<Value> = stored_conversation_turns(&conv_file);
    assert_eq!(turns_after.len(), 2, "--no-log must not persist chat turns");

    let reqs = stub.requests.lock().unwrap();
    let last_msgs = reqs.last().unwrap()["messages"].as_array().unwrap();
    assert_eq!(last_msgs.len(), 5);
    assert_eq!(last_msgs[0]["content"], "Initial gen prompt");
    assert_eq!(last_msgs[2]["content"], "Chat follow-up");
    assert_eq!(last_msgs[4]["content"], "No-log follow-up");
}

#[test]
fn chat_rejects_json_and_dry_run_with_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = stub_config(dir.path(), "http://127.0.0.1:1/v1");

    let json_out = mercury(dir.path(), &cfg)
        .args(["chat", "--json"])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error_code"], "usage_error");
    assert_eq!(v["retryable"], false);
    assert!(v["error"].as_str().unwrap().contains("--json"));

    mercury(dir.path(), &cfg)
        .args(["chat", "--dry-run"])
        .assert()
        .code(2);
}

#[test]
fn mcp_starts_without_keys_and_reloads_keys_json_live() {
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let keys_file = home.path().join("keys.json");

    let stub = Stub::start(|_, _| (200, reply("live-key-ok")));
    std::fs::write(
        dir.path().join(".mercury.toml"),
        format!(
            r#"default = "auto"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-model"
api_key_env = "MERCURY_TEST_LIVE_KEY"
"#,
            stub.url
        ),
    )
    .unwrap();

    let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir.path())
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("XDG_CONFIG_HOME", home.path().join("xdg-config"))
        .env("XDG_STATE_HOME", home.path().join("xdg-state"))
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("MERCURY_TEST_LIVE_KEY")
        .args(["-j", "1", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (line_tx, line_rx) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            let _ = line_tx.send(serde_json::from_str::<Value>(&line).unwrap());
        }
    });

    let send_and_recv = |stdin: &mut std::process::ChildStdin, msg: Value| -> Value {
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        line_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("expected JSON-RPC reply from mercury mcp")
    };

    // 1. Handshake, ping, tools/list, and provider-free mercury_undo all work with zero keys.
    let init = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "mercury");

    let ping = send_and_recv(&mut stdin, json!({"jsonrpc":"2.0","id":2,"method":"ping"}));
    assert_eq!(ping["result"], json!({}));

    let list = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":3,"method":"tools/list"}),
    );
    assert!(list["result"]["tools"].as_array().unwrap().len() >= 5);

    let undo = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_undo","arguments":{"dry_run":true}}}),
    );
    assert_ne!(
        undo["result"]["structuredContent"]["error_code"],
        "provider_not_configured"
    );

    // 2. Provider-backed tool returns structured provider_not_configured error.
    let unconfigured = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hello"}}}),
    );
    assert_eq!(unconfigured["result"]["isError"], true);
    assert_eq!(
        unconfigured["result"]["structuredContent"]["error_code"],
        "provider_not_configured"
    );
    assert_eq!(
        unconfigured["result"]["structuredContent"]["retryable"],
        false
    );
    assert!(unconfigured["result"]["structuredContent"]["error"]
        .as_str()
        .unwrap()
        .contains("mercury keys set"));

    // 3. Save a key via `mercury keys set` while `mercury mcp` is still running.
    let mut keys_cmd = assert_cmd::Command::new(env!("CARGO_BIN_EXE_mercury"));
    keys_cmd
        .current_dir(dir.path())
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("XDG_CONFIG_HOME", home.path().join("xdg-config"))
        .env("XDG_STATE_HOME", home.path().join("xdg-state"))
        .env("MERCURY_KEYS_FILE", &keys_file)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_TEST_LIVE_KEY")
        .args(["keys", "set", "stub"])
        .write_stdin("sk-live-reloaded-key\n")
        .assert()
        .success();

    // 4. Next provider-backed tools/call succeeds immediately without restarting mercury mcp.
    let ok = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hello after key"}}}),
    );
    assert_eq!(ok["result"]["isError"], false, "reply: {ok}");
    assert_eq!(ok["result"]["structuredContent"]["output"], "live-key-ok");

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
    reader.join().unwrap();

    let hdrs = stub.headers.lock().unwrap();
    assert_eq!(hdrs.len(), 1);
    assert_eq!(
        hdrs[0].get("authorization").map(String::as_str),
        Some("Bearer sk-live-reloaded-key")
    );
}

#[test]
fn mcp_reloads_project_config_live_and_recovers_from_invalid_toml() {
    use std::process::{Command as StdCommand, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let project_cfg = dir.path().join(".mercury.toml");

    let stub = Stub::start(|req, _| {
        let model = req["model"].as_str().unwrap_or("");
        let sys = req["messages"][0]["content"].as_str().unwrap_or("");
        (200, reply(&format!("{model}|{sys}")))
    });

    std::fs::write(
        &project_cfg,
        format!(
            r#"default = "stub"
fallback = ["stub"]
instructions = "instr-v1"
[providers.stub]
base_url = "{}"
model = "model-v1"
"#,
            stub.url
        ),
    )
    .unwrap();

    let mut child = StdCommand::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir.path())
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("XDG_CONFIG_HOME", home.path().join("xdg-config"))
        .env("XDG_STATE_HOME", home.path().join("xdg-state"))
        .env("MERCURY_KEYS_FILE", home.path().join("keys.json"))
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .args(["-j", "1", "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (line_tx, line_rx) = mpsc::channel();
    let reader = thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            let _ = line_tx.send(serde_json::from_str::<Value>(&line).unwrap());
        }
    });

    let send_and_recv = |stdin: &mut std::process::ChildStdin, msg: Value| -> Value {
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        line_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("expected JSON-RPC reply from mercury mcp")
    };

    // 1. Initial call uses v1 model and instructions.
    let r1 = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p1"}}}),
    );
    assert_eq!(r1["result"]["isError"], false, "r1: {r1}");
    let out1 = r1["result"]["structuredContent"]["output"]
        .as_str()
        .unwrap();
    assert!(out1.starts_with("model-v1|"), "unexpected out1: {out1}");
    assert!(out1.contains("instr-v1"), "unexpected out1: {out1}");

    // 2. Edit .mercury.toml live -> next call uses v2 model and instructions.
    std::fs::write(
        &project_cfg,
        format!(
            r#"default = "stub"
fallback = ["stub"]
instructions = "instr-v2-updated"
[providers.stub]
base_url = "{}"
model = "model-v2-updated"
"#,
            stub.url
        ),
    )
    .unwrap();
    let r2 = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p2"}}}),
    );
    assert_eq!(r2["result"]["isError"], false, "r2: {r2}");
    let out2 = r2["result"]["structuredContent"]["output"]
        .as_str()
        .unwrap();
    assert!(
        out2.starts_with("model-v2-updated|"),
        "unexpected out2: {out2}"
    );
    assert!(out2.contains("instr-v2-updated"), "unexpected out2: {out2}");

    // 3. Save malformed TOML -> structured tool error without terminating server.
    std::fs::write(&project_cfg, "[[malformed toml = ").unwrap();
    let r3 = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p3"}}}),
    );
    assert_eq!(r3["result"]["isError"], true, "r3: {r3}");
    assert_eq!(r3["result"]["structuredContent"]["ok"], false);
    assert!(r3["result"]["structuredContent"]["error"]
        .as_str()
        .unwrap()
        .contains("parsing config"));

    // Server stays connected and answers ping.
    let ping = send_and_recv(&mut stdin, json!({"jsonrpc":"2.0","id":4,"method":"ping"}));
    assert_eq!(ping["result"], json!({}));

    // 4. Fix .mercury.toml -> next call succeeds with v3 settings.
    std::fs::write(
        &project_cfg,
        format!(
            r#"default = "stub"
fallback = ["stub"]
instructions = "instr-v3-recovered"
[providers.stub]
base_url = "{}"
model = "model-v3-recovered"
"#,
            stub.url
        ),
    )
    .unwrap();
    let r5 = send_and_recv(
        &mut stdin,
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p5"}}}),
    );
    assert_eq!(r5["result"]["isError"], false, "r5: {r5}");
    let out5 = r5["result"]["structuredContent"]["output"]
        .as_str()
        .unwrap();
    assert!(
        out5.starts_with("model-v3-recovered|"),
        "unexpected out5: {out5}"
    );
    assert!(
        out5.contains("instr-v3-recovered"),
        "unexpected out5: {out5}"
    );

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
    reader.join().unwrap();
}

#[test]
fn gen_output_write_safety_flags_require_output() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("should never be called")));
    let cfg = stub_config(dir.path(), &stub.url);

    for flag in ["--require-clean-git", "--no-undo"] {
        let out = mercury(dir.path(), &cfg)
            .args(["gen", flag, "say hi"])
            .assert()
            .code(2)
            .get_output()
            .clone();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(
            stderr.contains("--output"),
            "expected usage error mentioning --output for {flag}, got: {stderr}"
        );

        let json_out = mercury(dir.path(), &cfg)
            .args(["--json", "gen", flag, "say hi"])
            .assert()
            .code(2)
            .get_output()
            .clone();
        let v: Value = serde_json::from_slice(&json_out.stdout).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["error_code"], "usage_error");
        assert!(v["error"].as_str().is_some_and(|s| s.contains("--output")));
    }
    assert_eq!(stub.requests.lock().unwrap().len(), 0);
}

#[test]
fn gen_output_require_clean_git_refuses_dirty_file_before_llm() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("generated replacement\n")));

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .expect("git must be installed");
        assert!(status.success(), "git {:?} failed", args);
    };
    run_git(&["init", "-q"]);
    let app = dir.path().join("app.txt");
    std::fs::write(&app, "committed\n").unwrap();
    run_git(&["add", "app.txt"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    // Make app.txt dirty.
    std::fs::write(&app, "uncommitted edit\n").unwrap();

    // 1. Config-enabled `require_clean_git = true` refuses before any LLM call.
    let cfg_strict = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
require_clean_git = true
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );
    let out = mercury(dir.path(), &cfg_strict)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["--json", "gen", "say hi", "--output", "app.txt"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["ok"], false);
    assert_eq!(v["error_code"], "dirty_git");
    assert_eq!(v["retryable"], false);
    assert_eq!(std::fs::read_to_string(&app).unwrap(), "uncommitted edit\n");
    assert_eq!(stub.requests.lock().unwrap().len(), 0);

    // 2. CLI `--require-clean-git` also refuses even when config has `require_clean_git = false`.
    let cfg_default = stub_config(dir.path(), &stub.url);
    let flag_out = mercury(dir.path(), &cfg_default)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "gen",
            "say hi",
            "--output",
            "app.txt",
            "--require-clean-git",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let fv: Value = serde_json::from_slice(&flag_out.stdout).unwrap();
    assert_eq!(fv["ok"], false);
    assert_eq!(fv["error_code"], "dirty_git");
    assert_eq!(stub.requests.lock().unwrap().len(), 0);

    // 3. `--dry-run` skips the clean-git refusal and does not call the LLM.
    mercury(dir.path(), &cfg_strict)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--dry-run",
            "--json",
            "gen",
            "say hi",
            "--output",
            "app.txt",
        ])
        .assert()
        .success();
    assert_eq!(stub.requests.lock().unwrap().len(), 0);

    // 4. After reverting dirty changes, `gen --output` succeeds.
    run_git(&["checkout", "--", "app.txt"]);
    mercury(dir.path(), &cfg_strict)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "say hi", "--output", "app.txt"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&app).unwrap(),
        "generated replacement"
    );
    assert_eq!(stub.requests.lock().unwrap().len(), 1);
}

#[test]
fn gen_output_overwrite_and_create_undo_cli_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, n| (200, reply(&format!("generated v{n}\n"))));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Overwriting an existing file saves a `gen` snapshot; `mercury undo` restores it.
    let existing = dir.path().join("existing.txt");
    std::fs::write(&existing, "original content\n").unwrap();
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "overwrite", "--output", "existing.txt"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&existing).unwrap(), "generated v1");

    let undo_overwrite = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let uo: Value = serde_json::from_slice(&undo_overwrite.stdout).unwrap();
    assert_eq!(uo["ok"], true);
    assert_eq!(uo["command"], "gen");
    assert_eq!(uo["restored"].as_array().unwrap().len(), 1);
    assert!(uo.get("removed").is_none());
    assert_eq!(
        std::fs::read_to_string(&existing).unwrap(),
        "original content\n"
    );

    // 2. Creating a brand-new file in a nested dir saves `original: null`;
    //    dry-run previews `removed`, drift triggers `undo_drift`, `--force` removes it
    //    while keeping the parent directory intact.
    let nested_dir = dir.path().join("sub");
    let created = nested_dir.join("new_file.txt");
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "create", "--output", "sub/new_file.txt"])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&created).unwrap(), "generated v2");

    let dry_create = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--dry-run", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dc: Value = serde_json::from_slice(&dry_create.stdout).unwrap();
    assert_eq!(dc["ok"], true);
    assert_eq!(dc["dry_run"], true);
    assert_eq!(dc["command"], "gen");
    assert!(dc["restored"].as_array().unwrap().is_empty());
    assert_eq!(dc["removed"].as_array().unwrap().len(), 1);
    assert!(created.exists());

    // Modify created file externally -> `undo_drift` refusal.
    std::fs::write(&created, "manual change\n").unwrap();
    let drift_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let dv: Value = serde_json::from_slice(&drift_out.stdout).unwrap();
    assert_eq!(dv["ok"], false);
    assert_eq!(dv["error_code"], "undo_drift");
    assert!(created.exists());

    // `--force` deletes the created file and preserves the parent directory.
    let forced_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--force"])
        .assert()
        .success()
        .get_output()
        .clone();
    let forced_stdout = String::from_utf8(forced_out.stdout).unwrap();
    assert!(forced_stdout.contains("removed 1 file(s) from gen snapshot"));
    assert!(!created.exists());
    assert!(nested_dir.is_dir());

    // 3. `--no-undo` writes without saving a snapshot.
    let no_undo_file = dir.path().join("no_undo.txt");
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "no undo", "--output", "no_undo.txt", "--no-undo"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&no_undo_file).unwrap(),
        "generated v3"
    );
    let no_snap = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let ns: Value = serde_json::from_slice(&no_snap.stdout).unwrap();
    assert_eq!(ns["error_code"], "no_undo_snapshot");

    // 4. MCP `mercury_undo` removes a `gen --output` created file and matches `undo_schema`.
    let mcp_created = dir.path().join("mcp_gen.txt");
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "for mcp undo", "--output", "mcp_gen.txt"])
        .assert()
        .success();
    assert!(mcp_created.exists());

    let call_mcp = |req: Value| -> Value {
        let out = mercury(dir.path(), &cfg)
            .env("XDG_STATE_HOME", state_dir.path())
            .arg("mcp")
            .write_stdin(format!("{req}\n"))
            .assert()
            .success()
            .get_output()
            .clone();
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap()
    };
    let list_reply = call_mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    let undo_schema = list_reply["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "mercury_undo")
        .expect("mercury_undo present")["outputSchema"]
        .clone();

    let mcp_undo = call_mcp(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "mercury_undo", "arguments": {}}
    }));
    assert_eq!(mcp_undo["result"]["isError"], false, "{mcp_undo}");
    let sc = &mcp_undo["result"]["structuredContent"];
    assert_matches_schema(sc, &undo_schema, "mercury_undo_removed");
    assert_eq!(sc["ok"], true);
    assert_eq!(sc["command"], "gen");
    assert!(sc["restored"].as_array().unwrap().is_empty());
    assert_eq!(sc["removed"].as_array().unwrap().len(), 1);
    assert!(!mcp_created.exists());
}

#[test]
fn auto_commit_chained_edits_custom_message_isolation_and_config_override() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let run_git = |args: &[&str]| -> String {
        let out = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git must be installed");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    run_git(&["init", "-q"]);
    run_git(&["config", "user.name", "Mercury Test"]);
    run_git(&["config", "user.email", "test@example.com"]);

    let target = dir.path().join("target.rs");
    let staged = dir.path().join("staged.rs");
    let unstaged = dir.path().join("unstaged.rs");
    std::fs::write(&target, "fn val() -> i32 { 0 }\n").unwrap();
    std::fs::write(&staged, "fn s() -> i32 { 0 }\n").unwrap();
    std::fs::write(&unstaged, "fn u() -> i32 { 0 }\n").unwrap();
    run_git(&["add", "target.rs", "staged.rs", "unstaged.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    // Leave unrelated staged and unstaged changes in the repo.
    std::fs::write(&staged, "fn s() -> i32 { 99 }\n").unwrap();
    run_git(&["add", "staged.rs"]);
    std::fs::write(&unstaged, "fn u() -> i32 { 88 }\n").unwrap();

    let stub = Stub::start(|_req, n| {
        (
            200,
            reply(&format!("```rust\nfn val() -> i32 {{ {} }}\n```", n + 1)),
        )
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Preview mode and --dry-run never commit even with --auto-commit.
    let head0 = run_git(&["rev-parse", "HEAD"]);
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "target.rs", "-i", "preview only", "--auto-commit"])
        .assert()
        .success();
    assert_eq!(run_git(&["rev-parse", "HEAD"]), head0);

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--dry-run",
            "edit",
            "target.rs",
            "-i",
            "dry run",
            "--write",
            "--auto-commit",
        ])
        .assert()
        .success();
    assert_eq!(run_git(&["rev-parse", "HEAD"]), head0);

    // 2. Chained runs with --write --require-clean-git --auto-commit succeed back-to-back.
    let out1 = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "edit",
            "target.rs",
            "-i",
            "bump value once",
            "--write",
            "--require-clean-git",
            "--auto-commit",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let json1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    let head1 = run_git(&["rev-parse", "HEAD"]);
    assert_ne!(head1, head0);
    assert_eq!(json1["ok"], true);
    assert_eq!(json1["commit"]["hash"], head1);
    assert_eq!(json1["commit"]["message"], "mercury edit: bump value once");

    // Verify only target.rs was committed and unrelated files remain intact.
    let show1 = run_git(&["show", "--name-only", "--format=%s", "HEAD"]);
    assert!(show1.contains("mercury edit: bump value once"), "{show1}");
    assert!(show1.contains("target.rs"), "{show1}");
    assert!(!show1.contains("staged.rs"), "{show1}");
    assert!(!show1.contains("unstaged.rs"), "{show1}");
    let status1 = run_git(&["status", "--porcelain"]);
    assert!(status1.contains("M  staged.rs"), "status: {status1}");
    assert!(status1.contains(" M unstaged.rs"), "status: {status1}");
    assert!(!status1.contains("target.rs"), "status: {status1}");

    // Second consecutive run on the same file with --require-clean-git and --commit-message.
    let out2 = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "edit",
            "target.rs",
            "-i",
            "bump value twice",
            "--write",
            "--require-clean-git",
            "--commit-message",
            "custom msg",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let json2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    let head2 = run_git(&["rev-parse", "HEAD"]);
    assert_ne!(head2, head1);
    assert_eq!(json2["commit"]["hash"], head2);
    assert_eq!(json2["commit"]["message"], "custom msg");
    assert_eq!(run_git(&["log", "-1", "--format=%s"]), "custom msg");

    // 3. Config `auto_commit = true` enables commits by default, and `--no-auto-commit` disables it.
    let cfg_auto = dir.path().join("auto.toml");
    std::fs::write(
        &cfg_auto,
        format!(
            "auto_commit = true\n{}",
            std::fs::read_to_string(&cfg).unwrap()
        ),
    )
    .unwrap();

    // `mercury config show` surfaces `auto_commit`.
    let show_cfg = mercury(dir.path(), &cfg_auto)
        .args(["config", "show"])
        .assert()
        .success()
        .get_output()
        .clone();
    let show_cfg_str = String::from_utf8(show_cfg.stdout).unwrap();
    assert!(
        show_cfg_str.contains("auto_commit:   true"),
        "config show: {show_cfg_str}"
    );

    let out3 = mercury(dir.path(), &cfg_auto)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "edit",
            "target.rs",
            "-i",
            "from config",
            "--write",
            "--require-clean-git",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let json3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    let head3 = run_git(&["rev-parse", "HEAD"]);
    assert_ne!(head3, head2);
    assert_eq!(json3["commit"]["hash"], head3);
    assert_eq!(json3["commit"]["message"], "mercury edit: from config");

    // `--no-auto-commit` skips committing and omits `commit` from `--json`.
    let out4 = mercury(dir.path(), &cfg_auto)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "--json",
            "edit",
            "target.rs",
            "-i",
            "skip commit",
            "--write",
            "--no-auto-commit",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let json4: Value = serde_json::from_slice(&out4.stdout).unwrap();
    assert_eq!(json4["ok"], true);
    assert!(json4.get("commit").is_none());
    assert_eq!(run_git(&["rev-parse", "HEAD"]), head3);
}

#[test]
fn auto_commit_skips_on_verify_failure_and_preserves_files_on_git_error() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let run_git = |args: &[&str]| -> String {
        let out = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git must be installed");
        assert!(out.status.success(), "git {:?} failed", args);
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    run_git(&["init", "-q"]);
    run_git(&["config", "user.name", "Mercury Test"]);
    run_git(&["config", "user.email", "test@example.com"]);
    let f = dir.path().join("app.rs");
    std::fs::write(&f, "fn app() -> i32 { 1 }\n").unwrap();
    run_git(&["add", "app.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);
    let head0 = run_git(&["rev-parse", "HEAD"]);

    let stub = Stub::start(|_req, _n| (200, reply("```rust\nfn app() -> i32 { 2 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. Failing --verify rolls back files, exits with code 3, and leaves HEAD unchanged.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "app.rs",
            "-i",
            "return 2",
            "--verify",
            "exit 1",
            "--auto-commit",
        ])
        .assert()
        .code(3);
    assert_eq!(
        std::fs::read_to_string(&f).unwrap().replace("\r\n", "\n"),
        "fn app() -> i32 { 1 }\n"
    );
    assert_eq!(run_git(&["rev-parse", "HEAD"]), head0);

    // 2. Empty --commit-message exits with code 2 before calling model.
    let before_calls = stub.count();
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "edit",
            "app.rs",
            "-i",
            "return 2",
            "--write",
            "--commit-message",
            "   ",
        ])
        .assert()
        .code(2);
    assert_eq!(stub.count(), before_calls);

    // 3. Outside a git repo, auto-commit failure preserves written file & undo snapshot and exits 1.
    let non_git = tempfile::tempdir().unwrap();
    let ng_state = tempfile::tempdir().unwrap();
    let ng_file = non_git.path().join("x.rs");
    std::fs::write(&ng_file, "fn app() -> i32 { 1 }\n").unwrap();
    let ng_cfg = stub_config(non_git.path(), &stub.url);

    let err_out = mercury(non_git.path(), &ng_cfg)
        .env("XDG_STATE_HOME", ng_state.path())
        .args(["edit", "x.rs", "-i", "return 2", "--write", "--auto-commit"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(err_out.stderr).unwrap();
    assert!(
        stderr.contains("auto-commit failed"),
        "expected actionable git error on stderr: {stderr}"
    );
    assert_eq!(
        std::fs::read_to_string(&ng_file)
            .unwrap()
            .replace("\r\n", "\n"),
        "fn app() -> i32 { 2 }\n",
        "verified file must be preserved on disk after git failure"
    );
    // Undo snapshot was preserved and can restore the file cleanly.
    mercury(non_git.path(), &ng_cfg)
        .env("XDG_STATE_HOME", ng_state.path())
        .arg("undo")
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&ng_file)
            .unwrap()
            .replace("\r\n", "\n"),
        "fn app() -> i32 { 1 }\n"
    );
}

#[test]
fn auto_commit_batch_and_mcp_parity() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let run_git = |args: &[&str]| -> String {
        let out = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .output()
            .expect("git must be installed");
        assert!(out.status.success(), "git {:?} failed", args);
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    run_git(&["init", "-q"]);
    run_git(&["config", "user.name", "Mercury Test"]);
    run_git(&["config", "user.email", "test@example.com"]);

    std::fs::write(dir.path().join("a.rs"), "fn a() -> i32 { 1 }\n").unwrap();
    std::fs::write(
        dir.path().join("b.rs"),
        "fn b() -> i32 {\n    // MERCURY:FILL return 2\n}\n",
    )
    .unwrap();
    run_git(&["add", "a.rs", "b.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    let stub = Stub::start(|req, n| {
        let text = req.to_string();
        if text.contains("MERCURY:FILL") {
            (200, reply("```rust\n    2\n```"))
        } else {
            (
                200,
                reply(&format!("```rust\nfn a() -> i32 {{ {} }}\n```", n + 10)),
            )
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. CLI `batch --write --auto-commit --json` commits and returns `commit`.
    let jobs_file = dir.path().join("jobs.jsonl");
    std::fs::write(
        &jobs_file,
        "{\"id\":\"j1\",\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"update a\"}\n",
    )
    .unwrap();
    let batch_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["--json", "batch", "jobs.jsonl", "--write", "--auto-commit"])
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_json: Value = serde_json::from_slice(&batch_out.stdout).unwrap();
    let head_batch = run_git(&["rev-parse", "HEAD"]);
    assert_eq!(batch_json["ok"], true);
    assert_eq!(batch_json["commit"]["hash"], head_batch);
    assert_eq!(
        batch_json["commit"]["message"],
        "mercury batch: update 1 file"
    );

    // 2. MCP `mercury_edit`, `mercury_fill`, and `mercury_batch` support `auto_commit` and `commit_message`.
    let call_mcp = |cfg_path: &Path, req: Value| -> Value {
        let out = mercury(dir.path(), cfg_path)
            .env("XDG_STATE_HOME", state_dir.path())
            .arg("mcp")
            .write_stdin(format!("{req}\n"))
            .assert()
            .success()
            .get_output()
            .clone();
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap()
    };

    // MCP mercury_edit with auto_commit + custom commit_message
    let resp = call_mcp(
        &cfg,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["a.rs"],
                    "instruction": "mcp update",
                    "write": true,
                    "auto_commit": true,
                    "commit_message": "mcp custom edit"
                }
            }
        }),
    );
    let head_edit = run_git(&["rev-parse", "HEAD"]);
    assert_eq!(resp["result"]["structuredContent"]["ok"], true);
    assert_eq!(
        resp["result"]["structuredContent"]["commit"]["hash"],
        head_edit
    );
    assert_eq!(
        resp["result"]["structuredContent"]["commit"]["message"],
        "mcp custom edit"
    );

    // MCP mercury_fill with auto_commit
    let resp_fill = call_mcp(
        &cfg,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "mercury_fill",
                "arguments": {
                    "file": "b.rs",
                    "hint": "return two",
                    "write": true,
                    "auto_commit": true
                }
            }
        }),
    );
    let head_fill = run_git(&["rev-parse", "HEAD"]);
    assert_ne!(head_fill, head_edit);
    assert_eq!(resp_fill["result"]["structuredContent"]["ok"], true);
    assert_eq!(
        resp_fill["result"]["structuredContent"]["commit"]["hash"],
        head_fill
    );
    assert_eq!(
        resp_fill["result"]["structuredContent"]["commit"]["message"],
        "mercury fill: return two"
    );

    // MCP with config `auto_commit = true` and per-call `auto_commit: false` skips commit.
    let cfg_auto = dir.path().join("mcp_auto.toml");
    std::fs::write(
        &cfg_auto,
        format!(
            "auto_commit = true\n{}",
            std::fs::read_to_string(&cfg).unwrap()
        ),
    )
    .unwrap();
    let resp_skip = call_mcp(
        &cfg_auto,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "mercury_batch",
                "arguments": {
                    "jobs": [{"op": "edit", "file": "a.rs", "instruction": "no commit"}],
                    "write": true,
                    "auto_commit": false
                }
            }
        }),
    );
    assert_eq!(resp_skip["result"]["structuredContent"]["ok"], true);
    assert!(resp_skip["result"]["structuredContent"]
        .get("commit")
        .is_none());
    assert_eq!(run_git(&["rev-parse", "HEAD"]), head_fill);

    // MCP empty commit_message returns JSON-RPC -32602.
    let resp_bad = call_mcp(
        &cfg,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "mercury_edit",
                "arguments": {
                    "files": ["a.rs"],
                    "instruction": "bad msg",
                    "write": true,
                    "commit_message": "   "
                }
            }
        }),
    );
    assert_eq!(resp_bad["error"]["code"], -32602);
}

#[test]
fn gen_prompt_file_and_system_file_with_piped_stdin_and_error_cases() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("generated output")));
    let cfg = stub_config(dir.path(), &stub.url);

    let prompt_path = dir.path().join("prompt.txt");
    std::fs::write(&prompt_path, "Line one\nLine two").unwrap();
    let system_path = dir.path().join("system.txt");
    std::fs::write(&system_path, "Follow strict style.\nBe brief.").unwrap();

    // 1. --prompt-file + --system-file without stdin
    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--prompt-file",
            prompt_path.to_str().unwrap(),
            "--system-file",
            system_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("generated output"));

    let req = stub.last();
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[0]["content"], "Follow strict style.\nBe brief.");
    assert_eq!(user_prompt(&req), "Line one\nLine two");

    // 2. --prompt-file still appends piped stdin
    mercury(dir.path(), &cfg)
        .args(["gen", "--prompt-file", prompt_path.to_str().unwrap()])
        .write_stdin("piped context\n")
        .assert()
        .success();

    let req = stub.last();
    assert_eq!(user_prompt(&req), "Line one\nLine two\n\npiped context\n");

    // 3. Empty --system-file behaves consistently with empty --system (no system message)
    let empty_sys = dir.path().join("empty_sys.txt");
    std::fs::write(&empty_sys, "   \n\t ").unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "--prompt-file",
            prompt_path.to_str().unwrap(),
            "--system-file",
            empty_sys.to_str().unwrap(),
        ])
        .assert()
        .success();

    let req = stub.last();
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0]["role"], "user");

    // 4. Empty/whitespace-only --prompt-file exits 2 even when stdin is piped
    let empty_prompt = dir.path().join("empty_prompt.txt");
    std::fs::write(&empty_prompt, " \n\t ").unwrap();
    let out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "gen",
            "--prompt-file",
            empty_prompt.to_str().unwrap(),
        ])
        .write_stdin("ignored stdin")
        .assert()
        .code(2)
        .get_output()
        .clone();
    let err_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(err_json["ok"], false);
    assert_eq!(err_json["error"], "empty prompt");

    // 5. Missing and invalid UTF-8 files exit 2 (plain and --json)
    let missing = dir.path().join("missing.txt");
    mercury(dir.path(), &cfg)
        .args(["gen", "--prompt-file", missing.to_str().unwrap()])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("--prompt-file"));

    let bad_utf8 = dir.path().join("bad.bin");
    std::fs::write(&bad_utf8, [0xff, 0xfe, 0x80]).unwrap();
    let out = mercury(dir.path(), &cfg)
        .args([
            "--json",
            "gen",
            "hi",
            "--system-file",
            bad_utf8.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .get_output()
        .clone();
    let err_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(err_json["ok"], false);
    assert!(err_json["error"]
        .as_str()
        .unwrap()
        .contains("--system-file"));

    // 6. Clap conflicts exit 2
    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "inline",
            "--prompt-file",
            prompt_path.to_str().unwrap(),
        ])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "inline",
            "--system",
            "inline",
            "--system-file",
            system_path.to_str().unwrap(),
        ])
        .assert()
        .code(2);
}

#[test]
fn edit_instruction_file_and_system_file_work_with_files_stdin_target_and_confirm() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn old() {}\n").unwrap();
    let inst_path = dir.path().join("inst.txt");
    std::fs::write(&inst_path, "Rename old to new_fn.\nKeep formatting.").unwrap();
    let sys_path = dir.path().join("sys.txt");
    std::fs::write(&sys_path, "Prefer idiomatic Rust.").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nfn new_fn() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. File target with --instruction-file and --system-file
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "--instruction-file",
            inst_path.to_str().unwrap(),
            "--system-file",
            sys_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("+fn new_fn() {}"));

    let req = stub.last();
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["role"], "system");
    assert!(msgs[0]["content"]
        .as_str()
        .unwrap()
        .contains("Prefer idiomatic Rust."));
    assert!(user_prompt(&req).contains("Rename old to new_fn.\nKeep formatting."));

    // 2. Stdin target (`-`) combined with --instruction-file
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "-",
            "--filename",
            "a.rs",
            "--instruction-file",
            inst_path.to_str().unwrap(),
        ])
        .write_stdin("fn old() {}\n")
        .assert()
        .success()
        .stdout("fn new_fn() {}\n");

    let req = stub.last();
    assert!(user_prompt(&req).contains("Rename old to new_fn.\nKeep formatting."));
    assert!(user_prompt(&req).contains("fn old() {}"));

    // 3. --confirm with --instruction-file does NOT hit the `-i -` stdin collision
    //    (in non-TTY test harness it reaches the TTY check instead).
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "--instruction-file",
            inst_path.to_str().unwrap(),
            "--confirm",
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("interactive terminal"));

    // 4. Empty, missing, invalid UTF-8, and conflicting flags exit 2
    let empty_inst = dir.path().join("empty_inst.txt");
    std::fs::write(&empty_inst, "  \n ").unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "--instruction-file",
            empty_inst.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("empty instruction"));

    let missing = dir.path().join("nope.txt");
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "--instruction-file",
            missing.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("--instruction-file"));

    let bad_utf8 = dir.path().join("bad.bin");
    std::fs::write(&bad_utf8, [0xc3, 0x28]).unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "--instruction-file",
            bad_utf8.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("--instruction-file"));

    mercury(dir.path(), &cfg)
        .args([
            "edit",
            "a.rs",
            "-i",
            "inline",
            "--instruction-file",
            inst_path.to_str().unwrap(),
        ])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args(["edit", "a.rs"])
        .assert()
        .code(2);
}

#[test]
fn fill_instruction_file_and_system_file_and_error_cases() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("lib.rs"),
        "fn answer() -> i32 {\n    // MERCURY:FILL\n}\n",
    )
    .unwrap();
    let inst_path = dir.path().join("fill_inst.txt");
    std::fs::write(&inst_path, "return 42\nno panic").unwrap();
    let sys_path = dir.path().join("fill_sys.txt");
    std::fs::write(&sys_path, "Keep expressions minimal.").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\n42\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // 1. --instruction-file maps to fill hint and --system-file appends to system prompt
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "--instruction-file",
            inst_path.to_str().unwrap(),
            "--system-file",
            sys_path.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("+    42"));

    let req = stub.last();
    let msgs = req["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["role"], "system");
    assert!(msgs[0]["content"]
        .as_str()
        .unwrap()
        .contains("Keep expressions minimal."));
    assert!(user_prompt(&req).contains("return 42\nno panic"));

    // 2. Empty, missing, invalid UTF-8, and --hint conflict exit 2
    let empty_inst = dir.path().join("empty_fill.txt");
    std::fs::write(&empty_inst, "\n  \t").unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "--instruction-file",
            empty_inst.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("empty instruction"));

    let missing = dir.path().join("missing_fill.txt");
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "--instruction-file",
            missing.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("--instruction-file"));

    let bad_utf8 = dir.path().join("bad_fill.bin");
    std::fs::write(&bad_utf8, [0xff, 0xfe]).unwrap();
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "--system-file",
            bad_utf8.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicates::str::contains("--system-file"));

    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "--hint",
            "inline",
            "--instruction-file",
            inst_path.to_str().unwrap(),
        ])
        .assert()
        .code(2);
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "--system",
            "inline",
            "--system-file",
            sys_path.to_str().unwrap(),
        ])
        .assert()
        .code(2);
}

#[test]
fn undo_list_diff_dry_run_and_target_id_restore() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let content = req["messages"][1]["content"].as_str().unwrap_or("");
        if content.contains("fn alpha()") {
            (200, reply("```rust\nfn alpha() -> i32 { 10 }\n```"))
        } else {
            (200, reply("```rust\n    99\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let a = dir.path().join("a.rs");
    let b = dir.path().join("b.rs");
    let a_orig = "fn alpha() -> i32 { 1 }\n";
    let b_orig = "fn beta() -> i32 {\n    // MERCURY:FILL return 99\n}\n";
    std::fs::write(&a, a_orig).unwrap();
    std::fs::write(&b, b_orig).unwrap();

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "a.rs", "-i", "return 10", "--write"])
        .assert()
        .success();
    std::thread::sleep(std::time::Duration::from_millis(5));
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["fill", "b.rs", "--write"])
        .assert()
        .success();

    // `--list --json` returns both snapshots in reverse chronological order.
    let list_json_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--list", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let listed: Value = serde_json::from_slice(&list_json_out.stdout).unwrap();
    assert_eq!(listed["ok"], true);
    let snaps = listed["snapshots"].as_array().unwrap();
    assert_eq!(snaps.len(), 2);
    assert_eq!(snaps[0]["command"], "fill");
    assert_eq!(snaps[1]["command"], "edit");
    let newer_id = snaps[0]["id"].as_str().unwrap().to_string();
    let older_id = snaps[1]["id"].as_str().unwrap().to_string();
    assert!(snaps[0]["files"][0].as_str().unwrap().ends_with("b.rs"));
    assert!(snaps[1]["files"][0].as_str().unwrap().ends_with("a.rs"));

    // Plain `--list` shows IDs, commands, timestamps, and paths.
    let list_plain = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--list"])
        .assert()
        .success()
        .get_output()
        .clone();
    let list_stdout = String::from_utf8(list_plain.stdout).unwrap();
    assert!(list_stdout.contains(&newer_id));
    assert!(list_stdout.contains(&older_id));
    assert!(list_stdout.contains("fill"));
    assert!(list_stdout.contains("edit"));
    assert!(list_stdout.contains("a.rs"));
    assert!(list_stdout.contains("b.rs"));

    // `--diff` renders unified revert diff without modifying disk or consuming snapshot.
    let diff_plain = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--diff", "--id", &older_id, "--color", "never"])
        .assert()
        .success()
        .get_output()
        .clone();
    let diff_stdout = String::from_utf8(diff_plain.stdout).unwrap();
    assert!(diff_stdout.contains("-fn alpha() -> i32 { 10 }"));
    assert!(diff_stdout.contains("+fn alpha() -> i32 { 1 }"));
    assert!(!diff_stdout.contains("\x1b["));
    assert_eq!(
        std::fs::read_to_string(&a).unwrap(),
        "fn alpha() -> i32 { 10 }\n"
    );

    // `--diff --color always` emits ANSI color codes.
    let diff_color = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--diff", "--id", &older_id, "--color", "always"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(diff_color.stdout)
        .unwrap()
        .contains("\x1b["));

    // `--dry-run` also renders unified revert diffs and preserves disk & snapshots.
    let dry_plain = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--dry-run", "--id", &older_id, "--color", "never"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dry_stdout = String::from_utf8(dry_plain.stdout).unwrap();
    assert!(dry_stdout.contains("dry-run: would restore 1 file(s)"));
    assert!(dry_stdout.contains("-fn alpha() -> i32 { 10 }"));
    assert!(dry_stdout.contains("+fn alpha() -> i32 { 1 }"));

    // `--diff --json` includes additive `diffs` array alongside standard UndoReport fields.
    let diff_json_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--diff", "--id", &older_id, "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let diff_json: Value = serde_json::from_slice(&diff_json_out.stdout).unwrap();
    assert_eq!(diff_json["ok"], true);
    assert_eq!(diff_json["dry_run"], true);
    assert_eq!(diff_json["snapshot_id"], older_id);
    assert!(diff_json["diffs"][0]["diff"]
        .as_str()
        .unwrap()
        .contains("+fn alpha() -> i32 { 1 }"));

    // `--id <older_id>` restores only `a.rs` and leaves `b.rs` and newer snapshot intact.
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--id", &older_id])
        .assert()
        .success();
    assert_eq!(std::fs::read_to_string(&a).unwrap(), a_orig);
    assert!(std::fs::read_to_string(&b).unwrap().contains("99"));

    let after_list = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--list", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let after_val: Value = serde_json::from_slice(&after_list.stdout).unwrap();
    assert_eq!(after_val["snapshots"].as_array().unwrap().len(), 1);
    assert_eq!(after_val["snapshots"][0]["id"], newer_id);
}

#[test]
fn gen_output_enforces_require_clean_git_and_records_undo_for_created_and_overwritten_files() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();

    let run_git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .env("GIT_AUTHOR_NAME", "Mercury Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Mercury Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    };
    run_git(&["init", "-q"]);
    let existing = dir.path().join("existing.rs");
    std::fs::write(&existing, "fn before() {}\n").unwrap();
    run_git(&["add", "existing.rs"]);
    run_git(&["commit", "-q", "-m", "initial"]);

    let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits_clone = std::sync::Arc::clone(&hits);
    let stub = Stub::start(move |_, _| {
        hits_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        (200, reply("fn generated() {}\n"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Dirty file + `--require-clean-git` aborts BEFORE calling the provider.
    std::fs::write(&existing, "fn dirty() {}\n").unwrap();
    let dirty_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args([
            "gen",
            "--output",
            "existing.rs",
            "--require-clean-git",
            "--json",
            "write code",
        ])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let dirty_val: Value = serde_json::from_slice(&dirty_out.stdout).unwrap();
    assert_eq!(dirty_val["ok"], false);
    assert_eq!(dirty_val["error_code"], "dirty_git");
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0);

    // Config `require_clean_git = true` also aborts before calling the provider.
    let strict_cfg = write_config(
        dir.path(),
        &format!(
            r#"require_clean_git = true
default = "stub"
fallback = ["stub"]
[providers.stub]
base_url = "{}"
model = "stub-dllm"
"#,
            stub.url
        ),
    );
    mercury(dir.path(), &strict_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "existing.rs", "write code"])
        .assert()
        .code(1);
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 0);

    // Clean existing file -> writes atomically and records undo snapshot.
    std::fs::write(&existing, "fn before() {}\n").unwrap();
    mercury(dir.path(), &strict_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "existing.rs", "write code"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&existing).unwrap(),
        "fn generated() {}"
    );
    mercury(dir.path(), &strict_cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&existing).unwrap(),
        "fn before() {}\n"
    );

    // Newly created file -> records undo snapshot, and `mercury undo` removes the file.
    let created = dir.path().join("created.rs");
    assert!(!created.exists());
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "created.rs", "write code"])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(&created).unwrap(),
        "fn generated() {}"
    );

    let diff_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo", "--diff", "--color", "never"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(String::from_utf8(diff_out.stdout)
        .unwrap()
        .contains("-fn generated() {}"));
    assert!(created.exists());

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .success();
    assert!(!created.exists());

    // `--no-undo` skips recording a snapshot.
    let no_undo_file = dir.path().join("no_undo.rs");
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "no_undo.rs", "--no-undo", "write code"])
        .assert()
        .success();
    assert!(no_undo_file.exists());
    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1);
}

#[test]
fn undo_outside_git_explains_exact_directory_scoping() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("nested");
    std::fs::create_dir_all(&sub).unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nfn x() -> i32 { 2 }\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    let f = dir.path().join("x.rs");
    std::fs::write(&f, "fn x() -> i32 { 1 }\n").unwrap();

    mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "x.rs", "-i", "return 2", "--write"])
        .assert()
        .success();

    // Running `mercury undo` from a different non-git directory explains exact-directory scoping.
    let err_out = mercury(&sub, &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["undo"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let stderr = String::from_utf8(err_out.stderr).unwrap();
    assert!(stderr.contains("no undo snapshot found"));
    assert!(stderr.contains("exact working directory"));
}

#[test]
fn write_commands_emit_single_stderr_undo_hint_unless_quiet_or_json() {
    let dir = tempfile::tempdir().unwrap();
    let state_dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|req, _| {
        let content = req["messages"][1]["content"].as_str().unwrap_or("");
        if content.contains("MERCURY:FILL") {
            (200, reply("```rust\n    7\n```"))
        } else if content.contains("fn e()") {
            (200, reply("```rust\nfn e() -> i32 { 2 }\n```"))
        } else {
            (200, reply("fn g() -> i32 { 3 }\n"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let hint = "run `mercury undo` to revert";

    // 1. `edit --write` emits hint once; `--quiet`, `--json`, and `--no-undo` omit it.
    let e = dir.path().join("e.rs");
    std::fs::write(&e, "fn e() -> i32 { 1 }\n").unwrap();
    let edit_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "e.rs", "-i", "return 2", "--write"])
        .assert()
        .success()
        .get_output()
        .clone();
    let edit_stderr = String::from_utf8(edit_out.stderr).unwrap();
    assert_eq!(
        edit_stderr.matches(hint).count(),
        1,
        "stderr: {edit_stderr}"
    );

    std::fs::write(&e, "fn e() -> i32 { 1 }\n").unwrap();
    let edit_quiet = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "e.rs", "-i", "return 2", "--write", "--quiet"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8(edit_quiet.stderr).unwrap().contains(hint));

    std::fs::write(&e, "fn e() -> i32 { 1 }\n").unwrap();
    let edit_json = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "e.rs", "-i", "return 2", "--write", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8(edit_json.stderr).unwrap().contains(hint));

    std::fs::write(&e, "fn e() -> i32 { 1 }\n").unwrap();
    let edit_no_undo = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["edit", "e.rs", "-i", "return 2", "--write", "--no-undo"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8(edit_no_undo.stderr)
        .unwrap()
        .contains(hint));

    // 2. `fill --write` emits hint once.
    let f = dir.path().join("f.rs");
    std::fs::write(&f, "fn f() -> i32 {\n    // MERCURY:FILL return 7\n}\n").unwrap();
    let fill_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["fill", "f.rs", "--write"])
        .assert()
        .success()
        .get_output()
        .clone();
    let fill_stderr = String::from_utf8(fill_out.stderr).unwrap();
    assert_eq!(
        fill_stderr.matches(hint).count(),
        1,
        "stderr: {fill_stderr}"
    );

    // 3. `batch --write` emits hint once, omitted under `--json` and `--quiet`.
    std::fs::write(&e, "fn e() -> i32 { 1 }\n").unwrap();
    let batch_jsonl = json!({
        "id": "b1",
        "op": "edit",
        "file": "e.rs",
        "instruction": "return 2"
    })
    .to_string();
    let batch_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["batch", "--write"])
        .write_stdin(format!("{batch_jsonl}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_stderr = String::from_utf8(batch_out.stderr).unwrap();
    assert_eq!(
        batch_stderr.matches(hint).count(),
        1,
        "stderr: {batch_stderr}"
    );

    std::fs::write(&e, "fn e() -> i32 { 1 }\n").unwrap();
    let batch_json = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["batch", "--write", "--json"])
        .write_stdin(format!("{batch_jsonl}\n"))
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8(batch_json.stderr).unwrap().contains(hint));

    // 4. `gen --output` emits hint once, omitted under `--quiet`, `--json`, and `--no-undo`.
    let gen_out = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "g.rs", "write g"])
        .assert()
        .success()
        .get_output()
        .clone();
    let gen_stderr = String::from_utf8(gen_out.stderr).unwrap();
    assert_eq!(gen_stderr.matches(hint).count(), 1, "stderr: {gen_stderr}");

    let gen_quiet = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "g.rs", "--quiet", "write g"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8(gen_quiet.stderr).unwrap().contains(hint));

    let gen_json = mercury(dir.path(), &cfg)
        .env("XDG_STATE_HOME", state_dir.path())
        .args(["gen", "--output", "g.rs", "--json", "write g"])
        .assert()
        .success()
        .get_output()
        .clone();
    assert!(!String::from_utf8(gen_json.stderr).unwrap().contains(hint));
}
