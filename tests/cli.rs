//! End-to-end tests: the real binary against a stub OpenAI-compatible server.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use assert_cmd::Command;
use serde_json::{json, Value};

type Handler = dyn Fn(&Value, usize) -> (u16, Value) + Send + Sync;

struct Stub {
    url: String,
    requests: Arc<Mutex<Vec<Value>>>,
}

impl Stub {
    fn start(handler: impl Fn(&Value, usize) -> (u16, Value) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        let handler: Arc<Handler> = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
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
                let mut body = vec![0; len];
                reader.read_exact(&mut body).ok();
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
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
            }
        });
        Self { url, requests }
    }

    fn start_concurrent(
        handler: impl Fn(&Value, usize) -> (u16, Value) + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        let handler: Arc<Handler> = Arc::new(handler);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let reqs = Arc::clone(&reqs);
                let handler = Arc::clone(&handler);
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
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
                    let mut body = vec![0; len];
                    reader.read_exact(&mut body).ok();
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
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
        Self { url, requests }
    }

    fn count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn last(&self) -> Value {
        self.requests.lock().unwrap().last().cloned().unwrap()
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

fn mercury(dir: &Path, config: &Path) -> Command {
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
    cmd.current_dir(dir)
        .arg("--config")
        .arg(config)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL");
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
    // Each call costs $0.0002; with -j1 the cap is hit after the first call.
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
        .code(4)
        .stderr(predicates::str::contains("spend limit"));
    assert_eq!(stub.count(), 1);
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
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 4, "notification must not get a reply");
    let by_id = |id: i64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == json!(id))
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
            "mercury_batch"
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

fn spawn_mcp(dir: &Path, config: &Path, extra_args: &[&str]) -> std::process::Child {
    let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_mercury"));
    cmd.current_dir(dir)
        .arg("--config")
        .arg(config)
        .args(extra_args)
        .arg("mcp")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    cmd.spawn().expect("spawn mercury mcp")
}

#[test]
fn mcp_and_cli_share_verify_and_lines_validation() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig_a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "orig_b\n").unwrap();
    std::fs::write(dir.path().join("f.py"), "x = 1\n# MERCURY:FILL add y\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nupdated\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // CLI rejects --lines with multiple files via the shared validator.
    mercury(dir.path(), &cfg)
        .args(["edit", "a.txt", "b.txt", "-i", "x", "--lines", "1:1"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("single file"));

    // MCP rejects multi-file `lines`, rejects conflicting write=false + verify,
    // and implies write=true when verify is set with write omitted (rolling back on failure).
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt","b.txt"],"instruction":"x","lines":"1:1"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":false,"verify":"exit 0"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","verify":"exit 7"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"f.py","verify":"exit 9"}}}),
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
    let by_id = |id: i64| -> &Value {
        replies
            .iter()
            .find(|r| r["id"] == json!(id))
            .unwrap_or_else(|| panic!("missing reply {id}: {replies:?}"))
    };

    assert_eq!(by_id(1)["result"]["isError"], true);
    assert!(by_id(1)["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("single file"));

    assert_eq!(by_id(2)["result"]["isError"], true);
    assert!(by_id(2)["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("conflicting"));

    assert_eq!(by_id(3)["result"]["isError"], true);
    assert_eq!(
        by_id(3)["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        by_id(3)["result"]["structuredContent"]["verify"]["exit_code"],
        7
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "orig_a\n"
    );

    assert_eq!(by_id(4)["result"]["isError"], true);
    assert_eq!(
        by_id(4)["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        by_id(4)["result"]["structuredContent"]["verify"]["exit_code"],
        9
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("f.py")).unwrap(),
        "x = 1\n# MERCURY:FILL add y\n"
    );

    // Passing verify with omitted write keeps changes on disk.
    #[cfg(unix)]
    {
        let pass_input = json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","verify":"grep -q updated a.txt"}}}).to_string();
        let out = mercury(dir.path(), &cfg)
            .arg("mcp")
            .write_stdin(pass_input)
            .assert()
            .success()
            .get_output()
            .clone();
        let r: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["result"]["isError"], false);
        assert_eq!(
            r["result"]["structuredContent"]["files"][0]["written"],
            true
        );
        assert_eq!(r["result"]["structuredContent"]["verify"]["passed"], true);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
            "updated\n"
        );
    }
}

#[test]
fn mcp_dual_budgets_per_call_refresh_and_session_cap() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nnew\n```")));

    // Part 1: max_cost_usd set ($0.0002 = 1 request), max_session_cost_usd unset.
    // Sequential calls each receive a fresh per-call budget without locking out the session.
    let cfg_per_call = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
max_cost_usd = 0.0002
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );
    let mut child = spawn_mcp(dir.path(), &cfg_per_call, &["-j", "1"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut send_and_read = |msg: Value| -> Value {
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    for id in 1..=3 {
        let r = send_and_read(
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}}),
        );
        assert_eq!(r["result"]["isError"], false, "call {id} should succeed");
        assert!(
            r["result"]["structuredContent"]
                .get("session_budget")
                .is_none(),
            "session_budget should not be set when max_session_cost_usd is unset"
        );
    }
    // A 2-file call with -j 1 hits the per-call budget on file 2.
    let over_call = send_and_read(
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt","b.txt"],"instruction":"x"}}}),
    );
    assert_eq!(over_call["result"]["isError"], true);
    let err_text = over_call["result"]["structuredContent"]["files"][1]["error"]
        .as_str()
        .unwrap();
    assert!(
        err_text.contains("per-call spend limit"),
        "expected per-call spend limit error, got: {err_text}"
    );
    // Next call still succeeds with a fresh per-call ledger!
    let after = send_and_read(
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}}),
    );
    assert_eq!(after["result"]["isError"], false);

    drop(stdin);
    assert!(child.wait().unwrap().success());

    // Part 2: max_session_cost_usd set ($0.0004 = 2 requests).
    let cfg_session = write_config(
        dir.path(),
        &format!(
            r#"default = "stub"
fallback = ["stub"]
max_cost_usd = 0.0005
max_session_cost_usd = 0.0004
[providers.stub]
base_url = "{}"
model = "stub-dllm"
price_in_per_mtok = 1.0
price_out_per_mtok = 2.0
"#,
            stub.url
        ),
    );
    let mut child = spawn_mcp(dir.path(), &cfg_session, &["-j", "1"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut send_and_read = |msg: Value| -> Value {
        writeln!(stdin, "{msg}").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };

    let r1 = send_and_read(
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}}),
    );
    assert_eq!(r1["result"]["isError"], false);
    let sb1 = &r1["result"]["structuredContent"]["session_budget"];
    assert!((sb1["spent_usd"].as_f64().unwrap() - 0.0002).abs() < 1e-6);
    assert!((sb1["remaining_usd"].as_f64().unwrap() - 0.0002).abs() < 1e-6);

    let r2 = send_and_read(
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}}),
    );
    assert_eq!(r2["result"]["isError"], false);
    let sb2 = &r2["result"]["structuredContent"]["session_budget"];
    assert!((sb2["spent_usd"].as_f64().unwrap() - 0.0004).abs() < 1e-6);
    assert!((sb2["remaining_usd"].as_f64().unwrap() - 0.0).abs() < 1e-6);

    let r3 = send_and_read(
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}}),
    );
    assert_eq!(r3["result"]["isError"], true);
    let msg3 = r3["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        msg3.contains("session spend limit") && msg3.contains("max_session_cost_usd"),
        "expected session budget error, got: {msg3}"
    );

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn mcp_ping_responds_immediately_during_slow_tool_call() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let stub = Stub::start_concurrent(|_, _| {
        thread::sleep(Duration::from_millis(500));
        (200, reply("```\nb\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = spawn_mcp(dir.path(), &cfg, &[]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x"}}})
    )
    .unwrap();
    stdin.flush().unwrap();

    thread::sleep(Duration::from_millis(50));
    let ping_started = Instant::now();
    writeln!(stdin, "{}", json!({"jsonrpc":"2.0","id":2,"method":"ping"})).unwrap();
    stdin.flush().unwrap();

    let mut line1 = String::new();
    stdout.read_line(&mut line1).unwrap();
    let ping_elapsed = ping_started.elapsed();
    let reply1: Value = serde_json::from_str(&line1).unwrap();
    assert_eq!(reply1["id"], 2, "ping must return before slow tools/call");
    assert!(
        ping_elapsed < Duration::from_millis(100),
        "ping took {:?}, expected < 100ms",
        ping_elapsed
    );

    let mut line2 = String::new();
    stdout.read_line(&mut line2).unwrap();
    let reply2: Value = serde_json::from_str(&line2).unwrap();
    assert_eq!(reply2["id"], 1);
    assert_eq!(reply2["result"]["isError"], false);

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn mcp_workspace_locks_disjoint_parallel_and_overlapping_or_verify_serialized() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();

    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let a_clone = Arc::clone(&active);
    let m_clone = Arc::clone(&max_active);
    let stub = Stub::start_concurrent(move |_, _| {
        let cur = a_clone.fetch_add(1, Ordering::SeqCst) + 1;
        m_clone.fetch_max(cur, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(200));
        a_clone.fetch_sub(1, Ordering::SeqCst);
        (200, reply("```\nupdated\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = spawn_mcp(dir.path(), &cfg, &[]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut read_n = |n: usize| -> Vec<Value> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut line = String::new();
            stdout.read_line(&mut line).unwrap();
            out.push(serde_json::from_str(&line).unwrap());
        }
        out
    };

    // 1. Disjoint file writes run concurrently.
    max_active.store(0, Ordering::SeqCst);
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":true}}})
    )
    .unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["b.txt"],"instruction":"x","write":true}}})
    )
    .unwrap();
    stdin.flush().unwrap();
    let res = read_n(2);
    assert!(res.iter().all(|r| r["result"]["isError"] == false));
    assert!(
        max_active.load(Ordering::SeqCst) >= 2,
        "disjoint file writes should overlap concurrently"
    );

    // 2. Overlapping file writes serialize cleanly.
    max_active.store(0, Ordering::SeqCst);
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":true}}})
    )
    .unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"y","write":true}}})
    )
    .unwrap();
    stdin.flush().unwrap();
    let res = read_n(2);
    assert!(res.iter().all(|r| r["result"]["isError"] == false));
    assert_eq!(
        max_active.load(Ordering::SeqCst),
        1,
        "overlapping file writes must serialize"
    );

    // 3. Verified write holds exclusive workspace lock against disjoint plain write.
    max_active.store(0, Ordering::SeqCst);
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","verify":"exit 0"}}})
    )
    .unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["b.txt"],"instruction":"y","write":true}}})
    )
    .unwrap();
    stdin.flush().unwrap();
    let res = read_n(2);
    assert!(res.iter().all(|r| r["result"]["isError"] == false));
    assert_eq!(
        max_active.load(Ordering::SeqCst),
        1,
        "verify run must hold exclusive workspace lock"
    );

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[cfg(unix)]
#[test]
fn mcp_cancellation_aborts_task_kills_verify_and_suppresses_reply() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "before\n").unwrap();
    let pid_file = dir.path().join("verify.pid");
    let stub = Stub::start_concurrent(|_, _| (200, reply("```\nafter\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = spawn_mcp(dir.path(), &cfg, &[]);
    let mut stdin = child.stdin.take().unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());

    let verify_cmd = format!("echo $$ > {}; exec sleep 30", pid_file.display());
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","verify":verify_cmd}}})
    )
    .unwrap();
    stdin.flush().unwrap();

    // Wait for the verify subprocess to start and record its PID.
    let deadline = Instant::now() + Duration::from_secs(5);
    let pid: String = loop {
        if let Ok(s) = std::fs::read_to_string(&pid_file) {
            let trimmed = s.trim().to_string();
            if !trimmed.is_empty() {
                break trimmed;
            }
        }
        assert!(Instant::now() < deadline, "verify subprocess did not start");
        thread::sleep(Duration::from_millis(20));
    };

    // Confirm verify process is alive before cancellation.
    assert!(std::process::Command::new("kill")
        .args(["-0", &pid])
        .status()
        .unwrap()
        .success());

    // Cancel request 10, then send ping (id 11) and close stdin.
    let cancel_started = Instant::now();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":10,"reason":"user cancelled"}})
    )
    .unwrap();
    writeln!(
        stdin,
        "{}",
        json!({"jsonrpc":"2.0","id":11,"method":"ping"})
    )
    .unwrap();
    stdin.flush().unwrap();
    drop(stdin);

    let replies: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect();
    assert!(child.wait().unwrap().success());
    assert!(
        cancel_started.elapsed() < Duration::from_secs(3),
        "server should exit promptly after cancelling sleep 30"
    );

    assert_eq!(
        replies.len(),
        1,
        "cancelled request must not emit a reply: {replies:?}"
    );
    assert_eq!(replies[0]["id"], 11);

    // Confirm the verify subprocess was killed via kill_on_drop(true).
    let kill_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let alive = std::process::Command::new("kill")
            .args(["-0", &pid])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success();
        if !alive {
            break;
        }
        assert!(
            Instant::now() < kill_deadline,
            "verify subprocess {pid} survived cancellation"
        );
        thread::sleep(Duration::from_millis(25));
    }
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
