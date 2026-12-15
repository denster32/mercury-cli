//! End-to-end tests: the real binary against a stub OpenAI-compatible server.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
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
                let reqs = reqs.clone();
                let handler = handler.clone();
                thread::spawn(move || {
                    let Ok(cloned) = stream.try_clone() else {
                        return;
                    };
                    let mut reader = BufReader::new(cloned);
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
    let by_id: HashMap<i64, Value> = replies
        .into_iter()
        .map(|r| (r["id"].as_i64().unwrap(), r))
        .collect();
    assert_eq!(by_id[&1]["result"]["serverInfo"]["name"], "mercury");
    let tools: Vec<&str> = by_id[&2]["result"]["tools"]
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
    assert_eq!(by_id[&3]["result"]["isError"], false);
    assert_eq!(
        by_id[&3]["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(by_id[&4]["error"]["code"], -32601);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "b\n"
    );
}

#[test]
fn mcp_concurrent_dispatch_latency_and_control_responsiveness() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        thread::sleep(Duration::from_millis(250));
        (200, reply("generated"))
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p1"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p2"}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p3"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p4"}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"ping"}),
        json!({"jsonrpc":"2.0","id":6,"method":"tools/list"}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let started = Instant::now();
    let out = mercury(dir.path(), &cfg)
        .args(["-j", "4", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let elapsed = started.elapsed();

    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(replies.len(), 6);

    // Control requests (ping=5, tools/list=6) must not wait behind 250ms tool calls.
    let order: Vec<i64> = replies.iter().map(|r| r["id"].as_i64().unwrap()).collect();
    let pos = |id: i64| order.iter().position(|&x| x == id).unwrap();
    let last_tool_pos = [1, 2, 3, 4].into_iter().map(pos).max().unwrap();
    assert!(
        pos(5) < last_tool_pos && pos(6) < last_tool_pos,
        "control methods should return before slow tool calls finish; reply order: {order:?}"
    );

    // Four 250ms calls run in parallel (~260ms) rather than sequentially (>1000ms).
    assert!(
        elapsed < Duration::from_millis(800),
        "expected parallel MCP dispatch (<800ms), took {elapsed:?}"
    );

    let by_id: HashMap<i64, Value> = replies
        .into_iter()
        .map(|r| (r["id"].as_i64().unwrap(), r))
        .collect();
    for id in 1..=4 {
        assert_eq!(by_id[&id]["result"]["isError"], false);
        assert_eq!(
            by_id[&id]["result"]["structuredContent"]["output"],
            "generated"
        );
    }
    assert_eq!(by_id[&5]["result"], json!({}));
    assert_eq!(by_id[&6]["result"]["tools"].as_array().unwrap().len(), 4);
}

#[test]
fn mcp_same_file_writes_serialize_without_lost_updates() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "base\n").unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        thread::sleep(Duration::from_millis(80));
        let has_first = prompt.contains("FIRST_LINE");
        let has_second = prompt.contains("SECOND_LINE");
        let next = if prompt.contains("ADD_FIRST") {
            if has_second {
                "base\nSECOND_LINE\nFIRST_LINE\n"
            } else {
                "base\nFIRST_LINE\n"
            }
        } else if has_first {
            "base\nFIRST_LINE\nSECOND_LINE\n"
        } else {
            "base\nSECOND_LINE\n"
        };
        (200, reply(&format!("```\n{next}```")))
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"ADD_FIRST","write":true}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["./a.txt"],"instruction":"ADD_SECOND","write":true}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "4", "mcp"])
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
    }
    let final_content = std::fs::read_to_string(dir.path().join("a.txt")).unwrap();
    assert!(
        final_content.contains("FIRST_LINE") && final_content.contains("SECOND_LINE"),
        "expected both serialized edits to be preserved, got:\n{final_content}"
    );
}

#[test]
fn mcp_verify_rollback_isolated_from_concurrent_writes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig_a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "orig_b\n").unwrap();
    let stub = Stub::start(|req, _| {
        let prompt = user_prompt(req);
        thread::sleep(Duration::from_millis(60));
        if prompt.contains("MAKE_BROKEN") {
            (200, reply("```\nbroken_a\n```"))
        } else if prompt.contains("MAKE_CLEAN_A") {
            (200, reply("```\nclean_a\n```"))
        } else {
            (200, reply("```\nupdated_b\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"MAKE_BROKEN","write":true,"verify":"exit 7"}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"MAKE_CLEAN_A","write":true}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["b.txt"],"instruction":"MAKE_B","write":true}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "4", "mcp"])
        .write_stdin(input)
        .assert()
        .success()
        .get_output()
        .clone();
    let replies: HashMap<i64, Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .map(|r| (r["id"].as_i64().unwrap(), r))
        .collect();
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[&1]["result"]["isError"], true);
    assert_eq!(
        replies[&1]["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(replies[&2]["result"]["isError"], false);
    assert_eq!(replies[&3]["result"]["isError"], false);

    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "clean_a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "updated_b\n"
    );
}

#[test]
fn mcp_shared_permits_bound_nested_concurrency() {
    let dir = tempfile::tempdir().unwrap();
    for n in 0..4 {
        std::fs::write(dir.path().join(format!("f{n}.txt")), "old\n").unwrap();
    }
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let active_c = Arc::clone(&active);
    let peak_c = Arc::clone(&peak);
    let stub = Stub::start(move |_, _| {
        let now = active_c.fetch_add(1, Ordering::SeqCst) + 1;
        peak_c.fetch_max(now, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(80));
        active_c.fetch_sub(1, Ordering::SeqCst);
        (200, reply("```\nnew\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["f0.txt","f1.txt","f2.txt","f3.txt"],"instruction":"x","write":false}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_batch","arguments":{"jobs":[{"op":"edit","file":"f0.txt","instruction":"x"},{"op":"edit","file":"f1.txt","instruction":"x"},{"op":"gen","prompt":"p1"},{"op":"gen","prompt":"p2"}],"write":false}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p3"}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"p4"}}}),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "2", "mcp"])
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
    for r in &replies {
        assert_eq!(r["result"]["isError"], false);
    }
    assert_eq!(stub.count(), 10);
    let max_seen = peak.load(Ordering::SeqCst);
    assert!(
        max_seen <= 2,
        "simultaneous upstream HTTP requests exceeded concurrency=2: peak={max_seen}"
    );
    assert!(
        max_seen >= 2,
        "expected concurrent requests up to permit bound 2, peak={max_seen}"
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
