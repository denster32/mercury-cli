//! End-to-end tests: the real binary against a stub OpenAI-compatible server.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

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
    let by_id = |id: i64| {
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
    std::process::Command::new(env!("CARGO_BIN_EXE_mercury"))
        .current_dir(dir)
        .arg("--config")
        .arg(config)
        .args(extra_args)
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap()
}

fn send_json(stdin: &mut impl Write, msg: &Value) {
    writeln!(stdin, "{msg}").unwrap();
    stdin.flush().unwrap();
}

fn read_json(reader: &mut impl BufRead) -> Value {
    let mut line = String::new();
    let n = reader.read_line(&mut line).unwrap();
    assert!(n > 0, "unexpected EOF reading MCP stdout");
    serde_json::from_str(&line).unwrap()
}

#[test]
fn mcp_edit_verify_implies_write_and_rolls_back() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nupdated\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt","b.txt"],"instruction":"x","verify":"exit 7"}}}),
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
    let reply_val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply_val["result"]["isError"], true);
    assert_eq!(
        reply_val["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        reply_val["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        reply_val["result"]["structuredContent"]["files"][1]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "b\n"
    );

    // Passing verify without explicit write=true writes and keeps changes.
    let input_ok = json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","verify":"exit 0"}}}).to_string();
    let out_ok = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input_ok)
        .assert()
        .success()
        .get_output()
        .clone();
    let reply_ok: Value = serde_json::from_slice(&out_ok.stdout).unwrap();
    assert_eq!(reply_ok["result"]["isError"], false);
    assert_eq!(
        reply_ok["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "updated\n"
    );
}

#[test]
fn mcp_fill_supports_verify_context_files_and_max_tokens() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("m.py"),
        "def add(a, b):\n    # MERCURY:FILL return sum\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("ref.txt"), "REFERENCE_CONTEXT_TOKEN\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```python\nreturn a + b\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"m.py","context_files":["ref.txt"],"max_tokens":321,"verify":"exit 5"}}}),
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
    let list = replies.iter().find(|r| r["id"] == 1).unwrap();
    let fill_tool = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "mercury_fill")
        .unwrap();
    let props = &fill_tool["inputSchema"]["properties"];
    assert!(props.get("verify").is_some());
    assert!(props.get("context_files").is_some());
    assert!(props.get("max_tokens").is_some());

    let fill_fail = replies.iter().find(|r| r["id"] == 2).unwrap();
    assert_eq!(fill_fail["result"]["isError"], true);
    assert_eq!(
        fill_fail["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("m.py")).unwrap(),
        "def add(a, b):\n    # MERCURY:FILL return sum\n"
    );
    let req = stub.last();
    assert_eq!(req["max_tokens"], 321);
    assert!(user_prompt(&req).contains("REFERENCE_CONTEXT_TOKEN"));

    // Passing verify without write=true applies the fill.
    let input_ok = json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_fill","arguments":{"file":"m.py","context_files":["ref.txt"],"max_tokens":123,"verify":"exit 0"}}}).to_string();
    let out_ok = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(input_ok)
        .assert()
        .success()
        .get_output()
        .clone();
    let fill_ok: Value = serde_json::from_slice(&out_ok.stdout).unwrap();
    assert_eq!(fill_ok["result"]["isError"], false);
    assert_eq!(
        fill_ok["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("m.py")).unwrap(),
        "def add(a, b):\n    return a + b\n"
    );
}

#[test]
fn mcp_concurrent_ping_answers_while_mutating_edit_is_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "old\n").unwrap();

    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let started_tx = Arc::new(Mutex::new(Some(started_tx)));

    let stub = Stub::start(move |_, _| {
        if let Some(tx) = started_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_rx.lock().unwrap().recv();
        (200, reply("```\nnew\n```"))
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let mut child = spawn_mcp(dir.path(), &cfg, &["mcp"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    send_json(
        &mut stdin,
        &json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"x","write":true}}}),
    );
    // Wait until the edit request is actively blocked in the LLM call.
    started_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();

    send_json(&mut stdin, &json!({"jsonrpc":"2.0","id":2,"method":"ping"}));
    let first = read_json(&mut stdout);
    assert_eq!(
        first["id"], 2,
        "ping must answer immediately while mutating edit is in flight"
    );

    // Close stdin while edit is still in flight to verify EOF draining.
    drop(stdin);
    let _ = release_tx.send(());

    let second = read_json(&mut stdout);
    assert_eq!(second["id"], 1);
    assert_eq!(second["result"]["isError"], false);
    assert_eq!(
        second["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    let status = child.wait().unwrap();
    assert!(status.success());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "new\n"
    );
}

#[cfg(unix)]
#[test]
fn mcp_concurrent_mutating_edits_serialize_write_and_verify() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();

    // Barrier of 2 proves both mutating edits run LLM generation concurrently.
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let stub = Stub::start(move |req, _| {
        barrier.wait();
        let prompt = user_prompt(req);
        if prompt.contains("a.txt") {
            (200, reply("```\nA_BAD\n```"))
        } else {
            (200, reply("```\nB_GOOD\n```"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Each verify command atomically creates .verify-lock; if two verify phases ever
    // overlap, mkdir fails and writes .overlap-detected.
    let verify_fail =
        "if ! mkdir .verify-lock 2>/dev/null; then touch .overlap-detected; exit 9; fi; \
                       grep -q A_BAD a.txt && sleep 0.15; \
                       rmdir .verify-lock; exit 1";
    let verify_pass =
        "if ! mkdir .verify-lock 2>/dev/null; then touch .overlap-detected; exit 9; fi; \
                       grep -q B_GOOD b.txt && sleep 0.15; \
                       rmdir .verify-lock; exit 0";

    let mut child = spawn_mcp(dir.path(), &cfg, &["mcp"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    send_json(
        &mut stdin,
        &json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["a.txt"],"instruction":"edit a","verify":verify_fail}}}),
    );
    send_json(
        &mut stdin,
        &json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["b.txt"],"instruction":"edit b","verify":verify_pass}}}),
    );
    send_json(&mut stdin, &json!({"jsonrpc":"2.0","id":3,"method":"ping"}));
    drop(stdin);

    let r1 = read_json(&mut stdout);
    let r2 = read_json(&mut stdout);
    let r3 = read_json(&mut stdout);
    let status = child.wait().unwrap();
    assert!(status.success());

    assert_eq!(r1["id"], 3, "ping should complete first");
    let replies = [r1, r2, r3];
    let edit_a = replies.iter().find(|r| r["id"] == 1).unwrap();
    let edit_b = replies.iter().find(|r| r["id"] == 2).unwrap();

    assert!(
        !dir.path().join(".overlap-detected").exists(),
        "write/verify phases must never overlap"
    );
    assert_eq!(edit_a["result"]["isError"], true);
    assert_eq!(
        edit_a["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(edit_b["result"]["isError"], false);
    assert_eq!(
        edit_b["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "B_GOOD\n"
    );
}

#[test]
fn mcp_dual_budget_per_call_vs_session_cap() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("f1.txt"), "1\n").unwrap();
    std::fs::write(dir.path().join("f2.txt"), "2\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nok\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Each request costs $0.0002. With --max-cost 0.0001 and NO --session-max-cost:
    // separate tool calls succeed past cumulative spend, while a single multi-file call
    // still enforces the per-call cap.
    let mut child = spawn_mcp(
        dir.path(),
        &cfg,
        &["-j", "1", "--max-cost", "0.0001", "mcp"],
    );
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    for id in 1..=3 {
        send_json(
            &mut stdin,
            &json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}}),
        );
        let r = read_json(&mut stdout);
        assert_eq!(r["id"], id);
        assert_eq!(
            r["result"]["isError"], false,
            "call {id} should get a fresh per-call ledger"
        );
    }

    // A single call with 2 files still hits the per-call cap on file 2.
    send_json(
        &mut stdin,
        &json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_edit","arguments":{"files":["f1.txt","f2.txt"],"instruction":"x"}}}),
    );
    let r4 = read_json(&mut stdout);
    assert_eq!(r4["id"], 4);
    assert_eq!(r4["result"]["isError"], true);
    let err_str = r4["result"]["structuredContent"]["files"][1]["error"]
        .as_str()
        .unwrap_or("");
    assert!(
        err_str.contains("spend limit"),
        "expected per-call spend limit error, got: {err_str}"
    );
    drop(stdin);
    assert!(child.wait().unwrap().success());

    // Now configure --session-max-cost 0.0003: calls 1 ($0.0002) and 2 ($0.0004) run,
    // and call 3 is rejected by the shared session ledger.
    let mut child2 = spawn_mcp(
        dir.path(),
        &cfg,
        &[
            "-j",
            "1",
            "--max-cost",
            "0.0001",
            "mcp",
            "--session-max-cost",
            "0.0003",
        ],
    );
    let mut stdin2 = child2.stdin.take().unwrap();
    let mut stdout2 = BufReader::new(child2.stdout.take().unwrap());

    for id in 1..=2 {
        send_json(
            &mut stdin2,
            &json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}}),
        );
        let r = read_json(&mut stdout2);
        assert_eq!(r["id"], id);
        assert_eq!(r["result"]["isError"], false);
    }

    send_json(
        &mut stdin2,
        &json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{"prompt":"hi"}}}),
    );
    let r3 = read_json(&mut stdout2);
    assert_eq!(r3["id"], 3);
    assert_eq!(r3["result"]["isError"], true);
    let text = r3["result"]["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("spend limit"),
        "expected session spend limit error, got: {text}"
    );
    drop(stdin2);
    assert!(child2.wait().unwrap().success());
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
