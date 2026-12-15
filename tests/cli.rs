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

    fn count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn last(&self) -> Value {
        self.requests.lock().unwrap().last().cloned().unwrap()
    }

    fn all(&self) -> Vec<Value> {
        self.requests.lock().unwrap().clone()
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
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "mercury");
    let tools: Vec<&str> = replies[1]["result"]["tools"]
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
    assert_eq!(replies[2]["result"]["isError"], false);
    assert_eq!(
        replies[2]["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(replies[3]["error"]["code"], -32601);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "b\n"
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
fn fill_supports_context_max_tokens_and_verify_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let orig = "def add(a, b):\n    # MERCURY:FILL return sum\n";
    std::fs::write(dir.path().join("m.py"), orig).unwrap();
    std::fs::write(dir.path().join("types.py"), "TYPE_SENTINEL = int\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```python\nreturn a + b\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // Failed verify rolls back the file and exits with 3.
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "m.py",
            "-c",
            "types.py",
            "--max-tokens",
            "321",
            "--verify",
            "exit 9",
        ])
        .assert()
        .code(3);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("m.py")).unwrap(),
        orig
    );
    let req = stub.last();
    assert!(user_prompt(&req).contains("TYPE_SENTINEL"));
    assert_eq!(req["max_tokens"], 321);

    // Passing verify keeps the filled file.
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "m.py",
            "-c",
            "types.py",
            "--max-tokens",
            "321",
            "--verify",
            "exit 0",
        ])
        .assert()
        .success();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("m.py")).unwrap(),
        "def add(a, b):\n    return a + b\n"
    );
}

#[test]
fn batch_supports_per_job_context_sampling_global_temp_and_verify_rollback() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "old_a\n").unwrap();
    std::fs::write(
        dir.path().join("b.py"),
        "def f():\n    # MERCURY:FILL body\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("ref_a.txt"), "CTX_A\n").unwrap();
    std::fs::write(dir.path().join("ref_b.txt"), "CTX_B\n").unwrap();
    std::fs::write(dir.path().join("ref_g.txt"), "CTX_G\n").unwrap();

    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("a.txt") {
            (200, reply("```\nnew_a\n```"))
        } else if p.contains("b.py") {
            (200, reply("```python\nreturn 42\n```"))
        } else {
            (200, reply("gen_out"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);
    let jobs = r#"{"id":"e","op":"edit","file":"a.txt","instruction":"update","context":["ref_a.txt"],"max_tokens":111,"temperature":0.25}
{"id":"f","op":"fill","file":"b.py","context_files":["ref_b.txt"],"max_tokens":222,"temperature":0.125}
{"id":"g","op":"gen","prompt":"say hi","context":["ref_g.txt"],"max_tokens":333}"#;

    let out = mercury(dir.path(), &cfg)
        .args(["-j", "1", "-t", "0.5", "batch", "--verify", "exit 5"])
        .write_stdin(jobs)
        .assert()
        .code(3)
        .get_output()
        .clone();

    // Both written files must be rolled back.
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "old_a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.py")).unwrap(),
        "def f():\n    # MERCURY:FILL body\n"
    );

    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["id"], "e");
    assert_eq!(lines[0]["written"], false);
    assert_eq!(lines[0]["reverted"], true);
    assert_eq!(lines[1]["id"], "f");
    assert_eq!(lines[1]["written"], false);
    assert_eq!(lines[1]["reverted"], true);
    assert_eq!(lines[2]["id"], "g");
    assert_eq!(lines[2]["output"], "gen_out");
    assert_eq!(lines[3]["ok"], false);
    assert_eq!(lines[3]["verify"]["passed"], false);

    // Check forwarded per-job context, max_tokens, and temperature (including global -t on gen).
    let reqs = stub.all();
    assert_eq!(reqs.len(), 3);
    assert!(user_prompt(&reqs[0]).contains("CTX_A"));
    assert_eq!(reqs[0]["max_tokens"], 111);
    assert_eq!(reqs[0]["temperature"], 0.25);

    assert!(user_prompt(&reqs[1]).contains("CTX_B"));
    assert_eq!(reqs[1]["max_tokens"], 222);
    assert_eq!(reqs[1]["temperature"], 0.125);

    assert!(user_prompt(&reqs[2]).contains("CTX_G"));
    assert_eq!(reqs[2]["max_tokens"], 333);
    assert_eq!(reqs[2]["temperature"], 0.5);
}

#[test]
fn mcp_parity_across_edit_fill_generate_and_batch() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "old_a\n").unwrap();
    std::fs::write(
        dir.path().join("b.py"),
        "def g():\n    # MERCURY:FILL impl\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("ctx.txt"), "MCP_CTX\n").unwrap();

    let stub = Stub::start(|req, _| {
        let p = user_prompt(req);
        if p.contains("a.txt") {
            (200, reply("```\nnew_a\n```"))
        } else if p.contains("b.py") {
            (200, reply("```python\nreturn 7\n```"))
        } else {
            (200, reply("hello_mcp"))
        }
    });
    let cfg = stub_config(dir.path(), &stub.url);

    let input = [
        json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        // mercury_fill with verify (no explicit write -> verify implies write=true), context_files, max_tokens, temperature; verify fails -> rollback
        json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"mercury_fill","arguments":{
            "file":"b.py","context_files":["ctx.txt"],"max_tokens":444,"temperature":0.25,"verify":"exit 4"
        }}}),
        // mercury_generate with max_tokens, temperature, context_files
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"mercury_generate","arguments":{
            "prompt":"greet","context_files":["ctx.txt"],"max_tokens":555,"temperature":0.5
        }}}),
        // mercury_edit with verify (no explicit write -> implies write=true) passing
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"mercury_edit","arguments":{
            "files":["a.txt"],"instruction":"change","max_tokens":666,"temperature":0.125,"verify":"exit 0"
        }}}),
        // mercury_batch with verify (no explicit write -> implies write=true) failing -> rolls back b.py
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"mercury_batch","arguments":{
            "jobs":[
                {"id":"bf","op":"fill","file":"b.py","context":["ctx.txt"],"max_tokens":200,"temperature":0.0},
                {"id":"bg","op":"gen","prompt":"hi","max_tokens":100,"temperature":0.75}
            ],
            "verify":"exit 6"
        }}}),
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
    assert_eq!(replies.len(), 5);

    // tools/list schemas expose the unified fields.
    let tools = replies[0]["result"]["tools"].as_array().unwrap();
    for tool in tools {
        let props = &tool["inputSchema"]["properties"];
        match tool["name"].as_str().unwrap() {
            "mercury_edit" | "mercury_fill" => {
                assert!(props.get("context_files").is_some());
                assert!(props.get("max_tokens").is_some());
                assert!(props.get("temperature").is_some());
                assert!(props.get("verify").is_some());
                assert!(props.get("verify_timeout").is_some());
            }
            "mercury_generate" => {
                assert!(props.get("context_files").is_some());
                assert!(props.get("max_tokens").is_some());
                assert!(props.get("temperature").is_some());
            }
            "mercury_batch" => {
                assert!(props.get("write").is_some());
                assert!(props.get("verify").is_some());
                assert!(props.get("verify_timeout").is_some());
            }
            other => panic!("unexpected tool {other}"),
        }
    }

    // id 2: mercury_fill failed verify -> isError true, reverted true, file untouched.
    assert_eq!(replies[1]["result"]["isError"], true);
    assert_eq!(
        replies[1]["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        replies[1]["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.py")).unwrap(),
        "def g():\n    # MERCURY:FILL impl\n"
    );

    // id 3: mercury_generate succeeded.
    assert_eq!(replies[2]["result"]["isError"], false);
    assert_eq!(
        replies[2]["result"]["structuredContent"]["output"],
        "hello_mcp"
    );

    // id 4: mercury_edit verify implied write=true and passed.
    assert_eq!(replies[3]["result"]["isError"], false);
    assert_eq!(
        replies[3]["result"]["structuredContent"]["files"][0]["written"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "new_a\n"
    );

    // id 5: mercury_batch verify implied write=true, failed -> rolled back b.py.
    assert_eq!(replies[4]["result"]["isError"], true);
    assert_eq!(
        replies[4]["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        replies[4]["result"]["structuredContent"]["results"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.py")).unwrap(),
        "def g():\n    # MERCURY:FILL impl\n"
    );

    // Inspect stub requests for forwarded max_tokens, temperature, context_files.
    let reqs = stub.all();
    assert_eq!(reqs.len(), 5);
    assert!(user_prompt(&reqs[0]).contains("MCP_CTX"));
    assert_eq!(reqs[0]["max_tokens"], 444);
    assert_eq!(reqs[0]["temperature"], 0.25);

    assert!(user_prompt(&reqs[1]).contains("MCP_CTX"));
    assert_eq!(reqs[1]["max_tokens"], 555);
    assert_eq!(reqs[1]["temperature"], 0.5);

    assert_eq!(reqs[2]["max_tokens"], 666);
    assert_eq!(reqs[2]["temperature"], 0.125);
}

#[test]
fn total_non_truncation_failure_returns_exit_code_1_across_edit_fill_and_batch() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (400, json!({"error": "bad request"})));
    let cfg = stub_config(dir.path(), &stub.url);

    // edit: missing file -> total non-truncation failure -> exit 1
    mercury(dir.path(), &cfg)
        .args(["edit", "missing.txt", "-i", "x"])
        .assert()
        .code(1);

    // fill: missing marker -> total non-truncation failure -> exit 1
    std::fs::write(dir.path().join("no_marker.rs"), "fn main() {}\n").unwrap();
    mercury(dir.path(), &cfg)
        .args(["fill", "no_marker.rs"])
        .assert()
        .code(1);

    // batch: all jobs fail without truncation -> exit 1
    let jobs = r#"{"id":"1","op":"edit","file":"missing.txt","instruction":"x"}
{"id":"2","op":"gen","prompt":"hi"}"#;
    mercury(dir.path(), &cfg)
        .args(["batch"])
        .write_stdin(jobs)
        .assert()
        .code(1);
}

#[test]
fn batch_truncation_only_failure_returns_exit_code_4() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| {
        let mut r = reply("half");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["batch"])
        .write_stdin(r#"{"id":"g","op":"gen","prompt":"hi"}"#)
        .assert()
        .code(4);
}

#[test]
fn preview_mode_reports_no_change_on_stderr() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("same.txt"), "unchanged\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nunchanged\n```")));
    let cfg = stub_config(dir.path(), &stub.url);
    mercury(dir.path(), &cfg)
        .args(["edit", "same.txt", "-i", "noop"])
        .assert()
        .success()
        .stdout("")
        .stderr(predicates::str::contains("mercury: no change to same.txt"));
}

#[test]
fn extra_preserves_json_null_and_nested_values_and_rejects_malformed() {
    let dir = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let cfg = stub_config(dir.path(), &stub.url);

    mercury(dir.path(), &cfg)
        .args([
            "gen",
            "hi",
            "--extra",
            "key=null",
            "--extra",
            r#"nested={"a":null,"b":[1,"two"]}"#,
        ])
        .assert()
        .success();
    let req = stub.last();
    assert_eq!(req["key"], Value::Null);
    assert_eq!(req["nested"], json!({"a": null, "b": [1, "two"]}));

    // Malformed --extra entries are rejected.
    mercury(dir.path(), &cfg)
        .args(["gen", "hi", "--extra", "=value"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("non-empty KEY"));

    mercury(dir.path(), &cfg)
        .args(["gen", "hi", "--extra", "bad={not_json"])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("invalid JSON"));
}

#[cfg(unix)]
#[test]
fn interactive_tty_stdin_fails_fast_with_exit_code_2() {
    let python = std::process::Command::new("python3")
        .arg("--version")
        .output();
    if python.is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");
    let bin = assert_cmd::cargo::cargo_bin!("mercury");

    let script = r#"
import os, pty, select, subprocess, sys
master, slave = pty.openpty()
proc = subprocess.Popen(sys.argv[1:], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
os.close(slave)
try:
    out, err = proc.communicate(timeout=5)
finally:
    os.close(master)
sys.stderr.buffer.write(err)
sys.exit(proc.returncode)
"#;

    for args in [
        vec!["--config", cfg.to_str().unwrap(), "gen"],
        vec!["--config", cfg.to_str().unwrap(), "gen", "-"],
        vec![
            "--config",
            cfg.to_str().unwrap(),
            "edit",
            "a.txt",
            "-i",
            "-",
        ],
        vec!["--config", cfg.to_str().unwrap(), "batch"],
    ] {
        let out = std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(bin)
            .args(&args)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {:?}, stderr={}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
