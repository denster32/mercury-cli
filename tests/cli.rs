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

fn assert_mcp_schema_valid(name: &str, schema: &Value) {
    fn walk(name: &str, v: &Value) {
        match v {
            Value::Object(map) => {
                assert!(
                    !map.contains_key("$schema"),
                    "{name}: unexpected $schema in {map:?}"
                );
                assert!(
                    !map.contains_key("$defs"),
                    "{name}: unexpected $defs in {map:?}"
                );
                assert!(
                    !map.contains_key("definitions"),
                    "{name}: unexpected definitions in {map:?}"
                );
                assert!(
                    !map.contains_key("$ref"),
                    "{name}: dangling $ref in {map:?}"
                );
                if let Some(fmt) = map.get("format").and_then(Value::as_str) {
                    assert!(
                        !matches!(
                            fmt,
                            "uint32" | "uint64" | "float" | "double" | "int32" | "int64"
                        ),
                        "{name}: unsupported format `{fmt}`"
                    );
                }
                for child in map.values() {
                    walk(name, child);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    walk(name, item);
                }
            }
            _ => {}
        }
    }

    assert_eq!(
        schema["type"], "object",
        "{name}: top-level type must be object"
    );
    let props = schema["properties"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: missing properties object"));
    if let Some(req) = schema.get("required").and_then(Value::as_array) {
        for r in req {
            let key = r.as_str().unwrap();
            assert!(
                props.contains_key(key),
                "{name}: required key `{key}` missing from properties"
            );
        }
    }
    walk(name, schema);
}

#[test]
fn schema_parity_across_cli_schema_batch_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = write_config(dir.path(), "");

    // 1. `mercury schema` outputs batch_job and mcp_tools without needing a provider.
    let schema_out = mercury(dir.path(), &cfg)
        .arg("schema")
        .assert()
        .success()
        .get_output()
        .clone();
    let schema_doc: Value = serde_json::from_slice(&schema_out.stdout).unwrap();
    let schema_tools = schema_doc["mcp_tools"].as_object().unwrap();

    // 2. MCP `tools/list` emits the exact same `inputSchema` objects.
    let stub = Stub::start(|_, _| (200, reply("ok")));
    let stub_cfg = stub_config(dir.path(), &stub.url);
    let mcp_out = mercury(dir.path(), &stub_cfg)
        .arg("mcp")
        .write_stdin(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string())
        .assert()
        .success()
        .get_output()
        .clone();
    let mcp_reply: Value = serde_json::from_slice(&mcp_out.stdout).unwrap();
    let mcp_tools = mcp_reply["result"]["tools"].as_array().unwrap();
    assert_eq!(mcp_tools.len(), schema_tools.len());

    for tool in mcp_tools {
        let name = tool["name"].as_str().unwrap();
        let input_schema = &tool["inputSchema"];
        assert_mcp_schema_valid(name, input_schema);
        assert_eq!(
            input_schema, &schema_tools[name],
            "MCP tools/list schema diverged from `mercury schema` for {name}"
        );
    }

    // 3. `mercury schema batch-job` matches `batch::parse` validation and fields.
    let batch_schema_out = mercury(dir.path(), &cfg)
        .args(["schema", "batch-job"])
        .assert()
        .success()
        .get_output()
        .clone();
    let batch_job_schema: Value = serde_json::from_slice(&batch_schema_out.stdout).unwrap();
    assert_eq!(batch_job_schema, schema_doc["batch_job"]);

    let variants = batch_job_schema["oneOf"].as_array().unwrap();
    assert_eq!(variants.len(), 3);
    for variant in variants {
        let op = variant["properties"]["op"]["const"].as_str().unwrap();
        let props = variant["properties"].as_object().unwrap();
        for shared in ["id", "context_files", "max_tokens", "temperature"] {
            assert!(
                props.contains_key(shared),
                "batch_job `{op}` missing `{shared}`"
            );
        }
    }

    // Valid full-featured batch jobs for every op parse cleanly.
    let full_batch = [
        json!({"id":"e1","op":"edit","file":"a.rs","instruction":"x","lines":"1:2","context_files":["c.rs"],"max_tokens":128,"temperature":0.1}),
        json!({"id":"f1","op":"fill","file":"b.rs","marker":"M","hint":"h","context_files":["c.rs"],"max_tokens":128,"temperature":0.2}),
        json!({"id":"g1","op":"gen","prompt":"p","system":"s","context_files":["c.rs"],"code":true,"max_tokens":128,"temperature":0.3}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");
    assert_eq!(mercury::batch::parse(&full_batch).unwrap().len(), 3);

    // Missing required fields are rejected by batch::parse.
    assert!(mercury::batch::parse(r#"{"op":"edit","file":"a.rs"}"#).is_err());
    assert!(mercury::batch::parse(r#"{"op":"fill"}"#).is_err());
    assert!(mercury::batch::parse(r#"{"op":"gen"}"#).is_err());
}

#[test]
fn fill_supports_context_files_and_verify_rollback_cli_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    let original = "fn add(a: i32, b: i32) -> i32 {\n    // MERCURY:FILL return sum\n}\n";
    std::fs::write(dir.path().join("lib.rs"), original).unwrap();
    std::fs::write(dir.path().join("types.rs"), "pub type Num = i32;\n").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\na + b\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    // CLI fill with -c and failing --verify rolls back and exits 3.
    mercury(dir.path(), &cfg)
        .args([
            "fill",
            "lib.rs",
            "-c",
            "types.rs",
            "--max-tokens",
            "321",
            "--verify",
            "exit 5",
        ])
        .assert()
        .code(3);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("lib.rs")).unwrap(),
        original
    );
    let req = stub.last();
    assert!(user_prompt(&req).contains("pub type Num = i32;"));
    assert_eq!(req["max_tokens"], 321);

    // MCP mercury_fill with context_files, max_tokens, temperature, and verify rollback.
    let mcp_call = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mercury_fill",
            "arguments": {
                "file": "lib.rs",
                "context_files": ["types.rs"],
                "max_tokens": 222,
                "temperature": 0.25,
                "verify": "exit 6"
            }
        }
    });
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(mcp_call.to_string())
        .assert()
        .success()
        .get_output()
        .clone();
    let reply_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply_json["result"]["isError"], true);
    assert_eq!(
        reply_json["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        reply_json["result"]["structuredContent"]["files"][0]["reverted"],
        true
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("lib.rs")).unwrap(),
        original
    );
    let req = stub.last();
    assert!(user_prompt(&req).contains("pub type Num = i32;"));
    assert_eq!(req["max_tokens"], 222);
    assert!((req["temperature"].as_f64().unwrap() - 0.25).abs() < 1e-5);
}

#[test]
fn batch_verify_rolls_back_all_written_files_cli_and_mcp() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "orig_a\n").unwrap();
    std::fs::write(dir.path().join("b.txt"), "orig_b\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nchanged\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let jobs = [
        json!({"id":"1","op":"edit","file":"a.txt","instruction":"change"}),
        json!({"id":"2","op":"edit","file":"b.txt","instruction":"change"}),
        json!({"id":"3","op":"gen","prompt":"hi"}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let out = mercury(dir.path(), &cfg)
        .args(["batch", "--verify", "exit 9"])
        .write_stdin(jobs)
        .assert()
        .code(3)
        .get_output()
        .clone();
    let lines: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["id"], "1");
    assert_eq!(lines[0]["reverted"], true);
    assert_eq!(lines[0]["written"], false);
    assert_eq!(lines[1]["id"], "2");
    assert_eq!(lines[1]["reverted"], true);
    assert_eq!(lines[2]["id"], "3");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "orig_a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "orig_b\n"
    );

    // MCP mercury_batch with failing verify also rolls back every file.
    let mcp_call = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mercury_batch",
            "arguments": {
                "jobs": [
                    {"id":"1","op":"edit","file":"a.txt","instruction":"change"},
                    {"id":"2","op":"edit","file":"b.txt","instruction":"change"}
                ],
                "verify": "exit 8"
            }
        }
    });
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(mcp_call.to_string())
        .assert()
        .success()
        .get_output()
        .clone();
    let reply_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply_json["result"]["isError"], true);
    assert_eq!(
        reply_json["result"]["structuredContent"]["verify"]["passed"],
        false
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "orig_a\n"
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "orig_b\n"
    );
}

#[test]
fn batch_forwards_context_max_tokens_and_temperature() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.rs"), "fn a() {}\n").unwrap();
    std::fs::write(dir.path().join("b.rs"), "// MERCURY:FILL body\n").unwrap();
    std::fs::write(dir.path().join("ctx.rs"), "const CTX_MARKER: u8 = 42;\n").unwrap();

    let stub = Stub::start(|_, _| (200, reply("```rust\nfn ok() {}\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    let jobs = [
        json!({"id":"e","op":"edit","file":"a.rs","instruction":"x","context_files":["ctx.rs"],"max_tokens":111,"temperature":0.15}),
        json!({"id":"f","op":"fill","file":"b.rs","context_files":["ctx.rs"],"max_tokens":222}),
        json!({"id":"g","op":"gen","prompt":"hi","context_files":["ctx.rs"],"max_tokens":333,"temperature":0.45}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    mercury(dir.path(), &cfg)
        .args(["-j", "1", "-t", "0.3", "batch"])
        .write_stdin(jobs)
        .assert()
        .success();

    let reqs = stub.requests.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    for r in &reqs {
        assert!(user_prompt(r).contains("CTX_MARKER"));
    }
    assert_eq!(reqs[0]["max_tokens"], 111);
    assert!((reqs[0]["temperature"].as_f64().unwrap() - 0.15).abs() < 1e-5);
    assert_eq!(reqs[1]["max_tokens"], 222);
    assert!((reqs[1]["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-5);
    assert_eq!(reqs[2]["max_tokens"], 333);
    assert!((reqs[2]["temperature"].as_f64().unwrap() - 0.45).abs() < 1e-5);
}

#[test]
fn mcp_generate_forwards_max_tokens_and_temperature() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ctx.txt"), "CTX_GEN\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("done")));
    let cfg = stub_config(dir.path(), &stub.url);

    let call = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "mercury_generate",
            "arguments": {
                "prompt": "hello",
                "context_files": ["ctx.txt"],
                "max_tokens": 77,
                "temperature": 0.6
            }
        }
    });
    let out = mercury(dir.path(), &cfg)
        .arg("mcp")
        .write_stdin(call.to_string())
        .assert()
        .success()
        .get_output()
        .clone();
    let reply_json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply_json["result"]["isError"], false);
    let req = stub.last();
    assert!(user_prompt(&req).contains("CTX_GEN"));
    assert_eq!(req["max_tokens"], 77);
    assert!((req["temperature"].as_f64().unwrap() - 0.6).abs() < 1e-5);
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
            "key=null",
            "--extra",
            r#"nested={"a":null,"b":[1,null]}"#,
        ])
        .assert()
        .success();

    let req = stub.last();
    assert!(req.as_object().unwrap().contains_key("key"));
    assert_eq!(req["key"], Value::Null);
    assert_eq!(req["nested"], json!({"a": null, "b": [1, null]}));
}

#[test]
fn exit_codes_distinguish_total_failure_from_partial_and_truncation() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let stub = Stub::start(|_, _| {
        let mut r = reply("cut");
        r["choices"][0]["finish_reason"] = json!("length");
        (200, r)
    });
    let cfg = stub_config(dir.path(), &stub.url);

    // Total non-truncation failure on edit -> exit 1.
    mercury(dir.path(), &cfg)
        .args(["edit", "missing.txt", "-i", "x"])
        .assert()
        .code(1);

    // Total non-truncation failure on batch -> exit 1.
    mercury(dir.path(), &cfg)
        .arg("batch")
        .write_stdin(r#"{"op":"edit","file":"missing.txt","instruction":"x"}"#)
        .assert()
        .code(1);

    // Truncated batch job -> exit 4.
    mercury(dir.path(), &cfg)
        .arg("batch")
        .write_stdin(r#"{"op":"gen","prompt":"hi"}"#)
        .assert()
        .code(4);
}

#[test]
fn preview_mode_reports_unchanged_files() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("a.txt"), "same\n").unwrap();
    let stub = Stub::start(|_, _| (200, reply("```\nsame\n```")));
    let cfg = stub_config(dir.path(), &stub.url);

    mercury(dir.path(), &cfg)
        .args(["edit", "a.txt", "-i", "noop"])
        .assert()
        .success()
        .stdout("")
        .stderr(predicates::str::contains("no change to a.txt"));
}
