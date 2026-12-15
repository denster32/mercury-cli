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

fn clean_mercury(dir: &Path, xdg: &Path) -> Command {
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("mercury");
    cmd.current_dir(dir)
        .env("HOME", xdg)
        .env("XDG_CONFIG_HOME", xdg)
        .env_remove("MERCURY_CONFIG")
        .env_remove("MERCURY_PROVIDER")
        .env_remove("MERCURY_MODEL")
        .env_remove("MERCURY_LOCAL_URL")
        .env_remove("MERCURY_LOCAL_MODEL")
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY");
    cmd
}

#[test]
fn init_then_doctor_keeps_local_not_configured() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = tempfile::tempdir().unwrap();

    clean_mercury(dir.path(), xdg.path())
        .arg("init")
        .assert()
        .success();

    let out = clean_mercury(dir.path(), xdg.path())
        .args(["doctor", "--json"])
        .assert()
        .code(1)
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let config_files = v["config_files"].as_array().unwrap();
    assert!(
        config_files
            .iter()
            .any(|p| p.as_str().unwrap_or("").ends_with(".mercury.toml")),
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
fn partial_zenmux_override_preserves_pricing_and_enforces_max_cost() {
    let dir = tempfile::tempdir().unwrap();
    for n in 0..2 {
        std::fs::write(dir.path().join(format!("f{n}.txt")), "x\n").unwrap();
    }
    let stub = Stub::start(|_, _| {
        (
            200,
            json!({
                "model": "inclusionai/llada2.1-flash",
                "choices": [{ "message": { "role": "assistant", "content": "```\ny\n```" }, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 100000, "completion_tokens": 50000 }
            }),
        )
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            "[providers.zenmux]\nbase_url = \"{}\"\ntimeout_secs = 60\n",
            stub.url
        ),
    );
    // Built-in zenmux pricing ($0.28/$2.85 per Mtok) yields $0.1705 for 100k in + 50k out,
    // which exceeds --max-cost 0.10 after the first call.
    mercury(dir.path(), &cfg)
        .env("ZENMUX_API_KEY", "test-key")
        .args([
            "-j",
            "1",
            "--max-cost",
            "0.10",
            "--provider",
            "zenmux",
            "edit",
            "f0.txt",
            "f1.txt",
            "-i",
            "x",
        ])
        .assert()
        .code(4)
        .stderr(predicates::str::contains("spend limit"));
    assert_eq!(stub.count(), 1);
    assert_eq!(stub.last()["model"], "inclusionai/llada2.1-flash");
}

#[test]
fn layered_global_and_project_config_merge_preserves_overrides_and_pricing() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = tempfile::tempdir().unwrap();
    let stub = Stub::start(|_, _| (200, reply("ok")));

    let global_dir = xdg.path().join("mercury");
    std::fs::create_dir_all(&global_dir).unwrap();
    std::fs::write(
        global_dir.join("config.toml"),
        format!(
            "[providers.zenmux]\nbase_url = \"{}\"\ntimeout_secs = 60\n",
            stub.url
        ),
    )
    .unwrap();
    std::fs::write(
        dir.path().join(".mercury.toml"),
        "[providers.zenmux]\nextra = { steps = 32 }\n",
    )
    .unwrap();

    let out = clean_mercury(dir.path(), xdg.path())
        .env("ZENMUX_API_KEY", "test-key")
        .args(["--json", "--provider", "zenmux", "gen", "hi"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(stub.last()["steps"], 32);
    assert_eq!(stub.last()["model"], "inclusionai/llada2.1-flash");
    assert!(
        v["meta"]["usage"]["cost_usd"].as_f64().unwrap_or(0.0) > 0.0,
        "expected built-in zenmux pricing to be preserved"
    );

    let doc = clean_mercury(dir.path(), xdg.path())
        .env("ZENMUX_API_KEY", "test-key")
        .args(["--json", "--provider", "zenmux", "doctor"])
        .assert()
        .success()
        .get_output()
        .clone();
    let dv: Value = serde_json::from_slice(&doc.stdout).unwrap();
    let files = dv["config_files"].as_array().unwrap();
    assert_eq!(files.len(), 2);
}

#[test]
fn providers_reports_local_readiness_and_honors_flags() {
    let dir = tempfile::tempdir().unwrap();
    let xdg = tempfile::tempdir().unwrap();

    let text = clean_mercury(dir.path(), xdg.path())
        .arg("providers")
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8(text.stdout).unwrap();
    assert!(stdout.contains("not configured"), "{stdout}");

    let out = clean_mercury(dir.path(), xdg.path())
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
    assert_eq!(local["status"], "not_configured");

    let with_env = clean_mercury(dir.path(), xdg.path())
        .env("MERCURY_LOCAL_URL", "http://127.0.0.1:30000/v1")
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&with_env.stdout).unwrap();
    let local = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "local")
        .unwrap();
    assert_eq!(local["ready"], true);
    assert_eq!(local["status"], "ready");

    let cfg = write_config(dir.path(), "[providers.local]\ntimeout_secs = 60\n");
    let with_cfg = mercury(dir.path(), &cfg)
        .args(["--json", "providers"])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&with_cfg.stdout).unwrap();
    let local = v["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"] == "local")
        .unwrap();
    assert_eq!(local["ready"], true);
    assert_eq!(local["status"], "ready");

    let filtered = clean_mercury(dir.path(), xdg.path())
        .args([
            "--json",
            "--provider",
            "zenmux",
            "--model",
            "custom-model",
            "providers",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let v: Value = serde_json::from_slice(&filtered.stdout).unwrap();
    let providers = v["providers"].as_array().unwrap();
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0]["name"], "zenmux");
    assert_eq!(providers[0]["model"], "custom-model");
}

#[test]
fn doctor_honors_global_flags_and_probes_concurrently() {
    let dir = tempfile::tempdir().unwrap();
    let delay = std::time::Duration::from_millis(300);
    let s1 = Stub::start(move |_, _| {
        thread::sleep(delay);
        (200, reply("ok"))
    });
    let s2 = Stub::start(move |_, _| {
        thread::sleep(delay);
        (200, reply("ok"))
    });
    let cfg = write_config(
        dir.path(),
        &format!(
            r#"default = "auto"
fallback = ["a", "b"]
[providers.a]
base_url = "{}"
model = "model-a"
[providers.b]
base_url = "{}"
model = "model-b"
"#,
            s1.url, s2.url
        ),
    );

    // Targeted check honors --provider, --model, and --extra, and skips other providers.
    let targeted = mercury(dir.path(), &cfg)
        .args([
            "doctor",
            "--provider",
            "a",
            "--model",
            "custom-model",
            "--extra",
            "steps=16",
            "--json",
        ])
        .assert()
        .success()
        .get_output()
        .clone();
    let tv: Value = serde_json::from_slice(&targeted.stdout).unwrap();
    assert_eq!(tv["config_files"], json!([cfg.display().to_string()]));
    let providers = tv["providers"].as_array().unwrap();
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0]["name"], "a");
    assert_eq!(providers[0]["model"], "custom-model");
    assert_eq!(providers[0]["status"], "ok");
    assert_eq!(s1.count(), 1);
    assert_eq!(s2.count(), 0);
    assert_eq!(s1.last()["model"], "custom-model");
    assert_eq!(s1.last()["steps"], 16);

    // Multi-provider doctor probes ready providers concurrently (two 300ms stubs < 550ms).
    let start = std::time::Instant::now();
    let all = mercury(dir.path(), &cfg)
        .env_remove("ZENMUX_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .args(["doctor", "--json"])
        .assert()
        .success()
        .get_output()
        .clone();
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(550),
        "expected concurrent probes (<550ms), took {elapsed:?}"
    );
    let av: Value = serde_json::from_slice(&all.stdout).unwrap();
    let rows = av["providers"].as_array().unwrap();
    let a = rows.iter().find(|r| r["name"] == "a").unwrap();
    let b = rows.iter().find(|r| r["name"] == "b").unwrap();
    assert_eq!(a["status"], "ok");
    assert_eq!(b["status"], "ok");
}
