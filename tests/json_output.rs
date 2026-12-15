//! Integration tests for the global `--json` flag across all 12 leaf subcommands.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};
use tempfile::TempDir;

fn mercury_bin() -> Command {
    let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("mercury-cli"));
    cmd.env("RUST_LOG", "debug");
    cmd
}

fn run_cli(dir: &Path, args: &[&str], api_key: Option<&str>) -> Output {
    let mut cmd = mercury_bin();
    cmd.current_dir(dir).args(args);
    cmd.env_remove("INCEPTION_API_KEY");
    cmd.env_remove("MERCURY_API_KEY");
    if let Some(key) = api_key {
        cmd.env("INCEPTION_API_KEY", key);
    }
    cmd.output().expect("mercury-cli should execute")
}

fn parse_stdout_json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|err| {
        panic!(
            "stdout was not valid JSON: {err}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn assert_success_envelope(output: &Output, expected_command: &str) -> Value {
    assert!(
        output.status.success(),
        "expected success for `{expected_command}`, got {:?}\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed = parse_stdout_json(output);
    assert_eq!(parsed["schema_version"], "1.0");
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["command"], expected_command);
    assert!(parsed.get("data").is_some(), "expected `data` field");
    assert!(parsed.get("error").is_none(), "unexpected `error` field");
    parsed
}

fn assert_error_envelope(output: &Output, expected_command: &str) -> Value {
    assert!(
        !output.status.success(),
        "expected non-zero exit for `{expected_command}` error path\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed = parse_stdout_json(output);
    assert_eq!(parsed["schema_version"], "1.0");
    assert_eq!(parsed["ok"], false);
    assert_eq!(parsed["command"], expected_command);
    assert!(parsed.get("data").is_none(), "unexpected `data` field");
    assert!(
        parsed["error"]["code"].is_string(),
        "expected error.code string"
    );
    assert!(
        parsed["error"]["message"].is_string(),
        "expected error.message string"
    );
    assert!(
        parsed["error"]["retryable"].is_boolean(),
        "expected error.retryable bool"
    );
    parsed
}

struct MockMercuryServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockMercuryServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener
            .set_nonblocking(true)
            .expect("set_nonblocking on mock listener");
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = vec![0u8; 65536];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let first_line = req.lines().next().unwrap_or("");

                        let body = if first_line.contains("/v1/fim/completions") {
                            json!({
                                "choices": [{ "text": "    42\n" }],
                                "usage": { "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14 }
                            })
                        } else if first_line.contains("/v1/apply/completions") {
                            json!({
                                "choices": [{ "message": { "content": "pub fn answer() -> i32 {\n    42\n}\n" } }],
                                "usage": { "prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20 }
                            })
                        } else if first_line.contains("/v1/edit/completions") {
                            json!({
                                "choices": [{ "message": { "content": "pub fn answer() -> i32 { 42 }" } }],
                                "usage": { "prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20 }
                            })
                        } else if req.contains("planner-response-v1") {
                            let planner_json = json!({
                                "schema_version": "planner-response-v1",
                                "steps": [],
                                "assessments": []
                            })
                            .to_string();
                            json!({
                                "choices": [{ "message": { "content": planner_json } }],
                                "usage": { "prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30 }
                            })
                        } else {
                            json!({
                                "choices": [{ "message": { "content": "Mock Mercury 2 answer." } }],
                                "usage": { "prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20 }
                            })
                        };

                        let body_str = body.to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body_str.len(),
                            body_str
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockMercuryServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn create_minimal_rust_repo(dir: &Path) {
    std::fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"sample\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(
        dir.join("src/lib.rs"),
        "pub fn answer() -> i32 {\n    41\n}\n",
    )
    .unwrap();
}

fn point_config_to_mock(dir: &Path, server: &MockMercuryServer) {
    let chat_url = format!("{}/v1/chat/completions", server.base_url);
    let edit_url = format!("{}/v1", server.base_url);
    let out1 = run_cli(
        dir,
        &[
            "config",
            "set",
            "api.mercury2_endpoint",
            &chat_url,
            "--json",
        ],
        None,
    );
    assert_success_envelope(&out1, "config.set");
    let out2 = run_cli(
        dir,
        &[
            "config",
            "set",
            "api.mercury_edit_endpoint",
            &edit_url,
            "--json",
        ],
        None,
    );
    assert_success_envelope(&out2, "config.set");
}

#[test]
fn all_12_leaf_subcommands_emit_valid_json_on_success_and_error() {
    let server = MockMercuryServer::start();

    // -----------------------------------------------------------------------
    // 1. Error paths in an uninitialized directory (covers not_initialized)
    // -----------------------------------------------------------------------
    let uninit = TempDir::new().unwrap();
    for (args, cmd_id) in [
        (vec!["status", "--json"], "status"),
        (vec!["plan", "goal", "--json"], "plan"),
        (vec!["ask", "question", "--json"], "ask"),
        (
            vec![
                "edit",
                "apply",
                "src/lib.rs",
                "--update-snippet",
                "x",
                "--json",
            ],
            "edit.apply",
        ),
        (
            vec!["edit", "complete", "src/lib.rs:1", "--json"],
            "edit.complete",
        ),
        (vec!["edit", "next", "src/lib.rs:1", "--json"], "edit.next"),
        (vec!["fix", "repair bug", "--json"], "fix"),
        (vec!["watch", "cargo check", "--json"], "watch"),
        (vec!["config", "get", "missing_key", "--json"], "config.get"),
        (
            vec!["config", "set", "scheduler.max_concurrency", "4", "--json"],
            "config.set",
        ),
        (vec!["config", "validate", "--json"], "config.validate"),
    ] {
        let out = run_cli(uninit.path(), &args, None);
        let env = assert_error_envelope(&out, cmd_id);
        assert_eq!(env["error"]["code"], "not_initialized");
        assert_eq!(env["error"]["retryable"], false);
    }

    // -----------------------------------------------------------------------
    // 2. Success paths (and command-specific error paths) in initialized repo
    // -----------------------------------------------------------------------
    let repo = TempDir::new().unwrap();
    create_minimal_rust_repo(repo.path());

    // 2.1 init (global --json before subcommand)
    let out = run_cli(repo.path(), &["--json", "init"], None);
    let env = assert_success_envelope(&out, "init");
    assert_eq!(env["data"]["already_initialized"], false);

    // 2.1b init idempotent second call
    let out = run_cli(repo.path(), &["init", "--json"], None);
    let env = assert_success_envelope(&out, "init");
    assert_eq!(env["data"]["already_initialized"], true);

    // 2.2 status (success + error with invalid --interval-ms)
    let out = run_cli(repo.path(), &["status", "--json"], None);
    let env = assert_success_envelope(&out, "status");
    assert_eq!(env["data"]["live"], false);

    let out = run_cli(
        repo.path(),
        &["status", "--live", "--interval-ms", "10", "--json"],
        None,
    );
    assert_error_envelope(&out, "status");

    // 2.3 config.set (success + error on unsupported key)
    point_config_to_mock(repo.path(), &server);
    let out = run_cli(
        repo.path(),
        &["config", "set", "scheduler.max_concurrency", "5", "--json"],
        None,
    );
    let env = assert_success_envelope(&out, "config.set");
    assert_eq!(env["data"]["key"], "scheduler.max_concurrency");
    assert_eq!(env["data"]["value"], "5");

    let out = run_cli(
        repo.path(),
        &["config", "set", "scheduler.not_a_real_key", "5", "--json"],
        None,
    );
    assert_error_envelope(&out, "config.set");

    // 2.4 config.get (success + error on missing_key with RUST_LOG=debug)
    let out = run_cli(
        repo.path(),
        &["config", "get", "scheduler.max_concurrency", "--json"],
        None,
    );
    let env = assert_success_envelope(&out, "config.get");
    assert_eq!(env["data"]["key"], "scheduler.max_concurrency");
    assert_eq!(env["data"]["value"], 5);

    let out = run_cli(
        repo.path(),
        &["config", "get", "missing_key", "--json"],
        None,
    );
    let env = assert_error_envelope(&out, "config.get");
    assert_eq!(env["error"]["code"], "config_key_not_found");

    // 2.5 config.validate (success)
    let out = run_cli(repo.path(), &["config", "validate", "--json"], None);
    let env = assert_success_envelope(&out, "config.validate");
    assert_eq!(env["data"]["valid"], true);

    // 2.6 ask (success with mock API + error without API key)
    let out = run_cli(
        repo.path(),
        &["ask", "what does answer return?", "--json"],
        None,
    );
    let env = assert_error_envelope(&out, "ask");
    assert_eq!(env["error"]["code"], "missing_api_key");

    let out = run_cli(
        repo.path(),
        &["ask", "what does answer return?", "--json"],
        Some("test-key"),
    );
    let env = assert_success_envelope(&out, "ask");
    assert_eq!(env["data"]["response"], "Mock Mercury 2 answer.");

    // 2.7 plan (success with mock API + error without API key)
    let out = run_cli(repo.path(), &["plan", "check code", "--json"], None);
    let env = assert_error_envelope(&out, "plan");
    assert_eq!(env["error"]["code"], "missing_api_key");

    let plan_file = repo.path().join("plan-out.json");
    let out = run_cli(
        repo.path(),
        &[
            "plan",
            "check code",
            "--output",
            plan_file.to_str().unwrap(),
            "--json",
        ],
        Some("test-key"),
    );
    let env = assert_success_envelope(&out, "plan");
    assert_eq!(env["data"]["goal"], "check code");
    assert!(plan_file.exists());

    // 2.8 edit.apply (success with --dry-run + error without API key)
    let out = run_cli(
        repo.path(),
        &[
            "edit",
            "apply",
            "src/lib.rs",
            "--update-snippet",
            "42",
            "--dry-run",
            "--json",
        ],
        None,
    );
    assert_error_envelope(&out, "edit.apply");

    let out = run_cli(
        repo.path(),
        &[
            "edit",
            "apply",
            "src/lib.rs",
            "--update-snippet",
            "42",
            "--dry-run",
            "--json",
        ],
        Some("test-key"),
    );
    let env = assert_success_envelope(&out, "edit.apply");
    assert_eq!(env["data"]["dry_run"], true);
    assert_eq!(env["data"]["applied"], false);

    // 2.9 edit.complete (success + error without API key)
    let out = run_cli(
        repo.path(),
        &["edit", "complete", "src/lib.rs:2", "--json"],
        None,
    );
    assert_error_envelope(&out, "edit.complete");

    let out = run_cli(
        repo.path(),
        &["edit", "complete", "src/lib.rs:2", "--json"],
        Some("test-key"),
    );
    let env = assert_success_envelope(&out, "edit.complete");
    assert_eq!(env["data"]["completion"], "    42\n");

    // 2.10 edit.next (success + error without API key)
    let out = run_cli(
        repo.path(),
        &["edit", "next", "src/lib.rs:2", "--json"],
        None,
    );
    assert_error_envelope(&out, "edit.next");

    let out = run_cli(
        repo.path(),
        &["edit", "next", "src/lib.rs:2", "--json"],
        Some("test-key"),
    );
    let env = assert_success_envelope(&out, "edit.next");
    assert_eq!(env["data"]["prediction"], "pub fn answer() -> i32 { 42 }");

    // 2.11 fix (success with mock API + error without API key; progress events on stderr only)
    let out = run_cli(repo.path(), &["fix", "check fix", "--json"], None);
    let env = assert_error_envelope(&out, "fix");
    assert_eq!(env["error"]["code"], "missing_api_key");
    let stderr_text = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr_text.contains("fix_run_started"),
        "expected fix runtime progress events on stderr, got: {stderr_text}"
    );

    let out = run_cli(
        repo.path(),
        &["fix", "check fix", "--json"],
        Some("test-key"),
    );
    let env = assert_success_envelope(&out, "fix");
    assert!(env["data"]["artifact_root"].is_string());
    assert!(env["meta"]["run_id"].is_string());
    let stderr_text = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr_text.contains("fix_run_completed"),
        "expected fix_run_completed event on stderr, got: {stderr_text}"
    );

    // 2.12 watch (success with `cargo check` + error with non-allowlisted command; events on stderr)
    let out = run_cli(
        repo.path(),
        &["watch", "echo hi && cargo check", "--json"],
        None,
    );
    let env = assert_error_envelope(&out, "watch");
    assert_eq!(env["error"]["code"], "verifier_rejected");

    let out = run_cli(repo.path(), &["watch", "cargo check", "--json"], None);
    let env = assert_success_envelope(&out, "watch");
    assert_eq!(env["data"]["success"], true);
    assert_eq!(env["data"]["record"]["decision"], "passed_without_repair");
    assert!(env["meta"]["run_id"].is_string());
    let stderr_text = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr_text.contains("watch_completed"),
        "expected watch_completed event on stderr, got: {stderr_text}"
    );

    // 2.13 config.validate error path with broken config.toml
    std::fs::write(
        repo.path().join(".mercury/config.toml"),
        "not valid toml [[[",
    )
    .unwrap();
    let out = run_cli(repo.path(), &["config", "validate", "--json"], None);
    let env = assert_error_envelope(&out, "config.validate");
    assert_eq!(env["error"]["code"], "config_error");
}

#[test]
fn omitting_json_flag_preserves_human_readable_output() {
    let repo = TempDir::new().unwrap();

    let out = run_cli(repo.path(), &["init"], None);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Initialized Mercury in .mercury/"));

    let out = run_cli(repo.path(), &["status"], None);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("No thermal data yet."));

    let out = run_cli(repo.path(), &["config", "get", "missing_key"], None);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Config key 'missing_key':"));
    assert!(stdout.contains("Key not found: missing_key"));

    let out = run_cli(repo.path(), &["config", "validate"], None);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Configuration is valid."));
}

#[test]
fn tracing_logs_stay_on_stderr_while_stdout_emits_clean_json() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind error server");
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        // Serve a couple of 500 responses so Mercury2Client logs retry warnings via tracing.
        for _ in 0..4 {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let body = r#"{"error":"temporary upstream error"}"#;
                let resp = format!(
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        }
    });

    let repo = TempDir::new().unwrap();
    create_minimal_rust_repo(repo.path());
    assert_success_envelope(&run_cli(repo.path(), &["init", "--json"], None), "init");
    let chat_url = format!("http://{addr}/v1/chat/completions");
    assert_success_envelope(
        &run_cli(
            repo.path(),
            &[
                "config",
                "set",
                "api.mercury2_endpoint",
                &chat_url,
                "--json",
            ],
            None,
        ),
        "config.set",
    );
    assert_success_envelope(
        &run_cli(
            repo.path(),
            &["config", "set", "scheduler.retry_limit", "1", "--json"],
            None,
        ),
        "config.set",
    );
    assert_success_envelope(
        &run_cli(
            repo.path(),
            &["config", "set", "scheduler.backoff_base_ms", "10", "--json"],
            None,
        ),
        "config.set",
    );

    let out = run_cli(
        repo.path(),
        &["ask", "trigger retry warning", "--json"],
        Some("test-key"),
    );
    let env = assert_error_envelope(&out, "ask");
    assert_eq!(env["error"]["retryable"], true);

    let stderr_text = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr_text.contains("WARN"),
        "expected tracing WARN output on stderr, got: {stderr_text}"
    );
    drop(handle);
}
