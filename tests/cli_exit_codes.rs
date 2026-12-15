use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use assert_cmd::prelude::*;
use mercury_cli::exit_codes::CliExitCode;
use serde_json::{json, Value};

fn mercury_bin() -> PathBuf {
    assert_cmd::cargo::cargo_bin!("mercury-cli").to_path_buf()
}

fn init_repo(root: &Path) {
    Command::new(mercury_bin())
        .current_dir(root)
        .arg("init")
        .assert()
        .code(CliExitCode::Success.as_i32());
}

fn write_failing_rust_library(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("src dir should be created");
    fs::write(
        root.join("Cargo.toml"),
        r#"[package]
name = "exit_code_fixture"
version = "0.1.0"
edition = "2021"
"#,
    )
    .expect("Cargo.toml should be written");
    fs::write(
        root.join("src/lib.rs"),
        r#"pub fn add(a: i32, b: i32) -> i32 {
    a - b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_numbers() {
        assert_eq!(add(2, 2), 4);
    }
}
"#,
    )
    .expect("src/lib.rs should be written");
}

struct StubServer {
    addr: SocketAddr,
    base_url: String,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl StubServer {
    fn start(candidate_source: String, planner_http_error: Option<(String, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("stub listener should bind");
        listener
            .set_nonblocking(true)
            .expect("stub listener should become nonblocking");
        let addr = listener
            .local_addr()
            .expect("stub listener should expose local addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);

        let thread = thread::spawn(move || {
            while !thread_shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = handle_connection(
                            &mut stream,
                            &candidate_source,
                            planner_http_error.as_ref(),
                        );
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            addr,
            base_url: format!("http://{addr}"),
            shutdown,
            thread: Some(thread),
        }
    }

    fn mercury2_endpoint(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    fn mercury_edit_endpoint(&self) -> String {
        format!("{}/v1", self.base_url)
    }
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn handle_connection(
    stream: &mut TcpStream,
    candidate_source: &str,
    planner_http_error: Option<&(String, String)>,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let Some(path) = read_request_path(stream)? else {
        return Ok(());
    };

    let (status_line, body) = match path.as_str() {
        "/v1/chat/completions" => {
            if let Some((status, error_body)) = planner_http_error {
                (status.clone(), error_body.clone())
            } else {
                (
                    "HTTP/1.1 200 OK".to_string(),
                    json!({
                        "choices": [{
                            "message": {
                                "content": serde_json::to_string(&json!({
                                    "schema_version": "planner-response-v1",
                                    "steps": [{
                                        "file_path": "src/lib.rs",
                                        "instruction": "Fix add() so tests pass.",
                                        "priority": 1.0,
                                        "estimated_tokens": 128
                                    }],
                                    "assessments": [{
                                        "complexity_score": 0.2,
                                        "dependency_score": 0.1,
                                        "risk_score": 0.2,
                                        "churn_score": 0.1,
                                        "suggested_action": "refactor",
                                        "reasoning": "Single-file Rust test repair."
                                    }]
                                }))
                                .expect("planner payload should serialize")
                            }
                        }],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 20,
                            "total_tokens": 30,
                            "cached_input_tokens": 0
                        }
                    })
                    .to_string(),
                )
            }
        }
        "/v1/apply/completions" | "/v1/edit/completions" => (
            "HTTP/1.1 200 OK".to_string(),
            json!({
                "choices": [{
                    "message": {
                        "content": candidate_source
                    }
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                    "cached_input_tokens": 0
                }
            })
            .to_string(),
        ),
        _ => (
            "HTTP/1.1 404 Not Found".to_string(),
            json!({ "error": "not found" }).to_string(),
        ),
    };

    let response = format!(
        "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

fn read_request_path(stream: &mut TcpStream) -> std::io::Result<Option<String>> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) if buffer.is_empty() => return Ok(None),
            Ok(0) => break None,
            Ok(read) => {
                buffer.extend_from_slice(&chunk[..read]);
                if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(pos + 4);
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Ok(None);
            }
            Err(err) => return Err(err),
        }
    };

    let Some(header_end) = header_end else {
        return Ok(None);
    };
    let headers = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);

    while buffer.len() < header_end + content_length {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(err) => return Err(err),
        }
    }

    let request_line = headers.lines().next().unwrap_or_default();
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("/")
        .to_string();
    Ok(Some(path))
}

fn configure_stub(root: &Path, stub: &StubServer) {
    let config_path = root.join(".mercury").join("config.toml");
    let config = format!(
        r#"[api]
mercury2_endpoint = "{mercury2}"
mercury_edit_endpoint = "{mercury_edit}"
api_key_env = "INCEPTION_API_KEY"

[scheduler]
max_concurrency = 2
max_cost_per_command = 0.50
max_agents_per_command = 2
retry_limit = 0
backoff_base_ms = 10

[thermal]
decay_half_life_seconds = 300
aggregation_method = "log_sum_exp"
rescan_on_git_pull = false
hot_threshold = 0.7
cool_threshold = 0.3
lock_cool_zones = false

[annealing]
enable_global_momentum = false
initial_temperature = 1.0
cooling_rate = 0.95
min_modification_threshold = 0.1

[verification]
parse_before_write = true
test_after_write = true
lint_after_write = false
mercury2_critique_on_failure = false
test_command = "cargo test"
lint_command = "cargo clippy"

[repo.languages]
rust = true
python = false
typescript = false
go = false
java = false

[constitutional]
style_guide = ""
architecture_rules = ""
naming_conventions = ""
"#,
        mercury2 = stub.mercury2_endpoint(),
        mercury_edit = stub.mercury_edit_endpoint(),
    );
    fs::write(config_path, config).expect("config.toml should be written");
}

#[test]
fn exit_code_0_for_successful_commands_and_help() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());

    Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["config", "validate"])
        .assert()
        .code(CliExitCode::Success.as_i32());

    Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["config", "get", "scheduler.max_concurrency"])
        .assert()
        .code(CliExitCode::Success.as_i32());

    Command::new(mercury_bin())
        .arg("--help")
        .assert()
        .code(CliExitCode::Success.as_i32());
}

#[test]
fn exit_code_1_for_general_runtime_failure() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());
    write_failing_rust_library(temp.path());

    // Configure a non-allowlisted verifier command to trigger a general runtime rejection.
    Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["config", "set", "verification.test_command", "pytest -q"])
        .assert()
        .code(CliExitCode::Success.as_i32());

    let output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["fix", "repair tests"])
        .env_remove("INCEPTION_API_KEY")
        .env_remove("MERCURY_API_KEY")
        .output()
        .expect("fix should run");

    assert_eq!(
        output.status.code(),
        Some(CliExitCode::GeneralError.as_i32())
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("verifier allowlist violation"),
        "expected verifier allowlist violation on stderr, got: {stderr}"
    );
}

#[test]
fn exit_code_2_for_invalid_reasoning_effort_and_clap_usage_errors() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());

    let output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["ask", "explain main", "--reasoning-effort", "turbo"])
        .output()
        .expect("ask should run");

    assert_eq!(output.status.code(), Some(CliExitCode::UsageError.as_i32()));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("invalid value 'turbo'"),
        "expected clap ValueEnum error on stderr, got: {stderr}"
    );

    // Verify JSON error envelope on usage errors when --json is passed.
    let json_output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .args([
            "--json",
            "ask",
            "explain main",
            "--reasoning-effort",
            "turbo",
        ])
        .output()
        .expect("ask --json should run");

    assert_eq!(
        json_output.status.code(),
        Some(CliExitCode::UsageError.as_i32())
    );
    let envelope: Value =
        serde_json::from_slice(&json_output.stderr).expect("stderr should be valid JSON");
    assert_eq!(envelope["error"]["code"], CliExitCode::UsageError.code());
    assert_eq!(envelope["error"]["kind"], "usage_error");
}

#[test]
fn exit_code_3_for_missing_config_key_invalid_config_and_missing_project() {
    let temp = tempfile::tempdir().expect("tempdir should be created");

    // Missing .mercury/ directory
    Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["config", "get", "scheduler.max_concurrency"])
        .assert()
        .code(CliExitCode::ConfigError.as_i32());

    init_repo(temp.path());

    // Missing config key (previously exited 0)
    let missing_key = Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["config", "get", "scheduler.nonexistent_key"])
        .output()
        .expect("config get should run");

    assert_eq!(
        missing_key.status.code(),
        Some(CliExitCode::ConfigError.as_i32())
    );
    let stderr = String::from_utf8_lossy(&missing_key.stderr);
    assert!(
        stderr.contains("Key not found: scheduler.nonexistent_key"),
        "expected missing key message on stderr, got: {stderr}"
    );
    assert!(
        missing_key.stdout.is_empty(),
        "stdout should be empty when config get fails"
    );

    // JSON error envelope for missing config key
    let missing_key_json = Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["--json", "config", "get", "scheduler.nonexistent_key"])
        .output()
        .expect("config get --json should run");

    assert_eq!(
        missing_key_json.status.code(),
        Some(CliExitCode::ConfigError.as_i32())
    );
    let envelope: Value =
        serde_json::from_slice(&missing_key_json.stderr).expect("stderr should be valid JSON");
    assert_eq!(envelope["error"]["code"], CliExitCode::ConfigError.code());
    assert_eq!(envelope["error"]["kind"], "config_error");

    // Invalid config.toml on `config validate` (previously exited 0)
    fs::write(
        temp.path().join(".mercury").join("config.toml"),
        "not valid toml = [[\n",
    )
    .expect("invalid config.toml should be written");

    let validate_output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .args(["config", "validate"])
        .output()
        .expect("config validate should run");

    assert_eq!(
        validate_output.status.code(),
        Some(CliExitCode::ConfigError.as_i32())
    );
    let validate_stderr = String::from_utf8_lossy(&validate_output.stderr);
    assert!(
        validate_stderr.contains("Configuration error"),
        "expected configuration error message on stderr, got: {validate_stderr}"
    );
}

#[test]
fn exit_code_4_for_unverified_unapplied_fix_outcome() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());
    write_failing_rust_library(temp.path());

    // Return a candidate patch that still fails `cargo test` so applied == false and final_bundle_verified == false.
    let broken_candidate = r#"pub fn add(a: i32, b: i32) -> i32 {
    a * b + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_numbers() {
        assert_eq!(add(2, 2), 4);
    }
}
"#;
    let stub = StubServer::start(broken_candidate.to_string(), None);
    configure_stub(temp.path(), &stub);

    let output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .env("INCEPTION_API_KEY", "test-key")
        .args([
            "--json",
            "fix",
            "repair add function",
            "--max-agents",
            "1",
            "--max-cost",
            "0.25",
            "--noninteractive",
        ])
        .output()
        .expect("fix should run");

    assert_eq!(
        output.status.code(),
        Some(CliExitCode::VerificationFailed.as_i32()),
        "unverified/unapplied fix outcome must exit with code 4; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let envelope: Value =
        serde_json::from_slice(&output.stderr).expect("stderr should be valid JSON");
    assert_eq!(
        envelope["error"]["code"],
        CliExitCode::VerificationFailed.code()
    );
    assert_eq!(envelope["error"]["kind"], "verification_failed");
}

#[test]
fn exit_code_5_for_external_api_failure() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());
    write_failing_rust_library(temp.path());

    let stub = StubServer::start(
        String::new(),
        Some((
            "HTTP/1.1 500 Internal Server Error".to_string(),
            json!({
                "error": {
                    "message": "upstream planner unavailable",
                    "type": "server_error"
                }
            })
            .to_string(),
        )),
    );
    configure_stub(temp.path(), &stub);

    let output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .env("INCEPTION_API_KEY", "test-key")
        .args([
            "--json",
            "fix",
            "repair add function",
            "--max-agents",
            "1",
            "--max-cost",
            "0.25",
            "--noninteractive",
        ])
        .output()
        .expect("fix should run");

    assert_eq!(
        output.status.code(),
        Some(CliExitCode::ExternalApiError.as_i32()),
        "external API error must exit with code 5; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let envelope: Value =
        serde_json::from_slice(&output.stderr).expect("stderr should be valid JSON");
    assert_eq!(
        envelope["error"]["code"],
        CliExitCode::ExternalApiError.code()
    );
    assert_eq!(envelope["error"]["kind"], "external_api_error");
}
