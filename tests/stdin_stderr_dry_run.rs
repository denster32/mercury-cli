use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use assert_cmd::prelude::*;
use serde_json::{json, Value};

#[derive(Clone, Debug)]
struct RecordedRequest {
    path: String,
    body: String,
}

#[derive(Clone)]
struct StubResponses {
    chat_content: String,
    planner_json: Option<String>,
    apply_content: String,
    fim_text: String,
    next_edit_content: String,
}

impl Default for StubResponses {
    fn default() -> Self {
        Self {
            chat_content: "Clean answer from Mercury 2.".to_string(),
            planner_json: None,
            apply_content: String::new(),
            fim_text: "    left + right\n}".to_string(),
            next_edit_content: "    left + right".to_string(),
        }
    }
}

struct StubServer {
    addr: SocketAddr,
    base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl StubServer {
    fn start(responses: StubResponses) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("stub listener should bind");
        listener
            .set_nonblocking(true)
            .expect("stub listener should become nonblocking");
        let addr = listener
            .local_addr()
            .expect("stub listener should expose local addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread_requests = Arc::clone(&requests);
        let thread_shutdown = Arc::clone(&shutdown);

        let thread = thread::spawn(move || {
            while !thread_shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        let _ = handle_stub_connection(
                            &mut stream,
                            &responses,
                            Arc::clone(&thread_requests),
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
            base_url: format!("http://{}", addr),
            requests,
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

    fn recorded_requests(&self) -> Vec<RecordedRequest> {
        self.requests
            .lock()
            .expect("request log should not be poisoned")
            .clone()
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

fn mercury_bin() -> PathBuf {
    assert_cmd::cargo::cargo_bin!("mercury-cli").to_path_buf()
}

fn init_repo(dir: &Path) {
    Command::new(mercury_bin())
        .current_dir(dir)
        .arg("init")
        .assert()
        .success();
}

fn rewrite_config_for_stub(dir: &Path, stub: &StubServer, lint_after_write: bool) {
    let config_path = dir.join(".mercury").join("config.toml");
    let config = fs::read_to_string(&config_path).expect("config.toml should exist");
    let mut updated = config
        .replace(
            "mercury2_endpoint = \"https://api.inceptionlabs.ai/v1/chat/completions\"",
            &format!("mercury2_endpoint = \"{}\"", stub.mercury2_endpoint()),
        )
        .replace(
            "mercury_edit_endpoint = \"https://api.inceptionlabs.ai/v1\"",
            &format!(
                "mercury_edit_endpoint = \"{}\"",
                stub.mercury_edit_endpoint()
            ),
        );
    if !lint_after_write {
        updated = updated.replace("lint_after_write = true", "lint_after_write = false");
    }
    fs::write(&config_path, updated).expect("config.toml should be updated");
}

fn run_with_stdin(dir: &Path, args: &[&str], stdin_data: &str) -> std::process::Output {
    let mut child = Command::new(mercury_bin())
        .current_dir(dir)
        .env("INCEPTION_API_KEY", "test-inception-key")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("mercury-cli should spawn");

    child
        .stdin
        .take()
        .expect("stdin pipe should exist")
        .write_all(stdin_data.as_bytes())
        .expect("stdin data should be written");

    child.wait_with_output().expect("mercury-cli should finish")
}

fn write_failing_rust_library(dir: &Path) -> String {
    let cargo_toml = r#"[package]
name = "sample-fix-crate"
version = "0.1.0"
edition = "2021"
"#;
    let broken_src = r#"pub fn add(left: i32, right: i32) -> i32 {
    left - right
}

#[cfg(test)]
mod tests {
    use super::add;

    #[test]
    fn adds_numbers() {
        assert_eq!(add(2, 3), 5);
    }
}
"#;
    fs::write(dir.join("Cargo.toml"), cargo_toml).expect("Cargo.toml should be written");
    fs::create_dir_all(dir.join("src")).expect("src dir should be created");
    fs::write(dir.join("src/lib.rs"), broken_src).expect("src/lib.rs should be written");
    broken_src.to_string()
}

fn fixed_rust_library_source() -> String {
    r#"pub fn add(left: i32, right: i32) -> i32 {
    left + right
}

#[cfg(test)]
mod tests {
    use super::add;

    #[test]
    fn adds_numbers() {
        assert_eq!(add(2, 3), 5);
    }
}
"#
    .to_string()
}

fn handle_stub_connection(
    stream: &mut TcpStream,
    responses: &StubResponses,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let Some((path, body)) = read_http_request(stream)? else {
        return Ok(());
    };

    requests
        .lock()
        .expect("request log should not be poisoned")
        .push(RecordedRequest {
            path: path.clone(),
            body: body.clone(),
        });

    let (status_line, response_body) = match path.as_str() {
        "/v1/chat/completions" => {
            let content = if let Some(planner_json) = responses.planner_json.as_ref() {
                if body.contains("planner-response-v1") || body.contains("response_format") {
                    planner_json.clone()
                } else {
                    responses.chat_content.clone()
                }
            } else {
                responses.chat_content.clone()
            };
            (
                "HTTP/1.1 200 OK".to_string(),
                json!({
                    "choices": [{
                        "message": {
                            "content": content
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
        "/v1/apply/completions" => (
            "HTTP/1.1 200 OK".to_string(),
            json!({
                "choices": [{
                    "message": {
                        "content": responses.apply_content
                    }
                }],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 24,
                    "total_tokens": 36,
                    "cached_input_tokens": 0
                }
            })
            .to_string(),
        ),
        "/v1/fim/completions" => (
            "HTTP/1.1 200 OK".to_string(),
            json!({
                "choices": [{
                    "text": responses.fim_text
                }],
                "usage": {
                    "prompt_tokens": 9,
                    "completion_tokens": 11,
                    "total_tokens": 20,
                    "cached_input_tokens": 0
                }
            })
            .to_string(),
        ),
        "/v1/edit/completions" => (
            "HTTP/1.1 200 OK".to_string(),
            json!({
                "choices": [{
                    "message": {
                        "content": responses.next_edit_content
                    }
                }],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 16,
                    "total_tokens": 24,
                    "cached_input_tokens": 0
                }
            })
            .to_string(),
        ),
        _ => (
            "HTTP/1.1 404 Not Found".to_string(),
            json!({ "error": { "message": "not found" } }).to_string(),
        ),
    };

    write_http_response(stream, &status_line, "application/json", &response_body)
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<(String, String)>> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut content_length = 0usize;

    loop {
        let bytes_read = match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                break;
            }
            Err(err) => return Err(err),
        };
        buffer.extend_from_slice(&chunk[..bytes_read]);

        if header_end.is_none() {
            if let Some(pos) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let headers = String::from_utf8_lossy(&buffer[..pos]);
                for line in headers.lines().skip(1) {
                    if let Some((name, value)) = line.split_once(':') {
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }

        if let Some(end) = header_end {
            if buffer.len() >= end + content_length {
                break;
            }
        }
    }

    let Some(end) = header_end else {
        return Ok(None);
    };

    let headers = String::from_utf8_lossy(&buffer[..end]);
    let request_line = headers.lines().next().unwrap_or_default();
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("/")
        .to_string();
    let body_end = (end + content_length).min(buffer.len());
    let body = String::from_utf8_lossy(&buffer[end..body_end]).to_string();
    Ok(Some((path, body)))
}

fn write_http_response(
    stream: &mut TcpStream,
    status_line: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let response = format!(
        "{status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

#[test]
fn ask_reads_prompt_from_stdin_and_writes_telemetry_to_stderr() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());

    let stub = StubServer::start(StubResponses {
        chat_content: "Answer line 1\nAnswer line 2".to_string(),
        ..Default::default()
    });
    rewrite_config_for_stub(temp.path(), &stub, false);

    // Explicit '-' prompt from stdin
    let output = run_with_stdin(
        temp.path(),
        &["ask", "-"],
        "Explain line 1\nand line 2 from stdin",
    );
    assert!(
        output.status.success(),
        "ask - should succeed, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stdout, "Answer line 1\nAnswer line 2\n");
    assert!(
        !stdout.contains("Tokens:"),
        "stdout must not contain Tokens:"
    );
    assert!(!stdout.contains("Cost:"), "stdout must not contain Cost:");
    assert!(
        !stdout.contains("---"),
        "stdout must not contain --- separator"
    );
    assert!(
        stderr.contains("Tokens: 30 | Cost: $"),
        "stderr should include telemetry: {stderr}"
    );

    // Omitted prompt on non-TTY piped stdin
    let omitted_output = run_with_stdin(temp.path(), &["ask"], "Omitted prompt via pipe");
    assert!(
        omitted_output.status.success(),
        "ask with omitted prompt on piped stdin should succeed, stderr: {}",
        String::from_utf8_lossy(&omitted_output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&omitted_output.stdout),
        "Answer line 1\nAnswer line 2\n"
    );
    assert!(String::from_utf8_lossy(&omitted_output.stderr).contains("Tokens: 30 | Cost: $"));

    let requests = stub.recorded_requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[0]
        .body
        .contains("Explain line 1\\nand line 2 from stdin"));
    assert!(requests[1].body.contains("Omitted prompt via pipe"));
}

#[test]
fn edit_apply_accepts_stdin_and_update_file_with_clean_stdout_and_stderr_telemetry() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());

    let original = "pub fn add(left: i32, right: i32) -> i32 {\n    left - right\n}\n";
    let multiline_patch = "pub fn add(left: i32, right: i32) -> i32 {\n    // fixed via multiline stdin\n    left + right\n}\n";
    fs::create_dir_all(temp.path().join("src")).expect("src directory should be created");
    fs::write(temp.path().join("src/lib.rs"), original).expect("src/lib.rs should be written");

    let stub = StubServer::start(StubResponses {
        apply_content: multiline_patch.to_string(),
        ..Default::default()
    });
    rewrite_config_for_stub(temp.path(), &stub, false);

    // Pipe multiline snippet via `--file ... --update-snippet - --dry-run`
    let output = run_with_stdin(
        temp.path(),
        &[
            "edit",
            "apply",
            "--file",
            "src/lib.rs",
            "--update-snippet",
            "-",
            "--dry-run",
        ],
        multiline_patch,
    );
    assert!(
        output.status.success(),
        "edit apply --update-snippet - should succeed, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("diff --git a/src/lib.rs b/src/lib.rs"));
    assert!(stdout.contains("-    left - right"));
    assert!(stdout.contains("+    left + right"));
    assert!(
        !stdout.contains("Tokens:"),
        "stdout must not contain Tokens:"
    );
    assert!(!stdout.contains("Cost:"), "stdout must not contain Cost:");
    assert!(
        !stdout.contains("--- Dry run"),
        "stdout must not contain dry-run banner"
    );
    assert!(
        stderr.contains("Tokens: 36 | Cost: $"),
        "stderr should include telemetry: {stderr}"
    );

    // Read multiline snippet via `--update-file`
    let patch_file = temp.path().join("patch.txt");
    fs::write(&patch_file, multiline_patch).expect("patch.txt should be written");
    let file_output = Command::new(mercury_bin())
        .current_dir(temp.path())
        .env("INCEPTION_API_KEY", "test-inception-key")
        .args([
            "edit",
            "apply",
            "src/lib.rs",
            "--update-file",
            patch_file.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .expect("edit apply --update-file should run");
    assert!(
        file_output.status.success(),
        "edit apply --update-file should succeed, stderr: {}",
        String::from_utf8_lossy(&file_output.stderr)
    );
    let file_stdout = String::from_utf8_lossy(&file_output.stdout);
    let file_stderr = String::from_utf8_lossy(&file_output.stderr);
    assert!(file_stdout.contains("+    // fixed via multiline stdin"));
    assert!(!file_stdout.contains("Tokens:"));
    assert!(file_stderr.contains("Tokens: 36 | Cost: $"));

    // Verify dry-run did not mutate src/lib.rs
    assert_eq!(
        fs::read_to_string(temp.path().join("src/lib.rs")).unwrap(),
        original
    );
}

#[test]
fn edit_complete_and_next_accept_stdin_buffers_and_write_telemetry_to_stderr() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());

    let stub = StubServer::start(StubResponses {
        fim_text: "    left + right\n}".to_string(),
        next_edit_content: "    let sum = left + right;".to_string(),
        ..Default::default()
    });
    rewrite_config_for_stub(temp.path(), &stub, false);

    let buffer = "pub fn add(left: i32, right: i32) -> i32 {\n    left - right\n}\n";

    // edit complete with `-:1`
    let complete_out = run_with_stdin(temp.path(), &["edit", "complete", "-:1"], buffer);
    assert!(
        complete_out.status.success(),
        "edit complete -:1 should succeed, stderr: {}",
        String::from_utf8_lossy(&complete_out.stderr)
    );
    let complete_stdout = String::from_utf8_lossy(&complete_out.stdout);
    let complete_stderr = String::from_utf8_lossy(&complete_out.stderr);
    assert_eq!(complete_stdout, "    left + right\n}\n");
    assert!(!complete_stdout.contains("Tokens:"));
    assert!(complete_stderr.contains("Tokens: 20 | Cost: $"));

    // edit next with `-:2`
    let next_out = run_with_stdin(temp.path(), &["edit", "next", "-:2"], buffer);
    assert!(
        next_out.status.success(),
        "edit next -:2 should succeed, stderr: {}",
        String::from_utf8_lossy(&next_out.stderr)
    );
    let next_stdout = String::from_utf8_lossy(&next_out.stdout);
    let next_stderr = String::from_utf8_lossy(&next_out.stderr);
    assert_eq!(next_stdout, "    let sum = left + right;\n");
    assert!(!next_stdout.contains("Tokens:"));
    assert!(next_stderr.contains("Tokens: 24 | Cost: $"));

    let requests = stub.recorded_requests();
    let fim_req = requests
        .iter()
        .find(|r| r.path == "/v1/fim/completions")
        .expect("should record FIM request");
    let fim_body: Value = serde_json::from_str(&fim_req.body).expect("FIM body should be JSON");
    assert_eq!(
        fim_body["prompt"].as_str(),
        Some("pub fn add(left: i32, right: i32) -> i32 {")
    );
    assert_eq!(fim_body["suffix"].as_str(), Some("    left - right\n}"));

    let next_req = requests
        .iter()
        .find(|r| r.path == "/v1/edit/completions")
        .expect("should record next-edit request");
    assert!(next_req.body.contains("current_file_path: stdin"));
}

#[test]
fn fix_dry_run_and_patch_only_emit_verified_diff_without_mutating_worktree() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    init_repo(temp.path());
    let original_src = write_failing_rust_library(temp.path());
    let fixed_src = fixed_rust_library_source();

    let planner_payload = serde_json::to_string(&json!({
        "schema_version": "planner-response-v1",
        "steps": [{
            "file_path": "src/lib.rs",
            "instruction": "Replace subtraction with addition in add().",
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
    .expect("planner payload should serialize");

    let stub = StubServer::start(StubResponses {
        chat_content: "Use addition instead of subtraction.".to_string(),
        planner_json: Some(planner_payload),
        apply_content: fixed_src.clone(),
        next_edit_content: fixed_src,
        ..Default::default()
    });
    rewrite_config_for_stub(temp.path(), &stub, false);

    // 1) `mercury fix --dry-run -` with description piped over stdin
    let output = run_with_stdin(
        temp.path(),
        &["fix", "--dry-run", "-"],
        "Fix add() so cargo test passes",
    );
    assert!(
        output.status.success(),
        "fix --dry-run should succeed, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        stdout.contains("diff --git a/src/lib.rs b/src/lib.rs"),
        "stdout should contain clean repo-relative unified diff, got:\n{stdout}"
    );
    assert!(stdout.contains("-    left - right"));
    assert!(stdout.contains("+    left + right"));
    assert!(
        !stdout.contains("Mercury Fix:"),
        "progress output must go to stderr in dry-run mode, got stdout:\n{stdout}"
    );
    assert!(
        !stdout.contains("Tokens:"),
        "stdout must not contain Tokens:, got:\n{stdout}"
    );
    assert!(
        stderr.contains("Mode: dry-run"),
        "stderr should report dry-run progress, got:\n{stderr}"
    );
    assert_eq!(
        fs::read_to_string(temp.path().join("src/lib.rs")).unwrap(),
        original_src,
        "fix --dry-run must not mutate the caller's working tree"
    );

    // 2) `mercury fix --patch-only --noninteractive -` emits JSONL including verified diff
    let json_output = run_with_stdin(
        temp.path(),
        &["fix", "--patch-only", "--noninteractive", "-"],
        "Fix add() in patch-only JSON mode",
    );
    assert!(
        json_output.status.success(),
        "fix --patch-only --noninteractive should succeed, stderr: {}",
        String::from_utf8_lossy(&json_output.stderr)
    );
    let json_stdout = String::from_utf8_lossy(&json_output.stdout);
    let events: Vec<Value> = json_stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("each JSONL line should be valid JSON"))
        .collect();
    let completed = events
        .iter()
        .find(|ev| ev["event"] == "fix_run_completed")
        .expect("JSONL output should contain fix_run_completed event");
    assert_eq!(completed["details"]["dry_run"], Value::Bool(true));
    assert_eq!(completed["details"]["applied"], Value::Bool(false));
    assert_eq!(
        completed["details"]["final_bundle_verified"],
        Value::Bool(true)
    );
    let diff_str = completed["details"]["diff"]
        .as_str()
        .expect("fix_run_completed.details.diff should contain verified unified diff");
    assert!(diff_str.contains("diff --git a/src/lib.rs b/src/lib.rs"));
    assert!(diff_str.contains("+    left + right"));
    assert_eq!(
        fs::read_to_string(temp.path().join("src/lib.rs")).unwrap(),
        original_src,
        "fix --patch-only must not mutate the caller's working tree"
    );
}
