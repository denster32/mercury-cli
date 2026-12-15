use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use assert_cmd::prelude::*;
use serde_json::{json, Value};

use mercury_cli::api::{
    ApiError, ApiUsage, CompletePayload, EditPayload, Mercury2Api, MercuryEditApi, NextEditPayload,
    ThermalAssessment,
};
use mercury_cli::db::ThermalDb;
use mercury_cli::engine::{
    execute_plan_steps_with_progress, ExecutionPlan, Patcher, PlanProgressEvent, PlanStep,
    Scheduler, SchedulerConfig, Verifier, VerifyConfig,
};
use mercury_cli::presentation;
use mercury_cli::repo::RepoRelativePath;

struct StubServer {
    addr: SocketAddr,
    base_url: String,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl StubServer {
    fn start(edit_content: String) -> Self {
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
                    Ok((mut stream, _peer)) => {
                        let _ = handle_stub_connection(&mut stream, &edit_content);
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

fn handle_stub_connection(stream: &mut TcpStream, edit_content: &str) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut header_end = None;
    let mut content_length = 0usize;

    loop {
        let read = stream.read(&mut buf)?;
        if read == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..read]);
        if header_end.is_none() {
            if let Some(pos) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let headers = String::from_utf8_lossy(&raw[..pos]);
                for line in headers.lines() {
                    if let Some((name, value)) = line.split_once(':') {
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if raw.len() >= end + content_length {
                break;
            }
        }
    }

    let request_text = String::from_utf8_lossy(&raw);
    let path = request_text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/");
    let body = header_end
        .map(|end| String::from_utf8_lossy(&raw[end..]).to_string())
        .unwrap_or_default();

    let response_body = if path == "/v1/chat/completions" {
        if body.contains("grounded_repair_context") || body.contains("repo_read_file") {
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Grounded failure in src/lib.rs: add() returns a - b instead of a + b."
                    }
                }],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 20,
                    "total_tokens": 70
                }
            })
            .to_string()
        } else {
            let plan_json = json!({
                "schema_version": "planner-response-v1",
                "steps": [{
                    "file_path": "src/lib.rs",
                    "instruction": "Fix add() to return a + b",
                    "priority": 0.9,
                    "estimated_tokens": 128
                }]
            })
            .to_string();
            json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": plan_json
                    }
                }],
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 40,
                    "total_tokens": 120
                }
            })
            .to_string()
        }
    } else {
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": edit_content
                }
            }],
            "usage": {
                "prompt_tokens": 60,
                "completion_tokens": 30,
                "total_tokens": 90
            }
        })
        .to_string()
    };

    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        response_body.len(),
        response_body
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

fn setup_failing_rust_repo(root: &Path, server: &StubServer) {
    fs::create_dir_all(root.join("src")).expect("src dir should be created");
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("Cargo.toml should be written");
    fs::write(
        root.join("src/lib.rs"),
        "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn adds_numbers() {\n        assert_eq!(add(2, 3), 5);\n    }\n}\n",
    )
    .expect("src/lib.rs should be written");

    let bin = assert_cmd::cargo::cargo_bin!("mercury-cli");
    Command::new(bin)
        .current_dir(root)
        .arg("init")
        .assert()
        .success();

    let config_path = root.join(".mercury").join("config.toml");
    let config = fs::read_to_string(&config_path).expect("config.toml should exist");
    let updated = config
        .replace(
            "https://api.inceptionlabs.ai/v1/chat/completions",
            &server.mercury2_endpoint(),
        )
        .replace(
            "https://api.inceptionlabs.ai/v1",
            &server.mercury_edit_endpoint(),
        )
        .replace("lint_after_write = true", "lint_after_write = false")
        .replace("max_concurrency = 20", "max_concurrency = 1")
        .replace(
            "mercury2_critique_on_failure = true",
            "mercury2_critique_on_failure = false",
        );
    fs::write(&config_path, updated).expect("updated config.toml should be written");
}

#[test]
fn cli_help_uses_plain_rust_repair_descriptions() {
    let bin = assert_cmd::cargo::cargo_bin!("mercury-cli");
    for args in [
        vec!["--help"],
        vec!["plan", "--help"],
        vec!["status", "--help"],
        vec!["fix", "--help"],
    ] {
        let output = Command::new(bin)
            .args(&args)
            .output()
            .expect("help command should run");
        assert!(output.status.success(), "help {:?} should succeed", args);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let lower = stdout.to_lowercase();
        assert!(
            !lower.contains("diffusion"),
            "help {:?} should not mention diffusion:\n{stdout}",
            args
        );
        assert!(
            !lower.contains("thermal"),
            "help {:?} should not mention thermal:\n{stdout}",
            args
        );
        assert!(
            !lower.contains("commit"),
            "help {:?} should not mention commit:\n{stdout}",
            args
        );
    }

    let root_help = String::from_utf8_lossy(
        &Command::new(bin)
            .arg("--help")
            .output()
            .expect("root help should run")
            .stdout,
    )
    .to_string();
    assert!(root_help.contains("Rust cargo verifier repair"));

    let fix_help = String::from_utf8_lossy(
        &Command::new(bin)
            .args(["fix", "--help"])
            .output()
            .expect("fix help should run")
            .stdout,
    )
    .to_string();
    assert!(fix_help.contains("Plan, patch, and verify"));
}

#[test]
fn status_commands_display_plain_priority_labels_and_short_worker_ids() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let bin = assert_cmd::cargo::cargo_bin!("mercury-cli");
    Command::new(bin)
        .current_dir(temp.path())
        .arg("init")
        .assert()
        .success();

    let empty_status = String::from_utf8_lossy(
        &Command::new(bin)
            .current_dir(temp.path())
            .arg("status")
            .output()
            .expect("status should run")
            .stdout,
    )
    .to_string();
    assert!(empty_status.contains("No file priority data yet"));
    assert!(!empty_status.contains("No thermal data"));
    assert!(!empty_status.contains("Thermal Field"));

    let db = ThermalDb::open(&temp.path().join(".mercury").join("thermal.db"))
        .expect("thermal db should open");
    let swarm_id = db.init_swarm().expect("swarm should init");
    db.update_swarm_state(swarm_id, 3, 1, 1500, 0.045, 0.72, 2)
        .expect("swarm state should update");
    db.upsert_aggregate("src/lib.rs", 0.85, 0.85, 1)
        .expect("aggregate should upsert");
    let full_uuid = "550e8400-e29b-41d4-a716-446655440000";
    db.log_agent_spawn(full_uuid, "repair:verify", "src/lib.rs")
        .expect("agent should log");

    let heatmap_out = String::from_utf8_lossy(
        &Command::new(bin)
            .current_dir(temp.path())
            .args(["status", "--heatmap"])
            .output()
            .expect("status --heatmap should run")
            .stdout,
    )
    .to_string();
    assert!(heatmap_out.contains("PRIORITY"));
    assert!(heatmap_out.contains("HIGH"));
    assert!(heatmap_out.contains("workers: 1"));
    assert!(!heatmap_out.contains("Thermal Field"));
    assert!(!heatmap_out.contains("(no thermal data)"));

    let agents_out = String::from_utf8_lossy(
        &Command::new(bin)
            .current_dir(temp.path())
            .args(["status", "--agents"])
            .output()
            .expect("status --agents should run")
            .stdout,
    )
    .to_string();
    assert!(agents_out.contains("Active Workers (1):"));
    assert!(agents_out.contains("550e8400"));
    assert!(!agents_out.contains(full_uuid));

    let budget_out = String::from_utf8_lossy(
        &Command::new(bin)
            .current_dir(temp.path())
            .args(["status", "--budget"])
            .output()
            .expect("status --budget should run")
            .stdout,
    )
    .to_string();
    assert!(budget_out.contains("Workers spawned: 3"));
    assert!(budget_out.contains("Repair passes: 2"));
    assert!(!budget_out.contains("Temperature:"));
    assert!(!budget_out.contains("Iteration:"));
}

#[test]
fn fix_exits_zero_on_verified_repair_and_nonzero_on_unrepairable_failure() {
    let bin = assert_cmd::cargo::cargo_bin!("mercury-cli");

    // 1. Verified repair exits with code 0.
    let fixed_source = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn adds_numbers() {\n        assert_eq!(add(2, 3), 5);\n    }\n}\n".to_string();
    let ok_server = StubServer::start(fixed_source);
    let ok_temp = tempfile::tempdir().expect("tempdir should be created");
    setup_failing_rust_repo(ok_temp.path(), &ok_server);

    let ok_output = Command::new(bin)
        .current_dir(ok_temp.path())
        .env("INCEPTION_API_KEY", "test-key")
        .args(["fix", "Fix add() returning a - b"])
        .output()
        .expect("fix command should run");
    assert!(
        ok_output.status.success(),
        "verified repair should exit 0.\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&ok_output.stdout),
        String::from_utf8_lossy(&ok_output.stderr)
    );
    let ok_stdout = String::from_utf8_lossy(&ok_output.stdout);
    assert!(!ok_stdout.contains("[7/7] Complete!"));

    // 2. Unrepairable failure exits with non-zero status and reports headline + failure rollup.
    let broken_source = "pub fn add(a: i32, b: i32) -> i32 {\n    a - b - 1\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn adds_numbers() {\n        assert_eq!(add(2, 3), 5);\n    }\n}\n".to_string();
    let fail_server = StubServer::start(broken_source);
    let fail_temp = tempfile::tempdir().expect("tempdir should be created");
    setup_failing_rust_repo(fail_temp.path(), &fail_server);

    let fail_output = Command::new(bin)
        .current_dir(fail_temp.path())
        .env("INCEPTION_API_KEY", "test-key")
        .args(["fix", "Fix add() returning a - b"])
        .output()
        .expect("fix command should run");
    assert!(
        !fail_output.status.success(),
        "unrepairable failure must exit non-zero"
    );
    let fail_stdout = String::from_utf8_lossy(&fail_output.stdout);
    let fail_stderr = String::from_utf8_lossy(&fail_output.stderr);
    assert!(!fail_stdout.contains("[7/7] Complete!"));
    assert!(
        fail_stderr.contains("no accepted patch"),
        "stderr should include fix_summary_headline:\n{fail_stderr}"
    );
    assert!(
        fail_stderr.contains("candidate verification failed"),
        "stderr should include fix_failure_reason_rollup:\n{fail_stderr}"
    );

    let runs_dir = fail_temp.path().join(".mercury").join("runs");
    let run_dir = fs::read_dir(&runs_dir)
        .expect("runs dir should exist")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.is_dir())
        .expect("run artifact dir should exist");
    let summary: Value = serde_json::from_str(
        &fs::read_to_string(run_dir.join("summary-index.json"))
            .expect("summary-index.json should exist"),
    )
    .expect("summary-index.json should be valid JSON");
    assert_eq!(summary["headline"], "no accepted patch");
    assert_eq!(
        summary["failure_reason_rollup"],
        "candidate verification failed"
    );
}

struct MockEditApi {
    response: String,
}

impl MercuryEditApi for MockEditApi {
    async fn apply(&self, _payload: &EditPayload) -> Result<(String, ApiUsage), ApiError> {
        Ok((
            self.response.clone(),
            ApiUsage {
                tokens_used: 10,
                cost_usd: 0.001,
            },
        ))
    }

    async fn complete(&self, _payload: &CompletePayload) -> Result<(String, ApiUsage), ApiError> {
        Ok((
            self.response.clone(),
            ApiUsage {
                tokens_used: 10,
                cost_usd: 0.001,
            },
        ))
    }

    async fn next_edit(&self, _payload: &NextEditPayload) -> Result<(String, ApiUsage), ApiError> {
        Ok((
            self.response.clone(),
            ApiUsage {
                tokens_used: 10,
                cost_usd: 0.001,
            },
        ))
    }

    async fn next_edit_with_path(
        &self,
        _file_path: &str,
        _payload: &NextEditPayload,
    ) -> Result<(String, ApiUsage), ApiError> {
        Ok((
            self.response.clone(),
            ApiUsage {
                tokens_used: 10,
                cost_usd: 0.001,
            },
        ))
    }
}

struct MockMercury2Api;

impl Mercury2Api for MockMercury2Api {
    async fn chat(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
    ) -> Result<(String, ApiUsage), ApiError> {
        Ok((
            String::new(),
            ApiUsage {
                tokens_used: 0,
                cost_usd: 0.0,
            },
        ))
    }

    async fn chat_json(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
    ) -> Result<(ThermalAssessment, ApiUsage), ApiError> {
        Ok((
            ThermalAssessment {
                complexity_score: 0.2,
                dependency_score: 0.2,
                risk_score: 0.2,
                churn_score: 0.1,
                reasoning: "mock".to_string(),
                suggested_action: "edit".to_string(),
            },
            ApiUsage {
                tokens_used: 0,
                cost_usd: 0.0,
            },
        ))
    }

    async fn chat_json_schema_value(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
        _schema_name: &str,
        _schema: Value,
    ) -> Result<(Value, ApiUsage), ApiError> {
        Ok((
            json!({}),
            ApiUsage {
                tokens_used: 0,
                cost_usd: 0.0,
            },
        ))
    }
}

#[tokio::test]
async fn execute_plan_steps_with_progress_emits_step_and_final_verification_events() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    fs::create_dir_all(temp.path().join("src")).expect("src dir should be created");
    fs::write(
        temp.path().join("src/lib.rs"),
        "pub fn value() -> i32 { 1 }\n",
    )
    .expect("src/lib.rs should be written");

    let db = ThermalDb::in_memory().expect("in-memory db should open");
    db.init_swarm().expect("swarm should init");

    let plan = ExecutionPlan {
        steps: vec![PlanStep {
            file_path: RepoRelativePath::new("src/lib.rs").expect("relative path should parse"),
            instruction: "Return 2 from value()".to_string(),
            priority: 0.85,
            estimated_tokens: 100,
        }],
        estimated_cost: 0.01,
        estimated_tokens: Some(100),
        constitutional_prompt: String::new(),
    };
    let patcher = Patcher::new(MockEditApi {
        response: "pub fn value() -> i32 { 2 }\n".to_string(),
    });
    let verifier = Verifier::<MockMercury2Api>::new(
        VerifyConfig {
            parse_before_write: true,
            test_after_write: false,
            lint_after_write: false,
            mercury2_critique_on_failure: false,
            test_command: String::new(),
            lint_command: String::new(),
        },
        None,
    );
    let scheduler = Scheduler::new(SchedulerConfig {
        max_concurrency: 1,
        max_cost_per_command: 1.0,
        retry_limit: 1,
        backoff_base_ms: 10,
        decay_half_life_seconds: 60.0,
        hot_threshold: 0.7,
        cool_threshold: 0.3,
    });

    let events = Arc::new(Mutex::new(Vec::<PlanProgressEvent>::new()));
    let events_sink = Arc::clone(&events);
    let callback = move |event: PlanProgressEvent| {
        events_sink.lock().expect("lock should succeed").push(event);
    };

    let summary = execute_plan_steps_with_progress(
        &plan,
        &patcher,
        &verifier,
        &scheduler,
        &db,
        temp.path(),
        None,
        Some(&callback),
    )
    .await
    .expect("plan execution should succeed");

    assert!(summary.applied);
    assert!(summary.final_bundle_verified);

    let recorded = events.lock().expect("lock should succeed");
    assert!(
        recorded
            .iter()
            .any(|event| matches!(event, PlanProgressEvent::StepStarted { file_path, .. } if file_path == "src/lib.rs")),
        "should emit StepStarted: {:?}",
        *recorded
    );
    assert!(
        recorded.iter().any(|event| matches!(
            event,
            PlanProgressEvent::CandidateEvaluated { verified: true, .. }
        )),
        "should emit CandidateEvaluated: {:?}",
        *recorded
    );
    assert!(
        recorded.iter().any(|event| matches!(
            event,
            PlanProgressEvent::StepCompleted { accepted: true, .. }
        )),
        "should emit StepCompleted: {:?}",
        *recorded
    );
    assert!(
        recorded.iter().any(|event| matches!(
            event,
            PlanProgressEvent::FinalVerificationStarted { file_count: 1 }
        )),
        "should emit FinalVerificationStarted: {:?}",
        *recorded
    );
    assert!(
        recorded.iter().any(|event| matches!(
            event,
            PlanProgressEvent::FinalVerificationFinished {
                verified: true,
                applied: true
            }
        )),
        "should emit FinalVerificationFinished: {:?}",
        *recorded
    );

    for event in recorded.iter() {
        let formatted = presentation::format_step_progress_event(event);
        assert!(!formatted.is_empty());
        assert!(!formatted.contains("Thermal"));
    }
}
