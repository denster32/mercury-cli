use std::collections::BTreeMap;
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use mercury_cli::api::{
    ApiError, ApiUsage, Mercury2Api, ToolCall, ToolCallFunction, ToolDefinition,
};
use mercury_cli::engine::{Verifier, VerifyConfig};
use mercury_cli::redaction::Redactor;
use mercury_cli::verification::{
    build_allowlisted_verifier_command, gather_grounded_repair_context,
    parse_allowlisted_verifier_parts, RepoToolExecutor, RUN_TESTS_TOOL,
};
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::sync::{Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard};

type ToolResponses = Arc<Mutex<Vec<(String, Vec<ToolCall>)>>>;

static ENV_LOCK: LazyLock<AsyncMutex<()>> = LazyLock::new(|| AsyncMutex::new(()));

fn lock_env() -> AsyncMutexGuard<'static, ()> {
    ENV_LOCK.blocking_lock()
}

async fn lock_env_async() -> AsyncMutexGuard<'static, ()> {
    ENV_LOCK.lock().await
}

#[derive(Clone)]
struct FakeMercuryApi {
    responses: ToolResponses,
}

impl FakeMercuryApi {
    fn new(responses: Vec<(String, Vec<ToolCall>)>) -> Self {
        Self {
            responses: Arc::new(Mutex::new(responses.into_iter().rev().collect())),
        }
    }
}

impl Mercury2Api for FakeMercuryApi {
    async fn chat(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
    ) -> Result<(String, ApiUsage), ApiError> {
        Ok((String::new(), ApiUsage::default()))
    }

    async fn chat_json(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
    ) -> Result<(mercury_cli::api::ThermalAssessment, ApiUsage), ApiError> {
        unreachable!()
    }

    async fn chat_json_schema_value(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
        _schema_name: &str,
        _schema: Value,
    ) -> Result<(Value, ApiUsage), ApiError> {
        unreachable!()
    }

    async fn chat_with_tools(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
        _tools: Vec<ToolDefinition>,
        _tool_choice: Option<mercury_cli::api::ToolChoice>,
    ) -> Result<(String, Vec<ToolCall>, ApiUsage), ApiError> {
        let mut responses = self.responses.lock().expect("responses mutex poisoned");
        let (text, tool_calls) = responses.pop().unwrap_or_default();
        Ok((
            text,
            tool_calls,
            ApiUsage {
                tokens_used: 7,
                cost_usd: 0.0007,
            },
        ))
    }
}

#[test]
fn builder_injects_ci_safe_noninteractive_env_defaults() {
    let _guard = lock_env();
    let saved = save_env(&["CI", "GITHUB_ACTIONS", "MERCURY_NONINTERACTIVE"]);
    set_env("CI", Some("1"));
    set_env("GITHUB_ACTIONS", None);
    set_env("MERCURY_NONINTERACTIVE", None);

    let temp = tempdir().expect("tempdir should be created");
    let parts =
        parse_allowlisted_verifier_parts("env RUSTFLAGS=-Dwarnings cargo test --quiet").unwrap();
    let command =
        build_allowlisted_verifier_command(&parts, temp.path()).expect("verifier should build");

    restore_env(saved);

    let envs = command_envs(&command);
    assert_eq!(envs.get("RUSTFLAGS"), Some(&Some("-Dwarnings".to_string())));
    assert_eq!(envs.get("CI"), Some(&Some("1".to_string())));
    assert_eq!(
        envs.get("MERCURY_NONINTERACTIVE"),
        Some(&Some("1".to_string()))
    );
    assert_eq!(envs.get("NO_COLOR"), Some(&Some("1".to_string())));
    assert_eq!(
        envs.get("CARGO_TERM_COLOR"),
        Some(&Some("never".to_string()))
    );
    assert_eq!(
        envs.get("GIT_TERMINAL_PROMPT"),
        Some(&Some("0".to_string()))
    );
}

#[test]
fn builder_respects_explicit_verifier_env_overrides() {
    let _guard = lock_env();
    let saved = save_env(&["CI", "GITHUB_ACTIONS", "MERCURY_NONINTERACTIVE"]);
    set_env("CI", Some("1"));
    set_env("GITHUB_ACTIONS", None);
    set_env("MERCURY_NONINTERACTIVE", None);

    let temp = tempdir().expect("tempdir should be created");
    let parts = parse_allowlisted_verifier_parts(
        "env CI=0 MERCURY_NONINTERACTIVE=0 NO_COLOR=0 cargo test --quiet",
    )
    .unwrap();
    let command =
        build_allowlisted_verifier_command(&parts, temp.path()).expect("verifier should build");

    restore_env(saved);

    let envs = command_envs(&command);
    assert_eq!(envs.get("CI"), Some(&Some("0".to_string())));
    assert_eq!(
        envs.get("MERCURY_NONINTERACTIVE"),
        Some(&Some("0".to_string()))
    );
    assert_eq!(envs.get("NO_COLOR"), Some(&Some("0".to_string())));
    assert_eq!(
        envs.get("CARGO_TERM_COLOR"),
        Some(&Some("never".to_string()))
    );
}

#[test]
fn run_tests_emits_redacted_policy_and_audit_metadata() {
    let _guard = lock_env();
    let saved = save_env(&[
        "CI",
        "GITHUB_ACTIONS",
        "MERCURY_NONINTERACTIVE",
        "INCEPTION_API_KEY",
    ]);
    set_env("CI", Some("1"));
    set_env("GITHUB_ACTIONS", None);
    set_env("MERCURY_NONINTERACTIVE", None);
    set_env("INCEPTION_API_KEY", Some("supersecret-observability-token"));

    let temp = tempdir().expect("tempdir should be created");
    let project_root = temp.path().join("project");
    let workspace_root = temp.path().join("workspace");
    write_secret_failing_rust_project(&project_root);
    copy_dir_recursive(&project_root, &workspace_root);
    let executor = RepoToolExecutor::new(&project_root, &workspace_root);

    let result = executor.execute_named(
        None,
        RUN_TESTS_TOOL,
        json!({"command": "env INCEPTION_API_KEY=supersecret-observability-token cargo test --quiet"}),
    );

    restore_env(saved);

    assert!(
        result.success,
        "run_tests should execute even when tests fail"
    );
    assert_eq!(result.output["success"], Value::Bool(false));
    assert_eq!(
        result.output["policy"]["allowlist_enforced"],
        Value::Bool(true)
    );
    assert_eq!(
        result.output["policy"]["secret_redaction_enabled"],
        Value::Bool(true)
    );
    assert_eq!(result.output["policy"]["noninteractive"], Value::Bool(true));
    assert_eq!(
        result.output["policy"]["isolation_mode"],
        Value::String("repo_copy".to_string())
    );
    assert_eq!(
        result.output["audit"]["event"],
        Value::String("verifier_command_completed".to_string())
    );
    assert_eq!(
        result.output["audit"]["decision"],
        Value::String("failed".to_string())
    );
    assert_eq!(
        result.output["command_parts"][1],
        Value::String("INCEPTION_API_KEY=[REDACTED]".to_string())
    );

    let serialized = serde_json::to_string(&result.output).expect("output should serialize");
    assert!(!serialized.contains("supersecret-observability-token"));
    assert!(serialized.contains("INCEPTION_API_KEY=[REDACTED]"));
    assert!(serialized.contains("panic secret=[REDACTED]"));
}

#[test]
fn run_tests_rejection_emits_structured_audit_metadata() {
    let _guard = lock_env();
    let saved = save_env(&[
        "CI",
        "GITHUB_ACTIONS",
        "MERCURY_NONINTERACTIVE",
        "INCEPTION_API_KEY",
    ]);
    set_env("CI", Some("1"));
    set_env("GITHUB_ACTIONS", None);
    set_env("MERCURY_NONINTERACTIVE", None);
    set_env("INCEPTION_API_KEY", Some("topsecret"));

    let temp = tempdir().expect("tempdir should be created");
    let executor = RepoToolExecutor::new(temp.path(), temp.path().join("workspace"));
    let result = executor.execute_named(
        None,
        RUN_TESTS_TOOL,
        json!({"command": "env INCEPTION_API_KEY=topsecret cargo test && cargo clippy"}),
    );

    restore_env(saved);

    assert!(!result.success);
    assert!(result.output["error"]
        .as_str()
        .expect("error should be a string")
        .contains("shell composition"));
    assert_eq!(
        result.output["policy"]["allowlist_enforced"],
        Value::Bool(true)
    );
    assert_eq!(
        result.output["audit"]["event"],
        Value::String("verifier_command_rejected".to_string())
    );
    assert_eq!(
        result.output["audit"]["rejection_reason"],
        Value::String("shell_composition".to_string())
    );
    let serialized = serde_json::to_string(&result.output).expect("output should serialize");
    assert!(!serialized.contains("topsecret"));
    assert!(serialized.contains("INCEPTION_API_KEY=[REDACTED]"));
}

#[tokio::test]
async fn grounded_context_redacts_verifier_commands_and_tool_arguments() {
    let _guard = lock_env_async().await;
    let saved = save_env(&[
        "CI",
        "GITHUB_ACTIONS",
        "MERCURY_NONINTERACTIVE",
        "INCEPTION_API_KEY",
    ]);
    set_env("CI", Some("1"));
    set_env("GITHUB_ACTIONS", None);
    set_env("MERCURY_NONINTERACTIVE", None);
    set_env("INCEPTION_API_KEY", Some("grounding-secret"));

    let temp = tempdir().expect("tempdir should be created");
    let project_root = temp.path().join("project");
    write_passing_rust_project(&project_root);

    let api = FakeMercuryApi::new(vec![
        (
            "Use run_tests".to_string(),
            vec![ToolCall {
                id: "call-1".to_string(),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: RUN_TESTS_TOOL.to_string(),
                    arguments: json!({"command": "env INCEPTION_API_KEY=grounding-secret cargo test --quiet"}).to_string(),
                },
            }],
        ),
        ("Grounding complete".to_string(), Vec::new()),
    ]);

    let context = gather_grounded_repair_context(
        &api,
        &project_root,
        &VerifyConfig {
            parse_before_write: true,
            test_after_write: true,
            lint_after_write: false,
            mercury2_critique_on_failure: true,
            test_command: "env INCEPTION_API_KEY=grounding-secret cargo test --quiet".to_string(),
            lint_command: String::new(),
        },
        "Repair failing tests",
        None,
    )
    .await
    .expect("grounded repair context should succeed");

    restore_env(saved);

    assert_eq!(
        context.verifier_commands,
        vec!["env INCEPTION_API_KEY=[REDACTED] cargo test --quiet".to_string()]
    );
    assert_eq!(
        context.rounds[0].tool_calls[0].arguments["command"],
        Value::String("env INCEPTION_API_KEY=[REDACTED] cargo test --quiet".to_string())
    );
    let serialized = serde_json::to_string(&context).expect("context should serialize");
    assert!(!serialized.contains("grounding-secret"));
    assert!(serialized.contains("INCEPTION_API_KEY=[REDACTED]"));
}

fn write_passing_rust_project(project_root: &Path) {
    fs::create_dir_all(project_root.join("src")).expect("src directory should exist");
    fs::write(
        project_root.join("Cargo.toml"),
        r#"[package]
name = "runtime-security-pass"
version = "1.0.0-beta.1"
edition = "2021"

[workspace]
members = []
"#,
    )
    .expect("Cargo.toml should be written");
    fs::write(
        project_root.join("src/main.rs"),
        "fn main() { println!(\"ok\"); }\n",
    )
    .expect("main.rs should be written");
}

fn write_secret_failing_rust_project(project_root: &Path) {
    write_passing_rust_project(project_root);
    fs::create_dir_all(project_root.join("tests")).expect("tests directory should exist");
    fs::write(
        project_root.join("tests/redaction.rs"),
        r#"#[test]
fn leaks_secret() {
    let secret = std::env::var("INCEPTION_API_KEY").expect("secret set");
    println!("stdout secret={secret}");
    eprintln!("stderr secret={secret}");
    panic!("panic secret={secret}");
}
"#,
    )
    .expect("redaction test should be written");
}

fn copy_dir_recursive(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("destination directory should exist");
    for entry in fs::read_dir(source).expect("source directory should be readable") {
        let entry = entry.expect("directory entry should load");
        let source_path = entry.path();
        let destination_path = destination.join(entry.file_name());
        let metadata = entry.metadata().expect("metadata should load");
        if metadata.is_dir() {
            copy_dir_recursive(&source_path, &destination_path);
        } else if metadata.is_file() {
            fs::copy(&source_path, &destination_path).expect("file should copy");
        }
    }
}

fn command_envs(command: &Command) -> BTreeMap<String, Option<String>> {
    command
        .get_envs()
        .map(|(key, value)| (os_to_string(key), value.map(os_to_string)))
        .collect()
}

fn os_to_string(value: &OsStr) -> String {
    value.to_string_lossy().into_owned()
}

fn save_env(keys: &[&str]) -> Vec<(String, Option<String>)> {
    keys.iter()
        .map(|key| ((*key).to_string(), env::var(key).ok()))
        .collect()
}

fn restore_env(saved: Vec<(String, Option<String>)>) {
    for (key, value) in saved {
        set_env(&key, value.as_deref());
    }
}

fn set_env(key: &str, value: Option<&str>) {
    match value {
        Some(value) => {
            // SAFETY: integration tests serialize process env mutation with ENV_LOCK.
            unsafe { env::set_var(key, value) }
        }
        None => {
            // SAFETY: integration tests serialize process env mutation with ENV_LOCK.
            unsafe { env::remove_var(key) }
        }
    }
}

#[test]
fn redactor_honors_custom_api_key_env_and_skips_short_values() {
    let _guard = lock_env();
    let saved = save_env(&["CUSTOM_CORP_API_KEY", "SHORT_SECRET_ENV"]);
    set_env("CUSTOM_CORP_API_KEY", Some("corp-secret-value-9876"));
    set_env("SHORT_SECRET_ENV", Some("abc"));

    let redactor = Redactor::with_api_key_env(Some("CUSTOM_CORP_API_KEY"))
        .with_extra_env_var("SHORT_SECRET_ENV");

    let text = concat!(
        "leaked=corp-secret-value-9876\n",
        "normal text containing abc should remain intact\n",
        "SHORT_SECRET_ENV=abc\n",
        "Authorization: Bearer bearer-secret-token-42\n",
        "status=401 Authorization: Bearer mid-line-bearer-token-99\n",
    );
    let scrubbed = redactor.redact_text(text);

    restore_env(saved);

    assert!(!scrubbed.contains("corp-secret-value-9876"));
    assert!(scrubbed.contains("[REDACTED:CUSTOM_CORP_API_KEY]"));
    assert!(scrubbed.contains("normal text containing abc should remain intact"));
    assert!(scrubbed.contains("SHORT_SECRET_ENV=[REDACTED]"));
    assert!(!scrubbed.contains("bearer-secret-token-42"));
    assert!(!scrubbed.contains("mid-line-bearer-token-99"));

    let value = json!({
        "CUSTOM_CORP_API_KEY": "raw-custom-key",
        "api_key": "raw-api-key",
        "tokens_used": 120,
        "secret_redaction_enabled": true,
        "nested": {
            "authorization": "Bearer nested-secret",
            "note": "Authorization: Bearer inline-nested-token"
        }
    });
    let scrubbed_json = redactor.redact_json_value(value);
    assert_eq!(scrubbed_json["CUSTOM_CORP_API_KEY"], json!("[REDACTED]"));
    assert_eq!(scrubbed_json["api_key"], json!("[REDACTED]"));
    assert_eq!(scrubbed_json["tokens_used"], json!(120));
    assert_eq!(scrubbed_json["secret_redaction_enabled"], json!(true));
    assert_eq!(
        scrubbed_json["nested"]["authorization"],
        json!("[REDACTED]")
    );
    assert!(!scrubbed_json["nested"]["note"]
        .as_str()
        .expect("note should be a string")
        .contains("inline-nested-token"));
}

#[tokio::test]
async fn verifier_redacts_custom_api_key_env_and_preserves_failure_parsing() {
    let _guard = lock_env_async().await;
    let saved = save_env(&["INCEPTION_API_KEY", "CUSTOM_MERCURY_SECRET"]);
    set_env("INCEPTION_API_KEY", Some("inception-verifier-secret-111"));
    set_env("CUSTOM_MERCURY_SECRET", Some("custom-verifier-secret-222"));

    let temp = tempdir().expect("tempdir should be created");
    let project_root = temp.path().join("project");
    write_multi_secret_failing_rust_project(&project_root, "CUSTOM_MERCURY_SECRET");

    let verifier = Verifier::<FakeMercuryApi>::new(
        VerifyConfig {
            parse_before_write: false,
            test_after_write: true,
            lint_after_write: false,
            mercury2_critique_on_failure: false,
            test_command: "cargo test".to_string(),
            lint_command: String::new(),
        },
        None,
    )
    .with_api_key_env("CUSTOM_MERCURY_SECRET");

    let lib_path = project_root.join("src/lib.rs");
    let lib_source = fs::read_to_string(&lib_path).expect("src/lib.rs should exist");
    let result = verifier
        .verify(&lib_path, &lib_source, &project_root)
        .await
        .expect("verifier should complete");

    restore_env(saved);

    assert!(!result.test_ok);
    assert_eq!(result.command_results.len(), 1);
    let cmd_result = &result.command_results[0];
    assert!(
        cmd_result.parsed_failure.is_some(),
        "failure parser should still extract structured cargo test failure"
    );

    let serialized = serde_json::to_string(&result).expect("verify result should serialize");
    assert!(!serialized.contains("inception-verifier-secret-111"));
    assert!(!serialized.contains("custom-verifier-secret-222"));
    assert!(!serialized.contains("bearer-leak-token-333"));
    assert!(serialized.contains("[REDACTED:INCEPTION_API_KEY]"));
    assert!(serialized.contains("[REDACTED:CUSTOM_MERCURY_SECRET]"));
}

#[test]
fn fix_command_redacts_all_json_and_audit_artifacts_with_custom_api_key_env() {
    let temp = tempdir().expect("tempdir should be created");
    let project_root = temp.path().join("project");
    write_multi_secret_failing_rust_project(&project_root, "CUSTOM_MERCURY_SECRET");

    let fixed_lib = fs::read_to_string(project_root.join("src/lib.rs"))
        .expect("src/lib.rs should exist")
        .replace(
            "pub fn value() -> i32 {\n    1\n}",
            "pub fn value() -> i32 {\n    99\n}",
        );
    let stub = SecurityStubServer::start(fixed_lib);
    write_mercury_config(
        &project_root,
        &stub,
        "CUSTOM_MERCURY_SECRET",
        "cargo test -- --nocapture",
    );

    let bin = assert_cmd::cargo::cargo_bin!("mercury-cli");
    let output = Command::new(bin)
        .current_dir(&project_root)
        .env("INCEPTION_API_KEY", "fix-inception-secret-aaa")
        .env("CUSTOM_MERCURY_SECRET", "fix-custom-secret-bbb")
        .args([
            "fix",
            "Repair failing test with Authorization: Bearer fix-goal-bearer-ccc",
            "--max-agents",
            "1",
            "--max-cost",
            "1.0",
            "--noninteractive",
        ])
        .output()
        .expect("mercury-cli fix should execute");

    assert!(
        output.status.success(),
        "mercury-cli fix should complete and write run artifacts; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    let run_dir = latest_run_dir(&project_root);
    for json_file in [
        "execution-summary.json",
        "final-verification.json",
        "plan.json",
        "agent-logs.json",
    ] {
        let path = run_dir.join(json_file);
        assert!(path.exists(), "expected artifact {json_file} to exist");
        let raw = fs::read_to_string(&path).expect("artifact should be readable");
        let parsed: Value = serde_json::from_str(&raw).expect("artifact should be valid JSON");
        assert!(
            parsed.is_object() || parsed.is_array(),
            "{json_file} should deserialize as JSON"
        );
        for secret in [
            "fix-inception-secret-aaa",
            "fix-custom-secret-bbb",
            "fix-goal-bearer-ccc",
            "bearer-leak-token-333",
        ] {
            assert!(
                !raw.contains(secret),
                "{json_file} leaked secret `{secret}`:\n{raw}"
            );
        }
    }

    let audit_raw =
        fs::read_to_string(run_dir.join("audit.log")).expect("audit.log should be readable");
    for line in audit_raw.lines() {
        let parsed: Value =
            serde_json::from_str(line).expect("audit.log line should be valid JSON");
        assert!(parsed.is_object());
    }
    for secret in [
        "fix-inception-secret-aaa",
        "fix-custom-secret-bbb",
        "fix-goal-bearer-ccc",
        "bearer-leak-token-333",
    ] {
        assert!(
            !audit_raw.contains(secret),
            "audit.log leaked secret `{secret}`:\n{audit_raw}"
        );
    }
}

#[test]
fn watch_repair_redacts_watch_and_failure_artifacts_with_custom_api_key_env() {
    let temp = tempdir().expect("tempdir should be created");
    let project_root = temp.path().join("project");
    write_multi_secret_failing_rust_project(&project_root, "CUSTOM_MERCURY_SECRET");

    let still_failing_lib = fs::read_to_string(project_root.join("src/lib.rs"))
        .expect("src/lib.rs should exist")
        .replace(
            "pub fn value() -> i32 {\n    1\n}",
            "pub fn value() -> i32 {\n    2\n}",
        );
    let stub = SecurityStubServer::start(still_failing_lib);
    write_mercury_config(&project_root, &stub, "CUSTOM_MERCURY_SECRET", "cargo test");

    let bin = assert_cmd::cargo::cargo_bin!("mercury-cli");
    let _output = Command::new(bin)
        .current_dir(&project_root)
        .env("INCEPTION_API_KEY", "watch-inception-secret-xxx")
        .env("CUSTOM_MERCURY_SECRET", "watch-custom-secret-yyy")
        .args(["watch", "cargo test", "--repair", "--noninteractive"])
        .output()
        .expect("mercury-cli watch --repair should execute");

    let watch_dir = find_watch_run_dir(&project_root);
    for json_file in [
        "watch.json",
        "initial.failure.json",
        "confirmation.failure.json",
    ] {
        let path = watch_dir.join(json_file);
        assert!(
            path.exists(),
            "expected watch artifact {json_file} to exist"
        );
        let raw = fs::read_to_string(&path).expect("watch artifact should be readable");
        let parsed: Value =
            serde_json::from_str(&raw).expect("watch artifact should be valid JSON");
        assert!(parsed.is_object(), "{json_file} should be a JSON object");
        for secret in [
            "watch-inception-secret-xxx",
            "watch-custom-secret-yyy",
            "bearer-leak-token-333",
        ] {
            assert!(
                !raw.contains(secret),
                "{json_file} leaked secret `{secret}`:\n{raw}"
            );
        }
    }

    for text_file in [
        "initial.stdout.txt",
        "initial.stderr.txt",
        "confirmation.stdout.txt",
        "confirmation.stderr.txt",
        "audit.log",
    ] {
        let path = watch_dir.join(text_file);
        assert!(
            path.exists(),
            "expected watch text artifact {text_file} to exist"
        );
        let raw = fs::read_to_string(&path).expect("watch text artifact should be readable");
        for secret in [
            "watch-inception-secret-xxx",
            "watch-custom-secret-yyy",
            "bearer-leak-token-333",
        ] {
            assert!(
                !raw.contains(secret),
                "{text_file} leaked secret `{secret}`:\n{raw}"
            );
        }
    }
}

#[test]
fn repair_workflow_omits_api_keys_from_non_mercury_steps_and_scrubs_logs() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = fs::read_to_string(repo_root.join(".github/workflows/repair.yml"))
        .expect("repair workflow should exist");

    assert!(workflow.contains("base_env.pop(\"INCEPTION_API_KEY\", None)"));
    assert!(workflow.contains("base_env.pop(\"MERCURY_API_KEY\", None)"));
    assert!(workflow.contains("setup_result = run_bash(setup_command, worktree_dir, base_env)"));
    assert!(workflow.contains("baseline = run_bash(failure_command, worktree_dir, base_env)"));
    assert!(workflow.contains("post_verify = run_bash(failure_command, worktree_dir, base_env)"));
    assert!(workflow.contains(
        "init_result = run_bash(f\"{shlex.quote(str(mercury_bin))} init\", worktree_dir, mercury_env)"
    ));
    assert!(workflow.contains("repair = run_bash(repair_cmd, worktree_dir, mercury_env)"));
    assert!(
        workflow.contains("git_status = run_bash(\"git status --short\", worktree_dir, base_env)")
    );
    assert!(
        workflow.contains("path.write_text(redact_sensitive_text(content), encoding=\"utf-8\")")
    );

    // Extract the Python redaction helpers from repair.yml and execute them directly.
    let start_marker = "          SENSITIVE_ENV_VARS = (";
    let end_marker = "          def append_output(";
    let start = workflow
        .find(start_marker)
        .expect("repair.yml should define SENSITIVE_ENV_VARS");
    let end = workflow
        .find(end_marker)
        .expect("repair.yml should define append_output");
    let helper_snippet: String = workflow[start..end]
        .lines()
        .map(|line| line.strip_prefix("          ").unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");

    let temp = tempdir().expect("tempdir should be created");
    let script_path = temp.path().join("test_scrub.py");
    let log_path = temp.path().join("sample.log");
    let json_path = temp.path().join("sample.json");
    let script = format!(
        "import json, os, re\nfrom pathlib import Path\n\n{helper_snippet}\n\n\
write_text(Path({log:?}), 'key=ci-inception-secret-999\\nAuthorization: Bearer ci-bearer-secret-888\\napi_key=ci-inline-key-777\\nnormal=ok\\n')\n\
write_json(Path({json:?}), {{'api_key': 'raw-json-key', 'note': 'ci-inception-secret-999', 'status': 'ok'}})\n",
        log = log_path.to_string_lossy(),
        json = json_path.to_string_lossy(),
    );
    fs::write(&script_path, script).expect("python test script should be written");

    let py_output = Command::new("python3")
        .arg(&script_path)
        .env("INCEPTION_API_KEY", "ci-inception-secret-999")
        .output()
        .expect("python3 should execute repair.yml redaction helpers");
    assert!(
        py_output.status.success(),
        "python redaction test failed: {}",
        String::from_utf8_lossy(&py_output.stderr)
    );

    let scrubbed_log = fs::read_to_string(&log_path).expect("sample.log should exist");
    assert!(!scrubbed_log.contains("ci-inception-secret-999"));
    assert!(!scrubbed_log.contains("ci-bearer-secret-888"));
    assert!(!scrubbed_log.contains("ci-inline-key-777"));
    assert!(scrubbed_log.contains("[REDACTED:INCEPTION_API_KEY]"));
    assert!(scrubbed_log.contains("Authorization: [REDACTED]"));
    assert!(scrubbed_log.contains("api_key=[REDACTED]"));
    assert!(scrubbed_log.contains("normal=ok"));

    let scrubbed_json_raw = fs::read_to_string(&json_path).expect("sample.json should exist");
    let scrubbed_json: Value =
        serde_json::from_str(&scrubbed_json_raw).expect("sample.json should be valid JSON");
    assert_eq!(scrubbed_json["api_key"], json!("[REDACTED]"));
    assert_eq!(scrubbed_json["note"], json!("[REDACTED:INCEPTION_API_KEY]"));
    assert_eq!(scrubbed_json["status"], json!("ok"));
}

fn write_multi_secret_failing_rust_project(project_root: &Path, custom_env: &str) {
    fs::create_dir_all(project_root.join("src")).expect("src directory should exist");
    fs::create_dir_all(project_root.join("tests")).expect("tests directory should exist");
    fs::write(
        project_root.join("Cargo.toml"),
        r#"[package]
name = "runtime-security-redaction"
version = "0.1.0"
edition = "2021"

[workspace]
members = []
"#,
    )
    .expect("Cargo.toml should be written");
    fs::write(
        project_root.join("src/lib.rs"),
        "pub fn value() -> i32 {\n    1\n}\n",
    )
    .expect("src/lib.rs should be written");
    fs::write(
        project_root.join("tests/leaks.rs"),
        format!(
            r#"#[test]
fn leaks_all_secrets() {{
    let inception = std::env::var("INCEPTION_API_KEY").unwrap_or_default();
    let custom = std::env::var("{custom_env}").unwrap_or_default();
    println!("stdout inception={{inception}} custom={{custom}}");
    println!("Authorization: Bearer bearer-leak-token-333");
    eprintln!("stderr custom={{custom}} Authorization: Bearer bearer-leak-token-333");
    assert_eq!(
        runtime_security_redaction::value(),
        99,
        "panic inception={{inception}} custom={{custom}} Authorization: Bearer bearer-leak-token-333"
    );
}}
"#
        ),
    )
    .expect("tests/leaks.rs should be written");
}

fn write_mercury_config(
    project_root: &Path,
    stub: &SecurityStubServer,
    api_key_env: &str,
    test_command: &str,
) {
    let mercury_dir = project_root.join(".mercury");
    fs::create_dir_all(&mercury_dir).expect(".mercury dir should exist");
    fs::write(
        mercury_dir.join("config.toml"),
        format!(
            r#"[api]
mercury2_endpoint = "{}"
mercury_edit_endpoint = "{}"
api_key_env = "{api_key_env}"

[scheduler]
max_concurrency = 1
max_cost_per_command = 1.0
max_agents_per_command = 2
retry_limit = 0
backoff_base_ms = 1

[thermal]
decay_half_life_seconds = 3600.0
aggregation_method = "max"
rescan_on_git_pull = false
hot_threshold = 0.7
cool_threshold = 0.25
lock_cool_zones = false

[annealing]
enable_global_momentum = false
initial_temperature = 1.0
cooling_rate = 0.9
min_modification_threshold = 0.05

[verification]
parse_before_write = true
test_after_write = true
lint_after_write = false
mercury2_critique_on_failure = false
test_command = "{test_command}"
lint_command = ""

[constitutional]
style_guide = ""
architecture_rules = ""
naming_conventions = ""
"#,
            stub.mercury2_endpoint(),
            stub.mercury_edit_endpoint(),
        ),
    )
    .expect("config.toml should be written");
}

fn latest_run_dir(project_root: &Path) -> PathBuf {
    let runs_root = project_root.join(".mercury").join("runs");
    let mut dirs = fs::read_dir(&runs_root)
        .expect("runs directory should exist")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect::<Vec<_>>();
    dirs.sort();
    dirs.pop().expect("at least one run dir should exist")
}

fn find_watch_run_dir(project_root: &Path) -> PathBuf {
    let runs_root = project_root.join(".mercury").join("runs");
    let mut dirs = fs::read_dir(&runs_root)
        .expect("runs directory should exist")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir() && path.join("watch.json").exists())
        .collect::<Vec<_>>();
    dirs.sort();
    dirs.pop().expect("watch run dir should exist")
}

struct SecurityStubServer {
    addr: SocketAddr,
    base_url: String,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl SecurityStubServer {
    fn start(patched_source: String) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("stub listener should bind");
        listener
            .set_nonblocking(true)
            .expect("stub listener should be nonblocking");
        let addr = listener.local_addr().expect("local addr should exist");
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);

        let thread = thread::spawn(move || {
            while !thread_shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = handle_security_stub_connection(&mut stream, &patched_source);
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

impl Drop for SecurityStubServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn handle_security_stub_connection(
    stream: &mut TcpStream,
    patched_source: &str,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) if buffer.is_empty() => return Ok(()),
            Ok(0) => break None,
            Ok(read) => {
                buffer.extend_from_slice(&chunk[..read]);
                if let Some(index) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                    break Some(index + 4);
                }
            }
            Err(_) => return Ok(()),
        }
    };
    let Some(header_end) = header_end else {
        return Ok(());
    };
    let headers = String::from_utf8_lossy(&buffer[..header_end]).to_string();
    let path = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_string();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while buffer.len() < header_end + content_length {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
        }
    }

    let response_body = match path.as_str() {
        "/v1/chat/completions" => json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "schema_version": "planner-response-v1",
                        "steps": [{
                            "file_path": "src/lib.rs",
                            "instruction": "Update value() to attempt fixing the failing test.",
                            "priority": 1.0,
                            "estimated_tokens": 64
                        }],
                        "assessments": [{
                            "complexity_score": 0.1,
                            "dependency_score": 0.1,
                            "risk_score": 0.1,
                            "churn_score": 0.1,
                            "suggested_action": "refactor",
                            "reasoning": "Single-file repair."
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
        "/v1/apply/completions" | "/v1/edit/completions" => json!({
            "choices": [{
                "message": {
                    "content": patched_source
                }
            }],
            "usage": {
                "prompt_tokens": 8,
                "completion_tokens": 12,
                "total_tokens": 20,
                "cached_input_tokens": 0
            }
        })
        .to_string(),
        _ => json!({"choices": [{"message": {"content": ""}}]}).to_string(),
    };

    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
        response_body.len()
    )?;
    stream.flush()
}
