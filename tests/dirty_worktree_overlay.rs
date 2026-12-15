use std::fs;
use std::path::Path;
use std::process::Command;

use mercury_cli::api::{
    ApiError, ApiUsage, CompletePayload, EditPayload, Mercury2Api, MercuryEditApi, NextEditPayload,
};
use mercury_cli::engine::{
    execute_plan_steps, ExecutionPlan, Patcher, PlanStep, Scheduler, SchedulerConfig, Verifier,
    VerifyConfig,
};
use mercury_cli::repo::RepoRelativePath;
use mercury_cli::ThermalDb;

struct ScriptedEditApi;

impl MercuryEditApi for ScriptedEditApi {
    async fn apply(&self, payload: &EditPayload) -> Result<(String, ApiUsage), ApiError> {
        let candidate = payload
            .update_snippet
            .strip_prefix("REPLACE:")
            .unwrap_or(&payload.update_snippet)
            .to_string();

        Ok((
            candidate,
            ApiUsage {
                tokens_used: 42,
                cost_usd: 0.001,
            },
        ))
    }

    async fn complete(&self, _payload: &CompletePayload) -> Result<(String, ApiUsage), ApiError> {
        Ok((String::new(), ApiUsage::default()))
    }

    async fn next_edit(&self, _payload: &NextEditPayload) -> Result<(String, ApiUsage), ApiError> {
        Ok((String::new(), ApiUsage::default()))
    }

    async fn next_edit_with_path(
        &self,
        _current_file_path: &str,
        payload: &NextEditPayload,
    ) -> Result<(String, ApiUsage), ApiError> {
        self.next_edit(payload).await
    }
}

struct UnusedMercury2Api;

impl Mercury2Api for UnusedMercury2Api {
    async fn chat(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
    ) -> Result<(String, ApiUsage), ApiError> {
        Ok(("no critique".to_string(), ApiUsage::default()))
    }

    async fn chat_json(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
    ) -> Result<(mercury_cli::api::ThermalAssessment, ApiUsage), ApiError> {
        unreachable!("unused in dirty worktree integration test")
    }

    async fn chat_json_schema_value(
        &self,
        _system: &str,
        _user: &str,
        _max_tokens: u32,
        _schema_name: &str,
        _schema: serde_json::Value,
    ) -> Result<(serde_json::Value, ApiUsage), ApiError> {
        unreachable!("unused in dirty worktree integration test")
    }
}

fn run_git(dir: &Path, args: &[&str]) {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_AUTHOR_NAME", "Mercury Tests")
        .env("GIT_AUTHOR_EMAIL", "mercury@example.com")
        .env("GIT_COMMITTER_NAME", "Mercury Tests")
        .env("GIT_COMMITTER_EMAIL", "mercury@example.com")
        .output()
        .expect("git command should run");
    assert!(
        output.status.success(),
        "git -C {} {} failed: {}",
        dir.display(),
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn execute_plan_steps_verifies_against_dirty_tree_and_excludes_preexisting_dirty_edits_from_patch(
) {
    let temp = tempfile::tempdir().expect("tempdir");
    let project_root = temp.path();

    run_git(project_root, &["init", "-q"]);
    run_git(
        project_root,
        &["config", "user.email", "mercury@example.com"],
    );
    run_git(project_root, &["config", "user.name", "Mercury Tests"]);

    fs::create_dir_all(project_root.join("src")).unwrap();
    fs::write(
        project_root.join("Cargo.toml"),
        concat!(
            "[package]\n",
            "name = \"dirty-plan-overlay\"\n",
            "version = \"0.1.0\"\n",
            "edition = \"2021\"\n"
        ),
    )
    .unwrap();
    fs::write(
        project_root.join("src/sibling.rs"),
        "pub fn base() -> i32 {\n    1\n}\n",
    )
    .unwrap();
    fs::write(
        project_root.join("src/lib.rs"),
        concat!(
            "mod sibling;\n\n",
            "pub fn value() -> i32 {\n",
            "    sibling::base()\n",
            "}\n\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    #[test]\n",
            "    fn check() {\n",
            "        assert_eq!(super::value(), 1);\n",
            "    }\n",
            "}\n"
        ),
    )
    .unwrap();
    run_git(project_root, &["add", "."]);
    run_git(project_root, &["commit", "-m", "initial commit"]);

    // Pre-existing uncommitted sibling edit, untracked helper file, and dirty target file.
    fs::write(
        project_root.join("src/sibling.rs"),
        "pub fn base() -> i32 {\n    40\n}\n",
    )
    .unwrap();
    fs::write(
        project_root.join("src/extra.rs"),
        "pub fn bonus() -> i32 {\n    2\n}\n",
    )
    .unwrap();
    fs::write(
        project_root.join("src/lib.rs"),
        concat!(
            "mod extra;\n",
            "mod sibling;\n\n",
            "pub fn value() -> i32 {\n",
            "    sibling::base()\n",
            "}\n\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    #[test]\n",
            "    fn check() {\n",
            "        assert_eq!(super::value(), 42);\n",
            "    }\n",
            "}\n"
        ),
    )
    .unwrap();

    let repaired_lib = concat!(
        "mod extra;\n",
        "mod sibling;\n\n",
        "pub fn value() -> i32 {\n",
        "    sibling::base() + extra::bonus()\n",
        "}\n\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    #[test]\n",
        "    fn check() {\n",
        "        assert_eq!(super::value(), 42);\n",
        "    }\n",
        "}\n"
    );

    let plan = ExecutionPlan {
        constitutional_prompt: "Fix value() using dirty sibling and untracked extra helper"
            .to_string(),
        steps: vec![PlanStep {
            file_path: RepoRelativePath::new("src/lib.rs").unwrap(),
            instruction: format!("REPLACE:{repaired_lib}"),
            priority: 0.9,
            estimated_tokens: 100,
        }],
        estimated_cost: 0.01,
        estimated_tokens: Some(100),
    };

    let patcher = Patcher::new(ScriptedEditApi);
    let verifier = Verifier::new(
        VerifyConfig {
            parse_before_write: true,
            test_after_write: true,
            lint_after_write: false,
            mercury2_critique_on_failure: false,
            test_command: "cargo test --quiet".to_string(),
            lint_command: "cargo clippy".to_string(),
        },
        None::<UnusedMercury2Api>,
    );
    let scheduler = Scheduler::new(SchedulerConfig {
        max_concurrency: 1,
        ..SchedulerConfig::default()
    });
    let db = ThermalDb::in_memory().unwrap();

    let summary = execute_plan_steps(
        &plan,
        &patcher,
        &verifier,
        &scheduler,
        &db,
        project_root,
        None,
    )
    .await
    .expect("execute_plan_steps should succeed against dirty working tree");

    assert!(summary.final_bundle_verified, "final bundle should verify");
    assert!(summary.applied, "repaired target file should be applied");
    assert_eq!(
        fs::read_to_string(project_root.join("src/lib.rs")).unwrap(),
        repaired_lib
    );

    let run_root = summary.run_root.expect("run_root should be recorded");
    let accepted_patch =
        fs::read_to_string(run_root.join("accepted.patch")).expect("accepted.patch should exist");

    assert!(
        accepted_patch.contains("-    sibling::base()\n+    sibling::base() + extra::bonus()"),
        "accepted.patch should contain Mercury's repair diff:\n{accepted_patch}"
    );
    assert!(
        !accepted_patch.contains("src/sibling.rs"),
        "accepted.patch must exclude pre-existing uncommitted sibling edits:\n{accepted_patch}"
    );
    assert!(
        !accepted_patch.contains("src/extra.rs"),
        "accepted.patch must exclude pre-existing untracked helper files:\n{accepted_patch}"
    );
    assert!(
        !accepted_patch.contains("+mod extra;"),
        "accepted.patch must exclude pre-existing dirty edits to target file:\n{accepted_patch}"
    );
    assert!(
        !accepted_patch.contains("+        assert_eq!(super::value(), 42);"),
        "accepted.patch must exclude pre-existing dirty test edits:\n{accepted_patch}"
    );
}
