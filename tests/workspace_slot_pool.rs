use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use mercury_cli::engine::WorkspaceSlotPool;
use mercury_cli::repo::{cargo_target_slot_dir, worktree_pool_root, worktree_slot_dir};
use tempfile::tempdir;

#[cfg(unix)]
mod unix_mocks {
    use mercury_cli::api::{
        ApiError, ApiUsage, CompletePayload, EditPayload, Mercury2Api, MercuryEditApi,
        NextEditPayload, ThermalAssessment,
    };
    use serde_json::Value;

    pub struct NoopMercury2;

    impl Mercury2Api for NoopMercury2 {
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
        ) -> Result<(ThermalAssessment, ApiUsage), ApiError> {
            Err(ApiError::MaxRetries(0))
        }

        async fn chat_json_schema_value(
            &self,
            _system: &str,
            _user: &str,
            _max_tokens: u32,
            _schema_name: &str,
            _schema: Value,
        ) -> Result<(Value, ApiUsage), ApiError> {
            Err(ApiError::MaxRetries(0))
        }
    }

    pub struct FixedPatchEditApi {
        pub patched_content: String,
    }

    impl MercuryEditApi for FixedPatchEditApi {
        async fn apply(&self, _payload: &EditPayload) -> Result<(String, ApiUsage), ApiError> {
            Ok((
                self.patched_content.clone(),
                ApiUsage {
                    tokens_used: 16,
                    cost_usd: 0.0001,
                },
            ))
        }

        async fn next_edit(
            &self,
            _payload: &NextEditPayload,
        ) -> Result<(String, ApiUsage), ApiError> {
            Ok((
                self.patched_content.clone(),
                ApiUsage {
                    tokens_used: 16,
                    cost_usd: 0.0001,
                },
            ))
        }

        async fn next_edit_with_path(
            &self,
            _file_path: &str,
            _payload: &NextEditPayload,
        ) -> Result<(String, ApiUsage), ApiError> {
            Ok((
                self.patched_content.clone(),
                ApiUsage {
                    tokens_used: 16,
                    cost_usd: 0.0001,
                },
            ))
        }

        async fn complete(
            &self,
            _payload: &CompletePayload,
        ) -> Result<(String, ApiUsage), ApiError> {
            Ok((
                self.patched_content.clone(),
                ApiUsage {
                    tokens_used: 16,
                    cost_usd: 0.0001,
                },
            ))
        }
    }
}

fn init_git_repo(root: &Path) {
    run_git(root, &["init", "-q"]);
    run_git(root, &["config", "user.email", "mercury@example.com"]);
    run_git(root, &["config", "user.name", "Mercury Tests"]);
}

fn run_git(root: &Path, args: &[&str]) {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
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
        root.display(),
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn slot_pool_enforces_exclusive_concurrent_leases_and_releases_on_drop() {
    let temp = tempdir().expect("tempdir");
    let pool = Arc::new(WorkspaceSlotPool::new(temp.path(), 2));
    assert_eq!(pool.capacity(), 2);

    let lease_a = pool.acquire().await.expect("first lease");
    let lease_b = pool.acquire().await.expect("second lease");

    assert_ne!(lease_a.slot_index(), lease_b.slot_index());
    assert_ne!(lease_a.worktree_path(), lease_b.worktree_path());
    assert_ne!(lease_a.cargo_target_dir(), lease_b.cargo_target_dir());
    assert_eq!(
        lease_a.worktree_path(),
        worktree_slot_dir(temp.path(), lease_a.slot_index())
    );
    assert_eq!(
        lease_b.cargo_target_dir(),
        cargo_target_slot_dir(temp.path(), lease_b.slot_index())
    );
    assert!(
        pool.try_acquire().is_none(),
        "pool must not issue more leases than its capacity"
    );

    let waiter_pool = Arc::clone(&pool);
    let waiter = tokio::spawn(async move {
        let lease_c = waiter_pool.acquire().await.expect("third lease after drop");
        lease_c.slot_index()
    });

    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        !waiter.is_finished(),
        "third waiter must block until an active slot lease drops"
    );

    let released_slot = lease_a.slot_index();
    drop(lease_a);

    let acquired_slot = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiter should acquire once lease_a drops")
        .expect("waiter task should succeed");
    assert_eq!(acquired_slot, released_slot);

    drop(lease_b);
}

#[tokio::test]
async fn slot_pool_drop_cleans_up_worktrees_on_error_path() {
    let temp = tempdir().expect("tempdir");
    init_git_repo(temp.path());
    fs::create_dir_all(temp.path().join("src")).expect("mkdir src");
    fs::write(temp.path().join("src/lib.rs"), "pub fn ok() -> i32 { 1 }\n").expect("write lib");
    run_git(temp.path(), &["add", "."]);
    run_git(temp.path(), &["commit", "-m", "init"]);

    let result: Result<(), &str> = async {
        let pool = WorkspaceSlotPool::new(temp.path(), 2);
        let lease_0 = pool.acquire().await.expect("lease 0");
        let lease_1 = pool.acquire().await.expect("lease 1");
        lease_0.prepare(&HashMap::new()).await.expect("prepare 0");
        lease_1.prepare(&HashMap::new()).await.expect("prepare 1");
        assert!(lease_0.worktree_path().exists());
        assert!(lease_1.worktree_path().exists());
        Err("simulated failure")
    }
    .await;

    assert!(result.is_err());
    assert!(
        !worktree_slot_dir(temp.path(), 0).exists(),
        "slot-0 worktree must be removed when pool drops on error"
    );
    assert!(
        !worktree_slot_dir(temp.path(), 1).exists(),
        "slot-1 worktree must be removed when pool drops on error"
    );
    assert!(
        !worktree_pool_root(temp.path()).exists(),
        "empty worktree-pool directory should be removed on cleanup"
    );

    let worktree_list = Command::new("git")
        .arg("-C")
        .arg(temp.path())
        .args(["worktree", "list", "--porcelain"])
        .output()
        .expect("git worktree list");
    let listed = String::from_utf8_lossy(&worktree_list.stdout);
    assert!(
        !listed.contains("worktree-pool"),
        "all pooled worktrees must be unregistered from git: {listed}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn execute_plan_steps_runs_concurrent_candidates_in_distinct_slots_and_preserves_accepted_patch(
) {
    use std::collections::BTreeSet;
    use std::os::unix::fs::PermissionsExt;

    use mercury_cli::db::ThermalDb;
    use mercury_cli::engine::{
        execute_plan_steps, ExecutionPlan, Patcher, PlanStep, Scheduler, SchedulerConfig, Verifier,
        VerifyConfig,
    };
    use mercury_cli::repo::RepoRelativePath;
    use unix_mocks::{FixedPatchEditApi, NoopMercury2};

    let temp = tempdir().expect("tempdir");
    let project_root = temp.path().join("repo");
    fs::create_dir_all(project_root.join("src")).expect("mkdir src");
    init_git_repo(&project_root);
    fs::write(
        project_root.join("Cargo.toml"),
        "[package]\nname = \"slot-test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        project_root.join("src/lib.rs"),
        "pub fn value() -> i32 { 1 }\n",
    )
    .expect("write lib.rs");
    run_git(&project_root, &["add", "."]);
    run_git(&project_root, &["commit", "-m", "initial commit"]);

    let harness_dir = temp.path().join("harness");
    let bin_dir = harness_dir.join("bin");
    let active_dir = harness_dir.join("active");
    fs::create_dir_all(&bin_dir).expect("mkdir bin");
    fs::create_dir_all(&active_dir).expect("mkdir active");

    let log_file = harness_dir.join("invocations.log");
    let leak_file = harness_dir.join("leaks.log");
    let cargo_wrapper = bin_dir.join("cargo");
    let script = format!(
        r#"#!/bin/sh
set -eu
cwd="$(pwd)"
target_dir="${{CARGO_TARGET_DIR:-}}"
if [ -f "$cwd/candidate-leftover.tmp" ]; then
  echo "LEAK:$cwd" >> "{leak}"
fi
printf "leftover from %s\n" "$$" > "$cwd/candidate-leftover.tmp"
marker="{active}/$$"
touch "$marker"
i=0
while [ "$i" -lt 40 ]; do
  count="$(ls -1 "{active}" | wc -l | tr -d ' ')"
  if [ "$count" -ge 2 ]; then
    break
  fi
  sleep 0.02
  i=$((i + 1))
done
overlap="$(ls -1 "{active}" | wc -l | tr -d ' ')"
printf "%s|%s|%s\n" "$cwd" "$target_dir" "$overlap" >> "{log}"
sleep 0.05
rm -f "$marker"
exit 0
"#,
        active = active_dir.display(),
        log = log_file.display(),
        leak = leak_file.display(),
    );
    fs::write(&cargo_wrapper, script).expect("write fake cargo");
    let mut perms = fs::metadata(&cargo_wrapper)
        .expect("stat fake cargo")
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&cargo_wrapper, perms).expect("chmod fake cargo");

    let existing_path = std::env::var("PATH").unwrap_or_default();
    let test_command = format!(
        "env PATH={}:{} cargo test --quiet",
        bin_dir.display(),
        existing_path
    );

    // Two steps on the same file place step 1 in Resolution phase where fanout == max_concurrency (2).
    let plan = ExecutionPlan {
        steps: vec![
            PlanStep {
                file_path: RepoRelativePath::new("src/lib.rs").unwrap(),
                instruction: "Update value to return 42".to_string(),
                priority: 1.0,
                estimated_tokens: 64,
            },
            PlanStep {
                file_path: RepoRelativePath::new("src/lib.rs").unwrap(),
                instruction: "Confirm value returns 42".to_string(),
                priority: 1.0,
                estimated_tokens: 64,
            },
        ],
        constitutional_prompt: String::new(),
        estimated_cost: 0.0,
        estimated_tokens: None,
    };

    let patcher = Patcher::new(FixedPatchEditApi {
        patched_content: "pub fn value() -> i32 { 42 }\n".to_string(),
    });
    let verifier = Verifier::new(
        VerifyConfig {
            parse_before_write: true,
            test_after_write: true,
            lint_after_write: false,
            mercury2_critique_on_failure: false,
            test_command,
            lint_command: String::new(),
        },
        None::<NoopMercury2>,
    );
    let scheduler = Scheduler::new(SchedulerConfig {
        max_concurrency: 2,
        max_cost_per_command: 1.0,
        ..Default::default()
    });
    let db = ThermalDb::in_memory().expect("in-memory db");

    let summary = execute_plan_steps(
        &plan,
        &patcher,
        &verifier,
        &scheduler,
        &db,
        &project_root,
        None,
    )
    .await
    .expect("execute_plan_steps should succeed");

    assert!(summary.final_bundle_verified, "final bundle should verify");
    assert!(summary.applied, "changes should be applied");

    // 1. Verify concurrent candidates overlapped and used distinct slots & CARGO_TARGET_DIRs.
    let log = fs::read_to_string(&log_file).expect("invocation log should exist");
    let mut distinct_worktrees = BTreeSet::new();
    let mut distinct_targets = BTreeSet::new();
    let mut saw_parallel_overlap = false;
    for line in log.lines() {
        let mut parts = line.split('|');
        let cwd = parts.next().unwrap_or_default();
        let target = parts.next().unwrap_or_default();
        let overlap: usize = parts.next().unwrap_or("0").parse().unwrap_or(0);
        assert!(
            cwd.contains(".mercury/worktree-pool/slot-"),
            "verifier should run in a pooled worktree slot, got {cwd}"
        );
        assert!(
            target.contains(".mercury/cargo-target-slots/slot-"),
            "Cargo should receive a per-slot CARGO_TARGET_DIR, got {target}"
        );
        distinct_worktrees.insert(cwd.to_string());
        distinct_targets.insert(target.to_string());
        if overlap >= 2 {
            saw_parallel_overlap = true;
        }
    }
    assert!(
        saw_parallel_overlap,
        "expected concurrent candidates to execute Cargo simultaneously, log:\n{log}"
    );
    assert_eq!(
        distinct_worktrees.len(),
        2,
        "expected 2 distinct worktree slots, got {distinct_worktrees:?}"
    );
    assert_eq!(
        distinct_targets.len(),
        2,
        "expected 2 distinct CARGO_TARGET_DIR slots, got {distinct_targets:?}"
    );

    // 2. Verify slot reset hygiene: no candidate leftover file leaked into any subsequent lease.
    assert!(
        !leak_file.exists(),
        "candidate leftover files leaked across slot leases: {:?}",
        fs::read_to_string(&leak_file).ok()
    );

    // 3. Verify all slot worktrees are cleaned up after execute_plan_steps exits.
    assert!(
        !worktree_pool_root(&project_root).exists(),
        "worktree-pool should be cleaned up after execute_plan_steps finishes"
    );

    // 4. Verify run_root/accepted.patch remains intact and readable.
    let run_root = summary.run_root.expect("run_root should be recorded");
    let accepted_patch = fs::read_to_string(run_root.join("accepted.patch"))
        .expect("run_root/accepted.patch should remain readable");
    assert!(
        accepted_patch.contains("pub fn value() -> i32 { 42 }"),
        "accepted.patch should contain the accepted diff: {accepted_patch}"
    );
}
