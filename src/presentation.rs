//! Shared plain-language CLI presentation helpers for interactive terminal output.
//!
//! Machine-readable JSON artifacts and `--noninteractive` JSONL event streams
//! keep their raw tokens and full 36-character UUIDs for audit correlation.
//! This module formats human-facing terminal output consistently across
//! `fix`, `watch`, `status`, and `status --live`.

use std::path::Path;

use crate::engine::PlanProgressEvent;

/// Maximum display length for shortened worker IDs in interactive output.
pub const SHORT_WORKER_ID_LEN: usize = 8;

/// Shorten a worker/agent identifier to 8 characters for human-facing terminal
/// output while leaving already-short identifiers unchanged.
pub fn short_worker_id(id: &str) -> String {
    let trimmed = id.trim();
    if trimmed.chars().count() <= SHORT_WORKER_ID_LEN {
        trimmed.to_string()
    } else {
        trimmed.chars().take(SHORT_WORKER_ID_LEN).collect()
    }
}

/// Map a normalized repair-priority score in `[0.0, 1.0]` to a plain-language
/// priority tier label.
pub fn priority_label(score: f64) -> &'static str {
    let clamped = score.clamp(0.0, 1.0);
    if clamped >= 0.75 {
        "HIGH"
    } else if clamped >= 0.50 {
        "MED"
    } else if clamped >= 0.25 {
        "LOW"
    } else {
        "MIN"
    }
}

/// Plain-language outcome headline for a `fix` run.
///
/// Used both in `summary-index.json` and in interactive terminal summaries so
/// operators see the exact same headline in both places.
pub fn fix_summary_headline(
    outcome: &str,
    final_bundle_verified: bool,
    accepted_patch: bool,
) -> &'static str {
    match outcome {
        "verified_repair" => "verified repair",
        "accepted_patch_unverified" => "accepted patch but final bundle failed",
        "no_patch" => "no accepted patch",
        "fix_failed" => "fix run failed before a repair was accepted",
        "rejected_allowlist" => "verifier command rejected by allowlist",
        _ if final_bundle_verified => "verified repair",
        _ if accepted_patch => "accepted patch but final bundle failed",
        _ => "no accepted patch",
    }
}

/// Plain-language failure reason rollup for a `fix` run.
///
/// Used both in `summary-index.json` and in interactive terminal summaries.
pub fn fix_failure_reason_rollup(failure: &str) -> String {
    match failure {
        "final_bundle_verification_failed" => "final bundle verification failed".to_string(),
        "candidate_failed_verifier" => "candidate verification failed".to_string(),
        "candidate_failed_safety" => "candidate rejected by safety policy".to_string(),
        "patch_generation_failed" => "patch generation failed".to_string(),
        "no_patch_emitted" => "no patch was emitted".to_string(),
        "fix_failed" => "fix run failed before a verified repair was produced".to_string(),
        "rejected_allowlist" => "verifier command rejected by allowlist".to_string(),
        _ => failure.to_string(),
    }
}

/// Plain-language outcome headline for a `watch` cycle decision.
///
/// Used both in `summary-index.json` and in interactive terminal output.
pub fn watch_summary_headline(decision: &str) -> &'static str {
    match decision {
        "passed_without_repair" => "watch command passed without repair",
        "failed_without_repair" => "watch command failed without repair",
        "repaired_and_verified" => "verified repair",
        "repair_applied_but_command_still_failing" => {
            "repair applied but watched command still failing"
        }
        "repair_not_applied" => "repair produced no applied patch",
        "repair_flow_failed" => "repair flow failed",
        "repair_not_supported" => "repair not supported for watched command",
        _ => "watch cycle completed",
    }
}

/// Format an active worker row for `status` and `status --live` using a
/// shortened 8-character worker ID.
pub fn format_active_worker_row(
    worker_id: &str,
    file_path: &str,
    status: &str,
    started_at: &str,
) -> String {
    format!(
        "  {} | {} | {} | {}",
        short_worker_id(worker_id),
        file_path,
        status,
        started_at
    )
}

/// Format budget and session metrics in plain language without physics jargon.
pub fn format_budget_lines(
    total_cost_usd: f64,
    total_tokens_used: i64,
    total_workers_spawned: i64,
    active_workers: Option<i64>,
    repair_passes: i64,
    derived_from_logs: bool,
) -> Vec<String> {
    let mut lines = vec![
        format!("  Total cost: ${:.4}", total_cost_usd),
        format!("  Total tokens: {}", total_tokens_used),
        format!("  Workers spawned: {}", total_workers_spawned),
    ];
    if let Some(active) = active_workers {
        lines.push(format!("  Active workers: {}", active));
    }
    lines.push(format!("  Repair passes: {}", repair_passes));
    if derived_from_logs {
        lines.push("  Source: derived from persisted worker logs".to_string());
    }
    lines
}

/// Format a live runtime metrics summary line without thermal/annealing jargon.
#[allow(clippy::too_many_arguments)]
pub fn format_runtime_metrics_line(
    timestamp: &str,
    active_workers: i64,
    total_workers: i64,
    total_tokens: i64,
    total_cost_usd: f64,
    repair_passes: i64,
    max_parallel_workers: i64,
    locked_files: u64,
    top_priority_file: Option<&str>,
    top_priority_score: Option<f64>,
) -> String {
    let top_priority = match (top_priority_file, top_priority_score) {
        (Some(file), Some(score)) => {
            format!(" | top_priority={file} ({})", priority_label(score))
        }
        (Some(file), None) => format!(" | top_priority={file}"),
        _ => String::new(),
    };
    format!(
        "[{timestamp}] runtime | active={active_workers} | total={total_workers} | tokens={total_tokens} | cost=${total_cost_usd:.4} | passes={repair_passes} | max_parallel={max_parallel_workers} | locked={locked_files}{top_priority}"
    )
}

/// Format the interactive summary lines printed at the end of a `fix` run.
#[allow(clippy::too_many_arguments)]
pub fn format_fix_outcome_lines(
    headline: &str,
    failure_reason_rollup: Option<&str>,
    accepted_steps: usize,
    rejected_steps: usize,
    verification_failures: usize,
    total_cost_usd: f64,
    budget_remaining_usd: f64,
    artifact_root: &Path,
) -> Vec<String> {
    let mut lines = vec![format!("Outcome: {headline}")];
    if let Some(reason) = failure_reason_rollup {
        lines.push(format!("Failure summary: {reason}"));
    }
    lines.push(format!(
        "Steps: {accepted_steps} accepted, {rejected_steps} rejected, {verification_failures} verification failures"
    ));
    lines.push(format!(
        "Cost: ${total_cost_usd:.4} (budget remaining: ${budget_remaining_usd:.4})"
    ));
    lines.push(format!("Artifacts: {}", artifact_root.display()));
    lines
}

/// Format a concise interactive progress line for a `PlanProgressEvent`.
pub fn format_step_progress_event(event: &PlanProgressEvent) -> String {
    match event {
        PlanProgressEvent::StepStarted {
            step_index,
            total_steps,
            file_path,
            candidate_count,
        } => {
            let noun = if *candidate_count == 1 {
                "candidate"
            } else {
                "candidates"
            };
            format!(
                "  [{}/{}] {}: generating {candidate_count} {noun}...",
                step_index + 1,
                total_steps,
                file_path
            )
        }
        PlanProgressEvent::CandidateEvaluated {
            step_index,
            total_steps,
            file_path,
            worker_id,
            verified,
            reason,
        } => {
            let short_id = short_worker_id(worker_id);
            if *verified {
                format!(
                    "  [{}/{}] {} ({short_id}): candidate passed verification",
                    step_index + 1,
                    total_steps,
                    file_path
                )
            } else if let Some(reason) = reason.as_deref().filter(|r| !r.trim().is_empty()) {
                format!(
                    "  [{}/{}] {} ({short_id}): candidate rejected ({reason})",
                    step_index + 1,
                    total_steps,
                    file_path
                )
            } else {
                format!(
                    "  [{}/{}] {} ({short_id}): candidate failed verification",
                    step_index + 1,
                    total_steps,
                    file_path
                )
            }
        }
        PlanProgressEvent::StepCompleted {
            step_index,
            total_steps,
            file_path,
            accepted,
            worker_id,
        } => {
            if *accepted {
                let worker_suffix = worker_id
                    .as_deref()
                    .map(|id| format!(" ({})", short_worker_id(id)))
                    .unwrap_or_default();
                format!(
                    "  [{}/{}] {}: accepted verified edit{worker_suffix}",
                    step_index + 1,
                    total_steps,
                    file_path
                )
            } else {
                format!(
                    "  [{}/{}] {}: no verified edit accepted",
                    step_index + 1,
                    total_steps,
                    file_path
                )
            }
        }
        PlanProgressEvent::FinalVerificationStarted { file_count } => {
            let noun = if *file_count == 1 { "file" } else { "files" };
            format!("  Verifying combined patch across {file_count} {noun}...")
        }
        PlanProgressEvent::FinalVerificationFinished { verified, applied } => {
            if *verified && *applied {
                "  Final verification passed; verified repair applied to workspace.".to_string()
            } else if *verified {
                "  Final verification passed.".to_string()
            } else {
                "  Final verification failed; workspace left unchanged.".to_string()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_worker_id_truncates_uuids_and_preserves_short_ids() {
        assert_eq!(
            short_worker_id("550e8400-e29b-41d4-a716-446655440000"),
            "550e8400"
        );
        assert_eq!(short_worker_id("agent-07"), "agent-07");
        assert_eq!(short_worker_id("w1"), "w1");
    }

    #[test]
    fn priority_label_maps_thresholds() {
        assert_eq!(priority_label(0.90), "HIGH");
        assert_eq!(priority_label(0.75), "HIGH");
        assert_eq!(priority_label(0.60), "MED");
        assert_eq!(priority_label(0.30), "LOW");
        assert_eq!(priority_label(0.10), "MIN");
    }

    #[test]
    fn fix_and_watch_headlines_use_plain_language() {
        assert_eq!(
            fix_summary_headline("verified_repair", true, true),
            "verified repair"
        );
        assert_eq!(
            fix_summary_headline("no_patch", false, false),
            "no accepted patch"
        );
        assert_eq!(
            fix_failure_reason_rollup("candidate_failed_verifier"),
            "candidate verification failed"
        );
        assert_eq!(
            watch_summary_headline("repair_not_applied"),
            "repair produced no applied patch"
        );
    }

    #[test]
    fn runtime_metrics_line_uses_plain_labels() {
        let line = format_runtime_metrics_line(
            "12:00:00",
            2,
            5,
            1200,
            0.042,
            3,
            2,
            1,
            Some("src/lib.rs"),
            Some(0.82),
        );
        assert!(line.contains("passes=3"));
        assert!(line.contains("max_parallel=2"));
        assert!(line.contains("locked=1"));
        assert!(line.contains("top_priority=src/lib.rs (HIGH)"));
        assert!(!line.contains("temp="));
        assert!(!line.contains("iter="));
        assert!(!line.contains("density="));
        assert!(!line.contains("hottest="));
    }

    #[test]
    fn step_progress_formatting_shortens_worker_ids() {
        let line = format_step_progress_event(&PlanProgressEvent::CandidateEvaluated {
            step_index: 0,
            total_steps: 2,
            file_path: "src/lib.rs".to_string(),
            worker_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            verified: true,
            reason: None,
        });
        assert!(line.contains("[1/2] src/lib.rs (550e8400): candidate passed verification"));
        assert!(!line.contains("446655440000"));
    }
}
