//! The tool list `mercury mcp` advertises.
//!
//! Every byte here is loaded into the calling agent's context in every
//! session, whether or not it uses a tool, so descriptions say only what the
//! name and type do not. `tool_list_stays_small` keeps it that way.

use serde_json::{json, Map, Value};

use crate::ops;

/// Merge property groups into one JSON object, in order.
fn merge(groups: &[&Value]) -> Value {
    let mut out = Map::new();
    for group in groups {
        for (key, value) in group.as_object().expect("property group is an object") {
            out.insert(key.clone(), value.clone());
        }
    }
    Value::Object(out)
}

fn object(properties: &[&Value], required: &[&str]) -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": merge(properties),
        "required": required
    })
}

fn report(properties: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": properties, "required": required})
}

fn strings(description: &str) -> Value {
    json!({"type": "array", "items": {"type": "string"}, "description": description})
}

fn flag(description: &str) -> Value {
    json!({"type": "boolean", "default": false, "description": description})
}

fn annotations(read_only: bool, idempotent: bool, open_world: bool) -> Value {
    json!({
        "readOnlyHint": read_only,
        "destructiveHint": !read_only,
        "idempotentHint": idempotent,
        "openWorldHint": open_world
    })
}

/// Per-call routing and sampling, shared by every model-calling tool and by
/// batch jobs (where they override the batch).
fn routing() -> Value {
    json!({
        "provider": {"type": "string", "description": "Provider name, or `auto`."},
        "model": {"type": "string"},
        "profile": {"type": "string", "description": "Sampler profile from the config, e.g. fast."},
        "max_cost": {"type": "number", "description": "USD cap; cannot exceed the server's."},
        "max_tokens": {"type": "integer", "description": "Completion cap per file, hole or answer."},
        "temperature": {"type": "number"}
    })
}

fn prompt_extras() -> Value {
    json!({
        "context": strings("Read-only reference files, directories or globs."),
        "include_ignored": flag("Let directories and globs match gitignored and hidden files."),
        "system": {"type": "string", "description": "Extra system instructions."},
        "no_instructions": flag("Skip the project's configured instructions.")
    })
}

fn writing() -> Value {
    json!({
        "write": flag("Apply the changes. Without it you only get diffs."),
        "verify": {"type": "string", "description": "Shell command to run after writing (implies write). If it fails, every file is restored."},
        "verify_timeout": {"type": "integer", "default": ops::DEFAULT_VERIFY_TIMEOUT_SECS, "description": "Seconds."},
        "verify_retries": {"type": "integer", "default": 0, "maximum": ops::MAX_VERIFY_RETRIES, "description": "Send verify errors back to the model up to N times."},
        "keep_passing": flag("If verify fails, restore only the files that make it fail."),
        "diff": {"type": "string", "enum": ["full", "stat"], "default": "full", "description": "`stat` returns added/removed line counts instead of diffs, for big runs you check with verify."},
        "require_clean_git": flag("Refuse to touch files with uncommitted changes."),
        "auto_commit": {"type": "boolean", "description": "Commit the written files once verified."},
        "commit_message": {"type": "string", "minLength": 1, "description": "Implies auto_commit."},
        "no_undo": flag("Do not keep a snapshot for mercury_undo."),
        "dry_run": flag("Preview resolved targets, resolved marker lines, assembled prompts and worst-case cost without calling a model.")
    })
}

fn selectors() -> Value {
    json!({
        "lines": {"type": "string", "description": "Rewrite only START:END (1-based, inclusive)."},
        "symbol": {"type": "string", "description": "Rewrite only this function, class or type."},
        "regex": {"type": "string", "description": "Rewrite only the lines around this unique match."},
        "patch": flag("Have the model return only the changed lines: cheaper on long files."),
        "skip_safety_guards": flag("Allow large deletions and removed imports.")
    })
}

fn fill_options() -> Value {
    json!({
        "hint": {"type": "string", "description": "What belongs in the hole, if the marker line does not say."},
        "marker": {"type": "string", "default": "MERCURY:FILL"}
    })
}

fn gen_options() -> Value {
    json!({
        "code": flag("Return only the first fenced code block."),
        "schema": {"type": ["object", "string"], "description": "JSON Schema (or a path to one) the answer must match."}
    })
}

fn error_fields() -> Value {
    json!({
        "error": {"type": "string"},
        "error_code": {"type": "string"},
        "retryable": {"type": "boolean"},
        "retry_after_ms": {"type": "integer"},
        "http_status": {"type": "integer"},
        "provider": {"type": "string"}
    })
}

pub(crate) fn tool_list() -> Value {
    let (routing, extras, writing) = (routing(), prompt_extras(), writing());
    let (selectors, fill, gen, errors) =
        (selectors(), fill_options(), gen_options(), error_fields());

    let usage = report(
        json!({
            "prompt_tokens": {"type": "integer"},
            "completion_tokens": {"type": "integer"},
            "cost_usd": {"type": "number"}
        }),
        &["prompt_tokens", "completion_tokens"],
    );
    let file_fields = json!({
        "path": {"type": "string"},
        "ok": {"type": "boolean"},
        "changed": {"type": "boolean"},
        "written": {"type": "boolean"},
        "reverted": {"type": "boolean"},
        "created": {"type": "boolean"},
        "diff": {"type": "string"},
        "added": {"type": "integer"},
        "removed": {"type": "integer"},
        "meta": {"type": "object"},
        "dry_run": {"type": "object"}
    });
    let run_fields = json!({
        "ok": {"type": "boolean"},
        "dry_run": {"type": "boolean"},
        "verify": report(
            json!({
                "command": {"type": "string"},
                "passed": {"type": "boolean"},
                "exit_code": {"type": ["integer", "null"]},
                "duration_ms": {"type": "integer"},
                "output_tail": {"type": "string"},
                "revert_errors": {"type": "array"},
                "repair_errors": {"type": "array"},
                "retries_used": {"type": "integer"},
                "stop_reason": {"type": "string"},
                "kept_passing": {"type": "object"}
            }),
            &["command", "passed", "output_tail"],
        ),
        "commit": {"type": "object"},
        "error": {"type": "string"}
    });
    let run_report = report(
        merge(&[
            &run_fields,
            &json!({
                "files": {"type": "array", "items": report(
                    merge(&[&file_fields, &errors]),
                    &["path", "ok", "changed", "written"],
                )},
                "usage": usage.clone(),
                "wall_ms": {"type": "integer"}
            }),
        ]),
        &["ok", "files", "usage", "wall_ms"],
    );
    let batch_report = report(
        merge(&[
            &run_fields,
            &json!({
                "results": {"type": "array", "items": report(
                    merge(&[
                        &json!({"id": {}, "output": {"type": "string"}, "truncated": {"type": "boolean"}}),
                        &file_fields,
                        &errors,
                    ]),
                    &["id", "ok"],
                )},
                "usage": usage,
                "wall_ms": {"type": "integer"}
            }),
        ]),
        &["ok", "results", "usage", "wall_ms"],
    );
    let gen_report = report(
        merge(&[
            &json!({
                "ok": {"type": "boolean"},
                "output": {"type": "string"},
                "truncated": {"type": "boolean"},
                "dry_run": {"type": "boolean"},
                "meta": {"type": "object"},
                "model": {"type": "string"},
                "diffusion": {"type": "boolean"},
                "prompt_tokens": {"type": "integer"},
                "max_completion_tokens": {"type": "integer"},
                "cost_usd": {"type": ["number", "null"]},
                "messages": {"type": "array"}
            }),
            &errors,
        ]),
        &["ok"],
    );
    let status_report = report(
        json!({
            "ok": {"type": "boolean"},
            "default": {"type": "string"},
            "fallback": {"type": "array"},
            "active_chain": {"type": "array", "items": {"type": "object"}},
            "active_profile": {"type": ["string", "null"]},
            "max_cost_usd": {"type": ["number", "null"]},
            "concurrency": {"type": "integer"},
            "dry_run": {"type": "boolean"},
            "instructions_active": {"type": "boolean"},
            "ready_providers": {"type": "array", "items": {"type": "string"}},
            "providers": {"type": "array", "items": {"type": "object"}}
        }),
        &["ok", "ready_providers", "active_chain", "providers"],
    );
    let undo_report = report(
        json!({
            "ok": {"type": "boolean"},
            "dry_run": {"type": "boolean"},
            "snapshot_id": {"type": "string"},
            "command": {"type": "string"},
            "timestamp": {"type": "string"},
            "restored": {"type": "array", "items": {"type": "string"}},
            "removed": {"type": "array", "items": {"type": "string"}}
        }),
        &[
            "ok",
            "dry_run",
            "snapshot_id",
            "command",
            "timestamp",
            "restored",
        ],
    );

    let files = json!({"type": "array", "minItems": 1, "items": {"type": "string"}, "description": "Files, directories or globs."});
    let job = object(
        &[
            &json!({
                "op": {"type": "string", "enum": ["edit", "fill", "gen"]},
                "id": {"description": "Echoed in the result (default: job index)."},
                "file": {"type": "string", "description": "edit, fill: one file. gen: write the answer here instead of returning it."},
                "instruction": {"type": "string", "description": "edit: the change to make."},
                "prompt": {"type": "string", "description": "gen: the prompt."}
            }),
            &selectors,
            &fill,
            &gen,
            &extras,
            &routing,
        ],
        &["op"],
    );
    let undo_input = json!({
        "force": flag("Restore even files changed since mercury wrote them."),
        "dry_run": flag("Only show what would be restored.")
    });

    json!([
        {
            "name": "mercury_edit",
            "description": "Apply one precise instruction to one or many files in parallel with a fast, cheap model, and get unified diffs back. Use it for mechanical changes you can already describe exactly: renames, API migrations, added fields, boilerplate, docs, tests. Pass verify (e.g. `cargo check`) to apply the change and undo it if the check fails.",
            "annotations": annotations(false, false, true),
            "inputSchema": object(
                &[
                    &json!({
                        "files": files,
                        "instruction": {"type": "string", "minLength": 1, "description": "The exact change to make."}
                    }),
                    &selectors, &extras, &writing, &routing,
                ],
                &["files", "instruction"],
            ),
            "outputSchema": run_report
        },
        {
            "name": "mercury_fill",
            "description": "Write the code for marked holes. Put a comment line like `// MERCURY:FILL validate the input` where code should go, in any number of files; each hole is filled in parallel from its surroundings.",
            "annotations": annotations(false, false, true),
            "inputSchema": object(
                &[
                    &json!({"files": files}),
                    &fill, &extras, &writing, &routing,
                ],
                &["files"],
            ),
            "outputSchema": run_report
        },
        {
            "name": "mercury_generate",
            "description": "Generate text, code or schema-checked JSON with a fast, cheap model: boilerplate, fixtures, first drafts. Not for hard reasoning.",
            "annotations": annotations(true, false, true),
            "inputSchema": object(
                &[
                    &json!({"prompt": {"type": "string", "minLength": 1}}),
                    &gen, &extras, &routing,
                    &json!({"dry_run": flag("Preview the prompt and worst-case cost without calling a model.")}),
                ],
                &["prompt"],
            ),
            "outputSchema": gen_report
        },
        {
            "name": "mercury_batch",
            "description": "Run many different edit, fill and gen jobs at once, with one verify for all of them. Each job is an object like {\"op\":\"edit\",\"file\":\"a.rs\",\"instruction\":\"...\"}, {\"op\":\"fill\",\"file\":\"b.rs\"} or {\"op\":\"gen\",\"file\":\"c.rs\",\"prompt\":\"...\"}. Job fields override the batch's.",
            "annotations": annotations(false, false, true),
            "inputSchema": object(
                &[
                    &json!({
                        "jobs": {"type": "array", "minItems": 1, "items": job},
                        "context": strings("Read-only reference files, directories or globs shared by all jobs."),
                        "include_ignored": flag("Let directories and globs match gitignored and hidden files."),
                        "fail_fast": flag("Start no new jobs after the first failure."),
                        "no_instructions": flag("Skip the project's configured instructions."),
                        "skip_safety_guards": flag("Allow large deletions and removed imports.")
                    }),
                    &writing, &routing,
                ],
                &["jobs"],
            ),
            "outputSchema": batch_report
        },
        {
            "name": "mercury_status",
            "description": "Show which providers and models are ready, their prices and profiles, and the active limits. Offline; secrets are redacted.",
            "annotations": annotations(true, true, false),
            "inputSchema": object(&[], &[]),
            "outputSchema": status_report
        },
        {
            "name": "mercury_undo",
            "description": "Undo the last mercury write in this workspace: restore overwritten files and remove created ones. Refuses if a file changed since, unless force is set.",
            "annotations": annotations(false, false, false),
            "inputSchema": object(&[&undo_input], &[]),
            "outputSchema": undo_report
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_list_stays_small() {
        let tools = tool_list();
        let seen_by_agent: usize = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                t["name"].as_str().unwrap().len()
                    + t["description"].as_str().unwrap().len()
                    + t["inputSchema"].to_string().len()
            })
            .sum();
        // Roughly four bytes per token. It was 21 KB once.
        assert!(
            seen_by_agent < 13_000,
            "tool names, descriptions and inputs take {seen_by_agent} bytes of every agent session"
        );
        assert!(tools.to_string().len() < 20_000);
    }
}
