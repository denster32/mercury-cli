//! Schema contract, JSON Schema validation, and drift-guard tests for `mercury schema`.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use assert_cmd::cargo::cargo_bin_cmd;
use mercury_cli::schema::{JSON_SCHEMA_DRAFT, LEAF_COMMANDS};
use serde_json::Value;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn normalize_newlines(input: &str) -> String {
    input.replace("\r\n", "\n")
}

fn run_schema_cmd(args: &[&str]) -> String {
    let mut cmd = cargo_bin_cmd!("mercury-cli");
    // Run from a temp dir without .mercury/ to prove `schema` works without project init or API key.
    let tmp = tempfile::tempdir().expect("tempdir should succeed");
    let output = cmd
        .current_dir(tmp.path())
        .env_remove("INCEPTION_API_KEY")
        .env_remove("MERCURY_API_KEY")
        .arg("schema")
        .args(args)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    String::from_utf8(output).expect("schema output must be valid UTF-8")
}

fn assert_matches_checked_in(path: &Path, actual: &str) {
    let expected = fs::read_to_string(path).unwrap_or_else(|err| {
        panic!(
            "failed to read checked-in schema file {}: {err}",
            path.display()
        )
    });
    assert_eq!(
        normalize_newlines(actual),
        normalize_newlines(&expected),
        "schema drift detected for {} — regenerate docs/schemas/ via `mercury-cli schema`",
        path.display()
    );
}

fn assert_valid_json_schema_object(schema: &Value, context: &str) {
    let obj = schema
        .as_object()
        .unwrap_or_else(|| panic!("{context}: schema must be a JSON object"));
    assert_eq!(
        obj.get("$schema").and_then(Value::as_str),
        Some(JSON_SCHEMA_DRAFT),
        "{context}: missing or unexpected $schema draft"
    );
    assert_eq!(
        obj.get("type").and_then(Value::as_str),
        Some("object"),
        "{context}: root schema must have type=\"object\""
    );
    assert!(
        obj.contains_key("title"),
        "{context}: root schema must include title"
    );
    if let Some(required) = obj.get("required") {
        let req_arr = required
            .as_array()
            .unwrap_or_else(|| panic!("{context}: required must be an array"));
        let props = obj
            .get("properties")
            .and_then(Value::as_object)
            .unwrap_or_else(|| {
                panic!("{context}: properties must be an object when required is set")
            });
        for field in req_arr {
            let key = field
                .as_str()
                .unwrap_or_else(|| panic!("{context}: required entry must be a string"));
            assert!(
                props.contains_key(key),
                "{context}: required property `{key}` missing from properties"
            );
        }
    }
}

#[test]
fn checked_in_cli_schema_matches_runtime_output() {
    let actual = run_schema_cmd(&["--format", "json-schema"]);
    let path = repo_root().join("docs/schemas/cli-schema.json");
    assert_matches_checked_in(&path, &actual);

    let parsed: Value = serde_json::from_str(&actual).expect("valid JSON");
    assert_eq!(
        parsed.get("$schema").and_then(Value::as_str),
        Some(JSON_SCHEMA_DRAFT)
    );
    assert_valid_json_schema_object(
        parsed
            .get("envelope_schema")
            .expect("envelope_schema present"),
        "cli-schema.envelope_schema",
    );

    let commands = parsed
        .get("commands")
        .and_then(Value::as_object)
        .expect("commands object present");
    assert_eq!(commands.len(), LEAF_COMMANDS.len());

    for cmd in LEAF_COMMANDS {
        let entry = commands
            .get(*cmd)
            .unwrap_or_else(|| panic!("missing command `{cmd}` in cli-schema.json"));
        assert_valid_json_schema_object(
            entry.get("input_schema").expect("input_schema"),
            &format!("{cmd}.input_schema"),
        );
        assert_valid_json_schema_object(
            entry.get("data_schema").expect("data_schema"),
            &format!("{cmd}.data_schema"),
        );
        assert_valid_json_schema_object(
            entry.get("output_schema").expect("output_schema"),
            &format!("{cmd}.output_schema"),
        );
    }
}

#[test]
fn checked_in_tool_manifest_matches_runtime_output() {
    let actual = run_schema_cmd(&["--format", "tool-manifest"]);
    let path = repo_root().join("docs/schemas/tool-manifest.json");
    assert_matches_checked_in(&path, &actual);

    let parsed: Value = serde_json::from_str(&actual).expect("valid JSON");
    let tools = parsed
        .get("tools")
        .and_then(Value::as_array)
        .expect("tools array present");
    assert_eq!(tools.len(), LEAF_COMMANDS.len());

    let tool_commands: BTreeSet<&str> = tools
        .iter()
        .map(|tool| {
            let name = tool.get("name").and_then(Value::as_str).expect("tool name");
            assert!(
                name.starts_with("mercury_"),
                "tool name `{name}` should start with mercury_"
            );
            assert_valid_json_schema_object(
                tool.get("input_schema").expect("tool input_schema"),
                &format!("tool-manifest.{name}.input_schema"),
            );
            assert_valid_json_schema_object(
                tool.get("output_schema").expect("tool output_schema"),
                &format!("tool-manifest.{name}.output_schema"),
            );
            tool.get("command")
                .and_then(Value::as_str)
                .expect("tool command")
        })
        .collect();

    let expected: BTreeSet<&str> = LEAF_COMMANDS.iter().copied().collect();
    assert_eq!(tool_commands, expected);
}

#[test]
fn checked_in_envelope_schema_matches_runtime_output() {
    let actual = run_schema_cmd(&["envelope", "--format", "json-schema"]);
    let path = repo_root().join("docs/schemas/json-envelope.json");
    assert_matches_checked_in(&path, &actual);

    let parsed: Value = serde_json::from_str(&actual).expect("valid JSON");
    assert_valid_json_schema_object(&parsed, "json-envelope.json");
}

#[test]
fn checked_in_per_command_schemas_match_and_have_no_stale_files() {
    let commands_dir = repo_root().join("docs/schemas/commands");
    let mut expected_files = BTreeSet::new();

    for cmd in LEAF_COMMANDS {
        let filename = format!("{cmd}.json");
        expected_files.insert(filename.clone());
        let actual = run_schema_cmd(&[cmd, "--format", "json-schema"]);
        let path = commands_dir.join(&filename);
        assert_matches_checked_in(&path, &actual);

        let parsed: Value = serde_json::from_str(&actual).expect("valid JSON");
        assert_eq!(parsed.get("command").and_then(Value::as_str), Some(*cmd));
        assert!(parsed.get("exit_code_specs").is_some());
        assert!(parsed.get("exit_codes").is_some());
        assert_valid_json_schema_object(
            parsed.get("input_schema").expect("input_schema"),
            &format!("{filename}.input_schema"),
        );
        assert_valid_json_schema_object(
            parsed.get("output_schema").expect("output_schema"),
            &format!("{filename}.output_schema"),
        );
    }

    let actual_files: BTreeSet<String> = fs::read_dir(&commands_dir)
        .expect("docs/schemas/commands should exist")
        .map(|entry| {
            entry
                .expect("dir entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(
        actual_files, expected_files,
        "stale or missing schema files in docs/schemas/commands/"
    );
}

#[test]
fn schema_selector_accepts_space_and_hyphen_aliases_and_rejects_unknown() {
    let dot = run_schema_cmd(&["edit.apply", "--format", "tool-manifest"]);
    let space = run_schema_cmd(&["edit apply", "--format", "tool-manifest"]);
    let hyphen = run_schema_cmd(&["edit-apply", "--format", "tool-manifest"]);
    assert_eq!(dot, space);
    assert_eq!(dot, hyphen);

    let parsed: Value = serde_json::from_str(&dot).expect("valid JSON");
    let tools = parsed
        .get("tools")
        .and_then(Value::as_array)
        .expect("tools array");
    assert_eq!(tools.len(), 1);
    assert_eq!(
        tools[0].get("command").and_then(Value::as_str),
        Some("edit.apply")
    );

    let mut cmd = cargo_bin_cmd!("mercury-cli");
    cmd.args(["schema", "does-not-exist"]).assert().failure();
}
