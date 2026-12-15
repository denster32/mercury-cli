//! Canonical request contract shared across CLI, JSONL batch, and MCP.
//!
//! Every MCP `inputSchema`, `mercury schema` output, and JSONL batch validator
//! is derived from the `schemars`-annotated types in this module so options
//! cannot drift between surfaces.

use std::path::PathBuf;

use schemars::generate::SchemaSettings;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::tasks::DEFAULT_FILL_MARKER;

fn default_fill_marker() -> Option<String> {
    Some(DEFAULT_FILL_MARKER.to_string())
}

/// Parameters for editing one or more files with a single instruction.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EditParams {
    /// Paths to edit (relative to the working directory).
    pub files: Vec<PathBuf>,
    /// Precise description of the change.
    pub instruction: String,
    /// Optional 1-based inclusive START:END range; only that region is rewritten (cheaper and safer for big files).
    #[serde(default)]
    pub lines: Option<String>,
    /// Read-only reference files to include.
    #[serde(default)]
    pub context_files: Vec<PathBuf>,
    /// Write changes to disk (default: false, returns unified diffs only).
    #[serde(default)]
    pub write: bool,
    /// Shell command run after writing; non-zero exit reverts every file. Implies write=true.
    #[serde(default)]
    pub verify: Option<String>,
    /// Seconds before the verify command is killed (default: 600).
    #[serde(default)]
    pub verify_timeout: Option<u64>,
    /// Optional maximum output tokens override.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature override.
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// Parameters for infilling a marked hole in a file.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FillParams {
    /// Path to the file containing the fill marker.
    pub file: PathBuf,
    /// What belongs in the hole (else: text after the marker on its line).
    #[serde(default)]
    pub hint: Option<String>,
    /// Marker string identifying the hole line (default: "MERCURY:FILL").
    #[serde(default = "default_fill_marker")]
    pub marker: Option<String>,
    /// Read-only reference files to include.
    #[serde(default)]
    pub context_files: Vec<PathBuf>,
    /// Write changes to disk (default: false, returns unified diff only).
    #[serde(default)]
    pub write: bool,
    /// Shell command run after writing; non-zero exit reverts the file. Implies write=true.
    #[serde(default)]
    pub verify: Option<String>,
    /// Seconds before the verify command is killed (default: 600).
    #[serde(default)]
    pub verify_timeout: Option<u64>,
    /// Optional maximum output tokens override.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature override.
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// Parameters for free-form text or code generation.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GenParams {
    /// Prompt text.
    pub prompt: String,
    /// Optional system prompt.
    #[serde(default)]
    pub system: Option<String>,
    /// Read-only reference files to include.
    #[serde(default)]
    pub context_files: Vec<PathBuf>,
    /// Return only the code from the first fenced block.
    #[serde(default)]
    pub code_only: bool,
    /// Optional maximum output tokens override.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature override.
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// One job entry in a JSONL batch file or `mercury_batch` call.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum BatchJobParams {
    /// Rewrite a file or line range according to an instruction.
    Edit {
        /// Optional job identifier echoed in the result (defaults to 0-based index).
        #[serde(default)]
        id: Option<Value>,
        /// Path to the file to edit.
        file: PathBuf,
        /// Precise description of the change.
        instruction: String,
        /// Optional 1-based inclusive START:END range.
        #[serde(default)]
        lines: Option<String>,
        /// Read-only reference files to include.
        #[serde(default, alias = "context")]
        context_files: Vec<PathBuf>,
        /// Optional maximum output tokens override.
        #[serde(default)]
        max_tokens: Option<u32>,
        /// Optional sampling temperature override.
        #[serde(default)]
        temperature: Option<f32>,
    },
    /// Infill a line containing the fill marker in a file.
    Fill {
        /// Optional job identifier echoed in the result (defaults to 0-based index).
        #[serde(default)]
        id: Option<Value>,
        /// Path to the file containing the fill marker.
        file: PathBuf,
        /// Marker string identifying the hole line (default: "MERCURY:FILL").
        #[serde(default)]
        marker: Option<String>,
        /// What belongs in the hole (else: text after the marker on its line).
        #[serde(default)]
        hint: Option<String>,
        /// Read-only reference files to include.
        #[serde(default, alias = "context")]
        context_files: Vec<PathBuf>,
        /// Optional maximum output tokens override.
        #[serde(default)]
        max_tokens: Option<u32>,
        /// Optional sampling temperature override.
        #[serde(default)]
        temperature: Option<f32>,
    },
    /// Generate free-form text or code.
    Gen {
        /// Optional job identifier echoed in the result (defaults to 0-based index).
        #[serde(default)]
        id: Option<Value>,
        /// Prompt text.
        prompt: String,
        /// Optional system prompt.
        #[serde(default)]
        system: Option<String>,
        /// Read-only reference files to include.
        #[serde(default, alias = "context")]
        context_files: Vec<PathBuf>,
        /// Return only the code from the first fenced block.
        #[serde(default, alias = "code_only")]
        code: bool,
        /// Optional maximum output tokens override.
        #[serde(default)]
        max_tokens: Option<u32>,
        /// Optional sampling temperature override.
        #[serde(default)]
        temperature: Option<f32>,
    },
}

/// Parameters for running a batch of independent edit/fill/gen jobs.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BatchParams {
    /// Independent edit/fill/gen jobs to run concurrently.
    pub jobs: Vec<BatchJobParams>,
    /// Write file changes to disk (default: false, returns diffs only).
    #[serde(default)]
    pub write: bool,
    /// Shell command run after writing all changed files; non-zero exit reverts every written file. Implies write=true.
    #[serde(default)]
    pub verify: Option<String>,
    /// Seconds before the verify command is killed (default: 600).
    #[serde(default)]
    pub verify_timeout: Option<u64>,
    /// Default sampling temperature for jobs that do not specify one.
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// Generate a client-compatible JSON Schema for any contract type.
///
/// Inlines all `$defs`/`definitions` so there are no dangling `$ref` pointers,
/// strips `$schema` and Rust-specific `format` annotations (`uint32`, `float`,
/// etc.) rejected by strict MCP clients (Claude Code, Codex, Cursor), and
/// converts boolean schemas (`true`) to `{}`.
pub fn schema_for_type<T: JsonSchema>() -> Value {
    let mut settings = SchemaSettings::draft2020_12();
    settings.inline_subschemas = true;
    let generator = settings.into_generator();
    let root = generator.into_root_schema_for::<T>();
    let mut value = serde_json::to_value(root).expect("schema serializes to JSON");
    sanitize_schema(&mut value);
    value
}

/// Generate an MCP `inputSchema` object for a tool's parameter struct.
/// Guarantees top-level `"type": "object"`.
pub fn mcp_input_schema<T: JsonSchema>() -> Value {
    let mut schema = schema_for_type::<T>();
    if let Some(obj) = schema.as_object_mut() {
        obj.entry("type".to_string())
            .or_insert_with(|| Value::String("object".to_string()));
    }
    schema
}

/// Emit all generated schemas for `mercury schema`.
pub fn all_schemas() -> Value {
    json!({
        "batch_job": schema_for_type::<BatchJobParams>(),
        "mcp_tools": {
            "mercury_edit": mcp_input_schema::<EditParams>(),
            "mercury_fill": mcp_input_schema::<FillParams>(),
            "mercury_generate": mcp_input_schema::<GenParams>(),
            "mercury_batch": mcp_input_schema::<BatchParams>(),
        }
    })
}

fn sanitize_schema(root: &mut Value) {
    let defs = extract_defs(root);
    resolve_and_clean(root, &defs, 0);
    if let Some(obj) = root.as_object_mut() {
        obj.remove("$schema");
        obj.remove("$defs");
        obj.remove("definitions");
        obj.remove("title");
    }
}

fn extract_defs(root: &Value) -> Map<String, Value> {
    let mut defs = Map::new();
    for key in ["$defs", "definitions"] {
        if let Some(map) = root.get(key).and_then(Value::as_object) {
            for (k, v) in map {
                defs.insert(k.clone(), v.clone());
            }
        }
    }
    defs
}

fn resolve_and_clean(val: &mut Value, defs: &Map<String, Value>, depth: usize) {
    if depth > 32 {
        return;
    }
    match val {
        Value::Bool(true) => {
            *val = Value::Object(Map::new());
        }
        Value::Object(obj) => {
            if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str).map(str::to_string) {
                let name = ref_str
                    .strip_prefix("#/$defs/")
                    .or_else(|| ref_str.strip_prefix("#/definitions/"));
                if let Some(def_val) = name.and_then(|n| defs.get(n)) {
                    let mut replacement = def_val.clone();
                    // Preserve sibling annotations such as description or default.
                    if let Some(rep_obj) = replacement.as_object_mut() {
                        for (k, v) in obj.iter() {
                            if k != "$ref" {
                                rep_obj.entry(k.clone()).or_insert_with(|| v.clone());
                            }
                        }
                    }
                    *val = replacement;
                    resolve_and_clean(val, defs, depth + 1);
                    return;
                }
            }

            obj.remove("$schema");
            obj.remove("$defs");
            obj.remove("definitions");

            // Strip Rust-specific non-standard JSON Schema format keywords.
            if let Some(fmt) = obj.get("format").and_then(Value::as_str) {
                if matches!(
                    fmt,
                    "int8"
                        | "int16"
                        | "int32"
                        | "int64"
                        | "uint"
                        | "uint8"
                        | "uint16"
                        | "uint32"
                        | "uint64"
                        | "float"
                        | "double"
                ) {
                    obj.remove("format");
                }
            }

            for (k, v) in obj.iter_mut() {
                if matches!(k.as_str(), "default" | "const" | "enum" | "examples") {
                    continue;
                }
                if k == "properties" {
                    if let Some(props) = v.as_object_mut() {
                        for prop_schema in props.values_mut() {
                            resolve_and_clean(prop_schema, defs, depth + 1);
                        }
                    }
                } else {
                    resolve_and_clean(v, defs, depth + 1);
                }
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                resolve_and_clean(item, defs, depth + 1);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_mcp_compatible(schema: &Value) {
        fn walk(v: &Value) {
            match v {
                Value::Object(map) => {
                    assert!(
                        !map.contains_key("$schema"),
                        "unexpected $schema in {map:?}"
                    );
                    assert!(!map.contains_key("$defs"), "unexpected $defs in {map:?}");
                    assert!(
                        !map.contains_key("definitions"),
                        "unexpected definitions in {map:?}"
                    );
                    assert!(!map.contains_key("$ref"), "dangling $ref in {map:?}");
                    if let Some(fmt) = map.get("format").and_then(Value::as_str) {
                        assert!(
                            !matches!(
                                fmt,
                                "uint32" | "uint64" | "float" | "double" | "int32" | "int64"
                            ),
                            "non-standard format `{fmt}`"
                        );
                    }
                    for child in map.values() {
                        walk(child);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        walk(item);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(schema["type"], "object");
        walk(schema);
    }

    #[test]
    fn all_mcp_tool_schemas_are_client_compatible() {
        let all = all_schemas();
        let tools = all["mcp_tools"].as_object().unwrap();
        assert_eq!(tools.len(), 4);
        for (name, schema) in tools {
            assert_mcp_compatible(schema);
            assert!(
                schema["properties"].is_object(),
                "{name} missing properties"
            );
        }
    }
}
