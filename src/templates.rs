//! Config-defined prompt template variable parsing, rendering, and composition.
//!
//! Templates live under `[templates.<name>]` in `~/.config/mercury/config.toml`
//! or `.mercury.toml`. Placeholders use `{{var}}` syntax with single-pass
//! substitution and zero external dependencies.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Result;

use crate::config::TemplateConfig;
use crate::UsageError;

/// Parse repeatable `--var KEY=VALUE` CLI flags into a map.
/// Rejects entries missing `=` or with an empty key via [`UsageError`].
pub fn parse_var_args(items: &[String]) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for item in items {
        let Some((k, v)) = item.split_once('=') else {
            return Err(UsageError::new(format!("--var expects KEY=VALUE, got `{item}`")).into());
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(UsageError::new(format!(
                "--var expects non-empty KEY in KEY=VALUE, got `{item}`"
            ))
            .into());
        }
        map.insert(key.to_string(), v.to_string());
    }
    Ok(map)
}

/// Extract unique variable names referenced via `{{var}}` in `text`.
pub fn extract_variables(text: &str) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    let mut rest = text;
    while let Some(open) = rest.find("{{") {
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("}}") else {
            break;
        };
        let name = after_open[..close].trim();
        if !name.is_empty() {
            vars.insert(name.to_string());
        }
        rest = &after_open[close + 2..];
    }
    vars
}

/// Return sorted unique variable names referenced across a template's text fields.
pub fn template_variables(tpl: &TemplateConfig) -> Vec<String> {
    let mut vars = BTreeSet::new();
    for field in [&tpl.system, &tpl.prompt, &tpl.instruction, &tpl.hint] {
        if let Some(text) = field.as_deref() {
            vars.extend(extract_variables(text));
        }
    }
    vars.into_iter().collect()
}

/// Render `{{var}}` placeholders in `text` in a single pass using `vars` with
/// fallback to `defaults`. Fails fast with [`UsageError`] on empty or unclosed
/// placeholders or unresolved variables.
pub fn render_str(
    template_name: &str,
    text: &str,
    vars: &BTreeMap<String, String>,
    defaults: &BTreeMap<String, String>,
) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("}}") else {
            return Err(UsageError::new(format!(
                "template `{template_name}` has unclosed placeholder `{{{{`"
            ))
            .into());
        };
        let key = after_open[..close].trim();
        if key.is_empty() {
            return Err(UsageError::new(format!(
                "template `{template_name}` has empty variable placeholder `{{{{}}}}`"
            ))
            .into());
        }
        let val = vars.get(key).or_else(|| defaults.get(key)).ok_or_else(|| {
            UsageError::new(format!(
                "template `{template_name}` missing required variable `{key}` (pass --var {key}=VALUE)"
            ))
        })?;
        out.push_str(val);
        rest = &after_open[close + 2..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Render an optional template text field, returning `Ok(None)` when absent.
pub fn render_opt(
    template_name: &str,
    text: Option<&str>,
    vars: &BTreeMap<String, String>,
    defaults: &BTreeMap<String, String>,
) -> Result<Option<String>> {
    text.map(|s| render_str(template_name, s, vars, defaults))
        .transpose()
}

/// Combine an optional template system prompt with an optional explicit `--system`
/// prompt, appending explicit after template when both are non-empty.
pub fn merge_system(
    template_system: Option<&str>,
    explicit_system: Option<&str>,
) -> Option<String> {
    merge_sections(template_system, explicit_system)
}

/// Combine an optional template prompt with an optional explicit positional/stdin
/// prompt, appending explicit after template when both are non-empty.
pub fn merge_prompt(
    template_prompt: Option<&str>,
    explicit_prompt: Option<&str>,
) -> Option<String> {
    let a = template_prompt.filter(|s| !s.trim().is_empty());
    let b = explicit_prompt.filter(|s| !s.trim().is_empty());
    match (a, b) {
        (Some(a), Some(b)) => Some(format!("{a}\n\n{b}")),
        (Some(a), None) => Some(a.to_string()),
        (None, Some(b)) => Some(b.to_string()),
        (None, None) => None,
    }
}

fn merge_sections(first: Option<&str>, second: Option<&str>) -> Option<String> {
    let a = first.map(str::trim).filter(|s| !s.is_empty());
    let b = second.map(str::trim).filter(|s| !s.is_empty());
    match (a, b) {
        (Some(a), Some(b)) => Some(format!("{a}\n\n{b}")),
        (Some(a), None) => Some(a.to_string()),
        (None, Some(b)) => Some(b.to_string()),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_var_args_accepts_key_value_and_equals_in_value() {
        let items = vec!["lang=Rust".into(), "expr=a=b+1".into(), "empty=".into()];
        let map = parse_var_args(&items).unwrap();
        assert_eq!(map.get("lang").map(String::as_str), Some("Rust"));
        assert_eq!(map.get("expr").map(String::as_str), Some("a=b+1"));
        assert_eq!(map.get("empty").map(String::as_str), Some(""));
    }

    #[test]
    fn parse_var_args_rejects_missing_equals_and_empty_key() {
        for bad in ["noval", "=val", "  =val"] {
            let err = parse_var_args(&[bad.into()]).unwrap_err();
            assert!(err.is::<UsageError>(), "expected UsageError for {bad}");
        }
    }

    #[test]
    fn render_str_substitutes_vars_and_defaults_in_single_pass() {
        let mut vars = BTreeMap::new();
        vars.insert("lang".into(), "Rust".into());
        vars.insert("trick".into(), "{{other}}".into());
        let mut defaults = BTreeMap::new();
        defaults.insert("lang".into(), "Python".into());
        defaults.insert("style".into(), "concise".into());
        defaults.insert("other".into(), "SHOULD_NOT_EXPAND".into());

        let out = render_str(
            "t",
            "Write {{ lang }} ({single}) in {{style}} style: {{trick}}",
            &vars,
            &defaults,
        )
        .unwrap();
        assert_eq!(out, "Write Rust ({single}) in concise style: {{other}}");
    }

    #[test]
    fn render_str_errors_on_missing_empty_or_unclosed() {
        let empty = BTreeMap::new();
        let err = render_str("t", "Hello {{name}}", &empty, &empty).unwrap_err();
        assert!(err.is::<UsageError>());
        assert!(err.to_string().contains("missing required variable `name`"));

        let err = render_str("t", "Hello {{ }}", &empty, &empty).unwrap_err();
        assert!(err.is::<UsageError>());
        assert!(err.to_string().contains("empty variable placeholder"));

        let err = render_str("t", "Hello {{unclosed", &empty, &empty).unwrap_err();
        assert!(err.is::<UsageError>());
        assert!(err.to_string().contains("unclosed placeholder"));
    }

    #[test]
    fn extract_and_merge_helpers_work() {
        let tpl = TemplateConfig {
            system: Some("Role: {{role}}".into()),
            prompt: Some("Analyze {{lang}} as {{role}}".into()),
            instruction: Some("Fix {{target}}".into()),
            hint: None,
            ..Default::default()
        };
        assert_eq!(template_variables(&tpl), vec!["lang", "role", "target"]);
        assert_eq!(
            merge_system(Some("tpl sys"), Some("cli sys")).as_deref(),
            Some("tpl sys\n\ncli sys")
        );
        assert_eq!(
            merge_prompt(Some("tpl prompt"), Some("  ")).as_deref(),
            Some("tpl prompt")
        );
        assert_eq!(merge_prompt(None, Some("   ")), None);
    }
}
