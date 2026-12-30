//! Targets left out with `!pattern`, as in `mercury edit src "!src/generated"`.

use std::path::{Component, Path, PathBuf};

use anyhow::Result;
use ignore::gitignore::{Gitignore, GitignoreBuilder};

use crate::ops::normalize_lexical;
use crate::UsageError;

/// Patterns with `.gitignore` meaning, relative to the current directory.
#[derive(Default)]
pub(crate) struct Excludes {
    root: PathBuf,
    rules: Option<Gitignore>,
}

impl Excludes {
    /// Take the `!pattern` entries out of `paths`. A file whose name really
    /// starts with `!` stays a target.
    pub(crate) fn split(paths: &[PathBuf]) -> Result<(Vec<PathBuf>, Self)> {
        let root = std::env::current_dir().unwrap_or_default();
        Self::split_at(paths, root)
    }

    fn split_at(paths: &[PathBuf], root: PathBuf) -> Result<(Vec<PathBuf>, Self)> {
        let mut targets = Vec::with_capacity(paths.len());
        let mut rules = GitignoreBuilder::new(&root);
        let mut any = false;
        for path in paths {
            let text = path.to_string_lossy();
            let Some(pattern) = text.strip_prefix('!').filter(|_| !path.exists()) else {
                targets.push(path.clone());
                continue;
            };
            let bad = |why: &str| UsageError::new(format!("invalid exclusion `{text}`: {why}"));
            let relative = Path::new(pattern)
                .strip_prefix(&root)
                .map_or_else(|_| pattern.to_string(), |p| format!("/{}", p.display()));
            let relative = if cfg!(windows) {
                relative.replace('\\', "/")
            } else {
                relative
            };
            let relative = match relative.strip_prefix("./") {
                Some(rest) => format!("/{rest}"),
                None => relative,
            };
            if relative.trim_matches('/').trim().is_empty() {
                return Err(bad("name a file, directory or glob after the `!`").into());
            }
            rules
                .add_line(None, &relative)
                .map_err(|e| bad(&e.to_string()))?;
            any = true;
        }
        let rules = if any {
            Some(rules.build().map_err(|e| UsageError::new(e.to_string()))?)
        } else {
            None
        };
        Ok((targets, Self { root, rules }))
    }

    pub(crate) fn contains(&self, path: &Path) -> bool {
        let Some(rules) = &self.rules else {
            return false;
        };
        let absolute = normalize_lexical(&self.root.join(path));
        let relative: PathBuf = match absolute.strip_prefix(&self.root) {
            Ok(rel) => rel.to_path_buf(),
            // Outside the current directory only patterns without a `/` can match.
            Err(_) => absolute
                .components()
                .filter(|c| matches!(c, Component::Normal(_)))
                .collect(),
        };
        rules
            .matched_path_or_any_parents(relative, false)
            .is_ignore()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn excludes(patterns: &[&str]) -> Excludes {
        let paths: Vec<PathBuf> = patterns.iter().map(PathBuf::from).collect();
        let root = std::env::temp_dir().join("mercury-exclude-test");
        let (targets, excludes) = Excludes::split_at(&paths, root).unwrap();
        assert!(targets.is_empty());
        excludes
    }

    #[test]
    fn patterns_mean_what_they_mean_in_gitignore() {
        for (pattern, path, expected) in [
            ("!*.lock", "a/b/Cargo.lock", true),
            ("!*.lock", "a/lock.rs", false),
            ("!src/gen", "src/gen/deep/x.rs", true),
            ("!src/gen", "./src/gen/x.rs", true),
            ("!./src/gen", "src/gen/x.rs", true),
            ("!src/gen", "other/src/gen/x.rs", false),
            ("!src/**/*_test.rs", "src/a/b_test.rs", true),
            ("!src/**/*_test.rs", "src/a/b.rs", false),
            ("!vendor", "x/vendor/y.rs", true),
            ("!*.lock", "../elsewhere/x.lock", true),
        ] {
            assert_eq!(
                excludes(&[pattern]).contains(Path::new(path)),
                expected,
                "{pattern} on {path}"
            );
        }
        let absolute = std::env::temp_dir().join("mercury-exclude-test/src/gen");
        let pattern = format!("!{}", absolute.display());
        assert!(excludes(&[&pattern]).contains(&absolute.join("x.rs")));
        assert!(!excludes(&[]).contains(Path::new("a.rs")));
    }

    #[test]
    fn an_empty_exclusion_is_a_usage_error() {
        for bad in ["!", "!./", "!/"] {
            assert!(Excludes::split(&[bad.into()]).is_err(), "{bad}");
        }
    }
}
