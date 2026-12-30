//! Which files does a failed `--verify` blame?
//!
//! One bad file out of forty should not cost the other thirty-nine. This
//! module finds the edits a failing check complains about, first by reading its
//! output and then, when the output names nobody, by bisection. Repairs use the
//! first half to re-prompt only the files at fault; `--keep-passing` uses both.

use std::collections::HashMap;
use std::path::Path;

use futures::future::BoxFuture;

/// Upper bound on extra check runs `--keep-passing` may spend on one failure.
pub const MAX_KEEP_PASSING_RUNS: u32 = 12;

fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            // CSI sequence: parameters, then one final byte in `@`..=`~`.
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn is_name_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-')
}

/// End offsets of every place `needle` stands in `hay` as a whole path (or the
/// tail of a longer one).
fn mentions<'a>(hay: &'a str, needle: &'a str) -> impl Iterator<Item = usize> + 'a {
    hay.match_indices(needle).filter_map(move |(start, _)| {
        let end = start + needle.len();
        let before = hay[..start].chars().next_back();
        let mut after = hay[end..].chars();
        let next = after.next();
        // `a.rs.bak` and `a.rsx` are other files; `a.rs.` ends a sentence.
        let extends = next.is_some_and(is_name_char)
            || (next == Some('.') && after.next().is_some_and(is_name_char));
        let whole = !before.is_some_and(|c| is_name_char(c) || c == '.');
        // `./a.rs` is still `a.rs`.
        let dotted = before == Some('.') && needle.starts_with('/');
        ((whole || dotted) && !extends).then_some(end)
    })
}

fn display_path(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    text.trim_start_matches("./").to_string()
}

/// Indices into `paths` of the files `output` names, in order. Empty when it
/// names none of them.
pub fn blamed_files(output: &str, paths: &[&Path]) -> Vec<usize> {
    let hay = strip_ansi(output).replace('\\', "/");
    let names: Vec<String> = paths.iter().map(|p| display_path(p)).collect();
    // `src/a.rs` in the output must not blame a root-level `a.rs` as well, so
    // each place belongs to the longest path that ends there.
    let mut owner: HashMap<usize, usize> = HashMap::new();
    for (i, name) in names.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
        for end in mentions(&hay, name) {
            let current = owner.entry(end).or_insert(i);
            if names[*current].len() < name.len() {
                *current = i;
            }
        }
    }
    let mut hit = vec![false; paths.len()];
    for &i in owner.values() {
        hit[i] = true;
    }
    if !hit.contains(&true) {
        // Some tools (`go test`, for one) print bare file names. Trust those
        // only when they can mean a single file.
        let bases: Vec<&str> = names
            .iter()
            .map(|n| n.rsplit('/').next().unwrap_or(n))
            .collect();
        for (i, base) in bases.iter().enumerate() {
            let unique = bases.iter().filter(|b| *b == base).count() == 1;
            hit[i] = unique && !base.is_empty() && mentions(&hay, base).next().is_some();
        }
    }
    (0..paths.len()).filter(|&i| hit[i]).collect()
}

/// Result of one check run with some of the edits applied.
pub struct Trial<R> {
    pub passed: bool,
    /// The check's output, read for file names when it failed.
    pub output: String,
    pub report: R,
}

/// Applies exactly the edits marked `true`, runs the check, and returns what it
/// said. `None` stops the search (a write failed, or the run was interrupted).
pub type TrialFn<'f, R> = dyn FnMut(Vec<bool>) -> BoxFuture<'f, Option<Trial<R>>> + Send + 'f;

pub struct Kept<R> {
    /// For each edit, whether it stays.
    pub keep: Vec<bool>,
    /// The passing check run for exactly that set of edits.
    pub report: R,
    pub runs: u32,
}

/// Find a set of edits the check accepts, given the paths and the output of the
/// run that failed with all of them applied. `None` when nothing can be kept;
/// the caller then restores everything.
pub async fn find_passing_subset<'f, R>(
    paths: &[&Path],
    failure: &str,
    max_runs: u32,
    trial: &mut TrialFn<'f, R>,
) -> Option<Kept<R>> {
    let n = paths.len();
    if n < 2 {
        return None;
    }
    let mut runs = 0;

    // The output usually says who is at fault. Drop those and look again.
    let mut keep = vec![true; n];
    let mut output = failure.to_string();
    while runs < max_runs {
        let live: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
        let live_paths: Vec<&Path> = live.iter().map(|&i| paths[i]).collect();
        let blamed = blamed_files(&output, &live_paths);
        if blamed.is_empty() || blamed.len() == live.len() {
            break;
        }
        for b in blamed {
            keep[live[b]] = false;
        }
        let t = trial(keep.clone()).await?;
        runs += 1;
        if t.passed {
            let report = t.report;
            return Some(Kept { keep, report, runs });
        }
        output = t.output;
    }

    // Nobody named, or the wrong ones: bisect. That only makes sense if the
    // check passes without any of the edits.
    if runs >= max_runs {
        return None;
    }
    let mut keep = vec![false; n];
    let base = trial(keep.clone()).await?;
    runs += 1;
    if !base.passed {
        return None;
    }
    let mut best = None;
    struct Group {
        files: Vec<usize>,
        /// Known to fail on top of `keep`, so there is no need to try it.
        bad: bool,
        /// The entry below on the stack is this group's untried other half.
        left_half: bool,
    }
    let mut groups = vec![Group {
        files: (0..n).collect(),
        bad: true,
        left_half: false,
    }];
    while let Some(group) = groups.pop() {
        if !group.bad {
            if runs >= max_runs {
                break;
            }
            let mut attempt = keep.clone();
            group.files.iter().for_each(|&i| attempt[i] = true);
            let t = trial(attempt.clone()).await?;
            runs += 1;
            if t.passed {
                keep = attempt;
                best = Some(t.report);
                // The pair fails, so the other half is what makes it fail.
                if group.left_half {
                    groups.last_mut().expect("other half is queued").bad = true;
                }
                continue;
            }
        }
        if group.files.len() > 1 {
            let (left, right) = group.files.split_at(group.files.len() / 2);
            for (files, left_half) in [(right, false), (left, true)] {
                groups.push(Group {
                    files: files.to_vec(),
                    bad: false,
                    left_half,
                });
            }
        }
    }
    best.map(|report| Kept { keep, report, runs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn paths(names: &[&'static str]) -> Vec<&'static Path> {
        names.iter().map(|n| Path::new(*n)).collect()
    }

    #[test]
    fn blame_reads_common_compiler_and_test_output() {
        let files = paths(&["src/a.rs", "./src/b.rs", "a.rs", "tests/a_test.go"]);
        let rustc = "error[E0308]: mismatched types\n  --> src/a.rs:3:5\n";
        assert_eq!(blamed_files(rustc, &files), [0]);
        let color = "\u{1b}[0m\u{1b}[1m\u{1b}[38;5;12m--> \u{1b}[0m\u{1b}[31msrc/b.rs:1:1\u{1b}[0m";
        assert_eq!(blamed_files(color, &files), [1]);
        assert_eq!(blamed_files("File \"/w/src/a.rs\", line 2", &files), [0]);
        assert_eq!(blamed_files("src\\b.rs(4,2): error CS1002", &files), [1]);
        assert_eq!(blamed_files("./a.rs:1: oops", &files), [2]);
        // Bare names count only when nothing better matched.
        assert_eq!(blamed_files("a_test.go:12: got 1", &files), [3]);
    }

    #[test]
    fn blame_ignores_look_alikes_and_ambiguous_names() {
        let files = paths(&["src/mod.rs", "lib/mod.rs"]);
        assert!(blamed_files("mod.rs:1: oops", &files).is_empty());
        assert!(blamed_files("src/mod.rs.bak src/mod.rsx xsrc/mod.rs", &files).is_empty());
        assert!(blamed_files("exit status 1", &files).is_empty());
    }

    /// Runs the search against a check that fails while any `bad` edit is on.
    async fn search(
        names: &[&'static str],
        bad: &[usize],
        names_culprit: bool,
        max_runs: u32,
    ) -> (Option<Kept<Vec<bool>>>, usize) {
        let files = paths(names);
        let calls = Arc::new(Mutex::new(0usize));
        let bad = bad.to_vec();
        let owned: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        let say = move |on: &[bool]| {
            let hits: Vec<&str> = bad
                .iter()
                .filter(|&&b| on[b])
                .map(|&b| owned[b].as_str())
                .collect();
            let output = match hits.first() {
                Some(name) if names_culprit => format!("{name}:1: error"),
                _ => "failed".to_string(),
            };
            (hits.is_empty(), output)
        };
        let first = say(&vec![true; names.len()]).1;
        let seen = calls.clone();
        let mut trial = move |on: Vec<bool>| -> BoxFuture<'static, Option<Trial<Vec<bool>>>> {
            *seen.lock().unwrap() += 1;
            let (passed, output) = say(&on);
            Box::pin(async move {
                Some(Trial {
                    passed,
                    output,
                    report: on,
                })
            })
        };
        let found = find_passing_subset(&files, &first, max_runs, &mut trial).await;
        let n = *calls.lock().unwrap();
        (found, n)
    }

    const NAMES: [&str; 8] = [
        "a.rs", "b.rs", "c.rs", "d.rs", "e.rs", "f.rs", "g.rs", "h.rs",
    ];

    #[tokio::test]
    async fn named_culprits_are_dropped_one_run_each() {
        let (found, calls) = search(&NAMES, &[2, 5], true, 12).await;
        let found = found.unwrap();
        assert_eq!(calls, 2);
        assert_eq!(found.runs, 2);
        let dropped: Vec<usize> = (0..8).filter(|&i| !found.keep[i]).collect();
        assert_eq!(dropped, [2, 5]);
        assert_eq!(found.report, found.keep);
    }

    #[tokio::test]
    async fn silent_failures_are_bisected() {
        for bad in 0..8 {
            let (found, calls) = search(&NAMES, &[bad], false, 12).await;
            let found = found.unwrap();
            let dropped: Vec<usize> = (0..8).filter(|&i| !found.keep[i]).collect();
            assert_eq!(dropped, [bad]);
            // The report must belong to the very set that is kept.
            assert_eq!(found.report, found.keep);
            assert!(calls <= 7, "{calls} runs for {bad}");
        }
    }

    #[tokio::test]
    async fn gives_up_when_nothing_passes_or_the_budget_is_gone() {
        assert!(search(&NAMES[..1], &[0], false, 12).await.0.is_none());
        let all: Vec<usize> = (0..8).collect();
        let (found, calls) = search(&NAMES, &all, false, 12).await;
        assert!(found.is_none());
        assert!(calls <= 12);
        assert!(search(&NAMES, &[0, 1, 2, 3], false, 2).await.0.is_none());
    }
}
