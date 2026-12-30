//! SEARCH/REPLACE edits: the model returns only the parts that change.
//!
//! Rewriting a whole file costs output tokens for every untouched line and
//! stops working once the file is longer than a model can write in one answer.
//! Here the model quotes the lines to change instead, and mercury puts the new
//! ones in their place. A block is applied only where its quoted lines occur
//! exactly once, so a bad quote is an error, never a guess.

use std::fmt;

pub const RULES: &str = "\
Return only the parts that change, as one or more SEARCH/REPLACE blocks in exactly this form:

<<<<<<< SEARCH
lines copied from the file
=======
the new lines
>>>>>>> REPLACE

Copy the SEARCH lines character for character, including indentation, and include enough of \
them to match one place only. Keep each block small and leave unchanged code out. To delete \
lines, leave the part after ======= empty. If nothing needs to change, answer NO CHANGES.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub search: Vec<String>,
    pub replace: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchError {
    NoBlocks,
    Unfinished(usize),
    EmptySearch(usize),
    NotFound(usize, String),
    Ambiguous(usize, usize),
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBlocks => write!(f, "the answer has no SEARCH/REPLACE blocks"),
            Self::Unfinished(n) => write!(f, "block {n} is not closed with >>>>>>> REPLACE"),
            Self::EmptySearch(n) => write!(f, "block {n} has no SEARCH lines"),
            Self::NotFound(n, line) => {
                write!(
                    f,
                    "the SEARCH lines of block {n} are not in the file (they start with `{line}`)"
                )
            }
            Self::Ambiguous(n, count) => {
                write!(
                    f,
                    "the SEARCH lines of block {n} match {count} places in the file"
                )
            }
        }
    }
}

impl std::error::Error for PatchError {}

fn is_marker(line: &str, c: char, word: &str) -> bool {
    let line = line.trim();
    let rest = line.trim_start_matches(c);
    (6..=9).contains(&(line.len() - rest.len())) && rest.trim() == word
}

/// Read the blocks out of a model's answer, ignoring prose and code fences
/// around them. An explicit "no changes" is an empty list.
pub fn parse(answer: &str) -> Result<Vec<Block>, PatchError> {
    let mut blocks = Vec::new();
    let mut lines = answer.lines();
    while let Some(line) = lines.next() {
        if !is_marker(line, '<', "SEARCH") {
            continue;
        }
        let n = blocks.len() + 1;
        let mut block = Block {
            search: Vec::new(),
            replace: Vec::new(),
        };
        let mut in_replace = false;
        loop {
            let line = lines.next().ok_or(PatchError::Unfinished(n))?;
            if is_marker(line, '<', "SEARCH") {
                return Err(PatchError::Unfinished(n));
            }
            if !in_replace && is_marker(line, '=', "") {
                in_replace = true;
            } else if in_replace && is_marker(line, '>', "REPLACE") {
                break;
            } else if in_replace {
                block.replace.push(line.to_string());
            } else {
                block.search.push(line.to_string());
            }
        }
        if block.search.iter().all(|l| l.trim().is_empty()) {
            return Err(PatchError::EmptySearch(n));
        }
        blocks.push(block);
    }
    let says_none = || {
        let text = answer.trim().trim_matches(['`', '.', '*', '\n']).trim();
        text.eq_ignore_ascii_case("no changes")
    };
    if blocks.is_empty() && !says_none() {
        return Err(PatchError::NoBlocks);
    }
    Ok(blocks)
}

/// Start indices of every run of `lines` that equals `wanted` under `same`.
fn places(lines: &[&str], wanted: &[String], same: impl Fn(&str, &str) -> bool) -> Vec<usize> {
    if wanted.len() > lines.len() {
        return Vec::new();
    }
    (0..=lines.len() - wanted.len())
        .filter(|&at| {
            wanted
                .iter()
                .zip(&lines[at..])
                .all(|(want, have)| same(want, have))
        })
        .collect()
}

fn indent_of(line: &str) -> &str {
    &line[..line.len() - line.trim_start().len()]
}

/// Move `replace` from the indentation the model used to the file's own.
/// `None` when the quoted lines are not off by one constant indent.
fn reindent(block: &Block, found: &[&str]) -> Option<Vec<String>> {
    let shift = |line: &str, from: &str, to: &str| -> Option<String> {
        if line.trim().is_empty() {
            return Some(line.to_string());
        }
        Some(format!("{to}{}", line.strip_prefix(from)?))
    };
    let first = block.search.iter().position(|l| !l.trim().is_empty())?;
    let (quoted, actual) = (indent_of(&block.search[first]), indent_of(found[first]));
    // One of the two must extend the other: the model dropped or added a level.
    let (from, to) = if let Some(missing) = actual.strip_suffix(quoted) {
        ("", missing)
    } else {
        (quoted.strip_suffix(actual)?, "")
    };
    for (want, have) in block.search.iter().zip(found) {
        if shift(want, from, to)?.trim_end() != have.trim_end() {
            return None;
        }
    }
    block.replace.iter().map(|l| shift(l, from, to)).collect()
}

/// Apply `blocks` in order. Line endings are the caller's business: `original`
/// is split into lines and the result is joined with `\n`.
pub fn apply(original: &str, blocks: &[Block]) -> Result<String, PatchError> {
    let mut lines: Vec<String> = original.lines().map(str::to_string).collect();
    for (i, block) in blocks.iter().enumerate() {
        let n = i + 1;
        let current: Vec<&str> = lines.iter().map(String::as_str).collect();
        // Exact first, then forgiving of trailing blanks, then of an indent the
        // model shifted as a whole.
        let mut at = places(&current, &block.search, |a, b| a == b);
        let mut replace = block.replace.clone();
        if at.is_empty() {
            at = places(&current, &block.search, |a, b| a.trim_end() == b.trim_end());
        }
        if at.is_empty() {
            let shifted: Vec<(usize, Vec<String>)> =
                places(&current, &block.search, |a, b| a.trim() == b.trim())
                    .into_iter()
                    .filter_map(|p| {
                        reindent(block, &current[p..p + block.search.len()]).map(|r| (p, r))
                    })
                    .collect();
            at = shifted.iter().map(|(p, _)| *p).collect();
            if let [(_, moved)] = shifted.as_slice() {
                replace = moved.clone();
            }
        }
        match at.as_slice() {
            [] => {
                let line = block.search.iter().find(|l| !l.trim().is_empty());
                let line: String = line.map_or("", |l| l.trim()).chars().take(80).collect();
                return Err(PatchError::NotFound(n, line));
            }
            [at] => {
                lines.splice(*at..*at + block.search.len(), replace);
            }
            many => return Err(PatchError::Ambiguous(n, many.len())),
        }
    }
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "fn a() {\n    one();\n}\n\nfn b() {\n    one();\n    two();\n}\n";

    fn block(search: &str, replace: &str) -> String {
        let end = if replace.is_empty() { "" } else { "\n" };
        format!("<<<<<<< SEARCH\n{search}\n=======\n{replace}{end}>>>>>>> REPLACE\n")
    }

    fn patched(answer: &str) -> Result<String, PatchError> {
        apply(FILE, &parse(answer)?)
    }

    #[test]
    fn applies_edits_insertions_and_deletions_in_order() {
        let answer = format!(
            "Sure:\n```rust\n{}{}```\nDone.",
            block("fn a() {\n    one();", "fn a() {\n    zero();\n    one();"),
            block("    two();", "")
        );
        assert_eq!(
            patched(&answer).unwrap(),
            "fn a() {\n    zero();\n    one();\n}\n\nfn b() {\n    one();\n}"
        );
    }

    #[test]
    fn a_quote_must_match_exactly_one_place() {
        assert_eq!(
            patched(&block("    one();", "    x();")),
            Err(PatchError::Ambiguous(1, 2))
        );
        assert_eq!(
            patched(&block("    three();", "    x();")),
            Err(PatchError::NotFound(1, "three();".into()))
        );
        assert_eq!(patched(&block("", "x")), Err(PatchError::EmptySearch(1)));
    }

    #[test]
    fn forgives_trailing_blanks_and_a_shifted_indent() {
        assert_eq!(
            patched(&block("    one();  \n    two();", "    two();")).unwrap(),
            "fn a() {\n    one();\n}\n\nfn b() {\n    two();\n}"
        );
        // The model dropped the common indent of what it quoted.
        assert_eq!(
            patched(&block("one();\ntwo();", "if x {\n    two();\n}")).unwrap(),
            "fn a() {\n    one();\n}\n\nfn b() {\n    if x {\n        two();\n    }\n}"
        );
        // Uneven indentation is a wrong quote, not a shifted one.
        assert!(matches!(
            patched(&block("one();\n  two();", "x();")),
            Err(PatchError::NotFound(1, _))
        ));
    }

    #[test]
    fn tells_no_changes_from_a_useless_answer() {
        assert_eq!(parse("NO CHANGES").unwrap(), []);
        assert_eq!(parse("```\nNo changes.\n```").unwrap(), []);
        assert_eq!(parse("fn a() {}"), Err(PatchError::NoBlocks));
        assert_eq!(
            parse("<<<<<<< SEARCH\na\n=======\nb\n"),
            Err(PatchError::Unfinished(1))
        );
    }
}
