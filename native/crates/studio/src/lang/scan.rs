//! Finds the strings in the source code that go through the translation tables. Used by `build.rs`
//! (to put the ones seen most first in the file a translator fills in) and by the tests.

use std::path::{Path, PathBuf};

/// A Rust string literal's body with its escapes resolved.
fn literal(body: &str) -> String {
    let mut out = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('u') => {
                let hex: String = chars.by_ref().skip(1).take_while(|c| *c != '}').collect();
                out.extend(u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32));
            }
            // A backslash at the end of a line joins it to the next, dropping the indent.
            Some('\n') => {
                while chars.peek().is_some_and(|c| c.is_whitespace()) {
                    chars.next();
                }
            }
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

/// Every string the code under `src` hands to `tr`, `trf`, `tr_dyn` or `mark` as a literal, with
/// the file it is in (relative to `src`).
pub fn strings(src: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    walk(src, src, &mut out);
    out
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, String)>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        let own = path.file_name().is_some_and(|n| n == "lang.rs" || n == "lang");
        if own {
            continue;
        }
        if path.is_dir() {
            walk(root, &path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let file = path.strip_prefix(root).unwrap_or(&path);
            calls(&std::fs::read_to_string(&path).unwrap_or_default(), &mut |s| out.push((file.to_path_buf(), s)));
        }
    }
}

fn calls(src: &str, found: &mut dyn FnMut(String)) {
    for call in ["tr(", "tr_s(", "trf(", "tr_dyn(", "tr_dyn_cow(", "mark(", "Column::new("] {
        let mut rest = src;
        while let Some(at) = rest.find(call) {
            let before = rest[..at].chars().next_back();
            let after = rest[at + call.len()..].trim_start();
            rest = &rest[at + call.len()..];
            if before.is_some_and(|c| c.is_alphanumeric() || c == '_') || !after.starts_with('"') {
                continue;
            }
            let body = &after[1..];
            let mut end = 0;
            let bytes = body.as_bytes();
            while end < bytes.len() && bytes[end] != b'"' {
                end += if bytes[end] == b'\\' { 2 } else { 1 };
            }
            let s = literal(body.get(..end).unwrap_or_default());
            if s.chars().any(char::is_alphabetic) {
                found(s);
            }
        }
    }
}
