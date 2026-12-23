//! A test that cannot run must say so. Tests used to `return` when a file outside git was
//! missing, and showed as passed on every machine but one. This reads the source of every crate
//! and refuses that: a test commits or generates its fixture, or carries
//! `#[ignore = "needs …"]` and fails when it is run without what it needs.

use std::path::{Path, PathBuf};

/// Tests that may still return early: the platform or the machine decides, and why.
const ALLOWED: &[(&str, &str)] = &[
    ("metal_draws_a_sphere", NO_GPU),
    ("metal_dimmed_parts_are_transparent", NO_GPU),
    ("metal_points_and_bloom", NO_GPU),
    ("parses_hdiutil_attach_mount_point", "a mount point in a text it parses; opens nothing"),
];
/// Virtual Macs have no Metal device at all; with one, `gpu()` fails instead of returning None.
const NO_GPU: &str = "a Mac without any Metal device";

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "target") {
                sources(&p, out);
            }
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

struct Test {
    name: String,
    line: usize,
    ignored: bool,
    body: String,
}

/// The `#[test]` functions of a file (formatted source: a function ends at a `}` as deep as its
/// `fn`, or on its own line).
fn tests_in(src: &str) -> Vec<Test> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if l.trim() != "#[test]" {
            continue;
        }
        let Some(at) = (i + 1..lines.len().min(i + 12)).find(|&k| lines[k].trim_start().starts_with("fn ")) else { continue };
        let above = (0..i).rev().take_while(|&k| lines[k].trim_start().starts_with("#[")).last().unwrap_or(i);
        let depth = &lines[at][..lines[at].len() - lines[at].trim_start().len()];
        let end = if lines[at].trim_end().ends_with('}') { at } else { (at + 1..lines.len()).find(|&k| lines[k] == format!("{depth}}}")).unwrap_or(lines.len() - 1) };
        out.push(Test {
            name: lines[at].trim_start()[3..].split('(').next().unwrap_or("").to_string(),
            line: at + 1,
            ignored: lines[above..at].iter().any(|a| a.trim_start().starts_with("#[ignore")),
            // Comments may talk about anything.
            body: lines[at..=end].iter().map(|l| l.split(" // ").next().unwrap_or("")).filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n"),
        });
    }
    out
}

/// Why this test body can pass without testing anything, if it can.
fn silent_skip(body: &str) -> Option<&'static str> {
    if body.contains(".work/") || body.contains("research/") || body.contains("(\"/Volumes/") {
        return Some("reads files that are not in git");
    }
    let lower = body.to_lowercase();
    if ["skipped:", "skipping", "\"skip"].iter().any(|w| lower.lines().any(|l| (l.contains("println!") || l.contains("eprint!")) && l.contains(w))) {
        return Some("prints that it skips");
    }
    // An early `return;` under a condition on a file, a variable or an optional value.
    let lines: Vec<&str> = body.lines().collect();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim();
        if !(t == "return;" || t.ends_with("{ return };") || t.ends_with("{ return; }") || t.ends_with("{ return; };") || t.ends_with("{ return }")) {
            continue;
        }
        // The return of a closure (a test's own server thread) ends the closure, not the test.
        let indent = |l: &str| l.len() - l.trim_start().len();
        let mut depth = indent(l);
        let in_closure = lines[1..i.max(1)].iter().rev().filter(|l| !l.trim().is_empty()).any(|up| {
            let outer = indent(up) < depth;
            depth = depth.min(indent(up));
            outer && up.trim_end().ends_with("| {")
        });
        if in_closure {
            continue;
        }
        let near = lines[i.saturating_sub(3)..=i].join(" ");
        if ["exists()", "is_file()", "is_dir()", "env::var", "else {", ".is_none()", ".is_err()"].iter().any(|w| near.contains(w)) {
            return Some("returns early when something is missing");
        }
    }
    None
}

#[test]
fn no_test_passes_without_testing() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    sources(&root, &mut files);
    let (mut seen, mut bad, mut used) = (0, Vec::new(), Vec::new());
    // This file holds examples of what it refuses.
    for f in files.iter().filter(|f| !f.ends_with("no_silent_skips.rs")) {
        let src = std::fs::read_to_string(f).unwrap().replace("\r\n", "\n");
        for t in tests_in(&src) {
            seen += 1;
            if let Some(why) = silent_skip(&t.body).filter(|_| !t.ignored) {
                match ALLOWED.iter().find(|(n, _)| *n == t.name) {
                    Some((n, _)) => used.push(*n),
                    None => bad.push(format!("{}:{} {}: {why}", f.strip_prefix(&root).unwrap_or(f).display(), t.line, t.name)),
                }
            }
        }
    }
    assert!(seen > 1000, "found only {seen} tests: has the source layout changed?");
    assert!(bad.is_empty(), "commit or generate the fixture, or add #[ignore = \"needs …\"] and fail without it:\n{}", bad.join("\n"));
    for (n, _) in ALLOWED {
        assert!(used.contains(n), "{n} no longer needs its exception");
    }
}

#[test]
fn the_guard_sees_the_usual_shapes() {
    let with = |inner: &str| format!("#[test]\nfn t() {{\n{inner}\n}}\n");
    let judge = |src: &str| silent_skip(&tests_in(src)[0].body);
    assert!(judge(&with("    let Ok(b) = std::fs::read(p) else { return };")).is_some());
    assert!(judge(&with("    if !p.exists() {\n        return;\n    }")).is_some());
    assert!(judge(&with("    let Some(d) = std::env::var_os(\"X\") else {\n        eprintln!(\"none\");\n        return;\n    };")).is_some());
    assert!(judge(&with("    eprintln!(\"skipped: no model\");")).is_some());
    assert!(judge(&with("    assert_eq!(1, 1); // return; if !p.exists()")).is_none());
    assert!(judge(&with("    std::thread::spawn(move || {\n        if x.is_err() {\n            return;\n        }\n    });")).is_none());
    assert!(tests_in("#[test]\n#[ignore = \"needs X\"]\nfn t() {\n}\n")[0].ignored);
}
