//! `golden.txt` holds small programs and what Python 3.12 itself printed for them (its error as
//! `Kind: message|line`). The Code lab must print the same.

use super::*;

fn told(o: &Outcome) -> String {
    let mut s = o.out.clone();
    if let Some(e) = &o.err {
        s += &format!("{}: {}|{}\n", e.kind, e.msg, e.line);
    }
    s
}

#[test]
fn programs_print_what_python_prints() {
    let mut n = 0;
    // A Windows checkout may have its own line ends.
    let golden = include_str!("golden.txt").replace("\r\n", "\n");
    let mut rest = golden.as_str();
    while let Some(r) = rest.strip_prefix("===== ") {
        let (name, r) = r.split_once('\n').unwrap();
        let (src, r) = r.split_once("\n===== out\n").unwrap();
        let end = if r.starts_with("===== ") { 0 } else { r.find("\n===== ").map_or(r.len(), |i| i + 1) };
        let got = told(&run(src, Opts { inputs: vec!["Ada".into(), "5".into()], ..Default::default() }));
        assert_eq!(got.trim_end(), r[..end].trim_end(), "{name}");
        rest = &r[end..];
        n += 1;
    }
    assert!(n > 150, "{n}");
}

#[test]
fn no_program_can_run_away() {
    let stops = |src: &str| {
        let o = run(src, Opts { seconds: 1.0, ..Default::default() });
        assert!(o.seconds < 5.0 && o.out.len() < 300_000, "{src}");
        o.err.map(|e| e.kind).unwrap_or_default()
    };
    assert_eq!(stops("while True:\n    pass\n"), HALT);
    assert_eq!(stops("while True:\n    print('x' * 1000)\n"), HALT);
    assert_eq!(stops("def f(n):\n    return f(n + 1)\nf(0)\n"), "RecursionError");
    assert_eq!(stops("a = [1]\nwhile True:\n    a = a + a\n"), "MemoryError");
    assert_eq!(stops("while True:\n    try:\n        x = 1 / 0\n    except:\n        pass\n"), HALT);
    stops(&format!("x = {}1{}\n", "(".repeat(5000), ")".repeat(5000)));
    stops(&format!("x = {}1\n", "-".repeat(50_000)));
}

#[test]
fn there_is_no_way_out_of_the_lab() {
    for src in ["open('x')", "import os", "import subprocess", "__import__('os')", "eval('1')", "exec('1')", "().__class__", "from sys import path", "globals()"] {
        assert!(run(src, Opts::default()).err.is_some(), "{src}");
    }
}

#[test]
fn a_program_can_be_stopped_and_watched() {
    let stop = Arc::new(AtomicBool::new(false));
    let slot = start("while True:\n    pass\n", Opts { stop: stop.clone(), ..Default::default() }, || {});
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::Instant::now();
    while slot.lock().unwrap().is_none() {
        assert!(t.elapsed().as_secs() < 5);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let o = run("x = 2\nfor i in range(3):\n    x = x * 2\nprint(x)\n", Opts { watch: true, asks: vec!["x + 1".into(), "nope".into()], ..Default::default() });
    assert_eq!(o.out, "16\n");
    assert_eq!(o.answers[0], Ok("17".into()));
    assert!(o.answers[1].is_err());
    assert_eq!(o.steps[0].line, 1);
    assert!(o.steps.last().unwrap().vars.contains(&("x".into(), "16".into())));
}
