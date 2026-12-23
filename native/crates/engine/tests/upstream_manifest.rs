//! ROADMAP 6n: the pinned upstream manifest and our support tables agree. If this fails, a
//! table changed (a new GGUF type decoded, a model type added…): run
//! `modeldive upstream regen --write` (or fix the table) so the manifest says what the code does.

use modeldive_engine::upstream::{self, CATEGORIES};

#[test]
fn every_category_is_pinned() {
    let pins = upstream::pinned();
    for c in CATEGORIES {
        let p = pins.iter().find(|p| p.id == c.id).unwrap_or_else(|| panic!("{} is not in assets/upstream.txt", c.id));
        assert!(!p.upstream.is_empty(), "{}: empty upstream list", c.id);
        assert!(!p.checked.is_empty() && !p.reference.is_empty(), "{}: no date or reference", c.id);
    }
    for p in &pins {
        assert!(upstream::category(&p.id).is_some(), "unknown category {} in the manifest", p.id);
    }
}

#[test]
fn support_tables_match_the_manifest() {
    for p in upstream::pinned() {
        let now = upstream::ours_of(&p.id, &p.upstream);
        let gained: Vec<&String> = now.iter().filter(|i| !p.ours.contains(i)).collect();
        let lost: Vec<&String> = p.ours.iter().filter(|i| !now.contains(i)).collect();
        assert!(gained.is_empty() && lost.is_empty(), "{}: the code now supports {gained:?} and no longer supports {lost:?} compared with the manifest; run `modeldive upstream regen --write`", p.id);
    }
}

#[test]
fn offline_status_reports_zero_gaps() {
    let r = upstream::status();
    assert!(!r.live);
    for c in &r.categories {
        if c.id == "releases" {
            continue;
        }
        let missing: Vec<&String> = c.upstream.iter().filter(|i| !c.ours.contains(i)).collect();
        assert!(missing.is_empty(), "{}: {} missing items: {missing:?}", c.id, missing.len());
    }
    assert!(r.gaps.is_empty(), "expected 0 offline gaps, got: {:?}", r.gaps.iter().map(|g| (&g.category, &g.item)).collect::<Vec<_>>());
    let j = r.to_json();
    assert!(j.get("gaps").and_then(|g| g.as_array()).is_some_and(|g| g.is_empty()));
    assert_eq!(upstream::manifest_text(&r), upstream::MANIFEST.replace("\r\n", "\n"), "assets/upstream.txt differs from canonical manifest_text");
}

/// The README's run / partly / inspect-only numbers come from this file, and this file from the
/// family registry.
#[test]
fn runnable_counts_match_the_family_registry() {
    let now = upstream::runs_text();
    if std::env::var_os("MODELDIVE_WRITE_RUNS").is_some() {
        std::fs::write(upstream::RUNS_PATH, &now).unwrap();
    }
    let file = std::fs::read_to_string(upstream::RUNS_PATH).unwrap().replace("\r\n", "\n");
    assert_eq!(file, now, "run MODELDIVE_WRITE_RUNS=1 cargo test -p modeldive-engine --test upstream_manifest, then scripts/gen_readme_tables.py");
    // Each recognised kind of model is counted once.
    for line in now.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(' ').collect();
        if f[3] != "-" {
            let n: usize = f[3..].iter().map(|x| x.parse::<usize>().unwrap()).sum();
            assert_eq!(n, f[2].parse::<usize>().unwrap(), "{line}");
        }
    }
}
