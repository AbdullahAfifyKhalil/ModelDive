//! Guard: every view shows an "Ask AI" entry (the shared header's button or the shared chip in
//! its own toolbar). Each view is drawn off screen with the tiny language model open — and once
//! with no model kind it applies to, as views draw their empty states then too.

use std::time::{Duration, Instant};

use modeldive_studio::components::header;

#[test]
fn every_view_has_ask_ai() {
    let dir = std::env::temp_dir().join(format!("modeldive-ask-guard-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    // No looking for assistant tools on this computer: the picture stays the same everywhere.
    std::env::set_var("MODELDIVE_CLI_DIRS", "/nonexistent");
    std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    std::env::set_var("MODELDIVE_TUTORIAL_SKETCH", "1");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = modeldive_studio::Studio::new(Some(model.into()));
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut st, 1280.0, 800.0, 1.0, false, &[]);
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(st.has_model(), "tiny model did not open");
    let names = st.view_names();
    let mut missing = Vec::new();
    for n in &names {
        st.select(n);
        modeldive_ui::render_offscreen(&mut st, 1280.0, 800.0, 1.0, false, &[]);
        if !header::ask_drawn() {
            missing.push(*n);
        }
    }
    assert!(missing.is_empty(), "views with no Ask AI entry: {missing:?}");
    eprintln!("{} views, each with an Ask AI entry", names.len());
}
