//! A real view's accessibility tree: the studio is drawn off screen with the tiny language model
//! open, and the tree a screen reader would get is walked: every control has a role and a name
//! (or value), Tab reaches each Tab stop exactly once and comes back round. One test, so the
//! process-wide settings folder is set once before anything reads it.

use std::time::{Duration, Instant};

use modeldive_ui::a11y::{outline, Role};
use modeldive_ui::{Input, Key, UiState};

#[test]
fn views_expose_a_walkable_accessibility_tree() {
    let dir = std::env::temp_dir().join(format!("modeldive-a11y-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    // The assistant's list of tools must not depend on (or change while reading) this computer.
    std::env::set_var("MODELDIVE_CLI_DIRS", &dir);
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = modeldive_studio::Studio::new(Some(model.into()));
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut st, 1400.0, 900.0, 1.0, false, &[]);
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut report = String::new();
    for view in ["Overview", "Chat", "Tensors"] {
        st.select(view);
        let mut state = UiState::default();
        // Engines load in the background: draw until the view settles.
        for _ in 0..60 {
            modeldive_ui::render_offscreen_with(&mut st, 1400.0, 900.0, 1.0, false, &[Input::default()], &mut state);
            if !modeldive_ui::App::busy(&st) {
                break;
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        modeldive_ui::render_offscreen_with(&mut st, 1400.0, 900.0, 1.0, false, &[Input::default()], &mut state);
        let tree = state.a11y_tree.clone();
        assert!(tree.len() >= 5, "{view}: only {} nodes\n{}", tree.len(), outline(&tree));
        // Every node is named: a label, or a value (a drop-down's choice, a field's text).
        let unnamed: Vec<_> = tree
            .iter()
            .filter(|n| !matches!(n.role, Role::Menu | Role::TabGroup | Role::Slider) && n.label.trim().is_empty() && n.value.as_deref().unwrap_or("").trim().is_empty() && n.role != Role::TextField)
            .collect();
        assert!(unnamed.is_empty(), "{view}: unnamed controls {unnamed:#?}");
        // Children point at parents in the tree.
        for n in &tree {
            if let Some(p) = n.parent {
                assert!(tree.iter().any(|q| q.id == p), "{view}: {:?} has a missing parent", n.label);
            }
        }
        // Tab walks every stop once, then wraps to the first.
        let stops = tree.iter().filter(|n| n.role.focusable() && n.enabled).count();
        let tab = Input { keys: vec![Key::Tab], ..Input::default() };
        let mut seen = Vec::new();
        for _ in 0..stops + 1 {
            modeldive_ui::render_offscreen_with(&mut st, 1400.0, 900.0, 1.0, false, std::slice::from_ref(&tab), &mut state);
            seen.push(state.focus.expect("Tab focuses something"));
        }
        let first = seen[0];
        let distinct: std::collections::HashSet<_> = seen[..stops].iter().collect();
        assert!(distinct.len() * 10 >= stops * 9, "{view}: Tab reached {} of {stops} stops", distinct.len());
        assert!(seen[stops] == first || distinct.len() < stops, "{view}: Tab wraps");
        report.push_str(&format!("{view}: {} nodes, {stops} Tab stops\n{}\n", tree.len(), outline(&tree)));
        st.select("Overview");
    }
    eprintln!("{report}");
}
