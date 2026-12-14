//! End-to-end verification for Back / Forward navigation, App-Wide + View-Level Undo / Redo,
//! Persistent Saved History (`history.json` across restarts), and the unified History popover.

use std::path::PathBuf;

use modeldive_core::obj;
use modeldive_studio::shell::history::HistoryTab;
use modeldive_studio::workspace::Target;
use modeldive_studio::Studio;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Input, Key, UiState};

fn fresh_settings_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("modeldive-hist-undo-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test settings dir");
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    std::env::set_var("MODELDIVE_TUTORIAL_SKETCH", "1");
    dir
}

fn draw(st: &mut Studio, state: &mut UiState, input: Input) {
    let _ = modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 1.0, false, &[input], state);
}

fn click(st: &mut Studio, state: &mut UiState, r: Rect) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let press = Input { mouse: (cx, cy), pressed: true, down: true, time: 1.0, ..Default::default() };
    let release = Input { mouse: (cx, cy), released: true, down: false, time: 1.05, ..Default::default() };
    let _ = modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 1.0, false, &[press, release], state);
    draw(st, state, Input { time: 1.1, ..Default::default() });
}

fn find_btn(state: &UiState, label: &str) -> Rect {
    state
        .a11y_tree
        .iter()
        .find(|n| n.label == label)
        .unwrap_or_else(|| panic!("expected button {label:?} in a11y_tree"))
        .rect
}

#[test]
fn back_forward_undo_redo_and_persistent_history_end_to_end() {
    let dir = fresh_settings_dir("e2e");

    // 1. Fresh launch: Back/Forward/Undo/Redo disabled, buttons present in Topbar.
    let mut st = Studio::new(None);
    let mut state = UiState::default();
    draw(&mut st, &mut state, Input::default());
    assert!(st.is_welcome());
    assert!(!st.history.can_back());
    assert!(!st.history.can_forward());
    assert!(!st.can_undo());
    assert!(!st.can_redo());

    let back_r = find_btn(&state, "Back");
    let fwd_r = find_btn(&state, "Forward");
    let hist_r = find_btn(&state, "History");
    let undo_r = find_btn(&state, "Undo");
    let redo_r = find_btn(&state, "Redo");
    assert!(back_r.y < 52.0 && fwd_r.y < 52.0 && hist_r.y < 52.0 && undo_r.y < 52.0 && redo_r.y < 52.0);

    // 2. Navigate Home -> Hardware -> Settings -> About, then Back & Forward via Topbar clicks + shortcuts.
    st.go(Target { view: "Hardware".into(), ..Default::default() });
    st.go(Target { view: "Settings".into(), ..Default::default() });
    st.go(Target { view: "About".into(), ..Default::default() });
    draw(&mut st, &mut state, Input::default());
    assert_eq!(st.current(), "About");
    assert!(st.history.can_back());
    assert!(!st.history.can_forward());
    assert!(st.history.visited().len() >= 3);

    // Click Topbar Back -> Settings
    click(&mut st, &mut state, back_r);
    assert_eq!(st.current(), "Settings");
    assert!(st.history.can_forward());

    // Keyboard ⌘[ -> Hardware
    draw(&mut st, &mut state, Input { shortcuts: vec![('[', false)], command: true, time: 1.2, ..Default::default() });
    assert_eq!(st.current(), "Hardware");

    // Keyboard Alt+Left -> Home (Welcome!)
    draw(&mut st, &mut state, Input { option: true, keys: vec![Key::Left], time: 1.3, ..Default::default() });
    assert!(st.is_welcome(), "Back to start must return cleanly to Home/Welcome");
    assert!(!st.history.can_back());

    // Click Topbar Forward -> Hardware
    click(&mut st, &mut state, fwd_r);
    assert_eq!(st.current(), "Hardware");

    // Keyboard ⌘] -> Settings
    draw(&mut st, &mut state, Input { shortcuts: vec![(']', false)], command: true, time: 1.4, ..Default::default() });
    assert_eq!(st.current(), "Settings");

    // 3. App-wide Undo & Redo (Layout Simple -> Advanced, Dark mode, Hover explanations).
    assert!(st.ctx.settings.is_simple());
    st.set_advanced_layout(true);
    draw(&mut st, &mut state, Input { time: 2.0, ..Default::default() });
    assert!(st.ctx.settings.is_advanced());
    assert!(st.can_undo(), "Layout switch must be recorded on Undo stack");
    assert!(st.undo_label().unwrap_or_default().contains("Advanced"));

    st.ctx.settings.appearance = 2;
    draw(&mut st, &mut state, Input { time: 2.2, ..Default::default() });
    assert!(st.undo_label().unwrap_or_default().contains("Dark"));

    // Click Topbar Undo -> reverts Dark mode back to System (0), layout stays Advanced.
    click(&mut st, &mut state, undo_r);
    assert_eq!(st.ctx.settings.appearance, 0);
    assert!(st.ctx.settings.is_advanced());
    assert!(st.can_redo());

    // Keyboard ⌘Z -> reverts Advanced layout back to Simple.
    draw(&mut st, &mut state, Input { shortcuts: vec![('z', false)], command: true, time: 2.4, ..Default::default() });
    assert!(st.ctx.settings.is_simple());

    // Click Topbar Redo -> reapplies Advanced layout!
    click(&mut st, &mut state, redo_r);
    assert!(st.ctx.settings.is_advanced());

    // Keyboard ⇧⌘Z -> reapplies Dark mode!
    draw(&mut st, &mut state, Input { shortcuts: vec![('z', true)], command: true, shift: true, time: 2.6, ..Default::default() });
    assert_eq!(st.ctx.settings.appearance, 2);

    // 4. View-level Undo & Redo (Architecture Designer adding a block, then undoing/redoing via Studio).
    st.go(Target { view: "Design".into(), ..Default::default() });
    draw(&mut st, &mut state, Input { time: 3.0, ..Default::default() });
    let blocks_before = st
        .view_data("Design")
        .at(&["design", "blocks"])
        .and_then(modeldive_core::Json::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    let _ = st.act("Design", "add", &obj! { "id" => "rmsnorm" });
    draw(&mut st, &mut state, Input { time: 3.1, ..Default::default() });
    let blocks_after = st
        .view_data("Design")
        .at(&["design", "blocks"])
        .and_then(modeldive_core::Json::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    assert_eq!(blocks_after, blocks_before + 1);
    assert!(st.can_undo());

    assert!(st.undo(), "Studio::undo must delegate to DesignView undo stack");
    let blocks_undone = st
        .view_data("Design")
        .at(&["design", "blocks"])
        .and_then(modeldive_core::Json::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    assert_eq!(blocks_undone, blocks_before);

    assert!(st.redo(), "Studio::redo must delegate to DesignView redo stack");
    let blocks_redone = st
        .view_data("Design")
        .at(&["design", "blocks"])
        .and_then(modeldive_core::Json::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    assert_eq!(blocks_redone, blocks_before + 1);

    // 5. Text-field safety: typing in Sidebar filter + pressing ⌘Z must NOT undo app layout/theme.
    let filter_r = find_btn(&state, "Filter views");
    click(&mut st, &mut state, filter_r);
    draw(&mut st, &mut state, Input { text: "math".into(), time: 3.5, ..Default::default() });
    assert!(state.focus_is_text, "Filter box must hold text focus");
    let app_before_text_undo = st.ctx.settings.appearance;
    draw(&mut st, &mut state, Input { shortcuts: vec![('z', false)], command: true, time: 3.7, ..Default::default() });
    assert_eq!(st.ctx.settings.appearance, app_before_text_undo, "⌘Z in focused text field must stay in text field");

    // 6. Open unified History popover from Topbar, switch across all 3 tabs cleanly, and close with Escape.
    click(&mut st, &mut state, hist_r);
    assert!(st.results.open && st.results.anchor_top && st.results.tab == HistoryTab::Visited);
    assert!(state.modal_active, "modal_active must be true while History popover is open");
    for tab in [HistoryTab::Visited, HistoryTab::Actions, HistoryTab::Results] {
        st.results.open_at(tab, true);
        draw(&mut st, &mut state, Input { time: 4.0, ..Default::default() });
        assert!(st.results.open);
    }
    draw(&mut st, &mut state, Input { keys: vec![Key::Escape], time: 4.1, ..Default::default() });
    assert!(!st.results.open, "Escape must close History popover");

    // 7. Persistence across restart: flush history.json, drop Studio, launch fresh Studio::new(None).
    st.flush_history_sync();
    let hist_file = dir.join("history.json");
    assert!(hist_file.is_file(), "history.json must be written to settings dir");
    let visited_before = st.history.visited().len();
    drop(st);

    let mut st2 = Studio::new(None);
    let mut state2 = UiState::default();
    draw(&mut st2, &mut state2, Input::default());
    assert!(st2.history.can_back(), "Back history must survive app restart");
    assert!(st2.history.visited().len() == visited_before, "Visited history count must survive app restart");
    assert!(st2.can_undo(), "Persisted app Undo stack must survive app restart");
    assert!(!st2.history.activity().is_empty(), "Saved activity log must survive app restart");

    // Calling Back right after restart actually navigates to the last saved view!
    assert!(st2.back());
    assert!(!st2.is_welcome());

    // Calling Clear clears persisted history cleanly.
    st2.clear_navigation_history();
    st2.clear_action_history();
    assert!(!st2.history.can_back());
    assert!(st2.history.visited().is_empty());
    assert!(!st2.can_undo());
}
