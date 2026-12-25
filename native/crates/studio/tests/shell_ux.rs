//! End-to-end UX verification for the launch shell, sidebar hierarchy, pinned footer
//! (Settings & About), standalone views, model-only empty states, Hub/Kaggle overlays,
//! and file-picker routing (`wants_path` / `path_chosen`).

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use modeldive_studio::components::header;
use modeldive_studio::Studio;
use modeldive_ui::a11y::{Node, Role};
use modeldive_ui::canvas::{Canvas, Rect};
use modeldive_ui::{png, Input, UiState};

fn init_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-shell-ux-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
        // This test is about the shell at its full width; the panel has its own tests.
        std::env::set_var("MODELDIVE_ASSISTANT", "0");
        std::env::set_var("MODELDIVE_TUTORIAL_SKETCH", "1");
    });
}

fn draw(st: &mut Studio, state: &mut UiState, dark: bool, input: Input) -> Canvas {
    modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 1.0, dark, &[input], state).0
}

fn click_rect(st: &mut Studio, state: &mut UiState, r: Rect) -> Canvas {
    let cx = r.x + r.w / 2.0;
    let cy = r.y + r.h / 2.0;
    let press = Input { mouse: (cx, cy), pressed: true, down: true, ..Input::default() };
    let release = Input { mouse: (cx, cy), released: true, down: false, ..Input::default() };
    let _ = modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 1.0, false, &[press, release], state);
    draw(st, state, false, Input::default())
}

fn find_node<'a>(tree: &'a [Node], label: &str) -> Option<&'a Node> {
    tree.iter().find(|n| n.label == label)
}

fn find_node_prefix<'a>(tree: &'a [Node], prefix: &str) -> Option<&'a Node> {
    tree.iter().find(|n| n.label.starts_with(prefix))
}

fn maybe_save_shot(name: &str, st: &mut Studio, dark: bool) {
    let Ok(dir) = std::env::var("MODELDIVE_UX_SHOTS_DIR") else { return };
    let _ = std::fs::create_dir_all(&dir);
    st.force_theme(Some(dark));
    let mut state = UiState::default();
    let c = modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 2.0, dark, &[Input::default()], &mut state).0;
    st.force_theme(None);
    let path = PathBuf::from(dir).join(format!("{name}.png"));
    let bytes = png::encode(&c.px, c.w, c.h);
    std::fs::write(&path, bytes).expect("write shot png");
}

#[test]
fn launch_shell_footer_overlays_and_all_views_without_model() {
    init_env();
    let mut st = Studio::new(None);
    let mut state = UiState::default();

    // 1. Launch lands on Welcome with Home active, Settings & About pinned in the footer,
    //    and zero dead buttons in the visible sidebar.
    let welcome_canvas = draw(&mut st, &mut state, false, Input::default());
    assert!(st.is_welcome(), "app must start on Welcome when no path is given");
    maybe_save_shot("01_launch_light", &mut st, false);
    maybe_save_shot("02_launch_dark", &mut st, true);

    // Settings and About must appear in the bottom sidebar footer, not duplicated in the scroll list.
    let settings_nodes: Vec<&Node> = state.a11y_tree.iter().filter(|n| n.label == "Settings").collect();
    let about_nodes: Vec<&Node> = state.a11y_tree.iter().filter(|n| n.label == "About").collect();
    assert_eq!(settings_nodes.len(), 1, "Settings should appear once (in footer), got {settings_nodes:?}");
    assert_eq!(about_nodes.len(), 1, "About should appear once (in footer), got {about_nodes:?}");
    let settings_rect = settings_nodes[0].rect;
    let about_rect = about_nodes[0].rect;
    assert!(settings_rect.x < 230.0 && settings_rect.y > 700.0, "Settings must be in sidebar footer, got {settings_rect:?}");
    assert!(about_rect.x < 230.0 && about_rect.y > 730.0, "About must be in sidebar footer, got {about_rect:?}");
    assert!(settings_rect.y < about_rect.y, "Settings sits above About in footer");

    // Home must be pinned at the top of the sidebar when no model is open, and must NOT scroll
    // when the sidebar list scrolls.
    let home_rect = find_node(&state.a11y_tree, "Home").expect("Home button in sidebar").rect;
    let inspect_before = find_node(&state.a11y_tree, "▾ Inspect").expect("Inspect header").rect;
    assert!(home_rect.x < 230.0 && home_rect.y < 160.0, "Home should be pinned near top of sidebar: {home_rect:?}");
    let _ = draw(&mut st, &mut state, false, Input { mouse: (110.0, 320.0), scroll: (0.0, -300.0), ..Input::default() });
    let _ = draw(&mut st, &mut state, false, Input::default());
    let home_after = find_node(&state.a11y_tree, "Home").expect("Home button after scroll").rect;
    let settings_after = find_node(&state.a11y_tree, "Settings").expect("Settings after scroll").rect;
    let about_after = find_node(&state.a11y_tree, "About").expect("About after scroll").rect;
    let inspect_after = find_node(&state.a11y_tree, "▾ Inspect").expect("Inspect header after scroll").rect;
    assert_eq!(home_after, home_rect, "Home must stay fixed and not scroll");
    assert_eq!(settings_after, settings_rect, "Settings must stay fixed and not scroll");
    assert_eq!(about_after, about_rect, "About must stay fixed and not scroll");
    assert!(inspect_after.y < inspect_before.y, "Sidebar list should scroll independently: before={inspect_before:?} after={inspect_after:?}");
    if let Ok(dir) = std::env::var("MODELDIVE_UX_SHOTS_DIR") {
        let _ = std::fs::create_dir_all(&dir);
        let c = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 2.0, false, &[Input::default()], &mut state).0;
        let bytes = png::encode(&c.px, c.w, c.h);
        std::fs::write(PathBuf::from(dir).join("01b_launch_scrolled.png"), bytes).expect("write scrolled shot");
    }
    // Scroll back to top before clicking Inspect below.
    let _ = draw(&mut st, &mut state, false, Input { mouse: (110.0, 320.0), scroll: (0.0, 600.0), ..Input::default() });
    let _ = draw(&mut st, &mut state, false, Input::default());

    // Click Settings in the footer -> must actually open Settings (not stay on Welcome).
    let settings_canvas = click_rect(&mut st, &mut state, settings_rect);
    assert!(!st.is_welcome(), "clicking Settings must leave Welcome");
    assert_eq!(st.current(), "Settings");
    assert_ne!(settings_canvas.px, welcome_canvas.px, "Settings must render distinct content from Welcome");
    maybe_save_shot("03_settings_light", &mut st, false);

    // Click About in the footer -> must actually open About.
    let about_rect = find_node(&state.a11y_tree, "About").expect("About in footer").rect;
    let about_canvas = click_rect(&mut st, &mut state, about_rect);
    assert!(!st.is_welcome());
    assert_eq!(st.current(), "About");
    assert_ne!(about_canvas.px, welcome_canvas.px);
    maybe_save_shot("04_about_light", &mut st, false);

    // Click Home -> returns cleanly to Welcome.
    let home_rect = find_node(&state.a11y_tree, "Home").expect("Home button").rect;
    let _ = click_rect(&mut st, &mut state, home_rect);
    assert!(st.is_welcome(), "clicking Home must return to Welcome");

    // 2. Hub & Kaggle overlays must close when clicking any sidebar or footer button.
    let hf_rect = find_node(&state.a11y_tree, "Open from Hugging Face…").expect("HF button on Welcome").rect;
    let _ = click_rect(&mut st, &mut state, hf_rect);
    assert!(st.hub.open, "HF overlay should open");
    assert!(!st.kaggle.open);
    // Clicking Settings in footer closes Hub overlay and shows Settings!
    let settings_rect = find_node(&state.a11y_tree, "Settings").expect("Settings").rect;
    let _ = click_rect(&mut st, &mut state, settings_rect);
    assert!(!st.hub.open, "clicking footer Settings must close Hub overlay");
    assert_eq!(st.current(), "Settings");

    // Return Home, open Kaggle overlay, then click Home -> must close Kaggle overlay!
    let home_rect = find_node(&state.a11y_tree, "Home").expect("Home").rect;
    let _ = click_rect(&mut st, &mut state, home_rect);
    let kg_rect = find_node(&state.a11y_tree, "Open from Kaggle…").expect("Kaggle button on Welcome").rect;
    let _ = click_rect(&mut st, &mut state, kg_rect);
    assert!(st.kaggle.open, "Kaggle overlay should open");
    assert!(!st.hub.open);
    let home_rect = find_node(&state.a11y_tree, "Home").expect("Home").rect;
    let _ = click_rect(&mut st, &mut state, home_rect);
    assert!(!st.kaggle.open, "clicking Home must close Kaggle overlay");
    assert!(st.is_welcome());

    // 3. Section folding + expanding "Model tools" in the sidebar reveals model-only views and
    //    clicking one opens the per-view "Open a model to use <View>" screen (never stuck on Welcome).
    // Fold the Inspect section and verify Architecture map hides, then unfold it back.
    let inspect_head = find_node(&state.a11y_tree, "▾ Inspect").expect("Inspect section header").rect;
    let _ = click_rect(&mut st, &mut state, inspect_head);
    assert!(find_node(&state.a11y_tree, "▸ Inspect").is_some(), "Inspect section should fold on click");
    assert!(find_node(&state.a11y_tree, "Architecture Map").is_none(), "Architecture Map should hide while Inspect is folded");
    let inspect_closed = find_node(&state.a11y_tree, "▸ Inspect").expect("folded Inspect header").rect;
    let _ = click_rect(&mut st, &mut state, inspect_closed);
    assert!(find_node(&state.a11y_tree, "▾ Inspect").is_some(), "Inspect section should unfold on second click");
    assert!(find_node(&state.a11y_tree, "Architecture Map").is_some(), "Architecture Map should reappear");

    // Collapsed Model tools disclosure is present in the sidebar a11y tree.
    let mt_node = find_node_prefix(&state.a11y_tree, "▸ Model tools").expect("collapsed Model tools disclosure");
    assert_eq!(mt_node.role, Role::Button);
    // Select a model-only view and check its actionable empty state.
    st.select("Attention");
    let att_canvas = draw(&mut st, &mut state, false, Input::default());
    assert!(!st.is_welcome());
    assert_eq!(st.current(), "Attention");
    assert!(header::ask_drawn(), "model-needed screen must still show Ask AI");
    assert_ne!(att_canvas.px, welcome_canvas.px, "Attention without model must draw its own prompt, not Welcome");
    assert!(find_node(&state.a11y_tree, "Open a model…").is_some(), "model-needed card must offer Open a model…");
    assert!(find_node(&state.a11y_tree, "Open from Hugging Face…").is_some(), "model-needed card must offer Hugging Face…");
    assert!(find_node(&state.a11y_tree, "Open from Kaggle…").is_some(), "model-needed card must offer Kaggle…");
    assert!(find_node(&state.a11y_tree, "Model Zoo").is_some(), "model-needed card must offer Model Zoo");
    maybe_save_shot("05_model_needed_attention", &mut st, false);

    // 4. Exhaustive check of ALL 92 views without a model loaded (in both light & dark):
    //    - Every standalone view opens cleanly, renders non-Welcome pixels, and draws Ask AI.
    //    - Every model-only view opens its dedicated model-needed card cleanly and draws Ask AI.
    let standalone: HashSet<&'static str> = st.standalone_view_names().into_iter().collect();
    assert!(standalone.len() >= 28, "expected >=28 standalone views, got {}", standalone.len());
    let all_names = st.view_names();
    assert_eq!(all_names.len(), 92, "expected 92 views");

    for dark in [false, true] {
        st.force_theme(Some(dark));
        for &name in &all_names {
            st.select(name);
            let mut s = UiState::default();
            let c = draw(&mut st, &mut s, dark, Input::default());
            assert!(!st.is_welcome(), "{name} must not fall back to Welcome");
            assert!(header::ask_drawn(), "{name} (dark={dark}, no model) missing Ask AI entry");
            if !dark {
                assert_ne!(c.px, welcome_canvas.px, "{name} drew identical pixels to Welcome!");
            }
            if !standalone.contains(name) {
                assert!(
                    find_node(&s.a11y_tree, "Open a model…").is_some(),
                    "model-only view {name} must render actionable Open a model… prompt"
                );
            }
        }
    }
    st.force_theme(None);

    // Capture screenshots of key standalone views with Demo/Example badges for visual review.
    st.select("Architecture map");
    maybe_save_shot("06_archmap_example", &mut st, false);
    st.select("Bioinformatics");
    maybe_save_shot("07_bio_files", &mut st, false);
    let _ = st.act("Bioinformatics", "tab", &modeldive_core::obj! { "tab" => "alignment" });
    maybe_save_shot("08_bio_alignment_example", &mut st, false);
    let _ = st.act("Bioinformatics", "tab", &modeldive_core::obj! { "tab" => "genome" });
    maybe_save_shot("09_bio_genome_demo", &mut st, false);
    if std::env::var_os("MODELDIVE_UX_ALL_SHOTS").is_some() {
        for view in [
            "Serve", "Headset", "Models", "Hardware", "Calibration", "Failures",
            "Paper mode", "Agent lab", "Datasets", "Datasets 3-D", "Data prep",
            "Convert", "Design", "Canvas", "Franken-model", "Train",
            "Time machine", "Training runs", "Algorithms", "Watch mode",
            "Upstream", "Recordings", "Script console", "Plugins",
            "Annotations", "Model zoo",
        ] {
            st.select(view);
            let slug = view.to_lowercase().replace([' ', '-'], "_");
            maybe_save_shot(&format!("view_{slug}"), &mut st, false);
        }
    }
}

#[test]
fn file_pickers_route_to_views_not_model_opener() {
    init_env();
    let tmp = std::env::temp_dir().join(format!("modeldive-picker-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    // 1. Bioinformatics -> "Open a file…" must set wants_path and consume the dropped FASTA file
    //    without triggering ctx.opening (which would try to open the FASTA as an AI model).
    let fasta = tmp.join("sample.fa");
    std::fs::write(&fasta, ">seq1\nGATTACAGATTACA\n").unwrap();
    let mut st = Studio::new(None);
    let mut state = UiState::default();
    st.select("Bioinformatics");
    let _ = draw(&mut st, &mut state, false, Input::default());
    let open_btn = find_node(&state.a11y_tree, "Open a file…").expect("Open a file… button in Bio").rect;
    // Simulate click (on macOS request_open is a no-op offscreen / without NSApp, or sets choosing).
    // Note: in offscreen test without an active macOS NSApplication event loop, we must verify
    // clicking does not panic and sets choosing=true so the next frame's dropped path routes to Bio.
    let press = Input { mouse: (open_btn.x + open_btn.w / 2.0, open_btn.y + open_btn.h / 2.0), pressed: true, down: true, ..Input::default() };
    let _ = draw(&mut st, &mut state, false, press);
    let drop_in = Input { dropped: vec![fasta.display().to_string()], ..Input::default() };
    let _ = draw(&mut st, &mut state, false, drop_in);
    assert!(st.ctx.opening.is_none(), "Bio file picker must NOT feed FASTA into model opener!");
    let bio_data = st.view_data("Bioinformatics");
    assert_eq!(bio_data.get("path").and_then(modeldive_core::Json::as_str), Some(fasta.to_string_lossy().as_ref()), "Bio should have opened the chosen FASTA: {}", bio_data.to_compact());

    // 2. Calibration -> "Choose…" must set wants_path and consume the dropped CSV without opening as model.
    let csv = tmp.join("preds.csv");
    std::fs::write(&csv, "label,p\n1,0.9\n0,0.1\n1,0.8\n0,0.2\n").unwrap();
    st.select("Calibration");
    let _ = draw(&mut st, &mut state, false, Input::default());
    let choose_btn = find_node(&state.a11y_tree, "Choose…").expect("Choose… button in Calibration").rect;
    let press = Input { mouse: (choose_btn.x + choose_btn.w / 2.0, choose_btn.y + choose_btn.h / 2.0), pressed: true, down: true, ..Input::default() };
    let _ = draw(&mut st, &mut state, false, press);
    let drop_in = Input { dropped: vec![csv.display().to_string()], ..Input::default() };
    let _ = draw(&mut st, &mut state, false, drop_in);
    assert!(st.ctx.opening.is_none(), "Calibration file picker must NOT feed CSV into model opener!");
    let cal_data = st.view_data("Calibration");
    assert_eq!(cal_data.get("file").and_then(modeldive_core::Json::as_str), Some(csv.to_string_lossy().as_ref()), "Calibration should have received chosen file: {}", cal_data.to_compact());

    // 3. Eval -> "Choose…" with a model loaded must set wants_path and route the JSONL to Eval
    //    instead of trying to open it as a model.
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut stm = Studio::new(Some(model.into()));
    let mut statem = UiState::default();
    let started = Instant::now();
    while !stm.has_model() && started.elapsed() < Duration::from_secs(60) {
        let _ = draw(&mut stm, &mut statem, false, Input::default());
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(stm.has_model());
    let eval_file = tmp.join("eval.jsonl");
    std::fs::write(&eval_file, "{\"text\":\"hello world\"}\n").unwrap();
    stm.select("Eval");
    let _ = draw(&mut stm, &mut statem, false, Input::default());
    let eval_choose = find_node(&statem.a11y_tree, "Choose…").expect("Choose… button in Eval").rect;
    let press = Input { mouse: (eval_choose.x + eval_choose.w / 2.0, eval_choose.y + eval_choose.h / 2.0), pressed: true, down: true, ..Input::default() };
    let _ = draw(&mut stm, &mut statem, false, press);
    let drop_in = Input { dropped: vec![eval_file.display().to_string()], ..Input::default() };
    let _ = draw(&mut stm, &mut statem, false, drop_in);
    assert!(stm.ctx.opening.is_none(), "Eval file picker must NOT feed JSONL into model opener!");
    let eval_data = stm.view_data("Eval");
    assert_eq!(eval_data.get("file").and_then(modeldive_core::Json::as_str), Some(eval_file.to_string_lossy().as_ref()), "Eval should have received chosen file: {}", eval_data.to_compact());
}

#[test]
fn loaded_model_keeps_footer_and_closes_back_to_welcome() {
    init_env();
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = Studio::new(Some(model.into()));
    let mut state = UiState::default();
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        let _ = draw(&mut st, &mut state, false, Input::default());
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(st.has_model(), "tiny_lm should open");
    assert!(!st.is_welcome());
    assert_eq!(st.current(), "Overview");
    let _ = draw(&mut st, &mut state, false, Input::default());
    maybe_save_shot("10_loaded_model_overview", &mut st, false);
    maybe_save_shot("11_loaded_model_dark", &mut st, true);

    // Settings and About remain pinned in the sidebar footer with a model open.
    let settings = find_node(&state.a11y_tree, "Settings").expect("Settings in footer");
    let about = find_node(&state.a11y_tree, "About").expect("About in footer");
    assert!(settings.rect.y > 700.0 && about.rect.y > settings.rect.y);
    assert!(find_node(&state.a11y_tree, "Home").is_none(), "Home row only appears when no model is open");

    // Closing the model returns cleanly to Welcome.
    st.close_model();
    let _ = draw(&mut st, &mut state, false, Input::default());
    assert!(st.is_welcome(), "close_model() should return to Welcome");
}
