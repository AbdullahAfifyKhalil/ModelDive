//! Automated 96-view multi-resolution geometric layout & collision audit.
//!
//! Draws EVERY view in `Studio` (both without a model and with `tiny_lm` loaded) across:
//! - Minimum window (`680×500`), including Welcome, Settings, About, and Ask AI slide-over drawer
//! - Compact laptop (`900×600`)
//! - Medium window with Assistant panel open (`1100×720`)
//! - Standard desktop (`1280×820`) in Light, Dark, and RTL Arabic (`ar`)
//!
//! Verifies:
//! 1. Zero panics across every view × viewport × theme × language combination.
//! 2. Zero NaN / non-finite widget rects.
//! 3. Zero horizontal overflow past window bounds on interactive top-level / content controls.
//! 4. Zero pairwise interactive sibling overlaps inside the content area.

use std::time::{Duration, Instant};

use modeldive_studio::Studio;
use modeldive_ui::a11y::{Node, Role};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Input, UiState};

fn init_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-layout-audit-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
        // No looking for assistant tools on this computer: the picture stays the same everywhere.
        std::env::set_var("MODELDIVE_CLI_DIRS", "/nonexistent");
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
        std::env::set_var("MODELDIVE_TUTORIAL_SKETCH", "1");
    });
}

fn is_interactive(role: Role) -> bool {
    matches!(
        role,
        Role::Button | Role::TextField | Role::CheckBox | Role::PopUpButton | Role::Slider | Role::Tab
    )
}

fn intersection(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.right().min(b.right());
    let y1 = a.bottom().min(b.bottom());
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

fn check_frame(label: &str, w: f32, h: f32, tree: &[Node], issues: &mut Vec<String>) {
    let mut visible: Vec<&Node> = Vec::new();
    for n in tree {
        let r = n.rect;
        if !(r.x.is_finite() && r.y.is_finite() && r.w.is_finite() && r.h.is_finite()) {
            issues.push(format!("{label}: non-finite rect on {:?} ({:?}): {r:?}", n.role, n.label));
            continue;
        }
        // Scrolled wholly out of its list: nothing of it is drawn. (A control partly in sight has
        // its rect cut to the part that shows, and is checked.)
        if n.hidden {
            continue;
        }
        if !is_interactive(n.role) || r.w < 2.0 || r.h < 2.0 {
            continue;
        }
        // Only check interactive nodes actually inside the main content area (excluding topbar/sidebar/statusbar
        // and off-screen scrolled rows).
        if r.y >= 46.0 && r.bottom() <= h - 24.0 && r.x >= 0.0 && r.x < w {
            if r.right() > w + 3.0 {
                issues.push(format!("{label}: right overflow on {:?} {:?}: right={:.1} > w={:.1} ({r:?})", n.role, n.label, r.right(), w));
            }
            visible.push(n);
        }
    }
    // Check pairwise overlaps among distinct interactive controls inside the content/assistant panes.
    for i in 0..visible.len() {
        for j in (i + 1)..visible.len() {
            let a = visible[i];
            let b = visible[j];
            if a.id == b.id || a.parent == Some(b.id) || b.parent == Some(a.id) {
                continue;
            }
            // Ignore sidebar items (left < 224 in LTR, or right > w - 224 in RTL) since off-screen scrolled
            // sidebar rows can retain their unclipped rects in a11y_tree.
            let in_sidebar = |r: Rect| r.right() <= 226.0 || r.x >= w - 226.0;
            if in_sidebar(a.rect) && in_sidebar(b.rect) {
                continue;
            }
            let inter = intersection(a.rect, b.rect);
            if inter.w > 6.0 && inter.h > 6.0 {
                let min_area = (a.rect.w * a.rect.h).min(b.rect.w * b.rect.h).max(1.0);
                if (inter.w * inter.h) / min_area > 0.20 {
                    issues.push(format!(
                        "{label}: overlap ({:.0}x{:.0}) between {:?} {:?} ({:.0},{:.0},{:.0}x{:.0}) and {:?} {:?} ({:.0},{:.0},{:.0}x{:.0})",
                        inter.w, inter.h,
                        a.role, a.label, a.rect.x, a.rect.y, a.rect.w, a.rect.h,
                        b.role, b.label, b.rect.x, b.rect.y, b.rect.w, b.rect.h
                    ));
                }
            }
        }
    }
}

/// The language is one for the whole program: the tests that change it take turns.
static LANGUAGE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Words are longer in some languages than in English: every page is drawn in every complete
/// language, and nothing may leave the window or lie on its neighbour.
#[test]
fn every_page_fits_in_every_language() {
    init_env();
    let _turn = LANGUAGE.lock().unwrap_or_else(|e| e.into_inner());
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = Studio::new(Some(model.into()));
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut st, 1280.0, 820.0, 1.0, false, &[]);
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(st.has_model(), "tiny_lm fixture must open");
    let (names, mut state, mut issues) = (st.view_names(), UiState::default(), Vec::new());
    let codes: Vec<&str> = modeldive_studio::lang::languages().iter().filter(|l| l.complete).map(|l| l.code).collect();
    assert!(codes.len() >= 25, "{codes:?}");
    modeldive_ui::audit::start();
    for code in codes {
        modeldive_studio::lang::set(code);
        for n in &names {
            st.select(n);
            let _ = modeldive_ui::render_offscreen_with(&mut st, 1100.0, 720.0, 1.0, false, &[Input::default()], &mut state);
            check_frame(&format!("{code}/{n}"), 1100.0, 720.0, &state.a11y_tree, &mut issues);
            // Whether words fit is a matter of the font. Only the Mac's own fonts are the ones people
            // see; the stand-in font of a machine without a screen is wider and does not scale.
            let cut = modeldive_ui::audit::take_cut();
            if cfg!(target_os = "macos") {
                issues.extend(cut.into_iter().map(|b| format!("{code}/{n}: the words of the button {b:?} are cut")));
            }
        }
    }
    modeldive_ui::audit::stop();
    modeldive_studio::lang::set("en");
    assert!(issues.is_empty(), "{} places do not fit:\n{}", issues.len(), issues.join("\n"));
}

#[test]
fn audit_all_views_multi_resolution_and_rtl() {
    init_env();
    let _turn = LANGUAGE.lock().unwrap_or_else(|e| e.into_inner());
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = Studio::new(Some(model.into()));
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut st, 1280.0, 820.0, 1.0, false, &[]);
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(st.has_model(), "tiny_lm fixture must open");

    let names = st.view_names();
    assert!(names.len() >= 80, "expected >= 80 views, got {}", names.len());

    let mut issues = Vec::new();
    let mut state = UiState::default();

    // Pass 1: Standard desktop (1280x820 Light) across all views.
    for n in &names {
        st.select(n);
        let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
        check_frame(&format!("1280x820-light/{n}"), 1280.0, 820.0, &state.a11y_tree, &mut issues);
    }

    // Pass 2: Compact laptop (900x600 Dark) across all views (no panics, check overlaps).
    st.force_theme(Some(true));
    for n in &names {
        st.select(n);
        let _ = modeldive_ui::render_offscreen_with(&mut st, 900.0, 600.0, 1.0, true, &[Input::default()], &mut state);
        check_frame(&format!("900x600-dark/{n}"), 900.0, 600.0, &state.a11y_tree, &mut issues);
    }
    st.force_theme(None);

    // Pass 3: Narrow content area with Assistant panel open (1100x720) on core views.
    let toggle_ai = Input { command: true, text: "j".into(), ..Input::default() };
    let _ = modeldive_ui::render_offscreen_with(&mut st, 1100.0, 720.0, 1.0, false, &[toggle_ai], &mut state);
    for n in ["Overview", "Live", "Chat", "Attention", "Tensors", "Settings", "About", "Plugins", "Script console", "Benchmark", "Evaluate", "Datasets", "Bio"] {
        if names.contains(&n) {
            st.select(n);
            let _ = modeldive_ui::render_offscreen_with(&mut st, 1100.0, 720.0, 1.0, false, &[Input::default()], &mut state);
            check_frame(&format!("1100x720-ai/{n}"), 1100.0, 720.0, &state.a11y_tree, &mut issues);
        }
    }
    // Close assistant panel.
    let toggle_ai2 = Input { command: true, text: "j".into(), ..Input::default() };
    let _ = modeldive_ui::render_offscreen_with(&mut st, 1100.0, 720.0, 1.0, false, &[toggle_ai2], &mut state);

    // Pass 4: RTL Arabic across key views (verify zero panics and valid finite layout).
    modeldive_studio::lang::set("ar");
    for n in ["Overview", "Live", "Chat", "Attention", "Settings", "About", "Datasets", "Plugins"] {
        if names.contains(&n) {
            st.select(n);
            let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
            check_frame(&format!("1280x820-ar/{n}"), 1280.0, 820.0, &state.a11y_tree, &mut issues);
        }
    }
    modeldive_studio::lang::set("en");

    // Pass 5: Without a model open (Welcome + standalone views at 900x600 & 1280x820).
    let mut empty_st = Studio::new(None);
    let mut empty_state = UiState::default();
    let _ = modeldive_ui::render_offscreen_with(&mut empty_st, 900.0, 600.0, 1.0, false, &[Input::default()], &mut empty_state);
    check_frame("900x600-welcome", 900.0, 600.0, &empty_state.a11y_tree, &mut issues);
    let _ = modeldive_ui::render_offscreen_with(&mut empty_st, 1280.0, 820.0, 1.0, true, &[Input::default()], &mut empty_state);
    check_frame("1280x820-welcome-dark", 1280.0, 820.0, &empty_state.a11y_tree, &mut issues);

    // Pass 6: Minimum window size (680x500) across Welcome, core views, Settings, About, and
    // Ask AI slide-over drawer.
    let _ = modeldive_ui::render_offscreen_with(&mut empty_st, 680.0, 500.0, 1.0, false, &[Input::default()], &mut empty_state);
    check_frame("680x500-welcome", 680.0, 500.0, &empty_state.a11y_tree, &mut issues);
    for n in ["Overview", "Live", "Chat", "Attention", "Tensors", "Settings", "About", "Plugins", "Datasets"] {
        if names.contains(&n) {
            st.select(n);
            let _ = modeldive_ui::render_offscreen_with(&mut st, 680.0, 500.0, 1.0, false, &[Input::default()], &mut state);
            check_frame(&format!("680x500-light/{n}"), 680.0, 500.0, &state.a11y_tree, &mut issues);
        }
    }
    let open_ai_680 = Input { command: true, shortcuts: vec![('j', false)], ..Input::default() };
    let _ = modeldive_ui::render_offscreen_with(&mut st, 680.0, 500.0, 1.0, false, &[open_ai_680], &mut state);
    st.select("Overview");
    let _ = modeldive_ui::render_offscreen_with(&mut st, 680.0, 500.0, 1.0, false, &[Input::default()], &mut state);
    check_frame("680x500-ai-drawer/Overview", 680.0, 500.0, &state.a11y_tree, &mut issues);
    let close_ai_680 = Input { command: true, shortcuts: vec![('j', false)], ..Input::default() };
    let _ = modeldive_ui::render_offscreen_with(&mut st, 680.0, 500.0, 1.0, false, &[close_ai_680], &mut state);

    // Pass 7: Advanced mode across Welcome & key layout-adaptive views at 1280x820 and 680x500.
    empty_st.set_advanced_layout(true);
    let _ = modeldive_ui::render_offscreen_with(&mut empty_st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut empty_state);
    check_frame("1280x820-adv-welcome", 1280.0, 820.0, &empty_state.a11y_tree, &mut issues);
    let _ = modeldive_ui::render_offscreen_with(&mut empty_st, 680.0, 500.0, 1.0, false, &[Input::default()], &mut empty_state);
    check_frame("680x500-adv-welcome", 680.0, 500.0, &empty_state.a11y_tree, &mut issues);
    st.set_advanced_layout(true);
    for n in ["Overview", "Live", "Chat", "Math", "Algorithms", "Tutorial", "Explain this screen", "Settings", "About"] {
        if names.contains(&n) {
            st.select(n);
            let _ = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state);
            check_frame(&format!("1280x820-adv/{n}"), 1280.0, 820.0, &state.a11y_tree, &mut issues);
            let _ = modeldive_ui::render_offscreen_with(&mut st, 680.0, 500.0, 1.0, false, &[Input::default()], &mut state);
            check_frame(&format!("680x500-adv/{n}"), 680.0, 500.0, &state.a11y_tree, &mut issues);
        }
    }

    if !issues.is_empty() {
        eprintln!("LAYOUT AUDIT FINDINGS ({}):\n{}", issues.len(), issues.join("\n"));
    }
    assert!(issues.is_empty(), "Found {} layout collisions/overflows:\n{}", issues.len(), issues.iter().take(40).cloned().collect::<Vec<_>>().join("\n"));
}
