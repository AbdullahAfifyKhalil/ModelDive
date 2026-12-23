//! End-to-end verification for:
//! 1. Cross-OS App Tour click-open reliability & `modal_active` (Wayland CSD guard).
//! 2. Personalised 3-step Onboarding pipeline (Experience × Goal tuning & JSON persistence).
//! 3. App-wide Simple (default) vs Advanced layout switcher across Topbar, Sidebar, Welcome, and views.
//! 4. Beginner ML & AI features (standalone Tutorial + visual Glossary, Learning Path progress, beginner guides).

use modeldive_studio::components::learn;
use modeldive_studio::settings::{Customization, Experience, Settings, UserGoal, WorkspaceModule, START_VIEWS};
use modeldive_studio::Studio;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Input, Key, UiState};

fn init_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("modeldive-onboarding-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
        std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    });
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

#[test]
fn defaults_to_simple_and_topbar_switches_whole_app() {
    init_env();
    let mut st = Studio::new(None);
    let mut state = UiState::default();
    assert!(st.ctx.settings.is_simple(), "App must default to Simple layout");
    assert!(!st.ctx.settings.is_advanced());

    draw(&mut st, &mut state, Input::default());
    // In Simple mode, Welcome shows the beginner Learning Path and topbar has Simple | Advanced switcher.
    assert!(
        state.a11y_tree.iter().any(|n| n.label == "Meet a Neural Network"),
        "Beginner Learning Path must appear on Welcome in Simple mode"
    );
    let adv_btn = state
        .a11y_tree
        .iter()
        .find(|n| n.label == "Advanced")
        .expect("Topbar must expose 1-click Advanced toggle")
        .rect;
    // Topbar hides Import/Export buttons in Simple mode to stay calm.
    assert!(
        !state.a11y_tree.iter().any(|n| n.label.starts_with("Export report")),
        "Simple topbar must stay calm without Export chrome"
    );

    // Click Advanced -> switches whole app immediately.
    click(&mut st, &mut state, adv_btn);
    assert!(st.ctx.settings.is_advanced(), "Clicking Advanced must switch app-wide layout");
    assert!(
        state.a11y_tree.iter().any(|n| n.label.starts_with("Export report")),
        "Advanced topbar exposes Export button"
    );
    assert!(
        state.a11y_tree.iter().any(|n| n.label == "Inside"),
        "Advanced sidebar shows All · Inside · Bio focus tabs"
    );

    // Click Simple -> switches back to calm Simple layout cleanly.
    let simple_btn = state
        .a11y_tree
        .iter()
        .find(|n| n.label == "Simple")
        .expect("Topbar must expose 1-click Simple toggle")
        .rect;
    click(&mut st, &mut state, simple_btn);
    assert!(st.ctx.settings.is_simple(), "Clicking Simple returns to calm layout");
}

#[test]
fn onboarding_pipeline_tunes_all_profiles_and_persists_json() {
    let mut s = Settings::default();
    assert!(s.is_simple());
    assert!(!s.onboarding_done);
    assert!(s.learning_hints);

    // Beginner + LearnAi -> Simple, hints ON, calm 4 tok/s pace.
    s.apply_onboarding(Experience::Beginner, UserGoal::LearnAi, false);
    assert!(s.is_simple());
    assert!(s.onboarding_done);
    assert!(s.learning_hints);
    assert_eq!(s.live_pace, 3);
    assert!(s.mark_lesson_done("meet_model"));
    assert!(!s.mark_lesson_done("meet_model"), "duplicate lesson mark is idempotent");

    let roundtrip = Settings::from_json(s.to_json());
    assert_eq!(roundtrip.experience, Experience::Beginner);
    assert_eq!(roundtrip.goal, UserGoal::LearnAi);
    assert!(roundtrip.onboarding_done);
    assert!(roundtrip.learning_hints);
    assert!(roundtrip.is_simple());
    assert!(roundtrip.lesson_done("meet_model"));

    // Researcher + InspectDebug -> Advanced, hints OFF, full native speed.
    s.apply_onboarding(Experience::Researcher, UserGoal::InspectDebug, true);
    assert!(s.is_advanced());
    assert!(!s.learning_hints);
    assert_eq!(s.live_pace, 0);
    let roundtrip2 = Settings::from_json(s.to_json());
    assert_eq!(roundtrip2.experience, Experience::Researcher);
    assert_eq!(roundtrip2.goal, UserGoal::InspectDebug);
    assert!(roundtrip2.is_advanced());
    assert!(!roundtrip2.learning_hints);

    // Legacy settings migration: old settings with tour_seen=true and no onboarding_done key -> treated as onboarded.
    let legacy = modeldive_core::obj! { "tour_seen" => true };
    let migrated = Settings::from_json(legacy);
    assert!(migrated.onboarding_done, "Existing users who finished tour must not be interrupted");

    // Full customisation onboarding round-trip (modules, theme, pace, assistant, start view).
    s.apply_customization(Customization {
        experience: Experience::Builder,
        goal: UserGoal::RunChat,
        workspace_modules: vec![WorkspaceModule::Run, WorkspaceModule::Build],
        appearance: 2,
        language: "en".into(),
        advanced_controls: false,
        learning_hints: false,
        live_pace: 2,
        assistant_open: true,
        start_view: "Chat".into(),
    });
    assert!(s.has_module(WorkspaceModule::Run));
    assert!(s.has_module(WorkspaceModule::Build));
    assert!(!s.has_module(WorkspaceModule::Bio));
    assert!(!s.has_module(WorkspaceModule::Learn));
    assert_eq!(s.effective_start_view(), "Chat");
    // Toggling off the second-to-last module works, but the final active module cannot be removed.
    s.toggle_module(WorkspaceModule::Build);
    assert_eq!(s.active_modules(), vec![WorkspaceModule::Run]);
    s.toggle_module(WorkspaceModule::Run);
    assert_eq!(s.active_modules(), vec![WorkspaceModule::Run], "At least one workspace module must stay enabled");

    let rt_custom = Settings::from_json(s.to_json());
    assert_eq!(rt_custom.workspace_modules, vec![WorkspaceModule::Run]);
    assert_eq!(rt_custom.appearance, 2);
    assert_eq!(rt_custom.live_pace, 2);
    assert!(rt_custom.assistant_open);
    assert_eq!(rt_custom.start_view, "Chat");
}

#[test]
fn custom_modules_reshape_simple_sidebar_and_skip_rolls_back_live_preview() {
    init_env();
    let mut st = Studio::new(None);
    let mut state = UiState::default();

    // 1. Apply Bio + Learn customisation -> Bioinformatics appears in Simple sidebar, while Quantise & Convert stays hidden.
    st.ctx.settings.apply_customization(Customization {
        experience: Experience::Learner,
        goal: UserGoal::BioScience,
        workspace_modules: vec![WorkspaceModule::Bio, WorkspaceModule::Learn],
        appearance: 0,
        language: String::new(),
        advanced_controls: false,
        learning_hints: true,
        live_pace: 2,
        assistant_open: false,
        start_view: "Bioinformatics".into(),
    });
    draw(&mut st, &mut state, Input::default());
    assert!(state.a11y_tree.iter().any(|n| n.label == "Bioinformatics"), "Enabled Bio module must show Bioinformatics");
    assert!(state.a11y_tree.iter().any(|n| n.label == "Interactive Tutorial"), "Enabled Learn module must show Tutorial");
    assert!(!state.a11y_tree.iter().any(|n| n.label == "Quantise & Convert"), "Disabled Build module must stay hidden in Simple sidebar");

    // 2. Open onboarding, mutate live preview settings, then press Escape -> original settings restored cleanly!
    st.open_onboarding();
    st.onboarding.go_step(2);
    st.onboarding.appearance = 2;
    st.onboarding.advanced = true;
    st.onboarding.toggle_module(WorkspaceModule::Build);
    draw(&mut st, &mut state, Input { time: 1.0, ..Default::default() });
    assert_eq!(st.ctx.settings.appearance, 2, "Live preview should update appearance while modal is open");
    assert!(st.ctx.settings.advanced_controls, "Live preview should update layout while modal is open");

    draw(&mut st, &mut state, Input { keys: vec![Key::Escape], time: 2.0, ..Default::default() });
    assert!(!st.onboarding.open);
    assert_eq!(st.ctx.settings.appearance, 0, "Skipping onboarding must roll back live-previewed appearance");
    assert!(!st.ctx.settings.advanced_controls, "Skipping onboarding must roll back live-previewed layout");
    assert!(!st.ctx.settings.has_module(WorkspaceModule::Build), "Skipping onboarding must roll back live-previewed modules");
}

#[test]
fn tutorial_and_explain_work_without_model_and_track_learning_path() {
    init_env();
    let mut st = Studio::new(None);
    let mut state = UiState::default();

    // Open Tutorial directly with zero model loaded -> renders full Course & Glossary, marks lesson done!
    st.select("Tutorial");
    let c_course = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state).0;
    assert_eq!(st.current(), "Tutorial");
    assert!(st.ctx.settings.lesson_done("course_algos"), "Visiting standalone Tutorial marks course_algos milestone done");
    assert!(learn::completed_count(&st.ctx.settings) >= 1);
    assert!(
        state.a11y_tree.iter().all(|n| n.label != "Open a model…"),
        "Standalone Tutorial must never show a model-required wall"
    );

    // Switch Tutorial to Glossary without a model -> renders distinct visual Glossary pixels.
    let _ = st.act("Tutorial", "glossary", &modeldive_core::Json::object());
    let c_glossary = modeldive_ui::render_offscreen_with(&mut st, 1280.0, 820.0, 1.0, false, &[Input::default()], &mut state).0;
    assert_ne!(c_course.px, c_glossary.px, "Glossary page must render distinct pixels from Course");

    // Explain this screen also works without a model.
    st.select("Explain this screen");
    draw(&mut st, &mut state, Input::default());
    assert_eq!(st.current(), "Explain this screen");
    assert!(
        state.a11y_tree.iter().all(|n| n.label != "Open a model…"),
        "Explain this screen must work standalone without a model"
    );
}

#[test]
fn onboarding_wizard_renders_cleanly_across_steps_sizes_themes_and_rtl() {
    init_env();
    let mut st = Studio::new(None);
    for rtl in [false, true] {
        for dark in [false, true] {
            for (w, h) in [(680.0, 500.0), (1280.0, 820.0)] {
                st.open_onboarding();
                for step in 0..modeldive_studio::shell::onboarding::STEPS {
                    st.onboarding.go_step(step);
                    let mut state = UiState { rtl, ..Default::default() };
                    let _ = modeldive_ui::render_offscreen_with(
                        &mut st,
                        w,
                        h,
                        1.0,
                        dark,
                        &[Input { time: 1.0 + step as f64, ..Default::default() }],
                        &mut state,
                    );
                    assert!(st.onboarding.open, "Onboarding step {step} stayed open ({w}x{h} dark={dark} rtl={rtl})");
                    assert!(state.modal_active, "modal_active must be true while Onboarding is open");
                }
                // Escape closes onboarding cleanly.
                let mut state = UiState::default();
                let _ = modeldive_ui::render_offscreen_with(
                    &mut st,
                    w,
                    h,
                    1.0,
                    dark,
                    &[Input { keys: vec![Key::Escape], time: 5.0, ..Default::default() }],
                    &mut state,
                );
                assert!(!st.onboarding.open);
            }
        }
    }
}

#[test]
fn learning_path_guides_and_goals_reference_real_canonical_views() {
    init_env();
    let st = Studio::new(None);
    let names = st.view_names();
    for lesson in &learn::LEARNING_PATH {
        assert!(names.contains(&lesson.view), "Learning Path step '{}' points to unknown view '{}'", lesson.id, lesson.view);
    }
    for goal in UserGoal::ALL {
        let v = goal.start_view();
        assert!(names.contains(&v), "Goal {goal:?} start_view points to unknown view '{v}'");
    }
    for &sv in &START_VIEWS {
        assert!(sv == "Home" || names.contains(&sv), "START_VIEWS entry '{sv}' is not Home or a real view");
    }
    for &v in &names {
        for recurrent in [false, true] {
            if let Some(guide) = learn::guide_for(v, recurrent) {
                if let Some((next_v, _)) = guide.next_view {
                    assert!(names.contains(&next_v), "Guide for '{v}' (recurrent={recurrent}) next_view points to unknown view '{next_v}'");
                }
            }
        }
    }
}

#[test]
#[ignore = "writes screenshots: needs MODELDIVE_POLISH_SHOTS_DIR=folder"]
fn export_polish_shots_when_requested() {
    let dir = std::env::var("MODELDIVE_POLISH_SHOTS_DIR").expect("MODELDIVE_POLISH_SHOTS_DIR=folder");
    init_env();
    let _ = std::fs::create_dir_all(&dir);
    let save = |name: &str, st: &mut Studio, dark: bool| {
        st.force_theme(Some(dark));
        let mut s = UiState::default();
        let c = modeldive_ui::render_offscreen_with(st, 1280.0, 820.0, 2.0, dark, &[Input { time: 2.6, ..Default::default() }], &mut s).0;
        st.force_theme(None);
        let bytes = modeldive_ui::png::encode(&c.px, c.w, c.h);
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), bytes).expect("write polish shot");
    };

    let mut st = Studio::new(None);
    st.open_onboarding();
    st.onboarding.go_step(0);
    save("01_onboarding_step1_light", &mut st, false);
    st.onboarding.go_step(1);
    save("02_onboarding_step2_modules_dark", &mut st, true);
    st.onboarding.go_step(2);
    save("03_onboarding_step3_style_light", &mut st, false);
    st.onboarding.go_step(3);
    save("04_onboarding_step4_ready_dark", &mut st, true);
    st.onboarding.close();

    st.open_tour(0);
    save("04_tour_chapter0_dark", &mut st, true);
    st.tour.close();

    st.set_advanced_layout(false);
    save("05_simple_welcome_light", &mut st, false);
    st.set_advanced_layout(true);
    save("06_advanced_welcome_dark", &mut st, true);

    st.set_advanced_layout(false);
    st.select("Tutorial");
    save("07_standalone_tutorial_light", &mut st, false);

    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut stm = Studio::new(Some(model.into()));
    let started = std::time::Instant::now();
    while !stm.has_model() && started.elapsed() < std::time::Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut stm, 1280.0, 820.0, 1.0, false, &[]);
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    assert!(stm.has_model());
    stm.set_advanced_layout(false);
    stm.select("Overview");
    save("08_simple_overview_guide_light", &mut stm, false);
    stm.select("Chat");
    for _ in 0..40 {
        modeldive_ui::render_offscreen(&mut stm, 1280.0, 820.0, 1.0, false, &[]);
        if !modeldive_ui::App::busy(&stm) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(60));
    }
    save("09_simple_chat_light", &mut stm, false);
    stm.select("Live");
    for _ in 0..40 {
        modeldive_ui::render_offscreen(&mut stm, 1280.0, 820.0, 1.0, true, &[]);
        if !modeldive_ui::App::busy(&stm) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(60));
    }
    save("10_simple_live_dark", &mut stm, true);
}

#[test]
#[ignore = "writes screenshots: needs MODELDIVE_TOUR_SHOTS_DIR=folder"]
fn export_spotlight_tour_shots_when_requested() {
    let dir = std::env::var("MODELDIVE_TOUR_SHOTS_DIR").expect("MODELDIVE_TOUR_SHOTS_DIR=folder");
    init_env();
    let _ = std::fs::create_dir_all(&dir);
    let save = |name: &str, st: &mut Studio, dark: bool, w: f32, h: f32| {
        st.force_theme(Some(dark));
        let mut s = UiState::default();
        let _ = modeldive_ui::render_offscreen_with(st, w, h, 2.0, dark, &[Input { time: 1.0, ..Default::default() }], &mut s);
        let c = modeldive_ui::render_offscreen_with(st, w, h, 2.0, dark, &[Input { time: 2.0, ..Default::default() }], &mut s).0;
        st.force_theme(None);
        let bytes = modeldive_ui::png::encode(&c.px, c.w, c.h);
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.png")), bytes).expect("write tour shot");
    };

    let mut st = Studio::new(None);
    st.set_advanced_layout(false);
    for step in 0..modeldive_studio::shell::tour::CHAPTERS {
        st.open_tour(step);
        save(&format!("tour_step{}_light", step + 1), &mut st, false, 1280.0, 820.0);
    }
    st.open_tour(1);
    save("tour_step2_dark", &mut st, true, 1280.0, 820.0);
    st.open_tour(2);
    modeldive_studio::lang::set("ar");
    save("tour_step3_ar_rtl_light", &mut st, false, 1280.0, 820.0);
    modeldive_studio::lang::set("en");
    st.open_tour(0);
    save("tour_step1_compact_dark", &mut st, true, 680.0, 500.0);
}
