//! The pages around the lessons: the home of "Start here", a lesson, the sheet over a view, the
//! Tutorial's question and the glossary's way to the lessons. MODELDIVE_COURSE_SHOTS=folder also
//! writes them as pictures.

use modeldive_studio::Studio;
use modeldive_ui::{Input, UiState};

#[test]
fn pages_around_the_lessons_draw() {
    // The only test of this binary, so the environment is its own.
    let tmp = std::env::temp_dir().join(format!("modeldive-course-pages-{}", std::process::id()));
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &tmp);
    std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    let dir = std::env::var("MODELDIVE_COURSE_SHOTS").ok();
    let mut n = 0;
    for (w, h, dark, lang) in [(680.0, 500.0, true, "en"), (680.0, 500.0, false, "ar"), (1400.0, 900.0, false, "en"), (1400.0, 900.0, true, "ar")] {
        modeldive_studio::lang::set(lang);
        let mut st = Studio::new(None);
        st.force_theme(Some(dark));
        let mut state = UiState { rtl: lang == "ar", ..Default::default() };
        let mut shot = |st: &mut Studio, name: &str| {
            let frames: Vec<Input> = (0..3).map(|i| Input { time: 1.0 + i as f64 * 0.05, ..Default::default() }).collect();
            let c = modeldive_ui::render_offscreen_with(st, w, h, 1.0, dark, &frames, &mut state).0;
            assert!(c.px.iter().any(|p| *p != c.px[0]), "{name} is empty");
            if let Some(d) = &dir {
                std::fs::write(format!("{d}/{name}-{w}-{lang}.png"), modeldive_ui::png::encode(&c.px, c.w, c.h)).unwrap();
            }
            n += 1;
            c.px
        };
        let args = |k: &str, v: &str| modeldive_core::Json::parse(&format!("{{\"{k}\":\"{v}\"}}")).unwrap();
        st.select("Start here");
        let home = shot(&mut st, "home");
        assert!(st.act("Start here", "open_lesson", &args("name", "neuron")).is_some());
        assert!(shot(&mut st, "lesson") != home);
        st.select("Tutorial");
        let _ = shot(&mut st, "tutorial");
        assert!(st.act("Tutorial", "open_term", &args("name", "softmax")).is_some());
        let glossary = shot(&mut st, "glossary");
        modeldive_studio::foundations::request("softmax", modeldive_studio::foundations::Evidence { view: "Tutorial".into(), what: "Two scores".into(), formula: Some(r"p = \frac{e^{a}}{e^{a} + e^{b}}".into()), values: vec![("a".into(), 1.5), ("b".into(), 0.5), ("p".into(), 0.731)] });
        assert!(shot(&mut st, "sheet") != glossary, "the lesson opens over the view");
    }
    assert_eq!(n, 20);
}
