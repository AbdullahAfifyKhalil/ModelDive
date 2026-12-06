//! App-wide sync for the Math view: a layer, token and prompt set in the shared workspace reach
//! the Math view, and the numbers it shows at that clock equal the engine's own forward pass —
//! the same hidden states the Live, Tensors and Interpret views read — computed here
//! independently from the file. Also the Live lab draws every sub-tab.

use std::time::{Duration, Instant};

use modeldive_core::Json;
use modeldive_studio::workspace::Target;

fn studio() -> modeldive_studio::Studio {
    let dir = std::env::temp_dir().join(format!("modeldive-mathsync-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    std::env::set_var("MODELDIVE_SETTINGS_DIR", &dir);
    std::env::set_var("MODELDIVE_FIRST_RUN", "0");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm");
    let mut st = modeldive_studio::Studio::new(Some(model.into()));
    let started = Instant::now();
    while !st.has_model() && started.elapsed() < Duration::from_secs(60) {
        modeldive_ui::render_offscreen(&mut st, 1400.0, 900.0, 1.0, false, &[]);
        std::thread::sleep(Duration::from_millis(50));
    }
    st
}

fn settle(st: &mut modeldive_studio::Studio, until: impl Fn(&Json) -> bool) -> Json {
    let started = Instant::now();
    loop {
        modeldive_ui::render_offscreen(st, 1400.0, 900.0, 1.0, false, &[]);
        let d = st.view_data("Math");
        if until(&d) || started.elapsed() > Duration::from_secs(90) {
            return d;
        }
        std::thread::sleep(Duration::from_millis(60));
    }
}

#[test]
fn math_values_follow_the_shared_clock_and_match_the_engine() {
    let mut st = studio();
    let prompt = "the cat sat on the mat";
    let (layer, token) = (1usize, 3usize);
    st.go(Target { view: "Math".into(), layer: Some(layer), token: Some(token), prompt: Some(prompt.into()), ..Default::default() });
    st.act("Math", "tab", &modeldive_core::obj! { "tab" => "step" });
    let d = settle(&mut st, |d| d.at(&["walk", "token"]).and_then(Json::as_i64) == Some(token as i64) && d.at(&["walk", "layer"]).and_then(Json::as_i64) == Some(layer as i64));
    let w = d.get("walk").expect("walk");
    assert_eq!(w.get("token").and_then(Json::as_i64), Some(token as i64), "Math follows the workspace token");
    assert_eq!(st.workspace().token, Some(token));
    let out = w.get("stages").and_then(Json::as_array).unwrap().iter().find(|s| s.get("id").and_then(Json::as_str) == Some("output")).unwrap();
    let shown: Vec<f64> = out.get("values").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_f64).collect();

    // The engine's forward pass from the file, as every other view runs it.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_lm");
    let src = modeldive_core::readers::open(&path).unwrap();
    let e = modeldive_studio::load_engine(src.as_ref(), &Default::default()).unwrap();
    let mut ids = e.tokenizer.encode(prompt);
    ids.truncate(32);
    let trace = modeldive_engine::math::step::engine_trace(&e.model, &ids).unwrap();
    let h = e.model.hidden;
    let engine_row = &trace.states[layer + 1][token * h..token * h + shown.len()];
    let worst = shown.iter().zip(engine_row).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-4, "Math output vs engine hidden state at (L{layer}, t{token}): {worst:e}");

    // The Live lab: every sub-tab draws; the recording holds the walked token.
    st.act("Math", "tab", &modeldive_core::obj! { "tab" => "lab" });
    for _ in 0..4 {
        modeldive_ui::render_offscreen(&mut st, 1400.0, 900.0, 1.0, false, &[]);
    }
    let d = st.view_data("Math");
    assert_eq!(d.get("tab").and_then(Json::as_str), Some("Live lab"));
    assert!(d.at(&["lab", "recorded"]).and_then(Json::as_array).is_some_and(|a| a.iter().any(|v| v.as_i64() == Some(token as i64))), "{:?}", d.get("lab"));
}
