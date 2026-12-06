//! Vision transformers (round four) against transformers / timm on tiny random weights
//! (fixtures from research/test-models/make_runners4.py): last hidden state, pooled output and
//! logits at the training resolution and at another one (resized position tables), and the
//! processor's pixel tensor for a small picture.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::vit::{Focus, Vit};

const NAMES: [&str; 10] = ["vit", "vit_model", "deit", "dinov2", "dinov2_swiglu", "dinov2_reg", "beit", "timm_vit", "timm_vit_reg", "timm_deit"];

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners4")
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn expected(name: &str) -> Json {
    Json::parse(&std::fs::read_to_string(fixtures().join(name).join("expected.json")).expect("expected.json")).expect("json")
}

/// Largest difference relative to the largest reference value.
fn rel(got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() {
        return f32::INFINITY;
    }
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
}

#[test]
fn vision_transformers_match_reference() {
    let mut report = Vec::new();
    let mut failures = Vec::new();
    for name in NAMES {
        let vit = Vit::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = expected(name);
        for case in e.get("cases").and_then(Json::as_array).expect("cases") {
            let h = case.get("height").and_then(Json::as_i64).expect("height") as usize;
            let w = case.get("width").and_then(Json::as_i64).expect("width") as usize;
            let out = vit.forward(&floats(case.get("pixels")), h, w, Focus::Class, |_| {}).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut line = format!("{name} {h}x{w}:");
            for (what, got, want) in [("hidden", &out.hidden, floats(case.get("hidden"))), ("pooled", &out.pooled, floats(case.get("pooled"))), ("logits", &out.logits, floats(case.get("logits")))] {
                if want.is_empty() {
                    continue;
                }
                let d = rel(got, &want);
                line.push_str(&format!(" {what} {d:.1e}"));
                if d > 1e-4 {
                    failures.push(format!("{name} {h}x{w} {what}: rel {d:e} (lens {} vs {})", got.len(), want.len()));
                }
            }
            report.push(line);
        }
    }
    println!("{}", report.join("\n"));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn preprocessing_matches_the_processors() {
    let mut failures = Vec::new();
    for name in NAMES {
        let vit = Vit::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = expected(name);
        let Some(prep) = e.get("prep").filter(|p| !p.is_null()) else { continue };
        let image = modeldive_engine::image::open(&fixtures().join(name).join("picture.ppm")).expect("picture");
        let px = vit.prepare(&image);
        let want = floats(prep.get("values"));
        let shape: Vec<usize> = prep.get("shape").and_then(Json::as_array).expect("shape").iter().filter_map(Json::as_i64).map(|v| v as usize).collect();
        assert_eq!(vec![3, px.height, px.width], shape, "{name}");
        // One 8-bit level after normalisation is 1 / (255 · std).
        let level = 1.0 / (255.0 * vit.prep.std.iter().cloned().fold(f32::INFINITY, f32::min));
        let worst = px.values.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let fast = floats(prep.get("fast"));
        let off: Vec<f32> = px.values.iter().zip(&fast).map(|(a, b)| (a - b).abs() / level).collect();
        let fast_worst = off.iter().cloned().fold(0.0, f32::max);
        let fast_share = off.iter().filter(|&&d| d > 0.01).count() as f32 / off.len().max(1) as f32;
        println!("{name}: preprocessing max diff {:.2} levels (Pillow backend); torchvision backend max {fast_worst:.2} levels, {:.1}% of values differ", worst / level, fast_share * 100.0);
        if !fast.is_empty() && fast_worst > 1.01 {
            failures.push(format!("{name}: torchvision backend differs by {fast_worst} levels"));
        }
        if worst > level * 0.01 {
            failures.push(format!("{name}: max diff {worst} ({} levels)", worst / level));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
