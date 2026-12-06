//! Hierarchical image backbones (round twelve) against transformers / timm on tiny random
//! weights (fixtures from `research/test-models/make_runners4.py backbones`): Swin, Swin-v2,
//! ConvNeXt, ConvNeXt-V2 and ResNet in both layouts — the final feature map, pooled output and
//! logits at the native size and at one whose windows need padding — the processor's pixel
//! tensor (ViT / ConvNeXt processors), and the per-block reports the See view draws.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::vit::{Focus, Vit};

const NAMES: [&str; 14] = [
    "swin", "swin_3stages", "swinv2", "swinv2_pretrained_window", "convnext", "convnextv2", "resnet", "resnet_bottleneck",
    "timm_swin", "timm_swinv2", "timm_convnext", "timm_convnextv2", "timm_resnet", "timm_resnet50",
];

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners12")
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn expected(name: &str) -> Json {
    Json::parse(&std::fs::read_to_string(fixtures().join(name).join("expected.json")).expect("expected.json")).expect("json")
}

fn rel(got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() {
        return f32::INFINITY;
    }
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
}

#[test]
fn backbones_match_reference() {
    let mut report = Vec::new();
    let mut failures = Vec::new();
    for name in NAMES {
        let vit = Vit::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(vit.backbone.is_some(), "{name} should open as a backbone");
        for case in expected(name).get("cases").and_then(Json::as_array).expect("cases") {
            let h = case.get("height").and_then(Json::as_i64).expect("height") as usize;
            let w = case.get("width").and_then(Json::as_i64).expect("width") as usize;
            let mut blocks = 0;
            let out = vit
                .forward(&floats(case.get("pixels")), h, w, Focus::Class, |l| {
                    blocks += 1;
                    let np = l.norms.len();
                    assert!(np > 0 && l.heads.len().is_multiple_of(np), "{name}: maps on the stem grid");
                })
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(blocks, vit.layers(), "{name}: one report per block");
            let mut line = format!("{name} {h}x{w}:");
            for (what, got, want) in [("hidden", &out.hidden, floats(case.get("hidden"))), ("pooled", &out.pooled, floats(case.get("pooled"))), ("logits", &out.logits, floats(case.get("logits")))] {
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
fn backbone_focus_reports_a_map_per_head() {
    for name in ["swin", "timm_swinv2", "convnext", "resnet"] {
        let vit = Vit::open(&fixtures().join(name)).expect("open");
        let e = expected(name);
        let case = &e.get("cases").and_then(Json::as_array).expect("cases")[0];
        let h = case.get("height").and_then(Json::as_i64).unwrap() as usize;
        let w = case.get("width").and_then(Json::as_i64).unwrap() as usize;
        let mut sums = Vec::new();
        vit.forward(&floats(case.get("pixels")), h, w, Focus::Patch(2, 3), |l| {
            let np = l.norms.len();
            for head in l.heads.chunks(np) {
                sums.push(head.iter().sum::<f32>());
            }
        })
        .expect("forward");
        assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-3), "{name}: {sums:?}");
    }
}

#[test]
fn backbone_preprocessing_matches_the_processors() {
    let mut failures = Vec::new();
    for name in NAMES {
        let Some(prep) = expected(name).get("prep").filter(|p| !p.is_null()).cloned() else { continue };
        let vit = Vit::open(&fixtures().join(name)).expect("open");
        let image = modeldive_engine::image::open(&fixtures().join(name).join("picture.ppm")).expect("picture");
        let px = vit.prepare(&image);
        let shape: Vec<usize> = prep.get("shape").and_then(Json::as_array).expect("shape").iter().filter_map(Json::as_i64).map(|v| v as usize).collect();
        assert_eq!(vec![3, px.height, px.width], shape, "{name}");
        let level = 1.0 / (255.0 * vit.prep.std.iter().cloned().fold(f32::INFINITY, f32::min));
        let worst = px.values.iter().zip(&floats(prep.get("values"))).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("{name}: preprocessing max diff {:.3} levels", worst / level);
        if worst > level * 0.01 {
            failures.push(format!("{name}: max diff {} levels", worst / level));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
