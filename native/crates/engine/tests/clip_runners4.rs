//! Contrastive image–text models against transformers / open_clip / timm on tiny random weights
//! (fixtures from `research/test-models/make_runners4.py clip`): image and text embeddings,
//! pooled outputs, the logits matrix and token ids of awkward texts; image towers alone.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::clip::{Clip, TextSide};
use modeldive_engine::vit::{Focus, Vit};

const PAIRS: [&str; 4] = ["clip", "clip_eos", "siglip", "open_clip"];
const TOWERS: [&str; 5] = ["clip_vision", "siglip_vision", "timm_clip", "timm_siglip", "timm_qknorm"];

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners4")
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn ids(j: Option<&Json>) -> Vec<u32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect()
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

fn size(c: &Json, k: &str) -> usize {
    c.get(k).and_then(Json::as_i64).unwrap_or(0) as usize
}

#[test]
fn contrastive_models_match_reference() {
    let mut failures = Vec::new();
    let mut check = |what: String, d: f32| {
        println!("{what} {d:.1e}");
        if d > 1e-4 {
            failures.push(format!("{what}: rel {d:e}"));
        }
    };
    for name in PAIRS {
        let clip = Clip::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = expected(name);
        let mut img = Vec::new();
        for c in e.get("images").and_then(Json::as_array).expect("images") {
            let out = clip.image(&floats(c.get("pixels")), size(c, "height"), size(c, "width"), Focus::Class, |_| {}).unwrap_or_else(|e| panic!("{name}: {e}"));
            check(format!("{name} image embeds {}x{}", size(c, "height"), size(c, "width")), rel(&out.embeds, &floats(c.get("embeds"))));
            check(format!("{name} image pooled"), rel(&out.pooled, &floats(c.get("pooled"))));
            img.push(out.embeds);
        }
        let mut txt = Vec::new();
        for c in e.get("texts").and_then(Json::as_array).expect("texts") {
            let out = clip.text_ids(&ids(c.get("ids")), |_| {}).unwrap_or_else(|e| panic!("{name}: {e}"));
            check(format!("{name} text embeds"), rel(&out.embeds, &floats(c.get("embeds"))));
            check(format!("{name} text pooled"), rel(&out.pooled, &floats(c.get("pooled"))));
            txt.push(out.embeds);
        }
        check(format!("{name} logits_per_image"), rel(&clip.logits(&img, &txt), &floats(e.get("logits_per_image"))));
        for t in e.get("tokens").and_then(Json::as_array).expect("tokens") {
            let text = t.get("text").and_then(Json::as_str).unwrap_or("");
            let got = clip.tokenize(text).ids;
            assert_eq!(got, ids(t.get("ids")), "{name}: token ids of {text:?}");
        }
    }
    for name in TOWERS {
        let vit = Vit::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        for c in expected(name).get("images").and_then(Json::as_array).expect("images") {
            let out = vit.forward(&floats(c.get("pixels")), size(c, "height"), size(c, "width"), Focus::Class, |_| {}).unwrap_or_else(|e| panic!("{name}: {e}"));
            check(format!("{name} embeds {}x{}", size(c, "height"), size(c, "width")), rel(&out.embeds, &floats(c.get("embeds"))));
            check(format!("{name} hidden"), rel(&out.hidden, &floats(c.get("hidden"))));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn tokenizer_side_opens_without_weights() {
    let side = TextSide::open(&fixtures().join("siglip"), true, 64).unwrap_or_else(|e| panic!("{e}"));
    let t = side.tokenize("A photo, of a CAT!");
    assert_eq!(t.ids.len(), 64);
    assert!(t.real < 64);
}

#[test]
fn damaged_folders_fail_cleanly() {
    let dir = std::env::temp_dir().join(format!("modeldive-clip-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    for f in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        let _ = std::fs::copy(fixtures().join("clip").join(f), dir.join(f));
    }
    let weights = std::fs::read(fixtures().join("clip").join("model.safetensors")).expect("weights");
    std::fs::write(dir.join("model.safetensors"), &weights[..weights.len() / 3]).expect("write");
    assert!(Clip::open(&dir).is_err());
    std::fs::write(dir.join("tokenizer.json"), "{\"model\": {\"type\": \"BPE\", \"end_of_word_suffix\": \"</w>\", \"vocab\": {}, \"merges\": []}}").expect("write");
    std::fs::write(dir.join("model.safetensors"), &weights).expect("write");
    assert!(Clip::open(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
