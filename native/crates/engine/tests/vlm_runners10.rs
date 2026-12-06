//! Vision-language models (round ten) against transformers on a tiny random-weight SmolVLM /
//! Idefics3 (fixture from research/test-models/make_runners10.py): token ids with the image
//! layout, tile pixels (≤ 1/255), connector features (≤ 1e-4), logits (≤ 1e-4) and greedy
//! generation; and the multimodal prefix itself (a token's own embedding row gives the same logits).

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::model::{Controls, Trace};

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners10/smolvlm")
}

fn f32s(name: &str) -> Vec<f32> {
    std::fs::read(folder().join(name)).expect(name).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn ints(j: Option<&Json>) -> Vec<i64> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn splice_of_own_embedding_is_identity() {
    let vlm = modeldive_engine::vlm::open(&folder()).expect("open");
    let m = &vlm.llm;
    let ids: Vec<u32> = vlm.tokenizer.encode("User: What is in this picture? Assistant:");
    let mut trace = Trace::default();
    let plain = m.forward(&ids, &mut m.new_cache(), &Controls::default(), Default::default(), &mut trace).expect("plain");
    let mut inputs = Vec::new();
    for (p, &id) in ids.iter().enumerate().step_by(2) {
        let mut row = vec![0f32; m.hidden];
        m.embed.row(id as usize, &mut row);
        inputs.push((p, row));
    }
    let controls = Controls { inputs, ..Default::default() };
    let spliced = m.forward(&ids, &mut m.new_cache(), &controls, Default::default(), &mut trace).expect("spliced");
    assert_eq!(plain, spliced);
    // A different row does change the logits after it.
    let controls = Controls { inputs: vec![(1, vec![0.5; m.hidden])], ..Default::default() };
    let changed = m.forward(&ids, &mut m.new_cache(), &controls, Default::default(), &mut trace).expect("changed");
    assert_ne!(plain, changed);
}

#[test]
fn smolvlm_matches_transformers() {
    let vlm = modeldive_engine::vlm::open(&folder()).expect("open");
    let e = Json::parse(&std::fs::read_to_string(folder().join("expected.json")).expect("expected")).expect("json");
    for c in e.get("cases").and_then(Json::as_array).expect("cases") {
        let name = c.get("name").and_then(Json::as_str).expect("name");
        let images: Vec<_> = c.get("images").and_then(Json::as_array).expect("images").iter().map(|p| modeldive_engine::image::open(&folder().join(p.as_str().unwrap_or(""))).expect("picture")).collect();
        let question = c.get("question").and_then(Json::as_str).expect("question");
        let text = vlm.chat_text(&[("user".into(), images.len(), question.into())]).expect("template");
        assert_eq!(text, c.get("prompt").and_then(Json::as_str).unwrap_or(""), "{name}: chat template");
        let prompt = vlm.prepare(&text, &images).expect("prepare");
        let want: Vec<u32> = ints(c.get("ids")).into_iter().map(|v| v as u32).collect();
        assert_eq!(prompt.ids, want, "{name}: token ids");
        // Pixels: the fixture keeps 8-bit levels of (v·0.5 + 0.5).
        let levels = std::fs::read(folder().join(format!("{name}.pixels.u8"))).expect("pixels");
        let got: Vec<f32> = prompt.pixels.concat();
        assert_eq!(got.len(), levels.len(), "{name}: tile count");
        let px = got.iter().zip(&levels).map(|(v, &l)| (v - (l as f32 / 127.5 - 1.0)).abs()).fold(0.0, f32::max);
        assert!(px <= 1.0 / 255.0 + 1e-6, "{name}: pixels differ by {px}");
        let features = vlm.features(&prompt).expect("features");
        let kept = c.get("features_kept").and_then(Json::as_i64).unwrap_or(0) as usize * vlm.llm.hidden;
        let fd = max_abs(&features[..kept], &f32s(&format!("{name}.features.f32")));
        assert!(fd <= 1e-4, "{name}: features differ by {fd}");
        let logits = vlm.logits(&prompt, &features, &mut vlm.llm.new_cache()).expect("logits");
        let v = vlm.llm.vocab;
        let rows = ints(c.get("logit_rows"));
        let ref_l = f32s(&format!("{name}.logits.f32"));
        let mut ld = 0f32;
        for (k, &r) in rows.iter().enumerate() {
            ld = ld.max(max_abs(&logits[r as usize * v..(r as usize + 1) * v], &ref_l[k * v..(k + 1) * v]));
        }
        assert!(ld <= 1e-4, "{name}: logits differ by {ld}");
        let greedy: Vec<u32> = ints(c.get("greedy")).into_iter().map(|v| v as u32).collect();
        let answer = vlm.generate(&prompt, greedy.len(), |_| true).expect("generate");
        let stop = greedy.iter().position(|t| vlm.eos.contains(t)).unwrap_or(greedy.len());
        assert_eq!(answer.ids, greedy[..stop], "{name}: greedy");
        eprintln!("{name}: {} ids, {} tiles, pixels {px:.2e}, features {fd:.2e}, logits {ld:.2e}", prompt.ids.len(), prompt.tiles.len());
    }
}
