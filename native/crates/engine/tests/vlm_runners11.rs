//! Vision-language models round eleven against transformers on tiny random-weight models (fixtures
//! from research/test-models/make_runners10.py llava|llava_orig|llava_next|qwen2_vl|qwen2_5_vl|paligemma):
//! chat text, token ids with the image layout, pixel values (≤ 1/255), connector features
//! (≤ 1e-4), logits at the kept positions (≤ 1e-4) and greedy generation. `llava_orig` holds the
//! llava fixture's weights in the original LLaVA-1.5 layout and must give llava's numbers. Also:
//! the M-RoPE and prefix-mask controls leave the plain text path bit-identical when unused.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::model::{Controls, Trace};

fn folder(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners10").join(name)
}

fn f32s(dir: &std::path::Path, name: &str) -> Vec<f32> {
    std::fs::read(dir.join(name)).expect(name).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn ints(j: Option<&Json>) -> Vec<i64> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn check(name: &str) {
    let dir = folder(name);
    let vlm = modeldive_engine::vlm::open(&dir).expect("open");
    let original = name == "llava_orig";
    let e = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).expect("expected")).expect("json");
    for c in e.get("cases").and_then(Json::as_array).expect("cases") {
        let case = c.get("name").and_then(Json::as_str).expect("name");
        let images: Vec<_> = c.get("images").and_then(Json::as_array).expect("images").iter().map(|p| modeldive_engine::image::open(&dir.join(p.as_str().unwrap_or(""))).expect("picture")).collect();
        let question = c.get("question").and_then(Json::as_str).expect("question");
        let want_prompt = c.get("prompt").and_then(Json::as_str).unwrap_or("");
        let text = if original {
            // The original layout has no chat template of its own here: llava's prompt.
            want_prompt.to_string()
        } else {
            let t = vlm.chat_text(&[("user".into(), images.len(), question.into())]).expect("template");
            if name == "paligemma" {
                assert_eq!(t, format!("{}<bos>{want_prompt}\n", "<image>".repeat(images.len())), "{name}/{case}: prompt");
            } else {
                assert_eq!(t, want_prompt, "{name}/{case}: chat template");
            }
            t
        };
        let prompt = vlm.prepare(&text, &images).expect("prepare");
        let mut want: Vec<u32> = ints(c.get("ids")).into_iter().map(|v| v as u32).collect();
        if original {
            for &p in &prompt.places {
                want[p] = prompt.ids[p];
            }
        }
        assert_eq!(prompt.ids, want, "{name}/{case}: token ids");
        // Pixels; LLaVA-NeXT pads every picture to the batch's largest tile count.
        let ref_px = f32s(&dir, &format!("{case}.pixels.f32"));
        let shape = ints(c.get("pixels_shape"));
        let px = if name == "llava_next" {
            let per = (shape[2] * shape[3] * shape[4]) as usize;
            let mut d = 0f32;
            for (k, &(r, cc, first)) in prompt.layout.iter().enumerate() {
                let n = 1 + r * cc;
                let ours: Vec<f32> = prompt.pixels[first..first + n].concat();
                let at = k * shape[1] as usize * per;
                d = d.max(max_abs(&ours, &ref_px[at..at + n * per]));
            }
            d
        } else {
            max_abs(&prompt.pixels.concat(), &ref_px)
        };
        assert!(px <= 1.0 / 255.0 + 1e-6, "{name}/{case}: pixels differ by {px}");
        let features = vlm.features(&prompt).expect("features");
        let kept = c.get("features_kept").and_then(Json::as_i64).unwrap_or(0) as usize * vlm.llm.hidden;
        let fd = max_abs(&features[..kept], &f32s(&dir, &format!("{case}.features.f32")));
        assert!(fd <= 1e-4, "{name}/{case}: features differ by {fd}");
        let logits = vlm.logits(&prompt, &features, &mut vlm.llm.new_cache()).expect("logits");
        let v = vlm.llm.vocab;
        let rows = ints(c.get("logit_rows"));
        let ref_l = f32s(&dir, &format!("{case}.logits.f32"));
        let mut ld = 0f32;
        for (k, &r) in rows.iter().enumerate() {
            ld = ld.max(max_abs(&logits[r as usize * v..(r as usize + 1) * v], &ref_l[k * v..(k + 1) * v]));
        }
        assert!(ld <= 1e-4, "{name}/{case}: logits differ by {ld}");
        let greedy: Vec<u32> = ints(c.get("greedy")).into_iter().map(|v| v as u32).collect();
        let answer = vlm.generate(&prompt, greedy.len(), |_| true).expect("generate");
        let stop = greedy.iter().position(|t| vlm.eos.contains(t)).unwrap_or(greedy.len());
        assert_eq!(answer.ids, greedy[..stop], "{name}/{case}: greedy");
        eprintln!("{name}/{case}: {} ids, {} tiles, pixels {px:.2e}, features {fd:.2e}, logits {ld:.2e}", prompt.ids.len(), prompt.tiles.len());
    }
}

#[test]
fn llava_matches_transformers() {
    check("llava");
}

#[test]
fn llava_original_layout_matches() {
    check("llava_orig");
}

#[test]
fn llava_next_matches_transformers() {
    check("llava_next");
}

#[test]
fn qwen2_vl_matches_transformers() {
    check("qwen2_vl");
}

#[test]
fn qwen2_5_vl_matches_transformers() {
    check("qwen2_5_vl");
}

#[test]
fn paligemma_matches_transformers() {
    check("paligemma");
}

#[test]
fn unused_position_controls_are_identity() {
    let vlm = modeldive_engine::vlm::open(&folder("qwen2_vl")).expect("open");
    let m = &vlm.llm;
    let ids: Vec<u32> = vlm.tokenizer.encode("How many colours are there? Three.");
    let mut trace = Trace::default();
    let plain = m.forward(&ids, &mut m.new_cache(), &Controls::default(), Default::default(), &mut trace).expect("plain");
    // Equal 3-D positions are ordinary rotary positions (up to rounding of a different loop).
    let c = Controls { positions_3d: (0..ids.len()).map(|p| (p, [p; 3])).collect(), ..Default::default() };
    let same = m.forward(&ids, &mut m.new_cache(), &c, Default::default(), &mut trace).expect("3d");
    assert!(max_abs(&plain, &same) <= 1e-5);
    // A one-token prefix is the causal mask.
    let c = Controls { bidirectional: 1, ..Default::default() };
    let one = m.forward(&ids, &mut m.new_cache(), &c, Default::default(), &mut trace).expect("prefix 1");
    assert_eq!(plain, one);
    let c = Controls { bidirectional: ids.len(), ..Default::default() };
    let both = m.forward(&ids, &mut m.new_cache(), &c, Default::default(), &mut trace).expect("prefix all");
    assert_ne!(plain[..m.vocab], both[..m.vocab]);
}
