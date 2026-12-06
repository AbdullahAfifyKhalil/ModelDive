//! The encoder runner against transformers' outputs for tiny random models
//! (fixtures from research/test-models/make_runners1.py).

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::encoder::{Encoder, Task};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners1")
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

/// Largest difference relative to the largest reference value.
pub fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length differs");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn check(name: &str) -> f32 {
    let folder = fixtures().join(name);
    let enc = Encoder::open(&folder).unwrap_or_else(|e| panic!("{name}: {e}"));
    let expected = Json::parse(&std::fs::read_to_string(folder.join("expected.json")).expect("expected.json")).expect("json");
    let mut worst = 0f32;
    for row in expected.get("rows").and_then(Json::as_array).expect("rows") {
        let text = row.get("text").and_then(Json::as_str).expect("text");
        let ids: Vec<u32> = row.get("ids").and_then(Json::as_array).expect("ids").iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
        let pass = enc.forward(text, None, true).expect("forward");
        assert_eq!(pass.encoding.ids, ids, "{name}: token ids for {text:?}");
        let mut out = enc.head_output(&pass).expect("head");
        if enc.task == Task::Answer {
            out = out.iter().step_by(2).chain(out.iter().skip(1).step_by(2)).copied().collect();
        }
        let want = if enc.task == Task::Embed { floats(row.get("pooled")) } else { floats(row.get("logits")) };
        let r = rel(&out, &want);
        if let Some(h) = row.get("last_hidden") {
            worst = worst.max(rel(pass.states.last().expect("state"), &floats(Some(h))));
        }
        worst = worst.max(r);
    }
    eprintln!("{name}: max relative difference {worst:.2e}");
    assert!(worst < 1e-4, "{name}: {worst}");
    worst
}

#[test]
fn bert_family_matches_transformers() {
    for name in ["bert_mlm", "bert_cls", "bert_ner", "bert_qa", "bert_embed", "roberta_mlm", "roberta_cls", "xlmr_mlm", "distilbert_mlm", "distilbert_cls", "electra_mlm", "albert_mlm"] {
        check(name);
    }
}

#[test]
fn heads_and_spans() {
    let enc = Encoder::open(&fixtures().join("bert_ner")).expect("open");
    let pass = enc.forward("John Smith works at Google in London .", None, true).expect("forward");
    let logits = enc.head_output(&pass).expect("head");
    let _ = enc.spans(&pass, &logits);
    let qa = Encoder::open(&fixtures().join("bert_qa")).expect("open");
    let pass = qa.forward("where is the station ?", Some("it is near the river ."), true).expect("forward");
    let logits = qa.head_output(&pass).expect("head");
    assert!(qa.answer(&pass, &logits).is_some());
    let mlm = Encoder::open(&fixtures().join("bert_mlm")).expect("open");
    let pass = mlm.forward("the cat sat on the [MASK] .", None, true).expect("forward");
    assert_eq!(mlm.fill_mask(&pass, 5).len(), 1);
    assert_eq!(pass.attention.len(), 2);
}
