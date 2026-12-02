//! Encoder round two against `tokenizers` / transformers (fixtures from
//! research/test-models/make_runners2.py): tokenizer pipelines on a multilingual set, and the
//! newer encoder architectures on tiny random weights.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::enc_tok::EncoderTokenizer;
use modeldive_engine::encoder::{Encoder, Task};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners2")
}

fn ids(j: Option<&Json>) -> Vec<u32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as u32).collect()
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn expected(name: &str) -> Json {
    Json::parse(&std::fs::read_to_string(fixtures().join(name).join("expected.json")).expect("expected.json")).expect("json")
}

#[test]
fn tokenizers_match_on_multilingual_text() {
    let mut failures = Vec::new();
    for name in ["tok_wp_uncased", "tok_wp_cased", "tok_wp_seq", "tok_uni_metaspace", "tok_uni_first", "tok_uni_bytes", "tok_spm_precompiled", "tok_spm_only"] {
        let tok = EncoderTokenizer::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        for row in expected(name).get("rows").and_then(Json::as_array).expect("rows") {
            let text = row.get("text").and_then(Json::as_str).expect("text");
            let pair = row.get("pair").and_then(Json::as_str);
            let got = tok.encode(text, None).ids;
            let want = ids(row.get("ids"));
            if got != want {
                failures.push(format!("{name} {text:?}\n  got  {got:?}\n  want {want:?}\n  got  {:?}\n  want {:?}", got.iter().map(|&i| tok.token(i)).collect::<Vec<_>>(), want.iter().map(|&i| tok.token(i)).collect::<Vec<_>>()));
            }
            let got = tok.encode(text, pair).ids;
            if got != ids(row.get("pair_ids")) {
                failures.push(format!("{name} pair {text:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
}

pub fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length differs");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn check(name: &str) -> f32 {
    let folder = fixtures().join(name);
    let path = if folder.join("model.gguf").is_file() { folder.join("model.gguf") } else { folder.clone() };
    let enc = Encoder::open(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut worst = 0f32;
    for row in expected(name).get("rows").and_then(Json::as_array).expect("rows") {
        let text = row.get("text").and_then(Json::as_str).expect("text");
        let pass = enc.forward(text, None, true).expect("forward");
        assert_eq!(pass.encoding.ids, ids(row.get("ids")), "{name}: token ids for {text:?}");
        let out = enc.head_output(&pass).expect("head");
        let want = if enc.task == Task::Embed { floats(row.get("pooled")) } else { floats(row.get("logits")) };
        worst = worst.max(rel(&out, &want));
        if let Some(h) = row.get("last_hidden") {
            worst = worst.max(rel(pass.states.last().expect("state"), &floats(Some(h))));
        }
        if let (Some(a), Some(first)) = (row.get("attention0"), pass.attention.first()) {
            worst = worst.max(rel(first, &floats(Some(a))));
        }
    }
    eprintln!("{name}: max relative difference {worst:.2e}");
    worst
}

#[test]
fn newer_encoders_match_transformers() {
    let mut bad = Vec::new();
    for entry in std::fs::read_dir(fixtures()).expect("fixtures") {
        let name = entry.expect("entry").file_name().to_string_lossy().into_owned();
        if !name.starts_with("tok_") {
            let w = check(&name);
            // Block-quantised weights are multiplied with 8-bit activations (as llama.cpp does);
            // the reference used the dequantised weights with f32 activations.
            let limit = if name.contains("q8_0") { 1e-3 } else { 1e-4 };
            if w >= limit {
                bad.push(format!("{name}: {w:.2e}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}
