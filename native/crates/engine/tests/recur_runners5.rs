//! Attention-free language models (round five) against transformers and the `rwkv` package on
//! tiny random weights (fixtures from research/test-models/make_runners5.py): logits for every
//! prompt position in one forward pass, the same prompt fed one token at a time through the
//! recurrent state, and a greedy continuation. Also the RWKV World tokenizer.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::model::{Controls, Model, Record, Trace};

const NAMES: [(&str, &str); 9] = [
    ("mamba_hf", ""),
    ("mamba_orig", ""),
    ("mamba_gguf", "model.gguf"),
    ("mamba2_hf", ""),
    ("rwkv4_hf", ""),
    ("rwkv4_pth", "model.pth"),
    ("rwkv5_pth", "model.pth"),
    ("rwkv6_pth", "model.pth"),
    ("rwkv7_pth", "model.pth"),
];

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners5")
}

fn floats(j: &Json) -> Vec<f32> {
    j.as_array().unwrap_or(&[]).iter().flat_map(|r| r.as_array().map(|a| a.to_vec()).unwrap_or_else(|| vec![r.clone()])).filter_map(|v| v.as_f64()).map(|v| v as f32).collect()
}

fn rel(got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() {
        return f32::INFINITY;
    }
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32
}

#[test]
fn recurrent_models_match_reference() {
    let mut failures = Vec::new();
    let mut report = Vec::new();
    for (name, file) in NAMES {
        let dir = fixtures().join(name);
        let path = if file.is_empty() { dir.clone() } else { dir.join(file) };
        let source = modeldive_engine::gguf::open(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let model = Model::load(source.as_ref(), &|_, _| {}).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).expect("expected")).expect("json");
        let prompt: Vec<u32> = e.get("prompt").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
        let controls = Controls::default();
        let mut trace = Trace::default();
        let mut cache = model.new_cache();
        let full = model.forward(&prompt, &mut cache, &controls, Record::default(), &mut trace).unwrap();
        let mut steps = Vec::new();
        let mut c2 = model.new_cache();
        for &id in &prompt {
            steps.extend(model.forward(&[id], &mut c2, &controls, Record { memory: true, ..Default::default() }, &mut trace).unwrap());
        }
        let v = model.vocab;
        let mut next = argmax(&full[(prompt.len() - 1) * v..]);
        let mut greedy = Vec::new();
        for _ in 0..6 {
            greedy.push(next as i64);
            next = argmax(&model.forward(&[next], &mut cache, &controls, Record::default(), &mut trace).unwrap());
        }
        let want_g: Vec<i64> = e.get("greedy").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).collect();
        let (rf, rs) = (rel(&full, &floats(e.get("full").unwrap())), rel(&steps, &floats(e.get("steps").unwrap())));
        report.push(format!("{name}: full {rf:.2e}, steps {rs:.2e}, greedy {}", if greedy == want_g { "same" } else { "DIFFERENT" }));
        if rf > 1e-4 || rs > 1e-4 || greedy != want_g {
            failures.push(name);
        }
        // The State view's record: one entry per recurrent layer and step, sized tokens × channels.
        assert!(!trace.memory.is_empty() && trace.memory.iter().all(|m| m.decay.len() == m.channels && m.norm.iter().all(|x| x.is_finite())), "{name}: memory record");
        assert!(model.blocks.iter().all(|b| b.attention_free() && b.state_floats() > 0), "{name}: state");
    }
    println!("{}", report.join("\n"));
    assert!(failures.is_empty(), "{failures:?}\n{}", report.join("\n"));
}

#[test]
fn world_tokenizer_matches_reference() {
    let dir = fixtures().join("world_tok");
    let tok = modeldive_engine::tokenizer::Tokenizer::open(&dir).expect("world tokenizer");
    let e = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    for case in e.as_array().unwrap() {
        let text = case.get("text").and_then(Json::as_str).unwrap();
        let want: Vec<u32> = case.get("ids_small").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
        assert_eq!(tok.encode(text), want, "{text:?}");
        assert_eq!(tok.decode(&want, false), text);
    }
}
