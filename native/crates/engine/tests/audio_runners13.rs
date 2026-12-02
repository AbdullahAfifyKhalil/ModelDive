//! Audio runners (round thirteen) against transformers on tiny random weights (fixtures from
//! `research/test-models/make_runners13.py`): wav2vec 2.0 / HuBERT / WavLM (CTC, classification,
//! embeddings), AST, and VITS / MMS-TTS.

use std::path::PathBuf;

use modeldive_core::Json;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners13")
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

/// The shared test signal (as `wave` in make_runners13.py).
fn wave(n: usize) -> Vec<f32> {
    use std::f64::consts::PI;
    (0..n)
        .map(|i| {
            let i = i as f64;
            (0.5 * (2.0 * PI * 220.0 * i / 16000.0).sin() + 0.3 * (2.0 * PI * 1234.0 * i / 16000.0 + 0.5).sin() + 0.1 * (2.0 * PI * 3000.0 * i / 16000.0).sin() * (2.0 * PI * 3.0 * i / 16000.0).cos()) as f32
        })
        .collect()
}

#[test]
fn speech_encoders_match_reference() {
    let mut failures = Vec::new();
    for name in ["w2v_ctc", "w2v_ctc_stable", "hubert_ctc", "wavlm_ctc", "wavlm_stable_cls", "w2v_cls", "hubert_base"] {
        let m = modeldive_engine::speech::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = expected(name);
        let x = wave(4000);
        let norm = modeldive_engine::speech::normalize(&x);
        let mut line = format!("{name}: input {:.1e}", rel(&norm[..64], &floats(e.get("input_values"))));
        let out = m.forward(&x, &[0, 3], |_, _| {}).unwrap_or_else(|err| panic!("{name}: {err}"));
        let mut checks = vec![("features", rel(&out.features, &floats(e.get("features")))), ("hidden0", rel(&out.hidden_states[0], &floats(e.get("hidden0")))), ("hidden", rel(out.hidden_states.last().unwrap(), &floats(e.get("hidden"))))];
        if e.get("logits").is_some() {
            checks.push(("logits", rel(&out.logits, &floats(e.get("logits")))));
        }
        if e.get("pooled").is_some() {
            checks.push(("pooled", rel(&out.pooled, &floats(e.get("pooled")))));
        }
        for (what, d) in checks {
            line.push_str(&format!(" {what} {d:.1e}"));
            if d > 1e-4 {
                failures.push(format!("{name} {what} {d:.2e}"));
            }
        }
        if let Some(text) = e.get("text").and_then(Json::as_str) {
            let ctc = m.ctc_decode(&out);
            let ids: Vec<u32> = e.get("frame_ids").and_then(Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect();
            if ctc.frame_ids != ids {
                failures.push(format!("{name} frame ids differ"));
            }
            if ctc.text != text {
                failures.push(format!("{name} text {:?} vs {text:?}", ctc.text));
            }
            line.push_str(&format!(" text {:?}", ctc.text));
        }
        assert_eq!(out.attention.len(), m.layer_count());
        eprintln!("{line}");
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn ast_matches_reference() {
    let m = modeldive_engine::ast::open(&fixtures().join("ast")).expect("ast");
    let e = expected("ast");
    let mut failures = Vec::new();
    for key in ["short", "long"] {
        let c = e.get(key).expect("case");
        let n = c.get("samples").and_then(Json::as_i64).unwrap() as usize;
        let out = m.forward(&wave(n), |_| {}).expect("forward");
        let hidden_want = floats(c.get("hidden"));
        let checks = [("input", rel(&out.input, &floats(c.get("input")))), ("hidden", rel(&out.hidden[..hidden_want.len()], &hidden_want)), ("logits", rel(&out.logits, &floats(c.get("logits"))))];
        eprintln!("ast {key}: {checks:?}");
        for (what, d) in checks {
            if d > 1e-4 {
                failures.push(format!("{key} {what} {d:.2e}"));
            }
        }
        assert_eq!(out.cls_attention.len(), m.layer_count());
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn vits_matches_reference() {
    let m = modeldive_engine::vits::open(&fixtures().join("vits")).expect("vits");
    let e = expected("vits");
    let mut failures = Vec::new();
    for c in e.get("cases").and_then(Json::as_array).expect("cases") {
        let text = c.get("text").and_then(Json::as_str).unwrap();
        let ids: Vec<u32> = c.get("ids").and_then(Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect();
        assert_eq!(m.tokenize(text), ids, "{text}: token ids");
        let out = m.synthesize(text, &m.deterministic(), |_| {}).expect("synthesize");
        let want = floats(c.get("waveform"));
        let d = rel(&out.waveform, &want);
        eprintln!("vits {text:?}: {} samples (want {}), waveform {d:.1e}", out.waveform.len(), want.len());
        if d > 1e-4 {
            failures.push(format!("{text} {d:.2e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
