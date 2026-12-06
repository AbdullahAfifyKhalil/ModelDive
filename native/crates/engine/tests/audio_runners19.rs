//! Audio runners (round nineteen) against transformers on tiny random weights (fixtures from
//! `research/test-models/make_runners19.py`): EnCodec (centred reflect and causal normalised).

use std::path::PathBuf;

use modeldive_core::Json;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners19")
}

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn ints2(j: Option<&Json>) -> Vec<Vec<usize>> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().map(|r| r.as_array().unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).collect()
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

fn wave(n: usize, rate: f64) -> Vec<f32> {
    use std::f64::consts::PI;
    (0..n)
        .map(|i| {
            let i = i as f64;
            (0.5 * (2.0 * PI * 220.0 * i / rate).sin() + 0.3 * (2.0 * PI * 1234.0 * i / rate + 0.5).sin() + 0.1 * (2.0 * PI * 3000.0 * i / rate).sin() * (2.0 * PI * 3.0 * i / rate).cos()) as f32
        })
        .collect()
}

#[test]
fn encodec_matches_reference() {
    for name in ["encodec", "encodec_causal"] {
        let m = modeldive_engine::encodec::open(&fixtures().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = expected(name);
        let enc = m.encode(&wave(1000, m.sampling_rate as f64), None);
        let want_codes = ints2(e.get("codes"));
        let de = rel(&enc.embeddings, &floats(e.get("embeddings")));
        // Decode the reference codes so one near-tie in quantising cannot hide a decoder bug.
        let audio = m.decode(&want_codes, e.get("scale").and_then(Json::as_f64).map(|v| v as f32));
        let da = rel(&audio, &floats(e.get("audio")));
        println!("{name}: embeddings {de:.1e} audio {da:.1e} codes equal {}", enc.codes == want_codes);
        assert!(de < 1e-4 && da < 1e-4, "{name}: embeddings {de:.2e} audio {da:.2e}");
        assert_eq!(enc.codes, want_codes, "{name} codes");
    }
}

#[test]
fn musicgen_matches_reference() {
    let m = modeldive_engine::musicgen::open(&fixtures().join("musicgen")).unwrap_or_else(|e| panic!("musicgen: {e}"));
    let e = expected("musicgen");
    let ids: Vec<u32> = e.get("input_ids").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
    let enc = m.encode_text(&ids).unwrap();
    let de = rel(&enc, &floats(e.get("encoder")));
    assert!(de < 1e-4, "text states {de:.2e}");
    for case in e.get("cases").and_then(Json::as_array).unwrap() {
        let g = case.get("guidance").and_then(Json::as_f64).unwrap() as f32;
        let o = modeldive_engine::musicgen::Options { steps: 12, guidance: g, sample: false, top_k: 250, temperature: 1.0, seed: 0 };
        let out = m.generate(&ids, &o, |_| true).unwrap();
        let want: Vec<Vec<f32>> = case.get("scores").and_then(Json::as_array).unwrap().iter().map(|r| floats(Some(r))).collect();
        let worst = out.scores.iter().zip(&want).map(|(a, b)| rel(a, b)).fold(0.0, f32::max);
        let da = rel(&out.audio, &floats(case.get("audio")));
        println!("musicgen g={g}: text {de:.1e} logits {worst:.1e} audio {da:.1e}");
        assert_eq!(out.scores.len(), want.len());
        assert!(worst < 1e-4 && da < 1e-4, "g={g}: logits {worst:.2e} audio {da:.2e}");
        assert_eq!(out.codes, ints2(case.get("codes")), "g={g} codes");
    }
}

#[test]
fn speecht5_matches_reference() {
    let m = modeldive_engine::speecht5::open(&fixtures().join("speecht5")).unwrap_or_else(|e| panic!("speecht5: {e}"));
    let e = expected("speecht5");
    let ids: Vec<u32> = e.get("input_ids").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
    let de = rel(&m.encode(&ids), &floats(e.get("encoder")));
    let o = modeldive_engine::speecht5::Options { max_len_ratio: 4.0, prenet_dropout: 0.0, ..Default::default() };
    let s = m.synthesize(Err(&ids), &floats(e.get("speaker")), &o, |_, _| true).unwrap();
    let dm = rel(&s.mel, &floats(e.get("mel")));
    let dw = rel(&s.waveform, &floats(e.get("waveform")));
    println!("speecht5: encoder {de:.1e} mel {dm:.1e} waveform {dw:.1e} frames {}", s.frames);
    assert!(de < 1e-4 && dm < 1e-4 && dw < 1e-4, "encoder {de:.2e} mel {dm:.2e} waveform {dw:.2e}");
}
