//! DNA and single-cell encoders through the existing encoder runner (ROADMAP 6v round two):
//! a DNABERT-style model (BERT masked LM over overlapping k-mers) and a Geneformer-style model
//! (BERT masked LM over rank-ordered gene tokens), tiny random fixtures made locally with
//! transformers (`tests/fixtures/parity/bio_encoders`), logits compared with torch.

use std::path::PathBuf;

use modeldive_core::Json;
use modeldive_engine::encoder::Encoder;

fn floats(j: Option<&Json>) -> Vec<f32> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length differs");
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn dna_and_gene_encoders_match_torch() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/bio_encoders");
    for name in ["dnabert_tiny", "geneformer_tiny"] {
        let folder = root.join(name);
        let enc = Encoder::open(&folder).unwrap_or_else(|e| panic!("{name}: {e}"));
        let exp = Json::parse(&std::fs::read_to_string(folder.join("expected.json")).unwrap()).unwrap();
        let mut worst = 0f32;
        for row in exp.get("rows").and_then(Json::as_array).unwrap() {
            let text = row.get("text").and_then(Json::as_str).unwrap();
            let ids: Vec<u32> = row.get("ids").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
            let pass = enc.forward(text, None, true).unwrap();
            assert_eq!(pass.encoding.ids, ids, "{name}: ids for {text:?}");
            worst = worst.max(rel(&enc.head_output(&pass).unwrap(), &floats(row.get("logits"))));
            worst = worst.max(rel(pass.states.last().unwrap(), &floats(row.get("last_hidden"))));
        }
        eprintln!("{name}: max relative difference {worst:.2e}");
        assert!(worst < 1e-4, "{name}: {worst}");
    }
}
