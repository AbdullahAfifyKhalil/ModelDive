//! Runners round 18: recommenders (every load path kept in the repo) and NomicBERT / JinaBERT v2
//! embedders (safetensors and GGUF) against the torch references in
//! research/test-models/runners18_ref (fixtures from make_runners18.py).

use std::path::{Path, PathBuf};

use modeldive_core::Json;
use modeldive_engine::rec::Query;
use modeldive_engine::rec_data::RecData;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runners18")
}

fn nums(j: Option<&Json>) -> Vec<f64> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).collect()
}

fn ids(s: &str) -> Vec<usize> {
    s.split(',').filter_map(|x| x.parse().ok()).collect()
}

#[test]
fn recommenders_match_torch() {
    let mut checked = 0;
    for entry in std::fs::read_dir(fixtures()).unwrap().flatten() {
        let dir = entry.path();
        if !dir.file_name().unwrap().to_string_lossy().starts_with("rec_") {
            continue;
        }
        let exp = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
        let data = RecData::open(&dir.join("data.json")).unwrap();
        for path in exp.get("paths").and_then(Json::as_array).unwrap() {
            let file = dir.join(path.as_str().unwrap());
            let rec = modeldive_engine::rec_load::open(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            for case in exp.get("cases").and_then(Json::as_array).unwrap() {
                let args: Vec<&str> = case.get("args").and_then(Json::as_array).unwrap().iter().filter_map(Json::as_str).collect();
                let get = |k: &str| args.iter().find_map(|a| a.strip_prefix(&format!("{k}=")));
                let history = get("history").map(ids).unwrap_or_default();
                let mut seen = get("seen").map(ids).unwrap_or_default();
                seen.extend(&history);
                let q = Query { user: get("user").and_then(|v| v.parse().ok()), history };
                let s = rec.score_all(&q, Some(&data)).unwrap();
                let want = nums(case.get("scores"));
                let worst = s.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
                assert!(worst < 1e-4, "{}: scores differ by {worst}", file.display());
                let k = get("k").and_then(|v| v.parse().ok()).unwrap_or(5);
                let top: Vec<usize> = rec.top(&s, k, &seen).iter().map(|t| t.0).collect();
                let want_top: Vec<usize> = nums(case.get("top")).iter().map(|&v| v as usize).collect();
                assert_eq!(top, want_top, "{}", file.display());
                if let (Some(parts), false) = (case.get("explain"), file.extension().is_some_and(|e| e == "onnx")) {
                    let e = rec.explain(&q, 7, Some(&data)).unwrap();
                    let want = nums(Some(parts));
                    assert_eq!(e.parts.len(), want.len());
                    for (p, w) in e.parts.iter().zip(&want) {
                        assert!((p.value as f64 - w).abs() < 1e-4, "{}: part {} {} vs {w}", file.display(), p.name, p.value);
                    }
                }
                checked += 1;
            }
        }
    }
    assert!(checked >= 40, "only {checked} cases");
}

#[test]
fn nomic_and_jina_embed_like_torch() {
    for name in ["nomic_embed", "jina_embed", "gguf_nomic_embed", "gguf_jina_embed"] {
        let dir = fixtures().join(name);
        let model = if dir.join("model.gguf").exists() { dir.join("model.gguf") } else { dir.clone() };
        let enc = modeldive_engine::encoder::Encoder::open(&model).unwrap();
        let exp = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
        for row in exp.get("rows").and_then(Json::as_array).unwrap() {
            let got = enc.embed(row.get("text").and_then(Json::as_str).unwrap()).unwrap();
            let want = nums(row.get("pooled"));
            let worst = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
            assert!(worst < 1e-4, "{name}: {worst}");
        }
    }
}
