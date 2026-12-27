//! Model editing against torch references (`research/test-models/make_edit.py`): every edit of
//! the recipe written to a copy and reloaded gives transformers' logits for the torch-edited model;
//! the runtime preview gives the same where it is exact; ROME / MEMIT closed forms match
//! `torch.linalg.solve`; control vectors round-trip through llama.cpp's GGUF layout.

use std::path::{Path, PathBuf};

use modeldive_core::Json;
use modeldive_engine::edit::{self, eval, rome};
use modeldive_engine::model::Controls;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/edit")
}

fn expected() -> Box<dyn modeldive_core::Source> {
    modeldive_engine::gguf::open(&fixtures().join("expected.safetensors")).unwrap()
}

fn tensor(s: &dyn modeldive_core::Source, name: &str) -> Vec<f32> {
    let t = s.info(name).unwrap();
    s.read_range(name, 0, t.numel()).unwrap()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("modeldive-edit-{}-{name}", std::process::id()));
    std::fs::remove_dir_all(&d).ok();
    d
}

fn cases() -> Json {
    Json::parse(&std::fs::read_to_string(fixtures().join("cases.json")).unwrap()).unwrap()
}

fn seqs(c: &Json) -> Vec<Vec<u32>> {
    c.get("seqs").unwrap().as_array().unwrap().iter().map(|s| s.as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect()).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn model_logits(m: &modeldive_engine::model::Model, seqs: &[Vec<u32>], c: &Controls) -> Vec<f32> {
    seqs.iter().flat_map(|s| eval::logits(m, s, c).unwrap()).collect()
}

fn recipe(case: &Json) -> Json {
    let model = fixtures().join("model").to_string_lossy().to_string();
    let text = case.get("edits").unwrap().to_compact().replace("\"@model\"", &format!("{model:?}"));
    let mut r = Json::object();
    r.insert("edits", Json::parse(&text).unwrap());
    r.insert("evaluate", false);
    r.insert("calibration_windows", 4i64);
    r
}

#[test]
fn edited_copies_match_torch() {
    let c = cases();
    let e = expected();
    let seqs = seqs(&c);
    let src = fixtures().join("model");
    let loaded = eval::Loaded::load(&src).unwrap();
    let lm = loaded.lm();
    let base = model_logits(lm.model, &seqs, &Controls::default());
    assert!(max_diff(&base, &tensor(e.as_ref(), "base")) < 1e-4, "base logits");
    let exact_preview = ["remove", "keep_heads", "zero_heads", "steer_bias", "steer_llama", "ablate", "add_dir"];
    for case in c.get("cases").unwrap().as_array().unwrap() {
        let name = case.get("name").unwrap().as_str().unwrap();
        let r = recipe(case);
        let resolved = edit::resolve(&lm, &r, &|_, _| {}).unwrap();
        let out = tmp(name);
        edit::apply(&src, &out, &resolved, &r, &|_, _| {}).unwrap();
        let after = eval::Loaded::load(&out).unwrap();
        let got = model_logits(&after.model, &seqs, &Controls::default());
        let want = tensor(e.as_ref(), name);
        let d = max_diff(&got, &want);
        println!("{name}: copy max |Δlogit| = {d:.2e}");
        assert!(d < 1e-4, "{name}: edited copy differs from torch by {d}");
        if exact_preview.contains(&name) {
            let (ctrl, adapters, not) = edit::preview_controls(&lm, &resolved.steps);
            assert!(adapters.is_empty() && not.is_empty(), "{name}: preview should be exact");
            let p = model_logits(lm.model, &seqs, &ctrl);
            let d = max_diff(&p, &want);
            println!("{name}: preview max |Δlogit| = {d:.2e}");
            assert!(d < 1e-4, "{name}: runtime preview differs by {d}");
        }
        std::fs::remove_dir_all(&out).ok();
    }
}

#[test]
fn rome_and_memit_closed_forms_match_torch() {
    let c = cases();
    let e = expected();
    let k_samples = tensor(e.as_ref(), "rome_K");
    let k = tensor(e.as_ref(), "rome_k");
    let resid = tensor(e.as_ref(), "rome_resid");
    let m = k.len();
    let n = k_samples.len() / m;
    let ridge = c.get("ridge").unwrap().as_f64().unwrap();
    let moment = rome::Moment::new(k_samples, n, m, ridge);
    let (u, v) = rome::rome_update(&moment, &k, &resid);
    let dw: Vec<f32> = u.iter().flat_map(|a| v.iter().map(move |b| a * b)).collect();
    let want = tensor(e.as_ref(), "rome_dw");
    let d = max_diff(&dw, &want);
    println!("ROME ΔW max diff {d:.2e}");
    assert!(d < 1e-5, "ROME update differs by {d}");
    let keys = tensor(e.as_ref(), "memit_keys");
    let r = tensor(e.as_ref(), "memit_R");
    let edits = keys.len() / m;
    let hidden = r.len() / edits;
    let (b, a) = rome::memit_update(&moment, &keys, &r, edits, hidden, c.get("lambda").unwrap().as_f64().unwrap());
    let mut dw = vec![0f32; hidden * m];
    for i in 0..hidden {
        for j in 0..m {
            dw[i * m + j] = (0..edits).map(|t| b[i * edits + t] * a[t * m + j]).sum();
        }
    }
    let d = max_diff(&dw, &tensor(e.as_ref(), "memit_dw"));
    println!("MEMIT ΔW max diff {d:.2e}");
    assert!(d < 1e-5, "MEMIT update differs by {d}");
}

#[test]
fn control_vector_round_trips() {
    let out = tmp("cvec").join("v.gguf");
    let v: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.0).collect();
    edit::steer::write_control_vector(&out, "qwen2", 4, &[(1, v.clone())]).unwrap();
    let src = modeldive_core::open(&out).unwrap();
    let back = modeldive_engine::inspect::read_control_vector(src.as_ref()).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].0, 1);
    assert_eq!(back[0].1, v);
    std::fs::remove_dir_all(out.parent().unwrap()).ok();
}

#[test]
fn edits_refuse_to_overwrite_the_original() {
    let src = fixtures().join("model");
    let loaded = eval::Loaded::load(&src).unwrap();
    let lm = loaded.lm();
    let r = Json::parse(r#"{"edits":[{"kind":"remove_layers","layers":[1]}],"evaluate":false}"#).unwrap();
    let resolved = edit::resolve(&lm, &r, &|_, _| {}).unwrap();
    assert!(edit::apply(&src, &src, &resolved, &r, &|_, _| {}).is_err());
}

#[test]
fn rome_edit_on_the_tiny_model_moves_the_target() {
    // Not a parity check: the whole ROME pipeline (key, optimisation, update) runs and the copy
    // prefers the new object.
    let src = fixtures().join("model");
    let loaded = eval::Loaded::load(&src).unwrap();
    let lm = loaded.lm();
    let r = Json::parse(r#"{"edits":[{"kind":"rome","prompt":"the cat sat on {} and","subject":"the mat","target":" sun","true_target":" the","layer":1,"steps":40,"lr":0.2,"weight_decay":0,"kl_factor":0,"clamp":40,"c_tokens":256}],"evaluate":false,"calibration_windows":4}"#).unwrap();
    let resolved = edit::resolve(&lm, &r, &|_, _| {}).unwrap();
    let rep = &resolved.reports[0];
    let p0 = rep.at(&["before", "p_new"]).and_then(Json::as_f64).unwrap();
    let p1 = rep.at(&["after", "p_new"]).and_then(Json::as_f64).unwrap();
    println!("tiny ROME p(new) {p0:.4} → {p1:.4} {}", rep.to_compact());
    assert!(p1 > p0 * 2.0, "{p0} → {p1}");
    let out = tmp("rome");
    edit::apply(&src, &out, &resolved, &r, &|_, _| {}).unwrap();
    let after = eval::Loaded::load(&out).unwrap();
    let req = rome::Request::from_json(r.get("edits").unwrap().as_array().unwrap().first().unwrap()).unwrap();
    let on_copy = rome::fact_scores(&after.model, &after.tok, &req, " the", &Controls::default()).unwrap();
    let pc = on_copy.get("p_new").and_then(Json::as_f64).unwrap();
    assert!((pc - p1).abs() < 1e-4 * p1.max(1e-3), "copy {pc} vs preview {p1}");
    std::fs::remove_dir_all(&out).ok();
}

/// What the page tries on the loaded model is what the saved copy does.
#[test]
fn a_brushed_cut_does_the_same_in_the_copy_as_in_the_try() {
    use modeldive_engine::edit::room::{Cut, Healthy, Tool};
    let seqs = seqs(&cases());
    let src = fixtures().join("model");
    let loaded = eval::Loaded::load(&src).unwrap();
    let (n, d) = (loaded.model.layers(), loaded.model.hidden);
    let dirs: Vec<Vec<f32>> = (0..n).map(|l| (0..d).map(|i| ((i * 7 + l * 3) % 11) as f32 * 0.02 - 0.1).collect()).collect();
    let base = Cut { dirs, from: n / 2, centre: 1.0, radius: 1.0, strength: 0.8, attention: true, mlp: true, ..Default::default() };
    let healthy = Healthy::new(&loaded.model, seqs.clone()).unwrap();
    let none = healthy.harm(&loaded.model, &Controls::default()).unwrap();
    assert!(none.kl < 1e-9 && none.same == 1.0 && (none.perplexity - healthy.perplexity).abs() < 1e-6);
    let cuts = [
        ("both", base.clone()),
        ("attention", Cut { mlp: false, ..base.clone() }),
        ("mlp", Cut { attention: false, strength: 2.0, ..base.clone() }),
        ("push", Cut { tool: Tool::Push, strength: 3.0, ..base.clone() }),
        ("off", Cut { off: vec![0], ..base.clone() }),
    ];
    let plain = model_logits(&loaded.model, &seqs, &Controls::default());
    let mut seen: Vec<Vec<f32>> = vec![plain];
    for (name, cut) in cuts {
        let tried = model_logits(&loaded.model, &seqs, &cut.controls());
        assert!(seen.iter().all(|s| max_diff(s, &tried) > 1e-4), "{name}: changed nothing new");
        let out = tmp(&format!("room-{name}"));
        let r = edit::Resolved { steps: cut.steps(), reports: Vec::new() };
        edit::apply(&src, &out, &r, &Json::object(), &|_, _| {}).unwrap();
        let copy = eval::Loaded::load(&out).unwrap();
        let diff = max_diff(&model_logits(&copy.model, &seqs, &Controls::default()), &tried);
        assert!(diff < 1e-4, "{name}: the copy differs from the try by {diff}");
        assert!(healthy.harm(&loaded.model, &cut.controls()).unwrap().kl > 0.0);
        seen.push(tried);
        std::fs::remove_dir_all(&out).ok();
    }
}
