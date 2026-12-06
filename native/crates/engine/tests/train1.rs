//! Training engine against PyTorch: gradients of tiny models (≤1e-4 relative) and weights after
//! N optimiser steps (≤1e-5), from fixtures written by `research/test-models/make_train1.py`.

use std::path::{Path, PathBuf};

use modeldive_core::Json;
use modeldive_engine::train::optim::Schedule;
use modeldive_engine::train::run::{Control, Data, Examples, Recipe, Task, Trainer};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/train1")
}

fn tensors(p: &Path) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    modeldive_engine::train::params::read_all(p).unwrap()
}

fn get<'a>(t: &'a [(String, Vec<usize>, Vec<f32>)], name: &str) -> &'a (String, Vec<usize>, Vec<f32>) {
    t.iter().find(|x| x.0 == name).unwrap_or_else(|| panic!("{name} missing"))
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn load_case(name: &str) -> (Json, Json, Trainer, Vec<(String, Vec<usize>, Vec<f32>)>, Vec<(String, Vec<usize>, Vec<f32>)>) {
    let d = dir().join(name);
    let spec = Json::parse(&std::fs::read_to_string(d.join("spec.json")).unwrap()).unwrap();
    let case = Json::parse(&std::fs::read_to_string(d.join("case.json")).unwrap()).unwrap();
    let task = match case.get("task").and_then(Json::as_str).unwrap() {
        "language" => Task::Language,
        "regress" => Task::Regress,
        _ => Task::Classify,
    };
    let recipe = case.get("recipe").map(|r| Recipe::from_json(r).unwrap()).unwrap_or_default();
    let mut t = Trainer::new(&spec, recipe, task).unwrap();
    let missing = t.load_weights(&d.join("init.safetensors")).unwrap();
    assert!(missing.is_empty(), "{name}: weights missing from the fixture: {missing:?}");
    (spec, case, t, tensors(&d.join("data.safetensors")), tensors(&d.join("expected.safetensors")))
}

fn examples(spec: &Json, data: &[(String, Vec<usize>, Vec<f32>)], seq: Option<usize>) -> Examples {
    if let Some((_, s, v)) = data.iter().find(|x| x.0 == "ids" || x.0 == "tokens") {
        let t = seq.unwrap_or(s[1] - 1);
        return Examples { tokens: v.iter().map(|&f| f as u32).collect(), shape: vec![t], n: s[0], ..Default::default() };
    }
    let (_, xs, x) = get(data, "x");
    let (_, _, y) = get(data, "y");
    let shape: Vec<usize> = spec.get("input").and_then(Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
    let regress = y.len() != xs[0];
    Examples { x: x.clone(), shape, y: if regress { Vec::new() } else { y.iter().map(|&v| v as i64).collect() }, yf: if regress { y.clone() } else { Vec::new() }, tokens: Vec::new(), n: xs[0] }
}

#[test]
fn gradients_match_pytorch() {
    let mut worst_all = 0f32;
    for name in ["mlp", "cnn", "cnn_pool", "conv1d", "lstm", "gru", "rnn", "regress", "decoder", "decoder_tied"] {
        let (spec, _, mut t, data, exp) = load_case(name);
        let ex = examples(&spec, &data, None);
        let idx: Vec<usize> = (0..ex.n).collect();
        let loss = t.grads(&ex, &idx).unwrap();
        let want = get(&exp, "loss").2[0];
        assert!((loss - want).abs() <= 1e-5 * want.abs().max(1.0), "{name}: loss {loss} vs torch {want}");
        let mut worst = 0f32;
        for p in &t.params.list {
            let g = &get(&exp, &format!("grad.{}", p.name)).2;
            let e = rel(&p.grad, g);
            assert!(e <= 1e-4, "{name}: gradient of {} differs by {e:.2e}", p.name);
            worst = worst.max(e);
        }
        println!("{name:<14} loss {loss:.6} (torch {want:.6})  worst gradient rel err {worst:.2e}");
        worst_all = worst_all.max(worst);
    }
    println!("all cases: worst gradient rel err {worst_all:.2e}");
}

#[test]
fn optimiser_runs_match_pytorch() {
    for name in ["opt_sgd", "opt_nesterov", "opt_sgd_plain", "opt_adam", "opt_adamw", "opt_lion", "opt_decoder"] {
        let (spec, case, mut t, data, exp) = load_case(name);
        let seq = case.get("seq").and_then(Json::as_i64).map(|v| v as usize);
        let ex = examples(&spec, &data, seq);
        t.recipe.eval_every = 0;
        t.recipe.sample_every = 0;
        let data = Data { task: Some(t.task), train: ex, classes: 3, ..Default::default() };
        let mut losses = Vec::new();
        t.run(&data, &Control::default(), &mut |e| {
            if let modeldive_engine::train::run::Event::Step(s) = e {
                losses.push(s.loss)
            }
        })
        .unwrap();
        let want = &get(&exp, "losses").2;
        assert_eq!(losses.len(), want.len(), "{name}: {} steps vs torch {}", losses.len(), want.len());
        let le = rel(&losses, want);
        let mut worst = 0f32;
        for p in &t.params.list {
            let w = &get(&exp, &format!("final.{}", p.name)).2;
            let e = rel(&p.value, w);
            assert!(e <= 1e-5, "{name}: {} after {} steps differs by {e:.2e}", p.name, losses.len());
            worst = worst.max(e);
        }
        assert!(le <= 1e-5, "{name}: loss curve differs by {le:.2e}");
        println!("{name:<14} {} steps  final-weight rel err {worst:.2e}  loss-curve rel err {le:.2e}", losses.len());
    }
}

#[test]
fn checkpoint_resume_continues_exactly() {
    let (spec, case, mut a, data, _) = load_case("opt_adam");
    let ex = examples(&spec, &data, None);
    let data = Data { task: Some(Task::Classify), train: ex, classes: 3, ..Default::default() };
    let tmp = std::env::temp_dir().join(format!("modeldive-train1-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    // Run A straight through; run B stops after 4 steps, is saved, resumed, and finishes.
    a.recipe.eval_every = 0;
    a.run(&data, &Control::default(), &mut |_| {}).unwrap();
    let (_, _, mut b, _, _) = load_case("opt_adam");
    let _ = case;
    b.recipe.eval_every = 0;
    let stop = Control::default();
    b.run(&data, &stop, &mut |e| {
        if let modeldive_engine::train::run::Event::Step(s) = e {
            if s.step == 4 {
                stop.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    })
    .unwrap();
    let ck = tmp.join("b.safetensors");
    b.save(&ck).unwrap();
    let mut c = Trainer::resume(&ck).unwrap();
    c.recipe.eval_every = 0;
    assert_eq!(c.step, 4);
    c.run(&data, &Control::default(), &mut |_| {}).unwrap();
    for (pa, pc) in a.params.list.iter().zip(&c.params.list) {
        let e = rel(&pc.value, &pa.value);
        assert!(e <= 1e-6, "{} after resume differs by {e:.2e}", pa.name);
    }
    assert_eq!(Schedule::Cosine.factor(0, 2, 10), 0.0);
    let _ = std::fs::remove_dir_all(&tmp);
}
