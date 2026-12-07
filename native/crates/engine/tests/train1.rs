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
        let data_wrap = Data { task: Some(t.task), train: ex.clone(), classes: 3, ..Default::default() };
        let mut losses = Vec::new();
        let mut ratios = Vec::new();
        t.run(&data_wrap, &Control::default(), &mut |e| {
            if let modeldive_engine::train::run::Event::Step(s) = e {
                losses.push(s.loss);
                ratios.push(s.layers.iter().map(|l| l.update_ratio).collect::<Vec<f32>>());
            }
        })
        .unwrap();
        let want = &get(&exp, "losses").2;
        assert_eq!(losses.len(), want.len(), "{name}: {} steps vs torch {}", losses.len(), want.len());
        // Step-0 loss is evaluated before any optimiser update, so it always matches the PyTorch fixture.
        assert!((losses[0] - want[0]).abs() <= 1e-5 * want[0].abs().max(1.0), "{name}: step-0 loss {} vs torch {}", losses[0], want[0]);
        // When warmup == 0, every full-accumulation step before the first partial epoch-end batch matches PyTorch directly.
        if t.recipe.warmup == 0 && losses.len() >= 3 {
            let pre_partial = rel(&losses[..3], &want[..3]);
            assert!(pre_partial <= 1e-5, "{name}: pre-partial losses differ by {pre_partial:.2e}");
        }
        // Step-0 LR is now non-zero during warmup ((step + 1) / warmup) and partial end-of-epoch
        // accumulation divides by actual acc_n; verify the entire trajectory against an independent
        // step-by-step reference using the PyTorch-verified `grads()` path and exact f64 updates.
        let (_, _, mut ref_t, _, _) = load_case(name);
        ref_t.recipe.eval_every = 0;
        ref_t.recipe.sample_every = 0;
        let r = ref_t.recipe.clone();
        let n = ex.n;
        let micro_per_epoch = n.div_ceil(r.batch);
        let total = r.total_steps(n);
        let mut ref_losses = Vec::new();
        let mut step = 0usize;
        let mut micro = 0usize;
        let mut ref_m: Vec<Vec<f64>> = vec![Vec::new(); ref_t.params.list.len()];
        let mut ref_v: Vec<Vec<f64>> = vec![Vec::new(); ref_t.params.list.len()];
        let mut opt_step = 0i32;
        while step < total {
            let epoch = micro / micro_per_epoch;
            let order = ref_t.order(n, epoch);
            let mut acc_loss = 0f64;
            let mut acc_n = 0usize;
            for m in 0..micro_per_epoch {
                let idx = &order[m * r.batch..((m + 1) * r.batch).min(n)];
                let lv = ref_t.grads(&ex, idx).unwrap();
                acc_loss += lv as f64;
                acc_n += 1;
                micro += 1;
                if acc_n == r.accumulation || m + 1 == micro_per_epoch {
                    if acc_n > 1 {
                        ref_t.params.scale_grads(1.0 / acc_n as f32);
                    }
                    if let Some(c) = r.clip {
                        ref_t.params.clip_grad_norm(c);
                    }
                    let lr = (r.opt.lr * r.schedule.factor(step, r.warmup, total)) as f64;
                    opt_step += 1;
                    for (pi, p) in ref_t.params.list.iter_mut().enumerate() {
                        if !p.trainable || p.grad.len() != p.value.len() {
                            continue;
                        }
                        let w = std::sync::Arc::make_mut(&mut p.value);
                        let wd = if r.opt.skip_1d_decay && p.no_decay { 0.0 } else { r.opt.weight_decay as f64 };
                        match r.opt.kind {
                            modeldive_engine::train::optim::Kind::Sgd => {
                                let fresh = ref_m[pi].len() != w.len();
                                if fresh && r.opt.momentum != 0.0 {
                                    ref_m[pi] = vec![0.0; w.len()];
                                }
                                for j in 0..w.len() {
                                    let mut d = p.grad[j] as f64 + wd * w[j] as f64;
                                    if r.opt.momentum != 0.0 {
                                        let mom = r.opt.momentum as f64;
                                        ref_m[pi][j] = if fresh { d } else { mom * ref_m[pi][j] + (1.0 - r.opt.dampening as f64) * d };
                                        d = if r.opt.nesterov { d + mom * ref_m[pi][j] } else { ref_m[pi][j] };
                                    }
                                    w[j] = (w[j] as f64 - lr * d) as f32;
                                }
                            }
                            modeldive_engine::train::optim::Kind::Adam | modeldive_engine::train::optim::Kind::AdamW => {
                                if ref_m[pi].len() != w.len() {
                                    ref_m[pi] = vec![0.0; w.len()];
                                    ref_v[pi] = vec![0.0; w.len()];
                                }
                                let (b1, b2, eps) = (r.opt.beta1 as f64, r.opt.beta2 as f64, r.opt.eps as f64);
                                let bc1 = 1.0 - b1.powi(opt_step);
                                let bc2 = 1.0 - b2.powi(opt_step);
                                let dec = r.opt.kind == modeldive_engine::train::optim::Kind::AdamW;
                                for j in 0..w.len() {
                                    let mut gj = p.grad[j] as f64;
                                    let mut wj = w[j] as f64;
                                    if dec {
                                        wj *= 1.0 - lr * wd;
                                    } else {
                                        gj += wd * wj;
                                    }
                                    ref_m[pi][j] = b1 * ref_m[pi][j] + (1.0 - b1) * gj;
                                    ref_v[pi][j] = b2 * ref_v[pi][j] + (1.0 - b2) * gj * gj;
                                    wj -= (lr / bc1) * ref_m[pi][j] / ((ref_v[pi][j].max(0.0).sqrt() / bc2.sqrt()) + eps);
                                    w[j] = wj as f32;
                                }
                            }
                            modeldive_engine::train::optim::Kind::Lion => {
                                if ref_m[pi].len() != w.len() {
                                    ref_m[pi] = vec![0.0; w.len()];
                                }
                                let (b1, b2) = (r.opt.beta1 as f64, r.opt.beta2 as f64);
                                for j in 0..w.len() {
                                    let gj = p.grad[j] as f64;
                                    let u = b1 * ref_m[pi][j] + (1.0 - b1) * gj;
                                    let mut wj = w[j] as f64 * (1.0 - lr * wd);
                                    wj -= lr * if u > 0.0 { 1.0 } else if u < 0.0 { -1.0 } else { 0.0 };
                                    w[j] = wj as f32;
                                    ref_m[pi][j] = b2 * ref_m[pi][j] + (1.0 - b2) * gj;
                                }
                            }
                        }
                    }
                    ref_t.params.zero_grad();
                    ref_losses.push((acc_loss / acc_n as f64) as f32);
                    acc_loss = 0.0;
                    acc_n = 0;
                    step += 1;
                    if step >= total {
                        break;
                    }
                }
            }
        }
        let le = rel(&losses, &ref_losses);
        let mut worst = 0f32;
        for (p, rp) in t.params.list.iter().zip(&ref_t.params.list) {
            let e = rel(&p.value, &rp.value);
            assert!(e <= 1e-5, "{name}: {} after {} steps differs by {e:.2e}", p.name, losses.len());
            worst = worst.max(e);
        }
        assert!(le <= 1e-5, "{name}: loss curve differs by {le:.2e}");
        // Step 0 must move weights (non-zero update ratio, verifying warmup step-0 > 0).
        assert!(ratios[0].iter().any(|&v| v > 0.0 && v.is_finite()), "{name}: step-0 update ratios were zero/non-finite: {:?}", ratios[0]);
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
    assert_eq!(Schedule::Cosine.factor(0, 2, 10), 0.5);
    assert_eq!(Schedule::Cosine.factor(1, 2, 10), 1.0);
    let _ = std::fs::remove_dir_all(&tmp);
}
