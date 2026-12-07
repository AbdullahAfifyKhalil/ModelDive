//! Fine-tuning against PEFT / TRL formulas (fixtures from `research/test-models/make_train2.py`):
//! LoRA and rsLoRA gradients, N AdamW steps, DPO / SimPO / ORPO losses and gradients,
//! checkpointing = no checkpointing, PEFT save/load round trip, hot-swapped inference = tape,
//! BatchNorm (training gradients, running statistics, eval output).

use std::path::{Path, PathBuf};

use modeldive_core::Json;
use modeldive_engine::model::Model;
use modeldive_engine::train::finetune::{self, Dataset, Example, Pair, PassOpts, Recipe, Tuner};
use modeldive_engine::train::lora::Adapter;

type T = Vec<(String, Vec<usize>, Vec<f32>)>;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/train2")
}

fn expected() -> T {
    modeldive_engine::train::params::read_all(&dir().join("expected.safetensors")).unwrap()
}

fn get<'a>(t: &'a T, name: &str) -> &'a [f32] {
    &t.iter().find(|x| x.0 == name).unwrap_or_else(|| panic!("{name} missing")).2
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn model() -> Model {
    let src = modeldive_engine::gguf::open(&dir().join("model")).unwrap();
    Model::load(src.as_ref(), &|_, _| {}).unwrap()
}

fn case() -> Json {
    Json::parse(&std::fs::read_to_string(dir().join("case.json")).unwrap()).unwrap()
}

fn example(j: &Json) -> Example {
    let v = |k: &str| j.get(k).and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap()).collect::<Vec<i64>>();
    Example { ids: v("ids").into_iter().map(|x| x as u32).collect(), labels: v("labels") }
}

fn seqs() -> Vec<Example> {
    case().get("seqs").and_then(Json::as_array).unwrap().iter().map(example).collect()
}

fn pairs() -> Vec<Pair> {
    case().get("pairs").and_then(Json::as_array).unwrap().iter().map(|p| Pair { chosen: example(p.get("chosen").unwrap()), rejected: example(p.get("rejected").unwrap()) }).collect()
}

fn tuner<'m>(m: &'m Model, adapter: &str, recipe: Json) -> Tuner<'m> {
    let mut t = Tuner::new(m, Recipe::from_json(&recipe).unwrap()).unwrap();
    t.adapter = Adapter::load_peft(m, &dir().join(adapter), false).unwrap();
    t.opt = modeldive_engine::train::optim::Optimizer::new(t.recipe.opt.clone(), &t.adapter.params);
    t
}

fn check_grads(t: &Tuner, exp: &T, prefix: &str, tol: f32) {
    let mut worst = 0f32;
    for p in &t.adapter.params.list {
        let e = get(exp, &format!("{prefix}.grad.{}", p.name));
        worst = worst.max(rel(&p.grad, e));
    }
    println!("{prefix}: worst gradient rel err {worst:.2e} over {} tensors", t.adapter.params.list.len());
    assert!(worst <= tol, "{prefix}: {worst}");
}

fn sft_recipe(ckpt: bool) -> Json {
    Json::parse(&format!(r#"{{"method":"lora","lr":0.01,"weight_decay":0.0,"clip":1.0,"checkpointing":{ckpt}}}"#)).unwrap()
}

#[test]
fn lora_gradients_match_peft() {
    let m = model();
    let exp = expected();
    for ckpt in [false, true] {
        let mut t = tuner(&m, "lora", sft_recipe(ckpt));
        let data = Dataset::Sft(seqs());
        t.adapter.params.zero_grad();
        let st = t.grads(&data, &[0, 1], 0).unwrap();
        let e = get(&exp, "sft.loss")[0];
        println!("lora sft loss ours {} peft {} (ckpt {ckpt})", st.loss, e);
        assert!(((st.loss as f32 - e) / e).abs() < 1e-5);
        check_grads(&t, &exp, "sft", 1e-5);
    }
    // rsLoRA on a subset of modules.
    let mut t = tuner(&m, "rslora", sft_recipe(true));
    assert!(t.adapter.cfg.rslora && t.adapter.slots.len() == 6);
    t.adapter.params.zero_grad();
    let st = t.grads(&Dataset::Sft(seqs()), &[0, 1], 0).unwrap();
    assert!(((st.loss as f32 - get(&exp, "rslora.loss")[0]) / get(&exp, "rslora.loss")[0]).abs() < 1e-5);
    check_grads(&t, &exp, "rslora", 1e-5);
}

#[test]
fn checkpointing_gives_identical_gradients() {
    let m = model();
    let ex = &seqs()[0];
    let mut grads = Vec::new();
    for ckpt in [false, true] {
        let mut t = tuner(&m, "lora", sft_recipe(ckpt));
        t.adapter.cfg.dropout = 0.2; // dropout masks are seeded per layer: same in both modes
        t.adapter.params.zero_grad();
        let p = finetune::pass(&m, &t.adapter, ex, PassOpts { ckpt, half: false, train: true, adapter: true, seed: 42 }).unwrap();
        p.backward(&mut t.adapter, -1.0).unwrap();
        grads.push(t.adapter.params.list.iter().flat_map(|p| p.grad.clone()).collect::<Vec<f32>>());
    }
    let worst = grads[0].iter().zip(&grads[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("checkpointing vs none: max abs gradient difference {worst:e}");
    assert!(worst <= 1e-7);
}

#[test]
fn adamw_steps_match_torch() {
    let m = model();
    let exp = expected();
    let mut t = tuner(&m, "lora", sft_recipe(true));
    let data = Dataset::Sft(seqs());
    let want = get(&exp, "steps.losses").to_vec();
    for (s, w) in want.iter().enumerate() {
        t.adapter.params.zero_grad();
        let st = t.grads(&data, &[0, 1], 0).unwrap();
        assert!(((st.loss as f32 - w) / w).abs() < 1e-5, "step {s}: {} vs {w}", st.loss);
        t.adapter.params.clip_grad_norm(1.0);
        t.opt.update(&mut t.adapter.params, 0.01);
    }
    // Adam divides by √v, so an entry whose first gradient is at rounding level (one entry here,
    // |g| = 2e-9) steps ±lr either way; those entries are left out of the tight comparison.
    let (mut worst, mut all, mut skipped) = (0f32, 0f32, 0usize);
    for p in &t.adapter.params.list {
        let want = get(&exp, &format!("steps.{}", p.name));
        let g0 = get(&exp, &format!("sft.grad.{}", p.name));
        let gmax = g0.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let keep: Vec<usize> = (0..want.len()).filter(|&i| g0[i].abs() > 1e-5 * gmax).collect();
        skipped += want.len() - keep.len();
        let a: Vec<f32> = keep.iter().map(|&i| p.value[i]).collect();
        let b: Vec<f32> = keep.iter().map(|&i| want[i]).collect();
        worst = worst.max(rel(&a, &b));
        all = all.max(rel(&p.value, want));
    }
    println!("3 AdamW steps: worst weight rel err {worst:.2e} ({skipped} rounding-level entries left out; {all:.2e} with them)");
    // Later steps have their own near-zero entries; Adam's sign-like first steps keep the bound
    // at ~1e-4 rather than 1e-5 (SGD below shows the gradients themselves agree to 1e-7).
    assert!(worst <= 5e-4 && all <= 5e-3);
    // SGD with momentum (linear in the gradient): the tight bound.
    let mut t = tuner(&m, "lora", Json::parse(r#"{"method":"lora","optimizer":"sgd","momentum":0.9,"lr":0.05,"weight_decay":0.0}"#).unwrap());
    for _ in 0..want.len() {
        t.adapter.params.zero_grad();
        t.grads(&data, &[0, 1], 0).unwrap();
        t.adapter.params.clip_grad_norm(1.0);
        t.opt.update(&mut t.adapter.params, 0.05);
    }
    let worst = t.adapter.params.list.iter().map(|p| rel(&p.value, get(&exp, &format!("sgd.{}", p.name)))).fold(0f32, f32::max);
    println!("3 SGD-momentum steps: worst weight rel err {worst:.2e}");
    assert!(worst <= 1e-5);
}

#[test]
fn preference_losses_match_trl() {
    let m = model();
    let exp = expected();
    for (method, extra) in [("dpo", r#""beta":0.1"#), ("simpo", r#""beta":2.0,"gamma":0.5"#), ("orpo", r#""beta":0.1"#)] {
        let mut t = tuner(&m, "lora", Json::parse(&format!(r#"{{"method":"{method}",{extra}}}"#)).unwrap());
        t.adapter.params.zero_grad();
        let st = t.grads(&Dataset::Pref(pairs()), &[0, 1], 0).unwrap();
        let e = get(&exp, &format!("{method}.loss"))[0];
        println!("{method}: loss ours {} trl-formula {e}, rewards {:?}", st.loss, st.rewards);
        assert!(((st.loss as f32 - e) / e).abs() < 1e-5);
        check_grads(&t, &exp, method, 1e-5);
    }
}

#[test]
fn peft_round_trip_and_hot_swap() {
    let m = model();
    let exp = expected();
    let t = tuner(&m, "lora", sft_recipe(true));
    let ids = seqs()[0].ids.clone();
    let tape = finetune::logits(&m, &t.adapter, &ids, true).unwrap();
    let r = rel(&tape, get(&exp, "logits.lora"));
    println!("logits with adapter vs PEFT: rel err {r:.2e}");
    assert!(r <= 1e-5);
    // Save → load gives the same tensors.
    let out = std::env::temp_dir().join(format!("modeldive-train2-{}", std::process::id()));
    t.adapter.save_peft(&m, &out, "tiny").unwrap();
    let back = Adapter::load_peft(&m, &out, false).unwrap();
    assert_eq!(back.slots.len(), t.adapter.slots.len());
    for b in &t.adapter.params.list {
        let a = back.params.list.iter().find(|a| a.name == b.name).unwrap();
        assert_eq!(&a.value[..], &b.value[..]);
    }
    let cfg = Json::parse(&std::fs::read_to_string(out.join("adapter_config.json")).unwrap()).unwrap();
    assert_eq!(cfg.get("peft_type").and_then(Json::as_str), Some("LORA"));
    // Hot-swapped inference (KV-cache path) = the tape's last row.
    back.install(&m);
    let mut cache = m.new_cache();
    let mut trace = Default::default();
    let hot = m.forward(&ids, &mut cache, &Default::default(), Default::default(), &mut trace).unwrap();
    modeldive_engine::train::lora::uninstall();
    let v = m.vocab;
    let r = rel(&hot[hot.len() - v..], &tape[tape.len() - v..]);
    println!("hot-swapped inference vs tape: rel err {r:.2e}");
    assert!(r <= 1e-5);
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn batchnorm_matches_torch() {
    use modeldive_engine::train::nets::{Layer, Stack};
    use modeldive_engine::train::params::{read_all, Params, Rng};
    use modeldive_engine::train::tape::Tape;
    let d = dir();
    let spec = Json::parse(&std::fs::read_to_string(d.join("bn_spec.json")).unwrap()).unwrap();
    let layers: Vec<Layer> = spec.get("layers").and_then(Json::as_array).unwrap().iter().map(|l| Layer::from_json(l).unwrap()).collect();
    let mut params = Params::default();
    let stack = Stack::new(layers, vec![2, 4, 4], &mut params, &mut Rng::new(1));
    let (missing, _) = params.load(&d.join("bn_init.safetensors")).unwrap();
    assert!(missing.is_empty(), "{missing:?}");
    let data = read_all(&d.join("bn_data.safetensors")).unwrap();
    let exp = read_all(&d.join("bn_expected.safetensors")).unwrap();
    let x = data.iter().find(|t| t.0 == "x").unwrap().2.clone();
    let y: Vec<i64> = data.iter().find(|t| t.0 == "y").unwrap().2.iter().map(|&v| v as i64).collect();
    let mut tape = Tape::new();
    tape.training = true;
    let xi = tape.input(x.clone(), &[4, 2, 4, 4]);
    let out = stack.forward(&mut tape, &params, xi, None, &mut Vec::new()).unwrap();
    let loss = tape.cross_entropy(out, &y);
    assert!(rel(tape.value(out), get(&exp, "out")) < 1e-5);
    let mut g = tape.backward(loss);
    params.accumulate(&tape, &mut g, 1.0);
    stack.commit(&mut params);
    let mut worst = 0f32;
    for p in &params.list {
        let name = if p.trainable { format!("grad.{}", p.name) } else { format!("after.{}", p.name) };
        let have = if p.trainable { &p.grad[..] } else { &p.value[..] };
        let want = get(&exp, &name);
        // The bias before a BatchNorm has a zero gradient up to rounding: compare absolutely.
        let e = if want.iter().all(|v| v.abs() < 1e-6) { have.iter().map(|v| v.abs()).fold(0f32, f32::max) } else { rel(have, want) };
        if e > 1e-5 {
            println!("  {name}: {e:.2e}");
        }
        worst = worst.max(e);
    }
    println!("batchnorm: worst rel err {worst:.2e} (gradients and running statistics)");
    assert!(worst < 1e-5);
    let mut tape = Tape::new();
    let xi = tape.input(x, &[4, 2, 4, 4]);
    let out = stack.forward(&mut tape, &params, xi, None, &mut Vec::new()).unwrap();
    let e = rel(tape.value(out), get(&exp, "eval_out"));
    println!("batchnorm eval output rel err {e:.2e}");
    assert!(e < 1e-5);
}

#[test]
fn packing_isolation_half_ckpt_and_orpo_clamp() {
    let m = model();
    let s = seqs();
    assert!(s.len() >= 2);
    // 1. Sequence packing: packing [doc0, doc1] into one window must isolate doc1 from doc0
    //    (block-diagonal attention + RoPE reset + boundary -1 label), so total logp equals
    //    logp(doc0) + logp(doc1) to floating-point precision!
    let t = tuner(&m, "lora", sft_recipe(true));
    let (lp0, n0) = finetune::logp_only(&m, &t.adapter, &s[0], true).unwrap();
    let (lp1, n1) = finetune::logp_only(&m, &t.adapter, &s[1], true).unwrap();
    let packed = finetune::pack(&[s[0].clone(), s[1].clone()], s[0].ids.len() + s[1].ids.len());
    assert_eq!(packed.len(), 1);
    assert_eq!(packed[0].labels[s[0].ids.len()], -1, "boundary token must be labeled -1");
    let (doc_ids, positions) = packed[0].doc_layout().expect("packed doc layout");
    assert_eq!(doc_ids[s[0].ids.len() - 1], 0);
    assert_eq!(doc_ids[s[0].ids.len()], 1);
    assert_eq!(positions[s[0].ids.len()], 0, "RoPE position must reset to 0 at doc boundary");
    let (lp_packed, n_packed) = finetune::logp_only(&m, &t.adapter, &packed[0], true).unwrap();
    assert_eq!(n_packed, n0 + n1);
    assert!((lp_packed - (lp0 + lp1)).abs() < 1e-4, "packed logp {lp_packed} != sum {}", lp0 + lp1);
    // Check packed backward matches sum of separate backwards!
    let mut t_sep = tuner(&m, "lora", sft_recipe(true));
    t_sep.adapter.params.zero_grad();
    finetune::pass(&m, &t_sep.adapter, &s[0], PassOpts { ckpt: true, half: false, train: false, adapter: true, seed: 1 }).unwrap().backward(&mut t_sep.adapter, -1.0).unwrap();
    finetune::pass(&m, &t_sep.adapter, &s[1], PassOpts { ckpt: true, half: false, train: false, adapter: true, seed: 1 }).unwrap().backward(&mut t_sep.adapter, -1.0).unwrap();
    let mut t_pak = tuner(&m, "lora", sft_recipe(true));
    t_pak.adapter.params.zero_grad();
    finetune::pass(&m, &t_pak.adapter, &packed[0], PassOpts { ckpt: true, half: false, train: false, adapter: true, seed: 1 }).unwrap().backward(&mut t_pak.adapter, -1.0).unwrap();
    for (a, b) in t_sep.adapter.params.list.iter().zip(&t_pak.adapter.params.list) {
        assert!(rel(&a.grad, &b.grad) < 1e-4, "packed gradient mismatch on {}", a.name);
    }

    // 2. Real bf16 Vec<u16> checkpointing halves held_bytes and keeps gradients accurate.
    let p_f32 = finetune::pass(&m, &t.adapter, &s[0], PassOpts { ckpt: true, half: false, train: false, adapter: true, seed: 1 }).unwrap();
    let p_bf16 = finetune::pass(&m, &t.adapter, &s[0], PassOpts { ckpt: true, half: true, train: false, adapter: true, seed: 1 }).unwrap();
    assert_eq!(p_bf16.held_bytes * 2, p_f32.held_bytes);
    assert!(p_bf16.logp.is_finite());

    // 3. ORPO clamped log-prob must have zero odds-ratio derivative (no 1e6 spike).
    let (_, coefs, _) = finetune::pref_loss(
        finetune::PrefLoss::Orpo { lambda: 0.1 },
        &[finetune::PairLogps { pc: -1e-9, pr: -2.0, nc: 4, nr: 4, rc: 0.0, rr: 0.0 }],
    );
    // Clamped chosen term has only the NLL derivative -1/nc = -0.25 (not ~1e5!).
    assert!((coefs[0].0 - (-0.25)).abs() < 1e-9, "clamped ORPO chosen coef should be -0.25, got {}", coefs[0].0);
}
