//! The Math view's derived equations reproduce the engine's numbers: every stage of a block
//! computed from the equations (our own loops) against the engine's trace, for a dense LLM, a
//! Mamba SSM, a mixture of experts (made in the test) and Qwen2.5-1.5B layer 0
//! (ignored by default); ViT patch embedding against the engine and torch; the wav2vec 2.0 front
//! end against torch; diffusion schedules; the optimiser step against `train::optim`; physics
//! fixtures (PINN, FNO, HNN) against exact solutions.

use std::path::{Path, PathBuf};

use modeldive_core::{Json, Source};
use modeldive_engine::math::{self, physics, step, whole};
use modeldive_engine::model::Model;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load(p: &Path) -> (Box<dyn Source>, Model) {
    let s = modeldive_engine::gguf::open(p).unwrap();
    let m = Model::load(s.as_ref(), &|_, _| {}).unwrap();
    (s, m)
}

fn dtypes(s: &dyn Source) -> impl Fn(&str) -> String + '_ {
    move |n: &str| s.tensors().iter().find(|t| t.name == n).map(|t| t.dtype.clone()).unwrap_or_default()
}

fn check_llm(name: &str, s: &dyn Source, m: &Model, ids: &[u32], tol: f32) {
    let d = math::derive_model(m, &dtypes(s));
    assert_eq!(d.blocks.len(), m.blocks.len() + 2, "{name}: embedding + layers + output");
    // Every linked tensor exists in the file with the shape the formula states.
    for (_, e) in d.equations() {
        for sym in &e.syms {
            if let Some(t) = &sym.tensor {
                if t.is_empty() || t == "A_log" {
                    continue;
                }
                let info = s.tensors().iter().find(|x| &x.name == t).unwrap_or_else(|| panic!("{name}: {t} not in file"));
                let shape: Vec<usize> = info.shape.iter().map(|&v| v as usize).collect();
                let mut rev = sym.shape.clone();
                rev.reverse();
                assert!(shape == sym.shape || shape == rev || shape.iter().product::<usize>() == sym.shape.iter().product::<usize>(), "{name}: {t} {shape:?} vs {:?}", sym.shape);
            }
        }
    }
    let trace = step::engine_trace(m, ids).unwrap();
    for layer in 0..m.blocks.len() {
        let w = step::walk_with(m, &trace, ids.len(), layer, ids.len() - 1, layer == 0).unwrap();
        eprintln!("{name} L{layer}: max |Δ| {:.2e}, rel {:.2e}, stages {}", w.max_err, w.rel_err, w.stages.len());
        assert!(w.max_err < tol, "{name} layer {layer}: {:?}", w.stages.iter().map(|s| (s.id.clone(), s.engine_err)).collect::<Vec<_>>());
        if layer == 0 {
            for (q, r, worst) in &w.quant {
                eprintln!("{name} quant {q}: layer output rel change {r:.3e}, worst weight change {worst:.3e}");
                assert!(*r > 0.0 && *r < 0.5);
            }
        }
    }
}

#[test]
fn dense_llm_equations_match_engine() {
    let (s, m) = load(&fixtures().join("edit/model"));
    let ids = [297u32, 5, 17, 42, 99, 7, 3];
    check_llm("qwen2-tiny", s.as_ref(), &m, &ids, 1e-4);
    let d = math::derive_model(&m, &dtypes(s.as_ref()));
    assert_eq!(d.fact("eps"), Some("1\\times 10^{-6}"));
    assert_eq!(d.fact("rope_base"), Some("10000"));
    assert!(d.equations().any(|(_, e)| e.id == "attn" && e.levels[1].contains("GQA")) || d.equations().any(|(_, e)| e.id == "qkv" && e.levels[1].contains("GQA")));
    // Parameter count equals the file's.
    let c = whole::counts(&m);
    let file: u64 = s.tensors().iter().map(|t| t.numel()).sum();
    assert_eq!(c.params as u64, file, "parameters from the formula vs the file");
    // Steering: the change right after the layer is exactly α‖v‖ (per the last token).
    let mut v = vec![0f32; m.hidden];
    v[3] = 1.0;
    let st = whole::steer(&m, &ids, 1, &v, 2.0).unwrap();
    assert!((st.delta_at - 2.0).abs() < 1e-4, "{}", st.delta_at);
    assert!(st.kl > 0.0);
    // Training step: our AdamW from the equations equals the engine's optimiser.
    let trace = step::engine_trace(&m, &ids).unwrap();
    let t = ids.len();
    let h = &trace.states[m.blocks.len()][(t - 1) * m.hidden..t * m.hidden];
    let logits = m.logits(&trace.states[m.blocks.len()], t);
    let cfg = modeldive_engine::train::optim::Config { lr: 1e-3, weight_decay: 0.01, ..Default::default() };
    let ts = whole::train_step(&m, h, &logits[(t - 1) * m.vocab..t * m.vocab], 5, &cfg);
    assert!(ts.max_err < 1e-7, "adam {:e}", ts.max_err);
    // Information measures are consistent: H ≤ ln V, entropy grows with temperature.
    let info = whole::information(&logits, m.vocab, &ids, t - 1);
    assert!(info.entropy_nats <= (m.vocab as f64).ln() + 1e-9);
    assert!(info.by_temperature[0].1 < info.by_temperature[2].1);
    assert!(info.cross_entropy.unwrap() > 0.0);
    // Sensitivity: the block Jacobian around the real input is near the identity plus a small part.
    let sens = whole::sensitivity(&m, &trace, t, 0, t - 1, 3).unwrap();
    assert!(sens.gains.iter().all(|g| g.is_finite() && *g > 0.0));
    // Spectrum: Frobenius norm² equals the sum of squared singular values.
    let wq = &m.blocks[0].attention.q;
    let sv = whole::spectrum(wq);
    let mut row = vec![0f32; wq.cols];
    let mut fro = 0f64;
    for r in 0..wq.rows {
        wq.row(r, &mut row);
        fro += row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
    }
    assert!((sv.iter().map(|v| v * v).sum::<f64>() - fro).abs() < 1e-3 * fro);
    // Exports.
    let w = step::walk_with(&m, &trace, t, 0, t - 1, false).unwrap();
    let tex = math::export::latex(&d, Some(&w));
    assert!(tex.contains("\\begin{equation*}") && !tex.contains("\\sym{"));
    let nb = Json::parse(&math::export::notebook(&d, Some(&w), 1e-6)).unwrap();
    assert!(nb.get("cells").unwrap().as_array().unwrap().len() > 5);
    assert!(math::export::markdown(&d, Some(&w)).contains("$$"));
}

#[test]
fn mamba_equations_match_engine() {
    let (s, m) = load(&fixtures().join("runners5/mamba_hf"));
    let d = math::derive_model(&m, &dtypes(s.as_ref()));
    assert_eq!(d.family, math::Family::Ssm);
    let ids = [1u32, 20, 31, 4, 9, 2];
    let trace = step::engine_trace(&m, &ids).unwrap();
    for layer in 0..m.blocks.len() {
        let w = step::walk_with(&m, &trace, ids.len(), layer, 3, false).unwrap();
        eprintln!("mamba L{layer}: max |Δ| {:.2e}", w.max_err);
        assert!(w.max_err < 1e-4, "{:?}", w.stages.iter().map(|s| (s.id.clone(), s.engine_err)).collect::<Vec<_>>());
    }
}

/// A two-layer Qwen2-MoE with made-up weights (four experts, two per token, a shared expert),
/// written as a Hugging Face folder.
fn tiny_moe() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("math_moe_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (vocab, d, heads, kv, moe, shared) = (40usize, 16usize, 4usize, 2usize, 8usize, 24usize);
    std::fs::write(dir.join("config.json"), format!(r#"{{"architectures":["Qwen2MoeForCausalLM"],"model_type":"qwen2_moe","hidden_act":"silu","hidden_size":{d},"intermediate_size":32,"moe_intermediate_size":{moe},"shared_expert_intermediate_size":{shared},"num_attention_heads":{heads},"num_key_value_heads":{kv},"num_hidden_layers":2,"num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":false,"decoder_sparse_step":1,"mlp_only_layers":[],"max_position_embeddings":128,"rms_norm_eps":1e-06,"rope_theta":10000.0,"tie_word_embeddings":false,"vocab_size":{vocab}}}"#)).unwrap();
    let kvd = d / heads * kv;
    let mut tensors: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![vocab, d]), ("model.norm.weight".into(), vec![d]), ("lm_head.weight".into(), vec![vocab, d])];
    for l in 0..2 {
        let mut add = |name: &str, shape: &[usize]| tensors.push((format!("model.layers.{l}.{name}"), shape.to_vec()));
        for (p, out) in [("q_proj", d), ("k_proj", kvd), ("v_proj", kvd)] {
            add(&format!("self_attn.{p}.weight"), &[out, d]);
            add(&format!("self_attn.{p}.bias"), &[out]);
        }
        add("self_attn.o_proj.weight", &[d, d]);
        add("input_layernorm.weight", &[d]);
        add("post_attention_layernorm.weight", &[d]);
        add("mlp.gate.weight", &[4, d]);
        add("mlp.shared_expert_gate.weight", &[1, d]);
        for (prefix, ff) in (0..4).map(|e| (format!("mlp.experts.{e}"), moe)).chain([("mlp.shared_expert".to_string(), shared)]) {
            add(&format!("{prefix}.gate_proj.weight"), &[ff, d]);
            add(&format!("{prefix}.up_proj.weight"), &[ff, d]);
            add(&format!("{prefix}.down_proj.weight"), &[d, ff]);
        }
    }
    let (mut header, mut body, mut seed) = (String::from("{"), Vec::<u8>::new(), 7u32);
    for (k, (name, shape)) in tensors.iter().enumerate() {
        let start = body.len();
        for _ in 0..shape.iter().product::<usize>() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let v = if name.contains("norm") { 1.0 + 0.2 * r } else { 0.6 * r };
            body.extend_from_slice(&v.to_le_bytes());
        }
        header += &format!("{}\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}", if k > 0 { "," } else { "" }, body.len());
    }
    header.push('}');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&body);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    dir
}

#[test]
fn moe_equations_match_engine() {
    let dir = tiny_moe();
    let (s, m) = load(&dir);
    let d = math::derive_model(&m, &dtypes(s.as_ref()));
    assert_eq!(d.family, math::Family::Moe);
    let ids = [1u32, 20, 31, 4, 9];
    let trace = step::engine_trace(&m, &ids).unwrap();
    for layer in 0..m.blocks.len() {
        let w = step::walk_with(&m, &trace, ids.len(), layer, 2, false).unwrap();
        let r = w.routed.as_ref().expect("routing");
        eprintln!("moe L{layer}: max |Δ| {:.2e}, top-{} {:?}", w.max_err, r.top_k, r.chosen);
        assert!(w.max_err < 1e-4);
        // The engine's recorded router probabilities equal ours.
        let n = r.probs.len();
        let ep = &trace.routing[layer][2 * n..3 * n];
        assert!(ep.iter().zip(&r.probs).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}

#[test]
#[ignore = "loads the local Qwen2.5-1.5B (3 GB): cargo test --release -p modeldive-engine --test math -- --ignored"]
fn qwen25_layer0_matches_engine() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../research/separation/models/Qwen2.5-1.5B-Instruct");
    assert!(p.exists(), "{} is not here", p.display());
    let (s, m) = load(&p);
    let d = math::derive_model(&m, &dtypes(s.as_ref()));
    assert_eq!(d.fact("rope_base"), Some("1000000"));
    assert_eq!(d.fact("heads"), Some("12"));
    assert_eq!(d.fact("kv_heads"), Some("2"));
    let ids = [785u32, 6722, 315, 9625, 374, 12095];
    let trace = step::engine_trace(&m, &ids).unwrap();
    let w = step::walk_with(&m, &trace, ids.len(), 0, 5, true).unwrap();
    for st in &w.stages {
        eprintln!("qwen L0 {:>10}: {:?} first {:?}", st.id, st.engine_err, &st.row[..3]);
    }
    eprintln!("qwen L0 rel {:.2e}, quant {:?}", w.rel_err, w.quant);
    assert!(w.rel_err < 1e-4, "rel {}", w.rel_err);
    let c = whole::counts(&m);
    let file: u64 = s.tensors().iter().map(|t| t.numel()).sum();
    eprintln!("qwen params {} file {} flops/token@1k {:.3e}", c.params, file, whole::flops_per_token(&c, 1024));
    assert_eq!(c.params as u64, file);
}

#[test]
fn vit_patch_embedding_matches_engine_and_torch() {
    let dir = fixtures().join("runners4/deit");
    let s = modeldive_engine::gguf::open(&dir.join("model.safetensors")).unwrap();
    let cfg = Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let d = math::derive_config(&cfg, s.tensors()).unwrap();
    assert_eq!(d.family, math::Family::Vit);
    let r = Json::parse(&std::fs::read_to_string(fixtures().join("math/torch_ref.json")).unwrap()).unwrap();
    let r = r.get("deit").unwrap();
    let pix: Vec<f32> = (0..3).flat_map(|c| (0..32 * 32).map(move |i| (0.1 * (c + 1) as f64 * i as f64).sin() as f32)).collect();
    let p = r.get("patch").unwrap().as_i64().unwrap() as usize;
    let ours = math::patch_embed(s.as_ref(), r.get("weight").unwrap().as_str().unwrap(), r.get("bias").and_then(Json::as_str), &pix, 3, 32, 32, p).unwrap();
    let torch: Vec<f32> = r.get("out").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let e = ours.iter().zip(&torch).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let vit = modeldive_engine::vit::open(&dir).unwrap();
    let (_, _, eng) = vit.embed_patches(&pix, 32, 32).unwrap();
    let e2 = ours.iter().zip(&eng).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("deit patch embed: vs torch {e:.2e}, vs engine {e2:.2e}");
    assert!(e < 1e-4 && e2 < 1e-4);
}

#[test]
fn audio_front_end_matches_torch() {
    let dir = fixtures().join("runners13/w2v_ctc");
    let s = modeldive_engine::gguf::open(&dir.join("model.safetensors")).unwrap();
    let cfg = Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let d = math::derive_config(&cfg, s.tensors()).unwrap();
    assert_eq!(d.family, math::Family::Audio);
    assert!(d.fact("hop_samples").is_some());
    let r = Json::parse(&std::fs::read_to_string(fixtures().join("math/torch_ref.json")).unwrap()).unwrap();
    let r = r.get("w2v").unwrap();
    let x: Vec<f32> = (0..400).map(|i| ((0.05 * i as f64).sin() + 0.3 * (0.31 * i as f64).sin()) as f32).collect();
    let (_, ours) = math::conv1d(s.as_ref(), r.get("weight").unwrap().as_str().unwrap(), &x, r.get("stride").unwrap().as_i64().unwrap() as usize).unwrap();
    let torch: Vec<f32> = r.get("out").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    assert_eq!(ours.len(), torch.len());
    let e = ours.iter().zip(&torch).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("w2v conv0 vs torch {e:.2e}");
    assert!(e < 1e-4);
}

#[test]
fn diffusion_schedule_formula_matches_engine() {
    let c = Json::parse(r#"{"_class_name":"DDIMScheduler","num_train_timesteps":1000,"beta_start":0.00085,"beta_end":0.012,"beta_schedule":"scaled_linear"}"#).unwrap();
    let d = math::derive_config(&c, &[]).unwrap();
    assert_eq!(d.family, math::Family::Diffusion);
    // ᾱ_t from the formula shown, in f64, against the engine's f32 table.
    let ac = modeldive_engine::sd_sched::alphas_cumprod(&modeldive_engine::sd_sched::Config::from_json(&c).unwrap()).unwrap();
    let mut prod = 1f64;
    for (t, a) in ac.iter().enumerate() {
        let b = (0.00085f64.sqrt() + t as f64 / 999.0 * (0.012f64.sqrt() - 0.00085f64.sqrt())).powi(2);
        prod *= 1.0 - b;
        assert!((prod - *a as f64).abs() < 1e-4, "t={t}");
    }
}

#[test]
fn physics_fixtures_obey_their_equations() {
    // PINN: the trained network nearly satisfies the heat equation and matches the exact solution.
    let p = physics::train_pinn(8, 4000);
    let (total, pde, ic, bc) = physics::pinn_terms(&p);
    let err = (0..=10).flat_map(|i| (0..=10).map(move |k| (i as f64 / 10.0, k as f64 / 10.0))).map(|(x, t)| (p.eval(x, t).0 - physics::heat_exact(x, t)).abs()).fold(0.0, f64::max);
    eprintln!("pinn: loss {total:.2e} (pde {pde:.2e} ic {ic:.2e} bc {bc:.2e}), max error vs exact {err:.3}, losses {:?}", p.losses.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>());
    assert!(p.losses.last().unwrap() < &(p.losses[0] * 0.05));
    assert!(err < 0.15);
    // FNO: a spectral heat solver, exact to round-off, mass conserved.
    let f = physics::Fno::heat(64, 8, 0.01);
    let (errs, mass, _) = physics::fno_rollout(&f, 20);
    eprintln!("fno: max error {:.2e}, mass drift {:.2e}", errs.iter().cloned().fold(0.0, f64::max), (mass[mass.len() - 1] - mass[0]).abs());
    assert!(errs.iter().all(|e| *e < 1e-9));
    assert!((mass[mass.len() - 1] - mass[0]).abs() < 1e-12);
    // HNN: learns diag(k, 1/m); leapfrog keeps the energy, Euler does not.
    let h = physics::Hnn::fit(2.0, 3.0);
    assert!((h.a[0] - 3.0).abs() < 1e-9 && (h.a[2] - 0.5).abs() < 1e-9 && h.a[1].abs() < 1e-9);
    let (lf, eu, _) = h.rollout(1.0, 0.0, 0.05, 400);
    let drift = |e: &[f64]| (e[e.len() - 1] - e[0]).abs() / e[0];
    eprintln!("hnn: leapfrog drift {:.2e}, euler drift {:.2e}", drift(&lf), drift(&eu));
    assert!(drift(&lf) < 1e-2 && drift(&eu) > 0.5);
    assert_eq!(physics::derive().blocks.len(), 3);
}

#[test]
fn block_variants_agree_with_independent_forms() {
    use math::blocks as b;
    // ALiBi slopes: 8 heads → 1/2 … 1/256; 12 heads matches the reference implementation's series.
    let s8 = b::alibi_slopes(8);
    assert!((s8[0] - 0.5).abs() < 1e-12 && (s8[7] - 1.0 / 256.0).abs() < 1e-12);
    let s12 = b::alibi_slopes(12);
    assert_eq!(s12.len(), 12);
    assert!((s12[8] - 2f64.powf(-0.5)).abs() < 1e-12, "first interleaved slope");
    let p = b::alibi_softmax(&[0.0, 0.0, 0.0], 1.0);
    assert!(p[2] > p[1] && p[1] > p[0] && (p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    // Sink: probabilities plus sink mass sum to one.
    let (p, m) = b::sink_softmax(&[1.0, 2.0], 0.5);
    assert!((p.iter().sum::<f64>() + m - 1.0).abs() < 1e-12);
    assert!((b::softcap(1000.0, 30.0) - 30.0).abs() < 1e-9 && (b::softcap(0.01, 30.0) - 0.01).abs() < 1e-8);
    let (ch, g) = b::sigmoid_route(&[0.0, 2.0, -1.0, 1.0], &[0.0, 0.0, 5.0, 0.0], 2, 2.5);
    assert_eq!(ch, vec![2, 1], "bias moves expert 2 in");
    assert!((g.iter().sum::<f64>() - 2.5).abs() < 1e-12);
    // Short conv: identity kernel [0,0,1] returns the input.
    let x: Vec<f64> = (0..8).map(|i| i as f64).collect();
    assert_eq!(b::short_conv(&x, 4, 2, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], 3), x);
    // Recurrences against their parallel forms.
    let mut r = modeldive_engine::train::params::Rng::new(7);
    let mut rnd = |n: usize| (0..n).map(|_| r.normal() as f64 * 0.5).collect::<Vec<f64>>();
    let (t, dk, dv) = (6, 3, 2);
    let (q, k, v) = (rnd(t * dk), rnd(t * dk), rnd(t * dv));
    let alpha: Vec<f64> = rnd(t).iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let beta: Vec<f64> = rnd(t).iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let a = b::deltanet(&q, &k, &v, &alpha, &beta, dk, dv);
    let c = b::deltanet_unrolled(&q, &k, &v, &alpha, &beta, dk, dv);
    assert!(a.iter().zip(&c).all(|(x, y)| (x - y).abs() < 1e-10), "DeltaNet recurrent = unrolled");
    let (kk, vv) = (rnd(t), rnd(t));
    let a = b::rwkv_wkv(&kk, &vv, 0.3, 0.2);
    let c = b::rwkv_wkv_direct(&kk, &vv, 0.3, 0.2);
    assert!(a.iter().zip(&c).all(|(x, y)| (x - y).abs() < 1e-10), "RWKV stable = direct");
    let n = 4;
    let (bb, cc, xx) = (rnd(t * n), rnd(t * n), rnd(t));
    let aa: Vec<f64> = rnd(t).iter().map(|x| (-x.abs()).exp()).collect();
    let a = b::ssd_scan(&aa, &bb, &cc, &xx, n);
    let c = b::ssd_quadratic(&aa, &bb, &cc, &xx, n);
    assert!(a.iter().zip(&c).all(|(x, y)| (x - y).abs() < 1e-10), "SSD scan = quadratic (duality)");
    assert_eq!(b::mla_cache(512, 64, 128, 128), (576, 32768), "DeepSeek-V2 cache sizes");
    // Every family card exists and renders to LaTeX.
    for kind in b::FAMILY_KINDS {
        let blk = b::family_block(kind).unwrap_or_else(|| panic!("{kind}"));
        assert!(!blk.eqs.is_empty() && blk.eqs.iter().all(|e| !math::export::plain_tex(&e.tex).is_empty()));
    }
    assert_eq!(b::variant_block().eqs.len(), 11);
}

#[test]
fn live_math_matches_engine() {
    use math::live;
    let cfg = modeldive_engine::train::optim::Config { lr: 1e-2, weight_decay: 0.1, ..Default::default() };
    let mut r = modeldive_engine::train::params::Rng::new(3);
    let w0: Vec<f32> = (0..16).map(|_| r.normal()).collect();
    let grads: Vec<Vec<f32>> = (0..20).map(|_| (0..16).map(|_| r.normal()).collect()).collect();
    let (frames, err) = live::adam_trace(&cfg, &w0, &grads, 3);
    assert!(err < 1e-6, "AdamW over 20 steps vs train::optim: {err}");
    assert_eq!(frames.len(), 20);
    assert!((frames[19].bc1 - (1.0 - 0.9f32.powi(20))).abs() < 1e-6);
    assert!((frames[0].after - frames[0].engine).abs() < 1e-7 && frames[1].before == frames[0].after);
    // Recording: scrub, delta, animated frames.
    let mut rec = live::Recording::default();
    rec.push(0, vec![("h".into(), vec![0.0, 1.0, 2.0, 3.0])]);
    rec.push(2, vec![("h".into(), vec![1.0, 1.0, 2.0, 5.0])]);
    assert_eq!(rec.value(1, "h").unwrap()[0], 0.0);
    assert_eq!(rec.delta(0, 5, "h").unwrap(), vec![1.0, 0.0, 0.0, 2.0]);
    let pgm = rec.pgm_frames("h", 2);
    assert!(pgm.len() == 2 && pgm[1].starts_with("P2\n2 2\n255\n"));
    // What-if sampler: T→0 is greedy, top-k zeroes the tail.
    let p = live::what_if_sample(&[1.0, 3.0, 2.0], 1e-4, 0);
    assert!(p[1] > 0.999);
    let p = live::what_if_sample(&[1.0, 3.0, 2.0], 1.0, 2);
    assert!(p[0] == 0.0 && (p[1] + p[2] - 1.0).abs() < 1e-12);
    let (_, n, rel) = live::delta(&[3.0, 4.0], &[3.0, 5.0]);
    assert!((n - 1.0).abs() < 1e-12 && (rel - 0.2).abs() < 1e-12);
    // Statistics: CI covers the mean; a real shift is significant, no shift is not.
    let a: Vec<f64> = (0..40).map(|i| (i % 7) as f64).collect();
    let (m, lo, hi) = live::bootstrap_ci(&a, 0.95, 2000, 1);
    assert!(lo < m && m < hi);
    let b2: Vec<f64> = a.iter().map(|x| x + 3.0).collect();
    assert!(live::permutation_test(&a, &b2, 999, 2) < 0.01);
    assert!(live::permutation_test(&a, &a, 999, 2) > 0.5);
    // Burgers: the exact travelling shock satisfies the PDE; a wrong ν does not.
    let u = live::burgers_shock(0.5, 1.0, 0.1);
    let res = live::burgers_residual(&u, 0.1, 0.3, 0.2);
    assert!(res.abs() < 1e-4, "Burgers residual {res}");
    assert!(live::burgers_residual(&u, 0.3, 0.3, 0.2).abs() > 1e-2);
    // Units: u_t, u u_x, ν u_xx all in L T⁻².
    assert!(live::dims_match([0, 1, -2], &[[0, 1, -2], [0, 1, -2], [0, 1, -2]]));
}

#[test]
fn attention_variants_step_through_matches_engine() {
    // ALiBi, sinks, clipping, an output gate, a plain V norm and V = K, switched on in turn on
    // the tiny dense model; the step-through must follow the engine for each.
    let ids = [297u32, 5, 17, 42, 99, 7, 3];
    let t = ids.len();
    for variant in ["alibi", "sinks", "clip", "gate", "vnorm", "alibi+sinks", "clip+vnorm", "gate+clip", "gate+vnorm", "all"] {
        let (_s, mut m) = load(&fixtures().join("edit/model"));
        for b in m.blocks.iter_mut() {
            let a = &mut b.attention;
            let nh = a.heads;
            let on = |v: &str| variant.split('+').any(|x| x == v) || variant == "all";
            if on("alibi") {
                a.alibi = Some(math::blocks::alibi_slopes(nh).iter().map(|v| *v as f32).collect());
            }
            if on("sinks") {
                a.sinks = Some((0..nh).map(|h| 0.5 + h as f32 * 0.25).collect());
            }
            if on("clip") {
                a.clip = Some(0.05);
            }
            if on("gate") && a.head_dim == a.v_dim {
                a.output_gate = Some(a.q.select_rows(&[(0, a.q.rows)]));
            }
            if on("vnorm") {
                a.v_norm = Some(1e-6);
            }
        }
        let trace = step::engine_trace(&m, &ids).unwrap();
        let w = step::walk_with(&m, &trace, t, 1, t - 1, false).unwrap_or_else(|e| panic!("{variant}: {e}"));
        eprintln!("{variant}: rel {:e} max {:e} {:?}", w.rel_err, w.max_err, w.stages.iter().map(|s| (s.id.clone(), s.engine_err)).collect::<Vec<_>>());
        assert!(w.rel_err < 1e-4 && w.max_err < 1e-3, "{variant}: rel {:e} max {:e}", w.rel_err, w.max_err);
    }
}

#[test]
fn self_contained_moe_step_through_matches_engine() {
    // A mixture of experts built in memory from the tiny dense model (no local fixture): four
    // experts, each the dense GLU with its hidden units rolled by a different amount in the gate
    // and up projections only (so every expert computes a different function), a router taken
    // from W_Q's first rows. Softmax top-k, then DeepSeek-style sigmoid routing with groups and a
    // selection bias, then gpt-oss's clamped GLU: the step-through must follow the engine.
    use modeldive_engine::model::{Expert, FeedForward, Moe, Routing};
    let ids = [297u32, 5, 17, 42, 99, 7, 3];
    let t = ids.len();
    for variant in ["softmax", "sigmoid", "sigmoid+groups", "clamped"] {
        let (_s, mut m) = load(&fixtures().join("edit/model"));
        for b in m.blocks.iter_mut() {
            let FeedForward::Dense(e) = &b.feed_forward else { panic!("dense fixture") };
            let (g, inner) = (e.gate.as_ref().expect("a GLU"), e.up.rows);
            let roll = |k: usize| [(k, inner - k), (0, k)];
            let experts: Vec<Expert> = (0..4)
                .map(|k| {
                    let r = roll(k * inner / 5 + 1);
                    Expert { gate: Some(g.select_rows(&r)), up: e.up.select_rows(&r), down: e.down.select_rows(&[(0, e.down.rows)]) }
                })
                .collect();
            let routing = match variant {
                "softmax" => Routing::SoftmaxTopK { renormalize: true },
                "sigmoid+groups" => Routing::Sigmoid { renormalize: true, scale: 2.5, groups: 2, groups_kept: 1 },
                _ => Routing::Sigmoid { renormalize: false, scale: 1.0, groups: 1, groups_kept: 1 },
            };
            let router = b.attention.q.select_rows(&[(0, 4)]);
            let bias = (variant != "softmax").then(|| vec![0.0, 0.05, -0.05, 0.1]);
            b.feed_forward = FeedForward::Moe(Moe { router, experts, top_k: 2, routing, selection_bias: bias, shared: None, shared_gate: None, clamped_glu: (variant == "clamped").then_some((1.702, 0.05)) });
        }
        let trace = step::engine_trace(&m, &ids).unwrap();
        for layer in 0..m.blocks.len() {
            let w = step::walk_with(&m, &trace, t, layer, t - 1, false).unwrap_or_else(|e| panic!("{variant}: {e}"));
            let r = w.routed.as_ref().expect("routing");
            eprintln!("{variant} L{layer}: max {:.2e} rel {:.2e} chosen {:?} weights {:?}", w.max_err, w.rel_err, r.chosen, r.weights);
            assert!(w.rel_err < 1e-4 && w.max_err < 1e-3, "{variant} L{layer}: rel {:e} max {:e}", w.rel_err, w.max_err);
            let n = r.probs.len();
            let ep = &trace.routing[layer][(t - 1) * n..t * n];
            assert!(ep.iter().zip(&r.probs).all(|(a, b)| (a - b).abs() < 1e-5), "{variant}: router scores differ");
        }
    }
}

#[test]
fn alibi_with_a_sink_uses_the_distance_bias() {
    // llama.cpp's form: logits q·k·scale − m(i − j) next to the sink logit s. The old engine
    // form (+m·j) gives the sink a different share once i > 0; check against an independent
    // computation of the reference on a hand-made row, and that the engine's bias is the distance.
    use modeldive_engine::model::alibi_bias;
    let (m, s, i) = (0.5f32, 0.3f32, 4usize);
    let raw = [0.2f32, -0.1, 0.4, 0.0, 0.3];
    let probs = |bias: &dyn Fn(usize) -> f32| {
        let l: Vec<f32> = raw.iter().enumerate().map(|(j, a)| a + bias(j)).collect();
        let z: f32 = l.iter().map(|v| v.exp()).sum::<f32>() + s.exp();
        l.iter().map(|v| v.exp() / z).collect::<Vec<f32>>()
    };
    let reference = probs(&|j| -m * (i - j) as f32);
    let engine = probs(&|j| alibi_bias(m, i, j));
    let old = probs(&|j| m * j as f32);
    let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(d(&reference, &engine) < 1e-7);
    assert!(d(&reference, &old) > 1e-2, "the two forms should differ next to a sink");
}

#[test]
fn gif_encoder_round_trips() {
    use math::gif;
    let mut r = modeldive_engine::train::params::Rng::new(9);
    let noisy: Vec<u8> = (0..20000).map(|_| r.below(256) as u8).collect();
    let flat: Vec<u8> = (0..30000).map(|i| (i / 700) as u8).collect();
    for d in [&noisy, &flat] {
        assert_eq!(&gif::unlzw(&gif::lzw(d, 8), 8), d);
    }
    let mut rec = math::live::Recording::default();
    for k in 0..6 {
        rec.push(k, vec![("h".into(), (0..64).map(|i| ((i + k * 5) as f32 * 0.3).sin()).collect())]);
    }
    let g = gif::from_recording(&rec, "h", 8, 6).unwrap();
    assert!(g.starts_with(b"GIF89a") && *g.last().unwrap() == 0x3B);
    if let Ok(p) = std::env::var("MODELDIVE_GIF_OUT") {
        std::fs::write(p, &g).unwrap();
    }
}

#[test]
fn unembedding_descent_lowers_the_loss() {
    let (_s, m) = load(&fixtures().join("edit/model"));
    let ids = [297u32, 5, 17, 42, 99, 7, 3];
    let t = ids.len();
    let trace = step::engine_trace(&m, &ids).unwrap();
    let h = &trace.states[m.blocks.len()][(t - 1) * m.hidden..t * m.hidden];
    let logits = m.logits(&trace.states[m.blocks.len()], t);
    let cfg = modeldive_engine::train::optim::Config { lr: 5e-2, ..Default::default() };
    let d = math::live::unembed_descent(&m, h, &logits[(t - 1) * m.vocab..t * m.vocab], 5, &cfg, 25, 16);
    assert_eq!(d.hist.len(), 26);
    assert!(d.loss[24] < d.loss[0], "loss {} → {}", d.loss[0], d.loss[24]);
    assert!(d.max_err < 1e-6, "vs engine optimiser {:e}", d.max_err);
}

/// Every layer of a loaded model walked against the engine (relative error of the layer output
/// and of the mixer's write), returning the stage ids of the last layer walked.
fn walk_all(name: &str, m: &Model, ids: &[u32], quant: bool) -> Vec<String> {
    let trace = step::engine_trace(m, ids).unwrap();
    let t = ids.len();
    let mut ids_seen = Vec::new();
    for layer in 0..m.blocks.len() {
        let w = step::walk_ids(m, &trace, t, Some(ids), layer, t - 1, quant && layer == 0).unwrap_or_else(|e| panic!("{name} L{layer}: {e}"));
        let ao = w.stage("attn_out").and_then(|s| s.engine_err).unwrap_or(f32::NAN);
        eprintln!("{name} L{layer}: rel {:.2e} max |Δ| {:.2e} attn_out |Δ| {ao:.2e} stages {:?}", w.rel_err, w.max_err, w.stages.iter().map(|s| s.id.as_str()).collect::<Vec<_>>());
        assert!(w.rel_err < 1e-4, "{name} L{layer}: rel {:e} {:?}", w.rel_err, w.stages.iter().map(|s| (s.id.clone(), s.engine_err)).collect::<Vec<_>>());
        assert!(w.stages.iter().all(|s| s.row.iter().all(|v| v.is_finite())), "{name} L{layer}: finite");
        for (q, r, _) in &w.quant {
            eprintln!("{name} quant {q}: layer output rel change {r:.3e}");
            assert!(*r > 0.0 && *r < 1.0);
        }
        ids_seen = w.stages.iter().map(|s| s.id.clone()).collect();
    }
    ids_seen
}

/// The engine's logits for a fixture against the torch logits saved next to it.
fn engine_matches_torch(name: &str, dir: &Path, m: &Model) {
    let e = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let ids: Vec<u32> = e.get("ids").unwrap().as_array().unwrap().iter().filter_map(Json::as_i64).map(|v| v as u32).collect();
    let want: Vec<f32> = e.get("logits").unwrap().as_array().unwrap().iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
    let mut cache = m.new_cache();
    let got = m.forward(&ids, &mut cache, &Default::default(), Default::default(), &mut Default::default()).unwrap();
    let scale = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    let r = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
    eprintln!("{name}: engine vs torch logits max rel {r:.2e}");
    assert!(got.len() == want.len() && r < 1e-3, "{name}: engine vs torch {r:e}");
}

#[test]
fn round_four_mixers_step_through_matches_engine() {
    // Short conv (LFM2), gated DeltaNet + gated attention + MoE (Qwen3-Next) and latent attention
    // (DeepSeek-V2): tiny random models from research/test-models/make_math4.py, loaded through
    // Model::load; Mamba-2 and RWKV 4/5/6/7 from the runners5 fixtures.
    let ids = [1u32, 20, 31, 4, 9, 2, 17];
    for (name, dir, want) in [
        ("lfm2", fixtures().join("math/lfm2"), "conv_y"),
        ("qwen3_next", fixtures().join("math/qwen3_next"), "rope"),
        ("deepseek_v2", fixtures().join("math/deepseek_v2"), "mla_ckv"),
    ] {
        let (_s, m) = load(&dir);
        engine_matches_torch(name, &dir, &m);
        let seen = walk_all(name, &m, &ids, true);
        let trace = step::engine_trace(&m, &ids).unwrap();
        let all: Vec<String> = (0..m.blocks.len()).flat_map(|l| step::walk_with(&m, &trace, ids.len(), l, 2, false).unwrap().stages.into_iter().map(|s| s.id)).collect();
        assert!(all.iter().any(|s| s == want), "{name}: no {want} stage in {all:?} (last {seen:?})");
    }
    let (_s, m) = load(&fixtures().join("math/qwen3_next"));
    assert!(m.blocks[0].delta.is_some() && m.blocks[1].attention.output_gate.is_some());
    let (_s, m) = load(&fixtures().join("math/deepseek_v2"));
    assert!(m.blocks.iter().all(|b| b.attention.latent.is_some()));
    let (_s, m) = load(&fixtures().join("math/lfm2"));
    assert!(m.blocks[0].conv.is_some() && m.blocks[1].conv.is_none());
    for (name, file) in [("mamba2_hf", ""), ("rwkv4_hf", ""), ("rwkv5_pth", "model.pth"), ("rwkv6_pth", "model.pth"), ("rwkv7_pth", "model.pth")] {
        let dir = fixtures().join("runners5").join(name);
        let (_s, m) = load(&if file.is_empty() { dir } else { dir.join(file) });
        let ids: Vec<u32> = ids.iter().map(|&i| i % m.vocab as u32).collect();
        let seen = walk_all(name, &m, &ids, true);
        assert!(seen.iter().any(|s| s.starts_with("ssd_") || s.starts_with("rwkv_")), "{name}: {seen:?}");
    }
}

#[test]
fn gemma4_per_layer_inputs_and_experts_step_through_matches_engine() {
    // A tiny random Gemma 4 text model (research/test-models/make_math5.py): per-layer inputs
    // (PLE) and the MoE block beside the dense MLP in every layer.
    let dir = fixtures().join("math/gemma4");
    let (_s, m) = load(&dir);
    assert!(m.per_layer.is_some() && m.blocks.iter().all(|b| b.per_layer.is_some() && b.gemma_experts.is_some()));
    engine_matches_torch("gemma4", &dir, &m);
    let ids = [1u32, 20, 31, 4, 9, 2, 17];
    let seen = walk_all("gemma4", &m, &ids, true);
    for want in ["ple_z", "ple_out", "gx_sum", "gx_mix"] {
        assert!(seen.iter().any(|s| s == want), "no {want} in {seen:?}");
    }
    let trace = step::engine_trace(&m, &ids).unwrap();
    let w = step::walk_ids(&m, &trace, ids.len(), Some(&ids), 1, 3, false).unwrap();
    let rt = w.routed.expect("routing shown");
    assert_eq!(rt.chosen.len(), 2);
    let ep = &trace.routing[1][3 * 4..4 * 4];
    let d = rt.probs.iter().zip(ep).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("gemma4 L1 stage errs {:?}", w.stages.iter().map(|s| (s.id.clone(), s.engine_err)).collect::<Vec<_>>());
    eprintln!("gemma4 router probs vs engine |Δ| {d:.2e}");
    assert!(d < 1e-5);
    assert!(step::walk_with(&m, &trace, ids.len(), 0, 3, false).is_err(), "per-layer inputs need the ids");
}

#[test]
fn shared_kv_step_through_matches_engine() {
    // Gemma-style KV sharing switched on in the tiny dense model: the last layer reads the keys
    // and values the layer before it cached (its own K/V weights unused), as the engine does.
    let ids = [297u32, 5, 17, 42, 99, 7, 3];
    let (_s, mut m) = load(&fixtures().join("edit/model"));
    let last = m.blocks.len() - 1;
    m.blocks[last].attention.share_from = Some(last - 1);
    let plain = load(&fixtures().join("edit/model")).1;
    let a = step::engine_trace(&m, &ids).unwrap();
    let b = step::engine_trace(&plain, &ids).unwrap();
    assert!(a.states[last + 1] != b.states[last + 1], "sharing changes the last layer");
    let seen = walk_all("shared-kv", &m, &ids, false);
    assert!(seen.iter().any(|s| s == "k"));
}

fn ref4() -> Json {
    Json::parse(&std::fs::read_to_string(fixtures().join("math/torch_ref4.json")).unwrap()).unwrap()
}

fn floats_of(j: &Json, k: &str) -> Vec<f32> {
    j.get(k).unwrap().as_array().unwrap().iter().filter_map(Json::as_f64).map(|v| v as f32).collect()
}

#[test]
fn encoder_layers_walk_matches_engine_and_torch() {
    use math::layers;
    let r = ref4();
    // ViT (DeiT): the token sequence and every encoder layer, against the engine's block and transformers.
    let vit = modeldive_engine::vit::open(&fixtures().join("runners4/deit")).unwrap();
    let pix: Vec<f32> = (0..3).flat_map(|c| (0..32 * 32).map(move |i| (0.1 * (c + 1) as f64 * i as f64).sin() as f32)).collect();
    let (n, mut h) = layers::vit_tokens(&vit, &pix, 32, 32).unwrap();
    let hs: Vec<Vec<f32>> = r.at(&["deit", "hidden"]).unwrap().as_array().unwrap().iter().map(|a| a.as_array().unwrap().iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).collect();
    let t0 = layers::rel(&h, &hs[0]);
    eprintln!("deit tokens vs torch rel {t0:.2e}");
    assert!(t0 < 1e-5);
    for l in 0..vit.layers() {
        let w = layers::vit_layer(&vit, l, &h, n, n - 1).unwrap();
        let tr = layers::rel(&w.out, &hs[l + 1]);
        eprintln!("deit L{l}: vs engine rel {:.2e}, vs torch rel {tr:.2e}, attention |Δ| {:?}", w.rel_err, w.stage("heads").and_then(|s| s.engine_err));
        assert!(w.rel_err < 1e-5 && tr < 1e-4 && w.stage("heads").unwrap().engine_err.unwrap() < 1e-5);
        assert!((w.probs[..n].iter().sum::<f32>() - 1.0).abs() < 1e-5);
        h = w.out;
    }
    // wav2vec 2.0: every encoder layer from the engine's hidden states, against the next one and torch's.
    let dir = fixtures().join("runners13/w2v_ctc");
    let sp = modeldive_engine::speech::open(&dir).unwrap();
    let x: Vec<f32> = (0..1600).map(|i| ((0.05 * i as f64).sin() + 0.3 * (0.31 * i as f64).sin()) as f32).collect();
    let out = sp.forward(&x, &[], |_, _| {}).unwrap();
    let ths: Vec<Vec<f32>> = r.at(&["w2v", "hidden"]).unwrap().as_array().unwrap().iter().map(|a| a.as_array().unwrap().iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).collect();
    for l in 0..sp.layer_count() {
        let w = layers::speech_layer(&sp, l, &out.hidden_states[l], &out.hidden_states[l + 1], out.frames, 1).unwrap();
        let tr = layers::rel(&w.out, &ths[l + 1]);
        eprintln!("w2v L{l}: vs engine rel {:.2e}, vs torch rel {tr:.2e} ({} frames)", w.rel_err, out.frames);
        assert!(w.rel_err < 1e-5 && tr < 1e-4);
    }
    // BEiT (relative position bias per layer) and WavLM (gated relative bias), against the engine.
    let vit = modeldive_engine::vit::open(&fixtures().join("runners4/beit")).unwrap();
    let side = vit.grid.0 * vit.patch;
    let pix_b: Vec<f32> = (0..3).flat_map(|c| (0..side * side).map(move |i| (0.07 * (c + 1) as f64 * i as f64).cos() as f32)).collect();
    let (n, mut h) = layers::vit_tokens(&vit, &pix_b, side, side).unwrap();
    for l in 0..vit.layers() {
        let w = layers::vit_layer(&vit, l, &h, n, 3).unwrap();
        eprintln!("beit L{l}: vs engine rel {:.2e}, attention |Δ| {:?}", w.rel_err, w.stage("heads").and_then(|s| s.engine_err));
        assert!(w.stage("rel_bias").is_some());
        assert!(w.rel_err < 1e-5 && w.stage("heads").unwrap().engine_err.unwrap() < 1e-5);
        h = w.out;
    }
    for name in ["wavlm_ctc", "wavlm_stable_cls"] {
        let sp = modeldive_engine::speech::open(&fixtures().join("runners13").join(name)).unwrap();
        let out = sp.forward(&x, &[], |_, _| {}).unwrap();
        for l in 0..sp.layer_count() {
            let w = layers::speech_layer(&sp, l, &out.hidden_states[l], &out.hidden_states[l + 1], out.frames, 2).unwrap();
            eprintln!("{name} L{l}: vs engine rel {:.2e} ({} frames)", w.rel_err, out.frames);
            assert!(w.rel_err < 1e-5);
            assert!(w.stage("rel_gate").is_some());
        }
    }
    // ResNet: the first layer from the engine's stem, against the engine's per-pixel norms and torch's map.
    let dir = fixtures().join("runners12/resnet");
    let s = modeldive_engine::gguf::open(&dir.join("model.safetensors")).unwrap();
    let cfg = Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let net = modeldive_engine::vit::open(&dir).unwrap();
    let bb = net.backbone.as_ref().expect("a ResNet backbone");
    let stem = bb.stem(&pix, 32, 32).unwrap();
    let rs: Vec<Vec<f32>> = r.at(&["resnet", "hidden"]).unwrap().as_array().unwrap().iter().map(|a| a.as_array().unwrap().iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).collect();
    let ts = layers::rel(&stem.data, &rs[0]);
    let modeldive_engine::bb::Net::Conv(cn) = &bb.net else { panic!("conv net") };
    let mut first = None;
    cn.run(stem.clone(), None, &mut |rep| {
        if first.is_none() {
            first = Some(rep.norms);
        }
    })
    .unwrap();
    let (w, _) = layers::resnet_layer(s.as_ref(), &cfg, &stem, &first.unwrap(), 5).unwrap();
    let tr = layers::rel(&w.out, &rs[1]);
    eprintln!("resnet stem vs torch rel {ts:.2e}; layer 0 norms vs engine rel {:.2e}, map vs torch rel {tr:.2e}", w.rel_err);
    assert!(ts < 1e-5 && w.rel_err < 1e-5 && tr < 1e-5);
}

#[test]
fn diffusion_blocks_walk_matches_engine_and_torch() {
    use math::layers;
    let r = ref4();
    // UNet ResnetBlock2D (down block 0, resnet 0) on a fixed map and time embedding.
    let u = r.get("unet").unwrap();
    let dir = fixtures().join("runners6/sd1_unet");
    let s = modeldive_engine::gguf::open(&dir.join("diffusion_pytorch_model.safetensors")).unwrap();
    let cfg = Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let unet = modeldive_engine::sd_unet::Unet::load(s.as_ref(), "", &cfg).unwrap();
    let c = u.get("c").unwrap().as_i64().unwrap() as usize;
    let x = modeldive_engine::sd_nn::Map { c, h: 8, w: 8, data: floats_of(u, "x") };
    let w = layers::unet_resnet(&unet.down[0].resnets[0], &x, &floats_of(u, "temb"), 9).unwrap();
    let tr = layers::rel(&w.out, &floats_of(u, "out"));
    eprintln!("unet resnet: vs engine rel {:.2e}, vs diffusers rel {tr:.2e}", w.rel_err);
    assert!(w.rel_err < 1e-5 && tr < 1e-5);
    // SD3 joint block 0 with adaLN-Zero, against the engine's block and diffusers' JointTransformerBlock.
    let j = r.get("sd3").unwrap();
    let dir = fixtures().join("runners21/sd3");
    let s = modeldive_engine::gguf::open(&dir.join("diffusion_pytorch_model.safetensors")).unwrap();
    let cfg = Json::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let dit = modeldive_engine::sd_dit::Dit::load(s.as_ref(), "", &cfg).unwrap();
    let (ni, nt) = (j.get("ni").unwrap().as_i64().unwrap() as usize, j.get("nt").unwrap().as_i64().unwrap() as usize);
    let (w, txt) = layers::dit_joint(&dit, 0, &floats_of(j, "img"), ni, &floats_of(j, "txt"), nt, &floats_of(j, "temb"), 1).unwrap();
    let (ti, tt) = (layers::rel(&w.out, &floats_of(j, "img_out")), layers::rel(&txt, &floats_of(j, "txt_out")));
    eprintln!("sd3 joint block 0: vs engine rel {:.2e}, vs diffusers image {ti:.2e} text {tt:.2e}", w.rel_err);
    assert!(w.rel_err < 1e-5 && ti < 1e-4 && tt < 1e-4);
}

#[test]
fn folder_walks_pick_the_family_and_match_the_engine() {
    // What the Math view's step-through runs for non-decoder models.
    for (dir, family) in [("runners4/deit", "vit"), ("runners4/beit", "vit"), ("runners13/w2v_ctc", "speech"), ("runners13/wavlm_ctc", "speech"), ("runners12/resnet", "cnn"), ("runners6/sd1_unet", "unet"), ("runners21/sd3", "dit")] {
        let fw = math::layers::walk_folder(&fixtures().join(dir), if family == "dit" { 0 } else { 1 }, 2).unwrap_or_else(|e| panic!("{dir}: {e}"));
        eprintln!("{dir}: {} layer {} of {}, {} tokens, rel {:.2e}, {} stages", fw.family, fw.walk.layer, fw.layers, fw.tokens, fw.walk.rel_err, fw.walk.stages.len());
        assert_eq!(fw.family, family);
        assert_eq!(fw.labels.len(), fw.tokens);
        assert!(fw.walk.rel_err < 1e-5, "{dir}");
        assert!(fw.walk.probs.is_empty() == (family == "cnn" || family == "unet"));
    }
}

#[test]
fn weight_nudge_lora_lab_and_exact_eps() {
    use math::live;
    let (_s, m) = load(&fixtures().join("edit/model"));
    let ids = [297u32, 5, 17, 42, 99, 7, 3];
    let t = ids.len();
    // W_V[3][5] += 0.5 through our blocks, against the engine on a model with that weight changed.
    let w = live::weight_nudge(&m, &ids, 0, 2, 3, 5, 0.5).unwrap();
    let (_s2, mut m2) = load(&fixtures().join("edit/model"));
    let v = &m2.blocks[0].attention.v;
    let mut data = vec![0f32; v.rows * v.cols];
    for r in 0..v.rows {
        v.row(r, &mut data[r * v.cols..(r + 1) * v.cols]);
    }
    data[3 * v.cols + 5] += 0.5;
    let mut nv = modeldive_engine::linear::Linear::from_f32(v.rows, v.cols, data);
    nv.bias = v.bias.clone();
    m2.blocks[0].attention.v = nv;
    let tr = step::engine_trace(&m2, &ids).unwrap();
    let d = m.hidden;
    let eng = &tr.states.last().unwrap()[(t - 1) * d..t * d];
    let r = math::layers::rel(&w.state, eng);
    eprintln!("weight nudge W_V[3][5] += 0.5: ours vs changed engine rel {r:.2e}, unchanged check {:.2e}, KL {:.3e}, per layer {:?}", w.check, w.kl, w.per_layer);
    assert!(r < 1e-5 && w.check < 1e-5 && w.kl > 0.0 && w.per_layer.iter().all(|v| *v > 0.0));
    let z = live::weight_nudge(&m, &ids, 0, 2, 3, 5, 0.0).unwrap();
    assert!(z.kl.abs() < 1e-12 && z.per_layer.iter().all(|v| *v == 0.0));
    // LoRA on the unembedding: gradients vs the tape, AdamW vs train::optim, loss goes down.
    let trace = step::engine_trace(&m, &ids).unwrap();
    let h = &trace.states.last().unwrap()[(t - 2) * d..(t - 1) * d];
    let logits = m.logits(trace.states.last().unwrap(), t);
    let row = &logits[(t - 2) * m.vocab..(t - 1) * m.vocab];
    let cfg = modeldive_engine::train::optim::Config { lr: 1e-2, weight_decay: 0.0, ..Default::default() };
    let lab = live::lora_head(&m, h, row, ids[t - 1] as usize, 4, 8.0, false, &cfg, 25, 16);
    eprintln!("lora head: grads vs tape {:.2e}, adam vs optim {:.2e}, loss {:.4} → {:.4}, ‖sBA‖ {:.3e}", lab.grad_err, lab.adam_err, lab.loss[0], lab.loss.last().unwrap(), lab.delta_norm.last().unwrap());
    assert!(lab.grad_err < 1e-5 && lab.adam_err < 1e-6);
    assert!(lab.loss.last().unwrap() < &lab.loss[0] && lab.delta_norm[0] == 0.0);
    assert_eq!(lab.scale, 2.0);
    // Exact ε: LayerNorm and RMSNorm rerun with a new ε equal the written-out formula.
    for kind in [modeldive_engine::ops::NormKind::Layer, modeldive_engine::ops::NormKind::Rms] {
        let n = modeldive_engine::ops::Norm { kind, weight: Some(vec![1.5, 0.5, 1.0, 2.0]), bias: Some(vec![0.1, 0.0, -0.1, 0.2]), offset: false, eps: 1e-6 };
        let x = [0.3f32, -1.2, 0.05, 0.9];
        let y = live::norm_with_eps(&n, &x, 0.25);
        let mu = if kind == modeldive_engine::ops::NormKind::Layer { x.iter().sum::<f32>() / 4.0 } else { 0.0 };
        let var = x.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / 4.0;
        for i in 0..4 {
            let want = (x[i] - mu) / (var + 0.25).sqrt() * n.weight.as_ref().unwrap()[i] + n.bias.as_ref().unwrap()[i];
            assert!((y[i] - want).abs() < 1e-6, "{kind:?} {i}");
        }
    }
}
