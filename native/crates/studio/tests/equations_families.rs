//! Every other model family's Equations cards: built from a small run of the engine itself, each
//! card's terms must give the value the run holds.

use std::path::Path;

use modeldive_core::Json;
use modeldive_engine::{gan, gen, gen_nn, gnn, gnn_data, gnn_load, rec, rl_policy, s2s_run, sd_rng, sd_sched, ts};
use modeldive_studio::views::eqflow::{self, families, families2, families3, families4, Stage};

/// Every card adds up; returns (cards worked out, cards).
fn check(what: &str, s: &[Stage], least: usize) -> (usize, usize) {
    let n = eqflow::audit(s).unwrap_or_else(|e| panic!("{what}: {e}"));
    let worked = s.iter().filter(|s| s.calc.is_some()).count();
    println!("{what}: {worked} of {} cards worked out, {n} results checked", s.len());
    assert!(worked >= least, "{what}: only {worked} of {} worked out: {:?}", s.len(), s.iter().filter(|s| s.calc.is_none()).map(|s| &s.id).collect::<Vec<_>>());
    (worked, s.len())
}

fn rnd(seed: u64, n: usize) -> Vec<f32> {
    sd_rng::TorchGen::new(seed).randn(n)
}

#[test]
fn graph_networks() {
    for (file, data) in [("karate_gcn.pt", "karate"), ("mutag_gin.pt", "mutag")] {
        let m = gnn_load::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/examples").join(file)).unwrap();
        let g = gnn_data::bundled(data).unwrap();
        let tr = m.run(&g).unwrap();
        for node in [0, 5, g.n - 1] {
            check(&format!("{file} node {node}"), &families::graph(&m, &g, &tr, node, &g.classes), 4);
        }
    }
    // Attention, GraphSAGE and link scores, which no bundled example has.
    let g = gnn_data::bundled("karate").unwrap();
    let f = g.f;
    let lin = |s: u64, o: usize, i: usize| gnn::Lin { w: rnd(s, o * i).iter().map(|v| v * 0.1).collect(), out: o, inp: i, b: Some(rnd(s + 1, o)) };
    let gat = |concat| gnn::Step::Gat { lin: gnn::Lin { b: None, ..lin(1, 12, f) }, att_src: rnd(3, 12), att_dst: rnd(4, 12), heads: 3, ch: 4, concat, slope: 0.2, self_loops: true, bias: Some(rnd(5, if concat { 12 } else { 4 })), lin_edge: None, att_edge: vec![], res: None };
    let sage = |aggr| gnn::Step::Sage { lin_l: lin(7, 6, f), lin_r: Some(lin(9, 6, f)), aggr, normalize: false, project: None, lstm: None };
    for (name, step, least) in [("GAT", gat(true), 2), ("GAT, heads averaged", gat(false), 2), ("SAGE mean", sage(gnn::Aggr::Mean), 4), ("SAGE sum", sage(gnn::Aggr::Sum), 4), ("SAGE max", sage(gnn::Aggr::Max), 3)] {
        let m = gnn::Gnn { steps: vec![step], names: vec!["conv".into()], task: gnn::Task::Link, in_features: f, edge_features: 0, classes: 4, origin: String::new(), class_name: String::new(), dataset: None, notes: vec![], onnx: None };
        let tr = m.run(&g).unwrap();
        check(name, &families::graph(&m, &g, &tr, 2, &[]), least + 2);
    }
}

#[test]
fn policies() {
    let dense = |s: u64, o: usize, i: usize| rl_policy::Dense { w: rnd(s, o * i), b: rnd(s + 1, o), inp: i, out: o };
    let mlp = |s: u64, d: &[usize]| rl_policy::Mlp { layers: d.windows(2).enumerate().map(|(k, w)| dense(s + 10 * k as u64, w[1], w[0])).collect() };
    let make = |algo, n_actions: usize, out: usize| rl_policy::Policy {
        algo,
        act: rl_policy::Act::Tanh,
        actor: if algo == rl_policy::Algo::Dqn { mlp(1, &[4, 8, out]) } else { mlp(1, &[4, 8, 8]) },
        head: (algo != rl_policy::Algo::Dqn).then(|| dense(5, out, 8)),
        critic: (algo == rl_policy::Algo::Ppo).then(|| mlp(7, &[4, 8, 8])),
        value_head: (algo == rl_policy::Algo::Ppo).then(|| dense(9, 1, 8)),
        log_std: None,
        sac_log_std: None,
        obs_dim: 4,
        n_actions,
        act_dim: if n_actions == 0 { out } else { 0 },
        env: None,
        bounds: (-2.0, 2.0),
        squash: false,
        onnx: None,
        norm: Some((vec![0.1; 4], vec![0.5; 4], 10.0, 1e-8)),
        note: String::new(),
        path: Default::default(),
        data: Json::object(),
    };
    for (algo, n, out) in [(rl_policy::Algo::Ppo, 2, 2), (rl_policy::Algo::Dqn, 2, 2), (rl_policy::Algo::Sac, 0, 1), (rl_policy::Algo::Ppo, 0, 1)] {
        let p = make(algo, n, out);
        let mut ret = 0.0;
        let frames: Vec<rl_policy::Frame> = (0..3)
            .map(|k| {
                let obs = rnd(40 + k, 4);
                ret += 1.0;
                rl_policy::Frame { decision: p.act(&obs).unwrap(), obs, state: [0.0; 4], reward: 1.0, ret }
            })
            .collect();
        let s = families::policy(&p, &frames, 1, &[], &["left".into(), "right".into()]);
        let (w, n) = check(algo.title(), &s, 5);
        assert_eq!(w, n, "{}", algo.title());
        if let Some(v) = frames[1].decision.value {
            let got = s.iter().rev().nth(1).unwrap().output.data[0];
            assert!((got - v).abs() < 1e-4 * v.abs().max(1.0), "value {got}, the run says {v}");
        }
    }
}

#[test]
fn recommenders() {
    let table = |s: u64, rows: usize, d: usize| rec::Table { rows, d, w: rnd(s, rows * d) };
    let dense = |s: u64, o: usize, i: usize| rec::Dense { inp: i, out: o, w: rnd(s, o * i), b: rnd(s + 1, o) };
    let mlp = |s: u64, d: &[usize], relu_last| rec::Mlp { layers: d.windows(2).enumerate().map(|(k, w)| dense(s + 10 * k as u64, w[1], w[0])).collect(), relu_last };
    let field = |n: &str, size| rec::Field { name: n.into(), size, bag: None };
    let make = |arch, body| rec::Rec { arch, body, origin: String::new(), users: 5, items: 7, first_item: 0, fields: vec![field("user", 5), field("item", 7)], max_len: 4, dataset: None, notes: vec![], params: 0 };
    let models = [
        make(rec::Arch::Mf, rec::Body::Mf { user: table(1, 5, 8), item: table(2, 7, 8), ub: rnd(3, 5), ib: rnd(4, 7), g: 3.5 }),
        make(rec::Arch::TwoTower, rec::Body::TwoTower { user: table(1, 5, 8), item: table(2, 7, 8), genre: None, ut: mlp(5, &[8, 6, 4], false), it: mlp(6, &[8, 6, 4], false), temp: 0.1 }),
        make(rec::Arch::NeuMf, rec::Body::NeuMf { gu: table(1, 5, 8), gi: table(2, 7, 8), mu: table(3, 5, 4), mi: table(4, 7, 4), mlp: mlp(5, &[8, 6, 3], true), predict: dense(9, 1, 11) }),
        make(rec::Arch::WideDeep, rec::Body::WideDeep { emb: vec![table(1, 5, 4), table(2, 7, 4)], wide: vec![table(3, 5, 1), table(4, 7, 1)], bias: 0.3, mlp: mlp(5, &[8, 6, 1], false) }),
        make(rec::Arch::DeepFm, rec::Body::DeepFm { emb: vec![table(1, 5, 4), table(2, 7, 4)], lin: vec![table(3, 5, 1), table(4, 7, 1)], bias: 0.3, mlp: mlp(5, &[8, 6, 1], false) }),
        make(rec::Arch::Dcn, rec::Body::Dcn { emb: vec![table(1, 5, 4), table(2, 7, 4)], cross: vec![dense(3, 8, 8), dense(4, 8, 8)], mlp: mlp(5, &[8, 6], true), out: dense(9, 1, 6) }),
    ];
    for m in &models {
        let q = rec::Query { user: Some(2), history: vec![] };
        let s = families2::recommend(m, &q, 3, None, "an item");
        let (w, n) = check(m.arch.name(), &s, 2);
        assert_eq!(w, n);
        // The last card is the score the model gives.
        let want = m.score_all(&q, None).unwrap()[3];
        let got = s.last().unwrap().output.data[0];
        assert!((got - want).abs() < 1e-4 * want.abs().max(1.0), "{}: {got}, the model says {want}", m.arch.name());
    }
}

#[test]
fn towers() {
    let texts: Vec<(String, Vec<f32>)> = (0..3).map(|k| (format!("text {k}"), rnd(20 + k, 16))).collect();
    check("CLIP", &families2::towers(&rnd(1, 16), &texts, 100.0, 0.0, false, 1), 5);
    check("SigLIP", &families2::towers(&rnd(1, 16), &texts[..1], 117.0, -12.9, true, 0), 5);
}

#[test]
fn generators() {
    let conv = |s: u64, cin, cout, k, stride, pad| gan::Layer::Conv(gen_nn::Conv { cin, cout, k, stride, pad, transposed: true, w: rnd(s, cin * cout * k * k).iter().map(|v| v * 0.2).collect(), b: None });
    let layers = vec![
        ("0".into(), conv(1, 8, 6, 4, 1, 0)),
        ("1".into(), gan::Layer::Norm { a: rnd(2, 6), b: rnd(3, 6) }),
        ("2".into(), gan::Layer::Act(gan::Act::Relu)),
        ("3".into(), conv(4, 6, 3, 4, 2, 1)),
        ("4".into(), gan::Layer::Act(gan::Act::Tanh)),
    ];
    let g = gen::Gen { model: gen::Model::Dcgan(gan::Dcgan { layers, generator: true, nz: 8, channels: 3, origin: String::new() }), origin: String::new(), size: 8, notes: vec![] };
    let (w, n) = check("DCGAN", &families3::generator(&g, &rnd(9, 8), 1.0), 5);
    assert_eq!(w, n);
}

#[test]
fn diffusion_steps() {
    use sd_sched::{Kind, Prediction};
    let (h, w) = (4, 6);
    for kind in [Kind::Ddim, Kind::Euler, Kind::EulerAncestral, Kind::DpmPP2M, Kind::Lcm, Kind::Pndm] {
        for prediction in [Prediction::Epsilon, Prediction::V] {
            let mut cfg = sd_sched::Config::from_json(&Json::parse(r#"{"beta_start":0.00085,"beta_end":0.012,"beta_schedule":"scaled_linear","num_train_timesteps":1000,"clip_sample":false,"steps_offset":1}"#).unwrap()).unwrap().with_kind(kind);
            cfg.prediction = prediction;
            let mut sched = sd_sched::Scheduler::new(cfg, 6).unwrap();
            let mut gen = sd_rng::TorchGen::new(3);
            let mut x: Vec<f32> = rnd(1, h * w).iter().map(|v| v * sched.init_noise_sigma).collect();
            let total = sched.steps();
            let mut worked = 0;
            for i in 0..total {
                let (c, u) = (rnd(100 + i as u64, h * w), rnd(200 + i as u64, h * w));
                let e: Vec<f32> = c.iter().zip(&u).map(|(c, u)| u + 7.5 * (c - u)).collect();
                let rule = sched.rule();
                let out = sched.step(&e, &x, &mut gen).unwrap();
                let d = families3::Diffused { index: i, total, sigma: 1.0, guidance: 7.5, size: (h, w), before: x.clone(), output: e, clean: out.denoised.clone(), after: out.prev.clone(), pair: Some((c, u)), rule, flow: false };
                let s = families3::diffusion(&d);
                eqflow::audit(&s).unwrap_or_else(|e| panic!("{kind:?} {prediction:?} step {i}: {e}"));
                worked += s.iter().filter(|s| s.calc.is_some()).count();
                // A rule that says it knows the step must have survived the check against it.
                if let Some(r) = rule {
                    assert!(s[1].calc.is_some(), "{kind:?} {prediction:?} step {i}: the clean estimate");
                    assert_eq!(s[2].calc.is_some(), r.next.is_some() && r.noise == 0.0, "{kind:?} {prediction:?} step {i}: the move");
                }
                x = out.prev;
            }
            println!("{kind:?} {prediction:?}: {worked} of {} cards worked out", total * 3);
        }
    }
}

#[test]
fn forecasts() {
    let hist: Vec<f32> = (0..40).map(|i| 10.0 + (i as f32 * 0.5).sin() * 3.0).collect();
    let scale = hist.iter().map(|v| v.abs()).sum::<f32>() / 40.0;
    let tokens = ts::Forecast { horizon: 2, samples: (0..9).map(|k| rnd(k, 2)).collect(), context_tokens: vec![1; 40], scale, token_probs: vec![vec![(5, 0.6, 1.2), (6, 0.3, 1.3)]; 2], step_attention: vec![vec![0.1; 10]; 2], ..Default::default() };
    check("Chronos", &families3::forecast(&tokens, &hist, 1), 3);
    for kind in [ts::DistKind::StudentT, ts::DistKind::Normal, ts::DistKind::NegativeBinomial] {
        let d = ts::StepDist::from_raw(kind, &[0.4, 0.2, -0.3], 9.0, 2.0);
        let f = ts::Forecast { horizon: 1, samples: (0..10).map(|k| rnd(k, 1)).collect(), dists: vec![d], loc: 9.0, scale: 2.0, ..Default::default() };
        let s = families3::forecast(&f, &hist, 0);
        check(kind.title(), &s, 2);
        assert!((s[0].output.data[0] - d.mean()).abs() < 1e-4 || kind == ts::DistKind::StudentT && (s[0].output.data[0] - (d.p[1] * 2.0 + 9.0)).abs() < 1e-4);
    }
    let bolt = ts::Forecast { horizon: 1, direct_quantiles: vec![(0.1, vec![7.0]), (0.5, vec![9.5]), (0.9, vec![12.0])], loc: 9.0, scale: 2.0, ..Default::default() };
    check("Bolt", &families3::forecast(&bolt, &hist, 0), 1);
}

#[test]
fn readers_and_writers() {
    let (heads, w, n) = (3, 4, 5);
    let mut g = s2s_run::Glance::of(&rnd(1, heads * w), &rnd(2, n * heads * w), &rnd(3, n * heads * w), heads, w, 1, 0.5);
    let (v, d) = (30, 8);
    let head = rnd(5, v * d);
    g.state = rnd(4, d);
    g.logits = head.chunks(d).map(|r| r.iter().zip(&g.state).map(|(a, b)| a * b).sum()).collect();
    let (keep, rest) = families4::best(&g.logits, 6, Some(29));
    assert!(keep.contains(&29));
    let words = keep.iter().map(|&id| families4::Word { id, text: format!("w{id}"), row: head[id * d..(id + 1) * d].to_vec(), bias: 0.0 }).collect();
    let s = families4::decoder(&g, (0..n).map(|i| i.to_string()).collect(), false, 0, 1, words, rest, Some(29));
    let (a, b) = check("decoder", &s, 5);
    assert_eq!(a, b);
    // The shares on the last card are those of the softmax over the whole vocabulary.
    let all = eqflow::build::softmax(&g.logits);
    for (i, id) in keep.iter().enumerate() {
        assert!((s.last().unwrap().output.data[i] - all[*id]).abs() < 1e-5);
    }
    let (c, u) = (rnd(6, 50), rnd(7, 50));
    let z: Vec<f32> = c.iter().zip(&u).map(|(c, u)| u + 3.0 * (c - u)).collect();
    check("MusicGen", &families4::music(&c, Some(&u), &z, 3.0, 25, 4), 2);
    check("letters", &families4::frame(&c, &[], String::new(), String::new()), 2);
    check("labels", &families4::labels(&c, &[], false), 1);
    check("sounds", &families4::labels(&c, &[], true), 1);
    check("vision-language", &families4::seeing(&[0.1, 0.2, 0.05], 0.35, vec![("a".into(), 2.0), ("b".into(), 1.0)], Some(0.5), 0, "a"), 2);
    let t5 = modeldive_engine::speecht5::Synthesis { ids: vec![1, 2], pieces: vec!["h".into(), "i".into()], mel_before: rnd(8, 16), mel: rnd(9, 16), frames: 2, stop: vec![0.2], alignment: vec![0.7, 0.3], waveform: vec![], sample_rate: 16000 };
    check("SpeechT5", &families4::speaking(&t5, 0, 2), 2);
}
