//! What a model relies on (`rely`), on a small model of every kind: the shares add up to the
//! whole difference, and where the answer is known on paper it is that answer.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_engine::graph::input::Wants;
use modeldive_engine::graph::{Network, Tensor};
use modeldive_engine::image::Image;
use modeldive_engine::rely::{Bench, Blank, Cut, Measure, Subject, Unit, Weights};
use modeldive_engine::{rely_kinds as kinds, rely_more as more};

fn fix(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(p)
}
fn shipped(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../studio/assets/examples").join(p)
}

/// Every measurement on one subject; the shares must add up and every output must be named.
fn all_of(what: &str, s: Subject) -> (Bench, usize, Weights) {
    let b = Bench::new(s).unwrap_or_else(|e| panic!("{what}: {e}"));
    let whole = b.whole().unwrap();
    let o = b.subject.answer(&whole);
    let m = b.subject.measures()[0];
    assert!(o < b.subject.outputs.len(), "{what}: answer {o} has no name");
    let w = b.weigh(o, m, 8, 1, &|_| {}).unwrap_or_else(|e| panic!("{what}: {e}"));
    let tall = w.full.abs().max(w.empty.abs()).max(1.0);
    assert!(w.full.is_finite() && w.empty.is_finite(), "{what}: {} {}", w.full, w.empty);
    assert!((w.sum() - w.difference()).abs() < 2e-3 * tall, "{what}: the parts give {} of {}", w.sum(), w.difference());
    assert_eq!(w.exact, b.n() <= 10, "{what}");
    let t = b.curves(&[Weights::order(&w.share)], o, m, 3, 2, &|_| {}).unwrap();
    assert!((t.given[0].added[0] - w.empty).abs() < 1e-4 * tall && (t.random.removed[0] - w.full).abs() < 1e-4 * tall, "{what}");
    let l = b.shake(false, 1.0, 5, 3, o, m, 3, &|_| {}).unwrap();
    assert!(l[0].changed == 0.0, "{what}");
    if b.subject.noise {
        assert!(b.shake(true, 1.0, 3, 2, o, m, 3, &|_| {}).unwrap().iter().all(|l| l.mean.is_finite()), "{what}");
    }
    if let Some(f) = b.flip(&w.share, o, &|_| {}).unwrap() {
        assert!(!f.parts.is_empty() && b.subject.changed(&whole, &f.scores, o), "{what}");
    }
    let layers = b.layers(o, m, &|_| {}).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(layers.iter().all(|l| l.value.is_finite()), "{what}: {layers:?}");
    if !layers.is_empty() {
        assert!(layers.iter().any(|l| l.lost.abs() > 1e-7), "{what}: no layer makes a difference");
    }
    println!("{what}: {} parts, answer {:?}, {:.4} against {:.4}, {} layers, {} runs", b.n(), b.subject.outputs[o], w.full, w.empty, layers.len(), b.runs());
    (b, o, w)
}

fn cut(parts: usize) -> Cut {
    Cut { parts, ..Cut::default() }
}

/// A picture with a bright shape a third from the top left.
fn picture() -> Image {
    let (w, h) = (64, 48);
    let rgb = (0..w * h).flat_map(|i| { let (x, y) = (i % w, i / w); let on = (10..30).contains(&x) && (8..26).contains(&y); if on { [230.0, 180.0, 60.0] } else { [40.0, 60.0 + y as f32, 90.0] } }).collect();
    Image { width: w, height: h, rgb }
}

fn network(name: &str, feeds: Vec<(String, Tensor)>, net: Network, c: &Cut) -> (Bench, usize, Weights) {
    all_of(name, kinds::network(Arc::new(net), &kinds::Feed { feeds, ..Default::default() }, c).unwrap_or_else(|e| panic!("{name}: {e}")))
}

#[test]
fn networks_of_every_shape() {
    for (file, side) in [("cnn_digits.onnx", 9), ("mlp_digits.onnx", 16), ("conv_autoencoder.onnx", 16)] {
        let net = Network::open(&shipped(file)).unwrap();
        let n: usize = net.inputs[0].concrete(1).iter().product();
        let s = (n as f32).sqrt() as usize;
        let x = (0..n).map(|i| if (s / 3..s / 2 + 1).contains(&(i % s)) { 0.9 } else { 0.0 }).collect();
        let feeds = vec![(net.inputs[0].name.clone(), Tensor::new(net.inputs[0].concrete(1), x))];
        let (b, ..) = network(file, feeds, net, &cut(side));
        assert_eq!(b.n(), side);
    }
    for file in ["gru_wave.onnx", "bilstm_text.onnx", "tiny_transformer.onnx"] {
        let net = Network::open(&shipped(file)).unwrap();
        let feeds = if net.wants() == Wants::Tokens { net.fit_tokens(net.feed_text("the film was good and warm").unwrap()) } else { vec![(net.inputs[0].name.clone(), net.sequence_tensor(&modeldive_engine::graph::input::signal(48, 1, 0, 1)))] };
        network(file, feeds, net, &cut(8));
    }
}

#[test]
fn picture_encoders() {
    for m in ["vit", "deit", "dinov2", "timm_vit"] {
        let v = Arc::new(modeldive_engine::vit::open(&fix(&format!("runners4/{m}"))).unwrap());
        let (b, ..) = all_of(m, kinds::vit(v, &picture(), &cut(9)).unwrap());
        assert!((6..=9).contains(&b.n()));
    }
    let c = Arc::new(modeldive_engine::clip::open(&fix("runners4/clip")).unwrap());
    all_of("clip", kinds::clip(c, &picture(), &["a cat".into(), "a house".into(), "the sea".into()], &cut(9)).unwrap());
}

#[test]
fn forecasters() {
    use modeldive_engine::ts::{Forecaster, Input, Options};
    for m in ["patchtst_point", "patchtst_dist", "bolt", "chronos", "tst_normal", "informer_full", "autoformer"] {
        let f = Arc::new(Forecaster::open(&fix(&format!("runners15/{m}"))).unwrap());
        let n = f.context_length().max(f.history_needed()) + 7;
        let one: Vec<f32> = (0..n).map(|t| 20.0 + 4.0 * (t as f32 * 0.6).sin() + t as f32 * 0.05).collect();
        let input = Input { channels: vec![one; f.channels().max(1)], ..Default::default() };
        let o = Options { samples: 4, seed: 3, ..Default::default() };
        let (b, ..) = all_of(m, kinds::forecaster(f, &input, &o, &cut(6)).unwrap());
        assert_eq!(b.subject.unit, Unit::Amount);
    }
}

fn rec(name: &str) -> (Arc<modeldive_engine::rec::Rec>, Option<Arc<modeldive_engine::rec_data::RecData>>) {
    let dir = fix(&format!("runners18/{name}"));
    let e = modeldive_core::Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let p = e.get("paths").and_then(|p| p.as_array()).and_then(|p| p[0].as_str()).unwrap().to_string();
    let r = modeldive_engine::rec_load::open(&dir.join(p)).unwrap();
    let data = modeldive_engine::rec_data::RecData::open(&dir.join("data.json")).ok().map(Arc::new);
    (Arc::new(r), data)
}

#[test]
fn recommenders_and_the_shares_of_a_factor_model_on_paper() {
    use modeldive_engine::rec::{Body, Query};
    for m in ["rec_sasrec", "rec_bert4rec", "rec_mf", "rec_neumf", "rec_two_tower", "rec_wide_deep", "rec_deepfm", "rec_dcnv2"] {
        let (r, data) = rec(m);
        let first = r.first_item;
        let q = if r.arch.sequential() { Query { user: None, history: (first..first + 5).collect() } } else { Query { user: Some(1), history: vec![first] } };
        all_of(m, more::recommender(r, &q, data, &cut(8)).unwrap());
    }
    // score = u·v + bias + …, so a number of the user is worth exactly (u − mean u) · v.
    let (r, data) = rec("rec_mf");
    let Body::Mf { user, item, ub, .. } = &r.body else { panic!() };
    let q = Query { user: Some(1), history: Vec::new() };
    let b = Bench::new(more::recommender(r.clone(), &q, data, &cut(64)).unwrap()).unwrap();
    let o = 2;
    let w = b.weigh(o, Measure::Score, 6, 1, &|_| {}).unwrap();
    let mean = |t: &modeldive_engine::rec::Table, k: usize| (0..t.rows).map(|i| t.row(i)[k]).sum::<f32>() / t.rows as f32;
    let v = item.row(r.first_item + o);
    for k in 0..user.d {
        let want = (user.row(1)[k] - mean(user, k)) * v[k];
        assert!((w.share[k] - want).abs() < 1e-4 && (w.alone[k] - want).abs() < 1e-4, "{k}: {} {want}", w.share[k]);
    }
    let want = ub[1] - ub.iter().sum::<f32>() / ub.len() as f32;
    assert!((w.share[user.d] - want).abs() < 1e-4);
}

#[test]
fn graph_networks() {
    use modeldive_engine::gnn_data::bundled;
    let open = |p: PathBuf| Arc::new(modeldive_engine::gnn_load::open(&p).unwrap());
    let net = open(shipped("karate_gcn.pt"));
    let g = bundled("karate").unwrap();
    for way in [0, 1] {
        let (b, ..) = all_of("karate", more::graph(net.clone(), &g, 8, &Cut { parts: 10, way, ..Cut::default() }).unwrap());
        assert!(b.n() == 10);
    }
    let net = open(shipped("mutag_gin.pt"));
    let id = net.dataset.clone().unwrap_or_else(|| "mutag".into());
    let g = bundled(&id.to_lowercase()).unwrap();
    all_of("mutag", more::graph(net, &g, 3, &Cut { parts: 10, way: 1, ..Cut::default() }).unwrap());
}

#[test]
fn text_encoders() {
    let open = |m: &str| Arc::new(modeldive_engine::encoder::Encoder::open(&fix(m)).unwrap());
    let text = "the small boat came home before the storm";
    for (m, pair) in [("runners1/bert_cls", None), ("runners1/bert_ner", None), ("runners1/bert_embed", None), ("runners1/bert_embed", Some("a ship in the harbour")), ("runners1/roberta_cls", None)] {
        let e = open(m);
        for blank in [Blank::Mask, Blank::Remove, Blank::Pad] {
            all_of(m, more::encoder(e.clone(), text, pair, &Cut { parts: 6, blank: Some(blank), ..Cut::default() }).unwrap());
        }
    }
    let e = open("runners1/bert_mlm");
    let masked = format!("the small {} came home before the storm", e.tokenizer.mask_text().unwrap());
    let (b, ..) = all_of("bert_mlm", more::encoder(e, &masked, None, &cut(7)).unwrap());
    assert_eq!(b.subject.unit, Unit::LogChance);
    let e = open("runners1/bert_qa");
    all_of("bert_qa", more::encoder(e, "what came home", Some(text), &cut(8)).unwrap());
}

#[test]
fn policies() {
    use modeldive_engine::rl_policy::{episode, Policy};
    for m in ["ppo_cartpole.zip", "dqn_mountaincar.zip", "sac_pendulum.zip", "td3_pendulum.zip", "a2c_acrobot.zip"] {
        let p = Arc::new(Policy::open(&fix(&format!("runners14/{m}"))).unwrap());
        let seen: Vec<Vec<f32>> = episode(&p, p.env.unwrap(), 3).unwrap().into_iter().map(|f| f.obs).collect();
        let at = seen[seen.len() / 3].clone();
        let (b, ..) = all_of(m, more::policy(p.clone(), &at, &seen, &Cut::default()).unwrap());
        assert_eq!(b.n(), p.obs_dim);
    }
}

#[test]
fn listeners() {
    use modeldive_engine::audio_model::open;
    let s: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.09).sin() * if i % 5000 < 2500 { 0.4 } else { 0.05 }).collect();
    for m in ["ast", "w2v_cls", "hubert_base", "wavlm_stable_cls", "w2v_ctc"] {
        let a = open(&fix(&format!("runners13/{m}"))).unwrap();
        match more::sound(&a, &s, None, &[], &cut(6)) {
            Ok(x) => {
                all_of(m, x);
            }
            // An untrained recogniser may hear nothing in a hum.
            Err(e) => assert!(m == "w2v_ctc" && e.to_string().contains("nothing"), "{m}: {e}"),
        }
    }
}

#[test]
fn translators() {
    for (m, text) in [("marian", "the boat came home"), ("t5_v1_0", "the boat came home"), ("m2m100", "the boat came home")] {
        let s = Arc::new(modeldive_engine::seq2seq::open(&fix(&format!("runners3/{m}"))).unwrap());
        let g = s.gen.clone().greedy(6);
        let (b, ..) = all_of(m, more::translation(s, text, None, &g, &cut(8)).unwrap_or_else(|e| panic!("{m}: {e}")));
        assert_eq!(b.subject.unit, Unit::Words);
        // The start of a word's own line: the whole text is the mean of its words.
        let r = b.whole().unwrap();
        let n = b.subject.outputs.len() - 1;
        let mean = (1..=n).map(|k| b.subject.value(&r, k, Measure::Score)).sum::<f32>() / n as f32;
        assert!((mean - b.subject.value(&r, 0, Measure::Score)).abs() < 1e-5);
    }
}

#[test]
fn generators() {
    for m in ["dcgan_g.pt", "glow.pt", "realnvp.pt", "sg2_ckpt.pt"] {
        let g = Arc::new(modeldive_engine::gen::Gen::open(&fix(&format!("runners17/{m}"))).unwrap());
        let z = g.z_from_seed(4);
        let (b, ..) = all_of(m, more::generator(g, &z, 0.7, 0.7, &cut(6)).unwrap());
        assert_eq!(b.subject.drawn.as_ref().unwrap()(&vec![true; b.n()]).is_some(), m != "realnvp.pt");
    }
}

#[test]
fn the_shares_of_a_linear_network_are_weight_times_distance() {
    // y = 2a − 3b + 0.5c + 1, exported as one Gemm.
    use modeldive_core::Json;
    use modeldive_engine::graph::{Family, Node, Port};
    let w = [2.0f32, -3.0, 0.5];
    let port = |n: &str, k: usize| Port { name: n.into(), dims: vec![Some(1), Some(k)], integer: false };
    let net = Network {
        nodes: vec![Node::new("g", "Gemm", &["x", "w", "b"], &["y"], Json::object())],
        weights: [("w".to_string(), Arc::new(Tensor::new(vec![3, 1], w.to_vec()))), ("b".to_string(), Arc::new(Tensor::new(vec![1], vec![1.0])))].into(),
        inputs: vec![port("x", 3)],
        outputs: vec![port("y", 1)],
        family: Family::Mlp,
        params: 4,
        census: Vec::new(),
        origin: String::new(),
        labels: Vec::new(),
        feature_names: vec!["a".into(), "b".into(), "c".into()],
        vocab: Vec::new(),
        embedding: None,
        opset: 13,
        dtypes: Default::default(),
        torch: None,
    };
    let x = [4.0f32, 1.0, -2.0];
    let rows = vec![vec![0.0, 2.0, 2.0], vec![2.0, 4.0, 0.0], vec![4.0, 3.0, 1.0]];
    let mean = [2.0f32, 3.0, 1.0];
    let feed = kinds::Feed { feeds: vec![("x".into(), Tensor::new(vec![1, 3], x.to_vec()))], rows, typed: 0, text: String::new() };
    let b = Bench::new(kinds::network(Arc::new(net), &feed, &Cut::default()).unwrap()).unwrap();
    let r = b.weigh(0, Measure::Score, 0, 1, &|_| {}).unwrap();
    for i in 0..3 {
        let want = w[i] * (x[i] - mean[i]);
        assert!((r.share[i] - want).abs() < 1e-5 && (r.alone[i] - want).abs() < 1e-5 && (r.only[i] - want).abs() < 1e-5, "{i}: {} {want}", r.share[i]);
    }
    assert_eq!(b.subject.parts[1].name, "b");
}
