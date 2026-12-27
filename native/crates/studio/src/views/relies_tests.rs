//! The page on its own example for every kind: the input is built, the shares add up, and every
//! part and output has a name to show.

use std::path::{Path, PathBuf};

use super::*;
use input::{prepare, Held};
use modeldive_engine::rely::Cut;

fn fix(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures").join(p)
}
fn shipped(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/examples").join(p)
}

fn on_example(what: &str, h: Held) -> (Ready, Weights) {
    let parts = if matches!(h, Held::Net(_) | Held::Vit(_) | Held::Clip(_)) { 9 } else { 8 };
    let ask = Ask { which: usize::MAX, cut: Cut { parts, ..Cut::default() }, ..Ask::default() };
    let r = prepare(&h, &ask, &Default::default()).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(!r.note.is_empty() && r.which < r.choices, "{what}: {} of {}", r.which, r.choices);
    let m = r.bench.subject.measures()[0];
    let w = r.bench.weigh(r.answer, m, 4, 1, &|_| {}).unwrap();
    assert!((w.sum() - w.difference()).abs() < 2e-3 * w.full.abs().max(w.empty.abs()).max(1.0), "{what}: {} of {}", w.sum(), w.difference());
    let names = Relies::names(&r);
    assert!(names.len() >= 2 && r.outputs.len() == r.bench.subject.outputs.len(), "{what}");
    assert!(!Relies::verdict(&r, &w, (r.answer, m, 0), &r.outputs[r.answer]).is_empty());
    println!("{what}: {} | {} parts ({} ...) | {:?} {:.3} against {:.3} | {} choices", r.note, names.len(), names[0], r.outputs[r.answer], w.full, w.empty, r.choices);
    (r, w)
}

fn net(p: &Path) -> Held {
    Held::Net(Arc::new(modeldive_engine::graph::Network::open(p).unwrap()))
}

#[test]
fn networks() {
    for m in ["cnn_digits.onnx", "mlp_digits.onnx", "bilstm_text.onnx", "gru_wave.onnx", "tiny_transformer.onnx", "conv_autoencoder.onnx"] {
        on_example(m, net(&shipped(m)));
    }
}

#[test]
fn pictures() {
    on_example("vit", Held::Vit(Arc::new(modeldive_engine::vit::open(&fix("runners4/vit")).unwrap())));
    on_example("clip", Held::Clip(Arc::new(modeldive_engine::clip::open(&fix("runners4/clip")).unwrap())));
}

#[test]
fn forecasters_and_policies() {
    let (r, _) = on_example("patchtst", Held::Series(Arc::new(modeldive_engine::ts::Forecaster::open(&fix("runners15/patchtst_point")).unwrap())));
    assert!(!r.ahead.is_empty());
    let (r, _) = on_example("cartpole", Held::Policy(Arc::new(modeldive_engine::rl_policy::Policy::open(&fix("runners14/ppo_cartpole.zip")).unwrap())));
    assert!(r.choices > 5);
}

#[test]
fn recommenders_and_graphs() {
    for m in ["rec_mf", "rec_sasrec", "rec_deepfm"] {
        let dir = fix("runners18").join(m);
        let p = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).find(|p| p.extension().is_none_or(|e| e != "onnx") && super::super::rec_run::open(p).is_ok()).unwrap_or(dir);
        on_example(m, Held::Rec(Arc::new(super::super::rec_run::open(&p).unwrap())));
    }
    for m in ["karate_gcn.pt", "mutag_gin.pt"] {
        let (r, _) = on_example(m, Held::Gnn(Arc::new(modeldive_engine::gnn_load::open(&shipped(m)).unwrap())));
        assert!(r.places.iter().any(|p| *p != [0.0; 2]));
    }
    // A width that no real dataset has.
    on_example("gat", Held::Gnn(Arc::new(modeldive_engine::gnn_load::open(&fix("runners16/gat.pt")).unwrap())));
}

#[test]
fn texts_and_sounds() {
    for m in ["bert_mlm", "bert_cls", "bert_ner", "bert_qa", "bert_embed"] {
        on_example(m, Held::Text(Arc::new(modeldive_engine::encoder::Encoder::open(&fix("runners1").join(m)).unwrap())));
    }
    on_example("t5", Held::Translator(Arc::new(modeldive_engine::seq2seq::open(&fix("runners3/t5_v1_0")).unwrap())));
    for m in ["w2v_ctc", "ast"] {
        on_example(m, Held::Sound(modeldive_engine::audio_model::open(&fix("runners13").join(m)).unwrap()));
    }
    on_example("dcgan", Held::Maker(Arc::new(modeldive_engine::gen::Gen::open(&fix("runners17/dcgan_g.pt")).unwrap())));
}

#[test]
fn warns_when_the_shares_mean_nothing() {
    let flat = Weights { full: 2.0, empty: 2.0, share: vec![0.0; 3], error: vec![0.0; 3], exact: true, ..Default::default() };
    assert_eq!(doubts(&flat).len(), 1);
    let cancel = Weights { full: 1.0, empty: 1.01, share: vec![1.0, -1.01], error: vec![0.0; 2], exact: true, ..Default::default() };
    assert_eq!(doubts(&cancel).len(), 1);
    let rough = Weights { full: 3.0, empty: 0.0, share: vec![2.0, 1.0], error: vec![1.0, 1.0], ..Default::default() };
    assert_eq!(doubts(&rough).len(), 1);
    let good = Weights { full: 3.0, empty: 0.0, share: vec![2.0, 1.0], error: vec![0.1, 0.1], ..Default::default() };
    assert!(doubts(&good).is_empty());
}

#[test]
fn likeness_of_two_runs() {
    assert!((alike(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-6);
    assert!((alike(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-6);
}

#[test]
fn a_voice_rests_on_its_words() {
    let m = modeldive_engine::audio_model::open(&fix("runners13/vits")).unwrap();
    let (r, w) = on_example("vits", Held::Voice(Arc::new(m)));
    assert!(w.full > 0.99 && r.outputs.len() == 4);
}
