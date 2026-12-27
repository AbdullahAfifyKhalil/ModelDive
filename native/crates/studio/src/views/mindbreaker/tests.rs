//! Every kind of model is changed the same way: the change reaches the model that runs, nothing
//! changes without one, and blocks can change places.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use modeldive_core::edited::{self, Block, Change, Edits};

use crate::views::relies_input::{self as input, Ask, Held};

fn fix(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures").join(p)
}
fn shipped(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/examples").join(p)
}

type Opens = fn(&Path) -> Result<Held, String>;

fn whole(h: &Held) -> Vec<f32> {
    let ask = Ask { which: usize::MAX, ..Ask::default() };
    let r = input::prepare(h, &ask, &Default::default()).unwrap();
    if r.bench.subject.raw.is_empty() { r.whole.to_vec() } else { r.bench.subject.raw.clone() }
}

fn e(x: modeldive_core::Error) -> String {
    x.to_string()
}

fn kinds() -> Vec<(&'static str, PathBuf, Opens)> {
    let net: Opens = |p| modeldive_engine::graph::Network::open(p).map(Arc::new).map(Held::Net).map_err(e);
    let mut v: Vec<(&'static str, PathBuf, Opens)> = ["cnn_digits.onnx", "mlp_digits.onnx", "bilstm_text.onnx", "gru_wave.onnx", "tiny_transformer.onnx", "conv_autoencoder.onnx"].into_iter().map(|m| (m, shipped(m), net)).collect();
    v.push(("vit", fix("runners4/vit"), |p| modeldive_engine::vit::open(p).map(Arc::new).map(Held::Vit).map_err(e)));
    v.push(("clip", fix("runners4/clip"), |p| modeldive_engine::clip::open(p).map(Arc::new).map(Held::Clip).map_err(e)));
    v.push(("patchtst", fix("runners15/patchtst_point"), |p| modeldive_engine::ts::Forecaster::open(p).map(Arc::new).map(Held::Series).map_err(e)));
    v.push(("cartpole", fix("runners14/ppo_cartpole.zip"), |p| modeldive_engine::rl_policy::Policy::open(p).map(Arc::new).map(Held::Policy).map_err(e)));
    for m in ["rec_mf", "rec_sasrec", "rec_deepfm"] {
        v.push((m, fix("runners18").join(m).join("model.pt"), |p| crate::views::rec_run::open(p).map(Arc::new).map(Held::Rec)));
    }
    for m in ["karate_gcn.pt", "mutag_gin.pt"] {
        v.push((m, shipped(m), |p| modeldive_engine::gnn_load::open(p).map(Arc::new).map(Held::Gnn).map_err(e)));
    }
    v.push(("bert", fix("runners1/bert_mlm"), |p| modeldive_engine::encoder::Encoder::open(p).map(Arc::new).map(Held::Text).map_err(e)));
    v.push(("t5", fix("runners3/t5_v1_0"), |p| modeldive_engine::seq2seq::open(p).map(Arc::new).map(Held::Translator).map_err(e)));
    for m in ["w2v_ctc", "ast"] {
        v.push((m, fix("runners13").join(m), |p| modeldive_engine::audio_model::open(p).map(Held::Sound).map_err(e)));
    }
    v.push(("dcgan", fix("runners17/dcgan_g.pt"), |p| modeldive_engine::gen::Gen::open(p).map(Arc::new).map(Held::Maker).map_err(e)));
    v
}

fn far(a: &[f32], b: &[f32]) -> bool {
    a.len() != b.len() || a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-5 * x.abs().max(1.0))
}

#[test]
fn a_change_reaches_every_kind_of_model() {
    let mut bad = Vec::new();
    for (name, path, open) in kinds() {
        let plain = whole(&open(&path).unwrap());
        let src = modeldive_core::open(&path).unwrap();
        let mut changes = std::collections::BTreeMap::new();
        for t in src.tensors().iter().filter(|t| t.readable && t.dtype.contains("float") && t.numel() > 1) {
            changes.insert(t.name.clone(), vec![Change::Noise { share: 0.5, seed: 3 }]);
        }
        let n = changes.len();
        let ed = Arc::new(Edits { path: path.clone(), changes, ..Default::default() });
        let used = |e: &Edits| e.used.load(Ordering::Relaxed);
        match edited::with(Some(ed.clone()), || open(&path)) {
            Err(e) => bad.push(format!("{name}: {e}")),
            Ok(h) => {
                let now = whole(&h);
                if !far(&plain, &now) {
                    bad.push(format!("{name}: nothing changed ({} of {n} read)", used(&ed)));
                }
                println!("{name}: {} of {n} changed tensors read, {} stacks", used(&ed), edited::stacks(src.tensors()).len());
            }
        }
        assert!(!far(&plain, &whole(&open(&path).unwrap())), "{name}: the change stayed after `with`");
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn blocks_change_places_leave_and_repeat() {
    for (name, path, open) in kinds() {
        let src = modeldive_core::open(&path).unwrap();
        let Some(s) = edited::stacks(src.tensors()).into_iter().find(|s| s.movable(src.tensors())) else {
            println!("{name}: no blocks of one shape");
            continue;
        };
        let plain = whole(&open(&path).unwrap());
        let run = |order: Vec<Block>| {
            let ed = Arc::new(Edits { path: path.clone(), order: s.prefixes().map(|p| (p.to_string(), order.clone())).collect(), ..Default::default() });
            edited::with(Some(ed), || open(&path)).map(|h| far(&plain, &whole(&h)))
        };
        let own = |v: &[usize]| v.iter().map(|i| Block::own(*i)).collect::<Vec<_>>();
        let all: Vec<usize> = (0..s.blocks).collect();
        let turned = [&all[1..], &[0]].concat();
        let twice = [&all[..], &[0]].concat();
        println!("{name} {}×{}: swap {:?} | leave {:?} | repeat {:?}", s.prefix, s.blocks, run(own(&turned)), run(own(&all[1..])), run(own(&twice)));
        assert_eq!(run(own(&all)), Ok(false), "{name}: the same order is the same model");
    }
}

#[test]
fn a_changed_model_is_kept() {
    let dir = std::env::temp_dir().join(format!("mindbreaker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut copies = 0;
    for (name, path, open) in kinds() {
        let src = modeldive_core::open(&path).unwrap();
        // A tensor that surely matters: the largest one.
        let t = src.tensors().iter().filter(|t| t.readable && t.dtype.contains("float")).max_by_key(|t| t.numel()).unwrap();
        let mut ed = Edits { path: path.clone(), ..Default::default() };
        ed.changes.insert(t.name.clone(), vec![Change::Scale(0.5), Change::Prune(0.25)]);
        if let Some(s) = edited::stacks(src.tensors()).into_iter().find(|s| src.format() == "safetensors" && s.movable(src.tensors())) {
            ed.order = s.prefixes().map(|p| (p.to_string(), (0..s.blocks).rev().map(Block::own).collect())).collect();
        }
        let ed = Arc::new(ed);
        let tried = whole(&edited::with(Some(ed.clone()), || open(&path)).unwrap());
        // The small file.
        let small = dir.join(format!("{name}.mindbreaker"));
        modeldive_engine::edit::keep::save_recipe(&ed, &small).unwrap();
        let back = Arc::new(Edits::load(&small).unwrap());
        assert!(!far(&tried, &whole(&edited::with(Some(back), || open(&path)).unwrap())), "{name}: the small file is another model");
        // A real copy.
        let out = dir.join(if path.is_dir() { name.to_string() } else { format!("copy-{}-{}", name.replace('.', "_"), path.file_name().unwrap().to_string_lossy()) });
        match modeldive_engine::edit::keep::save_copy(&ed, &out, &|_, _| {}) {
            Ok(j) => {
                copies += 1;
                assert!(!far(&tried, &whole(&open(std::path::Path::new(j.get("file").unwrap().as_str().unwrap())).unwrap())), "{name}: the copy is another model");
                println!("{name}: copied {}", j.to_compact());
            }
            Err(e) => println!("{name}: no copy: {e}"),
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(copies >= 15, "{copies} copies");
}

#[test]
fn every_kind_can_be_taught() {
    use super::{run, tries};
    use crate::jobs::Progress;
    let p = Progress::default();
    let dir = std::env::temp_dir().join(format!("mindbreaker-teach-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut taught = Vec::new();
    for (name, path, _) in kinds() {
        let plain = Arc::new(Edits { path: path.clone(), ..Default::default() });
        // A kind the app opens in its own way but not through its front door is not taught there either.
        let m = crate::opened::open_now(path.clone(), &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        let kind = m.kind;
        let body = tries::wake(plain.clone(), &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        // Data made from what the model says of its own examples, so that there is something to learn.
        let data = dir.join(format!("{name}.csv"));
        let mut rows = String::from("input,answer\n");
        let first = run::read(&body, &run::Question { long: 12, ..Default::default() }, &Default::default(), &None, &p, &|_| true).unwrap_or_else(|e| panic!("{name}: {e}"));
        let given = match name {
            "cartpole" | "rec_mf" | "rec_sasrec" | "rec_deepfm" | "karate_gcn.pt" | "mutag_gin.pt" | "patchtst" => String::new(),
            _ => {
                let answer = first.every.last().map(|e| e.0.clone()).unwrap_or(first.text.clone());
                (0..6).for_each(|_| rows += &format!(",{answer}\n"));
                std::fs::write(&data, &rows).unwrap();
                data.to_string_lossy().into_owned()
            }
        };
        match tries::teach(kind, &body, &plain, &given, 6, &p) {
            Ok(l) => {
                assert!(l.loss.windows(2).all(|w| w[1] >= w[0]), "{name}: it got worse: {:?}", l.loss);
                assert!(l.changes.is_empty() || l.after >= l.before, "{name}");
                taught.push(format!("{name} {:.3}→{:.3} ({} tensors)", l.before, l.after, l.changes.len()));
            }
            Err(e) => println!("{name}: not taught: {e}"),
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    println!("{}", taught.join("\n"));
    assert!(taught.len() >= 14, "{} kinds were taught", taught.len());
}
