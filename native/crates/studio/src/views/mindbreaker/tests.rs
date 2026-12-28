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
        for (what, order) in [("swap", own(&turned)), ("leave", own(&all[1..])), ("repeat", own(&twice))] {
            assert_eq!(run(order), Ok(true), "{name}: {what}");
        }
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

/// Two groups of examples a kind can read, from its own.
fn groups(b: &super::run::Body, dir: &Path) -> (Vec<String>, Vec<String>) {
    use super::texts;
    if let Some(p) = texts::ready(b).first() {
        return (texts::lines(p.1), texts::lines(p.2));
    }
    let super::run::Body::Any(h) = b else { unreachable!() };
    let made = |k: usize| -> Vec<String> {
        (0..2)
            .map(|i| {
                let seed = k * 2 + i;
                let f = match input::fields(h).0 {
                    input::Field::Picture => {
                        let f = dir.join(format!("p{seed}.png"));
                        let px: Vec<u8> = (0..64 * 64).flat_map(|q| if k == 0 { [250, (q % 64) as u8, seed as u8 * 9] } else { [(q / 64) as u8, 30, 200 + seed as u8] }).collect();
                        std::fs::write(&f, modeldive_core::datatk::media::encode_png(&modeldive_core::datatk::media::Img { w: 64, h: 64, c: 3, px })).unwrap();
                        f
                    }
                    input::Field::Sound => {
                        let f = dir.join(format!("s{seed}.wav"));
                        let w: Vec<f32> = (0..24_000).map(|t| (t as f32 * if k == 0 { 0.05 } else { 0.9 } * (1.0 + 0.1 * i as f32)).sin() * 0.4).collect();
                        std::fs::write(&f, modeldive_engine::vits::wav_bytes(&w, 16_000)).unwrap();
                        f
                    }
                    _ => {
                        let f = dir.join(format!("t{seed}.csv"));
                        let rows: String = (0..200).map(|t| { let v = if k == 0 { t as f32 * 0.1 } else { (t as f32 * 0.7 + i as f32).sin() }; format!("{v},{},{},{},{},{},{}\n", v + 1.0, v * 2.0, v - 1.0, v * 0.5, v + 0.3, v * 1.1) }).collect();
                        std::fs::write(&f, "a,b,c,d,e,f,g\n".to_string() + &rows).unwrap();
                        f
                    }
                };
                f.to_string_lossy().into_owned()
            })
            .collect()
    };
    (made(0), made(1))
}

#[test]
fn a_behaviour_is_found_changed_and_written_in_every_kind() {
    use super::run::{self, Touch, Turned};
    use crate::jobs::Progress;
    use modeldive_engine::edit::room::{Cut, Tool};
    let p = Progress::default();
    let dir = std::env::temp_dir().join(format!("mindbreaker-find-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (mut found, mut kept, mut bad) = (0, 0, Vec::new());
    let voice: (&str, PathBuf, Opens) = ("vits", fix("runners13/vits"), |_| Err(String::new()));
    for (name, path, _) in kinds().into_iter().chain([voice]) {
        let plain = Arc::new(Edits { path: path.clone(), ..Default::default() });
        let body = super::tries::wake(plain.clone(), &p).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (with, without) = groups(&body, &dir);
        let f = match run::find(&body, &with, &without, &p) {
            Ok(f) => f,
            // Two tables of factors have nothing between the way in and the answer.
            Err(e) if matches!(name, "rec_mf" | "rec_deepfm") => { println!("{name}: {e}"); continue }
            Err(e) => { bad.push(format!("{name}: {e}")); continue }
        };
        found += 1;
        let q = run::Question { long: 12, text: if name == "vits" { "hello".into() } else { String::new() }, ..Default::default() };
        let ask = |t: &Touch| run::read(&body, &q, t, &None, &p, &|_| true).unwrap();
        let was = ask(&Touch::default());
        for (tool, strength) in [(Tool::Push, 3.0), (Tool::Remove, 1.0)] {
            let cut = Cut { tool, strength, centre: f.best as f32, from: f.best, radius: 1.0, dirs: f.floors.iter().map(|x| x.dir.clone()).collect(), attention: true, mlp: true, ..Default::default() };
            let touch = Touch::new(&cut, &f.taps);
            let now = ask(&touch);
            let moved = far(&was.numbers, &now.numbers) || was.text != now.text || was.sound != now.sound;
            if !moved && tool == Tool::Push {
                bad.push(format!("{name}: a push of 3 changes nothing"));
            }
            assert!(!far(&was.numbers, &ask(&Touch::default()).numbers), "{name}: the change stayed");
            let out = dir.join(format!("{name}-{tool:?}")).join(path.file_name().unwrap());
            let turned = Turned { touch, now: body.clone(), question: q.clone(), layers: f.taps.len() };
            match run::keep(&plain, &cut, Some(&turned), &out, &p) {
                Ok(j) => { kept += 1; println!("{name} {tool:?}: {} floors, best {}, moved {moved}, saved {}", f.floors.len(), f.best, j.get("copy").is_some_and(|c| *c == true.into())) }
                Err(e) => println!("{name} {tool:?}: {} floors, best {}, moved {moved}, not saved: {e}", f.floors.len(), f.best),
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    assert!(bad.is_empty(), "{bad:#?}");
    assert!(found >= 14 && kept >= 8, "{found} found, {kept} written");
}

#[test]
fn answers_are_compared_by_what_they_are() {
    use super::run::Reading;
    let amount = |v: f32| Reading { amount: true, says: vec![("y".into(), v)], numbers: vec![v], ..Default::default() };
    assert!(amount(3.0).differs(&amount(900.0)) && !amount(3.0).differs(&amount(3.0)));
    let sound = |k: f32| Reading { sound: Some(((0..100).map(|i| (i as f32).sin() * k).collect(), 16_000)), ..Default::default() };
    assert!(sound(1.0).differs(&sound(2.0)) && !sound(1.0).differs(&sound(1.0)));
}

/// Lines and support vectors keep their numbers in the file twice: a change reaches the one that runs.
#[test]
fn classic_models_follow_their_changes() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../core/tests/fixtures");
    let mut done = 0;
    for f in ["sk_linsvc_bin.pkl", "sk_linsvc.pkl", "sk_svc_bin.pkl", "sk_forest_reg.joblib", "xgb_reg.ubj"] {
        let path = dir.join(f);
        let src = modeldive_core::open(&path).unwrap();
        let open = |p: &Path| modeldive_engine::graph::Network::open(p).map(Arc::new).map(Held::Net);
        let plain = whole(&open(&path).unwrap());
        for t in src.tensors().iter().filter(|t| t.dtype.contains("float") && t.numel() > 2) {
            let mut ed = Edits { path: path.clone(), ..Default::default() };
            ed.changes.insert(t.name.clone(), vec![Change::Scale(-2.0)]);
            let ed = Arc::new(ed);
            let moved = edited::with(Some(ed.clone()), || open(&path)).map(|h| far(&plain, &whole(&h))).unwrap();
            println!("{f} {} {:?}: moved {moved}, read {}", t.name, t.shape, ed.used.load(Ordering::Relaxed));
            // One row may stand on the same side of every threshold as before.
            assert!(moved || t.name.contains("threshold"), "{f} {}", t.name);
            done += usize::from(moved);
        }
    }
    assert!(done >= 9, "{done}");
}

/// Every kind can be walked through: input, layers with their numbers, answer, and a way that joins them.
#[test]
fn every_kind_has_a_world() {
    use crate::views::world_any as any;
    use std::collections::HashSet;
    let p = crate::jobs::Progress::default();
    let th = modeldive_ui::Theme::dark();
    let voice: (&str, PathBuf, Opens) = ("vits", fix("runners13/vits"), |_| Err(String::new()));
    for (name, path, _) in kinds().into_iter().chain([voice]) {
        let body = super::tries::wake(Arc::new(Edits { path: path.clone(), ..Default::default() }), &p).unwrap();
        let q = super::run::Question { long: 4, text: if name == "vits" { "hello".into() } else { String::new() }, ..Default::default() };
        let w = match any::walk(&body, &q, &p) {
            Ok(w) => w,
            Err(e) if matches!(name, "rec_mf" | "rec_deepfm") => { println!("{name}: {e}"); continue }
            Err(e) => panic!("{name}: {e}"),
        };
        let s = any::build(&w, &th, &["Tensors"], "3-D world", "x".into());
        let ids: HashSet<&str> = s.nodes.iter().map(|n| n.id.as_str()).collect();
        println!("{name}: {} of {} layers, {} parts, {} bricks, {} links: {}", w.floors.len(), w.layers, s.nodes.len(), s.nodes.iter().map(|n| n.cells.len()).sum::<usize>(), s.edges.len(), w.floors.iter().map(|f| f.name.as_str()).take(6).collect::<Vec<_>>().join(", "));
        assert_eq!(ids.len(), s.nodes.len(), "{name}: two parts of one name");
        assert!(s.nodes.iter().any(|n| n.id.starts_with("in")) && s.nodes.iter().any(|n| n.id.starts_with("out")) && !w.floors.is_empty(), "{name}");
        for e in &s.edges {
            assert!(ids.contains(e.a.as_str()) && ids.contains(e.b.as_str()), "{name}: {} joins {} and {}", e.id, e.a, e.b);
        }
        // A number's column is as high as the number says, not as where it stands.
        if let Some(modeldive_engine::rely::Shown::Numbers(v)) = &w.shown {
            let top = v.iter().fold(1e-9f32, |m, x| m.max(x.abs()));
            for (i, x) in v.iter().take(40).enumerate() {
                let lit = s.nodes.iter().find(|n| n.id == format!("in{i}")).unwrap().cells.len();
                assert!((lit as f32 - x.abs() / top * 12.0).abs() <= 1.0, "{name}: number {i} is {x} of {top}, {lit} bricks are lit");
            }
        }
        for n in s.nodes.iter().filter(|n| n.id.starts_with("in")) {
            assert!(n.p[0].abs() < 1.3 && (0.0..2.3).contains(&n.p[1]), "{name}: {} is out of sight at {:?}", n.id, n.p);
        }
        // Whoever walks (scale 4, a head at 1.6 m) meets nothing on the way between the layers.
        for n in s.nodes.iter().filter(|n| n.id.starts_with('L')) {
            assert!(n.p[1] > 0.55 || n.p[0].abs() > 0.3, "{name}: {} stands on the way", n.id);
        }
        for n in &s.nodes {
            assert!(n.p.iter().chain(n.box_size.iter().flatten()).chain(n.cells.iter().flat_map(|c| c.d.iter().chain(&c.h))).all(|v| v.is_finite()), "{name}: {}", n.id);
        }
    }
}

/// How long it takes to wake a real model again, with one weight changed. `MODELDIVE_BIG` names it.
#[test]
#[ignore]
fn waking_again_is_quick() {
    let path = PathBuf::from(std::env::var("MODELDIVE_BIG").unwrap());
    let p = crate::jobs::Progress::default();
    let plain = Edits { path: path.clone(), ..Default::default() };
    let src = modeldive_core::open(&path).unwrap();
    let name = src.tensors().iter().filter(|t| t.shape.len() == 2).map(|t| t.name.clone()).nth(20).unwrap();
    drop(src);
    let mut held = Vec::new();
    for i in 0..4 {
        let t = std::time::Instant::now();
        let e = if i == 0 { plain.clone() } else { Edits { changes: [(name.clone(), vec![modeldive_core::edited::Change::Scale(1.0 + i as f32 / 50.0)])].into(), ..plain.clone() } };
        let opened = crate::opened::edited_now(Arc::new(e.clone()), &p).unwrap();
        let a = t.elapsed();
        drop(opened);
        let t = std::time::Instant::now();
        let b = super::tries::wake(Arc::new(e), &p).unwrap();
        let w = t.elapsed();
        let t = std::time::Instant::now();
        let q = super::run::Question { long: 1, text: "The capital of France is".into(), ..Default::default() };
        let r = super::run::read(&b, &q, &Default::default(), &None, &p, &|_| true).unwrap();
        let first = t.elapsed();
        let t = std::time::Instant::now();
        super::run::read(&b, &q, &Default::default(), &None, &p, &|_| true).unwrap();
        println!("{i}: opened in {a:.2?}, awake in {w:.2?}, first answer {first:.2?}, next {:.2?}: {:?}", t.elapsed(), r.text);
        held.push(b);
    }
}
