//! The Equations style shows the run's own numbers: every card's terms give the value on it, and
//! the values are the engine's. Language models are compared with an independent forward pass;
//! networks with the tensors their run recorded.
//!
//! MODELDIVE_EQ_MODELS="dir:dir" adds language models that are not in the repository.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_engine::graph::{input::Wants, Flow, Network};
use modeldive_engine::inspect::Sampling;
use modeldive_engine::math::token::Follow;
use modeldive_studio::views::eqflow::{self, lm, nets};

fn here(p: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(p)
}

fn one_lm(path: &Path) {
    let src = modeldive_core::readers::open(path).unwrap();
    let e = Arc::new(modeldive_studio::load_engine(src.as_ref(), &Default::default()).unwrap_or_else(|e| panic!("{}: {e}", path.display())));
    let m = &e.model;
    let ids: Vec<u32> = (0..14u32).map(|i| (i * 7 + 3) % m.vocab as u32).collect();
    let whole = modeldive_engine::math::step::engine_trace(m, &ids).unwrap();
    let (h, layers) = (m.hidden, m.blocks.len());
    let mut f = Follow::new(m, Default::default());
    let texts: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
    // Forwards, then back to an earlier token, then on: the cache is cut or read again.
    for n in [6usize, 9, 4, 14] {
        f.at(m, &ids[..n]).unwrap();
        for l in 0..=layers {
            let want = &whole.states[l][(n - 1) * h..n * h];
            let top = want.iter().fold(1f32, |a, v| a.max(v.abs()));
            let far = f.trace.states[l].iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(far <= 2e-3 * top, "{} token {n} layer {l}: {far} from the whole pass", path.display());
        }
        for l in 0..layers {
            for head in 0..m.blocks[l].attention.heads.clamp(1, 3) {
                let d = f.detail(m, l, head).unwrap();
                for (part, err) in &d.errs {
                    let top = d.h_in.iter().chain(&d.out).fold(1f32, |a, v| a.max(v.abs()));
                    assert!(*err <= 5e-3 * top, "{} layer {l} head {head} {part}: off by {err}", path.display());
                }
                for temperature in [0.0, 0.7] {
                    let sampling = Sampling { temperature, ..Default::default() };
                    let s = lm::stages(&e, &f, &d, &lm::Now { texts: &texts[..n], next: Some((5, false)), drawn: 0, sampling: &sampling });
                    assert!(s.len() >= 8, "{}: only {} cards", path.display(), s.len());
                    let checked = eqflow::audit(&s).unwrap_or_else(|e| panic!("{} layer {l} head {head}: {e}", path.display()));
                    assert!(checked > 20);
                }
            }
        }
    }
    println!("{}: {} layers, {:?}", path.display(), layers, m.model_type);
}

#[test]
fn language_model_cards_hold_the_engines_numbers() {
    one_lm(&here("tests/fixtures/tiny_lm"));
    for dir in std::env::var("MODELDIVE_EQ_MODELS").unwrap_or_default().split(':').filter(|s| !s.is_empty()) {
        one_lm(Path::new(dir));
    }
}

fn one_net(path: &Path) -> Option<(usize, usize, Vec<String>)> {
    let net = Arc::new(Network::open(path).ok()?);
    let feeds = match net.wants() {
        Wants::Sequence { features } => vec![(net.inputs[0].name.clone(), net.sequence_tensor(&modeldive_engine::graph::input::signal(24, features, 1, 7)))],
        Wants::Vector { width } => net.feed_text(&(0..width).map(|i| format!("{}", ((i * 37 % 11) as f32 - 5.0) / 5.0)).collect::<Vec<_>>().join(",")).ok()?,
        Wants::Tokens => net.fit_tokens(net.feed_text("hello world").ok()?),
        Wants::Picture { channels, height, width } => vec![(net.inputs[0].name.clone(), modeldive_engine::graph::Tensor::new(net.inputs[0].concrete(1), (0..channels * height * width).map(|i| (i * 31 % 17) as f32 / 17.0).collect()))],
        _ => return None,
    };
    if feeds.iter().any(|f| f.1.shape.iter().product::<usize>() != f.1.data.len()) {
        return None;
    }
    let mut values: HashMap<String, _> = feeds.iter().map(|(n, t)| (n.clone(), Arc::new(t.clone()))).collect();
    let mut traces = HashMap::new();
    net.run(feeds, &mut |s| {
        if let Some(o) = s.node.outputs.first() {
            values.insert(o.clone(), Arc::new(s.output.clone()));
        }
        if let Some(t) = s.trace {
            traces.insert(s.index, Arc::new(t.clone()));
        }
        Flow::Continue
    })
    .ok()?;
    let run = nets::Run { net: net.clone(), values, traces, step: None, part: 0 };
    let (s, _) = nets::stages(&run);
    if let Err(e) = eqflow::audit(&s) {
        panic!("{}: {e}", path.display());
    }
    let (worked, all) = nets::worked(&s);
    Some((worked, all, s.iter().filter(|s| s.calc.is_none()).map(|s| s.group.rsplit("· ").next().unwrap_or("").to_string()).collect()))
}

#[test]
fn network_cards_hold_the_runs_numbers() {
    let mut files: Vec<PathBuf> = ["../core/tests/fixtures", "assets/examples"].iter().flat_map(|d| std::fs::read_dir(here(d)).unwrap()).map(|f| f.unwrap().path()).filter(|p| !p.to_string_lossy().contains(".expected.") && !p.to_string_lossy().ends_with(".csv")).collect();
    files.sort();
    let (mut n, mut worked, mut all, mut without) = (0, 0, 0, HashMap::<String, usize>::new());
    for f in &files {
        if let Some((w, a, ops)) = one_net(f) {
            println!("{}: {w} of {a} cards worked out", f.file_name().unwrap().to_string_lossy());
            n += 1;
            worked += w;
            all += a;
            ops.into_iter().for_each(|o| *without.entry(o).or_default() += 1);
        }
    }
    println!("{n} networks, {worked} of {all} cards worked out; not: {without:?}");
    assert!(n >= 20, "only {n} networks ran");
    assert!(worked * 10 >= all * 7, "{worked} of {all}");
    for name in ["cnn_digits", "mlp_digits", "gru_wave", "bilstm_text", "conv_autoencoder", "tiny_transformer"] {
        let (w, a, ops) = one_net(&here("assets/examples").join(format!("{name}.onnx"))).unwrap_or_else(|| panic!("{name} did not run"));
        assert!(w * 10 >= a * 8, "{name}: {w} of {a}, not {ops:?}");
    }
}

/// Every scikit-learn estimator of the engine's own test set, on its first row.
#[test]
fn classic_model_cards_hold_the_runs_numbers() {
    let dir = here("../engine/tests/fixtures/classic");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e != "json")).collect();
    files.sort();
    let (mut n, mut worked, mut all, mut without) = (0, 0, 0, HashMap::<String, usize>::new());
    for f in &files {
        let Ok(net) = Network::open(f) else { continue };
        let want = modeldive_core::Json::parse(&std::fs::read_to_string(f.with_extension("json")).unwrap()).unwrap();
        let Some(row) = want.get("rows").and_then(|r| r.as_array()).and_then(|r| r.first()).and_then(|r| r.as_array()) else { continue };
        let row: Vec<f32> = row.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect();
        let x = modeldive_engine::graph::Tensor::new(vec![1, row.len()], row);
        let Some(input) = net.inputs.first().map(|i| i.name.clone()) else { continue };
        let mut values: HashMap<String, _> = HashMap::from([(input.clone(), Arc::new(x.clone()))]);
        let ran = net.run(vec![(input, x)], &mut |s| {
            if let Some(o) = s.node.outputs.first() {
                values.insert(o.clone(), Arc::new(s.output.clone()));
            }
            Flow::Continue
        });
        if ran.is_err() {
            continue;
        }
        let (s, _) = nets::stages(&nets::Run { net: Arc::new(net), values, traces: HashMap::new(), step: None, part: 0 });
        eqflow::audit(&s).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
        let (w, a) = nets::worked(&s);
        n += 1;
        worked += w;
        all += a;
        s.iter().filter(|s| s.calc.is_none()).for_each(|s| *without.entry(s.group.rsplit("· ").next().unwrap_or("").to_string()).or_default() += 1);
    }
    println!("{n} classic models, {worked} of {all} cards worked out; not: {without:?}");
    assert!(n >= 60, "only {n} ran");
    assert!(worked * 10 >= all * 8, "{worked} of {all}");
}
