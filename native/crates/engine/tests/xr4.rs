//! Headset round four (ROADMAP 6k): the engine's extra capture and controls on the local
//! Qwen2.5-1.5B (ignored by default; `cargo test --release -p modeldive-engine --test xr4 -- --ignored --nocapture`).
//! MLP intermediate neurons (top-k per token), raw K/V, per-head and per-neuron direct logit
//! attribution (heads sum to the layer's attention DLA), one backward pass (matches a finite
//! difference), head scale / neuron add controls, and activation patching that changes the answer.

use std::path::Path;
use std::time::Instant;

use modeldive_engine::inspect::{self, Flow, Sampling, Session};
use modeldive_engine::model::{Controls, Model, Record};
use modeldive_engine::tokenizer::Tokenizer;

fn qwen() -> Option<(Model, Tokenizer)> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../research/separation/models/Qwen2.5-1.5B-Instruct");
    if !p.exists() {
        eprintln!("skipped: {} not here", p.display());
        return None;
    }
    let s = modeldive_engine::gguf::open(&p).unwrap();
    let m = Model::load(s.as_ref(), &|_, _| {}).unwrap();
    Some((m, Tokenizer::open(&p).unwrap()))
}

fn answer(m: &Model, tk: &Tokenizer, ids: &[u32], c: &Controls, n: usize) -> String {
    let mut s = Session::new(m);
    s.controls = c.clone();
    let steps = s.generate(ids, &Sampling::greedy(), n, &[], |_| Flow::Continue).unwrap();
    tk.decode(&steps.iter().map(|x| x.token).collect::<Vec<_>>(), false)
}

#[test]
#[ignore = "loads the local Qwen2.5-1.5B (3 GB)"]
fn capture_attribution_gradients_and_patching() {
    let Some((m, tk)) = qwen() else { return };
    let ids = tk.encode("The capital of France is");
    let italy = tk.encode("The capital of Italy is");
    eprintln!("ids {ids:?} italy {italy:?}");

    // Capture cost: the same greedy generation with and without neurons/KV/DLA.
    let mut times = Vec::new();
    let mut last_live = None;
    for k in [0usize, 0, 16, 64, 0] {
        let mut s = Session::new(&m);
        s.controls.capture_neurons = k;
        let t0 = Instant::now();
        let mut lives = Vec::new();
        s.generate_live(&ids, &Sampling::greedy(), 6, &[], 0, |_, live| {
            lives.push(live.clone());
            Flow::Continue
        })
        .unwrap();
        let secs = t0.elapsed().as_secs_f64();
        let bytes = lives.iter().map(|l| l.capture_bytes).max().unwrap_or(0);
        let extra: f64 = lives.iter().map(|l| l.capture_seconds).sum();
        eprintln!("capture k={k}: {:.0} ms for 6 tokens, {:.1} ms of it outside the pass, {:.1} KB kept per step", secs * 1000.0, extra * 1000.0, bytes as f64 / 1024.0);
        times.push(secs);
        if k == 16 {
            last_live = lives.into_iter().next();
        }
    }
    let live = last_live.unwrap();
    assert_eq!(live.neurons.len(), m.layers(), "every dense layer");
    assert!(live.neurons.iter().all(|n| n.index.len() == 16 && n.dla.len() == 16 && n.width == 8960));
    assert!(live.neurons.iter().all(|n| n.act.windows(2).all(|w| w[0].abs() >= w[1].abs())), "strongest first");
    assert!(live.kv_raw.iter().all(|(k, v)| k.len() == 256 && v.len() == 256), "raw K and V: 2 KV heads × 128");
    assert!(live.head_dla.iter().all(|h| h.len() == 12));
    assert!(live.capture_bytes < 128 * 1024, "bounded: {}", live.capture_bytes);

    // Head DLA sums to the layer's attention DLA (no output bias in Qwen2's o_proj).
    let first = tk.encode(" Paris")[0];
    let pr = inspect::probe(&m, &ids, &Controls::default(), inspect::record_all()).unwrap();
    let dla = inspect::direct_logit_attribution(&m, &pr, ids.len() - 1, first);
    let mut s = Session::new(&m);
    s.controls.capture_neurons = 8;
    let mut got = None;
    s.generate_live(&ids, &Sampling::greedy(), 1, &[], 0, |st, live| {
        got = Some((st.token, live.clone()));
        Flow::Stop
    })
    .unwrap();
    let (tok, live) = got.unwrap();
    eprintln!("greedy first token {tok} {:?} (Paris {first})", tk.decode(&[tok], false));
    let mut worst = 0f32;
    for (l, h) in live.head_dla.iter().enumerate() {
        let sum: f32 = h.iter().sum();
        worst = worst.max((sum - dla[l].0).abs() / (dla[l].0.abs() + 0.05));
    }
    eprintln!("head DLA vs layer attention DLA: worst relative gap {worst:.2e}");
    assert!(worst < 2e-2, "{worst}");

    // One backward pass: the gradient at the last layer's input matches a finite difference.
    let t0 = Instant::now();
    let (logit, grads) = modeldive_engine::train::engine_grad::residual_grads(&m, &ids, first).unwrap().unwrap();
    eprintln!("backward pass: {:.0} ms, logit {logit:.3}, {} states", t0.elapsed().as_secs_f64() * 1000.0, grads.len());
    let d = m.hidden;
    let g_last = &grads[m.layers()][(ids.len() - 1) * d..];
    let norms: Vec<f32> = grads.iter().map(|g| g[(ids.len() - 1) * d..].iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
    eprintln!("|grad| per state {:?}", norms.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
    // Finite difference along the gradient at the final state (through the final norm + head).
    let h = pr.state(Some(m.layers() - 1), ids.len() - 1).to_vec();
    let eps = 1e-2 / norms[m.layers()].max(1e-6);
    let plus: Vec<f32> = h.iter().zip(g_last).map(|(a, g)| a + eps * g).collect();
    let minus: Vec<f32> = h.iter().zip(g_last).map(|(a, g)| a - eps * g).collect();
    let fd = (m.logits(&plus, 1)[first as usize] - m.logits(&minus, 1)[first as usize]) / (2.0 * eps);
    let an: f32 = g_last.iter().map(|g| g * g).sum();
    eprintln!("directional derivative: analytic {an:.4} finite difference {fd:.4}");
    assert!((an - fd).abs() / an.abs().max(1e-6) < 0.05);

    // Controls: scaling every head of a layer by 1 is a no-op; neuron add changes the stream.
    let base = answer(&m, &tk, &ids, &Controls::default(), 4);
    let same = answer(&m, &tk, &ids, &Controls { head_scales: (0..12).map(|h| (5, h, 1.0)).collect(), ..Default::default() }, 4);
    assert_eq!(base, same);
    let top = &live.neurons[20];
    let pushed = inspect::probe(&m, &ids, &Controls { neuron_add: vec![(20, top.index[0] as usize, 50.0)], ..Default::default() }, Record { states: true, ..Default::default() }).unwrap();
    let moved: f32 = pushed.state(Some(20), ids.len() - 1).iter().zip(pr.state(Some(20), ids.len() - 1)).map(|(a, b)| (a - b).abs()).sum();
    assert!(moved > 1.0, "neuron add moved the stream by {moved}");

    // Patching from another run: Italy's residual at the position where the prompts differ
    // ("France" / "Italy") replaces France's after a layer; the answer follows the patch.
    let src = inspect::probe(&m, &italy, &Controls::default(), Record { states: true, ..Default::default() }).unwrap();
    let at = (0..ids.len()).find(|&i| ids[i] != italy[i]).unwrap();
    let patch = |layer: usize| Controls { patches: vec![(layer, at, src.state(Some(layer), at).to_vec())], ..Default::default() };
    for layer in [2usize, 6, 10, 14, 18, 22] {
        eprintln!("patch L{layer} at {at}: {:?} (base {:?})", answer(&m, &tk, &ids, &patch(layer), 4), base);
    }
    let patched = answer(&m, &tk, &ids, &patch(6), 4);
    assert!(base.contains("Paris"), "{base}");
    assert!(patched.contains("Rome"), "patched: {patched}");
    let _ = times;
}
