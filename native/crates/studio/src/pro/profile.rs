//! Layer-by-layer profiler (ROADMAP E23): where one forward pass of the engine spends its time
//! and memory, layer by layer and part by part (token mixer / feed-forward / rest), for prompt
//! processing and for generating one token, checked against the engine's speed bench
//! (`bench::speed`, llama-bench's pp/tg) run on the same model with the same sizes.
//!
//! Times come from `model::Trace::times`, filled by every `Model::forward` (a few clock reads per
//! layer). Memory: each layer's weight bytes as stored (quantised blocks count their real size),
//! its KV cache (or recurrent state) at the measured context, and the process memory before and
//! after. Energy is not measured (no power counters are read).

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::model::{Block, Controls, FeedForward, Record, Trace};

use crate::jobs::Progress;
use crate::lang::{tr, trf};
use crate::Engine;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub prompt: usize,
    pub generate: usize,
    /// Also run the speed bench to compare (adds about the same time again).
    pub bench: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { prompt: 128, generate: 16, bench: true }
    }
}

fn filler(engine: &Engine, n: usize) -> Vec<u32> {
    let base = engine.tokenizer.encode(crate::bench::SAMPLE_TEXT);
    let mut out = engine.tokenizer.with_start(Vec::new());
    while out.len() < n && !base.is_empty() {
        out.extend(base.iter().take(n - out.len()));
    }
    out.truncate(n.max(1));
    out
}

fn kind(b: &Block) -> &'static str {
    if b.mamba.is_some() || b.recur.is_some() {
        "recurrent"
    } else if b.conv.is_some() {
        "convolution"
    } else if b.delta.is_some() {
        "linear attention"
    } else {
        "attention"
    }
}

/// (token-mixer weight bytes, feed-forward weight bytes) of a block as stored.
pub fn block_bytes(b: &Block) -> (u64, u64) {
    let a = &b.attention;
    let mut mix = if kind(b) == "attention" { (a.q.bytes() + a.k.bytes() + a.v.bytes() + a.o.bytes()) as u64 } else { a.o.bytes() as u64 };
    if let Some(g) = &a.output_gate {
        mix += g.bytes() as u64;
    }
    let ex = |e: &modeldive_engine::model::Expert| (e.gate.as_ref().map(|g| g.bytes()).unwrap_or(0) + e.up.bytes() + e.down.bytes()) as u64;
    let ff = match &b.feed_forward {
        FeedForward::Dense(e) => ex(e),
        FeedForward::Moe(m) => m.router.bytes() as u64 + m.experts.iter().map(ex).sum::<u64>() + m.shared.as_ref().map(ex).unwrap_or(0),
        _ => 0,
    };
    (mix, ff)
}

fn mean3(v: &[[f64; 3]]) -> [f64; 3] {
    let n = v.len().max(1) as f64;
    let mut m = [0.0; 3];
    for x in v {
        for k in 0..3 {
            m[k] += x[k] / n;
        }
    }
    m
}

/// Profile prompt processing of `cfg.prompt` tokens and `cfg.generate` single-token steps.
pub fn run(engine: &Arc<Engine>, cfg: Config, p: &Progress) -> Result<Json, String> {
    let model = &engine.model;
    let layers = model.blocks.len();
    let ids = filler(engine, cfg.prompt.max(2));
    let mem0 = modeldive_ui::sys::memory_in_use().unwrap_or(0);
    // Warm-up (page in the weights, size the buffers).
    p.set(0.02, tr("Warm-up run"));
    let mut trace = Trace::default();
    let mut warm = model.new_cache();
    let l = model.forward(&ids, &mut warm, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
    // Single-token steps take other kernels (matrix–vector): warm those too, as the bench's warm-up run does.
    let mut tok = modeldive_engine::inspect::argmax(&l[l.len() - model.vocab..]);
    for _ in 0..cfg.generate.clamp(1, 4) {
        let l = model.forward(&[tok], &mut warm, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
        tok = modeldive_engine::inspect::argmax(&l[l.len() - model.vocab..]);
    }
    drop(warm);
    if p.cancelled() {
        return Err("stopped".into());
    }
    p.set(0.2, trf("Timing {} prompt tokens", &[&ids.len()]));
    let mut cache = model.new_cache();
    let t = std::time::Instant::now();
    let logits = model.forward(&ids, &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
    let pre_wall = t.elapsed().as_secs_f64();
    let pre = trace.times.clone();
    let mut next = modeldive_engine::inspect::argmax(&logits[logits.len() - model.vocab..]);
    let mut steps: Vec<modeldive_engine::model::Times> = Vec::new();
    let mut walls = Vec::new();
    for k in 0..cfg.generate {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(0.3 + 0.4 * k as f32 / cfg.generate.max(1) as f32, trf("Timing token {} of {}", &[&(k + 1), &cfg.generate]));
        let t = std::time::Instant::now();
        let l = model.forward(&[next], &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
        walls.push(t.elapsed().as_secs_f64());
        next = modeldive_engine::inspect::argmax(&l[l.len() - model.vocab..]);
        steps.push(trace.times.clone());
    }
    let mem1 = modeldive_ui::sys::memory_in_use().unwrap_or(0);
    let ctx_tokens = ids.len() + cfg.generate;
    let n = steps.len().max(1) as f64;
    let dec_layers: Vec<[f64; 3]> = (0..layers).map(|li| mean3(&steps.iter().filter_map(|s| s.layers.get(li).copied()).collect::<Vec<_>>())).collect();
    let avg = |f: &dyn Fn(&modeldive_engine::model::Times) -> f64| steps.iter().map(f).sum::<f64>() / n;
    let (dec_embed, dec_head, dec_total) = (avg(&|s| s.embed), avg(&|s| s.head), avg(&|s| s.total));
    let dec_wall = walls.iter().sum::<f64>() / n;
    let mut rows = Vec::new();
    let (mut w_total, mut kv_total) = (0u64, 0u64);
    for (li, b) in model.blocks.iter().enumerate() {
        let (wm, wf) = block_bytes(b);
        let a = &b.attention;
        let kv = if kind(b) == "attention" && a.share_from.is_none() { 2 * a.kv_heads as u64 * a.head_dim as u64 * 4 * ctx_tokens as u64 } else { b.state_floats() as u64 * 4 };
        w_total += wm + wf;
        kv_total += kv;
        let pl = pre.layers.get(li).copied().unwrap_or_default();
        let dl = dec_layers[li];
        let dsum = dl.iter().sum::<f64>();
        rows.push(obj! {
            "layer" => li, "kind" => kind(b),
            "prefill" => pl.to_vec(), "decode" => dl.to_vec(),
            "prefill_s" => pl.iter().sum::<f64>(), "decode_s" => dsum,
            "weights_mixer" => wm, "weights_ff" => wf, "kv_bytes" => kv,
            "bandwidth_gbs" => if dsum > 0.0 { (wm + wf) as f64 / dsum / 1e9 } else { 0.0 },
        });
    }
    let embed_bytes = model.embed.bytes() as u64;
    let head_bytes = model.head.as_ref().map(|h| h.bytes() as u64).unwrap_or(0);
    let pre_sum: f64 = pre.layers.iter().map(|l| l.iter().sum::<f64>()).sum::<f64>() + pre.embed + pre.head;
    let dec_sum: f64 = dec_layers.iter().map(|l| l.iter().sum::<f64>()).sum::<f64>() + dec_embed + dec_head;
    let mut out = obj! {
        "model" => model.model_type.clone(), "layers" => Json::Array(rows), "context" => ctx_tokens,
        "prefill" => obj! { "tokens" => ids.len(), "embed" => pre.embed, "head" => pre.head, "total" => pre.total, "wall" => pre_wall, "layers_sum" => pre_sum, "tokens_per_second" => ids.len() as f64 / pre_wall.max(1e-9) },
        "decode" => obj! { "steps" => steps.len(), "embed" => dec_embed, "head" => dec_head, "total" => dec_total, "wall" => dec_wall, "layers_sum" => dec_sum, "tokens_per_second" => 1.0 / dec_wall.max(1e-9) },
        "memory" => obj! { "weights_layers" => w_total, "embed" => embed_bytes, "head" => head_bytes, "kv" => kv_total, "process_before" => mem0, "process_after" => mem1,
            "activations_estimate" => (ids.len() as u64) * (4 * model.hidden as u64 + model.vocab as u64) * 4 },
        "coverage" => obj! { "prefill" => pre_sum / pre_wall.max(1e-12), "decode" => dec_sum / dec_wall.max(1e-12) },
    };
    if cfg.bench {
        p.set(0.72, tr("Running the speed bench to compare"));
        let sub = Progress::default();
        let run = crate::bench::speed(engine, &crate::bench::SpeedConfig { prompt: ids.len(), generate: cfg.generate.max(1), repetitions: 2, depth: 0 }, &sub)?;
        let get = |pre: &str| run.metrics.iter().find(|m| m.name.starts_with(pre)).map(|m| m.value).unwrap_or(0.0);
        let (pp, tg) = (get("pp"), get("tg"));
        let mine_pp = ids.len() as f64 / pre_wall.max(1e-9);
        let mine_tg = 1.0 / dec_wall.max(1e-9);
        out.insert("bench", obj! { "pp" => pp, "tg" => tg, "profiler_pp" => mine_pp, "profiler_tg" => mine_tg, "pp_diff" => if pp > 0.0 { mine_pp / pp - 1.0 } else { 0.0 }, "tg_diff" => if tg > 0.0 { mine_tg / tg - 1.0 } else { 0.0 }, "config" => run.task.clone() });
    }
    p.set(1.0, tr("Done"));
    let rec = crate::results::Record::new("profile", &model.model_type, &format!("pp{} tg{}", ids.len(), cfg.generate), vec![("prefill_tok_s".into(), ids.len() as f64 / pre_wall.max(1e-9)), ("decode_tok_s".into(), 1.0 / dec_wall.max(1e-9)), ("decode_ms".into(), dec_wall * 1e3), ("weights_bytes".into(), (w_total + embed_bytes + head_bytes) as f64)]);
    crate::results::append(&rec);
    out.insert("record", rec.id);
    Ok(out)
}
