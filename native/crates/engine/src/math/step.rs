//! Step through one block on a real input with our own arithmetic, written straight from the
//! derived equations, and check every stage against the engine's own trace.
//!
//! The reference reads weights a row at a time (`Linear::row`, the same dequantisation the
//! engine uses) and does every product, norm, rotation and softmax in plain loops, so a match is
//! evidence that the equations shown are the computation that runs. The same walk with the
//! weights re-quantised (8-bit per row, 4-bit in groups of 32) shows what quantisation does to
//! the numbers.

use modeldive_core::{bail, Result};

use crate::linear::Linear;
use crate::model::{Block, Controls, FeedForward, Model, Record, Routing, Trace};
use crate::ops::{Activation, Norm, NormKind};

/// How weights are read for the reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    /// As stored (dequantised exactly as the engine does).
    Stored,
    /// Symmetric 8-bit, one scale per row.
    Int8Row,
    /// Symmetric 4-bit, one scale per group of 32 inputs.
    Int4Group32,
}

impl Weights {
    pub fn label(self) -> &'static str {
        match self {
            Weights::Stored => "stored",
            Weights::Int8Row => "int8 per row",
            Weights::Int4Group32 => "int4 groups of 32",
        }
    }
}

/// Quantise a row in place; returns the largest change.
pub fn requantise(row: &mut [f32], w: Weights) -> f32 {
    let mut worst = 0f32;
    let mut q = |chunk: &mut [f32], levels: f32| {
        let m = chunk.iter().fold(0f32, |a, v| a.max(v.abs()));
        if m == 0.0 {
            return;
        }
        let s = m / levels;
        for v in chunk.iter_mut() {
            let n = (*v / s).round().clamp(-levels - 1.0, levels) * s;
            worst = worst.max((n - *v).abs());
            *v = n;
        }
    };
    match w {
        Weights::Stored => {}
        Weights::Int8Row => q(row, 127.0),
        Weights::Int4Group32 => row.chunks_mut(32).for_each(|c| q(c, 7.0)),
    }
    worst
}

thread_local! {
    /// A what-if change of one weight: (the matrix's address, row, column, δ). `matmul` on that
    /// matrix adds δ·x_c to output r, i.e. runs W + δ e_r e_cᵀ without copying the weights.
    static NUDGE: std::cell::Cell<Option<(usize, usize, usize, f32)>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with weight (r, c) of `l` changed by `delta` in every `matmul` on this thread.
pub fn with_nudge<R>(l: &Linear, r: usize, c: usize, delta: f32, f: impl FnOnce() -> R) -> R {
    NUDGE.with(|n| n.set(Some((l as *const Linear as usize, r, c, delta))));
    let out = f();
    NUDGE.with(|n| n.set(None));
    out
}

/// y = W x (+ b) for `t` rows of x, reading W a row at a time, spread over threads.
pub fn matmul(l: &Linear, x: &[f32], t: usize, w: Weights) -> Vec<f32> {
    let (rows, cols) = (l.rows, l.cols);
    let mut y = vec![0f32; t * rows];
    let threads = crate::linear::threads().clamp(1, 16);
    let chunk = rows.div_ceil(threads);
    let parts: Vec<Vec<(usize, Vec<f32>)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                s.spawn(move || {
                    let mut out = Vec::new();
                    let mut row = vec![0f32; cols];
                    for r in k * chunk..((k + 1) * chunk).min(rows) {
                        l.row(r, &mut row);
                        requantise(&mut row, w);
                        let b = l.bias.as_ref().map_or(0.0, |b| b[r]);
                        let v: Vec<f32> = (0..t).map(|i| row.iter().zip(&x[i * cols..(i + 1) * cols]).map(|(a, b)| a * b).sum::<f32>() + b).collect();
                        out.push((r, v));
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    for part in parts {
        for (r, v) in part {
            for (i, val) in v.into_iter().enumerate() {
                y[i * rows + r] = val;
            }
        }
    }
    if let Some((at, r, c, delta)) = NUDGE.with(|n| n.get()) {
        if at == l as *const Linear as usize && r < rows && c < cols {
            for i in 0..t {
                y[i * rows + r] += delta * x[i * cols + c];
            }
        }
    }
    y
}

/// The norm written out: (x − μ)/√(σ² + ε) ⊙ γ (+ β), μ = 0 for RMSNorm.
pub fn norm(n: &Norm, x: &[f32], width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(width) {
        let w = row.len() as f64;
        let mean = if n.kind == NormKind::Layer { row.iter().map(|&v| v as f64).sum::<f64>() / w } else { 0.0 };
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / w;
        let inv = 1.0 / (var + n.eps as f64).sqrt();
        for (i, &v) in row.iter().enumerate() {
            let mut y = ((v as f64 - mean) * inv) as f32;
            if let Some(g) = &n.weight {
                y *= if n.offset { 1.0 + g[i] } else { g[i] };
            }
            if let Some(b) = &n.bias {
                y += b[i];
            }
            out.push(y);
        }
    }
    out
}

pub(crate) fn act(a: Activation, x: f32) -> f32 {
    match a {
        Activation::Silu => x / (1.0 + (-x).exp()),
        Activation::GeluTanh => 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh()),
        other => other.apply(x),
    }
}

fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f32;
    for v in x.iter_mut() {
        *v = if *v == f32::NEG_INFINITY { 0.0 } else { (*v - m).exp() };
        s += *v;
    }
    if s > 0.0 {
        x.iter_mut().for_each(|v| *v /= s);
    }
}

/// One stage of the walk: the chosen token's row and how far it is from the engine's.
#[derive(Debug, Clone)]
pub struct Stage {
    pub id: String,
    pub title: String,
    pub tex: String,
    pub width: usize,
    /// The chosen token's values at this stage.
    pub row: Vec<f32>,
    /// Largest |ours − engine| over every token, when the engine records this stage.
    pub engine_err: Option<f32>,
}

/// One rotary pair at the chosen position: (frequency, angle, before, after).
#[derive(Debug, Clone, Copy)]
pub struct Turn {
    pub freq: f64,
    pub angle: f64,
    pub before: (f32, f32),
    pub after: (f32, f32),
}

/// An 8×8 corner of a product W x, with the partial sums that build it.
#[derive(Debug, Clone, Default)]
pub struct Tile {
    pub tensor: String,
    pub w: Vec<f32>,
    pub x: Vec<f32>,
    pub n: usize,
    /// The full output values of the first n rows (all inputs).
    pub y: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct Routed {
    pub probs: Vec<f32>,
    pub chosen: Vec<usize>,
    pub weights: Vec<f32>,
    pub top_k: usize,
}

#[derive(Debug, Clone)]
pub struct Walk {
    pub layer: usize,
    pub tokens: usize,
    pub token: usize,
    pub heads: usize,
    pub stages: Vec<Stage>,
    /// heads × tokens × tokens attention (ours).
    pub probs: Vec<f32>,
    /// Pre-softmax scores for the chosen token, head 0 (scaled).
    pub scores: Vec<f32>,
    pub rope: Vec<Turn>,
    pub tile: Tile,
    pub routed: Option<Routed>,
    /// (scheme, relative error of the layer output, largest weight change in W_Q row 0).
    pub quant: Vec<(String, f32, f32)>,
    /// Largest stage error against the engine.
    pub max_err: f32,
    /// Relative error of the layer output against the engine.
    pub rel_err: f32,
}

impl Walk {
    pub fn stage(&self, id: &str) -> Option<&Stage> {
        self.stages.iter().find(|s| s.id == id)
    }
}

fn err(a: &[f32], b: &[f32]) -> Option<f32> {
    (a.len() == b.len() && !a.is_empty()).then(|| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max))
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let n: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let d: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (n.sqrt() / d.sqrt().max(1e-30)) as f32
}

struct Out {
    stages: Vec<(String, String, String, usize, Vec<f32>)>,
    probs: Vec<f32>,
    scores: Vec<f32>,
    rope: Vec<Turn>,
    routed: Option<Routed>,
    mixed: Vec<f32>,
    attn: Vec<f32>,
    ff: Vec<f32>,
    out: Vec<f32>,
}

/// Whether this block is one the reference covers, and why not.
pub fn covered(m: &Model, b: &Block) -> Result<()> {
    if b.per_layer.is_some() && m.per_layer.is_none() {
        bail!("Per-layer inputs without the model's per-layer tables");
    }
    Ok(())
}

pub(crate) fn expert(e: &crate::model::Expert, x: &[f32], t: usize, a: Activation, w: Weights) -> (Vec<f32>, Vec<f32>) {
    expert_clamped(e, x, t, a, w, None)
}

/// An expert's GLU; gpt-oss clamps it: g ← min(g, L), u ← clip(u, ±L), (u + 1)·g·σ(αg).
fn expert_clamped(e: &crate::model::Expert, x: &[f32], t: usize, a: Activation, w: Weights, clamp: Option<(f32, f32)>) -> (Vec<f32>, Vec<f32>) {
    let up = matmul(&e.up, x, t, w);
    let inner: Vec<f32> = match (&e.gate, clamp) {
        (Some(g), Some((alpha, limit))) => matmul(g, x, t, w)
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let g = g.min(limit);
                (u.clamp(-limit, limit) + 1.0) * g / (1.0 + (-alpha * g).exp())
            })
            .collect(),
        (Some(g), None) => matmul(g, x, t, w).iter().zip(&up).map(|(&g, &u)| act(a, g) * u).collect(),
        (None, _) => up.iter().map(|&u| act(a, u)).collect(),
    };
    (matmul(&e.down, &inner, t, w), inner)
}

fn reference(m: &Model, li: usize, h_in: &[f32], t: usize, token: usize, w: Weights, states: Option<&[Vec<f32>]>, ids: Option<&[u32]>) -> Result<Out> {
    let b = &m.blocks[li];
    covered(m, b)?;
    let d = m.hidden;
    let a = &b.attention;
    let row = |v: &[f32], width: usize| v[token * width..(token + 1) * width].to_vec();
    let mut stages = Vec::new();
    let x = match &b.attn_norm {
        Some(n) => norm(n, h_in, d),
        None => h_in.to_vec(),
    };
    stages.push(("input".into(), "Residual stream in".into(), "h".into(), d, row(h_in, d)));
    stages.push(("attn_norm".into(), "After the norm".into(), "x = \\operatorname{Norm}(h)".into(), d, row(&x, d)));
    let (mut probs, mut scores, mut turns) = (Vec::new(), Vec::new(), Vec::new());
    let mixed: Vec<f32>;
    let mut gated: Option<Vec<f32>> = None;
    if let Some(mb) = &b.mamba {
        let (e, n, r) = (mb.inner, mb.state, mb.dt_rank);
        let xz = matmul(&mb.in_proj, &x, t, w);
        let mut u = vec![0f32; t * e];
        for ti in 0..t {
            for c in 0..e {
                let mut acc = mb.conv_bias.as_ref().map_or(0.0, |b| b[c]);
                for k in 0..mb.kernel {
                    // Window position k holds token ti − (kernel − 1 − k).
                    let src = ti as isize - (mb.kernel as isize - 1 - k as isize);
                    if src >= 0 {
                        acc += mb.conv[c * mb.kernel + k] * xz[src as usize * 2 * e + c];
                    }
                }
                u[ti * e + c] = acc / (1.0 + (-acc).exp());
            }
        }
        let proj = matmul(&mb.x_proj, &u, t, w);
        let width = r + 2 * n;
        let dt_in: Vec<f32> = (0..t).flat_map(|ti| proj[ti * width..ti * width + r].to_vec()).collect();
        let dt = matmul(&mb.dt_proj, &dt_in, t, w);
        let mut hstate = vec![0f32; e * n];
        let mut y = vec![0f32; t * e];
        let mut deltas = vec![0f32; t * e];
        for ti in 0..t {
            let bc = &proj[ti * width + r..(ti + 1) * width];
            let (bb, cc) = bc.split_at(n);
            for ch in 0..e {
                let v = dt[ti * e + ch];
                let delta = if v > 20.0 { v } else { v.exp().ln_1p() };
                deltas[ti * e + ch] = delta;
                let input = u[ti * e + ch];
                let mut out = 0f32;
                for s in 0..n {
                    let hs = &mut hstate[ch * n + s];
                    *hs = (delta * mb.a[ch * n + s]).exp() * *hs + delta * bb[s] * input;
                    out += *hs * cc[s];
                }
                let z = xz[ti * 2 * e + e + ch];
                y[ti * e + ch] = (out + mb.d[ch] * input) * (z / (1.0 + (-z).exp()));
            }
        }
        stages.push(("ssm_u".into(), "Convolved input u".into(), "u_t".into(), e, row(&u, e)));
        stages.push(("ssm_delta".into(), "Step size \u{394}".into(), "\\Delta_t".into(), e, row(&deltas, e)));
        stages.push(("ssm_y".into(), "Scan output y".into(), "y_t".into(), e, row(&y, e)));
        mixed = matmul(&mb.out_proj, &y, t, w);
    } else if b.attention_free() {
        let mut full = Vec::new();
        mixed = super::step_mix::mixer(m, b, &x, t, w, states, &mut full)?;
        for (id, title, tex, width, v) in full {
            let r = row(&v, width);
            stages.push((id, title, tex, width, r));
        }
    } else {
        let (nh, nk, hd, vd) = (a.heads, a.kv_heads, a.head_dim, a.v_dim);
        let mut full = Vec::new();
        let (q, k, v) = if let Some(l) = &a.latent {
            super::step_mix::latent_qkv(a, l, &x, t, token, w, &mut full, &mut turns)
        } else {
            let mut q = matmul(&a.q, &x, t, w);
            full.push(("q".into(), "Queries".into(), "q = W_Q x".into(), nh * hd, q.clone()));
            if let Some(c) = a.clip {
                q.iter_mut().for_each(|x| *x = x.clamp(-c, c));
            }
            if let Some(qn) = &a.q_norm {
                q = norm(qn, &q, if a.qk_norm_per_head { hd } else { nh * hd });
            }
            if let Some(rope) = &a.rope {
                let inv = super::step_mix::inv_freq(rope, t).to_vec();
                for ti in 0..t {
                    for h in 0..nh {
                        let keep = (ti == token && h == 0).then_some(&mut turns);
                        super::step_mix::rotate(rope, &inv, &mut q[(ti * nh + h) * hd..(ti * nh + h + 1) * hd], ti, keep);
                    }
                }
            }
            // A shared-KV layer reads the cache of the layer it shares with, rebuilt from that layer's input.
            let (k, v) = match a.share_from {
                Some(src) => super::step_mix::shared_kv(m, src, states, t, w)?,
                None => super::step_mix::own_kv(a, &x, t, w),
            };
            (q, k, v)
        };
        for (id, title, tex, width, vals) in full {
            let r = row(&vals, width);
            stages.push((id, title, tex, width, r));
        }
        if a.rope.is_some() {
            stages.push(("rope".into(), "Queries after rotation".into(), "q' = R_m q".into(), nh * hd, row(&q, nh * hd)));
        }
        stages.push(("k".into(), if a.share_from.is_some() { "Keys (shared from an earlier layer)" } else { "Keys (normed, rotated)" }.into(), "k' = R_m \\operatorname{Norm}(W_K x)".into(), nk * hd, row(&k, nk * hd)));
        stages.push(("v".into(), "Values".into(), "v = W_V x".into(), nk * vd, row(&v, nk * vd)));
        let group = nh / nk.max(1);
        probs = vec![0f32; nh * t * t];
        let mut out = vec![0f32; t * nh * vd];
        for h in 0..nh {
            let kv = h / group;
            for i in 0..t {
                let first = a.window.map_or(0, |win| (i + 1).saturating_sub(win));
                let mut s = vec![f32::NEG_INFINITY; t];
                for (j, sj) in s.iter_mut().enumerate().take(i + 1).skip(first) {
                    let mut dot = 0f32;
                    for c in 0..hd {
                        dot += q[(i * nh + h) * hd + c] * k[(j * nk + kv) * hd + c];
                    }
                    dot *= a.scale;
                    if let Some(cap) = a.softcap {
                        dot = (dot / cap).tanh() * cap;
                    }
                    // ALiBi: −m_h (i − j), as the paper and llama.cpp write it (also with a sink).
                    if let Some(sl) = &a.alibi {
                        dot += -sl[h] * (i - j) as f32;
                    }
                    *sj = dot;
                }
                if h == 0 && i == token {
                    scores = s.clone();
                }
                match &a.sinks {
                    // A learned sink logit takes part in the normalisation but has no value.
                    Some(sk) => {
                        let mx = s.iter().copied().fold(sk[h], f32::max);
                        let mut z = (sk[h] - mx).exp();
                        for v in s.iter_mut() {
                            *v = (*v - mx).exp();
                            z += *v;
                        }
                        s.iter_mut().for_each(|v| *v /= z);
                    }
                    None => softmax(&mut s),
                }
                probs[(h * t + i) * t..(h * t + i + 1) * t].copy_from_slice(&s);
                for (j, p) in s.iter().enumerate() {
                    if *p == 0.0 {
                        continue;
                    }
                    for c in 0..vd {
                        out[(i * nh + h) * vd + c] += p * v[(j * nk + kv) * vd + c];
                    }
                }
            }
        }
        stages.push(("heads".into(), "Heads' outputs".into(), "o_h = A_h v".into(), nh * vd, row(&out, nh * vd)));
        // The engine records the heads before the gate; keep `mixed` comparable, gate a copy.
        gated = a.output_gate.as_ref().map(|g| {
            let gv = matmul(g, &x, t, w);
            let o: Vec<f32> = out.iter().zip(&gv).map(|(o, gv)| o / (1.0 + (-gv).exp())).collect();
            stages.push(("gate".into(), "Gated heads".into(), "\\sigma(W_g x)\\odot o".into(), nh * vd, row(&o, nh * vd)));
            o
        });
        mixed = out;
    }
    let mut attn = if b.attention_free() { mixed.clone() } else { matmul(&a.o, gated.as_ref().unwrap_or(&mixed), t, w) };
    stages.push(("attn_out".into(), "Attention's write".into(), "W_O o".into(), d, row(&attn, d)));
    // The engine records the write before the post-norm (Gemma 2/3/4); keep that for the check.
    let attn_raw = attn.clone();
    if let Some(n) = &b.post_attn_norm {
        attn = norm(n, &attn, d);
    }
    let mut h = h_in.to_vec();
    let y_in = if b.parallel {
        match &b.ff_norm {
            Some(n) => norm(n, &h, d),
            None => x.clone(),
        }
    } else {
        for (hv, av) in h.iter_mut().zip(&attn) {
            *hv += av * m.residual_scale;
        }
        stages.push(("resid1".into(), "After the first residual add".into(), "h' = h + W_O o".into(), d, row(&h, d)));
        match &b.ff_norm {
            Some(n) => norm(n, &h, d),
            None => h.clone(),
        }
    };
    let mut routed = None;
    let mut ff = match &b.feed_forward {
        FeedForward::Dense(e) => {
            let (y, inner) = expert(e, &y_in, t, m.activation, w);
            stages.push(("ff_inner".into(), "Gated hidden units".into(), "\\phi(W_g x)\\odot W_u x".into(), e.up.rows, row(&inner, e.up.rows)));
            match &b.gemma_experts {
                None => y,
                Some(g) => {
                    let mut full = Vec::new();
                    let (out, rt) = super::step_mix::gemma_experts(g, &y, &h, t, d, token, m.activation, w, &mut full);
                    for (id, title, tex, width, v) in full {
                        let r = row(&v, width);
                        stages.push((id, title, tex, width, r));
                    }
                    routed = Some(rt);
                    out
                }
            }
        }
        FeedForward::Moe(moe) => {
            let n = moe.experts.len();
            let logits = matmul(&moe.router, &y_in, t, w);
            let mut out = vec![0f32; t * d];
            for ti in 0..t {
                let l = &logits[ti * n..(ti + 1) * n];
                let mut p = l.to_vec();
                // What the experts are ranked by: the logits, or (sigmoid routing) the sigmoid
                // scores plus the learned selection bias, with only the best groups kept.
                let mut rank: Vec<f32> = l.to_vec();
                if let Routing::Sigmoid { groups, groups_kept, .. } = moe.routing {
                    p = l.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                    rank = p.iter().enumerate().map(|(e, &v)| v + moe.selection_bias.as_ref().map_or(0.0, |b| b[e])).collect();
                    if groups > 1 && n >= groups {
                        // A group's score is the sum of its two best experts (DeepSeek-V3).
                        let size = n / groups;
                        let mut gs: Vec<(usize, f32)> = (0..groups)
                            .map(|g| {
                                let mut v = rank[g * size..(g + 1) * size].to_vec();
                                v.sort_by(|a, b| b.total_cmp(a));
                                (g, v.iter().take(2).sum())
                            })
                            .collect();
                        gs.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for &(g, _) in gs.iter().skip(groups_kept) {
                            rank[g * size..(g + 1) * size].fill(f32::NEG_INFINITY);
                        }
                    }
                } else if let Routing::GroupSoftmax { groups, groups_kept, .. } = moe.routing {
                    softmax(&mut p);
                    rank = p.clone();
                    if groups > 1 && n >= groups {
                        let size = n / groups;
                        let mut gs: Vec<(usize, f32)> = (0..groups)
                            .map(|g| (g, rank[g * size..(g + 1) * size].iter().copied().fold(f32::NEG_INFINITY, f32::max)))
                            .collect();
                        gs.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for &(g, _) in gs.iter().skip(groups_kept) {
                            rank[g * size..(g + 1) * size].fill(f32::NEG_INFINITY);
                        }
                    }
                } else {
                    softmax(&mut p);
                }
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&x, &y| rank[y].partial_cmp(&rank[x]).unwrap_or(std::cmp::Ordering::Equal));
                let chosen: Vec<usize> = order[..moe.top_k.min(n)].to_vec();
                let weights: Vec<f32> = match moe.routing {
                    Routing::Sigmoid { renormalize, scale, .. } | Routing::GroupSoftmax { renormalize, scale, .. } => {
                        let wv: Vec<f32> = chosen.iter().map(|&e| p[e]).collect();
                        let s: f32 = wv.iter().sum::<f32>() + 1e-20;
                        wv.iter().map(|v| if renormalize { v / s } else { *v } * scale).collect()
                    }
                    Routing::SoftmaxTopK { renormalize } => {
                        let wv: Vec<f32> = chosen.iter().map(|&e| p[e]).collect();
                        let s: f32 = wv.iter().sum();
                        if renormalize && s > 0.0 { wv.iter().map(|v| v / s).collect() } else { wv }
                    }
                    _ => {
                        let mut wv: Vec<f32> = chosen.iter().map(|&e| l[e]).collect();
                        softmax(&mut wv);
                        wv
                    }
                };
                let xi = &y_in[ti * d..(ti + 1) * d];
                for (&e, &wt) in chosen.iter().zip(&weights) {
                    if wt > 0.0 {
                        let (y, _) = expert_clamped(&moe.experts[e], xi, 1, m.activation, w, moe.clamped_glu);
                        for c in 0..d {
                            out[ti * d + c] += wt * y[c];
                        }
                    }
                }
                if let Some(sh) = &moe.shared {
                    let (y, _) = expert(sh, xi, 1, m.activation, w);
                    let g = moe.shared_gate.as_ref().map_or(1.0, |g| 1.0 / (1.0 + (-matmul(g, xi, 1, w)[0]).exp()));
                    for c in 0..d {
                        out[ti * d + c] += g * y[c];
                    }
                }
                if ti == token {
                    routed = Some(Routed { probs: p, chosen, weights, top_k: moe.top_k });
                }
            }
            out
        }
        FeedForward::ChannelMix(cm) => {
            let mut full = Vec::new();
            let y = super::step_mix::channel_mix(cm, &y_in, t, w, &mut full);
            for (id, title, tex, width, v) in full {
                let r = row(&v, width);
                stages.push((id, title, tex, width, r));
            }
            y
        }
        _ => vec![0f32; t * d],
    };
    stages.push(("ff_out".into(), "Feed-forward's write".into(), "y".into(), d, row(&ff, d)));
    let ff_raw = ff.clone();
    if let Some(n) = &b.post_ff_norm {
        ff = norm(n, &ff, d);
    }
    if b.parallel {
        for (hv, av) in h.iter_mut().zip(&attn) {
            *hv += av * m.residual_scale;
        }
    }
    for (hv, fv) in h.iter_mut().zip(&ff) {
        *hv += fv * m.residual_scale;
    }
    if let Some(pl) = &b.per_layer {
        let (Some(states), Some(ids)) = (states, ids) else { bail!("Per-layer inputs need the token ids and the embedding (walk with the trace)") };
        let mut full = Vec::new();
        let back = super::step_mix::per_layer_input(m, pl, li, &h, &states[0], ids, t, w, &mut full)?;
        for (id, title, tex, width, v) in full {
            let r = row(&v, width);
            stages.push((id, title, tex, width, r));
        }
        for (hv, bv) in h.iter_mut().zip(&back) {
            *hv += bv;
        }
    }
    if b.layer_scalar != 1.0 {
        h.iter_mut().for_each(|v| *v *= b.layer_scalar);
    }
    stages.push(("output".into(), "Residual stream out".into(), "h^{(\\ell+1)} = h' + y".into(), d, row(&h, d)));
    Ok(Out { stages, probs, scores, rope: turns, routed, mixed, attn: attn_raw, ff: ff_raw, out: h })
}

/// The engine's own run of `ids` with everything recorded.
pub fn engine_trace(m: &Model, ids: &[u32]) -> Result<Trace> {
    let mut cache = m.new_cache_f32();
    let mut trace = Trace::default();
    m.forward(ids, &mut cache, &Controls::default(), Record { states: true, attention: true, routing: true, parts: true, memory: false }, &mut trace)?;
    Ok(trace)
}

/// Walk block `layer` on `ids`, the chosen `token` shown in detail. `quant` also reruns the
/// block with re-quantised weights.
pub fn walk(m: &Model, ids: &[u32], layer: usize, token: usize, quant: bool) -> Result<Walk> {
    let trace = engine_trace(m, ids)?;
    walk_ids(m, &trace, ids.len(), Some(ids), layer, token, quant)
}

pub fn walk_with(m: &Model, trace: &Trace, t: usize, layer: usize, token: usize, quant: bool) -> Result<Walk> {
    walk_ids(m, trace, t, None, layer, token, quant)
}

/// As `walk_with`, with the token ids (Gemma 4's per-layer inputs read them).
pub fn walk_ids(m: &Model, trace: &Trace, t: usize, ids: Option<&[u32]>, layer: usize, token: usize, quant: bool) -> Result<Walk> {
    if layer >= m.blocks.len() {
        bail!("Layer {layer} is outside the model's {} layers", m.blocks.len());
    }
    let token = token.min(t.saturating_sub(1));
    let d = m.hidden;
    let h_in = &trace.states[layer];
    let o = reference(m, layer, h_in, t, token, Weights::Stored, Some(&trace.states), ids)?;
    let b = &m.blocks[layer];
    let mut stages: Vec<Stage> = o.stages.iter().map(|(id, title, tex, width, row)| Stage { id: id.clone(), title: title.clone(), tex: tex.clone(), width: *width, row: row.clone(), engine_err: None }).collect();
    let set = |stages: &mut Vec<Stage>, id: &str, e: Option<f32>| {
        if let Some(s) = stages.iter_mut().find(|s| s.id == id) {
            s.engine_err = e;
        }
    };
    if let Some(x) = &b.attn_norm {
        let mut mine = h_in.clone();
        x.apply(&mut mine, d);
        let ours = norm(x, h_in, d);
        set(&mut stages, "attn_norm", err(&ours, &mine));
    }
    set(&mut stages, "input", Some(0.0));
    if b.mamba.is_none() {
        if let Some(mx) = trace.mixed.get(layer) {
            set(&mut stages, "heads", err(&o.mixed, mx));
        }
    }
    if let Some(ao) = trace.attention_out.get(layer) {
        set(&mut stages, "attn_out", err(&o.attn, ao));
    }
    if let Some(fo) = trace.feed_forward_out.get(layer) {
        set(&mut stages, "ff_out", err(&o.ff, fo));
    }
    let engine_out = &trace.states[layer + 1];
    set(&mut stages, "output", err(&o.out, engine_out));
    let mut max_err = stages.iter().filter_map(|s| s.engine_err).fold(0f32, f32::max);
    if let Some(ep) = trace.attention.get(layer).filter(|p| p.len() == o.probs.len() && !p.is_empty()) {
        max_err = max_err.max(err(&o.probs, ep).unwrap_or(0.0));
    }
    let rel_err = rel(&o.out, engine_out);
    // A tile of the first product of the block.
    let first = super::step_mix::first_linear(b);
    let n = 8.min(first.rows).min(first.cols);
    let x = match &b.attn_norm {
        Some(nm) => norm(nm, &h_in[token * d..(token + 1) * d], d),
        None => h_in[token * d..(token + 1) * d].to_vec(),
    };
    let mut wt = Vec::new();
    let mut row = vec![0f32; first.cols];
    let mut y = Vec::new();
    for r in 0..n {
        first.row(r, &mut row);
        wt.extend_from_slice(&row[..n]);
        y.push(row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() + first.bias.as_ref().map_or(0.0, |b| b[r]));
    }
    let tile = Tile { tensor: first.tag.as_deref().unwrap_or("").to_string(), w: wt, x: x[..n].to_vec(), n, y };
    let mut q = Vec::new();
    if quant {
        for scheme in [Weights::Int8Row, Weights::Int4Group32] {
            let oq = reference(m, layer, h_in, t, token, scheme, Some(&trace.states), ids)?;
            first.row(0, &mut row);
            let worst = requantise(&mut row, scheme);
            q.push((scheme.label().to_string(), rel(&oq.out, &o.out), worst));
        }
    }
    Ok(Walk { layer, tokens: t, token, heads: if b.attention_free() { 0 } else { b.attention.heads }, stages, probs: o.probs, scores: o.scores, rope: o.rope, tile, routed: o.routed, quant: q, max_err, rel_err })
}

/// The block's output for every token (our reference, stored weights).
pub fn block_out(m: &Model, layer: usize, h_in: &[f32], t: usize) -> Result<Vec<f32>> {
    Ok(reference(m, layer, h_in, t, 0, Weights::Stored, None, None)?.out)
}
