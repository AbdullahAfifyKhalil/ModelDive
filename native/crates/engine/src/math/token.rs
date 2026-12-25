//! One token's way through the model, number by number, for the Equations style of Live.
//!
//! `Follow` keeps a KV cache of its own and reads tokens as the generation writes them, so
//! looking at the token on stage costs one token's pass, whatever the length of the text (a
//! recurrent model that is scrubbed backwards reads the text again). `Follow::detail` then works
//! one layer and head out in plain loops from that pass (`step`'s own arithmetic: weights a row
//! at a time), and keeps how far each part is from what the engine recorded.

use modeldive_core::{bail, Result};

use super::step::{act, expert_clamped, matmul, norm, route, Turn, Weights};
use super::step_mix::{inv_freq, rotate};
use crate::model::{Cache, Controls, FeedForward, Model, Record, Trace};
use crate::ops::{Norm, NormKind};

pub struct Follow {
    cache: Cache,
    /// The recurrent layers' states before the last token: (layer, window, state).
    before: Vec<(usize, Vec<f32>, Vec<f32>)>,
    pub ids: Vec<u32>,
    /// The last token's pass.
    pub trace: Trace,
    pub logits: Vec<f32>,
    pub controls: Controls,
}

/// The feed-forward block of one token.
pub enum Ff {
    Dense { gate: Option<Vec<f32>>, up: Vec<f32>, inner: Vec<f32>, y: Vec<f32> },
    Moe { logits: Vec<f32>, probs: Vec<f32>, chosen: Vec<usize>, weights: Vec<f32>, outs: Vec<Vec<f32>>, shared: Option<Vec<f32>>, y: Vec<f32> },
    /// Another kind (RWKV's channel mix, a dense block with experts beside it): only its output.
    Other(Vec<f32>),
    Nothing,
}

/// Attention of one head for one token.
pub struct Head {
    /// Queries straight from the projection, and as used (normed, clipped, rotated).
    pub q_raw: Vec<f32>,
    pub q_normed: Option<Vec<f32>>,
    pub q: Vec<f32>,
    pub turns: Vec<Turn>,
    /// Keys and values of every position (rows), as cached.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub scores: Vec<f32>,
    /// A learned score that takes a share of the attention and has no value.
    pub sink: Option<f32>,
    pub probs: Vec<f32>,
    pub out: Vec<f32>,
    /// The head writes something else than Σ p v: an intervention changed it.
    pub changed: bool,
}

/// One Mamba channel's update.
pub struct Ssm {
    pub inner: usize,
    pub state: usize,
    /// Convolved, activated input and gate per channel; step size per channel.
    pub u: Vec<f32>,
    pub z: Vec<f32>,
    pub delta: Vec<f32>,
    pub b: Vec<f32>,
    pub c: Vec<f32>,
    /// channels × state, before and after this token.
    pub before: Vec<f32>,
    pub after: Vec<f32>,
    pub y: Vec<f32>,
}

pub struct Detail {
    pub layer: usize,
    pub head: usize,
    pub pos: usize,
    pub h_in: Vec<f32>,
    pub x: Vec<f32>,
    pub att: Option<Head>,
    pub ssm: Option<Ssm>,
    /// All heads' outputs side by side, after any output gate: what the output matrix reads.
    pub mixed: Vec<f32>,
    /// The output matrix's result, before a post-norm.
    pub written: Vec<f32>,
    /// What the mixer adds to the stream (after post-norm and residual scale).
    pub attn: Vec<f32>,
    pub h_mid: Vec<f32>,
    pub y_in: Vec<f32>,
    pub ff: Ff,
    pub ff_add: Vec<f32>,
    pub out: Vec<f32>,
    /// (part, largest difference from the engine's record).
    pub errs: Vec<(&'static str, f32)>,
}

impl Detail {
    pub fn err(&self, part: &str) -> Option<f32> {
        self.errs.iter().find(|e| e.0 == part).map(|e| e.1)
    }
}

fn far(a: &[f32], b: &[f32]) -> Option<f32> {
    (a.len() == b.len() && !a.is_empty()).then(|| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max))
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Follow {
    pub fn new(m: &Model, controls: Controls) -> Follow {
        Follow { cache: m.new_cache_f32(), before: Vec::new(), ids: Vec::new(), trace: Trace::default(), logits: Vec::new(), controls }
    }

    /// Read up to the last of `ids`; its pass is then held in `trace`.
    pub fn at(&mut self, m: &Model, ids: &[u32]) -> Result<()> {
        if ids.is_empty() {
            bail!("No token to follow yet");
        }
        if ids == self.ids && !self.logits.is_empty() {
            return Ok(());
        }
        let mut keep = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        if keep < self.ids.len() {
            // Attention's cache is one row per token and can be cut; a recurrent state cannot,
            // nor can keys whose rotation depends on the length.
            let cuttable = m.blocks.iter().all(|b| !b.attention_free() && b.attention.rope.as_ref().is_none_or(|r| r.long_inv_freq.is_none() && r.dynamic.is_none()) && !matches!(b.feed_forward, FeedForward::ChannelMix(_)));
            if cuttable && self.cache.len == self.ids.len() {
                let had = self.cache.len;
                for v in self.cache.keys.iter_mut().chain(self.cache.values.iter_mut()) {
                    let w = v.len() / had.max(1);
                    v.truncate(keep * w);
                }
                self.cache.len = keep;
            } else {
                self.cache = m.new_cache_f32();
                keep = 0;
            }
        }
        // A pass that records nothing would drop keys older than a sliding window.
        let quiet = Record { memory: true, ..Default::default() };
        let all = Record { states: true, attention: true, routing: true, parts: true, memory: true };
        self.logits.clear();
        self.ids.truncate(keep);
        let last = ids.len() - 1;
        if keep < last {
            m.forward_last(&ids[keep..last], &mut self.cache, &self.controls, quiet, &mut Trace::default())?;
            self.ids.extend_from_slice(&ids[keep..last]);
        }
        self.before = m.blocks.iter().enumerate().filter(|(_, b)| b.mamba.is_some()).map(|(i, _)| (i, self.cache.keys[i].clone(), self.cache.values[i].clone())).collect();
        self.trace = Trace::default();
        self.logits = m.forward_last(&ids[last..], &mut self.cache, &self.controls, all, &mut self.trace)?;
        self.ids.push(ids[last]);
        Ok(())
    }

    /// Layer `li`, head `head` for the token read last.
    pub fn detail(&self, m: &Model, li: usize, head: usize) -> Result<Detail> {
        if li >= m.blocks.len() || self.trace.states.len() <= li + 1 {
            bail!("Layer {li} was not recorded");
        }
        let (d, w) = (m.hidden, Weights::Stored);
        let b = &m.blocks[li];
        let a = &b.attention;
        let pos = self.ids.len() - 1;
        let h_in = self.trace.states[li].clone();
        let x = b.attn_norm.as_ref().map_or_else(|| h_in.clone(), |n| norm(n, &h_in, d));
        let mut errs = Vec::new();
        let (mut att, mut ssm) = (None, None);
        let mut mixed = self.trace.mixed.get(li).cloned().unwrap_or_default();
        let head = head.min(a.heads.saturating_sub(1));
        if let Some(mb) = &b.mamba {
            let (e, n, r) = (mb.inner, mb.state, mb.dt_rank);
            let (window, start) = self.before.iter().find(|x| x.0 == li).map(|x| (x.1.clone(), x.2.clone())).unwrap_or_default();
            let start = if start.len() == e * n { start } else { vec![0.0; e * n] };
            let xz = matmul(&mb.in_proj, &x, 1, w);
            let mut hist = if window.len() == (mb.kernel - 1) * e { window } else { vec![0.0; (mb.kernel - 1) * e] };
            hist.extend_from_slice(&xz[..e]);
            let u: Vec<f32> = (0..e)
                .map(|c| {
                    let acc = mb.conv_bias.as_ref().map_or(0.0, |b| b[c]) + (0..mb.kernel).map(|k| mb.conv[c * mb.kernel + k] * hist[k * e + c]).sum::<f32>();
                    acc * sig(acc)
                })
                .collect();
            let proj = matmul(&mb.x_proj, &u, 1, w);
            let delta: Vec<f32> = matmul(&mb.dt_proj, &proj[..r], 1, w).iter().map(|&v| if v > 20.0 { v } else { v.exp().ln_1p() }).collect();
            let (bb, cc) = (proj[r..r + n].to_vec(), proj[r + n..r + 2 * n].to_vec());
            let mut after = start.clone();
            let mut y = vec![0f32; e];
            for ch in 0..e {
                let mut o = 0f32;
                for s in 0..n {
                    let h = &mut after[ch * n + s];
                    *h = (delta[ch] * mb.a[ch * n + s]).exp() * *h + delta[ch] * bb[s] * u[ch];
                    o += *h * cc[s];
                }
                let z = xz[e + ch];
                y[ch] = (o + mb.d[ch] * u[ch]) * (z * sig(z));
            }
            if let Some(v) = self.cache.values.get(li).and_then(|v| far(v, &after)) {
                errs.push(("state", v));
            }
            mixed = y.clone();
            ssm = Some(Ssm { inner: e, state: n, z: xz[e..2 * e].to_vec(), u, delta, b: bb, c: cc, before: start, after, y });
        } else if !b.attention_free() && a.heads > 0 {
            let (nh, nk, hd, vd) = (a.heads, a.kv_heads, a.head_dim, a.v_dim);
            let slice = |v: &[f32]| v[head * hd..(head + 1) * hd].to_vec();
            let mut q = match &a.latent {
                Some(l) => match (&l.q, &l.q_a) {
                    (Some(p), _) => matmul(p, &x, 1, w),
                    (_, Some((qa, n, qb))) => matmul(qb, &norm(n, &matmul(qa, &x, 1, w), qa.rows), 1, w),
                    _ => vec![0.0; nh * hd],
                },
                None => matmul(&a.q, &x, 1, w),
            };
            let q_raw = slice(&q);
            if let Some(c) = a.clip {
                q.iter_mut().for_each(|v| *v = v.clamp(-c, c));
            }
            let q_normed = a.q_norm.as_ref().map(|n| {
                q = norm(n, &q, if a.qk_norm_per_head { hd } else { nh * hd });
                slice(&q)
            });
            let mut q = slice(&q);
            let mut turns = Vec::new();
            if let Some(rope) = &a.rope {
                let from = a.latent.as_ref().map_or(0, |l| l.nope);
                rotate(rope, inv_freq(rope, pos + 1), &mut q[from..], pos, Some(&mut turns));
            }
            let src = a.share_from.unwrap_or(li);
            let (kc, vc) = (&self.cache.keys[src], &self.cache.values[src]);
            let t = pos + 1;
            if kc.len() < t * nk * hd || vc.len() < t * nk * vd {
                bail!("The keys of layer {li} are not all kept");
            }
            let g = head / (nh / nk.max(1)).max(1);
            let k: Vec<f32> = (0..t).flat_map(|j| kc[(j * nk + g) * hd..(j * nk + g + 1) * hd].iter().copied()).collect();
            let v: Vec<f32> = (0..t).flat_map(|j| vc[(j * nk + g) * vd..(j * nk + g + 1) * vd].iter().copied()).collect();
            let first = a.window.map_or(0, |win| t.saturating_sub(win));
            let scores: Vec<f32> = (0..t)
                .map(|j| {
                    if j < first {
                        return f32::NEG_INFINITY;
                    }
                    let mut s = q.iter().zip(&k[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() * a.scale;
                    if let Some(cap) = a.softcap {
                        s = (s / cap).tanh() * cap;
                    }
                    if let Some(sl) = &a.alibi {
                        s -= sl[head] * (pos - j) as f32;
                    }
                    s
                })
                .collect();
            let sink = a.sinks.as_ref().map(|s| s[head]);
            let top = scores.iter().copied().chain(sink).fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
            let z = ex.iter().sum::<f32>() + sink.map_or(0.0, |s| (s - top).exp());
            let mine: Vec<f32> = ex.iter().map(|e| e / z).collect();
            let probs = self.trace.attention.get(li).filter(|p| p.len() == nh * t).map(|p| p[head * t..(head + 1) * t].to_vec());
            if let Some(e) = probs.as_ref().and_then(|p| far(p, &mine)) {
                errs.push(("softmax", e));
            }
            let mut out = vec![0f32; vd];
            for (j, p) in mine.iter().enumerate() {
                for c in 0..vd {
                    out[c] += p * v[j * vd + c];
                }
            }
            let mut changed = false;
            if mixed.len() == nh * vd {
                let e = far(&mixed[head * vd..(head + 1) * vd], &out).unwrap_or(0.0);
                let big = out.iter().fold(0f32, |m, v| m.max(v.abs()));
                changed = e > 0.02 * big.max(1e-3);
                if !changed {
                    errs.push(("mix", e));
                }
            }
            if let Some(gate) = &a.output_gate {
                let gv = matmul(gate, &x, 1, w);
                mixed.iter_mut().zip(&gv).for_each(|(m, g)| *m *= sig(*g));
            }
            att = Some(Head { q_raw, q_normed, q, turns, k, v, scores, sink, probs: mine, out, changed });
        }
        let scalar = if b.layer_scalar != 0.0 { b.layer_scalar } else { 1.0 };
        let recorded = |v: Option<&Vec<f32>>| v.map(|v| v.iter().map(|x| x / scalar).collect::<Vec<f32>>()).unwrap_or_else(|| vec![0.0; d]);
        let attn = recorded(self.trace.attention_out.get(li));
        // The output matrix: attention's, or the Mamba block's.
        let written = match (&att, &b.mamba) {
            (Some(_), _) => matmul(&a.o, &mixed, 1, w),
            (_, Some(mb)) => matmul(&mb.out_proj, &mixed, 1, w),
            _ => Vec::new(),
        };
        if !written.is_empty() {
            let mut after = b.post_attn_norm.as_ref().map_or_else(|| written.clone(), |n| norm(n, &written, d));
            after.iter_mut().for_each(|v| *v *= m.residual_scale);
            if let Some(e) = far(&after, &attn) {
                errs.push(("write", e));
            }
        }
        let h_mid: Vec<f32> = if b.parallel { h_in.clone() } else { h_in.iter().zip(&attn).map(|(a, b)| a + b).collect() };
        let y_in = match &b.ff_norm {
            Some(n) => norm(n, &h_mid, d),
            None if b.parallel => x.clone(),
            None => h_mid.clone(),
        };
        let ff_add = recorded(self.trace.feed_forward_out.get(li));
        let ff = match &b.feed_forward {
            FeedForward::Dense(e) if b.gemma_experts.is_none() => {
                let up = matmul(&e.up, &y_in, 1, w);
                let gate = e.gate.as_ref().map(|g| matmul(g, &y_in, 1, w));
                let mut inner: Vec<f32> = match &gate {
                    Some(g) => g.iter().zip(&up).map(|(g, u)| act(m.activation, *g) * u).collect(),
                    None => up.iter().map(|u| act(m.activation, *u)).collect(),
                };
                for &(l, k, v) in &self.controls.neuron_add {
                    if l == li && k < inner.len() {
                        inner[k] += v;
                    }
                }
                let y = matmul(&e.down, &inner, 1, w);
                Ff::Dense { gate, up, inner, y }
            }
            FeedForward::Moe(moe) => {
                let logits = matmul(&moe.router, &y_in, 1, w);
                let (probs, chosen, weights) = route(moe, &logits);
                let outs: Vec<Vec<f32>> = chosen.iter().map(|&e| expert_clamped(&moe.experts[e], &y_in, 1, m.activation, w, moe.clamped_glu).0).collect();
                let shared = moe.shared.as_ref().map(|s| {
                    let (mut y, _) = expert_clamped(s, &y_in, 1, m.activation, w, None);
                    let g = moe.shared_gate.as_ref().map_or(1.0, |g| sig(matmul(g, &y_in, 1, w)[0]));
                    y.iter_mut().for_each(|v| *v *= g);
                    y
                });
                let mut y = shared.clone().unwrap_or_else(|| vec![0.0; d]);
                for (o, wt) in outs.iter().zip(&weights) {
                    y.iter_mut().zip(o).for_each(|(y, o)| *y += wt * o);
                }
                Ff::Moe { logits, probs, chosen, weights, outs, shared, y }
            }
            FeedForward::Nothing => Ff::Nothing,
            _ => Ff::Other(ff_add.clone()),
        };
        if let Ff::Dense { y, .. } | Ff::Moe { y, .. } = &ff {
            let mut after = b.post_ff_norm.as_ref().map_or_else(|| y.clone(), |n| norm(n, y, d));
            after.iter_mut().for_each(|v| *v *= m.residual_scale);
            if let Some(e) = far(&after, &ff_add) {
                errs.push(("ff", e));
            }
        }
        Ok(Detail { layer: li, head, pos, h_in, x, att, ssm, mixed, written, attn, h_mid, y_in, ff, ff_add, out: self.trace.states[li + 1].clone(), errs })
    }
}

/// The parts of a norm: the mean taken off, the divisor's square before ε, and the gain on element i.
pub fn norm_parts(n: &Norm, x: &[f32], i: usize) -> (f64, f64, f64, f64) {
    let w = x.len().max(1) as f64;
    let mean = if n.kind == NormKind::Layer { x.iter().map(|&v| v as f64).sum::<f64>() / w } else { 0.0 };
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / w;
    let gain = n.weight.as_ref().and_then(|g| g.get(i)).map_or(1.0, |g| if n.offset { 1.0 + *g as f64 } else { *g as f64 });
    (mean, var, gain, n.bias.as_ref().and_then(|b| b.get(i)).map_or(0.0, |b| *b as f64))
}
