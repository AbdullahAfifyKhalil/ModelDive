//! The forward passes of the encoder–decoder runner: the encoder over the whole source once,
//! and decoder steps that read one new token per running sequence against a key/value cache of
//! their own self-attention and the cross-attention keys/values computed once from the source.
//! Several sequences (beams) step together so that every weight is read once per step.

use modeldive_core::{bail, Result};

use crate::linear::Linear;
use crate::nn;
use crate::s2s_arch::{Attn, Ffn, Positions, Stack, Weights};

/// T5's relative position bucket (transformers' `_relative_position_bucket`, in f32 like torch).
pub fn bucket(relative: i64, bidirectional: bool, buckets: usize, max_distance: usize) -> usize {
    let mut n = buckets as i64;
    let mut out = 0i64;
    let mut rp = relative;
    if bidirectional {
        n /= 2;
        if rp > 0 {
            out += n;
        }
        rp = rp.abs();
    } else {
        rp = -rp.min(0);
    }
    let exact = n / 2;
    if rp < exact {
        out += rp;
    } else {
        let large = exact + ((rp as f32 / exact as f32).ln() / (max_distance as f32 / exact as f32).ln() * (n - exact) as f32) as i64;
        out += large.min(n - 1);
    }
    out as usize
}

/// Multi-head attention with an optional additive bias (heads × nq × nk) and a causal limit
/// (query i sees keys `..= offset + i`). Returns the mixed values and, when asked, the weights.
#[allow(clippy::too_many_arguments)]
pub fn attend(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, dk: usize, scale: f32, bias: Option<&[f32]>, causal: Option<usize>, keep: bool) -> (Vec<f32>, Vec<f32>) {
    let w = heads * dk;
    let mut out = vec![0f32; nq * w];
    let mut probs = if keep { vec![0f32; heads * nq * nk] } else { Vec::new() };
    let mut row = vec![0f32; nk];
    for h in 0..heads {
        for i in 0..nq {
            let qi = &q[i * w + h * dk..i * w + (h + 1) * dk];
            let limit = causal.map_or(nk, |o| (o + i + 1).min(nk));
            let mut max = f32::NEG_INFINITY;
            for (j, r) in row.iter_mut().enumerate().take(limit) {
                let kj = &k[j * w + h * dk..j * w + (h + 1) * dk];
                let mut s = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                if let Some(b) = bias {
                    s += b[(h * nq + i) * nk + j];
                }
                *r = s;
                max = max.max(s);
            }
            let mut total = 0f32;
            for r in row.iter_mut().take(limit) {
                *r = (*r - max).exp();
                total += *r;
            }
            let o = &mut out[i * w + h * dk..i * w + (h + 1) * dk];
            for (j, r) in row.iter().enumerate().take(limit) {
                let p = r / total;
                if keep {
                    probs[(h * nq + i) * nk + j] = p;
                }
                let vj = &v[j * w + h * dk..j * w + (h + 1) * dk];
                o.iter_mut().zip(vj).for_each(|(a, b)| *a += p * b);
            }
        }
    }
    (out, probs)
}

/// The encoder's output.
pub struct EncOut {
    /// source × hidden.
    pub states: Vec<f32>,
    /// Per layer: heads × n × n.
    pub attention: Vec<Vec<f32>>,
    /// Per layer (embedding first): each token's vector size.
    pub norms: Vec<Vec<f32>>,
}

/// Cross-attention keys and values per decoder layer (from the source, computed once).
pub struct CrossCache {
    pub kv: Vec<(Vec<f32>, Vec<f32>)>,
    pub src: usize,
}

/// One sequence's self-attention cache.
#[derive(Clone, Default)]
pub struct KvCache {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
}

/// What the probes see of one sequence's step.
#[derive(Default, Clone)]
pub struct Probe {
    /// Per layer: heads × (position + 1).
    pub self_attention: Vec<Vec<f32>>,
    /// Per layer: heads × source.
    pub cross_attention: Vec<Vec<f32>>,
    /// Per layer: every head's query for the source (heads · head width).
    pub cross_query: Vec<Vec<f32>>,
    /// Embedding first, then each layer: the vector size.
    pub norms: Vec<f32>,
    /// Each layer's output (hidden each), for the logit lens.
    pub states: Vec<Vec<f32>>,
}

fn mlp(w: &Weights, f: &Ffn, x: &[f32], n: usize) -> Vec<f32> {
    let mut mid = f.wi.forward(x, n);
    mid.iter_mut().for_each(|v| *v = w.activation.apply(*v));
    if let Some(g) = &f.wi2 {
        let lin = g.forward(x, n);
        mid.iter_mut().zip(lin).for_each(|(a, b)| *a *= b);
    }
    f.wo.forward(&mid, n)
}

impl Weights {
    fn position_row<'a>(&'a self, stack: &'a Stack, pos: usize) -> Option<&'a [f32]> {
        let d = self.hidden;
        match &self.positions {
            Positions::Table { rows, offset, .. } => {
                let table = stack.positions.as_deref().unwrap_or(rows);
                let r = pos + offset;
                table.get(r * d..(r + 1) * d)
            }
            Positions::Relative { .. } => None,
        }
    }

    /// The longest source or target the positions allow.
    pub fn max_positions(&self) -> usize {
        match &self.positions {
            Positions::Table { count, .. } => *count,
            Positions::Relative { .. } => usize::MAX,
        }
    }

    /// Token embeddings plus positions (and the embedding norm), for `ids` at `start..`.
    fn embed(&self, stack: &Stack, ids: &[u32], start: usize, decoder: bool) -> Result<Vec<f32>> {
        let d = self.hidden;
        let mut h = vec![0f32; ids.len() * d];
        for (t, &id) in ids.iter().enumerate() {
            if id as usize >= self.vocab {
                bail!("Token id {id} is outside the vocabulary ({})", self.vocab);
            }
            let row = &mut h[t * d..(t + 1) * d];
            self.embed.row(id as usize, row);
            row.iter_mut().for_each(|v| *v *= self.embed_scale);
            let before = decoder && self.norm_before_positions;
            if before {
                if let Some(n) = &stack.embed_norm {
                    n.apply(row, d);
                }
            }
            if !matches!(self.positions, Positions::Relative { .. }) {
                let Some(p) = self.position_row(stack, start + t) else { bail!("The text is longer than this model's {} positions", self.max_positions()) };
                row.iter_mut().zip(p).for_each(|(a, b)| *a += b);
            }
            if !before {
                if let Some(n) = &stack.embed_norm {
                    n.apply(row, d);
                }
            }
        }
        Ok(h)
    }

    /// Pre- or post-norm residual around a block.
    fn residual(&self, h: &mut [f32], norm: &crate::ops::Norm, f: impl FnOnce(&[f32]) -> Vec<f32>) {
        let d = self.hidden;
        if self.pre_norm {
            let mut x = h.to_vec();
            norm.apply(&mut x, d);
            nn::add(h, &f(&x));
        } else {
            let y = f(h);
            nn::add(h, &y);
            norm.apply(h, d);
        }
    }

    /// T5 position bias for queries at `q0..q0+nq` and keys `0..nk` (heads × nq × nk).
    fn rel_bias(&self, decoder: bool, q0: usize, nq: usize, nk: usize) -> Option<Vec<f32>> {
        let Positions::Relative { encoder, decoder: dec, buckets, max_distance } = &self.positions else { return None };
        let table = if decoder { dec } else { encoder };
        let h = self.heads;
        let mut out = vec![0f32; h * nq * nk];
        for i in 0..nq {
            for j in 0..nk {
                let b = bucket(j as i64 - (q0 + i) as i64, !decoder, *buckets, *max_distance);
                for head in 0..h {
                    out[(head * nq + i) * nk + j] = table.get(b * h + head).copied().unwrap_or(0.0);
                }
            }
        }
        Some(out)
    }

    /// Run the encoder over source ids.
    pub fn encode(&self, ids: &[u32], keep: bool) -> Result<EncOut> {
        let n = ids.len();
        if n == 0 {
            bail!("Nothing to encode");
        }
        let h = self.embed(&self.encoder, ids, 0, false)?;
        self.encode_embeds(h, n, keep)
    }

    /// Run the encoder over ready-made input vectors (n × hidden), e.g. Chronos-Bolt's patch
    /// embeddings.
    pub fn encode_embeds(&self, mut h: Vec<f32>, n: usize, keep: bool) -> Result<EncOut> {
        let d = self.hidden;
        if n == 0 {
            bail!("Nothing to encode");
        }
        let mut norms = vec![nn::row_norms(&h, d)];
        let bias = self.rel_bias(false, 0, n, n);
        let mut attention = Vec::new();
        for (at, layer) in self.encoder.layers.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(at) {
                continue;
            }
            let a: &Attn = &layer.attn;
            let mut probs = Vec::new();
            self.residual(&mut h, &a.norm, |x| {
                let (q, k, v) = (a.q.forward(x, n), a.k.forward(x, n), a.v.forward(x, n));
                let (mixed, p) = attend(&q, n, &k, &v, n, self.heads, self.head_dim, self.attn_scale, bias.as_deref(), None, keep);
                probs = p;
                a.o.forward(&mixed, n)
            });
            self.residual(&mut h, &layer.ffn.norm, |x| mlp(self, &layer.ffn, x, n));
            crate::inner::layer(at, &mut h, d);
            attention.push(probs);
            norms.push(nn::row_norms(&h, d));
        }
        if let Some(f) = &self.encoder.final_norm {
            f.apply(&mut h, d);
        }
        Ok(EncOut { states: h, attention, norms })
    }

    /// Cross-attention keys and values of every decoder layer.
    pub fn cross_cache(&self, enc: &EncOut) -> CrossCache {
        let src = enc.states.len() / self.hidden;
        let kv = self.decoder.layers.iter().filter_map(|l| l.cross.as_ref()).map(|c| (c.k.forward(&enc.states, src), c.v.forward(&enc.states, src))).collect();
        CrossCache { kv, src }
    }

    /// The output head over states (rows × hidden), with the final norm already applied.
    pub fn head_logits(&self, states: &[f32], rows: usize) -> Vec<f32> {
        let head: &Linear = self.head.as_ref().unwrap_or(&self.embed);
        let mut l = if self.head_scale != 1.0 {
            let x: Vec<f32> = states.iter().map(|v| v * self.head_scale).collect();
            head.forward(&x, rows)
        } else {
            head.forward(states, rows)
        };
        if !self.final_logits_bias.is_empty() {
            for r in l.chunks_mut(self.vocab) {
                nn::add(r, &self.final_logits_bias);
            }
        }
        l
    }

    /// The decoder's final norm over states, when the model has one.
    pub fn final_norm(&self, x: &mut [f32]) {
        if let Some(f) = &self.decoder.final_norm {
            f.apply(x, self.hidden);
        }
    }

    /// One decoder step: `tokens[b]` at target position `pos` for each sequence `b`, with its
    /// cache. Returns logits (sequences × vocab) and, for `probe = Some(b)`, that sequence's inside.
    pub fn step(&self, cross: &CrossCache, tokens: &[u32], caches: &mut [KvCache], pos: usize, probe: Option<usize>) -> Result<(Vec<f32>, Option<Probe>)> {
        let nb = tokens.len();
        let (h, pr) = self.step_hidden(cross, tokens, caches, pos, probe)?;
        Ok((self.head_logits(&h, nb), pr))
    }

    /// `step` without the output head: the decoder's final states (sequences × hidden, after the
    /// final norm).
    pub fn step_hidden(&self, cross: &CrossCache, tokens: &[u32], caches: &mut [KvCache], pos: usize, probe: Option<usize>) -> Result<(Vec<f32>, Option<Probe>)> {
        let nb = tokens.len();
        let d = self.hidden;
        let layers = self.decoder.layers.len();
        if pos >= self.max_positions() {
            bail!("The output reached this model's {} positions", self.max_positions());
        }
        for c in caches.iter_mut() {
            if c.keys.len() != layers {
                c.keys = vec![Vec::new(); layers];
                c.values = vec![Vec::new(); layers];
            }
        }
        let mut h = Vec::with_capacity(nb * d);
        for &t in tokens {
            h.extend(self.embed(&self.decoder, &[t], pos, true)?);
        }
        let mut pr = probe.map(|b| Probe { norms: vec![nn::row_norms(&h[b * d..(b + 1) * d], d)[0]], ..Default::default() });
        let bias = self.rel_bias(true, pos, 1, pos + 1);
        let w = self.heads * self.head_dim;
        for (l, layer) in self.decoder.layers.iter().enumerate() {
            crate::stop::check()?;
            let a = &layer.attn;
            let mut probes = Vec::new();
            self.residual(&mut h, &a.norm, |x| {
                let (q, k, v) = (a.q.forward(x, nb), a.k.forward(x, nb), a.v.forward(x, nb));
                let mut mixed = Vec::with_capacity(nb * w);
                for (b, c) in caches.iter_mut().enumerate() {
                    c.keys[l].extend_from_slice(&k[b * w..(b + 1) * w]);
                    c.values[l].extend_from_slice(&v[b * w..(b + 1) * w]);
                    let (m, p) = attend(&q[b * w..(b + 1) * w], 1, &c.keys[l], &c.values[l], pos + 1, self.heads, self.head_dim, self.attn_scale, bias.as_deref(), None, probe == Some(b));
                    mixed.extend(m);
                    if probe == Some(b) {
                        probes = p;
                    }
                }
                a.o.forward(&mixed, nb)
            });
            if let Some(p) = pr.as_mut() {
                p.self_attention.push(std::mem::take(&mut probes));
            }
            if let (Some(c), Some((ck, cv))) = (&layer.cross, cross.kv.get(l)) {
                self.residual(&mut h, &c.norm, |x| {
                    let q = c.q.forward(x, nb);
                    if let (Some(p), Some(b)) = (pr.as_mut(), probe) {
                        p.cross_query.push(q[b * w..(b + 1) * w].to_vec());
                    }
                    let mut mixed = Vec::with_capacity(nb * w);
                    for b in 0..nb {
                        let (m, p) = attend(&q[b * w..(b + 1) * w], 1, ck, cv, cross.src, self.heads, self.head_dim, self.attn_scale, None, None, probe == Some(b));
                        mixed.extend(m);
                        if probe == Some(b) {
                            probes = p;
                        }
                    }
                    c.o.forward(&mixed, nb)
                });
                if let Some(p) = pr.as_mut() {
                    p.cross_attention.push(std::mem::take(&mut probes));
                }
            }
            self.residual(&mut h, &layer.ffn.norm, |x| mlp(self, &layer.ffn, x, nb));
            crate::inner::layer(self.encoder.layers.len() + l, &mut h, d);
            if let (Some(p), Some(b)) = (pr.as_mut(), probe) {
                let row = &h[b * d..(b + 1) * d];
                p.norms.push(nn::row_norms(row, d)[0]);
                p.states.push(row.to_vec());
            }
        }
        self.final_norm(&mut h);
        Ok((h, pr))
    }

    /// The logit lens: each layer's state through the final norm (pre-norm models) and the head.
    pub fn lens(&self, probe: &Probe) -> Vec<f32> {
        let d = self.hidden;
        let mut x: Vec<f32> = probe.states.concat();
        if self.pre_norm {
            for r in x.chunks_mut(d) {
                self.final_norm(r);
            }
        }
        self.head_logits(&x, probe.states.len())
    }
}

/// One head of one decoder layer at one written token, with everything its arithmetic needs: where
/// it looks in the source, what it takes from there, and the scores the step ends in.
#[derive(Debug, Clone, Default)]
pub struct Glance {
    /// This head's query, and per source position its key and value.
    pub q: Vec<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub scale: f32,
    /// The attention over the source, and the values mixed by it.
    pub probs: Vec<f32>,
    pub mixed: Vec<f32>,
    /// The decoder's last state as the output head reads it, and the raw score of every token.
    pub state: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Glance {
    /// Head `head` of a query and of keys and values laid out `source × (heads · width)`.
    pub fn of(q: &[f32], keys: &[f32], values: &[f32], heads: usize, width: usize, head: usize, scale: f32) -> Glance {
        let w = heads * width;
        let cut = |v: &[f32]| -> Vec<f32> { v.chunks(w).flat_map(|r| r[head * width..(head + 1) * width].iter().copied()).collect() };
        let (q, keys, values) = (cut(q), cut(keys), cut(values));
        let s: Vec<f32> = keys.chunks(width).map(|k| k.iter().zip(&q).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
        let top = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = s.iter().map(|v| (v - top).exp()).collect();
        let sum: f32 = e.iter().sum();
        let probs: Vec<f32> = e.iter().map(|v| v / sum).collect();
        let mut mixed = vec![0f32; width];
        for (p, v) in probs.iter().zip(values.chunks(width)) {
            mixed.iter_mut().zip(v).for_each(|(m, v)| *m += p * v);
        }
        Glance { q, keys, values, scale, probs, mixed, ..Default::default() }
    }
}

impl Weights {
    /// Follow the decoder over `read` (start token first) and look inside the step that reads its
    /// last token.
    pub fn glance(&self, src: &[u32], read: &[u32], layer: usize, head: usize) -> Result<Glance> {
        let Some((&last, before)) = read.split_last() else { bail!("Nothing was written") };
        let enc = self.encode(src, false)?;
        let cross = self.cross_cache(&enc);
        let mut cache = vec![KvCache::default()];
        for (pos, &t) in before.iter().enumerate() {
            self.step_hidden(&cross, &[t], &mut cache, pos, None)?;
        }
        let (mut h, pr) = self.step_hidden(&cross, &[last], &mut cache, before.len(), Some(0))?;
        let pr = pr.unwrap_or_default();
        let (Some(q), Some((k, v))) = (pr.cross_query.get(layer), cross.kv.get(layer)) else { bail!("Decoder layer {layer} does not read the source") };
        let mut g = Glance::of(q, k, v, self.heads, self.head_dim, head.min(self.heads - 1), self.attn_scale);
        g.logits = self.head_logits(&h, 1);
        h.iter_mut().for_each(|v| *v *= self.head_scale);
        g.state = h;
        Ok(g)
    }

    /// The output head's weights for one token, and its bias.
    pub fn word(&self, id: usize) -> (Vec<f32>, f32) {
        let head: &Linear = self.head.as_ref().unwrap_or(&self.embed);
        let mut row = vec![0f32; head.cols];
        head.row(id, &mut row);
        let b = head.bias.as_ref().and_then(|b| b.get(id)).copied().unwrap_or(0.0) + self.final_logits_bias.get(id).copied().unwrap_or(0.0);
        (row, b)
    }
}
