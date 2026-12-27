//! DeBERTa-v2 / v3: disentangled attention. Besides content-to-content scores, each query looks
//! at the keys' relative positions (c2p) and each key at the query's (p2c), through a shared
//! table of relative-position embeddings (optionally log-bucketed, normalised, and projected by
//! the content projections when `share_att_key`). v2 adds an optional convolution beside the
//! first layer.

use modeldive_core::{bail, Json, Result, Source};

use crate::enc_attn::{attend, deberta_bucket};
use crate::linear::Linear;
use crate::nn;
use crate::ops::{Activation, Norm};

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    pos_k: Option<Linear>,
    pos_q: Option<Linear>,
    o: Linear,
    norm1: Norm,
    up: Linear,
    down: Linear,
    norm2: Norm,
}

struct Conv {
    /// hidden × (hidden / groups) × kernel.
    weight: Vec<f32>,
    bias: Vec<f32>,
    kernel: usize,
    groups: usize,
    act: Activation,
    norm: Norm,
}

pub struct Deberta {
    layers: Vec<Layer>,
    rel: Option<Vec<f32>>,
    /// Half the relative table's rows (the attention span).
    span: usize,
    buckets: i64,
    max_relative: i64,
    c2p: bool,
    p2c: bool,
    act: Activation,
    conv: Option<Conv>,
    heads: usize,
    head_dim: usize,
}

fn has(s: &dyn Source, name: &str) -> bool {
    s.info(name).is_ok()
}

fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    let bias = format!("{base}.bias");
    Linear::load(s, &format!("{base}.weight"), has(s, &bias).then_some(bias.as_str()))
}

fn norm(s: &dyn Source, base: &str, eps: f32) -> Result<Norm> {
    nn::layer_norm(s, &format!("{base}.weight"), &format!("{base}.bias"), eps)
}

impl Deberta {
    pub fn load(s: &dyn Source, c: &Json, prefix: &str, hidden: usize, heads: usize, n_layers: usize, eps: f32) -> Result<Deberta> {
        let int = |k: &str| c.get(k).and_then(Json::as_i64);
        let p = |n: &str| format!("{prefix}{n}");
        let relative = c.get("relative_attention").and_then(Json::as_bool).unwrap_or(false);
        let buckets = int("position_buckets").unwrap_or(-1);
        let mut max_relative = int("max_relative_positions").unwrap_or(-1);
        if max_relative < 1 {
            max_relative = int("max_position_embeddings").unwrap_or(512);
        }
        let span = if buckets > 0 { buckets } else { max_relative } as usize;
        let types: Vec<String> = match c.get("pos_att_type") {
            Some(Json::Str(s)) => s.split('|').map(|t| t.trim().to_lowercase()).collect(),
            Some(v) => v.as_array().unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_lowercase).collect(),
            None => Vec::new(),
        };
        let (c2p, p2c) = (relative && types.iter().any(|t| t == "c2p"), relative && types.iter().any(|t| t == "p2c"));
        let share = c.get("share_att_key").and_then(Json::as_bool).unwrap_or(false);
        let rel = if relative && has(s, &p("encoder.rel_embeddings.weight")) {
            let mut table = crate::linear::vector(s, &p("encoder.rel_embeddings.weight"))?;
            let norm_rel = c.get("norm_rel_ebd").and_then(Json::as_str).unwrap_or("none");
            if norm_rel.contains("layer_norm") {
                norm(s, &p("encoder.LayerNorm"), eps)?.apply(&mut table, hidden);
            }
            if table.len() < 2 * span * hidden {
                bail!("DeBERTa's relative position table is smaller than its attention span");
            }
            table.truncate(2 * span * hidden);
            Some(table)
        } else {
            None
        };
        let mut layers = Vec::new();
        for l in 0..n_layers {
            let b = p(&format!("encoder.layer.{l}"));
            let a = format!("{b}.attention.self");
            let separate = !share && relative;
            layers.push(Layer {
                q: lin(s, &format!("{a}.query_proj"))?,
                k: lin(s, &format!("{a}.key_proj"))?,
                v: lin(s, &format!("{a}.value_proj"))?,
                pos_k: if separate && c2p { Some(lin(s, &format!("{a}.pos_key_proj"))?) } else { None },
                pos_q: if separate && p2c { Some(lin(s, &format!("{a}.pos_query_proj"))?) } else { None },
                o: lin(s, &format!("{b}.attention.output.dense"))?,
                norm1: norm(s, &format!("{b}.attention.output.LayerNorm"), eps)?,
                up: lin(s, &format!("{b}.intermediate.dense"))?,
                down: lin(s, &format!("{b}.output.dense"))?,
                norm2: norm(s, &format!("{b}.output.LayerNorm"), eps)?,
            });
        }
        let kernel = int("conv_kernel_size").unwrap_or(0).max(0) as usize;
        let conv = if kernel > 0 && has(s, &p("encoder.conv.conv.weight")) {
            let groups = int("conv_groups").unwrap_or(1).max(1) as usize;
            let weight = crate::linear::vector(s, &p("encoder.conv.conv.weight"))?;
            if weight.len() != hidden * (hidden / groups) * kernel {
                bail!("DeBERTa's convolution weights do not match the hidden size");
            }
            Some(Conv {
                weight,
                bias: crate::linear::vector(s, &p("encoder.conv.conv.bias"))?,
                kernel,
                groups,
                act: Activation::from_name(c.get("conv_act").and_then(Json::as_str).unwrap_or("tanh")),
                norm: norm(s, &p("encoder.conv.LayerNorm"), eps)?,
            })
        } else {
            None
        };
        Ok(Deberta {
            layers,
            rel,
            span,
            buckets,
            max_relative,
            c2p,
            p2c,
            act: Activation::from_name(c.get("hidden_act").and_then(Json::as_str).unwrap_or("gelu")),
            conv,
            heads,
            head_dim: hidden / heads.max(1),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.q.bytes() + l.k.bytes() + l.v.bytes() + l.o.bytes() + l.up.bytes() + l.down.bytes()).sum()
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn conv(&self, conv: &Conv, input: &[f32], out: &mut [f32], n: usize, d: usize) {
        // out = LayerNorm(out + act(conv1d(input))), "same" padding.
        let per = d / conv.groups;
        let pad = (conv.kernel - 1) / 2;
        let mut y = vec![0f32; n * d];
        for t in 0..n {
            for o in 0..d {
                let g = o / per;
                let mut s = conv.bias[o];
                for kk in 0..conv.kernel {
                    let src = t as i64 + kk as i64 - pad as i64;
                    if src < 0 || src >= n as i64 {
                        continue;
                    }
                    let row = &input[src as usize * d..src as usize * d + d];
                    for i in 0..per {
                        s += conv.weight[(o * per + i) * conv.kernel + kk] * row[g * per + i];
                    }
                }
                y[t * d + o] = conv.act.apply(s);
            }
        }
        nn::add(out, &y);
        conv.norm.apply(out, d);
    }

    /// The c2p + p2c bias for one layer (heads × n × n), already divided by the scale.
    fn bias(&self, l: &Layer, q: &[f32], k: &[f32], n: usize, scale: f32) -> Option<Vec<f32>> {
        let rel = self.rel.as_ref()?;
        if !self.c2p && !self.p2c {
            return None;
        }
        let rows = 2 * self.span;
        let (hd, heads) = (self.head_dim, self.heads);
        let width = heads * hd;
        let pos_k = if self.c2p { Some(l.pos_k.as_ref().unwrap_or(&l.k).forward(rel, rows)) } else { None };
        let pos_q = if self.p2c { Some(l.pos_q.as_ref().unwrap_or(&l.q).forward(rel, rows)) } else { None };
        let r = |i: usize, j: usize| deberta_bucket(i as i64 - j as i64, self.buckets, self.max_relative);
        let clamp = |x: i64| x.clamp(0, rows as i64 - 1) as usize;
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let mut bias = vec![0f32; heads * n * n];
        for h in 0..heads {
            let off = h * hd;
            for i in 0..n {
                for j in 0..n {
                    let mut s = 0f32;
                    if let Some(pk) = &pos_k {
                        let at = clamp(r(i, j) + self.span as i64);
                        s += dot(&q[i * width + off..i * width + off + hd], &pk[at * width + off..at * width + off + hd]);
                    }
                    if let Some(pq) = &pos_q {
                        let at = clamp(-r(j, i) + self.span as i64);
                        s += dot(&k[j * width + off..j * width + off + hd], &pq[at * width + off..at * width + off + hd]);
                    }
                    bias[(h * n + i) * n + j] = s / scale;
                }
            }
        }
        Some(bias)
    }

    pub fn run(&self, mut h: Vec<f32>, n: usize, keep: bool, states: &mut Vec<Vec<f32>>, attention: &mut Vec<Vec<f32>>) -> Result<Vec<f32>> {
        let d = self.heads * self.head_dim;
        let factor = 1 + self.c2p as usize + self.p2c as usize;
        let scale = ((self.head_dim * factor) as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(li) {
                continue;
            }
            let input = if li == 0 && self.conv.is_some() { Some(h.clone()) } else { None };
            let (q, k, v) = (l.q.forward(&h, n), l.k.forward(&h, n), l.v.forward(&h, n));
            let bias = self.bias(l, &q, &k, n, scale);
            let (mixed, probs) = attend(&q, &k, &v, n, self.heads, self.head_dim, 1.0 / scale, bias.as_deref(), None, keep);
            nn::add(&mut h, &l.o.forward(&mixed, n));
            l.norm1.apply(&mut h, d);
            let mut up = l.up.forward(&h, n);
            up.iter_mut().for_each(|x| *x = self.act.apply(*x));
            nn::add(&mut h, &l.down.forward(&up, n));
            l.norm2.apply(&mut h, d);
            if let (Some(conv), Some(input)) = (&self.conv, input) {
                self.conv(conv, &input, &mut h, n, d);
            }
            crate::inner::layer(li, &mut h, d);
            if keep {
                states.push(h.clone());
                attention.push(probs);
            }
        }
        Ok(h)
    }
}
