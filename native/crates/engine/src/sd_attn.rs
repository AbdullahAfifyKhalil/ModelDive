//! The attention parts of latent diffusion: diffusers' `Transformer2DModel` (group norm, a
//! projection in, `BasicTransformerBlock`s of self-attention, cross-attention to the text and
//! a GEGLU feed-forward, a projection out, the residual) and the VAE's single-head mid-block
//! attention.

use modeldive_core::{Result, Source};

use crate::linear::Linear;
use crate::nn::{self, Keep, Mask};
use crate::ops::{erf, Norm};
use crate::sd_nn::{has, GroupNorm, Map};

pub struct Attention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub heads: usize,
}

impl Attention {
    /// diffusers names (`to_q`, `to_k`, `to_v`, `to_out.0`) or the old VAE ones (`query`,
    /// `key`, `value`, `proj_attn`).
    pub fn load(s: &dyn Source, p: &str, heads: usize) -> Result<Attention> {
        let names = if has(s, &format!("{p}.to_q.weight")) { ["to_q", "to_k", "to_v", "to_out.0"] } else { ["query", "key", "value", "proj_attn"] };
        let lin = |n: &str| Linear::load(s, &format!("{p}.{n}.weight"), Some(&format!("{p}.{n}.bias")));
        Ok(Attention { q: lin(names[0])?, k: lin(names[1])?, v: lin(names[2])?, out: lin(names[3])?, heads: heads.max(1) })
    }

    pub fn bytes(&self) -> usize {
        self.q.bytes() + self.k.bytes() + self.v.bytes() + self.out.bytes()
    }

    /// `x` (n rows) attends to `ctx` (m rows; `x` itself when None). With `keep`, also returns
    /// the weights averaged over heads (`n × m`).
    /// With `keep`, the attention weights (`n × keys`): one head's, or every head averaged
    /// (`ALL_HEADS`).
    pub fn forward(&self, x: &[f32], n: usize, ctx: Option<(&[f32], usize)>, keep: Option<usize>) -> (Vec<f32>, Option<Vec<f32>>) {
        let q = self.q.forward(x, n);
        let (c, m) = ctx.unwrap_or((x, n));
        let k = self.k.forward(c, m);
        let v = self.v.forward(c, m);
        let width = self.q.rows;
        let hd = width / self.heads;
        let scale = (hd as f32).powf(-0.5);
        let rows: Vec<usize> = if keep.is_some() { (0..n).collect() } else { Vec::new() };
        let (mixed, w) = nn::attention(&q, n, &k, &v, m, self.heads, hd, scale, Mask::Full, if keep.is_some() { Keep::Rows(&rows) } else { Keep::Nothing });
        let maps = keep.map(|head| {
            if head != ALL_HEADS {
                let hh = head.min(self.heads - 1);
                return w[hh * n * m..(hh + 1) * n * m].to_vec();
            }
            let mut avg = vec![0f32; n * m];
            for hh in 0..self.heads {
                for (a, b) in avg.iter_mut().zip(&w[hh * n * m..(hh + 1) * n * m]) {
                    *a += b / self.heads as f32;
                }
            }
            avg
        });
        (self.out.forward(&mixed, n), maps)
    }
}

/// `keep` value for every head averaged.
pub const ALL_HEADS: usize = usize::MAX;

pub struct BasicBlock {
    pub norm1: Norm,
    pub attn1: Attention,
    pub norm2: Norm,
    pub attn2: Attention,
    pub norm3: Norm,
    /// GEGLU: `2 × inner` outputs, the first half values, the second half gates.
    pub ff_in: Linear,
    pub ff_out: Linear,
}

pub struct Transformer2D {
    pub norm: GroupNorm,
    pub proj_in: Linear,
    pub blocks: Vec<BasicBlock>,
    pub proj_out: Linear,
}

/// What a transformer reports while it runs.
pub struct CrossMaps {
    pub h: usize,
    pub w: usize,
    pub tokens: usize,
    /// Pixels × tokens, heads averaged, from the last block's cross-attention.
    pub maps: Vec<f32>,
}

impl Transformer2D {
    pub fn load(s: &dyn Source, p: &str, heads: usize, groups: usize) -> Result<Transformer2D> {
        let norm = GroupNorm::load(s, &format!("{p}.norm"), groups, 1e-6)?;
        let proj_in = Linear::load(s, &format!("{p}.proj_in.weight"), Some(&format!("{p}.proj_in.bias")))?;
        let proj_out = Linear::load(s, &format!("{p}.proj_out.weight"), Some(&format!("{p}.proj_out.bias")))?;
        let mut blocks = Vec::new();
        let mut i = 0;
        while has(s, &format!("{p}.transformer_blocks.{i}.attn1.to_q.weight")) {
            let b = format!("{p}.transformer_blocks.{i}");
            let ln = |n: &str| nn::layer_norm(s, &format!("{b}.{n}.weight"), &format!("{b}.{n}.bias"), 1e-5);
            blocks.push(BasicBlock {
                norm1: ln("norm1")?,
                attn1: Attention::load(s, &format!("{b}.attn1"), heads)?,
                norm2: ln("norm2")?,
                attn2: Attention::load(s, &format!("{b}.attn2"), heads)?,
                norm3: ln("norm3")?,
                ff_in: Linear::load(s, &format!("{b}.ff.net.0.proj.weight"), Some(&format!("{b}.ff.net.0.proj.bias")))?,
                ff_out: Linear::load(s, &format!("{b}.ff.net.2.weight"), Some(&format!("{b}.ff.net.2.bias")))?,
            });
            i += 1;
        }
        Ok(Transformer2D { norm, proj_in, blocks, proj_out })
    }

    pub fn bytes(&self) -> usize {
        self.proj_in.bytes() + self.proj_out.bytes() + self.blocks.iter().map(|b| b.attn1.bytes() + b.attn2.bytes() + b.ff_in.bytes() + b.ff_out.bytes()).sum::<usize>()
    }

    /// `ctx` is the text (`tokens × cross_dim`). With `keep`, the cross-attention maps.
    pub fn forward(&self, x: &Map, ctx: &[f32], tokens: usize, keep: Option<usize>) -> Result<(Map, Option<CrossMaps>)> {
        let n = x.pixels();
        let normed = self.norm.forward(x, false);
        let mut h = self.proj_in.forward(&normed.data, n);
        let d = self.proj_in.rows;
        let mut maps = None;
        let last = self.blocks.len().saturating_sub(1);
        for (bi, b) in self.blocks.iter().enumerate() {
            crate::stop::check()?;
            let mut a = h.clone();
            b.norm1.apply(&mut a, d);
            let (o, _) = b.attn1.forward(&a, n, None, None);
            nn::add(&mut h, &o);
            let mut a = h.clone();
            b.norm2.apply(&mut a, d);
            let (o, m) = b.attn2.forward(&a, n, Some((ctx, tokens)), keep.filter(|_| bi == last));
            if let Some(m) = m {
                maps = Some(CrossMaps { h: x.h, w: x.w, tokens, maps: m });
            }
            nn::add(&mut h, &o);
            let mut a = h.clone();
            b.norm3.apply(&mut a, d);
            let g = b.ff_in.forward(&a, n);
            let inner = b.ff_in.rows / 2;
            let mut mid = vec![0f32; n * inner];
            for t in 0..n {
                let row = &g[t * 2 * inner..(t + 1) * 2 * inner];
                for i in 0..inner {
                    let gate = row[inner + i];
                    mid[t * inner + i] = row[i] * 0.5 * gate * (1.0 + erf(gate / std::f32::consts::SQRT_2));
                }
            }
            nn::add(&mut h, &b.ff_out.forward(&mid, n));
        }
        let mut out = Map { c: x.c, h: x.h, w: x.w, data: self.proj_out.forward(&h, n) };
        out.add(x);
        Ok((out, maps))
    }
}

/// The VAE's mid-block attention: group norm, one head over all pixels, residual.
pub struct VaeAttention {
    pub norm: GroupNorm,
    pub attn: Attention,
}

impl VaeAttention {
    pub fn load(s: &dyn Source, p: &str, groups: usize, eps: f32) -> Result<VaeAttention> {
        let norm_name = if has(s, &format!("{p}.group_norm.weight")) { "group_norm" } else { "norm" };
        Ok(VaeAttention { norm: GroupNorm::load(s, &format!("{p}.{norm_name}"), groups, eps)?, attn: Attention::load(s, p, 1)? })
    }

    pub fn forward(&self, x: &Map) -> Map {
        let normed = self.norm.forward(x, false);
        let (o, _) = self.attn.forward(&normed.data, x.pixels(), None, None);
        let mut out = Map { c: x.c, h: x.h, w: x.w, data: o };
        out.add(x);
        out
    }
}
