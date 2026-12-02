//! The pieces vision transformers are made of, shared by the Qwen2.5-VL encoder (`vision`) and
//! the image classifiers and encoders (`vit`: ViT, DeiT, DINOv2, BEiT, timm `vit_*`).
//!
//! - patch embedding: a convolution whose stride equals its kernel, so one matrix product per
//!   patch (`PatchEmbed`);
//! - position tables resized to another patch grid the way torch's `interpolate` does it
//!   (bicubic with a = -0.75, its antialiased variant with Pillow's a = -0.5, and bilinear);
//! - the pre-norm transformer block with optional layer scale and a plain MLP or a gated
//!   (SwiGLU) feed-forward (`Block`, `Ffn`);
//! - attention with an optional additive bias per head (BEiT's relative positions).

use modeldive_core::{bail, Result, Source};

use crate::linear::Linear;
use crate::nn::{self, Keep, Mask};
use crate::ops::{Activation, Norm};

/// A patch embedding: `rows = hidden`, `cols = channels × patch × patch` (conv weight order).
pub struct PatchEmbed {
    pub proj: Linear,
    pub patch: usize,
    pub channels: usize,
}

impl PatchEmbed {
    pub fn load(source: &dyn Source, weight: &str, bias: &str, patch: usize) -> Result<PatchEmbed> {
        let proj = Linear::load(source, weight, Some(bias))?;
        if patch == 0 || proj.cols % (patch * patch) != 0 {
            bail!("{weight} does not fit {patch} × {patch} patches");
        }
        let channels = proj.cols / (patch * patch);
        Ok(PatchEmbed { proj, patch, channels })
    }

    /// Embed a `channels × height × width` tensor: (grid rows, grid columns, `grid × hidden`).
    /// Pixels beyond the last whole patch are dropped, as the convolution does.
    pub fn forward(&self, pixels: &[f32], height: usize, width: usize) -> Result<(usize, usize, Vec<f32>)> {
        let p = self.patch;
        let (gh, gw) = (height / p, width / p);
        if gh == 0 || gw == 0 || pixels.len() < self.channels * height * width {
            bail!("The picture ({width} × {height}) is smaller than one {p} × {p} patch or has the wrong number of channels");
        }
        let row = self.proj.cols;
        let mut patches = vec![0f32; gh * gw * row];
        for gy in 0..gh {
            for gx in 0..gw {
                let out = &mut patches[(gy * gw + gx) * row..(gy * gw + gx + 1) * row];
                let mut i = 0;
                for c in 0..self.channels {
                    for y in 0..p {
                        let start = c * height * width + (gy * p + y) * width + gx * p;
                        out[i..i + p].copy_from_slice(&pixels[start..start + p]);
                        i += p;
                    }
                }
            }
        }
        Ok((gh, gw, self.proj.forward(&patches, gh * gw)))
    }
}

/// How a position table is resized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resample {
    /// torch `interpolate(mode="bicubic", align_corners=False)`.
    Bicubic,
    /// The same with `antialias=True` (Pillow-style weights, a = -0.5).
    BicubicAntialias,
    /// torch `interpolate(mode="bilinear", align_corners=False)`.
    Bilinear,
}

/// Per output index along one axis: (input index, weight) pairs.
fn taps(input: usize, output: usize, how: Resample) -> Vec<Vec<(usize, f64)>> {
    let scale = input as f64 / output.max(1) as f64;
    let last = input.saturating_sub(1) as i64;
    match how {
        Resample::BicubicAntialias => crate::image::axis_weights_with(input, output, 2.0, |x| crate::image::cubic(x, -0.5)).into_iter().map(|(first, w)| w.into_iter().enumerate().map(|(k, v)| (first + k, v)).collect()).collect(),
        Resample::Bicubic => (0..output)
            .map(|i| {
                let src = scale * (i as f64 + 0.5) - 0.5;
                let base = src.floor();
                let t = src - base;
                (-1..=2).map(|k| (((base as i64) + k).clamp(0, last) as usize, crate::image::cubic(t - k as f64, -0.75))).collect()
            })
            .collect(),
        Resample::Bilinear => (0..output)
            .map(|i| {
                let src = (scale * (i as f64 + 0.5) - 0.5).max(0.0);
                let i0 = (src.floor() as i64).min(last);
                let i1 = (i0 + 1).min(last);
                let l = src - i0 as f64;
                vec![(i0 as usize, 1.0 - l), (i1 as usize, l)]
            })
            .collect(),
    }
}

/// Resize a `gh × gw` grid of `dim`-wide vectors to `nh × nw`, separably (rows, then columns).
pub fn resize_grid(grid: &[f32], gh: usize, gw: usize, dim: usize, nh: usize, nw: usize, how: Resample) -> Vec<f32> {
    if gh == nh && gw == nw {
        return grid.to_vec();
    }
    let (ty, tx) = (taps(gh, nh, how), taps(gw, nw, how));
    // Along x first (gh × nw), then y.
    let mut mid = vec![0f64; gh * nw * dim];
    for y in 0..gh {
        for (x, t) in tx.iter().enumerate() {
            let out = &mut mid[(y * nw + x) * dim..(y * nw + x + 1) * dim];
            for &(sx, w) in t {
                for (o, v) in out.iter_mut().zip(&grid[(y * gw + sx) * dim..(y * gw + sx + 1) * dim]) {
                    *o += w * *v as f64;
                }
            }
        }
    }
    let mut out = vec![0f32; nh * nw * dim];
    for (y, t) in ty.iter().enumerate() {
        for x in 0..nw {
            let o = &mut out[(y * nw + x) * dim..(y * nw + x + 1) * dim];
            for (d, ov) in o.iter_mut().enumerate() {
                *ov = t.iter().map(|&(sy, w)| w * mid[(sy * nw + x) * dim + d]).sum::<f64>() as f32;
            }
        }
    }
    out
}

/// The feed-forward half of a block.
pub enum Ffn {
    /// fc1 → activation → fc2.
    Mlp { fc1: Linear, fc2: Linear, act: Activation },
    /// down(act(gate(x)) × up(x)); `gate` and `up` may be one packed matrix (DINOv2's
    /// `weights_in`, first half gate) — then `up` is None.
    Glu { gate: Linear, up: Option<Linear>, down: Linear, act: Activation },
}

impl Ffn {
    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        match self {
            Ffn::Mlp { fc1, fc2, act } => {
                let mut mid = fc1.forward(x, n);
                mid.iter_mut().for_each(|v| *v = act.apply(*v));
                fc2.forward(&mid, n)
            }
            Ffn::Glu { gate, up, down, act } => {
                let g = gate.forward(x, n);
                let mid: Vec<f32> = match up {
                    Some(up) => g.iter().zip(up.forward(x, n)).map(|(a, b)| act.apply(*a) * b).collect(),
                    None => {
                        let half = gate.rows / 2;
                        (0..n).flat_map(|t| (0..half).map(move |i| (t, i))).map(|(t, i)| act.apply(g[t * gate.rows + i]) * g[t * gate.rows + half + i]).collect()
                    }
                };
                down.forward(&mid, n)
            }
        }
    }
}

/// One pre-norm transformer block: `h += ls1 · proj(attn(norm1(h)))`, `h += ls2 · ffn(norm2(h))`.
pub struct Block {
    pub norm1: Norm,
    /// Queries, keys and values side by side (`3 × hidden` outputs).
    pub qkv: Linear,
    pub proj: Linear,
    pub norm2: Norm,
    pub ffn: Ffn,
    pub ls1: Option<Vec<f32>>,
    pub ls2: Option<Vec<f32>>,
    /// Query and key normalisation over each head's slice (timm `qk_norm`).
    pub qk_norm: Option<(Norm, Norm)>,
}

/// Split a fused `n × 3d` projection into queries, keys and values.
pub fn split_qkv(qkv: &[f32], n: usize, d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
    for t in 0..n {
        let src = &qkv[t * 3 * d..(t + 1) * 3 * d];
        q[t * d..(t + 1) * d].copy_from_slice(&src[..d]);
        k[t * d..(t + 1) * d].copy_from_slice(&src[d..2 * d]);
        v[t * d..(t + 1) * d].copy_from_slice(&src[2 * d..]);
    }
    (q, k, v)
}

fn add_scaled(h: &mut [f32], y: &[f32], scale: Option<&[f32]>, d: usize) {
    match scale {
        Some(s) => {
            for (row, yr) in h.chunks_mut(d).zip(y.chunks(d)) {
                for ((a, b), g) in row.iter_mut().zip(yr).zip(s) {
                    *a += b * g;
                }
            }
        }
        None => nn::add(h, y),
    }
}

/// Load a fused projection from separate query / key / value matrices (missing biases are zero).
pub fn fuse_qkv(source: &dyn Source, names: [&str; 3], biases: [&str; 3]) -> Result<Linear> {
    let mut data = Vec::new();
    let mut bias = Vec::new();
    let mut rows = 0;
    let mut cols = 0;
    for (w, b) in names.iter().zip(biases) {
        let info = source.info(w)?;
        let (r, c) = info.matrix_shape();
        let (r, c) = (r as usize, c as usize);
        if cols != 0 && c != cols {
            bail!("{w} does not match the other attention projections");
        }
        cols = c;
        rows += r;
        data.extend(crate::linear::vector(source, w)?);
        match source.info(b) {
            Ok(_) => bias.extend(crate::linear::vector(source, b)?),
            Err(_) => bias.extend(std::iter::repeat_n(0f32, r)),
        }
    }
    if data.len() != rows * cols || bias.len() != rows {
        bail!("The attention projections have unexpected sizes");
    }
    Ok(Linear::from_f32(rows, cols, data).with_bias(Some(bias)))
}

/// What one block's attention reported.
pub struct Attended {
    /// heads × rows.len() × n: the attention rows of the listed queries.
    pub rows: Vec<f32>,
}

impl Block {
    /// The attention half's input projections: (queries, keys, values), each `n × hidden`.
    pub fn project(&self, h: &[f32], n: usize, d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut a = h.to_vec();
        self.norm1.apply(&mut a, d);
        let (mut q, mut k, v) = split_qkv(&self.qkv.forward(&a, n), n, d);
        if let Some((qn, kn)) = &self.qk_norm {
            let hd = qn.weight.as_ref().map_or(d, Vec::len).max(1);
            qn.apply(&mut q, hd);
            kn.apply(&mut k, hd);
        }
        (q, k, v)
    }

    /// Add the attention output (`mixed`, before the output projection) and then the
    /// feed-forward to the residual stream.
    pub fn finish(&self, h: &mut [f32], mixed: &[f32], n: usize, d: usize) {
        add_scaled(h, &self.proj.forward(mixed, n), self.ls1.as_deref(), d);
        let mut f = h.to_vec();
        self.norm2.apply(&mut f, d);
        add_scaled(h, &self.ffn.forward(&f, n), self.ls2.as_deref(), d);
    }

    /// A whole block with full attention (and an optional `heads × n × n` bias), keeping the
    /// attention rows of the queries in `keep_rows`.
    pub fn forward(&self, h: &mut [f32], n: usize, d: usize, heads: usize, bias: Option<&[f32]>, keep_rows: &[usize]) -> Attended {
        self.forward_masked(h, n, d, heads, bias, false, keep_rows)
    }

    /// As `forward`, optionally causal (a text tower: token `i` sees tokens `0..=i`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_masked(&self, h: &mut [f32], n: usize, d: usize, heads: usize, bias: Option<&[f32]>, causal: bool, keep_rows: &[usize]) -> Attended {
        let (q, k, v) = self.project(h, n, d);
        let hd = d / heads.max(1);
        let scale = (hd as f32).powf(-0.5);
        let mask = if causal { Mask::Causal { offset: 0 } } else { Mask::Full };
        let (mixed, rows) = match bias {
            None => nn::attention(&q, n, &k, &v, n, heads, hd, scale, mask, Keep::Rows(keep_rows)),
            Some(b) => attention_bias(&q, &k, &v, n, heads, hd, scale, b, keep_rows),
        };
        self.finish(h, &mixed, n, d);
        Attended { rows }
    }
}

/// Full attention with an additive bias per head (`heads × n × n`), one head at a time.
#[allow(clippy::too_many_arguments)]
pub fn attention_bias(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize, scale: f32, bias: &[f32], keep_rows: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let d = heads * hd;
    let mut out = vec![0f32; n * d];
    let mut kept = vec![0f32; heads * keep_rows.len() * n];
    let pick = |x: &[f32], h: usize| -> Vec<f32> { (0..n).flat_map(|t| x[t * d + h * hd..t * d + (h + 1) * hd].iter().copied()).collect() };
    for h in 0..heads {
        let (qh, kh, vh) = (pick(q, h), pick(k, h), pick(v, h));
        let mut s = nn::matmul_nt(&qh, n, hd, &kh, n);
        for i in 0..n {
            let row = &mut s[i * n..(i + 1) * n];
            let b = &bias[(h * n + i) * n..(h * n + i + 1) * n];
            let mut top = f32::NEG_INFINITY;
            for (x, bb) in row.iter_mut().zip(b) {
                *x = *x * scale + bb;
                top = top.max(*x);
            }
            let mut sum = 0f32;
            for x in row.iter_mut() {
                *x = (*x - top).exp();
                sum += *x;
            }
            row.iter_mut().for_each(|x| *x /= sum);
        }
        // values transposed (hd × n) so the product is s · vᵀᵀ.
        let vt: Vec<f32> = (0..hd).flat_map(|j| (0..n).map(move |t| (t, j))).map(|(t, j)| vh[t * hd + j]).collect();
        let o = nn::matmul_nt(&s, n, n, &vt, hd);
        for t in 0..n {
            out[t * d + h * hd..t * d + (h + 1) * hd].copy_from_slice(&o[t * hd..(t + 1) * hd]);
        }
        for (r, &qi) in keep_rows.iter().enumerate() {
            if qi < n {
                kept[(h * keep_rows.len() + r) * n..(h * keep_rows.len() + r + 1) * n].copy_from_slice(&s[qi * n..(qi + 1) * n]);
            }
        }
    }
    (out, kept)
}

/// Attention pooling (SigLIP's MAP head, timm `attn_pool`): one learned query attends over all
/// tokens, then a residual MLP: `x = attn(probe, h); x += mlp(norm(x))`.
pub struct MapHead {
    pub probe: Vec<f32>,
    pub q: Linear,
    /// Keys and values side by side (`2 × hidden` outputs).
    pub kv: Linear,
    pub out: Linear,
    pub norm: Norm,
    pub ffn: Ffn,
    pub heads: usize,
}

impl MapHead {
    /// The pooled vector and the probe's attention over the `n` tokens (heads averaged).
    pub fn forward(&self, h: &[f32], n: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
        let q = self.q.forward(&self.probe[..d], 1);
        let kv = self.kv.forward(h, n);
        let (mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d]);
        for t in 0..n {
            k[t * d..(t + 1) * d].copy_from_slice(&kv[t * 2 * d..t * 2 * d + d]);
            v[t * d..(t + 1) * d].copy_from_slice(&kv[t * 2 * d + d..(t + 1) * 2 * d]);
        }
        let heads = self.heads.max(1);
        let hd = d / heads;
        let (mixed, rows) = nn::attention(&q, 1, &k, &v, n, heads, hd, (hd as f32).powf(-0.5), Mask::Full, Keep::Rows(&[0]));
        let mut x = self.out.forward(&mixed, 1);
        let mut f = x.clone();
        self.norm.apply(&mut f, d);
        nn::add(&mut x, &self.ffn.forward(&f, 1));
        let mean: Vec<f32> = (0..n).map(|j| (0..heads).map(|hh| rows.get(hh * n + j).copied().unwrap_or(0.0)).sum::<f32>() / heads as f32).collect();
        (x, mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizing_a_grid_to_its_own_size_is_identity_and_constants_stay() {
        let g: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert_eq!(resize_grid(&g, 4, 4, 1, 4, 4, Resample::Bicubic), g);
        let c = vec![2.5f32; 9 * 3];
        for how in [Resample::Bicubic, Resample::BicubicAntialias, Resample::Bilinear] {
            let r = resize_grid(&c, 3, 3, 3, 5, 4, how);
            assert!(r.iter().all(|v| (v - 2.5).abs() < 1e-5), "{how:?}");
        }
    }
}
