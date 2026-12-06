//! Step-through for the token mixers and attention variants round one left out: LFM2's gated
//! short convolution, gated DeltaNet (Qwen3-Next / 3.5), Mamba-2, RWKV 4 / 5 / 6 / 7 time mix and
//! RWKV channel mix, DeepSeek's multi-head latent attention and Gemma-style shared keys and
//! values. Where `math::blocks` has the paper's form of a recurrence (short conv, DeltaNet,
//! Mamba-2 as the masked "attention" matrix of SSD, RWKV-4 WKV as a direct sum), the walk uses
//! it, in f64, so a match with the engine is a check of two independent writings of the maths.

use modeldive_core::{bail, Result};

use super::blocks;
use super::step::{matmul, norm, Weights};
use crate::linear::Linear;
use crate::model::{Attention, Block, DeltaNet, Latent, Model, ShortConv};
use crate::ops::{Rope, RopeStyle};
use crate::recur::{ChannelMix, Dense, Mamba2, Mixer, Rwkv4, Rwkv6, Rwkv7};

/// (id, title, LaTeX, width, every token's values).
pub type Full = (String, String, String, usize, Vec<f32>);

fn st(id: &str, title: &str, tex: &str, width: usize, v: Vec<f32>) -> Full {
    (id.into(), title.into(), tex.into(), width, v)
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sig(x)
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// The rotary frequencies used for a sequence of `t` positions.
pub fn inv_freq(rope: &Rope, t: usize) -> &[f64] {
    match &rope.long_inv_freq {
        Some((from, long)) if t > *from => long,
        _ => &rope.inv_freq,
    }
}

/// Rotate the first `rope.dims` values of one head at position `pos`; turns are recorded when asked.
pub fn rotate(rope: &Rope, inv: &[f64], s: &mut [f32], pos: usize, mut keep: Option<&mut Vec<super::step::Turn>>) {
    let half = rope.dims / 2;
    for (i, &f) in inv.iter().enumerate().take(half) {
        let ang = pos as f64 * f;
        let (sin, cos) = ((ang.sin() as f32) * rope.scaling, (ang.cos() as f32) * rope.scaling);
        let (ia, ib) = if rope.style == RopeStyle::Half { (i, i + half) } else { (2 * i, 2 * i + 1) };
        let (x0, x1) = (s[ia], s[ib]);
        s[ia] = x0 * cos - x1 * sin;
        s[ib] = x1 * cos + x0 * sin;
        if let Some(k) = keep.as_mut() {
            k.push(super::step::Turn { freq: f, angle: ang, before: (x0, x1), after: (s[ia], s[ib]) });
        }
    }
}

/// Latent attention's queries, keys and values (rotary part applied), DeepSeek-V2 eq. 9–17:
/// c^{KV} = W^{DKV} h (normed), [k^C; v] = W^{UKV} c^{KV}, k^R = RoPE(W^{KR} h) shared by heads,
/// q = W^{UQ} Norm(W^{DQ} h) (or W^Q h), q^R rotated, k = [k^C; k^R].
pub fn latent_qkv(a: &Attention, l: &Latent, x: &[f32], t: usize, token: usize, w: Weights, stages: &mut Vec<Full>, turns: &mut Vec<super::step::Turn>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nh, qk, vd, r) = (a.heads, l.nope + l.rope_dims, a.v_dim, l.rope_dims);
    let mut q = match (&l.q, &l.q_a) {
        (Some(q), _) => matmul(q, x, t, w),
        (None, None) => vec![0f32; t * nh * qk],
        (None, Some((qa, n, qb))) => {
            let mid = norm(n, &matmul(qa, x, t, w), qa.rows);
            stages.push(st("mla_cq", "Query latent", "c^Q = \\operatorname{Norm}(W^{DQ} x)", qa.rows, mid.clone()));
            matmul(qb, &mid, t, w)
        }
    };
    let comp = matmul(&l.kv_a, x, t, w);
    let width = l.rank + r;
    let mut c = Vec::with_capacity(t * l.rank);
    let mut kr = Vec::with_capacity(t * r);
    for ti in 0..t {
        c.extend_from_slice(&comp[ti * width..ti * width + l.rank]);
        kr.extend_from_slice(&comp[ti * width + l.rank..(ti + 1) * width]);
    }
    let c = norm(&l.kv_norm, &c, l.rank);
    stages.push(st("mla_ckv", "Compressed key-value latent", "c^{KV} = \\operatorname{Norm}(W^{DKV} x)", l.rank, c.clone()));
    let kv = matmul(&l.kv_b, &c, t, w);
    let rope = a.rope.as_ref().expect("latent attention has rotary positions");
    let inv = inv_freq(rope, t).to_vec();
    let mut k = vec![0f32; t * nh * qk];
    let mut v = vec![0f32; t * nh * vd];
    for ti in 0..t {
        let rot = &mut kr[ti * r..(ti + 1) * r];
        rotate(rope, &inv, rot, ti, None);
        for h in 0..nh {
            let qs = &mut q[(ti * nh + h) * qk..(ti * nh + h + 1) * qk];
            rotate(rope, &inv, &mut qs[l.nope..], ti, (ti == token && h == 0).then_some(&mut *turns));
            let src = &kv[(ti * nh + h) * (l.nope + vd)..(ti * nh + h + 1) * (l.nope + vd)];
            let kd = &mut k[(ti * nh + h) * qk..(ti * nh + h + 1) * qk];
            kd[..l.nope].copy_from_slice(&src[..l.nope]);
            kd[l.nope..].copy_from_slice(rot);
            v[(ti * nh + h) * vd..(ti * nh + h + 1) * vd].copy_from_slice(&src[l.nope..]);
        }
    }
    stages.push(st("mla_kr", "Shared rotary key", "k^R = R_m W^{KR} x", r, kr));
    (q, k, v)
}

/// A non-latent attention's keys and values after every per-layer step (V norm, clipping, K norm,
/// rotation) — what the layer caches, and what a layer that shares the cache reads.
pub fn own_kv(a: &Attention, x: &[f32], t: usize, w: Weights) -> (Vec<f32>, Vec<f32>) {
    let (nk, hd) = (a.kv_heads, a.head_dim);
    let mut k = matmul(&a.k, x, t, w);
    let mut v = if a.v_is_k { k.clone() } else { matmul(&a.v, x, t, w) };
    if let Some(e) = a.v_norm {
        let plain = crate::ops::Norm { kind: crate::ops::NormKind::Rms, weight: None, bias: None, offset: false, eps: e };
        v = norm(&plain, &v, hd);
    }
    if let Some(c) = a.clip {
        k.iter_mut().chain(v.iter_mut()).for_each(|x| *x = x.clamp(-c, c));
    }
    if let Some(kn) = &a.k_norm {
        k = norm(kn, &k, if a.qk_norm_per_head { hd } else { nk * hd });
    }
    if let Some(rope) = &a.rope {
        let inv = inv_freq(rope, t).to_vec();
        for ti in 0..t {
            for h in 0..nk {
                rotate(rope, &inv, &mut k[(ti * nk + h) * hd..(ti * nk + h + 1) * hd], ti, None);
            }
        }
    }
    (k, v)
}

/// The keys and values a shared-KV layer reads: layer `src`'s, rebuilt from that layer's input.
pub fn shared_kv(m: &Model, src: usize, states: Option<&[Vec<f32>]>, t: usize, w: Weights) -> Result<(Vec<f32>, Vec<f32>)> {
    let Some(h) = states.and_then(|s| s.get(src)) else { bail!("A shared-KV layer needs the input of layer {src} (walk it with the trace)") };
    let b = &m.blocks[src];
    let x = b.attn_norm.as_ref().map_or_else(|| h.clone(), |n| norm(n, h, m.hidden));
    Ok(own_kv(&b.attention, &x, t, w))
}

/// LFM2's gated short conv: (B, C, x̃) = W_in x, y = W_out (C ⊙ conv_w(B ⊙ x̃)).
fn short_conv(sc: &ShortConv, x: &[f32], t: usize, d: usize, w: Weights, out: &mut Vec<Full>) -> Vec<f32> {
    let bcx = matmul(&sc.in_proj, x, t, w);
    let bx: Vec<f64> = (0..t * d).map(|i| bcx[(i / d) * 3 * d + i % d] as f64 * bcx[(i / d) * 3 * d + 2 * d + i % d] as f64).collect();
    let conv = blocks::short_conv(&bx, t, d, &f64s(&sc.weight), sc.kernel);
    let gated: Vec<f64> = (0..t * d).map(|i| bcx[(i / d) * 3 * d + d + i % d] as f64 * (conv[i] + sc.bias.as_ref().map_or(0.0, |b| b[i % d] as f64))).collect();
    out.push(st("conv_bx", "Gated input B \u{2299} x", "B \\odot \\tilde x", d, f32s(&bx)));
    out.push(st("conv_y", "Causal convolution", "u_t = \\sum_k W_k (B\\odot\\tilde x)_{t-w+1+k}", d, f32s(&conv)));
    out.push(st("conv_gated", "Output gate C \u{2299} u", "C \\odot u", d, f32s(&gated)));
    matmul(&sc.out_proj, &f32s(&gated), t, w)
}

/// Gated DeltaNet: conv + SiLU on (q, k, v), L2-normed q and k, β = σ(b), α = e^{−e^{A}·softplus(a + dt)},
/// the delta-rule recurrence (`blocks::deltanet`), gated RMS norm with SiLU(z), out projection.
fn deltanet(dn: &DeltaNet, x: &[f32], t: usize, w: Weights, out: &mut Vec<Full>) -> Vec<f32> {
    let (nk, nv, dk, dv) = (dn.key_heads, dn.value_heads, dn.key_dim, dn.value_dim);
    let ratio = (nv / nk.max(1)).max(1);
    let (kd, vd) = (nk * dk, nv * dv);
    let cd = 2 * kd + vd;
    let mut mixed = vec![0f32; t * cd];
    let mut z = vec![0f32; t * vd];
    let mut b = vec![0f32; t * nv];
    let mut a = vec![0f32; t * nv];
    if let (Some(qkvz), Some(ba)) = (&dn.qkvz, &dn.ba) {
        // Qwen3-Next interleaves q, k, v, z per key head (and b, a per key head).
        let p = matmul(qkvz, x, t, w);
        let pb = matmul(ba, x, t, w);
        let group = 2 * dk + 2 * ratio * dv;
        for ti in 0..t {
            for g in 0..nk {
                let src = &p[ti * nk * group + g * group..ti * nk * group + (g + 1) * group];
                let m = &mut mixed[ti * cd..(ti + 1) * cd];
                m[g * dk..(g + 1) * dk].copy_from_slice(&src[..dk]);
                m[kd + g * dk..kd + (g + 1) * dk].copy_from_slice(&src[dk..2 * dk]);
                m[2 * kd + g * ratio * dv..2 * kd + (g + 1) * ratio * dv].copy_from_slice(&src[2 * dk..2 * dk + ratio * dv]);
                z[ti * vd + g * ratio * dv..ti * vd + (g + 1) * ratio * dv].copy_from_slice(&src[2 * dk + ratio * dv..]);
                let brow = &pb[ti * 2 * nv + g * 2 * ratio..ti * 2 * nv + (g + 1) * 2 * ratio];
                b[ti * nv + g * ratio..ti * nv + (g + 1) * ratio].copy_from_slice(&brow[..ratio]);
                a[ti * nv + g * ratio..ti * nv + (g + 1) * ratio].copy_from_slice(&brow[ratio..]);
            }
        }
    } else if let (Some(qkv), Some(zl), Some(bl), Some(al)) = (&dn.qkv, &dn.z, &dn.b, &dn.a) {
        mixed = matmul(qkv, x, t, w);
        z = matmul(zl, x, t, w);
        b = matmul(bl, x, t, w);
        a = matmul(al, x, t, w);
    }
    let conv: Vec<f64> = blocks::short_conv(&f64s(&mixed), t, cd, &f64s(&dn.conv), dn.kernel).into_iter().map(silu).collect();
    out.push(st("dn_conv", "Convolved q, k, v", "\\operatorname{SiLU}(\\operatorname{conv}(W_{qkv} x))", cd, f32s(&conv)));
    let l2 = |v: &[f64]| {
        let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|x| x * inv).collect::<Vec<f64>>()
    };
    let mut alpha_all = vec![0f32; t * nv];
    let mut beta_all = vec![0f32; t * nv];
    let mut core = vec![0f64; t * vd];
    for h in 0..nv {
        let g = h / ratio;
        let (mut qs, mut ks, mut vs, mut al, mut be) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for ti in 0..t {
            let row = &conv[ti * cd..(ti + 1) * cd];
            qs.extend(l2(&row[g * dk..(g + 1) * dk]).into_iter().map(|v| v / (dk as f64).sqrt()));
            ks.extend(l2(&row[kd + g * dk..kd + (g + 1) * dk]));
            vs.extend_from_slice(&row[2 * kd + h * dv..2 * kd + (h + 1) * dv]);
            let alpha = (-(dn.a_log[h] as f64).exp() * softplus(a[ti * nv + h] as f64 + dn.dt_bias[h] as f64)).exp();
            let beta = sig(b[ti * nv + h] as f64);
            alpha_all[ti * nv + h] = alpha as f32;
            beta_all[ti * nv + h] = beta as f32;
            al.push(alpha);
            be.push(beta);
        }
        let o = blocks::deltanet(&qs, &ks, &vs, &al, &be, dk, dv);
        for ti in 0..t {
            core[ti * vd + h * dv..ti * vd + (h + 1) * dv].copy_from_slice(&o[ti * dv..(ti + 1) * dv]);
        }
    }
    out.push(st("dn_alpha", "Decay \u{3b1} per head", "\\alpha_t = e^{-e^{A}\\,\\operatorname{softplus}(a_t + b_{dt})}", nv, alpha_all));
    out.push(st("dn_beta", "Write strength \u{3b2} per head", "\\beta_t = \\sigma(b_t)", nv, beta_all));
    out.push(st("dn_o", "Memory read S q", "o_t = S_t q_t / \\sqrt{d_k}", vd, f32s(&core)));
    let mut gated = vec![0f32; t * vd];
    for ti in 0..t {
        for h in 0..nv {
            let o = &core[ti * vd + h * dv..ti * vd + (h + 1) * dv];
            let inv = 1.0 / (o.iter().map(|v| v * v).sum::<f64>() / dv as f64 + dn.eps as f64).sqrt();
            for j in 0..dv {
                let zz = z[ti * vd + h * dv + j] as f64;
                gated[ti * vd + h * dv + j] = (o[j] * inv * dn.norm[j] as f64 * silu(zz)) as f32;
            }
        }
    }
    out.push(st("dn_gated", "Gated RMS norm", "\\operatorname{RMSNorm}(o)\\odot\\operatorname{SiLU}(z)", vd, gated.clone()));
    matmul(&dn.out_proj, &gated, t, w)
}

/// Mamba-2: conv + SiLU on (x, B, C), Δ = softplus(dt + b), a_t = e^{Δ A} per head; every channel
/// is y = (L ∘ C Bᵀ)(Δ x) + D x, the SSD "attention" form (`blocks::ssd_quadratic`), not the scan
/// the engine runs. Then y ⊙ SiLU(z), grouped RMS norm, out projection.
fn mamba2(mb: &Mamba2, x: &[f32], t: usize, w: Weights, out: &mut Vec<Full>) -> Vec<f32> {
    let (h, p, n, g) = (mb.heads, mb.head_dim, mb.state, mb.groups);
    let inner = h * p;
    let cd = inner + 2 * g * n;
    let width = inner + cd + h;
    let proj = matmul(&mb.in_proj, x, t, w);
    let raw: Vec<f64> = (0..t).flat_map(|ti| proj[ti * width + inner..ti * width + inner + cd].iter().map(|&v| v as f64)).collect();
    let conv: Vec<f64> = blocks::short_conv(&raw, t, cd, &f64s(&mb.conv), mb.kernel).into_iter().enumerate().map(|(i, v)| silu(v + mb.conv_bias.as_ref().map_or(0.0, |b| b[i % cd] as f64))).collect();
    out.push(st("ssd_xbc", "Convolved x, B, C", "\\operatorname{SiLU}(\\operatorname{conv}(x, B, C))", cd, f32s(&conv)));
    let per_group = (h / g.max(1)).max(1);
    let mut dts = vec![0f32; t * h];
    let mut y = vec![0f64; t * inner];
    for head in 0..h {
        let grp = (head / per_group).min(g - 1);
        let dt: Vec<f64> = (0..t).map(|ti| softplus(proj[ti * width + inner + cd + head] as f64 + mb.dt_bias[head] as f64).clamp(mb.dt_limit.0 as f64, mb.dt_limit.1 as f64)).collect();
        let a: Vec<f64> = dt.iter().map(|d| (d * mb.a[head] as f64).exp()).collect();
        let bb: Vec<f64> = (0..t).flat_map(|ti| (0..n).map(move |q| (ti, q))).map(|(ti, q)| dt[ti] * conv[ti * cd + inner + grp * n + q]).collect();
        let cc: Vec<f64> = (0..t).flat_map(|ti| (0..n).map(move |q| (ti, q))).map(|(ti, q)| conv[ti * cd + inner + g * n + grp * n + q]).collect();
        for ti in 0..t {
            dts[ti * h + head] = dt[ti] as f32;
        }
        for j in 0..p {
            let xs: Vec<f64> = (0..t).map(|ti| conv[ti * cd + head * p + j]).collect();
            let ys = blocks::ssd_quadratic(&a, &bb, &cc, &xs, n);
            for ti in 0..t {
                y[ti * inner + head * p + j] = ys[ti] + mb.d[head] as f64 * xs[ti];
            }
        }
    }
    out.push(st("ssd_dt", "Step size \u{394} per head", "\\Delta_t = \\operatorname{softplus}(dt_t + b)", h, dts));
    out.push(st("ssd_y", "SSD output y", "y = (L \\circ C B^\\top)(\\Delta x) + D x", inner, f32s(&y)));
    let gw = inner / mb.norm_groups.max(1);
    let mut gated = vec![0f32; t * inner];
    for ti in 0..t {
        let yz: Vec<f64> = (0..inner).map(|c| y[ti * inner + c] * silu(proj[ti * width + c] as f64)).collect();
        for (gi, chunk) in yz.chunks(gw.max(1)).enumerate() {
            let inv = 1.0 / (chunk.iter().map(|v| v * v).sum::<f64>() / gw as f64 + mb.eps as f64).sqrt();
            for (j, v) in chunk.iter().enumerate() {
                gated[ti * inner + gi * gw + j] = (v * inv * mb.norm[gi * gw + j] as f64) as f32;
            }
        }
    }
    out.push(st("ssd_gated", "Gated RMS norm", "\\operatorname{RMSNorm}(y \\odot \\operatorname{SiLU}(z))", inner, gated.clone()));
    matmul(&mb.out_proj, &gated, t, w)
}

/// The previous token's row for every position (zeros before the first): RWKV's token shift.
fn shift(x: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut s = vec![0f32; t * c];
    if t > 1 {
        s[c..].copy_from_slice(&x[..(t - 1) * c]);
    }
    s
}

/// x + (shift − x) ⊙ μ.
fn lerp(x: &[f32], sx: &[f32], mix: &[f32], c: usize) -> Vec<f32> {
    x.iter().zip(sx).enumerate().map(|(i, (a, b))| a + (b - a) * mix[i % c]).collect()
}

fn dense(d: &Dense, x: &[f32]) -> Vec<f32> {
    (0..d.cols).map(|o| (0..d.rows.min(x.len())).map(|i| x[i] as f64 * d.w[i * d.cols + o] as f64).sum::<f64>() as f32).collect()
}

/// RWKV-4: k, v, r from token-shifted inputs; wkv per channel as the direct sum
/// (`blocks::rwkv_wkv_direct`, no running max); σ(r) ⊙ wkv; output projection.
fn rwkv4(r4: &Rwkv4, x: &[f32], t: usize, w: Weights, out: &mut Vec<Full>) -> Vec<f32> {
    let c = r4.mix_k.len();
    let a = r4.key.rows;
    let sx = shift(x, t, c);
    let k = matmul(&r4.key, &lerp(x, &sx, &r4.mix_k, c), t, w);
    let v = matmul(&r4.value, &lerp(x, &sx, &r4.mix_v, c), t, w);
    let r = matmul(&r4.receptance, &lerp(x, &sx, &r4.mix_r, c), t, w);
    let mut wkv = vec![0f64; t * a];
    for ch in 0..a {
        let ks: Vec<f64> = (0..t).map(|ti| k[ti * a + ch] as f64).collect();
        let vs: Vec<f64> = (0..t).map(|ti| v[ti * a + ch] as f64).collect();
        for (ti, o) in blocks::rwkv_wkv_direct(&ks, &vs, -(r4.decay[ch] as f64), r4.first[ch] as f64).into_iter().enumerate() {
            wkv[ti * a + ch] = o;
        }
    }
    out.push(st("rwkv_k", "Keys from the shifted input", "k = W_k(\\mu_k x_t + (1-\\mu_k) x_{t-1})", a, k));
    out.push(st("rwkv_wkv", "WKV average", "wkv_t", a, f32s(&wkv)));
    let o: Vec<f32> = (0..t * a).map(|i| (sig(r[i] as f64) * wkv[i]) as f32).collect();
    out.push(st("rwkv_out", "Receptance-gated", "\\sigma(r)\\odot wkv", a, o.clone()));
    matmul(&r4.output, &o, t, w)
}

/// Group norm per head with weight and bias.
fn group_norm(o: &[f64], heads: usize, wgt: &[f32], bias: &[f32], eps: f32) -> Vec<f64> {
    let width = o.len() / heads.max(1);
    let mut y = vec![0f64; o.len()];
    for g in 0..heads {
        let ch = &o[g * width..(g + 1) * width];
        let mean = ch.iter().sum::<f64>() / width as f64;
        let var = ch.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / width as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for j in 0..width {
            y[g * width + j] = (ch[j] - mean) * inv * wgt[g * width + j] as f64 + bias[g * width + j] as f64;
        }
    }
    y
}

/// RWKV-5 / 6: o_t = r_tᵀ(diag(u) k_t v_tᵀ + Σ_{s<t} diag(Π_{s<τ<t} w_τ) k_s v_sᵀ), written as that
/// sum (not the engine's state update); group norm; ⊙ SiLU(g).
fn rwkv6(r6: &Rwkv6, x: &[f32], t: usize, w: Weights, out: &mut Vec<Full>) -> Vec<f32> {
    let c = r6.mix[0].len();
    let (h, n) = (r6.heads, c / r6.heads.max(1));
    let sx = shift(x, t, c);
    let (mut xw, mut xk, mut xv, mut xr, mut xg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    match &r6.maa {
        None => {
            xk = lerp(x, &sx, &r6.mix[0], c);
            xv = lerp(x, &sx, &r6.mix[1], c);
            xr = lerp(x, &sx, &r6.mix[2], c);
            xg = lerp(x, &sx, &r6.mix[3], c);
        }
        Some((w1, w2)) => {
            // Data-dependent token shift (RWKV-6 "ddlerp"): μ = μ₀ + W₂ tanh(W₁ (x + (x' − x) μ_x)).
            for ti in 0..t {
                let xt = &x[ti * c..(ti + 1) * c];
                let dx: Vec<f32> = sx[ti * c..(ti + 1) * c].iter().zip(xt).map(|(s, a)| s - a).collect();
                let xxx: Vec<f32> = (0..c).map(|j| xt[j] + dx[j] * r6.mix[0][j]).collect();
                let hid: Vec<f32> = dense(w1, &xxx).into_iter().map(f32::tanh).collect();
                let dm = w1.cols / 5;
                for (i, o) in [&mut xw, &mut xk, &mut xv, &mut xr, &mut xg].into_iter().enumerate() {
                    let mm = dense(&w2[i], &hid[i * dm..(i + 1) * dm]);
                    o.extend((0..c).map(|j| xt[j] + dx[j] * (r6.mix[i + 1][j] + mm[j])));
                }
            }
        }
    }
    let r = matmul(&r6.receptance, &xr, t, w);
    let k = matmul(&r6.key, &xk, t, w);
    let v = matmul(&r6.value, &xv, t, w);
    let gl = matmul(&r6.gate, &xg, t, w);
    let mut decay = vec![0f64; t * c];
    for ti in 0..t {
        match &r6.decay_mix {
            None => (0..c).for_each(|j| decay[ti * c + j] = r6.decay[j] as f64),
            Some((d1, d2)) => {
                let hid: Vec<f32> = dense(d1, &xw[ti * c..(ti + 1) * c]).into_iter().map(f32::tanh).collect();
                let dd = dense(d2, &hid);
                (0..c).for_each(|j| decay[ti * c + j] = (-((r6.decay[j] + dd[j]) as f64).exp()).exp());
            }
        }
    }
    out.push(st("rwkv_w", "Decay w per channel", "w_t = e^{-e^{d_t}}", c, f32s(&decay)));
    let mut o = vec![0f64; t * c];
    for ti in 0..t {
        for head in 0..h {
            for i in 0..n {
                let ci = head * n + i;
                let ri = r[ti * c + ci] as f64;
                for j in 0..n {
                    let vj = |s: usize| v[s * c + head * n + j] as f64;
                    let mut acc = r6.first[ci] as f64 * k[ti * c + ci] as f64 * vj(ti);
                    for s in 0..ti {
                        let keep: f64 = (s + 1..ti).map(|tau| decay[tau * c + ci]).product();
                        acc += keep * k[s * c + ci] as f64 * vj(s);
                    }
                    o[ti * c + head * n + j] += ri * acc;
                }
            }
        }
    }
    out.push(st("rwkv_wkv", "State read r\u{1d40}S", "r_t^\\top(\\operatorname{diag}(u) k_t v_t^\\top + S_{t-1})", c, f32s(&o)));
    let mut y = vec![0f32; t * c];
    for ti in 0..t {
        let gn = group_norm(&o[ti * c..(ti + 1) * c], h, &r6.ln_w, &r6.ln_b, r6.eps);
        for j in 0..c {
            y[ti * c + j] = (gn[j] * silu(gl[ti * c + j] as f64)) as f32;
        }
    }
    out.push(st("rwkv_out", "Group norm \u{2299} SiLU(g)", "\\operatorname{GN}(o)\\odot\\operatorname{SiLU}(g)", c, y.clone()));
    matmul(&r6.output, &y, t, w)
}

/// RWKV-7's value projection for layer 0 (every later layer mixes it in).
fn rwkv7_first_values(m: &Model, states: Option<&[Vec<f32>]>, t: usize, w: Weights) -> Result<Vec<f32>> {
    let Some(h0) = states.and_then(|s| s.first()) else { bail!("RWKV-7 layers after the first need layer 0's input (walk with the trace)") };
    let b = &m.blocks[0];
    let Some(Mixer::Rwkv7(r7)) = &b.recur else { bail!("Layer 0 is not an RWKV-7 time mix") };
    let x = b.attn_norm.as_ref().map_or_else(|| h0.clone(), |n| norm(n, h0, m.hidden));
    let c = r7.mix[0].len();
    Ok(matmul(&r7.value, &lerp(&x, &shift(&x, t, c), &r7.mix[3], c), t, w))
}

/// RWKV-7: the generalised delta rule S_t = S_{t−1}(diag(w_t) − κ̂_t (a_t ⊙ κ̂_t)ᵀ) + v_t k_tᵀ, read by
/// r_t, group norm, plus the bonus (r ⊙ k ⊙ ρ)·v, gated by g. Written in f64 from the paper.
fn rwkv7(r7: &Rwkv7, x: &[f32], t: usize, w: Weights, v_first: Option<&[f32]>, out: &mut Vec<Full>) -> Vec<f32> {
    let c = r7.mix[0].len();
    let (h, n) = (r7.heads, c / r7.heads.max(1));
    let sx = shift(x, t, c);
    let ins: Vec<Vec<f32>> = r7.mix.iter().map(|mm| lerp(x, &sx, mm, c)).collect();
    let r = matmul(&r7.receptance, &ins[0], t, w);
    let k0 = matmul(&r7.key, &ins[2], t, w);
    let v0 = matmul(&r7.value, &ins[3], t, w);
    let mut state = vec![0f64; h * n * n];
    let mut o_all = vec![0f32; t * c];
    let mut w_all = vec![0f32; t * c];
    let mut y = vec![0f32; t * c];
    for ti in 0..t {
        let row = |mm: &[f32]| mm[ti * c..(ti + 1) * c].to_vec();
        let wl = dense(&r7.w2, &dense(&r7.w1, &row(&ins[1])).into_iter().map(f32::tanh).collect::<Vec<_>>());
        let wd: Vec<f64> = (0..c).map(|j| (-0.606531 * sig((r7.w0[j] + wl[j]) as f64)).exp()).collect();
        let al = dense(&r7.a2, &dense(&r7.a1, &row(&ins[4])));
        let a: Vec<f64> = (0..c).map(|j| sig((r7.a0[j] + al[j]) as f64)).collect();
        let g = dense(&r7.g2, &dense(&r7.g1, &row(&ins[5])).into_iter().map(|v| sig(v as f64) as f32).collect::<Vec<_>>());
        let mut kk: Vec<f64> = (0..c).map(|j| k0[ti * c + j] as f64 * r7.k_k[j] as f64).collect();
        for hd in kk.chunks_mut(n) {
            let nn = hd.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            hd.iter_mut().for_each(|v| *v /= nn);
        }
        let k: Vec<f64> = (0..c).map(|j| k0[ti * c + j] as f64 * (1.0 + (a[j] - 1.0) * r7.k_a[j] as f64)).collect();
        let mut v: Vec<f64> = (0..c).map(|j| v0[ti * c + j] as f64).collect();
        if let (Some((v1, v2)), Some(vf)) = (&r7.v1, v_first.filter(|_| r7.layer > 0)) {
            let vm = dense(v2, &dense(v1, &row(&ins[3])));
            for j in 0..c {
                let mix = sig((r7.v0[j] + vm[j]) as f64);
                v[j] += (vf[ti * c + j] as f64 - v[j]) * mix;
            }
        }
        let mut o = vec![0f64; c];
        for head in 0..h {
            let b = head * n;
            let s = &mut state[head * n * n..(head + 1) * n * n];
            for i in 0..n {
                let srow = &mut s[i * n..(i + 1) * n];
                let sa: f64 = (0..n).map(|j| -srow[j] * kk[b + j]).sum();
                for j in 0..n {
                    srow[j] = srow[j] * wd[b + j] + sa * kk[b + j] * a[b + j] + v[b + i] * k[b + j];
                }
                o[b + i] = (0..n).map(|j| srow[j] * r[ti * c + b + j] as f64).sum();
            }
        }
        let gn = group_norm(&o, h, &r7.ln_w, &r7.ln_b, r7.eps);
        for head in 0..h {
            let b = head * n;
            let bonus: f64 = (0..n).map(|j| r[ti * c + b + j] as f64 * k[b + j] * r7.r_k[b + j] as f64).sum();
            for j in 0..n {
                y[ti * c + b + j] = ((gn[b + j] + bonus * v[b + j]) * g[b + j] as f64) as f32;
            }
        }
        for j in 0..c {
            o_all[ti * c + j] = o[j] as f32;
            w_all[ti * c + j] = wd[j] as f32;
        }
    }
    out.push(st("rwkv_w", "Decay w per channel", "w_t = e^{-e^{-0.5}\\sigma(w_0 + \\mathrm{lora}(x))}", c, w_all));
    out.push(st("rwkv_wkv", "State read S r", "S_t = S_{t-1}(\\operatorname{diag}(w_t) - \\hat\\kappa_t(a_t\\odot\\hat\\kappa_t)^\\top) + v_t k_t^\\top", c, o_all));
    out.push(st("rwkv_out", "Norm, bonus and gate", "(\\operatorname{GN}(S r) + (r\\odot k\\odot\\rho) v)\\odot g", c, y.clone()));
    matmul(&r7.output, &y, t, w)
}

/// The token mixer of an attention-free block (conv, DeltaNet, Mamba-2, RWKV), output projection included.
pub fn mixer(m: &Model, b: &Block, x: &[f32], t: usize, w: Weights, states: Option<&[Vec<f32>]>, out: &mut Vec<Full>) -> Result<Vec<f32>> {
    if let Some(sc) = &b.conv {
        return Ok(short_conv(sc, x, t, m.hidden, w, out));
    }
    if let Some(dn) = &b.delta {
        return Ok(deltanet(dn, x, t, w, out));
    }
    Ok(match &b.recur {
        Some(Mixer::Mamba2(mb)) => mamba2(mb, x, t, w, out),
        Some(Mixer::Rwkv4(r)) => rwkv4(r, x, t, w, out),
        Some(Mixer::Rwkv6(r)) => rwkv6(r, x, t, w, out),
        Some(Mixer::Rwkv7(r)) => {
            let vf = if r.layer > 0 && r.v1.is_some() { Some(rwkv7_first_values(m, states, t, w)?) } else { None };
            rwkv7(r, x, t, w, vf.as_deref(), out)
        }
        None => bail!("This block has no token mixer the step-through knows"),
    })
}

/// RWKV channel mix: k = ReLU(W_k x̃)², W_v k, gated by σ(W_r x̃) (v4–v6).
pub fn channel_mix(cm: &ChannelMix, x: &[f32], t: usize, w: Weights, out: &mut Vec<Full>) -> Vec<f32> {
    let c = cm.mix_k.len();
    let sx = shift(x, t, c);
    let k: Vec<f32> = matmul(&cm.key, &lerp(x, &sx, &cm.mix_k, c), t, w).into_iter().map(|v| v.max(0.0).powi(2)).collect();
    out.push(st("cm_k", "Squared ReLU keys", "k = \\operatorname{ReLU}(W_k \\tilde x)^2", cm.key.rows, k.clone()));
    let mut y = matmul(&cm.value, &k, t, w);
    if let (Some(rw), Some(mr)) = (&cm.receptance, &cm.mix_r) {
        let r = matmul(rw, &lerp(x, &sx, mr, c), t, w);
        for (o, rv) in y.iter_mut().zip(r) {
            *o = (*o as f64 * sig(rv as f64)) as f32;
        }
    }
    y
}

/// The first product of a block, for the matmul tile.
pub fn first_linear(b: &Block) -> &Linear {
    if let Some(mb) = &b.mamba {
        return &mb.in_proj;
    }
    if let Some(c) = &b.conv {
        return &c.in_proj;
    }
    if let Some(d) = &b.delta {
        if let Some(l) = d.qkvz.as_ref().or(d.qkv.as_ref()) {
            return l;
        }
    }
    match &b.recur {
        Some(Mixer::Mamba2(m)) => return &m.in_proj,
        Some(Mixer::Rwkv4(r)) => return &r.key,
        Some(Mixer::Rwkv6(r)) => return &r.key,
        Some(Mixer::Rwkv7(r)) => return &r.key,
        None => {}
    }
    match &b.attention.latent {
        Some(l) => l.q.as_ref().or(l.q_a.as_ref().map(|q| &q.0)).unwrap_or(&l.kv_a),
        None => &b.attention.q,
    }
}

/// Gemma 4's experts beside the dense MLP: y = N₁(dense) + N₂(Σₑ wₑ Eₑ(N₀ h')), routed on
/// r = (RMS(h') ⊙ s_r) / √d, p = softmax(W_r r), top-k renormalised and scaled per expert.
/// `h` is the residual stream after the attention add (what the router reads).
#[allow(clippy::too_many_arguments)]
pub fn gemma_experts(g: &crate::model::GemmaExperts, dense: &[f32], h: &[f32], t: usize, d: usize, token: usize, a: crate::ops::Activation, w: Weights, full: &mut Vec<Full>) -> (Vec<f32>, super::step::Routed) {
    let n = g.experts.len();
    let mut out = norm(&g.post_dense, dense, d);
    let plain = crate::ops::Norm { kind: crate::ops::NormKind::Rms, weight: None, bias: None, offset: false, eps: g.pre_norm.eps };
    let mut r = norm(&plain, h, d);
    let root = 1.0 / (d as f64).sqrt();
    for row in r.chunks_mut(d) {
        for (v, s) in row.iter_mut().zip(&g.router_scale) {
            *v = (*v as f64 * *s as f64 * root) as f32;
        }
    }
    let logits = matmul(&g.router, &r, t, w);
    let xin = norm(&g.pre_norm, h, d);
    full.push(st("gx_in", "Experts' input (own norm)", "\\tilde h = \\operatorname{RMS}_0(h')", d, xin.clone()));
    let mut ex = vec![0f32; t * d];
    let mut routed = super::step::Routed::default();
    for ti in 0..t {
        let l = &logits[ti * n..(ti + 1) * n];
        let m = l.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let p: Vec<f32> = e.iter().map(|v| (v / z) as f32).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&x, &y| p[y].partial_cmp(&p[x]).unwrap_or(std::cmp::Ordering::Equal));
        let chosen: Vec<usize> = order[..g.top_k.min(n)].to_vec();
        let sum: f32 = chosen.iter().map(|&c| p[c]).sum();
        let weights: Vec<f32> = chosen.iter().map(|&c| p[c] / sum * g.expert_scale[c]).collect();
        let xi = &xin[ti * d..(ti + 1) * d];
        for (&c, &wt) in chosen.iter().zip(&weights) {
            let (y, _) = super::step::expert(&g.experts[c], xi, 1, a, w);
            for k in 0..d {
                ex[ti * d + k] += wt * y[k];
            }
        }
        if ti == token {
            routed = super::step::Routed { probs: p, chosen, weights, top_k: g.top_k };
        }
    }
    full.push(st("gx_sum", "Experts' weighted sum", "\\textstyle\\sum_e w_e E_e(\\tilde h)", d, ex.clone()));
    let ex = norm(&g.post_experts, &ex, d);
    for (o, v) in out.iter_mut().zip(&ex) {
        *o += v;
    }
    full.push(st("gx_mix", "Dense + experts", "N_1(y_{dense}) + N_2(y_{experts})", d, out.clone()));
    (out, routed)
}

/// Gemma 4's per-layer input for layer `li`: the token's slice of the packed table and of the
/// projected embedding, z = (P e·d^{-1/2} normed + E[id]·√w)/√2; then h += N(W_p (φ(W_g h) ⊙ z)).
/// Returns the write added to the residual stream.
#[allow(clippy::too_many_arguments)]
pub fn per_layer_input(m: &Model, pl: &crate::model::PerLayerInput, li: usize, h: &[f32], embedded: &[f32], ids: &[u32], t: usize, w: Weights, full: &mut Vec<Full>) -> Result<Vec<f32>> {
    let Some(tab) = &m.per_layer else { bail!("No per-layer tables") };
    let (d, layers, pw) = (m.hidden, m.blocks.len(), tab.width);
    if ids.len() != t {
        bail!("Per-layer inputs need one id per token");
    }
    let ctx = matmul(&tab.projection, embedded, t, w);
    let scale = 1.0 / (d as f64).sqrt();
    let ctx: Vec<f32> = ctx.iter().map(|&v| (v as f64 * scale) as f32).collect();
    let ctx = norm(&tab.norm, &ctx, pw);
    let mut z = vec![0f32; t * pw];
    let mut table = vec![0f32; layers * pw];
    let id_scale = (pw as f64).sqrt();
    for (i, &id) in ids.iter().enumerate() {
        tab.embed.row((id as usize).min(tab.embed.rows - 1), &mut table);
        for k in 0..pw {
            let at = li * pw + k;
            z[i * pw + k] = ((ctx[i * layers * pw + at] as f64 + table[at] as f64 * id_scale) * std::f64::consts::FRAC_1_SQRT_2) as f32;
        }
    }
    full.push(st("ple_z", "Per-layer input", "z_\\ell = (\\operatorname{RMS}(P e/\\sqrt d) + \\sqrt{w}\\,E_\\ell[\\text{id}])/\\sqrt2", pw, z.clone()));
    let gate = matmul(&pl.gate, h, t, w);
    let gw = pl.gate.rows;
    let mixed: Vec<f32> = gate.iter().enumerate().map(|(i, &g)| super::step::act(m.activation, g) * z[(i / gw) * pw + i % gw]).collect();
    full.push(st("ple_gate", "Gated per-layer input", "\\phi(W_g h)\\odot z_\\ell", gw, mixed.clone()));
    let back = norm(&pl.norm, &matmul(&pl.projection, &mixed, t, w), d);
    full.push(st("ple_out", "Per-layer write", "N(W_p(\\phi(W_g h)\\odot z_\\ell))", d, back.clone()));
    Ok(back)
}
