//! Normalising flows, both directions with exact log-likelihoods: Glow in rosinality's
//! `glow-pytorch` layout (ActNorm, invertible 1×1 convolutions plain or LU-decomposed, affine or
//! additive coupling, multi-scale squeeze / split with learned Gaussian priors) and tabular
//! RealNVP (alternating binary masks, scale and translation MLPs).
//!
//! Everything is read from the tensor names; nothing in the file is run.

use modeldive_core::{bail, Error, Result, Source};

use crate::gen_nn::{conv1x1, conv2d, inverse, matmul, sigmoid, squeeze, unsqueeze, Chw};

const LN_2PI: f64 = 1.837_877_066_409_345_3;

#[derive(Debug, Clone)]
struct ZeroConv {
    w: Vec<f32>,
    b: Vec<f32>,
    scale: Vec<f32>,
    cout: usize,
}

impl ZeroConv {
    fn forward(&self, x: &Chw) -> Chw {
        // Pad with ones, 3×3 conv without padding, × exp(3·scale).
        let mut p = Chw::new(x.c, x.h + 2, x.w + 2, vec![1.0; x.c * (x.h + 2) * (x.w + 2)]);
        for c in 0..x.c {
            for y in 0..x.h {
                let dst = (c * p.h + y + 1) * p.w + 1;
                p.data[dst..dst + x.w].copy_from_slice(&x.data[(c * x.h + y) * x.w..][..x.w]);
            }
        }
        let mut o = conv2d(&p, &self.w, self.cout, 3, 1, [0; 4], Some(&self.b));
        let hw = o.h * o.w;
        for c in 0..self.cout {
            let f = (self.scale[c] * 3.0).exp();
            o.data[c * hw..(c + 1) * hw].iter_mut().for_each(|v| *v *= f);
        }
        o
    }
}

#[derive(Debug, Clone)]
struct GlowStep {
    loc: Vec<f32>,
    scale: Vec<f32>,
    /// The 1×1 convolution matrix (f64), its inverse and log|det|.
    w: Vec<f64>,
    w_inv: Vec<f64>,
    w_logdet: f64,
    c1: (Vec<f32>, Vec<f32>, usize),
    c2: (Vec<f32>, Vec<f32>, usize),
    zero: ZeroConv,
    affine: bool,
}

impl GlowStep {
    fn coupling_net(&self, a: &Chw) -> Chw {
        let mut h = conv2d(a, &self.c1.0, self.c1.2, 3, 1, [1; 4], Some(&self.c1.1));
        h.data.iter_mut().for_each(|v| *v = v.max(0.0));
        let mut h = conv2d(&h, &self.c2.0, self.c2.2, 1, 1, [0; 4], Some(&self.c2.1));
        h.data.iter_mut().for_each(|v| *v = v.max(0.0));
        self.zero.forward(&h)
    }

    /// Data → noise; returns (output, log-det of actnorm + 1×1 conv + coupling).
    fn forward(&self, x: &Chw) -> (Chw, f64) {
        let hw = (x.h * x.w) as f64;
        let mut y = x.clone();
        let mut ld = 0.0;
        let n = x.h * x.w;
        for c in 0..x.c {
            for v in &mut y.data[c * n..(c + 1) * n] {
                *v = self.scale[c] * (*v + self.loc[c]);
            }
            ld += hw * (self.scale[c].abs() as f64).ln();
        }
        let y = conv1x1(&y, &self.w);
        ld += hw * self.w_logdet;
        let (a, b) = y.split(y.c / 2);
        let net = self.coupling_net(&a);
        let ob = if self.affine {
            let (log_s, t) = net.split(net.c / 2);
            let mut ob = b.clone();
            for i in 0..ob.data.len() {
                let s = sigmoid(log_s.data[i] + 2.0);
                ob.data[i] = (b.data[i] + t.data[i]) * s;
                ld += (s as f64).ln();
            }
            ob
        } else {
            let mut ob = b.clone();
            ob.data.iter_mut().zip(&net.data).for_each(|(v, t)| *v += t);
            ob
        };
        (a.cat(&ob), ld)
    }

    fn reverse(&self, y: &Chw) -> Chw {
        let (a, b) = y.split(y.c / 2);
        let net = self.coupling_net(&a);
        let ib = if self.affine {
            let (log_s, t) = net.split(net.c / 2);
            let mut ib = b.clone();
            for i in 0..ib.data.len() {
                ib.data[i] = b.data[i] / sigmoid(log_s.data[i] + 2.0) - t.data[i];
            }
            ib
        } else {
            let mut ib = b.clone();
            ib.data.iter_mut().zip(&net.data).for_each(|(v, t)| *v -= t);
            ib
        };
        let mut x = conv1x1(&a.cat(&ib), &self.w_inv);
        let n = x.h * x.w;
        for c in 0..x.c {
            for v in &mut x.data[c * n..(c + 1) * n] {
                *v = *v / self.scale[c] - self.loc[c];
            }
        }
        x
    }
}

#[derive(Debug, Clone)]
struct GlowBlock {
    flows: Vec<GlowStep>,
    split: bool,
    prior: ZeroConv,
}

/// A Glow model (rosinality's layout).
#[derive(Debug, Clone)]
pub struct Glow {
    blocks: Vec<GlowBlock>,
    pub in_channel: usize,
    pub n_flow: usize,
    pub lu: bool,
    pub affine: bool,
    pub params: usize,
}

/// One step's record, for looking inside: name, log-det and the activation after it.
#[derive(Debug, Clone)]
pub struct FlowStage {
    pub name: String,
    pub logdet: f64,
    pub map: Chw,
}

/// The result of encoding: per-block latents, log p(z), Σ log-det, and the trace.
#[derive(Debug, Clone)]
pub struct Encoded {
    pub z: Vec<Chw>,
    pub log_p: f64,
    pub logdet: f64,
    pub stages: Vec<FlowStage>,
}

fn gauss_log_p(x: &[f32], mean: &[f32], log_sd: &[f32]) -> f64 {
    let mut s = 0.0;
    for i in 0..x.len() {
        let (m, l) = (mean[i] as f64, log_sd[i] as f64);
        let d = x[i] as f64 - m;
        s += -0.5 * LN_2PI - l - 0.5 * d * d / (2.0 * l).exp();
    }
    s
}

impl Glow {
    pub fn n_block(&self) -> usize {
        self.blocks.len()
    }

    /// Data (C × H × W, values in [−0.5, 0.5]) → latents.
    pub fn encode(&self, x: &Chw) -> Encoded {
        let mut out = x.clone();
        let (mut log_p, mut logdet) = (0.0, 0.0);
        let mut z = Vec::new();
        let mut stages = Vec::new();
        for (bi, b) in self.blocks.iter().enumerate() {
            out = squeeze(&out);
            for (fi, f) in b.flows.iter().enumerate() {
                let (o, d) = f.forward(&out);
                out = o;
                logdet += d;
                stages.push(FlowStage { name: format!("blocks.{bi}.flows.{fi}"), logdet: d, map: out.clone() });
            }
            if b.split {
                let (keep, znew) = out.split(out.c / 2);
                let pr = b.prior.forward(&keep);
                let (mean, lsd) = pr.split(pr.c / 2);
                log_p += gauss_log_p(&znew.data, &mean.data, &lsd.data);
                z.push(znew);
                out = keep;
            } else {
                let pr = b.prior.forward(&Chw::zeros(out.c, out.h, out.w));
                let (mean, lsd) = pr.split(pr.c / 2);
                log_p += gauss_log_p(&out.data, &mean.data, &lsd.data);
                z.push(out.clone());
            }
        }
        Encoded { z, log_p, logdet, stages }
    }

    /// Latents → data. `reconstruct`: the latents are the exact `z` of `encode`; else they are
    /// standard-normal ε scaled by the learned priors (sampling; `temperature` multiplies ε).
    pub fn decode(&self, zs: &[Chw], reconstruct: bool, temperature: f32, trace: Option<&mut Vec<FlowStage>>) -> Chw {
        let mut trace = trace;
        let nb = self.blocks.len();
        let mut input: Option<Chw> = None;
        for (i, b) in self.blocks.iter().rev().enumerate() {
            let eps = &zs[nb - 1 - i];
            let mut x = if reconstruct {
                match (&input, b.split) {
                    (Some(inp), true) => inp.cat(eps),
                    _ => eps.clone(),
                }
            } else {
                let sample = |pr: Chw, e: &Chw| {
                    let (mean, lsd) = pr.split(pr.c / 2);
                    let mut z = e.clone();
                    for k in 0..z.data.len() {
                        z.data[k] = mean.data[k] + lsd.data[k].exp() * e.data[k] * temperature;
                    }
                    z
                };
                match (&input, b.split) {
                    (Some(inp), true) => {
                        let z = sample(b.prior.forward(inp), eps);
                        inp.cat(&z)
                    }
                    _ => sample(b.prior.forward(&Chw::zeros(eps.c, eps.h, eps.w)), eps),
                }
            };
            for (fi, f) in b.flows.iter().enumerate().rev() {
                x = f.reverse(&x);
                if let Some(t) = trace.as_deref_mut() {
                    t.push(FlowStage { name: format!("blocks.{}.flows.{fi}", nb - 1 - i), logdet: 0.0, map: x.clone() });
                }
            }
            input = Some(unsqueeze(&x));
        }
        input.unwrap_or_else(|| Chw::zeros(0, 0, 0))
    }

    /// The latent shapes for a picture of `h × w` (per block).
    pub fn latent_shapes(&self, h: usize, w: usize) -> Vec<(usize, usize, usize)> {
        let (mut c, mut h, mut w) = (self.in_channel, h, w);
        let mut out = Vec::new();
        for b in &self.blocks {
            c *= 4;
            h /= 2;
            w /= 2;
            if b.split {
                out.push((c / 2, h, w));
                c /= 2;
            } else {
                out.push((c, h, w));
            }
        }
        out
    }
}

/// Bits per dimension of an 8-bit picture from a continuous log-density of x ∈ [−0.5, 0.5]
/// (Glow's `log(n_bins)·n_pixel` discretisation term).
pub fn bits_per_dim(log_px: f64, dims: usize, bits: u32) -> f64 {
    let n = dims as f64;
    (-log_px + (f64::from(1u32 << bits)).ln() * n) / (std::f64::consts::LN_2 * n)
}

pub fn glow_prefix(src: &dyn Source) -> Option<String> {
    for p in ["", "module.", "model."] {
        if src.tensors().iter().any(|t| t.name == format!("{p}blocks.0.flows.0.actnorm.loc")) {
            return Some(p.into());
        }
    }
    None
}

pub fn open_glow(src: &dyn Source) -> Result<Glow> {
    let pre = glow_prefix(src).ok_or_else(|| Error::new("not a Glow model (no blocks.0.flows.0.actnorm.loc)"))?;
    let shape = |n: &str| src.tensors().iter().find(|t| t.name == format!("{pre}{n}")).map(|t| t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>());
    let read = |n: &str| -> Result<Vec<f32>> { Ok(src.read(&format!("{pre}{n}"))?.data) };
    let zero = |p: &str| -> Result<ZeroConv> {
        let s = shape(&format!("{p}.conv.weight")).ok_or_else(|| Error::new(format!("no {p}.conv.weight")))?;
        Ok(ZeroConv { w: read(&format!("{p}.conv.weight"))?, b: read(&format!("{p}.conv.bias"))?, scale: read(&format!("{p}.scale"))?, cout: s[0] })
    };
    let mut blocks = Vec::new();
    let (mut lu_all, mut affine_all) = (true, true);
    let mut bi = 0;
    while shape(&format!("blocks.{bi}.flows.0.actnorm.loc")).is_some() {
        let mut flows = Vec::new();
        let mut fi = 0;
        while shape(&format!("blocks.{bi}.flows.{fi}.actnorm.loc")).is_some() {
            let p = format!("blocks.{bi}.flows.{fi}");
            let c = shape(&format!("{p}.actnorm.loc")).unwrap()[1];
            let (w, lu) = if shape(&format!("{p}.invconv.w_p")).is_some() {
                let f = |n: &str| -> Result<Vec<f64>> { Ok(read(&format!("{p}.invconv.{n}"))?.iter().map(|&v| v as f64).collect()) };
                let (wp, wl, ws, wu, um, lm, sign) = (f("w_p")?, f("w_l")?, f("w_s")?, f("w_u")?, f("u_mask")?, f("l_mask")?, f("s_sign")?);
                let mut l = vec![0f64; c * c];
                let mut u = vec![0f64; c * c];
                for i in 0..c {
                    for j in 0..c {
                        l[i * c + j] = wl[i * c + j] * lm[i * c + j] + if i == j { 1.0 } else { 0.0 };
                        u[i * c + j] = wu[i * c + j] * um[i * c + j] + if i == j { sign[i] * ws[i].exp() } else { 0.0 };
                    }
                }
                (matmul(&wp, &matmul(&l, &u, c), c), Some(ws.iter().sum::<f64>()))
            } else {
                let w: Vec<f64> = read(&format!("{p}.invconv.weight"))?.iter().map(|&v| v as f64).collect();
                (w, None)
            };
            lu_all &= lu.is_some();
            let (w_inv, ld) = inverse(&w, c);
            let net = |i: usize| -> Result<(Vec<f32>, Vec<f32>, usize)> {
                let s = shape(&format!("{p}.coupling.net.{i}.weight")).ok_or_else(|| Error::new(format!("no {p}.coupling.net.{i}.weight")))?;
                Ok((read(&format!("{p}.coupling.net.{i}.weight"))?, read(&format!("{p}.coupling.net.{i}.bias"))?, s[0]))
            };
            let zc = zero(&format!("{p}.coupling.net.4"))?;
            let affine = zc.cout == c;
            affine_all &= affine;
            flows.push(GlowStep { loc: read(&format!("{p}.actnorm.loc"))?, scale: read(&format!("{p}.actnorm.scale"))?, w, w_inv, w_logdet: lu.unwrap_or(ld), c1: net(0)?, c2: net(2)?, zero: zc, affine });
            fi += 1;
        }
        let prior = zero(&format!("blocks.{bi}.prior"))?;
        let c4 = flows[0].loc.len();
        // A split block's prior maps 2C → 4C (C·4 = squeezed channels); the last maps 4C → 8C.
        let split = prior.cout == c4;
        blocks.push(GlowBlock { flows, split, prior });
        bi += 1;
    }
    if blocks.is_empty() {
        bail!("no Glow blocks");
    }
    let in_channel = blocks[0].flows[0].loc.len() / 4;
    let params = src.tensors().iter().filter(|t| !t.name.contains("mask") && !t.name.contains("eye") && !t.name.contains("w_p") && !t.name.contains("s_sign") && !t.name.contains("initialized")).map(|t| t.shape.iter().product::<u64>() as usize).sum();
    let n_flow = blocks[0].flows.len();
    Ok(Glow { blocks, in_channel, n_flow, lu: lu_all, affine: affine_all, params })
}

// ---------------------------------------------------------------------------------------------
// Tabular RealNVP

#[derive(Debug, Clone)]
struct Mlp {
    layers: Vec<(Vec<f32>, Vec<f32>, usize)>,
    tanh_out: bool,
    slope: f32,
}

impl Mlp {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut h = x.to_vec();
        let n = self.layers.len();
        for (i, (w, b, out)) in self.layers.iter().enumerate() {
            h = crate::gen_nn::matvec(w, Some(b), &h, *out);
            if i + 1 < n {
                h.iter_mut().for_each(|v| *v = crate::gen_nn::leaky(*v, self.slope));
            } else if self.tanh_out {
                h.iter_mut().for_each(|v| *v = v.tanh());
            }
        }
        h
    }
}

/// A tabular RealNVP: `mask[i]` keeps some coordinates, the others are scaled and shifted.
#[derive(Debug, Clone)]
pub struct RealNvp {
    mask: Vec<Vec<f32>>,
    s: Vec<Mlp>,
    t: Vec<Mlp>,
    pub dim: usize,
    pub params: usize,
}

impl RealNvp {
    pub fn layers(&self) -> usize {
        self.mask.len()
    }

    /// Noise → data, recording each coupling's output.
    pub fn sample(&self, z: &[f32], trace: Option<&mut Vec<Vec<f32>>>) -> Vec<f32> {
        let mut trace = trace;
        let mut x = z.to_vec();
        for i in 0..self.mask.len() {
            let m = &self.mask[i];
            let x_: Vec<f32> = x.iter().zip(m).map(|(a, b)| a * b).collect();
            let s = self.s[i].forward(&x_);
            let t = self.t[i].forward(&x_);
            x = (0..self.dim).map(|k| x_[k] + (1.0 - m[k]) * (x[k] * (s[k] * (1.0 - m[k])).exp() + t[k] * (1.0 - m[k]))).collect();
            if let Some(tr) = trace.as_deref_mut() {
                tr.push(x.clone());
            }
        }
        x
    }

    /// Data → noise: (z, Σ log-det, per-layer log-dets in the order applied, per-layer outputs).
    pub fn encode(&self, x: &[f32]) -> (Vec<f32>, f64, Vec<f64>, Vec<Vec<f32>>) {
        let mut z = x.to_vec();
        let mut total = 0.0;
        let mut dets = Vec::new();
        let mut outs = Vec::new();
        for i in (0..self.mask.len()).rev() {
            let m = &self.mask[i];
            let z_: Vec<f32> = z.iter().zip(m).map(|(a, b)| a * b).collect();
            let s: Vec<f32> = self.s[i].forward(&z_).iter().zip(m).map(|(v, b)| v * (1.0 - b)).collect();
            let t: Vec<f32> = self.t[i].forward(&z_).iter().zip(m).map(|(v, b)| v * (1.0 - b)).collect();
            z = (0..self.dim).map(|k| (1.0 - m[k]) * (z[k] - t[k]) * (-s[k]).exp() + z_[k]).collect();
            let d: f64 = -s.iter().map(|&v| v as f64).sum::<f64>();
            total += d;
            dets.push(d);
            outs.push(z.clone());
        }
        (z, total, dets, outs)
    }

    /// Exact log p(x) under a standard-normal prior.
    pub fn log_prob(&self, x: &[f32]) -> f64 {
        let (z, ld, _, _) = self.encode(x);
        -0.5 * z.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() - 0.5 * z.len() as f64 * LN_2PI + ld
    }
}

pub fn is_realnvp(src: &dyn Source) -> bool {
    let has = |n: &str| src.tensors().iter().any(|t| t.name == n);
    has("mask") && has("s.0.0.weight") && has("t.0.0.weight")
}

pub fn open_realnvp(src: &dyn Source) -> Result<RealNvp> {
    let shape = |n: &str| src.tensors().iter().find(|t| t.name == n).map(|t| t.shape.iter().map(|&d| d as usize).collect::<Vec<_>>());
    let read = |n: &str| -> Result<Vec<f32>> { Ok(src.read(n)?.data) };
    let ms = shape("mask").ok_or_else(|| Error::new("no mask"))?;
    let (n, dim) = (ms[0], ms[1]);
    let m = read("mask")?;
    let mask: Vec<Vec<f32>> = (0..n).map(|i| m[i * dim..(i + 1) * dim].to_vec()).collect();
    let mlp = |p: &str, tanh: bool| -> Result<Mlp> {
        let mut layers = Vec::new();
        for j in 0..16 {
            let wn = format!("{p}.{j}.weight");
            if let Some(s) = shape(&wn) {
                layers.push((read(&wn)?, read(&format!("{p}.{j}.bias"))?, s[0]));
            }
        }
        Ok(Mlp { layers, tanh_out: tanh, slope: 0.01 })
    };
    let mut s = Vec::new();
    let mut t = Vec::new();
    for i in 0..n {
        s.push(mlp(&format!("s.{i}"), true)?);
        t.push(mlp(&format!("t.{i}"), false)?);
    }
    let params = src.tensors().iter().filter(|t| t.name != "mask").map(|t| t.shape.iter().product::<u64>() as usize).sum();
    Ok(RealNvp { mask, s, t, dim, params })
}

// ---------------------------------------------------------------------------------------------
// One step at a time, for looking inside.

/// One RealNVP coupling in the sampling direction: `y = x·eˢ + t`, with s and t zero where the
/// mask keeps the value.
#[derive(Debug, Clone)]
pub struct Coupling {
    pub mask: Vec<f32>,
    pub s: Vec<f32>,
    pub t: Vec<f32>,
    pub y: Vec<f32>,
}

impl RealNvp {
    /// Coupling `i` applied to `x` (the same arithmetic as `sample`).
    pub fn coupling(&self, i: usize, x: &[f32]) -> Option<Coupling> {
        let mask = self.mask.get(i)?.clone();
        let kept: Vec<f32> = x.iter().zip(&mask).map(|(a, b)| a * b).collect();
        let free = |v: Vec<f32>| -> Vec<f32> { v.iter().zip(&mask).map(|(v, m)| v * (1.0 - m)).collect() };
        let (s, t) = (free(self.s[i].forward(&kept)), free(self.t[i].forward(&kept)));
        let y = (0..self.dim).map(|k| kept[k] + (1.0 - mask[k]) * (x[k] * s[k].exp() + t[k])).collect();
        Some(Coupling { mask, s, t, y })
    }
}

/// The parts of one Glow step from data to noise.
#[derive(Debug, Clone)]
pub struct StepParts {
    pub loc: Vec<f32>,
    pub scale: Vec<f32>,
    /// The 1×1 convolution's matrix.
    pub w: Vec<f32>,
    pub normed: Chw,
    pub mixed: Chw,
    /// The coupling's stretch (1 for additive couplings) and shift for the second half.
    pub s: Vec<f32>,
    pub t: Vec<f32>,
    pub out: Vec<f32>,
}

impl Glow {
    /// Undo the `k`-th step of `decode`'s trace: `x` is the map that step made.
    pub fn undo(&self, k: usize, x: &Chw) -> Option<StepParts> {
        let mut at = k;
        for b in self.blocks.iter().rev() {
            if at >= b.flows.len() {
                at -= b.flows.len();
                continue;
            }
            let f = &b.flows[b.flows.len() - 1 - at];
            let n = x.h * x.w;
            let mut normed = x.clone();
            for c in 0..x.c {
                for v in &mut normed.data[c * n..(c + 1) * n] {
                    *v = f.scale[c] * (*v + f.loc[c]);
                }
            }
            let mixed = conv1x1(&normed, &f.w);
            let (a, bb) = mixed.split(mixed.c / 2);
            let net = f.coupling_net(&a);
            let (s, t) = if f.affine {
                let (ls, t) = net.split(net.c / 2);
                (ls.data.iter().map(|v| sigmoid(v + 2.0)).collect(), t.data)
            } else {
                (vec![1.0; bb.data.len()], net.data)
            };
            let mut out = a.data.clone();
            out.extend(bb.data.iter().zip(&s).zip(&t).map(|((b, s), t)| (b + t) * s));
            return Some(StepParts { loc: f.loc.clone(), scale: f.scale.clone(), w: f.w.iter().map(|v| *v as f32).collect(), normed, mixed, s, t, out });
        }
        None
    }
}
