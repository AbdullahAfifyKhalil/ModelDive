//! Full-layer walks for models that are not decoder LLMs: a ViT encoder layer, a wav2vec 2.0
//! encoder layer, a ResNet layer, a Stable Diffusion UNet ResnetBlock2D and an SD3 (MMDiT)
//! joint block with adaLN-Zero. Each is written from its equations with plain loops (weights read
//! a row at a time with `Linear::row`; the ResNet walk reads the convolution and the batch norm
//! from the file separately rather than the engine's folded form) and compared with the engine's
//! own module on the same input; the tests also compare with torch / diffusers.

use modeldive_core::{bail, Result, Source};

use super::step::{matmul, norm, Stage, Weights};
use crate::linear::Linear;
use crate::ops::Activation;
use crate::sd_dit::Dit;
use crate::sd_nn::Map;
use crate::sd_unet::Resnet;
use crate::vit::Vit;

/// A walked layer: stages for the chosen token / pixel, every token's output, and the check.
#[derive(Debug, Clone)]
pub struct LayerWalk {
    pub kind: &'static str,
    pub layer: usize,
    pub token: usize,
    pub stages: Vec<Stage>,
    /// Every token's (pixel's) output, as the engine lays it out.
    pub out: Vec<f32>,
    /// Relative error of the output against the engine's.
    pub rel_err: f32,
    /// heads × tokens: the chosen query's attention (empty for convolutions).
    pub probs: Vec<f32>,
}

impl LayerWalk {
    pub fn stage(&self, id: &str) -> Option<&Stage> {
        self.stages.iter().find(|s| s.id == id)
    }
}

pub fn rel(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let n: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let d: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (n.sqrt() / d.sqrt().max(1e-30)) as f32
}

struct Stages {
    token: usize,
    list: Vec<Stage>,
}

impl Stages {
    fn push(&mut self, id: &str, title: &str, tex: &str, width: usize, all: &[f32]) {
        let row = all.get(self.token * width..(self.token + 1) * width).map(<[f32]>::to_vec).unwrap_or_default();
        self.list.push(Stage { id: id.into(), title: title.into(), tex: tex.into(), width, row, engine_err: None });
    }
}

/// Full (bidirectional) multi-head attention written out: softmax(q kᵀ · s) v per head. Returns
/// (heads' outputs n × h·hd, the chosen query's probabilities heads × n).
fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize, scale: f64, token: usize) -> (Vec<f32>, Vec<f32>) {
    attend_biased(q, k, v, n, heads, hd, scale, token, &|_, _, _| 0.0)
}

/// As `attend`, with an additive score bias(head, query, key) (BEiT, WavLM).
#[allow(clippy::too_many_arguments)]
fn attend_biased(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize, scale: f64, token: usize, bias: &dyn Fn(usize, usize, usize) -> f64) -> (Vec<f32>, Vec<f32>) {
    let d = heads * hd;
    let mut out = vec![0f32; n * d];
    let mut probs = vec![0f32; heads * n];
    for h in 0..heads {
        for i in 0..n {
            let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|c| q[i * d + h * hd + c] as f64 * k[j * d + h * hd + c] as f64).sum::<f64>() * scale + bias(h, i, j)).collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for c in 0..hd {
                out[i * d + h * hd + c] = ((0..n).map(|j| e[j] / z * v[j * d + h * hd + c] as f64).sum::<f64>()) as f32;
            }
            if i == token {
                for j in 0..n {
                    probs[h * n + j] = (e[j] / z) as f32;
                }
            }
        }
    }
    (out, probs)
}

fn add(h: &mut [f32], y: &[f32], scale: Option<&[f32]>, d: usize) {
    for (i, (a, b)) in h.iter_mut().zip(y).enumerate() {
        *a += b * scale.map_or(1.0, |s| s[i % d]);
    }
}

fn act(a: Activation, v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x = a.apply(*x));
}

/// The tokens a ViT feeds its first layer: class / distillation tokens, position-embedded
/// patches (the table resized to the grid), registers, the optional pre-norm.
pub fn vit_tokens(vit: &Vit, pixels: &[f32], height: usize, width: usize) -> Result<(usize, Vec<f32>)> {
    if vit.backbone.is_some() {
        bail!("A hierarchical backbone has no token sequence");
    }
    let d = vit.hidden;
    let (gh, gw, patches) = vit.embed.forward(pixels, height, width)?;
    let mut h = Vec::new();
    let front: Vec<&Vec<f32>> = vit.class_token.iter().chain(vit.dist_token.iter()).collect();
    for t in &front {
        h.extend_from_slice(&t[..d]);
    }
    let mut patch_h = patches;
    if let Some(pos) = &vit.pos {
        let pos_tokens = front.len().min(vit.pos_prefix);
        for (i, v) in h[..pos_tokens * d].iter_mut().enumerate() {
            *v += pos[i];
        }
        let (oh, ow) = vit.grid;
        let table = crate::vit_core::resize_grid(&pos[vit.pos_prefix * d..(vit.pos_prefix + oh * ow) * d], oh, ow, d, gh, gw, vit.resample);
        add(&mut patch_h, &table, None, d);
    }
    h.extend_from_slice(&vit.reg_tokens[..vit.registers * d]);
    h.extend_from_slice(&patch_h);
    if let Some(pre) = &vit.pre_norm {
        h = norm(pre, &h, d);
    }
    Ok((vit.prefix + gh * gw, h))
}

/// One ViT encoder layer: h' = h + γ₁ W_O MHA(LN₁ h), h'' = h' + γ₂ FFN(LN₂ h').
pub fn vit_layer(vit: &Vit, layer: usize, h_in: &[f32], n: usize, token: usize) -> Result<LayerWalk> {
    let Some(b) = vit.blocks.get(layer) else { bail!("Layer {layer} is outside the encoder") };
    let (d, heads) = (vit.hidden, vit.heads);
    // BEiT: a learned bias per head and relative offset (Δy, Δx), plus three entries for the
    // class token (cls→patch, patch→cls, cls→cls), read from the table directly.
    let table = if vit.rel_tables.is_empty() { None } else { Some(if vit.shared_rel { &vit.rel_tables[0] } else { &vit.rel_tables[layer.min(vit.rel_tables.len() - 1)] }) };
    let (gh, gw) = vit.grid;
    if table.is_some() && (vit.prefix != 1 || n != gh * gw + 1) {
        bail!("The relative-bias walk needs the trained {gh} × {gw} grid and one class token");
    }
    let rel_bias = |h: usize, i: usize, j: usize| -> f64 {
        let Some(t) = table else { return 0.0 };
        let sub = (2 * gh - 1) * (2 * gw - 1);
        let idx = match (i, j) {
            (0, 0) => sub + 2,
            (0, _) => sub,
            (_, 0) => sub + 1,
            _ => {
                let (yi, xi, yj, xj) = ((i - 1) / gw, (i - 1) % gw, (j - 1) / gw, (j - 1) % gw);
                (yi + gh - 1 - yj) * (2 * gw - 1) + (xi + gw - 1 - xj)
            }
        };
        t[idx * heads + h] as f64
    };
    let hd = d / heads.max(1);
    let token = token.min(n - 1);
    let mut st = Stages { token, list: Vec::new() };
    st.push("input", "Tokens in", "h", d, h_in);
    let x = norm(&b.norm1, h_in, d);
    st.push("norm1", "Layer norm", "\\operatorname{LN}_1(h)", d, &x);
    let qkv = matmul(&b.qkv, &x, n, Weights::Stored);
    let (mut q, mut k, v) = crate::vit_core::split_qkv(&qkv, n, d);
    if let Some((qn, kn)) = &b.qk_norm {
        let w = qn.weight.as_ref().map_or(d, Vec::len).max(1);
        q = norm(qn, &q, w);
        k = norm(kn, &k, w);
    }
    st.push("q", "Queries", "q = W_Q x + b_Q", d, &q);
    if table.is_some() {
        let row: Vec<f32> = (0..heads * n).map(|x| rel_bias(x / n, token, x % n) as f32).collect();
        st.list.push(Stage { id: "rel_bias".into(), title: "Relative position bias".into(), tex: "B_{ij} = T[\\Delta y_{ij}, \\Delta x_{ij}]".into(), width: n, row, engine_err: None });
    }
    let (o, probs) = attend_biased(&q, &k, &v, n, heads, hd, (hd as f64).powf(-0.5), token, &rel_bias);
    st.push("heads", "Heads' outputs", if table.is_some() { "o = \\operatorname{softmax}(q k^\\top/\\sqrt{d_h} + B) v" } else { "o = \\operatorname{softmax}(q k^\\top/\\sqrt{d_h}) v" }, d, &o);
    let a = matmul(&b.proj, &o, n, Weights::Stored);
    st.push("attn_out", "Attention's write", "W_O o", d, &a);
    let mut h = h_in.to_vec();
    add(&mut h, &a, b.ls1.as_deref(), d);
    st.push("resid1", "After the first residual add", "h' = h + \\gamma_1 W_O o", d, &h);
    let f = norm(&b.norm2, &h, d);
    let y = match &b.ffn {
        crate::vit_core::Ffn::Mlp { fc1, fc2, act: a } => {
            let mut mid = matmul(fc1, &f, n, Weights::Stored);
            act(*a, &mut mid);
            st.push("ff_inner", "Hidden units", "\\phi(W_1 x)", fc1.rows, &mid);
            matmul(fc2, &mid, n, Weights::Stored)
        }
        crate::vit_core::Ffn::Glu { gate, up, down, act: a } => {
            let g = matmul(gate, &f, n, Weights::Stored);
            let mid: Vec<f32> = match up {
                Some(u) => g.iter().zip(matmul(u, &f, n, Weights::Stored)).map(|(x, y)| a.apply(*x) * y).collect(),
                None => {
                    let half = gate.rows / 2;
                    (0..n).flat_map(|t| (0..half).map(move |i| (t, i))).map(|(t, i)| a.apply(g[t * gate.rows + i]) * g[t * gate.rows + half + i]).collect()
                }
            };
            st.push("ff_inner", "Gated hidden units", "\\phi(W_g x)\\odot W_u x", mid.len() / n, &mid);
            matmul(down, &mid, n, Weights::Stored)
        }
    };
    st.push("ff_out", "Feed-forward's write", "\\operatorname{FFN}(\\operatorname{LN}_2 h')", d, &y);
    add(&mut h, &y, b.ls2.as_deref(), d);
    st.push("output", "Tokens out", "h'' = h' + \\gamma_2 \\operatorname{FFN}", d, &h);
    // The engine's block on the same tokens.
    let mut eng = h_in.to_vec();
    let eb = table.map(|t| vit.relative_bias(t, gh, gw));
    let att = b.forward(&mut eng, n, d, heads, eb.as_deref(), &[token]);
    let rel_err = rel(&h, &eng);
    let perr = probs.iter().zip(&att.rows).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    for s in st.list.iter_mut() {
        match s.id.as_str() {
            "output" => s.engine_err = Some(h.iter().zip(&eng).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)),
            "heads" => s.engine_err = Some(perr),
            _ => {}
        }
    }
    Ok(LayerWalk { kind: "vit", layer, token, stages: st.list, out: h, rel_err, probs })
}

/// One wav2vec 2.0 / HuBERT encoder layer (post-norm: h' = LN(h + MHA(h)), h'' = LN(h' + FFN(h'));
/// "stable" pre-norm models add the norms' outputs instead). Checked against the engine's next
/// hidden state.
pub fn speech_layer(sp: &crate::speech::Speech, layer: usize, h_in: &[f32], engine_out: &[f32], n: usize, token: usize) -> Result<LayerWalk> {
    let Some(l) = sp.layers.get(layer) else { bail!("Layer {layer} is outside the encoder") };
    let (d, heads, hd) = (sp.hidden, sp.heads, sp.head_dim);
    let token = token.min(n - 1);
    let mut st = Stages { token, list: Vec::new() };
    st.push("input", "Frames in", "h", d, h_in);
    let xa = if sp.stable { norm(&l.attn_norm, h_in, d) } else { h_in.to_vec() };
    let q = matmul(&l.q, &xa, n, Weights::Stored);
    let k = matmul(&l.k, &xa, n, Weights::Stored);
    let v = matmul(&l.v, &xa, n, Weights::Stored);
    st.push("q", "Queries", "q = W_Q h + b_Q", heads * hd, &q);
    // WavLM (Chen et al. 2022): a bucketed relative bias B[h, bucket(j − i)], scaled per head and
    // query by a gate read from that head's slice of the input: g = a(b·c_h − 1) + 2,
    // a = σ(Σ u₀..₃), b = σ(Σ u₄..₇), u = W_g x_h + b_g.
    let gated = match (&l.gate, &sp.rel) {
        (Some(g), Some((table, buckets, max_d))) => {
            let mut factor = vec![0f64; heads * n];
            for h in 0..heads {
                let xs: Vec<f32> = (0..n).flat_map(|t| xa[t * heads * hd + h * hd..t * heads * hd + (h + 1) * hd].to_vec()).collect();
                let u = matmul(&g.linear, &xs, n, Weights::Stored);
                let c = g.constant.get(h).copied().unwrap_or(1.0) as f64;
                for i in 0..n {
                    let s4 = |k0: usize| (k0..k0 + 4).map(|k| u[i * 8 + k] as f64).sum::<f64>();
                    let (a, b) = (1.0 / (1.0 + (-s4(0)).exp()), 1.0 / (1.0 + (-s4(4)).exp()));
                    factor[h * n + i] = a * (b * c - 1.0) + 2.0;
                }
            }
            Some((table, *buckets, *max_d, factor))
        }
        (Some(_), None) => bail!("A gated layer without the relative position table"),
        _ => None,
    };
    let bias = |h: usize, i: usize, j: usize| -> f64 {
        let Some((table, buckets, max_d, factor)) = &gated else { return 0.0 };
        factor[h * n + i] * table[wavlm_bucket(j as i64 - i as i64, *buckets, *max_d) * heads + h] as f64
    };
    if let Some((_, _, _, factor)) = &gated {
        let row: Vec<f32> = (0..heads).map(|h| factor[h * n + token] as f32).collect();
        st.list.push(Stage { id: "rel_gate".into(), title: "Gate on the relative bias".into(), tex: "g = a(b\\,c_h - 1) + 2".into(), width: heads, row, engine_err: None });
        let row: Vec<f32> = (0..heads * n).map(|x| bias(x / n, token, x % n) as f32).collect();
        st.list.push(Stage { id: "rel_bias".into(), title: "Gated relative position bias".into(), tex: "g\\,B[\\operatorname{bucket}(j-i)]".into(), width: n, row, engine_err: None });
    }
    let (o, probs) = attend_biased(&q, &k, &v, n, heads, hd, 1.0 / (hd as f64).sqrt(), token, &bias);
    st.push("heads", "Heads' outputs", if gated.is_some() { "o = \\operatorname{softmax}(q k^\\top/\\sqrt{d_h} + g B) v" } else { "o = \\operatorname{softmax}(q k^\\top/\\sqrt{d_h}) v" }, heads * hd, &o);
    let a = matmul(&l.o, &o, n, Weights::Stored);
    st.push("attn_out", "Attention's write", "W_O o", d, &a);
    let mut h = h_in.to_vec();
    add(&mut h, &a, None, d);
    if !sp.stable {
        h = norm(&l.attn_norm, &h, d);
    }
    st.push("resid1", "After the attention residual (and norm)", "h' = \\operatorname{LN}(h + W_O o)", d, &h);
    let xf = if sp.stable { norm(&l.ffn_norm, &h, d) } else { h.clone() };
    let mut mid = matmul(&l.up, &xf, n, Weights::Stored);
    act(sp.act, &mut mid);
    st.push("ff_inner", "Hidden units", "\\operatorname{GELU}(W_1 h')", l.up.rows, &mid);
    let y = matmul(&l.down, &mid, n, Weights::Stored);
    st.push("ff_out", "Feed-forward's write", "W_2 \\operatorname{GELU}(W_1 h')", d, &y);
    add(&mut h, &y, None, d);
    if !sp.stable {
        h = norm(&l.ffn_norm, &h, d);
    }
    st.push("output", "Frames out", "h'' = \\operatorname{LN}(h' + \\operatorname{FFN}(h'))", d, &h);
    let rel_err = rel(&h, engine_out);
    if let Some(s) = st.list.last_mut() {
        s.engine_err = Some(h.iter().zip(engine_out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
    }
    Ok(LayerWalk { kind: "speech", layer, token, stages: st.list, out: h, rel_err, probs })
}

/// WavLM's relative position bucket (T5-style, bidirectional): half the buckets per sign, exact
/// below a quarter, log-spaced up to `max_distance` beyond.
fn wavlm_bucket(rel: i64, buckets: usize, max_distance: usize) -> usize {
    let half = buckets / 2;
    let base = if rel > 0 { half } else { 0 };
    let r = rel.unsigned_abs() as usize;
    let exact = half / 2;
    if r < exact {
        return base + r;
    }
    let large = exact + ((r as f64 / exact as f64).ln() / (max_distance as f64 / exact as f64).ln() * (half - exact) as f64) as usize;
    base + large.min(half - 1)
}

/// A 2-D convolution on a pixel-major map, written out (zero padding k/2, PyTorch weight order
/// cout × cin × k × k), with an optional bias.
fn conv2d(x: &Map, w: &[f32], b: Option<&[f32]>, cout: usize, k: usize, stride: usize) -> Map {
    let pad = k / 2;
    let (oh, ow) = ((x.h + 2 * pad - k) / stride + 1, (x.w + 2 * pad - k) / stride + 1);
    let mut y = Map::new(cout, oh, ow);
    for oy in 0..oh {
        for ox in 0..ow {
            for o in 0..cout {
                let mut acc = b.map_or(0.0, |b| b[o] as f64);
                for ci in 0..x.c {
                    for ky in 0..k {
                        let iy = (oy * stride + ky) as isize - pad as isize;
                        if iy < 0 || iy >= x.h as isize {
                            continue;
                        }
                        for kx in 0..k {
                            let ix = (ox * stride + kx) as isize - pad as isize;
                            if ix < 0 || ix >= x.w as isize {
                                continue;
                            }
                            acc += w[((o * x.c + ci) * k + ky) * k + kx] as f64 * x.data[(iy as usize * x.w + ix as usize) * x.c + ci] as f64;
                        }
                    }
                }
                y.data[(oy * ow + ox) * cout + o] = acc as f32;
            }
        }
    }
    y
}

fn conv_weights(l: &Linear) -> Vec<f32> {
    let mut w = vec![0f32; l.rows * l.cols];
    for r in 0..l.rows {
        l.row(r, &mut w[r * l.cols..(r + 1) * l.cols]);
    }
    w
}

/// Convolution then batch norm with running statistics, read from the file as stored:
/// y = γ (W ∗ x − μ)/√(σ² + ε) + β.
fn conv_bn(s: &dyn Source, conv: &str, bn: &str, x: &Map, stride: usize) -> Result<Map> {
    let info = s.info(&format!("{conv}.weight"))?;
    let shape: Vec<usize> = info.shape.iter().map(|&v| v as usize).collect();
    let [cout, _, k, _] = shape[..] else { bail!("{conv}: not a 2-D convolution") };
    let w = crate::linear::vector(s, &format!("{conv}.weight"))?;
    let v = |n: &str| crate::linear::vector(s, &format!("{bn}.{n}"));
    let (g, b, mu, var) = (v("weight")?, v("bias")?, v("running_mean")?, v("running_var")?);
    let mut y = conv2d(x, &w, None, cout, k, stride);
    for px in y.data.chunks_mut(cout) {
        for (o, val) in px.iter_mut().enumerate() {
            *val = ((*val as f64 - mu[o] as f64) / (var[o] as f64 + 1e-5).sqrt() * g[o] as f64 + b[o] as f64) as f32;
        }
    }
    Ok(y)
}

/// The first layer of a transformers ResNet (stage 0, layer 0): convolutions with batch norm and
/// ReLU, the shortcut, ReLU after the sum. `x` is the stem's output. The engine reports each
/// layer's per-pixel norms, which the walk's output must reproduce (`engine_norms`).
pub fn resnet_layer(s: &dyn Source, config: &modeldive_core::Json, x: &Map, engine_norms: &[f32], pixel: usize) -> Result<(LayerWalk, Map)> {
    let p = if crate::sd_nn::has(s, "resnet.embedder.embedder.convolution.weight") { "resnet." } else { "" };
    let base = format!("{p}encoder.stages.0.layers.0.");
    let first_down = config.get("downsample_in_first_stage").and_then(modeldive_core::Json::as_bool).unwrap_or(false);
    let in_bottleneck = config.get("downsample_in_bottleneck").and_then(modeldive_core::Json::as_bool).unwrap_or(false);
    let stride = if first_down { 2 } else { 1 };
    let nconv = (0..).take_while(|k| crate::sd_nn::has(s, &format!("{base}layer.{k}.convolution.weight"))).count();
    if nconv == 0 {
        bail!("No ResNet layer at {base}");
    }
    let mut st = Stages { token: pixel.min(x.pixels() - 1), list: Vec::new() };
    st.push("input", "Feature map in (one pixel)", "x", x.c, &x.data);
    let mut y = x.clone();
    for k in 0..nconv {
        let sh = match (nconv, k) {
            (3, 0) if in_bottleneck => stride,
            (3, 1) if !in_bottleneck => stride,
            (2, 0) => stride,
            _ => 1,
        };
        y = conv_bn(s, &format!("{base}layer.{k}.convolution"), &format!("{base}layer.{k}.normalization"), &y, sh)?;
        let id = format!("conv{k}");
        if k + 1 < nconv {
            y.data.iter_mut().for_each(|v| *v = v.max(0.0));
            st.push(&id, ["Conv 1, batch norm, ReLU", "Conv 2, batch norm, ReLU", "Conv 3, batch norm, ReLU"][k.min(2)], "\\operatorname{ReLU}(\\operatorname{BN}(W * x))", y.c, &y.data);
        } else {
            st.push(&id, ["Conv 1, batch norm", "Conv 2, batch norm", "Conv 3, batch norm"][k.min(2)], "\\operatorname{BN}(W * x)", y.c, &y.data);
        }
    }
    let short = if crate::sd_nn::has(s, &format!("{base}shortcut.convolution.weight")) { conv_bn(s, &format!("{base}shortcut.convolution"), &format!("{base}shortcut.normalization"), x, stride)? } else { x.clone() };
    if short.data.len() != y.data.len() {
        bail!("The shortcut does not match the branch");
    }
    add(&mut y.data, &short.data, None, y.c);
    y.data.iter_mut().for_each(|v| *v = v.max(0.0));
    st.push("output", "Feature map out", "\\operatorname{ReLU}(F(x) + S(x))", y.c, &y.data);
    let norms: Vec<f32> = y.data.chunks(y.c).map(|r| r.iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
    let rel_err = rel(&norms, engine_norms);
    if let Some(s) = st.list.last_mut() {
        s.engine_err = Some(norms.iter().zip(engine_norms).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
    }
    Ok((LayerWalk { kind: "cnn", layer: 0, token: st.token, stages: st.list, out: y.data.clone(), rel_err, probs: Vec::new() }, y))
}

/// Group norm written out (two-pass statistics in f64), then SiLU.
fn group_norm_silu(g: &crate::sd_nn::GroupNorm, x: &Map) -> Map {
    let (c, n) = (x.c, x.pixels());
    let cg = c / g.groups;
    let mut y = x.clone();
    for gi in 0..g.groups {
        let vals = (0..n).flat_map(|p| (gi * cg..(gi + 1) * cg).map(move |ch| (p, ch)));
        let count = (n * cg) as f64;
        let mean = vals.clone().map(|(p, ch)| x.data[p * c + ch] as f64).sum::<f64>() / count;
        let var = vals.clone().map(|(p, ch)| (x.data[p * c + ch] as f64 - mean).powi(2)).sum::<f64>() / count;
        let inv = 1.0 / (var + g.eps as f64).sqrt();
        for (p, ch) in vals {
            let v = (x.data[p * c + ch] as f64 - mean) * inv * g.weight[ch] as f64 + g.bias[ch] as f64;
            y.data[p * c + ch] = (v / (1.0 + (-v).exp())) as f32;
        }
    }
    y
}

/// A UNet ResnetBlock2D (DDPM / SD): h = conv₁(SiLU(GN₁ x)) + W_t SiLU(t_emb), h = conv₂(SiLU(GN₂ h)),
/// out = h + shortcut(x). `temb` is the raw time embedding (SiLU applied here, as diffusers does).
pub fn unet_resnet(r: &Resnet, x: &Map, temb: &[f32], pixel: usize) -> Result<LayerWalk> {
    let mut st = Stages { token: pixel.min(x.pixels() - 1), list: Vec::new() };
    st.push("input", "Feature map in (one pixel)", "x", x.c, &x.data);
    let a = group_norm_silu(&r.norm1, x);
    st.push("gn1", "Group norm 1, SiLU", "\\operatorname{SiLU}(\\operatorname{GN}_1 x)", a.c, &a.data);
    let conv = |cv: &crate::sd_nn::Conv, m: &Map| conv2d(m, &conv_weights(&cv.w), cv.w.bias.as_deref(), cv.cout, cv.k, cv.stride);
    let mut h = conv(&r.conv1, &a);
    let e: Vec<f32> = temb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    if let Some(t) = &r.temb {
        let add_t = matmul(t, &e, 1, Weights::Stored);
        st.list.push(Stage { id: "temb".into(), title: "Time embedding added".into(), tex: "W_t \\operatorname{SiLU}(t_{emb})".into(), width: add_t.len(), row: add_t.clone(), engine_err: None });
        for row in h.data.chunks_mut(h.c) {
            add(row, &add_t, None, h.c);
        }
    }
    st.push("conv1", "Conv 1 (+ time)", "W_1 * \\cdot + W_t e", h.c, &h.data);
    let b = group_norm_silu(&r.norm2, &h);
    let mut y = conv(&r.conv2, &b);
    st.push("conv2", "Group norm 2, SiLU, conv 2", "W_2 * \\operatorname{SiLU}(\\operatorname{GN}_2 h)", y.c, &y.data);
    let short = match &r.shortcut {
        Some(sc) => conv(sc, x),
        None => x.clone(),
    };
    add(&mut y.data, &short.data, None, y.c);
    st.push("output", "Feature map out", "x + F(x, t)", y.c, &y.data);
    let eng = r.forward(x, Some(&e))?;
    let rel_err = rel(&y.data, &eng.data);
    if let Some(s) = st.list.last_mut() {
        s.engine_err = Some(y.data.iter().zip(&eng.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
    }
    Ok(LayerWalk { kind: "unet", layer: 0, token: st.token, stages: st.list, out: y.data, rel_err, probs: Vec::new() })
}

/// LayerNorm without weights (ε = 10⁻⁶), then (1 + scale) ⊙ · + shift.
fn ln_mod(x: &[f32], d: usize, shift: &[f32], scale: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(d) {
        let m = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + 1e-6).sqrt();
        out.extend(row.iter().enumerate().map(|(j, &v)| ((v as f64 - m) * inv * (1.0 + scale[j] as f64) + shift[j] as f64) as f32));
    }
    out
}

fn gelu_tanh(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())) as f32
}

/// One SD3 MMDiT joint block with adaLN-Zero (DiT, Peebles & Xie 2023): per stream
/// (shift, scale, gate)×2 = W c from c = SiLU(t_emb); x̂ = (1 + γ) ⊙ LN(x) + β; joint attention over
/// [image; text]; x += α ⊙ W_O o; x += α' ⊙ FFN((1 + γ') ⊙ LN(x) + β'). `temb` is the raw
/// conditioning (the SiLU is applied here). Returns the walk (image stream) and the text output.
pub fn dit_joint(dit: &Dit, index: usize, img_in: &[f32], ni: usize, txt_in: &[f32], nt: usize, temb: &[f32], token: usize) -> Result<(LayerWalk, Vec<f32>)> {
    let Some(b) = dit.joint.get(index) else { bail!("Block {index} is outside the transformer") };
    if b.attn2.is_some() || b.pre_only {
        bail!("Dual-attention and context-pre-only blocks are not walked yet");
    }
    let (d, heads, hd) = (dit.inner, dit.heads, dit.head_dim);
    let cond: Vec<f32> = temb.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    let mut st = Stages { token: token.min(ni - 1), list: Vec::new() };
    st.push("input", "Image tokens in", "x", d, img_in);
    let mi = matmul(&b.img.modl, &cond, 1, Weights::Stored);
    let mt = matmul(&b.txt.modl, &cond, 1, Weights::Stored);
    st.list.push(Stage { id: "adaln".into(), title: "adaLN parameters (shift, scale, gate)".into(), tex: "(\\beta,\\gamma,\\alpha) = W\\,\\operatorname{SiLU}(c)".into(), width: mi.len(), row: mi.clone(), engine_err: None });
    let ch = |m: &[f32], k: usize| m[k * d..(k + 1) * d].to_vec();
    let xi = ln_mod(img_in, d, &ch(&mi, 0), &ch(&mi, 1));
    let xt = ln_mod(txt_in, d, &ch(&mt, 0), &ch(&mt, 1));
    st.push("modulated", "Modulated norm", "(1+\\gamma)\\odot\\operatorname{LN}(x)+\\beta", d, &xi);
    let proj = |s: &crate::sd_dit::Stream, x: &[f32], n: usize| {
        let mut q = matmul(&s.q, x, n, Weights::Stored);
        let mut k = matmul(&s.k, x, n, Weights::Stored);
        if let Some(nq) = &s.nq {
            q = norm(nq, &q, hd);
        }
        if let Some(nk) = &s.nk {
            k = norm(nk, &k, hd);
        }
        (q, k, matmul(&s.v, x, n, Weights::Stored))
    };
    let (qi, ki, vi) = proj(&b.img, &xi, ni);
    let (qt, kt, vt) = proj(&b.txt, &xt, nt);
    let n = ni + nt;
    let (o, probs) = attend(&[qi, qt].concat(), &[ki, kt].concat(), &[vi, vt].concat(), n, heads, hd, (hd as f64).powf(-0.5), st.token);
    st.push("heads", "Joint attention (image rows)", "o = \\operatorname{softmax}(q [k_x; k_c]^\\top/\\sqrt{d_h})[v_x; v_c]", d, &o[..ni * d]);
    let stream = |s: &crate::sd_dit::Stream, x0: &[f32], o: &[f32], m: &[f32], nn: usize| -> Vec<f32> {
        let a = match &s.out {
            Some(l) => matmul(l, o, nn, Weights::Stored),
            None => o.to_vec(),
        };
        let mut x = x0.to_vec();
        add(&mut x, &a.iter().enumerate().map(|(i, v)| v * m[2 * d + i % d]).collect::<Vec<_>>(), None, d);
        let hmod = ln_mod(&x, d, &ch(m, 3), &ch(m, 4));
        if let Some((f1, f2)) = &s.ff {
            let mid: Vec<f32> = matmul(f1, &hmod, nn, Weights::Stored).into_iter().map(gelu_tanh).collect();
            let y = matmul(f2, &mid, nn, Weights::Stored);
            add(&mut x, &y.iter().enumerate().map(|(i, v)| v * m[5 * d + i % d]).collect::<Vec<_>>(), None, d);
        }
        x
    };
    let img = stream(&b.img, img_in, &o[..ni * d], &mi, ni);
    let txt = stream(&b.txt, txt_in, &o[ni * d..], &mt, nt);
    st.push("output", "Image tokens out", "x + \\alpha\\odot W_O o + \\alpha'\\odot\\operatorname{FFN}(\\cdot)", d, &img);
    let (mut ei, mut et) = (img_in.to_vec(), txt_in.to_vec());
    dit.joint_block(b, &mut ei, ni, &mut et, nt, &cond, None, false, false);
    let rel_err = rel(&img, &ei).max(rel(&txt, &et));
    if let Some(s) = st.list.last_mut() {
        s.engine_err = Some(img.iter().zip(&ei).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
    }
    Ok((LayerWalk { kind: "dit", layer: index, token: st.token, stages: st.list, out: img, rel_err, probs }, txt))
}


/// A layer walk picked for a model folder (the Math view's step-through for non-decoder models).
#[derive(Debug, Clone)]
pub struct FolderWalk {
    pub walk: LayerWalk,
    /// Tokens (frames, pixels) in the walked layer, and a short label for each.
    pub tokens: usize,
    pub labels: Vec<String>,
    /// Layers this walk can step through.
    pub layers: usize,
    /// "vit", "speech", "cnn", "unet" or "dit".
    pub family: &'static str,
    /// What the input was (the walk uses a fixed synthetic input; the engine sees the same).
    pub input: String,
    /// The picture's width and height (vision models), else (0, 0).
    pub size: (usize, usize),
}

fn wave(n: usize, a: f64, b: f64) -> Vec<f32> {
    (0..n).map(|i| (0.5 * (a * i as f64).sin() + 0.3 * (b * i as f64).cos()) as f32).collect()
}

fn read_cfg(p: &std::path::Path) -> Option<modeldive_core::Json> {
    modeldive_core::Json::parse(&std::fs::read_to_string(p).ok()?).ok()
}

/// Walk layer `layer` of the model in `dir` on a fixed synthetic input: a ViT / BEiT layer, a
/// wav2vec 2.0 / HuBERT / WavLM layer, the first ResNet layer, a UNet ResnetBlock2D (the
/// `layer`-th resnet of the down path) or an SD3 joint block. `token` picks the shown row.
pub fn walk_folder(dir: &std::path::Path, layer: usize, token: usize) -> Result<FolderWalk> {
    let label = |pre: &str, n: usize| (0..n).map(|i| format!("{pre}{i}")).collect::<Vec<_>>();
    // Diffusion: a UNet or a DiT, in the pipeline folder or the component folder itself.
    for sub in ["unet", "transformer", ""] {
        let d = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
        let Some(cfg) = read_cfg(&d.join("config.json")) else { continue };
        let class = cfg.get("_class_name").and_then(modeldive_core::Json::as_str).unwrap_or("").to_string();
        let file = d.join("diffusion_pytorch_model.safetensors");
        if !file.exists() || !(class.contains("UNet") || class.contains("Transformer")) {
            continue;
        }
        let s = crate::gguf::open(&file)?;
        if class.contains("UNet") {
            let unet = crate::sd_unet::Unet::load(s.as_ref(), "", &cfg)?;
            let all: Vec<&Resnet> = unet.down.iter().flat_map(|b| b.resnets.iter()).collect();
            let Some(r) = all.get(layer.min(all.len().saturating_sub(1))) else { bail!("The UNet has no resnets") };
            let c = r.norm1.weight.len();
            let x = Map { c, h: 8, w: 8, data: wave(c * 64, 0.37, 0.11) };
            let temb = wave(r.temb.as_ref().map_or(0, |t| t.cols), 0.23, 0.05);
            let mut w = unet_resnet(r, &x, &temb, token)?;
            w.layer = layer.min(all.len() - 1);
            return Ok(FolderWalk { walk: w, tokens: 64, labels: label("p", 64), layers: all.len(), family: "unet", input: "8 × 8 synthetic feature map, synthetic time embedding".into(), size: (0, 0) });
        }
        let dit = Dit::load(s.as_ref(), "", &cfg)?;
        if dit.joint.is_empty() {
            bail!("Only joint (MMDiT) blocks are walked; this transformer has none");
        }
        let (ni, nt, d) = (16, 4, dit.inner);
        let li = layer.min(dit.joint.len() - 1);
        let temb = wave(dit.joint[li].img.modl.cols, 0.19, 0.07);
        let (w, _) = dit_joint(&dit, li, &wave(ni * d, 0.13, 0.031), ni, &wave(nt * d, 0.29, 0.017), nt, &temb, token)?;
        return Ok(FolderWalk { walk: w, tokens: ni, labels: label("img", ni), layers: dit.joint.len(), family: "dit", input: "16 synthetic image tokens, 4 text tokens, synthetic conditioning".into(), size: (0, 0) });
    }
    let cfg = read_cfg(&dir.join("config.json")).unwrap_or(modeldive_core::Json::Null);
    let mt = cfg.get("model_type").and_then(modeldive_core::Json::as_str).unwrap_or("").to_string();
    if ["wav2vec2", "hubert", "wavlm", "data2vec-audio", "unispeech", "unispeech-sat", "sew"].contains(&mt.as_str()) {
        let sp = crate::speech::open(dir)?;
        let x = wave(1600, 0.05, 0.31);
        let out = sp.forward(&x, &[], |_, _| {})?;
        let li = layer.min(sp.layer_count().saturating_sub(1));
        let w = speech_layer(&sp, li, &out.hidden_states[li], &out.hidden_states[li + 1], out.frames, token)?;
        return Ok(FolderWalk { walk: w, tokens: out.frames, labels: label("f", out.frames), layers: sp.layer_count(), family: "speech", input: "0.1 s synthetic two-tone signal at 16 kHz".into(), size: (0, 0) });
    }
    let vit = crate::vit::open(dir)?;
    let side = |g: usize| g.max(1) * vit.patch.max(1);
    let (hgt, wid) = if vit.backbone.is_some() { (32, 32) } else { (side(vit.grid.0), side(vit.grid.1)) };
    let pix: Vec<f32> = (0..3).flat_map(|c| (0..hgt * wid).map(move |i| (0.1 * (c + 1) as f64 * i as f64).sin() as f32)).collect();
    if let Some(bb) = &vit.backbone {
        let crate::bb::Net::Conv(cn) = &bb.net else { bail!("Only convolutional backbones (ResNet) are walked") };
        let s = crate::gguf::open(&dir.join("model.safetensors"))?;
        let stem = bb.stem(&pix, hgt, wid)?;
        let mut first = None;
        cn.run(stem.clone(), None, &mut |rep| {
            if first.is_none() {
                first = Some(rep.norms);
            }
        })?;
        let px = stem.pixels();
        let (w, _) = resnet_layer(s.as_ref(), &cfg, &stem, &first.unwrap_or_default(), token)?;
        return Ok(FolderWalk { walk: w, tokens: px, labels: label("p", px), layers: 1, family: "cnn", input: format!("{wid} × {hgt} synthetic picture"), size: (wid, hgt) });
    }
    let (n, mut h) = vit_tokens(&vit, &pix, hgt, wid)?;
    let li = layer.min(vit.layers().saturating_sub(1));
    for l in 0..li {
        h = vit_layer(&vit, l, &h, n, 0)?.out;
    }
    let w = vit_layer(&vit, li, &h, n, token)?;
    let mut labels: Vec<String> = (0..vit.prefix).map(|i| if i == 0 && vit.has_class { "cls".into() } else { format!("t{i}") }).collect();
    labels.extend((0..n - vit.prefix).map(|i| format!("p{i}")));
    Ok(FolderWalk { walk: w, tokens: n, labels, layers: vit.layers(), family: "vit", input: format!("{wid} × {hgt} synthetic picture"), size: (wid, hgt) })
}
