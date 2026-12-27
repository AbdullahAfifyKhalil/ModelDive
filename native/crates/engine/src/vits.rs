//! VITS text to speech (and Meta's MMS-TTS, which is VITS): characters in, a waveform out.
//!
//! A transformer text encoder with windowed relative positions gives each character a mean and a
//! log-variance in a small latent space; a (stochastic) duration predictor says how many frames
//! each character lasts; the per-character means are stretched over those frames; a stack of
//! affine coupling flows (WaveNet inside) runs backwards to turn them into the decoder's input;
//! a HiFi-GAN decoder upsamples that to sound. With both noise scales at 0 the result is fully
//! deterministic and matches transformers' `VitsModel` exactly.
//!
//! Everything here is laid out time-major (`frames × channels`).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::nn;
use crate::ops::{Activation, Norm};
use crate::speech::{conv1d, weight_norm};

/// A convolution with its kernel size (weights as a `(out, in·k)` matrix).
struct Conv {
    w: Linear,
    k: usize,
    dilation: usize,
}

impl Conv {
    fn load(s: &dyn Source, base: &str, dilation: usize) -> Result<Conv> {
        let (data, shape) = weight_norm(s, base, 0)?;
        let k = shape.get(2).copied().unwrap_or(1);
        let bias = if s.info(&format!("{base}.bias")).is_ok() { Some(floats(s, &format!("{base}.bias"))?) } else { None };
        Ok(Conv { w: Linear::from_f32(shape[0], shape[1] * k, data).with_bias(bias), k, dilation })
    }
    /// "Same" convolution (odd kernels; padding `(k·d − d) / 2`).
    fn run(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let cin = self.w.cols / self.k;
        conv1d(x, frames, cin, &self.w, self.k, 1, (self.k * self.dilation - self.dilation) / 2, self.dilation).0
    }
    fn out(&self) -> usize {
        self.w.rows
    }
}

fn floats(s: &dyn Source, n: &str) -> Result<Vec<f32>> {
    let i = s.info(n)?;
    s.read_range(n, 0, i.numel())
}
fn has(s: &dyn Source, n: &str) -> bool {
    s.info(n).is_ok()
}
fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    Linear::load(s, &format!("{base}.weight"), Some(&format!("{base}.bias")))
}

struct EncLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    rel_k: Vec<f32>,
    rel_v: Vec<f32>,
    norm1: Norm,
    ff1: Conv,
    ff2: Conv,
    norm2: Norm,
}

/// Dilated depth-separable convolutions (duration predictor).
struct Dds {
    /// Per layer: depthwise weight (channels × k), bias, dilation.
    depth: Vec<(Vec<f32>, Vec<f32>, usize)>,
    point: Vec<Linear>,
    norm1: Vec<Norm>,
    norm2: Vec<Norm>,
    k: usize,
}

impl Dds {
    fn load(s: &dyn Source, base: &str) -> Result<Dds> {
        let mut d = Dds { depth: Vec::new(), point: Vec::new(), norm1: Vec::new(), norm2: Vec::new(), k: 3 };
        for i in 0.. {
            let b = format!("{base}.convs_dilated.{i}");
            if !has(s, &format!("{b}.weight")) {
                break;
            }
            let shape = s.info(&format!("{b}.weight"))?.shape.clone();
            d.k = shape[2] as usize;
            d.depth.push((floats(s, &format!("{b}.weight"))?, floats(s, &format!("{b}.bias"))?, d.k.pow(i as u32)));
            let pw = format!("{base}.convs_pointwise.{i}");
            d.point.push(lin(s, &pw)?);
            d.norm1.push(nn::layer_norm(s, &format!("{base}.norms_1.{i}.weight"), &format!("{base}.norms_1.{i}.bias"), 1e-5)?);
            d.norm2.push(nn::layer_norm(s, &format!("{base}.norms_2.{i}.weight"), &format!("{base}.norms_2.{i}.bias"), 1e-5)?);
        }
        Ok(d)
    }
    fn run(&self, x: &mut [f32], t: usize, cond: Option<&[f32]>) {
        let ch = x.len() / t.max(1);
        if let Some(c) = cond {
            nn::add(x, c);
        }
        let gelu = Activation::Gelu;
        for (i, (w, b, dil)) in self.depth.iter().enumerate() {
            let pad = (self.k * dil - dil) / 2;
            let mut h = vec![0f32; t * ch];
            for o in 0..t {
                for c in 0..ch {
                    let mut acc = b[c];
                    for j in 0..self.k {
                        let src = (o + j * dil) as isize - pad as isize;
                        if src >= 0 && (src as usize) < t {
                            acc += w[c * self.k + j] * x[src as usize * ch + c];
                        }
                    }
                    h[o * ch + c] = acc;
                }
            }
            self.norm1[i].apply(&mut h, ch);
            h.iter_mut().for_each(|v| *v = gelu.apply(*v));
            let mut h = self.point[i].forward(&h, t);
            self.norm2[i].apply(&mut h, ch);
            h.iter_mut().for_each(|v| *v = gelu.apply(*v));
            nn::add(x, &h);
        }
    }
}

struct ConvFlow {
    pre: Linear,
    dds: Dds,
    proj: Linear,
    half: usize,
}

struct Wavenet {
    inputs: Vec<Conv>,
    res_skip: Vec<Conv>,
}

struct Coupling {
    pre: Linear,
    net: Wavenet,
    post: Linear,
}

struct ResBlock {
    c1: Vec<Conv>,
    c2: Vec<Conv>,
}

/// A transposed convolution: weight `(in, out, k)`, stride, padding.
struct Up {
    /// `(out·k) × in` so one product gives every tap.
    w: Vec<f32>,
    bias: Vec<f32>,
    cin: usize,
    cout: usize,
    k: usize,
    stride: usize,
    pad: usize,
}

impl Up {
    fn run(&self, x: &[f32], t: usize) -> (Vec<f32>, usize) {
        let len = (t - 1) * self.stride + self.k - 2 * self.pad;
        let z = nn::matmul_nt(x, t, self.cin, &self.w, self.cout * self.k);
        let mut y = vec![0f32; len * self.cout];
        for o in 0..len {
            y[o * self.cout..(o + 1) * self.cout].copy_from_slice(&self.bias);
        }
        for i in 0..t {
            for j in 0..self.k {
                let pos = (i * self.stride + j) as isize - self.pad as isize;
                if pos < 0 || pos as usize >= len {
                    continue;
                }
                let row = &mut y[pos as usize * self.cout..(pos as usize + 1) * self.cout];
                for (c, r) in row.iter_mut().enumerate() {
                    *r += z[i * self.cout * self.k + c * self.k + j];
                }
            }
        }
        (y, len)
    }
}

pub struct Vits {
    pub folder: PathBuf,
    pub hidden: usize,
    pub heads: usize,
    pub flow_size: usize,
    pub sample_rate: u32,
    window: usize,
    embed: Vec<f32>,
    layers: Vec<EncLayer>,
    project: Linear,
    act: Activation,
    // Stochastic duration predictor.
    dp_pre: Linear,
    dp_dds: Dds,
    dp_proj: Linear,
    /// Elementwise affine (translate, log_scale) and conv flows, in their stored order.
    dp_affine: (Vec<f32>, Vec<f32>),
    dp_flows: Vec<ConvFlow>,
    bins: usize,
    tail: f32,
    /// Deterministic duration predictor (when not stochastic): conv, norm, conv, norm, proj.
    plain_dp: Option<(Conv, Norm, Conv, Norm, Linear)>,
    flows: Vec<Coupling>,
    dec_pre: Conv,
    ups: Vec<Up>,
    blocks: Vec<ResBlock>,
    dec_post: Conv,
    slope: f32,
    pub vocab: Vec<String>,
    add_blank: bool,
    normalize: bool,
    pub speaking_rate: f32,
    pub noise_scale: f32,
    pub noise_scale_duration: f32,
}

/// One synthesis.
#[derive(Debug, Clone, Default)]
pub struct Speech {
    pub ids: Vec<u32>,
    /// The text each id stands for (blanks as "").
    pub pieces: Vec<String>,
    /// Frames per id.
    pub durations: Vec<usize>,
    /// The decoder's input (`frames × flow_size`).
    pub latents: Vec<f32>,
    pub frames: usize,
    /// Samples per frame.
    pub hop: usize,
    pub waveform: Vec<f32>,
    pub sample_rate: u32,
    /// Per encoder layer: heads-averaged attention (`ids × ids`).
    pub attention: Vec<Vec<f32>>,
}

/// Settings for one synthesis; the defaults come from the model's config.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub speaking_rate: f32,
    pub noise_scale: f32,
    pub noise_scale_duration: f32,
    pub seed: u64,
}

fn read_json(path: &Path) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path).ok()?).ok()
}

/// A small Gaussian generator (Box–Muller over xorshift) for non-zero noise scales.
struct Gauss(u64);
impl Gauss {
    fn next(&mut self) -> f32 {
        let mut u = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
    }
}

fn softmax(v: &[f32]) -> Vec<f32> {
    crate::model::softmax_vec(v)
}

/// The inverse of transformers' unconstrained rational-quadratic spline (identity outside
/// `±tail`) for one value.
fn spline_inverse(x: f32, uw: &[f32], uh: &[f32], ud: &[f32], tail: f32) -> f32 {
    if x < -tail || x > tail {
        return x;
    }
    let (min_w, min_h, min_d) = (1e-3f32, 1e-3f32, 1e-3f32);
    let bins = uw.len();
    let constant = ((1.0 - min_d as f64).exp() - 1.0).ln() as f32;
    let mut d_un = vec![constant; bins + 1];
    d_un[1..bins].copy_from_slice(&ud[..bins - 1]);
    let cum = |u: &[f32], min: f32| -> Vec<f32> {
        let w: Vec<f32> = softmax(u).iter().map(|v| min + (1.0 - min * bins as f32) * v).collect();
        let mut c = vec![0f32; bins + 1];
        for i in 0..bins {
            c[i + 1] = c[i] + w[i];
        }
        let mut c: Vec<f32> = c.iter().map(|v| 2.0 * tail * v - tail).collect();
        c[0] = -tail;
        c[bins] = tail;
        c
    };
    let cw = cum(uw, min_w);
    let ch = cum(uh, min_h);
    let softplus = |v: f32| if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
    let der: Vec<f32> = d_un.iter().map(|&v| min_d + softplus(v)).collect();
    let mut loc = ch.clone();
    loc[bins] += 1e-6;
    let idx = (loc.iter().filter(|&&l| x >= l).count() as isize - 1).clamp(0, bins as isize - 1) as usize;
    let (in_cw, in_w) = (cw[idx], cw[idx + 1] - cw[idx]);
    let (in_ch, in_h) = (ch[idx], ch[idx + 1] - ch[idx]);
    let delta = in_h / in_w;
    let (d0, d1) = (der[idx], der[idx + 1]);
    let i1 = d0 + d1 - 2.0 * delta;
    let i2 = x - in_ch;
    let i3 = i2 * i1;
    let a = in_h * (delta - d0) + i3;
    let b = in_h * d0 - i3;
    let c = -delta * i2;
    let disc = b * b - 4.0 * a * c;
    let root = (2.0 * c) / (-b - disc.max(0.0).sqrt());
    root * in_w + in_cw
}

impl Vits {
    pub fn open(path: &Path) -> Result<Vits> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        Vits::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, c: &Json) -> Result<Vits> {
        if c.get("model_type").and_then(Json::as_str) != Some("vits") {
            bail!("Not a VITS / MMS-TTS model");
        }
        let int = |k: &str, d: usize| c.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        let num = |k: &str, d: f64| c.get(k).and_then(Json::as_f64).unwrap_or(d) as f32;
        let ints = |k: &str| -> Vec<usize> { c.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as usize).collect() };
        let eps = num("layer_norm_eps", 1e-5);
        let hidden = int("hidden_size", 192);
        let heads = int("num_attention_heads", 2).max(1);
        let ln = |b: &str, e: f32| nn::layer_norm(s, &format!("{b}.weight"), &format!("{b}.bias"), e);
        let mut layers = Vec::new();
        for i in 0.. {
            let b = format!("text_encoder.encoder.layers.{i}");
            if !has(s, &format!("{b}.attention.q_proj.weight")) {
                break;
            }
            let a = format!("{b}.attention");
            layers.push(EncLayer {
                q: lin(s, &format!("{a}.q_proj"))?,
                k: lin(s, &format!("{a}.k_proj"))?,
                v: lin(s, &format!("{a}.v_proj"))?,
                o: lin(s, &format!("{a}.out_proj"))?,
                rel_k: floats(s, &format!("{a}.emb_rel_k")).unwrap_or_default(),
                rel_v: floats(s, &format!("{a}.emb_rel_v")).unwrap_or_default(),
                norm1: ln(&format!("{b}.layer_norm"), eps)?,
                ff1: Conv::load(s, &format!("{b}.feed_forward.conv_1"), 1)?,
                ff2: Conv::load(s, &format!("{b}.feed_forward.conv_2"), 1)?,
                norm2: ln(&format!("{b}.final_layer_norm"), eps)?,
            });
        }
        if layers.is_empty() {
            bail!("The VITS text encoder has no layers");
        }
        let flow_size = int("flow_size", 192);
        let stochastic = c.get("use_stochastic_duration_prediction").and_then(Json::as_bool).unwrap_or(true);
        let dp = "duration_predictor";
        let load_conv_flow = |b: &str| -> Result<ConvFlow> {
            let pre = lin(s, &format!("{b}.conv_pre"))?;
            Ok(ConvFlow { half: pre.cols, pre, dds: Dds::load(s, &format!("{b}.conv_dds"))?, proj: lin(s, &format!("{b}.conv_proj"))? })
        };
        let mut dp_flows = Vec::new();
        let mut dp_affine = (Vec::new(), Vec::new());
        let plain_dp;
        let (dp_pre, dp_dds, dp_proj);
        if stochastic {
            dp_pre = lin(s, &format!("{dp}.conv_pre"))?;
            dp_dds = Dds::load(s, &format!("{dp}.conv_dds"))?;
            dp_proj = lin(s, &format!("{dp}.conv_proj"))?;
            dp_affine = (floats(s, &format!("{dp}.flows.0.translate"))?, floats(s, &format!("{dp}.flows.0.log_scale"))?);
            for i in 1.. {
                if !has(s, &format!("{dp}.flows.{i}.conv_pre.weight")) {
                    break;
                }
                dp_flows.push(load_conv_flow(&format!("{dp}.flows.{i}"))?);
            }
            plain_dp = None;
        } else {
            dp_pre = Linear::from_f32(0, 0, Vec::new());
            dp_dds = Dds { depth: Vec::new(), point: Vec::new(), norm1: Vec::new(), norm2: Vec::new(), k: 3 };
            dp_proj = Linear::from_f32(0, 0, Vec::new());
            plain_dp = Some((Conv::load(s, &format!("{dp}.conv_1"), 1)?, ln(&format!("{dp}.norm_1"), eps)?, Conv::load(s, &format!("{dp}.conv_2"), 1)?, ln(&format!("{dp}.norm_2"), eps)?, lin(s, &format!("{dp}.proj"))?));
        }
        let rate = int("wavenet_dilation_rate", 1);
        let mut flows = Vec::new();
        for i in 0.. {
            let b = format!("flow.flows.{i}");
            if !has(s, &format!("{b}.conv_pre.weight")) {
                break;
            }
            let mut net = Wavenet { inputs: Vec::new(), res_skip: Vec::new() };
            for j in 0.. {
                let w = format!("{b}.wavenet.in_layers.{j}");
                if !has(s, &format!("{w}.bias")) {
                    break;
                }
                net.inputs.push(Conv::load(s, &w, rate.pow(j as u32))?);
                net.res_skip.push(Conv::load(s, &format!("{b}.wavenet.res_skip_layers.{j}"), 1)?);
            }
            flows.push(Coupling { pre: lin(s, &format!("{b}.conv_pre"))?, net, post: lin(s, &format!("{b}.conv_post"))? });
        }
        let rates = ints("upsample_rates");
        let mut ups = Vec::new();
        for (i, &stride) in rates.iter().enumerate() {
            let b = format!("decoder.upsampler.{i}");
            let (w, shape) = weight_norm(s, &b, 0)?;
            let (cin, cout, k) = (shape[0], shape[1], shape[2]);
            // (in, out, k) → ((out, k), in).
            let mut t = vec![0f32; cout * k * cin];
            for a in 0..cin {
                for o in 0..cout {
                    for j in 0..k {
                        t[(o * k + j) * cin + a] = w[(a * cout + o) * k + j];
                    }
                }
            }
            ups.push(Up { w: t, bias: floats(s, &format!("{b}.bias"))?, cin, cout, k, stride, pad: (k - stride) / 2 });
        }
        let dils: Vec<Vec<usize>> = c
            .get("resblock_dilation_sizes")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(|a| a.as_array().unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as usize).collect())
            .collect();
        let mut blocks = Vec::new();
        for i in 0.. {
            let b = format!("decoder.resblocks.{i}");
            if !has(s, &format!("{b}.convs1.0.bias")) {
                break;
            }
            let ds = dils.get(i % dils.len().max(1)).cloned().unwrap_or_else(|| vec![1, 3, 5]);
            let mut rb = ResBlock { c1: Vec::new(), c2: Vec::new() };
            for (j, d) in ds.iter().enumerate() {
                rb.c1.push(Conv::load(s, &format!("{b}.convs1.{j}"), *d)?);
                rb.c2.push(Conv::load(s, &format!("{b}.convs2.{j}"), 1)?);
            }
            blocks.push(rb);
        }
        let vocab_json = read_json(&folder.join("vocab.json")).unwrap_or_else(Json::object);
        let embed = floats(s, "text_encoder.embed_tokens.weight")?;
        let mut vocab = vec![String::new(); embed.len() / hidden];
        for (tok, id) in vocab_json.as_object().unwrap_or(&[]) {
            if let Some(id) = id.as_i64() {
                if (id as usize) < vocab.len() {
                    vocab[id as usize] = tok.clone();
                }
            }
        }
        let tc = read_json(&folder.join("tokenizer_config.json")).unwrap_or_else(Json::object);
        Ok(Vits {
            folder: folder.clone(),
            hidden,
            heads,
            flow_size,
            sample_rate: int("sampling_rate", 16000) as u32,
            window: int("window_size", 4),
            embed,
            layers,
            project: lin(s, "text_encoder.project")?,
            act: Activation::from_name(c.get("hidden_act").and_then(Json::as_str).unwrap_or("relu")),
            dp_pre,
            dp_dds,
            dp_proj,
            dp_affine,
            dp_flows,
            bins: int("duration_predictor_flow_bins", 10),
            tail: num("duration_predictor_tail_bound", 5.0),
            plain_dp,
            flows,
            dec_pre: Conv::load(s, "decoder.conv_pre", 1)?,
            ups,
            blocks,
            dec_post: Conv::load(s, "decoder.conv_post", 1)?,
            slope: num("leaky_relu_slope", 0.1),
            vocab,
            add_blank: tc.get("add_blank").and_then(Json::as_bool).unwrap_or(true),
            normalize: tc.get("normalize").and_then(Json::as_bool).unwrap_or(true),
            speaking_rate: num("speaking_rate", 1.0),
            noise_scale: num("noise_scale", 0.667),
            noise_scale_duration: num("noise_scale_duration", 0.8),
        })
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Options with zero noise (deterministic, what parity uses).
    pub fn deterministic(&self) -> Options {
        Options { speaking_rate: self.speaking_rate, noise_scale: 0.0, noise_scale_duration: 0.0, seed: 0 }
    }

    /// The model's own defaults.
    pub fn defaults(&self) -> Options {
        Options { speaking_rate: self.speaking_rate, noise_scale: self.noise_scale, noise_scale_duration: self.noise_scale_duration, seed: 0 }
    }

    /// `VitsTokenizer`: lower-case (whole vocabulary entries kept), characters outside the
    /// vocabulary dropped, trimmed, and a blank (id 0) between and around characters.
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let mut t = String::new();
        if self.normalize {
            let chars: Vec<char> = text.chars().collect();
            let mut i = 0;
            'outer: while i < chars.len() {
                for w in self.vocab.iter().filter(|w| !w.is_empty()) {
                    let wc: Vec<char> = w.chars().collect();
                    if chars[i..].starts_with(&wc) {
                        t.push_str(w);
                        i += wc.len();
                        continue 'outer;
                    }
                }
                t.extend(chars[i].to_lowercase());
                i += 1;
            }
            t = t.chars().filter(|ch| self.vocab.iter().any(|v| v.chars().count() == 1 && v.starts_with(*ch))).collect::<String>().trim().to_string();
        } else {
            t = text.to_string();
        }
        let ids: Vec<u32> = t.chars().filter_map(|ch| self.vocab.iter().position(|v| v.chars().count() == 1 && v.starts_with(ch)).map(|i| i as u32)).collect();
        if !self.add_blank {
            return ids;
        }
        let mut out = vec![0u32; ids.len() * 2 + 1];
        for (i, id) in ids.iter().enumerate() {
            out[2 * i + 1] = *id;
        }
        out
    }

    fn encode(&self, ids: &[u32], attention: &mut Vec<Vec<f32>>) -> (Vec<f32>, Vec<f32>) {
        let (n, d, h) = (ids.len(), self.hidden, self.heads);
        let hd = d / h;
        let scale = (d as f32).sqrt();
        let mut x = vec![0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            for j in 0..d {
                x[t * d + j] = self.embed[id as usize * d + j] * scale;
            }
        }
        let w = self.window;
        let qs = 1.0 / (hd as f32).sqrt();
        for (li, l) in self.layers.iter().enumerate() {
            let q: Vec<f32> = l.q.forward(&x, n).iter().map(|v| v * qs).collect();
            let k = l.k.forward(&x, n);
            let v = l.v.forward(&x, n);
            let mut mixed = vec![0f32; n * d];
            let mut mean = vec![0f32; n * n];
            for head in 0..h {
                for i in 0..n {
                    let qi = &q[i * d + head * hd..i * d + (head + 1) * hd];
                    let mut row = vec![0f32; n];
                    for (j, r) in row.iter_mut().enumerate() {
                        let kj = &k[j * d + head * hd..j * d + (head + 1) * hd];
                        let mut s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum();
                        let rel = j as isize - i as isize;
                        if !l.rel_k.is_empty() && rel.unsigned_abs() <= w {
                            let e = &l.rel_k[(rel + w as isize) as usize * hd..(rel + w as isize + 1) as usize * hd];
                            s += qi.iter().zip(e).map(|(a, b)| a * b).sum::<f32>();
                        }
                        *r = s;
                    }
                    crate::ops::softmax(&mut row);
                    let out = &mut mixed[i * d + head * hd..i * d + (head + 1) * hd];
                    for (j, &p) in row.iter().enumerate() {
                        mean[i * n + j] += p / h as f32;
                        let vj = &v[j * d + head * hd..j * d + (head + 1) * hd];
                        for (o, vv) in out.iter_mut().zip(vj) {
                            *o += p * vv;
                        }
                        let rel = j as isize - i as isize;
                        if !l.rel_v.is_empty() && rel.unsigned_abs() <= w {
                            let e = &l.rel_v[(rel + w as isize) as usize * hd..(rel + w as isize + 1) as usize * hd];
                            for (o, ev) in out.iter_mut().zip(e) {
                                *o += p * ev;
                            }
                        }
                    }
                }
            }
            attention.push(mean);
            nn::add(&mut x, &l.o.forward(&mixed, n));
            l.norm1.apply(&mut x, d);
            let mut f = l.ff1.run(&x, n);
            f.iter_mut().for_each(|v| *v = self.act.apply(*v));
            let f = l.ff2.run(&f, n);
            nn::add(&mut x, &f);
            l.norm2.apply(&mut x, d);
            crate::inner::layer(li, &mut x, d);
        }
        let stats = self.project.forward(&x, n);
        (x, stats)
    }

    fn log_durations(&self, x: &[f32], n: usize, o: &Options, rng: &mut Gauss) -> Vec<f32> {
        if let Some((c1, n1, c2, n2, proj)) = &self.plain_dp {
            let mut h = c1.run(x, n);
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            n1.apply(&mut h, c1.out());
            let mut h = c2.run(&h, n);
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            n2.apply(&mut h, c2.out());
            return proj.forward(&h, n);
        }
        let f = self.dp_pre.rows;
        let mut cond = self.dp_pre.forward(x, n);
        self.dp_dds.run(&mut cond, n, None);
        let cond = self.dp_proj.forward(&cond, n);
        let mut z = vec![0f32; n * 2];
        for v in z.iter_mut() {
            *v = if o.noise_scale_duration != 0.0 { rng.next() * o.noise_scale_duration } else { 0.0 };
        }
        // Reversed, without the first conv flow (as transformers: "remove a useless vflow").
        let mut order: Vec<Option<&ConvFlow>> = self.dp_flows.iter().skip(1).rev().map(Some).collect();
        order.push(None);
        for flow in order {
            for t in 0..n {
                z.swap(t * 2, t * 2 + 1);
            }
            match flow {
                None => {
                    let (tr, ls) = &self.dp_affine;
                    for t in 0..n {
                        for c in 0..2 {
                            z[t * 2 + c] = (z[t * 2 + c] - tr[c]) * (-ls[c]).exp();
                        }
                    }
                }
                Some(cf) => {
                    let half = cf.half;
                    let first: Vec<f32> = (0..n).flat_map(|t| z[t * 2..t * 2 + half].to_vec()).collect();
                    let mut h = cf.pre.forward(&first, n);
                    cf.dds.run(&mut h, n, Some(&cond));
                    let p = cf.proj.forward(&h, n);
                    let per = 3 * self.bins - 1;
                    let sq = (f as f32).sqrt();
                    for t in 0..n {
                        for c in 0..(2 - half) {
                            let params = &p[t * cf.proj.rows + c * per..t * cf.proj.rows + (c + 1) * per];
                            let uw: Vec<f32> = params[..self.bins].iter().map(|v| v / sq).collect();
                            let uh: Vec<f32> = params[self.bins..2 * self.bins].iter().map(|v| v / sq).collect();
                            let ud = &params[2 * self.bins..];
                            let x = z[t * 2 + half + c];
                            z[t * 2 + half + c] = spline_inverse(x, &uw, &uh, ud, self.tail);
                        }
                    }
                }
            }
        }
        (0..n).map(|t| z[t * 2]).collect()
    }

    /// Text → waveform. `on_stage(name)` is called as each part finishes.
    pub fn synthesize(&self, text: &str, o: &Options, mut on_stage: impl FnMut(&str)) -> Result<Speech> {
        let ids = self.tokenize(text);
        if ids.is_empty() {
            bail!("No characters this voice knows in the text");
        }
        self.synthesize_ids(&ids, o, &mut on_stage)
    }

    pub fn synthesize_ids(&self, ids: &[u32], o: &Options, on_stage: &mut dyn FnMut(&str)) -> Result<Speech> {
        let n = ids.len();
        let mut rng = Gauss(o.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut out = Speech { ids: ids.to_vec(), sample_rate: self.sample_rate, ..Default::default() };
        out.pieces = ids.iter().map(|&i| if i == 0 && self.add_blank { String::new() } else { self.vocab.get(i as usize).cloned().unwrap_or_default() }).collect();
        let (x, stats) = self.encode(ids, &mut out.attention);
        on_stage("text");
        let logw = self.log_durations(&x, n, o, &mut rng);
        let length_scale = 1.0 / o.speaking_rate.max(1e-3);
        out.durations = logw.iter().map(|&l| (l.exp() * length_scale).ceil().max(0.0) as usize).collect();
        let frames = out.durations.iter().sum::<usize>().max(1);
        on_stage("durations");
        let fs = self.flow_size;
        let mut z = vec![0f32; frames * fs];
        let mut t = 0;
        for (i, &dur) in out.durations.iter().enumerate() {
            for _ in 0..dur {
                if t >= frames {
                    break;
                }
                for c in 0..fs {
                    let (m, lv) = (stats[i * 2 * fs + c], stats[i * 2 * fs + fs + c]);
                    z[t * fs + c] = m + if o.noise_scale != 0.0 { rng.next() * lv.exp() * o.noise_scale } else { 0.0 };
                }
                t += 1;
            }
        }
        // Flows backwards.
        let half = fs / 2;
        for flow in self.flows.iter().rev() {
            for row in z.chunks_mut(fs) {
                row.reverse();
            }
            let first: Vec<f32> = (0..frames).flat_map(|t| z[t * fs..t * fs + half].to_vec()).collect();
            let h = flow.pre.forward(&first, frames);
            let h = self.wavenet(&flow.net, h, frames);
            let mean = flow.post.forward(&h, frames);
            for t in 0..frames {
                for c in 0..half {
                    z[t * fs + half + c] -= mean[t * half + c];
                }
            }
        }
        out.latents = z.clone();
        out.frames = frames;
        on_stage("flow");
        // HiFi-GAN.
        let mut x = self.dec_pre.run(&z, frames);
        let mut len = frames;
        let kernels = self.blocks.len() / self.ups.len().max(1);
        let leaky = |v: f32, s: f32| if v < 0.0 { v * s } else { v };
        for (i, up) in self.ups.iter().enumerate() {
            x.iter_mut().for_each(|v| *v = leaky(*v, self.slope));
            let (y, l) = up.run(&x, len);
            len = l;
            let mut sum = vec![0f32; y.len()];
            for b in &self.blocks[i * kernels..(i + 1) * kernels] {
                let mut h = y.clone();
                for (c1, c2) in b.c1.iter().zip(&b.c2) {
                    let mut a: Vec<f32> = h.iter().map(|&v| leaky(v, self.slope)).collect();
                    a = c1.run(&a, len);
                    a.iter_mut().for_each(|v| *v = leaky(*v, self.slope));
                    a = c2.run(&a, len);
                    nn::add(&mut h, &a);
                }
                nn::add(&mut sum, &h);
            }
            sum.iter_mut().for_each(|v| *v /= kernels as f32);
            x = sum;
        }
        x.iter_mut().for_each(|v| *v = leaky(*v, 0.01));
        let y = self.dec_post.run(&x, len);
        out.waveform = y.iter().map(|v| v.tanh()).collect();
        out.hop = out.waveform.len() / frames;
        on_stage("decoder");
        Ok(out)
    }

    fn wavenet(&self, net: &Wavenet, mut x: Vec<f32>, t: usize) -> Vec<f32> {
        let h = x.len() / t.max(1);
        let mut out = vec![0f32; t * h];
        let last = net.inputs.len().saturating_sub(1);
        for (i, (inp, rs)) in net.inputs.iter().zip(&net.res_skip).enumerate() {
            let a = inp.run(&x, t);
            let mut acts = vec![0f32; t * h];
            for r in 0..t {
                for c in 0..h {
                    let (ta, sa) = (a[r * 2 * h + c], a[r * 2 * h + h + c]);
                    acts[r * h + c] = ta.tanh() * (1.0 / (1.0 + (-sa).exp()));
                }
            }
            let y = rs.run(&acts, t);
            if i < last {
                for r in 0..t {
                    for c in 0..h {
                        x[r * h + c] += y[r * 2 * h + c];
                        out[r * h + c] += y[r * 2 * h + h + c];
                    }
                }
            } else {
                nn::add(&mut out, &y);
            }
        }
        out
    }
}

pub fn open(path: &Path) -> Result<Vits> {
    Vits::open(path)
}

/// 16-bit PCM WAV bytes of mono `samples` (clipped to ±1).
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let data = samples.len() * 2;
    let mut b = Vec::with_capacity(44 + data);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + data) as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data as u32).to_le_bytes());
    for s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}
