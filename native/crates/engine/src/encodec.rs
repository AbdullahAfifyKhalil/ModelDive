//! EnCodec, Meta's neural audio codec (transformers `EncodecModel`, and the `audio_encoder` inside
//! MusicGen): a SEANet convolution stack with an LSTM squeezes the waveform into a few frames per
//! hop, a residual vector quantiser turns each frame into one token per codebook (each codebook
//! codes what the ones before it missed), and the mirrored stack with transposed convolutions
//! turns the summed code vectors back into sound.
//!
//! Everything is time-major (`frames × channels`). Weight-normalised convolutions, causal or
//! centred padding, reflect or zero padding, and the optional loudness normalisation all follow
//! `modeling_encodec.py` exactly.

use std::path::Path;

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::speech::{conv1d, weight_norm};

fn floats(s: &dyn Source, n: &str) -> Result<Vec<f32>> {
    let i = s.info(n)?;
    s.read_range(n, 0, i.numel())
}
fn has(s: &dyn Source, n: &str) -> bool {
    s.info(n).is_ok()
}

fn elu(x: &mut [f32]) {
    for v in x {
        if *v < 0.0 {
            *v = v.exp_m1();
        }
    }
}

#[derive(Clone, Copy)]
struct Pad {
    causal: bool,
    reflect: bool,
    trim_right: f32,
}

/// Pad time-major `x` (`frames × c`) by `l` / `r` frames, reflecting or with zeros (reflect on a
/// too-short input first zero-extends on the right, as transformers does).
fn pad1d(x: &[f32], frames: usize, c: usize, l: usize, r: usize, reflect: bool) -> Vec<f32> {
    let mut src = x.to_vec();
    let mut n = frames;
    let mut extra = 0;
    if reflect && n <= l.max(r) {
        extra = l.max(r) - n + 1;
        src.resize((n + extra) * c, 0.0);
        n += extra;
    }
    let total = n + l + r;
    let mut out = vec![0f32; total * c];
    for t in 0..total {
        let p = t as isize - l as isize;
        let s = if p >= 0 && (p as usize) < n {
            Some(p as usize)
        } else if reflect {
            Some(if p < 0 { (-p) as usize } else { 2 * (n - 1) - p as usize })
        } else {
            None
        };
        if let Some(s) = s {
            out[t * c..(t + 1) * c].copy_from_slice(&src[s * c..(s + 1) * c]);
        }
    }
    out.truncate((total - extra) * c);
    out
}

struct Conv {
    w: Linear,
    cin: usize,
    k: usize,
    stride: usize,
    dilation: usize,
}

impl Conv {
    fn load(s: &dyn Source, base: &str, stride: usize, dilation: usize) -> Result<Conv> {
        let (data, shape) = weight_norm(s, &format!("{base}.conv"), 0)?;
        let (cout, cin, k) = (shape[0], shape[1], shape[2]);
        let bias = floats(s, &format!("{base}.conv.bias"))?;
        Ok(Conv { w: Linear::from_f32(cout, cin * k, data).with_bias(Some(bias)), cin, k, stride, dilation })
    }
    fn run(&self, x: &[f32], frames: usize, p: Pad) -> (Vec<f32>, usize) {
        let ks = (self.k - 1) * self.dilation + 1;
        let total = ks - self.stride;
        let n = ((frames as f64 - ks as f64 + total as f64) / self.stride as f64 + 1.0).ceil() as i64 - 1;
        let ideal = n * self.stride as i64 + ks as i64 - total as i64;
        let extra = (ideal - frames as i64).max(0) as usize;
        let (l, r) = if p.causal { (total, extra) } else { (total - total / 2, total / 2 + extra) };
        let padded = pad1d(x, frames, self.cin, l, r, p.reflect);
        conv1d(&padded, frames + l + r, self.cin, &self.w, self.k, self.stride, 0, self.dilation)
    }
}

/// Transposed convolution, weight `(in, out, k)` kept as `(out·k) × in`.
struct Up {
    w: Linear,
    bias: Vec<f32>,
    cout: usize,
    k: usize,
    stride: usize,
}

impl Up {
    fn load(s: &dyn Source, base: &str, stride: usize) -> Result<Up> {
        let (data, shape) = weight_norm(s, &format!("{base}.conv"), 0)?;
        let (cin, cout, k) = (shape[0], shape[1], shape[2]);
        let mut w = vec![0f32; cin * cout * k];
        for i in 0..cin {
            for r in 0..cout * k {
                w[r * cin + i] = data[i * cout * k + r];
            }
        }
        Ok(Up { w: Linear::from_f32(cout * k, cin, w), bias: floats(s, &format!("{base}.conv.bias"))?, cout, k, stride })
    }
    fn run(&self, x: &[f32], t: usize, p: Pad) -> (Vec<f32>, usize) {
        let full = (t - 1) * self.stride + self.k;
        let z = self.w.forward(x, t);
        let mut y = vec![0f32; full * self.cout];
        for o in 0..full {
            y[o * self.cout..(o + 1) * self.cout].copy_from_slice(&self.bias);
        }
        for i in 0..t {
            for j in 0..self.k {
                let row = &mut y[(i * self.stride + j) * self.cout..(i * self.stride + j + 1) * self.cout];
                for (c, r) in row.iter_mut().enumerate() {
                    *r += z[i * self.cout * self.k + c * self.k + j];
                }
            }
        }
        let total = self.k - self.stride;
        let right = if p.causal { (total as f32 * p.trim_right).ceil() as usize } else { total / 2 };
        let left = total - right;
        let len = full - total;
        (y[left * self.cout..(left + len) * self.cout].to_vec(), len)
    }
}

struct Res {
    a: Conv,
    b: Conv,
    shortcut: Option<Conv>,
}

impl Res {
    fn run(&self, x: &[f32], t: usize, p: Pad) -> Vec<f32> {
        let mut h = x.to_vec();
        elu(&mut h);
        let (mut h, _) = self.a.run(&h, t, p);
        elu(&mut h);
        let (mut h, _) = self.b.run(&h, t, p);
        let skip = match &self.shortcut {
            Some(c) => c.run(x, t, p).0,
            None => x.to_vec(),
        };
        for (a, b) in h.iter_mut().zip(skip) {
            *a += b;
        }
        h
    }
}

/// A stacked LSTM over time with a residual around it (gates i, f, g, o).
struct Lstm {
    layers: Vec<(Linear, Linear)>,
    dim: usize,
}

impl Lstm {
    fn run(&self, x: &[f32], t: usize) -> Vec<f32> {
        let d = self.dim;
        let mut cur = x.to_vec();
        for (ih, hh) in &self.layers {
            let pre = ih.forward(&cur, t);
            let mut h = vec![0f32; d];
            let mut c = vec![0f32; d];
            let mut out = vec![0f32; t * d];
            for step in 0..t {
                let rec = hh.forward(&h, 1);
                let g: Vec<f32> = pre[step * 4 * d..(step + 1) * 4 * d].iter().zip(&rec).map(|(a, b)| a + b).collect();
                let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
                for j in 0..d {
                    let (i, f, gg, o) = (sig(g[j]), sig(g[d + j]), g[2 * d + j].tanh(), sig(g[3 * d + j]));
                    c[j] = f * c[j] + i * gg;
                    h[j] = o * c[j].tanh();
                }
                out[step * d..(step + 1) * d].copy_from_slice(&h);
            }
            cur = out;
        }
        for (a, b) in cur.iter_mut().zip(x) {
            *a += b;
        }
        cur
    }
}

enum Layer {
    Conv(Conv),
    Up(Up),
    Res(Res),
    Lstm(Lstm),
    Elu,
}

fn run_stack(layers: &[Layer], x: &[f32], frames: usize, p: Pad) -> (Vec<f32>, usize) {
    let (mut h, mut t) = (x.to_vec(), frames);
    for l in layers {
        match l {
            Layer::Conv(c) => (h, t) = c.run(&h, t, p),
            Layer::Up(u) => (h, t) = u.run(&h, t, p),
            Layer::Res(r) => h = r.run(&h, t, p),
            Layer::Lstm(l) => h = l.run(&h, t),
            Layer::Elu => elu(&mut h),
        }
    }
    (h, t)
}

pub struct Encodec {
    pub sampling_rate: u32,
    pub channels: usize,
    /// Audio samples per code frame (product of the up-sampling ratios).
    pub hop: usize,
    pub hidden: usize,
    pub codebook_size: usize,
    pub normalize: bool,
    pad: Pad,
    encoder: Vec<Layer>,
    decoder: Vec<Layer>,
    /// One `codebook_size × hidden` table per quantiser.
    pub codebooks: Vec<Vec<f32>>,
    /// Squared norms of every code vector, per quantiser.
    norms: Vec<Vec<f32>>,
}

/// Codes `quantisers × frames` plus the loudness scale (when the model normalises).
pub struct Encoded {
    pub codes: Vec<Vec<usize>>,
    pub scale: Option<f32>,
    /// The encoder's continuous output (`frames × hidden`), before quantising.
    pub embeddings: Vec<f32>,
}

impl Encodec {
    pub fn open(path: &Path) -> Result<Encodec> {
        let source = modeldive_core::open(path)?;
        let config = source.config();
        Encodec::from_source(source.as_ref(), &config, "")
    }

    /// `prefix` is "" for a bare EnCodec folder, "audio_encoder." inside MusicGen.
    pub fn from_source(s: &dyn Source, c: &Json, prefix: &str) -> Result<Encodec> {
        if c.get("model_type").and_then(Json::as_str) != Some("encodec") {
            bail!("Not an EnCodec config");
        }
        let int = |k: &str, d: usize| c.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        let ratios: Vec<usize> = c.get("upsampling_ratios").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).unwrap_or_else(|| vec![8, 5, 4, 2]);
        if c.get("norm_type").and_then(Json::as_str).unwrap_or("weight_norm") != "weight_norm" {
            bail!("EnCodec with time_group_norm is not supported yet");
        }
        let pad = Pad {
            causal: c.get("use_causal_conv").and_then(Json::as_bool).unwrap_or(true),
            reflect: c.get("pad_mode").and_then(Json::as_str).unwrap_or("reflect") == "reflect",
            trim_right: c.get("trim_right_ratio").and_then(Json::as_f64).unwrap_or(1.0) as f32,
        };
        let res_layers = int("num_residual_layers", 1);
        let growth = int("dilation_growth_rate", 2);
        let res = |base: &str, dil: usize| -> Result<Layer> {
            let shortcut = if has(s, &format!("{base}.shortcut.conv.bias")) { Some(Conv::load(s, &format!("{base}.shortcut"), 1, 1)?) } else { None };
            Ok(Layer::Res(Res { a: Conv::load(s, &format!("{base}.block.1"), 1, dil)?, b: Conv::load(s, &format!("{base}.block.3"), 1, 1)?, shortcut }))
        };
        let lstm = |base: &str| -> Result<Layer> {
            let mut layers = Vec::new();
            for i in 0.. {
                let ih = format!("{base}.lstm.weight_ih_l{i}");
                if !has(s, &ih) {
                    break;
                }
                let l = |w: &str, b: &str| Linear::load(s, w, Some(b));
                layers.push((l(&ih, &format!("{base}.lstm.bias_ih_l{i}"))?, l(&format!("{base}.lstm.weight_hh_l{i}"), &format!("{base}.lstm.bias_hh_l{i}"))?));
            }
            let dim = layers.first().map(|l| l.1.cols).unwrap_or(0);
            Ok(Layer::Lstm(Lstm { layers, dim }))
        };
        let e = |i: usize| format!("{prefix}encoder.layers.{i}");
        let d = |i: usize| format!("{prefix}decoder.layers.{i}");
        // Encoder.
        let mut encoder = vec![Layer::Conv(Conv::load(s, &e(0), 1, 1)?)];
        let mut i = 1;
        for &r in ratios.iter().rev() {
            for j in 0..res_layers {
                encoder.push(res(&e(i), growth.pow(j as u32))?);
                i += 1;
            }
            encoder.push(Layer::Elu);
            encoder.push(Layer::Conv(Conv::load(s, &e(i + 1), r, 1)?));
            i += 2;
        }
        encoder.push(lstm(&e(i))?);
        encoder.push(Layer::Elu);
        encoder.push(Layer::Conv(Conv::load(s, &e(i + 2), 1, 1)?));
        // Decoder.
        let mut decoder = vec![Layer::Conv(Conv::load(s, &d(0), 1, 1)?), lstm(&d(1))?];
        let mut i = 2;
        for &r in &ratios {
            decoder.push(Layer::Elu);
            decoder.push(Layer::Up(Up::load(s, &d(i + 1), r)?));
            i += 2;
            for j in 0..res_layers {
                decoder.push(res(&d(i), growth.pow(j as u32))?);
                i += 1;
            }
        }
        decoder.push(Layer::Elu);
        decoder.push(Layer::Conv(Conv::load(s, &d(i + 1), 1, 1)?));
        let mut codebooks = Vec::new();
        for q in 0.. {
            let n = format!("{prefix}quantizer.layers.{q}.codebook.embed");
            if !has(s, &n) {
                break;
            }
            codebooks.push(floats(s, &n)?);
        }
        let hidden = int("hidden_size", 128);
        let norms = codebooks.iter().map(|cb| cb.chunks(hidden).map(|r| r.iter().map(|v| v * v).sum()).collect()).collect();
        let channels = match encoder.first() {
            Some(Layer::Conv(c)) => c.cin,
            _ => 1,
        };
        Ok(Encodec {
            sampling_rate: int("sampling_rate", 24000) as u32,
            channels,
            hop: ratios.iter().product(),
            hidden,
            codebook_size: int("codebook_size", 1024),
            normalize: c.get("normalize").and_then(Json::as_bool).unwrap_or(false),
            pad,
            encoder,
            decoder,
            codebooks,
            norms,
        })
    }

    pub fn quantizers(&self) -> usize {
        self.codebooks.len()
    }

    /// Waveform (mono, or `samples × channels` interleaved) to codes with the first `quantizers`
    /// codebooks (all with `None`).
    pub fn encode(&self, wave: &[f32], quantizers: Option<usize>) -> Encoded {
        let frames = wave.len() / self.channels.max(1);
        let mut x = wave.to_vec();
        let mut scale = None;
        if self.normalize {
            let mean = (0..frames).map(|t| {
                let m: f32 = x[t * self.channels..(t + 1) * self.channels].iter().sum::<f32>() / self.channels as f32;
                m * m
            });
            let sc = (mean.sum::<f32>() / frames.max(1) as f32).sqrt() + 1e-8;
            x.iter_mut().for_each(|v| *v /= sc);
            scale = Some(sc);
        }
        let (emb, t) = run_stack(&self.encoder, &x, frames, self.pad);
        let nq = quantizers.unwrap_or(self.codebooks.len()).min(self.codebooks.len());
        let mut residual = emb.clone();
        let h = self.hidden;
        let mut codes = vec![vec![0usize; t]; nq];
        for q in 0..nq {
            let cb = &self.codebooks[q];
            for f in 0..t {
                let r = &mut residual[f * h..(f + 1) * h];
                let mut best = (f32::INFINITY, 0);
                for (k, e) in cb.chunks(h).enumerate() {
                    let dot: f32 = r.iter().zip(e).map(|(a, b)| a * b).sum();
                    let dist = self.norms[q][k] - 2.0 * dot;
                    if dist < best.0 {
                        best = (dist, k);
                    }
                }
                codes[q][f] = best.1;
                for (a, b) in r.iter_mut().zip(&cb[best.1 * h..(best.1 + 1) * h]) {
                    *a -= b;
                }
            }
        }
        Encoded { codes, scale, embeddings: emb }
    }

    /// The summed code vectors (`frames × hidden`) of `codes` (`quantizers × frames`).
    pub fn dequantize(&self, codes: &[Vec<usize>]) -> Vec<f32> {
        let t = codes.first().map_or(0, Vec::len);
        let h = self.hidden;
        let mut out = vec![0f32; t * h];
        for (q, row) in codes.iter().enumerate().take(self.codebooks.len()) {
            for (f, &k) in row.iter().enumerate() {
                let e = &self.codebooks[q][k.min(self.codebook_size - 1) * h..][..h];
                for (a, b) in out[f * h..(f + 1) * h].iter_mut().zip(e) {
                    *a += b;
                }
            }
        }
        out
    }

    /// Codes back to a waveform (`samples × channels`).
    pub fn decode(&self, codes: &[Vec<usize>], scale: Option<f32>) -> Vec<f32> {
        let t = codes.first().map_or(0, Vec::len);
        if t == 0 {
            return Vec::new();
        }
        let emb = self.dequantize(codes);
        let (mut y, _) = run_stack(&self.decoder, &emb, t, self.pad);
        if let Some(s) = scale {
            y.iter_mut().for_each(|v| *v *= s);
        }
        y
    }
}

pub fn open(path: &Path) -> Result<Encodec> {
    Encodec::open(path)
}
