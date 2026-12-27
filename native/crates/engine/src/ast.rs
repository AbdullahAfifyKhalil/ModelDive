//! Audio Spectrogram Transformer (AST): a ViT over a Kaldi-style filter-bank picture of sound.
//!
//! Sound becomes 128 log mel filter-bank energies every 10 ms (25 ms frames, pre-emphasis,
//! DC removed, Hann window, 512-point FFT, Kaldi mel scale from 20 Hz), padded or cut to
//! `max_length` frames and normalised with the dataset mean and std. 16 × 16 patches overlapping
//! by 6 in both frequency and time become tokens, with a class and a distillation token; the
//! average of the two after a pre-norm encoder is classified (labels from `id2label`).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::nn::{self, Keep, Mask};
use crate::ops::{Activation, Norm};

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm1: Norm,
    up: Linear,
    down: Linear,
    norm2: Norm,
}

pub struct Ast {
    pub folder: PathBuf,
    pub hidden: usize,
    pub heads: usize,
    pub mel_bins: usize,
    pub max_length: usize,
    pub patch: usize,
    pub f_stride: usize,
    pub t_stride: usize,
    pub f_dim: usize,
    pub t_dim: usize,
    mean: f32,
    std: f32,
    normalize: bool,
    patch_w: Linear,
    cls: Vec<f32>,
    dist: Vec<f32>,
    positions: Vec<f32>,
    layers: Vec<Layer>,
    norm: Norm,
    head_norm: Option<Norm>,
    head: Option<Linear>,
    act: Activation,
    pub labels: Vec<String>,
}

#[derive(Default, Clone)]
pub struct Output {
    /// The normalised filter-bank picture fed in: `max_length × mel_bins`.
    pub input: Vec<f32>,
    /// Frames that hold sound (the rest is padding).
    pub audio_frames: usize,
    pub hidden: Vec<f32>,
    pub tokens: usize,
    pub logits: Vec<f32>,
    pub pooled: Vec<f32>,
    /// Per layer: the class token's attention to every patch, averaged over heads (`f_dim × t_dim`).
    pub cls_attention: Vec<Vec<f32>>,
}

fn has(s: &dyn Source, n: &str) -> bool {
    s.info(n).is_ok()
}
fn floats(s: &dyn Source, n: &str) -> Result<Vec<f32>> {
    let i = s.info(n)?;
    s.read_range(n, 0, i.numel())
}
fn lin(s: &dyn Source, base: &str) -> Result<Linear> {
    Linear::load(s, &format!("{base}.weight"), Some(&format!("{base}.bias")))
}

fn kaldi_hz(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

/// Kaldi-scale mel filters triangular in mel space (as transformers' `mel_filter_bank` with
/// `mel_scale="kaldi"`, `triangularize_in_mel_space=True`, no normalisation): `bins × 257`.
pub fn kaldi_filters(bins: usize, sample_rate: f64) -> Vec<f64> {
    let freqs = 257;
    let (lo, hi) = (kaldi_hz(20.0), kaldi_hz((sample_rate as i64 / 2) as f64));
    let mel: Vec<f64> = (0..bins + 2).map(|i| lo + (hi - lo) * i as f64 / (bins + 1) as f64).collect();
    let width = sample_rate / ((freqs - 1) * 2) as f64;
    let fft: Vec<f64> = (0..freqs).map(|k| kaldi_hz(width * k as f64)).collect();
    let mut out = vec![0f64; bins * freqs];
    for b in 0..bins {
        for (k, &f) in fft.iter().enumerate() {
            let down = (f - mel[b]) / (mel[b + 1] - mel[b]);
            let up = (mel[b + 2] - f) / (mel[b + 2] - mel[b + 1]);
            out[b * freqs + k] = down.min(up).max(0.0);
        }
    }
    out
}

/// AST's filter bank of 16 kHz `samples`: `frames × bins` natural-log energies (not padded or
/// normalised), as `ASTFeatureExtractor` computes it without torchaudio.
pub fn fbank(samples: &[f32], bins: usize) -> Vec<f32> {
    const LEN: usize = 400;
    const HOP: usize = 160;
    const FFT: usize = 512;
    if samples.len() < LEN {
        return Vec::new();
    }
    let frames = 1 + (samples.len() - LEN) / HOP;
    let window: Vec<f64> = (0..LEN).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (LEN - 1) as f64).cos()).collect();
    let freqs = FFT / 2 + 1;
    let mut basis = vec![0f64; 2 * freqs * LEN];
    for k in 0..freqs {
        for i in 0..LEN {
            let a = 2.0 * std::f64::consts::PI * ((k * i) % FFT) as f64 / FFT as f64;
            basis[k * LEN + i] = a.cos();
            basis[(freqs + k) * LEN + i] = a.sin();
        }
    }
    let filters = kaldi_filters(bins, 16000.0);
    let mut out = vec![0f32; frames * bins];
    let mut buf = vec![0f64; LEN];
    let mut power = vec![0f64; freqs];
    for f in 0..frames {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = samples[f * HOP + i] as f64;
        }
        let mean = buf.iter().sum::<f64>() / LEN as f64;
        buf.iter_mut().for_each(|b| *b -= mean);
        for i in (1..LEN).rev() {
            buf[i] -= 0.97 * buf[i - 1];
        }
        buf[0] *= 1.0 - 0.97;
        for (b, w) in buf.iter_mut().zip(&window) {
            *b *= w;
        }
        for k in 0..freqs {
            let (mut re, mut im) = (0f64, 0f64);
            let (cr, sr) = (&basis[k * LEN..(k + 1) * LEN], &basis[(freqs + k) * LEN..(freqs + k + 1) * LEN]);
            for i in 0..LEN {
                re += buf[i] * cr[i];
                im += buf[i] * sr[i];
            }
            // numpy keeps the spectrum as complex64.
            let (re, im) = (re as f32 as f64, im as f32 as f64);
            power[k] = re * re + im * im;
        }
        for b in 0..bins {
            let row = &filters[b * freqs..(b + 1) * freqs];
            let e: f64 = row.iter().zip(&power).map(|(a, p)| a * p).sum();
            out[f * bins + b] = e.max(1.192092955078125e-07).ln() as f32;
        }
    }
    out
}

fn read_json(path: &Path) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path).ok()?).ok()
}

impl Ast {
    pub fn open(path: &Path) -> Result<Ast> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        Ast::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, c: &Json) -> Result<Ast> {
        if c.get("model_type").and_then(Json::as_str) != Some("audio-spectrogram-transformer") {
            bail!("Not an Audio Spectrogram Transformer");
        }
        let p = if has(s, "audio_spectrogram_transformer.embeddings.cls_token") { "audio_spectrogram_transformer." } else { "" };
        let int = |k: &str, d: usize| c.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        let eps = c.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(1e-12) as f32;
        let ln = |b: &str| nn::layer_norm(s, &format!("{b}.weight"), &format!("{b}.bias"), eps);
        let hidden = int("hidden_size", 768);
        let (mel_bins, max_length, patch) = (int("num_mel_bins", 128), int("max_length", 1024), int("patch_size", 16));
        let (f_stride, t_stride) = (int("frequency_stride", 10), int("time_stride", 10));
        let mut layers = Vec::new();
        for i in 0.. {
            let b = format!("{p}encoder.layer.{i}");
            if !has(s, &format!("{b}.attention.attention.query.weight")) {
                break;
            }
            layers.push(Layer {
                q: lin(s, &format!("{b}.attention.attention.query"))?,
                k: lin(s, &format!("{b}.attention.attention.key"))?,
                v: lin(s, &format!("{b}.attention.attention.value"))?,
                o: lin(s, &format!("{b}.attention.output.dense"))?,
                norm1: ln(&format!("{b}.layernorm_before"))?,
                up: lin(s, &format!("{b}.intermediate.dense"))?,
                down: lin(s, &format!("{b}.output.dense"))?,
                norm2: ln(&format!("{b}.layernorm_after"))?,
            });
        }
        if layers.is_empty() {
            bail!("The AST model has no encoder layers");
        }
        let mut labels = Vec::new();
        let head = if has(s, "classifier.dense.weight") { Some(lin(s, "classifier.dense")?) } else { None };
        if let Some(h) = &head {
            labels = (0..h.rows).map(|i| format!("LABEL_{i}")).collect();
            for (k, v) in c.get("id2label").and_then(Json::as_object).unwrap_or(&[]) {
                if let (Ok(i), Some(name)) = (k.parse::<usize>(), v.as_str()) {
                    if i < labels.len() {
                        labels[i] = name.to_string();
                    }
                }
            }
        }
        let pre = read_json(&folder.join("preprocessor_config.json")).unwrap_or_else(Json::object);
        let e = format!("{p}embeddings");
        Ok(Ast {
            folder: folder.clone(),
            hidden,
            heads: int("num_attention_heads", 12).max(1),
            mel_bins,
            max_length,
            patch,
            f_stride,
            t_stride,
            f_dim: (mel_bins - patch) / f_stride + 1,
            t_dim: (max_length - patch) / t_stride + 1,
            mean: pre.get("mean").and_then(Json::as_f64).unwrap_or(-4.2677393) as f32,
            std: pre.get("std").and_then(Json::as_f64).unwrap_or(4.5689974) as f32,
            normalize: pre.get("do_normalize").and_then(Json::as_bool).unwrap_or(true),
            patch_w: lin(s, &format!("{e}.patch_embeddings.projection"))?,
            cls: floats(s, &format!("{e}.cls_token"))?,
            dist: floats(s, &format!("{e}.distillation_token"))?,
            positions: floats(s, &format!("{e}.position_embeddings"))?,
            layers,
            norm: ln(&format!("{p}layernorm"))?,
            head_norm: if has(s, "classifier.layernorm.weight") { Some(ln("classifier.layernorm")?) } else { None },
            head,
            act: Activation::from_name(c.get("hidden_act").and_then(Json::as_str).unwrap_or("gelu")),
            labels,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The model's input for 16 kHz samples: `max_length × mel_bins`, and how many frames hold sound.
    pub fn input(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let fb = fbank(samples, self.mel_bins);
        let frames = fb.len() / self.mel_bins;
        let mut x = vec![0f32; self.max_length * self.mel_bins];
        let n = frames.min(self.max_length);
        x[..n * self.mel_bins].copy_from_slice(&fb[..n * self.mel_bins]);
        if self.normalize {
            x.iter_mut().for_each(|v| *v = (*v - self.mean) / (self.std * 2.0));
        }
        (x, n)
    }

    pub fn forward(&self, samples: &[f32], mut on_layer: impl FnMut(usize)) -> Result<Output> {
        let (input, audio_frames) = self.input(samples);
        let (fd, td, p, d) = (self.f_dim, self.t_dim, self.patch, self.hidden);
        let np = fd * td;
        // Patches: rows of the picture are frequencies, columns time.
        let mut cols = vec![0f32; np * p * p];
        for fi in 0..fd {
            for ti in 0..td {
                let row = &mut cols[(fi * td + ti) * p * p..(fi * td + ti + 1) * p * p];
                for kf in 0..p {
                    for kt in 0..p {
                        row[kf * p + kt] = input[(ti * self.t_stride + kt) * self.mel_bins + fi * self.f_stride + kf];
                    }
                }
            }
        }
        let patches = self.patch_w.forward(&cols, np);
        let n = np + 2;
        let mut x = vec![0f32; n * d];
        x[..d].copy_from_slice(&self.cls[..d]);
        x[d..2 * d].copy_from_slice(&self.dist[..d]);
        x[2 * d..].copy_from_slice(&patches);
        if self.positions.len() != n * d {
            bail!("The AST position table holds {} tokens; this input makes {n}", self.positions.len() / d);
        }
        nn::add(&mut x, &self.positions);
        let (h, hd) = (self.heads, d / self.heads);
        let mut out = Output { input, audio_frames, tokens: n, ..Default::default() };
        for (i, l) in self.layers.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(i) {
                continue;
            }
            let mut y = x.clone();
            l.norm1.apply(&mut y, d);
            let (q, k, v) = (l.q.forward(&y, n), l.k.forward(&y, n), l.v.forward(&y, n));
            let (mixed, probs) = nn::attention(&q, n, &k, &v, n, h, hd, 1.0 / (hd as f32).sqrt(), Mask::Full, Keep::Rows(&[0]));
            nn::add(&mut x, &l.o.forward(&mixed, n));
            let mut y = x.clone();
            l.norm2.apply(&mut y, d);
            let mut mid = l.up.forward(&y, n);
            mid.iter_mut().for_each(|v| *v = self.act.apply(*v));
            nn::add(&mut x, &l.down.forward(&mid, n));
            crate::inner::layer(i, &mut x, d);
            let mut cls = vec![0f32; np];
            for head in 0..h {
                for (j, c) in cls.iter_mut().enumerate() {
                    *c += probs[head * n + 2 + j] / h as f32;
                }
            }
            out.cls_attention.push(cls);
            on_layer(i);
        }
        // The last layer's output as transformers lists it (before the final norm).
        out.hidden = x.clone();
        self.norm.apply(&mut x, d);
        let pooled: Vec<f32> = (0..d).map(|j| (x[j] + x[d + j]) / 2.0).collect();
        if let Some(head) = &self.head {
            let mut y = pooled.clone();
            if let Some(n) = &self.head_norm {
                n.apply(&mut y, d);
            }
            out.logits = head.forward(&y, 1);
        }
        out.pooled = pooled;
        Ok(out)
    }
}

pub fn open(path: &Path) -> Result<Ast> {
    Ast::open(path)
}
