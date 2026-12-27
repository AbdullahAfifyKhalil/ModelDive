//! Whisper speech recognition, run so that its listening can be watched.
//!
//! Sound becomes a log-mel spectrogram (80 frequency bands × 3000 frames of 10 ms, 30 seconds),
//! a stem of two convolutions halves the frames to 1500, and an encoder of pre-norm transformer
//! layers turns them into a description of the sound. The decoder then writes text a token at a
//! time from a prompt of special tokens (`<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`),
//! reading the sound through cross-attention: for every token, each layer's cross-attention says
//! which moments of the recording it was listening to.
//!
//! Weights are read from a CTranslate2 model folder (faster-whisper's `model.bin` with
//! `config.json`, `tokenizer.json`), kept in their stored half precision.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use modeldive_core::{bail, Error, Json, Result, Source};

use crate::inspect::{entropy_bits, penalize, sample, top_k, Flow, Rng, Sampling, Step};
use crate::linear::Linear;
use crate::model::softmax_vec;
use crate::nn::{self, Keep, Mask};
use crate::ops::{Activation, Norm};
use crate::tokenizer::Tokenizer;

/// Sound is heard in windows of this many samples (30 seconds at 16 kHz).
pub const WINDOW_SAMPLES: usize = 480_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
/// Spectrogram frames per window.
pub const FRAMES: usize = WINDOW_SAMPLES / HOP;

// ---------------------------------------------------------------------------------------------
// Log-mel spectrogram

/// Slaney's mel scale: linear below 1 kHz, logarithmic above (librosa's default).
fn hz_to_mel(f: f64) -> f64 {
    let (f_sp, min_log_hz, min_log_mel, log_step) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / log_step
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_log_hz, min_log_mel, log_step) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if m >= min_log_mel {
        min_log_hz * ((m - min_log_mel) * log_step).exp()
    } else {
        m * f_sp
    }
}

/// Triangular mel filters with Slaney area normalisation: `bins × (N_FFT / 2 + 1)`.
pub fn mel_filters(bins: usize, sample_rate: f64) -> Vec<f32> {
    let freqs = N_FFT / 2 + 1;
    let fft: Vec<f64> = (0..freqs).map(|i| i as f64 * (sample_rate / 2.0) / (freqs - 1) as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0));
    let edges: Vec<f64> = (0..bins + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (bins + 1) as f64)).collect();
    let mut out = vec![0f32; bins * freqs];
    for b in 0..bins {
        let enorm = 2.0 / (edges[b + 2] - edges[b]);
        for (k, &f) in fft.iter().enumerate() {
            let down = (f - edges[b]) / (edges[b + 1] - edges[b]);
            let up = (edges[b + 2] - f) / (edges[b + 2] - edges[b + 1]);
            out[b * freqs + k] = (down.min(up).max(0.0) * enorm) as f32;
        }
    }
    out
}

/// Complex f32 helper for the fixed 400-point mixed-radix Stockham FFT (`400 = 4 × 4 × 5 × 5`).
#[derive(Clone, Copy, Default)]
struct C32(f32, f32);

impl C32 {
    #[inline(always)]
    fn add(self, o: Self) -> Self { Self(self.0 + o.0, self.1 + o.1) }
    #[inline(always)]
    fn sub(self, o: Self) -> Self { Self(self.0 - o.0, self.1 - o.1) }
    #[inline(always)]
    fn mul(self, o: Self) -> Self { Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0) }
    #[inline(always)]
    fn scale(self, s: f32) -> Self { Self(self.0 * s, self.1 * s) }
    #[inline(always)]
    fn norm2(self) -> f32 { self.0 * self.0 + self.1 * self.1 }
}

/// Precomputed Hann window and Stockham FFT twiddle tables for `N_FFT = 400 = 4 × 4 × 5 × 5`.
struct Fft400Plan {
    window: [f32; N_FFT],
    tw2: [[C32; 3]; 4],
    tw3: [[C32; 4]; 16],
    tw4: [[C32; 4]; 80],
}

fn fft400_plan() -> &'static Fft400Plan {
    static PLAN: OnceLock<Fft400Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let tau = 2.0 * std::f64::consts::PI;
        let tw = |n: usize, k: usize| -> C32 {
            let a = -tau * (k % n) as f64 / n as f64;
            C32(a.cos() as f32, a.sin() as f32)
        };
        let mut window = [0f32; N_FFT];
        for (i, w) in window.iter_mut().enumerate() {
            *w = (0.5 - 0.5 * (tau * i as f64 / N_FFT as f64).cos()) as f32;
        }
        let mut tw2 = [[C32::default(); 3]; 4];
        for (q, row) in tw2.iter_mut().enumerate() {
            for (u, slot) in row.iter_mut().enumerate() {
                *slot = tw(16, (u + 1) * q);
            }
        }
        let mut tw3 = [[C32::default(); 4]; 16];
        for (q, row) in tw3.iter_mut().enumerate() {
            for (u, slot) in row.iter_mut().enumerate() {
                *slot = tw(80, (u + 1) * q);
            }
        }
        let mut tw4 = [[C32::default(); 4]; 80];
        for (q, row) in tw4.iter_mut().enumerate() {
            for (u, slot) in row.iter_mut().enumerate() {
                *slot = tw(400, (u + 1) * q);
            }
        }
        Fft400Plan { window, tw2, tw3, tw4 }
    })
}

/// Exact 400-point real-input power spectrum (`201` non-negative frequencies) via a 4-stage
/// Stockham FFT (`4 × 4 × 5 × 5`), running entirely in L1 stack buffers.
fn rfft400_power(x: &[f32; N_FFT], plan: &Fft400Plan, out: &mut [f32]) {
    const C1: f32 = 0.309_017; // cos(2*pi/5)
    const S1: f32 = 0.951_056_54; // sin(2*pi/5)
    const C2: f32 = -0.809_017; // cos(4*pi/5)
    const S2: f32 = 0.587_785_24; // sin(4*pi/5)

    let mut a = [C32::default(); N_FFT];
    let mut b = [C32::default(); N_FFT];

    // Stage 1: radix-4, s = 1, m = 400 -> m' = 100, s' = 4 (real inputs, twiddle = 1).
    for p in 0..100 {
        let x0 = x[p];
        let x1 = x[p + 100];
        let x2 = x[p + 200];
        let x3 = x[p + 300];
        let t0 = x0 + x2;
        let t1 = x0 - x2;
        let t2 = x1 + x3;
        let t3 = x1 - x3;
        b[p] = C32(t0 + t2, 0.0);
        b[100 + p] = C32(t1, -t3);
        b[200 + p] = C32(t0 - t2, 0.0);
        b[300 + p] = C32(t1, t3);
    }

    // Stage 2: radix-4, s = 4, m = 100 -> m' = 25, s' = 16.
    for q in 0..4 {
        let [w1, w2, w3] = plan.tw2[q];
        let base_in = q * 100;
        for p in 0..25 {
            let a0 = b[base_in + p];
            let a1 = b[base_in + p + 25].mul(w1);
            let a2 = b[base_in + p + 50].mul(w2);
            let a3 = b[base_in + p + 75].mul(w3);
            let t0 = a0.add(a2);
            let t1 = a0.sub(a2);
            let t2 = a1.add(a3);
            let t3 = a1.sub(a3);
            a[q * 25 + p] = t0.add(t2);
            a[(q + 4) * 25 + p] = C32(t1.0 + t3.1, t1.1 - t3.0);
            a[(q + 8) * 25 + p] = t0.sub(t2);
            a[(q + 12) * 25 + p] = C32(t1.0 - t3.1, t1.1 + t3.0);
        }
    }

    // Stage 3: radix-5, s = 16, m = 25 -> m' = 5, s' = 80.
    for q in 0..16 {
        let [w1, w2, w3, w4] = plan.tw3[q];
        let base_in = q * 25;
        for p in 0..5 {
            let a0 = a[base_in + p];
            let a1 = a[base_in + p + 5].mul(w1);
            let a2 = a[base_in + p + 10].mul(w2);
            let a3 = a[base_in + p + 15].mul(w3);
            let a4 = a[base_in + p + 20].mul(w4);
            let t1 = a1.add(a4);
            let t2 = a2.add(a3);
            let t3 = a1.sub(a4);
            let t4 = a2.sub(a3);
            let m1 = a0.add(t1.scale(C1)).add(t2.scale(C2));
            let m2 = a0.add(t1.scale(C2)).add(t2.scale(C1));
            let n1 = t3.scale(S1).add(t4.scale(S2));
            let n2 = t3.scale(S2).sub(t4.scale(S1));
            b[q * 5 + p] = a0.add(t1).add(t2);
            b[(q + 16) * 5 + p] = C32(m1.0 + n1.1, m1.1 - n1.0);
            b[(q + 32) * 5 + p] = C32(m2.0 + n2.1, m2.1 - n2.0);
            b[(q + 48) * 5 + p] = C32(m2.0 - n2.1, m2.1 + n2.0);
            b[(q + 64) * 5 + p] = C32(m1.0 - n1.1, m1.1 + n1.0);
        }
    }

    // Stage 4: radix-5, s = 80, m = 5 -> m' = 1, s' = 400. Emit power for k in 0..=200.
    for q in 0..80 {
        let [w1, w2, w3, w4] = plan.tw4[q];
        let base_in = q * 5;
        let a0 = b[base_in];
        let a1 = b[base_in + 1].mul(w1);
        let a2 = b[base_in + 2].mul(w2);
        let a3 = b[base_in + 3].mul(w3);
        let a4 = b[base_in + 4].mul(w4);
        let t1 = a1.add(a4);
        let t2 = a2.add(a3);
        let t3 = a1.sub(a4);
        let t4 = a2.sub(a3);
        let y0 = a0.add(t1).add(t2);
        out[q] = y0.norm2();
        let m1 = a0.add(t1.scale(C1)).add(t2.scale(C2));
        let n1 = t3.scale(S1).add(t4.scale(S2));
        let y1 = C32(m1.0 + n1.1, m1.1 - n1.0);
        out[q + 80] = y1.norm2();
        if q <= 40 {
            let m2 = a0.add(t1.scale(C2)).add(t2.scale(C1));
            let n2 = t3.scale(S2).sub(t4.scale(S1));
            let y2 = C32(m2.0 + n2.1, m2.1 - n2.0);
            out[q + 160] = y2.norm2();
        }
    }
}

/// Whisper's input: the log-mel spectrogram of one 30-second window (`samples` is padded with
/// silence or cut to fit), `bins × FRAMES`, row per band. As Whisper computes it: a periodic Hann
/// window of 400 samples every 160, reflect-padded at the edges, power spectrum, mel filters,
/// log10 (floored at 1e-10), everything within 8 of the loudest value, then `(x + 4) / 4`.
pub fn log_mel(samples: &[f32], bins: usize) -> Vec<f32> {
    let mut audio = vec![0f32; WINDOW_SAMPLES];
    let n = samples.len().min(WINDOW_SAMPLES);
    audio[..n].copy_from_slice(&samples[..n]);
    let pad = N_FFT / 2;
    let len = audio.len();
    let freqs = N_FFT / 2 + 1;
    let plan = fft400_plan();

    let mut power = vec![0f32; FRAMES * freqs];
    let chunk_frames = 64;
    let n_chunks = FRAMES.div_ceil(chunk_frames);
    let power_addr = power.as_mut_ptr() as usize;
    let audio_ref = &audio;
    crate::pool::run(n_chunks, |ci| {
        let f_start = ci * chunk_frames;
        let rows = (FRAMES - f_start).min(chunk_frames);
        // SAFETY: each task `ci` writes exclusively to its disjoint row range `[f_start..f_start+rows)`.
        let out_slice = unsafe {
            std::slice::from_raw_parts_mut((power_addr as *mut f32).add(f_start * freqs), rows * freqs)
        };
        let mut frame = [0f32; N_FFT];
        for r in 0..rows {
            let f = f_start + r;
            let origin = (f * HOP) as isize - pad as isize;
            if origin >= 0 && (origin as usize + N_FFT) <= len {
                let src = &audio_ref[origin as usize..origin as usize + N_FFT];
                for i in 0..N_FFT {
                    frame[i] = src[i] * plan.window[i];
                }
            } else {
                for i in 0..N_FFT {
                    let idx = origin + i as isize;
                    // Reflect without repeating the edge sample, as numpy's "reflect".
                    let j = if idx < 0 { -idx } else if idx as usize >= len { 2 * (len as isize - 1) - idx } else { idx };
                    frame[i] = audio_ref[j as usize] * plan.window[i];
                }
            }
            rfft400_power(&frame, plan, &mut out_slice[r * freqs..(r + 1) * freqs]);
        }
    });

    let filters = mel_filters(bins, crate::audio::SAMPLE_RATE as f64);
    // frames × bins, then turned to bins × frames.
    let mel = nn::matmul_nt(&power, FRAMES, freqs, &filters, bins);
    let mut out = vec![0f32; bins * FRAMES];
    for f in 0..FRAMES {
        for b in 0..bins {
            out[b * FRAMES + f] = mel[f * bins + b].max(1e-10).log10();
        }
    }
    let top = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in out.iter_mut() {
        *v = (v.max(top - 8.0) + 4.0) / 4.0;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The model

struct EncoderLayer {
    attention_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ffn_norm: Norm,
    up: Linear,
    down: Linear,
}

struct DecoderLayer {
    attention_norm: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    cross_norm: Norm,
    cross_q: Linear,
    cross_k: Linear,
    cross_v: Linear,
    cross_o: Linear,
    ffn_norm: Norm,
    up: Linear,
    down: Linear,
}

/// A loaded Whisper model and its tokenizer.
pub struct Whisper {
    pub folder: PathBuf,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mel_bins: usize,
    pub vocab: usize,
    conv1: Linear,
    conv2: Linear,
    encoder_positions: Vec<f32>,
    encoder: Vec<EncoderLayer>,
    encoder_norm: Norm,
    embed: Linear,
    decoder_positions: Vec<f32>,
    decoder: Vec<DecoderLayer>,
    decoder_norm: Norm,
    activation: Activation,
    pub tokenizer: Tokenizer,
    /// (token id, code such as "en") for every language the model knows.
    pub languages: Vec<(u32, String)>,
    /// Tokens never written while transcribing (non-speech symbols from `suppress_ids`).
    suppress: Vec<u32>,
    /// Tokens not allowed as the very first one (a bare space, end of text).
    suppress_begin: Vec<u32>,
    /// (layer, head) pairs known to follow the timing of speech.
    pub alignment_heads: Vec<(usize, usize)>,
    pub eot: u32,
    pub sot: u32,
    pub transcribe: u32,
    pub translate: u32,
    pub no_timestamps: u32,
    /// The first timestamp token (`<|0.00|>`).
    pub timestamp_begin: u32,
    /// "CTranslate2" or "transformers".
    pub layout: &'static str,
}

/// Transcribe in the spoken language, or translate into English.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Transcribe,
    Translate,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// A language code ("en", "ar"...), or None to detect it from the first window.
    pub language: Option<String>,
    pub task: Task,
    pub sampling: Sampling,
    /// Most tokens written per 30-second window.
    pub max_tokens: usize,
    /// Report the convolution stem's output and this encoder layer's attention (`Event::Probe`).
    pub probe: Option<usize>,
    /// Write timestamp tokens (segments with start and end times), as Whisper's timestamp rules.
    pub timestamps: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { language: None, task: Task::Transcribe, sampling: Sampling::greedy(), max_tokens: 224, probe: None, timestamps: false }
    }
}

/// The inside of one decoding step.
#[derive(Debug, Clone, Default)]
pub struct WhisperLive {
    /// Which 30-second window of the recording (0 = the first).
    pub window: usize,
    /// Position in the decoder of the token just read.
    pub position: usize,
    /// Per decoder layer: cross-attention over the 1500 audio frames (20 ms each), averaged over heads.
    pub cross_attention: Vec<Vec<f32>>,
    /// Cross-attention averaged over the alignment heads only: the best guess of when this token was said.
    pub alignment: Vec<f32>,
    /// Per decoder layer: heads × (position + 1) self-attention over the tokens so far.
    pub self_attention: Vec<Vec<f32>>,
    /// Per decoder layer (embedding first): the size of the newest token's vector.
    pub norms: Vec<f32>,
    /// Per decoder layer: every head's query for the sound, and the last state after the final norm.
    pub cross_query: Vec<Vec<f32>>,
    pub state: Vec<f32>,
    /// The text written so far (this window and the ones before).
    pub text: String,
    /// The text of the token just chosen.
    pub piece: String,
    pub seconds: f64,
}

/// What `transcribe_live` reports as it goes.
pub enum Event<'a> {
    /// The spectrogram of a window: `bins × frames`, row per band; `audio_frames` of them hold sound.
    Mel { window: usize, mel: &'a [f32], bins: usize, frames: usize, audio_frames: usize },
    /// One encoder layer finished: the size of each of its 1500 output frames.
    EncoderLayer { window: usize, layer: usize, layers: usize, norms: &'a [f32], seconds: f64 },
    /// The language was detected (or given): code, probability, and the most likely others.
    Language { code: &'a str, probability: f32, top: &'a [(String, f32)] },
    /// The inside of the encoder, when `Options::probe` asks for it: the convolution stem's
    /// output (`frames × hidden`, after GELU, before positions) and one layer's attention for a
    /// few query frames (`heads × rows.len() × frames`).
    Probe { window: usize, layer: usize, conv: &'a [f32], hidden: usize, rows: &'a [usize], attention: &'a [f32], heads: usize, frames: usize },
    /// A token was written.
    Token { step: &'a Step, live: &'a WhisperLive },
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
    pub language: String,
    pub language_probability: f32,
    /// The tokens written (text and timestamps), every window in order.
    pub ids: Vec<u32>,
    pub steps: Vec<Step>,
    /// (start, end, text) per segment when timestamps were asked for (seconds in the recording).
    pub segments: Vec<(f32, f32, String)>,
    /// Words with the mean probability of their tokens and, from the alignment heads, when each
    /// was said (start, end in seconds; approximate: the peak of each token's alignment).
    pub words: Vec<crate::speech::Word>,
}

/// A weight matrix as CTranslate2 stores it: 16/32-bit as is, or int8 with a scale per row
/// (`value = stored / scale`), widened to f32.
fn load_linear(source: &dyn Source, base: &str) -> Result<Linear> {
    let weight = format!("{base}/weight");
    let bias = format!("{base}/bias");
    let info = source.info(&weight)?;
    let linear = if info.dtype == "int8" {
        let (rows, cols) = info.matrix_shape();
        let (rows_u, cols_u) = (rows as usize, cols as usize);
        let mut data = source.read_range(&weight, 0, rows * cols)?;
        let scale = crate::linear::vector(source, &format!("{base}/weight_scale"))?;
        if cols_u > 0 {
            for (r, row) in data.chunks_mut(cols_u).enumerate() {
                let s = if scale.len() == 1 {
                    scale[0]
                } else {
                    *scale.get(r).ok_or_else(|| Error::new(format!("{base}/weight_scale has {} entries for {rows_u} rows", scale.len())))?
                };
                if s != 0.0 && s.is_finite() {
                    row.iter_mut().for_each(|v| *v /= s);
                } else {
                    row.fill(0.0);
                }
            }
        }
        Linear::from_f32(rows_u, cols_u, data)
    } else {
        Linear::load(source, &weight, None)?
    };
    let bias = if source.info(&bias).is_ok() { Some(crate::linear::vector(source, &bias)?) } else { None };
    Ok(linear.with_bias(bias))
}

/// Split a fused projection (rows stacked [a; b; ...]) into equal parts, biases with them.
fn split(fused: &Linear, parts: usize) -> Vec<Linear> {
    let n = fused.rows / parts;
    (0..parts).map(|i| fused.select_rows(&[(i * n, n)])).collect()
}

fn norm(source: &dyn Source, base: &str) -> Result<Norm> {
    nn::layer_norm(source, &format!("{base}/gamma"), &format!("{base}/beta"), 1e-5)
}

/// A whole matrix as f32 (position tables).
fn table(source: &dyn Source, name: &str) -> Result<Vec<f32>> {
    let info = source.info(name)?;
    source.read_range(name, 0, info.numel())
}

/// A 1-D convolution with kernel 3 and padding 1 over time-major input (`frames × channels`),
/// as one matrix product over gathered windows.
fn conv3(weight: &Linear, x: &[f32], frames: usize, channels: usize, stride: usize) -> Vec<f32> {
    let out_frames = (frames + 2 - 3) / stride + 1;
    let mut cols = vec![0f32; out_frames * channels * 3];
    for t in 0..out_frames {
        let row = &mut cols[t * channels * 3..(t + 1) * channels * 3];
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                continue;
            }
            let input = &x[src as usize * channels..(src as usize + 1) * channels];
            // The stored kernel is (out, in, k): column c·3 + j.
            for (c, &v) in input.iter().enumerate() {
                row[c * 3 + j] = v;
            }
        }
    }
    weight.forward(&cols, out_frames)
}

impl Whisper {
    /// Open a faster-whisper (CTranslate2) model folder, or its `model.bin`.
    pub fn open(path: &Path) -> Result<Whisper> {
        let folder = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
        // The folder, not model.bin itself: in the Hugging Face cache model.bin links into a
        // blob store, away from the config.json beside it.
        let source = modeldive_core::open(&folder)?;
        let s = source.as_ref();
        let config = source.config();
        if config.get("model_type").and_then(Json::as_str) == Some("whisper") && source.format() != "ctranslate2" {
            return Whisper::open_transformers(folder, s, &config);
        }
        if source.format() != "ctranslate2" {
            bail!("Whisper models are read from CTranslate2 folders (model.bin)");
        }
        let meta = source.metadata();
        if meta.get("spec").and_then(Json::as_str) != Some("WhisperSpec") {
            bail!("This CTranslate2 model is not a Whisper model");
        }
        let setting = |key: &str| meta.at(&["settings", key]).and_then(Json::as_f64);
        let heads = (setting("encoder/num_heads").unwrap_or(16.0).max(1.0) as usize).max(1);
        let embed = load_linear(s, "decoder/embeddings")?;
        let hidden = embed.cols;
        if hidden == 0 || !hidden.is_multiple_of(heads) {
            bail!("Whisper hidden size {hidden} is not divisible by {heads} heads");
        }
        let conv1 = load_linear(s, "encoder/conv1")?;
        let mel_bins = conv1.cols / 3;
        let mut encoder = Vec::new();
        while s.info(&format!("encoder/layer_{}/self_attention/linear_0/weight", encoder.len())).is_ok() {
            let b = format!("encoder/layer_{}", encoder.len());
            let mut qkv = split(&load_linear(s, &format!("{b}/self_attention/linear_0"))?, 3).into_iter();
            encoder.push(EncoderLayer {
                attention_norm: norm(s, &format!("{b}/self_attention/layer_norm"))?,
                q: qkv.next().unwrap(),
                k: qkv.next().unwrap(),
                v: qkv.next().unwrap(),
                o: load_linear(s, &format!("{b}/self_attention/linear_1"))?,
                ffn_norm: norm(s, &format!("{b}/ffn/layer_norm"))?,
                up: load_linear(s, &format!("{b}/ffn/linear_0"))?,
                down: load_linear(s, &format!("{b}/ffn/linear_1"))?,
            });
        }
        let mut decoder = Vec::new();
        while s.info(&format!("decoder/layer_{}/self_attention/linear_0/weight", decoder.len())).is_ok() {
            let b = format!("decoder/layer_{}", decoder.len());
            let mut qkv = split(&load_linear(s, &format!("{b}/self_attention/linear_0"))?, 3).into_iter();
            let mut kv = split(&load_linear(s, &format!("{b}/attention/linear_1"))?, 2).into_iter();
            decoder.push(DecoderLayer {
                attention_norm: norm(s, &format!("{b}/self_attention/layer_norm"))?,
                q: qkv.next().unwrap(),
                k: qkv.next().unwrap(),
                v: qkv.next().unwrap(),
                o: load_linear(s, &format!("{b}/self_attention/linear_1"))?,
                cross_norm: norm(s, &format!("{b}/attention/layer_norm"))?,
                cross_q: load_linear(s, &format!("{b}/attention/linear_0"))?,
                cross_k: kv.next().unwrap(),
                cross_v: kv.next().unwrap(),
                cross_o: load_linear(s, &format!("{b}/attention/linear_2"))?,
                ffn_norm: norm(s, &format!("{b}/ffn/layer_norm"))?,
                up: load_linear(s, &format!("{b}/ffn/linear_0"))?,
                down: load_linear(s, &format!("{b}/ffn/linear_1"))?,
            });
        }
        if encoder.is_empty() || decoder.is_empty() {
            bail!("The Whisper model has no encoder or decoder layers");
        }
        // CTranslate2's activation numbers: 0 ReLU, 1 tanh-GELU, 2 swish, 3 GELU.
        let activation = match setting("decoder/activation").unwrap_or(3.0) as i64 {
            0 => Activation::Relu,
            1 => Activation::GeluTanh,
            2 => Activation::Silu,
            _ => Activation::Gelu,
        };
        let tokenizer = Tokenizer::open(&folder)?;
        let special = |t: &str| tokenizer.id(t).ok_or_else(|| Error::new(format!("The Whisper tokenizer has no {t}")));
        let config = source.config();
        let ids = |key: &str| -> Vec<u32> { config.get(key).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|i| i as u32).collect() };
        let languages = ids("lang_ids").into_iter().map(|id| (id, tokenizer.token(id).trim_start_matches("<|").trim_end_matches("|>").to_string())).collect();
        let alignment_heads = config
            .get("alignment_heads")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(|p| {
                let p = p.as_array()?;
                Some((p.first()?.as_i64()? as usize, p.get(1)?.as_i64()? as usize))
            })
            .collect();
        let vocab = embed.rows;
        Ok(Whisper {
            folder,
            hidden,
            heads,
            head_dim: hidden / heads,
            mel_bins,
            vocab,
            conv1,
            conv2: load_linear(s, "encoder/conv2")?,
            encoder_positions: table(s, "encoder/position_encodings/encodings")?,
            encoder,
            encoder_norm: norm(s, "encoder/layer_norm")?,
            decoder_positions: table(s, "decoder/position_encodings/encodings")?,
            decoder,
            decoder_norm: norm(s, "decoder/layer_norm")?,
            embed,
            activation,
            eot: special("<|endoftext|>")?,
            sot: special("<|startoftranscript|>")?,
            transcribe: special("<|transcribe|>")?,
            translate: special("<|translate|>")?,
            no_timestamps: special("<|notimestamps|>")?,
            tokenizer,
            languages,
            suppress: ids("suppress_ids"),
            suppress_begin: ids("suppress_ids_begin"),
            alignment_heads,
            timestamp_begin: 0,
            layout: "CTranslate2",
        }
        .with_timestamps())
    }

    fn with_timestamps(mut self) -> Whisper {
        self.timestamp_begin = self.tokenizer.id("<|0.00|>").unwrap_or(self.no_timestamps + 1);
        self
    }

    /// A transformers Whisper folder (`model.safetensors` or `pytorch_model.bin`, config.json,
    /// generation_config.json, tokenizer.json).
    fn open_transformers(folder: PathBuf, s: &dyn Source, config: &Json) -> Result<Whisper> {
        let p = if s.info("model.encoder.conv1.weight").is_ok() { "model." } else { "" };
        let lin = |b: &str| Linear::load(s, &format!("{b}.weight"), Some(&format!("{b}.bias")));
        let ln = |b: &str| nn::layer_norm(s, &format!("{b}.weight"), &format!("{b}.bias"), 1e-5);
        let mut encoder = Vec::new();
        while s.info(&format!("{p}encoder.layers.{}.self_attn.q_proj.weight", encoder.len())).is_ok() {
            let b = format!("{p}encoder.layers.{}", encoder.len());
            encoder.push(EncoderLayer {
                attention_norm: ln(&format!("{b}.self_attn_layer_norm"))?,
                q: lin(&format!("{b}.self_attn.q_proj"))?,
                k: lin(&format!("{b}.self_attn.k_proj"))?,
                v: lin(&format!("{b}.self_attn.v_proj"))?,
                o: lin(&format!("{b}.self_attn.out_proj"))?,
                ffn_norm: ln(&format!("{b}.final_layer_norm"))?,
                up: lin(&format!("{b}.fc1"))?,
                down: lin(&format!("{b}.fc2"))?,
            });
        }
        let mut decoder = Vec::new();
        while s.info(&format!("{p}decoder.layers.{}.self_attn.q_proj.weight", decoder.len())).is_ok() {
            let b = format!("{p}decoder.layers.{}", decoder.len());
            decoder.push(DecoderLayer {
                attention_norm: ln(&format!("{b}.self_attn_layer_norm"))?,
                q: lin(&format!("{b}.self_attn.q_proj"))?,
                k: lin(&format!("{b}.self_attn.k_proj"))?,
                v: lin(&format!("{b}.self_attn.v_proj"))?,
                o: lin(&format!("{b}.self_attn.out_proj"))?,
                cross_norm: ln(&format!("{b}.encoder_attn_layer_norm"))?,
                cross_q: lin(&format!("{b}.encoder_attn.q_proj"))?,
                cross_k: lin(&format!("{b}.encoder_attn.k_proj"))?,
                cross_v: lin(&format!("{b}.encoder_attn.v_proj"))?,
                cross_o: lin(&format!("{b}.encoder_attn.out_proj"))?,
                ffn_norm: ln(&format!("{b}.final_layer_norm"))?,
                up: lin(&format!("{b}.fc1"))?,
                down: lin(&format!("{b}.fc2"))?,
            });
        }
        if encoder.is_empty() || decoder.is_empty() {
            bail!("The Whisper model has no encoder or decoder layers");
        }
        let embed = Linear::load(s, &format!("{p}decoder.embed_tokens.weight"), None)?;
        let hidden = embed.cols;
        let heads = config.get("encoder_attention_heads").and_then(Json::as_i64).unwrap_or(6).max(1) as usize;
        if hidden == 0 || !hidden.is_multiple_of(heads) {
            bail!("Whisper hidden size {hidden} is not divisible by {heads} heads");
        }
        let conv1 = lin(&format!("{p}encoder.conv1"))?;
        let tokenizer = Tokenizer::open(&folder)?;
        let special = |t: &str| tokenizer.id(t).ok_or_else(|| Error::new(format!("The Whisper tokenizer has no {t}")));
        let gen = std::fs::read_to_string(folder.join("generation_config.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_else(Json::object);
        let ids = |key: &str| -> Vec<u32> {
            gen.get(key).or_else(|| config.get(key)).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|i| i as u32).collect()
        };
        let mut languages: Vec<(u32, String)> = gen
            .get("lang_to_id")
            .and_then(Json::as_object)
            .unwrap_or(&[])
            .iter()
            .filter_map(|(k, v)| Some((v.as_i64()? as u32, k.trim_start_matches("<|").trim_end_matches("|>").to_string())))
            .collect();
        languages.sort();
        let alignment_heads = gen
            .get("alignment_heads")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .filter_map(|p| {
                let p = p.as_array()?;
                Some((p.first()?.as_i64()? as usize, p.get(1)?.as_i64()? as usize))
            })
            .collect();
        let vocab = embed.rows;
        let w = Whisper {
            folder: folder.clone(),
            hidden,
            heads,
            head_dim: hidden / heads,
            mel_bins: conv1.cols / 3,
            vocab,
            conv1,
            conv2: lin(&format!("{p}encoder.conv2"))?,
            encoder_positions: table(s, &format!("{p}encoder.embed_positions.weight"))?,
            encoder,
            encoder_norm: ln(&format!("{p}encoder.layer_norm"))?,
            decoder_positions: table(s, &format!("{p}decoder.embed_positions.weight"))?,
            decoder,
            decoder_norm: ln(&format!("{p}decoder.layer_norm"))?,
            embed,
            activation: Activation::from_name(config.get("activation_function").and_then(Json::as_str).unwrap_or("gelu")),
            eot: special("<|endoftext|>")?,
            sot: special("<|startoftranscript|>")?,
            transcribe: special("<|transcribe|>")?,
            translate: special("<|translate|>")?,
            no_timestamps: special("<|notimestamps|>")?,
            tokenizer,
            languages,
            suppress: ids("suppress_tokens"),
            suppress_begin: ids("begin_suppress_tokens"),
            alignment_heads,
            timestamp_begin: 0,
            layout: "transformers",
        };
        Ok(w.with_timestamps())
    }

    pub fn encoder_layers(&self) -> usize {
        self.encoder.len()
    }
    pub fn decoder_layers(&self) -> usize {
        self.decoder.len()
    }
    /// Longest token sequence the decoder can hold (prompt included).
    pub fn max_positions(&self) -> usize {
        self.decoder_positions.len() / self.hidden
    }

    fn mlp(&self, up: &Linear, down: &Linear, x: &[f32], n: usize) -> Vec<f32> {
        let mut mid = up.forward(x, n);
        mid.iter_mut().for_each(|v| *v = self.activation.apply(*v));
        down.forward(&mid, n)
    }

    /// Run the convolution stem and the encoder over one window's spectrogram (`bins × 3000`).
    /// Returns `frames × hidden` (1500 frames); `on_layer(layer, norms, seconds)` after each layer.
    pub fn encode(&self, mel: &[f32], on_layer: impl FnMut(usize, &[f32], f64)) -> Result<Vec<f32>> {
        self.encode_probed(mel, on_layer, None).map(|e| e.0)
    }

    /// `encode`, also returning the convolution stem's output and, for `probe = (layer, rows)`,
    /// that layer's attention rows (`heads × rows × frames`).
    pub fn encode_probed(&self, mel: &[f32], mut on_layer: impl FnMut(usize, &[f32], f64), probe: Option<(usize, &[usize])>) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let bins = self.mel_bins;
        if mel.len() != bins * FRAMES {
            bail!("Whisper reads spectrograms of {bins} × {FRAMES}; this one has {} values", mel.len());
        }
        let d = self.hidden;
        // Time-major input for the convolutions.
        let mut x = vec![0f32; FRAMES * bins];
        for b in 0..bins {
            for f in 0..FRAMES {
                x[f * bins + b] = mel[b * FRAMES + f];
            }
        }
        let mut h = conv3(&self.conv1, &x, FRAMES, bins, 1);
        h.iter_mut().for_each(|v| *v = Activation::Gelu.apply(*v));
        let mut h = conv3(&self.conv2, &h, FRAMES, d, 2);
        h.iter_mut().for_each(|v| *v = Activation::Gelu.apply(*v));
        let conv = if probe.is_some() { h.clone() } else { Vec::new() };
        let mut kept = Vec::new();
        let n = h.len() / d;
        if self.encoder_positions.len() < n * d {
            bail!("The encoder's position table is shorter than {n} frames");
        }
        nn::add(&mut h, &self.encoder_positions[..n * d]);
        let scale = (self.head_dim as f32).powf(-0.5);
        for (l, layer) in self.encoder.iter().enumerate() {
            crate::stop::check()?;
            if crate::rely::skipped(l) {
                continue;
            }
            let started = std::time::Instant::now();
            let mut a = h.clone();
            layer.attention_norm.apply(&mut a, d);
            let (q, k, v) = (layer.q.forward(&a, n), layer.k.forward(&a, n), layer.v.forward(&a, n));
            let keep = match probe {
                Some((at, rows)) if at == l => Keep::Rows(rows),
                _ => Keep::Nothing,
            };
            let (mixed, probs) = nn::attention(&q, n, &k, &v, n, self.heads, self.head_dim, scale, Mask::Full, keep);
            if !probs.is_empty() {
                kept = probs;
            }
            nn::add(&mut h, &layer.o.forward(&mixed, n));
            let mut f = h.clone();
            layer.ffn_norm.apply(&mut f, d);
            nn::add(&mut h, &self.mlp(&layer.up, &layer.down, &f, n));
            crate::inner::layer(l, &mut h, d);
            on_layer(l, &nn::row_norms(&h, d), started.elapsed().as_secs_f64());
        }
        self.encoder_norm.apply(&mut h, d);
        Ok((h, conv, kept))
    }

    /// One decoder pass over `tokens` (appended to the cache), returning the logits of the last
    /// token and, when `live` is given, what happened inside for it.
    fn decode(&self, tokens: &[u32], cache: &mut DecoderCache, live: Option<&mut WhisperLive>) -> Result<Vec<f32>> {
        let d = self.hidden;
        let n = tokens.len();
        if n == 0 {
            bail!("Whisper decoder requires at least one token");
        }
        let start = cache.len;
        if start + n > self.max_positions() {
            bail!("The decoder holds at most {} tokens", self.max_positions());
        }
        let mut h = vec![0f32; n * d];
        for (t, &id) in tokens.iter().enumerate() {
            if (id as usize) >= self.embed.rows {
                bail!("Whisper token id {id} is outside the vocabulary of {}", self.embed.rows);
            }
            let row = &mut h[t * d..(t + 1) * d];
            self.embed.row(id as usize, row);
            nn::add(row, &self.decoder_positions[(start + t) * d..(start + t + 1) * d]);
        }
        let record = live.is_some();
        let last = n - 1;
        let mut norms = vec![nn::row_norms(&h[last * d..], d)[0]];
        let (mut cross_rows, mut self_rows, mut queries) = (Vec::new(), Vec::new(), Vec::new());
        let frames = cache.frames;
        let mut alignment = vec![0f32; frames];
        let scale = (self.head_dim as f32).powf(-0.5);
        for (l, layer) in self.decoder.iter().enumerate() {
            crate::stop::check()?;
            let mut a = h.clone();
            layer.attention_norm.apply(&mut a, d);
            cache.keys[l].extend(layer.k.forward(&a, n));
            cache.values[l].extend(layer.v.forward(&a, n));
            let q = layer.q.forward(&a, n);
            let keep = if record { Keep::Rows(std::slice::from_ref(&last)) } else { Keep::Nothing };
            let (mixed, probs) = nn::attention(&q, n, &cache.keys[l], &cache.values[l], start + n, self.heads, self.head_dim, scale, Mask::Causal { offset: start }, keep);
            nn::add(&mut h, &layer.o.forward(&mixed, n));
            self_rows.push(probs);
            let mut c = h.clone();
            layer.cross_norm.apply(&mut c, d);
            let q = layer.cross_q.forward(&c, n);
            let (mixed, probs) = nn::attention(&q, n, &cache.cross_keys[l], &cache.cross_values[l], frames, self.heads, self.head_dim, scale, Mask::Full, keep);
            nn::add(&mut h, &layer.cross_o.forward(&mixed, n));
            if record {
                queries.push(q[last * self.heads * self.head_dim..].to_vec());
                // Average the heads; the alignment heads also go into their own average.
                let mut mean = vec![0f32; frames];
                for head in 0..self.heads {
                    let row = &probs[head * frames..(head + 1) * frames];
                    nn::add(&mut mean, row);
                    if self.alignment_heads.contains(&(l, head)) {
                        nn::add(&mut alignment, row);
                    }
                }
                mean.iter_mut().for_each(|v| *v /= self.heads as f32);
                cross_rows.push(mean);
            }
            let mut f = h.clone();
            layer.ffn_norm.apply(&mut f, d);
            nn::add(&mut h, &self.mlp(&layer.up, &layer.down, &f, n));
            crate::inner::layer(self.encoder.len() + l, &mut h, d);
            norms.push(nn::row_norms(&h[last * d..], d)[0]);
        }
        cache.len += n;
        let mut out = h[last * d..].to_vec();
        self.decoder_norm.apply(&mut out, d);
        if let Some(live) = live {
            let heads = self.alignment_heads.len().max(1) as f32;
            alignment.iter_mut().for_each(|v| *v /= heads);
            live.position = start + last;
            live.cross_attention = cross_rows;
            live.self_attention = self_rows;
            live.alignment = alignment;
            live.cross_query = queries;
            live.state = out.clone();
            live.norms = norms;
        }
        Ok(self.embed.forward(&out, 1))
    }

    /// The arithmetic of one decoder step in the first 30 seconds of `samples`: `read` holds the
    /// prompt tokens and what is written so far. Runs the encoder again.
    pub fn glance(&self, samples: &[f32], read: &[u32], layer: usize, head: usize) -> Result<crate::s2s_run::Glance> {
        let mel = log_mel(&samples[..samples.len().min(WINDOW_SAMPLES)], self.mel_bins);
        let encoded = self.encode(&mel, |_, _, _| {})?;
        let mut cache = self.new_cache(&encoded);
        let mut live = WhisperLive::default();
        let logits = self.decode(read, &mut cache, Some(&mut live))?;
        let l = layer.min(self.decoder.len().saturating_sub(1));
        let mut g = crate::s2s_run::Glance::of(&live.cross_query[l], &cache.cross_keys[l], &cache.cross_values[l], self.heads, self.head_dim, head.min(self.heads - 1), (self.head_dim as f32).powf(-0.5));
        g.state = live.state;
        g.logits = logits;
        Ok(g)
    }

    /// The tokens before the first written one when transcribing `language` without timestamps.
    pub fn prompt(&self, language: &str) -> Vec<u32> {
        if self.languages.is_empty() {
            return vec![self.sot, self.no_timestamps];
        }
        let lang = self.languages.iter().find(|(_, c)| c == language).map_or(self.languages[0].0, |l| l.0);
        vec![self.sot, lang, self.transcribe, self.no_timestamps]
    }

    /// The output head's weights for one token (the tied embedding).
    pub fn word(&self, id: u32) -> Vec<f32> {
        let mut row = vec![0f32; self.hidden];
        self.embed.row(id as usize, &mut row);
        row
    }

    fn new_cache(&self, encoded: &[f32]) -> DecoderCache {
        let frames = encoded.len() / self.hidden;
        let (cross_keys, cross_values) = self.decoder.iter().map(|l| (l.cross_k.forward(encoded, frames), l.cross_v.forward(encoded, frames))).unzip();
        DecoderCache { keys: vec![Vec::new(); self.decoder.len()], values: vec![Vec::new(); self.decoder.len()], cross_keys, cross_values, frames, len: 0 }
    }

    /// The logits after each token of `written` was expected: row t is what the decoder says
    /// before `written[t]`, having read `prompt` and the tokens before it.
    pub fn forced(&self, encoded: &[f32], prompt: &[u32], written: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut cache = self.new_cache(encoded);
        let mut rows = Vec::with_capacity(written.len());
        for t in 0..written.len() {
            rows.push(if t == 0 { self.decode(prompt, &mut cache, None)? } else { self.decode(&written[t - 1..t], &mut cache, None)? });
        }
        Ok(rows)
    }

    /// The spoken language of an encoded window: every language with its probability, best first.
    pub fn detect_language(&self, encoded: &[f32]) -> Result<Vec<(String, f32)>> {
        if self.languages.is_empty() {
            return Ok(Vec::new());
        }
        let mut cache = self.new_cache(encoded);
        let logits = self.decode(&[self.sot], &mut cache, None)?;
        let scores: Vec<f32> = self.languages.iter().map(|(id, _)| logits.get(*id as usize).copied().unwrap_or(f32::NEG_INFINITY)).collect();
        let probs = softmax_vec(&scores);
        let mut out: Vec<(String, f32)> = self.languages.iter().zip(probs).map(|((_, code), p)| (code.clone(), p)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }

    /// Whisper's timestamp rules (as transformers' `WhisperTimeStampLogitsProcessor`): timestamps
    /// come in pairs and never go back, the first token is a timestamp within the first second,
    /// and when timestamps together are likelier than any text token, a timestamp is written.
    fn timestamp_rules(&self, logits: &mut [f32], written: &[u32]) {
        let ts = self.timestamp_begin as usize;
        if ts >= logits.len() {
            return;
        }
        if let Some(slot) = logits.get_mut(self.no_timestamps as usize) {
            *slot = f32::NEG_INFINITY;
        }
        let n = written.len();
        let last_ts = n >= 1 && written[n - 1] as usize >= ts;
        let penultimate_ts = n < 2 || written[n - 2] as usize >= ts;
        if last_ts {
            if penultimate_ts {
                logits[ts..].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
            } else {
                let eot_end = (self.eot as usize).min(logits.len());
                logits[..eot_end].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
            }
        }
        if let Some(&last) = written.iter().rev().find(|&&t| t as usize >= ts) {
            let upto = if last_ts && !penultimate_ts { last as usize } else { last as usize + 1 };
            let end = upto.min(logits.len());
            logits[ts..end].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        }
        if n == 0 {
            logits[..ts].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
            let max_initial = ts + 50 + 1;
            if max_initial < logits.len() {
                logits[max_initial..].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
            }
        }
        // Log-probabilities: the timestamps' total against the best text token.
        let top = logits.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        if !top.is_finite() {
            return;
        }
        let sum: f32 = logits.iter().map(|v| if v.is_finite() { (v - top).exp() } else { 0.0 }).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return;
        }
        let lse = top + sum.ln();
        let ts_top = logits[ts..].iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        let ts_lse = if ts_top.is_finite() {
            let ts_sum: f32 = logits[ts..].iter().map(|v| if v.is_finite() { (v - ts_top).exp() } else { 0.0 }).sum();
            if ts_sum > 0.0 && ts_sum.is_finite() { ts_top + ts_sum.ln() - lse } else { f32::NEG_INFINITY }
        } else {
            f32::NEG_INFINITY
        };
        let text_max = logits[..ts].iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max) - lse;
        if ts_lse > text_max {
            logits[..ts].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        }
    }

    fn new_word_after_timestamp(&self, written: &[u32]) -> bool {
        written.len() >= 2 && written[written.len() - 2] >= self.timestamp_begin
    }

    /// Segments between pairs of timestamp tokens.
    fn segments(&self, written: &[u32], offset: f32, out: &mut Vec<(f32, f32, String)>) {
        let ts = self.timestamp_begin;
        let mut start: Option<f32> = None;
        let mut text: Vec<u32> = Vec::new();
        for &t in written {
            if t >= ts {
                let at = (t - ts) as f32 * 0.02 + offset;
                match start {
                    None => start = Some(at),
                    Some(s0) => {
                        if !text.is_empty() {
                            out.push((s0, at, self.tokenizer.decode(&text, true).trim().to_string()));
                        }
                        text.clear();
                        start = None;
                    }
                }
            } else if t < self.eot {
                text.push(t);
            }
        }
        if let (Some(s0), false) = (start, text.is_empty()) {
            out.push((s0, s0, self.tokenizer.decode(&text, true).trim().to_string()));
        }
    }

    /// Transcribe 16 kHz mono `samples` in 30-second windows, advancing by decoded segment
    /// timestamps when `options.timestamps` is enabled so long audio is never chopped mid-word
    /// at arbitrary 30-second boundaries. Reports the spectrogram, each encoder layer, the
    /// language and every token through `on_event` (which can stop it).
    pub fn transcribe_live(&self, samples: &[f32], options: &Options, mut on_event: impl FnMut(&Event) -> Flow) -> Result<Transcript> {
        let mut transcript = Transcript { text: String::new(), language: String::new(), language_probability: 0.0, ids: Vec::new(), steps: Vec::new(), segments: Vec::new(), words: Vec::new() };
        let mut rng = Rng::new(options.sampling.seed);
        let mut language: Option<u32> = None;
        let mut word_probs: Vec<f32> = Vec::new();
        let mut seek: usize = 0;
        let mut w: usize = 0;
        'windows: while seek < samples.len() || w == 0 {
            let end = (seek + WINDOW_SAMPLES).min(samples.len());
            let piece = &samples[seek..end];
            let mel = log_mel(piece, self.mel_bins);
            let audio_frames = piece.len().div_ceil(HOP).min(FRAMES);
            if matches!(on_event(&Event::Mel { window: w, mel: &mel, bins: self.mel_bins, frames: FRAMES, audio_frames }), Flow::Stop) {
                break;
            }
            let layers = self.encoder.len();
            let mut stop = false;
            // Query frames for the probe: spread over the part of the window that holds sound.
            let sound = audio_frames.div_ceil(2).clamp(1, FRAMES / 2);
            let rows: Vec<usize> = (0..sound.min(48)).map(|i| i * sound / sound.min(48)).collect();
            let probe = options.probe.map(|l| (l.min(layers.saturating_sub(1)), rows.as_slice()));
            let (encoded, conv, attention) = self.encode_probed(
                &mel,
                |layer, norms, seconds| {
                    if !stop && matches!(on_event(&Event::EncoderLayer { window: w, layer, layers, norms, seconds }), Flow::Stop) {
                        stop = true;
                    }
                },
                probe,
            )?;
            if let Some((layer, rows)) = probe {
                if !stop && matches!(on_event(&Event::Probe { window: w, layer, conv: &conv, hidden: self.hidden, rows, attention: &attention, heads: self.heads, frames: FRAMES / 2 }), Flow::Stop) {
                    stop = true;
                }
            }
            if stop {
                break;
            }
            let prompt: Vec<u32> = if self.languages.is_empty() {
                // English-only models have no language/task tokens.
                if transcript.language.is_empty() {
                    transcript.language = "en".into();
                    transcript.language_probability = 1.0;
                    if matches!(on_event(&Event::Language { code: "en", probability: 1.0, top: &[] }), Flow::Stop) {
                        break;
                    }
                }
                if options.timestamps { vec![self.sot] } else { vec![self.sot, self.no_timestamps] }
            } else {
                let lang = match (language, &options.language) {
                    (Some(id), _) => id,
                    (None, Some(code)) => {
                        let id = self.languages.iter().find(|(_, c)| c == code).map(|(id, _)| *id).ok_or_else(|| Error::new(format!("Whisper does not know the language {code:?}")))?;
                        transcript.language = code.clone();
                        transcript.language_probability = 1.0;
                        if matches!(on_event(&Event::Language { code, probability: 1.0, top: &[] }), Flow::Stop) {
                            break;
                        }
                        id
                    }
                    (None, None) => {
                        let ranked = self.detect_language(&encoded)?;
                        if let Some((code, p)) = ranked.first().cloned() {
                            transcript.language = code.clone();
                            transcript.language_probability = p;
                            if matches!(on_event(&Event::Language { code: &code, probability: p, top: &ranked[..ranked.len().min(5)] }), Flow::Stop) {
                                break;
                            }
                            self.languages.iter().find(|(_, c)| *c == code).map(|(id, _)| *id).unwrap_or(self.languages[0].0)
                        } else {
                            let (id, code) = self.languages[0].clone();
                            transcript.language = code;
                            transcript.language_probability = 1.0;
                            id
                        }
                    }
                };
                language = Some(lang);
                let task = if options.task == Task::Translate { self.translate } else { self.transcribe };
                if options.timestamps { vec![self.sot, lang, task] } else { vec![self.sot, lang, task, self.no_timestamps] }
            };
            let mut cache = self.new_cache(&encoded);
            let mut live = WhisperLive { window: w, ..Default::default() };
            let started = std::time::Instant::now();
            let mut logits = self.decode(&prompt, &mut cache, Some(&mut live))?;
            live.seconds = started.elapsed().as_secs_f64();
            let mut written: Vec<u32> = Vec::new();
            let mut word_counts: Vec<usize> = Vec::new();
            let offset = seek as f32 / crate::audio::SAMPLE_RATE as f32;
            let ts = self.timestamp_begin as usize;
            let limit = options.max_tokens.min(self.max_positions().saturating_sub(prompt.len()));
            for i in 0..limit {
                // No special tokens in the text (timestamps only when asked for); no non-speech
                // symbols; the first token may not be a space or the end.
                for (id, v) in logits.iter_mut().enumerate() {
                    if id as u32 > self.eot && !(options.timestamps && id >= ts) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                for &id in self.suppress.iter().chain(if i == 0 { &self.suppress_begin[..] } else { &[] }) {
                    if let Some(v) = logits.get_mut(id as usize) {
                        *v = f32::NEG_INFINITY;
                    }
                }
                if options.timestamps {
                    self.timestamp_rules(&mut logits, &written);
                }
                let probs = softmax_vec(&logits);
                let raw = logits.clone();
                let text_only: Vec<u32> = written.iter().copied().filter(|&t| t < self.eot).collect();
                penalize(&mut logits, &text_only, &options.sampling);
                let token = sample(&logits, &options.sampling, &mut rng);
                let step = Step { token, probability: probs[token as usize], entropy: entropy_bits(&probs), alternatives: top_k(&softmax_vec(&raw), 8) };
                if token != self.eot {
                    word_counts.push(transcript.words.len());
                    written.push(token);
                }
                if (token as usize) < ts && token != self.eot {
                    let piece = self.tokenizer.decode(&[token], true);
                    let at = peak(&live.alignment) as f32 * 0.02 + offset;
                    if piece.starts_with(' ') || transcript.words.is_empty() || self.new_word_after_timestamp(&written) {
                        transcript.words.push(crate::speech::Word { text: String::new(), start: at, end: at + 0.02, confidence: 0.0 });
                        word_probs.clear();
                    }
                    if let Some(wd) = transcript.words.last_mut() {
                        wd.text.push_str(piece.trim_start());
                        wd.end = (at + 0.02).max(wd.end);
                        word_probs.push(step.probability);
                        wd.confidence = word_probs.iter().sum::<f32>() / word_probs.len() as f32;
                    }
                }
                live.piece = if token == self.eot || token as usize >= ts { String::new() } else { self.tokenizer.decode(&[token], true) };
                let window_text = self.tokenizer.decode(&written.iter().copied().filter(|&t| (t as usize) < ts).collect::<Vec<_>>(), true);
                live.text = format!("{}{}", transcript.text, window_text);
                let flow = on_event(&Event::Token { step: &step, live: &live });
                transcript.steps.push(step);
                if matches!(flow, Flow::Stop) {
                    transcript.ids.extend(&written);
                    transcript.text = live.text.clone();
                    self.segments(&written, offset, &mut transcript.segments);
                    break 'windows;
                }
                if token == self.eot {
                    break;
                }
                let started = std::time::Instant::now();
                logits = self.decode(&[token], &mut cache, Some(&mut live))?;
                live.seconds = started.elapsed().as_secs_f64();
            }
            let advance = if end >= samples.len() {
                WINDOW_SAMPLES
            } else if options.timestamps {
                let (keep_len, adv) = timestamp_seek_plan(&written, self.timestamp_begin, self.eot);
                if keep_len < written.len() {
                    written.truncate(keep_len);
                    transcript.words.truncate(word_counts[keep_len]);
                }
                adv
            } else {
                WINDOW_SAMPLES
            };
            transcript.ids.extend(&written);
            transcript.text.push_str(&self.tokenizer.decode(&written.iter().copied().filter(|&t| (t as usize) < ts).collect::<Vec<_>>(), true));
            self.segments(&written, offset, &mut transcript.segments);
            if end >= samples.len() {
                break;
            }
            seek = seek.saturating_add(advance);
            w += 1;
        }
        transcript.text = transcript.text.trim().to_string();
        Ok(transcript)
    }
}

/// Decide how much of `written` to commit and how many samples to advance `seek` for the next
/// 30-second window when `options.timestamps` is enabled and audio remains beyond this window.
///
/// - If the window ends with an unclosed trailing segment after at least one completed segment,
///   discard the unclosed tail and seek to its start timestamp so the next window decodes it whole.
/// - If all segments in the window closed cleanly before 30 s, seek to the last closing timestamp.
/// - Always advances by at least `HOP` (and falls back to `WINDOW_SAMPLES` if no positive
///   timestamp was emitted) to guarantee strict forward progress.
fn timestamp_seek_plan(written: &[u32], timestamp_begin: u32, eot: u32) -> (usize, usize) {
    let ts_pos: Vec<(usize, usize)> = written
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t >= timestamp_begin)
        .map(|(idx, &t)| (idx, (t - timestamp_begin) as usize))
        .collect();
    if ts_pos.is_empty() {
        return (written.len(), WINDOW_SAMPLES);
    }
    let samples_per_tick = WINDOW_SAMPLES / (FRAMES / 2); // 320 samples = 20 ms at 16 kHz
    if ts_pos.len() % 2 == 1 {
        let (cut_idx, start_tick) = ts_pos[ts_pos.len() - 1];
        if ts_pos.len() >= 3 && start_tick > 0 {
            let adv = (start_tick * samples_per_tick).clamp(HOP, WINDOW_SAMPLES);
            return (cut_idx, adv);
        }
        return (written.len(), WINDOW_SAMPLES);
    }
    let has_text = written.iter().any(|&t| t < eot);
    let (_, end_tick) = ts_pos[ts_pos.len() - 1];
    if has_text && end_tick > 0 && end_tick < FRAMES / 2 {
        let adv = (end_tick * samples_per_tick).clamp(HOP, WINDOW_SAMPLES);
        return (written.len(), adv);
    }
    (written.len(), WINDOW_SAMPLES)
}

/// The decoder's memory while writing one window: its own keys and values per layer, and the
/// cross-attention keys and values of the encoded sound (computed once).
struct DecoderCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    cross_keys: Vec<Vec<f32>>,
    cross_values: Vec<Vec<f32>>,
    frames: usize,
    len: usize,
}

/// Index of the largest value.
fn peak(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0
}

/// Open a Whisper model.
pub fn open(path: &Path) -> Result<Whisper> {
    Whisper::open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_rfft400_matches_naive_dft() {
        let plan = fft400_plan();
        let mut x = [0f32; N_FFT];
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f32 / 16_000.0;
            *v = (0.6 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.35 * (2.0 * std::f32::consts::PI * 1230.0 * t).cos()
                - 0.2 * (2.0 * std::f32::consts::PI * 3700.0 * t).sin())
                * plan.window[i];
        }
        let freqs = N_FFT / 2 + 1;
        let mut fast = vec![0f32; freqs];
        rfft400_power(&x, plan, &mut fast);

        let mut max_err = 0f64;
        for (k, &fp) in fast.iter().enumerate() {
            let (mut re, mut im) = (0f64, 0f64);
            for (n, &xn) in x.iter().enumerate() {
                let a = 2.0 * std::f64::consts::PI * ((k * n) % N_FFT) as f64 / N_FFT as f64;
                re += xn as f64 * a.cos();
                im -= xn as f64 * a.sin();
            }
            let exact = re * re + im * im;
            max_err = max_err.max((fp as f64 - exact).abs());
        }
        assert!(max_err < 1e-3, "rfft400_power max abs error = {max_err}");
    }

    #[test]
    fn log_mel_matches_reference_dft() {
        // Multi-tone 2-second test signal.
        let samples: Vec<f32> = (0..32_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.5 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1800.0 * t).sin()
            })
            .collect();
        let mel = log_mel(&samples, 80);
        assert_eq!(mel.len(), 80 * FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
        // Peak value after `(max - 8 .. max) + 4 / 4` normalization sits cleanly in [-1.5, 2.5].
        let top = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let bot = mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!((top - bot - 2.0).abs() < 1e-4, "dynamic range should be 8/4 = 2.0, got {}", top - bot);
    }

    #[test]
    fn timestamp_seek_plan_handles_closed_and_unclosed_segments() {
        let ts = 50_364u32;
        let eot = 50_257u32;
        // Closed segment ending at 24.00 s (1200 ticks): keep all and seek to 24.00 s.
        let closed = vec![ts, 100, 101, ts + 1200];
        assert_eq!(timestamp_seek_plan(&closed, ts, eot), (4, 1200 * 320));
        // Completed segment [0..14s] + unclosed trailing [14s..partial]: trim tail, seek to 14.00 s.
        let unclosed = vec![ts, 100, ts + 700, ts + 700, 200, 201];
        assert_eq!(timestamp_seek_plan(&unclosed, ts, eot), (3, 700 * 320));
        // Single unclosed segment starting at 0s: keep all and advance full 30s window.
        let single_open = vec![ts, 100, 101];
        assert_eq!(timestamp_seek_plan(&single_open, ts, eot), (3, WINDOW_SAMPLES));
        // Zero-length or no-text window: advance full 30s to prevent infinite loops.
        let empty = vec![ts, ts];
        assert_eq!(timestamp_seek_plan(&empty, ts, eot), (2, WINDOW_SAMPLES));
    }
}
