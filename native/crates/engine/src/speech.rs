//! Self-supervised speech encoders that read the raw waveform: wav2vec 2.0, HuBERT and WavLM,
//! with a CTC head (speech recognition, one character per 20 ms frame), a sequence-classification
//! head (labels from `id2label`) or none (embeddings).
//!
//! The waveform is normalised to zero mean and unit variance, a stack of 1-D convolutions turns
//! every 320 samples (20 ms at 16 kHz) into one frame, a convolution over 128 frames adds where
//! each frame is, and a transformer encoder mixes the frames. WavLM adds a gated relative position
//! bias to the attention. Weights are read from transformers safetensors / PyTorch folders.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::nn::{self, Keep, Mask};
use crate::ops::{Activation, Norm};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Wav2Vec2,
    Hubert,
    WavLm,
}

impl Arch {
    pub fn name(self) -> &'static str {
        match self {
            Arch::Wav2Vec2 => "wav2vec 2.0",
            Arch::Hubert => "HuBERT",
            Arch::WavLm => "WavLM",
        }
    }
}

/// What sits on top of the encoder.
pub enum Head {
    /// Connectionist temporal classification: a character (or blank) per frame.
    Ctc { vocab: Vec<String>, blank: u32, delimiter: Option<u32>, lower: bool, linear: Linear },
    /// Mean-pooled sequence classification.
    Classify { labels: Vec<String>, projector: Linear, classifier: Linear, layer_weights: Option<Vec<f32>> },
    /// No head: the mean of the last layer is the embedding.
    Features,
}

enum ConvNorm {
    None,
    /// GroupNorm with one group per channel: each channel normalised over time (first layer only).
    Group(Vec<f32>, Vec<f32>),
    /// LayerNorm over the channels of each frame.
    Layer(Norm),
}

struct ConvLayer {
    weight: Linear,
    kernel: usize,
    stride: usize,
    norm: ConvNorm,
}

pub(crate) struct Gate {
    /// head_dim → 8.
    pub(crate) linear: Linear,
    /// One constant per head.
    pub(crate) constant: Vec<f32>,
}

pub(crate) struct Layer {
    pub(crate) q: Linear,
    pub(crate) k: Linear,
    pub(crate) v: Linear,
    pub(crate) o: Linear,
    pub(crate) attn_norm: Norm,
    pub(crate) up: Linear,
    pub(crate) down: Linear,
    pub(crate) ffn_norm: Norm,
    pub(crate) gate: Option<Gate>,
}

pub struct Speech {
    pub folder: PathBuf,
    pub arch: Arch,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    conv: Vec<ConvLayer>,
    pub conv_dim: usize,
    proj_norm: Option<Norm>,
    proj: Linear,
    /// Positional convolution: hidden × (hidden / groups) × kernel, bias.
    pos_weight: Vec<f32>,
    pos_bias: Vec<f32>,
    pos_kernel: usize,
    pos_groups: usize,
    enc_norm: Norm,
    /// Pre-norm layers with the encoder norm at the end (large "lv60" models).
    pub stable: bool,
    pub(crate) layers: Vec<Layer>,
    /// WavLM: relative position embedding (buckets × heads), bucket count, largest distance.
    pub(crate) rel: Option<(Vec<f32>, usize, usize)>,
    pub(crate) act: Activation,
    feat_act: Activation,
    pub head: Head,
    pub normalize: bool,
    pub sample_rate: u32,
    pub model_type: String,
}

/// One forward pass.
#[derive(Default, Clone)]
pub struct Output {
    /// Frames after the convolution stack.
    pub frames: usize,
    /// The convolution stack's output, `frames × conv_dim`.
    pub features: Vec<f32>,
    /// As transformers lists them: the encoder input, then each layer's output (before the
    /// final norm of pre-norm models), each `frames × hidden`.
    pub hidden_states: Vec<Vec<f32>>,
    /// CTC: `frames × vocab`; classification: one row of class scores; none: empty.
    pub logits: Vec<f32>,
    pub classes: usize,
    /// Mean of the last layer over time (the embedding), or the classifier's pooled projection.
    pub pooled: Vec<f32>,
    /// Per layer, when asked: `heads × rows × frames` attention for the probed query frames.
    pub attention: Vec<Vec<f32>>,
}

/// A recognised word and when it was said.
#[derive(Debug, Clone)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
    /// Mean probability of its characters.
    pub confidence: f32,
}

/// Greedy CTC decoding with every frame's choice kept.
#[derive(Debug, Clone, Default)]
pub struct Ctc {
    pub text: String,
    /// The most likely token at each frame (blank included).
    pub frame_ids: Vec<u32>,
    pub frame_probs: Vec<f32>,
    pub words: Vec<Word>,
}

fn int(c: &Json, k: &str) -> Option<usize> {
    c.get(k).and_then(Json::as_i64).map(|v| v as usize)
}
fn ints(c: &Json, k: &str) -> Vec<usize> {
    c.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as usize).collect()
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
fn ln(s: &dyn Source, base: &str, eps: f32) -> Result<Norm> {
    nn::layer_norm(s, &format!("{base}.weight"), &format!("{base}.bias"), eps)
}

/// A weight stored plainly or with weight normalisation over dimension `dim` (g × v / ‖v‖), in
/// either the old (`weight_g`/`weight_v`) or the parametrization layout. Returns the weight and
/// its shape.
pub(crate) fn weight_norm(s: &dyn Source, base: &str, dim: usize) -> Result<(Vec<f32>, Vec<usize>)> {
    let plain = format!("{base}.weight");
    if has(s, &plain) {
        let shape = s.info(&plain)?.shape.iter().map(|&v| v as usize).collect();
        return Ok((floats(s, &plain)?, shape));
    }
    let (g, v) = if has(s, &format!("{base}.weight_g")) {
        (format!("{base}.weight_g"), format!("{base}.weight_v"))
    } else {
        (format!("{base}.parametrizations.weight.original0"), format!("{base}.parametrizations.weight.original1"))
    };
    let shape: Vec<usize> = s.info(&v)?.shape.iter().map(|&x| x as usize).collect();
    let (gv, mut vv) = (floats(s, &g)?, floats(s, &v)?);
    // Index of each element along `dim`.
    let inner: usize = shape[dim + 1..].iter().product();
    let n = shape[dim];
    let mut norms = vec![0f64; n];
    for (i, x) in vv.iter().enumerate() {
        norms[(i / inner) % n] += (*x as f64) * (*x as f64);
    }
    for (i, x) in vv.iter_mut().enumerate() {
        let d = (i / inner) % n;
        *x = (*x as f64 * gv[d] as f64 / norms[d].sqrt()) as f32;
    }
    Ok((vv, shape))
}

/// A 1-D convolution over time-major input (`frames × cin`), weight `(out, cin, k)` as a matrix
/// with columns `c·k + j`, zero padding `pad` each side. Returns `(out_frames × out, out_frames)`.
pub(crate) fn conv1d(x: &[f32], frames: usize, cin: usize, w: &Linear, k: usize, stride: usize, pad: usize, dilation: usize) -> (Vec<f32>, usize) {
    let span = dilation * (k - 1) + 1;
    if frames + 2 * pad < span {
        return (Vec::new(), 0);
    }
    let out_frames = (frames + 2 * pad - span) / stride + 1;
    let cout = w.rows;
    let mut out = vec![0f32; out_frames * cout];
    // Gathered windows in blocks, so long recordings do not need one huge matrix.
    let block = (4_000_000 / (cin * k).max(1)).clamp(1, out_frames.max(1));
    let mut cols = vec![0f32; block * cin * k];
    let mut t0 = 0;
    while t0 < out_frames {
        let n = block.min(out_frames - t0);
        let cols = &mut cols[..n * cin * k];
        cols.iter_mut().for_each(|v| *v = 0.0);
        for t in 0..n {
            let row = &mut cols[t * cin * k..(t + 1) * cin * k];
            for j in 0..k {
                let src = ((t0 + t) * stride + j * dilation) as isize - pad as isize;
                if src < 0 || src as usize >= frames {
                    continue;
                }
                let input = &x[src as usize * cin..(src as usize + 1) * cin];
                for (c, &v) in input.iter().enumerate() {
                    row[c * k + j] = v;
                }
            }
        }
        let y = w.forward(cols, n);
        out[t0 * cout..(t0 + n) * cout].copy_from_slice(&y);
        t0 += n;
    }
    (out, out_frames)
}

/// A grouped 1-D convolution (`groups` equal channel groups, stride 1), weight
/// `(cout, cin / groups, k)` flat; the output keeps `frames` frames (the extra one an even
/// kernel makes is dropped, as transformers' `SamePad`).
fn grouped_conv(x: &[f32], frames: usize, ch: usize, weight: &[f32], bias: &[f32], k: usize, groups: usize) -> Vec<f32> {
    let cg = ch / groups;
    let pad = k / 2;
    let mut out = vec![0f32; frames * ch];
    for g in 0..groups {
        let mut cols = vec![0f32; frames * cg * k];
        for t in 0..frames {
            let row = &mut cols[t * cg * k..(t + 1) * cg * k];
            for j in 0..k {
                let src = (t + j) as isize - pad as isize;
                if src < 0 || src as usize >= frames {
                    continue;
                }
                let base = src as usize * ch + g * cg;
                for c in 0..cg {
                    row[c * k + j] = x[base + c];
                }
            }
        }
        let wg = &weight[g * cg * cg * k..(g + 1) * cg * cg * k];
        let y = nn::matmul_nt(&cols, frames, cg * k, wg, cg);
        for t in 0..frames {
            for c in 0..cg {
                out[t * ch + g * cg + c] = y[t * cg + c] + bias.get(g * cg + c).copied().unwrap_or(0.0);
            }
        }
    }
    out
}

/// wav2vec 2.0's input normalisation: zero mean, unit variance (`1e-7` added to the variance).
pub fn normalize(samples: &[f32]) -> Vec<f32> {
    let n = samples.len().max(1) as f64;
    let mean = samples.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = samples.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let scale = 1.0 / (var + 1e-7).sqrt();
    samples.iter().map(|&v| ((v as f64 - mean) * scale) as f32).collect()
}

/// WavLM's relative position buckets (bidirectional, log-spaced beyond half the buckets).
fn bucket(rel: isize, buckets: usize, max_distance: usize) -> usize {
    let half = buckets / 2;
    let mut b = if rel > 0 { half } else { 0 };
    let r = rel.unsigned_abs();
    let exact = half / 2;
    if r < exact {
        b += r;
    } else {
        let large = ((r as f32 / exact as f32).ln() / (max_distance as f32 / exact as f32).ln() * (half - exact) as f32) as usize;
        b += (exact + large).min(half - 1);
    }
    b
}

fn read_json(path: &Path) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path).ok()?).ok()
}

/// The model type, from `config.json`, when this folder holds a raw-waveform speech encoder.
pub fn detect(config: &Json) -> Option<Arch> {
    match config.get("model_type").and_then(Json::as_str)? {
        "wav2vec2" => Some(Arch::Wav2Vec2),
        "hubert" => Some(Arch::Hubert),
        "wavlm" => Some(Arch::WavLm),
        _ => None,
    }
}

impl Speech {
    pub fn open(path: &Path) -> Result<Speech> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        Speech::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, c: &Json) -> Result<Speech> {
        let Some(arch) = detect(c) else { bail!("Not a wav2vec 2.0, HuBERT or WavLM model") };
        let model_type = c.get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
        let stem = match arch {
            Arch::Wav2Vec2 => "wav2vec2",
            Arch::Hubert => "hubert",
            Arch::WavLm => "wavlm",
        };
        let p = if has(s, &format!("{stem}.feature_extractor.conv_layers.0.conv.weight")) { format!("{stem}.") } else { String::new() };
        if !has(s, &format!("{p}feature_extractor.conv_layers.0.conv.weight")) {
            bail!("No convolution stack ({p}feature_extractor.conv_layers.0.conv.weight) in the weights");
        }
        let eps = c.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(1e-5) as f32;
        let kernels = ints(c, "conv_kernel");
        let strides = ints(c, "conv_stride");
        let group = c.get("feat_extract_norm").and_then(Json::as_str).unwrap_or("group") == "group";
        let mut conv = Vec::new();
        let mut conv_dim = 0;
        for i in 0.. {
            let b = format!("{p}feature_extractor.conv_layers.{i}");
            if !has(s, &format!("{b}.conv.weight")) {
                break;
            }
            let weight = lin(s, &format!("{b}.conv"))?;
            conv_dim = weight.rows;
            let norm = if group && i == 0 {
                ConvNorm::Group(floats(s, &format!("{b}.layer_norm.weight"))?, floats(s, &format!("{b}.layer_norm.bias"))?)
            } else if !group && has(s, &format!("{b}.layer_norm.weight")) {
                ConvNorm::Layer(ln(s, &format!("{b}.layer_norm"), 1e-5)?)
            } else {
                ConvNorm::None
            };
            let kernel = kernels.get(i).copied().unwrap_or(if i == 0 { 10 } else { 3 });
            conv.push(ConvLayer { weight, kernel, stride: strides.get(i).copied().unwrap_or(2), norm });
        }
        let hidden = int(c, "hidden_size").unwrap_or(768);
        let heads = int(c, "num_attention_heads").unwrap_or(12).max(1);
        let fp = format!("{p}feature_projection");
        let proj_norm = if has(s, &format!("{fp}.layer_norm.weight")) { Some(ln(s, &format!("{fp}.layer_norm"), eps)?) } else { None };
        let proj = lin(s, &format!("{fp}.projection"))?;
        let e = format!("{p}encoder");
        let (pos_weight, pos_shape) = weight_norm(s, &format!("{e}.pos_conv_embed.conv"), 2)?;
        let pos_bias = floats(s, &format!("{e}.pos_conv_embed.conv.bias")).unwrap_or_default();
        let pos_kernel = pos_shape[2];
        let pos_groups = hidden / pos_shape[1].max(1);
        let stable = c.get("do_stable_layer_norm").and_then(Json::as_bool).unwrap_or(false);
        let mut layers = Vec::new();
        let mut rel = None;
        for i in 0.. {
            let b = format!("{e}.layers.{i}");
            if !has(s, &format!("{b}.attention.q_proj.weight")) {
                break;
            }
            let a = format!("{b}.attention");
            let gate = if has(s, &format!("{a}.gru_rel_pos_linear.weight")) {
                Some(Gate { linear: lin(s, &format!("{a}.gru_rel_pos_linear"))?, constant: floats(s, &format!("{a}.gru_rel_pos_const"))? })
            } else {
                None
            };
            if i == 0 && has(s, &format!("{a}.rel_attn_embed.weight")) {
                rel = Some((floats(s, &format!("{a}.rel_attn_embed.weight"))?, int(c, "num_buckets").unwrap_or(320), int(c, "max_bucket_distance").unwrap_or(800)));
            }
            layers.push(Layer {
                q: lin(s, &format!("{a}.q_proj"))?,
                k: lin(s, &format!("{a}.k_proj"))?,
                v: lin(s, &format!("{a}.v_proj"))?,
                o: lin(s, &format!("{a}.out_proj"))?,
                attn_norm: ln(s, &format!("{b}.layer_norm"), eps)?,
                up: lin(s, &format!("{b}.feed_forward.intermediate_dense"))?,
                down: lin(s, &format!("{b}.feed_forward.output_dense"))?,
                ffn_norm: ln(s, &format!("{b}.final_layer_norm"), eps)?,
                gate,
            });
        }
        if layers.is_empty() {
            bail!("The speech encoder has no transformer layers");
        }
        let act_name = |k: &str| Activation::from_name(c.get(k).and_then(Json::as_str).unwrap_or("gelu"));
        let pre = read_json(&folder.join("preprocessor_config.json")).unwrap_or_else(Json::object);
        let normalize = pre.get("do_normalize").and_then(Json::as_bool).unwrap_or(true);
        let sample_rate = pre.get("sampling_rate").and_then(Json::as_i64).unwrap_or(16000) as u32;
        let head = if has(s, "lm_head.weight") {
            let vocab_json = read_json(&folder.join("vocab.json")).unwrap_or_else(Json::object);
            // Multilingual MMS checkpoints keep one vocabulary per language: take English or the first.
            let table = match vocab_json.as_object() {
                Some(items) if items.first().map(|(_, v)| v.as_object().is_some()).unwrap_or(false) => vocab_json.get("eng").or_else(|| items.first().map(|(_, v)| v)).cloned().unwrap_or_else(Json::object),
                _ => vocab_json,
            };
            let linear = lin(s, "lm_head")?;
            let mut vocab = vec![String::new(); linear.rows];
            for (tok, id) in table.as_object().unwrap_or(&[]) {
                if let Some(id) = id.as_i64() {
                    if (id as usize) < vocab.len() {
                        vocab[id as usize] = tok.clone();
                    }
                }
            }
            let tc = read_json(&folder.join("tokenizer_config.json")).unwrap_or_else(Json::object);
            let tok_of = |k: &str, d: &str| tc.get(k).and_then(|v| v.as_str().or_else(|| v.get("content").and_then(Json::as_str))).unwrap_or(d).to_string();
            let pad = tok_of("pad_token", "<pad>");
            let delim = tok_of("word_delimiter_token", "|");
            let find = |t: &str| vocab.iter().position(|v| v == t).map(|i| i as u32);
            let blank = c.get("pad_token_id").and_then(Json::as_i64).map(|v| v as u32).or_else(|| find(&pad)).unwrap_or(0);
            Head::Ctc { blank: find(&pad).unwrap_or(blank), delimiter: find(&delim), lower: tc.get("do_lower_case").and_then(Json::as_bool).unwrap_or(false), vocab, linear }
        } else if has(s, "classifier.weight") && has(s, "projector.weight") {
            let classifier = lin(s, "classifier")?;
            let mut labels: Vec<String> = (0..classifier.rows).map(|i| format!("LABEL_{i}")).collect();
            for (k, v) in c.get("id2label").and_then(Json::as_object).unwrap_or(&[]) {
                if let (Ok(i), Some(name)) = (k.parse::<usize>(), v.as_str()) {
                    if i < labels.len() {
                        labels[i] = name.to_string();
                    }
                }
            }
            let weighted = c.get("use_weighted_layer_sum").and_then(Json::as_bool).unwrap_or(false);
            let layer_weights = if weighted && has(s, "layer_weights") { Some(floats(s, "layer_weights")?) } else { None };
            Head::Classify { labels, projector: lin(s, "projector")?, classifier, layer_weights }
        } else {
            Head::Features
        };
        Ok(Speech {
            folder,
            arch,
            hidden,
            heads,
            head_dim: hidden / heads,
            conv,
            conv_dim,
            proj_norm,
            proj,
            pos_weight,
            pos_bias,
            pos_kernel,
            pos_groups,
            enc_norm: ln(s, &format!("{e}.layer_norm"), eps)?,
            stable,
            layers,
            rel,
            act: act_name("hidden_act"),
            feat_act: act_name("feat_extract_activation"),
            head,
            normalize,
            sample_rate,
            model_type,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Samples per output frame (320 for the usual stack: 20 ms at 16 kHz).
    pub fn hop(&self) -> usize {
        self.conv.iter().map(|c| c.stride).product::<usize>().max(1)
    }

    /// Seconds per frame.
    pub fn frame_seconds(&self) -> f32 {
        self.hop() as f32 / self.sample_rate as f32
    }

    pub fn labels(&self) -> &[String] {
        match &self.head {
            Head::Classify { labels, .. } => labels,
            _ => &[],
        }
    }

    pub fn task(&self) -> &'static str {
        match self.head {
            Head::Ctc { .. } => "ctc",
            Head::Classify { .. } => "classify",
            Head::Features => "features",
        }
    }

    /// The convolution stack over 16 kHz samples: `frames × conv_dim`.
    pub fn features(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let mut x = if self.normalize { normalize(samples) } else { samples.to_vec() };
        let mut frames = x.len();
        let mut ch = 1;
        for layer in &self.conv {
            let (mut y, n) = conv1d(&x, frames, ch, &layer.weight, layer.kernel, layer.stride, 0, 1);
            let cout = layer.weight.rows;
            match &layer.norm {
                ConvNorm::Group(w, b) => {
                    for c in 0..cout {
                        let mean = (0..n).map(|t| y[t * cout + c] as f64).sum::<f64>() / n.max(1) as f64;
                        let var = (0..n).map(|t| (y[t * cout + c] as f64 - mean).powi(2)).sum::<f64>() / n.max(1) as f64;
                        let inv = 1.0 / (var + 1e-5).sqrt();
                        for t in 0..n {
                            let v = &mut y[t * cout + c];
                            *v = ((*v as f64 - mean) * inv) as f32 * w[c] + b[c];
                        }
                    }
                }
                ConvNorm::Layer(norm) => norm.apply(&mut y, cout),
                ConvNorm::None => {}
            }
            y.iter_mut().for_each(|v| *v = self.feat_act.apply(*v));
            x = y;
            frames = n;
            ch = cout;
        }
        (x, frames)
    }

    fn attention(&self, layer: &Layer, x: &[f32], n: usize, base_bias: Option<&[f32]>, rows: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let (h, hd) = (self.heads, self.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        let q = layer.q.forward(x, n);
        let k = layer.k.forward(x, n);
        let v = layer.v.forward(x, n);
        let (Some(gate), Some(bias)) = (&layer.gate, base_bias) else {
            let keep = if rows.is_empty() { Keep::Nothing } else { Keep::Rows(rows) };
            let (mixed, probs) = nn::attention(&q, n, &k, &v, n, h, hd, scale, Mask::Full, keep);
            return (layer.o.forward(&mixed, n), probs);
        };
        // WavLM: each head's bias is scaled by a gate read from that head's slice of the input.
        let mut mixed = vec![0f32; n * h * hd];
        let mut probs = vec![0f32; h * rows.len() * n];
        let mut head_x = vec![0f32; n * hd];
        for head in 0..h {
            for t in 0..n {
                head_x[t * hd..(t + 1) * hd].copy_from_slice(&x[t * h * hd + head * hd..t * h * hd + (head + 1) * hd]);
            }
            let g = gate.linear.forward(&head_x, n);
            let qh: Vec<f32> = (0..n).flat_map(|t| q[t * h * hd + head * hd..t * h * hd + (head + 1) * hd].iter().map(|v| v * scale)).collect();
            let kh: Vec<f32> = (0..n).flat_map(|t| k[t * h * hd + head * hd..t * h * hd + (head + 1) * hd].to_vec()).collect();
            let mut scores = nn::matmul_nt(&qh, n, hd, &kh, n);
            let c = gate.constant.get(head).copied().unwrap_or(1.0);
            for i in 0..n {
                let gr = &g[i * 8..(i + 1) * 8];
                let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
                let a = sig(gr[0] + gr[1] + gr[2] + gr[3]);
                let b = sig(gr[4] + gr[5] + gr[6] + gr[7]);
                let factor = a * (b * c - 1.0) + 2.0;
                let row = &mut scores[i * n..(i + 1) * n];
                for (j, s) in row.iter_mut().enumerate() {
                    *s += factor * bias[(head * n + i) * n + j];
                }
                crate::ops::softmax(row);
            }
            for (r, &query) in rows.iter().enumerate() {
                if query < n {
                    probs[(head * rows.len() + r) * n..(head * rows.len() + r + 1) * n].copy_from_slice(&scores[query * n..(query + 1) * n]);
                }
            }
            for i in 0..n {
                let out = &mut mixed[i * h * hd + head * hd..i * h * hd + (head + 1) * hd];
                for j in 0..n {
                    let p = scores[i * n + j];
                    if p == 0.0 {
                        continue;
                    }
                    let vr = &v[j * h * hd + head * hd..j * h * hd + (head + 1) * hd];
                    for (o, vv) in out.iter_mut().zip(vr) {
                        *o += p * vv;
                    }
                }
            }
        }
        (layer.o.forward(&mixed, n), probs)
    }

    fn ffn(&self, layer: &Layer, x: &[f32], n: usize) -> Vec<f32> {
        let mut mid = layer.up.forward(x, n);
        mid.iter_mut().for_each(|v| *v = self.act.apply(*v));
        layer.down.forward(&mid, n)
    }

    /// Run everything over 16 kHz `samples`. `rows` are query frames whose attention is kept
    /// for every layer; `on_layer(layer, hidden)` after each layer.
    pub fn forward(&self, samples: &[f32], rows: &[usize], mut on_layer: impl FnMut(usize, &[f32])) -> Result<Output> {
        let (features, n) = self.features(samples);
        if n == 0 {
            bail!("The recording is too short for the speech model");
        }
        let d = self.hidden;
        let mut x = features.clone();
        if let Some(norm) = &self.proj_norm {
            norm.apply(&mut x, self.conv_dim);
        }
        let mut x = self.proj.forward(&x, n);
        let mut pos = grouped_conv(&x, n, d, &self.pos_weight, &self.pos_bias, self.pos_kernel, self.pos_groups);
        pos.iter_mut().for_each(|v| *v = self.act.apply(*v));
        nn::add(&mut x, &pos);
        if !self.stable {
            self.enc_norm.apply(&mut x, d);
        }
        let rel_bias = self.rel.as_ref().map(|(table, buckets, max_distance)| {
            let h = self.heads;
            let mut bias = vec![0f32; h * n * n];
            for i in 0..n {
                for j in 0..n {
                    let b = bucket(j as isize - i as isize, *buckets, *max_distance);
                    for head in 0..h {
                        bias[(head * n + i) * n + j] = table[b * h + head];
                    }
                }
            }
            bias
        });
        let rows: Vec<usize> = rows.iter().copied().filter(|&r| r < n).collect();
        let mut out = Output { frames: n, features, ..Default::default() };
        for (i, layer) in self.layers.iter().enumerate() {
            out.hidden_states.push(x.clone());
            crate::stop::check()?;
            if crate::rely::skipped(i) {
                continue;
            }
            if self.stable {
                let mut h = x.clone();
                layer.attn_norm.apply(&mut h, d);
                let (a, probs) = self.attention(layer, &h, n, rel_bias.as_deref(), &rows);
                nn::add(&mut x, &a);
                let mut h = x.clone();
                layer.ffn_norm.apply(&mut h, d);
                let f = self.ffn(layer, &h, n);
                nn::add(&mut x, &f);
                out.attention.push(probs);
            } else {
                let (a, probs) = self.attention(layer, &x, n, rel_bias.as_deref(), &rows);
                nn::add(&mut x, &a);
                layer.attn_norm.apply(&mut x, d);
                let f = self.ffn(layer, &x, n);
                nn::add(&mut x, &f);
                layer.ffn_norm.apply(&mut x, d);
                out.attention.push(probs);
            }
            crate::inner::layer(i, &mut x, d);
            on_layer(i, &x);
        }
        // transformers lists the last layer's output before the final norm.
        out.hidden_states.push(x.clone());
        if self.stable {
            self.enc_norm.apply(&mut x, d);
        }
        let mean = |v: &[f32], w: usize| -> Vec<f32> {
            let mut m = vec![0f32; w];
            for row in v.chunks(w) {
                for (a, b) in m.iter_mut().zip(row) {
                    *a += b;
                }
            }
            m.iter_mut().for_each(|a| *a /= n as f32);
            m
        };
        match &self.head {
            Head::Ctc { linear, .. } => {
                out.logits = linear.forward(&x, n);
                out.classes = linear.rows;
                out.pooled = mean(&x, d);
            }
            Head::Classify { projector, classifier, layer_weights, .. } => {
                let source = match layer_weights {
                    Some(w) => {
                        let w = crate::model::softmax_vec(w);
                        let mut sum = vec![0f32; n * d];
                        for (wi, h) in w.iter().zip(&out.hidden_states) {
                            for (a, b) in sum.iter_mut().zip(h) {
                                *a += wi * b;
                            }
                        }
                        sum
                    }
                    None => x.clone(),
                };
                let projected = projector.forward(&source, n);
                let pooled = mean(&projected, projector.rows);
                out.logits = classifier.forward(&pooled, 1);
                out.classes = classifier.rows;
                out.pooled = pooled;
            }
            Head::Features => out.pooled = mean(&x, d),
        }
        Ok(out)
    }

    /// Greedy CTC: the best token per frame, repeats merged, blanks dropped, the word delimiter
    /// turned into spaces (as `Wav2Vec2CTCTokenizer.decode`), with word times and confidences.
    pub fn ctc_decode(&self, out: &Output) -> Ctc {
        let Head::Ctc { vocab, blank, delimiter, lower, .. } = &self.head else { return Ctc::default() };
        let v = out.classes;
        let mut res = Ctc::default();
        for t in 0..out.frames {
            let row = &out.logits[t * v..(t + 1) * v];
            let probs = crate::model::softmax_vec(row);
            let (best, p) = probs.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
            res.frame_ids.push(best as u32);
            res.frame_probs.push(p);
        }
        let fs = self.frame_seconds();
        let mut text = String::new();
        let mut word: Option<Word> = None;
        let mut char_probs: Vec<f32> = Vec::new();
        let mut prev: Option<u32> = None;
        let finish = |word: &mut Option<Word>, char_probs: &mut Vec<f32>, words: &mut Vec<Word>| {
            if let Some(mut w) = word.take() {
                w.confidence = char_probs.iter().sum::<f32>() / char_probs.len().max(1) as f32;
                words.push(w);
            }
            char_probs.clear();
        };
        for (t, &id) in res.frame_ids.iter().enumerate() {
            if Some(id) == prev {
                if let Some(w) = word.as_mut() {
                    if id != *blank && Some(id) != *delimiter {
                        w.end = (t + 1) as f32 * fs;
                    }
                }
                continue;
            }
            prev = Some(id);
            if id == *blank {
                continue;
            }
            if Some(id) == *delimiter {
                text.push(' ');
                finish(&mut word, &mut char_probs, &mut res.words);
                continue;
            }
            let mut piece = vocab.get(id as usize).cloned().unwrap_or_default();
            if *lower {
                piece = piece.to_lowercase();
            }
            text.push_str(&piece);
            let w = word.get_or_insert_with(|| Word { text: String::new(), start: t as f32 * fs, end: (t + 1) as f32 * fs, confidence: 0.0 });
            w.text.push_str(&piece);
            w.end = (t + 1) as f32 * fs;
            char_probs.push(res.frame_probs[t]);
        }
        finish(&mut word, &mut char_probs, &mut res.words);
        res.text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        res
    }

    /// The token text for a frame's choice (blank shown as "·", the delimiter as "|").
    pub fn token_text(&self, id: u32) -> String {
        match &self.head {
            Head::Ctc { vocab, blank, .. } if id == *blank => "·".into(),
            Head::Ctc { vocab, .. } => vocab.get(id as usize).cloned().unwrap_or_default(),
            _ => String::new(),
        }
    }
}

pub fn open(path: &Path) -> Result<Speech> {
    Speech::open(path)
}
