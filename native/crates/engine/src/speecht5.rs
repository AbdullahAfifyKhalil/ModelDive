//! SpeechT5 text to speech (transformers `SpeechT5ForTextToSpeech` + `SpeechT5HifiGan`).
//!
//! Characters (a SentencePiece character model) go through an embedding with a scaled sinusoid
//! and a post-norm transformer encoder with relative position keys. The speech decoder writes
//! the mel spectrogram autoregressively: the previous mel frame passes a small pre-net (two ReLU
//! layers), gets a scaled sinusoid, is joined with the speaker's x-vector (normalised) and
//! projected; a post-norm decoder attends to itself and to the text; `feat_out` gives
//! `reduction_factor` mel frames per step and `prob_out` the stop probability. A convolutional
//! post-net (batch norm, tanh) refines the whole spectrogram, and HiFi-GAN turns it into sound.
//! No randomness: the same text and speaker always give the same waveform.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source};

use crate::linear::Linear;
use crate::ops::{Activation, Norm};
use crate::speech::{conv1d, weight_norm};

fn floats(s: &dyn Source, n: &str) -> Result<Vec<f32>> {
    let i = s.info(n)?;
    s.read_range(n, 0, i.numel())
}
fn lin(s: &dyn Source, b: &str) -> Result<Linear> {
    Linear::load(s, &format!("{b}.weight"), Some(&format!("{b}.bias")))
}

struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

impl Attn {
    fn load(s: &dyn Source, b: &str) -> Result<Attn> {
        Ok(Attn { q: lin(s, &format!("{b}.q_proj"))?, k: lin(s, &format!("{b}.k_proj"))?, v: lin(s, &format!("{b}.v_proj"))?, o: lin(s, &format!("{b}.out_proj"))? })
    }
}

/// Scaled-dot attention of `nq` queries (already projected and scaled) over `nk` keys, with an
/// optional relative bias table `rel[(i, j)] · q` (`nq × nk × head_dim`). Returns (mixed, probs).
fn attend(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, causal_from: Option<usize>, rel: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let d = q.len() / nq.max(1);
    let hd = d / heads;
    let mut out = vec![0f32; nq * d];
    let mut probs = vec![0f32; heads * nq * nk];
    for h in 0..heads {
        for i in 0..nq {
            let qi = &q[i * d + h * hd..i * d + (h + 1) * hd];
            let limit = causal_from.map_or(nk, |p| (p + i + 1).min(nk));
            let mut w = vec![f32::NEG_INFINITY; nk];
            for (j, wj) in w.iter_mut().enumerate().take(limit) {
                let kj = &k[j * d + h * hd..j * d + (h + 1) * hd];
                let mut s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum();
                if let Some(r) = rel {
                    s += qi.iter().zip(&r[(i * nk + j) * hd..(i * nk + j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>();
                }
                *wj = s;
            }
            let m = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for x in w.iter_mut() {
                *x = if x.is_finite() { (*x - m).exp() } else { 0.0 };
                sum += *x;
            }
            for (j, x) in w.iter().enumerate() {
                let p = x / sum;
                probs[(h * nq + i) * nk + j] = p;
                if p != 0.0 {
                    for (o, vv) in out[i * d + h * hd..i * d + (h + 1) * hd].iter_mut().zip(&v[j * d + h * hd..j * d + (h + 1) * hd]) {
                        *o += p * vv;
                    }
                }
            }
        }
    }
    (out, probs)
}

struct EncLayer {
    attn: Attn,
    norm1: Norm,
    ff1: Linear,
    ff2: Linear,
    norm2: Norm,
}

struct DecLayer {
    attn: Attn,
    norm1: Norm,
    cross: Attn,
    norm2: Norm,
    ff1: Linear,
    ff2: Linear,
    norm3: Norm,
}

/// HiFi-GAN vocoder (`SpeechT5HifiGan`).
pub struct HifiGan {
    pre: (Linear, usize),
    ups: Vec<(Linear, Vec<f32>, usize, usize, usize)>,
    /// Per upsampling stage: residual blocks, each a list of (conv1, dilation, conv2) with kernel.
    res: Vec<Vec<(usize, Vec<(Linear, usize, Linear)>)>>,
    post: (Linear, usize),
    mean: Vec<f32>,
    scale: Vec<f32>,
    normalize: bool,
    slope: f32,
    pub sampling_rate: u32,
    pub mel_bins: usize,
}

fn conv_w(s: &dyn Source, b: &str) -> Result<(Linear, usize)> {
    let (data, shape) = weight_norm(s, b, 0)?;
    let k = shape[2];
    Ok((Linear::from_f32(shape[0], shape[1] * k, data).with_bias(Some(floats(s, &format!("{b}.bias"))?)), k))
}

fn conv_same(x: &[f32], t: usize, w: &Linear, k: usize, dil: usize) -> Vec<f32> {
    conv1d(x, t, w.cols / k, w, k, 1, (k * dil - dil) / 2, dil).0
}

fn leaky(x: &mut [f32], slope: f32) {
    for v in x {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

impl HifiGan {
    pub fn open(path: &Path) -> Result<HifiGan> {
        let source = modeldive_core::open(path)?;
        let c = source.config();
        let s = source.as_ref();
        let ints = |k: &str| -> Vec<usize> { c.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as usize).collect() };
        let rates = ints("upsample_rates");
        let kernels = ints("resblock_kernel_sizes");
        let dils: Vec<Vec<usize>> = c.get("resblock_dilation_sizes").and_then(Json::as_array).unwrap_or(&[]).iter().map(|r| r.as_array().unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|v| v as usize).collect()).collect();
        let mut ups = Vec::new();
        let mut res = Vec::new();
        for (i, &r) in rates.iter().enumerate() {
            let b = format!("upsampler.{i}");
            let (data, shape) = weight_norm(s, &b, 0)?;
            let (cin, cout, k) = (shape[0], shape[1], shape[2]);
            let mut w = vec![0f32; cin * cout * k];
            for a in 0..cin {
                for row in 0..cout * k {
                    w[row * cin + a] = data[a * cout * k + row];
                }
            }
            ups.push((Linear::from_f32(cout * k, cin, w), floats(s, &format!("{b}.bias"))?, cout, k, r));
            let mut stage = Vec::new();
            for (j, &ks) in kernels.iter().enumerate() {
                let rb = format!("resblocks.{}", i * kernels.len() + j);
                let mut convs = Vec::new();
                for (m, &dl) in dils[j].iter().enumerate() {
                    convs.push((conv_w(s, &format!("{rb}.convs1.{m}"))?.0, dl, conv_w(s, &format!("{rb}.convs2.{m}"))?.0));
                }
                stage.push((ks, convs));
            }
            res.push(stage);
        }
        let mel_bins = c.get("model_in_dim").and_then(Json::as_i64).unwrap_or(80) as usize;
        Ok(HifiGan {
            pre: conv_w(s, "conv_pre")?,
            ups,
            res,
            post: conv_w(s, "conv_post")?,
            mean: floats(s, "mean").unwrap_or_else(|_| vec![0.0; mel_bins]),
            scale: floats(s, "scale").unwrap_or_else(|_| vec![1.0; mel_bins]),
            normalize: c.get("normalize_before").and_then(Json::as_bool).unwrap_or(true),
            slope: c.get("leaky_relu_slope").and_then(Json::as_f64).unwrap_or(0.1) as f32,
            sampling_rate: c.get("sampling_rate").and_then(Json::as_i64).unwrap_or(16000) as u32,
            mel_bins,
        })
    }

    /// Mel frames (`frames × mel_bins`) to a waveform.
    pub fn run(&self, mel: &[f32], frames: usize) -> Vec<f32> {
        let mut x = mel.to_vec();
        if self.normalize {
            for row in x.chunks_mut(self.mel_bins) {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = (*v - self.mean[i]) / self.scale[i];
                }
            }
        }
        let mut t = frames;
        let mut h = conv_same(&x, t, &self.pre.0, self.pre.1, 1);
        for (stage, (w, bias, cout, k, stride)) in self.ups.iter().enumerate() {
            leaky(&mut h, self.slope);
            // Transposed convolution with padding (k − stride) / 2.
            let pad = (k - stride) / 2;
            let len = (t - 1) * stride + k - 2 * pad;
            let z = w.forward(&h, t);
            let mut y = vec![0f32; len * cout];
            for o in 0..len {
                y[o * cout..(o + 1) * cout].copy_from_slice(bias);
            }
            for i in 0..t {
                for j in 0..*k {
                    let p = (i * stride + j) as isize - pad as isize;
                    if p < 0 || p as usize >= len {
                        continue;
                    }
                    for c in 0..*cout {
                        y[p as usize * cout + c] += z[i * cout * k + c * k + j];
                    }
                }
            }
            t = len;
            let mut sum = vec![0f32; y.len()];
            for (ks, convs) in &self.res[stage] {
                let mut r = y.clone();
                for (c1, dl, c2) in convs {
                    let mut a = r.clone();
                    leaky(&mut a, self.slope);
                    let mut a = conv_same(&a, t, c1, *ks, *dl);
                    leaky(&mut a, self.slope);
                    let a = conv_same(&a, t, c2, *ks, 1);
                    for (rv, av) in r.iter_mut().zip(a) {
                        *rv += av;
                    }
                }
                for (s, v) in sum.iter_mut().zip(r) {
                    *s += v;
                }
            }
            let n = self.res[stage].len().max(1) as f32;
            h = sum.into_iter().map(|v| v / n).collect();
        }
        leaky(&mut h, 0.01);
        let y = conv_same(&h, t, &self.post.0, self.post.1, 1);
        y.into_iter().map(f32::tanh).collect()
    }
}

pub struct SpeechT5 {
    pub folder: PathBuf,
    pub hidden: usize,
    pub heads: usize,
    pub mel_bins: usize,
    pub reduction: usize,
    pub speaker_dim: usize,
    embed: Linear,
    enc_alpha: f32,
    enc_norm: Norm,
    rel_k: Vec<f32>,
    max_rel: usize,
    enc: Vec<EncLayer>,
    prenet: Vec<Linear>,
    pre_final: Linear,
    dec_alpha: f32,
    speaker_layer: Linear,
    dec: Vec<DecLayer>,
    feat_out: Linear,
    prob_out: Linear,
    /// Post-net: (conv weight as matrix, kernel, batch-norm scale, shift, tanh).
    postnet: Vec<(Linear, usize, Vec<f32>, Vec<f32>, bool)>,
    act: Activation,
    pub tokenizer: Option<crate::spm::SentencePiece>,
    pub vocoder: Option<HifiGan>,
    /// A speaker x-vector shipped next to the model (`speaker.json`), if any.
    pub default_speaker: Option<Vec<f32>>,
}

pub struct Options {
    pub threshold: f32,
    pub min_len_ratio: f32,
    pub max_len_ratio: f32,
    /// The pre-net's dropout, which SpeechT5 applies even at inference (0.5 in the released
    /// model; the stop token depends on it). 0 makes synthesis fully deterministic.
    pub prenet_dropout: f32,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options { threshold: 0.5, min_len_ratio: 0.0, max_len_ratio: 20.0, prenet_dropout: 0.5, seed: 0 }
    }
}

pub struct Synthesis {
    pub ids: Vec<u32>,
    pub pieces: Vec<String>,
    /// Mel frames before the post-net, then after (`frames × mel_bins`).
    pub mel_before: Vec<f32>,
    pub mel: Vec<f32>,
    pub frames: usize,
    /// Stop probability per decoder step.
    pub stop: Vec<f32>,
    /// Cross-attention per step (last layer, averaged over heads): steps × text.
    pub alignment: Vec<f32>,
    pub waveform: Vec<f32>,
    pub sample_rate: u32,
}

fn sinusoid(pos: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; dim];
    for i in (0..dim).step_by(2) {
        let div = ((i as f32) * -(10000f32.ln() / dim as f32)).exp();
        let a = pos as f32 * div;
        out[i] = a.sin();
        if i + 1 < dim {
            out[i + 1] = a.cos();
        }
    }
    out
}


/// A speaker x-vector from a JSON array (`[…]` or `{"speaker": […]}`) or raw little-endian f32.
pub fn load_speaker(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if let Ok(text) = std::str::from_utf8(&bytes) {
        if let Ok(j) = Json::parse(text) {
            let arr = j.get("speaker").unwrap_or(&j);
            let v: Vec<f32> = arr.as_array().unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
            if !v.is_empty() {
                return Ok(v);
            }
        }
    }
    if path.extension().and_then(|e| e.to_str()) == Some("npy") && bytes.len() > 10 {
        let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        return Ok(bytes[10 + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

impl SpeechT5 {
    pub fn open(path: &Path) -> Result<SpeechT5> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let c = source.config();
        let s = source.as_ref();
        if c.get("model_type").and_then(Json::as_str) != Some("speecht5") {
            bail!("Not a SpeechT5 model");
        }
        if s.info("speech_decoder_postnet.feat_out.weight").is_err() {
            bail!("Only SpeechT5 text to speech runs so far (this checkpoint has no speech decoder)");
        }
        let int = |k: &str, d: usize| c.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        let eps = c.get("layer_norm_eps").and_then(Json::as_f64).unwrap_or(1e-5) as f32;
        let ln = |b: &str| crate::nn::layer_norm(s, &format!("{b}.weight"), &format!("{b}.bias"), eps);
        // 0-d tensors (the positional scales): read one value whatever the shape says.
        let scalar = |n: &str| s.read_range(n, 0, 1).ok().and_then(|v| v.first().copied()).unwrap_or(1.0);
        let e = "speecht5.encoder";
        let mut enc = Vec::new();
        for i in 0..int("encoder_layers", 12) {
            let b = format!("{e}.wrapped_encoder.layers.{i}");
            enc.push(EncLayer { attn: Attn::load(s, &format!("{b}.attention"))?, norm1: ln(&format!("{b}.layer_norm"))?, ff1: lin(s, &format!("{b}.feed_forward.intermediate_dense"))?, ff2: lin(s, &format!("{b}.feed_forward.output_dense"))?, norm2: ln(&format!("{b}.final_layer_norm"))? });
        }
        let d = "speecht5.decoder";
        let mut dec = Vec::new();
        for i in 0..int("decoder_layers", 6) {
            let b = format!("{d}.wrapped_decoder.layers.{i}");
            dec.push(DecLayer {
                attn: Attn::load(s, &format!("{b}.self_attn"))?,
                norm1: ln(&format!("{b}.self_attn_layer_norm"))?,
                cross: Attn::load(s, &format!("{b}.encoder_attn"))?,
                norm2: ln(&format!("{b}.encoder_attn_layer_norm"))?,
                ff1: lin(s, &format!("{b}.feed_forward.intermediate_dense"))?,
                ff2: lin(s, &format!("{b}.feed_forward.output_dense"))?,
                norm3: ln(&format!("{b}.final_layer_norm"))?,
            });
        }
        let mut prenet = Vec::new();
        for i in 0..int("speech_decoder_prenet_layers", 2) {
            prenet.push(lin(s, &format!("{d}.prenet.layers.{i}"))?);
        }
        let mut postnet = Vec::new();
        let pl = int("speech_decoder_postnet_layers", 5);
        for i in 0..pl {
            let b = format!("speech_decoder_postnet.layers.{i}");
            let w = floats(s, &format!("{b}.conv.weight"))?;
            let shape: Vec<usize> = s.info(&format!("{b}.conv.weight"))?.shape.iter().map(|&v| v as usize).collect();
            let (g, beta, mean, var) = (floats(s, &format!("{b}.batch_norm.weight"))?, floats(s, &format!("{b}.batch_norm.bias"))?, floats(s, &format!("{b}.batch_norm.running_mean"))?, floats(s, &format!("{b}.batch_norm.running_var"))?);
            let scale: Vec<f32> = g.iter().zip(&var).map(|(g, v)| g / (v + 1e-5).sqrt()).collect();
            let shift: Vec<f32> = beta.iter().zip(&mean).zip(&scale).map(|((b, m), sc)| b - m * sc).collect();
            postnet.push((Linear::from_f32(shape[0], shape[1] * shape[2], w), shape[2], scale, shift, i + 1 < pl));
        }
        let tokenizer = crate::spm::SentencePiece::open(&folder.join("spm_char.model")).ok();
        // The vocoder: `hifigan/` inside the folder, or a `speecht5_hifigan` folder beside it.
        let vocoder = [folder.join("hifigan"), folder.parent().map(|p| p.join("speecht5_hifigan")).unwrap_or_default()].into_iter().find(|p| p.join("config.json").is_file()).and_then(|p| HifiGan::open(&p).ok());
        let default_speaker = ["speaker.json", "speaker.npy", "speaker.f32"].iter().map(|n| folder.join(n)).find(|p| p.is_file()).and_then(|p| load_speaker(&p).ok());
        let pe = floats(s, &format!("{e}.wrapped_encoder.embed_positions.pe_k.weight"))?;
        Ok(SpeechT5 {
            hidden: int("hidden_size", 768),
            heads: int("encoder_attention_heads", 12),
            mel_bins: int("num_mel_bins", 80),
            reduction: int("reduction_factor", 2),
            speaker_dim: int("speaker_embedding_dim", 512),
            embed: Linear::load(s, &format!("{e}.prenet.embed_tokens.weight"), None)?,
            enc_alpha: scalar(&format!("{e}.prenet.encode_positions.alpha")),
            enc_norm: ln(&format!("{e}.wrapped_encoder.layer_norm"))?,
            rel_k: pe,
            max_rel: int("encoder_max_relative_position", 160),
            enc,
            prenet,
            pre_final: lin(s, &format!("{d}.prenet.final_layer"))?,
            dec_alpha: scalar(&format!("{d}.prenet.encode_positions.alpha")),
            speaker_layer: lin(s, &format!("{d}.prenet.speaker_embeds_layer"))?,
            dec,
            feat_out: lin(s, "speech_decoder_postnet.feat_out")?,
            prob_out: lin(s, "speech_decoder_postnet.prob_out")?,
            postnet,
            act: Activation::from_name(c.get("hidden_act").and_then(Json::as_str).unwrap_or("gelu")),
            tokenizer,
            vocoder,
            default_speaker,
            folder,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.enc.len() + self.dec.len()
    }

    /// Character ids (with `</s>`), and their pieces.
    pub fn tokenize(&self, text: &str) -> (Vec<u32>, Vec<String>) {
        let Some(t) = &self.tokenizer else {
            let ids: Vec<u32> = text.bytes().map(|b| 4 + b as u32 % (self.embed.rows as u32 - 4).max(1)).chain([2]).collect();
            return (ids.clone(), ids.iter().map(|i| i.to_string()).collect());
        };
        let pieces = t.encode_pieces(text);
        let mut ids: Vec<u32> = pieces.iter().map(|p| t.piece_id(p).unwrap_or(t.unk_id()) as u32).collect();
        ids.push(2);
        let mut pieces = pieces;
        pieces.push("</s>".into());
        (ids, pieces)
    }

    pub fn encode(&self, ids: &[u32]) -> Vec<f32> {
        let (n, d) = (ids.len(), self.hidden);
        let mut h = vec![0f32; n * d];
        for (i, &id) in ids.iter().enumerate() {
            let row = &mut h[i * d..(i + 1) * d];
            self.embed.row((id as usize).min(self.embed.rows - 1), row);
            for (a, p) in row.iter_mut().zip(sinusoid(i, d)) {
                *a += self.enc_alpha * p;
            }
        }
        self.enc_norm.apply(&mut h, d);
        let hd = d / self.heads;
        let mut rel = vec![0f32; n * n * hd];
        for i in 0..n {
            for j in 0..n {
                let r = (i as isize - j as isize).clamp(-(self.max_rel as isize), self.max_rel as isize - 1) + self.max_rel as isize;
                rel[(i * n + j) * hd..(i * n + j + 1) * hd].copy_from_slice(&self.rel_k[r as usize * hd..(r as usize + 1) * hd]);
            }
        }
        let scale = (hd as f32).powf(-0.5);
        for (li, l) in self.enc.iter().enumerate() {
            let mut q = l.attn.q.forward(&h, n);
            q.iter_mut().for_each(|v| *v *= scale);
            let (mixed, _) = attend(&q, n, &l.attn.k.forward(&h, n), &l.attn.v.forward(&h, n), n, self.heads, None, Some(&rel));
            let a = l.attn.o.forward(&mixed, n);
            h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            l.norm1.apply(&mut h, d);
            let mut f = l.ff1.forward(&h, n);
            f.iter_mut().for_each(|v| *v = self.act.apply(*v));
            let f = l.ff2.forward(&f, n);
            h.iter_mut().zip(f).for_each(|(x, y)| *x += y);
            l.norm2.apply(&mut h, d);
            crate::inner::layer(li, &mut h, d);
        }
        h
    }

    /// Text to mel (and sound if a vocoder is there). `on_step(step, mel frames so far)` sees the
    /// spectrogram grow (before the post-net); return false to stop.
    pub fn synthesize(&self, text_or_ids: std::result::Result<&str, &[u32]>, speaker: &[f32], o: &Options, mut on_step: impl FnMut(usize, &[f32]) -> bool) -> Result<Synthesis> {
        let (ids, pieces) = match text_or_ids {
            Ok(t) => self.tokenize(t),
            Err(ids) => (ids.to_vec(), ids.iter().map(|i| i.to_string()).collect()),
        };
        if ids.is_empty() {
            bail!("Nothing to say");
        }
        let n = ids.len();
        let d = self.hidden;
        let enc = self.encode(&ids);
        let hd = d / self.heads;
        let scale = (hd as f32).powf(-0.5);
        let cross: Vec<(Vec<f32>, Vec<f32>)> = self.dec.iter().map(|l| (l.cross.k.forward(&enc, n), l.cross.v.forward(&enc, n))).collect();
        let mut spk = speaker.to_vec();
        spk.resize(self.speaker_dim, 0.0);
        let norm = spk.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        spk.iter_mut().for_each(|v| *v /= norm);
        let maxlen = (n as f32 * o.max_len_ratio / self.reduction as f32) as usize;
        let minlen = (n as f32 * o.min_len_ratio / self.reduction as f32) as usize;
        let mut keys: Vec<Vec<f32>> = vec![Vec::new(); self.dec.len()];
        let mut values: Vec<Vec<f32>> = vec![Vec::new(); self.dec.len()];
        let mut last = vec![0f32; self.mel_bins];
        let mut before = Vec::new();
        let mut stop = Vec::new();
        let mut alignment = Vec::new();
        let mut idx = 0;
        let mut rng = o.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut coin = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f32 / (1u64 << 53) as f32
        };
        loop {
            crate::stop::check()?;
            idx += 1;
            // Pre-net on the last frame, its position, the speaker.
            let mut x = last.clone();
            for l in &self.prenet {
                x = l.forward(&x, 1);
                x.iter_mut().for_each(|v| *v = v.max(0.0));
                if o.prenet_dropout > 0.0 {
                    let keep = 1.0 - o.prenet_dropout;
                    x.iter_mut().for_each(|v| *v = if coin() < keep { *v / keep } else { 0.0 });
                }
            }
            let mut x = self.pre_final.forward(&x, 1);
            for (a, p) in x.iter_mut().zip(sinusoid(idx - 1, d)) {
                *a += self.dec_alpha * p;
            }
            x.extend_from_slice(&spk);
            let mut h = self.speaker_layer.forward(&x, 1);
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            let mut step_align = vec![0f32; n];
            for (li, l) in self.dec.iter().enumerate() {
                let mut q = l.attn.q.forward(&h, 1);
                q.iter_mut().for_each(|v| *v *= scale);
                keys[li].extend(l.attn.k.forward(&h, 1));
                values[li].extend(l.attn.v.forward(&h, 1));
                let (m, _) = attend(&q, 1, &keys[li], &values[li], idx, self.heads, None, None);
                let a = l.attn.o.forward(&m, 1);
                h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
                l.norm1.apply(&mut h, d);
                let mut q = l.cross.q.forward(&h, 1);
                q.iter_mut().for_each(|v| *v *= scale);
                let (m, p) = attend(&q, 1, &cross[li].0, &cross[li].1, n, self.heads, None, None);
                if li + 1 == self.dec.len() {
                    for hh in 0..self.heads {
                        for j in 0..n {
                            step_align[j] += p[hh * n + j] / self.heads as f32;
                        }
                    }
                }
                let a = l.cross.o.forward(&m, 1);
                h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
                l.norm2.apply(&mut h, d);
                let mut f = l.ff1.forward(&h, 1);
                f.iter_mut().for_each(|v| *v = self.act.apply(*v));
                let f = l.ff2.forward(&f, 1);
                h.iter_mut().zip(f).for_each(|(x, y)| *x += y);
                l.norm3.apply(&mut h, d);
                crate::inner::layer(self.enc.len() + li, &mut h, d);
            }
            alignment.extend(step_align);
            let spec = self.feat_out.forward(&h, 1);
            last = spec[(self.reduction - 1) * self.mel_bins..].to_vec();
            before.extend_from_slice(&spec);
            let p: f32 = self.prob_out.forward(&h, 1).iter().map(|v| 1.0 / (1.0 + (-v).exp())).sum();
            stop.push(p);
            let go = on_step(idx, &before);
            if !go || (idx >= minlen && (idx >= maxlen || p >= o.threshold)) {
                break;
            }
        }
        let frames = before.len() / self.mel_bins;
        let mel = self.postnet(&before, frames);
        let (waveform, sample_rate) = match &self.vocoder {
            Some(v) => (v.run(&mel, frames), v.sampling_rate),
            None => (Vec::new(), 16000),
        };
        Ok(Synthesis { ids, pieces, mel_before: before, mel, frames, stop, alignment, waveform, sample_rate })
    }

    fn postnet(&self, mel: &[f32], frames: usize) -> Vec<f32> {
        let mut h = mel.to_vec();
        for (w, k, scale, shift, tanh) in &self.postnet {
            let mut y = conv1d(&h, frames, w.cols / k, w, *k, 1, (k - 1) / 2, 1).0;
            let c = w.rows;
            for row in y.chunks_mut(c) {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = *v * scale[i] + shift[i];
                    if *tanh {
                        *v = v.tanh();
                    }
                }
            }
            h = y;
        }
        mel.iter().zip(h).map(|(a, b)| a + b).collect()
    }
}

pub fn open(path: &Path) -> Result<SpeechT5> {
    SpeechT5::open(path)
}
