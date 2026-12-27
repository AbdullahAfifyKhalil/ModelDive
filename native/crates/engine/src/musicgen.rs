//! MusicGen (transformers `MusicgenForConditionalGeneration`): text in, music out.
//!
//! A T5 encoder (the s2s runner's, reading `text_encoder.*`) turns the prompt into states that a
//! decoder-only transformer attends to. The decoder predicts EnCodec tokens: at every step one
//! token for each of the K codebooks, summed into one input vector. Codebook k runs k steps
//! behind codebook 0 (the delay pattern), so the coarse codebook of a frame is already known
//! when the finer ones are chosen. Classifier-free guidance runs the decoder a second time with
//! the text masked out and pushes the logits away from that unconditional guess:
//! `uncond + g · (cond − uncond)`. EnCodec (`audio_encoder.*`) turns the codes into sound.

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result, Source, TensorInfo};

use crate::encodec::Encodec;
use crate::linear::Linear;
use crate::ops::{Activation, Norm};

/// A view of a checkpoint with a name prefix stripped (MusicGen keeps three models in one file).
pub struct Prefixed<'a> {
    inner: &'a dyn Source,
    prefix: String,
    tensors: Vec<TensorInfo>,
}

impl<'a> Prefixed<'a> {
    pub fn new(inner: &'a dyn Source, prefix: &str) -> Prefixed<'a> {
        let tensors = inner.tensors().iter().filter_map(|t| t.name.strip_prefix(prefix).map(|n| TensorInfo { name: n.to_string(), ..t.clone() })).collect();
        Prefixed { inner, prefix: prefix.to_string(), tensors }
    }
}

impl Source for Prefixed<'_> {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        self.inner.read_range(&format!("{}{name}", self.prefix), start, count)
    }
    fn mapped(&self, name: &str) -> Option<modeldive_core::map::Mapped> {
        self.inner.mapped(&format!("{}{name}", self.prefix))
    }
}

struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm: Norm,
}

struct Layer {
    attn: Attn,
    cross: Attn,
    fc1: Linear,
    fc2: Linear,
    norm: Norm,
}

pub struct MusicGen {
    pub folder: PathBuf,
    pub text: crate::s2s_arch::Weights,
    pub tokenizer: Option<crate::s2s_tok::S2sTokenizer>,
    pub codec: Encodec,
    /// Projection of the text states to the decoder width (when they differ).
    proj: Option<Linear>,
    embed: Vec<Linear>,
    layers: Vec<Layer>,
    final_norm: Norm,
    heads_out: Vec<Linear>,
    pub hidden: usize,
    pub heads: usize,
    pub codebooks: usize,
    /// Tokens per codebook (the pad / start token is this index).
    pub vocab: usize,
    pub pad: usize,
    pub max_positions: usize,
    act: Activation,
    /// Default guidance and sampling from `generation_config.json`.
    pub default_guidance: f32,
    pub default_top_k: usize,
    pub default_temperature: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Decoder steps (`max_new_tokens`): frames = steps + 1 − codebooks.
    pub steps: usize,
    pub guidance: f32,
    /// Sample from the top-k tokens at `temperature`; greedy when `sample` is false.
    pub sample: bool,
    pub top_k: usize,
    pub temperature: f32,
    pub seed: u64,
}

/// What one step produced (for the live views).
pub struct Step<'a> {
    pub step: usize,
    pub steps: usize,
    /// The delayed token grid so far: codebooks × (step + 2) (the start column first); `pad`
    /// where the delay pattern leaves a gap.
    pub grid: &'a [Vec<usize>],
    /// The guided logits of this step, codebooks × vocab.
    pub logits: &'a [f32],
    /// The two predictions guidance mixes: with the prompt and without it (None unguided).
    pub cond: &'a [f32],
    pub uncond: Option<&'a [f32]>,
}

pub struct Generated {
    /// codebooks × frames, the delay removed.
    pub codes: Vec<Vec<usize>>,
    /// The delayed grid as generated.
    pub grid: Vec<Vec<usize>>,
    /// Guided logits per step (codebooks × vocab each).
    pub scores: Vec<Vec<f32>>,
    pub audio: Vec<f32>,
    pub sampling_rate: u32,
}

#[derive(Default, Clone)]
struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

fn read_json(path: &Path) -> Option<Json> {
    Json::parse(&std::fs::read_to_string(path).ok()?).ok()
}

/// Is codebook `k` predicted (not a delay pad) at column `t` of a `total`-column grid?
pub fn predicted(k: usize, t: usize, total: usize, codebooks: usize) -> bool {
    k < t && t + codebooks < total + 1 + k
}

impl MusicGen {
    pub fn open(path: &Path) -> Result<MusicGen> {
        let source = modeldive_core::open(path)?;
        let folder = source.folder();
        let config = source.config();
        MusicGen::from_source(source.as_ref(), folder, &config)
    }

    pub fn from_source(s: &dyn Source, folder: PathBuf, c: &Json) -> Result<MusicGen> {
        if c.get("model_type").and_then(Json::as_str) != Some("musicgen") {
            bail!("Not a MusicGen model");
        }
        let (Some(tc), Some(ac), Some(dc)) = (c.get("text_encoder"), c.get("audio_encoder"), c.get("decoder")) else { bail!("MusicGen config without its three parts") };
        let int = |k: &str, d: usize| dc.get(k).and_then(Json::as_i64).map(|v| v as usize).unwrap_or(d);
        if int("audio_channels", 1) != 1 {
            bail!("Stereo MusicGen is not supported yet");
        }
        let text = crate::s2s_arch::load(&Prefixed::new(s, "text_encoder."), tc)?;
        let codec = Encodec::from_source(s, ac, "audio_encoder.")?;
        let lin = |n: &str| Linear::load(s, &format!("{n}.weight"), None);
        let ln = |n: &str| crate::nn::layer_norm(s, &format!("{n}.weight"), &format!("{n}.bias"), 1e-5);
        let p = "decoder.model.decoder";
        let codebooks = int("num_codebooks", 4);
        let mut embed = Vec::new();
        let mut heads_out = Vec::new();
        for k in 0..codebooks {
            embed.push(Linear::load(s, &format!("{p}.embed_tokens.{k}.weight"), None)?);
            heads_out.push(lin(&format!("decoder.lm_heads.{k}"))?);
        }
        let attn = |b: &str, norm: &str| -> Result<Attn> { Ok(Attn { q: lin(&format!("{b}.q_proj"))?, k: lin(&format!("{b}.k_proj"))?, v: lin(&format!("{b}.v_proj"))?, o: lin(&format!("{b}.out_proj"))?, norm: ln(norm)? }) };
        let mut layers = Vec::new();
        for i in 0..int("num_hidden_layers", 24) {
            let b = format!("{p}.layers.{i}");
            layers.push(Layer {
                attn: attn(&format!("{b}.self_attn"), &format!("{b}.self_attn_layer_norm"))?,
                cross: attn(&format!("{b}.encoder_attn"), &format!("{b}.encoder_attn_layer_norm"))?,
                fc1: lin(&format!("{b}.fc1"))?,
                fc2: lin(&format!("{b}.fc2"))?,
                norm: ln(&format!("{b}.final_layer_norm"))?,
            });
        }
        let proj = if s.info("enc_to_dec_proj.weight").is_ok() { Some(Linear::load(s, "enc_to_dec_proj.weight", Some("enc_to_dec_proj.bias"))?) } else { None };
        let gen = read_json(&folder.join("generation_config.json")).unwrap_or_else(Json::object);
        let tokenizer = crate::s2s_tok::S2sTokenizer::open(&folder, "t5", tc).ok();
        let vocab = int("vocab_size", 2048);
        Ok(MusicGen {
            folder,
            text,
            tokenizer,
            codec,
            proj,
            embed,
            layers,
            final_norm: ln(&format!("{p}.layer_norm"))?,
            heads_out,
            hidden: int("hidden_size", 1024),
            heads: int("num_attention_heads", 16).max(1),
            codebooks,
            vocab,
            pad: int("pad_token_id", vocab),
            max_positions: int("max_position_embeddings", 2048),
            act: Activation::from_name(dc.get("activation_function").and_then(Json::as_str).unwrap_or("gelu")),
            default_guidance: gen.get("guidance_scale").and_then(Json::as_f64).unwrap_or(3.0) as f32,
            default_top_k: gen.get("top_k").and_then(Json::as_i64).unwrap_or(250) as usize,
            default_temperature: gen.get("temperature").and_then(Json::as_f64).unwrap_or(1.0) as f32,
        })
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Code frames per second of audio.
    pub fn frame_rate(&self) -> f32 {
        self.codec.sampling_rate as f32 / self.codec.hop.max(1) as f32
    }

    /// Decoder steps for `seconds` of audio.
    pub fn steps_for(&self, seconds: f32) -> usize {
        (seconds * self.frame_rate()).round() as usize + self.codebooks - 1
    }

    /// Prompt token ids (T5 SentencePiece, with `</s>`).
    pub fn tokenize(&self, prompt: &str) -> Vec<u32> {
        match &self.tokenizer {
            Some(t) => t.encode(prompt, None).1,
            // No tokenizer (tiny test models): bytes folded into the vocabulary, then `</s>`.
            None => prompt.bytes().map(|b| 2 + b as u32 % (self.text.vocab as u32).saturating_sub(2).max(1)).chain([1]).collect(),
        }
    }

    /// The text states the decoder attends to (source × hidden), projected.
    pub fn encode_text(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let enc = self.text.encode(ids, false)?;
        Ok(match &self.proj {
            Some(p) => p.forward(&enc.states, ids.len()),
            None => enc.states,
        })
    }

    fn position(&self, pos: usize) -> Vec<f32> {
        let d = self.hidden;
        let half = d / 2;
        let e = (10000f64).ln() / (half as f64 - 1.0).max(1.0);
        let mut out = vec![0f32; d];
        for i in 0..half {
            let f = (-(i as f64) * e).exp() as f32;
            let a = pos as f32 * f;
            out[i] = a.cos();
            out[half + i] = a.sin();
        }
        out
    }

    /// One decoder step for one column of tokens; returns codebooks × vocab logits.
    /// `cross` is the per-layer cross-attention keys/values, or None for the unconditional branch
    /// (all text masked: the cross attention contributes nothing).
    fn step(&self, column: &[usize], pos: usize, cross: Option<&[(Vec<f32>, Vec<f32>)]>, src: usize, cache: &mut [Cache]) -> Vec<f32> {
        let d = self.hidden;
        let mut h = self.position(pos);
        for (k, &t) in column.iter().enumerate() {
            let e = &self.embed[k];
            let mut row = vec![0f32; d];
            e.row(t.min(e.rows - 1), &mut row);
            for (a, b) in h.iter_mut().zip(&row) {
                *a += b;
            }
        }
        let hd = d / self.heads;
        let scale = (hd as f32).powf(-0.5);
        let attend = |q: &[f32], keys: &[f32], values: &[f32], n: usize| -> Vec<f32> {
            let mut out = vec![0f32; d];
            for hh in 0..self.heads {
                let qh = &q[hh * hd..(hh + 1) * hd];
                let mut w: Vec<f32> = (0..n).map(|j| keys[j * d + hh * hd..j * d + (hh + 1) * hd].iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let m = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for v in &mut w {
                    *v = (*v - m).exp();
                    sum += *v;
                }
                for (j, wv) in w.iter().enumerate() {
                    let wv = wv / sum;
                    for (o, v) in out[hh * hd..(hh + 1) * hd].iter_mut().zip(&values[j * d + hh * hd..j * d + (hh + 1) * hd]) {
                        *o += wv * v;
                    }
                }
            }
            out
        };
        for (li, l) in self.layers.iter().enumerate() {
            let mut x = h.clone();
            l.attn.norm.apply(&mut x, d);
            let q = l.attn.q.forward(&x, 1);
            let c = &mut cache[li];
            c.keys.push(l.attn.k.forward(&x, 1));
            c.values.push(l.attn.v.forward(&x, 1));
            let (keys, values) = (c.keys.concat(), c.values.concat());
            let a = l.attn.o.forward(&attend(&q, &keys, &values, c.keys.len()), 1);
            h.iter_mut().zip(&a).for_each(|(p, v)| *p += v);
            if let Some(cr) = cross {
                let mut x = h.clone();
                l.cross.norm.apply(&mut x, d);
                let q = l.cross.q.forward(&x, 1);
                let a = l.cross.o.forward(&attend(&q, &cr[li].0, &cr[li].1, src), 1);
                h.iter_mut().zip(&a).for_each(|(p, v)| *p += v);
            }
            let mut x = h.clone();
            l.norm.apply(&mut x, d);
            let mut f = l.fc1.forward(&x, 1);
            f.iter_mut().for_each(|v| *v = self.act.apply(*v));
            let f = l.fc2.forward(&f, 1);
            h.iter_mut().zip(&f).for_each(|(p, v)| *p += v);
            crate::inner::layer(li, &mut h, d);
        }
        self.final_norm.apply(&mut h, d);
        self.heads_out.iter().flat_map(|hd| hd.forward(&h, 1)).collect()
    }

    /// Generate from prompt ids. `on_step` sees the grid after every step; return false to stop.
    pub fn generate(&self, ids: &[u32], o: &Options, on_step: impl FnMut(&Step) -> bool) -> Result<Generated> {
        self.continue_audio(ids, None, o, on_step)
    }

    /// Generate `o.steps` new steps after an audio prompt's codes (`codebooks × frames`, as
    /// EnCodec encodes the clip), as transformers does with `input_values`: the prompt's tokens
    /// are laid into the delay pattern (codebook k shifted k steps) and kept wherever the
    /// pattern has them; prediction starts at the first column codebook 0 has no token for.
    /// The result's codes and audio include the prompt.
    pub fn continue_audio(&self, ids: &[u32], prompt: Option<&[Vec<usize>]>, o: &Options, mut on_step: impl FnMut(&Step) -> bool) -> Result<Generated> {
        let k = self.codebooks;
        let plen = prompt.and_then(|p| p.first()).map_or(0, Vec::len);
        if let Some(p) = prompt {
            if p.len() != k || p.iter().any(|r| r.len() != plen) {
                bail!("The audio prompt has {} codebooks; this MusicGen uses {k}", p.len());
            }
        }
        if plen == 0 && o.steps < k {
            bail!("MusicGen needs at least {k} steps (one frame)");
        }
        // Columns: the start column, the prompt, the new steps.
        let total = if plen > 0 { plen + 1 + o.steps } else { o.steps + 1 };
        if total > self.max_positions {
            bail!("At most {} steps fit this model's positions", self.max_positions - 1);
        }
        let states = self.encode_text(ids)?;
        let src = ids.len();
        let cross: Vec<(Vec<f32>, Vec<f32>)> = self.layers.iter().map(|l| (l.cross.k.forward(&states, src), l.cross.v.forward(&states, src))).collect();
        let guided = o.guidance > 1.0;
        let mut grid: Vec<Vec<usize>> = vec![vec![self.pad]; k];
        let mut cond = vec![Cache::default(); self.layers.len()];
        let mut uncond = vec![Cache::default(); self.layers.len()];
        let mut rng = crate::sd_rng::TorchGen::new(o.seed);
        let mut scores = Vec::new();
        // The prompt token the delay pattern holds at (codebook, column), if any.
        let fixed = |cb: usize, t: usize| -> Option<usize> {
            let p = prompt?;
            let i = t.checked_sub(cb + 1)?;
            p[cb].get(i).copied()
        };
        let first = plen + 1;
        for step in 0..total - 1 {
            crate::stop::check()?;
            let column: Vec<usize> = grid.iter().map(|r| r[step]).collect();
            let t = step + 1;
            let conditional = self.step(&column, step, Some(&cross), src, &mut cond);
            let mut unconditional = None;
            if guided {
                unconditional = Some(self.step(&column, step, None, src, &mut uncond));
            }
            if t < first {
                // Still inside the prompt: every codebook's token is known (or a pad).
                for (cb, row) in grid.iter_mut().enumerate() {
                    row.push(fixed(cb, t).filter(|_| predicted(cb, t, total, k)).unwrap_or(self.pad));
                }
                continue;
            }
            let mut logits = conditional.clone();
            if let Some(u) = &unconditional {
                for (c, u) in logits.iter_mut().zip(u) {
                    *c = u + (*c - u) * o.guidance;
                }
            }
            for (cb, row) in grid.iter_mut().enumerate() {
                let l = &logits[cb * self.vocab..(cb + 1) * self.vocab];
                let tok = if !predicted(cb, t, total, k) {
                    self.pad
                } else if let Some(f) = fixed(cb, t) {
                    f
                } else if o.sample {
                    sample(l, o.top_k, o.temperature, &mut rng)
                } else {
                    argmax(l)
                };
                row.push(tok);
            }
            let go = on_step(&Step { step: step + 1 - first, steps: total - first, grid: &grid, logits: &logits, cond: &conditional, uncond: unconditional.as_deref() });
            scores.push(logits);
            if !go {
                break;
            }
        }
        let cols = grid[0].len();
        let frames = cols.saturating_sub(k);
        let codes: Vec<Vec<usize>> = (0..k).map(|cb| grid[cb][cb + 1..(cb + 1 + frames).min(cols)].to_vec()).collect();
        let codes: Vec<Vec<usize>> = if codes.iter().all(|r| r.len() == frames) { codes } else { vec![Vec::new(); k] };
        let audio = self.codec.decode(&codes, None);
        Ok(Generated { codes, grid, scores, audio, sampling_rate: self.codec.sampling_rate })
    }

    /// The codes of an audio prompt (samples at the codec's rate), as many codebooks as the
    /// decoder reads.
    pub fn prompt_codes(&self, samples: &[f32]) -> Vec<Vec<usize>> {
        self.codec.encode(samples, Some(self.codebooks)).codes
    }
}

fn argmax(l: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[best] {
            best = i;
        }
    }
    best
}

/// Top-k sampling at a temperature (our own generator: seeds reproduce ModelDive, not torch).
fn sample(l: &[f32], top_k: usize, temperature: f32, rng: &mut crate::sd_rng::TorchGen) -> usize {
    let t = temperature.max(1e-4);
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|a, b| l[*b].partial_cmp(&l[*a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(top_k.clamp(1, l.len()));
    let m = l[idx[0]] / t;
    let p: Vec<f32> = idx.iter().map(|&i| (l[i] / t - m).exp()).collect();
    let sum: f32 = p.iter().sum();
    let mut r = (rng.next_u32() as f32 / u32::MAX as f32) * sum;
    for (j, v) in p.iter().enumerate() {
        r -= v;
        if r <= 0.0 {
            return idx[j];
        }
    }
    idx[idx.len() - 1]
}

pub fn open(path: &Path) -> Result<MusicGen> {
    MusicGen::open(path)
}
