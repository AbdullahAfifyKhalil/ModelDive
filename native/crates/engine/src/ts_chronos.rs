//! Chronos and Chronos-Bolt on top of the T5 runner (`s2s_arch` / `s2s_run`).
//!
//! Chronos (`amazon/chronos-t5-*`): `MeanScaleUniformBins` — divide the context by its mean
//! absolute value, bucket each value into one of `n_tokens - n_special_tokens - 1` uniform bins
//! over [low, high] (token = bin + 2; 0 = pad, 1 = eos, appended to the context), encode with T5,
//! then sample `prediction_length` tokens per trajectory (eos banned until the end like
//! `min_new_tokens`, top-k 50, temperature, top-p) and map each token back to its bin centre ×
//! scale. Longer horizons roll forward with the median appended to the context, like
//! `ChronosPipeline.predict`.
//!
//! Chronos-Bolt: instance-normalise the context, cut it into patches of 16 (values + observed
//! mask), embed each with a residual MLP, append a register token, encode with T5, run ONE
//! decoder step from the start token, and a residual MLP head gives 9 quantiles × 64 steps.

use modeldive_core::{bail, Json, Result, Source};

use crate::inspect::Flow;
use crate::linear::Linear;
use crate::s2s_arch::Weights;
use crate::s2s_run::KvCache;
use crate::ts::{fill_missing, Forecast, Input, Options, Progress, Rng, Span};

fn num(c: &Json, k: &str, d: f64) -> f64 {
    c.get(k).and_then(Json::as_f64).unwrap_or(d)
}

/// torch.linspace in float32 (the first half counts up from start, the second down from end).
pub fn linspace_f32(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps).map(|i| if i < half { start + step * i as f32 } else { end - step * (steps - 1 - i) as f32 }).collect()
}

pub struct Chronos {
    pub w: Weights,
    pub n_tokens: usize,
    pub n_special: usize,
    pub pad: u32,
    pub eos: u32,
    pub use_eos: bool,
    pub context: usize,
    pub prediction: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub low: f32,
    pub high: f32,
    pub centers: Vec<f32>,
    boundaries: Vec<f32>,
    pub decoder_start: u32,
    pub default_samples: usize,
}

/// The value tokens of a context, as `ChronosTokenizer.context_input_transform` makes them.
pub struct Tokens {
    pub ids: Vec<u32>,
    pub scale: f32,
}

impl Chronos {
    pub fn load(s: &dyn Source, c: &Json) -> Result<Chronos> {
        let cc = c.get("chronos_config").cloned().unwrap_or_else(Json::object);
        if cc.get("tokenizer_class").and_then(Json::as_str).is_some_and(|t| t != "MeanScaleUniformBins") {
            bail!("Only the MeanScaleUniformBins tokenizer is supported");
        }
        let kw = cc.get("tokenizer_kwargs").cloned().unwrap_or_else(Json::object);
        let low = num(&kw, "low_limit", -15.0) as f32;
        let high = num(&kw, "high_limit", 15.0) as f32;
        let n_tokens = num(&cc, "n_tokens", 4096.0) as usize;
        let n_special = num(&cc, "n_special_tokens", 2.0) as usize;
        let centers = linspace_f32(low, high, n_tokens - n_special - 1);
        let mut boundaries = vec![-1e20f32];
        boundaries.extend(centers.windows(2).map(|w| (w[1] + w[0]) / 2.0));
        boundaries.push(1e20);
        let w = crate::s2s_arch::load(s, c)?;
        Ok(Chronos {
            w,
            n_tokens,
            n_special,
            pad: num(&cc, "pad_token_id", 0.0) as u32,
            eos: num(&cc, "eos_token_id", 1.0) as u32,
            use_eos: cc.get("use_eos_token").and_then(Json::as_bool).unwrap_or(true),
            context: num(&cc, "context_length", 512.0) as usize,
            prediction: num(&cc, "prediction_length", 64.0) as usize,
            temperature: num(&cc, "temperature", 1.0) as f32,
            top_k: num(&cc, "top_k", 50.0) as usize,
            top_p: num(&cc, "top_p", 1.0) as f32,
            low,
            high,
            centers,
            boundaries,
            decoder_start: num(c, "decoder_start_token_id", 0.0) as u32,
            default_samples: num(&cc, "num_samples", 20.0) as usize,
        })
    }

    /// Mean scaling and binning of the last `context` values (NaN → pad), plus eos.
    pub fn tokenize(&self, context: &[f32]) -> Tokens {
        let ctx = &context[context.len().saturating_sub(self.context)..];
        let (mut sum, mut n) = (0f64, 0f64);
        for v in ctx.iter().filter(|v| !v.is_nan()) {
            sum += v.abs() as f64;
            n += 1.0;
        }
        let mut scale = (sum / n) as f32;
        if scale.is_nan() || scale <= 0.0 {
            scale = 1.0;
        }
        let mut ids: Vec<u32> = ctx
            .iter()
            .map(|v| {
                if v.is_nan() {
                    return self.pad;
                }
                let x = v / scale;
                let b = self.boundaries.partition_point(|b| *b <= x);
                (b + self.n_special).clamp(0, self.n_tokens - 1) as u32
            })
            .collect();
        if self.use_eos {
            ids.push(self.eos);
        }
        Tokens { ids, scale }
    }

    /// The value a sampled token stands for (before scaling).
    pub fn token_value(&self, t: u32) -> f32 {
        let i = (t as i64 - self.n_special as i64 - 1).clamp(0, self.centers.len() as i64 - 1) as usize;
        self.centers[i]
    }

    /// Raw logits for every step of a forced decoder input (for parity): `decoder` starts with
    /// the start token.
    pub fn forced_logits(&self, ids: &[u32], decoder: &[u32]) -> Result<Vec<f32>> {
        let enc = self.w.encode(ids, false)?;
        let cross = self.w.cross_cache(&enc);
        let mut cache = vec![KvCache::default()];
        let mut out = Vec::new();
        for (pos, &t) in decoder.iter().enumerate() {
            out.extend(self.w.step(&cross, &[t], &mut cache, pos, None)?.0);
        }
        Ok(out)
    }

    /// Filter logits like transformers' sampling warpers and return probabilities.
    fn warp(&self, logits: &mut [f32], ban_eos: bool) -> Vec<f32> {
        if ban_eos {
            if let Some(l) = logits.get_mut(self.eos as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
        if self.temperature != 1.0 && self.temperature > 0.0 {
            logits.iter_mut().for_each(|l| *l /= self.temperature);
        }
        if self.top_k > 0 && self.top_k < logits.len() {
            let mut sorted: Vec<f32> = logits.to_vec();
            sorted.select_nth_unstable_by(self.top_k - 1, |a, b| b.total_cmp(a));
            let kth = sorted[self.top_k - 1];
            logits.iter_mut().for_each(|l| if *l < kth { *l = f32::NEG_INFINITY });
        }
        let mut p = softmax(logits);
        if self.top_p < 1.0 {
            let mut order: Vec<usize> = (0..p.len()).collect();
            order.sort_by(|a, b| p[*a].total_cmp(&p[*b]));
            let mut cum = 0.0;
            for &i in &order {
                cum += p[i];
                if cum <= 1.0 - self.top_p {
                    p[i] = 0.0;
                }
            }
            let s: f32 = p.iter().sum();
            p.iter_mut().for_each(|x| *x /= s);
        }
        p
    }

    pub fn forecast(&self, input: &Input, opts: &Options, on: &mut dyn FnMut(&Progress) -> Flow) -> Result<Forecast> {
        let ci = opts.channel.min(input.channels.len().saturating_sub(1));
        let mut context = fill_missing(&input.channels[ci]);
        let mut rng = Rng::new(opts.seed);
        let samples = opts.samples;
        let horizon = opts.horizon;
        let mut f = Forecast { horizon, ..Default::default() };
        let mut all: Vec<Vec<f32>> = vec![Vec::with_capacity(horizon); samples];
        let mut first = true;
        while all[0].len() < horizon {
            let tok = self.tokenize(&context);
            let src = tok.ids.len();
            let enc = self.w.encode(&tok.ids, first)?;
            let cross = self.w.cross_cache(&enc);
            if first {
                let start = context.len() - (src - self.use_eos as usize);
                f.context_start = start;
                f.scale = tok.scale;
                f.context_tokens = tok.ids.clone();
                f.spans = (0..src - self.use_eos as usize).map(|i| Span { start: start + i, end: start + i + 1 }).collect();
                if let Some(last) = enc.attention.last() {
                    let h = self.w.heads;
                    let m = src - self.use_eos as usize;
                    f.encoder_attention = vec![0f32; m * m];
                    for hh in 0..h {
                        for q in 0..m {
                            for k in 0..m {
                                f.encoder_attention[q * m + k] += last[(hh * src + q) * src + k] / h as f32;
                            }
                        }
                    }
                }
            }
            let mut caches = vec![KvCache::default(); samples];
            let mut tokens = vec![self.decoder_start; samples];
            let steps = self.prediction.min(horizon - all[0].len());
            let done = all[0].len();
            for pos in 0..steps {
                crate::stop::check()?;
                let probe = if first { Some(0) } else { None };
                let (logits, pr) = self.w.step(&cross, &tokens, &mut caches, pos, probe)?;
                let v = self.w.vocab;
                for b in 0..samples {
                    let mut l = logits[b * v..(b + 1) * v].to_vec();
                    if b == 0 && first {
                        let p = softmax(&l);
                        let mut order: Vec<usize> = (0..p.len()).collect();
                        order.select_nth_unstable_by(7, |a, c| p[*c].total_cmp(&p[*a]));
                        order.truncate(8);
                        order.sort_by(|a, c| p[*c].total_cmp(&p[*a]));
                        f.token_probs.push(order.iter().map(|&i| (i as u32, p[i], self.token_value(i as u32) * tok.scale)).collect());
                    }
                    let p = self.warp(&mut l, true);
                    let t = rng.categorical(&p) as u32;
                    tokens[b] = t;
                    all[b].push(self.token_value(t) * tok.scale);
                }
                if let Some(pr) = pr {
                    let src_m = src - self.use_eos as usize;
                    let mut w = vec![0f32; src_m];
                    if let Some(last) = pr.cross_attention.last() {
                        let h = self.w.heads;
                        for hh in 0..h {
                            for (k, x) in w.iter_mut().enumerate() {
                                *x += last[hh * src + k];
                            }
                        }
                    }
                    crate::ts::normalise(&mut w);
                    f.step_attention.push(w);
                }
                if matches!(on(&Progress { step: done + pos, horizon, partial: &all }), Flow::Stop) {
                    f.samples = all;
                    f.horizon = f.samples[0].len();
                    return Ok(f);
                }
            }
            first = false;
            if all[0].len() < horizon {
                // Roll forward with the median of this window, like ChronosPipeline.predict.
                for t in done..all[0].len() {
                    let mut col: Vec<f32> = all.iter().map(|s| s[t]).collect();
                    context.push(median_torch(&mut col));
                }
            }
        }
        f.samples = all;
        f.attention_note = "decoder cross-attention over the context's value tokens (last layer, mean of heads, sample 0)".into();
        Ok(f)
    }
}

/// torch's `median` (the lower middle value for even counts).
pub fn median_torch(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    v[(v.len() - 1) / 2]
}

pub fn softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|x| x / s).collect()
}

/// Chronos-Bolt's residual MLP (hidden ReLU layer + linear skip).
struct Residual {
    hidden: Linear,
    output: Linear,
    residual: Linear,
}

impl Residual {
    fn load(s: &dyn Source, p: &str) -> Result<Residual> {
        let l = |n: &str| Linear::load(s, &format!("{p}.{n}.weight"), Some(&format!("{p}.{n}.bias")));
        Ok(Residual { hidden: l("hidden_layer")?, output: l("output_layer")?, residual: l("residual_layer")? })
    }

    fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.hidden.forward(x, n);
        h.iter_mut().for_each(|v| *v = v.max(0.0));
        let mut o = self.output.forward(&h, n);
        o.iter_mut().zip(self.residual.forward(x, n)).for_each(|(a, b)| *a += b);
        o
    }
}

pub struct Bolt {
    pub w: Weights,
    pub patch: usize,
    pub stride: usize,
    pub context: usize,
    pub prediction: usize,
    pub quantiles: Vec<f32>,
    reg: bool,
    reg_id: u32,
    input: Residual,
    output: Residual,
    arcsinh: bool,
    decoder_start: u32,
}

impl Bolt {
    pub fn load(s: &dyn Source, c: &Json) -> Result<Bolt> {
        let cc = c.get("chronos_config").cloned().unwrap_or_else(Json::object);
        let w = crate::s2s_arch::load(s, c)?;
        Ok(Bolt {
            w,
            patch: num(&cc, "input_patch_size", 16.0) as usize,
            stride: num(&cc, "input_patch_stride", 16.0) as usize,
            context: num(&cc, "context_length", 2048.0) as usize,
            prediction: num(&cc, "prediction_length", 64.0) as usize,
            quantiles: cc.get("quantiles").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).unwrap_or_else(|| vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
            reg: cc.get("use_reg_token").and_then(Json::as_bool).unwrap_or(false),
            reg_id: num(c, "reg_token_id", 1.0) as u32,
            input: Residual::load(s, "input_patch_embedding")?,
            output: Residual::load(s, "output_patch_embedding")?,
            arcsinh: cc.get("use_arcsinh").and_then(Json::as_bool).unwrap_or(false),
            decoder_start: num(c, "decoder_start_token_id", 0.0) as u32,
        })
    }

    /// One window: quantiles (levels × prediction) for a context, plus the look-inside pieces
    /// (start of the patched context, cross-attention over patches, encoder attention).
    #[allow(clippy::type_complexity)]
    pub fn window(&self, context: &[f32], keep: bool) -> Result<(Vec<Vec<f32>>, usize, Vec<f32>, Vec<f32>, f32, f32)> {
        let mut ctx = &context[context.len().saturating_sub(self.context)..];
        // Bolt left-pads with NaN to a whole number of patches and masks them; we cut to whole
        // patches instead (identical whenever the length is a multiple of the patch size).
        let whole = (ctx.len() / self.patch).max(1) * self.patch;
        if ctx.len() >= self.patch {
            ctx = &ctx[ctx.len() - whole..];
        }
        if ctx.len() < self.patch {
            bail!("Chronos-Bolt needs at least {} values", self.patch);
        }
        let n = ctx.len() as f64;
        let loc = ctx.iter().map(|v| *v as f64).sum::<f64>() / n;
        let mut scale = (ctx.iter().map(|v| (*v as f64 - loc).powi(2)).sum::<f64>() / n).sqrt();
        if scale == 0.0 {
            scale = 1e-5;
        }
        let (loc, scale) = (loc as f32, scale as f32);
        let scaled: Vec<f32> = ctx.iter().map(|v| { let x = (v - loc) / scale; if self.arcsinh { x.asinh() } else { x } }).collect();
        let np = (scaled.len() - self.patch) / self.stride + 1;
        let mut x = Vec::with_capacity(np * self.patch * 2);
        for p in 0..np {
            x.extend_from_slice(&scaled[p * self.stride..p * self.stride + self.patch]);
            x.extend(std::iter::repeat_n(1.0, self.patch));
        }
        let mut emb = self.input.forward(&x, np);
        let mut tokens = np;
        if self.reg {
            let mut row = vec![0f32; self.w.hidden];
            self.w.embed.row(self.reg_id as usize, &mut row);
            emb.extend(row);
            tokens += 1;
        }
        let enc = self.w.encode_embeds(emb, tokens, keep)?;
        let cross = self.w.cross_cache(&enc);
        let mut cache = vec![KvCache::default()];
        let (h, pr) = self.w.step_hidden(&cross, &[self.decoder_start], &mut cache, 0, if keep { Some(0) } else { None })?;
        let out = self.output.forward(&h, 1);
        let nq = self.quantiles.len();
        let mut q = Vec::with_capacity(nq);
        for i in 0..nq {
            q.push(out[i * self.prediction..(i + 1) * self.prediction].iter().map(|v| { let v = if self.arcsinh { v.sinh() } else { *v }; v * scale + loc }).collect());
        }
        let mut attn = vec![0f32; np];
        if let Some(last) = pr.as_ref().and_then(|p| p.cross_attention.last()).filter(|l| !l.is_empty()) {
            for hh in 0..self.w.heads {
                for (k, a) in attn.iter_mut().enumerate() {
                    *a += last[hh * tokens + k];
                }
            }
            crate::ts::normalise(&mut attn);
        }
        let mut ea = vec![0f32; np * np];
        if let Some(last) = enc.attention.last().filter(|l| !l.is_empty()) {
            for hh in 0..self.w.heads {
                for qi in 0..np {
                    for k in 0..np {
                        ea[qi * np + k] += last[(hh * tokens + qi) * tokens + k] / self.w.heads as f32;
                    }
                }
            }
        }
        Ok((q, context.len() - ctx.len(), attn, ea, loc, scale))
    }

    pub fn forecast(&self, input: &Input, opts: &Options, on: &mut dyn FnMut(&Progress) -> Flow) -> Result<Forecast> {
        let ci = opts.channel.min(input.channels.len().saturating_sub(1));
        let mut context = fill_missing(&input.channels[ci]);
        let horizon = opts.horizon;
        let mut f = Forecast { horizon, ..Default::default() };
        let mut levels: Vec<Vec<f32>> = vec![Vec::new(); self.quantiles.len()];
        let mut first = true;
        while levels[0].len() < horizon {
            let (q, start, attn, ea, loc, scale) = self.window(&context, first)?;
            if first {
                f.context_start = start;
                f.loc = loc;
                f.scale = scale;
                let np = attn.len();
                f.spans = (0..np).map(|p| Span { start: start + p * self.stride, end: start + p * self.stride + self.patch }).collect();
                f.encoder_attention = ea;
                f.step_attention = vec![attn; horizon];
            }
            let take = self.prediction.min(horizon - levels[0].len());
            for (l, row) in levels.iter_mut().zip(&q) {
                l.extend_from_slice(&row[..take]);
            }
            first = false;
            if levels[0].len() < horizon {
                let mid = self.quantiles.iter().position(|v| (*v - 0.5).abs() < 1e-6).unwrap_or(self.quantiles.len() / 2);
                context.extend_from_slice(&q[mid][..take]);
            }
        }
        f.direct_quantiles = self.quantiles.iter().copied().zip(levels).collect();
        // The median as the one "sample" path (Bolt has no sampler).
        f.samples = vec![f.quantiles(0.5)];
        f.attention_note = "the one decoder query's cross-attention over the patches (last layer, mean of heads; the same for every step)".into();
        for t in 0..horizon {
            let partial: Vec<Vec<f32>> = f.samples.iter().map(|s| s[..=t].to_vec()).collect();
            if matches!(on(&Progress { step: t, horizon, partial: &partial }), Flow::Stop) {
                break;
            }
        }
        Ok(f)
    }
}
