//! The GluonTS-style encoder–decoder forecasters of transformers: TimeSeriesTransformer,
//! Informer and Autoformer. All three scale the context (mean / std / none), build each step's
//! input from lagged values, static features (embedded categories, real values, log |loc| and
//! log scale) and time features, and end in a distribution head (Student-t, normal or negative
//! binomial). They differ in attention and decoding:
//!
//! - TimeSeriesTransformer: vanilla post-norm Transformer; `generate` samples one step at a
//!   time, feeding each sample back as the next step's lags.
//! - Informer: ProbSparse self-attention (only the top-u "active" queries attend; the rest take
//!   the mean / running sum of the values) and distilling conv + max-pool layers between encoder
//!   layers. transformers samples the keys used to rank queries with `torch.randint`; here the
//!   sample is deterministic (every key when `u_part = L_K`, which holds unless
//!   factor·L_Q·⌈ln(1+L_K)⌉ < L_K; else evenly spaced keys) — parity is run with the same
//!   choice patched into transformers.
//! - Autoformer: series decomposition (moving average) inside every layer, auto-correlation in
//!   place of attention (top-k delays of the circular cross-correlation, softmax-weighted rolls
//!   of the values), and one non-autoregressive decoder pass from a seasonal + trend init.

use modeldive_core::{bail, Json, Result, Source};

use crate::inspect::Flow;
use crate::linear::{vector, Linear};
use crate::ops::{Activation, Norm};
use crate::ts::{mha, ts_sinusoids, Arch, BatchNorm, Decomposition, DistKind, Forecast, Input, Options, Progress, Rng, Scaling, Span, StepDist};

struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

impl Attn {
    fn load(s: &dyn Source, p: &str) -> Result<Attn> {
        let l = |n: &str| Linear::load(s, &format!("{p}.{n}.weight"), Some(&format!("{p}.{n}.bias")));
        Ok(Attn { q: l("q_proj")?, k: l("k_proj")?, v: l("v_proj")?, o: l("out_proj")? })
    }
}

pub struct EncLayer {
    attn: Attn,
    ln1: Norm,
    fc1: Linear,
    fc2: Linear,
    ln2: Norm,
    /// Informer's distilling layer after this encoder layer.
    conv: Option<(Vec<f32>, Vec<f32>, BatchNorm)>,
}

pub struct DecLayer {
    attn: Attn,
    ln1: Norm,
    cross: Attn,
    ln_c: Norm,
    fc1: Linear,
    fc2: Linear,
    ln2: Norm,
    /// Autoformer: circular conv kernel (feature_size × d × 3) from the summed trends.
    trend: Option<Vec<f32>>,
}

pub struct Tst {
    pub arch: Arch,
    pub context: usize,
    pub prediction: usize,
    pub lags: Vec<usize>,
    pub input_size: usize,
    pub d: usize,
    pub enc_heads: usize,
    pub dec_heads: usize,
    pub feature_size: usize,
    pub num_time_features: usize,
    pub num_dynamic_real: usize,
    pub num_static_real: usize,
    pub cardinality: Vec<usize>,
    pub dist: DistKind,
    pub enc: Vec<EncLayer>,
    pub dec: Vec<DecLayer>,
    scaling: Scaling,
    minimum_scale: Option<f32>,
    embedders: Vec<(Vec<f32>, usize)>,
    enc_value: Linear,
    enc_pos: Vec<f32>,
    enc_ln: Norm,
    dec_value: Linear,
    dec_pos: Vec<f32>,
    dec_ln: Norm,
    proj: Vec<Linear>,
    act: Activation,
    // Informer
    prob: bool,
    factor: usize,
    // Autoformer
    label: usize,
    moving: usize,
    ac_factor: f64,
    seasonality: Option<Linear>,
}

fn int(c: &Json, k: &str, d: usize) -> usize {
    c.get(k).and_then(Json::as_f64).map(|v| v as usize).unwrap_or(d)
}

fn ints(c: &Json, k: &str) -> Vec<usize> {
    c.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as usize).collect()).unwrap_or_default()
}

fn ln(s: &dyn Source, p: &str) -> Result<Norm> {
    crate::nn::layer_norm(s, &format!("{p}.weight"), &format!("{p}.bias"), 1e-5)
}

/// Autoformer's layer norm: LayerNorm, then subtract its mean over time.
fn auto_ln(n: &Norm, x: &mut [f32], d: usize) {
    n.apply(x, d);
    let rows = x.len() / d;
    for j in 0..d {
        let m: f32 = (0..rows).map(|t| x[t * d + j]).sum::<f32>() / rows as f32;
        for t in 0..rows {
            x[t * d + j] -= m;
        }
    }
}

/// Moving-average decomposition along time of `x` (rows × width): (seasonal, trend).
pub fn decompose(x: &[f32], width: usize, kernel: usize) -> (Vec<f32>, Vec<f32>) {
    let rows = x.len() / width.max(1);
    let pad = (kernel.max(1) - 1) / 2;
    let mut trend = vec![0f32; x.len()];
    let out_rows = rows + 2 * pad + 1 - kernel.max(1);
    for t in 0..out_rows.min(rows) {
        for j in 0..width {
            let mut s = 0f32;
            for k in 0..kernel {
                let src = (t + k) as isize - pad as isize;
                let src = src.clamp(0, rows as isize - 1) as usize;
                s += x[src * width + j];
            }
            trend[t * width + j] = s / kernel as f32;
        }
    }
    let seasonal = x.iter().zip(&trend).map(|(a, b)| a - b).collect();
    (seasonal, trend)
}

/// Circular conv1d, kernel 3, padding 1: x rows × cin → rows × cout; w is cout × cin × 3.
fn circ_conv3(x: &[f32], cin: usize, w: &[f32], cout: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let rows = x.len() / cin;
    let mut out = vec![0f32; rows * cout];
    for t in 0..rows {
        for o in 0..cout {
            let mut s = bias.map(|b| b[o]).unwrap_or(0.0);
            for k in 0..3 {
                let src = (t + rows + k - 1) % rows;
                let xr = &x[src * cin..(src + 1) * cin];
                let wr = &w[o * cin * 3..(o + 1) * cin * 3];
                for c in 0..cin {
                    s += wr[c * 3 + k] * xr[c];
                }
            }
            out[t * cout + o] = s;
        }
    }
    out
}

impl Tst {
    pub fn load(s: &dyn Source, c: &Json, arch: Arch) -> Result<Tst> {
        let input_size = int(c, "input_size", 1);
        let mut lags = ints(c, "lags_sequence");
        if lags.is_empty() {
            lags = vec![1, 2, 3, 4, 5, 6, 7];
        }
        let cardinality = ints(c, "cardinality");
        let emb_dims = ints(c, "embedding_dimension");
        let num_time_features = int(c, "num_time_features", 0);
        let num_dynamic_real = int(c, "num_dynamic_real_features", 0);
        let num_static_real = int(c, "num_static_real_features", 0);
        let n_static_cat = int(c, "num_static_categorical_features", 0);
        let n_features = emb_dims.iter().take(n_static_cat).sum::<usize>() + num_dynamic_real + num_time_features + num_static_real + input_size * 2;
        let feature_size = input_size * lags.len() + n_features;
        let d = int(c, "d_model", 64);
        let dist = c.get("distribution_output").and_then(Json::as_str).and_then(DistKind::parse).unwrap_or(DistKind::StudentT);
        let context = int(c, "context_length", int(c, "prediction_length", 24));
        let prediction = int(c, "prediction_length", 24);
        let informer = arch == Arch::Informer;
        let auto = arch == Arch::Autoformer;
        let distil = informer && c.get("distil").and_then(Json::as_bool).unwrap_or(true);
        let n_enc = int(c, "encoder_layers", 2);
        let mut enc = Vec::new();
        for l in 0..n_enc {
            let p = format!("model.encoder.layers.{l}");
            let lin = |n: &str| Linear::load(s, &format!("{p}.{n}.weight"), Some(&format!("{p}.{n}.bias")));
            let conv = if distil && l + 1 < n_enc {
                let cp = format!("model.encoder.conv_layers.{l}");
                Some((vector(s, &format!("{cp}.downConv.weight"))?, vector(s, &format!("{cp}.downConv.bias"))?, BatchNorm::load(s, &format!("{cp}.norm"), 1e-5)?))
            } else {
                None
            };
            enc.push(EncLayer { attn: Attn::load(s, &format!("{p}.self_attn"))?, ln1: ln(s, &format!("{p}.self_attn_layer_norm"))?, fc1: lin("fc1")?, fc2: lin("fc2")?, ln2: ln(s, &format!("{p}.final_layer_norm{}", if auto { ".layernorm" } else { "" }))?, conv });
        }
        let mut dec = Vec::new();
        for l in 0..int(c, "decoder_layers", 2) {
            let p = format!("model.decoder.layers.{l}");
            let lin = |n: &str| Linear::load(s, &format!("{p}.{n}.weight"), Some(&format!("{p}.{n}.bias")));
            dec.push(DecLayer {
                attn: Attn::load(s, &format!("{p}.self_attn"))?,
                ln1: ln(s, &format!("{p}.self_attn_layer_norm"))?,
                cross: Attn::load(s, &format!("{p}.encoder_attn"))?,
                ln_c: ln(s, &format!("{p}.encoder_attn_layer_norm"))?,
                fc1: lin("fc1")?,
                fc2: lin("fc2")?,
                ln2: ln(s, &format!("{p}.final_layer_norm{}", if auto { ".layernorm" } else { "" }))?,
                trend: if auto { Some(vector(s, &format!("{p}.trend_projection.weight"))?) } else { None },
            });
        }
        let positions = context + prediction;
        let pos = |p: &str| -> Vec<f32> {
            vector(s, &format!("{p}.embed_positions.weight")).ok().filter(|v| v.len() == positions * d).unwrap_or_else(|| ts_sinusoids(positions, d))
        };
        let embedders = (0..n_static_cat).map(|i| vector(s, &format!("model.embedder.embedders.{i}.weight")).map(|w| (w, emb_dims.get(i).copied().unwrap_or(1)))).collect::<Result<_>>()?;
        let proj = (0..dist.args()).map(|i| Linear::load(s, &format!("parameter_projection.proj.{i}.weight"), Some(&format!("parameter_projection.proj.{i}.bias")))).collect::<Result<_>>()?;
        if input_size != 1 {
            bail!("Multivariate {} heads (input_size {input_size}) are not run yet; univariate models are", arch.title());
        }
        let enc_value = Linear::load(s, "model.encoder.value_embedding.value_projection.weight", None)?;
        if enc_value.cols != feature_size {
            bail!("The value embedding reads {} features; the config describes {feature_size}", enc_value.cols);
        }
        Ok(Tst {
            arch,
            context,
            prediction,
            lags,
            input_size,
            d,
            enc_heads: int(c, "encoder_attention_heads", 2),
            dec_heads: int(c, "decoder_attention_heads", 2),
            feature_size,
            num_time_features,
            num_dynamic_real,
            num_static_real,
            cardinality,
            dist,
            enc,
            dec,
            scaling: Scaling::from_config(c, Scaling::Mean),
            minimum_scale: c.get("minimum_scale").and_then(Json::as_f64).map(|v| v as f32),
            embedders,
            enc_value,
            enc_pos: pos("model.encoder"),
            enc_ln: ln(s, "model.encoder.layernorm_embedding")?,
            dec_value: Linear::load(s, "model.decoder.value_embedding.value_projection.weight", None)?,
            dec_pos: pos("model.decoder"),
            dec_ln: ln(s, "model.decoder.layernorm_embedding")?,
            proj,
            act: Activation::from_name(c.get("activation_function").and_then(Json::as_str).unwrap_or("gelu")),
            prob: informer && c.get("attention_type").and_then(Json::as_str).unwrap_or("prob") == "prob",
            factor: int(c, "sampling_factor", 5),
            label: int(c, "label_length", 10),
            moving: int(c, "moving_average", 25),
            ac_factor: c.get("autocorrelation_factor").and_then(Json::as_f64).unwrap_or(3.0),
            seasonality: if auto { Some(Linear::load(s, "model.decoder.seasonality_projection.weight", Some("model.decoder.seasonality_projection.bias"))?) } else { None },
        })
    }

    /// History steps needed: context + the largest lag.
    pub fn past_length(&self) -> usize {
        self.context + self.lags.iter().copied().max().unwrap_or(0)
    }

    fn time_width(&self) -> usize {
        self.num_time_features + self.num_dynamic_real
    }

    /// Static features: embedded categories, static reals, log1p |loc|, log scale.
    fn static_features(&self, input: &Input, loc: &[f32], scale: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        for (i, (w, dim)) in self.embedders.iter().enumerate() {
            let card = w.len() / dim;
            let idx = input.static_categorical.get(i).copied().unwrap_or(0).min(card.saturating_sub(1));
            out.extend_from_slice(&w[idx * dim..(idx + 1) * dim]);
        }
        for i in 0..self.num_static_real {
            out.push(input.static_real.get(i).copied().unwrap_or(0.0));
        }
        out.extend(loc.iter().map(|l| l.abs().ln_1p()));
        out.extend(scale.iter().map(|s| s.ln()));
        out
    }

    // ------------------------------------------------------------ attention variants

    /// Self- or cross-attention by this architecture's rule. Returns (mixed, probs heads×nq×nk).
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, a: &Attn, x: &[f32], nq: usize, kv: &[f32], nk: usize, heads: usize, self_attn: bool, decoder: bool) -> (Vec<f32>, Vec<f32>) {
        let q = a.q.forward(x, nq);
        let k = a.k.forward(kv, nk);
        let v = a.v.forward(kv, nk);
        let (m, p) = if self.arch == Arch::Autoformer {
            autocorrelation(&q, nq, &k, &v, nk, heads, self.ac_factor)
        } else if self.prob && self_attn {
            prob_sparse(&q, nq, &k, &v, nk, heads, self.factor, decoder)
        } else {
            mha(&q, nq, &k, &v, nk, heads, if decoder && self_attn { Some(0) } else { None }, true)
        };
        (a.o.forward(&m, nq), p)
    }

    fn ffn(&self, fc1: &Linear, fc2: &Linear, x: &[f32], n: usize) -> Vec<f32> {
        let mut m = fc1.forward(x, n);
        m.iter_mut().for_each(|v| *v = self.act.apply(*v));
        fc2.forward(&m, n)
    }

    /// The encoder over `rows` input rows (rows × feature_size). Returns (states, last-layer
    /// attention heads × n × n, rows after distilling).
    fn encode(&self, x: &[f32], rows: usize) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        let d = self.d;
        let mut h = self.enc_value.forward(x, rows);
        for (r, row) in h.chunks_mut(d).enumerate() {
            crate::nn::add(row, &self.enc_pos[r * d..(r + 1) * d]);
        }
        self.enc_ln.apply(&mut h, d);
        let mut n = rows;
        let mut last = Vec::new();
        for (at, l) in self.enc.iter().enumerate() {
            if crate::rely::skipped(at) {
                if last.is_empty() {
                    last = vec![1.0 / n as f32; self.enc_heads * n * n];
                }
                continue;
            }
            crate::stop::check()?;
            let (a, p) = self.attend(&l.attn, &h, n, &h, n, self.enc_heads, true, false);
            last = p;
            h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            l.ln1.apply(&mut h, d);
            if self.arch == Arch::Autoformer {
                h = decompose(&h, d, self.moving).0;
            }
            let f = self.ffn(&l.fc1, &l.fc2, &h, n);
            h.iter_mut().zip(f).for_each(|(x, y)| *x += y);
            if self.arch == Arch::Autoformer {
                h = decompose(&h, d, self.moving).0;
                auto_ln(&l.ln2, &mut h, d);
            } else {
                l.ln2.apply(&mut h, d);
            }
            crate::inner::layer(at, &mut h, d);
            if let Some((w, b, bn)) = &l.conv {
                let mut y = circ_conv3(&h, d, w, d, Some(b));
                bn.apply(&mut y);
                y.iter_mut().for_each(|v| *v = if *v > 0.0 { *v } else { v.exp_m1() });
                // MaxPool1d(3, stride 2, padding 1)
                let out = (n + 2 - 3) / 2 + 1;
                let mut pooled = vec![0f32; out * d];
                for t in 0..out {
                    for j in 0..d {
                        let mut m = f32::NEG_INFINITY;
                        for k in 0..3 {
                            let src = (2 * t + k) as isize - 1;
                            if src >= 0 && (src as usize) < n {
                                m = m.max(y[src as usize * d + j]);
                            }
                        }
                        pooled[t * d + j] = m;
                    }
                }
                h = pooled;
                n = out;
            }
        }
        Ok((h, last, n))
    }

    /// The decoder over `rows` rows of input (TST / Informer: positions from `context`).
    /// Returns (last hidden rows × d, last-layer cross-attention heads × rows × enc_rows).
    fn decode(&self, x: &[f32], rows: usize, enc: &[f32], enc_rows: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.d;
        let mut h = self.dec_value.forward(x, rows);
        let p0 = self.context;
        for (r, row) in h.chunks_mut(d).enumerate() {
            crate::nn::add(row, &self.dec_pos[(p0 + r) * d..(p0 + r + 1) * d]);
        }
        self.dec_ln.apply(&mut h, d);
        let mut cross = Vec::new();
        for l in &self.dec {
            let (a, _) = self.attend(&l.attn, &h, rows, &h, rows, self.dec_heads, true, true);
            h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            l.ln1.apply(&mut h, d);
            let (a, p) = self.attend(&l.cross, &h, rows, enc, enc_rows, self.dec_heads, false, true);
            cross = p;
            h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            l.ln_c.apply(&mut h, d);
            let f = self.ffn(&l.fc1, &l.fc2, &h, rows);
            h.iter_mut().zip(f).for_each(|(x, y)| *x += y);
            l.ln2.apply(&mut h, d);
        }
        Ok((h, cross))
    }

    fn head(&self, h: &[f32], rows: usize, loc: f32, scale: f32) -> Vec<StepDist> {
        let raw: Vec<Vec<f32>> = self.proj.iter().map(|p| p.forward(h, rows)).collect();
        (0..rows).map(|r| StepDist::from_raw(self.dist, &raw.iter().map(|a| a[r]).collect::<Vec<_>>(), loc, scale)).collect()
    }

    /// Scaled past (+ future) values, loc/scale and static features for one series.
    #[allow(clippy::type_complexity)]
    fn prepare(&self, input: &Input) -> Result<(Vec<Vec<f32>>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<Vec<f32>>)> {
        let past = self.past_length();
        let n = input.len();
        if n < past {
            bail!("{} needs {past} past steps (context {} + largest lag); the series has {n}", self.arch.title(), self.context);
        }
        if input.channels.len() != self.input_size {
            bail!("This model reads {} series at once; {} were given", self.input_size, input.channels.len());
        }
        let start = n - past;
        let mut locs = Vec::new();
        let mut scales = Vec::new();
        let mut seqs = Vec::new();
        for ch in &input.channels {
            let p = &ch[start..];
            let ctx = &p[past - self.context..];
            let observed: Vec<bool> = ctx.iter().map(|v| v.is_finite()).collect();
            let vals: Vec<f32> = ctx.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
            let (loc, scale) = self.scaling.fit(&vals, &observed, self.minimum_scale);
            locs.push(loc);
            scales.push(scale);
            seqs.push(p.iter().map(|v| if v.is_finite() { (*v - loc) / scale } else { (0.0 - loc) / scale }).collect());
        }
        let statics = self.static_features(input, &locs, &scales);
        let tw = self.time_width();
        let total = past + self.prediction;
        let tf: Vec<Vec<f32>> = match &input.time_features {
            Some(rows) if rows.len() >= total => {
                // Rows cover the whole history and the horizon; keep the last `past` + horizon.
                let off = rows.len() - total;
                rows[off..].iter().map(|r| { let mut r = r.clone(); r.resize(tw, 0.0); r }).collect()
            }
            Some(rows) if rows.len() >= n + self.prediction => rows[start..start + total].iter().map(|r| { let mut r = r.clone(); r.resize(tw, 0.0); r }).collect(),
            _ => crate::ts::time_features(&[], None, past, self.prediction, tw).into_iter().map(|mut r| { r.resize(tw, 0.0); r }).collect(),
        };
        Ok((seqs, locs, scales, statics, tf))
    }

    /// One input row: lags at absolute index `a` of the (scaled) sequences, then statics and
    /// time features. With `lags_only`, just the lags (Autoformer's transformer inputs).
    fn row(&self, seqs: &[Vec<f32>], a: usize, statics: &[f32], tf: &[Vec<f32>], with_features: bool) -> Vec<f32> {
        let mut r = Vec::with_capacity(self.feature_size);
        for s in seqs {
            for &lag in &self.lags {
                r.push(s[a - lag]);
            }
        }
        if with_features {
            r.extend_from_slice(statics);
            r.extend_from_slice(&tf[a]);
        }
        r
    }

    fn temporal(&self, a: usize, statics: &[f32], tf: &[Vec<f32>]) -> Vec<f32> {
        let mut r = statics.to_vec();
        r.extend_from_slice(&tf[a]);
        r
    }

    /// Teacher-forced distributions for every horizon step given the true future (parity), or —
    /// for Autoformer, which decodes the whole horizon in one pass — without it.
    pub fn forced(&self, input: &Input, future: Option<&[Vec<f32>]>) -> Result<Vec<StepDist>> {
        let (mut seqs, locs, scales, statics, tf) = self.prepare(input)?;
        let past = self.past_length();
        let enc_rows: Vec<f32> = (past - self.context..past).flat_map(|a| self.row(&seqs, a, &statics, &tf, true)).collect();
        let (enc, _, en) = self.encode(&enc_rows, self.context)?;
        if self.arch == Arch::Autoformer {
            return Ok(self.autoformer_decode(&seqs, &statics, &tf, &enc, en, locs[0], scales[0])?.0);
        }
        let Some(future) = future else { bail!("Teacher forcing needs the future values") };
        for (s, (f, (l, sc))) in seqs.iter_mut().zip(future.iter().zip(locs.iter().zip(&scales))) {
            s.extend(f.iter().map(|v| (v - l) / sc));
        }
        let dec_rows: Vec<f32> = (past..past + self.prediction).flat_map(|a| self.row(&seqs, a, &statics, &tf, true)).collect();
        let (h, _) = self.decode(&dec_rows, self.prediction, &enc, en)?;
        Ok(self.head(&h, self.prediction, locs[0], scales[0]))
    }

    /// Autoformer's decoder pass: distributions for the horizon, the (seasonal, trend) parts of
    /// the head's input projected to the centre parameter, and the cross auto-correlation.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn autoformer_decode(&self, seqs: &[Vec<f32>], statics: &[f32], tf: &[Vec<f32>], enc: &[f32], en: usize, loc: f32, scale: f32) -> Result<(Vec<StepDist>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let past = self.past_length();
        let nl = self.input_size * self.lags.len();
        let lags: Vec<f32> = (past - self.context..past).flat_map(|a| self.row(seqs, a, statics, tf, false)).collect();
        let (seasonal, trend) = decompose(&lags, nl, self.moving);
        let mean: Vec<f32> = (0..nl).map(|j| (0..self.context).map(|t| lags[t * nl + j]).sum::<f32>() / self.context as f32).collect();
        let label = self.label.min(self.context);
        let rows = label + self.prediction;
        let mut dec_in = Vec::with_capacity(rows * self.feature_size);
        let mut trend_init = Vec::with_capacity(rows * self.feature_size);
        for j in 0..rows {
            let a = past - label + j;
            let temporal = self.temporal(a, statics, tf);
            if j < label {
                let t = self.context - label + j;
                dec_in.extend_from_slice(&seasonal[t * nl..(t + 1) * nl]);
                trend_init.extend_from_slice(&trend[t * nl..(t + 1) * nl]);
            } else {
                dec_in.extend(std::iter::repeat_n(0.0, nl));
                trend_init.extend_from_slice(&mean);
            }
            dec_in.extend_from_slice(&temporal);
            trend_init.extend_from_slice(&temporal);
        }
        let d = self.d;
        let fs = self.feature_size;
        let mut h = self.dec_value.forward(&dec_in, rows);
        let p0 = self.context - label;
        for (r, row) in h.chunks_mut(d).enumerate() {
            crate::nn::add(row, &self.dec_pos[(p0 + r) * d..(p0 + r + 1) * d]);
        }
        self.dec_ln.apply(&mut h, d);
        let mut trend_acc = trend_init;
        let mut cross = Vec::new();
        for l in &self.dec {
            crate::stop::check()?;
            let (a, _) = self.attend(&l.attn, &h, rows, &h, rows, self.dec_heads, true, true);
            h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            let (s1, t1) = decompose(&h, d, self.moving);
            h = s1;
            l.ln1.apply(&mut h, d);
            let (a, p) = self.attend(&l.cross, &h, rows, enc, en, self.dec_heads, false, true);
            cross = p;
            h.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            let (s2, t2) = decompose(&h, d, self.moving);
            h = s2;
            l.ln_c.apply(&mut h, d);
            let f = self.ffn(&l.fc1, &l.fc2, &h, rows);
            h.iter_mut().zip(f).for_each(|(x, y)| *x += y);
            let (s3, t3) = decompose(&h, d, self.moving);
            h = s3;
            auto_ln(&l.ln2, &mut h, d);
            let tsum: Vec<f32> = t1.iter().zip(&t2).zip(&t3).map(|((a, b), c)| a + b + c).collect();
            let rt = circ_conv3(&tsum, d, l.trend.as_ref().unwrap(), fs, None);
            trend_acc.iter_mut().zip(rt).for_each(|(a, b)| *a += b);
        }
        let seas = self.seasonality.as_ref().unwrap().forward(&h, rows);
        let tail = label * fs;
        let total: Vec<f32> = seas[tail..].iter().zip(&trend_acc[tail..]).map(|(a, b)| a + b).collect();
        let dists = self.head(&total, self.prediction, loc, scale);
        // Split the centre parameter (linear before the domain map) into trend and seasonal parts.
        let centre = if self.dist == DistKind::StudentT { 1 } else { 0 };
        let pl = &self.proj[centre];
        let mut tr = pl.forward(&trend_acc[tail..], self.prediction);
        let mut se = pl.forward(&seas[tail..], self.prediction);
        tr.iter_mut().for_each(|v| *v = *v * scale + loc);
        se.iter_mut().for_each(|v| *v *= scale);
        if let Some(b) = &pl.bias {
            // `forward` added the bias to both halves; take it back off the seasonal half.
            for (r, s) in se.iter_mut().enumerate() {
                *s -= b[r % b.len()] * scale;
            }
        }
        Ok((dists, tr, se, cross))
    }

    pub fn forecast(&self, input: &Input, opts: &Options, on: &mut dyn FnMut(&Progress) -> Flow) -> Result<Forecast> {
        let (seqs, locs, scales, statics, tf) = self.prepare(input)?;
        let past = self.past_length();
        let n = input.len();
        let ci = opts.channel.min(self.input_size - 1);
        let horizon = opts.horizon.min(self.prediction);
        let mut f = Forecast { context_start: n - self.context, horizon, loc: locs[ci], scale: scales[ci], ..Default::default() };
        let enc_rows: Vec<f32> = (past - self.context..past).flat_map(|a| self.row(&seqs, a, &statics, &tf, true)).collect();
        let (enc, enc_attn, en) = self.encode(&enc_rows, self.context)?;
        let ctx_start = n - self.context;
        // Encoder positions after distilling cover the context evenly.
        f.spans = (0..en).map(|i| Span { start: ctx_start + i * self.context / en, end: ctx_start + ((i + 1) * self.context / en).max(i * self.context / en + 1) }).collect();
        let heads = self.enc_heads;
        if self.arch != Arch::Autoformer && !enc_attn.is_empty() {
            let rows = enc_attn.len() / (heads * en);
            f.encoder_attention = vec![0f32; en * en];
            for h in 0..heads {
                for q in 0..rows.min(en) {
                    for k in 0..en {
                        f.encoder_attention[q * en + k] += enc_attn[(h * rows + q) * en + k] / heads as f32;
                    }
                }
            }
        }
        let mut rng = Rng::new(opts.seed);
        let samples = opts.samples;
        if self.arch == Arch::Autoformer {
            let (dists, tr, se, cross) = self.autoformer_decode(&seqs, &statics, &tf, &enc, en, locs[ci], scales[ci])?;
            f.samples = (0..samples).map(|_| dists[..horizon].iter().map(|d| d.sample(&mut rng)).collect()).collect();
            f.dists = dists[..horizon].to_vec();
            let label = self.label.min(self.context);
            f.step_attention = (0..horizon).map(|t| cross_row(&cross, self.dec_heads, label + self.prediction, en, label + t)).collect();
            f.attention_note = "auto-correlation weight of each delay into the context (cross block, last layer)".into();
            // Decomposition of the context itself (data units) with the model's moving average.
            let ctx: Vec<f32> = input.channels[ci][ctx_start..].iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
            let (cs, ct) = decompose(&ctx, 1, self.moving);
            f.decomposition = Some(Decomposition { context_trend: ct, context_seasonal: cs, forecast_trend: tr[..horizon].to_vec(), forecast_seasonal: se[..horizon].to_vec() });
            for t in 0..horizon {
                let partial: Vec<Vec<f32>> = f.samples.iter().map(|s| s[..=t].to_vec()).collect();
                if matches!(on(&Progress { step: t, horizon, partial: &partial }), Flow::Stop) {
                    break;
                }
            }
            return Ok(f);
        }
        // Autoregressive sampling: every sample feeds its own draws back as lags.
        let mut paths: Vec<Vec<Vec<f32>>> = vec![seqs.clone(); samples];
        let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(horizon); samples];
        for t in 0..horizon {
            crate::stop::check()?;
            for (si, path) in paths.iter_mut().enumerate() {
                let rows: Vec<f32> = (0..=t).flat_map(|j| self.row(path, past + j, &statics, &tf, true)).collect();
                let (h, cross) = self.decode(&rows, t + 1, &enc, en)?;
                let dists = self.head(&h[t * self.d..], 1, locs[ci], scales[ci]);
                if si == 0 {
                    f.dists.push(dists[0]);
                    f.step_attention.push(cross_row(&cross, self.dec_heads, t + 1, en, t));
                }
                let draw = dists[0].sample(&mut rng);
                path[0].push((draw - locs[0]) / scales[0]);
                out[si].push(draw);
            }
            let partial = out.clone();
            if matches!(on(&Progress { step: t, horizon, partial: &partial }), Flow::Stop) {
                break;
            }
        }
        f.samples = out;
        f.attention_note = "decoder cross-attention over the encoded context (last layer, mean of heads, sample 0)".into();
        Ok(f)
    }
}

/// Row `q` of a heads × rows × keys attention, averaged over heads and normalised.
fn cross_row(p: &[f32], heads: usize, rows: usize, keys: usize, q: usize) -> Vec<f32> {
    let mut w = vec![0f32; keys];
    if p.len() < heads * rows * keys {
        return w;
    }
    for h in 0..heads {
        for (k, x) in w.iter_mut().enumerate() {
            *x += p[(h * rows + q) * keys + k].max(0.0);
        }
    }
    crate::ts::normalise(&mut w);
    w
}

/// transformers' `InformerProbSparseAttention` with a deterministic key sample.
#[allow(clippy::too_many_arguments)]
pub fn prob_sparse(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, factor: usize, decoder: bool) -> (Vec<f32>, Vec<f32>) {
    let width = q.len() / nq.max(1);
    let hd = width / heads;
    let scale = (hd as f32).powf(-0.5);
    let log_k = ((1.0 + nk as f64).ln()).ceil() as usize;
    let log_q = ((1.0 + nq as f64).ln()).ceil() as usize;
    let u_part = (factor * nq * log_k).min(nk);
    let u = (factor * log_q).min(nq);
    let sample = sample_keys(nk, u_part);
    let mut out = vec![0f32; nq * width];
    let mut probs = vec![0f32; heads * nq * nk];
    for h in 0..heads {
        let qs = |i: usize| -> Vec<f32> { q[i * width + h * hd..i * width + (h + 1) * hd].iter().map(|x| x * scale).collect() };
        let kr = |j: usize| &k[j * width + h * hd..j * width + (h + 1) * hd];
        let vr = |j: usize| &v[j * width + h * hd..j * width + (h + 1) * hd];
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        // Sparsity measurement M for every query.
        let mut m: Vec<(f32, usize)> = (0..nq)
            .map(|i| {
                let qi = qs(i);
                let s: Vec<f32> = sample.iter().map(|&j| dot(&qi, kr(j))).collect();
                let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                (max - s.iter().sum::<f32>() / nk as f32, i)
            })
            .collect();
        m.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let top: Vec<usize> = m.iter().take(u).map(|x| x.1).collect();
        // Lazy queries: running sum (decoder) or mean (encoder) of the values.
        for i in 0..nq {
            let o = &mut out[i * width + h * hd..i * width + (h + 1) * hd];
            if decoder {
                for j in 0..=i.min(nk - 1) {
                    o.iter_mut().zip(vr(j)).for_each(|(a, b)| *a += b);
                    probs[(h * nq + i) * nk + j] = 1.0;
                }
            } else {
                for j in 0..nk {
                    o.iter_mut().zip(vr(j)).for_each(|(a, b)| *a += b / nk as f32);
                    probs[(h * nq + i) * nk + j] = 1.0 / nk as f32;
                }
            }
        }
        for &i in &top {
            let qi = qs(i);
            let limit = if decoder { (i + 1).min(nk) } else { nk };
            let mut s: Vec<f32> = (0..nk).map(|j| if j < limit { dot(&qi, kr(j)) } else { f32::NEG_INFINITY }).collect();
            let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for x in s.iter_mut() {
                *x = (*x - max).exp();
                sum += *x;
            }
            let o = &mut out[i * width + h * hd..i * width + (h + 1) * hd];
            o.iter_mut().for_each(|x| *x = 0.0);
            for (j, x) in s.iter().enumerate() {
                let p = x / sum;
                probs[(h * nq + i) * nk + j] = p;
                if p > 0.0 {
                    o.iter_mut().zip(vr(j)).for_each(|(a, b)| *a += p * b);
                }
            }
        }
    }
    (out, probs)
}

/// The keys used to rank queries: all of them when `u_part` covers every key, else evenly spaced.
pub fn sample_keys(nk: usize, u_part: usize) -> Vec<usize> {
    if u_part >= nk {
        (0..nk).collect()
    } else {
        (0..u_part).map(|i| i * nk / u_part.max(1)).collect()
    }
}

/// transformers' `AutoformerAttention` (eval): returns (mixed, per-delay weights heads × nq × L
/// laid out as the mean auto-correlation over delays, softmaxed over the chosen top-k, repeated
/// for every query and head).
#[allow(clippy::too_many_arguments)]
pub fn autocorrelation(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, factor: f64) -> (Vec<f32>, Vec<f32>) {
    let width = q.len() / nq.max(1);
    let hd = width / heads;
    let l = nq;
    // transformers keeps only the first (L_Q - L_K) queries when the queries are longer, and pads
    // keys / values with zeros; otherwise keys / values are cut to L_Q.
    let q_rows = if nq > nk { nq - nk } else { nq };
    let kv_rows = nk.min(l);
    let mut mean = vec![0f64; l];
    for h in 0..heads {
        for c in 0..hd {
            let col = h * hd + c;
            for (tau, m) in mean.iter_mut().enumerate() {
                let mut s = 0f64;
                for t in 0..kv_rows {
                    let qi = (t + tau) % l;
                    if qi < q_rows {
                        s += q[qi * width + col] as f64 * k[t * width + col] as f64;
                    }
                }
                *m += s;
            }
        }
    }
    mean.iter_mut().for_each(|m| *m /= (heads * hd) as f64);
    let top_k = ((factor * (l as f64).ln()) as usize).clamp(1, l);
    let mut order: Vec<usize> = (0..l).collect();
    order.sort_by(|a, b| mean[*b].total_cmp(&mean[*a]).then(a.cmp(b)));
    order.truncate(top_k);
    let vals: Vec<f32> = order.iter().map(|&i| mean[i] as f32).collect();
    let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f32> = vals.iter().map(|x| (x - mx).exp()).collect();
    let sum: f32 = ex.iter().sum();
    let w: Vec<f32> = ex.iter().map(|x| x / sum).collect();
    let mut out = vec![0f32; nq * width];
    let vrow = |t: usize, col: usize| if t < kv_rows { v[t * width + col] } else { 0.0 };
    for t in 0..nq {
        for col in 0..width {
            let mut s = 0f32;
            for (i, &dl) in order.iter().enumerate() {
                s += vrow((t + dl) % l, col) * w[i];
            }
            out[t * width + col] = s;
        }
    }
    // Weights over source positions: delay d sends query t to source (t + d) mod L.
    let mut probs = vec![0f32; heads * nq * nk];
    for t in 0..nq {
        for (i, &dl) in order.iter().enumerate() {
            let src = (t + dl) % l;
            if src < nk {
                for h in 0..heads {
                    probs[(h * nq + t) * nk + src] += w[i];
                }
            }
        }
    }
    (out, probs)
}
