//! Time-series forecasting: the pieces every forecaster shares (scalers, distribution heads and
//! their sampling, quantiles, time features, accuracy metrics) and `Forecaster`, which opens a
//! model folder and dispatches to the architecture runners:
//!
//! - `ts_patchtst`: PatchTST (patching, channel independence, std/mean scaling, linear or
//!   distribution head),
//! - `ts_tst`: TimeSeriesTransformer, Informer (ProbSparse attention, distilling) and Autoformer
//!   (series decomposition, auto-correlation) — lags, time features, static covariates and
//!   Student-t / normal / negative-binomial heads,
//! - `ts_chronos`: Chronos (mean scaling + uniform bins over the T5 runner, sampled trajectories)
//!   and Chronos-Bolt (patched T5 encoder, one decoder step, direct quantiles).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, Json, Result};

/// Which architecture a forecaster runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    PatchTst,
    Tst,
    Informer,
    Autoformer,
    Chronos,
    ChronosBolt,
}

impl Arch {
    pub fn title(self) -> &'static str {
        match self {
            Arch::PatchTst => "PatchTST",
            Arch::Tst => "Time Series Transformer",
            Arch::Informer => "Informer",
            Arch::Autoformer => "Autoformer",
            Arch::Chronos => "Chronos",
            Arch::ChronosBolt => "Chronos-Bolt",
        }
    }

    /// The architecture a config.json describes, if this runner reads it.
    pub fn detect(c: &Json) -> Option<Arch> {
        if c.get("chronos_config").is_some() {
            let bolt = c.get("chronos_config").and_then(|k| k.get("input_patch_size")).is_some() || c.get("architectures").and_then(Json::as_array).is_some_and(|a| a.iter().any(|v| v.as_str() == Some("ChronosBoltModelForForecasting")));
            return Some(if bolt { Arch::ChronosBolt } else { Arch::Chronos });
        }
        match c.get("model_type").and_then(Json::as_str)? {
            "patchtst" => Some(Arch::PatchTst),
            "time_series_transformer" => Some(Arch::Tst),
            "informer" => Some(Arch::Informer),
            "autoformer" => Some(Arch::Autoformer),
            _ => None,
        }
    }
}

/// Whether a config names a forecaster this engine runs.
pub fn supports(c: &Json) -> bool {
    Arch::detect(c).is_some()
}

// ---------------------------------------------------------------- random numbers

/// xoshiro256** seeded through SplitMix64: our own sampler (forecast sample paths are compared with
/// the reference by distribution, not draw for draw).
#[derive(Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in s.iter_mut() {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *v = x ^ (x >> 31);
        }
        Rng(s)
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// Gamma(shape, 1) by Marsaglia–Tsang (with the shape < 1 boost).
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape <= 0.0 || !shape.is_finite() {
            return 0.0;
        }
        if shape < 1.0 {
            let u = self.uniform();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.uniform();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }

    pub fn poisson(&mut self, lambda: f64) -> f64 {
        if lambda <= 0.0 || !lambda.is_finite() {
            return 0.0;
        }
        if lambda > 30.0 {
            // Normal approximation with continuity correction is too crude for counts near zero
            // but fine this far out; round to the nearest count.
            return (lambda + lambda.sqrt() * self.normal()).round().max(0.0);
        }
        let l = (-lambda).exp();
        let (mut k, mut p) = (0.0, 1.0);
        loop {
            p *= self.uniform();
            if p <= l {
                return k;
            }
            k += 1.0;
        }
    }

    /// An index drawn from probabilities that sum to one.
    pub fn categorical(&mut self, probs: &[f32]) -> usize {
        let total: f64 = probs.iter().map(|p| *p as f64).sum();
        let mut u = self.uniform() * total;
        for (i, p) in probs.iter().enumerate() {
            u -= *p as f64;
            if u <= 0.0 {
                return i;
            }
        }
        probs.iter().rposition(|p| *p > 0.0).unwrap_or(0)
    }
}

// ---------------------------------------------------------------- distributions

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistKind {
    StudentT,
    Normal,
    NegativeBinomial,
}

impl DistKind {
    pub fn parse(s: &str) -> Option<DistKind> {
        match s {
            "student_t" => Some(DistKind::StudentT),
            "normal" => Some(DistKind::Normal),
            "negative_binomial" => Some(DistKind::NegativeBinomial),
            _ => None,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            DistKind::StudentT => "Student-t",
            DistKind::Normal => "normal",
            DistKind::NegativeBinomial => "negative binomial",
        }
    }

    /// How many raw outputs the head projects for each value.
    pub fn args(self) -> usize {
        match self {
            DistKind::StudentT => 3,
            _ => 2,
        }
    }
}

fn squareplus(x: f32) -> f32 {
    (x + (x * x + 4.0).sqrt()) / 2.0
}

/// One forecast step's distribution in the data's units, the way transformers'
/// `DistributionOutput.distribution(params, loc, scale)` builds it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepDist {
    pub kind: DistKind,
    /// The base distribution's parameters after the domain map: Student-t (df, loc, scale),
    /// normal (loc, scale, 0), negative binomial (total_count, logits + ln scale, 0).
    pub p: [f32; 3],
    /// The affine transform from the scaler (`loc`, `scale`); identity for negative binomial.
    pub loc: f32,
    pub scale: f32,
}

impl StepDist {
    /// Apply the domain map to raw projections `raw[0..args]`.
    pub fn from_raw(kind: DistKind, raw: &[f32], loc: f32, scale: f32) -> StepDist {
        let eps = f32::EPSILON;
        match kind {
            DistKind::StudentT => StepDist { kind, p: [2.0 + squareplus(raw[0]), raw[1], squareplus(raw[2]).max(eps)], loc, scale },
            DistKind::Normal => StepDist { kind, p: [raw[0], squareplus(raw[1]).max(eps), 0.0], loc, scale },
            DistKind::NegativeBinomial => StepDist { kind, p: [squareplus(raw[0]), raw[1] + scale.ln(), 0.0], loc: 0.0, scale: 1.0 },
        }
    }

    pub fn mean(&self) -> f32 {
        match self.kind {
            DistKind::StudentT | DistKind::Normal => self.p[1 - (self.kind == DistKind::Normal) as usize] * self.scale + self.loc,
            DistKind::NegativeBinomial => self.p[0] * self.p[1].exp(),
        }
    }

    pub fn sample(&self, rng: &mut Rng) -> f32 {
        match self.kind {
            DistKind::StudentT => {
                let df = self.p[0] as f64;
                let z = rng.normal();
                let g = 2.0 * rng.gamma(df / 2.0);
                let t = z / (g / df).sqrt();
                ((self.p[1] as f64 + self.p[2] as f64 * t) * self.scale as f64 + self.loc as f64) as f32
            }
            DistKind::Normal => ((self.p[0] as f64 + self.p[1] as f64 * rng.normal()) * self.scale as f64 + self.loc as f64) as f32,
            DistKind::NegativeBinomial => {
                let rate_scale = (self.p[1] as f64).exp();
                let lam = rng.gamma(self.p[0] as f64) * rate_scale;
                rng.poisson(lam) as f32
            }
        }
    }

    /// A short description for the hover card.
    pub fn describe(&self) -> String {
        match self.kind {
            DistKind::StudentT => format!("Student-t: df {:.2}, centre {:.4}, spread {:.4}", self.p[0], self.p[1] * self.scale + self.loc, self.p[2] * self.scale),
            DistKind::Normal => format!("normal: mean {:.4}, sd {:.4}", self.p[0] * self.scale + self.loc, self.p[1] * self.scale),
            DistKind::NegativeBinomial => format!("negative binomial: count {:.3}, logit {:.4}", self.p[0], self.p[1]),
        }
    }
}

// ---------------------------------------------------------------- scalers

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scaling {
    Mean,
    Std,
    None,
}

impl Scaling {
    /// transformers' rule: "mean" or true → mean, "std" → std, anything else → none.
    pub fn from_config(c: &Json, default: Scaling) -> Scaling {
        match c.get("scaling") {
            Some(Json::Bool(true)) => Scaling::Mean,
            Some(Json::Bool(false)) | Some(Json::Null) => Scaling::None,
            Some(v) => match v.as_str() {
                Some("mean") => Scaling::Mean,
                Some("std") => Scaling::Std,
                _ => Scaling::None,
            },
            None => default,
        }
    }

    /// (loc, scale) of one channel over observed values, like transformers' scalers with
    /// batch size one.
    pub fn fit(self, data: &[f32], observed: &[bool], minimum: Option<f32>) -> (f32, f32) {
        let n = observed.iter().filter(|o| **o).count() as f32;
        match self {
            Scaling::None => (0.0, 1.0),
            Scaling::Mean => {
                let sum: f32 = data.iter().zip(observed).map(|(v, o)| if *o { v.abs() } else { 0.0 }).sum();
                let s = if n > 0.0 { sum / n.max(1.0) } else { sum / n.max(1.0) };
                (0.0, s.max(minimum.unwrap_or(1e-10)))
            }
            Scaling::Std => {
                let d = n.max(1.0);
                let loc: f32 = data.iter().zip(observed).map(|(v, o)| if *o { *v } else { 0.0 }).sum::<f32>() / d;
                let var: f32 = data.iter().zip(observed).map(|(v, o)| if *o { (v - loc) * (v - loc) } else { 0.0 }).sum::<f32>() / d;
                (loc, (var + minimum.unwrap_or(1e-5)).sqrt())
            }
        }
    }
}

// ---------------------------------------------------------------- small dense helpers

/// Multi-head attention over small sequences with every weight kept: `q` is `nq × width`,
/// `k`/`v` are `nk × width`. `causal` = Some(offset): query i sees keys ≤ offset + i.
/// Returns (mixed nq × width, probs heads × nq × nk).
#[allow(clippy::too_many_arguments)]
pub fn mha(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, causal: Option<usize>, keep: bool) -> (Vec<f32>, Vec<f32>) {
    let width = q.len() / nq.max(1);
    let hd = width / heads;
    let scale = (hd as f32).powf(-0.5);
    let mut out = vec![0f32; nq * width];
    let mut probs = if keep { vec![0f32; heads * nq * nk] } else { Vec::new() };
    let mut row = vec![0f32; nk];
    for h in 0..heads {
        for i in 0..nq {
            let qi = &q[i * width + h * hd..i * width + (h + 1) * hd];
            let limit = causal.map(|o| (o + i + 1).min(nk)).unwrap_or(nk);
            let mut max = f32::NEG_INFINITY;
            for (j, r) in row.iter_mut().enumerate().take(limit) {
                let kj = &k[j * width + h * hd..j * width + (h + 1) * hd];
                let s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                *r = s;
                max = max.max(s);
            }
            let mut sum = 0f32;
            for r in row.iter_mut().take(limit) {
                *r = (*r - max).exp();
                sum += *r;
            }
            let o = &mut out[i * width + h * hd..i * width + (h + 1) * hd];
            for (j, r) in row.iter().enumerate().take(limit) {
                let p = r / sum;
                if keep {
                    probs[(h * nq + i) * nk + j] = p;
                }
                let vj = &v[j * width + h * hd..j * width + (h + 1) * hd];
                for (a, b) in o.iter_mut().zip(vj) {
                    *a += p * b;
                }
            }
        }
    }
    (out, probs)
}

/// A torch `BatchNorm1d` in eval mode over the last axis of rows of `width`.
pub struct BatchNorm {
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

impl BatchNorm {
    pub fn load(s: &dyn modeldive_core::Source, prefix: &str, eps: f32) -> Result<BatchNorm> {
        let v = |n: &str| crate::linear::vector(s, &format!("{prefix}.{n}"));
        let (w, b, m, var) = (v("weight")?, v("bias")?, v("running_mean")?, v("running_var")?);
        let scale: Vec<f32> = w.iter().zip(&var).map(|(w, v)| w / (v + eps).sqrt()).collect();
        let shift = b.iter().zip(&m).zip(&scale).map(|((b, m), s)| b - m * s).collect();
        Ok(BatchNorm { scale, shift })
    }

    pub fn apply(&self, x: &mut [f32]) {
        let w = self.scale.len();
        for r in x.chunks_mut(w) {
            for ((v, s), b) in r.iter_mut().zip(&self.scale).zip(&self.shift) {
                *v = *v * s + b;
            }
        }
    }
}

/// transformers' `TimeSeriesSinusoidalPositionalEmbedding` table (sines in the first half,
/// cosines in the second, XLM-style frequencies).
pub fn ts_sinusoids(positions: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; positions * dim];
    let sentinel = dim.div_ceil(2);
    for p in 0..positions {
        for j in 0..dim {
            let angle = p as f64 / 10000f64.powf(2.0 * (j / 2) as f64 / dim as f64);
            if j % 2 == 0 {
                out[p * dim + j / 2] = angle.sin() as f32;
            } else {
                out[p * dim + sentinel + j / 2] = angle.cos() as f32;
            }
        }
    }
    out
}

// ---------------------------------------------------------------- inputs and outputs

/// What a forecaster reads.
#[derive(Debug, Clone, Default)]
pub struct Input {
    /// One or more channels of history (equal lengths). NaN = missing.
    pub channels: Vec<Vec<f32>>,
    /// Time features for every history step and then every forecast step (rows × features), for
    /// the models that read them; `None` lets the runner use zeros plus its age feature.
    pub time_features: Option<Vec<Vec<f32>>>,
    pub static_categorical: Vec<usize>,
    pub static_real: Vec<f32>,
}

impl Input {
    pub fn univariate(series: &[f32]) -> Input {
        Input { channels: vec![series.to_vec()], ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.channels.first().map(Vec::len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub horizon: usize,
    pub samples: usize,
    pub seed: u64,
    /// Use at most this many past steps (the model's own context length when larger).
    pub context: Option<usize>,
    /// Which channel the look-inside data describes.
    pub channel: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options { horizon: 0, samples: 20, seed: 0, context: None, channel: 0 }
    }
}

/// One patch / step / token of the context the model read.
#[derive(Debug, Clone, Default)]
pub struct Span {
    /// First and one-past-last index into the history.
    pub start: usize,
    pub end: usize,
}

/// A finished (or partial) forecast of one channel.
#[derive(Debug, Clone, Default)]
pub struct Forecast {
    pub arch: Option<Arch>,
    /// Index into the history where the model's context starts.
    pub context_start: usize,
    pub horizon: usize,
    /// samples × horizon (point forecasts: one row).
    pub samples: Vec<Vec<f32>>,
    /// Direct quantile outputs (Chronos-Bolt): (level, values per step).
    pub direct_quantiles: Vec<(f32, Vec<f32>)>,
    /// Per step, the distribution the head produced (one-step models; sample 0 for autoregressive ones).
    pub dists: Vec<StepDist>,
    pub point: bool,
    /// The context as the model saw it: patches (PatchTST, Bolt), steps, or value tokens (Chronos).
    pub spans: Vec<Span>,
    /// Per forecast step: weight over `spans` (attention or head contribution, sums to 1).
    pub step_attention: Vec<Vec<f32>>,
    /// What `step_attention` measures.
    pub attention_note: String,
    /// Encoder self-attention averaged over heads (last layer): spans × spans.
    pub encoder_attention: Vec<f32>,
    /// Autoformer: trend and seasonal parts of the context (data units), and of the predicted
    /// centre over the horizon.
    pub decomposition: Option<Decomposition>,
    /// Chronos: the context's value tokens, and per step the top next-token probabilities
    /// (token, probability, value it stands for) of sample 0.
    pub context_tokens: Vec<u32>,
    pub token_probs: Vec<Vec<(u32, f32, f32)>>,
    pub loc: f32,
    pub scale: f32,
    pub seconds: f64,
    /// Sorted sample columns per step, keyed by (samples, length) — drawing asks for quantiles
    /// every frame.
    pub sorted: std::sync::Arc<std::sync::Mutex<Option<(usize, usize, Vec<Vec<f32>>)>>>,
}

#[derive(Debug, Clone, Default)]
pub struct Decomposition {
    pub context_trend: Vec<f32>,
    pub context_seasonal: Vec<f32>,
    pub forecast_trend: Vec<f32>,
    pub forecast_seasonal: Vec<f32>,
}

/// The `q` quantile (0..1) of values, linear interpolation like `numpy.quantile`.
pub fn quantile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    values.sort_by(f32::total_cmp);
    let pos = q.clamp(0.0, 1.0) * (values.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(values.len() - 1);
    values[lo] + (values[hi] - values[lo]) * (pos - lo as f32)
}

impl Forecast {
    /// Quantile `q` at each step, from samples, or interpolated from direct quantiles.
    pub fn quantiles(&self, q: f32) -> Vec<f32> {
        if !self.direct_quantiles.is_empty() {
            return (0..self.horizon).map(|t| interp_levels(&self.direct_quantiles, t, q)).collect();
        }
        let key = (self.samples.len(), self.samples.first().map(Vec::len).unwrap_or(0));
        let mut g = self.sorted.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().map(|c| (c.0, c.1)) != Some(key) {
            let cols = (0..self.horizon)
                .map(|t| {
                    let mut col: Vec<f32> = self.samples.iter().filter_map(|s| s.get(t).copied()).collect();
                    col.sort_by(f32::total_cmp);
                    col
                })
                .collect();
            *g = Some((key.0, key.1, cols));
        }
        g.as_mut().unwrap().2.iter_mut().map(|col| quantile(col, q)).collect()
    }

    pub fn median(&self) -> Vec<f32> {
        self.quantiles(0.5)
    }

    /// The point forecast: the median of samples (or the head's output for point models).
    pub fn point_forecast(&self) -> Vec<f32> {
        if self.point {
            return self.samples.first().cloned().unwrap_or_default();
        }
        self.median()
    }

    /// The values at step `t` (samples), for the hover card's histogram.
    pub fn step_values(&self, t: usize) -> Vec<f32> {
        self.samples.iter().filter_map(|s| s.get(t).copied()).collect()
    }
}

fn interp_levels(levels: &[(f32, Vec<f32>)], t: usize, q: f32) -> f32 {
    let at = |i: usize| levels[i].1.get(t).copied().unwrap_or(f32::NAN);
    if q <= levels[0].0 {
        return at(0);
    }
    for i in 1..levels.len() {
        if q <= levels[i].0 {
            let (a, b) = (levels[i - 1].0, levels[i].0);
            let f = (q - a) / (b - a).max(1e-9);
            return at(i - 1) + (at(i) - at(i - 1)) * f;
        }
    }
    at(levels.len() - 1)
}

// ---------------------------------------------------------------- metrics

/// Mean absolute scaled error: forecast MAE over the in-sample seasonal-naive MAE.
pub fn mase(history: &[f32], truth: &[f32], forecast: &[f32], season: usize) -> f64 {
    let m = season.max(1);
    if history.len() <= m {
        return f64::NAN;
    }
    let naive: f64 = history.windows(m + 1).map(|w| (w[m] - w[0]).abs() as f64).sum::<f64>() / (history.len() - m) as f64;
    let mae: f64 = truth.iter().zip(forecast).map(|(y, f)| (y - f).abs() as f64).sum::<f64>() / truth.len().max(1) as f64;
    if naive <= 0.0 {
        return f64::NAN;
    }
    mae / naive
}

/// Symmetric MAPE in percent (M4's definition).
pub fn smape(truth: &[f32], forecast: &[f32]) -> f64 {
    let n = truth.len().max(1) as f64;
    200.0 * truth.iter().zip(forecast).map(|(y, f)| { let d = (y.abs() + f.abs()) as f64; if d == 0.0 { 0.0 } else { (y - f).abs() as f64 / d } }).sum::<f64>() / n
}

/// CRPS of one value against an ensemble: E|X − y| − ½ E|X − X'| (from sorted samples).
pub fn crps_samples(samples: &mut [f32], y: f32) -> f64 {
    let n = samples.len();
    if n == 0 {
        return f64::NAN;
    }
    samples.sort_by(f32::total_cmp);
    let a: f64 = samples.iter().map(|x| (x - y).abs() as f64).sum::<f64>() / n as f64;
    let mut b = 0.0;
    for (i, x) in samples.iter().enumerate() {
        b += (2.0 * i as f64 - n as f64 + 1.0) * *x as f64;
    }
    let b = 2.0 * b / (n as f64 * n as f64);
    a - 0.5 * b
}

/// CRPS approximated from quantiles: twice the mean pinball loss over the levels.
pub fn crps_quantiles(levels: &[(f32, f32)], y: f32) -> f64 {
    let n = levels.len().max(1) as f64;
    2.0 * levels.iter().map(|(q, v)| { let d = (y - v) as f64; if d >= 0.0 { *q as f64 * d } else { (*q as f64 - 1.0) * d } }).sum::<f64>() / n
}

// ---------------------------------------------------------------- time features

/// A parsed timestamp (UTC calendar fields).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stamp {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
}

/// Days since 1970-01-01 of a civil date.
pub fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y } as i64;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    ((if m <= 2 { y + 1 } else { y }) as i32, m, d)
}

impl Stamp {
    /// "2016-07-01", "2016-07-01 13:00", "2016-07-01T13:00:00", "2016/07/01", or a plain year.
    pub fn parse(s: &str) -> Option<Stamp> {
        let s = s.trim().trim_matches('"');
        let nums: Vec<u32> = s.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty()).filter_map(|p| p.parse().ok()).collect();
        if nums.is_empty() || nums[0] < 1000 {
            return None;
        }
        Some(Stamp { year: nums[0] as i32, month: nums.get(1).copied().unwrap_or(1).clamp(1, 12), day: nums.get(2).copied().unwrap_or(1).clamp(1, 31), hour: nums.get(3).copied().unwrap_or(0).min(23), minute: nums.get(4).copied().unwrap_or(0).min(59) })
    }

    pub fn minutes(&self) -> i64 {
        days_from_civil(self.year, self.month, self.day) * 1440 + self.hour as i64 * 60 + self.minute as i64
    }

    pub fn from_minutes(m: i64) -> Stamp {
        let (y, mo, d) = civil_from_days(m.div_euclid(1440));
        let r = m.rem_euclid(1440);
        Stamp { year: y, month: mo, day: d, hour: (r / 60) as u32, minute: (r % 60) as u32 }
    }

    pub fn weekday(&self) -> u32 {
        // Monday = 0 like pandas.
        (days_from_civil(self.year, self.month, self.day) + 3).rem_euclid(7) as u32
    }

    pub fn day_of_year(&self) -> u32 {
        (days_from_civil(self.year, self.month, self.day) - days_from_civil(self.year, 1, 1) + 1) as u32
    }

    pub fn iso_week(&self) -> u32 {
        let wd = self.weekday() as i64; // Mon 0
        let doy = self.day_of_year() as i64;
        let w = (doy - wd - 1 + 10) / 7;
        w.clamp(1, 53) as u32
    }

    pub fn text(&self, with_time: bool) -> String {
        if with_time {
            format!("{:04}-{:02}-{:02} {:02}:{:02}", self.year, self.month, self.day, self.hour, self.minute)
        } else {
            format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
        }
    }
}

/// The spacing of a regular series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Freq {
    Minutes(i64),
    Hourly,
    Daily,
    Weekly,
    Monthly,
    Quarterly,
    Yearly,
}

impl Freq {
    /// Guess from the median gap between stamps.
    pub fn infer(stamps: &[Stamp]) -> Option<Freq> {
        if stamps.len() < 2 {
            return None;
        }
        let mut gaps: Vec<i64> = stamps.windows(2).map(|w| w[1].minutes() - w[0].minutes()).collect();
        gaps.sort();
        let g = gaps[gaps.len() / 2];
        Some(match g {
            g if g <= 0 => return None,
            g if g < 60 => Freq::Minutes(g),
            60 => Freq::Hourly,
            g if g < 1440 => Freq::Minutes(g),
            1440 => Freq::Daily,
            10080 => Freq::Weekly,
            g if (40_000..=46_000).contains(&g) => Freq::Monthly,
            g if (128_000..=133_000).contains(&g) => Freq::Quarterly,
            g if (524_000..=528_000).contains(&g) => Freq::Yearly,
            g => Freq::Minutes(g),
        })
    }

    /// The seasonal period M4 / GluonTS use for MASE.
    pub fn season(self) -> usize {
        match self {
            Freq::Minutes(m) if m > 0 && 1440 % m == 0 => (1440 / m) as usize,
            Freq::Minutes(_) => 1,
            Freq::Hourly => 24,
            Freq::Daily => 7,
            Freq::Weekly => 1,
            Freq::Monthly => 12,
            Freq::Quarterly => 4,
            Freq::Yearly => 1,
        }
    }

    pub fn next(self, s: Stamp) -> Stamp {
        match self {
            Freq::Minutes(m) => Stamp::from_minutes(s.minutes() + m),
            Freq::Hourly => Stamp::from_minutes(s.minutes() + 60),
            Freq::Daily => Stamp::from_minutes(s.minutes() + 1440),
            Freq::Weekly => Stamp::from_minutes(s.minutes() + 10080),
            Freq::Monthly | Freq::Quarterly | Freq::Yearly => {
                let add = match self { Freq::Monthly => 1, Freq::Quarterly => 3, _ => 12 };
                let mi = s.year * 12 + s.month as i32 - 1 + add;
                let (y, m) = (mi.div_euclid(12), mi.rem_euclid(12) as u32 + 1);
                // Month ends stay month ends (GluonTS period stamps print the last day).
                let last = |y: i32, m: u32| civil_from_days(days_from_civil(if m == 12 { y + 1 } else { y }, if m == 12 { 1 } else { m + 1 }, 1) - 1).2;
                let day = if s.day >= last(s.year, s.month) { last(y, m) } else { s.day.min(last(y, m)) };
                Stamp { year: y, month: m, day, ..s }
            }
        }
    }

    /// GluonTS `time_features_from_frequency_str`, each in [-0.5, 0.5].
    pub fn features(self, s: &Stamp) -> Vec<f32> {
        let minute = s.minute as f32 / 59.0 - 0.5;
        let hour = s.hour as f32 / 23.0 - 0.5;
        let dow = s.weekday() as f32 / 6.0 - 0.5;
        let dom = (s.day as f32 - 1.0) / 30.0 - 0.5;
        let doy = (s.day_of_year() as f32 - 1.0) / 365.0 - 0.5;
        let moy = (s.month as f32 - 1.0) / 11.0 - 0.5;
        let woy = (s.iso_week() as f32 - 1.0) / 52.0 - 0.5;
        match self {
            Freq::Minutes(_) => vec![minute, hour, dow, dom, doy],
            Freq::Hourly => vec![hour, dow, dom, doy],
            Freq::Daily => vec![dow, dom, doy],
            Freq::Weekly => vec![dom, woy],
            Freq::Monthly => vec![moy],
            Freq::Quarterly | Freq::Yearly => Vec::new(),
        }
    }

    pub fn name(self) -> String {
        match self {
            Freq::Minutes(m) => format!("{m} min"),
            Freq::Hourly => "hourly".into(),
            Freq::Daily => "daily".into(),
            Freq::Weekly => "weekly".into(),
            Freq::Monthly => "monthly".into(),
            Freq::Quarterly => "quarterly".into(),
            Freq::Yearly => "yearly".into(),
        }
    }
}

/// Time features for `history + horizon` rows: the calendar features for `freq` padded or cut to
/// `count - 1` columns, then GluonTS' age feature `log10(2 + t)`. Without stamps (or a frequency
/// the model was not trained on) the calendar columns are zero.
pub fn time_features(stamps: &[Stamp], freq: Option<Freq>, history: usize, horizon: usize, count: usize) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(history + horizon);
    let mut last = stamps.last().copied();
    for t in 0..history + horizon {
        let s = if t < stamps.len() {
            Some(stamps[t])
        } else {
            match (last, freq) {
                (Some(l), Some(f)) => {
                    let n = f.next(l);
                    last = Some(n);
                    Some(n)
                }
                _ => None,
            }
        };
        let mut row: Vec<f32> = match (s, freq) {
            (Some(s), Some(f)) => f.features(&s),
            _ => Vec::new(),
        };
        row.resize(count.saturating_sub(1), 0.0);
        if count > 0 {
            row.push((2.0 + t as f64).log10() as f32);
        }
        rows.push(row);
    }
    rows
}

// ---------------------------------------------------------------- the forecaster

pub enum Runner {
    PatchTst(crate::ts_patchtst::PatchTst),
    Tst(crate::ts_tst::Tst),
    Chronos(crate::ts_chronos::Chronos),
    Bolt(crate::ts_chronos::Bolt),
}

/// A loaded forecasting model.
pub struct Forecaster {
    pub folder: PathBuf,
    pub arch: Arch,
    pub config: Json,
    pub runner: Runner,
}

/// What the forecaster reports while it runs (Live): the step just finished and every sample's
/// values so far.
pub struct Progress<'a> {
    pub step: usize,
    pub horizon: usize,
    pub partial: &'a [Vec<f32>],
}

impl Forecaster {
    pub fn open(path: &Path) -> Result<Forecaster> {
        let source = modeldive_core::open(path)?;
        let config = source.config();
        let Some(arch) = Arch::detect(&config) else { bail!("Not a forecasting model this runner reads") };
        let runner = match arch {
            Arch::PatchTst => Runner::PatchTst(crate::ts_patchtst::PatchTst::load(source.as_ref(), &config)?),
            Arch::Tst | Arch::Informer | Arch::Autoformer => Runner::Tst(crate::ts_tst::Tst::load(source.as_ref(), &config, arch)?),
            Arch::Chronos => Runner::Chronos(crate::ts_chronos::Chronos::load(source.as_ref(), &config)?),
            Arch::ChronosBolt => Runner::Bolt(crate::ts_chronos::Bolt::load(source.as_ref(), &config)?),
        };
        Ok(Forecaster { folder: source.folder(), arch, config, runner })
    }

    /// The model's own context and prediction lengths.
    pub fn context_length(&self) -> usize {
        match &self.runner {
            Runner::PatchTst(m) => m.context,
            Runner::Tst(m) => m.context,
            Runner::Chronos(m) => m.context,
            Runner::Bolt(m) => m.context,
        }
    }

    /// Steps of history the model needs at least (TST family: context + the largest lag).
    pub fn history_needed(&self) -> usize {
        match &self.runner {
            Runner::Tst(m) => m.past_length(),
            Runner::PatchTst(m) => m.context,
            _ => 1,
        }
    }

    pub fn prediction_length(&self) -> usize {
        match &self.runner {
            Runner::PatchTst(m) => m.prediction,
            Runner::Tst(m) => m.prediction,
            Runner::Chronos(m) => m.prediction,
            Runner::Bolt(m) => m.prediction,
        }
    }

    /// Whether a horizon longer than `prediction_length` is allowed (Chronos rolls forward).
    pub fn max_horizon(&self) -> usize {
        match &self.runner {
            Runner::Chronos(m) => m.prediction * 8,
            Runner::Bolt(m) => m.prediction * 8,
            _ => self.prediction_length(),
        }
    }

    pub fn channels(&self) -> usize {
        match &self.runner {
            Runner::PatchTst(m) => m.channels,
            Runner::Tst(m) => m.input_size,
            _ => 1,
        }
    }

    /// Number of time-feature columns the model reads (0 = none).
    pub fn time_feature_count(&self) -> usize {
        match &self.runner {
            Runner::Tst(m) => m.num_time_features + m.num_dynamic_real,
            _ => 0,
        }
    }

    /// Whether the model gives a distribution (and so a fan) rather than one line.
    pub fn probabilistic(&self) -> bool {
        match &self.runner {
            Runner::PatchTst(m) => m.dist.is_some(),
            _ => true,
        }
    }

    pub fn describe(&self) -> String {
        match &self.runner {
            Runner::PatchTst(m) => format!("PatchTST: {} channels, context {}, patches {} × {} (stride {}), {} layers × d{}, horizon {}, {}", m.channels, m.context, m.num_patches, m.patch_len, m.stride, m.layers.len(), m.d, m.prediction, m.dist.map(|d| format!("{} head", d.title())).unwrap_or_else(|| "point head".into())),
            Runner::Tst(m) => format!("{}: context {}, lags {:?}, horizon {}, {} encoder + {} decoder layers × d{}, {} head", self.arch.title(), m.context, m.lags, m.prediction, m.enc.len(), m.dec.len(), m.d, m.dist.title()),
            Runner::Chronos(m) => format!("Chronos (T5, {} value tokens in [{}, {}]): context {}, horizon {}", m.n_tokens, m.low, m.high, m.context, m.prediction),
            Runner::Bolt(m) => format!("Chronos-Bolt: patches of {}, context {}, horizon {}, {} quantiles", m.patch, m.context, m.prediction, m.quantiles.len()),
        }
    }

    /// The model's input from a CSV table: the target column(s) (repeated to fill a multichannel
    /// model), time features from the time column when the model reads them.
    pub fn input_from_table(&self, t: &Table, targets: &[usize], time: Option<usize>, horizon: usize) -> Input {
        let mut channels: Vec<Vec<f32>> = targets.iter().map(|&i| t.numbers(i)).collect();
        if channels.is_empty() {
            return Input::default();
        }
        while channels.len() < self.channels() {
            channels.push(channels[0].clone());
        }
        channels.truncate(self.channels().max(1));
        let tfc = self.time_feature_count();
        let time_features = (tfc > 0).then(|| {
            let stamps: Vec<Stamp> = time.map(|c| t.columns[c].iter().filter_map(|v| Stamp::parse(v)).collect()).unwrap_or_default();
            let freq = Freq::infer(&stamps);
            time_features(&stamps, freq, channels[0].len(), horizon.max(self.prediction_length()), tfc)
        });
        Input { channels, time_features, ..Default::default() }
    }

    pub fn forecast(&self, input: &Input, opts: &Options) -> Result<Forecast> {
        self.forecast_live(input, opts, &mut |_| crate::inspect::Flow::Continue)
    }

    /// Forecast, reporting each finished step to `on` (stop by returning `Flow::Stop`).
    pub fn forecast_live(&self, input: &Input, opts: &Options, on: &mut dyn FnMut(&Progress) -> crate::inspect::Flow) -> Result<Forecast> {
        if input.is_empty() {
            bail!("The series is empty");
        }
        let started = std::time::Instant::now();
        let mut opts = opts.clone();
        if opts.horizon == 0 {
            opts.horizon = self.prediction_length();
        }
        opts.horizon = opts.horizon.min(self.max_horizon()).max(1);
        opts.samples = opts.samples.clamp(1, 1000);
        let mut f = match &self.runner {
            Runner::PatchTst(m) => m.forecast(input, &opts, on)?,
            Runner::Tst(m) => m.forecast(input, &opts, on)?,
            Runner::Chronos(m) => m.forecast(input, &opts, on)?,
            Runner::Bolt(m) => m.forecast(input, &opts, on)?,
        };
        f.arch = Some(self.arch);
        f.seconds = started.elapsed().as_secs_f64();
        Ok(f)
    }
}

/// Fill missing values (NaN) by carrying the last seen value (leading gaps take the first).
pub fn fill_missing(x: &[f32]) -> Vec<f32> {
    let first = x.iter().copied().find(|v| v.is_finite()).unwrap_or(0.0);
    let mut last = first;
    x.iter().map(|v| if v.is_finite() { last = *v; *v } else { last }).collect()
}

/// Normalise a weight vector to sum to one (all zero stays zero).
pub fn normalise(v: &mut [f32]) {
    let s: f32 = v.iter().sum();
    if s > 0.0 {
        v.iter_mut().for_each(|x| *x /= s);
    }
}

// ---------------------------------------------------------------- CSV tables

/// A CSV file as named columns of text (quotes honoured; `,` `;` or tab separated).
#[derive(Debug, Clone, Default)]
pub struct Table {
    pub names: Vec<String>,
    pub columns: Vec<Vec<String>>,
}

impl Table {
    pub fn parse(text: &str) -> Table {
        let first = text.lines().next().unwrap_or("");
        let sep = [',', ';', '\t'].into_iter().max_by_key(|c| first.matches(*c).count()).unwrap_or(',');
        let split = |line: &str| -> Vec<String> {
            let mut out = Vec::new();
            let mut cur = String::new();
            let mut quoted = false;
            let mut chars = line.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '"' if quoted && chars.peek() == Some(&'"') => {
                        cur.push('"');
                        chars.next();
                    }
                    '"' => quoted = !quoted,
                    c if c == sep && !quoted => out.push(std::mem::take(&mut cur)),
                    c => cur.push(c),
                }
            }
            out.push(cur);
            out.into_iter().map(|s| s.trim().to_string()).collect()
        };
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let Some(head) = lines.next() else { return Table::default() };
        let head = split(head);
        let numeric_head = head.iter().all(|h| h.parse::<f64>().is_ok());
        let names: Vec<String> = if numeric_head { (0..head.len()).map(|i| format!("column {}", i + 1)).collect() } else { head.clone() };
        let mut columns = vec![Vec::new(); names.len()];
        let mut push = |row: Vec<String>| {
            for (i, c) in columns.iter_mut().enumerate() {
                c.push(row.get(i).cloned().unwrap_or_default());
            }
        };
        if numeric_head {
            push(head);
        }
        for l in lines {
            push(split(l));
        }
        Table { names, columns }
    }

    pub fn rows(&self) -> usize {
        self.columns.first().map(Vec::len).unwrap_or(0)
    }

    /// Column `i` as numbers (unparsable → NaN).
    pub fn numbers(&self, i: usize) -> Vec<f32> {
        self.columns.get(i).map(|c| c.iter().map(|v| v.parse::<f32>().unwrap_or(f32::NAN)).collect()).unwrap_or_default()
    }

    /// Whether most of column `i` parses as numbers.
    pub fn is_numeric(&self, i: usize) -> bool {
        let c = &self.columns[i];
        c.iter().filter(|v| v.parse::<f64>().is_ok()).count() * 10 >= c.len() * 9 && !c.is_empty()
    }

    /// The first column whose values read as dates.
    pub fn time_column(&self) -> Option<usize> {
        (0..self.columns.len()).find(|&i| { let c = &self.columns[i]; !c.is_empty() && !self.is_numeric(i) && c.iter().take(20).all(|v| Stamp::parse(v).is_some()) })
    }

    pub fn find(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n.eq_ignore_ascii_case(name))
    }
}
