//! Sparse autoencoders on the residual stream: loading SAELens (`cfg.json` +
//! `sae_weights.safetensors`) and Gemma Scope (`params.npz`) layouts, encoding and decoding,
//! and a small trainer (ReLU with an L1 penalty, or TopK) with dead-feature resampling.
//!
//! Formulas (SAELens): `pre = (x − b_dec·[apply_b_dec_to_input]) W_enc + b_enc`;
//! `f = relu(pre)` (standard), `topk(relu(pre))` (TopK), `pre · [pre > θ]` (JumpReLU);
//! `x̂ = f W_dec + b_dec`. `W_enc` is d_in × d_sae and `W_dec` d_sae × d_in.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Error, Json, Result};

use crate::interp::write_safetensors;
use modeldive_analysis::linalg::sgemm;

#[derive(Debug, Clone, PartialEq)]
pub enum Activation {
    Relu,
    TopK(usize),
    JumpRelu,
}

/// Where an SAE reads the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hook {
    /// The residual stream entering `layer` (state index `layer`).
    ResidPre(usize),
    /// The residual stream after `layer` (state index `layer + 1`).
    ResidPost(usize),
    MlpOut(usize),
    AttnOut(usize),
}

impl Hook {
    /// From a TransformerLens hook name such as `blocks.8.hook_resid_pre`.
    pub fn parse(name: &str) -> Option<Hook> {
        let rest = name.strip_prefix("blocks.")?;
        let (l, kind) = rest.split_once('.')?;
        let l: usize = l.parse().ok()?;
        match kind {
            "hook_resid_pre" => Some(Hook::ResidPre(l)),
            "hook_resid_post" => Some(Hook::ResidPost(l)),
            "hook_mlp_out" => Some(Hook::MlpOut(l)),
            "hook_attn_out" => Some(Hook::AttnOut(l)),
            _ => None,
        }
    }
    pub fn name(&self) -> String {
        match self {
            Hook::ResidPre(l) => format!("blocks.{l}.hook_resid_pre"),
            Hook::ResidPost(l) => format!("blocks.{l}.hook_resid_post"),
            Hook::MlpOut(l) => format!("blocks.{l}.hook_mlp_out"),
            Hook::AttnOut(l) => format!("blocks.{l}.hook_attn_out"),
        }
    }
    /// Residual state index the steering direction is added after (for `Controls::steering`).
    pub fn steer_layer(&self) -> Option<usize> {
        match self {
            Hook::ResidPre(0) => None,
            Hook::ResidPre(l) => Some(l - 1),
            Hook::ResidPost(l) | Hook::MlpOut(l) | Hook::AttnOut(l) => Some(*l),
        }
    }
    /// The activations at this hook from a trace (tokens × hidden), recorded with states and parts.
    pub fn read(&self, trace: &crate::model::Trace) -> Option<Vec<f32>> {
        match self {
            Hook::ResidPre(l) => trace.states.get(*l).cloned(),
            Hook::ResidPost(l) => trace.states.get(l + 1).cloned(),
            Hook::AttnOut(l) => trace.attention_out.get(*l).cloned(),
            Hook::MlpOut(l) => {
                let (s0, s1, a) = (trace.states.get(*l)?, trace.states.get(l + 1)?, trace.attention_out.get(*l)?);
                Some(s1.iter().zip(s0).zip(a).map(|((x, y), z)| x - y - z).collect())
            }
        }
    }
    pub fn record(&self) -> crate::model::Record {
        let parts = matches!(self, Hook::MlpOut(_) | Hook::AttnOut(_));
        crate::model::Record { states: true, parts, ..Default::default() }
    }
}

#[derive(Debug, Clone)]
pub struct Sae {
    pub d_in: usize,
    pub d_sae: usize,
    pub w_enc: Vec<f32>,
    pub b_enc: Vec<f32>,
    pub w_dec: Vec<f32>,
    pub b_dec: Vec<f32>,
    pub threshold: Option<Vec<f32>>,
    pub activation: Activation,
    pub apply_b_dec_to_input: bool,
    pub hook: Hook,
    pub name: String,
    pub source: Option<PathBuf>,
}

fn read_all(src: &dyn modeldive_core::Source, names: &[&str]) -> Result<Option<(Vec<f32>, Vec<u64>)>> {
    for n in names {
        if let Some(t) = src.tensors().iter().find(|t| t.name == *n) {
            return Ok(Some((src.read_range(&t.name, 0, t.numel())?, t.shape.clone())));
        }
    }
    Ok(None)
}

impl Sae {
    /// Open a SAELens folder (cfg.json + sae_weights.safetensors), a Gemma Scope `params.npz`
    /// (or its folder), or a bare safetensors with W_enc/W_dec/b_enc/b_dec.
    pub fn open(path: &Path) -> Result<Sae> {
        let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
        let cfg = std::fs::read_to_string(dir.join("cfg.json")).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_else(Json::object);
        let weights = if path.is_dir() {
            ["sae_weights.safetensors", "params.npz", "model.safetensors"].iter().map(|f| dir.join(f)).find(|p| p.is_file()).ok_or_else(|| Error::new("No sae_weights.safetensors or params.npz in this folder."))?
        } else {
            path.to_path_buf()
        };
        let src = modeldive_core::readers::open(&weights)?;
        let (w_enc, shape) = read_all(src.as_ref(), &["W_enc", "w_enc", "encoder.weight"])?.ok_or_else(|| Error::new("No W_enc in this file: not a sparse autoencoder."))?;
        if shape.len() != 2 {
            return Err(Error::new("W_enc is not a matrix."));
        }
        let torch = src.tensors().iter().any(|t| t.name == "encoder.weight");
        // encoder.weight / decoder.weight (torch Linear, out × in) are stored transposed.
        let (d_in, d_sae) = if torch { (shape[1] as usize, shape[0] as usize) } else { (shape[0] as usize, shape[1] as usize) };
        let w_enc = if torch { transpose(&w_enc, d_in, d_sae) } else { w_enc };
        let (w_dec, dshape) = read_all(src.as_ref(), &["W_dec", "w_dec", "decoder.weight"])?.ok_or_else(|| Error::new("No W_dec in this file."))?;
        let torch_dec = src.tensors().iter().any(|t| t.name == "decoder.weight");
        let w_dec = if torch_dec || dshape.first().copied() != Some(d_sae as u64) { transpose(&w_dec, d_sae, d_in) } else { w_dec };
        let b_enc = read_all(src.as_ref(), &["b_enc", "encoder.bias"])?.map(|v| v.0).unwrap_or_else(|| vec![0.0; d_sae]);
        let b_dec = read_all(src.as_ref(), &["b_dec", "decoder.bias"])?.map(|v| v.0).unwrap_or_else(|| vec![0.0; d_in]);
        let threshold = read_all(src.as_ref(), &["threshold", "log_threshold"])?.map(|(v, _)| if src.tensors().iter().any(|t| t.name == "log_threshold") { v.iter().map(|x| x.exp()).collect() } else { v });
        let s = |k: &str| cfg.get(k).and_then(Json::as_str).map(str::to_string);
        let arch = s("architecture").unwrap_or_default();
        let act_fn = s("activation_fn_str").or_else(|| s("activation_fn")).unwrap_or_default();
        let k = cfg.at(&["activation_fn_kwargs", "k"]).and_then(Json::as_i64).or_else(|| cfg.get("k").and_then(Json::as_i64));
        let activation = if arch == "jumprelu" || (threshold.is_some() && arch.is_empty()) {
            Activation::JumpRelu
        } else if arch == "topk" || act_fn == "topk" {
            Activation::TopK(k.unwrap_or(32).max(1) as usize)
        } else {
            Activation::Relu
        };
        // Gemma Scope: the layer from the folder name (layer_12/width_16k/average_l0_71).
        let from_path = || -> Option<usize> { weights.to_string_lossy().split(['/', '\\']).find_map(|p| p.strip_prefix("layer_").and_then(|n| n.parse().ok())) };
        let hook = s("hook_name").or_else(|| s("hook_point")).and_then(|h| Hook::parse(&h)).or_else(|| from_path().map(Hook::ResidPost)).unwrap_or(Hook::ResidPost(0));
        let gemma_scope = weights.extension().is_some_and(|e| e == "npz");
        let apply = cfg.get("apply_b_dec_to_input").and_then(Json::as_bool).unwrap_or(!gemma_scope && activation != Activation::JumpRelu);
        if let Some(norm) = s("normalize_activations") {
            if norm != "none" && !norm.is_empty() {
                return Err(Error::new(format!("This SAE normalises its inputs ({norm}), which is not supported yet.")));
            }
        }
        let name = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        Ok(Sae { d_in, d_sae, w_enc, b_enc, w_dec, b_dec, threshold, activation, apply_b_dec_to_input: apply, hook, name, source: Some(path.to_path_buf()) })
    }

    /// Feature activations (n × d_sae) for `n` input rows.
    pub fn encode(&self, x: &[f32], n: usize) -> Vec<f32> {
        let (d, f) = (self.d_in, self.d_sae);
        let mut input = x.to_vec();
        if self.apply_b_dec_to_input {
            for row in input.chunks_mut(d) {
                for (v, b) in row.iter_mut().zip(&self.b_dec) {
                    *v -= b;
                }
            }
        }
        let mut pre = vec![0f32; n * f];
        for row in pre.chunks_mut(f) {
            row.copy_from_slice(&self.b_enc);
        }
        sgemm(false, false, n, f, d, 1.0, &input, &self.w_enc, 1.0, &mut pre);
        for row in pre.chunks_mut(f) {
            activate(row, &self.activation, self.threshold.as_deref());
        }
        pre
    }

    pub fn decode(&self, feats: &[f32], n: usize) -> Vec<f32> {
        let (d, f) = (self.d_in, self.d_sae);
        let mut out = vec![0f32; n * d];
        for row in out.chunks_mut(d) {
            row.copy_from_slice(&self.b_dec);
        }
        sgemm(false, false, n, d, f, 1.0, feats, &self.w_dec, 1.0, &mut out);
        out
    }

    /// The decoder direction of a feature.
    pub fn direction(&self, feature: usize) -> &[f32] {
        &self.w_dec[feature * self.d_in..(feature + 1) * self.d_in]
    }

    /// Save in SAELens's layout (cfg.json + sae_weights.safetensors) under `dir`.
    pub fn save(&self, dir: &Path, extra: Json) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = vec![
            ("W_enc".into(), vec![self.d_in, self.d_sae], &self.w_enc),
            ("W_dec".into(), vec![self.d_sae, self.d_in], &self.w_dec),
            ("b_enc".into(), vec![self.d_sae], &self.b_enc),
            ("b_dec".into(), vec![self.d_in], &self.b_dec),
        ];
        if let Some(t) = &self.threshold {
            tensors.push(("threshold".into(), vec![self.d_sae], t));
        }
        write_safetensors(&dir.join("sae_weights.safetensors"), &tensors, &[("modeldive", "sae")])?;
        let (arch, act, k) = match self.activation {
            Activation::Relu => ("standard", "relu", Json::Null),
            Activation::TopK(k) => ("topk", "topk", Json::from(k as i64)),
            Activation::JumpRelu => ("jumprelu", "relu", Json::Null),
        };
        let mut cfg = obj! {
            "architecture" => arch, "d_in" => self.d_in as i64, "d_sae" => self.d_sae as i64, "hook_name" => self.hook.name(),
            "hook_layer" => match self.hook { Hook::ResidPre(l) | Hook::ResidPost(l) | Hook::MlpOut(l) | Hook::AttnOut(l) => l as i64 },
            "activation_fn_str" => act, "apply_b_dec_to_input" => self.apply_b_dec_to_input, "normalize_activations" => "none",
            "dtype" => "float32", "trained_by" => "ModelDive",
        };
        if !k.is_null() {
            cfg.insert("activation_fn_kwargs", obj! { "k" => k });
        }
        cfg.insert("training", extra);
        std::fs::write(dir.join("cfg.json"), cfg.to_pretty())?;
        Ok(())
    }
}

fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    // v is cols × rows (torch Linear: out × in); return rows × cols.
    let mut out = vec![0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = v[c * rows + r];
        }
    }
    out
}

fn activate(row: &mut [f32], act: &Activation, threshold: Option<&[f32]>) {
    match act {
        Activation::Relu => row.iter_mut().for_each(|v| *v = v.max(0.0)),
        Activation::JumpRelu => {
            for (i, v) in row.iter_mut().enumerate() {
                let t = threshold.and_then(|t| t.get(i)).copied().unwrap_or(0.0);
                if *v <= t {
                    *v = 0.0;
                }
            }
        }
        Activation::TopK(k) => {
            let k = (*k).min(row.len());
            if k == 0 {
                row.fill(0.0);
                return;
            }
            let mut idx: Vec<usize> = (0..row.len()).collect();
            idx.select_nth_unstable_by(k - 1, |&a, &b| row[b].total_cmp(&row[a]));
            let keep: std::collections::HashSet<usize> = idx[..k].iter().copied().collect();
            for (i, v) in row.iter_mut().enumerate() {
                if !keep.contains(&i) || *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
}

/// Reconstruction quality on `n` rows: (MSE per element, mean L0, explained variance,
/// fraction of variance unexplained when the reconstruction is spliced in is left to the caller).
pub fn quality(sae: &Sae, x: &[f32], n: usize) -> (f32, f32, f32) {
    let f = sae.encode(x, n);
    let r = sae.decode(&f, n);
    let d = sae.d_in;
    let l0 = f.iter().filter(|&&v| v > 0.0).count() as f32 / n.max(1) as f32;
    let err: f64 = x.iter().zip(&r).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let mut mean = vec![0f64; d];
    for row in x.chunks(d) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += *v as f64 / n as f64;
        }
    }
    let var: f64 = x.chunks(d).map(|row| row.iter().zip(&mean).map(|(v, m)| (*v as f64 - m).powi(2)).sum::<f64>()).sum();
    ((err / x.len().max(1) as f64) as f32, l0, (1.0 - err / var.max(1e-30)) as f32)
}

/// Activations at `hook` over the corpus (every `skip`-th token, at most `limit`).
pub fn collect(m: &crate::model::Model, docs: &[Vec<u32>], hook: Hook, limit: usize, skip: usize, progress: &dyn Fn(f64)) -> Result<Vec<f32>> {
    let d = m.hidden;
    let mut x = Vec::new();
    for ids in docs {
        if x.len() / d >= limit {
            break;
        }
        progress((x.len() / d) as f64 / limit.max(1) as f64);
        for w in ids.chunks(128) {
            crate::stop::check()?;
            let mut trace = crate::model::Trace::default();
            m.forward(w, &mut m.new_cache(), &crate::model::Controls::default(), hook.record(), &mut trace)?;
            let acts = hook.read(&trace).unwrap_or_default();
            // The first position of a window is an attention sink with an outsized norm: skip it.
            for (i, row) in acts.chunks(d).enumerate().skip(1) {
                if i % skip.max(1) == 0 && x.len() / d < limit {
                    x.extend_from_slice(row);
                }
            }
        }
    }
    progress(1.0);
    Ok(x)
}

// ---------------------------------------------------------------------------------------------
// Training

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub d_sae: usize,
    /// Relu (L1 coefficient below) or TopK(k).
    pub activation: Activation,
    pub l1: f32,
    pub lr: f32,
    pub batch: usize,
    pub steps: usize,
    /// Resample features that did not fire in the last `resample_every` steps (0 = never).
    pub resample_every: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig { d_sae: 2048, activation: Activation::TopK(32), l1: 5.0, lr: 4e-4, batch: 512, steps: 1500, resample_every: 250, seed: 7 }
    }
}

/// One point of the training curves.
#[derive(Debug, Clone, Copy, Default)]
pub struct Point {
    pub step: usize,
    pub mse: f32,
    pub l0: f32,
    pub explained: f32,
    /// Fraction of features that have not fired for `resample_every` steps (or since the start).
    pub dead: f32,
    pub resampled: usize,
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n] }
    }
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, t: usize) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (c1, c2) = (1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32));
        for i in 0..w.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            w[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + eps);
        }
    }
}

/// Train an SAE on activations `x` (n × d). `each` sees every logged point (every 10 steps and
/// the last); returning false stops early. Inputs are not normalised; b_dec starts at the mean.
pub fn train(x: &[f32], n: usize, d: usize, hook: Hook, cfg: &TrainConfig, mut each: impl FnMut(&Point) -> bool) -> Result<(Sae, Vec<Point>)> {
    if matches!(cfg.activation, Activation::JumpRelu) {
        return Err(Error::new(
            "SAE training supports ReLU (with L1 sparsity) and TopK activations; JumpReLU threshold training via straight-through estimators is not implemented — choose TopK or ReLU.",
        ));
    }
    if n < cfg.batch.max(2) {
        return Err(Error::new(format!("Training needs at least {} activations; there are {n}.", cfg.batch.max(2))));
    }
    let f = cfg.d_sae;
    let mut rng = crate::inspect::Rng::new(cfg.seed);
    let mut gauss = || {
        let (u1, u2) = (rng.next_f32().max(1e-7), rng.next_f32());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    };
    // Decoder rows random unit vectors (norm 0.1 × √d scale is irrelevant after normalising); encoder = decoderᵀ.
    let mut w_dec: Vec<f32> = (0..f * d).map(|_| gauss()).collect();
    for row in w_dec.chunks_mut(d) {
        let nrm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        row.iter_mut().for_each(|v| *v /= nrm);
    }
    let mut w_enc = transpose(&w_dec, d, f);
    let mut b_enc = vec![0f32; f];
    let mut b_dec = vec![0f32; d];
    for row in x.chunks(d).take(n) {
        for (b, v) in b_dec.iter_mut().zip(row) {
            *b += v / n as f32;
        }
    }
    let (mut a_we, mut a_be, mut a_wd, mut a_bd) = (Adam::new(d * f), Adam::new(f), Adam::new(f * d), Adam::new(d));
    let mut last_fired = vec![0usize; f];
    let mut points = Vec::new();
    let mut resampled_total = 0usize;
    let b = cfg.batch;
    let mut order: Vec<usize> = (0..n).collect();
    let mut cursor = n;
    let (mut xb, mut xc) = (vec![0f32; b * d], vec![0f32; b * d]);
    let (mut pre, mut dpre) = (vec![0f32; b * f], vec![0f32; b * f]);
    let mut recon = vec![0f32; b * d];
    let (mut g_we, mut g_wd) = (vec![0f32; d * f], vec![0f32; f * d]);
    let mut tmp = vec![0f32; b * d];
    for step in 1..=cfg.steps {
        crate::stop::check()?;
        for r in 0..b {
            if cursor >= n {
                for i in (1..n).rev() {
                    let j = (rng.next_f32() * (i + 1) as f32) as usize % (i + 1);
                    order.swap(i, j);
                }
                cursor = 0;
            }
            let src = order[cursor];
            cursor += 1;
            xb[r * d..(r + 1) * d].copy_from_slice(&x[src * d..(src + 1) * d]);
        }
        // Encode.
        for r in 0..b {
            for k in 0..d {
                xc[r * d + k] = xb[r * d + k] - b_dec[k];
            }
        }
        for row in pre.chunks_mut(f) {
            row.copy_from_slice(&b_enc);
        }
        sgemm(false, false, b, f, d, 1.0, &xc, &w_enc, 1.0, &mut pre);
        let mut feats = pre.clone();
        for row in feats.chunks_mut(f) {
            activate(row, &cfg.activation, None);
        }
        // Decode.
        for row in recon.chunks_mut(d) {
            row.copy_from_slice(&b_dec);
        }
        sgemm(false, false, b, d, f, 1.0, &feats, &w_dec, 1.0, &mut recon);
        // Loss = mean over batch of ‖x̂ − x‖² (+ l1 Σ f_i ‖W_dec,i‖ for ReLU).
        let mut err2 = 0f64;
        for i in 0..b * d {
            let e = recon[i] - xb[i];
            err2 += (e as f64) * (e as f64);
            tmp[i] = 2.0 * e / b as f32;
        }
        let dec_norms: Vec<f32> = w_dec.chunks(d).map(|r| r.iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
        let l1 = matches!(cfg.activation, Activation::Relu).then_some(cfg.l1);
        // dL/dW_dec = featsᵀ · tmp (+ L1 term); dL/db_dec (decoder side) = Σ tmp.
        sgemm(true, false, f, d, b, 1.0, &feats, &tmp, 0.0, &mut g_wd);
        let mut g_bd = vec![0f32; d];
        for row in tmp.chunks(d) {
            for (g, v) in g_bd.iter_mut().zip(row) {
                *g += v;
            }
        }
        // dL/dfeats = tmp · W_decᵀ (+ l1 ‖W_dec,i‖ / b), masked by where features are on.
        sgemm(false, true, b, f, d, 1.0, &tmp, &w_dec, 0.0, &mut dpre);
        let mut fired = vec![false; f];
        let mut active = 0usize;
        for r in 0..b {
            for i in 0..f {
                let k = r * f + i;
                if feats[k] > 0.0 {
                    fired[i] = true;
                    active += 1;
                    if let Some(c) = l1 {
                        dpre[k] += c * dec_norms[i] / b as f32;
                    }
                } else {
                    dpre[k] = 0.0;
                }
            }
        }
        if let Some(c) = l1 {
            // ∂/∂W_dec,i of c Σ_r f_ri ‖W_dec,i‖ / b.
            let colsum: Vec<f32> = (0..f).map(|i| (0..b).map(|r| feats[r * f + i]).sum::<f32>() / b as f32).collect();
            for i in 0..f {
                if colsum[i] > 0.0 {
                    let s = c * colsum[i] / dec_norms[i].max(1e-12);
                    for k in 0..d {
                        g_wd[i * d + k] += s * w_dec[i * d + k];
                    }
                }
            }
        }
        sgemm(true, false, d, f, b, 1.0, &xc, &dpre, 0.0, &mut g_we);
        let mut g_be = vec![0f32; f];
        for row in dpre.chunks(f) {
            for (g, v) in g_be.iter_mut().zip(row) {
                *g += v;
            }
        }
        // b_dec also enters the encoder input with a minus sign: − Σ_r dpre_r W_encᵀ.
        sgemm(false, true, b, d, f, 1.0, &dpre, &w_enc, 0.0, &mut tmp);
        for row in tmp.chunks(d) {
            for (g, v) in g_bd.iter_mut().zip(row) {
                *g -= v;
            }
        }
        a_we.step(&mut w_enc, &g_we, cfg.lr, step);
        a_be.step(&mut b_enc, &g_be, cfg.lr, step);
        a_wd.step(&mut w_dec, &g_wd, cfg.lr, step);
        a_bd.step(&mut b_dec, &g_bd, cfg.lr, step);
        if matches!(cfg.activation, Activation::TopK(_)) {
            for row in w_dec.chunks_mut(d) {
                let nrm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                row.iter_mut().for_each(|v| *v /= nrm);
            }
        }
        for (i, on) in fired.iter().enumerate() {
            if *on {
                last_fired[i] = step;
            }
        }
        let window = if cfg.resample_every > 0 { cfg.resample_every } else { 250 };
        let dead: Vec<usize> = (0..f).filter(|&i| step - last_fired[i] >= window).collect();
        let mut resampled = 0;
        if cfg.resample_every > 0 && step % cfg.resample_every == 0 && step < cfg.steps * 4 / 5 && !dead.is_empty() {
            // Re-initialise dead features towards inputs the SAE reconstructs worst (Anthropic's recipe, simplified).
            let mut worst: Vec<(f32, usize)> = (0..b).map(|r| ((0..d).map(|k| (recon[r * d + k] - xb[r * d + k]).powi(2)).sum::<f32>(), r)).collect();
            worst.sort_by(|p, q| q.0.total_cmp(&p.0));
            let alive_norm = {
                let alive: Vec<usize> = (0..f).filter(|i| !dead.contains(i)).collect();
                if alive.is_empty() { 1.0 } else { alive.iter().map(|&i| (0..d).map(|k| w_enc[k * f + i].powi(2)).sum::<f32>().sqrt()).sum::<f32>() / alive.len() as f32 }
            };
            for (j, &i) in dead.iter().enumerate() {
                let r = worst[j % worst.len()].1;
                let mut dir: Vec<f32> = (0..d).map(|k| xb[r * d + k] - recon[r * d + k]).collect();
                let nrm = dir.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                dir.iter_mut().for_each(|v| *v /= nrm);
                for k in 0..d {
                    w_dec[i * d + k] = dir[k];
                    w_enc[k * f + i] = dir[k] * alive_norm * 0.2;
                    a_we.m[k * f + i] = 0.0;
                    a_we.v[k * f + i] = 0.0;
                    a_wd.m[i * d + k] = 0.0;
                    a_wd.v[i * d + k] = 0.0;
                }
                b_enc[i] = 0.0;
                a_be.m[i] = 0.0;
                a_be.v[i] = 0.0;
                last_fired[i] = step;
            }
            resampled = dead.len();
            resampled_total += resampled;
        }
        if step % 10 == 0 || step == cfg.steps || step == 1 {
            let mse = (err2 / (b * d) as f64) as f32;
            let mut mean_b = vec![0f64; d];
            for row in xb.chunks_exact(d) {
                for (m, &v) in mean_b.iter_mut().zip(row) {
                    *m += v as f64 / b as f64;
                }
            }
            let var_batch: f64 = xb
                .chunks_exact(d)
                .map(|row| row.iter().zip(&mean_b).map(|(&v, &m)| (v as f64 - m).powi(2)).sum::<f64>())
                .sum::<f64>();
            let explained = (1.0 - err2 / var_batch.max(1e-30)) as f32;
            let p = Point { step, mse, l0: active as f32 / b as f32, explained, dead: dead.len() as f32 / f as f32, resampled };
            points.push(p);
            if !each(&p) {
                break;
            }
        }
    }
    let _ = resampled_total;
    let sae = Sae { d_in: d, d_sae: f, w_enc, b_enc, w_dec, b_dec, threshold: None, activation: cfg.activation.clone(), apply_b_dec_to_input: true, hook, name: "trained".into(), source: None };
    Ok((sae, points))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hooks_parse() {
        assert_eq!(Hook::parse("blocks.8.hook_resid_pre"), Some(Hook::ResidPre(8)));
        assert_eq!(Hook::ResidPost(3).steer_layer(), Some(3));
        assert_eq!(Hook::ResidPre(0).steer_layer(), None);
    }

    #[test]
    fn topk_keeps_k() {
        let mut r = vec![0.5, -1.0, 2.0, 0.1, 3.0];
        activate(&mut r, &Activation::TopK(2), None);
        assert_eq!(r, vec![0.0, 0.0, 2.0, 0.0, 3.0]);
    }

    #[test]
    fn training_learns_sparse_codes() {
        // Data made of 8 sparse directions in 16 dimensions: a TopK-2 SAE should explain most of it.
        let (d, n) = (16, 2048);
        let mut rng = crate::inspect::Rng::new(3);
        let dirs: Vec<Vec<f32>> = (0..8).map(|i| (0..d).map(|k| if k == i * 2 || k == i * 2 + 1 { 1.0 } else { 0.0 }).collect()).collect();
        let mut x = vec![0f32; n * d];
        for r in 0..n {
            for _ in 0..2 {
                let j = (rng.next_f32() * 8.0) as usize % 8;
                let a = 1.0 + rng.next_f32();
                for k in 0..d {
                    x[r * d + k] += a * dirs[j][k];
                }
            }
        }
        let cfg = TrainConfig { d_sae: 16, activation: Activation::TopK(2), lr: 1e-2, batch: 128, steps: 400, resample_every: 100, ..Default::default() };
        let (sae, pts) = train(&x, n, d, Hook::ResidPost(0), &cfg, |_| true).unwrap();
        let (_, l0, ev) = quality(&sae, &x, n);
        assert!(l0 <= 2.0 + 1e-6);
        assert!(ev > 0.8, "explained variance {ev}, curve {:?}", pts.last());
    }
}
