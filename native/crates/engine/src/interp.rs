//! Interpretability beyond the basic probes: a token-probability report with forking, the tuned
//! lens and the component (head / MLP) lens, contrastive attribution to input tokens (occlusion,
//! gradient × input, integrated gradients), the per-head direct logit decomposition and its
//! contribution graph, corpus scans for max-activating examples, and CKA between layers or models.
//!
//! Gradients are taken by central finite differences of whole forward passes, not by a backward
//! pass: summed over the embedding dimensions, gradient × input of a token is exactly the
//! directional derivative of the metric along that token's own embedding row, so each token
//! costs two forwards (integrated gradients: two per token per step). The cost is reported.

use modeldive_core::{obj, Error, Result};

use crate::inspect::{entropy_bits, top_k, Flow, Sampling, Session};
use crate::model::{softmax_vec, Controls, Model, Record, Trace};
use crate::ops::NormKind;

// ---------------------------------------------------------------------------------------------
// 1. Token-probability report

/// One position of a text, as the model read it.
#[derive(Debug, Clone)]
pub struct TokenRow {
    pub token: u32,
    /// Probability the model gave this token before seeing it (None for the first token).
    pub p: Option<f32>,
    /// −log2 p, in bits.
    pub surprisal: Option<f32>,
    /// Entropy (bits) of the distribution that predicted this token.
    pub entropy: Option<f32>,
    /// Rank of this token in that distribution (0 = the top choice).
    pub rank: Option<usize>,
    /// The top-k next tokens after this position, and that distribution's entropy.
    pub next: Vec<(u32, f32)>,
    pub next_entropy: f32,
}

/// Every position's top-k next-token probabilities, entropy and surprisal (temperature 1).
pub fn token_report(model: &Model, ids: &[u32], controls: &Controls, k: usize) -> Result<Vec<TokenRow>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut cache = model.new_cache();
    let logits = model.forward(ids, &mut cache, controls, Record::default(), &mut Trace::default())?;
    let v = model.vocab;
    let mut rows: Vec<TokenRow> = Vec::with_capacity(ids.len());
    let mut prev: Option<Vec<f32>> = None;
    for (i, &tok) in ids.iter().enumerate() {
        let probs = softmax_vec(&logits[i * v..(i + 1) * v]);
        let (p, surprisal, entropy, rank) = match &prev {
            Some(q) => {
                let p = q.get(tok as usize).copied().unwrap_or(0.0);
                let rank = q.iter().filter(|&&x| x > p).count();
                (Some(p), Some(-(p.max(1e-30)).log2()), Some(entropy_bits(q)), Some(rank))
            }
            None => (None, None, None, None),
        };
        rows.push(TokenRow { token: tok, p, surprisal, entropy, rank, next: top_k(&probs, k), next_entropy: entropy_bits(&probs) });
        prev = Some(probs);
    }
    Ok(rows)
}

/// Fork: keep `prefix`, put `alternative` next and continue for up to `max` tokens.
/// Returns the whole new sequence (prefix, the alternative, the continuation).
pub fn fork(model: &Model, prefix: &[u32], alternative: u32, s: &Sampling, max: usize, stop: &[u32]) -> Result<Vec<u32>> {
    let mut ids = prefix.to_vec();
    ids.push(alternative);
    if max == 0 || stop.contains(&alternative) {
        return Ok(ids);
    }
    let mut session = Session::new(model);
    let steps = session.generate(&ids, s, max, stop, |_| Flow::Continue)?;
    ids.extend(steps.iter().map(|st| st.token));
    Ok(ids)
}

// ---------------------------------------------------------------------------------------------
// 2. Lenses

/// A tuned lens: per residual state (the embedding and every layer but the last), an affine
/// translator `h + W h + b` applied before the final norm and the output head
/// (Belrose et al. 2023's parameterisation; `W` is `d × d`, out × in, as torch's Linear).
#[derive(Debug, Clone)]
pub struct TunedLens {
    pub hidden: usize,
    /// (weight d×d, bias d) per state index 0..layers.
    pub translators: Vec<(Vec<f32>, Vec<f32>)>,
    /// How it was made (shown in the view; saved in the file's metadata).
    pub note: String,
}

impl TunedLens {
    pub fn identity(hidden: usize, states: usize) -> TunedLens {
        TunedLens { hidden, translators: (0..states).map(|_| (vec![0.0; hidden * hidden], vec![0.0; hidden])).collect(), note: String::new() }
    }

    /// Translate `n` rows of state `index`. States past the translators are returned unchanged.
    pub fn translate(&self, index: usize, h: &[f32], n: usize) -> Vec<f32> {
        let d = self.hidden;
        let Some((w, b)) = self.translators.get(index) else { return h.to_vec() };
        let mut out = h.to_vec();
        modeldive_analysis::linalg::sgemm(false, true, n, d, d, 1.0, h, w, 1.0, &mut out);
        for row in out.chunks_mut(d) {
            for (o, bv) in row.iter_mut().zip(b) {
                *o += bv;
            }
        }
        out
    }

    /// Next-token logits through the lens for `n` rows of state `index`.
    pub fn logits(&self, model: &Model, index: usize, h: &[f32], n: usize) -> Vec<f32> {
        model.logits(&self.translate(index, h, n), n)
    }

    /// Save as safetensors, with tuned-lens's tensor names (`layer_translators.N.weight|bias`).
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        let d = self.hidden;
        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = Vec::new();
        for (i, (w, b)) in self.translators.iter().enumerate() {
            tensors.push((format!("layer_translators.{i}.weight"), vec![d, d], w));
            tensors.push((format!("layer_translators.{i}.bias"), vec![d], b));
        }
        write_safetensors(path, &tensors, &[("modeldive", "tuned-lens"), ("note", &self.note)])
    }

    pub fn load(path: &std::path::Path) -> Result<TunedLens> {
        let src = modeldive_core::readers::open(path)?;
        let mut translators = Vec::new();
        let mut hidden = 0;
        for i in 0.. {
            let w = format!("layer_translators.{i}.weight");
            let Some(info) = src.tensors().iter().find(|t| t.name == w) else { break };
            hidden = info.shape.first().copied().unwrap_or(0) as usize;
            let weight = src.read_range(&w, 0, info.numel())?;
            let bias = src.read_range(&format!("layer_translators.{i}.bias"), 0, hidden as u64)?;
            translators.push((weight, bias));
        }
        if translators.is_empty() {
            return Err(Error::new("No layer_translators.N.weight tensors in this file: it is not a tuned lens."));
        }
        let note = src.metadata().get("note").and_then(modeldive_core::Json::as_str).unwrap_or("").to_string();
        Ok(TunedLens { hidden, translators, note })
    }
}

/// Atomically write `bytes` to `path` via a unique `.part` sibling, `sync_all()`, and `rename()`,
/// removing the temp file automatically if any step fails.
pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{name}.{}.{seq}.part", std::process::id()));
    struct Guard {
        path: std::path::PathBuf,
        armed: bool,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if self.armed {
                std::fs::remove_file(&self.path).ok();
            }
        }
    }
    let mut guard = Guard { path: tmp.clone(), armed: true };
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    guard.armed = false;
    Ok(())
}

/// Write f32 tensors to a safetensors file.
pub fn write_safetensors(path: &std::path::Path, tensors: &[(String, Vec<usize>, &[f32])], metadata: &[(&str, &str)]) -> Result<()> {
    use modeldive_core::Json;
    let mut header = Json::object();
    let mut meta = Json::object();
    for (k, v) in metadata {
        meta.insert(*k, *v);
    }
    header.insert("__metadata__", meta);
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let bytes = data.len() * 4;
        let mut t = Json::object();
        t.insert("dtype", "F32");
        t.insert("shape", Json::Array(shape.iter().map(|&s| Json::from(s as i64)).collect()));
        t.insert("data_offsets", Json::Array(vec![Json::from(offset as i64), Json::from((offset + bytes) as i64)]));
        header.insert(name.clone(), t);
        offset += bytes;
    }
    let mut text = header.to_compact().into_bytes();
    while !text.len().is_multiple_of(8) {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + text.len() + offset);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&text);
    for (_, _, data) in tensors {
        for v in data.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_atomic(path, &out)
}

/// Residual states of every layer for a set of token windows: `states[i]` is tokens × hidden
/// for state index i (0 = embedding, layers + 1 entries), at most `limit` tokens in all.
pub fn collect_states(model: &Model, docs: &[Vec<u32>], limit: usize, progress: &dyn Fn(f64)) -> Result<Vec<Vec<f32>>> {
    let mut states: Vec<Vec<f32>> = vec![Vec::new(); model.layers() + 1];
    let mut seen = 0usize;
    for ids in docs {
        if seen >= limit {
            break;
        }
        let ids = &ids[..ids.len().min(limit - seen)];
        if ids.is_empty() {
            continue;
        }
        let mut trace = Trace::default();
        model.forward(ids, &mut model.new_cache(), &Controls::default(), Record { states: true, ..Default::default() }, &mut trace)?;
        for (dst, src) in states.iter_mut().zip(&trace.states) {
            dst.extend_from_slice(src);
        }
        seen += ids.len();
        progress(seen as f64 / limit as f64);
    }
    Ok(states)
}

/// Fit a tuned lens by ridge regression of the final residual state on each earlier state
/// (closed form, one Cholesky solve per layer). This is the linear-shortcut objective of
/// Din et al. 2023 in tuned-lens's parameterisation; the original tuned lens minimises the KL
/// to the final distribution by SGD instead, which costs a vocabulary-sized backward per token.
/// `ridge` is relative to the mean diagonal of each Gram matrix.
pub fn train_tuned_lens(model: &Model, docs: &[Vec<u32>], limit: usize, ridge: f32, progress: &dyn Fn(f64, &'static str)) -> Result<TunedLens> {
    let d = model.hidden;
    let states = collect_states(model, docs, limit, &|f| progress(0.3 * f, "Reading the corpus"))?;
    let n = states[0].len() / d;
    if n < 16 {
        return Err(Error::new("The corpus is too short to fit a tuned lens (fewer than 16 tokens)."));
    }
    let layers = model.layers();
    let last = &states[layers];
    let mut lens = TunedLens::identity(d, layers);
    let mean = |x: &[f32]| -> Vec<f32> {
        let mut m = vec![0f32; d];
        for row in x.chunks(d) {
            for (a, b) in m.iter_mut().zip(row) {
                *a += b;
            }
        }
        m.iter_mut().for_each(|v| *v /= n as f32);
        m
    };
    for (l, x_raw) in states.iter().take(layers).enumerate() {
        crate::stop::check()?;
        progress(0.3 + 0.7 * l as f64 / layers as f64, "Fitting the translators");
        let mx = mean(x_raw);
        // y = final − h (the translator is residual).
        let mut y: Vec<f32> = last.iter().zip(x_raw).map(|(a, b)| a - b).collect();
        let my = mean(&y);
        let mut x = x_raw.clone();
        for (rx, ry) in x.chunks_mut(d).zip(y.chunks_mut(d)) {
            for k in 0..d {
                rx[k] -= mx[k];
                ry[k] -= my[k];
            }
        }
        let mut g = vec![0f32; d * d];
        modeldive_analysis::linalg::sgemm(true, false, d, d, n, 1.0, &x, &x, 0.0, &mut g);
        let mut c = vec![0f32; d * d];
        modeldive_analysis::linalg::sgemm(true, false, d, d, n, 1.0, &x, &y, 0.0, &mut c);
        let mut g64: Vec<f64> = g.iter().map(|&v| v as f64).collect();
        let diag = (0..d).map(|i| g64[i * d + i]).sum::<f64>() / d as f64;
        let lambda = (ridge as f64).max(1e-6) * diag.max(1e-12);
        for i in 0..d {
            g64[i * d + i] += lambda;
        }
        let c64: Vec<f64> = c.iter().map(|&v| v as f64).collect();
        let b = modeldive_analysis::linalg::solve_spd(&g64, d, &c64, d).ok_or_else(|| Error::new("The tuned-lens system is not positive definite; raise the ridge."))?;
        // b is Wᵀ (in × out); store W as out × in.
        let mut w = vec![0f32; d * d];
        for i in 0..d {
            for o in 0..d {
                w[o * d + i] = b[i * d + o] as f32;
            }
        }
        let mut bias = my.clone();
        for o in 0..d {
            let s: f32 = (0..d).map(|i| w[o * d + i] * mx[i]).sum();
            bias[o] -= s;
        }
        lens.translators[l] = (w, bias);
    }
    lens.note = format!("ridge fit on {n} tokens, ridge {ridge}");
    progress(1.0, "Done");
    Ok(lens)
}

/// Mean KL(final ‖ lens) in nats per state, plain logit lens and (when given) the tuned lens,
/// over all positions of `ids`. Returns (plain, tuned) per state index 0..=layers.
pub fn lens_kl(model: &Model, ids: &[u32], lens: Option<&TunedLens>) -> Result<(Vec<f32>, Vec<f32>)> {
    let d = model.hidden;
    let n = ids.len();
    let mut trace = Trace::default();
    let fin = model.forward(ids, &mut model.new_cache(), &Controls::default(), Record { states: true, ..Default::default() }, &mut trace)?;
    let v = model.vocab;
    let kl = |logits: &[f32]| -> f32 { (0..n).map(|i| crate::inspect::kl_divergence(&fin[i * v..(i + 1) * v], &logits[i * v..(i + 1) * v])).sum::<f32>() / n as f32 };
    let mut plain = Vec::new();
    let mut tuned = Vec::new();
    for (i, s) in trace.states.iter().enumerate() {
        plain.push(kl(&model.logits(s, n)));
        if let Some(l) = lens {
            tuned.push(kl(&l.logits(model, i, s, n)));
        }
        let _ = d;
    }
    Ok((plain, tuned))
}

// ---------------------------------------------------------------------------------------------
// Per-head outputs and the logit decomposition

/// One forward with everything recorded (states, attention, the parts and the per-head mix).
pub fn full_trace(model: &Model, ids: &[u32], controls: &Controls) -> Result<(Trace, Vec<f32>)> {
    let mut trace = Trace::default();
    let logits = model.forward(ids, &mut model.new_cache(), controls, Record { states: true, attention: true, routing: false, parts: true, memory: false }, &mut trace)?;
    Ok((trace, logits))
}

/// What each head of `layer` wrote into the residual stream at `pos` (heads × hidden), and the
/// output projection's bias. Empty for layers without heads (recurrent or convolution mixers).
/// Exact for ordinary attention; for an output gate the gate is not applied (approximate).
pub fn head_outputs(model: &Model, trace: &Trace, layer: usize, pos: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
    let block = &model.blocks[layer];
    let d = model.hidden;
    let a = &block.attention;
    let zero_bias = || vec![0f32; d];
    if block.attention_free() || a.heads == 0 {
        return (Vec::new(), zero_bias());
    }
    let Some(mixed) = trace.mixed.get(layer) else { return (Vec::new(), zero_bias()) };
    let width = a.heads * a.v_dim;
    if mixed.len() < (pos + 1) * width || a.o.cols != width {
        return (Vec::new(), zero_bias());
    }
    let row = &mixed[pos * width..(pos + 1) * width];
    let bias = a.o.forward(&vec![0f32; width], 1);
    // All heads in one product: row h holds only head h's slice.
    let mut masked = vec![0f32; a.heads * width];
    for h in 0..a.heads {
        masked[h * width + h * a.v_dim..h * width + (h + 1) * a.v_dim].copy_from_slice(&row[h * a.v_dim..(h + 1) * a.v_dim]);
    }
    let out = a.o.forward(&masked, a.heads);
    let heads = (0..a.heads).map(|h| out[h * d..(h + 1) * d].iter().zip(&bias).map(|(x, b)| x - b).collect()).collect();
    (heads, bias)
}

/// A component of the residual stream at one position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Part {
    Embed,
    Head(usize, usize),
    /// The attention output projection's bias (or, for a mixer without heads, its whole output).
    Attn(usize),
    Mlp(usize),
    /// Norm bias and head bias: the part of the logit no component writes.
    Constant,
}

impl Part {
    pub fn label(&self) -> String {
        match self {
            Part::Embed => "embed".into(),
            Part::Head(l, h) => format!("L{l}H{h}"),
            Part::Attn(l) => format!("L{l} attn"),
            Part::Mlp(l) => format!("L{l} MLP"),
            Part::Constant => "bias".into(),
        }
    }
    pub fn layer(&self) -> Option<usize> {
        match self {
            Part::Head(l, _) | Part::Attn(l) | Part::Mlp(l) => Some(*l),
            _ => None,
        }
    }
}

/// The final norm with its scale held at the value it had on `h` (the TransformerLens
/// convention): a linear map `v ↦ u · centre(v)` per token direction.
pub struct FrozenRead {
    /// logit_scale · w_token ⊙ γ / σ.
    pub u: Vec<f32>,
    pub centre: bool,
    pub constant: f32,
}

impl FrozenRead {
    pub fn new(model: &Model, h_final: &[f32], token: u32) -> FrozenRead {
        let d = model.hidden;
        let w = crate::inspect::unembed_row(model, token);
        let (mut u, centre, mut constant) = match &model.final_norm {
            Some(n) => {
                let centre = n.kind == NormKind::Layer;
                let mean = if centre { h_final.iter().sum::<f32>() / d as f32 } else { 0.0 };
                let var = h_final.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
                let inv = 1.0 / (var + n.eps).sqrt();
                let u: Vec<f32> = (0..d).map(|i| w[i] * inv * n.weight.as_ref().map_or(1.0, |g| if n.offset { 1.0 + g[i] } else { g[i] })).collect();
                let c = n.bias.as_ref().map_or(0.0, |b| b.iter().zip(&w).map(|(x, y)| x * y).sum());
                (u, centre, c)
            }
            None => (w.clone(), false, 0.0),
        };
        // The head's own bias, if it has one.
        if let Some(head) = &model.head {
            if let Some(b) = head.bias.as_ref() {
                constant += b.get(token as usize).copied().unwrap_or(0.0);
            }
        }
        u.iter_mut().for_each(|v| *v *= model.logit_scale);
        constant *= model.logit_scale;
        FrozenRead { u, centre, constant }
    }

    pub fn read(&self, v: &[f32]) -> f32 {
        let mean = if self.centre { v.iter().sum::<f32>() / v.len() as f32 } else { 0.0 };
        v.iter().zip(&self.u).map(|(x, u)| (x - mean) * u).sum()
    }
}

/// The logit of `token` at `pos`, split into what every component wrote.
#[derive(Debug, Clone)]
pub struct Decomposition {
    pub token: u32,
    pub position: usize,
    pub parts: Vec<(Part, f32)>,
    /// The model's own logit, and the sum of the parts (equal up to rounding, a final soft cap,
    /// or post-norms that make the attention / MLP split approximate).
    pub logit: f32,
    pub sum: f32,
    /// The attention / MLP split is approximate (post-attention norms, output gates).
    pub approximate: bool,
}

pub fn decompose(model: &Model, ids: &[u32], trace: &Trace, logits: &[f32], pos: usize, token: u32) -> Decomposition {
    let d = model.hidden;
    let at = |s: &Vec<f32>| s[pos * d..(pos + 1) * d].to_vec();
    let fin = at(trace.states.last().expect("states"));
    let read = FrozenRead::new(model, &fin, token);
    let mut parts = vec![(Part::Embed, read.read(&at(&trace.states[0])))];
    let mut approximate = false;
    for l in 0..model.layers() {
        let block = &model.blocks[l];
        let delta: Vec<f32> = at(&trace.states[l + 1]).iter().zip(at(&trace.states[l])).map(|(a, b)| a - b).collect();
        let attn = trace.attention_out.get(l).map(at).unwrap_or_else(|| vec![0.0; d]);
        approximate |= block.post_attn_norm.is_some() || block.attention.output_gate.is_some() || block.layer_scalar != 1.0 || model.residual_scale != 1.0;
        let (heads, bias) = head_outputs(model, trace, l, pos);
        if heads.is_empty() {
            parts.push((Part::Attn(l), read.read(&attn)));
        } else {
            for (h, v) in heads.iter().enumerate() {
                parts.push((Part::Head(l, h), read.read(v)));
            }
            parts.push((Part::Attn(l), read.read(&bias)));
        }
        let mlp: Vec<f32> = delta.iter().zip(&attn).map(|(a, b)| a - b).collect();
        parts.push((Part::Mlp(l), read.read(&mlp)));
    }
    parts.push((Part::Constant, read.constant));
    let sum = parts.iter().map(|p| p.1).sum();
    let _ = ids;
    Decomposition { token, position: pos, parts, logit: logits[pos * model.vocab + token as usize], sum, approximate: approximate || model.final_softcap.is_some() }
}

/// The component lens: the top tokens each head and MLP of `layer` writes at `pos`, read through
/// the final norm (applied to the component alone) and the output head.
pub fn component_lens(model: &Model, trace: &Trace, layer: usize, pos: usize, k: usize) -> Vec<(Part, Vec<(u32, f32)>)> {
    let d = model.hidden;
    let mut out = Vec::new();
    let (heads, _) = head_outputs(model, trace, layer, pos);
    let mut rows: Vec<(Part, Vec<f32>)> = heads.into_iter().enumerate().map(|(h, v)| (Part::Head(layer, h), v)).collect();
    if rows.is_empty() {
        if let Some(a) = trace.attention_out.get(layer) {
            rows.push((Part::Attn(layer), a[pos * d..(pos + 1) * d].to_vec()));
        }
    }
    if let (Some(a), Some(s0), Some(s1)) = (trace.attention_out.get(layer), trace.states.get(layer), trace.states.get(layer + 1)) {
        let mlp = (0..d).map(|i| s1[pos * d + i] - s0[pos * d + i] - a[pos * d + i]).collect();
        rows.push((Part::Mlp(layer), mlp));
    }
    for (part, v) in rows {
        let logits = model.logits(&v, 1);
        out.push((part, top_k(&softmax_vec(&logits), k)));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// 3. Contrastive attribution to input tokens

#[derive(Debug, Clone, Default)]
pub struct Attribution {
    /// logit(A) − logit(B) at the last position: with the real input, and with every embedding zeroed.
    pub metric: f32,
    pub baseline: f32,
    /// Per input token: drop of the metric when that token's embedding is zeroed.
    pub occlusion: Vec<f32>,
    /// Per input token: gradient · embedding (back-propagated; finite differences as a fallback).
    pub grad_input: Vec<f32>,
    /// Per input token: integrated gradients from the zero baseline (their sum ≈ metric − baseline).
    pub integrated: Vec<f32>,
    pub forwards: usize,
    pub seconds: f64,
    /// True when the gradients were back-propagated (`train::engine_grad`), false for finite differences.
    pub exact: bool,
}

/// "Why A rather than B": attribution of logit(A) − logit(B) at the last position to the input
/// tokens. `steps` midpoint steps for integrated gradients (0 skips them), `eps` the relative
/// finite-difference step. Works for any model the engine runs (attention, recurrent, hybrid).
pub fn contrastive(model: &Model, ids: &[u32], base: &Controls, a: u32, b: u32, steps: usize, eps: f32, progress: &dyn Fn(f64)) -> Result<Attribution> {
    let started = std::time::Instant::now();
    let n = ids.len();
    if n == 0 {
        return Err(Error::new("Nothing to attribute: the text is empty."));
    }
    let d = model.hidden;
    let v = model.vocab;
    // The embedding rows the model would use (before any embedding scale), multimodal rows kept.
    let mut rows: Vec<Vec<f32>> = ids
        .iter()
        .map(|&id| {
            let mut r = vec![0f32; d];
            model.embed.row(id as usize, &mut r);
            r
        })
        .collect();
    for (p, r) in &base.inputs {
        if *p < n && r.len() == d {
            rows[*p] = r.clone();
        }
    }
    let total = 2 + n + 2 * n + 2 * n * steps;
    let count = std::cell::Cell::new(0usize);
    let metric = |scaled: &dyn Fn(usize) -> f32| -> Result<f32> {
        let mut c = base.clone();
        c.inputs = rows.iter().enumerate().map(|(i, r)| (i, r.iter().map(|x| x * scaled(i)).collect())).collect();
        let logits = model.forward(ids, &mut model.new_cache(), &c, Record::default(), &mut Trace::default())?;
        count.set(count.get() + 1);
        progress(count.get() as f64 / total as f64);
        let last = &logits[(n - 1) * v..n * v];
        Ok(last[a as usize] - last[b as usize])
    };
    let full = metric(&|_| 1.0)?;
    let baseline = metric(&|_| 0.0)?;
    let mut occlusion = Vec::with_capacity(n);
    for i in 0..n {
        occlusion.push(full - metric(&|j| if j == i { 0.0 } else { 1.0 })?);
    }
    // Exact gradients by back-propagation when the model's layers are covered AND `base` has no
    // active interventions, custom inputs, or multimodal/prefix overrides (since `engine_grad` runs
    // the unmodified causal forward pass). `MODELDIVE_INTERP_FD=1` forces finite differences.
    let fd_forced = std::env::var("MODELDIVE_INTERP_FD").is_ok_and(|v| v == "1");
    let has_controls = base.active() || !base.inputs.is_empty() || !base.positions_3d.is_empty() || base.position_shift != 0 || base.bidirectional > 0;
    if !fd_forced && !has_controls && crate::train::engine_grad::supported(model) {
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let dot = |g: &[f32], i: usize| -> f32 { g[i * d..(i + 1) * d].iter().zip(&rows[i]).map(|(a, b)| a * b).sum() };
        if let Some((_, g)) = crate::train::engine_grad::contrast_grad(model, &flat, n, a, b, 1.0)? {
            count.set(count.get() + 1);
            let grad_input: Vec<f32> = (0..n).map(|i| dot(&g, i)).collect();
            let mut integrated = vec![0f32; n];
            for s in 0..steps {
                let alpha = (s as f32 + 0.5) / steps as f32;
                if let Some((_, g)) = crate::train::engine_grad::contrast_grad(model, &flat, n, a, b, alpha)? {
                    count.set(count.get() + 1);
                    progress(count.get() as f64 / (2 + n + 1 + steps) as f64);
                    for (i, ig) in integrated.iter_mut().enumerate() {
                        *ig += dot(&g, i) / steps as f32;
                    }
                }
            }
            return Ok(Attribution { metric: full, baseline, occlusion, grad_input, integrated, forwards: count.get(), seconds: started.elapsed().as_secs_f64(), exact: true });
        }
    }
    // Use a sane central-difference step (clamp oversized caller defaults such as 0.1 down to 1e-3).
    let eps = if !eps.is_finite() || eps <= 0.0 || eps > 0.02 { 1e-3 } else { eps };
    let mut grad_input = Vec::with_capacity(n);
    for i in 0..n {
        let up = metric(&|j| if j == i { 1.0 + eps } else { 1.0 })?;
        let down = metric(&|j| if j == i { 1.0 - eps } else { 1.0 })?;
        grad_input.push((up - down) / (2.0 * eps));
    }
    let mut integrated = vec![0f32; n];
    if steps > 0 {
        for s in 0..steps {
            let alpha = (s as f32 + 0.5) / steps as f32;
            for (i, ig) in integrated.iter_mut().enumerate() {
                // The step is relative to the point (α·x), so small α keeps the same precision.
                let h = eps * alpha;
                let up = metric(&|j| if j == i { alpha + h } else { alpha })?;
                let down = metric(&|j| if j == i { alpha - h } else { alpha })?;
                *ig += (up - down) / (2.0 * h) / steps as f32;
            }
        }
    }
    Ok(Attribution { metric: full, baseline, occlusion, grad_input, integrated, forwards: count.get(), seconds: started.elapsed().as_secs_f64(), exact: false })
}

// ---------------------------------------------------------------------------------------------
// 4. Contribution graph

/// A graph of the strongest contributions to one output token: input tokens → components → the
/// token. Edge weights from a token to a head are the head's attention to that token times the
/// head's direct effect (an attention-weighted split, not a causal measurement); MLPs and the
/// embedding read only their own position.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub token: u32,
    pub logit: f32,
    pub sum: f32,
    /// (part, direct effect on the logit), strongest first.
    pub nodes: Vec<(Part, f32)>,
    /// (input position, node index, weight).
    pub edges: Vec<(usize, usize, f32)>,
    /// Optional activation patching of the residual stream: [layer][position] recovered fraction.
    pub patching: Vec<Vec<f32>>,
    pub approximate: bool,
}

pub fn contribution_graph(model: &Model, ids: &[u32], controls: &Controls, token: Option<u32>, top: usize) -> Result<Graph> {
    let n = ids.len();
    if n == 0 {
        return Err(Error::new("The text is empty."));
    }
    let (trace, logits) = full_trace(model, ids, controls)?;
    let pos = n - 1;
    let token = token.unwrap_or_else(|| crate::inspect::argmax(&logits[pos * model.vocab..(pos + 1) * model.vocab]));
    let dec = decompose(model, ids, &trace, &logits, pos, token);
    let mut nodes: Vec<(Part, f32)> = dec.parts.iter().filter(|(p, _)| *p != Part::Constant).cloned().collect();
    nodes.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    nodes.truncate(top);
    let mut edges = Vec::new();
    for (k, (part, value)) in nodes.iter().enumerate() {
        match part {
            Part::Head(l, h) => {
                let Some(att) = trace.attention.get(*l) else { continue };
                if att.len() < (h + 1) * n * n {
                    continue;
                }
                let row = &att[(h * n + pos) * n..(h * n + pos + 1) * n];
                for (j, w) in row.iter().enumerate() {
                    if *w > 0.02 {
                        edges.push((j, k, w * value));
                    }
                }
            }
            _ => edges.push((pos, k, *value)),
        }
    }
    Ok(Graph { token, logit: dec.logit, sum: dec.sum, nodes, edges, patching: Vec::new(), approximate: dec.approximate })
}

// ---------------------------------------------------------------------------------------------
// 5. Corpus scan

/// One max-activating example: a window of tokens and the activation on each.
#[derive(Debug, Clone)]
pub struct Example {
    pub doc: usize,
    pub tokens: Vec<u32>,
    pub acts: Vec<f32>,
    /// Index of the strongest token in `tokens`.
    pub at: usize,
    pub max: f32,
}

/// Keeps the `k` strongest examples (one per window) and running statistics.
#[derive(Debug, Clone, Default)]
pub struct TopExamples {
    pub k: usize,
    pub examples: Vec<Example>,
    pub tokens: usize,
    pub active: usize,
    pub sum: f64,
    /// Histogram of activations over every token: 32 bins over [lo, hi] (set on first use).
    pub hist: Vec<u32>,
    pub hist_range: (f32, f32),
}

impl TopExamples {
    pub fn new(k: usize) -> TopExamples {
        TopExamples { k, hist: vec![0; 32], ..Default::default() }
    }

    /// Offer a window: the strongest token and up to `context` tokens around it are kept.
    pub fn offer(&mut self, doc: usize, ids: &[u32], acts: &[f32], context: usize) {
        if acts.is_empty() {
            return;
        }
        self.tokens += acts.len();
        self.active += acts.iter().filter(|&&a| a > 0.0).count();
        self.sum += acts.iter().map(|&a| a as f64).sum::<f64>();
        if self.hist_range == (0.0, 0.0) {
            let hi = acts.iter().fold(f32::MIN, |m, &a| m.max(a.abs())).max(1e-6) * 2.0;
            self.hist_range = (-hi, hi);
        }
        let (lo, hi) = self.hist_range;
        for &a in acts {
            let b = (((a - lo) / (hi - lo)) * 32.0).floor().clamp(0.0, 31.0) as usize;
            self.hist[b] += 1;
        }
        let (at, max) = acts.iter().enumerate().fold((0, f32::MIN), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        if self.examples.len() >= self.k && self.examples.last().is_some_and(|e| e.max >= max) {
            return;
        }
        let from = at.saturating_sub(context);
        let to = (at + context / 2 + 1).min(ids.len());
        let ex = Example { doc, tokens: ids[from..to].to_vec(), acts: acts[from..to].to_vec(), at: at - from, max };
        let place = self.examples.partition_point(|e| e.max >= max);
        self.examples.insert(place, ex);
        self.examples.truncate(self.k);
    }

    pub fn mean(&self) -> f64 {
        self.sum / self.tokens.max(1) as f64
    }
}

/// What a scan measures on every token.
#[derive(Debug, Clone, PartialEq)]
pub enum Probe {
    /// One dimension of the residual stream after `layer` (None = embedding).
    Resid(Option<usize>, usize),
    /// One dimension of an MLP's output.
    Mlp(usize, usize),
    /// The size (L2 norm) of one head's output.
    Head(usize, usize),
    /// Projection of the residual stream after `layer` on a direction (a steering vector).
    Direction(usize, Vec<f32>),
}

impl Probe {
    pub fn record(&self) -> Record {
        match self {
            Probe::Resid(..) | Probe::Direction(..) => Record { states: true, ..Default::default() },
            Probe::Mlp(..) => Record { states: true, parts: true, ..Default::default() },
            Probe::Head(..) => Record { parts: true, ..Default::default() },
        }
    }

    /// Per token of the window just traced.
    pub fn measure(&self, model: &Model, trace: &Trace, t: usize) -> Vec<f32> {
        let d = model.hidden;
        match self {
            Probe::Resid(l, u) => trace.states.get(l.map_or(0, |l| l + 1)).map(|s| (0..t).map(|i| s[i * d + u.min(&(d - 1))]).collect()).unwrap_or_default(),
            Probe::Mlp(l, u) => match (trace.states.get(*l), trace.states.get(l + 1), trace.attention_out.get(*l)) {
                (Some(s0), Some(s1), Some(a)) => (0..t).map(|i| { let k = i * d + u.min(&(d - 1)); s1[k] - s0[k] - a[k] }).collect(),
                _ => Vec::new(),
            },
            Probe::Head(l, h) => (0..t)
                .map(|i| {
                    let (heads, _) = head_outputs(model, trace, *l, i);
                    heads.get(*h).map_or(0.0, |v| v.iter().map(|x| x * x).sum::<f32>().sqrt())
                })
                .collect(),
            Probe::Direction(l, dir) => trace.states.get(l + 1).map(|s| (0..t).map(|i| s[i * d..(i + 1) * d].iter().zip(dir).map(|(a, b)| a * b).sum()).collect()).unwrap_or_default(),
        }
    }
}

/// Split documents into windows of at most `window` tokens.
pub fn windows(docs: &[Vec<u32>], window: usize) -> Vec<(usize, Vec<u32>)> {
    let mut out = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        for c in d.chunks(window.max(2)) {
            if c.len() >= 2 {
                out.push((i, c.to_vec()));
            }
        }
    }
    out
}

/// Run `measure` over every window, keeping the top examples. `each` sees the running result
/// after every window and may stop the scan by returning false.
pub fn scan(model: &Model, windows: &[(usize, Vec<u32>)], record: Record, measure: &dyn Fn(&Trace, usize) -> Vec<f32>, top: usize, mut each: impl FnMut(&TopExamples, usize) -> bool) -> Result<TopExamples> {
    let mut best = TopExamples::new(top);
    for (k, (doc, ids)) in windows.iter().enumerate() {
        crate::stop::check()?;
        let mut trace = Trace::default();
        model.forward(ids, &mut model.new_cache(), &Controls::default(), record, &mut trace)?;
        let acts = measure(&trace, ids.len());
        best.offer(*doc, ids, &acts, 16);
        if !each(&best, k + 1) {
            break;
        }
    }
    Ok(best)
}

// ---------------------------------------------------------------------------------------------
// 7. CKA and representation drift

/// Centred Gram matrix (n × n) of rows `x` (n × width), in f64.
fn centred_gram(x: &[f32], n: usize, width: usize) -> Vec<f64> {
    let mut g = vec![0f64; n * n];
    modeldive_analysis::linalg::accumulate_gram(x, n, width, false, &mut g);
    let row_mean: Vec<f64> = (0..n).map(|i| g[i * n..(i + 1) * n].iter().sum::<f64>() / n as f64).collect();
    let all = row_mean.iter().sum::<f64>() / n as f64;
    for i in 0..n {
        for j in 0..n {
            g[i * n + j] += all - row_mean[i] - row_mean[j];
        }
    }
    g
}

/// Linear CKA (Kornblith et al. 2019) between two representations of the same `n` examples.
pub fn linear_cka(x: &[f32], dx: usize, y: &[f32], dy: usize, n: usize) -> f32 {
    let (a, b) = (centred_gram(x, n, dx), centred_gram(y, n, dy));
    cka_of(&a, &b)
}

fn cka_of(a: &[f64], b: &[f64]) -> f32 {
    let dot = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(x, y)| x * y).sum::<f64>();
    (dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt()).max(1e-30)) as f32
}

/// CKA between every state of `a` and every state of `b` (rows: a's states, columns: b's).
/// Each entry of `a` / `b` is n × width.
pub fn cka_matrix(a: &[Vec<f32>], da: usize, b: &[Vec<f32>], db: usize, n: usize) -> Vec<f32> {
    let ga: Vec<Vec<f64>> = a.iter().map(|s| centred_gram(s, n, da)).collect();
    let gb: Vec<Vec<f64>> = if std::ptr::eq(a, b) { ga.clone() } else { b.iter().map(|s| centred_gram(s, n, db)).collect() };
    let mut out = Vec::with_capacity(ga.len() * gb.len());
    for x in &ga {
        for y in &gb {
            out.push(cka_of(x, y));
        }
    }
    out
}

/// Representation drift between two checkpoints of one architecture on the same tokens:
/// per state, (linear CKA, mean cosine between matching token vectors, relative change of the mean norm).
pub fn drift(a: &[Vec<f32>], b: &[Vec<f32>], d: usize, n: usize) -> Vec<(f32, f32, f32)> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let cka = linear_cka(x, d, y, d, n);
            let mut cos = 0f32;
            let (mut nx, mut ny) = (0f32, 0f32);
            for i in 0..n {
                let (p, q) = (&x[i * d..(i + 1) * d], &y[i * d..(i + 1) * d]);
                let (a2, b2) = (p.iter().map(|v| v * v).sum::<f32>().sqrt(), q.iter().map(|v| v * v).sum::<f32>().sqrt());
                cos += p.iter().zip(q).map(|(u, v)| u * v).sum::<f32>() / (a2 * b2).max(1e-12);
                nx += a2;
                ny += b2;
            }
            (cka, cos / n as f32, (ny - nx) / nx.max(1e-12))
        })
        .collect()
}

/// Per class (the dataset's label, or the classifier's prediction): count and per layer the mean
/// pooled norm, plus the ratio of between- to within-class variance per layer.
pub fn class_stats(enc: &crate::encoder::Encoder, texts: &[(String, Option<String>)]) -> Result<modeldive_core::Json> {
    let d = enc.hidden;
    let mut rows: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
    for (t, label) in texts {
        let p = enc.forward(t, None, true)?;
        let n = p.encoding.ids.len();
        let class = match label {
            Some(l) => l.clone(),
            None => match enc.head_output(&p) {
                Ok(logits) if !enc.labels.is_empty() => enc.label(crate::inspect::argmax(&logits[..enc.labels.len().min(logits.len())]) as usize),
                _ => "all".into(),
            },
        };
        let pooled = p
            .states
            .iter()
            .map(|s| {
                let mut m = vec![0f32; d];
                for r in s.chunks(d).take(n) {
                    m.iter_mut().zip(r).for_each(|(a, b)| *a += b / n as f32);
                }
                m
            })
            .collect();
        rows.push((class, pooled));
    }
    let layers = rows.first().map_or(0, |r| r.1.len());
    let mut classes: Vec<String> = rows.iter().map(|r| r.0.clone()).collect();
    classes.sort();
    classes.dedup();
    let mut separation = Vec::new();
    let mut norms: Vec<Vec<f32>> = vec![Vec::new(); classes.len()];
    let mean = |v: &[&Vec<f32>]| -> Vec<f32> {
        let mut m = vec![0f32; d];
        for x in v {
            m.iter_mut().zip(x.iter()).for_each(|(a, b)| *a += b / v.len() as f32);
        }
        m
    };
    for l in 0..layers {
        let all: Vec<&Vec<f32>> = rows.iter().map(|r| &r.1[l]).collect();
        let g = mean(&all);
        let (mut between, mut within) = (0f32, 0f32);
        for (ci, c) in classes.iter().enumerate() {
            let members: Vec<&Vec<f32>> = rows.iter().filter(|r| &r.0 == c).map(|r| &r.1[l]).collect();
            let cm = mean(&members);
            between += members.len() as f32 * cm.iter().zip(&g).map(|(a, b)| (a - b) * (a - b)).sum::<f32>();
            within += members.iter().map(|x| x.iter().zip(&cm).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()).sum::<f32>();
            norms[ci].push(members.iter().map(|x| x.iter().map(|v| v * v).sum::<f32>().sqrt()).sum::<f32>() / members.len().max(1) as f32);
        }
        separation.push(between / within.max(1e-12));
    }
    Ok(obj! {
        "examples" => rows.len() as i64,
        "classes" => modeldive_core::Json::Array(classes.iter().enumerate().map(|(i, c)| obj! { "class" => c.clone(), "count" => rows.iter().filter(|r| &r.0 == c).count() as i64, "mean_norm" => norms[i].clone() }).collect()),
        "separation" => separation,
    })
}




/// Texts of a corpus: a plain-text or Markdown file split at blank lines (paragraphs), or a
/// dataset file / folder (CSV, JSONL, Parquet…) whose text column is used (`text`, `content`,
/// `sentence`… or the first string column, with a `label` column read when there is one).
/// Returns (text, label) pairs, at most `limit`.
pub fn corpus(path: &std::path::Path, limit: usize) -> Result<Vec<(String, Option<String>)>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if path.is_file() && matches!(ext.as_str(), "txt" | "md" | "markdown" | "text" | "") {
        let text = std::fs::read_to_string(path)?;
        let mut out = Vec::new();
        for para in text.split("\n\n") {
            let p = para.trim();
            if p.len() >= 20 {
                out.push((p.to_string(), None));
            }
            if out.len() >= limit {
                break;
            }
        }
        return Ok(out);
    }
    let ds = modeldive_core::datasets::open(path, limit)?;
    let first = ds.rows.first().ok_or_else(|| Error::new("The dataset has no rows."))?;
    let keys: Vec<String> = first.as_object().map(|o| o.iter().map(|(k, _)| k.clone()).collect()).unwrap_or_default();
    let pick = ["text", "content", "sentence", "document", "prompt", "question", "review"].iter().find_map(|k| keys.iter().find(|x| x.eq_ignore_ascii_case(k)).cloned()).or_else(|| keys.iter().find(|k| first.get(k).and_then(modeldive_core::Json::as_str).is_some()).cloned()).ok_or_else(|| Error::new("No text column in this dataset."))?;
    let label = keys.iter().find(|k| matches!(k.to_ascii_lowercase().as_str(), "label" | "labels" | "class" | "category")).cloned();
    Ok(ds
        .rows
        .iter()
        .filter_map(|r| {
            let t = r.get(&pick)?.as_str()?.to_string();
            let l = label.as_ref().and_then(|k| r.get(k)).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_compact()));
            (!t.trim().is_empty()).then_some((t, l))
        })
        .take(limit)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cka_is_one_for_scaled_rotations_and_low_for_noise() {
        let n = 20;
        let x: Vec<f32> = (0..n * 3).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.3).collect();
        let y: Vec<f32> = x.iter().map(|v| v * 4.0 + 1.0).collect();
        assert!((linear_cka(&x, 3, &y, 3, n) - 1.0).abs() < 1e-4);
        let z: Vec<f32> = (0..n * 3).map(|i| ((i * 7919 % 13) as f32 - 6.0) * 0.1).collect();
        assert!(linear_cka(&x, 3, &z, 3, n) < 0.9);
    }

    #[test]
    fn top_examples_keep_the_strongest() {
        let mut t = TopExamples::new(2);
        t.offer(0, &[1, 2, 3], &[0.1, 0.5, 0.2], 4);
        t.offer(1, &[4, 5], &[0.9, 0.0], 4);
        t.offer(2, &[6, 7], &[0.3, 0.2], 4);
        assert_eq!(t.examples.len(), 2);
        assert_eq!(t.examples[0].doc, 1);
        assert_eq!(t.examples[1].doc, 0);
        assert_eq!(t.tokens, 7);
    }

    #[test]
    fn safetensors_round_trip() {
        let dir = std::env::temp_dir().join(format!("md-interp-{}", std::process::id()));
        let lens = TunedLens { hidden: 2, translators: vec![(vec![1.0, 2.0, 3.0, 4.0], vec![0.5, -0.5])], note: "t".into() };
        let p = dir.join("lens.safetensors");
        lens.save(&p).unwrap();
        let back = TunedLens::load(&p).unwrap();
        assert_eq!(back.translators[0].0, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(back.translate(0, &[1.0, 1.0], 1), vec![1.0 + 3.0 + 0.5, 1.0 + 7.0 - 0.5]);
        std::fs::remove_dir_all(dir).ok();
    }
}
