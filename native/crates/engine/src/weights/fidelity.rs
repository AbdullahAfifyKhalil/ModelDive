//! How much a quantised model differs from its original: KL divergence of the next-token
//! distributions (llama-perplexity --kl-divergence style: windows of `ctx` tokens, the second
//! half of each scored), top-1 agreement, perplexity of both, the hidden-state error after each
//! block, and per-tensor weight error (plain and weighted by an importance matrix).

use std::collections::HashMap;
use std::path::Path;

use modeldive_core::{bail, obj, Json, Result};

use super::input::Input;
use crate::model::{Controls, Model, Record, Trace};

#[derive(Clone, Debug)]
pub struct Options {
    pub ctx: usize,
    pub max_chunks: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { ctx: 512, max_chunks: 0 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub tokens: usize,
    pub kld: Vec<f32>,
    pub top1: usize,
    pub nll_base: f64,
    pub nll_quant: f64,
    /// Relative mean squared error of the residual stream after each block.
    pub layer_mse: Vec<f64>,
    /// Same for the final logits.
    pub logit_mse: f64,
    /// Largest absolute difference between the two models' logits.
    pub logit_max_diff: f64,
    pub seconds: f64,
}

fn percentile(sorted: &[f32], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i] as f64
}

impl Report {
    pub fn to_json(&self) -> Json {
        let mut s = self.kld.clone();
        s.sort_by(f32::total_cmp);
        let n = self.tokens.max(1) as f64;
        let mean = s.iter().map(|&v| v as f64).sum::<f64>() / s.len().max(1) as f64;
        let (pb, pq) = ((self.nll_base / n).exp(), (self.nll_quant / n).exp());
        obj! {
            "tokens" => self.tokens as i64,
            "kld_mean" => mean,
            "kld_median" => percentile(&s, 0.5),
            "kld_p90" => percentile(&s, 0.9),
            "kld_p99" => percentile(&s, 0.99),
            "kld_max" => s.last().copied().unwrap_or(0.0) as f64,
            "top1_agreement" => self.top1 as f64 / n,
            "ppl_base" => pb,
            "ppl_quant" => pq,
            "ppl_ratio" => pq / pb.max(1e-12),
            "ppl_delta" => pq - pb,
            "layer_rel_mse" => Json::Array(self.layer_mse.iter().map(|&v| Json::Float(v)).collect()),
            "logit_rel_mse" => self.logit_mse,
            "logit_max_diff" => self.logit_max_diff,
            "seconds" => self.seconds,
        }
    }
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let s = l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    l.iter().map(|&v| v as f64 - s).collect()
}

/// Compare two loaded models over `ids`.
pub fn compare(base: &Model, quant: &Model, ids: &[u32], opts: &Options, progress: &dyn Fn(f64, &str)) -> Result<Report> {
    let started = std::time::Instant::now();
    // Next-token distributions compare whenever the vocabularies match; models of different
    // depth (a franken-model or a pruned copy) are compared layer by layer over the layers both
    // have.
    if base.vocab != quant.vocab {
        bail!("The two models do not share a vocabulary ({} vs {} tokens)", base.vocab, quant.vocab);
    }
    let ctx = opts.ctx.max(4).min(base.max_positions.max(4));
    let mut chunks = ids.len() / ctx;
    if chunks == 0 {
        bail!("The text has {} tokens; at least {ctx} are needed", ids.len());
    }
    if opts.max_chunks > 0 {
        chunks = chunks.min(opts.max_chunks);
    }
    let layers = base.blocks.len();
    let mut r = Report { layer_mse: vec![0.0; layers], ..Default::default() };
    let (mut lnum, mut lden) = (vec![0f64; layers], vec![0f64; layers]);
    let (mut gnum, mut gden) = (0f64, 0f64);
    let v = base.vocab;
    let rec = Record { states: true, ..Default::default() };
    for c in 0..chunks {
        modeldive_core::stop::check()?;
        let part = &ids[c * ctx..(c + 1) * ctx];
        let run = |m: &Model| -> Result<(Vec<f32>, Trace)> {
            let mut cache = m.new_cache();
            let mut trace = Trace::default();
            let logits = m.forward(part, &mut cache, &Controls::default(), rec, &mut trace)?;
            Ok((logits, trace))
        };
        let (lb, tb) = run(base)?;
        let (lq, tq) = run(quant)?;
        for l in 0..layers.min(tb.states.len()).min(tq.states.len()) {
            for (a, b) in tb.states[l].iter().zip(&tq.states[l]) {
                lnum[l] += ((a - b) as f64).powi(2);
                lden[l] += (*a as f64).powi(2);
            }
        }
        let first = ctx / 2;
        for i in first..ctx - 1 {
            let (pb, pq) = (log_softmax(&lb[i * v..(i + 1) * v]), log_softmax(&lq[i * v..(i + 1) * v]));
            let mut kl = 0f64;
            let (mut ab, mut aq) = (0usize, 0usize);
            for k in 0..v {
                let p = pb[k].exp();
                if p > 0.0 {
                    kl += p * (pb[k] - pq[k]);
                }
                if pb[k] > pb[ab] {
                    ab = k;
                }
                if pq[k] > pq[aq] {
                    aq = k;
                }
                let d = (lb[i * v + k] - lq[i * v + k]) as f64;
                if d.abs() > r.logit_max_diff {
                    r.logit_max_diff = d.abs();
                }
                gnum += d * d;
                gden += (lb[i * v + k] as f64).powi(2);
            }
            r.kld.push(kl.max(0.0) as f32);
            r.top1 += (ab == aq) as usize;
            let t = part[i + 1] as usize;
            r.nll_base -= pb[t];
            r.nll_quant -= pq[t];
            r.tokens += 1;
        }
        // Running numbers ride on the message as name=value (recorded live by the app, 6p).
        let n = r.kld.len().max(1) as f64;
        let kl_mean = r.kld.iter().map(|k| *k as f64).sum::<f64>() / n;
        progress((c + 1) as f64 / chunks as f64, &format!("chunk {} of {chunks} · kl={kl_mean:.5} · top1={:.4}", c + 1, r.top1 as f64 / n));
    }
    for l in 0..layers {
        r.layer_mse[l] = lnum[l] / lden[l].max(1e-30);
    }
    r.logit_mse = gnum / gden.max(1e-30);
    r.seconds = started.elapsed().as_secs_f64();
    Ok(r)
}

/// Per-tensor weight error between an original and its quantised file (streamed).
pub fn tensor_errors(base: &Path, quant: &Path, imatrix: Option<&HashMap<String, Vec<f32>>>, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let a = Input::open(base)?;
    let b = Input::open(quant)?;
    let by_name: HashMap<&str, usize> = b.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
    let mut rows = Vec::new();
    let total = a.tensors.len();
    for (k, ta) in a.tensors.iter().enumerate() {
        modeldive_core::stop::check()?;
        let Some(&j) = by_name.get(ta.name.as_str()) else { continue };
        let tb = &b.tensors[j];
        if ta.dims != tb.dims || ta.dims.len() < 2 {
            continue;
        }
        let (cols, nrows) = (ta.cols(), ta.rows());
        let w = imatrix.and_then(|m| m.get(&ta.name)).filter(|v| v.len() == cols);
        let step = ((16 << 20) / (cols * 4)).max(1);
        let (mut num, mut den, mut wnum, mut wden) = (0f64, 0f64, 0f64, 0f64);
        let mut r0 = 0;
        while r0 < nrows {
            let n = step.min(nrows - r0);
            let (xa, xb) = (a.read_rows(ta, r0, n)?, b.read_rows(tb, r0, n)?);
            for (i, (p, q)) in xa.iter().zip(&xb).enumerate() {
                let (d, p2) = (((p - q) as f64).powi(2), (*p as f64).powi(2));
                num += d;
                den += p2;
                if let Some(w) = w {
                    let c = w[i % cols] as f64;
                    wnum += c * d;
                    wden += c * p2;
                }
            }
            r0 += n;
        }
        let ty = |t: u32| modeldive_core::readers::gguf::type_name(t);
        rows.push(obj! {
            "name" => ta.name.as_str(),
            "type" => ty(tb.type_id),
            "params" => ta.numel() as i64,
            "rel_rmse" => (num / den.max(1e-30)).sqrt(),
            "weighted_rel_rmse" => if w.is_some() { Json::Float((wnum / wden.max(1e-30)).sqrt()) } else { Json::Null },
        });
        progress((k + 1) as f64 / total as f64, &ta.name);
    }
    let key = |j: &Json| j.get("weighted_rel_rmse").and_then(Json::as_f64).or_else(|| j.get("rel_rmse").and_then(Json::as_f64)).unwrap_or(0.0);
    rows.sort_by(|x, y| key(y).total_cmp(&key(x)));
    Ok(Json::Array(rows))
}
