//! Fact editing. ROME (Meng et al. 2022): a rank-one update of one MLP down projection so the
//! key of a subject (the MLP's inner activation at the subject's last token) maps to a new value
//! that makes the model say the new object:
//!
//!   ΔW = (v* − W k*) (C⁻¹k*)ᵀ / ((C⁻¹k*)ᵀ k*),  C = E[k kᵀ] over ordinary text,
//!
//! with v* found by gradient descent on the value (the model's own forward and backward pass on
//! the training tape). MEMIT (Meng et al. 2023) spreads many edits over a range of layers:
//! ΔW_l = R Kᵀ (λC + K Kᵀ)⁻¹ for the keys K of all edits and the residuals R still missing.
//! Causal tracing localises where the fact lives: corrupt the subject's embeddings with noise and
//! restore one residual state at a time (the Patching view's mechanism).

use std::collections::HashMap;
use std::sync::Arc;

use modeldive_core::{bail, obj, Json, Result};

use super::eval::{log_softmax, logits};
use super::score::{full, mlp_inner};
use crate::linear::{LoraDelta, Linear};
use crate::model::{Controls, FeedForward, Model};
use crate::train::llm::{self, Role};
use crate::train::tape::{Id, Tape};
use crate::Tokenizer;

/// "The capital of {} is" + subject "France" + target " Paris".
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub prompt: String,
    pub subject: String,
    pub target: String,
    /// The old object, for efficacy (None: the model's own greedy answer before the edit).
    pub true_target: Option<String>,
    pub paraphrases: Vec<String>,
    /// Prompts about other subjects whose answers must not change: (prompt, their answer).
    pub neighbours: Vec<(String, String)>,
}

impl Request {
    pub fn from_json(j: &Json) -> Result<Request> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
        let prompt = s("prompt").unwrap_or_default();
        let subject = s("subject").unwrap_or_default();
        let target = s("target").unwrap_or_default();
        if !prompt.contains("{}") || subject.is_empty() || target.trim().is_empty() {
            bail!("A fact edit needs prompt (with {{}} for the subject), subject and target");
        }
        let list = |k: &str| j.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        let neighbours = j
            .get("neighbours")
            .and_then(Json::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| match x {
                        Json::Array(p) if p.len() == 2 => Some((p[0].as_str()?.to_string(), p[1].as_str()?.to_string())),
                        Json::Object(_) => Some((x.get("prompt")?.as_str()?.to_string(), x.get("target")?.as_str()?.to_string())),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Request { prompt, subject, target: if target.starts_with(' ') { target } else { format!(" {target}") }, true_target: s("true_target").map(|t| if t.starts_with(' ') { t } else { format!(" {t}") }), paraphrases: list("paraphrases"), neighbours })
    }
    pub fn text(&self) -> String {
        self.prompt.replace("{}", &self.subject)
    }
}

/// Tokens of `prefix + prompt` and the index of the subject's last token.
pub fn locate(tok: &Tokenizer, prefix: &str, req: &Request) -> (Vec<u32>, usize) {
    let head = &req.prompt[..req.prompt.find("{}").unwrap_or(0)];
    let upto = format!("{prefix}{head}{}", req.subject);
    let ids_upto = tok.with_start(tok.encode(&upto));
    let ids = tok.with_start(tok.encode(&format!("{prefix}{}", req.text())));
    // BPE may merge across the boundary; fall back to the longest common prefix.
    let common = ids.iter().zip(&ids_upto).take_while(|(a, b)| a == b).count();
    let pos = if common == ids_upto.len() { ids_upto.len() - 1 } else { common.max(1) - 1 };
    let last = ids.len() - 1;
    (ids, pos.min(last))
}

/// Context prefixes ROME averages the key over (fixed, so runs repeat).
pub const PREFIXES: [&str; 6] = ["", "The following is true. ", "I read this today. ", "Here is a fact. ", "In other words, ", "As everyone knows, "];

#[derive(Debug, Clone)]
pub struct Options {
    pub steps: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub kl_factor: f32,
    pub clamp: f32,
    pub prefixes: usize,
    /// Tokens of ordinary text for the key second moment C.
    pub c_tokens: usize,
    /// Ridge added to C, relative to its mean diagonal.
    pub ridge: f64,
    /// MEMIT: λ on C.
    pub lambda: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options { steps: 25, lr: 0.5, weight_decay: 0.5, kl_factor: 0.0625, clamp: 4.0, prefixes: 5, c_tokens: 2048, ridge: 1e-2, lambda: 1.5e4 }
    }
}

fn down(model: &Model, l: usize) -> Result<&Linear> {
    match model.blocks.get(l).map(|b| &b.feed_forward) {
        Some(FeedForward::Dense(e)) => Ok(&e.down),
        _ => bail!("Layer {l} has no dense MLP to edit"),
    }
}

/// The key (MLP inner activation) at `pos` of layer `l`.
pub fn key_at(model: &Model, ids: &[u32], l: usize, pos: usize) -> Result<Vec<f32>> {
    let t = full(model, ids, &Controls::default())?;
    let inner = mlp_inner(model, l, &t, ids.len());
    let m = inner.len() / ids.len();
    Ok(inner[pos * m..(pos + 1) * m].to_vec())
}

/// Keys of every position of the texts at layer `l` (`[N × m]`, at most `max` rows).
pub fn key_samples(model: &Model, texts: &[Vec<u32>], l: usize, max: usize) -> Result<(Vec<f32>, usize)> {
    let mut k = Vec::new();
    let mut n = 0;
    for ids in texts {
        if n >= max {
            break;
        }
        let t = full(model, ids, &Controls::default())?;
        let inner = mlp_inner(model, l, &t, ids.len());
        let m = inner.len() / ids.len();
        let take = ids.len().min(max - n);
        k.extend_from_slice(&inner[..take * m]);
        n += take;
    }
    Ok((k, n))
}

/// C = KᵀK / N + ridge · mean(diag) · I as an operator.
pub struct Moment {
    pub k: Vec<f32>,
    pub n: usize,
    pub m: usize,
    pub ridge: f64,
}

impl Moment {
    pub fn new(k: Vec<f32>, n: usize, m: usize, ridge_rel: f64) -> Moment {
        let diag: f64 = k.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / n.max(1) as f64 / m.max(1) as f64;
        Moment { k, n, m, ridge: ridge_rel * diag }
    }
    pub fn apply(&self, x: &[f64], scale: f64) -> Vec<f64> {
        let m = self.m;
        let mut y: Vec<f64> = x.iter().map(|v| v * self.ridge * scale).collect();
        for r in 0..self.n {
            let row = &self.k[r * m..(r + 1) * m];
            let dot: f64 = row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum();
            let c = dot * scale / self.n as f64;
            y.iter_mut().zip(row).for_each(|(o, a)| *o += c * *a as f64);
        }
        y
    }
}

/// Conjugate gradients for a symmetric positive definite operator.
pub fn cg(op: &dyn Fn(&[f64]) -> Vec<f64>, b: &[f64], iters: usize, tol: f64) -> Vec<f64> {
    let mut x = vec![0f64; b.len()];
    let mut r = b.to_vec();
    let mut p = r.clone();
    let mut rr: f64 = r.iter().map(|v| v * v).sum();
    let b2 = rr.max(1e-300);
    for _ in 0..iters {
        if rr <= tol * tol * b2 {
            break;
        }
        let ap = op(&p);
        let alpha = rr / p.iter().zip(&ap).map(|(a, b)| a * b).sum::<f64>().max(1e-300);
        x.iter_mut().zip(&p).for_each(|(x, p)| *x += alpha * p);
        r.iter_mut().zip(&ap).for_each(|(r, a)| *r -= alpha * a);
        let rr2: f64 = r.iter().map(|v| v * v).sum();
        let beta = rr2 / rr;
        p.iter_mut().zip(&r).for_each(|(p, r)| *p = r + beta * *p);
        rr = rr2;
    }
    x
}

/// ROME's rank-one update for residual `resid` = v* − W k*: returns (u over rows, v over cols)
/// with ΔW = u vᵀ, where u = resid and v = C⁻¹k* / ((C⁻¹k*)ᵀ k*).
pub fn rome_update(c: &Moment, k: &[f32], resid: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let kb: Vec<f64> = k.iter().map(|v| *v as f64).collect();
    let ck = cg(&|x| c.apply(x, 1.0), &kb, 20 * c.m.max(50), 1e-13);
    let denom: f64 = ck.iter().zip(&kb).map(|(a, b)| a * b).sum();
    if denom.abs() <= 1e-30 || !denom.is_finite() {
        return (resid.to_vec(), vec![0.0; ck.len()]);
    }
    (resid.to_vec(), ck.iter().map(|v| (v / denom) as f32).collect())
}

/// MEMIT's update for one layer: keys `[n × m]` (one row per edit), residuals `[n × d]`.
/// Returns (B `[d × n]`, A `[n × m]`) with ΔW = B A, A = ((λC + KᵀK)⁻¹ Kᵀ)ᵀ, B = Rᵀ.
pub fn memit_update(c: &Moment, keys: &[f32], resid: &[f32], n: usize, d: usize, lambda: f64) -> (Vec<f32>, Vec<f32>) {
    let m = c.m;
    let op = |x: &[f64]| -> Vec<f64> {
        let mut y = c.apply(x, lambda);
        for i in 0..n {
            let row = &keys[i * m..(i + 1) * m];
            let dot: f64 = row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum();
            y.iter_mut().zip(row).for_each(|(o, a)| *o += dot * *a as f64);
        }
        y
    };
    let mut a = vec![0f32; n * m];
    for i in 0..n {
        let b: Vec<f64> = keys[i * m..(i + 1) * m].iter().map(|v| *v as f64).collect();
        let x = cg(&op, &b, 20 * m.max(50), 1e-13);
        a[i * m..(i + 1) * m].iter_mut().zip(&x).for_each(|(o, v)| *o = *v as f32);
    }
    let mut bm = vec![0f32; d * n];
    for i in 0..n {
        for r in 0..d {
            bm[r * n + i] = resid[i * d + r];
        }
    }
    (bm, a)
}

/// Log-probability of `target` tokens after `prompt` (teacher forced).
pub fn target_logprob(model: &Model, tok: &Tokenizer, prompt: &str, target: &str, controls: &Controls) -> Result<f64> {
    let p = tok.with_start(tok.encode(prompt));
    let full_ids = tok.with_start(tok.encode(&format!("{prompt}{target}")));
    let common = p.iter().zip(&full_ids).take_while(|(a, b)| a == b).count().max(1);
    let l = logits(model, &full_ids, controls)?;
    let v = model.vocab;
    let mut s = 0f64;
    for i in common..full_ids.len() {
        s += log_softmax(&l[(i - 1) * v..i * v])[full_ids[i] as usize];
    }
    Ok(s)
}

/// Greedy next words (for the model's own answer).
pub fn answer(model: &Model, tok: &Tokenizer, prompt: &str, controls: &Controls) -> Result<String> {
    super::eval::generate(model, tok, prompt, controls, 3).map(|s| {
        let w: String = s.chars().take_while(|c| *c != '.' && *c != ',' && *c != '\n').collect();
        let mut words = w.split_whitespace();
        format!(" {}", words.next().unwrap_or(""))
    })
}

/// Efficacy / paraphrase / neighbourhood: (new > old) rates and probabilities.
pub fn fact_scores(model: &Model, tok: &Tokenizer, req: &Request, old: &str, controls: &Controls) -> Result<Json> {
    let prompt = req.text();
    let new_lp = target_logprob(model, tok, &prompt, &req.target, controls)?;
    let old_lp = target_logprob(model, tok, &prompt, old, controls)?;
    let mut para = Vec::new();
    for p in &req.paraphrases {
        let p = p.replace("{}", &req.subject);
        para.push((target_logprob(model, tok, &p, &req.target, controls)?, target_logprob(model, tok, &p, old, controls)?));
    }
    let mut neigh = Vec::new();
    for (p, ans) in &req.neighbours {
        let ans = if ans.starts_with(' ') { ans.clone() } else { format!(" {ans}") };
        neigh.push((target_logprob(model, tok, p, &ans, controls)?, target_logprob(model, tok, p, &req.target, controls)?));
    }
    let rate = |v: &[(f64, f64)]| if v.is_empty() { Json::Null } else { Json::from(v.iter().filter(|(a, b)| a > b).count() as f64 / v.len() as f64) };
    Ok(obj! {
        "p_new" => new_lp.exp(), "p_old" => old_lp.exp(), "efficacy" => if new_lp > old_lp { 1.0 } else { 0.0 },
        "paraphrase" => rate(&para), "neighbourhood" => rate(&neigh),
        "paraphrase_p_new" => Json::Array(para.iter().map(|(a, _)| Json::from(a.exp())).collect()),
        "neighbour_p_own" => Json::Array(neigh.iter().map(|(a, _)| Json::from(a.exp())).collect()),
        "answer" => answer(model, tok, &prompt, controls)?,
    })
}

/// Gradient descent on a value added to layer `l`'s MLP output at the subject's last token,
/// so the target follows in every context. Returns (δ, loss before, loss after).
pub fn optimise_delta<'m>(model: &'m Model, tok: &Tokenizer, l: usize, req: &Request, o: &Options, v0_norm: f64, progress: &dyn Fn(f64)) -> Result<(Vec<f32>, f64, f64)> {
    if !crate::train::engine_grad::supported(model) {
        bail!("Fact editing needs a model the training engine covers (attention + dense MLP)");
    }
    let d = model.hidden;
    let v = model.vocab;
    // (ids with the target appended, subject position, target positions)
    let mut cases: Vec<(Vec<u32>, usize, Vec<i64>)> = Vec::new();
    for pre in PREFIXES.iter().take(o.prefixes.max(1)) {
        let (ids, pos) = locate(tok, pre, req);
        let with = tok.with_start(tok.encode(&format!("{pre}{}{}", req.text(), req.target)));
        let common = ids.iter().zip(&with).take_while(|(a, b)| a == b).count();
        if common == 0 || common >= with.len() {
            continue;
        }
        let mut targets = vec![-100i64; with.len()];
        for i in common..with.len() {
            targets[i - 1] = with[i] as i64;
        }
        cases.push((with, pos, targets));
    }
    if cases.is_empty() {
        bail!("The target adds no tokens to the prompt");
    }
    // Essence: "{subject} is a", whose next-token distribution should not move.
    let (essence, epos) = locate(tok, "", &Request { prompt: "{} is a".into(), subject: req.subject.clone(), ..Default::default() });
    if essence.is_empty() {
        bail!("The subject produced an empty essence prompt");
    }
    let base = logits(model, &essence, &Controls::default())?;
    let p_orig: Vec<f32> = log_softmax(&base[(essence.len() - 1) * v..]).iter().map(|x| x.exp() as f32).collect();
    let mut delta = vec![0f32; d];
    let (mut m1, mut m2) = (vec![0f32; d], vec![0f32; d]);
    let (mut first, mut last) = (f64::NAN, f64::NAN);
    let run = |ids: &[u32], pos: usize, delta: &[f32], targets: Option<&[i64]>| -> Result<(f64, Vec<f32>)> {
        let n = ids.len();
        let mut tape: Tape<'m> = Tape::new();
        let rows = tape.input(llm::embed_rows(model, ids), &[n, d]);
        let dv = tape.var(delta.to_vec(), &[1, d]);
        let mut hook = |tp: &mut Tape<'m>, layer: usize, role: Role, x: Id, w: &'m Linear| -> Id {
            let y = llm::plain(tp, layer, role, x, w);
            if layer != l || role != Role::Down {
                return y;
            }
            let mut parts = Vec::new();
            if pos > 0 {
                parts.push(tp.input(vec![0.0; pos * d], &[pos, d]));
            }
            parts.push(dv);
            if pos + 1 < n {
                parts.push(tp.input(vec![0.0; (n - pos - 1) * d], &[n - pos - 1, d]));
            }
            let add = if parts.len() == 1 { parts[0] } else { tp.concat(&parts, 0) };
            tp.add(y, add)
        };
        let Some(lg) = llm::forward_all(&mut tape, model, rows, n, &mut hook) else { bail!("This model is outside the training engine") };
        let loss = match targets {
            Some(t) => tape.cross_entropy(lg, t),
            None => {
                let last = tape.slice(lg, 0, n - 1, 1);
                let ls = tape.log_softmax(last);
                let p = tape.input(p_orig.iter().map(|x| -x).collect(), &[1, v]);
                let prod = tape.mul(ls, p);
                tape.sum(prod)
            }
        };
        let value = tape.scalar(loss) as f64;
        let mut g = tape.backward(loss);
        Ok((value, g.take(dv).unwrap_or_else(|| vec![0.0; d])))
    };
    let n_cases = cases.len() as f64;
    for step in 0..o.steps.max(1) {
        modeldive_core::stop::check()?;
        let mut grad = vec![0f32; d];
        let mut nll = 0f64;
        for (ids, pos, targets) in &cases {
            let (lv, g) = run(ids, *pos, &delta, Some(targets))?;
            nll += lv / n_cases;
            grad.iter_mut().zip(&g).for_each(|(a, b)| *a += b / n_cases as f32);
        }
        if std::env::var_os("MODELDIVE_ROME_DEBUG").is_some() {
            modeldive_core::log::diag(&format!("step {step} nll {nll:.4} |g| {:.4e} |δ| {:.4}", grad.iter().map(|x| x * x).sum::<f32>().sqrt(), delta.iter().map(|x| x * x).sum::<f32>().sqrt()));
        }
        if step == 0 {
            first = nll;
        }
        last = nll;
        if nll < 0.03 {
            break;
        }
        if o.kl_factor > 0.0 {
            let (_, g) = run(&essence, epos, &delta, None)?;
            grad.iter_mut().zip(&g).for_each(|(a, b)| *a += o.kl_factor * b);
        }
        // ROME's L2 weight decay: (weight_decay / 2) · ‖δ‖² / ‖v₀‖², whose gradient is (weight_decay / ‖v₀‖²) · δ.
        if o.weight_decay > 0.0 {
            let wd = (o.weight_decay as f64 / v0_norm.max(1e-6).powi(2)) as f32;
            grad.iter_mut().zip(&delta).for_each(|(a, b)| *a += wd * b);
        }
        let t = (step + 1) as i32;
        for i in 0..d {
            m1[i] = 0.9 * m1[i] + 0.1 * grad[i];
            m2[i] = 0.999 * m2[i] + 0.001 * grad[i] * grad[i];
            let mh = m1[i] / (1.0 - 0.9f32.powi(t));
            let vh = m2[i] / (1.0 - 0.999f32.powi(t));
            delta[i] -= o.lr * mh / (vh.sqrt() + 1e-8);
        }
        let norm = delta.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let cap = o.clamp as f64 * v0_norm;
        if norm > cap && norm > 0.0 {
            delta.iter_mut().for_each(|x| *x = (*x as f64 * cap / norm) as f32);
        }
        progress((step + 1) as f64 / o.steps.max(1) as f64);
    }
    Ok((delta, first, last))
}

/// Mean key and mean MLP output at the subject over the context prefixes.
pub fn mean_key(model: &Model, tok: &Tokenizer, l: usize, req: &Request, prefixes: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let w = down(model, l)?;
    let mut k = vec![0f32; w.cols];
    let n = prefixes.max(1).min(PREFIXES.len());
    for pre in PREFIXES.iter().take(n) {
        let (ids, pos) = locate(tok, pre, req);
        let kk = key_at(model, &ids, l, pos)?;
        k.iter_mut().zip(&kk).for_each(|(a, b)| *a += b / n as f32);
    }
    let v0 = w.forward_base(&k, 1);
    Ok((k, v0))
}

/// One ROME edit at layer `l`. Returns (u, v) with ΔW = u vᵀ on `model.layers.l.mlp.down_proj.weight`
/// and a report.
pub fn rome(model: &Model, tok: &Tokenizer, l: usize, req: &Request, c: &Moment, o: &Options, progress: &dyn Fn(f64)) -> Result<(Vec<f32>, Vec<f32>, Json)> {
    let (k, v0) = mean_key(model, tok, l, req, o.prefixes)?;
    let v0n = v0.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let (delta, l0, l1) = optimise_delta(model, tok, l, req, o, v0n, progress)?;
    let (u, v) = rome_update(c, &k, &delta);
    Ok((u, v, obj! { "layer" => l, "loss_before" => l0, "loss_after" => l1, "delta_norm" => delta.iter().map(|x| x * x).sum::<f32>().sqrt(), "value_norm" => v0n }))
}

/// Install rank-r updates as hot-swapped adapters on the loaded model (preview without a copy).
/// Returns the adapters that were there before, to restore with `crate::linear::set_adapters`.
pub fn install(model: &Model, updates: &[(usize, Vec<f32>, Vec<f32>, usize)]) -> Result<Option<HashMap<usize, Arc<LoraDelta>>>> {
    let before = crate::linear::adapters();
    let mut map = before.clone().unwrap_or_default();
    for (l, b, a, r) in updates {
        let w = down(model, *l)?;
        let key = w.key();
        // Two edits on one matrix stack their factors.
        let (b, a, r) = match map.get(&key) {
            Some(old) if old.scale == 1.0 => {
                let (d, m, ro) = (w.rows, w.cols, old.r);
                let mut nb = vec![0f32; d * (ro + r)];
                for i in 0..d {
                    nb[i * (ro + r)..i * (ro + r) + ro].copy_from_slice(&old.b[i * ro..(i + 1) * ro]);
                    nb[i * (ro + r) + ro..(i + 1) * (ro + r)].copy_from_slice(&b[i * r..(i + 1) * r]);
                }
                let mut na = old.a.clone();
                na.extend_from_slice(&a[..r * m]);
                (nb, na, ro + r)
            }
            _ => (b.clone(), a.clone(), *r),
        };
        map.insert(key, Arc::new(LoraDelta { a, b, r, scale: 1.0 }));
    }
    crate::linear::set_adapters(Some(map));
    Ok(before)
}

/// MEMIT over `layers` (ascending) for several requests. Returns per layer (B `[d×n]`, A `[n×m]`).
pub fn memit(model: &Model, tok: &Tokenizer, layers: &[usize], reqs: &[Request], texts: &[Vec<u32>], o: &Options, progress: &dyn Fn(f64, &str)) -> Result<(Vec<(usize, Vec<f32>, Vec<f32>)>, Json)> {
    let d = model.hidden;
    let last = *layers.last().ok_or_else(|| modeldive_core::Error::new("MEMIT needs at least one layer"))?;
    if (model.residual_scale - 1.0).abs() > 1e-6 {
        bail!("MEMIT requires unit residual scaling (this model has residual_scale = {}); post-scaled residuals break linear down_proj updates", model.residual_scale);
    }
    for &l in layers {
        let Some(b) = model.blocks.get(l) else {
            bail!("MEMIT layer {l} is out of range ({} layers)", model.blocks.len());
        };
        if b.post_ff_norm.is_some() {
            bail!("MEMIT cannot edit layer {l} because this model applies a post-feedforward norm after down_proj (non-linear residual write)");
        }
        if (b.layer_scalar - 1.0).abs() > 1e-6 {
            bail!("MEMIT cannot edit layer {l} because this model applies layer_scalar = {} after down_proj", b.layer_scalar);
        }
    }
    let n = reqs.len();
    // Target residuals z_i at the last layer's output: current + optimised δ_i.
    let mut z = vec![0f32; n * d];
    let mut losses = Vec::new();
    for (i, r) in reqs.iter().enumerate() {
        let (_, v0) = mean_key(model, tok, last, r, o.prefixes)?;
        let v0n = v0.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let (delta, l0, l1) = optimise_delta(model, tok, last, r, o, v0n, &|f| progress((i as f64 + f) / n as f64 * 0.5, &r.subject))?;
        let h = residual_at(model, tok, last, r, o.prefixes)?;
        for k in 0..d {
            z[i * d + k] = h[k] + delta[k];
        }
        losses.push(obj! { "subject" => r.subject.as_str(), "loss_before" => l0, "loss_after" => l1 });
    }
    let saved = crate::linear::adapters();
    let mut out = Vec::new();
    let result = (|| -> Result<()> {
        for (li, &l) in layers.iter().enumerate() {
            let w = down(model, l)?;
            let m = w.cols;
            let mut keys = vec![0f32; n * m];
            let mut resid = vec![0f32; n * d];
            for (i, r) in reqs.iter().enumerate() {
                let (k, _) = mean_key(model, tok, l, r, o.prefixes)?;
                keys[i * m..(i + 1) * m].copy_from_slice(&k);
                let h = residual_at(model, tok, last, r, o.prefixes)?;
                let left = (layers.len() - li) as f32;
                for k in 0..d {
                    resid[i * d + k] = (z[i * d + k] - h[k]) / left;
                }
            }
            let (ks, kn) = key_samples(model, texts, l, o.c_tokens)?;
            let c = Moment::new(ks, kn, m, o.ridge);
            let (b, a) = memit_update(&c, &keys, &resid, n, d, o.lambda);
            install(model, &[(l, b.clone(), a.clone(), n)])?;
            out.push((l, b, a));
            progress(0.5 + (li + 1) as f64 / layers.len() as f64 * 0.5, &format!("layer {l}"));
        }
        Ok(())
    })();
    crate::linear::set_adapters(saved);
    result?;
    Ok((out, obj! { "layers" => layers.to_vec(), "edits" => n, "optimisation" => Json::Array(losses) }))
}

/// Mean residual after layer `l` at the subject's last token over the prefixes.
fn residual_at(model: &Model, tok: &Tokenizer, l: usize, req: &Request, prefixes: usize) -> Result<Vec<f32>> {
    let d = model.hidden;
    let n = prefixes.max(1).min(PREFIXES.len());
    let mut h = vec![0f32; d];
    for pre in PREFIXES.iter().take(n) {
        let (ids, pos) = locate(tok, pre, req);
        let t = full(model, &ids, &Controls::default())?;
        h.iter_mut().zip(&t.states[l + 1][pos * d..(pos + 1) * d]).for_each(|(a, b)| *a += b / n as f32);
    }
    Ok(h)
}

/// Causal tracing: probability of the answer's first token with the subject's embeddings
/// corrupted by Gaussian noise (3× the embedding standard deviation, averaged over `samples`
/// seeds), restoring the clean residual state at one (layer, position) at a time. Returns
/// (clean p, corrupted p, `[layer][position]` restored p, subject token range).
pub fn causal_trace(model: &Model, tok: &Tokenizer, req: &Request, answer: &str, samples: usize, progress: &dyn Fn(f64)) -> Result<(f64, f64, Vec<Vec<f64>>, (usize, usize))> {
    let d = model.hidden;
    let v = model.vocab;
    let (ids, last) = locate(tok, "", req);
    let head = &req.prompt[..req.prompt.find("{}").unwrap_or(0)];
    let before = tok.with_start(tok.encode(head.trim_end()));
    let first = before.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(last);
    let target = tok.encode(answer).first().copied().ok_or_else(|| modeldive_core::Error::new("Empty answer"))?;
    let n = ids.len();
    let p_of = |c: &Controls| -> Result<f64> {
        let l = logits(model, &ids, c)?;
        Ok(log_softmax(&l[(n - 1) * v..])[target as usize].exp())
    };
    let clean = full(model, &ids, &Controls::default())?;
    let p_clean = p_of(&Controls::default())?;
    // Embedding spread over the vocabulary sample.
    let mut row = vec![0f32; d];
    let (mut s, mut s2, mut c) = (0f64, 0f64, 0f64);
    for id in (0..model.embed.rows).step_by((model.embed.rows / 512).max(1)) {
        model.embed.row(id, &mut row);
        for x in &row {
            s += *x as f64;
            s2 += (*x as f64).powi(2);
            c += 1.0;
        }
    }
    let std = (s2 / c - (s / c).powi(2)).max(0.0).sqrt() * 3.0;
    let mut rng = crate::inspect::Rng::new(7);
    let corrupted: Vec<Controls> = (0..samples.max(1))
        .map(|_| {
            let inputs = (first..=last)
                .map(|p| {
                    model.embed.row(ids[p] as usize, &mut row);
                    (p, row.iter().map(|x| x + std as f32 * gauss(&mut rng)).collect())
                })
                .collect();
            Controls { inputs, ..Default::default() }
        })
        .collect();
    let mean_p = |extra: Option<(usize, usize)>| -> Result<f64> {
        let mut t = 0f64;
        for c in &corrupted {
            let mut c = c.clone();
            if let Some((l, p)) = extra {
                c.patches.push((l, p, clean.states[l + 1][p * d..(p + 1) * d].to_vec()));
            }
            t += p_of(&c)?;
        }
        Ok(t / corrupted.len() as f64)
    };
    let p_corrupt = mean_p(None)?;
    let layers = model.layers();
    let mut grid = vec![vec![0f64; n]; layers];
    for (l, row) in grid.iter_mut().enumerate() {
        for (p, cell) in row.iter_mut().enumerate() {
            modeldive_core::stop::check()?;
            *cell = mean_p(Some((l, p)))?;
            progress((l * n + p + 1) as f64 / (layers * n) as f64);
        }
    }
    Ok((p_clean, p_corrupt, grid, (first, last)))
}

fn gauss(rng: &mut crate::inspect::Rng) -> f32 {
    let u1 = rng.next_f32().max(1e-7);
    let u2 = rng.next_f32();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// The layer to edit from a trace: the strongest restoration at the subject's last token among
/// the first two thirds of the layers (where the paper finds facts in the MLPs).
pub fn suggest_layer(grid: &[Vec<f64>], subject_last: usize) -> usize {
    let layers = grid.len();
    let hi = (layers * 2 / 3).max(1);
    (0..hi).max_by(|&a, &b| grid[a][subject_last].total_cmp(&grid[b][subject_last])).unwrap_or(0)
}
