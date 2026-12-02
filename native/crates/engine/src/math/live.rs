//! The live side of the Math view: an optimiser trace over many steps (m, v, bias corrections,
//! effective step size, before → after) checked against `train::optim`, a recording of per-token
//! frames that can be scrubbed and replayed, what-if re-runs of the sampler, before/after deltas
//! for an edit, and the statistics the probe panels quote (bootstrap intervals, permutation tests).

use crate::train::optim::{Config, Optimizer};
use crate::train::params::{Params, Rng};

/// One AdamW step for a single watched weight.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdamFrame {
    pub t: u64,
    pub g: f32,
    pub m: f32,
    pub v: f32,
    pub bc1: f32,
    pub bc2: f32,
    /// lr / (1 − β₁ᵗ).
    pub step_size: f32,
    pub before: f32,
    pub after: f32,
    /// What the engine's optimiser produced for the same step.
    pub engine: f32,
}

/// Run `grads.len()` AdamW steps on vector `w0`, our equations against `Optimizer::update`, and
/// return the frames for weight `watch` plus the worst disagreement over all weights and steps.
pub fn adam_trace(cfg: &Config, w0: &[f32], grads: &[Vec<f32>], watch: usize) -> (Vec<AdamFrame>, f32) {
    let (f, _, e) = adam_descend(cfg, w0, grads.len(), watch, |s, _| grads[s].clone());
    (f, e)
}

/// AdamW for `steps` steps where the gradient comes from the current weights (`grad(step, w)`),
/// e.g. a real loss. Returns the watched weight's frames, the weights after every step (for
/// morphing heatmaps) and the worst disagreement with the engine's optimiser.
pub fn adam_descend(cfg: &Config, w0: &[f32], steps: usize, watch: usize, mut grad: impl FnMut(usize, &[f32]) -> Vec<f32>) -> (Vec<AdamFrame>, Vec<Vec<f32>>, f32) {
    let mut params = Params::default();
    params.add("w", &[w0.len()], w0.to_vec());
    let mut opt = Optimizer::new(cfg.clone(), &params);
    let (mut w, mut m, mut v) = (w0.to_vec(), vec![0f32; w0.len()], vec![0f32; w0.len()]);
    let (mut frames, mut hist, mut err) = (Vec::new(), Vec::new(), 0f32);
    for s in 0..steps {
        let g = grad(s, &w);
        let t = s as i32 + 1;
        let bc1 = 1.0 - cfg.beta1.powi(t);
        let bc2 = 1.0 - cfg.beta2.powi(t);
        let before = w[watch];
        for j in 0..w.len() {
            w[j] *= 1.0 - cfg.lr * cfg.weight_decay;
            m[j] = cfg.beta1 * m[j] + (1.0 - cfg.beta1) * g[j];
            v[j] = cfg.beta2 * v[j] + (1.0 - cfg.beta2) * g[j] * g[j];
            w[j] -= cfg.lr * (m[j] / bc1) / ((v[j] / bc2).sqrt() + cfg.eps);
        }
        params.list[0].grad = g.clone();
        opt.update(&mut params, cfg.lr);
        for (a, b) in w.iter().zip(params.list[0].value.iter()) {
            err = err.max((a - b).abs());
        }
        frames.push(AdamFrame { t: t as u64, g: g[watch], m: m[watch], v: v[watch], bc1, bc2, step_size: cfg.lr / bc1, before, after: w[watch], engine: params.list[0].value[watch] });
        // Continue from the engine's weights so tiny float differences cannot compound.
        w.copy_from_slice(&params.list[0].value);
        hist.push(w.clone());
    }
    (frames, hist, err)
}

/// One recorded moment: the clock (token or step) and named value vectors at that moment.
#[derive(Debug, Clone, Default)]
pub struct Frame {
    pub clock: usize,
    pub values: Vec<(String, Vec<f32>)>,
}

/// A recording the Math view (and any view following the shared clock) can scrub and replay.
#[derive(Debug, Clone, Default)]
pub struct Recording {
    pub frames: Vec<Frame>,
}

impl Recording {
    pub fn push(&mut self, clock: usize, values: Vec<(String, Vec<f32>)>) {
        self.frames.push(Frame { clock, values });
    }
    /// The latest frame at or before `clock` (what a scrubbed view shows).
    pub fn at(&self, clock: usize) -> Option<&Frame> {
        self.frames.iter().rev().find(|f| f.clock <= clock)
    }
    pub fn value(&self, clock: usize, name: &str) -> Option<&[f32]> {
        self.at(clock)?.values.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_slice())
    }
    /// The change of `name` between two clocks (for morphing heatmaps).
    pub fn delta(&self, from: usize, to: usize, name: &str) -> Option<Vec<f32>> {
        let (a, b) = (self.value(from, name)?, self.value(to, name)?);
        Some(a.iter().zip(b).map(|(x, y)| y - x).collect())
    }
    /// Frames as plain-text netpbm heatmaps (P2), one per frame, for animated export.
    pub fn pgm_frames(&self, name: &str, w: usize) -> Vec<String> {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for f in &self.frames {
            for (_, v) in f.values.iter().filter(|(n, _)| n == name) {
                for &x in v {
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
        }
        let span = (hi - lo).max(1e-12);
        self.frames
            .iter()
            .filter_map(|f| {
                let v = &f.values.iter().find(|(n, _)| n == name)?.1;
                let h = v.len().div_ceil(w.max(1));
                let mut s = format!("P2\n{w} {h}\n255\n");
                for i in 0..w * h {
                    let x = v.get(i).copied().unwrap_or(lo);
                    s.push_str(&format!("{} ", (((x - lo) / span) * 255.0).round() as u8));
                    if i % w == w - 1 {
                        s.push('\n');
                    }
                }
                Some(s)
            })
            .collect()
    }
}

/// What-if: the sampling distribution under a temperature and top-k (renormalised), from logits.
pub fn what_if_sample(logits: &[f32], temperature: f32, top_k: usize) -> Vec<f64> {
    let t = temperature.max(1e-6) as f64;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let keep = if top_k == 0 { logits.len() } else { top_k.min(logits.len()) };
    let mx = logits[idx[0]] as f64;
    let mut p = vec![0.0; logits.len()];
    let mut z = 0.0;
    for &i in &idx[..keep] {
        p[i] = ((logits[i] as f64 - mx) / t).exp();
        z += p[i];
    }
    p.iter_mut().for_each(|x| *x /= z);
    p
}

/// An edit's before/after: per-element delta, its norm and the relative change.
pub fn delta(before: &[f32], after: &[f32]) -> (Vec<f32>, f64, f64) {
    let d: Vec<f32> = before.iter().zip(after).map(|(a, b)| b - a).collect();
    let n = d.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let b = before.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    (d, n, n / b.max(1e-30))
}

/// Percentile bootstrap confidence interval of the mean.
pub fn bootstrap_ci(x: &[f64], level: f64, reps: usize, seed: u64) -> (f64, f64, f64) {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let mut rng = Rng::new(seed);
    let mut ms: Vec<f64> = (0..reps).map(|_| (0..x.len()).map(|_| x[rng.below(x.len())]).sum::<f64>() / x.len() as f64).collect();
    ms.sort_by(f64::total_cmp);
    let a = (1.0 - level) / 2.0;
    let q = |p: f64| ms[((p * (reps - 1) as f64).round() as usize).min(reps - 1)];
    (mean, q(a), q(1.0 - a))
}

/// Two-sided permutation test for a difference in means; returns the p-value.
pub fn permutation_test(a: &[f64], b: &[f64], reps: usize, seed: u64) -> f64 {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let obs = (mean(a) - mean(b)).abs();
    let mut all: Vec<f64> = a.iter().chain(b).copied().collect();
    let mut rng = Rng::new(seed);
    let mut hits = 0;
    for _ in 0..reps {
        for i in (1..all.len()).rev() {
            all.swap(i, rng.below(i + 1));
        }
        if (mean(&all[..a.len()]) - mean(&all[a.len()..])).abs() >= obs - 1e-12 {
            hits += 1;
        }
    }
    (hits + 1) as f64 / (reps + 1) as f64
}

/// Viscous Burgers u_t + u u_x = ν u_xx: residual by central differences of a field u(x, t).
pub fn burgers_residual(u: &dyn Fn(f64, f64) -> f64, nu: f64, x: f64, t: f64) -> f64 {
    let h = 1e-4;
    let ut = (u(x, t + h) - u(x, t - h)) / (2.0 * h);
    let ux = (u(x + h, t) - u(x - h, t)) / (2.0 * h);
    let uxx = (u(x + h, t) - 2.0 * u(x, t) + u(x - h, t)) / (h * h);
    ut + u(x, t) * ux - nu * uxx
}

/// The exact viscous-Burgers travelling shock u = c − a tanh(a (x − c t) / (2ν)).
pub fn burgers_shock(c: f64, a: f64, nu: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, t| c - a * (a * (x - c * t) / (2.0 * nu)).tanh()
}

/// Dimensional analysis: exponents over (M, L, T). Returns true when both sides agree.
pub fn dims_match(lhs: [i32; 3], terms: &[[i32; 3]]) -> bool {
    terms.iter().all(|t| *t == lhs)
}

/// A real descent on the unembedding: the rows of W_U for the target and the three likeliest
/// tokens are trained with AdamW on −log p(target) for the walked token's final state, the other
/// logits held fixed. Gives the loss per step, the watched weight's frames and every step's rows.
#[derive(Debug, Clone, Default)]
pub struct Descent {
    pub rows: Vec<usize>,
    pub width: usize,
    pub loss: Vec<f64>,
    pub frames: Vec<AdamFrame>,
    /// rows × width weights after each step (step 0 = before).
    pub hist: Vec<Vec<f32>>,
    pub max_err: f32,
}

pub fn unembed_descent(m: &crate::model::Model, h_final: &[f32], logits_row: &[f32], target: usize, cfg: &Config, steps: usize, width: usize) -> Descent {
    let head = m.head.as_ref().unwrap_or(&m.embed);
    let hn = m.final_norm.as_ref().map_or_else(|| h_final.to_vec(), |n| super::step::norm(n, h_final, m.hidden));
    let mut order: Vec<usize> = (0..logits_row.len()).collect();
    order.sort_by(|a, b| logits_row[*b].total_cmp(&logits_row[*a]));
    let mut rows = vec![target];
    rows.extend(order.iter().copied().filter(|&i| i != target).take(3));
    let cols = head.cols;
    let mut w0 = Vec::with_capacity(rows.len() * cols);
    let mut buf = vec![0f32; cols];
    for &r in &rows {
        head.row(r, &mut buf);
        w0.extend_from_slice(&buf);
    }
    let scale = m.logit_scale;
    let mut loss = Vec::new();
    let probs = |w: &[f32]| -> Vec<f64> {
        let mut z: Vec<f64> = logits_row.iter().map(|v| *v as f64).collect();
        for (k, &r) in rows.iter().enumerate() {
            z[r] = (w[k * cols..(k + 1) * cols].iter().zip(&hn).map(|(a, b)| a * b).sum::<f32>() * scale) as f64;
        }
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = z.iter().map(|v| (v - mx).exp()).sum();
        z.iter().map(|v| (v - mx).exp() / s).collect()
    };
    let rows2 = rows.clone();
    let (frames, mut hist, max_err) = adam_descend(cfg, &w0, steps, 0, |_, w| {
        let p = probs(w);
        loss.push(-p[target].max(1e-300).ln());
        let mut g = vec![0f32; w.len()];
        for (k, &r) in rows2.iter().enumerate() {
            let dz = (p[r] - if r == target { 1.0 } else { 0.0 }) as f32 * scale;
            for c in 0..cols {
                g[k * cols + c] = dz * hn[c];
            }
        }
        g
    });
    hist.insert(0, w0);
    let keep = width.min(cols);
    let hist = hist.iter().map(|w| (0..rows.len()).flat_map(|k| w[k * cols..k * cols + keep].to_vec()).collect()).collect();
    Descent { rows, width: keep, loss, frames, hist, max_err }
}

/// The block's matrices a what-if can change: (name, matrix).
pub fn block_linears(b: &crate::model::Block) -> Vec<(&'static str, &crate::linear::Linear)> {
    let mut out = Vec::new();
    if !b.attention_free() {
        let a = &b.attention;
        out.extend([("W_Q", &a.q), ("W_K", &a.k), ("W_V", &a.v), ("W_O", &a.o)]);
    }
    if let crate::model::FeedForward::Dense(e) = &b.feed_forward {
        if let Some(g) = &e.gate {
            out.push(("W_gate", g));
        }
        out.extend([("W_up", &e.up), ("W_down", &e.down)]);
    }
    out.retain(|(_, l)| l.rows > 0 && l.cols > 0);
    out
}

/// One weight changed and followed to the output, through our written-out blocks.
#[derive(Debug, Clone, Default)]
pub struct WeightNudge {
    pub tensor: String,
    pub row: usize,
    pub col: usize,
    pub weight: f32,
    pub delta: f32,
    /// ‖Δh‖ at the last token after each layer from the changed one to the end.
    pub per_layer: Vec<f32>,
    /// ‖Δ(output of W)‖ at the last token: |δ · x_c| (the first-order and exact change there).
    pub at_weight: f32,
    pub kl: f64,
    pub moved: Vec<(usize, f64, f64)>,
    /// Relative error of the unchanged walk's final state against the engine.
    pub check: f32,
    /// The changed model's final state at the last token.
    pub state: Vec<f32>,
}

/// W[r][c] += δ in matrix `which` of block `layer`; every later layer is rerun from our equations
/// (with and without the change, so the difference is the change's alone).
pub fn weight_nudge(m: &crate::model::Model, ids: &[u32], layer: usize, which: usize, row: usize, col: usize, delta: f32) -> modeldive_core::Result<WeightNudge> {
    use super::step;
    let Some(b) = m.blocks.get(layer) else { modeldive_core::bail!("Layer {layer} is outside the model") };
    let lins = block_linears(b);
    let Some(&(name, lin)) = lins.get(which) else { modeldive_core::bail!("This block has no matrix {which}") };
    let (row, col) = (row.min(lin.rows - 1), col.min(lin.cols - 1));
    let mut buf = vec![0f32; lin.cols];
    lin.row(row, &mut buf);
    let trace = step::engine_trace(m, ids)?;
    let t = ids.len();
    let d = m.hidden;
    let run = |nudged: bool| -> modeldive_core::Result<Vec<Vec<f32>>> {
        let mut h = trace.states[layer].clone();
        let mut all = Vec::new();
        for l in layer..m.blocks.len() {
            h = if nudged && l == layer { step::with_nudge(lin, row, col, delta, || step::block_out(m, l, &h, t))? } else { step::block_out(m, l, &h, t)? };
            all.push(h.clone());
        }
        Ok(all)
    };
    let base = run(false)?;
    let new = run(true)?;
    let last = |v: &[f32]| v[(t - 1) * d..t * d].to_vec();
    let per_layer = base.iter().zip(&new).map(|(a, b)| last(a).iter().zip(last(b)).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()).collect();
    let check = super::layers::rel(base.last().unwrap(), trace.states.last().unwrap());
    let probs = |h: &[f32]| -> Vec<f64> {
        let z = m.logits(h, t);
        let z = &z[(t - 1) * m.vocab..t * m.vocab];
        let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = z.iter().map(|v| (*v as f64 - mx).exp()).sum();
        z.iter().map(|v| (*v as f64 - mx).exp() / s).collect()
    };
    let (p0, p1) = (probs(base.last().unwrap()), probs(new.last().unwrap()));
    let kl = p0.iter().zip(&p1).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum();
    let mut order: Vec<usize> = (0..p0.len()).collect();
    order.sort_by(|&a, &b| (p1[b] - p0[b]).abs().total_cmp(&(p1[a] - p0[a]).abs()));
    let moved = order.iter().take(6).map(|&i| (i, p0[i], p1[i])).collect();
    // The input W sees at the last token: the block's normed input for Q/K/V/gate/up; for W_O and
    // W_down the change is read off the output difference directly.
    let at_weight = {
        let x_in = match &b.attn_norm {
            Some(n) => step::norm(n, &trace.states[layer][(t - 1) * d..t * d], d),
            None => trace.states[layer][(t - 1) * d..t * d].to_vec(),
        };
        if lin.cols == d && matches!(name, "W_Q" | "W_K" | "W_V") { (delta * x_in[col]).abs() } else { f32::NAN }
    };
    Ok(WeightNudge { tensor: lin.tag.as_deref().map_or_else(|| name.to_string(), str::to_string), row, col, weight: buf[col], delta, per_layer, at_weight, kl, moved, check, state: last(new.last().unwrap()) })
}

/// A LoRA adapter on the unembedding rows of the target and the likeliest tokens, trained with
/// AdamW on −log p(target): z_k = (W_k + s·(B A)_k) ĥ · τ, s = α/r (or α/√r, rsLoRA, as
/// `train::lora::LoraConfig::scale`), A initialised U(±1/√d) as PEFT does and B = 0. Each step's
/// gradients are written out (dB = s g (A ĥ)ᵀ, dA = s (Bᵀ g) ĥᵀ, g = τ(p − onehot)) and checked
/// against the training engine's tape; the update is checked against `train::optim`.
#[derive(Debug, Clone, Default)]
pub struct LoraLab {
    pub rows: Vec<usize>,
    pub rank: usize,
    pub scale: f32,
    pub loss: Vec<f64>,
    /// ‖s B A‖_F after each step.
    pub delta_norm: Vec<f32>,
    /// Largest |ours − tape| over the gradients of every step.
    pub grad_err: f32,
    /// Largest |ours − train::optim| over the AdamW updates.
    pub adam_err: f32,
    /// rows × width of s B A after each step (for the heatmap).
    pub hist: Vec<Vec<f32>>,
    pub width: usize,
    pub trainable: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn lora_head(m: &crate::model::Model, h_final: &[f32], logits_row: &[f32], target: usize, rank: usize, alpha: f32, rslora: bool, cfg: &Config, steps: usize, width: usize) -> LoraLab {
    use crate::train::tape::Tape;
    let head = m.head.as_ref().unwrap_or(&m.embed);
    let d = head.cols;
    let hn = m.final_norm.as_ref().map_or_else(|| h_final.to_vec(), |n| super::step::norm(n, h_final, m.hidden));
    let mut order: Vec<usize> = (0..logits_row.len()).collect();
    order.sort_by(|a, b| logits_row[*b].total_cmp(&logits_row[*a]));
    let mut rows = vec![target];
    rows.extend(order.iter().copied().filter(|&i| i != target).take(7));
    let k = rows.len();
    let mut wk = Vec::with_capacity(k * d);
    let mut buf = vec![0f32; d];
    for &r in &rows {
        head.row(r, &mut buf);
        wk.extend_from_slice(&buf);
    }
    let lc = crate::train::lora::LoraConfig { r: rank, alpha, rslora, ..Default::default() };
    let s = lc.scale();
    let tau = m.logit_scale;
    // The other logits as one log-sum-exp entry: softmax over [rows; rest] gives the exact p of the rows.
    let rest = {
        let z: Vec<f64> = logits_row.iter().enumerate().filter(|(i, _)| !rows.contains(i)).map(|(_, v)| *v as f64).collect();
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (mx + z.iter().map(|v| (v - mx).exp()).sum::<f64>().ln()) as f32
    };
    let mut rng = 0x10ba_u64;
    let bound = 1.0 / (d as f32).sqrt();
    let a0: Vec<f32> = (0..rank * d)
        .map(|_| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * bound
        })
        .collect();
    let mut w0 = a0;
    w0.extend(vec![0f32; k * rank]);
    let (mut loss, mut grad_err) = (Vec::new(), 0f32);
    let split = rank * d;
    let (_frames, hist, adam_err) = adam_descend(cfg, &w0, steps, 0, |_, w| {
        let (a, bm) = w.split_at(split);
        let u: Vec<f64> = (0..rank).map(|i| (0..d).map(|c| a[i * d + c] as f64 * hn[c] as f64).sum()).collect();
        let z: Vec<f64> = (0..k).map(|r| ((0..d).map(|c| wk[r * d + c] as f64 * hn[c] as f64).sum::<f64>() + s as f64 * (0..rank).map(|i| bm[r * rank + i] as f64 * u[i]).sum::<f64>()) * tau as f64).collect();
        let mx = z.iter().cloned().fold(rest as f64, f64::max);
        let zs: f64 = z.iter().map(|v| (v - mx).exp()).sum::<f64>() + (rest as f64 - mx).exp();
        let p: Vec<f64> = z.iter().map(|v| (v - mx).exp() / zs).collect();
        loss.push(-p[0].max(1e-300).ln());
        let g: Vec<f64> = (0..k).map(|r| tau as f64 * (p[r] - if r == 0 { 1.0 } else { 0.0 })).collect();
        let mut out = vec![0f32; w.len()];
        for i in 0..rank {
            let btg: f64 = (0..k).map(|r| bm[r * rank + i] as f64 * g[r]).sum();
            for c in 0..d {
                out[i * d + c] = (s as f64 * btg * hn[c] as f64) as f32;
            }
        }
        for r in 0..k {
            for i in 0..rank {
                out[split + r * rank + i] = (s as f64 * g[r] * u[i]) as f32;
            }
        }
        // The same gradients from the training engine's tape.
        let mut tp = Tape::new();
        let x = tp.input(hn.clone(), &[1, d]);
        let wv = tp.input(wk.clone(), &[k, d]);
        let av = tp.var(a.to_vec(), &[rank, d]);
        let bv = tp.var(bm.to_vec(), &[k, rank]);
        let z0 = tp.linear(x, wv, None);
        let ua = tp.linear(x, av, None);
        let dz = tp.linear(ua, bv, None);
        let dz = tp.scale(dz, s);
        let zz = tp.add(z0, dz);
        let zz = tp.scale(zz, tau);
        let rv = tp.input(vec![rest], &[1, 1]);
        let all = tp.concat(&[zz, rv], 1);
        let l = tp.cross_entropy(all, &[0]);
        let gr = tp.backward(l);
        for (id, off) in [(av, 0), (bv, split)] {
            if let Some(gt) = gr.of(id) {
                for (j, v) in gt.iter().enumerate() {
                    grad_err = grad_err.max((v - out[off + j]).abs());
                }
            }
        }
        out
    });
    let keep = width.min(d);
    let mut all_hist = vec![w0];
    all_hist.extend(hist);
    let mut delta_norm = Vec::new();
    let mut heat = Vec::new();
    for w in &all_hist {
        let (a, bm) = w.split_at(split);
        let mut full = vec![0f32; k * keep];
        let mut sq = 0f64;
        for r in 0..k {
            for c in 0..d {
                let v = s * (0..rank).map(|i| bm[r * rank + i] * a[i * d + c]).sum::<f32>();
                sq += (v as f64).powi(2);
                if c < keep {
                    full[r * keep + c] = v;
                }
            }
        }
        delta_norm.push(sq.sqrt() as f32);
        heat.push(full);
    }
    LoraLab { rows, rank, scale: s, loss, delta_norm, grad_err, adam_err, hist: heat, width: keep, trainable: rank * (d + k) }
}

/// LayerNorm / RMSNorm with a different ε, exactly: the norm rerun on the row (mean subtracted
/// for LayerNorm, γ and β applied). Returns the new row.
pub fn norm_with_eps(n: &crate::ops::Norm, row: &[f32], eps: f32) -> Vec<f32> {
    let mut m = n.clone();
    m.eps = eps;
    super::step::norm(&m, row, row.len())
}
