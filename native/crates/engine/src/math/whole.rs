//! Whole-model maths: parameter counts and FLOPs/memory per token from the model's own shapes,
//! singular-value spectra of real weights, a block's sensitivity around a real input, information
//! measures on real logits, the training update (gradient of the loss, the optimiser's equation
//! with its real hyper-parameters, checked against `train::optim`) and the effect of steering.

use modeldive_core::Result;

use super::step::{self, Weights};
use crate::linear::Linear;
use crate::model::{Controls, FeedForward, Model, Record, Trace};

#[derive(Debug, Clone, Default)]
pub struct Counts {
    pub params: f64,
    pub embed: f64,
    pub head: f64,
    pub per_layer: Vec<f64>,
    /// Parameters a token actually multiplies (top-k experts only).
    pub active: f64,
    /// Matmul FLOPs per token (2 · active matrix parameters), without attention.
    pub matmul_flops: f64,
    /// Attention score and mix FLOPs per token per position of context: 4 · L · heads · head_dim.
    pub attn_flops_per_ctx: f64,
    /// KV cache bytes per token at 16 bits.
    pub kv_bytes: f64,
    /// Weight bytes as stored.
    pub weight_bytes: f64,
}

fn lp(l: &Linear) -> f64 {
    (l.rows * l.cols + l.bias.as_ref().map_or(0, Vec::len)) as f64
}

fn norm_p(n: &Option<crate::ops::Norm>) -> f64 {
    n.as_ref().map_or(0.0, |n| (n.weight.as_ref().map_or(0, Vec::len) + n.bias.as_ref().map_or(0, Vec::len)) as f64)
}

/// Count the model's parameters and costs from its loaded matrices.
pub fn counts(m: &Model) -> Counts {
    let mut c = Counts { embed: lp(&m.embed), ..Default::default() };
    c.head = m.head.as_ref().map_or(0.0, lp);
    for b in &m.blocks {
        let a = &b.attention;
        let mut p = norm_p(&b.attn_norm) + norm_p(&b.ff_norm) + norm_p(&b.post_attn_norm) + norm_p(&b.post_ff_norm);
        let mut active;
        if let Some(mb) = &b.mamba {
            let ssm = lp(&mb.in_proj) + lp(&mb.x_proj) + lp(&mb.dt_proj) + lp(&mb.out_proj);
            p += ssm + (mb.conv.len() + mb.a.len() + mb.d.len() + mb.conv_bias.as_ref().map_or(0, Vec::len)) as f64;
            active = ssm;
        } else {
            let att = lp(&a.q) + lp(&a.k) + lp(&a.v) + lp(&a.o);
            p += att + norm_p(&a.q_norm) + norm_p(&a.k_norm);
            active = att;
            c.attn_flops_per_ctx += 4.0 * (a.heads * a.head_dim) as f64;
            c.kv_bytes += 2.0 * 2.0 * (a.kv_heads * a.head_dim) as f64;
        }
        let ex = |e: &crate::model::Expert| lp(&e.up) + lp(&e.down) + e.gate.as_ref().map_or(0.0, lp);
        match &b.feed_forward {
            FeedForward::Dense(e) => {
                p += ex(e);
                active += ex(e);
            }
            FeedForward::Moe(moe) => {
                let all: f64 = moe.experts.iter().map(ex).sum();
                let one = moe.experts.first().map_or(0.0, ex);
                let shared = moe.shared.as_ref().map_or(0.0, ex) + moe.shared_gate.as_ref().map_or(0.0, lp);
                p += all + shared + lp(&moe.router);
                active += one * moe.top_k as f64 + shared + lp(&moe.router);
            }
            _ => {}
        }
        c.per_layer.push(p);
        c.active += active;
    }
    let layers: f64 = c.per_layer.iter().sum();
    c.params = c.embed + c.head + layers + norm_p(&m.final_norm);
    let head = m.head.as_ref().unwrap_or(&m.embed);
    c.matmul_flops = 2.0 * (c.active + lp(head));
    c.active += c.embed / m.embed.rows.max(1) as f64 + c.head;
    c.weight_bytes = m.bytes as f64;
    c
}

/// FLOPs for one token at context length `ctx`.
pub fn flops_per_token(c: &Counts, ctx: usize) -> f64 {
    c.matmul_flops + c.attn_flops_per_ctx * ctx as f64
}

/// The parameter-count formula of a dense pre-norm transformer, with its real values.
pub fn param_formula(m: &Model) -> String {
    let b = &m.blocks[0];
    let a = &b.attention;
    let d = m.hidden;
    let f = match &b.feed_forward {
        FeedForward::Dense(e) => e.up.rows,
        FeedForward::Moe(x) => x.experts.first().map_or(0, |e| e.up.rows),
        _ => 0,
    };
    let tied = m.head.is_none();
    format!(
        "N = {}V d + L\\left(d\\,(n_h + 2 n_{{kv}}) d_h + n_h d_h d + 3 d\\,d_{{ff}} + 2d\\right) + d,\\quad V={},\\ d={d},\\ L={},\\ n_h={},\\ n_{{kv}}={},\\ d_h={},\\ d_{{ff}}={f}",
        if tied { "" } else { "2" },
        m.vocab,
        m.blocks.len(),
        a.heads,
        a.kv_heads,
        a.head_dim
    )
}

/// Every singular value of a weight matrix (as the engine dequantises it), largest first.
pub fn spectrum(l: &Linear) -> Vec<f64> {
    let mut w = vec![0f32; l.rows * l.cols];
    for r in 0..l.rows {
        l.row(r, &mut w[r * l.cols..(r + 1) * l.cols]);
    }
    let mut s = modeldive_analysis::linalg::singular_values(&w, l.rows, l.cols);
    s.sort_by(|a, b| b.total_cmp(a));
    s
}

/// Effective rank exp(H(σ²/Σσ²)) and the rank keeping 90% of the energy.
pub fn ranks(s: &[f64]) -> (f64, usize) {
    let e: f64 = s.iter().map(|v| v * v).sum();
    if e <= 0.0 {
        return (0.0, 0);
    }
    let h: f64 = s.iter().map(|v| v * v / e).filter(|p| *p > 0.0).map(|p| -p * p.ln()).sum();
    let mut acc = 0.0;
    let mut k = 0;
    for v in s {
        acc += v * v;
        k += 1;
        if acc >= 0.9 * e {
            break;
        }
    }
    (h.exp(), k)
}

#[derive(Debug, Clone, Default)]
pub struct Sensitivity {
    /// ‖J u‖ / ‖u‖ for each random direction u (finite differences).
    pub gains: Vec<f32>,
    /// ‖(J − I) u‖ / ‖u‖: how much the block itself (not the skip path) responds.
    pub block_gains: Vec<f32>,
    /// Along the input itself (the radial direction a pre-norm cancels).
    pub radial: f32,
    pub eps: f32,
}

/// The block's Jacobian around a real input, probed with `dirs` random directions on the
/// chosen token's row (central differences on our reference, which matches the engine).
pub fn sensitivity(m: &Model, trace: &Trace, t: usize, layer: usize, token: usize, dirs: usize) -> Result<Sensitivity> {
    let d = m.hidden;
    let h = &trace.states[layer];
    let token = token.min(t - 1);
    let base = &h[token * d..(token + 1) * d];
    let scale = (base.iter().map(|v| v * v).sum::<f32>() / d as f32).sqrt().max(1e-3);
    let eps = 1e-2 * scale;
    let mut rng = crate::train::params::Rng::new(7);
    let out = |delta: &[f32]| -> Result<Vec<f32>> {
        let mut x = h.clone();
        for (a, b) in x[token * d..(token + 1) * d].iter_mut().zip(delta) {
            *a += b;
        }
        let w = step::block_out(m, layer, &x, t)?;
        Ok(w[token * d..(token + 1) * d].to_vec())
    };
    let mut s = Sensitivity { eps, ..Default::default() };
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let probe = |u: Vec<f32>| -> Result<(f32, f32)> {
        let un = norm(&u).max(1e-20);
        let scaled: Vec<f32> = u.iter().map(|v| v / un * eps).collect();
        let neg: Vec<f32> = scaled.iter().map(|v| -v).collect();
        let (a, b) = (out(&scaled)?, out(&neg)?);
        let ju: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x - y) / (2.0 * eps)).collect();
        let unit: Vec<f32> = scaled.iter().map(|v| v / eps).collect();
        let jm: Vec<f32> = ju.iter().zip(&unit).map(|(x, y)| x - y).collect();
        Ok((norm(&ju), norm(&jm)))
    };
    for _ in 0..dirs {
        let u: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
        let (g, bg) = probe(u)?;
        s.gains.push(g);
        s.block_gains.push(bg);
    }
    s.radial = probe(base.to_vec())?.1;
    Ok(s)
}

#[derive(Debug, Clone, Default)]
pub struct Info {
    pub entropy_nats: f64,
    pub perplexity: f64,
    /// (token id, probability), best first.
    pub top: Vec<(usize, f64)>,
    /// Entropy at temperatures 0.5, 1, 2.
    pub by_temperature: Vec<(f64, f64)>,
    /// KL(P_T=1 ‖ P_T=0.5).
    pub kl_sharpen: f64,
    /// Cross-entropy of the actual next tokens (mean nats over positions with a next token).
    pub cross_entropy: Option<f64>,
}

fn softmax_t(z: &[f32], t: f64) -> Vec<f64> {
    let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = z.iter().map(|&v| ((v as f64 - m) / t).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

fn entropy(p: &[f64]) -> f64 {
    p.iter().filter(|v| **v > 0.0).map(|v| -v * v.ln()).sum()
}

/// Probability and information measures of the next-token distribution at `token` (logits are
/// tokens × vocab) and the cross-entropy of `ids` against the model's predictions.
pub fn information(logits: &[f32], vocab: usize, ids: &[u32], token: usize) -> Info {
    let t = logits.len() / vocab.max(1);
    let z = &logits[token.min(t - 1) * vocab..(token.min(t - 1) + 1) * vocab];
    let p = softmax_t(z, 1.0);
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
    let h = entropy(&p);
    let sharp = softmax_t(z, 0.5);
    let kl: f64 = p.iter().zip(&sharp).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum();
    let ce = (t > 1 && ids.len() == t).then(|| {
        (0..t - 1)
            .map(|i| {
                let pi = softmax_t(&logits[i * vocab..(i + 1) * vocab], 1.0);
                -pi[ids[i + 1] as usize].max(1e-300).ln()
            })
            .sum::<f64>()
            / (t - 1) as f64
    });
    Info { entropy_nats: h, perplexity: h.exp(), top: order.iter().take(8).map(|&i| (i, p[i])).collect(), by_temperature: [0.5, 1.0, 2.0].iter().map(|&tt| (tt, entropy(&softmax_t(z, tt)))).collect(), kl_sharpen: kl, cross_entropy: ce }
}

/// One real training step on the unembedding, written out and checked against the engine's
/// optimiser: the loss at `token` for target `target`, ∂L/∂z = p − e_y, ∂L/∂W_U[i] = (p_i − y_i) h,
/// then AdamW with the given hyper-parameters on the `rows` most affected rows.
#[derive(Debug, Clone, Default)]
pub struct TrainStep {
    pub loss: f64,
    pub target: usize,
    pub dz_target: f32,
    pub rows: Vec<usize>,
    /// For the first touched weight: (g, m, v, m̂, v̂, before, after ours, after engine).
    pub first: [f32; 8],
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_err: f32,
}

pub fn train_step(m: &Model, h_final: &[f32], logits_row: &[f32], target: usize, cfg: &crate::train::optim::Config) -> TrainStep {
    let head = m.head.as_ref().unwrap_or(&m.embed);
    let p = softmax_t(logits_row, 1.0);
    let loss = -p[target].max(1e-300).ln();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
    let mut rows: Vec<usize> = vec![target];
    rows.extend(order.iter().copied().filter(|&i| i != target).take(3));
    let hn = m.final_norm.as_ref().map_or_else(|| h_final.to_vec(), |n| step::norm(n, h_final, m.hidden));
    let mut params = crate::train::params::Params::default();
    let mut ours = Vec::new();
    let mut first = [0f32; 8];
    for &r in &rows {
        let mut w = vec![0f32; head.cols];
        head.row(r, &mut w);
        let dz = (p[r] - if r == target { 1.0 } else { 0.0 }) as f32 * m.logit_scale;
        let g: Vec<f32> = hn.iter().map(|x| dz * x).collect();
        let i = params.add(&format!("W_U[{r}]"), &[head.cols], w.clone());
        params.list[i].grad = g.clone();
        // Our AdamW, step 1, from the equations.
        let (b1, b2) = (cfg.beta1, cfg.beta2);
        let mut after = Vec::with_capacity(w.len());
        for j in 0..w.len() {
            let mj = (1.0 - b1) * g[j];
            let vj = (1.0 - b2) * g[j] * g[j];
            let (mh, vh) = (mj / (1.0 - b1), vj / (1.0 - b2));
            let decayed = w[j] * (1.0 - cfg.lr * cfg.weight_decay);
            let a = decayed - cfg.lr * mh / (vh.sqrt() + cfg.eps);
            if ours.is_empty() && j == 0 {
                first = [g[0], mj, vj, mh, vh, w[0], a, 0.0];
            }
            after.push(a);
        }
        ours.push(after);
    }
    let mut opt = crate::train::optim::Optimizer::new(cfg.clone(), &params);
    opt.update(&mut params, cfg.lr);
    let mut max_err = 0f32;
    for (i, a) in ours.iter().enumerate() {
        for (x, y) in a.iter().zip(params.list[i].value.iter()) {
            max_err = max_err.max((x - y).abs());
        }
    }
    first[7] = params.list[0].value[0];
    let dz_target = (p[target] - 1.0) as f32;
    TrainStep { loss, target, dz_target, rows, first, lr: cfg.lr, beta1: cfg.beta1, beta2: cfg.beta2, eps: cfg.eps, weight_decay: cfg.weight_decay, max_err }
}

#[derive(Debug, Clone, Default)]
pub struct Steer {
    pub layer: usize,
    pub alpha: f32,
    /// ‖Δh‖ right after the layer (should be α‖v‖ exactly) and at the last layer.
    pub delta_at: f32,
    pub delta_last: f32,
    /// KL(before ‖ after) of the next-token distribution at the last position.
    pub kl: f64,
    /// (token, p before, p after) for the most changed tokens.
    pub moved: Vec<(usize, f64, f64)>,
}

/// Add α·v at `layer` (every position) and follow the change to the output.
pub fn steer(m: &Model, ids: &[u32], layer: usize, dir: &[f32], alpha: f32) -> Result<Steer> {
    let rec = Record { states: true, ..Default::default() };
    let run = |c: &Controls| -> Result<(Vec<f32>, Trace)> {
        let mut cache = m.new_cache();
        let mut tr = Trace::default();
        let l = m.forward(ids, &mut cache, c, rec, &mut tr)?;
        Ok((l, tr))
    };
    let (l0, t0) = run(&Controls::default())?;
    let c = Controls { steering: vec![(layer, dir.to_vec(), alpha)], ..Default::default() };
    let (l1, t1) = run(&c)?;
    let d = m.hidden;
    let t = ids.len();
    let last = |s: &[f32]| s[(t - 1) * d..t * d].to_vec();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let v = m.vocab;
    let (p0, p1) = (softmax_t(&l0[(t - 1) * v..t * v], 1.0), softmax_t(&l1[(t - 1) * v..t * v], 1.0));
    let kl = p0.iter().zip(&p1).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum();
    let mut order: Vec<usize> = (0..v).collect();
    order.sort_by(|a, b| (p1[*b] - p0[*b]).abs().total_cmp(&(p1[*a] - p0[*a]).abs()));
    Ok(Steer {
        layer,
        alpha,
        delta_at: diff(&last(&t1.states[layer + 1]), &last(&t0.states[layer + 1])),
        delta_last: diff(&last(t1.states.last().unwrap()), &last(t0.states.last().unwrap())),
        kl,
        moved: order.iter().take(5).map(|&i| (i, p0[i], p1[i])).collect(),
    })
}

/// Quantisation as noise: for a matrix, the signal-to-quantisation-noise ratio (dB) of each
/// re-quantisation scheme, over the first `rows` rows.
pub fn quant_noise(l: &Linear, rows: usize) -> Vec<(String, f64)> {
    let mut row = vec![0f32; l.cols];
    [Weights::Int8Row, Weights::Int4Group32]
        .iter()
        .map(|&w| {
            let (mut s, mut n) = (0f64, 0f64);
            for r in 0..rows.min(l.rows) {
                l.row(r, &mut row);
                let orig = row.clone();
                step::requantise(&mut row, w);
                for (a, b) in orig.iter().zip(&row) {
                    s += (*a as f64).powi(2);
                    n += ((a - b) as f64).powi(2);
                }
            }
            (w.label().to_string(), 10.0 * (s / n.max(1e-300)).log10())
        })
        .collect()
}
