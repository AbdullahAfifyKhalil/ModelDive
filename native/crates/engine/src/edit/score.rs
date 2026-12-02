//! Which parts of a model matter: layer-to-layer similarity (which layers can go), and the
//! importance of attention heads and MLP neurons by weight magnitude, by activation, or by a
//! first-order (gradient × activation) estimate of the loss change when they are removed.

use modeldive_core::{bail, Result};

use crate::linear::Linear;
use crate::model::{Controls, FeedForward, Model, Record, Trace};
use crate::train::llm::{self, Role};
use crate::train::tape::{Id, Tape};

fn trace(model: &Model, ids: &[u32], parts: bool) -> Result<Trace> {
    let mut cache = model.new_cache();
    let mut t = Trace::default();
    model.forward(ids, &mut cache, &Controls::default(), Record { states: true, parts, ..Default::default() }, &mut t)?;
    Ok(t)
}

/// Dense f32 copy of a matrix (`rows × cols`, row-major).
pub fn dense(l: &Linear) -> Vec<f32> {
    let mut w = vec![0f32; l.rows * l.cols];
    for r in 0..l.rows {
        l.row(r, &mut w[r * l.cols..(r + 1) * l.cols]);
    }
    w
}

fn angle(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += (*x as f64) * (*y as f64);
        aa += (*x as f64) * (*x as f64);
        bb += (*y as f64) * (*y as f64);
    }
    let c = (ab / (aa.sqrt() * bb.sqrt()).max(1e-30)).clamp(-1.0, 1.0);
    c.acos() / std::f64::consts::PI
}

/// Layer similarity over the texts. `angular[n - 1][l]` is the mean angular distance
/// (arccos of the cosine, over π) between the input of layer `l` and the output of layer
/// `l + n − 1` at the last position of each text (Gromov et al. 2024); `influence[l]` is
/// 1 − cos(input, output) of layer `l` averaged over every position (ShortGPT's block influence).
pub struct Similarity {
    pub angular: Vec<Vec<f64>>,
    pub influence: Vec<f64>,
}

pub fn layer_similarity(model: &Model, texts: &[Vec<u32>], max_n: usize) -> Result<Similarity> {
    let layers = model.layers();
    let d = model.hidden;
    let max_n = max_n.clamp(1, layers);
    let mut angular = vec![vec![0f64; layers]; max_n];
    let mut influence = vec![0f64; layers];
    let (mut count, mut positions) = (0usize, 0usize);
    for ids in texts.iter().filter(|t| !t.is_empty()) {
        let t = trace(model, ids, false)?;
        let last = ids.len() - 1;
        let at = |s: usize, p: usize| &t.states[s][p * d..(p + 1) * d];
        for n in 1..=max_n {
            for l in 0..=layers - n {
                angular[n - 1][l] += angle(at(l, last), at(l + n, last));
            }
        }
        for (l, inf) in influence.iter_mut().enumerate() {
            for p in 0..ids.len() {
                *inf += 1.0 - (angle(at(l, p), at(l + 1, p)) * std::f64::consts::PI).cos();
            }
        }
        count += 1;
        positions += ids.len();
    }
    for (n, row) in angular.iter_mut().enumerate() {
        for (l, v) in row.iter_mut().enumerate() {
            *v = if l + n < layers { *v / count.max(1) as f64 } else { f64::NAN };
        }
    }
    influence.iter_mut().for_each(|v| *v /= positions.max(1) as f64);
    Ok(Similarity { angular, influence })
}

/// The block of `n` consecutive layers whose input and output are closest (the last layer is
/// never suggested: it writes the answer). Returns (first layer, distance).
pub fn suggest_block(s: &Similarity, n: usize) -> Option<(usize, f64)> {
    let row = s.angular.get(n.checked_sub(1)?)?;
    let layers = s.influence.len();
    (0..layers.saturating_sub(n)).filter(|&l| l + n < layers && row[l].is_finite()).map(|l| (l, row[l])).min_by(|a, b| a.1.total_cmp(&b.1))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    Magnitude,
    Activation,
    Gradient,
}

impl By {
    pub fn from_name(s: &str) -> Option<By> {
        match s {
            "magnitude" | "weight" => Some(By::Magnitude),
            "activation" | "act" => Some(By::Activation),
            "gradient" | "taylor" | "grad" => Some(By::Gradient),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            By::Magnitude => "magnitude",
            By::Activation => "activation",
            By::Gradient => "gradient",
        }
    }
}

/// Per layer, per head / per neuron importance.
pub struct Importance {
    pub heads: Vec<Vec<f64>>,
    pub neurons: Vec<Vec<f64>>,
}

fn dense_parts(model: &Model, l: usize) -> Result<(&crate::model::Attention, &crate::model::Expert)> {
    let b = &model.blocks[l];
    match &b.feed_forward {
        FeedForward::Dense(e) if b.recur.is_none() && b.mamba.is_none() && b.conv.is_none() && b.delta.is_none() => Ok((&b.attention, e)),
        _ => bail!("Layer {l} is not an attention + dense MLP layer; head / neuron pruning covers those"),
    }
}

/// Column norms of a `rows × cols` matrix.
fn col_norms(w: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let mut n = vec![0f64; cols];
    for r in 0..rows {
        for (c, v) in n.iter_mut().enumerate() {
            let x = w[r * cols + c] as f64;
            *v += x * x;
        }
    }
    n.iter().map(|v| v.sqrt()).collect()
}

fn row_norms(w: &[f32], cols: usize) -> Vec<f64> {
    w.chunks(cols).map(|r| r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()).collect()
}

pub fn importance<'m>(model: &'m Model, texts: &[Vec<u32>], by: By) -> Result<Importance> {
    let layers = model.layers();
    let mut heads = Vec::with_capacity(layers);
    let mut neurons = Vec::with_capacity(layers);
    // Weight norms are needed by every method.
    let mut o_cols = Vec::new();
    let mut down_cols = Vec::new();
    for l in 0..layers {
        let (a, e) = dense_parts(model, l)?;
        o_cols.push(col_norms(&dense(&a.o), a.o.rows, a.o.cols));
        down_cols.push(col_norms(&dense(&e.down), e.down.rows, e.down.cols));
        let hd = a.head_dim;
        match by {
            By::Magnitude => {
                let q = row_norms(&dense(&a.q), a.q.cols);
                heads.push((0..a.heads).map(|h| (0..hd).map(|i| o_cols[l][h * hd + i].powi(2)).sum::<f64>().sqrt() * (0..hd).map(|i| q[h * hd + i].powi(2)).sum::<f64>().sqrt()).collect());
                let up = row_norms(&dense(&e.up), e.up.cols);
                neurons.push((0..e.down.cols).map(|j| down_cols[l][j] * up[j]).collect());
            }
            _ => {
                heads.push(vec![0f64; a.heads]);
                neurons.push(vec![0f64; e.down.cols]);
            }
        }
    }
    if by == By::Magnitude {
        return Ok(Importance { heads, neurons });
    }
    let d = model.hidden;
    let mut count = 0usize;
    if by == By::Activation {
        // Gram matrices W_o,hᵀ W_o,h give each head's write norm from its mixed values.
        let grams: Vec<Vec<Vec<f64>>> = (0..layers)
            .map(|l| {
                let a = &model.blocks[l].attention;
                let w = dense(&a.o);
                let hd = a.head_dim;
                (0..a.heads)
                    .map(|h| {
                        let mut g = vec![0f64; hd * hd];
                        for r in 0..a.o.rows {
                            let row = &w[r * a.o.cols + h * hd..r * a.o.cols + (h + 1) * hd];
                            for i in 0..hd {
                                for j in 0..hd {
                                    g[i * hd + j] += row[i] as f64 * row[j] as f64;
                                }
                            }
                        }
                        g
                    })
                    .collect()
            })
            .collect();
        for ids in texts.iter().filter(|t| !t.is_empty()) {
            let t = trace(model, ids, true)?;
            let n = ids.len();
            for l in 0..layers {
                let (a, e) = dense_parts(model, l)?;
                let hd = a.head_dim;
                let w = a.heads * hd;
                let mixed = &t.mixed[l];
                for p in 0..n {
                    for (h, g) in grams[l].iter().enumerate() {
                        let m = &mixed[p * w + h * hd..p * w + (h + 1) * hd];
                        let mut s = 0f64;
                        for i in 0..hd {
                            for j in 0..hd {
                                s += m[i] as f64 * g[i * hd + j] * m[j] as f64;
                            }
                        }
                        heads[l][h] += s.max(0.0).sqrt();
                    }
                }
                let inner = mlp_inner(model, l, &t, n);
                let m = e.up.rows;
                for p in 0..n {
                    for j in 0..m {
                        neurons[l][j] += inner[p * m + j].abs() as f64 * down_cols[l][j];
                    }
                }
            }
            count += n;
        }
    } else {
        if !crate::train::engine_grad::supported(model) {
            bail!("Gradient importance needs a model the training engine covers (attention + dense MLP)");
        }
        for ids in texts.iter().filter(|t| t.len() > 1) {
            let n = ids.len();
            let mut tape: Tape<'m> = Tape::new();
            let rows = tape.var(llm::embed_rows(model, ids), &[n, d]);
            let mut seen: Vec<(usize, Role, Id)> = Vec::new();
            let logits = {
                let mut hook = |tp: &mut Tape<'m>, layer: usize, role: Role, x: Id, w: &'m Linear| {
                    if matches!(role, Role::O | Role::Down) {
                        seen.push((layer, role, x));
                    }
                    let _ = w;
                    llm::plain(tp, layer, role, x, w)
                };
                llm::forward_all(&mut tape, model, rows, n, &mut hook)
            };
            let Some(logits) = logits else { bail!("Gradient importance is not available for this model") };
            let targets: Vec<i64> = ids[1..].iter().map(|&v| v as i64).chain(std::iter::once(-100)).collect();
            let loss = tape.cross_entropy(logits, &targets);
            let g = tape.backward(loss);
            for (l, role, x) in seen {
                let (Some(gr), xv) = (g.of(x), tape.value(x)) else { continue };
                match role {
                    Role::O => {
                        let a = &model.blocks[l].attention;
                        let (hd, w) = (a.head_dim, a.heads * a.head_dim);
                        for p in 0..n {
                            for h in 0..a.heads {
                                let s: f64 = (h * hd..(h + 1) * hd).map(|i| xv[p * w + i] as f64 * gr[p * w + i] as f64).sum();
                                heads[l][h] += s.abs();
                            }
                        }
                    }
                    _ => {
                        let m = neurons[l].len();
                        for p in 0..n {
                            for j in 0..m {
                                neurons[l][j] += (xv[p * m + j] as f64 * gr[p * m + j] as f64).abs();
                            }
                        }
                    }
                }
            }
            count += n;
        }
    }
    for v in heads.iter_mut().chain(neurons.iter_mut()) {
        v.iter_mut().for_each(|x| *x /= count.max(1) as f64);
    }
    Ok(Importance { heads, neurons })
}

/// Indices of the `keep` largest scores, in ascending index order.
pub fn top(scores: &[f64], keep: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut k: Vec<usize> = idx.into_iter().take(keep).collect();
    k.sort();
    k
}

/// The MLP's inner activations (the down projection's input, `[n × m]`) of layer `l`, rebuilt
/// from a trace recorded with states and parts (dense MLP layers).
pub fn mlp_inner(model: &Model, l: usize, t: &Trace, n: usize) -> Vec<f32> {
    let d = model.hidden;
    let b = &model.blocks[l];
    let FeedForward::Dense(e) = &b.feed_forward else { return Vec::new() };
    let mut y = t.states[l].clone();
    if !b.parallel {
        let mut attn = t.attention_out[l].clone();
        if let Some(nm) = &b.post_attn_norm {
            nm.apply(&mut attn, d);
        }
        y.iter_mut().zip(&attn).for_each(|(a, b)| *a += b * model.residual_scale);
    }
    if let Some(nm) = &b.ff_norm {
        nm.apply(&mut y, d);
    }
    let up = e.up.forward(&y, n);
    match &e.gate {
        Some(g) => g.forward(&y, n).iter().zip(&up).map(|(gv, u)| model.activation.apply(*gv) * u).collect(),
        None => up.iter().map(|u| model.activation.apply(*u)).collect(),
    }
}

/// A trace with states and parts.
pub fn full(model: &Model, ids: &[u32], controls: &Controls) -> Result<Trace> {
    let mut cache = model.new_cache();
    let mut t = Trace::default();
    model.forward(ids, &mut cache, controls, Record { states: true, parts: true, ..Default::default() }, &mut t)?;
    Ok(t)
}
