//! LSTM, GRU and plain RNN layers as ONNX defines them, keeping a trace of every time step (the
//! hidden state, the cell state and each gate) so the interface can play the sequence back.

use super::ops::{gemm, sigmoid};
use super::{Node, Tensor};
use modeldive_core::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {
    Lstm,
    Gru,
    Rnn,
    /// A Loop / Scan body: the state it carries from one iteration to the next.
    Loop,
}

impl Cell {
    pub fn name(self) -> &'static str {
        match self {
            Cell::Lstm => "LSTM",
            Cell::Gru => "GRU",
            Cell::Rnn => "RNN",
            Cell::Loop => "Loop",
        }
    }
    /// The gates the trace keeps, in order.
    pub fn gates(self) -> &'static [&'static str] {
        match self {
            Cell::Lstm => &["input", "forget", "cell", "output"],
            Cell::Gru => &["update", "reset", "new"],
            Cell::Rnn | Cell::Loop => &[],
        }
    }
}

/// What a recurrent layer did at every step, for the first sequence of the batch.
/// Every series is `steps × hidden`, indexed by the time step it belongs to (so a reverse
/// direction's values sit at the step they were computed for).
#[derive(Debug, Clone)]
pub struct RnnTrace {
    pub cell: Cell,
    pub directions: usize,
    pub hidden: usize,
    pub steps: usize,
    /// [direction] hidden state after each step.
    pub h: Vec<Vec<f32>>,
    /// [direction] cell state after each step (LSTM only; empty otherwise).
    pub c: Vec<Vec<f32>>,
    /// [gate][direction] gate activations, gates as `Cell::gates` names them.
    pub gates: Vec<Vec<Vec<f32>>>,
}

fn activation(name: &str, alpha: f32, beta: f32) -> Result<Box<dyn Fn(f32) -> f32>> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "sigmoid" => Box::new(sigmoid),
        "tanh" => Box::new(f32::tanh),
        "relu" => Box::new(|v: f32| v.max(0.0)),
        "hardsigmoid" => Box::new(move |v: f32| (alpha * v + beta).clamp(0.0, 1.0)),
        "affine" => Box::new(move |v: f32| alpha * v + beta),
        "leakyrelu" => Box::new(move |v: f32| if v >= 0.0 { v } else { alpha * v }),
        "softsign" => Box::new(|v: f32| v / (1.0 + v.abs())),
        "softplus" => Box::new(super::ops::softplus),
        other => bail!("recurrent activation {other} is not supported"),
    })
}

/// Run an LSTM, GRU or RNN node. Inputs: X, W, R, B, sequence_lens, initial_h, (initial_c, P).
pub fn run(node: &Node, cell: Cell, ins: &[Option<&Tensor>]) -> Result<(Vec<Tensor>, RnnTrace)> {
    let x = super::ops::input(ins, 0, node)?;
    let w = super::ops::input(ins, 1, node)?;
    let r = super::ops::input(ins, 2, node)?;
    let bias = super::ops::optional(ins, 3);
    let init_h = super::ops::optional(ins, 5);
    let init_c = super::ops::optional(ins, 6).filter(|_| cell == Cell::Lstm);
    let peep = super::ops::optional(ins, 7).filter(|_| cell == Cell::Lstm);
    let cont = super::ops::optional(ins, 8);
    let static_bias = super::ops::optional(ins, 9);
    let batch_first = node.int("layout", 0) == 1;
    if x.shape.len() != 3 {
        bail!("{} ({}): the input should be [steps, batch, features], got {:?}", node.name, node.op, x.shape);
    }
    let (steps, batch, feat) = if batch_first { (x.shape[1], x.shape[0], x.shape[2]) } else { (x.shape[0], x.shape[1], x.shape[2]) };
    let dirs = w.shape[0];
    let gates = match cell {
        Cell::Lstm => 4,
        Cell::Gru => 3,
        Cell::Rnn | Cell::Loop => 1,
    };
    let hidden = node.int("hidden_size", (w.shape[1] / gates) as i64) as usize;
    let direction = node.str("direction").unwrap_or("forward").to_string();
    if w.shape[1] != gates * hidden || w.shape[2] != feat {
        bail!("{} ({}): weights {:?} do not fit {feat} features and {hidden} units", node.name, node.op, w.shape);
    }
    let g4 = gates * hidden;
    if let Some(b) = bias.filter(|b| b.data.len() < dirs * 2 * g4) {
        bail!("{} ({}): the bias has {} values, {} are needed", node.name, node.op, b.data.len(), dirs * 2 * g4);
    }
    if r.data.len() < dirs * g4 * hidden {
        bail!("{} ({}): recurrent weights {:?} do not fit {hidden} units", node.name, node.op, r.shape);
    }
    if let Some(t) = [init_h, init_c].into_iter().flatten().find(|t| t.data.len() < dirs * batch * hidden) {
        bail!("{} ({}): the starting state {:?} does not fit {batch} sequences of {hidden} units", node.name, node.op, t.shape);
    }
    let clip = node.attrs.get("clip").and_then(|v| v.as_f64()).map(|v| v as f32);
    let cell_clip = node.attrs.get("cell_clip").and_then(|v| v.as_f64()).map(|v| v as f32).filter(|&v| v > 0.0);
    let input_forget = node.int("input_forget", 0) == 1;
    let names: Vec<String> = node.strs("activations").unwrap_or_default();
    let alphas = node.floats("activation_alpha").unwrap_or_default();
    let betas = node.floats("activation_beta").unwrap_or_default();
    let defaults: &[&str] = match cell {
        Cell::Lstm => &["Sigmoid", "Tanh", "Tanh"],
        Cell::Gru => &["Sigmoid", "Tanh"],
        Cell::Rnn | Cell::Loop => &["Tanh"],
    };
    let per = defaults.len();
    let linear_before_reset = node.int("linear_before_reset", 0) == 1;
    // x as [steps, batch, feat]
    let xs: Vec<f32> = if batch_first { super::ops::transpose(x, &[1, 0, 2]).data } else { x.data.clone() };
    let mut y = vec![0f32; steps * dirs * batch * hidden];
    let mut y_h = vec![0f32; dirs * batch * hidden];
    let mut y_c = vec![0f32; dirs * batch * hidden];
    let mut trace = RnnTrace {
        cell,
        directions: dirs,
        hidden,
        steps,
        h: vec![vec![0f32; steps * hidden]; dirs],
        c: if cell == Cell::Lstm { vec![vec![0f32; steps * hidden]; dirs] } else { Vec::new() },
        gates: vec![vec![vec![0f32; steps * hidden]; dirs]; cell.gates().len()],
    };
    for d in 0..dirs {
        let mut acts = Vec::new();
        for k in 0..per {
            let at = d * per + k;
            let name = names.get(at).map(String::as_str).unwrap_or(defaults[k]);
            acts.push(activation(name, alphas.get(at).copied().unwrap_or(0.01), betas.get(at).copied().unwrap_or(0.0))?);
        }
        let reverse = direction == "reverse" || (direction == "bidirectional" && d == 1);
        let wd = &w.data[d * g4 * feat..(d + 1) * g4 * feat];
        let rd = &r.data[d * g4 * hidden..(d + 1) * g4 * hidden];
        let (wb, rb): (Vec<f32>, Vec<f32>) = match bias {
            Some(b) => (b.data[d * 2 * g4..d * 2 * g4 + g4].to_vec(), b.data[d * 2 * g4 + g4..(d + 1) * 2 * g4].to_vec()),
            None => (vec![0.0; g4], vec![0.0; g4]),
        };
        // Input contributions for every step at once: [steps·batch, gates·hidden].
        let mut xw = vec![0f32; steps * batch * g4];
        gemm(steps * batch, g4, feat, 1.0, &xs, feat, false, wd, feat, true, 0.0, &mut xw, g4);
        let mut h: Vec<f32> = init_h.map_or(vec![0.0; batch * hidden], |t| t.data[d * batch * hidden..(d + 1) * batch * hidden].to_vec());
        let mut c: Vec<f32> = init_c.map_or(vec![0.0; batch * hidden], |t| t.data[d * batch * hidden..(d + 1) * batch * hidden].to_vec());
        let mut hr = vec![0f32; batch * g4];
        let mut h_cont = Vec::new();
        for s in 0..steps {
            let t = if reverse { steps - 1 - s } else { s };
            let h_in_slice: &[f32] = if let Some(ct) = cont {
                h_cont.resize(batch * hidden, 0.0);
                for b in 0..batch {
                    let cv = ct.data.get(t * batch + b).copied().unwrap_or(1.0);
                    for u in 0..hidden {
                        h_cont[b * hidden + u] = h[b * hidden + u] * cv;
                    }
                }
                &h_cont
            } else {
                &h
            };
            gemm(batch, g4, hidden, 1.0, h_in_slice, hidden, false, rd, hidden, true, 0.0, &mut hr, g4);
            for b in 0..batch {
                let xg = &xw[(t * batch + b) * g4..(t * batch + b + 1) * g4];
                let rg = &hr[b * g4..(b + 1) * g4];
                let sb: Option<&[f32]> = static_bias.map(|st| {
                    let base = if st.data.len() == dirs * batch * g4 { (d * batch + b) * g4 } else { b * g4 };
                    &st.data[base..base + g4]
                });
                let cont_val = cont.and_then(|ct| ct.data.get(t * batch + b).copied()).unwrap_or(1.0);
                let hb = &mut h[b * hidden..(b + 1) * hidden];
                let cb = &mut c[b * hidden..(b + 1) * hidden];
                let clipped = |v: f32| clip.map_or(v, |c| v.clamp(-c, c));
                for u in 0..hidden {
                    if cell == Cell::Gru {
                        break;
                    }
                    let gate_sum = |g: usize| {
                        xg[g * hidden + u]
                            + rg[g * hidden + u]
                            + wb[g * hidden + u]
                            + rb[g * hidden + u]
                            + sb.map_or(0.0, |s| s[g * hidden + u])
                    };
                    let pre = |g: usize| clipped(gate_sum(g));
                    match cell {
                        Cell::Lstm => {
                            // ONNX order: input, output, forget, cell
                            let c_prev = if cont.is_some() && cont_val == 0.0 { 0.0 } else { cb[u] };
                            let p = |k: usize| peep.map_or(0.0, |p| p.data[d * 3 * hidden + k * hidden + u]);
                            let i = acts[0](clipped(gate_sum(0) + p(0) * c_prev));
                            let f = if input_forget {
                                1.0 - i
                            } else {
                                acts[0](clipped(gate_sum(2) + p(2) * c_prev))
                            };
                            let g = acts[1](pre(3));
                            let mut cn = f * c_prev + i * g;
                            if let Some(cc) = cell_clip {
                                cn = cn.clamp(-cc, cc);
                            }
                            let o = acts[0](clipped(gate_sum(1) + p(1) * cn));
                            cb[u] = cn;
                            hb[u] = o * acts[2](cn);
                            if b == 0 {
                                for (k, v) in [i, f, g, o].into_iter().enumerate() {
                                    trace.gates[k][d][t * hidden + u] = v;
                                }
                            }
                        }
                        Cell::Gru => {}
                        Cell::Rnn | Cell::Loop => hb[u] = acts[0](pre(0)),
                    }
                }
                if cell == Cell::Gru {
                    // ONNX order: update, reset, hidden
                    let pre = |g: usize, u: usize| clipped(xg[g * hidden + u] + rg[g * hidden + u] + wb[g * hidden + u] + rb[g * hidden + u]);
                    let z: Vec<f32> = (0..hidden).map(|u| acts[0](pre(0, u))).collect();
                    let rr: Vec<f32> = (0..hidden).map(|u| acts[0](pre(1, u))).collect();
                    let n: Vec<f32> = (0..hidden)
                        .map(|u| {
                            let rec = if linear_before_reset {
                                rr[u] * (rg[2 * hidden + u] + rb[2 * hidden + u])
                            } else {
                                let row = &rd[(2 * hidden + u) * hidden..(2 * hidden + u + 1) * hidden];
                                row.iter().zip(hb.iter()).zip(&rr).map(|((w, h), r)| w * h * r).sum::<f32>() + rb[2 * hidden + u]
                            };
                            acts[1](clipped(xg[2 * hidden + u] + wb[2 * hidden + u] + rec))
                        })
                        .collect();
                    for u in 0..hidden {
                        hb[u] = (1.0 - z[u]) * n[u] + z[u] * hb[u];
                        if b == 0 {
                            trace.gates[0][d][t * hidden + u] = z[u];
                            trace.gates[1][d][t * hidden + u] = rr[u];
                            trace.gates[2][d][t * hidden + u] = n[u];
                        }
                    }
                }
            }
            for b in 0..batch {
                y[((t * dirs + d) * batch + b) * hidden..((t * dirs + d) * batch + b + 1) * hidden].copy_from_slice(&h[b * hidden..(b + 1) * hidden]);
            }
            trace.h[d][t * hidden..(t + 1) * hidden].copy_from_slice(&h[..hidden]);
            if cell == Cell::Lstm {
                trace.c[d][t * hidden..(t + 1) * hidden].copy_from_slice(&c[..hidden]);
            }
        }
        y_h[d * batch * hidden..(d + 1) * batch * hidden].copy_from_slice(&h);
        y_c[d * batch * hidden..(d + 1) * batch * hidden].copy_from_slice(&c);
    }
    let y = if batch_first {
        super::ops::transpose(&Tensor::new(vec![steps, dirs, batch, hidden], y), &[2, 0, 1, 3])
    } else {
        Tensor::new(vec![steps, dirs, batch, hidden], y)
    };
    let state = |v: Vec<f32>| if batch_first { super::ops::transpose(&Tensor::new(vec![dirs, batch, hidden], v), &[1, 0, 2]) } else { Tensor::new(vec![dirs, batch, hidden], v) };
    let mut outs = vec![y, state(y_h)];
    if cell == Cell::Lstm {
        outs.push(state(y_c));
    }
    Ok((outs, trace))
}

