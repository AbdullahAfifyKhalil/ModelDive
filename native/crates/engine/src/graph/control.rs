//! Control flow: If, Loop and Scan, whose bodies are subgraphs that may read values of the graph
//! around them.

use std::sync::Arc;

use super::{ops, run_graph, Cell, Node, RnnTrace, Scope, Tensor};
use modeldive_core::{bail, Error, Result};

/// Loops longer than this are refused rather than left to run for ever.
const MAX_TRIPS: usize = 1 << 20;

/// The carried state the Live view draws as a tape: the widest float state of at most 4096
/// values (the hidden state of a loop-built recurrent cell), one row per iteration.
struct Tape {
    pick: Option<usize>,
    width: usize,
    rows: Vec<f32>,
    steps: usize,
}

impl Tape {
    fn new(state: &[Arc<Tensor>]) -> Tape {
        let pick = (0..state.len()).filter(|&i| state[i].items.is_none() && (2..=4096).contains(&state[i].data.len())).max_by_key(|&i| state[i].data.len());
        Tape { pick, width: pick.map_or(0, |i| state[i].data.len()), rows: Vec::new(), steps: 0 }
    }
    fn push(&mut self, state: &[Arc<Tensor>]) {
        if let Some(i) = self.pick {
            if state.get(i).is_some_and(|s| s.data.len() == self.width) && self.steps < 4096 {
                self.rows.extend_from_slice(&state[i].data);
                self.steps += 1;
            }
        }
    }
    fn trace(self) -> Option<RnnTrace> {
        (self.pick.is_some() && self.steps > 0).then(|| RnnTrace { cell: Cell::Loop, directions: 1, hidden: self.width, steps: self.steps, h: vec![self.rows], c: Vec::new(), gates: Vec::new() })
    }
}

/// Loop and Scan with the tape of their carried state.
pub fn eval_traced(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Option<(Vec<Tensor>, Option<RnnTrace>)>> {
    Ok(match node.op.as_str() {
        "Loop" => Some(looped(node, ins, scope)?),
        "Scan" => Some(scan(node, ins, scope)?),
        _ => eval(node, ins, scope)?.map(|o| (o, None)),
    })
}

pub fn eval(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Option<Vec<Tensor>>> {
    Ok(Some(match node.op.as_str() {
        "If" => {
            let cond = ops::input(ins, 0, node)?.data.first().copied().unwrap_or(0.0) != 0.0;
            let g = node.graph(if cond { "then_branch" } else { "else_branch" }).ok_or_else(|| Error::new(format!("{} (If) has no branch to take", node.name)))?;
            run_graph(g, Vec::new(), scope)?.into_iter().map(unwrap).collect()
        }
        "Loop" => looped(node, ins, scope)?.0,
        "Scan" => scan(node, ins, scope)?.0,
        _ => return Ok(None),
    }))
}

fn unwrap(t: Arc<Tensor>) -> Tensor {
    Arc::try_unwrap(t).unwrap_or_else(|t| (*t).clone())
}

/// One slice of `t` along `axis`, that axis removed.
pub fn take(t: &Tensor, axis: usize, i: usize) -> Tensor {
    let outer: usize = t.shape[..axis].iter().product();
    let n = t.shape[axis];
    let inner: usize = t.shape[axis + 1..].iter().product();
    let mut data = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        data.extend_from_slice(&t.data[(o * n + i) * inner..(o * n + i + 1) * inner]);
    }
    let mut shape = t.shape.clone();
    shape.remove(axis);
    Tensor::new(shape, data)
}

/// Equal-shaped tensors stacked along a new `axis`.
pub fn stack(parts: &[Tensor], axis: usize) -> Result<Tensor> {
    let Some(first) = parts.first() else { return Ok(Tensor::new(vec![0], Vec::new())) };
    if parts.iter().any(|p| p.shape != first.shape) {
        bail!("Loop/Scan outputs changed shape between iterations ({:?} vs others)", first.shape);
    }
    let outer: usize = first.shape[..axis].iter().product();
    let inner: usize = first.shape[axis..].iter().product();
    let mut data = Vec::with_capacity(outer * inner * parts.len());
    for o in 0..outer {
        for p in parts {
            data.extend_from_slice(&p.data[o * inner..(o + 1) * inner]);
        }
    }
    let mut shape = first.shape.clone();
    shape.insert(axis, parts.len());
    Ok(Tensor::new(shape, data))
}

fn looped(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<(Vec<Tensor>, Option<RnnTrace>)> {
    let body = node.graph("body").ok_or_else(|| Error::new(format!("{} (Loop) has no body", node.name)))?;
    let trips = ops::optional(ins, 0).map(|t| t.data.first().copied().unwrap_or(0.0).max(0.0) as usize);
    let mut cond = ops::optional(ins, 1).is_none_or(|t| t.data.first().copied().unwrap_or(0.0) != 0.0);
    let mut state: Vec<Arc<Tensor>> = (2..ins.len()).map(|i| ops::input(ins, i, node).map(|t| Arc::new(t.clone()))).collect::<Result<_>>()?;
    let n = state.len();
    let k = body.outputs.len().saturating_sub(1 + n);
    let mut scans: Vec<Vec<Tensor>> = vec![Vec::new(); k];
    let mut tape = Tape::new(&state);
    let mut i = 0usize;
    while cond && trips.is_none_or(|m| i < m) {
        if i >= MAX_TRIPS {
            bail!("{} (Loop) ran more than {MAX_TRIPS} times; stopped", node.name);
        }
        let mut feeds = vec![Arc::new(Tensor::scalar(i as f32)), Arc::new(Tensor::scalar(cond as u8 as f32))];
        feeds.extend(state.iter().cloned());
        let out = run_graph(body, feeds, scope)?;
        cond = out[0].data.first().copied().unwrap_or(0.0) != 0.0;
        state = out[1..1 + n].to_vec();
        tape.push(&state);
        for (j, s) in out[1 + n..].iter().enumerate() {
            scans[j].push((**s).clone());
        }
        i += 1;
    }
    let mut outs: Vec<Tensor> = state.into_iter().map(unwrap).collect();
    for s in scans {
        outs.push(stack(&s, 0)?);
    }
    Ok((outs, tape.trace()))
}

fn scan(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<(Vec<Tensor>, Option<RnnTrace>)> {
    let body = node.graph("body").ok_or_else(|| Error::new(format!("{} (Scan) has no body", node.name)))?;
    if scope.opset < 9 {
        bail!("{} (Scan): the opset-8 form with a batch input is not supported", node.name);
    }
    let m = node.int("num_scan_inputs", 1).max(0) as usize;
    let all: Vec<&Tensor> = (0..ins.len()).map(|i| ops::input(ins, i, node)).collect::<Result<_>>()?;
    let n = all.len().saturating_sub(m);
    let in_axes = node.ints("scan_input_axes").unwrap_or_else(|| vec![0; m]);
    let in_dirs = node.ints("scan_input_directions").unwrap_or_else(|| vec![0; m]);
    let seqs: Vec<(&Tensor, usize, bool)> = (0..m).map(|j| {
        let t = all[n + j];
        Ok((t, ops::axis(in_axes.get(j).copied().unwrap_or(0), t.shape.len())?, in_dirs.get(j).copied().unwrap_or(0) == 1))
    }).collect::<Result<_>>()?;
    let steps = seqs.first().map_or(0, |(t, a, _)| t.shape[*a]);
    if seqs.iter().any(|(t, a, _)| t.shape[*a] != steps) {
        bail!("{} (Scan): the scanned inputs have different lengths", node.name);
    }
    let mut state: Vec<Arc<Tensor>> = all[..n].iter().map(|t| Arc::new((*t).clone())).collect();
    let k = body.outputs.len().saturating_sub(n);
    let mut outs: Vec<Vec<Tensor>> = vec![Vec::new(); k];
    let mut tape = Tape::new(&state);
    for i in 0..steps {
        let mut feeds = state.clone();
        for (t, a, rev) in &seqs {
            feeds.push(Arc::new(take(t, *a, if *rev { steps - 1 - i } else { i })));
        }
        let out = run_graph(body, feeds, scope)?;
        state = out[..n].to_vec();
        tape.push(&state);
        for (j, s) in out[n..].iter().enumerate() {
            outs[j].push((**s).clone());
        }
    }
    let out_axes = node.ints("scan_output_axes").unwrap_or_else(|| vec![0; k]);
    let out_dirs = node.ints("scan_output_directions").unwrap_or_else(|| vec![0; k]);
    let mut result: Vec<Tensor> = state.into_iter().map(unwrap).collect();
    for (j, mut parts) in outs.into_iter().enumerate() {
        if out_dirs.get(j).copied().unwrap_or(0) == 1 {
            parts.reverse();
        }
        let rank = parts.first().map_or(0, |p| p.shape.len()) + 1;
        result.push(stack(&parts, ops::axis(out_axes.get(j).copied().unwrap_or(0), rank)?)?);
    }
    Ok((result, tape.trace()))
}
