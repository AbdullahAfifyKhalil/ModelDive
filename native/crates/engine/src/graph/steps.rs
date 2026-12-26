//! A prediction at every time step of a recurrent network.
//!
//! When the network already outputs one row per step (a tagger), those rows are used. Otherwise
//! the nodes after the last recurrent layer (the head) are run again once per step, with the
//! layer's outputs cut to that step: the sequence output `Y` truncated after step t (so a head
//! reading `Y[-1]` reads step t) and the final state `Y_h` replaced by step t's state. Each row
//! then says what the network would answer had the sequence ended at step t.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{control, run_nodes, Flow, Network, Tensor};
use modeldive_core::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepHow {
    /// The network's own output has a row per step.
    Own,
    /// The head was applied to each step's state (the graph itself reads only the last step).
    HeadEachStep,
    /// The whole network was run again on each prefix of the input (bidirectional layers, whose
    /// backward direction must restart from the prefix's end), so step t is exactly what the
    /// network answers for the sequence cut after t.
    Prefix,
    /// As `Prefix`, for a network frozen to its input length (an exported transformer): each
    /// prefix keeps the full length, the steps after it replaced by the padding token.
    PaddedPrefix,
}

/// At most this many prefix runs; longer sequences are sampled (`PerStep::every`).
pub const MAX_PREFIX_RUNS: usize = 96;

#[derive(Debug, Clone)]
pub struct PerStep {
    /// steps × classes: the raw output for each step.
    pub rows: Vec<Vec<f32>>,
    pub how: StepHow,
    /// The recurrent node the steps belong to.
    pub node: usize,
    /// 1 when every step was computed; k when only every k-th step (and the last) was, the steps
    /// between showing the computed step before them.
    pub every: usize,
}

impl Network {
    /// Run once keeping every value, then work out a prediction per step of the last recurrent layer.
    pub fn per_step(&self, feeds: Vec<(String, Tensor)>) -> Result<Option<PerStep>> {
        let Some(r) = self.nodes.iter().rposition(|n| matches!(n.op.as_str(), "LSTM" | "GRU" | "RNN")) else { return self.per_step_feedforward(feeds) };
        let feeds_kept = feeds.clone();
        let mut values: HashMap<String, Arc<Tensor>> = feeds.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        let all: Vec<String> = self.nodes.iter().flat_map(|n| n.outputs.clone()).collect();
        let keep: Vec<&str> = all.iter().map(String::as_str).collect();
        run_nodes(&self.nodes, &mut values, &self.weights, &self.dtypes, None, self.opset, &keep, None)?;
        let rnn = &self.nodes[r];
        let Some(y) = rnn.outputs.first().and_then(|n| values.get(n)).cloned() else { return Ok(None) };
        // Y: [T, dirs, 1, H] (layout 0) or [1, T, dirs, H] (layout 1).
        let layout1 = rnn.int("layout", 0) == 1;
        let t_axis = if layout1 { 1 } else { 0 };
        let steps = y.shape[t_axis];
        let Some(out_name) = self.outputs.first().map(|o| o.name.clone()) else { return Ok(None) };
        let Some(out) = values.get(&out_name).cloned() else { return Ok(None) };
        // A tagger: an output dimension runs over the steps.
        if let Some(ax) = out.shape.iter().position(|&d| d == steps).filter(|_| steps > 1 && out.numel() > steps) {
            let rows = (0..steps).map(|t| control::take(&out, ax, t).data).collect();
            return Ok(Some(PerStep { rows, how: StepHow::Own, node: r, every: 1 }));
        }
        // The head: nodes after the recurrent layer that depend on it.
        let mut tainted: HashSet<&str> = rnn.outputs.iter().map(String::as_str).collect();
        let mut head = Vec::new();
        for n in &self.nodes[r + 1..] {
            if n.inputs.iter().chain(&n.captures).any(|x| tainted.contains(x.as_str())) {
                tainted.extend(n.outputs.iter().map(String::as_str));
                head.push(n.clone());
            }
        }
        if !tainted.contains(out_name.as_str()) {
            return Ok(None);
        }
        let bidirectional = self.nodes.iter().any(|n| matches!(n.op.as_str(), "LSTM" | "GRU" | "RNN") && n.str("direction") == Some("bidirectional"));
        if bidirectional {
            let at = feeds_kept.iter().enumerate().find_map(|(i, (_, t))| t.shape.iter().position(|&d| d == steps).map(|a| (i, a)));
            if let Some(p) = at.map(|at| self.prefix_steps(&feeds_kept, at, steps, &out_name, &out, r)).transpose()?.flatten() {
                return Ok(Some(p));
            }
        }
        let mut rows = Vec::with_capacity(steps);
        for t in 0..steps {
            let mut v = values.clone();
            for n in &head {
                for o in &n.outputs {
                    v.remove(o);
                }
            }
            // Y up to step t; the state at step t for every direction.
            let cut = super::ops::slice(&y, &[0], &[t as i64 + 1], Some(vec![t_axis as i64]), None)?;
            let at = control::take(&y, t_axis, t);
            v.insert(rnn.outputs[0].clone(), Arc::new(cut));
            if let Some(h) = rnn.outputs.get(1).filter(|n| !n.is_empty()) {
                let shape = values.get(h).map(|x| x.shape.clone()).unwrap_or_default();
                if shape.iter().product::<usize>() == at.numel() {
                    v.insert(h.clone(), Arc::new(Tensor::new(shape, at.data.clone())));
                }
            }
            let keep = [out_name.as_str()];
            run_nodes(&head, &mut v, &self.weights, &self.dtypes, None, self.opset, &keep, Some(&mut |_| Flow::Continue))?;
            match v.get(&out_name) {
                Some(o) => rows.push(o.data.clone()),
                None => return Ok(None),
            }
        }
        Ok(Some(PerStep { rows, how: StepHow::HeadEachStep, node: r, every: 1 }))
    }

    /// A sequence network without recurrent layers (a TCN, a 1-D CNN, a sequence transformer):
    /// the input's last axis is time ([N, C, T] or [N, T]). When the output keeps a time axis of
    /// the same length, that is the per-step answer (`Own`); otherwise each prefix is run.
    /// `node` is the last node (there is no recurrent layer to point at).
    fn per_step_feedforward(&self, feeds: Vec<(String, Tensor)>) -> Result<Option<PerStep>> {
        let Some(fi) = feeds.iter().position(|(_, t)| (2..=3).contains(&t.shape.len()) && t.shape.last().is_some_and(|&d| d > 1)) else { return Ok(None) };
        let ax = feeds[fi].1.shape.len() - 1;
        let steps = feeds[fi].1.shape[ax];
        let Some(out_name) = self.outputs.first().map(|o| o.name.clone()) else { return Ok(None) };
        let mut values: HashMap<String, Arc<Tensor>> = feeds.iter().cloned().map(|(k, v)| (k, Arc::new(v))).collect();
        let keep = [out_name.as_str()];
        run_nodes(&self.nodes, &mut values, &self.weights, &self.dtypes, None, self.opset, &keep, Some(&mut |_| Flow::Continue))?;
        let Some(out) = values.get(&out_name).cloned() else { return Ok(None) };
        let node = self.nodes.len().saturating_sub(1);
        if let Some(oax) = out.shape.iter().rposition(|&d| d == steps).filter(|_| out.numel() > steps) {
            let rows = (0..steps).map(|t| control::take(&out, oax, t).data).collect();
            return Ok(Some(PerStep { rows, how: StepHow::Own, node, every: 1 }));
        }
        self.prefix_steps(&feeds, (fi, ax), steps, &out_name, &out, node)
    }

    /// Run the whole network on each prefix of the input sequence. The input's time axis is the
    /// one whose length equals the recurrent layer's step count. None when no feed has such an
    /// axis or a prefix cannot run (shapes fixed to the full length) or answers in another shape.
    fn prefix_steps(&self, feeds: &[(String, Tensor)], (fi, ax): (usize, usize), steps: usize, out_name: &str, full: &Tensor, node: usize) -> Result<Option<PerStep>> {
        match self.prefix_runs(feeds, (fi, ax), steps, out_name, full, None)? {
            Some(rows) => Ok(Some(PerStep { rows, how: StepHow::Prefix, node, every: steps.div_ceil(MAX_PREFIX_RUNS).max(1) })),
            None => {
                let pad = self.pad_value();
                Ok(self.prefix_runs(feeds, (fi, ax), steps, out_name, full, Some(pad))?.map(|rows| PerStep { rows, how: StepHow::PaddedPrefix, node, every: steps.div_ceil(MAX_PREFIX_RUNS).max(1) }))
            }
        }
    }

    /// The value that fills a padded prefix: the vocabulary's padding (or space) token, else 0.
    pub(crate) fn pad_value(&self) -> f32 {
        ["<pad>", "[PAD]", "<space>", " "].iter().find_map(|p| self.vocab.iter().position(|v| v == p)).unwrap_or(0) as f32
    }

    /// One output row per prefix; None when a prefix cannot run or answers in another shape.
    fn prefix_runs(&self, feeds: &[(String, Tensor)], (fi, ax): (usize, usize), steps: usize, out_name: &str, full: &Tensor, pad: Option<f32>) -> Result<Option<Vec<Vec<f32>>>> {
        let every = steps.div_ceil(MAX_PREFIX_RUNS).max(1);
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(steps);
        let keep = [out_name];
        for t in 0..steps {
            if t % every != 0 && t + 1 != steps {
                let last = rows.last().cloned().unwrap_or_default();
                rows.push(last);
                continue;
            }
            let mut values: HashMap<String, Arc<Tensor>> = HashMap::new();
            for (i, (k, v)) in feeds.iter().enumerate() {
                let v = match (i == fi, pad) {
                    (false, _) => v.clone(),
                    (true, None) => super::ops::slice(v, &[0], &[t as i64 + 1], Some(vec![ax as i64]), None)?,
                    (true, Some(p)) => padded(v, ax, t + 1, p),
                };
                values.insert(k.clone(), Arc::new(v));
            }
            if run_nodes(&self.nodes, &mut values, &self.weights, &self.dtypes, None, self.opset, &keep, Some(&mut |_| Flow::Continue)).is_err() {
                return Ok(None);
            }
            match values.get(out_name) {
                Some(o) if o.numel() == full.numel() => rows.push(o.data.clone()),
                _ => return Ok(None),
            }
        }
        Ok(Some(rows))
    }
}

/// `t` with every position at or after `keep` along `axis` set to `pad`.
fn padded(t: &Tensor, axis: usize, keep: usize, pad: f32) -> Tensor {
    let inner: usize = t.shape[axis + 1..].iter().product();
    let len = t.shape[axis];
    let mut out = t.clone();
    for (i, v) in out.data.iter_mut().enumerate() {
        if (i / inner.max(1)) % len.max(1) >= keep {
            *v = pad;
        }
    }
    out
}

/// Which input steps each time position of a layer depends on, found by running the network once
/// per input step with that step nudged (exact for any wiring: padding, chomped causal
/// convolutions, residual adds).
#[derive(Debug, Clone)]
pub struct Reach {
    /// (node index, for each output position the first and last input step it reads).
    pub layers: Vec<(usize, Vec<Option<(usize, usize)>>)>,
    pub steps: usize,
}

impl Network {
    /// For nets fed [N, C, T] or [N, T] (time on the last axis): the reach of every 1-D
    /// convolution's output positions. At most `MAX_PREFIX_RUNS` input steps are nudged (every
    /// k-th otherwise, so reaches are then rounded to that grid).
    pub fn reach(&self, feeds: &[(String, Tensor)]) -> Result<Option<Reach>> {
        let Some(fi) = feeds.iter().position(|(_, t)| (2..=3).contains(&t.shape.len()) && t.shape.last().is_some_and(|&d| d > 1)) else { return Ok(None) };
        let x = &feeds[fi].1;
        let steps = *x.shape.last().unwrap();
        let convs: Vec<usize> = self.nodes.iter().enumerate().filter(|(_, n)| n.op == "Conv").map(|(i, _)| i).collect();
        if convs.is_empty() {
            return Ok(None);
        }
        let outs: Vec<String> = convs.iter().map(|&i| self.nodes[i].outputs[0].clone()).collect();
        let keep: Vec<&str> = outs.iter().map(String::as_str).collect();
        let run = |feeds: &[(String, Tensor)]| -> Result<Vec<Arc<Tensor>>> {
            let mut values: HashMap<String, Arc<Tensor>> = feeds.iter().cloned().map(|(k, v)| (k, Arc::new(v))).collect();
            run_nodes(&self.nodes, &mut values, &self.weights, &self.dtypes, None, self.opset, &keep, Some(&mut |_| Flow::Continue))?;
            Ok(outs.iter().map(|o| values.get(o).cloned().unwrap_or_default()).collect())
        };
        let base = run(feeds)?;
        let mut layers: Vec<(usize, Vec<Option<(usize, usize)>>)> = convs.iter().zip(&base).map(|(&i, t)| (i, vec![None; *t.shape.last().unwrap_or(&0)])).collect();
        let every = steps.div_ceil(MAX_PREFIX_RUNS).max(1);
        let mut nudged = feeds.to_vec();
        for j in (0..steps).step_by(every) {
            let mut t = x.clone();
            let rows = t.data.len() / steps;
            for r in 0..rows {
                t.data[r * steps + j] += 1.0;
            }
            nudged[fi].1 = t;
            let got = run(&nudged)?;
            for (l, (b, g)) in base.iter().zip(&got).enumerate() {
                let len = *b.shape.last().unwrap_or(&0);
                if len == 0 || b.data.len() != g.data.len() {
                    continue;
                }
                let rows = b.data.len() / len;
                for p in 0..len {
                    if (0..rows).any(|r| (b.data[r * len + p] - g.data[r * len + p]).abs() > 1e-7) {
                        let e = &mut layers[l].1[p];
                        *e = Some(match *e {
                            Some((lo, hi)) => (lo.min(j), hi.max(j + every - 1).min(steps - 1)),
                            None => (j, (j + every - 1).min(steps - 1)),
                        });
                    }
                }
            }
        }
        Ok(Some(Reach { layers, steps }))
    }
}
