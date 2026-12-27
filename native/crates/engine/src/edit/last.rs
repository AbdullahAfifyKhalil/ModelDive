//! Teaching the last layer of any network from examples: everything before it stays as it is and
//! says what it sees, and the last matrix is moved from where it stands so that the answers fit
//! the examples. Works for every kind whose answer is one matrix times what was seen (classifiers
//! and predictors of numbers, of tables, pictures, sound or text), takes seconds, and comes out as
//! an ordinary change of two tensors.

use std::collections::HashMap;
use std::sync::Arc;

use modeldive_core::{bail, Result};

use crate::graph::{Flow, Network, Tensor};

/// What the last layer reads and should answer.
#[derive(Debug, Clone, Default)]
pub struct Lesson {
    /// Per example, what the layer reads.
    pub seen: Vec<Vec<f32>>,
    pub goal: Goal,
}

#[derive(Debug, Clone)]
pub enum Goal {
    /// The right answer among the outputs.
    Class(Vec<usize>),
    /// The right numbers, in the units the layer itself gives.
    Number(Vec<f32>),
}

impl Default for Goal {
    fn default() -> Goal {
        Goal::Class(Vec::new())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Way {
    pub steps: usize,
    pub rate: f32,
    /// How strongly it is held to where it was.
    pub hold: f32,
}

impl Default for Way {
    fn default() -> Way {
        Way { steps: 300, rate: 0.05, hold: 1e-3 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Taught {
    /// What to add to the matrix (outputs × inputs) and to the bias.
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    /// On examples it was not taught with: the share right (classes) or the mean distance (numbers).
    pub before: f32,
    pub after: f32,
    pub taught: usize,
    pub kept_back: usize,
    /// The loss as it was taught.
    pub loss: Vec<f32>,
}

/// Which examples are kept back to judge by: every fifth, after mixing them up and taking the
/// answers in turn, so that every answer is both taught and judged however the data is sorted.
fn held(l: &Lesson) -> Vec<bool> {
    let n = l.seen.len();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = crate::train::params::Rng(7);
    (1..n).rev().for_each(|i| order.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize));
    let mut back = vec![false; n];
    if let Goal::Class(c) = &l.goal {
        order.sort_by_key(|i| c[*i]);
        let many = |k: usize| c.iter().filter(|x| **x == k).count() > 1;
        order.iter().skip(4).step_by(5).filter(|i| many(c[**i])).for_each(|i| back[*i] = true);
    } else {
        order.iter().skip(4).step_by(5).for_each(|i| back[*i] = true);
    }
    if !back.iter().any(|b| *b) {
        back[order[n - 1]] = true;
    }
    back
}

/// `w`: outputs × inputs.
pub fn teach(l: &Lesson, w: &[f32], b: &[f32], way: Way, on: &mut dyn FnMut(usize, f32) -> bool) -> Result<Taught> {
    let n = l.seen.len();
    let ins = l.seen.first().map_or(0, Vec::len);
    if ins == 0 || w.is_empty() || !w.len().is_multiple_of(ins) || l.seen.iter().any(|s| s.len() != ins) {
        bail!("What the last layer reads does not fit its matrix");
    }
    let outs = w.len() / ins;
    if n < 10 {
        bail!("Give at least 10 examples ({n} were given)");
    }
    if let Goal::Class(c) = &l.goal {
        if let Some(k) = c.iter().find(|k| **k >= outs) {
            bail!("The model has {outs} answers; answer {} is not one of them", k + 1);
        }
    }
    let back = held(l);
    // Inputs of one size learn at one speed.
    let mean: Vec<f32> = (0..ins).map(|j| l.seen.iter().map(|s| s[j]).sum::<f32>() / n as f32).collect();
    let size: Vec<f32> = (0..ins).map(|j| (l.seen.iter().map(|s| (s[j] - mean[j]).powi(2)).sum::<f32>() / n as f32).sqrt().max(1e-3)).collect();
    // z = (x − mean) / size: w·x + b = (w·size)·z + (b + w·mean).
    let mut v: Vec<f32> = vec![0.0; outs * (ins + 1)];
    for o in 0..outs {
        for j in 0..ins {
            v[o * (ins + 1) + j] = w[o * ins + j] * size[j];
        }
        v[o * (ins + 1) + ins] = b.get(o).copied().unwrap_or(0.0) + (0..ins).map(|j| w[o * ins + j] * mean[j]).sum::<f32>();
    }
    let start = v.clone();
    let z: Vec<Vec<f32>> = l.seen.iter().map(|s| (0..ins).map(|j| (s[j] - mean[j]) / size[j]).chain([1.0]).collect()).collect();
    let out = |v: &[f32], z: &[f32]| -> Vec<f32> { v.chunks(ins + 1).map(|r| r.iter().zip(z).map(|(a, b)| a * b).sum()).collect() };
    // How far numbers spread, so that the rate means the same for grams and for tonnes.
    let unit = match &l.goal {
        Goal::Number(g) => {
            let m = g.iter().sum::<f32>() / g.len().max(1) as f32;
            (g.iter().map(|x| (x - m).powi(2)).sum::<f32>() / g.len().max(1) as f32).sqrt().max(1e-6)
        }
        Goal::Class(_) => 1.0,
    };
    let judge = |v: &[f32]| -> f32 {
        let kept: Vec<usize> = (0..n).filter(|i| back[*i]).collect();
        kept.iter()
            .map(|&i| {
                let y = out(v, &z[i]);
                match &l.goal {
                    Goal::Class(c) => f32::from(u8::from(crate::inspect::argmax(&y) as usize == c[i])),
                    Goal::Number(g) => (y[0] - g[i]).abs(),
                }
            })
            .sum::<f32>()
            / kept.len().max(1) as f32
    };
    let before = judge(&v);
    let taught = (0..n).filter(|i| !back[*i]).count();
    let (mut m1, mut m2) = (vec![0f32; v.len()], vec![0f32; v.len()]);
    let mut loss = Vec::new();
    for step in 0..way.steps {
        let mut g = vec![0f32; v.len()];
        let mut total = 0f32;
        for i in (0..n).filter(|i| !back[*i]) {
            let mut y = out(&v, &z[i]);
            match &l.goal {
                Goal::Class(c) => {
                    let top = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = y.iter().map(|a| (a - top).exp()).sum();
                    y.iter_mut().for_each(|a| *a = (*a - top).exp() / sum);
                    total -= y[c[i]].max(1e-12).ln();
                    y[c[i]] -= 1.0;
                }
                Goal::Number(t) => {
                    y[0] = (y[0] - t[i]) / unit;
                    total += y[0] * y[0] / 2.0;
                    y[1..].fill(0.0);
                }
            }
            for (r, d) in g.chunks_mut(ins + 1).zip(&y) {
                r.iter_mut().zip(&z[i]).for_each(|(a, x)| *a += d * x / taught as f32);
            }
        }
        for (k, a) in g.iter_mut().enumerate() {
            *a += way.hold * (v[k] - start[k]) / unit;
        }
        let t = (step + 1) as i32;
        for k in 0..v.len() {
            m1[k] = 0.9 * m1[k] + 0.1 * g[k];
            m2[k] = 0.999 * m2[k] + 0.001 * g[k] * g[k];
            v[k] -= way.rate * unit * (m1[k] / (1.0 - 0.9f32.powi(t))) / ((m2[k] / (1.0 - 0.999f32.powi(t))).sqrt() + 1e-8);
        }
        loss.push(total / taught as f32);
        if !on(step, total / taught as f32) {
            break;
        }
    }
    let after = judge(&v);
    let mut r = Taught { weight: vec![0.0; w.len()], bias: vec![0.0; outs], before, after, taught, kept_back: n - taught, loss };
    for o in 0..outs {
        let mut shift = 0.0;
        for j in 0..ins {
            let new = v[o * (ins + 1) + j] / size[j];
            shift += new * mean[j];
            r.weight[o * ins + j] = new - w[o * ins + j];
        }
        r.bias[o] = v[o * (ins + 1) + ins] - shift - b.get(o).copied().unwrap_or(0.0);
    }
    Ok(r)
}

/// The last matrix of a network that runs as a graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Last {
    pub weight: String,
    pub bias: Option<String>,
    /// The value it reads.
    pub reads: String,
    /// The value it gives (before any softmax).
    pub gives: String,
    /// The matrix is stored outputs × inputs (otherwise the other way round).
    pub outputs_first: bool,
    pub outs: usize,
}

pub fn find(net: &Network) -> Option<Last> {
    let held = |n: &str| net.weights.get(n);
    net.nodes.iter().rev().find_map(|n| {
        let w = n.inputs.get(1).and_then(|i| held(i)).filter(|w| w.shape.len() == 2)?;
        let turned = match n.op.as_str() {
            "Gemm" if n.attrs.get("transA").and_then(modeldive_core::Json::as_i64).unwrap_or(0) == 0 => n.attrs.get("transB").and_then(modeldive_core::Json::as_i64) == Some(1),
            "MatMul" => false,
            _ => return None,
        };
        let outs = if turned { w.shape[0] } else { w.shape[1] };
        let gives = n.outputs.first()?.clone();
        // A bias stands in the layer itself or is added right after it.
        let (bias, gives) = match n.inputs.get(2).filter(|b| held(b).is_some_and(|b| b.data.len() == outs)) {
            Some(b) => (Some(b.clone()), gives),
            None => net.nodes.iter().filter(|a| a.op == "Add" && a.inputs.contains(&gives)).find_map(|a| {
                let b = a.inputs.iter().find(|i| held(i).is_some_and(|b| b.data.len() == outs))?;
                Some((Some(b.clone()), a.outputs.first()?.clone()))
            }).unwrap_or((None, gives.clone())),
        };
        Some(Last { weight: n.inputs[1].clone(), bias, reads: n.inputs[0].clone(), gives, outputs_first: turned, outs })
    })
}

/// What the last layer reads and gives for one input.
pub fn look(net: &Network, last: &Last, feeds: Vec<(String, Tensor)>) -> Result<(Vec<f32>, Vec<f32>, HashMap<String, Arc<Tensor>>)> {
    let mut seen = feeds.iter().find(|f| f.0 == last.reads).map(|f| f.1.data.clone()).unwrap_or_default();
    let mut gave = Vec::new();
    let outs = net.run(feeds, &mut |s| {
        if s.node.outputs.first() == Some(&last.reads) {
            seen = s.output.data.clone();
        }
        if s.node.outputs.first() == Some(&last.gives) {
            gave = s.output.data.clone();
        }
        Flow::Continue
    })?;
    Ok((seen, gave, outs))
}

/// A matrix the way it is stored, from outputs × inputs, or back (the same turn both ways).
pub fn turn(w: &[f32], rows: usize) -> Vec<f32> {
    let cols = w.len() / rows.max(1);
    (0..cols).flat_map(|c| (0..rows).map(move |r| w[r * cols + c])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_last_layer_learns_what_the_examples_say() {
        let seen: Vec<Vec<f32>> = (0..200).map(|i| vec![((i * 37) % 101) as f32 / 50.0 - 1.0, ((i * 53) % 97) as f32 * 3.0]).collect();
        let class: Vec<usize> = seen.iter().map(|s| usize::from(s[0] > 0.1)).collect();
        let l = Lesson { seen: seen.clone(), goal: Goal::Class(class) };
        // It begins by saying the opposite.
        let t = teach(&l, &[3.0, 0.0, -3.0, 0.0], &[0.0, 0.0], Way::default(), &mut |_, _| true).unwrap();
        assert!(t.before < 0.2 && t.after > 0.95, "{} {}", t.before, t.after);
        let l = Lesson { goal: Goal::Number(seen.iter().map(|s| 500.0 * s[0] + 2.0 * s[1] + 70.0).collect()), seen };
        let t = teach(&l, &[0.0, 0.0], &[0.0], Way::default(), &mut |_, _| true).unwrap();
        assert!(t.after < 0.1 * t.before && (t.weight[0] - 500.0).abs() < 60.0, "{t:?}");
        assert_eq!(turn(&turn(&[1., 2., 3., 4., 5., 6.], 2), 3), [1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn every_answer_is_taught_and_judged_however_the_data_is_sorted() {
        for (classes, each) in [(5, 6), (10, 5), (3, 20)] {
            for sorted in [true, false] {
                let c: Vec<usize> = (0..classes * each).map(|i| if sorted { i / each } else { i % classes }).collect();
                let back = held(&Lesson { seen: vec![vec![0.0]; c.len()], goal: Goal::Class(c.clone()) });
                for k in 0..classes {
                    let kept = c.iter().zip(&back).filter(|(x, b)| **x == k && **b).count();
                    assert!(kept >= 1 && kept < each, "{classes} {sorted}: answer {k} kept {kept}");
                }
            }
        }
    }
}
