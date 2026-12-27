//! A change made while a network runs (`inner::Turn`), written as changes of its weights that do the
//! same: the direction taken out of a layer's matrix and bias, or added to the bias.

use std::sync::Arc;

use modeldive_core::edited::Change;
use modeldive_core::{bail, Result};

use crate::graph::{Network, Node};
use crate::inner::Turn;

/// The changes of the weights that turn what node `at` hands on in this way.
pub fn network(net: &Network, at: usize, t: &Turn) -> Result<Vec<(String, Change)>> {
    let Some(n) = net.nodes.get(at) else { bail!("The network has no such layer") };
    let (d, name) = (t.dir.len(), |i: usize| n.inputs.get(i).filter(|x| net.weights.contains_key(*x)).cloned());
    let long = t.dir.iter().map(|x| x * x).sum::<f32>().sqrt();
    if t.keep_norm || long < 1e-12 {
        bail!("This change cannot be written into the weights of {}", n.name);
    }
    let unit: Vec<f32> = t.dir.iter().map(|x| x / long).collect();
    let Some(w) = name(1) else { bail!("{} has no weights of its own in the file", n.name) };
    let shape = net.weights[&w].shape.clone();
    let mut out = Vec::new();
    // out · (I − s·u·uᵀ): from the side of the matrix the outputs are on.
    let columns = |out: &mut Vec<(String, Change)>| {
        let m = &net.weights[&w].data;
        let b: Vec<f32> = m.chunks(d).map(|r| r.iter().zip(&unit).map(|(a, u)| a * u).sum()).collect();
        out.push((w.clone(), Change::Low { a: Arc::new(unit.clone()), b: Arc::new(b), r: 1, scale: -t.remove }));
    };
    let rows = |out: &mut Vec<(String, Change)>| out.push((w.clone(), Change::Along { dir: Arc::new(unit.clone()), scale: 1.0 - t.remove }));
    let bias = match n.op.as_str() {
        "Conv" if shape.first() == Some(&d) => {
            if t.remove != 0.0 {
                if n.int("group", 1) > 1 {
                    bail!("{} works in separate groups of channels, so a direction across them cannot be written into it", n.name);
                }
                rows(&mut out);
            }
            name(2)
        }
        "Gemm" if shape.len() == 2 => {
            let turned = n.int("transB", 0) != 0;
            if shape[usize::from(!turned)] != d || n.float("beta", 1.0) != 1.0 {
                bail!("This change cannot be written into the weights of {}", n.name);
            }
            if t.remove != 0.0 {
                if turned { rows(&mut out) } else { columns(&mut out) }
            }
            name(2)
        }
        "MatMul" if shape.len() == 2 && shape[1] == d => {
            if t.remove != 0.0 {
                columns(&mut out);
            }
            // The bias is a step of its own, after what was turned.
            let Some(o) = n.outputs.first() else { bail!("{} gives nothing", n.name) };
            let next: Vec<&Node> = net.nodes.iter().filter(|x| x.inputs.contains(o)).collect();
            let after = match next[..] {
                [x] if x.op == "Add" => x.inputs.iter().find(|i| *i != o && net.weights.get(*i).is_some_and(|b| b.data.len() == d)).cloned(),
                _ => None,
            };
            if t.push != 0.0 {
                let Some(b) = after else { bail!("{} has no bias to add this to", n.name) };
                out.push((b, Change::Add(Arc::new(t.dir.iter().map(|x| x * t.push).collect()))));
            }
            return Ok(out);
        }
        _ => bail!("A layer of the kind {} cannot hold this change in its weights", n.op),
    };
    match bias {
        Some(b) => {
            let old = &net.weights[&b].data;
            if old.len() != d {
                bail!("{} has a bias of another size", n.name);
            }
            let on: f32 = old.iter().zip(&unit).map(|(a, u)| a * u).sum();
            out.push((b, Change::Add(Arc::new(unit.iter().zip(&t.dir).map(|(u, x)| x * t.push - t.remove * on * u).collect()))));
        }
        None if t.push != 0.0 => bail!("{} has no bias to add this to", n.name),
        None => {}
    }
    Ok(out)
}
