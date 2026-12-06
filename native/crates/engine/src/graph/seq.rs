//! ONNX sequences (SequenceConstruct … ConcatFromSequence, SequenceMap), string tensors (Equal,
//! StringNormalizer, LabelEncoder, CategoryMapper, Cast to and from text) and the com.microsoft
//! fused Attention. Sequences and strings ride in `Tensor::items`.

use std::sync::Arc;

use super::{control, ops, run_graph, Node, Scope, Tensor};
use modeldive_core::{bail, Error, Result};

pub fn eval(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Option<Vec<Tensor>>> {
    let at = |i: usize| ops::input(ins, i, node);
    let seq = |i: usize| -> Result<&[Tensor]> { at(i)?.as_sequence().ok_or_else(|| Error::new(format!("{} ({}): input {i} is not a sequence", node.name, node.op))) };
    let strings_in = ins.iter().flatten().any(|t| t.as_strings().is_some());
    let one = |t: Tensor| Ok(Some(vec![t]));
    match node.op.as_str() {
        "SequenceEmpty" => one(Tensor::sequence(Vec::new())),
        "SequenceConstruct" => one(Tensor::sequence(ins.iter().flatten().map(|t| (*t).clone()).collect())),
        "SequenceLength" => one(Tensor::scalar(seq(0)?.len() as f32)),
        "SequenceAt" => {
            let s = seq(0)?;
            let i = position(at(1)?, s.len(), false, node)?;
            one(s[i].clone())
        }
        "SequenceInsert" => {
            let mut s = seq(0)?.to_vec();
            let i = match ins.get(2).copied().flatten() {
                Some(p) => position(p, s.len(), true, node)?,
                None => s.len(),
            };
            s.insert(i, at(1)?.clone());
            one(Tensor::sequence(s))
        }
        "SequenceErase" => {
            let mut s = seq(0)?.to_vec();
            if s.is_empty() {
                bail!("{}: SequenceErase on an empty sequence", node.name);
            }
            let i = match ins.get(1).copied().flatten() {
                Some(p) => position(p, s.len(), false, node)?,
                None => s.len() - 1,
            };
            s.remove(i);
            one(Tensor::sequence(s))
        }
        "SplitToSequence" => one(split_to_sequence(node, at(0)?, ins.get(1).copied().flatten())?),
        "ConcatFromSequence" => {
            let s = seq(0)?;
            let Some(first) = s.first() else { bail!("{}: ConcatFromSequence of an empty sequence", node.name) };
            let new_axis = node.int("new_axis", 0) == 1;
            let ax = ops::axis(node.int("axis", 0), first.shape.len() + new_axis as usize)?;
            if new_axis {
                one(control::stack(s, ax)?)
            } else {
                one(ops::concat(&s.iter().collect::<Vec<_>>(), ax)?)
            }
        }
        "SequenceMap" => Ok(Some(sequence_map(node, ins, scope)?)),
        "Equal" if strings_in => {
            let (a, b) = (strings(at(0)?, node)?, strings(at(1)?, node)?);
            let (big, n) = if a.len() >= b.len() { (at(0)?, a.len()) } else { (at(1)?, b.len()) };
            if a.len() != n && a.len() != 1 || b.len() != n && b.len() != 1 {
                bail!("{}: string Equal broadcasts only equal shapes or a single string", node.name);
            }
            let data = (0..n).map(|i| (a[i.min(a.len() - 1)] == b[i.min(b.len() - 1)]) as u8 as f32).collect();
            one(Tensor::new(big.shape.clone(), data))
        }
        "StringNormalizer" => one(normalize(node, at(0)?)?),
        "LabelEncoder" => one(label_encoder(node, at(0)?)?),
        "CategoryMapper" => one(category_mapper(node, at(0)?)?),
        "Cast" | "CastLike" if strings_in || to_of(node, ins) == Some(8) => {
            let x = at(0)?;
            let to = to_of(node, ins).unwrap_or(1);
            match (x.as_strings(), to) {
                (Some(_), 8) => one(x.clone()),
                (Some(s), _) => {
                    let v = s.iter().map(|t| parse_number(t)).collect();
                    one(ops::cast(&Tensor::new(x.shape.clone(), v), to))
                }
                (None, _) => one(Tensor::strings(x.shape.clone(), x.data.iter().map(|v| format_number(*v)).collect())),
            }
        }
        "Identity" if strings_in || at(0)?.as_sequence().is_some() => one(at(0)?.clone()),
        "Attention" if ins.get(1).copied().flatten().is_some_and(|w| w.shape.len() == 2) => one(ms_attention(node, ins)?),
        _ => Ok(None),
    }
}

/// The target type of a Cast (attribute `to`) or CastLike (the second input's kind).
fn to_of(node: &Node, ins: &[Option<&Tensor>]) -> Option<i64> {
    if node.op == "Cast" {
        return Some(node.int("to", 1));
    }
    ins.get(1).copied().flatten().map(|t| if t.as_strings().is_some() { 8 } else { 1 })
}

fn strings<'a>(t: &'a Tensor, node: &Node) -> Result<&'a [String]> {
    t.as_strings().ok_or_else(|| Error::new(format!("{} ({}): expected a string tensor", node.name, node.op)))
}

/// A position input (scalar, may be negative) checked against a sequence of `len`; `end_ok`
/// allows `len` itself (inserting at the end).
fn position(p: &Tensor, len: usize, end_ok: bool, node: &Node) -> Result<usize> {
    let raw = p.data.first().copied().unwrap_or(0.0) as i64;
    let i = if raw < 0 { raw + len as i64 } else { raw };
    let limit = len as i64 + end_ok as i64;
    if i < 0 || i >= limit {
        bail!("{}: position {raw} is outside a sequence of {len}", node.name);
    }
    Ok(i as usize)
}

fn split_to_sequence(node: &Node, x: &Tensor, split: Option<&Tensor>) -> Result<Tensor> {
    let ax = ops::axis(node.int("axis", 0), x.shape.len())?;
    let n = x.shape[ax];
    let (sizes, squeeze) = match split {
        None => (vec![1; n], node.int("keepdims", 1) == 0),
        Some(s) if s.shape.is_empty() => {
            let k = (s.data.first().copied().unwrap_or(1.0) as usize).max(1);
            ((0..n).step_by(k).map(|o| k.min(n - o)).collect(), false)
        }
        Some(s) => (s.ints().into_iter().map(|v| v.max(0) as usize).collect(), false),
    };
    if sizes.iter().sum::<usize>() != n {
        bail!("{}: split sizes {sizes:?} do not add up to {n}", node.name);
    }
    let parts = ops::split(x, ax, &sizes)?;
    let parts = if squeeze { parts.into_iter().map(|mut p| {
        p.shape.remove(ax);
        p
    }).collect() } else { parts };
    Ok(Tensor::sequence(parts))
}

/// Run the body once per sequence element: sequence inputs give their i-th element, tensor
/// inputs are passed whole; each output is a sequence.
fn sequence_map(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Vec<Tensor>> {
    let g = node.graph("body").ok_or_else(|| Error::new(format!("{}: SequenceMap without a body", node.name)))?;
    let n = ops::input(ins, 0, node)?.as_sequence().map(<[Tensor]>::len).ok_or_else(|| Error::new(format!("{}: SequenceMap needs a sequence", node.name)))?;
    let mut outs: Vec<Vec<Tensor>> = vec![Vec::with_capacity(n); g.outputs.len()];
    for i in 0..n {
        let feeds = ins
            .iter()
            .map(|t| {
                let t = t.ok_or_else(|| Error::new(format!("{}: SequenceMap input missing", node.name)))?;
                Ok(Arc::new(match t.as_sequence() {
                    Some(s) => s.get(i).cloned().ok_or_else(|| Error::new(format!("{}: SequenceMap sequences differ in length", node.name)))?,
                    None => t.clone(),
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        for (k, o) in run_graph(g, feeds, scope)?.into_iter().enumerate() {
            outs[k].push((*o).clone());
        }
    }
    Ok(outs.into_iter().map(Tensor::sequence).collect())
}

fn normalize(node: &Node, x: &Tensor) -> Result<Tensor> {
    let s = strings(x, node)?;
    let case = node.str("case_change_action").unwrap_or("NONE");
    let sensitive = node.int("is_case_sensitive", 0) == 1;
    let stop = node.strs("stopwords").unwrap_or_default();
    let is_stop = |w: &str| stop.iter().any(|t| if sensitive { t == w } else { t.to_lowercase() == w.to_lowercase() });
    let kept: Vec<String> = s
        .iter()
        .filter(|w| !is_stop(w))
        .map(|w| match case {
            "LOWER" => w.to_lowercase(),
            "UPPER" => w.to_uppercase(),
            _ => w.clone(),
        })
        .collect();
    // [C] or [1, C]; when every word was a stopword, a single empty string.
    let two_d = x.shape.len() == 2;
    let kept = if kept.is_empty() { vec![String::new()] } else { kept };
    let shape = if two_d { vec![1, kept.len()] } else { vec![kept.len()] };
    Ok(Tensor::strings(shape, kept))
}

fn label_encoder(node: &Node, x: &Tensor) -> Result<Tensor> {
    let keys_s = node.strs("keys_strings");
    let keys_n: Option<Vec<f32>> = node.ints("keys_int64s").map(|v| v.into_iter().map(|k| k as f32).collect()).or_else(|| node.floats("keys_floats"));
    let vals_s = node.strs("values_strings");
    let vals_n: Option<Vec<f32>> = node.ints("values_int64s").map(|v| v.into_iter().map(|k| k as f32).collect()).or_else(|| node.floats("values_floats"));
    // Index of each input element in the keys.
    let idx: Vec<Option<usize>> = match (x.as_strings(), &keys_s, &keys_n) {
        (Some(s), Some(k), _) => s.iter().map(|w| k.iter().position(|kk| kk == w)).collect(),
        (None, _, Some(k)) => x.data.iter().map(|v| k.iter().position(|kk| kk == v || (kk.is_nan() && v.is_nan()))).collect(),
        _ => bail!("{}: LabelEncoder keys do not match the input type", node.name),
    };
    match (vals_s, vals_n) {
        (Some(v), _) => {
            let d = node.str("default_string").unwrap_or("_Unused").to_string();
            Ok(Tensor::strings(x.shape.clone(), idx.iter().map(|i| i.and_then(|i| v.get(i).cloned()).unwrap_or_else(|| d.clone())).collect()))
        }
        (None, Some(v)) => {
            let d = if node.ints("values_int64s").is_some() { node.int("default_int64", -1) as f32 } else { node.float("default_float", -0.0) };
            Ok(Tensor::new(x.shape.clone(), idx.iter().map(|i| i.and_then(|i| v.get(i).copied()).unwrap_or(d)).collect()))
        }
        _ => bail!("{}: LabelEncoder has no values", node.name),
    }
}

fn category_mapper(node: &Node, x: &Tensor) -> Result<Tensor> {
    let cats_s = node.strs("cats_strings").unwrap_or_default();
    let cats_i = node.ints("cats_int64s").unwrap_or_default();
    match x.as_strings() {
        Some(s) => {
            let d = node.int("default_int64", -1);
            Ok(Tensor::new(x.shape.clone(), s.iter().map(|w| cats_s.iter().position(|c| c == w).and_then(|i| cats_i.get(i).copied()).unwrap_or(d) as f32).collect()))
        }
        None => {
            let d = node.str("default_string").unwrap_or("_Unused").to_string();
            Ok(Tensor::strings(x.shape.clone(), x.data.iter().map(|&v| cats_i.iter().position(|&c| c as f32 == v).and_then(|i| cats_s.get(i).cloned()).unwrap_or_else(|| d.clone())).collect()))
        }
    }
}

fn parse_number(s: &str) -> f32 {
    match s.trim().to_ascii_lowercase().as_str() {
        "nan" => f32::NAN,
        "inf" | "+inf" | "infinity" => f32::INFINITY,
        "-inf" | "-infinity" => f32::NEG_INFINITY,
        t => t.parse().unwrap_or(0.0),
    }
}

fn format_number(v: f32) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// com.microsoft Attention: input [B, S, D], weights [D, 3H] (or the `qkv_hidden_sizes` split),
/// bias [3H], optional mask_index ([B, S] of 1 keep / 0 mask, or [B] right-padding lengths).
/// Past/present states and relative position bias are not supported.
fn ms_attention(node: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor> {
    let x = ops::input(ins, 0, node)?;
    let w = ops::input(ins, 1, node)?;
    if x.shape.len() != 3 {
        bail!("{}: Attention wants a [batch, sequence, hidden] input", node.name);
    }
    if ins.iter().skip(4).any(Option::is_some) {
        bail!("{}: Attention with past state or extra bias inputs is not supported", node.name);
    }
    let (b, s, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let heads = node.int("num_heads", 1).max(1) as usize;
    let total = w.shape[1];
    let sizes: Vec<usize> = node.ints("qkv_hidden_sizes").map(|v| v.into_iter().map(|k| k.max(0) as usize).collect()).unwrap_or_else(|| vec![total / 3; 3]);
    if sizes.len() != 3 || sizes.iter().sum::<usize>() != total || w.shape[0] != d || sizes[0] != sizes[1] || !sizes[0].is_multiple_of(heads) || !sizes[2].is_multiple_of(heads) {
        bail!("{}: Attention weights {:?} do not split into q, k, v for {heads} heads", node.name, w.shape);
    }
    let mut qkv = ops::matmul(x, w)?;
    if let Some(bias) = ins.get(2).copied().flatten() {
        qkv = ops::binary(&qkv, bias, |a, c| a + c)?;
    }
    let (hq, hv) = (sizes[0] / heads, sizes[2] / heads);
    let scale = match node.float("scale", 0.0) {
        s if s != 0.0 => s,
        _ => 1.0 / (hq as f32).sqrt(),
    };
    let causal = node.int("unidirectional", 0) == 1;
    let mask = ins.get(3).copied().flatten();
    let keep = |bi: usize, j: usize| -> bool {
        match mask {
            Some(m) if m.shape.len() == 2 => m.data.get(bi * s + j).is_none_or(|&v| v != 0.0),
            Some(m) if m.shape.len() == 1 && m.shape[0] == b => (j as f32) < m.data[bi],
            _ => true,
        }
    };
    let out_w = sizes[2];
    let mut out = vec![0f32; b * s * out_w];
    let row = |bi: usize, t: usize| &qkv.data[(bi * s + t) * total..(bi * s + t + 1) * total];
    let mut p = vec![0f32; s];
    for bi in 0..b {
        for h in 0..heads {
            for i in 0..s {
                let q = &row(bi, i)[h * hq..(h + 1) * hq];
                let mut top = f32::NEG_INFINITY;
                for (j, pj) in p.iter_mut().enumerate() {
                    let k = &row(bi, j)[sizes[0] + h * hq..sizes[0] + (h + 1) * hq];
                    *pj = q.iter().zip(k).map(|(a, c)| a * c).sum::<f32>() * scale;
                    // Masked keys get onnxruntime's large negative bias rather than −∞.
                    if (causal && j > i) || !keep(bi, j) {
                        *pj -= 10000.0;
                    }
                    top = top.max(*pj);
                }
                let mut sum = 0.0;
                for pj in p.iter_mut() {
                    *pj = (*pj - top).exp();
                    sum += *pj;
                }
                let o = &mut out[(bi * s + i) * out_w + h * hv..(bi * s + i) * out_w + (h + 1) * hv];
                for (j, pj) in p.iter().enumerate() {
                    let v = &row(bi, j)[2 * sizes[0] + h * hv..2 * sizes[0] + (h + 1) * hv];
                    for (oo, vv) in o.iter_mut().zip(v) {
                        *oo += pj / sum * vv;
                    }
                }
            }
        }
    }
    Ok(Tensor::new(vec![b, s, out_w], out))
}
