//! Distances and kernel sums in double precision, for the classic models that compare a row with
//! stored examples: nearest neighbours, kernel ridge, Gaussian processes, label propagation.
//!
//! `CDist` is ONNX Runtime's operator (`com.microsoft`) with more metrics. `KernelMachine` is
//! ModelDive's own: sums of thousands of large cancelling terms do not survive 32-bit steps.

use super::{ops, Node, Tensor};
use modeldive_core::{bail, Json, Result};

fn floats(j: Option<&Json>) -> Vec<f64> {
    j.and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_default()
}

fn num(j: &Json, key: &str, default: f64) -> f64 {
    j.get(key).and_then(Json::as_f64).unwrap_or(default)
}

/// [N, F] of a tensor; one axis is one row.
fn rows(t: &Tensor) -> (usize, usize) {
    match t.shape.len() {
        0 => (1, 1),
        1 => (1, t.shape[0]),
        _ => (t.shape[0], t.shape[1..].iter().product()),
    }
}

pub fn eval(node: &Node, ins: &[Option<&Tensor>]) -> Result<Option<Vec<Tensor>>> {
    match node.op.as_str() {
        "CDist" => cdist(node, ops::input(ins, 0, node)?, ops::input(ins, 1, node)?).map(|t| Some(vec![t])),
        "KernelMachine" => machine(node, ops::input(ins, 0, node)?).map(|t| Some(vec![t])),
        _ => Ok(None),
    }
}

fn cdist(node: &Node, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let ((n, f), (m, g)) = (rows(a), rows(b));
    if f != g {
        bail!("{}: rows of {f} values against examples of {g}", node.name);
    }
    let metric = node.str("metric").unwrap_or("euclidean").to_string();
    let p = node.float("p", 2.0) as f64;
    let mut out = Vec::with_capacity(n * m);
    for r in 0..n {
        let x = &a.data[r * f..(r + 1) * f];
        for s in 0..m {
            let y = &b.data[s * f..(s + 1) * f];
            let diff = x.iter().zip(y).map(|(&u, &v)| u as f64 - v as f64);
            out.push(match metric.as_str() {
                "euclidean" => diff.map(|d| d * d).sum::<f64>().sqrt(),
                "sqeuclidean" => diff.map(|d| d * d).sum::<f64>(),
                "manhattan" => diff.map(f64::abs).sum::<f64>(),
                "chebyshev" => diff.map(f64::abs).fold(0.0, f64::max),
                "minkowski" => diff.map(|d| d.abs().powf(p)).sum::<f64>().powf(1.0 / p),
                "cosine" => {
                    let dot = |u: &[f32], v: &[f32]| u.iter().zip(v).map(|(&i, &j)| i as f64 * j as f64).sum::<f64>();
                    let len = dot(x, x).sqrt() * dot(y, y).sqrt();
                    if len > 0.0 { (1.0 - dot(x, y) / len).max(0.0) } else { 1.0 }
                }
                other => bail!("{}: distance {other} is not supported", node.name),
            } as f32);
        }
    }
    Ok(Tensor::new(vec![n, m], out))
}

/// k(x, y) of a kernel written as a small tree. `same`: x is y itself, not an equal example.
fn kernel(k: &Json, x: &[f64], y: &[f64], same: bool, depth: usize) -> Result<f64> {
    if depth > 24 {
        bail!("kernels nested too deeply");
    }
    let sub = |key: &str| kernel(k.get(key).unwrap_or(&Json::Null), x, y, same, depth + 1);
    let dot = || x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let sq = || x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
    // Squared distance after dividing each column by its length scale (one, or one per column).
    let scaled = || {
        let l = floats(k.get("length"));
        let at = |j: usize| if l.len() == 1 { l[0] } else { l.get(j).copied().unwrap_or(1.0) };
        x.iter().zip(y).enumerate().map(|(j, (a, b))| ((a - b) / at(j)).powi(2)).sum::<f64>()
    };
    let g = num(k, "gamma", 1.0);
    Ok(match k.get("kind").and_then(Json::as_str).unwrap_or("") {
        "sum" => sub("a")? + sub("b")?,
        "product" => sub("a")? * sub("b")?,
        "power" => sub("a")?.powf(num(k, "exponent", 1.0)),
        "constant" => num(k, "value", 1.0),
        "white" => if same { num(k, "value", 0.0) } else { 0.0 },
        "gp_rbf" => (-0.5 * scaled()).exp(),
        "matern" => {
            let (d, nu) = (scaled().sqrt(), num(k, "nu", 1.5));
            if nu == 0.5 {
                (-d).exp()
            } else if nu == 1.5 {
                let t = d * 3f64.sqrt();
                (1.0 + t) * (-t).exp()
            } else if nu == 2.5 {
                let t = d * 5f64.sqrt();
                (1.0 + t + t * t / 3.0) * (-t).exp()
            } else {
                bail!("a Matern kernel with nu {nu} is not supported")
            }
        }
        "rational" => {
            let (a, l) = (num(k, "alpha", 1.0), num(k, "value", 1.0));
            (1.0 + sq() / (2.0 * a * l * l)).powf(-a)
        }
        "periodic" => {
            let s = (std::f64::consts::PI / num(k, "period", 1.0) * sq().sqrt()).sin() / num(k, "value", 1.0);
            (-2.0 * s * s).exp()
        }
        "dot" => num(k, "value", 1.0).powi(2) + dot(),
        "linear" => dot(),
        "poly" => (g * dot() + num(k, "coef0", 0.0)).powf(num(k, "degree", 3.0)),
        "sigmoid" => (g * dot() + num(k, "coef0", 0.0)).tanh(),
        "rbf" => (-g * sq()).exp(),
        "laplacian" => (-g * x.iter().zip(y).map(|(a, b)| (a - b).abs()).sum::<f64>()).exp(),
        "cosine" => {
            let len = x.iter().map(|v| v * v).sum::<f64>().sqrt() * y.iter().map(|v| v * v).sum::<f64>().sqrt();
            if len > 0.0 { dot() / len } else { 0.0 }
        }
        other => bail!("kernel {other} is not supported"),
    })
}

/// erf in double precision: its series near zero, a continued fraction for the tail.
fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a > 6.0 {
        return x.signum();
    }
    if a < 2.5 {
        let (mut term, mut sum) = (a, a);
        for n in 1..200 {
            term *= -a * a / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        return x.signum() * sum * 2.0 / std::f64::consts::PI.sqrt();
    }
    let f = (1..=120).rev().fold(a, |f, k| a + k as f64 / 2.0 / f);
    x.signum() * (1.0 - (-a * a).exp() / (f * std::f64::consts::PI.sqrt()))
}

/// sum over examples of k(x, example) * weight. With `cholesky`, a binary Gaussian process
/// classifier (Laplace): the probability of the second class.
fn machine(node: &Node, x: &Tensor) -> Result<Tensor> {
    let (n, f) = rows(x);
    let at = |key: &str| floats(node.attrs.get(key));
    let (examples, weights, bias) = (at("examples"), at("weights"), at("bias"));
    let m = examples.len() / f.max(1);
    let t = node.int("targets", 1).max(1) as usize;
    if m == 0 || m * f != examples.len() || weights.len() != m * t {
        bail!("{}: the stored examples do not match rows of {f} values", node.name);
    }
    let k = node.attrs.get("kernel").cloned().unwrap_or(Json::Null);
    let scale = at("scale");
    let normalize = node.int("normalize", 0) != 0;
    let (chol, root) = (at("cholesky"), at("root"));
    let laplace = !chol.is_empty();
    if laplace && (chol.len() != m * m || root.len() != m || t != 1) {
        bail!("{}: the stored matrix does not match {m} examples", node.name);
    }
    let mut out = Vec::with_capacity(n * t);
    let mut ks = vec![0f64; m];
    for r in 0..n {
        let row: Vec<f64> = x.data[r * f..(r + 1) * f].iter().map(|&v| v as f64).collect();
        let mut y = vec![0f64; t];
        for s in 0..m {
            ks[s] = kernel(&k, &row, &examples[s * f..(s + 1) * f], false, 0)?;
            for (c, y) in y.iter_mut().enumerate() {
                *y += ks[s] * weights[s * t + c];
            }
        }
        if laplace {
            // v = L \ (root * k), variance = k(x, x) - |v|^2, then the averaged sigmoid.
            let mut v = vec![0f64; m];
            for i in 0..m {
                let known: f64 = (0..i).map(|j| chol[i * m + j] * v[j]).sum();
                v[i] = (root[i] * ks[i] - known) / chol[i * m + i];
            }
            let var = kernel(&k, &row, &row, true, 0)? - v.iter().map(|v| v * v).sum::<f64>();
            const LAMBDAS: [f64; 5] = [0.41, 0.4, 0.37, 0.44, 0.39];
            const COEFS: [f64; 5] = [-1854.8214151, 3516.89893646, 221.29346712, 128.12323805, -2010.49422654];
            let alpha = 1.0 / (2.0 * var);
            let p: f64 = LAMBDAS.iter().zip(COEFS).map(|(l, c)| {
                let s = (std::f64::consts::PI / alpha).sqrt() * erf(l * y[0] * (alpha / (alpha + l * l)).sqrt()) / (2.0 * (var * 2.0 * std::f64::consts::PI).sqrt());
                c * s
            }).sum::<f64>() + 0.5 * COEFS.iter().sum::<f64>();
            y[0] = p;
        }
        if normalize {
            let total: f64 = y.iter().sum();
            y.iter_mut().for_each(|v| *v /= total);
        }
        out.extend(y.iter().enumerate().map(|(c, v)| (v * scale.get(c).copied().unwrap_or(1.0) + bias.get(c).copied().unwrap_or(0.0)) as f32));
    }
    Ok(Tensor::new(vec![n, t], out))
}

#[cfg(test)]
mod tests {
    use super::erf;

    #[test]
    fn erf_matches_reference_values() {
        for (x, want) in [(0.0, 0.0), (0.5, 0.520_499_877_813_046_5), (1.0, 0.842_700_792_949_714_9), (2.0, 0.995_322_265_018_952_7), (2.6, 0.999_763_965_583_470_6), (3.5, 0.999_999_256_901_627_7), (-1.0, -0.842_700_792_949_714_9)] {
            assert!((erf(x) - want).abs() < 1e-13, "erf({x}) = {}", erf(x));
        }
    }
}
