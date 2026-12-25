//! Any network the graph runner can run: one card per layer, worked out from the tensors the run
//! recorded and the weights of the file. A card's arithmetic is compared with the recorded output
//! while it is built; one that does not reproduce it (an unusual attribute, a value not kept) is
//! shown without the working, and says so.

use std::collections::HashMap;
use std::sync::Arc;

use modeldive_engine::graph::{Cell, Network, Node, RnnTrace, Tensor};

use super::build::{dot, largest, softmax_ex, top, with_bias, Row};
use super::ex::{self, at, var};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

/// What a run left: every value it recorded by name, and the recurrent layers' traces by node.
pub struct Run {
    pub net: Arc<Network>,
    pub values: HashMap<String, Arc<Tensor>>,
    pub traces: HashMap<usize, Arc<RnnTrace>>,
    /// The time step shown for recurrent layers (None: the last).
    pub step: Option<usize>,
    /// Which window of layers, when there are many.
    pub part: usize,
}

/// Cards on one track; a longer network is cut into parts.
pub const PART: usize = 40;

const PLUMBING: [&str; 17] = ["Constant", "ConstantOfShape", "Shape", "Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Cast", "Dropout", "Transpose", "Concat", "Slice", "Split", "Expand", "Range", "Size"];
/// Of those, the ones that keep every value in its place.
const SAME: [&str; 7] = ["Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Cast", "Dropout"];

macro_rules! f1 {
    ($f:expr) => {{
        fn a(x: f64) -> f64 {
            let f: fn(f64) -> f64 = $f;
            f(x)
        }
        fn b(x: &[f64]) -> f64 {
            a(x[0])
        }
        (a as fn(f64) -> f64, b as fn(&[f64]) -> f64)
    }};
}

type Fun = (&'static str, (fn(f64) -> f64, fn(&[f64]) -> f64));

/// The elementwise functions with no settings of their own.
fn unary(op: &str) -> Option<Fun> {
    Some(match op {
        "Relu" => ("\\operatorname{ReLU}", f1!(|x| x.max(0.0))),
        "Sigmoid" => ("\\sigma", f1!(|x| 1.0 / (1.0 + (-x).exp()))),
        "Tanh" => ("\\tanh", f1!(f64::tanh)),
        "Gelu" => ("\\operatorname{GELU}", f1!(|x| modeldive_engine::ops::Activation::Gelu.apply(x as f32) as f64)),
        "HardSwish" => ("\\operatorname{HardSwish}", f1!(|x| x * (x / 6.0 + 0.5).clamp(0.0, 1.0))),
        "Mish" => ("\\operatorname{Mish}", f1!(|x| x * x.exp().ln_1p().tanh())),
        "Swish" => ("\\operatorname{SiLU}", f1!(|x| x / (1.0 + (-x).exp()))),
        "Softplus" => ("\\operatorname{softplus}", f1!(|x| x.exp().ln_1p())),
        "Softsign" => ("\\operatorname{softsign}", f1!(|x| x / (1.0 + x.abs()))),
        "Sqrt" => ("\\operatorname{sqrt}", f1!(f64::sqrt)),
        "Exp" => ("\\exp", f1!(f64::exp)),
        "Log" => ("\\ln", f1!(f64::ln)),
        "Abs" => ("\\operatorname{abs}", f1!(f64::abs)),
        "Neg" => ("-", f1!(|x| -x)),
        "Erf" => ("\\operatorname{erf}", f1!(|x| modeldive_engine::ops::erf(x as f32) as f64)),
        "Sin" => ("\\sin", f1!(f64::sin)),
        "Tan" => ("\\tan", f1!(f64::tan)),
        "Atan" => ("\\arctan", f1!(f64::atan)),
        "Floor" => ("\\operatorname{floor}", f1!(f64::floor)),
        "Ceil" => ("\\operatorname{ceil}", f1!(f64::ceil)),
        "Round" => ("\\operatorname{round}", f1!(f64::round_ties_even)),
        "Sign" => ("\\operatorname{sign}", f1!(|x| if x == 0.0 { 0.0 } else { x.signum() })),
        "Reciprocal" => ("\\operatorname{inverse}", f1!(|x| 1.0 / x)),
        "HardSigmoid" => ("\\operatorname{HardSigmoid}", f1!(|x| (0.2 * x + 0.5).clamp(0.0, 1.0))),
        "Selu" => ("\\operatorname{SELU}", f1!(|x| 1.0507009873554805 * if x > 0.0 { x } else { 1.6732632423543772 * x.exp_m1() })),
        "Not" => ("\\operatorname{not}", f1!(|x| (x == 0.0) as u8 as f64)),
        "Cos" => ("\\cos", f1!(f64::cos)),
        _ => return None,
    })
}

pub(super) fn strides(s: &[usize]) -> Vec<usize> {
    let mut v = vec![1; s.len()];
    for i in (0..s.len().saturating_sub(1)).rev() {
        v[i] = v[i + 1] * s[i + 1];
    }
    v
}

/// Element `i` of a result of shape `out`, seen in a broadcast input of shape `own`.
pub(super) fn cast(own: &[usize], out: &[usize], i: usize) -> usize {
    let (so, sw) = (strides(out), strides(own));
    let lead = out.len().saturating_sub(own.len());
    (0..own.len()).map(|d| if own[d] == 1 { 0 } else { (i / so[d + lead]) % out[d + lead].max(1) * sw[d] }).sum()
}

pub(super) fn place(shape: &[usize], i: usize) -> String {
    let s = strides(shape);
    // The batch of one says nothing.
    let from = (shape.len() > 1 && shape[0] == 1) as usize;
    (from..shape.len()).map(|d| (i / s[d] % shape[d].max(1)).to_string()).collect::<Vec<_>>().join(",")
}

/// (weight, input) elements behind output `i` of a convolution or its transpose.
#[derive(Clone)]
struct Taps {
    x: [usize; 3],
    w: Vec<usize>,
    out: Vec<usize>,
    s: [usize; 2],
    d: [usize; 2],
    p: [usize; 2],
    groups: usize,
    flip: bool,
}

impl Taps {
    fn new(n: &Node, x: &[usize], w: &[usize], out: &[usize]) -> Option<Taps> {
        if !(x.len() == 3 || x.len() == 4) || w.len() != x.len() || out.len() != x.len() {
            return None;
        }
        let one = x.len() == 3;
        let two = |v: Option<Vec<i64>>, d: usize| match v {
            Some(v) if one && !v.is_empty() => [d.min(1), v[0].max(0) as usize],
            Some(v) if v.len() >= 2 => [v[0].max(0) as usize, v[1].max(0) as usize],
            _ => [d; 2],
        };
        let (h, wd) = if one { (1, x[2]) } else { (x[2], x[3]) };
        let mut w = w.to_vec();
        let mut o = out.to_vec();
        if one {
            w.insert(2, 1);
            o.insert(2, 1);
        }
        let (s, d) = (two(n.ints("strides"), 1), two(n.ints("dilations"), 1));
        let mut p = two(n.ints("pads"), 0);
        let auto = n.str("auto_pad").unwrap_or("NOTSET");
        if auto.starts_with("SAME") {
            for (a, len) in [(0, h), (1, wd)] {
                let total = ((len.div_ceil(s[a])).saturating_sub(1) * s[a] + d[a] * (w[2 + a] - 1) + 1).saturating_sub(len);
                p[a] = if auto == "SAME_UPPER" { total / 2 } else { total - total / 2 };
            }
        }
        Some(Taps { x: [x[1], h, wd], w, out: o, s, d, p, groups: n.int("group", 1).max(1) as usize, flip: n.op == "ConvTranspose" })
    }
    /// (channel, row, column) of output `i`.
    fn at(&self, i: usize) -> (usize, usize, usize) {
        let (h, w) = (self.out[2], self.out[3]);
        (i / (h * w) % self.out[1], i / w % h, i % w)
    }
    fn of(&self, i: usize) -> Vec<(usize, usize)> {
        let (c, oy, ox) = self.at(i);
        let [cx, h, w] = self.x;
        let (kh, kw) = (self.w[2], self.w[3]);
        let mut v = Vec::new();
        if self.flip {
            if self.groups != 1 {
                return v;
            }
            for ci in 0..cx {
                for ky in 0..kh {
                    for kx in 0..kw {
                        let (y, x) = ((oy + self.p[0]).checked_sub(ky * self.d[0]), (ox + self.p[1]).checked_sub(kx * self.d[1]));
                        let (Some(y), Some(x)) = (y, x) else { continue };
                        if y % self.s[0] == 0 && x % self.s[1] == 0 && y / self.s[0] < h && x / self.s[1] < w {
                            v.push((((ci * self.w[1] + c) * kh + ky) * kw + kx, (ci * h + y / self.s[0]) * w + x / self.s[1]));
                        }
                    }
                }
            }
            return v;
        }
        let (cg, mg) = (cx / self.groups, self.w[0] / self.groups);
        let g = c / mg.max(1);
        for ci in 0..cg {
            for ky in 0..kh {
                for kx in 0..kw {
                    let (y, x) = ((oy * self.s[0] + ky * self.d[0]).checked_sub(self.p[0]), (ox * self.s[1] + kx * self.d[1]).checked_sub(self.p[1]));
                    let (Some(y), Some(x)) = (y, x) else { continue };
                    if y < h && x < w {
                        v.push((((c * cg + ci) * kh + ky) * kw + kx, ((g * cg + ci) * h + y) * w + x));
                    }
                }
            }
        }
        v
    }
}

/// Settings that hold for one node while its card is made.
pub(super) struct Card<'a> {
    pub(super) run: &'a Run,
    /// Tensor → (stage id, its values as they are there).
    pub(super) made: &'a HashMap<String, String>,
    pub(super) id: String,
    pub(super) group: String,
    pub(super) n: &'a Node,
    pub(super) y: Arc<Tensor>,
    pub(super) ys: Row,
}

impl Card<'_> {
    pub(super) fn get(&self, k: usize) -> Option<Arc<Tensor>> {
        let name = self.n.inputs.get(k).filter(|s| !s.is_empty())?;
        self.run.values.get(name).or_else(|| self.run.net.weights.get(name)).cloned()
    }
    fn from(&self, k: usize) -> Option<&String> {
        self.n.inputs.get(k).and_then(|i| self.made.get(i))
    }
    /// Input `k` in full.
    pub(super) fn whole(&self, k: usize, t: &Tensor, tex: &str) -> Vals {
        let label = if self.n.inputs.get(k).is_some_and(|i| self.run.net.weights.contains_key(i)) { tr("learned numbers of the file") } else { tr("what comes in") };
        let v = Vals::new(tex, label, t.data.clone()).whole(t.shape.clone());
        match self.from(k) {
            Some(id) => v.from(id, 0),
            None => v,
        }
    }
    /// The elements of input `k` that result i reads, as `f(i)` lists them.
    pub(super) fn parts(&self, k: usize, t: &Arc<Tensor>, tex: &str, label: String, f: impl Fn(usize) -> Vec<usize> + Send + Sync + Clone + 'static) -> Vals {
        let (d, g) = (t.clone(), f.clone());
        let n = f(largest(&self.ys)).len();
        let v = Vals::picked(tex, label, n, move |i| f(i).iter().map(|&j| d.data.get(j).copied().unwrap_or(f32::NAN)).collect()).whole(t.shape.clone());
        match self.from(k) {
            Some(id) => v.linked(id, move |i, j| g(i).get(j).copied().unwrap_or(0)),
            None => v,
        }
    }
    pub(super) fn stage(&self, title: String, plain: String, formula: &str, idea: &'static str, out: String) -> Stage {
        let shape = self.y.shape.clone();
        let mut v = Vals::new("y", out, self.ys.clone()).whole(shape.clone());
        if self.ys.len() <= 256 {
            v = v.names(if shape.iter().product::<usize>() == *shape.last().unwrap_or(&0) && self.run.net.labels.len() == self.ys.len() { self.run.net.labels.clone() } else { (0..self.ys.len()).map(|i| place(&shape, i)).collect() });
        }
        Stage::new(&self.id, &self.group, title, plain, formula, idea).output(v).focus(largest(&self.ys))
    }

    fn conv(&self) -> Option<Stage> {
        let (x, w) = (self.get(0)?, self.get(1)?);
        let t = Taps::new(self.n, &x.shape, &w.shape, &self.y.shape)?;
        let bias = self.get(2);
        let f = largest(&self.ys);
        let hits = t.of(f);
        if hits.is_empty() {
            return None;
        }
        // The input channel that says most about this result, as a picture with the window on it.
        let [_, h, wd] = t.x;
        let plane = h * wd;
        let mut by = HashMap::new();
        for &(a, b) in &hits {
            *by.entry(b / plane).or_insert(0f32) += w.data.get(a)? * x.data.get(b)?;
        }
        let ch = by.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map_or(0, |v| *v.0);
        let rows: Vec<usize> = hits.iter().map(|p| p.1 / wd % h).collect();
        let cols: Vec<usize> = hits.iter().map(|p| p.1 % wd).collect();
        let (y0, y1, x0, x1) = (*rows.iter().min()?, *rows.iter().max()?, *cols.iter().min()?, *cols.iter().max()?);
        let data: Row = Arc::new(x.data.get(ch * plane..(ch + 1) * plane)?.to_vec());
        let motion = if h == 1 { Motion::Slide { seq: data, window: x1 - x0 + 1, step: t.s[1], at: x0 } } else { Motion::Heat { rows: h, cols: wd, data, boxed: Some((y0, x0, y1 - y0 + 1, x1 - x0 + 1)) } };
        let flip = t.flip;
        let (t1, t2, t3) = (t.clone(), t.clone(), t);
        let (x2, w2) = (x.clone(), w.clone());
        let formula = if flip { "y_{c,p} = \\sum_{c',q} W_{c',c,\\,p - s q}\\, x_{c',q} + b_c" } else { "y_{c,p} = \\sum_{c',k} W_{c,c',k}\\, x_{c',\\,s p + k} + b_c" };
        let (title, plain) = if flip { (tr("Paint a larger map"), tr("Every input value stamps the filter's pattern onto a larger map; where stamps overlap, they add up.")) } else { (tr("Slide a small filter"), tr("A small grid of weights moves over the input. At each place it multiplies number by number and adds up: a high result means the pattern is there.")) };
        let planes = self.y.shape[2..].iter().product::<usize>().max(1);
        let chans = self.y.shape[1];
        Some(
            self.stage(title, plain, formula, "convolution", trf("{} maps of what the filters found", &[&self.y.shape[1]]))
                .motion(motion)
                .input(self.parts(1, &w, "W", tr("the filter of this result"), move |i| t1.of(i).iter().map(|p| p.0).collect()))
                .input(self.parts(0, &x, "x", tr("the part of the input under the filter"), move |i| t2.of(i).iter().map(|p| p.1).collect()))
                .calc(move |i, k| {
                    let v = t3.of(i);
                    let a: Vec<f32> = v.iter().map(|p| w2.data.get(p.0).copied().unwrap_or(f32::NAN)).collect();
                    let b: Vec<f32> = v.iter().map(|p| x2.data.get(p.1).copied().unwrap_or(f32::NAN)).collect();
                    Some(with_bias(dot("W", "x", &a, &b, k), bias.as_ref().and_then(|b| b.data.get(i / planes % chans).copied())))
                }),
        )
    }

    fn pool(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let global = self.n.op.starts_with("Global");
        let max = self.n.op.contains("Max");
        let r = x.shape.len();
        if !(r == 3 || r == 4) {
            return None;
        }
        let ch = x.shape[1];
        let plane: usize = x.shape[2..].iter().product();
        let taps = if global {
            None
        } else {
            let k = self.n.ints("kernel_shape")?;
            // One channel at a time: a filter with one input channel per group.
            let mut w = vec![ch, 1];
            w.extend(k.iter().map(|&v| v.max(1) as usize));
            let mut t = Taps::new(self.n, &x.shape, &w, &self.y.shape)?;
            t.groups = ch;
            Some(t)
        };
        let reads = move |i: usize| -> Vec<usize> {
            match &taps {
                Some(t) => t.of(i).iter().map(|p| p.1).collect(),
                None => (i * plane..(i + 1) * plane).collect(),
            }
        };
        let size = self.n.ints("kernel_shape").map_or(plane, |k| k.iter().map(|v| *v as usize).product());
        // Whether padding counts in the average is a setting; the recorded value decides.
        let f = largest(&self.ys);
        let sum: f32 = reads(f).iter().map(|&j| x.data[j]).sum();
        let count_all = reads(f).len() != size && (sum / size as f32 - self.ys[f]).abs() < (sum / reads(f).len() as f32 - self.ys[f]).abs();
        let (r2, x2) = (reads.clone(), x.clone());
        let (title, plain, formula) = match (max, global) {
            (true, _) => (tr("Keep the strongest"), tr("Of each small window only the largest value stays. The map gets smaller, and a pattern may move a little without being lost."), "y_{c,p} = \\max_{k} x_{c,\\,s p + k}"),
            (_, true) => (tr("One number per map"), tr("Each map is averaged into one number: how much of this pattern is in the whole input."), "y_c = \\frac{1}{n} \\sum_p x_{c,p}"),
            _ => (tr("Average each window"), tr("Each small window is replaced by its average, so the map gets smaller and smoother."), "y_{c,p} = \\frac{1}{n} \\sum_k x_{c,\\,s p + k}"),
        };
        Some(
            self.stage(title, plain, formula, if max { "convolution" } else { "mean-variance" }, tr("the smaller maps"))
                .input(self.parts(0, &x, "x", tr("the values in the window"), reads))
                .calc(move |i, k| {
                    let v = r2(i);
                    if max {
                        let mut o: Vec<usize> = (0..v.len()).collect();
                        o.sort_by(|&a, &b| x2.data[v[b]].total_cmp(&x2.data[v[a]]));
                        o.truncate(k.max(2));
                        return Some(ex::max(o.iter().map(|&j| at(format!("x_{{{j}}}"), x2.data[v[j]], 0, j)).collect()));
                    }
                    let n = if count_all { size } else { v.len() };
                    Some(ex::div(ex::sum_top(v.iter().enumerate().map(|(j, &p)| (j, x2.data[p] as f64)).collect(), k, |j| at(format!("x_{{{j}}}"), x2.data[v[j]], 0, j)), var("n", n as f64)))
                }),
        )
    }

    /// Gemm and MatMul: Σ_j a_j b_j over a row of one and a column of the other.
    fn product(&self) -> Option<Stage> {
        let (a, b) = (self.get(0)?, self.get(1)?);
        if a.shape.len() < 2 || b.shape.len() < 2 {
            return None;
        }
        let gemm = self.n.op == "Gemm";
        let (ta, tb) = (gemm && self.n.int("transA", 0) == 1, gemm && self.n.int("transB", 0) == 1);
        let (ra, rb) = (a.shape.len(), b.shape.len());
        let (ah, aw) = (a.shape[ra - 2], a.shape[ra - 1]);
        let (bh, bw) = (b.shape[rb - 2], b.shape[rb - 1]);
        let n = if ta { ah } else { aw };
        let cols = if tb { bh } else { bw };
        let out = self.y.shape.clone();
        if (if tb { bw } else { bh }) != n || out.last() != Some(&cols) {
            return None;
        }
        let rows = out[out.len() - 2];
        let batch: Vec<usize> = out[..out.len() - 2].to_vec();
        let (ba, bb) = (a.shape[..ra - 2].to_vec(), b.shape[..rb - 2].to_vec());
        let (bt1, bt2) = (batch.clone(), batch);
        let ia = move |i: usize| -> Vec<usize> {
            let (r, m) = (i / cols % rows, i / (cols * rows));
            let base = cast(&ba, &bt1, m) * ah * aw;
            (0..n).map(|j| base + if ta { j * aw + r } else { r * aw + j }).collect()
        };
        let ib = move |i: usize| -> Vec<usize> {
            let (c, m) = (i % cols, i / (cols * rows));
            let base = cast(&bb, &bt2, m) * bh * bw;
            (0..n).map(|j| base + if tb { c * bw + j } else { j * bw + c }).collect()
        };
        let learned = self.n.inputs.get(1).is_some_and(|w| self.run.net.weights.contains_key(w)) || self.n.inputs.first().is_some_and(|w| self.run.net.weights.contains_key(w));
        let c = if gemm { self.get(2) } else { None };
        let (alpha, beta) = (if gemm { self.n.float("alpha", 1.0) } else { 1.0 }, self.n.float("beta", 1.0));
        let (a2, b2, i1, i2) = (a.clone(), b.clone(), ia.clone(), ib.clone());
        let (title, plain) = if learned { (tr("Weigh and add up"), tr("Each result listens to every input: it multiplies each one by a weight of its own and adds up.")) } else { (tr("Compare two sets of numbers"), tr("Rows of one table meet columns of the other. Matching numbers are multiplied and added: a big result means the two are alike.")) };
        let formula = if c.is_some() { "y_i = \\sum_j x_j\\, W_{j,i} + b_i" } else if learned { "y_i = \\sum_j x_j\\, W_{j,i}" } else { "y_{r,i} = \\sum_j x_{r,j}\\, W_{j,i}" };
        Some(
            self.stage(title, plain, formula, if learned { "dot-product" } else { "matrix-multiply" }, tr("one sum per output"))
                .input(self.parts(0, &a, "x", tr("a row of what comes in"), ia))
                .input(self.parts(1, &b, "W", if learned { tr("the weights of this output") } else { tr("a column of the other table") }, ib))
                .calc(move |i, k| {
                    let row: Vec<f32> = i1(i).iter().map(|&j| a2.data.get(j).copied().unwrap_or(f32::NAN)).collect();
                    let col: Vec<f32> = i2(i).iter().map(|&j| b2.data.get(j).copied().unwrap_or(f32::NAN)).collect();
                    let mut e = dot("x", "W", &row, &col, k);
                    if alpha != 1.0 {
                        e = ex::mul(vec![var("\\alpha", alpha), e]);
                    }
                    Some(match &c {
                        Some(c) if alpha == 1.0 => with_bias(e, c.data.get(cast(&c.shape, &out, i)).map(|v| v * beta)),
                        Some(c) => ex::add(vec![e, var("b", c.data.get(cast(&c.shape, &out, i))? * beta)]),
                        None => e,
                    })
                }),
        )
    }

    fn unary(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let xs = Arc::new(x.data.clone());
        let (tex, (curve, f)) = unary(&self.n.op)?;
        let word = tex.trim_start_matches("\\operatorname").trim_start_matches('\\').replace(['{', '}'], "");
        let act = matches!(self.n.op.as_str(), "Relu" | "Sigmoid" | "Tanh" | "Gelu" | "HardSwish" | "Mish" | "Swish" | "Softplus" | "Softsign");
        let (title, plain) = match self.n.op.as_str() {
            "Relu" => (tr("Drop what is below zero"), tr("Negative values become 0, the rest pass unchanged. Without a bend like this, many layers would be no better than one.")),
            "Sigmoid" => (tr("Squeeze between 0 and 1"), tr("Large values go close to 1, very negative ones close to 0, so the result can be read as a share.")),
            "Tanh" => (tr("Squash on a curve"), tr("Values are squeezed between −1 and 1; small ones hardly change.")),
            _ if act => (tr("Bend the values on a curve"), tr("Large values stay, negative ones are flattened. Without a bend like this, many layers would be no better than one.")),
            _ => (trf("Apply {} to every value", &[&word]), tr("The same small function is applied to every number on its own.")),
        };
        Some(self.stage(title, plain, &format!("y_i = {tex}(x_i)"), if act { "activation" } else { "functions-graphs" }, tr("the values after the curve")).motion(Motion::Curve(curve, word)).input(self.whole(0, &x, "x")).calc(move |i, _| Some(ex::fun(tex, f, vec![at(format!("x_{{{i}}}"), *xs.get(i)?, 0, i)]))))
    }

    /// Activations with a setting: a slope below zero, or limits.
    fn bent(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let xs = Arc::new(x.data.clone());
        let s = |t, p, f: &str| self.stage(t, p, f, "activation", tr("the values after the curve")).motion(Motion::Merge(xs.clone(), self.ys.clone())).input(self.whole(0, &x, "x"));
        let x2 = xs.clone();
        Some(match self.n.op.as_str() {
            "LeakyRelu" => {
                let a = self.n.float("alpha", 0.01);
                s(tr("Shrink what is below zero"), tr("Positive values pass; negative ones are kept, but made much smaller."), "y_i = x_i \\text{ if } x_i > 0, \\text{ else } \\alpha x_i").calc(move |i, _| {
                    let v = at(format!("x_{{{i}}}"), *x2.get(i)?, 0, i);
                    Some(if x2[i] < 0.0 { ex::mul(vec![var("\\alpha", a), v]) } else { v })
                })
            }
            "Clip" => {
                let g = |k: usize, name: &str, d: f32| self.get(k).and_then(|t| t.data.first().copied()).or_else(|| self.n.attrs.get(name).and_then(|v| v.as_f64()).map(|v| v as f32)).unwrap_or(d);
                let (lo, hi) = (g(1, "min", f32::MIN), g(2, "max", f32::MAX));
                s(tr("Keep it within limits"), tr("Values below the lower limit or above the upper limit are set to that limit."), "y_i = \\min(\\max(x_i, a), b)").calc(move |i, _| {
                    let mut e = at(format!("x_{{{i}}}"), *x2.get(i)?, 0, i);
                    if lo > f32::MIN {
                        e = ex::max(vec![e, var("a", lo)]);
                    }
                    if hi < f32::MAX {
                        e = ex::min(vec![e, var("b", hi)]);
                    }
                    Some(e)
                })
            }
            "Elu" => {
                let a = self.n.float("alpha", 1.0);
                s(tr("Bend the values on a curve"), tr("Positive values pass; negative ones level off smoothly."), "y_i = x_i \\text{ if } x_i > 0, \\text{ else } \\alpha (e^{x_i} - 1)").calc(move |i, _| {
                    let v = at(format!("x_{{{i}}}"), *x2.get(i)?, 0, i);
                    Some(if x2[i] < 0.0 { ex::mul(vec![var("\\alpha", a), ex::sub(ex::exp(v), ex::n(1.0))]) } else { v })
                })
            }
            _ => return None,
        })
    }

    fn binary(&self) -> Option<Stage> {
        let (a, b) = (self.get(0)?, self.get(1)?);
        if self.n.inputs.len() > 2 || a.data.is_empty() || b.data.is_empty() {
            return None;
        }
        let op = self.n.op.clone();
        let (sign, title, plain) = match op.as_str() {
            "Add" | "Sum" => ("+", tr("Add them"), tr("The two lists are added place by place. A shortcut like this lets a layer correct its input instead of replacing it.")),
            "Sub" => ("-", tr("Take the difference"), tr("The second list is taken from the first, place by place.")),
            "Mul" => ("\\cdot", tr("Scale one by the other"), tr("The two lists are multiplied place by place: one acts as a volume control for the other.")),
            "Div" => ("/", tr("Divide one by the other"), tr("The first list is divided by the second, place by place.")),
            _ => return None,
        };
        let out = self.y.shape.clone();
        let (sa, sb, o1, o2) = (a.shape.clone(), b.shape.clone(), out.clone(), out.clone());
        let (a2, b2) = (a.clone(), b.clone());
        let motion = if a.data.len() == b.data.len() { Motion::Merge(Arc::new(a.data.clone()), Arc::new(b.data.clone())) } else { Motion::Bars { before: Arc::new(a.data.clone()), after: self.ys.clone(), names: Vec::new(), hot: None } };
        let side = |k: usize, t: &Arc<Tensor>, tex: &str, o: Vec<usize>| if t.data.len() == self.ys.len() { self.whole(k, t, tex) } else {
            let s = t.shape.clone();
            self.parts(k, t, tex, tr("the value used here"), move |i| vec![cast(&s, &o, i)])
        };
        let (fa, fb) = (a.data.len() == self.ys.len(), b.data.len() == self.ys.len());
        Some(self.stage(title, plain, &if sign == "/" { "y_i = \\frac{a_i}{b_i}".to_string() } else { format!("y_i = a_i {sign} b_i") }, "vectors", tr("the two together")).motion(motion).input(side(0, &a, "a", o1)).input(side(1, &b, "b", o2)).calc(move |i, _| {
            let u = at(format!("a_{{{i}}}"), *a2.data.get(cast(&sa, &out, i))?, 0, if fa { i } else { 0 });
            let v = at(format!("b_{{{i}}}"), *b2.data.get(cast(&sb, &out, i))?, 1, if fb { i } else { 0 });
            Some(match op.as_str() {
                "Sub" => ex::sub(u, v),
                "Mul" => ex::mul(vec![u, v]),
                "Div" => ex::div(u, v),
                _ => ex::add(vec![u, v]),
            })
        }))
    }

    fn softmax(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let r = x.shape.len();
        let old = self.run.net.opset < 13;
        let ax = self.n.int("axis", if old { 1 } else { -1 });
        let ax = if ax < 0 { (ax + r as i64) as usize } else { ax as usize };
        let (dim, inner) = if old { (x.shape.get(ax..)?.iter().product::<usize>(), 1) } else { (*x.shape.get(ax)?, x.shape[ax + 1..].iter().product::<usize>()) };
        let line = move |i: usize| -> Vec<usize> {
            let (o, k) = (i / (dim * inner), i % inner);
            (0..dim).map(|j| (o * dim + j) * inner + k).collect()
        };
        let log = self.n.op == "LogSoftmax";
        let f = top(&self.ys);
        let pick = |v: &[f32]| Arc::new(line(f).iter().map(|&j| v[j]).collect::<Vec<f32>>());
        let labels = &self.run.net.labels;
        let names = if labels.len() == dim { labels.clone() } else { Vec::new() };
        let x2 = x.clone();
        let mut input = self.parts(0, &x, "z", tr("the scores"), line);
        input.names = names.clone();
        Some(
            self.stage(tr("Turn scores into percentages"), tr("Softmax makes every score positive and makes them add up to 100%. The largest score gets the largest share."), if log { "y_i = \\ln \\frac{e^{z_i}}{\\sum_j e^{z_j}}" } else { "y_i = \\frac{e^{z_i}}{\\sum_j e^{z_j}} = \\frac{e^{z_i - m}}{\\sum_j e^{z_j - m}}, \\quad m = \\max_j z_j" }, "softmax", tr("shares that add up to 100%"))
                .focus(f)
                .motion(Motion::Bars { before: pick(&x.data), after: pick(&self.ys), names, hot: None })
                .input(input)
                .calc(move |i, k| {
                    let v: Vec<f32> = line(i).iter().map(|&j| x2.data.get(j).copied().unwrap_or(f32::NAN)).collect();
                    let e = softmax_ex("z", &v, i / inner % dim, k, None);
                    Some(if log { ex::ln(e) } else { e })
                }),
        )
    }

    fn norm(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let r = x.shape.len();
        let op = self.n.op.as_str();
        let batch = op == "BatchNormalization";
        let ch = *x.shape.get(1)?;
        let plane: usize = x.shape[2.min(r)..].iter().product();
        let eps = self.n.float("epsilon", 1e-5) as f64;
        let (scale, shift) = (self.get(1), self.get(2));
        let (mu, var_) = if batch { (Some(self.get(3)?), Some(self.get(4)?)) } else { (None, None) };
        let layer = op == "LayerNormalization";
        let ax = self.n.int("axis", -1);
        let ax = if ax < 0 { (ax + r as i64) as usize } else { ax as usize };
        let width: usize = if layer { x.shape.get(ax..)?.iter().product() } else { plane };
        let x2 = x.clone();
        // (mean, variance) of the group element i is in.
        let stats = move |i: usize| -> (f64, f64) {
            if let (Some(m), Some(v)) = (&mu, &var_) {
                let c = i / plane % ch;
                return (m.data[c] as f64, v.data[c] as f64);
            }
            let g = &x2.data[i / width * width..(i / width + 1) * width];
            let m = g.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
            (m, g.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / width as f64)
        };
        let xs = Arc::new(x.data.clone());
        let plain = if batch { tr("Take off the average and divide by the usual spread, both remembered from training, then stretch and shift by two learned numbers.") } else { tr("Take off the average and divide by the spread of this group, then stretch and shift by two learned numbers.") };
        let s2 = stats.clone();
        let two = Vals::picked("\\mu,\\, \\sigma^2", if batch { tr("average and variance from training") } else { tr("average and variance of the group") }, 2, move |i| {
            let (m, v) = s2(i);
            vec![m as f32, v as f32]
        });
        Some(
            self.stage(tr("Bring the numbers to one scale"), plain, "y_i = \\gamma\\, \\frac{x_i - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} + \\beta", "normalisation", tr("the values, on one scale"))
                .motion(Motion::Bars { before: xs.clone(), after: self.ys.clone(), names: Vec::new(), hot: None })
                .input(self.whole(0, &x, "x"))
                .input(two)
                .calc(move |i, _| {
                    let (m, v) = stats(i);
                    let k = if layer { i % width } else { i / plane % ch };
                    let mut e = ex::div(ex::sub(at(format!("x_{{{i}}}"), *xs.get(i)?, 0, i), at("\\mu", m, 1, 0)), ex::sqrt(ex::add(vec![at("\\sigma^2", v, 1, 1), var("\\epsilon", eps)])));
                    if let Some(g) = &scale {
                        e = ex::mul(vec![var("\\gamma", *g.data.get(k)?), e]);
                    }
                    if let Some(b) = &shift {
                        e = ex::add(vec![e, var("\\beta", *b.data.get(k)?)]);
                    }
                    Some(e)
                }),
        )
    }

    fn gather(&self) -> Option<Stage> {
        let (x, ix) = (self.get(0)?, self.get(1)?);
        if self.n.int("axis", 0) != 0 || x.shape.len() != 2 || ix.data.is_empty() || !self.run.net.weights.contains_key(self.n.inputs.first()?) {
            return None;
        }
        let w = x.shape[1];
        let (i2, n) = (ix.clone(), x.shape[0]);
        let read = move |i: usize| -> Vec<usize> {
            let r = i2.data.get(i / w).copied().unwrap_or(0.0);
            let r = if r < 0.0 { r + n as f32 } else { r } as usize;
            (r * w..(r + 1) * w).collect()
        };
        let row = read(0)[0] / w;
        let (x2, r2) = (x.clone(), read.clone());
        let last = largest(&self.ys[..w.min(self.ys.len())]);
        Some(
            self.stage(tr("Look the words up"), tr("Every word or symbol has its own row in a learned table. The row stands for it from here on."), "y_{t,j} = E_{w_t,\\, j}", "vectors", tr("one row per word"))
                .motion(Motion::Lookup { rows: n, row })
                .focus(last)
                .input(self.parts(0, &x, "E", tr("the table's row for this word"), read))
                .input(self.whole(1, &ix, "w"))
                .calc(move |i, _| Some(at(format!("E_{{{}}}", i % w), *x2.data.get(r2(i)[i % w])?, 0, i % w))),
        )
    }

    fn reduce(&self) -> Option<Stage> {
        let x = self.get(0)?;
        let r = x.shape.len() as i64;
        let axes: Vec<usize> = self.n.ints("axes").or_else(|| self.get(1).map(|t| t.ints())).unwrap_or_else(|| (0..r).collect()).iter().map(|&a| if a < 0 { a + r } else { a } as usize).collect();
        let (shape, st) = (x.shape.clone(), strides(&x.shape));
        let keep: Vec<usize> = (0..shape.len()).filter(|d| !axes.contains(d)).collect();
        let kept: Vec<usize> = keep.iter().map(|&d| shape[d]).collect();
        let n: usize = axes.iter().map(|&d| shape.get(d).copied().unwrap_or(1)).product();
        if n > 1 << 16 {
            return None;
        }
        let read = move |i: usize| -> Vec<usize> {
            let sk = strides(&kept);
            let base: usize = keep.iter().enumerate().map(|(k, &d)| i / sk[k] % kept[k].max(1) * st[d]).sum();
            let mut v = vec![base];
            for &d in &axes {
                v = v.iter().flat_map(|&b| (0..shape[d]).map(move |j| (b, j))).map(|(b, j)| b + j * st[d]).collect();
            }
            v
        };
        let op = self.n.op.clone();
        let (title, plain, f) = match op.as_str() {
            "ReduceMean" => (tr("Average them"), tr("A whole line of values becomes one: their average."), "y = \\frac{1}{n} \\sum_j x_j"),
            "ReduceSum" => (tr("Add them all up"), tr("A whole line of values becomes one: their sum."), "y = \\sum_j x_j"),
            "ReduceMax" => (tr("Keep the strongest"), tr("Of a whole line of values only the largest stays."), "y = \\max_j x_j"),
            _ => return None,
        };
        let (r2, x2) = (read.clone(), x.clone());
        Some(self.stage(title, plain, f, "mean-variance", tr("one value per line")).input(self.parts(0, &x, "x", tr("the line of values"), read)).calc(move |i, k| {
            let v = r2(i);
            if op == "ReduceMax" {
                let mut o: Vec<usize> = (0..v.len()).collect();
                o.sort_by(|&a, &b| x2.data[v[b]].total_cmp(&x2.data[v[a]]));
                o.truncate(k.max(2));
                return Some(ex::max(o.iter().map(|&j| at(format!("x_{{{j}}}"), x2.data[v[j]], 0, j)).collect()));
            }
            let s = ex::sum_top(v.iter().enumerate().map(|(j, &p)| (j, x2.data[p] as f64)).collect(), k, |j| at(format!("x_{{{j}}}"), x2.data[v[j]], 0, j));
            Some(if op == "ReduceMean" { ex::div(s, var("n", v.len() as f64)) } else { s })
        }))
    }

    /// Input and output as recorded, with no working.
    fn plain(&self) -> Stage {
        let mut s = self.stage(trf("Run {}", &[&self.n.op]), tr("One operation of the network: the numbers on the left go in, the ones on the right come out."), &format!("y = \\operatorname{{{}}}(x)", self.n.op.replace(['_', '\\', '{', '}'], "")), "functions-graphs", tr("what comes out"));
        if let Some(x) = self.get(0).filter(|x| !x.data.is_empty()) {
            s = s.motion(Motion::Merge(Arc::new(x.data.clone()), self.ys.clone())).input(self.whole(0, &x, "x"));
        }
        s.note(Some(tr("Both sides are the run's own values. The steps inside this kind of operation are not worked out here.")))
    }

    fn make(&self) -> Stage {
        let s = match self.n.op.as_str() {
            "Conv" | "ConvTranspose" => self.conv(),
            "MaxPool" | "AveragePool" | "GlobalAveragePool" | "GlobalMaxPool" => self.pool(),
            "Gemm" | "MatMul" => self.product(),
            "Add" | "Sum" | "Sub" | "Mul" | "Div" => self.binary(),
            "Softmax" | "LogSoftmax" => self.softmax(),
            "BatchNormalization" | "LayerNormalization" | "InstanceNormalization" => self.norm(),
            "LeakyRelu" | "Clip" | "Elu" => self.bent(),
            "Gather" => self.gather(),
            "ReduceMean" | "ReduceSum" | "ReduceMax" => self.reduce(),
            _ => self.unary(),
        };
        s.filter(agrees).or_else(|| self.more().filter(agrees)).unwrap_or_else(|| self.plain())
    }
}

/// The working gives the recorded value, at the shown result and a few others.
pub fn agrees(s: &Stage) -> bool {
    let n = s.output.data.len();
    if n == 0 || s.calc.is_none() {
        return false;
    }
    let scale = s.output.data.iter().filter(|v| v.is_finite()).fold(0f32, |m, v| m.max(v.abs())) as f64;
    [s.focus, 0, n / 3, n - 1].iter().all(|&i| match s.check(i, 4) {
        Some((a, b)) => a.is_finite() && (a - b).abs() <= 2e-3 * scale.max(1e-3) || (!b.is_finite() && !a.is_finite()),
        None => false,
    })
}

/// The cards of one recurrent layer at time step t.
fn recurrent(c: &Card, tr_: &Arc<RnnTrace>, step: Option<usize>) -> Option<Vec<Stage>> {
    let n = c.n;
    let (x, w, r) = (c.get(0)?, c.get(1)?, c.get(2)?);
    let (hid, steps) = (tr_.hidden, tr_.steps);
    let first = n.int("layout", 0) == 1;
    let feat = *x.shape.last()?;
    let batch = if first { x.shape[0] } else { x.shape[1] };
    let reverse = n.str("direction") == Some("reverse");
    let t = step.unwrap_or(steps - 1).min(steps - 1);
    let xt: Vec<f32> = {
        let b = if first { t * feat } else { t * batch * feat };
        x.data.get(b..b + feat)?.to_vec()
    };
    let before = if reverse { (t + 1 < steps).then_some(t + 1) } else { t.checked_sub(1) };
    let take = |v: &Vec<f32>, t: Option<usize>, init: usize| t.map_or_else(|| c.get(init).and_then(|i| i.data.get(..hid).map(<[f32]>::to_vec)).unwrap_or_else(|| vec![0.0; hid]), |t| v[t * hid..(t + 1) * hid].to_vec());
    let hp = take(&tr_.h[0], before, 5);
    let h = Arc::new(tr_.h[0][t * hid..(t + 1) * hid].to_vec());
    let gates = match tr_.cell {
        Cell::Lstm => 4,
        Cell::Gru => 3,
        _ => 1,
    };
    let g4 = gates * hid;
    let bias: Row = Arc::new(c.get(3).and_then(|b| b.data.get(..2 * g4).map(|b| (0..g4).map(|i| b[i] + b[g4 + i]).collect())).unwrap_or_else(|| vec![0.0; g4]));
    let (xt, hp) = (Arc::new(xt), Arc::new(hp));
    let group = trf("{} · step {} of {}", &[&c.group, &(t + 1), &steps]);
    let sid = |s: &str| format!("{}.{s}", c.id);
    let after = |name: &str| name.to_string();
    let hv = || Vals::new("h_{old}", tr("the memory after the step before"), hp.as_ref().clone());
    let xv = || Vals::new("x", trf("the input at step {}", &[&(t + 1)]), xt.as_ref().clone());
    let sigma: Fun = unary("Sigmoid")?;
    let tanh: Fun = unary("Tanh")?;
    let linear = n.int("linear_before_reset", 0) == 1;
    let gate = |id: &str, k: usize, tex: &str, f: Fun, title: String, plain: String, val: Row, reset: Option<Row>| -> Stage {
        let (x2, h2, w2, r2, b2) = (xt.clone(), hp.clone(), w.clone(), r.clone(), bias.clone());
        let (w3, r3) = (w.clone(), r.clone());
        let word = f.0.trim_start_matches('\\').replace("sigma", "σ");
        let formula = if reset.is_some() {
            format!("{tex}_i = {}\\left(\\sum_j W_{{i,j}} x_j + \\sum_j R_{{i,j}}\\, r_j\\, h^{{old}}_j + b_i\\right)", f.0)
        } else {
            format!("{tex}_i = {}\\left(\\sum_j W_{{i,j}} x_j + \\sum_j R_{{i,j}}\\, h^{{old}}_j + b_i\\right)", f.0)
        };
        let rs = reset.clone();
        let mut s = Stage::new(&sid(id), &group, title, plain, &formula, "recurrence")
            .motion(Motion::Curve(f.1 .0, word))
            .input(xv())
            .input(hv())
            .input(Vals::picked("W_i", tr("the weights on the input"), feat, move |i| w3.data[(k * hid + i) * feat..(k * hid + i + 1) * feat].to_vec()))
            .input(Vals::picked("R_i", tr("the weights on the memory"), hid, move |i| r3.data[(k * hid + i) * hid..(k * hid + i + 1) * hid].to_vec()));
        if let Some(r) = &reset {
            s = s.input(Vals::new("r", tr("the reset gate"), r.clone()).from(&sid("r"), 0));
        }
        s.output(Vals::new(tex, tr("one value per memory cell"), val.clone())).focus(largest(&val)).calc(move |i, kk| {
            let u = k * hid + i;
            let wr = w2.data.get(u * feat..(u + 1) * feat)?;
            let rr = r2.data.get(u * hid..(u + 1) * hid)?;
            let m = |j: usize| rs.as_ref().map_or(1.0, |r| r[j]);
            let terms = (0..feat).map(|j| (j, wr[j] as f64 * x2[j] as f64)).chain((0..hid).map(|j| (feat + j, rr[j] as f64 * h2[j] as f64 * m(j) as f64))).collect();
            let sum = ex::sum_top(terms, kk, |j| {
                if j < feat {
                    ex::mul(vec![at(format!("W_{{{j}}}"), wr[j], 2, j), at(format!("x_{{{j}}}"), x2[j], 0, j)])
                } else {
                    let j = j - feat;
                    let mut v = vec![at(format!("R_{{{j}}}"), rr[j], 3, j), at(format!("h_{{{j}}}"), h2[j], 1, j)];
                    if let Some(r) = &rs {
                        v.push(at(format!("r_{{{j}}}"), r[j], 4, j));
                    }
                    ex::mul(v)
                }
            });
            Some(ex::fun(f.0, f.1 .1, vec![with_bias(sum, Some(b2[u]))]))
        })
    };
    let g = |k: usize| Arc::new(tr_.gates[k][0][t * hid..(t + 1) * hid].to_vec());
    let mut out = Vec::new();
    let shown = |id: &str, tex: &str, label: String, v: &Row| Vals::new(tex, label, v.clone()).from(&sid(id), 0);
    match tr_.cell {
        Cell::Lstm => {
            let cp: Row = Arc::new(take(&tr_.c[0], before, 6));
            let cn: Row = Arc::new(tr_.c[0][t * hid..(t + 1) * hid].to_vec());
            let (i, f, new, o) = (g(0), g(1), g(2), g(3));
            // Weights in the file are ordered input, output, forget, cell.
            out.push(gate("f", 2, "f", sigma, tr("How much to forget"), tr("For each memory cell: 0 wipes the old value, 1 keeps all of it."), f.clone(), None));
            out.push(gate("i", 0, "i", sigma, tr("How much to write"), tr("For each memory cell: how far the new value may come in."), i.clone(), None));
            out.push(gate("g", 3, "g", tanh, tr("What to write"), tr("The new value each cell would like to store, between −1 and 1."), new.clone(), None));
            let (a, b, cc, d) = (f.clone(), cp.clone(), i.clone(), new.clone());
            out.push(
                Stage::new(&sid("c"), &group, tr("Update the memory"), tr("The old value, partly forgotten, plus the new one, partly let in."), "c_i = f_i\\, c^{old}_i + i_i\\, g_i", "recurrence")
                    .motion(Motion::Merge(Arc::new(f.iter().zip(cp.iter()).map(|(a, b)| a * b).collect()), Arc::new(i.iter().zip(new.iter()).map(|(a, b)| a * b).collect())))
                    .input(shown("f", "f", tr("how much stays"), &f))
                    .input(Vals::new("c^{old}", tr("the memory after the step before"), cp))
                    .input(shown("i", "i", tr("how much comes in"), &i))
                    .input(shown("g", "g", tr("the new value"), &new))
                    .output(Vals::new("c", tr("the cells' memory now"), cn.clone()))
                    .focus(largest(&cn))
                    .calc(move |k, _| Some(ex::add(vec![ex::mul(vec![at(format!("f_{{{k}}}"), *a.get(k)?, 0, k), at(format!("c_{{{k}}}"), b[k], 1, k)]), ex::mul(vec![at(format!("i_{{{k}}}"), cc[k], 2, k), at(format!("g_{{{k}}}"), d[k], 3, k)])]))),
            );
            out.push(gate("o", 1, "o", sigma, tr("How much to show"), tr("For each memory cell: how far its content is shown to the next layer."), o.clone(), None));
            let (a, b) = (o.clone(), cn.clone());
            out.push(
                Stage::new(&sid("h"), &group, tr("Say what is remembered"), tr("The memory, squashed on a curve and let through by the output gate."), "h_i = o_i \\tanh(c_i)", "recurrence")
                    .motion(Motion::Curve(tanh.1 .0, "tanh".into()))
                    .input(shown("o", "o", tr("how much is shown"), &o))
                    .input(shown("c", "c", tr("the cells' memory now"), &cn))
                    .output(Vals::new("h", tr("what the layer passes on"), h.clone()))
                    .focus(largest(&h))
                    .calc(move |k, _| Some(ex::mul(vec![at(format!("o_{{{k}}}"), *a.get(k)?, 0, k), ex::fun("\\tanh", tanh.1 .1, vec![at(format!("c_{{{k}}}"), b[k], 1, k)])]))),
            );
        }
        Cell::Gru => {
            let (z, rs, new) = (g(0), g(1), g(2));
            out.push(gate("z", 0, "z", sigma, tr("How much to keep"), tr("For each memory cell: 1 keeps the old value, 0 replaces it."), z.clone(), None));
            out.push(gate("r", 1, "r", sigma, tr("How much to look back"), tr("For each memory cell: how far the old value counts when the new one is made."), rs.clone(), None));
            if linear {
                let (b, x2, h2, w2, r2, rr) = (c.get(3), xt.clone(), hp.clone(), w.clone(), r.clone(), rs.clone());
                out.push(
                    Stage::new(&sid("n"), &group, tr("What to write"), tr("The new value each cell would like to store, between −1 and 1."), "n_i = \\tanh\\left(\\sum_j W_{i,j} x_j + b_i + r_i \\left(\\sum_j R_{i,j} h^{old}_j + b'_i\\right)\\right)", "recurrence")
                        .motion(Motion::Curve(tanh.1 .0, "tanh".into()))
                        .input(xv())
                        .input(hv())
                        .input(shown("r", "r", tr("the reset gate"), &rs))
                        .output(Vals::new("n", tr("one value per memory cell"), new.clone()))
                        .focus(largest(&new))
                        .calc(move |i, k| {
                            let u = 2 * hid + i;
                            let wr = w2.data.get(u * feat..(u + 1) * feat)?;
                            let rw = r2.data.get(u * hid..(u + 1) * hid)?;
                            let b = |j: usize| b.as_ref().and_then(|b| b.data.get(j)).copied().unwrap_or(0.0);
                            let k = k.div_ceil(2);
                            let a = ex::sum_top((0..feat).map(|j| (j, wr[j] as f64 * x2[j] as f64)).collect(), k, |j| ex::mul(vec![var(format!("W_{{{j}}}"), wr[j]), at(format!("x_{{{j}}}"), x2[j], 0, j)]));
                            let c = ex::sum_top((0..hid).map(|j| (j, rw[j] as f64 * h2[j] as f64)).collect(), k, |j| ex::mul(vec![var(format!("R_{{{j}}}"), rw[j]), at(format!("h_{{{j}}}"), h2[j], 1, j)]));
                            Some(ex::fun("\\tanh", tanh.1 .1, vec![ex::add(vec![a, var("b", b(u)), ex::mul(vec![at(format!("r_{{{i}}}"), rr[i], 2, i), ex::add(vec![c, var("b'", b(3 * hid + u))])])])]))
                        }),
                );
            } else {
                out.push(gate("n", 2, "n", tanh, tr("What to write"), tr("The new value each cell would like to store, between −1 and 1."), new.clone(), Some(rs.clone())));
            }
            let (a, b, d) = (z.clone(), hp.clone(), new.clone());
            out.push(
                Stage::new(&sid("h"), &group, tr("Update the memory"), tr("Each cell moves from its old value towards the new one."), "h_i = (1 - z_i)\\, n_i + z_i\\, h^{old}_i", "recurrence")
                    .motion(Motion::Merge(Arc::new(z.iter().zip(new.iter()).map(|(z, n)| (1.0 - z) * n).collect()), Arc::new(z.iter().zip(hp.iter()).map(|(z, h)| z * h).collect())))
                    .input(shown("z", "z", tr("how much stays"), &z))
                    .input(shown("n", "n", tr("the new value"), &new))
                    .input(hv())
                    .output(Vals::new("h", tr("what the layer passes on"), h.clone()))
                    .focus(largest(&h))
                    .calc(move |k, _| Some(ex::add(vec![ex::mul(vec![ex::sub(ex::n(1.0), at(format!("z_{{{k}}}"), *a.get(k)?, 0, k)), at(format!("n_{{{k}}}"), d[k], 1, k)]), ex::mul(vec![at(format!("z_{{{k}}}"), a[k], 0, k), at(format!("h_{{{k}}}"), b[k], 2, k)])]))),
            );
        }
        Cell::Rnn => out.push(gate("h", 0, "h", tanh, tr("Mix input and memory"), tr("The new memory is made from the input and the old memory, squashed between −1 and 1."), h.clone(), None)),
        Cell::Loop => return None,
    }
    let _ = after;
    for s in &mut out {
        if !agrees(s) {
            s.calc = None;
            s.note = Some(tr("This layer uses a variant (peepholes, limits or other curves) whose working is not shown here. The values are the run's own."));
        }
    }
    if tr_.directions > 1 {
        if let Some(s) = out.first_mut() {
            s.note = Some(tr("This layer also reads the sequence backwards; the forward half is shown."));
        }
    }
    Some(out)
}

/// Nodes that get a card, given which have a recorded value.
pub fn count(net: &Network, held: impl Fn(usize) -> bool) -> usize {
    (0..net.nodes.len()).filter(|&i| !PLUMBING.contains(&net.nodes[i].op.as_str()) && held(i)).count()
}

/// The cards of the part asked for, and how many parts there are.
pub fn stages(run: &Run) -> (Vec<Stage>, usize) {
    let filled = super::nets_more::complete(run);
    let run = filled.as_ref().unwrap_or(run);
    let net = &run.net;
    let shown: Vec<usize> = (0..net.nodes.len())
        .filter(|&i| {
            let n = &net.nodes[i];
            !PLUMBING.contains(&n.op.as_str()) && n.outputs.first().is_some_and(|o| run.values.get(o).is_some_and(|t| !t.data.is_empty()))
        })
        .collect();
    let parts = shown.len().div_ceil(PART).max(1);
    let part = run.part.min(parts - 1);
    let mut made: HashMap<String, String> = HashMap::new();
    let mut out = Vec::new();
    let (from, to) = (part * PART, ((part + 1) * PART).min(shown.len()));
    let mut k = 0;
    for (i, n) in net.nodes.iter().enumerate() {
        let Some(o) = n.outputs.first() else { continue };
        if shown.get(k) == Some(&i) {
            k += 1;
            if k <= from || k > to {
                continue;
            }
            let y = run.values[o].clone();
            let c = Card { run, made: &made, id: format!("n{i}"), group: trf("Operation {} of {} · {}", &[&k, &shown.len(), &n.op]), n, ys: Arc::new(y.data.clone()), y };
            let more = run.traces.get(&i).and_then(|t| recurrent(&c, t, run.step));
            let id = c.id.clone();
            match more {
                Some(v) => out.extend(v),
                None => {
                    out.push(c.make());
                    // A classifier's card shows its scores, the second result.
                    made.insert(if matches!(n.op.as_str(), "TreeEnsembleClassifier" | "LinearClassifier" | "SVMClassifier") { n.outputs.get(1).unwrap_or(o).clone() } else { o.clone() }, id);
                }
            }
        } else if SAME.contains(&n.op.as_str()) {
            // The same values under another name.
            if let Some(id) = n.inputs.first().and_then(|x| made.get(x)).cloned() {
                made.insert(o.clone(), id);
            }
        }
    }
    (out, parts)
}

/// How many cards show their working, of how many.
pub fn worked(s: &[Stage]) -> (usize, usize) {
    (s.iter().filter(|s| s.calc.is_some()).count(), s.len())
}
