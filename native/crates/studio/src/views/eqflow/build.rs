//! The pieces stage lists are made of: vectors with their names, and the operations every model
//! shares (weighted sums, norms, softmax, activations), each as a calculation over real values.

use std::sync::Arc;

use super::ex::{self, at, num, Ex};
use super::{Calc, Motion, Stage, Vals};

pub type Row = Arc<Vec<f32>>;

impl Vals {
    pub fn new(tex: &str, label: String, data: impl Into<Row>) -> Vals {
        let data = data.into();
        Vals { tex: tex.into(), label, shape: vec![data.len()], data, names: Vec::new(), from: None, off: 0, whole: None, pick: None, link: None }
    }
    pub fn one(tex: &str, label: String, v: f32) -> Vals {
        Vals::new(tex, label, vec![v])
    }
    /// A matrix, row after row.
    pub fn grid(tex: &str, label: String, rows: usize, data: impl Into<Row>) -> Vals {
        let mut v = Vals::new(tex, label, data);
        v.shape = vec![rows, v.data.len() / rows.max(1)];
        v
    }
    /// The values depend on which result is worked out: `f(i)` gives the row that makes result `i`
    /// (a row of a weight matrix, one token's key). `n` is the row's length.
    pub fn picked(tex: &str, label: String, n: usize, f: impl Fn(usize) -> Vec<f32> + Send + Sync + 'static) -> Vals {
        let mut v = Vals::new(tex, label, Vec::new());
        v.shape = vec![n];
        v.pick = Some(Arc::new(f));
        v
    }
    /// The values used for result `i`.
    pub fn row(&self, i: usize) -> Row {
        match &self.pick {
            Some(f) => Arc::new(f(i)),
            None => self.data.clone(),
        }
    }
    /// Names of the elements (a vector) or of the rows (a matrix).
    pub fn names(mut self, names: Vec<String>) -> Vals {
        self.names = names;
        self
    }
    /// Made by the stage `id`; element `i` here is element `off + i` there.
    pub fn from(mut self, id: &str, off: usize) -> Vals {
        self.from = Some(id.into());
        self.off = off;
        self
    }
    /// Picked values made by the stage `id`: element j used for result i is element `f(i, j)` there.
    pub fn linked(mut self, id: &str, f: impl Fn(usize, usize) -> usize + Send + Sync + 'static) -> Vals {
        self.from = Some(id.into());
        self.link = Some(Arc::new(f));
        self
    }
    /// What is held is a part of something larger, of this shape.
    pub fn whole(mut self, shape: Vec<usize>) -> Vals {
        self.whole = Some(shape);
        self
    }
}

impl Stage {
    pub fn new(id: &str, group: &str, title: String, plain: String, formula: &str, idea: &'static str) -> Stage {
        Stage {
            id: id.into(),
            group: group.into(),
            title,
            plain,
            formula: formula.into(),
            inputs: Vec::new(),
            output: Vals::new("", String::new(), Vec::new()),
            motion: Motion::Terms,
            idea,
            calc: None,
            focus: 0,
            note: None,
            off_by: None,
        }
    }
    pub fn input(mut self, v: Vals) -> Stage {
        self.inputs.push(v);
        self
    }
    pub fn output(mut self, v: Vals) -> Stage {
        self.output = v;
        self
    }
    pub fn motion(mut self, m: Motion) -> Stage {
        self.motion = m;
        self
    }
    pub fn focus(mut self, i: usize) -> Stage {
        self.focus = i;
        self
    }
    pub fn note(mut self, s: Option<String>) -> Stage {
        self.note = s;
        self
    }
    /// The largest difference between these values and the ones the engine recorded.
    pub fn off_by(mut self, e: Option<f32>) -> Stage {
        self.off_by = e;
        self
    }
    /// How element `i` of the output is worked out, with at most `k` terms written out. The
    /// result printed is the output's own value.
    pub fn calc(mut self, f: impl Fn(usize, usize) -> Option<Ex> + Send + Sync + 'static) -> Stage {
        let out = self.output.data.clone();
        self.calc = Some(Arc::new(move |i, k| {
            let ex = f(i, k)?;
            let result = *out.get(i)? as f64;
            Some(Calc { ex, result })
        }));
        self
    }
}

/// The position of the value furthest from zero.
pub fn largest(v: &[f32]) -> usize {
    v.iter().enumerate().filter(|(_, x)| x.is_finite()).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map_or(0, |(i, _)| i)
}

pub fn top(v: &[f32]) -> usize {
    v.iter().enumerate().filter(|(_, x)| !x.is_nan()).max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

/// `x` with the subscript j; a name that already ends in a subscript gets it added.
pub fn sub_tex(name: &str, j: usize) -> String {
    match name.strip_suffix('}').filter(|_| name.contains("_{")) {
        Some(head) => format!("{head},{j}}}"),
        None => format!("{name}_{{{j}}}"),
    }
}

/// Σ a_j b_j: `a` and `b` are inputs 0 and 1 of the card.
pub fn dot(ta: &str, tb: &str, a: &[f32], b: &[f32], k: usize) -> Ex {
    let terms = a.iter().zip(b).enumerate().map(|(j, (x, y))| (j, *x as f64 * *y as f64)).collect();
    ex::sum_top(terms, k, |j| ex::mul(vec![at(sub_tex(ta, j), a[j], 0, j), at(sub_tex(tb, j), b[j], 1, j)]))
}

impl Stage {
    /// y_i = Σ_j W_ij x_j (+ b_i): the row of W is read when a result is asked for.
    pub fn product(self, w: &str, wl: String, x: Vals, tx: &str, y: Vals, row: impl Fn(usize) -> Vec<f32> + Send + Sync + Clone + 'static, bias: Option<Row>) -> Stage {
        let (n, xs) = (x.data.len(), x.data.clone());
        let rows = y.data.len();
        let (tw, tx) = (w.to_string(), tx.to_string());
        let r2 = row.clone();
        self.input(Vals::picked(&format!("{w}_{{i}}"), wl, n, row).whole(vec![rows, n])).input(x).output(y).calc(move |i, k| {
            let r = r2(i);
            Some(with_bias(dot(&format!("{tw}_{{{i}}}"), &tx, &r, &xs, k), bias.as_ref().and_then(|b| b.get(i).copied())))
        })
    }
}

/// The sum with the bias as its last term.
pub fn with_bias(sum: Ex, bias: Option<f32>) -> Ex {
    match (sum, bias) {
        (Ex::Add(mut v), Some(b)) => {
            v.push(ex::var("b", b));
            Ex::Add(v)
        }
        (s, _) => s,
    }
}

pub fn softmax(v: &[f32]) -> Vec<f32> {
    let m = v.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = v.iter().map(|&x| if x == f32::NEG_INFINITY { 0.0 } else { ((x - m) as f64).exp() }).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| (x / s.max(1e-300)) as f32).collect()
}

/// e^{s_i − m} / Σ e^{s_j − m}, m the largest score: the same number as the plain formula, with
/// no overflow, and what the engine computes. `extra` is a score that takes part without a tile.
pub fn softmax_ex(ts: &str, s: &[f32], i: usize, k: usize, extra: Option<f32>) -> Ex {
    let m = s.iter().copied().chain(extra).filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let e = |j: usize| ex::exp(ex::sub(at(format!("{ts}_{{{j}}}"), s[j], 0, j), ex::var("m", m)));
    let val = |x: f32| if x == f32::NEG_INFINITY { 0.0 } else { ((x - m) as f64).exp() };
    let mut rest: Vec<(usize, f64)> = s.iter().enumerate().filter(|(j, x)| *j != i && x.is_finite()).map(|(j, x)| (j, val(*x))).collect();
    rest.sort_by(|a, b| b.1.total_cmp(&a.1));
    let shown = k.saturating_sub(1).clamp(1, 3);
    let mut below = vec![e(i)];
    below.extend(rest.iter().take(shown).map(|(j, _)| e(*j)));
    let left: f64 = rest.iter().skip(shown).map(|x| x.1).sum::<f64>() + extra.map_or(0.0, val);
    let n = rest.len().saturating_sub(shown) + extra.is_some() as usize;
    if n > 0 {
        below.push(Ex::Rest(n, left));
    }
    ex::div(e(i), ex::add(below))
}

/// A readable position name: the token's text, quoted, or its number.
pub fn cut(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    if s.chars().count() > n {
        format!("{t}…")
    } else {
        t
    }
}

pub fn pct(p: f32) -> String {
    if p >= 0.1 {
        format!("{:.0}%", p * 100.0)
    } else {
        format!("{}%", num(p as f64 * 100.0))
    }
}
