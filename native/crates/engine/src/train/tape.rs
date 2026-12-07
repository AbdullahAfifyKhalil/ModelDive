//! Reverse-mode automatic differentiation on a tape of f32 tensors.
//!
//! Every operation appends a node holding its value, its shape and what it needs to send
//! gradients back to its inputs. `backward` walks the tape once in reverse. Shapes are row-major
//! and follow PyTorch's layouts (linear weights `[out, in]`, convolutions NCHW with weights
//! `[out, in/groups, kh, kw]`), so weights move between the two without reshaping.
//!
//! Matrix products go through `modeldive_analysis::linalg::sgemm` (Accelerate on macOS).
//! Weights the tape does not train can be borrowed from a running engine model (`frozen`), which
//! is how interpretability takes exact gradients of a loaded language model.

use std::sync::Arc;

use modeldive_analysis::linalg::sgemm;

use crate::linear::Linear;
use crate::ops::{erf, RopeStyle};

pub type Id = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Relu,
    Gelu,
    GeluTanh,
    Silu,
    Tanh,
    Sigmoid,
}

impl Act {
    pub fn from_name(name: &str) -> Act {
        match name {
            "relu" => Act::Relu,
            "gelu" | "gelu_exact" => Act::Gelu,
            "gelu_tanh" | "gelu_new" | "gelu_pytorch_tanh" => Act::GeluTanh,
            "tanh" => Act::Tanh,
            "sigmoid" => Act::Sigmoid,
            _ => Act::Silu,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Act::Relu => "relu",
            Act::Gelu => "gelu",
            Act::GeluTanh => "gelu_tanh",
            Act::Silu => "silu",
            Act::Tanh => "tanh",
            Act::Sigmoid => "sigmoid",
        }
    }
    #[inline]
    pub fn f(self, x: f32) -> f32 {
        match self {
            Act::Relu => x.max(0.0),
            Act::Gelu => 0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2)),
            Act::GeluTanh => 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh()),
            Act::Silu => x / (1.0 + (-x).exp()),
            Act::Tanh => x.tanh(),
            Act::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }
    /// Derivative from the input `x` and the output `y`.
    #[inline]
    fn d(self, x: f32, y: f32) -> f32 {
        match self {
            Act::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Act::Gelu => 0.5 * (1.0 + erf(x / std::f32::consts::SQRT_2)) + x * (-0.5 * x * x).exp() * 0.398_942_3,
            Act::GeluTanh => {
                let k = 0.797_884_6;
                let t = (k * (x + 0.044_715 * x * x * x)).tanh();
                0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044_715 * x * x)
            }
            Act::Silu => {
                let s = 1.0 / (1.0 + (-x).exp());
                s * (1.0 + x * (1.0 - s))
            }
            Act::Tanh => 1.0 - y * y,
            Act::Sigmoid => y * (1.0 - y),
        }
    }
}

/// Geometry of a 2-D convolution or pooling window (NCHW).
#[derive(Debug, Clone, Copy, Default)]
pub struct Geo {
    pub n: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub o: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub ph: usize,
    pub pw: usize,
    pub dh: usize,
    pub dw: usize,
    pub groups: usize,
    pub oh: usize,
    pub ow: usize,
}

impl Geo {
    #[allow(clippy::too_many_arguments)]
    pub fn new(n: usize, c: usize, h: usize, w: usize, o: usize, k: (usize, usize), stride: (usize, usize), pad: (usize, usize), dil: (usize, usize), groups: usize) -> Geo {
        let (kh, kw) = (k.0.max(1), k.1.max(1));
        let (sh, sw) = (stride.0.max(1), stride.1.max(1));
        let (dh, dw) = (dil.0.max(1), dil.1.max(1));
        let groups = groups.max(1);
        let oh = (h + 2 * pad.0).saturating_sub(dh * (kh - 1) + 1) / sh + 1;
        let ow = (w + 2 * pad.1).saturating_sub(dw * (kw - 1) + 1) / sw + 1;
        Geo { n, c, h, w, o, kh, kw, sh, sw, ph: pad.0, pw: pad.1, dh, dw, groups, oh, ow }
    }
}

enum Op<'a> {
    Leaf,
    Add(Id, Id),
    Sub(Id, Id),
    Mul(Id, Id),
    Scale(Id, f32),
    AddScalar(Id),
    Act(Id, Act),
    Linear { x: Id, w: Id, b: Option<Id>, rows: usize, inp: usize, out: usize },
    Frozen { x: Id, lin: &'a Linear, rows: usize },
    MatMul { a: Id, b: Id, batch: usize, bb: bool, m: usize, k: usize, n: usize },
    Softmax(Id),
    LogSoftmax(Id),
    CrossEntropy { x: Id, targets: Vec<i64>, count: usize },
    Mse { a: Id, b: Id },
    Norm { x: Id, w: Option<Id>, b: Option<Id>, rms: bool, offset: bool, xhat: Vec<f32>, rstd: Vec<f32> },
    BatchNorm { x: Id, w: Option<Id>, b: Option<Id>, xhat: Vec<f32>, rstd: Vec<f32>, c: usize, inner: usize, train: bool },
    Embedding { table: Id, ids: Vec<usize> },
    Conv { x: Id, w: Id, b: Option<Id>, g: Geo },
    MaxPool { x: Id, arg: Vec<u32> },
    AvgPool { x: Id, g: Geo },
    Reshape(Id),
    Permute { x: Id, perm: Vec<usize> },
    Concat { xs: Vec<Id>, axis: usize },
    Slice { x: Id, axis: usize, start: usize },
    Gather { x: Id, idx: Vec<usize> },
    Dropout { x: Id, mask: Vec<f32> },
    Attention { q: Id, k: Id, v: Id, geo: AttnGeo, probs: Vec<f32> },
    Rope { x: Id, cos: Arc<Vec<f32>>, sin: Arc<Vec<f32>>, heads: usize, dim: usize, rot: usize, style: RopeStyle },
    Sum(Id),
    Mean(Id),
    MeanAxis { x: Id, outer: usize, len: usize, inner: usize },
}

#[derive(Debug, Clone)]
pub struct AttnGeo {
    pub b: usize,
    pub t: usize,
    pub s: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub causal: bool,
    pub scale: f32,
    /// Optional per-position document ids `[t]` for block-diagonal packed causal attention.
    pub doc_ids: Option<Arc<Vec<u32>>>,
}

/// The tape. `'a` borrows frozen weights (use `Tape<'static>` when there are none).
pub struct Tape<'a> {
    vals: Vec<Arc<Vec<f32>>>,
    shapes: Vec<Vec<usize>>,
    ops: Vec<Op<'a>>,
    need: Vec<bool>,
    /// Parameter index for leaves made by `param`.
    pub param_of: Vec<Option<usize>>,
    /// Training mode: dropout is active.
    pub training: bool,
    /// No-gradient mode (eval / generation): skips recording backward ops & intermediates.
    pub no_grad: bool,
    rng: u64,
}

/// Gradients of every node after `backward` (None where no gradient flows).
pub struct Grads(pub Vec<Option<Vec<f32>>>);

impl Grads {
    pub fn of(&self, id: Id) -> Option<&[f32]> {
        self.0.get(id).and_then(|g| g.as_deref())
    }
    pub fn take(&mut self, id: Id) -> Option<Vec<f32>> {
        self.0.get_mut(id).and_then(Option::take)
    }
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl Default for Tape<'_> {
    fn default() -> Self {
        Tape::new()
    }
}

impl<'a> Tape<'a> {
    pub fn new() -> Tape<'a> {
        Tape { vals: Vec::new(), shapes: Vec::new(), ops: Vec::new(), need: Vec::new(), param_of: Vec::new(), training: false, no_grad: false, rng: 0x2545_f491_4f6c_dd1d }
    }
    /// Forward-only tape that skips retaining backward ops and attention probability matrices.
    pub fn no_grad() -> Tape<'a> {
        Tape { vals: Vec::new(), shapes: Vec::new(), ops: Vec::new(), need: Vec::new(), param_of: Vec::new(), training: false, no_grad: true, rng: 0x2545_f491_4f6c_dd1d }
    }
    pub fn seed(&mut self, seed: u64) {
        self.rng = seed | 1;
    }
    pub fn len(&self) -> usize {
        self.vals.len()
    }
    pub fn is_empty(&self) -> bool {
        self.vals.is_empty()
    }
    pub fn value(&self, id: Id) -> &[f32] {
        &self.vals[id]
    }
    pub fn shape(&self, id: Id) -> &[usize] {
        &self.shapes[id]
    }
    pub fn scalar(&self, id: Id) -> f32 {
        self.vals[id][0]
    }
    /// Bytes held by values on the tape (activation memory).
    pub fn bytes(&self) -> usize {
        self.vals.iter().map(|v| v.len() * 4).sum()
    }

    fn push(&mut self, val: Vec<f32>, shape: Vec<usize>, op: Op<'a>, need: bool) -> Id {
        debug_assert_eq!(val.len(), numel(&shape), "value does not fit its shape");
        self.vals.push(Arc::new(val));
        self.shapes.push(shape);
        let keep = need && !self.no_grad;
        self.ops.push(if keep { op } else { Op::Leaf });
        self.need.push(keep);
        self.param_of.push(None);
        self.vals.len() - 1
    }

    /// A constant input (no gradient).
    pub fn input(&mut self, val: Vec<f32>, shape: &[usize]) -> Id {
        self.push(val, shape.to_vec(), Op::Leaf, false)
    }
    /// An input whose gradient is wanted.
    pub fn var(&mut self, val: Vec<f32>, shape: &[usize]) -> Id {
        self.push(val, shape.to_vec(), Op::Leaf, true)
    }
    /// A shared value (a parameter) without copying; `index` is reported back by `param_of`.
    pub fn shared(&mut self, val: Arc<Vec<f32>>, shape: &[usize], need: bool, index: Option<usize>) -> Id {
        self.vals.push(val);
        self.shapes.push(shape.to_vec());
        self.ops.push(Op::Leaf);
        self.need.push(need && !self.no_grad);
        self.param_of.push(index);
        self.vals.len() - 1
    }

    fn need2(&self, a: Id, b: Id) -> bool {
        self.need[a] || self.need[b]
    }

    // -----------------------------------------------------------------------------------------
    // Elementwise

    /// `a + b`; `b` may be a suffix of `a`'s shape (broadcast over the leading dimensions).
    pub fn add(&mut self, a: Id, b: Id) -> Id {
        let (va, vb) = (self.vals[a].clone(), self.vals[b].clone());
        assert!(!vb.is_empty() && va.len() % vb.len() == 0, "add: shapes {:?} and {:?} do not broadcast", self.shapes[a], self.shapes[b]);
        let n = vb.len();
        let out: Vec<f32> = va.iter().enumerate().map(|(i, x)| x + vb[i % n]).collect();
        let need = self.need2(a, b);
        self.push(out, self.shapes[a].clone(), Op::Add(a, b), need)
    }
    pub fn sub(&mut self, a: Id, b: Id) -> Id {
        let (va, vb) = (self.vals[a].clone(), self.vals[b].clone());
        assert!(!vb.is_empty() && va.len().is_multiple_of(vb.len()));
        let n = vb.len();
        let out: Vec<f32> = va.iter().enumerate().map(|(i, x)| x - vb[i % n]).collect();
        let need = self.need2(a, b);
        self.push(out, self.shapes[a].clone(), Op::Sub(a, b), need)
    }
    /// `a * b` elementwise, `b` broadcast as in `add`.
    pub fn mul(&mut self, a: Id, b: Id) -> Id {
        let (va, vb) = (self.vals[a].clone(), self.vals[b].clone());
        assert!(!vb.is_empty() && va.len().is_multiple_of(vb.len()), "mul: shapes {:?} and {:?} do not broadcast", self.shapes[a], self.shapes[b]);
        let n = vb.len();
        let out: Vec<f32> = va.iter().enumerate().map(|(i, x)| x * vb[i % n]).collect();
        let need = self.need2(a, b);
        self.push(out, self.shapes[a].clone(), Op::Mul(a, b), need)
    }
    pub fn scale(&mut self, a: Id, c: f32) -> Id {
        let out = self.vals[a].iter().map(|x| x * c).collect();
        self.push(out, self.shapes[a].clone(), Op::Scale(a, c), self.need[a])
    }
    pub fn add_scalar(&mut self, a: Id, c: f32) -> Id {
        let out = self.vals[a].iter().map(|x| x + c).collect();
        self.push(out, self.shapes[a].clone(), Op::AddScalar(a), self.need[a])
    }
    pub fn act(&mut self, a: Id, f: Act) -> Id {
        let out = self.vals[a].iter().map(|&x| f.f(x)).collect();
        self.push(out, self.shapes[a].clone(), Op::Act(a, f), self.need[a])
    }
    pub fn relu(&mut self, a: Id) -> Id {
        self.act(a, Act::Relu)
    }
    pub fn tanh(&mut self, a: Id) -> Id {
        self.act(a, Act::Tanh)
    }
    pub fn sigmoid(&mut self, a: Id) -> Id {
        self.act(a, Act::Sigmoid)
    }

    // -----------------------------------------------------------------------------------------
    // Products

    /// `x · Wᵀ + b` over the last dimension (PyTorch `nn.Linear`, `w` is `[out, in]`).
    pub fn linear(&mut self, x: Id, w: Id, b: Option<Id>) -> Id {
        let (out, inp) = (self.shapes[w][0], self.shapes[w][1]);
        let xs = &self.shapes[x];
        assert_eq!(*xs.last().unwrap(), inp, "linear: input {:?} does not fit weight {:?}", xs, self.shapes[w]);
        let rows = self.vals[x].len() / inp;
        let mut y = vec![0f32; rows * out];
        sgemm(false, true, rows, out, inp, 1.0, &self.vals[x], &self.vals[w], 0.0, &mut y);
        if let Some(b) = b {
            let bv = &self.vals[b];
            for r in y.chunks_mut(out) {
                r.iter_mut().zip(bv.iter()).for_each(|(v, b)| *v += b);
            }
        }
        let mut shape = xs.clone();
        *shape.last_mut().unwrap() = out;
        let need = self.need[x] || self.need[w] || b.is_some_and(|b| self.need[b]);
        self.push(y, shape, Op::Linear { x, w, b, rows, inp, out }, need)
    }

    /// A product with an engine matrix that is not trained (bias included); gradients reach `x` only.
    pub fn frozen(&mut self, x: Id, lin: &'a Linear) -> Id {
        let rows = self.vals[x].len() / lin.cols;
        let y = lin.forward_base(&self.vals[x], rows);
        let mut shape = self.shapes[x].clone();
        *shape.last_mut().unwrap() = lin.rows;
        self.push(y, shape, Op::Frozen { x, lin, rows }, self.need[x])
    }

    /// Batched `a · b`: `a` is `[..., m, k]`, `b` is `[..., k, n]` with the same leading
    /// dimensions or just `[k, n]` (shared).
    pub fn matmul(&mut self, a: Id, b: Id) -> Id {
        let sa = self.shapes[a].clone();
        let sb = self.shapes[b].clone();
        let (m, k) = (sa[sa.len() - 2], sa[sa.len() - 1]);
        let n = sb[sb.len() - 1];
        assert_eq!(sb[sb.len() - 2], k, "matmul: {sa:?} × {sb:?}");
        let batch = numel(&sa[..sa.len() - 2]);
        let bb = sb.len() > 2 && numel(&sb[..sb.len() - 2]) == batch;
        let mut y = vec![0f32; batch * m * n];
        for i in 0..batch {
            let bo = if bb { i * k * n } else { 0 };
            sgemm(false, false, m, n, k, 1.0, &self.vals[a][i * m * k..(i + 1) * m * k], &self.vals[b][bo..bo + k * n], 0.0, &mut y[i * m * n..(i + 1) * m * n]);
        }
        let mut shape = sa[..sa.len() - 1].to_vec();
        shape.push(n);
        let need = self.need2(a, b);
        self.push(y, shape, Op::MatMul { a, b, batch, bb, m, k, n }, need)
    }

    // -----------------------------------------------------------------------------------------
    // Normalisation, softmax, losses

    pub fn softmax(&mut self, x: Id) -> Id {
        let w = self.shapes[x].last().copied().unwrap_or(0);
        let mut y = self.vals[x].to_vec();
        if w > 0 {
            y.chunks_mut(w).for_each(softmax_row);
        }
        self.push(y, self.shapes[x].clone(), Op::Softmax(x), self.need[x])
    }
    pub fn log_softmax(&mut self, x: Id) -> Id {
        let w = self.shapes[x].last().copied().unwrap_or(0);
        let mut y = self.vals[x].to_vec();
        if w > 0 {
            for r in y.chunks_mut(w) {
                let m = r.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
                if !m.is_finite() {
                    r.fill(-(w as f32).ln());
                    continue;
                }
                let s: f32 = r.iter().map(|v| (v - m).exp()).sum();
                let lse = if s > 0.0 && s.is_finite() { m + s.ln() } else { m };
                r.iter_mut().for_each(|v| *v -= lse);
            }
        }
        self.push(y, self.shapes[x].clone(), Op::LogSoftmax(x), self.need[x])
    }
    /// Mean cross-entropy of logits `[.., C]` against class indices; targets < 0 are ignored.
    pub fn cross_entropy(&mut self, x: Id, targets: &[i64]) -> Id {
        let c = self.shapes[x].last().copied().unwrap_or(0);
        let v = &self.vals[x];
        if c == 0 {
            return self.push(vec![0.0], vec![], Op::CrossEntropy { x, targets: targets.to_vec(), count: 0 }, self.need[x]);
        }
        assert_eq!(v.len() / c, targets.len(), "cross entropy: {} rows, {} targets", v.len() / c, targets.len());
        let mut total = 0f64;
        let mut count = 0;
        for (r, &t) in v.chunks(c).zip(targets) {
            if t < 0 || (t as usize) >= c {
                continue;
            }
            let m = r.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
            if !m.is_finite() {
                continue;
            }
            let lse = m as f64 + r.iter().map(|x| ((x - m) as f64).exp()).sum::<f64>().max(1e-300).ln();
            total += lse - r[t as usize] as f64;
            count += 1;
        }
        let loss = if count == 0 { 0.0 } else { (total / count as f64) as f32 };
        self.push(vec![loss], vec![], Op::CrossEntropy { x, targets: targets.to_vec(), count }, self.need[x])
    }
    /// Mean squared error between two tensors of the same size.
    pub fn mse(&mut self, a: Id, b: Id) -> Id {
        let (va, vb) = (&self.vals[a], &self.vals[b]);
        assert_eq!(va.len(), vb.len());
        let s: f64 = va.iter().zip(vb.iter()).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let loss = (s / va.len().max(1) as f64) as f32;
        let need = self.need2(a, b);
        self.push(vec![loss], vec![], Op::Mse { a, b }, need)
    }
    /// Layer normalisation over the last dimension (weight and bias optional).
    pub fn layer_norm(&mut self, x: Id, w: Option<Id>, b: Option<Id>, eps: f32) -> Id {
        self.norm(x, w, b, eps, false, false)
    }
    /// RMS normalisation over the last dimension; `offset` scales by `1 + w` (Gemma).
    pub fn rms_norm(&mut self, x: Id, w: Option<Id>, eps: f32, offset: bool) -> Id {
        self.norm(x, w, None, eps, true, offset)
    }
    fn norm(&mut self, x: Id, w: Option<Id>, b: Option<Id>, eps: f32, rms: bool, offset: bool) -> Id {
        let width = *self.shapes[x].last().unwrap();
        let v = self.vals[x].clone();
        let rows = v.len() / width;
        let mut xhat = vec![0f32; v.len()];
        let mut rstd = vec![0f32; rows];
        let mut y = vec![0f32; v.len()];
        let wv = w.map(|w| self.vals[w].clone());
        let bv = b.map(|b| self.vals[b].clone());
        for r in 0..rows {
            let row = &v[r * width..(r + 1) * width];
            let mean = if rms { 0.0 } else { row.iter().map(|&a| a as f64).sum::<f64>() / width as f64 };
            let var = row.iter().map(|&a| (a as f64 - mean).powi(2)).sum::<f64>() / width as f64;
            let s = (1.0 / (var + eps as f64).sqrt()) as f32;
            rstd[r] = s;
            for i in 0..width {
                let h = (row[i] - mean as f32) * s;
                xhat[r * width + i] = h;
                let mut o = h;
                if let Some(wv) = &wv {
                    o *= if offset { 1.0 + wv[i] } else { wv[i] };
                }
                if let Some(bv) = &bv {
                    o += bv[i];
                }
                y[r * width + i] = o;
            }
        }
        let need = self.need[x] || w.is_some_and(|w| self.need[w]) || b.is_some_and(|b| self.need[b]);
        self.push(y, self.shapes[x].clone(), Op::Norm { x, w, b, rms, offset, xhat, rstd }, need)
    }

    /// Batch normalisation over channel axis 1 of `[N, C, ...]` (`nn.BatchNorm1d/2d`). In training
    /// mode (`self.training`) it normalises with the batch statistics (biased variance) and returns
    /// them as (mean, unbiased variance) for the caller's running averages; otherwise it uses the
    /// given running statistics and returns None.
    pub fn batch_norm(&mut self, x: Id, w: Option<Id>, b: Option<Id>, running_mean: &[f32], running_var: &[f32], eps: f32) -> (Id, Option<(Vec<f32>, Vec<f32>)>) {
        let shape = self.shapes[x].clone();
        let c = shape[1];
        let inner: usize = shape[2..].iter().product();
        let v = self.vals[x].clone();
        let n = shape[0];
        let m = n * inner;
        let ch = |i: usize| (i / inner) % c;
        let train = self.training;
        let (mean, var, stats) = if train {
            let mut mean = vec![0f64; c];
            for (i, &a) in v.iter().enumerate() {
                mean[ch(i)] += a as f64;
            }
            mean.iter_mut().for_each(|s| *s /= m as f64);
            let mut var = vec![0f64; c];
            for (i, &a) in v.iter().enumerate() {
                var[ch(i)] += (a as f64 - mean[ch(i)]).powi(2);
            }
            let unbiased: Vec<f32> = var.iter().map(|s| (s / (m.max(2) - 1) as f64) as f32).collect();
            var.iter_mut().for_each(|s| *s /= m as f64);
            let mf: Vec<f32> = mean.iter().map(|&a| a as f32).collect();
            (mean, var, Some((mf, unbiased)))
        } else {
            (running_mean.iter().map(|&a| a as f64).collect(), running_var.iter().map(|&a| a as f64).collect(), None)
        };
        let rstd: Vec<f32> = var.iter().map(|&s| (1.0 / (s + eps as f64).sqrt()) as f32).collect();
        let wv = w.map(|w| self.vals[w].clone());
        let bv = b.map(|b| self.vals[b].clone());
        let mut xhat = vec![0f32; v.len()];
        let mut y = vec![0f32; v.len()];
        for (i, &a) in v.iter().enumerate() {
            let k = ch(i);
            let h = (a - mean[k] as f32) * rstd[k];
            xhat[i] = h;
            y[i] = h * wv.as_ref().map_or(1.0, |w| w[k]) + bv.as_ref().map_or(0.0, |b| b[k]);
        }
        let need = self.need[x] || w.is_some_and(|w| self.need[w]) || b.is_some_and(|b| self.need[b]);
        (self.push(y, shape, Op::BatchNorm { x, w, b, xhat, rstd, c, inner, train }, need), stats)
    }

    // -----------------------------------------------------------------------------------------
    // Lookups and layout

    /// Rows of `table` (`[V, D]`) for each id; output shape `shape + [D]`.
    pub fn embedding(&mut self, table: Id, ids: &[usize], shape: &[usize]) -> Id {
        let d = self.shapes[table][1];
        let t = &self.vals[table];
        let mut y = Vec::with_capacity(ids.len() * d);
        for &i in ids {
            y.extend_from_slice(&t[i * d..(i + 1) * d]);
        }
        let mut s = shape.to_vec();
        s.push(d);
        self.push(y, s, Op::Embedding { table, ids: ids.to_vec() }, self.need[table])
    }
    pub fn reshape(&mut self, x: Id, shape: &[usize]) -> Id {
        assert_eq!(numel(shape), self.vals[x].len(), "reshape {:?} → {:?}", self.shapes[x], shape);
        let v = self.vals[x].clone();
        self.vals.push(v);
        self.shapes.push(shape.to_vec());
        self.ops.push(Op::Reshape(x));
        self.need.push(self.need[x]);
        self.param_of.push(None);
        self.vals.len() - 1
    }
    pub fn permute(&mut self, x: Id, perm: &[usize]) -> Id {
        let (y, shape) = permute_data(&self.vals[x], &self.shapes[x], perm);
        self.push(y, shape, Op::Permute { x, perm: perm.to_vec() }, self.need[x])
    }
    /// Swap the last two dimensions.
    pub fn transpose(&mut self, x: Id) -> Id {
        let r = self.shapes[x].len();
        let mut p: Vec<usize> = (0..r).collect();
        p.swap(r - 1, r - 2);
        self.permute(x, &p)
    }
    pub fn concat(&mut self, xs: &[Id], axis: usize) -> Id {
        let s0 = self.shapes[xs[0]].clone();
        let outer = numel(&s0[..axis]);
        let mut shape = s0.clone();
        shape[axis] = xs.iter().map(|&x| self.shapes[x][axis]).sum();
        let mut y = Vec::with_capacity(numel(&shape));
        for o in 0..outer {
            for &x in xs {
                let piece = self.vals[x].len() / outer;
                y.extend_from_slice(&self.vals[x][o * piece..(o + 1) * piece]);
            }
        }
        let need = xs.iter().any(|&x| self.need[x]);
        self.push(y, shape, Op::Concat { xs: xs.to_vec(), axis }, need)
    }
    pub fn slice(&mut self, x: Id, axis: usize, start: usize, len: usize) -> Id {
        let s = self.shapes[x].clone();
        assert!(start + len <= s[axis], "slice {start}+{len} past {:?} axis {axis}", s);
        let outer = numel(&s[..axis]);
        let inner = numel(&s[axis + 1..]);
        let v = &self.vals[x];
        let mut y = Vec::with_capacity(outer * len * inner);
        for o in 0..outer {
            let base = (o * s[axis] + start) * inner;
            y.extend_from_slice(&v[base..base + len * inner]);
        }
        let mut shape = s;
        shape[axis] = len;
        self.push(y, shape, Op::Slice { x, axis, start }, self.need[x])
    }
    /// Rows (first dimension) by index.
    pub fn gather(&mut self, x: Id, idx: &[usize]) -> Id {
        let s = self.shapes[x].clone();
        let inner = numel(&s[1..]);
        let v = &self.vals[x];
        let mut y = Vec::with_capacity(idx.len() * inner);
        for &i in idx {
            y.extend_from_slice(&v[i * inner..(i + 1) * inner]);
        }
        let mut shape = s;
        shape[0] = idx.len();
        self.push(y, shape, Op::Gather { x, idx: idx.to_vec() }, self.need[x])
    }
    pub fn dropout(&mut self, x: Id, p: f32) -> Id {
        if !self.training || p <= 0.0 {
            return x;
        }
        if p >= 1.0 {
            let n = self.vals[x].len();
            return self.push(vec![0.0; n], self.shapes[x].clone(), Op::Dropout { x, mask: vec![0.0; n] }, self.need[x]);
        }
        let keep = 1.0 / (1.0 - p);
        let mut mask = Vec::with_capacity(self.vals[x].len());
        for _ in 0..self.vals[x].len() {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            let u = (self.rng >> 40) as f32 / (1u64 << 24) as f32;
            mask.push(if u < p { 0.0 } else { keep });
        }
        let y = self.vals[x].iter().zip(&mask).map(|(a, m)| a * m).collect();
        self.push(y, self.shapes[x].clone(), Op::Dropout { x, mask }, self.need[x])
    }
    pub fn sum(&mut self, x: Id) -> Id {
        let s = self.vals[x].iter().map(|&v| v as f64).sum::<f64>() as f32;
        self.push(vec![s], vec![], Op::Sum(x), self.need[x])
    }
    pub fn mean(&mut self, x: Id) -> Id {
        let n = self.vals[x].len().max(1);
        let s = (self.vals[x].iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32;
        self.push(vec![s], vec![], Op::Mean(x), self.need[x])
    }
    /// Mean over one axis (the axis is removed).
    pub fn mean_axis(&mut self, x: Id, axis: usize) -> Id {
        let s = self.shapes[x].clone();
        let (outer, len, inner) = (numel(&s[..axis]), s[axis], numel(&s[axis + 1..]));
        let v = &self.vals[x];
        let mut y = vec![0f32; outer * inner];
        for o in 0..outer {
            for l in 0..len {
                for i in 0..inner {
                    y[o * inner + i] += v[(o * len + l) * inner + i];
                }
            }
        }
        y.iter_mut().for_each(|a| *a /= len.max(1) as f32);
        let mut shape = s;
        shape.remove(axis);
        self.push(y, shape, Op::MeanAxis { x, outer, len, inner }, self.need[x])
    }

    // -----------------------------------------------------------------------------------------
    // Convolution and pooling

    /// 2-D convolution, NCHW, PyTorch weight layout `[O, C/groups, KH, KW]`.
    pub fn conv2d(&mut self, x: Id, w: Id, b: Option<Id>, stride: (usize, usize), pad: (usize, usize), dil: (usize, usize), groups: usize) -> Id {
        let xs = self.shapes[x].clone();
        let ws = self.shapes[w].clone();
        assert_eq!(xs.len(), 4, "conv2d wants NCHW, got {xs:?}");
        assert_eq!(ws[1] * groups, xs[1], "conv2d: weight {ws:?} does not fit input {xs:?} with {groups} groups");
        let g = Geo::new(xs[0], xs[1], xs[2], xs[3], ws[0], (ws[2], ws[3]), stride, pad, dil, groups);
        let y = conv_forward(&self.vals[x], &self.vals[w], b.map(|b| &self.vals[b][..]), &g);
        let need = self.need[x] || self.need[w] || b.is_some_and(|b| self.need[b]);
        self.push(y, vec![g.n, g.o, g.oh, g.ow], Op::Conv { x, w, b, g }, need)
    }
    /// 1-D convolution, NCL, weight `[O, C/groups, K]`.
    pub fn conv1d(&mut self, x: Id, w: Id, b: Option<Id>, stride: usize, pad: usize, dil: usize, groups: usize) -> Id {
        let xs = self.shapes[x].clone();
        let ws = self.shapes[w].clone();
        let x4 = self.reshape(x, &[xs[0], xs[1], 1, xs[2]]);
        let w4 = self.reshape(w, &[ws[0], ws[1], 1, ws[2]]);
        let y = self.conv2d(x4, w4, b, (1, stride), (0, pad), (1, dil), groups);
        let ys = self.shapes[y].clone();
        self.reshape(y, &[ys[0], ys[1], ys[3]])
    }
    pub fn max_pool2d(&mut self, x: Id, k: usize, stride: usize, pad: usize) -> Id {
        let s = self.shapes[x].clone();
        let g = Geo::new(s[0], s[1], s[2], s[3], s[1], (k, k), (stride, stride), (pad, pad), (1, 1), 1);
        let v = &self.vals[x];
        let mut y = vec![0f32; g.n * g.c * g.oh * g.ow];
        let mut arg = vec![0u32; y.len()];
        for nc in 0..g.n * g.c {
            let plane = &v[nc * g.h * g.w..(nc + 1) * g.h * g.w];
            for oy in 0..g.oh {
                for ox in 0..g.ow {
                    let mut best = f32::NEG_INFINITY;
                    let mut at = 0usize;
                    for ky in 0..k {
                        for kx in 0..k {
                            let (iy, ix) = ((oy * stride + ky) as isize - pad as isize, (ox * stride + kx) as isize - pad as isize);
                            if iy < 0 || ix < 0 || iy >= g.h as isize || ix >= g.w as isize {
                                continue;
                            }
                            let p = iy as usize * g.w + ix as usize;
                            if plane[p] > best || best == f32::NEG_INFINITY {
                                best = plane[p];
                                at = p;
                            }
                        }
                    }
                    let o = nc * g.oh * g.ow + oy * g.ow + ox;
                    y[o] = best;
                    arg[o] = (nc * g.h * g.w + at) as u32;
                }
            }
        }
        self.push(y, vec![g.n, g.c, g.oh, g.ow], Op::MaxPool { x, arg }, self.need[x])
    }
    /// Average pooling without padding.
    pub fn avg_pool2d(&mut self, x: Id, k: usize, stride: usize) -> Id {
        let s = self.shapes[x].clone();
        let g = Geo::new(s[0], s[1], s[2], s[3], s[1], (k, k), (stride, stride), (0, 0), (1, 1), 1);
        let v = &self.vals[x];
        let mut y = vec![0f32; g.n * g.c * g.oh * g.ow];
        let inv = 1.0 / (k * k) as f32;
        for nc in 0..g.n * g.c {
            for oy in 0..g.oh {
                for ox in 0..g.ow {
                    let mut acc = 0.0;
                    for ky in 0..k {
                        for kx in 0..k {
                            acc += v[nc * g.h * g.w + (oy * stride + ky) * g.w + ox * stride + kx];
                        }
                    }
                    y[nc * g.oh * g.ow + oy * g.ow + ox] = acc * inv;
                }
            }
        }
        self.push(y, vec![g.n, g.c, g.oh, g.ow], Op::AvgPool { x, g }, self.need[x])
    }

    // -----------------------------------------------------------------------------------------
    // Attention

    /// Scaled dot-product attention. `q` is `[B, T, H·D]`, `k` and `v` are `[B, S, KV·D]`
    /// (grouped-query when KV < H). Causal masking aligns the last query with the last key.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&mut self, q: Id, k: Id, v: Id, heads: usize, kv_heads: usize, causal: bool, scale: Option<f32>) -> Id {
        self.attention_packed(q, k, v, heads, kv_heads, causal, scale, None)
    }

    /// Scaled dot-product attention with optional per-position `doc_ids` (`[T]`, `T == S`) for
    /// block-diagonal packed sequence masking so tokens never attend across document boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_packed(&mut self, q: Id, k: Id, v: Id, heads: usize, kv_heads: usize, causal: bool, scale: Option<f32>, doc_ids: Option<&[u32]>) -> Id {
        let qs = self.shapes[q].clone();
        let ks = self.shapes[k].clone();
        let (b, t, hd) = (qs[0], qs[1], qs[2]);
        let s = ks[1];
        let dim = hd / heads;
        assert_eq!(ks[2], kv_heads * dim, "attention: key width {} for {kv_heads} heads of {dim}", ks[2]);
        let doc_ids = doc_ids.filter(|d| d.len() == t && t == s).map(|d| Arc::new(d.to_vec()));
        let geo = AttnGeo { b, t, s, heads, kv_heads, dim, causal, scale: scale.unwrap_or(1.0 / (dim as f32).sqrt()), doc_ids };
        let need = (self.need[q] || self.need[k] || self.need[v]) && !self.no_grad;
        let (y, probs) = attn_forward(&self.vals[q], &self.vals[k], &self.vals[v], &geo, need);
        self.push(y, qs, Op::Attention { q, k, v, geo, probs }, need)
    }

    /// Rotary positions on `x` (`[B, T, H·D]`), positions `start..start + T`, rotating `rot`
    /// dimensions of each head with the given inverse frequencies.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&mut self, x: Id, heads: usize, rot: usize, inv_freq: &[f64], scaling: f32, start: usize, style: RopeStyle) -> Id {
        let t = self.shapes[x][1];
        let positions: Vec<usize> = (start..start + t).collect();
        self.rope_positions(x, heads, rot, inv_freq, scaling, &positions, style)
    }

    /// Rotary positions on `x` (`[B, T, H·D]`) with explicit per-token `positions` (`[T]`),
    /// supporting per-document position resets in packed sequences.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_positions(&mut self, x: Id, heads: usize, rot: usize, inv_freq: &[f64], scaling: f32, positions: &[usize], style: RopeStyle) -> Id {
        let s = self.shapes[x].clone();
        let (t, hd) = (s[1], s[2]);
        assert_eq!(positions.len(), t, "rope_positions: {} positions for sequence length {t}", positions.len());
        let dim = hd / heads;
        let half = rot / 2;
        let mut cos = vec![0f32; t * half];
        let mut sin = vec![0f32; t * half];
        for (p, &pos) in positions.iter().enumerate() {
            for i in 0..half {
                let a = pos as f64 * inv_freq[i];
                cos[p * half + i] = a.cos() as f32 * scaling;
                sin[p * half + i] = a.sin() as f32 * scaling;
            }
        }
        let (cos, sin) = (Arc::new(cos), Arc::new(sin));
        let mut y = self.vals[x].to_vec();
        rope_apply(&mut y, t, heads, dim, rot, &cos, &sin, style, false);
        self.push(y, s, Op::Rope { x, cos, sin, heads, dim, rot, style }, self.need[x])
    }

    // -----------------------------------------------------------------------------------------
    // Backward

    /// Gradients of the scalar `loss` with respect to every node that needs one.
    pub fn backward(&self, loss: Id) -> Grads {
        self.backward_with(loss, vec![1.0])
    }

    /// Back-propagates a given output gradient `seed` from node `out`.
    pub fn backward_with(&self, out: Id, seed: Vec<f32>) -> Grads {
        let n = self.vals.len();
        let mut g: Vec<Option<Vec<f32>>> = (0..n).map(|_| None).collect();
        g[out] = Some(seed);
        for id in (0..=out).rev() {
            if !self.need[id] {
                continue;
            }
            let Some(gy) = g[id].take() else { continue };
            self.back_one(id, &gy, &mut g);
            if matches!(self.ops[id], Op::Leaf) {
                g[id] = Some(gy);
            }
        }
        Grads(g)
    }

    fn acc<'g>(&self, g: &'g mut [Option<Vec<f32>>], id: Id) -> Option<&'g mut Vec<f32>> {
        if !self.need[id] {
            return None;
        }
        let len = self.vals[id].len();
        Some(g[id].get_or_insert_with(|| vec![0f32; len]))
    }

    fn back_one(&self, id: Id, gy: &[f32], g: &mut [Option<Vec<f32>>]) {
        let y = &self.vals[id];
        match &self.ops[id] {
            Op::Leaf => {}
            Op::Add(a, b) | Op::Sub(a, b) => {
                let sign = if matches!(self.ops[id], Op::Sub(..)) { -1.0 } else { 1.0 };
                if let Some(ga) = self.acc(g, *a) {
                    ga.iter_mut().zip(gy).for_each(|(x, d)| *x += d);
                }
                if let Some(gb) = self.acc(g, *b) {
                    let n = gb.len();
                    for (i, d) in gy.iter().enumerate() {
                        gb[i % n] += sign * d;
                    }
                }
            }
            Op::Mul(a, b) => {
                let (va, vb) = (self.vals[*a].clone(), self.vals[*b].clone());
                let n = vb.len();
                if let Some(ga) = self.acc(g, *a) {
                    for (i, d) in gy.iter().enumerate() {
                        ga[i] += d * vb[i % n];
                    }
                }
                if let Some(gb) = self.acc(g, *b) {
                    for (i, d) in gy.iter().enumerate() {
                        gb[i % n] += d * va[i];
                    }
                }
            }
            Op::Scale(a, c) => {
                if let Some(ga) = self.acc(g, *a) {
                    ga.iter_mut().zip(gy).for_each(|(x, d)| *x += d * c);
                }
            }
            Op::AddScalar(a) | Op::Reshape(a) => {
                if let Some(ga) = self.acc(g, *a) {
                    ga.iter_mut().zip(gy).for_each(|(x, d)| *x += d);
                }
            }
            Op::Act(a, f) => {
                let x = self.vals[*a].clone();
                if let Some(ga) = self.acc(g, *a) {
                    for i in 0..gy.len() {
                        ga[i] += gy[i] * f.d(x[i], y[i]);
                    }
                }
            }
            Op::Linear { x, w, b, rows, inp, out } => {
                let (xv, wv) = (self.vals[*x].clone(), self.vals[*w].clone());
                if let Some(gx) = self.acc(g, *x) {
                    sgemm(false, false, *rows, *inp, *out, 1.0, gy, &wv, 1.0, gx);
                }
                if let Some(gw) = self.acc(g, *w) {
                    sgemm(true, false, *out, *inp, *rows, 1.0, gy, &xv, 1.0, gw);
                }
                if let Some(b) = b {
                    if let Some(gb) = self.acc(g, *b) {
                        for r in gy.chunks(*out) {
                            gb.iter_mut().zip(r).for_each(|(x, d)| *x += d);
                        }
                    }
                }
            }
            Op::Frozen { x, lin, rows } => {
                if let Some(gx) = self.acc(g, *x) {
                    frozen_back(lin, gy, *rows, gx);
                }
            }
            Op::MatMul { a, b, batch, bb, m, k, n } => {
                let (va, vb) = (self.vals[*a].clone(), self.vals[*b].clone());
                let (m, k, n) = (*m, *k, *n);
                if let Some(ga) = self.acc(g, *a) {
                    for i in 0..*batch {
                        let bo = if *bb { i * k * n } else { 0 };
                        sgemm(false, true, m, k, n, 1.0, &gy[i * m * n..(i + 1) * m * n], &vb[bo..bo + k * n], 1.0, &mut ga[i * m * k..(i + 1) * m * k]);
                    }
                }
                if let Some(gb) = self.acc(g, *b) {
                    for i in 0..*batch {
                        let bo = if *bb { i * k * n } else { 0 };
                        sgemm(true, false, k, n, m, 1.0, &va[i * m * k..(i + 1) * m * k], &gy[i * m * n..(i + 1) * m * n], 1.0, &mut gb[bo..bo + k * n]);
                    }
                }
            }
            Op::Softmax(x) => {
                let w = *self.shapes[id].last().unwrap();
                if let Some(gx) = self.acc(g, *x) {
                    for ((gr, yr), dr) in gx.chunks_mut(w).zip(y.chunks(w)).zip(gy.chunks(w)) {
                        let dot: f32 = yr.iter().zip(dr).map(|(a, b)| a * b).sum();
                        for i in 0..w {
                            gr[i] += yr[i] * (dr[i] - dot);
                        }
                    }
                }
            }
            Op::LogSoftmax(x) => {
                let w = *self.shapes[id].last().unwrap();
                if let Some(gx) = self.acc(g, *x) {
                    for ((gr, yr), dr) in gx.chunks_mut(w).zip(y.chunks(w)).zip(gy.chunks(w)) {
                        let s: f32 = dr.iter().sum();
                        for i in 0..w {
                            gr[i] += dr[i] - yr[i].exp() * s;
                        }
                    }
                }
            }
            Op::CrossEntropy { x, targets, count } => {
                let c = *self.shapes[*x].last().unwrap();
                let xv = self.vals[*x].clone();
                if let Some(gx) = self.acc(g, *x) {
                    if *count == 0 {
                        return;
                    }
                    let k = gy[0] / *count as f32;
                    for ((gr, r), &t) in gx.chunks_mut(c).zip(xv.chunks(c)).zip(targets) {
                        if t < 0 || (t as usize) >= c {
                            continue;
                        }
                        let m = r.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
                        if !m.is_finite() {
                            continue;
                        }
                        let z: f32 = r.iter().map(|v| (v - m).exp()).sum();
                        if z <= 0.0 || !z.is_finite() {
                            continue;
                        }
                        for i in 0..c {
                            gr[i] += k * ((r[i] - m).exp() / z - if i == t as usize { 1.0 } else { 0.0 });
                        }
                    }
                }
            }
            Op::Mse { a, b } => {
                let (va, vb) = (self.vals[*a].clone(), self.vals[*b].clone());
                let k = 2.0 * gy[0] / va.len().max(1) as f32;
                if let Some(ga) = self.acc(g, *a) {
                    for i in 0..va.len() {
                        ga[i] += k * (va[i] - vb[i]);
                    }
                }
                if let Some(gb) = self.acc(g, *b) {
                    for i in 0..va.len() {
                        gb[i] -= k * (va[i] - vb[i]);
                    }
                }
            }
            Op::Norm { x, w, b, rms, offset, xhat, rstd } => {
                let width = *self.shapes[id].last().unwrap();
                let wv = w.map(|w| self.vals[w].clone());
                if let Some(w) = w {
                    if let Some(gw) = self.acc(g, *w) {
                        for (dr, hr) in gy.chunks(width).zip(xhat.chunks(width)) {
                            for i in 0..width {
                                gw[i] += dr[i] * hr[i];
                            }
                        }
                    }
                }
                if let Some(b) = b {
                    if let Some(gb) = self.acc(g, *b) {
                        for dr in gy.chunks(width) {
                            gb.iter_mut().zip(dr).for_each(|(x, d)| *x += d);
                        }
                    }
                }
                if let Some(gx) = self.acc(g, *x) {
                    let mut dh = vec![0f32; width];
                    for (r, ((gr, dr), hr)) in gx.chunks_mut(width).zip(gy.chunks(width)).zip(xhat.chunks(width)).enumerate() {
                        for i in 0..width {
                            dh[i] = dr[i] * wv.as_ref().map_or(1.0, |w| if *offset { 1.0 + w[i] } else { w[i] });
                        }
                        let mdh = if *rms { 0.0 } else { dh.iter().map(|&a| a as f64).sum::<f64>() / width as f64 };
                        let mdhx = dh.iter().zip(hr).map(|(a, b)| (a * b) as f64).sum::<f64>() / width as f64;
                        for i in 0..width {
                            gr[i] += rstd[r] * (dh[i] - mdh as f32 - hr[i] * mdhx as f32);
                        }
                    }
                }
            }
            Op::BatchNorm { x, w, b, xhat, rstd, c, inner, train } => {
                let (c, inner) = (*c, *inner);
                let ch = |i: usize| (i / inner) % c;
                let wv = w.map(|w| self.vals[w].clone());
                let mut sdy = vec![0f64; c];
                let mut sdyx = vec![0f64; c];
                for (i, &d) in gy.iter().enumerate() {
                    sdy[ch(i)] += d as f64;
                    sdyx[ch(i)] += (d * xhat[i]) as f64;
                }
                if let Some(w) = w {
                    if let Some(gw) = self.acc(g, *w) {
                        gw.iter_mut().zip(&sdyx).for_each(|(a, s)| *a += *s as f32);
                    }
                }
                if let Some(b) = b {
                    if let Some(gb) = self.acc(g, *b) {
                        gb.iter_mut().zip(&sdy).for_each(|(a, s)| *a += *s as f32);
                    }
                }
                if let Some(gx) = self.acc(g, *x) {
                    let m = (gy.len() / c) as f64;
                    let wk = |k: usize| wv.as_ref().map_or(1.0, |w| w[k]);
                    for (i, d) in gy.iter().enumerate() {
                        let k = ch(i);
                        let dh = d * wk(k);
                        gx[i] += if *train {
                            // dxhat sums are the dy sums scaled by the (per-channel) weight.
                            let (s1, s2) = (sdy[k] * wk(k) as f64, sdyx[k] * wk(k) as f64);
                            rstd[k] * (dh - (s1 / m) as f32 - xhat[i] * (s2 / m) as f32)
                        } else {
                            dh * rstd[k]
                        };
                    }
                }
            }
            Op::Embedding { table, ids } => {
                let d = self.shapes[*table][1];
                if let Some(gt) = self.acc(g, *table) {
                    for (j, &i) in ids.iter().enumerate() {
                        for c in 0..d {
                            gt[i * d + c] += gy[j * d + c];
                        }
                    }
                }
            }
            Op::Conv { x, w, b, g: geo } => {
                let (xv, wv) = (self.vals[*x].clone(), self.vals[*w].clone());
                let want_x = self.need[*x];
                let want_w = self.need[*w];
                let (dx, dw) = conv_backward(&xv, &wv, gy, geo, want_x, want_w);
                if let (Some(gx), Some(dx)) = (self.acc(g, *x), dx) {
                    gx.iter_mut().zip(&dx).for_each(|(a, b)| *a += b);
                }
                if let (Some(gw), Some(dw)) = (self.acc(g, *w), dw) {
                    gw.iter_mut().zip(&dw).for_each(|(a, b)| *a += b);
                }
                if let Some(b) = b {
                    if let Some(gb) = self.acc(g, *b) {
                        let plane = geo.oh * geo.ow;
                        for n in 0..geo.n {
                            for o in 0..geo.o {
                                gb[o] += gy[(n * geo.o + o) * plane..(n * geo.o + o + 1) * plane].iter().sum::<f32>();
                            }
                        }
                    }
                }
            }
            Op::MaxPool { x, arg } => {
                if let Some(gx) = self.acc(g, *x) {
                    for (d, &a) in gy.iter().zip(arg) {
                        gx[a as usize] += d;
                    }
                }
            }
            Op::AvgPool { x, g: geo } => {
                if let Some(gx) = self.acc(g, *x) {
                    let inv = 1.0 / (geo.kh * geo.kw) as f32;
                    for nc in 0..geo.n * geo.c {
                        for oy in 0..geo.oh {
                            for ox in 0..geo.ow {
                                let d = gy[nc * geo.oh * geo.ow + oy * geo.ow + ox] * inv;
                                for ky in 0..geo.kh {
                                    for kx in 0..geo.kw {
                                        gx[nc * geo.h * geo.w + (oy * geo.sh + ky) * geo.w + ox * geo.sw + kx] += d;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Op::Permute { x, perm } => {
                let mut inv = vec![0; perm.len()];
                for (i, &p) in perm.iter().enumerate() {
                    inv[p] = i;
                }
                let (back, _) = permute_data(gy, &self.shapes[id], &inv);
                if let Some(gx) = self.acc(g, *x) {
                    gx.iter_mut().zip(&back).for_each(|(a, b)| *a += b);
                }
            }
            Op::Concat { xs, axis } => {
                let outer = numel(&self.shapes[id][..*axis]);
                let total = gy.len() / outer;
                let mut off = 0;
                for &x in xs {
                    let piece = self.vals[x].len() / outer;
                    if let Some(gx) = self.acc(g, x) {
                        for o in 0..outer {
                            for i in 0..piece {
                                gx[o * piece + i] += gy[o * total + off + i];
                            }
                        }
                    }
                    off += piece;
                }
            }
            Op::Slice { x, axis, start } => {
                let s = self.shapes[*x].clone();
                let outer = numel(&s[..*axis]);
                let inner = numel(&s[axis + 1..]);
                let len = self.shapes[id][*axis];
                if let Some(gx) = self.acc(g, *x) {
                    for o in 0..outer {
                        let base = (o * s[*axis] + start) * inner;
                        for i in 0..len * inner {
                            gx[base + i] += gy[o * len * inner + i];
                        }
                    }
                }
            }
            Op::Gather { x, idx } => {
                let inner = numel(&self.shapes[*x][1..]);
                if let Some(gx) = self.acc(g, *x) {
                    for (j, &i) in idx.iter().enumerate() {
                        for c in 0..inner {
                            gx[i * inner + c] += gy[j * inner + c];
                        }
                    }
                }
            }
            Op::Dropout { x, mask } => {
                if let Some(gx) = self.acc(g, *x) {
                    for i in 0..gy.len() {
                        gx[i] += gy[i] * mask[i];
                    }
                }
            }
            Op::Attention { q, k, v, geo, probs } => {
                let (qv, kv, vv) = (self.vals[*q].clone(), self.vals[*k].clone(), self.vals[*v].clone());
                let (dq, dk, dv) = attn_backward(&qv, &kv, &vv, probs, gy, geo);
                if let Some(gq) = self.acc(g, *q) {
                    gq.iter_mut().zip(&dq).for_each(|(a, b)| *a += b);
                }
                if let Some(gk) = self.acc(g, *k) {
                    gk.iter_mut().zip(&dk).for_each(|(a, b)| *a += b);
                }
                if let Some(gv) = self.acc(g, *v) {
                    gv.iter_mut().zip(&dv).for_each(|(a, b)| *a += b);
                }
            }
            Op::Rope { x, cos, sin, heads, dim, rot, style } => {
                let t = self.shapes[id][1];
                let mut back = gy.to_vec();
                rope_apply(&mut back, t, *heads, *dim, *rot, cos, sin, *style, true);
                if let Some(gx) = self.acc(g, *x) {
                    gx.iter_mut().zip(&back).for_each(|(a, b)| *a += b);
                }
            }
            Op::Sum(x) => {
                if let Some(gx) = self.acc(g, *x) {
                    gx.iter_mut().for_each(|a| *a += gy[0]);
                }
            }
            Op::Mean(x) => {
                if let Some(gx) = self.acc(g, *x) {
                    let k = gy[0] / gx.len().max(1) as f32;
                    gx.iter_mut().for_each(|a| *a += k);
                }
            }
            Op::MeanAxis { x, outer, len, inner } => {
                if let Some(gx) = self.acc(g, *x) {
                    let k = 1.0 / (*len).max(1) as f32;
                    for o in 0..*outer {
                        for l in 0..*len {
                            for i in 0..*inner {
                                gx[(o * len + l) * inner + i] += gy[o * inner + i] * k;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn softmax_row(r: &mut [f32]) {
    if r.is_empty() {
        return;
    }
    let m = r.iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        r.fill(0.0);
        return;
    }
    let mut s = 0.0;
    for v in r.iter_mut() {
        *v = if v.is_finite() { (*v - m).exp() } else { 0.0 };
        s += *v;
    }
    if s > 0.0 && s.is_finite() {
        r.iter_mut().for_each(|v| *v /= s);
    } else {
        r.fill(0.0);
    }
}

/// Permute the axes of a row-major tensor.
pub fn permute_data(v: &[f32], shape: &[usize], perm: &[usize]) -> (Vec<f32>, Vec<usize>) {
    let r = shape.len();
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let mut strides = vec![1usize; r];
    for i in (0..r.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let src_strides: Vec<usize> = perm.iter().map(|&p| strides[p]).collect();
    let n = v.len();
    let mut y = Vec::with_capacity(n);
    let mut idx = vec![0usize; r];
    let mut off = 0usize;
    for _ in 0..n {
        y.push(v[off]);
        for d in (0..r).rev() {
            idx[d] += 1;
            off += src_strides[d];
            if idx[d] < out_shape[d] {
                break;
            }
            off -= src_strides[d] * idx[d];
            idx[d] = 0;
        }
    }
    (y, out_shape)
}

/// `dx += dy · W` for an engine matrix, rows decoded in blocks with a reused scratch buffer.
fn frozen_back(lin: &Linear, gy: &[f32], rows: usize, gx: &mut [f32]) {
    let (out, inp) = (lin.rows, lin.cols);
    const BLOCK: usize = 256;
    let mut w = vec![0f32; BLOCK * inp];
    let mut d = vec![0f32; rows * BLOCK];
    let mut scratch = Vec::new();
    let mut r0 = 0;
    while r0 < out {
        let ch = BLOCK.min(out - r0);
        lin.rows_into(r0, ch, &mut scratch, &mut w[..ch * inp]);
        for t in 0..rows {
            d[t * ch..(t + 1) * ch].copy_from_slice(&gy[t * out + r0..t * out + r0 + ch]);
        }
        sgemm(false, false, rows, inp, ch, 1.0, &d[..rows * ch], &w[..ch * inp], 1.0, gx);
        r0 += ch;
    }
}

fn im2col(x: &[f32], g: &Geo, cg: usize, col: &mut [f32]) {
    // x: one sample's channels of one group [cg, h, w]; col: [cg·kh·kw, oh·ow]
    let plane = g.oh * g.ow;
    for c in 0..cg {
        for ky in 0..g.kh {
            for kx in 0..g.kw {
                let row = (c * g.kh + ky) * g.kw + kx;
                let dst = &mut col[row * plane..(row + 1) * plane];
                for oy in 0..g.oh {
                    let iy = (oy * g.sh + ky * g.dh) as isize - g.ph as isize;
                    for ox in 0..g.ow {
                        let ix = (ox * g.sw + kx * g.dw) as isize - g.pw as isize;
                        dst[oy * g.ow + ox] = if iy < 0 || ix < 0 || iy >= g.h as isize || ix >= g.w as isize { 0.0 } else { x[(c * g.h + iy as usize) * g.w + ix as usize] };
                    }
                }
            }
        }
    }
}

fn col2im(col: &[f32], g: &Geo, cg: usize, dx: &mut [f32]) {
    let plane = g.oh * g.ow;
    for c in 0..cg {
        for ky in 0..g.kh {
            for kx in 0..g.kw {
                let row = (c * g.kh + ky) * g.kw + kx;
                let src = &col[row * plane..(row + 1) * plane];
                for oy in 0..g.oh {
                    let iy = (oy * g.sh + ky * g.dh) as isize - g.ph as isize;
                    if iy < 0 || iy >= g.h as isize {
                        continue;
                    }
                    for ox in 0..g.ow {
                        let ix = (ox * g.sw + kx * g.dw) as isize - g.pw as isize;
                        if ix >= 0 && ix < g.w as isize {
                            dx[(c * g.h + iy as usize) * g.w + ix as usize] += src[oy * g.ow + ox];
                        }
                    }
                }
            }
        }
    }
}

fn conv_forward(x: &[f32], w: &[f32], b: Option<&[f32]>, g: &Geo) -> Vec<f32> {
    let (cg, og) = (g.c / g.groups, g.o / g.groups);
    let kk = cg * g.kh * g.kw;
    let plane = g.oh * g.ow;
    let mut y = vec![0f32; g.n * g.o * plane];
    let per = |n: usize, yn: &mut [f32]| {
        let mut col = vec![0f32; kk * plane];
        for gi in 0..g.groups {
            let xs = &x[(n * g.c + gi * cg) * g.h * g.w..(n * g.c + (gi + 1) * cg) * g.h * g.w];
            im2col(xs, g, cg, &mut col);
            sgemm(false, false, og, plane, kk, 1.0, &w[gi * og * kk..(gi + 1) * og * kk], &col, 0.0, &mut yn[gi * og * plane..(gi + 1) * og * plane]);
        }
        if let Some(b) = b {
            for o in 0..g.o {
                yn[o * plane..(o + 1) * plane].iter_mut().for_each(|v| *v += b[o]);
            }
        }
    };
    par_samples(&mut y, g.n, g.o * plane, per);
    y
}

/// Runs `f(sample, out_chunk)` over samples on a few threads.
fn par_samples(y: &mut [f32], n: usize, each: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    if n == 0 || each == 0 {
        return;
    }
    let workers = crate::linear::threads().clamp(1, 8).min(n.max(1));
    if workers <= 1 || n < 2 {
        for (i, c) in y.chunks_mut(each).enumerate() {
            f(i, c);
        }
        return;
    }
    let per = n.div_ceil(workers);
    std::thread::scope(|s| {
        for (wi, block) in y.chunks_mut(per * each).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, c) in block.chunks_mut(each).enumerate() {
                    f(wi * per + j, c);
                }
            });
        }
    });
}

fn conv_backward(x: &[f32], w: &[f32], gy: &[f32], g: &Geo, want_x: bool, want_w: bool) -> (Option<Vec<f32>>, Option<Vec<f32>>) {
    let (cg, og) = (g.c / g.groups, g.o / g.groups);
    let kk = cg * g.kh * g.kw;
    let plane = g.oh * g.ow;
    let mut dx = if want_x { Some(vec![0f32; x.len()]) } else { None };
    let workers = crate::linear::threads().clamp(1, 8).min(g.n.max(1));
    let per = g.n.div_ceil(workers);
    // Weight gradients per worker, summed after.
    let mut dws: Vec<Vec<f32>> = (0..workers).map(|_| if want_w { vec![0f32; w.len()] } else { Vec::new() }).collect();
    {
        let mut dx_chunks: Vec<Option<&mut [f32]>> = match dx.as_mut() {
            Some(d) => d.chunks_mut(per * g.c * g.h * g.w).map(Some).collect(),
            None => (0..workers).map(|_| None).collect(),
        };
        while dx_chunks.len() < workers {
            dx_chunks.push(None);
        }
        std::thread::scope(|s| {
            for (wi, (dw, dxc)) in dws.iter_mut().zip(dx_chunks).enumerate() {
                s.spawn(move || {
                    let mut col = vec![0f32; kk * plane];
                    let mut dcol = vec![0f32; kk * plane];
                    let mut dxc = dxc;
                    for n in wi * per..((wi + 1) * per).min(g.n) {
                        for gi in 0..g.groups {
                            let dyg = &gy[(n * g.o + gi * og) * plane..(n * g.o + (gi + 1) * og) * plane];
                            if want_w {
                                let xs = &x[(n * g.c + gi * cg) * g.h * g.w..(n * g.c + (gi + 1) * cg) * g.h * g.w];
                                im2col(xs, g, cg, &mut col);
                                sgemm(false, true, og, kk, plane, 1.0, dyg, &col, 1.0, &mut dw[gi * og * kk..(gi + 1) * og * kk]);
                            }
                            if let Some(d) = dxc.as_deref_mut() {
                                sgemm(true, false, kk, plane, og, 1.0, &w[gi * og * kk..(gi + 1) * og * kk], dyg, 0.0, &mut dcol);
                                let local = n - wi * per;
                                let base = (local * g.c + gi * cg) * g.h * g.w;
                                col2im(&dcol, g, cg, &mut d[base..base + cg * g.h * g.w]);
                            }
                        }
                    }
                });
            }
        });
    }
    let dw = if want_w {
        let mut acc = vec![0f32; w.len()];
        for d in &dws {
            acc.iter_mut().zip(d).for_each(|(a, b)| *a += b);
        }
        Some(acc)
    } else {
        None
    };
    (dx, dw)
}

fn head_rows(src: &[f32], b: usize, t: usize, width: usize, h: usize, dim: usize, out: &mut [f32]) {
    for i in 0..t {
        let o = (b * t + i) * width + h * dim;
        out[i * dim..(i + 1) * dim].copy_from_slice(&src[o..o + dim]);
    }
}

fn attn_forward(q: &[f32], k: &[f32], v: &[f32], g: &AttnGeo, save_probs: bool) -> (Vec<f32>, Vec<f32>) {
    let (t, s, d) = (g.t, g.s, g.dim);
    let (qw, kw) = (g.heads * d, g.kv_heads * d);
    let mut y = vec![0f32; g.b * t * qw];
    let mut probs = if save_probs { vec![0f32; g.b * g.heads * t * s] } else { Vec::new() };
    let mut head_p = if save_probs { Vec::new() } else { vec![0f32; t * s] };
    let group = g.heads / g.kv_heads;
    let mut qh = vec![0f32; t * d];
    let mut kh = vec![0f32; s * d];
    let mut vh = vec![0f32; s * d];
    let mut oh = vec![0f32; t * d];
    let docs = g.doc_ids.as_deref();
    for b in 0..g.b {
        for h in 0..g.heads {
            let kvh = h / group;
            head_rows(q, b, t, qw, h, d, &mut qh);
            head_rows(k, b, s, kw, kvh, d, &mut kh);
            head_rows(v, b, s, kw, kvh, d, &mut vh);
            let p: &mut [f32] = if save_probs {
                &mut probs[(b * g.heads + h) * t * s..(b * g.heads + h + 1) * t * s]
            } else {
                &mut head_p
            };
            sgemm(false, true, t, s, d, g.scale, &qh, &kh, 0.0, p);
            for i in 0..t {
                let row = &mut p[i * s..(i + 1) * s];
                if g.causal {
                    let last = (i + s).saturating_sub(t);
                    row.iter_mut().skip(last + 1).for_each(|x| *x = f32::NEG_INFINITY);
                }
                if let Some(dids) = docs {
                    let di = dids[i];
                    for (j, x) in row.iter_mut().enumerate() {
                        if dids[j] != di {
                            *x = f32::NEG_INFINITY;
                        }
                    }
                }
                softmax_row(row);
            }
            sgemm(false, false, t, d, s, 1.0, p, &vh, 0.0, &mut oh);
            for i in 0..t {
                let o = (b * t + i) * qw + h * d;
                y[o..o + d].copy_from_slice(&oh[i * d..(i + 1) * d]);
            }
        }
    }
    (y, probs)
}

fn attn_backward(q: &[f32], k: &[f32], v: &[f32], probs: &[f32], gy: &[f32], g: &AttnGeo) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (t, s, d) = (g.t, g.s, g.dim);
    let (qw, kw) = (g.heads * d, g.kv_heads * d);
    let group = g.heads / g.kv_heads;
    let (mut dq, mut dk, mut dv) = (vec![0f32; q.len()], vec![0f32; k.len()], vec![0f32; v.len()]);
    let mut qh = vec![0f32; t * d];
    let mut kh = vec![0f32; s * d];
    let mut vh = vec![0f32; s * d];
    let mut doh = vec![0f32; t * d];
    let mut dp = vec![0f32; t * s];
    let mut dqh = vec![0f32; t * d];
    let mut dkh = vec![0f32; s * d];
    let mut dvh = vec![0f32; s * d];
    for b in 0..g.b {
        for h in 0..g.heads {
            let kvh = h / group;
            head_rows(q, b, t, qw, h, d, &mut qh);
            head_rows(k, b, s, kw, kvh, d, &mut kh);
            head_rows(v, b, s, kw, kvh, d, &mut vh);
            head_rows(gy, b, t, qw, h, d, &mut doh);
            let p = &probs[(b * g.heads + h) * t * s..(b * g.heads + h + 1) * t * s];
            sgemm(true, false, s, d, t, 1.0, p, &doh, 0.0, &mut dvh);
            sgemm(false, true, t, s, d, 1.0, &doh, &vh, 0.0, &mut dp);
            for i in 0..t {
                let pr = &p[i * s..(i + 1) * s];
                let dr = &mut dp[i * s..(i + 1) * s];
                let dot: f32 = pr.iter().zip(dr.iter()).map(|(a, b)| a * b).sum();
                for j in 0..s {
                    dr[j] = pr[j] * (dr[j] - dot);
                }
            }
            sgemm(false, false, t, d, s, g.scale, &dp, &kh, 0.0, &mut dqh);
            sgemm(true, false, s, d, t, g.scale, &dp, &qh, 0.0, &mut dkh);
            for i in 0..t {
                let o = (b * t + i) * qw + h * d;
                dq[o..o + d].iter_mut().zip(&dqh[i * d..(i + 1) * d]).for_each(|(a, b)| *a += b);
            }
            for j in 0..s {
                let o = (b * s + j) * kw + kvh * d;
                dk[o..o + d].iter_mut().zip(&dkh[j * d..(j + 1) * d]).for_each(|(a, b)| *a += b);
                dv[o..o + d].iter_mut().zip(&dvh[j * d..(j + 1) * d]).for_each(|(a, b)| *a += b);
            }
        }
    }
    (dq, dk, dv)
}

#[allow(clippy::too_many_arguments)]
fn rope_apply(x: &mut [f32], t: usize, heads: usize, dim: usize, rot: usize, cos: &[f32], sin: &[f32], style: RopeStyle, inverse: bool) {
    let half = rot / 2;
    let width = heads * dim;
    for (row, v) in x.chunks_mut(width).enumerate() {
        let p = row % t;
        for h in 0..heads {
            let hv = &mut v[h * dim..h * dim + rot];
            for i in 0..half {
                let (c, mut s) = (cos[p * half + i], sin[p * half + i]);
                if inverse {
                    s = -s;
                }
                let (a_at, b_at) = match style {
                    RopeStyle::Half => (i, i + half),
                    RopeStyle::Interleaved => (2 * i, 2 * i + 1),
                };
                let (a, b) = (hv[a_at], hv[b_at]);
                hv[a_at] = a * c - b * s;
                hv[b_at] = b * c + a * s;
            }
        }
    }
}
