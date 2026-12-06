//! Quantised operators. Values stay f32 (every 8-bit, 16-bit and int32 value fits exactly); the
//! element type of each zero point says where results saturate. Integer products are summed in f64
//! so they come out exact, then rescaled the way onnxruntime does (a float multiplier, rounding half
//! to even).

use super::{ops, Node, Scope, Tensor};
use modeldive_core::{bail, Error, Result};

/// The range of an integer element type.
fn range(dtype: &str) -> (f32, f32) {
    match dtype {
        "int8" => (-128.0, 127.0),
        "uint16" => (0.0, 65535.0),
        "int16" => (-32768.0, 32767.0),
        "int32" => (-2147483648.0, 2147483647.0),
        "uint32" => (0.0, 4294967295.0),
        "int4" => (-8.0, 7.0),
        "uint4" => (0.0, 15.0),
        _ => (0.0, 255.0),
    }
}

/// The type a quantised output takes: its zero point's, else `output_dtype`, else uint8.
fn out_type<'a>(node: &Node, zp_input: usize, scope: &'a Scope) -> &'a str {
    if let Some(d) = node.inputs.get(zp_input).filter(|n| !n.is_empty()).and_then(|n| scope.dtype(n)) {
        return d;
    }
    match node.int("output_dtype", 0) {
        3 => "int8",
        4 => "uint16",
        5 => "int16",
        6 => "int32",
        21 => "uint4",
        22 => "int4",
        _ => "uint8",
    }
}

/// A scale or zero point: one value, or one per slice along `axis` of `shape`.
struct PerAxis<'a> {
    values: &'a [f32],
    inner: usize,
    n: usize,
}

impl<'a> PerAxis<'a> {
    fn new(t: Option<&'a Tensor>, shape: &[usize], axis: i64, default: &'a [f32]) -> Result<PerAxis<'a>> {
        let values = t.map_or(default, |t| t.data.as_slice());
        if values.len() <= 1 {
            return Ok(PerAxis { values, inner: 1, n: 1 });
        }
        let ax = ops::axis(axis, shape.len())?;
        if shape[ax] != values.len() {
            bail!("a per-axis scale of {} values does not fit axis {ax} of {:?}", values.len(), shape);
        }
        Ok(PerAxis { values, inner: shape[ax + 1..].iter().product(), n: values.len() })
    }
    fn at(&self, i: usize) -> f32 {
        if self.n == 1 {
            self.values.first().copied().unwrap_or(0.0)
        } else {
            self.values[(i / self.inner) % self.n]
        }
    }
}

const ZERO: [f32; 1] = [0.0];
const ONE: [f32; 1] = [1.0];

pub fn quantize(x: &Tensor, scale: &Tensor, zp: Option<&Tensor>, axis: i64, dtype: &str) -> Result<Tensor> {
    let s = PerAxis::new(Some(scale), &x.shape, axis, &ONE)?;
    let z = PerAxis::new(zp, &x.shape, axis, &ZERO)?;
    let (lo, hi) = range(dtype);
    let data = x.data.iter().enumerate().map(|(i, &v)| ((v / s.at(i)).round_ties_even() + z.at(i)).clamp(lo, hi)).collect();
    Ok(Tensor::new(x.shape.clone(), data))
}

pub fn dequantize(x: &Tensor, scale: &Tensor, zp: Option<&Tensor>, axis: i64) -> Result<Tensor> {
    let s = PerAxis::new(Some(scale), &x.shape, axis, &ONE)?;
    let z = PerAxis::new(zp, &x.shape, axis, &ZERO)?;
    let data = x.data.iter().enumerate().map(|(i, &v)| (v - z.at(i)) * s.at(i)).collect();
    Ok(Tensor::new(x.shape.clone(), data))
}

/// Blocked (de)quantisation: along `axis`, every `block_size` values share one scale (and zero
/// point); the scale has the input's shape with that axis divided into blocks.
fn blocked(x: &Tensor, scale: &Tensor, zp: Option<&Tensor>, node: &Node, f: impl Fn(f32, f32, f32) -> f32) -> Result<Tensor> {
    let ax = ops::axis(node.int("axis", 1), x.shape.len())?;
    let block = node.int("block_size", 1).max(1) as usize;
    let n = x.shape[ax];
    let nb = n.div_ceil(block);
    if scale.shape.len() != x.shape.len() || scale.shape[ax] != nb {
        bail!("{}: a blocked scale of shape {:?} does not fit {:?} in blocks of {block}", node.name, scale.shape, x.shape);
    }
    let inner: usize = x.shape[ax + 1..].iter().product();
    let data = x
        .data
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (outer, a, k) = (i / (n * inner), (i / inner) % n, i % inner);
            let j = (outer * nb + a / block) * inner + k;
            f(v, scale.data[j], zp.map_or(0.0, |z| z.data[j]))
        })
        .collect();
    Ok(Tensor::new(x.shape.clone(), data))
}

/// `x - zero point` (scalar or per slice along `axis`), as exact whole numbers.
fn centred(x: &Tensor, zp: Option<&Tensor>, axis: i64) -> Result<Tensor> {
    let z = PerAxis::new(zp, &x.shape, axis, &ZERO)?;
    Ok(Tensor::new(x.shape.clone(), x.data.iter().enumerate().map(|(i, &v)| v - z.at(i)).collect()))
}

/// Integer accumulators back to the output type: `round(acc · multiplier) + zero point`, clamped.
/// The multiplier is per slice along `axis` of the accumulator (per output channel).
fn requantize(acc: Tensor, multiplier: &[f32], axis: usize, zp: f32, dtype: &str) -> Tensor {
    let (lo, hi) = range(dtype);
    let inner: usize = acc.shape[axis + 1..].iter().product();
    let n = acc.shape.get(axis).copied().unwrap_or(1);
    let data = acc
        .data
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let m = if multiplier.len() == 1 { multiplier[0] } else { multiplier[(i / inner.max(1)) % n] };
            ((v * m).round_ties_even() + zp).clamp(lo, hi)
        })
        .collect();
    Tensor::new(acc.shape, data)
}

fn scalar(t: Option<&Tensor>, default: f32) -> f32 {
    t.and_then(|t| t.data.first().copied()).unwrap_or(default)
}

/// Dequantise inputs (value, scale, zero point) triples starting at `at`.
fn deq(ins: &[Option<&Tensor>], at: usize, node: &Node) -> Result<Tensor> {
    dequantize(ops::input(ins, at, node)?, ops::input(ins, at + 1, node)?, ops::optional(ins, at + 2), 1)
}

pub fn eval(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Option<Vec<Tensor>>> {
    let x = || ops::input(ins, 0, node);
    let one = |t: Tensor| Ok(Some(vec![t]));
    match node.op.as_str() {
        "QuantizeLinear" => {
            let dtype = out_type(node, 2, scope);
            if node.int("block_size", 0) > 0 {
                let (lo, hi) = range(dtype);
                return one(blocked(x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2), node, |v, s, z| ((v / s).round_ties_even() + z).clamp(lo, hi))?);
            }
            one(quantize(x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2), node.int("axis", 1), dtype)?)
        }
        "DequantizeLinear" => {
            if node.int("block_size", 0) > 0 {
                return one(blocked(x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2), node, |v, s, z| (v - z) * s)?);
            }
            one(dequantize(x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2), node.int("axis", 1))?)
        }
        "DynamicQuantizeLinear" => {
            let x = x()?;
            let lo = x.data.iter().cloned().fold(0f32, f32::min);
            let hi = x.data.iter().cloned().fold(0f32, f32::max);
            let scale = (hi - lo) / 255.0;
            let scale = if scale == 0.0 { 1.0 } else { scale };
            let zp = (-lo / scale).round_ties_even().clamp(0.0, 255.0);
            let y = Tensor::new(x.shape.clone(), x.data.iter().map(|v| ((v / scale).round_ties_even() + zp).clamp(0.0, 255.0)).collect());
            Ok(Some(vec![y, Tensor::scalar(scale), Tensor::scalar(zp)]))
        }
        "QLinearConv" => {
            let xs = scalar(ops::optional(ins, 1), 1.0);
            let xq = centred(x()?, ops::optional(ins, 2), 1)?;
            let w = ops::input(ins, 3, node)?;
            let ws = ops::input(ins, 4, node)?;
            let wq = centred(w, ops::optional(ins, 5), 0)?;
            let ys = scalar(ops::optional(ins, 6), 1.0);
            let yz = scalar(ops::optional(ins, 7), 0.0);
            let acc = ops::precise(|| ops::conv(node, &xq, &wq, ops::optional(ins, 8)))?;
            let mult: Vec<f32> = ws.data.iter().map(|&s| xs * s / ys).collect();
            one(requantize(acc, &mult, 1, yz, out_type(node, 7, scope)))
        }
        "ConvInteger" => {
            let xq = centred(x()?, ops::optional(ins, 2), 1)?;
            let wq = centred(ops::input(ins, 1, node)?, ops::optional(ins, 3), 0)?;
            one(ops::precise(|| ops::conv(node, &xq, &wq, None))?)
        }
        "MatMulInteger" => {
            let a = x()?;
            let aq = centred(a, ops::optional(ins, 2), a.shape.len() as i64 - 2)?;
            let b = ops::input(ins, 1, node)?;
            let bq = centred(b, ops::optional(ins, 3), -1)?;
            one(ops::precise(|| ops::matmul(&aq, &bq))?)
        }
        "QLinearMatMul" => {
            let a = x()?;
            let as_ = scalar(ops::optional(ins, 1), 1.0);
            let aq = centred(a, ops::optional(ins, 2), a.shape.len() as i64 - 2)?;
            let b = ops::input(ins, 3, node)?;
            let bs = ops::input(ins, 4, node)?;
            let bq = centred(b, ops::optional(ins, 5), -1)?;
            let ys = scalar(ops::optional(ins, 6), 1.0);
            let yz = scalar(ops::optional(ins, 7), 0.0);
            let acc = ops::precise(|| ops::matmul(&aq, &bq))?;
            let mult: Vec<f32> = bs.data.iter().map(|&s| as_ * s / ys).collect();
            let last = acc.shape.len().saturating_sub(1);
            one(requantize(acc, &mult, last, yz, out_type(node, 7, scope)))
        }
        "QGemm" => {
            // com.microsoft: A, a_scale, a_zp, B, b_scale, b_zp, C (int32), y_scale, y_zp.
            let a = centred(x()?, ops::optional(ins, 2), 0)?;
            let as_ = scalar(ops::optional(ins, 1), 1.0);
            let tb = node.int("transB", 0) == 1;
            let b = ops::input(ins, 3, node)?;
            let bs = ops::input(ins, 4, node)?;
            let bq = centred(b, ops::optional(ins, 5), if tb { 0 } else { 1 })?;
            let mut plain = node.clone();
            plain.attrs.insert("beta", 1.0);
            let acc = ops::precise(|| ops::gemm_op(&plain, &a, &bq, ops::optional(ins, 6)))?;
            let alpha = node.float("alpha", 1.0);
            match ops::optional(ins, 7) {
                Some(ys) => {
                    let ys = ys.data[0];
                    let mult: Vec<f32> = bs.data.iter().map(|&s| alpha * as_ * s / ys).collect();
                    one(requantize(acc, &mult, 1, scalar(ops::optional(ins, 8), 0.0), out_type(node, 8, scope)))
                }
                None => {
                    let n = acc.shape[1];
                    let data = acc.data.iter().enumerate().map(|(i, v)| v * alpha * as_ * if bs.data.len() == 1 { bs.data[0] } else { bs.data[i % n] }).collect();
                    one(Tensor::new(acc.shape.clone(), data))
                }
            }
        }
        // com.microsoft element-wise and pooling ops: dequantise, run the float op, quantise back.
        "QLinearAdd" | "QLinearMul" => {
            let a = deq(ins, 0, node)?;
            let b = deq(ins, 3, node)?;
            let f: fn(f32, f32) -> f32 = if node.op == "QLinearAdd" { |a, b| a + b } else { |a, b| a * b };
            let y = ops::binary(&a, &b, f)?;
            one(quantize(&y, ops::input(ins, 6, node)?, ops::optional(ins, 7), 1, out_type(node, 7, scope))?)
        }
        "QLinearGlobalAveragePool" | "QLinearAveragePool" | "QLinearSigmoid" | "QLinearLeakyRelu" | "QLinearSoftmax" => {
            let mut xf = deq(ins, 0, node)?;
            let channels_last = node.int("channels_last", 0) == 1 && xf.shape.len() >= 3;
            if channels_last {
                let r = xf.shape.len();
                let mut perm: Vec<usize> = vec![0, r - 1];
                perm.extend(1..r - 1);
                xf = ops::transpose(&xf, &perm);
            }
            let y = match node.op.as_str() {
                "QLinearGlobalAveragePool" => ops::global_pool(&xf, false),
                "QLinearAveragePool" => ops::pool(node, &xf, false)?,
                "QLinearSigmoid" => Tensor::new(xf.shape.clone(), xf.data.iter().map(|&v| ops::sigmoid(v)).collect()),
                "QLinearLeakyRelu" => {
                    let a = node.float("alpha", 0.01);
                    Tensor::new(xf.shape.clone(), xf.data.iter().map(|&v| if v < 0.0 { a * v } else { v }).collect())
                }
                _ => {
                    let ax = ops::axis(node.int("axis", -1), xf.shape.len())?;
                    ops::softmax(&xf, ax, false)
                }
            };
            let y = if channels_last {
                let r = y.shape.len();
                let mut perm: Vec<usize> = vec![0];
                perm.extend(2..r);
                perm.push(1);
                ops::transpose(&y, &perm)
            } else {
                y
            };
            one(quantize(&y, ops::input(ins, 3, node)?, ops::optional(ins, 4), 1, out_type(node, 4, scope))?)
        }
        "QLinearConcat" => {
            // Y_scale, Y_zp, then (X, scale, zp) triples.
            let mut parts = Vec::new();
            let mut i = 2;
            while i + 2 < ins.len() + 1 && ops::optional(ins, i).is_some() {
                parts.push(deq(ins, i, node)?);
                i += 3;
            }
            if parts.is_empty() {
                return Err(Error::new(format!("{} (QLinearConcat) has no inputs", node.name)));
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            let ax = ops::axis(node.int("axis", 0), refs[0].shape.len())?;
            let y = ops::concat(&refs, ax)?;
            one(quantize(&y, ops::input(ins, 0, node)?, ops::optional(ins, 1), 1, out_type(node, 1, scope))?)
        }
        _ => Ok(None),
    }
}
