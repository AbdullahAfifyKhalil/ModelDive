//! More operators: 3-D convolution and pooling (on [N, C, D, H, W]), Einsum, and the indexing,
//! sorting, normalisation and sampling operators exporters commonly emit.

use super::{ops, Node, Tensor};
use modeldive_core::{bail, obj, Error, Json, Result};

pub fn eval(node: &Node, ins: &[Option<&Tensor>], opset: i64) -> Result<Option<Vec<Tensor>>> {
    let x = || ops::input(ins, 0, node);
    let one = |t: Tensor| Ok(Some(vec![t]));
    let rank5 = ins.first().copied().flatten().is_some_and(|t| t.shape.len() == 5);
    match node.op.as_str() {
        "Conv" if rank5 => one(conv3d(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?),
        "ConvTranspose" if rank5 => one(conv_transpose3d(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?),
        "MaxPool" if rank5 => {
            let (y, idx) = pool3d_with_indices(node, x()?, true)?;
            Ok(Some(vec![y, idx]))
        }
        "AveragePool" if rank5 => one(pool3d(node, x()?, false)?),
        // com.microsoft fused operators (onnxruntime's transformer optimiser emits these).
        "FastGelu" | "BiasGelu" | "QuickGelu" => {
            let x = x()?;
            let x = match ops::optional(ins, 1) {
                Some(b) => ops::binary(x, b, |a, b| a + b)?,
                None => x.clone(),
            };
            let alpha = node.float("alpha", 1.702);
            let f = |v: f32| match node.op.as_str() {
                "FastGelu" => 0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh()),
                "BiasGelu" => 0.5 * v * (1.0 + crate::ops::erf(v / std::f32::consts::SQRT_2)),
                _ => v / (1.0 + (-alpha * v).exp()),
            };
            one(Tensor::new(x.shape.clone(), x.data.iter().map(|&v| f(v)).collect()))
        }
        "SkipLayerNormalization" | "SkipSimplifiedLayerNormalization" => {
            let mut sum = ops::binary(x()?, ops::input(ins, 1, node)?, |a, b| a + b)?;
            let bias_at = if node.op == "SkipLayerNormalization" { 4 } else { 3 };
            if let Some(b) = ops::optional(ins, bias_at) {
                sum = ops::binary(&sum, b, |a, b| a + b)?;
            }
            let eps = node.float("epsilon", 1e-12);
            let ax = sum.shape.len() - 1;
            let y = if node.op == "SkipLayerNormalization" {
                ops::layer_norm(&sum, ops::optional(ins, 2), ops::optional(ins, 3), ax, eps)
            } else {
                // RMS norm: x / sqrt(mean(x²) + eps) · gamma
                let d = *sum.shape.last().unwrap_or(&1);
                let g = ops::optional(ins, 2);
                let mut out = sum.data.clone();
                for row in out.chunks_mut(d.max(1)) {
                    let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
                    for (j, v) in row.iter_mut().enumerate() {
                        *v *= inv * g.map_or(1.0, |g| g.data[j % g.data.len()]);
                    }
                }
                Tensor::new(sum.shape.clone(), out)
            };
            Ok(Some(vec![y, Tensor::default(), Tensor::default(), sum]))
        }
        "FusedConv" | "FusedGemm" | "NhwcFusedConv" => {
            let nhwc = node.op == "NhwcFusedConv";
            let mut y = if node.op == "FusedConv" {
                ops::conv(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?
            } else if nhwc {
                // com.microsoft::NhwcFusedConv takes NHWC X and Y, while W stays OIHW [C_out, C_in/g, kH, kW].
                let x_nchw = ops::transpose(x()?, &[0, 3, 1, 2]);
                ops::conv(node, &x_nchw, ops::input(ins, 1, node)?, ops::optional(ins, 2))?
            } else {
                ops::gemm_op(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?
            };
            if node.op == "FusedConv" || nhwc {
                if let Some(z) = ops::optional(ins, 3) {
                    let z_nchw = if nhwc { ops::transpose(z, &[0, 3, 1, 2]) } else { z.clone() };
                    y = ops::binary(&y, &z_nchw, |a, b| a + b)?;
                }
            }
            let params = node.floats("activation_params").unwrap_or_default();
            let act = node.str("activation").unwrap_or("").to_string();
            let p0 = params.first().copied();
            let f = |v: f32| -> f32 {
                match act.as_str() {
                    "Relu" => v.max(0.0),
                    "Sigmoid" => 1.0 / (1.0 + (-v).exp()),
                    "Tanh" => v.tanh(),
                    "LeakyRelu" => if v >= 0.0 { v } else { p0.unwrap_or(node.float("activation_alpha", 0.01)) * v },
                    "Clip" => v.clamp(p0.unwrap_or(f32::MIN), params.get(1).copied().unwrap_or(f32::MAX)),
                    "HardSigmoid" => (p0.unwrap_or(0.2) * v + params.get(1).copied().unwrap_or(0.5)).clamp(0.0, 1.0),
                    _ => v,
                }
            };
            if !matches!(act.as_str(), "" | "Relu" | "Sigmoid" | "Tanh" | "LeakyRelu" | "Clip" | "HardSigmoid") {
                bail!("{} ({}): activation {act} is not supported", node.name, node.op);
            }
            y.data.iter_mut().for_each(|v| *v = f(*v));
            if nhwc {
                y = ops::transpose(&y, &[0, 2, 3, 1]);
            }
            one(y)
        }
        "FusedMatMul" => {
            let prep = |t: &Tensor, trans: bool, trans_batch: bool| -> Tensor {
                let mut cur = t.clone();
                let r = cur.shape.len();
                if trans_batch && r >= 3 {
                    let mut p: Vec<usize> = (0..r).collect();
                    p.swap(0, r - 2);
                    cur = ops::transpose(&cur, &p);
                }
                if trans && r >= 2 {
                    let mut p: Vec<usize> = (0..r).collect();
                    p.swap(r - 2, r - 1);
                    cur = ops::transpose(&cur, &p);
                }
                cur
            };
            let a = prep(x()?, node.int("transA", 0) != 0, node.int("transBatchA", 0) != 0);
            let b = prep(ops::input(ins, 1, node)?, node.int("transB", 0) != 0, node.int("transBatchB", 0) != 0);
            let mut y = ops::matmul(&a, &b)?;
            let alpha = node.float("alpha", 1.0);
            if alpha != 1.0 {
                y.data.iter_mut().for_each(|v| *v *= alpha);
            }
            one(y)
        }
        "MnnRaster" => one(mnn_raster(node, ins)?),
        "TfLookupTableFind" => one(tf_lookup_table_find(node, ins)?),
        "TfStringToHashBucketFast" => one(tf_string_hash_fast(node, x()?)?),
        "TfStringToHashBucketStrong" => one(tf_string_hash_strong(node, x()?)?),
        "TfStringLower" => one(tf_string_lower(node, x()?)?),
        "TfStringStrip" => one(tf_string_strip(x()?)?),
        "TfStringJoin" => one(tf_string_join(node, ins)?),
        "TfStringSplit" => Ok(Some(tf_string_split(node, ins)?)),
        "AdaptivePool" => one(adaptive_pool(x()?, &node.ints("output_size").unwrap_or_default(), node.int("max", 0) == 1)),
        "LpPool" => one(lp_pool(node, x()?)?),
        "PixelUnshuffle" => one(pixel_unshuffle(x()?, node.int("blocksize", 2).max(1) as usize)?),
        "Einsum" => {
            let parts: Vec<&Tensor> = (0..ins.len()).map(|i| ops::input(ins, i, node)).collect::<Result<_>>()?;
            one(einsum(node.str("equation").unwrap_or(""), &parts)?)
        }
        "TopK" => {
            let x = x()?;
            let k = match ops::optional(ins, 1) {
                Some(t) => t.data.first().copied().unwrap_or(0.0).max(0.0) as usize,
                None => node.int("k", 1) as usize,
            };
            let (v, i) = topk(x, k, ops::axis(node.int("axis", -1), x.shape.len())?, node.int("largest", 1) == 1)?;
            Ok(Some(vec![v, i]))
        }
        "NonMaxSuppression" => one(nms(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2), ops::optional(ins, 3), ops::optional(ins, 4))?),
        "GatherElements" => {
            let x = x()?;
            one(gather_elements(x, ops::input(ins, 1, node)?, ops::axis(node.int("axis", 0), x.shape.len())?)?)
        }
        "ScatterElements" | "Scatter" => {
            let x = x()?;
            one(scatter_elements(x, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?, ops::axis(node.int("axis", 0), x.shape.len())?, node.str("reduction").unwrap_or("none"))?)
        }
        "GatherND" => one(gather_nd(x()?, ops::input(ins, 1, node)?, node.int("batch_dims", 0) as usize)?),
        "ScatterND" => one(scatter_nd(x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?, node.str("reduction").unwrap_or("none"))?),
        "CumSum" => {
            let x = x()?;
            let ax = ops::axis(ops::input(ins, 1, node)?.data.first().copied().unwrap_or(0.0) as i64, x.shape.len())?;
            one(cumsum(x, ax, node.int("exclusive", 0) == 1, node.int("reverse", 0) == 1))
        }
        "Trilu" => {
            let x = x()?;
            if x.shape.len() < 2 {
                bail!("{} (Trilu): expects rank >= 2, got {:?}", node.name, x.shape);
            }
            let k = ops::optional(ins, 1).and_then(|t| t.data.first().copied()).map_or(0, |v| v as i64);
            one(trilu(x, k, node.int("upper", 1) == 1))
        }
        "GroupNormalization" => one(group_norm(x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?, node.int("num_groups", 1) as usize, node.float("epsilon", 1e-5))?),
        "MeanVarianceNormalization" => {
            let x = x()?;
            let axes: Vec<usize> = node.ints("axes").unwrap_or_else(|| vec![0, 2, 3]).into_iter().map(|a| ops::axis(a, x.shape.len())).collect::<Result<_>>()?;
            let mean = ops::reduce(x, &axes, true, ops::Reduce::Mean);
            let centred = ops::binary(x, &mean, |a, b| a - b)?;
            let var = ops::reduce(&centred, &axes, true, ops::Reduce::SumSquare);
            let count = axes.iter().map(|&a| x.shape[a]).product::<usize>() as f32;
            one(ops::binary(&centred, &var, |a, v| a / ((v / count).sqrt() + 1e-9))?)
        }
        "LpNormalization" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", -1), x.shape.len())?;
            let p = node.int("p", 2);
            let norm = if p == 1 { ops::reduce(&Tensor::new(x.shape.clone(), x.data.iter().map(|v| v.abs()).collect()), &[ax], true, ops::Reduce::Sum) } else { ops::reduce(x, &[ax], true, ops::Reduce::L2) };
            one(ops::binary(x, &norm, |a, n| if n == 0.0 { 0.0 } else { a / n })?)
        }
        "LRN" => one(lrn(node, x()?)?),
        "GridSample" => one(grid_sample(node, x()?, ops::input(ins, 1, node)?)?),
        // A TensorFlow TensorList as a tensor (list along axis 0): set item `i`, growing the list.
        "ListSetItem" => {
            let list = x()?;
            let i = ops::input(ins, 1, node)?.data.first().copied().unwrap_or(0.0);
            let item = ops::input(ins, 2, node)?;
            if !(0.0..1e9).contains(&i) {
                bail!("{}: list index {i}", node.name);
            }
            let i = i as usize;
            let inner = item.numel();
            let (mut shape, mut data) = if list.numel() == 0 {
                (std::iter::once(0).chain(item.shape.iter().copied()).collect::<Vec<usize>>(), Vec::new())
            } else {
                if list.shape.get(1..) != Some(&item.shape[..]) {
                    bail!("{}: an item of shape {:?} in a list of {:?}", node.name, item.shape, list.shape);
                }
                (list.shape.clone(), list.data.clone())
            };
            if i >= shape[0] {
                shape[0] = i + 1;
                ops::checked_numel(&shape, "ListSetItem")?;
                data.resize(shape[0] * inner, 0.0);
            }
            data[i * inner..(i + 1) * inner].copy_from_slice(&item.data);
            one(Tensor::new(shape, data))
        }
        "OneHot" => {
            let idx = x()?;
            let depth = ops::input(ins, 1, node)?.data.first().copied().unwrap_or(0.0).max(0.0) as usize;
            let values = ops::input(ins, 2, node)?;
            let (off, on) = (values.data.first().copied().unwrap_or(0.0), values.data.get(1).copied().unwrap_or(1.0));
            one(one_hot(idx, depth, off, on, node.int("axis", -1))?)
        }
        "NonZero" => {
            let x = x()?;
            let st = ops::strides(&x.shape);
            let hits: Vec<usize> = (0..x.numel()).filter(|&i| x.data[i] != 0.0).collect();
            let r = x.shape.len().max(1);
            let mut data = vec![0f32; r * hits.len()];
            for (j, &i) in hits.iter().enumerate() {
                for d in 0..x.shape.len() {
                    data[d * hits.len() + j] = ((i / st[d]) % x.shape[d]) as f32;
                }
            }
            one(Tensor::new(vec![r, hits.len()], data))
        }
        "Hardmax" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", -1), x.shape.len())?;
            let best = ops::argmax(x, ax, true, false, false);
            let inner: usize = x.shape[ax + 1..].iter().product();
            let n = x.shape[ax];
            let data = (0..x.numel()).map(|i| {
                let (outer, rest) = (i / (n * inner), i % inner);
                (((i / inner) % n) as f32 == best.data[outer * inner + rest]) as u8 as f32
            }).collect();
            one(Tensor::new(x.shape.clone(), data))
        }
        "ReduceL1" | "ReduceLogSum" | "ReduceLogSumExp" => {
            let x = x()?;
            let rank = x.shape.len();
            let raw = if opset >= 18 || ops::optional(ins, 1).is_some() { ops::optional(ins, 1).map(Tensor::ints) } else { node.ints("axes") };
            let axes: Vec<usize> = match raw {
                Some(a) if !a.is_empty() => a.into_iter().map(|v| ops::axis(v, rank)).collect::<Result<_>>()?,
                _ if node.int("noop_with_empty_axes", 0) == 1 => return one(x.clone()),
                _ => (0..rank).collect(),
            };
            let keep = node.int("keepdims", 1) == 1;
            one(match node.op.as_str() {
                "ReduceL1" => ops::reduce(&Tensor::new(x.shape.clone(), x.data.iter().map(|v| v.abs()).collect()), &axes, keep, ops::Reduce::Sum),
                "ReduceLogSum" => {
                    let s = ops::reduce(x, &axes, keep, ops::Reduce::Sum);
                    Tensor::new(s.shape.clone(), s.data.iter().map(|v| v.ln()).collect())
                }
                _ => {
                    let m = ops::reduce(x, &axes, true, ops::Reduce::Max);
                    let e = ops::binary(x, &m, |a, b| (a - b).exp())?;
                    let s = ops::reduce(&e, &axes, true, ops::Reduce::Sum);
                    let y = ops::binary(&s, &m, |s, m| s.ln() + m)?;
                    if keep { y } else { ops::reduce(&y, &axes, false, ops::Reduce::Max) }
                }
            })
        }
        "Shrink" => {
            let (l, b) = (node.float("lambd", 0.5), node.float("bias", 0.0));
            let x = x()?;
            one(Tensor::new(x.shape.clone(), x.data.iter().map(|&v| if v < -l { v + b } else if v > l { v - b } else { 0.0 }).collect()))
        }
        "EyeLike" => {
            let x = x()?;
            let (r, c) = (x.shape.first().copied().unwrap_or(1), x.shape.get(1).copied().unwrap_or(1));
            let k = node.int("k", 0);
            one(Tensor::new(x.shape.clone(), (0..r * c).map(|i| ((i % c) as i64 - (i / c) as i64 == k) as u8 as f32).collect()))
        }
        "Compress" => {
            let x = x()?;
            let cond = ops::input(ins, 1, node)?;
            let keep: Vec<usize> = cond.data.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, _)| i).collect();
            match node.attrs.get("axis").and_then(Json::as_i64) {
                None => one(Tensor::new(vec![keep.len()], keep.iter().filter(|&&i| i < x.numel()).map(|&i| x.data[i]).collect())),
                Some(a) => {
                    let ax = ops::axis(a, x.shape.len())?;
                    let idx = Tensor::new(vec![keep.len()], keep.iter().filter(|&&i| i < x.shape[ax]).map(|&i| i as f32).collect());
                    one(ops::gather(x, &idx, ax)?)
                }
            }
        }
        "Swish" => {
            let a = node.float("alpha", 1.0);
            let x = x()?;
            one(Tensor::new(x.shape.clone(), x.data.iter().map(|&v| v * ops::sigmoid(a * v)).collect()))
        }
        "IsInf" => {
            let (neg, pos) = (node.int("detect_negative", 1) == 1, node.int("detect_positive", 1) == 1);
            let x = x()?;
            one(Tensor::new(x.shape.clone(), x.data.iter().map(|&v| ((v == f32::INFINITY && pos) || (v == f32::NEG_INFINITY && neg)) as u8 as f32).collect()))
        }
        "Tan" | "Asin" | "Acos" | "Atan" | "Sinh" | "Cosh" | "Asinh" | "Acosh" | "Atanh" => {
            let f: fn(f32) -> f32 = match node.op.as_str() {
                "Tan" => f32::tan,
                "Asin" => f32::asin,
                "Acos" => f32::acos,
                "Atan" => f32::atan,
                "Sinh" => f32::sinh,
                "Cosh" => f32::cosh,
                "Asinh" => f32::asinh,
                "Acosh" => f32::acosh,
                _ => f32::atanh,
            };
            let x = x()?;
            one(Tensor::new(x.shape.clone(), x.data.iter().map(|&v| f(v)).collect()))
        }
        "BitShift" => {
            let right = node.str("direction") == Some("RIGHT");
            one(ops::binary(x()?, ops::input(ins, 1, node)?, if right { |a: f32, b: f32| ((a as u64) >> (b as u64)) as f32 } else { |a: f32, b: f32| ((a as u64) << (b as u64)) as f32 })?)
        }
        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------------
// 3-D convolution and pooling: [N, C, D, H, W]

fn triple(node: &Node, key: &str, default: usize) -> [usize; 3] {
    match node.ints(key) {
        Some(v) if v.len() >= 3 => [v[0].max(0) as usize, v[1].max(0) as usize, v[2].max(0) as usize],
        _ => [default; 3],
    }
}

/// Begin and end padding per spatial axis (d, h, w), from `pads` or `auto_pad`.
fn pads3(node: &Node, k: [usize; 3], s: [usize; 3], d: [usize; 3], input: [usize; 3]) -> [usize; 6] {
    let mut p = match node.ints("pads") {
        Some(v) if v.len() >= 6 => [v[0], v[1], v[2], v[3], v[4], v[5]].map(|x| x.max(0) as usize),
        _ => [0; 6],
    };
    let auto = node.str("auto_pad").unwrap_or("NOTSET");
    if auto == "SAME_UPPER" || auto == "SAME_LOWER" {
        for a in 0..3 {
            let out = input[a].div_ceil(s[a]);
            let total = ((out.saturating_sub(1)) * s[a] + d[a] * (k[a] - 1) + 1).saturating_sub(input[a]);
            let small = total / 2;
            let (b, e) = if auto == "SAME_UPPER" { (small, total - small) } else { (total - small, small) };
            p[a] = b;
            p[a + 3] = e;
        }
    } else if auto == "VALID" {
        p = [0; 6];
    }
    p
}

/// Depth slice `i` of a [N, C, D, H, W] tensor, as [N, C, H, W].
fn depth_slice(x: &Tensor, i: usize) -> Tensor {
    let (n, c, d, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3], x.shape[4]);
    let plane = h * w;
    let mut data = Vec::with_capacity(n * c * plane);
    for b in 0..n * c {
        data.extend_from_slice(&x.data[(b * d + i) * plane..(b * d + i + 1) * plane]);
    }
    Tensor::new(vec![n, c, h, w], data)
}

/// Add a [N, M, H, W] result into depth `o` of a [N, M, D, H, W] buffer.
fn add_depth(out: &mut [f32], y: &Tensor, depth: usize, o: usize) {
    let plane = y.shape[2] * y.shape[3];
    for (bm, chunk) in y.data.chunks(plane).enumerate() {
        let dst = &mut out[(bm * depth + o) * plane..(bm * depth + o + 1) * plane];
        for (a, b) in dst.iter_mut().zip(chunk) {
            *a += b;
        }
    }
}

fn add_bias(out: &mut [f32], bias: Option<&Tensor>, n: usize, m: usize) {
    if let Some(b) = bias {
        let per = out.len() / (n * m).max(1);
        for (i, chunk) in out.chunks_mut(per.max(1)).enumerate() {
            let v = b.data[i % m];
            chunk.iter_mut().for_each(|x| *x += v);
        }
    }
}

/// 3-D convolution as a sum of 2-D convolutions: each output depth adds up the input depths its
/// kernel covers, each convolved with that depth's slice of the kernel.
pub fn conv3d(node: &Node, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if w.shape.len() != 5 {
        bail!("{} (Conv): 5-D input needs 5-D weights, got {:?}", node.name, w.shape);
    }
    let (n, dd, h, wd) = (x.shape[0], x.shape[2], x.shape[3], x.shape[4]);
    let (m, kd) = (w.shape[0], w.shape[2]);
    let k = [kd, w.shape[3], w.shape[4]];
    let s = triple(node, "strides", 1);
    let dl = triple(node, "dilations", 1);
    let p = pads3(node, k, s, dl, [dd, h, wd]);
    let od = (dd + p[0] + p[3]).checked_sub(dl[0] * (kd - 1) + 1).map(|v| v / s[0] + 1).ok_or_else(|| Error::new(format!("{} (Conv): the kernel is deeper than the padded input", node.name)))?;
    let flat = Node::new(&node.name, "Conv", &[], &[], obj! {
        "strides" => vec![s[1] as i64, s[2] as i64],
        "dilations" => vec![dl[1] as i64, dl[2] as i64],
        "pads" => vec![p[1] as i64, p[2] as i64, p[4] as i64, p[5] as i64],
        "group" => node.int("group", 1),
    });
    let kernels: Vec<Tensor> = (0..kd).map(|i| depth_slice(w, i)).collect();
    let slices: Vec<Tensor> = (0..dd).map(|i| depth_slice(x, i)).collect();
    let mut out: Vec<f32> = Vec::new();
    let mut plane = (0, 0);
    for o in 0..od {
        for (kk, kernel) in kernels.iter().enumerate() {
            let i = (o * s[0] + kk * dl[0]) as isize - p[0] as isize;
            if i < 0 || i >= dd as isize {
                continue;
            }
            let y = ops::conv(&flat, &slices[i as usize], kernel, None)?;
            if out.is_empty() {
                plane = (y.shape[2], y.shape[3]);
                out = vec![0f32; n * m * od * plane.0 * plane.1];
            }
            add_depth(&mut out, &y, od, o);
        }
    }
    if out.is_empty() {
        // No output depth saw any input (all padding): work out the plane size once.
        let y = ops::conv(&flat, &slices[0], &kernels[0], None)?;
        plane = (y.shape[2], y.shape[3]);
        out = vec![0f32; n * m * od * plane.0 * plane.1];
    }
    add_bias(&mut out, bias, n, m);
    Ok(Tensor::new(vec![n, m, od, plane.0, plane.1], out))
}

pub fn conv_transpose3d(node: &Node, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if w.shape.len() != 5 {
        bail!("{} (ConvTranspose): 5-D input needs 5-D weights, got {:?}", node.name, w.shape);
    }
    let (n, dd, h, wd) = (x.shape[0], x.shape[2], x.shape[3], x.shape[4]);
    let groups = node.int("group", 1).max(1) as usize;
    let m = w.shape[1] * groups;
    let kd = w.shape[2];
    let s = triple(node, "strides", 1);
    let dl = triple(node, "dilations", 1);
    let opad = triple(node, "output_padding", 0);
    let mut p = match node.ints("pads") {
        Some(v) if v.len() >= 6 => [v[0], v[1], v[2], v[3], v[4], v[5]].map(|x| x.max(0) as usize),
        _ => [0; 6],
    };
    let k = [kd, w.shape[3], w.shape[4]];
    let full = |a: usize, size: usize| s[a] * (size - 1) + opad[a] + (k[a] - 1) * dl[a] + 1;
    let want = node.ints("output_shape").filter(|v| v.len() >= 3).map(|v| [v[v.len() - 3], v[v.len() - 2], v[v.len() - 1]].map(|x| x as usize));
    let auto = node.str("auto_pad").unwrap_or("NOTSET");
    let input = [dd, h, wd];
    if want.is_some() || auto == "SAME_UPPER" || auto == "SAME_LOWER" {
        for a in 0..3 {
            let target = want.map_or(input[a] * s[a], |t| t[a]);
            let total = full(a, input[a]).saturating_sub(target);
            let upper = auto != "SAME_LOWER";
            p[a] = if upper { total / 2 } else { total - total / 2 };
            p[a + 3] = total - p[a];
        }
    }
    let od = full(0, dd).saturating_sub(p[0] + p[3]);
    let flat = Node::new(&node.name, "ConvTranspose", &[], &[], obj! {
        "strides" => vec![s[1] as i64, s[2] as i64],
        "dilations" => vec![dl[1] as i64, dl[2] as i64],
        "pads" => vec![p[1] as i64, p[2] as i64, p[4] as i64, p[5] as i64],
        "output_padding" => vec![opad[1] as i64, opad[2] as i64],
        "group" => groups as i64,
    });
    let kernels: Vec<Tensor> = (0..kd).map(|i| depth_slice(w, i)).collect();
    let mut out: Vec<f32> = Vec::new();
    let mut plane = (0, 0);
    for i in 0..dd {
        let xs = depth_slice(x, i);
        for (kk, kernel) in kernels.iter().enumerate() {
            let o = (i * s[0] + kk * dl[0]) as isize - p[0] as isize;
            if o < 0 || o >= od as isize {
                continue;
            }
            let y = ops::conv_transpose(&flat, &xs, kernel, None)?;
            if out.is_empty() {
                plane = (y.shape[2], y.shape[3]);
                out = vec![0f32; n * m * od * plane.0 * plane.1];
            }
            add_depth(&mut out, &y, od, o as usize);
        }
    }
    add_bias(&mut out, bias, n, m);
    Ok(Tensor::new(vec![n, m, od, plane.0, plane.1], out))
}

pub fn pool3d(node: &Node, x: &Tensor, max: bool) -> Result<Tensor> {
    Ok(pool3d_with_indices(node, x, max)?.0)
}

pub fn pool3d_with_indices(node: &Node, x: &Tensor, max: bool) -> Result<(Tensor, Tensor)> {
    let (n, c) = (x.shape[0], x.shape[1]);
    let input = [x.shape[2], x.shape[3], x.shape[4]];
    let k = triple(node, "kernel_shape", 1);
    let s = triple(node, "strides", 1);
    let dl = triple(node, "dilations", 1);
    let p = pads3(node, k, s, dl, input);
    let ceil = node.int("ceil_mode", 0) == 1;
    let span = |a: usize| -> usize {
        let room = (input[a] + p[a] + p[a + 3]) as isize - (dl[a] * (k[a] - 1) + 1) as isize;
        if room < 0 {
            return 1;
        }
        let room = room as usize;
        let mut o = if ceil { room.div_ceil(s[a]) + 1 } else { room / s[a] + 1 };
        if ceil && (o - 1) * s[a] >= input[a] + p[a] {
            o -= 1;
        }
        o
    };
    let out = [span(0), span(1), span(2)];
    let include_pad = node.int("count_include_pad", 0) == 1;
    let (ivol, ovol) = (input.iter().product::<usize>(), out.iter().product::<usize>());
    let mut data = vec![0f32; n * c * ovol];
    let mut indices = vec![0f32; n * c * ovol];
    struct Ptr(*mut f32);
    unsafe impl Sync for Ptr {}
    let dst = Ptr(data.as_mut_ptr());
    let dst_idx = Ptr(indices.as_mut_ptr());
    crate::pool::run(n * c, |plane| {
        let dst = &dst;
        let dst_idx = &dst_idx;
        let base_in = plane * ivol;
        let src = &x.data[base_in..base_in + ivol];
        let o = unsafe { std::slice::from_raw_parts_mut(dst.0.add(plane * ovol), ovol) };
        let oi = unsafe { std::slice::from_raw_parts_mut(dst_idx.0.add(plane * ovol), ovol) };
        for z in 0..out[0] {
            for y in 0..out[1] {
                for xx in 0..out[2] {
                    let (mut best, mut best_idx, mut sum, mut count, mut padded) = (f32::NEG_INFINITY, 0usize, 0f32, 0usize, 0usize);
                    for a in 0..k[0] {
                        let iz = (z * s[0] + a * dl[0]) as isize - p[0] as isize;
                        for b in 0..k[1] {
                            let iy = (y * s[1] + b * dl[1]) as isize - p[1] as isize;
                            for cc in 0..k[2] {
                                let ix = (xx * s[2] + cc * dl[2]) as isize - p[2] as isize;
                                let within = |v: isize, ax: usize| v >= -(p[ax] as isize) && v < (input[ax] + p[ax + 3]) as isize;
                                if within(iz, 0) && within(iy, 1) && within(ix, 2) {
                                    padded += 1;
                                }
                                if iz < 0 || iy < 0 || ix < 0 || iz >= input[0] as isize || iy >= input[1] as isize || ix >= input[2] as isize {
                                    continue;
                                }
                                let off = (iz as usize * input[1] + iy as usize) * input[2] + ix as usize;
                                let v = src[off];
                                if count == 0 || v > best {
                                    best = v;
                                    best_idx = base_in + off;
                                }
                                sum += v;
                                count += 1;
                            }
                        }
                    }
                    let out_off = (z * out[1] + y) * out[2] + xx;
                    o[out_off] = if max { best } else { sum / (if include_pad { padded } else { count }).max(1) as f32 };
                    oi[out_off] = best_idx as f32;
                }
            }
        }
    });
    let sh = vec![n, c, out[0], out[1], out[2]];
    Ok((Tensor::new(sh.clone(), data), Tensor::new(sh, indices)))
}

// ---------------------------------------------------------------------------------------------
// Einsum

/// Letters of each operand and of the result; "..." becomes upper-case letters from 'A'.
fn parse_einsum(eq: &str, shapes: &[&[usize]]) -> Result<(Vec<Vec<char>>, Vec<char>)> {
    let eq: String = eq.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs, rhs) = match eq.split_once("->") {
        Some((l, r)) => (l.to_string(), Some(r.to_string())),
        None => (eq.clone(), None),
    };
    let terms: Vec<&str> = lhs.split(',').collect();
    if terms.len() != shapes.len() {
        bail!("Einsum: the equation {eq} has {} operands but {} were given", terms.len(), shapes.len());
    }
    // Ellipsis dims align at the right; the widest one names them all.
    let ell_of = |t: &str, shape: &[usize]| if t.contains("...") { shape.len().saturating_sub(t.replace("...", "").chars().count()) } else { 0 };
    let ell = terms.iter().zip(shapes).map(|(t, s)| ell_of(t, s)).max().unwrap_or(0);
    let ops_letters: Vec<Vec<char>> = terms
        .iter()
        .zip(shapes)
        .map(|(t, shape)| {
            let e = ell_of(t, shape);
            let names: String = (0..e).map(|i| (b'A' + (ell - e + i) as u8) as char).collect();
            t.replace("...", &names).chars().collect()
        })
        .collect();
    let out: Vec<char> = match rhs {
        Some(r) => {
            let ell_letters: String = (0..ell).map(|i| (b'A' + i as u8) as char).collect();
            r.replace("...", &ell_letters).chars().collect()
        }
        None => {
            let mut counts: std::collections::BTreeMap<char, usize> = std::collections::BTreeMap::new();
            for l in ops_letters.iter().flatten() {
                *counts.entry(*l).or_default() += 1;
            }
            let mut v: Vec<char> = (0..ell).map(|i| (b'A' + i as u8) as char).collect();
            v.extend(counts.into_iter().filter(|(c, n)| *n == 1 && c.is_ascii_lowercase()).map(|(c, _)| c));
            v
        }
    };
    Ok((ops_letters, out))
}

pub fn einsum(eq: &str, parts: &[&Tensor]) -> Result<Tensor> {
    let shapes: Vec<&[usize]> = parts.iter().map(|p| p.shape.as_slice()).collect();
    let (letters, out) = parse_einsum(eq, &shapes)?;
    let mut size: std::collections::HashMap<char, usize> = std::collections::HashMap::new();
    for (l, p) in letters.iter().zip(parts) {
        if l.len() != p.shape.len() {
            bail!("Einsum: operand {:?} does not match the term {}", p.shape, l.iter().collect::<String>());
        }
        for (c, &d) in l.iter().zip(&p.shape) {
            let e = size.entry(*c).or_insert(d);
            if *e == 1 {
                *e = d;
            } else if d != 1 && d != *e {
                bail!("Einsum: dimension {c} is {d} in one operand and {} in another", *e);
            }
        }
    }
    // Two operands without repeated letters: a batched matrix product.
    if parts.len() == 2 && letters.iter().all(|l| l.iter().collect::<std::collections::HashSet<_>>().len() == l.len()) {
        if let Some(t) = einsum_pair(&letters[0], parts[0], &letters[1], parts[1], &out, &size) {
            return Ok(t);
        }
    }
    // Anything else: visit every combination of every letter.
    let mut all: Vec<char> = out.clone();
    for l in letters.iter().flatten() {
        if !all.contains(l) {
            all.push(*l);
        }
    }
    let dims: Vec<usize> = all.iter().map(|c| size[c]).collect();
    let out_dims: Vec<usize> = out.iter().map(|c| size[c]).collect();
    let mut result = vec![0f32; out_dims.iter().product::<usize>().max(1)];
    let strides: Vec<Vec<usize>> = letters
        .iter()
        .zip(parts)
        .map(|(l, p)| {
            let own = ops::strides(&p.shape);
            all.iter().map(|c| l.iter().enumerate().filter(|(_, x)| *x == c).map(|(i, _)| if p.shape[i] == 1 { 0 } else { own[i] }).sum()).collect()
        })
        .collect();
    let ost = ops::strides(&out_dims);
    let total: usize = dims.iter().product();
    if total > 1 << 28 {
        bail!("Einsum {eq}: too large to evaluate directly");
    }
    let mut idx = vec![0usize; all.len()];
    for _ in 0..total {
        let mut prod = 1f32;
        for (j, p) in parts.iter().enumerate() {
            let off: usize = idx.iter().zip(&strides[j]).map(|(i, s)| i * s).sum();
            prod *= p.data[off];
        }
        let o: usize = (0..out.len()).map(|d| idx[d] * ost[d]).sum();
        result[o] += prod;
        for d in (0..all.len()).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::new(out_dims, result))
}

/// `a` (letters `la`) times `b` (letters `lb`) into `out`, as transposes around one MatMul.
fn einsum_pair(la: &[char], a: &Tensor, lb: &[char], b: &Tensor, out: &[char], size: &std::collections::HashMap<char, usize>) -> Option<Tensor> {
    // Letters in one operand only and not in the result are summed out first.
    let sum_out = |l: &[char], t: &Tensor, other: &[char]| -> (Vec<char>, Tensor) {
        let axes: Vec<usize> = (0..l.len()).filter(|&i| !other.contains(&l[i]) && !out.contains(&l[i])).collect();
        if axes.is_empty() {
            return (l.to_vec(), t.clone());
        }
        let kept: Vec<char> = (0..l.len()).filter(|i| !axes.contains(i)).map(|i| l[i]).collect();
        (kept, ops::reduce(t, &axes, false, ops::Reduce::Sum))
    };
    let (la, a) = sum_out(la, a, lb);
    let (lb, b) = sum_out(lb, b, &la);
    let batch: Vec<char> = out.iter().copied().filter(|c| la.contains(c) && lb.contains(c)).collect();
    let left: Vec<char> = out.iter().copied().filter(|c| la.contains(c) && !lb.contains(c)).collect();
    let right: Vec<char> = out.iter().copied().filter(|c| lb.contains(c) && !la.contains(c)).collect();
    let contract: Vec<char> = la.iter().copied().filter(|c| lb.contains(c) && !out.contains(c)).collect();
    if out.iter().any(|c| !batch.contains(c) && !left.contains(c) && !right.contains(c)) {
        return None;
    }
    let pos = |l: &[char], c: char| l.iter().position(|x| *x == c).unwrap();
    let perm_a: Vec<usize> = batch.iter().chain(&left).chain(&contract).map(|&c| pos(&la, c)).collect();
    let perm_b: Vec<usize> = batch.iter().chain(&contract).chain(&right).map(|&c| pos(&lb, c)).collect();
    let ta = ops::transpose(&a, &perm_a);
    let tb = ops::transpose(&b, &perm_b);
    let prod = |l: &[char]| l.iter().map(|c| size[c]).product::<usize>();
    let bdims_a: Vec<usize> = batch.iter().map(|&c| a.shape[pos(&la, c)]).collect();
    let bdims_b: Vec<usize> = batch.iter().map(|&c| b.shape[pos(&lb, c)]).collect();
    let (l, k, r) = (prod(&left), prod(&contract), prod(&right));
    let mut sa = bdims_a.clone();
    sa.extend([l, k]);
    let mut sb = bdims_b.clone();
    sb.extend([k, r]);
    let ma = Tensor::new(sa, ta.data);
    let mb = Tensor::new(sb, tb.data);
    let y = ops::matmul(&ma, &mb).ok()?;
    // y: [batch…, l, r] → [batch…, left…, right…] → the result's order.
    let mut shape: Vec<usize> = batch.iter().map(|c| size[c]).collect();
    shape.extend(left.iter().map(|c| size[c]));
    shape.extend(right.iter().map(|c| size[c]));
    let y = Tensor::new(shape, y.data);
    let order: Vec<char> = batch.iter().chain(&left).chain(&right).copied().collect();
    let perm: Vec<usize> = out.iter().map(|&c| pos(&order, c)).collect();
    Some(ops::transpose(&y, &perm))
}

// ---------------------------------------------------------------------------------------------
// Indexing and sorting

fn outer_inner(shape: &[usize], ax: usize) -> (usize, usize, usize) {
    (shape[..ax].iter().product(), shape[ax], shape[ax + 1..].iter().product())
}

pub fn topk(x: &Tensor, k: usize, ax: usize, largest: bool) -> Result<(Tensor, Tensor)> {
    let (outer, n, inner) = outer_inner(&x.shape, ax);
    if k > n {
        bail!("TopK: k = {k} is more than the {n} values along the axis");
    }
    let mut shape = x.shape.clone();
    shape[ax] = k;
    let mut vals = vec![0f32; outer * k * inner];
    let mut idxs = vec![0f32; outer * k * inner];
    for o in 0..outer {
        for i in 0..inner {
            let mut order: Vec<usize> = (0..n).collect();
            let at = |j: usize| x.data[(o * n + j) * inner + i];
            order.sort_by(|&p, &q| {
                let c = if largest { at(q).total_cmp(&at(p)) } else { at(p).total_cmp(&at(q)) };
                c.then(p.cmp(&q))
            });
            for (r, &j) in order.iter().take(k).enumerate() {
                vals[(o * k + r) * inner + i] = at(j);
                idxs[(o * k + r) * inner + i] = j as f32;
            }
        }
    }
    Ok((Tensor::new(shape.clone(), vals), Tensor::new(shape, idxs)))
}

fn index(v: f32, n: usize) -> Result<usize> {
    let i = v as i64;
    let i = if i < 0 { i + n as i64 } else { i };
    if i < 0 || i >= n as i64 {
        bail!("index {v} is outside 0..{n}");
    }
    Ok(i as usize)
}

pub fn gather_elements(x: &Tensor, idx: &Tensor, ax: usize) -> Result<Tensor> {
    let st = ops::strides(&x.shape);
    let ist = ops::strides(&idx.shape);
    let mut data = Vec::with_capacity(idx.numel());
    for (flat, &v) in idx.data.iter().enumerate() {
        let mut off = 0;
        for d in 0..idx.shape.len() {
            let c = (flat / ist[d]) % idx.shape[d];
            off += if d == ax { index(v, x.shape[ax])? } else { c } * st[d];
        }
        data.push(x.data[off]);
    }
    Ok(Tensor::new(idx.shape.clone(), data))
}

fn reduce_into(slot: &mut f32, v: f32, how: &str) {
    *slot = match how {
        "add" => *slot + v,
        "mul" => *slot * v,
        "max" => slot.max(v),
        "min" => slot.min(v),
        _ => v,
    };
}

pub fn scatter_elements(x: &Tensor, idx: &Tensor, upd: &Tensor, ax: usize, how: &str) -> Result<Tensor> {
    let st = ops::strides(&x.shape);
    let ist = ops::strides(&idx.shape);
    let mut out = x.data.clone();
    for (flat, &v) in idx.data.iter().enumerate() {
        let mut off = 0;
        for d in 0..idx.shape.len() {
            let c = (flat / ist[d]) % idx.shape[d];
            off += if d == ax { index(v, x.shape[ax])? } else { c } * st[d];
        }
        reduce_into(&mut out[off], upd.data[flat], how);
    }
    Ok(Tensor::new(x.shape.clone(), out))
}

pub fn gather_nd(x: &Tensor, idx: &Tensor, batch: usize) -> Result<Tensor> {
    let q = idx.shape.len();
    let k = *idx.shape.last().unwrap_or(&0);
    let r = x.shape.len();
    if k + batch > r {
        bail!("GatherND: index depth {k} is too deep for a tensor of rank {r}");
    }
    let st = ops::strides(&x.shape);
    let slice: usize = x.shape[batch + k..].iter().product();
    let groups: usize = idx.shape[..q - 1].iter().product();
    let per_batch: usize = idx.shape[batch..q - 1].iter().product::<usize>().max(1);
    let mut data = Vec::with_capacity(groups * slice);
    for g in 0..groups {
        let b = g / per_batch;
        // The batch position, unflattened over the leading `batch` dims.
        let mut off = 0;
        let mut rest = b;
        for d in (0..batch).rev() {
            off += (rest % x.shape[d]) * st[d];
            rest /= x.shape[d];
        }
        for j in 0..k {
            off += index(idx.data[g * k + j], x.shape[batch + j])? * st[batch + j];
        }
        data.extend_from_slice(&x.data[off..off + slice]);
    }
    let mut shape = idx.shape[..q - 1].to_vec();
    shape.extend_from_slice(&x.shape[batch + k..]);
    Ok(Tensor::new(shape, data))
}

pub fn scatter_nd(x: &Tensor, idx: &Tensor, upd: &Tensor, how: &str) -> Result<Tensor> {
    let k = *idx.shape.last().unwrap_or(&0);
    let st = ops::strides(&x.shape);
    let slice: usize = x.shape[k..].iter().product();
    let groups = idx.numel() / k.max(1);
    let mut out = x.data.clone();
    for g in 0..groups {
        let mut off = 0;
        for j in 0..k {
            off += index(idx.data[g * k + j], x.shape[j])? * st[j];
        }
        for e in 0..slice {
            reduce_into(&mut out[off + e], upd.data[g * slice + e], how);
        }
    }
    Ok(Tensor::new(x.shape.clone(), out))
}

pub fn cumsum(x: &Tensor, ax: usize, exclusive: bool, reverse: bool) -> Tensor {
    let (outer, n, inner) = outer_inner(&x.shape, ax);
    let mut out = vec![0f32; x.numel()];
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 0f32;
            for s in 0..n {
                let j = if reverse { n - 1 - s } else { s };
                let at = (o * n + j) * inner + i;
                if exclusive {
                    out[at] = acc;
                    acc += x.data[at];
                } else {
                    acc += x.data[at];
                    out[at] = acc;
                }
            }
        }
    }
    Tensor::new(x.shape.clone(), out)
}

pub fn trilu(x: &Tensor, k: i64, upper: bool) -> Tensor {
    let r = x.shape.len();
    if r < 2 {
        return x.clone();
    }
    let (rows, cols) = (x.shape[r - 2], x.shape[r - 1]);
    if rows == 0 || cols == 0 {
        return x.clone();
    }
    let data = x
        .data
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (row, col) = (((i / cols) % rows) as i64, (i % cols) as i64);
            let keep = if upper { col - row >= k } else { col - row <= k };
            if keep { v } else { 0.0 }
        })
        .collect();
    Tensor::new(x.shape.clone(), data)
}

pub fn one_hot(idx: &Tensor, depth: usize, off: f32, on: f32, axis: i64) -> Result<Tensor> {
    let rank = idx.shape.len() + 1;
    let ax = ops::axis(axis, rank)?;
    let mut shape = idx.shape.clone();
    shape.insert(ax, depth);
    ops::checked_numel(&shape, "OneHot")?;
    let (outer, inner) = (idx.shape[..ax].iter().product::<usize>(), idx.shape[ax..].iter().product::<usize>());
    let mut data = vec![off; outer * depth * inner];
    for o in 0..outer {
        for i in 0..inner {
            let v = idx.data[o * inner + i] as i64;
            let v = if v < 0 { v + depth as i64 } else { v };
            if v >= 0 && (v as usize) < depth {
                data[(o * depth + v as usize) * inner + i] = on;
            }
        }
    }
    Ok(Tensor::new(shape, data))
}

/// Boxes kept by greedy non-maximum suppression: [selected, 3] rows of (batch, class, box).
fn nms(node: &Node, boxes: &Tensor, scores: &Tensor, max_out: Option<&Tensor>, iou: Option<&Tensor>, threshold: Option<&Tensor>) -> Result<Tensor> {
    let max_out = max_out.and_then(|t| t.data.first().copied()).unwrap_or(0.0).max(0.0) as usize;
    let iou_t = iou.and_then(|t| t.data.first().copied()).unwrap_or(0.0);
    let score_t = threshold.and_then(|t| t.data.first().copied());
    let center = node.int("center_point_box", 0) == 1;
    let (b, n) = (boxes.shape[0], boxes.shape[1]);
    let classes = scores.shape[1];
    let corners = |bi: usize, i: usize| -> [f32; 4] {
        let v = &boxes.data[(bi * n + i) * 4..(bi * n + i) * 4 + 4];
        if center {
            [v[1] - v[3] / 2.0, v[0] - v[2] / 2.0, v[1] + v[3] / 2.0, v[0] + v[2] / 2.0]
        } else {
            [v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])]
        }
    };
    let overlap = |a: [f32; 4], c: [f32; 4]| -> f32 {
        let (y0, x0, y1, x1) = (a[0].max(c[0]), a[1].max(c[1]), a[2].min(c[2]), a[3].min(c[3]));
        let inter = (y1 - y0).max(0.0) * (x1 - x0).max(0.0);
        let area = |r: [f32; 4]| (r[2] - r[0]) * (r[3] - r[1]);
        let union = area(a) + area(c) - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    };
    let mut rows = Vec::new();
    for bi in 0..b {
        for ci in 0..classes {
            let s = &scores.data[(bi * classes + ci) * n..(bi * classes + ci + 1) * n];
            let mut cand: Vec<usize> = (0..n).filter(|&i| score_t.is_none_or(|t| s[i] > t)).collect();
            cand.sort_by(|&p, &q| s[q].total_cmp(&s[p]).then(p.cmp(&q)));
            let mut kept: Vec<usize> = Vec::new();
            for i in cand {
                if kept.len() >= max_out {
                    break;
                }
                let bi_box = corners(bi, i);
                if kept.iter().all(|&j| overlap(bi_box, corners(bi, j)) <= iou_t) {
                    kept.push(i);
                }
            }
            for i in kept {
                rows.extend([bi as f32, ci as f32, i as f32]);
            }
        }
    }
    Ok(Tensor::new(vec![rows.len() / 3, 3], rows))
}

// ---------------------------------------------------------------------------------------------
// Normalisation and sampling

pub fn group_norm(x: &Tensor, scale: &Tensor, bias: &Tensor, groups: usize, eps: f32) -> Result<Tensor> {
    if x.shape.len() < 2 {
        bail!("GroupNormalization: expects rank >= 2, got {:?}", x.shape);
    }
    let (n, c) = (x.shape[0], x.shape[1]);
    let groups = groups.max(1);
    if c % groups != 0 {
        bail!("GroupNormalization: {c} channels do not split into {groups} groups");
    }
    let per_ch: usize = x.shape[2..].iter().product();
    if c == 0 || per_ch == 0 {
        return Ok(x.clone());
    }
    let per_group = scale.numel() == groups && bias.numel() == groups;
    if !per_group && (scale.numel() < c || bias.numel() < c) {
        bail!("GroupNormalization: scale/bias length mismatch for {c} channels ({groups} groups)");
    }
    let cg = c / groups;
    let mut out = x.data.clone();
    for b in 0..n {
        for g in 0..groups {
            let start = (b * c + g * cg) * per_ch;
            let chunk = &mut out[start..start + cg * per_ch];
            let m = chunk.iter().sum::<f32>() / chunk.len() as f32;
            let v = chunk.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / chunk.len() as f32;
            let inv = 1.0 / (v + eps).sqrt();
            for (j, val) in chunk.iter_mut().enumerate() {
                let ch = g * cg + j / per_ch;
                // Opset 18 gives one scale per group, opset 21 one per channel.
                let (s, bb) = if per_group { (scale.data[g], bias.data[g]) } else { (scale.data[ch], bias.data[ch]) };
                *val = (*val - m) * inv * s + bb;
            }
        }
    }
    Ok(Tensor::new(x.shape.clone(), out))
}

fn lrn(node: &Node, x: &Tensor) -> Result<Tensor> {
    if x.shape.len() < 2 {
        bail!("{} (LRN): expects rank >= 2, got {:?}", node.name, x.shape);
    }
    let size = node.int("size", 1).max(1) as usize;
    let (alpha, beta, bias) = (node.float("alpha", 1e-4), node.float("beta", 0.75), node.float("bias", 1.0));
    let (n, c) = (x.shape[0], x.shape[1]);
    if n == 0 || c == 0 {
        return Ok(x.clone());
    }
    let per: usize = x.shape[2..].iter().product();
    let mut out = vec![0f32; x.numel()];
    let (lo, hi) = ((size - 1) / 2, size.div_ceil(2) - 1);
    for b in 0..n {
        for ch in 0..c {
            for i in 0..per {
                let mut sq = 0f32;
                for k in ch.saturating_sub(lo)..=(ch + hi).min(c - 1) {
                    let v = x.data[(b * c + k) * per + i];
                    sq += v * v;
                }
                let at = (b * c + ch) * per + i;
                out[at] = x.data[at] / (bias + alpha / size as f32 * sq).powf(beta);
            }
        }
    }
    Ok(Tensor::new(x.shape.clone(), out))
}

fn grid_sample(node: &Node, x: &Tensor, grid: &Tensor) -> Result<Tensor> {
    let rank = x.shape.len();
    if rank < 3 || grid.shape.len() != rank {
        bail!("{} (GridSample): expects input of rank >= 3 and matching grid rank, got {:?} and {:?}", node.name, x.shape, grid.shape);
    }
    let spatial = rank - 2;
    if *grid.shape.last().unwrap_or(&0) != spatial {
        bail!("{} (GridSample): grid last dim must be {spatial}, got {:?}", node.name, grid.shape);
    }
    let mode = node.str("mode").unwrap_or("linear");
    let pad = node.str("padding_mode").unwrap_or("zeros");
    let align = node.int("align_corners", 0) == 1;
    let unnorm = |v: f32, size: usize| if align { (v + 1.0) / 2.0 * (size as f32 - 1.0) } else { ((v + 1.0) * size as f32 - 1.0) / 2.0 };
    let reflect = |v: f32, size: usize| -> f32 {
        let (lo, hi) = if align { (0.0, size as f32 - 1.0) } else { (-0.5, size as f32 - 0.5) };
        let span = hi - lo;
        if span <= 0.0 {
            return 0.0;
        }
        let mut d = (v - lo).abs() % (2.0 * span);
        if d > span {
            d = 2.0 * span - d;
        }
        lo + d
    };
    let cubic_coeffs = |t: f32| -> [f32; 4] {
        let a = -0.75f32;
        let w0 = ((a * (t + 1.0) - 5.0 * a) * (t + 1.0) + 8.0 * a) * (t + 1.0) - 4.0 * a;
        let w1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
        let w2 = ((a + 2.0) * (1.0 - t) - (a + 3.0)) * (1.0 - t) * (1.0 - t) + 1.0;
        [w0, w1, w2, 1.0 - w0 - w1 - w2]
    };
    let (n, c) = (x.shape[0], x.shape[1]);
    let in_sp = &x.shape[2..];
    let out_sp = &grid.shape[1..1 + spatial];
    let in_vol: usize = in_sp.iter().product();
    let out_vol: usize = out_sp.iter().product();
    let in_st = ops::strides(in_sp);
    let mut out_shape = vec![n, c];
    out_shape.extend_from_slice(out_sp);
    ops::checked_numel(&out_shape, "GridSample")?;
    let mut out = vec![0f32; n * c * out_vol];
    let is_cubic = mode.contains("cubic");
    let is_nearest = mode == "nearest";
    let pad_idx = |i: isize, size: usize| -> Option<usize> {
        match pad {
            "border" => Some(i.clamp(0, size as isize - 1) as usize),
            "reflection" => Some((reflect(i as f32, size).clamp(0.0, size as f32 - 1.0)) as usize),
            _ => (i >= 0 && i < size as isize).then_some(i as usize),
        }
    };
    for b in 0..n {
        for pos in 0..out_vol {
            let g = &grid.data[(b * out_vol + pos) * spatial..(b * out_vol + pos + 1) * spatial];
            // Grid coordinates are listed innermost-to-outermost: g[0] -> in_sp[spatial-1], ..., g[spatial-1] -> in_sp[0].
            let mut coords = [0.0f32; 8];
            for d in 0..spatial {
                let mut f = unnorm(g[spatial - 1 - d], in_sp[d]);
                if !is_cubic {
                    if pad == "border" {
                        f = f.clamp(0.0, in_sp[d] as f32 - 1.0);
                    } else if pad == "reflection" {
                        f = reflect(f, in_sp[d]).clamp(0.0, in_sp[d] as f32 - 1.0);
                    }
                }
                coords[d] = f;
            }
            if is_nearest {
                let mut off = 0usize;
                let mut inside = true;
                for d in 0..spatial {
                    let idx = coords[d].round_ties_even() as isize;
                    if idx < 0 || idx >= in_sp[d] as isize {
                        inside = false;
                        break;
                    }
                    off += idx as usize * in_st[d];
                }
                if inside {
                    for ch in 0..c {
                        out[(b * c + ch) * out_vol + pos] = x.data[(b * c + ch) * in_vol + off];
                    }
                }
            } else if is_cubic {
                let mut starts = [0isize; 8];
                let mut weights = [[0.0f32; 4]; 8];
                for d in 0..spatial {
                    let fl = coords[d].floor();
                    starts[d] = fl as isize - 1;
                    weights[d] = cubic_coeffs(coords[d] - fl);
                }
                let taps = 1usize << (2 * spatial);
                for ch in 0..c {
                    let plane = &x.data[(b * c + ch) * in_vol..(b * c + ch + 1) * in_vol];
                    let mut acc = 0.0f32;
                    for mask in 0..taps {
                        let mut off = 0usize;
                        let mut wgt = 1.0f32;
                        let mut ok = true;
                        for d in 0..spatial {
                            let k = (mask >> (2 * d)) & 3;
                            let Some(idx) = pad_idx(starts[d] + k as isize, in_sp[d]) else {
                                ok = false;
                                break;
                            };
                            off += idx * in_st[d];
                            wgt *= weights[d][k];
                        }
                        if ok {
                            acc += wgt * plane[off];
                        }
                    }
                    out[(b * c + ch) * out_vol + pos] = acc;
                }
            } else {
                // N-linear interpolation (1D linear, 2D bilinear, 3D trilinear, ...)
                let mut base = [0isize; 8];
                let mut frac = [0.0f32; 8];
                for d in 0..spatial {
                    let fl = coords[d].floor();
                    base[d] = fl as isize;
                    frac[d] = coords[d] - fl;
                }
                let corners = 1usize << spatial;
                for ch in 0..c {
                    let plane = &x.data[(b * c + ch) * in_vol..(b * c + ch + 1) * in_vol];
                    let mut acc = 0.0f32;
                    for mask in 0..corners {
                        let mut off = 0usize;
                        let mut wgt = 1.0f32;
                        let mut ok = true;
                        for d in 0..spatial {
                            let hi = (mask >> d) & 1;
                            let idx = base[d] + hi as isize;
                            if idx < 0 || idx >= in_sp[d] as isize {
                                ok = false;
                                break;
                            }
                            off += idx as usize * in_st[d];
                            wgt *= if hi == 1 { frac[d] } else { 1.0 - frac[d] };
                        }
                        if ok {
                            acc += wgt * plane[off];
                        }
                    }
                    out[(b * c + ch) * out_vol + pos] = acc;
                }
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

/// PyTorch's adaptive pooling over the trailing `out.len()` axes: output cell i of an axis of
/// length n covers floor(i·n/o) .. ceil((i+1)·n/o). (Not an ONNX operator; built for pickled models.)
pub fn adaptive_pool(x: &Tensor, out: &[i64], max: bool) -> Tensor {
    let k = out.len().min(x.shape.len());
    let lead = x.shape.len() - k;
    let ins: Vec<usize> = x.shape[lead..].to_vec();
    // A size of None/-1 (recorded as 0 or less) keeps that axis.
    let outs: Vec<usize> = (0..k).map(|a| if out[a] > 0 { out[a] as usize } else { ins[a] }).collect();
    let outer: usize = x.shape[..lead].iter().product();
    let in_n: usize = ins.iter().product();
    let out_n: usize = outs.iter().product();
    let mut y = vec![0f32; outer * out_n];
    let ranges: Vec<Vec<(usize, usize)>> = (0..k).map(|a| (0..outs[a]).map(|i| (i * ins[a] / outs[a], ((i + 1) * ins[a]).div_ceil(outs[a]))).collect()).collect();
    let mut in_st = vec![1usize; k];
    for a in (0..k.saturating_sub(1)).rev() {
        in_st[a] = in_st[a + 1] * ins[a + 1];
    }
    for o in 0..outer {
        let src = &x.data[o * in_n..(o + 1) * in_n];
        for (j, v) in y[o * out_n..(o + 1) * out_n].iter_mut().enumerate() {
            let mut idx = vec![0usize; k];
            let mut r = j;
            for a in (0..k).rev() {
                idx[a] = r % outs[a];
                r /= outs[a];
            }
            let win: Vec<(usize, usize)> = (0..k).map(|a| ranges[a][idx[a]]).collect();
            let (mut acc, mut cnt) = (if max { f32::NEG_INFINITY } else { 0.0 }, 0usize);
            let mut at: Vec<usize> = win.iter().map(|w| w.0).collect();
            loop {
                let off: usize = (0..k).map(|a| at[a] * in_st[a]).sum();
                let val = src[off];
                acc = if max { acc.max(val) } else { acc + val };
                cnt += 1;
                let (mut a, mut done) = (k, true);
                while a > 0 {
                    a -= 1;
                    at[a] += 1;
                    if at[a] < win[a].1 {
                        done = false;
                        break;
                    }
                    at[a] = win[a].0;
                }
                if done {
                    break;
                }
            }
            *v = if max { acc } else { acc / cnt as f32 };
        }
    }
    let mut shape = x.shape[..lead].to_vec();
    shape.extend(&outs);
    Tensor::new(shape, y)
}

/// ONNX LpPool: (Σ |x|^p)^(1/p) over each window (zero padding), 1-D to 3-D.
fn lp_pool(node: &Node, x: &Tensor) -> Result<Tensor> {
    let p = node.int("p", 2) as f32;
    let ks = node.ints("kernel_shape").ok_or_else(|| Error::new(format!("{} (LpPool) has no kernel_shape", node.name)))?;
    let k = ks.len();
    if x.shape.len() != k + 2 {
        bail!("{} (LpPool): kernel rank {k} does not fit an input of rank {}", node.name, x.shape.len());
    }
    let st = node.ints("strides").unwrap_or_else(|| vec![1; k]);
    let dl = node.ints("dilations").unwrap_or_else(|| vec![1; k]);
    let pads = node.ints("pads").unwrap_or_else(|| vec![0; 2 * k]);
    let ceil = node.int("ceil_mode", 0) == 1;
    let ins: Vec<usize> = x.shape[2..].to_vec();
    let outs: Vec<usize> = (0..k)
        .map(|a| {
            let span = ins[a] as i64 + pads[a] + pads[a + k] - (dl[a] * (ks[a] - 1) + 1);
            let o = if ceil { (span + st[a] - 1) / st[a] } else { span / st[a] };
            (o + 1).max(0) as usize
        })
        .collect();
    let outer = x.shape[0] * x.shape[1];
    let (in_n, out_n): (usize, usize) = (ins.iter().product(), outs.iter().product());
    let kn: usize = ks.iter().product::<i64>() as usize;
    let mut y = vec![0f32; outer * out_n];
    for o in 0..outer {
        let src = &x.data[o * in_n..(o + 1) * in_n];
        for j in 0..out_n {
            let mut oi = vec![0usize; k];
            let mut r = j;
            for a in (0..k).rev() {
                oi[a] = r % outs[a];
                r /= outs[a];
            }
            let mut acc = 0f32;
            for t in 0..kn {
                let mut r = t;
                let mut off = 0usize;
                let mut inside = true;
                let mut mult = 1usize;
                for a in (0..k).rev() {
                    let ki = (r % ks[a] as usize) as i64;
                    r /= ks[a] as usize;
                    let pos = oi[a] as i64 * st[a] + ki * dl[a] - pads[a];
                    if pos < 0 || pos >= ins[a] as i64 {
                        inside = false;
                        break;
                    }
                    off += pos as usize * mult;
                    mult *= ins[a];
                }
                if inside {
                    acc += src[off].abs().powf(p);
                }
            }
            y[o * out_n + j] = acc.powf(1.0 / p);
        }
    }
    let mut shape = x.shape[..2].to_vec();
    shape.extend(&outs);
    Ok(Tensor::new(shape, y))
}

/// PyTorch's pixel_unshuffle: [N, C, H, W] → [N, C·r², H/r, W/r], channel c·r² + i·r + j holding
/// the pixels at offset (i, j) of each r×r block. (Not ONNX's SpaceToDepth, which orders the
/// offsets first.)
fn pixel_unshuffle(x: &Tensor, r: usize) -> Result<Tensor> {
    let [n, c, h, w] = x.shape[..] else { bail!("PixelUnshuffle wants a 4-D input, got {:?}", x.shape) };
    if h % r != 0 || w % r != 0 {
        bail!("PixelUnshuffle: {h}×{w} is not divisible by {r}");
    }
    let (oh, ow) = (h / r, w / r);
    let mut y = Vec::with_capacity(x.numel());
    for b in 0..n {
        for ch in 0..c {
            for i in 0..r {
                for j in 0..r {
                    for yy in 0..oh {
                        for xx in 0..ow {
                            y.push(x.data[((b * c + ch) * h + yy * r + i) * w + xx * r + j]);
                        }
                    }
                }
            }
        }
    }
    Ok(Tensor::new(vec![n, c * r * r, oh, ow], y))
}

fn mnn_raster(node: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor> {
    let dims: Vec<usize> = node
        .ints("dims")
        .unwrap_or_default()
        .into_iter()
        .map(|d| d.max(0) as usize)
        .collect();
    let total = ops::checked_numel(&dims, "MnnRaster")?;
    let regs = node.ints("regions").unwrap_or_default();
    if regs.is_empty() {
        let x = ops::input(ins, 0, node)?;
        if x.numel() == total {
            return Ok(Tensor::new(dims, x.data.clone()));
        }
        return Ok(Tensor::new(dims, vec![0.0; total]));
    }
    if !regs.len().is_multiple_of(12) {
        bail!("{}: MnnRaster regions length {} is not a multiple of 12", node.name, regs.len());
    }
    let mut out = vec![0.0f32; total];
    for chunk in regs.chunks_exact(12) {
        let src_idx = chunk[0].max(0) as usize;
        let src_off = chunk[1] as isize;
        let (ss0, ss1, ss2) = (chunk[2] as isize, chunk[3] as isize, chunk[4] as isize);
        let dst_off = chunk[5] as isize;
        let (ds0, ds1, ds2) = (chunk[6] as isize, chunk[7] as isize, chunk[8] as isize);
        let (sz0, sz1, sz2) = (chunk[9].max(0) as isize, chunk[10].max(0) as isize, chunk[11].max(0) as isize);
        let src = ops::input(ins, src_idx, node)?;
        let slen = src.data.len() as isize;
        let dlen = out.len() as isize;
        for i in 0..sz0 {
            let si0 = src_off + i * ss0;
            let di0 = dst_off + i * ds0;
            for j in 0..sz1 {
                let si1 = si0 + j * ss1;
                let di1 = di0 + j * ds1;
                for k in 0..sz2 {
                    let si = si1 + k * ss2;
                    let di = di1 + k * ds2;
                    if si >= 0 && si < slen && di >= 0 && di < dlen {
                        out[di as usize] = src.data[si as usize];
                    }
                }
            }
        }
    }
    Ok(Tensor::new(dims, out))
}

fn tf_lookup_table_find(node: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor> {
    let keys = ops::input(ins, 0, node)?;
    let def_t = ops::input(ins, 1, node)?;
    let str_keys = node.strs("str_keys");
    let num_keys = node.floats("num_keys");
    let str_vals = node.strs("str_vals");
    let num_vals = node.floats("num_vals");

    if let Some(sk) = str_keys {
        let in_strs = keys.as_strings().ok_or_else(|| Error::new(format!("{}: expected string keys tensor", node.name)))?;
        let mut map: std::collections::HashMap<&str, usize> = std::collections::HashMap::with_capacity(sk.len());
        for (i, k) in sk.iter().enumerate() {
            map.insert(k.as_str(), i);
        }
        if let Some(sv) = str_vals {
            let def_s = def_t.as_strings().and_then(|s| s.first()).cloned().unwrap_or_default();
            let out: Vec<String> = in_strs.iter().map(|k| map.get(k.as_str()).and_then(|&i| sv.get(i)).cloned().unwrap_or_else(|| def_s.clone())).collect();
            return Ok(Tensor::strings(keys.shape.clone(), out));
        }
        let nv = num_vals.unwrap_or_default();
        let def_v = def_t.data.first().copied().unwrap_or(0.0);
        let out: Vec<f32> = in_strs.iter().map(|k| map.get(k.as_str()).and_then(|&i| nv.get(i)).copied().unwrap_or(def_v)).collect();
        return Ok(Tensor::new(keys.shape.clone(), out));
    }

    let nk = num_keys.unwrap_or_default();
    let mut map: std::collections::HashMap<i64, usize> = std::collections::HashMap::with_capacity(nk.len());
    for (i, &k) in nk.iter().enumerate() {
        map.insert(k as i64, i);
    }
    if let Some(sv) = str_vals {
        let def_s = def_t.as_strings().and_then(|s| s.first()).cloned().unwrap_or_default();
        let out: Vec<String> = keys.data.iter().map(|&k| map.get(&(k as i64)).and_then(|&i| sv.get(i)).cloned().unwrap_or_else(|| def_s.clone())).collect();
        return Ok(Tensor::strings(keys.shape.clone(), out));
    }
    let nv = num_vals.unwrap_or_default();
    let def_v = def_t.data.first().copied().unwrap_or(0.0);
    let out: Vec<f32> = keys.data.iter().map(|&k| map.get(&(k as i64)).and_then(|&i| nv.get(i)).copied().unwrap_or(def_v)).collect();
    Ok(Tensor::new(keys.shape.clone(), out))
}

fn tf_string_lower(node: &Node, x: &Tensor) -> Result<Tensor> {
    let strs = x.as_strings().ok_or_else(|| Error::new(format!("{}: StringLower expects string tensor", node.name)))?;
    let utf8 = node.str("encoding").is_some_and(|e| e.eq_ignore_ascii_case("utf-8") || e.eq_ignore_ascii_case("utf8"));
    let out: Vec<String> = strs.iter().map(|s| if utf8 { s.to_lowercase() } else { s.to_ascii_lowercase() }).collect();
    Ok(Tensor::strings(x.shape.clone(), out))
}

fn tf_string_strip(x: &Tensor) -> Result<Tensor> {
    let strs = x.as_strings().ok_or_else(|| Error::new("StringStrip expects string tensor"))?;
    let out: Vec<String> = strs.iter().map(|s| s.trim().to_string()).collect();
    Ok(Tensor::strings(x.shape.clone(), out))
}

fn tf_string_join(node: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor> {
    let sep = node.str("separator").unwrap_or("");
    let parts: Vec<&Tensor> = ins.iter().flatten().copied().collect();
    if parts.is_empty() {
        return Ok(Tensor::strings(vec![], vec![String::new()]));
    }
    let shape = parts.iter().max_by_key(|t| t.numel()).map(|t| t.shape.clone()).unwrap_or_default();
    let n = ops::numel(&shape);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut buf = String::new();
        for (pi, p) in parts.iter().enumerate() {
            if pi > 0 {
                buf.push_str(sep);
            }
            if let Some(ss) = p.as_strings() {
                if !ss.is_empty() {
                    buf.push_str(&ss[i % ss.len()]);
                }
            }
        }
        out.push(buf);
    }
    Ok(Tensor::strings(shape, out))
}

fn tf_string_split(node: &Node, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = ops::input(ins, 0, node)?;
    let strs = x.as_strings().ok_or_else(|| Error::new(format!("{}: StringSplit expects string tensor", node.name)))?;
    let sep = ops::optional(ins, 1).and_then(|t| t.as_strings()).and_then(|s| s.first()).map(String::as_str).unwrap_or("");
    let maxsplit = node.int("maxsplit", -1);
    let skip_empty = node.int("skip_empty", 0) != 0;
    let rank = x.shape.len();
    let mut indices = Vec::<f32>::new();
    let mut values = Vec::<String>::new();
    let mut max_tokens = 0usize;

    for (flat_i, s) in strs.iter().enumerate() {
        // Unravel flat_i into x.shape coordinates.
        let mut coords = vec![0usize; rank];
        let mut rem = flat_i;
        for d in (0..rank).rev() {
            let dim = x.shape[d].max(1);
            coords[d] = rem % dim;
            rem /= dim;
        }
        let tokens: Vec<String> = if sep.is_empty() {
            // Split on ASCII whitespace (skipping empty tokens).
            if maxsplit < 0 {
                s.split_ascii_whitespace().map(str::to_string).collect()
            } else {
                let limit = maxsplit as usize;
                let mut res = Vec::new();
                let mut rest = s.trim_start_matches(|c: char| c.is_ascii_whitespace());
                while !rest.is_empty() && res.len() < limit {
                    if let Some(pos) = rest.find(|c: char| c.is_ascii_whitespace()) {
                        res.push(rest[..pos].to_string());
                        rest = rest[pos..].trim_start_matches(|c: char| c.is_ascii_whitespace());
                    } else {
                        break;
                    }
                }
                if !rest.is_empty() {
                    res.push(rest.to_string());
                }
                res
            }
        } else if maxsplit < 0 {
            let iter = s.split(sep);
            if skip_empty {
                iter.filter(|t| !t.is_empty()).map(str::to_string).collect()
            } else {
                iter.map(str::to_string).collect()
            }
        } else {
            let iter = s.splitn(maxsplit as usize + 1, sep);
            if skip_empty {
                iter.filter(|t| !t.is_empty()).map(str::to_string).collect()
            } else {
                iter.map(str::to_string).collect()
            }
        };
        max_tokens = max_tokens.max(tokens.len());
        for (ti, tok) in tokens.into_iter().enumerate() {
            for &c in &coords {
                indices.push(c as f32);
            }
            indices.push(ti as f32);
            values.push(tok);
        }
    }
    let n_tok = values.len();
    let idx_t = Tensor::new(vec![n_tok, rank + 1], indices);
    let val_t = Tensor::strings(vec![n_tok], values);
    let mut dense_shape: Vec<f32> = x.shape.iter().map(|&d| d as f32).collect();
    dense_shape.push(max_tokens as f32);
    let sh_t = Tensor::new(vec![rank + 1], dense_shape);
    Ok(vec![idx_t, val_t, sh_t])
}

fn tf_string_hash_fast(node: &Node, x: &Tensor) -> Result<Tensor> {
    let strs = x.as_strings().ok_or_else(|| Error::new(format!("{}: StringToHashBucketFast expects string tensor", node.name)))?;
    let nb = node.int("num_buckets", 1).max(1) as u64;
    let out: Vec<f32> = strs.iter().map(|s| (farmhash64(s.as_bytes()) % nb) as f32).collect();
    Ok(Tensor::new(x.shape.clone(), out))
}

fn tf_string_hash_strong(node: &Node, x: &Tensor) -> Result<Tensor> {
    let strs = x.as_strings().ok_or_else(|| Error::new(format!("{}: StringToHashBucketStrong expects string tensor", node.name)))?;
    let nb = node.int("num_buckets", 1).max(1) as u64;
    let key = node.ints("key").unwrap_or_default();
    let k0 = key.first().copied().unwrap_or(0) as u64;
    let k1 = key.get(1).copied().unwrap_or(0) as u64;
    let out: Vec<f32> = strs.iter().map(|s| (siphash24(s.as_bytes(), k0, k1) % nb) as f32).collect();
    Ok(Tensor::new(x.shape.clone(), out))
}

/// Google FarmHash64 (`farmhash::Fingerprint64`), matching TensorFlow's `Fingerprint64` bit-exact.
pub fn farmhash64(b: &[u8]) -> u64 {
    const K0: u64 = 0xc3a5_c85c_97cb_3127;
    const K1: u64 = 0xb492_b66f_be98_f273;
    const K2: u64 = 0x9ae1_6a3b_2f90_404f;
    let fetch64 = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let fetch32 = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64;
    let shift_mix = |v: u64| v ^ (v >> 47);
    let hash_len_16 = |u: u64, v: u64, mul: u64| -> u64 {
        let mut a = (u ^ v).wrapping_mul(mul);
        a ^= a >> 47;
        let mut b_ = (v ^ a).wrapping_mul(mul);
        b_ ^= b_ >> 47;
        b_.wrapping_mul(mul)
    };
    let n = b.len();
    if n <= 16 {
        if n >= 8 {
            let mul = K2.wrapping_add((n as u64).wrapping_mul(2));
            let a = fetch64(0).wrapping_add(K2);
            let c = fetch64(n - 8);
            let d = c.rotate_right(37).wrapping_mul(mul).wrapping_add(a);
            let e = a.rotate_right(25).wrapping_add(c).wrapping_mul(mul);
            return hash_len_16(d, e, mul);
        }
        if n >= 4 {
            let mul = K2.wrapping_add((n as u64).wrapping_mul(2));
            let a = fetch32(0);
            return hash_len_16((n as u64).wrapping_add(a << 3), fetch32(n - 4), mul);
        }
        if n > 0 {
            let a = b[0] as u32;
            let c = b[n >> 1] as u32;
            let d = b[n - 1] as u32;
            let y = a.wrapping_add(c << 8) as u64;
            let z = (n as u32).wrapping_add(d << 2) as u64;
            return shift_mix(y.wrapping_mul(K2) ^ z.wrapping_mul(K0)).wrapping_mul(K2);
        }
        return K2;
    }
    if n <= 32 {
        let mul = K2.wrapping_add((n as u64).wrapping_mul(2));
        let a = fetch64(0).wrapping_mul(K1);
        let c = fetch64(8);
        let d = fetch64(n - 8).wrapping_mul(mul);
        let e = fetch64(n - 16).wrapping_mul(K2);
        return hash_len_16(
            a.wrapping_add(c).rotate_right(43).wrapping_add(d.rotate_right(30)).wrapping_add(e),
            a.wrapping_add(c.wrapping_add(K2).rotate_right(18)).wrapping_add(d),
            mul,
        );
    }
    if n <= 64 {
        let mul = K2.wrapping_add((n as u64).wrapping_mul(2));
        let a = fetch64(0).wrapping_mul(K2);
        let c = fetch64(8);
        let d = fetch64(n - 8).wrapping_mul(mul);
        let e = fetch64(n - 16).wrapping_mul(K2);
        let y = a.wrapping_add(c).rotate_right(43).wrapping_add(d.rotate_right(30)).wrapping_add(e);
        let z = hash_len_16(y, a.wrapping_add(c.wrapping_add(K2).rotate_right(18)).wrapping_add(d), mul);
        let f = fetch64(16).wrapping_mul(mul);
        let g = fetch64(24);
        let h = y.wrapping_add(fetch64(n - 32)).wrapping_mul(mul);
        let i = z.wrapping_add(fetch64(n - 24)).wrapping_mul(mul);
        return hash_len_16(
            f.wrapping_add(g).rotate_right(43).wrapping_add(h.rotate_right(30)).wrapping_add(i),
            f.wrapping_add(g.wrapping_add(a).rotate_right(18)).wrapping_add(h),
            mul,
        );
    }
    let weak32 = |off: usize, mut a: u64, mut b_: u64| -> (u64, u64) {
        let w = fetch64(off);
        let x = fetch64(off + 8);
        let y = fetch64(off + 16);
        let z = fetch64(off + 24);
        a = a.wrapping_add(w);
        b_ = b_.wrapping_add(a).wrapping_add(z).rotate_right(21);
        let c = a;
        a = a.wrapping_add(x);
        a = a.wrapping_add(y);
        b_ = b_.wrapping_add(a.rotate_right(44));
        (a.wrapping_add(z), b_.wrapping_add(c))
    };
    let seed: u64 = 81;
    let mut x = seed;
    let mut y = seed.wrapping_mul(K1).wrapping_add(113);
    let mut z = shift_mix(y.wrapping_mul(K2).wrapping_add(113)).wrapping_mul(K2);
    let mut v = (0u64, 0u64);
    let mut w = (0u64, 0u64);
    x = x.wrapping_mul(K2).wrapping_add(fetch64(0));
    let end = ((n - 1) / 64) * 64;
    let last64 = end + ((n - 1) & 63) - 63;
    let mut pos = 0usize;
    loop {
        x = x.wrapping_add(y).wrapping_add(v.0).wrapping_add(fetch64(pos + 8)).rotate_right(37).wrapping_mul(K1);
        y = y.wrapping_add(v.1).wrapping_add(fetch64(pos + 48)).rotate_right(42).wrapping_mul(K1);
        x ^= w.1;
        y = y.wrapping_add(v.0).wrapping_add(fetch64(pos + 40));
        z = z.wrapping_add(w.0).rotate_right(33).wrapping_mul(K1);
        v = weak32(pos, v.1.wrapping_mul(K1), x.wrapping_add(w.0));
        w = weak32(pos + 32, z.wrapping_add(w.1), y.wrapping_add(fetch64(pos + 16)));
        std::mem::swap(&mut z, &mut x);
        pos += 64;
        if pos == end {
            break;
        }
    }
    let mul = K1.wrapping_add((z & 0xFF) << 1);
    pos = last64;
    w.0 = w.0.wrapping_add(((n - 1) & 63) as u64);
    v.0 = v.0.wrapping_add(w.0);
    w.0 = w.0.wrapping_add(v.0);
    x = x.wrapping_add(y).wrapping_add(v.0).wrapping_add(fetch64(pos + 8)).rotate_right(37).wrapping_mul(mul);
    y = y.wrapping_add(v.1).wrapping_add(fetch64(pos + 48)).rotate_right(42).wrapping_mul(mul);
    x ^= w.1.wrapping_mul(9);
    y = y.wrapping_add(v.0.wrapping_mul(9)).wrapping_add(fetch64(pos + 40));
    z = z.wrapping_add(w.0).rotate_right(33).wrapping_mul(mul);
    v = weak32(pos, v.1.wrapping_mul(mul), x.wrapping_add(w.0));
    w = weak32(pos + 32, z.wrapping_add(w.1), y.wrapping_add(fetch64(pos + 16)));
    std::mem::swap(&mut z, &mut x);
    hash_len_16(
        hash_len_16(v.0, w.0, mul).wrapping_add(shift_mix(y).wrapping_mul(K0)).wrapping_add(z),
        hash_len_16(v.1, w.1, mul).wrapping_add(x),
        mul,
    )
}

/// SipHash-2-4 (used by TensorFlow's `StringToHashBucketStrong`).
pub fn siphash24(data: &[u8], k0: u64, k1: u64) -> u64 {
    let mut v0 = 0x736f_6d65_7073_6575u64 ^ k0;
    let mut v1 = 0x646f_7261_6e64_6f6du64 ^ k1;
    let mut v2 = 0x6c79_6765_6e65_7261u64 ^ k0;
    let mut v3 = 0x7465_6462_7974_6573u64 ^ k1;
    let sipround = |v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64| {
        *v0 = v0.wrapping_add(*v1);
        *v1 = v1.rotate_left(13);
        *v1 ^= *v0;
        *v0 = v0.rotate_left(32);
        *v2 = v2.wrapping_add(*v3);
        *v3 = v3.rotate_left(16);
        *v3 ^= *v2;
        *v0 = v0.wrapping_add(*v3);
        *v3 = v3.rotate_left(21);
        *v3 ^= *v0;
        *v2 = v2.wrapping_add(*v1);
        *v1 = v1.rotate_left(17);
        *v1 ^= *v2;
        *v2 = v2.rotate_left(32);
    };
    let n = data.len();
    let full = (n / 8) * 8;
    for chunk in data[..full].chunks_exact(8) {
        let m = u64::from_le_bytes(chunk.try_into().unwrap());
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }
    let mut last = ((n & 0xFF) as u64) << 56;
    for (j, &byte) in data[full..].iter().enumerate() {
        last |= (byte as u64) << (8 * j);
    }
    v3 ^= last;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= last;
    v2 ^= 0xFF;
    for _ in 0..4 {
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    }
    v0 ^ v1 ^ v2 ^ v3
}
