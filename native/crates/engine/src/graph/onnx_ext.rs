//! Extended ONNX operators (opsets 1–29, `ai.onnx` and `ai.onnx.ml` 4–5):
//!
//! - Attention & LLM: `Attention` (opset 23–25), `LinearAttention` (27/29), `CausalConvWithState`
//!   (27/29), `RMSNormalization` (23), `RotaryEmbedding` (23), `TensorScatter` (24), `GeGLU` (29),
//!   `SwiGLU` (28), `GroupedMatMul` (29).
//! - Vision & Geometry: `AffineGrid`, `DeformConv`, `Col2Im`, `CenterCropPad`, `MaxRoiPool`,
//!   `MaxUnpool`, `RoiAlign`, `GlobalLpPool`, `ImageDecoder`.
//! - Signal & Windowing: `DFT`, `STFT`, `HannWindow`, `HammingWindow`, `BlackmanWindow`,
//!   `MelWeightMatrix`.
//! - Bitwise & Packing: `BitCast`, `BitwiseAnd`, `BitwiseNot`, `BitwiseOr`, `BitwiseXor`,
//!   `DequantizePacked`, `Pack`, `Unpack`.
//! - Math, Probability & Loss: `CumProd`, `LogCumSumExp`, `Det`, `Bernoulli`, `Multinomial`,
//!   `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike`,
//!   `NegativeLogLikelihoodLoss`, `SoftmaxCrossEntropyLoss`.
//! - Optional, Sequence, Indexing & Strings: `Optional`, `OptionalHasElement`,
//!   `OptionalGetElement`, `ReverseSequence`, `Unique`, `RegexFullMatch`, `StringConcat`,
//!   `StringSplit`, `TfIdfVectorizer`.
//! - `ai.onnx.ml` 4–5: `TreeEnsemble` (opset 5), `LabelEncoder` (opset 4 tensor attributes).

use std::collections::HashMap;
use std::f64::consts::PI;

use super::{ops, Node, Scope, Tensor};
use modeldive_core::{bail, Error, Json, Result};

/// Hooks that must run before `seq::eval` (e.g. `ai.onnx.ml` opset 4 `LabelEncoder` with tensor
/// attributes, where `seq::eval` only reads list attributes).
pub fn eval_pre(node: &Node, ins: &[Option<&Tensor>], _scope: &Scope) -> Result<Option<Vec<Tensor>>> {
    if node.op == "LabelEncoder"
        && (node.attrs.get("keys_tensor").is_some()
            || node.attrs.get("values_tensor").is_some()
            || node.attrs.get("default_tensor").is_some())
    {
        return Ok(Some(vec![label_encoder_v4(node, ops::input(ins, 0, node)?)?]));
    }
    Ok(None)
}

pub fn eval(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Option<Vec<Tensor>>> {
    let x = || ops::input(ins, 0, node);
    let one = |t: Tensor| Ok(Some(vec![t]));
    match node.op.as_str() {
        // Bitwise & bit-reinterpretation
        "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" => one(bitwise_binary(node, x()?, ops::input(ins, 1, node)?, scope)?),
        "BitwiseNot" => one(bitwise_not(node, x()?, scope)),
        "BitCast" => one(bitcast(node, x()?, scope)?),

        // Gated activations & LLM / state-space ops
        "GeGLU" => one(geglu(node, x()?, ops::input(ins, 1, node)?)?),
        "SwiGLU" => one(swiglu(node, x()?, ops::input(ins, 1, node)?)?),
        "GroupedMatMul" => one(grouped_matmul(node, x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?, ops::optional(ins, 3))?),
        "RMSNormalization" => one(rms_norm(node, x()?, ops::input(ins, 1, node)?)?),
        "RotaryEmbedding" => one(rotary_embedding(node, x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?, ops::optional(ins, 3))?),
        "TensorScatter" => one(tensor_scatter(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?),
        "Attention" => Ok(Some(attention(node, ins, scope)?)),
        "CausalConvWithState" => Ok(Some(causal_conv_with_state(node, ins)?)),
        "LinearAttention" => Ok(Some(linear_attention(node, ins)?)),

        // Reductions, cumulative & matrix ops
        "CumProd" => {
            let x = x()?;
            let ax = ops::axis(ops::input(ins, 1, node)?.data.first().copied().unwrap_or(0.0) as i64, x.shape.len())?;
            one(cumprod(x, ax, node.int("exclusive", 0) == 1, node.int("reverse", 0) == 1))
        }
        "LogCumSumExp" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", 0), x.shape.len())?;
            one(log_cumsum_exp(x, ax))
        }
        "Det" => one(det(x()?)?),
        "GlobalLpPool" => one(global_lp_pool(x()?, node.int("p", 2) as f32)?),

        // Geometry, vision & pooling
        "AffineGrid" => one(affine_grid(node, x()?, ops::input(ins, 1, node)?)?),
        "DeformConv" => one(deform_conv(node, x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?, ops::optional(ins, 3), ops::optional(ins, 4))?),
        "Col2Im" => one(col2im(node, x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?)?),
        "CenterCropPad" => one(center_crop_pad(node, x()?, ops::input(ins, 1, node)?)?),
        "MaxRoiPool" => one(max_roi_pool(node, x()?, ops::input(ins, 1, node)?)?),
        "MaxUnpool" => one(max_unpool(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?),
        "RoiAlign" => one(roi_align(node, x()?, ops::input(ins, 1, node)?, ops::input(ins, 2, node)?)?),
        "ImageDecoder" => one(image_decoder(node, x()?)?),

        // Signal processing & windowing
        "HannWindow" => one(window_fn(node, x()?, WindowKind::Hann)?),
        "HammingWindow" => one(window_fn(node, x()?, WindowKind::Hamming)?),
        "BlackmanWindow" => one(window_fn(node, x()?, WindowKind::Blackman)?),
        "DFT" => one(dft(node, ins, scope.opset)?),
        "STFT" => one(stft(node, ins)?),
        "MelWeightMatrix" => one(mel_weight_matrix(node, ins)?),

        // Random & probability
        "RandomNormal" => one(random_normal(node, None)?),
        "RandomNormalLike" => one(random_normal(node, Some(&x()?.shape))?),
        "RandomUniform" => one(random_uniform(node, None)?),
        "RandomUniformLike" => one(random_uniform(node, Some(&x()?.shape))?),
        "Bernoulli" => one(bernoulli(node, x()?)?),
        "Multinomial" => one(multinomial(node, x()?)?),

        // Losses
        "NegativeLogLikelihoodLoss" => one(nll_loss(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?),
        "SoftmaxCrossEntropyLoss" => Ok(Some(softmax_ce_loss(node, x()?, ops::input(ins, 1, node)?, ops::optional(ins, 2))?)),

        // Quantized & bit-packing
        "DequantizePacked" => one(dequantize_packed(node, x()?)?),
        "Pack" => one(pack(node, x()?)?),
        "Unpack" => one(unpack(node, x()?, ops::input(ins, 1, node)?, scope)?),

        // Optional, sequence, indexing & strings
        "Optional" => one(Tensor::optional(ops::optional(ins, 0).cloned())),
        "OptionalHasElement" => {
            let has = match ops::optional(ins, 0) {
                None => false,
                Some(t) => match t.as_optional() {
                    Some(inner) => inner.is_some(),
                    None => true,
                },
            };
            one(Tensor::scalar(has as u8 as f32))
        }
        "OptionalGetElement" => {
            let t = x()?;
            match t.as_optional() {
                Some(Some(inner)) => one(inner.clone()),
                Some(None) => bail!("{}: OptionalGetElement on an empty Optional", node.name),
                None => one(t.clone()),
            }
        }
        "ReverseSequence" => one(reverse_sequence(node, x()?, ops::input(ins, 1, node)?)?),
        "Unique" => Ok(Some(unique(node, x()?)?)),
        "RegexFullMatch" => one(regex_full_match(node, x()?)?),
        "StringConcat" => one(string_concat(x()?, ops::input(ins, 1, node)?)?),
        "StringSplit" => Ok(Some(string_split(node, x()?)?)),
        "TfIdfVectorizer" => one(tfidf_vectorizer(node, x()?)?),

        // ai.onnx.ml opset 5 unified TreeEnsemble
        "TreeEnsemble" => one(tree_ensemble_v5(node, x()?)?),

        _ => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------------
// Bitwise & BitCast

fn mask_int(v: i64, dtype: Option<&str>) -> f32 {
    match dtype {
        Some("uint8" | "U8") => (v as u8) as f32,
        Some("int8" | "I8") => (v as i8) as f32,
        Some("uint16" | "U16") => (v as u16) as f32,
        Some("int16" | "I16") => (v as i16) as f32,
        Some("uint32" | "U32") => (v as u32) as f32,
        Some("int32" | "I32") => (v as i32) as f32,
        Some("uint64" | "U64") => (v as u64) as f32,
        Some("int64" | "I64") => v as f32,
        _ => (v as i32) as f32,
    }
}

fn bitwise_binary(node: &Node, a: &Tensor, b: &Tensor, scope: &Scope) -> Result<Tensor> {
    let dtype = node.inputs.first().and_then(|n| scope.dtype(n));
    let op = node.op.as_str();
    ops::binary(a, b, |x, y| {
        let (xi, yi) = (x as i64, y as i64);
        let r = match op {
            "BitwiseAnd" => xi & yi,
            "BitwiseOr" => xi | yi,
            _ => xi ^ yi,
        };
        mask_int(r, dtype)
    })
}

fn bitwise_not(node: &Node, x: &Tensor, scope: &Scope) -> Tensor {
    let dtype = node.inputs.first().and_then(|n| scope.dtype(n));
    let data = x.data.iter().map(|&v| mask_int(!(v as i64), dtype)).collect();
    Tensor::new(x.shape.clone(), data)
}

fn f8e4m3fn_bits_to_f32(b: u8) -> f32 {
    let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 15 && man == 7 {
        f32::NAN
    } else if exp == 0 {
        s * (man as f32) * 2.0f32.powi(-9)
    } else {
        s * (1.0 + (man as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

fn f32_to_f8e4m3fn_bits(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7E;
    }
    let mut best = 0u8;
    let mut best_d = f32::INFINITY;
    for code in 0..=0x7Eu8 {
        let d = (f8e4m3fn_bits_to_f32(code) - a).abs();
        if d < best_d {
            best_d = d;
            best = code;
        }
    }
    sign | best
}

fn f8e5m2_bits_to_f32(b: u8) -> f32 {
    let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 2) & 0x1F;
    let man = b & 0x03;
    if exp == 31 {
        if man == 0 { s * f32::INFINITY } else { f32::NAN }
    } else if exp == 0 {
        s * (man as f32) * 2.0f32.powi(-16)
    } else {
        s * (1.0 + (man as f32) / 4.0) * 2.0f32.powi(exp as i32 - 15)
    }
}

fn f32_to_f8e5m2_bits(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    if v.is_infinite() {
        return sign | 0x7C;
    }
    let a = v.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 57344.0 {
        return sign | 0x7B;
    }
    let mut best = 0u8;
    let mut best_d = f32::INFINITY;
    for code in 0..=0x7Bu8 {
        let d = (f8e5m2_bits_to_f32(code) - a).abs();
        if d < best_d {
            best_d = d;
            best = code;
        }
    }
    sign | best
}

fn bitcast(node: &Node, x: &Tensor, scope: &Scope) -> Result<Tensor> {
    let to = node.int("to", 1);
    let from = node
        .inputs
        .first()
        .and_then(|n| scope.dtype(n))
        .and_then(ops::dtype_code)
        .unwrap_or(1);
    let width = |dt: i64| -> usize {
        match dt {
            2 | 3 | 9 | 17 | 18 | 19 | 20 => 1,
            4 | 5 | 10 | 16 => 2,
            1 | 6 | 12 => 4,
            7 | 11 | 13 => 8,
            _ => 0,
        }
    };
    let (wf, wt) = (width(from), width(to));
    if wf == 0 || wt == 0 || wf != wt {
        bail!("{}: BitCast from dtype {from} ({wf}B) to {to} ({wt}B) requires equal bit-width", node.name);
    }
    let data: Vec<f32> = x
        .data
        .iter()
        .map(|&v| match wf {
            1 => {
                let b: u8 = match from {
                    3 => (v as i8) as u8,
                    9 => (v != 0.0) as u8,
                    17 | 18 => f32_to_f8e4m3fn_bits(v),
                    19 | 20 => f32_to_f8e5m2_bits(v),
                    _ => v as u8,
                };
                match to {
                    3 => (b as i8) as f32,
                    9 => (b != 0) as u8 as f32,
                    17 | 18 => f8e4m3fn_bits_to_f32(b),
                    19 | 20 => f8e5m2_bits_to_f32(b),
                    _ => b as f32,
                }
            }
            2 => {
                let bits: u16 = match from {
                    10 => ops::f32_to_f16_bits(v),
                    16 => ops::f32_to_bf16_bits(v),
                    5 => (v as i16) as u16,
                    _ => v as u16,
                };
                match to {
                    10 => ops::f16_bits_to_f32(bits),
                    16 => f32::from_bits((bits as u32) << 16),
                    5 => (bits as i16) as f32,
                    _ => bits as f32,
                }
            }
            4 => {
                let bits: u32 = match from {
                    1 => v.to_bits(),
                    6 => (v as i32) as u32,
                    _ => v as u32,
                };
                match to {
                    1 => f32::from_bits(bits),
                    6 => (bits as i32) as f32,
                    _ => bits as f32,
                }
            }
            8 => {
                let bits: u64 = match from {
                    11 => (v as f64).to_bits(),
                    7 => (v as i64) as u64,
                    _ => v as u64,
                };
                match to {
                    11 => f64::from_bits(bits) as f32,
                    7 => (bits as i64) as f32,
                    _ => bits as f32,
                }
            }
            _ => v,
        })
        .collect();
    Ok(Tensor::new(x.shape.clone(), data))
}

// ---------------------------------------------------------------------------------------------
// Gated activations, GroupedMatMul, RMSNormalization, RotaryEmbedding, TensorScatter

fn geglu(node: &Node, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape != b.shape {
        bail!("{}: GeGLU requires matching shapes, got {:?} and {:?}", node.name, a.shape, b.shape);
    }
    let approx = node.str("approximate").unwrap_or("none");
    let tanh_approx = match approx {
        "none" => false,
        "tanh" => true,
        other => bail!("{}: GeGLU approximate {other:?} is invalid", node.name),
    };
    let data: Vec<f32> = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&ga, &vb)| {
            let g = if tanh_approx {
                0.5 * ga * (1.0 + (0.797_884_6 * (ga + 0.044_715 * ga * ga * ga)).tanh())
            } else {
                0.5 * ga * (1.0 + crate::ops::erf(ga / std::f32::consts::SQRT_2))
            };
            g * vb
        })
        .collect();
    Ok(Tensor::new(a.shape.clone(), data))
}

fn swiglu(node: &Node, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape != b.shape {
        bail!("{}: SwiGLU requires matching shapes, got {:?} and {:?}", node.name, a.shape, b.shape);
    }
    let alpha = node.float("alpha", 1.0);
    let data: Vec<f32> = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&ga, &vb)| ga * ops::sigmoid(alpha * ga) * vb)
        .collect();
    Ok(Tensor::new(a.shape.clone(), data))
}

fn grouped_matmul(node: &Node, input: &Tensor, weights: &Tensor, group_indices: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    if input.shape.len() != 2 || weights.shape.len() != 3 || group_indices.shape.len() != 2 {
        bail!(
            "{}: GroupedMatMul expects input [M,K], weights [G,K,N]/[G,N,K], group_indices [M,S]",
            node.name
        );
    }
    let trans_b = node.int("transB", 0) != 0;
    let (m, k) = (input.shape[0], input.shape[1]);
    let g = weights.shape[0];
    let (wk, n) = if trans_b { (weights.shape[2], weights.shape[1]) } else { (weights.shape[1], weights.shape[2]) };
    if wk != k || group_indices.shape[0] != m {
        bail!("{}: GroupedMatMul shape mismatch input={:?} weights={:?} indices={:?}", node.name, input.shape, weights.shape, group_indices.shape);
    }
    let s = group_indices.shape[1];
    ops::checked_numel(&[m, s, n], "GroupedMatMul")?;
    let mut out = vec![0.0f32; m * s * n];
    for mi in 0..m {
        let row = &input.data[mi * k..(mi + 1) * k];
        for si in 0..s {
            let gi_raw = group_indices.data[mi * s + si] as i64;
            if gi_raw < 0 || gi_raw as usize >= g {
                bail!("{}: GroupedMatMul group index {gi_raw} outside 0..{g}", node.name);
            }
            let gi = gi_raw as usize;
            let dst = &mut out[(mi * s + si) * n..(mi * s + si + 1) * n];
            let wbase = gi * k * n;
            if trans_b {
                for ni in 0..n {
                    let wrow = &weights.data[wbase + ni * k..wbase + (ni + 1) * k];
                    let mut acc = 0.0f64;
                    for ki in 0..k {
                        acc += row[ki] as f64 * wrow[ki] as f64;
                    }
                    dst[ni] = acc as f32;
                }
            } else {
                for ki in 0..k {
                    let a = row[ki];
                    let wrow = &weights.data[wbase + ki * n..wbase + (ki + 1) * n];
                    for ni in 0..n {
                        dst[ni] += a * wrow[ni];
                    }
                }
            }
            if let Some(b) = bias {
                let brow = &b.data[gi * n..(gi + 1) * n];
                for ni in 0..n {
                    dst[ni] += brow[ni];
                }
            }
        }
    }
    Ok(Tensor::new(vec![m, s, n], out))
}

fn rms_norm(node: &Node, x: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let ax = ops::axis(node.int("axis", -1), x.shape.len())?;
    let eps = node.float("epsilon", 1e-5) as f64;
    let per = ops::numel(&x.shape[ax..]).max(1);
    let mut out = x.data.clone();
    for chunk in out.chunks_mut(per) {
        let mean_sq = chunk.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / per as f64;
        let inv = (1.0 / (mean_sq + eps).sqrt()) as f32;
        for v in chunk.iter_mut() {
            *v *= inv;
        }
    }
    let normalized = Tensor::new(x.shape.clone(), out);
    ops::binary(&normalized, scale, |a, b| a * b)
}

fn rotary_embedding(node: &Node, x: &Tensor, cos_cache: &Tensor, sin_cache: &Tensor, pos_ids: Option<&Tensor>) -> Result<Tensor> {
    let orig_shape = x.shape.clone();
    let interleaved = node.int("interleaved", 0) != 0;
    let (work, batch, seq_len, num_heads, head_size) = match orig_shape.len() {
        4 => {
            // [B, H, S, D] -> [B, S, H, D]
            let t = ops::transpose(x, &[0, 2, 1, 3]);
            let (b, s, h, d) = (t.shape[0], t.shape[1], t.shape[2], t.shape[3]);
            (t, b, s, h, d)
        }
        3 => {
            let (b, s, hidden) = (orig_shape[0], orig_shape[1], orig_shape[2]);
            let h = node.int("num_heads", 0) as usize;
            if h == 0 || !hidden.is_multiple_of(h) {
                bail!("{}: RotaryEmbedding 3D input {:?} requires valid num_heads", node.name, orig_shape);
            }
            let d = hidden / h;
            (Tensor::new(vec![b, s, h, d], x.data.clone()), b, s, h, d)
        }
        r => bail!("{}: RotaryEmbedding expects 3D or 4D input, got rank {r}", node.name),
    };
    let rot_dim = match node.int("rotary_embedding_dim", 0) {
        0 => head_size,
        v if v > 0 && (v as usize) <= head_size => v as usize,
        v => bail!("{}: RotaryEmbedding invalid rotary_embedding_dim {v}", node.name),
    };
    if !rot_dim.is_multiple_of(2) {
        bail!("{}: RotaryEmbedding rotary_embedding_dim {rot_dim} must be even", node.name);
    }
    let half = rot_dim / 2;
    let mut out = work.data.clone();
    for b in 0..batch {
        for s in 0..seq_len {
            let (cos_slice, sin_slice): (&[f32], &[f32]) = if let Some(pids) = pos_ids {
                let pid = pids.data[b * seq_len + s] as usize;
                let off = pid * half;
                if off + half > cos_cache.data.len() || off + half > sin_cache.data.len() {
                    bail!("{}: RotaryEmbedding position_id {pid} out of cache bounds", node.name);
                }
                (&cos_cache.data[off..off + half], &sin_cache.data[off..off + half])
            } else if cos_cache.shape.len() == 3 {
                let off = (b * seq_len + s) * half;
                (&cos_cache.data[off..off + half], &sin_cache.data[off..off + half])
            } else {
                let off = s * half;
                (&cos_cache.data[off..off + half], &sin_cache.data[off..off + half])
            };
            for h in 0..num_heads {
                let base = ((b * seq_len + s) * num_heads + h) * head_size;
                if interleaved {
                    for i in 0..half {
                        let x1 = work.data[base + 2 * i];
                        let x2 = work.data[base + 2 * i + 1];
                        let (c, sn) = (cos_slice[i], sin_slice[i]);
                        out[base + 2 * i] = c * x1 - sn * x2;
                        out[base + 2 * i + 1] = sn * x1 + c * x2;
                    }
                } else {
                    for i in 0..half {
                        let x1 = work.data[base + i];
                        let x2 = work.data[base + half + i];
                        let (c, sn) = (cos_slice[i], sin_slice[i]);
                        out[base + i] = c * x1 - sn * x2;
                        out[base + half + i] = sn * x1 + c * x2;
                    }
                }
            }
        }
    }
    let res = Tensor::new(vec![batch, seq_len, num_heads, head_size], out);
    if orig_shape.len() == 3 {
        Ok(Tensor::new(orig_shape, res.data))
    } else {
        Ok(ops::transpose(&res, &[0, 2, 1, 3]))
    }
}

fn tensor_scatter(node: &Node, past: &Tensor, update: &Tensor, write_indices: Option<&Tensor>) -> Result<Tensor> {
    let rank = past.shape.len();
    if rank < 2 || update.shape.len() != rank {
        bail!("{}: TensorScatter rank mismatch {:?} vs {:?}", node.name, past.shape, update.shape);
    }
    let ax = ops::axis(node.int("axis", -2), rank)?;
    if ax == 0 {
        bail!("{}: TensorScatter axis cannot be 0", node.name);
    }
    let max_seq = past.shape[ax];
    let upd_seq = update.shape[ax];
    if upd_seq > max_seq {
        bail!("{}: TensorScatter update len {upd_seq} exceeds cache len {max_seq}", node.name);
    }
    for d in 0..rank {
        if d != ax && past.shape[d] != update.shape[d] {
            bail!("{}: TensorScatter shape mismatch on axis {d}", node.name);
        }
    }
    let circular = node.str("mode") == Some("circular");
    let mut out = past.data.clone();
    let outer: usize = past.shape[..ax].iter().product();
    let inner: usize = past.shape[ax + 1..].iter().product();
    let batch_stride = outer / past.shape[0].max(1);
    for o in 0..outer {
        let b = o / batch_stride.max(1);
        let widx = write_indices.and_then(|t| t.data.get(b).copied()).unwrap_or(0.0) as i64;
        for s in 0..upd_seq {
            let mut target = widx + s as i64;
            if circular {
                target = target.rem_euclid(max_seq as i64);
            }
            if target < 0 || target as usize >= max_seq {
                bail!("{}: TensorScatter write index {target} outside 0..{max_seq}", node.name);
            }
            let dst_off = (o * max_seq + target as usize) * inner;
            let src_off = (o * upd_seq + s) * inner;
            out[dst_off..dst_off + inner].copy_from_slice(&update.data[src_off..src_off + inner]);
        }
    }
    Ok(Tensor::new(past.shape.clone(), out))
}

// ---------------------------------------------------------------------------------------------
// ONNX Attention (opset 23/24/25)

fn attention(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<Vec<Tensor>> {
    let q_in = ops::input(ins, 0, node)?;
    let k_in = ops::input(ins, 1, node)?;
    let v_in = ops::input(ins, 2, node)?;
    let mask_in = ops::optional(ins, 3);
    let past_k = ops::optional(ins, 4);
    let past_v = ops::optional(ins, 5);
    let nonpad = ops::optional(ins, 6);

    let rank = q_in.shape.len();
    if rank != 3 && rank != 4 {
        bail!("{}: Attention expects 3D or 4D Q/K/V, got {:?}", node.name, q_in.shape);
    }
    let (q4, k4, v4, b, hq, hkv, sq, dk, dv) = if rank == 4 {
        let (b, hq, sq, dk) = (q_in.shape[0], q_in.shape[1], q_in.shape[2], q_in.shape[3]);
        let (hkv, dv) = (k_in.shape[1], v_in.shape[3]);
        (q_in.clone(), k_in.clone(), v_in.clone(), b, hq, hkv, sq, dk, dv)
    } else {
        let (b, sq, qh) = (q_in.shape[0], q_in.shape[1], q_in.shape[2]);
        let sk = k_in.shape[1];
        let hq = node.int("q_num_heads", 0) as usize;
        let hkv = node.int("kv_num_heads", 0) as usize;
        if hq == 0 || hkv == 0 || !qh.is_multiple_of(hq) || !k_in.shape[2].is_multiple_of(hkv) || !v_in.shape[2].is_multiple_of(hkv) {
            bail!("{}: Attention 3D inputs require valid q_num_heads and kv_num_heads", node.name);
        }
        let dk = qh / hq;
        let dv = v_in.shape[2] / hkv;
        let q4 = ops::transpose(&Tensor::new(vec![b, sq, hq, dk], q_in.data.clone()), &[0, 2, 1, 3]);
        let k4 = ops::transpose(&Tensor::new(vec![b, sk, hkv, dk], k_in.data.clone()), &[0, 2, 1, 3]);
        let v4 = ops::transpose(&Tensor::new(vec![b, sk, hkv, dv], v_in.data.clone()), &[0, 2, 1, 3]);
        (q4, k4, v4, b, hq, hkv, sq, dk, dv)
    };
    if hkv == 0 || !hq.is_multiple_of(hkv) {
        bail!("{}: Attention q_num_heads ({hq}) must be a multiple of kv_num_heads ({hkv})", node.name);
    }

    let (present_k, present_v, past_len) = match (past_k, past_v) {
        (Some(pk), Some(pv)) => {
            let pl = pk.shape[2];
            (ops::concat(&[pk, &k4], 2)?, ops::concat(&[pv, &v4], 2)?, Some(pl))
        }
        (None, None) => (k4, v4, None),
        _ => bail!("{}: Attention past_key and past_value must be provided together", node.name),
    };
    let total_sk = present_k.shape[2];
    let scale = match node.float("scale", 0.0) {
        s if s != 0.0 => s as f64,
        _ => 1.0 / (dk as f64).sqrt(),
    };
    let sqrt_scale = scale.sqrt();
    let is_causal = node.int("is_causal", 0) != 0;
    let softcap = node.float("softcap", 0.0) as f64;
    let left_win = node.int("left_window_size", -1);
    let right_win = node.int("right_window_size", -1);
    let qk_mode = node.int("qk_matmul_output_mode", 0);
    let mask_is_bool = node.inputs.get(3).and_then(|n| scope.dtype(n)) == Some("bool");

    // Precompute mask broadcast helper for shape broadcastable to [B, hq, sq, mask_sk]
    let mask_info = mask_in.map(|m| {
        let target = [b, hq, sq, m.shape.last().copied().unwrap_or(total_sk)];
        let m_sk = *m.shape.last().unwrap_or(&1);
        let own = ops::strides(&m.shape);
        let lead = 4usize.saturating_sub(m.shape.len());
        let mut st = [0usize; 4];
        for d in 0..4 {
            if d >= lead {
                let sd = m.shape[d - lead];
                st[d] = if sd == 1 && target[d] != 1 { 0 } else { own[d - lead] };
            }
        }
        (m, st, m_sk)
    });

    let group_size = hq / hkv;
    let mut y4 = vec![0.0f32; b * hq * sq * dv];
    let mut qk_out = vec![0.0f32; b * hq * sq * total_sk];
    let mut scores = vec![0.0f64; total_sk];
    let mut probs = vec![0.0f64; total_sk];

    for bi in 0..b {
        let valid_kv = nonpad.and_then(|t| t.data.get(bi).copied()).map(|v| (v as usize).min(total_sk));
        let offset: i64 = if let Some(pl) = past_len {
            pl as i64
        } else if let Some(vkv) = valid_kv {
            vkv as i64 - sq as i64
        } else {
            0
        };
        for h in 0..hq {
            let kvh = h / group_size;
            for i in 0..sq {
                let qrow = &q4.data[((bi * hq + h) * sq + i) * dk..((bi * hq + h) * sq + i + 1) * dk];
                let q_abs = offset + i as i64;
                let mut max_s = f64::NEG_INFINITY;
                for (j, sc) in scores.iter_mut().enumerate() {
                    let krow = &present_k.data[((bi * hkv + kvh) * total_sk + j) * dk..((bi * hkv + kvh) * total_sk + j + 1) * dk];
                    let mut dot = 0.0f64;
                    for d in 0..dk {
                        dot += (qrow[d] as f64 * sqrt_scale) * (krow[d] as f64 * sqrt_scale);
                    }
                    let raw = dot;
                    let capped = if softcap > 0.0 { softcap * (raw / softcap).tanh() } else { raw };
                    let mut biased = capped;
                    let mut disallowed = false;
                    if let Some(vkv) = valid_kv {
                        if j >= vkv {
                            disallowed = true;
                        }
                    }
                    if is_causal && (j as i64) > q_abs {
                        disallowed = true;
                    }
                    if left_win >= 0 && (j as i64) < q_abs - left_win {
                        disallowed = true;
                    }
                    if right_win >= 0 && (j as i64) > q_abs + right_win {
                        disallowed = true;
                    }
                    if let Some((m, st, m_sk)) = &mask_info {
                        if j >= *m_sk && *m_sk != 1 {
                            disallowed = true;
                        } else {
                            let mj = if *m_sk == 1 { 0 } else { j };
                            let mval = m.data[bi * st[0] + h * st[1] + i * st[2] + mj * st[3]];
                            if mask_is_bool {
                                if mval == 0.0 {
                                    disallowed = true;
                                }
                            } else {
                                biased += mval as f64;
                            }
                        }
                    }
                    if disallowed {
                        biased = f64::NEG_INFINITY;
                    }
                    *sc = biased;
                    if biased > max_s {
                        max_s = biased;
                    }
                    let qk_idx = ((bi * hq + h) * sq + i) * total_sk + j;
                    match qk_mode {
                        0 => qk_out[qk_idx] = raw as f32,
                        1 => qk_out[qk_idx] = capped as f32,
                        2 => qk_out[qk_idx] = biased as f32,
                        _ => {}
                    }
                }
                if max_s == f64::NEG_INFINITY {
                    // Fully masked query row: output zeros (not NaN) for Y and mode-3 qk_matmul_output.
                    for j in 0..total_sk {
                        probs[j] = 0.0;
                        if qk_mode == 3 {
                            qk_out[((bi * hq + h) * sq + i) * total_sk + j] = 0.0;
                        }
                    }
                } else {
                    let mut sum = 0.0f64;
                    for j in 0..total_sk {
                        let e = (scores[j] - max_s).exp();
                        probs[j] = e;
                        sum += e;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    for j in 0..total_sk {
                        probs[j] *= inv;
                        if qk_mode == 3 {
                            qk_out[((bi * hq + h) * sq + i) * total_sk + j] = probs[j] as f32;
                        }
                    }
                }
                let yrow = &mut y4[((bi * hq + h) * sq + i) * dv..((bi * hq + h) * sq + i + 1) * dv];
                for (j, &pj) in probs.iter().enumerate() {
                    if pj == 0.0 {
                        continue;
                    }
                    let vrow = &present_v.data[((bi * hkv + kvh) * total_sk + j) * dv..((bi * hkv + kvh) * total_sk + j + 1) * dv];
                    for d in 0..dv {
                        yrow[d] += (pj * vrow[d] as f64) as f32;
                    }
                }
            }
        }
    }

    let y = if rank == 4 {
        Tensor::new(vec![b, hq, sq, dv], y4)
    } else {
        let t = ops::transpose(&Tensor::new(vec![b, hq, sq, dv], y4), &[0, 2, 1, 3]);
        Tensor::new(vec![b, sq, hq * dv], t.data)
    };
    let qk_tensor = Tensor::new(vec![b, hq, sq, total_sk], qk_out);
    Ok(vec![y, present_k, present_v, qk_tensor])
}

fn causal_conv_with_state(node: &Node, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let input = ops::input(ins, 0, node)?;
    let weight = ops::input(ins, 1, node)?;
    let bias = ops::optional(ins, 2);
    let past = ops::optional(ins, 3);
    if input.shape.len() != 3 || weight.shape.len() != 3 || weight.shape[1] != 1 {
        bail!("{}: CausalConvWithState expects input [B,C,L] and weight [C,1,K]", node.name);
    }
    let (b, c, l) = (input.shape[0], input.shape[1], input.shape[2]);
    let k = weight.shape[2];
    let d = node.int("dilation", 1).max(1) as usize;
    if weight.shape[0] != c || k == 0 {
        bail!("{}: CausalConvWithState weight {:?} incompatible with input {:?}", node.name, weight.shape, input.shape);
    }
    let h = (k - 1) * d;
    let act = node.str("activation").unwrap_or("none");
    let use_silu = match act {
        "none" => false,
        "silu" | "swish" => true,
        other => bail!("{}: CausalConvWithState unsupported activation {other:?}", node.name),
    };
    let mut out = vec![0.0f32; b * c * l];
    let mut present = vec![0.0f32; b * c * h];
    let mut pbuf = vec![0.0f32; h + l];
    for bi in 0..b {
        for ci in 0..c {
            pbuf.fill(0.0);
            if let Some(ps) = past {
                if h > 0 {
                    let off = (bi * c + ci) * h;
                    pbuf[..h].copy_from_slice(&ps.data[off..off + h]);
                }
            }
            if l > 0 {
                let off = (bi * c + ci) * l;
                pbuf[h..h + l].copy_from_slice(&input.data[off..off + l]);
            }
            let w = &weight.data[ci * k..(ci + 1) * k];
            let bv = bias.map_or(0.0, |t| t.data[ci]);
            let o = &mut out[(bi * c + ci) * l..(bi * c + ci + 1) * l];
            for t in 0..l {
                let mut z = bv;
                for j in 0..k {
                    z += w[j] * pbuf[t + j * d];
                }
                o[t] = if use_silu { z * ops::sigmoid(z) } else { z };
            }
            if h > 0 {
                let dst = &mut present[(bi * c + ci) * h..(bi * c + ci + 1) * h];
                dst.copy_from_slice(&pbuf[l..l + h]);
            }
        }
    }
    Ok(vec![Tensor::new(vec![b, c, l], out), Tensor::new(vec![b, c, h], present)])
}

fn linear_attention(node: &Node, ins: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let q = ops::input(ins, 0, node)?;
    let k = ops::input(ins, 1, node)?;
    let v = ops::input(ins, 2, node)?;
    let past = ops::optional(ins, 3);
    let decay = ops::optional(ins, 4);
    let beta = ops::optional(ins, 5);
    if q.shape.len() != 3 || k.shape.len() != 3 || v.shape.len() != 3 {
        bail!("{}: LinearAttention expects 3D Q/K/V", node.name);
    }
    let (b, t) = (q.shape[0], q.shape[1]);
    let hq = node.int("q_num_heads", 0) as usize;
    let hkv = node.int("kv_num_heads", 0) as usize;
    let v_heads_attr = node.int("v_num_heads", 0);
    if hq == 0 || hkv == 0 || v_heads_attr < 0 {
        bail!("{}: LinearAttention invalid head counts q={hq} kv={hkv} v={v_heads_attr}", node.name);
    }
    let (hv, ho, expand_v) = if v_heads_attr > 0 {
        let hv = v_heads_attr as usize;
        if hq != hkv || !hv.is_multiple_of(hkv) {
            bail!("{}: LinearAttention v_num_heads={hv} requires q_num_heads == kv_num_heads and hv % hkv == 0", node.name);
        }
        (hv, hv, true)
    } else {
        if !hq.is_multiple_of(hkv) {
            bail!("{}: LinearAttention q_num_heads ({hq}) must be a multiple of kv_num_heads ({hkv})", node.name);
        }
        (hkv, hq, false)
    };
    let dk = q.shape[2] / hq;
    let dv = v.shape[2] / hv;
    let scale = match node.float("scale", 0.0) {
        s if s != 0.0 => s as f64,
        _ => 1.0 / (dk as f64).sqrt(),
    };
    let rule = node.str("update_rule").unwrap_or("gated_delta");
    let use_decay = matches!(rule, "gated" | "gated_delta");
    let use_delta = matches!(rule, "delta" | "gated_delta");
    if !matches!(rule, "linear" | "gated" | "delta" | "gated_delta") {
        bail!("{}: LinearAttention unknown update_rule {rule:?}", node.name);
    }
    let want_states = node.outputs.get(2).is_some_and(|s| !s.is_empty());

    let mut state = match past {
        Some(ps) => ps.data.iter().map(|&x| x as f64).collect::<Vec<f64>>(),
        None => vec![0.0f64; b * hv * dk * dv],
    };
    let mut out = vec![0.0f32; b * t * ho * dv];
    let mut states_out = if want_states { vec![0.0f32; b * t * hv * dk * dv] } else { Vec::new() };
    let mut u_vec = vec![0.0f64; dv];

    for bi in 0..b {
        for ti in 0..t {
            for h in 0..hv {
                let kh = if expand_v { h / (hv / hkv) } else { h };
                let s_off = (bi * hv + h) * dk * dv;
                let s_mat = &mut state[s_off..s_off + dk * dv];
                let k_off = (bi * t + ti) * hkv * dk + kh * dk;
                let v_off = (bi * t + ti) * hv * dv + h * dv;

                // 1. Decay
                if use_decay {
                    let dec = decay.ok_or_else(|| Error::new(format!("{}: LinearAttention rule {rule} requires decay", node.name)))?;
                    let per_key = dec.shape[2] == hv * dk;
                    if per_key {
                        let d_off = (bi * t + ti) * hv * dk + h * dk;
                        for i in 0..dk {
                            let f = (dec.data[d_off + i] as f64).exp();
                            for j in 0..dv {
                                s_mat[i * dv + j] *= f;
                            }
                        }
                    } else {
                        let f = (dec.data[(bi * t + ti) * hv + h] as f64).exp();
                        for cell in s_mat.iter_mut() {
                            *cell *= f;
                        }
                    }
                }

                // 2. Delta or direct value
                if use_delta {
                    let bt = beta.ok_or_else(|| Error::new(format!("{}: LinearAttention rule {rule} requires beta", node.name)))?;
                    let b_val = if bt.shape[2] == 1 { bt.data[bi * t + ti] } else { bt.data[(bi * t + ti) * hv + h] } as f64;
                    for j in 0..dv {
                        let mut dtk = 0.0f64;
                        for i in 0..dk {
                            dtk += s_mat[i * dv + j] * k.data[k_off + i] as f64;
                        }
                        u_vec[j] = b_val * (v.data[v_off + j] as f64 - dtk);
                    }
                } else {
                    for j in 0..dv {
                        u_vec[j] = v.data[v_off + j] as f64;
                    }
                }

                // 3. State update: S_new = D + k outer u
                for i in 0..dk {
                    let ki = k.data[k_off + i] as f64;
                    for j in 0..dv {
                        s_mat[i * dv + j] += ki * u_vec[j];
                    }
                }
                if want_states {
                    let dst = ((bi * t + ti) * hv + h) * dk * dv;
                    for p in 0..dk * dv {
                        states_out[dst + p] = s_mat[p] as f32;
                    }
                }
            }
            // 4. Output: o = scale * q^T S_new
            for oh in 0..ho {
                let (qh, sh) = if expand_v { (oh / (hv / hkv), oh) } else { (oh, oh / (hq / hkv)) };
                let q_off = (bi * t + ti) * hq * dk + qh * dk;
                let s_off = (bi * hv + sh) * dk * dv;
                let s_mat = &state[s_off..s_off + dk * dv];
                let o_off = (bi * t + ti) * ho * dv + oh * dv;
                for j in 0..dv {
                    let mut acc = 0.0f64;
                    for i in 0..dk {
                        acc += q.data[q_off + i] as f64 * s_mat[i * dv + j];
                    }
                    out[o_off + j] = (scale * acc) as f32;
                }
            }
        }
    }
    let present = Tensor::new(vec![b, hv, dk, dv], state.into_iter().map(|v| v as f32).collect());
    let mut outs = vec![Tensor::new(vec![b, t, ho * dv], out), present];
    if want_states {
        outs.push(Tensor::new(vec![b, t, hv, dk, dv], states_out));
    }
    Ok(outs)
}

// ---------------------------------------------------------------------------------------------
// CumProd, LogCumSumExp, Det, GlobalLpPool

fn cumprod(x: &Tensor, ax: usize, exclusive: bool, reverse: bool) -> Tensor {
    let outer: usize = x.shape[..ax].iter().product();
    let n = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut out = vec![0.0f32; x.numel()];
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 1.0f64;
            for s in 0..n {
                let j = if reverse { n - 1 - s } else { s };
                let at = (o * n + j) * inner + i;
                if exclusive {
                    out[at] = acc as f32;
                    acc *= x.data[at] as f64;
                } else {
                    acc *= x.data[at] as f64;
                    out[at] = acc as f32;
                }
            }
        }
    }
    Tensor::new(x.shape.clone(), out)
}

fn log_cumsum_exp(x: &Tensor, ax: usize) -> Tensor {
    let outer: usize = x.shape[..ax].iter().product();
    let n = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut out = vec![0.0f32; x.numel()];
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = f64::NEG_INFINITY;
            let mut saw_nan = false;
            let mut saw_pos_inf = false;
            for j in 0..n {
                let at = (o * n + j) * inner + i;
                let v = x.data[at] as f64;
                if v.is_nan() {
                    saw_nan = true;
                } else if v == f64::INFINITY {
                    saw_pos_inf = true;
                }
                if saw_nan {
                    out[at] = f32::NAN;
                } else if saw_pos_inf {
                    out[at] = f32::INFINITY;
                } else if acc == f64::NEG_INFINITY {
                    acc = v;
                    out[at] = acc as f32;
                } else if v == f64::NEG_INFINITY {
                    out[at] = acc as f32;
                } else {
                    let m = acc.max(v);
                    acc = m + ((acc - m).exp() + (v - m).exp()).ln();
                    out[at] = acc as f32;
                }
            }
        }
    }
    Tensor::new(x.shape.clone(), out)
}

fn det(x: &Tensor) -> Result<Tensor> {
    let r = x.shape.len();
    if r < 2 || x.shape[r - 1] != x.shape[r - 2] {
        bail!("Det: expects [..., M, M] square matrices, got {:?}", x.shape);
    }
    let m = x.shape[r - 1];
    let batch_shape = x.shape[..r - 2].to_vec();
    let batches = ops::numel(&batch_shape);
    let mut out = Vec::with_capacity(batches);
    let mut a = vec![0.0f64; m * m];
    for b in 0..batches {
        if m == 0 {
            out.push(1.0);
            continue;
        }
        let src = &x.data[b * m * m..(b + 1) * m * m];
        for i in 0..m * m {
            a[i] = src[i] as f64;
        }
        // Partial-pivoting LU decomposition.
        let mut sign = 1.0f64;
        let mut singular = false;
        for k in 0..m {
            let mut piv = k;
            let mut max_v = a[k * m + k].abs();
            for i in k + 1..m {
                let v = a[i * m + k].abs();
                if v > max_v {
                    max_v = v;
                    piv = i;
                }
            }
            if max_v == 0.0 {
                singular = true;
                break;
            }
            if piv != k {
                for j in k..m {
                    a.swap(k * m + j, piv * m + j);
                }
                sign = -sign;
            }
            let diag = a[k * m + k];
            for i in k + 1..m {
                let factor = a[i * m + k] / diag;
                for j in k + 1..m {
                    a[i * m + j] -= factor * a[k * m + j];
                }
            }
        }
        let d = if singular {
            0.0
        } else {
            let mut prod = sign;
            for k in 0..m {
                prod *= a[k * m + k];
            }
            prod
        };
        out.push(d as f32);
    }
    Ok(Tensor::new(batch_shape, out))
}

fn global_lp_pool(x: &Tensor, p: f32) -> Result<Tensor> {
    if x.shape.len() < 3 {
        bail!("GlobalLpPool: expects input rank >= 3, got {:?}", x.shape);
    }
    let (n, c) = (x.shape[0], x.shape[1]);
    let per = x.data.len() / (n * c).max(1);
    let data: Vec<f32> = x
        .data
        .chunks(per.max(1))
        .map(|chunk| chunk.iter().map(|&v| (v.abs() as f64).powf(p as f64)).sum::<f64>().powf(1.0 / p as f64) as f32)
        .collect();
    let mut shape = vec![n, c];
    shape.extend(std::iter::repeat_n(1, x.shape.len() - 2));
    Ok(Tensor::new(shape, data))
}

// ---------------------------------------------------------------------------------------------
// Vision & Geometry: AffineGrid, DeformConv, Col2Im, CenterCropPad, MaxRoiPool, MaxUnpool, RoiAlign, ImageDecoder

fn affine_grid(node: &Node, theta: &Tensor, size: &Tensor) -> Result<Tensor> {
    let align = node.int("align_corners", 0) == 1;
    let sz = size.ints();
    let lin = |len: usize| -> Vec<f64> {
        if len == 0 {
            return Vec::new();
        }
        if align {
            if len == 1 {
                vec![0.0]
            } else {
                (0..len).map(|i| -1.0 + 2.0 * i as f64 / (len - 1) as f64).collect()
            }
        } else {
            let step = 2.0 / len as f64;
            let start = -1.0 + step * 0.5;
            (0..len).map(|i| start + i as f64 * step).collect()
        }
    };
    match sz.len() {
        4 => {
            let (n, h, w) = (sz[0].max(0) as usize, sz[2].max(0) as usize, sz[3].max(0) as usize);
            if theta.shape != [n, 2, 3] {
                bail!("{}: AffineGrid 2D expects theta [{n},2,3], got {:?}", node.name, theta.shape);
            }
            ops::checked_numel(&[n, h, w, 2], "AffineGrid")?;
            let (ys, xs) = (lin(h), lin(w));
            let mut out = vec![0.0f32; n * h * w * 2];
            for b in 0..n {
                let t = &theta.data[b * 6..(b + 1) * 6];
                for yi in 0..h {
                    let y = ys[yi];
                    for xi in 0..w {
                        let x = xs[xi];
                        let off = ((b * h + yi) * w + xi) * 2;
                        out[off] = (t[0] as f64 * x + t[1] as f64 * y + t[2] as f64) as f32;
                        out[off + 1] = (t[3] as f64 * x + t[4] as f64 * y + t[5] as f64) as f32;
                    }
                }
            }
            Ok(Tensor::new(vec![n, h, w, 2], out))
        }
        5 => {
            let (n, d, h, w) = (sz[0].max(0) as usize, sz[2].max(0) as usize, sz[3].max(0) as usize, sz[4].max(0) as usize);
            if theta.shape != [n, 3, 4] {
                bail!("{}: AffineGrid 3D expects theta [{n},3,4], got {:?}", node.name, theta.shape);
            }
            ops::checked_numel(&[n, d, h, w, 3], "AffineGrid")?;
            let (zs, ys, xs) = (lin(d), lin(h), lin(w));
            let mut out = vec![0.0f32; n * d * h * w * 3];
            for b in 0..n {
                let t = &theta.data[b * 12..(b + 1) * 12];
                for zi in 0..d {
                    let z = zs[zi];
                    for yi in 0..h {
                        let y = ys[yi];
                        for xi in 0..w {
                            let x = xs[xi];
                            let off = (((b * d + zi) * h + yi) * w + xi) * 3;
                            out[off] = (t[0] as f64 * x + t[1] as f64 * y + t[2] as f64 * z + t[3] as f64) as f32;
                            out[off + 1] = (t[4] as f64 * x + t[5] as f64 * y + t[6] as f64 * z + t[7] as f64) as f32;
                            out[off + 2] = (t[8] as f64 * x + t[9] as f64 * y + t[10] as f64 * z + t[11] as f64) as f32;
                        }
                    }
                }
            }
            Ok(Tensor::new(vec![n, d, h, w, 3], out))
        }
        r => bail!("{}: AffineGrid expects 4- or 5-element size, got {r}", node.name),
    }
}

fn deform_conv(node: &Node, x: &Tensor, w: &Tensor, offset: &Tensor, bias: Option<&Tensor>, mask: Option<&Tensor>) -> Result<Tensor> {
    if x.shape.len() != 4 || w.shape.len() != 4 || offset.shape.len() != 4 {
        bail!("{}: DeformConv expects 4D X, W, offset", node.name);
    }
    let (n, ic, ih, iw) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (oc, wic, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = node.int("group", 1).max(1) as usize;
    let off_group = node.int("offset_group", 1).max(1) as usize;
    if ic != wic * group || !oc.is_multiple_of(group) || !ic.is_multiple_of(off_group) {
        bail!("{}: DeformConv group/channel mismatch", node.name);
    }
    let strides = node.ints("strides").unwrap_or_else(|| vec![1, 1]);
    let dilations = node.ints("dilations").unwrap_or_else(|| vec![1, 1]);
    let pads = node.ints("pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
    let (sh, sw) = (strides[0].max(1) as isize, strides.get(1).copied().unwrap_or(1).max(1) as isize);
    let (dh, dw) = (dilations[0].max(1) as isize, dilations.get(1).copied().unwrap_or(1).max(1) as isize);
    let (ph, pw) = (pads[0] as isize, pads.get(1).copied().unwrap_or(0) as isize);
    let (oh, ow) = (offset.shape[2], offset.shape[3]);
    let (icg, ocg, icog) = (ic / group, oc / group, ic / off_group);

    let bilinear = |plane: &[f32], y: f64, xx: f64| -> f64 {
        if y <= -1.0 || y >= ih as f64 || xx <= -1.0 || xx >= iw as f64 {
            return 0.0;
        }
        let y0 = y.floor() as isize;
        let x0 = xx.floor() as isize;
        let ty = y - y0 as f64;
        let tx = xx - x0 as f64;
        let at = |iy: isize, ix: isize| -> f64 {
            if iy < 0 || ix < 0 || iy >= ih as isize || ix >= iw as isize {
                0.0
            } else {
                plane[iy as usize * iw + ix as usize] as f64
            }
        };
        at(y0, x0) * (1.0 - ty) * (1.0 - tx)
            + at(y0, x0 + 1) * (1.0 - ty) * tx
            + at(y0 + 1, x0) * ty * (1.0 - tx)
            + at(y0 + 1, x0 + 1) * ty * tx
    };

    let mut out = vec![0.0f32; n * oc * oh * ow];
    for bi in 0..n {
        for oci in 0..oc {
            let g = oci / ocg;
            let bval = bias.map_or(0.0, |t| t.data[oci]) as f64;
            for oi in 0..oh {
                for oj in 0..ow {
                    let mut acc = bval;
                    for ici_in_g in 0..icg {
                        let ici = g * icg + ici_in_g;
                        let og = ici / icog;
                        let plane = &x.data[(bi * ic + ici) * ih * iw..(bi * ic + ici + 1) * ih * iw];
                        for ki in 0..kh {
                            for kj in 0..kw {
                                let k_idx = ki * kw + kj;
                                let off_ch = (og * kh * kw + k_idx) * 2;
                                let dy = offset.data[((bi * offset.shape[1] + off_ch) * oh + oi) * ow + oj] as f64;
                                let dx = offset.data[((bi * offset.shape[1] + off_ch + 1) * oh + oi) * ow + oj] as f64;
                                let sy = (oi as isize * sh - ph + ki as isize * dh) as f64 + dy;
                                let sx = (oj as isize * sw - pw + kj as isize * dw) as f64 + dx;
                                let sample = bilinear(plane, sy, sx);
                                let wval = w.data[((oci * icg + ici_in_g) * kh + ki) * kw + kj] as f64;
                                let mval = match mask {
                                    Some(m) => {
                                        let mch = og * kh * kw + k_idx;
                                        m.data[((bi * m.shape[1] + mch) * oh + oi) * ow + oj] as f64
                                    }
                                    None => 1.0,
                                };
                                acc += sample * wval * mval;
                            }
                        }
                    }
                    out[((bi * oc + oci) * oh + oi) * ow + oj] = acc as f32;
                }
            }
        }
    }
    Ok(Tensor::new(vec![n, oc, oh, ow], out))
}

fn col2im(node: &Node, input: &Tensor, image_shape: &Tensor, block_shape: &Tensor) -> Result<Tensor> {
    if input.shape.len() != 3 {
        bail!("{}: Col2Im expects 3D input [N, C*prod(block), L], got {:?}", node.name, input.shape);
    }
    let img_sp: Vec<usize> = image_shape.ints().into_iter().map(|v| v.max(0) as usize).collect();
    let blk_sp: Vec<usize> = block_shape.ints().into_iter().map(|v| v.max(0) as usize).collect();
    let nd = img_sp.len();
    if nd == 0 || blk_sp.len() != nd {
        bail!("{}: Col2Im mismatched image_shape {:?} and block_shape {:?}", node.name, img_sp, blk_sp);
    }
    let dilations: Vec<usize> = node.ints("dilations").map(|v| v.into_iter().map(|d| d.max(1) as usize).collect()).unwrap_or_else(|| vec![1; nd]);
    let strides: Vec<usize> = node.ints("strides").map(|v| v.into_iter().map(|s| s.max(1) as usize).collect()).unwrap_or_else(|| vec![1; nd]);
    let pads: Vec<isize> = node.ints("pads").map(|v| v.into_iter().map(|p| p as isize).collect()).unwrap_or_else(|| vec![0; 2 * nd]);
    let blk_prod: usize = blk_sp.iter().product();
    let (n, c_blk, l) = (input.shape[0], input.shape[1], input.shape[2]);
    if blk_prod == 0 || !c_blk.is_multiple_of(blk_prod) {
        bail!("{}: Col2Im channel dim {c_blk} not divisible by block product {blk_prod}", node.name);
    }
    let c = c_blk / blk_prod;
    let mut dim_col = Vec::with_capacity(nd);
    for i in 0..nd {
        let span = img_sp[i] as isize + pads[i] + pads[i + nd] - (dilations[i] * (blk_sp[i] - 1) + 1) as isize;
        if span < 0 {
            bail!("{}: Col2Im invalid spatial dimensions on axis {i}", node.name);
        }
        dim_col.push((span as usize) / strides[i] + 1);
    }
    let col_prod: usize = dim_col.iter().product();
    if col_prod != l {
        bail!("{}: Col2Im expected L={col_prod}, got {l}", node.name);
    }
    let mut out_shape = vec![n, c];
    out_shape.extend_from_slice(&img_sp);
    let img_vol: usize = img_sp.iter().product();
    let img_st = ops::strides(&img_sp);
    let blk_st = ops::strides(&blk_sp);
    let col_st = ops::strides(&dim_col);
    ops::checked_numel(&out_shape, "Col2Im")?;
    let mut out = vec![0.0f32; n * c * img_vol];
    for bi in 0..n {
        for ci in 0..c {
            let dst = &mut out[(bi * c + ci) * img_vol..(bi * c + ci + 1) * img_vol];
            for k_idx in 0..blk_prod {
                let mut k_off = vec![0usize; nd];
                for d in 0..nd {
                    k_off[d] = (k_idx / blk_st[d]) % blk_sp[d];
                }
                let src_row = &input.data[((bi * c + ci) * blk_prod + k_idx) * l..((bi * c + ci) * blk_prod + k_idx + 1) * l];
                for col_idx in 0..l {
                    let mut img_off = 0usize;
                    let mut inside = true;
                    for d in 0..nd {
                        let ic = (col_idx / col_st[d]) % dim_col[d];
                        let pos = (ic * strides[d] + k_off[d] * dilations[d]) as isize - pads[d];
                        if pos < 0 || pos >= img_sp[d] as isize {
                            inside = false;
                            break;
                        }
                        img_off += pos as usize * img_st[d];
                    }
                    if inside {
                        dst[img_off] += src_row[col_idx];
                    }
                }
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

fn center_crop_pad(node: &Node, x: &Tensor, target_shape: &Tensor) -> Result<Tensor> {
    let rank = x.shape.len();
    let axes: Vec<usize> = match node.ints("axes") {
        Some(a) => a.into_iter().map(|v| ops::axis(v, rank)).collect::<Result<_>>()?,
        None => (0..rank).collect(),
    };
    let want = target_shape.ints();
    if want.len() != axes.len() {
        bail!("{}: CenterCropPad shape length {} != axes length {}", node.name, want.len(), axes.len());
    }
    let mut out_shape = x.shape.clone();
    let mut src_start = vec![0usize; rank];
    let mut dst_start = vec![0usize; rank];
    let mut copy_len = x.shape.clone();
    for (i, &ax) in axes.iter().enumerate() {
        let tgt = want[i].max(0) as usize;
        let cur = x.shape[ax];
        out_shape[ax] = tgt;
        if cur >= tgt {
            src_start[ax] = (cur - tgt) / 2;
            dst_start[ax] = 0;
            copy_len[ax] = tgt;
        } else {
            src_start[ax] = 0;
            dst_start[ax] = (tgt - cur) / 2;
            copy_len[ax] = cur;
        }
    }
    let total_out = ops::checked_numel(&out_shape, "CenterCropPad")?;
    let mut out = vec![0.0f32; total_out];
    let copy_total = ops::numel(&copy_len);
    if copy_total > 0 {
        let src_st = ops::strides(&x.shape);
        let dst_st = ops::strides(&out_shape);
        let mut idx = vec![0usize; rank];
        for _ in 0..copy_total {
            let mut so = 0usize;
            let mut doff = 0usize;
            for d in 0..rank {
                so += (src_start[d] + idx[d]) * src_st[d];
                doff += (dst_start[d] + idx[d]) * dst_st[d];
            }
            out[doff] = x.data[so];
            for d in (0..rank).rev() {
                idx[d] += 1;
                if idx[d] < copy_len[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

fn max_roi_pool(node: &Node, x: &Tensor, rois: &Tensor) -> Result<Tensor> {
    if x.shape.len() != 4 || rois.shape.len() != 2 || rois.shape[1] != 5 {
        bail!("{}: MaxRoiPool expects 4D X and [num_rois, 5] rois", node.name);
    }
    let ps = node.ints("pooled_shape").ok_or_else(|| Error::new(format!("{}: MaxRoiPool missing pooled_shape", node.name)))?;
    let (ph, pw) = (ps[0].max(1) as usize, ps[1].max(1) as usize);
    let scale = node.float("spatial_scale", 1.0);
    let (c, h, w) = (x.shape[1], x.shape[2], x.shape[3]);
    let n_rois = rois.shape[0];
    let mut out = vec![0.0f32; n_rois * c * ph * pw];
    for r in 0..n_rois {
        let row = &rois.data[r * 5..(r + 1) * 5];
        let bi = row[0] as usize;
        let x1 = (row[1] * scale).round() as isize;
        let y1 = (row[2] * scale).round() as isize;
        let x2 = (row[3] * scale).round() as isize;
        let y2 = (row[4] * scale).round() as isize;
        let roi_h = (y2 - y1 + 1).max(1) as f32;
        let roi_w = (x2 - x1 + 1).max(1) as f32;
        let bin_h = roi_h / ph as f32;
        let bin_w = roi_w / pw as f32;
        for ch in 0..c {
            let plane = &x.data[(bi * c + ch) * h * w..(bi * c + ch + 1) * h * w];
            for py in 0..ph {
                let hstart = ((py as f32 * bin_h).floor() as isize + y1).clamp(0, h as isize);
                let hend = (((py + 1) as f32 * bin_h).ceil() as isize + y1).clamp(0, h as isize);
                for px in 0..pw {
                    let wstart = ((px as f32 * bin_w).floor() as isize + x1).clamp(0, w as isize);
                    let wend = (((px + 1) as f32 * bin_w).ceil() as isize + x1).clamp(0, w as isize);
                    let val = if hend <= hstart || wend <= wstart {
                        0.0
                    } else {
                        let mut best = f32::NEG_INFINITY;
                        for iy in hstart..hend {
                            for ix in wstart..wend {
                                best = best.max(plane[iy as usize * w + ix as usize]);
                            }
                        }
                        best
                    };
                    out[((r * c + ch) * ph + py) * pw + px] = val;
                }
            }
        }
    }
    Ok(Tensor::new(vec![n_rois, c, ph, pw], out))
}

fn max_unpool(node: &Node, x: &Tensor, indices: &Tensor, output_shape: Option<&Tensor>) -> Result<Tensor> {
    if x.shape != indices.shape || x.shape.len() < 3 {
        bail!("{}: MaxUnpool expects matching X and I of rank >= 3", node.name);
    }
    let ks = node.ints("kernel_shape").ok_or_else(|| Error::new(format!("{}: MaxUnpool missing kernel_shape", node.name)))?;
    let spatial = x.shape.len() - 2;
    let strides = node.ints("strides").unwrap_or_else(|| vec![1; spatial]);
    let pads = node.ints("pads").unwrap_or_else(|| vec![0; 2 * spatial]);
    let out_shape: Vec<usize> = if let Some(os) = output_shape {
        os.ints().into_iter().map(|v| v.max(0) as usize).collect()
    } else {
        let mut s = vec![x.shape[0], x.shape[1]];
        for a in 0..spatial {
            let dim = (x.shape[2 + a] as i64 - 1) * strides[a] + ks[a] - pads[a] - pads[a + spatial];
            s.push(dim.max(0) as usize);
        }
        s
    };
    let total = ops::checked_numel(&out_shape, "MaxUnpool")?;
    let mut out = vec![0.0f32; total];
    for (&val, &idx) in x.data.iter().zip(&indices.data) {
        let pos = idx as isize;
        if pos >= 0 && (pos as usize) < total {
            out[pos as usize] = val;
        }
    }
    Ok(Tensor::new(out_shape, out))
}

fn roi_align(node: &Node, x: &Tensor, rois: &Tensor, batch_indices: &Tensor) -> Result<Tensor> {
    if x.shape.len() != 4 || rois.shape.len() != 2 || rois.shape[1] != 4 {
        bail!("{}: RoiAlign expects 4D X and [num_rois, 4] rois", node.name);
    }
    let (c, h, w) = (x.shape[1], x.shape[2], x.shape[3]);
    let n_rois = batch_indices.numel();
    let ph = node.int("output_height", 1).max(1) as usize;
    let pw = node.int("output_width", 1).max(1) as usize;
    let sampling_ratio = node.int("sampling_ratio", 0);
    let spatial_scale = node.float("spatial_scale", 1.0) as f64;
    let mode_max = node.str("mode").unwrap_or("avg").eq_ignore_ascii_case("max");
    let half_pixel = node.str("coordinate_transformation_mode").unwrap_or("half_pixel").eq_ignore_ascii_case("half_pixel");
    let offset = if half_pixel { 0.5 } else { 0.0 };

    let mut out = vec![0.0f32; n_rois * c * ph * pw];
    for r in 0..n_rois {
        let bi = batch_indices.data[r] as usize;
        let roi_x1 = rois.data[r * 4] as f64 * spatial_scale - offset;
        let roi_y1 = rois.data[r * 4 + 1] as f64 * spatial_scale - offset;
        let roi_x2 = rois.data[r * 4 + 2] as f64 * spatial_scale - offset;
        let roi_y2 = rois.data[r * 4 + 3] as f64 * spatial_scale - offset;
        let mut roi_w = roi_x2 - roi_x1;
        let mut roi_h = roi_y2 - roi_y1;
        if !half_pixel {
            roi_w = roi_w.max(1.0);
            roi_h = roi_h.max(1.0);
        }
        let bin_h = roi_h / ph as f64;
        let bin_w = roi_w / pw as f64;
        let grid_h = if sampling_ratio > 0 { sampling_ratio as usize } else { (roi_h / ph as f64).ceil().max(1.0) as usize };
        let grid_w = if sampling_ratio > 0 { sampling_ratio as usize } else { (roi_w / pw as f64).ceil().max(1.0) as usize };
        let count = (grid_h * grid_w).max(1) as f64;

        let mut pre = Vec::with_capacity(ph * pw * grid_h * grid_w);
        for py in 0..ph {
            for px in 0..pw {
                for iy in 0..grid_h {
                    let yy = roi_y1 + py as f64 * bin_h + (iy as f64 + 0.5) * bin_h / grid_h as f64;
                    for ix in 0..grid_w {
                        let xx = roi_x1 + px as f64 * bin_w + (ix as f64 + 0.5) * bin_w / grid_w as f64;
                        if yy < -1.0 || yy > h as f64 || xx < -1.0 || xx > w as f64 {
                            pre.push((0usize, 0usize, 0usize, 0usize, 0.0f64, 0.0f64, 0.0f64, 0.0f64));
                            continue;
                        }
                        let mut y = yy.max(0.0);
                        let mut x0 = xx.max(0.0);
                        let mut y_low = y as usize;
                        let mut x_low = x0 as usize;
                        let y_high = if y_low >= h - 1 {
                            y_low = h - 1;
                            y = y_low as f64;
                            y_low
                        } else {
                            y_low + 1
                        };
                        let x_high = if x_low >= w - 1 {
                            x_low = w - 1;
                            x0 = x_low as f64;
                            x_low
                        } else {
                            x_low + 1
                        };
                        let ly = y - y_low as f64;
                        let lx = x0 - x_low as f64;
                        let hy = 1.0 - ly;
                        let hx = 1.0 - lx;
                        pre.push((y_low * w + x_low, y_low * w + x_high, y_high * w + x_low, y_high * w + x_high, hy * hx, hy * lx, ly * hx, ly * lx));
                    }
                }
            }
        }

        for ch in 0..c {
            let plane = &x.data[(bi * c + ch) * h * w..(bi * c + ch + 1) * h * w];
            let mut idx = 0usize;
            for py in 0..ph {
                for px in 0..pw {
                    let val = if mode_max {
                        let mut best = f64::NEG_INFINITY;
                        for _ in 0..grid_h * grid_w {
                            let (p1, p2, p3, p4, w1, w2, w3, w4) = pre[idx];
                            idx += 1;
                            let v = (w1 * plane[p1] as f64)
                                .max(w2 * plane[p2] as f64)
                                .max(w3 * plane[p3] as f64)
                                .max(w4 * plane[p4] as f64);
                            best = best.max(v);
                        }
                        best
                    } else {
                        let mut sum = 0.0f64;
                        for _ in 0..grid_h * grid_w {
                            let (p1, p2, p3, p4, w1, w2, w3, w4) = pre[idx];
                            idx += 1;
                            sum += w1 * plane[p1] as f64 + w2 * plane[p2] as f64 + w3 * plane[p3] as f64 + w4 * plane[p4] as f64;
                        }
                        sum / count
                    };
                    out[((r * c + ch) * ph + py) * pw + px] = val as f32;
                }
            }
        }
    }
    Ok(Tensor::new(vec![n_rois, c, ph, pw], out))
}

fn image_decoder(node: &Node, stream: &Tensor) -> Result<Tensor> {
    let fmt = node.str("pixel_format").unwrap_or("RGB");
    let out_c = if fmt == "Grayscale" { 1 } else { 3 };
    let bytes: Vec<u8> = stream.data.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
    let decoded = decode_image_bytes(&bytes);
    let Some((w, h, c, px)) = decoded else {
        // ONNX spec: return empty matrix if stream cannot be decoded.
        return Ok(Tensor::new(vec![0, 0, out_c], Vec::new()));
    };
    let mut out = Vec::with_capacity(h * w * out_c);
    for i in 0..h * w {
        let (r, g, b) = match c {
            1 => {
                let v = px[i];
                (v, v, v)
            }
            2 => {
                let v = px[i * 2];
                (v, v, v)
            }
            3 => (px[i * 3], px[i * 3 + 1], px[i * 3 + 2]),
            _ => (px[i * 4], px[i * 4 + 1], px[i * 4 + 2]),
        };
        match fmt {
            "BGR" => out.extend([b as f32, g as f32, r as f32]),
            "Grayscale" => {
                let y = if c <= 2 { r as f32 } else { (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32).round().clamp(0.0, 255.0) };
                out.push(y);
            }
            _ => out.extend([r as f32, g as f32, b as f32]),
        }
    }
    Ok(Tensor::new(vec![h, w, out_c], out))
}

fn decode_image_bytes(bytes: &[u8]) -> Option<(usize, usize, usize, Vec<u8>)> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        if let Ok(img) = modeldive_core::datatk::media::decode_png(bytes) {
            return Some((img.w, img.h, img.c, img.px));
        }
    }
    if bytes.starts_with(b"P5") || bytes.starts_with(b"P6") {
        if let Ok(img) = modeldive_core::datatk::media::decode_pnm(bytes) {
            return Some((img.w, img.h, img.c, img.px));
        }
    }
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        if let Some(img) = decode_bmp(bytes) {
            return Some(img);
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(img) = decode_macos_imageio(bytes) {
            return Some(img);
        }
    }
    None
}

/// Pure-Rust uncompressed BMP (8-bit grayscale, 24-bit BGR, 32-bit BGRA, top-down & bottom-up).
fn decode_bmp(b: &[u8]) -> Option<(usize, usize, usize, Vec<u8>)> {
    let offset = u32::from_le_bytes(b[10..14].try_into().ok()?) as usize;
    let dib_size = u32::from_le_bytes(b[14..18].try_into().ok()?) as usize;
    if dib_size < 40 {
        return None;
    }
    let width = i32::from_le_bytes(b[18..22].try_into().ok()?);
    let height_raw = i32::from_le_bytes(b[22..26].try_into().ok()?);
    let bpp = u16::from_le_bytes(b[28..30].try_into().ok()?) as usize;
    let compression = u32::from_le_bytes(b[30..34].try_into().ok()?);
    if width <= 0 || height_raw == 0 || (compression != 0 && compression != 3) {
        return None;
    }
    let w = width as usize;
    let h = height_raw.unsigned_abs() as usize;
    let top_down = height_raw < 0;
    let row_stride = (w * bpp).div_ceil(32) * 4;
    if offset + row_stride * h > b.len() {
        return None;
    }
    match bpp {
        8 => {
            let mut px = vec![0u8; w * h];
            for y in 0..h {
                let sy = if top_down { y } else { h - 1 - y };
                let src = &b[offset + sy * row_stride..offset + sy * row_stride + w];
                px[y * w..(y + 1) * w].copy_from_slice(src);
            }
            Some((w, h, 1, px))
        }
        24 | 32 => {
            let step = bpp / 8;
            let mut px = vec![0u8; w * h * 3];
            for y in 0..h {
                let sy = if top_down { y } else { h - 1 - y };
                let src = &b[offset + sy * row_stride..];
                for x in 0..w {
                    let (bb, gg, rr) = (src[x * step], src[x * step + 1], src[x * step + 2]);
                    let d = (y * w + x) * 3;
                    px[d] = rr;
                    px[d + 1] = gg;
                    px[d + 2] = bb;
                }
            }
            Some((w, h, 3, px))
        }
        _ => None,
    }
}

#[cfg(target_os = "macos")]
fn decode_macos_imageio(bytes: &[u8]) -> Option<(usize, usize, usize, Vec<u8>)> {
    use std::ffi::c_void;
    type CFTypeRef = *const c_void;

    #[repr(C)]
    struct Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFDataCreate(allocator: CFTypeRef, bytes: *const u8, length: isize) -> CFTypeRef;
        fn CFRelease(object: CFTypeRef);
    }
    #[link(name = "ImageIO", kind = "framework")]
    extern "C" {
        fn CGImageSourceCreateWithData(data: CFTypeRef, options: CFTypeRef) -> CFTypeRef;
        fn CGImageSourceCreateImageAtIndex(source: CFTypeRef, index: usize, options: CFTypeRef) -> CFTypeRef;
    }
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        static kCGColorSpaceSRGB: CFTypeRef;
        fn CGColorSpaceCreateWithName(name: CFTypeRef) -> CFTypeRef;
        fn CGImageGetWidth(image: CFTypeRef) -> usize;
        fn CGImageGetHeight(image: CFTypeRef) -> usize;
        fn CGBitmapContextCreate(data: *mut c_void, width: usize, height: usize, bits: usize, row_bytes: usize, space: CFTypeRef, info: u32) -> CFTypeRef;
        fn CGContextDrawImage(context: CFTypeRef, rect: Rect, image: CFTypeRef);
    }

    const RGBA: u32 = 1 | (4 << 12);
    unsafe {
        let data = CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as isize);
        if data.is_null() {
            return None;
        }
        let src = CGImageSourceCreateWithData(data, std::ptr::null());
        CFRelease(data);
        if src.is_null() {
            return None;
        }
        let img = CGImageSourceCreateImageAtIndex(src, 0, std::ptr::null());
        CFRelease(src);
        if img.is_null() {
            return None;
        }
        let (w, h) = (CGImageGetWidth(img), CGImageGetHeight(img));
        let Some(pixel_count) = w.checked_mul(h) else {
            CFRelease(img);
            return None;
        };
        if w == 0 || h == 0 || pixel_count > 64_000_000 {
            CFRelease(img);
            return None;
        }
        let (Some(byte_len), Some(row_bytes)) = (pixel_count.checked_mul(4), w.checked_mul(4)) else {
            CFRelease(img);
            return None;
        };
        let mut rgba = vec![0u8; byte_len];
        let space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if space.is_null() {
            CFRelease(img);
            return None;
        }
        let ctx = CGBitmapContextCreate(rgba.as_mut_ptr() as *mut c_void, w, h, 8, row_bytes, space, RGBA);
        CFRelease(space);
        if ctx.is_null() {
            CFRelease(img);
            return None;
        }
        CGContextDrawImage(ctx, Rect { x: 0.0, y: 0.0, width: w as f64, height: h as f64 }, img);
        CFRelease(ctx);
        CFRelease(img);
        Some((w, h, 4, rgba))
    }
}

// ---------------------------------------------------------------------------------------------
// Signal processing: HannWindow, HammingWindow, BlackmanWindow, DFT, STFT, MelWeightMatrix

enum WindowKind {
    Hann,
    Hamming,
    Blackman,
}

fn window_fn(node: &Node, size_t: &Tensor, kind: WindowKind) -> Result<Tensor> {
    let size = size_t.data.first().copied().unwrap_or(0.0).max(0.0) as usize;
    let periodic = node.int("periodic", 1) != 0;
    let to = node.int("output_datatype", 1);
    ops::checked_numel(&[size], &node.op)?;
    if size == 0 {
        return Ok(Tensor::new(vec![0], Vec::new()));
    }
    if size == 1 {
        return Ok(ops::cast(&Tensor::new(vec![1], vec![1.0]), to));
    }
    let denom = if periodic { size as f64 } else { (size - 1) as f64 };
    let data: Vec<f32> = (0..size)
        .map(|n| {
            let nf = n as f64;
            let v = match kind {
                WindowKind::Hann => (PI * nf / denom).sin().powi(2),
                WindowKind::Hamming => {
                    let alpha = 25.0 / 46.0;
                    let beta = 1.0 - alpha;
                    alpha - beta * (2.0 * PI * nf / denom).cos()
                }
                WindowKind::Blackman => 0.42 - 0.5 * (2.0 * PI * nf / denom).cos() + 0.08 * (4.0 * PI * nf / denom).cos(),
            };
            v as f32
        })
        .collect();
    Ok(ops::cast(&Tensor::new(vec![size], data), to))
}

/// 1D complex DFT or inverse DFT on `(re, im)` pairs of length `n` (Radix-2 Cooley-Tukey FFT
/// when `n` is a power of two; exact `f64` DFT for general `n`).
fn fft_1d(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                buf.swap(i, j);
            }
        }
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut len = 2usize;
        while len <= n {
            let ang = sign * 2.0 * PI / len as f64;
            let wlen = (ang.cos(), ang.sin());
            for i in (0..n).step_by(len) {
                let mut w = (1.0f64, 0.0f64);
                for k in 0..len / 2 {
                    let u = buf[i + k];
                    let (vr, vi) = buf[i + k + len / 2];
                    let v = (vr * w.0 - vi * w.1, vr * w.1 + vi * w.0);
                    buf[i + k] = (u.0 + v.0, u.1 + v.1);
                    buf[i + k + len / 2] = (u.0 - v.0, u.1 - v.1);
                    w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
                }
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / n as f64;
            for c in buf.iter_mut() {
                c.0 *= inv_n;
                c.1 *= inv_n;
            }
        }
    } else {
        let sign = if inverse { 1.0 } else { -1.0 };
        let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
        let src = buf.to_vec();
        for (k, out_k) in buf.iter_mut().enumerate() {
            let (mut sr, mut si) = (0.0f64, 0.0f64);
            let base = sign * 2.0 * PI * k as f64 / n as f64;
            for (t, &(xr, xi)) in src.iter().enumerate() {
                let ang = base * t as f64;
                let (c, s) = (ang.cos(), ang.sin());
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            *out_k = (sr * scale, si * scale);
        }
    }
}

fn dft(node: &Node, ins: &[Option<&Tensor>], opset: i64) -> Result<Tensor> {
    let x = ops::input(ins, 0, node)?;
    let rank = x.shape.len();
    if rank < 2 {
        bail!("{}: DFT expects rank >= 2 with trailing real/complex dim, got {:?}", node.name, x.shape);
    }
    let last_dim = x.shape[rank - 1];
    if last_dim != 1 && last_dim != 2 {
        bail!("{}: DFT last dim must be 1 or 2, got {last_dim}", node.name);
    }
    let inverse = node.int("inverse", 0) != 0;
    let onesided = node.int("onesided", 0) != 0;
    let default_axis = if opset >= 20 { -2 } else { 1 };
    let raw_axis = ops::optional(ins, 2)
        .and_then(|t| t.data.first().copied())
        .map(|v| v as i64)
        .or_else(|| node.attrs.get("axis").and_then(Json::as_i64))
        .unwrap_or(default_axis);
    let ax = ops::axis(raw_axis, rank)?;
    if ax == rank - 1 {
        bail!("{}: DFT cannot transform along the complex real/imag axis", node.name);
    }
    let in_len = x.shape[ax];
    let dft_len = ops::optional(ins, 1)
        .and_then(|t| t.data.first().copied())
        .map(|v| v.max(0.0) as usize)
        .unwrap_or_else(|| if inverse && onesided { 2 * in_len.saturating_sub(1) } else { in_len });
    let out_ax_len = if !inverse && onesided { dft_len / 2 + 1 } else { dft_len };
    let out_last = if inverse && onesided { 1 } else { 2 };

    let mut out_shape = x.shape.clone();
    out_shape[ax] = out_ax_len;
    out_shape[rank - 1] = out_last;
    ops::checked_numel(&out_shape, "DFT")?;

    let outer: usize = x.shape[..ax].iter().product();
    let mid: usize = x.shape[ax + 1..rank - 1].iter().product();
    let mut out = vec![0.0f32; ops::numel(&out_shape)];
    let mut buf = vec![(0.0f64, 0.0f64); dft_len];

    for o in 0..outer {
        for m in 0..mid {
            buf.fill((0.0, 0.0));
            let copy = in_len.min(dft_len);
            for t in 0..copy {
                let idx = ((o * in_len + t) * mid + m) * last_dim;
                let re = x.data[idx] as f64;
                let im = if last_dim == 2 { x.data[idx + 1] as f64 } else { 0.0 };
                buf[t] = (re, im);
            }
            if inverse && onesided && dft_len > 1 {
                // Conjugate symmetry: X[N - k] = conj(X[k]) for k = 1 .. (N-1)/2.
                for k in 1..dft_len.div_ceil(2) {
                    if k < copy && dft_len - k < dft_len {
                        buf[dft_len - k] = (buf[k].0, -buf[k].1);
                    }
                }
            }
            fft_1d(&mut buf, inverse);
            for k in 0..out_ax_len {
                let dst = ((o * out_ax_len + k) * mid + m) * out_last;
                out[dst] = buf[k].0 as f32;
                if out_last == 2 {
                    out[dst + 1] = buf[k].1 as f32;
                }
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

fn stft(node: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor> {
    let signal = ops::input(ins, 0, node)?;
    let frame_step = ops::input(ins, 1, node)?.data.first().copied().unwrap_or(1.0).max(1.0) as usize;
    let window = ops::optional(ins, 2);
    let fl_in = ops::optional(ins, 3).and_then(|t| t.data.first().copied()).map(|v| v.max(1.0) as usize);
    if signal.shape.len() != 3 {
        bail!("{}: STFT expects 3D signal [B, L, 1|2], got {:?}", node.name, signal.shape);
    }
    let (b, sig_len, last_dim) = (signal.shape[0], signal.shape[1], signal.shape[2]);
    let frame_len = fl_in.or_else(|| window.map(|w| w.numel())).unwrap_or(sig_len);
    if frame_len == 0 || sig_len < frame_len {
        bail!("{}: STFT signal length {sig_len} < frame_length {frame_len}", node.name);
    }
    let onesided = node.int("onesided", 1) != 0;
    let n_frames = (sig_len - frame_len) / frame_step + 1;
    let bins = if onesided { frame_len / 2 + 1 } else { frame_len };
    let out_shape = vec![b, n_frames, bins, 2];
    ops::checked_numel(&out_shape, "STFT")?;

    let mut out = vec![0.0f32; ops::numel(&out_shape)];
    let mut buf = vec![(0.0f64, 0.0f64); frame_len];
    for bi in 0..b {
        for fi in 0..n_frames {
            let start = fi * frame_step;
            for k in 0..frame_len {
                let idx = (bi * sig_len + start + k) * last_dim;
                let w = window.map_or(1.0, |wt| wt.data[k]) as f64;
                let re = signal.data[idx] as f64 * w;
                let im = if last_dim == 2 { signal.data[idx + 1] as f64 * w } else { 0.0 };
                buf[k] = (re, im);
            }
            fft_1d(&mut buf, false);
            for k in 0..bins {
                let dst = ((bi * n_frames + fi) * bins + k) * 2;
                out[dst] = buf[k].0 as f32;
                out[dst + 1] = buf[k].1 as f32;
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

fn mel_weight_matrix(node: &Node, ins: &[Option<&Tensor>]) -> Result<Tensor> {
    let scalar = |i: usize| -> Result<f64> {
        ops::input(ins, i, node)?
            .data
            .first()
            .copied()
            .map(|v| v as f64)
            .ok_or_else(|| Error::new(format!("{}: MelWeightMatrix empty scalar input {i}", node.name)))
    };
    let num_mel_bins = scalar(0)?.max(0.0) as usize;
    let dft_length = scalar(1)?.max(0.0) as usize;
    let sample_rate = scalar(2)?;
    let low_hz = scalar(3)?;
    let high_hz = scalar(4)?;
    let to = node.int("output_datatype", 1);

    let num_bins = dft_length / 2 + 1;
    let low_mel = 2595.0 * (low_hz / 700.0).ln_1p() / 10.0f64.ln();
    let high_mel = 2595.0 * (high_hz / 700.0).ln_1p() / 10.0f64.ln();
    let mel_step = (high_mel - low_mel) / (num_mel_bins + 2) as f64;
    let freq_bins: Vec<usize> = (0..num_mel_bins + 2)
        .map(|i| {
            let mel = i as f64 * mel_step + low_mel;
            let hz = 700.0 * (mel / 2595.0 * 10.0f64.ln()).exp_m1();
            ((((dft_length + 1) as f64 * hz) / sample_rate).floor() as isize).clamp(0, num_bins as isize - 1) as usize
        })
        .collect();

    let mut out = vec![0.0f32; num_bins * num_mel_bins];
    for i in 0..num_mel_bins {
        let left = freq_bins[i];
        let center = freq_bins[i + 1];
        let right = freq_bins[i + 2];
        if center <= left {
            if center < num_bins {
                out[center * num_mel_bins + i] = 1.0;
            }
        } else {
            let span = (center - left) as f64;
            for j in left..=center.min(num_bins - 1) {
                out[j * num_mel_bins + i] = ((j - left) as f64 / span) as f32;
            }
        }
        if right > center {
            let span = (right - center) as f64;
            for j in center..right.min(num_bins) {
                out[j * num_mel_bins + i] = ((right - j) as f64 / span) as f32;
            }
        }
    }
    Ok(ops::cast(&Tensor::new(vec![num_bins, num_mel_bins], out), to))
}

// ---------------------------------------------------------------------------------------------
// Random & Probability: SplitMix64 deterministic PRNG

struct Rng(u64);

impl Rng {
    fn from_node(node: &Node) -> Rng {
        let seed = node
            .attrs
            .get("seed")
            .and_then(Json::as_f64)
            .map(|s| s.to_bits())
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Rng(seed ^ 0xA076_1D64_78BD_642F)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    }
    /// Standard normal via Box-Muller transform.
    fn next_normal(&mut self) -> (f64, f64) {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

fn random_normal(node: &Node, like_shape: Option<&[usize]>) -> Result<Tensor> {
    let shape: Vec<usize> = match like_shape {
        Some(s) => s.to_vec(),
        None => node.ints("shape").unwrap_or_default().into_iter().map(|d| d.max(0) as usize).collect(),
    };
    let n = ops::checked_numel(&shape, &node.op)?;
    let mean = node.float("mean", 0.0) as f64;
    let scale = node.float("scale", 1.0) as f64;
    let mut rng = Rng::from_node(node);
    let mut data = Vec::with_capacity(n);
    while data.len() < n {
        let (z0, z1) = rng.next_normal();
        data.push((mean + scale * z0) as f32);
        if data.len() < n {
            data.push((mean + scale * z1) as f32);
        }
    }
    Ok(ops::cast(&Tensor::new(shape, data), node.int("dtype", 1)))
}

fn random_uniform(node: &Node, like_shape: Option<&[usize]>) -> Result<Tensor> {
    let shape: Vec<usize> = match like_shape {
        Some(s) => s.to_vec(),
        None => node.ints("shape").unwrap_or_default().into_iter().map(|d| d.max(0) as usize).collect(),
    };
    let n = ops::checked_numel(&shape, &node.op)?;
    let low = node.float("low", 0.0) as f64;
    let high = node.float("high", 1.0) as f64;
    let mut rng = Rng::from_node(node);
    let data: Vec<f32> = (0..n).map(|_| (low + (high - low) * rng.next_f64()) as f32).collect();
    Ok(ops::cast(&Tensor::new(shape, data), node.int("dtype", 1)))
}

fn bernoulli(node: &Node, probs: &Tensor) -> Result<Tensor> {
    let mut rng = Rng::from_node(node);
    let data: Vec<f32> = probs.data.iter().map(|&p| (rng.next_f64() < p as f64) as u8 as f32).collect();
    let to = node.int("dtype", 1);
    Ok(ops::cast(&Tensor::new(probs.shape.clone(), data), to))
}

fn multinomial(node: &Node, logits: &Tensor) -> Result<Tensor> {
    if logits.shape.len() != 2 {
        bail!("{}: Multinomial expects 2D [batch, classes], got {:?}", node.name, logits.shape);
    }
    let (b, k) = (logits.shape[0], logits.shape[1]);
    let samples = node.int("sample_size", 1).max(0) as usize;
    if k == 0 {
        bail!("{}: Multinomial requires at least 1 class", node.name);
    }
    ops::checked_numel(&[b, samples], "Multinomial")?;
    let mut rng = Rng::from_node(node);
    let mut out = Vec::with_capacity(b * samples);
    let mut cdf = vec![0.0f64; k];
    for bi in 0..b {
        let row = &logits.data[bi * k..(bi + 1) * k];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut sum = 0.0f64;
        for j in 0..k {
            sum += (row[j] as f64 - max_v).exp();
            cdf[j] = sum;
        }
        for c in cdf.iter_mut() {
            *c /= sum;
        }
        for _ in 0..samples {
            let u = rng.next_f64();
            let chosen = cdf.iter().position(|&c| u <= c).unwrap_or(k - 1);
            out.push(chosen as f32);
        }
    }
    Ok(Tensor::new(vec![b, samples], out))
}

// ---------------------------------------------------------------------------------------------
// Losses: NegativeLogLikelihoodLoss, SoftmaxCrossEntropyLoss

fn nll_loss(node: &Node, input: &Tensor, target: &Tensor, weight: Option<&Tensor>) -> Result<Tensor> {
    if input.shape.len() < 2 {
        bail!("{}: NegativeLogLikelihoodLoss expects input rank >= 2, got {:?}", node.name, input.shape);
    }
    let (n, c) = (input.shape[0], input.shape[1]);
    let spatial: usize = input.shape[2..].iter().product();
    let ignore = node.attrs.get("ignore_index").and_then(Json::as_i64);
    let reduction = node.str("reduction").unwrap_or("mean");
    let mut expected_target = vec![n];
    expected_target.extend_from_slice(&input.shape[2..]);
    if target.shape != expected_target {
        bail!("{}: NegativeLogLikelihoodLoss target {:?} != expected {:?}", node.name, target.shape, expected_target);
    }

    let mut losses = vec![0.0f32; n * spatial];
    let mut sum_loss = 0.0f64;
    let mut sum_w = 0.0f64;
    for bi in 0..n {
        for s in 0..spatial {
            let t_idx = bi * spatial + s;
            let cls = target.data[t_idx] as i64;
            if ignore == Some(cls) {
                losses[t_idx] = 0.0;
                continue;
            }
            if cls < 0 || cls as usize >= c {
                bail!("{}: NegativeLogLikelihoodLoss target {cls} outside 0..{c}", node.name);
            }
            let cu = cls as usize;
            let w = weight.map_or(1.0, |wt| wt.data[cu]) as f64;
            let l = -(input.data[(bi * c + cu) * spatial + s] as f64) * w;
            losses[t_idx] = l as f32;
            sum_loss += l;
            sum_w += w;
        }
    }
    match reduction {
        "none" => Ok(Tensor::new(expected_target, losses)),
        "sum" => Ok(Tensor::scalar(sum_loss as f32)),
        _ => Ok(Tensor::scalar(if sum_w == 0.0 { 0.0 } else { (sum_loss / sum_w) as f32 })),
    }
}

fn softmax_ce_loss(node: &Node, scores: &Tensor, labels: &Tensor, weights: Option<&Tensor>) -> Result<Vec<Tensor>> {
    if scores.shape.len() < 2 {
        bail!("{}: SoftmaxCrossEntropyLoss expects scores rank >= 2, got {:?}", node.name, scores.shape);
    }
    let log_prob = ops::softmax(scores, 1, true);
    let loss = nll_loss(node, &log_prob, labels, weights)?;
    Ok(vec![loss, log_prob])
}

// ---------------------------------------------------------------------------------------------
// Quantization & Packing: DequantizePacked, Pack, Unpack

fn gguf_packed_type(fmt: &str) -> Option<u32> {
    Some(match fmt {
        "gguf:q4_0" => 2,
        "gguf:q4_1" => 3,
        "gguf:q5_0" => 6,
        "gguf:q5_1" => 7,
        "gguf:q8_0" => 8,
        "gguf:q8_1" => 9,
        "gguf:q2_k" => 10,
        "gguf:q3_k" => 11,
        "gguf:q4_k" => 12,
        "gguf:q5_k" => 13,
        "gguf:q6_k" => 14,
        "gguf:q8_k" => 15,
        "gguf:iq2_xxs" => 16,
        "gguf:iq2_xs" => 17,
        "gguf:iq3_xxs" => 18,
        "gguf:iq1_s" => 19,
        "gguf:iq4_nl" => 20,
        "gguf:iq3_s" => 21,
        "gguf:iq2_s" => 22,
        "gguf:iq4_xs" => 23,
        "gguf:iq1_m" => 29,
        "gguf:tq1_0" => 34,
        "gguf:tq2_0" => 35,
        "gguf:mxfp4" => 39,
        "gguf:nvfp4" => 40,
        "gguf:q1_0" => 41,
        "gguf:q2_0" => 42,
        _ => return None,
    })
}

fn dequantize_packed(node: &Node, x: &Tensor) -> Result<Tensor> {
    let fmt = node.str("format").ok_or_else(|| Error::new(format!("{}: DequantizePacked missing format", node.name)))?;
    let tid = gguf_packed_type(fmt).ok_or_else(|| Error::new(format!("{}: DequantizePacked unsupported format {fmt:?}", node.name)))?;
    let (elems_per_blk, bytes_per_blk) = modeldive_core::readers::quant::block_layout(tid)
        .ok_or_else(|| Error::new(format!("{}: DequantizePacked unknown block layout for {fmt}", node.name)))?;
    let shape: Vec<usize> = node
        .ints("shape")
        .ok_or_else(|| Error::new(format!("{}: DequantizePacked missing shape", node.name)))?
        .into_iter()
        .map(|d| d.max(0) as usize)
        .collect();
    if shape.is_empty() || !shape[shape.len() - 1].is_multiple_of(elems_per_blk) {
        bail!("{}: DequantizePacked shape {:?} last dim must be multiple of {elems_per_blk}", node.name, shape);
    }
    let total = ops::checked_numel(&shape, "DequantizePacked")?;
    let expected_bytes = (total / elems_per_blk) * bytes_per_blk;
    let raw: Vec<u8> = x.data.iter().map(|&v| v.clamp(0.0, 255.0) as u8).collect();
    if raw.len() != expected_bytes {
        bail!("{}: DequantizePacked expected {expected_bytes} bytes, got {}", node.name, raw.len());
    }
    let mut out = Vec::with_capacity(total);
    if total > 0 {
        modeldive_core::readers::quant::decode(tid, &raw, &mut out);
    }
    let to = node.int("output_dtype", 1);
    Ok(ops::cast(&Tensor::new(shape, out), to))
}

fn pack_params(node: &Node) -> Result<(u64, usize, usize)> {
    let bits = node.attrs.get("bits").and_then(Json::as_i64);
    let radix = node.attrs.get("radix").and_then(Json::as_i64);
    let group_size = node.attrs.get("group_size").and_then(Json::as_i64);
    match (bits, radix, group_size) {
        (Some(b), None, None) if (1..=8).contains(&b) => Ok((1u64 << b, 1, b as usize)),
        (None, Some(r), Some(g)) if (2..=256).contains(&r) && g > 0 => {
            let r = r as u64;
            let g = g as usize;
            let max_code = r.checked_pow(g as u32).ok_or_else(|| Error::new(format!("{}: radix^group_size overflow", node.name)))?;
            let w = (64 - (max_code - 1).leading_zeros()).max(1) as usize;
            Ok((r, g, w))
        }
        _ => bail!("{}: Pack/Unpack requires either bits in [1,8] or (radix, group_size)", node.name),
    }
}

fn pack(node: &Node, x: &Tensor) -> Result<Tensor> {
    if x.shape.is_empty() {
        bail!("{}: Pack requires rank >= 1", node.name);
    }
    let ax = ops::axis(node.int("axis", -1), x.shape.len())?;
    let out_type = node.int("output_type", 2);
    let word_bits: usize = match out_type {
        2 => 8,
        12 => 32,
        other => bail!("{}: Pack output_type must be UINT8 (2) or UINT32 (12), got {other}", node.name),
    };
    let (radix, group_size, group_bits) = pack_params(node)?;
    let n = x.shape[ax];
    let n_groups = n.div_ceil(group_size);
    let b_words = (n_groups * group_bits).div_ceil(word_bits);
    let mut out_shape = x.shape.clone();
    out_shape[ax] = b_words;
    ops::checked_numel(&out_shape, "Pack")?;

    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut out = vec![0.0f32; ops::numel(&out_shape)];
    let mut words = vec![0u32; b_words];

    for o in 0..outer {
        for i in 0..inner {
            words.fill(0);
            for g in 0..n_groups {
                let mut code = 0u64;
                let mut mult = 1u64;
                for j in 0..group_size {
                    let pos = g * group_size + j;
                    let digit = if pos < n { x.data[(o * n + pos) * inner + i] as u64 } else { 0 };
                    code += digit * mult;
                    mult = mult.saturating_mul(radix);
                }
                let bit_base = g * group_bits;
                for k in 0..group_bits {
                    if ((code >> k) & 1) != 0 {
                        let bp = bit_base + k;
                        words[bp / word_bits] |= 1u32 << (bp % word_bits);
                    }
                }
            }
            for (wi, &w) in words.iter().enumerate() {
                out[(o * b_words + wi) * inner + i] = w as f32;
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

fn unpack(node: &Node, x: &Tensor, count_t: &Tensor, scope: &Scope) -> Result<Tensor> {
    if x.shape.is_empty() {
        bail!("{}: Unpack requires rank >= 1", node.name);
    }
    let ax = ops::axis(node.int("axis", -1), x.shape.len())?;
    let count = count_t.data.first().copied().unwrap_or(0.0).max(0.0) as usize;
    let in_dtype = node.inputs.first().and_then(|n| scope.dtype(n));
    let word_bits: usize = match in_dtype {
        Some("uint32" | "U32") => 32,
        Some("uint8" | "U8") => 8,
        _ => {
            // Infer from expected packed length if dtype wasn't registered in Scope.
            let (_, group_size, group_bits) = pack_params(node)?;
            let n_groups = count.div_ceil(group_size);
            let b32 = (n_groups * group_bits).div_ceil(32);
            let b8 = (n_groups * group_bits).div_ceil(8);
            if x.shape[ax] == b8 && x.shape[ax] != b32 {
                8
            } else if x.shape[ax] == b32 && x.shape[ax] != b8 {
                32
            } else if x.data.iter().any(|&v| v > 255.0) {
                32
            } else {
                8
            }
        }
    };
    let (radix, group_size, group_bits) = pack_params(node)?;
    let n_groups = count.div_ceil(group_size);
    let expected_b = (n_groups * group_bits).div_ceil(word_bits);
    let b_words = x.shape[ax];
    if b_words != expected_b {
        bail!("{}: Unpack axis len {b_words} != expected {expected_b} for count={count}", node.name);
    }
    let mut out_shape = x.shape.clone();
    out_shape[ax] = count;
    ops::checked_numel(&out_shape, "Unpack")?;

    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut out = vec![0.0f32; ops::numel(&out_shape)];

    for o in 0..outer {
        for i in 0..inner {
            for g in 0..n_groups {
                let mut code = 0u64;
                let bit_base = g * group_bits;
                for k in 0..group_bits {
                    let bp = bit_base + k;
                    let word = x.data[(o * b_words + bp / word_bits) * inner + i] as u32;
                    if ((word >> (bp % word_bits)) & 1) != 0 {
                        code |= 1u64 << k;
                    }
                }
                let mut rem = code;
                for j in 0..group_size {
                    let pos = g * group_size + j;
                    let digit = rem % radix;
                    rem /= radix;
                    if pos < count {
                        out[(o * count + pos) * inner + i] = digit as f32;
                    }
                }
            }
        }
    }
    Ok(Tensor::new(out_shape, out))
}

// ---------------------------------------------------------------------------------------------
// ReverseSequence, Unique, RegexFullMatch, StringConcat, StringSplit, TfIdfVectorizer

fn reverse_sequence(node: &Node, x: &Tensor, seq_lens: &Tensor) -> Result<Tensor> {
    let rank = x.shape.len();
    if rank < 2 {
        bail!("{}: ReverseSequence requires rank >= 2", node.name);
    }
    let batch_axis = node.int("batch_axis", 1) as usize;
    let time_axis = node.int("time_axis", 0) as usize;
    if !((batch_axis == 0 && time_axis == 1) || (batch_axis == 1 && time_axis == 0)) {
        bail!("{}: ReverseSequence batch_axis ({batch_axis}) and time_axis ({time_axis}) must be 0 and 1", node.name);
    }
    let batch = x.shape[batch_axis];
    let time = x.shape[time_axis];
    let inner: usize = x.shape[2..].iter().product();
    let mut out = x.data.clone();
    let lens = seq_lens.ints();
    for b in 0..batch {
        let len = (lens.get(b).copied().unwrap_or(0).max(0) as usize).min(time);
        for t in 0..len {
            let rev_t = len - 1 - t;
            let src_off = if batch_axis == 0 { (b * time + rev_t) * inner } else { (rev_t * batch + b) * inner };
            let dst_off = if batch_axis == 0 { (b * time + t) * inner } else { (t * batch + b) * inner };
            out[dst_off..dst_off + inner].copy_from_slice(&x.data[src_off..src_off + inner]);
        }
    }
    Ok(Tensor::new(x.shape.clone(), out))
}

fn unique(node: &Node, x: &Tensor) -> Result<Vec<Tensor>> {
    let sorted = node.int("sorted", 1) != 0;
    let axis_opt = node.attrs.get("axis").and_then(Json::as_i64);
    let is_str = x.as_strings().is_some();

    if axis_opt.is_none() {
        // Flattened unique.
        if let Some(strs) = x.as_strings() {
            let mut uniq: Vec<(String, usize, usize)> = Vec::new(); // (val, first_idx, count)
            for (i, s) in strs.iter().enumerate() {
                if let Some(e) = uniq.iter_mut().find(|u| u.0 == *s) {
                    e.2 += 1;
                } else {
                    uniq.push((s.clone(), i, 1));
                }
            }
            if sorted {
                uniq.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            let y_s: Vec<String> = uniq.iter().map(|u| u.0.clone()).collect();
            let indices: Vec<f32> = uniq.iter().map(|u| u.1 as f32).collect();
            let counts: Vec<f32> = uniq.iter().map(|u| u.2 as f32).collect();
            let inv: Vec<f32> = strs.iter().map(|s| y_s.iter().position(|u| u == s).unwrap_or(0) as f32).collect();
            let m = y_s.len();
            return Ok(vec![
                Tensor::strings(vec![m], y_s),
                Tensor::new(vec![m], indices),
                Tensor::new(vec![strs.len()], inv),
                Tensor::new(vec![m], counts),
            ]);
        }
        let mut uniq: Vec<(f32, usize, usize)> = Vec::new();
        for (i, &v) in x.data.iter().enumerate() {
            if let Some(e) = uniq.iter_mut().find(|u| u.0.to_bits() == v.to_bits() || (u.0 == v)) {
                e.2 += 1;
            } else {
                uniq.push((v, i, 1));
            }
        }
        if sorted {
            uniq.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        let y_v: Vec<f32> = uniq.iter().map(|u| u.0).collect();
        let indices: Vec<f32> = uniq.iter().map(|u| u.1 as f32).collect();
        let counts: Vec<f32> = uniq.iter().map(|u| u.2 as f32).collect();
        let inv: Vec<f32> = x
            .data
            .iter()
            .map(|&v| y_v.iter().position(|&u| u.to_bits() == v.to_bits() || u == v).unwrap_or(0) as f32)
            .collect();
        let m = y_v.len();
        return Ok(vec![
            Tensor::new(vec![m], y_v),
            Tensor::new(vec![m], indices),
            Tensor::new(vec![x.data.len()], inv),
            Tensor::new(vec![m], counts),
        ]);
    }

    let ax = ops::axis(axis_opt.unwrap(), x.shape.len())?;
    let n = x.shape[ax];
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut slices: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut str_slices: Vec<Vec<String>> = Vec::new();
    if is_str {
        let ss = x.as_strings().unwrap();
        for j in 0..n {
            let mut sl = Vec::with_capacity(outer * inner);
            for o in 0..outer {
                let off = (o * n + j) * inner;
                sl.extend_from_slice(&ss[off..off + inner]);
            }
            str_slices.push(sl);
        }
        let mut uniq: Vec<(usize, usize)> = Vec::new(); // (first_idx, count)
        for j in 0..n {
            if let Some(e) = uniq.iter_mut().find(|u| str_slices[u.0] == str_slices[j]) {
                e.1 += 1;
            } else {
                uniq.push((j, 1));
            }
        }
        if sorted {
            uniq.sort_by(|a, b| str_slices[a.0].cmp(&str_slices[b.0]).then(a.0.cmp(&b.0)));
        }
        let m = uniq.len();
        let mut out_shape = x.shape.clone();
        out_shape[ax] = m;
        let mut y_data = vec![String::new(); outer * m * inner];
        for (uj, &(first, _)) in uniq.iter().enumerate() {
            for o in 0..outer {
                let dst = (o * m + uj) * inner;
                y_data[dst..dst + inner].clone_from_slice(&str_slices[first][o * inner..(o + 1) * inner]);
            }
        }
        let indices: Vec<f32> = uniq.iter().map(|u| u.0 as f32).collect();
        let counts: Vec<f32> = uniq.iter().map(|u| u.1 as f32).collect();
        let inv: Vec<f32> = (0..n).map(|j| uniq.iter().position(|u| str_slices[u.0] == str_slices[j]).unwrap_or(0) as f32).collect();
        return Ok(vec![
            Tensor::strings(out_shape, y_data),
            Tensor::new(vec![m], indices),
            Tensor::new(vec![n], inv),
            Tensor::new(vec![m], counts),
        ]);
    }

    for j in 0..n {
        let mut sl = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            let off = (o * n + j) * inner;
            sl.extend_from_slice(&x.data[off..off + inner]);
        }
        slices.push(sl);
    }
    let slice_eq = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits() || x == y);
    let mut uniq: Vec<(usize, usize)> = Vec::new();
    for j in 0..n {
        if let Some(e) = uniq.iter_mut().find(|u| slice_eq(&slices[u.0], &slices[j])) {
            e.1 += 1;
        } else {
            uniq.push((j, 1));
        }
    }
    if sorted {
        uniq.sort_by(|a, b| {
            for (&va, &vb) in slices[a.0].iter().zip(&slices[b.0]) {
                let ord = va.total_cmp(&vb);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            a.0.cmp(&b.0)
        });
    }
    let m = uniq.len();
    let mut out_shape = x.shape.clone();
    out_shape[ax] = m;
    let mut y_data = vec![0.0f32; outer * m * inner];
    for (uj, &(first, _)) in uniq.iter().enumerate() {
        for o in 0..outer {
            let dst = (o * m + uj) * inner;
            y_data[dst..dst + inner].copy_from_slice(&slices[first][o * inner..(o + 1) * inner]);
        }
    }
    let indices: Vec<f32> = uniq.iter().map(|u| u.0 as f32).collect();
    let counts: Vec<f32> = uniq.iter().map(|u| u.1 as f32).collect();
    let inv: Vec<f32> = (0..n).map(|j| uniq.iter().position(|u| slice_eq(&slices[u.0], &slices[j])).unwrap_or(0) as f32).collect();
    Ok(vec![
        Tensor::new(out_shape, y_data),
        Tensor::new(vec![m], indices),
        Tensor::new(vec![n], inv),
        Tensor::new(vec![m], counts),
    ])
}

fn split_top_level_alts(pattern: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_class = false;
    let mut escaped = false;
    for (i, c) in pattern.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '[' if !in_class => in_class = true,
            ']' if in_class => in_class = false,
            '(' if !in_class => depth += 1,
            ')' if !in_class => depth = depth.saturating_sub(1),
            '|' if !in_class && depth == 0 => {
                out.push(&pattern[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&pattern[start..]);
    out
}

fn regex_full_match(node: &Node, x: &Tensor) -> Result<Tensor> {
    let strs = x.as_strings().ok_or_else(|| Error::new(format!("{}: RegexFullMatch expects a string tensor", node.name)))?;
    let pattern = node.str("pattern").unwrap_or("");
    let full = crate::regex::Regex::new(&format!("^(?:{pattern})$")).map_err(|e| Error::new(format!("{}: RegexFullMatch invalid pattern {pattern:?}: {e}", node.name)))?;
    // Sentinel-wrapped check per top-level alternative handles empty-string full matches
    // (since Regex::find_iter skips 0-length spans and Group rejects 0-length matches).
    let stripped = pattern.strip_prefix('^').unwrap_or(pattern);
    let stripped = stripped.strip_suffix('$').unwrap_or(stripped);
    let empty_matches = split_top_level_alts(stripped).into_iter().any(|alt| {
        alt.is_empty()
            || crate::regex::Regex::new(&format!("^\u{E000}{alt}\u{E001}$"))
                .is_ok_and(|r| r.find_iter(&['\u{E000}', '\u{E001}']) == [(0, 2)])
    });
    let data: Vec<f32> = strs
        .iter()
        .map(|s| {
            let ok = if s.is_empty() {
                empty_matches
            } else {
                let chars: Vec<char> = s.chars().collect();
                full.find_iter(&chars) == [(0, chars.len())]
            };
            ok as u8 as f32
        })
        .collect();
    Ok(Tensor::new(x.shape.clone(), data))
}

fn string_concat(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let sa = a.as_strings().ok_or_else(|| Error::new("StringConcat expects string tensor inputs".to_string()))?;
    let sb = b.as_strings().ok_or_else(|| Error::new("StringConcat expects string tensor inputs".to_string()))?;
    let out_shape = ops::broadcast_shape(&[&a.shape, &b.shape])?;
    let total = ops::checked_numel(&out_shape, "StringConcat")?;
    let own_a = ops::strides(&a.shape);
    let own_b = ops::strides(&b.shape);
    let rank = out_shape.len();
    let lead_a = rank - a.shape.len();
    let lead_b = rank - b.shape.len();
    let sta: Vec<usize> = (0..rank).map(|d| if d < lead_a || a.shape[d - lead_a] == 1 { 0 } else { own_a[d - lead_a] }).collect();
    let stb: Vec<usize> = (0..rank).map(|d| if d < lead_b || b.shape[d - lead_b] == 1 { 0 } else { own_b[d - lead_b] }).collect();
    let mut out = Vec::with_capacity(total);
    let mut idx = vec![0usize; rank];
    for _ in 0..total {
        let mut ia = 0usize;
        let mut ib = 0usize;
        for d in 0..rank {
            ia += idx[d] * sta[d];
            ib += idx[d] * stb[d];
        }
        out.push(format!("{}{}", sa[ia], sb[ib]));
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < out_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Ok(Tensor::strings(out_shape, out))
}

fn string_split(node: &Node, x: &Tensor) -> Result<Vec<Tensor>> {
    let strs = x.as_strings().ok_or_else(|| Error::new(format!("{}: StringSplit expects string tensor", node.name)))?;
    let delim = node.str("delimiter").unwrap_or("");
    let maxsplit = node.attrs.get("maxsplit").and_then(Json::as_i64);
    let mut split_rows: Vec<Vec<String>> = Vec::with_capacity(strs.len());
    let mut max_len = 0usize;
    let mut counts = Vec::with_capacity(strs.len());
    for s in strs {
        let parts: Vec<String> = if delim.is_empty() {
            // Split on consecutive whitespace, stripping leading/trailing whitespace.
            match maxsplit {
                None => s.split_whitespace().map(str::to_string).collect(),
                Some(ms) if ms <= 0 => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() { Vec::new() } else { vec![trimmed.to_string()] }
                }
                Some(ms) => {
                    let limit = ms as usize;
                    let mut res = Vec::new();
                    let mut rest = s.trim_start();
                    while !rest.is_empty() && res.len() < limit {
                        if let Some(pos) = rest.find(char::is_whitespace) {
                            res.push(rest[..pos].to_string());
                            rest = rest[pos..].trim_start();
                        } else {
                            break;
                        }
                    }
                    if !rest.is_empty() {
                        res.push(rest.trim_end().to_string());
                    }
                    res
                }
            }
        } else if s.is_empty() {
            Vec::new()
        } else {
            match maxsplit {
                None => s.split(delim).map(str::to_string).collect(),
                Some(ms) if ms < 0 => s.split(delim).map(str::to_string).collect(),
                Some(ms) => s.splitn(ms as usize + 1, delim).map(str::to_string).collect(),
            }
        };
        max_len = max_len.max(parts.len());
        counts.push(parts.len() as f32);
        split_rows.push(parts);
    }
    let mut y_shape = x.shape.clone();
    y_shape.push(max_len);
    let mut y_strs = Vec::with_capacity(strs.len() * max_len);
    for mut row in split_rows {
        row.resize(max_len, String::new());
        y_strs.extend(row);
    }
    Ok(vec![Tensor::strings(y_shape, y_strs), Tensor::new(x.shape.clone(), counts)])
}

fn tfidf_vectorizer(node: &Node, x: &Tensor) -> Result<Tensor> {
    let min_gram = node.int("min_gram_length", 1).max(1) as usize;
    let max_gram = node.int("max_gram_length", 1).max(min_gram as i64) as usize;
    let max_skip = node.int("max_skip_count", 0).max(0) as usize;
    let mode = node.str("mode").unwrap_or("TF");
    let ngram_counts = node.ints("ngram_counts").unwrap_or_default();
    let ngram_indexes = node.ints("ngram_indexes").unwrap_or_default();
    let weights = node.floats("weights").unwrap_or_default();
    let output_size = ngram_indexes.iter().copied().max().map_or(0, |m| (m + 1).max(0) as usize);

    let (b, c, is_2d) = match x.shape.as_slice() {
        [] => (1, 1, false),
        [c] => (1, *c, false),
        [b, c] => (*b, *c, true),
        _ => bail!("{}: TfIdfVectorizer expects 1D or 2D input, got {:?}", node.name, x.shape),
    };

    let mut freqs = vec![0usize; b * output_size];
    if let Some(pool_s) = node.strs("pool_strings").filter(|p| !p.is_empty()) {
        let in_s = x.as_strings().ok_or_else(|| Error::new(format!("{}: TfIdfVectorizer expects string input for pool_strings", node.name)))?;
        let mut dict: HashMap<Vec<&str>, usize> = HashMap::new();
        let mut nid = 0usize;
        for (i, &start) in ngram_counts.iter().enumerate() {
            let nsz = i + 1;
            let start = start.max(0) as usize;
            let end = ngram_counts.get(i + 1).map_or(pool_s.len(), |&v| v.max(0) as usize);
            let n_grams = end.saturating_sub(start) / nsz;
            if nsz >= min_gram && nsz <= max_gram {
                for g in 0..n_grams {
                    let key: Vec<&str> = (0..nsz).map(|k| pool_s[start + g * nsz + k].as_str()).collect();
                    if let Some(&out_idx) = ngram_indexes.get(nid) {
                        dict.insert(key, out_idx as usize);
                    }
                    nid += 1;
                }
            } else {
                nid += n_grams;
            }
        }
        for bi in 0..b {
            let row = &in_s[bi * c..(bi + 1) * c];
            let mut start_n = min_gram;
            for skip_dist in 1..=max_skip + 1 {
                for pos in 0..c {
                    for nsz in start_n..=max_gram {
                        if pos + (nsz - 1) * skip_dist >= c {
                            break;
                        }
                        let key: Vec<&str> = (0..nsz).map(|k| row[pos + k * skip_dist].as_str()).collect();
                        if let Some(&oi) = dict.get(&key) {
                            if oi < output_size {
                                freqs[bi * output_size + oi] += 1;
                            }
                        }
                    }
                }
                if start_n == 1 {
                    start_n = 2;
                    if start_n > max_gram {
                        break;
                    }
                }
            }
        }
    } else {
        let pool_i = node.ints("pool_int64s").unwrap_or_default();
        let mut dict: HashMap<Vec<i64>, usize> = HashMap::new();
        let mut nid = 0usize;
        for (i, &start) in ngram_counts.iter().enumerate() {
            let nsz = i + 1;
            let start = start.max(0) as usize;
            let end = ngram_counts.get(i + 1).map_or(pool_i.len(), |&v| v.max(0) as usize);
            let n_grams = end.saturating_sub(start) / nsz;
            if nsz >= min_gram && nsz <= max_gram {
                for g in 0..n_grams {
                    let key: Vec<i64> = (0..nsz).map(|k| pool_i[start + g * nsz + k]).collect();
                    if let Some(&out_idx) = ngram_indexes.get(nid) {
                        dict.insert(key, out_idx as usize);
                    }
                    nid += 1;
                }
            } else {
                nid += n_grams;
            }
        }
        for bi in 0..b {
            let row = &x.data[bi * c..(bi + 1) * c];
            let mut start_n = min_gram;
            for skip_dist in 1..=max_skip + 1 {
                for pos in 0..c {
                    for nsz in start_n..=max_gram {
                        if pos + (nsz - 1) * skip_dist >= c {
                            break;
                        }
                        let key: Vec<i64> = (0..nsz).map(|k| row[pos + k * skip_dist] as i64).collect();
                        if let Some(&oi) = dict.get(&key) {
                            if oi < output_size {
                                freqs[bi * output_size + oi] += 1;
                            }
                        }
                    }
                }
                if start_n == 1 {
                    start_n = 2;
                    if start_n > max_gram {
                        break;
                    }
                }
            }
        }
    }

    let mut out = vec![0.0f32; b * output_size];
    for bi in 0..b {
        for i in 0..output_size {
            let f = freqs[bi * output_size + i];
            let w = weights.get(i).copied().unwrap_or(1.0);
            out[bi * output_size + i] = match mode {
                "IDF" => if f > 0 { w } else { 0.0 },
                "TFIDF" => f as f32 * w,
                _ => f as f32,
            };
        }
    }
    let out_shape = if is_2d { vec![b, output_size] } else { vec![output_size] };
    Ok(Tensor::new(out_shape, out))
}

// ---------------------------------------------------------------------------------------------
// ai.onnx.ml opset 5: TreeEnsemble & opset 4: LabelEncoder (tensor attributes)

fn tree_ensemble_v5(node: &Node, x: &Tensor) -> Result<Tensor> {
    let (n, f) = match x.shape.as_slice() {
        [] => (1, 1),
        [f] => (1, *f),
        [n, rest @ ..] => (*n, rest.iter().product()),
    };
    let n_targets = node.int("n_targets", 1).max(1) as usize;
    let agg = node.int("aggregate_function", 1); // 0=AVERAGE, 1=SUM, 2=MIN, 3=MAX
    let post_mode = node.int("post_transform", 0); // 0=NONE, 1=SOFTMAX, 2=LOGISTIC, 3=SOFTMAX_ZERO, 4=PROBIT

    let feats = node.ints("nodes_featureids").unwrap_or_default();
    let splits = node.tensor("nodes_splits").map(|t| t.data).or_else(|| node.floats("nodes_splits")).unwrap_or_default();
    let modes = node.tensor("nodes_modes").map(|t| t.ints()).or_else(|| node.ints("nodes_modes")).unwrap_or_default();
    let true_ids = node.ints("nodes_truenodeids").unwrap_or_default();
    let true_leafs = node.ints("nodes_trueleafs").unwrap_or_default();
    let false_ids = node.ints("nodes_falsenodeids").unwrap_or_default();
    let false_leafs = node.ints("nodes_falseleafs").unwrap_or_default();
    let missing_true = node.ints("nodes_missing_value_tracks_true").unwrap_or_default();
    let tree_roots = node.ints("tree_roots").unwrap_or_default();
    let leaf_targets = node.ints("leaf_targetids").unwrap_or_default();
    let leaf_weights = node.tensor("leaf_weights").map(|t| t.data).or_else(|| node.floats("leaf_weights")).unwrap_or_default();
    let membership_raw = node.tensor("membership_values").map(|t| t.data).or_else(|| node.floats("membership_values")).unwrap_or_default();

    // Parse NaN-delimited membership sets for BRANCH_MEMBER (mode == 6) nodes.
    let mut member_sets: Vec<Vec<f32>> = Vec::new();
    let mut cur_set = Vec::new();
    for &v in &membership_raw {
        if v.is_nan() {
            member_sets.push(std::mem::take(&mut cur_set));
        } else {
            cur_set.push(v);
        }
    }
    if !cur_set.is_empty() {
        member_sets.push(cur_set);
    }
    let mut node_member_idx: Vec<usize> = vec![usize::MAX; modes.len()];
    let mut m_idx = 0usize;
    for (i, &m) in modes.iter().enumerate() {
        if m == 6 {
            node_member_idx[i] = m_idx;
            m_idx += 1;
        }
    }

    let mut out = vec![0.0f32; n * n_targets];
    for r in 0..n {
        let row = &x.data[r * f..(r + 1) * f];
        let scores = &mut out[r * n_targets..(r + 1) * n_targets];
        let mut seen = vec![false; n_targets];
        for &root in &tree_roots {
            let mut at = root as usize;
            let mut is_leaf = false;
            for _ in 0..feats.len() + 1 {
                if is_leaf {
                    break;
                }
                if at >= feats.len() {
                    break;
                }
                let feat = feats[at].max(0) as usize;
                let xv = row.get(feat).copied().unwrap_or(f32::NAN);
                let mode = modes.get(at).copied().unwrap_or(0);
                let thr = splits.get(at).copied().unwrap_or(0.0);
                let go_true = if xv.is_nan() {
                    missing_true.get(at).copied().unwrap_or(0) != 0
                } else {
                    match mode {
                        0 => xv <= thr, // BRANCH_LEQ
                        1 => xv < thr,  // BRANCH_LT
                        2 => xv >= thr, // BRANCH_GTE
                        3 => xv > thr,  // BRANCH_GT
                        4 => xv == thr, // BRANCH_EQ
                        5 => xv != thr, // BRANCH_NEQ
                        6 => {
                            let mi = node_member_idx[at];
                            member_sets.get(mi).is_some_and(|set| set.contains(&xv))
                        }
                        _ => false,
                    }
                };
                if go_true {
                    is_leaf = true_leafs.get(at).copied().unwrap_or(0) != 0;
                    at = true_ids.get(at).copied().unwrap_or(0) as usize;
                } else {
                    is_leaf = false_leafs.get(at).copied().unwrap_or(0) != 0;
                    at = false_ids.get(at).copied().unwrap_or(0) as usize;
                }
            }
            if is_leaf && at < leaf_targets.len() && at < leaf_weights.len() {
                let tid = leaf_targets[at] as usize;
                let w = leaf_weights[at];
                if tid < n_targets {
                    match agg {
                        2 => scores[tid] = if seen[tid] { scores[tid].min(w) } else { w },
                        3 => scores[tid] = if seen[tid] { scores[tid].max(w) } else { w },
                        _ => scores[tid] += w,
                    }
                    seen[tid] = true;
                }
            }
        }
        if agg == 0 && !tree_roots.is_empty() {
            let denom = tree_roots.len() as f32;
            scores.iter_mut().for_each(|v| *v /= denom);
        }
        match post_mode {
            1 | 3 => {
                let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in scores.iter_mut() {
                    *v = if post_mode == 3 && *v == 0.0 { 0.0 } else { (*v - m).exp() };
                    sum += *v;
                }
                if sum > 0.0 {
                    scores.iter_mut().for_each(|v| *v /= sum);
                }
            }
            2 => scores.iter_mut().for_each(|v| *v = ops::sigmoid(*v)),
            4 => {
                // PROBIT: sqrt(2) * erfinv(2*p - 1)
                scores.iter_mut().for_each(|v| *v = std::f32::consts::SQRT_2 * erfinv(2.0 * *v - 1.0));
            }
            _ => {}
        }
    }
    Ok(Tensor::new(vec![n, n_targets], out))
}

/// Rational approximation of inverse error function (Winitzki / Acklam refinement, < 1e-6 error).
fn erfinv(x: f32) -> f32 {
    if x <= -1.0 {
        return f32::NEG_INFINITY;
    }
    if x >= 1.0 {
        return f32::INFINITY;
    }
    if x == 0.0 {
        return 0.0;
    }
    let xd = x as f64;
    let a = 0.147f64;
    let ln = (1.0 - xd * xd).ln();
    let term = 2.0 / (PI * a) + ln * 0.5;
    let mut y = xd.signum() * ((term * term - ln / a).sqrt() - term).sqrt();
    // Two Halley/Newton steps for full f32 precision.
    let c = 2.0 / PI.sqrt();
    for _ in 0..2 {
        let err = crate::ops::erf(y as f32) as f64 - xd;
        y -= err / (c * (-y * y).exp());
    }
    y as f32
}

fn label_encoder_v4(node: &Node, x: &Tensor) -> Result<Tensor> {
    let keys_t = node.tensor("keys_tensor");
    let vals_t = node.tensor("values_tensor");
    let def_t = node.tensor("default_tensor");

    let keys_s: Option<Vec<String>> = keys_t.as_ref().and_then(|t| t.as_strings().map(|s| s.to_vec())).or_else(|| node.strs("keys_strings"));
    let keys_n: Option<Vec<f32>> = keys_t
        .as_ref()
        .filter(|t| t.as_strings().is_none())
        .map(|t| t.data.clone())
        .or_else(|| node.ints("keys_int64s").map(|v| v.into_iter().map(|k| k as f32).collect()))
        .or_else(|| node.floats("keys_floats"));

    let vals_s: Option<Vec<String>> = vals_t.as_ref().and_then(|t| t.as_strings().map(|s| s.to_vec())).or_else(|| node.strs("values_strings"));
    let vals_n: Option<Vec<f32>> = vals_t
        .as_ref()
        .filter(|t| t.as_strings().is_none())
        .map(|t| t.data.clone())
        .or_else(|| node.ints("values_int64s").map(|v| v.into_iter().map(|k| k as f32).collect()))
        .or_else(|| node.floats("values_floats"));

    // Opset 4: if a key is repeated, the last occurrence takes precedence.
    let idx: Vec<Option<usize>> = match (x.as_strings(), &keys_s, &keys_n) {
        (Some(s), Some(k), _) => s.iter().map(|w| k.iter().rposition(|kk| kk == w)).collect(),
        (None, _, Some(k)) => x.data.iter().map(|v| k.iter().rposition(|kk| kk == v || (kk.is_nan() && v.is_nan()))).collect(),
        _ => bail!("{}: LabelEncoder keys do not match input type", node.name),
    };
    match (vals_s, vals_n) {
        (Some(v), _) => {
            let d = def_t
                .as_ref()
                .and_then(|t| t.as_strings().and_then(|s| s.first()).cloned())
                .or_else(|| node.str("default_string").map(str::to_string))
                .unwrap_or_else(|| "_Unused".to_string());
            Ok(Tensor::strings(x.shape.clone(), idx.iter().map(|i| i.and_then(|i| v.get(i).cloned()).unwrap_or_else(|| d.clone())).collect()))
        }
        (None, Some(v)) => {
            let d = def_t
                .as_ref()
                .and_then(|t| t.data.first().copied())
                .unwrap_or_else(|| if node.ints("values_int64s").is_some() { node.int("default_int64", -1) as f32 } else { node.float("default_float", -0.0) });
            Ok(Tensor::new(x.shape.clone(), idx.iter().map(|i| i.and_then(|i| v.get(i).copied()).unwrap_or(d)).collect()))
        }
        _ => bail!("{}: LabelEncoder has no values", node.name),
    }
}
