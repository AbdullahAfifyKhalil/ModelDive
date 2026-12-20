//! Integer, FP8, and HQQ quantization kernels.

use super::*;

// ---------------------------------------------------------------------------------------------
// GPTQ.

/// A matrix quantised to integer codes with per-group scales and zero points.
pub struct IntQuant {
    pub rows: usize,
    pub cols: usize,
    /// rows × cols codes, original column order.
    pub q: Vec<u8>,
    /// groups × rows.
    pub scales: Vec<f32>,
    pub zeros: Vec<u32>,
    /// Group of each input column.
    pub g_idx: Vec<i32>,
    pub groups: usize,
}

/// GPTQ's `Quantizer.find_params(weight=True)` for one row's values.
pub(super) fn find_params(x: &[f32], maxq: u32, sym: bool) -> (f32, f32) {
    let mut xmin = x.iter().cloned().fold(f32::INFINITY, f32::min).min(0.0);
    let mut xmax = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max).max(0.0);
    if sym {
        xmax = xmax.max(xmin.abs());
        if xmin < 0.0 {
            xmin = -xmax;
        }
    }
    if xmin == 0.0 && xmax == 0.0 {
        xmin = -1.0;
        xmax = 1.0;
    }
    let scale = (xmax - xmin) / maxq as f32;
    let zero = if sym { maxq.div_ceil(2) as f32 } else { (-xmin / scale).round_ties_even() };
    (scale, zero)
}

pub(super) fn quant_code(x: f32, scale: f32, zero: f32, maxq: u32) -> f32 {
    if scale == 0.0 || !scale.is_finite() {
        return zero.clamp(0.0, maxq as f32);
    }
    ((x / scale).round_ties_even() + zero).clamp(0.0, maxq as f32)
}

/// GPTQ (IST-DASLab / AutoGPTQ `fasterquant`, blocksize 128, static_groups off) of `w`
/// (rows × cols, outputs × inputs) with Hessian `h` (cols × cols, `2/n · Σ x xᵀ`); without a
/// Hessian it is round-to-nearest with the same parameters.
#[allow(clippy::too_many_arguments)]
pub fn gptq(w: &[f32], rows: usize, cols: usize, h: Option<&[f32]>, bits: u32, group: usize, sym: bool, act_order: bool, damp: f64) -> Result<IntQuant> {
    if !(1..=8).contains(&bits) {
        bail!("GPTQ bits must be in 1..=8 (got {bits})");
    }
    let w_req = rows.checked_mul(cols).ok_or_else(|| Error::new("GPTQ matrix dimensions overflow"))?;
    let h_req = cols.checked_mul(cols).ok_or_else(|| Error::new("GPTQ Hessian dimensions overflow"))?;
    if rows == 0 || cols == 0 {
        bail!("GPTQ matrix dimensions must be positive (got {rows}×{cols})");
    }
    if w.len() < w_req {
        bail!("GPTQ weight length {} is smaller than {rows}×{cols}", w.len());
    }
    if let Some(h) = h {
        if h.len() < h_req {
            bail!("GPTQ Hessian length {} is smaller than {cols}×{cols}", h.len());
        }
    }
    let maxq = (1u32 << bits) - 1;
    let group = if group == 0 { cols } else { group };
    // Column-major copy: wt[c] is column c (all rows).
    let mut wt = vec![0f32; w_req];
    for r in 0..rows {
        for c in 0..cols {
            wt[c * rows + r] = w[r * cols + c];
        }
    }
    let mut hh: Vec<f64> = match h {
        Some(h) => h[..h_req].iter().map(|&v| v as f64).collect(),
        None => {
            let mut e = vec![0f64; h_req];
            (0..cols).for_each(|i| e[i * cols + i] = 1.0);
            e
        }
    };
    for i in 0..cols {
        if hh[i * cols + i] == 0.0 {
            hh[i * cols + i] = 1.0;
            wt[i * rows..(i + 1) * rows].iter_mut().for_each(|v| *v = 0.0);
        }
    }
    let mut perm: Vec<usize> = (0..cols).collect();
    if act_order {
        perm.sort_by(|&a, &b| hh[b * cols + b].total_cmp(&hh[a * cols + a]));
        let old_w = wt.clone();
        for (j, &p) in perm.iter().enumerate() {
            wt[j * rows..(j + 1) * rows].copy_from_slice(&old_w[p * rows..(p + 1) * rows]);
        }
        let old_h = hh.clone();
        for i in 0..cols {
            for j in 0..cols {
                hh[i * cols + j] = old_h[perm[i] * cols + perm[j]];
            }
        }
    }
    let mean_diag = (0..cols).map(|i| hh[i * cols + i]).sum::<f64>() / cols as f64;
    let d = damp * mean_diag;
    (0..cols).for_each(|i| hh[i * cols + i] += d);
    let u = if h.is_none() {
        // Identity Hessian: Hinv's factor is diagonal (1/sqrt(1 + damp)); no error is spread.
        let mut u = vec![0f32; cols * cols];
        (0..cols).for_each(|i| u[i * cols + i] = (1.0 / hh[i * cols + i].sqrt()) as f32);
        u
    } else {
        inverse_cholesky_upper(&hh, cols).ok_or_else(|| Error::new("GPTQ: the Hessian is not positive definite (try a larger damp_percent)"))?
    };
    drop(hh);
    let groups = cols.div_ceil(group);
    let mut q_perm = vec![0u8; rows * cols]; // column-major, permuted
    let mut scales = vec![0f32; groups * rows];
    let mut zeros = vec![0f32; groups * rows];
    let (mut sc, mut zc) = (vec![0f32; rows], vec![0f32; rows]);
    let block = 128usize;
    let mut i1 = 0;
    while i1 < cols {
        let i2 = (i1 + block).min(cols);
        let count = i2 - i1;
        let mut w1 = wt[i1 * rows..i2 * rows].to_vec();
        let mut err1 = vec![0f32; count * rows];
        for i in 0..count {
            let col = i1 + i;
            if col % group == 0 {
                // Parameters from the outer W (not yet updated by errors inside this block).
                let g = col / group;
                let end = (col + group).min(cols);
                let shared_s = SharedPtr32(sc.as_mut_ptr());
                let shared_z = SharedPtr32(zc.as_mut_ptr());
                let wt_ref = &wt;
                crate::pool::run(rows.div_ceil(256), |b| {
                    let (ss, zz) = (&shared_s, &shared_z);
                    let mut vals = Vec::with_capacity(end - col);
                    for r in b * 256..((b + 1) * 256).min(rows) {
                        vals.clear();
                        vals.extend((col..end).map(|c| wt_ref[c * rows + r]));
                        let (s, z) = find_params(&vals, maxq, sym);
                        unsafe {
                            *ss.0.add(r) = s;
                            *zz.0.add(r) = z;
                        }
                    }
                });
                scales[g * rows..(g + 1) * rows].copy_from_slice(&sc);
                zeros[g * rows..(g + 1) * rows].copy_from_slice(&zc);
            }
            let dval = u[col * cols + col];
            let (wcol, rest) = w1[i * rows..].split_at_mut(rows);
            let e = &mut err1[i * rows..(i + 1) * rows];
            for r in 0..rows {
                let qv = quant_code(wcol[r], sc[r], zc[r], maxq);
                q_perm[col * rows + r] = qv as u8;
                let deq = sc[r] * (qv - zc[r]);
                e[r] = if dval.abs() > 1e-30 && dval.is_finite() { (wcol[r] - deq) / dval } else { 0.0 };
            }
            // W1[:, i+1:] -= err ⊗ Hinv1[i, i+1:]
            let urow = &u[col * cols + col + 1..col * cols + i2];
            let e: &[f32] = e;
            let shared = SharedPtr32(rest.as_mut_ptr());
            let n_rest = count - i - 1;
            crate::pool::run(n_rest.div_ceil(16), |b| {
                let s = &shared;
                for j in b * 16..((b + 1) * 16).min(n_rest) {
                    let k = urow[j];
                    let c = unsafe { std::slice::from_raw_parts_mut(s.0.add(j * rows), rows) };
                    for (v, &ev) in c.iter_mut().zip(e) {
                        *v -= ev * k;
                    }
                }
            });
        }
        wt[i1 * rows..i2 * rows].copy_from_slice(&w1);
        if i2 < cols {
            // W[:, i2:] -= Err1 · Hinv[i1:i2, i2:]  (column-major: wt[i2..] (n2 × rows) -= Ublkᵀ · err1)
            let n2 = cols - i2;
            let mut ub = vec![0f32; count * n2];
            for i in 0..count {
                ub[i * n2..(i + 1) * n2].copy_from_slice(&u[(i1 + i) * cols + i2..(i1 + i + 1) * cols]);
            }
            modeldive_analysis::linalg::sgemm(true, false, n2, rows, count, -1.0, &ub, &err1, 1.0, &mut wt[i2 * rows..]);
        }
        i1 = i2;
    }
    let mut q = vec![0u8; rows * cols];
    let mut g_idx = vec![0i32; cols];
    for (j, &p) in perm.iter().enumerate() {
        g_idx[p] = (j / group) as i32;
        for r in 0..rows {
            q[r * cols + p] = q_perm[j * rows + r];
        }
    }
    Ok(IntQuant { rows, cols, q, scales, zeros: zeros.iter().map(|&z| z as u32).collect(), g_idx, groups })
}

/// GPTQ v1 tensors: (qweight `[cols·bits/32, rows]`, qzeros `[groups, rows·bits/32]` holding zero−1,
/// scales f16 `[groups, rows]`, g_idx `[cols]`), as little-endian bytes.
pub fn pack_gptq(q: &IntQuant, bits: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    // Fields form one little-endian bit stream along the packed dimension (for 3 bits, 32
    // values over 3 words with fields straddling words, exactly AutoGPTQ's 3-bit `pack`).
    let maxq = (1u32 << bits) - 1;
    let (rows, cols) = (q.rows, q.cols);
    let stream = |n: usize, val: &dyn Fn(usize) -> u32| -> Vec<u32> {
        let mut w = vec![0u32; n * bits as usize / 32];
        for i in 0..n {
            let (bit, v) = (i * bits as usize, val(i) as u64);
            let wide = v << (bit % 32);
            w[bit / 32] |= wide as u32;
            if bit % 32 + bits as usize > 32 {
                w[bit / 32 + 1] |= (wide >> 32) as u32;
            }
        }
        w
    };
    let words = cols * bits as usize / 32;
    let per_out: Vec<Vec<u32>> = (0..rows).map(|o| stream(cols, &|i| q.q[o * cols + i] as u32)).collect();
    let mut qw = Vec::with_capacity(words * rows * 4);
    for wr in 0..words {
        for col in &per_out {
            qw.extend(col[wr].to_le_bytes());
        }
    }
    let mut qz = Vec::new();
    for g in 0..q.groups {
        for w in stream(rows, &|o| q.zeros[g * rows + o].wrapping_sub(1) & maxq) {
            qz.extend(w.to_le_bytes());
        }
    }
    let sc: Vec<u8> = q.scales.iter().flat_map(|&s| f16_bits(s).to_le_bytes()).collect();
    let gi: Vec<u8> = q.g_idx.iter().flat_map(|g| g.to_le_bytes()).collect();
    (qw, qz, sc, gi)
}

// ---------------------------------------------------------------------------------------------
// AWQ.

/// AutoAWQ's `pseudo_quantize_tensor` (zero point, groups) of rows × cols in place; returns the
/// codes, scales and zeros per (row, group) when `codes` is set.
pub(super) fn awq_quant(w: &mut [f32], cols: usize, group: usize, bits: u32, mut codes: Option<&mut IntQuant>) {
    let maxq = ((1u32 << bits) - 1) as f32;
    let gpr = cols / group;
    for (gi, chunk) in w.chunks_mut(group).enumerate() {
        let max = chunk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min = chunk.iter().cloned().fold(f32::INFINITY, f32::min);
        let scale = ((max - min).max(1e-5)) / maxq;
        let zero = (-(min / scale).round_ties_even()).clamp(0.0, maxq);
        let (r, g) = (gi / gpr, gi % gpr);
        for (i, v) in chunk.iter_mut().enumerate() {
            let c = ((*v / scale).round_ties_even() + zero).clamp(0.0, maxq);
            if let Some(q) = codes.as_deref_mut() {
                q.q[r * cols + g * group + i] = c as u8;
            }
            *v = (c - zero) * scale;
        }
        if let Some(q) = codes.as_deref_mut() {
            q.scales[g * q.rows + r] = scale;
            q.zeros[g * q.rows + r] = zero as u32;
        }
    }
}

pub fn awq_codes(w: &[f32], rows: usize, cols: usize, group: usize) -> IntQuant {
    let groups = cols / group;
    let mut q = IntQuant { rows, cols, q: vec![0; rows * cols], scales: vec![0.0; groups * rows], zeros: vec![0; groups * rows], g_idx: (0..cols).map(|c| (c / group) as i32).collect(), groups };
    let mut copy = w.to_vec();
    awq_quant(&mut copy, cols, group, 4, Some(&mut q));
    q
}

/// AutoAWQ GEMM tensors: qweight `[cols, rows/8]`, qzeros `[groups, rows/8]` (nibbles in AWQ
/// order), scales f16 `[groups, rows]`.
pub fn pack_awq(q: &IntQuant) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use modeldive_core::readers::hfquant::AWQ_ORDER;
    let (rows, cols) = (q.rows, q.cols);
    let mut qw = Vec::with_capacity(cols * rows / 2);
    for i in 0..cols {
        for j in 0..rows / 8 {
            let mut word = 0u32;
            for (k, &o) in AWQ_ORDER.iter().enumerate() {
                word |= (q.q[(j * 8 + o) * cols + i] as u32) << (4 * k);
            }
            qw.extend(word.to_le_bytes());
        }
    }
    let mut qz = Vec::new();
    for g in 0..q.groups {
        for j in 0..rows / 8 {
            let mut word = 0u32;
            for (k, &o) in AWQ_ORDER.iter().enumerate() {
                word |= q.zeros[g * rows + j * 8 + o] << (4 * k);
            }
            qz.extend(word.to_le_bytes());
        }
    }
    let sc = q.scales.iter().flat_map(|&s| f16_bits(s).to_le_bytes()).collect();
    (qw, qz, sc)
}

/// Mean squared difference between `x · Wᵀ` for the original and the quantised matrices.
pub(super) fn out_mse(x: &[f32], tokens: usize, cols: usize, mats: &[(&[f32], &[f32], usize)]) -> f64 {
    let mut total = 0f64;
    let mut n = 0usize;
    for (a, b, rows) in mats {
        let mut ya = vec![0f32; tokens * rows];
        let mut yb = vec![0f32; tokens * rows];
        modeldive_analysis::linalg::sgemm(false, true, tokens, *rows, cols, 1.0, x, a, 0.0, &mut ya);
        modeldive_analysis::linalg::sgemm(false, true, tokens, *rows, cols, 1.0, x, b, 0.0, &mut yb);
        total += ya.iter().zip(&yb).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>();
        n += ya.len();
    }
    total / n.max(1) as f64
}

/// AutoAWQ's `_search_best_scale` (duo scaling, grid of 20) for linears sharing the input `x`
/// (tokens × cols): the per-input-channel scales s (weights are multiplied by s, the previous
/// operation divided by it).
pub fn awq_search(x: &[f32], tokens: usize, cols: usize, linears: &[(&[f32], usize)], group: usize) -> Vec<f32> {
    awq_search_block(x, tokens, cols, linears, group, None)
}

/// The block AutoAWQ scores a group on (`module2inspect`): the whole MLP for gate/up, the whole
/// attention for q/k/v. Given the group's (fake-quantised) weights, returns the block output.
pub type AwqBlock<'a> = &'a dyn Fn(&[&[f32]]) -> Vec<f32>;

/// [`awq_search`] with the loss on `block`'s output instead of the group's own outputs.
pub fn awq_search_block(x: &[f32], tokens: usize, cols: usize, linears: &[(&[f32], usize)], group: usize, block: Option<AwqBlock>) -> Vec<f32> {
    let mut x_mean = vec![0f64; cols];
    for t in 0..tokens {
        for (m, v) in x_mean.iter_mut().zip(&x[t * cols..(t + 1) * cols]) {
            *m += v.abs() as f64;
        }
    }
    let x_mean: Vec<f32> = x_mean.iter().map(|v| (v / tokens.max(1) as f64) as f32).collect();
    // w_mean: |w| / max|w| per group, averaged over all rows of all linears.
    let mut w_mean = vec![0f64; cols];
    let mut total_rows = 0usize;
    for (w, rows) in linears {
        for r in 0..*rows {
            let row = &w[r * cols..(r + 1) * cols];
            for g in 0..cols / group {
                let part = &row[g * group..(g + 1) * group];
                let m = part.iter().fold(0f32, |a, v| a.max(v.abs())) + 1e-6;
                for (i, v) in part.iter().enumerate() {
                    w_mean[g * group + i] += (v.abs() / m) as f64;
                }
            }
        }
        total_rows += rows;
    }
    let w_mean: Vec<f32> = w_mean.iter().map(|v| (v / total_rows.max(1) as f64) as f32).collect();
    let n_grid = 20;
    let mut best = (f64::INFINITY, vec![1f32; cols]);
    let reference = block.map(|b| b(&linears.iter().map(|(w, _)| *w).collect::<Vec<_>>()));
    for ratio in 0..n_grid {
        let r = ratio as f32 / n_grid as f32;
        let mut s: Vec<f32> = x_mean.iter().zip(&w_mean).map(|(&xm, &wm)| (xm.powf(r) / (wm.powf(1.0 - r) + 1e-4)).max(1e-4)).collect();
        let (mx, mn) = s.iter().fold((f32::NEG_INFINITY, f32::INFINITY), |(a, b), &v| (a.max(v), b.min(v)));
        let norm = (mx * mn).sqrt();
        s.iter_mut().for_each(|v| *v /= norm);
        let mut qs = Vec::new();
        for (w, _) in linears {
            let mut q: Vec<f32> = w.iter().enumerate().map(|(i, v)| v * s[i % cols]).collect();
            awq_quant(&mut q, cols, group, 4, None);
            q.iter_mut().enumerate().for_each(|(i, v)| *v /= s[i % cols]);
            qs.push(q);
        }
        let loss = match (block, &reference) {
            (Some(b), Some(r)) => {
                let y = b(&qs.iter().map(|q| q.as_slice()).collect::<Vec<_>>());
                y.iter().zip(r).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / y.len().max(1) as f64
            }
            _ => {
                let mats: Vec<(&[f32], &[f32], usize)> = linears.iter().zip(&qs).map(|((w, r), q)| (*w, q.as_slice(), *r)).collect();
                out_mse(x, tokens, cols, &mats)
            }
        };
        if loss < best.0 {
            best = (loss, s);
        }
    }
    best.1
}

/// AutoAWQ's `_compute_best_clip` (512 sampled tokens, shrink up to 50 % in 20 steps) and
/// `apply_clip`, in place on rows × cols.
pub fn awq_clip(w: &mut [f32], rows: usize, cols: usize, x: &[f32], tokens: usize, group: usize) {
    let w_req = rows.checked_mul(cols).expect("awq_clip weight dimensions overflow");
    let x_req = tokens.checked_mul(cols).expect("awq_clip input dimensions overflow");
    assert!(group > 0, "awq_clip group size must be positive");
    assert!(w.len() >= w_req && x.len() >= x_req, "awq_clip buffer lengths do not fit dimensions");
    if rows == 0 || cols == 0 || tokens == 0 {
        return;
    }
    let step = (tokens / 512).max(1);
    let sample: Vec<usize> = (0..tokens).step_by(step).collect();
    let n_grid = 20;
    let gpr = cols / group;
    if gpr == 0 {
        return;
    }
    let shared = SharedPtr32(w.as_mut_ptr());
    crate::pool::run(rows, |r| {
        let s = &shared;
        let row = unsafe { std::slice::from_raw_parts_mut(s.0.add(r * cols), cols) };
        for g in 0..gpr {
            let part = &mut row[g * group..(g + 1) * group];
            let org_max = part.iter().fold(0f32, |a, v| a.max(v.abs()));
            let org_out: Vec<f32> = sample.iter().map(|&t| x[t * cols + g * group..t * cols + (g + 1) * group].iter().zip(part.iter()).map(|(a, b)| a * b).sum()).collect();
            let (mut best_err, mut best_max) = (1e9f32, org_max);
            let mut cur = vec![0f32; group];
            for i_s in 0..n_grid / 2 {
                let max_val = org_max * (1.0 - i_s as f32 / n_grid as f32);
                for (c, v) in cur.iter_mut().zip(part.iter()) {
                    *c = v.clamp(-max_val, max_val);
                }
                awq_quant(&mut cur, group, group, 4, None);
                let err = sample.iter().zip(&org_out).map(|(&t, &o)| {
                    let y: f32 = x[t * cols + g * group..t * cols + (g + 1) * group].iter().zip(&cur).map(|(a, b)| a * b).sum();
                    (y - o) * (y - o)
                }).sum::<f32>() / sample.len().max(1) as f32;
                if err < best_err {
                    best_err = err;
                    best_max = max_val;
                }
            }
            part.iter_mut().for_each(|v| *v = v.clamp(-best_max, best_max));
        }
    });
}

// ---------------------------------------------------------------------------------------------
// FP8 / bitsandbytes / int8.

/// float32 → float8 e5m2 (c10's `fp8e5m2_from_fp32_value`, round to nearest even).
pub fn to_e5m2(x: f32) -> u8 {
    let fp8_max = 143u32 << 23;
    let denorm_mask = 134u32 << 23;
    let mut f = x.to_bits();
    let sign = f & 0x8000_0000;
    f ^= sign;
    let r = if f >= fp8_max {
        0x7B // saturate to the largest finite value (inputs are clamped first)
    } else if f < (113 << 23) {
        let v = (f32::from_bits(f) + f32::from_bits(denorm_mask)).to_bits();
        v.wrapping_sub(denorm_mask) as u8
    } else {
        let mant_odd = (f >> 21) & 1;
        let v = f.wrapping_add((15u32.wrapping_sub(127) << 23).wrapping_add(0xFFFFF)).wrapping_add(mant_odd);
        (v >> 21) as u8
    };
    r | (sign >> 24) as u8
}

pub fn from_e5m2(b: u8) -> f32 {
    f16_value((b as u16) << 8)
}

pub struct Fp8Out {
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
    pub scale_shape: Vec<u64>,
}

/// FP8 with absmax scales (`scale = max|w| / fp8_max`, `q = clamp(w / scale)`), the scale rounded
/// to `sd` first as compressed-tensors does.
pub fn fp8(w: &[f32], rows: usize, cols: usize, scheme: Fp8Scheme, e5m2: bool, sd: Dtype) -> Fp8Out {
    let fmax = if e5m2 { 57344.0f32 } else { 448.0 };
    let round = |v: f32| match sd {
        Dtype::BF16 => f32::from_bits((bf16_bits(v) as u32) << 16),
        Dtype::F16 => f16_value(f16_bits(v)),
        Dtype::F32 => v,
    };
    let (bh, bw) = match scheme {
        Fp8Scheme::Tensor => (rows, cols),
        Fp8Scheme::Channel => (1, cols),
        Fp8Scheme::Block => (128, 128),
    };
    let (gr, gc) = (rows.div_ceil(bh), cols.div_ceil(bw));
    let mut scales = vec![0f32; gr * gc];
    for r in 0..rows {
        for c in 0..cols {
            let k = (r / bh) * gc + c / bw;
            scales[k] = scales[k].max(w[r * cols + c].abs());
        }
    }
    for s in scales.iter_mut() {
        let v = (*s / fmax).max(f32::MIN_POSITIVE);
        *s = round(if *s == 0.0 { 1.0 } else { v });
    }
    let mut data = vec![0u8; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let s = scales[(r / bh) * gc + c / bw];
            // compressed-tensors divides in the model's dtype before the cast.
            let v = round(w[r * cols + c] / s).clamp(-fmax, fmax);
            data[r * cols + c] = if e5m2 { to_e5m2(v) } else { crate::weights::mlx_out::to_fp8(v) };
        }
    }
    let scale_shape = match scheme {
        Fp8Scheme::Tensor => vec![1],
        Fp8Scheme::Channel => vec![rows as u64, 1],
        Fp8Scheme::Block => vec![gr as u64, gc as u64],
    };
    Fp8Out { data, scales, scale_shape }
}

/// bitsandbytes `quantize_4bit` (blockwise absmax, nearest code; `fp4` picks the FP4 book).
pub fn bnb4(w: &[f32], block: usize, fp4: bool) -> (Vec<u8>, Vec<f32>) {
    use modeldive_core::readers::hfquant::{FP4, NF4};
    let code: &[f32; 16] = if fp4 { &FP4 } else { &NF4 };
    // bitsandbytes' default kernel: bucketize against the midpoints of the sorted book
    // (stable order, so FP4's +0 sorts before −0), then map back to the book's index.
    let block = block.max(1);
    let mut order: Vec<usize> = (0..16).collect();
    order.sort_by(|&a, &b| code[a].total_cmp(&code[b]));
    let bounds: Vec<f32> = (0..15).map(|k| (code[order[k]] + code[order[k + 1]]) / 2.0).collect();
    let mut absmax = Vec::with_capacity(w.len().div_ceil(block));
    let mut packed = vec![0u8; w.len().div_ceil(2)];
    for (b, chunk) in w.chunks(block).enumerate() {
        let m = chunk.iter().fold(0f32, |a, v| a.max(v.abs()));
        absmax.push(m);
        let inv = 1.0 / m.max(1e-38);
        for (i, &v) in chunk.iter().enumerate() {
            let x = (v * inv).clamp(-1.0, 1.0);
            let q = bounds.iter().filter(|&&t| t < x).count();
            let best = (0f32, order[q] as u8);
            let at = b * block + i;
            if at.is_multiple_of(2) {
                packed[at / 2] |= best.1 << 4;
            } else {
                packed[at / 2] |= best.1;
            }
        }
    }
    (packed, absmax)
}

// ---------------------------------------------------------------------------------------------
// HQQ (mobiusml/hqq 0.2.x `Quantizer.quantize` with `optimize_weights_proximal_legacy`).

pub struct HqqQuant {
    /// Codes in hqq's grouped order: `[n/group, group]` (axis 1: a group is `group` consecutive
    /// inputs of one row).
    pub codes: Vec<u8>,
    /// Dequantisation scale (hqq stores `1/s`) and zero per group.
    pub scale: Vec<f32>,
    pub zero: Vec<f32>,
}

pub(super) fn hqq_shrink(x: f32, beta: f32, lp: f32) -> f32 {
    // shrink_lp_op: sign(x)·relu(|x| − |x|^(p−1)/β)
    let a = x.abs();
    let v = (a - (1.0 / beta) * a.powf(lp - 1.0)).max(0.0);
    if x > 0.0 {
        v
    } else if x < 0.0 {
        -v
    } else {
        0.0
    }
}

/// HQQ with axis 1, channel-wise groups, `round_zero` and the proximal optimiser (hqq defaults:
/// lp 0.7, β 10, 20 iterations with early stop on the mean absolute error), in f32 as on CPU.
pub fn hqq(w: &[f32], bits: u32, group: usize) -> HqqQuant {
    // hqq_base_quant_config: round_zero only at 4 bits.
    let round_zero = bits == 4;
    let maxv = ((1u32 << bits) - 1) as f32;
    let ng = w.len() / group;
    let mut scale = vec![0f32; ng];
    let mut zero = vec![0f32; ng];
    for (g, x) in w.chunks_exact(group).enumerate() {
        let (mn, mx) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let denom = mx - mn;
        // torch's `int / tensor` is `tensor.reciprocal() * int`.
        let mut s = (1.0 / denom) * maxv;
        if denom.abs() <= 1e-4 {
            s = 1.0;
        }
        s = s.min(2e4);
        scale[g] = s;
        zero[g] = if round_zero { (-mn * s).round_ties_even() } else { -mn * s };
    }
    let (beta, lp) = (10f32, 0.7f32);
    let q = |v: f32, s: f32, z: f32| (v * s + z).round_ties_even().clamp(0.0, maxv);
    let mut best = f64::INFINITY;
    for _ in 0..20 {
        let mut err = 0f64;
        let mut nz = vec![0f32; ng];
        for (g, x) in w.chunks_exact(group).enumerate() {
            let (s, z) = (scale[g], zero[g]);
            let mut acc = 0f64;
            for &v in x {
                let wq = q(v, s, z);
                let wr = (wq - z) / s;
                let we = hqq_shrink(v - wr, beta, lp);
                acc += (wq - (v - we) * s) as f64;
                err += (v - wr).abs() as f64;
            }
            nz[g] = (acc / group as f64) as f32;
        }
        zero = nz;
        let e = err / w.len() as f64;
        if e < best {
            best = e;
        } else {
            break;
        }
    }
    let mut codes = vec![0u8; w.len()];
    for (g, x) in w.chunks_exact(group).enumerate() {
        for (i, &v) in x.iter().enumerate() {
            codes[g * group + i] = q(v, scale[g], zero[g]) as u8;
        }
    }
    HqqQuant { codes, scale: scale.iter().map(|s| 1.0 / s).collect(), zero }
}

pub fn hqq_packing(bits: u32) -> &'static str {
    match bits {
        4 => "4bit_u8",
        3 => "3bit_32",
        2 => "2bit_u8",
        1 => "1bit_u8",
        _ => "8bit_u8",
    }
}

/// hqq's BitPack: rows of the `[rows, cols]` code matrix are split into equal slices that share a
/// byte (u8 packings, first slice in the high bits) or an int32 word (3 bits, 10 slices, rows
/// padded to a multiple of 10). Returns bytes, packed rows and the safetensors dtype.
pub fn pack_hqq(codes: &[u8], rows: usize, cols: usize, bits: u32) -> (Vec<u8>, usize, &'static str) {
    if bits == 3 {
        let padded = rows.div_ceil(10) * 10;
        let step = padded / 10;
        let mut out = Vec::with_capacity(step * cols * 4);
        for r in 0..step {
            for c in 0..cols {
                let mut v = 0u32;
                for k in 0..10 {
                    let row = k * step + r;
                    let code = if row < rows { codes[row * cols + c] as u32 } else { 0 };
                    v |= code << (27 - 3 * k);
                }
                out.extend((v as i32).to_le_bytes());
            }
        }
        return (out, step, "I32");
    }
    let parts = (8 / bits) as usize;
    if parts == 1 {
        return (codes.to_vec(), rows, "U8");
    }
    let step = rows / parts;
    let mut out = vec![0u8; step * cols];
    for k in 0..parts {
        let shift = 8 - bits as usize * (k + 1);
        for r in 0..step {
            for c in 0..cols {
                out[r * cols + c] |= codes[(k * step + r) * cols + c] << shift;
            }
        }
    }
    (out, step, "U8")
}

/// `v` rounded to a stored float type.
pub(super) fn round_to(v: f32, d: Dtype) -> f32 {
    match d {
        Dtype::BF16 => f32::from_bits((bf16_bits(v) as u32) << 16),
        Dtype::F16 => f16_value(f16_bits(v)),
        Dtype::F32 => v,
    }
}

/// SmoothQuant scales (llm-compressor `_calculate_smoothing_scales`): per input column
/// `s = amax_x^α / amax_w^(1−α)`, `amax_w` over all linears of the group; columns whose weights
/// are all zero take `amax_x`.
pub fn smooth_scales(amax: &[f32], ws: &[&[f32]], cols: usize, alpha: f32) -> Vec<f32> {
    let mut wmax = vec![0f32; cols];
    for w in ws {
        for row in w.chunks_exact(cols) {
            wmax.iter_mut().zip(row).for_each(|(a, v)| *a = a.max(v.abs()));
        }
    }
    amax.iter().zip(&wmax).map(|(&a, &w)| if w > 0.0 { a.powf(alpha) / w.powf(1.0 - alpha) } else { a }).collect()
}

/// compressed-tensors int8 symmetric per channel: `scale = absmax / 127.5` in the model dtype
/// (0 → the dtype's eps), `q = clamp(round(w / scale), −128, 127)` with the quotient rounded to
/// the model dtype first.
pub fn int8_channel(w: &[f32], cols: usize, d: Dtype) -> (Vec<u8>, Vec<f32>) {
    int_sym(w, cols, 8, d)
}

/// compressed-tensors symmetric int quantisation per (row, group of `group` inputs):
/// `scale = absmax / ((2^bits − 1) / 2)`, codes in `[−2^(bits−1), 2^(bits−1) − 1]` as i8 bytes.
pub fn int_sym(w: &[f32], group: usize, bits: u32, d: Dtype) -> (Vec<u8>, Vec<f32>) {
    let half = ((1u32 << bits) - 1) as f32 / 2.0;
    let (lo, hi) = (-((1i32 << (bits - 1)) as f32), ((1i32 << (bits - 1)) - 1) as f32);
    let round = |v: f32| round_to(v, d);
    let eps = match d {
        Dtype::BF16 => 0.0078125,
        Dtype::F16 => 0.0009765625,
        Dtype::F32 => f32::EPSILON,
    };
    let mut scales = Vec::with_capacity(w.len() / group);
    let mut q = Vec::with_capacity(w.len());
    for blk in w.chunks_exact(group) {
        let m = blk.iter().fold(0f32, |a, v| a.max(round(*v).abs()));
        let mut s = round(m / half);
        if s == 0.0 {
            s = eps;
        }
        scales.push(s);
        q.extend(blk.iter().map(|v| (round(round(*v) / s).round_ties_even().clamp(lo, hi) as i8) as u8));
    }
    (q, scales)
}

/// bitsandbytes `compress_statistics`: offset = mean(absmax), then `quantize_blockwise(absmax −
/// offset, blocksize=256)` with the dynamic map. On CPU bitsandbytes runs its C kernel
/// (`quantize_block`): `x / absmax`, binary search for the code at or left of it, then the
/// nearer neighbour (ties keep the left one). Returns codes, per-256 absmax, offset.
pub fn bnb_double(absmax: &[f32]) -> (Vec<u8>, Vec<f32>, f32) {
    let offset = (absmax.iter().map(|&v| v as f64).sum::<f64>() / absmax.len().max(1) as f64) as f32;
    let x: Vec<f32> = absmax.iter().map(|v| v - offset).collect();
    let code: Vec<f32> = modeldive_core::readers::hfquant::DYNAMIC_MAP.iter().map(|b| f32::from_bits(*b)).collect();
    let mut nested = Vec::new();
    let mut codes = Vec::with_capacity(x.len());
    for blk in x.chunks(256) {
        let am = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        nested.push(am);
        for &v in blk {
            let n = if am > 0.0 { v / am } else { 0.0 };
            let mut idx = code.partition_point(|c| *c <= n).saturating_sub(1);
            if idx < 255 && (n - code[idx + 1]).abs() < (n - code[idx]).abs() {
                idx += 1;
            }
            codes.push(idx as u8);
        }
    }
    (codes, nested, offset)
}

/// LLM.int8() weights: per-row absmax `SCB`, `q = round(w · 127 / SCB)`.
pub fn int8_rows(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let mut scb = Vec::with_capacity(rows);
    let mut q = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let m = row.iter().fold(0f32, |a, v| a.max(v.abs()));
        scb.push(m);
        let k = if m == 0.0 { 0.0 } else { 127.0 / m };
        q.extend(row.iter().map(|v| ((v * k).round_ties_even().clamp(-127.0, 127.0) as i8) as u8));
    }
    (q, scb)
}

