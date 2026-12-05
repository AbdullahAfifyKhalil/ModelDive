//! Quantisers for llama.cpp's block formats, written from ggml's reference algorithms
//! (`ggml-quants.c`): the same searches, the same rounding and the same order of operations, so
//! for the same input the blocks are byte-identical with `llama-quantize` (checked against
//! LM Studio's build of libggml, see `research/test-models/quant_ref.py`).
//!
//! clang on arm64 fuses `a * b + c` inside one expression into a fused multiply-add
//! (`-ffp-contract=on`); `fma` below does the same where ggml's C source has such an expression,
//! which is what makes the searches pick the same scales bit for bit.

use super::f16::{f16_bits, f16_value};

pub const QK_K: usize = 256;
const GROUP_MAX_EPS: f32 = 1e-15;

/// A llama.cpp tensor type we can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
    IQ4XS,
    TQ1_0,
    TQ2_0,
    IQ2XXS,
    IQ2XS,
    IQ2S,
    IQ3XXS,
    IQ3S,
    IQ1S,
    IQ1M,
}

impl QType {
    pub const ALL: [QType; 24] = [QType::F32, QType::F16, QType::BF16, QType::Q4_0, QType::Q4_1, QType::Q5_0, QType::Q5_1, QType::Q8_0, QType::Q2K, QType::Q3K, QType::Q4K, QType::Q5K, QType::Q6K, QType::IQ4NL, QType::IQ4XS, QType::TQ1_0, QType::TQ2_0, QType::IQ2XXS, QType::IQ2XS, QType::IQ2S, QType::IQ3XXS, QType::IQ3S, QType::IQ1S, QType::IQ1M];

    pub fn id(self) -> u32 {
        match self {
            QType::F32 => 0,
            QType::F16 => 1,
            QType::Q4_0 => 2,
            QType::Q4_1 => 3,
            QType::Q5_0 => 6,
            QType::Q5_1 => 7,
            QType::Q8_0 => 8,
            QType::Q2K => 10,
            QType::Q3K => 11,
            QType::Q4K => 12,
            QType::Q5K => 13,
            QType::Q6K => 14,
            QType::IQ4NL => 20,
            QType::IQ4XS => 23,
            QType::BF16 => 30,
            QType::TQ1_0 => 34,
            QType::TQ2_0 => 35,
            QType::IQ2XXS => 16,
            QType::IQ2XS => 17,
            QType::IQ2S => 22,
            QType::IQ3XXS => 18,
            QType::IQ3S => 21,
            QType::IQ1S => 19,
            QType::IQ1M => 29,
        }
    }

    pub fn from_id(id: u32) -> Option<QType> {
        QType::ALL.into_iter().find(|t| t.id() == id)
    }

    pub fn name(self) -> &'static str {
        match self {
            QType::F32 => "F32",
            QType::F16 => "F16",
            QType::BF16 => "BF16",
            QType::Q4_0 => "Q4_0",
            QType::Q4_1 => "Q4_1",
            QType::Q5_0 => "Q5_0",
            QType::Q5_1 => "Q5_1",
            QType::Q8_0 => "Q8_0",
            QType::Q2K => "Q2_K",
            QType::Q3K => "Q3_K",
            QType::Q4K => "Q4_K",
            QType::Q5K => "Q5_K",
            QType::Q6K => "Q6_K",
            QType::IQ4NL => "IQ4_NL",
            QType::IQ4XS => "IQ4_XS",
            QType::TQ1_0 => "TQ1_0",
            QType::TQ2_0 => "TQ2_0",
            QType::IQ2XXS => "IQ2_XXS",
            QType::IQ2XS => "IQ2_XS",
            QType::IQ2S => "IQ2_S",
            QType::IQ3XXS => "IQ3_XXS",
            QType::IQ3S => "IQ3_S",
            QType::IQ1S => "IQ1_S",
            QType::IQ1M => "IQ1_M",
        }
    }

    pub fn from_name(name: &str) -> Option<QType> {
        let n = name.to_ascii_uppercase();
        QType::ALL.into_iter().find(|t| t.name() == n)
    }

    /// (weights per block, bytes per block).
    pub fn block(self) -> (usize, usize) {
        match self {
            QType::F32 => (1, 4),
            QType::F16 | QType::BF16 => (1, 2),
            QType::Q4_0 | QType::IQ4NL => (32, 18),
            QType::Q4_1 => (32, 20),
            QType::Q5_0 => (32, 22),
            QType::Q5_1 => (32, 24),
            QType::Q8_0 => (32, 34),
            QType::Q2K => (256, 84),
            QType::Q3K => (256, 110),
            QType::Q4K => (256, 144),
            QType::Q5K => (256, 176),
            QType::Q6K => (256, 210),
            QType::IQ4XS => (256, 136),
            QType::TQ1_0 => (256, 54),
            QType::TQ2_0 => (256, 66),
            QType::IQ2XXS => (256, 66),
            QType::IQ2XS => (256, 74),
            QType::IQ2S => (256, 82),
            QType::IQ3XXS => (256, 98),
            QType::IQ3S => (256, 110),
            QType::IQ1S => (256, 50),
            QType::IQ1M => (256, 56),
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let (n, b) = self.block();
        cols / n * b
    }

    /// Bits per weight.
    pub fn bits(self) -> f64 {
        let (n, b) = self.block();
        b as f64 * 8.0 / n as f64
    }

    /// Whether an importance matrix changes the result (llama.cpp's `_impl` paths).
    pub fn uses_imatrix(self) -> bool {
        matches!(self, QType::Q4_0 | QType::Q4_1 | QType::Q5_0 | QType::Q5_1 | QType::Q2K | QType::Q3K | QType::Q4K | QType::Q5K | QType::Q6K | QType::IQ4NL | QType::IQ4XS) || self.is_grid()
    }

    /// llama.cpp's grid types (IQ1/IQ2/IQ3), which need an importance matrix to be any good.
    pub fn is_grid(self) -> bool {
        matches!(self, QType::IQ2XXS | QType::IQ2XS | QType::IQ2S | QType::IQ3XXS | QType::IQ3S | QType::IQ1S | QType::IQ1M)
    }

    /// Types `llama-quantize` refuses to write without an importance matrix.
    pub fn requires_imatrix(self) -> bool {
        matches!(self, QType::IQ2XXS | QType::IQ2XS | QType::IQ2S | QType::IQ1S | QType::IQ1M)
    }
}

#[inline]
pub(super) fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

/// a·b + c, fused or not.
#[inline]
fn mad(a: f32, b: f32, c: f32, fused: bool) -> f32 {
    if fused {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline]
pub(super) fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12582912.0;
    (val.to_bits() as i32 & 0x007fffff) - 0x00400000
}

/// Quantise `rows` rows of `cols` values each. `imatrix` (one weight per column) switches the
/// K and IQ types to llama.cpp's importance-weighted searches.
pub fn quantize(t: QType, x: &[f32], cols: usize, imatrix: Option<&[f32]>) -> Vec<u8> {
    let rows = x.len() / cols.max(1);
    let mut out = vec![0u8; rows * t.row_bytes(cols)];
    let rb = t.row_bytes(cols);
    for r in 0..rows {
        quantize_row(t, &x[r * cols..(r + 1) * cols], imatrix, &mut out[r * rb..(r + 1) * rb]).expect("quantize_row failed");
    }
    out
}

/// One row into its blocks.
pub fn quantize_row(t: QType, x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) -> modeldive_core::Result<()> {
    let (n, b) = t.block();
    match t {
        QType::F32 => out.iter_mut().zip(x.iter().flat_map(|v| v.to_le_bytes())).for_each(|(o, v)| *o = v),
        QType::F16 => {
            for (o, v) in out.chunks_exact_mut(2).zip(x) {
                o.copy_from_slice(&f16_bits(*v).to_le_bytes());
            }
        }
        QType::BF16 => {
            for (o, v) in out.chunks_exact_mut(2).zip(x) {
                o.copy_from_slice(&bf16_bits(*v).to_le_bytes());
            }
        }
        QType::Q4_0 | QType::Q4_1 | QType::Q5_0 | QType::Q5_1 if qw.is_some() => legacy_impl(t, x, qw.unwrap(), out),
        _ => {
            for (i, (blk, o)) in x.chunks_exact(n).zip(out.chunks_exact_mut(b)).enumerate() {
                let w = qw.map(|q| &q[i * n..(i + 1) * n]);
                match t {
                    QType::Q8_0 => q8_0(blk, o),
                    QType::Q4_0 => q4_0(blk, o),
                    QType::Q4_1 => q4_1(blk, o),
                    QType::Q5_0 => q5_0(blk, o),
                    QType::Q5_1 => q5_1(blk, o),
                    QType::Q2K => match w {
                        Some(w) => q2_k_impl(blk, o, w),
                        None => q2_k_ref(blk, o),
                    },
                    QType::Q3K => match w {
                        Some(w) => q3_k_impl(blk, o, w),
                        None => q3_k_ref(blk, o),
                    },
                    QType::Q4K | QType::Q5K => match w {
                        Some(w) => q45_k_impl(blk, o, Some(w), t == QType::Q5K),
                        None => q45_k_ref(blk, o, t == QType::Q5K),
                    },
                    QType::Q6K => q6_k(blk, o, w),
                    QType::IQ4NL => iq4(blk, o, w, false),
                    QType::IQ4XS => iq4(blk, o, w, true),
                    QType::TQ1_0 => tq1_0(blk, o),
                    QType::TQ2_0 => tq2_0(blk, o),
                    QType::IQ2XXS => super::iq::iq2_xxs(blk, o, w)?,
                    QType::IQ2XS => super::iq::iq2_xs_s(blk, o, w, false)?,
                    QType::IQ2S => super::iq::iq2_xs_s(blk, o, w, true)?,
                    QType::IQ3XXS => super::iq::iq3(blk, o, w, false),
                    QType::IQ3S => super::iq::iq3(blk, o, w, true),
                    QType::IQ1S => super::iq::iq1_s(blk, o, w)?,
                    QType::IQ1M => super::iq::iq1_m(blk, o, w),
                    _ => unreachable!(),
                }
            }
        }
    }
    Ok(())
}

/// ggml's `quantize_row_q4_0_impl` … `q5_1_impl`: importance-weighted searches whose weights
/// use the variance of the whole row.
fn legacy_impl(t: QType, x: &[f32], qw: &[f32], out: &mut [u8]) {
    let mut sum_x2 = 0f32;
    for &v in x {
        sum_x2 = fma(v, v, sum_x2);
    }
    let sigma2 = sum_x2 / x.len() as f32;
    let (_, bb) = t.block();
    let mut weight = [0f32; 32];
    for (ib, (xb, o)) in x.chunks_exact(32).zip(out.chunks_exact_mut(bb)).enumerate() {
        for j in 0..32 {
            weight[j] = qw[32 * ib + j] * fma(xb[j], xb[j], sigma2).sqrt();
        }
        let mut l = [0u8; 32];
        match t {
            QType::Q4_0 | QType::Q5_0 => {
                let mut li = [0i8; 32];
                let nmax = if t == QType::Q4_0 { 8 } else { 16 };
                let d = make_qx_quants(nmax, xb, &mut li, 1, Some(&weight), (false, false));
                put_f16(o, 0, d);
                for j in 0..32 {
                    l[j] = li[j] as u8;
                }
            }
            _ => {
                let mut min = 0f32;
                let nmax = if t == QType::Q4_1 { 15 } else { 31 };
                let d = make_qkx(nmax, xb, &weight, &mut l, &mut min, -0.9, 0.05, 36, false, true);
                put_f16(o, 0, d);
                put_f16(o, 2, -min);
            }
        }
        match t {
            QType::Q4_0 | QType::Q4_1 => {
                let at = if t == QType::Q4_0 { 2 } else { 4 };
                for j in 0..16 {
                    o[at + j] = l[j] | (l[j + 16] << 4);
                }
            }
            _ => {
                let at = if t == QType::Q5_0 { 2 } else { 4 };
                let mut qh = 0u32;
                for j in 0..16 {
                    let (a, b) = (l[j] as u32, l[j + 16] as u32);
                    o[at + 4 + j] = ((a & 0xF) | ((b & 0xF) << 4)) as u8;
                    qh |= ((a & 0x10) >> 4) << j;
                    qh |= ((b & 0x10) >> 4) << (j + 16);
                }
                o[at..at + 4].copy_from_slice(&qh.to_le_bytes());
            }
        }
    }
}

/// bfloat16 the way ggml rounds it (nearest even; NaN kept quiet).
pub fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fffffff) > 0x7f800000 {
        return ((u >> 16) | 64) as u16;
    }
    ((u + (0x7fff + ((u >> 16) & 1))) >> 16) as u16
}

pub(super) fn put_f16(o: &mut [u8], at: usize, v: f32) -> f32 {
    let h = f16_bits(v);
    o[at..at + 2].copy_from_slice(&h.to_le_bytes());
    f16_value(h)
}

fn absmax_signed(x: &[f32]) -> (f32, f32) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    (amax, max)
}

fn q8_0(x: &[f32], o: &mut [u8]) {
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(o, 0, d);
    for (j, &v) in x.iter().enumerate() {
        o[2 + j] = (v * id).round() as i8 as u8;
    }
}

fn q4_0(x: &[f32], o: &mut [u8]) {
    let (_, max) = absmax_signed(x);
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(o, 0, d);
    for j in 0..16 {
        let a = ((x[j] * id + 8.5) as i8).min(15) as u8;
        let b = ((x[16 + j] * id + 8.5) as i8).min(15) as u8;
        o[2 + j] = a | (b << 4);
    }
}

fn min_max(x: &[f32]) -> (f32, f32) {
    let (mut min, mut max) = (f32::MAX, -f32::MAX);
    for &v in x {
        min = min.min(v);
        max = max.max(v);
    }
    (min, max)
}

fn q4_1(x: &[f32], o: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(o, 0, d);
    put_f16(o, 2, min);
    for j in 0..16 {
        let a = (((x[j] - min) * id + 0.5) as i8).min(15) as u8;
        let b = (((x[16 + j] - min) * id + 0.5) as i8).min(15) as u8;
        o[4 + j] = a | (b << 4);
    }
}

fn q5_0(x: &[f32], o: &mut [u8]) {
    let (_, max) = absmax_signed(x);
    let d = max / -16.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(o, 0, d);
    let mut qh = 0u32;
    for j in 0..16 {
        let a = ((x[j] * id + 16.5) as i8).min(31) as u32;
        let b = ((x[16 + j] * id + 16.5) as i8).min(31) as u32;
        o[6 + j] = ((a & 0xF) | ((b & 0xF) << 4)) as u8;
        qh |= ((a & 0x10) >> 4) << j;
        qh |= ((b & 0x10) >> 4) << (j + 16);
    }
    o[2..6].copy_from_slice(&qh.to_le_bytes());
}

fn q5_1(x: &[f32], o: &mut [u8]) {
    let (min, max) = min_max(x);
    let d = (max - min) / 31.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    put_f16(o, 0, d);
    put_f16(o, 2, min);
    let mut qh = 0u32;
    for j in 0..16 {
        let a = (((x[j] - min) * id + 0.5) as i8) as u32;
        let b = (((x[16 + j] - min) * id + 0.5) as i8) as u32;
        o[8 + j] = ((a & 0xF) | ((b & 0xF) << 4)) as u8;
        qh |= ((a & 0x10) >> 4) << j;
        qh |= ((b & 0x10) >> 4) << (j + 16);
    }
    o[4..8].copy_from_slice(&qh.to_le_bytes());
}

/// `make_qx_quants`: signed symmetric levels with a scale search; L holds `l + nmax`.
/// `fused` = (first pass, scale search): which of ggml's loops clang contracted into fused
/// multiply-adds in the copy of this function a given caller gets (vectorised loops are not
/// contracted, scalar unrolled ones are).
fn make_qx_quants(nmax: i32, x: &[f32], l_out: &mut [i8], rmse_type: i32, qw: Option<&[f32]>, fused: (bool, bool)) -> f32 {
    let (amax, max) = absmax_signed(x);
    if amax < GROUP_MAX_EPS {
        l_out.iter_mut().for_each(|l| *l = 0);
        return 0.0;
    }
    let mut iscale = -(nmax as f32) / max;
    if rmse_type == 0 {
        for (i, &v) in x.iter().enumerate() {
            let l = nearest_int(iscale * v);
            l_out[i] = (nmax + l.clamp(-nmax, nmax - 1)) as i8;
        }
        return 1.0 / iscale;
    }
    let weight = |i: usize| match qw {
        Some(q) => q[i],
        None => match rmse_type {
            1 => x[i] * x[i],
            2 => 1.0,
            3 => x[i].abs(),
            _ => x[i].abs().sqrt(),
        },
    };
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for (i, &v) in x.iter().enumerate() {
        let l = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
        l_out[i] = (l + nmax) as i8;
        let w = weight(i);
        sumlx = mad(w * v, l as f32, sumlx, fused.0);
        suml2 = mad(w * l as f32, l as f32, suml2, fused.0);
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -fma(0.1, is as f32, nmax as f32) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for (i, &v) in x.iter().enumerate() {
            let l = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
            let w = weight(i);
            sumlx = mad(w * v, l as f32, sumlx, fused.1);
            suml2 = mad(w * l as f32, l as f32, suml2, fused.1);
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for (i, &v) in x.iter().enumerate() {
                let l = nearest_int(iscale * v);
                l_out[i] = (nmax + l.clamp(-nmax, nmax - 1)) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// `make_qkx2_quants` (`extra` = false) and `make_qkx3_quants` (`extra` = true, weights may be
/// x²): affine levels 0..=nmax with a min, searched over `nstep` scales.
#[allow(clippy::too_many_arguments)]
fn make_qkx(nmax: i32, x: &[f32], weights: &[f32], l_out: &mut [u8], the_min: &mut f32, rmin: f32, rdelta: f32, nstep: i32, use_mad: bool, three: bool) -> f32 {
    let n = x.len();
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x = fma(w, x[i], sum_x);
    }
    if min > 0.0 {
        min = 0.0;
    }
    if (three && max <= min) || (!three && max == min) {
        l_out.iter_mut().for_each(|l| *l = 0);
        *the_min = -min;
        return 0.0;
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = 0f32;
    for i in 0..n {
        let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l_out[i] = l as u8;
        let mut diff = fma(scale, l_out[i] as f32, min) - x[i];
        diff = if use_mad { diff.abs() } else { diff * diff };
        // Unfused in make_qkx2 (vectorised there), fused in make_qkx3 — found on one block of
        // Qwen2.5-1.5B's blk.2.ffn_up.
        best = if three { fma(weights[i], diff, best) } else { best + weights[i] * diff };
    }
    if nstep < 1 {
        *the_min = -min;
        return scale;
    }
    let mut aux = [0u8; 32];
    for is in 0..=nstep {
        iscale = (fma(rdelta, is as f32, rmin) + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..n {
            let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            aux[i] = l as u8;
            let w = weights[i];
            let lf = l as f32;
            // ggml's make_qkx2_quants loop is not contracted by clang; make_qkx3_quants' is.
            if three {
                sum_l = fma(w, lf, sum_l);
                sum_l2 = fma(w * lf, lf, sum_l2);
                sum_xl = fma(w * lf, x[i], sum_xl);
            } else {
                sum_l += w * lf;
                sum_l2 += w * lf * lf;
                sum_xl += w * lf * x[i];
            }
        }
        let d = fma(sum_w, sum_l2, -(sum_l * sum_l));
        if d > 0.0 {
            let mut this_scale = fma(sum_w, sum_xl, -(sum_x * sum_l)) / d;
            let mut this_min = fma(sum_l2, sum_x, -(sum_l * sum_xl)) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur = 0f32;
            for i in 0..n {
                let mut diff = fma(this_scale, aux[i] as f32, this_min) - x[i];
                diff = if use_mad { diff.abs() } else { diff * diff };
                cur = fma(weights[i], diff, cur);
            }
            if cur < best {
                l_out[..n].copy_from_slice(&aux[..n]);
                best = cur;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    scale
}

/// `make_qp_quants`: positive levels 0..=nmax for the block's scales, weighted.
pub(super) fn make_qp_quants(nmax: i32, x: &[f32], l_out: &mut [u8], qw: &[f32]) -> f32 {
    let n = x.len();
    let max = x.iter().fold(0f32, |a, &v| a.max(v));
    if max < GROUP_MAX_EPS {
        l_out.iter_mut().for_each(|l| *l = 0);
        return 0.0;
    }
    let mut iscale = nmax as f32 / max;
    for i in 0..n {
        l_out[i] = nearest_int(iscale * x[i]) as u8;
    }
    let scale = 1.0 / iscale;
    let mut best = 0f32;
    for i in 0..n {
        let diff = fma(-scale, l_out[i] as f32, x[i]);
        best = fma(qw[i] * diff, diff, best);
    }
    for is in -4..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = fma(0.1, is as f32, nmax as f32) / max;
        let scale_is = 1.0 / iscale_is;
        let mut mse = 0f32;
        for i in 0..n {
            let l = nearest_int(iscale_is * x[i]).min(nmax);
            let diff = fma(-scale_is, l as f32, x[i]);
            mse = fma(qw[i] * diff, diff, mse);
        }
        if mse < best {
            best = mse;
            iscale = iscale_is;
        }
    }
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    let mut li = [0i32; 32];
    for i in 0..n {
        let l = nearest_int(iscale * x[i]).min(nmax);
        // ggml keeps L in uint8_t: a negative level (IQ2_XXS's sign-flipped value) reads back wrapped.
        li[i] = l as u8 as i32;
        let w = qw[i];
        sumlx = fma(w * x[i], l as f32, sumlx);
        suml2 = fma(w * l as f32, l as f32, suml2);
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..n {
            let w = qw[i];
            let mut slx = fma(-(w * x[i]), li[i] as f32, sumlx);
            let mut sl2 = fma(-(w * li[i] as f32), li[i] as f32, suml2);
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest_int(x[i] * sl2 / slx).min(nmax);
                if new_l != li[i] {
                    slx = fma(w * x[i], new_l as f32, slx);
                    sl2 = fma(w * new_l as f32, new_l as f32, sl2);
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        li[i] = new_l as u8 as i32;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for i in 0..n {
        l_out[i] = li[i] as u8;
    }
    if suml2 > 0.0 {
        sumlx / suml2
    } else {
        0.0
    }
}

fn pack2(l: &[u8; 256], qs: &mut [u8]) {
    for j in (0..QK_K).step_by(128) {
        for k in 0..32 {
            qs[j / 4 + k] = l[j + k] | (l[j + k + 32] << 2) | (l[j + k + 64] << 4) | (l[j + k + 96] << 6);
        }
    }
}

// Q2_K: scales[16] | qs[64] | d | dmin
fn q2_k_ref(x: &[f32], o: &mut [u8]) {
    let mut l = [0u8; 256];
    let (mut mins, mut scales) = ([0f32; 16], [0f32; 16]);
    let mut weights = [0f32; 16];
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    for j in 0..16 {
        for k in 0..16 {
            weights[k] = x[16 * j + k].abs();
        }
        scales[j] = make_qkx(3, &x[16 * j..16 * j + 16], &weights, &mut l[16 * j..16 * j + 16], &mut mins[j], -0.5, 0.1, 15, true, false);
        max_scale = if scales[j] > max_scale { scales[j] } else { max_scale };
        max_min = if mins[j] > max_min { mins[j] } else { max_min };
    }
    let q4scale = 15f32;
    if max_scale > 0.0 {
        let iscale = q4scale / max_scale;
        for j in 0..16 {
            o[j] = nearest_int(iscale * scales[j]) as u8;
        }
        put_f16(o, 80, max_scale / q4scale);
    } else {
        o[..16].iter_mut().for_each(|v| *v = 0);
        put_f16(o, 80, 0.0);
    }
    if max_min > 0.0 {
        let iscale = q4scale / max_min;
        for j in 0..16 {
            o[j] |= (nearest_int(iscale * mins[j]) << 4) as u8;
        }
        put_f16(o, 82, max_min / q4scale);
    } else {
        put_f16(o, 82, 0.0);
    }
    q2_k_requant(x, o, &mut l);
}

fn q2_k_requant(x: &[f32], o: &mut [u8], l: &mut [u8; 256]) {
    let dd = f16_value(u16::from_le_bytes([o[80], o[81]]));
    let mm = f16_value(u16::from_le_bytes([o[82], o[83]]));
    for j in 0..16 {
        let d = dd * (o[j] & 0xF) as f32;
        if d == 0.0 {
            continue;
        }
        let dm = mm * (o[j] >> 4) as f32;
        for k in 0..16 {
            l[16 * j + k] = nearest_int((x[16 * j + k] + dm) / d).clamp(0, 3) as u8;
        }
    }
    let mut qs = [0u8; 64];
    pack2(l, &mut qs);
    o[16..80].copy_from_slice(&qs);
}

fn q2_k_impl(x: &[f32], o: &mut [u8], qw: &[f32]) {
    let mut l = [0u8; 256];
    let (mut mins, mut scales, mut sw) = ([0f32; 16], [0f32; 16], [0f32; 16]);
    let mut weight = [0f32; 16];
    let mut sumx2 = 0f32;
    for &v in x {
        sumx2 = fma(v, v, sumx2);
    }
    let sigma2 = sumx2 / QK_K as f32;
    for j in 0..16 {
        for k in 0..16 {
            let v = x[16 * j + k];
            weight[k] = qw[16 * j + k] * fma(v, v, sigma2).sqrt();
        }
        for w in weight {
            sw[j] += w;
        }
        scales[j] = make_qkx(3, &x[16 * j..16 * j + 16], &weight, &mut l[16 * j..16 * j + 16], &mut mins[j], -0.9, 0.05, 36, false, true);
    }
    let (mut ls, mut lm) = ([0u8; 16], [0u8; 16]);
    let dm = make_qp_quants(15, &scales, &mut ls, &sw);
    let mm = make_qp_quants(15, &mins, &mut lm, &sw);
    put_f16(o, 80, dm);
    put_f16(o, 82, mm);
    for j in 0..16 {
        o[j] = ls[j] | (lm[j] << 4);
    }
    q2_k_requant(x, o, &mut l);
}

// Q3_K: hmask[32] | qs[64] | scales[12] | d
fn q3_k_write_scale(o: &mut [u8], j: usize, l: i32) {
    let sc = &mut o[96..108];
    if j < 8 {
        sc[j] = (l & 0xF) as u8;
    } else {
        sc[j - 8] |= ((l & 0xF) << 4) as u8;
    }
    let h = l >> 4;
    sc[j % 4 + 8] |= (h << (2 * (j / 4))) as u8;
}

fn q3_k_finish(x: &[f32], o: &mut [u8], l: &mut [i8; 256]) {
    let dd = f16_value(u16::from_le_bytes([o[108], o[109]]));
    for j in 0..16 {
        let sc8 = &o[96..108];
        let lo = if j < 8 { sc8[j] & 0xF } else { sc8[j - 8] >> 4 } as i32;
        let sc = (lo | ((((sc8[8 + j % 4] >> (2 * (j / 4))) & 3) as i32) << 4)) - 32;
        let d = dd * sc as f32;
        if d == 0.0 {
            continue;
        }
        for k in 0..16 {
            let q = nearest_int(x[16 * j + k] / d).clamp(-4, 3);
            l[16 * j + k] = (q + 4) as i8;
        }
    }
    let hmask = &mut o[0..32];
    hmask.iter_mut().for_each(|v| *v = 0);
    let (mut m, mut hm) = (0usize, 1u8);
    let mut lu = [0u8; 256];
    for j in 0..QK_K {
        let mut v = l[j];
        if v > 3 {
            hmask[m] |= hm;
            v -= 4;
        }
        lu[j] = v as u8;
        m += 1;
        if m == QK_K / 8 {
            m = 0;
            hm <<= 1;
        }
    }
    let mut qs = [0u8; 64];
    pack2(&lu, &mut qs);
    o[32..96].copy_from_slice(&qs);
}

fn q3_k_ref(x: &[f32], o: &mut [u8]) {
    let mut l = [0i8; 256];
    let mut scales = [0f32; 16];
    let (mut max_scale, mut amax) = (0f32, 0f32);
    for j in 0..16 {
        scales[j] = make_q3_quants(4, &x[16 * j..16 * j + 16], &mut l[16 * j..16 * j + 16]);
        let s = scales[j].abs();
        if s > amax {
            amax = s;
            max_scale = scales[j];
        }
    }
    o[96..108].iter_mut().for_each(|v| *v = 0);
    if max_scale != 0.0 {
        let iscale = -32.0 / max_scale;
        for j in 0..16 {
            let q = nearest_int(iscale * scales[j]) as i8 as i32;
            q3_k_write_scale(o, j, q.clamp(-32, 31) + 32);
        }
        put_f16(o, 108, 1.0 / iscale);
    } else {
        put_f16(o, 108, 0.0);
    }
    q3_k_finish(x, o, &mut l);
}

fn make_q3_quants(nmax: i32, x: &[f32], l_out: &mut [i8]) -> f32 {
    let (amax, max) = absmax_signed(x);
    if amax < GROUP_MAX_EPS {
        l_out.iter_mut().for_each(|l| *l = 0);
        return 0.0;
    }
    let iscale = -(nmax as f32) / max;
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    let mut li = [0i32; 16];
    for (i, &v) in x.iter().enumerate() {
        let l = nearest_int(iscale * v).clamp(-nmax, nmax - 1);
        li[i] = l;
        let w = v * v;
        sumlx = fma(w * v, l as f32, sumlx);
        suml2 = fma(w * l as f32, l as f32, suml2);
    }
    for _ in 0..5 {
        let mut changed = 0;
        for (i, &v) in x.iter().enumerate() {
            let w = v * v;
            let mut slx = fma(-(w * v), li[i] as f32, sumlx);
            if slx > 0.0 {
                let mut sl2 = fma(-(w * li[i] as f32), li[i] as f32, suml2);
                let new_l = nearest_int(v * sl2 / slx).clamp(-nmax, nmax - 1);
                if new_l != li[i] {
                    slx = fma(w * v, new_l as f32, slx);
                    sl2 = fma(w * new_l as f32, new_l as f32, sl2);
                    if sl2 > 0.0 && slx * slx * suml2 > sumlx * sumlx * sl2 {
                        li[i] = new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for i in 0..x.len() {
        l_out[i] = (li[i] + nmax) as i8;
    }
    sumlx / suml2
}

fn q3_k_impl(x: &[f32], o: &mut [u8], qw: &[f32]) {
    let mut l = [0i8; 256];
    let (mut scales, mut sw) = ([0f32; 16], [0f32; 16]);
    let mut weight = [0f32; 16];
    let mut sum_x2 = 0f32;
    for &v in x {
        sum_x2 = fma(v, v, sum_x2);
    }
    let sigma2 = 2.0 * sum_x2 / QK_K as f32;
    for j in 0..16 {
        for k in 0..16 {
            let v = x[16 * j + k];
            weight[k] = qw[16 * j + k] * fma(v, v, sigma2).sqrt();
        }
        let mut sumw = 0f32;
        for w in weight {
            sumw += w;
        }
        sw[j] = sumw;
        scales[j] = make_qx_quants(4, &x[16 * j..16 * j + 16], &mut l[16 * j..16 * j + 16], 1, Some(&weight), (false, true));
    }
    o[96..108].iter_mut().for_each(|v| *v = 0);
    let mut ls = [0i8; 16];
    let d_block = make_qx_quants(32, &scales, &mut ls, 1, Some(&sw), (false, true));
    for j in 0..16 {
        q3_k_write_scale(o, j, ls[j] as i32);
    }
    put_f16(o, 108, d_block);
    q3_k_finish(x, o, &mut l);
}

// Q4_K: d | dmin | scales[12] | qs[128]; Q5_K: d | dmin | scales[12] | qh[32] | qs[128]
fn pack_scales_k4(o: &mut [u8], ls: &[u8; 8], lm: &[u8; 8]) {
    let sc = &mut o[4..16];
    for j in 0..8 {
        let (s, m) = (ls[j], lm[j]);
        if j < 4 {
            sc[j] = s;
            sc[j + 4] = m;
        } else {
            sc[j + 4] = (s & 0xF) | ((m & 0xF) << 4);
            sc[j - 4] |= (s >> 4) << 6;
            sc[j] |= (m >> 4) << 6;
        }
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn q45_k_finish(x: &[f32], o: &mut [u8], l: &mut [u8; 256], five: bool) {
    let nmax = if five { 31 } else { 15 };
    let d0 = f16_value(u16::from_le_bytes([o[0], o[1]]));
    let m0 = f16_value(u16::from_le_bytes([o[2], o[3]]));
    for j in 0..8 {
        let (sc, m) = scale_min_k4(j, &o[4..16]);
        let d = d0 * sc as f32;
        if d == 0.0 {
            continue;
        }
        let dm = m0 * m as f32;
        for k in 0..32 {
            l[32 * j + k] = nearest_int((x[32 * j + k] + dm) / d).clamp(0, nmax) as u8;
        }
    }
    if five {
        let mut qh = [0u8; 32];
        let mut ql = [0u8; 128];
        let (mut m1, mut m2) = (1u8, 2u8);
        for (n, qlc) in (0..QK_K).step_by(64).zip(ql.chunks_exact_mut(32)) {
            for j in 0..32 {
                let mut l1 = l[n + j];
                if l1 > 15 {
                    l1 -= 16;
                    qh[j] |= m1;
                }
                let mut l2 = l[n + j + 32];
                if l2 > 15 {
                    l2 -= 16;
                    qh[j] |= m2;
                }
                qlc[j] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }
        o[16..48].copy_from_slice(&qh);
        o[48..176].copy_from_slice(&ql);
    } else {
        for (b, j) in (0..QK_K).step_by(64).enumerate() {
            for k in 0..32 {
                o[16 + b * 32 + k] = l[j + k] | (l[j + k + 32] << 4);
            }
        }
    }
}

fn q45_k_ref(x: &[f32], o: &mut [u8], five: bool) {
    let mut l = [0u8; 256];
    let (mut mins, mut scales) = ([0f32; 8], [0f32; 8]);
    let mut weights = [0f32; 32];
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    for j in 0..8 {
        let xb = &x[32 * j..32 * j + 32];
        let mut sum_x2 = 0f32;
        for &v in xb {
            sum_x2 = fma(v, v, sum_x2);
        }
        let av_x = (sum_x2 / 32.0).sqrt();
        for k in 0..32 {
            weights[k] = av_x + xb[k].abs();
        }
        scales[j] = if five {
            make_qkx(31, xb, &weights, &mut l[32 * j..32 * j + 32], &mut mins[j], -0.5, 0.1, 15, false, false)
        } else {
            make_qkx(15, xb, &weights, &mut l[32 * j..32 * j + 32], &mut mins[j], -1.0, 0.1, 20, false, false)
        };
        if scales[j] > max_scale {
            max_scale = scales[j];
        }
        if mins[j] > max_min {
            max_min = mins[j];
        }
    }
    let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        ls[j] = (nearest_int(inv_scale * scales[j]) as u8).min(63);
        lm[j] = (nearest_int(inv_min * mins[j]) as u8).min(63);
    }
    o[4..16].iter_mut().for_each(|v| *v = 0);
    pack_scales_k4(o, &ls, &lm);
    put_f16(o, 0, max_scale / 63.0);
    put_f16(o, 2, max_min / 63.0);
    q45_k_finish(x, o, &mut l, five);
}

fn q45_k_impl(x: &[f32], o: &mut [u8], qw: Option<&[f32]>, five: bool) {
    let mut l = [0u8; 256];
    let (mut mins, mut scales, mut sw) = ([0f32; 8], [0f32; 8], [0f32; 8]);
    let mut weights = [0f32; 32];
    let mut sum_x2 = 0f32;
    for &v in x {
        sum_x2 = fma(v, v, sum_x2);
    }
    let sigma2 = 2.0 * sum_x2 / QK_K as f32;
    let av_x = sigma2.sqrt();
    for j in 0..8 {
        let xb = &x[32 * j..32 * j + 32];
        match qw {
            Some(q) => {
                for k in 0..32 {
                    weights[k] = q[32 * j + k] * fma(xb[k], xb[k], sigma2).sqrt();
                }
            }
            None => {
                for k in 0..32 {
                    weights[k] = av_x + xb[k].abs();
                }
            }
        }
        let mut sumw = 0f32;
        for w in weights {
            sumw += w;
        }
        sw[j] = sumw;
        let nmax = if five { 31 } else { 15 };
        scales[j] = make_qkx(nmax, xb, &weights, &mut l[32 * j..32 * j + 32], &mut mins[j], -0.9, 0.05, 36, false, true);
    }
    let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
    let d_block = make_qp_quants(63, &scales, &mut ls, &sw);
    let m_block = make_qp_quants(63, &mins, &mut lm, &sw);
    o[4..16].iter_mut().for_each(|v| *v = 0);
    pack_scales_k4(o, &ls, &lm);
    put_f16(o, 0, d_block);
    put_f16(o, 2, m_block);
    q45_k_finish(x, o, &mut l, five);
}

// Q6_K: ql[128] | qh[64] | scales[16] (i8) | d
fn q6_k(x: &[f32], o: &mut [u8], qw: Option<&[f32]>) {
    let mut l = [0i8; 256];
    let mut scales = [0f32; 16];
    let (mut max_scale, mut max_abs) = (0f32, 0f32);
    for ib in 0..16 {
        let w = qw.map(|q| &q[16 * ib..16 * ib + 16]);
        // LM Studio's libggml calls the outlined `make_qx_quants` (vectorised, nothing fused) for
        // the first importance-weighted sub-block only; the loop over the other fifteen is
        // inlined with the scale search unrolled into fused multiply-adds.
        let fused = if w.is_some() && ib == 0 { (false, false) } else { (false, true) };
        let s = make_qx_quants(32, &x[16 * ib..16 * ib + 16], &mut l[16 * ib..16 * ib + 16], 1, w, fused);
        scales[ib] = s;
        if s.abs() > max_abs {
            max_abs = s.abs();
            max_scale = s;
        }
    }
    if max_abs < GROUP_MAX_EPS {
        o.iter_mut().for_each(|v| *v = 0);
        put_f16(o, 208, 0.0);
        return;
    }
    let iscale = -128.0 / max_scale;
    let d0 = put_f16(o, 208, 1.0 / iscale);
    for ib in 0..16 {
        o[192 + ib] = nearest_int(iscale * scales[ib]).min(127) as i8 as u8;
    }
    for j in 0..16 {
        let d = d0 * o[192 + j] as i8 as f32;
        if d == 0.0 {
            continue;
        }
        for k in 0..16 {
            let q = nearest_int(x[16 * j + k] / d).clamp(-32, 31);
            l[16 * j + k] = (q + 32) as i8;
        }
    }
    let lu: Vec<u8> = l.iter().map(|&v| v as u8).collect();
    for (half, j) in (0..QK_K).step_by(128).enumerate() {
        let (ql, qh) = (64 * half, 128 + 32 * half);
        for k in 0..32 {
            let q1 = lu[j + k] & 0xF;
            let q2 = lu[j + k + 32] & 0xF;
            let q3 = lu[j + k + 64] & 0xF;
            let q4 = lu[j + k + 96] & 0xF;
            o[ql + k] = q1 | (q3 << 4);
            o[ql + k + 32] = q2 | (q4 << 4);
            o[qh + k] = (lu[j + k] >> 4) | ((lu[j + k + 32] >> 4) << 2) | ((lu[j + k + 64] >> 4) << 4) | ((lu[j + k + 96] >> 4) << 6);
        }
    }
}

pub const IQ4NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn best_index(x: f32) -> u8 {
    let val = &IQ4NL_VALUES;
    if x <= val[0] as f32 {
        return 0;
    }
    if x >= val[15] as f32 {
        return 15;
    }
    let (mut ml, mut mu) = (0usize, 15usize);
    while mu - ml > 1 {
        let mav = (ml + mu) / 2;
        if x < val[mav] as f32 {
            mu = mav;
        } else {
            ml = mav;
        }
    }
    if x - (val[mu - 1] as f32) < val[mu] as f32 - x {
        (mu - 1) as u8
    } else {
        mu as u8
    }
}

/// `quantize_row_iq4_nl_impl` for one IQ4_NL block (32) or one IQ4_XS super-block (256).
fn iq4(x: &[f32], o: &mut [u8], qw: Option<&[f32]>, xs: bool) {
    let sb = x.len();
    let ntry = 7;
    let values = &IQ4NL_VALUES;
    let mut sigma2 = 0f32;
    for &v in x {
        // ggml's loop here is vectorised: products and sums stay separate.
        sigma2 += v * v;
    }
    sigma2 *= 2.0 / sb as f32;
    let mut l = [0u8; 256];
    let mut scales = [0f32; 8];
    let mut weight = [0f32; 32];
    let (mut max_scale, mut amax_scale) = (0f32, 0f32);
    for ib in 0..sb / 32 {
        let xb = &x[32 * ib..32 * ib + 32];
        match qw {
            Some(q) => {
                for j in 0..32 {
                    weight[j] = q[32 * ib + j] * fma(xb[j], xb[j], sigma2).sqrt();
                }
            }
            None => {
                for j in 0..32 {
                    weight[j] = xb[j] * xb[j];
                }
            }
        }
        let (amax, max) = absmax_signed(xb);
        if amax < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            continue;
        }
        let mut d = -max / values[0] as f32;
        let mut id = 1.0 / d;
        let (mut sumqx, mut sumq2) = (0f32, 0f32);
        for j in 0..32 {
            let k = best_index(id * xb[j]);
            l[32 * ib + j] = k;
            let q = values[k as usize] as f32;
            let w = weight[j];
            sumqx = fma(w * q, xb[j], sumqx);
            sumq2 = fma(w * q, q, sumq2);
        }
        d = sumqx / sumq2;
        let mut best = d * sumqx;
        for itry in -ntry..=ntry {
            id = (itry + values[0] as i32) as f32 / max;
            sumqx = 0.0;
            sumq2 = 0.0;
            for j in 0..32 {
                let k = best_index(id * xb[j]);
                let q = values[k as usize] as f32;
                let w = weight[j];
                sumqx = fma(w * q, xb[j], sumqx);
                sumq2 = fma(w * q, q, sumq2);
            }
            if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                d = sumqx / sumq2;
                best = d * sumqx;
            }
        }
        scales[ib] = d;
        if d.abs() > amax_scale {
            amax_scale = d.abs();
            max_scale = d;
        }
    }
    let qs_at;
    if xs {
        // d | scales_h | scales_l[4] | qs[128]
        qs_at = 8;
        let d = -max_scale / 32.0;
        put_f16(o, 0, d);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut scales_h = 0u16;
        let mut scales_l = [0u8; 4];
        for ib in 0..8 {
            let li = nearest_int(id * scales[ib]).clamp(-32, 31);
            let dl = d * li as f32;
            let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..32 {
                l[32 * ib + j] = best_index(idl * x[32 * ib + j]);
            }
            let lv = (li + 32) as u8;
            if ib % 2 == 0 {
                scales_l[ib / 2] = lv & 0xF;
            } else {
                scales_l[ib / 2] |= (lv & 0xF) << 4;
            }
            scales_h |= ((lv >> 4) as u16) << (2 * (ib % 8));
        }
        o[2..4].copy_from_slice(&scales_h.to_le_bytes());
        o[4..8].copy_from_slice(&scales_l);
    } else {
        qs_at = 2;
        put_f16(o, 0, scales[0]);
        let id = if scales[0] != 0.0 { 1.0 / scales[0] } else { 0.0 };
        for j in 0..32 {
            l[j] = best_index(id * x[j]);
        }
    }
    for i in 0..sb / 32 {
        for j in 0..16 {
            o[qs_at + 16 * i + j] = l[32 * i + j] | (l[32 * i + 16 + j] << 4);
        }
    }
}

/// Ternary {-1, 0, 1}·amax, as ggml's `quantize_row_tq1_0_ref` (no importance weights).
fn ternary(v: f32, id: f32) -> u8 {
    ((v * id).round() as i32 + 1) as u8
}

fn tq1_0(x: &[f32], o: &mut [u8]) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let id = if amax != 0.0 { 1.0 / amax } else { 0.0 };
    let ceil = |q: u8| (q as u16 * 256).div_ceil(243) as u8;
    let mut at = 0;
    for m in 0..32 {
        let mut q = 0u8;
        for n in 0..5 {
            q = q * 3 + ternary(x[m + n * 32], id);
        }
        o[m] = ceil(q);
    }
    at += 160;
    for m in 0..16 {
        let mut q = 0u8;
        for n in 0..5 {
            q = q * 3 + ternary(x[at + m + n * 16], id);
        }
        o[32 + m] = ceil(q);
    }
    at += 80;
    for j in 0..4 {
        let mut q = 0u8;
        for m in 0..4 {
            q = q * 3 + ternary(x[at + j + m * 4], id);
        }
        o[48 + j] = ceil(q * 3);
    }
    put_f16(o, 52, amax);
}

fn tq2_0(x: &[f32], o: &mut [u8]) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let id = if amax != 0.0 { 1.0 / amax } else { 0.0 };
    for j in (0..64).step_by(32) {
        for m in 0..32 {
            let mut q = 0u8;
            for n in 0..4 {
                q += (ternary(x[j * 4 + m + n * 32], id) & 3) << (2 * n);
            }
            o[j + m] = q;
        }
    }
    put_f16(o, 64, amax);
}

/// Decode blocks back to f32 (any of our types).
pub fn dequantize(t: QType, data: &[u8], out: &mut Vec<f32>) {
    match t {
        QType::F32 => out.extend(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        QType::F16 => out.extend(data.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]])))),
        QType::BF16 => out.extend(data.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))),
        _ => modeldive_core::readers::quant::decode(t.id(), data, out),
    }
}
