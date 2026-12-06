//! Dot products straight from llama.cpp's quantised blocks, without decoding a row first.
//!
//! Generating one token reads every weight once, so the speed is set by how few bytes are read and
//! how little work is done per byte. These kernels work on the packed blocks directly.

use modeldive_core::dtype::f16_to_f32;

#[inline]
fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// An input vector quantised to 8 bits in groups of 32, as llama.cpp does before its dot products:
/// the products then run on small integers, which the processor does many at a time.
pub struct QuantX {
    q: Vec<i8>,
    /// Scale of each group of 32.
    d: Vec<f32>,
    /// Exact sum of each group of 32 (for the formats that subtract a minimum).
    sum: Vec<f32>,
}

impl QuantX {
    pub fn new(x: &[f32]) -> QuantX {
        let groups = x.len() / 32;
        let mut q = vec![0i8; groups * 32];
        let mut d = vec![0f32; groups];
        let mut sum = vec![0f32; groups];
        for g in 0..groups {
            let xs = &x[g * 32..g * 32 + 32];
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0;
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (o, v) in q[g * 32..g * 32 + 32].iter_mut().zip(xs) {
                *o = (v * inv).round() as i8;
            }
            d[g] = scale;
            sum[g] = xs.iter().sum();
        }
        QuantX { q, d, sum }
    }
}

#[inline(always)]
fn idot32_scalar(a: &[u8; 32], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for k in 0..32 {
        s += a[k] as i8 as i32 * b[k] as i32;
    }
    s
}

#[inline(always)]
fn idot16_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for k in 0..16 {
        s += a[k] as i32 * b[k] as i32;
    }
    s
}

#[inline(always)]
fn idot32(a: &[u8; 32], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") && b.len() >= 32 {
        return unsafe { neon::dot32(a.as_ptr() as *const i8, b.as_ptr()) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && b.len() >= 32 {
        return unsafe { avx2::dot32(a.as_ptr() as *const i8, b.as_ptr()) };
    }
    idot32_scalar(a, b)
}

#[inline(always)]
fn idot16(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") && a.len() >= 16 && b.len() >= 16 {
        return unsafe { neon::dot16(a.as_ptr(), b.as_ptr()) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && a.len() >= 16 && b.len() >= 16 {
        return unsafe { avx2::dot16(a.as_ptr(), b.as_ptr()) };
    }
    idot16_scalar(a, b)
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// Every Apple-silicon and recent Arm processor has the dot-product instructions.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot32(a: *const i8, b: *const i8) -> i32 {
        let acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b));
        vaddvq_s32(vdotq_s32(acc, vld1q_s8(a.add(16)), vld1q_s8(b.add(16))))
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot16(a: *const i8, b: *const i8) -> i32 {
        vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b)))
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b00_00_00_01>(s));
        _mm_cvtsi128_si32(s)
    }

    /// Exact signed-i8 × signed-i8 dot product over 32 elements via sign-extension to i16
    /// (`vpmovsxbw` + `vpmaddwd`), avoiding any `i8::MIN × i8::MIN` saturation edge case.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot32(a: *const i8, b: *const i8) -> i32 {
        let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a as *const __m128i));
        let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b as *const __m128i));
        let a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.add(16) as *const __m128i));
        let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(16) as *const __m128i));
        let sum = _mm256_add_epi32(_mm256_madd_epi16(a0, b0), _mm256_madd_epi16(a1, b1));
        hsum256_epi32(sum)
    }

    /// Exact signed-i8 × signed-i8 dot product over 16 elements via `vpmovsxbw` + `vpmaddwd`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn dot16(a: *const i8, b: *const i8) -> i32 {
        let a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(a as *const __m128i));
        let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b as *const __m128i));
        hsum256_epi32(_mm256_madd_epi16(a0, b0))
    }
}

/// `x · row` for one quantised row, or None when the type has no kernel here.
#[inline]
pub fn dot(type_id: u32, row: &[u8], x: &QuantX) -> Option<f32> {
    Some(match type_id {
        2 => q4_0(row, x),
        8 => q8_0(row, x),
        12 => q4_k(row, x),
        13 => q5_k(row, x),
        14 => q6_k(row, x),
        _ => return None,
    })
}

pub fn supported(type_id: u32) -> bool {
    matches!(type_id, 2 | 8 | 12 | 13 | 14)
}

fn q4_0(row: &[u8], x: &QuantX) -> f32 {
    let mut total = 0f32;
    for (g, b) in row.chunks_exact(18).enumerate() {
        let qs = &b[2..18];
        let mut w = [0u8; 32];
        for j in 0..16 {
            w[j] = ((qs[j] & 0xF) as i8 - 8) as u8;
            w[j + 16] = ((qs[j] >> 4) as i8 - 8) as u8;
        }
        total += half(b, 0) * x.d[g] * idot32(&w, &x.q[g * 32..g * 32 + 32]) as f32;
    }
    total
}

fn q8_0(row: &[u8], x: &QuantX) -> f32 {
    let mut total = 0f32;
    for (g, b) in row.chunks_exact(34).enumerate() {
        let w: &[u8; 32] = b[2..34].try_into().unwrap();
        total += half(b, 0) * x.d[g] * idot32(w, &x.q[g * 32..g * 32 + 32]) as f32;
    }
    total
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        (((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32)
    }
}

fn q4_k(row: &[u8], x: &QuantX) -> f32 {
    let mut total = 0f32;
    for (bi, b) in row.chunks_exact(144).enumerate() {
        let (d, min) = (half(b, 0), half(b, 2));
        let scales = &b[4..16];
        let qs = &b[16..144];
        let mut acc = 0f32;
        let mut mins = 0f32;
        for step in 0..4 {
            let q = &qs[step * 32..step * 32 + 32];
            let (ga, gb) = (bi * 8 + step * 2, bi * 8 + step * 2 + 1);
            let (mut lo, mut hi) = ([0u8; 32], [0u8; 32]);
            for l in 0..32 {
                lo[l] = q[l] & 0xF;
                hi[l] = q[l] >> 4;
            }
            let (sc1, m1) = scale_min_k4(step * 2, scales);
            let (sc2, m2) = scale_min_k4(step * 2 + 1, scales);
            acc += sc1 * x.d[ga] * idot32(&lo, &x.q[ga * 32..ga * 32 + 32]) as f32 + sc2 * x.d[gb] * idot32(&hi, &x.q[gb * 32..gb * 32 + 32]) as f32;
            mins += m1 * x.sum[ga] + m2 * x.sum[gb];
        }
        total += d * acc - min * mins;
    }
    total
}

fn q5_k(row: &[u8], x: &QuantX) -> f32 {
    let mut total = 0f32;
    for (bi, b) in row.chunks_exact(176).enumerate() {
        let (d, min) = (half(b, 0), half(b, 2));
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        let (mut u1, mut u2) = (1u8, 2u8);
        let mut acc = 0f32;
        let mut mins = 0f32;
        for step in 0..4 {
            let ql = &qs[step * 32..step * 32 + 32];
            let (ga, gb) = (bi * 8 + step * 2, bi * 8 + step * 2 + 1);
            let (mut lo, mut hi) = ([0u8; 32], [0u8; 32]);
            for l in 0..32 {
                lo[l] = (ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
                hi[l] = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            }
            let (sc1, m1) = scale_min_k4(step * 2, scales);
            let (sc2, m2) = scale_min_k4(step * 2 + 1, scales);
            acc += sc1 * x.d[ga] * idot32(&lo, &x.q[ga * 32..ga * 32 + 32]) as f32 + sc2 * x.d[gb] * idot32(&hi, &x.q[gb * 32..gb * 32 + 32]) as f32;
            mins += m1 * x.sum[ga] + m2 * x.sum[gb];
            u1 <<= 2;
            u2 <<= 2;
        }
        total += d * acc - min * mins;
    }
    total
}

fn q6_k(row: &[u8], x: &QuantX) -> f32 {
    let mut total = 0f32;
    for (bi, b) in row.chunks_exact(210).enumerate() {
        let d = half(b, 208);
        let mut acc = 0f32;
        for n in 0..2 {
            let ql = &b[n * 64..n * 64 + 64];
            let qh = &b[128 + n * 32..128 + n * 32 + 32];
            let sc = &b[192 + n * 8..192 + n * 8 + 8];
            // Four runs of 32 weights; each run is one group of x and holds two scales of 16.
            let mut w = [[0i8; 32]; 4];
            for l in 0..32 {
                w[0][l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                w[1][l] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                w[2][l] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                w[3][l] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            }
            for (k, run) in w.iter().enumerate() {
                let g = bi * 8 + n * 4 + k;
                let xq = &x.q[g * 32..g * 32 + 32];
                let s = (sc[k * 2] as i8) as i32 * idot16(&run[..16], &xq[..16]) + (sc[k * 2 + 1] as i8) as i32 * idot16(&run[16..], &xq[16..]);
                acc += x.d[g] * s as f32;
            }
        }
        total += d * acc;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel must agree with decoding the row and multiplying.
    #[test]
    fn kernels_match_decoding() {
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for type_id in [2u32, 8, 12, 13, 14] {
            let (per, bytes) = modeldive_core::readers::quant::block_layout(type_id).unwrap();
            let blocks = 512 / per;
            let mut row: Vec<u8> = (0..blocks * bytes).map(|_| next() as u8).collect();
            // Keep the f16 scales small and finite.
            for b in 0..blocks {
                let at = match type_id {
                    14 => b * bytes + 208,
                    _ => b * bytes,
                };
                row[at] = 0;
                row[at + 1] = 0x2C;
                if matches!(type_id, 12 | 13) {
                    row[at + 2] = 0;
                    row[at + 3] = 0x28;
                }
            }
            let x: Vec<f32> = (0..512).map(|_| (next() % 2000) as f32 / 1000.0 - 1.0).collect();
            let mut w = Vec::new();
            modeldive_core::readers::quant::decode(type_id, &row, &mut w);
            let mut qx = QuantX::new(&x);
            let xr: Vec<f32> = (0..512).map(|i| qx.q[i] as f32 * qx.d[i / 32]).collect();
            // Compare against the same rounded input, so only the kernel's arithmetic is tested.
            qx.sum = xr.chunks(32).map(|c| c.iter().sum()).collect();
            let want: f32 = w.iter().zip(&xr).map(|(a, b)| a * b).sum();
            let got = dot(type_id, &row, &qx).unwrap();
            let norm: f32 = w.iter().map(|a| a.abs()).sum::<f32>() / 100.0;
            assert!((want - got).abs() <= 1e-2 * norm.max(1.0), "type {type_id}: {want} vs {got}");
        }
    }

    #[test]
    fn idot_matches_scalar_including_i8_min_edge_cases() {
        // Explicit i8::MIN (-128) × i8::MIN (-128) edge case: must equal +16384 per element with zero overflow.
        let min32_u8 = [i8::MIN as u8; 32];
        let min32_i8 = [i8::MIN; 32];
        let max32_i8 = [i8::MAX; 32];
        assert_eq!(idot32(&min32_u8, &min32_i8), 32 * 16_384);
        assert_eq!(idot32(&min32_u8, &min32_i8), idot32_scalar(&min32_u8, &min32_i8));
        assert_eq!(idot32(&min32_u8, &max32_i8), 32 * -16_256);
        assert_eq!(idot32(&min32_u8, &max32_i8), idot32_scalar(&min32_u8, &max32_i8));

        assert_eq!(idot16(&min32_i8[..16], &min32_i8[..16]), 16 * 16_384);
        assert_eq!(idot16(&min32_i8[..16], &min32_i8[..16]), idot16_scalar(&min32_i8[..16], &min32_i8[..16]));
        assert_eq!(idot16(&min32_i8[..16], &max32_i8[..16]), 16 * -16_256);
        assert_eq!(idot16(&min32_i8[..16], &max32_i8[..16]), idot16_scalar(&min32_i8[..16], &max32_i8[..16]));

        // Alternating extremes and pseudo-random full-range i8 trials.
        let mut seed = 0x5EED_1234_9999u64;
        let mut next_byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };
        for trial in 0..128 {
            let mut a32 = [0u8; 32];
            let mut b32 = [0i8; 32];
            for k in 0..32 {
                a32[k] = if trial == 0 {
                    [i8::MIN, i8::MAX, -1, 0, 1][k % 5] as u8
                } else {
                    next_byte()
                };
                b32[k] = if trial == 0 {
                    [i8::MIN, -1, i8::MAX, 1, 0][k % 5]
                } else {
                    next_byte() as i8
                };
            }
            assert_eq!(idot32(&a32, &b32), idot32_scalar(&a32, &b32), "idot32 trial {trial}");
            let a16: [i8; 16] = std::array::from_fn(|k| a32[k] as i8);
            assert_eq!(idot16(&a16, &b32[..16]), idot16_scalar(&a16, &b32[..16]), "idot16 trial {trial}");
        }
    }
}
