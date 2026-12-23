//! Dot products straight from llama.cpp's quantised blocks, without decoding a row first.
//!
//! Generating one token reads every weight once, so the speed is set by how few bytes are read and
//! how little work is done per byte. These kernels work on the packed blocks directly and dispatch
//! SIMD (`AVX2` on x86_64, `NEON + dotprod` on aarch64) at the **whole-row** level so there is
//! never a per-block feature check or `vzeroupper` transition inside a row loop.

use modeldive_core::dtype::f16_to_f32;
use std::sync::OnceLock;

const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The 32 values of 16 packed bytes: every low nibble, then every high one, through the table.
#[inline(always)]
fn iq4_values(q: &[u8]) -> [i8; 32] {
    let mut w = [0i8; 32];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of aarch64; 16 bytes are read and 32 written.
    unsafe {
        use std::arch::aarch64::*;
        assert!(q.len() >= 16);
        let (bytes, table) = (vld1q_u8(q.as_ptr()), vld1q_s8(IQ4NL.as_ptr()));
        vst1q_s8(w.as_mut_ptr(), vqtbl1q_s8(table, vandq_u8(bytes, vdupq_n_u8(0xF))));
        vst1q_s8(w.as_mut_ptr().add(16), vqtbl1q_s8(table, vshrq_n_u8::<4>(bytes)));
    }
    #[cfg(not(target_arch = "aarch64"))]
    for j in 0..16 {
        w[j] = IQ4NL[(q[j] & 0xF) as usize];
        w[j + 16] = IQ4NL[(q[j] >> 4) as usize];
    }
    w
}

#[inline(always)]
fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// An input vector quantised to 8 bits in groups of 32, as llama.cpp does before its dot products:
/// the products then run on small integers, which the processor does many at a time.
pub struct QuantX {
    q: Vec<i8>,
    /// Scale of each group of 32.
    d: Vec<f32>,
    /// Exact sum of each group of 32 (for formats that subtract a 32-weight minimum).
    sum: Vec<f32>,
    /// Exact sum of each half-group of 16 (for Q2_K's 16-weight minimums).
    sum16: Vec<f32>,
}

impl QuantX {
    pub fn new(x: &[f32]) -> QuantX {
        let groups = x.len() / 32;
        let mut q = vec![0i8; groups * 32];
        let mut d = vec![0f32; groups];
        let mut sum = vec![0f32; groups];
        let mut sum16 = vec![0f32; groups * 2];
        for g in 0..groups {
            let xs = &x[g * 32..g * 32 + 32];
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0;
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (o, v) in q[g * 32..g * 32 + 32].iter_mut().zip(xs) {
                *o = (v * inv).round() as i8;
            }
            d[g] = scale;
            let s0: f32 = xs[..16].iter().sum();
            let s1: f32 = xs[16..32].iter().sum();
            sum16[g * 2] = s0;
            sum16[g * 2 + 1] = s1;
            sum[g] = s0 + s1;
        }
        QuantX { q, d, sum, sum16 }
    }
}

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        (((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32)
    }
}

/// Generates a complete whole-row quantised dot-product kernel suite (`dot_row`) compiled under
/// one uniform ISA target feature so the inner `dot32`/`dot16` calls inline cleanly across the
/// entire row with zero per-32-weight runtime dispatch or `vzeroupper` transitions.
macro_rules! impl_qdot_suite {
    ($dot32:path, $dot16:path $(, #[$attr:meta])*) => {
        $(#[$attr])*
        pub unsafe fn dot_row(type_id: u32, row: &[u8], x: &QuantX) -> Option<f32> {
            Some(match type_id {
                2 => q4_0(row, x),
                3 => q4_1(row, x),
                6 => q5_0(row, x),
                7 => q5_1(row, x),
                8 => q8_0(row, x),
                10 => q2_k(row, x),
                11 => q3_k(row, x),
                12 => q4_k(row, x),
                13 => q5_k(row, x),
                14 => q6_k(row, x),
                20 => iq4_nl(row, x),
                23 => iq4_xs(row, x),
                _ => return None,
            })
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q4_0(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (g, b) in row.chunks_exact(18).enumerate() {
                let qs = &b[2..18];
                let mut w = [0i8; 32];
                for j in 0..16 {
                    w[j] = (qs[j] & 0xF) as i8 - 8;
                    w[j + 16] = (qs[j] >> 4) as i8 - 8;
                }
                total += half(b, 0) * x.d[g] * $dot32(w.as_ptr(), x.q.as_ptr().add(g * 32)) as f32;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q4_1(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (g, b) in row.chunks_exact(20).enumerate() {
                let qs = &b[4..20];
                let mut w = [0i8; 32];
                for j in 0..16 {
                    w[j] = (qs[j] & 0xF) as i8;
                    w[j + 16] = (qs[j] >> 4) as i8;
                }
                total += half(b, 0) * x.d[g] * $dot32(w.as_ptr(), x.q.as_ptr().add(g * 32)) as f32 + half(b, 2) * x.sum[g];
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q5_0(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (g, b) in row.chunks_exact(22).enumerate() {
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                let qs = &b[6..22];
                let mut w = [0i8; 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    w[j] = (((qs[j] & 0xF) as u32 | xh0) as i8) - 16;
                    w[j + 16] = (((qs[j] >> 4) as u32 | xh1) as i8) - 16;
                }
                total += half(b, 0) * x.d[g] * $dot32(w.as_ptr(), x.q.as_ptr().add(g * 32)) as f32;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q5_1(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (g, b) in row.chunks_exact(24).enumerate() {
                let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                let qs = &b[8..24];
                let mut w = [0i8; 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    w[j] = ((qs[j] & 0xF) as u32 | xh0) as i8;
                    w[j + 16] = ((qs[j] >> 4) as u32 | xh1) as i8;
                }
                total += half(b, 0) * x.d[g] * $dot32(w.as_ptr(), x.q.as_ptr().add(g * 32)) as f32 + half(b, 2) * x.sum[g];
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q8_0(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (g, b) in row.chunks_exact(34).enumerate() {
                total += half(b, 0) * x.d[g] * $dot32(b.as_ptr().add(2) as *const i8, x.q.as_ptr().add(g * 32)) as f32;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q2_k(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (bi, b) in row.chunks_exact(84).enumerate() {
                let scales = &b[0..16];
                let qs = &b[16..80];
                let (d, min) = (half(b, 80), half(b, 82));
                let mut acc = 0f32;
                let mut mins = 0f32;
                let mut is = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for s in 0..4 {
                        let shift = s * 2;
                        let g = bi * 8 + n * 4 + s;
                        let xq = x.q.as_ptr().add(g * 32);
                        let (mut w0, mut w1) = ([0i8; 16], [0i8; 16]);
                        for l in 0..16 {
                            w0[l] = ((q[l] >> shift) & 3) as i8;
                            w1[l] = ((q[l + 16] >> shift) & 3) as i8;
                        }
                        let sc0 = scales[is];
                        let sc1 = scales[is + 1];
                        is += 2;
                        let sum_q = (sc0 & 0xF) as i32 * $dot16(w0.as_ptr(), xq) + (sc1 & 0xF) as i32 * $dot16(w1.as_ptr(), xq.add(16));
                        acc += x.d[g] * sum_q as f32;
                        mins += (sc0 >> 4) as f32 * x.sum16[g * 2] + (sc1 >> 4) as f32 * x.sum16[g * 2 + 1];
                    }
                }
                total += d * acc - min * mins;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q3_k(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (bi, b) in row.chunks_exact(110).enumerate() {
                let hmask = &b[0..32];
                let qs = &b[32..96];
                let raw = &b[96..108];
                let d_all = half(b, 108);
                let mut aux = [0u32; 4];
                for i in 0..3 {
                    aux[i] = u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
                }
                const KMASK1: u32 = 0x0303_0303;
                const KMASK2: u32 = 0x0f0f_0f0f;
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
                aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
                aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
                aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
                let mut scales = [0i8; 16];
                for (i, w) in aux.iter().enumerate() {
                    let bytes = w.to_le_bytes();
                    for k in 0..4 {
                        scales[i * 4 + k] = bytes[k] as i8;
                    }
                }
                let mut acc = 0f32;
                let mut is = 0usize;
                let mut m = 1u8;
                for n in 0..2 {
                    let q = &qs[n * 32..n * 32 + 32];
                    for s in 0..4 {
                        let shift = s * 2;
                        let g = bi * 8 + n * 4 + s;
                        let xq = x.q.as_ptr().add(g * 32);
                        let (mut w0, mut w1) = ([0i8; 16], [0i8; 16]);
                        for l in 0..16 {
                            let h0 = if hmask[l] & m != 0 { 0i8 } else { 4i8 };
                            let h1 = if hmask[l + 16] & m != 0 { 0i8 } else { 4i8 };
                            w0[l] = ((q[l] >> shift) & 3) as i8 - h0;
                            w1[l] = ((q[l + 16] >> shift) & 3) as i8 - h1;
                        }
                        let sc0 = scales[is] as i32 - 32;
                        let sc1 = scales[is + 1] as i32 - 32;
                        is += 2;
                        let sum_q = sc0 * $dot16(w0.as_ptr(), xq) + sc1 * $dot16(w1.as_ptr(), xq.add(16));
                        acc += x.d[g] * sum_q as f32;
                        m <<= 1;
                    }
                }
                total += d_all * acc;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q4_k(row: &[u8], x: &QuantX) -> f32 {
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
                    let (mut lo, mut hi) = ([0i8; 32], [0i8; 32]);
                    for l in 0..32 {
                        lo[l] = (q[l] & 0xF) as i8;
                        hi[l] = (q[l] >> 4) as i8;
                    }
                    let (sc1, m1) = scale_min_k4(step * 2, scales);
                    let (sc2, m2) = scale_min_k4(step * 2 + 1, scales);
                    acc += sc1 * x.d[ga] * $dot32(lo.as_ptr(), x.q.as_ptr().add(ga * 32)) as f32
                        + sc2 * x.d[gb] * $dot32(hi.as_ptr(), x.q.as_ptr().add(gb * 32)) as f32;
                    mins += m1 * x.sum[ga] + m2 * x.sum[gb];
                }
                total += d * acc - min * mins;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q5_k(row: &[u8], x: &QuantX) -> f32 {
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
                    let (mut lo, mut hi) = ([0i8; 32], [0i8; 32]);
                    for l in 0..32 {
                        lo[l] = ((ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as i8;
                        hi[l] = ((ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as i8;
                    }
                    let (sc1, m1) = scale_min_k4(step * 2, scales);
                    let (sc2, m2) = scale_min_k4(step * 2 + 1, scales);
                    acc += sc1 * x.d[ga] * $dot32(lo.as_ptr(), x.q.as_ptr().add(ga * 32)) as f32
                        + sc2 * x.d[gb] * $dot32(hi.as_ptr(), x.q.as_ptr().add(gb * 32)) as f32;
                    mins += m1 * x.sum[ga] + m2 * x.sum[gb];
                    u1 <<= 2;
                    u2 <<= 2;
                }
                total += d * acc - min * mins;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn q6_k(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (bi, b) in row.chunks_exact(210).enumerate() {
                let d = half(b, 208);
                let mut acc = 0f32;
                for n in 0..2 {
                    let ql = &b[n * 64..n * 64 + 64];
                    let qh = &b[128 + n * 32..128 + n * 32 + 32];
                    let sc = &b[192 + n * 8..192 + n * 8 + 8];
                    let mut w = [[0i8; 32]; 4];
                    for l in 0..32 {
                        w[0][l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                        w[1][l] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        w[2][l] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        w[3][l] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    }
                    for (k, run) in w.iter().enumerate() {
                        let g = bi * 8 + n * 4 + k;
                        let xq = x.q.as_ptr().add(g * 32);
                        let s = (sc[k * 2] as i8) as i32 * $dot16(run.as_ptr(), xq)
                            + (sc[k * 2 + 1] as i8) as i32 * $dot16(run.as_ptr().add(16), xq.add(16));
                        acc += x.d[g] * s as f32;
                    }
                }
                total += d * acc;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn iq4_nl(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (g, b) in row.chunks_exact(18).enumerate() {
                let w = iq4_values(&b[2..18]);
                total += half(b, 0) * x.d[g] * $dot32(w.as_ptr(), x.q.as_ptr().add(g * 32)) as f32;
            }
            total
        }

        $(#[$attr])*
        #[inline]
        unsafe fn iq4_xs(row: &[u8], x: &QuantX) -> f32 {
            let mut total = 0f32;
            for (bi, b) in row.chunks_exact(136).enumerate() {
                let d = half(b, 0);
                let scales_h = u16::from_le_bytes([b[2], b[3]]);
                let scales_l = &b[4..8];
                let qs = &b[8..136];
                let mut acc = 0f32;
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = (ls - 32) as f32;
                    let w = iq4_values(&qs[ib * 16..ib * 16 + 16]);
                    let g = bi * 8 + ib;
                    acc += dl * x.d[g] * $dot32(w.as_ptr(), x.q.as_ptr().add(g * 32)) as f32;
                }
                total += d * acc;
            }
            total
        }
    };
}

mod scalar {
    use super::{half, scale_min_k4, QuantX, iq4_values};

    #[inline(always)]
    pub unsafe fn dot32(a: *const i8, b: *const i8) -> i32 {
        let mut s = 0i32;
        for k in 0..32 {
            s += *a.add(k) as i32 * *b.add(k) as i32;
        }
        s
    }

    #[inline(always)]
    pub unsafe fn dot16(a: *const i8, b: *const i8) -> i32 {
        let mut s = 0i32;
        for k in 0..16 {
            s += *a.add(k) as i32 * *b.add(k) as i32;
        }
        s
    }

    impl_qdot_suite!(dot32, dot16);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{half, scale_min_k4, QuantX, iq4_values};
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

    impl_qdot_suite!(dot32, dot16, #[target_feature(enable = "neon,dotprod")]);
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{half, scale_min_k4, QuantX, iq4_values};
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

    impl_qdot_suite!(dot32, dot16, #[target_feature(enable = "avx2")]);
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_neon_dotprod() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// `x · row` for one quantised row, or None when the type has no kernel here.
/// Dispatches SIMD once for the entire row (zero per-block runtime checks or `vzeroupper`).
#[inline]
pub fn dot(type_id: u32, row: &[u8], x: &QuantX) -> Option<f32> {
    if !supported(type_id) {
        return None;
    }
    let (per, bytes) = modeldive_core::readers::quant::block_layout(type_id)?;
    let groups_needed = (row.len() / bytes) * (per / 32);
    if x.d.len() < groups_needed || x.q.len() < groups_needed * 32 || x.sum.len() < groups_needed || x.sum16.len() < groups_needed * 2 {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon_dotprod() {
        return unsafe { neon::dot_row(type_id, row, x) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::dot_row(type_id, row, x) };
    }
    unsafe { scalar::dot_row(type_id, row, x) }
}

pub fn supported(type_id: u32) -> bool {
    matches!(type_id, 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 20 | 23)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idot32(a: &[u8; 32], b: &[i8]) -> i32 {
        #[cfg(target_arch = "aarch64")]
        if has_neon_dotprod() && b.len() >= 32 {
            return unsafe { neon::dot32(a.as_ptr() as *const i8, b.as_ptr()) };
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() && b.len() >= 32 {
            return unsafe { avx2::dot32(a.as_ptr() as *const i8, b.as_ptr()) };
        }
        unsafe { scalar::dot32(a.as_ptr() as *const i8, b.as_ptr()) }
    }

    fn idot16(a: &[i8], b: &[i8]) -> i32 {
        #[cfg(target_arch = "aarch64")]
        if has_neon_dotprod() && a.len() >= 16 && b.len() >= 16 {
            return unsafe { neon::dot16(a.as_ptr(), b.as_ptr()) };
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() && a.len() >= 16 && b.len() >= 16 {
            return unsafe { avx2::dot16(a.as_ptr(), b.as_ptr()) };
        }
        unsafe { scalar::dot16(a.as_ptr(), b.as_ptr()) }
    }

    /// Every kernel must agree with decoding the row and multiplying.
    #[test]
    fn kernels_match_decoding() {
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for type_id in [2u32, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23] {
            let (per, bytes) = modeldive_core::readers::quant::block_layout(type_id).unwrap();
            let blocks = 512 / per;
            let mut row: Vec<u8> = (0..blocks * bytes).map(|_| next() as u8).collect();
            // Keep the f16 scales small and finite.
            for b in 0..blocks {
                let at = match type_id {
                    10 => b * bytes + 80,
                    11 => b * bytes + 108,
                    14 => b * bytes + 208,
                    _ => b * bytes,
                };
                row[at] = 0;
                row[at + 1] = 0x2C;
                if matches!(type_id, 3 | 7 | 10 | 12 | 13) {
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
            qx.sum16 = xr.chunks(16).map(|c| c.iter().sum()).collect();
            let want: f32 = w.iter().zip(&xr).map(|(a, b)| a * b).sum();
            let got = dot(type_id, &row, &qx).unwrap();
            let norm: f32 = w.iter().map(|a| a.abs()).sum::<f32>() / 100.0;
            assert!((want - got).abs() <= 1e-2 * norm.max(1.0), "type {type_id}: {want} vs {got}");
        }
    }

    #[test]
    fn idot_matches_scalar_including_i8_min_edge_cases() {
        let min32_u8 = [i8::MIN as u8; 32];
        let min32_i8 = [i8::MIN; 32];
        let max32_i8 = [i8::MAX; 32];
        assert_eq!(idot32(&min32_u8, &min32_i8), 32 * 16_384);
        assert_eq!(idot32(&min32_u8, &min32_i8), unsafe { scalar::dot32(min32_u8.as_ptr() as *const i8, min32_i8.as_ptr()) });
        assert_eq!(idot32(&min32_u8, &max32_i8), 32 * -16_256);
        assert_eq!(idot32(&min32_u8, &max32_i8), unsafe { scalar::dot32(min32_u8.as_ptr() as *const i8, max32_i8.as_ptr()) });

        assert_eq!(idot16(&min32_i8[..16], &min32_i8[..16]), 16 * 16_384);
        assert_eq!(idot16(&min32_i8[..16], &min32_i8[..16]), unsafe { scalar::dot16(min32_i8.as_ptr(), min32_i8.as_ptr()) });
        assert_eq!(idot16(&min32_i8[..16], &max32_i8[..16]), 16 * -16_256);
        assert_eq!(idot16(&min32_i8[..16], &max32_i8[..16]), unsafe { scalar::dot16(min32_i8.as_ptr(), max32_i8.as_ptr()) });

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
            assert_eq!(idot32(&a32, &b32), unsafe { scalar::dot32(a32.as_ptr() as *const i8, b32.as_ptr()) }, "idot32 trial {trial}");
            let a16: [i8; 16] = std::array::from_fn(|k| a32[k] as i8);
            assert_eq!(idot16(&a16, &b32[..16]), unsafe { scalar::dot16(a16.as_ptr(), b32.as_ptr()) }, "idot16 trial {trial}");
        }
    }
}
