//! Decoding the block-quantised formats of llama.cpp (GGUF) back to numbers.
//!
//! Each format stores a run of weights (a block of 32 or 256) as small integers with one or two
//! scales. These are ports of the reference decoders in ggml, written out plainly.

use crate::dtype::f16_to_f32;

/// (weights per block, bytes per block) for every quantised type, by ggml type id.
pub fn block_layout(type_id: u32) -> Option<(usize, usize)> {
    Some(match type_id {
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        29 => (256, 56),  // IQ1_M
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        41 => (128, 18),  // Q1_0
        42 => (64, 18),   // Q2_0
        _ => return None,
    })
}

/// The values the first sub-block of one block can hold, as stored in the file: (weights in
/// that sub-block, its levels ascending). Each llama.cpp format writes a sub-block as small
/// integers q with `w = a·q + b`; a and b come from the block's own scales. None for formats
/// whose sub-block grid is not affine (the IQ families, MXFP4, NVFP4) or not decoded here (Q3_K).
pub fn first_grid(type_id: u32, b: &[u8]) -> Option<(usize, Vec<f32>)> {
    let (_, bytes) = block_layout(type_id)?;
    if b.len() < bytes {
        return None;
    }
    let (sub, a, off, lo, hi): (usize, f32, f32, i32, i32) = match type_id {
        2 => (32, half(b, 0), -8.0 * half(b, 0), 0, 15),
        3 => (32, half(b, 0), half(b, 2), 0, 15),
        6 => (32, half(b, 0), -16.0 * half(b, 0), 0, 31),
        7 => (32, half(b, 0), half(b, 2), 0, 31),
        8 => (32, half(b, 0), 0.0, -128, 127),
        10 => {
            // Q2_K: 16 sub-blocks of 16; scale nibble low, min nibble high; d, dmin after.
            let (d, dmin) = (half(b, 80), half(b, 82));
            (16, d * (b[0] & 0xF) as f32, -dmin * (b[0] >> 4) as f32, 0, 3)
        }
        12 | 13 => {
            let (d, dmin) = (half(b, 0), half(b, 2));
            let (sc, m) = scale_min_k4(0, &b[4..16]);
            (32, d * sc as f32, -dmin * m as f32, 0, if type_id == 12 { 15 } else { 31 })
        }
        14 => {
            let a = half(b, 208) * b[192] as i8 as f32;
            (16, a, -32.0 * a, 0, 63)
        }
        15 => {
            let d = f32::from_le_bytes(b[0..4].try_into().ok()?);
            (16, d, 0.0, -128, 127)
        }
        41 => {
            let d = half(b, 0);
            (128, 2.0 * d, -d, 0, 1)
        }
        42 => {
            let d = half(b, 0);
            (64, d, -d, 0, 3)
        }
        _ => return None,
    };
    let mut levels: Vec<f32> = (lo..=hi).map(|q| a * q as f32 + off).collect();
    levels.sort_by(f32::total_cmp);
    Some((sub, levels))
}

/// Whether we can decode this type.
pub fn can_decode(type_id: u32) -> bool {
    matches!(
        type_id,
        2 | 3 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 29 | 34 | 35 | 39 | 40 | 41 | 42
    )
}

fn half(bytes: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// NVFP4 block scale (`E4M3FN` / `UE4M3`, bias 7, `0x00`/`0x80`/`0x7F`/`0xFF` -> `0.0`),
/// preserving the sign bit if present and halved for the doubled `MXFP4` E2M1 table.
#[inline]
fn ue4m3_to_fp32_half(x: u8) -> f32 {
    let mag = x & 0x7F;
    if mag == 0 || mag == 0x7F {
        return 0.0;
    }
    let exp = ((mag >> 3) & 0x0F) as i32;
    let man = (mag & 0x07) as f32;
    let raw = if exp == 0 {
        man * 2f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    };
    let half = raw * 0.5;
    if x & 0x80 != 0 { -half } else { half }
}

const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
const MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decode whole blocks of type `type_id` from `data`, appending to `out`.
pub fn decode(type_id: u32, data: &[u8], out: &mut Vec<f32>) {
    let (per_block, block_bytes) = block_layout(type_id).expect("quantised type");
    out.reserve(data.len() / block_bytes * per_block);
    for b in data.chunks_exact(block_bytes) {
        match type_id {
            2 => {
                let d = half(b, 0);
                let qs = &b[2..18];
                out.extend(qs.iter().map(|&q| ((q & 0xF) as i32 - 8) as f32 * d));
                out.extend(qs.iter().map(|&q| ((q >> 4) as i32 - 8) as f32 * d));
            }
            3 => {
                let (d, m) = (half(b, 0), half(b, 2));
                let qs = &b[4..20];
                out.extend(qs.iter().map(|&q| (q & 0xF) as f32 * d + m));
                out.extend(qs.iter().map(|&q| (q >> 4) as f32 * d + m));
            }
            6 | 7 => {
                let five_one = type_id == 7;
                let d = half(b, 0);
                let (m, at) = if five_one { (half(b, 2), 4) } else { (0.0, 2) };
                let qh = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
                let qs = &b[at + 4..at + 20];
                let offset = if five_one { 0 } else { 16 };
                let value = |x: u32| (x as i32 - offset) as f32 * d + m;
                for j in 0..16 {
                    let xh = ((qh >> j) << 4) & 0x10;
                    out.push(value((qs[j] & 0xF) as u32 | xh));
                }
                for j in 0..16 {
                    let xh = (qh >> (j + 12)) & 0x10;
                    out.push(value((qs[j] >> 4) as u32 | xh));
                }
            }
            8 | 9 => {
                let d = half(b, 0);
                let at = if type_id == 9 { 4 } else { 2 };
                out.extend(b[at..at + 32].iter().map(|&q| q as i8 as f32 * d));
            }
            16..=19 | 21 | 22 | 29 => iq_grid(type_id, b, out),
            10 => q2_k(b, out),
            11 => q3_k(b, out),
            12 => q4_k(b, out),
            13 => q5_k(b, out),
            14 => q6_k(b, out),
            15 => {
                let d = f32::from_le_bytes(b[0..4].try_into().unwrap());
                out.extend(b[4..260].iter().map(|&q| q as i8 as f32 * d));
            }
            20 => {
                let d = half(b, 0);
                let qs = &b[2..18];
                out.extend(qs.iter().map(|&q| IQ4NL[(q & 0xF) as usize] as f32 * d));
                out.extend(qs.iter().map(|&q| IQ4NL[(q >> 4) as usize] as f32 * d));
            }
            23 => {
                let d = half(b, 0);
                let scales_h = u16::from_le_bytes([b[2], b[3]]);
                let scales_l = &b[4..8];
                let qs = &b[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    out.extend(q.iter().map(|&x| IQ4NL[(x & 0xF) as usize] as f32 * dl));
                    out.extend(q.iter().map(|&x| IQ4NL[(x >> 4) as usize] as f32 * dl));
                }
            }
            34 => {
                // TQ1_0: 48 bytes of five trits, 4 bytes of four trits, f16 scale.
                let d = half(b, 52);
                const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
                let trit = |q: u8, n: usize| ((((q.wrapping_mul(POW3[n])) as u16 * 3) >> 8) as i32 - 1) as f32 * d;
                for n in 0..5 {
                    out.extend(b[0..32].iter().map(|&q| trit(q, n)));
                }
                for n in 0..5 {
                    out.extend(b[32..48].iter().map(|&q| trit(q, n)));
                }
                for n in 0..4 {
                    out.extend(b[48..52].iter().map(|&q| trit(q, n)));
                }
            }
            35 => {
                let qs = &b[0..64];
                let d = half(b, 64);
                for j in (0..64).step_by(32) {
                    for l in 0..4 {
                        for m in 0..32 {
                            let q = (qs[j + m] >> (l * 2)) & 3;
                            out.push((q as i32 - 1) as f32 * d);
                        }
                    }
                }
            }
            39 => {
                // The scale is a bare power of two (E8M0, 0xFF = NaN); the table holds values doubled.
                let d = if b[0] == 0xFF { f32::NAN } else { 2f32.powi(b[0] as i32 - 127) * 0.5 };
                let qs = &b[1..17];
                out.extend(qs.iter().map(|&q| MXFP4[(q & 0xF) as usize] as f32 * d));
                out.extend(qs.iter().map(|&q| MXFP4[(q >> 4) as usize] as f32 * d));
            }
            40 => {
                // NVFP4: 4 UE4M3 scales (one per 16-weight sub-block), then 4 × 8 packed bytes.
                for s in 0..4 {
                    let d = ue4m3_to_fp32_half(b[s]);
                    let qs = &b[4 + s * 8..4 + s * 8 + 8];
                    out.extend(qs.iter().map(|&q| MXFP4[(q & 0xF) as usize] as f32 * d));
                    out.extend(qs.iter().map(|&q| MXFP4[(q >> 4) as usize] as f32 * d));
                }
            }
            41 => {
                // Q1_0: f16 scale d, then 16 bytes of 1-bit weights (LSB first: 1 => +d, 0 => -d).
                let d = half(b, 0);
                let neg_d = -d;
                for &byte in &b[2..18] {
                    for bit in 0..8 {
                        out.push(if (byte >> bit) & 1 != 0 { d } else { neg_d });
                    }
                }
            }
            42 => {
                // Q2_0: f16 scale d, then 16 bytes of 2-bit weights (LSB first: 0=>-1, 1=>0, 2=>+1, 3=>+2).
                let d = half(b, 0);
                for &byte in &b[2..18] {
                    for shift in (0..8).step_by(2) {
                        let q = (byte >> shift) & 0x03;
                        out.push((q as i32 - 1) as f32 * d);
                    }
                }
            }
            _ => unreachable!("checked by can_decode"),
        }
    }
}

fn q2_k(b: &[u8], out: &mut Vec<f32>) {
    let scales = &b[0..16];
    let qs = &b[16..80];
    let (d, min) = (half(b, 80), half(b, 82));
    let mut is = 0;
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half_block in 0..2 {
                let sc = scales[is];
                is += 1;
                let (dl, ml) = (d * (sc & 0xF) as f32, min * (sc >> 4) as f32);
                for l in 0..16 {
                    out.push(dl * ((q[l + 16 * half_block] >> shift) & 3) as f32 - ml);
                }
            }
            shift += 2;
        }
    }
}

fn q3_k(b: &[u8], out: &mut Vec<f32>) {
    let hmask = &b[0..32];
    let qs = &b[32..96];
    let raw = &b[96..108];
    let d_all = half(b, 108);
    let mut aux = [0u32; 4];
    for (i, word) in aux.iter_mut().take(3).enumerate() {
        *word = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let (kmask1, kmask2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    let mut scales = [0i8; 16];
    for (i, w) in aux.iter().enumerate() {
        for (k, byte) in w.to_le_bytes().into_iter().enumerate() {
            scales[i * 4 + k] = byte as i8;
        }
    }
    let mut is = 0;
    let mut m = 1u8;
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half_block in 0..2 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let at = l + 16 * half_block;
                    let low = ((q[at] >> shift) & 3) as i32;
                    let high = if hmask[at] & m != 0 { 0 } else { 4 };
                    out.push(dl * (low - high) as f32);
                }
            }
            shift += 2;
            m <<= 1;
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

fn q4_k(b: &[u8], out: &mut Vec<f32>) {
    let (d, min) = (half(b, 0), half(b, 2));
    let scales = &b[4..16];
    let qs = &b[16..144];
    for (step, is) in (0..4).map(|s| (s, s * 2)) {
        let q = &qs[step * 32..step * 32 + 32];
        let (sc1, m1) = scale_min_k4(is, scales);
        let (sc2, m2) = scale_min_k4(is + 1, scales);
        let (d1, m1, d2, m2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
        out.extend(q.iter().map(|&x| d1 * (x & 0xF) as f32 - m1));
        out.extend(q.iter().map(|&x| d2 * (x >> 4) as f32 - m2));
    }
}

fn q5_k(b: &[u8], out: &mut Vec<f32>) {
    let (d, min) = (half(b, 0), half(b, 2));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for step in 0..4 {
        let ql = &qs[step * 32..step * 32 + 32];
        let is = step * 2;
        let (sc1, m1) = scale_min_k4(is, scales);
        let (sc2, m2) = scale_min_k4(is + 1, scales);
        let (d1, m1, d2, m2) = (d * sc1 as f32, min * m1 as f32, d * sc2 as f32, min * m2 as f32);
        for l in 0..32 {
            let high = if qh[l] & u1 != 0 { 16 } else { 0 };
            out.push(d1 * ((ql[l] & 0xF) + high) as f32 - m1);
        }
        for l in 0..32 {
            let high = if qh[l] & u2 != 0 { 16 } else { 0 };
            out.push(d2 * ((ql[l] >> 4) + high) as f32 - m2);
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn q6_k(b: &[u8], out: &mut Vec<f32>) {
    let d = half(b, 208);
    for n in 0..2 {
        let ql = &b[n * 64..n * 64 + 64];
        let qh = &b[128 + n * 32..128 + n * 32 + 32];
        let sc = &b[192 + n * 8..192 + n * 8 + 8];
        let mut y = [0f32; 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[l] = d * sc[is] as i8 as f32 * q1 as f32;
            y[l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
            y[l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
            y[l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
        }
        out.extend_from_slice(&y);
    }
}

/// The IQ1/IQ2/IQ3 grid formats, as ggml's `dequantize_row_iq*`.
fn iq_grid(type_id: u32, b: &[u8], out: &mut Vec<f32>) {
    use super::iq_tables::*;
    let u16at = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let g8 = |v: u64, j: usize| ((v >> (8 * j)) & 0xFF) as u8;
    let g4 = |v: u32, j: usize| ((v >> (8 * j)) & 0xFF) as u8;
    let sgn = |s: u8, j: usize| if s & (1 << j) != 0 { -1f32 } else { 1f32 };
    match type_id {
        16 => {
            let d = half(b, 0);
            for ib in 0..8 {
                let a0 = u32::from_le_bytes(b[2 + 8 * ib..6 + 8 * ib].try_into().unwrap());
                let a1 = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                for l in 0..4 {
                    let g = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xFF) as usize];
                    let s = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    out.extend((0..8).map(|j| db * g8(g, j) as f32 * sgn(s, j)));
                }
            }
        }
        17 => {
            let d = half(b, 0);
            for ib in 0..8 {
                let sc = b[66 + ib];
                let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let q = u16at(2 + 2 * (4 * ib + l));
                    let g = IQ2XS_GRID[(q & 511) as usize];
                    let s = KSIGNS_IQ2XS[(q >> 9) as usize];
                    out.extend((0..8).map(|j| db[l / 2] * g8(g, j) as f32 * sgn(s, j)));
                }
            }
        }
        22 => {
            let d = half(b, 0);
            let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            for ib in 0..8 {
                let sc = scales[ib];
                let db = [d * (0.5 + (sc & 0xF) as f32) * 0.25, d * (0.5 + (sc >> 4) as f32) * 0.25];
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                    let g = IQ2S_GRID[idx];
                    let s = signs[4 * ib + l];
                    out.extend((0..8).map(|j| db[l / 2] * g8(g, j) as f32 * sgn(s, j)));
                }
            }
        }
        18 => {
            let d = half(b, 0);
            let (qs, ss) = (&b[2..66], &b[66..98]);
            for ib in 0..8 {
                let a = u32::from_le_bytes(ss[4 * ib..4 * ib + 4].try_into().unwrap());
                let db = d * (0.5 + (a >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let s = KSIGNS_IQ2XS[((a >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize];
                    let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize];
                    out.extend((0..4).map(|j| db * g4(g1, j) as f32 * sgn(s, j)));
                    out.extend((0..4).map(|j| db * g4(g2, j) as f32 * sgn(s, j + 4)));
                }
            }
        }
        21 => {
            let d = half(b, 0);
            let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for ib in 0..8 {
                let sc = scales[ib / 2];
                let db = d * (1 + 2 * (if ib % 2 == 0 { sc & 0xF } else { sc >> 4 }) as i32) as f32;
                let h = qh[ib] as usize;
                for l in 0..4 {
                    let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)];
                    let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)];
                    let s = signs[4 * ib + l];
                    out.extend((0..4).map(|j| db * g4(g1, j) as f32 * sgn(s, j)));
                    out.extend((0..4).map(|j| db * g4(g2, j) as f32 * sgn(s, j + 4)));
                }
            }
        }
        19 => {
            let d = half(b, 0);
            for ib in 0..8 {
                let qh = u16at(34 + 2 * ib);
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                for l in 0..4 {
                    let g = IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8)];
                    out.extend((0..8).map(|j| dl * (g8(g, j) as i8 as f32 + delta)));
                }
            }
        }
        29 => {
            let (qs, qh) = (&b[0..32], &b[32..48]);
            let sc = [u16at(48), u16at(50), u16at(52), u16at(54)];
            let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            for ib in 0..8 {
                let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32;
                let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                let (h0, h1) = (qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
                let q = &qs[4 * ib..4 * ib + 4];
                let idx = [q[0] as usize | ((h0 << 8) & 0x700), q[1] as usize | ((h0 << 4) & 0x700), q[2] as usize | ((h1 << 8) & 0x700), q[3] as usize | ((h1 << 4) & 0x700)];
                let dl = |m: usize| if m != 0 { -0.125f32 } else { 0.125 };
                let delta = [dl(h0 & 8), dl(h0 & 0x80), dl(h1 & 8), dl(h1 & 0x80)];
                for l in 0..4 {
                    let g = IQ1S_GRID[idx[l]];
                    let s = if l < 2 { dl1 } else { dl2 };
                    out.extend((0..8).map(|j| s * (g8(g, j) as i8 as f32 + delta[l])));
                }
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_grid_holds_every_decoded_value() {
        // A Q4_K block with arbitrary scale bytes and quants: every value of the first
        // sub-block must be one of its levels.
        let mut b = vec![0u8; 144];
        b[0..2].copy_from_slice(&0x2E66u16.to_le_bytes()); // d ≈ 0.1
        b[2..4].copy_from_slice(&0x2A66u16.to_le_bytes()); // dmin ≈ 0.05
        for (i, v) in b[4..].iter_mut().enumerate() {
            *v = (i * 37 % 251) as u8;
        }
        let mut out = Vec::new();
        decode(12, &b, &mut out);
        let (sub, levels) = first_grid(12, &b).unwrap();
        assert_eq!((sub, levels.len()), (32, 16));
        for v in &out[..sub] {
            assert!(levels.iter().any(|l| (l - v).abs() < 1e-6), "{v} not in {levels:?}");
        }
        // Q6_K: 16 per sub-block, 64 levels.
        let mut b = vec![0u8; 210];
        for (i, v) in b.iter_mut().enumerate() {
            *v = (i * 53 % 241) as u8;
        }
        b[208..210].copy_from_slice(&0x2E66u16.to_le_bytes());
        let mut out = Vec::new();
        decode(14, &b, &mut out);
        let (sub, levels) = first_grid(14, &b).unwrap();
        assert_eq!((sub, levels.len()), (16, 64));
        for v in &out[..sub] {
            assert!(levels.iter().any(|l| (l - v).abs() < 1e-5), "{v} not in grid");
        }
    }

    #[test]
    fn q8_0_and_q4_0() {
        // d = 0.5 (f16 0x3800), values 0..32
        let mut block = vec![0x00, 0x38];
        block.extend((0..32).map(|i| i as u8));
        let mut out = Vec::new();
        decode(8, &block, &mut out);
        assert_eq!(out[3], 1.5);
        assert_eq!(out.len(), 32);

        let mut block = vec![0x00, 0x3C]; // d = 1
        block.extend(std::iter::repeat_n(0x9A, 16)); // low nibble 10, high 9
        out.clear();
        decode(2, &block, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[16], 1.0);
    }

    #[test]
    fn nvfp4_q1_0_and_q2_0() {
        // NVFP4 (40): 4 UE4M3 scales + 32 packed bytes -> 64 weights.
        // Scale 0x38 => exp=7, man=0 => raw=1.0, d_half=0.5; 0x00 => 0.0; 0x7F => 0.0; 0x40 => raw=2.0, d_half=1.0
        let mut nv = vec![0u8; 36];
        nv[0] = 0x38; // sub-block 0: scale 1.0
        nv[1] = 0x00; // sub-block 1: zero scale
        nv[2] = 0x7F; // sub-block 2: NaN sentinel -> 0.0 per ggml_ue4m3_to_fp32
        nv[3] = 0x40; // sub-block 3: scale 2.0
        // Sub-block 0 bytes [4..12]: byte 0 = 0x92 => lo=2 (kval=2 -> 1.0), hi=9 (kval=-1 -> -0.5)
        nv[4] = 0x92;
        // Sub-block 3 bytes [28..36]: byte 0 = 0xF7 => lo=7 (kval=12 -> 12.0), hi=15 (kval=-12 -> -12.0)
        nv[28] = 0xF7;
        let mut out = Vec::new();
        decode(40, &nv, &mut out);
        assert_eq!(out.len(), 64);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[8], -0.5);
        assert!(out[16..48].iter().all(|&v| v == 0.0));
        assert_eq!(out[48], 12.0);
        assert_eq!(out[56], -12.0);

        // Q1_0 (41): f16 scale 0.5 (0x3800) + 16 bit bytes -> 128 weights.
        let mut q1 = vec![0u8; 18];
        q1[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        q1[2] = 0b1010_0101; // bits 0,2,5,7 set -> +0.5, others -0.5
        out.clear();
        decode(41, &q1, &mut out);
        assert_eq!(out.len(), 128);
        assert_eq!(&out[..8], &[0.5, -0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5]);
        let (sub, grid) = first_grid(41, &q1).unwrap();
        assert_eq!((sub, grid), (128, vec![-0.5, 0.5]));

        // Q2_0 (42): f16 scale 2.0 (0x4000) + 16 2-bit bytes -> 64 weights.
        let mut q2 = vec![0u8; 18];
        q2[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        q2[2] = 0b11_10_01_00; // q = [0, 1, 2, 3] => [-2.0, 0.0, 2.0, 4.0]
        out.clear();
        decode(42, &q2, &mut out);
        assert_eq!(out.len(), 64);
        assert_eq!(&out[..4], &[-2.0, 0.0, 2.0, 4.0]);
        let (sub, grid) = first_grid(42, &q2).unwrap();
        assert_eq!((sub, grid), (64, vec![-2.0, 0.0, 2.0, 4.0]));
    }
}
