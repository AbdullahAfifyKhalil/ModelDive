//! Clean-room QuIP# 2-bit lattice quantiser (E8P codebook, Hadamard incoherence processing,
//! block LDLQ error feedback, and coordinate-descent refinement).
//!
//! Implemented directly from the published algorithms:
//! - A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa,
//!   *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*,
//!   ICML 2024 (arXiv:2402.04396).
//! - J. H. Conway and N. J. A. Sloane,
//!   *Fast Quantizing and Decoding Algorithms for Lattice Quantizers and Codes*,
//!   IEEE Trans. Information Theory, 28(2):227–232, 1982.

use std::sync::OnceLock;

use modeldive_core::quip::{e8p, had_u};
use modeldive_core::{Error, Result};

/// Precomputed per-basis-row norms and parity flags for exact Conway–Sloane E8P nearest-neighbour
/// search over the 256 unsigned basis vectors of [`modeldive_core::quip::E8p`].
struct SearchTable {
    basis: Vec<[f32; 8]>,
    half_norm_sq: Vec<f32>,
    base_odd: Vec<bool>,
}

fn search_table() -> &'static SearchTable {
    static TABLE: OnceLock<SearchTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let cb = e8p();
        let half_norm_sq = cb
            .abs_grid
            .iter()
            .map(|r| 0.5 * r.iter().map(|&x| x * x).sum::<f32>())
            .collect();
        let base_odd = cb
            .abs_grid
            .iter()
            .map(|r| {
                // Every coordinate is an odd half-integer, so sum(r) is always an integer.
                let s = r.iter().sum::<f32>().round() as i32;
                s.rem_euclid(2) == 1
            })
            .collect();
        SearchTable { basis: cb.abs_grid.clone(), half_norm_sq, base_odd }
    })
}

/// Exact nearest codeword in one $\hat{D}_8$ coset (parity 0 → shift $+\tfrac{1}{4}$,
/// parity 1 → shift $-\tfrac{1}{4}$) via Conway & Sloane (1982) parity-flip search.
///
/// For any fixed positive basis row $a$ and target $y = x - \delta$, the unconstrained optimal
/// sign pattern is $s_i = \operatorname{sign}(y_i)$. If $\sum s_i a_i$ has odd parity, flipping
/// the single coordinate $k = \arg\min_i (a_i |y_i|)$ restores even parity with minimum loss.
fn nearest_in_coset(x: &[f32; 8], parity: u32) -> ([f32; 8], u16, f32) {
    let tab = search_table();
    let shift = if parity == 1 { -0.25f32 } else { 0.25f32 };
    let y = x.map(|v| v - shift);
    let ay = y.map(f32::abs);
    let base_neg = y.map(|v| v < 0.0);
    let neg_odd = base_neg.iter().filter(|&&b| b).count() % 2 == 1;

    let mut best_score = f32::NEG_INFINITY;
    let mut best_abs = 0usize;
    let mut best_flip: Option<usize> = None;

    for idx in 0..tab.basis.len() {
        let a = &tab.basis[idx];
        let mut dot = 0f32;
        for i in 0..8 {
            dot += a[i] * ay[i];
        }
        let need_flip = tab.base_odd[idx] ^ neg_odd;
        let (score, flip) = if !need_flip {
            (dot - tab.half_norm_sq[idx], None)
        } else {
            let mut min_k = 0usize;
            let mut min_loss = a[0] * ay[0];
            for i in 1..8 {
                let loss = a[i] * ay[i];
                if loss < min_loss {
                    min_loss = loss;
                    min_k = i;
                }
            }
            (dot - 2.0 * min_loss - tab.half_norm_sq[idx], Some(min_k))
        };
        if score > best_score {
            best_score = score;
            best_abs = idx;
            best_flip = flip;
        }
    }

    let mut neg = base_neg;
    if let Some(k) = best_flip {
        neg[k] = !neg[k];
    }
    let a = &tab.basis[best_abs];
    let mut vals = [0f32; 8];
    let mut err_sq = 0f32;
    for i in 0..8 {
        let v = (if neg[i] { -a[i] } else { a[i] }) + shift;
        vals[i] = v;
        let d = x[i] - v;
        err_sq += d * d;
    }

    // Encode signs in slot order [0, 2, 4, 6, 1, 3, 5, 7], compensating for slot 7's base flip
    // and XORing bit 0 with `parity` so popcount(raw_signs) & 1 == parity.
    const SLOT_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut eff_signs = 0u32;
    for (slot, &coord) in SLOT_ORDER.iter().enumerate() {
        let mut bit = neg[coord];
        if slot == 7 {
            bit ^= tab.base_odd[best_abs];
        }
        if bit {
            eff_signs |= 1u32 << slot;
        }
    }
    let raw_signs = eff_signs ^ parity;
    let code = ((best_abs as u16) << 8) | (raw_signs as u16);
    (vals, code, err_sq)
}

/// Find the exact Euclidean nearest codeword in the 65,536-point E8P codebook for an 8-vector.
pub fn quantize8(x: &[f32; 8]) -> ([f32; 8], u16) {
    let (v0, c0, e0) = nearest_in_coset(x, 0);
    let (v1, c1, e1) = nearest_in_coset(x, 1);
    if e1 < e0 { (v1, c1) } else { (v0, c0) }
}

/// Quantise an 8×m slab column-by-column in parallel, writing reconstructed values and 16-bit codes.
fn quantize_slab(slab: &[f32], m: usize, out_vals: &mut [f32], out_codes: &mut [u16]) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let per_thread = m.div_ceil(threads).max(1);
    let mut results = vec![([0f32; 8], 0u16); m];
    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in results.chunks_mut(per_thread).enumerate() {
            scope.spawn(move || {
                for (local, slot) in chunk.iter_mut().enumerate() {
                    let col = chunk_idx * per_thread + local;
                    let vec8 = std::array::from_fn(|r| slab[r * m + col]);
                    *slot = quantize8(&vec8);
                }
            });
        }
    });
    for (col, (v, code)) in results.into_iter().enumerate() {
        for r in 0..8 {
            out_vals[r * m + col] = v[r];
        }
        out_codes[col] = code;
    }
}

fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Invert a small $8 \times 8$ block via Gauss–Jordan elimination with partial pivoting.
fn invert_8x8(src: &[f64; 64]) -> [f64; 64] {
    let mut aug = [[0f64; 16]; 8];
    for r in 0..8 {
        aug[r][..8].copy_from_slice(&src[r * 8..(r + 1) * 8]);
        aug[r][8 + r] = 1.0;
    }
    for col in 0..8 {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..8 {
            let v = aug[r][col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        aug.swap(col, pivot);
        let inv_diag = 1.0 / aug[col][col];
        for k in 0..16 {
            aug[col][k] *= inv_diag;
        }
        for r in 0..8 {
            if r != col {
                let factor = aug[r][col];
                for k in 0..16 {
                    aug[r][k] -= factor * aug[col][k];
                }
            }
        }
    }
    let mut inv = [0f64; 64];
    for r in 0..8 {
        inv[r * 8..(r + 1) * 8].copy_from_slice(&aug[r][8..16]);
    }
    inv
}

/// Deterministic $\pm 1$ Rademacher sign vector generated via SplitMix64.
pub fn signs(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            if (z ^ (z >> 31)) & 1 == 1 { 1.0 } else { -1.0 }
        })
        .collect()
}

/// Output of QuIP# quantisation for one linear layer.
pub struct QuipOut {
    /// Unpacked 16-bit E8P codes, shape `[m, n / 8]`.
    pub idx: Vec<u16>,
    /// Input incoherence signs rounded to f16.
    pub su: Vec<f32>,
    /// Output incoherence signs fused with RMS and codebook scale, rounded to f16.
    pub sv: Vec<f32>,
}

/// Quantise a linear weight matrix `w` (`[m = out, n = in]`) using QuIP# with the 2-bit E8P
/// lattice codebook, Hadamard incoherence processing, 8-column block LDLQ error feedback,
/// and `tune_iters` passes of block coordinate descent.
#[allow(clippy::too_many_arguments)]
pub fn quantize(
    w: &[f32],
    m: usize,
    n: usize,
    h: Option<&[f32]>,
    su: &[f32],
    sv: &[f32],
    tune_iters: usize,
    sigma_reg: f32,
) -> Result<QuipOut> {
    if !n.is_multiple_of(128)
        || !m.is_multiple_of(16)
        || !modeldive_core::quip::has_hadamard(n)
        || !modeldive_core::quip::has_hadamard(m)
    {
        return Err(Error::new(format!(
            "QuIP#: {m}×{n} is not supported (inputs must be a multiple of 128, outputs of 16, and both valid Hadamard orders)"
        )));
    }
    let to_f16 = |x: f32| super::f16::f16_value(super::f16::f16_bits(x));
    let rms_w = (w.iter().map(|&v| v * v).sum::<f32>() / w.len() as f32).sqrt().max(1e-12);

    // 1. Regularise Hessian H ← H / mean(diag(H)) + σ_reg I, then conjugate by RHT(SU).
    let mut h_reg = match h {
        Some(mat) => mat.to_vec(),
        None => {
            let mut eye = vec![0f32; n * n];
            for i in 0..n {
                eye[i * n + i] = 1.0;
            }
            eye
        }
    };
    let mean_diag = (0..n).map(|i| h_reg[i * n + i]).sum::<f32>() / n as f32;
    let inv_diag = 1.0 / mean_diag.max(1e-12);
    for v in &mut h_reg {
        *v *= inv_diag;
    }
    for i in 0..n {
        h_reg[i * n + i] += sigma_reg;
    }

    for row in h_reg.chunks_mut(n) {
        for (v, &s) in row.iter_mut().zip(su) {
            *v *= s;
        }
    }
    had_u(&mut h_reg, n, true);
    let mut h_rot = transpose(&h_reg, n, n);
    for row in h_rot.chunks_mut(n) {
        for (v, &s) in row.iter_mut().zip(su) {
            *v *= s;
        }
    }
    had_u(&mut h_rot, n, true);
    drop(h_reg);

    // 2. Incoherence-process normalised weights: W_R = H_m^T diag(SV) (W / rms_w) diag(SU) H_n.
    let mut wt: Vec<f32> = transpose(w, m, n).into_iter().map(|v| v / rms_w).collect();
    for col in wt.chunks_mut(m) {
        for (v, &s) in col.iter_mut().zip(sv) {
            *v *= s;
        }
    }
    had_u(&mut wt, m, true);
    let mut w_rot = transpose(&wt, n, m);
    for row in w_rot.chunks_mut(n) {
        for (v, &s) in row.iter_mut().zip(su) {
            *v *= s;
        }
    }
    had_u(&mut w_rot, n, true);

    // 3. Block-LDL factorisation of H_R with 8×8 diagonal blocks: L = C · blkdiag(C_bb)^(-1).
    let mut chol: Vec<f64> = h_rot.iter().map(|&v| v as f64).collect();
    if !super::hfquant::cholesky_lower(&mut chol, n) {
        return Err(Error::new("QuIP#: regularised Hessian is not positive definite"));
    }
    for r in 0..n {
        for c in (r + 1)..n {
            chol[r * n + c] = 0.0;
        }
    }
    let num_blocks = n / 8;
    let mut l_mat = vec![0f32; n * n];
    for b in 0..num_blocks {
        let mut diag_blk = [0f64; 64];
        for i in 0..8 {
            for j in 0..8 {
                diag_blk[i * 8 + j] = chol[(b * 8 + i) * n + (b * 8 + j)];
            }
        }
        let inv_blk = invert_8x8(&diag_blk);
        for r in (b * 8)..n {
            for j in 0..8 {
                let mut sum = 0f64;
                for k in 0..8 {
                    sum += chol[r * n + b * 8 + k] * inv_blk[k * 8 + j];
                }
                l_mat[r * n + b * 8 + j] = sum as f32;
            }
        }
    }
    drop(chol);

    // 4. Scale W_R to match the E8P codebook's optimal Gaussian standard deviation (Tseng et al. 2024).
    const OPT_E8P_SCALE: f32 = 1.03;
    let w_scale = (w_rot.iter().map(|&v| v * v).sum::<f32>() / w_rot.len() as f32).sqrt().max(1e-12)
        / OPT_E8P_SCALE;
    let wr_t: Vec<f32> = transpose(&w_rot, m, n).into_iter().map(|v| v / w_scale).collect();
    drop(w_rot);

    // 5. Buffered block-LDLQ quantisation (16 blocks = 128 input columns per buffer slab).
    let mut q_hat = vec![0f32; n * m];
    let mut idx_t = vec![0u16; num_blocks * m];
    let mut feedback = vec![0f32; n * m];
    const BUF_BLOCKS: usize = 16;
    let mut rem_blocks = num_blocks;
    while rem_blocks > 0 {
        let slab_start = 8 * (rem_blocks - BUF_BLOCKS);
        let slab_end = slab_start + 8 * BUF_BLOCKS;
        for b in (0..BUF_BLOCKS).rev() {
            let row0 = slab_start + 8 * b;
            let tail_rows = slab_end - (row0 + 8);
            let mut target = vec![0f32; 8 * m];
            if tail_rows > 0 {
                let mut l_sub = vec![0f32; tail_rows * 8];
                for t in 0..tail_rows {
                    l_sub[t * 8..(t + 1) * 8]
                        .copy_from_slice(&l_mat[(row0 + 8 + t) * n + row0..(row0 + 8 + t) * n + row0 + 8]);
                }
                let err_tail: Vec<f32> = wr_t[(row0 + 8) * m..slab_end * m]
                    .iter()
                    .zip(&q_hat[(row0 + 8) * m..slab_end * m])
                    .map(|(&a, &b)| a - b)
                    .collect();
                let mut intra = vec![0f32; 8 * m];
                modeldive_analysis::linalg::sgemm(true, false, 8, m, tail_rows, 1.0, &l_sub, &err_tail, 0.0, &mut intra);
                for j in 0..8 * m {
                    target[j] = wr_t[row0 * m + j] + intra[j] + feedback[row0 * m + j];
                }
            } else {
                for j in 0..8 * m {
                    target[j] = wr_t[row0 * m + j] + feedback[row0 * m + j];
                }
            }
            quantize_slab(&target, m, &mut q_hat[row0 * m..(row0 + 8) * m], &mut idx_t[(row0 / 8) * m..(row0 / 8 + 1) * m]);
        }
        // Propagate the completed 128-column slab's residual to all earlier columns.
        let slab_err: Vec<f32> = wr_t[slab_start * m..slab_end * m]
            .iter()
            .zip(&q_hat[slab_start * m..slab_end * m])
            .map(|(&a, &b)| a - b)
            .collect();
        modeldive_analysis::linalg::sgemm(
            true,
            false,
            n,
            m,
            128,
            1.0,
            &l_mat[slab_start * n..slab_end * n],
            &slab_err,
            1.0,
            &mut feedback,
        );
        rem_blocks -= BUF_BLOCKS;
    }
    drop(feedback);
    drop(l_mat);

    // 6. Block coordinate-descent refinement minimising tr((Q - W_R) H_R (Q - W_R)^T).
    for _ in 0..tune_iters {
        modeldive_core::stop::check()?;
        let mut residual: Vec<f32> = wr_t.iter().zip(&q_hat).map(|(&a, &b)| a - b).collect();
        for blk in (0..num_blocks).rev() {
            let row0 = blk * 8;
            let mut h_bb = [0f64; 64];
            for i in 0..8 {
                for j in 0..8 {
                    h_bb[i * 8 + j] = h_rot[(row0 + j) * n + (row0 + i)] as f64;
                }
            }
            let h_bb_inv: Vec<f32> = invert_8x8(&h_bb).iter().map(|&v| v as f32).collect();
            let mut h_b_all = vec![0f32; 8 * n];
            for i in 0..8 {
                for c in 0..n {
                    h_b_all[i * n + c] = h_rot[c * n + (row0 + i)];
                }
            }
            let mut proj = vec![0f32; 8 * n];
            modeldive_analysis::linalg::sgemm(false, false, 8, n, 8, 1.0, &h_bb_inv, &h_b_all, 0.0, &mut proj);
            let mut step = vec![0f32; 8 * m];
            modeldive_analysis::linalg::sgemm(false, false, 8, m, n, 1.0, &proj, &residual, 0.0, &mut step);
            for j in 0..8 * m {
                step[j] += q_hat[row0 * m + j];
                residual[row0 * m + j] += q_hat[row0 * m + j];
            }
            quantize_slab(&step, m, &mut q_hat[row0 * m..(row0 + 8) * m], &mut idx_t[blk * m..(blk + 1) * m]);
            for j in 0..8 * m {
                residual[row0 * m + j] -= q_hat[row0 * m + j];
            }
        }
    }

    // Transpose codes [n/8, m] → [m, n/8] and fuse scales into f16 SV.
    let mut idx = vec![0u16; m * num_blocks];
    for b in 0..num_blocks {
        for r in 0..m {
            idx[r * num_blocks + b] = idx_t[b * m + r];
        }
    }
    let su_out: Vec<f32> = su.iter().map(|&s| to_f16(s)).collect();
    let sv_out: Vec<f32> = sv.iter().map(|&s| to_f16(to_f16(s * w_scale) * rms_w)).collect();
    Ok(QuipOut { idx, su: su_out, sv: sv_out })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize8_matches_exact_brute_force_over_all_65536_codewords() {
        let cb = e8p();
        let all: Vec<[f32; 8]> = (0..=u16::MAX).map(|c| cb.decode(c)).collect();
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 33) as f32) / (1u32 << 31) as f32) * 4.0 - 2.0
        };
        for _ in 0..64 {
            let x = std::array::from_fn(|_| next_f32());
            let (vals, code) = quantize8(&x);
            let decoded = cb.decode(code);
            for i in 0..8 {
                assert!((vals[i] - decoded[i]).abs() < 1e-6, "decode mismatch: {vals:?} vs {decoded:?}");
            }
            let q_err: f32 = x.iter().zip(&vals).map(|(a, b)| (a - b) * (a - b)).sum();
            let min_err = all
                .iter()
                .map(|c| x.iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum::<f32>())
                .fold(f32::INFINITY, f32::min);
            assert!(
                (q_err - min_err).abs() < 1e-4,
                "quantize8 not globally optimal: {q_err} vs {min_err} on {x:?}"
            );
        }
    }

    #[test]
    fn quantize_dequantize_round_trip_mse() {
        // Test both power-of-2 (64×128) and non-power-of-2 Paley order (48×384 = 12*4 × 12*32).
        for (m, n) in [(64usize, 128usize), (48, 384)] {
            let mut s = 42u64;
            let w: Vec<f32> = (0..m * n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5) * 0.2
                })
                .collect();
            let su = signs(n, 7);
            let sv = signs(m, 13);
            let out = quantize(&w, m, n, None, &su, &sv, 2, 0.01).expect("quantize");
            let rec = modeldive_core::quip::dequantize(&out.idx, &out.su, &out.sv, m, n);
            let num: f64 = w.iter().zip(&rec).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = w.iter().map(|&a| (a as f64).powi(2)).sum();
            let rel_rmse = (num / den).sqrt();
            assert!(rel_rmse < 0.42, "{m}×{n} relative RMSE too high: {rel_rmse}");
        }
    }
}
