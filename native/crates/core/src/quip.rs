//! Clean-room QuIP# primitives shared by the reader and quantiser:
//! - Orthogonal Hadamard transform $H_{K \cdot 2^k} = H_K \otimes H_{2^k} / \sqrt{K \cdot 2^k}$
//!   combining Sylvester (1867) butterfly stages with algebraic base matrices from
//!   [`hadamard_tables`](self::tables) (Paley 1933; Williamson 1944; Cooper–Wallis 1972).
//! - The 2-bit shifted $E_8$ lattice codebook ($\hat{D}_8 \pm \tfrac{1}{4}$, 65,536 entries)
//!   following Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and
//!   Lattice Codebooks* (ICML 2024, arXiv:2402.04396) and Conway & Sloane (1982).

use std::sync::OnceLock;

#[path = "hadamard_tables.rs"]
mod tables;

/// Look up the algebraic base order $K$ and its $K \times K$ Hadamard matrix for width `n`.
/// Returns `Some((1, None))` when `n` is a power of two, `Some((K, Some(H_K)))` when
/// `n = K * 2^k` for a supported base order $K$, or `None` otherwise.
pub fn had_k(n: usize) -> Option<(usize, Option<&'static [f32]>)> {
    if n == 0 {
        return None;
    }
    if n.is_power_of_two() {
        return Some((1, None));
    }
    static CACHE: OnceLock<Vec<(usize, Vec<f32>)>> = OnceLock::new();
    let all = CACHE.get_or_init(|| {
        tables::ORDERS
            .iter()
            .filter_map(|&k| tables::build(k).map(|m| (k, m)))
            .collect()
    });
    for (k, mat) in all {
        if n.is_multiple_of(*k) && (n / k).is_power_of_two() {
            return Some((*k, Some(mat.as_slice())));
        }
    }
    None
}

/// Returns `true` when this module can construct an exact Hadamard matrix of order `n`.
pub fn has_hadamard(n: usize) -> bool {
    n > 0 && had_k(n).is_some()
}

/// Maximum weight matrix elements allowed in QuIP# dequantization (512M elements = 2 GiB f32).
const MAX_QUIP_ELEMS: usize = 1 << 29;

/// Apply the normalised orthogonal Hadamard transform $H_n / \sqrt{n}$ (or its transpose
/// $H_n^T / \sqrt{n}$ when `transpose` is `true`) in place to every row of length `n` in `x`.
/// Does nothing if `n` is not a supported Hadamard order or `x` has fewer than `n` elements.
pub fn had_u(x: &mut [f32], n: usize, transpose: bool) {
    let Some((k, base)) = had_k(n) else {
        return;
    };
    if x.len() < n {
        return;
    }
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    let rows = x.len() / n;
    let transform_row = |row: &mut [f32]| {
        let mut scratch = vec![0f32; n];
        // Stage 1: Sylvester fast Walsh–Hadamard butterflies over the 2^p factor (p = log2(n / K)).
        let mut stride = 1usize;
        let blocks = n / k;
        while stride < blocks {
            let pair = stride * 2;
            let groups = n / pair;
            for g in 0..groups {
                let base_idx = g * pair;
                for offset in 0..stride {
                    let a = row[base_idx + offset];
                    let b = row[base_idx + stride + offset];
                    scratch[base_idx + offset] = a + b;
                    scratch[base_idx + stride + offset] = a - b;
                }
            }
            row.copy_from_slice(&scratch);
            stride = pair;
        }
        // Stage 2: Multiply the K blocks of width (n / K) by H_K (or H_K^T).
        if let Some(h) = base {
            for r in 0..k {
                for col in 0..blocks {
                    let mut acc = 0f32;
                    for c in 0..k {
                        let entry = if transpose { h[c * k + r] } else { h[r * k + c] };
                        acc += entry * row[c * blocks + col];
                    }
                    scratch[r * blocks + col] = acc;
                }
            }
            row.copy_from_slice(&scratch);
        }
        for v in row.iter_mut() {
            *v *= inv_sqrt_n;
        }
    };
    std::thread::scope(|scope| {
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(rows.max(1));
        let per_thread = rows.div_ceil(threads.max(1)).max(1);
        let chunk_len = per_thread.saturating_mul(n).max(n);
        for chunk in x[..rows * n].chunks_mut(chunk_len) {
            scope.spawn(move || {
                for row in chunk.chunks_exact_mut(n) {
                    transform_row(row);
                }
            });
        }
    });
}

/// 2-bit shifted $E_8$ lattice codebook ($\hat{D}_8 \pm \tfrac{1}{4}$, $2^{16}$ entries).
///
/// Each 16-bit code pairs an 8-bit unsigned half-integer basis index (`0..256`) with an 8-bit
/// sign/coset field whose bit-parity selects the $+\tfrac{1}{4}$ or $-\tfrac{1}{4}$ shift.
pub struct E8p {
    /// 256 positive half-integer 8-vectors: all 227 unique patterns of squared norm $\le 10$
    /// plus 29 lexicographic patterns from the next shell (squared norm $12$).
    pub abs_grid: Vec<[f32; 8]>,
    /// Compact 32-bit nibble encoding of each basis row (4-bit values `2*v + 8` permuted as
    /// `[0, 2, 4, 6, 1, 3, 5, 7]`, with slot 7 sign-adjusted so every base row has even sum).
    pub packed: Vec<u32>,
}

/// Enumerate all positive odd-integer 8-tuples with coordinates $\le \text{max\_val}$ and squared
/// norm $\le \text{max\_sq}$ (when `exact` is false) or equal to `max_sq` (when `exact` is true),
/// in lexicographic order.
fn enum_odd_tuples(
    pos: usize,
    rem_sq: i32,
    max_val: i32,
    exact: bool,
    cur: &mut [i32; 8],
    out: &mut Vec<[i32; 8]>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    if pos == 8 {
        if !exact || rem_sq == 0 {
            out.push(*cur);
        }
        return;
    }
    let min_rest = (7 - pos) as i32; // Each remaining coordinate contributes at least 1^2 = 1.
    let mut val = 1i32;
    while val <= max_val && val * val + min_rest <= rem_sq {
        cur[pos] = val;
        enum_odd_tuples(pos + 1, rem_sq - val * val, max_val, exact, cur, out, limit);
        if out.len() >= limit {
            return;
        }
        val += 2;
    }
}

/// Lazily constructed global E8P codebook (256 basis rows → 65,536 unique 8-vectors).
pub fn e8p() -> &'static E8p {
    static CODEBOOK: OnceLock<E8p> = OnceLock::new();
    CODEBOOK.get_or_init(|| {
        // Coordinates are doubled odd integers (representing v = u / 2).
        // Shell ≤ 10 has ∑ u_i^2 ≤ 40 (exact count: 227 tuples, max odd coord = 5).
        let mut basis = Vec::with_capacity(256);
        let mut cur = [1i32; 8];
        enum_odd_tuples(0, 40, 5, false, &mut cur, &mut basis, 256);
        debug_assert_eq!(basis.len(), 227);
        // Pad to 256 with the first 29 lexicographic tuples from the next shell (∑ u_i^2 = 48,
        // squared norm 12, restricted to {1, 3}^8 — five 3s and three 1s).
        enum_odd_tuples(0, 48, 3, true, &mut cur, &mut basis, 256);
        debug_assert_eq!(basis.len(), 256);

        let abs_grid: Vec<[f32; 8]> = basis.iter().map(|r| r.map(|x| x as f32 * 0.5)).collect();
        const SLOT_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let packed = basis
            .iter()
            .map(|r| {
                let mut reordered = SLOT_ORDER.map(|i| r[i]);
                let half_sum: i32 = reordered.iter().sum::<i32>() / 2;
                if half_sum.rem_euclid(2) == 1 {
                    reordered[7] = -reordered[7];
                }
                reordered
                    .iter()
                    .enumerate()
                    .fold(0u32, |word, (slot, &u)| word | (((u + 8) as u32 & 0xF) << (4 * slot)))
            })
            .collect();
        E8p { abs_grid, packed }
    })
}

impl E8p {
    /// Decode one 16-bit codebook index into its 8-dimensional shifted $E_8$ lattice point.
    pub fn decode(&self, code: u16) -> [f32; 8] {
        // Inverse of SLOT_ORDER = [0, 2, 4, 6, 1, 3, 5, 7].
        const INV_SLOT: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
        let raw_signs = (code & 0xFF) as u32;
        let abs_idx = (code >> 8) as usize;
        let parity = raw_signs.count_ones() & 1;
        let eff_signs = raw_signs ^ parity;
        let word = self.packed[abs_idx];
        let shift = if parity == 1 { -0.25 } else { 0.25 };
        let mut out = [0f32; 8];
        for i in 0..8 {
            let slot = INV_SLOT[i];
            let mut val = (((word >> (4 * slot)) & 0xF) as f32 - 8.0) * 0.5;
            if (eff_signs >> slot) & 1 == 1 {
                val = -val;
            }
            out[i] = val + shift;
        }
        out
    }
}

/// Unpack tiled 64-bit code words (`[m/16, n8/8, 8, 4]` → `[m, n8]` 16-bit codes).
/// Each 64-bit word holds a 2×2 tile of four 16-bit codes: 4 basis bytes in the low 32 bits
/// and 4 bit-interleaved sign bytes in the high 32 bits.
pub fn unpack_idxs(packed: &[u64], m: usize, n8: usize) -> Vec<u16> {
    if m == 0 || n8 == 0 || !m.is_multiple_of(16) || !n8.is_multiple_of(8) {
        return Vec::new();
    }
    let Some(total) = m.checked_mul(n8) else {
        return Vec::new();
    };
    if total > MAX_QUIP_ELEMS || packed.len() < total / 4 {
        return Vec::new();
    }
    let mut out = vec![0u16; total];
    let tiles_n = n8 / 8;
    for tr in 0..m / 2 {
        for tc in 0..n8 / 2 {
            let idx = ((tr / 8) * tiles_n + (tc / 4)) * 32 + (tr % 8) * 4 + (tc % 4);
            let word = packed.get(idx).copied().unwrap_or(0);
            let basis_bytes = (word & 0xFFFF_FFFF) as u32;
            let sign_bits = (word >> 32) as u32;
            for sub in 0..4 {
                let (dr, dc) = (sub & 1, sub >> 1);
                let basis = (basis_bytes >> (8 * sub)) & 0xFF;
                let mut sg = 0u32;
                for bit in 0..8 {
                    sg |= ((sign_bits >> (4 * bit + sub)) & 1) << bit;
                }
                out[(2 * tr + dr) * n8 + (2 * tc + dc)] = ((basis << 8) | sg) as u16;
            }
        }
    }
    out
}

/// Pack `[m, n8]` 16-bit codes into tiled 64-bit words (inverse of [`unpack_idxs`]).
pub fn pack_idxs(idx: &[u16], m: usize, n8: usize) -> Vec<u64> {
    if m == 0 || n8 == 0 || !m.is_multiple_of(16) || !n8.is_multiple_of(8) {
        return Vec::new();
    }
    let Some(total) = m.checked_mul(n8) else {
        return Vec::new();
    };
    if total > MAX_QUIP_ELEMS || idx.len() < total {
        return Vec::new();
    }
    let mut out = vec![0u64; total / 4];
    let tiles_n = n8 / 8;
    for tr in 0..m / 2 {
        for tc in 0..n8 / 2 {
            let mut basis_bytes = 0u64;
            let mut sign_bits = 0u64;
            for sub in 0..4 {
                let (dr, dc) = (sub & 1, sub >> 1);
                let code = idx[(2 * tr + dr) * n8 + (2 * tc + dc)] as u64;
                basis_bytes |= (code >> 8) << (8 * sub);
                for bit in 0..8 {
                    sign_bits |= ((code >> bit) & 1) << (4 * bit + sub);
                }
            }
            out[((tr / 8) * tiles_n + (tc / 4)) * 32 + (tr % 8) * 4 + (tc % 4)] =
                (sign_bits << 32) | basis_bytes;
        }
    }
    out
}

/// Reconstruct an `m × n` weight matrix from E8P codes and incoherence sign/scale vectors:
/// $\hat{W} = \operatorname{diag}(S_V) \, H_m \, \hat{W}_R \, H_n^T \, \operatorname{diag}(S_U)$.
pub fn dequantize(idx: &[u16], su: &[f32], sv: &[f32], m: usize, n: usize) -> Vec<f32> {
    if m == 0 || n == 0 || !n.is_multiple_of(8) || !has_hadamard(m) || !has_hadamard(n) {
        return Vec::new();
    }
    let Some(total) = m.checked_mul(n) else {
        return Vec::new();
    };
    if total > MAX_QUIP_ELEMS || idx.len() < total / 8 || su.len() < n || sv.len() < m {
        return Vec::new();
    }
    let cb = e8p();
    let mut w = vec![0f32; total];
    for (block, &code) in idx.iter().take(total / 8).enumerate() {
        w[block * 8..block * 8 + 8].copy_from_slice(&cb.decode(code));
    }
    // Right Hadamard transform & column signs SU.
    had_u(&mut w, n, false);
    for row in w.chunks_exact_mut(n) {
        for (v, &s) in row.iter_mut().zip(su) {
            *v *= s;
        }
    }
    // Left Hadamard transform & row scales SV via transpose.
    let mut wt = vec![0f32; total];
    for r in 0..m {
        for c in 0..n {
            wt[c * m + r] = w[r * n + c];
        }
    }
    had_u(&mut wt, m, false);
    for col in wt.chunks_exact_mut(m) {
        for (v, &s) in col.iter_mut().zip(sv) {
            *v *= s;
        }
    }
    for r in 0..m {
        for c in 0..n {
            w[r * n + c] = wt[c * m + r];
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn algebraic_hadamard_orders_are_orthogonal() {
        // Verify exact orthogonality H H^T = K I_K and ±1 entries for all 12 algebraic base orders.
        for &k in tables::ORDERS {
            let mat = tables::build(k).expect("supported base order");
            assert_eq!(mat.len(), k * k);
            assert!(mat.iter().all(|&v| v == 1.0 || v == -1.0), "order {k} non-±1 entry");
            for i in 0..k {
                for j in i..k {
                    let dot: f32 = (0..k).map(|c| mat[i * k + c] * mat[j * k + c]).sum();
                    let want = if i == j { k as f32 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-4, "order {k} dot({i},{j})={dot} != {want}");
                }
            }
            // Verify had_u(had_u(v, n, true), n, false) == v for n = 2*k (composite Kronecker order).
            let n = 2 * k;
            let orig: Vec<f32> = (0..n).map(|i| ((i * 37 + 11) % 97) as f32 * 0.01 - 0.5).collect();
            let mut v = orig.clone();
            had_u(&mut v, n, true);
            had_u(&mut v, n, false);
            for (a, b) in orig.iter().zip(&v) {
                assert!((a - b).abs() < 1e-4, "order {n} round-trip mismatch: {a} vs {b}");
            }
        }
    }

    #[test]
    fn codebook_and_packing() {
        let cb = e8p();
        assert_eq!(cb.abs_grid.len(), 256);
        assert_eq!(cb.packed.len(), 256);
        // Every 16-bit code must decode to a unique point in the shifted E8 lattice (coordinates in (2Z+1)/4).
        let mut seen = std::collections::HashSet::with_capacity(65536);
        for c in 0..=u16::MAX {
            let v = cb.decode(c);
            let q = v.map(|x| (x * 4.0).round() as i32);
            assert!(q.iter().all(|&x| x.rem_euclid(2) == 1), "code {c} not odd quarter-integer: {v:?}");
            assert!(seen.insert(q), "duplicate codeword at {c}");
        }
        assert_eq!(seen.len(), 65536);

        let idx: Vec<u16> = (0..16 * 16).map(|i| (i * 2654435761u64 as usize % 65536) as u16).collect();
        assert_eq!(unpack_idxs(&pack_idxs(&idx, 16, 16), 16, 16), idx);
        assert!(has_hadamard(1536) && has_hadamard(8960) && has_hadamard(256) && !has_hadamard(1000));
        assert!(has_hadamard(11008) && has_hadamard(72) && has_hadamard(156) && !has_hadamard(6));

        // Orthonormality of had_u on a table order.
        let n = 12;
        let mut m = vec![0f32; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        had_u(&mut m, n, false);
        for i in 0..n {
            for j in 0..n {
                let d: f32 = (0..n).map(|k| m[i * n + k] * m[j * n + k]).sum();
                assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-5);
            }
        }
    }
}
