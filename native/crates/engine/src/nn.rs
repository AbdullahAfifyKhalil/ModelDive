//! Building blocks shared by the models that are not decoder-only language models: the
//! translation model (`seq2seq`), speech recognition (`whisper`) and the vision encoder (`vision`).
//!
//! The main piece is one attention routine that handles every shape they need: full attention
//! (encoders), causal attention against a cache (decoders), cross-attention (a decoder reading an
//! encoder), and attention inside separate windows (the vision encoder). It works straight on the
//! projections' natural layout (tokens × heads·head_dim) with strided matrix products, so nothing
//! is copied per head, and it is spread over all cores.

use crate::ops::{Norm, NormKind};
use modeldive_core::{Result, Source};

/// A pointer that tasks write disjoint parts of.
struct SharedOut(*mut f32);
unsafe impl Sync for SharedOut {}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32,
        ldc: i32,
    );
}

/// `C (m × n) = alpha · A (m × k) · op(B)`, all row-major with the given leading dimensions.
/// `b_transposed` means B is stored n × k (so the product is A·Bᵀ); otherwise B is k × n.
///
/// # Safety
/// The pointers must cover the strided regions the sizes describe.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm(m: usize, n: usize, k: usize, alpha: f32, a: *const f32, lda: usize, b: *const f32, ldb: usize, b_transposed: bool, c: *mut f32, ldc: usize) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for i in 0..m {
            for j in 0..n {
                *c.add(i * ldc + j) = 0.0;
            }
        }
        return;
    }
    #[cfg(target_os = "macos")]
    if m <= i32::MAX as usize
        && n <= i32::MAX as usize
        && k <= i32::MAX as usize
        && lda <= i32::MAX as usize
        && ldb <= i32::MAX as usize
        && ldc <= i32::MAX as usize
    {
        cblas_sgemm(101, 111, if b_transposed { 112 } else { 111 }, m as i32, n as i32, k as i32, alpha, a, lda as i32, b, ldb as i32, 0.0, c, ldc as i32);
        return;
    }
    // Non-macOS (or oversized dims): route through `modeldive_analysis::linalg::sgemm`
    // (runtime-loaded CBLAS + tiled AVX2/NEON SIMD), packing only when leading dims are strided.
    let a_pack: Vec<f32>;
    let a_slice: &[f32] = if lda == k {
        std::slice::from_raw_parts(a, m * k)
    } else {
        a_pack = (0..m).flat_map(|i| std::slice::from_raw_parts(a.add(i * lda), k).iter().copied()).collect();
        &a_pack
    };
    let (b_rows, b_cols) = if b_transposed { (n, k) } else { (k, n) };
    let b_pack: Vec<f32>;
    let b_slice: &[f32] = if ldb == b_cols {
        std::slice::from_raw_parts(b, b_rows * b_cols)
    } else {
        b_pack = (0..b_rows).flat_map(|i| std::slice::from_raw_parts(b.add(i * ldb), b_cols).iter().copied()).collect();
        &b_pack
    };
    if ldc == n {
        let c_slice = std::slice::from_raw_parts_mut(c, m * n);
        modeldive_analysis::linalg::sgemm(false, b_transposed, m, n, k, alpha, a_slice, b_slice, 0.0, c_slice);
    } else {
        let mut c_buf = vec![0f32; m * n];
        modeldive_analysis::linalg::sgemm(false, b_transposed, m, n, k, alpha, a_slice, b_slice, 0.0, &mut c_buf);
        for i in 0..m {
            std::ptr::copy_nonoverlapping(c_buf.as_ptr().add(i * n), c.add(i * ldc), n);
        }
    }
}

/// `A (m × k) · Bᵀ` with B stored `n × k`, both row-major and contiguous: an `m × n` result.
/// For one-off products of activations (a spectrum, a patch grid) that are not model weights.
pub fn matmul_nt(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let a_req = m.checked_mul(k).expect("matmul_nt a dimensions overflow");
    let b_req = n.checked_mul(k).expect("matmul_nt b dimensions overflow");
    let c_req = m.checked_mul(n).expect("matmul_nt c dimensions overflow");
    assert!(a.len() >= a_req && b.len() >= b_req, "matrix product inputs do not fit their sizes");
    let mut c = vec![0f32; c_req];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    #[cfg(not(target_os = "macos"))]
    {
        modeldive_analysis::linalg::sgemm(false, true, m, n, k, 1.0, &a[..a_req], &b[..b_req], 0.0, &mut c);
        return c;
    }
    #[cfg(target_os = "macos")]
    {
        // Rows of A are spread over the cores in blocks; each block is one product.
        let blocks = (crate::pool::size() * 2).clamp(1, m);
        let step = m.div_ceil(blocks).max(1);
        let out = SharedOut(c.as_mut_ptr());
        crate::pool::run(m.div_ceil(step), |i| {
            let out = &out;
            let (first, last) = (i * step, ((i + 1) * step).min(m));
            // Each task writes its own rows of C.
            unsafe { gemm(last - first, n, k, 1.0, a.as_ptr().add(first * k), k, b.as_ptr(), k, true, out.0.add(first * n), n) };
        });
        c
    }
}

/// Which keys each query may see.
#[derive(Debug, Clone, Copy)]
pub enum Mask<'a> {
    /// Every query sees every key (encoders, cross-attention).
    Full,
    /// Query `i` is at absolute position `offset + i` and sees keys `0..=offset + i` (a decoder
    /// whose earlier keys are cached).
    Causal { offset: usize },
    /// Queries and keys are cut into runs `(start, length)`; each run only sees itself
    /// (windowed attention). Runs must cover every query.
    Spans(&'a [(usize, usize)]),
}

/// Which attention weights to hand back.
#[derive(Debug, Clone, Copy)]
pub enum Keep<'a> {
    Nothing,
    /// heads × rows.len() × keys: the full rows of the listed queries.
    Rows(&'a [usize]),
    /// heads × keys: each head's weights averaged over all queries.
    Mean,
}

/// Multi-head scaled dot-product attention.
///
/// `q` is `nq × width`, `k` and `v` are `nk × width`, with `width = heads × head_dim` and each
/// head's slice side by side (the layout a projection produces). Returns the mixed values
/// (`nq × width`) and the weights asked for by `keep`.
#[allow(clippy::too_many_arguments)]
pub fn attention(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, head_dim: usize, scale: f32, mask: Mask, keep: Keep) -> (Vec<f32>, Vec<f32>) {
    let width = heads.checked_mul(head_dim).expect("attention width overflow");
    let q_req = nq.checked_mul(width).expect("attention q dimensions overflow");
    let k_req = nk.checked_mul(width).expect("attention k dimensions overflow");
    assert!(q.len() >= q_req && k.len() >= k_req && v.len() >= k_req, "attention inputs do not fit their sizes");
    if heads == 0 || head_dim == 0 || nq == 0 {
        let probs = match keep {
            Keep::Nothing => Vec::new(),
            Keep::Rows(rows) => vec![0f32; heads.checked_mul(rows.len()).and_then(|v| v.checked_mul(nk)).expect("attention rows overflow")],
            Keep::Mean => vec![0f32; heads.checked_mul(nk).expect("attention mean overflow")],
        };
        return (vec![0f32; q_req], probs);
    }
    // Work items: (query start, query end, key start, key end) for one head.
    let mut blocks: Vec<(usize, usize, usize, usize)> = Vec::new();
    let tasks_wanted = (crate::pool::size() * 2).max(1);
    let split = |a: usize, b: usize, ka: usize, kb: usize, out: &mut Vec<(usize, usize, usize, usize)>, per_head_pieces: usize| {
        let pieces = per_head_pieces.clamp(1, (b - a).max(1));
        let step = (b - a).div_ceil(pieces).max(1);
        let mut s = a;
        while s < b {
            out.push((s, (s + step).min(b), ka, kb));
            s += step;
        }
    };
    match mask {
        Mask::Full => split(0, nq, 0, nk, &mut blocks, tasks_wanted.div_ceil(heads)),
        Mask::Causal { offset } => {
            // The keys a block needs end at the last query's position.
            let pieces = tasks_wanted.div_ceil(heads).clamp(1, nq.max(1));
            let step = nq.div_ceil(pieces).max(1);
            let mut s = 0;
            while s < nq {
                let e = (s + step).min(nq);
                blocks.push((s, e, 0, offset.saturating_add(e).min(nk)));
                s = e;
            }
        }
        Mask::Spans(spans) => {
            let mut ordered: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
            for &(start, len) in spans {
                let end = start.checked_add(len).expect("attention span overflow");
                assert!(end <= nq && end <= nk, "attention span ({start}, {len}) out of bounds for nq={nq}, nk={nk}");
                ordered.push((start, end));
            }
            ordered.sort_unstable_by_key(|&(start, _)| start);
            for w in ordered.windows(2) {
                assert!(w[0].1 <= w[1].0, "attention spans overlap: {:?} and {:?}", w[0], w[1]);
            }
            for &(start, len) in spans {
                split(start, start + len, start, start + len, &mut blocks, 1);
            }
        }
    }
    let causal = match mask {
        Mask::Causal { offset } => Some(offset),
        _ => None,
    };
    let mut out = vec![0f32; nq * width];
    let mut rows_out = match keep {
        Keep::Rows(rows) => vec![0f32; heads * rows.len() * nk],
        _ => Vec::new(),
    };
    let tasks = heads * blocks.len();
    // For the mean, each task sums its own block; they are added up afterwards.
    let mut sums = match keep {
        Keep::Mean => vec![0f32; tasks * nk],
        _ => Vec::new(),
    };
    let (out_ptr, rows_ptr, sums_ptr) = (SharedOut(out.as_mut_ptr()), SharedOut(rows_out.as_mut_ptr()), SharedOut(sums.as_mut_ptr()));
    let blocks_ref = &blocks;
    crate::pool::run(tasks, |task| {
        let (out_ptr, rows_ptr, sums_ptr) = (&out_ptr, &rows_ptr, &sums_ptr);
        let (h, b) = (task / blocks_ref.len(), task % blocks_ref.len());
        let (qa, qb, ka, kb) = blocks_ref[b];
        let (m, n) = (qb - qa, kb - ka);
        if m == 0 || n == 0 {
            return;
        }
        let mut scores = vec![0f32; m * n];
        unsafe {
            gemm(m, n, head_dim, scale, q.as_ptr().add(qa * width + h * head_dim), width, k.as_ptr().add(ka * width + h * head_dim), width, true, scores.as_mut_ptr(), n);
        }
        for i in 0..m {
            let row = &mut scores[i * n..(i + 1) * n];
            if let Some(offset) = causal {
                // Keys past this query's own position are hidden.
                let last = offset + qa + i;
                for (j, s) in row.iter_mut().enumerate() {
                    if ka + j > last {
                        *s = f32::NEG_INFINITY;
                    }
                }
            }
            crate::ops::softmax(row);
        }
        unsafe {
            // Each task writes its own head's columns of its own query rows.
            gemm(m, head_dim, n, 1.0, scores.as_ptr(), n, v.as_ptr().add(ka * width + h * head_dim), width, false, out_ptr.0.add(qa * width + h * head_dim), width);
        }
        match keep {
            Keep::Rows(rows) => {
                for (r, &query) in rows.iter().enumerate() {
                    if query >= qa && query < qb {
                        let at = (h * rows.len() + r) * nk + ka;
                        unsafe { std::ptr::copy_nonoverlapping(scores.as_ptr().add((query - qa) * n), rows_ptr.0.add(at), n) };
                    }
                }
            }
            Keep::Mean => {
                let sum = unsafe { std::slice::from_raw_parts_mut(sums_ptr.0.add(task * nk + ka), n) };
                for i in 0..m {
                    for (s, p) in sum.iter_mut().zip(&scores[i * n..(i + 1) * n]) {
                        *s += p;
                    }
                }
            }
            Keep::Nothing => {}
        }
    });
    let probs = match keep {
        Keep::Nothing => Vec::new(),
        Keep::Rows(_) => rows_out,
        Keep::Mean => {
            let mut mean = vec![0f32; heads * nk];
            for task in 0..tasks {
                let h = task / blocks.len();
                for (m, s) in mean[h * nk..(h + 1) * nk].iter_mut().zip(&sums[task * nk..(task + 1) * nk]) {
                    *m += s;
                }
            }
            mean.iter_mut().for_each(|m| *m /= nq.max(1) as f32);
            mean
        }
    };
    (out, probs)
}

/// A layer norm (mean and variance) with weight and bias read from `prefix.weight` / `prefix.bias`
/// (or any other pair of names).
pub fn layer_norm(source: &dyn Source, weight: &str, bias: &str, eps: f32) -> Result<Norm> {
    Ok(Norm {
        kind: NormKind::Layer,
        weight: Some(crate::linear::vector(source, weight)?),
        bias: if source.info(bias).is_ok() { Some(crate::linear::vector(source, bias)?) } else { None },
        offset: false,
        eps,
    })
}

/// The fixed sinusoidal position table of the original Transformer, laid out as Marian and
/// Whisper use it: for each position, `dim / 2` sines followed by `dim / 2` cosines, with
/// frequencies `1 / base^(i / (dim / 2 - shift))`.
///
/// Marian divides by `dim / 2` exponents (`shift = 0`, base 10000, `2i / dim`); Whisper's
/// encoder table uses `log(base) / (dim / 2 - 1)` (`shift = 1`).
pub fn sinusoids(positions: usize, dim: usize, base: f64, shift: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; positions * dim];
    let step = (base.ln()) / half.saturating_sub(shift).max(1) as f64;
    for p in 0..positions {
        for i in 0..half {
            let angle = p as f64 * (-(i as f64) * step).exp();
            out[p * dim + i] = angle.sin() as f32;
            out[p * dim + half + i] = angle.cos() as f32;
        }
    }
    out
}

/// Add `b` to every row of `x` (rows of `b.len()` values).
pub fn add_rows(x: &mut [f32], b: &[f32]) {
    if b.is_empty() {
        return;
    }
    for row in x.chunks_mut(b.len()) {
        for (v, a) in row.iter_mut().zip(b) {
            *v += a;
        }
    }
}

/// `x += y`, element by element.
pub fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Euclidean length of each row of `width` values.
pub fn row_norms(x: &[f32], width: usize) -> Vec<f32> {
    if width == 0 {
        return Vec::new();
    }
    x.chunks(width).map(|r| r.iter().map(|v| v * v).sum::<f32>().sqrt()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain definition, one query and head at a time.
    fn reference(q: &[f32], nq: usize, k: &[f32], v: &[f32], nk: usize, heads: usize, hd: usize, allowed: impl Fn(usize, usize) -> bool) -> (Vec<f32>, Vec<f32>) {
        let w = heads * hd;
        let mut out = vec![0f32; nq * w];
        let mut probs = vec![0f32; heads * nq * nk];
        for h in 0..heads {
            for i in 0..nq {
                let mut s: Vec<f32> = (0..nk)
                    .map(|j| if allowed(i, j) { (0..hd).map(|x| q[i * w + h * hd + x] * k[j * w + h * hd + x]).sum::<f32>() / (hd as f32).sqrt() } else { f32::NEG_INFINITY })
                    .collect();
                crate::ops::softmax(&mut s);
                for j in 0..nk {
                    probs[(h * nq + i) * nk + j] = s[j];
                    for x in 0..hd {
                        out[i * w + h * hd + x] += s[j] * v[j * w + h * hd + x];
                    }
                }
            }
        }
        (out, probs)
    }

    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0 - 1.0).collect()
    }

    #[test]
    fn attention_matches_the_definition() {
        let (heads, hd, nq, nk) = (3, 8, 7, 7);
        let (q, k, v) = (values(nq * heads * hd, 1), values(nk * heads * hd, 2), values(nk * heads * hd, 3));
        let rows: Vec<usize> = (0..nq).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5);
        // Full.
        let (o, p) = attention(&q, nq, &k, &v, nk, heads, hd, scale, Mask::Full, Keep::Rows(&rows));
        let (ro, rp) = reference(&q, nq, &k, &v, nk, heads, hd, |_, _| true);
        assert!(close(&o, &ro) && close(&p, &rp));
        // Causal, with two keys already cached before these five queries.
        let (o, _) = attention(&q[2 * heads * hd..], 5, &k, &v, nk, heads, hd, scale, Mask::Causal { offset: 2 }, Keep::Nothing);
        let (ro, _) = reference(&q[2 * heads * hd..], 5, &k, &v, nk, heads, hd, |i, j| j <= i + 2);
        assert!(close(&o, &ro));
        // Windows of 3 and 4.
        let spans = [(0, 3), (3, 4)];
        let (o, mean) = attention(&q, nq, &k, &v, nk, heads, hd, scale, Mask::Spans(&spans), Keep::Mean);
        let (ro, rp) = reference(&q, nq, &k, &v, nk, heads, hd, |i, j| (i < 3) == (j < 3));
        assert!(close(&o, &ro));
        for h in 0..heads {
            for j in 0..nk {
                let expected = (0..nq).map(|i| rp[(h * nq + i) * nk + j]).sum::<f32>() / nq as f32;
                assert!((mean[h * nk + j] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn product_matches_the_definition() {
        let (a, b) = (values(5 * 3, 4), values(4 * 3, 5));
        let c = matmul_nt(&a, 5, 3, &b, 4);
        for i in 0..5 {
            for j in 0..4 {
                let expected: f32 = (0..3).map(|x| a[i * 3 + x] * b[j * 3 + x]).sum();
                assert!((c[i * 4 + j] - expected).abs() < 1e-5);
            }
        }
    }
}
