//! Attention pieces shared by the encoder variants: bidirectional attention with an additive
//! per-head bias and an optional local window, and the relative-position schemes that make the
//! bias (BERT `relative_key` / `relative_key_query`, T5-style buckets for MPNet, DeBERTa's log
//! buckets, ALiBi).

use crate::nn::{self, Keep, Mask};

/// Bidirectional multi-head attention. `bias` (heads × n × n) is added to the scaled scores;
/// `window` keeps only keys within that distance of each query. Returns the mixed values
/// (n × heads·head_dim) and, when `keep`, the weights (heads × n × n).
#[allow(clippy::too_many_arguments)]
pub fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, head_dim: usize, scale: f32, bias: Option<&[f32]>, window: Option<usize>, keep: bool) -> (Vec<f32>, Vec<f32>) {
    if bias.is_none() && window.is_none() {
        let all: Vec<usize> = (0..n).collect();
        return nn::attention(q, n, k, v, n, heads, head_dim, scale, Mask::Full, if keep { Keep::Rows(&all) } else { Keep::Nothing });
    }
    let width = heads * head_dim;
    let mut out = vec![0f32; n * width];
    let mut probs = if keep { vec![0f32; heads * n * n] } else { Vec::new() };
    let mut row = vec![0f32; n];
    for h in 0..heads {
        let off = h * head_dim;
        for i in 0..n {
            let qi = &q[i * width + off..i * width + off + head_dim];
            for (j, r) in row.iter_mut().enumerate() {
                if window.is_some_and(|w| i.abs_diff(j) > w) {
                    *r = f32::NEG_INFINITY;
                    continue;
                }
                let kj = &k[j * width + off..j * width + off + head_dim];
                let dot: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum();
                *r = dot * scale + bias.map_or(0.0, |b| b[(h * n + i) * n + j]);
            }
            crate::ops::softmax(&mut row);
            let o = &mut out[i * width + off..i * width + off + head_dim];
            for (j, &p) in row.iter().enumerate() {
                if p != 0.0 {
                    let vj = &v[j * width + off..j * width + off + head_dim];
                    o.iter_mut().zip(vj).for_each(|(a, b)| *a += p * b);
                }
            }
            if keep {
                probs[(h * n + i) * n..(h * n + i + 1) * n].copy_from_slice(&row);
            }
        }
    }
    (out, probs)
}

/// BERT's `relative_key` (and `_query`) scores: `q_i · E[i - j]` (plus `k_j · E[i - j]`), with
/// E the distance table (2·max − 1 rows of head_dim), scaled like the main scores.
#[allow(clippy::too_many_arguments)]
pub fn relative_key_bias(q: &[f32], k: &[f32], n: usize, heads: usize, head_dim: usize, table: &[f32], max: usize, with_key: bool, scale: f32) -> Vec<f32> {
    let width = heads * head_dim;
    let rows = table.len() / head_dim.max(1);
    let mut bias = vec![0f32; heads * n * n];
    for h in 0..heads {
        let off = h * head_dim;
        for i in 0..n {
            for j in 0..n {
                let d = (i as i64 - j as i64 + max as i64 - 1).clamp(0, rows as i64 - 1) as usize;
                let e = &table[d * head_dim..(d + 1) * head_dim];
                let qi = &q[i * width + off..i * width + off + head_dim];
                let mut s: f32 = qi.iter().zip(e).map(|(a, b)| a * b).sum();
                if with_key {
                    let kj = &k[j * width + off..j * width + off + head_dim];
                    s += kj.iter().zip(e).map(|(a, b)| a * b).sum::<f32>();
                }
                bias[(h * n + i) * n + j] = s * scale;
            }
        }
    }
    bias
}

/// T5 / MPNet bidirectional relative-position bucket of `relative = key − query`.
pub fn t5_bucket(relative: i64, buckets: usize, max_distance: usize) -> usize {
    let half = (buckets / 2) as i64;
    let n = -relative;
    let mut ret = if n < 0 { half } else { 0 };
    let n = n.abs();
    let max_exact = half / 2;
    if n < max_exact {
        ret += n;
    } else {
        let large = max_exact + ((n as f32 / max_exact as f32).ln() / (max_distance as f32 / max_exact as f32).ln() * (half - max_exact) as f32) as i64;
        ret += large.min(half - 1);
    }
    ret as usize
}

/// heads × n × n bias from a bucket table (buckets × heads, as `nn.Embedding(buckets, heads)`).
pub fn bucket_bias(table: &[f32], heads: usize, n: usize, buckets: usize, max_distance: usize) -> Vec<f32> {
    let mut bias = vec![0f32; heads * n * n];
    for i in 0..n {
        for j in 0..n {
            let b = t5_bucket(j as i64 - i as i64, buckets, max_distance).min(buckets.saturating_sub(1));
            for h in 0..heads {
                bias[(h * n + i) * n + j] = table.get(b * heads + h).copied().unwrap_or(0.0);
            }
        }
    }
    bias
}

/// DeBERTa's log-bucketed relative position of `relative = query − key`.
pub fn deberta_bucket(relative: i64, bucket_size: i64, max_position: i64) -> i64 {
    if bucket_size <= 0 || max_position <= 0 {
        return relative;
    }
    let mid = bucket_size / 2;
    let abs = if relative < mid && relative > -mid { mid - 1 } else { relative.abs() };
    if abs <= mid {
        return relative;
    }
    let log = ((abs as f64 / mid as f64).ln() / ((max_position - 1) as f64 / mid as f64).ln() * (mid - 1) as f64).ceil() + mid as f64;
    (log as i64) * relative.signum()
}

/// ALiBi for an encoder: −slope·|i − j| (JinaBERT's symmetric form).
pub fn alibi_bias(slopes: &[f32], n: usize) -> Vec<f32> {
    let heads = slopes.len();
    let mut bias = vec![0f32; heads * n * n];
    for (h, &s) in slopes.iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                bias[(h * n + i) * n + j] = -s * i.abs_diff(j) as f32;
            }
        }
    }
    bias
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets() {
        assert_eq!(t5_bucket(0, 32, 128), 0);
        assert_eq!(t5_bucket(1, 32, 128), 17);
        assert_eq!(t5_bucket(-1, 32, 128), 1);
        assert_eq!(deberta_bucket(3, 256, 512), 3);
        assert_eq!(deberta_bucket(-200, 256, 512), -(deberta_bucket(200, 256, 512)));
    }
}
