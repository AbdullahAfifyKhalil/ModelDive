//! Singular-value analysis of a weight matrix: the spectrum, rank measures, and a power-law fit to
//! the eigenvalue tail (heavy-tailed self-regularisation, Martin & Mahoney).

use modeldive_core::{obj, Json, Result, Source};

use crate::linalg::{accumulate_gram, eigh, singular_values, Matrix};

const MAX_SIDE: u64 = 8192;
const MAX_WORK: f64 = 4e12;
const DIRECT_ELEMENTS: u64 = 24_000_000;
const MAX_POINTS: usize = 400;
const ROWS_STEP_ELEMENTS: u64 = 1 << 24;

pub fn applicable(info: &modeldive_core::TensorInfo) -> bool {
    info.readable && info.shape.len() >= 2 && info.shape[0].min(info.numel()) > 1
}

/// All singular values of the tensor seen as a matrix, descending.
pub fn matrix_singular_values(source: &dyn Source, name: &str) -> Result<Vec<f64>> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    let small = rows.min(cols);
    if rows * cols <= DIRECT_ELEMENTS && rows.max(cols) < 2 * small {
        let values = source.read_range(name, 0, rows * cols)?;
        return Ok(singular_values(&values, rows as usize, cols as usize));
    }
    let side = small as usize;
    let mut gram = vec![0f64; side * side];
    if rows <= cols {
        // Summed over column blocks so each single-precision product stays short.
        let values = source.read_range(name, 0, rows * cols)?;
        let (r, c) = (rows as usize, cols as usize);
        let width = ((ROWS_STEP_ELEMENTS as usize) / r).max(1);
        let mut block = Vec::with_capacity(r * width.min(c));
        let mut start = 0;
        while start < c {
            let w = width.min(c - start);
            block.clear();
            for row in 0..r {
                block.extend_from_slice(&values[row * c + start..row * c + start + w]);
            }
            accumulate_gram(&block, r, w, false, &mut gram);
            start += w;
        }
    } else {
        let step = (ROWS_STEP_ELEMENTS / cols).max(1);
        let mut start = 0;
        while start < rows {
            let count = step.min(rows - start);
            let block = source.read_rows(name, start, count)?;
            accumulate_gram(&block, count as usize, cols as usize, true, &mut gram);
            start += count;
        }
    }
    let (values, _) = eigh(&Matrix { rows: side, cols: side, data: gram }, false);
    Ok(values.into_iter().map(|v| v.max(0.0).sqrt()).collect())
}

/// Fit p(x) ~ x^-alpha to the upper tail of `eigenvalues`, choosing the tail start by KS distance.
pub fn fit_power_law(eigenvalues: &[f64], candidates: usize) -> Option<Json> {
    let mut x: Vec<f64> = eigenvalues.iter().copied().filter(|&v| v.is_finite() && v > 0.0).collect();
    x.sort_by(f64::total_cmp);
    if x.len() < 20 || candidates == 0 {
        return None;
    }
    let denom = candidates.saturating_sub(1).max(1) as f64;
    let mut starts: Vec<usize> = (0..candidates)
        .map(|i| (((x.len() - 10) as f64 * i as f64 / denom) as usize).min(x.len() - 10))
        .collect();
    starts.dedup();
    let mut best: Option<(f64, f64, f64, usize)> = None;
    for start in starts {
        let tail = &x[start..];
        let log_sum: f64 = tail.iter().map(|&v| (v / tail[0]).ln()).sum();
        if log_sum <= 0.0 {
            continue;
        }
        let alpha = 1.0 + tail.len() as f64 / log_sum;
        let n = tail.len() as f64;
        let distance = tail
            .iter()
            .enumerate()
            .map(|(i, &v)| ((1.0 - (v / tail[0]).powf(1.0 - alpha)) - i as f64 / n).abs())
            .fold(0.0, f64::max);
        if best.is_none_or(|b| distance < b.2) {
            best = Some((alpha, tail[0], distance, tail.len()));
        }
    }
    best.map(|(alpha, xmin, ks, size)| obj! { "alpha" => alpha, "xmin" => xmin, "ks_distance" => ks, "tail_size" => size })
}

fn downsample(values: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let n = values.len();
    let index: Vec<usize> = if n <= MAX_POINTS {
        (0..n).collect()
    } else {
        let mut idx: Vec<usize> = (0..MAX_POINTS)
            .map(|i| ((n as f64).powf(i as f64 / (MAX_POINTS - 1) as f64) as usize).saturating_sub(1).min(n - 1))
            .collect();
        idx.dedup();
        idx
    };
    (index.iter().map(|i| i + 1).collect(), index.iter().map(|&i| values[i]).collect())
}

/// numpy.histogram with `bins` equal bins over the data's range.
pub fn histogram(values: &[f64], bins: usize) -> (f64, f64, Vec<u64>) {
    if bins == 0 {
        return (0.0, 0.0, vec![]);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0, vec![0; bins]);
    }
    let (lo, hi) = if lo == hi { (lo - 0.5, hi + 0.5) } else { (lo, hi) };
    let mut counts = vec![0u64; bins];
    for &v in values {
        if !v.is_finite() {
            continue;
        }
        let bin = (((v - lo) / (hi - lo) * bins as f64).max(0.0) as usize).min(bins - 1);
        counts[bin] += 1;
    }
    (lo, hi, counts)
}

pub fn analyze(source: &dyn Source, name: &str) -> Result<Json> {
    let (rows, cols) = source.info(name)?.matrix_shape();
    let small = rows.min(cols);
    if small < 2 {
        return Ok(obj! { "skipped" => "Needs a matrix with at least two rows and columns." });
    }
    if small > MAX_SIDE || (rows * cols) as f64 * small as f64 > MAX_WORK {
        return Ok(obj! { "skipped" => format!("A {rows} x {cols} matrix is too large to decompose interactively.") });
    }
    let sv = matrix_singular_values(source, name)?;
    if sv.iter().any(|v| !v.is_finite()) {
        return Ok(obj! { "skipped" => "The tensor contains NaN or Inf values." });
    }
    let top = sv[0];
    if top == 0.0 {
        return Ok(obj! { "skipped" => "The tensor is all zeros." });
    }
    let energy: Vec<f64> = sv.iter().map(|v| v * v).collect();
    let total: f64 = energy.iter().sum();
    let sum: f64 = sv.iter().sum();
    let entropy: f64 = sv.iter().map(|v| v / sum).filter(|&p| p > 0.0).map(|p| -p * p.ln()).sum();
    let tolerance = top * rows.max(cols) as f64 * f32::EPSILON as f64;
    let numerical_rank = sv.iter().filter(|&&v| v > tolerance).count();
    let smallest_nonzero = sv[numerical_rank.max(1) - 1];
    let effective_condition_number = top / smallest_nonzero;
    let smallest_full = sv[(small as usize).min(sv.len()) - 1];
    let condition_number = if numerical_rank < small as usize || smallest_full <= tolerance {
        f64::INFINITY
    } else {
        top / smallest_full
    };
    let (index, values) = downsample(&sv);
    let log_eigen: Vec<f64> = energy.iter().filter(|&&e| e > 0.0).map(|e| e.log10()).collect();
    let (log_lo, log_hi, counts) = histogram(&log_eigen, (log_eigen.len() / 8).clamp(10, 60));
    let mut running = 0.0;
    let rank90 = energy.iter().position(|e| {
        running += e;
        running >= 0.9 * total
    });
    Ok(obj! {
        "rows" => rows,
        "cols" => cols,
        "spectral_norm" => top,
        "frobenius_norm" => total.sqrt(),
        "stable_rank" => total / (top * top),
        "effective_rank" => entropy.exp(),
        "numerical_rank" => numerical_rank,
        "full_rank" => small,
        "condition_number" => condition_number,
        "effective_condition_number" => effective_condition_number,
        "rank_for_90pct_energy" => rank90.map_or(sv.len(), |i| i + 1),
        "singular_values" => obj! { "index" => index, "value" => values },
        "esd" => obj! { "log10_min" => log_lo, "log10_max" => log_hi, "counts" => counts },
        "power_law" => fit_power_law(&energy, 200),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::TensorInfo;
    use std::path::Path;

    struct MemSource {
        infos: Vec<TensorInfo>,
        data: Vec<f32>,
    }
    impl Source for MemSource {
        fn path(&self) -> &Path { Path::new("mem.safetensors") }
        fn format(&self) -> String { "safetensors".into() }
        fn tensors(&self) -> &[TensorInfo] { &self.infos }
        fn read_range(&self, _name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
            Ok(self.data[start as usize..(start + count) as usize].to_vec())
        }
    }

    #[test]
    fn condition_number_distinguishes_rank_deficient_from_well_conditioned() {
        // Rank-1 4×4 matrix: sv = [4, 0, 0, 0] -> condition_number = inf, effective_condition_number = 1.0.
        let src_r1 = MemSource {
            infos: vec![TensorInfo::new("w", vec![4, 4], "float32", 64)],
            data: vec![1.0; 16],
        };
        let out_r1 = analyze(&src_r1, "w").unwrap();
        assert_eq!(out_r1.get("numerical_rank").and_then(Json::as_i64), Some(1));
        assert!(out_r1.get("condition_number").and_then(Json::as_f64).unwrap().is_infinite());
        assert!((out_r1.get("effective_condition_number").and_then(Json::as_f64).unwrap() - 1.0).abs() < 1e-6);

        // Full-rank diag(4, 2, 1): condition_number = 4.0, effective_condition_number = 4.0.
        let src_full = MemSource {
            infos: vec![TensorInfo::new("w", vec![3, 3], "float32", 36)],
            data: vec![4.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0],
        };
        let out_full = analyze(&src_full, "w").unwrap();
        assert_eq!(out_full.get("numerical_rank").and_then(Json::as_i64), Some(3));
        assert!((out_full.get("condition_number").and_then(Json::as_f64).unwrap() - 4.0).abs() < 1e-5);
        assert!((out_full.get("effective_condition_number").and_then(Json::as_f64).unwrap() - 4.0).abs() < 1e-5);
    }
}
