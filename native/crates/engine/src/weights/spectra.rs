//! Weight spectra in the manner of WeightWatcher (Martin & Mahoney), our own implementation: for
//! every weight matrix the singular values, the empirical spectral density of XᵀX/N, a power-law
//! fit of its tail (alpha), the stable rank, and how many eigenvalues stand outside the
//! Marchenko–Pastur bulk for a random matrix of the same shape and variance ("spikes").

use std::path::Path;

use modeldive_analysis::spectral::{fit_power_law, histogram, matrix_singular_values};
use modeldive_core::{obj, Json, Result, Source};

/// Layer index and short kind from a tensor name ("model.layers.3.mlp.down_proj.weight" → (3, "mlp.down_proj")).
pub fn layer_kind(name: &str) -> (Option<usize>, String) {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    for key in ["layers.", "blk.", "h.", "layer."] {
        if let Some(p) = stem.find(key) {
            let rest = &stem[p + key.len()..];
            if let Some((n, kind)) = rest.split_once('.') {
                if let Ok(i) = n.parse() {
                    return (Some(i), kind.to_string());
                }
            }
        }
    }
    (None, stem.rsplit('.').next().unwrap_or(stem).to_string())
}

pub fn analyse_matrix(source: &dyn Source, name: &str) -> Result<Json> {
    let info = source.info(name)?;
    let (rows, cols) = info.matrix_shape();
    let sv = matrix_singular_values(source, name)?;
    let (n, m) = (rows.max(cols) as f64, rows.min(cols) as f64);
    let eig: Vec<f64> = sv.iter().map(|s| s * s / n).collect();
    let top = sv.first().copied().unwrap_or(0.0);
    let fro2: f64 = sv.iter().map(|s| s * s).sum();
    // Element variance from the Frobenius norm (the mean of a trained weight is ~0).
    let var = fro2 / (n * m);
    let q = n / m;
    let edge = var * (1.0 + 1.0 / q.sqrt()).powi(2);
    let spikes = eig.iter().filter(|&&e| e > edge).count();
    let log_eig: Vec<f64> = eig.iter().filter(|&&e| e > 0.0).map(|e| e.log10()).collect();
    let (lo, hi, counts) = histogram(&log_eig, (log_eig.len() / 8).clamp(10, 50));
    let pl = fit_power_law(&eig, 100);
    let alpha = pl.as_ref().and_then(|p| p.get("alpha")).and_then(Json::as_f64);
    let (layer, kind) = layer_kind(name);
    let step = (sv.len() / 200).max(1);
    Ok(obj! {
        "name" => name,
        "layer" => layer.map_or(Json::Null, |l| Json::Int(l as i64)),
        "kind" => kind,
        "rows" => rows as i64,
        "cols" => cols as i64,
        "spectral_norm" => top,
        "stable_rank" => if top > 0.0 { fro2 / (top * top) } else { 0.0 },
        "alpha" => alpha.map_or(Json::Null, Json::Float),
        "power_law" => pl.unwrap_or(Json::Null),
        "spikes" => spikes as i64,
        "mp_edge" => edge,
        "lambda_max" => eig.first().copied().unwrap_or(0.0),
        "esd" => obj! { "log10_min" => lo, "log10_max" => hi, "counts" => counts },
        "singular_values" => Json::Array(sv.iter().step_by(step).map(|&v| Json::Float(v)).collect()),
    })
}

/// Every 2-D weight matrix of a model (embeddings and heads included), with a per-layer summary.
pub fn run(path: &Path, filter: Option<&str>, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    let started = std::time::Instant::now();
    let source = crate::gguf::open(path)?;
    let names: Vec<String> = source
        .tensors()
        .iter()
        .filter(|t| t.readable && t.shape.len() == 2 && t.shape.iter().all(|&d| d >= 2) && t.name.ends_with("weight"))
        .filter(|t| filter.is_none_or(|f| super::quantize::glob(f, &t.name)))
        .filter(|t| t.shape[0].min(t.shape[1]) <= 8192)
        .map(|t| t.name.clone())
        .collect();
    let mut rows = Vec::new();
    for (i, n) in names.iter().enumerate() {
        modeldive_core::stop::check()?;
        match analyse_matrix(source.as_ref(), n) {
            Ok(j) => rows.push(j),
            Err(e) => rows.push(obj! { "name" => n.as_str(), "error" => e.to_string() }),
        }
        progress((i + 1) as f64 / names.len().max(1) as f64, n);
    }
    // Per layer: mean alpha and total spikes.
    let mut layers: Vec<(usize, f64, usize, usize)> = Vec::new();
    for r in &rows {
        let (Some(l), Some(a)) = (r.get("layer").and_then(Json::as_i64), r.get("alpha").and_then(Json::as_f64)) else { continue };
        let s = r.get("spikes").and_then(Json::as_i64).unwrap_or(0) as usize;
        match layers.iter_mut().find(|x| x.0 == l as usize) {
            Some(x) => {
                x.1 += a;
                x.2 += 1;
                x.3 += s;
            }
            None => layers.push((l as usize, a, 1, s)),
        }
    }
    layers.sort_by_key(|x| x.0);
    let alphas: Vec<f64> = rows.iter().filter_map(|r| r.get("alpha").and_then(Json::as_f64)).collect();
    let mean = alphas.iter().sum::<f64>() / alphas.len().max(1) as f64;
    let in_range = alphas.iter().filter(|&&a| (2.0..=6.0).contains(&a)).count();
    Ok(obj! {
        "matrices" => Json::Array(rows),
        "layers" => Json::Array(layers.into_iter().map(|(l, a, n, s)| obj! { "layer" => l as i64, "mean_alpha" => a / n as f64, "spikes" => s as i64 }).collect()),
        "mean_alpha" => mean,
        "alpha_in_2_6" => in_range as i64,
        "count" => alphas.len() as i64,
        "seconds" => started.elapsed().as_secs_f64(),
    })
}
