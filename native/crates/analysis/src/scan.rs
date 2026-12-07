//! Whole-model analyses: a health scan of every tensor, and a comparison of two checkpoints.

use std::collections::HashMap;

use modeldive_core::{obj, Json, Result, Source};

use crate::{preview::mean_abs_blocks, stats, Progress};

const THUMBNAIL_SIDE: usize = 16;

/// The layer a tensor belongs to and its role within a layer:
/// `model.layers.7.self_attn.q_proj.weight` -> `(Some(7), "model.layers.*.self_attn.q_proj.weight")`.
pub fn layer_role(name: &str) -> (Option<u64>, String) {
    let mut parts: Vec<String> = Vec::new();
    let mut current = String::new();
    for c in name.chars() {
        if c == '.' || c == '/' {
            if !current.is_empty() && !current.chars().all(|c| c == '.' || c == '/') {
                parts.push(std::mem::take(&mut current));
            }
            current.push(c);
        } else {
            if !current.is_empty() && current.chars().all(|c| c == '.' || c == '/') {
                parts.push(std::mem::take(&mut current));
            }
            current.push(c);
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    for (i, part) in parts.iter().enumerate() {
        if !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(layer) = part.parse::<u64>() {
                let mut role = parts.clone();
                role[i] = "*".into();
                return (Some(layer), role.concat());
            }
        }
    }
    (None, name.to_string())
}

fn is_float(dtype: &str) -> bool {
    let up = dtype.to_ascii_uppercase();
    if matches!(
        up.as_str(),
        "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64" | "BOOL"
            | "INT8" | "INT16" | "INT32" | "INT64" | "UINT8" | "UINT16" | "UINT32" | "UINT64"
    ) {
        return false;
    }
    matches!(dtype, "float16" | "float32" | "float64" | "bfloat16" | "float8_e4m3fn" | "float8_e5m2")
        || (dtype.chars().any(|c| c.is_ascii_uppercase()) && !dtype.chars().any(|c| c.is_ascii_lowercase()))
}

/// A tiny picture: mean |w| per block, stretched to 0-255 over its own range (so structure shows).
pub fn thumbnail(source: &dyn Source, name: &str) -> Result<Option<Json>> {
    let (rows, cols, values) = mean_abs_blocks(source, name, THUMBNAIL_SIDE)?;
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let (Some(low), Some(high)) = (finite.iter().copied().reduce(f64::min), finite.iter().copied().reduce(f64::max)) else { return Ok(None) };
    if high <= 0.0 {
        return Ok(None);
    }
    let pixels: Vec<u8> = values
        .iter()
        .map(|&v| {
            let scaled = if high > low { (v - low) / (high - low) } else { 0.5 };
            if scaled.is_finite() {
                (scaled * 255.0).clamp(0.0, 255.0) as u8
            } else {
                0
            }
        })
        .collect();
    Ok(Some(obj! { "rows" => rows, "cols" => cols, "pixels" => base64(&pixels) }))
}

pub fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(TABLE[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn issues(row: &Json, float: bool) -> Vec<(&'static str, String)> {
    let mut found = Vec::new();
    let get = |k: &str| row.get(k).and_then(Json::as_f64);
    if let Some(n) = get("nan").filter(|&n| n > 0.0) {
        found.push(("error", format!("{} NaN values", thousands(n as u64))));
    }
    if let Some(n) = get("inf").filter(|&n| n > 0.0) {
        found.push(("error", format!("{} Inf values", thousands(n as u64))));
    }
    let (Some(std), Some(numel)) = (get("std"), get("numel")) else { return found };
    if numel < 2.0 {
        return found;
    }
    let zero_fraction = get("zero_fraction").unwrap_or(0.0);
    if zero_fraction == 1.0 {
        found.push(("warning", "All zeros".into()));
    } else if std == 0.0 {
        found.push(("warning", format!("Constant ({} everywhere)", short(get("mean").unwrap_or(0.0)))));
    } else if float && zero_fraction > 0.5 {
        found.push(("info", format!("{:.0}% zeros (sparse or pruned)", zero_fraction * 100.0)));
    }
    let (lo, hi) = (get("min").unwrap_or(0.0), get("max").unwrap_or(0.0));
    let extreme = if lo.abs() > hi.abs() { lo } else { hi };
    if float && extreme.abs() > 1e4 {
        found.push(("warning", format!("Very large values (up to {})", short3(extreme))));
    }
    found
}

pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Python's `{:g}`: six significant digits, no trailing zeros.
pub fn short(v: f64) -> String {
    significant(v, 6)
}

fn short3(v: f64) -> String {
    significant(v, 3)
}

fn significant(v: f64, digits: i32) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let exponent = v.abs().log10().floor() as i32;
    if exponent < -4 || exponent >= digits {
        let mantissa = v / 10f64.powi(exponent);
        let m = format!("{:.*}", (digits - 1) as usize, mantissa);
        let m = m.trim_end_matches('0').trim_end_matches('.');
        return format!("{m}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs());
    }
    let decimals = (digits - 1 - exponent).max(0) as usize;
    let s = format!("{v:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

const KEEP: [&str; 10] = ["mean", "std", "min", "max", "abs_mean", "l2_norm", "zero_fraction", "excess_kurtosis", "nan", "inf"];

/// Read every tensor once and flag NaN/Inf, dead, constant and extreme weights.
pub fn health(source: &dyn Source, thumbnails: bool, progress: &Progress) -> Result<Json> {
    let total: u64 = source.tensors().iter().map(|t| t.nbytes).sum::<u64>().max(1);
    let mut done = 0u64;
    let (mut rows, mut found, mut skipped) = (Vec::new(), Vec::new(), 0u64);
    for info in source.tensors() {
        progress.update(done as f64 / total as f64, info.name.clone())?;
        done += info.nbytes;
        if !info.readable {
            skipped += 1;
            continue;
        }
        let Ok(m) = stats::moments(source, &info.name) else {
            skipped += 1;
            continue;
        };
        let moments = m.to_json();
        let (layer, role) = layer_role(&info.name);
        let mut row = obj! {
            "name" => info.name.clone(), "shape" => info.shape.clone(), "dtype" => info.dtype.clone(), "numel" => info.numel(),
            "nbytes" => info.nbytes, "layer" => layer, "role" => role,
        };
        for key in KEEP {
            if let Some(v) = moments.get(key) {
                row.insert(key, v.clone());
            }
        }
        if thumbnails && m.finite.is_some() {
            if let Ok(Some(picture)) = thumbnail(source, &info.name) {
                row.insert("thumbnail", picture);
            }
        }
        for (level, message) in issues(&row, is_float(&info.dtype)) {
            found.push(obj! { "name" => info.name.clone(), "level" => level, "message" => message });
        }
        rows.push(row);
    }
    let rank = |j: &Json| match j.get("level").and_then(Json::as_str) {
        Some("error") => 0,
        Some("warning") => 1,
        _ => 2,
    };
    found.sort_by_key(rank);
    Ok(obj! { "tensors" => Json::Array(rows), "issues" => Json::Array(found), "skipped" => skipped })
}

/// Match tensors by name and measure how far each one moved between two checkpoints.
pub fn diff(a: &dyn Source, b: &dyn Source, progress: &Progress) -> Result<Json> {
    let in_b: HashMap<&str, &modeldive_core::TensorInfo> = b.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let in_a: HashMap<&str, &modeldive_core::TensorInfo> = a.tensors().iter().map(|t| (t.name.as_str(), t)).collect();
    let common: Vec<&modeldive_core::TensorInfo> = a.tensors().iter().filter(|t| in_b.contains_key(t.name.as_str())).collect();
    let total: u64 = common.iter().map(|t| t.nbytes).sum::<u64>().max(1);
    let mut done = 0;
    // A side still on a server: compare the first values of each tensor (one small range each)
    // instead of fetching both models whole. Said so in the answer ("sampled").
    let sampled = modeldive_core::remote::sampling(a.path()) || modeldive_core::remote::sampling(b.path());
    const SAMPLE: u64 = 4096;
    if sampled {
        // The samples are one small range per tensor: fetch them on 8 connections at once (the
        // reads below then come from the cache). Errors surface again in the loop below.
        let names: Vec<(String, u64)> = common.iter().filter(|t| t.readable).map(|t| (t.name.clone(), t.numel().min(SAMPLE))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let flag = modeldive_core::stop::current();
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| {
                    let _g = flag.clone().map(modeldive_core::stop::install);
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((name, n)) = names.get(i) else { return };
                        if modeldive_core::stop::requested() {
                            return;
                        }
                        let _ = a.read_range(name, 0, *n);
                        let _ = b.read_range(name, 0, *n);
                    }
                });
            }
        });
    }
    let (mut rows, mut mismatched, mut unreadable) = (Vec::new(), Vec::new(), 0u64);
    for ia in common {
        let ib = in_b[ia.name.as_str()];
        // The previous tensor's change rides on the message as name=value (recorded live, 6p).
        let last = rows.last().and_then(|r: &Json| r.get("relative_change")).and_then(Json::as_f64);
        progress.update(done as f64 / total as f64, match last { Some(c) => format!("{} · change={c:.5}", ia.name), None => ia.name.clone() })?;
        done += ia.nbytes;
        if ia.shape != ib.shape {
            mismatched.push(obj! { "name" => ia.name.clone(), "a" => ia.shape.clone(), "b" => ib.shape.clone() });
            continue;
        }
        if !(ia.readable && ib.readable) {
            unreadable += 1;
            continue;
        }
        let (mut dot, mut na, mut nb, mut d2, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
        let numel = if sampled { ia.numel().min(SAMPLE) } else { ia.numel() };
        let mut start = 0;
        while start < numel {
            let count = modeldive_core::source::CHUNK.min(numel - start);
            let (xa, xb) = (a.read_range(&ia.name, start, count)?, b.read_range(&ia.name, start, count)?);
            for (&p, &q) in xa.iter().zip(&xb) {
                let (p, q) = (p as f64, q as f64);
                let delta = p - q;
                dot += p * q;
                na += p * p;
                nb += q * q;
                d2 += delta * delta;
                max_abs = max_abs.max(delta.abs());
            }
            start += count;
        }
        let denominator = (na * nb).sqrt();
        let relative = if na > 0.0 { Json::Float((d2 / na).sqrt()) } else if d2 == 0.0 { Json::Float(0.0) } else { Json::Null };
        rows.push(obj! {
            "name" => ia.name.clone(), "shape" => ia.shape.clone(), "numel" => ia.numel(),
            "relative_change" => relative, "cosine" => (denominator > 0.0).then(|| dot / denominator),
            "max_abs_diff" => max_abs, "identical" => d2 == 0.0,
        });
    }
    rows.sort_by(|x, y| {
        let r = |j: &Json| j.get("relative_change").and_then(Json::as_f64).unwrap_or(0.0);
        r(y).partial_cmp(&r(x)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let identical = rows.iter().filter(|r| r.get("identical").and_then(Json::as_bool) == Some(true)).count();
    Ok(obj! {
        "a" => modeldive_core::source::display_name(a.path()),
        "b" => modeldive_core::source::display_name(b.path()),
        "identical" => identical,
        "changed" => rows.len() - identical,
        "tensors" => Json::Array(rows),
        "only_in_a" => a.tensors().iter().filter(|t| !in_b.contains_key(t.name.as_str())).map(|t| Json::from(t.name.as_str())).collect::<Vec<_>>(),
        "only_in_b" => b.tensors().iter().filter(|t| !in_a.contains_key(t.name.as_str())).map(|t| Json::from(t.name.as_str())).collect::<Vec<_>>(),
        "shape_mismatch" => Json::Array(mismatched),
        "unreadable" => unreadable,
        "sampled" => sampled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_and_formatting() {
        assert_eq!(layer_role("model.layers.7.self_attn.q_proj.weight"), (Some(7), "model.layers.*.self_attn.q_proj.weight".into()));
        assert_eq!(layer_role("lm_head.weight"), (None, "lm_head.weight".into()));
        assert_eq!(base64(b"hello"), "aGVsbG8=");
        assert_eq!(short(0.5), "0.5");
        assert_eq!(short(123456789.0), "1.23457e+08");
        assert_eq!(thousands(1234567), "1,234,567");
        // Integer/bool dtypes (including uppercase safetensors tags) must not be classified as floats.
        for d in ["I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL", "int8", "uint8", "bool"] {
            assert!(!is_float(d), "{d} should not be float");
        }
        for d in ["float16", "float32", "bfloat16", "F16", "F32", "BF16", "F8_E4M3", "Q4_K"] {
            assert!(is_float(d), "{d} should be float");
        }
        // Negative extreme values must format the actual signed extreme, not `hi`.
        let row = obj! { "std" => 100.0, "numel" => 100, "zero_fraction" => 0.0, "min" => -50000.0, "max" => 0.5 };
        let iss = issues(&row, true);
        assert!(iss.iter().any(|(_, m)| m.contains("-5e+04")), "got {iss:?}");
    }
}
