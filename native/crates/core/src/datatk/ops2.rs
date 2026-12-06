//! Round-two steps: pictures and sounds referenced by a path column (preprocess into an output
//! folder, quality columns, perceptual-hash dedup, MFCC features), anomaly scores, schema
//! validation, unit parsing, label fixes from the review queue, and embedding near-duplicates.

use std::path::{Path, PathBuf};

use super::frame::{Data, Frame};
use super::ops::{cols, s, Env};
use super::{audio, checks, image, media};
use crate::{bail, Json, Result};

pub const OPS2: &[(&str, &str, &str)] = &[
    ("image", "media", "row"),
    ("image_quality", "media", "row"),
    ("image_dedup", "media", "memory"),
    ("audio", "media", "row"),
    ("audio_quality", "media", "row"),
    ("audio_features", "media", "row"),
    ("anomalies", "clean", "memory"),
    ("validate", "clean", "row"),
    ("parse_units", "clean", "row"),
    ("relabel", "clean", "row"),
    ("embed_dedup", "clean", "memory"),
];

fn num(step: &Json, k: &str, d: f64) -> f64 {
    step.get(k).and_then(Json::as_f64).unwrap_or(d)
}

fn resolve(base: Option<&Path>, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_relative() {
        base.map_or(pb.clone(), |b| b.join(&pb))
    } else {
        pb
    }
}

fn paths(f: &Frame, step: &Json) -> Result<(String, Vec<Option<String>>)> {
    let c = s(step, "column");
    if c.is_empty() {
        bail!("This step needs \"column\" (the column of file paths)");
    }
    Ok((c.clone(), f.col(&c)?.data.to_text()))
}

fn steps_of(step: &Json) -> Vec<Json> {
    step.get("steps").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default()
}

fn out_path(env: &Env, step: &Json, src: &str, row: u64, ext: &str) -> Result<PathBuf> {
    let dir = s(step, "out_dir");
    if dir.is_empty() {
        bail!("This step needs \"out_dir\" (where the processed files go)");
    }
    let dir = resolve(env.base, &dir);
    std::fs::create_dir_all(&dir).map_err(|e| crate::Error::new(format!("Could not create {}: {e}", dir.display())))?;
    let stem = Path::new(src).file_stem().and_then(|x| x.to_str()).unwrap_or("item");
    Ok(dir.join(format!("{row:07}_{stem}.{ext}")))
}

/// Run a round-two step; `None` when `op` is not one of them.
pub fn apply(op: &str, step: &Json, mut f: Frame, env: &mut Env, report: &mut Json) -> Result<Option<Frame>> {
    let n0 = f.rows();
    match op {
        "image" => {
            let (c, ps) = paths(&f, step)?;
            let steps = steps_of(step);
            let seed = num(step, "seed", 0.0) as u64;
            let ext = { let e = s(step, "format"); if e.is_empty() { "png".to_string() } else { e } };
            let mut out = Vec::with_capacity(n0);
            let mut failed = 0usize;
            for (i, p) in ps.iter().enumerate() {
                let row = env.offset + i as u64;
                let r = p.as_ref().map(|p| -> Result<String> {
                    let img = media::read_image(&resolve(env.base, p))?;
                    // Each row gets its own augmentation draw, the same on every run.
                    let done = image::pipeline(&img, &steps, seed.wrapping_mul(0x9e37_79b9).wrapping_add(row))?;
                    let o = out_path(env, step, p, row, &ext)?;
                    media::write_image(&done, &o)?;
                    Ok(o.display().to_string())
                });
                match r {
                    Some(Ok(o)) => out.push(Some(o)),
                    Some(Err(_)) => {
                        failed += 1;
                        out.push(None);
                    }
                    None => out.push(None),
                }
            }
            let to = { let a = s(step, "as"); if a.is_empty() { c } else { a } };
            f.set(&to, Data::Str(out));
            report.insert("failed", failed);
        }
        "image_quality" => {
            let (c, ps) = paths(&f, step)?;
            let blur = num(step, "blur_below", 100.0);
            let mut cols: Vec<Vec<f64>> = (0..6).map(|_| Vec::with_capacity(n0)).collect();
            let mut hash = Vec::with_capacity(n0);
            let mut ok = Vec::with_capacity(n0);
            let mut issue = Vec::with_capacity(n0);
            for p in &ps {
                match p.as_ref().map(|p| media::read_image(&resolve(env.base, p))) {
                    Some(Ok(img)) => {
                        let (m, dark, bright) = image::exposure(&img);
                        let sh = image::sharpness(&img);
                        for (k, v) in [img.w as f64, img.h as f64, sh, m, dark, bright].into_iter().enumerate() {
                            cols[k].push(v);
                        }
                        hash.push(Some(format!("{:016x}", image::phash(&img))));
                        ok.push(Some(true));
                        let mut why = Vec::new();
                        if sh < blur {
                            why.push("blurry");
                        }
                        if dark > 0.5 || m < 0.12 {
                            why.push("underexposed");
                        }
                        if bright > 0.5 || m > 0.92 {
                            why.push("overexposed");
                        }
                        if img.w < 32 || img.h < 32 {
                            why.push("tiny");
                        }
                        issue.push(if why.is_empty() { None } else { Some(why.join(",")) });
                    }
                    other => {
                        for col in cols.iter_mut() {
                            col.push(f64::NAN);
                        }
                        hash.push(None);
                        ok.push(Some(false));
                        issue.push(other.map(|_| "unreadable".to_string()));
                    }
                }
            }
            let pre = { let p = s(step, "prefix"); if p.is_empty() { format!("{c}_") } else { p } };
            for (k, name) in ["width", "height", "sharpness", "brightness", "dark", "bright"].iter().enumerate() {
                f.set(&format!("{pre}{name}"), Data::Num(std::mem::take(&mut cols[k])));
            }
            report.insert("issues", issue.iter().flatten().count());
            f.set(&format!("{pre}phash"), Data::Str(hash));
            f.set(&format!("{pre}ok"), Data::Bool(ok));
            f.set(&format!("{pre}issue"), Data::Str(issue));
        }
        "image_dedup" => {
            let (_, ps) = paths(&f, step)?;
            let hashes: Vec<Option<u64>> = ps.iter().map(|p| p.as_ref().and_then(|p| media::read_image(&resolve(env.base, p)).ok()).map(|i| image::phash(&i))).collect();
            let g = image::hash_groups(&hashes, num(step, "max_distance", 4.0) as u32);
            let dup: Vec<bool> = g.iter().map(Option::is_some).collect();
            report.insert("duplicates", dup.iter().filter(|d| **d).count());
            if s(step, "action") == "flag" {
                f.set("image_duplicate_of", Data::Num(g.iter().map(|x| x.map_or(f64::NAN, |v| (env.offset as usize + v) as f64)).collect()));
            } else {
                f = f.filter(&dup.iter().map(|d| !d).collect::<Vec<_>>());
            }
        }
        "audio" => {
            let (c, ps) = paths(&f, step)?;
            let steps = steps_of(step);
            let mut out = Vec::with_capacity(n0);
            let mut failed = 0usize;
            for (i, p) in ps.iter().enumerate() {
                let row = env.offset + i as u64;
                let r = p.as_ref().map(|p| -> Result<String> {
                    let snd = media::read_sound(&resolve(env.base, p))?;
                    let done = audio::pipeline(&snd, &steps)?;
                    let o = out_path(env, step, p, row, "wav")?;
                    media::write_sound(&done, &o)?;
                    Ok(o.display().to_string())
                });
                match r {
                    Some(Ok(o)) => out.push(Some(o)),
                    Some(Err(_)) => {
                        failed += 1;
                        out.push(None);
                    }
                    None => out.push(None),
                }
            }
            let to = { let a = s(step, "as"); if a.is_empty() { c } else { a } };
            f.set(&to, Data::Str(out));
            report.insert("failed", failed);
        }
        "audio_quality" => {
            let (c, ps) = paths(&f, step)?;
            let keys = ["seconds", "rate", "channels", "clipped", "snr_db", "silence", "peak_db", "rms_db"];
            let mut cols: Vec<Vec<f64>> = keys.iter().map(|_| Vec::with_capacity(n0)).collect();
            let mut issue = Vec::with_capacity(n0);
            for p in &ps {
                match p.as_ref().map(|p| media::read_sound(&resolve(env.base, p))) {
                    Some(Ok(snd)) => {
                        let q = audio::quality(&snd);
                        for (k, key) in keys.iter().enumerate() {
                            cols[k].push(q.get(key).and_then(Json::as_f64).unwrap_or(f64::NAN));
                        }
                        let g = |k: &str| q.get(k).and_then(Json::as_f64).unwrap_or(0.0);
                        let mut why = Vec::new();
                        if g("clipped") > 0.001 {
                            why.push("clipping");
                        }
                        if g("silence") > 0.8 {
                            why.push("mostly_silent");
                        }
                        if g("snr_db") < 10.0 {
                            why.push("noisy");
                        }
                        issue.push(if why.is_empty() { None } else { Some(why.join(",")) });
                    }
                    other => {
                        for col in cols.iter_mut() {
                            col.push(f64::NAN);
                        }
                        issue.push(other.map(|_| "unreadable".to_string()));
                    }
                }
            }
            let pre = { let p = s(step, "prefix"); if p.is_empty() { format!("{c}_") } else { p } };
            for (k, key) in keys.iter().enumerate() {
                f.set(&format!("{pre}{key}"), Data::Num(std::mem::take(&mut cols[k])));
            }
            report.insert("issues", issue.iter().flatten().count());
            f.set(&format!("{pre}issue"), Data::Str(issue));
        }
        "audio_features" => {
            let (c, ps) = paths(&f, step)?;
            let k = num(step, "n_mfcc", 13.0) as usize;
            let rate = num(step, "rate", 16000.0) as u32;
            let mut cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(n0)).collect();
            for p in &ps {
                let m = p.as_ref().and_then(|p| media::read_sound(&resolve(env.base, p)).ok()).map(|snd| {
                    let y = audio::to_mono(&audio::resample(&snd, rate));
                    audio::mfcc(&y.channels[0], rate, k, 40)
                });
                for (j, col) in cols.iter_mut().enumerate() {
                    col.push(m.as_ref().filter(|m| !m.is_empty()).map_or(f64::NAN, |m| m.iter().map(|fr| fr[j]).sum::<f64>() / m.len() as f64));
                }
            }
            for (j, col) in cols.into_iter().enumerate() {
                f.set(&format!("{c}_mfcc{j}"), Data::Num(col));
            }
        }
        "anomalies" => {
            let cs: Vec<String> = cols(step, Some(&f)).into_iter().filter(|c| f.col(c).is_ok_and(|x| matches!(x.data, Data::Num(_)))).collect();
            if cs.is_empty() {
                bail!("Anomaly scores need numeric columns");
            }
            let method = s(step, "method");
            let (x, p) = checks::matrix(&f, &cs, step.get("standardise").and_then(Json::as_bool).unwrap_or(method == "lof"))?;
            let (score, cut) = if method == "lof" {
                if n0 > 20_000 {
                    bail!("LOF compares every row with every other; at most 20 000 rows (this has {n0}). Sample first.");
                }
                (checks::lof(&x, p, num(step, "k", 20.0) as usize), num(step, "threshold", 1.5))
            } else {
                (checks::isolation_forest(&x, p, num(step, "trees", 100.0) as usize, num(step, "seed", 0.0) as u64), num(step, "threshold", 0.6))
            };
            let flag: Vec<bool> = score.iter().map(|&v| v > cut).collect();
            report.insert("anomalies", flag.iter().filter(|b| **b).count());
            if s(step, "action") == "remove" {
                f = f.filter(&flag.iter().map(|b| !b).collect::<Vec<_>>());
            } else {
                f.set("anomaly_score", Data::Num(score));
                f.set("anomaly", Data::Bool(flag.into_iter().map(Some).collect()));
            }
        }
        "validate" => {
            let schema = step.get("schema").cloned().unwrap_or_else(|| checks::infer_schema(&f));
            let (ok, found) = checks::validate(&f, &schema)?;
            report.insert("invalid_rows", ok.iter().filter(|b| !**b).count());
            report.insert("violations", found);
            match s(step, "action").as_str() {
                "drop" => f = f.filter(&ok),
                "fail" if ok.iter().any(|b| !b) => bail!("{} rows break the schema", ok.iter().filter(|b| !**b).count()),
                "fail" => {}
                _ => f.set("valid", Data::Bool(ok.into_iter().map(Some).collect())),
            }
        }
        "parse_units" => {
            let to = s(step, "to");
            let default = s(step, "default");
            let mut bad = 0usize;
            for c in cols(step, None) {
                let t = f.col(&c)?.data.to_text();
                let v: Vec<f64> = t.iter().map(|x| match x {
                    None => f64::NAN,
                    Some(x) => checks::convert(x, &to, &default).unwrap_or_else(|| {
                        bad += 1;
                        f64::NAN
                    }),
                }).collect();
                let name = { let a = s(step, "as"); if a.is_empty() { c.clone() } else { a } };
                f.set(&name, Data::Num(v));
            }
            report.insert("unparsed", bad);
        }
        "relabel" => {
            let c = s(step, "column");
            let fixes = step.get("fixes").and_then(Json::as_array).unwrap_or(&[]);
            let mut done = 0usize;
            let col = f.col_mut(&c)?;
            for fx in fixes {
                let row = fx.get("row").and_then(Json::as_f64).unwrap_or(-1.0);
                if row < env.offset as f64 {
                    continue;
                }
                let i = (row as u64 - env.offset) as usize;
                if i >= n0 {
                    continue;
                }
                let to = fx.get("to").cloned().unwrap_or(Json::Null);
                match &mut col.data {
                    Data::Str(v) => v[i] = to.as_str().map(String::from).or_else(|| (!to.is_null()).then(|| to.to_compact())),
                    Data::Num(v) => v[i] = to.as_f64().or_else(|| to.as_str().and_then(|t| t.parse().ok())).unwrap_or(f64::NAN),
                    Data::Bool(v) => v[i] = to.as_bool(),
                    Data::Time(v) => v[i] = to.as_str().and_then(|t| super::frame::parse_time(t, false)).unwrap_or(f64::NAN),
                }
                done += 1;
            }
            report.insert("fixed", done);
        }
        "embed_dedup" => {
            let c = s(step, "column");
            let model = s(step, "model");
            if model.is_empty() {
                bail!("Embedding near-duplicates need \"model\" (an encoder folder or file)");
            }
            let images = step.get("images").and_then(Json::as_bool).unwrap_or(false);
            let items: Vec<String> = f.col(&c)?.data.to_text().into_iter().map(|x| {
                let x = x.unwrap_or_default();
                if images { resolve(env.base, &x).display().to_string() } else { x }
            }).collect();
            let vecs = media::embed(&resolve(env.base, &model), &items, images)?;
            let first = cosine_groups(&vecs, num(step, "threshold", 0.95) as f32);
            let dup: Vec<bool> = first.iter().map(Option::is_some).collect();
            report.insert("duplicates", dup.iter().filter(|d| **d).count());
            if s(step, "action") == "flag" {
                f.set("embedding_duplicate_of", Data::Num(first.iter().map(|x| x.map_or(f64::NAN, |v| v as f64)).collect()));
            } else {
                f = f.filter(&dup.iter().map(|d| !d).collect::<Vec<_>>());
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(f))
}

/// For each vector, the first earlier vector with cosine similarity ≥ `threshold` (None if it is
/// the first of its group).
pub fn cosine_groups(v: &[Vec<f32>], threshold: f32) -> Vec<Option<usize>> {
    let unit: Vec<Vec<f32>> = v.iter().map(|x| {
        let n = x.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-12);
        x.iter().map(|a| a / n).collect()
    }).collect();
    let mut first: Vec<Option<usize>> = vec![None; v.len()];
    let mut heads: Vec<usize> = Vec::new();
    for i in 0..unit.len() {
        for &h in &heads {
            if unit[i].iter().zip(&unit[h]).map(|(a, b)| a * b).sum::<f32>() >= threshold {
                first[i] = Some(h);
                break;
            }
        }
        if first[i].is_none() {
            heads.push(i);
        }
    }
    first
}

/// Rows the label review queue should show: label_issue rows with their suggestion.
pub fn review_queue(f: &Frame, label: &str, limit: usize) -> Json {
    let (Ok(flag), Ok(sug), Ok(lab)) = (f.col("label_issue"), f.col("suggested_label"), f.col(label)) else {
        return Json::Array(Vec::new());
    };
    Json::Array(
        (0..f.rows())
            .filter(|&i| matches!(flag.data.cell(i), super::frame::Cell::Bool(true)))
            .take(limit)
            .map(|i| crate::obj! {"row" => i, "label" => lab.data.cell(i).text(), "suggested" => sug.data.cell(i).text()})
            .collect(),
    )
}
