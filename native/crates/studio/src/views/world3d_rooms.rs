//! Rooms inside the 3-D world (round three): every walk-inside part is a real room in the
//! connected world, built from the owning view's own data code:
//! - Weight rooms: `f3d_mri::scan` of every block matrix (terrain + 6σ outliers), exact singular
//!   values (`analysis::linalg::singular_values`) of the focus block, block-absmax round-trip
//!   error at 8 and 4 bits from the stored values (format from `core::layout`), the hot-swapped
//!   LoRA delta ‖scale·B·A‖ (`linear::adapters`), the focus block's strongest MLP neurons with the
//!   tokens they read (embedding · up row) and write (down column · output head), and a 16×16
//!   patch of raw weights (the nearest level of detail).
//! - Training wing: the stored loss landscape (`loss-landscape` results, Loss landscape view), the
//!   last training run's loss curve (`train` results) and checkpoint drift (`analysis::timeline`,
//!   the Time machine's code).
//! - Datasets cloud: the stored per-row loss (`dataset_loss` results, Datasets view), placed by a
//!   3-D PCA of each row's mean token embedding.
//! - File building: `core::layout::build` (Architecture map's data), one floor per layer.
//! - Features and probes: the newest SAE saved by Features (`engine::sae::Sae::open`), decoder
//!   directions by PCA, lit by the walk prompt's activations; probe results on the layer tower.
//! - Agent-lab network: the newest pipeline run (`pipeline` results): its blocks and edges.
//! - Multi-model hall: `ctx.sessions` (the Models view's extra sessions).
//! - Recordings: `recordings::all()` as ghosts on `ws.clock`.

use std::path::{Path, PathBuf};

use modeldive_core::Json;
use modeldive_engine::linear::Linear;
use modeldive_engine::train::llm::{linear_of, ROLES};
use modeldive_ui::canvas::Color;
use modeldive_ui::Theme;

use super::f3d::{mix, rgb};
use super::f3d_mri::{scan, Scan};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick};
use crate::Engine;

/// Rooms: (name, floor centre x, z). Doors stand beside the walk at the same z.
pub const ROOMS: [(&str, f32, f32); 8] = [
    (mark("Weight rooms"), 9.0, -3.0),
    (mark("Training wing"), -9.0, -3.0),
    (mark("Datasets cloud"), -9.0, 3.5),
    (mark("File building"), 9.0, 5.0),
    (mark("Features and probes"), -9.0, -10.0),
    (mark("Agent-lab network"), 9.0, -24.0),
    (mark("Multi-model hall"), -9.0, -17.0),
    (mark("Recordings"), 0.0, 6.0),
];

// ---------------------------------------------------------------------------------------------
// Data

/// One block matrix.
#[derive(Clone, Debug, Default)]
pub struct Mat {
    pub layer: usize,
    pub role: &'static str,
    pub scan: Scan,
    /// Stored format (layout dtype, e.g. BF16, Q4_K) and bits per weight as stored.
    pub dtype: String,
    pub bits: f32,
    /// Block-32 absmax round-trip error relative to the RMS, at 8 and 4 bits (64 sampled rows).
    pub q8: f32,
    pub q4: f32,
    /// ‖scale·B·A‖_F / ‖W‖_F of an installed adapter.
    pub lora: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct Neuron {
    pub index: usize,
    pub norm: f32,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Weights {
    pub mats: Vec<Mat>,
    pub focus: usize,
    /// Singular values (descending, ≤ 96 kept) per role of the focus block; `true` when rows were sampled.
    pub spectra: Vec<(&'static str, Vec<f32>, bool)>,
    pub neurons: Vec<Neuron>,
    /// 16×16 raw weights of the focus block's down matrix around its largest |w|, and where.
    pub patch: Vec<f32>,
    pub patch_at: (usize, usize),
}

fn quant_err(row: &[f32], bits: u32) -> f64 {
    let qmax = ((1u32 << (bits - 1)) - 1) as f32;
    let mut e = 0f64;
    for b in row.chunks(32) {
        let a = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
        let s = a / qmax;
        for v in b {
            let q = (v / s).round().clamp(-qmax, qmax) * s;
            e += ((q - v) as f64).powi(2);
        }
    }
    e
}

/// The file stores this matrix in a quantised format (so it is not itself a high-precision original).
pub fn stored_quantised(dtype: &str, bits: f32) -> bool {
    let d = dtype.to_ascii_uppercase();
    d.starts_with('Q') || d.starts_with("IQ") || d.starts_with("TQ") || d.contains("MXFP") || d.contains("NF4") || (d.is_empty() && bits < 9.0)
}

fn lora_norm(w: &Linear, fro: f64) -> Option<f32> {
    let map = modeldive_engine::linear::adapters()?;
    let d = map.get(&w.key())?;
    let r = d.r;
    let (rows, cols) = (w.rows, w.cols);
    let mut gb = vec![0f64; r * r];
    for i in 0..rows {
        let br = &d.b[i * r..(i + 1) * r];
        for a in 0..r {
            for b in 0..r {
                gb[a * r + b] += (br[a] * br[b]) as f64;
            }
        }
    }
    let mut s = 0f64;
    for a in 0..r {
        for b in 0..r {
            let ga: f64 = (0..cols).map(|c| (d.a[a * cols + c] * d.a[b * cols + c]) as f64).sum();
            s += gb[a * r + b] * ga;
        }
    }
    Some(((s.max(0.0).sqrt() * d.scale as f64) / fro.max(1e-12)) as f32)
}

fn dtype_of(layout: Option<&modeldive_core::layout::Layout>, w: &Linear) -> String {
    let (Some(l), Some(tag)) = (layout, w.tag.as_deref()) else { return String::new() };
    l.tensors.iter().find(|t| t.name == tag).map(|t| t.dtype.clone()).unwrap_or_default()
}

/// Top `k` tokens a direction in the residual space points to through `w` (the output head or the
/// embedding table).
pub fn top_tokens(e: &Engine, w: &Linear, dir: &[f32], k: usize) -> Vec<String> {
    if dir.len() != w.cols {
        return Vec::new();
    }
    let s = w.forward(dir, 1);
    let mut idx: Vec<usize> = (0..s.len()).collect();
    idx.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    idx.into_iter().take(k).map(|i| e.tokenizer.decode(&[i as u32], false).trim().to_string()).collect()
}

fn decode(w: &Linear, max_rows: usize) -> (Vec<f32>, usize, bool) {
    let step = w.rows.div_ceil(max_rows).max(1);
    let mut out = Vec::new();
    let mut r = vec![0f32; w.cols];
    let mut n = 0;
    for i in (0..w.rows).step_by(step) {
        w.row(i, &mut r);
        out.extend_from_slice(&r);
        n += 1;
    }
    (out, n, step > 1)
}

/// Everything the weight rooms show. `progress(fraction)` is called per block.
pub fn weights(e: &Engine, layout: Option<&modeldive_core::layout::Layout>, focus: usize, progress: &dyn Fn(f32) -> bool) -> Weights {
    let m = &e.model;
    let layers = m.layers();
    let focus = focus.min(layers.saturating_sub(1));
    let mut out = Weights { focus, ..Default::default() };
    for l in 0..layers {
        if !progress(l as f32 / layers.max(1) as f32) {
            return out;
        }
        let mats: Vec<(&'static str, &Linear)> = ROLES.iter().filter_map(|r| Some((r.short(), linear_of(m, l, *r)?))).filter(|(_, w)| w.rows > 0).collect();
        let got: Vec<Mat> = std::thread::scope(|s| {
            let hs: Vec<_> = mats
                .iter()
                .map(|(n, w)| {
                    s.spawn(move || {
                        let sc = scan(n, w);
                        let step = w.rows.div_ceil(64).max(1);
                        let mut row = vec![0f32; w.cols];
                        let (mut e8, mut e4, mut ss) = (0f64, 0f64, 0f64);
                        for r in (0..w.rows).step_by(step) {
                            w.row(r, &mut row);
                            e8 += quant_err(&row, 8);
                            e4 += quant_err(&row, 4);
                            ss += row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
                        }
                        let bits = (w.bytes() as f64 * 8.0 / (w.rows * w.cols).max(1) as f64) as f32;
                        Mat { layer: l, role: n, lora: lora_norm(w, sc.frobenius), dtype: dtype_of(layout, w), bits, q8: (e8 / ss.max(1e-30)).sqrt() as f32, q4: (e4 / ss.max(1e-30)).sqrt() as f32, scan: sc }
                    })
                })
                .collect();
            hs.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        out.mats.extend(got);
        if l == focus {
            bay(e, l, &mut out);
        }
    }
    out
}

/// The inspection bay of block `l` (spectra, top neurons, raw-weight patch) into `out`, which
/// becomes focused on `l`. Run for the focus block at first, then for whichever block the
/// visitor walks up to (level of detail on approach).
pub fn bay(e: &Engine, l: usize, out: &mut Weights) {
    let m = &e.model;
    let l = l.min(m.layers().saturating_sub(1));
    let mats: Vec<(&'static str, &Linear)> = ROLES.iter().filter_map(|r| Some((r.short(), linear_of(m, l, *r)?))).filter(|(_, w)| w.rows > 0).collect();
    out.focus = l;
    out.patch.clear();
    {
        {
            let sv: Vec<(&'static str, Vec<f32>, bool)> = std::thread::scope(|s| {
                let hs: Vec<_> = mats
                    .iter()
                    .map(|(n, w)| {
                        s.spawn(move || {
                            let (a, rows, sampled) = decode(w, 2048);
                            // Sampled rows: rescale so the values estimate the full matrix's.
                            let k = (w.rows as f64 / rows.max(1) as f64).sqrt();
                            let v = modeldive_analysis::linalg::singular_values(&a, rows, w.cols);
                            (*n, v.iter().take(96).map(|x| (x * k) as f32).collect(), sampled)
                        })
                    })
                    .collect();
                hs.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            out.spectra = sv;
            out.neurons = neurons(e, l);
            if let Some(d) = linear_of(m, l, ROLES[6]) {
                out.patch_at = hottest(d);
                let (r0, c0) = out.patch_at;
                let mut row = vec![0f32; d.cols];
                for r in r0..(r0 + 16).min(d.rows) {
                    d.row(r, &mut row);
                    out.patch.extend((c0..c0 + 16).map(|c| row.get(c).copied().unwrap_or(0.0)));
                }
            }
        }
    }
}

/// Top-left corner of the 16×16 patch holding the largest |w| (sampled rows ≤ 4096).
fn hottest(w: &Linear) -> (usize, usize) {
    let step = w.rows.div_ceil(4096).max(1);
    let mut row = vec![0f32; w.cols];
    let (mut best, mut at) = (0f32, (0, 0));
    for r in (0..w.rows).step_by(step) {
        w.row(r, &mut row);
        for (c, v) in row.iter().enumerate() {
            if v.abs() > best {
                best = v.abs();
                at = (r, c);
            }
        }
    }
    (at.0.saturating_sub(8).min(w.rows.saturating_sub(16)), at.1.saturating_sub(8).min(w.cols.saturating_sub(16)))
}

/// The six MLP neurons of block `l` with the largest up-row norm, with what they read and write.
pub fn neurons(e: &Engine, l: usize) -> Vec<Neuron> {
    let m = &e.model;
    let (Some(up), Some(down)) = (linear_of(m, l, ROLES[5]), linear_of(m, l, ROLES[6])) else { return Vec::new() };
    let mut row = vec![0f32; up.cols];
    let mut norms: Vec<(usize, f32)> = (0..up.rows)
        .map(|j| {
            up.row(j, &mut row);
            (j, row.iter().map(|v| v * v).sum::<f32>().sqrt())
        })
        .collect();
    norms.sort_by(|a, b| b.1.total_cmp(&a.1));
    norms.truncate(6);
    // Down columns for those neurons in one pass over the rows.
    let mut cols = vec![vec![0f32; down.rows]; norms.len()];
    let mut dr = vec![0f32; down.cols];
    for r in 0..down.rows {
        down.row(r, &mut dr);
        for (k, (j, _)) in norms.iter().enumerate() {
            cols[k][r] = dr.get(*j).copied().unwrap_or(0.0);
        }
    }
    let head = m.head.as_ref().unwrap_or(&m.embed);
    norms
        .iter()
        .zip(cols)
        .map(|((j, n), col)| {
            up.row(*j, &mut row);
            Neuron { index: *j, norm: *n, reads: top_tokens(e, &m.embed, &row, 3), writes: top_tokens(e, head, &col, 3) }
        })
        .collect()
}

/// Training wing data.
#[derive(Clone, Debug, Default)]
pub struct Training {
    pub land: Vec<(f32, f32, f64)>,
    pub land_title: String,
    pub curve: Vec<(f64, f64)>,
    pub curve_title: String,
    pub folder: String,
    /// (label, step, drift from the first, step from the previous, top 3 moved tensors)
    pub drift: Vec<(String, u64, f64, f64, Vec<(String, f64)>)>,
    /// Checkpoints projected onto the landscape's own two directions: (label, step, α, β).
    pub ck_path: Vec<(String, u64, f32, f32, f32)>,
    /// Why the optimiser path is not projected (empty when it is).
    pub ck_note: String,
}

fn newest(kind: &str, model: &str) -> Option<crate::results::Record> {
    let all = crate::results::load(kind);
    all.iter().rev().find(|r| r.model == model).or(all.last()).cloned()
}

pub fn training(model: &str, folder: Option<&str>) -> Training {
    let mut t = Training::default();
    if let Some(r) = newest("loss-landscape", model) {
        t.land_title = r.title.clone();
        for p in r.detail.get("points").and_then(Json::as_array).unwrap_or_default() {
            let v: Vec<f64> = p.as_array().unwrap_or_default().iter().filter_map(Json::as_f64).collect();
            if v.len() == 3 {
                t.land.push((v[0] as f32, v[1] as f32, v[2]));
            }
        }
    }
    let land = newest("loss-landscape", model);
    let train = newest("train", model);
    if let Some(r) = &train {
        t.curve_title = r.title.clone();
        for p in r.detail.get("loss").and_then(Json::as_array).unwrap_or_default() {
            let v: Vec<f64> = p.as_array().unwrap_or_default().iter().filter_map(Json::as_f64).collect();
            if v.len() == 2 && v[1].is_finite() {
                t.curve.push((v[0], v[1]));
            }
        }
    }
    let guess = train.as_ref().and_then(|r| r.detail.get("recipe")).and_then(|j| ["output", "output_dir", "out"].iter().find_map(|k| j.get(k).and_then(Json::as_str).map(String::from)));
    let Some(f) = folder.map(String::from).or(guess) else { return t };
    use modeldive_analysis::timeline as tl;
    let dir = tl::run_folder(Path::new(f.trim()));
    let list = tl::checkpoints(&dir);
    t.folder = dir.display().to_string();
    // The optimiser's real path: every checkpoint projected onto the landscape's two directions
    // (rebuilt from the recorded seed around the recorded weights).
    let lp = land.as_ref().and_then(|r| Some((r.detail.get("path")?.as_str()?.to_string(), r.detail.get("seed")?.as_i64()?, r.detail.get("mode")?.as_str()? == "full")));
    let along = land.as_ref().and_then(|r| r.detail.get("run")).and_then(Json::as_str).map(String::from);
    match lp {
        Some((p, seed, true)) if !list.is_empty() => {
            let paths: Vec<PathBuf> = list.iter().map(|c| c.path.clone()).collect();
            match super::f3d_land::project_onto(&p, seed as u64, along.as_deref(), &paths) {
                Ok(ab) => {
                    let off = ab.iter().map(|x| x.2).fold(0f32, f32::max);
                    t.ck_path = list.iter().zip(ab).map(|(c, (a, b, o))| (c.label.clone(), c.step, a, b, o)).collect();
                    // Random directions in a big weight space are almost orthogonal to the run: the
                    // checkpoints then all land near the centre and the surface height is not their loss.
                    if off > 0.5 {
                        t.ck_note = trf("Up to {}% of each checkpoint's change lies off this landscape's plane, so the surface there is not its loss: map the landscape along the run (Loss landscape, training run folder) to put the path on it", &[&format!("{:.0}", off * 100.0)]);
                    }
                }
                Err(e) => t.ck_note = e,
            }
        }
        Some((_, _, false)) => t.ck_note = tr("The landscape was mapped on a LoRA adapter: checkpoints are not projected on it"),
        None if land.is_some() => t.ck_note = tr("The landscape was saved before its directions were recorded: map it again to project the checkpoints"),
        _ => {}
    }
    if list.len() >= 2 {
        let progress = modeldive_analysis::Progress::new();
        let _ = tl::run(&list, 0, &progress, &mut |pt| {
            let mut top: Vec<(String, f64)> = pt.tensors.iter().map(|x| (x.0.clone(), x.2)).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            top.truncate(3);
            t.drift.push((pt.checkpoint.label.clone(), pt.checkpoint.step, pt.drift, pt.step, top));
            t.drift.len() < 24
        });
    }
    t
}

/// Datasets cloud rows: (text, nll per token, tokens, PCA position).
#[derive(Clone, Debug, Default)]
pub struct Cloud {
    pub title: String,
    pub rows: Vec<(String, f64, usize, [f32; 3])>,
}

/// First three principal components (power iteration with deflation) of `n` rows of width `d`.
pub fn pca3(x: &[f32], n: usize, d: usize) -> Vec<[f32; 3]> {
    let mut c = x.to_vec();
    for j in 0..d {
        let m = (0..n).map(|i| c[i * d + j]).sum::<f32>() / n.max(1) as f32;
        (0..n).for_each(|i| c[i * d + j] -= m);
    }
    let mut out = vec![[0f32; 3]; n];
    let mut comps: Vec<Vec<f32>> = Vec::new();
    for k in 0..3 {
        let mut v: Vec<f32> = (0..d).map(|j| ((j * 7 + k * 13) % 17) as f32 - 8.0).collect();
        for _ in 0..40 {
            let xv: Vec<f32> = (0..n).map(|i| c[i * d..(i + 1) * d].iter().zip(&v).map(|(a, b)| a * b).sum()).collect();
            let mut w = vec![0f32; d];
            for i in 0..n {
                for j in 0..d {
                    w[j] += c[i * d + j] * xv[i];
                }
            }
            for u in &comps {
                let p: f32 = w.iter().zip(u).map(|(a, b)| a * b).sum();
                w.iter_mut().zip(u).for_each(|(a, b)| *a -= p * b);
            }
            let nn = w.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-20);
            v = w.into_iter().map(|a| a / nn).collect();
        }
        for i in 0..n {
            out[i][k] = c[i * d..(i + 1) * d].iter().zip(&v).map(|(a, b)| a * b).sum();
        }
        comps.push(v);
    }
    // Per axis, scale so the 90th percentile of |x| is 1 (a few outliers do not squash the rest).
    let scale: Vec<f32> = (0..3)
        .map(|k| {
            let mut a: Vec<f32> = out.iter().map(|p| p[k].abs()).collect();
            a.sort_by(f32::total_cmp);
            a.get(a.len() * 9 / 10).copied().unwrap_or(1.0).max(1e-12)
        })
        .collect();
    out.iter().map(|p| [0, 1, 2].map(|k| (p[k] / scale[k]).clamp(-1.6, 1.6))).collect()
}

fn mean_embedding(e: &Engine, text: &str) -> Vec<f32> {
    let ids: Vec<u32> = e.tokenizer.encode(text).into_iter().take(64).collect();
    let d = e.model.embed.cols;
    let mut acc = vec![0f32; d];
    let mut r = vec![0f32; d];
    for &i in &ids {
        e.model.embed.row((i as usize).min(e.model.embed.rows - 1), &mut r);
        acc.iter_mut().zip(&r).for_each(|(a, b)| *a += b);
    }
    acc.iter_mut().for_each(|a| *a /= ids.len().max(1) as f32);
    acc
}

pub fn cloud(e: &Engine, model: &str) -> Cloud {
    let Some(r) = newest("dataset_loss", model) else { return Cloud::default() };
    let rows: Vec<(String, f64, usize)> = r.detail.get("loss").and_then(Json::as_array).unwrap_or_default().iter().take(600).filter_map(|j| Some((j.get("text")?.as_str()?.to_string(), j.get("nll")?.as_f64()?, j.get("tokens").and_then(Json::as_i64).unwrap_or(0) as usize))).collect();
    let title = r.detail.get("dataset").and_then(Json::as_str).and_then(|d| d.rsplit('/').next()).map(String::from).unwrap_or(r.title.clone());
    if rows.len() < 3 {
        return Cloud { title, rows: Vec::new() };
    }
    let d = e.model.embed.cols;
    let x: Vec<f32> = rows.iter().flat_map(|(t, _, _)| mean_embedding(e, t)).collect();
    let p = pca3(&x, rows.len(), d);
    Cloud { title, rows: rows.into_iter().zip(p).map(|((t, l, n), p)| (t, l, n, p)).collect() }
}

/// Features and probes.
#[derive(Clone, Debug, Default)]
pub struct Features {
    pub sae: String,
    pub layer: Option<usize>,
    /// (feature, PCA position, decoder norm, activation on the walk prompt's last token, top tokens)
    pub feats: Vec<(usize, [f32; 3], f32, f32, Vec<String>)>,
    /// (property, best layer, held-out accuracy, low, high, control)
    pub probes: Vec<(String, usize, f64, f64, f64, f64)>,
    /// Per probe (same order), its stored direction's place among the features (cosine-weighted
    /// mean of the most aligned features' places) and the tokens it points to; None for probes
    /// saved before directions were stored.
    pub probe_dirs: Vec<Option<([f32; 3], f32, Vec<String>)>>,
}

fn newest_sae(model: &str) -> Option<PathBuf> {
    let dir = super::interp_features::interp_dir().join("sae");
    let mut v: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir).ok()?.flatten().filter(|e| e.path().is_dir()).filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).collect();
    v.sort();
    let mine = v.iter().rev().find(|(_, p)| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(model))).cloned();
    mine.or(v.last().cloned()).map(|x| x.1)
}

pub fn features(e: &Engine, model: &str, prompt: &str) -> Features {
    let mut f = Features::default();
    let mut dirs: Vec<Vec<f32>> = Vec::new();
    for r in crate::results::load("probe").iter().filter(|r| r.model == model).rev().take(12) {
        let g = |k: &str| r.metric(k).unwrap_or(f64::NAN);
        if f.probes.iter().any(|p| p.0 == r.title && p.1 == g("best layer").max(0.0) as usize) {
            continue;
        }
        f.probes.push((r.title.clone(), g("best layer").max(0.0) as usize, g("held-out accuracy"), g("interval low"), g("interval high"), g("control accuracy")));
        let dir: Vec<f32> = r.detail.get("direction").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect()).unwrap_or_default();
        dirs.push(dir);
    }
    let head = e.model.head.as_ref().unwrap_or(&e.model.embed);
    // Tokens each stored direction points to (filled in again below with a place once the SAE is read).
    f.probe_dirs = dirs.iter().map(|d| (d.len() == e.model.hidden).then(|| ([0.0; 3], 0.0, top_tokens(e, head, d, 3)))).collect();
    let Some(path) = newest_sae(model) else { return f };
    let Ok(sae) = modeldive_engine::sae::Sae::open(&path) else { return f };
    if sae.d_in != e.model.hidden {
        return f;
    }
    f.sae = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    f.layer = sae.hook.steer_layer();
    // The walk prompt's activations at the SAE's hook (last token).
    let ids: Vec<u32> = e.tokenizer.with_start(e.tokenizer.encode(prompt)).into_iter().take(48).collect();
    let mut acts = vec![0f32; sae.d_sae];
    if !ids.is_empty() {
        let mut cache = e.model.new_cache();
        let mut t = modeldive_engine::model::Trace::default();
        if e.model.forward(&ids, &mut cache, &modeldive_engine::model::Controls::default(), sae.hook.record(), &mut t).is_ok() {
            if let Some(x) = sae.hook.read(&t) {
                let n = ids.len();
                let d = sae.d_in;
                if x.len() >= n * d {
                    acts = sae.encode(&x[(n - 1) * d..n * d], 1);
                }
            }
        }
    }
    // Up to 1024 features: the active ones first, then by decoder norm.
    let d = sae.d_in;
    let mut order: Vec<usize> = (0..sae.d_sae).collect();
    let norm = |j: usize| sae.direction(j).iter().map(|v| v * v).sum::<f32>().sqrt();
    order.sort_by(|a, b| (acts[*b] > 0.0).cmp(&(acts[*a] > 0.0)).then(norm(*b).total_cmp(&norm(*a))));
    order.truncate(1024);
    let x: Vec<f32> = order.iter().flat_map(|&j| sae.direction(j).to_vec()).collect();
    let p = pca3(&x, order.len(), d);
    let head = e.model.head.as_ref().unwrap_or(&e.model.embed);
    for (k, &j) in order.iter().enumerate() {
        let toks = if k < 48 { top_tokens(e, head, sae.direction(j), 3) } else { Vec::new() };
        f.feats.push((j, p[k], norm(j), acts[j], toks));
    }
    // Place each probe direction among the features: mean of the 8 most aligned features' places.
    for (k, d) in dirs.iter().enumerate() {
        let Some(Some(pd)) = f.probe_dirs.get_mut(k) else { continue };
        let dn = d.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        let mut cs: Vec<(usize, f32)> = order.iter().enumerate().map(|(i, &j)| (i, d.iter().zip(sae.direction(j)).map(|(a, b)| a * b).sum::<f32>() / (dn * norm(j).max(1e-12)))).collect();
        cs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top: Vec<(usize, f32)> = cs.into_iter().take(8).filter(|x| x.1 > 0.0).collect();
        let w: f32 = top.iter().map(|x| x.1).sum::<f32>().max(1e-12);
        pd.0 = [0, 1, 2].map(|c| top.iter().map(|(i, s)| p[*i][c] * s).sum::<f32>() / w);
        pd.1 = top.first().map_or(0.0, |x| x.1);
    }
    f
}

/// Agent-lab network: the newest pipeline run.
#[derive(Clone, Debug, Default)]
pub struct Network {
    pub title: String,
    /// (id, block, title, x, y, status, seconds, calls)
    pub nodes: Vec<(i64, String, String, f32, f32, String, f64, usize)>,
    pub edges: Vec<(i64, i64)>,
}

pub fn network(model: &str) -> Network {
    let Some(r) = newest("pipeline", model) else { return Network::default() };
    let mut n = Network { title: r.title.clone(), ..Default::default() };
    let p = r.detail.get("pipeline").cloned().unwrap_or(Json::Null);
    let blocks = r.detail.get("blocks").and_then(Json::as_array).unwrap_or_default();
    let calls = r.detail.get("calls").and_then(Json::as_array).unwrap_or_default();
    for j in p.get("nodes").and_then(Json::as_array).unwrap_or_default() {
        let id = j.get("id").and_then(Json::as_i64).unwrap_or(-1);
        let b = blocks.iter().find(|b| b.get("id").and_then(Json::as_i64) == Some(id));
        let st = b.and_then(|b| b.get("status")).and_then(Json::as_str).unwrap_or("idle").to_string();
        let secs = b.and_then(|b| b.get("seconds")).and_then(Json::as_f64).unwrap_or(0.0);
        let nc = calls.iter().filter(|c| c.get("node").and_then(Json::as_i64) == Some(id)).count();
        n.nodes.push((id, j.get("block").and_then(Json::as_str).unwrap_or("").into(), j.get("title").and_then(Json::as_str).unwrap_or("").into(), j.get("x").and_then(Json::as_f64).unwrap_or(0.0) as f32, j.get("y").and_then(Json::as_f64).unwrap_or(0.0) as f32, st, secs, nc));
    }
    for e in p.get("edges").and_then(Json::as_array).unwrap_or_default() {
        if let (Some(a), Some(b)) = (e.get("from").and_then(Json::as_i64), e.get("to").and_then(Json::as_i64)) {
            n.edges.push((a, b));
        }
    }
    n
}

/// Everything slow, gathered in the background after the walk.
#[derive(Clone, Debug, Default)]
pub struct RoomsData {
    pub weights: Option<Weights>,
    pub training: Option<Training>,
    pub cloud: Option<Cloud>,
    pub file: Option<std::sync::Arc<modeldive_core::layout::Layout>>,
    pub features: Option<Features>,
    pub network: Option<Network>,
    pub file_error: Option<String>,
}

/// Cheap, read each frame: model sessions, recordings and the clock.
#[derive(Clone, Debug, Default)]
pub struct Live {
    /// (name, status, bytes needed, layers, heads, tokens/s, text so far, model type)
    pub sessions: Vec<(String, String, u64, usize, usize, f64, String, String)>,
    /// (title, source, value name, values, steps, live)
    pub ghosts: Vec<(String, String, String, Vec<f64>, Vec<usize>, bool)>,
    pub clock: Option<usize>,
    pub open_model: String,
}

impl Live {
    pub fn read(ctx: &crate::Ctx) -> Live {
        let sessions = ctx
            .sessions
            .list
            .iter()
            .map(|s| {
                let l = s.snapshot();
                (s.name.clone(), format!("{:?}", s.status()), s.need, l.layers, l.heads, l.tokens_per_second, l.text.chars().rev().take(40).collect::<Vec<_>>().into_iter().rev().collect(), l.model_type.clone())
            })
            .collect();
        let ghosts = crate::recordings::all()
            .into_iter()
            .take(10)
            .filter_map(|r| {
                let name = r.value_names().into_iter().next()?;
                let vals: Vec<f64> = r.frames.iter().map(|f| f.values.iter().find(|v| v.0 == name).map_or(f64::NAN, |v| v.1)).collect();
                Some((r.title.clone(), r.source.clone(), name, vals, r.frames.iter().map(|f| f.step).collect(), r.live))
            })
            .collect();
        Live { sessions, ghosts, clock: ctx.ws.clock.step, open_model: super::f3d::model_name(ctx) }
    }
    /// A short key: changes when what the rooms show changes.
    pub fn key(&self) -> String {
        format!("{}:{}:{:?}:{}", self.sessions.len(), self.sessions.iter().map(|s| s.1.len() + s.6.len()).sum::<usize>(), self.clock, self.ghosts.iter().map(|g| g.3.len()).sum::<usize>())
    }
}

// ---------------------------------------------------------------------------------------------
// Scene

fn sign(id: &str, p: [f32; 3], text: String, th: &Theme) -> Node {
    Node::sphere(id.to_string(), "sign", p, 0.006, rgb(th.muted)).label(text)
}

fn section(id: String, p: [f32; 3], text: String, th: &Theme) -> Node {
    Node::sphere(id, "section", p, 0.005, rgb(th.ink2)).label(text)
}

fn floor(id: &str, c: [f32; 2], w: f32, d: f32, th: &Theme) -> Node {
    Node::cube(id.to_string(), "floor", [c[0], -0.005, c[1]], [w / 2.0, 0.004, d / 2.0], rgb(th.surface)).alpha(0.5)
}

fn short(s: &str, n: usize) -> String {
    super::f3d::short(s, n)
}

/// Legend of a room: (colour, what it means).
pub fn legend(room: usize, th: &Theme) -> Vec<(Color, String)> {
    let s = |v: f32| th.sequential(v);
    match room {
        0 => vec![(s(0.1), tr("Tile height and colour: mean |w| of that part of the matrix")), (th.critical, tr("Red needle: share of weights beyond 6σ")), (th.series, tr("Bars: simulated error at 8 / 4 bits (% of RMS); hover for what it is measured against")), (th.palette[4], tr("Ring: LoRA delta size")), (s(0.8), tr("Bay: singular values, neurons, raw weights of the block you walk up to"))],
        1 => vec![(s(0.2), tr("Surface: loss around the trained weights (two random directions)")), (th.series, tr("Path: training loss by step")), (th.palette[3], tr("Pillars: checkpoint drift from the first"))],
        2 => vec![(s(0.9), tr("Height and colour: loss per token of the row")), (th.muted, tr("Position: 3-D PCA of the row's mean token embedding"))],
        3 => vec![(th.muted, tr("Floor per layer; room width: bytes")), (th.palette[0], tr("Attention")), (th.palette[1], tr("Feed-forward")), (th.palette[2], tr("Layer norm")), (th.palette[3], tr("Embeddings")), (th.palette[5], tr("Other"))],
        4 => vec![(th.selection, tr("Lit: feature active on the walk prompt")), (s(0.4), tr("Size: decoder norm; position: PCA of decoder directions")), (th.series, tr("Beams: probe accuracy at its best layer"))],
        5 => vec![(th.series, tr("Done")), (th.selection, tr("Failed or skipped")), (th.muted, tr("Height: seconds; edges: data flow"))],
        6 => vec![(th.series, tr("Pedestal height: memory needed; rings: layers"))],
        _ => vec![(th.series, tr("Trail: a recording's first value over its frames")), (th.selection, tr("Ghost: the frame at the shared clock"))],
    }
}

/// Doors beside the walk, one per room, with a path to it.
pub fn doors(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme) {
    for (k, (name, x, z)) in ROOMS.iter().enumerate() {
        let dx = if *x > 0.5 { 1.2 } else if *x < -0.5 { -1.2 } else { 0.0 };
        let dz = if dx == 0.0 { 1.0 } else { *z };
        let id = format!("door:{k}");
        let mut n = Node::cube(id.clone(), "portal", [dx, 0.3, dz], [0.07, 0.12, 0.007], rgb(th.palette[6])).alpha(0.6).info(trf("Door to the {} (inside this world)", &[&crate::lang::tr_dyn(name)]));
        n.label = crate::lang::tr_dyn(name);
        nodes.push(n);
        nodes.push(Node::sphere(format!("R{k}"), "anchor", [*x, 0.02, *z], 0.004, rgb(th.muted)));
        edges.push(Edge::new(format!("path:{k}"), id, format!("R{k}"), 0.15, rgb(th.muted)));
    }
}

pub fn build(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme, d: &RoomsData, live: &Live, walk_layers: usize) {
    doors(nodes, edges, th);
    for (k, (name, x, z)) in ROOMS.iter().enumerate() {
        nodes.push(sign(&format!("sign:R{k}"), [*x, 1.2, *z + 1.6], crate::lang::tr_dyn(name), th));
    }
    weight_rooms(nodes, th, d.weights.as_ref());
    training_wing(nodes, edges, th, d.training.as_ref());
    datasets(nodes, th, d.cloud.as_ref());
    file_building(nodes, th, d.file.as_deref(), d.file_error.as_deref());
    features_room(nodes, edges, th, d.features.as_ref(), walk_layers);
    agent_lab(nodes, edges, th, d.network.as_ref());
    hall(nodes, th, live, walk_layers, d.file.as_ref().map_or(0, |l| l.total_bytes()));
    ghosts(nodes, edges, th, live);
    algo_subdoors(nodes, edges, th);
}

/// Clean 2×5 arcade of the 10 Algorithms data-structure rooms (`crate::algos::rooms()`) just
/// behind the Algorithms wing portal at `(1.6, -9.2)`. Double-clicking any door opens
/// Algorithms directly on that room's featured algorithm.
fn algo_subdoors(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme) {
    let rooms = crate::algos::rooms();
    if rooms.is_empty() {
        return;
    }
    let (ox, oz) = (4.8f32, -9.8f32);
    nodes.push(floor("Algo:floor", [ox, oz], 3.4, 2.0, th));
    nodes.push(sign("sign:Algo", [ox, 1.05, oz + 0.95], tr("Algorithms"), th));
    nodes.push(Node::sphere("Algo:hub", "anchor", [ox - 1.5, 0.02, -9.2], 0.004, rgb(th.muted)));
    if nodes.iter().any(|n| n.id == "portal:wing:Algorithms") {
        edges.push(Edge::new("path:algo-wing", "portal:wing:Algorithms", "Algo:hub", 0.15, rgb(th.muted)));
    }
    for (i, room) in rooms.iter().enumerate() {
        let col = i % 5;
        let row = i / 5;
        let x = ox - 1.2 + col as f32 * 0.6;
        let z = oz + 0.45 - row as f32 * 0.9;
        let target = room.featured.first().map(String::as_str).unwrap_or(room.id);
        let id = format!("portal:algo:{}:{target}", room.id);
        let title = crate::lang::tr_dyn(room.title);
        let featured = room.featured.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
        let info = if featured.is_empty() {
            format!("{title} ({}/{})", room.implemented, room.algorithms)
        } else {
            format!("{title} ({}/{}) · {featured}", room.implemented, room.algorithms)
        };
        let c = rgb(th.palette[i % th.palette.len()]);
        let mut n = Node::cube(id.clone(), "portal", [x, 0.28, z], [0.075, 0.11, 0.008], c).alpha(0.75).info(info);
        n.label = title;
        nodes.push(n);
        edges.push(Edge::new(format!("path:algo:{i}"), "Algo:hub", id, 0.12, rgb(th.muted)));
    }
}

fn waiting(nodes: &mut Vec<Node>, k: usize, text: String, th: &Theme) {
    let (_, x, z) = ROOMS[k];
    nodes.push(section(format!("R{k}:empty"), [x, 0.5, z], text, th));
}

/// The view that fills an empty room, per room (None: the room fills itself).
pub const RUN_IN: [Option<&str>; 8] = [None, Some("Loss landscape"), Some("Datasets"), None, Some("Probes"), Some("Agent lab"), None, Some("Live")];

/// An empty room: the reason, and a "run it now" button-pad that opens the view and runs it
/// (the `run_room` action, or press go on the pad).
fn empty(nodes: &mut Vec<Node>, k: usize, text: String, th: &Theme) {
    waiting(nodes, k, text, th);
    let Some(view) = RUN_IN[k] else { return };
    let (_, x, z) = ROOMS[k];
    let mut n = Node::cube(format!("run:R{k}"), "portal", [x, 0.25, z + 0.3], [0.12, 0.05, 0.02], rgb(th.selection)).alpha(0.85).info(trf("Run it now: opens {} and runs it, then come back for this room", &[&crate::lang::tr_dyn(view)]));
    n.label = trf("Run it now · {}", &[&crate::lang::tr_dyn(view)]);
    nodes.push(n);
}

fn weight_rooms(nodes: &mut Vec<Node>, th: &Theme, w: Option<&Weights>) {
    let (_, ox, oz) = ROOMS[0];
    let Some(w) = w else { return waiting(nodes, 0, tr("Scanning every matrix") + "…", th) };
    let layers = w.mats.iter().map(|m| m.layer + 1).max().unwrap_or(0);
    let gmax = w.mats.iter().map(|m| m.scan.mean_abs).fold(1e-12, f64::max) as f32;
    nodes.push(floor("R0:floor", [ox, oz - layers as f32 * 0.25 + 1.0], 3.6, layers as f32 * 0.5 + 2.5, th));
    let roles: Vec<&str> = ROLES.iter().map(|r| r.short()).collect();
    for (ri, r) in roles.iter().enumerate() {
        nodes.push(section(format!("W:role:{r}"), [ox + (ri as f32 - 3.0) * 0.45, 0.45, oz + 0.6], (*r).to_string(), th));
    }
    for m in &w.mats {
        let ri = roles.iter().position(|r| *r == m.role).unwrap_or(0);
        let (cx, cz) = (ox + (ri as f32 - 3.0) * 0.45, oz - m.layer as f32 * 0.5);
        let id = format!("W:L{}:{}", m.layer, m.role);
        if ri == 0 {
            nodes.push(section(format!("W:L{}", m.layer), [ox - 1.75, 0.2, cz], trf("Block {}", &[&m.layer]), th));
        }
        // 8×8 pooled terrain from the scan's grid.
        let (gr, gc) = m.scan.grid;
        for a in 0..8 {
            for b in 0..8 {
                let (r0, r1) = (a * gr / 8, ((a + 1) * gr / 8).max(a * gr / 8 + 1));
                let (c0, c1) = (b * gc / 8, ((b + 1) * gc / 8).max(b * gc / 8 + 1));
                let mut s = 0f32;
                let mut n = 0;
                for i in r0..r1.min(gr) {
                    for j in c0..c1.min(gc) {
                        s += m.scan.cells[i * gc + j];
                        n += 1;
                    }
                }
                let v = s / n.max(1) as f32 / gmax;
                let h = 0.005 + 0.09 * v;
                nodes.push(Node::cube(format!("{id}:c{a}.{b}"), "weight", [cx - 0.14 + b as f32 * 0.04, h / 2.0, cz - 0.14 + a as f32 * 0.04], [0.018, h / 2.0, 0.018], rgb(th.sequential(0.08 + 0.85 * v.min(1.0)))).pick(Pick { layer: Some(m.layer), ..Default::default() }).info(trf("{} block {}, rows {}–{}, cols {}–{}: mean |w| {}", &[&m.role, &m.layer, &(r0 * m.scan.rows / gr), &(r1 * m.scan.rows / gr), &(c0 * m.scan.cols / gc), &(c1 * m.scan.cols / gc), &format!("{:.4}", v * gmax)])));
            }
        }
        // Outliers: a needle, log-scaled share beyond 6σ.
        let o = m.scan.outliers;
        let h = if o > 0.0 { (0.04 * (o * 1e6).log10().max(0.2)) as f32 } else { 0.0 };
        if h > 0.0 {
            nodes.push(Node::cube(format!("{id}:out"), "outlier", [cx + 0.17, h / 2.0, cz + 0.17], [0.004, h / 2.0, 0.004], rgb(th.critical)).info(trf("{}: {} of weights beyond 6σ (max |w| {})", &[&m.role, &format!("{:.4}%", o * 100.0), &format!("{:.3}", m.scan.max_abs)])));
        }
        for (k, (bits, e)) in [(8, m.q8), (4, m.q4)].iter().enumerate() {
            let h = 0.004 + (*e).min(0.5) * 0.4;
            let basis = if stored_quantised(&m.dtype, m.bits) { tr("simulated on the already-quantised stored values: no higher-precision original in this file, so the stored format's own error is unknown") } else { tr("simulated against the stored values, which are the higher-precision reference") };
            nodes.push(Node::cube(format!("{id}:q{bits}"), "quant", [cx + 0.19, h / 2.0, cz - 0.12 + k as f32 * 0.03], [0.008, h / 2.0, 0.008], mix(th.series, th.selection, (*e * 4.0).min(1.0))).info(trf("{}: stored as {} ({} bits/weight); {}-bit block round trip error {}% of RMS ({})", &[&m.role, &if m.dtype.is_empty() { "?".into() } else { m.dtype.clone() }, &format!("{:.2}", m.bits), bits, &format!("{:.2}", e * 100.0), &basis])));
        }
        if let Some(l) = m.lora {
            nodes.push(Node::sphere(format!("{id}:lora"), "lora", [cx, 0.12, cz], 0.02 + l.min(1.0) * 0.1, rgb(th.palette[4])).alpha(0.5).info(trf("LoRA delta: {}% of ‖W‖", &[&format!("{:.3}", l * 100.0)])));
        }
        let mut s = section(id.clone(), [cx, 0.13, cz + 0.16], format!("{} {}×{} {}", m.role, m.scan.rows, m.scan.cols, m.dtype), th);
        s.kind = "item";
        s.info = trf("‖W‖ {}, σ {}, outliers {}", &[&format!("{:.1}", m.scan.frobenius), &format!("{:.4}", m.scan.std), &format!("{:.4}%", m.scan.outliers * 100.0)]);
        nodes.push(s);
    }
    // The inspection bay: the focus block in full detail.
    let (bx, bz) = (ox + 2.6, oz - w.focus as f32 * 0.5);
    nodes.push(section("W:bay".into(), [bx, 0.75, bz + 0.5], trf("Block {} up close", &[&w.focus]), th));
    for (k, (role, sv, sampled)) in w.spectra.iter().enumerate() {
        let top = sv.first().copied().unwrap_or(1.0).max(1e-9);
        let z = bz - k as f32 * 0.25;
        nodes.push(section(format!("W:sv:{role}"), [bx - 0.55, 0.25, z], trf("{} singular values{}", &[role, &if *sampled { tr(" (rows sampled)") } else { String::new() }]), th));
        for (i, v) in sv.iter().enumerate() {
            let h = 0.01 + 0.35 * v / top;
            nodes.push(Node::cube(format!("W:sv:{role}:{i}"), "spectrum", [bx - 0.4 + i as f32 * 0.009, h / 2.0, z], [0.004, h / 2.0, 0.02], rgb(th.sequential(0.2 + 0.75 * v / top))).info(format!("{role} σ{} = {v:.3}", i + 1)));
        }
    }
    let pm = w.patch.iter().fold(1e-12f32, |m, v| m.max(v.abs()));
    for (k, v) in w.patch.iter().enumerate() {
        let (a, b) = (k / 16, k % 16);
        let h = 0.004 + 0.08 * v.abs() / pm;
        let mut n = Node::cube(format!("W:patch:{k}"), "rawweight", [bx + 0.6 + b as f32 * 0.012, h / 2.0, bz + 0.3 - a as f32 * 0.012], [0.005, h / 2.0, 0.005], rgb(th.diverge[usize::from(*v >= 0.0)])).info(format!("down_proj[{}, {}] = {v:.5}", w.patch_at.0 + a, w.patch_at.1 + b));
        if k == 0 {
            n.label = trf("Raw weights at rows {}, cols {}", &[&w.patch_at.0, &w.patch_at.1]);
        }
        nodes.push(n);
    }
    for (k, n) in w.neurons.iter().enumerate() {
        let p = [bx + 0.7, 0.1 + k as f32 * 0.09, bz - 0.4];
        nodes.push(Node::sphere(format!("W:L{}:n{}", w.focus, n.index), "neuron", p, 0.012 + 0.002 * k as f32, rgb(th.palette[k % th.palette.len()])).label(trf("Neuron {}: reads {} → writes {}", &[&n.index, &n.reads.join(" "), &n.writes.join(" ")])).info(trf("Up row norm {}", &[&format!("{:.3}", n.norm)])));
    }
}

fn training_wing(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme, t: Option<&Training>) {
    let (_, ox, oz) = ROOMS[1];
    let Some(t) = t else { return waiting(nodes, 1, tr("Reading the training results") + "…", th) };
    nodes.push(floor("R1:floor", [ox, oz], 3.4, 3.4, th));
    if t.land.is_empty() && t.curve.is_empty() && t.drift.is_empty() {
        return empty(nodes, 1, tr("No training results yet: run Loss landscape, Train or Time machine"), th);
    }
    let (lo, hi) = t.land.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.2), b.max(p.2)));
    let amax = t.land.iter().fold(1e-9f32, |m, p| m.max(p.0.abs()).max(p.1.abs()));
    if !t.land.is_empty() {
        nodes.push(section("T:land".into(), [ox, 0.9, oz - 1.2], trf("Loss landscape: {} ({} – {})", &[&short(&t.land_title, 40), &format!("{lo:.3}"), &format!("{hi:.3}")]), th));
    }
    for (k, (a, b, l)) in t.land.iter().enumerate() {
        let v = ((l - lo) / (hi - lo).max(1e-9)) as f32;
        let h = 0.01 + 0.6 * v;
        nodes.push(Node::cube(format!("T:land:{k}"), "landscape", [ox + a / amax * 1.2, h / 2.0, oz + b / amax * 1.2], [0.03, h / 2.0, 0.03], rgb(th.sequential(0.1 + 0.85 * v))).info(trf("α {}, β {}: loss {}", &[&format!("{a:.3}"), &format!("{b:.3}"), &format!("{l:.4}")])));
    }
    // The optimiser's real path over the surface: checkpoints at their projected (α, β), height
    // read off the nearest landscape point.
    if !t.ck_path.is_empty() && !t.land.is_empty() {
        let mut prev: Option<String> = None;
        for (k, (label, step, a, b, off)) in t.ck_path.iter().enumerate() {
            let near = t.land.iter().min_by(|p, q| ((p.0 - a).powi(2) + (p.1 - b).powi(2)).total_cmp(&((q.0 - a).powi(2) + (q.1 - b).powi(2)))).map_or(lo, |p| p.2);
            let v = ((near - lo) / (hi - lo).max(1e-9)) as f32;
            let id = format!("T:opt:{k}");
            let inside = a.abs() <= amax * 1.05 && b.abs() <= amax * 1.05;
            let mut nd = Node::sphere(id.clone(), "path", [ox + a.clamp(-amax, amax) / amax * 1.2, 0.04 + 0.6 * v, oz + b.clamp(-amax, amax) / amax * 1.2], 0.022, rgb(th.selection)).info(trf("{} (step {}): α {}, β {} on the landscape's own directions; surface loss there {}{}", &[label, step, &format!("{a:.3}"), &format!("{b:.3}"), &format!("{near:.4}"), &if inside { String::new() } else { tr(" (outside the mapped square: drawn at its edge)") }]));
            nd.info = format!("{}\n{}", nd.info, trf("{}% of its change from the centre lies off the plane", &[&format!("{:.0}", off * 100.0)]));
            nd.label = label.clone();
            nodes.push(nd);
            if let Some(p) = prev.replace(id.clone()) {
                edges.push(Edge::new(format!("T:oe:{k}"), p, id, 0.9, rgb(th.selection)));
            }
        }
    }
    if !t.ck_note.is_empty() {
        nodes.push(section("T:cknote".into(), [ox, 0.95, oz + 1.3], short(&t.ck_note, 90), th).info(t.ck_note.clone()));
    }
    // The logged loss by step (layout only: not projected), spiralling in to the landscape's centre (the
    // trained weights). The path's angle is only a layout; the height is the real loss.
    if !t.curve.is_empty() {
        let (clo, chi) = t.curve.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
        let n = t.curve.len();
        let step = n.div_ceil(200).max(1);
        let mut prev: Option<String> = None;
        for (k, (s, l)) in t.curve.iter().enumerate().step_by(step) {
            let f = 1.0 - k as f32 / n as f32;
            let ang = k as f32 / n as f32 * 9.0;
            let v = ((l - clo) / (chi - clo).max(1e-9)) as f32;
            let id = format!("T:path:{k}");
            let mut nd = Node::sphere(id.clone(), "path", [ox + f * 1.3 * ang.cos(), 0.05 + 0.65 * v, oz + f * 1.3 * ang.sin()], 0.01, rgb(th.series)).info(trf("Step {}: loss {}", &[&(*s as u64), &format!("{l:.4}")]));
            if k == 0 || k + step >= n {
                nd.label = trf("Step {}: loss {}", &[&(*s as u64), &format!("{l:.3}")]);
            }
            nodes.push(nd);
            if let Some(p) = prev.replace(id.clone()) {
                edges.push(Edge::new(format!("T:pe:{k}"), p, id, 0.3, rgb(th.series)));
            }
        }
        nodes.push(section("T:curve".into(), [ox + 1.4, 0.9, oz], trf("Training run: {}", &[&short(&t.curve_title, 40)]), th));
    }
    let dmax = t.drift.iter().fold(1e-12f64, |m, d| m.max(d.2));
    for (k, (label, step, drift, st, top)) in t.drift.iter().enumerate() {
        let h = 0.02 + 0.8 * (*drift / dmax) as f32;
        let p = [ox - 1.6, h / 2.0, oz + 1.2 - k as f32 * 0.12];
        let mut n = Node::cube(format!("T:ck:{k}"), "checkpoint", p, [0.03, h / 2.0, 0.03], rgb(th.palette[3])).info(trf("{} (step {}): drift {}, step {}; most moved {}", &[label, step, &format!("{:.3}%", drift * 100.0), &format!("{:.3}%", st * 100.0), &top.iter().map(|x| short(&x.0, 30)).collect::<Vec<_>>().join(", ")]));
        n.label = format!("{label} · {:.2}%", drift * 100.0);
        nodes.push(n);
    }
    if !t.folder.is_empty() {
        nodes.push(section("T:folder".into(), [ox - 1.6, 1.0, oz + 1.3], trf("Checkpoints: {}", &[&short(&t.folder, 40)]), th));
    }
}

fn datasets(nodes: &mut Vec<Node>, th: &Theme, c: Option<&Cloud>) {
    let (_, ox, oz) = ROOMS[2];
    let Some(c) = c else { return waiting(nodes, 2, tr("Placing the dataset rows") + "…", th) };
    nodes.push(floor("R2:floor", [ox, oz], 3.0, 3.0, th));
    if c.rows.is_empty() {
        return empty(nodes, 2, tr("No per-row loss yet: run Datasets → Loss on a dataset"), th);
    }
    nodes.push(section("D:title".into(), [ox, 1.0, oz - 1.3], trf("{} · {} rows", &[&short(c.title.rsplit('/').next().unwrap_or(&c.title), 40), &c.rows.len()]), th));
    let (lo, hi) = c.rows.iter().fold((f64::MAX, f64::MIN), |(a, b), r| (a.min(r.1), b.max(r.1)));
    let mut order: Vec<usize> = (0..c.rows.len()).collect();
    order.sort_by(|a, b| c.rows[*b].1.total_cmp(&c.rows[*a].1));
    for (rank, &i) in order.iter().enumerate() {
        let (text, nll, n, p) = &c.rows[i];
        let v = ((nll - lo) / (hi - lo).max(1e-9)) as f32;
        let mut nd = Node::sphere(format!("D:{i}"), "row", [ox + p[0] * 1.3, 0.05 + 0.8 * v, oz + p[2] * 1.3], 0.012 + 0.004 * (*n as f32).ln().max(0.0), rgb(th.sequential(0.1 + 0.85 * v))).pick(Pick { unit: Some(i), ..Default::default() }).info(trf("Row {}: {} nats/token over {} tokens — {}", &[&i, &format!("{nll:.3}"), n, &short(text, 120)]));
        nd.label = format!("{} · {:.2}", short(text, 28), nll);
        if rank < 6 {
            nd.kind = "section";
        }
        nodes.push(nd);
    }
}

fn kind_color(th: &Theme, k: modeldive_core::layout::Kind) -> Color {
    use modeldive_core::layout::Kind::*;
    match k {
        Tensor => th.palette[0],
        Header | Magic => th.palette[1],
        Metadata | Config => th.palette[2],
        Tokenizer => th.palette[3],
        Table | Index => th.palette[4],
        Padding => th.muted,
        _ => th.palette[5],
    }
}

/// Tensor colour by what it is: attention, MLP, norms, embeddings / head, other.
fn tensor_color(th: &Theme, name: &str) -> Color {
    let n = name.to_ascii_lowercase();
    if ["q_proj", "k_proj", "v_proj", "o_proj", "attn", "qkv"].iter().any(|k| n.contains(k)) && !n.contains("norm") {
        th.palette[0]
    } else if ["mlp", "ffn", "gate", "up_proj", "down_proj", "fc"].iter().any(|k| n.contains(k)) && !n.contains("norm") {
        th.palette[1]
    } else if n.contains("norm") {
        th.palette[2]
    } else if n.contains("embed") || n.contains("lm_head") || n.contains("output") || n.contains("token") {
        th.palette[3]
    } else {
        th.palette[5]
    }
}

fn file_building(nodes: &mut Vec<Node>, th: &Theme, l: Option<&modeldive_core::layout::Layout>, err: Option<&str>) {
    let (_, ox, oz) = ROOMS[3];
    let Some(l) = l else { return waiting(nodes, 3, err.map(String::from).unwrap_or_else(|| tr("Mapping the file") + "…"), th) };
    nodes.push(floor("R3:floor", [ox, oz], 3.0, 3.0, th));
    nodes.push(section("F:title".into(), [ox, 0.2, oz + 1.4], trf("{} · {} · {} files", &[&l.format, &crate::util::bytes((l.total_bytes()) as f64), &l.files.len()]), th));
    // Floors: non-tensor regions at the ground floor, then one floor per layer (tensors in that
    // layer side by side, width ∝ bytes), the rest on the roof.
    let mut y = 0.02f32;
    let fh = 0.035f32;
    let mut ground: Vec<(String, u64, Color, String)> = Vec::new();
    for f in &l.files {
        for r in f.regions.iter().filter(|r| r.kind != modeldive_core::layout::Kind::Tensor).take(200) {
            ground.push((r.label.clone(), r.len, kind_color(th, r.kind), format!("{} · {} @ {} · {}", f.name, crate::util::bytes((r.len) as f64), r.start, r.detail)));
        }
    }
    let mut floors: Vec<(String, Vec<(String, u64, Color, String)>)> = vec![(tr("Headers and metadata"), ground)];
    let mut order: Vec<&modeldive_core::layout::Layer> = l.layers.iter().collect();
    order.sort_by_key(|ly| ly.number.unwrap_or(usize::MAX));
    for ly in order {
        let t: Vec<(String, u64, Color, String)> = ly.tensors.iter().filter_map(|&i| l.tensors.get(i)).map(|p| (p.name.clone(), p.len, tensor_color(th, &p.name), format!("{} {:?} · {} · {}", p.dtype, p.shape, crate::util::bytes((p.len) as f64), p.start))).collect();
        floors.push((ly.key.clone(), t));
    }
    for (k, (name, rooms)) in floors.iter().enumerate().take(200) {
        let total = rooms.iter().map(|r| r.1).sum::<u64>().max(1);
        let tall = fh + 0.004 * (total as f32 / 1e6).max(1.0).log2();
        let mut x = ox - 1.2;
        for (j, (label, len, col, info)) in rooms.iter().enumerate().take(80) {
            let w = (2.4 * *len as f32 / total as f32).max(0.004);
            let mut n = Node::cube(format!("F:{k}:{j}"), "region", [x + w / 2.0, y + tall / 2.0, oz], [w / 2.0 - 0.001, tall / 2.0 - 0.002, 0.3], rgb(*col)).alpha(0.8).info(format!("{label} · {info}"));
            if w > 0.12 {
                n.label = short(label.rsplit('.').nth(1).unwrap_or(label), 18);
            }
            nodes.push(n);
            x += w;
        }
        nodes.push(section(format!("F:floor:{k}"), [ox - 1.4, y + tall / 2.0, oz + 0.32], format!("{} · {}", short(name, 24), crate::util::bytes((total) as f64)), th));
        y += tall;
    }
}

fn features_room(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme, f: Option<&Features>, layers: usize) {
    let (_, ox, oz) = ROOMS[4];
    let Some(f) = f else { return waiting(nodes, 4, tr("Opening the SAE and probes") + "…", th) };
    nodes.push(floor("R4:floor", [ox, oz], 3.4, 3.4, th));
    if f.feats.is_empty() && f.probes.is_empty() {
        return empty(nodes, 4, tr("No SAE or probe results yet: train an SAE in Features or run Probe"), th);
    }
    if !f.sae.is_empty() {
        nodes.push(section("S:title".into(), [ox, 1.25, oz], trf("SAE {} at layer {}", &[&f.sae, &f.layer.map_or("?".into(), |l| l.to_string())]), th));
    }
    let nmax = f.feats.iter().fold(1e-9f32, |m, x| m.max(x.2));
    let amax = f.feats.iter().fold(1e-9f32, |m, x| m.max(x.3));
    for (j, p, n, a, toks) in &f.feats {
        let on = *a > 0.0;
        let mut nd = Node::sphere(format!("S:f{j}"), "feature", [ox + p[0] * 1.2, 0.6 + p[1] * 0.5, oz + p[2] * 1.2], 0.004 + 0.01 * n / nmax + if on { 0.02 * a / amax } else { 0.0 }, if on { mix(th.series, th.selection, a / amax) } else { rgb(th.muted) }).alpha(if on { 1.0 } else { 0.5 }).pick(Pick { unit: Some(*j), ..Default::default() }).info(trf("Feature {}: activation {} on the walk prompt, decoder norm {}, writes {}", &[j, &format!("{a:.3}"), &format!("{n:.3}"), &toks.join(" ")]));
        if !toks.is_empty() {
            nd.label = format!("#{j} {}", toks.join(" "));
            if on {
                nd.kind = "section";
            }
        }
        nodes.push(nd);
    }
    // Probes: a tower of layer rings with a beam per probe at its best layer.
    let layers = layers.max(1);
    for (k, (name, l, acc, lo, hi, ctl)) in f.probes.iter().enumerate() {
        let y = 0.05 + 1.0 * *l as f32 / layers as f32;
        let len = (*acc as f32).clamp(0.0, 1.0);
        let a = k as f32 * 0.9;
        let p = [ox - 1.4 + 0.5 * len * a.cos(), y, oz + 1.2 + 0.5 * len * a.sin()];
        let mut nd = Node::cube(format!("P:{k}"), "probe", p, [0.25 * len, 0.01, 0.01], rgb(th.series)).info(trf("Probe “{}”: layer {}, held-out {}% (95% {}–{}%), control {}%", &[name, l, &format!("{:.1}", acc * 100.0), &format!("{:.1}", lo * 100.0), &format!("{:.1}", hi * 100.0), &format!("{:.1}", ctl * 100.0)]));
        nd.kind = "section";
        nd.label = format!("{} · L{} · {:.0}%", short(name, 24), l, acc * 100.0);
        nodes.push(nd);
        // Its stored direction drawn into the feature cloud: a beam from the probe to the place of
        // the features it aligns with, labelled with the tokens it points to.
        if let Some(Some((q, cos, toks))) = f.probe_dirs.get(k) {
            let tip = format!("P:{k}:dir");
            let at = if f.feats.is_empty() { [ox - 1.4, y + 0.3, oz + 1.2] } else { [ox + q[0] * 1.2, 0.6 + q[1] * 0.5, oz + q[2] * 1.2] };
            let mut t = Node::sphere(tip.clone(), "probe", at, 0.02, rgb(th.series)).info(trf("Direction of probe “{}”: points to {}; best feature cosine {}", &[name, &toks.join(" "), &format!("{cos:.2}")]));
            // The probe was fitted at its own best layer; the features are read at the SAE's hook.
            if let Some(sl) = f.layer.filter(|sl| *sl != *l && !f.feats.is_empty()) {
                t.info = format!("{}\n{}", t.info, trf("The probe is from layer {} and the features from layer {}: the place among them is only a rough guide", &[l, &sl]));
            }
            t.label = format!("→ {}", toks.join(" "));
            nodes.push(t);
            edges.push(Edge::new(format!("P:{k}:beam"), format!("P:{k}"), tip, 0.8, rgb(th.series)));
        }
    }
}

fn agent_lab(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme, n: Option<&Network>) {
    let (_, ox, oz) = ROOMS[5];
    let Some(n) = n else { return waiting(nodes, 5, tr("Reading the last run") + "…", th) };
    nodes.push(floor("R5:floor", [ox, oz], 3.4, 3.4, th));
    if n.nodes.is_empty() {
        return empty(nodes, 5, tr("No pipeline run yet: run one in Agent lab or the canvas"), th);
    }
    nodes.push(section("A:title".into(), [ox, 1.0, oz - 1.4], short(&n.title, 50), th));
    let (x0, x1) = n.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v.3), b.max(v.3)));
    let (y0, y1) = n.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v.4), b.max(v.4)));
    let smax = n.nodes.iter().fold(1e-3f64, |m, v| m.max(v.6));
    for (id, block, title, x, y, st, secs, calls) in &n.nodes {
        let h = 0.03 + 0.5 * (*secs / smax) as f32;
        let c = match st.as_str() {
            "done" | "ok" | "cached" => rgb(th.series),
            "failed" | "skipped" => rgb(th.selection),
            _ => rgb(th.muted),
        };
        let p = [ox - 1.4 + 2.8 * (x - x0) / (x1 - x0).max(1.0), h / 2.0, oz - 1.2 + 2.4 * (y - y0) / (y1 - y0).max(1.0)];
        let mut nd = Node::cube(format!("A:{id}"), "block", p, [0.08, h / 2.0, 0.05], c).info(trf("{} ({}): {}, {} s, {} calls", &[&if title.is_empty() { block.clone() } else { title.clone() }, block, st, &format!("{secs:.2}"), calls]));
        nd.kind = "section";
        nd.label = format!("{} · {}", if title.is_empty() { block } else { title }, st);
        nodes.push(nd);
    }
    for (a, b) in &n.edges {
        edges.push(Edge::new(format!("A:e{a}-{b}"), format!("A:{a}"), format!("A:{b}"), 0.5, rgb(th.ink2)).arc(0.1));
    }
}

fn hall(nodes: &mut Vec<Node>, th: &Theme, l: &Live, layers: usize, bytes: u64) {
    let (_, ox, oz) = ROOMS[6];
    nodes.push(floor("R6:floor", [ox, oz], 3.4, 3.0, th));
    let mut all = vec![(l.open_model.clone(), tr("open"), bytes, layers, 0usize, 0f64, String::new(), String::new())];
    all.extend(l.sessions.iter().cloned());
    let bmax = all.iter().fold(1u64, |m, s| m.max(s.2));
    for (k, (name, st, need, layers, heads, tps, text, ty)) in all.iter().enumerate() {
        let x = ox - 1.2 + k as f32 * 2.4 / all.len().max(2).saturating_sub(1).max(1) as f32;
        let h = 0.05 + 0.6 * (*need as f32 / bmax as f32);
        nodes.push(Node::cube(format!("H:{k}"), "pedestal", [x, h / 2.0, oz], [0.12, h / 2.0, 0.12], rgb(th.series)).info(trf("{}: {}, {} needed, {} layers × {} heads, {} tokens/s", &[name, st, &crate::util::bytes((*need) as f64), layers, heads, &format!("{tps:.1}")])));
        for r in 0..(*layers).min(48) {
            nodes.push(Node::sphere(format!("H:{k}:L{r}"), "layer", [x, h + 0.02 + r as f32 * 0.02, oz], 0.03 + 0.002 * (*heads as f32).min(40.0), rgb(th.sequential(r as f32 / (*layers).max(1) as f32))).alpha(0.6));
        }
        let mut s = section(format!("H:{k}:name"), [x, h + 0.08 + (*layers).min(48) as f32 * 0.02, oz], format!("{} · {}", short(name, 24), st), th);
        s.info = format!("{ty} {text}");
        nodes.push(s);
        if !text.is_empty() {
            nodes.push(Node::sphere(format!("H:{k}:text"), "text", [x, 0.05, oz + 0.25], 0.004, rgb(th.ink2)).label(short(text, 40)));
        }
    }
}

fn ghosts(nodes: &mut Vec<Node>, edges: &mut Vec<Edge>, th: &Theme, l: &Live) {
    let (_, ox, oz) = ROOMS[7];
    nodes.push(floor("R7:floor", [ox, oz], 3.2, 2.4, th));
    if l.ghosts.is_empty() {
        return empty(nodes, 7, tr("No recordings yet: every run that forms over time records itself"), th);
    }
    for (g, (title, source, name, vals, steps, live)) in l.ghosts.iter().enumerate() {
        let z = oz - 1.0 + g as f32 * 0.22;
        let (lo, hi) = vals.iter().filter(|v| v.is_finite()).fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
        let n = vals.len().max(1);
        let step = n.div_ceil(120).max(1);
        let mut prev: Option<String> = None;
        let at = l.clock.map(|c| steps.iter().rposition(|s| *s <= c).unwrap_or(0)).unwrap_or(n - 1);
        for (k, v) in vals.iter().enumerate().step_by(step) {
            if !v.is_finite() {
                continue;
            }
            let f = ((v - lo) / (hi - lo).max(1e-12)) as f32;
            let id = format!("G:{g}:{k}");
            nodes.push(Node::sphere(id.clone(), "trail", [ox - 1.4 + 2.8 * k as f32 / n as f32, 0.05 + 0.5 * f, z], 0.006, rgb(th.series)).alpha(0.5));
            if let Some(p) = prev.replace(id.clone()) {
                edges.push(Edge::new(format!("G:{g}:e{k}"), p, id, 0.2, rgb(th.series)));
            }
        }
        if let Some(v) = vals.get(at).filter(|v| v.is_finite()) {
            let f = ((v - lo) / (hi - lo).max(1e-12)) as f32;
            let mut ghost = Node::sphere(format!("G:{g}:ghost"), "ghost", [ox - 1.4 + 2.8 * at as f32 / n as f32, 0.05 + 0.5 * f, z], 0.025, rgb(th.selection)).alpha(0.7).info(trf("{} at step {}: {} = {}", &[title, &steps.get(at).copied().unwrap_or(0), name, &format!("{v:.4}")]));
            ghost.label = format!("{name} {v:.3}");
            nodes.push(ghost);
        }
        nodes.push(section(format!("G:{g}"), [ox - 1.6, 0.3, z], format!("{} · {}{}", short(title, 26), source, if *live { " ●" } else { "" }), th));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pca_finds_the_main_axis() {
        // Points along (1, 1, 0, 0) with small noise: PC1 carries almost everything.
        let n = 50;
        let x: Vec<f32> = (0..n).flat_map(|i| { let t = i as f32 / n as f32 - 0.5; [t, t, 0.01 * ((i * 7) % 3) as f32, 0.0] }).collect();
        let p = pca3(&x, n, 4);
        // PC1 orders the points along t (each axis is scaled separately for display).
        let t: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let (mt, mp) = (t.iter().sum::<f32>() / n as f32, p.iter().map(|q| q[0]).sum::<f32>() / n as f32);
        let cov: f32 = t.iter().zip(&p).map(|(a, q)| (a - mt) * (q[0] - mp)).sum();
        let (vt, vp): (f32, f32) = (t.iter().map(|a| (a - mt).powi(2)).sum(), p.iter().map(|q| (q[0] - mp).powi(2)).sum());
        assert!((cov / (vt * vp).sqrt()).abs() > 0.99);
    }

    #[test]
    fn block_quantisation_error_grows_with_fewer_bits() {
        let row: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        assert!(quant_err(&row, 4) > quant_err(&row, 8) * 10.0);
        assert!(quant_err(&[0.5; 32], 8) < 1e-12);
    }

    #[test]
    fn rooms_build_with_and_without_data_and_ids_are_unique() {
        let th = Theme::light();
        let mut data = RoomsData::default();
        let (mut n, mut e) = (Vec::new(), Vec::new());
        build(&mut n, &mut e, &th, &data, &Live::default(), 4);
        assert!(n.iter().any(|x| x.id == "R0:empty"));
        let scan = Scan { name: "q_proj".into(), rows: 8, cols: 8, grid: (2, 2), cells: vec![0.1, 0.2, 0.3, 0.4], outliers: 1e-4, ..Default::default() };
        data.weights = Some(Weights { mats: vec![Mat { layer: 0, role: "q_proj", scan, q8: 0.01, q4: 0.1, ..Default::default() }], spectra: vec![("q_proj", vec![3.0, 2.0, 1.0], false)], neurons: vec![Neuron { index: 5, norm: 1.0, reads: vec!["a".into()], writes: vec!["b".into()] }], patch: vec![0.1; 256], ..Default::default() });
        data.cloud = Some(Cloud { title: "t".into(), rows: (0..5).map(|i| (format!("row {i}"), i as f64, 10, [0.1 * i as f32, 0.0, 0.0])).collect() });
        let live = Live { ghosts: vec![("loss".into(), "Train".into(), "loss".into(), vec![3.0, 2.0, 1.0], vec![0, 1, 2], false)], clock: Some(1), ..Default::default() };
        let (mut n, mut e) = (Vec::new(), Vec::new());
        build(&mut n, &mut e, &th, &data, &live, 4);
        let mut ids: Vec<&str> = n.iter().map(|x| x.id.as_str()).collect();
        let total = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), total, "node ids must be unique");
        assert!(n.iter().any(|x| x.id == "W:L0:q_proj" && x.label.contains("8×8")));
        assert!(n.iter().any(|x| x.id == "G:0:ghost" && x.info.contains("step 1")));
        assert!(e.iter().all(|x| n.iter().any(|y| y.id == x.a) && n.iter().any(|y| y.id == x.b)), "edges join existing parts");
    }

    #[test]
    fn every_room_has_a_legend() {
        let th = Theme::light();
        for k in 0..ROOMS.len() {
            assert!(!legend(k, &th).is_empty());
        }
    }

    #[test]
    fn algo_subdoors_cover_all_ten_rooms() {
        let th = Theme::dark();
        let (mut n, mut e) = (Vec::new(), Vec::new());
        algo_subdoors(&mut n, &mut e, &th);
        let doors: Vec<&Node> = n.iter().filter(|x| x.id.starts_with("portal:algo:")).collect();
        assert_eq!(doors.len(), crate::algos::rooms().len());
        assert_eq!(doors.len(), 10);
        assert!(doors.iter().all(|d| !d.label.is_empty() && !d.info.is_empty()));
        assert!(e.iter().all(|x| n.iter().any(|y| y.id == x.a) && n.iter().any(|y| y.id == x.b)));
    }
}
