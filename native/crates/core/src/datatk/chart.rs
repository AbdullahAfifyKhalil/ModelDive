//! Chart data: what each chart in the gallery draws, computed from a frame (the UI draws it, the
//! API returns it). Histogram (NumPy "auto" bins), box (quartiles, 1.5·IQR whiskers, outliers),
//! violin (Gaussian KDE, Scott's bandwidth), scatter, pair grid, correlation heat map, time
//! series (resampled by day / week / month / year), bar (value counts), ECDF, normal QQ
//! (Filliben positions, as `scipy.stats.probplot`), missingness matrix.

use std::collections::HashMap;

use super::frame::{Cell, Data, Frame};
use super::profile;
use super::stats as st;
use crate::datasets::Rng;
use crate::{bail, obj, Json, Result};

pub const KINDS: &[&str] = &["histogram", "box", "violin", "scatter", "pair", "heatmap", "timeseries", "bar", "ecdf", "qq", "missingness", "kde", "parallel", "sankey"];

fn nums(f: &Frame, c: &str) -> Result<Vec<f64>> {
    Ok(f.col(c)?.data.to_f64())
}

fn arr(v: &[f64]) -> Json {
    Json::Array(v.iter().map(|&x| profile::nan_null(x)).collect())
}

/// At most `n` row indices, a uniform sample in order.
fn sample_rows(rows: usize, n: usize, seed: u64) -> Vec<usize> {
    if rows <= n {
        return (0..rows).collect();
    }
    let mut rng = Rng::new(seed);
    let mut idx: Vec<usize> = (0..n).collect();
    for i in n..rows {
        let j = rng.below(i + 1);
        if j < n {
            idx[j] = i;
        }
    }
    idx.sort();
    idx
}

/// `{kind, ...}` with `x`, `y`, `by` (group / colour column), `bins`, `every` (time series).
pub fn chart(f: &Frame, spec: &Json) -> Result<Json> {
    chart_sel(f, spec, None)
}

/// `chart` with the rows selected by a brush (`sel`, one flag per row): histograms, bars and KDE
/// gain the selection's own counts / curve, scatter and parallel lines a flag per point.
pub fn chart_sel(f: &Frame, spec: &Json, sel: Option<&[bool]>) -> Result<Json> {
    let sel = sel.filter(|s| s.len() == f.rows());
    let kind = spec.get("kind").and_then(Json::as_str).unwrap_or("histogram");
    let x = spec.get("x").and_then(Json::as_str).unwrap_or("").to_string();
    let y = spec.get("y").and_then(Json::as_str).unwrap_or("").to_string();
    let by = spec.get("by").and_then(Json::as_str).unwrap_or("").to_string();
    let pick = |want: &str, numeric: bool| -> Result<String> {
        if !want.is_empty() {
            f.col(want)?;
            return Ok(want.to_string());
        }
        f.cols.iter().find(|c| !numeric || matches!(c.data, Data::Num(_))).map(|c| c.name.clone()).ok_or_else(|| crate::Error::new("No column to chart".to_string()))
    };
    let groups = |by: &str| -> Result<Vec<(String, Vec<usize>)>> {
        if by.is_empty() {
            return Ok(vec![(String::new(), (0..f.rows()).collect())]);
        }
        let d = &f.col(by)?.data;
        let mut m: HashMap<String, Vec<usize>> = HashMap::new();
        for i in 0..f.rows() {
            m.entry(d.cell(i).text()).or_default().push(i);
        }
        let mut v: Vec<(String, Vec<usize>)> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
        v.truncate(12);
        Ok(v)
    };
    Ok(match kind {
        "histogram" => {
            let c = pick(&x, true)?;
            let v = nums(f, &c)?;
            let s = st::sorted(&v);
            if s.is_empty() {
                bail!("Column {c} has no numbers");
            }
            let bins = spec.get("bins").and_then(Json::as_f64).map(|b| b as usize).unwrap_or_else(|| st::auto_bins(&s)).clamp(1, 200);
            let (lo, hi) = (s[0], s[s.len() - 1]);
            let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - 0.5, hi + 0.5) };
            let series: Vec<Json> = groups(&by)?.into_iter().map(|(g, rows)| {
                let gv: Vec<f64> = rows.iter().map(|&i| v[i]).collect();
                obj! {"name" => g, "counts" => arr(&st::histogram(&gv, bins, lo, hi))}
            }).collect();
            let mut o = obj! {"kind" => kind, "x" => c, "lo" => lo, "hi" => hi, "bins" => bins, "series" => Json::Array(series)};
            if let Some(m) = sel {
                let sv: Vec<f64> = v.iter().zip(m).filter(|(_, k)| **k).map(|(x, _)| *x).collect();
                o.insert("selected", arr(&st::histogram(&sv, bins, lo, hi)));
            }
            o
        }
        "box" | "violin" => {
            let c = pick(&y, true).or_else(|_| pick(&x, true))?;
            let v = nums(f, &c)?;
            let mut out = Vec::new();
            let all = st::sorted(&v);
            let (glo, ghi) = (all.first().copied().unwrap_or(0.0), all.last().copied().unwrap_or(1.0));
            for (g, rows) in groups(&by)? {
                let gv: Vec<f64> = rows.iter().map(|&i| v[i]).collect();
                let s = st::sorted(&gv);
                if s.is_empty() {
                    continue;
                }
                let (q1, med, q3) = (st::quantile(&s, 0.25), st::quantile(&s, 0.5), st::quantile(&s, 0.75));
                let (lf, hf) = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1));
                let wlo = s.iter().copied().find(|&z| z >= lf).unwrap_or(s[0]);
                let whi = s.iter().rev().copied().find(|&z| z <= hf).unwrap_or(s[s.len() - 1]);
                let outliers: Vec<f64> = s.iter().copied().filter(|&z| z < lf || z > hf).take(400).collect();
                let mut o = obj! {"name" => g, "n" => s.len(), "q1" => q1, "median" => med, "q3" => q3, "whisker_lo" => wlo, "whisker_hi" => whi, "mean" => st::mean(&s), "outliers" => arr(&outliers)};
                if kind == "violin" {
                    let pts: Vec<f64> = (0..64).map(|i| glo + (ghi - glo) * i as f64 / 63.0).collect();
                    let sub: Vec<f64> = if s.len() > 5000 { sample_rows(s.len(), 5000, 3).into_iter().map(|i| s[i]).collect() } else { s.clone() };
                    o.insert("kde_x", arr(&pts));
                    o.insert("kde", arr(&st::kde(&sub, &pts)));
                }
                out.push(o);
            }
            obj! {"kind" => kind, "y" => c, "lo" => glo, "hi" => ghi, "groups" => Json::Array(out)}
        }
        "scatter" => {
            let cx = pick(&x, true)?;
            let cy = if y.is_empty() { f.cols.iter().filter(|c| matches!(c.data, Data::Num(_)) && c.name != cx).map(|c| c.name.clone()).next().unwrap_or(cx.clone()) } else { pick(&y, true)? };
            let (vx, vy) = (nums(f, &cx)?, nums(f, &cy)?);
            let rows = sample_rows(f.rows(), 5000, 5);
            let color: Vec<String> = if by.is_empty() { Vec::new() } else { let d = &f.col(&by)?.data; rows.iter().map(|&i| d.cell(i).text()).collect() };
            let (a, b) = { let (px, py): (Vec<f64>, Vec<f64>) = vx.iter().zip(&vy).filter(|(p, q)| p.is_finite() && q.is_finite()).map(|(p, q)| (*p, *q)).unzip(); st::linfit(&px, &py) };
            obj! {"kind" => kind, "x" => cx.clone(), "y" => cy.clone(), "xs" => arr(&rows.iter().map(|&i| vx[i]).collect::<Vec<_>>()), "ys" => arr(&rows.iter().map(|&i| vy[i]).collect::<Vec<_>>()), "color" => Json::Array(color.into_iter().map(Json::Str).collect()), "pearson" => profile::nan_null(st::pearson(&vx, &vy)), "fit" => Json::Array(vec![Json::Float(a), Json::Float(b)]), "sampled" => rows.len() < f.rows(), "rows" => Json::Array(rows.iter().map(|&i| Json::from(i)).collect()), "sel" => sel.map_or(Json::Null, |m| Json::Array(rows.iter().map(|&i| Json::Bool(m[i])).collect()))}
        }
        "pair" => {
            let mut names: Vec<String> = spec.get("columns").and_then(Json::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            if names.is_empty() {
                names = f.cols.iter().filter(|c| matches!(c.data, Data::Num(_))).take(4).map(|c| c.name.clone()).collect();
            }
            let rows = sample_rows(f.rows(), 1500, 9);
            let cols: Vec<Json> = names.iter().map(|n| Ok(obj! {"name" => n.clone(), "values" => arr(&{ let v = nums(f, n)?; rows.iter().map(|&i| v[i]).collect::<Vec<_>>() })})).collect::<Result<_>>()?;
            obj! {"kind" => kind, "columns" => Json::Array(cols), "sampled" => rows.len() < f.rows()}
        }
        "heatmap" => {
            let method = spec.get("method").and_then(Json::as_str).unwrap_or("pearson");
            let mut c = profile::correlations(f, method);
            c.insert("kind", kind);
            c
        }
        "timeseries" => {
            let ct = pick(&x, false)?;
            let cy = pick(&y, true)?;
            let td = &f.col(&ct)?.data;
            let t: Vec<f64> = (0..f.rows()).map(|i| match td.cell(i) { Cell::Str(s) => super::frame::parse_time(s, false).unwrap_or(f64::NAN), c => c.num().unwrap_or(f64::NAN) }).collect();
            let v = nums(f, &cy)?;
            let every = spec.get("every").and_then(Json::as_str).unwrap_or("auto");
            let fin: Vec<f64> = t.iter().copied().filter(|x| x.is_finite()).collect();
            let span = fin.iter().copied().fold(f64::NEG_INFINITY, f64::max) - fin.iter().copied().fold(f64::INFINITY, f64::min);
            let every = if every == "auto" { if span > 3.0 * 365.0 * 86400.0 { "month" } else if span > 120.0 * 86400.0 { "week" } else if span > 3.0 * 86400.0 { "day" } else { "raw" } } else { every };
            let bucket = |s: f64| -> f64 {
                let d = (s / 86400.0).floor() as i64;
                match every {
                    "day" => d as f64 * 86400.0,
                    "week" => (d - (d + 3).rem_euclid(7)) as f64 * 86400.0,
                    "month" => { let (y, m, _) = super::frame::civil_from_days(d); super::frame::days_from_civil(y, m, 1) as f64 * 86400.0 }
                    "year" => { let (y, _, _) = super::frame::civil_from_days(d); super::frame::days_from_civil(y, 1, 1) as f64 * 86400.0 }
                    _ => s,
                }
            };
            let mut m: std::collections::BTreeMap<i64, (f64, f64)> = std::collections::BTreeMap::new();
            for (ti, vi) in t.iter().zip(&v) {
                if ti.is_finite() && vi.is_finite() {
                    let e = m.entry(bucket(*ti) as i64).or_insert((0.0, 0.0));
                    e.0 += vi;
                    e.1 += 1.0;
                }
            }
            let ts: Vec<f64> = m.keys().map(|&k| k as f64).collect();
            let vs: Vec<f64> = m.values().map(|(s, n)| s / n).collect();
            obj! {"kind" => kind, "x" => ct, "y" => cy, "every" => every, "aggregate" => "mean", "t" => arr(&ts), "labels" => Json::Array(ts.iter().map(|&s| Json::Str(super::frame::fmt_time(s))).collect()), "values" => arr(&vs)}
        }
        "bar" => {
            let c = pick(&x, false)?;
            let d = &f.col(&c)?.data;
            let mut m: HashMap<String, usize> = HashMap::new();
            for i in 0..f.rows() {
                let cell = d.cell(i);
                *m.entry(if cell.is_null() { "(missing)".into() } else { cell.text() }).or_insert(0) += 1;
            }
            let mut v: Vec<(String, usize)> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let others: usize = v.iter().skip(30).map(|x| x.1).sum();
            v.truncate(30);
            let mut o = obj! {"kind" => kind, "x" => c.clone(), "labels" => Json::Array(v.iter().map(|x| Json::Str(x.0.clone())).collect()), "counts" => Json::Array(v.iter().map(|x| Json::from(x.1)).collect()), "other" => others};
            if let Some(m) = sel {
                let mut sc: HashMap<String, usize> = HashMap::new();
                for i in (0..f.rows()).filter(|&i| m[i]) {
                    let cell = d.cell(i);
                    *sc.entry(if cell.is_null() { "(missing)".into() } else { cell.text() }).or_insert(0) += 1;
                }
                o.insert("selected", Json::Array(v.iter().map(|x| Json::from(sc.get(&x.0).copied().unwrap_or(0))).collect()));
            }
            o
        }
        "ecdf" => {
            let c = pick(&x, true)?;
            let v = nums(f, &c)?;
            let series: Vec<Json> = groups(&by)?.into_iter().map(|(g, rows)| {
                let s = st::sorted(&rows.iter().map(|&i| v[i]).collect::<Vec<_>>());
                let n = s.len();
                let take = sample_rows(n, 2000, 1);
                obj! {"name" => g, "x" => arr(&take.iter().map(|&i| s[i]).collect::<Vec<_>>()), "p" => arr(&take.iter().map(|&i| (i + 1) as f64 / n as f64).collect::<Vec<_>>())}
            }).collect();
            obj! {"kind" => kind, "x" => c, "series" => Json::Array(series)}
        }
        "qq" => {
            let c = pick(&x, true)?;
            let s = st::sorted(&nums(f, &c)?);
            let q = st::probplot_quantiles(s.len());
            let (a, b) = st::linfit(&q, &s);
            let take = sample_rows(s.len(), 2000, 2);
            obj! {"kind" => kind, "x" => c, "theoretical" => arr(&take.iter().map(|&i| q[i]).collect::<Vec<_>>()), "ordered" => arr(&take.iter().map(|&i| s[i]).collect::<Vec<_>>()), "fit" => Json::Array(vec![Json::Float(b), Json::Float(a)]), "r" => profile::nan_null(st::pearson(&q, &s))}
        }
        "missingness" => {
            let rows = sample_rows(f.rows(), 400, 4);
            let names = f.names();
            let mut cells = Vec::with_capacity(rows.len() * names.len());
            for &r in &rows {
                for c in &f.cols {
                    cells.push(Json::Bool(c.data.is_null(r)));
                }
            }
            let share: Vec<f64> = f.cols.iter().map(|c| (0..c.data.len()).filter(|&i| c.data.is_null(i)).count() as f64 / f.rows().max(1) as f64).collect();
            obj! {"kind" => kind, "columns" => names.into_iter().map(Json::Str).collect::<Vec<_>>(), "rows" => Json::Array(rows.iter().map(|&r| Json::from(r)).collect()), "missing" => Json::Array(cells), "share" => arr(&share)}
        }
        "kde" => {
            let c = pick(&x, true)?;
            let v = nums(f, &c)?;
            let s = st::sorted(&v);
            if s.len() < 2 {
                bail!("Column {c} needs at least two numbers for a density");
            }
            let (lo, hi) = (s[0], s[s.len() - 1]);
            let h = st::std(&s, 1) * (s.len() as f64).powf(-0.2);
            let (lo, hi) = (lo - 3.0 * h, hi + 3.0 * h);
            let pts: Vec<f64> = (0..128).map(|i| lo + (hi - lo) * i as f64 / 127.0).collect();
            let thin = |vals: Vec<f64>| -> Vec<f64> { if vals.len() > 20_000 { sample_rows(vals.len(), 20_000, 6).into_iter().map(|i| vals[i]).collect() } else { vals } };
            let series: Vec<Json> = groups(&by)?.into_iter().map(|(g, rows)| {
                let gv = thin(rows.iter().map(|&i| v[i]).filter(|x| x.is_finite()).collect());
                obj! {"name" => g, "n" => gv.len(), "density" => arr(&st::kde(&gv, &pts))}
            }).collect();
            let mut o = obj! {"kind" => kind, "x" => c, "grid" => arr(&pts), "bandwidth" => h, "series" => Json::Array(series)};
            if let Some(m) = sel {
                let sv = thin(v.iter().zip(m).filter(|(x, k)| **k && x.is_finite()).map(|(x, _)| *x).collect());
                // Scaled by the selection's share so it sits under the whole curve.
                let share = sv.len() as f64 / s.len() as f64;
                o.insert("selected", arr(&st::kde(&sv, &pts).iter().map(|d| d * share).collect::<Vec<_>>()));
            }
            o
        }
        "parallel" => {
            let mut names: Vec<String> = spec.get("columns").and_then(Json::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            if names.is_empty() {
                names = f.cols.iter().filter(|c| matches!(c.data, Data::Num(_)) && c.name != by).take(7).map(|c| c.name.clone()).collect();
            }
            let rows = sample_rows(f.rows(), 400, 7);
            let mut axes = Vec::new();
            let mut norm: Vec<Vec<f64>> = vec![Vec::with_capacity(names.len()); rows.len()];
            for n in &names {
                let v = nums(f, n)?;
                let (lo, hi) = v.iter().filter(|x| x.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
                let span = if hi > lo { hi - lo } else { 1.0 };
                for (k, &r) in rows.iter().enumerate() {
                    norm[k].push(if v[r].is_finite() { (v[r] - lo) / span } else { f64::NAN });
                }
                axes.push(obj! {"name" => n.clone(), "lo" => profile::nan_null(lo), "hi" => profile::nan_null(hi)});
            }
            let color: Vec<Json> = if by.is_empty() { Vec::new() } else { let d = &f.col(&by)?.data; rows.iter().map(|&i| Json::Str(d.cell(i).text())).collect() };
            obj! {"kind" => kind, "axes" => Json::Array(axes), "lines" => Json::Array(norm.iter().map(|l| arr(l)).collect()), "color" => Json::Array(color), "rows" => Json::Array(rows.iter().map(|&i| Json::from(i)).collect()), "sel" => sel.map_or(Json::Null, |m| Json::Array(rows.iter().map(|&i| Json::Bool(m[i])).collect())), "sampled" => rows.len() < f.rows()}
        }
        "sankey" => {
            let mut names: Vec<String> = spec.get("columns").and_then(Json::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            if names.is_empty() {
                names = vec![pick(&x, false)?, if y.is_empty() { f.cols.iter().find(|c| !matches!(c.data, Data::Num(_)) && c.name != x).map(|c| c.name.clone()).unwrap_or_default() } else { y.clone() }];
                names.retain(|n| !n.is_empty());
            }
            if names.len() < 2 {
                bail!("A Sankey chart needs two category columns");
            }
            // Each stage keeps its 8 largest categories; the rest become "other".
            let mut stages = Vec::new();
            let mut keyed: Vec<Vec<usize>> = Vec::new();
            for n in &names {
                let d = &f.col(n)?.data;
                let mut m: HashMap<String, usize> = HashMap::new();
                let texts: Vec<String> = (0..f.rows()).map(|i| { let c = d.cell(i); if c.is_null() { "(missing)".into() } else { c.text() } }).collect();
                for t in &texts {
                    *m.entry(t.clone()).or_insert(0) += 1;
                }
                let mut v: Vec<(String, usize)> = m.into_iter().collect();
                v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                let top: Vec<String> = v.iter().take(8).map(|x| x.0.clone()).collect();
                let other = v.len() > 8;
                let mut nodes: Vec<(String, usize)> = top.iter().map(|k| (k.clone(), 0)).collect();
                if other {
                    nodes.push(("other".into(), 0));
                }
                let idx: Vec<usize> = texts.iter().map(|t| top.iter().position(|k| k == t).unwrap_or(top.len())).collect();
                for &i in &idx {
                    nodes[i].1 += 1;
                }
                keyed.push(idx);
                stages.push(obj! {"column" => n.clone(), "nodes" => Json::Array(nodes.into_iter().map(|(k, c)| obj! {"name" => k, "count" => c}).collect())});
            }
            let mut links = Vec::new();
            for s in 0..names.len() - 1 {
                let mut m: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
                for i in 0..f.rows() {
                    let e = m.entry((keyed[s][i], keyed[s + 1][i])).or_insert((0, 0));
                    e.0 += 1;
                    if sel.is_some_and(|q| q[i]) {
                        e.1 += 1;
                    }
                }
                let mut v: Vec<_> = m.into_iter().collect();
                v.sort();
                links.extend(v.into_iter().map(|((a, b), (n, k))| obj! {"stage" => s, "from" => a, "to" => b, "count" => n, "selected" => k}));
            }
            obj! {"kind" => kind, "stages" => Json::Array(stages), "links" => Json::Array(links)}
        }
        other => bail!("Unknown chart \"{other}\" (known: {})", KINDS.join(", ")),
    })
}
