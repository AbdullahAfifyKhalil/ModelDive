//! Failure explorer (ROADMAP E15) over an eval run's rows (`pro::eval`): failures clustered by the
//! model's own hidden-state sketch (k-means++ on unit vectors, cosine), each cluster described by
//! its most over-represented metadata values and words; accuracy sliced by every metadata field
//! (plus the gold label and prompt length) with Wilson 95 % intervals; a 2-D map (PCA of the
//! sketches); nearest examples by cosine.
//!
//! A failure is a wrong answer; for perplexity sets, a row whose per-token loss is in the top fifth.

use modeldive_core::{obj, Json};

fn f(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(0.0)
}

fn vecf(j: &Json) -> Vec<f32> {
    j.get("vec").and_then(Json::as_array).map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default()
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-12)
}

/// Which rows failed.
pub fn failed(rows: &[Json]) -> Vec<bool> {
    if rows.iter().any(|r| r.get("correct").is_some()) {
        return rows.iter().map(|r| r.get("correct").and_then(Json::as_bool) == Some(false)).collect();
    }
    let per: Vec<f64> = rows.iter().map(|r| f(r, "nll") / f(r, "tokens").max(1.0)).collect();
    let mut s = per.clone();
    s.sort_by(f64::total_cmp);
    let cut = s.get((s.len() as f64 * 0.8) as usize).copied().unwrap_or(f64::MAX);
    per.iter().map(|v| *v >= cut && s.len() > 1).collect()
}

/// Wilson score interval for k of n at 95 %.
pub fn wilson(k: f64, n: f64) -> (f64, f64) {
    if n <= 0.0 {
        return (0.0, 1.0);
    }
    let z = 1.959_963_984_540_054f64;
    let p = k / n;
    let den = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / den;
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / den;
    ((c - h).max(0.0), (c + h).min(1.0))
}

/// k-means++ then Lloyd on unit vectors (cosine), fixed seed. Returns assignments.
pub fn kmeans(v: &[Vec<f32>], k: usize, iters: usize) -> Vec<usize> {
    let n = v.len();
    if n == 0 || k <= 1 {
        return vec![0; n];
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut cent: Vec<Vec<f32>> = vec![v[0].clone()];
    while cent.len() < k.min(n) {
        let d: Vec<f64> = v.iter().map(|x| cent.iter().map(|c| (1.0 - cos(x, c)) as f64).fold(f64::MAX, f64::min).max(0.0).powi(2)).collect();
        let total: f64 = d.iter().sum();
        if total <= 0.0 {
            break;
        }
        let mut r = rnd() * total;
        let mut pick = n - 1;
        for (i, di) in d.iter().enumerate() {
            r -= di;
            if r <= 0.0 {
                pick = i;
                break;
            }
        }
        cent.push(v[pick].clone());
    }
    let mut asg = vec![0usize; n];
    for _ in 0..iters {
        let mut moved = false;
        for (i, x) in v.iter().enumerate() {
            let best = (0..cent.len()).max_by(|a, b| cos(x, &cent[*a]).total_cmp(&cos(x, &cent[*b]))).unwrap_or(0);
            if best != asg[i] {
                asg[i] = best;
                moved = true;
            }
        }
        for (c, cv) in cent.iter_mut().enumerate() {
            let mut sum = vec![0f32; cv.len()];
            let mut m = 0;
            for (i, x) in v.iter().enumerate() {
                if asg[i] == c {
                    m += 1;
                    for (s, xv) in sum.iter_mut().zip(x) {
                        *s += xv;
                    }
                }
            }
            if m > 0 {
                *cv = sum;
            }
        }
        if !moved {
            break;
        }
    }
    asg
}

/// The first two principal components of the sketches (power iteration with deflation).
pub fn map2d(v: &[Vec<f32>]) -> Vec<[f32; 2]> {
    let n = v.len();
    let d = v.first().map(|x| x.len()).unwrap_or(0);
    if n < 2 || d == 0 {
        return vec![[0.0, 0.0]; n];
    }
    let mut mean = vec![0f64; d];
    for x in v {
        for (m, xv) in mean.iter_mut().zip(x) {
            *m += *xv as f64 / n as f64;
        }
    }
    let mut cov = vec![0f64; d * d];
    for x in v {
        for a in 0..d {
            let xa = x[a] as f64 - mean[a];
            for b in 0..d {
                cov[a * d + b] += xa * (x[b] as f64 - mean[b]);
            }
        }
    }
    let mut comps: Vec<Vec<f64>> = Vec::new();
    for c in 0..2 {
        let mut w: Vec<f64> = (0..d).map(|i| if i % 2 == c { 1.0 } else { 0.5 } + i as f64 * 1e-3).collect();
        let mut lambda = 0.0;
        for _ in 0..200 {
            let mut nw = vec![0f64; d];
            for a in 0..d {
                nw[a] = (0..d).map(|b| cov[a * d + b] * w[b]).sum();
            }
            for p in &comps {
                let dot: f64 = nw.iter().zip(p).map(|(x, y)| x * y).sum();
                nw.iter_mut().zip(p).for_each(|(x, y)| *x -= dot * y);
            }
            let norm = nw.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-15 {
                break;
            }
            lambda = norm;
            w = nw.iter().map(|x| x / norm).collect();
        }
        let _ = lambda;
        comps.push(w);
    }
    v.iter().map(|x| {
        let p = |c: &Vec<f64>| x.iter().zip(&mean).zip(c).map(|((xv, m), cv)| (*xv as f64 - m) * cv).sum::<f64>() as f32;
        [p(&comps[0]), p(&comps[1])]
    }).collect()
}

/// The `k` rows most like row `i` (cosine of the sketches): (row, similarity).
pub fn nearest(rows: &[Json], i: usize, k: usize) -> Vec<(usize, f32)> {
    let Some(q) = rows.get(i).map(vecf) else { return Vec::new() };
    let mut all: Vec<(usize, f32)> = rows.iter().enumerate().filter(|(j, _)| *j != i).map(|(j, r)| (j, cos(&q, &vecf(r)))).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    all.truncate(k);
    all
}

fn words(s: &str) -> Vec<String> {
    let mut w: Vec<String> = s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 3).map(String::from).collect();
    w.sort();
    w.dedup();
    w
}

/// Metadata pairs of a row, plus the gold label and prompt length bucket.
fn facets(r: &Json, len_cuts: &[usize]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = r.get("meta").and_then(Json::as_object).map(|o| o.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect()).unwrap_or_default();
    if let (Some(g), Some(ch)) = (r.get("gold").and_then(Json::as_i64), r.get("choices").and_then(Json::as_array)) {
        if let Some(c) = ch.get(g as usize).and_then(Json::as_str) {
            out.push(("gold".into(), c.chars().take(40).collect()));
        }
    }
    let len = r.get("prompt").and_then(Json::as_str).map(|p| p.chars().count()).unwrap_or(0);
    if len_cuts.len() == 3 {
        let b = len_cuts.iter().filter(|c| len > **c).count();
        let names = ["≤ q1", "q1–q2", "q2–q3", "> q3"];
        out.push(("prompt length".into(), names[b].to_string()));
    }
    out
}

/// Everything the failure explorer shows, as data.
pub fn analyse(detail: &Json, rows: &[Json], clusters: usize) -> Json {
    let fail = failed(rows);
    let n = rows.len();
    let nf = fail.iter().filter(|x| **x).count();
    let ok = n - nf;
    let mut lens: Vec<usize> = rows.iter().map(|r| r.get("prompt").and_then(Json::as_str).map(|p| p.chars().count()).unwrap_or(0)).collect();
    lens.sort();
    let cuts: Vec<usize> = if n >= 8 { vec![lens[n / 4], lens[n / 2], lens[3 * n / 4]] } else { Vec::new() };
    let facet: Vec<Vec<(String, String)>> = rows.iter().map(|r| facets(r, &cuts)).collect();
    // Slices.
    let mut keys: Vec<String> = Vec::new();
    for fs in &facet {
        for (k, _) in fs {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
    }
    let overall = ok as f64 / n.max(1) as f64;
    let mut slices = Vec::new();
    for k in &keys {
        let mut vals: Vec<(String, usize, usize)> = Vec::new();
        for (i, fs) in facet.iter().enumerate() {
            if let Some((_, v)) = fs.iter().find(|(kk, _)| kk == k) {
                match vals.iter_mut().find(|x| x.0 == *v) {
                    Some(x) => {
                        x.1 += 1;
                        x.2 += (!fail[i]) as usize;
                    }
                    None => vals.push((v.clone(), 1, (!fail[i]) as usize)),
                }
            }
        }
        // A field with a value per row (an id) is not a slice.
        if vals.len() < 2 || vals.len() > 60 || vals.len() * 2 > n.max(2) + 2 && vals.len() > 8 {
            continue;
        }
        for (v, m, good) in vals {
            let (lo, hi) = wilson(good as f64, m as f64);
            let acc = good as f64 / m as f64;
            slices.push(obj! { "field" => k.clone(), "value" => v, "rows" => m, "accuracy" => acc, "lo" => lo, "hi" => hi, "below" => hi < overall, "above" => lo > overall });
        }
    }
    slices.sort_by(|a, b| f(a, "accuracy").total_cmp(&f(b, "accuracy")).then(f(b, "rows").total_cmp(&f(a, "rows"))));
    // Clusters of failures.
    let fi: Vec<usize> = (0..n).filter(|i| fail[*i]).collect();
    let fv: Vec<Vec<f32>> = fi.iter().map(|i| vecf(&rows[*i])).collect();
    let k = if clusters > 0 { clusters } else { ((nf as f64 / 2.0).sqrt().round() as usize).clamp(1, 8) };
    let k = k.min(nf.max(1));
    let asg = kmeans(&fv, k, 50);
    let all_words: Vec<Vec<String>> = rows.iter().map(|r| words(r.get("prompt").and_then(Json::as_str).unwrap_or(""))).collect();
    let df = |w: &str| all_words.iter().filter(|ws| ws.binary_search(&w.to_string()).is_ok()).count() as f64;
    let mut cl = Vec::new();
    for c in 0..k {
        let members: Vec<usize> = fi.iter().zip(&asg).filter(|(_, a)| **a == c).map(|(i, _)| *i).collect();
        if members.is_empty() {
            continue;
        }
        let dim = fv.first().map(|v| v.len()).unwrap_or(0);
        let mut centre = vec![0f32; dim];
        for &i in &members {
            for (s, x) in centre.iter_mut().zip(vecf(&rows[i])) {
                *s += x;
            }
        }
        let rep = *members.iter().max_by(|a, b| cos(&vecf(&rows[**a]), &centre).total_cmp(&cos(&vecf(&rows[**b]), &centre))).unwrap_or(&members[0]);
        // Metadata values over-represented in the cluster (share in cluster vs overall).
        let mut meta: Vec<(String, f64, f64)> = Vec::new();
        for &i in &members {
            for (kk, v) in &facet[i] {
                let key = format!("{kk} = {v}");
                if !meta.iter().any(|m| m.0 == key) {
                    let inside = members.iter().filter(|j| facet[**j].iter().any(|x| x.0 == *kk && x.1 == *v)).count() as f64 / members.len() as f64;
                    let everywhere = facet.iter().filter(|fs| fs.iter().any(|x| x.0 == *kk && x.1 == *v)).count() as f64 / n as f64;
                    meta.push((key, inside, everywhere));
                }
            }
        }
        // Values seen on one row only (an id, a gold answer) say nothing about a group.
        meta.retain(|m| m.2 * n as f64 >= 1.5 && (m.1 >= 0.5 && m.1 > m.2 * 1.2 || m.1 == 1.0 && members.len() > 1));
        meta.sort_by(|a, b| (b.1 / b.2.max(1e-9)).total_cmp(&(a.1 / a.2.max(1e-9))));
        meta.truncate(4);
        let mut wc: Vec<(String, f64)> = Vec::new();
        for &i in &members {
            for w in &all_words[i] {
                match wc.iter_mut().find(|x| x.0 == *w) {
                    Some(x) => x.1 += 1.0,
                    None => wc.push((w.clone(), 1.0)),
                }
            }
        }
        // Words in most prompts (the template's) are not what sets a cluster apart.
        let mut lift: Vec<(String, f64)> = wc.into_iter().filter(|(w, c)| (*c >= 2.0 || members.len() < 3) && df(w) / (n as f64) < 0.5).map(|(w, c)| {
            let l = (c / members.len() as f64) / (df(&w) / n as f64).max(1e-9);
            (w, l * (c / members.len() as f64))
        }).collect();
        lift.sort_by(|a, b| b.1.total_cmp(&a.1));
        lift.truncate(6);
        cl.push(obj! {
            "cluster" => c, "size" => members.len(), "members" => members.clone(), "representative" => rep,
            "meta" => Json::Array(meta.iter().map(|(k, a, b)| obj! { "facet" => k.clone(), "share" => *a, "overall" => *b }).collect()),
            "words" => lift.iter().map(|(w, _)| w.clone()).collect::<Vec<_>>(),
        });
    }
    cl.sort_by(|a, b| f(b, "size").total_cmp(&f(a, "size")));
    let all_vecs: Vec<Vec<f32>> = rows.iter().map(vecf).collect();
    let mut cluster_of = vec![-1i64; n];
    for (c, cj) in cl.iter().enumerate() {
        for m in cj.get("members").and_then(Json::as_array).unwrap_or(&[]) {
            if let Some(i) = m.as_i64() {
                cluster_of[i as usize] = c as i64;
            }
        }
    }
    let map: Vec<Json> = map2d(&all_vecs).iter().enumerate().map(|(i, p)| obj! { "x" => p[0] as f64, "y" => p[1] as f64, "failed" => fail[i], "cluster" => cluster_of[i] }).collect();
    let mut d = detail.clone();
    for (k, v) in [("rows", Json::from(n)), ("failures", Json::from(nf)), ("accuracy", Json::from(overall))] {
        d.insert(k, v);
    }
    d.insert("clusters", Json::Array(cl));
    d.insert("slices", Json::Array(slices));
    d.insert("map", Json::Array(map));
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_matches_statsmodels() {
        // statsmodels.stats.proportion.proportion_confint(7, 10, method="wilson")
        let (lo, hi) = wilson(7.0, 10.0);
        assert!((lo - 0.396_778_147_461_145_4).abs() < 1e-12 && (hi - 0.892_208_732_593_699).abs() < 1e-12, "{lo} {hi}");
    }

    #[test]
    fn clusters_separate_two_directions_and_slices_find_the_bad_field() {
        let mut rows = Vec::new();
        for i in 0..40 {
            let a = i % 2 == 0;
            let wrong = i < 20;
            let v: Vec<f64> = (0..8).map(|k| if (k < 4) == a { 1.0 } else { 0.01 * k as f64 }).collect();
            rows.push(obj! { "i" => i, "prompt" => if a { "apples and pears" } else { "rivers and seas" }, "correct" => !wrong, "vec" => v, "meta" => obj! { "source" => if wrong { "web" } else { "book" } } });
        }
        let j = analyse(&Json::object(), &rows, 2);
        let cl = j.get("clusters").and_then(Json::as_array).unwrap();
        assert_eq!(cl.len(), 2);
        assert_eq!(f(&cl[0], "size") + f(&cl[1], "size"), 20.0);
        let worst = &j.get("slices").and_then(Json::as_array).unwrap()[0];
        assert_eq!(worst.get("value").and_then(Json::as_str), Some("web"));
        assert!(nearest(&rows, 0, 1)[0].1 > 0.99);
    }
}
