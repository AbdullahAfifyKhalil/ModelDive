//! The map algorithms against references: `fixtures/manifold_ref.json` holds 300 blob points
//! (10-D, 4 centres) and sklearn 1.x / umap-learn results on them, written by
//! `native/.work/data3d/make_ref.py` (sklearn PCA, KMeans, HDBSCAN, TSNE + trustworthiness,
//! umap.UMAP + find_ab_params).

use modeldive_analysis::manifold::*;
use modeldive_core::Json;

struct Ref {
    n: usize,
    d: usize,
    x: Vec<f32>,
    y: Vec<i64>,
    j: Json,
}

fn load() -> Ref {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/manifold_ref.json")).unwrap();
    let j = Json::parse(&text).unwrap();
    let floats = |k: &str| j.get(k).and_then(Json::as_array).unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<f32>>();
    let x = floats("x");
    let y = j.get("y").and_then(Json::as_array).unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    Ref { n: 300, d: 10, x, y, j }
}

fn num(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap()
}

fn list(j: &Json, k: &str) -> Vec<f64> {
    j.get(k).and_then(Json::as_array).unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

/// Adjusted Rand index of two labelings.
fn ari(a: &[i64], b: &[i64]) -> f64 {
    use std::collections::HashMap;
    let n = a.len() as f64;
    let mut c: HashMap<(i64, i64), f64> = HashMap::new();
    let mut ra: HashMap<i64, f64> = HashMap::new();
    let mut rb: HashMap<i64, f64> = HashMap::new();
    for (x, y) in a.iter().zip(b) {
        *c.entry((*x, *y)).or_default() += 1.0;
        *ra.entry(*x).or_default() += 1.0;
        *rb.entry(*y).or_default() += 1.0;
    }
    let c2 = |v: f64| v * (v - 1.0) / 2.0;
    let s: f64 = c.values().map(|v| c2(*v)).sum();
    let sa: f64 = ra.values().map(|v| c2(*v)).sum();
    let sb: f64 = rb.values().map(|v| c2(*v)).sum();
    let e = sa * sb / c2(n);
    (s - e) / (0.5 * (sa + sb) - e)
}

#[test]
fn pca_matches_sklearn() {
    let r = load();
    let p = pca(&r.x, r.n, r.d, 3);
    let ratio = list(&r.j, "pca_ratio");
    let var = list(&r.j, "pca_var");
    for c in 0..3 {
        assert!((p.ratio[c] as f64 - ratio[c]).abs() < 1e-4, "ratio {c}: {} vs {}", p.ratio[c], ratio[c]);
        assert!((p.variance[c] as f64 - var[c]).abs() / var[c] < 1e-4, "variance {c}");
    }
    let comps = list(&r.j, "pca_components");
    for c in 0..3 {
        let dot: f64 = (0..r.d).map(|t| p.components[c * r.d + t] as f64 * comps[c * r.d + t]).sum();
        assert!(dot.abs() > 0.9999, "component {c} direction: |cos| = {}", dot.abs());
    }
    // The projections agree up to sign per axis.
    let proj = list(&r.j, "pca_proj");
    for c in 0..3 {
        let s: f64 = (0..r.n).map(|i| p.proj[i * 3 + c] as f64 * proj[i * 3 + c]).sum::<f64>().signum();
        let err = (0..r.n).map(|i| (p.proj[i * 3 + c] as f64 * s - proj[i * 3 + c]).abs()).fold(0.0, f64::max);
        assert!(err < 1e-3, "projection {c} max error {err}");
    }
}

#[test]
fn kmeans_matches_sklearn_inertia_and_labels() {
    let r = load();
    let k = kmeans(&r.x, r.n, r.d, 4, 10, 0);
    let want = num(&r.j, "kmeans_inertia");
    println!("k-means inertia {:.3} (sklearn {want:.3})", k.inertia);
    assert!((k.inertia - want).abs() / want < 1e-3, "inertia {} vs sklearn {want}", k.inertia);
    let labels: Vec<i64> = k.labels.iter().map(|v| *v as i64).collect();
    assert!(ari(&labels, &r.y) > 0.99);
}

#[test]
fn hdbscan_agrees_with_sklearn() {
    let r = load();
    let mine: Vec<i64> = hdbscan(&r.x, r.n, r.d, 10, 5).iter().map(|v| *v as i64).collect();
    let theirs: Vec<i64> = list(&r.j, "hdbscan_labels").iter().map(|v| *v as i64).collect();
    let a = ari(&mine, &theirs);
    println!("HDBSCAN ARI with sklearn {a:.4}");
    assert!(a > 0.9, "ARI with sklearn HDBSCAN {a}");
    let clusters = mine.iter().filter(|v| **v >= 0).collect::<std::collections::HashSet<_>>().len();
    assert_eq!(clusters, 4);
}

#[test]
fn tsne_keeps_neighbours_like_sklearn() {
    let r = load();
    // Our trustworthiness on sklearn's own map gives sklearn's figure.
    let theirs: Vec<f32> = list(&r.j, "tsne_y").iter().map(|v| *v as f32).collect();
    let tt = trustworthiness(&r.x, r.d, &theirs, 3, r.n, 10) as f64;
    assert!((tt - num(&r.j, "tsne_trust")).abs() < 1e-4, "trustworthiness {tt}");
    // Exact repulsion and Barnes–Hut both.
    for exact_below in [10_000, 0] {
        let y = tsne(&r.x, r.n, r.d, TsneOptions { exact_below, ..Default::default() }, &mut |_, _| true);
        let t = trustworthiness(&r.x, r.d, &y, 3, r.n, 10) as f64;
        let want = num(&r.j, "tsne_trust");
        println!("t-SNE trustworthiness {t:.4} (sklearn {want:.4}), exact_below {exact_below}");
        assert!(t > want - 0.02, "t-SNE trustworthiness {t} vs sklearn {want} (exact_below {exact_below})");
        // The blobs stay apart: every point's 10 nearest map neighbours share its label.
        // (Not k-means with k = 4: at θ = 0.5 Barnes–Hut can leave one blob in two
        // well-separated pieces, which is ordinary t-SNE and sklearn does it too, and k-means
        // then merges two blobs to pay for the split.)
        let purity = map_purity(&y, 3, &r.y, 10);
        println!("10-NN label purity on the map {purity:.4}");
        assert!(purity > 0.99, "t-SNE map mixes the blobs: 10-NN purity {purity} (exact_below {exact_below})");
    }
}

#[test]
fn umap_curve_and_map_match_umap_learn() {
    let r = load();
    let (a, b) = umap_ab(0.1, 1.0);
    if let (Some(wa), Some(wb)) = (r.j.get("umap_a").and_then(Json::as_f64), r.j.get("umap_b").and_then(Json::as_f64)) {
        assert!((a as f64 - wa).abs() < 0.02 && (b as f64 - wb).abs() < 0.01, "a/b {a} {b} vs {wa} {wb}");
    }
    let mut steps = 0;
    let y = umap(&r.x, r.n, r.d, UmapOptions::default(), &mut |_, _| {
        steps += 1;
        true
    });
    assert!(steps > 5, "the layout is reported while it forms");
    let t = trustworthiness(&r.x, r.d, &y, 3, r.n, 10) as f64;
    let want = r.j.get("umap_trust").and_then(Json::as_f64).unwrap_or(0.95);
    println!("UMAP trustworthiness {t:.4} (umap-learn {want:.4}); a {a:.4} b {b:.4}");
    assert!(t > want - 0.03, "UMAP trustworthiness {t} vs umap-learn {want}");
    let k = kmeans(&y, r.n, 3, 4, 4, 1);
    let l: Vec<i64> = k.labels.iter().map(|v| *v as i64).collect();
    assert!(ari(&l, &r.y) > 0.95);
}

#[test]
fn duplicates_outliers_and_placement() {
    let r = load();
    // Rows 0..10 copied with a tiny change are near duplicates of their originals.
    let mut x = r.x.clone();
    for i in 0..10 {
        let row: Vec<f32> = r.x[i * r.d..(i + 1) * r.d].iter().map(|v| v * 1.0001).collect();
        x.extend(row);
    }
    let n = r.n + 10;
    let g = near_duplicate_groups(&x, n, r.d, 0.99999);
    for i in 0..10 {
        assert!(g[i] >= 0 && g[i] == g[r.n + i], "row {i} and its copy share a group");
    }
    // A far point is the top outlier.
    let mut x2 = r.x.clone();
    x2.extend(std::iter::repeat_n(100.0f32, r.d));
    let (_, dist) = knn(&x2, r.n + 1, r.d, 5);
    let s = outlier_scores(&dist, r.n + 1, 5);
    assert_eq!(s[r.n], 1.0);
    // Placing the fitted rows again puts them on (or right next to) themselves.
    let p = pca(&r.x, r.n, r.d, 3);
    let placed = place(&r.x, &p.proj, r.n, r.d, 3, &r.x[..30 * r.d], 1);
    for i in 0..30 {
        for c in 0..3 {
            assert!((placed[i * 3 + c] - p.proj[i * 3 + c]).abs() < 1e-3);
        }
    }
    assert!(neighbours_kept(&r.x, r.d, &p.proj, 3, r.n, 10) > 0.3);
}

// ---------------------------------------------------------------------------------------------
// Round two: `fixtures/manifold_ref2.json` (2,040 rows, 16-D: six blobs of different spread plus
// 40 uniform outliers) with sklearn `LocalOutlierFactor(n_neighbors=20)` scores and umap-learn
// trustworthiness (mean of seeds 0–2, spectral and PCA starts), from
// `native/.work/data3d2/make_ref2.py`.

fn load2() -> (usize, usize, Vec<f32>, Json) {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/manifold_ref2.json")).unwrap();
    let j = Json::parse(&text).unwrap();
    let x: Vec<f32> = list(&j, "x").into_iter().map(|v| v as f32).collect();
    (num(&j, "n") as usize, num(&j, "d") as usize, x, j)
}

#[test]
fn lof_matches_sklearn() {
    let (n, d, x, j) = load2();
    let (idx, dist) = knn(&x, n, d, 20);
    let ours = lof(&idx, &dist, n, 20);
    let want = list(&j, "lof");
    let worst = ours.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs() / b.abs().max(1.0)).fold(0.0, f64::max);
    println!("LOF: worst relative difference to sklearn {worst:.2e}");
    assert!(worst < 1e-3, "LOF differs from sklearn by {worst}");
    // The 40 uniform rows are the most outlying ones.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| ours[*b].total_cmp(&ours[*a]));
    let top: usize = order[..40].iter().filter(|&&i| i >= n - 40).count();
    assert!(top >= 36, "{top} of the 40 planted outliers in the top 40");
}

#[test]
fn hnsw_recall_against_exact() {
    // 20,000 clustered rows in 32-D (the working space of the 3-D view).
    let (n, d, k) = (20_000usize, 32usize, 15usize);
    let mut rng = Rng::new(11);
    let centres: Vec<f32> = (0..40 * d).map(|_| rng.normal() * 6.0).collect();
    let mut x = vec![0f32; n * d];
    for i in 0..n {
        let c = rng.below(40);
        let spread = 0.5 + (c % 4) as f32;
        for t in 0..d {
            x[i * d + t] = centres[c * d + t] + rng.normal() * spread;
        }
    }
    let t0 = std::time::Instant::now();
    let (exact, _) = knn(&x, n, d, k);
    let te = t0.elapsed().as_secs_f32();
    let t1 = std::time::Instant::now();
    let (approx, ad) = modeldive_analysis::ann::knn(&x, n, d, k);
    let ta = t1.elapsed().as_secs_f32();
    let r = modeldive_analysis::ann::recall(&exact, &approx, n, k);
    println!("HNSW recall@{k} {r:.4} ({ta:.2} s) vs exact ({te:.2} s), n {n}");
    assert!(r > 0.97, "recall {r}");
    assert!(ad.chunks(k).all(|w| w.windows(2).all(|p| p[0] <= p[1] + 1e-6)), "sorted");
}

#[test]
fn umap_spectral_start_matches_umap_learn() {
    let (n, d, x, j) = load2();
    let mut ts = Vec::new();
    for seed in 0..3 {
        let y = umap(&x, n, d, UmapOptions { seed, ..Default::default() }, &mut |_, _| true);
        ts.push(trustworthiness(&x, d, &y, 3, n, 10) as f64);
    }
    let t = ts.iter().sum::<f64>() / 3.0;
    let want = num(&j, "umap_trust_spectral");
    println!("UMAP (spectral) trustworthiness {t:.4} vs umap-learn {want:.4}; PCA-start umap-learn {:.4}", num(&j, "umap_trust_pca"));
    assert!(t > want - 0.01, "trustworthiness {t} vs {want}");
    // The spectral start itself exists on a connected graph: a ring of 200 points.
    let ring: Vec<(u32, u32, f32)> = (0..200u32).flat_map(|i| [(i, (i + 1) % 200, 1.0), (i, (i + 2) % 200, 0.5)]).map(|(a, b, w)| if a < b { (a, b, w) } else { (b, a, w) }).collect();
    let s = spectral_start(&ring, 200, 2, 0).expect("connected");
    // The first two non-trivial Laplacian eigenvectors of a ring are a cosine/sine pair: the
    // points lie on a circle.
    let r: Vec<f32> = (0..200).map(|i| (s[i * 2].powi(2) + s[i * 2 + 1].powi(2)).sqrt()).collect();
    let (lo, hi) = r.iter().fold((f32::MAX, 0f32), |a, v| (a.0.min(*v), a.1.max(*v)));
    assert!(lo / hi > 0.9, "ring radii {lo}..{hi}");
    // Two components: no spectral start.
    assert!(spectral_start(&[(0, 1, 1.0), (2, 3, 1.0), (1, 4, 1.0), (3, 5, 1.0)], 6, 2, 0).is_none());
}

#[test]
fn duplicate_rule_for_standardised_tables() {
    // 30,000 rows of a standardised 8-column table (above the exact threshold, so HNSW), 50
    // planted exact copies and 50 copies off by 0.001 sd: cosine 0.995 calls thousands of
    // unrelated rows "duplicates"; MaxAbs(0.01) finds exactly the planted pairs.
    let (n0, d) = (30_000usize, 8usize);
    let mut rng = Rng::new(3);
    let mut x: Vec<f32> = (0..n0 * d).map(|_| rng.normal()).collect();
    for i in 0..100 {
        let row: Vec<f32> = x[i * 97 * d..(i * 97 + 1) * d].iter().map(|v| if i < 50 { *v } else { v + 0.001 }).collect();
        x.extend(row);
    }
    let n = n0 + 100;
    let g = near_duplicates(&x, n, d, DupRule::MaxAbs(0.01));
    let flagged = g.iter().filter(|v| **v >= 0).count();
    for i in 0..100 {
        assert!(g[i * 97] >= 0 && g[i * 97] == g[n0 + i], "pair {i}");
    }
    assert_eq!(flagged, 200, "only the planted pairs");
    let cos = near_duplicates(&x, n, d, DupRule::Cosine(0.995));
    let fc = cos.iter().filter(|v| **v >= 0).count();
    println!("standardised table, {n} rows: MaxAbs(0.01) flags {flagged}; cosine ≥ 0.995 flags {fc}");
}

/// Fraction of each point's `k` nearest neighbours in `y` (`dims` columns) with its label.
fn map_purity(y: &[f32], dims: usize, labels: &[i64], k: usize) -> f64 {
    let n = labels.len();
    let mut same = 0usize;
    for i in 0..n {
        let mut d: Vec<(f32, usize)> = (0..n).filter(|&j| j != i).map(|j| {
            ((0..dims).map(|c| (y[i * dims + c] - y[j * dims + c]).powi(2)).sum::<f32>(), j)
        }).collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        same += d[..k].iter().filter(|(_, j)| labels[*j] == labels[i]).count();
    }
    same as f64 / (n * k) as f64
}
