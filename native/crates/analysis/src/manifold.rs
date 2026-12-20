//! Maps of many vectors: projection to three dimensions (PCA, t-SNE, UMAP), clustering (k-means,
//! a light HDBSCAN), near-duplicate groups and outlier scores — own code, no libraries. The
//! Datasets 3-D view uses these on row embeddings; everything takes row-major `f32` matrices
//! (`n × d`) and is deterministic for a given seed.
//!
//! Scale: PCA, k-means and the out-of-sample placement run on every row; the neighbour-graph
//! methods (t-SNE, UMAP, HDBSCAN) fit on at most a few thousand rows (`fit` sample) and place
//! the rest next to their nearest fitted neighbours (`place`).

use crate::linalg::{eigh, threads, Matrix};

/// A small deterministic generator (SplitMix64).
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-7), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// Run `f(start, end)` over `0..n` in contiguous chunks on every core; results in order.
fn par<T: Send>(n: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let t = threads().clamp(1, 16).min(n.max(1));
    let per = n.div_ceil(t).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..t).map(|k| (k * per, ((k + 1) * per).min(n))).filter(|(a, b)| a < b).map(|(a, b)| {
            let f = &f;
            s.spawn(move || f(a, b))
        }).collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    })
}

fn d2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

// ---------------------------------------------------------------------------------------------
// PCA

pub struct Pca {
    pub mean: Vec<f32>,
    /// `k × d`, unit rows, by decreasing variance.
    pub components: Vec<f32>,
    pub variance: Vec<f32>,
    /// Fraction of the total variance per component.
    pub ratio: Vec<f32>,
    /// `n × k` projections.
    pub proj: Vec<f32>,
    pub k: usize,
}

/// Principal components by block subspace iteration on the centred data (never forms the
/// `d × d` covariance), with a Rayleigh–Ritz step; signs fixed so the largest loading is positive
/// (as `sklearn` does with `svd_flip` on U, close enough for comparisons up to sign).
pub fn pca(x: &[f32], n: usize, d: usize, k: usize) -> Pca {
    let k = k.min(d).min(n.max(1));
    let mut mean = vec![0f32; d];
    for r in x.chunks_exact(d) {
        for (m, v) in mean.iter_mut().zip(r) {
            *m += v;
        }
    }
    mean.iter_mut().for_each(|m| *m /= n.max(1) as f32);
    let total: f64 = x.chunks_exact(d).map(|r| r.iter().zip(&mean).map(|(v, m)| ((v - m) as f64).powi(2)).sum::<f64>()).sum::<f64>() / (n.max(2) - 1) as f64;
    if k == 0 || n < 2 {
        return Pca { mean, components: Vec::new(), variance: Vec::new(), ratio: Vec::new(), proj: vec![0.0; n * k], k };
    }
    let q = (k + 10).min(d);
    let mut rng = Rng::new(7);
    // Q: d × q (column blocks stored as q rows of d).
    let mut basis: Vec<Vec<f64>> = (0..q).map(|_| (0..d).map(|_| rng.normal() as f64).collect()).collect();
    orthonormalise(&mut basis);
    // C·Q = Xcᵀ (Xc Q) / (n-1)
    let apply = |basis: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        let parts = par(n, |a, b| {
            let mut acc = vec![vec![0f64; d]; q];
            let mut t = vec![0f64; q];
            for r in a..b {
                let row = &x[r * d..(r + 1) * d];
                for (j, bj) in basis.iter().enumerate() {
                    t[j] = row.iter().zip(&mean).zip(bj).map(|((v, m), w)| (v - m) as f64 * w).sum();
                }
                for (j, aj) in acc.iter_mut().enumerate() {
                    let tj = t[j];
                    for ((o, v), m) in aj.iter_mut().zip(row).zip(&mean) {
                        *o += (v - m) as f64 * tj;
                    }
                }
            }
            acc
        });
        let mut out = vec![vec![0f64; d]; q];
        for p in parts {
            for (o, v) in out.iter_mut().zip(p) {
                for (a, b) in o.iter_mut().zip(v) {
                    *a += b / (n - 1) as f64;
                }
            }
        }
        out
    };
    let iters = if d <= 64 { 60 } else { 30 };
    for _ in 0..iters {
        basis = apply(&basis);
        orthonormalise(&mut basis);
    }
    let cq = apply(&basis);
    let mut b = Matrix::zeros(q, q);
    for i in 0..q {
        for j in 0..q {
            b.data[i * q + j] = basis[i].iter().zip(&cq[j]).map(|(a, c)| a * c).sum();
        }
    }
    for i in 0..q {
        for j in 0..i {
            let s = 0.5 * (b.data[i * q + j] + b.data[j * q + i]);
            b.data[i * q + j] = s;
            b.data[j * q + i] = s;
        }
    }
    let (vals, vecs) = eigh(&b, true);
    let vecs = vecs.expect("vectors");
    let mut components = vec![0f32; k * d];
    for c in 0..k {
        let w = vecs.row(c);
        let comp = &mut components[c * d..(c + 1) * d];
        for (j, bj) in basis.iter().enumerate() {
            for (o, v) in comp.iter_mut().zip(bj) {
                *o += (w[j] * v) as f32;
            }
        }
        let norm = comp.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        comp.iter_mut().for_each(|v| *v /= norm);
    }
    let variance: Vec<f32> = vals.iter().take(k).map(|v| v.max(0.0) as f32).collect();
    let ratio = variance.iter().map(|v| (*v as f64 / total.max(1e-30)) as f32).collect();
    let mut proj = project(x, n, d, &mean, &components, k);
    // Sign: the projection's largest-magnitude value positive per component (sklearn's svd_flip).
    for c in 0..k {
        let (mut best, mut bv) = (0f32, 0f32);
        for r in 0..n {
            let v = proj[r * k + c];
            if v.abs() > best {
                best = v.abs();
                bv = v;
            }
        }
        if bv < 0.0 {
            for r in 0..n {
                proj[r * k + c] = -proj[r * k + c];
            }
            for v in &mut components[c * d..(c + 1) * d] {
                *v = -*v;
            }
        }
    }
    Pca { mean, components, variance, ratio, proj, k }
}

/// Rows projected on fitted components.
pub fn project(x: &[f32], n: usize, d: usize, mean: &[f32], comps: &[f32], k: usize) -> Vec<f32> {
    let parts = par(n, |a, b| {
        let mut out = Vec::with_capacity((b - a) * k);
        for r in a..b {
            let row = &x[r * d..(r + 1) * d];
            for c in 0..k {
                out.push(row.iter().zip(mean).zip(&comps[c * d..(c + 1) * d]).map(|((v, m), w)| (v - m) * w).sum());
            }
        }
        out
    });
    parts.concat()
}

fn orthonormalise(b: &mut [Vec<f64>]) {
    for i in 0..b.len() {
        for _ in 0..2 {
            for j in 0..i {
                let dot: f64 = b[i].iter().zip(&b[j]).map(|(a, c)| a * c).sum();
                let bj = b[j].clone();
                b[i].iter_mut().zip(&bj).for_each(|(a, c)| *a -= dot * c);
            }
        }
        let norm = b[i].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 1e-300 {
            let len = b[i].len();
            b[i][i % len] = 1.0;
        } else {
            b[i].iter_mut().for_each(|v| *v /= norm);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Neighbours

/// Exact k nearest neighbours (squared Euclidean), self excluded: `n × k` indices and distances
/// (not squared), nearest first.
pub fn knn(x: &[f32], n: usize, d: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let k = k.min(n.saturating_sub(1));
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    let parts = par(n, |a, b| {
        let mut idx = Vec::with_capacity((b - a) * k);
        let mut dist = Vec::with_capacity((b - a) * k);
        let mut heap: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        for i in a..b {
            heap.clear();
            let xi = &x[i * d..(i + 1) * d];
            let mut worst = f32::INFINITY;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let dd = d2(xi, &x[j * d..(j + 1) * d]);
                if heap.len() < k {
                    heap.push((dd, j as u32));
                    if heap.len() == k {
                        heap.sort_by(|p, q| p.0.total_cmp(&q.0));
                        worst = heap[k - 1].0;
                    }
                } else if dd < worst {
                    let pos = heap.partition_point(|p| p.0 <= dd);
                    heap.insert(pos, (dd, j as u32));
                    heap.pop();
                    worst = heap[k - 1].0;
                }
            }
            heap.sort_by(|p, q| p.0.total_cmp(&q.0));
            for &(dd, j) in heap.iter() {
                idx.push(j);
                dist.push(dd.sqrt());
            }
        }
        (idx, dist)
    });
    let mut idx = Vec::with_capacity(n * k);
    let mut dist = Vec::with_capacity(n * k);
    for (a, b) in parts {
        idx.extend(a);
        dist.extend(b);
    }
    (idx, dist)
}

/// Rows above which neighbour lists come from the HNSW index (`ann`) instead of the exact scan.
pub const EXACT_BELOW: usize = 6000;

/// k-NN, exact for small sets, HNSW above `EXACT_BELOW` rows (recall ≈ 0.98–0.99 at k ≤ 30 on
/// the test sets; see `tests/manifold.rs`).
pub fn knn_auto(x: &[f32], n: usize, d: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    if n <= EXACT_BELOW {
        knn(x, n, d, k)
    } else {
        crate::ann::knn(x, n, d, k)
    }
}

/// Place new rows in a fitted map: each takes the inverse-distance mean of its `k` nearest
/// fitted rows' positions (in the input space), so the far rows of a 100k map land next to
/// what they resemble.
pub fn place(fit_x: &[f32], fit_y: &[f32], m: usize, d: usize, dims: usize, new_x: &[f32], k: usize) -> Vec<f32> {
    let n = new_x.len() / d.max(1);
    let k = k.min(m).max(1);
    let parts = par(n, |a, b| {
        let mut out = Vec::with_capacity((b - a) * dims);
        let mut best: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
        for i in a..b {
            best.clear();
            let xi = &new_x[i * d..(i + 1) * d];
            for j in 0..m {
                let dd = d2(xi, &fit_x[j * d..(j + 1) * d]);
                if best.len() < k || dd < best[best.len() - 1].0 {
                    let pos = best.partition_point(|p| p.0 <= dd);
                    best.insert(pos, (dd, j));
                    best.truncate(k);
                }
            }
            let mut acc = vec![0f32; dims];
            let mut wsum = 0f32;
            for &(dd, j) in &best {
                let w = 1.0 / (dd.sqrt() + 1e-6);
                wsum += w;
                for c in 0..dims {
                    acc[c] += w * fit_y[j * dims + c];
                }
            }
            out.extend(acc.iter().map(|v| v / wsum.max(1e-12)));
        }
        out
    });
    parts.concat()
}

/// Of each row's `k` nearest neighbours in `x`, the fraction also among its `k` nearest in `y`
/// (the "neighbours kept" quality figure shown with a map).
pub fn neighbours_kept(x: &[f32], dx: usize, y: &[f32], dy: usize, n: usize, k: usize) -> f32 {
    let (a, _) = knn(x, n, dx, k);
    let (b, _) = knn(y, n, dy, k);
    let k = a.len() / n.max(1);
    if k == 0 {
        return 1.0;
    }
    let mut hit = 0usize;
    for i in 0..n {
        let bs = &b[i * k..(i + 1) * k];
        hit += a[i * k..(i + 1) * k].iter().filter(|v| bs.contains(v)).count();
    }
    hit as f32 / (n * k) as f32
}

/// sklearn's `trustworthiness` (penalises points brought close in `y` that were far in `x`).
pub fn trustworthiness(x: &[f32], dx: usize, y: &[f32], dy: usize, n: usize, k: usize) -> f32 {
    // Rank of every j for each i in x.
    let mut t = 0f64;
    let (b, _) = knn(y, n, dy, k);
    for i in 0..n {
        let xi = &x[i * dx..(i + 1) * dx];
        let mut order: Vec<(f32, usize)> = (0..n).filter(|&j| j != i).map(|j| (d2(xi, &x[j * dx..(j + 1) * dx]), j)).collect();
        order.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
        let mut rank = vec![0usize; n];
        for (r, &(_, j)) in order.iter().enumerate() {
            rank[j] = r + 1;
        }
        for &j in &b[i * k..(i + 1) * k] {
            let r = rank[j as usize];
            if r > k {
                t += (r - k) as f64;
            }
        }
    }
    let nf = n as f64;
    let kf = k as f64;
    (1.0 - 2.0 / (nf * kf * (2.0 * nf - 3.0 * kf - 1.0)) * t) as f32
}

// ---------------------------------------------------------------------------------------------
// t-SNE

#[derive(Clone, Copy, Debug)]
pub struct TsneOptions {
    pub dims: usize,
    pub perplexity: f32,
    pub iters: usize,
    pub seed: u64,
    /// Barnes–Hut opening angle; exact repulsion below `exact_below` points.
    pub theta: f32,
    pub exact_below: usize,
}

impl Default for TsneOptions {
    fn default() -> Self {
        TsneOptions { dims: 3, perplexity: 30.0, iters: 1000, seed: 0, theta: 0.5, exact_below: 1200 }
    }
}

/// Conditional probabilities for one row from its neighbour distances (squared), by binary
/// search on the precision to match the perplexity.
fn row_affinities(dsq: &[f32], perplexity: f32) -> Vec<f32> {
    let target = perplexity.max(1.0).ln();
    let (mut lo, mut hi, mut beta) = (f64::MIN_POSITIVE, f64::INFINITY, 1.0f64);
    let mut p = vec![0f32; dsq.len()];
    let dmin = dsq.iter().cloned().fold(f32::INFINITY, f32::min) as f64;
    for _ in 0..100 {
        let mut sum = 0f64;
        let mut hsum = 0f64;
        for (o, &dd) in p.iter_mut().zip(dsq) {
            let e = (-(dd as f64 - dmin) * beta).exp();
            *o = e as f32;
            sum += e;
            hsum += (dd as f64 - dmin) * e;
        }
        let sum = sum.max(1e-300);
        let h = beta * hsum / sum + sum.ln();
        p.iter_mut().for_each(|v| *v = (*v as f64 / sum) as f32);
        if (h - target as f64).abs() < 1e-5 {
            break;
        }
        if h > target as f64 {
            lo = beta;
            beta = if hi.is_infinite() { beta * 2.0 } else { 0.5 * (beta + hi) };
        } else {
            hi = beta;
            beta = 0.5 * (beta + lo);
        }
    }
    p
}

/// t-SNE (van der Maaten 2014): sparse input affinities from the `3 × perplexity` nearest
/// neighbours, Student-t output kernel with `max(dims − 1, 1)` degrees of freedom (as sklearn),
/// early exaggeration 12 for 250 steps, momentum 0.5→0.8,
/// gains, learning rate `max(n / 48, 50)` (sklearn's "auto"), PCA start scaled to std 1e-4,
/// Barnes–Hut repulsion (octree in 3-D, quadtree-like in 2-D via the same tree) above
/// `exact_below` points. `on_step(iter, layout)` sees the layout every 25 steps; false stops.
pub fn tsne(x: &[f32], n: usize, d: usize, o: TsneOptions, on_step: &mut dyn FnMut(usize, &[f32]) -> bool) -> Vec<f32> {
    let dims = o.dims.clamp(2, 3);
    if n < 4 {
        return vec![0.0; n * dims];
    }
    let k = ((3.0 * o.perplexity) as usize + 1).min(n - 1);
    let (idx, dist) = knn_auto(x, n, d, k);
    // P: conditional rows, then symmetric (p_ij + p_ji) / 2n as an edge list.
    let mut edges: std::collections::BTreeMap<(u32, u32), f32> = std::collections::BTreeMap::new();
    for i in 0..n {
        let dsq: Vec<f32> = dist[i * k..(i + 1) * k].iter().map(|v| v * v).collect();
        let p = row_affinities(&dsq, o.perplexity.min((n - 1) as f32 / 3.0));
        for (c, &j) in idx[i * k..(i + 1) * k].iter().enumerate() {
            let key = if (i as u32) < j { (i as u32, j) } else { (j, i as u32) };
            *edges.entry(key).or_insert(0.0) += p[c];
        }
    }
    // Each pair is kept once; the symmetric matrix holds it twice, so it sums to 2 × this.
    let total: f32 = 2.0 * edges.values().sum::<f32>().max(1e-12);
    let mut list: Vec<(u32, u32, f32)> = edges.into_iter().map(|((a, b), p)| (a, b, p / total)).collect();
    list.sort_by_key(|e| (e.0, e.1));
    // Start: PCA scaled to std 1e-4 on the first axis.
    let pc = pca(x, n, d, dims);
    let std0 = (pc.proj.iter().step_by(dims).map(|v| v * v).sum::<f32>() / n as f32).sqrt().max(1e-12);
    let mut y: Vec<f32> = pc.proj.iter().map(|v| v / std0 * 1e-4).collect();
    if y.len() < n * dims {
        y.resize(n * dims, 0.0);
    }
    let mut upd = vec![0f32; n * dims];
    let mut gains = vec![1f32; n * dims];
    let lr = (n as f32 / 12.0 / 4.0).max(50.0);
    let alpha = (dims as f32 - 1.0).max(1.0);
    let c = 2.0 * (alpha + 1.0) / alpha;
    let mut grad = vec![0f32; n * dims];
    for it in 0..o.iters {
        let exag = if it < 250 { 12.0 } else { 1.0 };
        let mom = if it < 250 { 0.5 } else { 0.8 };
        grad.iter_mut().for_each(|g| *g = 0.0);
        // Attraction.
        for &(a, b, p) in &list {
            let (a, b) = (a as usize, b as usize);
            let mut dd = 0f32;
            for c in 0..dims {
                let t = y[a * dims + c] - y[b * dims + c];
                dd += t * t;
            }
            let w = c * exag * p * kernel(dd, alpha).0;
            for k in 0..dims {
                let t = y[a * dims + k] - y[b * dims + k];
                grad[a * dims + k] += w * t;
                grad[b * dims + k] -= w * t;
            }
        }
        // Repulsion: Σ_j q_ij² (y_i − y_j) / Z.
        let (rep, z) = if n < o.exact_below { repulse_exact(&y, n, dims, alpha) } else { repulse_bh(&y, n, dims, o.theta, alpha) };
        for i in 0..n * dims {
            grad[i] -= c * rep[i] / z;
        }
        for i in 0..n * dims {
            let same = (grad[i] > 0.0) == (upd[i] > 0.0);
            gains[i] = if same { (gains[i] * 0.8).max(0.01) } else { gains[i] + 0.2 };
            upd[i] = mom * upd[i] - lr * gains[i] * grad[i];
            y[i] += upd[i];
        }
        // Keep it centred.
        for c in 0..dims {
            let m = (0..n).map(|i| y[i * dims + c]).sum::<f32>() / n as f32;
            (0..n).for_each(|i| y[i * dims + c] -= m);
        }
        if (it % 25 == 24 || it + 1 == o.iters) && !on_step(it + 1, &y) {
            break;
        }
    }
    y
}

/// Exact Student-t output kernel: u = (1 + d²/α)^(-1), w = u^((α+1)/2), w·u = u^((α+3)/2).
/// Returns `(u, w, w * u)`: `u` weights attraction, `w` accumulates Z, and `w * u` weights repulsion.
#[inline]
fn kernel(dd: f32, alpha: f32) -> (f32, f32, f32) {
    let u = 1.0 / (1.0 + dd / alpha);
    let w = if alpha == 1.0 { u } else if alpha == 2.0 { u * u.sqrt() } else { u.powf((alpha + 1.0) / 2.0) };
    (u, w, w * u)
}

fn repulse_exact(y: &[f32], n: usize, dims: usize, alpha: f32) -> (Vec<f32>, f32) {
    let parts = par(n, |a, b| {
        let mut f = vec![0f32; (b - a) * dims];
        let mut z = 0f64;
        for i in a..b {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let mut dd = 0f32;
                for c in 0..dims {
                    let t = y[i * dims + c] - y[j * dims + c];
                    dd += t * t;
                }
                let (_, w, wu) = kernel(dd, alpha);
                z += w as f64;
                for c in 0..dims {
                    f[(i - a) * dims + c] += wu * (y[i * dims + c] - y[j * dims + c]);
                }
            }
        }
        (f, z)
    });
    let mut f = Vec::with_capacity(n * dims);
    let mut z = 0f64;
    for (a, b) in parts {
        f.extend(a);
        z += b;
    }
    (f, z.max(1e-12) as f32)
}

/// A Barnes–Hut tree over 2-D or 3-D points (an octree; 2-D uses 4 of the 8 children).
struct Tree {
    nodes: Vec<TNode>,
}

#[derive(Clone)]
struct TNode {
    center: [f32; 3],
    half: f32,
    com: [f32; 3],
    count: u32,
    /// A leaf holds one point (or several identical ones); `u32::MAX` children = leaf.
    point: u32,
    child: [u32; 8],
}

impl Tree {
    fn build(y: &[f32], n: usize, dims: usize) -> Tree {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for i in 0..n {
            for c in 0..dims {
                lo[c] = lo[c].min(y[i * dims + c]);
                hi[c] = hi[c].max(y[i * dims + c]);
            }
        }
        let mut center = [0f32; 3];
        let mut half = 1e-6f32;
        for c in 0..dims {
            center[c] = 0.5 * (lo[c] + hi[c]);
            half = half.max(0.5 * (hi[c] - lo[c]) * 1.0001);
        }
        let root = TNode { center, half, com: [0.0; 3], count: 0, point: u32::MAX, child: [u32::MAX; 8] };
        let mut t = Tree { nodes: Vec::with_capacity(2 * n + 1) };
        t.nodes.push(root);
        for i in 0..n {
            let mut p = [0f32; 3];
            p[..dims].copy_from_slice(&y[i * dims..(i + 1) * dims]);
            t.insert(0, i as u32, p, dims, 0);
        }
        t
    }
    fn octant(c: [f32; 3], p: [f32; 3], dims: usize) -> usize {
        (0..dims).map(|k| ((p[k] >= c[k]) as usize) << k).sum()
    }
    fn insert(&mut self, at: usize, i: u32, p: [f32; 3], dims: usize, depth: usize) {
        let node = &mut self.nodes[at];
        let cnt = node.count as f32;
        for c in 0..3 {
            node.com[c] = (node.com[c] * cnt + p[c]) / (cnt + 1.0);
        }
        node.count += 1;
        let leaf = node.child.iter().all(|&c| c == u32::MAX);
        if leaf && node.count == 1 {
            node.point = i;
            return;
        }
        if leaf && depth > 40 {
            // Identical points: keep them together in this leaf.
            return;
        }
        if leaf {
            // Push the existing point down.
            let old = node.point;
            node.point = u32::MAX;
            let old_p = self.nodes[at].com_without(p, cnt);
            self.descend(at, old, old_p, dims, depth);
        }
        self.descend(at, i, p, dims, depth);
    }
    fn descend(&mut self, at: usize, i: u32, p: [f32; 3], dims: usize, depth: usize) {
        let (c, h) = (self.nodes[at].center, self.nodes[at].half);
        let o = Tree::octant(c, p, dims);
        let mut ch = self.nodes[at].child[o];
        if ch == u32::MAX {
            let mut nc = c;
            for k in 0..dims {
                nc[k] += if (o >> k) & 1 == 1 { h * 0.5 } else { -h * 0.5 };
            }
            ch = self.nodes.len() as u32;
            self.nodes.push(TNode { center: nc, half: h * 0.5, com: [0.0; 3], count: 0, point: u32::MAX, child: [u32::MAX; 8] });
            self.nodes[at].child[o] = ch;
        }
        self.insert(ch as usize, i, p, dims, depth + 1);
    }
    fn force(&self, p: [f32; 3], i: u32, dims: usize, theta2: f32, alpha: f32, f: &mut [f32; 3]) -> f64 {
        let mut z = 0f64;
        let mut stack = vec![0usize];
        while let Some(at) = stack.pop() {
            let nd = &self.nodes[at];
            if nd.count == 0 {
                continue;
            }
            let leaf = nd.child.iter().all(|&c| c == u32::MAX);
            if leaf && nd.point == i && nd.count == 1 {
                continue;
            }
            let mut dd = 0f32;
            for c in 0..dims {
                let t = p[c] - nd.com[c];
                dd += t * t;
            }
            let width = 2.0 * nd.half;
            if leaf || width * width < theta2 * dd {
                let mut cnt = nd.count as f32;
                if leaf && nd.point == i {
                    cnt -= 1.0;
                }
                let (_, w, wu) = kernel(dd, alpha);
                z += (cnt * w) as f64;
                let m = cnt * wu;
                for c in 0..dims {
                    f[c] += m * (p[c] - nd.com[c]);
                }
            } else {
                stack.extend(nd.child.iter().filter(|&&c| c != u32::MAX).map(|&c| c as usize));
            }
        }
        z
    }
}

impl TNode {
    /// The position of the single point a leaf held, from its centre of mass before `p` joined.
    fn com_without(&self, p: [f32; 3], before: f32) -> [f32; 3] {
        let mut o = [0f32; 3];
        for c in 0..3 {
            o[c] = (self.com[c] * (before + 1.0) - p[c]) / before.max(1.0);
        }
        o
    }
}

fn repulse_bh(y: &[f32], n: usize, dims: usize, theta: f32, alpha: f32) -> (Vec<f32>, f32) {
    let tree = Tree::build(y, n, dims);
    let parts = par(n, |a, b| {
        let mut out = vec![0f32; (b - a) * dims];
        let mut z = 0f64;
        for i in a..b {
            let mut p = [0f32; 3];
            p[..dims].copy_from_slice(&y[i * dims..(i + 1) * dims]);
            let mut f = [0f32; 3];
            z += tree.force(p, i as u32, dims, theta * theta, alpha, &mut f);
            out[(i - a) * dims..(i - a + 1) * dims].copy_from_slice(&f[..dims]);
        }
        (out, z)
    });
    let mut f = Vec::with_capacity(n * dims);
    let mut z = 0f64;
    for (a, b) in parts {
        f.extend(a);
        z += b;
    }
    (f, z.max(1e-12) as f32)
}

// ---------------------------------------------------------------------------------------------
// UMAP

#[derive(Clone, Copy, Debug)]
pub struct UmapOptions {
    pub dims: usize,
    pub neighbours: usize,
    pub min_dist: f32,
    pub spread: f32,
    /// 0 = umap-learn's choice (`umap_epochs`).
    pub epochs: usize,
    pub negative: usize,
    pub seed: u64,
    /// Start from the graph's Laplacian eigenvectors (as umap-learn); false = PCA start.
    pub spectral: bool,
}

impl Default for UmapOptions {
    fn default() -> Self {
        UmapOptions { dims: 3, neighbours: 15, min_dist: 0.1, spread: 1.0, epochs: 0, negative: 5, seed: 0, spectral: true }
    }
}

/// umap-learn's default number of epochs: 500 up to 10,000 rows, else 200.
pub fn umap_epochs(n: usize) -> usize {
    if n <= 10_000 {
        500
    } else {
        200
    }
}

/// The curve `1 / (1 + a d^(2b))` fitted to UMAP's target (1 below `min_dist`, then
/// `exp(-(d - min_dist) / spread)`) by least squares on a grid, refined by Gauss–Newton.
pub fn umap_ab(min_dist: f32, spread: f32) -> (f32, f32) {
    let xs: Vec<f64> = (1..300).map(|i| i as f64 * spread as f64 * 3.0 / 300.0).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| if x < min_dist as f64 { 1.0 } else { (-(x - min_dist as f64) / spread as f64).exp() }).collect();
    let err = |a: f64, b: f64| xs.iter().zip(&ys).map(|(x, y)| (1.0 / (1.0 + a * x.powf(2.0 * b)) - y).powi(2)).sum::<f64>();
    let (mut a, mut b, mut best) = (1.0, 1.0, f64::INFINITY);
    for ia in 1..60 {
        for ib in 1..40 {
            let (ta, tb) = (ia as f64 * 0.05, ib as f64 * 0.05);
            let e = err(ta, tb);
            if e < best {
                best = e;
                a = ta;
                b = tb;
            }
        }
    }
    for _ in 0..50 {
        // Gauss–Newton on (a, b).
        let (mut jtj, mut jtr) = ([[0f64; 2]; 2], [0f64; 2]);
        for (x, y) in xs.iter().zip(&ys) {
            let xp = x.powf(2.0 * b);
            let den = 1.0 + a * xp;
            let f = 1.0 / den;
            let r = f - y;
            let da = -xp / (den * den);
            let db = -a * xp * 2.0 * x.max(1e-12).ln() / (den * den);
            let j = [da, db];
            for u in 0..2 {
                jtr[u] += j[u] * r;
                for v in 0..2 {
                    jtj[u][v] += j[u] * j[v];
                }
            }
        }
        let det = jtj[0][0] * jtj[1][1] - jtj[0][1] * jtj[1][0];
        if det.abs() < 1e-18 {
            break;
        }
        let sa = (jtj[1][1] * jtr[0] - jtj[0][1] * jtr[1]) / det;
        let sb = (jtj[0][0] * jtr[1] - jtj[1][0] * jtr[0]) / det;
        let (na, nb) = (a - sa, b - sb);
        if na <= 0.0 || nb <= 0.0 || err(na, nb) > err(a, b) {
            break;
        }
        a = na;
        b = nb;
    }
    (a as f32, b as f32)
}

/// UMAP (McInnes et al. 2018): exact k-NN graph, smooth k-NN distances (ρ, σ by binary search to
/// log2 k), fuzzy union, then SGD with negative sampling on the a/b curve. Starts from PCA
/// scaled to ±10 (the reference uses a spectral start; PCA is the documented difference).
pub fn umap(x: &[f32], n: usize, d: usize, o: UmapOptions, on_step: &mut dyn FnMut(usize, &[f32]) -> bool) -> Vec<f32> {
    let dims = o.dims.clamp(2, 3);
    if n < 4 {
        return vec![0.0; n * dims];
    }
    let epochs = if o.epochs == 0 { umap_epochs(n) } else { o.epochs };
    let o = UmapOptions { epochs, ..o };
    // umap-learn's `n_neighbors` counts the row itself: k − 1 others, target log2(k).
    let target = (o.neighbours.max(3) as f64).log2();
    let k = o.neighbours.saturating_sub(1).min(n.saturating_sub(1)).max(2).min(n.saturating_sub(1).max(1));
    let (idx, dist) = knn_auto(x, n, d, k);
    // Membership strengths.
    let mut w: std::collections::BTreeMap<(u32, u32), f32> = std::collections::BTreeMap::new();
    for i in 0..n {
        let ds = &dist[i * k..(i + 1) * k];
        let rho = ds.iter().cloned().find(|v| *v > 0.0).unwrap_or(0.0) as f64;
        let (mut lo, mut hi, mut sigma) = (0.0f64, f64::INFINITY, 1.0f64);
        for _ in 0..64 {
            let s: f64 = ds.iter().map(|&v| (-(((v as f64) - rho).max(0.0)) / sigma).exp()).sum();
            if (s - target).abs() < 1e-5 {
                break;
            }
            if s > target {
                hi = sigma;
                sigma = 0.5 * (lo + hi);
            } else {
                lo = sigma;
                sigma = if hi.is_infinite() { sigma * 2.0 } else { 0.5 * (lo + hi) };
            }
        }
        let mean_d = ds.iter().map(|&v| v as f64).sum::<f64>() / k as f64;
        sigma = sigma.max(1e-3 * mean_d);
        for (c, &j) in idx[i * k..(i + 1) * k].iter().enumerate() {
            let v = (-(((ds[c] as f64) - rho).max(0.0)) / sigma).exp() as f32;
            w.insert((i as u32, j), v);
        }
    }
    let mut graph: Vec<(u32, u32, f32)> = Vec::with_capacity(w.len());
    for (&(i, j), &a) in &w {
        let b = w.get(&(j, i)).copied().unwrap_or(0.0);
        if i < j || b == 0.0 {
            let v = a + b - a * b;
            let (p, q) = if i < j { (i, j) } else { (j, i) };
            graph.push((p, q, v));
        }
    }
    graph.sort_by_key(|e| (e.0, e.1));
    graph.dedup_by_key(|e| (e.0, e.1));
    let wmax = graph.iter().map(|e| e.2).fold(0.0, f32::max).max(1e-12);
    // Edges weaker than wmax / epochs are never sampled (as the reference does).
    graph.retain(|e| e.2 >= wmax / o.epochs as f32);
    let (a, b) = umap_ab(o.min_dist, o.spread);
    // Start: spectral (umap-learn's default) when the graph is connected, else PCA.
    let spectral = if o.spectral { spectral_start(&graph, n, dims, o.seed) } else { None };
    // The optimiser walks the symmetric matrix as umap-learn does: each edge both ways.
    let mut graph: Vec<(u32, u32, f32)> = graph.iter().flat_map(|&(i, j, w)| [(i, j, w), (j, i, w)]).collect();
    graph.sort_by_key(|e| (e.0, e.1));
    let eps: Vec<f32> = graph.iter().map(|e| wmax / e.2).collect();
    let mut y = match spectral {
        Some(v) => v,
        None => {
            let pc = pca(x, n, d, dims);
            let mut y = pc.proj.clone();
            y.resize(n * dims, 0.0);
            y
        }
    };
    let mut rng = Rng::new(o.seed);
    // As umap-learn: tiny noise, then every axis scaled to 0..10.
    for c in 0..dims {
        for i in 0..n {
            y[i * dims + c] += rng.normal() * 1e-4;
        }
        let (lo, hi) = (0..n).fold((f32::INFINITY, f32::NEG_INFINITY), |a, i| (a.0.min(y[i * dims + c]), a.1.max(y[i * dims + c])));
        let span = (hi - lo).max(1e-12);
        for i in 0..n {
            y[i * dims + c] = 10.0 * (y[i * dims + c] - lo) / span;
        }
    }
    let mut next = eps.clone();
    let mut next_neg: Vec<f32> = eps.iter().map(|e| e / o.negative as f32).collect();
    let clip = |v: f32| v.clamp(-4.0, 4.0);
    for epoch in 1..=o.epochs {
        let alpha = 1.0 - (epoch - 1) as f32 / o.epochs as f32;
        for (e, &(i, j, _)) in graph.iter().enumerate() {
            if next[e] > epoch as f32 {
                continue;
            }
            let (i, j) = (i as usize, j as usize);
            let mut dd = 0f32;
            for c in 0..dims {
                let t = y[i * dims + c] - y[j * dims + c];
                dd += t * t;
            }
            if dd > 0.0 {
                let coef = -2.0 * a * b * dd.powf(b - 1.0) / (a * dd.powf(b) + 1.0);
                for c in 0..dims {
                    let g = clip(coef * (y[i * dims + c] - y[j * dims + c]));
                    y[i * dims + c] += g * alpha;
                    y[j * dims + c] -= g * alpha;
                }
            }
            next[e] += eps[e];
            let negs = ((epoch as f32 - next_neg[e]) / (eps[e] / o.negative as f32)).max(0.0) as usize;
            for _ in 0..negs {
                let kx = rng.below(n);
                if kx == i {
                    continue;
                }
                let mut dd = 0f32;
                for c in 0..dims {
                    let t = y[i * dims + c] - y[kx * dims + c];
                    dd += t * t;
                }
                // Coincident rows get no push (umap-learn ≥ 0.4).
                if dd <= 0.0 {
                    continue;
                }
                let coef = 2.0 * b / ((0.001 + dd) * (a * dd.powf(b) + 1.0));
                for c in 0..dims {
                    let g = clip(coef * (y[i * dims + c] - y[kx * dims + c]));
                    y[i * dims + c] += g * alpha;
                }
            }
            next_neg[e] += negs as f32 * eps[e] / o.negative as f32;
        }
        if (epoch % 10 == 0 || epoch == o.epochs) && !on_step(epoch, &y) {
            break;
        }
    }
    y
}

/// Spectral start (umap-learn's `spectral_layout`): the eigenvectors of the symmetric normalised
/// Laplacian with the smallest non-zero eigenvalues, found as the largest of
/// `(I + D^-½ W D^-½) / 2` by block subspace iteration with the trivial vector `√deg` deflated,
/// then a Rayleigh–Ritz step. `None` when the graph has more than one component (umap-learn
/// lays components out separately; we fall back to the PCA start there).
pub fn spectral_start(graph: &[(u32, u32, f32)], n: usize, dims: usize, seed: u64) -> Option<Vec<f32>> {
    if n < dims + 2 {
        return None;
    }
    let mut p: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    let mut deg = vec![0f64; n];
    for &(i, j, w) in graph {
        deg[i as usize] += w as f64;
        deg[j as usize] += w as f64;
        let (a, b) = (find(&mut p, i as usize), find(&mut p, j as usize));
        p[a] = b;
    }
    let root = find(&mut p, 0);
    if (0..n).any(|i| find(&mut p, i) != root) || deg.iter().any(|d| *d <= 0.0) {
        return None;
    }
    let inv: Vec<f64> = deg.iter().map(|d| 1.0 / d.sqrt()).collect();
    let mut v0: Vec<f64> = deg.iter().map(|d| d.sqrt()).collect();
    let s0 = v0.iter().map(|v| v * v).sum::<f64>().sqrt();
    v0.iter_mut().for_each(|v| *v /= s0);
    let b = dims + 6;
    let mut rng = Rng::new(seed ^ 0x5bd1_e995);
    let mut q: Vec<Vec<f64>> = (0..b).map(|_| (0..n).map(|_| rng.normal() as f64).collect()).collect();
    let apply = |v: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = v.iter().map(|x| 0.5 * x).collect();
        for &(i, j, w) in graph {
            let (i, j) = (i as usize, j as usize);
            let c = 0.5 * w as f64 * inv[i] * inv[j];
            out[i] += c * v[j];
            out[j] += c * v[i];
        }
        out
    };
    let deflate = |q: &mut [Vec<f64>]| {
        for v in q.iter_mut() {
            let dot: f64 = v.iter().zip(&v0).map(|(a, c)| a * c).sum();
            v.iter_mut().zip(&v0).for_each(|(a, c)| *a -= dot * c);
        }
        orthonormalise(q);
    };
    deflate(&mut q);
    let iters = if n > 20_000 { 200 } else { 400 };
    for _ in 0..iters {
        let mut next: Vec<Vec<f64>> = std::thread::scope(|s| {
            let hs: Vec<_> = q.iter().map(|v| s.spawn(|| apply(v))).collect();
            hs.into_iter().map(|h| h.join().expect("worker")).collect()
        });
        deflate(&mut next);
        q = next;
    }
    // Rayleigh–Ritz.
    let aq: Vec<Vec<f64>> = q.iter().map(|v| apply(v)).collect();
    let mut m = Matrix::zeros(b, b);
    for r in 0..b {
        for c in 0..b {
            m.data[r * b + c] = q[r].iter().zip(&aq[c]).map(|(a, c)| a * c).sum();
        }
    }
    let (_, vecs) = eigh(&m, true);
    let vecs = vecs?;
    let mut y = vec![0f32; n * dims];
    for c in 0..dims {
        let w = vecs.row(c);
        for i in 0..n {
            let mut acc = 0f64;
            for (j, qj) in q.iter().enumerate() {
                acc += w[j] * qj[i];
            }
            y[i * dims + c] = acc as f32;
        }
    }
    if y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(y)
}

// ---------------------------------------------------------------------------------------------
// Clustering

pub struct KMeans {
    pub labels: Vec<u32>,
    pub centroids: Vec<f32>,
    pub inertia: f64,
}

/// k-means: k-means++ starts (best of `inits`), Lloyd steps to convergence.
pub fn kmeans(x: &[f32], n: usize, d: usize, k: usize, inits: usize, seed: u64) -> KMeans {
    if n == 0 || d == 0 {
        return KMeans { centroids: Vec::new(), labels: Vec::new(), inertia: 0.0 };
    }
    let k = k.clamp(1, n);
    let mut best: Option<KMeans> = None;
    let mut rng = Rng::new(seed);
    for _ in 0..inits.max(1) {
        // k-means++.
        let mut cent = Vec::with_capacity(k * d);
        let first = rng.below(n);
        cent.extend_from_slice(&x[first * d..(first + 1) * d]);
        let mut near: Vec<f32> = (0..n).map(|i| d2(&x[i * d..(i + 1) * d], &cent[0..d])).collect();
        for _ in 1..k {
            let total: f64 = near.iter().map(|v| *v as f64).sum();
            let mut pick = rng.unit() as f64 * total;
            let mut chosen = n - 1;
            for (i, v) in near.iter().enumerate() {
                pick -= *v as f64;
                if pick <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            let c0 = cent.len();
            cent.extend_from_slice(&x[chosen * d..(chosen + 1) * d]);
            for i in 0..n {
                near[i] = near[i].min(d2(&x[i * d..(i + 1) * d], &cent[c0..c0 + d]));
            }
        }
        let mut labels = vec![0u32; n];
        let mut inertia = 0f64;
        for _ in 0..300 {
            let parts = par(n, |a, b| {
                let mut l = Vec::with_capacity(b - a);
                let mut s = 0f64;
                for i in a..b {
                    let xi = &x[i * d..(i + 1) * d];
                    let (mut bj, mut bd) = (0usize, f32::INFINITY);
                    for j in 0..k {
                        let dd = d2(xi, &cent[j * d..(j + 1) * d]);
                        if dd < bd {
                            bd = dd;
                            bj = j;
                        }
                    }
                    l.push(bj as u32);
                    s += bd as f64;
                }
                (l, s)
            });
            let mut nl = Vec::with_capacity(n);
            inertia = 0.0;
            for (l, s) in parts {
                nl.extend(l);
                inertia += s;
            }
            let changed = nl != labels;
            labels = nl;
            let mut sums = vec![0f64; k * d];
            let mut counts = vec![0usize; k];
            for i in 0..n {
                let c = labels[i] as usize;
                counts[c] += 1;
                for (s, v) in sums[c * d..(c + 1) * d].iter_mut().zip(&x[i * d..(i + 1) * d]) {
                    *s += *v as f64;
                }
            }
            let old = cent.clone();
            for c in 0..k {
                if counts[c] > 0 {
                    for t in 0..d {
                        cent[c * d + t] = (sums[c * d + t] / counts[c] as f64) as f32;
                    }
                }
            }
            if !changed && old == cent {
                break;
            }
        }
        if best.as_ref().is_none_or(|b| inertia < b.inertia) {
            best = Some(KMeans { labels, centroids: cent, inertia });
        }
    }
    best.expect("one start")
}

/// A light HDBSCAN: core distances (`min_samples`-th neighbour), the minimum spanning tree of
/// the mutual-reachability graph (Prim, O(n²)), the single-linkage hierarchy condensed with
/// `min_cluster_size`, and clusters chosen by excess of mass. Noise is `-1`.
pub fn hdbscan(x: &[f32], n: usize, d: usize, min_cluster_size: usize, min_samples: usize) -> Vec<i32> {
    let mcs = min_cluster_size.max(2);
    if n < mcs {
        return vec![-1; n];
    }
    let ms = min_samples.clamp(1, n - 1);
    let (_, kd) = knn(x, n, d, ms);
    // sklearn counts the point itself as its first neighbour: core = distance to the
    // (min_samples − 1)-th other point.
    let core: Vec<f32> = (0..n).map(|i| if ms <= 1 { 0.0 } else { kd[i * ms + ms - 2] }).collect();
    // Prim.
    let mut in_tree = vec![false; n];
    let mut best = vec![f32::INFINITY; n];
    let mut from = vec![0usize; n];
    let mut edges: Vec<(f32, usize, usize)> = Vec::with_capacity(n - 1);
    let mut cur = 0usize;
    in_tree[0] = true;
    for _ in 1..n {
        let xc = &x[cur * d..(cur + 1) * d];
        for j in 0..n {
            if in_tree[j] {
                continue;
            }
            let m = d2(xc, &x[j * d..(j + 1) * d]).sqrt().max(core[cur]).max(core[j]);
            if m < best[j] {
                best[j] = m;
                from[j] = cur;
            }
        }
        let (mut bj, mut bv) = (usize::MAX, f32::INFINITY);
        for j in 0..n {
            if !in_tree[j] && best[j] < bv {
                bv = best[j];
                bj = j;
            }
        }
        if bj == usize::MAX {
            break;
        }
        in_tree[bj] = true;
        edges.push((bv, from[bj], bj));
        cur = bj;
    }
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Single linkage dendrogram: node ids 0..n leaves, n.. merges.
    let mut parent: Vec<usize> = (0..2 * n).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    let mut kids: Vec<(usize, usize, f32)> = Vec::with_capacity(n);
    let mut size = vec![1usize; 2 * n];
    for (w, a, b) in &edges {
        let (ra, rb) = (find(&mut parent, *a), find(&mut parent, *b));
        let id = n + kids.len();
        parent[ra] = id;
        parent[rb] = id;
        size[id] = size[ra] + size[rb];
        kids.push((ra, rb, *w));
    }
    let root = n + kids.len() - 1;
    // Condense: walk from the root; a split where both sides have ≥ mcs points makes two new
    // clusters, otherwise the small side's points "fall out" at λ = 1/distance.
    struct Cl {
        birth: f64,
        stability: f64,
        children: Vec<usize>,
        points: Vec<usize>,
    }
    let mut cls: Vec<Cl> = vec![Cl { birth: 0.0, stability: 0.0, children: Vec::new(), points: Vec::new() }];
    let lam = |w: f32| if w > 0.0 { 1.0 / w as f64 } else { 1e12 };
    let leaves_of = |node: usize, out: &mut Vec<usize>| {
        let mut st = vec![node];
        while let Some(v) = st.pop() {
            if v < n {
                out.push(v);
            } else {
                let (a, b, _) = kids[v - n];
                st.push(a);
                st.push(b);
            }
        }
    };
    let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
    while let Some((node, c)) = stack.pop() {
        if node < n {
            cls[c].points.push(node);
            continue;
        }
        let (a, b, w) = kids[node - n];
        let l = lam(w);
        let (sa, sb) = (size[a], size[b]);
        if sa >= mcs && sb >= mcs {
            for side in [a, b] {
                let id = cls.len();
                cls.push(Cl { birth: l, stability: 0.0, children: Vec::new(), points: Vec::new() });
                cls[c].children.push(id);
                // Points leaving the parent at λ: they count for the parent up to now.
                cls[c].stability += (l - cls[c].birth) * size[side] as f64;
                stack.push((side, id));
            }
        } else {
            for (side, s) in [(a, sa), (b, sb)] {
                if s >= mcs {
                    stack.push((side, c));
                } else {
                    let mut pts = Vec::new();
                    leaves_of(side, &mut pts);
                    cls[c].stability += (l - cls[c].birth) * pts.len() as f64;
                    cls[c].points.extend(pts);
                }
            }
        }
    }
    // Excess of mass, bottom-up (children have larger ids than parents).
    let m = cls.len();
    let mut selected = vec![false; m];
    let mut score = vec![0f64; m];
    for c in (0..m).rev() {
        let child_sum: f64 = cls[c].children.iter().map(|&k| score[k]).sum();
        if cls[c].children.is_empty() || cls[c].stability >= child_sum {
            score[c] = cls[c].stability;
            selected[c] = true;
        } else {
            score[c] = child_sum;
        }
    }
    // The root is never a cluster (sklearn's default without allow_single_cluster).
    selected[0] = false;
    // Keep only the top-most selected ones.
    let mut labels = vec![-1i32; n];
    let mut next = 0i32;
    let mut st = vec![0usize];
    while let Some(c) = st.pop() {
        if selected[c] {
            let mut pts = Vec::new();
            let mut s2 = vec![c];
            while let Some(v) = s2.pop() {
                pts.extend(cls[v].points.iter().copied());
                s2.extend(cls[v].children.iter().copied());
            }
            for p in pts {
                labels[p] = next;
            }
            next += 1;
        } else {
            st.extend(cls[c].children.iter().copied());
        }
    }
    labels
}

// ---------------------------------------------------------------------------------------------
// Duplicates and outliers

/// What makes two rows near duplicates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DupRule {
    /// Cosine similarity at least this (model embeddings, whose length carries little).
    Cosine(f32),
    /// Every column within this many units (standardised tables: within this many standard
    /// deviations). Cosine is wrong there: rows near the mean point anywhere, and a row and
    /// twice the row are "identical" — the 37k false groups of round one at 120k rows.
    MaxAbs(f32),
}

/// Rows whose cosine similarity is at least `threshold` joined into groups (union–find over
/// each row's 8 nearest neighbours). Returns a group id per row; `-1` for rows with no near twin.
pub fn near_duplicate_groups(x: &[f32], n: usize, d: usize, threshold: f32) -> Vec<i32> {
    near_duplicates(x, n, d, DupRule::Cosine(threshold))
}

/// Near-duplicate groups under `rule`: candidates are each row's 8 nearest neighbours (exact
/// below `EXACT_BELOW` rows, HNSW above — unit rows for cosine), every candidate pair is then
/// checked exactly, and pairs passing are joined by union–find. `-1` = no near twin.
pub fn near_duplicates(x: &[f32], n: usize, d: usize, rule: DupRule) -> Vec<i32> {
    let space: std::borrow::Cow<[f32]> = match rule {
        DupRule::Cosine(_) => {
            let mut unit = x[..n * d].to_vec();
            for r in unit.chunks_exact_mut(d) {
                let s = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                r.iter_mut().for_each(|v| *v /= s);
            }
            std::borrow::Cow::Owned(unit)
        }
        DupRule::MaxAbs(_) => std::borrow::Cow::Borrowed(&x[..n * d]),
    };
    let k = 8.min(n.saturating_sub(1));
    if k == 0 {
        return vec![-1; n];
    }
    let (idx, _) = knn_auto(&space, n, d, k);
    let same = |i: usize, j: usize| -> bool {
        let (a, b) = (&space[i * d..(i + 1) * d], &space[j * d..(j + 1) * d]);
        match rule {
            DupRule::Cosine(t) => a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>() >= t,
            DupRule::MaxAbs(t) => a.iter().zip(b).all(|(p, q)| (p - q).abs() <= t),
        }
    };
    let mut p: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    let mut has = vec![false; n];
    for i in 0..n {
        for c in 0..k {
            let j = idx[i * k + c] as usize;
            if j != i && same(i, j) {
                let (a, b) = (find(&mut p, i), find(&mut p, j));
                p[a] = b;
                has[i] = true;
                has[j] = true;
            }
        }
    }
    let mut ids = std::collections::HashMap::new();
    (0..n)
        .map(|i| {
            if !has[i] {
                return -1;
            }
            let r = find(&mut p, i);
            let next = ids.len() as i32;
            *ids.entry(r).or_insert(next)
        })
        .collect()
}

/// Outlier score per row in 0..1: the rank of its mean distance to its `k` nearest neighbours
/// (1 = the most isolated row), from a k-NN already computed.
pub fn outlier_scores(dist: &[f32], n: usize, k: usize) -> Vec<f32> {
    if k == 0 || n == 0 {
        return vec![0.0; n];
    }
    let mean: Vec<f32> = (0..n).map(|i| dist[i * k..(i + 1) * k].iter().sum::<f32>() / k as f32).collect();
    ranks01(&mean)
}

/// Values replaced by their rank scaled to 0..1.
pub fn ranks01(v: &[f32]) -> Vec<f32> {
    let n = v.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
    let mut out = vec![0f32; n];
    for (r, i) in order.into_iter().enumerate() {
        out[i] = r as f32 / (n - 1).max(1) as f32;
    }
    out
}

/// Local Outlier Factor (Breunig et al. 2000) as sklearn's `LocalOutlierFactor` computes it
/// (`-negative_outlier_factor_`): from each row's `k` nearest neighbours (self excluded,
/// distances not squared), reach-dist(p, o) = max(k-distance(o), d(p, o)), lrd = 1 / (mean
/// reach-dist + 1e-10), LOF(p) = mean lrd of its neighbours / lrd(p). ≈1 inside, ≫1 isolated.
pub fn lof(idx: &[u32], dist: &[f32], n: usize, k: usize) -> Vec<f32> {
    if k == 0 || n == 0 {
        return vec![1.0; n];
    }
    let kd: Vec<f32> = (0..n).map(|i| dist[i * k + k - 1]).collect();
    let lrd: Vec<f64> = (0..n)
        .map(|i| {
            let s: f64 = (0..k).map(|c| (dist[i * k + c].max(kd[idx[i * k + c] as usize])) as f64).sum();
            1.0 / (s / k as f64 + 1e-10)
        })
        .collect();
    (0..n).map(|i| ((0..k).map(|c| lrd[idx[i * k + c] as usize]).sum::<f64>() / k as f64 / lrd[i]) as f32).collect()
}

/// Columns scaled to zero mean, unit variance (constant columns become zero).
pub fn standardise(x: &mut [f32], n: usize, d: usize) {
    for c in 0..d {
        let m = (0..n).map(|i| x[i * d + c] as f64).sum::<f64>() / n.max(1) as f64;
        let v = (0..n).map(|i| (x[i * d + c] as f64 - m).powi(2)).sum::<f64>() / n.max(1) as f64;
        let s = v.sqrt();
        for i in 0..n {
            x[i * d + c] = if s > 1e-12 { ((x[i * d + c] as f64 - m) / s) as f32 } else { 0.0 };
        }
    }
}
