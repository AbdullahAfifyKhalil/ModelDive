//! Approximate nearest neighbours: an own HNSW index (Malkov & Yashunin 2016, "Efficient and
//! robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs")
//! — layered proximity graphs, greedy descent from the top layer, beam search (`ef`) on the
//! lower ones, and the neighbour-selection heuristic (algorithm 4) that keeps links pointing in
//! different directions, which is what keeps recall high on clustered data. Squared Euclidean
//! distance on row-major `f32` rows. Built on every core: the first rows go in one by one, the
//! rest in parallel with one lock per node and layer.
//!
//! Used by the Datasets 3-D maps (`manifold::knn_auto`) so UMAP/t-SNE, LOF, near-duplicates and
//! the placement of unfitted rows no longer need an `n²` scan.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering as AtOrd};
use std::sync::{Mutex, RwLock};

use crate::linalg::threads;

#[derive(Clone, Copy, PartialEq)]
struct Far(f32, u32);
impl Eq for Far {}
impl PartialOrd for Far {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Far {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}
/// Min-heap entry (nearest first).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Near(std::cmp::Reverse<Far>);

pub struct Options {
    /// Links per node above layer 0 (layer 0 keeps twice as many).
    pub m: usize,
    /// Beam width while building.
    pub ef_construction: usize,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options { m: 16, ef_construction: 100, seed: 7 }
    }
}

pub struct Hnsw<'a> {
    x: &'a [f32],
    d: usize,
    n: usize,
    m: usize,
    level: Vec<u8>,
    /// `links[l][i]`: node `i`'s neighbours on layer `l` (empty above its level).
    links: Vec<Vec<Mutex<Vec<u32>>>>,
    /// (entry node, top layer).
    entry: RwLock<(u32, usize)>,
}

#[inline]
fn d2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for (x, y) in a.iter().zip(b) {
        let t = x - y;
        s += t * t;
    }
    s
}

impl<'a> Hnsw<'a> {
    /// Index every row of `x` (`n × d`).
    pub fn build(x: &'a [f32], n: usize, d: usize, o: &Options) -> Hnsw<'a> {
        let m = o.m.max(4);
        let ml = 1.0 / (m as f64).ln();
        let mut s = o.seed ^ 0x9E37_79B9_7F4A_7C15;
        let level: Vec<u8> = (0..n)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                ((-u.ln() * ml) as usize).min(12) as u8
            })
            .collect();
        let top = level.iter().copied().max().unwrap_or(0) as usize;
        let links = (0..=top).map(|l| (0..n).map(|i| Mutex::new(if level[i] as usize >= l { Vec::with_capacity(if l == 0 { 2 * m } else { m }) } else { Vec::new() })).collect()).collect();
        let h = Hnsw { x, d, n, m, level, links, entry: RwLock::new((0, 0)) };
        if n == 0 {
            return h;
        }
        *h.entry.write().expect("entry") = (0, h.level[0] as usize);
        let serial = n.min(1000);
        for i in 1..serial {
            h.insert(i, o.ef_construction);
        }
        if serial < n {
            let next = AtomicUsize::new(serial);
            std::thread::scope(|sc| {
                for _ in 0..threads().clamp(1, 16) {
                    sc.spawn(|| loop {
                        let i = next.fetch_add(1, AtOrd::Relaxed);
                        if i >= n {
                            break;
                        }
                        h.insert(i, o.ef_construction);
                    });
                }
            });
        }
        h
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.x[i * self.d..(i + 1) * self.d]
    }

    fn cap(&self, l: usize) -> usize {
        if l == 0 {
            2 * self.m
        } else {
            self.m
        }
    }

    fn insert(&self, i: usize, ef: usize) {
        let q = self.row(i);
        let li = self.level[i] as usize;
        let (mut ep, top) = *self.entry.read().expect("entry");
        let mut ep_d = d2(q, self.row(ep as usize));
        // Greedy descent through the layers above this node's level.
        let mut l = top;
        while l > li {
            (ep, ep_d) = self.greedy(q, ep, ep_d, l);
            l -= 1;
        }
        let mut eps = vec![Far(ep_d, ep)];
        for l in (0..=li.min(top)).rev() {
            let found = self.search_layer(q, &eps, ef, l, Some(i as u32));
            let chosen = self.select(&found, self.m);
            *self.links[l][i].lock().expect("links") = chosen.iter().map(|f| f.1).collect();
            for f in &chosen {
                let j = f.1 as usize;
                let mut nb = self.links[l][j].lock().expect("links");
                nb.push(i as u32);
                if nb.len() > self.cap(l) {
                    let pj = self.row(j);
                    let mut c: Vec<Far> = nb.iter().map(|&k| Far(d2(pj, self.row(k as usize)), k)).collect();
                    c.sort();
                    let keep = self.select(&c, self.cap(l));
                    *nb = keep.iter().map(|f| f.1).collect();
                }
            }
            eps = found;
        }
        if li > top {
            let mut e = self.entry.write().expect("entry");
            if li > e.1 {
                *e = (i as u32, li);
            }
        }
    }

    fn greedy(&self, q: &[f32], mut ep: u32, mut ep_d: f32, l: usize) -> (u32, f32) {
        loop {
            let mut moved = false;
            let nb = self.links[l][ep as usize].lock().expect("links").clone();
            for j in nb {
                let dj = d2(q, self.row(j as usize));
                if dj < ep_d {
                    ep_d = dj;
                    ep = j;
                    moved = true;
                }
            }
            if !moved {
                return (ep, ep_d);
            }
        }
    }

    /// Beam search on one layer; the result is sorted nearest first.
    fn search_layer(&self, q: &[f32], eps: &[Far], ef: usize, l: usize, skip: Option<u32>) -> Vec<Far> {
        let mut seen: HashSet<u32> = HashSet::with_capacity(ef * 4);
        let mut cand: BinaryHeap<Near> = BinaryHeap::new();
        let mut best: BinaryHeap<Far> = BinaryHeap::new();
        for &e in eps {
            if seen.insert(e.1) {
                cand.push(Near(std::cmp::Reverse(e)));
                if Some(e.1) != skip {
                    best.push(e);
                }
            }
        }
        while let Some(Near(std::cmp::Reverse(c))) = cand.pop() {
            if best.len() >= ef && c.0 > best.peek().map_or(f32::INFINITY, |b| b.0) {
                break;
            }
            let nb = self.links[l][c.1 as usize].lock().expect("links").clone();
            for j in nb {
                if !seen.insert(j) {
                    continue;
                }
                let dj = d2(q, self.row(j as usize));
                if best.len() < ef || dj < best.peek().map_or(f32::INFINITY, |b| b.0) {
                    cand.push(Near(std::cmp::Reverse(Far(dj, j))));
                    if Some(j) != skip {
                        best.push(Far(dj, j));
                        if best.len() > ef {
                            best.pop();
                        }
                    }
                }
            }
        }
        let mut v = best.into_vec();
        v.sort();
        v
    }

    /// The heuristic: take candidates nearest first, keeping one only if it is nearer to the
    /// new node than to every neighbour already kept; fill up with the closest skipped ones.
    fn select(&self, c: &[Far], m: usize) -> Vec<Far> {
        let mut keep: Vec<Far> = Vec::with_capacity(m);
        let mut skipped = Vec::new();
        for &e in c {
            if keep.len() >= m {
                break;
            }
            let pe = self.row(e.1 as usize);
            if keep.iter().all(|k| d2(pe, self.row(k.1 as usize)) > e.0) {
                keep.push(e);
            } else {
                skipped.push(e);
            }
        }
        for e in skipped {
            if keep.len() >= m {
                break;
            }
            keep.push(e);
        }
        keep
    }

    /// The `k` indexed rows nearest to `q` (squared distances), nearest first. `skip` leaves one
    /// row out (the query itself when it is indexed).
    pub fn search(&self, q: &[f32], k: usize, ef: usize, skip: Option<u32>) -> Vec<(u32, f32)> {
        if self.n == 0 {
            return Vec::new();
        }
        let (mut ep, top) = *self.entry.read().expect("entry");
        let mut ep_d = d2(q, self.row(ep as usize));
        for l in (1..=top).rev() {
            (ep, ep_d) = self.greedy(q, ep, ep_d, l);
        }
        let mut r = self.search_layer(q, &[Far(ep_d, ep)], ef.max(k), 0, skip);
        r.truncate(k);
        r.into_iter().map(|f| (f.1, f.0)).collect()
    }

    pub fn len(&self) -> usize {
        self.n
    }
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// Approximate k-NN of every row among the indexed rows (self excluded), the same layout as
/// `manifold::knn`: `n × k` indices and (not squared) distances, nearest first. Rows with fewer
/// than `k` found (tiny graphs) repeat their last neighbour.
pub fn knn(x: &[f32], n: usize, d: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let k = k.min(n.saturating_sub(1));
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    let h = Hnsw::build(x, n, d, &Options::default());
    let ef = (k * 3).max(64);
    query_all(&h, x, n, d, k, ef, true)
}

/// For every row of `q` (`nq × d`), its `k` nearest indexed rows (indices, not squared
/// distances). `exclude_self`: the queries are the indexed rows and row `i` skips itself.
pub fn query_all(h: &Hnsw, q: &[f32], nq: usize, d: usize, k: usize, ef: usize, exclude_self: bool) -> (Vec<u32>, Vec<f32>) {
    let t = threads().clamp(1, 16).min(nq.max(1));
    let per = nq.div_ceil(t).max(1);
    let parts: Vec<(Vec<u32>, Vec<f32>)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..t).map(|w| (w * per, ((w + 1) * per).min(nq))).filter(|(a, b)| a < b).map(|(a, b)| {
            s.spawn(move || {
                let mut idx = Vec::with_capacity((b - a) * k);
                let mut dist = Vec::with_capacity((b - a) * k);
                for i in a..b {
                    let r = h.search(&q[i * d..(i + 1) * d], k, ef, if exclude_self { Some(i as u32) } else { None });
                    for c in 0..k {
                        let (j, dd) = r.get(c).or(r.last()).copied().unwrap_or((0, 0.0));
                        idx.push(j);
                        dist.push(dd.max(0.0).sqrt());
                    }
                }
                (idx, dist)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    });
    let mut idx = Vec::with_capacity(nq * k);
    let mut dist = Vec::with_capacity(nq * k);
    for (a, b) in parts {
        idx.extend(a);
        dist.extend(b);
    }
    (idx, dist)
}

/// Recall@k of an approximate neighbour list against the exact one (both `n × k`).
pub fn recall(exact: &[u32], approx: &[u32], n: usize, k: usize) -> f32 {
    let mut hit = 0usize;
    for i in 0..n {
        let e = &exact[i * k..(i + 1) * k];
        hit += approx[i * k..(i + 1) * k].iter().filter(|a| e.contains(a)).count();
    }
    hit as f32 / (n * k).max(1) as f32
}
