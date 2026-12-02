//! Round two (ROADMAP 6u): former stubs from geometry and graphs — Fortune's Voronoi sweep,
//! Bentley–Ottmann, Gomory–Hu (Gusfield), Edmonds' blossom. Each run checks itself against an
//! independent reference (brute-force Delaunay, all-pairs intersection, pairwise max-flow,
//! Tutte-matrix rank) and reports `verified`.

use super::{e, idx_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::{obj, Json};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};

#[derive(Clone, Copy)]
struct Ev {
    y: f64,
    kind: u8,
    a: usize,
    b: usize,
    id: usize,
}
impl PartialEq for Ev {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Ev {}
impl PartialOrd for Ev {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ev {
    // Min-heap on y, then kind, then id.
    fn cmp(&self, o: &Self) -> Ordering {
        o.y.total_cmp(&self.y).then(o.kind.cmp(&self.kind)).then(o.id.cmp(&self.id))
    }
}

pub fn circumcenter(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<([f64; 2], f64)> {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if d.abs() < 1e-12 {
        return None;
    }
    let (a2, b2, c2) = (a[0] * a[0] + a[1] * a[1], b[0] * b[0] + b[1] * b[1], c[0] * c[0] + c[1] * c[1]);
    let x = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
    let y = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
    Some(([x, y], ((a[0] - x).powi(2) + (a[1] - y).powi(2)).sqrt()))
}

// ---------- Fortune's sweep ----------

/// x of the breakpoint between the arc of `a` (left) and `b` (right) for directrix y = l.
fn breakpoint(a: [f64; 2], b: [f64; 2], l: f64) -> f64 {
    let (za, zb) = (2.0 * (a[1] - l), 2.0 * (b[1] - l));
    if za.abs() < 1e-12 {
        return a[0];
    }
    if zb.abs() < 1e-12 {
        return b[0];
    }
    let qa = 1.0 / za - 1.0 / zb;
    let qb = -2.0 * (a[0] / za - b[0] / zb);
    let qc = (a[0] * a[0] + a[1] * a[1] - l * l) / za - (b[0] * b[0] + b[1] * b[1] - l * l) / zb;
    if qa.abs() < 1e-14 {
        return -qc / qb;
    }
    let disc = (qb * qb - 4.0 * qa * qc).max(0.0).sqrt();
    let r = [(-qb - disc) / (2.0 * qa), (-qb + disc) / (2.0 * qa)];
    // Left of the breakpoint a's parabola is the upper one: d/dx(ya − yb) < 0 there.
    let slope = |x: f64| (x - a[0]) / (a[1] - l) - (x - b[0]) / (b[1] - l);
    if slope(r[0]) < 0.0 { r[0] } else { r[1] }
}

struct Arc {
    site: usize,
    id: usize,
    ev: Option<usize>,
}

pub fn fortune_vertices(p: &[[f64; 2]], t: &mut Tracer) -> Vec<[f64; 2]> {
    let mut heap = BinaryHeap::new();
    let mut nid = 0usize;
    for (k, q) in p.iter().enumerate() {
        heap.push(Ev { y: q[1], kind: 0, a: k, b: 0, id: nid });
        nid += 1;
    }
    let mut arcs: Vec<Arc> = Vec::new();
    let mut verts = Vec::new();
    let mut aid = 0usize;
    let check = |arcs: &mut Vec<Arc>, j: usize, l: f64, heap: &mut BinaryHeap<Ev>, nid: &mut usize| {
        if j == 0 || j + 1 >= arcs.len() {
            return;
        }
        let (a, b, c) = (arcs[j - 1].site, arcs[j].site, arcs[j + 1].site);
        if a == c {
            return;
        }
        if let Some((cc, r)) = circumcenter(p[a], p[b], p[c]) {
            if cc[1] + r >= l - 1e-9 {
                arcs[j].ev = Some(*nid);
                heap.push(Ev { y: cc[1] + r, kind: 1, a: arcs[j].id, b: 0, id: *nid });
                *nid += 1;
            }
        }
    };
    while let Some(ev) = heap.pop() {
        t.op(1);
        let l = ev.y;
        if ev.kind == 0 {
            let s = ev.a;
            if arcs.is_empty() {
                arcs.push(Arc { site: s, id: aid, ev: None });
                aid += 1;
                continue;
            }
            let mut j = arcs.len() - 1;
            for k in 0..arcs.len() - 1 {
                t.cmp();
                if p[s][0] < breakpoint(p[arcs[k].site], p[arcs[k + 1].site], l) {
                    j = k;
                    break;
                }
            }
            arcs[j].ev = None;
            let old = arcs[j].site;
            arcs.insert(j + 1, Arc { site: s, id: aid, ev: None });
            arcs.insert(j + 2, Arc { site: old, id: aid + 1, ev: None });
            aid += 2;
            check(&mut arcs, j, l, &mut heap, &mut nid);
            check(&mut arcs, j + 2, l, &mut heap, &mut nid);
            let n = arcs.len();
            t.lazy(|| format!("site {s} at y = {:.2}: the beach line has {n} arcs", l), || Frame::Points { pts: p.to_vec(), path: vec![], segs: vec![], hi: vec![s], label: vec![] });
        } else {
            let Some(j) = arcs.iter().position(|x| x.id == ev.a) else { continue };
            if arcs[j].ev != Some(ev.id) || j == 0 || j + 1 >= arcs.len() {
                continue;
            }
            let (a, b, c) = (arcs[j - 1].site, arcs[j].site, arcs[j + 1].site);
            let Some((cc, r)) = circumcenter(p[a], p[b], p[c]) else { continue };
            let tol = 1e-5 * (1.0 + cc[0].abs() + r);
            if (breakpoint(p[a], p[b], l) - cc[0]).abs() > tol || (breakpoint(p[b], p[c], l) - cc[0]).abs() > tol {
                continue;
            }
            verts.push(cc);
            arcs.remove(j);
            arcs[j - 1].ev = None;
            arcs[j].ev = None;
            check(&mut arcs, j - 1, l, &mut heap, &mut nid);
            check(&mut arcs, j, l, &mut heap, &mut nid);
            let nv = verts.len();
            t.lazy(|| format!("circle event: Voronoi vertex ({:.2}, {:.2}) of sites {a}, {b}, {c}", cc[0], cc[1]), || {
                let mut pts = p.to_vec();
                pts.push(cc);
                Frame::Points { pts, path: vec![], segs: vec![], hi: vec![a, b, c, p.len()], label: vec![nv as f64] }
            });
        }
    }
    verts
}

fn hull_size(p: &[[f64; 2]]) -> usize {
    let mut v = p.to_vec();
    v.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = Vec::new();
    for pass in 0..2 {
        let start = h.len();
        let it: Vec<[f64; 2]> = if pass == 0 { v.clone() } else { v.iter().rev().copied().collect() };
        for q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h.len()
}

fn fortune(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    let verts = fortune_vertices(p, t);
    let n = p.len();
    // Every vertex has an empty circle through three sites; the count is 2n − 2 − h (Euler).
    let mut ok = n < 3 || verts.len() == 2 * n - 2 - hull_size(p);
    for v in &verts {
        let mut d: Vec<f64> = p.iter().map(|q| ((q[0] - v[0]).powi(2) + (q[1] - v[1]).powi(2)).sqrt()).collect();
        d.sort_by(f64::total_cmp);
        ok &= d.len() >= 3 && (d[2] - d[0]).abs() < 1e-6 * (1.0 + d[0]);
    }
    if n <= 40 {
        let mut want = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                for c in b + 1..n {
                    if let Some((cc, r)) = circumcenter(p[a], p[b], p[c]) {
                        if (0..n).all(|k| k == a || k == b || k == c || ((p[k][0] - cc[0]).powi(2) + (p[k][1] - cc[1]).powi(2)).sqrt() > r * (1.0 + 1e-9)) {
                            want.push(cc);
                        }
                    }
                }
            }
        }
        let key = |v: &[f64; 2]| ((v[0] * 1e4).round() as i64, (v[1] * 1e4).round() as i64);
        let mut a: Vec<_> = verts.iter().map(key).collect();
        let mut b: Vec<_> = want.iter().map(key).collect();
        a.sort();
        b.sort();
        ok &= a == b;
    }
    Ok(obj! { "vertices" => Json::Array(verts.iter().map(|v| Json::Array(vec![v[0].into(), v[1].into()])).collect()), "count" => verts.len(), "verified" => ok })
}

// ---------- Bentley–Ottmann ----------

fn seg_y(s: &([f64; 2], [f64; 2]), x: f64) -> f64 {
    let (a, b) = s;
    if (b[0] - a[0]).abs() < 1e-12 {
        return a[1];
    }
    a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
}

pub fn seg_cross(s: &([f64; 2], [f64; 2]), u: &([f64; 2], [f64; 2])) -> Option<[f64; 2]> {
    let (p, r) = (s.0, [s.1[0] - s.0[0], s.1[1] - s.0[1]]);
    let (q, w) = (u.0, [u.1[0] - u.0[0], u.1[1] - u.0[1]]);
    let den = r[0] * w[1] - r[1] * w[0];
    if den.abs() < 1e-12 {
        return None;
    }
    let qp = [q[0] - p[0], q[1] - p[1]];
    let tt = (qp[0] * w[1] - qp[1] * w[0]) / den;
    let uu = (qp[0] * r[1] - qp[1] * r[0]) / den;
    if (0.0..=1.0).contains(&tt) && (0.0..=1.0).contains(&uu) {
        Some([p[0] + tt * r[0], p[1] + tt * r[1]])
    } else {
        None
    }
}

pub fn segments(pts: &[[f64; 2]]) -> Vec<([f64; 2], [f64; 2])> {
    pts.chunks(2)
        .filter(|c| c.len() == 2)
        .map(|c| if c[0][0] <= c[1][0] { (c[0], c[1]) } else { (c[1], c[0]) })
        .collect()
}

pub fn bentley_ottmann_pairs(s: &[([f64; 2], [f64; 2])], t: &mut Tracer) -> Vec<(usize, usize)> {
    let mut heap = BinaryHeap::new();
    let mut nid = 0;
    for (k, g) in s.iter().enumerate() {
        heap.push(Ev { y: g.0[0], kind: 0, a: k, b: 0, id: nid });
        heap.push(Ev { y: g.1[0], kind: 2, a: k, b: 0, id: nid + 1 });
        nid += 2;
    }
    let mut status: Vec<usize> = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    let mut out = Vec::new();
    let sched = |a: usize, b: usize, x: f64, heap: &mut BinaryHeap<Ev>, seen: &mut HashSet<(usize, usize)>, nid: &mut usize, t: &mut Tracer| {
        t.cmp();
        let key = (a.min(b), a.max(b));
        if seen.contains(&key) {
            return;
        }
        if let Some(c) = seg_cross(&s[a], &s[b]) {
            if c[0] >= x - 1e-12 {
                seen.insert(key);
                heap.push(Ev { y: c[0], kind: 1, a: key.0, b: key.1, id: *nid });
                *nid += 1;
            }
        }
    };
    while let Some(ev) = heap.pop() {
        let x = ev.y;
        match ev.kind {
            0 => {
                let y = seg_y(&s[ev.a], x);
                let pos = status.partition_point(|&o| {
                    t.cmp();
                    seg_y(&s[o], x) < y
                });
                status.insert(pos, ev.a);
                if pos > 0 {
                    sched(status[pos - 1], ev.a, x, &mut heap, &mut seen, &mut nid, t);
                }
                if pos + 1 < status.len() {
                    sched(ev.a, status[pos + 1], x, &mut heap, &mut seen, &mut nid, t);
                }
            }
            2 => {
                if let Some(k) = status.iter().position(|&o| o == ev.a) {
                    status.remove(k);
                    if k > 0 && k < status.len() {
                        sched(status[k - 1], status[k], x, &mut heap, &mut seen, &mut nid, t);
                    }
                }
            }
            _ => {
                out.push((ev.a, ev.b));
                let (Some(ka), Some(kb)) = (status.iter().position(|&o| o == ev.a), status.iter().position(|&o| o == ev.b)) else { continue };
                status.swap(ka, kb);
                let (lo, hi) = (ka.min(kb), ka.max(kb));
                if lo > 0 {
                    sched(status[lo - 1], status[lo], x, &mut heap, &mut seen, &mut nid, t);
                }
                if hi + 1 < status.len() {
                    sched(status[hi], status[hi + 1], x, &mut heap, &mut seen, &mut nid, t);
                }
                let (a, b) = (ev.a, ev.b);
                t.lazy(|| format!("x = {x:.2}: segments {a} and {b} cross and swap"), || {
                    let pts: Vec<[f64; 2]> = s.iter().flat_map(|g| [g.0, g.1]).collect();
                    Frame::Points { pts, path: vec![], segs: s.iter().enumerate().map(|(k, _)| (2 * k, 2 * k + 1)).collect(), hi: vec![2 * a, 2 * a + 1, 2 * b, 2 * b + 1], label: vec![] }
                });
            }
        }
    }
    out
}

fn bentley_ottmann(i: &Input, t: &mut Tracer) -> Res {
    let s = segments(&i.pts);
    let mut got = bentley_ottmann_pairs(&s, t);
    got.sort_unstable();
    let mut want = Vec::new();
    for a in 0..s.len() {
        for b in a + 1..s.len() {
            if seg_cross(&s[a], &s[b]).is_some() {
                want.push((a, b));
            }
        }
    }
    t.lazy(|| format!("{} intersections", got.len()), || Frame::Points { pts: i.pts.clone(), path: vec![], segs: (0..s.len()).map(|k| (2 * k, 2 * k + 1)).collect(), hi: vec![], label: vec![] });
    Ok(obj! { "segments" => s.len(), "intersections" => got.len(), "pairs" => Json::Array(got.iter().map(|p| Json::Array(vec![p.0.into(), p.1.into()])).collect()), "verified" => got == want })
}

// ---------- max flow helpers, Gomory–Hu ----------

/// Edmonds–Karp on a dense capacity matrix; returns (flow, source side of a min cut).
pub fn max_flow(cap: &[Vec<f64>], s: usize, tt: usize, t: &mut Tracer) -> (f64, Vec<bool>) {
    let n = cap.len();
    let mut r = cap.to_vec();
    let mut f = 0.0;
    loop {
        let mut prev = vec![usize::MAX; n];
        prev[s] = s;
        let mut q = VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for v in 0..n {
                t.op(1);
                if prev[v] == usize::MAX && r[u][v] > 1e-12 {
                    prev[v] = u;
                    q.push_back(v);
                }
            }
        }
        if prev[tt] == usize::MAX {
            return (f, prev.iter().map(|&p| p != usize::MAX).collect());
        }
        let mut b = f64::INFINITY;
        let mut v = tt;
        while v != s {
            b = b.min(r[prev[v]][v]);
            v = prev[v];
        }
        let mut v = tt;
        while v != s {
            r[prev[v]][v] -= b;
            r[v][prev[v]] += b;
            v = prev[v];
        }
        f += b;
    }
}

fn undirected_cap(i: &Input) -> Vec<Vec<f64>> {
    let n = i.graph.n;
    let mut c = vec![vec![0.0; n]; n];
    for &(u, v, w) in &i.graph.edges {
        if u < n && v < n && u != v {
            c[u][v] += w;
            c[v][u] += w;
        }
    }
    c
}

fn gomory_hu(i: &Input, t: &mut Tracer) -> Res {
    let cap = undirected_cap(i);
    let n = cap.len();
    let mut p = vec![0usize; n];
    let mut fl = vec![0.0; n];
    for s in 1..n {
        let tt = p[s];
        let (f, side) = max_flow(&cap, s, tt, t);
        fl[s] = f;
        for k in 0..n {
            if k != s && side[k] && p[k] == tt {
                p[k] = s;
            }
        }
        if side[p[tt]] {
            p[s] = p[tt];
            p[tt] = s;
            fl[s] = fl[tt];
            fl[tt] = f;
        }
        let (pp, ff) = (p.clone(), fl.clone());
        t.lazy(|| format!("cut between {s} and {tt}: {f}"), || Frame::Graph { node: ff, hi: vec![s, tt], edges: vec![], done: pp });
    }
    // The tree as edges (k, p[k], fl[k]); min on tree path = max flow for sampled pairs.
    let mut adj = vec![vec![]; n];
    for k in 1..n {
        adj[k].push((p[k], fl[k]));
        adj[p[k]].push((k, fl[k]));
    }
    let path_min = |a: usize, b: usize| {
        let mut best = vec![f64::NAN; n];
        best[a] = f64::INFINITY;
        let mut st = vec![a];
        while let Some(u) = st.pop() {
            for &(v, w) in &adj[u] {
                if best[v].is_nan() {
                    best[v] = best[u].min(w);
                    st.push(v);
                }
            }
        }
        best[b]
    };
    let mut ok = true;
    let mut g = Rng(i.seed ^ 5);
    let pairs: Vec<(usize, usize)> = if n <= 12 { (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect() } else { (0..40).map(|_| (g.below(n), g.below(n))).filter(|p| p.0 != p.1).collect() };
    for (a, b) in pairs {
        let (f, _) = max_flow(&cap, a, b, &mut Tracer::quiet());
        ok &= (f - path_min(a, b)).abs() < 1e-9;
    }
    Ok(obj! { "parent" => idx_json(&p), "cut" => Json::Array(fl.iter().map(|&x| x.into()).collect()), "verified" => ok })
}

// ---------- Edmonds' blossom ----------

pub fn blossom_matching(n: usize, adj: &[Vec<usize>], t: &mut Tracer) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let mut mt = vec![NONE; n];
    let lca = |mt: &[usize], base: &[usize], p: &[usize], mut a: usize, mut b: usize| {
        let mut used = vec![false; n];
        loop {
            a = base[a];
            used[a] = true;
            if mt[a] == NONE {
                break;
            }
            a = p[mt[a]];
        }
        loop {
            b = base[b];
            if used[b] {
                return b;
            }
            b = p[mt[b]];
        }
    };
    for root in 0..n {
        if mt[root] != NONE {
            continue;
        }
        let mut used = vec![false; n];
        let mut p = vec![NONE; n];
        let mut base: Vec<usize> = (0..n).collect();
        used[root] = true;
        let mut q = VecDeque::from([root]);
        let mut found = NONE;
        'bfs: while let Some(v) = q.pop_front() {
            for &to in &adj[v] {
                t.op(1);
                if base[v] == base[to] || mt[v] == to {
                    continue;
                }
                if to == root || (mt[to] != NONE && p[mt[to]] != NONE) {
                    let cb = lca(&mt, &base, &p, v, to);
                    let mut bl = vec![false; n];
                    let mark = |mut v: usize, b: usize, mut child: usize, bl: &mut Vec<bool>, p: &mut Vec<usize>| {
                        while base[v] != b {
                            bl[base[v]] = true;
                            bl[base[mt[v]]] = true;
                            p[v] = child;
                            child = mt[v];
                            v = p[mt[v]];
                        }
                    };
                    mark(v, cb, to, &mut bl, &mut p);
                    mark(to, cb, v, &mut bl, &mut p);
                    for k in 0..n {
                        if bl[base[k]] {
                            base[k] = cb;
                            if !used[k] {
                                used[k] = true;
                                q.push_back(k);
                            }
                        }
                    }
                    let b = cb;
                    t.lazy(|| format!("odd cycle shrunk into a blossom with base {b}"), || Frame::Graph { node: base.iter().map(|&x| x as f64).collect(), hi: vec![v, to], edges: vec![], done: vec![] });
                } else if p[to] == NONE {
                    p[to] = v;
                    if mt[to] == NONE {
                        found = to;
                        break 'bfs;
                    }
                    used[mt[to]] = true;
                    q.push_back(mt[to]);
                }
            }
        }
        let mut v = found;
        while v != NONE {
            let pv = p[v];
            let ppv = mt[pv];
            mt[v] = pv;
            mt[pv] = v;
            v = ppv;
        }
        if found != NONE {
            let m = mt.iter().filter(|&&x| x != NONE).count() / 2;
            t.lazy(|| format!("augmenting path from {root}: matching size {m}"), || Frame::Graph { node: mt.iter().map(|&x| if x == NONE { -1.0 } else { x as f64 }).collect(), hi: vec![root, found], edges: vec![], done: (0..n).filter(|&k| mt[k] != NONE).collect() });
        }
    }
    mt
}

fn modpow(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1u64;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = (r as u128 * b as u128 % m as u128) as u64;
        }
        b = (b as u128 * b as u128 % m as u128) as u64;
        e >>= 1;
    }
    r
}

/// Rank of a matrix mod a prime (Gaussian elimination).
pub fn rank_mod(mut a: Vec<Vec<u64>>, p: u64) -> usize {
    let (n, m) = (a.len(), a.first().map_or(0, |r| r.len()));
    let mut r = 0;
    for c in 0..m {
        let Some(piv) = (r..n).find(|&k| a[k][c] != 0) else { continue };
        a.swap(r, piv);
        let inv = modpow(a[r][c], p - 2, p);
        for k in 0..n {
            if k != r && a[k][c] != 0 {
                let f = a[k][c] * inv % p;
                for j in c..m {
                    a[k][j] = (a[k][j] + p - f * a[r][j] % p) % p;
                }
            }
        }
        r += 1;
    }
    r
}

/// Lovász: the rank of a Tutte matrix with random entries is twice the maximum matching (w.h.p.).
pub fn tutte_matching_size(n: usize, edges: &[(usize, usize)], seed: u64) -> usize {
    let p = 1_000_000_007u64;
    let mut g = Rng(seed);
    let mut best = 0;
    for _ in 0..2 {
        let mut a = vec![vec![0u64; n]; n];
        for &(u, v) in edges {
            if u != v {
                let x = 1 + g.next() % (p - 1);
                a[u][v] = x;
                a[v][u] = p - x;
            }
        }
        best = best.max(rank_mod(a, p) / 2);
    }
    best
}

fn blossom(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n;
    let mut adj = vec![vec![]; n];
    let mut es = Vec::new();
    for &(u, v, _) in &i.graph.edges {
        if u < n && v < n && u != v && !adj[u].contains(&v) {
            adj[u].push(v);
            adj[v].push(u);
            es.push((u, v));
        }
    }
    let mt = blossom_matching(n, &adj, t);
    let pairs: Vec<(usize, usize)> = (0..n).filter(|&k| mt[k] != usize::MAX && k < mt[k]).map(|k| (k, mt[k])).collect();
    let valid = pairs.iter().all(|&(a, b)| adj[a].contains(&b) && mt[b] == a);
    let ok = valid && pairs.len() == tutte_matching_size(n, &es, i.seed ^ 99);
    Ok(obj! { "size" => pairs.len(), "pairs" => Json::Array(pairs.iter().map(|p| Json::Array(vec![p.0.into(), p.1.into()])).collect()), "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    vec![
        e("fortune-voronoi", "Fortune's Voronoi sweep", "geometry", "Voronoi diagram", Points, Shape::Points, "n log n", "n", fortune).about("Finds the corners of the Voronoi diagram (points equally far from three sites) by sweeping a line over the plane. | A beach line of parabolic arcs; site events split an arc, circle events remove one and emit a Voronoi vertex. | O(n log n) with a balanced beach line; this build keeps the arcs in a list (O(n) to locate an arc, O(n²) worst). Checked against brute-force empty circles.").refs("Fortune, Algorithmica 2, 1987; de Berg et al., Computational Geometry ch. 7").related("delaunay").alias("voronoi, fortune"),
        e("bentley-ottmann", "Bentley–Ottmann", "geometry", "segment intersections", Points, Shape::Points, "(n + k) log n", "n + k", bentley_ottmann).about("Reports every crossing among line segments (pairs of points) with one sweep. | Event queue of endpoints and crossings; the sweep status orders segments by height; neighbours are tested and swap at each crossing. | O((n+k) log n) comparisons; the status is a sorted vector (shifts are O(n) memory moves). General position assumed.").refs("Bentley & Ottmann, IEEE Trans. Computers C-28(9), 1979").related("shamos-hoey"),
        e("gomory-hu", "Gomory–Hu tree (Gusfield)", "graphs", "all-pairs min cut", Graph, Shape::Graph, "V · maxflow", "V^2", gomory_hu).about("One tree that answers every 'smallest cut between u and v' question: the lightest edge on the tree path. | Gusfield's method: n − 1 max-flow runs without contracting the graph. | n − 1 Edmonds–Karp runs here; checked against direct max-flow for the pairs.").refs("Gomory & Hu, J. SIAM 9(4), 1961; Gusfield, SIAM J. Comput. 19(1), 1990").related("edmonds-karp,stoer-wagner"),
        e("blossom", "Edmonds' blossom", "graphs", "general matching", Graph, Shape::Graph, "V^3", "V", blossom).about("The largest set of edges with no shared node in any graph, even with odd cycles. | Search augmenting paths from each free node; an odd cycle (blossom) is shrunk to its base and the search goes on. | O(V³); checked against the rank of a random Tutte matrix (Lovász).").refs("Edmonds, Canad. J. Math. 17, 1965; Lovász, 1979").related("hopcroft-karp").eq(r"\nu(G)=\tfrac12\,\mathrm{rank}\,T(G)"),
    ]
}
