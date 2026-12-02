//! Round two (ROADMAP 6u): exact versions of round one's approximations (Timsort with
//! galloping, Shamos–Hoey on a treap, O(n log n) closest pair, Hopcroft's worklist
//! minimisation) and new families: game search, satisfiability, constraint solving, planning.
//! Each run checks itself against an independent reference and reports `verified`.

use super::{e, nums_json, Entry, Frame, Input, Kind, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{HashMap, HashSet, VecDeque};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

// ---------- Timsort with galloping ----------

fn gallop_right(key: f64, a: &[(f64, usize)], t: &mut Tracer) -> usize {
    // First index with a[i] > key, by exponential then binary search.
    let mut hi = 1;
    while hi <= a.len() && a[hi - 1].0 <= key {
        t.cmp();
        hi *= 2;
    }
    let (mut lo, mut hi) = (hi / 2, hi.min(a.len()));
    while lo < hi {
        let m = (lo + hi) / 2;
        t.cmp();
        if a[m].0 <= key { lo = m + 1 } else { hi = m }
    }
    lo
}

fn gallop_left(key: f64, a: &[(f64, usize)], t: &mut Tracer) -> usize {
    let mut hi = 1;
    while hi <= a.len() && a[hi - 1].0 < key {
        t.cmp();
        hi *= 2;
    }
    let (mut lo, mut hi) = (hi / 2, hi.min(a.len()));
    while lo < hi {
        let m = (lo + hi) / 2;
        t.cmp();
        if a[m].0 < key { lo = m + 1 } else { hi = m }
    }
    lo
}

struct Tim {
    min_gallop: usize,
    gallops: usize,
}

fn merge_at(v: &mut [(f64, usize)], lo: usize, mid: usize, hi: usize, st: &mut Tim, t: &mut Tracer) {
    let lo = lo + gallop_right(v[mid].0, &v[lo..mid], t);
    if lo == mid {
        return;
    }
    let hi = mid + gallop_left(v[mid - 1].0, &v[mid..hi], t);
    let tmp: Vec<(f64, usize)> = v[lo..mid].to_vec();
    let (mut i, mut j, mut k) = (0usize, mid, lo);
    let (mut ca, mut cb) = (0usize, 0usize);
    while i < tmp.len() && j < hi {
        t.cmp();
        if v[j].0 < tmp[i].0 {
            v[k] = v[j];
            j += 1;
            cb += 1;
            ca = 0;
        } else {
            v[k] = tmp[i];
            i += 1;
            ca += 1;
            cb = 0;
        }
        k += 1;
        t.write();
        if ca >= st.min_gallop || cb >= st.min_gallop {
            st.gallops += 1;
            loop {
                if i >= tmp.len() || j >= hi {
                    break;
                }
                let na = gallop_right(v[j].0, &tmp[i..], t);
                for _ in 0..na {
                    v[k] = tmp[i];
                    k += 1;
                    i += 1;
                }
                if i >= tmp.len() {
                    break;
                }
                let nb = gallop_left(tmp[i].0, &v[j..hi], t);
                for _ in 0..nb {
                    v[k] = v[j];
                    k += 1;
                    j += 1;
                }
                t.op((na + nb) as u64);
                st.min_gallop = st.min_gallop.saturating_sub(1).max(1);
                if na < 7 && nb < 7 {
                    st.min_gallop += 2;
                    break;
                }
            }
            ca = 0;
            cb = 0;
        }
    }
    while i < tmp.len() {
        v[k] = tmp[i];
        k += 1;
        i += 1;
    }
}

pub fn timsort_gallop(v: &mut [(f64, usize)], t: &mut Tracer) -> usize {
    let n = v.len();
    let minrun = {
        let (mut r, mut m) = (0, n);
        while m >= 64 {
            r |= m & 1;
            m >>= 1;
        }
        m + r
    };
    let mut st = Tim { min_gallop: 7, gallops: 0 };
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut lo = 0;
    while lo < n {
        let mut hi = lo + 1;
        if hi < n {
            t.cmp();
            if v[hi].0 < v[lo].0 {
                while hi < n && v[hi].0 < v[hi - 1].0 {
                    t.cmp();
                    hi += 1;
                }
                v[lo..hi].reverse();
            } else {
                while hi < n && v[hi].0 >= v[hi - 1].0 {
                    t.cmp();
                    hi += 1;
                }
            }
        }
        let end = (lo + minrun).min(n).max(hi);
        for x in hi..end {
            let key = v[x];
            let pos = lo + gallop_right(key.0, &v[lo..x], t);
            v[pos..=x].rotate_right(1);
            t.op((x - pos) as u64);
        }
        runs.push((lo, end - lo));
        lo = end;
        // Merge-collapse with the corrected invariants (de Gouw et al. 2015).
        loop {
            let m = runs.len();
            if m < 2 {
                break;
            }
            let k = if (m >= 3 && runs[m - 3].1 <= runs[m - 2].1 + runs[m - 1].1) || (m >= 4 && runs[m - 4].1 <= runs[m - 3].1 + runs[m - 2].1) {
                if runs[m - 3].1 < runs[m - 1].1 { m - 3 } else { m - 2 }
            } else if runs[m - 2].1 <= runs[m - 1].1 {
                m - 2
            } else {
                break;
            };
            let (a, b) = (runs[k], runs[k + 1]);
            merge_at(v, a.0, b.0, b.0 + b.1, &mut st, t);
            runs[k] = (a.0, a.1 + b.1);
            runs.remove(k + 1);
        }
        let vals: Vec<f64> = v.iter().map(|p| p.0).collect();
        let r = runs.clone();
        t.lazy(|| format!("run stack {:?}", r.iter().map(|x| x.1).collect::<Vec<_>>()), || Frame::Array { v: vals, hi: vec![], sel: vec![], range: r.last().map(|x| (x.0, x.0 + x.1)) });
    }
    while runs.len() > 1 {
        let m = runs.len();
        let (a, b) = (runs[m - 2], runs[m - 1]);
        merge_at(v, a.0, b.0, b.0 + b.1, &mut st, t);
        runs[m - 2] = (a.0, a.1 + b.1);
        runs.pop();
    }
    st.gallops
}

fn timsort_g(i: &Input, t: &mut Tracer) -> Res {
    let mut v: Vec<(f64, usize)> = i.nums.iter().copied().zip(0..).collect();
    let g = timsort_gallop(&mut v, t);
    let keys: Vec<f64> = v.iter().map(|p| p.0).collect();
    let mut want = i.nums.clone();
    want.sort_by(f64::total_cmp);
    let stable = v.windows(2).all(|w| w[0].0 < w[1].0 || w[0].1 < w[1].1);
    fin(t, format!("sorted with {g} galloping phases"), Frame::arr(&keys, &[], &[]));
    Ok(obj! { "sorted" => nums_json(&keys), "gallop_phases" => g, "stable" => stable, "verified" => stable && keys == want })
}

// ---------- Shamos–Hoey on a treap ----------

struct Treap {
    key: Vec<usize>,
    pri: Vec<u64>,
    l: Vec<usize>,
    r: Vec<usize>,
}
const NIL: usize = usize::MAX;

impl Treap {
    fn node(&mut self, k: usize, p: u64) -> usize {
        self.key.push(k);
        self.pri.push(p);
        self.l.push(NIL);
        self.r.push(NIL);
        self.key.len() - 1
    }
    /// Split into (keys where `less` holds, the rest); the order is monotone in `less`.
    fn split(&mut self, n: usize, less: &dyn Fn(usize) -> bool, t: &mut Tracer) -> (usize, usize) {
        if n == NIL {
            return (NIL, NIL);
        }
        t.cmp();
        if less(self.key[n]) {
            let (a, b) = self.split(self.r[n], less, t);
            self.r[n] = a;
            (n, b)
        } else {
            let (a, b) = self.split(self.l[n], less, t);
            self.l[n] = b;
            (a, n)
        }
    }
    fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == NIL {
            return b;
        }
        if b == NIL {
            return a;
        }
        if self.pri[a] > self.pri[b] {
            self.r[a] = self.merge(self.r[a], b);
            a
        } else {
            self.l[b] = self.merge(a, self.l[b]);
            b
        }
    }
    fn first(&self, mut n: usize) -> Option<usize> {
        if n == NIL {
            return None;
        }
        while self.l[n] != NIL {
            n = self.l[n];
        }
        Some(self.key[n])
    }
    fn last(&self, mut n: usize) -> Option<usize> {
        if n == NIL {
            return None;
        }
        while self.r[n] != NIL {
            n = self.r[n];
        }
        Some(self.key[n])
    }
    /// Remove the leftmost node.
    fn pop_first(&mut self, n: usize) -> usize {
        if self.l[n] == NIL {
            return self.r[n];
        }
        self.l[n] = self.pop_first(self.l[n]);
        n
    }
}

fn shamos_hoey_treap(i: &Input, t: &mut Tracer) -> Res {
    let s = super::r2b::segments(&i.pts);
    let y = |k: usize, x: f64| {
        let (a, b) = s[k];
        if (b[0] - a[0]).abs() < 1e-12 { a[1] } else { a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]) }
    };
    let cross = |a: usize, b: usize| super::r2b::seg_cross(&s[a], &s[b]).is_some();
    let mut ev: Vec<(f64, u8, usize)> = s.iter().enumerate().flat_map(|(k, g)| [(g.0[0], 0u8, k), (g.1[0], 1u8, k)]).collect();
    ev.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut tr = Treap { key: vec![], pri: vec![], l: vec![], r: vec![] };
    let mut root = NIL;
    let mut g = Rng(i.seed ^ 0x7ea);
    let mut found: Option<(usize, usize)> = None;
    'ev: for (x, kind, k) in ev {
        t.op(1);
        let yk = y(k, x);
        let (a, b) = tr.split(root, &|o| y(o, x) < yk, t);
        if kind == 0 {
            for nb in [tr.last(a), tr.first(b)].into_iter().flatten() {
                if cross(k, nb) {
                    found = Some((k, nb));
                    break 'ev;
                }
            }
            let nn = tr.node(k, g.next());
            let m = tr.merge(a, nn);
            root = tr.merge(m, b);
        } else {
            // Before any crossing the order is consistent, so k is the first of b.
            let b2 = if tr.first(b) == Some(k) { tr.pop_first(b) } else { b };
            if let (Some(p), Some(q)) = (tr.last(a), tr.first(b2)) {
                if cross(p, q) {
                    found = Some((p, q));
                    break 'ev;
                }
            }
            root = tr.merge(a, b2);
        }
        t.lazy(|| format!("x = {x:.2}: {} segment {k}", if kind == 0 { "insert" } else { "remove" }), || Frame::Points { pts: i.pts.clone(), path: vec![], segs: (0..s.len()).map(|q| (2 * q, 2 * q + 1)).collect(), hi: vec![2 * k, 2 * k + 1], label: vec![] });
    }
    let brute = (0..s.len()).any(|a| (a + 1..s.len()).any(|b| cross(a, b)));
    fin(t, format!("any intersection: {}", found.is_some()), Frame::Points { pts: i.pts.clone(), path: vec![], segs: (0..s.len()).map(|q| (2 * q, 2 * q + 1)).collect(), hi: found.map(|(a, b)| vec![2 * a, 2 * a + 1, 2 * b, 2 * b + 1]).unwrap_or_default(), label: vec![] });
    Ok(obj! { "any" => found.is_some(), "verified" => found.is_some() == brute })
}

// ---------- closest pair O(n log n) ----------

fn cp_rec(p: &[[f64; 2]], idx: &mut [usize], t: &mut Tracer) -> (f64, usize, usize) {
    let n = idx.len();
    if n <= 3 {
        let mut best = (f64::INFINITY, 0, 0);
        for a in 0..n {
            for b in a + 1..n {
                t.cmp();
                let d = (p[idx[a]][0] - p[idx[b]][0]).hypot(p[idx[a]][1] - p[idx[b]][1]);
                if d < best.0 {
                    best = (d, idx[a], idx[b]);
                }
            }
        }
        idx.sort_by(|&a, &b| p[a][1].total_cmp(&p[b][1]));
        return best;
    }
    let mid = n / 2;
    let xm = p[idx[mid]][0];
    let (l, r) = idx.split_at_mut(mid);
    let a = cp_rec(p, l, t);
    let b = cp_rec(p, r, t);
    let mut best = if a.0 < b.0 { a } else { b };
    // Merge the halves by y (so no sort per level: O(n log n) overall).
    let mut merged = Vec::with_capacity(n);
    let (mut i, mut j) = (0, mid);
    while i < mid || j < n {
        if j >= n || (i < mid && p[idx[i]][1] <= p[idx[j]][1]) {
            merged.push(idx[i]);
            i += 1;
        } else {
            merged.push(idx[j]);
            j += 1;
        }
    }
    idx.copy_from_slice(&merged);
    let strip: Vec<usize> = idx.iter().copied().filter(|&q| (p[q][0] - xm).abs() < best.0).collect();
    for a in 0..strip.len() {
        for b in a + 1..strip.len().min(a + 8) {
            t.cmp();
            let d = (p[strip[a]][0] - p[strip[b]][0]).hypot(p[strip[a]][1] - p[strip[b]][1]);
            if d < best.0 {
                best = (d, strip[a], strip[b]);
            }
        }
    }
    best
}

fn closest_nlogn(i: &Input, t: &mut Tracer) -> Res {
    let p = &i.pts;
    if p.len() < 2 {
        return Err("needs two points".into());
    }
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[a][0].total_cmp(&p[b][0]));
    let (d, a, b) = cp_rec(p, &mut idx, t);
    let mut brute = f64::INFINITY;
    for x in 0..p.len() {
        for y in x + 1..p.len() {
            brute = brute.min((p[x][0] - p[y][0]).hypot(p[x][1] - p[y][1]));
        }
    }
    fin(t, format!("closest pair {a}–{b} at distance {d:.4}"), Frame::Points { pts: p.clone(), path: vec![], segs: vec![(a, b)], hi: vec![a, b], label: vec![] });
    Ok(obj! { "distance" => d, "pair" => nums_json(&[a as f64, b as f64]), "verified" => (d - brute).abs() < 1e-12 })
}

// ---------- Hopcroft's DFA minimisation ----------

pub fn hopcroft_worklist(tr: &[Vec<usize>], acc: &[bool], t: &mut Tracer) -> usize {
    let n = tr.len();
    let sigma = tr.first().map_or(0, |r| r.len());
    let mut inv = vec![vec![Vec::new(); n]; sigma];
    for q in 0..n {
        for c in 0..sigma {
            inv[c][tr[q][c]].push(q);
        }
    }
    let mut blocks: Vec<Vec<usize>> = [(0..n).filter(|&q| acc[q]).collect::<Vec<_>>(), (0..n).filter(|&q| !acc[q]).collect()].into_iter().filter(|b| !b.is_empty()).collect();
    let mut of = vec![0usize; n];
    for (b, bl) in blocks.iter().enumerate() {
        for &q in bl {
            of[q] = b;
        }
    }
    let mut work: VecDeque<(usize, usize)> = VecDeque::new();
    let small = if blocks.len() == 2 && blocks[1].len() < blocks[0].len() { 1 } else { 0 };
    for c in 0..sigma {
        work.push_back((small, c));
    }
    let mut in_work: HashSet<(usize, usize)> = work.iter().copied().collect();
    while let Some((a, c)) = work.pop_front() {
        in_work.remove(&(a, c));
        let x: HashSet<usize> = blocks[a].iter().flat_map(|&q| inv[c][q].iter().copied()).collect();
        t.op(x.len() as u64 + 1);
        let touched: HashSet<usize> = x.iter().map(|&q| of[q]).collect();
        for y in touched {
            let (ins, out): (Vec<usize>, Vec<usize>) = blocks[y].iter().partition(|q| x.contains(q));
            if ins.is_empty() || out.is_empty() {
                continue;
            }
            let nb = blocks.len();
            let (keep, moved) = if ins.len() <= out.len() { (out, ins) } else { (ins, out) };
            blocks[y] = keep;
            for &q in &moved {
                of[q] = nb;
            }
            blocks.push(moved);
            for d in 0..sigma {
                // If (y, d) is pending both halves are needed; otherwise the smaller half suffices.
                if in_work.contains(&(y, d)) || !in_work.contains(&(nb, d)) {
                    work.push_back((nb, d));
                    in_work.insert((nb, d));
                }
            }
        }
        let b = blocks.len();
        let of2 = of.clone();
        t.lazy(|| format!("split by block {a} on letter {c}: {b} blocks"), || Frame::Table { rows: (0..n).map(|q| (format!("D{q}"), format!("block {}", of2[q]))).collect(), hi: vec![] });
    }
    blocks.len()
}

fn hopcroft_e(i: &Input, t: &mut Tracer) -> Res {
    let pats = ["(a|b)*abb", "a*b+", "(ab|ba)*", "a(b|c)*d", "((a|b)*c)+", "(a|b)(a|b)(a|b)", "(aa|b)*a", "x"];
    let mut ok = true;
    let mut rows = Vec::new();
    let first = if i.pat.is_empty() { 0 } else { usize::MAX };
    let list: Vec<String> = if first == 0 { pats.iter().map(|s| s.to_string()).collect() } else { std::iter::once(i.pat.clone()).chain(pats.iter().map(|s| s.to_string())).collect() };
    for (k, p) in list.iter().enumerate() {
        let Ok(nfa) = super::misc::thompson(p) else { continue };
        let mut alpha: Vec<char> = p.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        alpha.sort_unstable();
        alpha.dedup();
        let (tr, acc) = super::misc::subset(&nfa, &alpha, &mut Tracer::quiet());
        let mut quiet = Tracer::quiet();
        let h = hopcroft_worklist(&tr, &acc, if k == 0 { &mut *t } else { &mut quiet });
        let m = super::misc::hopcroft_min(&tr, &acc, &mut Tracer::quiet());
        ok &= h == m;
        rows.push((p.clone(), format!("{} DFA states → {h} (Moore: {m})", tr.len())));
    }
    fin(t, "minimal sizes", Frame::Table { rows: rows.clone(), hi: vec![] });
    Ok(obj! { "results" => rows.iter().map(|r| format!("{}: {}", r.0, r.1)).collect::<Vec<_>>(), "verified" => ok })
}

// ---------- game search: tic-tac-toe ----------

const LINES: [[usize; 3]; 8] = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

fn winner(b: &[i8; 9]) -> i8 {
    for l in LINES {
        if b[l[0]] != 0 && b[l[0]] == b[l[1]] && b[l[1]] == b[l[2]] {
            return b[l[0]];
        }
    }
    0
}

fn to_move(b: &[i8; 9]) -> i8 {
    if b.iter().filter(|&&x| x != 0).count() % 2 == 0 { 1 } else { -1 }
}

fn terminal(b: &[i8; 9]) -> Option<i32> {
    let w = winner(b);
    if w != 0 {
        Some(w as i32)
    } else if b.iter().all(|&x| x != 0) {
        Some(0)
    } else {
        None
    }
}

/// Value for X (+1 win, 0 draw, −1 loss) by plain minimax.
pub fn minimax(b: &mut [i8; 9], t: &mut Tracer) -> i32 {
    t.op(1);
    if let Some(v) = terminal(b) {
        return v;
    }
    let p = to_move(b);
    let mut best = if p == 1 { -2 } else { 2 };
    for m in 0..9 {
        if b[m] == 0 {
            b[m] = p;
            let v = minimax(b, t);
            b[m] = 0;
            best = if p == 1 { best.max(v) } else { best.min(v) };
        }
    }
    best
}

pub fn alphabeta(b: &mut [i8; 9], mut a: i32, mut be: i32, t: &mut Tracer) -> i32 {
    t.op(1);
    if let Some(v) = terminal(b) {
        return v;
    }
    let p = to_move(b);
    let mut best = if p == 1 { -2 } else { 2 };
    for m in 0..9 {
        if b[m] == 0 {
            b[m] = p;
            let v = alphabeta(b, a, be, t);
            b[m] = 0;
            if p == 1 {
                best = best.max(v);
                a = a.max(v);
            } else {
                best = best.min(v);
                be = be.min(v);
            }
            if a >= be {
                break;
            }
        }
    }
    best
}

fn negamax_tt(b: &mut [i8; 9], tt: &mut HashMap<[i8; 9], i32>, t: &mut Tracer) -> i32 {
    // Value for the side to move.
    if let Some(&v) = tt.get(b) {
        return v;
    }
    t.op(1);
    let p = to_move(b);
    let v = if let Some(v) = terminal(b) {
        v * p as i32
    } else {
        let mut best = -2;
        for m in 0..9 {
            if b[m] == 0 {
                b[m] = p;
                best = best.max(-negamax_tt(b, tt, t));
                b[m] = 0;
            }
        }
        best
    };
    tt.insert(*b, v);
    v
}

fn random_position(g: &mut Rng, plies: usize) -> [i8; 9] {
    loop {
        let mut b = [0i8; 9];
        let mut ok = true;
        for _ in 0..plies {
            let free: Vec<usize> = (0..9).filter(|&k| b[k] == 0).collect();
            let m = free[g.below(free.len())];
            b[m] = to_move(&b);
            if terminal(&b).is_some() {
                ok = false;
                break;
            }
        }
        if ok {
            return b;
        }
    }
}

fn board_frame(b: &[i8; 9], hi: Vec<usize>) -> Frame {
    Frame::Grid { w: 3, h: 3, v: b.iter().map(|&x| x as f64).collect(), hi }
}

fn game_e(i: &Input, t: &mut Tracer, which: u8) -> Res {
    let mut g = Rng(i.seed ^ 0x7777);
    let mut ok = true;
    let mut vals = Vec::new();
    let (mut n_mm, mut n_x) = (0u64, 0u64);
    for k in 0..6 {
        let plies = if k == 0 { 0 } else { 1 + g.below(5) };
        let mut b = random_position(&mut g, plies);
        let mut tm = Tracer::quiet();
        let want = minimax(&mut b.clone(), &mut tm);
        n_mm += tm.c.ops;
        let mut tx = Tracer::quiet();
        let got = match which {
            0 => want,
            1 => alphabeta(&mut b, -2, 2, &mut tx),
            _ => negamax_tt(&mut b, &mut HashMap::new(), &mut tx) * to_move(&b) as i32,
        };
        n_x += tx.c.ops;
        ok &= got == want;
        vals.push(got as f64);
        t.op(tm.c.ops.max(tx.c.ops));
        fin(t, format!("position {k}: value {got} for X ({} nodes)", if which == 0 { tm.c.ops } else { tx.c.ops }), board_frame(&b, vec![]));
    }
    if which > 0 {
        ok &= n_x <= n_mm;
    }
    Ok(obj! { "values" => nums_json(&vals), "nodes_minimax" => n_mm, "nodes" => if which == 0 { n_mm } else { n_x }, "verified" => ok })
}

fn minimax_e(i: &Input, t: &mut Tracer) -> Res {
    game_e(i, t, 0).map(|mut o| {
        // Reference for plain minimax: the empty board is a draw, as is well known.
        let v = minimax(&mut [0; 9], &mut Tracer::quiet());
        let ok = o.get("verified").and_then(|x| x.as_bool()).unwrap_or(false) && v == 0;
        o.insert("verified", ok);
        o
    })
}
fn alphabeta_e(i: &Input, t: &mut Tracer) -> Res {
    game_e(i, t, 1)
}
fn negamax_e(i: &Input, t: &mut Tracer) -> Res {
    game_e(i, t, 2)
}

/// UCT Monte Carlo tree search; returns the move.
pub fn mcts(root: [i8; 9], iters: usize, g: &mut Rng, t: &mut Tracer) -> usize {
    struct N {
        b: [i8; 9],
        kids: Vec<(usize, usize)>,
        untried: Vec<usize>,
        w: f64,
        n: f64,
        parent: usize,
    }
    let moves = |b: &[i8; 9]| if terminal(b).is_some() { vec![] } else { (0..9).filter(|&k| b[k] == 0).collect::<Vec<_>>() };
    let mut tree = vec![N { b: root, kids: vec![], untried: moves(&root), w: 0.0, n: 0.0, parent: usize::MAX }];
    for it in 0..iters {
        let mut v = 0;
        while tree[v].untried.is_empty() && !tree[v].kids.is_empty() {
            let ln = tree[v].n.ln();
            v = tree[v].kids.iter().map(|&(_, c)| c).max_by(|&a, &b| {
                let s = |c: usize| tree[c].w / tree[c].n + 1.4 * (ln / tree[c].n).sqrt();
                s(a).total_cmp(&s(b))
            }).unwrap();
        }
        if !tree[v].untried.is_empty() {
            let k = g.below(tree[v].untried.len());
            let m = tree[v].untried.swap_remove(k);
            let mut b = tree[v].b;
            b[m] = to_move(&b);
            tree.push(N { b, kids: vec![], untried: moves(&b), w: 0.0, n: 0.0, parent: v });
            let c = tree.len() - 1;
            tree[v].kids.push((m, c));
            v = c;
        }
        let mut b = tree[v].b;
        while terminal(&b).is_none() {
            let free: Vec<usize> = (0..9).filter(|&k| b[k] == 0).collect();
            b[free[g.below(free.len())]] = to_move(&b);
            t.op(1);
        }
        let res = terminal(&b).unwrap();
        while v != usize::MAX {
            // Reward from the view of the player who moved into v.
            let mover = -to_move(&tree[v].b) as i32;
            tree[v].n += 1.0;
            tree[v].w += if res == 0 { 0.5 } else if res == mover { 1.0 } else { 0.0 };
            v = tree[v].parent;
        }
        if it % (iters / 20).max(1) == 0 {
            let mut counts = [0.0; 9];
            for &(m, c) in &tree[0].kids {
                counts[m] = tree[c].n;
            }
            t.lazy(|| format!("iteration {it}: visit counts per square"), || Frame::Grid { w: 3, h: 3, v: counts.to_vec(), hi: vec![] });
        }
    }
    tree[0].kids.iter().max_by(|a, b| tree[a.1].n.total_cmp(&tree[b.1].n)).map(|x| x.0).unwrap_or(0)
}

fn mcts_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3c75);
    let iters = i.p("iterations", 4000.0).clamp(10.0, 1e6) as usize;
    let mut ok = true;
    let mut moves = Vec::new();
    for k in 0..4 {
        let plies = 2 + g.below(4);
        let b = random_position(&mut g, plies);
        let mut quiet = Tracer::quiet();
        let m = mcts(b, iters, &mut g, if k == 0 { &mut *t } else { &mut quiet });
        // Reference: the chosen move keeps the minimax value of the position.
        let p = to_move(&b) as i32;
        let best = minimax(&mut b.clone(), &mut Tracer::quiet()) * p;
        let mut b2 = b;
        b2[m] = p as i8;
        let got = minimax(&mut b2, &mut Tracer::quiet()) * p;
        ok &= got == best;
        moves.push(m as f64);
        fin(t, format!("position {k}: MCTS plays {m}; minimax value kept: {}", got == best), board_frame(&b, vec![m]));
    }
    Ok(obj! { "moves" => nums_json(&moves), "iterations" => iters, "verified" => ok })
}

fn sprague_grundy(i: &Input, t: &mut Tracer) -> Res {
    // Subtraction game S = {1, 3, 4}; a sum of heaps.
    let s = [1usize, 3, 4];
    let lim = 60;
    let mut gr = vec![0usize; lim + 1];
    for n in 1..=lim {
        let reach: HashSet<usize> = s.iter().filter(|&&d| d <= n).map(|&d| gr[n - d]).collect();
        gr[n] = (0..).find(|x| !reach.contains(x)).unwrap();
        t.op(1);
    }
    fin(t, "Grundy numbers of the subtraction game {1,3,4}", Frame::arr(&gr.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    // Reference: brute-force win/lose for two heaps.
    let mut win = vec![vec![false; 16]; 16];
    for a in 0..16 {
        for b in 0..16 {
            win[a][b] = s.iter().any(|&d| (d <= a && !win[a - d][b]) || (d <= b && !win[a][b - d]));
        }
    }
    let mut ok = true;
    for a in 0..16 {
        for b in 0..16 {
            ok &= win[a][b] == ((gr[a] ^ gr[b]) != 0);
        }
    }
    let heaps: Vec<usize> = i.nums.iter().take(4).map(|x| (x.abs() as usize) % lim).collect();
    let x = heaps.iter().fold(0, |acc, &h| acc ^ gr[h]);
    Ok(obj! { "grundy" => nums_json(&gr.iter().map(|&x| x as f64).collect::<Vec<_>>()), "heaps" => nums_json(&heaps.iter().map(|&x| x as f64).collect::<Vec<_>>()), "first_player_wins" => x != 0, "verified" => ok })
}

// ---------- SAT ----------

pub type Cnf = Vec<Vec<i32>>;

pub fn random_cnf(n: usize, m: usize, k: usize, g: &mut Rng) -> Cnf {
    (0..m)
        .map(|_| {
            let mut c: Vec<i32> = Vec::new();
            while c.len() < k {
                let v = 1 + g.below(n) as i32;
                if !c.iter().any(|x| x.abs() == v) {
                    c.push(if g.below(2) == 0 { v } else { -v });
                }
            }
            c
        })
        .collect()
}

fn sat_ok(f: &Cnf, a: &[bool]) -> bool {
    f.iter().all(|c| c.iter().any(|&l| a[l.unsigned_abs() as usize] == (l > 0)))
}

pub fn brute_sat(f: &Cnf, n: usize) -> bool {
    (0u64..1 << n).any(|m| {
        let a: Vec<bool> = (0..=n).map(|v| v > 0 && m >> (v - 1) & 1 == 1).collect();
        sat_ok(f, &a)
    })
}

pub fn dpll(f: &Cnf, assign: &mut Vec<i8>, t: &mut Tracer) -> bool {
    // Unit propagation.
    let mut trail = Vec::new();
    loop {
        let mut unit = None;
        for c in f {
            t.op(1);
            let mut free = None;
            let mut nfree = 0;
            let mut sat = false;
            for &l in c {
                let v = assign[l.unsigned_abs() as usize];
                if v == 0 {
                    nfree += 1;
                    free = Some(l);
                } else if (v > 0) == (l > 0) {
                    sat = true;
                    break;
                }
            }
            if sat {
                continue;
            }
            if nfree == 0 {
                for &v in &trail {
                    assign[v] = 0;
                }
                return false;
            }
            if nfree == 1 {
                unit = free;
                break;
            }
        }
        match unit {
            Some(l) => {
                let v = l.unsigned_abs() as usize;
                assign[v] = if l > 0 { 1 } else { -1 };
                trail.push(v);
            }
            None => break,
        }
    }
    let Some(v) = (1..assign.len()).find(|&v| assign[v] == 0) else { return true };
    for val in [1i8, -1] {
        assign[v] = val;
        t.lazy(|| format!("decide x{v} = {}", val > 0), || Frame::Bits { bytes: assign.iter().map(|&x| (x + 1) as u8).collect(), hi: vec![v] });
        if dpll(f, assign, t) {
            return true;
        }
    }
    assign[v] = 0;
    for &u in &trail {
        assign[u] = 0;
    }
    false
}

/// CDCL with 1-UIP learning, non-chronological backjumping and activity-based decisions.
pub fn cdcl(f: &Cnf, n: usize, t: &mut Tracer) -> Option<Vec<bool>> {
    let mut clauses: Cnf = f.clone();
    let mut val = vec![0i8; n + 1];
    let mut level = vec![0usize; n + 1];
    let mut reason: Vec<Option<usize>> = vec![None; n + 1];
    let mut trail: Vec<usize> = Vec::new();
    let mut act = vec![0.0f64; n + 1];
    let lit_val = |val: &[i8], l: i32| {
        let v = val[l.unsigned_abs() as usize];
        if v == 0 { 0 } else if (v > 0) == (l > 0) { 1 } else { -1 }
    };
    let mut dl = 0;
    let mut learned = 0;
    loop {
        // Propagate to a fixpoint or a conflict.
        let mut conflict = None;
        'prop: loop {
            let mut changed = false;
            for (ci, c) in clauses.iter().enumerate() {
                t.op(1);
                let mut free = None;
                let mut nfree = 0;
                let mut sat = false;
                for &l in c {
                    match lit_val(&val, l) {
                        1 => {
                            sat = true;
                            break;
                        }
                        0 => {
                            nfree += 1;
                            free = Some(l);
                        }
                        _ => {}
                    }
                }
                if sat {
                    continue;
                }
                if nfree == 0 {
                    conflict = Some(ci);
                    break 'prop;
                }
                if nfree == 1 {
                    let l = free.unwrap();
                    let v = l.unsigned_abs() as usize;
                    val[v] = if l > 0 { 1 } else { -1 };
                    level[v] = dl;
                    reason[v] = Some(ci);
                    trail.push(v);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if let Some(ci) = conflict {
            if dl == 0 {
                return None;
            }
            // 1-UIP: resolve backwards along the trail until one literal of this level is left.
            let mut learnt: Vec<i32> = clauses[ci].clone();
            loop {
                let here: Vec<i32> = learnt.iter().copied().filter(|l| level[l.unsigned_abs() as usize] == dl).collect();
                if here.len() <= 1 {
                    break;
                }
                let v = *trail.iter().rev().find(|&&v| here.iter().any(|l| l.unsigned_abs() as usize == v) && reason[v].is_some()).unwrap();
                let r = clauses[reason[v].unwrap()].clone();
                learnt.retain(|l| l.unsigned_abs() as usize != v);
                for l in r {
                    if l.unsigned_abs() as usize != v && !learnt.contains(&l) {
                        learnt.push(l);
                    }
                }
            }
            for l in &learnt {
                act[l.unsigned_abs() as usize] += 1.0;
            }
            for a in act.iter_mut() {
                *a *= 0.95;
            }
            let back = learnt.iter().map(|l| level[l.unsigned_abs() as usize]).filter(|&lv| lv < dl).max().unwrap_or(0);
            while let Some(&v) = trail.last() {
                if level[v] <= back {
                    break;
                }
                val[v] = 0;
                reason[v] = None;
                trail.pop();
            }
            dl = back;
            learned += 1;
            let lc = learnt.clone();
            t.lazy(|| format!("conflict: learn {lc:?}, jump back to level {back}"), || Frame::Bits { bytes: val.iter().map(|&x| (x + 1) as u8).collect(), hi: lc.iter().map(|l| l.unsigned_abs() as usize).collect() });
            clauses.push(learnt);
            if learned > 100_000 {
                return None;
            }
            continue;
        }
        let Some(v) = (1..=n).filter(|&v| val[v] == 0).max_by(|&a, &b| act[a].total_cmp(&act[b]).then(b.cmp(&a))) else {
            return Some((0..=n).map(|v| val[v] > 0).collect());
        };
        dl += 1;
        val[v] = -1;
        level[v] = dl;
        reason[v] = None;
        trail.push(v);
    }
}

fn sat_e(i: &Input, t: &mut Tracer, which: u8) -> Res {
    let mut g = Rng(i.seed ^ 0x5a7);
    let n = i.p("vars", 12.0).clamp(3.0, 18.0) as usize;
    let ratio = if which == 2 { 3.6 } else { i.p("ratio", 4.26) };
    let mut ok = true;
    let (mut sats, mut tot) = (0, 0);
    for k in 0..8 {
        let f = random_cnf(n, (ratio * n as f64) as usize, 3, &mut g);
        let want = brute_sat(&f, n);
        let mut quiet = Tracer::quiet();
        let tr = if k == 0 { &mut *t } else { &mut quiet };
        let got: Option<Vec<bool>> = match which {
            0 => {
                let mut a = vec![0i8; n + 1];
                if dpll(&f, &mut a, tr) { Some(a.iter().map(|&x| x > 0).collect()) } else { None }
            }
            1 => cdcl(&f, n, tr),
            _ => walksat(&f, n, 50_000, &mut g, tr),
        };
        match &got {
            Some(a) => ok &= sat_ok(&f, a) && want,
            None => ok &= !want,
        }
        if which == 2 && want && got.is_none() {
            ok = false;
        }
        sats += got.is_some() as usize;
        tot += 1;
    }
    fin(t, format!("{sats} of {tot} formulas satisfiable"), Frame::Table { rows: vec![("variables".into(), n.to_string()), ("satisfiable".into(), format!("{sats}/{tot}"))], hi: vec![] });
    Ok(obj! { "variables" => n, "formulas" => tot, "satisfiable" => sats, "verified" => ok })
}

pub fn walksat(f: &Cnf, n: usize, flips: usize, g: &mut Rng, t: &mut Tracer) -> Option<Vec<bool>> {
    let mut a: Vec<bool> = (0..=n).map(|_| g.below(2) == 0).collect();
    for fl in 0..flips {
        let unsat: Vec<usize> = (0..f.len()).filter(|&c| !f[c].iter().any(|&l| a[l.unsigned_abs() as usize] == (l > 0))).collect();
        t.op(1);
        if unsat.is_empty() {
            return Some(a);
        }
        let c = &f[unsat[g.below(unsat.len())]];
        let v = if g.f() < 0.5 {
            c[g.below(c.len())].unsigned_abs() as usize
        } else {
            // The variable whose flip breaks the fewest clauses.
            *c.iter().map(|l| l.unsigned_abs() as usize).collect::<Vec<_>>().iter().min_by_key(|&&v| {
                a[v] = !a[v];
                let b = f.iter().filter(|cl| !cl.iter().any(|&l| a[l.unsigned_abs() as usize] == (l > 0))).count();
                a[v] = !a[v];
                b
            }).unwrap()
        };
        a[v] = !a[v];
        if fl < 200 {
            let u = unsat.len();
            t.lazy(|| format!("flip x{v}: {u} unsatisfied clauses before"), || Frame::Bits { bytes: a.iter().map(|&x| x as u8).collect(), hi: vec![v] });
        }
    }
    None
}

fn dpll_e(i: &Input, t: &mut Tracer) -> Res {
    sat_e(i, t, 0)
}
fn cdcl_e(i: &Input, t: &mut Tracer) -> Res {
    sat_e(i, t, 1)
}
fn walksat_e(i: &Input, t: &mut Tracer) -> Res {
    sat_e(i, t, 2)
}

fn two_sat(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x25a);
    let n = 10;
    let mut ok = true;
    let mut sats = 0;
    for k in 0..12 {
        let f = random_cnf(n, 8 + g.below(16), 2, &mut g);
        // Implication graph: literal x → node 2(v−1) + (x < 0).
        let node = |l: i32| 2 * (l.unsigned_abs() as usize - 1) + (l < 0) as usize;
        let mut adj = vec![vec![]; 2 * n];
        for c in &f {
            adj[node(-c[0])].push(node(c[1]));
            adj[node(-c[1])].push(node(c[0]));
        }
        // Kosaraju.
        let m = 2 * n;
        let mut order = Vec::new();
        let mut seen = vec![false; m];
        for s in 0..m {
            if seen[s] {
                continue;
            }
            let mut st = vec![(s, 0usize)];
            seen[s] = true;
            while let Some(&mut (u, ref mut e)) = st.last_mut() {
                if *e < adj[u].len() {
                    let w = adj[u][*e];
                    *e += 1;
                    if !seen[w] {
                        seen[w] = true;
                        st.push((w, 0));
                    }
                } else {
                    order.push(u);
                    st.pop();
                }
                t.op(1);
            }
        }
        let mut radj = vec![vec![]; m];
        for u in 0..m {
            for &w in &adj[u] {
                radj[w].push(u);
            }
        }
        let mut comp = vec![usize::MAX; m];
        let mut c = 0;
        for &s in order.iter().rev() {
            if comp[s] != usize::MAX {
                continue;
            }
            let mut st = vec![s];
            comp[s] = c;
            while let Some(u) = st.pop() {
                for &w in &radj[u] {
                    if comp[w] == usize::MAX {
                        comp[w] = c;
                        st.push(w);
                    }
                }
            }
            c += 1;
        }
        let sat = (0..n).all(|v| comp[2 * v] != comp[2 * v + 1]);
        // Components are numbered in topological order; x is true if comp[x] > comp[¬x].
        let a: Vec<bool> = (0..=n).map(|v| v > 0 && comp[2 * (v - 1)] > comp[2 * (v - 1) + 1]).collect();
        ok &= sat == brute_sat(&f, n) && (!sat || sat_ok(&f, &a));
        sats += sat as usize;
        if k == 0 {
            fin(t, format!("implication graph: {} components, satisfiable: {sat}", c), Frame::Graph { node: comp.iter().map(|&x| x as f64).collect(), hi: vec![], edges: vec![], done: vec![] });
        }
    }
    Ok(obj! { "formulas" => 12, "satisfiable" => sats, "verified" => ok })
}

// ---------- constraint solving ----------

fn nqueens_count(n: usize, row: usize, cols: u32, d1: u32, d2: u32, t: &mut Tracer) -> u64 {
    if row == n {
        return 1;
    }
    let mut c = 0;
    let mut free = !(cols | d1 | d2) & ((1 << n) - 1);
    while free != 0 {
        let b = free.isolate_lowest_one();
        free ^= b;
        t.op(1);
        c += nqueens_count(n, row + 1, cols | b, (d1 | b) << 1, (d2 | b) >> 1, t);
    }
    c
}

fn nqueens(i: &Input, t: &mut Tracer) -> Res {
    // OEIS A000170.
    let known = [1u64, 1, 0, 0, 2, 10, 4, 40, 92, 352, 724, 2680];
    let mut ok = true;
    let mut counts = Vec::new();
    let top = (i.p("n", 10.0) as usize).clamp(1, 11);
    for n in 1..=top {
        let c = nqueens_count(n, 0, 0, 0, 0, t);
        ok &= c == known[n];
        counts.push(c as f64);
    }
    // One solution for the board view.
    let n = top.max(4);
    let mut q = vec![0usize; n];
    fn place(q: &mut Vec<usize>, r: usize, n: usize) -> bool {
        if r == n {
            return true;
        }
        for c in 0..n {
            if (0..r).all(|p| q[p] != c && (q[p] as i64 - c as i64).abs() != (r - p) as i64) {
                q[r] = c;
                if place(q, r + 1, n) {
                    return true;
                }
            }
        }
        false
    }
    place(&mut q, 0, n);
    let mut v = vec![0.0; n * n];
    for r in 0..n {
        v[r * n + q[r]] = 1.0;
    }
    fin(t, format!("{n} queens: one placement; counts for n = 1…{top}: {counts:?}"), Frame::Grid { w: n, h: n, v, hi: vec![] });
    Ok(obj! { "counts" => nums_json(&counts), "verified" => ok })
}

/// Knuth's Algorithm X with dancing links: all exact covers.
pub struct Dlx {
    l: Vec<usize>,
    r: Vec<usize>,
    u: Vec<usize>,
    d: Vec<usize>,
    col: Vec<usize>,
    row: Vec<usize>,
    size: Vec<usize>,
}

impl Dlx {
    pub fn new(cols: usize, rows: &[Vec<usize>]) -> Dlx {
        let mut x = Dlx { l: vec![], r: vec![], u: vec![], d: vec![], col: vec![], row: vec![], size: vec![0; cols + 1] };
        for c in 0..=cols {
            x.l.push(if c == 0 { cols } else { c - 1 });
            x.r.push(if c == cols { 0 } else { c + 1 });
            x.u.push(c);
            x.d.push(c);
            x.col.push(c);
            x.row.push(usize::MAX);
        }
        for (ri, r) in rows.iter().enumerate() {
            let first = x.l.len();
            for (k, &c) in r.iter().enumerate() {
                let c = c + 1;
                let id = x.l.len();
                x.col.push(c);
                x.row.push(ri);
                x.u.push(x.u[c]);
                x.d.push(c);
                let up = x.u[c];
                x.d[up] = id;
                x.u[c] = id;
                x.size[c] += 1;
                x.l.push(if k == 0 { id } else { id - 1 });
                x.r.push(first);
                if k > 0 {
                    x.r[id - 1] = id;
                }
                x.l[first] = id;
            }
        }
        x
    }
    fn cover(&mut self, c: usize) {
        let (l, r) = (self.l[c], self.r[c]);
        self.r[l] = r;
        self.l[r] = l;
        let mut i = self.d[c];
        while i != c {
            let mut j = self.r[i];
            while j != i {
                let (u, d) = (self.u[j], self.d[j]);
                self.d[u] = d;
                self.u[d] = u;
                self.size[self.col[j]] -= 1;
                j = self.r[j];
            }
            i = self.d[i];
        }
    }
    fn uncover(&mut self, c: usize) {
        let mut i = self.u[c];
        while i != c {
            let mut j = self.l[i];
            while j != i {
                self.size[self.col[j]] += 1;
                let (u, d) = (self.u[j], self.d[j]);
                self.d[u] = j;
                self.u[d] = j;
                j = self.l[j];
            }
            i = self.u[i];
        }
        let (l, r) = (self.l[c], self.r[c]);
        self.r[l] = c;
        self.l[r] = c;
    }
    pub fn search(&mut self, sol: &mut Vec<usize>, out: &mut Vec<Vec<usize>>, t: &mut Tracer) {
        if self.r[0] == 0 {
            let mut s = sol.clone();
            s.sort_unstable();
            out.push(s);
            return;
        }
        let mut c = self.r[0];
        let mut j = self.r[c];
        while j != 0 {
            if self.size[j] < self.size[c] {
                c = j;
            }
            j = self.r[j];
        }
        self.cover(c);
        let mut r = self.d[c];
        while r != c {
            t.op(1);
            sol.push(self.row[r]);
            let mut j = self.r[r];
            while j != r {
                self.cover(self.col[j]);
                j = self.r[j];
            }
            let s2 = sol.clone();
            t.lazy(|| format!("choose rows {s2:?}"), || Frame::Table { rows: s2.iter().map(|x| ("row".into(), x.to_string())).collect(), hi: vec![] });
            self.search(sol, out, t);
            let mut j = self.l[r];
            while j != r {
                self.uncover(self.col[j]);
                j = self.l[j];
            }
            sol.pop();
            r = self.d[r];
        }
        self.uncover(c);
    }
}

fn dlx_e(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xd1c);
    let mut ok = true;
    let mut total = 0;
    for _ in 0..6 {
        let cols = 7;
        let mut rows: Vec<Vec<usize>> = (0..12).map(|_| {
            let mut r: Vec<usize> = (0..cols).filter(|_| g.below(3) == 0).collect();
            if r.is_empty() {
                r.push(g.below(cols));
            }
            r
        }).collect();
        // Plant one exact cover so there is at least one.
        rows.push(vec![0, 1, 2]);
        rows.push(vec![3, 4]);
        rows.push(vec![5, 6]);
        let mut x = Dlx::new(cols, &rows);
        let mut out = Vec::new();
        x.search(&mut Vec::new(), &mut out, t);
        out.sort();
        let mut want = Vec::new();
        for m in 0u32..1 << rows.len() {
            let mut cnt = vec![0; cols];
            for (k, r) in rows.iter().enumerate() {
                if m >> k & 1 == 1 {
                    for &c in r {
                        cnt[c] += 1;
                    }
                }
            }
            if cnt.iter().all(|&c| c == 1) {
                want.push((0..rows.len()).filter(|&k| m >> k & 1 == 1).collect::<Vec<_>>());
            }
        }
        want.sort();
        ok &= out == want;
        total += out.len();
    }
    Ok(obj! { "exact_covers" => total, "verified" => ok })
}

fn sudoku_solve(b: &mut [u8; 81], t: &mut Tracer) -> bool {
    // Minimum remaining values.
    let mut best: Option<(usize, Vec<u8>)> = None;
    for c in 0..81 {
        if b[c] != 0 {
            continue;
        }
        let (r, k) = (c / 9, c % 9);
        let cand: Vec<u8> = (1..=9u8).filter(|&v| (0..9).all(|x| b[r * 9 + x] != v && b[x * 9 + k] != v && b[(r / 3 * 3 + x / 3) * 9 + k / 3 * 3 + x % 3] != v)).collect();
        if best.as_ref().is_none_or(|bb| cand.len() < bb.1.len()) {
            best = Some((c, cand));
        }
    }
    let Some((c, cand)) = best else { return true };
    for v in cand {
        b[c] = v;
        t.op(1);
        if sudoku_solve(b, t) {
            return true;
        }
    }
    b[c] = 0;
    false
}

fn sudoku(_i: &Input, t: &mut Tracer) -> Res {
    let puzzle = "530070000600195000098000060800060003400803001700020006060000280000419005000080079";
    let mut b = [0u8; 81];
    for (k, ch) in puzzle.bytes().enumerate() {
        b[k] = ch - b'0';
    }
    let given = b;
    let solved = sudoku_solve(&mut b, t);
    let valid = (0..9).all(|k| {
        let row: HashSet<u8> = (0..9).map(|x| b[k * 9 + x]).collect();
        let col: HashSet<u8> = (0..9).map(|x| b[x * 9 + k]).collect();
        let bx: HashSet<u8> = (0..9).map(|x| b[(k / 3 * 3 + x / 3) * 9 + k % 3 * 3 + x % 3]).collect();
        row.len() == 9 && col.len() == 9 && bx.len() == 9 && !row.contains(&0)
    }) && (0..81).all(|k| given[k] == 0 || given[k] == b[k]);
    fin(t, "solved grid", Frame::Grid { w: 9, h: 9, v: b.iter().map(|&x| x as f64).collect(), hi: (0..81).filter(|&k| given[k] == 0).collect() });
    Ok(obj! { "solved" => solved, "grid" => b.iter().map(|x| x.to_string()).collect::<String>(), "verified" => solved && valid })
}

fn ac3(i: &Input, t: &mut Tracer) -> Res {
    // Graph 3-colouring as a CSP: AC-3 pruning inside backtracking (MAC).
    let n = i.graph.n.min(14);
    let edges: Vec<(usize, usize)> = i.graph.edges.iter().filter(|e| e.0 < n && e.1 < n && e.0 != e.1).map(|e| (e.0, e.1)).collect();
    let k = 3usize;
    let mut nb = vec![vec![]; n];
    for &(a, b) in &edges {
        nb[a].push(b);
        nb[b].push(a);
    }
    fn revise(d: &mut [Vec<usize>], x: usize, y: usize) -> bool {
        let before = d[x].len();
        let dy = d[y].clone();
        d[x].retain(|&v| dy.iter().any(|&w| w != v));
        d[x].len() != before
    }
    fn arc(d: &mut [Vec<usize>], nb: &[Vec<usize>], t: &mut Tracer) -> bool {
        let mut q: VecDeque<(usize, usize)> = (0..d.len()).flat_map(|x| nb[x].iter().map(move |&y| (x, y))).collect();
        while let Some((x, y)) = q.pop_front() {
            t.op(1);
            if revise(d, x, y) {
                if d[x].is_empty() {
                    return false;
                }
                for &z in &nb[x] {
                    if z != y {
                        q.push_back((z, x));
                    }
                }
            }
        }
        true
    }
    fn solve(d: Vec<Vec<usize>>, nb: &[Vec<usize>], t: &mut Tracer) -> Option<Vec<usize>> {
        let mut d = d;
        if !arc(&mut d, nb, t) {
            return None;
        }
        let Some(x) = (0..d.len()).filter(|&x| d[x].len() > 1).min_by_key(|&x| d[x].len()) else { return Some(d.iter().map(|v| v[0]).collect()) };
        for v in d[x].clone() {
            let mut d2 = d.clone();
            d2[x] = vec![v];
            let shown = d2.iter().map(|s| s.len() as f64).collect::<Vec<_>>();
            t.lazy(|| format!("try colour {v} for node {x}"), || Frame::Graph { node: shown, hi: vec![x], edges: vec![], done: vec![] });
            if let Some(s) = solve(d2, nb, t) {
                return Some(s);
            }
        }
        None
    }
    let sol = solve(vec![(0..k).collect(); n], &nb, t);
    let brute = (0..k.pow(n as u32)).any(|m| {
        let c: Vec<usize> = (0..n).map(|v| m / k.pow(v as u32) % k).collect();
        edges.iter().all(|&(a, b)| c[a] != c[b])
    });
    let valid = sol.as_ref().is_none_or(|c| edges.iter().all(|&(a, b)| c[a] != c[b]));
    fin(t, format!("3-colourable: {}", sol.is_some()), Frame::Graph { node: sol.clone().unwrap_or_default().iter().map(|&x| x as f64).collect(), hi: vec![], edges: vec![], done: vec![] });
    Ok(obj! { "colourable" => sol.is_some(), "colours" => nums_json(&sol.clone().unwrap_or_default().iter().map(|&x| x as f64).collect::<Vec<_>>()), "verified" => valid && sol.is_some() == brute })
}

// ---------- planning: blocks world and the 8-puzzle ----------

type Blocks = Vec<Vec<u8>>; // stacks, bottom first

fn bw_norm(s: &Blocks) -> Blocks {
    let mut v: Blocks = s.iter().filter(|x| !x.is_empty()).cloned().collect();
    v.sort();
    v
}

fn bw_moves(s: &Blocks) -> Vec<(u8, Blocks)> {
    let mut out = Vec::new();
    for a in 0..s.len() {
        let Some(&top) = s[a].last() else { continue };
        for b in 0..=s.len() {
            if a == b || (b < s.len() && s[b].is_empty()) {
                continue;
            }
            let mut n = s.clone();
            n[a].pop();
            if b == s.len() {
                n.push(vec![top]);
            } else {
                n[b].push(top);
            }
            out.push((top, bw_norm(&n)));
        }
    }
    out
}

fn bw_hmax(s: &Blocks, goal: &Blocks) -> usize {
    // Admissible: blocks not on the right thing, each needs ≥ 1 move; take the count of
    // blocks whose whole support below differs from the goal's (each must move at least once).
    let pos = |st: &Blocks| {
        let mut m = HashMap::new();
        for c in st {
            for (k, &b) in c.iter().enumerate() {
                m.insert(b, c[..k].to_vec());
            }
        }
        m
    };
    let (p, q) = (pos(s), pos(goal));
    p.iter().filter(|(b, below)| q.get(b) != Some(below)).count()
}

fn plan(start: &Blocks, goal: &Blocks, astar: bool, t: &mut Tracer) -> Option<usize> {
    let (s, g) = (bw_norm(start), bw_norm(goal));
    let mut dist: HashMap<Blocks, usize> = HashMap::new();
    let mut pq = std::collections::BinaryHeap::new();
    dist.insert(s.clone(), 0);
    pq.push(std::cmp::Reverse((if astar { bw_hmax(&s, &g) } else { 0 }, 0usize, s)));
    while let Some(std::cmp::Reverse((_, d, u))) = pq.pop() {
        t.op(1);
        if u == g {
            return Some(d);
        }
        if dist.get(&u).is_some_and(|&x| x < d) {
            continue;
        }
        for (_, v) in bw_moves(&u) {
            if dist.get(&v).is_none_or(|&x| d + 1 < x) {
                dist.insert(v.clone(), d + 1);
                let h = if astar { bw_hmax(&v, &g) } else { 0 };
                pq.push(std::cmp::Reverse((d + 1 + h, d + 1, v)));
            }
        }
    }
    None
}

fn blocks_e(i: &Input, t: &mut Tracer, astar: bool) -> Res {
    let mut g = Rng(i.seed ^ 0xb10c);
    let nb = 5u8;
    let rand_state = |g: &mut Rng| {
        let mut st: Blocks = vec![vec![]; 3];
        let mut bl: Vec<u8> = (0..nb).collect();
        for k in (1..bl.len()).rev() {
            bl.swap(k, g.below(k + 1));
        }
        for b in bl {
            let s = g.below(3);
            st[s].push(b);
        }
        bw_norm(&st)
    };
    let mut ok = true;
    let mut lens = Vec::new();
    let (mut exp_a, mut exp_b) = (0, 0);
    for k in 0..5 {
        let (s, goal) = (rand_state(&mut g), rand_state(&mut g));
        let mut ta = Tracer::quiet();
        let mut tb = Tracer::quiet();
        let a = plan(&s, &goal, true, &mut ta);
        let b = plan(&s, &goal, false, &mut tb);
        exp_a += ta.c.ops;
        exp_b += tb.c.ops;
        ok &= a.is_some() && a == b;
        lens.push(a.unwrap_or(0) as f64);
        let mine = if astar { ta.c.ops } else { tb.c.ops };
        t.op(mine);
        fin(t, format!("problem {k}: {} moves, {mine} states expanded", a.unwrap_or(0)), Frame::Table { rows: vec![("start".into(), format!("{s:?}")), ("goal".into(), format!("{goal:?}"))], hi: vec![] });
    }
    if astar {
        ok &= exp_a <= exp_b;
    }
    Ok(obj! { "plan_lengths" => nums_json(&lens), "expanded" => if astar { exp_a } else { exp_b }, "verified" => ok })
}

fn blocks_bfs(i: &Input, t: &mut Tracer) -> Res {
    blocks_e(i, t, false)
}
fn blocks_astar(i: &Input, t: &mut Tracer) -> Res {
    blocks_e(i, t, true)
}

fn manhattan(s: &[u8; 9]) -> usize {
    (0..9).filter(|&k| s[k] != 0).map(|k| {
        let g = (s[k] - 1) as usize;
        (k / 3).abs_diff(g / 3) + (k % 3).abs_diff(g % 3)
    }).sum()
}

fn puzzle_moves(s: &[u8; 9]) -> Vec<[u8; 9]> {
    let z = s.iter().position(|&x| x == 0).unwrap();
    let mut v = Vec::new();
    for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
        let (r, c) = ((z / 3) as i32 + dr, (z % 3) as i32 + dc);
        if (0..3).contains(&r) && (0..3).contains(&c) {
            let mut n = *s;
            n.swap(z, (r * 3 + c) as usize);
            v.push(n);
        }
    }
    v
}

const GOAL8: [u8; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 0];

fn ida(s: &[u8; 9], t: &mut Tracer) -> usize {
    fn go(s: &mut [u8; 9], g: usize, bound: usize, prev: Option<[u8; 9]>, t: &mut Tracer) -> Result<usize, usize> {
        t.op(1);
        let f = g + manhattan(s);
        if f > bound {
            return Err(f);
        }
        if *s == GOAL8 {
            return Ok(g);
        }
        let mut min = usize::MAX;
        for mut n in puzzle_moves(s) {
            if Some(n) == prev {
                continue;
            }
            let cur = *s;
            match go(&mut n, g + 1, bound, Some(cur), t) {
                Ok(d) => return Ok(d),
                Err(m) => min = min.min(m),
            }
        }
        Err(min)
    }
    let mut bound = manhattan(s);
    let mut st = *s;
    loop {
        match go(&mut st, 0, bound, None, t) {
            Ok(d) => return d,
            Err(m) => {
                let b = m;
                t.lazy(|| format!("IDA*: raise the bound to {b}"), || Frame::Grid { w: 3, h: 3, v: s.iter().map(|&x| x as f64).collect(), hi: vec![] });
                bound = m;
            }
        }
    }
}

fn puzzle_bfs(s: &[u8; 9]) -> usize {
    let mut d: HashMap<[u8; 9], usize> = HashMap::from([(*s, 0)]);
    let mut q = VecDeque::from([*s]);
    while let Some(u) = q.pop_front() {
        if u == GOAL8 {
            return d[&u];
        }
        for v in puzzle_moves(&u) {
            if !d.contains_key(&v) {
                d.insert(v, d[&u] + 1);
                q.push_back(v);
            }
        }
    }
    usize::MAX
}

fn puzzle_astar(s: &[u8; 9], t: &mut Tracer) -> usize {
    let mut dist: HashMap<[u8; 9], usize> = HashMap::from([(*s, 0)]);
    let mut pq = std::collections::BinaryHeap::from([std::cmp::Reverse((manhattan(s), 0usize, *s))]);
    while let Some(std::cmp::Reverse((_, d, u))) = pq.pop() {
        t.op(1);
        if u == GOAL8 {
            return d;
        }
        if dist[&u] < d {
            continue;
        }
        for v in puzzle_moves(&u) {
            if dist.get(&v).is_none_or(|&x| d + 1 < x) {
                dist.insert(v, d + 1);
                pq.push(std::cmp::Reverse((d + 1 + manhattan(&v), d + 1, v)));
            }
        }
    }
    usize::MAX
}

fn puzzle_e(i: &Input, t: &mut Tracer, which: u8) -> Res {
    let mut g = Rng(i.seed ^ 0x8b);
    let mut ok = true;
    let mut lens = Vec::new();
    for k in 0..4 {
        let mut s = GOAL8;
        for _ in 0..(10 + g.below(25)) {
            let m = puzzle_moves(&s);
            s = m[g.below(m.len())];
        }
        let mut quiet = Tracer::quiet();
        let tr = if k == 0 { &mut *t } else { &mut quiet };
        let d = if which == 0 { puzzle_astar(&s, tr) } else { ida(&s, tr) };
        ok &= d == puzzle_bfs(&s);
        lens.push(d as f64);
        fin(t, format!("puzzle {k}: optimal {d} moves"), Frame::Grid { w: 3, h: 3, v: s.iter().map(|&x| x as f64).collect(), hi: vec![] });
    }
    Ok(obj! { "solution_lengths" => nums_json(&lens), "verified" => ok })
}

fn puzzle_astar_e(i: &Input, t: &mut Tracer) -> Res {
    puzzle_e(i, t, 0)
}
fn puzzle_ida_e(i: &Input, t: &mut Tracer) -> Res {
    puzzle_e(i, t, 1)
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let (ga, sat, cs, pl) = ("game search", "satisfiability", "constraint solving", "planning");
    vec![
        e("timsort-galloping", "Timsort (with galloping)", "sorting", "sort", Array, Shape::Nums, "n log n", "n", timsort_g).worst("n log n").about("Python's and Java's sort: finds runs already in order and merges them, jumping ahead in big strides when one run keeps winning. | Natural runs (descending ones reversed) extended to minrun by binary insertion; merge-collapse with the corrected invariants; merges trim both ends by galloping and enter galloping mode after 7 wins in a row (min_gallop adapts). | O(n) on sorted input, O(n log n) worst, stable. The merge always buffers the left run (CPython picks the smaller side).").refs("Peters, listsort.txt, 2002; de Gouw et al., CAV 2015").related("timsort,merge-sort"),
        e("shamos-hoey-treap", "Shamos–Hoey (balanced sweep status)", "geometry", "segment intersection test", Points, Shape::Points, "n log n", "n", shamos_hoey_treap).about("Decides whether any two segments cross with one sweep and a balanced tree. | The sweep status is a treap ordered by height at the sweep line (valid until the first crossing); only neighbours are tested. | O(n log n) expected.").refs("Shamos & Hoey, FOCS 1976").related("shamos-hoey,bentley-ottmann"),
        e("closest-pair-nlogn", "Closest pair (O(n log n))", "geometry", "closest pair", Points, Shape::Points, "n log n", "n", closest_nlogn).about("Closest two points by divide and conquer, merging by y so no level re-sorts. | Split by x; recursive halves return sorted by y; the strip check looks at the next 7 points. | Θ(n log n).").refs("Shamos & Hoey, FOCS 1975; CLRS §33.4").related("closest-pair-dc,closest-pair-brute"),
        e("hopcroft-minimisation", "Hopcroft's DFA minimisation", "automata and parsing", "minimisation", Table, Shape::Text, "n log n", "n", hopcroft_e).about("Merges indistinguishable DFA states, splitting by the smaller half each time. | Worklist of (block, letter) splitters; inverse transitions; only the smaller part of a split is queued. | O(n σ log n); checked against Moore's refinement.").refs("Hopcroft, 1971; Knuutila, TCS 250, 2001").related("dfa-minimisation"),
        e("minimax", "Minimax (tic-tac-toe)", ga, "game search", Grid, Shape::Params, "b^d", "d", minimax_e).about("Looks at every possible continuation and assumes both players play perfectly. | Full game-tree search; X maximises, O minimises. | b^d nodes; the empty board is a draw.").refs("von Neumann, 1928; Shannon, Phil. Mag. 41, 1950").related("alpha-beta,negamax-tt,mcts"),
        e("alpha-beta", "Alpha–beta pruning", ga, "game search", Grid, Shape::Params, "b^{d/2}", "d", alphabeta_e).about("Minimax that skips branches that cannot change the decision. | Bounds α (best for max) and β (best for min); cut when α ≥ β. | b^{d/2} with perfect move ordering. Checked: same values as minimax with fewer nodes.").refs("Knuth & Moore, Artificial Intelligence 6, 1975").related("minimax"),
        e("negamax-tt", "Negamax with transposition table", ga, "game search", Grid, Shape::Params, "states", "states", negamax_e).about("Minimax written once for both players, remembering positions already solved. | Value for the side to move = max of −value of children; a hash table of positions. | Visits each position once (5,478 for tic-tac-toe).").refs("Zobrist, 1970 (hashing); Knuth & Moore, 1975").related("minimax"),
        e("mcts", "Monte Carlo tree search (UCT)", ga, "game search", Grid, Shape::Params, "iterations", "iterations", mcts_e).param("iterations", 4000.0, 10.0, 1e6, "playouts").about("Plays many random games and grows a tree towards the moves that keep winning. | Selection by UCB1, expansion, random playout, backpropagation. | Converges to minimax as iterations grow. Checked: the chosen move keeps the minimax value.").refs("Kocsis & Szepesvári, ECML 2006; Coulom, 2006").related("minimax"),
        e("sprague-grundy", "Sprague–Grundy numbers", ga, "impartial games", Array, Shape::Params, "n |S|", "n", sprague_grundy).about("Every impartial game is equivalent to a Nim heap; the sizes combine by XOR. | Grundy(n) = mex of Grundy values reachable; subtraction game {1,3,4}. | Checked: XOR rule against brute-force win/lose of two heaps.").refs("Sprague, 1935; Grundy, 1939").related("minimax"),
        e("dpll", "DPLL", sat, "SAT", Bits, Shape::Params, "2^n", "n", dpll_e).param("vars", 12.0, 3.0, 18.0, "variables").param("ratio", 4.26, 1.0, 8.0, "clauses per variable").about("Decides whether a formula can be made true by guessing variables and propagating forced ones. | Unit propagation, branching, chronological backtracking. | Exponential worst case. Checked against all 2ⁿ assignments on random 3-SAT.").refs("Davis, Logemann & Loveland, CACM 5(7), 1962").related("cdcl,walksat"),
        e("cdcl", "CDCL", sat, "SAT", Bits, Shape::Params, "2^n", "learned clauses", cdcl_e).param("vars", 12.0, 3.0, 18.0, "variables").param("ratio", 4.26, 1.0, 8.0, "clauses per variable").about("The method of modern SAT solvers: learn a new clause from every conflict and jump back past irrelevant guesses. | 1-UIP learning by resolution along the trail, non-chronological backjumping, activity-ordered decisions (plain clause scan, no watched literals). | Checked against brute force.").refs("Marques-Silva & Sakallah, IEEE Trans. Computers 48(5), 1999; Moskewicz et al. (Chaff), DAC 2001").related("dpll"),
        e("walksat", "WalkSAT", sat, "SAT", Bits, Shape::Params, "flips", "n", walksat_e).param("vars", 12.0, 3.0, 18.0, "variables").about("Local search: pick an unsatisfied clause and flip one of its variables. | Random walk with probability ½, otherwise the flip that breaks fewest clauses. | Incomplete (cannot prove UNSAT). Checked: every answer satisfies the formula and satisfiable formulas are solved.").refs("Selman, Kautz & Cohen, AAAI 1994").related("dpll"),
        e("two-sat", "2-SAT (implication graph)", sat, "2-SAT", Graph, Shape::Params, "n + m", "n + m", two_sat).about("Two-literal clauses are solved in linear time with strongly connected components. | (a ∨ b) gives ¬a → b and ¬b → a; unsatisfiable iff x and ¬x share a component; assignment from topological order. | Θ(n + m). Checked against brute force.").refs("Aspvall, Plass & Tarjan, IPL 8(3), 1979").related("kosaraju,dpll"),
        e("n-queens", "N-queens (bitmask backtracking)", cs, "constraint satisfaction", Grid, Shape::Params, "n!", "n", nqueens).param("n", 10.0, 1.0, 11.0, "largest board").about("Places n queens so none attack each other, counting every way. | Row by row, free squares as a bitmask of columns and diagonals. | Checked against OEIS A000170.").refs("Bezzel, 1848; Wirth, Algorithms + Data Structures = Programs, 1976").related("dlx"),
        e("dlx", "Algorithm X (dancing links)", cs, "exact cover", Table, Shape::Params, "exponential", "nodes", dlx_e).about("Finds every way to pick rows that cover each column exactly once. | Circular doubly-linked lists; cover/uncover by relinking; choose the column with fewest rows. | Checked against brute force over subsets.").refs("Knuth, 'Dancing Links', 2000").related("n-queens,sudoku-backtracking"),
        e("sudoku-backtracking", "Sudoku (backtracking, MRV)", cs, "constraint satisfaction", Grid, Shape::Params, "exponential", "81", sudoku).about("Fills a Sudoku by always trying the cell with the fewest options first. | Candidate sets from row, column and box; depth-first search. | Checked: the grid is valid and keeps the givens.").refs("Norvig, 'Solving Every Sudoku Puzzle', 2006").related("dlx"),
        e("ac-3", "AC-3 (maintaining arc consistency)", cs, "constraint satisfaction", Graph, Shape::Graph, "e d^3", "e", ac3).about("Removes values that can't be part of any solution before and during search. | Graph 3-colouring as a CSP; revise arcs from a queue; backtracking with MRV and arc consistency after each choice. | O(ed³) per AC-3 pass. Checked against brute-force colouring.").refs("Mackworth, Artificial Intelligence 8, 1977").related("dsatur,greedy-colouring"),
        e("blocks-world-bfs", "Blocks world (breadth-first planning)", pl, "classical planning", Table, Shape::Params, "states", "states", blocks_bfs).about("Finds the shortest list of moves that turns one stack arrangement into another. | Forward state-space search over STRIPS-style move actions (uniform cost). | Optimal; checked against A*.").refs("Fikes & Nilsson, Artificial Intelligence 2, 1971").related("blocks-world-astar"),
        e("blocks-world-astar", "Blocks world (A* planning)", pl, "classical planning", Table, Shape::Params, "states", "states", blocks_astar).about("Plans with A*: blocks resting on the wrong support must move at least once. | Admissible heuristic; optimal plans. | Checked: same lengths as breadth-first, fewer states expanded.").refs("Hart, Nilsson & Raphael, 1968; Bonet & Geffner, AIJ 129, 2001").related("blocks-world-bfs,a-star"),
        e("eight-puzzle-astar", "8-puzzle (A*, Manhattan)", pl, "puzzle search", Grid, Shape::Params, "states", "states", puzzle_astar_e).about("Slides tiles into order in the fewest moves. | A* with the Manhattan-distance heuristic. | Optimal; checked against breadth-first search.").refs("Hart, Nilsson & Raphael, IEEE Trans. SSC 4(2), 1968").related("eight-puzzle-ida,a-star"),
        e("eight-puzzle-ida", "8-puzzle (IDA*)", pl, "puzzle search", Grid, Shape::Params, "states", "depth", puzzle_ida_e).about("A* without the big memory: depth-first searches with a rising cost bound. | Bound = smallest f that exceeded the last bound. | Linear memory; checked against breadth-first search.").refs("Korf, Artificial Intelligence 27, 1985").related("eight-puzzle-astar,iddfs"),
    ]
}
