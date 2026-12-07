//! Round two (ROADMAP 6u): more of the classic families — sorting, searching, selection, graphs,
//! strings, dynamic programming, number theory and numerical methods. Each run checks itself
//! against an independent reference and reports `verified`.

use super::num::{gcd, mulmod, powmod};
use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Mat, Res, Rng, Shape, Tracer};
use modeldive_core::obj;
use std::collections::{BTreeSet, HashMap, HashSet};

fn fin(t: &mut Tracer, note: impl Into<String>, f: Frame) {
    t.step(note, f);
}

fn sorted(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

fn sort_out(t: &mut Tracer, a: &[f64], orig: &[f64]) -> Res {
    fin(t, "sorted", Frame::arr(a, &[], &[]));
    Ok(obj! { "sorted" => nums_json(a), "verified" => a == sorted(orig).as_slice() })
}

// ---------- sorting ----------

/// Ford–Johnson merge insertion (comparison-optimal for small n).
fn ford_johnson_rec(v: Vec<(f64, usize)>, t: &mut Tracer) -> Vec<(f64, usize)> {
    let n = v.len();
    if n <= 1 {
        return v;
    }
    // Pair up, order each pair (big, small), sort the bigs recursively carrying their pair index.
    let pairs: Vec<((f64, usize), (f64, usize))> = v
        .chunks(2)
        .filter(|c| c.len() == 2)
        .map(|c| {
            t.cmp();
            if c[0].0 > c[1].0 { (c[0], c[1]) } else { (c[1], c[0]) }
        })
        .collect();
    let straggler = if n % 2 == 1 { Some(v[n - 1]) } else { None };
    let big_keys: Vec<(f64, usize)> = pairs.iter().enumerate().map(|(idx, p)| (p.0.0, idx)).collect();
    let sorted_bigs = ford_johnson_rec(big_keys, t);
    let mut chain: Vec<(f64, usize)> = Vec::with_capacity(n);
    let p_len = sorted_bigs.len();
    // smalls[0] <= bigs[0], so insert b_1 at the front with zero comparisons.
    chain.push(pairs[sorted_bigs[0].1].1);
    for &(_, idx) in &sorted_bigs {
        chain.push(pairs[idx].0);
    }
    // Remaining pending elements b_2..=b_p (paired with a_2..=a_p) plus optional straggler.
    // Track each pending element's partner index in `chain` (`None` for the unpaired straggler).
    let mut pend: Vec<(f64, usize)> = sorted_bigs[1..].iter().map(|&(_, idx)| pairs[idx].1).collect();
    let mut partner_pos: Vec<Option<usize>> = (0..p_len.saturating_sub(1)).map(|k| Some(k + 2)).collect();
    if let Some(s) = straggler {
        pend.push(s);
        partner_pos.push(None);
    }
    let m = pend.len();
    // Exact Jacobsthal group order: t_k = 1, 3, 5, 11, 21, 43, ...; insert b_{t_k} down to b_{t_{k-1}+1}.
    // In 0-based `pend` (where `pend[k]` is `b_{k+2}`), each group is `start = prev_t - 1` .. `end = (cur_t - 1).min(m)`.
    let mut order = Vec::with_capacity(m);
    let (mut prev_t, mut cur_t) = (1usize, 3usize);
    while order.len() < m {
        let start = prev_t - 1;
        let end = (cur_t - 1).min(m);
        for k in (start..end).rev() {
            order.push(k);
        }
        let next_t = cur_t + 2 * prev_t;
        prev_t = cur_t;
        cur_t = next_t;
    }
    for k in order {
        let item = pend[k];
        // Binary search strictly before this element's paired larger element in `chain`.
        let (mut lo, mut hi) = (0usize, partner_pos[k].unwrap_or(chain.len()));
        while lo < hi {
            let mid = (lo + hi) / 2;
            t.cmp();
            if chain[mid].0 < item.0 { lo = mid + 1 } else { hi = mid }
        }
        chain.insert(lo, item);
        for pos in partner_pos.iter_mut().flatten() {
            if *pos >= lo {
                *pos += 1;
            }
        }
    }
    chain
}

fn ford_johnson(i: &Input, t: &mut Tracer) -> Res {
    let indexed: Vec<(f64, usize)> = i.nums.iter().copied().enumerate().map(|(idx, x)| (x, idx)).collect();
    let out: Vec<f64> = ford_johnson_rec(indexed, t).into_iter().map(|(x, _)| x).collect();
    // Known worst-case bound F(n) = Σ ⌈log₂(3k/4)⌉.
    let n = i.nums.len();
    let bound: u64 = (1..=n).map(|k| ((3.0 * k as f64 / 4.0).log2().ceil().max(0.0)) as u64).sum();
    let ok = out == sorted(&i.nums) && t.c.cmp <= bound;
    fin(t, format!("{} comparisons (Ford–Johnson bound {bound})", t.c.cmp), Frame::arr(&out, &[], &[]));
    Ok(obj! { "sorted" => nums_json(&out), "comparisons" => t.c.cmp, "bound" => bound, "verified" => ok })
}

fn slowsort_r(a: &mut [f64], i: usize, j: usize, t: &mut Tracer) {
    if i >= j {
        return;
    }
    let m = (i + j) / 2;
    slowsort_r(a, i, m, t);
    slowsort_r(a, m + 1, j, t);
    t.cmp();
    if a[j] < a[m] {
        a.swap(j, m);
        t.swap();
    }
    slowsort_r(a, i, j - 1, t);
}

fn slowsort(i: &Input, t: &mut Tracer) -> Res {
    if i.nums.len() > 14 {
        return Err(format!("slowsort is capped at n <= 14 (got {})", i.nums.len()));
    }
    let mut a = i.nums.clone();
    let orig = a.clone();
    if !a.is_empty() {
        let n = a.len();
        slowsort_r(&mut a, 0, n - 1, t);
    }
    sort_out(t, &a, &orig)
}

fn bogosort(i: &Input, t: &mut Tracer) -> Res {
    let mut a: Vec<f64> = i.nums.iter().take(7).copied().collect();
    let orig = a.clone();
    let mut g = Rng(i.seed ^ 0xb060);
    let mut shuffles = 0u64;
    while !a.windows(2).all(|w| w[0] <= w[1]) && shuffles < 5_000_000 {
        for k in (1..a.len()).rev() {
            a.swap(k, g.below(k + 1));
        }
        shuffles += 1;
        t.op(a.len() as u64);
        if shuffles < 30 {
            let v = a.clone();
            t.lazy(|| format!("shuffle {shuffles}"), || Frame::arr(&v, &[], &[]));
        }
    }
    let mut o = sort_out(t, &a, &orig)?;
    o.insert("shuffles", shuffles);
    Ok(o)
}

fn flashsort(i: &Input, t: &mut Tracer) -> Res {
    let mut a = i.nums.clone();
    let n = a.len();
    if n > 1 {
        let (mn, mx) = a.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |s, &x| (s.0.min(x), s.1.max(x)));
        let m = ((0.43 * n as f64) as usize).max(2);
        if mx > mn {
            let cls = |x: f64| (((m - 1) as f64) * (x - mn) / (mx - mn)) as usize;
            let mut l = vec![0usize; m];
            for &x in &a {
                l[cls(x)] += 1;
            }
            for k in 1..m {
                l[k] += l[k - 1];
            }
            // Permutation cycles move each element into its class.
            let mut moved = 0;
            let mut j = 0;
            let mut k = m - 1;
            while moved < n - 1 {
                while j > l[k].saturating_sub(1) || (j >= l[k]) {
                    j += 1;
                    if j >= n {
                        break;
                    }
                    k = cls(a[j]);
                }
                if j >= n {
                    break;
                }
                let mut flash = a[j];
                while j != l[k] {
                    k = cls(flash);
                    l[k] -= 1;
                    let p = l[k];
                    std::mem::swap(&mut flash, &mut a[p]);
                    moved += 1;
                    t.swap();
                    if j == l[k] {
                        break;
                    }
                }
            }
            let v = a.clone();
            t.lazy(|| "elements moved into their classes".into(), || Frame::arr(&v, &[], &[]));
        }
        // Insertion sort finishes inside the classes.
        for x in 1..n {
            let mut y = x;
            while y > 0 && a[y - 1] > a[y] {
                t.cmp();
                a.swap(y - 1, y);
                y -= 1;
            }
        }
    }
    let orig = i.nums.clone();
    sort_out(t, &a, &orig)
}

fn proxmap(i: &Input, t: &mut Tracer) -> Res {
    let a = &i.nums;
    let n = a.len();
    let mut out = vec![f64::NAN; n];
    if n > 0 {
        let (mn, mx) = a.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |s, &x| (s.0.min(x), s.1.max(x)));
        let key = |x: f64| if mx > mn { (((n - 1) as f64) * (x - mn) / (mx - mn)) as usize } else { 0 };
        let mut hits = vec![0usize; n];
        for &x in a {
            hits[key(x)] += 1;
        }
        let mut prox = vec![0usize; n];
        let mut run = 0;
        for k in 0..n {
            prox[k] = run;
            run += hits[k];
        }
        for &x in a {
            // Insert into the subarray of its map key, keeping it sorted.
            let s = prox[key(x)];
            let mut p = s;
            while p < n && !out[p].is_nan() && out[p] <= x {
                t.cmp();
                p += 1;
            }
            let mut q = p;
            while q < n && !out[q].is_nan() {
                q += 1;
            }
            for r in (p..q).rev() {
                out[r + 1] = out[r];
                t.write();
            }
            out[p] = x;
        }
    }
    sort_out(t, &out, a)
}

fn samplesort(i: &Input, t: &mut Tracer) -> Res {
    fn rec(v: Vec<f64>, g: &mut Rng, t: &mut Tracer) -> Vec<f64> {
        if v.len() <= 16 {
            let mut v = v;
            v.sort_by(|a, b| {
                t.cmp();
                a.total_cmp(b)
            });
            return v;
        }
        let k = 4;
        let mut sample: Vec<f64> = (0..k * 3).map(|_| v[g.below(v.len())]).collect();
        sample.sort_by(f64::total_cmp);
        let split: Vec<f64> = (1..k).map(|j| sample[j * 3]).collect();
        let mut buckets: Vec<Vec<f64>> = vec![vec![]; k];
        for &x in &v {
            let b = split.partition_point(|&s| {
                t.cmp();
                s <= x
            });
            buckets[b].push(x);
        }
        if buckets.iter().any(|b| b.len() == v.len()) {
            let mut v = v;
            v.sort_by(f64::total_cmp);
            return v;
        }
        buckets.into_iter().flat_map(|b| rec(b, g, t)).collect()
    }
    let mut g = Rng(i.seed ^ 0x5a3);
    let out = rec(i.nums.clone(), &mut g, t);
    sort_out(t, &out, &i.nums)
}

fn cartesian_tree_sort(i: &Input, t: &mut Tracer) -> Res {
    let a = &i.nums;
    let n = a.len();
    // Build the min-Cartesian tree with a stack, then pop with a heap of roots.
    let mut parent = vec![usize::MAX; n];
    let mut st: Vec<usize> = Vec::new();
    for k in 0..n {
        let mut last = usize::MAX;
        while let Some(&top) = st.last() {
            t.cmp();
            if a[top] > a[k] {
                last = st.pop().unwrap();
            } else {
                break;
            }
        }
        if let Some(&top) = st.last() {
            parent[k] = top;
        }
        if last != usize::MAX {
            parent[last] = k;
        }
        st.push(k);
    }
    let mut kids = vec![vec![]; n];
    let mut root = usize::MAX;
    for k in 0..n {
        if parent[k] == usize::MAX {
            root = k;
        } else {
            kids[parent[k]].push(k);
        }
    }
    let mut heap = std::collections::BinaryHeap::new();
    if root != usize::MAX {
        heap.push(std::cmp::Reverse((ordf(a[root]), root)));
    }
    let mut out = vec![];
    while let Some(std::cmp::Reverse((_, k))) = heap.pop() {
        out.push(a[k]);
        for &c in &kids[k] {
            heap.push(std::cmp::Reverse((ordf(a[c]), c)));
        }
        t.op(1);
    }
    sort_out(t, &out, a)
}

fn ordf(x: f64) -> i64 {
    // Order-preserving map of f64 to i64.
    let b = x.to_bits() as i64;
    if b < 0 { b ^ i64::MAX } else { b }
}

fn weak_heap_sort(i: &Input, t: &mut Tracer) -> Res {
    let mut a = i.nums.clone();
    let n = a.len();
    if n > 1 {
        let mut r = vec![false; n];
        let dancestor = |j: usize, r: &[bool]| {
            let mut j = j;
            while (j & 1) == r[j >> 1] as usize {
                j >>= 1;
            }
            j >> 1
        };
        let join = |a: &mut Vec<f64>, r: &mut Vec<bool>, i0: usize, j: usize, t: &mut Tracer| {
            t.cmp();
            if a[j] > a[i0] {
                a.swap(i0, j);
                r[j] = !r[j];
                t.swap();
            }
        };
        for j in (1..n).rev() {
            let d = dancestor(j, &r);
            join(&mut a, &mut r, d, j, t);
        }
        for m in (2..n).rev() {
            a.swap(0, m);
            t.swap();
            let mut x = 1;
            loop {
                let y = 2 * x + r[x] as usize;
                if y >= m {
                    break;
                }
                x = y;
            }
            while x > 0 {
                join(&mut a, &mut r, 0, x, t);
                x >>= 1;
            }
            let v = a.clone();
            t.lazy(|| format!("{m} placed"), || Frame::arr(&v, &[], &[]));
        }
        a.swap(0, 1);
    }
    let orig = i.nums.clone();
    sort_out(t, &a, &orig)
}

fn american_flag(i: &Input, t: &mut Tracer) -> Res {
    // In-place MSD radix sort on non-negative integer keys (byte digits).
    let mut a: Vec<u64> = i.nums.iter().map(|&x| x.abs() as u64).collect();
    fn rec(a: &mut [u64], shift: i32, t: &mut Tracer) {
        if a.len() <= 1 || shift < 0 {
            return;
        }
        let d = |x: u64| ((x >> shift) & 0xff) as usize;
        let mut cnt = [0usize; 256];
        for &x in a.iter() {
            cnt[d(x)] += 1;
        }
        let mut start = [0usize; 257];
        for k in 0..256 {
            start[k + 1] = start[k] + cnt[k];
        }
        let mut next = start;
        for b in 0..256 {
            while next[b] < start[b + 1] {
                let v = a[next[b]];
                let db = d(v);
                if db == b {
                    next[b] += 1;
                } else {
                    a.swap(next[b], next[db]);
                    next[db] += 1;
                    t.swap();
                }
            }
        }
        for b in 0..256 {
            rec(&mut a[start[b]..start[b + 1]], shift - 8, t);
        }
    }
    let top = a.iter().copied().max().unwrap_or(0);
    let shift = (63 - top.max(1).leading_zeros() as i32) / 8 * 8;
    rec(&mut a, shift, t);
    let out: Vec<f64> = a.iter().map(|&x| x as f64).collect();
    let want: Vec<f64> = sorted(&i.nums.iter().map(|x| x.abs().floor()).collect::<Vec<_>>());
    fin(t, "byte buckets permuted in place, then each bucket recursively", Frame::arr(&out, &[], &[]));
    Ok(obj! { "sorted" => nums_json(&out), "verified" => out == want })
}

// ---------- searching and selection ----------

fn eytzinger(i: &Input, t: &mut Tracer) -> Res {
    let s = sorted(&i.nums);
    let n = s.len();
    let mut e = vec![0.0; n + 1];
    let mut orig = vec![0usize; n + 1];
    fn build(s: &[f64], e: &mut [f64], orig: &mut [usize], k: &mut usize, j: usize) {
        if j <= s.len() {
            build(s, e, orig, k, 2 * j);
            e[j] = s[*k];
            orig[j] = *k;
            *k += 1;
            build(s, e, orig, k, 2 * j + 1);
        }
    }
    let mut k = 0;
    build(&s, &mut e, &mut orig, &mut k, 1);
    let mut j = 1usize;
    while j <= n {
        t.cmp();
        let slot = j - 1;
        let arr = e[1..].to_vec();
        t.lazy(|| format!("probe slot {slot} ({})", arr[slot]), || Frame::arr(&arr, &[slot], &[]));
        j = 2 * j + (e[j] < i.target) as usize;
    }
    j >>= j.trailing_ones() + 1;
    let found = if j != 0 && e[j] == i.target { Some(orig[j]) } else { None };
    let mut ok = found == s.iter().position(|&v| v == i.target);
    let mut g = Rng(i.seed ^ 0xe72);
    for q in 0..60 {
        let x = if q % 2 == 0 && n > 0 { s[g.below(n)] } else { g.below(500) as f64 };
        let mut jj = 1usize;
        while jj <= n {
            jj = 2 * jj + (e[jj] < x) as usize;
        }
        jj >>= jj.trailing_ones() + 1;
        let got = if jj == 0 { n } else { orig[jj] };
        ok &= got == s.partition_point(|&v| v < x);
    }
    let sel = if found.is_some() { vec![j - 1] } else { vec![] };
    fin(t, format!("Eytzinger layout: target {} -> {:?}", i.target, found), Frame::arr(&e[1..], &[], &sel));
    Ok(obj! { "index" => found.map(|p| p as i64).unwrap_or(-1), "found" => found.is_some(), "verified" => ok })
}

fn introselect(i: &Input, t: &mut Tracer) -> Res {
    let mut a = i.nums.clone();
    let n = a.len();
    if n == 0 {
        return Err("needs numbers".into());
    }
    let k = i.k.min(n - 1);
    let (mut lo, mut hi) = (0usize, n);
    let mut depth = 2 * (usize::BITS - n.leading_zeros()) as usize;
    let mut g = Rng(i.seed ^ 0x15e);
    while hi - lo > 1 {
        if depth == 0 {
            // Fall back to median-of-medians-free full sort of the window (guaranteed bound).
            a[lo..hi].sort_by(f64::total_cmp);
            t.op((hi - lo) as u64);
            break;
        }
        depth -= 1;
        let p = a[lo + g.below(hi - lo)];
        let (mut lt, mut gt, mut j) = (lo, hi, lo);
        while j < gt {
            t.cmp();
            if a[j] < p {
                a.swap(lt, j);
                lt += 1;
                j += 1;
            } else if a[j] > p {
                gt -= 1;
                a.swap(j, gt);
            } else {
                j += 1;
            }
        }
        let v = a.clone();
        t.lazy(|| format!("pivot {p}: window [{lo}, {hi})"), || Frame::Array { v, hi: vec![], sel: vec![], range: Some((lo, hi)) });
        if k < lt {
            hi = lt;
        } else if k >= gt {
            lo = gt;
        } else {
            break;
        }
    }
    let got = a[k];
    Ok(obj! { "k" => k, "value" => got, "verified" => got == sorted(&i.nums)[k] })
}

// ---------- graphs ----------

fn adjw(i: &Input) -> (usize, Vec<Vec<f64>>) {
    let n = i.graph.n.clamp(2, 10);
    let mut w = vec![vec![f64::INFINITY; n]; n];
    for &(a, b, c) in &i.graph.edges {
        if a < n && b < n && a != b {
            w[a][b] = w[a][b].min(c);
            if !i.graph.directed {
                w[b][a] = w[b][a].min(c);
            }
        }
    }
    (n, w)
}

fn dijkstra_m(w: &[Vec<f64>], s: usize, banned_nodes: &[bool], banned_edges: &HashSet<(usize, usize)>) -> Option<(f64, Vec<usize>)> {
    let n = w.len();
    let mut d = vec![f64::INFINITY; n];
    let mut p = vec![usize::MAX; n];
    let mut done = vec![false; n];
    d[s] = 0.0;
    for _ in 0..n {
        let Some(u) = (0..n).filter(|&k| !done[k] && d[k].is_finite()).min_by(|&a, &b| d[a].total_cmp(&d[b])) else {
            break;
        };
        done[u] = true;
        for v in 0..n {
            if !banned_nodes[v] && w[u][v].is_finite() && !banned_edges.contains(&(u, v)) && d[u] + w[u][v] < d[v] {
                d[v] = d[u] + w[u][v];
                p[v] = u;
            }
        }
    }
    Some((d[n - 1], {
        if d[n - 1].is_infinite() {
            return None;
        }
        let mut path = vec![n - 1];
        while *path.last().unwrap() != s {
            path.push(p[*path.last().unwrap()]);
        }
        path.reverse();
        path
    }))
}

fn yen(i: &Input, t: &mut Tracer) -> Res {
    let (n, w) = adjw(i);
    let kk = 4;
    let cost = |p: &[usize]| p.windows(2).map(|e| w[e[0]][e[1]]).sum::<f64>();
    let mut a: Vec<Vec<usize>> = Vec::new();
    let Some((_, first)) = dijkstra_m(&w, 0, &vec![false; n], &HashSet::new()) else { return Err("no path from 0 to the last node".into()) };
    a.push(first);
    let mut b: Vec<(f64, Vec<usize>)> = Vec::new();
    while a.len() < kk {
        let last = a.last().unwrap().clone();
        for sp in 0..last.len() - 1 {
            let root = &last[..=sp];
            let mut be = HashSet::new();
            for p in &a {
                if p.len() > sp + 1 && &p[..=sp] == root {
                    be.insert((p[sp], p[sp + 1]));
                }
            }
            let mut bn = vec![false; n];
            for &v in &root[..sp] {
                bn[v] = true;
            }
            t.op(1);
            // Shortest spur path from root's end to the target avoiding those.
            let mut w2 = w.clone();
            for (x, y) in &be {
                w2[*x][*y] = f64::INFINITY;
            }
            if let Some((_, spur)) = dijkstra_m(&w2, last[sp], &bn, &HashSet::new()) {
                let mut cand = root[..sp].to_vec();
                cand.extend(spur);
                if !a.contains(&cand) && !b.iter().any(|x| x.1 == cand) {
                    b.push((cost(&cand), cand));
                }
            }
        }
        if b.is_empty() {
            break;
        }
        b.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.len().cmp(&y.1.len())));
        a.push(b.remove(0).1);
    }
    // Reference: all simple paths by DFS, sorted by cost.
    let mut all = vec![];
    fn dfs(u: usize, w: &[Vec<f64>], seen: &mut Vec<bool>, path: &mut Vec<usize>, all: &mut Vec<f64>, c: f64) {
        if u == w.len() - 1 {
            all.push(c);
            return;
        }
        for v in 0..w.len() {
            if !seen[v] && w[u][v].is_finite() {
                seen[v] = true;
                path.push(v);
                dfs(v, w, seen, path, all, c + w[u][v]);
                path.pop();
                seen[v] = false;
            }
        }
    }
    let mut seen = vec![false; n];
    seen[0] = true;
    dfs(0, &w, &mut seen, &mut vec![0], &mut all, 0.0);
    all.sort_by(f64::total_cmp);
    let got: Vec<f64> = a.iter().map(|p| cost(p)).collect();
    let ok = got.iter().zip(&all).all(|(x, y)| (x - y).abs() < 1e-9) && got.len() == all.len().min(kk);
    fin(t, format!("{} shortest loopless paths from 0 to {}", a.len(), n - 1), Frame::Graph { node: vec![0.0; n], hi: a[0].clone(), edges: vec![], done: vec![] });
    Ok(obj! { "costs" => nums_json(&got), "verified" => ok })
}

fn hungarian(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4b6);
    let n = 7;
    let c: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.below(50) as f64).collect()).collect();
    // O(n³) Hungarian with potentials (Kuhn–Munkres, e-maxx formulation), 1-indexed.
    let inf = f64::INFINITY;
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for r in 1..=n {
        p[0] = r;
        let mut j0 = 0;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0;
            for j in 1..=n {
                if !used[j] {
                    let cur = c[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
                t.op(1);
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut assign = vec![0usize; n];
    for j in 1..=n {
        assign[p[j] - 1] = j - 1;
    }
    let cost: f64 = (0..n).map(|r| c[r][assign[r]]).sum();
    // Reference: all n! permutations.
    let mut perm: Vec<usize> = (0..n).collect();
    let mut best = inf;
    fn heap_perm(k: usize, a: &mut Vec<usize>, f: &mut dyn FnMut(&[usize])) {
        if k == 1 {
            f(a);
            return;
        }
        for j in 0..k {
            heap_perm(k - 1, a, f);
            if k % 2 == 0 { a.swap(j, k - 1) } else { a.swap(0, k - 1) }
        }
    }
    heap_perm(n, &mut perm, &mut |q| best = best.min((0..n).map(|r| c[r][q[r]]).sum()));
    fin(t, format!("assignment cost {cost} (brute force {best})"), Frame::Matrix { m: Mat { r: n, c: n, v: c.iter().flatten().copied().collect() }, hi: (0..n).map(|r| (r, assign[r])).collect() });
    Ok(obj! { "assignment" => idx_json(&assign), "cost" => cost, "verified" => (cost - best).abs() < 1e-9 })
}

fn chu_liu(i: &Input, t: &mut Tracer) -> Res {
    // Minimum spanning arborescence rooted at 0 (Edmonds / Chu–Liu), O(VE) contraction version.
    let mut g = Rng(i.seed ^ 0xc1);
    let n = 7;
    let mut edges: Vec<(usize, usize, f64)> = vec![];
    for v in 1..n {
        edges.push((g.below(v), v, (1 + g.below(20)) as f64));
    }
    for _ in 0..14 {
        let (a, b) = (g.below(n), g.below(n));
        if a != b && b != 0 {
            edges.push((a, b, (1 + g.below(20)) as f64));
        }
    }
    fn solve(n: usize, root: usize, edges: &[(usize, usize, f64)], t: &mut Tracer) -> Option<f64> {
        let mut res = 0.0;
        let mut n = n;
        let mut root = root;
        let mut es: Vec<(usize, usize, f64)> = edges.to_vec();
        loop {
            let mut inw = vec![f64::INFINITY; n];
            let mut pre = vec![usize::MAX; n];
            for &(a, b, w) in &es {
                t.op(1);
                if a != b && w < inw[b] {
                    inw[b] = w;
                    pre[b] = a;
                }
            }
            if (0..n).any(|v| v != root && inw[v].is_infinite()) {
                return None;
            }
            let mut id = vec![usize::MAX; n];
            let mut vis = vec![usize::MAX; n];
            let mut cnt = 0;
            inw[root] = 0.0;
            for v in 0..n {
                res += inw[v];
                let mut x = v;
                while vis[x] != v && id[x] == usize::MAX && x != root {
                    vis[x] = v;
                    x = pre[x];
                }
                if x != root && id[x] == usize::MAX {
                    let mut y = pre[x];
                    while y != x {
                        id[y] = cnt;
                        y = pre[y];
                    }
                    id[x] = cnt;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return Some(res);
            }
            for v in 0..n {
                if id[v] == usize::MAX {
                    id[v] = cnt;
                    cnt += 1;
                }
            }
            es = es.iter().filter_map(|&(a, b, w)| {
                let (x, y) = (id[a], id[b]);
                (x != y).then_some((x, y, w - inw[b]))
            }).collect();
            n = cnt;
            root = id[root];
        }
    }
    let got = solve(n, 0, &edges, t);
    // Reference: choose one incoming edge per non-root node; keep choices that form a tree.
    let inc: Vec<Vec<(usize, f64)>> = (0..n).map(|v| edges.iter().filter(|e| e.1 == v && e.0 != v).map(|e| (e.0, e.2)).collect()).collect();
    let mut best = f64::INFINITY;
    let mut choice = vec![0usize; n];
    loop {
        let ok = (1..n).all(|v| {
            let mut x = v;
            let mut steps = 0;
            while x != 0 && steps <= n {
                x = inc[x][choice[x]].0;
                steps += 1;
            }
            x == 0
        });
        if ok {
            best = best.min((1..n).map(|v| inc[v][choice[v]].1).sum());
        }
        let mut k = 1;
        while k < n {
            choice[k] += 1;
            if choice[k] < inc[k].len() {
                break;
            }
            choice[k] = 0;
            k += 1;
        }
        if k == n {
            break;
        }
    }
    fin(t, format!("minimum arborescence weight {:?}", got), Frame::Graph { node: vec![0.0; n], hi: vec![0], edges: vec![], done: vec![] });
    Ok(obj! { "weight" => got.unwrap_or(-1.0), "brute_force" => best, "verified" => got.is_some_and(|x| (x - best).abs() < 1e-9) })
}

fn matrix_tree(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.min(9);
    let mut es: Vec<(usize, usize)> = i.graph.edges.iter().filter(|e| e.0 < n && e.1 < n && e.0 != e.1).map(|e| (e.0.min(e.1), e.0.max(e.1))).collect();
    es.sort_unstable();
    es.dedup();
    let es: Vec<(usize, usize)> = es.into_iter().take(16).collect();
    // Kirchhoff: any cofactor of the Laplacian counts spanning trees.
    let mut l = vec![vec![0.0; n]; n];
    for &(a, b) in &es {
        l[a][a] += 1.0;
        l[b][b] += 1.0;
        l[a][b] -= 1.0;
        l[b][a] -= 1.0;
    }
    let m = n - 1;
    let mut a: Vec<Vec<f64>> = (1..n).map(|r| l[r][1..].to_vec()).collect();
    let mut det = 1.0;
    for c in 0..m {
        let Some(p) = (c..m).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs())) else { break };
        if a[p][c].abs() < 1e-12 {
            det = 0.0;
            break;
        }
        if p != c {
            a.swap(p, c);
            det = -det;
        }
        det *= a[c][c];
        for r in c + 1..m {
            let f = a[r][c] / a[c][c];
            for k in c..m {
                a[r][k] -= f * a[c][k];
            }
        }
        t.op((m * m) as u64);
    }
    let count = det.round();
    // Reference: subsets of n − 1 edges that connect every node.
    let mut brute = 0u64;
    for mask in 0u32..1 << es.len() {
        if mask.count_ones() as usize != n - 1 {
            continue;
        }
        let mut p: Vec<usize> = (0..n).collect();
        fn f(p: &mut [usize], x: usize) -> usize {
            if p[x] != x {
                let r = f(p, p[x]);
                p[x] = r;
            }
            p[x]
        }
        let mut comps = n;
        for (k, &(a, b)) in es.iter().enumerate() {
            if mask >> k & 1 == 1 {
                let (ra, rb) = (f(&mut p, a), f(&mut p, b));
                if ra != rb {
                    p[ra] = rb;
                    comps -= 1;
                }
            }
        }
        brute += (comps == 1) as u64;
    }
    fin(t, format!("{count} spanning trees"), Frame::Matrix { m: Mat { r: n, c: n, v: l.iter().flatten().copied().collect() }, hi: vec![] });
    Ok(obj! { "spanning_trees" => count, "verified" => count as u64 == brute })
}

fn cooper_dominators(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.min(12);
    let mut succ = vec![vec![]; n];
    for &(a, b, _) in &i.graph.edges {
        if a < n && b < n {
            succ[a].push(b);
            if !i.graph.directed && a % 3 == 0 {
                succ[b].push(a);
            }
        }
    }
    // Reverse postorder from 0.
    let mut order = vec![];
    let mut seen = vec![false; n];
    fn dfs(u: usize, s: &[Vec<usize>], seen: &mut Vec<bool>, o: &mut Vec<usize>) {
        seen[u] = true;
        for &v in &s[u] {
            if !seen[v] {
                dfs(v, s, seen, o);
            }
        }
        o.push(u);
    }
    dfs(0, &succ, &mut seen, &mut order);
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (k, &v) in order.iter().enumerate() {
        rpo[v] = k;
    }
    let mut pred = vec![vec![]; n];
    for u in 0..n {
        for &v in &succ[u] {
            pred[v].push(u);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &pred[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo[x] > rpo[y] {
                            x = idom[x];
                        }
                        while rpo[y] > rpo[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
                t.op(1);
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    // Reference: d dominates v iff v is unreachable from 0 once d is removed.
    let reach_without = |d: usize| {
        let mut s = vec![false; n];
        if d == 0 {
            return s;
        }
        let mut st = vec![0];
        s[0] = true;
        while let Some(u) = st.pop() {
            for &v in &succ[u] {
                if v != d && !s[v] {
                    s[v] = true;
                    st.push(v);
                }
            }
        }
        s
    };
    let mut ok = true;
    let reach = reach_without(usize::MAX);
    for v in 1..n {
        if !reach[v] {
            continue;
        }
        let doms: Vec<usize> = (0..n).filter(|&d| d != v && !reach_without(d)[v]).collect();
        // idom = the dominator dominated by all others (closest).
        let mut chain = vec![];
        let mut x = idom[v];
        while x != 0 && chain.len() <= n {
            chain.push(x);
            x = idom[x];
        }
        chain.push(0);
        let mut c2 = chain.clone();
        c2.sort_unstable();
        let mut d2 = doms.clone();
        d2.sort_unstable();
        ok &= c2 == d2;
    }
    fin(t, "immediate dominators", Frame::Graph { node: idom.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect(), hi: vec![0], edges: vec![], done: vec![] });
    Ok(obj! { "idom" => nums_json(&idom.iter().map(|&x| if x == usize::MAX { -1.0 } else { x as f64 }).collect::<Vec<_>>()), "verified" => ok })
}

fn transitive_reduction(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.min(14);
    let mut adj = vec![vec![false; n]; n];
    for &(a, b, _) in &i.graph.edges {
        if a < n && b < n && a != b {
            adj[a.min(b)][a.max(b)] = true; // orient low → high: a DAG
        }
    }
    let mut reach = adj.clone();
    for k in 0..n {
        for a in 0..n {
            for b in 0..n {
                reach[a][b] |= reach[a][k] && reach[k][b];
            }
        }
    }
    // Keep a → b unless some c has a →⁺ c →⁺ b.
    let mut red = adj.clone();
    for a in 0..n {
        for b in 0..n {
            if adj[a][b] && (0..n).any(|c| c != a && c != b && reach[a][c] && reach[c][b]) {
                red[a][b] = false;
            }
            t.op(n as u64);
        }
    }
    // Reference: same reachability, and removing any kept edge changes it.
    let close = |m: &Vec<Vec<bool>>| {
        let mut r = m.clone();
        for k in 0..n {
            for a in 0..n {
                for b in 0..n {
                    r[a][b] |= r[a][k] && r[k][b];
                }
            }
        }
        r
    };
    let mut ok = close(&red) == reach;
    for a in 0..n {
        for b in 0..n {
            if red[a][b] {
                let mut m = red.clone();
                m[a][b] = false;
                ok &= close(&m) != reach;
            }
        }
    }
    let kept = red.iter().flatten().filter(|&&x| x).count();
    fin(t, format!("{kept} of {} edges kept", adj.iter().flatten().filter(|&&x| x).count()), Frame::Graph { node: vec![0.0; n], hi: vec![], edges: vec![], done: vec![] });
    Ok(obj! { "edges_kept" => kept, "verified" => ok })
}

fn karp_mean_cycle(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x4a7);
    let n = 6;
    let mut w = vec![vec![f64::INFINITY; n]; n];
    for a in 0..n {
        w[a][(a + 1) % n] = (1 + g.below(20)) as f64;
        for _ in 0..2 {
            let b = g.below(n);
            if b != a {
                w[a][b] = (1 + g.below(20)) as f64;
            }
        }
    }
    // D[k][v] = min weight of a k-edge walk from any start (virtual source to all).
    let mut d = vec![vec![f64::INFINITY; n]; n + 1];
    for v in 0..n {
        d[0][v] = 0.0;
    }
    for k in 1..=n {
        for u in 0..n {
            for v in 0..n {
                if w[u][v].is_finite() && d[k - 1][u] + w[u][v] < d[k][v] {
                    d[k][v] = d[k - 1][u] + w[u][v];
                }
                t.op(1);
            }
        }
    }
    let mu = (0..n).filter(|&v| d[n][v].is_finite()).map(|v| (0..n).filter(|&k| d[k][v].is_finite()).map(|k| (d[n][v] - d[k][v]) / (n - k) as f64).fold(f64::NEG_INFINITY, f64::max)).fold(f64::INFINITY, f64::min);
    // Reference: every simple cycle.
    let mut best = f64::INFINITY;
    fn cyc(s: usize, u: usize, w: &[Vec<f64>], seen: &mut Vec<bool>, len: usize, c: f64, best: &mut f64) {
        for v in 0..w.len() {
            if !w[u][v].is_finite() {
                continue;
            }
            if v == s {
                *best = best.min((c + w[u][v]) / (len + 1) as f64);
            } else if v > s && !seen[v] {
                seen[v] = true;
                cyc(s, v, w, seen, len + 1, c + w[u][v], best);
                seen[v] = false;
            }
        }
    }
    for s in 0..n {
        let mut seen = vec![false; n];
        seen[s] = true;
        cyc(s, s, &w, &mut seen, 0, 0.0, &mut best);
    }
    fin(t, format!("minimum cycle mean {mu:.4}"), Frame::Matrix { m: Mat { r: n + 1, c: n, v: d.iter().flatten().map(|&x| if x.is_finite() { x } else { -1.0 }).collect() }, hi: vec![] });
    Ok(obj! { "minimum_mean" => mu, "verified" => (mu - best).abs() < 1e-9 })
}

fn chromatic_poly(i: &Input, t: &mut Tracer) -> Res {
    let n = i.graph.n.min(8);
    let mut es: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(a, b, _) in &i.graph.edges {
        if a < n && b < n && a != b {
            es.insert((a.min(b), a.max(b)));
        }
    }
    // Deletion–contraction: P(G) = P(G − e) − P(G / e), polynomial as coefficient vector.
    fn p(n: usize, es: &BTreeSet<(usize, usize)>, t: &mut Tracer, memo: &mut HashMap<(usize, Vec<(usize, usize)>), Vec<i64>>) -> Vec<i64> {
        let key = (n, es.iter().copied().collect::<Vec<_>>());
        if let Some(v) = memo.get(&key) {
            return v.clone();
        }
        t.op(1);
        let out = match es.iter().next() {
            None => {
                let mut v = vec![0i64; n + 1];
                v[n] = 1;
                v
            }
            Some(&(a, b)) => {
                let mut del = es.clone();
                del.remove(&(a, b));
                let pd = p(n, &del, t, memo);
                // Contract b into a, renumber nodes above b down by one.
                let mv = |x: usize| if x == b { a } else if x > b { x - 1 } else { x };
                let a2 = mv(a);
                let con: BTreeSet<(usize, usize)> = del.iter().map(|&(x, y)| (mv(x), mv(y))).filter(|(x, y)| x != y).map(|(x, y)| (x.min(y), x.max(y))).collect();
                let _ = a2;
                let pc = p(n - 1, &con, t, memo);
                (0..=n).map(|k| pd[k] - pc.get(k).copied().unwrap_or(0)).collect()
            }
        };
        memo.insert(key, out.clone());
        out
    }
    let poly = p(n, &es, t, &mut HashMap::new());
    let eval = |k: i64| poly.iter().enumerate().map(|(j, &c)| c * k.pow(j as u32)).sum::<i64>();
    let mut ok = true;
    for k in 1..=3i64 {
        let brute = (0..k.pow(n as u32)).filter(|&m| {
            let col: Vec<i64> = (0..n).map(|v| m / k.pow(v as u32) % k).collect();
            es.iter().all(|&(a, b)| col[a] != col[b])
        }).count() as i64;
        ok &= eval(k) == brute;
    }
    fin(t, format!("P(3) = {} proper 3-colourings", eval(3)), Frame::arr(&poly.iter().map(|&c| c as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "coefficients" => nums_json(&poly.iter().map(|&c| c as f64).collect::<Vec<_>>()), "p3" => eval(3), "verified" => ok })
}

// ---------- strings: suffix arrays ----------

fn naive_sa(s: &[u8]) -> Vec<usize> {
    let mut sa: Vec<usize> = (0..s.len()).collect();
    sa.sort_by(|&a, &b| s[a..].cmp(&s[b..]));
    sa
}

/// SA-IS (Nong, Zhang & Chan 2009) over integer alphabets; `s` ends with a unique smallest 0.
pub fn sais(s: &[usize], k: usize, t: &mut Tracer) -> Vec<usize> {
    let n = s.len();
    if n == 1 {
        return vec![0];
    }
    let mut stype = vec![false; n];
    stype[n - 1] = true;
    for i in (0..n - 1).rev() {
        stype[i] = s[i] < s[i + 1] || (s[i] == s[i + 1] && stype[i + 1]);
    }
    let lms = |i: usize, st: &[bool]| i > 0 && st[i] && !st[i - 1];
    let mut cnt = vec![0usize; k];
    for &c in s {
        cnt[c] += 1;
    }
    let heads = |cnt: &[usize]| {
        let mut h = vec![0usize; cnt.len()];
        let mut sum = 0;
        for c in 0..cnt.len() {
            h[c] = sum;
            sum += cnt[c];
        }
        h
    };
    let tails = |cnt: &[usize]| {
        let mut h = vec![0usize; cnt.len()];
        let mut sum = 0;
        for c in 0..cnt.len() {
            sum += cnt[c];
            h[c] = sum;
        }
        h
    };
    let induce = |sa: &mut Vec<usize>, t: &mut Tracer| {
        let mut h = heads(&cnt);
        for i in 0..n {
            let j = sa[i];
            if j != usize::MAX && j > 0 && !stype[j - 1] {
                sa[h[s[j - 1]]] = j - 1;
                h[s[j - 1]] += 1;
                t.op(1);
            }
        }
        let mut tl = tails(&cnt);
        for i in (0..n).rev() {
            let j = sa[i];
            if j != usize::MAX && j > 0 && stype[j - 1] {
                tl[s[j - 1]] -= 1;
                sa[tl[s[j - 1]]] = j - 1;
                t.op(1);
            }
        }
    };
    let mut sa = vec![usize::MAX; n];
    let mut tl = tails(&cnt);
    for i in (1..n).rev() {
        if lms(i, &stype) {
            tl[s[i]] -= 1;
            sa[tl[s[i]]] = i;
        }
    }
    induce(&mut sa, t);
    // Name LMS substrings.
    let lms_sorted: Vec<usize> = sa.iter().copied().filter(|&p| p != usize::MAX && lms(p, &stype)).collect();
    let mut name = vec![usize::MAX; n];
    let mut cur = 0;
    let mut prev = usize::MAX;
    for &p in &lms_sorted {
        let differ = prev == usize::MAX || {
            let mut k2 = 0;
            loop {
                if p + k2 >= n || prev + k2 >= n || s[p + k2] != s[prev + k2] || stype[p + k2] != stype[prev + k2] {
                    break true;
                }
                if k2 > 0 && (lms(p + k2, &stype) || lms(prev + k2, &stype)) {
                    break !(lms(p + k2, &stype) && lms(prev + k2, &stype));
                }
                k2 += 1;
            }
        };
        if differ {
            cur += 1;
        }
        name[p] = cur - 1;
        prev = p;
    }
    let lms_pos: Vec<usize> = (0..n).filter(|&i| lms(i, &stype)).collect();
    let reduced: Vec<usize> = lms_pos.iter().map(|&p| name[p]).collect();
    let rsa: Vec<usize> = if cur == reduced.len() {
        let mut r = vec![0; reduced.len()];
        for (i, &c) in reduced.iter().enumerate() {
            r[c] = i;
        }
        r
    } else {
        sais(&reduced, cur, t)
    };
    let mut sa = vec![usize::MAX; n];
    let mut tl = tails(&cnt);
    for &r in rsa.iter().rev() {
        let p = lms_pos[r];
        tl[s[p]] -= 1;
        sa[tl[s[p]]] = p;
    }
    induce(&mut sa, t);
    sa
}

fn sa_is(i: &Input, t: &mut Tracer) -> Res {
    let mut s: Vec<usize> = i.text.bytes().map(|b| b as usize + 1).collect();
    s.push(0);
    let sa = sais(&s, 257, t);
    let mut b = i.text.as_bytes().to_vec();
    b.push(0);
    let want = naive_sa(&b);
    fin(t, format!("suffix array of {} suffixes by induced sorting", sa.len()), Frame::arr(&sa.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "suffix_array" => idx_json(&sa), "verified" => sa == want })
}

fn manber_myers(i: &Input, t: &mut Tracer) -> Res {
    let mut s = i.text.as_bytes().to_vec();
    s.push(0);
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<usize> = s.iter().map(|&c| c as usize).collect();
    let mut k = 1;
    let mut tmp = vec![0usize; n];
    loop {
        let key = |i: usize, rank: &[usize]| (rank[i], if i + k < n { rank[i + k] + 1 } else { 0 });
        sa.sort_by_key(|&i| key(i, &rank));
        t.op((n as f64 * (n as f64).log2().max(1.0)) as u64);
        tmp[sa[0]] = 0;
        for j in 1..n {
            tmp[sa[j]] = tmp[sa[j - 1]] + (key(sa[j - 1], &rank) < key(sa[j], &rank)) as usize;
        }
        rank.copy_from_slice(&tmp);
        let r = rank.clone();
        t.lazy(|| format!("ranks after comparing {} characters", 2 * k), || Frame::arr(&r.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
        if rank[sa[n - 1]] == n - 1 {
            break;
        }
        k *= 2;
    }
    Ok(obj! { "suffix_array" => idx_json(&sa), "verified" => sa == naive_sa(&s) })
}

fn bitap_fuzzy(i: &Input, t: &mut Tracer) -> Res {
    let text = i.text.as_bytes();
    let pat: Vec<u8> = i.pat.bytes().take(60).collect();
    let m = pat.len();
    if m == 0 {
        return Err("needs a pattern".into());
    }
    let kerr = (i.p("errors", 1.0) as usize).min(m);
    let mut mask = [!0u64; 256];
    for (j, &c) in pat.iter().enumerate() {
        mask[c as usize] &= !(1u64 << j);
    }
    let mut r: Vec<u64> = (0..=kerr).map(|d| !((1u64 << (d + 1)) - 1)).collect();
    let mut ends = vec![];
    for (pos, &c) in text.iter().enumerate() {
        let mut old_prev = r[0];
        r[0] = (r[0] | mask[c as usize]) << 1;
        for d in 1..=kerr {
            let tmp = r[d];
            // Match, substitute, insert (skip text char), or delete (skip pattern char).
            r[d] = ((r[d] | mask[c as usize]) << 1) & (old_prev << 1) & old_prev & (r[d - 1] << 1);
            old_prev = tmp;
        }
        t.op(kerr as u64 + 1);
        if r[kerr] & (1u64 << m) == 0 {
            ends.push(pos);
        }
    }
    // Reference: a match ends at pos iff some substring ending there is within k edits.
    let brute: Vec<usize> = (0..text.len()).filter(|&e| {
        // Approximate string matching DP (free start).
        let mut prev: Vec<usize> = (0..=m).collect();
        let mut best_end = usize::MAX;
        for (q, &c) in text[..=e].iter().enumerate() {
            let mut cur = vec![0usize; m + 1];
            for j in 1..=m {
                cur[j] = (prev[j - 1] + (pat[j - 1] != c) as usize).min(prev[j] + 1).min(cur[j - 1] + 1);
            }
            if q == e {
                best_end = cur[m];
            }
            prev = cur;
        }
        best_end <= kerr
    }).collect();
    fin(t, format!("{} positions end a match within {kerr} edits", ends.len()), Frame::Text { text: i.text.clone(), pat: i.pat.clone(), at: 0, hi: ends.clone(), table: vec![] });
    Ok(obj! { "ends" => idx_json(&ends), "verified" => ends == brute })
}

// ---------- dynamic programming ----------

fn bitonic_tour(i: &Input, t: &mut Tracer) -> Res {
    let mut p: Vec<[f64; 2]> = i.pts.iter().take(10).copied().collect();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let n = p.len();
    if n < 3 {
        return Err("needs three points".into());
    }
    let d = |a: usize, b: usize| (p[a][0] - p[b][0]).hypot(p[a][1] - p[b][1]);
    let mut b = vec![vec![f64::INFINITY; n]; n];
    b[0][1] = d(0, 1);
    for j in 2..n {
        for i2 in 0..j - 1 {
            b[i2][j] = b[i2][j - 1] + d(j - 1, j);
            t.op(1);
        }
        b[j - 1][j] = (0..j - 1).map(|k| b[k][j - 1] + d(k, j)).fold(f64::INFINITY, f64::min);
    }
    let best = b[n - 2][n - 1] + d(n - 2, n - 1);
    // Reference: every split of the middle points into the upper and lower chains.
    let mut brute = f64::INFINITY;
    for mask in 0u32..1 << (n - 2) {
        let up: Vec<usize> = std::iter::once(0).chain((1..n - 1).filter(|&k| mask >> (k - 1) & 1 == 1)).chain(std::iter::once(n - 1)).collect();
        let lo: Vec<usize> = std::iter::once(0).chain((1..n - 1).filter(|&k| mask >> (k - 1) & 1 == 0)).chain(std::iter::once(n - 1)).collect();
        let len = |v: &[usize]| v.windows(2).map(|w| d(w[0], w[1])).sum::<f64>();
        brute = brute.min(len(&up) + len(&lo));
    }
    fin(t, format!("shortest bitonic tour {best:.3}"), Frame::Points { pts: p.clone(), path: vec![], segs: vec![], hi: vec![], label: vec![] });
    Ok(obj! { "length" => best, "verified" => (best - brute).abs() < 1e-9 })
}

fn lcis(i: &Input, t: &mut Tracer) -> Res {
    let a: Vec<i64> = i.nums.iter().take(10).map(|&x| (x as i64) % 10).collect();
    let b: Vec<i64> = i.nums.iter().rev().take(10).map(|&x| (x as i64 / 3) % 10).collect();
    let mut f = vec![0usize; b.len()];
    for &x in &a {
        let mut cur = 0;
        for j in 0..b.len() {
            t.op(1);
            if b[j] < x {
                cur = cur.max(f[j]);
            } else if b[j] == x {
                f[j] = f[j].max(cur + 1);
            }
        }
    }
    let best = f.iter().copied().max().unwrap_or(0);
    // Reference: every subsequence of a that is strictly increasing and also a subsequence of b.
    let is_sub = |s: &[i64], v: &[i64]| {
        let mut k = 0;
        for &x in v {
            if k < s.len() && s[k] == x {
                k += 1;
            }
        }
        k == s.len()
    };
    let mut brute = 0;
    for m in 0u32..1 << a.len() {
        let s: Vec<i64> = (0..a.len()).filter(|&k| m >> k & 1 == 1).map(|k| a[k]).collect();
        if s.windows(2).all(|w| w[0] < w[1]) && is_sub(&s, &b) {
            brute = brute.max(s.len());
        }
    }
    fin(t, format!("longest common increasing subsequence: {best}"), Frame::arr(&f.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "length" => best, "verified" => best == brute })
}

fn mitm_subset_sum(i: &Input, t: &mut Tracer) -> Res {
    let v: Vec<i64> = i.nums.iter().take(24).map(|&x| x as i64 % 1000 + 1).collect();
    let target = v.iter().step_by(3).sum::<i64>();
    let (l, r) = v.split_at(v.len() / 2);
    let sums = |h: &[i64]| (0u32..1 << h.len()).map(|m| (0..h.len()).filter(|&k| m >> k & 1 == 1).map(|k| h[k]).sum::<i64>()).collect::<Vec<_>>();
    let sl = sums(l);
    let mut sr = sums(r);
    sr.sort_unstable();
    t.op((sl.len() + sr.len()) as u64);
    let found = sl.iter().any(|&x| sr.binary_search(&(target - x)).is_ok());
    // Reference: classic DP over reachable sums.
    let mut reach = HashSet::from([0i64]);
    for &x in &v {
        let add: Vec<i64> = reach.iter().map(|&s| s + x).filter(|&s| s <= target).collect();
        reach.extend(add);
    }
    fin(t, format!("{} + {} half sums; target {target} reachable: {found}", sl.len(), sr.len()), Frame::arr(&v.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "target" => target, "found" => found, "verified" => found == reach.contains(&target) })
}

fn sos_dp(i: &Input, t: &mut Tracer) -> Res {
    let bits = 10;
    let mut g = Rng(i.seed ^ 0x505);
    let a: Vec<i64> = (0..1 << bits).map(|_| g.below(100) as i64).collect();
    let mut f = a.clone();
    for b in 0..bits {
        for m in 0..1usize << bits {
            if m >> b & 1 == 1 {
                f[m] += f[m ^ (1 << b)];
                t.op(1);
            }
        }
    }
    let ok = (0..60).all(|_| {
        let m = g.below(1 << bits);
        let mut s = 0;
        let mut sub = m;
        loop {
            s += a[sub];
            if sub == 0 {
                break;
            }
            sub = (sub - 1) & m;
        }
        s == f[m]
    });
    fin(t, "sums over all submasks", Frame::arr(&f.iter().take(64).map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "bits" => bits, "verified" => ok })
}

fn digit_dp(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.target.abs() as u64) * 997 + 12345;
    let s = 20u32;
    // Count x in [0, n] whose digit sum is s.
    let digits: Vec<u32> = n.to_string().bytes().map(|b| (b - b'0') as u32).collect();
    let mut memo: HashMap<(usize, u32, bool), u64> = HashMap::new();
    fn go(p: usize, sum: u32, tight: bool, d: &[u32], s: u32, memo: &mut HashMap<(usize, u32, bool), u64>, t: &mut Tracer) -> u64 {
        if sum > s {
            return 0;
        }
        if p == d.len() {
            return (sum == s) as u64;
        }
        if let Some(&v) = memo.get(&(p, sum, tight)) {
            return v;
        }
        t.op(1);
        let lim = if tight { d[p] } else { 9 };
        let v = (0..=lim).map(|x| go(p + 1, sum + x, tight && x == lim, d, s, memo, t)).sum();
        memo.insert((p, sum, tight), v);
        v
    }
    let got = go(0, 0, true, &digits, s, &mut memo, t);
    let brute = (0..=n).filter(|x| x.to_string().bytes().map(|b| (b - b'0') as u32).sum::<u32>() == s).count() as u64;
    fin(t, format!("{got} numbers up to {n} have digit sum {s}"), Frame::Table { rows: vec![("n".into(), n.to_string()), ("count".into(), got.to_string())], hi: vec![] });
    Ok(obj! { "n" => n, "count" => got, "verified" => got == brute })
}

// ---------- number theory ----------

fn eratosthenes(n: usize) -> Vec<usize> {
    let mut c = vec![true; n + 1];
    c[0] = false;
    if n >= 1 {
        c[1] = false;
    }
    let mut k = 2;
    while k * k <= n {
        if c[k] {
            for m in (k * k..=n).step_by(k) {
                c[m] = false;
            }
        }
        k += 1;
    }
    (0..=n).filter(|&k| c[k]).collect()
}

fn atkin(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.target as usize).max(10) * 250;
    let mut s = vec![false; n + 1];
    let r = (n as f64).sqrt() as usize + 1;
    for x in 1..=r {
        for y in 1..=r {
            let (x2, y2) = (x * x, y * y);
            t.op(1);
            let a = 4 * x2 + y2;
            if a <= n && (a % 12 == 1 || a % 12 == 5) {
                s[a] = !s[a];
            }
            let b = 3 * x2 + y2;
            if b <= n && b % 12 == 7 {
                s[b] = !s[b];
            }
            if x > y {
                let c = 3 * x2 - y2;
                if c <= n && c % 12 == 11 {
                    s[c] = !s[c];
                }
            }
        }
    }
    let mut k = 5;
    while k * k <= n {
        if s[k] {
            for m in (k * k..=n).step_by(k * k) {
                s[m] = false;
            }
        }
        k += 1;
    }
    let mut primes = vec![];
    if n >= 2 {
        primes.push(2);
    }
    if n >= 3 {
        primes.push(3);
    }
    primes.extend((5..=n).filter(|&k| s[k]));
    fin(t, format!("{} primes up to {n}", primes.len()), Frame::Bits { bytes: (0..n.min(400)).map(|k| primes.binary_search(&k).is_ok() as u8).collect(), hi: vec![] });
    Ok(obj! { "n" => n, "count" => primes.len(), "verified" => primes == eratosthenes(n) })
}

fn sundaram(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.target as usize).max(10) * 250;
    let k = (n - 1) / 2;
    let mut mark = vec![false; k + 1];
    for a in 1..=k {
        let mut b = a;
        while a + b + 2 * a * b <= k {
            mark[a + b + 2 * a * b] = true;
            b += 1;
            t.op(1);
        }
    }
    let mut primes = vec![2];
    primes.extend((1..=k).filter(|&m| !mark[m]).map(|m| 2 * m + 1));
    primes.retain(|&p| p <= n);
    fin(t, format!("{} primes up to {n}", primes.len()), Frame::Bits { bytes: (0..k.min(400)).map(|m| !mark[m] as u8).collect(), hi: vec![] });
    Ok(obj! { "count" => primes.len(), "verified" => primes == eratosthenes(n) })
}

fn fermat_factor(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xfe7);
    let mut ok = true;
    let mut rows = vec![];
    for _ in 0..8 {
        let ps = eratosthenes(5000);
        let (p, q) = (ps[100 + g.below(500)] as u64, ps[100 + g.below(500)] as u64);
        let n = p * q;
        let mut a = (n as f64).sqrt().ceil() as u64;
        let mut steps = 0;
        let (f1, f2) = loop {
            let b2 = a * a - n;
            let b = (b2 as f64).sqrt().round() as u64;
            t.op(1);
            steps += 1;
            if b * b == b2 {
                break (a - b, a + b);
            }
            a += 1;
        };
        ok &= f1 * f2 == n && ((f1 == p.min(q) && f2 == p.max(q)) || f1 == 1 || f1 == n);
        rows.push((n.to_string(), format!("{f1} × {f2} in {steps} steps")));
    }
    fin(t, "Fermat: n = a² − b²", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn montgomery(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0x3017);
    let m = (g.next() >> 33) | 1 | (1 << 30); // odd modulus below 2³²
    // R = 2³²; m' = −m⁻¹ mod R by Newton iteration.
    let mut inv: u64 = 1;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(inv))) & 0xffff_ffff;
    }
    let mprime = (1u64 << 32).wrapping_sub(inv) & 0xffff_ffff;
    let redc = |tt: u64| {
        let u = (tt & 0xffff_ffff).wrapping_mul(mprime) & 0xffff_ffff;
        let x = ((tt as u128 + u as u128 * m as u128) >> 32) as u64;
        if x >= m { x - m } else { x }
    };
    let r2 = (((1u128 << 64) % m as u128) as u64) % m;
    let mut ok = true;
    for _ in 0..200 {
        let (a, b) = (g.next() % m, g.next() % m);
        let (am, bm) = (redc((a as u128 * r2 as u128 % m as u128) as u64), redc((b as u128 * r2 as u128 % m as u128) as u64));
        let prod = redc(redc(am * bm));
        t.op(3);
        ok &= prod == mulmod(a, b, m);
    }
    fin(t, format!("200 products modulo {m} by REDC"), Frame::Table { rows: vec![("modulus".into(), m.to_string()), ("m'".into(), mprime.to_string())], hi: vec![] });
    Ok(obj! { "modulus" => m, "verified" => ok })
}

fn barrett(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xba7);
    let m = (g.next() >> 34) | (1 << 28) | 1;
    let k = 64 - m.leading_zeros();
    let mu = (1u128 << (2 * k)) / m as u128;
    let mut ok = true;
    for _ in 0..300 {
        let x = g.next() as u128 % (m as u128 * m as u128);
        let q = ((x >> (k - 1)) * mu) >> (k + 1);
        let mut r = x - q * m as u128;
        while r >= m as u128 {
            r -= m as u128;
            t.op(1);
        }
        ok &= r as u64 == (x % m as u128) as u64;
        t.op(2);
    }
    fin(t, format!("300 reductions modulo {m} with μ = {mu}"), Frame::Table { rows: vec![("modulus".into(), m.to_string()), ("μ".into(), mu.to_string())], hi: vec![] });
    Ok(obj! { "modulus" => m, "verified" => ok })
}

fn cornacchia(i: &Input, t: &mut Tracer) -> Res {
    // x² + y² = p for primes p ≡ 1 mod 4: Tonelli–Shanks-free via a quadratic non-residue power.
    let ps: Vec<u64> = eratosthenes(20000).into_iter().map(|p| p as u64).filter(|p| p % 4 == 1).collect();
    let mut g = Rng(i.seed ^ 0xc0c);
    let mut ok = true;
    let mut rows = vec![];
    for _ in 0..10 {
        let p = ps[g.below(ps.len())];
        let nr = (2..p).find(|&a| powmod(a, (p - 1) / 2, p) == p - 1).unwrap();
        let r0 = powmod(nr, (p - 1) / 4, p); // r0² ≡ −1
        let (mut a, mut b) = (p, if r0 > p / 2 { p - r0 } else { r0 });
        let lim = (p as f64).sqrt() as u64;
        while b > lim {
            let r = a % b;
            a = b;
            b = r;
            t.op(1);
        }
        let c = p - b * b;
        let y = (c as f64).sqrt().round() as u64;
        ok &= y * y == c;
        // Reference: brute search.
        let bx = (1..=lim).find(|&x| {
            let r = p - x * x;
            let s = (r as f64).sqrt().round() as u64;
            s * s == r
        });
        ok &= bx.is_some();
        rows.push((p.to_string(), format!("{b}² + {y}²")));
    }
    fin(t, "Fermat's two-square theorem, constructively", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn mobius_sieve(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.target as usize).max(10) * 40;
    let mut mu = vec![1i64; n + 1];
    let mut is_c = vec![false; n + 1];
    let mut primes = vec![];
    mu[0] = 0;
    for k in 2..=n {
        if !is_c[k] {
            primes.push(k);
            mu[k] = -1;
        }
        for &p in &primes {
            if p * k > n {
                break;
            }
            is_c[p * k] = true;
            t.op(1);
            if k % p == 0 {
                mu[p * k] = 0;
                break;
            }
            mu[p * k] = -mu[k];
        }
    }
    // Reference: factor each number by trial division.
    let direct = |mut m: usize| {
        let mut r = 1i64;
        let mut d = 2;
        while d * d <= m {
            if m % d == 0 {
                m /= d;
                if m % d == 0 {
                    return 0;
                }
                r = -r;
            }
            d += 1;
        }
        if m > 1 {
            r = -r;
        }
        r
    };
    let ok = (1..=n).all(|k| mu[k] == direct(k)) && (2..=n.min(200)).all(|m| (1..=m).filter(|d| m % d == 0).map(|d| mu[d]).sum::<i64>() == 0);
    fin(t, format!("Möbius function up to {n}"), Frame::arr(&mu[1..n.min(120) + 1].iter().map(|&x| x as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "n" => n, "verified" => ok })
}

fn jacobi_symbol(i: &Input, t: &mut Tracer) -> Res {
    fn jac(mut a: u64, mut n: u64, t: &mut Tracer) -> i64 {
        a %= n;
        let mut r = 1;
        while a != 0 {
            while a % 2 == 0 {
                a /= 2;
                if n % 8 == 3 || n % 8 == 5 {
                    r = -r;
                }
            }
            std::mem::swap(&mut a, &mut n);
            if a % 4 == 3 && n % 4 == 3 {
                r = -r;
            }
            a %= n;
            t.op(1);
        }
        if n == 1 { r } else { 0 }
    }
    let ps: Vec<u64> = eratosthenes(3000).into_iter().skip(1).map(|p| p as u64).collect();
    let mut g = Rng(i.seed ^ 0x7ac);
    let mut ok = true;
    for _ in 0..300 {
        let p = ps[g.below(ps.len())];
        let a = g.next() % (3 * p);
        let euler = powmod(a % p, (p - 1) / 2, p);
        let want = if a % p == 0 { 0 } else if euler == 1 { 1 } else { -1 };
        ok &= jac(a, p, t) == want;
    }
    // Multiplicativity in the bottom for composite moduli.
    for _ in 0..100 {
        let (p, q) = (ps[g.below(ps.len())], ps[g.below(ps.len())]);
        let a = g.next() % 10000;
        ok &= jac(a, p * q, t) == jac(a, p, t) * jac(a, q, t);
    }
    fin(t, "Jacobi symbols by quadratic reciprocity", Frame::Table { rows: vec![("checked".into(), "400".into())], hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn primitive_root(i: &Input, t: &mut Tracer) -> Res {
    let ps: Vec<u64> = eratosthenes(2000).into_iter().skip(1).map(|p| p as u64).collect();
    let mut g = Rng(i.seed ^ 0x907);
    let mut ok = true;
    let mut rows = vec![];
    for _ in 0..10 {
        let p = ps[g.below(ps.len())];
        let phi = p - 1;
        let mut fs = vec![];
        let mut m = phi;
        let mut d = 2;
        while d * d <= m {
            if m % d == 0 {
                fs.push(d);
                while m % d == 0 {
                    m /= d;
                }
            }
            d += 1;
        }
        if m > 1 {
            fs.push(m);
        }
        let gr = (2..p).find(|&c| {
            t.op(fs.len() as u64);
            fs.iter().all(|&f| powmod(c, phi / f, p) != 1)
        }).unwrap();
        // Reference: its powers hit every non-zero residue.
        let mut seen = HashSet::new();
        let mut x = 1;
        for _ in 0..phi {
            x = x * gr % p;
            seen.insert(x);
        }
        ok &= seen.len() as u64 == phi && (2..gr).all(|c| {
            let mut s = HashSet::new();
            let mut x = 1;
            for _ in 0..phi {
                x = x * c % p;
                s.insert(x);
            }
            (s.len() as u64) < phi
        });
        rows.push((p.to_string(), gr.to_string()));
    }
    fin(t, "smallest primitive roots", Frame::Table { rows, hi: vec![] });
    Ok(obj! { "verified" => ok })
}

fn farey(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.target as u64 % 30).max(5);
    let (mut a, mut b, mut c, mut d) = (0u64, 1u64, 1u64, n);
    let mut seq = vec![(a, b)];
    while c <= n {
        let k = (n + b) / d;
        (a, b, c, d) = (c, d, k * c - a, k * d - b);
        seq.push((a, b));
        t.op(1);
    }
    // Reference: all reduced fractions in [0, 1] with denominator ≤ n, sorted.
    let mut want: Vec<(u64, u64)> = (1..=n).flat_map(|q| (0..=q).map(move |p| (p, q))).filter(|&(p, q)| gcd(p, q) == 1).collect();
    want.sort_by(|x, y| (x.0 * y.1).cmp(&(y.0 * x.1)));
    let neighbours = seq.windows(2).all(|w| w[1].0 * w[0].1 - w[0].0 * w[1].1 == 1);
    fin(t, format!("Farey sequence F{n}: {} fractions", seq.len()), Frame::arr(&seq.iter().map(|&(p, q)| p as f64 / q as f64).collect::<Vec<_>>(), &[], &[]));
    Ok(obj! { "n" => n, "length" => seq.len(), "verified" => seq == want && neighbours })
}

// ---------- numerical ----------

fn clenshaw_curtis(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("nodes", 16.0) as usize).clamp(2, 512) & !1;
    let fs: [(fn(f64) -> f64, f64); 3] = [(|x: f64| x.exp(), std::f64::consts::E - 1.0 / std::f64::consts::E), (|x: f64| 1.0 / (1.0 + 25.0 * x * x), 2.0 / 5.0 * 5f64.atan()), (|x: f64| x.cos(), 2.0 * 1f64.sin())];
    let mut errs = vec![];
    for (f, exact) in fs {
        // Weights w_k for nodes cos(kπ/n), k = 0..n (Waldvogel's closed form via the cosine sum).
        let mut s = 0.0;
        for k in 0..=n {
            let th = k as f64 * std::f64::consts::PI / n as f64;
            let mut w = 0.0;
            for j in 0..=n / 2 {
                let b = if j == 0 || 2 * j == n { 1.0 } else { 2.0 };
                w += b / (1.0 - 4.0 * (j * j) as f64) * (2.0 * j as f64 * th).cos();
            }
            let c = if k == 0 || k == n { 1.0 } else { 2.0 };
            s += c / n as f64 * w * f(th.cos());
            t.op(n as u64 / 2 + 1);
        }
        errs.push((s - exact).abs());
    }
    fin(t, format!("{n}+1 Chebyshev nodes; errors {errs:?}"), Frame::arr(&errs, &[], &[]));
    Ok(obj! { "nodes" => n + 1, "errors" => nums_json(&errs), "verified" => errs[0] < 1e-12 && errs[2] < 1e-12 && errs[1] < if n >= 32 { 1e-4 } else { 0.05 } })
}

fn durand_kerner(i: &Input, t: &mut Tracer) -> Res {
    let mut g = Rng(i.seed ^ 0xd7);
    let deg = 6;
    let roots: Vec<(f64, f64)> = (0..deg).map(|_| (g.f() * 4.0 - 2.0, g.f() * 4.0 - 2.0)).collect();
    // Monic coefficients from the roots (complex).
    let cm = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let mut c = vec![(1.0, 0.0)];
    for &r in &roots {
        let mut nc = vec![(0.0, 0.0); c.len() + 1];
        for (k, &x) in c.iter().enumerate() {
            nc[k] = (nc[k].0 + x.0, nc[k].1 + x.1);
            let m = cm(x, (-r.0, -r.1));
            nc[k + 1] = (nc[k + 1].0 + m.0, nc[k + 1].1 + m.1);
        }
        c = nc;
    }
    let eval = |z: (f64, f64)| c.iter().fold((0.0, 0.0), |acc, &k| {
        let m = cm(acc, z);
        (m.0 + k.0, m.1 + k.1)
    });
    let mut z: Vec<(f64, f64)> = (0..deg).map(|k| {
        let w = (0.4f64, 0.9f64);
        let mut p = (1.0, 0.0);
        for _ in 0..k {
            p = cm(p, w);
        }
        p
    }).collect();
    for it in 0..500 {
        let mut maxd: f64 = 0.0;
        for k in 0..deg {
            let mut den = (1.0, 0.0);
            for j in 0..deg {
                if j != k {
                    den = cm(den, (z[k].0 - z[j].0, z[k].1 - z[j].1));
                }
            }
            let num = eval(z[k]);
            let dd = den.0 * den.0 + den.1 * den.1;
            let q = ((num.0 * den.0 + num.1 * den.1) / dd, (num.1 * den.0 - num.0 * den.1) / dd);
            z[k] = (z[k].0 - q.0, z[k].1 - q.1);
            maxd = maxd.max(q.0.hypot(q.1));
            t.op(deg as u64);
        }
        if it < 40 {
            let zz = z.clone();
            t.lazy(|| format!("iteration {it}"), || Frame::Points { pts: zz.iter().map(|p| [p.0, p.1]).collect(), path: vec![], segs: vec![], hi: vec![], label: vec![] });
        }
        if maxd < 1e-14 {
            break;
        }
    }
    let ok = roots.iter().all(|r| z.iter().any(|q| (q.0 - r.0).hypot(q.1 - r.1) < 1e-7));
    Ok(obj! { "roots" => z.iter().map(|q| nums_json(&[q.0, q.1])).collect::<Vec<_>>(), "verified" => ok })
}

fn root_tests() -> Vec<(fn(f64) -> f64, f64, f64, f64)> {
    vec![(|x| x * x * x - 2.0 * x - 5.0, 2.0, 3.0, 2.094_551_481_542_326_5), (|x| x.cos() - x, 0.0, 1.0, 0.739_085_133_215_160_6), (|x| x.exp() - 3.0, 0.0, 2.0, 3f64.ln())]
}

fn ridders(_i: &Input, t: &mut Tracer) -> Res {
    let mut errs = vec![];
    for (f, mut a, mut b, root) in root_tests() {
        let (mut fa, mut fb) = (f(a), f(b));
        let mut x = a;
        for _ in 0..100 {
            let m = (a + b) / 2.0;
            let fm = f(m);
            let s = (fm * fm - fa * fb).sqrt();
            if s == 0.0 {
                break;
            }
            let xn = m + (m - a) * (if fa > fb { 1.0 } else { -1.0 }) * fm / s;
            let fx = f(xn);
            t.op(2);
            if (xn - x).abs() < 1e-15 {
                x = xn;
                break;
            }
            x = xn;
            if fm.signum() != fx.signum() {
                (a, fa, b, fb) = (m, fm, x, fx);
            } else if fa.signum() != fx.signum() {
                (b, fb) = (x, fx);
            } else {
                (a, fa) = (x, fx);
            }
        }
        errs.push((x - root).abs());
    }
    fin(t, format!("errors {errs:?}"), Frame::arr(&errs, &[], &[]));
    Ok(obj! { "errors" => nums_json(&errs), "verified" => errs.iter().all(|&e| e < 1e-12) })
}

fn illinois(_i: &Input, t: &mut Tracer) -> Res {
    let mut errs = vec![];
    for (f, mut a, mut b, root) in root_tests() {
        let (mut fa, mut fb) = (f(a), f(b));
        let mut side = 0;
        let mut c = a;
        for _ in 0..200 {
            c = (a * fb - b * fa) / (fb - fa);
            let fc = f(c);
            t.op(1);
            if fc == 0.0 || (b - a).abs() < 1e-15 {
                break;
            }
            if fc.signum() == fb.signum() {
                b = c;
                fb = fc;
                if side == -1 {
                    fa /= 2.0;
                }
                side = -1;
            } else {
                a = c;
                fa = fc;
                if side == 1 {
                    fb /= 2.0;
                }
                side = 1;
            }
            if (fc).abs() < 1e-15 {
                break;
            }
        }
        errs.push((c - root).abs());
    }
    fin(t, format!("errors {errs:?}"), Frame::arr(&errs, &[], &[]));
    Ok(obj! { "errors" => nums_json(&errs), "verified" => errs.iter().all(|&e| e < 1e-10) })
}

fn muller(_i: &Input, t: &mut Tracer) -> Res {
    let mut errs = vec![];
    for (f, a, b, root) in root_tests() {
        let (mut x0, mut x1, mut x2) = (a, (a + b) / 2.0, b);
        for _ in 0..100 {
            let (f0, f1, f2) = (f(x0), f(x1), f(x2));
            let (h1, h2) = (x1 - x0, x2 - x1);
            let (d1, d2) = ((f1 - f0) / h1, (f2 - f1) / h2);
            let aa = (d2 - d1) / (h2 + h1);
            let bb = aa * h2 + d2;
            let disc = (bb * bb - 4.0 * f2 * aa).max(0.0).sqrt();
            let den = if bb.abs() > (bb - disc).abs().min((bb + disc).abs()) && bb >= 0.0 { bb + disc } else if bb < 0.0 { bb - disc } else { bb + disc };
            let dx = -2.0 * f2 / den;
            t.op(3);
            (x0, x1, x2) = (x1, x2, x2 + dx);
            if dx.abs() < 1e-15 || !x2.is_finite() {
                break;
            }
        }
        errs.push((x2 - root).abs());
    }
    fin(t, format!("errors {errs:?}"), Frame::arr(&errs, &[], &[]));
    Ok(obj! { "errors" => nums_json(&errs), "verified" => errs.iter().all(|&e| e < 1e-10) })
}

fn richardson(_i: &Input, t: &mut Tracer) -> Res {
    let fs: [(fn(f64) -> f64, f64, f64); 3] = [(|x: f64| x.sin(), 1.0, 1f64.cos()), (|x: f64| x.exp(), 0.5, 0.5f64.exp()), (|x: f64| x.ln(), 2.0, 0.5)];
    let mut errs = vec![];
    let mut plain = vec![];
    for (f, x, d) in fs {
        let m = 6;
        let mut a = vec![vec![0.0; m]; m];
        let mut h = 0.4;
        for r in 0..m {
            a[r][0] = (f(x + h) - f(x - h)) / (2.0 * h);
            for c in 1..=r {
                let p = 4f64.powi(c as i32);
                a[r][c] = (p * a[r][c - 1] - a[r - 1][c - 1]) / (p - 1.0);
            }
            h /= 2.0;
            t.op(r as u64 + 1);
        }
        errs.push((a[m - 1][m - 1] - d).abs());
        plain.push((a[m - 1][0] - d).abs());
    }
    fin(t, format!("extrapolated errors {errs:?}, plain central differences {plain:?}"), Frame::arr(&errs, &[], &[]));
    Ok(obj! { "errors" => nums_json(&errs), "central_difference_errors" => nums_json(&plain), "verified" => errs.iter().zip(&plain).all(|(e, p)| *e < 1e-10 && e < p) })
}

fn spd(i: &Input, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut g = Rng(i.seed ^ 0x5bd);
    let b: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.f() - 0.5).collect()).collect();
    let mut a = vec![vec![0.0; n]; n];
    for r in 0..n {
        for c in 0..n {
            a[r][c] = (0..n).map(|k| b[r][k] * b[c][k]).sum::<f64>() + if r == c { n as f64 * 0.2 } else { 0.0 };
        }
    }
    let rhs = (0..n).map(|_| g.f() * 2.0 - 1.0).collect();
    (a, rhs)
}

fn mv(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter().map(|r| r.iter().zip(x).map(|(p, q)| p * q).sum()).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn lanczos(i: &Input, t: &mut Tracer) -> Res {
    let n = 30;
    let (a, _) = spd(i, n);
    let m = n;
    let mut g = Rng(i.seed ^ 0x1a2);
    let mut v: Vec<Vec<f64>> = vec![{
        let x: Vec<f64> = (0..n).map(|_| g.normal()).collect();
        let nn = dot(&x, &x).sqrt();
        x.iter().map(|y| y / nn).collect()
    }];
    let (mut al, mut be) = (vec![], vec![]);
    for j in 0..m {
        let mut w = mv(&a, &v[j]);
        let aj = dot(&w, &v[j]);
        al.push(aj);
        for k in 0..n {
            w[k] -= aj * v[j][k] + if j > 0 { be[j - 1] * v[j - 1][k] } else { 0.0 };
        }
        // Full reorthogonalisation keeps the small example exact.
        for q in &v {
            let c = dot(&w, q);
            for k in 0..n {
                w[k] -= c * q[k];
            }
        }
        let b = dot(&w, &w).sqrt();
        t.op((n * n) as u64);
        if j + 1 == m || b < 1e-12 {
            break;
        }
        be.push(b);
        v.push(w.iter().map(|x| x / b).collect());
    }
    // Eigenvalues of the tridiagonal T by the Jacobi reference on a dense copy.
    let k = al.len();
    let mut tm = Mat::new(k, k);
    for j in 0..k {
        tm.set(j, j, al[j]);
        if j + 1 < k {
            tm.set(j, j + 1, be[j]);
            tm.set(j + 1, j, be[j]);
        }
    }
    let ritz = super::r2c::jacobi_eigs(&tm);
    let mut am = Mat::new(n, n);
    for r in 0..n {
        for c in 0..n {
            am.set(r, c, a[r][c]);
        }
    }
    let want = super::r2c::jacobi_eigs(&am);
    let err = (ritz.last().unwrap() - want.last().unwrap()).abs().max((ritz[0] - want[0]).abs());
    fin(t, format!("{k} Lanczos steps; extreme Ritz values match to {err:.1e}"), Frame::arr(&ritz, &[], &[]));
    Ok(obj! { "largest" => *ritz.last().unwrap(), "smallest" => ritz[0], "verified" => err < 1e-8 })
}

fn direct_solve(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut r = b.to_vec();
    for c in 0..n {
        let p = (c..n).max_by(|&x, &y| m[x][c].abs().total_cmp(&m[y][c].abs())).unwrap();
        m.swap(c, p);
        r.swap(c, p);
        for k in c + 1..n {
            let f = m[k][c] / m[c][c];
            for j in c..n {
                m[k][j] -= f * m[c][j];
            }
            r[k] -= f * r[c];
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        x[k] = (r[k] - (k + 1..n).map(|j| m[k][j] * x[j]).sum::<f64>()) / m[k][k];
    }
    x
}

fn gmres(i: &Input, t: &mut Tracer) -> Res {
    let n = 25;
    let (mut a, b) = spd(i, n);
    // Make it non-symmetric.
    for r in 0..n {
        a[r][(r + 1) % n] += 0.3;
    }
    let beta = dot(&b, &b).sqrt();
    let mut q: Vec<Vec<f64>> = vec![b.iter().map(|x| x / beta).collect()];
    let mut h = vec![vec![0.0; n]; n + 1];
    let mut res_hist = vec![];
    let mut x = vec![0.0; n];
    for k in 0..n {
        let mut w = mv(&a, &q[k]);
        for j in 0..=k {
            h[j][k] = dot(&w, &q[j]);
            for p in 0..n {
                w[p] -= h[j][k] * q[j][p];
            }
        }
        h[k + 1][k] = dot(&w, &w).sqrt();
        t.op((n * n) as u64);
        // Solve the small least-squares min ‖βe₁ − H y‖ by normal equations (k+1 small).
        let m = k + 1;
        let mut nt = vec![vec![0.0; m]; m];
        let mut rhs = vec![0.0; m];
        for r in 0..m {
            for c in 0..m {
                nt[r][c] = (0..=m).map(|z| h[z][r] * h[z][c]).sum();
            }
            rhs[r] = h[0][r] * beta;
        }
        let y = direct_solve(&nt, &rhs);
        x = (0..n).map(|p| (0..m).map(|j| q[j][p] * y[j]).sum()).collect();
        let ax = mv(&a, &x);
        let res = ax.iter().zip(&b).map(|(p, q2)| (p - q2).powi(2)).sum::<f64>().sqrt();
        res_hist.push(res);
        if res < 1e-11 * beta || h[k + 1][k] < 1e-14 {
            break;
        }
        q.push(w.iter().map(|v| v / h[k + 1][k]).collect());
    }
    let want = direct_solve(&a, &b);
    let err = x.iter().zip(&want).map(|(p, q2)| (p - q2).abs()).fold(0.0, f64::max);
    fin(t, format!("residual after {} Arnoldi steps: {:.2e}", res_hist.len(), res_hist.last().unwrap()), Frame::Series { xy: res_hist.iter().enumerate().map(|(k, &v)| [k as f64, v.max(1e-300).log10()]).collect(), marks: vec![] });
    Ok(obj! { "iterations" => res_hist.len(), "max_error_vs_direct" => err, "verified" => err < 1e-8 && res_hist.windows(2).all(|w| w[1] <= w[0] + 1e-12) })
}

fn bicgstab(i: &Input, t: &mut Tracer) -> Res {
    let n = 25;
    let (mut a, b) = spd(i, n);
    for r in 0..n {
        a[r][(r + 2) % n] -= 0.25;
    }
    let mut x = vec![0.0; n];
    let mut r: Vec<f64> = b.clone();
    let r0 = r.clone();
    let (mut rho, mut alpha, mut omega) = (1.0, 1.0, 1.0);
    let (mut v, mut p) = (vec![0.0; n], vec![0.0; n]);
    let mut hist = vec![];
    for _ in 0..200 {
        let rn = dot(&r0, &r);
        let beta = rn / rho * alpha / omega;
        rho = rn;
        for k in 0..n {
            p[k] = r[k] + beta * (p[k] - omega * v[k]);
        }
        v = mv(&a, &p);
        alpha = rho / dot(&r0, &v);
        let s: Vec<f64> = (0..n).map(|k| r[k] - alpha * v[k]).collect();
        let tt = mv(&a, &s);
        omega = dot(&tt, &s) / dot(&tt, &tt);
        for k in 0..n {
            x[k] += alpha * p[k] + omega * s[k];
            r[k] = s[k] - omega * tt[k];
        }
        t.op((2 * n * n) as u64);
        let res = dot(&r, &r).sqrt();
        hist.push(res);
        if res < 1e-12 * dot(&b, &b).sqrt() {
            break;
        }
    }
    let want = direct_solve(&a, &b);
    let err = x.iter().zip(&want).map(|(p2, q)| (p2 - q).abs()).fold(0.0, f64::max);
    fin(t, format!("{} iterations, error vs direct {err:.1e}", hist.len()), Frame::Series { xy: hist.iter().enumerate().map(|(k, &v)| [k as f64, v.max(1e-300).log10()]).collect(), marks: vec![] });
    Ok(obj! { "iterations" => hist.len(), "max_error_vs_direct" => err, "verified" => err < 1e-8 })
}

fn chebyshev_approx(i: &Input, t: &mut Tracer) -> Res {
    let deg = (i.p("degree", 12.0) as usize).clamp(1, 60);
    let f = |x: f64| (3.0 * x).sin() * (-x).exp();
    // Coefficients from Chebyshev nodes; evaluate by Clenshaw's recurrence.
    let nn = deg + 1;
    let c: Vec<f64> = (0..nn).map(|j| {
        t.op(nn as u64);
        2.0 / nn as f64 * (0..nn).map(|k| {
            let th = std::f64::consts::PI * (k as f64 + 0.5) / nn as f64;
            f(th.cos()) * (j as f64 * th).cos()
        }).sum::<f64>()
    }).collect();
    let eval = |x: f64| {
        let (mut b1, mut b2) = (0.0, 0.0);
        for &cj in c.iter().skip(1).rev() {
            let b0 = 2.0 * x * b1 - b2 + cj;
            b2 = b1;
            b1 = b0;
        }
        x * b1 - b2 + c[0] / 2.0
    };
    let err = (0..=1000).map(|k| {
        let x = -1.0 + 2.0 * k as f64 / 1000.0;
        (eval(x) - f(x)).abs()
    }).fold(0.0, f64::max);
    // Interpolates at the nodes exactly.
    let at_nodes = (0..nn).map(|k| {
        let x = (std::f64::consts::PI * (k as f64 + 0.5) / nn as f64).cos();
        (eval(x) - f(x)).abs()
    }).fold(0.0, f64::max);
    fin(t, format!("degree {deg}: max error {err:.2e}"), Frame::arr(&c, &[], &[]));
    Ok(obj! { "degree" => deg, "max_error" => err, "node_error" => at_nodes, "verified" => at_nodes < 1e-12 && (deg < 12 || err < 1e-6) })
}

fn verlet(i: &Input, t: &mut Tracer) -> Res {
    let dt = i.p("dt", 0.05).clamp(1e-4, 0.5);
    let steps = 20000;
    let (mut x, mut v) = (1.0f64, 0.0f64);
    let mut a = -x;
    let e0 = 0.5 * v * v + 0.5 * x * x;
    let mut worst: f64 = 0.0;
    let mut xs = vec![];
    for k in 0..steps {
        x += v * dt + 0.5 * a * dt * dt;
        let an = -x;
        v += 0.5 * (a + an) * dt;
        a = an;
        let e = 0.5 * v * v + 0.5 * x * x;
        worst = worst.max((e - e0).abs());
        t.op(1);
        if k % 50 == 0 {
            xs.push(x);
        }
    }
    // Symplectic: energy error stays bounded O(dt²); also compare with the exact cos(t).
    let exact = ((steps as f64) * dt).cos();
    fin(t, format!("energy drift bounded by {worst:.2e} over {steps} steps"), Frame::Series { xy: xs.iter().enumerate().map(|(k, &y)| [k as f64, y]).collect(), marks: vec![] });
    Ok(obj! { "max_energy_error" => worst, "position" => x, "exact_position" => exact, "verified" => worst < dt * dt && (x - exact).abs() < 0.2 })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    let s = |id: &str, name: &str, time: &str, space: &str, f| e(id, name, "sorting", "sort", Array, Shape::Nums, time, space, f);
    let (gr, st, dp, nt, nu) = ("graphs", "strings", "dynamic programming", "number theory", "numerical");
    let p = Shape::Params;
    vec![
        s("ford-johnson", "Merge insertion (Ford–Johnson)", "n log n", "n", ford_johnson).about("The sort that uses the fewest comparisons known for small inputs. | Pair up, sort the winners recursively, insert the losers by binary search in Jacobsthal order. | Checked: sorted and within the Ford–Johnson comparison bound.").refs("Ford & Johnson, Amer. Math. Monthly 66, 1959; Knuth, TAOCP vol. 3 §5.3.1").related("binary-insertion-sort"),
        e("slowsort", "Slowsort", "sorting", "esoteric sort", Array, Shape::Nums, "n^(log n)", "log n", slowsort).about("A deliberately terrible sort ('multiply and surrender'). | Sort both halves, move the maximum to the end, sort all but the last. | Superpolynomial; run on at most 14 numbers.").refs("Broder & Stolfi, SIGACT News 16(3), 1984").related("stooge-sort,bogosort"),
        e("bogosort", "Bogosort", "sorting", "esoteric sort", Array, Shape::Nums, "n n!", "1", bogosort).about("Shuffle until sorted. | Fisher–Yates shuffles, at most 7 numbers. | Expected (n+1)! work: a joke and a lesson.").refs("Gruber, Holzer & Ruepp, FUN 2007").related("slowsort"),
        s("flashsort", "Flashsort", "n", "m", flashsort).about("Guesses each value's place from its size, moves it there in cycles, then cleans up. | Classify into m ≈ 0.43n classes by linear interpolation, cycle-leader permutation, insertion sort. | O(n) on uniform data.").refs("Neubert, Dr. Dobb's J., 1998").related("bucket-sort,proxmap-sort"),
        s("proxmap-sort", "Proxmap sort", "n", "n", proxmap).about("Maps each value to a proximity slot and insertion-sorts it into its little subarray. | Hit counts, prefix sums give each key's start. | Linear on uniform data.").refs("Standish, Data Structures in Java, 1998").related("flashsort,bucket-sort"),
        s("samplesort", "Samplesort", "n log n", "n", samplesort).about("Quicksort with several pivots chosen from a sample, the classic parallel sort. | Oversample 3×, 3 splitters, 4 buckets, recurse. | O(n log n) expected.").refs("Frazer & McKellar, JACM 17(3), 1970").related("quick-sort,bucket-sort"),
        s("cartesian-tree-sort", "Cartesian tree sort", "n log k", "n", cartesian_tree_sort).about("Builds a min-heap-ordered tree that keeps the input order, then pops it with a priority queue. | Stack build in O(n). | Adaptive to presortedness.").refs("Levcopoulos & Petersson, WADS 1989").related("heap-sort"),
        s("weak-heap-sort", "Weak-heap sort", "n log n", "n", weak_heap_sort).about("Heapsort on a weak heap, using close to n log n − n comparisons. | Reverse bits flip subtrees; join with the distinguished ancestor. | ≤ n log n + 0.1n comparisons.").refs("Dutton, BIT 33, 1993; Edelkamp & Wegener, 2000").related("heap-sort,smoothsort"),
        e("american-flag-sort", "American flag sort", "sorting", "sort integers", Array, Shape::Nums, "n w", "256", american_flag).about("In-place MSD radix sort: count each byte's bucket, permute in place, recurse. | 256-way buckets per byte. | O(n·digits), O(1) extra beyond the counts. Sorts whole-number magnitudes.").refs("McIlroy, Bostic & McIlroy, Computing Systems 6(1), 1993").related("radix-sort-msd"),
        e("eytzinger-search", "Eytzinger-layout binary search", "searching", "search sorted", Array, Shape::Nums, "log n", "n", eytzinger).about("Binary search on a sorted array stored in breadth-first order, which caches well. | Descend j → 2j + (a[j] < x), strip trailing right turns. | Checked against lower_bound.").refs("Eytzinger, 1590; Khuong & Morin, ACM JEA 22, 2017").related("binary-search"),
        e("introselect", "Introselect", "selection", "k-th smallest", Array, Shape::Nums, "n", "1", introselect).about("Quickselect with a depth limit that switches to a guaranteed method. | Random pivots, three-way partition, fallback after 2 log n rounds. | O(n) expected, bounded worst case.").refs("Musser, Software: Practice & Experience 27(8), 1997").related("quickselect,median-of-medians"),
        e("yen-k-shortest", "Yen's k shortest paths", gr, "k shortest paths", Graph, Shape::Graph, "k V (E + V log V)", "k V", yen).about("The best, second best, … loopless routes between two nodes. | Spur paths from each prefix of the last route, avoiding used edges. | Checked against every simple path (graphs of ≤ 10 nodes).").refs("Yen, Management Science 17(11), 1971").related("dijkstra"),
        e("hungarian", "Hungarian method (Kuhn–Munkres)", gr, "assignment", Matrix, p, "n^3", "n^2", hungarian).about("The cheapest way to give each worker one job. | Potentials and augmenting shortest paths. | O(n³); checked against all n! assignments.").refs("Kuhn, Naval Res. Logistics 2, 1955; Munkres, J. SIAM 5, 1957").related("min-cost-flow,kuhn-matching"),
        e("chu-liu-edmonds", "Chu–Liu/Edmonds arborescence", gr, "minimum arborescence", Graph, p, "V E", "V + E", chu_liu).about("The cheapest directed spanning tree from a root. | Cheapest incoming edge per node, contract cycles, repeat. | O(VE); checked against brute force over incoming-edge choices.").refs("Chu & Liu, Sci. Sinica 14, 1965; Edmonds, J. Res. NBS 71B, 1967").related("prim,kruskal"),
        e("matrix-tree", "Kirchhoff's matrix-tree theorem", gr, "counting spanning trees", Matrix, Shape::Graph, "V^3", "V^2", matrix_tree).about("Counts spanning trees with one determinant. | Any cofactor of the graph Laplacian. | Checked against enumerating edge subsets.").refs("Kirchhoff, Ann. Phys. Chem. 72, 1847").related("kruskal").eq(r"\tau(G)=\det L_{11}"),
        e("cooper-dominators", "Dominator tree (Cooper–Harvey–Kennedy)", gr, "dominators", Graph, Shape::Graph, "V E", "V", cooper_dominators).about("For each node, the last node every path from the entry must pass through. | Iterate idom over reverse postorder with the two-finger intersection. | Checked: dominators = nodes whose removal cuts the node off.").refs("Cooper, Harvey & Kennedy, 'A Simple, Fast Dominance Algorithm', 2001").related("dfs"),
        e("transitive-reduction", "Transitive reduction (DAG)", gr, "transitive reduction", Graph, Shape::Graph, "V^3", "V^2", transitive_reduction).about("The fewest edges that keep the same reachability. | Drop a→b when a reaches b through another node. | Unique for DAGs; checked: same closure, every kept edge is needed.").refs("Aho, Garey & Ullman, SIAM J. Comput. 1(2), 1972").related("warshall-closure"),
        e("karp-min-mean-cycle", "Karp's minimum mean cycle", gr, "minimum mean cycle", Matrix, p, "V E", "V^2", karp_mean_cycle).about("The cycle with the smallest average edge weight. | D_k(v) walk weights; μ = min_v max_k (D_n − D_k)/(n − k). | Checked against every simple cycle.").refs("Karp, Discrete Math. 23, 1978").related("bellman-ford").eq(r"\mu^*=\min_v\max_k\frac{D_n(v)-D_k(v)}{n-k}"),
        e("chromatic-polynomial", "Chromatic polynomial (deletion–contraction)", gr, "graph colouring", Array, Shape::Graph, "phi^(V+E)", "2^E", chromatic_poly).about("A polynomial P(k) counting proper colourings with k colours. | P(G) = P(G − e) − P(G / e), memoised. | Checked against brute-force colouring counts for k = 1, 2, 3.").refs("Birkhoff, Ann. Math. 14, 1912; Whitney, 1932").related("greedy-colouring,ac-3").eq(r"P(G,k)=P(G-e,k)-P(G/e,k)"),
        e("sa-is", "SA-IS suffix array", st, "suffix structures", Array, Shape::Text, "n", "n", sa_is).about("Builds a suffix array in linear time by sorting a few special suffixes and inducing the rest. | L/S types, LMS substrings named and sorted recursively, two induced passes. | Θ(n); checked against sorting the suffixes directly.").refs("Nong, Zhang & Chan, DCC 2009").related("suffix-array,manber-myers"),
        e("manber-myers", "Prefix doubling (Manber–Myers)", st, "suffix structures", Array, Shape::Text, "n log^2 n", "n", manber_myers).about("Sorts suffixes by their first 1, 2, 4, … characters using the previous round's ranks. | Rank pairs (rank[i], rank[i + k]). | O(n log² n) with comparison sorting; checked against direct sorting.").refs("Manber & Myers, SIAM J. Comput. 22(5), 1993").related("sa-is,suffix-array"),
        e("bitap-fuzzy", "Bitap with errors (Wu–Manber)", st, "approximate matching", Text, Shape::Text, "n k", "k", bitap_fuzzy).param("errors", 1.0, 0.0, 8.0, "edits allowed").about("Finds where a pattern occurs with up to k typos using bit operations. | One bit vector per error level, updated by shifts and masks. | O(nk) word operations for patterns ≤ 63; checked against edit-distance DP.").refs("Wu & Manber, CACM 35(10), 1992; Baeza-Yates & Gonnet, 1992").related("shift-or,levenshtein"),
        e("bitonic-tour", "Bitonic Euclidean tour", dp, "travelling salesman", Points, Shape::Points, "n^2", "n^2", bitonic_tour).about("The shortest tour that goes strictly left to right and then back. | DP over the two chain ends. | Θ(n²); checked against every split into upper and lower chains.").refs("Bentley, 1990 (in CLRS problem 15-3)").related("held-karp"),
        e("lcis", "Longest common increasing subsequence", dp, "subsequences", Array, Shape::Nums, "n m", "m", lcis).about("The longest strictly increasing sequence that appears in both lists. | One pass over a with running best over b. | O(nm); checked against brute force.").refs("Yang, Huang & Chao, IPL 93(5), 2005").related("lis-nlogn,lcs"),
        e("mitm-subset-sum", "Subset sum (meet in the middle)", dp, "subset sum", Array, Shape::Nums, "2^(n/2) n", "2^(n/2)", mitm_subset_sum).about("Splits the numbers in two halves, lists each half's sums and matches them. | Sort one side, binary-search the complement. | O(2^{n/2} n); checked against the reachable-sums DP.").refs("Horowitz & Sahni, JACM 21(2), 1974").related("subset-sum"),
        e("sos-dp", "Sum over subsets (SOS DP)", dp, "subset convolution", Array, p, "n 2^n", "2^n", sos_dp).about("For every bitmask, the sum of a function over all its submasks. | One pass per bit (a zeta transform). | O(n 2ⁿ) instead of 3ⁿ; checked against direct submask sums.").refs("Yates, 1937; folklore in competitive programming").related("fft"),
        e("digit-dp", "Digit DP", dp, "counting", Table, p, "digits · sum · 10", "digits · sum", digit_dp).about("Counts numbers up to n with a digit property without listing them. | State (position, digit sum, tight bound). | Checked against a direct count.").refs("folklore").related("catalan-dp"),
        e("sieve-atkin", "Sieve of Atkin", nt, "primes", Bits, p, "n", "n", atkin).about("A modern prime sieve based on quadratic forms. | Toggle by 4x²+y², 3x²+y², 3x²−y² residues mod 12, then remove square multiples. | O(n); checked against Eratosthenes.").refs("Atkin & Bernstein, Math. Comp. 73, 2004").related("sieve-eratosthenes,sieve-sundaram"),
        e("sieve-sundaram", "Sieve of Sundaram", nt, "primes", Bits, p, "n log n", "n", sundaram).about("Crosses out i + j + 2ij; what is left gives the odd primes 2k + 1. | O(n log n). | Checked against Eratosthenes.").refs("Sundaram, 1934").related("sieve-eratosthenes"),
        e("fermat-factorization", "Fermat's factorisation", nt, "factoring", Table, p, "|p − q|^2 / n^(1/2)", "1", fermat_factor).about("Writes n as a² − b² = (a − b)(a + b), fast when the factors are close. | Increase a from ⌈√n⌉ until a² − n is a square. | Checked on products of random primes.").refs("Fermat, 1643").related("pollard-rho,trial-division"),
        e("montgomery-multiplication", "Montgomery multiplication", nt, "modular arithmetic", Table, p, "1", "1", montgomery).about("Modular multiplication without division, used by every RSA implementation. | Numbers in Montgomery form, REDC with R = 2³². | Checked against direct mulmod.").refs("Montgomery, Math. Comp. 44, 1985").related("barrett-reduction,modexp"),
        e("barrett-reduction", "Barrett reduction", nt, "modular arithmetic", Table, p, "1", "1", barrett).about("Reduces modulo m with a precomputed reciprocal and two multiplications. | μ = ⌊4^k/m⌋, at most two corrections. | Checked against %.").refs("Barrett, CRYPTO 1986").related("montgomery-multiplication"),
        e("cornacchia", "Two squares (Cornacchia–Smith)", nt, "Diophantine equations", Table, p, "log p", "1", cornacchia).about("Writes a prime p ≡ 1 (mod 4) as x² + y². | A square root of −1 mod p, then the Euclidean algorithm stopped below √p. | Checked against brute force.").refs("Cornacchia, 1908; Brillhart, Canad. Math. Bull. 15, 1972").related("euclid-gcd,tonelli-shanks"),
        e("mobius-sieve", "Möbius function (linear sieve)", nt, "arithmetic functions", Array, p, "n", "n", mobius_sieve).about("μ(n) for every n up to a bound: 0 if a square divides n, else (−1)^{#primes}. | Linear sieve, each composite crossed once. | Checked against factoring and Σ_{d|n} μ(d) = 0.").refs("Möbius, 1832; Gries & Misra, CACM 21(12), 1978").related("linear-sieve,euler-totient"),
        e("jacobi-symbol", "Jacobi symbol", nt, "quadratic residues", Table, p, "log n", "1", jacobi_symbol).about("Tells whether a is a square modulo an odd n (for primes) without factoring. | Quadratic reciprocity and the rule for 2. | Checked against Euler's criterion and multiplicativity.").refs("Jacobi, 1837; Cohen, A Course in Computational Algebraic Number Theory §1.4").related("tonelli-shanks,miller-rabin"),
        e("primitive-root", "Primitive root", nt, "multiplicative order", Table, p, "log^2 p", "log p", primitive_root).about("A generator whose powers give every non-zero residue mod p. | Test g^{(p−1)/q} ≠ 1 for each prime q | p − 1. | Checked by listing powers.").refs("Gauss, Disquisitiones Arithmeticae, 1801").related("diffie-hellman-toy"),
        e("farey-sequence", "Farey sequence (next-term)", nt, "rationals", Array, p, "n^2", "1", farey).about("All reduced fractions between 0 and 1 with denominator ≤ n, in order. | Next term from the previous two. | Checked: equals the sorted list; neighbours satisfy bc − ad = 1.").refs("Farey, Phil. Mag. 47, 1816; Hardy & Wright §3.1").related("continued-fraction"),
        e("clenshaw-curtis", "Clenshaw–Curtis quadrature", nu, "integration", Array, p, "n^2", "n", clenshaw_curtis).param("nodes", 16.0, 2.0, 512.0, "nodes").about("Integrates by sampling at Chebyshev points (cosines). | Weights from the cosine series. | Spectral accuracy for smooth functions; checked on e^x, cos x and Runge's function.").refs("Clenshaw & Curtis, Numer. Math. 2, 1960; Trefethen, SIAM Rev. 50, 2008").related("gauss-legendre,romberg"),
        e("durand-kerner", "Durand–Kerner (all polynomial roots)", nu, "polynomial roots", Points, p, "iters n^2", "n", durand_kerner).about("Finds every complex root of a polynomial at once. | Weierstrass corrections from complex starting points (0.4 + 0.9i)^k. | Checked against the planted roots.").refs("Weierstrass, 1891; Kerner, Numer. Math. 8, 1966").related("newton"),
        e("ridders", "Ridders' method", nu, "root finding", Array, p, "log 1/ε", "1", ridders).about("A bracketing root finder with quadratic convergence from an exponential fit. | Midpoint plus a correction from √(f_m² − f_a f_b). | Checked on three standard equations.").refs("Ridders, IEEE Trans. Circuits Syst. 26, 1979").related("bisection,regula-falsi"),
        e("illinois", "Illinois (modified regula falsi)", nu, "root finding", Array, p, "log 1/ε", "1", illinois).about("False position that halves the stale end's value so it cannot stall. | Superlinear (≈ 1.44). | Checked on three standard equations.").refs("Dowell & Jarratt, BIT 11, 1971").related("regula-falsi,secant"),
        e("muller", "Muller's method", nu, "root finding", Array, p, "log 1/ε", "1", muller).about("Fits a parabola through the last three guesses and jumps to its root. | Order ≈ 1.84; can find complex roots. | Checked on three standard equations.").refs("Muller, MTAC 10, 1956").related("secant,newton"),
        e("richardson-extrapolation", "Richardson extrapolation", nu, "differentiation", Array, p, "m^2", "m^2", richardson).about("Combines rough estimates with different step sizes to cancel their error terms. | Neville-style table over halving h for the central difference. | Checked: far more accurate than the plain difference.").refs("Richardson, Phil. Trans. R. Soc. A 210, 1911").related("romberg"),
        e("lanczos", "Lanczos iteration", nu, "eigenvalues", Array, p, "k n^2", "k n", lanczos).about("Finds extreme eigenvalues of a symmetric matrix from a small tridiagonal one. | Three-term recurrence with full reorthogonalisation. | Checked: Ritz values equal Jacobi eigenvalues.").refs("Lanczos, J. Res. NBS 45, 1950; Golub & Van Loan §10.1").related("power-iteration,qr-algorithm"),
        e("gmres", "GMRES", nu, "linear systems", Series, p, "k n^2", "k n", gmres).about("Solves non-symmetric linear systems by minimising the residual over growing Krylov spaces. | Arnoldi basis, small least-squares per step. | Residual never increases; checked against Gaussian elimination.").refs("Saad & Schultz, SIAM J. Sci. Stat. Comput. 7(3), 1986").related("conjugate-gradient,bicgstab"),
        e("bicgstab", "BiCGSTAB", nu, "linear systems", Series, p, "k n^2", "n", bicgstab).about("A short-recurrence Krylov solver for non-symmetric systems, smoother than BiCG. | BiCG step plus a minimal-residual stabilisation. | Checked against Gaussian elimination.").refs("van der Vorst, SIAM J. Sci. Stat. Comput. 13(2), 1992").related("gmres,conjugate-gradient"),
        e("chebyshev-approximation", "Chebyshev approximation (Clenshaw)", nu, "approximation", Array, p, "n^2", "n", chebyshev_approx).param("degree", 12.0, 1.0, 60.0, "degree").about("Near-best polynomial approximation from samples at Chebyshev nodes. | Discrete cosine coefficients, Clenshaw recurrence. | Interpolates at the nodes (checked); error shrinks geometrically for smooth f.").refs("Clenshaw, MTAC 9, 1955; Trefethen, Approximation Theory and Approximation Practice").related("clenshaw-curtis,lagrange-interpolation"),
        e("velocity-verlet", "Velocity Verlet", nu, "ODE integration", Series, p, "steps", "1", verlet).param("dt", 0.05, 1e-4, 0.5, "time step").about("A symplectic integrator: energy errors stay bounded instead of drifting. | Position with the old acceleration, velocity with the average. | Checked on the harmonic oscillator: energy error < dt².").refs("Verlet, Phys. Rev. 159, 1967; Swope et al., J. Chem. Phys. 76, 1982").related("n-body-leapfrog,rk4"),
    ]
}
