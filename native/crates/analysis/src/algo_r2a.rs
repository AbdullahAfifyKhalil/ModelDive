//! Round two (ROADMAP 6u): the former stubs from sorting, strings and data structures —
//! smoothsort, block merge sort, FM-index, Ukkonen's suffix tree, Fibonacci heap, van Emde Boas
//! tree. Every run checks its own answer against an independent reference (std sort, naive
//! search, BTreeSet) and reports it as `verified`.

use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Res, Shape, Tracer};
use modeldive_core::obj;
use std::collections::BTreeSet;

fn sorted_ref(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s
}

// ---------- smoothsort ----------

fn leo(k: usize) -> usize {
    let (mut a, mut b) = (1usize, 1usize);
    for _ in 0..k {
        let c = a + b + 1;
        a = b;
        b = c;
    }
    a
}

fn ss_sift(a: &mut [f64], mut r: usize, mut k: usize, t: &mut Tracer) {
    while k >= 2 {
        let rc = r - 1;
        let lc = r - 1 - leo(k - 2);
        t.cmp();
        let (c, ck) = if a[lc] > a[rc] { (lc, k - 1) } else { (rc, k - 2) };
        t.cmp();
        if a[r] >= a[c] {
            break;
        }
        a.swap(r, c);
        t.swap();
        r = c;
        k = ck;
    }
}

fn ss_roots(orders: &[usize]) -> Vec<usize> {
    let mut s = 0;
    orders
        .iter()
        .map(|&o| {
            s += leo(o);
            s - 1
        })
        .collect()
}

fn ss_rectify(a: &mut [f64], orders: &[usize], mut j: usize, t: &mut Tracer) {
    let roots = ss_roots(orders);
    while j > 0 {
        let r = roots[j];
        let k = orders[j];
        let pr = roots[j - 1];
        let mut mx = a[r];
        if k >= 2 {
            mx = mx.max(a[r - 1]).max(a[r - 1 - leo(k - 2)]);
        }
        t.cmp();
        if a[pr] > mx {
            a.swap(pr, r);
            t.swap();
            j -= 1;
        } else {
            break;
        }
    }
    ss_sift(a, roots[j], orders[j], t);
}

pub fn smoothsort_v(a: &mut [f64], t: &mut Tracer) {
    let n = a.len();
    let mut orders: Vec<usize> = Vec::new();
    for i in 0..n {
        let l = orders.len();
        if l >= 2 && orders[l - 2] == orders[l - 1] + 1 {
            let o = orders[l - 2] + 1;
            orders.truncate(l - 2);
            orders.push(o);
        } else if l >= 1 && orders[l - 1] == 1 {
            orders.push(0);
        } else {
            orders.push(1);
        }
        let last = orders.len() - 1;
        ss_rectify(&mut a[..=i], &orders, last, t);
        t.lazy(|| format!("add {i}: Leonardo heaps of orders {orders:?}"), || Frame::arr(a, &[i], &[]));
    }
    for end in (1..n).rev() {
        let k = orders.pop().unwrap();
        if k >= 2 {
            orders.push(k - 1);
            let l = orders.len() - 1;
            ss_rectify(&mut a[..end], &orders, l, t);
            orders.push(k - 2);
            let l = orders.len() - 1;
            ss_rectify(&mut a[..end], &orders, l, t);
        }
        t.lazy(|| format!("{end} is in place"), || Frame::Array { v: a.to_vec(), hi: vec![], sel: (end..n).collect(), range: None });
    }
}

fn smoothsort(i: &Input, t: &mut Tracer) -> Res {
    let mut a = i.nums.clone();
    smoothsort_v(&mut a, t);
    Ok(obj! { "sorted" => nums_json(&a), "verified" => a == sorted_ref(&i.nums) })
}

// ---------- block merge sort (SymMerge rotations) ----------

/// Kim & Kutzner's SymMerge: stable in-place merge of a[l..m] and a[m..r] by block rotations.
fn sym_merge(a: &mut [(f64, usize)], l: usize, m: usize, r: usize, t: &mut Tracer) {
    if l >= m || m >= r {
        return;
    }
    let mid = (l + r) / 2;
    let n = mid + m;
    let (mut start, mut end) = if m > mid { (n - r, mid) } else { (l, m) };
    let p = n - 1;
    while start < end {
        let c = (start + end) / 2;
        t.cmp();
        if a[p - c].0 >= a[c].0 {
            start = c + 1;
        } else {
            end = c;
        }
    }
    let end = n - start;
    if start < m && m < end {
        a[start..end].rotate_left(m - start);
        t.op((end - start) as u64);
    }
    if l < start && start < mid {
        sym_merge(a, l, start, mid, t);
    }
    if mid < end && end < r {
        sym_merge(a, mid, end, r, t);
    }
}

fn block_sort(i: &Input, t: &mut Tracer) -> Res {
    let mut a: Vec<(f64, usize)> = i.nums.iter().copied().zip(0..).collect();
    let n = a.len();
    let b = 16;
    for s in (0..n).step_by(b) {
        let e = (s + b).min(n);
        for x in s + 1..e {
            let mut y = x;
            while y > s && a[y - 1].0 > a[y].0 {
                t.cmp();
                a.swap(y - 1, y);
                t.swap();
                y -= 1;
            }
        }
    }
    let v0: Vec<f64> = a.iter().map(|p| p.0).collect();
    t.lazy(|| format!("insertion-sorted blocks of {b}"), || Frame::arr(&v0, &[], &[]));
    let mut w = b;
    while w < n {
        for l in (0..n).step_by(2 * w) {
            let m = (l + w).min(n);
            let r = (l + 2 * w).min(n);
            sym_merge(&mut a, l, m, r, t);
        }
        let v: Vec<f64> = a.iter().map(|p| p.0).collect();
        t.lazy(|| format!("merged runs of {w} into runs of {}", 2 * w), || Frame::arr(&v, &[], &[]));
        w *= 2;
    }
    let v: Vec<f64> = a.iter().map(|p| p.0).collect();
    let stable = a.windows(2).all(|p| p[0].0 < p[1].0 || p[0].1 < p[1].1);
    Ok(obj! { "sorted" => nums_json(&v), "stable" => stable, "verified" => stable && v == sorted_ref(&i.nums) })
}

// ---------- FM-index ----------

pub struct Fm {
    pub sa: Vec<usize>,
    pub bwt: Vec<u8>,
    pub c: Vec<usize>,
    /// occ[k][ch] = occurrences of ch in bwt[..k].
    pub occ: Vec<[u32; 256]>,
}

pub fn fm_build(s: &[u8]) -> Fm {
    let mut x = s.to_vec();
    x.push(0);
    let n = x.len();
    let mut sa: Vec<usize> = (0..n).collect();
    sa.sort_by(|&a, &b| x[a..].cmp(&x[b..]));
    let bwt: Vec<u8> = sa.iter().map(|&p| x[(p + n - 1) % n]).collect();
    let mut cnt = [0usize; 256];
    for &ch in &bwt {
        cnt[ch as usize] += 1;
    }
    let mut c = vec![0usize; 257];
    for k in 0..256 {
        c[k + 1] = c[k] + cnt[k];
    }
    let mut occ = vec![[0u32; 256]; n + 1];
    for k in 0..n {
        occ[k + 1] = occ[k];
        occ[k + 1][bwt[k] as usize] += 1;
    }
    Fm { sa, bwt, c, occ }
}

pub fn naive_find(s: &str, p: &str) -> Vec<usize> {
    if p.is_empty() || p.len() > s.len() {
        return vec![];
    }
    (0..=s.len() - p.len()).filter(|&k| &s.as_bytes()[k..k + p.len()] == p.as_bytes()).collect()
}

fn fm_index(i: &Input, t: &mut Tracer) -> Res {
    let f = fm_build(i.text.as_bytes());
    let p = i.pat.as_bytes();
    let (mut lo, mut hi) = (0usize, f.bwt.len());
    let shown = String::from_utf8_lossy(&f.bwt).replace('\0', "$");
    for (k, &ch) in p.iter().enumerate().rev() {
        t.read();
        lo = f.c[ch as usize] + f.occ[lo][ch as usize] as usize;
        hi = f.c[ch as usize] + f.occ[hi][ch as usize] as usize;
        let (l, h) = (lo, hi);
        t.lazy(|| format!("after '{}': suffix-array rows [{l}, {h})", ch as char), || Frame::Text { text: shown.clone(), pat: i.pat.clone(), at: k, hi: (l..h.max(l)).collect(), table: vec![l as i64, h as i64] });
        if lo >= hi {
            break;
        }
    }
    let mut pos: Vec<usize> = if lo < hi && !p.is_empty() { f.sa[lo..hi].to_vec() } else { vec![] };
    pos.sort_unstable();
    let want = naive_find(&i.text, &i.pat);
    Ok(obj! { "matches" => idx_json(&pos), "count" => pos.len(), "positions" => idx_json(&pos), "bwt" => shown.as_str(), "verified" => pos == want })
}

// ---------- Ukkonen's suffix tree ----------

const LEAF: usize = usize::MAX;

pub struct STree {
    pub s: Vec<u8>,
    pub start: Vec<usize>,
    pub end: Vec<usize>,
    pub link: Vec<usize>,
    pub next: Vec<Vec<(u8, usize)>>,
}

impl STree {
    fn node(&mut self, s: usize, e: usize) -> usize {
        self.start.push(s);
        self.end.push(e);
        self.link.push(0);
        self.next.push(Vec::new());
        self.start.len() - 1
    }
    fn child(&self, v: usize, c: u8) -> Option<usize> {
        self.next[v].iter().find(|p| p.0 == c).map(|p| p.1)
    }
    fn set(&mut self, v: usize, c: u8, w: usize) {
        if let Some(p) = self.next[v].iter_mut().find(|p| p.0 == c) {
            p.1 = w;
        } else {
            self.next[v].push((c, w));
        }
    }
    fn elen(&self, v: usize, pos: usize) -> usize {
        self.end[v].min(pos) - self.start[v]
    }
    pub fn contains(&self, p: &[u8]) -> bool {
        let n = self.s.len();
        let (mut v, mut k) = (0usize, 0usize);
        while k < p.len() {
            let Some(w) = self.child(v, p[k]) else { return false };
            let e = self.end[w].min(n);
            let mut q = self.start[w];
            while q < e && k < p.len() {
                if self.s[q] != p[k] {
                    return false;
                }
                q += 1;
                k += 1;
            }
            v = w;
        }
        true
    }
    pub fn leaves(&self) -> usize {
        self.end.iter().filter(|&&e| e == LEAF).count()
    }
}

fn stree_frame(st: &STree, upto: usize) -> Frame {
    let mut nodes = vec![("root".to_string(), None)];
    let mut stack = vec![(0usize, 0usize)];
    while let Some((v, id)) = stack.pop() {
        for &(_, w) in &st.next[v] {
            let e = st.end[w].min(upto);
            let lab: String = st.s[st.start[w]..e.max(st.start[w])].iter().map(|&b| if b == 0 { '$' } else { b as char }).collect();
            nodes.push((lab, Some(id)));
            stack.push((w, nodes.len() - 1));
        }
    }
    Frame::Tree { nodes, hi: vec![] }
}

pub fn ukkonen_build(text: &[u8], t: &mut Tracer) -> STree {
    let mut s = text.to_vec();
    s.push(0);
    let n = s.len();
    let mut st = STree { s: s.clone(), start: vec![], end: vec![], link: vec![], next: vec![] };
    let root = st.node(0, 0);
    let (mut an, mut ae, mut al, mut rem) = (root, 0usize, 0usize, 0usize);
    for i in 0..n {
        rem += 1;
        let mut last: Option<usize> = None;
        while rem > 0 {
            t.op(1);
            if al == 0 {
                ae = i;
            }
            let c = s[ae];
            match st.child(an, c) {
                None => {
                    let l = st.node(i, LEAF);
                    st.set(an, c, l);
                    if let Some(x) = last.take() {
                        st.link[x] = an;
                    }
                }
                Some(nx) => {
                    let el = st.elen(nx, i + 1);
                    if al >= el {
                        ae += el;
                        al -= el;
                        an = nx;
                        continue;
                    }
                    if s[st.start[nx] + al] == s[i] {
                        if let Some(x) = last.take() {
                            if an != root {
                                st.link[x] = an;
                            }
                        }
                        al += 1;
                        break;
                    }
                    let mid = st.node(st.start[nx], st.start[nx] + al);
                    st.set(an, c, mid);
                    let l = st.node(i, LEAF);
                    st.set(mid, s[i], l);
                    st.start[nx] += al;
                    let cc = s[st.start[nx]];
                    st.set(mid, cc, nx);
                    if let Some(x) = last {
                        st.link[x] = mid;
                    }
                    last = Some(mid);
                }
            }
            rem -= 1;
            if an == root && al > 0 {
                al -= 1;
                ae = i + 1 - rem;
            } else if an != root {
                an = st.link[an];
            }
        }
        let nodes = st.start.len();
        t.lazy(|| format!("phase {i}: '{}' added, {nodes} nodes, {rem} suffixes pending", if s[i] == 0 { '$' } else { s[i] as char }), || stree_frame(&st, i + 1));
    }
    st
}

fn ukkonen(i: &Input, t: &mut Tracer) -> Res {
    let st = ukkonen_build(i.text.as_bytes(), t);
    let s = i.text.as_bytes();
    let mut ok = st.leaves() == s.len() + 1;
    let lim = s.len().min(40);
    for a in 0..lim {
        for b in a + 1..=lim {
            ok &= st.contains(&s[a..b]);
        }
    }
    for p in ["zz", "qx", "abcdabcdabcdabcdabcd"] {
        ok &= st.contains(p.as_bytes()) == i.text.contains(p);
    }
    Ok(obj! { "nodes" => st.start.len(), "leaves" => st.leaves(), "contains_pattern" => st.contains(i.pat.as_bytes()), "verified" => ok })
}

// ---------- Fibonacci heap ----------

#[derive(Clone)]
struct FNode {
    key: f64,
    parent: Option<usize>,
    kids: Vec<usize>,
    mark: bool,
    alive: bool,
}

#[derive(Default)]
pub struct FibHeap {
    n: Vec<FNode>,
    roots: Vec<usize>,
    min: Option<usize>,
    pub len: usize,
}

impl FibHeap {
    pub fn insert(&mut self, key: f64) -> usize {
        self.n.push(FNode { key, parent: None, kids: vec![], mark: false, alive: true });
        let id = self.n.len() - 1;
        self.roots.push(id);
        if self.min.is_none_or(|m| key < self.n[m].key) {
            self.min = Some(id);
        }
        self.len += 1;
        id
    }
    pub fn extract_min(&mut self, t: &mut Tracer) -> Option<(usize, f64)> {
        let m = self.min?;
        self.roots.retain(|&r| r != m);
        for k in std::mem::take(&mut self.n[m].kids) {
            self.n[k].parent = None;
            self.n[k].mark = false;
            self.roots.push(k);
        }
        self.n[m].alive = false;
        self.len -= 1;
        let mut by: Vec<Option<usize>> = vec![None; 64];
        for r in std::mem::take(&mut self.roots) {
            let mut x = r;
            loop {
                let d = self.n[x].kids.len();
                if d >= by.len() {
                    by.resize(d + 1, None);
                }
                match by[d].take() {
                    None => {
                        by[d] = Some(x);
                        break;
                    }
                    Some(mut y) => {
                        t.cmp();
                        if self.n[y].key < self.n[x].key {
                            std::mem::swap(&mut x, &mut y);
                        }
                        self.n[y].parent = Some(x);
                        self.n[y].mark = false;
                        self.n[x].kids.push(y);
                        t.op(1);
                    }
                }
            }
        }
        self.roots = by.into_iter().flatten().collect();
        self.min = None;
        for &r in &self.roots {
            t.cmp();
            if self.min.is_none_or(|m| self.n[r].key < self.n[m].key) {
                self.min = Some(r);
            }
        }
        Some((m, self.n[m].key))
    }
    pub fn decrease(&mut self, x: usize, key: f64, t: &mut Tracer) {
        if !self.n[x].alive || key > self.n[x].key {
            return;
        }
        self.n[x].key = key;
        if let Some(p) = self.n[x].parent {
            if key < self.n[p].key {
                self.cut(x, p, t);
                let mut y = p;
                while let Some(z) = self.n[y].parent {
                    if !self.n[y].mark {
                        self.n[y].mark = true;
                        break;
                    }
                    self.cut(y, z, t);
                    y = z;
                }
            }
        }
        if self.min.is_none_or(|m| key < self.n[m].key) {
            self.min = Some(x);
        }
    }
    fn cut(&mut self, x: usize, p: usize, t: &mut Tracer) {
        self.n[p].kids.retain(|&k| k != x);
        self.n[x].parent = None;
        self.n[x].mark = false;
        self.roots.push(x);
        t.op(1);
    }
    fn frame(&self) -> Frame {
        let mut nodes = vec![("roots".to_string(), None)];
        let mut st: Vec<(usize, usize)> = self.roots.iter().map(|&r| (r, 0)).collect();
        let mut hi = vec![];
        while let Some((v, p)) = st.pop() {
            nodes.push((format!("{}{}", self.n[v].key, if self.n[v].mark { "*" } else { "" }), Some(p)));
            let id = nodes.len() - 1;
            if Some(v) == self.min {
                hi.push(id);
            }
            for &k in &self.n[v].kids {
                st.push((k, id));
            }
        }
        Frame::Tree { nodes, hi }
    }
}

fn fib_heap(i: &Input, t: &mut Tracer) -> Res {
    let mut h = FibHeap::default();
    let ids: Vec<usize> = i.nums.iter().map(|&x| h.insert(x)).collect();
    let mut keys = i.nums.clone();
    let mut out = Vec::new();
    let first = i.nums.len() / 3;
    for _ in 0..first {
        let (id, k) = h.extract_min(t).unwrap();
        out.push(k);
        keys[id] = f64::NAN;
        t.lazy(|| format!("extract-min → {k}"), || h.frame());
    }
    for (j, &id) in ids.iter().enumerate() {
        if j % 3 == 0 && !keys[id].is_nan() {
            keys[id] -= 50.0;
            h.decrease(id, keys[id], t);
            t.lazy(|| format!("decrease-key of item {j} to {}", keys[id]), || h.frame());
        }
    }
    while let Some((_, k)) = h.extract_min(t) {
        out.push(k);
        t.lazy(|| format!("extract-min → {k}"), || h.frame());
    }
    let mut want: Vec<f64> = sorted_ref(&i.nums)[..first].to_vec();
    let mut rest: Vec<f64> = keys.iter().copied().filter(|x| !x.is_nan()).collect();
    rest.sort_by(f64::total_cmp);
    want.extend(rest);
    Ok(obj! { "extracted" => nums_json(&out), "verified" => out == want })
}

// ---------- van Emde Boas tree ----------

pub struct Veb {
    bits: u32,
    min: Option<u64>,
    max: Option<u64>,
    summary: Option<Box<Veb>>,
    cluster: Vec<Option<Box<Veb>>>,
}

impl Veb {
    pub fn new(bits: u32) -> Veb {
        Veb { bits, min: None, max: None, summary: None, cluster: Vec::new() }
    }
    fn lo_bits(&self) -> u32 {
        self.bits / 2
    }
    fn split(&self, x: u64) -> (u64, u64) {
        (x >> self.lo_bits(), x & ((1 << self.lo_bits()) - 1))
    }
    fn join(&self, h: u64, l: u64) -> u64 {
        (h << self.lo_bits()) | l
    }
    fn cl(&mut self, h: u64) -> &mut Veb {
        let lb = self.lo_bits();
        if self.cluster.is_empty() {
            self.cluster = (0..(1u64 << (self.bits - lb))).map(|_| None).collect();
        }
        self.cluster[h as usize].get_or_insert_with(|| Box::new(Veb::new(lb)))
    }
    fn cget(&self, h: u64) -> Option<&Veb> {
        self.cluster.get(h as usize).and_then(|c| c.as_deref())
    }
    fn cmin(&self, h: u64) -> Option<u64> {
        self.cget(h).and_then(|c| c.min)
    }
    fn cmax(&self, h: u64) -> Option<u64> {
        self.cget(h).and_then(|c| c.max)
    }
    pub fn member(&self, x: u64) -> bool {
        if self.min == Some(x) || self.max == Some(x) {
            return true;
        }
        if self.bits <= 1 {
            return false;
        }
        let (h, l) = self.split(x);
        self.cget(h).is_some_and(|c| c.member(l))
    }
    pub fn insert(&mut self, mut x: u64, t: &mut Tracer) {
        t.op(1);
        let Some(mn) = self.min else {
            self.min = Some(x);
            self.max = Some(x);
            return;
        };
        if self.member(x) {
            return;
        }
        if x < mn {
            self.min = Some(x);
            x = mn;
        }
        if self.bits > 1 {
            let (h, l) = self.split(x);
            if self.cmin(h).is_none() {
                let sb = self.bits - self.lo_bits();
                self.summary.get_or_insert_with(|| Box::new(Veb::new(sb))).insert(h, t);
                let c = self.cl(h);
                c.min = Some(l);
                c.max = Some(l);
            } else {
                self.cl(h).insert(l, t);
            }
        }
        if self.max.is_none_or(|m| x > m) {
            self.max = Some(x);
        }
    }
    pub fn successor(&self, x: u64, t: &mut Tracer) -> Option<u64> {
        t.op(1);
        if self.bits <= 1 {
            return if x == 0 && self.max == Some(1) { Some(1) } else { None };
        }
        if let Some(m) = self.min {
            if x < m {
                return Some(m);
            }
        }
        let (h, l) = self.split(x);
        if let Some(mx) = self.cmax(h) {
            if l < mx {
                let o = self.cget(h)?.successor(l, t)?;
                return Some(self.join(h, o));
            }
        }
        let sh = self.summary.as_ref()?.successor(h, t)?;
        Some(self.join(sh, self.cmin(sh)?))
    }
    pub fn predecessor(&self, x: u64, t: &mut Tracer) -> Option<u64> {
        t.op(1);
        if self.bits <= 1 {
            return if x == 1 && self.min == Some(0) { Some(0) } else { None };
        }
        if let Some(m) = self.max {
            if x > m {
                return Some(m);
            }
        }
        let (h, l) = self.split(x);
        if let Some(mn) = self.cmin(h) {
            if l > mn {
                let o = self.cget(h)?.predecessor(l, t)?;
                return Some(self.join(h, o));
            }
        }
        match self.summary.as_ref().and_then(|s| s.predecessor(h, t)) {
            Some(ph) => Some(self.join(ph, self.cmax(ph)?)),
            None => self.min.filter(|&m| x > m),
        }
    }
    pub fn delete(&mut self, mut x: u64, t: &mut Tracer) {
        t.op(1);
        if !self.member(x) {
            return;
        }
        if self.min == self.max {
            self.min = None;
            self.max = None;
            return;
        }
        if self.bits <= 1 {
            let o = if x == 0 { 1 } else { 0 };
            self.min = Some(o);
            self.max = Some(o);
            return;
        }
        if Some(x) == self.min {
            let fc = self.summary.as_ref().and_then(|s| s.min).unwrap();
            x = self.join(fc, self.cmin(fc).unwrap());
            self.min = Some(x);
        }
        let (h, l) = self.split(x);
        self.cl(h).delete(l, t);
        if self.cmin(h).is_none() {
            self.summary.as_mut().unwrap().delete(h, t);
            if Some(x) == self.max {
                match self.summary.as_ref().and_then(|s| s.max) {
                    None => self.max = self.min,
                    Some(sm) => self.max = Some(self.join(sm, self.cmax(sm).unwrap())),
                }
            }
        } else if Some(x) == self.max {
            self.max = Some(self.join(h, self.cmax(h).unwrap()));
        }
    }
}

fn van_emde_boas(i: &Input, t: &mut Tracer) -> Res {
    let bits = 16u32;
    let u = 1u64 << bits;
    let mut v = Veb::new(bits);
    let mut r = BTreeSet::new();
    let mut ok = true;
    let mut rng = super::Rng(i.seed ^ 77);
    for (k, &x) in i.nums.iter().enumerate() {
        let x = (x.abs() as u64).wrapping_mul(2654435761) % u;
        if k % 4 == 3 && !r.is_empty() {
            let y = *r.iter().nth(rng.below(r.len())).unwrap();
            v.delete(y, t);
            r.remove(&y);
            t.lazy(|| format!("delete {y}"), || Frame::Table { rows: vec![("min".into(), format!("{:?}", v.min)), ("max".into(), format!("{:?}", v.max))], hi: vec![] });
        } else {
            v.insert(x, t);
            r.insert(x);
            t.lazy(|| format!("insert {x}"), || Frame::Table { rows: vec![("min".into(), format!("{:?}", v.min)), ("max".into(), format!("{:?}", v.max))], hi: vec![] });
        }
        let probes: Vec<u64> = (0..8).map(|_| rng.next() % u).chain(r.iter().take(4).copied()).collect();
        for q in probes {
            ok &= v.member(q) == r.contains(&q);
            ok &= v.successor(q, t) == r.range(q + 1..).next().copied();
            ok &= v.predecessor(q, t) == r.range(..q).next_back().copied();
        }
        ok &= v.min == r.first().copied() && v.max == r.last().copied();
    }
    Ok(obj! { "universe" => u, "size" => r.len(), "min" => v.min, "max" => v.max, "verified" => ok })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    vec![
        e("smoothsort", "Smoothsort", "sorting", "sort", Array, Shape::Nums, "n log n", "1", smoothsort).worst("n log n").about("Heapsort that is fast on nearly sorted input: the heap is a row of Leonardo-number-sized heaps. | Grow the forest of Leonardo heaps left to right (two neighbours of orders k+1 and k merge into k+2), keep the roots ascending ('rectify'), then take the maximum off the end and split heaps. | O(n) on sorted input, O(n log n) worst, in place, not stable.").refs("Dijkstra, EWD 796a, 1981").related("heap-sort,timsort").eq(r"L_k=L_{k-1}+L_{k-2}+1"),
        e("block-sort", "Block merge sort (SymMerge)", "sorting", "sort", Array, Shape::Nums, "n log^2 n", "log n", block_sort).alias("block sort, symmerge").about("A stable merge sort that needs no extra buffer: halves are merged by swapping whole blocks with rotations. | Insertion-sort blocks of 16, then Kim & Kutzner's SymMerge merges neighbours in place by binary-searching a split point and rotating. | Stable, O(n log² n) moves, O(log n) stack. WikiSort's buffer-extraction variant (O(n log n)) is not implemented.").refs("Kim & Kutzner, 'Stable minimum storage merging by symmetric comparisons', ESA 2004").related("merge-sort,timsort"),
        e("fm-index", "FM-index search", "strings", "pattern search", Text, Shape::Text, "m", "n σ", fm_index).about("Counts and finds a pattern in a compressed index of the text. | Burrows–Wheeler transform, C table and occurrence counts; backward search narrows a suffix-array interval one character at a time, then the suffix array locates hits. | Count in O(m); this build keeps a full occurrence table (n·σ) and a comparison-sorted suffix array.").refs("Ferragina & Manzini, FOCS 2000").related("bwt,suffix-array").eq(r"\ell\leftarrow C[c]+\mathrm{Occ}(c,\ell),\quad r\leftarrow C[c]+\mathrm{Occ}(c,r)"),
        e("ukkonen", "Ukkonen suffix tree", "strings", "suffix structures", Tree, Shape::Text, "n", "n", ukkonen).about("Builds the tree of all suffixes of a text in one left-to-right pass. | Active point (node, edge, length), suffix links and open leaf ends keep each phase amortised O(1). | Θ(n) for a constant alphabet; checked by finding every substring.").refs("Ukkonen, Algorithmica 14(3), 1995; Gusfield, Algorithms on Strings, Trees and Sequences §6").related("suffix-array,fm-index"),
        e("fibonacci-heap", "Fibonacci heap", "data structures", "priority queue", Tree, Shape::Nums, "log n", "n", fib_heap).about("A heap that makes insert and decrease-key nearly free by being lazy. | Roots in a list; extract-min links equal-degree roots; decrease-key cuts a node and cascades cuts of marked parents. | O(1) amortised insert/decrease-key, O(log n) amortised extract-min.").refs("Fredman & Tarjan, JACM 34(3), 1987").related("binary-heap,dijkstra"),
        e("van-emde-boas", "van Emde Boas tree", "data structures", "ordered set", Table, Shape::Nums, "log log U", "U", van_emde_boas).about("An ordered set over integers below U answering next/previous in O(log log U). | Recursive √U clusters plus a summary; the minimum lives outside the clusters so each operation recurses once. | O(log log U) per operation; O(U) space (clusters made lazily here).").refs("van Emde Boas, FOCS 1975; CLRS ch. 20").related("b-tree,skip-list"),
    ]
}
