//! Sorting, searching and selection on arrays.

use super::{e, nums_json, Entry, Frame, Input, Kind::Array, Res, Shape::Nums, Tracer};
use modeldive_core::{obj, Json};

/// An array under a tracer: every comparison, swap and write is counted and snapshotted.
pub struct S<'a> {
    pub v: Vec<f64>,
    pub t: &'a mut Tracer,
}

impl<'a> S<'a> {
    pub fn new(v: &[f64], t: &'a mut Tracer) -> S<'a> {
        let s = S { v: v.to_vec(), t };
        s.t.step("input", Frame::arr(&s.v, &[], &[]));
        s
    }
    pub fn lt(&mut self, i: usize, j: usize) -> bool {
        self.t.cmp();
        let v = &self.v;
        self.t.lazy(|| format!("compare a[{i}] = {} with a[{j}] = {}", v[i], v[j]), || Frame::arr(v, &[i, j], &[]));
        self.v[i] < self.v[j]
    }
    /// a[i] < x (x is a held value).
    pub fn ltv(&mut self, i: usize, x: f64) -> bool {
        self.t.cmp();
        let v = &self.v;
        self.t.lazy(|| format!("compare a[{i}] = {} with {x}", v[i]), || Frame::arr(v, &[i], &[]));
        self.v[i] < x
    }
    pub fn gtv(&mut self, i: usize, x: f64) -> bool {
        self.t.cmp();
        let v = &self.v;
        self.t.lazy(|| format!("compare a[{i}] = {} with {x}", v[i]), || Frame::arr(v, &[i], &[]));
        self.v[i] > x
    }
    pub fn swap(&mut self, i: usize, j: usize) {
        if i == j {
            return;
        }
        self.t.swap();
        self.v.swap(i, j);
        let v = &self.v;
        self.t.lazy(|| format!("swap {i} and {j}"), || Frame::arr(v, &[], &[i, j]));
    }
    pub fn set(&mut self, i: usize, x: f64) {
        self.t.write();
        self.v[i] = x;
        let v = &self.v;
        self.t.lazy(|| format!("write {x} at {i}"), || Frame::arr(v, &[], &[i]));
    }
    pub fn get(&mut self, i: usize) -> f64 {
        self.t.read();
        self.v[i]
    }
    pub fn range(&mut self, lo: usize, hi: usize, note: &str) {
        let v = &self.v;
        self.t.lazy(|| note.to_string(), || Frame::Array { v: v.clone(), hi: vec![], sel: vec![], range: Some((lo, hi)) });
    }
    pub fn done(self) -> Res {
        self.t.step("sorted", Frame::arr(&self.v, &[], &(0..self.v.len()).collect::<Vec<_>>()));
        Ok(obj! { "sorted" => nums_json(&self.v) })
    }
}

fn bubble(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    for end in (1..n).rev() {
        let mut swapped = false;
        for j in 0..end {
            if s.lt(j + 1, j) {
                s.swap(j, j + 1);
                swapped = true;
            }
        }
        if !swapped {
            break;
        }
    }
    s.done()
}

fn cocktail(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let (mut lo, mut hi) = (0, s.v.len().saturating_sub(1));
    while lo < hi {
        let mut sw = false;
        for j in lo..hi {
            if s.lt(j + 1, j) {
                s.swap(j, j + 1);
                sw = true;
            }
        }
        hi -= 1;
        for j in (lo..hi).rev() {
            if s.lt(j + 1, j) {
                s.swap(j, j + 1);
                sw = true;
            }
        }
        lo += 1;
        if !sw {
            break;
        }
    }
    s.done()
}

fn selection(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    for a in 0..n {
        let mut m = a;
        for b in a + 1..n {
            if s.lt(b, m) {
                m = b;
            }
        }
        s.swap(a, m);
    }
    s.done()
}

fn double_selection(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let (mut lo, mut hi) = (0usize, s.v.len());
    while hi > lo + 1 {
        let (mut mn, mut mx) = (lo, lo);
        for b in lo + 1..hi {
            if s.lt(b, mn) {
                mn = b;
            }
            if s.lt(mx, b) {
                mx = b;
            }
        }
        s.swap(lo, mn);
        if mx == lo {
            mx = mn;
        }
        s.swap(hi - 1, mx);
        lo += 1;
        hi -= 1;
    }
    s.done()
}

fn insertion(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    for a in 1..s.v.len() {
        let mut j = a;
        while j > 0 && s.lt(j, j - 1) {
            s.swap(j, j - 1);
            j -= 1;
        }
    }
    s.done()
}

fn binary_insertion(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    for a in 1..s.v.len() {
        let x = s.get(a);
        let (mut lo, mut hi) = (0, a);
        while lo < hi {
            let m = (lo + hi) / 2;
            if s.gtv(m, x) {
                hi = m;
            } else {
                lo = m + 1;
            }
        }
        let mut j = a;
        while j > lo {
            let y = s.get(j - 1);
            s.set(j, y);
            j -= 1;
        }
        s.set(lo, x);
    }
    s.done()
}

fn gnome(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let mut p = 0;
    while p < s.v.len() {
        if p == 0 || !s.lt(p, p - 1) {
            p += 1;
        } else {
            s.swap(p, p - 1);
            p -= 1;
        }
    }
    s.done()
}

fn shell_with(i: &Input, t: &mut Tracer, gaps: &dyn Fn(usize) -> Vec<usize>) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    for g in gaps(n) {
        if g == 0 {
            continue;
        }
        s.range(0, n, &format!("gap {g}"));
        for a in g..n {
            let x = s.get(a);
            let mut j = a;
            while j >= g && s.gtv(j - g, x) {
                let y = s.get(j - g);
                s.set(j, y);
                j -= g;
            }
            s.set(j, x);
        }
    }
    s.done()
}

fn shell(i: &Input, t: &mut Tracer) -> Res {
    shell_with(i, t, &|n| {
        let mut g = Vec::new();
        let mut x = n / 2;
        while x > 0 {
            g.push(x);
            x /= 2;
        }
        g
    })
}
fn shell_knuth(i: &Input, t: &mut Tracer) -> Res {
    shell_with(i, t, &|n| {
        let mut g = vec![1];
        while g[g.len() - 1] * 3 + 1 < n {
            let x = g[g.len() - 1] * 3 + 1;
            g.push(x);
        }
        g.reverse();
        g
    })
}
fn shell_ciura(i: &Input, t: &mut Tracer) -> Res {
    shell_with(i, t, &|n| {
        let mut g = vec![1usize, 4, 10, 23, 57, 132, 301, 701, 1750];
        while g[g.len() - 1] < n {
            let x = (g[g.len() - 1] as f64 * 2.25) as usize;
            g.push(x);
        }
        g.into_iter().filter(|&x| x < n.max(2)).rev().collect()
    })
}
fn shell_hibbard(i: &Input, t: &mut Tracer) -> Res {
    shell_with(i, t, &|n| (1..40).map(|k| (1usize << k) - 1).take_while(|&g| g < n.max(2)).collect::<Vec<_>>().into_iter().rev().collect())
}
fn shell_sedgewick(i: &Input, t: &mut Tracer) -> Res {
    shell_with(i, t, &|n| {
        let mut g = vec![1usize];
        for k in 1..30u32 {
            let x = 4usize.pow(k) + 3 * 2usize.pow(k - 1) + 1;
            if x >= n {
                break;
            }
            g.push(x);
        }
        g.reverse();
        g
    })
}

fn comb(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    let mut gap = n;
    let mut sorted = false;
    while !sorted {
        gap = ((gap as f64) / 1.3) as usize;
        if gap <= 1 {
            gap = 1;
            sorted = true;
        }
        for a in 0..n.saturating_sub(gap) {
            if s.lt(a + gap, a) {
                s.swap(a, a + gap);
                sorted = false;
            }
        }
    }
    s.done()
}

fn odd_even(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    let mut sorted = false;
    while !sorted {
        sorted = true;
        for start in [1, 0] {
            let mut a = start;
            while a + 1 < n {
                if s.lt(a + 1, a) {
                    s.swap(a, a + 1);
                    sorted = false;
                }
                a += 2;
            }
        }
    }
    s.done()
}

fn merge(s: &mut S, lo: usize, mid: usize, hi: usize) {
    let left: Vec<f64> = s.v[lo..mid].to_vec();
    let right: Vec<f64> = s.v[mid..hi].to_vec();
    s.t.read();
    let (mut a, mut b, mut k) = (0, 0, lo);
    while a < left.len() && b < right.len() {
        s.t.cmp();
        if right[b] < left[a] {
            s.set(k, right[b]);
            b += 1;
        } else {
            s.set(k, left[a]);
            a += 1;
        }
        k += 1;
    }
    for &x in &left[a..] {
        s.set(k, x);
        k += 1;
    }
    for &x in &right[b..] {
        s.set(k, x);
        k += 1;
    }
}

fn merge_td(s: &mut S, lo: usize, hi: usize) {
    if hi - lo < 2 {
        return;
    }
    let mid = (lo + hi) / 2;
    merge_td(s, lo, mid);
    merge_td(s, mid, hi);
    s.range(lo, hi, &format!("merge {lo}..{mid} with {mid}..{hi}"));
    merge(s, lo, mid, hi);
}

fn merge_sort(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    merge_td(&mut s, 0, n);
    s.done()
}

fn merge_bu(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    let mut w = 1;
    while w < n {
        let mut lo = 0;
        while lo < n {
            let mid = (lo + w).min(n);
            let hi = (lo + 2 * w).min(n);
            if mid < hi {
                merge(&mut s, lo, mid, hi);
            }
            lo += 2 * w;
        }
        w *= 2;
    }
    s.done()
}

fn natural_merge(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    loop {
        // Find runs.
        let mut runs = vec![0];
        for k in 1..n {
            if s.lt(k, k - 1) {
                runs.push(k);
            }
        }
        runs.push(n);
        if runs.len() <= 2 {
            break;
        }
        let mut k = 0;
        while k + 2 < runs.len() {
            merge(&mut s, runs[k], runs[k + 1], runs[k + 2]);
            k += 2;
        }
    }
    s.done()
}

fn lomuto(s: &mut S, lo: usize, hi: usize) -> usize {
    // pivot a[hi]
    let mut p = lo;
    for j in lo..hi {
        if s.lt(j, hi) {
            s.swap(p, j);
            p += 1;
        }
    }
    s.swap(p, hi);
    p
}

fn quick_l(s: &mut S, lo: isize, hi: isize) {
    if lo < hi {
        s.range(lo as usize, hi as usize + 1, "partition");
        let p = lomuto(s, lo as usize, hi as usize) as isize;
        quick_l(s, lo, p - 1);
        quick_l(s, p + 1, hi);
    }
}

fn quick_lomuto(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len() as isize;
    quick_l(&mut s, 0, n - 1);
    s.done()
}

fn hoare(s: &mut S, lo: usize, hi: usize) -> usize {
    let p = s.get((lo + hi) / 2);
    let (mut i, mut j) = (lo as isize - 1, hi as isize + 1);
    loop {
        loop {
            i += 1;
            if !s.ltv(i as usize, p) {
                break;
            }
        }
        loop {
            j -= 1;
            if !s.gtv(j as usize, p) {
                break;
            }
        }
        if i >= j {
            return j as usize;
        }
        s.swap(i as usize, j as usize);
    }
}

fn quick_h(s: &mut S, lo: usize, hi: usize) {
    if lo < hi {
        s.range(lo, hi + 1, "partition");
        let p = hoare(s, lo, hi);
        quick_h(s, lo, p);
        quick_h(s, p + 1, hi);
    }
}

fn quick_hoare(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    if n > 0 {
        quick_h(&mut s, 0, n - 1);
    }
    s.done()
}

fn median3(s: &mut S, lo: usize, hi: usize) {
    let m = (lo + hi) / 2;
    if s.lt(m, lo) {
        s.swap(m, lo);
    }
    if s.lt(hi, lo) {
        s.swap(hi, lo);
    }
    if s.lt(m, hi) {
        s.swap(m, hi);
    }
}

fn quick_m3(s: &mut S, lo: isize, hi: isize) {
    if lo < hi {
        median3(s, lo as usize, hi as usize);
        let p = lomuto(s, lo as usize, hi as usize) as isize;
        quick_m3(s, lo, p - 1);
        quick_m3(s, p + 1, hi);
    }
}

fn quick_median3(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len() as isize;
    quick_m3(&mut s, 0, n - 1);
    s.done()
}

fn quick3(s: &mut S, lo: isize, hi: isize) {
    if lo >= hi {
        return;
    }
    let p = s.get(lo as usize);
    let (mut lt, mut i, mut gt) = (lo, lo + 1, hi);
    while i <= gt {
        if s.ltv(i as usize, p) {
            s.swap(lt as usize, i as usize);
            lt += 1;
            i += 1;
        } else if s.gtv(i as usize, p) {
            s.swap(i as usize, gt as usize);
            gt -= 1;
        } else {
            i += 1;
        }
    }
    quick3(s, lo, lt - 1);
    quick3(s, gt + 1, hi);
}

fn quick_3way(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len() as isize;
    quick3(&mut s, 0, n - 1);
    s.done()
}

fn dual_pivot(s: &mut S, lo: isize, hi: isize) {
    if lo >= hi {
        return;
    }
    if s.lt(hi as usize, lo as usize) {
        s.swap(lo as usize, hi as usize);
    }
    let (p, q) = (s.get(lo as usize), s.get(hi as usize));
    let (mut l, mut g, mut k) = (lo + 1, hi - 1, lo + 1);
    while k <= g {
        if s.ltv(k as usize, p) {
            s.swap(k as usize, l as usize);
            l += 1;
        } else if !s.ltv(k as usize, q) {
            while k < g && s.gtv(g as usize, q) {
                g -= 1;
            }
            s.swap(k as usize, g as usize);
            g -= 1;
            if s.ltv(k as usize, p) {
                s.swap(k as usize, l as usize);
                l += 1;
            }
        }
        k += 1;
    }
    l -= 1;
    g += 1;
    s.swap(lo as usize, l as usize);
    s.swap(hi as usize, g as usize);
    dual_pivot(s, lo, l - 1);
    dual_pivot(s, l + 1, g - 1);
    dual_pivot(s, g + 1, hi);
}

fn quick_dual(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len() as isize;
    dual_pivot(&mut s, 0, n - 1);
    s.done()
}

fn sift(s: &mut S, mut root: usize, end: usize, base: usize) {
    loop {
        let mut c = 2 * root + 1;
        if c >= end {
            break;
        }
        if c + 1 < end && s.lt(base + c, base + c + 1) {
            c += 1;
        }
        if s.lt(base + root, base + c) {
            s.swap(base + root, base + c);
            root = c;
        } else {
            break;
        }
    }
}

fn heapsort_range(s: &mut S, lo: usize, hi: usize) {
    let n = hi - lo;
    for r in (0..n / 2).rev() {
        sift(s, r, n, lo);
    }
    for end in (1..n).rev() {
        s.swap(lo, lo + end);
        sift(s, 0, end, lo);
    }
}

fn heap_sort(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    heapsort_range(&mut s, 0, n);
    s.done()
}

fn ins_range(s: &mut S, lo: usize, hi: usize) {
    for a in lo + 1..hi {
        let mut j = a;
        while j > lo && s.lt(j, j - 1) {
            s.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn intro(s: &mut S, lo: usize, hi: usize, depth: usize) {
    if hi - lo <= 16 {
        ins_range(s, lo, hi);
        return;
    }
    if depth == 0 {
        heapsort_range(s, lo, hi);
        return;
    }
    median3(s, lo, hi - 1);
    let p = lomuto(s, lo, hi - 1);
    intro(s, lo, p, depth - 1);
    intro(s, p + 1, hi, depth - 1);
}

fn introsort(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    let d = 2 * (usize::BITS - n.max(1).leading_zeros()) as usize;
    intro(&mut s, 0, n, d);
    s.done()
}

/// Timsort-style: natural runs extended to a minimum run by insertion, merged with the
/// "stack invariants" (no galloping: a simplified Timsort).
fn timsort(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    let minrun = {
        let mut r = 0;
        let mut m = n;
        while m >= 32 {
            r |= m & 1;
            m >>= 1;
        }
        m + r
    }
    .max(1);
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut lo = 0;
    while lo < n {
        let mut hi = lo + 1;
        if hi < n {
            if s.lt(hi, lo) {
                while hi + 1 < n && s.lt(hi + 1, hi) {
                    hi += 1;
                }
                hi += 1;
                let (mut a, mut b) = (lo, hi - 1);
                while a < b {
                    s.swap(a, b);
                    a += 1;
                    b -= 1;
                }
            } else {
                while hi + 1 < n && !s.lt(hi + 1, hi) {
                    hi += 1;
                }
                hi += 1;
            }
        }
        let end = (lo + minrun).max(hi).min(n);
        ins_range(&mut s, lo, end);
        stack.push((lo, end - lo));
        loop {
            let k = stack.len();
            if k >= 3 && stack[k - 3].1 <= stack[k - 2].1 + stack[k - 1].1 || k >= 2 && stack[k - 2].1 <= stack[k - 1].1 {
                let (b, bl) = stack.pop().unwrap();
                let (a, al) = stack.pop().unwrap();
                merge(&mut s, a, b, b + bl);
                stack.push((a, al + bl));
            } else {
                break;
            }
        }
        lo = end;
    }
    while stack.len() > 1 {
        let (b, bl) = stack.pop().unwrap();
        let (a, al) = stack.pop().unwrap();
        merge(&mut s, a, b, b + bl);
        stack.push((a, al + bl));
    }
    s.done()
}

fn ints(v: &[f64]) -> Result<Vec<i64>, String> {
    if v.iter().all(|x| x.fract() == 0.0 && x.abs() < 1e12) {
        Ok(v.iter().map(|&x| x as i64).collect())
    } else {
        Err("this sort needs whole numbers".into())
    }
}

fn counting(i: &Input, t: &mut Tracer) -> Res {
    let v = ints(&i.nums)?;
    let mut s = S::new(&i.nums, t);
    if v.is_empty() {
        return s.done();
    }
    let (lo, hi) = (*v.iter().min().unwrap(), *v.iter().max().unwrap());
    if hi - lo > 10_000_000 {
        return Err("range too large for counting sort".into());
    }
    let mut c = vec![0usize; (hi - lo + 1) as usize];
    for &x in &v {
        s.t.op(1);
        c[(x - lo) as usize] += 1;
    }
    let mut k = 0;
    for (d, &cnt) in c.iter().enumerate() {
        s.t.op(1);
        for _ in 0..cnt {
            s.set(k, (d as i64 + lo) as f64);
            k += 1;
        }
    }
    s.done()
}

fn pigeonhole(i: &Input, t: &mut Tracer) -> Res {
    let v = ints(&i.nums)?;
    let mut s = S::new(&i.nums, t);
    if v.is_empty() {
        return s.done();
    }
    let lo = *v.iter().min().unwrap();
    let hi = *v.iter().max().unwrap();
    if hi.abs_diff(lo) > 100_000 {
        return Err("range too large (max 100,000 for pigeonhole sort)".into());
    }
    let mut holes: Vec<Vec<i64>> = vec![Vec::new(); hi.abs_diff(lo) as usize + 1];
    for &x in &v {
        s.t.op(1);
        holes[(x - lo) as usize].push(x);
    }
    let mut k = 0;
    for h in holes {
        for x in h {
            s.set(k, x as f64);
            k += 1;
        }
    }
    s.done()
}

fn radix_lsd(i: &Input, t: &mut Tracer) -> Res {
    let v = ints(&i.nums)?;
    let mut s = S::new(&i.nums, t);
    let off = v.iter().copied().min().unwrap_or(0).min(0);
    let mut cur: Vec<i64> = v.iter().map(|x| x - off).collect();
    let mx = cur.iter().copied().max().unwrap_or(0);
    let mut e = 1i64;
    while mx / e > 0 {
        let mut b: Vec<Vec<i64>> = vec![Vec::new(); 10];
        for &x in &cur {
            s.t.op(1);
            b[((x / e) % 10) as usize].push(x);
        }
        cur = b.concat();
        for (k, &x) in cur.iter().enumerate() {
            s.set(k, (x + off) as f64);
        }
        e *= 10;
    }
    s.done()
}

fn msd(s: &mut S, v: &mut [i64], lo: usize, e: i64, off: i64) {
    if v.len() <= 1 || e == 0 {
        return;
    }
    let mut b: Vec<Vec<i64>> = vec![Vec::new(); 10];
    for &x in v.iter() {
        s.t.op(1);
        b[((x / e) % 10) as usize].push(x);
    }
    let mut k = 0;
    for bucket in b {
        let start = k;
        for x in &bucket {
            v[k] = *x;
            s.set(lo + k, (*x + off) as f64);
            k += 1;
        }
        msd(s, &mut v[start..k], lo + start, e / 10, off);
    }
}

fn radix_msd(i: &Input, t: &mut Tracer) -> Res {
    let v = ints(&i.nums)?;
    let mut s = S::new(&i.nums, t);
    let off = v.iter().copied().min().unwrap_or(0).min(0);
    let mut cur: Vec<i64> = v.iter().map(|x| x - off).collect();
    let mx = cur.iter().copied().max().unwrap_or(0);
    let mut e = 1i64;
    while mx / e >= 10 {
        e *= 10;
    }
    msd(&mut s, &mut cur, 0, e, off);
    s.done()
}

fn bucket(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    if n == 0 {
        return s.done();
    }
    let lo = s.v.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = s.v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let nb = (n as f64).sqrt().ceil() as usize;
    let mut b: Vec<Vec<f64>> = vec![Vec::new(); nb];
    for &x in &s.v.clone() {
        s.t.op(1);
        let k = if hi > lo { (((x - lo) / (hi - lo)) * (nb as f64 - 1e-9)) as usize } else { 0 };
        b[k.min(nb - 1)].push(x);
    }
    let mut k = 0;
    for mut bb in b {
        for a in 1..bb.len() {
            let mut j = a;
            while j > 0 && {
                s.t.cmp();
                bb[j] < bb[j - 1]
            } {
                bb.swap(j, j - 1);
                s.t.swap();
                j -= 1;
            }
        }
        for x in bb {
            s.set(k, x);
            k += 1;
        }
    }
    s.done()
}

fn cycle_sort(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    for start in 0..n.saturating_sub(1) {
        let mut item = s.get(start);
        let mut pos = start;
        for k in start + 1..n {
            if s.ltv(k, item) {
                pos += 1;
            }
        }
        if pos == start {
            continue;
        }
        while {
            s.t.cmp();
            s.v[pos] == item
        } {
            pos += 1;
        }
        let tmp = s.get(pos);
        s.set(pos, item);
        item = tmp;
        while pos != start {
            pos = start;
            for k in start + 1..n {
                if s.ltv(k, item) {
                    pos += 1;
                }
            }
            while {
                s.t.cmp();
                s.v[pos] == item
            } {
                pos += 1;
            }
            let tmp = s.get(pos);
            s.set(pos, item);
            item = tmp;
        }
    }
    s.done()
}

fn pancake(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    for size in (2..=n).rev() {
        let mut m = 0;
        for k in 1..size {
            if s.lt(m, k) {
                m = k;
            }
        }
        if m != size - 1 {
            let (mut a, mut b) = (0, m);
            while a < b {
                s.swap(a, b);
                a += 1;
                b -= 1;
            }
            let (mut a, mut b) = (0, size - 1);
            while a < b {
                s.swap(a, b);
                a += 1;
                b -= 1;
            }
        }
    }
    s.done()
}

fn stooge_r(s: &mut S, lo: usize, hi: usize) {
    if s.lt(hi, lo) {
        s.swap(lo, hi);
    }
    if hi - lo + 1 > 2 {
        let t = (hi - lo + 1) / 3;
        stooge_r(s, lo, hi - t);
        stooge_r(s, lo + t, hi);
        stooge_r(s, lo, hi - t);
    }
}

fn stooge(i: &Input, t: &mut Tracer) -> Res {
    if i.nums.len() > 300 {
        return Err("stooge sort is O(n^2.71): limited to 300 items".into());
    }
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    if n > 1 {
        stooge_r(&mut s, 0, n - 1);
    }
    s.done()
}

fn bitonic(i: &Input, t: &mut Tracer) -> Res {
    // Pads to a power of two with +∞ and drops the padding at the end.
    let n0 = i.nums.len();
    let n = n0.max(1).next_power_of_two();
    let mut v = i.nums.clone();
    v.resize(n, f64::INFINITY);
    let mut s = S::new(&v, t);
    let mut k = 2;
    while k <= n {
        let mut j = k / 2;
        while j > 0 {
            for a in 0..n {
                let l = a ^ j;
                if l > a {
                    let up = a & k == 0;
                    if (up && s.lt(l, a)) || (!up && s.lt(a, l)) {
                        s.swap(a, l);
                    }
                }
            }
            j /= 2;
        }
        k *= 2;
    }
    s.v.truncate(n0);
    s.done()
}

fn oem_sort(i: &Input, t: &mut Tracer) -> Res {
    // Batcher's odd–even merge sort network (padded to a power of two).
    let n0 = i.nums.len();
    let n = n0.max(1).next_power_of_two();
    let mut v = i.nums.clone();
    v.resize(n, f64::INFINITY);
    let mut s = S::new(&v, t);
    let mut p = 1;
    while p < n {
        let mut k = p;
        while k >= 1 {
            let mut j = k % p;
            while j + k < n {
                for a in 0..k.min(n - j - k) {
                    if (a + j) / (p * 2) == (a + j + k) / (p * 2) && s.lt(a + j + k, a + j) {
                        s.swap(a + j, a + j + k);
                    }
                }
                j += 2 * k;
            }
            k /= 2;
        }
        p *= 2;
    }
    s.v.truncate(n0);
    s.done()
}

fn tree_sort(i: &Input, t: &mut Tracer) -> Res {
    // Unbalanced BST, in-order walk.
    let mut s = S::new(&i.nums, t);
    let v = s.v.clone();
    let mut l: Vec<Option<usize>> = vec![None; v.len()];
    let mut r: Vec<Option<usize>> = vec![None; v.len()];
    for k in 1..v.len() {
        let mut c = 0;
        loop {
            s.t.cmp();
            let next = if v[k] < v[c] { &mut l[c] } else { &mut r[c] };
            match *next {
                Some(x) => c = x,
                None => {
                    *next = Some(k);
                    break;
                }
            }
        }
    }
    let mut out = Vec::new();
    let mut st = Vec::new();
    let mut c = if v.is_empty() { None } else { Some(0) };
    while c.is_some() || !st.is_empty() {
        while let Some(x) = c {
            st.push(x);
            c = l[x];
        }
        let x = st.pop().unwrap();
        out.push(v[x]);
        c = r[x];
    }
    for (k, x) in out.into_iter().enumerate() {
        s.set(k, x);
    }
    s.done()
}

fn patience(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let v = s.v.clone();
    let mut piles: Vec<Vec<f64>> = Vec::new();
    for &x in &v {
        let (mut lo, mut hi) = (0, piles.len());
        while lo < hi {
            let m = (lo + hi) / 2;
            s.t.cmp();
            if *piles[m].last().unwrap() >= x {
                hi = m;
            } else {
                lo = m + 1;
            }
        }
        if lo == piles.len() {
            piles.push(vec![x]);
        } else {
            piles[lo].push(x);
        }
    }
    // k-way merge of the pile tops (smallest first).
    let mut k = 0;
    while piles.iter().any(|p| !p.is_empty()) {
        let mut best = None;
        for (pi, p) in piles.iter().enumerate() {
            if let Some(&x) = p.last() {
                s.t.cmp();
                if best.is_none_or(|(_, y)| x < y) {
                    best = Some((pi, x));
                }
            }
        }
        let (pi, x) = best.unwrap();
        piles[pi].pop();
        s.set(k, x);
        k += 1;
    }
    s.done()
}

fn strand(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let mut rest = s.v.clone();
    let mut out: Vec<f64> = Vec::new();
    while !rest.is_empty() {
        let mut strand = vec![rest.remove(0)];
        let mut k = 0;
        while k < rest.len() {
            s.t.cmp();
            if rest[k] >= *strand.last().unwrap() {
                strand.push(rest.remove(k));
            } else {
                k += 1;
            }
        }
        let mut m = Vec::with_capacity(out.len() + strand.len());
        let (mut a, mut b) = (0, 0);
        while a < out.len() && b < strand.len() {
            s.t.cmp();
            if strand[b] < out[a] {
                m.push(strand[b]);
                b += 1;
            } else {
                m.push(out[a]);
                a += 1;
            }
        }
        m.extend_from_slice(&out[a..]);
        m.extend_from_slice(&strand[b..]);
        out = m;
        for (k, &x) in out.iter().enumerate() {
            s.set(k, x);
        }
    }
    s.done()
}

fn bead(i: &Input, t: &mut Tracer) -> Res {
    let v = ints(&i.nums)?;
    if v.iter().any(|&x| x < 0) {
        return Err("bead sort needs non-negative whole numbers".into());
    }
    let mut s = S::new(&i.nums, t);
    let n = v.len();
    let mx = v.iter().copied().max().unwrap_or(0) as usize;
    if mx * n > 50_000_000 {
        return Err("too many beads".into());
    }
    // Beads fall: column j has as many beads as values > j.
    let mut cols = vec![0usize; mx];
    for &x in &v {
        for c in cols.iter_mut().take(x as usize) {
            *c += 1;
            s.t.op(1);
        }
    }
    for r in 0..n {
        // Row r (from the bottom) holds one bead per column with more than r beads.
        let cnt = cols.iter().filter(|&&c| c > r).count();
        s.t.op(mx as u64);
        s.set(n - 1 - r, cnt as f64);
    }
    s.done()
}

fn odd_even_transposition_merge(i: &Input, t: &mut Tracer) -> Res {
    // Exchange sort: compare every pair (i < j) and swap when out of order.
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    for a in 0..n {
        for b in a + 1..n {
            if s.lt(b, a) {
                s.swap(a, b);
            }
        }
    }
    s.done()
}

fn tournament(i: &Input, t: &mut Tracer) -> Res {
    let mut s = S::new(&i.nums, t);
    let n = s.v.len();
    if n == 0 {
        return s.done();
    }
    let v = s.v.clone();
    let m = n.next_power_of_two();
    // tree[m + k] = leaf k; internal nodes hold the index of the winner.
    let mut tree = vec![usize::MAX; 2 * m];
    for k in 0..n {
        tree[m + k] = k;
    }
    let mut alive = vec![true; n];
    let better = |a: usize, b: usize, alive: &[bool], t: &mut Tracer| -> usize {
        match (a != usize::MAX && alive[a], b != usize::MAX && alive[b]) {
            (true, true) => {
                t.cmp();
                if v[b] < v[a] {
                    b
                } else {
                    a
                }
            }
            (true, false) => a,
            (false, true) => b,
            _ => usize::MAX,
        }
    };
    for p in (1..m).rev() {
        tree[p] = better(tree[2 * p], tree[2 * p + 1], &alive, s.t);
    }
    for k in 0..n {
        let w = tree[1];
        s.set(k, v[w]);
        alive[w] = false;
        let mut p = (m + w) / 2;
        while p >= 1 {
            tree[p] = better(tree[2 * p], tree[2 * p + 1], &alive, s.t);
            p /= 2;
        }
    }
    s.done()
}

#[allow(clippy::explicit_counter_loop)]
fn library_sort(i: &Input, t: &mut Tracer) -> Res {
    // Gapped insertion sort with rebalancing after each doubling (Bender, Farach-Colton, Mosteiro).
    let mut s = S::new(&i.nums, t);
    let v = s.v.clone();
    let n = v.len();
    let mut slots: Vec<Option<f64>> = Vec::new();
    let mut placed = 0;
    let mut next_rebalance = 1;
    for &x in &v {
        if placed == next_rebalance || slots.is_empty() {
            let items: Vec<f64> = slots.iter().flatten().copied().collect();
            slots = vec![None; (items.len() + 1) * 2];
            for (k, y) in items.iter().enumerate() {
                slots[2 * k + 1] = Some(*y);
                s.t.write();
            }
            next_rebalance *= 2;
        }
        // Binary search over occupied slots for the first element > x.
        let occ: Vec<usize> = (0..slots.len()).filter(|&k| slots[k].is_some()).collect();
        let (mut lo, mut hi) = (0, occ.len());
        while lo < hi {
            let m = (lo + hi) / 2;
            s.t.cmp();
            if slots[occ[m]].unwrap() > x {
                hi = m;
            } else {
                lo = m + 1;
            }
        }
        let pos = if lo < occ.len() { occ[lo] } else { slots.len() };
        // Use a free slot just before pos if any, otherwise shift right to make room.
        let start = if lo == 0 { 0 } else { occ[lo - 1] + 1 };
        if let Some(f) = (start..pos).find(|&k| slots[k].is_none()) {
            slots[f] = Some(x);
        } else {
            let free = (pos..slots.len()).find(|&k| slots[k].is_none());
            match free {
                Some(f) => {
                    for k in (pos..f).rev() {
                        slots[k + 1] = slots[k];
                        s.t.write();
                    }
                    slots[pos] = Some(x);
                }
                None => {
                    slots.push(None);
                    for k in (pos..slots.len() - 1).rev() {
                        slots[k + 1] = slots[k];
                        s.t.write();
                    }
                    slots[pos] = Some(x);
                }
            }
        }
        placed += 1;
    }
    for (k, x) in slots.into_iter().flatten().enumerate() {
        if k < n {
            s.set(k, x);
        }
    }
    s.done()
}

// ---------- searching ----------

fn sorted_input(i: &Input) -> Vec<f64> {
    let mut v = i.nums.clone();
    v.sort_by(f64::total_cmp);
    v
}

fn found(t: &mut Tracer, v: &[f64], at: Option<usize>) -> Res {
    t.step(if at.is_some() { "found" } else { "not found" }, Frame::arr(v, &[], &at.into_iter().collect::<Vec<_>>()));
    Ok(obj! { "index" => at.map(Json::from).unwrap_or(Json::Null), "found" => at.is_some() })
}

fn probe(t: &mut Tracer, v: &[f64], k: usize, lo: usize, hi: usize) {
    t.cmp();
    t.lazy(|| format!("look at a[{k}] = {}", v[k]), || Frame::Array { v: v.to_vec(), hi: vec![k], sel: vec![], range: Some((lo, hi)) });
}

fn linear(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    for k in 0..v.len() {
        probe(t, v, k, 0, v.len());
        if v[k] == i.target {
            return found(t, v, Some(k));
        }
    }
    found(t, v, None)
}

fn sentinel(i: &Input, t: &mut Tracer) -> Res {
    let mut v = i.nums.clone();
    let n = v.len();
    v.push(i.target);
    let mut k = 0;
    loop {
        probe(t, &v, k, 0, n + 1);
        if v[k] == i.target {
            break;
        }
        k += 1;
    }
    v.pop();
    found(t, &v, (k < n).then_some(k))
}

/// The first index of target in sorted v (lower bound + check).
fn binary(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    let (mut lo, mut hi) = (0, v.len());
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        probe(t, &v, m, lo, hi);
        if v[m] < i.target {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    found(t, &v, (lo < v.len() && v[lo] == i.target).then_some(lo))
}

fn upper_bound(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    let (mut lo, mut hi) = (0, v.len());
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        probe(t, &v, m, lo, hi);
        if v[m] <= i.target {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    t.step("first index with a larger value", Frame::arr(&v, &[], &[lo.min(v.len().saturating_sub(1))]));
    Ok(obj! { "index" => lo })
}

fn lower_first(v: &[f64], x: f64, t: &mut Tracer, lo0: usize, hi0: usize) -> Option<usize> {
    let (mut lo, mut hi) = (lo0, hi0);
    while lo < hi {
        let m = lo + (hi - lo) / 2;
        probe(t, v, m, lo, hi);
        if v[m] < x {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    (lo < v.len() && v[lo] == x).then_some(lo)
}

fn interpolation(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    let x = i.target;
    let (mut lo, mut hi) = (0usize, v.len().saturating_sub(1));
    while !v.is_empty() && lo <= hi && x >= v[lo] && x <= v[hi] {
        let k = if v[hi] == v[lo] { lo } else { lo + (((x - v[lo]) / (v[hi] - v[lo])) * (hi - lo) as f64) as usize };
        probe(t, &v, k, lo, hi + 1);
        if v[k] == x {
            // Move to the first equal one.
            let mut k = k;
            while k > 0 && v[k - 1] == x {
                k -= 1;
            }
            return found(t, &v, Some(k));
        }
        if v[k] < x {
            lo = k + 1;
        } else {
            if k == 0 {
                break;
            }
            hi = k - 1;
        }
    }
    found(t, &v, None)
}

fn exponential(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    if v.is_empty() {
        return found(t, &v, None);
    }
    let mut b = 1;
    while b < v.len() && {
        probe(t, &v, b, 0, v.len());
        v[b] < i.target
    } {
        b *= 2;
    }
    let r = lower_first(&v, i.target, t, b / 2, (b + 1).min(v.len()));
    found(t, &v, r)
}

fn jump(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    let n = v.len();
    let step = (n as f64).sqrt().max(1.0) as usize;
    let mut prev = 0;
    let mut cur = step.min(n);
    while cur < n && {
        probe(t, &v, cur - 1, prev, n);
        v[cur - 1] < i.target
    } {
        prev = cur;
        cur = (cur + step).min(n);
    }
    for k in prev..cur.min(n) {
        probe(t, &v, k, prev, cur);
        if v[k] == i.target {
            return found(t, &v, Some(k));
        }
        if v[k] > i.target {
            break;
        }
    }
    found(t, &v, None)
}

fn fibonacci_search(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    let n = v.len();
    let (mut f2, mut f1) = (0usize, 1usize);
    let mut f = f1 + f2;
    while f < n {
        f2 = f1;
        f1 = f;
        f = f1 + f2;
    }
    let mut off: isize = -1;
    while f > 1 {
        let k = ((off + f2 as isize) as usize).min(n.saturating_sub(1));
        probe(t, &v, k, 0, n);
        if v[k] < i.target {
            f = f1;
            f1 = f2;
            f2 = f - f1;
            off = k as isize;
        } else if v[k] > i.target {
            f = f2;
            f1 -= f2;
            f2 = f - f1;
        } else {
            let mut k = k;
            while k > 0 && v[k - 1] == i.target {
                k -= 1;
            }
            return found(t, &v, Some(k));
        }
    }
    let k = (off + 1) as usize;
    if f1 == 1 && k < n && v[k] == i.target {
        return found(t, &v, Some(k));
    }
    found(t, &v, None)
}

fn ternary_search_sorted(i: &Input, t: &mut Tracer) -> Res {
    let v = sorted_input(i);
    let (mut lo, mut hi) = (0usize, v.len());
    while hi - lo > 2 {
        let m1 = lo + (hi - lo) / 3;
        let m2 = hi - 1 - (hi - lo) / 3;
        probe(t, &v, m1, lo, hi);
        probe(t, &v, m2, lo, hi);
        if v[m1] >= i.target {
            hi = m1 + 1;
        } else if v[m2] < i.target {
            lo = m2 + 1;
        } else {
            lo = m1 + 1;
            hi = m2 + 1;
        }
    }
    for k in lo..hi {
        probe(t, &v, k, lo, hi);
        if v[k] == i.target {
            return found(t, &v, Some(k));
        }
    }
    found(t, &v, None)
}

fn meta_binary(i: &Input, t: &mut Tracer) -> Res {
    // One-sided binary search: builds the index bit by bit (largest index with a[k] < x, then +1).
    let v = sorted_input(i);
    let n = v.len();
    if n == 0 {
        return found(t, &v, None);
    }
    let mut pos: isize = -1;
    let mut bit = n.next_power_of_two();
    while bit > 0 {
        let k = pos + bit as isize;
        if (k as usize) < n {
            probe(t, &v, k as usize, 0, n);
            if v[k as usize] < i.target {
                pos = k;
            }
        }
        bit >>= 1;
    }
    let r = (pos + 1) as usize;
    found(t, &v, (r < n && v[r] == i.target).then_some(r))
}

fn peak_find(i: &Input, t: &mut Tracer) -> Res {
    // A local maximum by binary search on the slope.
    let v = &i.nums;
    if v.is_empty() {
        return Err("empty".into());
    }
    let (mut lo, mut hi) = (0, v.len() - 1);
    while lo < hi {
        let m = (lo + hi) / 2;
        probe(t, v, m, lo, hi + 1);
        if v[m] < v[m + 1] {
            lo = m + 1;
        } else {
            hi = m;
        }
    }
    t.step("peak", Frame::arr(v, &[], &[lo]));
    Ok(obj! { "index" => lo, "value" => v[lo] })
}

// ---------- selection ----------

fn kth_out(t: &mut Tracer, v: &[f64], k: usize, x: f64) -> Res {
    t.step(format!("element of rank {k}"), Frame::arr(v, &[], &[k.min(v.len().saturating_sub(1))]));
    Ok(obj! { "value" => x, "k" => k })
}

fn rank(i: &Input) -> Result<usize, String> {
    if i.nums.is_empty() {
        return Err("empty input".into());
    }
    Ok(i.k.min(i.nums.len() - 1))
}

fn quickselect(i: &Input, t: &mut Tracer) -> Res {
    let k = rank(i)?;
    let mut s = S::new(&i.nums, t);
    let (mut lo, mut hi) = (0usize, s.v.len() - 1);
    while lo < hi {
        s.range(lo, hi + 1, "partition");
        let p = lomuto(&mut s, lo, hi);
        if p == k {
            break;
        } else if p < k {
            lo = p + 1;
        } else {
            hi = p - 1;
        }
    }
    let x = s.v[k];
    let v = s.v.clone();
    kth_out(s.t, &v, k, x)
}

fn mom_select(v: &mut [f64], k: usize, t: &mut Tracer) -> f64 {
    if v.len() <= 5 {
        let mut w = v.to_vec();
        for a in 1..w.len() {
            let mut j = a;
            while j > 0 && {
                t.cmp();
                w[j] < w[j - 1]
            } {
                w.swap(j, j - 1);
                j -= 1;
            }
        }
        return w[k];
    }
    let mut meds: Vec<f64> = v
        .chunks(5)
        .map(|c| {
            let mut c = c.to_vec();
            c.sort_by(f64::total_cmp);
            t.op(c.len() as u64 * 2);
            c[c.len() / 2]
        })
        .collect();
    let ml = meds.len();
    let pivot = mom_select(&mut meds, ml / 2, t);
    let lo: Vec<f64> = v.iter().copied().filter(|&x| x < pivot).collect();
    let eq = v.iter().filter(|&&x| x == pivot).count();
    let mut hi: Vec<f64> = v.iter().copied().filter(|&x| x > pivot).collect();
    t.op(v.len() as u64);
    t.lazy(|| format!("pivot {pivot}"), || Frame::arr(v, &[], &[]));
    if k < lo.len() {
        let mut lo = lo;
        mom_select(&mut lo, k, t)
    } else if k < lo.len() + eq {
        pivot
    } else {
        let kk = k - lo.len() - eq;
        mom_select(&mut hi, kk, t)
    }
}

fn median_of_medians(i: &Input, t: &mut Tracer) -> Res {
    let k = rank(i)?;
    let mut v = i.nums.clone();
    t.step("input", Frame::arr(&v, &[], &[]));
    let x = mom_select(&mut v, k, t);
    let mut s = i.nums.clone();
    s.sort_by(f64::total_cmp);
    kth_out(t, &s, k, x)
}

fn heap_select(i: &Input, t: &mut Tracer) -> Res {
    // k+1 smallest with a max-heap of size k+1.
    let k = rank(i)?;
    let mut h: std::collections::BinaryHeap<OrdF> = std::collections::BinaryHeap::new();
    for &x in &i.nums {
        t.cmp();
        if h.len() <= k {
            h.push(OrdF(x));
        } else if x < h.peek().unwrap().0 {
            h.pop();
            h.push(OrdF(x));
        }
        t.lazy(|| format!("heap of the {} smallest", h.len()), || Frame::arr(&h.iter().map(|o| o.0).collect::<Vec<_>>(), &[0], &[]));
    }
    let x = h.peek().unwrap().0;
    kth_out(t, &sorted_input(i), k, x)
}

#[derive(PartialEq, PartialOrd, Clone, Copy, Debug)]
pub struct OrdF(pub f64);
impl Eq for OrdF {}
#[allow(clippy::derive_ord_xor_partial_ord)]
impl Ord for OrdF {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

fn floyd_rivest(i: &Input, t: &mut Tracer) -> Res {
    let k = rank(i)?;
    let mut s = S::new(&i.nums, t);
    fn sel(s: &mut S, mut left: usize, mut right: usize, k: usize) {
        while right > left {
            if right - left > 600 {
                let n = (right - left + 1) as f64;
                let ii = (k - left + 1) as f64;
                let z = n.ln();
                let sz = 0.5 * (2.0 * z / 3.0).exp();
                let sd = 0.5 * (z * sz * (n - sz) / n).sqrt() * if ii - n / 2.0 < 0.0 { -1.0 } else { 1.0 };
                let nl = (k as f64 - ii * sz / n + sd).max(left as f64) as usize;
                let nr = (k as f64 + (n - ii) * sz / n + sd).min(right as f64) as usize;
                sel(s, nl, nr, k);
            }
            let x = s.get(k);
            let (mut a, mut b) = (left, right);
            s.swap(left, k);
            if s.gtv(right, x) {
                s.swap(right, left);
            }
            while a < b {
                s.swap(a, b);
                a += 1;
                b -= 1;
                while s.ltv(a, x) {
                    a += 1;
                }
                while s.gtv(b, x) {
                    b -= 1;
                }
            }
            if s.v[left] == x {
                s.swap(left, b);
            } else {
                b += 1;
                s.swap(b, right);
            }
            if b <= k {
                left = b + 1;
            }
            if k <= b {
                if b == 0 {
                    break;
                }
                right = b - 1;
            }
        }
    }
    let n = s.v.len();
    sel(&mut s, 0, n - 1, k);
    let x = s.v[k];
    let v = s.v.clone();
    kth_out(s.t, &v, k, x)
}

fn min_max(i: &Input, t: &mut Tracer) -> Res {
    // Pairs: 3n/2 comparisons.
    let v = &i.nums;
    if v.is_empty() {
        return Err("empty input".into());
    }
    let (mut mn, mut mx) = (0, 0);
    let mut k = if v.len() % 2 == 0 {
        t.cmp();
        if v[1] < v[0] {
            mn = 1;
        } else {
            mx = 1;
        }
        2
    } else {
        1
    };
    while k + 1 < v.len() {
        t.cmp();
        let (a, b) = if v[k] < v[k + 1] { (k, k + 1) } else { (k + 1, k) };
        t.cmp();
        if v[a] < v[mn] {
            mn = a;
        }
        t.cmp();
        if v[b] > v[mx] {
            mx = b;
        }
        t.lazy(|| "pair".into(), || Frame::arr(v, &[k, k + 1], &[mn, mx]));
        k += 2;
    }
    Ok(obj! { "min" => v[mn], "max" => v[mx] })
}

fn majority(i: &Input, t: &mut Tracer) -> Res {
    // Boyer–Moore voting, then a check pass.
    let v = &i.nums;
    let (mut cand, mut cnt) = (f64::NAN, 0usize);
    for (k, &x) in v.iter().enumerate() {
        t.cmp();
        if cnt == 0 {
            cand = x;
            cnt = 1;
        } else if x == cand {
            cnt += 1;
        } else {
            cnt -= 1;
        }
        t.lazy(|| format!("candidate {cand}, count {cnt}"), || Frame::arr(v, &[k], &[]));
    }
    let c = v.iter().filter(|&&x| x == cand).count();
    t.op(v.len() as u64);
    Ok(obj! { "majority" => if c * 2 > v.len() { Json::from(cand) } else { Json::Null } })
}

fn second_largest(i: &Input, t: &mut Tracer) -> Res {
    // Tournament: n + ⌈log n⌉ − 2 comparisons.
    let v = &i.nums;
    if v.len() < 2 {
        return Err("needs two numbers".into());
    }
    let mut round: Vec<(f64, Vec<f64>)> = v.iter().map(|&x| (x, Vec::new())).collect();
    while round.len() > 1 {
        let mut next = Vec::new();
        for c in round.chunks(2) {
            if c.len() == 2 {
                t.cmp();
                let (w, l) = if c[0].0 >= c[1].0 { (c[0].clone(), c[1].0) } else { (c[1].clone(), c[0].0) };
                let mut w = w;
                w.1.push(l);
                next.push(w);
            } else {
                next.push(c[0].clone());
            }
        }
        round = next;
        t.lazy(|| "next round".into(), || Frame::arr(&round.iter().map(|r| r.0).collect::<Vec<_>>(), &[], &[]));
    }
    let (best, beaten) = &round[0];
    let mut second = beaten[0];
    for &x in &beaten[1..] {
        t.cmp();
        if x > second {
            second = x;
        }
    }
    Ok(obj! { "max" => *best, "second" => second })
}

pub fn entries() -> Vec<Entry> {
    let s = |id: &str, name: &str, time: &str, space: &str, f| e(id, name, "sorting", "sort", Array, Nums, time, space, f);
    let q = |id: &str, name: &str, time: &str, f| e(id, name, "searching", "search", Array, Nums, time, "1", f);
    let k = |id: &str, name: &str, time: &str, f| e(id, name, "selection", "k-th smallest", Array, Nums, time, "1", f);
    vec![
        s("bubble-sort", "Bubble sort", "n^2", "1", bubble).worst("n^2").about("Walks along the list again and again, swapping neighbours that are in the wrong order, until no swap is needed. | Each pass bubbles the largest unsorted value to the end; a pass without swaps stops early. | Stable, in place, adaptive (O(n) on sorted input).").refs("Knuth, TAOCP vol. 3, §5.2.2").related("cocktail-sort,insertion-sort,comb-sort").eq(r"C(n)=\sum_{i=1}^{n-1}(n-i)=\frac{n(n-1)}{2}"),
        s("cocktail-sort", "Cocktail shaker sort", "n^2", "1", cocktail).alias("bidirectional bubble sort, shaker sort").about("Bubble sort that sweeps forwards and then backwards. | Alternating directions moves small values ('turtles') to the front quickly. | Stable, in place.").refs("Knuth, TAOCP vol. 3, §5.2.2").related("bubble-sort"),
        s("selection-sort", "Selection sort", "n^2", "1", selection).about("Finds the smallest remaining value and puts it next in line. | n−1 passes, each scanning the unsorted rest for its minimum and swapping it into place. | Always n(n−1)/2 comparisons, at most n−1 swaps; not stable.").refs("Knuth, TAOCP vol. 3, §5.2.3").related("heap-sort,double-selection-sort").eq(r"C(n)=\frac{n(n-1)}{2},\quad S(n)\le n-1"),
        s("double-selection-sort", "Double selection sort", "n^2", "1", double_selection).about("Selection sort that finds both the smallest and largest value in each pass. | Places the minimum at the front and maximum at the back of the unsorted window. | Halves the number of passes, not the comparisons.").refs("Knuth, TAOCP vol. 3, §5.2.3").related("selection-sort"),
        s("insertion-sort", "Insertion sort", "n^2", "1", insertion).about("Takes each value and slides it left until it sits among smaller values, like sorting cards in your hand. | The prefix is always sorted; each new value is swapped back past every larger one. | Stable, adaptive: O(n + inversions).").refs("Knuth, TAOCP vol. 3, §5.2.1").related("binary-insertion-sort,shell-sort,timsort").eq(r"C(n)=n-1+I,\quad \mathbb{E}[I]=\frac{n(n-1)}{4}"),
        s("binary-insertion-sort", "Binary insertion sort", "n^2", "1", binary_insertion).about("Insertion sort that finds each value's place by binary search. | O(n log n) comparisons but still O(n²) moves. | Stable (searches past equal keys).").refs("Knuth, TAOCP vol. 3, §5.2.1").related("insertion-sort"),
        s("gnome-sort", "Gnome sort", "n^2", "1", gnome).alias("stupid sort").about("A garden gnome steps forward when two pots are in order and swaps and steps back when not. | Insertion sort written with one index. | Stable, in place.").refs("Sarbazi-Azad, 2000").related("insertion-sort"),
        s("shell-sort", "Shell sort (n/2 gaps)", "n^2", "1", shell).about("Insertion sort on values far apart first, then closer, then neighbours. | Gaps n/2, n/4, …, 1 (Shell's original sequence). | Worst O(n²) for this sequence.").refs("Shell, CACM 2(7), 1959").related("shell-sort-knuth,shell-sort-ciura,insertion-sort"),
        s("shell-sort-knuth", "Shell sort (Knuth gaps)", "n^1.5", "1", shell_knuth).about("Shell sort with gaps 1, 4, 13, 40, … | Gaps h = 3h+1. | Worst O(n^{3/2}).").refs("Knuth, TAOCP vol. 3, §5.2.1").related("shell-sort"),
        s("shell-sort-ciura", "Shell sort (Ciura gaps)", "n^1.3", "1", shell_ciura).about("Shell sort with Ciura's experimentally best gaps 1, 4, 10, 23, 57, 132, 301, 701. | Extended by ×2.25. | No proven bound; among the fastest gap sequences in practice.").refs("Ciura, FCT 2001").related("shell-sort"),
        s("shell-sort-hibbard", "Shell sort (Hibbard gaps)", "n^1.5", "1", shell_hibbard).about("Shell sort with gaps 2^k − 1. | Gaps 1, 3, 7, 15, … | Worst Θ(n^{3/2}).").refs("Hibbard, CACM 6(5), 1963").related("shell-sort"),
        s("shell-sort-sedgewick", "Shell sort (Sedgewick gaps)", "n^1.33", "1", shell_sedgewick).about("Shell sort with gaps 4^k + 3·2^(k−1) + 1. | Gaps 1, 8, 23, 77, 281, … | Worst O(n^{4/3}).").refs("Sedgewick, J. Algorithms 7, 1986").related("shell-sort"),
        s("comb-sort", "Comb sort", "n^2", "1", comb).about("Bubble sort over a gap that shrinks by 1.3 each pass. | Removes turtles early, ends as bubble sort with gap 1. | Average about n log n in practice; worst n².").refs("Dobosiewicz, IPL 1980; Lacey & Box, Byte 1991").related("bubble-sort"),
        s("odd-even-sort", "Odd–even transposition sort", "n^2", "1", odd_even).alias("brick sort").about("Compares odd pairs, then even pairs, until nothing moves. | A parallel-friendly bubble sort: n rounds sort n values. | O(n) rounds on n processors.").refs("Habermann, 1972").related("bubble-sort,bitonic-sort"),
        s("merge-sort", "Merge sort (top-down)", "n log n", "n", merge_sort).about("Splits the list in halves, sorts each half, and merges the two sorted halves. | Recursion to single items, then merging with a buffer. | Stable, Θ(n log n) always; T(n) = 2T(n/2) + n.").refs("von Neumann, 1945; Knuth, TAOCP vol. 3, §5.2.4").related("merge-sort-bottom-up,natural-merge-sort,timsort").eq(r"T(n)=2T\left(\frac{n}{2}\right)+n=n\log_2 n"),
        s("merge-sort-bottom-up", "Merge sort (bottom-up)", "n log n", "n", merge_bu).about("Merges runs of 1, then 2, then 4 … without recursion. | Iterative width doubling. | Stable, Θ(n log n).").refs("Knuth, TAOCP vol. 3, §5.2.4").related("merge-sort"),
        s("natural-merge-sort", "Natural merge sort", "n log n", "n", natural_merge).about("Finds runs that are already sorted and merges them. | Adapts to existing order: one pass on sorted input. | O(n log r) for r runs.").refs("Knuth, TAOCP vol. 3, §5.2.4").related("merge-sort,timsort"),
        s("quick-sort", "Quicksort (Lomuto)", "n log n", "log n", quick_lomuto).worst("n^2").alias("quicksort").about("Picks a pivot, puts smaller values left and larger right, and sorts both sides. | Lomuto partition with the last element as pivot. | Average 1.39 n log₂ n comparisons; O(n²) on sorted input with this pivot.").refs("Hoare, Computer Journal 5(1), 1962").related("quick-sort-hoare,quick-sort-median3,quick-sort-3way,introsort").eq(r"C(n)=n-1+\frac{2}{n}\sum_{k=0}^{n-1}C(k)\approx 2n\ln n"),
        s("quick-sort-hoare", "Quicksort (Hoare partition)", "n log n", "log n", quick_hoare).worst("n^2").about("Quicksort with Hoare's two-pointer partition around the middle value. | Pointers move inward and swap out-of-place pairs. | About 3× fewer swaps than Lomuto.").refs("Hoare, 1962").related("quick-sort"),
        s("quick-sort-median3", "Quicksort (median of three)", "n log n", "log n", quick_median3).worst("n^2").about("Quicksort choosing the median of first, middle and last as the pivot. | Avoids the sorted-input worst case. | ~1.19 n log₂ n comparisons on average.").refs("Singleton, CACM 1969").related("quick-sort"),
        s("quick-sort-3way", "Quicksort (3-way, Dijkstra)", "n log n", "log n", quick_3way).worst("n^2").about("Quicksort that keeps values equal to the pivot in the middle. | Dutch national flag partition: <, =, >. | Linear on inputs with few distinct keys.").refs("Bentley & McIlroy, 1993; Dijkstra").related("quick-sort"),
        s("quick-sort-dual-pivot", "Dual-pivot quicksort (Yaroslavskiy)", "n log n", "log n", quick_dual).worst("n^2").about("Quicksort with two pivots splitting into three parts. | Used by Java's Arrays.sort for primitives. | ~1.9 n ln n comparisons, fewer cache misses.").refs("Yaroslavskiy, 2009").related("quick-sort"),
        s("heap-sort", "Heapsort", "n log n", "1", heap_sort).about("Builds a max-heap, then repeatedly moves the top to the end. | Floyd's bottom-up heap construction in O(n), then n sift-downs. | In place, Θ(n log n), not stable.").refs("Williams, CACM 7(6), 1964; Floyd, 1964").related("binary-heap,selection-sort,introsort").eq(r"T(n)=O(n)+\sum_{k=1}^{n}O(\log k)=O(n\log n)"),
        s("introsort", "Introsort", "n log n", "log n", introsort).about("Quicksort that switches to heapsort when recursion goes too deep and to insertion sort for small parts. | Depth limit 2⌊log₂ n⌋. | Worst O(n log n); the basis of C++ std::sort.").refs("Musser, Software P&E 27(8), 1997").related("quick-sort,heap-sort,insertion-sort"),
        s("timsort", "Timsort (simplified, no galloping)", "n log n", "n", timsort).about("Finds natural runs, extends short ones with insertion sort, and merges them keeping a balanced stack. | Minimum run 32–64, stack invariants A > B + C and B > C. Galloping mode is left out here. | Stable, O(n) on sorted input.").refs("Peters, listsort.txt, 2002").related("natural-merge-sort,insertion-sort"),
        s("counting-sort", "Counting sort", "n + k", "k", counting).about("Counts how many times each value occurs, then writes them out in order. | Needs small whole numbers (k = range). | Θ(n + k), stable in the textbook prefix-sum form.").refs("Seward, MIT thesis, 1954").related("radix-sort-lsd,pigeonhole-sort,bucket-sort").eq(r"T(n,k)=\Theta(n+k)"),
        s("pigeonhole-sort", "Pigeonhole sort", "n + k", "n + k", pigeonhole).about("Puts each value in its own hole, then reads the holes in order. | One list per possible value. | Θ(n + k).").refs("Black, NIST DADS").related("counting-sort"),
        s("radix-sort-lsd", "Radix sort (LSD)", "d n", "n", radix_lsd).alias("radix sort").about("Sorts by the last digit, then the next, keeping order each time. | Stable bucket passes per decimal digit (d digits). | Θ(d(n + 10)).").refs("Hollerith tabulator; Knuth, TAOCP vol. 3, §5.2.5").related("radix-sort-msd,counting-sort"),
        s("radix-sort-msd", "Radix sort (MSD)", "d n", "n", radix_msd).about("Sorts by the first digit, then sorts inside each group by the next. | Recursive buckets from the most significant digit. | Θ(d n); can stop early on distinct prefixes.").refs("Knuth, TAOCP vol. 3, §5.2.5").related("radix-sort-lsd"),
        s("bucket-sort", "Bucket sort", "n", "n", bucket).worst("n^2").about("Spreads values into buckets by size, sorts each bucket, and joins them. | √n buckets with insertion sort inside. | O(n) expected for uniform data.").refs("CLRS §8.4").related("counting-sort,insertion-sort"),
        s("cycle-sort", "Cycle sort", "n^2", "1", cycle_sort).about("Moves every value straight to its final place, following cycles. | Counts smaller values to find the position. | Minimal number of writes (each value written at most once).").refs("Haddon, 1990").related("selection-sort"),
        s("pancake-sort", "Pancake sort", "n^2", "1", pancake).about("Only allowed move: flip the top part of the stack. Bring the biggest to the top, then flip it to the bottom. | At most 2n − 3 flips. | Each flip counted as its swaps.").refs("Gates & Papadimitriou, 1979").related("selection-sort"),
        s("stooge-sort", "Stooge sort", "n^2.71", "log n", stooge).about("Sorts the first two thirds, the last two thirds, then the first two thirds again. | A deliberately slow recursive sort. | T(n) = 3T(2n/3) + 1 = O(n^{log 3 / log 1.5}).").refs("CLRS problem 7-3").related("merge-sort").eq(r"T(n)=3T\left(\frac{2n}{3}\right)+1=O(n^{\log_{1.5}3})"),
        s("bitonic-sort", "Bitonic sort", "n log^2 n", "1", bitonic).about("A sorting network: builds rising-and-falling sequences and merges them. | Fixed compare-exchange pattern, padded to a power of two. | O(log² n) parallel depth.").refs("Batcher, AFIPS 1968").related("odd-even-merge-sort,odd-even-sort"),
        s("odd-even-merge-sort", "Batcher odd–even merge sort", "n log^2 n", "1", oem_sort).about("A sorting network of odd–even merges. | Fixed comparators, padded to a power of two. | O(n log² n) comparators, depth O(log² n).").refs("Batcher, AFIPS 1968").related("bitonic-sort"),
        s("tree-sort", "Tree sort", "n log n", "n", tree_sort).worst("n^2").about("Inserts every value into a binary search tree and reads it in order. | Unbalanced BST here. | O(n²) on sorted input.").refs("Knuth, TAOCP vol. 3, §6.2.2").related("bst,avl-tree").eq(""),
        s("patience-sort", "Patience sort", "n log n", "n", patience).about("Deals values onto piles like the patience card game, then merges the pile tops. | Binary search for the leftmost pile whose top is ≥ x. | The number of piles is the longest increasing subsequence.").refs("Mallows, 1963; Aldous & Diaconis, 1999").related("lis-nlogn"),
        s("strand-sort", "Strand sort", "n^2", "n", strand).about("Pulls out an increasing strand, merges it into the result, repeats. | Good when data has long increasing runs. | O(n²) worst.").refs("Black, NIST DADS").related("merge-sort"),
        s("bead-sort", "Bead sort (gravity sort)", "n s", "n s", bead).about("Beads on rods fall under gravity; the rows become sorted. | Simulated by counting beads per column (s = largest value). | Needs non-negative whole numbers.").refs("Arulanandham, Calude & Dinneen, 2002").related("counting-sort"),
        s("exchange-sort", "Exchange sort", "n^2", "1", odd_even_transposition_merge).about("Compares every pair and swaps when out of order. | For each i, compares with every later j. | Always n(n−1)/2 comparisons.").refs("Knuth, TAOCP vol. 3").related("selection-sort,bubble-sort"),
        s("tournament-sort", "Tournament sort", "n log n", "n", tournament).about("A knockout tournament picks the smallest; replay only its path to find the next. | Winner tree over the leaves. | n log n comparisons.").refs("Knuth, TAOCP vol. 3, §5.2.3").related("heap-sort"),
        s("library-sort", "Library sort (gapped insertion)", "n log n", "n", library_sort).worst("n^2").about("Insertion sort that leaves gaps like a library shelf, so few books must move. | Gaps rebalanced at each doubling. | O(n log n) with high probability.").refs("Bender, Farach-Colton & Mosteiro, 2006").related("insertion-sort"),
        q("linear-search", "Linear search", "n", linear).about("Looks at every item until it finds the target. | Works on unsorted data. | n comparisons in the worst case.").refs("Knuth, TAOCP vol. 3, §6.1").related("sentinel-search,binary-search"),
        q("sentinel-search", "Sentinel linear search", "n", sentinel).about("Linear search that places the target at the end so the loop needs no bounds check. | One comparison per item instead of two. | Same O(n).").refs("Knuth, TAOCP vol. 3, Algorithm 6.1Q").related("linear-search"),
        e("binary-search", "Binary search", "searching", "search sorted", Array, Nums, "log n", "1", binary).about("Halves the search range at each look: like finding a word in a dictionary. | Lower-bound form: returns the first position of the target in sorted data. | ⌊log₂ n⌋ + 1 comparisons.").refs("Knuth, TAOCP vol. 3, §6.2.1").related("interpolation-search,exponential-search,upper-bound").eq(r"T(n)=T\left(\frac{n}{2}\right)+1=\lceil\log_2(n+1)\rceil"),
        e("upper-bound", "Upper bound (binary search)", "searching", "insertion point", Array, Nums, "log n", "1", upper_bound).about("Finds where the target would be inserted after equal values. | First index with a value greater than the target. | ⌈log₂ n⌉ comparisons.").refs("C++ std::upper_bound").related("binary-search"),
        e("interpolation-search", "Interpolation search", "searching", "search sorted", Array, Nums, "log log n", "1", interpolation).worst("n").about("Guesses the position from the value, like opening a phone book near 'S' for Smith. | Linear interpolation between the ends. | O(log log n) on uniform data.").refs("Peterson, IBM J. 1957; Perl, Itai & Avni, 1978").related("binary-search"),
        e("exponential-search", "Exponential search", "searching", "search sorted", Array, Nums, "log n", "1", exponential).about("Doubles a step until it passes the target, then binary searches. | Good for unbounded lists. | O(log i) for the target at i.").refs("Bentley & Yao, IPL 1976").related("binary-search"),
        e("jump-search", "Jump search", "searching", "search sorted", Array, Nums, "sqrt n", "1", jump).about("Jumps ahead √n at a time, then walks back linearly. | Block search. | O(√n).").refs("Shneiderman, 1978").related("binary-search,linear-search"),
        e("fibonacci-search", "Fibonacci search", "searching", "search sorted", Array, Nums, "log n", "1", fibonacci_search).about("Splits the range by Fibonacci numbers instead of halves. | Uses only addition and subtraction to find split points. | O(log n).").refs("Kiefer, 1953; Ferguson, CACM 1960").related("binary-search,golden-section"),
        e("ternary-search-sorted", "Ternary search (sorted array)", "searching", "search sorted", Array, Nums, "log n", "1", ternary_search_sorted).about("Splits the sorted range in three each step. | Two probes per step. | More comparisons than binary search (2 log₃ n).").refs("CLRS exercises").related("binary-search"),
        e("meta-binary-search", "Meta binary search", "searching", "search sorted", Array, Nums, "log n", "1", meta_binary).alias("one-sided binary search").about("Builds the answer's index one bit at a time, from the highest bit. | Branch-friendly binary search. | ⌈log₂ n⌉ probes.").refs("Skiena, The Algorithm Design Manual").related("binary-search"),
        e("peak-finding", "Peak finding (1-D)", "searching", "local maximum", Array, Nums, "log n", "1", peak_find).about("Finds a value not smaller than its neighbours by walking uphill with halving steps. | Binary search on the slope. | O(log n).").refs("MIT 6.006 lecture 1").related("binary-search"),
        k("quickselect", "Quickselect", "n", quickselect).worst("n^2").alias("Hoare's selection").about("Finds the k-th smallest by partitioning like quicksort but only following the side that holds k. | Lomuto partition. | Expected linear; O(n²) worst.").refs("Hoare, CACM 4(7), 1961").related("median-of-medians,floyd-rivest,quick-sort").eq(r"\mathbb{E}[C(n)]\le 4n"),
        k("median-of-medians", "Median of medians (BFPRT)", "n", median_of_medians).about("Chooses a guaranteed-good pivot: the median of the medians of groups of five. | Recurse on the side that holds k. | Worst-case linear: T(n) ≤ T(n/5) + T(7n/10) + O(n).").refs("Blum, Floyd, Pratt, Rivest & Tarjan, JCSS 7, 1973").related("quickselect").eq(r"T(n)\le T\left(\frac{n}{5}\right)+T\left(\frac{7n}{10}\right)+cn"),
        k("heap-select", "Heap select", "n log k", heap_select).about("Keeps the k+1 smallest values seen so far in a max-heap. | Replace the top whenever a smaller value comes. | O(n log k).").refs("Knuth, TAOCP vol. 3, §5.3.3").related("quickselect,binary-heap"),
        k("floyd-rivest", "Floyd–Rivest selection", "n", floyd_rivest).worst("n^2").about("Quickselect that first narrows the range around k with a sample. | Recursion on a sample picks two tight pivots. | n + min(k, n−k) + o(n) comparisons expected.").refs("Floyd & Rivest, CACM 18(3), 1975").related("quickselect"),
        e("min-max-pairs", "Simultaneous min and max", "selection", "minimum and maximum", Array, Nums, "n", "1", min_max).about("Finds the smallest and largest together by comparing values in pairs. | Smaller of the pair against the min, larger against the max. | ⌈3n/2⌉ − 2 comparisons (optimal).").refs("Pohl, CACM 1972").related("second-largest"),
        e("majority-vote", "Boyer–Moore majority vote", "selection", "majority element", Array, Nums, "n", "1", majority).about("Finds a value that appears more than half the time with a counter that goes up and down. | One candidate and a count, then a checking pass. | O(n) time, O(1) space.").refs("Boyer & Moore, 1981").related("min-max-pairs"),
        e("second-largest", "Second largest (tournament)", "selection", "second largest", Array, Nums, "n", "n", second_largest).about("Holds a knockout tournament; the second best lost directly to the winner. | Only the log n values the winner beat are checked. | n + ⌈log₂ n⌉ − 2 comparisons (optimal).").refs("Kislitsyn, 1964; Knuth, TAOCP vol. 3, §5.3.3").related("min-max-pairs"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{run, Input, Registry, Rng};
    use modeldive_core::Json;

    fn vals(j: &Json, k: &str) -> Vec<f64> {
        j.get(k).and_then(Json::as_array).unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    }

    #[test]
    fn every_sort_sorts() {
        let r = Registry::load(None);
        let sorts = r.problem("sort");
        assert!(sorts.len() >= 40, "{}", sorts.len());
        let mut g = Rng(3);
        for case in 0..40 {
            let n = [0, 1, 2, 3, 5, 8, 17, 31, 64, 100][case % 10];
            let v: Vec<f64> = (0..n).map(|_| (g.below(if case % 3 == 0 { 4 } else { 200 })) as f64).collect();
            let mut want = v.clone();
            want.sort_by(f64::total_cmp);
            for x in &sorts {
                let out = run(x, &Input::nums(&v), 50);
                let got = vals(out.out.as_ref().unwrap_or_else(|e| panic!("{}: {e}", x.id)), "sorted");
                assert_eq!(got, want, "{} on {v:?}", x.id);
            }
        }
    }

    #[test]
    fn searches_find_the_first_index() {
        let r = Registry::load(None);
        let mut xs = r.problem("search");
        xs.extend(r.problem("search sorted"));
        assert!(xs.len() >= 9);
        let mut g = Rng(5);
        for case in 0..60 {
            let n = case % 23 + 1;
            let mut v: Vec<f64> = (0..n).map(|_| g.below(30) as f64).collect();
            v.sort_by(f64::total_cmp);
            let target = g.below(32) as f64;
            let want = v.iter().position(|&x| x == target);
            for x in &xs {
                let mut i = Input::nums(&v);
                i.target = target;
                let out = run(x, &i, 10).out.unwrap();
                let got = out.get("index").and_then(Json::as_i64).or_else(|| out.get("result").and_then(Json::as_f64).map(|x| x as i64)).filter(|&k| k >= 0).map(|k| k as usize);
                if x.problem == "search" {
                    // Linear searches on sorted input also return the first index.
                    assert_eq!(got, want, "{} {v:?} {target}", x.id);
                } else {
                    assert_eq!(got, want, "{} {v:?} {target}", x.id);
                }
            }
        }
    }

    #[test]
    fn selections_agree() {
        let r = Registry::load(None);
        let xs = r.problem("k-th smallest");
        assert!(xs.len() >= 4);
        let mut g = Rng(9);
        for case in 0..50 {
            let n = case * 37 % 1300 + 1;
            let v: Vec<f64> = (0..n).map(|_| g.below(500) as f64).collect();
            let mut s = v.clone();
            s.sort_by(f64::total_cmp);
            let k = g.below(n);
            for x in &xs {
                let mut i = Input::nums(&v);
                i.k = k;
                let out = run(x, &i, 0).out.unwrap();
                assert_eq!(out.get("value").and_then(Json::as_f64), Some(s[k]), "{} k={k}", x.id);
            }
        }
        let v = [3.0, 1.0, 3.0, 2.0, 3.0];
        let m = r.get("majority-vote").unwrap();
        assert_eq!(run(m, &Input::nums(&v), 0).out.unwrap().get("majority").and_then(Json::as_f64), Some(3.0));
        let s = run(r.get("second-largest").unwrap(), &Input::nums(&[4.0, 9.0, 1.0, 7.0, 3.0]), 0).out.unwrap();
        assert_eq!(s.get("second").and_then(Json::as_f64), Some(7.0));
        let s = run(r.get("min-max-pairs").unwrap(), &Input::nums(&[4.0, 9.0, 1.0, 7.0, 3.0, 0.5]), 0).out.unwrap();
        assert_eq!((s.get("min").and_then(Json::as_f64), s.get("max").and_then(Json::as_f64)), (Some(0.5), Some(9.0)));
        let p = run(r.get("peak-finding").unwrap(), &Input::nums(&[1.0, 3.0, 5.0, 4.0, 2.0]), 0).out.unwrap();
        assert_eq!(p.get("index").and_then(Json::as_i64), Some(2));
    }
}
