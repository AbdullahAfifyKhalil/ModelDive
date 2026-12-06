//! Dynamic programming, greedy algorithms and divide and conquer.

use super::{e, idx_json, nums_json, Entry, Frame, Input, Kind, Mat, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

fn mrow(t: &mut Tracer, note: impl FnOnce() -> String, r: usize, c: usize, v: &[f64], hi: (usize, usize)) {
    t.lazy(note, || Frame::Matrix { m: Mat { r, c, v: v.to_vec() }, hi: vec![hi] });
}

fn arr(t: &mut Tracer, note: impl FnOnce() -> String, v: &[f64], hi: &[usize]) {
    t.lazy(note, || Frame::arr(v, hi, &[]));
}

/// Items from the numbers: weight = x mod 20 + 1, value = x.
fn items(i: &Input) -> Vec<(usize, f64)> {
    i.nums.iter().map(|&x| ((x.abs() as usize) % 20 + 1, x.abs())).collect()
}

fn fib_tab(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 40.0) as usize).min(90);
    let mut f = vec![0u64; n + 2];
    f[1] = 1;
    for k in 2..=n {
        f[k] = f[k - 1] + f[k - 2];
        t.op(1);
        arr(t, || format!("F({k}) = {}", f[k]), &f[..=k].iter().map(|&x| x as f64).collect::<Vec<_>>(), &[k]);
    }
    Ok(obj! { "fib" => f[n] })
}

fn knap01(i: &Input, t: &mut Tracer) -> Res {
    let it = items(i);
    let cap = (i.p("capacity", 50.0) as usize).min(100_000);
    let n = it.len();
    let c = cap + 1;
    let mut d = vec![0.0; (n + 1) * c];
    for k in 1..=n {
        let (w, v) = it[k - 1];
        for x in 0..=cap {
            t.cmp();
            d[k * c + x] = d[(k - 1) * c + x];
            if w <= x && d[(k - 1) * c + x - w] + v > d[k * c + x] {
                d[k * c + x] = d[(k - 1) * c + x - w] + v;
            }
        }
        mrow(t, || format!("item {k} (weight {w}, value {v})"), n + 1, c, &d, (k, cap));
    }
    // Chosen items.
    let mut x = cap;
    let mut take = Vec::new();
    for k in (1..=n).rev() {
        if d[k * c + x] != d[(k - 1) * c + x] {
            take.push(k - 1);
            x -= it[k - 1].0;
        }
    }
    take.reverse();
    Ok(obj! { "value" => d[n * c + cap], "items" => idx_json(&take) })
}

fn knap_unb(i: &Input, t: &mut Tracer) -> Res {
    let it = items(i);
    let cap = (i.p("capacity", 50.0) as usize).min(1_000_000);
    let mut d = vec![0.0; cap + 1];
    for x in 1..=cap {
        for &(w, v) in &it {
            t.cmp();
            if w <= x && d[x - w] + v > d[x] {
                d[x] = d[x - w] + v;
            }
        }
        if x % 4 == 0 || x == cap {
            arr(t, || format!("capacity {x}"), &d[..=x], &[x]);
        }
    }
    Ok(obj! { "value" => d[cap] })
}

fn coins(i: &Input) -> Vec<usize> {
    let mut c: Vec<usize> = i.nums.iter().map(|&x| x.abs() as usize).filter(|&x| x > 0).collect();
    c.sort();
    c.dedup();
    if c.is_empty() {
        c = vec![1, 2, 5];
    }
    c
}

fn coin_ways(i: &Input, t: &mut Tracer) -> Res {
    let c = coins(i);
    let n = (i.p("amount", 30.0) as usize).min(1_000_000);
    let mut d = vec![0.0f64; n + 1];
    d[0] = 1.0;
    for &coin in &c {
        for x in coin..=n {
            d[x] += d[x - coin];
            t.op(1);
        }
        arr(t, || format!("with coins up to {coin}"), &d, &[]);
    }
    Ok(obj! { "ways" => d[n] })
}

fn coin_min(i: &Input, t: &mut Tracer) -> Res {
    let c = coins(i);
    let n = (i.p("amount", 30.0) as usize).min(1_000_000);
    let mut d = vec![f64::INFINITY; n + 1];
    d[0] = 0.0;
    for x in 1..=n {
        for &coin in &c {
            t.cmp();
            if coin <= x && d[x - coin] + 1.0 < d[x] {
                d[x] = d[x - coin] + 1.0;
            }
        }
        if x % 4 == 0 || x == n {
            arr(t, || format!("amount {x}"), &d[..=x].iter().map(|v| if v.is_finite() { *v } else { -1.0 }).collect::<Vec<_>>(), &[x]);
        }
    }
    Ok(obj! { "coins" => if d[n].is_finite() { Json::from(d[n]) } else { Json::Null } })
}

fn coin_greedy(i: &Input, t: &mut Tracer) -> Res {
    let c = coins(i);
    let mut n = i.p("amount", 30.0) as usize;
    let mut used = 0;
    let mut took = Vec::new();
    for &coin in c.iter().rev() {
        while n >= coin {
            n -= coin;
            used += 1;
            took.push(coin as f64);
            t.op(1);
            arr(t, || format!("take {coin}"), &took, &[took.len() - 1]);
        }
    }
    Ok(obj! { "coins" => if n == 0 { Json::from(used) } else { Json::Null }, "note" => "optimal only for canonical coin systems" })
}

fn lis_n2(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len();
    let mut d = vec![1.0; n];
    for a in 0..n {
        for b in 0..a {
            t.cmp();
            if v[b] < v[a] && d[b] + 1.0 > d[a] {
                d[a] = d[b] + 1.0;
            }
        }
        arr(t, || format!("longest ending at {a}: {}", d[a]), &d, &[a]);
    }
    Ok(obj! { "length" => d.iter().copied().fold(0.0, f64::max) })
}

fn lis_nlogn(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let mut tails: Vec<f64> = Vec::new();
    for (k, &x) in v.iter().enumerate() {
        let (mut lo, mut hi) = (0, tails.len());
        while lo < hi {
            let m = (lo + hi) / 2;
            t.cmp();
            if tails[m] < x {
                lo = m + 1;
            } else {
                hi = m;
            }
        }
        if lo == tails.len() {
            tails.push(x);
        } else {
            tails[lo] = x;
        }
        arr(t, || format!("after a[{k}] = {x}: smallest tails"), &tails, &[lo]);
    }
    Ok(obj! { "length" => tails.len() })
}

fn matrix_chain(i: &Input, t: &mut Tracer) -> Res {
    let p: Vec<f64> = i.nums.iter().map(|x| x.abs().max(1.0)).collect();
    if p.len() < 2 {
        return Err("needs at least two dimensions".into());
    }
    let n = p.len() - 1;
    let mut m = vec![0.0; n * n];
    for len in 2..=n {
        for a in 0..=n - len {
            let b = a + len - 1;
            m[a * n + b] = f64::INFINITY;
            for k in a..b {
                t.cmp();
                let c = m[a * n + k] + m[(k + 1) * n + b] + p[a] * p[k + 1] * p[b + 1];
                if c < m[a * n + b] {
                    m[a * n + b] = c;
                }
            }
        }
        mrow(t, || format!("chains of length {len}"), n, n, &m, (0, len - 1));
    }
    Ok(obj! { "cost" => m[n - 1] })
}

fn rod_cut(i: &Input, t: &mut Tracer) -> Res {
    let price: Vec<f64> = i.nums.iter().map(|x| x.abs()).collect();
    let n = price.len();
    let mut d = vec![0.0; n + 1];
    for len in 1..=n {
        for k in 1..=len {
            t.cmp();
            d[len] = f64::max(d[len], price[k - 1] + d[len - k]);
        }
        arr(t, || format!("best for length {len}"), &d, &[len]);
    }
    Ok(obj! { "revenue" => d[n] })
}

fn subset_sum(i: &Input, t: &mut Tracer) -> Res {
    let v: Vec<usize> = i.nums.iter().map(|x| x.abs() as usize).collect();
    let target = i.p("target", v.iter().sum::<usize>() as f64 / 3.0) as usize;
    if target > 1_000_000 {
        return Err("target too large".into());
    }
    let mut d = vec![false; target + 1];
    d[0] = true;
    for (k, &x) in v.iter().enumerate() {
        for s in (x..=target).rev() {
            t.op(1);
            if d[s - x] {
                d[s] = true;
            }
        }
        arr(t, || format!("using the first {} numbers", k + 1), &d.iter().map(|&b| b as u8 as f64).collect::<Vec<_>>(), &[]);
    }
    Ok(obj! { "possible" => d[target], "target" => target })
}

fn partition(i: &Input, t: &mut Tracer) -> Res {
    let v: Vec<usize> = i.nums.iter().map(|x| x.abs() as usize).collect();
    let total: usize = v.iter().sum();
    if total > 2_000_000 {
        return Err("sum too large".into());
    }
    let mut d = vec![false; total / 2 + 1];
    d[0] = true;
    for &x in &v {
        for s in (x..=total / 2).rev() {
            t.op(1);
            if d[s - x] {
                d[s] = true;
            }
        }
    }
    let best = (0..=total / 2).rev().find(|&s| d[s]).unwrap_or(0);
    arr(t, || "reachable half-sums".into(), &d.iter().map(|&b| b as u8 as f64).collect::<Vec<_>>(), &[best]);
    Ok(obj! { "min_difference" => total - 2 * best, "equal_split" => total % 2 == 0 && d[total / 2] })
}

fn kadane(i: &Input, t: &mut Tracer) -> Res {
    let v: Vec<f64> = i.nums.iter().map(|x| x - i.p("shift", 0.0)).collect();
    if v.is_empty() {
        return Err("empty".into());
    }
    let (mut best, mut cur) = (v[0], v[0]);
    let (mut bs, mut be, mut s) = (0, 0, 0);
    for k in 1..v.len() {
        t.cmp();
        if cur + v[k] < v[k] {
            cur = v[k];
            s = k;
        } else {
            cur += v[k];
        }
        if cur > best {
            best = cur;
            bs = s;
            be = k;
        }
        t.lazy(|| format!("best {best}"), || Frame::Array { v: v.clone(), hi: vec![k], sel: (bs..=be).collect(), range: Some((s, k + 1)) });
    }
    Ok(obj! { "sum" => best, "from" => bs, "to" => be })
}

fn max_sub_dc(i: &Input, t: &mut Tracer) -> Res {
    let v: Vec<f64> = i.nums.iter().map(|x| x - i.p("shift", 0.0)).collect();
    if v.is_empty() {
        return Err("empty".into());
    }
    fn rec(v: &[f64], lo: usize, hi: usize, t: &mut Tracer) -> f64 {
        if hi - lo == 1 {
            return v[lo];
        }
        let m = (lo + hi) / 2;
        let (l, r) = (rec(v, lo, m, t), rec(v, m, hi, t));
        let (mut s, mut bl) = (0.0, f64::NEG_INFINITY);
        for k in (lo..m).rev() {
            s += v[k];
            bl = bl.max(s);
            t.op(1);
        }
        let (mut s, mut br) = (0.0, f64::NEG_INFINITY);
        for k in m..hi {
            s += v[k];
            br = br.max(s);
            t.op(1);
        }
        let best = l.max(r).max(bl + br);
        t.lazy(|| format!("[{lo}, {hi}) best {best}"), || Frame::Array { v: v.to_vec(), hi: vec![m], sel: vec![], range: Some((lo, hi)) });
        best
    }
    let n = v.len();
    Ok(obj! { "sum" => rec(&v, 0, n, t) })
}

fn egg_drop(i: &Input, t: &mut Tracer) -> Res {
    let (eggs, floors) = ((i.p("eggs", 2.0) as usize).max(1), (i.p("floors", 36.0) as usize).min(5000));
    // d[e][m] = floors covered with e eggs and m moves.
    let mut d = vec![vec![0usize; floors + 2]; eggs + 1];
    let mut m = 0;
    while d[eggs][m] < floors {
        m += 1;
        for e in 1..=eggs {
            d[e][m] = d[e - 1][m - 1] + d[e][m - 1] + 1;
            t.op(1);
        }
        arr(t, || format!("{m} drops cover {} floors", d[eggs][m]), &(1..=eggs).map(|e| d[e][m] as f64).collect::<Vec<_>>(), &[]);
    }
    Ok(obj! { "drops" => m })
}

fn word_break(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let words: Vec<&[u8]> = if i.words.is_empty() { i.pat.split(',').map(|w| w.trim().as_bytes()).filter(|w| !w.is_empty()).collect() } else { i.words.iter().map(|w| w.as_bytes()).collect() };
    let n = s.len();
    let mut d = vec![0.0f64; n + 1];
    d[0] = 1.0;
    for k in 1..=n {
        for w in &words {
            t.cmp();
            if w.len() <= k && &s[k - w.len()..k] == *w {
                d[k] += d[k - w.len()];
            }
        }
        arr(t, || format!("ways to split the first {k}"), &d, &[k]);
    }
    Ok(obj! { "breakable" => d[n] > 0.0, "ways" => d[n] })
}

fn lps(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let n = s.len();
    if n == 0 {
        return Ok(obj! { "length" => 0 });
    }
    let mut d = vec![0.0; n * n];
    for k in 0..n {
        d[k * n + k] = 1.0;
    }
    for len in 2..=n {
        for a in 0..=n - len {
            let b = a + len - 1;
            t.cmp();
            d[a * n + b] = if s[a] == s[b] { d[(a + 1) * n + b - 1] + 2.0 } else { f64::max(d[(a + 1) * n + b], d[a * n + b - 1]) };
            if len == 2 && s[a] == s[b] {
                d[a * n + b] = 2.0;
            }
        }
        mrow(t, || format!("substrings of length {len}"), n, n, &d, (0, len - 1));
    }
    Ok(obj! { "length" => d[n - 1] })
}

fn obst(i: &Input, t: &mut Tracer, knuth: bool) -> Res {
    // Keys 0..n with access frequencies |x| (no misses).
    let f: Vec<f64> = i.nums.iter().map(|x| x.abs()).collect();
    let n = f.len();
    if n == 0 {
        return Ok(obj! { "cost" => 0.0 });
    }
    let mut pre = vec![0.0; n + 1];
    for k in 0..n {
        pre[k + 1] = pre[k] + f[k];
    }
    let w = |a: usize, b: usize| pre[b + 1] - pre[a];
    let mut c = vec![0.0; (n + 1) * (n + 1)];
    let mut root = vec![0usize; (n + 1) * (n + 1)];
    let at = |a: usize, b: usize| a * (n + 1) + b;
    for k in 0..n {
        c[at(k, k)] = f[k];
        root[at(k, k)] = k;
    }
    for len in 2..=n {
        for a in 0..=n - len {
            let b = a + len - 1;
            let (lo, hi) = if knuth { (root[at(a, b - 1)], root[at(a + 1, b)]) } else { (a, b) };
            let mut best = (f64::INFINITY, a);
            for r in lo..=hi {
                t.cmp();
                let left = if r > a { c[at(a, r - 1)] } else { 0.0 };
                let right = if r < b { c[at(r + 1, b)] } else { 0.0 };
                if left + right < best.0 {
                    best = (left + right, r);
                }
            }
            c[at(a, b)] = best.0 + w(a, b);
            root[at(a, b)] = best.1;
        }
        mrow(t, || format!("ranges of length {len}"), n + 1, n + 1, &c, (0, len - 1));
    }
    Ok(obj! { "cost" => c[at(0, n - 1)] })
}

fn obst_plain(i: &Input, t: &mut Tracer) -> Res {
    obst(i, t, false)
}
fn obst_knuth(i: &Input, t: &mut Tracer) -> Res {
    obst(i, t, true)
}

fn grid_paths(i: &Input, t: &mut Tracer) -> Res {
    let (w, h, g) = super::graph::grid_of(i);
    let mut d = vec![0.0f64; w * h];
    d[0] = 1.0;
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            if g[k] == 1.0 {
                d[k] = 0.0;
                continue;
            }
            if k > 0 {
                d[k] = if x > 0 { d[k - 1] } else { 0.0 } + if y > 0 { d[k - w] } else { 0.0 };
            }
            t.op(1);
        }
        t.lazy(|| format!("row {y}"), || Frame::Grid { w, h, v: d.iter().map(|v| (v + 1.0).log10()).collect(), hi: vec![] });
    }
    Ok(obj! { "paths" => d[w * h - 1] })
}

fn min_path_sum(i: &Input, t: &mut Tracer) -> Res {
    let (w, h, _) = super::graph::grid_of(i);
    let mut r = super::Rng(i.seed ^ 0x51);
    let cost: Vec<f64> = (0..w * h).map(|_| (1 + r.below(9)) as f64).collect();
    let mut d = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            let best = match (x > 0, y > 0) {
                (false, false) => 0.0,
                (true, false) => d[k - 1],
                (false, true) => d[k - w],
                _ => {
                    t.cmp();
                    d[k - 1].min(d[k - w])
                }
            };
            d[k] = best + cost[k];
        }
        t.lazy(|| format!("row {y}"), || Frame::Grid { w, h, v: d.clone(), hi: vec![] });
    }
    Ok(obj! { "cost" => d[w * h - 1], "grid" => nums_json(&cost) })
}

fn catalan(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("n", 15.0) as usize).min(35);
    let mut c = vec![0u64; n + 1];
    c[0] = 1;
    for k in 1..=n {
        c[k] = (0..k).map(|j| c[j] * c[k - 1 - j]).sum();
        t.op(k as u64);
        arr(t, || format!("C({k}) = {}", c[k]), &c[..=k].iter().map(|&x| x as f64).collect::<Vec<_>>(), &[k]);
    }
    Ok(obj! { "catalan" => c[n] })
}

/// Intervals from the points: start = min(x, y), end = max(x, y), weight = 1 + (x + y) mod 10.
fn intervals(i: &Input) -> Vec<(f64, f64, f64)> {
    i.pts.iter().map(|p| (p[0].min(p[1]), p[0].max(p[1]), 1.0 + ((p[0] + p[1]).floor() % 10.0))).collect()
}

fn ivl_frame(iv: &[(f64, f64, f64)], chosen: &[usize]) -> Frame {
    let mut pts = Vec::new();
    let mut segs = Vec::new();
    for (k, &(s, e, _)) in iv.iter().enumerate() {
        pts.push([s, k as f64]);
        pts.push([e, k as f64]);
        segs.push((2 * k, 2 * k + 1));
    }
    Frame::Points { pts, path: vec![], segs, hi: chosen.iter().flat_map(|&k| [2 * k, 2 * k + 1]).collect(), label: vec![] }
}

fn weighted_intervals(i: &Input, t: &mut Tracer) -> Res {
    let mut iv = intervals(i);
    iv.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let n = iv.len();
    let mut d = vec![0.0; n + 1];
    for k in 1..=n {
        // Last interval ending before this one starts (binary search).
        let (mut lo, mut hi) = (0, k - 1);
        while lo < hi {
            let m = (lo + hi).div_ceil(2);
            t.cmp();
            if iv[m - 1].1 <= iv[k - 1].0 {
                lo = m;
            } else {
                hi = m - 1;
            }
        }
        d[k] = f64::max(d[k - 1], iv[k - 1].2 + d[lo]);
        t.lazy(|| format!("best using the first {k}: {}", d[k]), || ivl_frame(&iv, &[k - 1]));
    }
    Ok(obj! { "weight" => d[n] })
}

fn nussinov(i: &Input, t: &mut Tracer) -> Res {
    let s: Vec<u8> = i.text.bytes().map(|c| match c.to_ascii_uppercase() { b'A' | b'B' => b'A', b'C' | b'D' => b'C', b'G' => b'G', _ => b'U' }).collect();
    let n = s.len();
    let pair = |a: u8, b: u8| matches!((a, b), (b'A', b'U') | (b'U', b'A') | (b'G', b'C') | (b'C', b'G') | (b'G', b'U') | (b'U', b'G'));
    let min_loop = 3;
    let mut d = vec![0.0; n * n];
    for len in min_loop + 2..=n {
        for a in 0..=n - len {
            let b = a + len - 1;
            let mut best = f64::max(d[(a + 1) * n + b], d[a * n + b - 1]);
            if pair(s[a], s[b]) {
                best = best.max(d[(a + 1) * n + b - 1] + 1.0);
            }
            for k in a + 1..b {
                t.cmp();
                best = best.max(d[a * n + k] + d[(k + 1) * n + b]);
            }
            d[a * n + b] = best;
        }
        mrow(t, || format!("spans of length {len}"), n, n, &d, (0, len - 1));
    }
    Ok(obj! { "pairs" => if n > 0 { d[n - 1] } else { 0.0 }, "sequence" => String::from_utf8_lossy(&s).to_string() })
}

fn text_justify(i: &Input, t: &mut Tracer) -> Res {
    let words: Vec<usize> = i.text.split_whitespace().map(|w| w.chars().count()).collect();
    // A word longer than the line widens the line to fit it.
    let width = (i.p("width", 16.0) as usize).max(1).max(words.iter().copied().max().unwrap_or(1));
    let n = words.len();
    let mut d = vec![f64::INFINITY; n + 1];
    let mut brk = vec![0usize; n + 1];
    d[n] = 0.0;
    for a in (0..n).rev() {
        let mut len = 0;
        for b in a..n {
            len += words[b] + if b > a { 1 } else { 0 };
            if len > width {
                break;
            }
            t.cmp();
            let cost = if b == n - 1 { 0.0 } else { ((width - len) as f64).powi(3) };
            if cost + d[b + 1] < d[a] {
                d[a] = cost + d[b + 1];
                brk[a] = b + 1;
            }
        }
        arr(t, || format!("from word {a}"), &d.iter().map(|v| if v.is_finite() { *v } else { -1.0 }).collect::<Vec<_>>(), &[a]);
    }
    let mut lines = 0;
    let mut k = 0;
    while k < n {
        k = brk[k];
        lines += 1;
    }
    Ok(obj! { "badness" => d[0], "lines" => lines })
}

fn max_square(i: &Input, t: &mut Tracer) -> Res {
    let (w, h, g) = super::graph::grid_of(i);
    let mut d = vec![0.0f64; w * h];
    let mut best = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            if g[k] == 1.0 {
                continue;
            }
            d[k] = if x == 0 || y == 0 { 1.0 } else { 1.0 + d[k - 1].min(d[k - w]).min(d[k - w - 1]) };
            t.op(1);
            best = best.max(d[k]);
        }
        t.lazy(|| format!("row {y}: largest {best}"), || Frame::Grid { w, h, v: d.clone(), hi: vec![] });
    }
    Ok(obj! { "side" => best })
}

fn histogram_rect(i: &Input, t: &mut Tracer) -> Res {
    let v = &i.nums;
    let n = v.len();
    let mut st: Vec<usize> = Vec::new();
    let mut best = 0.0f64;
    for k in 0..=n {
        let h = if k == n { -1.0 } else { v[k] };
        while let Some(&top) = st.last() {
            t.cmp();
            if v[top] <= h {
                break;
            }
            st.pop();
            let left = st.last().map(|&l| l + 1).unwrap_or(0);
            best = best.max(v[top] * (k - left) as f64);
            t.lazy(|| format!("bar {top} spans {left}..{k}: best {best}"), || Frame::Array { v: v.clone(), hi: vec![top], sel: st.clone(), range: Some((left, k)) });
        }
        st.push(k);
    }
    Ok(obj! { "area" => best })
}

fn tree_mis(i: &Input, t: &mut Tracer) -> Res {
    // Maximum-weight independent set on the generated tree (weights = node index mod 7 + 1).
    let n = i.graph.n;
    if n == 0 {
        return Ok(obj! { "weight" => 0.0 });
    }
    let edges: Vec<(usize, usize, f64)> = i.graph.edges.iter().copied().take(n - 1).collect();
    let mut adj = vec![Vec::new(); n];
    for &(u, v, _) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let w: Vec<f64> = (0..n).map(|k| (k % 7 + 1) as f64).collect();
    let mut order = Vec::new();
    let mut par = vec![usize::MAX; n];
    let mut seen = vec![false; n];
    let mut st = vec![0];
    seen[0] = true;
    while let Some(u) = st.pop() {
        order.push(u);
        for &v in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                par[v] = u;
                st.push(v);
            }
        }
    }
    let (mut inc, mut exc) = (w.clone(), vec![0.0; n]);
    for &u in order.iter().rev() {
        for &v in &adj[u] {
            if par[v] == u {
                inc[u] += exc[v];
                exc[u] += inc[v].max(exc[v]);
                t.op(1);
            }
        }
        t.lazy(|| format!("node {u}: take {} / skip {}", inc[u], exc[u]), || Frame::Graph { node: inc.clone(), hi: vec![u], edges: (0..edges.len()).collect(), done: vec![] });
    }
    Ok(obj! { "weight" => inc[0].max(exc[0]) })
}

// ---------- greedy ----------

fn activity(i: &Input, t: &mut Tracer) -> Res {
    let mut iv = intervals(i);
    iv.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut chosen = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for (k, &(s, e, _)) in iv.iter().enumerate() {
        t.cmp();
        if s >= end {
            chosen.push(k);
            end = e;
            t.lazy(|| format!("take [{s:.1}, {e:.1}]"), || ivl_frame(&iv, &chosen));
        }
    }
    Ok(obj! { "count" => chosen.len() })
}

fn interval_partition(i: &Input, t: &mut Tracer) -> Res {
    let iv = intervals(i);
    let mut ev: Vec<(f64, i32)> = iv.iter().flat_map(|&(s, e, _)| [(s, 1), (e, -1)]).collect();
    ev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (mut cur, mut best) = (0, 0);
    for (x, d) in ev {
        cur += d;
        best = best.max(cur);
        t.op(1);
        t.lazy(|| format!("at {x:.1}: {cur} open"), || ivl_frame(&iv, &[]));
    }
    Ok(obj! { "rooms" => best })
}

fn fractional_knapsack(i: &Input, t: &mut Tracer) -> Res {
    let mut it = items(i);
    let mut cap = i.p("capacity", 50.0);
    it.sort_by(|a, b| (b.1 / b.0 as f64).partial_cmp(&(a.1 / a.0 as f64)).unwrap_or(std::cmp::Ordering::Equal));
    let mut val = 0.0;
    let mut took = Vec::new();
    for &(w, v) in &it {
        t.op(1);
        if cap <= 0.0 {
            break;
        }
        let take = (w as f64).min(cap);
        val += v * take / w as f64;
        cap -= take;
        took.push(take / w as f64);
        arr(t, || format!("take {:.0}% of the item worth {v}", 100.0 * take / w as f64), &took, &[took.len() - 1]);
    }
    Ok(obj! { "value" => val })
}

fn job_sequencing(i: &Input, t: &mut Tracer) -> Res {
    // Jobs: profit = x, deadline = x mod 5 + 1; unit time each.
    let mut jobs: Vec<(f64, usize)> = i.nums.iter().map(|&x| (x.abs(), (x.abs() as usize) % 5 + 1)).collect();
    jobs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let maxd = jobs.iter().map(|j| j.1).max().unwrap_or(0);
    let mut slot: Vec<Option<f64>> = vec![None; maxd + 1];
    for &(p, d) in &jobs {
        for s in (1..=d).rev() {
            t.op(1);
            if slot[s].is_none() {
                slot[s] = Some(p);
                break;
            }
        }
        arr(t, || format!("job worth {p}, deadline {d}"), &slot.iter().map(|x| x.unwrap_or(0.0)).collect::<Vec<_>>(), &[]);
    }
    Ok(obj! { "profit" => slot.iter().flatten().sum::<f64>() })
}

fn gas_station(i: &Input, t: &mut Tracer) -> Res {
    // Gas at each station = x, cost to the next = mean of the numbers (so a tour usually exists).
    let gas = &i.nums;
    let n = gas.len();
    if n == 0 {
        return Err("empty".into());
    }
    let cost = gas.iter().sum::<f64>() / n as f64 * i.p("cost_factor", 0.95);
    let (mut tank, mut total, mut start) = (0.0, 0.0, 0);
    for k in 0..n {
        let d = gas[k] - cost;
        tank += d;
        total += d;
        t.op(1);
        if tank < 0.0 {
            start = k + 1;
            tank = 0.0;
        }
        arr(t, || format!("start candidate {start}"), gas, &[k]);
    }
    Ok(obj! { "start" => if total >= 0.0 { Json::from(start) } else { Json::Null } })
}

fn set_cover(i: &Input, t: &mut Tracer) -> Res {
    // Universe 0..u; sets drawn from the seed.
    let u = (i.p("universe", 20.0) as usize).clamp(1, 64);
    let m = (i.p("sets", 10.0) as usize).max(1);
    let mut r = super::Rng(i.seed ^ 0x5e7);
    let mut sets: Vec<u64> = (0..m).map(|_| (0..u).filter(|_| r.f() < 0.25).fold(0u64, |a, k| a | 1 << k)).collect();
    // Make sure every element is in some set.
    for k in 0..u {
        if !sets.iter().any(|s| s >> k & 1 == 1) {
            let j = r.below(m);
            sets[j] |= 1 << k;
        }
    }
    let all = if u == 64 { u64::MAX } else { (1u64 << u) - 1 };
    let mut covered = 0u64;
    let mut chosen = Vec::new();
    while covered != all {
        let best = (0..m).max_by_key(|&j| {
            t.op(1);
            (sets[j] & !covered).count_ones()
        }).unwrap();
        covered |= sets[best];
        chosen.push(best);
        t.lazy(|| format!("take set {best}"), || Frame::Bits { bytes: (0..u).map(|k| (covered >> k & 1) as u8).collect(), hi: vec![] });
    }
    Ok(obj! { "sets_used" => chosen.len(), "covers_all" => covered == all })
}

fn egyptian(i: &Input, t: &mut Tracer) -> Res {
    let (mut p, mut q) = (i.p("p", 4.0) as u64, i.p("q", 13.0) as u64);
    if q == 0 || p == 0 || p >= q {
        return Err("needs 0 < p < q".into());
    }
    let (p0, q0) = (p, q);
    let mut den = Vec::new();
    while p > 0 && den.len() < 20 {
        let d = q.div_ceil(p);
        den.push(d);
        // p/q − 1/d = (p d − q) / (q d)
        let (np, nq) = (p as u128 * d as u128 - q as u128, q as u128 * d as u128);
        let g = super::num::gcd(np as u64, (nq % u64::MAX as u128) as u64).max(1) as u128;
        if nq / g > u64::MAX as u128 {
            return Err("denominators overflow".into());
        }
        p = (np / g) as u64;
        q = (nq / g) as u64;
        t.op(1);
        arr(t, || format!("take 1/{d}"), &den.iter().map(|&x| x as f64).collect::<Vec<_>>(), &[den.len() - 1]);
    }
    let sum: f64 = den.iter().map(|&d| 1.0 / d as f64).sum();
    Ok(obj! { "denominators" => Json::Array(den.into_iter().map(Json::from).collect()), "error" => (sum - p0 as f64 / q0 as f64).abs() })
}

// ---------- divide and conquer ----------

fn digits(s: &str) -> Vec<u32> {
    s.chars().rev().filter_map(|c| c.to_digit(10)).collect()
}

fn to_str(v: &[u32]) -> String {
    let mut s: String = v.iter().rev().map(|d| char::from_digit(*d, 10).unwrap()).collect::<String>().trim_start_matches('0').to_string();
    if s.is_empty() {
        s.push('0');
    }
    s
}

fn add(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut c = 0;
    for k in 0..a.len().max(b.len()) {
        let s = a.get(k).unwrap_or(&0) + b.get(k).unwrap_or(&0) + c;
        out.push(s % 10);
        c = s / 10;
    }
    if c > 0 {
        out.push(c);
    }
    out
}

fn sub(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut br = 0i64;
    for k in 0..a.len() {
        let mut s = a[k] as i64 - *b.get(k).unwrap_or(&0) as i64 - br;
        br = if s < 0 {
            s += 10;
            1
        } else {
            0
        };
        out.push(s as u32);
    }
    out
}

fn school(a: &[u32], b: &[u32], t: &mut Tracer) -> Vec<u32> {
    let mut out = vec![0u32; a.len() + b.len() + 1];
    for (x, &da) in a.iter().enumerate() {
        let mut c = 0;
        for (y, &db) in b.iter().enumerate() {
            let s = out[x + y] + da * db + c;
            out[x + y] = s % 10;
            c = s / 10;
            t.op(1);
        }
        let mut k = x + b.len();
        while c > 0 {
            let s = out[k] + c;
            out[k] = s % 10;
            c = s / 10;
            k += 1;
        }
    }
    out
}

fn kara(a: &[u32], b: &[u32], t: &mut Tracer) -> Vec<u32> {
    let n = a.len().max(b.len());
    if n <= 8 {
        return school(a, b, t);
    }
    let m = n / 2;
    let split = |v: &[u32]| -> (Vec<u32>, Vec<u32>) {
        let lo: Vec<u32> = v.iter().take(m).copied().collect();
        let hi: Vec<u32> = v.iter().skip(m).copied().collect();
        (lo, hi)
    };
    let (a0, a1) = split(a);
    let (b0, b1) = split(b);
    let z0 = kara(&a0, &b0, t);
    let z2 = kara(&a1, &b1, t);
    let z1 = kara(&add(&a0, &a1), &add(&b0, &b1), t);
    let mid = sub(&sub(&z1, &z0), &z2);
    let mut out = vec![0u32; 2 * n + 2];
    let place = |out: &mut Vec<u32>, v: &[u32], sh: usize| {
        let mut c = 0;
        let mut k = 0;
        while k < v.len() || c > 0 {
            if sh + k >= out.len() {
                out.push(0);
            }
            let s = out[sh + k] + v.get(k).unwrap_or(&0) + c;
            out[sh + k] = s % 10;
            c = s / 10;
            k += 1;
        }
    };
    place(&mut out, &z0, 0);
    place(&mut out, &mid, m);
    place(&mut out, &z2, 2 * m);
    out
}

fn big_operands(i: &Input) -> (String, String) {
    let n = (i.p("digits", 40.0) as usize).clamp(1, 5000);
    let mut r = super::Rng(i.seed ^ 0xb16);
    let mut g = || -> String { (0..n).map(|k| char::from_digit(if k == 0 { 1 + r.below(9) as u32 } else { r.below(10) as u32 }, 10).unwrap()).collect() };
    let a = if i.text.chars().all(|c| c.is_ascii_digit()) && !i.text.is_empty() { i.text.clone() } else { g() };
    let b = if i.pat.chars().all(|c| c.is_ascii_digit()) && !i.pat.is_empty() { i.pat.clone() } else { g() };
    (a, b)
}

fn karatsuba(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = big_operands(i);
    let p = kara(&digits(&a), &digits(&b), t);
    let s = to_str(&p);
    t.step("product", Frame::Bits { bytes: s.bytes().collect(), hi: vec![] });
    Ok(obj! { "product" => s.as_str(), "digits" => s.len() })
}

fn schoolbook(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = big_operands(i);
    let p = school(&digits(&a), &digits(&b), t);
    let s = to_str(&p);
    t.step("product", Frame::Bits { bytes: s.bytes().collect(), hi: vec![] });
    Ok(obj! { "product" => s.as_str(), "digits" => s.len() })
}

fn mat_operands(i: &Input) -> (Mat, Mat) {
    let a = i.mat.clone();
    let n = a.r;
    let mut b = Mat::new(n, n);
    for r in 0..n {
        for c in 0..n {
            b.set(r, c, ((r * 7 + c * 3) % 5) as f64 - 2.0);
        }
    }
    (a, b)
}

fn naive_mm(a: &Mat, b: &Mat, t: &mut Tracer) -> Mat {
    let n = a.r;
    let mut c = Mat::new(n, n);
    for r in 0..n {
        for k in 0..n {
            let x = a.at(r, k);
            for col in 0..n {
                c.v[r * n + col] += x * b.at(k, col);
                t.op(1);
            }
        }
    }
    c
}

fn naive_matmul(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = mat_operands(i);
    let c = naive_mm(&a, &b, t);
    t.step("product", Frame::Matrix { m: c.clone(), hi: vec![] });
    Ok(obj! { "trace" => (0..c.r).map(|k| c.at(k, k)).sum::<f64>(), "product" => Json::Array(c.rows().into_iter().map(|r| nums_json(&r)).collect()) })
}

fn strassen_rec(a: &Mat, b: &Mat, t: &mut Tracer) -> Mat {
    let n = a.r;
    if n <= 4 {
        return naive_mm(a, b, t);
    }
    let h = n / 2;
    let q = |m: &Mat, r: usize, c: usize| {
        let mut o = Mat::new(h, h);
        for x in 0..h {
            for y in 0..h {
                o.set(x, y, m.at(r * h + x, c * h + y));
            }
        }
        o
    };
    let ad = |x: &Mat, y: &Mat, s: f64| Mat { r: h, c: h, v: x.v.iter().zip(&y.v).map(|(p, q)| p + s * q).collect() };
    let (a11, a12, a21, a22) = (q(a, 0, 0), q(a, 0, 1), q(a, 1, 0), q(a, 1, 1));
    let (b11, b12, b21, b22) = (q(b, 0, 0), q(b, 0, 1), q(b, 1, 0), q(b, 1, 1));
    t.op((10 * h * h) as u64);
    let m1 = strassen_rec(&ad(&a11, &a22, 1.0), &ad(&b11, &b22, 1.0), t);
    let m2 = strassen_rec(&ad(&a21, &a22, 1.0), &b11, t);
    let m3 = strassen_rec(&a11, &ad(&b12, &b22, -1.0), t);
    let m4 = strassen_rec(&a22, &ad(&b21, &b11, -1.0), t);
    let m5 = strassen_rec(&ad(&a11, &a12, 1.0), &b22, t);
    let m6 = strassen_rec(&ad(&a21, &a11, -1.0), &ad(&b11, &b12, 1.0), t);
    let m7 = strassen_rec(&ad(&a12, &a22, -1.0), &ad(&b21, &b22, 1.0), t);
    let c11 = ad(&ad(&ad(&m1, &m4, 1.0), &m5, -1.0), &m7, 1.0);
    let c12 = ad(&m3, &m5, 1.0);
    let c21 = ad(&m2, &m4, 1.0);
    let c22 = ad(&ad(&ad(&m1, &m2, -1.0), &m3, 1.0), &m6, 1.0);
    let mut c = Mat::new(n, n);
    for x in 0..h {
        for y in 0..h {
            c.set(x, y, c11.at(x, y));
            c.set(x, y + h, c12.at(x, y));
            c.set(x + h, y, c21.at(x, y));
            c.set(x + h, y + h, c22.at(x, y));
        }
    }
    t.lazy(|| format!("combined a {n}×{n} block"), || Frame::Matrix { m: c.clone(), hi: vec![] });
    c
}

fn strassen(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = mat_operands(i);
    let n0 = a.r;
    let n = n0.max(1).next_power_of_two();
    let pad = |m: &Mat| {
        let mut o = Mat::new(n, n);
        for r in 0..n0 {
            for c in 0..n0 {
                o.set(r, c, m.at(r, c));
            }
        }
        o
    };
    let c = strassen_rec(&pad(&a), &pad(&b), t);
    let mut out = Mat::new(n0, n0);
    for r in 0..n0 {
        for col in 0..n0 {
            out.set(r, col, c.at(r, col));
        }
    }
    Ok(obj! { "trace" => (0..n0).map(|k| out.at(k, k)).sum::<f64>(), "product" => Json::Array(out.rows().into_iter().map(|r| nums_json(&r)).collect()) })
}

fn inversions(i: &Input, t: &mut Tracer) -> Res {
    let mut v = i.nums.clone();
    fn rec(v: &mut [f64], t: &mut Tracer) -> u64 {
        let n = v.len();
        if n < 2 {
            return 0;
        }
        let m = n / 2;
        let mut c = rec(&mut v[..m], t) + rec(&mut v[m..], t);
        let (l, r) = (v[..m].to_vec(), v[m..].to_vec());
        let (mut a, mut b, mut k) = (0, 0, 0);
        while a < l.len() && b < r.len() {
            t.cmp();
            if r[b] < l[a] {
                c += (l.len() - a) as u64;
                v[k] = r[b];
                b += 1;
            } else {
                v[k] = l[a];
                a += 1;
            }
            k += 1;
        }
        for &x in &l[a..] {
            v[k] = x;
            k += 1;
        }
        for &x in &r[b..] {
            v[k] = x;
            k += 1;
        }
        t.lazy(|| format!("{c} inversions in a block of {n}"), || Frame::arr(v, &[], &[]));
        c
    }
    let c = rec(&mut v, t);
    Ok(obj! { "inversions" => c })
}

fn median_two(i: &Input, t: &mut Tracer) -> Res {
    // Split the numbers in two sorted halves, find the median of their union in O(log n).
    let mut a: Vec<f64> = i.nums.iter().step_by(2).copied().collect();
    let mut b: Vec<f64> = i.nums.iter().skip(1).step_by(2).copied().collect();
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    if a.len() > b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let (m, n) = (a.len(), b.len());
    if m + n == 0 {
        return Err("empty".into());
    }
    let (mut lo, mut hi) = (0, m);
    loop {
        let x = (lo + hi) / 2;
        let y = (m + n).div_ceil(2) - x;
        t.cmp();
        let al = if x == 0 { f64::NEG_INFINITY } else { a[x - 1] };
        let ar = if x == m { f64::INFINITY } else { a[x] };
        let bl = if y == 0 { f64::NEG_INFINITY } else { b[y - 1] };
        let br = if y == n { f64::INFINITY } else { b[y] };
        t.lazy(|| format!("cut a at {x}, b at {y}"), || Frame::Array { v: a.iter().chain(&b).copied().collect(), hi: vec![x.min(m.saturating_sub(1)), m + y.min(n.saturating_sub(1))], sel: vec![], range: None });
        if al <= br && bl <= ar {
            let med = if (m + n) % 2 == 1 { al.max(bl) } else { (al.max(bl) + ar.min(br)) / 2.0 };
            return Ok(obj! { "median" => med });
        } else if al > br {
            hi = x - 1;
        } else {
            lo = x + 1;
        }
    }
}

fn hanoi(i: &Input, t: &mut Tracer) -> Res {
    let n = (i.p("disks", 5.0) as usize).min(20);
    let mut pegs: Vec<Vec<usize>> = vec![(1..=n).rev().collect(), vec![], vec![]];
    let mut moves = 0u64;
    fn go(k: usize, a: usize, b: usize, c: usize, pegs: &mut Vec<Vec<usize>>, moves: &mut u64, t: &mut Tracer) {
        if k == 0 {
            return;
        }
        go(k - 1, a, c, b, pegs, moves, t);
        let d = pegs[a].pop().unwrap();
        pegs[c].push(d);
        *moves += 1;
        t.op(1);
        t.lazy(|| format!("move disk {d} from {a} to {c}"), || Frame::Table { rows: pegs.iter().enumerate().map(|(p, s)| (format!("peg {p}"), s.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "))).collect(), hi: vec![c] });
        go(k - 1, b, a, c, pegs, moves, t);
    }
    go(n, 0, 1, 2, &mut pegs, &mut moves, t);
    Ok(obj! { "moves" => moves, "solved" => pegs[2].len() == n })
}

pub fn entries() -> Vec<Entry> {
    let dp = "dynamic programming";
    let a = |id: &str, name: &str, problem: &str, time: &str, space: &str, fun| e(id, name, dp, problem, Kind::Array, Shape::Nums, time, space, fun);
    let m = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, dp, problem, Kind::Matrix, Shape::Nums, time, "n^2", fun);
    let g = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, "greedy", problem, Kind::Array, Shape::Nums, time, "n", fun);
    let gi = |id: &str, name: &str, problem: &str, time: &str, fun| e(id, name, "greedy", problem, Kind::Points, Shape::Points, time, "n", fun);
    let dc = |id: &str, name: &str, problem: &str, kind, shape, time: &str, fun| e(id, name, "divide and conquer", problem, kind, shape, time, "n", fun);
    vec![
        e("fibonacci-memo", "Fibonacci (tabulation)", dp, "Fibonacci number", Kind::Array, Shape::Params, "n", "n", fib_tab).param("n", 40.0, 0.0, 90.0, "index").about("Each Fibonacci number from the two before it, stored so nothing is computed twice. | Bottom-up table. | Θ(n) instead of the exponential naive recursion.").refs("Bellman, Dynamic Programming, 1957").related("fibonacci-doubling").eq(r"F_n=F_{n-1}+F_{n-2}"),
        e("knapsack-01", "0/1 knapsack", dp, "knapsack", Kind::Matrix, Shape::Nums, "n W", "n W", knap01).param("capacity", 50.0, 0.0, 100000.0, "capacity W").about("Pack the most valuable set of items that fits; each item once. | Table over items × capacity; weight = x mod 20 + 1, value = x. | Pseudo-polynomial Θ(nW); NP-hard in general.").refs("Dantzig, 1957; Bellman, 1957").related("knapsack-unbounded,fractional-knapsack,subset-sum").eq(r"V[i][w]=\max\left(V[i-1][w],\;V[i-1][w-w_i]+v_i\right)"),
        a("knapsack-unbounded", "Unbounded knapsack", "knapsack (unbounded)", "n W", "W", knap_unb).param("capacity", 50.0, 0.0, 1e6, "capacity").about("Knapsack where every item can be taken any number of times. | One array over capacity. | Θ(nW).").refs("CLRS problems").related("knapsack-01,coin-change-min"),
        a("coin-change-ways", "Coin change (number of ways)", "coin change (ways)", "n A", "A", coin_ways).param("amount", 30.0, 0.0, 1e6, "amount").about("In how many ways can an amount be paid with these coins? | Coins (the distinct positive numbers) processed one at a time so orders are not double counted. | Θ(nA).").refs("Pólya, AMM 1956").related("coin-change-min"),
        a("coin-change-min", "Coin change (fewest coins)", "coin change", "n A", "A", coin_min).param("amount", 30.0, 0.0, 1e6, "amount").about("The fewest coins that add up to an amount. | d[x] = 1 + min d[x − c]. | Θ(nA).").refs("Wright, 1975").related("coin-greedy,coin-change-ways"),
        a("lis-n2", "Longest increasing subsequence (O(n²))", "longest increasing subsequence", "n^2", "n", lis_n2).about("The longest run of numbers that keeps going up, skipping allowed. | Longest ending at each position. | Θ(n²).").refs("Schensted, 1961").related("lis-nlogn"),
        a("lis-nlogn", "Longest increasing subsequence (patience)", "longest increasing subsequence", "n log n", "n", lis_nlogn).about("Same answer faster: keep the smallest possible tail for each length. | Binary search into the tails. | Θ(n log n).").refs("Fredman, Discrete Math. 11, 1975").related("lis-n2,patience-sort"),
        m("matrix-chain", "Matrix chain multiplication", "matrix chain order", "n^3", matrix_chain).about("The cheapest order to multiply a chain of matrices (the numbers are the dimensions). | m[i][j] over all split points. | Θ(n³).").refs("Godbole, IEEE TC 1973; CLRS §15.2").related("optimal-bst").eq(r"m[i,j]=\min_{i\le k<j}m[i,k]+m[k+1,j]+p_{i-1}p_kp_j"),
        a("rod-cutting", "Rod cutting", "rod cutting", "n^2", "n", rod_cut).about("Cut a rod into pieces to sell for the most (price of length k = k-th number). | Best for each length. | Θ(n²).").refs("CLRS §15.1").related("knapsack-unbounded"),
        a("subset-sum", "Subset sum", "subset sum", "n S", "S", subset_sum).param("target", 30.0, 0.0, 1e6, "target sum").about("Can some of the numbers add up exactly to the target? | Boolean reachability over sums, backwards. | Θ(nS) pseudo-polynomial; NP-complete.").refs("Karp, 1972").related("partition-problem,knapsack-01"),
        a("partition-problem", "Partition problem", "partition", "n S", "S", partition).about("Split the numbers into two groups with sums as close as possible. | Subset sums up to half. | Θ(nS).").refs("Garey & Johnson, 1979").related("subset-sum"),
        a("kadane", "Kadane's maximum subarray", "maximum subarray", "n", "1", kadane).param("shift", 20.0, -1e6, 1e6, "subtract from every number").about("The stretch of consecutive numbers with the largest sum. | Extend or restart at each step. | Θ(n).").refs("Bentley, Programming Pearls, CACM 27(9), 1984").related("max-subarray-dc").eq(r"s_k=\max(a_k,\,s_{k-1}+a_k)"),
        e("egg-drop", "Egg drop", dp, "egg drop", Kind::Array, Shape::Params, "k log n", "k", egg_drop).param("eggs", 2.0, 1.0, 100.0, "eggs").param("floors", 36.0, 1.0, 5000.0, "floors").about("Fewest drops to find the highest safe floor with a few eggs. | Floors covered with e eggs and m drops: f(e, m) = f(e−1, m−1) + f(e, m−1) + 1. | O(k · answer).").refs("Konhauser, Velleman & Wagon, Which Way Did the Bicycle Go?, 1996").related("binary-search"),
        e("word-break", "Word break", dp, "word segmentation", Kind::Array, Shape::Text, "n w", "n", word_break).about("Can the text be cut into dictionary words, and in how many ways? | Ways to split each prefix. | O(n·words·length).").refs("LeetCode classic; Norvig").related("trie"),
        e("longest-palindromic-subsequence", "Longest palindromic subsequence", dp, "palindromic subsequence", Kind::Matrix, Shape::Text, "n^2", "n^2", lps).about("The longest palindrome hidden inside a text, skipping letters allowed. | Interval DP. | Θ(n²); equals LCS(s, reverse s).").refs("CLRS problem 15-2").related("lcs,manacher"),
        m("optimal-bst", "Optimal binary search tree", "optimal BST", "n^3", obst_plain).about("The search tree with the smallest expected search cost for given access frequencies. | Cost over all roots for every key range. | Θ(n³).").refs("Knuth, Acta Informatica 1, 1971").related("optimal-bst-knuth,matrix-chain"),
        m("optimal-bst-knuth", "Optimal BST (Knuth's speed-up)", "optimal BST", "n^2", obst_knuth).about("The same optimal tree, trying only roots between the neighbours' best roots. | root[i][j−1] ≤ root[i][j] ≤ root[i+1][j]. | Θ(n²).").refs("Knuth, 1971; Yao, 1980").related("optimal-bst"),
        e("grid-paths", "Lattice paths with obstacles", dp, "path counting", Kind::Grid, Shape::Params, "n^2", "n^2", grid_paths).param("walls", 0.25, 0.0, 0.6, "wall density").about("How many right/down routes cross a grid avoiding walls. | Paths(x, y) = left + up. | Θ(cells); binomial C(w+h−2, w−1) without walls.").refs("folklore").related("pascal-binomial,min-path-sum"),
        e("min-path-sum", "Minimum path sum", dp, "grid path cost", Kind::Grid, Shape::Params, "n^2", "n^2", min_path_sum).about("The cheapest right/down route across a grid of costs. | d = cost + min(left, up). | Θ(cells).").refs("folklore").related("grid-paths,dijkstra"),
        e("catalan-dp", "Catalan numbers", dp, "Catalan number", Kind::Array, Shape::Params, "n^2", "n", catalan).param("n", 15.0, 0.0, 35.0, "n").about("Counts bracketings, binary trees and many more. | C(n) = Σ C(i) C(n−1−i). | Θ(n²); equals C(2n, n)/(n + 1).").refs("Catalan, 1838; Segner, 1758").related("pascal-binomial").eq(r"C_n=\sum_{i=0}^{n-1}C_iC_{n-1-i}=\frac{1}{n+1}\binom{2n}{n}"),
        e("weighted-interval-scheduling", "Weighted interval scheduling", dp, "weighted intervals", Kind::Points, Shape::Points, "n log n", "n", weighted_intervals).about("Pick non-overlapping intervals with the largest total weight (points give the intervals). | Sort by end, binary search the last compatible one. | Θ(n log n).").refs("Kleinberg & Tardos, Algorithm Design §6.1").related("activity-selection"),
        e("nussinov", "Nussinov RNA folding", "bioinformatics", "RNA folding", Kind::Matrix, Shape::Text, "n^3", "n^2", nussinov).about("The most base pairs an RNA strand can form without crossings. | Interval DP over pairings (A–U, G–C, G–U), loops of at least 3; letters mapped to ACGU. | Θ(n³).").refs("Nussinov & Jacobson, PNAS 77, 1980").related("zuker,longest-palindromic-subsequence"),
        e("text-justification", "Text justification (minimum badness)", dp, "line breaking", Kind::Array, Shape::Text, "n^2", "n", text_justify).param("width", 16.0, 1.0, 1000.0, "line width").about("Breaks text into lines so the gaps at line ends are as even as possible. | Cubic penalty on slack, last line free. | O(n²); TeX uses a refined version.").refs("Knuth & Plass, Software P&E 11, 1981").related("word-break"),
        e("max-square-submatrix", "Largest square of free cells", dp, "maximal square", Kind::Grid, Shape::Params, "n^2", "n^2", max_square).param("walls", 0.25, 0.0, 0.6, "wall density").about("The biggest square with no walls. | side = 1 + min(left, up, diagonal). | Θ(cells).").refs("folklore").related("histogram-rectangle"),
        a("histogram-rectangle", "Largest rectangle in a histogram", "largest rectangle", "n", "n", histogram_rect).about("The biggest rectangle under a bar chart. | A stack of increasing bars; pop computes the span. | Θ(n).").refs("Morgan & Bentley (stack method)").related("max-square-submatrix,monotonic-queue"),
        e("tree-independent-set", "Maximum independent set on a tree", dp, "tree independent set", Kind::Graph, Shape::Graph, "n", "n", tree_mis).about("Choose nodes with no two neighbours chosen, maximising weight (weight = index mod 7 + 1), on the graph's spanning tree. | Take / skip values per subtree. | Θ(n); NP-hard on general graphs.").refs("CLRS problem 15-6").related("tree-diameter"),
        gi("activity-selection", "Activity selection", "interval scheduling", "n log n", activity).about("Attend the most meetings: always pick the one that ends first. | Sort by end time. | Θ(n log n); optimal by an exchange argument.").refs("CLRS §16.1").related("weighted-interval-scheduling,interval-partitioning").eq(""),
        gi("interval-partitioning", "Interval partitioning", "interval colouring", "n log n", interval_partition).about("The fewest rooms for all meetings = the most that overlap at once. | Sweep start/end events. | Θ(n log n).").refs("Kleinberg & Tardos §4.1").related("activity-selection"),
        g("fractional-knapsack", "Fractional knapsack", "fractional knapsack", "n log n", fractional_knapsack).param("capacity", 50.0, 0.0, 1e6, "capacity").about("Knapsack where items can be cut: take the best value per weight first. | Sort by ratio. | Θ(n log n); greedy is optimal here.").refs("Dantzig, 1957").related("knapsack-01"),
        g("job-sequencing", "Job sequencing with deadlines", "job scheduling", "n^2", job_sequencing).about("Schedule unit jobs for the most profit before their deadlines. | Most profitable first, latest free slot. | O(n²) here; O(n log n) with union–find.").refs("Horowitz & Sahni").related("edf"),
        g("coin-greedy", "Greedy change-making", "coin change", "n", coin_greedy).param("amount", 30.0, 0.0, 1e6, "amount").about("Pay with the largest coin that fits, again and again. | Coins from the numbers. | Optimal for canonical systems (1, 2, 5, …), not for {1, 3, 4}.").refs("Kozen & Zaks, 1994").related("coin-change-min"),
        g("gas-station", "Gas station circuit", "circular tour", "n", gas_station).param("cost_factor", 0.95, 0.0, 2.0, "cost per leg ÷ mean fuel").about("Where to start a round trip so the tank never runs dry. | Restart after any point where the tank goes negative. | Θ(n).").refs("LeetCode 134").related("kadane"),
        e("set-cover-greedy", "Greedy set cover", "greedy", "set cover", Kind::Bits, Shape::Params, "m u", "u", set_cover).param("universe", 20.0, 1.0, 64.0, "elements").param("sets", 10.0, 1.0, 1000.0, "sets").about("Cover everything with few sets by always taking the set that covers the most new elements. | Random sets from the seed. | ln n approximation (best possible unless P = NP).").refs("Johnson, 1974; Chvátal, 1979").related("activity-selection"),
        e("egyptian-fraction", "Egyptian fractions (greedy)", "greedy", "unit fractions", Kind::Array, Shape::Params, "k", "k", egyptian).param("p", 4.0, 1.0, 1e6, "numerator").param("q", 13.0, 2.0, 1e6, "denominator").about("Writes a fraction as a sum of different unit fractions. | Largest unit fraction that fits (Fibonacci–Sylvester). | Always terminates.").refs("Fibonacci, Liber Abaci, 1202").related("continued-fraction"),
        dc("karatsuba", "Karatsuba multiplication", "big multiplication", Kind::Bits, Shape::Params, "n^1.585", karatsuba).param("digits", 40.0, 1.0, 5000.0, "digits per operand").about("Multiplies big numbers with three half-size products instead of four. | (a₁B + a₀)(b₁B + b₀) via z₁ = (a₀+a₁)(b₀+b₁) − z₀ − z₂. | Θ(n^{log₂3}).").refs("Karatsuba & Ofman, 1962").related("schoolbook-multiplication,schonhage-strassen").eq(r"T(n)=3T(n/2)+O(n)=O(n^{\log_23})"),
        dc("schoolbook-multiplication", "Schoolbook multiplication", "big multiplication", Kind::Bits, Shape::Params, "n^2", schoolbook).param("digits", 40.0, 1.0, 5000.0, "digits per operand").about("Long multiplication as taught in school. | Every digit times every digit. | Θ(n²).").refs("Knuth, TAOCP vol. 2 §4.3.1").related("karatsuba"),
        dc("strassen", "Strassen matrix multiplication", "matrix multiplication", Kind::Matrix, Shape::Matrix, "n^2.807", strassen).about("Multiplies matrices with 7 half-size products instead of 8. | Seven products M1..M7 recombined (4×4 base case, padded to a power of two). | Θ(n^{log₂7}).").refs("Strassen, Numer. Math. 13, 1969").related("naive-matmul").eq(r"T(n)=7T(n/2)+O(n^2)=O(n^{\log_27})"),
        dc("naive-matmul", "Matrix multiplication (triple loop)", "matrix multiplication", Kind::Matrix, Shape::Matrix, "n^3", naive_matmul).about("Each entry as a row times a column. | i-k-j loop order. | Θ(n³).").refs("folklore").related("strassen"),
        dc("max-subarray-dc", "Maximum subarray (divide and conquer)", "maximum subarray", Kind::Array, Shape::Nums, "n log n", max_sub_dc).param("shift", 20.0, -1e6, 1e6, "subtract from every number").about("Best stretch in the left half, the right half, or crossing the middle. | Crossing sum from the middle outwards. | Θ(n log n).").refs("CLRS §4.1").related("kadane"),
        dc("count-inversions", "Counting inversions (merge sort)", "inversions", Kind::Array, Shape::Nums, "n log n", inversions).about("How many pairs are out of order — how far a list is from sorted. | Merge sort counts the pairs it crosses. | Θ(n log n).").refs("Kleinberg & Tardos §5.3").related("merge-sort"),
        dc("median-two-sorted", "Median of two sorted arrays", "median", Kind::Array, Shape::Nums, "log n", median_two).about("The median of two sorted lists without merging them. | Binary search for a cut with left parts ≤ right parts (the numbers split alternately into two lists). | O(log min(m, n)).").refs("LeetCode 4; Frederickson & Johnson, 1982").related("binary-search,quickselect"),
        dc("tower-of-hanoi", "Tower of Hanoi", "recursion", Kind::Table, Shape::Params, "2^n", hanoi).param("disks", 5.0, 0.0, 20.0, "disks").about("Move a stack of disks to another peg, never a big one on a small one. | Move n−1 aside, the largest across, n−1 back on top. | Exactly 2ⁿ − 1 moves (optimal).").refs("Lucas, 1883").related("gray-code").eq(r"T(n)=2T(n-1)+1=2^n-1"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{generate, run, Input, Registry, Rng};
    use modeldive_core::Json;

    fn n(r: &Registry, id: &str, i: &Input, k: &str) -> f64 {
        let o = run(r.get(id).unwrap_or_else(|| panic!("{id}")), i, 0).out.unwrap_or_else(|e| panic!("{id}: {e}"));
        o.get(k).and_then(|j| j.as_f64().or_else(|| j.as_bool().map(|b| b as u8 as f64))).unwrap_or_else(|| panic!("{id}.{k}: {}", o.to_compact()))
    }

    #[test]
    fn dynamic_programs_against_brute_force() {
        let r = Registry::load(None);
        let mut g = Rng(21);
        for case in 0..25 {
            let len = case % 12 + 1;
            let v: Vec<f64> = (0..len).map(|_| g.below(30) as f64).collect();
            let i = Input::nums(&v).with("capacity", 25.0).with("amount", 23.0).with("target", 31.0);
            // Knapsack brute force.
            let it = super::items(&i);
            let mut best = 0.0f64;
            let mut best_ss = false;
            let mut best_part = usize::MAX;
            let total: usize = v.iter().map(|x| *x as usize).sum();
            for m in 0..(1u32 << len) {
                let (w, val, s): (usize, f64, usize) = (0..len).filter(|k| m >> k & 1 == 1).fold((0, 0.0, 0), |a, k| (a.0 + it[k].0, a.1 + it[k].1, a.2 + v[k] as usize));
                if w <= 25 {
                    best = best.max(val);
                }
                best_ss |= s == 31;
                best_part = best_part.min(total.abs_diff(2 * s));
            }
            assert_eq!(n(&r, "knapsack-01", &i, "value"), best);
            assert_eq!(n(&r, "subset-sum", &i, "possible"), best_ss as u8 as f64);
            assert_eq!(n(&r, "partition-problem", &i, "min_difference"), best_part as f64);
            // LIS both ways vs brute force.
            let lis = (0..(1u32 << len)).filter(|m| { let s: Vec<f64> = (0..len).filter(|k| m >> k & 1 == 1).map(|k| v[k]).collect(); s.windows(2).all(|w| w[0] < w[1]) }).map(|m| m.count_ones()).max().unwrap() as f64;
            assert_eq!(n(&r, "lis-n2", &i, "length"), lis);
            assert_eq!(n(&r, "lis-nlogn", &i, "length"), lis);
            // Max subarray: Kadane = D&C = brute.
            let s = i.clone().with("shift", 15.0);
            let w: Vec<f64> = v.iter().map(|x| x - 15.0).collect();
            let brute = (0..len).flat_map(|a| (a..len).map(move |b| (a, b))).map(|(a, b)| w[a..=b].iter().sum::<f64>()).fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(n(&r, "kadane", &s, "sum"), brute);
            assert_eq!(n(&r, "max-subarray-dc", &s, "sum"), brute);
            // Inversions.
            let inv = (0..len).flat_map(|a| (a + 1..len).map(move |b| (a, b))).filter(|&(a, b)| v[a] > v[b]).count() as f64;
            assert_eq!(n(&r, "count-inversions", &i, "inversions"), inv);
            // Median of two sorted halves = median of all.
            let mut sv = v.clone();
            sv.sort_by(f64::total_cmp);
            let med = if len % 2 == 1 { sv[len / 2] } else { (sv[len / 2 - 1] + sv[len / 2]) / 2.0 };
            assert_eq!(n(&r, "median-two-sorted", &i, "median"), med);
            // Histogram rectangle brute force.
            let hb = (0..len).flat_map(|a| (a..len).map(move |b| (a, b))).map(|(a, b)| v[a..=b].iter().copied().fold(f64::INFINITY, f64::min) * (b - a + 1) as f64).fold(0.0, f64::max);
            assert_eq!(n(&r, "histogram-rectangle", &i, "area"), hb);
            // Optimal BST two ways.
            assert_eq!(n(&r, "optimal-bst", &i, "cost"), n(&r, "optimal-bst-knuth", &i, "cost"));
            // Coin change: min coins by DP ≤ greedy; ways vs brute recursion.
            let coins = super::coins(&i);
            fn ways(c: &[usize], amt: usize) -> f64 {
                if amt == 0 {
                    return 1.0;
                }
                if c.is_empty() {
                    return 0.0;
                }
                (0..=amt / c[0]).map(|k| ways(&c[1..], amt - k * c[0])).sum()
            }
            assert_eq!(n(&r, "coin-change-ways", &i, "ways"), ways(&coins, 23));
            let dpmin = run(r.get("coin-change-min").unwrap(), &i, 0).out.unwrap().get("coins").and_then(Json::as_f64);
            let gr = run(r.get("coin-greedy").unwrap(), &i, 0).out.unwrap().get("coins").and_then(Json::as_f64);
            if let (Some(a), Some(b)) = (dpmin, gr) {
                assert!(a <= b);
            }
            // Rod cutting ≥ selling whole; unbounded ≥ 0/1.
            assert!(n(&r, "knapsack-unbounded", &i, "value") >= n(&r, "knapsack-01", &i, "value"));
            assert!(n(&r, "rod-cutting", &i, "revenue") >= *v.last().unwrap());
            // Fractional ≥ 0/1.
            assert!(n(&r, "fractional-knapsack", &i, "value") >= n(&r, "knapsack-01", &i, "value") - 1e-9);
        }
        // Fixed answers.
        assert_eq!(n(&r, "matrix-chain", &Input::nums(&[10.0, 30.0, 5.0, 60.0]), "cost"), 4500.0);
        assert_eq!(n(&r, "matrix-chain", &Input::nums(&[30.0, 35.0, 15.0, 5.0, 10.0, 20.0, 25.0]), "cost"), 15125.0);
        assert_eq!(n(&r, "rod-cutting", &Input::nums(&[1.0, 5.0, 8.0, 9.0, 10.0, 17.0, 17.0, 20.0]), "revenue"), 22.0);
        assert_eq!(n(&r, "egg-drop", &Input::default().with("eggs", 2.0).with("floors", 100.0), "drops"), 14.0);
        assert_eq!(n(&r, "egg-drop", &Input::default().with("eggs", 1.0).with("floors", 36.0), "drops"), 36.0);
        assert_eq!(n(&r, "catalan-dp", &Input::default().with("n", 10.0), "catalan"), 16796.0);
        assert_eq!(n(&r, "fibonacci-memo", &Input::default().with("n", 50.0), "fib"), 12586269025.0);
        let mut wb = Input::text("catsanddog", "");
        wb.words = vec!["cat".into(), "cats".into(), "and".into(), "sand".into(), "dog".into()];
        assert_eq!(n(&r, "word-break", &wb, "ways"), 2.0);
        assert_eq!(n(&r, "longest-palindromic-subsequence", &Input::text("bbbab", ""), "length"), 4.0);
        assert_eq!(n(&r, "longest-palindromic-subsequence", &Input::text("character", ""), "length"), 5.0);
        assert_eq!(n(&r, "nussinov", &Input::text("GGGAAAUCC", ""), "pairs"), 3.0);
        assert_eq!(n(&r, "tower-of-hanoi", &Input::default().with("disks", 6.0), "moves"), 63.0);
        // Grid paths without walls = binomial coefficient.
        let gp = Input::default().with("walls", 0.0).with("width", 7.0);
        let (w, h, _) = super::super::graph::grid_of(&gp);
        let binom = |n: u64, k: u64| (1..=k).fold(1u64, |a, j| a * (n - k + j) / j) as f64;
        assert_eq!(n(&r, "grid-paths", &gp, "paths"), binom((w + h - 2) as u64, (w - 1) as u64));
        assert_eq!(n(&r, "max-square-submatrix", &gp, "side"), h.min(w) as f64);
        // Text justification: every line fits.
        assert!(n(&r, "text-justification", &Input::text("aaa bb cc ddddd", "").with("width", 6.0), "lines") == 3.0);
        // Karatsuba = schoolbook; big products against u128.
        for seed in 0..10u64 {
            let mut i = Input::default().with("digits", (seed * 37 % 300 + 1) as f64);
            i.seed = seed;
            assert_eq!(run(r.get("karatsuba").unwrap(), &i, 0).out.unwrap().get("product"), run(r.get("schoolbook-multiplication").unwrap(), &i, 0).out.unwrap().get("product"));
        }
        let i = Input::text("123456789012345678", "987654321098765432");
        let want = (123456789012345678u128 * 987654321098765432u128).to_string();
        assert_eq!(run(r.get("karatsuba").unwrap(), &i, 0).out.unwrap().get("product").and_then(Json::as_str), Some(want.as_str()));
        // Strassen = naive.
        for k in [1usize, 3, 4, 7, 12] {
            let i = generate(r.get("strassen").unwrap(), "random", k, k as u64);
            let a = run(r.get("strassen").unwrap(), &i, 0).out.unwrap();
            let b = run(r.get("naive-matmul").unwrap(), &i, 0).out.unwrap();
            let fl = |j: &Json| -> Vec<f64> { j.get("product").and_then(Json::as_array).unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().filter_map(Json::as_f64).collect::<Vec<_>>()).collect() };
            assert!(fl(&a).iter().zip(fl(&b).iter()).all(|(x, y)| (x - y).abs() < 1e-9), "strassen {k}");
        }
        // Intervals: greedy count equals brute force; rooms equal max overlap; weighted ≥ count·1.
        for seed in 0..10u64 {
            let i = generate(r.get("activity-selection").unwrap(), "random", 10, seed);
            let iv = super::intervals(&i);
            let mut best = 0;
            for m in 0..(1u32 << iv.len()) {
                let s: Vec<_> = (0..iv.len()).filter(|k| m >> k & 1 == 1).map(|k| iv[k]).collect();
                if s.iter().enumerate().all(|(a, x)| s.iter().skip(a + 1).all(|y| x.1 <= y.0 || y.1 <= x.0)) {
                    best = best.max(s.len());
                }
            }
            assert_eq!(n(&r, "activity-selection", &i, "count"), best as f64);
            assert!(n(&r, "weighted-interval-scheduling", &i, "weight") >= best as f64);
            let overlap = (0..1000).map(|x| x as f64 / 10.0 + 0.05).map(|x| iv.iter().filter(|v| v.0 <= x && x < v.1).count()).max().unwrap();
            assert!(n(&r, "interval-partitioning", &i, "rooms") >= overlap as f64);
        }
        assert_eq!(n(&r, "set-cover-greedy", &Input::default(), "covers_all"), 1.0);
        assert!(n(&r, "egyptian-fraction", &Input::default(), "error") < 1e-12);
        assert_eq!(n(&r, "job-sequencing", &Input::nums(&[10.0, 11.0, 12.0, 15.0]), "profit"), 38.0);
        // Tree independent set vs brute force on small trees.
        for seed in 0..8u64 {
            let i = generate(r.get("tree-independent-set").unwrap(), "random", 9, seed);
            let nn = i.graph.n;
            let edges: Vec<_> = i.graph.edges.iter().take(nn - 1).collect();
            let mut best = 0.0f64;
            for m in 0..(1u32 << nn) {
                if edges.iter().all(|e| !(m >> e.0 & 1 == 1 && m >> e.1 & 1 == 1)) {
                    best = best.max((0..nn).filter(|k| m >> k & 1 == 1).map(|k| (k % 7 + 1) as f64).sum());
                }
            }
            assert_eq!(n(&r, "tree-independent-set", &i, "weight"), best);
        }
    }
}
