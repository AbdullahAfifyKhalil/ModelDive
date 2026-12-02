//! String algorithms: pattern search, suffix structures, palindromes, distances, alignment.

use super::{e, idx_json, Entry, Frame, Input, Kind, Mat, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

fn tf(t: &mut Tracer, note: impl FnOnce() -> String, text: &[u8], pat: &[u8], at: usize, hi: &[usize], table: &[i64]) {
    t.lazy(note, || Frame::Text { text: String::from_utf8_lossy(text).into(), pat: String::from_utf8_lossy(pat).into(), at, hi: hi.to_vec(), table: table.to_vec() });
}

fn mf(t: &mut Tracer, note: impl FnOnce() -> String, r: usize, c: usize, v: &[f64], hi: (usize, usize)) {
    t.lazy(note, || Frame::Matrix { m: Mat { r, c, v: v.to_vec() }, hi: vec![hi] });
}

fn hits(v: Vec<usize>) -> Res {
    Ok(obj! { "matches" => idx_json(&v), "count" => v.len() })
}

fn tp(i: &Input) -> Result<(&[u8], &[u8]), String> {
    if i.pat.is_empty() {
        return Err("the pattern is empty".into());
    }
    Ok((i.text.as_bytes(), i.pat.as_bytes()))
}

fn naive(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let mut out = Vec::new();
    for a in 0..=s.len().saturating_sub(p.len()) {
        if s.len() < p.len() {
            break;
        }
        let mut k = 0;
        while k < p.len() {
            t.cmp();
            tf(t, || format!("compare text[{}] with pattern[{k}]", a + k), s, p, a, &[a + k], &[]);
            if s[a + k] != p[k] {
                break;
            }
            k += 1;
        }
        if k == p.len() {
            out.push(a);
        }
    }
    hits(out)
}

pub fn prefix_function(p: &[u8], t: &mut Tracer) -> Vec<usize> {
    let mut f = vec![0; p.len()];
    let mut k = 0;
    for q in 1..p.len() {
        while k > 0 && {
            t.cmp();
            p[k] != p[q]
        } {
            k = f[k - 1];
        }
        t.cmp();
        if p[k] == p[q] {
            k += 1;
        }
        f[q] = k;
    }
    f
}

fn kmp(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let f = prefix_function(p, t);
    let tab: Vec<i64> = f.iter().map(|&x| x as i64).collect();
    tf(t, || "failure function".into(), s, p, 0, &[], &tab);
    let mut out = Vec::new();
    let mut k = 0;
    for (q, &c) in s.iter().enumerate() {
        while k > 0 && {
            t.cmp();
            p[k] != c
        } {
            k = f[k - 1];
            tf(t, || format!("mismatch: fall back to {k}"), s, p, q - k, &[q], &tab);
        }
        t.cmp();
        if p[k] == c {
            k += 1;
        }
        tf(t, || format!("text[{q}] matched {k} characters"), s, p, q + 1 - k, &[q], &tab);
        if k == p.len() {
            out.push(q + 1 - k);
            k = f[k - 1];
        }
    }
    hits(out)
}

pub fn z_array(s: &[u8], t: &mut Tracer) -> Vec<usize> {
    let n = s.len();
    let mut z = vec![0; n];
    if n > 0 {
        z[0] = n;
    }
    let (mut l, mut r) = (0, 0);
    for k in 1..n {
        if k < r {
            z[k] = (r - k).min(z[k - l]);
        }
        while k + z[k] < n && {
            t.cmp();
            s[z[k]] == s[k + z[k]]
        } {
            z[k] += 1;
        }
        if k + z[k] > r {
            l = k;
            r = k + z[k];
        }
    }
    z
}

fn z_search(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let mut c = p.to_vec();
    c.push(0);
    c.extend_from_slice(s);
    let z = z_array(&c, t);
    let tab: Vec<i64> = z.iter().skip(p.len() + 1).map(|&x| x as i64).collect();
    tf(t, || "Z values over the text".into(), s, p, 0, &[], &tab);
    hits((0..s.len()).filter(|&k| z[k + p.len() + 1] >= p.len()).collect())
}

fn boyer_moore(i: &Input, t: &mut Tracer) -> Res {
    // Bad-character and good-suffix rules.
    let (s, p) = tp(i)?;
    let m = p.len();
    let mut last = [-1i64; 256];
    for (k, &c) in p.iter().enumerate() {
        last[c as usize] = k as i64;
    }
    // Good suffix shift table (strong rule).
    let mut shift = vec![0usize; m + 1];
    let mut bpos = vec![0usize; m + 1];
    let (mut a, mut b) = (m, m + 1);
    bpos[a] = b;
    while a > 0 {
        while b <= m && p[a - 1] != p[b - 1] {
            if shift[b] == 0 {
                shift[b] = b - a;
            }
            b = bpos[b];
        }
        a -= 1;
        b -= 1;
        bpos[a] = b;
    }
    b = bpos[0];
    for a in 0..=m {
        if shift[a] == 0 {
            shift[a] = b;
        }
        if a == b {
            b = bpos[b];
        }
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at + m <= s.len() {
        let mut j = m as i64 - 1;
        while j >= 0 && {
            t.cmp();
            tf(t, || format!("compare from the right at {}", at + j as usize), s, p, at, &[at + j as usize], &[]);
            p[j as usize] == s[at + j as usize]
        } {
            j -= 1;
        }
        if j < 0 {
            out.push(at);
            at += shift[0];
        } else {
            let bc = (j - last[s[at + j as usize] as usize]).max(1) as usize;
            at += bc.max(shift[j as usize + 1]);
        }
    }
    hits(out)
}

fn horspool(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let m = p.len();
    let mut sh = [m; 256];
    for k in 0..m - 1 {
        sh[p[k] as usize] = m - 1 - k;
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at + m <= s.len() {
        let mut j = m;
        while j > 0 && {
            t.cmp();
            s[at + j - 1] == p[j - 1]
        } {
            j -= 1;
        }
        tf(t, || format!("window at {at}"), s, p, at, &[at + m - 1], &[]);
        if j == 0 {
            out.push(at);
        }
        at += sh[s[at + m - 1] as usize];
    }
    hits(out)
}

fn sunday(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let m = p.len();
    let mut sh = [m + 1; 256];
    for (k, &c) in p.iter().enumerate() {
        sh[c as usize] = m - k;
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at + m <= s.len() {
        let mut j = 0;
        while j < m && {
            t.cmp();
            s[at + j] == p[j]
        } {
            j += 1;
        }
        tf(t, || format!("window at {at}"), s, p, at, &[at], &[]);
        if j == m {
            out.push(at);
        }
        if at + m >= s.len() {
            break;
        }
        at += sh[s[at + m] as usize];
    }
    hits(out)
}

fn rabin_karp(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let m = p.len();
    const B: u64 = 256;
    const M: u64 = 1_000_000_007;
    let mut hp = 0;
    let mut hs = 0;
    let mut pw = 1;
    if s.len() < m {
        return hits(vec![]);
    }
    for k in 0..m {
        hp = (hp * B + p[k] as u64) % M;
        hs = (hs * B + s[k] as u64) % M;
        if k + 1 < m {
            pw = pw * B % M;
        }
    }
    let mut out = Vec::new();
    for at in 0..=s.len() - m {
        t.cmp();
        tf(t, || format!("window hash {hs} vs pattern hash {hp}"), s, p, at, &[at], &[hs as i64, hp as i64]);
        if hs == hp {
            t.op(m as u64);
            if &s[at..at + m] == p {
                out.push(at);
            }
        }
        if at + m < s.len() {
            hs = ((hs + M - s[at] as u64 * pw % M) * B + s[at + m] as u64) % M;
            t.op(1);
        }
    }
    hits(out)
}

fn shift_or(i: &Input, t: &mut Tracer) -> Res {
    let (s, p) = tp(i)?;
    let m = p.len();
    if m > 63 {
        return Err("Shift-Or works on patterns up to 63 characters".into());
    }
    let mut mask = [!0u64; 256];
    for (k, &c) in p.iter().enumerate() {
        mask[c as usize] &= !(1u64 << k);
    }
    let mut st = !0u64;
    let mut out = Vec::new();
    for (k, &c) in s.iter().enumerate() {
        st = (st << 1) | mask[c as usize];
        t.op(1);
        tf(t, || format!("state {:0w$b}", st & ((1u64 << m) - 1), w = m), s, p, (k + 1).saturating_sub(m), &[k], &[]);
        if st & (1u64 << (m - 1)) == 0 {
            out.push(k + 1 - m);
        }
    }
    hits(out)
}

fn words_of(i: &Input) -> Vec<Vec<u8>> {
    let mut w: Vec<Vec<u8>> = i.words.iter().filter(|w| !w.is_empty()).map(|w| w.as_bytes().to_vec()).collect();
    if w.is_empty() && !i.pat.is_empty() {
        w = i.pat.split(',').map(|x| x.trim().as_bytes().to_vec()).filter(|x| !x.is_empty()).collect();
    }
    w
}

fn aho_corasick(i: &Input, t: &mut Tracer) -> Res {
    let words = words_of(i);
    if words.is_empty() {
        return Err("give words to look for".into());
    }
    let s = i.text.as_bytes();
    let mut go: Vec<[usize; 256]> = vec![[usize::MAX; 256]];
    let mut out: Vec<Vec<usize>> = vec![Vec::new()];
    for (wi, w) in words.iter().enumerate() {
        let mut u = 0;
        for &c in w {
            if go[u][c as usize] == usize::MAX {
                go[u][c as usize] = go.len();
                go.push([usize::MAX; 256]);
                out.push(Vec::new());
            }
            u = go[u][c as usize];
            t.op(1);
        }
        out[u].push(wi);
    }
    let mut fail = vec![0; go.len()];
    let mut q = std::collections::VecDeque::new();
    for c in 0..256 {
        if go[0][c] == usize::MAX {
            go[0][c] = 0;
        } else {
            q.push_back(go[0][c]);
        }
    }
    while let Some(u) = q.pop_front() {
        let fo = out[fail[u]].clone();
        out[u].extend(fo);
        for c in 0..256 {
            let v = go[u][c];
            if v != usize::MAX {
                fail[v] = go[fail[u]][c];
                q.push_back(v);
            } else {
                go[u][c] = go[fail[u]][c];
            }
        }
    }
    let mut found = Vec::new();
    let mut u = 0;
    for (k, &c) in s.iter().enumerate() {
        u = go[u][c as usize];
        t.op(1);
        for &wi in &out[u] {
            found.push(Json::Array(vec![(k + 1 - words[wi].len()).into(), String::from_utf8_lossy(&words[wi]).to_string().into()]));
        }
        tf(t, || format!("state {u}"), s, b"", k, &[k], &[u as i64]);
    }
    found.sort_by_key(|j| j.to_compact());
    Ok(obj! { "count" => found.len(), "matches" => Json::Array(found), "states" => go.len() })
}

pub fn suffix_array(s: &[u8], t: &mut Tracer) -> Vec<usize> {
    // Prefix doubling with sorting by (rank, rank at +k).
    let n = s.len();
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rk: Vec<i64> = s.iter().map(|&c| c as i64).collect();
    let mut tmp = vec![0i64; n];
    let mut k = 1;
    if n <= 1 {
        return sa;
    }
    loop {
        let key = |i: usize, rk: &[i64]| (rk[i], if i + k < n { rk[i + k] } else { -1 });
        sa.sort_by(|&a, &b| {
            t.cmp();
            key(a, &rk).cmp(&key(b, &rk))
        });
        tmp[sa[0]] = 0;
        for x in 1..n {
            tmp[sa[x]] = tmp[sa[x - 1]] + (key(sa[x - 1], &rk) < key(sa[x], &rk)) as i64;
        }
        rk.copy_from_slice(&tmp);
        let rr: Vec<i64> = sa.iter().map(|&x| x as i64).collect();
        tf(t, || format!("sorted by the first {} characters", 2 * k), s, b"", 0, &[], &rr);
        if rk[sa[n - 1]] as usize == n - 1 {
            break;
        }
        k *= 2;
    }
    sa
}

fn suffix_array_entry(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let sa = suffix_array(s, t);
    Ok(obj! { "sa" => idx_json(&sa) })
}

pub fn kasai(s: &[u8], sa: &[usize], t: &mut Tracer) -> Vec<usize> {
    let n = s.len();
    let mut rank = vec![0; n];
    for (k, &x) in sa.iter().enumerate() {
        rank[x] = k;
    }
    let mut lcp = vec![0; n];
    let mut h = 0;
    for x in 0..n {
        if rank[x] > 0 {
            let y = sa[rank[x] - 1];
            while x + h < n && y + h < n && {
                t.cmp();
                s[x + h] == s[y + h]
            } {
                h += 1;
            }
            lcp[rank[x]] = h;
            h = h.saturating_sub(1);
        } else {
            h = 0;
        }
    }
    lcp
}

fn lcp_entry(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let sa = suffix_array(s, &mut Tracer::quiet());
    let lcp = kasai(s, &sa, t);
    let l: Vec<i64> = lcp.iter().map(|&x| x as i64).collect();
    tf(t, || "LCP of neighbouring suffixes".into(), s, b"", 0, &[], &l);
    Ok(obj! { "lcp" => idx_json(&lcp), "sa" => idx_json(&sa) })
}

fn longest_repeat(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let sa = suffix_array(s, t);
    let lcp = kasai(s, &sa, t);
    let (k, &len) = lcp.iter().enumerate().max_by_key(|&(k, &l)| (l, std::cmp::Reverse(k))).unwrap_or((0, &0));
    let at = if len > 0 { sa[k] } else { 0 };
    tf(t, || "longest repeated substring".into(), s, &s[at..at + len], at, &(at..at + len).collect::<Vec<_>>(), &[]);
    Ok(obj! { "length" => len, "substring" => String::from_utf8_lossy(&s[at..at + len]).to_string() })
}

fn suffix_automaton(i: &Input, t: &mut Tracer) -> Res {
    // Blumer et al.; counts distinct substrings = Σ (len(v) − len(link(v))).
    let s = i.text.as_bytes();
    let mut len = vec![0usize];
    let mut link = vec![-1i64];
    let mut next: Vec<std::collections::BTreeMap<u8, usize>> = vec![Default::default()];
    let mut last = 0;
    for (k, &c) in s.iter().enumerate() {
        let cur = len.len();
        len.push(len[last] + 1);
        link.push(-1);
        next.push(Default::default());
        let mut p = last as i64;
        while p >= 0 && !next[p as usize].contains_key(&c) {
            next[p as usize].insert(c, cur);
            p = link[p as usize];
            t.op(1);
        }
        if p < 0 {
            link[cur] = 0;
        } else {
            let q = next[p as usize][&c];
            if len[p as usize] + 1 == len[q] {
                link[cur] = q as i64;
            } else {
                let cl = len.len();
                len.push(len[p as usize] + 1);
                link.push(link[q]);
                next.push(next[q].clone());
                while p >= 0 && next[p as usize].get(&c) == Some(&q) {
                    next[p as usize].insert(c, cl);
                    p = link[p as usize];
                    t.op(1);
                }
                link[q] = cl as i64;
                link[cur] = cl as i64;
            }
        }
        last = cur;
        let nodes: Vec<(String, Option<usize>)> = (0..len.len()).map(|v| (format!("{v}:{}", len[v]), if link[v] >= 0 { Some(link[v] as usize) } else { None })).collect();
        t.lazy(|| format!("add '{}' (position {k})", c as char), || Frame::Tree { nodes, hi: vec![cur] });
    }
    let distinct: usize = (1..len.len()).map(|v| len[v] - len[link[v] as usize]).sum();
    Ok(obj! { "states" => len.len(), "distinct_substrings" => distinct })
}

fn manacher(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let mut b = vec![b'#'];
    for &c in s {
        b.push(c);
        b.push(b'#');
    }
    let n = b.len();
    let mut p = vec![0usize; n];
    let (mut c, mut r) = (0usize, 0usize);
    for k in 0..n {
        if k < r {
            p[k] = (r - k).min(p[2 * c - k]);
        }
        while k + p[k] + 1 < n && k > p[k] && {
            t.cmp();
            b[k + p[k] + 1] == b[k - p[k] - 1]
        } {
            p[k] += 1;
        }
        if k + p[k] > r {
            c = k;
            r = k + p[k];
        }
        let tab: Vec<i64> = p.iter().map(|&x| x as i64).collect();
        tf(t, || format!("centre {k}: radius {}", p[k]), &b, b"", 0, &[k], &tab);
    }
    let (k, &len) = p.iter().enumerate().max_by_key(|&(k, &l)| (l, std::cmp::Reverse(k))).unwrap();
    let start = (k - len) / 2;
    Ok(obj! { "length" => len, "palindrome" => String::from_utf8_lossy(&s[start..start + len]).to_string() })
}

fn palin_count(i: &Input, t: &mut Tracer) -> Res {
    // Expand around every centre: number of palindromic substrings.
    let s = i.text.as_bytes();
    let n = s.len();
    let mut c = 0;
    for centre in 0..2 * n {
        let (mut l, mut r) = (centre / 2, centre / 2 + centre % 2);
        while r < n && {
            t.cmp();
            s[l] == s[r]
        } {
            c += 1;
            if l == 0 {
                break;
            }
            l -= 1;
            r += 1;
        }
        tf(t, || format!("centre {}", centre as f64 / 2.0), s, b"", 0, &[centre / 2], &[c]);
    }
    Ok(obj! { "count" => c })
}

fn two(i: &Input) -> (Vec<u8>, Vec<u8>) {
    let b = if !i.pat.is_empty() { i.pat.clone() } else { i.words.first().cloned().unwrap_or_default() };
    (i.text.as_bytes().to_vec(), b.as_bytes().to_vec())
}

fn dp_table(t: &mut Tracer, note: &str, r: usize, c: usize, d: &[usize], hi: (usize, usize)) {
    if t.steps.len() < t.limit {
        mf(t, || note.to_string(), r, c, &d.iter().map(|&x| x as f64).collect::<Vec<_>>(), hi);
    } else {
        t.dropped += 1;
    }
}

fn levenshtein(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let (n, m) = (a.len(), b.len());
    let c = m + 1;
    let mut d = vec![0usize; (n + 1) * c];
    for x in 0..=n {
        d[x * c] = x;
    }
    for y in 0..=m {
        d[y] = y;
    }
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            let sub = d[(x - 1) * c + y - 1] + (a[x - 1] != b[y - 1]) as usize;
            d[x * c + y] = sub.min(d[(x - 1) * c + y] + 1).min(d[x * c + y - 1] + 1);
        }
        dp_table(t, &format!("row {x}"), n + 1, c, &d, (x, m));
    }
    Ok(obj! { "distance" => d[n * c + m] })
}

fn osa(i: &Input, t: &mut Tracer) -> Res {
    // Optimal string alignment (Damerau–Levenshtein without repeated edits of a substring).
    let (a, b) = two(i);
    let (n, m) = (a.len(), b.len());
    let c = m + 1;
    let mut d = vec![0usize; (n + 1) * c];
    for x in 0..=n {
        d[x * c] = x;
    }
    for y in 0..=m {
        d[y] = y;
    }
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            let cost = (a[x - 1] != b[y - 1]) as usize;
            let mut v = (d[(x - 1) * c + y - 1] + cost).min(d[(x - 1) * c + y] + 1).min(d[x * c + y - 1] + 1);
            if x > 1 && y > 1 && a[x - 1] == b[y - 2] && a[x - 2] == b[y - 1] {
                v = v.min(d[(x - 2) * c + y - 2] + 1);
            }
            d[x * c + y] = v;
        }
        dp_table(t, &format!("row {x}"), n + 1, c, &d, (x, m));
    }
    Ok(obj! { "distance" => d[n * c + m] })
}

fn hamming(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    if a.len() != b.len() {
        return Err("Hamming distance needs strings of the same length".into());
    }
    let mut d = 0;
    let mut diff = Vec::new();
    for k in 0..a.len() {
        t.cmp();
        if a[k] != b[k] {
            d += 1;
            diff.push(k);
        }
    }
    tf(t, || format!("{d} positions differ"), &a, &b, 0, &diff, &[]);
    Ok(obj! { "distance" => d })
}

pub fn lcs_table(a: &[u8], b: &[u8], t: &mut Tracer) -> Vec<usize> {
    let (n, m) = (a.len(), b.len());
    let c = m + 1;
    let mut d = vec![0usize; (n + 1) * c];
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            d[x * c + y] = if a[x - 1] == b[y - 1] { d[(x - 1) * c + y - 1] + 1 } else { d[(x - 1) * c + y].max(d[x * c + y - 1]) };
        }
        dp_table(t, &format!("row {x}"), n + 1, c, &d, (x, m));
    }
    d
}

fn lcs(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let d = lcs_table(&a, &b, t);
    let c = b.len() + 1;
    let (mut x, mut y) = (a.len(), b.len());
    let mut out = Vec::new();
    while x > 0 && y > 0 {
        if a[x - 1] == b[y - 1] {
            out.push(a[x - 1]);
            x -= 1;
            y -= 1;
        } else if d[(x - 1) * c + y] >= d[x * c + y - 1] {
            x -= 1;
        } else {
            y -= 1;
        }
    }
    out.reverse();
    Ok(obj! { "length" => d[a.len() * c + b.len()], "lcs" => String::from_utf8_lossy(&out).to_string() })
}

fn hirschberg_len(a: &[u8], b: &[u8], t: &mut Tracer) -> Vec<usize> {
    let mut prev = vec![0; b.len() + 1];
    for &x in a {
        let mut cur = vec![0; b.len() + 1];
        for y in 1..=b.len() {
            t.cmp();
            cur[y] = if x == b[y - 1] { prev[y - 1] + 1 } else { prev[y].max(cur[y - 1]) };
        }
        prev = cur;
    }
    prev
}

fn hirschberg_rec(a: &[u8], b: &[u8], t: &mut Tracer, out: &mut Vec<u8>) {
    if a.is_empty() || b.is_empty() {
        return;
    }
    if a.len() == 1 {
        if b.contains(&a[0]) {
            out.push(a[0]);
        }
        t.op(b.len() as u64);
        return;
    }
    let mid = a.len() / 2;
    let l1 = hirschberg_len(&a[..mid], b, t);
    let ra: Vec<u8> = a[mid..].iter().rev().copied().collect();
    let rb: Vec<u8> = b.iter().rev().copied().collect();
    let l2 = hirschberg_len(&ra, &rb, t);
    let k = (0..=b.len()).max_by_key(|&k| (l1[k] + l2[b.len() - k], std::cmp::Reverse(k))).unwrap();
    hirschberg_rec(&a[..mid], &b[..k], t, out);
    hirschberg_rec(&a[mid..], &b[k..], t, out);
}

fn hirschberg(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let mut out = Vec::new();
    hirschberg_rec(&a, &b, t, &mut out);
    tf(t, || "common subsequence found in linear space".into(), &a, &out, 0, &[], &[]);
    Ok(obj! { "length" => out.len(), "lcs" => String::from_utf8_lossy(&out).to_string() })
}

fn myers(i: &Input, t: &mut Tracer) -> Res {
    // Myers' O(ND) shortest edit script (insertions + deletions).
    let (a, b) = two(i);
    let (n, m) = (a.len() as i64, b.len() as i64);
    let max = (n + m) as usize;
    let off = max as i64;
    let mut v = vec![0i64; 2 * max + 2];
    for d in 0..=max as i64 {
        let mut k = -d;
        while k <= d {
            let mut x = if k == -d || (k != d && v[(off + k - 1) as usize] < v[(off + k + 1) as usize]) { v[(off + k + 1) as usize] } else { v[(off + k - 1) as usize] + 1 };
            let mut y = x - k;
            while x < n && y < m && {
                t.cmp();
                a[x as usize] == b[y as usize]
            } {
                x += 1;
                y += 1;
            }
            v[(off + k) as usize] = x;
            if x >= n && y >= m {
                tf(t, || format!("reached the end with {d} edits"), &a, &b, 0, &[], &[]);
                return Ok(obj! { "edits" => d });
            }
            k += 2;
        }
        let row: Vec<i64> = (-d..=d).map(|k| v[(off + k) as usize]).collect();
        tf(t, || format!("furthest reach with {d} edits"), &a, &b, 0, &[], &row);
    }
    Ok(obj! { "edits" => max })
}

fn lc_substring(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let (n, m) = (a.len(), b.len());
    let c = m + 1;
    let mut d = vec![0usize; (n + 1) * c];
    let (mut best, mut end) = (0, 0);
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            if a[x - 1] == b[y - 1] {
                d[x * c + y] = d[(x - 1) * c + y - 1] + 1;
                if d[x * c + y] > best {
                    best = d[x * c + y];
                    end = x;
                }
            }
        }
        dp_table(t, &format!("row {x}"), n + 1, c, &d, (x, m));
    }
    Ok(obj! { "length" => best, "substring" => String::from_utf8_lossy(&a[end - best..end]).to_string() })
}

fn jaro_winkler(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let (n, m) = (a.len(), b.len());
    if n == 0 && m == 0 {
        return Ok(obj! { "jaro" => 1.0, "jaro_winkler" => 1.0 });
    }
    let w = (n.max(m) / 2).saturating_sub(1);
    let mut ma = vec![false; n];
    let mut mb = vec![false; m];
    let mut matches = 0.0;
    for x in 0..n {
        for y in x.saturating_sub(w)..(x + w + 1).min(m) {
            t.cmp();
            if !mb[y] && a[x] == b[y] {
                ma[x] = true;
                mb[y] = true;
                matches += 1.0;
                break;
            }
        }
    }
    if matches == 0.0 {
        return Ok(obj! { "jaro" => 0.0, "jaro_winkler" => 0.0 });
    }
    let sa: Vec<u8> = (0..n).filter(|&x| ma[x]).map(|x| a[x]).collect();
    let sb: Vec<u8> = (0..m).filter(|&y| mb[y]).map(|y| b[y]).collect();
    let trans = sa.iter().zip(&sb).filter(|(x, y)| x != y).count() as f64 / 2.0;
    let j = (matches / n as f64 + matches / m as f64 + (matches - trans) / matches) / 3.0;
    let l = a.iter().zip(&b).take(4).take_while(|(x, y)| x == y).count() as f64;
    let jw = j + l * 0.1 * (1.0 - j);
    tf(t, || format!("{matches} matches, {trans} transpositions"), &a, &b, 0, &(0..n).filter(|&x| ma[x]).collect::<Vec<_>>(), &[]);
    Ok(obj! { "jaro" => j, "jaro_winkler" => jw })
}

fn soundex(i: &Input, t: &mut Tracer) -> Res {
    let code = |c: u8| match c.to_ascii_lowercase() {
        b'b' | b'f' | b'p' | b'v' => b'1',
        b'c' | b'g' | b'j' | b'k' | b'q' | b's' | b'x' | b'z' => b'2',
        b'd' | b't' => b'3',
        b'l' => b'4',
        b'm' | b'n' => b'5',
        b'r' => b'6',
        b'h' | b'w' => b'-',
        _ => b'0',
    };
    let mut out = Vec::new();
    for w in i.text.split_whitespace() {
        let b: Vec<u8> = w.bytes().filter(|c| c.is_ascii_alphabetic()).collect();
        if b.is_empty() {
            continue;
        }
        let mut s = vec![b[0].to_ascii_uppercase()];
        let mut last = code(b[0]);
        for &c in &b[1..] {
            t.op(1);
            let d = code(c);
            if d == b'-' {
                continue;
            }
            if d != b'0' && d != last {
                s.push(d);
            }
            last = d;
            if s.len() == 4 {
                break;
            }
        }
        while s.len() < 4 {
            s.push(b'0');
        }
        tf(t, || format!("{w} → {}", String::from_utf8_lossy(&s)), w.as_bytes(), &s, 0, &[], &[]);
        out.push(Json::from(String::from_utf8_lossy(&s).to_string()));
    }
    Ok(obj! { "codes" => Json::Array(out) })
}

fn booth(i: &Input, t: &mut Tracer) -> Res {
    // Least rotation (Booth's algorithm).
    let s: Vec<u8> = i.text.bytes().chain(i.text.bytes()).collect();
    let n = s.len();
    let mut f = vec![-1i64; n];
    let mut k = 0usize;
    for j in 1..n {
        let sj = s[j];
        let mut q = f[j - k - 1];
        while q != -1 && {
            t.cmp();
            sj != s[k + q as usize + 1]
        } {
            t.cmp();
            if sj < s[k + q as usize + 1] {
                k = j - q as usize - 1;
            }
            q = f[q as usize];
        }
        t.cmp();
        if sj != s[k + (q + 1) as usize] {
            if sj < s[k] {
                k = j;
            }
            f[j - k] = -1;
        } else {
            f[j - k] = q + 1;
        }
        tf(t, || format!("best start {k}"), &s, b"", k, &[j], &[]);
    }
    let m = i.text.len();
    let rot = if m == 0 { String::new() } else { i.text[k % m..].to_string() + &i.text[..k % m] };
    Ok(obj! { "start" => if m == 0 { 0 } else { k % m }, "rotation" => rot })
}

fn duval(i: &Input, t: &mut Tracer) -> Res {
    // Lyndon factorisation.
    let s = i.text.as_bytes();
    let n = s.len();
    let mut out = Vec::new();
    let mut k = 0;
    while k < n {
        let (mut a, mut b) = (k, k + 1);
        while b < n && {
            t.cmp();
            s[a] <= s[b]
        } {
            if s[a] < s[b] {
                a = k;
            } else {
                a += 1;
            }
            b += 1;
        }
        while k <= a {
            out.push(String::from_utf8_lossy(&s[k..k + b - a]).to_string());
            tf(t, || format!("Lyndon word {}", out.last().unwrap()), s, b"", k, &(k..k + b - a).collect::<Vec<_>>(), &[]);
            k += b - a;
        }
    }
    Ok(obj! { "factors" => Json::Array(out.into_iter().map(Json::from).collect()) })
}

fn wildcard(i: &Input, t: &mut Tracer) -> Res {
    // Glob matching (* and ?) by dynamic programming.
    let (s, p) = (i.text.as_bytes(), i.pat.as_bytes());
    let (n, m) = (s.len(), p.len());
    let c = m + 1;
    let mut d = vec![0usize; (n + 1) * c];
    d[0] = 1;
    for y in 1..=m {
        if p[y - 1] == b'*' {
            d[y] = d[y - 1];
        }
    }
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            d[x * c + y] = match p[y - 1] {
                b'*' => d[(x - 1) * c + y] | d[x * c + y - 1],
                b'?' => d[(x - 1) * c + y - 1],
                ch => d[(x - 1) * c + y - 1] & (ch == s[x - 1]) as usize,
            };
        }
        dp_table(t, &format!("row {x}"), n + 1, c, &d, (x, m));
    }
    Ok(obj! { "matches" => d[n * c + m] == 1 })
}

fn nw(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let (ma, mi, gap) = (i.p("match", 1.0), i.p("mismatch", -1.0), i.p("gap", -2.0));
    let (n, m) = (a.len(), b.len());
    let c = m + 1;
    let mut d = vec![0.0f64; (n + 1) * c];
    for x in 0..=n {
        d[x * c] = x as f64 * gap;
    }
    for y in 0..=m {
        d[y] = y as f64 * gap;
    }
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            let s = if a[x - 1] == b[y - 1] { ma } else { mi };
            d[x * c + y] = (d[(x - 1) * c + y - 1] + s).max(d[(x - 1) * c + y] + gap).max(d[x * c + y - 1] + gap);
        }
        mf(t, || format!("row {x}"), n + 1, c, &d, (x, m));
    }
    // Traceback.
    let (mut x, mut y) = (n, m);
    let (mut ra, mut rb) = (Vec::new(), Vec::new());
    while x > 0 || y > 0 {
        let s = if x > 0 && y > 0 && a[x - 1] == b[y - 1] { ma } else { mi };
        if x > 0 && y > 0 && (d[x * c + y] - (d[(x - 1) * c + y - 1] + s)).abs() < 1e-9 {
            ra.push(a[x - 1]);
            rb.push(b[y - 1]);
            x -= 1;
            y -= 1;
        } else if x > 0 && (d[x * c + y] - (d[(x - 1) * c + y] + gap)).abs() < 1e-9 {
            ra.push(a[x - 1]);
            rb.push(b'-');
            x -= 1;
        } else {
            ra.push(b'-');
            rb.push(b[y - 1]);
            y -= 1;
        }
    }
    ra.reverse();
    rb.reverse();
    Ok(obj! { "score" => d[n * c + m], "a" => String::from_utf8_lossy(&ra).to_string(), "b" => String::from_utf8_lossy(&rb).to_string() })
}

fn sw(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = two(i);
    let (ma, mi, gap) = (i.p("match", 2.0), i.p("mismatch", -1.0), i.p("gap", -1.0));
    let (n, m) = (a.len(), b.len());
    let c = m + 1;
    let mut d = vec![0.0f64; (n + 1) * c];
    let mut best = (0.0, 0, 0);
    for x in 1..=n {
        for y in 1..=m {
            t.cmp();
            let s = if a[x - 1] == b[y - 1] { ma } else { mi };
            let v = (d[(x - 1) * c + y - 1] + s).max(d[(x - 1) * c + y] + gap).max(d[x * c + y - 1] + gap).max(0.0);
            d[x * c + y] = v;
            if v > best.0 {
                best = (v, x, y);
            }
        }
        mf(t, || format!("row {x}"), n + 1, c, &d, (x, m));
    }
    Ok(obj! { "score" => best.0, "end_a" => best.1, "end_b" => best.2 })
}

fn gotoh(i: &Input, t: &mut Tracer) -> Res {
    // Global alignment with affine gaps (open + extend).
    let (a, b) = two(i);
    let (ma, mi, go, ge) = (i.p("match", 1.0), i.p("mismatch", -1.0), i.p("open", -3.0), i.p("extend", -1.0));
    let (n, m) = (a.len(), b.len());
    let ninf = -1e18;
    let c = m + 1;
    let (mut mm, mut ix, mut iy) = (vec![ninf; (n + 1) * c], vec![ninf; (n + 1) * c], vec![ninf; (n + 1) * c]);
    mm[0] = 0.0;
    for x in 1..=n {
        ix[x * c] = go + (x - 1) as f64 * ge;
    }
    for y in 1..=m {
        iy[y] = go + (y - 1) as f64 * ge;
    }
    for x in 1..=n {
        for y in 1..=m {
            t.op(3);
            let s = if a[x - 1] == b[y - 1] { ma } else { mi };
            let k = (x - 1) * c + y - 1;
            mm[x * c + y] = mm[k].max(ix[k]).max(iy[k]) + s;
            let u = (x - 1) * c + y;
            ix[x * c + y] = (mm[u] + go).max(ix[u] + ge).max(iy[u] + go);
            let l = x * c + y - 1;
            iy[x * c + y] = (mm[l] + go).max(iy[l] + ge).max(ix[l] + go);
        }
        let best: Vec<f64> = (0..(n + 1) * c).map(|k| mm[k].max(ix[k]).max(iy[k]).max(-99.0)).collect();
        mf(t, || format!("row {x}"), n + 1, c, &best, (x, m));
    }
    let k = n * c + m;
    Ok(obj! { "score" => mm[k].max(ix[k]).max(iy[k]) })
}

fn rle(i: &Input, t: &mut Tracer) -> Res {
    let s = i.text.as_bytes();
    let mut out = String::new();
    let mut k = 0;
    while k < s.len() {
        let mut j = k;
        while j < s.len() && s[j] == s[k] {
            t.cmp();
            j += 1;
        }
        out.push_str(&format!("{}{}", j - k, s[k] as char));
        tf(t, || format!("run of {} '{}'", j - k, s[k] as char), s, b"", k, &(k..j).collect::<Vec<_>>(), &[]);
        k = j;
    }
    // Decode to check.
    let mut back = String::new();
    let mut num = 0usize;
    for ch in out.chars() {
        if let Some(d) = ch.to_digit(10) {
            num = num * 10 + d as usize;
        } else {
            back.extend(std::iter::repeat_n(ch, num));
            num = 0;
        }
    }
    Ok(obj! { "encoded" => out.as_str(), "round_trip" => back == i.text, "ratio" => out.len() as f64 / s.len().max(1) as f64 })
}

fn str_hash_distinct(i: &Input, t: &mut Tracer) -> Res {
    // Distinct substrings by polynomial hashing (two moduli).
    let s = i.text.as_bytes();
    let n = s.len();
    if n > 2000 {
        return Err("limited to 2000 characters".into());
    }
    let mut set = std::collections::HashSet::new();
    for a in 0..n {
        let (mut h1, mut h2) = (0u64, 0u64);
        for &c in &s[a..] {
            h1 = (h1 * 131 + c as u64) % 1_000_000_007;
            h2 = (h2 * 137 + c as u64) % 998_244_353;
            t.op(1);
            set.insert((h1, h2));
        }
        tf(t, || format!("{} distinct so far", set.len()), s, b"", a, &[a], &[]);
    }
    Ok(obj! { "distinct_substrings" => set.len() })
}

pub fn entries() -> Vec<Entry> {
    let f = "strings";
    let g = |id: &str, name: &str, problem: &str, time: &str, space: &str, fun| e(id, name, f, problem, Kind::Text, Shape::Text, time, space, fun);
    let mtx = |id: &str, name: &str, fam: &str, problem: &str, time: &str, fun| e(id, name, fam, problem, Kind::Matrix, Shape::Text, time, "n m", fun);
    vec![
        g("naive-search", "Naive string search", "pattern search", "n m", "1", naive).about("Tries the pattern at every position of the text. | Compare character by character, move one step on a mismatch. | O(nm) worst, about 2n on random text.").refs("Knuth, Morris & Pratt, 1977 (introduction)").related("kmp,boyer-moore,rabin-karp"),
        g("kmp", "Knuth–Morris–Pratt", "pattern search", "n + m", "m", kmp).about("Searches text without ever stepping back, using what it already matched. | The failure function tells how far the pattern can slide after a mismatch. | Θ(n + m), at most 2n comparisons in the scan.").refs("Knuth, Morris & Pratt, SIAM J. Comput. 6(2), 1977").related("z-algorithm,aho-corasick,naive-search").eq(r"\pi[q]=\max\{k<q : P[0..k)=P[q-k+1..q]\}"),
        g("z-algorithm", "Z-algorithm", "pattern search", "n + m", "n + m", z_search).about("For every position, the length of the longest piece that matches the start. | Z-box [l, r) reuse; search on pattern + separator + text. | Θ(n + m).").refs("Gusfield, Algorithms on Strings, Trees and Sequences, 1997").related("kmp"),
        g("boyer-moore", "Boyer–Moore", "pattern search", "n + m", "m + σ", boyer_moore).worst("n m").about("Compares from the end of the pattern and jumps far ahead on a mismatch. | Bad-character and strong good-suffix rules. | Sublinear on average; O(nm) worst without Galil's rule.").refs("Boyer & Moore, CACM 20(10), 1977").related("horspool,sunday-search,kmp"),
        g("horspool", "Boyer–Moore–Horspool", "pattern search", "n", "σ", horspool).worst("n m").about("A simpler Boyer–Moore that shifts by the last character of the window. | One shift table. | Average O(n/m) on large alphabets.").refs("Horspool, Software P&E 10, 1980").related("boyer-moore"),
        g("sunday-search", "Sunday (quick search)", "pattern search", "n", "σ", sunday).worst("n m").about("Shifts by the character just after the window. | One table, left-to-right compare. | Often faster than Horspool on short patterns.").refs("Sunday, CACM 33(8), 1990").related("horspool"),
        g("rabin-karp", "Rabin–Karp", "pattern search", "n + m", "1", rabin_karp).worst("n m").about("Compares fingerprints (hashes) of the pattern and each window; checks only when they agree. | Rolling polynomial hash mod 1e9+7. | Expected O(n + m).").refs("Karp & Rabin, IBM J. Res. Dev. 31(2), 1987").related("naive-search").eq(r"h(s_{i+1..i+m})=(h(s_{i..i+m-1})-s_iB^{m-1})B+s_{i+m}\bmod M"),
        g("shift-or", "Shift-Or (Bitap)", "pattern search", "n", "σ", shift_or).about("Keeps every partial match as one bit of a machine word. | State = (state << 1) | mask[c]. | Θ(n) for m ≤ 63; the basis of agrep.").refs("Baeza-Yates & Gonnet, CACM 35(10), 1992").related("kmp"),
        g("aho-corasick", "Aho–Corasick", "multi-pattern search", "n + m + z", "m σ", aho_corasick).about("Finds many words in one pass with a trie of the words plus failure links. | Goto/failure automaton; outputs merged along failure links. | Θ(n + Σ|w| + matches).").refs("Aho & Corasick, CACM 18(6), 1975").related("kmp,trie"),
        g("suffix-array", "Suffix array (prefix doubling)", "suffix structures", "n log^2 n", "n", suffix_array_entry).about("All suffixes of the text in alphabetical order, as start positions. | Rank pairs doubled each round (Manber–Myers with comparison sort). | O(n log² n).").refs("Manber & Myers, SIAM J. Comput. 22(5), 1993").related("kasai-lcp,suffix-automaton,bwt"),
        g("kasai-lcp", "Kasai LCP array", "suffix structures", "n", "n", lcp_entry).about("How long neighbouring suffixes in the suffix array agree. | Walks suffixes in text order; the LCP drops by at most one. | Θ(n).").refs("Kasai et al., CPM 2001").related("suffix-array"),
        g("longest-repeated-substring", "Longest repeated substring", "repeats", "n log^2 n", "n", longest_repeat).about("The longest piece of text that appears at least twice. | Maximum of the LCP array. | Suffix array + LCP.").refs("Gusfield, 1997").related("suffix-array,kasai-lcp"),
        g("suffix-automaton", "Suffix automaton", "suffix structures", "n", "n σ", suffix_automaton).about("The smallest machine that accepts every substring of the text. | Online construction with suffix links and clones. | ≤ 2n − 1 states; counts distinct substrings.").refs("Blumer et al., TCS 40, 1985").related("suffix-array"),
        g("manacher", "Manacher's longest palindrome", "palindromes", "n", "n", manacher).about("The longest piece that reads the same backwards, in one pass. | Radii mirrored inside the rightmost palindrome; '#' between characters. | Θ(n).").refs("Manacher, JACM 22(3), 1975").related("palindrome-count"),
        g("palindrome-count", "Palindromic substrings (expand)", "palindromes", "n^2", "1", palin_count).about("Counts every palindromic piece by growing around each centre. | 2n − 1 centres. | O(n²).").refs("folklore").related("manacher"),
        mtx("levenshtein", "Levenshtein distance", f, "edit distance", "n m", levenshtein).about("How many single-letter inserts, deletes or changes turn one word into another. | Wagner–Fischer table. | Θ(nm) time; the text is compared with the pattern.").refs("Levenshtein, 1965; Wagner & Fischer, JACM 21, 1974").related("damerau-osa,lcs,needleman-wunsch").eq(r"D_{i,j}=\min\left(D_{i-1,j}+1,\,D_{i,j-1}+1,\,D_{i-1,j-1}+[a_i\ne b_j]\right)"),
        mtx("damerau-osa", "Damerau (OSA) distance", f, "edit distance (transpositions)", "n m", osa).about("Edit distance that also counts swapping two neighbouring letters as one edit. | Optimal string alignment variant. | Θ(nm).").refs("Damerau, CACM 7(3), 1964").related("levenshtein"),
        g("hamming-distance", "Hamming distance", "Hamming distance", "n", "1", hamming).about("How many positions differ between two strings of equal length. | One pass. | Θ(n).").refs("Hamming, BSTJ 29, 1950").related("levenshtein,hamming-7-4"),
        mtx("lcs", "Longest common subsequence", f, "longest common subsequence", "n m", lcs).about("The longest sequence of letters appearing in both, in order, not necessarily together. | DP table and traceback. | Θ(nm).").refs("Wagner & Fischer, 1974; CLRS §15.4").related("hirschberg,myers-diff,levenshtein").eq(r"L_{i,j}=\begin{cases}L_{i-1,j-1}+1 & a_i=b_j\\ \max(L_{i-1,j},L_{i,j-1}) & \text{otherwise}\end{cases}"),
        g("hirschberg", "Hirschberg (linear-space LCS)", "longest common subsequence", "n m", "n + m", hirschberg).about("Finds the longest common subsequence keeping only two rows of the table. | Divide at the middle row using forward and backward scores. | Θ(nm) time, Θ(n + m) space.").refs("Hirschberg, CACM 18(6), 1975").related("lcs"),
        g("myers-diff", "Myers diff (O(ND))", "edit script", "n d", "n", myers).about("The fewest insertions and deletions to turn one text into another (what diff shows). | Greedy furthest-reaching paths per diagonal. | O((n + m)·D).").refs("Myers, Algorithmica 1, 1986").related("lcs"),
        mtx("longest-common-substring", "Longest common substring", f, "longest common substring", "n m", lc_substring).about("The longest piece that appears in both strings contiguously. | DP on matching suffix lengths. | Θ(nm).").refs("Gusfield, 1997").related("lcs,suffix-array"),
        g("jaro-winkler", "Jaro–Winkler similarity", "string similarity", "n m", "n", jaro_winkler).about("A similarity score for names that rewards matching beginnings. | Matches within a window, half-transpositions, prefix bonus 0.1. | Scores in [0, 1].").refs("Jaro, 1989; Winkler, 1990").related("levenshtein"),
        g("soundex", "Soundex", "phonetic code", "n", "1", soundex).about("Codes names by how they sound so Robert and Rupert match. | First letter + three digits for consonant groups; h/w do not separate. | American Soundex rules.").refs("Russell & Odell, US patent 1261167, 1918").related("jaro-winkler"),
        g("booth-rotation", "Booth's least rotation", "least rotation", "n", "n", booth).about("Which rotation of a word comes first alphabetically. | Failure function over the doubled string. | Θ(n).").refs("Booth, IPL 10(4), 1980").related("kmp,lyndon-duval"),
        g("lyndon-duval", "Duval's Lyndon factorisation", "Lyndon factorisation", "n", "1", duval).about("Splits a word into a non-increasing sequence of Lyndon words. | Three indices, one pass. | Θ(n).").refs("Duval, J. Algorithms 4, 1983; Chen, Fox & Lyndon, 1958").related("booth-rotation"),
        mtx("wildcard-match", "Wildcard matching (* and ?)", f, "glob matching", "n m", wildcard).about("Checks whether a text matches a pattern with * (anything) and ? (one letter). | Boolean DP table. | Θ(nm).").refs("folklore; POSIX fnmatch").related("thompson-regex"),
        g("string-hash-distinct", "Distinct substrings by hashing", "distinct substrings", "n^2", "n^2", str_hash_distinct).about("Counts different pieces of a text using fingerprints. | Double polynomial hashing of all O(n²) substrings. | Probabilistic (collisions very unlikely).").refs("Karp & Rabin, 1987").related("suffix-automaton"),
        g("run-length", "Run-length encoding", "compression", "n", "n", rle).about("Writes 'aaab' as '3a1b'. | Count runs of equal characters; decode to check. | Good only for long runs.").refs("Capon, 1959; Robinson & Cherry, 1967").related("lz77,huffman"),
        mtx("needleman-wunsch", "Needleman–Wunsch", "bioinformatics", "global alignment", "n m", nw).param("match", 1.0, -5.0, 10.0, "match score").param("mismatch", -1.0, -10.0, 5.0, "mismatch score").param("gap", -2.0, -10.0, 0.0, "gap score").about("Lines up two DNA or protein sequences end to end with the best score. | Score table with match/mismatch/gap, traceback. | Θ(nm).").refs("Needleman & Wunsch, J. Mol. Biol. 48(3), 1970").related("smith-waterman,gotoh-affine,levenshtein").eq(r"F_{i,j}=\max\left(F_{i-1,j-1}+s(a_i,b_j),\,F_{i-1,j}+g,\,F_{i,j-1}+g\right)"),
        mtx("smith-waterman", "Smith–Waterman", "bioinformatics", "local alignment", "n m", sw).param("match", 2.0, -5.0, 10.0, "match score").param("mismatch", -1.0, -10.0, 5.0, "mismatch score").param("gap", -1.0, -10.0, 0.0, "gap score").about("Finds the best-matching pieces inside two sequences. | Like Needleman–Wunsch but scores never drop below zero. | Θ(nm).").refs("Smith & Waterman, J. Mol. Biol. 147, 1981").related("needleman-wunsch"),
        mtx("gotoh-affine", "Gotoh (affine gaps)", "bioinformatics", "global alignment (affine gaps)", "n m", gotoh).param("match", 1.0, -5.0, 10.0, "match").param("mismatch", -1.0, -10.0, 5.0, "mismatch").param("open", -3.0, -20.0, 0.0, "gap open").param("extend", -1.0, -10.0, 0.0, "gap extend").about("Alignment where opening a gap costs more than making it longer. | Three tables: match, gap in a, gap in b. | Θ(nm).").refs("Gotoh, J. Mol. Biol. 162, 1982").related("needleman-wunsch"),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::{generate, run, Input, Registry};
    use modeldive_core::Json;

    #[test]
    fn pattern_searches_agree() {
        let r = Registry::load(None);
        let xs = r.problem("pattern search");
        assert!(xs.len() >= 8);
        let naive = r.get("naive-search").unwrap();
        for seed in 0..60 {
            let gen = ["random", "few unique", "adversarial"][seed as usize % 3];
            let i = generate(naive, gen, 10 + seed as usize * 7, seed);
            let mut cases = vec![i.clone()];
            cases.push(Input::text("aaaaaaa", "aa"));
            cases.push(Input::text("abc", "abcd"));
            for i in &cases {
                let want = run(naive, i, 0).out.unwrap().get("matches").cloned();
                for x in &xs {
                    assert_eq!(run(x, i, 0).out.unwrap().get("matches").cloned(), want, "{} on {:?} / {:?}", x.id, i.text, i.pat);
                }
            }
        }
        let mut i = Input::text("ushers", "");
        i.words = vec!["he".into(), "she".into(), "his".into(), "hers".into()];
        let o = run(r.get("aho-corasick").unwrap(), &i, 0).out.unwrap();
        assert_eq!(o.get("count").and_then(Json::as_i64), Some(3));
    }

    #[test]
    fn suffix_structures_and_palindromes() {
        let r = Registry::load(None);
        for text in ["banana", "mississippi", "abracadabra", "aaaa", "a", "abcabcabc"] {
            let i = Input::text(text, "");
            let sa: Vec<usize> = run(r.get("suffix-array").unwrap(), &i, 0).out.unwrap().get("sa").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
            let mut want: Vec<usize> = (0..text.len()).collect();
            want.sort_by_key(|&k| &text[k..]);
            assert_eq!(sa, want, "{text}");
            let lcp: Vec<usize> = run(r.get("kasai-lcp").unwrap(), &i, 0).out.unwrap().get("lcp").and_then(Json::as_array).unwrap().iter().map(|x| x.as_i64().unwrap() as usize).collect();
            for k in 1..sa.len() {
                let (a, b) = (&text.as_bytes()[sa[k - 1]..], &text.as_bytes()[sa[k]..]);
                assert_eq!(lcp[k], a.iter().zip(b).take_while(|(x, y)| x == y).count());
            }
            let mut set = std::collections::HashSet::new();
            for a in 0..text.len() {
                for b in a + 1..=text.len() {
                    set.insert(&text[a..b]);
                }
            }
            assert_eq!(run(r.get("suffix-automaton").unwrap(), &i, 0).out.unwrap().get("distinct_substrings").and_then(Json::as_i64), Some(set.len() as i64));
            assert_eq!(run(r.get("string-hash-distinct").unwrap(), &i, 0).out.unwrap().get("distinct_substrings").and_then(Json::as_i64), Some(set.len() as i64));
            // Longest palindrome by brute force.
            let best = (0..text.len()).flat_map(|a| (a + 1..=text.len()).map(move |b| (a, b))).filter(|&(a, b)| text[a..b].chars().eq(text[a..b].chars().rev())).map(|(a, b)| b - a).max().unwrap();
            assert_eq!(run(r.get("manacher").unwrap(), &i, 0).out.unwrap().get("length").and_then(Json::as_i64), Some(best as i64));
            let cnt = (0..text.len()).flat_map(|a| (a + 1..=text.len()).map(move |b| (a, b))).filter(|&(a, b)| text[a..b].chars().eq(text[a..b].chars().rev())).count();
            assert_eq!(run(r.get("palindrome-count").unwrap(), &i, 0).out.unwrap().get("count").and_then(Json::as_i64), Some(cnt as i64));
            // Least rotation.
            let rot = (0..text.len()).map(|k| text[k..].to_string() + &text[..k]).min().unwrap();
            assert_eq!(run(r.get("booth-rotation").unwrap(), &i, 0).out.unwrap().get("rotation").and_then(Json::as_str), Some(rot.as_str()));
            let f: Vec<String> = run(r.get("lyndon-duval").unwrap(), &i, 0).out.unwrap().get("factors").and_then(Json::as_array).unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            assert_eq!(f.concat(), text);
            assert!(f.windows(2).all(|w| w[0] >= w[1]));
        }
        assert_eq!(run(r.get("longest-repeated-substring").unwrap(), &Input::text("banana", ""), 0).out.unwrap().get("substring").and_then(Json::as_str), Some("ana"));
    }

    #[test]
    fn distances_and_alignment() {
        let r = Registry::load(None);
        let d = |id: &str, a: &str, b: &str, k: &str| run(r.get(id).unwrap(), &Input::text(a, b), 0).out.unwrap().get(k).and_then(Json::as_f64).unwrap();
        assert_eq!(d("levenshtein", "kitten", "sitting", "distance"), 3.0);
        assert_eq!(d("levenshtein", "", "abc", "distance"), 3.0);
        assert_eq!(d("damerau-osa", "ca", "ac", "distance"), 1.0);
        assert_eq!(d("levenshtein", "ca", "ac", "distance"), 2.0);
        assert_eq!(d("hamming-distance", "karolin", "kathrin", "distance"), 3.0);
        for (a, b) in [("AGGTAB", "GXTXAYB"), ("abcbdab", "bdcaba"), ("", "x"), ("same", "same")] {
            let l = d("lcs", a, b, "length");
            assert_eq!(d("hirschberg", a, b, "length"), l, "{a} {b}");
            assert_eq!(d("myers-diff", a, b, "edits"), (a.len() + b.len()) as f64 - 2.0 * l);
        }
        assert_eq!(d("lcs", "AGGTAB", "GXTXAYB", "length"), 4.0);
        assert_eq!(d("longest-common-substring", "xabcdey", "zzabcdq", "length"), 4.0);
        let jw = d("jaro-winkler", "MARTHA", "MARHTA", "jaro_winkler");
        assert!((jw - 0.9611).abs() < 1e-3, "{jw}");
        let s = run(r.get("soundex").unwrap(), &Input::text("Robert Rupert Tymczak Ashcraft Pfister", ""), 0).out.unwrap();
        assert_eq!(s.get("codes").unwrap().to_compact(), r#"["R163","R163","T522","A261","P236"]"#);
        assert_eq!(run(r.get("wildcard-match").unwrap(), &Input::text("adceb", "*a*b"), 0).out.unwrap().get("matches").and_then(Json::as_bool), Some(true));
        assert_eq!(run(r.get("wildcard-match").unwrap(), &Input::text("acdcb", "a*c?b"), 0).out.unwrap().get("matches").and_then(Json::as_bool), Some(false));
        // Needleman–Wunsch: score of the produced alignment equals the reported score.
        let o = run(r.get("needleman-wunsch").unwrap(), &Input::text("GATTACA", "GCATGCU").with("gap", -1.0), 0).out.unwrap();
        let (a, b) = (o.get("a").and_then(Json::as_str).unwrap(), o.get("b").and_then(Json::as_str).unwrap());
        let sc: f64 = a.bytes().zip(b.bytes()).map(|(x, y)| if x == b'-' || y == b'-' { -1.0 } else if x == y { 1.0 } else { -1.0 }).sum();
        assert_eq!(sc, o.get("score").and_then(Json::as_f64).unwrap());
        assert_eq!(sc, 0.0);
        // Smith–Waterman: Wikipedia example TGTTACGG / GGTTGACTA with +3/−3/−2 gives 13.
        let mut i = Input::text("TGTTACGG", "GGTTGACTA");
        i.params = vec![("match".into(), 3.0), ("mismatch".into(), -3.0), ("gap".into(), -2.0)];
        assert_eq!(run(r.get("smith-waterman").unwrap(), &i, 0).out.unwrap().get("score").and_then(Json::as_f64), Some(13.0));
        // Affine with open = extend equals linear gaps.
        let mut i = Input::text("GATTACA", "GCATGCU");
        i.params = vec![("open".into(), -1.0), ("extend".into(), -1.0)];
        assert_eq!(run(r.get("gotoh-affine").unwrap(), &i, 0).out.unwrap().get("score").and_then(Json::as_f64), Some(0.0));
        let o = run(r.get("run-length").unwrap(), &Input::text("aaabccdddd", ""), 0).out.unwrap();
        assert_eq!(o.get("encoded").and_then(Json::as_str), Some("3a1b2c4d"));
    }
}
