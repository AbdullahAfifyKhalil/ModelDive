//! Bioinformatics algorithms, round two (ROADMAP 6v): progressive multiple sequence alignment,
//! BLAST-style seeding with Karlin–Altschul E-values, overlap–layout–consensus assembly (toy), a
//! pileup variant caller, and maximum-likelihood phylogenetics (JC69 / K80, Felsenstein pruning,
//! branch-length optimisation and NNI). Each traces its steps for the Algorithms tab; [`entries`]
//! is appended to [`crate::bio::entries`].

use crate::algo::{e, Entry, Frame, Input, Kind, Mat, Res, Shape, Tracer};
use crate::bio::{nw, random_dna};
use modeldive_core::bio::{Sam, SamRec};
use modeldive_core::{obj, Json};

fn lcg(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64)
}

// ---------------------------------------------------------------- progressive MSA

/// Sum-of-pairs column score of two profiles (columns of residues / '-').
fn col_score(x: &[u8], y: &[u8], ma: f64, mi: f64, gap: f64) -> f64 {
    let mut s = 0.0;
    for &a in x {
        for &b in y {
            s += match (a, b) {
                (b'-', b'-') => 0.0,
                (b'-', _) | (_, b'-') => gap,
                _ if a.eq_ignore_ascii_case(&b) => ma,
                _ => mi,
            };
        }
    }
    s / (x.len() * y.len()) as f64
}

/// Align two profiles (rows of equal length each) by Needleman–Wunsch on columns.
pub fn align_profiles(p: &[String], q: &[String], ma: f64, mi: f64, gap: f64, t: &mut Tracer) -> Vec<String> {
    let lp = p[0].len();
    let lq = q[0].len();
    let col = |r: &[String], j: usize| -> Vec<u8> { r.iter().map(|s| s.as_bytes()[j]).collect() };
    let pc: Vec<Vec<u8>> = (0..lp).map(|j| col(p, j)).collect();
    let qc: Vec<Vec<u8>> = (0..lq).map(|j| col(q, j)).collect();
    let gp: Vec<u8> = vec![b'-'; p.len()];
    let gq: Vec<u8> = vec![b'-'; q.len()];
    let mut h = vec![vec![0.0; lq + 1]; lp + 1];
    for i in 1..=lp {
        h[i][0] = h[i - 1][0] + col_score(&pc[i - 1], &gq, ma, mi, gap);
    }
    for j in 1..=lq {
        h[0][j] = h[0][j - 1] + col_score(&gp, &qc[j - 1], ma, mi, gap);
    }
    for i in 1..=lp {
        for j in 1..=lq {
            t.op(1);
            let d = h[i - 1][j - 1] + col_score(&pc[i - 1], &qc[j - 1], ma, mi, gap);
            let u = h[i - 1][j] + col_score(&pc[i - 1], &gq, ma, mi, gap);
            let l = h[i][j - 1] + col_score(&gp, &qc[j - 1], ma, mi, gap);
            h[i][j] = d.max(u).max(l);
        }
    }
    let (mut i, mut j) = (lp, lq);
    let mut cols: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    let mut path = Vec::new();
    while i > 0 || j > 0 {
        path.push((i, j));
        if i > 0 && j > 0 && (h[i][j] - (h[i - 1][j - 1] + col_score(&pc[i - 1], &qc[j - 1], ma, mi, gap))).abs() < 1e-9 {
            cols.push((Some(i - 1), Some(j - 1)));
            i -= 1;
            j -= 1;
        } else if i > 0 && (j == 0 || (h[i][j] - (h[i - 1][j] + col_score(&pc[i - 1], &gq, ma, mi, gap))).abs() < 1e-9) {
            cols.push((Some(i - 1), None));
            i -= 1;
        } else {
            cols.push((None, Some(j - 1)));
            j -= 1;
        }
    }
    cols.reverse();
    if t.want() {
        let mut m = Mat::new(lp + 1, lq + 1);
        for (a, row) in h.iter().enumerate() {
            for (b, &x) in row.iter().enumerate() {
                m.set(a, b, x);
            }
        }
        t.step(format!("profile alignment {}×{} rows", p.len(), q.len()), Frame::Matrix { m, hi: path });
    }
    let mut out: Vec<String> = vec![String::new(); p.len() + q.len()];
    for (a, b) in cols {
        for (r, s) in p.iter().enumerate() {
            out[r].push(a.map(|k| s.as_bytes()[k] as char).unwrap_or('-'));
        }
        for (r, s) in q.iter().enumerate() {
            out[p.len() + r].push(b.map(|k| s.as_bytes()[k] as char).unwrap_or('-'));
        }
    }
    out
}

/// Progressive MSA: pairwise NW distances (1 − identity), UPGMA guide tree, profile–profile
/// merges up the tree. Returns the aligned rows in input order and the merge order.
pub fn progressive_msa(seqs: &[String], ma: f64, mi: f64, gap: f64, t: &mut Tracer) -> (Vec<String>, Vec<(usize, usize)>) {
    let n = seqs.len();
    if n < 2 {
        return (seqs.to_vec(), vec![]);
    }
    let mut d = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            let a = nw(&seqs[i], &seqs[j], ma, mi, gap, None, &mut Tracer::quiet());
            let cols = a.a.len().max(1);
            let same = a.a.bytes().zip(a.b.bytes()).filter(|(x, y)| x == y && *x != b'-').count();
            d[i][j] = 1.0 - same as f64 / cols as f64;
            d[j][i] = d[i][j];
        }
    }
    // UPGMA clusters: each holds (member indices, aligned rows).
    let mut cl: Vec<Option<(Vec<usize>, Vec<String>)>> = (0..n).map(|i| Some((vec![i], vec![seqs[i].clone()]))).collect();
    let mut dd = d.clone();
    let mut order = Vec::new();
    for _ in 1..n {
        let mut best = (f64::INFINITY, 0, 0);
        for i in 0..cl.len() {
            for j in i + 1..cl.len() {
                if cl[i].is_some() && cl[j].is_some() && dd[i][j] < best.0 {
                    best = (dd[i][j], i, j);
                }
            }
        }
        let (_, i, j) = best;
        let (mi_, ri) = cl[i].take().unwrap();
        let (mj, rj) = cl[j].take().unwrap();
        let rows = align_profiles(&ri, &rj, ma, mi, gap, t);
        let (si, sj) = (mi_.len() as f64, mj.len() as f64);
        let mut mem = mi_;
        mem.extend(mj);
        let k = cl.len();
        for r in dd.iter_mut() {
            r.push(0.0);
        }
        let mut nr = vec![0.0; k + 1];
        for x in 0..k {
            if cl[x].is_some() {
                nr[x] = (si * dd[i][x] + sj * dd[j][x]) / (si + sj);
                dd[x][k] = nr[x];
            }
        }
        dd.push(nr);
        order.push((i, j));
        cl.push(Some((mem, rows)));
    }
    let (mem, rows) = cl.into_iter().flatten().next().unwrap();
    let mut out = vec![String::new(); n];
    for (m, r) in mem.into_iter().zip(rows) {
        out[m] = r;
    }
    if t.want() {
        t.step("final alignment", Frame::Table { rows: out.iter().enumerate().map(|(i, r)| (format!("seq{}", i + 1), r.clone())).collect(), hi: vec![] });
    }
    (out, order)
}

/// Sum-of-pairs score of an alignment (gap–gap scores 0).
pub fn sp_score(rows: &[String], ma: f64, mi: f64, gap: f64) -> f64 {
    let l = rows.first().map(|r| r.len()).unwrap_or(0);
    let mut s = 0.0;
    for j in 0..l {
        let c: Vec<u8> = rows.iter().map(|r| r.as_bytes()[j]).collect();
        for a in 0..c.len() {
            for b in a + 1..c.len() {
                s += col_score(&[c[a]], &[c[b]], ma, mi, gap);
            }
        }
    }
    s
}

// ---------------------------------------------------------------- BLAST-style seeding + Karlin–Altschul

/// Karlin–Altschul λ for a DNA match/mismatch score with uniform base frequencies: the positive
/// root of Σ p_i p_j e^{λ s_ij} = 1 (bisection). Returns `0.0` if the scoring system does not
/// have negative expected score (`0.25·ma + 0.75·mi < 0`) and `ma > 0 > mi`.
pub fn ka_lambda(ma: f64, mi: f64) -> f64 {
    if !ma.is_finite() || !mi.is_finite() || ma <= 0.0 || mi >= 0.0 || 0.25 * ma + 0.75 * mi >= 0.0 {
        return 0.0;
    }
    let f = |l: f64| 0.25 * (l * ma).exp() + 0.75 * (l * mi).exp() - 1.0;
    let (mut lo, mut hi) = (1e-6, 1.0);
    while f(hi) < 0.0 && hi < 1e6 {
        hi *= 2.0;
    }
    if !(f(hi) >= 0.0) {
        return 0.0;
    }
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if f(m) < 0.0 {
            lo = m
        } else {
            hi = m
        }
    }
    0.5 * (lo + hi)
}

/// Karlin–Altschul K for a few standard ungapped DNA scores (NCBI BLAST tables); others use the
/// rough approximation K ≈ 0.1 (stated as approximate in the result).
pub fn ka_k(ma: f64, mi: f64) -> (f64, bool) {
    match (ma as i64, mi as i64) {
        (1, -2) => (0.46, true),
        (1, -3) => (0.711, true),
        (1, -4) => (0.93, true),
        (2, -3) => (0.21, true),
        (1, -1) => (0.20, true),
        _ => (0.1, false),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hsp {
    pub q_start: usize,
    pub s_start: usize,
    pub len: usize,
    pub score: f64,
    pub bits: f64,
    pub evalue: f64,
}

/// BLASTN-style search: exact word seeds of length `w`, ungapped X-drop extension both ways,
/// E = K·m·n·e^{−λS}; bit score S' = (λS − ln K)/ln 2. HSPs sorted by E-value.
pub fn blast(query: &str, subject: &str, w: usize, ma: f64, mi: f64, xdrop: f64, t: &mut Tracer) -> Vec<Hsp> {
    let q = query.as_bytes();
    let s = subject.as_bytes();
    let lam = ka_lambda(ma, mi);
    let (k, _) = ka_k(ma, mi);
    let mut words: std::collections::HashMap<&[u8], Vec<usize>> = Default::default();
    if w == 0 || q.len() < w || s.len() < w {
        return vec![];
    }
    for i in 0..=q.len() - w {
        words.entry(&q[i..i + w]).or_default().push(i);
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for j in 0..=s.len() - w {
        let Some(hits) = words.get(&s[j..j + w]) else { continue };
        for &i in hits {
            t.cmp();
            let diag = j as isize - i as isize;
            if seen.contains(&(diag, i / w.max(1))) {
                continue;
            }
            // Extend right.
            let sc = |a: usize, b: usize| if q[a] == s[b] { ma } else { mi };
            let mut best = w as f64 * ma;
            let mut cur = best;
            let mut r = 0;
            let mut x = 0;
            while i + w + x < q.len() && j + w + x < s.len() {
                cur += sc(i + w + x, j + w + x);
                x += 1;
                if cur > best {
                    best = cur;
                    r = x;
                } else if best - cur > xdrop {
                    break;
                }
            }
            let mut cur = best;
            let mut l = 0;
            let mut x = 0;
            while i > x && j > x {
                cur += sc(i - x - 1, j - x - 1);
                x += 1;
                if cur > best {
                    best = cur;
                    l = x;
                } else if best - cur > xdrop {
                    break;
                }
            }
            let (qs, ss, len) = (i - l, j - l, l + w + r);
            for p in (qs..qs + len).step_by(w.max(1)) {
                seen.insert((diag, p / w.max(1)));
            }
            let ev = k * q.len() as f64 * s.len() as f64 * (-lam * best).exp();
            let bits = (lam * best - k.ln()) / std::f64::consts::LN_2;
            if t.want() {
                t.step(format!("seed q{i} s{j} → HSP len {len}, S={best}, E={ev:.2e}"), Frame::Text { text: subject.to_string(), pat: String::from_utf8_lossy(&q[qs..qs + len]).into_owned(), at: ss, hi: (ss..ss + len).collect(), table: vec![] });
            }
            out.push(Hsp { q_start: qs, s_start: ss, len, score: best, bits, evalue: ev });
        }
    }
    out.sort_by(|a, b| a.evalue.total_cmp(&b.evalue));
    out.dedup_by(|a, b| a.q_start == b.q_start && a.s_start == b.s_start && a.len == b.len);
    out
}

/// One direction of a gapped X-drop extension with affine gaps (a gap of g letters costs
/// `go + g·ge`), starting right after the seed: `q` and `s` are read forward. Returns the best
/// score, the query / subject letters covered and the edit string (M; I = query letter against a
/// gap; D = subject letter against a gap). Cells more than `xdrop` below the best so far are
/// pruned and the extension stops at a row with no live cell (Zhang et al. 2000, full rows).
pub fn xdrop_gapped(q: &[u8], s: &[u8], ma: f64, mi: f64, go: f64, ge: f64, xdrop: f64) -> (f64, usize, usize, String) {
    const NEG: f64 = -1e18;
    let (n, m) = (q.len().min(4000), s.len().min(4000));
    // Per cell: H (best), E (ends consuming subject), F (ends consuming query); traceback bits:
    // H from 0 diag / 1 E / 2 F; bit 4: E extended; bit 8: F extended.
    let mut hp = vec![NEG; m + 1];
    let mut fp = vec![NEG; m + 1];
    let mut tb: Vec<Vec<u8>> = Vec::with_capacity(n + 1);
    let (mut best, mut ba, mut bb) = (0.0f64, 0usize, 0usize);
    // Row 0: only gaps consuming subject.
    {
        let mut rt = vec![0u8; m + 1];
        hp[0] = 0.0;
        let mut e = NEG;
        for b in 1..=m {
            let (open, ext) = (hp[b - 1] - go - ge, e - ge);
            e = open.max(ext);
            if e < best - xdrop {
                break;
            }
            hp[b] = e;
            rt[b] = 1 | if ext > open { 4 } else { 0 };
        }
        tb.push(rt);
    }
    for a in 1..=n {
        let mut h = vec![NEG; m + 1];
        let mut f = vec![NEG; m + 1];
        let mut rt = vec![0u8; m + 1];
        let mut e = NEG;
        let mut live = false;
        for b in 0..=m {
            let (fo, fx) = (hp[b] - go - ge, fp[b] - ge);
            f[b] = fo.max(fx);
            let mut v = f[b];
            let mut d = 2 | if fx > fo { 8 } else { 0 };
            if b > 0 {
                let (eo, ex) = (h[b - 1] - go - ge, e - ge);
                e = eo.max(ex);
                if e > v {
                    v = e;
                    d = 1 | if ex > eo { 4 } else { 0 } | (d & 8);
                } else {
                    d |= if ex > eo { 4 } else { 0 };
                }
                if hp[b - 1] > NEG / 2.0 {
                    let x = hp[b - 1] + if q[a - 1].eq_ignore_ascii_case(&s[b - 1]) { ma } else { mi };
                    if x >= v {
                        v = x;
                        d &= !3;
                    }
                }
            }
            if v < best - xdrop {
                h[b] = NEG;
                f[b] = NEG;
                if b > 0 {
                    e = NEG;
                }
                continue;
            }
            h[b] = v;
            rt[b] = d;
            live = true;
            if v > best {
                (best, ba, bb) = (v, a, b);
            }
        }
        tb.push(rt);
        hp = h;
        fp = f;
        if !live {
            break;
        }
    }
    // Traceback from the best cell (state machine over H / E / F).
    let (mut a, mut b) = (ba, bb);
    let mut st = 0u8;
    let mut ops = Vec::new();
    while a > 0 || b > 0 {
        let d = tb[a][b];
        if st == 0 {
            st = d & 3;
        }
        match st {
            0 => {
                ops.push(b'M');
                a -= 1;
                b -= 1;
            }
            1 => {
                ops.push(b'D');
                st = if d & 4 != 0 { 1 } else { 0 };
                b -= 1;
            }
            _ => {
                ops.push(b'I');
                st = if d & 8 != 0 { 2 } else { 0 };
                a -= 1;
            }
        }
        if a == 0 && b == 0 {
            break;
        }
    }
    ops.reverse();
    (best, ba, bb, String::from_utf8(ops).unwrap())
}

#[derive(Clone, Debug, PartialEq)]
pub struct GappedHsp {
    pub q_start: usize,
    pub q_end: usize,
    pub s_start: usize,
    pub s_end: usize,
    pub score: f64,
    pub bits: f64,
    pub evalue: f64,
    /// Edit string over the alignment (M, I, D).
    pub ops: String,
}

/// Score of an edit string (for checking the traceback against the DP score).
pub fn ops_score(q: &[u8], s: &[u8], ops: &str, ma: f64, mi: f64, go: f64, ge: f64) -> f64 {
    let (mut a, mut b, mut sc) = (0, 0, 0.0);
    let mut prev = b'M';
    for o in ops.bytes() {
        match o {
            b'M' => {
                sc += if q[a].eq_ignore_ascii_case(&s[b]) { ma } else { mi };
                a += 1;
                b += 1;
            }
            b'I' => {
                sc -= ge + if prev == b'I' { 0.0 } else { go };
                a += 1;
            }
            _ => {
                sc -= ge + if prev == b'D' { 0.0 } else { go };
                b += 1;
            }
        }
        prev = o;
    }
    sc
}

/// Gapped BLASTN: the ungapped HSPs of `blast` whose score reaches `trigger` are re-extended
/// with affine gaps (X-drop `xdrop_g`) both ways from the middle of the HSP's seed; overlapping
/// results are merged (best kept). Statistics use the ungapped λ, K (NCBI's blastn table gives
/// the same λ = 1.374, K = 0.711 for 1/−3 with gap costs 5/2; other score sets are approximate).
#[allow(clippy::too_many_arguments)]
pub fn blast_gapped(query: &str, subject: &str, w: usize, ma: f64, mi: f64, go: f64, ge: f64, xdrop_g: f64, trigger: f64, t: &mut Tracer) -> Vec<GappedHsp> {
    let (q, s) = (query.as_bytes(), subject.as_bytes());
    let lam = ka_lambda(ma, mi);
    let (k, _) = ka_k(ma, mi);
    let mut out: Vec<GappedHsp> = Vec::new();
    for h in blast(query, subject, w, ma, mi, 20.0, &mut Tracer::quiet()) {
        if h.score < trigger {
            continue;
        }
        if out.iter().any(|g| h.q_start >= g.q_start && h.q_start + h.len <= g.q_end && h.s_start >= g.s_start && h.s_start + h.len <= g.s_end) {
            continue;
        }
        // Anchor: the middle of the ungapped HSP; extend right from it and left (reversed).
        let (qa, sa) = (h.q_start + h.len / 2, h.s_start + h.len / 2);
        let (sr, qr, srr, opr) = xdrop_gapped(&q[qa..], &s[sa..], ma, mi, go, ge, xdrop_g);
        let qrev: Vec<u8> = q[..qa].iter().rev().copied().collect();
        let srev: Vec<u8> = s[..sa].iter().rev().copied().collect();
        let (sl, ql, sll, opl) = xdrop_gapped(&qrev, &srev, ma, mi, go, ge, xdrop_g);
        let ops: String = opl.chars().rev().chain(opr.chars()).collect();
        let score = sl + sr;
        let g = GappedHsp { q_start: qa - ql, q_end: qa + qr, s_start: sa - sll, s_end: sa + srr, score, bits: (lam * score - k.ln()) / std::f64::consts::LN_2, evalue: k * q.len() as f64 * s.len() as f64 * (-lam * score).exp(), ops };
        t.cmp();
        if t.want() {
            t.step(format!("gapped q{}–{} s{}–{}: S={score}, E={:.2e}", g.q_start, g.q_end, g.s_start, g.s_end, g.evalue), Frame::Text { text: subject.to_string(), pat: query[g.q_start..g.q_end].to_string(), at: g.s_start, hi: (g.s_start..g.s_end).collect(), table: vec![] });
        }
        out.push(g);
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<GappedHsp> = Vec::new();
    for g in out {
        if !kept.iter().any(|k| g.q_start < k.q_end && k.q_start < g.q_end && g.s_start < k.s_end && k.s_start < g.s_end) {
            kept.push(g);
        }
    }
    kept
}

// ---------------------------------------------------------------- OLC assembly

/// Longest exact suffix(a)–prefix(b) overlap of at least `min`.
fn overlap(a: &str, b: &str, min: usize) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let top = a.len().min(b.len()).saturating_sub(1);
    (min..=top).rev().find(|&l| a[a.len() - l..] == b[..l]).unwrap_or(0)
}

/// Toy overlap–layout–consensus: overlap graph of exact suffix–prefix matches, contained reads
/// dropped, greedy best-overlap layout into paths, consensus by majority over the layout.
pub fn olc(reads: &[String], min: usize, t: &mut Tracer) -> Vec<String> {
    let mut rs: Vec<String> = reads.to_vec();
    rs.sort();
    rs.dedup();
    let keep: Vec<String> = rs.iter().filter(|r| !rs.iter().any(|o| o != *r && o.contains(r.as_str()))).cloned().collect();
    let n = keep.len();
    let mut edges = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j {
                t.cmp();
                let o = overlap(&keep[i], &keep[j], min);
                if o > 0 {
                    edges.push((o, i, j));
                }
            }
        }
    }
    edges.sort_by(|a, b| b.cmp(a));
    let mut next: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut has_prev = vec![false; n];
    // Union-find to avoid cycles.
    let mut uf: Vec<usize> = (0..n).collect();
    fn find(u: &mut [usize], x: usize) -> usize {
        let mut r = x;
        while u[r] != r {
            r = u[r];
        }
        u[x] = r;
        r
    }
    for &(o, i, j) in &edges {
        if next[i].is_none() && !has_prev[j] {
            let (a, b) = (find(&mut uf, i), find(&mut uf, j));
            if a != b {
                uf[a] = b;
                next[i] = Some((j, o));
                has_prev[j] = true;
                if t.want() {
                    let node: Vec<f64> = (0..n).map(|k| if has_prev[k] || next[k].is_some() { 1.0 } else { 0.0 }).collect();
                    t.step(format!("layout: read {i} → {j} (overlap {o})"), Frame::Graph { node, hi: vec![i, j], edges: vec![], done: vec![] });
                }
            }
        }
    }
    let mut contigs = Vec::new();
    for s in 0..n {
        if has_prev[s] {
            continue;
        }
        // Layout: offsets of each read; consensus by majority.
        let mut lay = vec![(s, 0usize)];
        let mut cur = s;
        let mut off = 0;
        while let Some((j, o)) = next[cur] {
            off += keep[cur].len() - o;
            lay.push((j, off));
            cur = j;
        }
        let len = lay.iter().map(|&(r, o)| o + keep[r].len()).max().unwrap_or(0);
        let mut cnt = vec![[0usize; 5]; len];
        for &(r, o) in &lay {
            for (k, c) in keep[r].bytes().enumerate() {
                let b = match c {
                    b'A' => 0,
                    b'C' => 1,
                    b'G' => 2,
                    b'T' => 3,
                    _ => 4,
                };
                cnt[o + k][b] += 1;
            }
        }
        let c: String = cnt.iter().map(|v| b"ACGTN"[(0..5).max_by_key(|&b| (v[b], 5 - b)).unwrap()] as char).collect();
        contigs.push(c);
    }
    contigs.sort_by_key(|c| std::cmp::Reverse(c.len()));
    contigs
}

// ---------------------------------------------------------------- pileup variant caller

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// 1-based position.
    pub pos: usize,
    pub ref_base: char,
    pub alt: char,
    pub depth: usize,
    pub alt_count: usize,
    /// "0/1" or "1/1".
    pub gt: &'static str,
    /// Phred-scaled quality from a binomial genotype likelihood ratio (error rate `err`).
    pub qual: f64,
}

/// Per-base pileup counts (A, C, G, T) of SNV observations on reference `rname` (M/=/X ops only;
/// insertions and deletions are skipped).
pub fn pileup(sam: &Sam, rname: &str, len: usize, min_bq: u8) -> Vec<[usize; 4]> {
    let mut p = vec![[0usize; 4]; len];
    for r in sam.recs.iter().filter(|r: &&SamRec| r.rname == rname && r.pos > 0 && r.flag & 0x4 == 0) {
        let mut rp = r.pos as usize - 1;
        let mut qp = 0usize;
        for &(n, op) in &r.cigar {
            let n = n as usize;
            match op {
                'M' | '=' | 'X' => {
                    for k in 0..n {
                        let b = r.seq.as_bytes().get(qp + k).copied().unwrap_or(b'N');
                        let q = r.qual.get(qp + k).copied().unwrap_or(40);
                        let bi = match b.to_ascii_uppercase() {
                            b'A' => 0,
                            b'C' => 1,
                            b'G' => 2,
                            b'T' => 3,
                            _ => 9,
                        };
                        if bi < 4 && q >= min_bq && rp + k < len {
                            p[rp + k][bi] += 1;
                        }
                    }
                    rp += n;
                    qp += n;
                }
                'I' | 'S' => qp += n,
                'D' | 'N' => rp += n,
                _ => {}
            }
        }
    }
    p
}

/// Simple SNV caller: at each position with depth ≥ `min_depth`, the top non-reference base is
/// called when its fraction ≥ `min_frac`; genotype hom-alt above 0.8. Quality = 10·log10 of the
/// likelihood ratio of the called genotype against hom-ref under a per-base error rate.
pub fn call_variants(reference: &str, p: &[[usize; 4]], min_depth: usize, min_frac: f64, t: &mut Tracer) -> Vec<Call> {
    let err: f64 = 0.01;
    let mut out = Vec::new();
    for (i, c) in p.iter().enumerate() {
        let rb = reference.as_bytes().get(i).copied().unwrap_or(b'N').to_ascii_uppercase();
        let ri = b"ACGT".iter().position(|&x| x == rb);
        let depth: usize = c.iter().sum();
        if depth < min_depth {
            continue;
        }
        let (ai, ac) = (0..4).filter(|&b| Some(b) != ri).map(|b| (b, c[b])).max_by_key(|x| x.1).unwrap();
        let f = ac as f64 / depth as f64;
        t.cmp();
        if ac == 0 || f < min_frac {
            continue;
        }
        let (k, nn) = (ac as f64, depth as f64);
        let ll = |pa: f64| k * pa.max(1e-300).ln() + (nn - k) * (1.0 - pa).max(1e-300).ln();
        let hom = f > 0.8;
        let alt_ll = if hom { ll(1.0 - err) } else { ll(0.5) };
        let qual = (10.0 * (alt_ll - ll(err)) / std::f64::consts::LN_10).max(0.0);
        let call = Call { pos: i + 1, ref_base: rb as char, alt: b"ACGT"[ai] as char, depth, alt_count: ac, gt: if hom { "1/1" } else { "0/1" }, qual };
        if t.want() {
            t.step(format!("pos {}: {}→{} {}/{} {}", call.pos, call.ref_base, call.alt, ac, depth, call.gt), Frame::Array { v: p.iter().map(|x| x.iter().sum::<usize>() as f64).collect(), hi: vec![i], sel: out.iter().map(|c: &Call| c.pos - 1).collect(), range: None });
        }
        out.push(call);
    }
    out
}

/// VCF text for calls.
pub fn calls_vcf(chrom: &str, calls: &[Call]) -> String {
    let mut s = String::from("##fileformat=VCFv4.2\n##source=ModelDive\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n");
    for c in calls {
        s += &format!("{chrom}\t{}\t.\t{}\t{}\t{:.1}\tPASS\tDP={};AD={}\tGT\t{}\n", c.pos, c.ref_base, c.alt, c.qual, c.depth, c.alt_count, c.gt);
    }
    s
}

// ---------------------------------------------------------------- ML phylogenetics

/// Substitution model: JC69 (kappa = 1) or K80 (transition/transversion ratio kappa).
#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub kappa: f64,
}

fn is_ts(a: usize, b: usize) -> bool {
    // A=0 C=1 G=2 T=3; transitions A<->G, C<->T.
    matches!((a, b), (0, 2) | (2, 0) | (1, 3) | (3, 1))
}

impl Model {
    /// Transition probability matrix for branch length `t` (expected substitutions per site).
    pub fn p(&self, t: f64) -> [[f64; 4]; 4] {
        let k = self.kappa;
        let b = 1.0 / (k + 2.0); // rate scaling so that the mean rate is 1
        let e1 = (-4.0 * b * t).exp();
        let e2 = (-2.0 * b * (k + 1.0) * t).exp();
        let mut m = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                m[i][j] = if i == j {
                    0.25 + 0.25 * e1 + 0.5 * e2
                } else if is_ts(i, j) {
                    0.25 + 0.25 * e1 - 0.5 * e2
                } else {
                    0.25 - 0.25 * e1
                };
            }
        }
        m
    }
}

/// Unrooted binary tree: leaves 0..n, internal nodes after; `adj[v]` = (neighbour, branch length).
#[derive(Clone, Debug)]
pub struct UTree {
    pub n: usize,
    pub adj: Vec<Vec<(usize, f64)>>,
}

impl UTree {
    fn set_len(&mut self, a: usize, b: usize, l: f64) {
        for x in self.adj[a].iter_mut() {
            if x.0 == b {
                x.1 = l;
            }
        }
        for x in self.adj[b].iter_mut() {
            if x.0 == a {
                x.1 = l;
            }
        }
    }
    fn len(&self, a: usize, b: usize) -> f64 {
        self.adj[a].iter().find(|x| x.0 == b).map(|x| x.1).unwrap_or(0.0)
    }
    fn edges(&self) -> Vec<(usize, usize)> {
        let mut e = Vec::new();
        for a in 0..self.adj.len() {
            for &(b, _) in &self.adj[a] {
                if a < b {
                    e.push((a, b));
                }
            }
        }
        e
    }
    /// Caterpillar starting tree over leaves in order.
    pub fn caterpillar(n: usize, l: f64) -> UTree {
        assert!(n >= 3);
        let mut adj = vec![Vec::new(); 2 * n - 2];
        let link = |a: usize, b: usize, adj: &mut Vec<Vec<(usize, f64)>>| {
            adj[a].push((b, l));
            adj[b].push((a, l));
        };
        // internal nodes n..2n-2 in a chain; first takes leaves 0,1; last takes n-1.
        let m = n - 2;
        link(n, 0, &mut adj);
        link(n, 1, &mut adj);
        for k in 1..m {
            link(n + k - 1, n + k, &mut adj);
            link(n + k, k + 1, &mut adj);
        }
        link(n + m - 1, n - 1, &mut adj);
        UTree { n, adj }
    }
    /// Sorted bipartitions (leaf sets on the smaller side, normalised to exclude leaf 0).
    pub fn splits(&self) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        for (a, b) in self.edges() {
            if a < self.n || b < self.n {
                continue;
            }
            let mut side = Vec::new();
            let mut st = vec![(b, a)];
            while let Some((v, p)) = st.pop() {
                if v < self.n {
                    side.push(v);
                }
                for &(w, _) in &self.adj[v] {
                    if w != p {
                        st.push((w, v));
                    }
                }
            }
            if side.contains(&0) {
                side = (0..self.n).filter(|x| !side.contains(x)).collect();
            }
            side.sort();
            out.push(side);
        }
        out.sort();
        out
    }
    pub fn newick(&self, names: &[String]) -> String {
        fn go(t: &UTree, v: usize, p: usize, names: &[String]) -> String {
            if v < t.n {
                return format!("{}:{:.4}", names[v], t.len(v, p));
            }
            let kids: Vec<String> = t.adj[v].iter().filter(|x| x.0 != p).map(|x| go(t, x.0, v, names)).collect();
            format!("({}):{:.4}", kids.join(","), t.len(v, p))
        }
        let r = self.n;
        let kids: Vec<String> = self.adj[r].iter().map(|x| go(self, x.0, r, names)).collect();
        format!("({});", kids.join(","))
    }
}

fn base_idx(c: u8) -> Option<usize> {
    match c.to_ascii_uppercase() {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' | b'U' => Some(3),
        _ => None,
    }
}

/// Log-likelihood by Felsenstein pruning (uniform base frequencies; gaps/N = missing).
pub fn log_lik(tree: &UTree, aln: &[String], m: Model) -> f64 {
    let sites = aln[0].len();
    let root = tree.n;
    let mut total = 0.0;
    fn partial(t: &UTree, v: usize, p: usize, aln: &[String], s: usize, m: Model) -> [f64; 4] {
        if v < t.n {
            return match base_idx(aln[v].as_bytes()[s]) {
                Some(b) => {
                    let mut x = [0.0; 4];
                    x[b] = 1.0;
                    x
                }
                None => [1.0; 4],
            };
        }
        let mut out = [1.0; 4];
        for &(w, l) in &t.adj[v] {
            if w == p {
                continue;
            }
            let c = partial(t, w, v, aln, s, m);
            let pm = m.p(l);
            for i in 0..4 {
                out[i] *= (0..4).map(|j| pm[i][j] * c[j]).sum::<f64>();
            }
        }
        out
    }
    for s in 0..sites {
        let pr = partial(tree, root, usize::MAX, aln, s, m);
        total += (0.25 * pr.iter().sum::<f64>()).max(1e-300).ln();
    }
    total
}

/// Optimise each branch length by golden-section search on [1e-6, 5], `rounds` sweeps.
pub fn optimise_lengths(tree: &mut UTree, aln: &[String], m: Model, rounds: usize) -> f64 {
    for _ in 0..rounds {
        for (a, b) in tree.edges() {
            let g = 0.618_033_988_75;
            let (mut lo, mut hi) = (1e-6f64, 5.0f64);
            let f = |tr: &mut UTree, x: f64| {
                tr.set_len(a, b, x);
                log_lik(tr, aln, m)
            };
            let mut x1 = hi - g * (hi - lo);
            let mut x2 = lo + g * (hi - lo);
            let mut f1 = f(tree, x1);
            let mut f2 = f(tree, x2);
            for _ in 0..40 {
                if f1 > f2 {
                    hi = x2;
                    x2 = x1;
                    f2 = f1;
                    x1 = hi - g * (hi - lo);
                    f1 = f(tree, x1);
                } else {
                    lo = x1;
                    x1 = x2;
                    f1 = f2;
                    x2 = lo + g * (hi - lo);
                    f2 = f(tree, x2);
                }
            }
            tree.set_len(a, b, 0.5 * (lo + hi));
        }
    }
    log_lik(tree, aln, m)
}

/// Swap subtree `x` (neighbour of `u`) with subtree `y` (neighbour of `v`) across edge u–v.
fn nni_swap(t: &mut UTree, u: usize, v: usize, x: usize, y: usize) {
    let lx = t.len(u, x);
    let ly = t.len(v, y);
    t.adj[u].retain(|e| e.0 != x);
    t.adj[x].retain(|e| e.0 != u);
    t.adj[v].retain(|e| e.0 != y);
    t.adj[y].retain(|e| e.0 != v);
    t.adj[u].push((y, ly));
    t.adj[y].push((u, ly));
    t.adj[v].push((x, lx));
    t.adj[x].push((v, lx));
}

/// Maximum-likelihood tree search: caterpillar start, branch-length optimisation, then NNI hill
/// climbing until no rearrangement improves the log-likelihood.
pub fn ml_tree(names: &[String], aln: &[String], m: Model, t: &mut Tracer) -> (UTree, f64) {
    let mut tree = UTree::caterpillar(names.len(), 0.1);
    let mut best = optimise_lengths(&mut tree, aln, m, 2);
    let frame = |tr: &UTree| -> Frame {
        // Root at the first internal node for display.
        let mut nodes = Vec::new();
        let mut st = vec![(tr.n, usize::MAX, None)];
        while let Some((v, p, pi)) = st.pop() {
            nodes.push((if v < tr.n { names[v].clone() } else { String::new() }, pi));
            let me = nodes.len() - 1;
            for &(w, _) in &tr.adj[v] {
                if w != p {
                    st.push((w, v, Some(me)));
                }
            }
        }
        Frame::Tree { nodes, hi: vec![] }
    };
    if t.want() {
        t.step(format!("start tree, lnL = {best:.3}"), frame(&tree));
    }
    loop {
        let mut improved = false;
        for (u, v) in tree.edges() {
            if u < tree.n || v < tree.n {
                continue;
            }
            let xs: Vec<usize> = tree.adj[u].iter().map(|e| e.0).filter(|&w| w != v).collect();
            let ys: Vec<usize> = tree.adj[v].iter().map(|e| e.0).filter(|&w| w != u).collect();
            for &y in &ys {
                let mut c = tree.clone();
                nni_swap(&mut c, u, v, xs[0], y);
                t.op(1);
                let l = optimise_lengths(&mut c, aln, m, 1);
                if l > best + 1e-6 {
                    best = l;
                    tree = c;
                    improved = true;
                    if t.want() {
                        t.step(format!("NNI across {u}–{v} accepted, lnL = {best:.3}"), frame(&tree));
                    }
                    break;
                }
            }
            if improved {
                break;
            }
        }
        if !improved {
            break;
        }
    }
    best = optimise_lengths(&mut tree, aln, m, 2);
    (tree, best)
}

/// Simulate an alignment down a tree under a model (for tests and the demo).
pub fn simulate(tree: &UTree, sites: usize, m: Model, seed: u64) -> Vec<String> {
    let mut s = seed ^ 0xA5A5;
    let mut out = vec![vec![b'A'; sites]; tree.n];
    let nn = tree.adj.len();
    for site in 0..sites {
        let mut st = vec![0usize; nn];
        let root = tree.n;
        st[root] = (lcg(&mut s) * 4.0) as usize % 4;
        let mut stack = vec![(root, usize::MAX)];
        while let Some((v, p)) = stack.pop() {
            for &(w, l) in &tree.adj[v] {
                if w == p {
                    continue;
                }
                let pm = m.p(l);
                let r = lcg(&mut s);
                let mut acc = 0.0;
                let mut c = 3;
                for (j, &x) in pm[st[v]].iter().enumerate() {
                    acc += x;
                    if r < acc {
                        c = j;
                        break;
                    }
                }
                st[w] = c;
                stack.push((w, v));
            }
        }
        for leaf in 0..tree.n {
            out[leaf][site] = b"ACGT"[st[leaf]];
        }
    }
    out.into_iter().map(|v| String::from_utf8(v).unwrap()).collect()
}

// ---------------------------------------------------------------- registry adapter

fn demo_seqs(i: &Input) -> Vec<String> {
    if i.words.len() >= 2 {
        return i.words.clone();
    }
    let base = random_dna(30, i.seed);
    let mut s = i.seed;
    let mut out = Vec::new();
    for _ in 0..5 {
        let mut r = String::new();
        for c in base.bytes() {
            if lcg(&mut s) < 0.06 {
                continue;
            }
            r.push(if lcg(&mut s) < 0.1 { b"ACGT"[(lcg(&mut s) * 4.0) as usize % 4] as char } else { c as char });
        }
        out.push(r);
    }
    out
}

fn r_msa(i: &Input, t: &mut Tracer) -> Res {
    let seqs = demo_seqs(i);
    let (ma, mi, g) = (i.p("match", 1.0), i.p("mismatch", -1.0), i.p("gap", -2.0));
    let (rows, _) = progressive_msa(&seqs, ma, mi, g, t);
    Ok(obj! { "rows" => Json::Array(rows.iter().map(|r| r.as_str().into()).collect()), "sp_score" => sp_score(&rows, ma, mi, g), "columns" => rows[0].len() })
}

fn r_blast(i: &Input, t: &mut Tracer) -> Res {
    let subject = if i.text.is_empty() { random_dna(400, i.seed) } else { i.text.clone() };
    let query = if i.pat.is_empty() { subject[150..190].to_string() } else { i.pat.clone() };
    let (ma, mi) = (i.p("match", 1.0), i.p("mismatch", -3.0));
    let h = blast(&query, &subject, i.p("word", 11.0) as usize, ma, mi, i.p("xdrop", 20.0), t);
    let (k, exact) = ka_k(ma, mi);
    let g = blast_gapped(&query, &subject, i.p("word", 11.0) as usize, ma, mi, i.p("gap_open", 5.0), i.p("gap_extend", 2.0), i.p("xdrop_gapped", 30.0), i.p("trigger", 15.0), &mut Tracer::quiet());
    Ok(obj! {
        "gapped_hsps" => g.len(), "gapped_best_score" => g.first().map(|x| x.score).unwrap_or(0.0), "gapped_best_evalue" => g.first().map(|x| x.evalue).unwrap_or(f64::NAN),
        "gapped_best_ops" => g.first().map(|x| x.ops.clone()).unwrap_or_default(),
        "lambda" => ka_lambda(ma, mi), "K" => k, "K_from_table" => exact, "hsps" => h.len(),
        "best_evalue" => h.first().map(|x| x.evalue).unwrap_or(f64::NAN), "best_bits" => h.first().map(|x| x.bits).unwrap_or(0.0),
        "best_q" => h.first().map(|x| x.q_start).unwrap_or(0), "best_s" => h.first().map(|x| x.s_start).unwrap_or(0)
    })
}

fn r_olc(i: &Input, t: &mut Tracer) -> Res {
    let g = if i.text.is_empty() { random_dna(200, i.seed) } else { i.text.clone() };
    let rl = (i.p("read", 40.0) as usize).min(g.len());
    let step = (i.p("step", 12.0) as usize).max(1);
    let mut reads: Vec<String> = (0..=g.len() - rl).step_by(step).map(|p| g[p..p + rl].to_string()).collect();
    if (g.len() - rl) % step != 0 {
        reads.push(g[g.len() - rl..].to_string());
    }
    let c = olc(&reads, i.p("min_overlap", 15.0) as usize, t);
    Ok(obj! { "reads" => reads.len(), "contigs" => c.len(), "longest" => c.first().map(|x| x.len()).unwrap_or(0), "recovered" => c.first().map(|x| *x == g).unwrap_or(false) })
}

/// Synthetic reads with planted SNVs (het at 60, hom at 120) on a random reference.
pub fn synthetic_sam(reference: &str, depth: usize, rl: usize, seed: u64) -> (Sam, String) {
    let mut s = seed;
    let mut sample_a = reference.as_bytes().to_vec();
    let mut sample_b = sample_a.clone();
    let flip = |c: u8| match c {
        b'A' => b'G',
        b'G' => b'A',
        b'C' => b'T',
        _ => b'C',
    };
    if sample_a.len() > 130 {
        sample_a[59] = flip(sample_a[59]);
        sample_a[119] = flip(sample_a[119]);
        sample_b[119] = flip(sample_b[119]);
    }
    let n = depth * reference.len() / rl;
    let mut sam = Sam { header: vec![], refs: vec![("chr1".into(), reference.len() as u64)], recs: vec![] };
    for k in 0..n {
        let p = (lcg(&mut s) * (reference.len() - rl + 1) as f64) as usize;
        let hap = if lcg(&mut s) < 0.5 { &sample_a } else { &sample_b };
        let mut seq = hap[p..p + rl].to_vec();
        for c in seq.iter_mut() {
            if lcg(&mut s) < 0.005 {
                *c = b"ACGT"[(lcg(&mut s) * 4.0) as usize % 4];
            }
        }
        sam.recs.push(SamRec { qname: format!("r{k}"), flag: 0, rname: "chr1".into(), pos: p as u64 + 1, mapq: 60, cigar: vec![(rl as u32, 'M')], seq: String::from_utf8(seq).unwrap(), qual: vec![30; rl], tags: vec![] });
    }
    (sam, reference.to_string())
}

fn r_caller(i: &Input, t: &mut Tracer) -> Res {
    let r = random_dna(200, i.seed);
    let (sam, r) = synthetic_sam(&r, i.p("depth", 30.0) as usize, 50, i.seed);
    let p = pileup(&sam, "chr1", r.len(), 20);
    let c = call_variants(&r, &p, i.p("min_depth", 8.0) as usize, i.p("min_frac", 0.25), t);
    Ok(obj! { "calls" => c.len(), "vcf" => calls_vcf("chr1", &c) })
}

fn r_ml(i: &Input, t: &mut Tracer) -> Res {
    let n = 5;
    let names: Vec<String> = (0..n).map(|k| format!("t{}", k + 1)).collect();
    let m = Model { kappa: i.p("kappa", 1.0) };
    // True tree ((t1,t3),(t2,t5),t4) built by NNI from the caterpillar so it differs from the start.
    let mut truth = UTree::caterpillar(n, 0.15);
    nni_swap(&mut truth, n, n + 1, 1, 2);
    let aln = simulate(&truth, i.p("sites", 400.0) as usize, m, i.seed);
    let (tree, l) = ml_tree(&names, &aln, m, t);
    Ok(obj! { "lnL" => l, "newick" => tree.newick(&names), "topology_recovered" => tree.splits() == truth.splits(), "true_lnL_at_true_lengths" => log_lik(&truth, &aln, m) })
}

const F: &str = "bioinformatics";

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    use Shape::{Params as SP, Text as ST};
    vec![
        e("bio.progressive_msa", "Progressive multiple alignment", F, "multiple sequence alignment", Matrix, ST, "O(N²L² + N·L²)", "O(L²)", r_msa)
            .param("match", 1.0, -5.0, 10.0, "match").param("mismatch", -1.0, -10.0, 5.0, "mismatch").param("gap", -2.0, -10.0, 0.0, "gap")
            .about("Lines up several sequences at once. | Pairwise distances give a UPGMA guide tree; profiles are merged up the tree by column-wise Needleman–Wunsch with sum-of-pairs scores. | ClustalW-style without position-specific gap penalties or sequence weights.")
            .refs("Feng & Doolittle 1987, J Mol Evol 25:351; Thompson et al. 1994, NAR 22:4673").related("bio.needleman_wunsch,bio.upgma"),
        e("bio.blast", "BLAST-style seeding + E-values", F, "database search", Text, ST, "O(n + hits·ext)", "O(m)", r_blast)
            .param("word", 11.0, 4.0, 32.0, "word length").param("match", 1.0, 1.0, 5.0, "match").param("mismatch", -3.0, -5.0, -1.0, "mismatch").param("xdrop", 20.0, 1.0, 100.0, "X-drop").param("gap_open", 5.0, 0.0, 20.0, "gap open").param("gap_extend", 2.0, 0.5, 10.0, "gap extend").param("xdrop_gapped", 30.0, 5.0, 200.0, "gapped X-drop").param("trigger", 15.0, 1.0, 200.0, "gapped trigger score")
            .about("Finds significant local matches fast and says how surprising each is. | Exact word hits are extended without gaps until the score drops X below its best; strong hits are re-extended with affine gaps (X-drop DP); E = K·m·n·e^(−λS). | λ solved exactly, K from NCBI tables for standard scores (else ≈0.1); gapped E-values reuse ungapped λ, K (exact for 1/−3 with 5/2).")
            .refs("Altschul et al. 1990, J Mol Biol 215:403; Karlin & Altschul 1990, PNAS 87:2264").eq("E=Kmn\\,e^{-\\lambda S}"),
        e("bio.olc", "Overlap–layout–consensus (toy)", F, "genome assembly", Graph, ST, "O(N²·L)", "O(N²)", r_olc)
            .param("read", 40.0, 10.0, 200.0, "read length").param("step", 12.0, 1.0, 100.0, "read spacing").param("min_overlap", 15.0, 3.0, 100.0, "minimum overlap")
            .about("Rebuilds a genome by chaining reads that overlap. | Exact suffix–prefix overlaps form a graph; greedy best-overlap layout; majority consensus. | Exact overlaps, no errors, no repeats resolution.")
            .refs("Myers 2005, Bioinformatics 21:ii79").related("bio.de_bruijn"),
        e("bio.variant_caller", "Pileup variant caller", F, "variant calling", Array, SP, "O(reads·L)", "O(G)", r_caller)
            .param("depth", 30.0, 5.0, 200.0, "coverage").param("min_depth", 8.0, 1.0, 100.0, "minimum depth").param("min_frac", 0.25, 0.05, 1.0, "minimum alt fraction")
            .about("Finds single-letter differences between reads and the reference. | Pile up bases per position; call the top non-reference base above a fraction; genotype and binomial quality. | SNVs only, no indels, no mapping-quality or strand-bias model.")
            .refs("Li 2011, Bioinformatics 27:2987 (samtools/bcftools model, much simplified)"),
        e("bio.ml_phylogeny", "Maximum-likelihood tree (JC69/K80 + NNI)", F, "phylogenetic tree", Tree, SP, "O(iters·E·N·sites)", "O(N·sites)", r_ml)
            .param("kappa", 1.0, 0.1, 20.0, "ts/tv ratio κ (1 = JC69)").param("sites", 400.0, 50.0, 5000.0, "alignment length")
            .about("Finds the tree under which the observed sequences are most probable. | Felsenstein pruning computes the likelihood; branch lengths by golden-section; nearest-neighbour interchanges until no improvement. | Uniform base frequencies, no rate variation; caterpillar start.")
            .refs("Felsenstein 1981, J Mol Evol 17:368; Jukes & Cantor 1969; Kimura 1980").related("bio.upgma,bio.neighbor_joining"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q() -> Tracer {
        Tracer::new(20)
    }

    #[test]
    fn msa_keeps_sequences_and_aligns_identical() {
        let s: Vec<String> = ["ACGTACGT", "ACGTACGT", "ACGACGT", "ACGTTACGT"].iter().map(|x| x.to_string()).collect();
        let (rows, order) = progressive_msa(&s, 1.0, -1.0, -2.0, &mut q());
        assert_eq!(order.len(), 3);
        let l = rows[0].len();
        for (r, o) in rows.iter().zip(&s) {
            assert_eq!(r.len(), l);
            assert_eq!(r.replace('-', ""), *o);
        }
        assert_eq!(rows[0], rows[1]);
        // Two sequences: equals pairwise NW score.
        let two = vec!["GATTACA".to_string(), "GCATGCT".to_string()];
        let (r2, _) = progressive_msa(&two, 1.0, -1.0, -1.0, &mut q());
        let a = nw("GATTACA", "GCATGCT", 1.0, -1.0, -1.0, None, &mut q());
        assert_eq!(sp_score(&r2, 1.0, -1.0, -1.0), a.score);
    }

    #[test]
    fn karlin_altschul_matches_ncbi() {
        // NCBI blastn ungapped 1/-3 λ=1.374; 2/-3 checked against an independent bisection (0.6337).
        assert!((ka_lambda(1.0, -3.0) - 1.374).abs() < 2e-3);
        // 1/-2 closed form: e^λ is the root of x² − 3x − 3 = 0.
        assert!((ka_lambda(1.0, -2.0) - ((3.0 + 21f64.sqrt()) / 2.0).ln()).abs() < 1e-9);
        assert!((ka_lambda(2.0, -3.0) - 0.633_731_443).abs() < 1e-8);
        let s = random_dna(2000, 3);
        let qy = s[700..760].to_string();
        let h = blast(&qy, &s, 11, 1.0, -3.0, 20.0, &mut q());
        assert_eq!((h[0].q_start, h[0].s_start, h[0].len), (0, 700, 60));
        assert!(h[0].evalue < 1e-20);
        let e = 0.711 * 60.0 * 2000.0 * (-ka_lambda(1.0, -3.0) * 60.0f64).exp();
        assert!((h[0].evalue - e).abs() / e < 1e-12);
    }

    #[test]
    fn gapped_blast_bridges_an_indel() {
        // Query = subject[500..620] with 3 letters deleted at 560 and one mismatch at 590: the
        // ungapped HSPs stop at the deletion, the gapped extension spans it.
        let s = random_dna(1500, 21);
        let mut qy: Vec<u8> = s.as_bytes()[500..620].to_vec();
        qy.drain(60..63);
        qy[87] = if qy[87] == b'A' { b'C' } else { b'A' };
        let qy = String::from_utf8(qy).unwrap();
        let ung = blast(&qy, &s, 11, 1.0, -3.0, 20.0, &mut q());
        assert!(ung[0].len < 100, "ungapped stops at the gap: {}", ung[0].len);
        let g = blast_gapped(&qy, &s, 11, 1.0, -3.0, 5.0, 2.0, 30.0, 15.0, &mut q());
        let b = &g[0];
        assert_eq!((b.q_start, b.q_end, b.s_start, b.s_end), (0, 117, 500, 620), "{b:?}");
        // 116 matches − 1 mismatch (−3) − one 3-letter gap (5 + 3·2): 116 − 3 − 11 = 102.
        assert_eq!(b.score, 102.0);
        assert_eq!(b.ops.matches('D').count(), 3);
        assert_eq!(ops_score(&qy.as_bytes()[b.q_start..b.q_end], &s.as_bytes()[b.s_start..b.s_end], &b.ops, 1.0, -3.0, 5.0, 2.0), b.score);
        assert!(b.evalue < ung[0].evalue);
        // Insertion in query (3 extra bases inserted at offset 60): gapped extension bridges it with 'I'.
        let mut qi: Vec<u8> = s.as_bytes()[500..620].to_vec();
        qi.splice(60..60, b"ACG".iter().copied());
        let qi = String::from_utf8(qi).unwrap();
        let gi = blast_gapped(&qi, &s, 11, 1.0, -3.0, 5.0, 2.0, 30.0, 15.0, &mut q());
        let bi = &gi[0];
        assert_eq!((bi.q_start, bi.q_end, bi.s_start, bi.s_end), (0, 123, 500, 620), "{bi:?}");
        // 120 matches − one 3-letter insertion (5 + 3·2) = 109.
        assert_eq!(bi.score, 109.0);
        assert_eq!(bi.ops.matches('I').count(), 3);
        assert_eq!(ops_score(&qi.as_bytes()[bi.q_start..bi.q_end], &s.as_bytes()[bi.s_start..bi.s_end], &bi.ops, 1.0, -3.0, 5.0, 2.0), bi.score);
    }

    #[test]
    fn olc_recovers_genome() {
        let g = random_dna(300, 11);
        let reads: Vec<String> = (0..=260).step_by(10).map(|p| g[p..p + 40].to_string()).collect();
        let c = olc(&reads, 20, &mut q());
        assert_eq!(c.len(), 1);
        assert_eq!(c[0], g);
    }

    #[test]
    fn caller_finds_planted_snvs() {
        let r = random_dna(200, 5);
        let (sam, r) = synthetic_sam(&r, 40, 50, 9);
        let p = pileup(&sam, "chr1", r.len(), 20);
        let c = call_variants(&r, &p, 8, 0.25, &mut q());
        let got: Vec<(usize, &str)> = c.iter().map(|x| (x.pos, x.gt)).collect();
        assert_eq!(got, vec![(60, "0/1"), (120, "1/1")]);
        assert!(calls_vcf("chr1", &c).contains("chr1\t120\t."));
    }

    #[test]
    fn jc69_two_taxon_branch_matches_closed_form() {
        // Three leaves with two at distance 0 from the centre: the third branch is the pairwise
        // JC distance d = −¾ ln(1 − 4p/3).
        let a = random_dna(1000, 1);
        let mut s = 7u64;
        let b: String = a
            .bytes()
            .map(|c| {
                if lcg(&mut s) < 0.2 {
                    let o = 1 + (lcg(&mut s) * 3.0) as usize % 3;
                    b"ACGT"[(b"ACGT".iter().position(|&x| x == c).unwrap() + o) % 4] as char
                } else {
                    c as char
                }
            })
            .collect();
        let p = a.bytes().zip(b.bytes()).filter(|(x, y)| x != y).count() as f64 / 1000.0;
        let d = -0.75 * (1.0 - 4.0 * p / 3.0).ln();
        let aln = vec![a.clone(), a, b];
        let mut t = UTree::caterpillar(3, 0.1);
        optimise_lengths(&mut t, &aln, Model { kappa: 1.0 }, 3);
        let total = t.len(3, 0) + t.len(3, 1) + t.len(3, 2);
        assert!((total - d).abs() < 1e-3, "{total} vs {d}");
        // K80 with kappa 1 equals JC69.
        let pj = Model { kappa: 1.0 }.p(0.3);
        assert!((pj[0][1] - (0.25 - 0.25 * (-4.0 * 0.3f64 / 3.0).exp())).abs() < 1e-12);
    }

    #[test]
    fn ml_nni_recovers_topology() {
        for kappa in [1.0, 4.0] {
            let m = Model { kappa };
            let mut truth = UTree::caterpillar(5, 0.15);
            nni_swap(&mut truth, 5, 6, 1, 2);
            assert_ne!(truth.splits(), UTree::caterpillar(5, 0.1).splits());
            let aln = simulate(&truth, 800, m, 2);
            let names: Vec<String> = (0..5).map(|k| format!("t{k}")).collect();
            let (tree, l) = ml_tree(&names, &aln, m, &mut q());
            assert_eq!(tree.splits(), truth.splits());
            assert!(l >= log_lik(&truth, &aln, m) - 1e-6);
        }
    }
}
