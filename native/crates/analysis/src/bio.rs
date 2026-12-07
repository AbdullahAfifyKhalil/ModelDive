//! Bioinformatics algorithms (ROADMAP 6v), our own implementations, each with a step trace for
//! the Algorithms tab ([`entries`] builds registry entries; [`register`] adds them to a loaded
//! [`Registry`] through its public `entries` list).
//!
//! Alignment (Needleman–Wunsch, Smith–Waterman, Gotoh affine, banded), k-mers and minimizers,
//! suffix array / BWT / FM-index exact matching and seed-and-extend read mapping, a toy de Bruijn
//! assembler, UPGMA and neighbour joining, HMMs (Viterbi, forward–backward) and a profile HMM,
//! Gibbs motif sampling, Nussinov and a simplified Zuker fold, Kabsch/Horn structure
//! superposition with RMSD, and single-cell basics (normalise, HVG, PCA, kNN, Louvain-lite,
//! UMAP through [`crate::manifold`]).

use crate::algo::{e, Entry, Frame, Input, Kind, Mat, Registry, Res, Shape, Tracer};
use modeldive_core::bio::Tree;
use modeldive_core::{obj, Json};

const NEG: f64 = f64::NEG_INFINITY;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn lcg(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 11) as f64) / ((1u64 << 53) as f64)
}

/// A random DNA string (deterministic).
pub fn random_dna(n: usize, seed: u64) -> String {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n).map(|_| b"ACGT"[(lcg(&mut s) * 4.0) as usize % 4] as char).collect()
}

// ---------------------------------------------------------------- pairwise alignment

#[derive(Clone, Debug, PartialEq)]
pub struct Aln {
    pub score: f64,
    pub a: String,
    pub b: String,
    /// Start (0-based) of the aligned part in each input (local alignment; 0 for global).
    pub start: (usize, usize),
    /// DP cells on the traceback path.
    pub path: Vec<(usize, usize)>,
}

fn sub(x: u8, y: u8, ma: f64, mi: f64) -> f64 {
    if x.eq_ignore_ascii_case(&y) {
        ma
    } else {
        mi
    }
}

fn dp_frame(h: &[Vec<f64>], hi: &[(usize, usize)]) -> Frame {
    let r = h.len();
    let c = h.first().map(Vec::len).unwrap_or(0);
    let mut m = Mat::new(r, c);
    for (i, row) in h.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            m.set(i, j, if x.is_finite() { x } else { -999.0 });
        }
    }
    Frame::Matrix { m, hi: hi.to_vec() }
}

/// Global (Needleman–Wunsch, `band = None`) or banded global alignment with a linear gap score.
pub fn nw(a: &str, b: &str, ma: f64, mi: f64, gap: f64, band: Option<usize>, t: &mut Tracer) -> Aln {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let (n, m) = (x.len(), y.len());
    // A band narrower than the length difference cannot reach (n, m): widen it to that difference.
    let band = band.map(|w| w.max(n.abs_diff(m)));
    let inb = |i: usize, j: usize| band.is_none_or(|w| i.abs_diff(j) <= w);
    let mut h = vec![vec![NEG; m + 1]; n + 1];
    for (i, row) in h.iter_mut().enumerate() {
        for (j, c) in row.iter_mut().enumerate() {
            if (i == 0 || j == 0) && inb(i, j) {
                *c = gap * (i + j) as f64;
            }
        }
    }
    for i in 1..=n {
        for j in 1..=m {
            if !inb(i, j) {
                continue;
            }
            t.cmp();
            t.op(3);
            h[i][j] = (h[i - 1][j - 1] + sub(x[i - 1], y[j - 1], ma, mi)).max(h[i - 1][j] + gap).max(h[i][j - 1] + gap);
        }
        let hh = &h;
        t.lazy(|| format!("row {i} ('{}') filled", x[i - 1] as char), || dp_frame(hh, &[]));
    }
    let (mut i, mut j) = (n, m);
    let (mut ra, mut rb, mut path) = (Vec::new(), Vec::new(), vec![(n, m)]);
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && h[i][j] == h[i - 1][j - 1] + sub(x[i - 1], y[j - 1], ma, mi) {
            ra.push(x[i - 1]);
            rb.push(y[j - 1]);
            i -= 1;
            j -= 1;
        } else if i > 0 && (j == 0 || h[i][j] == h[i - 1][j] + gap) {
            ra.push(x[i - 1]);
            rb.push(b'-');
            i -= 1;
        } else {
            ra.push(b'-');
            rb.push(y[j - 1]);
            j -= 1;
        }
        path.push((i, j));
    }
    ra.reverse();
    rb.reverse();
    path.reverse();
    t.step("traceback", dp_frame(&h, &path));
    Aln { score: h[n][m], a: String::from_utf8_lossy(&ra).into(), b: String::from_utf8_lossy(&rb).into(), start: (0, 0), path }
}

/// Local alignment (Smith–Waterman) with a linear gap score.
pub fn sw(a: &str, b: &str, ma: f64, mi: f64, gap: f64, t: &mut Tracer) -> Aln {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let (n, m) = (x.len(), y.len());
    let mut h = vec![vec![0.0; m + 1]; n + 1];
    let mut best = (0.0, 0, 0);
    for i in 1..=n {
        for j in 1..=m {
            t.cmp();
            t.op(4);
            h[i][j] = (h[i - 1][j - 1] + sub(x[i - 1], y[j - 1], ma, mi)).max(h[i - 1][j] + gap).max(h[i][j - 1] + gap).max(0.0);
            if h[i][j] > best.0 {
                best = (h[i][j], i, j);
            }
        }
        let hh = &h;
        let bb = best;
        t.lazy(|| format!("row {i} filled; best so far {}", bb.0), || dp_frame(hh, &[(bb.1, bb.2)]));
    }
    let (mut i, mut j) = (best.1, best.2);
    let (mut ra, mut rb, mut path) = (Vec::new(), Vec::new(), vec![(i, j)]);
    while i > 0 && j > 0 && h[i][j] > 0.0 {
        if h[i][j] == h[i - 1][j - 1] + sub(x[i - 1], y[j - 1], ma, mi) {
            ra.push(x[i - 1]);
            rb.push(y[j - 1]);
            i -= 1;
            j -= 1;
        } else if h[i][j] == h[i - 1][j] + gap {
            ra.push(x[i - 1]);
            rb.push(b'-');
            i -= 1;
        } else {
            ra.push(b'-');
            rb.push(y[j - 1]);
            j -= 1;
        }
        path.push((i, j));
    }
    ra.reverse();
    rb.reverse();
    path.reverse();
    t.step("traceback from the best cell to the first zero", dp_frame(&h, &path));
    Aln { score: best.0, a: String::from_utf8_lossy(&ra).into(), b: String::from_utf8_lossy(&rb).into(), start: (i, j), path }
}

/// Global alignment with affine gaps (Gotoh): a gap of length L costs `open + L * ext`.
pub fn gotoh(a: &str, b: &str, ma: f64, mi: f64, open: f64, ext: f64, t: &mut Tracer) -> Aln {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let (n, m) = (x.len(), y.len());
    let mut mm = vec![vec![NEG; m + 1]; n + 1];
    let mut gx = mm.clone(); // x[i] against a gap
    let mut gy = mm.clone(); // y[j] against a gap
    mm[0][0] = 0.0;
    for i in 1..=n {
        gx[i][0] = -open - ext * i as f64;
    }
    for j in 1..=m {
        gy[0][j] = -open - ext * j as f64;
    }
    for i in 1..=n {
        for j in 1..=m {
            t.op(7);
            mm[i][j] = sub(x[i - 1], y[j - 1], ma, mi) + mm[i - 1][j - 1].max(gx[i - 1][j - 1]).max(gy[i - 1][j - 1]);
            gx[i][j] = (mm[i - 1][j] - open - ext).max(gx[i - 1][j] - ext).max(gy[i - 1][j] - open - ext);
            gy[i][j] = (mm[i][j - 1] - open - ext).max(gy[i][j - 1] - ext).max(gx[i][j - 1] - open - ext);
        }
        let best: Vec<Vec<f64>> = (0..=n).map(|r| (0..=m).map(|c| mm[r][c].max(gx[r][c]).max(gy[r][c])).collect()).collect();
        t.lazy(|| format!("row {i}: best of match / gap-in-b / gap-in-a states"), || dp_frame(&best, &[]));
    }
    let (mut i, mut j) = (n, m);
    let fin = mm[n][m].max(gx[n][m]).max(gy[n][m]);
    let mut st = if fin == mm[n][m] { 0 } else if fin == gx[n][m] { 1 } else { 2 };
    let (mut ra, mut rb, mut path) = (Vec::new(), Vec::new(), vec![(n, m)]);
    while i > 0 || j > 0 {
        if i == 0 {
            st = 2;
        } else if j == 0 {
            st = 1;
        }
        match st {
            0 => {
                let v = mm[i][j] - sub(x[i - 1], y[j - 1], ma, mi);
                ra.push(x[i - 1]);
                rb.push(y[j - 1]);
                i -= 1;
                j -= 1;
                st = if close(v, mm[i][j]) { 0 } else if close(v, gx[i][j]) { 1 } else { 2 };
            }
            1 => {
                let v = gx[i][j];
                ra.push(x[i - 1]);
                rb.push(b'-');
                i -= 1;
                st = if close(v, gx[i][j] - ext) { 1 } else if close(v, mm[i][j] - open - ext) { 0 } else { 2 };
            }
            _ => {
                let v = gy[i][j];
                ra.push(b'-');
                rb.push(y[j - 1]);
                j -= 1;
                st = if close(v, gy[i][j] - ext) { 2 } else if close(v, mm[i][j] - open - ext) { 0 } else { 1 };
            }
        }
        path.push((i, j));
    }
    ra.reverse();
    rb.reverse();
    path.reverse();
    Aln { score: fin, a: String::from_utf8_lossy(&ra).into(), b: String::from_utf8_lossy(&rb).into(), start: (0, 0), path }
}

/// Score an alignment with affine gaps (for checks).
pub fn affine_score(a: &str, b: &str, ma: f64, mi: f64, open: f64, ext: f64) -> f64 {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let mut s = 0.0;
    let mut prev = 0; // 0 match, 1 gap in b, 2 gap in a
    for k in 0..x.len() {
        let st = if x[k] == b'-' { 2 } else if y[k] == b'-' { 1 } else { 0 };
        s += match st {
            0 => sub(x[k], y[k], ma, mi),
            _ => -ext - if prev == st { 0.0 } else { open },
        };
        prev = st;
    }
    s
}

// ---------------------------------------------------------------- k-mers, index, mapping

pub fn kmer_counts(s: &str, k: usize) -> Vec<(String, usize)> {
    let mut m = std::collections::BTreeMap::new();
    if k > 0 {
        for w in s.as_bytes().windows(k) {
            *m.entry(String::from_utf8_lossy(w).into_owned()).or_insert(0) += 1;
        }
    }
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

fn hash_kmer(w: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in w {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// (w, k)-minimizers: for each window of `w` consecutive k-mers, the position of the k-mer with
/// the smallest hash (leftmost on ties); returned deduplicated in order.
pub fn minimizers(s: &str, k: usize, w: usize) -> Vec<usize> {
    let b = s.as_bytes();
    if k == 0 || b.len() < k {
        return Vec::new();
    }
    let hs: Vec<u64> = b.windows(k).map(hash_kmer).collect();
    let mut out: Vec<usize> = Vec::new();
    for st in 0..=hs.len().saturating_sub(w.max(1)) {
        let p = (st..(st + w.max(1)).min(hs.len())).min_by_key(|&i| (hs[i], i)).unwrap_or(st);
        if out.last() != Some(&p) {
            out.push(p);
        }
    }
    out
}

const MAX_FM_LEN: usize = 2_000_000;
const OCC_STEP: usize = 64;

/// O(n log n) prefix-doubling suffix sort with counting sort, matching `text[i..].cmp(&text[j..])`.
fn build_suffix_array(text: &[u8]) -> Vec<usize> {
    let n = text.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    let mut sa = vec![0usize; n];
    let mut rank = vec![0usize; n];
    let mut tmp = vec![0usize; n];
    let mut order = vec![0usize; n];
    // Initial counting sort on single bytes (1-based ranks so 0 is strictly smaller for out-of-bounds).
    let mut cnt = vec![0usize; 257];
    for &b in text {
        cnt[b as usize + 1] += 1;
    }
    for i in 1..257 {
        cnt[i] += cnt[i - 1];
    }
    for (i, &b) in text.iter().enumerate().rev() {
        let k = b as usize + 1;
        cnt[k] -= 1;
        sa[cnt[k]] = i;
    }
    let mut classes = 1usize;
    rank[sa[0]] = 1;
    for p in 1..n {
        if text[sa[p]] != text[sa[p - 1]] {
            classes += 1;
        }
        rank[sa[p]] = classes;
    }
    let mut k = 1usize;
    while k < n && classes < n {
        // Sort suffixes by second half (rank[i + k], or 0 when i + k >= n).
        let mut idx = 0usize;
        for i in n - k..n {
            order[idx] = i;
            idx += 1;
        }
        for &pos in &sa {
            if pos >= k {
                order[idx] = pos - k;
                idx += 1;
            }
        }
        // Stable counting sort of `order` by first half `rank[i]` (values in 1..=classes).
        cnt.clear();
        cnt.resize(classes + 2, 0);
        for &i in &order {
            cnt[rank[i]] += 1;
        }
        for c in 1..=classes {
            cnt[c] += cnt[c - 1];
        }
        for &i in order.iter().rev() {
            let r = rank[i];
            cnt[r] -= 1;
            sa[cnt[r]] = i;
        }
        // Recompute equivalence classes.
        tmp[sa[0]] = 1;
        let mut next_classes = 1usize;
        for p in 1..n {
            let cur = sa[p];
            let prev = sa[p - 1];
            let cur2 = if cur + k < n { rank[cur + k] } else { 0 };
            let prev2 = if prev + k < n { rank[prev + k] } else { 0 };
            if rank[cur] != rank[prev] || cur2 != prev2 {
                next_classes += 1;
            }
            tmp[cur] = next_classes;
        }
        std::mem::swap(&mut rank, &mut tmp);
        classes = next_classes;
        k <<= 1;
    }
    sa
}

/// Suffix array, BWT and FM-index over `text$` with checkpointed occurrence table (sampled every 64).
pub struct Fm {
    pub text: Vec<u8>,
    pub sa: Vec<usize>,
    pub bwt: Vec<u8>,
    alpha: Vec<u8>,
    c: Vec<usize>,
    occ: Vec<Vec<usize>>,
}

impl Fm {
    pub fn new(s: &str) -> Fm {
        let raw = s.as_bytes();
        let take = raw.len().min(MAX_FM_LEN);
        let mut text = Vec::with_capacity(take + 1);
        text.extend_from_slice(&raw[..take]);
        text.push(b'$');
        let sa = build_suffix_array(&text);
        let n = text.len();
        let bwt: Vec<u8> = sa.iter().map(|&i| text[(i + n - 1) % n]).collect();
        let mut counts = [0usize; 256];
        for &b in &text {
            counts[b as usize] += 1;
        }
        let mut alpha = Vec::new();
        let mut c = Vec::new();
        let mut sym_idx = [usize::MAX; 256];
        let mut prefix = 0usize;
        for (byte, &cnt) in counts.iter().enumerate() {
            if cnt > 0 {
                sym_idx[byte] = alpha.len();
                alpha.push(byte as u8);
                c.push(prefix);
                prefix += cnt;
            }
        }
        let n_ckpts = bwt.len() / OCC_STEP + 1;
        let mut occ = vec![vec![0usize; n_ckpts]; alpha.len()];
        let mut running = vec![0usize; alpha.len()];
        for (i, &b) in bwt.iter().enumerate() {
            if i % OCC_STEP == 0 {
                let blk = i / OCC_STEP;
                for k in 0..alpha.len() {
                    occ[k][blk] = running[k];
                }
            }
            running[sym_idx[b as usize]] += 1;
        }
        if bwt.len().is_multiple_of(OCC_STEP) {
            let blk = bwt.len() / OCC_STEP;
            for k in 0..alpha.len() {
                occ[k][blk] = running[k];
            }
        }
        Fm { text, sa, bwt, alpha, c, occ }
    }
    #[inline]
    fn occ_at(&self, k: usize, pos: usize) -> usize {
        let ch = self.alpha[k];
        let blk = pos / OCC_STEP;
        let mut cnt = self.occ[k][blk];
        for &b in &self.bwt[blk * OCC_STEP..pos] {
            cnt += usize::from(b == ch);
        }
        cnt
    }
    /// Backward search: the SA interval [lo, hi) of `p`.
    pub fn range(&self, p: &str, t: &mut Tracer) -> (usize, usize) {
        let (mut lo, mut hi) = (0, self.bwt.len());
        for (step, &ch) in p.as_bytes().iter().rev().enumerate() {
            t.op(2);
            let Ok(k) = self.alpha.binary_search(&ch) else { return (0, 0) };
            lo = self.c[k] + self.occ_at(k, lo);
            hi = self.c[k] + self.occ_at(k, hi);
            let (l, h) = (lo, hi);
            t.lazy(
                || format!("suffix '{}' -> rows [{l}, {h})", String::from_utf8_lossy(&p.as_bytes()[p.len() - step - 1..])),
                || Frame::Text { text: String::from_utf8_lossy(&self.bwt).into(), pat: p.into(), at: l, hi: (l..h).collect(), table: self.sa.iter().map(|&x| x as i64).collect() },
            );
            if lo >= hi {
                return (0, 0);
            }
        }
        (lo, hi)
    }
    pub fn locate(&self, p: &str, t: &mut Tracer) -> Vec<usize> {
        let (lo, hi) = self.range(p, t);
        let mut v: Vec<usize> = self.sa[lo..hi].to_vec();
        v.sort_unstable();
        v
    }
}

/// Seed-and-extend mapping of `read` against `reference`: exact k-mer seeds from the FM-index vote
/// for diagonals; the best diagonals are extended with Smith–Waterman in a window.
/// Returns (0-based reference start, score, aligned read, aligned reference).
pub fn map_read(fm: &Fm, reference: &str, read: &str, k: usize, t: &mut Tracer) -> Option<(usize, f64, String, String)> {
    let mut votes: std::collections::BTreeMap<i64, usize> = Default::default();
    let rb = read.as_bytes();
    let k = k.max(1).min(rb.len().max(1));
    let mut off = 0;
    while off + k <= rb.len() {
        for p in fm.locate(&read[off..off + k], &mut Tracer::quiet()) {
            *votes.entry(p as i64 - off as i64).or_insert(0) += 1;
        }
        t.op(1);
        off += k;
    }
    let mut d: Vec<(i64, usize)> = votes.into_iter().collect();
    d.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut best: Option<(usize, f64, String, String)> = None;
    for &(diag, _) in d.iter().take(3) {
        let lo = (diag - 8).max(0) as usize;
        let hi = ((diag + read.len() as i64 + 8).max(0) as usize).min(reference.len());
        if lo >= hi {
            continue;
        }
        let a = sw(read, &reference[lo..hi], 2.0, -3.0, -5.0, t);
        if best.as_ref().is_none_or(|b| a.score > b.1) {
            best = Some((lo + a.start.1, a.score, a.a, a.b));
        }
    }
    best
}

// ---------------------------------------------------------------- assembly

/// Toy de Bruijn assembler: distinct k-mers of the reads become edges between (k-1)-mers; an
/// Eulerian path (Hierholzer) spells the contig. Returns the contigs (one per component path).
pub fn de_bruijn(reads: &[String], k: usize, t: &mut Tracer) -> Vec<String> {
    let mut kmers = std::collections::BTreeSet::new();
    for r in reads {
        for w in r.as_bytes().windows(k.max(2)) {
            kmers.insert(w.to_vec());
        }
    }
    let mut ids: std::collections::BTreeMap<Vec<u8>, usize> = Default::default();
    let mut name: Vec<Vec<u8>> = Vec::new();
    let mut id = |v: &[u8], name: &mut Vec<Vec<u8>>| {
        let n = ids.len();
        *ids.entry(v.to_vec()).or_insert_with(|| {
            name.push(v.to_vec());
            n
        })
    };
    let mut edges = Vec::new();
    for km in &kmers {
        let a = id(&km[..km.len() - 1], &mut name);
        let b = id(&km[1..], &mut name);
        edges.push((a, b));
    }
    let n = name.len();
    t.step(
        format!("{} k-mers -> {} nodes, {} edges", kmers.len(), n, edges.len()),
        Frame::Graph { node: vec![0.0; n], hi: vec![], edges: (0..edges.len()).collect(), done: vec![] },
    );
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let (mut indeg, mut outdeg) = (vec![0i64; n], vec![0i64; n]);
    for &(a, b) in &edges {
        adj[a].push(b);
        outdeg[a] += 1;
        indeg[b] += 1;
    }
    for a in adj.iter_mut() {
        a.reverse();
    }
    let mut contigs = Vec::new();
    loop {
        let start = (0..n).find(|&v| !adj[v].is_empty() && outdeg[v] - indeg[v] == 1).or_else(|| (0..n).find(|&v| !adj[v].is_empty() && indeg[v] == 0)).or_else(|| (0..n).find(|&v| !adj[v].is_empty()));
        let Some(s) = start else { break };
        let mut stack = vec![s];
        let mut path = Vec::new();
        while let Some(&v) = stack.last() {
            t.op(1);
            if let Some(w) = adj[v].pop() {
                outdeg[v] -= 1;
                indeg[w] -= 1;
                stack.push(w);
            } else {
                path.push(stack.pop().unwrap_or(v));
            }
        }
        path.reverse();
        let mut c = name[path[0]].clone();
        for &v in &path[1..] {
            c.push(*name[v].last().unwrap_or(&b'N'));
        }
        t.step(format!("Eulerian walk of {} nodes", path.len()), Frame::Graph { node: (0..n).map(|v| f64::from(path.contains(&v))).collect(), hi: path.clone(), edges: vec![], done: vec![] });
        contigs.push(String::from_utf8_lossy(&c).into_owned());
    }
    contigs
}

// ---------------------------------------------------------------- phylogenetics

/// Build an ordered [`Tree`] (root first, parents before children) from child lists.
fn make_tree(label: &[String], len: &[f64], kids: &[Vec<usize>], root: usize) -> Tree {
    let mut t = Tree::default();
    let mut st = vec![(root, None)];
    while let Some((v, p)) = st.pop() {
        t.nodes.push((label[v].clone(), len[v], p));
        let me = t.nodes.len() - 1;
        for &c in kids[v].iter().rev() {
            st.push((c, Some(me)));
        }
    }
    t
}

fn tree_frame(label: &[String], parent: &[Option<usize>], hi: &[usize]) -> Frame {
    Frame::Tree { nodes: label.iter().cloned().zip(parent.iter().copied()).collect(), hi: hi.to_vec() }
}

/// UPGMA on a distance matrix (ultrametric, rooted).
pub fn upgma(names: &[String], d: &[Vec<f64>], t: &mut Tracer) -> Tree {
    let n = names.len();
    let mut label: Vec<String> = names.to_vec();
    let mut len = vec![0.0; n];
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut height = vec![0.0; n];
    let mut size = vec![1.0; n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut active: Vec<usize> = (0..n).collect();
    let mut dist: Vec<Vec<f64>> = d.to_vec();
    while active.len() > 1 {
        let mut best = (f64::INFINITY, 0, 0);
        for (x, &i) in active.iter().enumerate() {
            for &j in &active[x + 1..] {
                t.cmp();
                if dist[i][j] < best.0 {
                    best = (dist[i][j], i, j);
                }
            }
        }
        let (dij, i, j) = best;
        let u = label.len();
        label.push(String::new());
        height.push(dij / 2.0);
        len.push(0.0);
        size.push(size[i] + size[j]);
        kids.push(vec![i, j]);
        parent.push(None);
        parent[i] = Some(u);
        parent[j] = Some(u);
        len[i] = dij / 2.0 - height[i];
        len[j] = dij / 2.0 - height[j];
        for row in dist.iter_mut() {
            row.push(0.0);
        }
        dist.push(vec![0.0; u + 1]);
        for &k in &active {
            if k != i && k != j {
                let v = (dist[i][k] * size[i] + dist[j][k] * size[j]) / (size[i] + size[j]);
                dist[u][k] = v;
                dist[k][u] = v;
            }
        }
        active.retain(|&k| k != i && k != j);
        active.push(u);
        t.step(format!("join {} and {} at height {}", label_of(&label, &kids, i), label_of(&label, &kids, j), dij / 2.0), tree_frame(&label, &parent, &[i, j, u]));
    }
    make_tree(&label, &len, &kids, active[0])
}

fn label_of(label: &[String], kids: &[Vec<usize>], i: usize) -> String {
    if kids[i].is_empty() {
        label[i].clone()
    } else {
        format!("({})", kids[i].iter().map(|&k| label_of(label, kids, k)).collect::<Vec<_>>().join(","))
    }
}

/// Neighbour joining (Saitou–Nei); the result is rooted at the last internal node.
pub fn nj(names: &[String], d: &[Vec<f64>], t: &mut Tracer) -> Tree {
    let n = names.len();
    let mut label: Vec<String> = names.to_vec();
    let mut len = vec![0.0; n];
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut active: Vec<usize> = (0..n).collect();
    let mut dist: Vec<Vec<f64>> = d.to_vec();
    if n == 1 {
        return make_tree(&label, &len, &kids, 0);
    }
    while active.len() > 2 {
        let r = active.len() as f64;
        let sums: Vec<f64> = active.iter().map(|&i| active.iter().map(|&k| dist[i][k]).sum()).collect();
        let mut best = (f64::INFINITY, 0, 0);
        for x in 0..active.len() {
            for y in x + 1..active.len() {
                t.cmp();
                let q = (r - 2.0) * dist[active[x]][active[y]] - sums[x] - sums[y];
                if q < best.0 {
                    best = (q, x, y);
                }
            }
        }
        let (_, x, y) = best;
        let (i, j) = (active[x], active[y]);
        let li = 0.5 * dist[i][j] + (sums[x] - sums[y]) / (2.0 * (r - 2.0));
        let lj = dist[i][j] - li;
        let u = label.len();
        label.push(String::new());
        len.push(0.0);
        kids.push(vec![i, j]);
        parent.push(None);
        parent[i] = Some(u);
        parent[j] = Some(u);
        len[i] = li;
        len[j] = lj;
        for row in dist.iter_mut() {
            row.push(0.0);
        }
        dist.push(vec![0.0; u + 1]);
        for &k in &active {
            if k != i && k != j {
                let v = 0.5 * (dist[i][k] + dist[j][k] - dist[i][j]);
                dist[u][k] = v;
                dist[k][u] = v;
            }
        }
        active.retain(|&k| k != i && k != j);
        active.push(u);
        t.step(format!("join {} ({li:.3}) and {} ({lj:.3})", label_of(&label, &kids, i), label_of(&label, &kids, j)), tree_frame(&label, &parent, &[i, j, u]));
    }
    // Last two: hang the leaf-most one under the other with the remaining distance.
    let (a, b) = (active[0], active[1]);
    let (root, child) = if kids[b].is_empty() { (a, b) } else { (b, a) };
    kids[root].push(child);
    len[child] = dist[a][b];
    make_tree(&label, &len, &kids, root)
}

/// Branch length of the edge above the leaf named `leaf`.
pub fn leaf_len(t: &Tree, leaf: &str) -> Option<f64> {
    t.nodes.iter().find(|n| n.0 == leaf).map(|n| n.1)
}

// ---------------------------------------------------------------- HMMs

/// A discrete HMM: initial `pi`, transitions `a[i][j]`, emissions `b[i][symbol]`.
#[derive(Clone, Debug)]
pub struct Hmm {
    pub pi: Vec<f64>,
    pub a: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
}

impl Hmm {
    /// The occasionally dishonest casino (Durbin et al. §3.2): fair and loaded dice, symbols 0..6.
    pub fn casino() -> Hmm {
        Hmm { pi: vec![0.5, 0.5], a: vec![vec![0.95, 0.05], vec![0.1, 0.9]], b: vec![vec![1.0 / 6.0; 6], vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.5]] }
    }
    pub fn viterbi(&self, o: &[usize], t: &mut Tracer) -> (Vec<usize>, f64) {
        let s = self.pi.len();
        if o.is_empty() {
            return (Vec::new(), 0.0);
        }
        let mut v = vec![vec![NEG; s]; o.len()];
        let mut bp = vec![vec![0usize; s]; o.len()];
        for k in 0..s {
            v[0][k] = self.pi[k].ln() + self.b[k][o[0]].ln();
        }
        for i in 1..o.len() {
            for k in 0..s {
                let (arg, best) = (0..s).map(|j| (j, v[i - 1][j] + self.a[j][k].ln())).fold((0, NEG), |m, x| if x.1 > m.1 { x } else { m });
                t.op(s as u64);
                v[i][k] = best + self.b[k][o[i]].ln();
                bp[i][k] = arg;
            }
            let vv = &v;
            t.lazy(|| format!("t = {i}: best log-probability per state"), || {
                let mut m = Mat::new(s, i + 1);
                for (c, row) in vv.iter().take(i + 1).enumerate() {
                    for (r, x) in row.iter().enumerate() {
                        m.set(r, c, *x);
                    }
                }
                Frame::Matrix { m, hi: vec![] }
            });
        }
        let last = o.len() - 1;
        let mut k = (0..s).fold(0, |m, x| if v[last][x] > v[last][m] { x } else { m });
        let lp = v[last][k];
        let mut path = vec![k; o.len()];
        for i in (1..o.len()).rev() {
            k = bp[i][k];
            path[i - 1] = k;
        }
        (path, lp)
    }
    /// Scaled forward: per-step alphas (normalised) and the log-likelihood.
    pub fn forward(&self, o: &[usize]) -> (Vec<Vec<f64>>, Vec<f64>, f64) {
        let s = self.pi.len();
        let mut al = Vec::with_capacity(o.len());
        let mut sc = Vec::with_capacity(o.len());
        for (i, &x) in o.iter().enumerate() {
            let mut row: Vec<f64> = (0..s).map(|k| if i == 0 { self.pi[k] } else { (0..s).map(|j| al.last().map(|p: &Vec<f64>| p[j]).unwrap_or(0.0) * self.a[j][k]).sum() } * self.b[k][x]).collect();
            let c: f64 = row.iter().sum();
            row.iter_mut().for_each(|r| *r /= c);
            al.push(row);
            sc.push(c);
        }
        let ll = sc.iter().map(|c| c.ln()).sum();
        (al, sc, ll)
    }
    /// Posterior state probabilities P(state at i | all observations) via forward–backward.
    pub fn posterior(&self, o: &[usize], t: &mut Tracer) -> (Vec<Vec<f64>>, f64) {
        let s = self.pi.len();
        let (al, sc, ll) = self.forward(o);
        let mut be = vec![vec![1.0; s]; o.len()];
        for i in (0..o.len().saturating_sub(1)).rev() {
            for k in 0..s {
                be[i][k] = (0..s).map(|j| self.a[k][j] * self.b[j][o[i + 1]] * be[i + 1][j]).sum::<f64>() / sc[i + 1];
            }
            t.op(s as u64 * s as u64);
        }
        let post: Vec<Vec<f64>> = (0..o.len())
            .map(|i| {
                let r: Vec<f64> = (0..s).map(|k| al[i][k] * be[i][k]).collect();
                let z: f64 = r.iter().sum();
                r.into_iter().map(|x| x / z).collect()
            })
            .collect();
        t.step("posterior P(loaded) along the sequence", Frame::Series { xy: post.iter().enumerate().map(|(i, p)| [i as f64, *p.last().unwrap_or(&0.0)]).collect(), marks: vec![] });
        (post, ll)
    }
}

/// A profile HMM (match / insert / delete) built from a gapped multiple alignment; columns with
/// under half gaps are match states. Emissions are counted with +1 pseudocounts; transitions are
/// fixed (`mm`, `mi`, `md`, ...) — a simplification of HMMER's estimated transitions.
pub struct Profile {
    pub alpha: Vec<u8>,
    pub em: Vec<Vec<f64>>,
    pub bg: Vec<f64>,
}

impl Profile {
    pub fn from_msa(msa: &[String]) -> Profile {
        let mut alpha: Vec<u8> = msa.iter().flat_map(|s| s.bytes()).filter(|&b| b != b'-' && b != b'.').map(|b| b.to_ascii_uppercase()).collect();
        alpha.sort_unstable();
        alpha.dedup();
        let cols = msa.iter().map(String::len).max().unwrap_or(0);
        let mut em = Vec::new();
        let mut bg = vec![1.0; alpha.len()];
        for c in 0..cols {
            let col: Vec<u8> = msa.iter().filter_map(|s| s.as_bytes().get(c).copied()).collect();
            let gaps = col.iter().filter(|&&b| b == b'-' || b == b'.').count();
            let mut cnt = vec![1.0; alpha.len()];
            for &b in &col {
                if let Some(k) = alpha.iter().position(|&a| a == b.to_ascii_uppercase()) {
                    cnt[k] += 1.0;
                    bg[k] += 1.0;
                }
            }
            if gaps * 2 < col.len() {
                let z: f64 = cnt.iter().sum();
                em.push(cnt.into_iter().map(|x| x / z).collect());
            }
        }
        let z: f64 = bg.iter().sum();
        Profile { alpha, em, bg: bg.into_iter().map(|x| x / z).collect() }
    }
    /// Global Viterbi log-odds score of `seq` against the profile.
    pub fn viterbi(&self, seq: &str, t: &mut Tracer) -> f64 {
        let (mm, mi, md, ii, im, dd, dm) = (0.9f64.ln(), 0.05f64.ln(), 0.05f64.ln(), 0.4f64.ln(), 0.6f64.ln(), 0.4f64.ln(), 0.6f64.ln());
        let x: Vec<Option<usize>> = seq.bytes().map(|b| self.alpha.iter().position(|&a| a == b.to_ascii_uppercase())).collect();
        let (l, n) = (self.em.len(), x.len());
        let e = |j: usize, i: usize| x[i].map(|k| (self.em[j][k] / self.bg[k]).ln()).unwrap_or(-4.0);
        let mut vm = vec![vec![NEG; n + 1]; l + 1];
        let mut vi = vm.clone();
        let mut vd = vm.clone();
        vm[0][0] = 0.0;
        for j in 0..=l {
            for i in 0..=n {
                t.op(9);
                if j > 0 && i > 0 {
                    vm[j][i] = e(j - 1, i - 1) + (vm[j - 1][i - 1] + mm).max(vi[j - 1][i - 1] + im).max(vd[j - 1][i - 1] + dm);
                }
                if i > 0 {
                    vi[j][i] = (vm[j][i - 1] + mi).max(vi[j][i - 1] + ii);
                }
                if j > 0 {
                    vd[j][i] = (vm[j - 1][i] + md).max(vd[j - 1][i] + dd);
                }
            }
        }
        let fin = vm[l][n].max(vi[l][n]).max(vd[l][n]);
        t.step(format!("profile Viterbi log-odds {fin:.3}"), dp_frame(&vm, &[(l, n)]));
        fin
    }
}

// ---------------------------------------------------------------- motifs

/// Gibbs motif sampler (Lawrence et al. 1993) with restarts; returns (start per sequence,
/// consensus, information content in bits).
pub fn gibbs(seqs: &[String], w: usize, iters: usize, restarts: usize, seed: u64, t: &mut Tracer) -> (Vec<usize>, String, f64) {
    let alpha = b"ACGT";
    let idx = |b: u8| alpha.iter().position(|&a| a == b.to_ascii_uppercase());
    let mut rng = seed ^ 0x5DEE_CE66D;
    let profile = |pos: &[usize], skip: Option<usize>| {
        let mut p = vec![[0.5f64; 4]; w];
        for (s, &st) in seqs.iter().zip(pos).enumerate().filter(|(i, _)| Some(*i) != skip).map(|(_, (sq, st))| (sq.as_bytes(), st)) {
            for c in 0..w {
                if let Some(k) = s.get(st + c).and_then(|&b| idx(b)) {
                    p[c][k] += 1.0;
                }
            }
        }
        for r in p.iter_mut() {
            let z: f64 = r.iter().sum();
            r.iter_mut().for_each(|x| *x /= z);
        }
        p
    };
    let info = |p: &[[f64; 4]]| p.iter().map(|r| 2.0 + r.iter().map(|&x| if x > 0.0 { x * x.log2() } else { 0.0 }).sum::<f64>()).sum::<f64>();
    if seqs.is_empty() || w == 0 {
        return (vec![0; seqs.len()], String::new(), 0.0);
    }
    let mut best: (Vec<usize>, f64) = (vec![0; seqs.len()], NEG);
    for rs in 0..restarts.max(1) {
        let mut pos: Vec<usize> = seqs.iter().map(|s| (lcg(&mut rng) * (s.len().saturating_sub(w) + 1) as f64) as usize).collect();
        for it in 0..iters {
            let i = it % seqs.len();
            let p = profile(&pos, Some(i));
            let s = seqs[i].as_bytes();
            let ws: Vec<f64> = (0..=s.len().saturating_sub(w)).map(|st| (0..w).map(|c| s.get(st + c).and_then(|&b| idx(b)).map(|k| p[c][k] / 0.25).unwrap_or(1.0)).product()).collect();
            t.op(ws.len() as u64 * w as u64);
            let z: f64 = ws.iter().sum();
            let mut r = lcg(&mut rng) * z;
            let mut pick = 0;
            for (k, &x) in ws.iter().enumerate() {
                r -= x;
                if r <= 0.0 {
                    pick = k;
                    break;
                }
            }
            pos[i] = pick;
        }
        let ic = info(&profile(&pos, None));
        t.step(format!("restart {rs}: information {ic:.2} bits"), Frame::Table { rows: seqs.iter().zip(&pos).map(|(s, &p)| (p.to_string(), s.get(p..p + w).unwrap_or("").to_string())).collect(), hi: vec![] });
        if ic > best.1 {
            best = (pos, ic);
        }
    }
    let p = profile(&best.0, None);
    let cons: String = p.iter().map(|r| alpha[(0..4).fold(0, |m, k| if r[k] > r[m] { k } else { m })] as char).collect();
    (best.0, cons, best.1)
}

// ---------------------------------------------------------------- RNA folding

fn pairs(a: u8, b: u8) -> bool {
    matches!((a.to_ascii_uppercase(), b.to_ascii_uppercase()), (b'A', b'U') | (b'U', b'A') | (b'G', b'C') | (b'C', b'G') | (b'G', b'U') | (b'U', b'G') | (b'A', b'T') | (b'T', b'A'))
}

fn dot_bracket(n: usize, p: &[(usize, usize)]) -> String {
    let mut s = vec![b'.'; n];
    for &(i, j) in p {
        s[i] = b'(';
        s[j] = b')';
    }
    String::from_utf8_lossy(&s).into()
}

/// Nussinov base-pair maximisation (hairpin loops of at least `min_loop` unpaired bases).
pub fn nussinov(seq: &str, min_loop: usize, t: &mut Tracer) -> (usize, String) {
    let s = seq.as_bytes();
    let n = s.len();
    if n == 0 {
        return (0, String::new());
    }
    let mut m = vec![vec![0usize; n]; n];
    for d in min_loop + 1..n {
        for i in 0..n - d {
            let j = i + d;
            t.op(d as u64);
            let mut v = m[i + 1][j].max(m[i][j - 1]);
            if pairs(s[i], s[j]) {
                v = v.max(m[i + 1][j - 1] + 1);
            }
            for k in i + 1..j {
                v = v.max(m[i][k] + m[k + 1][j]);
            }
            m[i][j] = v;
        }
        let mm = &m;
        t.lazy(|| format!("diagonal {d} filled"), || dp_frame(&mm.iter().map(|r| r.iter().map(|&x| x as f64).collect()).collect::<Vec<_>>(), &[]));
    }
    let mut out = Vec::new();
    let mut st = vec![(0, n - 1)];
    while let Some((i, j)) = st.pop() {
        if i >= j || m[i][j] == 0 {
            continue;
        }
        if m[i][j] == m[i + 1][j] {
            st.push((i + 1, j));
        } else if m[i][j] == m[i][j - 1] {
            st.push((i, j - 1));
        } else if pairs(s[i], s[j]) && j - i > min_loop && m[i][j] == m[i + 1][j - 1] + 1 {
            out.push((i, j));
            st.push((i + 1, j - 1));
        } else if let Some(k) = (i + 1..j).find(|&k| m[i][j] == m[i][k] + m[k + 1][j]) {
            st.push((i, k));
            st.push((k + 1, j));
        }
    }
    (m[0][n - 1], dot_bracket(n, &out))
}

fn pair_e(a: u8, b: u8) -> f64 {
    match (a.to_ascii_uppercase(), b.to_ascii_uppercase()) {
        (b'G', b'C') | (b'C', b'G') => 3.3,
        (b'G', b'U') | (b'U', b'G') => 1.3,
        _ => 2.1,
    }
}

/// A simplified Zuker minimum-free-energy fold (kcal/mol): stacking energies averaged from pair
/// strengths (GC 3.3, AU 2.1, GU 1.3 — rough Turner-like values), hairpin / bulge / interior loop
/// penalties by length, and a linear multiloop (a = 3.4, b = 0.4, c = 0). Not the full Turner 2004
/// model: no dangles, terminal mismatches or special hairpins.
pub fn zuker(seq: &str, t: &mut Tracer) -> (f64, String) {
    const INF: f64 = 1e9;
    const MAXLOOP: usize = 20;
    let s = seq.as_bytes();
    let n = s.len();
    if n < 5 {
        return (0.0, ".".repeat(n));
    }
    let hairpin = |l: usize| if l < 3 { INF } else { [0.0, 0.0, 0.0, 5.4, 5.6, 5.7, 5.4][l.min(6)] + if l > 6 { 1.75 * 0.616 * (l as f64 / 6.0).ln() } else { 0.0 } };
    let internal = |l1: usize, l2: usize| {
        let l = l1 + l2;
        if l1 == 0 || l2 == 0 {
            if l == 1 {
                3.8
            } else {
                2.8 + 1.08 * (l as f64).ln()
            }
        } else {
            1.0 + 1.08 * (l as f64).ln() + 0.5 * (l1 as f64 - l2 as f64).abs().min(3.0)
        }
    };
    let (ma, mb, mc) = (3.4, 0.4, 0.0);
    let mut v = vec![vec![INF; n]; n];
    let mut wm = vec![vec![INF; n]; n];
    for d in 4..n {
        for i in 0..n - d {
            let j = i + d;
            if pairs(s[i], s[j]) {
                let mut best = hairpin(j - i - 1);
                for p in i + 1..(i + MAXLOOP + 2).min(j) {
                    for q in (p + 4..j).rev() {
                        let (l1, l2) = (p - i - 1, j - q - 1);
                        if l1 + l2 > MAXLOOP {
                            break;
                        }
                        if v[p][q] >= INF {
                            continue;
                        }
                        let e = if l1 + l2 == 0 { -(pair_e(s[i], s[j]) + pair_e(s[p], s[q])) / 2.0 } else { internal(l1, l2) };
                        best = best.min(e + v[p][q]);
                    }
                }
                for k in i + 2..j - 1 {
                    best = best.min(ma + mc + wm[i + 1][k] + wm[k + 1][j - 1]);
                }
                v[i][j] = best;
                t.op((d * d) as u64);
            }
            let mut w = v[i][j] + mb;
            w = w.min(wm[i + 1][j] + mc).min(wm[i][j - 1] + mc);
            for k in i + 1..j {
                w = w.min(wm[i][k] + wm[k + 1][j]);
            }
            wm[i][j] = w;
        }
        let vv = &v;
        t.lazy(|| format!("diagonal {d}: loop energies"), || dp_frame(&vv.iter().map(|r| r.iter().map(|&x| if x >= INF { f64::NEG_INFINITY } else { x }).collect()).collect::<Vec<_>>(), &[]));
    }
    let mut f = vec![0.0f64; n + 1];
    for j in 1..=n {
        f[j] = f[j - 1];
        for i in 0..j {
            if v[i][j - 1] < INF {
                f[j] = f[j].min(f[i] + v[i][j - 1]);
            }
        }
    }
    // Traceback.
    let mut out = Vec::new();
    let mut stk: Vec<(u8, usize, usize)> = vec![(b'F', 0, n)];
    let eq = |a: f64, b: f64| (a - b).abs() < 1e-9;
    while let Some((kind, i, j)) = stk.pop() {
        match kind {
            b'F' => {
                if j == 0 {
                    continue;
                }
                if eq(f[j], f[j - 1]) {
                    stk.push((b'F', 0, j - 1));
                } else if let Some(k) = (0..j).find(|&k| v[k][j - 1] < INF && eq(f[j], f[k] + v[k][j - 1])) {
                    stk.push((b'V', k, j - 1));
                    stk.push((b'F', 0, k));
                }
            }
            b'V' => {
                out.push((i, j));
                let tv = v[i][j];
                if eq(tv, hairpin(j - i - 1)) {
                    continue;
                }
                let mut done = false;
                'o: for p in i + 1..(i + MAXLOOP + 2).min(j) {
                    for q in (p + 4..j).rev() {
                        let (l1, l2) = (p - i - 1, j - q - 1);
                        if l1 + l2 > MAXLOOP {
                            break;
                        }
                        if v[p][q] >= INF {
                            continue;
                        }
                        let e = if l1 + l2 == 0 { -(pair_e(s[i], s[j]) + pair_e(s[p], s[q])) / 2.0 } else { internal(l1, l2) };
                        if eq(tv, e + v[p][q]) {
                            stk.push((b'V', p, q));
                            done = true;
                            break 'o;
                        }
                    }
                }
                if !done {
                    if let Some(k) = (i + 2..j - 1).find(|&k| eq(tv, ma + mc + wm[i + 1][k] + wm[k + 1][j - 1])) {
                        stk.push((b'M', i + 1, k));
                        stk.push((b'M', k + 1, j - 1));
                    }
                }
            }
            _ => {
                let w = wm[i][j];
                if eq(w, v[i][j] + mb) {
                    stk.push((b'V', i, j));
                } else if i < j && eq(w, wm[i + 1][j] + mc) {
                    stk.push((b'M', i + 1, j));
                } else if i < j && eq(w, wm[i][j - 1] + mc) {
                    stk.push((b'M', i, j - 1));
                } else if let Some(k) = (i + 1..j).find(|&k| eq(w, wm[i][k] + wm[k + 1][j])) {
                    stk.push((b'M', i, k));
                    stk.push((b'M', k + 1, j));
                }
            }
        }
    }
    (f[n], dot_bracket(n, &out))
}

// ---------------------------------------------------------------- structure superposition

fn jacobi4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [[0.0; 4]; 4];
    for (i, r) in v.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    for _ in 0..100 {
        let mut off = 0.0;
        for p in 0..4 {
            for q in p + 1..4 {
                off += a[p][q] * a[p][q];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let t = if th == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for r in v.iter_mut() {
                    let (vp, vq) = (r[p], r[q]);
                    r[p] = c * vp - s * vq;
                    r[q] = s * vp + c * vq;
                }
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

/// Optimal superposition of `p` onto `q` (Kabsch problem, solved with Horn's quaternion method):
/// returns (rotation R, translation t, RMSD) with q ≈ R p + t.
pub fn kabsch(p: &[[f64; 3]], q: &[[f64; 3]], t: &mut Tracer) -> ([[f64; 3]; 3], [f64; 3], f64) {
    let m = p.len().min(q.len());
    if m == 0 {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3], 0.0);
    }
    let (p, q) = (&p[..m], &q[..m]);
    let n = m as f64;
    let cen = |x: &[[f64; 3]]| {
        let mut c = [0.0; 3];
        for a in x {
            for k in 0..3 {
                c[k] += a[k] / n;
            }
        }
        c
    };
    let (cp, cq) = (cen(p), cen(q));
    let mut s = [[0.0; 3]; 3];
    let mut e0 = 0.0;
    for (a, b) in p.iter().zip(q) {
        let a = [a[0] - cp[0], a[1] - cp[1], a[2] - cp[2]];
        let b = [b[0] - cq[0], b[1] - cq[1], b[2] - cq[2]];
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += a[i] * b[j];
            }
            e0 += a[i] * a[i] + b[i] * b[i];
        }
        t.op(9);
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let nm = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let (ev, vecs) = jacobi4(nm);
    let k = (0..4).fold(0, |m, x| if ev[x] > ev[m] { x } else { m });
    let (w, x, y, z) = (vecs[0][k], vecs[1][k], vecs[2][k], vecs[3][k]);
    let r = [
        [w * w + x * x - y * y - z * z, 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), w * w - x * x + y * y - z * z, 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ];
    let rmsd = ((e0 - 2.0 * ev[k]).max(0.0) / n).sqrt();
    let tr = [0, 1, 2].map(|i| cq[i] - (r[i][0] * cp[0] + r[i][1] * cp[1] + r[i][2] * cp[2]));
    t.step(format!("RMSD after superposition {rmsd:.4} Å"), Frame::Points { pts: p.iter().map(|a| [a[0], a[1]]).chain(q.iter().map(|b| [b[0], b[1]])).collect(), path: vec![], segs: (0..p.len()).map(|i| (i, i + p.len())).collect(), hi: vec![], label: vec![] });
    (r, tr, rmsd)
}

pub fn rmsd(p: &[[f64; 3]], q: &[[f64; 3]]) -> f64 {
    let n = p.len().min(q.len()).max(1) as f64;
    (p.iter().zip(q).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>()).sum::<f64>() / n).sqrt()
}

// ---------------------------------------------------------------- single cell

/// Library-size normalise each cell to `target` counts and log1p.
pub fn sc_normalise(x: &[Vec<f64>], target: f64) -> Vec<Vec<f64>> {
    x.iter()
        .map(|r| {
            let s: f64 = r.iter().sum::<f64>().max(1e-12);
            r.iter().map(|&v| (v / s * target).ln_1p()).collect()
        })
        .collect()
}

/// Highly variable genes: the `n` genes with the largest dispersion (variance / mean).
pub fn sc_hvg(x: &[Vec<f64>], n: usize) -> Vec<usize> {
    let g = x.first().map(Vec::len).unwrap_or(0);
    let c = x.len().max(1) as f64;
    let mut d: Vec<(usize, f64)> = (0..g)
        .map(|j| {
            let m = x.iter().map(|r| r[j]).sum::<f64>() / c;
            let v = x.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / c;
            (j, if m > 1e-12 { v / m } else { 0.0 })
        })
        .collect();
    d.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut v: Vec<usize> = d.into_iter().take(n).map(|x| x.0).collect();
    v.sort_unstable();
    v
}

/// PCA by power iteration with deflation on the centred matrix: (scores cells×k, variances).
pub fn sc_pca(x: &[Vec<f64>], k: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let (c, g) = (x.len(), x.first().map(Vec::len).unwrap_or(0));
    let mean: Vec<f64> = (0..g).map(|j| x.iter().map(|r| r[j]).sum::<f64>() / c.max(1) as f64).collect();
    let xc: Vec<Vec<f64>> = x.iter().map(|r| r.iter().zip(&mean).map(|(a, m)| a - m).collect()).collect();
    let mut cov = vec![vec![0.0; g]; g];
    for r in &xc {
        for i in 0..g {
            for j in 0..g {
                cov[i][j] += r[i] * r[j] / (c.max(2) - 1) as f64;
            }
        }
    }
    let mut rng = seed + 1;
    let mut comps = Vec::new();
    let mut vars = Vec::new();
    for _ in 0..k.min(g) {
        let mut v: Vec<f64> = (0..g).map(|_| lcg(&mut rng) - 0.5).collect();
        let mut lam = 0.0;
        for _ in 0..300 {
            let mut w: Vec<f64> = (0..g).map(|i| (0..g).map(|j| cov[i][j] * v[j]).sum()).collect();
            let nrm = w.iter().map(|a| a * a).sum::<f64>().sqrt();
            if nrm < 1e-300 {
                break;
            }
            w.iter_mut().for_each(|a| *a /= nrm);
            lam = nrm;
            v = w;
        }
        for i in 0..g {
            for j in 0..g {
                cov[i][j] -= lam * v[i] * v[j];
            }
        }
        comps.push(v);
        vars.push(lam);
    }
    let scores = xc.iter().map(|r| comps.iter().map(|v| r.iter().zip(v).map(|(a, b)| a * b).sum()).collect()).collect();
    (scores, vars)
}

/// Symmetric kNN graph (unit weights) on rows of `x`.
pub fn knn_graph(x: &[Vec<f64>], k: usize) -> Vec<Vec<usize>> {
    let n = x.len();
    let mut adj = vec![std::collections::BTreeSet::new(); n];
    for i in 0..n {
        let mut d: Vec<(f64, usize)> = (0..n).filter(|&j| j != i).map(|j| (x[i].iter().zip(&x[j]).map(|(a, b)| (a - b).powi(2)).sum(), j)).collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, j) in d.iter().take(k) {
            adj[i].insert(j);
            adj[j].insert(i);
        }
    }
    adj.into_iter().map(|s| s.into_iter().collect()).collect()
}

/// Louvain-lite: the local-moving phase of Louvain (greedy modularity gain, repeated until no move
/// helps), then one greedy community-merge pass instead of full multi-level aggregation. Returns (community per node, modularity).
pub fn louvain_lite(adj: &[Vec<usize>], t: &mut Tracer) -> (Vec<usize>, f64) {
    let n = adj.len();
    let deg: Vec<f64> = adj.iter().map(|a| a.len() as f64).collect();
    let m2: f64 = deg.iter().sum::<f64>().max(1e-12);
    let mut com: Vec<usize> = (0..n).collect();
    let mut tot = deg.clone();
    for round in 0..50 {
        let mut moved = false;
        for i in 0..n {
            let ci = com[i];
            tot[ci] -= deg[i];
            let mut links: std::collections::BTreeMap<usize, f64> = Default::default();
            for &j in &adj[i] {
                *links.entry(com[j]).or_insert(0.0) += 1.0;
            }
            let gain = |c: usize, l: f64| l - tot[c] * deg[i] / m2;
            let mut best = (ci, gain(ci, *links.get(&ci).unwrap_or(&0.0)));
            for (&c, &l) in &links {
                let g = gain(c, l);
                t.cmp();
                if g > best.1 + 1e-12 {
                    best = (c, g);
                }
            }
            com[i] = best.0;
            tot[best.0] += deg[i];
            moved |= best.0 != ci;
        }
        let cc = com.clone();
        t.step(format!("round {round}: {} communities", { let mut s = cc.clone(); s.sort_unstable(); s.dedup(); s.len() }), Frame::Graph { node: cc.iter().map(|&c| c as f64).collect(), hi: vec![], edges: vec![], done: vec![] });
        if !moved {
            break;
        }
    }
    // Aggregation (one coarse level, greedy): merge two communities while it raises modularity.
    loop {
        let mut ids: Vec<usize> = com.clone();
        ids.sort_unstable();
        ids.dedup();
        let k = ids.len();
        let pos = |c: usize| ids.binary_search(&c).unwrap_or(0);
        let mut ecd = vec![vec![0.0; k]; k];
        let mut dt = vec![0.0; k];
        for i in 0..n {
            dt[pos(com[i])] += deg[i];
            for &j in &adj[i] {
                ecd[pos(com[i])][pos(com[j])] += 0.5;
            }
        }
        let mut best = (1e-12, 0, 0);
        for a in 0..k {
            for b in a + 1..k {
                t.cmp();
                let dq = 2.0 * (ecd[a][b] / m2 - dt[a] * dt[b] / (m2 * m2));
                if dq > best.0 {
                    best = (dq, a, b);
                }
            }
        }
        if best.0 <= 1e-12 {
            break;
        }
        let (from, to) = (ids[best.2], ids[best.1]);
        com.iter_mut().filter(|c| **c == from).for_each(|c| *c = to);
    }
    // Relabel 0.. in order of first appearance.
    let mut map = std::collections::HashMap::new();
    for c in com.iter_mut() {
        let l = map.len();
        *c = *map.entry(*c).or_insert(l);
    }
    let mut q = 0.0;
    for i in 0..n {
        for &j in &adj[i] {
            if com[i] == com[j] {
                q += 1.0;
            }
        }
    }
    let k = map.len();
    let mut dt = vec![0.0; k];
    for i in 0..n {
        dt[com[i]] += deg[i];
    }
    q = q / m2 - dt.iter().map(|d| (d / m2).powi(2)).sum::<f64>();
    (com, q)
}

/// A synthetic count matrix with `groups` cell types (each over-expresses its own genes).
pub fn sc_synthetic(cells: usize, genes: usize, groups: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut rng = seed + 7;
    let mut x = Vec::new();
    let mut lab = Vec::new();
    for c in 0..cells {
        let g = c % groups.max(1);
        lab.push(g);
        x.push(
            (0..genes)
                .map(|j| {
                    let mu = if j % groups.max(1) == g && j < genes / 2 { 20.0 } else { 3.0 };
                    (mu * (0.5 + lcg(&mut rng))).round()
                })
                .collect(),
        );
    }
    (x, lab)
}

// ---------------------------------------------------------------- registry adapter

fn ps(i: &Input) -> (f64, f64, f64) {
    (i.p("match", 1.0), i.p("mismatch", -1.0), i.p("gap", -1.0))
}

fn aln_json(a: &Aln) -> Json {
    obj! { "score" => a.score, "a" => a.a.as_str(), "b" => a.b.as_str(), "start_a" => a.start.0, "start_b" => a.start.1 }
}

fn seqs(i: &Input) -> (String, String) {
    let a = if i.text.is_empty() { "GATTACA".to_string() } else { i.text.clone() };
    let b = if i.pat.is_empty() { "GCATGCU".to_string() } else { i.pat.clone() };
    (a, b)
}

fn r_nw(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = seqs(i);
    let (ma, mi, g) = ps(i);
    Ok(aln_json(&nw(&a, &b, ma, mi, g, None, t)))
}
fn r_banded(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = seqs(i);
    let (ma, mi, g) = ps(i);
    Ok(aln_json(&nw(&a, &b, ma, mi, g, Some(i.p("band", 3.0) as usize), t)))
}
fn r_sw(i: &Input, t: &mut Tracer) -> Res {
    let a = if i.text.is_empty() { "TGTTACGG".into() } else { i.text.clone() };
    let b = if i.pat.is_empty() { "GGTTGACTA".into() } else { i.pat.clone() };
    Ok(aln_json(&sw(&a, &b, i.p("match", 3.0), i.p("mismatch", -3.0), i.p("gap", -2.0), t)))
}
fn r_gotoh(i: &Input, t: &mut Tracer) -> Res {
    let (a, b) = seqs(i);
    Ok(aln_json(&gotoh(&a, &b, i.p("match", 1.0), i.p("mismatch", -1.0), i.p("open", 2.0), i.p("extend", 0.5), t)))
}
fn r_kmer(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { random_dna(60, 1) } else { i.text.clone() };
    let k = i.p("k", 3.0) as usize;
    let c = kmer_counts(&s, k);
    let mz = minimizers(&s, k, i.p("w", 4.0) as usize);
    t.op(s.len() as u64);
    t.step("k-mer table", Frame::Table { rows: c.iter().take(30).map(|(a, b)| (a.clone(), b.to_string())).collect(), hi: vec![] });
    t.step("minimizer positions", Frame::Text { text: s.clone(), pat: String::new(), at: 0, hi: mz.clone(), table: vec![] });
    Ok(obj! { "distinct" => c.len(), "top" => Json::Array(c.iter().take(10).map(|(a, b)| Json::Array(vec![a.as_str().into(), (*b).into()])).collect()), "minimizers" => Json::Array(mz.iter().map(|&x| x.into()).collect()) })
}
fn r_fm(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { "abracadabra".into() } else { i.text.clone() };
    let p = if i.pat.is_empty() { "abra".into() } else { i.pat.clone() };
    let fm = Fm::new(&s);
    t.step("BWT of text$ (sorted rotations' last column)", Frame::Text { text: String::from_utf8_lossy(&fm.bwt).into(), pat: String::new(), at: 0, hi: vec![], table: fm.sa.iter().map(|&x| x as i64).collect() });
    let hits = fm.locate(&p, t);
    Ok(obj! { "bwt" => String::from_utf8_lossy(&fm.bwt).into_owned(), "hits" => Json::Array(hits.iter().map(|&x| x.into()).collect()) })
}
fn r_map(i: &Input, t: &mut Tracer) -> Res {
    let r = if i.text.is_empty() { random_dna(400, 3) } else { i.text.clone() };
    let mut read = if i.pat.is_empty() { r.get(150..190).unwrap_or("").to_string() } else { i.pat.clone() };
    if i.pat.is_empty() && read.len() > 20 {
        read.replace_range(20..21, if &read[20..21] == "A" { "C" } else { "A" });
    }
    let fm = Fm::new(&r);
    let m = map_read(&fm, &r, &read, i.p("k", 11.0) as usize, t);
    Ok(match m {
        Some((p, s, a, b)) => obj! { "pos" => p, "score" => s, "read" => a.as_str(), "ref" => b.as_str() },
        None => obj! { "pos" => Json::Null },
    })
}
fn r_dbg(i: &Input, t: &mut Tracer) -> Res {
    let g = if i.text.is_empty() { random_dna(80, 5) } else { i.text.clone() };
    let rl = i.p("read", 20.0) as usize;
    let reads: Vec<String> = (0..g.len().saturating_sub(rl) + 1).step_by(3).map(|s| g[s..(s + rl).min(g.len())].to_string()).chain(std::iter::once(g[g.len().saturating_sub(rl)..].to_string())).collect();
    let c = de_bruijn(&reads, i.p("k", 15.0) as usize, t);
    Ok(obj! { "reads" => reads.len(), "contigs" => Json::Array(c.iter().map(|x| x.as_str().into()).collect()), "recovered" => c.contains(&g) })
}
fn demo_dist(i: &Input) -> (Vec<String>, Vec<Vec<f64>>) {
    if i.mat.r >= 2 {
        return ((0..i.mat.r).map(|k| ((b'a' + (k % 26) as u8) as char).to_string()).collect(), i.mat.rows());
    }
    let d = vec![vec![0.0, 5.0, 9.0, 9.0, 8.0], vec![5.0, 0.0, 10.0, 10.0, 9.0], vec![9.0, 10.0, 0.0, 8.0, 7.0], vec![9.0, 10.0, 8.0, 0.0, 3.0], vec![8.0, 9.0, 7.0, 3.0, 0.0]];
    (["a", "b", "c", "d", "e"].map(String::from).to_vec(), d)
}
fn r_upgma(i: &Input, t: &mut Tracer) -> Res {
    let (n, d) = demo_dist(i);
    Ok(obj! { "newick" => upgma(&n, &d, t).to_newick() })
}
fn r_nj(i: &Input, t: &mut Tracer) -> Res {
    let (n, d) = demo_dist(i);
    Ok(obj! { "newick" => nj(&n, &d, t).to_newick() })
}
fn dice(i: &Input) -> Vec<usize> {
    let s = if i.text.is_empty() { "315116246446644245311321631164152133625144543631656626566666651166453132651245636664631636663162326455236266666625151631222555441666566563564324364131513465146353411126414626253356366163666466232534413661661163252562462255265252266435353336233121625364414432335163243633665562466662632666612355245242" } else { &i.text };
    s.bytes().filter(|b| (b'1'..=b'6').contains(b)).map(|b| (b - b'1') as usize).collect()
}
fn r_viterbi(i: &Input, t: &mut Tracer) -> Res {
    let o = dice(i);
    let (p, lp) = Hmm::casino().viterbi(&o, t);
    Ok(obj! { "path" => p.iter().map(|&s| if s == 0 { 'F' } else { 'L' }).collect::<String>(), "log_prob" => lp })
}
fn r_fb(i: &Input, t: &mut Tracer) -> Res {
    let o = dice(i);
    let (post, ll) = Hmm::casino().posterior(&o, t);
    Ok(obj! { "log_likelihood" => ll, "p_loaded" => Json::Array(post.iter().map(|p| p[1].into()).collect()) })
}
fn r_profile(i: &Input, t: &mut Tracer) -> Res {
    let msa: Vec<String> = if i.words.is_empty() { ["VGA--HAGEY", "V----NVDEV", "VEA--DVAGH", "VKG------D", "VYS--TYETS", "FNA--NIPKH", "IAGADNGAGY"].map(String::from).to_vec() } else { i.words.clone() };
    let p = Profile::from_msa(&msa);
    let q = if i.text.is_empty() { "VGAHAGEY" } else { &i.text };
    Ok(obj! { "match_states" => p.em.len(), "score" => p.viterbi(q, t) })
}
fn r_gibbs(i: &Input, t: &mut Tracer) -> Res {
    let (s, w) = if i.words.is_empty() { (planted(8, 40, "ACGTTGCA", 11), 8) } else { (i.words.clone(), i.p("w", 6.0) as usize) };
    let (pos, cons, ic) = gibbs(&s, w, i.p("iters", 200.0) as usize, i.p("restarts", 8.0) as usize, i.seed, t);
    Ok(obj! { "consensus" => cons, "bits" => ic, "starts" => Json::Array(pos.iter().map(|&x| x.into()).collect()) })
}
/// Random DNA sequences with `motif` planted at a random position in each.
pub fn planted(n: usize, len: usize, motif: &str, seed: u64) -> Vec<String> {
    let mut r = seed;
    (0..n)
        .map(|k| {
            let mut s = random_dna(len, seed * 100 + k as u64);
            let p = (lcg(&mut r) * (len - motif.len()) as f64) as usize;
            s.replace_range(p..p + motif.len(), motif);
            s
        })
        .collect()
}
fn r_nussinov(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { "GGGAAAUCC" } else { &i.text };
    let (n, db) = nussinov(s, i.p("min_loop", 3.0) as usize, t);
    Ok(obj! { "pairs" => n, "structure" => db })
}
fn r_zuker(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { "GGGGAAAACCCC" } else { &i.text };
    let (e, db) = zuker(s, t);
    Ok(obj! { "mfe" => e, "structure" => db })
}
fn r_kabsch(i: &Input, t: &mut Tracer) -> Res {
    let p: Vec<[f64; 3]> = (0..10).map(|k| { let a = k as f64 * 1.745; [2.3 * a.cos(), 2.3 * a.sin(), 1.5 * k as f64] }).collect();
    let ang = i.p("angle", 40.0).to_radians();
    let q: Vec<[f64; 3]> = p.iter().map(|a| [ang.cos() * a[0] - ang.sin() * a[2] + 3.0, a[1] - 1.0, ang.sin() * a[0] + ang.cos() * a[2] + 0.5]).collect();
    let (_, _, r) = kabsch(&p, &q, t);
    Ok(obj! { "rmsd" => r, "rmsd_before" => rmsd(&p, &q) })
}
fn r_sc(i: &Input, t: &mut Tracer) -> Res {
    let (x, lab) = sc_synthetic(60, 40, i.p("groups", 3.0) as usize, i.seed);
    let xn = sc_normalise(&x, 1e4);
    let hv = sc_hvg(&xn, 20);
    let xs: Vec<Vec<f64>> = xn.iter().map(|r| hv.iter().map(|&j| r[j]).collect()).collect();
    let (pc, var) = sc_pca(&xs, 5, i.seed);
    t.step("PCA (PC1 × PC2), coloured by true type", Frame::Points { pts: pc.iter().map(|r| [r[0], r.get(1).copied().unwrap_or(0.0)]).collect(), path: vec![], segs: vec![], hi: vec![], label: lab.iter().map(|&l| l as f64).collect() });
    let g = knn_graph(&pc, 15);
    let (com, q) = louvain_lite(&g, t);
    Ok(obj! { "hvg" => hv.len(), "variance" => Json::Array(var.iter().map(|&v| v.into()).collect()), "communities" => com.iter().max().map(|m| m + 1).unwrap_or(0), "modularity" => q, "ari" => ari(&com, &lab) })
}

/// Adjusted Rand index of two labelings.
pub fn ari(a: &[usize], b: &[usize]) -> f64 {
    let n = a.len().min(b.len());
    let ka = a.iter().max().map(|m| m + 1).unwrap_or(0);
    let kb = b.iter().max().map(|m| m + 1).unwrap_or(0);
    let mut t = vec![vec![0.0; kb]; ka];
    for i in 0..n {
        t[a[i]][b[i]] += 1.0;
    }
    let c2 = |x: f64| x * (x - 1.0) / 2.0;
    let sij: f64 = t.iter().flatten().map(|&x| c2(x)).sum();
    let sa: f64 = t.iter().map(|r| c2(r.iter().sum())).sum();
    let sb: f64 = (0..kb).map(|j| c2(t.iter().map(|r| r[j]).sum())).sum();
    let e = sa * sb / c2(n as f64);
    let mx = 0.5 * (sa + sb);
    if (mx - e).abs() < 1e-12 {
        1.0
    } else {
        (sij - e) / (mx - e)
    }
}

const F: &str = "bioinformatics";

/// Registry entries for every algorithm in this module.
pub fn entries() -> Vec<Entry> {
    use Kind::*;
    use Shape::{Matrix as SM, Params as SP, Text as ST};
    let mut v = vec![
        e("bio.needleman_wunsch", "Needleman–Wunsch", F, "global pairwise alignment", Matrix, ST, "O(nm)", "O(nm)", r_nw)
            .param("match", 1.0, -5.0, 10.0, "match score").param("mismatch", -1.0, -10.0, 5.0, "mismatch score").param("gap", -1.0, -10.0, 0.0, "gap score")
            .about("Lines up two whole sequences to score them as well as possible. | Fill a table where each cell is the best score of aligning two prefixes, then trace back the path. | Optimal under a linear gap model.")
            .refs("Needleman & Wunsch 1970, J Mol Biol 48:443").related("bio.smith_waterman,bio.gotoh,bio.banded").eq("H_{i,j}=\\max(H_{i-1,j-1}+s(a_i,b_j),H_{i-1,j}+g,H_{i,j-1}+g)"),
        e("bio.smith_waterman", "Smith–Waterman", F, "local pairwise alignment", Matrix, ST, "O(nm)", "O(nm)", r_sw)
            .param("match", 3.0, -5.0, 10.0, "match").param("mismatch", -3.0, -10.0, 5.0, "mismatch").param("gap", -2.0, -10.0, 0.0, "gap")
            .about("Finds the best-matching stretch shared by two sequences. | Like Needleman–Wunsch but cells never drop below zero; trace back from the best cell. |")
            .refs("Smith & Waterman 1981, J Mol Biol 147:195").eq("H_{i,j}=\\max(0,H_{i-1,j-1}+s,H_{i-1,j}+g,H_{i,j-1}+g)"),
        e("bio.gotoh", "Gotoh affine-gap alignment", F, "global pairwise alignment", Matrix, ST, "O(nm)", "O(nm)", r_gotoh)
            .param("open", 2.0, 0.0, 20.0, "gap open cost").param("extend", 0.5, 0.0, 10.0, "gap extend cost")
            .about("Alignment where opening a gap costs more than extending it. | Three tables: ends in a match, a gap in one, or a gap in the other. |").refs("Gotoh 1982, J Mol Biol 162:705"),
        e("bio.banded", "Banded global alignment", F, "global pairwise alignment", Matrix, ST, "O(n·w)", "O(nm) here", r_banded)
            .param("band", 3.0, 0.0, 100.0, "half-width of the diagonal band")
            .about("Needleman–Wunsch restricted to cells near the diagonal. | Only |i−j| ≤ w is filled; exact when the optimal path stays inside the band. | This implementation stores the full table for the view."),
        e("bio.kmer", "k-mer counting and minimizers", F, "sequence sketching", Text, ST, "O(n)", "O(n)", r_kmer)
            .param("k", 3.0, 1.0, 32.0, "k").param("w", 4.0, 1.0, 64.0, "minimizer window (k-mers)")
            .about("Counts every substring of length k and picks window minimizers. | Slide a window; keep the k-mer with the smallest hash in each window of w. |").refs("Roberts et al. 2004, Bioinformatics 20:3363"),
        e("bio.fm_index", "BWT / FM-index exact match", F, "exact string matching", Text, ST, "O(m) per query", "O(n·σ)", r_fm)
            .about("Finds every occurrence of a pattern using a compressed index of the text. | Backward search narrows a range of sorted suffixes one character at a time using the BWT's rank table. | Suffix array built by direct sort (O(n² log n)), fine for demo sizes.")
            .refs("Ferragina & Manzini 2000, FOCS"),
        e("bio.seed_extend", "Seed-and-extend read mapping", F, "read mapping", Text, ST, "O(m + hits·w²)", "O(n·σ)", r_map)
            .param("k", 11.0, 4.0, 32.0, "seed length")
            .about("Places a short read on a reference genome. | Exact seeds from the FM-index vote for diagonals; the best are extended with Smith–Waterman. | A BWA/Bowtie-style sketch, not their heuristics."),
        e("bio.de_bruijn", "de Bruijn assembly (toy)", F, "genome assembly", Graph, ST, "O(N)", "O(N)", r_dbg)
            .param("k", 15.0, 3.0, 64.0, "k").param("read", 20.0, 5.0, 200.0, "read length")
            .about("Rebuilds a genome from overlapping reads. | k-mers become edges between (k−1)-mers; an Eulerian path spells the contig. | No error correction or bubble popping.").refs("Pevzner, Tang & Waterman 2001, PNAS 98:9748"),
        e("bio.upgma", "UPGMA", F, "phylogenetic tree", Tree, SM, "O(n³)", "O(n²)", r_upgma).about("Builds a rooted tree by repeatedly joining the closest clusters. | Distances to a merged cluster are size-weighted averages. | Assumes a molecular clock.").refs("Sokal & Michener 1958"),
        e("bio.neighbor_joining", "Neighbour joining", F, "phylogenetic tree", Tree, SM, "O(n³)", "O(n²)", r_nj).about("Builds an unrooted tree from distances without assuming a clock. | Join the pair minimising the Q criterion; compute branch lengths; repeat. |").refs("Saitou & Nei 1987, Mol Biol Evol 4:406"),
        e("bio.viterbi", "HMM Viterbi", F, "hidden Markov models", Matrix, ST, "O(T·S²)", "O(T·S)", r_viterbi).about("Finds the most likely hidden states (fair or loaded die). | Dynamic programming over time with back-pointers, in log space. |").refs("Durbin et al. 1998, Biological Sequence Analysis §3.2"),
        e("bio.forward_backward", "HMM forward–backward", F, "hidden Markov models", Series, ST, "O(T·S²)", "O(T·S)", r_fb).about("Probability that each roll came from the loaded die. | Scaled forward and backward passes; posterior = α·β. |"),
        e("bio.profile_hmm", "Profile HMM Viterbi", F, "hidden Markov models", Matrix, ST, "O(L·n)", "O(L·n)", r_profile).about("Scores a sequence against a family profile built from an alignment. | Match/insert/delete states per column; Viterbi log-odds. | Transitions fixed, emissions counted with pseudocounts.").refs("Krogh et al. 1994; Durbin et al. ch. 5"),
        e("bio.gibbs_motif", "Gibbs motif sampler", F, "motif finding", Table, ST, "O(iters·L·w)", "O(N·w)", r_gibbs).param("iters", 200.0, 10.0, 5000.0, "iterations").param("restarts", 8.0, 1.0, 50.0, "restarts").param("w", 6.0, 3.0, 20.0, "motif width")
            .about("Finds a short pattern hidden in each of several sequences. | Leave one sequence out, build a profile from the rest, resample its motif position. | MEME-lite: stochastic, restarts pick the most informative result.").refs("Lawrence et al. 1993, Science 262:208"),
        e("bio.nussinov", "Nussinov folding", F, "RNA secondary structure", Matrix, ST, "O(n³)", "O(n²)", r_nussinov).param("min_loop", 3.0, 0.0, 10.0, "minimum hairpin loop")
            .about("Folds an RNA to form as many base pairs as possible. | Interval DP: unpaired ends, a pair, or a split. |").refs("Nussinov & Jacobson 1980, PNAS 77:6309"),
        e("bio.zuker", "Zuker MFE (simplified)", F, "RNA secondary structure", Matrix, ST, "O(n³)", "O(n²)", r_zuker)
            .about("Folds an RNA to its lowest free energy. | Loop-based energy DP (stacks, hairpins, bulges/interior loops, multiloops). | Simplified energies, not Turner 2004: values are approximate.").refs("Zuker & Stiegler 1981, NAR 9:133"),
        e("bio.kabsch", "Kabsch superposition + RMSD", F, "structure alignment", Points, SP, "O(n)", "O(1)", r_kabsch).param("angle", 40.0, 0.0, 180.0, "test rotation (degrees)")
            .about("Rotates one structure onto another and reports the remaining distance (RMSD). | Optimal rotation from the cross-covariance matrix, via Horn's quaternion eigenproblem. |").refs("Kabsch 1976, Acta Cryst A32:922; Horn 1987, JOSA A 4:629"),
        e("bio.single_cell", "Single-cell basics", F, "single-cell clustering", Points, SP, "O(c²·g)", "O(c·g)", r_sc).param("groups", 3.0, 2.0, 8.0, "cell types in the synthetic data")
            .about("Normalise counts, pick variable genes, PCA, neighbour graph, communities. | log1p(CP10k) → dispersion HVG → power-iteration PCA → kNN → Louvain local moving. | Louvain-lite: local moving plus one greedy merge pass, no full multi-level aggregation; UMAP via manifold::umap."),
    ];
    v.extend(crate::bio2::entries());
    v.extend(crate::bio3::entries());
    v.extend(crate::bio4::entries());
    v
}

/// Add the bioinformatics entries to a loaded registry (replacing same ids).
pub fn register(reg: &mut Registry) {
    for x in entries() {
        reg.entries.retain(|y| y.id != x.id);
        reg.entries.push(x);
    }
}

/// UMAP of single-cell PCA scores through the shared manifold code.
pub fn sc_umap(pcs: &[Vec<f64>], seed: u64) -> Vec<[f32; 2]> {
    let d = pcs.first().map(Vec::len).unwrap_or(0);
    let flat: Vec<f32> = pcs.iter().flatten().map(|&x| x as f32).collect();
    let o = crate::manifold::UmapOptions { seed, dims: 2, ..Default::default() };
    let y = crate::manifold::umap(&flat, pcs.len(), d, o, &mut |_, _| true);
    y.chunks(2).map(|c| [c[0], c.get(1).copied().unwrap_or(0.0)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q() -> Tracer {
        Tracer::new(50)
    }

    #[test]
    fn alignments_match_references() {
        // Wikipedia NW example (match 1, mismatch -1, gap -1): score 0.
        let a = nw("GATTACA", "GCATGCU", 1.0, -1.0, -1.0, None, &mut q());
        assert_eq!(a.score, 0.0);
        assert_eq!(a.a.replace('-', ""), "GATTACA");
        // Wikipedia SW example (3, -3, -2): score 13, GTT-AC / GTTGAC.
        let s = sw("TGTTACGG", "GGTTGACTA", 3.0, -3.0, -2.0, &mut q());
        assert_eq!(s.score, 13.0);
        assert_eq!((s.a.as_str(), s.b.as_str()), ("GTT-AC", "GTTGAC"));
        // Gotoh with open 0 equals linear NW; the alignment it returns scores what it claims.
        for (x, y) in [("ACGTTGCA", "ACTGA"), ("GATTACA", "GCATGCU"), ("AAAA", "AA")] {
            let g = gotoh(x, y, 1.0, -1.0, 0.0, 1.0, &mut q());
            assert_eq!(g.score, nw(x, y, 1.0, -1.0, -1.0, None, &mut q()).score);
            let h = gotoh(x, y, 2.0, -1.0, 3.0, 0.5, &mut q());
            assert!((affine_score(&h.a, &h.b, 2.0, -1.0, 3.0, 0.5) - h.score).abs() < 1e-9, "{x} {y} {h:?}");
        }
        // Affine prefers one long gap: ACGT--AAGT style.
        let h = gotoh("ACGTTTTAAGT", "ACGTAAGT", 1.0, -1.0, 3.0, 0.1, &mut q());
        assert_eq!(h.b.matches('-').count(), 3, "{h:?}");
        assert_eq!(h.b.trim_matches(|c| c != '-').len(), 3, "one contiguous gap: {}", h.b);
        // Banded equals full when the band is wide enough.
        let r1 = random_dna(40, 1);
        let r2 = random_dna(37, 2);
        assert_eq!(nw(&r1, &r2, 1.0, -1.0, -1.0, Some(40), &mut q()).score, nw(&r1, &r2, 1.0, -1.0, -1.0, None, &mut q()).score);
        assert!(nw(&r1, &r2, 1.0, -1.0, -1.0, Some(3), &mut q()).score <= nw(&r1, &r2, 1.0, -1.0, -1.0, None, &mut q()).score);
    }

    #[test]
    fn kmers_fm_mapping() {
        let c = kmer_counts("ACGACGA", 3);
        assert_eq!(c[0], ("ACG".into(), 2));
        let m = minimizers(&random_dna(100, 4), 5, 4);
        assert!(m.windows(2).all(|w| w[1] > w[0] && w[1] - w[0] <= 4));
        let fm = Fm::new("abracadabra");
        assert_eq!(String::from_utf8_lossy(&fm.bwt), "ard$rcaaaabb");
        assert_eq!(fm.locate("abra", &mut q()), vec![0, 7]);
        assert_eq!(fm.locate("zz", &mut q()), Vec::<usize>::new());
        let g = random_dna(500, 9);
        let fm = Fm::new(&g);
        for p in [&g[10..15], &g[200..206], "ACGTA"] {
            let naive: Vec<usize> = (0..=g.len() - p.len()).filter(|&i| &g[i..i + p.len()] == p).collect();
            assert_eq!(fm.locate(p, &mut q()), naive);
        }
        let mut read = g[300..350].to_string();
        read.replace_range(25..26, if &read[25..26] == "A" { "C" } else { "A" });
        let (pos, _, _, _) = map_read(&fm, &g, &read, 11, &mut q()).unwrap();
        assert_eq!(pos, 300);
    }

    #[test]
    fn assembly_recovers_genome() {
        let g = random_dna(120, 21);
        let reads: Vec<String> = (0..=100).step_by(4).map(|s| g[s..s + 20].to_string()).chain(std::iter::once(g[100..].to_string())).collect();
        let c = de_bruijn(&reads, 15, &mut q());
        assert_eq!(c, vec![g]);
    }

    #[test]
    fn trees_match_textbook() {
        // Wikipedia NJ example: a 2, b 3, c 4, d 2, e 1.
        let (n, d) = demo_dist(&Input::default());
        let t = nj(&n, &d, &mut q());
        for (l, v) in [("a", 2.0), ("b", 3.0), ("c", 4.0), ("d", 2.0), ("e", 1.0)] {
            assert!((leaf_len(&t, l).unwrap() - v).abs() < 1e-9, "{l}: {}", t.to_newick());
        }
        // Wikipedia UPGMA example (5S rRNA): a,b at 8.5; c,d at 14; root 16.5.
        let d = vec![vec![0.0, 17.0, 21.0, 31.0, 23.0], vec![17.0, 0.0, 30.0, 34.0, 21.0], vec![21.0, 30.0, 0.0, 28.0, 39.0], vec![31.0, 34.0, 28.0, 0.0, 43.0], vec![23.0, 21.0, 39.0, 43.0, 0.0]];
        let u = upgma(&n, &d, &mut q());
        assert_eq!(leaf_len(&u, "a"), Some(8.5));
        assert_eq!(leaf_len(&u, "c"), Some(14.0));
        assert_eq!(leaf_len(&u, "e"), Some(11.0));
        let dep = u.depths();
        assert!(dep.iter().zip(&u.nodes).filter(|(_, x)| !x.0.is_empty()).all(|(d, _)| (d - 16.5).abs() < 1e-9));
    }

    #[test]
    fn hmm_matches_brute_force() {
        let h = Hmm::casino();
        let o = [5, 5, 0, 5, 2, 5];
        let mut best = (NEG, vec![]);
        let mut total = 0.0;
        for m in 0..(1 << o.len()) {
            let p: Vec<usize> = (0..o.len()).map(|i| (m >> i) & 1).collect();
            let mut pr = h.pi[p[0]] * h.b[p[0]][o[0]];
            for i in 1..o.len() {
                pr *= h.a[p[i - 1]][p[i]] * h.b[p[i]][o[i]];
            }
            total += pr;
            if pr.ln() > best.0 {
                best = (pr.ln(), p);
            }
        }
        let (vp, lp) = h.viterbi(&o, &mut q());
        assert_eq!(vp, best.1);
        assert!((lp - best.0).abs() < 1e-9);
        let (post, ll) = h.posterior(&o, &mut q());
        assert!((ll - total.ln()).abs() < 1e-9);
        assert!(post.iter().all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-9));
        let msa: Vec<String> = ["VGA--HAGEY", "V----NVDEV", "VEA--DVAGH", "VKG------D", "VYS--TYETS", "FNA--NIPKH", "IAGADNGAGY"].map(String::from).to_vec();
        let p = Profile::from_msa(&msa);
        assert_eq!(p.em.len(), 8);
        assert!(p.viterbi("VGAHAGEY", &mut q()) > p.viterbi("WWWWWWWW", &mut q()));
    }

    #[test]
    fn motif_and_folding() {
        let s = planted(8, 40, "ACGTTGCA", 11);
        let (_, cons, bits) = gibbs(&s, 8, 300, 10, 1, &mut q());
        assert_eq!(cons, "ACGTTGCA", "bits {bits}");
        assert_eq!(nussinov("GGGAAAUCC", 3, &mut q()).0, 3);
        let (n, db) = nussinov("GGGGAAAACCCC", 3, &mut q());
        assert_eq!((n, db.as_str()), (4, "((((....))))"));
        let (e, db) = zuker("GGGGAAAACCCC", &mut q());
        assert_eq!(db, "((((....))))");
        assert!(e < -3.0, "{e}");
        assert_eq!(zuker("AAAAAAAAAA", &mut q()), (0.0, "..........".into()));
    }

    #[test]
    fn kabsch_recovers_rotation() {
        let mut t = q();
        let j = r_kabsch(&Input::default(), &mut t).unwrap();
        assert!(j.get("rmsd").and_then(Json::as_f64).unwrap() < 1e-6);
        assert!(j.get("rmsd_before").and_then(Json::as_f64).unwrap() > 1.0);
        // Unequal-length slices must compute centroids over the common prefix `..min(p.len(), q.len())` only.
        let p = vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [100.0, 100.0, 100.0], [200.0, 200.0, 200.0]];
        let q_pts = vec![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let (_, _, r) = kabsch(&p, &q_pts, &mut q());
        assert!(r < 1e-9, "unequal-length kabsch rmsd={r}");
        // Repetitive string suffix sort + checkpointed occurrence table (> 64 bytes).
        let rep = format!("{}GCTA{}GCTA", "A".repeat(200), "A".repeat(200));
        let fm = Fm::new(&rep);
        assert_eq!(fm.locate("GCTA", &mut q()), vec![200, 404]);
        assert!(fm.occ[0].len() <= rep.len() / OCC_STEP + 2);
    }

    #[test]
    fn single_cell_finds_types() {
        let mut t = q();
        let j = r_sc(&Input::default(), &mut t).unwrap();
        assert_eq!(j.get("communities").and_then(Json::as_i64), Some(3), "{j:?}");
        assert!(j.get("ari").and_then(Json::as_f64).unwrap() > 0.99);
        assert_eq!(ari(&[0, 0, 1, 1], &[1, 1, 0, 0]), 1.0);
    }

    #[test]
    fn banded_and_gibbs_survive_odd_inputs() {
        for (a, b, w) in [("", "", 0), ("A", "", 0), ("", "ACGT", 1), ("ACGTACGTAC", "AC", 1), ("AC", "ACGTACGTAC", 0), ("ACGT", "ACGA", 100)] {
            let r = nw(a, b, 1.0, -1.0, -1.0, Some(w), &mut q());
            assert_eq!((r.a.replace('-', ""), r.b.replace('-', "")), (a.to_string(), b.to_string()));
            let full = nw(a, b, 1.0, -1.0, -1.0, None, &mut q());
            if w >= a.len().max(b.len()) {
                assert_eq!(r.score, full.score);
            }
        }
        let odd: Vec<Vec<String>> = vec![vec![], vec!["".into()], vec!["AC".into(), "ACGTACGT".into()], vec!["NNNN".into(), "acgt".into(), "".into()]];
        for s in &odd {
            for w in [0, 1, 6, 30] {
                let (pos, cons, _) = gibbs(s, w, 20, 2, 1, &mut q());
                assert_eq!(pos.len(), s.len());
                assert!(cons.len() <= w);
            }
        }
    }

    #[test]
    fn every_entry_runs() {
        for x in entries() {
            let r = crate::algo::run(&x, &Input::default(), 100);
            let _ = r;
        }
        let mut reg = Registry { entries: vec![], errors: vec![] };
        register(&mut reg);
        assert_eq!(reg.entries.len(), 33);
    }
}
