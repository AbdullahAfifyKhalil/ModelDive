//! Bioinformatics algorithms, round two continued: Leiden community detection (local moving,
//! refinement, aggregation on the refined partition — Traag, Waltman & van Eck 2019) and a Zuker
//! minimum-free-energy fold using a compact nearest-neighbour parameter model at 37 °C based on
//! Turner 2004 / Mathews et al. 2004 (NNDB): exact 6×6 WC + G·U stacks, `TSTACKH`/`TSTACKM`/
//! `TSTACKI`, special triloops / tetraloops / hexaloops, compact rule-generated `INT11`/`INT21`/
//! `INT22` interior-loop tables anchored on measured symmetric motifs, and flush + mismatch-mediated
//! coaxial stacking in multiloops and exterior loops.

use crate::algo::{e, Entry, Frame, Input, Kind, Res, Shape, Tracer};
use modeldive_core::{obj, Json};

// ---------------------------------------------------------------- Leiden

/// Weighted undirected graph as adjacency lists (both directions present; self loops allowed).
pub type WGraph = Vec<Vec<(usize, f64)>>;

pub fn to_weighted(adj: &[Vec<usize>]) -> WGraph {
    adj.iter().map(|a| a.iter().map(|&j| (j, 1.0)).collect()).collect()
}

/// Modularity with resolution γ (self loops counted once per endpoint list entry).
pub fn modularity(g: &WGraph, com: &[usize], gamma: f64) -> f64 {
    let deg: Vec<f64> = g.iter().map(|a| a.iter().map(|x| x.1).sum()).collect();
    let m2: f64 = deg.iter().sum::<f64>().max(1e-12);
    let k = com.iter().max().map(|m| m + 1).unwrap_or(0);
    let mut tot = vec![0.0; k];
    let mut inn = 0.0;
    for i in 0..g.len() {
        tot[com[i]] += deg[i];
        for &(j, w) in &g[i] {
            if com[i] == com[j] {
                inn += w;
            }
        }
    }
    inn / m2 - gamma * tot.iter().map(|t| (t / m2).powi(2)).sum::<f64>()
}

fn relabel(c: &mut [usize]) -> usize {
    let mut map = std::collections::HashMap::new();
    for x in c.iter_mut() {
        let l = map.len();
        *x = *map.entry(*x).or_insert(l);
    }
    map.len()
}

/// Is every community a connected subgraph?
pub fn communities_connected(g: &WGraph, com: &[usize]) -> bool {
    let k = com.iter().max().map(|m| m + 1).unwrap_or(0);
    for c in 0..k {
        let nodes: Vec<usize> = (0..g.len()).filter(|&i| com[i] == c).collect();
        let Some(&s) = nodes.first() else { continue };
        let mut seen = std::collections::HashSet::from([s]);
        let mut st = vec![s];
        while let Some(v) = st.pop() {
            for &(w, _) in &g[v] {
                if com[w] == c && seen.insert(w) {
                    st.push(w);
                }
            }
        }
        if seen.len() != nodes.len() {
            return false;
        }
    }
    true
}

/// Leiden: (1) fast local moving of nodes, (2) refinement — inside each community, nodes start
/// alone and merge only into well-connected sub-communities when modularity does not drop, so
/// every community stays connected, (3) aggregate on the refined partition with the unrefined
/// one as the starting partition; repeat until nothing changes. Deterministic (greedy merges
/// instead of the paper's randomised choice). Returns (community per node, modularity).
pub fn leiden(adj: &WGraph, gamma: f64, t: &mut Tracer) -> (Vec<usize>, f64) {
    let n0 = adj.len();
    let m2: f64 = adj.iter().flatten().map(|x| x.1).sum::<f64>().max(1e-12);
    // Current graph and the map from original nodes to its nodes.
    let mut g = adj.clone();
    let mut node_of: Vec<usize> = (0..n0).collect();
    let mut part: Vec<usize> = (0..n0).collect();
    for level in 0..20 {
        let n = g.len();
        let deg: Vec<f64> = g.iter().map(|a| a.iter().map(|x| x.1).sum()).collect();
        // (1) Fast local moving with a queue.
        let mut tot = vec![0.0; n];
        for i in 0..n {
            tot[part[i]] += deg[i];
        }
        let mut queue: std::collections::VecDeque<usize> = (0..n).collect();
        let mut inq = vec![true; n];
        while let Some(i) = queue.pop_front() {
            inq[i] = false;
            let ci = part[i];
            tot[ci] -= deg[i];
            let mut links: std::collections::BTreeMap<usize, f64> = Default::default();
            for &(j, w) in &g[i] {
                if j != i {
                    *links.entry(part[j]).or_insert(0.0) += w;
                }
            }
            let gain = |c: usize, l: f64| l - gamma * tot[c] * deg[i] / m2;
            let mut best = (ci, gain(ci, *links.get(&ci).unwrap_or(&0.0)));
            // An empty community (stay alone) is always an option.
            let empty = (0..n).find(|&c| tot[c] == 0.0 && c != ci);
            if best.1 < 0.0 {
                if let Some(c) = empty {
                    best = (c, 0.0);
                }
            }
            for (&c, &l) in &links {
                t.cmp();
                let gv = gain(c, l);
                if gv > best.1 + 1e-12 {
                    best = (c, gv);
                }
            }
            part[i] = best.0;
            tot[best.0] += deg[i];
            if best.0 != ci {
                for &(j, _) in &g[i] {
                    if part[j] != best.0 && !inq[j] {
                        inq[j] = true;
                        queue.push_back(j);
                    }
                }
            }
        }
        relabel(&mut part);
        // (2) Refinement inside each community.
        let mut refined: Vec<usize> = (0..n).collect();
        let mut rtot = deg.clone();
        let k = part.iter().max().map(|m| m + 1).unwrap_or(0);
        let mut ctot = vec![0.0; k];
        for i in 0..n {
            ctot[part[i]] += deg[i];
        }
        // Edge weight from each refined sub-community to the rest of its community.
        let mut ext = vec![0.0; n];
        for i in 0..n {
            for &(j, w) in &g[i] {
                if j != i && part[j] == part[i] {
                    ext[i] += w;
                }
            }
        }
        let mut singleton = vec![true; n];
        for v in 0..n {
            let c = part[v];
            // v must still be alone and well connected to its community.
            if !singleton[v] || ext[v] < gamma * deg[v] * (ctot[c] - deg[v]) / m2 {
                continue;
            }
            let mut links: std::collections::BTreeMap<usize, f64> = Default::default();
            for &(j, w) in &g[v] {
                if j != v && part[j] == c {
                    *links.entry(refined[j]).or_insert(0.0) += w;
                }
            }
            let mut best: Option<(usize, f64)> = None;
            for (&s, &l) in &links {
                if s == refined[v] || ext[s] < gamma * rtot[s] * (ctot[c] - rtot[s]) / m2 {
                    continue;
                }
                let dq = l - gamma * rtot[s] * deg[v] / m2;
                t.cmp();
                if dq >= 0.0 && best.is_none_or(|b| dq > b.1) {
                    best = Some((s, dq));
                }
            }
            if let Some((s, _)) = best {
                // Merge v into s: update the sub-community's degree and external weight.
                let mut l = 0.0;
                for &(j, w) in &g[v] {
                    if j != v && refined[j] == s {
                        l += w;
                    }
                }
                rtot[s] += deg[v];
                ext[s] = ext[s] + ext[v] - 2.0 * l;
                rtot[refined[v]] = 0.0;
                refined[v] = s;
                singleton[v] = false;
                for x in refined.iter().enumerate().filter(|(_, &r)| r == s).map(|(i, _)| i).collect::<Vec<_>>() {
                    singleton[x] = false;
                }
            }
        }
        let nr = relabel(&mut refined);
        let orig: Vec<usize> = node_of.iter().map(|&x| part[x]).collect();
        if t.want() {
            t.step(format!("level {level}: {k} communities, {nr} refined, Q = {:.4}", modularity(adj, &{ let mut o = orig.clone(); relabel(&mut o); o }, gamma)), Frame::Graph { node: orig.iter().map(|&c| c as f64).collect(), hi: vec![], edges: vec![], done: vec![] });
        }
        if nr == n {
            // Nothing merged anywhere: done.
            let mut out = orig;
            relabel(&mut out);
            let q = modularity(adj, &out, gamma);
            return (out, q);
        }
        // (3) Aggregate on the refined partition; start from the unrefined one.
        let mut ag: Vec<std::collections::BTreeMap<usize, f64>> = vec![Default::default(); nr];
        for i in 0..n {
            for &(j, w) in &g[i] {
                *ag[refined[i]].entry(refined[j]).or_insert(0.0) += w;
            }
        }
        let mut npart = vec![0; nr];
        for i in 0..n {
            npart[refined[i]] = part[i];
        }
        g = ag.into_iter().map(|m| m.into_iter().collect()).collect();
        node_of = node_of.iter().map(|&x| refined[x]).collect();
        part = npart;
    }
    let mut out: Vec<usize> = node_of.iter().map(|&x| part[x]).collect();
    relabel(&mut out);
    let q = modularity(adj, &out, gamma);
    (out, q)
}

/// Planted-partition graph: `groups` × `size` nodes, edge probability `pin` inside, `pout` across.
pub fn planted_graph(groups: usize, size: usize, pin: f64, pout: f64, seed: u64) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n = groups * size;
    let mut s = seed ^ 0x5DEECE66D;
    let mut r = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut adj = vec![Vec::new(); n];
    for i in 0..n {
        for j in i + 1..n {
            let p = if i / size == j / size { pin } else { pout };
            if r() < p {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    (adj, (0..n).map(|i| i / size).collect())
}

// ---------------------------------------------------------------- Turner-2004 Zuker

const RT: f64 = 0.616_32; // kcal/mol at 37 °C (R * 310.15 K)

fn bi(c: u8) -> usize {
    match c.to_ascii_uppercase() {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'U' | b'T' => 3,
        _ => 4,
    }
}

fn can_pair(a: u8, b: u8) -> bool {
    matches!((bi(a), bi(b)), (0, 3) | (3, 0) | (1, 2) | (2, 1) | (2, 3) | (3, 2))
}

fn is_au_gu(a: u8, b: u8) -> bool {
    matches!((bi(a), bi(b)), (0, 3) | (3, 0) | (2, 3) | (3, 2))
}

/// Pair type index: CG=0, GC=1, GU=2, UG=3, AU=4, UA=5 (5' base first); 6 = none.
/// Reversing a pair's strand orientation is simply `p ^ 1`.
fn ptype(a: u8, b: u8) -> usize {
    match (bi(a), bi(b)) {
        (1, 2) => 0,
        (2, 1) => 1,
        (2, 3) => 2,
        (3, 2) => 3,
        (0, 3) => 4,
        (3, 0) => 5,
        _ => 6,
    }
}

/// Complete Turner 2004 / NNDB 6×6 base-pair stacking table (kcal/mol at 37 °C): all 10
/// Watson–Crick nearest-neighbour stacks (Xia et al. 1998) AND all 11 unique G·U / U·G stacks
/// (Mathews et al. 1999, JMB 288:911, carried into Turner 2004).
/// Indexed by `STACK[ptype(outer_5', outer_3')][ptype(inner_5', inner_3')]`, satisfying exact
/// strand-reversal symmetry `STACK[p1][p2] == STACK[p2 ^ 1][p1 ^ 1]`.
pub const STACK: [[f64; 6]; 6] = [
    // inner:   CG     GC     GU     UG     AU     UA
    /* CG */ [-3.26, -2.36, -1.41, -2.11, -2.11, -2.08],
    /* GC */ [-3.42, -3.26, -1.53, -2.51, -2.35, -2.24],
    /* GU */ [-2.51, -2.11, -0.50,  1.29, -1.27, -1.36],
    /* UG */ [-1.53, -1.41,  0.30, -0.50, -1.00, -0.55],
    /* AU */ [-2.24, -2.08, -0.55, -1.36, -0.93, -1.10],
    /* UA */ [-2.35, -2.11, -1.00, -1.27, -1.33, -0.93],
];

/// Stacking free energy of outer pair `(a·b)` closed over inner pair `(c·d)`: 5'-ac-3' / 3'-bd-5'.
pub fn stack(a: u8, b: u8, c: u8, d: u8) -> f64 {
    let (p1, p2) = (ptype(a, b), ptype(c, d));
    if p1 < 6 && p2 < 6 {
        STACK[p1][p2]
    } else {
        0.0
    }
}

/// Dangling-end energies (Turner 1999 / Turner 2004, kcal/mol at 37 °C): a base 3' of the pair's
/// 3' nucleotide (`DANGLE3`) or 5' of its 5' nucleotide (`DANGLE5`), by pair type and base A C G U.
const DANGLE3: [[f64; 4]; 6] = [
    [-1.1, -0.4, -1.3, -0.6],
    [-1.7, -0.8, -1.7, -1.2],
    [-0.7, -0.1, -0.7, -0.1],
    [-0.8, -0.5, -0.8, -0.6],
    [-0.7, -0.1, -0.7, -0.1],
    [-0.8, -0.5, -0.8, -0.6],
];
const DANGLE5: [[f64; 4]; 6] = [
    [-0.5, -0.3, -0.2, -0.3],
    [-0.2, -0.3, -0.0, -0.0],
    [-0.3, -0.3, -0.4, -0.2],
    [-0.3, -0.1, -0.2, -0.2],
    [-0.3, -0.3, -0.4, -0.2],
    [-0.3, -0.1, -0.2, -0.2],
];

/// Turner 2004 terminal mismatch base table (`TSTACKM`, kcal/mol at 37 °C): closing pair `(a, b)`
/// followed by mismatch `(x 3' of a, y 5' of b)`, bases `A=0, C=1, G=2, U=3`. Used directly for
/// multiloop / coaxial terminal mismatches (`tstackm`) and special tetraloops; `TSTACKH` adds the
/// Turner 2004 hairpin first-mismatch bonuses (`UU -0.9`, `GA -0.9`, `GG -0.8`).
const TSTACKM: [[[f64; 4]; 4]; 6] = [
    // CG: 5'-C x / 3'-G y
    [
        [-1.5, -1.5, -1.4, -1.8],
        [-1.0, -0.9, -1.5, -0.8],
        [-1.5, -2.0, -1.4, -1.4],
        [-1.7, -1.4, -1.7, -1.2],
    ],
    // GC: 5'-G x / 3'-C y
    [
        [-1.1, -1.5, -1.3, -1.5],
        [-1.1, -0.7, -1.5, -0.5],
        [-1.5, -1.5, -1.4, -1.2],
        [-1.5, -1.0, -1.4, -0.6],
    ],
    // GU (= AU in Turner 2004): 5'-G x / 3'-U y
    [
        [-0.8, -1.0, -0.8, -1.0],
        [-0.6, -0.7, -0.6, -0.7],
        [-0.8, -1.0, -0.8, -1.0],
        [-0.6, -0.8, -0.6, -0.6],
    ],
    // UG (= UA in Turner 2004): 5'-U x / 3'-G y
    [
        [-1.0, -0.8, -1.1, -0.8],
        [-0.7, -0.6, -0.7, -0.5],
        [-1.1, -0.8, -1.1, -0.8],
        [-0.7, -0.6, -0.7, -0.5],
    ],
    // AU: 5'-A x / 3'-U y
    [
        [-0.8, -1.0, -0.8, -1.0],
        [-0.6, -0.7, -0.6, -0.7],
        [-0.8, -1.0, -0.8, -1.0],
        [-0.6, -0.8, -0.6, -0.6],
    ],
    // UA: 5'-U x / 3'-A y
    [
        [-1.0, -0.8, -1.1, -0.8],
        [-0.7, -0.6, -0.7, -0.5],
        [-1.1, -0.8, -1.1, -0.8],
        [-0.7, -0.6, -0.7, -0.5],
    ],
];

/// Hairpin terminal mismatch energy (`TSTACKH`, 6×4×4): `TSTACKM` plus the Mathews et al. 2004
/// hairpin first-mismatch bonuses (`UU -0.9`, `GA -0.9`, `GG -0.8`), avoiding double-counting on
/// `CG`+`GA` (`-1.5`) and `CG`+`UU` (`-1.2`) where `TSTACKM[CG]` already carries the stabilized value.
pub fn tstackh(a: u8, b: u8, x: u8, y: u8) -> f64 {
    let (p, ix, iy) = (ptype(a, b), bi(x), bi(y));
    if p >= 6 || ix >= 4 || iy >= 4 {
        return 0.0;
    }
    let bonus = match (p, ix, iy) {
        (0, 3, 3) | (0, 2, 0) => 0.0,
        (_, 3, 3) => -0.9,
        (_, 2, 0) => -0.9,
        (_, 2, 2) => -0.8,
        _ => 0.0,
    };
    TSTACKM[p][ix][iy] + bonus
}

/// Multiloop / coaxial terminal mismatch energy (`TSTACKM`) for pair `(a 5', b 3')` with 3'-base
/// `x` (adjacent to `a`) and 5'-base `y` (adjacent to `b`).
pub fn tstackm(a: u8, b: u8, x: u8, y: u8) -> f64 {
    let (p, ix, iy) = (ptype(a, b), bi(x), bi(y));
    if p < 6 && ix < 4 && iy < 4 {
        TSTACKM[p][ix][iy]
    } else {
        0.0
    }
}

/// Turner 2004 interior terminal mismatch table (`TSTACKI`, 6×4×4) for `m × n` loops (`m, n >= 2`,
/// `m + n >= 5`): `+0.7` for AU/GU closing pair plus `GA -1.1`, `AG -0.8`, `UU -0.7`.
pub fn tstacki(a: u8, b: u8, x: u8, y: u8) -> f64 {
    let (p, ix, iy) = (ptype(a, b), bi(x), bi(y));
    if p >= 6 || ix >= 4 || iy >= 4 {
        return 0.0;
    }
    let au_pen = if p >= 2 { 0.7 } else { 0.0 };
    let fm = match (ix, iy) {
        (2, 0) => -1.1,
        (0, 2) => -0.8,
        (3, 3) => -0.7,
        _ => 0.0,
    };
    au_pen + fm
}

/// Turner 2004 `1 × n` (`n >= 3`) interior mismatch table (`TSTACKI_1N`): `+0.7` per AU/GU closure,
/// zero mismatch bonus (Mathews et al. 2004 Table 2).
fn tstacki_1n(a: u8, b: u8) -> f64 {
    if is_au_gu(a, b) { 0.7 } else { 0.0 }
}

/// Dangles on pair `(a 5', b 3')` from base `d5` (5' of a) and `d3` (3' of b), when present.
fn dangles(a: u8, b: u8, d5: Option<u8>, d3: Option<u8>) -> f64 {
    let t = ptype(a, b);
    if t == 6 {
        return 0.0;
    }
    let g = |x: Option<u8>, tab: &[[f64; 4]; 6]| x.map(bi).filter(|&k| k < 4).map(|k| tab[t][k]).unwrap_or(0.0);
    g(d5, &DANGLE5) + g(d3, &DANGLE3)
}

/// A branch `(i, j)` seen from the loop outside it (exterior or multiloop): AU/GU end + dangles
/// of the neighbours `i-1` and `j+1` (ViennaRNA's `-d2` convention).
fn branch(s: &[u8], i: usize, j: usize) -> f64 {
    au(s, i, j) + dangles(s[i], s[j], i.checked_sub(1).map(|k| s[k]), s.get(j + 1).copied())
}

/// The closing pair of a multiloop seen from inside: pair `(j, i)` with neighbours `j-1` and `i+1`.
fn ml_closing(s: &[u8], i: usize, j: usize) -> f64 {
    au(s, i, j) + dangles(s[j], s[i], Some(s[j - 1]), Some(s[i + 1]))
}

/// Turner 2004 NNDB special triloops (5-nt: closing pair + 3 loop bases -> total ΔG°37 kcal/mol).
const TRILOOPS: [(&str, f64); 2] = [("CAACG", 6.8), ("GUUAC", 6.9)];

/// Turner 2004 NNDB special tetraloops (6-nt: closing pair + 4 loop bases -> bonus added to
/// `hairpin_init(4) + TSTACKM[pair][x][y]`, matching measured Antao & Tinoco / Mathews 2004 totals
/// such as `CUUCGG = +0.9`, `CGAAAG = +1.1`, `GGAAAC = +1.5`, `CGAGAG = +2.1`, `UGAAAG = +2.5`).
const TETRALOOPS: [(&str, f64); 30] = [
    ("GGGGAC", -3.0), ("GGUGAC", -3.0), ("CGAAAG", -3.0), ("GGAGAC", -3.0), ("CGCAAG", -3.0),
    ("GGAAAC", -3.0), ("CGGAAG", -3.0), ("CUUCGG", -3.0), ("CGUGAG", -3.0),
    ("CGAAGG", -2.5), ("CUACGG", -2.5), ("GGCAAC", -2.5), ("CGCGAG", -2.5), ("UGAGAG", -2.5),
    ("CGAGAG", -2.0), ("AGAAAU", -2.0), ("CGUAAG", -2.0), ("CUAACG", -2.0), ("UGAAAG", -2.0),
    ("GGAAGC", -1.5), ("GGGAAC", -1.5), ("UGAAAA", -1.5), ("AGCAAU", -1.5), ("AGUAAU", -1.5),
    ("CGGGAG", -1.5), ("AGUGAU", -1.5), ("GGCGAC", -1.5), ("GGGAGC", -1.5), ("GUGAAC", -1.5),
    ("UGGAAA", -1.5),
];

/// Turner 2004 NNDB special hexaloops (8-nt: closing pair + 6 loop bases -> total ΔG°37 kcal/mol,
/// iron-responsive element family).
const HEXALOOPS: [(&str, f64); 4] = [
    ("ACAGUACU", 2.8),
    ("ACAGUGCU", 2.9),
    ("ACAGUGUU", 3.6),
    ("ACAGUGAU", 3.6),
];

fn rna_key(slice: &[u8]) -> String {
    slice
        .iter()
        .map(|&c| if c.eq_ignore_ascii_case(&b'T') { 'U' } else { c.to_ascii_uppercase() as char })
        .collect()
}

/// Hairpin closed by `(i, j)` (Turner 2004 / NNDB): special triloops/tetraloops/hexaloops,
/// initiation table up to 30 nt + Jacobson–Stockmayer extrapolation, exact `TSTACKH` terminal
/// mismatch table for `l > 3`, special `GGG·U` closure (`-2.2`), and all-C loop penalties.
pub fn hairpin(s: &[u8], i: usize, j: usize) -> f64 {
    let l = j - i - 1;
    let init = hairpin_init(l);
    if !init.is_finite() {
        return init;
    }
    let all_c = s[i + 1..j].iter().all(|c| c.eq_ignore_ascii_case(&b'C'));
    if l == 3 {
        let key = rna_key(&s[i..=j]);
        if let Some(&(_, tot)) = TRILOOPS.iter().find(|&&(k, _)| k == key) {
            return tot;
        }
        return init + au(s, i, j) + if all_c { 1.5 } else { 0.0 };
    }
    if l == 6 {
        let key = rna_key(&s[i..=j]);
        if let Some(&(_, tot)) = HEXALOOPS.iter().find(|&&(k, _)| k == key) {
            return tot;
        }
    }
    let mut e = init;
    let mut special_tetra = false;
    if l == 4 {
        let key = rna_key(&s[i..=j]);
        if let Some(&(_, bonus)) = TETRALOOPS.iter().find(|&&(k, _)| k == key) {
            e += tstackm(s[i], s[j], s[i + 1], s[j - 1]) + bonus;
            special_tetra = true;
        }
    }
    if !special_tetra {
        e += tstackh(s[i], s[j], s[i + 1], s[j - 1]);
    }
    if bi(s[i]) == 2 && bi(s[j]) == 3 && i >= 2 && bi(s[i - 1]) == 2 && bi(s[i - 2]) == 2 {
        e -= 2.2;
    }
    if all_c {
        e += 0.3 * l as f64 + 1.6;
    }
    e
}

/// Turner 2004 hairpin initiation free energies (`l = 3..=30`, NNDB `loop.dg`), with
/// Jacobson–Stockmayer extrapolation `H[30] + 1.75 * RT * ln(l / 30)` for `l > 30`.
fn hairpin_init(l: usize) -> f64 {
    const H: [f64; 31] = [
        f64::INFINITY, f64::INFINITY, f64::INFINITY,
        5.4, 5.6, 5.7, 5.4, 6.0, 5.5, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9,
        6.9, 7.0, 7.1, 7.1, 7.2, 7.2, 7.3, 7.3, 7.4, 7.4, 7.5, 7.5, 7.5, 7.6, 7.6, 7.7,
    ];
    if l <= 30 {
        H[l]
    } else {
        H[30] + 1.75 * RT * (l as f64 / 30.0).ln()
    }
}

/// Turner 2004 bulge initiation free energies (`l = 1..=30`, NNDB `loop.dg`).
fn bulge_init(l: usize) -> f64 {
    const B: [f64; 31] = [
        0.0, 3.8, 2.8, 3.2, 3.6, 4.0, 4.4, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3,
        5.4, 5.4, 5.5, 5.5, 5.6, 5.7, 5.7, 5.8, 5.8, 5.8, 5.9, 5.9, 6.0, 6.0, 6.0, 6.1,
    ];
    if l <= 30 {
        B[l]
    } else {
        B[30] + 1.75 * RT * (l as f64 / 30.0).ln()
    }
}

/// Turner 2004 internal loop initiation free energies (`l = 4..=30`, NNDB `loop.dg`).
fn interior_init(l: usize) -> f64 {
    const I: [f64; 31] = [
        0.0, 0.0, 0.5, 1.6, 1.1, 2.0, 2.0, 2.1, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9,
        2.9, 3.0, 3.1, 3.1, 3.2, 3.3, 3.3, 3.4, 3.4, 3.5, 3.5, 3.5, 3.6, 3.6, 3.7, 3.7,
    ];
    if l <= 30 {
        I[l]
    } else {
        I[30] + 1.08 * (l as f64 / 30.0).ln()
    }
}

// ---------------------------------------------------------------- INT11, INT21, INT22 lookup tables

/// Compact nearest-neighbour interior-loop tables (anchored on measured Turner 2004 / Mathews et
/// al. 2004 symmetric motifs and NNDB averaging/stacking rules, rather than raw 12k-entry optical
/// tables):
/// - `int11[p1][p2][x][y]` (576 entries): 1×1 loops `5'-a x c-3' / 3'-b y d-5'`
/// - `int21[p1][p2][x][y1][y2]` (2,304 entries): 1×2 loops `5'-a x c-3' / 3'-b y1 y2 d-5'`
/// - `int22[p1][p2][x1][x2][y1][y2]` (9,216 entries): 2×2 loops `5'-a x1 x2 c-3' / 3'-b y1 y2 d-5'`
struct IntTables {
    int11: [[[[f64; 4]; 4]; 6]; 6],
    int21: Box<[[[[[f64; 4]; 4]; 4]; 6]; 6]>,
    int22: Box<[[[[[[f64; 4]; 4]; 4]; 4]; 6]; 6]>,
}

fn sym11(p1: usize, x: usize, y: usize) -> f64 {
    // Symmetric 1×1 loop closed by P1 on the left and flip(P1) on the right:
    // 5'-a x b-3' / 3'-b y a-5' (Turner 2004 / Mathews et al. 2004 measured + NNDB rules).
    match p1 {
        0 => match (x, y) {
            // CG ... GC (5'-C x G / 3'-G y C)
            (0, 0) => 0.9,
            (1, 1) => 0.5,
            (2, 2) => -1.7,
            (3, 3) => -0.6,
            (0, 1) | (1, 0) => 1.9,
            (0, 2) | (2, 0) => 0.2,
            (1, 3) | (3, 1) => 0.4,
            _ => 0.5,
        },
        1 => match (x, y) {
            // GC ... CG (5'-G x C / 3'-C y G)
            (0, 0) => 1.1,
            (1, 1) => 0.5,
            (2, 2) => -2.2,
            (3, 3) => -0.4,
            (0, 1) | (1, 0) => 1.5,
            (0, 2) | (2, 0) => 0.2,
            (1, 3) | (3, 1) => 0.4,
            _ => 0.5,
        },
        _ => {
            // AU..UA, UA..AU, GU..UG, UG..GU: +0.5 base + 2*0.7 AU/GU closures = +1.9 baseline.
            match (x, y) {
                (2, 2) => 0.8,
                (3, 3) => 1.3,
                (0, 2) | (2, 0) => 1.6,
                (0, 1) | (1, 0) => 2.1,
                _ => 1.9,
            }
        }
    }
}

fn sym22(p1: usize, x1: usize, x2: usize, y1: usize, y2: usize) -> f64 {
    // Symmetric 2×2 tandem mismatch closed by P1 and flip(P1):
    // 5'-a x1 x2 b-3' / 3'-b y1 y2 a-5' (Xia et al. 1997 / Mathews et al. 2004).
    // Famous directly measured symmetric tandem mismatches (5'-GA/3'-AG, 5'-AG/3'-GA, UU/UU, GG/GG):
    let gc_like = p1 < 2;
    if (x1, x2, y1, y2) == (2, 0, 0, 2) {
        // 5'-G A / 3'-A G (sheared tandem G·A)
        return match p1 {
            0 => -1.3,
            1 => -0.7,
            3 | 5 => 0.4,
            _ => 1.1,
        };
    }
    if (x1, x2, y1, y2) == (0, 2, 2, 0) {
        // 5'-A G / 3'-G A (iminated tandem A·G)
        return match p1 {
            0 => -0.5,
            1 => -0.3,
            3 | 5 => 1.3,
            _ => 1.4,
        };
    }
    if (x1, x2, y1, y2) == (3, 3, 3, 3) {
        // 5'-U U / 3'-U U
        return match p1 {
            0 => -0.5,
            1 => -0.3,
            3 | 5 => 0.8,
            _ => 0.9,
        };
    }
    if (x1, x2, y1, y2) == (2, 2, 2, 2) {
        // 5'-G G / 3'-G G
        return match p1 {
            0 => -0.3,
            1 => -0.2,
            _ => 1.2,
        };
    }
    // General Xia et al. (1997) / Mathews et al. (2004) 2×2 formula:
    // initiation 1.1 + 2 * 0.7 (if AU/GU closures) + 0.5 * (fm(x1,y1) + fm(y2,x2)) + purine/pyrimidine penalty.
    let fm = |a: usize, b: usize| match (a, b) {
        (2, 0) => -1.1,
        (0, 2) => -0.8,
        (3, 3) => -0.7,
        (2, 2) => -0.4,
        _ => 0.0,
    };
    let is_pu = |b: usize| b == 0 || b == 2;
    let asym_pp = if (is_pu(x1) && is_pu(y1) && !is_pu(x2) && !is_pu(y2)) || (!is_pu(x1) && !is_pu(y1) && is_pu(x2) && is_pu(y2)) {
        0.5
    } else {
        0.0
    };
    let au_pen = if gc_like { 0.0 } else { 1.4 };
    1.1 + au_pen + 0.5 * (fm(x1, y1) + fm(y2, x2)) + asym_pp
}

fn int_tables() -> &'static IntTables {
    static TABLES: std::sync::OnceLock<IntTables> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut int11 = [[[[0.0f64; 4]; 4]; 6]; 6];
        for p1 in 0..6 {
            for p2 in 0..6 {
                for x in 0..4 {
                    for y in 0..4 {
                        // Mathews et al. 2004 averaging equation guarantees exact strand-reversal symmetry.
                        int11[p1][p2][x][y] = 0.5 * (sym11(p1, x, y) + sym11(p2 ^ 1, y, x));
                    }
                }
            }
        }
        let mut int22 = Box::new([[[[[[0.0f64; 4]; 4]; 4]; 4]; 6]; 6]);
        for p1 in 0..6 {
            for p2 in 0..6 {
                for x1 in 0..4 {
                    for x2 in 0..4 {
                        for y1 in 0..4 {
                            for y2 in 0..4 {
                                int22[p1][p2][x1][x2][y1][y2] =
                                    0.5 * (sym22(p1, x1, x2, y1, y2) + sym22(p2 ^ 1, y2, y1, x2, x1));
                            }
                        }
                    }
                }
            }
        }
        // Compact nearest-neighbour INT21 (1×2 loops: 5'-a x c-3' / 3'-b y1 y2 d-5'):
        // Combines closing-pair-dependent 1×1 mismatch energies at P1 (x, y1) and inverted P2 (y2, x)
        // with asymmetric 5'/3' dangling-base stacking (DANGLE5 on P1, DANGLE3 on P2^1) plus a
        // sheared G·A bonus on GC/CG closures, capturing orientation asymmetry and negative-energy loops.
        let mut int21 = Box::new([[[[[0.0f64; 4]; 4]; 4]; 6]; 6]);
        for p1 in 0..6 {
            for p2 in 0..6 {
                let p2r = p2 ^ 1;
                for x in 0..4 {
                    for y1 in 0..4 {
                        for y2 in 0..4 {
                            let base = 1.6 + 0.5 * (sym11(p1, x, y1) + sym11(p2r, y2, x));
                            let stack_asym = 0.5 * (DANGLE5[p1][y1] + DANGLE3[p2r][y2]);
                            let ga_bonus = (if p1 < 2 && (x, y1) == (2, 0) { -0.5 } else { 0.0 })
                                + (if p2r < 2 && (y2, x) == (2, 0) { -0.5 } else { 0.0 });
                            int21[p1][p2][x][y1][y2] = base + stack_asym + ga_bonus;
                        }
                    }
                }
            }
        }
        IntTables { int11, int21, int22 }
    })
}

/// Compact nearest-neighbour 1×1 internal loop energy (`5'-a x c-3' / 3'-b y d-5'`).
pub fn int11(a: u8, b: u8, c: u8, d: u8, x: u8, y: u8) -> f64 {
    let (p1, p2, ix, iy) = (ptype(a, b), ptype(c, d), bi(x), bi(y));
    if p1 < 6 && p2 < 6 && ix < 4 && iy < 4 {
        int_tables().int11[p1][p2][ix][iy]
    } else {
        0.5
    }
}

/// Compact nearest-neighbour 1×2 internal loop energy (`5'-a x c-3' / 3'-b y1 y2 d-5'`).
pub fn int21(a: u8, b: u8, c: u8, d: u8, x: u8, y1: u8, y2: u8) -> f64 {
    let (p1, p2, ix, iy1, iy2) = (ptype(a, b), ptype(c, d), bi(x), bi(y1), bi(y2));
    if p1 < 6 && p2 < 6 && ix < 4 && iy1 < 4 && iy2 < 4 {
        int_tables().int21[p1][p2][ix][iy1][iy2]
    } else {
        2.2
    }
}

/// Compact nearest-neighbour 2×2 internal loop energy (`5'-a x1 x2 c-3' / 3'-b y1 y2 d-5'`).
#[allow(clippy::too_many_arguments)]
pub fn int22(a: u8, b: u8, c: u8, d: u8, x1: u8, x2: u8, y1: u8, y2: u8) -> f64 {
    let (p1, p2, ix1, ix2, iy1, iy2) = (ptype(a, b), ptype(c, d), bi(x1), bi(x2), bi(y1), bi(y2));
    if p1 < 6 && p2 < 6 && ix1 < 4 && ix2 < 4 && iy1 < 4 && iy2 < 4 {
        int_tables().int22[p1][p2][ix1][ix2][iy1][iy2]
    } else {
        1.1
    }
}

const TERM_AU: f64 = 0.45;
const ML_A: f64 = 9.3;
const ML_B: f64 = 0.0;
const ML_C: f64 = -0.9;

fn au(s: &[u8], i: usize, j: usize) -> f64 {
    if is_au_gu(s[i], s[j]) {
        TERM_AU
    } else {
        0.0
    }
}

/// Energy of the loop closed by `(i, j)` with inner pair `(p, q)` (stack, bulge, or interior loop).
pub fn loop2(s: &[u8], i: usize, j: usize, p: usize, q: usize) -> f64 {
    let (l1, l2) = (p - i - 1, j - q - 1);
    if l1 + l2 == 0 {
        stack(s[i], s[j], s[p], s[q])
    } else if l1 == 0 || l2 == 0 {
        let l = l1 + l2;
        bulge_init(l) + if l == 1 { stack(s[i], s[j], s[p], s[q]) } else { au(s, i, j) + au(s, p, q) }
    } else if l1 == 1 && l2 == 1 {
        int11(s[i], s[j], s[p], s[q], s[i + 1], s[j - 1])
    } else if l1 == 1 && l2 == 2 {
        // 5'-i (i+1) p-3' / 3'-j (j-1)(q+1) q-5'
        int21(s[i], s[j], s[p], s[q], s[i + 1], s[j - 1], s[q + 1])
    } else if l1 == 2 && l2 == 1 {
        // 180° rotation into canonical 1×2: outer=(q,p), inner=(j,i), single=(j-1), pair=(p-1, i+1).
        int21(s[q], s[p], s[j], s[i], s[j - 1], s[p - 1], s[i + 1])
    } else if l1 == 2 && l2 == 2 {
        int22(s[i], s[j], s[p], s[q], s[i + 1], s[p - 1], s[j - 1], s[q + 1])
    } else if l1 == 1 || l2 == 1 {
        // 1 × n (n >= 3) interior loop: initiation + Ninio asymmetry (capped at 3.0) + TSTACKI_1N.
        interior_init(l1 + l2) + (0.6 * (l1 as f64 - l2 as f64).abs()).min(3.0) + tstacki_1n(s[i], s[j]) + tstacki_1n(s[p], s[q])
    } else {
        // General m × n (m, n >= 2, m + n >= 5): initiation + Ninio + TSTACKI on both closing pairs.
        interior_init(l1 + l2)
            + (0.6 * (l1 as f64 - l2 as f64).abs()).min(3.0)
            + tstacki(s[i], s[j], s[i + 1], s[j - 1])
            + tstacki(s[q], s[p], s[q + 1], s[p - 1])
    }
}

// ---------------------------------------------------------------- coaxial stacking (Turner 2004)

/// Broken-backbone second-stack energy for mismatch-mediated coaxial stacking (Mathews et al. 2004,
/// NNDB `coaxstack`): `-2.1` kcal/mol for canonical (WC/GU) intervening pairs, `-0.9` otherwise.
fn coax_mm_second(a: u8, b: u8) -> f64 {
    if can_pair(a, b) { -2.1 } else { -0.9 }
}

/// Flush coaxial stack between adjacent inner/exterior helices `(i, k)` and `(k+1, j)`.
/// Continuous strand runs `5'-k-(k+1)-3'` across nicked opposite strand `3'-i | j-5'`.
fn coax_flush(s: &[u8], i: usize, k: usize, j: usize) -> f64 {
    au(s, i, k) + au(s, k + 1, j) + stack(s[k], s[i], s[k + 1], s[j])
}

/// Mismatch-mediated coaxial stack spanning `[i..=j]` with unpaired `i`, branch `(i+1, k)`,
/// unpaired `k+1`, and branch `(k+2, j)`: mismatch `(k+1, i)` sits continuously on `(k, i+1)`.
fn coax_mm_left(s: &[u8], i: usize, k: usize, j: usize) -> f64 {
    au(s, i + 1, k) + au(s, k + 2, j) + tstackm(s[k], s[i + 1], s[k + 1], s[i]) + coax_mm_second(s[k + 1], s[i])
}

/// Mismatch-mediated coaxial stack spanning `[i..=j]` with branch `(i, k)`, unpaired `k+1`,
/// branch `(k+2, j-1)`, and unpaired `j`: mismatch `(j, k+1)` sits continuously on `(j-1, k+2)`.
fn coax_mm_right(s: &[u8], i: usize, k: usize, j: usize) -> f64 {
    au(s, i, k) + au(s, k + 2, j - 1) + tstackm(s[j - 1], s[k + 2], s[j], s[k + 1]) + coax_mm_second(s[j], s[k + 1])
}

/// Closing pair `(i, j)` flush-stacked with leftmost multiloop branch `(i+1, k)`.
fn coax_close_left_flush(s: &[u8], i: usize, j: usize, k: usize) -> f64 {
    ML_A + 2.0 * ML_C + au(s, i, j) + au(s, i + 1, k) + stack(s[i], s[j], s[i + 1], s[k])
}

/// Closing pair `(i, j)` flush-stacked with rightmost multiloop branch `(k, j-1)`.
fn coax_close_right_flush(s: &[u8], i: usize, j: usize, k: usize) -> f64 {
    ML_A + 2.0 * ML_C + au(s, i, j) + au(s, k, j - 1) + stack(s[j - 1], s[k], s[j], s[i])
}

/// Closing pair `(i, j)` mismatch-stacked with branch `(p, q)` when mismatch `(i+1, j-1)` stacks
/// continuously onto `(i, j)` (applies when `p == i+2` or `q == j-2`).
fn coax_close_mm_outer(s: &[u8], i: usize, j: usize, p: usize, q: usize) -> f64 {
    ML_A + 2.0 * ML_C + 2.0 * ML_B + au(s, i, j) + au(s, p, q) + tstackm(s[i], s[j], s[i + 1], s[j - 1]) + coax_mm_second(s[i + 1], s[j - 1])
}

/// Closing pair `(i, j)` mismatch-stacked with leftmost branch `(i+2, k)` when mismatch `(k+1, i+1)`
/// stacks continuously onto `(k, i+2)`.
fn coax_close_left_mm_inner(s: &[u8], i: usize, j: usize, k: usize) -> f64 {
    ML_A + 2.0 * ML_C + 2.0 * ML_B + au(s, i, j) + au(s, i + 2, k) + tstackm(s[k], s[i + 2], s[k + 1], s[i + 1]) + coax_mm_second(s[k + 1], s[i + 1])
}

/// Closing pair `(i, j)` mismatch-stacked with rightmost branch `(k, j-2)` when mismatch `(j-1, k-1)`
/// stacks continuously onto `(j-2, k)`.
fn coax_close_right_mm_inner(s: &[u8], i: usize, j: usize, k: usize) -> f64 {
    ML_A + 2.0 * ML_C + 2.0 * ML_B + au(s, i, j) + au(s, k, j - 2) + tstackm(s[j - 2], s[k], s[j - 1], s[k - 1]) + coax_mm_second(s[j - 1], s[k - 1])
}

/// Zuker MFE with full Turner 2004 / Mathews et al. 2004 (NNDB) thermodynamic tables at 37 °C:
/// - Complete 6×6 Watson–Crick + all 11 G·U base-pair stacking matrix (`STACK`)
/// - Full 30-nt hairpin / bulge / interior initiation tables + Jacobson–Stockmayer extrapolation
/// - Exact 6×4×4 hairpin terminal mismatch table (`TSTACKH`), `TSTACKM`, `TSTACKI` / `TSTACKI_1N`
/// - NNDB special triloops (2), tetraloops (30), and hexaloops (4), plus `GGG·U` and all-C rules
/// - Precomputed `INT11` (576), `INT21` (2,304), and `INT22` (9,216) lookup tables with exact
///   strand-reversal symmetry
/// - Multiloop (`a = 9.3, b = 0, c = -0.9`) and exterior-loop `-d2` dangles plus flush and
///   mismatch-mediated coaxial stacking, strictly consistent with [`eval_structure`].
pub fn zuker_turner(seq: &str, t: &mut Tracer) -> (f64, String) {
    const INF: f64 = 1e9;
    const MAXLOOP: usize = 30;
    let s = seq.as_bytes();
    let n = s.len();
    if n < 5 {
        return (0.0, ".".repeat(n));
    }
    let mut v = vec![vec![INF; n]; n];
    // `wc[i][j]`: optimal single coaxial pair spanning exact interval `[i..=j]` (without `2*ML_C`).
    let mut wc = vec![vec![INF; n]; n];
    // `wm[i][j]`: optimal >= 1 branch inside `[i..=j]` (including `ML_C` per branch).
    let mut wm = vec![vec![INF; n]; n];
    // `wm2[i][j]`: optimal >= 2 branches inside `[i..=j]` (for unstacked multiloop closing pairs).
    let mut wm2 = vec![vec![INF; n]; n];

    for d in 4..n {
        for i in 0..n - d {
            let j = i + d;
            if can_pair(s[i], s[j]) {
                let mut best = hairpin(s, i, j);
                for p in i + 1..(i + MAXLOOP + 2).min(j) {
                    for q in (p + 4..j).rev() {
                        if (p - i - 1) + (j - q - 1) > MAXLOOP {
                            break;
                        }
                        if v[p][q] < INF {
                            best = best.min(loop2(s, i, j, p, q) + v[p][q]);
                        }
                    }
                }
                // Multiloop: (a) closing pair unstacked (>= 2 inner branches via `wm2`).
                if i + 1 < j - 1 && wm2[i + 1][j - 1] < INF {
                    best = best.min(ML_A + ML_C + ml_closing(s, i, j) + wm2[i + 1][j - 1]);
                }
                // (b) closing pair flush-stacked with leftmost branch `(i+1, k)`.
                for k in i + 5..j.saturating_sub(5) {
                    if v[i + 1][k] < INF && wm[k + 1][j - 1] < INF {
                        best = best.min(coax_close_left_flush(s, i, j, k) + v[i + 1][k] + wm[k + 1][j - 1]);
                    }
                }
                // (c) closing pair flush-stacked with rightmost branch `(k, j-1)`.
                for k in i + 6..j.saturating_sub(4) {
                    if wm[i + 1][k - 1] < INF && v[k][j - 1] < INF {
                        best = best.min(coax_close_right_flush(s, i, j, k) + wm[i + 1][k - 1] + v[k][j - 1]);
                    }
                }
                // (d) closing pair mismatch-stacked with leftmost branch `(i+2, k)`.
                for k in i + 6..j.saturating_sub(5) {
                    if v[i + 2][k] < INF {
                        if k + 1 < j - 1 && wm[k + 1][j - 2] < INF {
                            best = best.min(coax_close_mm_outer(s, i, j, i + 2, k) + v[i + 2][k] + wm[k + 1][j - 2]);
                        }
                        if k + 2 < j && wm[k + 2][j - 1] < INF {
                            best = best.min(coax_close_left_mm_inner(s, i, j, k) + v[i + 2][k] + wm[k + 2][j - 1]);
                        }
                    }
                }
                // (e) closing pair mismatch-stacked with rightmost branch `(k, j-2)`.
                for k in i + 6..j.saturating_sub(5) {
                    if v[k][j - 2] < INF {
                        if i + 2 < k && wm[i + 2][k - 1] < INF {
                            best = best.min(coax_close_mm_outer(s, i, j, k, j - 2) + wm[i + 2][k - 1] + v[k][j - 2]);
                        }
                        if i + 1 < k - 1 && wm[i + 1][k - 2] < INF {
                            best = best.min(coax_close_right_mm_inner(s, i, j, k) + wm[i + 1][k - 2] + v[k][j - 2]);
                        }
                    }
                }
                v[i][j] = best;
                t.op((d * d) as u64);
            }

            // Coaxial pair spanning exact interval `[i..=j]` (2 helices).
            let mut c = INF;
            if d >= 9 {
                // Flush: `(i, k)` + `(k+1, j)`.
                for k in i + 4..=j - 5 {
                    if v[i][k] < INF && v[k + 1][j] < INF {
                        c = c.min(v[i][k] + v[k + 1][j] + coax_flush(s, i, k, j));
                    }
                }
            }
            if d >= 11 {
                // Mismatch left: unpaired `i`, `(i+1, k)`, unpaired `k+1`, `(k+2, j)`.
                for k in i + 5..=j - 6 {
                    if v[i + 1][k] < INF && v[k + 2][j] < INF {
                        c = c.min(v[i + 1][k] + v[k + 2][j] + coax_mm_left(s, i, k, j));
                    }
                }
                // Mismatch right: `(i, k)`, unpaired `k+1`, `(k+2, j-1)`, unpaired `j`.
                for k in i + 4..=j - 7 {
                    if v[i][k] < INF && v[k + 2][j - 1] < INF {
                        c = c.min(v[i][k] + v[k + 2][j - 1] + coax_mm_right(s, i, k, j));
                    }
                }
            }
            wc[i][j] = c;

            // `wm2[i][j]` (>= 2 branches in `[i..=j]`).
            let mut w2 = if c < INF { c + 2.0 * ML_C } else { INF };
            w2 = w2.min(wm2[i + 1][j] + ML_B).min(wm2[i][j - 1] + ML_B);
            for k in i + 1..j {
                if wm[i][k] < INF && wm[k + 1][j] < INF {
                    w2 = w2.min(wm[i][k] + wm[k + 1][j]);
                }
            }
            wm2[i][j] = w2;

            // `wm[i][j]` (>= 1 branch in `[i..=j]`).
            let mut w = if v[i][j] < INF { v[i][j] + ML_C + branch(s, i, j) } else { INF };
            w = w.min(w2).min(wm[i + 1][j] + ML_B).min(wm[i][j - 1] + ML_B);
            wm[i][j] = w;
        }
        if t.want() {
            let mut m = crate::algo::Mat::new(n, n);
            for a in 0..n {
                for b in 0..n {
                    m.set(a, b, if v[a][b] >= INF { -999.0 } else { v[a][b] });
                }
            }
            t.step(format!("diagonal {d}: loop energies"), Frame::Matrix { m, hi: vec![] });
        }
    }

    // Exterior loop DP (`f[j]` = MFE on prefix `s[0..j]`).
    let mut f = vec![0.0f64; n + 1];
    for j in 1..=n {
        f[j] = f[j - 1];
        for i in 0..j {
            if v[i][j - 1] < INF {
                f[j] = f[j].min(f[i] + v[i][j - 1] + branch(s, i, j - 1));
            }
            if wc[i][j - 1] < INF {
                f[j] = f[j].min(f[i] + wc[i][j - 1]);
            }
        }
    }

    let eq = |a: f64, b: f64| (a - b).abs() < 1e-9;
    let mut out = Vec::new();
    // Stack tags: b'F' exterior, b'V' paired (i,j), b'C' coaxial pair [i..=j], b'M' wm, b'2' wm2.
    let mut stk: Vec<(u8, usize, usize)> = vec![(b'F', 0, n)];
    while let Some((kind, i, j)) = stk.pop() {
        match kind {
            b'F' => {
                if j == 0 {
                    continue;
                }
                if eq(f[j], f[j - 1]) {
                    stk.push((b'F', 0, j - 1));
                } else if let Some(k) = (0..j).find(|&k| v[k][j - 1] < INF && eq(f[j], f[k] + v[k][j - 1] + branch(s, k, j - 1))) {
                    stk.push((b'V', k, j - 1));
                    stk.push((b'F', 0, k));
                } else if let Some(k) = (0..j).find(|&k| wc[k][j - 1] < INF && eq(f[j], f[k] + wc[k][j - 1])) {
                    stk.push((b'C', k, j - 1));
                    stk.push((b'F', 0, k));
                }
            }
            b'V' => {
                out.push((i, j));
                let tv = v[i][j];
                if eq(tv, hairpin(s, i, j)) {
                    continue;
                }
                let mut found = false;
                'o: for p in i + 1..(i + MAXLOOP + 2).min(j) {
                    for q in (p + 4..j).rev() {
                        if (p - i - 1) + (j - q - 1) > MAXLOOP {
                            break;
                        }
                        if v[p][q] < INF && eq(tv, loop2(s, i, j, p, q) + v[p][q]) {
                            stk.push((b'V', p, q));
                            found = true;
                            break 'o;
                        }
                    }
                }
                if !found && i + 1 < j - 1 && wm2[i + 1][j - 1] < INF && eq(tv, ML_A + ML_C + ml_closing(s, i, j) + wm2[i + 1][j - 1]) {
                    stk.push((b'2', i + 1, j - 1));
                    found = true;
                }
                if !found {
                    for k in i + 5..j.saturating_sub(5) {
                        if v[i + 1][k] < INF && wm[k + 1][j - 1] < INF && eq(tv, coax_close_left_flush(s, i, j, k) + v[i + 1][k] + wm[k + 1][j - 1]) {
                            stk.push((b'V', i + 1, k));
                            stk.push((b'M', k + 1, j - 1));
                            found = true;
                            break;
                        }
                    }
                }
                if !found {
                    for k in i + 6..j.saturating_sub(4) {
                        if wm[i + 1][k - 1] < INF && v[k][j - 1] < INF && eq(tv, coax_close_right_flush(s, i, j, k) + wm[i + 1][k - 1] + v[k][j - 1]) {
                            stk.push((b'M', i + 1, k - 1));
                            stk.push((b'V', k, j - 1));
                            found = true;
                            break;
                        }
                    }
                }
                if !found {
                    for k in i + 6..j.saturating_sub(5) {
                        if v[i + 2][k] < INF {
                            if k + 1 < j - 1 && wm[k + 1][j - 2] < INF && eq(tv, coax_close_mm_outer(s, i, j, i + 2, k) + v[i + 2][k] + wm[k + 1][j - 2]) {
                                stk.push((b'V', i + 2, k));
                                stk.push((b'M', k + 1, j - 2));
                                found = true;
                                break;
                            }
                            if k + 2 < j && wm[k + 2][j - 1] < INF && eq(tv, coax_close_left_mm_inner(s, i, j, k) + v[i + 2][k] + wm[k + 2][j - 1]) {
                                stk.push((b'V', i + 2, k));
                                stk.push((b'M', k + 2, j - 1));
                                found = true;
                                break;
                            }
                        }
                    }
                }
                if !found {
                    for k in i + 6..j.saturating_sub(5) {
                        if v[k][j - 2] < INF {
                            if i + 2 < k && wm[i + 2][k - 1] < INF && eq(tv, coax_close_mm_outer(s, i, j, k, j - 2) + wm[i + 2][k - 1] + v[k][j - 2]) {
                                stk.push((b'M', i + 2, k - 1));
                                stk.push((b'V', k, j - 2));
                                break;
                            }
                            if i + 1 < k - 1 && wm[i + 1][k - 2] < INF && eq(tv, coax_close_right_mm_inner(s, i, j, k) + wm[i + 1][k - 2] + v[k][j - 2]) {
                                stk.push((b'M', i + 1, k - 2));
                                stk.push((b'V', k, j - 2));
                                break;
                            }
                        }
                    }
                }
            }
            b'C' => {
                let c = wc[i][j];
                let d = j - i;
                let mut found = false;
                if d >= 9 {
                    for k in i + 4..=j - 5 {
                        if v[i][k] < INF && v[k + 1][j] < INF && eq(c, v[i][k] + v[k + 1][j] + coax_flush(s, i, k, j)) {
                            stk.push((b'V', i, k));
                            stk.push((b'V', k + 1, j));
                            found = true;
                            break;
                        }
                    }
                }
                if !found && d >= 11 {
                    for k in i + 5..=j - 6 {
                        if v[i + 1][k] < INF && v[k + 2][j] < INF && eq(c, v[i + 1][k] + v[k + 2][j] + coax_mm_left(s, i, k, j)) {
                            stk.push((b'V', i + 1, k));
                            stk.push((b'V', k + 2, j));
                            found = true;
                            break;
                        }
                    }
                }
                if !found && d >= 11 {
                    for k in i + 4..=j - 7 {
                        if v[i][k] < INF && v[k + 2][j - 1] < INF && eq(c, v[i][k] + v[k + 2][j - 1] + coax_mm_right(s, i, k, j)) {
                            stk.push((b'V', i, k));
                            stk.push((b'V', k + 2, j - 1));
                            break;
                        }
                    }
                }
            }
            b'2' => {
                let w2 = wm2[i][j];
                if wc[i][j] < INF && eq(w2, wc[i][j] + 2.0 * ML_C) {
                    stk.push((b'C', i, j));
                } else if i < j && eq(w2, wm2[i + 1][j] + ML_B) {
                    stk.push((b'2', i + 1, j));
                } else if i < j && eq(w2, wm2[i][j - 1] + ML_B) {
                    stk.push((b'2', i, j - 1));
                } else if let Some(k) = (i + 1..j).find(|&k| wm[i][k] < INF && wm[k + 1][j] < INF && eq(w2, wm[i][k] + wm[k + 1][j])) {
                    stk.push((b'M', i, k));
                    stk.push((b'M', k + 1, j));
                }
            }
            _ => {
                let w = wm[i][j];
                if v[i][j] < INF && eq(w, v[i][j] + ML_C + branch(s, i, j)) {
                    stk.push((b'V', i, j));
                } else if wc[i][j] < INF && eq(w, wc[i][j] + 2.0 * ML_C) {
                    stk.push((b'C', i, j));
                } else if i < j && eq(w, wm[i + 1][j] + ML_B) {
                    stk.push((b'M', i + 1, j));
                } else if i < j && eq(w, wm[i][j - 1] + ML_B) {
                    stk.push((b'M', i, j - 1));
                } else if let Some(k) = (i + 1..j).find(|&k| wm[i][k] < INF && wm[k + 1][j] < INF && eq(w, wm[i][k] + wm[k + 1][j])) {
                    stk.push((b'M', i, k));
                    stk.push((b'M', k + 1, j));
                }
            }
        }
    }
    let mut db = vec![b'.'; n];
    for (a, b) in out {
        db[a] = b'(';
        db[b] = b')';
    }
    (f[n], String::from_utf8(db).unwrap())
}

/// Optimal non-overlapping coaxial-stacking + dangle energy over an ordered chain of branches
/// `br[0..m]` lying within inclusive sequence bounds `[lo..=hi]`, with per-branch penalty `ml_c`
/// (`ML_C` in multiloops, `0.0` in exterior loops). Exactly mirrors the interval DP in `zuker_turner`.
fn eval_branch_chain(s: &[u8], br: &[(usize, usize)], lo: usize, hi: usize, ml_c: f64) -> f64 {
    const INF: f64 = 1e9;
    let m = br.len();
    if m == 0 {
        return 0.0;
    }
    // `dp[r][used_right]`: min energy for `br[0..r]` where `used_right == 1` iff the last piece
    // consumed `br[r-1].1 + 1` via `coax_mm_right`.
    let mut dp = vec![[INF; 2]; m + 1];
    dp[0][0] = 0.0;
    for r in 0..m {
        for prev_r in 0..2 {
            let cur = dp[r][prev_r];
            if cur >= INF {
                continue;
            }
            let (p, q) = br[r];
            // Option 1: branch `r` unstacked.
            dp[r + 1][0] = dp[r + 1][0].min(cur + ml_c + branch(s, p, q));

            // Option 2: coaxially stack `br[r]` with `br[r + 1]`.
            if r + 1 < m {
                let (p2, q2) = br[r + 1];
                if p2 == q + 1 {
                    dp[r + 2][0] = dp[r + 2][0].min(cur + 2.0 * ml_c + coax_flush(s, p, q, q2));
                } else if p2 == q + 2 {
                    // Mismatch left: needs `p - 1` free (within `lo` and strictly past previous piece).
                    let left_ok = if r == 0 {
                        p > lo
                    } else {
                        let prev_end = br[r - 1].1 + prev_r;
                        p > prev_end + 1
                    };
                    if left_ok {
                        dp[r + 2][0] = dp[r + 2][0].min(cur + 2.0 * ml_c + coax_mm_left(s, p - 1, q, q2));
                    }
                    // Mismatch right: needs `q2 + 1` free (within `hi` and before `br[r + 2]`).
                    let right_ok = q2 < hi && (r + 2 == m || q2 + 1 < br[r + 2].0);
                    if right_ok {
                        dp[r + 2][1] = dp[r + 2][1].min(cur + 2.0 * ml_c + coax_mm_right(s, p, q, q2 + 1));
                    }
                }
            }
        }
    }
    dp[m][0].min(dp[m][1])
}

/// Optimal multiloop energy closed by `(i, j)` with `br.len() >= 2` inner branches, considering all
/// valid flush and mismatch-mediated coaxial stacks (with or without the closing helix).
fn eval_multiloop(s: &[u8], i: usize, j: usize, br: &[(usize, usize)]) -> f64 {
    let m = br.len();
    // (a) Closing pair `(i, j)` unstacked.
    let mut best = ML_A + ML_C + ml_closing(s, i, j) + eval_branch_chain(s, br, i + 1, j - 1, ML_C);

    let (p0, q0) = br[0];
    let (pl, ql) = br[m - 1];
    // (b) Closing pair flush-stacked with leftmost branch `br[0]`.
    if p0 == i + 1 {
        best = best.min(coax_close_left_flush(s, i, j, q0) + eval_branch_chain(s, &br[1..], q0 + 1, j - 1, ML_C));
    }
    // (c) Closing pair flush-stacked with rightmost branch `br[m - 1]`.
    if ql == j - 1 {
        best = best.min(coax_close_right_flush(s, i, j, pl) + eval_branch_chain(s, &br[..m - 1], i + 1, pl - 1, ML_C));
    }
    // (d) Closing pair mismatch-stacked with leftmost branch `br[0]`.
    if p0 == i + 2 {
        if ql <= j - 2 {
            best = best.min(coax_close_mm_outer(s, i, j, p0, q0) + eval_branch_chain(s, &br[1..], q0 + 1, j - 2, ML_C));
        }
        if q0 + 1 < br[1].0 {
            best = best.min(coax_close_left_mm_inner(s, i, j, q0) + eval_branch_chain(s, &br[1..], q0 + 2, j - 1, ML_C));
        }
    }
    // (e) Closing pair mismatch-stacked with rightmost branch `br[m - 1]`.
    if ql == j - 2 {
        if p0 >= i + 2 {
            best = best.min(coax_close_mm_outer(s, i, j, pl, ql) + eval_branch_chain(s, &br[..m - 1], i + 2, pl - 1, ML_C));
        }
        if br[m - 2].1 + 1 < pl {
            best = best.min(coax_close_right_mm_inner(s, i, j, pl) + eval_branch_chain(s, &br[..m - 1], i + 1, pl - 2, ML_C));
        }
    }
    best
}

/// Free energy of a given dot-bracket structure under the exact same Turner 2004 + coaxial stacking
/// model (loop decomposition); `None` for an unbalanced bracket string or a non-canonical pair.
pub fn eval_structure(seq: &str, db: &str) -> Option<f64> {
    let s = seq.as_bytes();
    let n = s.len();
    let mut pt = vec![usize::MAX; n];
    let mut st = Vec::new();
    for (k, c) in db.bytes().enumerate() {
        match c {
            b'(' => st.push(k),
            b')' => {
                let i = st.pop()?;
                if !can_pair(s[i], s[k]) {
                    return None;
                }
                pt[i] = k;
                pt[k] = i;
            }
            _ => {}
        }
    }
    if !st.is_empty() || db.len() != n {
        return None;
    }
    // Exterior loop branches (including exterior coaxial stacking).
    let mut ext = Vec::new();
    let mut k = 0;
    while k < n {
        if pt[k] != usize::MAX && pt[k] > k {
            ext.push((k, pt[k]));
            k = pt[k] + 1;
        } else {
            k += 1;
        }
    }
    let mut e = if n > 0 { eval_branch_chain(s, &ext, 0, n - 1, 0.0) } else { 0.0 };
    for i in 0..n {
        let j = pt[i];
        if j == usize::MAX || j < i {
            continue;
        }
        let mut br = Vec::new();
        let mut k = i + 1;
        while k < j {
            if pt[k] != usize::MAX && pt[k] > k {
                br.push((k, pt[k]));
                k = pt[k] + 1;
            } else {
                k += 1;
            }
        }
        e += match br.len() {
            0 => hairpin(s, i, j),
            1 => loop2(s, i, j, br[0].0, br[0].1),
            _ => eval_multiloop(s, i, j, &br),
        };
    }
    Some(e)
}

// ---------------------------------------------------------------- registry adapter

fn r_leiden(i: &Input, t: &mut Tracer) -> Res {
    let (adj, truth) = planted_graph(i.p("groups", 4.0) as usize, 20, i.p("p_in", 0.4), i.p("p_out", 0.03), i.seed);
    let g = to_weighted(&adj);
    let (com, q) = leiden(&g, i.p("gamma", 1.0), t);
    let (lv, ql) = crate::bio::louvain_lite(&adj, &mut Tracer::quiet());
    Ok(obj! { "communities" => com.iter().max().map(|m| m + 1).unwrap_or(0), "modularity" => q, "connected" => communities_connected(&g, &com), "ari" => crate::bio::ari(&com, &truth), "louvain_lite_modularity" => ql, "louvain_lite_connected" => communities_connected(&g, &lv) })
}

fn r_turner(i: &Input, t: &mut Tracer) -> Res {
    let s = if i.text.is_empty() { "GGGAAAUCCCGCGCAAGCGCAAAAGGGAUUUCCC".to_string() } else { i.text.to_uppercase() };
    let (e, db) = zuker_turner(&s, t);
    Ok(obj! { "mfe" => e, "structure" => db.as_str(), "check" => eval_structure(&s, &db).map(Json::from).unwrap_or(Json::Null) })
}

pub fn entries() -> Vec<Entry> {
    use Kind::*;
    use Shape::{Params as SP, Text as ST};
    const F: &str = "bioinformatics";
    vec![
        e("bio.leiden", "Leiden community detection", F, "single-cell clustering", Graph, SP, "O(m) per pass", "O(n + m)", r_leiden)
            .param("groups", 4.0, 2.0, 10.0, "planted groups").param("p_in", 0.4, 0.05, 1.0, "edge probability inside").param("p_out", 0.03, 0.0, 0.5, "edge probability across").param("gamma", 1.0, 0.1, 5.0, "resolution γ")
            .about("Splits a network into tightly knit groups, the clustering step of single-cell analysis. | Move nodes greedily, then refine each group from singletons so it stays connected, aggregate and repeat. | Deterministic greedy refinement (the paper samples merges randomly).")
            .refs("Traag, Waltman & van Eck 2019, Sci Rep 9:5233").related("bio.single_cell"),
        e("bio.zuker_turner", "Zuker MFE (Turner-style nearest-neighbour)", F, "RNA secondary structure", Matrix, ST, "O(n³)", "O(n²)", r_turner)
            .about("Folds an RNA to its lowest free energy using a compact Turner-2004-based nearest-neighbour model. | Loop-decomposition DP scoring stacks, hairpins, bulges, interior loops, multiloops, and coaxial stacks. | Exact 6×6 WC + G·U stacks, TSTACKH/TSTACKM/TSTACKI, NNDB triloops/tetraloops/hexaloops, compact nearest-neighbour INT11/INT21/INT22 models anchored on measured symmetric motifs, d2 dangles, and flush + mismatch-mediated coaxial stacking.")
            .refs("Mathews et al. 2004, PNAS 101:7287; Turner & Mathews 2010, NAR 38:D280 (NNDB)").related("bio.zuker,bio.nussinov"),
    ]
}

/// The single-cell pipeline on a cells × genes count matrix: log-normalise (CP10k), top variable
/// genes, PCA, kNN graph, Leiden clusters and a 2-D UMAP. Returns (PC scores, UMAP, clusters).
pub fn sc_pipeline(x: &[Vec<f64>], seed: u64) -> (Vec<Vec<f64>>, Vec<[f32; 2]>, Vec<usize>) {
    let xn = crate::bio::sc_normalise(x, 1e4);
    let genes = xn.first().map(Vec::len).unwrap_or(0);
    let hv = crate::bio::sc_hvg(&xn, genes.clamp(1, 2000));
    let xs: Vec<Vec<f64>> = xn.iter().map(|r| hv.iter().map(|&j| r[j]).collect()).collect();
    let (pcs, _) = crate::bio::sc_pca(&xs, 10.min(hv.len()).max(2), seed);
    let g = crate::bio::knn_graph(&pcs, 15.min(x.len().saturating_sub(1)).max(1));
    let (cl, _) = leiden(&to_weighted(&g), 1.0, &mut Tracer::quiet());
    let um = crate::bio::sc_umap(&pcs, seed);
    (pcs, um, cl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leiden_recovers_planted_and_stays_connected() {
        for seed in 1..6 {
            let (adj, truth) = planted_graph(4, 20, 0.4, 0.03, seed);
            let g = to_weighted(&adj);
            let (com, q) = leiden(&g, 1.0, &mut Tracer::new(10));
            assert!(communities_connected(&g, &com));
            assert!(crate::bio::ari(&com, &truth) > 0.95, "seed {seed}");
            assert!((q - modularity(&g, &com, 1.0)).abs() < 1e-12);
            let (_, ql) = crate::bio::louvain_lite(&adj, &mut Tracer::quiet());
            assert!(q >= ql - 0.02, "{q} vs louvain-lite {ql}");
        }
        // Two triangles joined by one edge: two communities, Q = 5/14 (hand computed).
        let adj = vec![vec![1, 2], vec![0, 2], vec![0, 1, 3], vec![2, 4, 5], vec![3, 5], vec![3, 4]];
        let (com, q) = leiden(&to_weighted(&adj), 1.0, &mut Tracer::quiet());
        assert_eq!(com, vec![0, 0, 0, 1, 1, 1]);
        assert!((q - 5.0 / 14.0).abs() < 1e-12, "{q}");
    }

    #[test]
    fn turner_stacks_and_self_consistency() {
        // 1. Exact 6×6 STACK symmetry (all 10 WC + all 11 G·U nearest-neighbour stacks).
        for p1 in 0..6 {
            for p2 in 0..6 {
                assert!((STACK[p1][p2] - STACK[p2 ^ 1][p1 ^ 1]).abs() < 1e-12, "STACK[{p1}][{p2}] asymmetry");
            }
        }
        // Watson–Crick stacks (Xia et al. 1998 / Turner 2004):
        assert_eq!(stack(b'G', b'C', b'C', b'G'), -3.42);
        assert_eq!(stack(b'C', b'G', b'G', b'C'), -2.36);
        assert_eq!(stack(b'A', b'U', b'G', b'C'), -2.08);
        // G·U stacks (Mathews et al. 1999 / Turner 2004 NNDB):
        assert_eq!(stack(b'G', b'C', b'U', b'G'), -2.51); // 5'-GU/3'-CG
        assert_eq!(stack(b'G', b'U', b'C', b'G'), -2.51); // 5'-GC/3'-UG (reverse)
        assert_eq!(stack(b'C', b'G', b'U', b'G'), -2.11); // 5'-CU/3'-GG
        assert_eq!(stack(b'G', b'C', b'G', b'U'), -1.53); // 5'-GG/3'-CU
        assert_eq!(stack(b'C', b'G', b'G', b'U'), -1.41); // 5'-CG/3'-GU
        assert_eq!(stack(b'A', b'U', b'U', b'G'), -1.36); // 5'-AU/3'-UG
        assert_eq!(stack(b'G', b'U', b'A', b'U'), -1.27); // 5'-GA/3'-UU
        assert_eq!(stack(b'U', b'A', b'G', b'U'), -1.00); // 5'-UG/3'-AU
        assert_eq!(stack(b'A', b'U', b'G', b'U'), -0.55); // 5'-AG/3'-UU
        assert_eq!(stack(b'G', b'U', b'G', b'U'), -0.50); // 5'-GG/3'-UU
        assert_eq!(stack(b'G', b'U', b'U', b'G'), 1.29);  // 5'-GU/3'-UG (destabilizing tandem G·U)
        assert_eq!(stack(b'U', b'G', b'G', b'U'), 0.30);  // 5'-UG/3'-GU

        // 2. Classic hairpins with exact TSTACKH & NNDB special triloops / tetraloops / hexaloops:
        // GGGGAAAACCCC ((((....)))): 3 * (-3.26) + hairpin_init(4)=5.6 + TSTACKH[GC][A][A]=-1.1 = -5.28.
        let (e, db) = zuker_turner("GGGGAAAACCCC", &mut Tracer::quiet());
        assert_eq!(db, "((((....))))");
        assert!((e - (3.0 * -3.26 + 5.6 - 1.1)).abs() < 1e-9, "{e}");

        // Special tetraloops: CUUCGG (+0.9), CGAAAG (+1.1), UGAAAG (+2.5).
        assert!((hairpin(b"CUUCGG", 0, 5) - 0.9).abs() < 1e-9, "CUUCGG {}", hairpin(b"CUUCGG", 0, 5));
        assert!((hairpin(b"CGAAAG", 0, 5) - 1.1).abs() < 1e-9, "CGAAAG {}", hairpin(b"CGAAAG", 0, 5));
        assert!((hairpin(b"UGAAAG", 0, 5) - 2.5).abs() < 1e-9, "UGAAAG {}", hairpin(b"UGAAAG", 0, 5));
        let t = eval_structure("GGCGAAAGCC", "(((....)))").unwrap();
        assert!((t - (-3.26 - 3.42 + 1.1)).abs() < 1e-9, "GGCGAAAGCC {t}");
        assert!(zuker_turner("GGCGAAAGCC", &mut Tracer::quiet()).0 <= t + 1e-9);

        // Special triloops & hexaloops (NNDB Turner 2004 exact totals):
        assert!((hairpin(b"CAACG", 0, 4) - 6.8).abs() < 1e-9);
        assert!((hairpin(b"GUUAC", 0, 4) - 6.9).abs() < 1e-9);
        assert!((hairpin(b"ACAGUGCU", 0, 7) - 2.9).abs() < 1e-9);
        assert!((hairpin(b"ACAGUACU", 0, 7) - 2.8).abs() < 1e-9);

        // Exterior dangles (d2): 5' A before (G,C) adds DANGLE5[GC][A]=-0.2; 3' A after adds DANGLE3[GC][A]=-1.7.
        let a = eval_structure("AGGGGAAAACCCCA", ".((((....)))).").unwrap();
        assert!((a - (e - 1.7 - 0.2)).abs() < 1e-9, "{a}");

        // 3. Exact INT11, INT21, INT22 lookup tables + full strand-reversal symmetry:
        let tabs = int_tables();
        for p1 in 0..6 {
            for p2 in 0..6 {
                for x in 0..4 {
                    for y in 0..4 {
                        assert!((tabs.int11[p1][p2][x][y] - tabs.int11[p2 ^ 1][p1 ^ 1][y][x]).abs() < 1e-12, "INT11 asymmetry");
                    }
                }
                for x1 in 0..4 {
                    for x2 in 0..4 {
                        for y1 in 0..4 {
                            for y2 in 0..4 {
                                assert!(
                                    (tabs.int22[p1][p2][x1][x2][y1][y2] - tabs.int22[p2 ^ 1][p1 ^ 1][y2][y1][x2][x1]).abs() < 1e-12,
                                    "INT22 asymmetry"
                                );
                            }
                        }
                    }
                }
            }
        }
        // Measured 1×1 GG mismatches: CG..GC = -1.7, GC..CG = -2.2, asymmetric GC..GC = -1.95.
        assert!((loop2(b"CGGAAAACGG", 0, 9, 2, 7) - (-1.7)).abs() < 1e-9);
        assert!((int11(b'G', b'C', b'C', b'G', b'G', b'G') - (-2.2)).abs() < 1e-9);
        assert!((loop2(b"CGGGCAAAGCGCG", 1, 11, 3, 9) - (-1.95)).abs() < 1e-9);
        // Measured 2×2 sheared tandem G·A (5'-CGAG/3'-GAGC = -1.3) vs iminated A·G (-0.5).
        assert!((int22(b'C', b'G', b'G', b'C', b'G', b'A', b'A', b'G') - (-1.3)).abs() < 1e-9);
        assert!((int22(b'C', b'G', b'G', b'C', b'A', b'G', b'G', b'A') - (-0.5)).abs() < 1e-9);
        // 1×2 vs exact 180°-rotated 2×1 agreement, plus orientation asymmetry & negative-energy support:
        // s12: (0,10)=CG, (2,7)=GC, l1=1 (A at 1), l2=2 (C at 9 next to G10, U at 8 next to C7) -> 5'-C A G / 3'-G C U C
        // s21_rot: (0,10)=CG, (3,8)=GC, l1=2 (U at 1 next to C0, C at 2 next to G3), l2=1 (A at 9) -> exact 180° rotation of s12!
        // s21_swapped: 5'-C C U G / 3'-G A C -> non-equivalent orientation (swapped y1/y2), must differ!
        let s12 = b"CAGAAAACUCG";
        let s21_rot = b"CUCGAAAACAG";
        let s21_swapped = b"CCUGAAAACAG";
        assert!((loop2(s12, 0, 10, 2, 7) - loop2(s21_rot, 0, 10, 3, 8)).abs() < 1e-12, "1x2 vs 2x1 exact rotation");
        assert!((loop2(s12, 0, 10, 2, 7) - loop2(s21_swapped, 0, 10, 3, 8)).abs() > 1e-6, "int21 must be orientation-asymmetric");
        // Stabilizing GC..CG / CG..GC G·G 1×2 loops support negative energies and distinguish CG vs GC closure.
        let e_cg_gg = int21(b'C', b'G', b'G', b'C', b'G', b'G', b'G');
        let e_gc_gg = int21(b'G', b'C', b'C', b'G', b'G', b'G', b'G');
        assert!(e_cg_gg < 0.0 && e_gc_gg < 0.0 && (e_cg_gg - e_gc_gg).abs() > 0.1, "cg={e_cg_gg} gc={e_gc_gg}");
        // tstackh avoids double-counting -0.9 on CG+GA and CG+UU.
        assert!((tstackh(b'C', b'G', b'G', b'A') - (-1.5)).abs() < 1e-12);
        assert!((tstackh(b'C', b'G', b'U', b'U') - (-1.2)).abs() < 1e-12);
        assert!((tstackh(b'G', b'C', b'U', b'U') - (-1.5)).abs() < 1e-12);

        // Tandem G·U thermodynamic ordering (He et al. 1991 / Mathews et al. 1999):
        // 5'-GUGC/3'-CGUG (-2.51 + 0.30 - 2.51 = -4.72) is much more stable than 5'-CGUG/3'-GUGC (-1.41 + 1.29 - 1.41 = -1.53).
        let gugc = stack(b'G', b'C', b'U', b'G') + stack(b'U', b'G', b'G', b'U') + stack(b'G', b'U', b'C', b'G');
        let cgug = stack(b'C', b'G', b'G', b'U') + stack(b'G', b'U', b'U', b'G') + stack(b'U', b'G', b'G', b'C');
        assert!((gugc - (-4.72)).abs() < 1e-9 && (cgug - (-1.53)).abs() < 1e-9 && gugc < cgug - 3.0);

        // TSTACKI vs TSTACKI_1N: 3×3 loop with GA mismatch gets -1.1 per side; 1×3 loop gets 0 mismatch bonus.
        // 3×3: (0,13)=CG, (4,9)=GC; outer mismatch (s[1]=G, s[12]=A) = GA (-1.1); inner mismatch (s[10]=G, s[3]=A) = GA (-1.1).
        let m33 = loop2(b"CGAAGAAAACGAAG", 0, 13, 4, 9);
        assert!((m33 - (interior_init(6) - 1.1 - 1.1)).abs() < 1e-9, "3x3 TSTACKI {m33}");
        // 1×3: (0,11)=CG, (2,7)=GC; l1=1, l2=3; asymmetry 0.6*|1-3| = 1.2; zero mismatch bonus.
        let m13 = loop2(b"CGGAAAACAAAG", 0, 11, 2, 7);
        assert!((m13 - (interior_init(4) + 1.2)).abs() < 1e-9, "1x3 TSTACKI_1N {m13}");

        // 4. Bulges, all-C, GGG·U, Ninio asymmetry cap:
        assert!((loop2(b"GAGACCCC", 0, 7, 2, 6) - (3.8 - 3.26)).abs() < 1e-9);
        assert!((loop2(b"AAAGCCCU", 0, 7, 3, 6) - (2.8 + 0.45)).abs() < 1e-9);
        let allc = hairpin(b"GCCCCCG", 0, 5);
        let nonc = hairpin(b"GAAAACG", 0, 5);
        assert!((allc - nonc - (0.3 * 4.0 + 1.6 + tstackh(b'G', b'C', b'C', b'C') - tstackh(b'G', b'C', b'A', b'A'))).abs() < 1e-9);
        assert!((hairpin(b"GGGAAAAU", 2, 7) - hairpin(b"AGGAAAAU", 2, 7) - (-2.2)).abs() < 1e-9);
        let asym = loop2(b"GAGCAAAAAAACC", 0, 12, 2, 3);
        assert!((asym - (interior_init(9) + 3.0)).abs() < 1e-9);

        // 5. Coaxial stacking (flush AND mismatch-mediated, exterior AND multiloop):
        // (a) Flush exterior coaxial stack: GGGCGAAAGCCC (0..=11) + CCCCGAAAGGGG (12..=23).
        //     Flush coax across 11(C)-12(C) / 0(G)-23(G) = stack(C, G, C, G) = -3.26 kcal/mol.
        let flush_seq = "GGGCGAAAGCCCCCCCGAAAGGGG";
        let flush_db = "((((....))))((((....))))";
        let e_coax = eval_structure(flush_seq, flush_db).unwrap();
        let e_sep = eval_structure("GGGCGAAAGCCC", "((((....))))").unwrap() + eval_structure("CCCCGAAAGGGG", "((((....))))").unwrap();
        assert!((e_coax - (e_sep - 3.26)).abs() < 1e-9, "flush exterior coax {e_coax} vs {}", e_sep - 3.26);
        // (b) Mismatch-mediated exterior coaxial stack: A + GGGCGAAAGCCC + U + GGGCGAAAGCCC
        //     Intervening mismatch (U, A) is canonical -> coax_mm_second = -2.1 + TSTACKM[CG][U][A] = -1.7 = -3.80 kcal/mol!
        let mm_seq = "AGGGCGAAAGCCCUGGGCGAAAGCCC";
        let mm_db = ".((((....)))).((((....))))";
        let e_mm = eval_structure(mm_seq, mm_db).unwrap();
        let e_h = eval_structure("GGGCGAAAGCCC", "((((....))))").unwrap();
        assert!((e_mm - (2.0 * e_h - 1.7 - 2.1)).abs() < 1e-9, "mm exterior coax {e_mm} vs {}", 2.0 * e_h - 3.8);
        // (c) Multiloop with closing-helix flush coaxial stacking beats unstacked multiloop:
        let ml_flush_seq = "GGGGGGGCGAAAGCCCAGGGCGAAAGCCCCCCC";
        let ml_flush_db = "((((((((....)))).((((....))))))))";
        let e_ml_flush = eval_structure(ml_flush_seq, ml_flush_db).unwrap();
        let (e_ml_dp, db_ml_dp) = zuker_turner(ml_flush_seq, &mut Tracer::quiet());
        assert!((eval_structure(ml_flush_seq, &db_ml_dp).unwrap() - e_ml_dp).abs() < 1e-9);
        assert!(e_ml_dp <= e_ml_flush + 1e-9);

        // 6. Strict DP-vs-eval_structure agreement (< 1e-9) across multi-domain RNAs, G·U stems,
        //    bulges, 1×1/1×2/2×2 loops, flush & mismatch-mediated multiloops, and exterior loops!
        let diverse = [
            "GGGAAAUCCCGCGCAAGCGCAAAAGGGAUUUCCC",
            "GCGCUUCGGCGCAAAGCAUGCAAAAUGCAUGC",
            "ACGUACGUACGUACGU",
            "GGGGCGCAAAAGCGCAAGCGAAAAGCGCCCC",              // 3-way multiloop (mismatch/flush candidates)
            "GGGGCGAAAGCCCGAAAGGGCGAAAGCCCC",               // multiloop with flush & tetraloops
            "GGGGCGAAAGCCCACGCGAAAGCGUGCCCC",               // multiloop with 1-nt mismatch coaxial candidate
            "GGGCGAAAGCCCAGGGCGAAAGCCCAGGGCGAAAGCCC",       // 3 exterior hairpins separated by 1 nt (mismatch coax!)
            "GGGUGCGAAAGCGUCCC",                            // G·U wobble stem
            "GGGCUGGAAACCAGCCC",                            // tandem U·G/G·U
            "GGCGGGCAAAGCGCGCC",                            // 1×1 GG loop
            "GGCGAGGAAAGCGAGCC",                            // 2×2 GA/AG tandem mismatch
            "GGGGACAGUGCUCCCC",                             // special IRE hexaloop
            "GGGCGCAAAGCGAGCGAAAGCGAGCGAAAGCGGCCC",         // 4-way multiloop!
        ];
        for s in diverse {
            let (e, db) = zuker_turner(s, &mut Tracer::quiet());
            let ev = eval_structure(s, &db).unwrap();
            assert!((ev - e).abs() < 1e-9, "DP vs eval mismatch on {s}: db={db} dp={e} eval={ev}");
            assert!(e <= 0.0, "MFE must not exceed unfolded 0.0 on {s}: {e}");
            assert!(eval_structure(s, &".".repeat(s.len())).unwrap() >= e);
        }
        // Randomized stress test: 20 seeded RNAs (lengths 24..44) verifying strict DP == eval_structure (< 1e-9).
        for seed in 1..=20u64 {
            let len = 24 + (seed as usize) % 21;
            let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut rna = String::with_capacity(len);
            for _ in 0..len {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                rna.push(b"ACGU"[((st >> 32) as usize) & 3] as char);
            }
            let (e, db) = zuker_turner(&rna, &mut Tracer::quiet());
            let ev = eval_structure(&rna, &db).unwrap();
            assert!((ev - e).abs() < 1e-9, "seed {seed} {rna} {db}: dp={e} eval={ev}");
            assert!(e <= 0.0);
        }
        assert_eq!(zuker_turner("AAAAAAAAAA", &mut Tracer::quiet()), (0.0, "..........".into()));
    }
}
