//! RNA folding: the DNA is transcribed and the RNA's secondary structure is found with
//! Nussinov's dynamic program, which looks for the largest number of base pairs (G–C, A–U and
//! the G–U wobble) that can be made without crossing. It is not an energy model: no stacking
//! energies are used, and the notes say so.

use super::{base_color, mark, step, Chart, Group, Param, Params, Process, Shape};
use crate::bio5::{to_rna, Run};
use modeldive_core::{obj, Json};

pub struct RnaFold;

const PARAMS: &[Param] = &[Param::whole("loop", mark("Smallest loop"), "RNA folding only: the fewest unpaired bases a hairpin loop must have (3 in real RNA).", 3.0, 0.0, 6.0)];

/// How many letters of a strand are drawn.
const SHOWN: usize = 100;
/// How many bases the folded shape draws.
const SHAPE: usize = 200;
/// The table is drawn with at most this many cells a side.
const SIDE: usize = 22;

/// Whether two RNA bases pair: Watson–Crick or the G–U wobble.
pub fn can_pair(a: u8, b: u8) -> bool {
    matches!((a, b), (b'G', b'C') | (b'C', b'G') | (b'A', b'U') | (b'U', b'A') | (b'G', b'U') | (b'U', b'G'))
}

/// What the dynamic program found.
pub struct Fold {
    pub n: usize,
    /// `table[i * n + j]`: the most pairs the stretch i..=j can make.
    pub table: Vec<u16>,
    /// The partner of each base.
    pub pair: Vec<Option<usize>>,
    /// The cells the traceback went through.
    pub visited: Vec<(usize, usize)>,
}

impl Fold {
    pub fn at(&self, i: usize, j: usize) -> u16 {
        if i < self.n && j < self.n && i <= j { self.table[i * self.n + j] } else { 0 }
    }
    pub fn pairs(&self) -> usize {
        self.pair.iter().flatten().count() / 2
    }
    pub fn dot_bracket(&self) -> String {
        self.pair.iter().enumerate().map(|(i, p)| match p {
            Some(j) if *j > i => '(',
            Some(_) => ')',
            None => '.',
        }).collect()
    }
}

/// Nussinov: the most base pairs without crossings, a hairpin loop holding at least `min_loop` bases.
pub fn nussinov(rna: &[u8], min_loop: usize) -> Fold {
    let n = rna.len();
    let mut t = vec![0u16; n * n];
    let gain = |t: &[u16], i: usize, k: usize, j: usize| -> u16 {
        let left = if k > i { t[i * n + k - 1] } else { 0 };
        let inner = if k + 1 < j { t[(k + 1) * n + j - 1] } else { 0 };
        left + inner + 1
    };
    for d in (min_loop + 1)..n {
        for i in 0..n - d {
            let j = i + d;
            let mut best = t[i * n + j - 1];
            for k in i..j - min_loop {
                if can_pair(rna[k], rna[j]) {
                    best = best.max(gain(&t, i, k, j));
                }
            }
            t[i * n + j] = best;
        }
    }
    let mut pair = vec![None; n];
    let mut visited = Vec::new();
    let mut stack = if n > 1 { vec![(0usize, n - 1)] } else { Vec::new() };
    while let Some((i, j)) = stack.pop() {
        if j <= i {
            continue;
        }
        visited.push((i, j));
        let v = t[i * n + j];
        if v == 0 {
            continue;
        }
        if v == t[i * n + j - 1] {
            stack.push((i, j - 1));
            continue;
        }
        for k in i..j.saturating_sub(min_loop) {
            if can_pair(rna[k], rna[j]) && gain(&t, i, k, j) == v {
                pair[k] = Some(j);
                pair[j] = Some(k);
                if k > i {
                    stack.push((i, k - 1));
                }
                if k + 1 < j {
                    stack.push((k + 1, j - 1));
                }
                break;
            }
        }
    }
    Fold { n, table: t, pair, visited }
}

/// A stem: `len` stacked pairs, the outermost joining `from` and `to` (0-based). `hairpin` is
/// the number of loop bases when nothing inside it is paired.
pub struct Stem {
    pub from: usize,
    pub to: usize,
    pub len: usize,
    pub hairpin: Option<usize>,
}

pub fn stems(pair: &[Option<usize>]) -> Vec<Stem> {
    let mut out = Vec::new();
    for i in 0..pair.len() {
        let Some(j) = pair[i] else { continue };
        if j < i || (i > 0 && pair[i - 1] == Some(j + 1)) {
            continue;
        }
        let mut len = 1;
        while i + len < j - len && pair[i + len] == Some(j - len) {
            len += 1;
        }
        let (a, b) = (i + len - 1, j + 1 - len);
        let inside = &pair[a + 1..b];
        out.push(Stem { from: i, to: j, len, hairpin: inside.iter().all(|p| p.is_none()).then_some(inside.len()) });
    }
    out
}

/// A simple drawing of the fold: every loop is a regular polygon, so that stacked pairs make a
/// ladder and loops make rings. Returns one point per base, in arbitrary units.
pub fn layout(pair: &[Option<usize>]) -> Vec<(f64, f64)> {
    let n = pair.len();
    let mut pos = vec![(0.0, 0.0); n];
    let mut stack: Vec<(isize, isize, (f64, f64), (f64, f64))> = vec![(-1, n as isize, (-0.5, 0.0), (0.5, 0.0))];
    while let Some((i, j, pi, pj)) = stack.pop() {
        let mut members: Vec<usize> = Vec::new();
        let mut k = i + 1;
        while k < j {
            let ku = k as usize;
            match pair[ku] {
                Some(p) if p > ku && (p as isize) < j => {
                    members.push(ku);
                    members.push(p);
                    k = p as isize + 1;
                }
                _ => {
                    members.push(ku);
                    k += 1;
                }
            }
        }
        if members.is_empty() {
            continue;
        }
        let m = members.len() + 2;
        let (ux, uy) = (pj.0 - pi.0, pj.1 - pi.1);
        let w = (ux * ux + uy * uy).sqrt().max(1e-9);
        let (ux, uy) = (ux / w, uy / w);
        let half = std::f64::consts::PI / m as f64;
        let r = w / (2.0 * half.sin());
        let (cx, cy) = ((pi.0 + pj.0) / 2.0 - uy * r * half.cos(), (pi.1 + pj.1) / 2.0 + ux * r * half.cos());
        let a0 = (pi.1 - cy).atan2(pi.0 - cx);
        for (t, &b) in members.iter().enumerate() {
            let a = a0 - (t + 1) as f64 * 2.0 * half;
            pos[b] = (cx + r * a.cos(), cy + r * a.sin());
        }
        let mut t = 0;
        while t < members.len() {
            let b = members[t];
            if let Some(p) = pair[b] {
                if p > b && members.get(t + 1) == Some(&p) {
                    stack.push((b as isize, p as isize, pos[b], pos[p]));
                    t += 2;
                    continue;
                }
            }
            t += 1;
        }
    }
    pos
}

fn sample(n: usize) -> Vec<usize> {
    if n <= SIDE { (0..n).collect() } else { (0..SIDE).map(|t| t * (n - 1) / (SIDE - 1)).collect() }
}

fn ramp(t: f64, lo: [u8; 3], hi: [u8; 3]) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [0, 1, 2].map(|k| (lo[k] as f64 + (hi[k] as f64 - lo[k] as f64) * t) as u8)
}

fn shown(s: &str) -> String {
    s.chars().take(SHOWN).collect()
}

fn strand(rna: &str) -> Shape {
    let n = rna.len();
    let info = if n > SHOWN { format!("The RNA, 5' to 3': the first {SHOWN} of its {n} bases are drawn.") } else { format!("The RNA, 5' to 3', {n} bases.") };
    Shape::strand("r", shown(rna), 0.85, info)
}

/// The table, filled up to stretches `limit` bases apart; the traceback's cells are lit when `path`.
fn table(f: &Fold, limit: usize, path: bool) -> Vec<Shape> {
    let idx = sample(f.n);
    let m = idx.len();
    let top = f.at(0, f.n.saturating_sub(1)).max(1) as f64;
    let cell = 1.24 / m.max(1) as f32;
    let near = |i: usize| if f.n <= SIDE { i } else { (i * (SIDE - 1) + (f.n - 1) / 2) / (f.n - 1) };
    let lit: std::collections::HashSet<(usize, usize)> = if path { f.visited.iter().map(|&(i, j)| (near(i), near(j))).collect() } else { Default::default() };
    let mut out = Vec::new();
    for (a, &i) in idx.iter().enumerate() {
        for (b, &j) in idx.iter().enumerate().skip(a) {
            let done = j - i <= limit;
            let v = f.at(i, j);
            let on = lit.contains(&(a, b));
            let color = if on { [240, 110, 110] } else if done { ramp(v as f64 / top, [40, 52, 86], [250, 200, 90]) } else { [44, 47, 56] };
            let info = if done { format!("Bases {} to {}: at most {v} pairs{}.", i + 1, j + 1, if on { ", on the way back" } else { "" }) } else { format!("Bases {} to {}: not filled yet.", i + 1, j + 1) };
            let mut s = Shape::block(format!("t{a}_{b}"), -0.62 + cell * (b as f32 + 0.5), 0.6 - cell * (a as f32 + 0.5), cell * 0.45, cell * 0.45, color).info(info);
            if done && f.n <= SIDE {
                s = s.label(v.to_string());
            }
            out.push(if on { s.z(0.04) } else { s });
        }
    }
    out
}

fn pair_color(a: u8, b: u8) -> [u8; 3] {
    match (a, b) {
        (b'G', b'C') | (b'C', b'G') => [100, 160, 250],
        (b'A', b'U') | (b'U', b'A') => [90, 200, 120],
        _ => [250, 200, 90],
    }
}

/// The folded shape as dots, the backbone and the pairs as links.
fn shape(rna: &[u8], pair: &[Option<usize>]) -> Vec<Shape> {
    let n = rna.len().min(SHAPE);
    let cut: Vec<Option<usize>> = pair[..n].iter().map(|p| p.filter(|&j| j < n)).collect();
    let pos = layout(&cut);
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for &(x, y) in &pos {
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    let scale = (1.8 / (x1 - x0).max(1e-6)).min(1.5 / (y1 - y0).max(1e-6)).min(0.12);
    let r = (scale * 0.32).clamp(0.006, 0.035) as f32;
    let mut out = Vec::new();
    for (k, &(x, y)) in pos.iter().enumerate() {
        let c = rna[k] as char;
        let info = match cut[k] {
            Some(j) => format!("Base {}, {c}, paired with base {} ({}).", k + 1, j + 1, rna[j] as char),
            None => format!("Base {}, {c}, not paired.", k + 1),
        };
        let (px, py) = ((x - (x0 + x1) / 2.0) * scale, (y - (y0 + y1) / 2.0) * scale - 0.15);
        out.push(Shape::dot(format!("n{k}"), px as f32, py as f32, r, base_color(c)).label(c.to_string()).info(info));
    }
    for k in 1..n {
        out.push(Shape::link(format!("bb{k}"), format!("n{}", k - 1), format!("n{k}"), [120, 126, 140]));
    }
    for (i, p) in cut.iter().enumerate() {
        if let Some(j) = p.filter(|&j| j > i) {
            out.push(Shape::link(format!("p{i}"), format!("n{i}"), format!("n{j}"), pair_color(rna[i], rna[j])));
        }
    }
    out
}

/// The pairs as links over the drawn strand.
fn arcs(rna: &[u8], pair: &[Option<usize>]) -> Vec<Shape> {
    let mut out = Vec::new();
    for (i, p) in pair.iter().enumerate().take(SHOWN) {
        if let Some(j) = p.filter(|&j| j > i && j < SHOWN) {
            out.push(Shape::link(format!("p{i}"), format!("r{i}"), format!("r{j}"), pair_color(rna[i], rna[j])));
        }
    }
    out
}

impl Process for RnaFold {
    fn key(&self) -> &'static str {
        "rna_fold"
    }
    fn name(&self) -> &'static str {
        mark("RNA folding")
    }
    fn about(&self) -> &'static str {
        mark("The RNA copy folds back on itself: a table finds the largest set of base pairs, and the stems and loops they make.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "ATGGCGCGATCTTTTGATCGCGCCTAAGGACTCGTGAAAACGAGTCCAA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let min_loop = params.whole(self, "loop").min(6);
        let rna = to_rna(dna);
        let b = rna.as_bytes();
        let n = b.len();
        let f = nussinov(b, min_loop);
        let pairs = f.pairs();
        let structure = f.dot_bracket();
        let by_span: Vec<u16> = (0..n).map(|d| (0..n - d).map(|i| f.at(i, i + d)).max().unwrap_or(0)).collect();
        let chart = |at: usize| Chart {
            title: "Most pairs in any stretch".into(),
            x: "length of the stretch (bases)".into(),
            y: "pairs".into(),
            lines: vec![("most pairs".into(), [250, 200, 90], by_span.iter().enumerate().map(|(d, v)| ((d + 1) as f64, *v as f64)).collect())],
            points: Vec::new(),
            mark: Some((at + 1) as f64),
        };
        let cut = if n > SIDE { format!(" The table has {n} × {n} cells; the picture shows {SIDE} × {SIDE} of them, evenly picked.") } else { String::new() };
        let mut steps = Vec::new();

        steps.push(
            step("transcribe", format!("The DNA is copied into RNA: the same {n} letters, with U where the DNA has T. Unlike DNA, the RNA is a single strand, so it is free to fold back and pair with itself."))
                .a(dna)
                .b(rna.clone())
                .sketch(vec![Shape::strand("d", shown(dna), 0.5, "The DNA that is copied (its first letters when it is long)."), strand(&rna).from(-1.0, 0.0), Shape::text("title", 0.0, 0.2, "DNA above, its RNA copy below").info("T becomes U; everything else stays.")]),
        );

        let possible = (0..n).flat_map(|i| (i + min_loop + 1..n).map(move |j| (i, j))).filter(|&(i, j)| can_pair(b[i], b[j])).count();
        let short = if n < min_loop + 2 { format!(" This RNA has only {n} bases, and a pair needs at least {} with a loop of {min_loop}, so nothing can pair: give a longer sequence.", min_loop + 2) } else { String::new() };
        steps.push(
            step("rules", format!("Which bases may pair: G with C, A with U, and the weaker G with U (the wobble). A hairpin cannot turn on the spot, so at least {min_loop} bases must lie between the two partners. Under these rules {possible} pairs of positions could pair; the task is to pick as many as possible that do not cross.{short}"))
                .a(rna.clone())
                .sketch(vec![strand(&rna), Shape::text("title", 0.0, 0.3, "G–C   A–U   G–U").info("The three pairs RNA makes. G–U is the wobble pair.")]),
        );

        let last = n.saturating_sub(1);
        let mut limits: Vec<usize> = (1..=4).map(|q| last * q / 4).collect();
        limits.dedup();
        for (q, &lim) in limits.iter().enumerate() {
            let from = if q == 0 { 0 } else { limits[q - 1] + 1 };
            let note = format!(
                "The table (Nussinov's method), part {} of {}: each cell holds the most pairs a stretch of the RNA can make, and it is filled from short stretches to long ones, diagonal by diagonal, because a long stretch is solved from the shorter ones inside it. Stretches of {} to {} bases are done; the best of them holds {} pairs.{cut}",
                q + 1,
                limits.len(),
                from + 1,
                lim + 1,
                by_span.get(lim).copied().unwrap_or(0)
            );
            let mut sk = table(&f, lim, false);
            sk.push(strand(&rna));
            steps.push(step("table", note).at(lim).a(rna.clone()).nums(vec![lim as f64 + 1.0]).sketch(sk).chart(chart(lim)));
        }

        let mut sk = table(&f, last, true);
        sk.push(strand(&rna));
        steps.push(
            step("traceback", format!("The top right cell is the answer for the whole RNA: {pairs} pairs. To learn which pairs, the table is walked back from that cell: at each cell, either the last base is left unpaired or it pairs with the base that explains the number. The walk visits {} cells (lit).", f.visited.len()))
                .a(rna.clone())
                .b(structure.clone())
                .nums(vec![pairs as f64])
                .sketch(sk)
                .chart(chart(last)),
        );

        let (mut gc, mut au, mut gu) = (0, 0, 0);
        for (i, p) in f.pair.iter().enumerate() {
            if let Some(j) = p.filter(|&j| j > i) {
                match (b[i], b[j]) {
                    (b'G', b'C') | (b'C', b'G') => gc += 1,
                    (b'A', b'U') | (b'U', b'A') => au += 1,
                    _ => gu += 1,
                }
            }
        }
        let mut sk = vec![strand(&rna), Shape::text("title", 0.0, 0.4, shown(&structure)).info("The fold in dot-bracket writing: a bracket pair is a base pair, a dot is an unpaired base.")];
        sk.extend(arcs(b, &f.pair));
        steps.push(
            step("pairs", format!("The pairs found: {pairs} in all, {gc} G–C, {au} A–U and {gu} G–U. Written in dot-bracket form, where matching brackets are partners and dots are unpaired bases: {structure}"))
                .a(rna.clone())
                .b(structure.clone())
                .nums(vec![pairs as f64, gc as f64, au as f64, gu as f64])
                .sketch(sk),
        );

        let st = stems(&f.pair);
        let listed: Vec<String> = st
            .iter()
            .take(6)
            .map(|s| match s.hairpin {
                Some(l) => format!("bases {}–{}, {} pair{} deep, around a hairpin loop of {l}", s.from + 1, s.to + 1, s.len, if s.len == 1 { "" } else { "s" }),
                None => format!("bases {}–{}, {} pair{} deep, enclosing further stems", s.from + 1, s.to + 1, s.len, if s.len == 1 { "" } else { "s" }),
            })
            .collect();
        let hairpins = st.iter().filter(|s| s.hairpin.is_some()).count();
        let stem_note = if st.is_empty() {
            "No stem was found: no two bases of this RNA can pair under the rules.".to_string()
        } else {
            format!("Pairs that lie one inside the next make a stem, a short double helix; what a stem encloses is a loop. There are {} stems, {hairpins} of them closing a hairpin loop: {}{}.", st.len(), listed.join("; "), if st.len() > 6 { "; and more" } else { "" })
        };
        let shape_cut = if n > SHAPE { format!(" The picture shows the first {SHAPE} bases with the pairs among them.") } else { String::new() };
        let mut sk = shape(b, &f.pair);
        sk.push(Shape::text("title", 0.0, 0.92, format!("{} stems, {pairs} pairs", st.len())).info("Stems are drawn as ladders, loops as rings."));
        steps.push(step("stems", format!("{stem_note}{shape_cut}")).a(rna.clone()).b(structure.clone()).nums(vec![st.len() as f64, hairpins as f64]).sketch(sk.clone()));

        steps.push(
            step("done", format!("The fold with the most pairs: {structure} ({pairs} pairs over {n} bases). This is the answer of the pair-counting method only. It treats every pair as worth the same and may tie between several folds; real folding programs weigh stacked pairs and loops by measured energies, which this view does not do, so take the picture as the idea of folding, not as a prediction."))
                .a(rna.clone())
                .b(structure.clone())
                .nums(vec![pairs as f64])
                .sketch(sk)
                .chart(chart(last)),
        );

        let out = obj! {
            "rna" => rna.as_str(),
            "structure" => structure.as_str(),
            "method" => "Nussinov (most base pairs, no energies)",
            "min_loop" => min_loop,
            "pairs" => pairs,
            "gc_pairs" => gc,
            "au_pairs" => au,
            "gu_pairs" => gu,
            "stems" => Json::Array(st.iter().map(|s| obj! { "from" => s.from + 1, "to" => s.to + 1, "pairs" => s.len, "hairpin_loop" => s.hairpin.map_or(Json::Null, Json::from) }).collect()),
        };
        Run { process: "rna_fold".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_hairpin() {
        let f = nussinov(b"GGGAAACCC", 3);
        assert_eq!(f.pairs(), 3);
        assert_eq!(f.dot_bracket(), "(((...)))");
        let s = stems(&f.pair);
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].from, s[0].to, s[0].len, s[0].hairpin), (0, 8, 3, Some(3)));
    }

    #[test]
    fn the_loop_rule_and_the_wobble() {
        // With a loop of 4 the innermost pair of GGGAAACCC cannot form.
        assert_eq!(nussinov(b"GGGAAACCC", 4).pairs(), 2);
        // No loop needed: GC pairs at once.
        assert_eq!(nussinov(b"GC", 0).dot_bracket(), "()");
        assert_eq!(nussinov(b"GC", 3).pairs(), 0);
        // G–U counts, A–C does not.
        assert_eq!(nussinov(b"GAAAU", 3).pairs(), 1);
        assert_eq!(nussinov(b"AAAAC", 3).pairs(), 0);
        // Two hairpins side by side: 2 + 2 pairs.
        let f = nussinov(b"GGAAACCGGAAACC", 3);
        assert_eq!(f.pairs(), 4);
        assert_eq!(f.dot_bracket(), "((...))((...))");
    }

    #[test]
    fn the_structure_is_well_formed() {
        let rna = to_rna(&"ACGTTGCA".repeat(20));
        let f = nussinov(rna.as_bytes(), 3);
        assert_eq!(f.pairs() as u16, f.at(0, f.n - 1));
        let mut depth = 0i32;
        for c in f.dot_bracket().chars() {
            depth += match c {
                '(' => 1,
                ')' => -1,
                _ => 0,
            };
            assert!(depth >= 0);
        }
        assert_eq!(depth, 0);
        for (i, p) in f.pair.iter().enumerate() {
            if let Some(j) = *p {
                assert_eq!(f.pair[j], Some(i));
                assert!(i.abs_diff(j) > 3 && can_pair(rna.as_bytes()[i], rna.as_bytes()[j]));
            }
        }
    }

    #[test]
    fn a_stem_is_drawn_as_a_ladder() {
        let f = nussinov(b"GGGAAACCC", 3);
        let p = layout(&f.pair);
        let d = |a: usize, b: usize| ((p[a].0 - p[b].0).powi(2) + (p[a].1 - p[b].1).powi(2)).sqrt();
        // Partners are one unit apart, and so are neighbours along the stem.
        for (a, b) in [(0, 8), (1, 7), (2, 6), (0, 1), (1, 2), (7, 8), (3, 4)] {
            assert!((d(a, b) - 1.0).abs() < 1e-6, "{a}-{b}: {}", d(a, b));
        }
    }

    #[test]
    fn the_run_says_what_it_found() {
        let r = RnaFold.run("GGGAAACCC", &Params::default());
        assert_eq!(r.out.get("structure").and_then(|j| j.as_str()), Some("(((...)))"));
        assert!((6..=40).contains(&r.steps.len()));
    }
}
