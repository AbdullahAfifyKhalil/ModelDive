//! Variant calling: the DNA given is the reference; a sample is made from it with one changed
//! letter and one small deletion (planted at seeded places), reads are simulated from the sample,
//! mapped back by seed and extension, piled up, and the differences are called with a quality.

use super::sequencing::{rows, segment, xpos};
use super::{base_color, mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::Run;
use modeldive_core::{obj, Json};
use std::collections::BTreeMap;

pub struct Variants;

const PARAMS: &[Param] = &[
    Param::whole("reads", mark("Reads"), "Sequencing, assembly and variant calling: how many simulated reads to take.", 40.0, 8.0, 80.0),
    Param::number("error", mark("Error (%)"), "Sequencing and variant calling: the average chance, in percent, that a base is read wrongly.", 1.0, 0.0, 5.0),
];

/// The shortest reference this works on.
pub const MIN_LEN: usize = 24;
/// The seed word.
pub const SEED: usize = 8;
/// What a gap costs when a read is placed, counted in mismatches.
const GAP_COST: usize = 2;
/// The longest gap tried, and how many letters must lie on each side of it.
const MAX_GAP: usize = 3;
const ANCHOR: usize = 3;
/// A call needs at least this many reads on the place,
pub const MIN_DEPTH: usize = 4;
/// this share of them showing the difference,
pub const MIN_SHARE: f64 = 0.3;
/// and this quality.
pub const MIN_QUAL: f64 = 20.0;
/// The error chance the quality model never goes below.
const FLOOR: f64 = 0.001;

const READ_BLUE: [u8; 3] = [100, 160, 250];
const GAP_DARK: [u8; 3] = [40, 42, 54];

/// The sample and what was planted in it. Places count from 0 in the reference.
#[derive(Clone, Debug, PartialEq)]
pub struct Planted {
    pub sample: String,
    /// (place, the reference letter, the sample's letter).
    pub snp: (usize, char, char),
    /// (place, length), written at the leftmost of the places that give the same sample.
    pub del: (usize, usize),
    /// Where the letters were really taken out.
    pub cut: usize,
}

/// The leftmost way to write a deletion of `len` at `at`.
pub fn left_align(reference: &[u8], mut at: usize, len: usize) -> usize {
    while at > 0 && at + len <= reference.len() && reference[at - 1] == reference[at + len - 1] {
        at -= 1;
    }
    at
}

/// Make the sample: one changed letter in the second fifth, two letters removed in the fourth.
pub fn plant(reference: &str) -> Option<Planted> {
    let r = reference.as_bytes();
    let n = r.len();
    if n < MIN_LEN {
        return None;
    }
    let mut rng = Rng::new(0x5A_0003 + n as u64);
    let at = n / 5 + rng.below(n / 5);
    let was = r[at] as char;
    let now = "ACGT".chars().filter(|&c| c != was).nth(rng.below(3)).unwrap_or('A');
    let cut = 3 * n / 5 + rng.below(n / 5);
    let len = 2;
    let mut sample = String::with_capacity(n);
    sample.push_str(&reference[..at]);
    sample.push(now);
    sample.push_str(&reference[at + 1..cut]);
    sample.push_str(&reference[cut + len..]);
    Some(Planted { sample, snp: (at, was, now), del: (left_align(r, cut, len), len), cut })
}

/// How long the reads are for a reference of `n` letters.
pub fn read_length(n: usize) -> usize {
    (n / 4).clamp(16, 100).min(n.saturating_sub(2))
}

/// Simulated reads of the sample: seeded places, each letter misread with chance `error`.
pub fn simulate(sample: &str, reads: usize, len: usize, error: f64) -> Vec<String> {
    let s = sample.as_bytes();
    if len == 0 || len > s.len() {
        return Vec::new();
    }
    let mut rng = Rng::new(0x5A_0004);
    (0..reads)
        .map(|_| {
            let start = rng.below(s.len() - len + 1);
            (0..len)
                .map(|i| {
                    let t = s[start + i] as char;
                    let (miss, pick) = (rng.unit() < error, rng.below(3));
                    if miss { "ACGT".chars().filter(|&c| c != t).nth(pick).unwrap_or(t) } else { t }
                })
                .collect()
        })
        .collect()
}

/// Where a read lies on the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    /// The reference place of the read's first letter (may hang over the edge).
    pub at: isize,
    /// (letters before the gap, reference letters skipped): a deletion in the read.
    pub gap: Option<(usize, usize)>,
    pub mismatches: usize,
    /// How many seed words agreed on this place.
    pub seeds: usize,
    /// Another place had as many: the read lies in a repeat and the first place was taken.
    pub tied: bool,
}

impl Placed {
    /// The reference place of the read's letter `i`.
    pub fn place(&self, i: usize) -> isize {
        self.at + i as isize + self.gap.map_or(0, |(s, g)| if i >= s { g as isize } else { 0 })
    }
}

/// Every seed word of the reference with its places.
pub fn index(reference: &str) -> BTreeMap<&str, Vec<usize>> {
    let mut m: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    if reference.len() >= SEED {
        for i in 0..=reference.len() - SEED {
            m.entry(&reference[i..i + SEED]).or_default().push(i);
        }
    }
    m
}

/// Seed and extend: the place most seed words vote for, then letter by letter with and
/// without one gap; the cheaper of the two is kept.
pub fn map_read(read: &str, reference: &str, idx: &BTreeMap<&str, Vec<usize>>) -> Option<Placed> {
    let (r, f) = (read.as_bytes(), reference.as_bytes());
    let len = r.len();
    if len < SEED {
        return None;
    }
    let mut votes: BTreeMap<isize, usize> = BTreeMap::new();
    for j in 0..=len - SEED {
        for &p in idx.get(&read[j..j + SEED]).map_or(&[][..], |v| v.as_slice()) {
            *votes.entry(p as isize - j as isize).or_default() += 1;
        }
    }
    let (&diag, &seeds) = votes.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))?;
    // Mismatches of the first i letters on a diagonal.
    let prefix = |d: isize| -> Vec<usize> {
        let mut v = Vec::with_capacity(len + 1);
        v.push(0);
        for (i, &c) in r.iter().enumerate() {
            let p = d + i as isize;
            let ok = p >= 0 && (p as usize) < f.len() && f[p as usize] == c;
            v.push(v[i] + usize::from(!ok));
        }
        v
    };
    let tied = votes.values().filter(|&&v| v == seeds).count() > 1;
    let whole = prefix(diag);
    let mut best = Placed { at: diag, gap: None, mismatches: whole[len], seeds, tied };
    let mut cost = whole[len];
    if len >= 2 * ANCHOR {
        for g in 1..=MAX_GAP {
            for (da, db) in [(diag, diag + g as isize), (diag - g as isize, diag)] {
                let (a, b) = (prefix(da), prefix(db));
                let at = |s: usize| a[s] + b[len] - b[s];
                let Some(mut s) = (ANCHOR..=len - ANCHOR).min_by_key(|&s| at(s)) else { continue };
                if at(s) + GAP_COST < cost {
                    while s > 1 && at(s - 1) == at(s) {
                        s -= 1;
                    }
                    cost = at(s) + GAP_COST;
                    best = Placed { at: da, gap: Some((s, g)), mismatches: at(s), seeds, tied };
                }
            }
        }
    }
    Some(best)
}

/// What the reads show at each reference place: A, C, G, T and "missing".
pub fn pileup(reference: &str, reads: &[String], placed: &[Option<Placed>]) -> Vec<[usize; 5]> {
    let n = reference.len();
    let mut pile = vec![[0usize; 5]; n];
    for (read, p) in reads.iter().zip(placed) {
        let Some(p) = p else { continue };
        for (i, c) in read.bytes().enumerate() {
            let at = p.place(i);
            if let (true, Some(b)) = (at >= 0 && (at as usize) < n, b"ACGT".iter().position(|&x| x == c)) {
                pile[at as usize][b] += 1;
            }
        }
        if let Some((s, g)) = p.gap {
            for k in 0..g {
                let at = p.at + (s + k) as isize;
                if at >= 0 && (at as usize) < n {
                    pile[at as usize][4] += 1;
                }
            }
        }
    }
    pile
}

/// The Phred-scaled chance that `alt` or more of `depth` reads show the same difference by
/// reading errors alone, each with chance `p` (a binomial tail), capped at 99.
pub fn quality(alt: usize, depth: usize, p: f64) -> f64 {
    if alt == 0 || depth == 0 {
        return 0.0;
    }
    let p = p.clamp(1e-9, 0.5);
    let mut term = (1.0 - p).powi(depth as i32);
    let mut tail = 0.0;
    for i in 0..=depth {
        if i >= alt {
            tail += term;
        }
        term *= (depth - i) as f64 / (i + 1) as f64 * p / (1.0 - p);
    }
    if tail <= 0.0 { 99.0 } else { (-10.0 * tail.log10()).clamp(0.0, 99.0) }
}

/// One call.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// From 0 in the reference.
    pub at: usize,
    /// 0 for a changed letter, otherwise how many letters are missing.
    pub del: usize,
    pub reference: String,
    pub alt: String,
    pub depth: usize,
    pub count: usize,
    pub qual: f64,
}

/// Call what passes the three thresholds. `error` is the chance of a misread letter.
pub fn call(reference: &str, pile: &[[usize; 5]], error: f64) -> Vec<Call> {
    let f = reference.as_bytes();
    let e = error.max(FLOOR);
    let passes = |count: usize, depth: usize, p: f64| depth >= MIN_DEPTH && count as f64 / depth as f64 >= MIN_SHARE && quality(count, depth, p) >= MIN_QUAL;
    let mut calls = Vec::new();
    let mut i = 0;
    while i < pile.len().min(f.len()) {
        let depth: usize = pile[i].iter().sum();
        for (b, &c) in b"ACGT".iter().enumerate() {
            if c != f[i] && passes(pile[i][b], depth, e / 3.0) {
                calls.push(Call { at: i, del: 0, reference: (f[i] as char).to_string(), alt: (c as char).to_string(), depth, count: pile[i][b], qual: quality(pile[i][b], depth, e / 3.0) });
            }
        }
        if passes(pile[i][4], depth, e) {
            let mut j = i;
            while j < pile.len().min(f.len()) && passes(pile[j][4], pile[j].iter().sum(), e) {
                j += 1;
            }
            let at = left_align(f, i, j - i);
            calls.push(Call { at, del: j - i, reference: reference[i..j].to_string(), alt: "-".into(), depth, count: pile[i][4], qual: quality(pile[i][4], depth, e) });
            i = j;
        } else {
            i += 1;
        }
    }
    calls.sort_by_key(|c| (c.at, c.del));
    calls
}

struct Scene<'a> {
    reference: &'a str,
    planted: &'a Planted,
    reads: &'a [String],
    placed: &'a [Option<Placed>],
    pile: &'a [[usize; 5]],
    calls: &'a [Call],
}

impl Scene<'_> {
    /// `stage`: 0 the reference, 1 with the sample, 2 reads not yet placed, 3 placed, 4 with depth, 5 with calls.
    fn draw(&self, stage: usize) -> Vec<Shape> {
        let n = self.reference.len();
        let mut v = vec![segment("ref", self.reference, 0, n, 0.9, format!("The reference, {n} letters: what the reads are compared with."))];
        let (sa, _, alt) = self.planted.snp;
        let (da, dl) = self.planted.del;
        if stage >= 1 {
            v.push(Shape::text("ts", xpos(sa, n), 0.98, "SNP").info(format!("Planted: base {} is {alt} in the sample.", sa + 1)));
            v.push(Shape::text("td", xpos(da, n), 0.98, "del").info(format!("Planted: {dl} letters from base {} on are missing in the sample.", da + 1)));
        }
        if stage == 1 {
            let cut = self.planted.cut;
            let mut gapped: String = self.planted.sample[..cut.min(self.planted.sample.len())].to_string();
            gapped.push_str(&" ".repeat(dl));
            gapped.push_str(&self.planted.sample[cut.min(self.planted.sample.len())..]);
            if n <= 100 {
                v.push(segment("smp", &gapped, 0, n, 0.78, "The sample, laid under the reference: one letter differs and two are missing.".into()));
            } else {
                v.push(Shape::block("smp", 0.0, 0.78, 0.92, 0.018, READ_BLUE).info(format!("The sample, {} letters: one letter differs and two are missing.", self.planted.sample.len())));
            }
        }
        if stage >= 2 {
            let len = self.reads.first().map_or(0, String::len);
            let spans: Vec<(usize, usize)> = self.placed.iter().map(|p| p.map_or((0, 0), |p| (p.place(0).max(0) as usize, (p.place(len.saturating_sub(1)) + 2).max(0) as usize))).collect();
            let row = rows(&spans);
            let mut marks = 0;
            for (r, read) in self.reads.iter().enumerate() {
                let (first, last, y) = match (stage >= 3, self.placed[r]) {
                    (true, Some(p)) if row[r] < 14 => (p.place(0), p.place(len.saturating_sub(1)), 0.74 - row[r] as f32 * 0.062),
                    (true, _) => continue,
                    (false, _) => (((r / 14) * (len + 1)) as isize, ((r / 14) * (len + 1) + len) as isize - 1, 0.74 - (r % 14) as f32 * 0.062),
                };
                let (first, last) = (first.clamp(0, n as isize - 1) as usize, last.clamp(0, n as isize - 1) as usize);
                let mid = (xpos(first, n) + xpos(last, n)) / 2.0;
                let info = match self.placed[r] {
                    Some(p) if stage >= 3 => format!("Read {}: placed at bases {} to {}, {} mismatches{}.", r + 1, first + 1, last + 1, p.mismatches, p.gap.map_or(String::new(), |(_, g)| format!(", {g} letters missing"))),
                    _ => format!("Read {}: {len} letters, not yet placed.", r + 1),
                };
                v.push(Shape::block(format!("rd{r}"), mid, y, (0.92 * (last + 1 - first) as f32 / n as f32).max(0.004), 0.022, READ_BLUE).info(info));
                let Some(p) = self.placed[r].filter(|_| stage >= 3) else { continue };
                let w = (0.92 / n as f32).max(0.004);
                for (i, c) in read.chars().enumerate() {
                    let at = p.place(i);
                    if marks < 220 && at >= 0 && (at as usize) < n && self.reference.as_bytes()[at as usize] != c as u8 {
                        marks += 1;
                        v.push(Shape::block(format!("mm{r}_{i}"), xpos(at as usize, n), y, w, 0.022, base_color(c)).z(0.02).label(if n <= 100 { c.to_string() } else { String::new() }).info(format!("Read {} shows {c} at base {}, where the reference has {}.", r + 1, at + 1, self.reference.as_bytes()[at as usize] as char)));
                    }
                }
                if let Some((s, g)) = p.gap {
                    let a = (p.at + s as isize).clamp(0, n as isize - 1) as usize;
                    let b = (a + g - 1).min(n - 1);
                    v.push(Shape::block(format!("gp{r}"), (xpos(a, n) + xpos(b, n)) / 2.0, y, (0.92 * g as f32 / n as f32).max(0.004), 0.008, GAP_DARK).z(0.02).info(format!("Read {} has no letters for bases {} to {}: a gap.", r + 1, a + 1, b + 1)));
                }
            }
        }
        if stage >= 4 {
            let bin = n.div_ceil(100).max(1);
            let depth: Vec<usize> = self.pile.iter().map(|p| p.iter().sum()).collect();
            let top = depth.iter().copied().max().unwrap_or(0).max(1) as f32;
            for (b, chunk) in depth.chunks(bin).enumerate() {
                let mean = chunk.iter().sum::<usize>() as f32 / chunk.len() as f32;
                let hh = 0.005 + 0.16 * mean / top;
                let (a, z) = (b * bin, (b * bin + chunk.len() - 1).min(n - 1));
                v.push(Shape::block(format!("dp{b}"), (xpos(a, n) + xpos(z, n)) / 2.0, -0.97 + hh, (0.8 * chunk.len() as f32 / n as f32).max(0.003), hh, if mean < MIN_DEPTH as f32 { [240, 110, 110] } else { [90, 200, 120] }).info(format!("Bases {} to {}: {mean:.1} reads deep.", a + 1, z + 1)));
            }
            v.push(Shape::text("tdp", -0.78, -0.58, "Depth").info(format!("How many reads cover each base. Red is below {MIN_DEPTH}, too thin to call.")));
        }
        if stage >= 5 {
            for (i, c) in self.calls.iter().enumerate().take(20) {
                let label = if c.del > 0 { format!("-{}", c.del) } else { format!("{}>{}", c.reference, c.alt) };
                v.push(Shape::dot(format!("call{i}"), xpos(c.at, n), -0.5 + (i % 3) as f32 * 0.07, 0.025, [250, 200, 90]).z(0.05).label(label).info(format!("Called at base {}: {} of {} reads, quality {:.0}.", c.at + 1, c.count, c.depth, c.qual)));
            }
        }
        v
    }
}

impl Process for Variants {
    fn key(&self) -> &'static str {
        "variants"
    }
    fn name(&self) -> &'static str {
        mark("Variant calling")
    }
    fn about(&self) -> &'static str {
        mark("Reads from a sample are laid on a reference, piled up, and the places where the sample truly differs are told apart from reading errors.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "GCTCGACTTCGCACTTGTCACCACGCCTTCAATAGGCTAACATAAGCGGTTGACAACGACCGGTCTTATGACGTCGTTCGAGTGGATTGTCTTCACGTCA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = dna.len();
        let count = params.whole(self, "reads").clamp(8, 80);
        let pct = params.number(self, "error");
        let Some(planted) = plant(dna) else {
            let note = format!("This DNA has {n} letters, too few to call variants on: it takes at least {MIN_LEN} letters to plant two differences, take reads of 16 letters and place them by words of {SEED}. Please give a longer sequence.");
            let sketch = vec![segment("ref", dna, 0, n, 0.0, format!("The DNA given, {n} letters."))];
            return Run { process: "variants".into(), dna: dna.to_string(), steps: vec![step("short", note).a(dna).sketch(sketch)], out: obj! { "too_short" => true, "needed" => MIN_LEN } };
        };
        let len = read_length(n);
        let reads = simulate(&planted.sample, count, len, pct / 100.0);
        let idx = index(dna);
        let placed: Vec<Option<Placed>> = reads.iter().map(|r| map_read(r, dna, &idx)).collect();
        let pile = pileup(dna, &reads, &placed);
        let calls = call(dna, &pile, pct / 100.0);
        let depth: Vec<usize> = pile.iter().map(|p| p.iter().sum()).collect();
        let scene = Scene { reference: dna, planted: &planted, reads: &reads, placed: &placed, pile: &pile, calls: &calls };
        let (sa, was, now) = planted.snp;
        let (da, dl) = planted.del;
        let chart = |with_calls: bool| Chart {
            title: "Depth along the reference".into(),
            x: "base".into(),
            y: "reads".into(),
            lines: vec![
                ("depth".into(), [100, 160, 250], depth.iter().enumerate().map(|(i, &d)| ((i + 1) as f64, d as f64)).collect()),
                ("needed".into(), [240, 110, 110], vec![(1.0, MIN_DEPTH as f64), (n as f64, MIN_DEPTH as f64)]),
            ],
            points: if with_calls { calls.iter().map(|c| ((c.at + 1) as f64, c.depth as f64, [250, 200, 90])).collect() } else { Vec::new() },
            mark: Some((sa + 1) as f64),
        };
        let mut steps = Vec::new();
        steps.push(step("reference", format!("The DNA given is taken as the reference: {n} letters that stand for the species. A sample from one individual will be compared with it.")).a(dna).sketch(scene.draw(0)));
        steps.push(
            step(
                "sample",
                format!(
                    "The sample is made here, so the truth is known: base {} is changed from {was} to {now} (a SNP), and {dl} letters are removed at base {} (a deletion). Both places come from a seeded generator. The caller is not told.",
                    sa + 1,
                    da + 1
                ),
            )
            .a(dna)
            .b(planted.sample.clone())
            .span(sa, sa + 1, "snp")
            .span(da, da + dl, "deletion")
            .sketch(scene.draw(1)),
        );
        let first = reads.first().cloned().unwrap_or_default();
        steps.push(
            step(
                "reads",
                format!(
                    "{count} reads of {len} letters are simulated from the sample, starting at seeded random places; each letter is misread with a chance of {pct:.1} %. That is {:.1} reads over each base on average.",
                    (count * len) as f64 / n as f64
                ),
            )
            .a(first.clone())
            .sketch(scene.draw(2)),
        );
        steps.push(
            step("index", format!("To place reads fast, every word of {SEED} letters of the reference is filed with its position: {} different words from {} places. Looking a word up is then one step, however long the reference.", idx.len(), n + 1 - SEED))
                .a(dna)
                .b(dna[..SEED].to_string())
                .span(0, SEED, "seed")
                .sketch(scene.draw(2)),
        );
        let p0 = placed.first().copied().flatten();
        steps.push(
            step(
                "seed",
                match p0 {
                    Some(p) => format!("Read 1 is cut into its {} words of {SEED} letters and each is looked up. {} of them agree on one place: the read starts at base {} of the reference. Words broken by an error or a difference simply do not vote.", len + 1 - SEED, p.seeds, p.at + 1),
                    None => format!("Read 1 is cut into its {} words of {SEED} letters and each is looked up. None is found in the index, so this read cannot be placed and is set aside.", (len + 1).saturating_sub(SEED)),
                },
            )
            .a(first.clone())
            .sketch(scene.draw(2)),
        );
        let mapped = placed.iter().flatten().count();
        let gapped = placed.iter().flatten().filter(|p| p.gap.is_some()).count();
        let tied = placed.iter().flatten().filter(|p| p.tied).count();
        steps.push(
            step(
                "extend",
                format!(
                    "From its seed each read is compared with the reference letter by letter, once straight and once with a gap of 1 to {MAX_GAP} letters at every possible place; a gap costs as much as {GAP_COST} mismatches and the cheaper version is kept. {mapped} of {count} reads are placed, {gapped} of them with a gap. Read 1 has {} mismatches.{}",
                    p0.map_or(0, |p| p.mismatches),
                    if tied > 0 { format!(" {tied} reads fit equally well at more than one place, because the reference repeats itself; they were put at the first, which may be wrong.") } else { String::new() }
                ),
            )
            .a(first)
            .nums(vec![mapped as f64, gapped as f64])
            .sketch(scene.draw(3)),
        );
        let (lo, hi) = (depth.iter().copied().min().unwrap_or(0), depth.iter().copied().max().unwrap_or(0));
        let mean = depth.iter().sum::<usize>() as f64 / n as f64;
        steps.push(
            step("pileup", format!("The pileup: for every base of the reference, what the reads lying over it show. The depth runs from {lo} to {hi} reads, {mean:.1} on average; it is thin at the two ends, where few reads can start."))
                .nums(vec![lo as f64, hi as f64, mean])
                .sketch(scene.draw(4))
                .chart(chart(false)),
        );
        let e = (pct / 100.0).max(FLOOR);
        let at_snp = pile[sa];
        let snp_depth: usize = at_snp.iter().sum();
        let snp_alt = at_snp["ACGT".find(now).unwrap_or(0)];
        steps.push(
            step(
                "evidence",
                format!(
                    "At base {} the reads show A x {}, C x {}, G x {}, T x {} where the reference has {was}. {snp_alt} of {snp_depth} show {now}. If these were reading errors (chance {:.2} % each for one given wrong letter), seeing so many would have quality Q{:.0}, from the binomial tail: Q = -10 x log10(chance).",
                    sa + 1,
                    at_snp[0],
                    at_snp[1],
                    at_snp[2],
                    at_snp[3],
                    100.0 * e / 3.0,
                    quality(snp_alt, snp_depth, e / 3.0)
                ),
            )
            .at(sa)
            .a(dna)
            .span(sa, sa + 1, "snp")
            .nums(at_snp.iter().map(|&x| x as f64).collect())
            .sketch(scene.draw(4))
            .chart(chart(false)),
        );
        let del_depth: usize = pile[da].iter().sum();
        steps.push(
            step(
                "gaps",
                format!(
                    "At base {} the pileup shows {} of {del_depth} reads with a gap. Reads that end just past the deletion have too few letters beyond it to justify a gap and show mismatches instead, which is why real callers realign around gaps. The same deletion can be written at several places when letters repeat; it is always written at the leftmost.",
                    da + 1,
                    pile[da][4]
                ),
            )
            .at(da)
            .a(dna)
            .span(da, da + dl, "deletion")
            .nums(vec![pile[da][4] as f64, del_depth as f64])
            .sketch(scene.draw(4))
            .chart(chart(false)),
        );
        let listed: Vec<String> = calls
            .iter()
            .take(8)
            .map(|c| if c.del > 0 { format!("base {}: {} letters missing ({} of {}, Q{:.0})", c.at + 1, c.del, c.count, c.depth, c.qual) } else { format!("base {}: {} to {} ({} of {}, Q{:.0})", c.at + 1, c.reference, c.alt, c.count, c.depth, c.qual) })
            .collect();
        steps.push(
            step(
                "call",
                format!(
                    "A difference is called where at least {MIN_DEPTH} reads cover the base, at least {:.0} % of them show it, and its quality is Q{MIN_QUAL:.0} or better. {} call{}: {}.",
                    100.0 * MIN_SHARE,
                    calls.len(),
                    if calls.len() == 1 { "" } else { "s" },
                    if listed.is_empty() { "none".to_string() } else { listed.join("; ") }
                ),
            )
            .nums(vec![calls.len() as f64])
            .sketch(scene.draw(5))
            .chart(chart(true)),
        );
        let snp_found = calls.iter().any(|c| c.del == 0 && c.at == sa && c.alt == now.to_string());
        let del_found = calls.iter().any(|c| c.del == dl && c.at == da);
        let extra = calls.len() - usize::from(snp_found) - usize::from(del_found);
        let say = |found: bool, depth: usize| if found { "found".to_string() } else if depth < MIN_DEPTH { format!("missed, only {depth} reads deep there") } else { "missed".to_string() };
        steps.push(
            step(
                "compare",
                format!(
                    "Against the truth: the SNP at base {} is {}; the deletion at base {} is {}; {extra} call{} that {} not planted. More reads make thin places callable, and a higher error rate needs more reads for the same certainty.",
                    sa + 1,
                    say(snp_found, snp_depth),
                    da + 1,
                    say(del_found, del_depth),
                    if extra == 1 { "" } else { "s" },
                    if extra == 1 { "was" } else { "were" }
                ),
            )
            .a(dna)
            .b(planted.sample.clone())
            .span(sa, sa + 1, "snp")
            .span(da, da + dl, "deletion")
            .nums(vec![f64::from(u8::from(snp_found)), f64::from(u8::from(del_found)), extra as f64])
            .sketch(scene.draw(5))
            .chart(chart(true)),
        );
        steps.push(
            step("done", format!("Variant calling is done: {mapped} reads placed, {} calls. A real pipeline writes them as a VCF file and adds what is left out here: two copies of each chromosome, both strands, base and mapping qualities.", calls.len()))
                .sketch(scene.draw(5))
                .chart(chart(true)),
        );
        let out = obj! {
            "reference_length" => n,
            "sample" => planted.sample.as_str(),
            "planted_snp" => obj! { "position" => sa + 1, "reference" => was.to_string(), "alt" => now.to_string() },
            "planted_deletion" => obj! { "position" => da + 1, "length" => dl },
            "reads" => count,
            "read_length" => len,
            "placed" => mapped,
            "placed_with_gap" => gapped,
            "placed_in_a_repeat" => tied,
            "mean_depth" => mean,
            "calls" => Json::Array(calls.iter().map(|c| obj! { "position" => c.at + 1, "reference" => c.reference.as_str(), "alt" => c.alt.as_str(), "deleted" => c.del, "depth" => c.depth, "count" => c.count, "quality" => c.qual }).collect()),
            "snp_found" => snp_found,
            "deletion_found" => del_found,
            "other_calls" => extra,
            "thresholds" => obj! { "depth" => MIN_DEPTH, "share" => MIN_SHARE, "quality" => MIN_QUAL },
            "simulated" => "The sample's two differences, the reads and their errors come from a seeded generator.",
        };
        Run { process: "variants".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sample_differs_by_one_letter_and_two_missing() {
        let dna = Variants.example();
        let p = plant(dna).unwrap();
        assert_eq!(p.sample.len(), dna.len() - 2);
        let (at, was, now) = p.snp;
        assert_eq!(dna.as_bytes()[at] as char, was);
        assert_eq!(p.sample.as_bytes()[at] as char, now);
        assert_ne!(was, now);
        assert_eq!(p.sample[..at], dna[..at]);
        assert_eq!(p.sample[p.cut..], dna[p.cut + 2..]);
        assert!(plant(&dna[..MIN_LEN - 1]).is_none());
    }

    #[test]
    fn the_planted_snp_and_deletion_are_called_where_they_are() {
        let dna = Variants.example();
        let r = Variants.run(dna, &Params::default());
        let p = plant(dna).unwrap();
        assert_eq!(r.out.get("snp_found"), Some(&Json::Bool(true)), "{:?}", r.out);
        assert_eq!(r.out.get("deletion_found"), Some(&Json::Bool(true)), "{:?}", r.out);
        assert_eq!(r.out.get("other_calls"), Some(&Json::Int(0)), "{:?}", r.out);
        let len = read_length(dna.len());
        let reads = simulate(&p.sample, 40, len, 0.01);
        let idx = index(dna);
        let placed: Vec<Option<Placed>> = reads.iter().map(|r| map_read(r, dna, &idx)).collect();
        let calls = call(dna, &pileup(dna, &reads, &placed), 0.01);
        let snp = calls.iter().find(|c| c.del == 0).unwrap();
        assert_eq!((snp.at, snp.alt.as_str()), (p.snp.0, p.snp.2.to_string().as_str()));
        let del = calls.iter().find(|c| c.del > 0).unwrap();
        assert_eq!((del.at, del.del), p.del);
    }

    #[test]
    fn a_read_over_the_deletion_is_placed_with_a_gap() {
        let dna = Variants.example();
        let p = plant(dna).unwrap();
        let idx = index(dna);
        let start = p.cut - 12;
        let read = &p.sample[start..start + 25];
        let m = map_read(read, dna, &idx).unwrap();
        assert_eq!(m.at, start as isize);
        assert_eq!(m.gap.map(|(_, g)| g), Some(2));
        assert_eq!(m.mismatches, 0);
        assert_eq!(left_align(dna.as_bytes(), start + m.gap.unwrap().0, 2), p.del.0);
        let plain = map_read(&dna[10..35], dna, &idx).unwrap();
        assert_eq!((plain.at, plain.gap, plain.mismatches), (10, None, 0));
    }

    #[test]
    fn quality_is_the_binomial_tail_in_phred() {
        // One of one read wrong with chance 0.01: the tail is 0.01, Q20.
        assert!((quality(1, 1, 0.01) - 20.0).abs() < 1e-9);
        // Two of two: 0.0001, Q40.
        assert!((quality(2, 2, 0.01) - 40.0).abs() < 1e-9);
        // At least one of two: 1 - 0.99^2 = 0.0199.
        assert!((quality(1, 2, 0.01) - (-10.0 * 0.0199f64.log10())).abs() < 1e-9);
        assert_eq!(quality(0, 10, 0.01), 0.0);
        assert!(quality(10, 10, 0.001) >= 99.0);
    }

    #[test]
    fn left_alignment_moves_a_deletion_through_a_repeat() {
        assert_eq!(left_align(b"GGACACACTT", 6, 2), 2);
        assert_eq!(left_align(b"GATTACA", 4, 1), 4);
    }

    #[test]
    fn too_short_says_so() {
        let r = Variants.run("ACGTACGT", &Params::default());
        assert_eq!(r.steps.len(), 1);
        assert!(r.steps[0].note.contains("too few"));
    }
}
