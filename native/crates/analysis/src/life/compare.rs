//! Comparing two sequences: the global alignment of Needleman and Wunsch (match +1, mismatch −1,
//! gap −2), its table filled row by row and walked back, and for contrast the local alignment
//! of Smith and Waterman with the same scores.

use super::{mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::Run;
use modeldive_core::obj;

pub struct Compare;

const PARAMS: &[Param] = &[Param::letters("second", mark("Second sequence"), "Compare only: the sequence to align with the DNA; left out, a copy of the DNA with a few changes and one gap is made.", 120)];

pub const MATCH: i32 = 1;
pub const MISMATCH: i32 = -1;
pub const GAP: i32 = -2;
/// The longest sequence the table takes.
const LONGEST: usize = 60;
const SIDE: usize = 22;

/// An alignment: the two rows (with '-' for gaps), its score, and the cells of the table it went through.
#[derive(Clone, Debug, PartialEq)]
pub struct Aligned {
    pub a: String,
    pub b: String,
    pub score: i32,
    pub path: Vec<(usize, usize)>,
    /// `table[i * (len_b + 1) + j]`: the best score of the first i letters of a against the first j of b.
    pub table: Vec<i32>,
    /// Where it starts in a and in b (0-based; 0 for a global alignment).
    pub from: (usize, usize),
}

impl Aligned {
    pub fn columns(&self) -> usize {
        self.a.len()
    }
    pub fn matches(&self) -> usize {
        self.a.bytes().zip(self.b.bytes()).filter(|(x, y)| x == y && *x != b'-').count()
    }
    pub fn gaps(&self) -> usize {
        self.a.bytes().zip(self.b.bytes()).filter(|(x, y)| *x == b'-' || *y == b'-').count()
    }
    pub fn mismatches(&self) -> usize {
        self.columns() - self.matches() - self.gaps()
    }
    /// The share of columns where both have the same letter.
    pub fn identity(&self) -> f64 {
        if self.columns() == 0 { 0.0 } else { self.matches() as f64 / self.columns() as f64 }
    }
}

fn pair(x: u8, y: u8) -> i32 {
    if x == y { MATCH } else { MISMATCH }
}

/// Walk back from (i, j): diagonal first, then a gap in b, then a gap in a; a local walk ends at a zero.
fn walk_back(a: &[u8], b: &[u8], t: &[i32], mut i: usize, mut j: usize, local: bool) -> (String, String, Vec<(usize, usize)>) {
    let w = b.len() + 1;
    let (mut ra, mut rb, mut path) = (Vec::new(), Vec::new(), vec![(i, j)]);
    while (i > 0 || j > 0) && !(local && t[i * w + j] == 0) {
        let v = t[i * w + j];
        if i > 0 && j > 0 && v == t[(i - 1) * w + j - 1] + pair(a[i - 1], b[j - 1]) {
            ra.push(a[i - 1]);
            rb.push(b[j - 1]);
            i -= 1;
            j -= 1;
        } else if i > 0 && (j == 0 || v == t[(i - 1) * w + j] + GAP) {
            ra.push(a[i - 1]);
            rb.push(b'-');
            i -= 1;
        } else {
            ra.push(b'-');
            rb.push(b[j - 1]);
            j -= 1;
        }
        path.push((i, j));
    }
    ra.reverse();
    rb.reverse();
    path.reverse();
    (String::from_utf8_lossy(&ra).into_owned(), String::from_utf8_lossy(&rb).into_owned(), path)
}

/// Needleman–Wunsch: the best alignment of the whole of `a` with the whole of `b`.
pub fn global(a: &str, b: &str) -> Aligned {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let w = b.len() + 1;
    let mut t = vec![0i32; (a.len() + 1) * w];
    for j in 0..=b.len() {
        t[j] = j as i32 * GAP;
    }
    for i in 1..=a.len() {
        t[i * w] = i as i32 * GAP;
        for j in 1..=b.len() {
            t[i * w + j] = (t[(i - 1) * w + j - 1] + pair(a[i - 1], b[j - 1])).max(t[(i - 1) * w + j] + GAP).max(t[i * w + j - 1] + GAP);
        }
    }
    let (ra, rb, path) = walk_back(a, b, &t, a.len(), b.len(), false);
    Aligned { a: ra, b: rb, score: t[a.len() * w + b.len()], path, table: t, from: (0, 0) }
}

/// Smith–Waterman: the best-scoring stretch of `a` against a stretch of `b`.
pub fn local(a: &str, b: &str) -> Aligned {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let w = b.len() + 1;
    let mut t = vec![0i32; (a.len() + 1) * w];
    let mut best = (0, 0, 0);
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let v = 0.max(t[(i - 1) * w + j - 1] + pair(a[i - 1], b[j - 1])).max(t[(i - 1) * w + j] + GAP).max(t[i * w + j - 1] + GAP);
            t[i * w + j] = v;
            if v > best.0 {
                best = (v, i, j);
            }
        }
    }
    let (ra, rb, path) = walk_back(a, b, &t, best.1, best.2, true);
    let from = path.first().copied().unwrap_or((0, 0));
    Aligned { a: ra, b: rb, score: best.0, path, table: t, from }
}

/// A copy of `dna` with a few letters changed and, when it is long enough, a short piece taken
/// out: (the copy, letters changed, letters removed). Seeded by the letters themselves.
pub fn mutated_copy(dna: &str) -> (String, usize, usize) {
    let mut s: Vec<u8> = dna.bytes().collect();
    let seed = s.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3));
    let mut rng = Rng::new(seed);
    let wanted = (s.len() / 12).max(1);
    let mut changed = Vec::new();
    for _ in 0..wanted * 4 {
        if changed.len() >= wanted || s.is_empty() {
            break;
        }
        let at = rng.below(s.len());
        if !changed.contains(&at) {
            let others: Vec<u8> = b"ACGT".iter().copied().filter(|c| *c != s[at]).collect();
            s[at] = others[rng.below(others.len())];
            changed.push(at);
        }
    }
    let mut removed = 0;
    if s.len() >= 8 {
        removed = if s.len() >= 16 { 2 } else { 1 };
        let at = 2 + rng.below(s.len() - removed - 3);
        s.drain(at..at + removed);
    }
    (String::from_utf8_lossy(&s).into_owned(), changed.len(), removed)
}

fn ramp(t: f64, lo: [u8; 3], hi: [u8; 3]) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [0, 1, 2].map(|k| (lo[k] as f64 + (hi[k] as f64 - lo[k] as f64) * t) as u8)
}

fn sample(n: usize) -> Vec<usize> {
    if n <= SIDE { (0..n).collect() } else { (0..SIDE).map(|t| t * (n - 1) / (SIDE - 1)).collect() }
}

fn nearest(i: usize, n: usize) -> usize {
    if n <= SIDE { i } else { (i * (SIDE - 1) + (n - 1) / 2) / (n - 1) }
}

/// The table with its first `rows` rows filled; the alignment's cells are lit when `path`.
fn table(a: &str, b: &str, al: &Aligned, rows: usize, path: bool) -> Vec<Shape> {
    let (h, w) = (a.len() + 1, b.len() + 1);
    let (ri, ci) = (sample(h), sample(w));
    let (lo, hi) = al.table.iter().fold((0, 1), |(l, m), v| (l.min(*v), m.max(*v)));
    let cell = 1.24 / ri.len().max(ci.len()) as f32;
    let whole = h <= SIDE && w <= SIDE;
    let lit: std::collections::HashSet<(usize, usize)> = if path { al.path.iter().map(|&(i, j)| (nearest(i, h), nearest(j, w))).collect() } else { Default::default() };
    let (x0, y0) = (-cell * ci.len() as f32 / 2.0, 0.05 + cell * ri.len() as f32 / 2.0);
    let mut out = Vec::new();
    for (r, &i) in ri.iter().enumerate() {
        for (c, &j) in ci.iter().enumerate() {
            let v = al.table[i * w + j];
            let done = i < rows;
            let on = lit.contains(&(r, c));
            let color = if on {
                [250, 200, 90]
            } else if !done {
                [44, 47, 56]
            } else if v >= 0 {
                ramp(v as f64 / hi.max(1) as f64, [50, 60, 80], [90, 200, 120])
            } else {
                ramp(v as f64 / lo.min(-1) as f64, [50, 60, 80], [240, 110, 110])
            };
            let info = if done { format!("The first {i} letters of the first sequence against the first {j} of the second: best score {v}{}.", if on { ", on the path" } else { "" }) } else { format!("Row {i}, column {j}: not filled yet.") };
            let mut s = Shape::block(format!("c{r}_{c}"), x0 + cell * (c as f32 + 0.5), y0 - cell * (r as f32 + 0.5), cell * 0.45, cell * 0.45, color).info(info);
            if done && whole {
                s = s.label(v.to_string());
            }
            out.push(if on { s.z(0.04) } else { s });
        }
    }
    if whole {
        for (i, ch) in a.chars().enumerate() {
            out.push(Shape::text(format!("ra{i}"), x0 - cell * 0.6, y0 - cell * (i as f32 + 1.5), ch.to_string()).info(format!("Letter {} of the first sequence.", i + 1)));
        }
        for (j, ch) in b.chars().enumerate() {
            out.push(Shape::text(format!("cb{j}"), x0 + cell * (j as f32 + 1.5), y0 + cell * 0.6, ch.to_string()).info(format!("Letter {} of the second sequence.", j + 1)));
        }
    }
    out
}

/// The two aligned rows as strands, the columns that agree joined.
fn rows(al: &Aligned, what: &str) -> Vec<Shape> {
    let n = al.columns();
    if n == 0 {
        return vec![Shape::text("none", 0.0, 0.1, "nothing aligns").info("No stretch of the two sequences scores above zero.")];
    }
    let apart = (1.8 / n.saturating_sub(1).max(1) as f32).min(0.08);
    let x0 = -apart * (n - 1) as f32 / 2.0;
    let gaps = |s: &str| s.replace('-', " ");
    let mut out = Vec::new();
    // A strand needs at least one letter; a row of gaps alone cannot happen (every column holds a letter of one of the two, and the walk pairs them).
    if !al.a.bytes().all(|c| c == b'-') {
        out.push(Shape::strand("x", gaps(&al.a), 0.25, format!("The first sequence, {what}; an empty place is a gap.")).from(x0, apart));
    }
    if !al.b.bytes().all(|c| c == b'-') {
        out.push(Shape::strand("y", gaps(&al.b), -0.05, format!("The second sequence, {what}; an empty place is a gap.")).from(x0, apart));
    }
    if out.len() == 2 {
        for (k, (p, q)) in al.a.bytes().zip(al.b.bytes()).enumerate() {
            if p == q && p != b'-' {
                out.push(Shape::link(format!("k{k}"), format!("x{k}"), format!("y{k}"), [90, 200, 120]));
            }
        }
    }
    out
}

/// The middle line of an alignment: | same, . different, space for a gap.
fn middle(al: &Aligned) -> String {
    al.a.bytes().zip(al.b.bytes()).map(|(p, q)| if p == b'-' || q == b'-' { ' ' } else if p == q { '|' } else { '.' }).collect()
}

impl Process for Compare {
    fn key(&self) -> &'static str {
        "compare"
    }
    fn name(&self) -> &'static str {
        mark("Compare two sequences")
    }
    fn about(&self) -> &'static str {
        mark("Two sequences are lined up letter by letter so that as much as possible agrees, with a table that tries every way.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "ATGGCTAGCAAGGGCGAGGAACTGTTCACCGGC"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let given = params.letters(self, "second");
        let a: String = dna.chars().take(LONGEST).collect();
        let (b, origin) = if given.is_empty() {
            let (copy, changed, removed) = mutated_copy(&a);
            (copy, format!("No second sequence was given, so one was made for the lesson: a copy of the first with {changed} letter{} changed and {removed} taken out, by a seeded generator (the same every time).", if changed == 1 { "" } else { "s" }))
        } else {
            (given.chars().take(LONGEST).collect(), "The second sequence is the one you gave.".to_string())
        };
        let mut cut = String::new();
        if dna.len() > LONGEST {
            cut.push_str(&format!(" The first sequence has {} letters; only its first {LONGEST} are compared, to keep the table small.", dna.len()));
        }
        if given.len() > LONGEST {
            cut.push_str(&format!(" The second has {} letters and is cut to {LONGEST} too.", given.len()));
        }
        let (m, n) = (a.len(), b.len());
        let nw = global(&a, &b);
        let sw = local(&a, &b);
        let sampled = if m + 1 > SIDE || n + 1 > SIDE { format!(" The table has {} × {} cells; the picture shows an even pick of them.", m + 1, n + 1) } else { String::new() };
        // The score as it builds up along the alignment, column by column.
        let mut running = Vec::new();
        let mut total = 0;
        for (k, (p, q)) in nw.a.bytes().zip(nw.b.bytes()).enumerate() {
            total += if p == b'-' || q == b'-' { GAP } else { pair(p, q) };
            running.push(((k + 1) as f64, total as f64));
        }
        let chart = |mark: Option<f64>| Chart { title: "Score along the alignment".into(), x: "column".into(), y: "score so far".into(), lines: vec![("score".into(), [90, 200, 120], running.clone())], points: Vec::new(), mark };
        let mut steps = Vec::new();

        steps.push(
            step("sequences", format!("Two sequences, {m} and {n} letters. {origin}{cut} The question: how do they line up, and how alike are they?"))
                .a(a.clone())
                .b(b.clone())
                .sketch(vec![Shape::strand("x", a.clone(), 0.25, format!("The first sequence, {m} letters.")), Shape::strand("y", b.clone(), -0.05, format!("The second sequence, {n} letters."))]),
        );
        steps.push(
            step("scores", format!("An alignment is scored column by column: two equal letters +1, two different letters −1, a letter against a gap −2. The table has a row for every letter of the first sequence and a column for every letter of the second, plus one of each for 'nothing yet'. Its first row and column are all gaps: 0, −2, −4, … down to {} and {}.{sampled}", m as i32 * GAP, n as i32 * GAP))
                .a(a.clone())
                .b(b.clone())
                .sketch(table(&a, &b, &nw, 1, false)),
        );
        let mut limits: Vec<usize> = (1..=4).map(|q| m * q / 4).filter(|&r| r >= 1).collect();
        limits.dedup();
        for (q, &r) in limits.iter().enumerate() {
            let w = n + 1;
            let lead = if q == 0 { "Each cell takes the best of three ways to get there: from the upper left with the two letters paired (+1 or −1), from above with a gap (−2), or from the left with a gap (−2). So a cell is the best score of the two beginnings up to there. ".to_string() } else { String::new() };
            steps.push(
                step("table", format!("{lead}Rows up to {r} of {m} are filled (Needleman–Wunsch). The last cell of row {r} holds {}; the best in that row is {}.", nw.table[r * w + n], nw.table[r * w..(r + 1) * w].iter().max().copied().unwrap_or(0)))
                    .at(r)
                    .a(a.clone())
                    .b(b.clone())
                    .span(0, r, "done")
                    .nums(vec![r as f64])
                    .sketch(table(&a, &b, &nw, r + 1, false)),
            );
        }
        steps.push(
            step("traceback", format!("The bottom right cell is the score of the best alignment of the whole of both: {}. To read the alignment itself, walk back from that cell to the top left, at each cell taking the way it came from: diagonal is a pair of letters, up or left is a gap. The walk passes {} cells (gold).", nw.score, nw.path.len()))
                .a(a.clone())
                .b(b.clone())
                .nums(vec![nw.score as f64])
                .sketch(table(&a, &b, &nw, m + 1, true))
                .chart(chart(None)),
        );
        let mut sk = rows(&nw, "aligned end to end");
        sk.push(Shape::text("title", 0.0, 0.55, format!("global alignment, score {}", nw.score)).info("Needleman–Wunsch: both sequences from their first letter to their last."));
        steps.push(
            step("aligned", format!("The global alignment, both sequences from end to end ({} columns): {} over {}. Lines join the columns where both have the same letter.", nw.columns(), nw.a, nw.b))
                .a(nw.a.clone())
                .b(nw.b.clone())
                .nums(vec![nw.score as f64])
                .sketch(sk.clone())
                .chart(chart(None)),
        );
        steps.push(
            step("identity", format!("Counted: {} columns agree, {} differ and {} hold a gap, of {} columns. The identity is {} / {} = {:.1}%, and the score is {} × 1 − {} × 1 − {} × 2 = {}.", nw.matches(), nw.mismatches(), nw.gaps(), nw.columns(), nw.matches(), nw.columns(), nw.identity() * 100.0, nw.matches(), nw.mismatches(), nw.gaps(), nw.score))
                .a(nw.a.clone())
                .b(nw.b.clone())
                .nums(vec![nw.matches() as f64, nw.mismatches() as f64, nw.gaps() as f64, nw.identity()])
                .sketch(sk)
                .chart(chart(Some(nw.columns() as f64))),
        );
        steps.push(
            step("local table", format!("A different question: not how the whole of both line up, but which stretch of one is most like a stretch of the other. Smith–Waterman fills the same table with one change: a cell never goes below 0, so an alignment may start anywhere. The highest cell, {}, is where the best stretch ends; the walk back stops at the first 0.{sampled}", sw.score))
                .a(a.clone())
                .b(b.clone())
                .nums(vec![sw.score as f64])
                .sketch(table(&a, &b, &sw, m + 1, true)),
        );
        let mut sk = rows(&sw, "its best matching stretch");
        sk.push(Shape::text("title", 0.0, 0.55, format!("local alignment, score {}", sw.score)).info("Smith–Waterman: the best-scoring stretch of each sequence."));
        let local_note = if sw.columns() == 0 {
            "The local alignment is empty: the two sequences share no letter at all, so no stretch scores above zero.".to_string()
        } else {
            format!("The local alignment: {} over {}, {} columns from letter {} of the first sequence and letter {} of the second, score {} with {:.0}% identity. {}", sw.a, sw.b, sw.columns(), sw.from.0 + 1, sw.from.1 + 1, sw.score, sw.identity() * 100.0, if sw.a == nw.a && sw.b == nw.b { "Here it is the same as the global one, because these two are alike from end to end." } else { "The global one had to pay for everything outside this stretch; the local one simply leaves it out." })
        };
        steps.push(step("local", local_note).a(sw.a.clone()).b(sw.b.clone()).nums(vec![sw.score as f64, sw.identity()]).sketch(sk));
        let mut sk = rows(&nw, "aligned end to end");
        sk.push(Shape::text("title", 0.0, 0.55, format!("{:.1}% identical", nw.identity() * 100.0)).info("The share of the global alignment's columns where both sequences have the same letter."));
        steps.push(
            step("done", format!("Global: score {}, {:.1}% identity over {} columns with {} gap column{}. Local: score {} over {} columns. Use the global kind for two sequences that should match from end to end, such as two versions of one gene, and the local kind to find a shared piece inside longer, otherwise different sequences. The scores used here are the simplest; real work uses tables of how often each change happens and a cheaper price for making a gap longer.", nw.score, nw.identity() * 100.0, nw.columns(), nw.gaps(), if nw.gaps() == 1 { "" } else { "s" }, sw.score, sw.columns()))
                .a(nw.a.clone())
                .b(nw.b.clone())
                .nums(vec![nw.score as f64, sw.score as f64])
                .sketch(sk)
                .chart(chart(None)),
        );

        let out = obj! {
            "first" => a.as_str(),
            "second" => b.as_str(),
            "second_was_made" => given.is_empty(),
            "scoring" => obj! { "match" => MATCH as i64, "mismatch" => MISMATCH as i64, "gap" => GAP as i64 },
            "global" => obj! {
                "method" => "Needleman–Wunsch",
                "score" => nw.score as i64,
                "first" => nw.a.as_str(),
                "between" => middle(&nw),
                "second" => nw.b.as_str(),
                "columns" => nw.columns(),
                "matches" => nw.matches(),
                "mismatches" => nw.mismatches(),
                "gaps" => nw.gaps(),
                "identity" => nw.identity(),
            },
            "local" => obj! {
                "method" => "Smith–Waterman",
                "score" => sw.score as i64,
                "first" => sw.a.as_str(),
                "between" => middle(&sw),
                "second" => sw.b.as_str(),
                "first_from" => sw.from.0 + 1,
                "second_from" => sw.from.1 + 1,
                "identity" => sw.identity(),
            },
        };
        Run { process: "compare".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_scores_by_hand() {
        // Four equal letters: +4.
        assert_eq!(global("ACGT", "ACGT").score, 4);
        // Nothing in common: four mismatches (−4) beat any gaps.
        let g = global("AAAA", "TTTT");
        assert_eq!((g.score, g.gaps()), (-4, 0));
        // One letter missing: three matches and one gap, 3 − 2 = 1.
        let g = global("ACGT", "AGT");
        assert_eq!((g.score, g.a.as_str(), g.b.as_str()), (1, "ACGT", "A-GT"));
        // Six matches and a gap: 6 − 2 = 4.
        let g = global("GATTACA", "GATACA");
        assert_eq!((g.score, g.matches(), g.gaps(), g.mismatches()), (4, 6, 1, 0));
        assert!((g.identity() - 6.0 / 7.0).abs() < 1e-12);
        // Against nothing but one letter: the corner of the table.
        assert_eq!(global("ACG", "A").score, 1 - 4);
        // The first row and column are multiples of the gap price.
        let g = global("AC", "GTA");
        assert_eq!(&g.table[..4], &[0, -2, -4, -6]);
        assert_eq!((g.table[4], g.table[8]), (-2, -4));
    }

    #[test]
    fn the_rows_spell_the_sequences_and_add_up() {
        let (a, b) = ("ATGGCTAGCAAGGGCGAGG", "ATGCTAGGAAGGCGCGAG");
        let g = global(a, b);
        assert_eq!(g.a.replace('-', ""), a);
        assert_eq!(g.b.replace('-', ""), b);
        assert_eq!(g.score, g.matches() as i32 * MATCH + g.mismatches() as i32 * MISMATCH + g.gaps() as i32 * GAP);
        assert_eq!((g.path.first(), g.path.last()), (Some(&(0, 0)), Some(&(a.len(), b.len()))));
    }

    #[test]
    fn local_finds_the_shared_piece() {
        let l = local("TTTACGTTT", "GGACGGG");
        assert_eq!((l.score, l.a.as_str(), l.b.as_str(), l.from), (3, "ACG", "ACG", (3, 2)));
        let l = local("AAAA", "TTTT");
        assert_eq!((l.score, l.columns()), (0, 0));
        // A local score is never below the global one.
        assert!(local("GATTACA", "GCATGCT").score >= global("GATTACA", "GCATGCT").score);
    }

    #[test]
    fn the_made_copy_is_close_and_the_same_each_time() {
        let dna = Compare.example();
        let (copy, changed, removed) = mutated_copy(dna);
        assert_eq!(mutated_copy(dna).0, copy);
        assert_eq!(copy.len(), dna.len() - removed);
        assert_eq!((changed, removed), (2, 2));
        let g = global(dna, &copy);
        assert_eq!(g.gaps(), 2);
        assert!(g.identity() > 0.8);
        let r = Compare.run(dna, &Params::default());
        assert!((6..=40).contains(&r.steps.len()));
        // A given second sequence is used as it is.
        let mut p = Params::default();
        p.set_letters("second", "GATACA");
        let r = Compare.run("GATTACA", &p);
        assert_eq!(r.out.at(&["global", "score"]).and_then(|s| s.as_i64()), Some(4));
    }
}
