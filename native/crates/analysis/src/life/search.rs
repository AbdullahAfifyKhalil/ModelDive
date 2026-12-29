//! Database search in the manner of BLAST: the query is cut into words, exact word hits are
//! found through an index of the database, each hit is extended without gaps until the score
//! drops, the best entry is aligned with gaps (Smith-Waterman), and scores become bit scores
//! and E-values with the Karlin-Altschul formula. The database is six short teaching sequences
//! written for this app; they are not real genes.

use super::sequencing::{segment, xpos};
use super::{mark, step, Chart, Group, Param, Params, Process, Shape};
use crate::bio5::{revcomp, Run};
use modeldive_core::{obj, Json};
use std::collections::BTreeMap;

pub struct Search;

const PARAMS: &[Param] = &[Param::whole("word", mark("Word length"), "Database search: the length of the words that must match exactly to start a hit.", 7.0, 4.0, 11.0)];

/// The example query: a teaching sequence made for this app.
pub const QUERY: &str = "GCATCTACGAAGTTAGTGGAAGGAATTAATCTCCGCGAGTACGCAAGATTGTGCGGTTCTGTTCTTGTTCGACCACGGATGCGGCTGGTTAGGCCA";

/// One entry of the teaching database.
pub struct Entry {
    pub name: &'static str,
    pub what: &'static str,
    pub seq: &'static str,
}

/// The database: teaching sequences made for this app, none of them a real gene.
pub const DATABASE: [Entry; 6] = [
    Entry { name: "T1 distant", what: "a made-up sequence that shares only letters 61 to 84 of the example query", seq: "CGGCTAGCTAATTATAGACATCACACGGCGGTTCTTGTTCGACCACGGATGCGGTACACGCGTCGGACATGGAGGACAAC" },
    Entry { name: "T2 GC-rich", what: "a made-up sequence rich in G and C, unrelated to the example query", seq: "TGGATTGTCCGCGCTGCGGAGCCTCCGGTGAGGACCGGCACCTTCCGTGAACGGACGGCCAGGTCGTGTGGACCACCGCC" },
    Entry { name: "T3 changed copy", what: "the example query with five letters changed and two removed", seq: "GCATCTACGCAGTTAGTGGAAGGAATTTATCTCCGCGAGTACGCGAGATTGTGGTTCTGTTATTGTTCGACCACGGATGCGGCAGGTTAGGCCA" },
    Entry { name: "T4 AT-rich", what: "a made-up sequence rich in A and T, unrelated to the example query", seq: "TACGTTATGAATGAAGCTGAATTGAGAGTTATATATCAGCCTGTTCAAGTCTATGATTATAGAATCTAAG" },
    Entry { name: "T5 other strand", what: "a made-up sequence that holds letters 31 to 60 of the example query on the other strand (reverse complement)", seq: "CCGCGTACGGTCTCTTGGTCAGGATAAGAACCGCACAATCTTGCGTACTCGCGGAGCCGCCTGGATGGCGACTTAGACCT" },
    Entry { name: "T6 unrelated", what: "a made-up sequence with even letters, unrelated to the example query", seq: "AGCACGCCATTCAATAACGCAAGGATCACCTCCAATTGCAATCCATTGTTACATGCGCAATTACTGAATATGGCCTGGCGCAGCGTAGGTGCATTACCATGACATTGCGA" },
];

pub const MATCH: i32 = 1;
pub const MISMATCH: i32 = -3;
/// Each letter of a gap, in the gapped alignment.
pub const GAP: i32 = -4;
/// An extension stops when the score has fallen this far below its best.
pub const X_DROP: i32 = 9;
/// K for ungapped +1/-3 scoring, as tabulated in NCBI BLAST (blastn, reward 1, penalty -3).
pub const K: f64 = 0.711;

/// Lambda for +1/-3 with the four letters equally common: the positive solution of
/// 1/4 e^(lambda) + 3/4 e^(-3 lambda) = 1, about 1.374 (the value NCBI BLAST tabulates).
pub fn lambda() -> f64 {
    let f = |l: f64| 0.25 * (l * f64::from(MATCH)).exp() + 0.75 * (l * f64::from(MISMATCH)).exp() - 1.0;
    let (mut lo, mut hi) = (0.5, 3.0);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// The bit score of a raw score: (lambda S - ln K) / ln 2.
pub fn bits(score: i32) -> f64 {
    (lambda() * f64::from(score) - K.ln()) / std::f64::consts::LN_2
}

/// How many hits this good chance alone would give: query length x database length x 2^-bits.
pub fn evalue(score: i32, query: usize, database: usize) -> f64 {
    query as f64 * database as f64 * 2f64.powf(-bits(score))
}

/// An ungapped stretch of the query against one entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hsp {
    pub entry: usize,
    /// On the query's other strand.
    pub minus: bool,
    /// Start in the query as searched (its reverse complement when `minus`), from 0.
    pub q: usize,
    /// Start in the entry, from 0.
    pub s: usize,
    pub len: usize,
    pub score: i32,
    pub same: usize,
}

/// What the word stage found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Found {
    /// Exact word hits: (entry, other strand, place in the query as searched, place in the entry).
    pub hits: Vec<(usize, bool, usize, usize)>,
    /// The best ungapped stretch of each entry.
    pub best: Vec<Option<Hsp>>,
    /// Distinct words in the index, and places filed.
    pub words: usize,
    pub places: usize,
}

/// Extend a word hit both ways without gaps, stopping when the score drops `X_DROP` below its best.
pub fn extend(q: &[u8], s: &[u8], qi: usize, si: usize, w: usize) -> (usize, usize, usize, i32) {
    let (mut right, mut run, mut best) = (0, 0, 0);
    for (k, (a, b)) in q[qi + w..].iter().zip(&s[si + w..]).enumerate() {
        run += if a == b { MATCH } else { MISMATCH };
        if run > best {
            best = run;
            right = k + 1;
        } else if best - run > X_DROP {
            break;
        }
    }
    let (mut left, mut run, mut best_left) = (0, 0, 0);
    for (k, (a, b)) in q[..qi].iter().rev().zip(s[..si].iter().rev()).enumerate() {
        run += if a == b { MATCH } else { MISMATCH };
        if run > best_left {
            best_left = run;
            left = k + 1;
        } else if best_left - run > X_DROP {
            break;
        }
    }
    (qi - left, si - left, left + w + right, w as i32 * MATCH + best + best_left)
}

/// Words, index, hits and ungapped extension over the whole database.
pub fn search(query: &str, w: usize) -> Found {
    let mut found = Found { best: vec![None; DATABASE.len()], ..Default::default() };
    if w == 0 || query.len() < w {
        return found;
    }
    let mut index: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    for (e, entry) in DATABASE.iter().enumerate() {
        for i in 0..=entry.seq.len().saturating_sub(w) {
            if let Some(word) = entry.seq.get(i..i + w) {
                index.entry(word).or_default().push((e, i));
                found.places += 1;
            }
        }
    }
    found.words = index.len();
    let other = revcomp(query);
    for (minus, q) in [(false, query), (true, other.as_str())] {
        for qi in 0..=q.len() - w {
            for &(e, si) in index.get(&q[qi..qi + w]).map_or(&[][..], |v| v.as_slice()) {
                found.hits.push((e, minus, qi, si));
            }
        }
    }
    // By entry, strand and diagonal, so that a hit inside a stretch already extended is skipped.
    let mut order = found.hits.clone();
    order.sort_by_key(|&(e, minus, qi, si)| (e, minus, si as isize - qi as isize, qi));
    let mut last: Option<(usize, bool, isize, usize)> = None;
    for (e, minus, qi, si) in order {
        let diag = si as isize - qi as isize;
        if matches!(last, Some((le, lm, ld, end)) if (le, lm, ld) == (e, minus, diag) && qi < end) {
            continue;
        }
        let q = if minus { other.as_bytes() } else { query.as_bytes() };
        let s = DATABASE[e].seq.as_bytes();
        let (q0, s0, len, score) = extend(q, s, qi, si, w);
        last = Some((e, minus, diag, q0 + len));
        let same = q[q0..q0 + len].iter().zip(&s[s0..s0 + len]).filter(|(a, b)| a == b).count();
        if found.best[e].is_none_or(|b| score > b.score) {
            found.best[e] = Some(Hsp { entry: e, minus, q: q0, s: s0, len, score, same });
        }
    }
    found
}

/// A gapped local alignment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Local {
    pub score: i32,
    /// The two rows, with `-` for a gap.
    pub a: String,
    pub b: String,
    /// Where it starts in each sequence, from 0.
    pub a_from: usize,
    pub b_from: usize,
    pub same: usize,
    pub gaps: usize,
}

/// Smith-Waterman with +1 / -3 and -4 for each gap letter.
pub fn smith_waterman(a: &str, b: &str) -> Local {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let (n, m) = (x.len(), y.len());
    let mut h = vec![0i32; (n + 1) * (m + 1)];
    let at = |i: usize, j: usize| i * (m + 1) + j;
    let (mut top, mut ti, mut tj) = (0, 0, 0);
    for i in 1..=n {
        for j in 1..=m {
            let d = h[at(i - 1, j - 1)] + if x[i - 1] == y[j - 1] { MATCH } else { MISMATCH };
            let v = d.max(h[at(i - 1, j)] + GAP).max(h[at(i, j - 1)] + GAP).max(0);
            h[at(i, j)] = v;
            if v > top {
                (top, ti, tj) = (v, i, j);
            }
        }
    }
    let mut out = Local { score: top, ..Default::default() };
    let (mut i, mut j) = (ti, tj);
    let (mut ra, mut rb) = (Vec::new(), Vec::new());
    while i > 0 && j > 0 && h[at(i, j)] > 0 {
        let v = h[at(i, j)];
        if v == h[at(i - 1, j - 1)] + if x[i - 1] == y[j - 1] { MATCH } else { MISMATCH } {
            out.same += usize::from(x[i - 1] == y[j - 1]);
            ra.push(x[i - 1]);
            rb.push(y[j - 1]);
            i -= 1;
            j -= 1;
        } else if v == h[at(i - 1, j)] + GAP {
            ra.push(x[i - 1]);
            rb.push(b'-');
            out.gaps += 1;
            i -= 1;
        } else {
            ra.push(b'-');
            rb.push(y[j - 1]);
            out.gaps += 1;
            j -= 1;
        }
    }
    ra.reverse();
    rb.reverse();
    out.a = String::from_utf8_lossy(&ra).into_owned();
    out.b = String::from_utf8_lossy(&rb).into_owned();
    (out.a_from, out.b_from) = (i, j);
    out
}

const ROW: [u8; 3] = [80, 96, 130];
const PLUS: [u8; 3] = [90, 200, 120];
const MINUS: [u8; 3] = [250, 160, 80];
/// The longest entry, for the scale of the rows.
const WIDEST: usize = 120;

fn xdb(i: usize) -> f32 {
    xpos(i, WIDEST)
}

struct Scene<'a> {
    query: &'a str,
    w: usize,
    found: &'a Found,
    local: Option<&'a Local>,
}

impl Scene<'_> {
    /// `hits`: draw the word hits; `extended`: how many entries have their best stretch drawn;
    /// `aligned`: draw the gapped alignment.
    fn draw(&self, hits: bool, extended: usize, aligned: bool) -> Vec<Shape> {
        let n = self.query.len();
        let mut v = vec![segment("qy", self.query, 0, n, 0.92, format!("The query, {n} letters."))];
        for (e, entry) in DATABASE.iter().enumerate() {
            let y = 0.66 - e as f32 * 0.2;
            let len = entry.seq.len();
            v.push(Shape::block(format!("db{e}"), (xdb(0) + xdb(len - 1)) / 2.0, y, 0.92 * len as f32 / WIDEST as f32, 0.04, ROW).label(entry.name).info(format!("{}: {len} letters, {}. A teaching sequence, not a real gene.", entry.name, entry.what)));
            if hits {
                for (k, &(_, minus, qi, si)) in self.found.hits.iter().filter(|h| h.0 == e).take(40).enumerate() {
                    v.push(Shape::dot(format!("h{e}_{k}"), xdb(si + self.w / 2), y + 0.055, 0.011, if minus { MINUS } else { PLUS }).z(0.03).info(format!(
                        "Word hit: {} letters at {} of the query{} are the same as letters {} to {} of {}.",
                        self.w,
                        qi + 1,
                        if minus { " (other strand)" } else { "" },
                        si + 1,
                        si + self.w,
                        entry.name
                    )));
                }
            }
            if let Some(h) = self.found.best[e].filter(|_| e < extended) {
                let color = if h.minus { MINUS } else { PLUS };
                v.push(Shape::block(format!("hsp{e}"), (xdb(h.s) + xdb(h.s + h.len - 1)) / 2.0, y, 0.92 * h.len as f32 / WIDEST as f32, 0.026, color).z(0.02).info(format!(
                    "Best stretch without gaps: letters {} to {} of {}, score {}, {} of {} letters the same{}.",
                    h.s + 1,
                    h.s + h.len,
                    entry.name,
                    h.score,
                    h.same,
                    h.len,
                    if h.minus { ", on the query's other strand" } else { "" }
                )));
                // Where that stretch lies on the query as given.
                let from = if h.minus { n.saturating_sub(h.q + h.len) } else { h.q };
                let mid = (xpos(from, n) + xpos((from + h.len).saturating_sub(1).min(n.saturating_sub(1)), n)) / 2.0;
                v.push(Shape::dot(format!("qd{e}"), mid, 0.85, 0.014, color).z(0.03).info(format!("Letters {} to {} of the query match {}.", from + 1, from + h.len, entry.name)));
                v.push(Shape::dot(format!("sd{e}"), (xdb(h.s) + xdb(h.s + h.len - 1)) / 2.0, y + 0.03, 0.014, color).z(0.05).info(format!("The matching stretch of {}.", entry.name)));
                v.push(Shape::link(format!("lk{e}"), format!("qd{e}"), format!("sd{e}"), color));
            }
        }
        if let Some(l) = self.local.filter(|l| aligned && !l.a.is_empty()) {
            let cut = |s: &str| -> String { s.chars().take(110).map(|c| if c == '-' { ' ' } else { c }).collect() };
            let apart = 1.84 / l.a.len().clamp(40, 110) as f32;
            v.push(Shape::text("tal", -0.6, -0.56, "Gapped alignment of the best entry").info("Smith-Waterman: the best-scoring pair of stretches when gaps are allowed."));
            let (a, b) = (cut(&l.a), cut(&l.b));
            if !a.trim().is_empty() && !b.trim().is_empty() {
                v.push(Shape::strand("al", a, -0.7, format!("The query, from letter {} on, as aligned. An empty place is a gap.", l.a_from + 1)).from(-0.92, apart));
                v.push(Shape::strand("bl", b, -0.82, format!("The entry, from letter {} on, as aligned. An empty place is a gap.", l.b_from + 1)).from(-0.92, apart));
            }
        }
        v
    }
}

impl Process for Search {
    fn key(&self) -> &'static str {
        "search"
    }
    fn name(&self) -> &'static str {
        mark("Database search (BLAST-style)")
    }
    fn about(&self) -> &'static str {
        mark("A sequence is looked up in a database: short exact words find candidates, the matches are extended, scored, and judged against chance.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        QUERY
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = dna.len();
        let w = params.whole(self, "word").clamp(4, 11);
        let total: usize = DATABASE.iter().map(|e| e.seq.len()).sum();
        if n < w {
            let note = format!("This query has {n} letters, too few to search with: a hit starts from a word of {w} letters that matches exactly, so the query must have at least {w}. Please give a longer sequence or a shorter word.");
            let sketch = vec![segment("qy", dna, 0, n, 0.0, format!("The query given, {n} letters."))];
            return Run { process: "search".into(), dna: dna.to_string(), steps: vec![step("short", note).a(dna).sketch(sketch)], out: obj! { "too_short" => true, "needed" => w } };
        }
        let found = search(dna, w);
        let other = revcomp(dna);
        let mut ranked: Vec<Hsp> = found.best.iter().flatten().copied().collect();
        ranked.sort_by(|a, b| b.score.cmp(&a.score).then(a.entry.cmp(&b.entry)));
        let top = ranked.first().copied();
        let local = top.map(|h| smith_waterman(if h.minus { &other } else { dna }, DATABASE[h.entry].seq));
        let scene = Scene { query: dna, w, found: &found, local: local.as_ref() };
        let lam = lambda();
        let chart = |upto: usize, in_bits: bool| Chart {
            title: if in_bits { "Bit score of each entry".into() } else { "Best ungapped score of each entry".into() },
            x: "entry".into(),
            y: if in_bits { "bits".into() } else { "score".into() },
            lines: vec![(
                if in_bits { "bits".into() } else { "score".into() },
                [100, 160, 250],
                (0..upto.min(DATABASE.len())).map(|e| ((e + 1) as f64, found.best[e].map_or(0.0, |h| if in_bits { bits(h.score).max(0.0) } else { f64::from(h.score) }))).collect(),
            )],
            points: Vec::new(),
            mark: top.map(|h| (h.entry + 1) as f64),
        };
        let mut steps = Vec::new();
        steps.push(
            step(
                "database",
                format!(
                    "The query ({n} letters) is looked up in a small database: {} teaching sequences of {total} letters in all, written for this app. They are not real genes; one is a changed copy of the example query, one holds a piece of it on the other strand, one shares a short piece, three are unrelated.",
                    DATABASE.len()
                ),
            )
            .a(dna)
            .sketch(scene.draw(false, 0, false)),
        );
        steps.push(
            step(
                "words",
                format!(
                    "The query is cut into every word of {w} letters, each shifted by one letter: {} words, and as many again from its other strand, since a match may lie on either. The first is {}.",
                    n + 1 - w,
                    &dna[..w]
                ),
            )
            .a(dna)
            .b(dna[..w].to_string())
            .span(0, w, "word")
            .nums(vec![(n + 1 - w) as f64])
            .sketch(scene.draw(false, 0, false)),
        );
        steps.push(
            step(
                "index",
                format!("The database was filed ahead of time: each of its words of {w} letters with where it stands, {} different words at {} places. Looking up a query word is then one step, not a walk through {total} letters.", found.words, found.places),
            )
            .nums(vec![found.words as f64, found.places as f64])
            .sketch(scene.draw(false, 0, false)),
        );
        let per: Vec<usize> = (0..DATABASE.len()).map(|e| found.hits.iter().filter(|h| h.0 == e).count()).collect();
        let chance = 2.0 * (n + 1 - w) as f64 * found.places as f64 / 4f64.powi(w as i32);
        steps.push(
            step(
                "hits",
                format!(
                    "Every query word is looked up: {} exact word hits ({}). Chance alone would give about {chance:.1} with words this short, so a hit is only a place to look closer.",
                    found.hits.len(),
                    DATABASE.iter().zip(&per).map(|(e, k)| format!("{} {k}", e.name)).collect::<Vec<_>>().join(", ")
                ),
            )
            .nums(per.iter().map(|&k| k as f64).collect())
            .sketch(scene.draw(true, 0, false)),
        );
        for (e, entry) in DATABASE.iter().enumerate() {
            let note = match found.best[e] {
                Some(h) => format!(
                    "{}: every word hit ({} here) is extended letter by letter in both directions, +1 for the same letter and -3 for a different one, until the score has fallen {X_DROP} below its best. The best stretch: {} letters, {} the same, score {}{}.",
                    entry.name,
                    per[e],
                    h.len,
                    h.same,
                    h.score,
                    if h.minus { ", on the query's other strand" } else { "" }
                ),
                None => format!("{}: no word of {w} letters is shared with the query, so there is nothing to extend. With a shorter word a weak likeness might still be found.", entry.name),
            };
            let (a, b) = found.best[e].map_or((String::new(), String::new()), |h| ((if h.minus { &other } else { dna })[h.q..h.q + h.len].to_string(), entry.seq[h.s..h.s + h.len].to_string()));
            steps.push(step("extend", note).at(e).a(a).b(b).nums(vec![found.best[e].map_or(0.0, |h| f64::from(h.score))]).sketch(scene.draw(true, e + 1, false)).chart(chart(e + 1, false)));
        }
        let all = DATABASE.len();
        steps.push(
            step(
                "rank",
                match top {
                    Some(h) => format!(
                        "Ranked by score: {}. The best is {} ({}).",
                        ranked.iter().map(|h| format!("{} {}", DATABASE[h.entry].name, h.score)).collect::<Vec<_>>().join(", "),
                        DATABASE[h.entry].name,
                        DATABASE[h.entry].what
                    ),
                    None => "No entry shares a word with the query, so there is nothing to rank: the search ends without a hit.".to_string(),
                },
            )
            .sketch(scene.draw(true, all, false))
            .chart(chart(all, false)),
        );
        if let (Some(h), Some(l)) = (top, local.as_ref()) {
            let cols = l.a.len();
            steps.push(
                step(
                    "gapped",
                    format!(
                        "The best entry is aligned again with gaps allowed (Smith-Waterman, +1, -3, and -4 for each gap letter). Score {} against {} without gaps: {cols} columns, {} letters the same ({:.0} %), {} gap letters.",
                        l.score,
                        h.score,
                        l.same,
                        100.0 * l.same as f64 / cols.max(1) as f64,
                        l.gaps
                    ),
                )
                .a(l.a.clone())
                .b(l.b.clone())
                .nums(vec![f64::from(l.score), l.same as f64, l.gaps as f64])
                .sketch(scene.draw(false, all, true))
                .chart(chart(all, false)),
            );
        }
        steps.push(
            step(
                "statistics",
                match top {
                    Some(h) => format!(
                        "Is it more than chance? Karlin and Altschul: bits = (lambda x S - ln K) / ln 2 and E = query length x database length / 2^bits. For +1/-3 and equally common letters lambda = {lam:.3} (solved from its equation) and K = {K} (from NCBI's table for ungapped scoring). {} scores {} = {:.1} bits, E = {:.1e}: that many hits this good are expected by chance in {total} letters. The gapped score is put through the same lambda and K, which is an approximation, and no correction is made for the ends.",
                        DATABASE[h.entry].name,
                        h.score,
                        bits(h.score),
                        evalue(h.score, n, total)
                    ),
                    None => format!("With no hit there is nothing to judge. For the record: bits = (lambda x S - ln K) / ln 2 with lambda = {lam:.3} and K = {K} for +1/-3 scoring, and E = query length x database length / 2^bits."),
                },
            )
            .nums(top.map_or(Vec::new(), |h| vec![bits(h.score), evalue(h.score, n, total)]))
            .sketch(scene.draw(false, all, true))
            .chart(chart(all, true)),
        );
        let good = ranked.iter().filter(|h| evalue(h.score, n, total) < 0.01).count();
        steps.push(
            step(
                "done",
                format!(
                    "The search is done: {} of {} entries have a stretch in common with the query, {good} of them with E below 0.01, the usual line for a likeness worth believing. An unrelated entry can still share a word by chance; its E-value near or above 1 says so.",
                    ranked.len(),
                    DATABASE.len()
                ),
            )
            .sketch(scene.draw(false, all, true))
            .chart(chart(all, true)),
        );
        let out = obj! {
            "query_length" => n,
            "database_letters" => total,
            "word" => w,
            "word_hits" => found.hits.len(),
            "lambda" => lam,
            "k" => K,
            "hits" => Json::Array(ranked.iter().map(|h| obj! {
                "entry" => DATABASE[h.entry].name,
                "about" => DATABASE[h.entry].what,
                "strand" => if h.minus { "minus" } else { "plus" },
                "score" => i64::from(h.score),
                "length" => h.len,
                "same" => h.same,
                "bits" => bits(h.score),
                "evalue" => evalue(h.score, n, total),
            }).collect()),
            "best" => top.map_or("", |h| DATABASE[h.entry].name),
            "gapped" => local.as_ref().map_or(Json::Null, |l| obj! {
                "score" => i64::from(l.score),
                "query" => l.a.as_str(),
                "entry" => l.b.as_str(),
                "same" => l.same,
                "gap_letters" => l.gaps,
                "bits_approximate" => bits(l.score),
            }),
            "note" => "The database is six teaching sequences made for this app, not real genes. Lambda is solved for +1/-3; K = 0.711 is NCBI's tabulated ungapped value; the same pair is used for the gapped score as an approximation.",
        };
        Run { process: "search".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_database_is_what_it_says() {
        for e in &DATABASE {
            assert!((60..=120).contains(&e.seq.len()), "{}", e.name);
            assert!(e.seq.len() <= WIDEST && e.seq.bytes().all(|c| b"ACGT".contains(&c)), "{}", e.name);
        }
        assert!(QUERY.len() <= 120);
        // T3: the query with two letters removed and five changed.
        let copy = DATABASE[2].seq;
        let cut = format!("{}{}", &QUERY[..52], &QUERY[54..]);
        assert_eq!(copy.len(), cut.len());
        assert_eq!(copy.bytes().zip(cut.bytes()).filter(|(a, b)| a != b).count(), 5);
        // T5 holds letters 31 to 60 on the other strand; T1 letters 61 to 84 as they are.
        assert!(DATABASE[4].seq.contains(&revcomp(&QUERY[30..60])));
        assert!(DATABASE[0].seq.contains(&QUERY[60..84]));
    }

    #[test]
    fn lambda_solves_its_equation() {
        let l = lambda();
        assert!((0.25 * l.exp() + 0.75 * (-3.0 * l).exp() - 1.0).abs() < 1e-12);
        assert!((l - 1.374).abs() < 0.001, "{l}");
        // 20 matches: (1.374 x 20 + 0.341) / 0.693 = 40.1 bits.
        assert!((bits(20) - 40.1).abs() < 0.1, "{}", bits(20));
        assert!(evalue(30, 96, 500) < evalue(20, 96, 500));
    }

    #[test]
    fn the_changed_copy_is_the_best_hit_and_the_other_strand_is_found() {
        for w in [4, 7, 11] {
            let f = search(QUERY, w);
            let best = f.best.iter().flatten().max_by_key(|h| h.score).unwrap();
            assert_eq!(DATABASE[best.entry].name, "T3 changed copy", "word {w}");
            assert!(!best.minus);
            let rc = f.best[4].unwrap();
            assert!(rc.minus && rc.score == 30 && rc.len == 30, "{rc:?}");
            let part = f.best[0].unwrap();
            assert!(!part.minus && part.score >= 24, "{part:?}");
        }
        let r = Search.run(QUERY, &Params::default());
        assert_eq!(r.out.get("best"), Some(&Json::from("T3 changed copy")));
    }

    #[test]
    fn extension_stops_when_the_score_drops() {
        // 12 the same, then nothing alike: the stretch is the 12.
        let (q0, s0, len, score) = extend(b"ACGTACGTACGTAAAAAAAAAAAA", b"ACGTACGTACGTCCCCCCCCCCCC", 2, 2, 4);
        assert_eq!((q0, s0, len, score), (0, 0, 12, 12));
        // One mismatch in the middle is crossed: 8 + 8 - 3.
        let (_, _, len, score) = extend(b"ACGTACGTTACGTACGT", b"ACGTACGTAACGTACGT", 0, 0, 4);
        assert_eq!((len, score), (17, 13));
    }

    #[test]
    fn the_gapped_alignment_bridges_the_two_missing_letters() {
        let l = smith_waterman(QUERY, DATABASE[2].seq);
        assert_eq!(l.gaps, 2);
        assert_eq!(l.a.len(), QUERY.len());
        assert_eq!(l.same, 94 - 5);
        assert_eq!(l.score, 89 - 15 - 8);
        assert_eq!(l.b.matches('-').count(), 2);
        let f = search(QUERY, 7);
        assert!(l.score > f.best[2].unwrap().score);
        let same = smith_waterman("TTTACGTACGTTT", "GGACGTACGGG");
        assert_eq!((same.score, same.a.as_str(), same.a_from, same.b_from), (7, "ACGTACG", 3, 2));
    }

    #[test]
    fn too_short_says_so() {
        let r = Search.run("ACG", &Params::default());
        assert_eq!(r.steps.len(), 1);
        assert!(r.steps[0].note.contains("too few"));
    }
}
