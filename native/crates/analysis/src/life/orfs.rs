//! Reading frames and genes: the six ways to read a piece of DNA three letters at a time, every
//! open frame from an ATG to a stop, the longest one translated, and what the letters themselves
//! say (GC content, GC skew, which codons the frame uses).

use super::{mark, step, Chart, Group, Param, Params, Process, Shape};
use crate::bio5::{amino_name, hydrophobic, revcomp, translate_from, Run};
use modeldive_core::{obj, Json};
use std::collections::BTreeMap;

pub struct Orfs;

const PARAMS: &[Param] = &[Param::whole("min", mark("Shortest frame"), "Reading frames only: the fewest codons an open frame must have to be listed.", 5.0, 3.0, 60.0)];

pub const FRAMES: [&str; 6] = ["+1", "+2", "+3", "−1", "−2", "−3"];
const ROWS: [f32; 6] = [0.64, 0.52, 0.40, 0.22, 0.10, -0.02];
const SHOWN: usize = 100;
const MARKS: usize = 25;

fn is_stop(c: &[u8]) -> bool {
    matches!(c, b"TAA" | b"TAG" | b"TGA")
}

/// An open reading frame on one strand.
#[derive(Clone, Debug, PartialEq)]
pub struct Orf {
    /// 0..3 on the given strand, 3..6 on the other.
    pub frame: usize,
    /// Where its ATG starts on its own strand (0-based).
    pub start: usize,
    /// One past its last letter on its own strand (the stop codon included when there is one).
    pub end: usize,
    /// Codons from the ATG up to, not counting, the stop.
    pub codons: usize,
    /// Whether a stop codon ends it (otherwise it runs off the end of the sequence).
    pub stopped: bool,
}

/// What one frame of one strand holds: where its ATGs and stops are and the open frames between.
pub struct Frame {
    pub starts: Vec<usize>,
    pub stops: Vec<usize>,
    pub orfs: Vec<Orf>,
}

/// Read `strand` from `offset` (0, 1 or 2), three letters at a time.
pub fn read_frame(strand: &str, offset: usize, frame: usize, min: usize) -> Frame {
    let b = strand.as_bytes();
    let (mut starts, mut stops, mut orfs) = (Vec::new(), Vec::new(), Vec::new());
    let mut open: Option<usize> = None;
    let mut k = offset;
    while k + 3 <= b.len() {
        let c = &b[k..k + 3];
        if c == b"ATG" {
            starts.push(k);
            open.get_or_insert(k);
        } else if is_stop(c) {
            stops.push(k);
            if let Some(s) = open.take() {
                if (k - s) / 3 >= min {
                    orfs.push(Orf { frame, start: s, end: k + 3, codons: (k - s) / 3, stopped: true });
                }
            }
        }
        k += 3;
    }
    if let Some(s) = open {
        if (k - s) / 3 >= min {
            orfs.push(Orf { frame, start: s, end: k, codons: (k - s) / 3, stopped: false });
        }
    }
    Frame { starts, stops, orfs }
}

/// All six frames: three of the strand as given, three of its reverse complement.
pub fn six_frames(dna: &str, min: usize) -> Vec<Frame> {
    let back = revcomp(dna);
    (0..6).map(|f| read_frame(if f < 3 { dna } else { &back }, f % 3, f, min)).collect()
}

/// GC content and GC skew, (G − C) / (G + C), in windows: (centre 1-based, content, skew).
pub fn gc_windows(dna: &str, width: usize, stride: usize) -> Vec<(f64, f64, f64)> {
    let b = dna.as_bytes();
    let width = width.clamp(1, b.len().max(1));
    if b.is_empty() {
        return Vec::new();
    }
    (0..=b.len() - width)
        .step_by(stride.max(1))
        .map(|s| {
            let g = b[s..s + width].iter().filter(|&&c| c == b'G').count() as f64;
            let c = b[s..s + width].iter().filter(|&&c| c == b'C').count() as f64;
            (s as f64 + (width as f64 + 1.0) / 2.0, (g + c) / width as f64, if g + c > 0.0 { (g - c) / (g + c) } else { 0.0 })
        })
        .collect()
}

struct Board<'a> {
    dna: &'a str,
    n: usize,
    frames: &'a [Frame],
    longest: Option<&'a Orf>,
}

impl Board<'_> {
    /// Where a letter of the given strand stands on the board.
    fn x(&self, at: f32) -> f32 {
        -0.9 + 1.8 * at / self.n.max(1) as f32
    }
    /// The stretch of the given strand that letters `from..to` of frame `f`'s strand cover.
    fn span(&self, f: usize, from: usize, to: usize) -> (f32, f32) {
        let (a, b) = if f < 3 { (from, to) } else { (self.n - to.min(self.n), self.n - from.min(self.n)) };
        ((self.x(a as f32) + self.x(b as f32)) / 2.0, (self.x(b as f32) - self.x(a as f32)) / 2.0)
    }
    fn dna(&self) -> Shape {
        if self.n <= SHOWN {
            Shape::strand("d", self.dna, 0.86, format!("The DNA as given, {} letters, 5' to 3'.", self.n)).from(self.x(0.5), 1.8 / self.n.max(1) as f32)
        } else {
            Shape::block("dna", 0.0, 0.86, 0.9, 0.02, [120, 126, 140]).label(format!("{} letters", self.n)).info(format!("The whole DNA, {} letters, 5' to 3'. The six rows below read it in the six frames.", self.n))
        }
    }
    /// The six rows; `lit` is the frame being read.
    fn rows(&self, upto: usize, lit: Option<usize>) -> Vec<Shape> {
        let mut out = Vec::new();
        for (f, fr) in self.frames.iter().enumerate() {
            let y = ROWS[f];
            let color = if lit == Some(f) { [86, 92, 110] } else { [48, 52, 62] };
            out.push(Shape::block(format!("f{f}"), 0.0, y, 0.9, 0.04, color).label(FRAMES[f]).info(format!("Frame {}: {} start codons, {} stop codons, {} open frames long enough.", FRAMES[f], fr.starts.len(), fr.stops.len(), fr.orfs.len())));
            if f >= upto {
                continue;
            }
            for (k, &s) in fr.starts.iter().take(MARKS).enumerate() {
                let (x, hw) = self.span(f, s, s + 3);
                out.push(Shape::block(format!("a{f}_{k}"), x, y, hw.max(0.004), 0.04, [90, 200, 120]).z(0.02).info(format!("ATG, a start codon, at letter {} of frame {}'s strand.", s + 1, FRAMES[f])));
            }
            for (k, &s) in fr.stops.iter().take(MARKS).enumerate() {
                let (x, hw) = self.span(f, s, s + 3);
                out.push(Shape::block(format!("z{f}_{k}"), x, y, hw.max(0.004), 0.04, [240, 110, 110]).z(0.02).info(format!("A stop codon at letter {} of frame {}'s strand.", s + 1, FRAMES[f])));
            }
            for (k, o) in fr.orfs.iter().take(10).enumerate() {
                let (x, hw) = self.span(f, o.start, o.end);
                let best = self.longest == Some(o);
                out.push(
                    Shape::block(format!("o{f}_{k}"), x, y, hw.max(0.004), 0.018, if best { [250, 200, 90] } else { [100, 160, 250] })
                        .z(0.05)
                        .label(format!("{}", o.codons))
                        .info(format!("An open frame in {}: {} codons from letter {} to {}{}.", FRAMES[f], o.codons, o.start + 1, o.end, if o.stopped { "" } else { ", running off the end without a stop" })),
                );
            }
        }
        out.push(Shape::text("given", -0.97, 0.75, "given strand").info("Frames +1, +2 and +3 read the DNA as given, starting at its first, second and third letter."));
        out.push(Shape::text("other", -0.97, 0.31, "other strand").info("Frames −1, −2 and −3 read the other strand, which runs the opposite way."));
        out
    }
    fn protein(&self, protein: &str) -> Vec<Shape> {
        protein
            .chars()
            .take(60)
            .enumerate()
            .map(|(k, aa)| Shape::dot(format!("p{k}"), -0.885 + k as f32 * 0.03, -0.3, 0.012, if hydrophobic(aa) { [250, 200, 90] } else { [100, 160, 250] }).label(aa.to_string()).info(format!("{}, amino acid {} of the protein.", amino_name(aa), k + 1)))
            .collect()
    }
    fn gc(&self, win: &[(f64, f64, f64)], skew: bool) -> Vec<Shape> {
        let step = (win.len() / 60).max(1);
        win.iter()
            .step_by(step)
            .take(60)
            .enumerate()
            .map(|(k, &(at, content, sk))| {
                let (h, color) = if skew { (sk as f32 * 0.14, if sk >= 0.0 { [250, 200, 90] } else { [100, 160, 250] }) } else { (content as f32 * 0.28 - 0.14, [90, 200, 120]) };
                let (y, hh) = if skew { (-0.65 + h / 2.0, (h.abs() / 2.0).max(0.003)) } else { (-0.79 + (h + 0.14) / 2.0, ((h + 0.14) / 2.0).max(0.003)) };
                Shape::block(format!("g{k}"), self.x(at as f32 - 0.5), y, (0.9 / win.len().div_ceil(step).max(1) as f32 * 0.8).min(0.03), hh, color).info(format!("Around letter {at:.0}: {:.0}% G or C, skew {sk:+.2}.", content * 100.0))
            })
            .collect()
    }
}

impl Process for Orfs {
    fn key(&self) -> &'static str {
        "orfs"
    }
    fn name(&self) -> &'static str {
        mark("Reading frames and genes")
    }
    fn about(&self) -> &'static str {
        mark("DNA can be read in six frames; a long stretch from a start codon to a stop codon is a candidate gene.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "CCGTAATGGCTGAAGGTCTGCGTAAACCGGATTTCGAAGCGATCCTGCACTGAGGCTTACGGCTTGCCCTAAGTGGCTTTTAGCCG"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let min = params.whole(self, "min").clamp(3, 60);
        let n = dna.len();
        let back = revcomp(dna);
        if n < 3 {
            let note = format!("A reading frame is read three letters at a time, and this DNA has only {n}. Give at least three letters, better a few dozen, to see frames, starts and stops.");
            let sketch = vec![Shape::strand("d", dna, 0.5, format!("The DNA as given, {n} letters."))];
            return Run { process: "orfs".into(), dna: dna.to_string(), steps: vec![step("too short", note).a(dna).sketch(sketch)], out: obj! { "open_frames" => Json::Array(Vec::new()), "length" => n } };
        }
        let frames = six_frames(dna, min);
        let mut all: Vec<&Orf> = frames.iter().flat_map(|f| &f.orfs).collect();
        all.sort_by(|a, b| b.codons.cmp(&a.codons).then(a.frame.cmp(&b.frame)).then(a.start.cmp(&b.start)));
        let longest = all.first().copied();
        let board = Board { dna, n, frames: &frames, longest };
        let strand_of = |f: usize| if f < 3 { dna } else { back.as_str() };
        // Where on the given strand an open frame lies (1-based, both ends counted).
        let place = |o: &Orf| if o.frame < 3 { (o.start + 1, o.end) } else { (n - o.end + 1, n - o.start) };

        let width = if n < 10 { n } else { (n / 8).clamp(10, 60) };
        let win = gc_windows(dna, width, (width / 4).max(1));
        let count = |c: u8| dna.bytes().filter(|&x| x == c).count() as f64;
        let (g, c) = (count(b'G'), count(b'C'));
        let gc_all = (g + c) / n as f64;
        let skew_all = if g + c > 0.0 { (g - c) / (g + c) } else { 0.0 };
        let chart = |mark: Option<f64>| Chart {
            title: "GC content and GC skew".into(),
            x: "position (base)".into(),
            y: "share, and skew".into(),
            lines: vec![("GC content".into(), [90, 200, 120], win.iter().map(|w| (w.0, w.1)).collect()), ("GC skew".into(), [250, 200, 90], win.iter().map(|w| (w.0, w.2)).collect())],
            points: Vec::new(),
            mark,
        };
        let draw = |upto: usize, lit: Option<usize>, extra: Vec<Shape>| {
            let mut sk = vec![board.dna()];
            sk.extend(board.rows(upto, lit));
            sk.extend(extra);
            sk
        };
        let mut steps = Vec::new();

        steps.push(
            step("strands", format!("DNA has two strands that run in opposite directions. The given strand has {n} letters; the other is its reverse complement, read from its own start: A pairs with T, G with C, and the order is turned around. A gene may lie on either."))
                .a(dna)
                .b(back.clone())
                .sketch(draw(0, None, Vec::new())),
        );
        steps.push(
            step("frames", format!("The cell reads three letters at a time, so each strand can be read in three ways, starting at its first, second or third letter: six reading frames in all, {} whole codons in the first. In each one, ATG is where a protein may start and TAA, TAG or TGA is where it must stop. By chance a stop turns up about once in 21 codons, so a long stretch without one is worth a look.", n / 3))
                .a(dna)
                .b(back.clone())
                .sketch(draw(0, None, Vec::new())),
        );
        for (f, fr) in frames.iter().enumerate() {
            let s = strand_of(f);
            let codons = (s.len() - f % 3) / 3;
            let found = match fr.orfs.iter().max_by_key(|o| o.codons) {
                Some(o) => format!("{} open frame{} of at least {min} codons, the longest {} codons", fr.orfs.len(), if fr.orfs.len() == 1 { "" } else { "s" }, o.codons),
                None => format!("no open frame of at least {min} codons"),
            };
            let first: String = s[f % 3..].chars().take(12).collect::<Vec<char>>().chunks(3).map(|c| c.iter().collect::<String>()).collect::<Vec<_>>().join(" ");
            let mut st = step("frame", format!("Frame {}, {} strand from letter {}: it begins {first}… and holds {codons} codons, {} of them ATG (green) and {} stops (red): {found}.", FRAMES[f], if f < 3 { "the given" } else { "the other" }, f % 3 + 1, fr.starts.len(), fr.stops.len()))
                .at(f)
                .a(s)
                .nums(vec![fr.starts.len() as f64, fr.stops.len() as f64, fr.orfs.len() as f64])
                .sketch(draw(f + 1, Some(f), Vec::new()));
            for o in fr.orfs.iter().take(8) {
                st = st.span(o.start, o.end, "orf");
            }
            steps.push(st);
        }

        let listed: Vec<String> = all.iter().take(5).map(|o| format!("{} codons in frame {} (bases {}–{} of the given strand{})", o.codons, FRAMES[o.frame], place(o).0, place(o).1, if o.stopped { "" } else { ", no stop before the end" })).collect();
        let summary = if all.is_empty() {
            format!("No frame holds a stretch from an ATG of at least {min} codons. Lower the shortest length, or give a longer piece: real genes are hundreds of codons long, and a short random piece seldom has one.")
        } else {
            format!("All six frames together hold {} open frame{} of at least {min} codons, from an ATG to the next stop in the same frame: {}{}.", all.len(), if all.len() == 1 { "" } else { "s" }, listed.join("; "), if all.len() > 5 { "; and more" } else { "" })
        };
        steps.push(step("open frames", summary).a(dna).nums(vec![all.len() as f64]).sketch(draw(6, None, Vec::new())));

        let mut protein = String::new();
        let mut usage: Vec<(String, usize)> = Vec::new();
        if let Some(o) = longest {
            let s = strand_of(o.frame);
            let (from, to) = place(o);
            steps.push(
                step("longest", format!("The longest open frame is the best candidate for a gene: {} codons in frame {}, bases {from} to {to} of the given strand{}. {}", o.codons, FRAMES[o.frame], if o.frame < 3 { "" } else { " (read on the other strand, right to left)" }, if o.stopped { "It ends at a stop codon." } else { "The sequence ends before a stop codon comes, so the gene may go on beyond this piece." }))
                    .at(o.frame)
                    .a(s)
                    .b(&s[o.start..o.end])
                    .span(o.start, o.end, "orf")
                    .nums(vec![o.codons as f64])
                    .sketch(draw(6, Some(o.frame), Vec::new())),
            );
            protein = translate_from(&s[o.start..o.end], 0).0;
            let names: Vec<&str> = protein.chars().take(8).map(amino_name).collect();
            let oily = protein.chars().filter(|&a| hydrophobic(a)).count();
            steps.push(
                step("protein", format!("Translated codon by codon with the genetic code, it gives a chain of {} amino acids: {}{}. {oily} of them are water-fearing (gold), the rest are not (blue).", protein.len(), names.join("-"), if protein.len() > 8 { "-…" } else { "" }))
                    .a(&s[o.start..o.end])
                    .b(protein.clone())
                    .nums(vec![protein.len() as f64, oily as f64])
                    .sketch(draw(6, Some(o.frame), board.protein(&protein))),
            );
            let mut map: BTreeMap<&str, usize> = BTreeMap::new();
            let orf = &s[o.start..o.start + o.codons * 3];
            for k in (0..orf.len()).step_by(3) {
                *map.entry(&orf[k..k + 3]).or_default() += 1;
            }
            usage = map.iter().map(|(c, k)| (c.to_string(), *k)).collect();
            usage.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let top: Vec<String> = usage.iter().take(5).map(|(c, k)| format!("{c} ({}) {k}×", amino_name(crate::bio5::codon_aa(&crate::bio5::to_rna(c))))).collect();
            let third = orf.bytes().skip(2).step_by(3).filter(|c| matches!(c, b'G' | b'C')).count();
            steps.push(
                step("codon use", format!("Most amino acids can be written by several codons, and every organism has its favourites. This frame uses {} different codons of the 61 that code; the most used are {}. {:.0}% of its codons end in G or C (the third letter is the freest, so it shows the organism's taste best).", usage.len(), top.join(", "), 100.0 * third as f64 / o.codons.max(1) as f64))
                    .a(orf)
                    .b(protein.clone())
                    .nums(usage.iter().take(10).map(|u| u.1 as f64).collect())
                    .sketch(draw(6, Some(o.frame), board.protein(&protein))),
            );
        }

        steps.push(
            step("gc content", format!("Apart from the frames, the letters themselves say something. {:.1}% of this DNA is G or C. Looked at through a window of {width} letters that slides along, the share runs from {:.0}% to {:.0}%: genes and their surroundings often differ in it.", gc_all * 100.0, win.iter().map(|w| w.1).fold(1.0, f64::min) * 100.0, win.iter().map(|w| w.1).fold(0.0, f64::max) * 100.0))
                .a(dna)
                .nums(vec![gc_all])
                .sketch(draw(6, None, board.gc(&win, false)))
                .chart(chart(None)),
        );
        let flips = win.windows(2).filter(|w| w[0].2 * w[1].2 < 0.0).count();
        steps.push(
            step("gc skew", format!("GC skew asks which of the two is ahead on this strand: (G − C) / (G + C). Over the whole piece it is {skew_all:+.2} ({g:.0} G, {c:.0} C); window by window it changes sign {flips} time{}. In bacterial chromosomes the sign flips where copying starts and ends, which is how those places are found; in a short piece it is only a count.", if flips == 1 { "" } else { "s" }))
                .a(dna)
                .nums(vec![skew_all])
                .sketch(draw(6, None, board.gc(&win, true)))
                .chart(chart(None)),
        );
        let closing = match longest {
            Some(o) => format!("the longest has {} codons in frame {} and would make a protein of {} amino acids", o.codons, FRAMES[o.frame], protein.len()),
            None => "none is long enough to be listed".to_string(),
        };
        steps.push(
            step("done", format!("Six frames read, {} open frame{} of at least {min} codons found; {closing}. An open frame is only a candidate: whether it is a real gene takes more evidence, such as a promoter in front, similar genes in other species, or the RNA itself.", all.len(), if all.len() == 1 { "" } else { "s" }))
                .a(dna)
                .b(protein.clone())
                .nums(vec![all.len() as f64])
                .sketch(draw(6, longest.map(|o| o.frame), board.protein(&protein)))
                .chart(chart(None)),
        );

        let out = obj! {
            "length" => n,
            "min_codons" => min,
            "gc_content" => gc_all,
            "gc_skew" => skew_all,
            "window" => width,
            "open_frames" => Json::Array(all.iter().map(|o| obj! { "frame" => FRAMES[o.frame], "from" => place(o).0, "to" => place(o).1, "codons" => o.codons, "ends_at_stop" => o.stopped }).collect()),
            "longest_protein" => protein.as_str(),
            "codon_use" => Json::Array(usage.iter().map(|(c, k)| obj! { "codon" => c.as_str(), "count" => *k }).collect()),
        };
        Run { process: "orfs".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_open_frame_runs_from_atg_to_the_stop() {
        // ATG AAA CCC TAA in frame +1: 3 codons before the stop.
        let f = read_frame("ATGAAACCCTAAGG", 0, 0, 3);
        assert_eq!(f.orfs, vec![Orf { frame: 0, start: 0, end: 12, codons: 3, stopped: true }]);
        assert_eq!((f.starts.clone(), f.stops.clone()), (vec![0], vec![9]));
        // Too short for a minimum of 4.
        assert!(read_frame("ATGAAACCCTAAGG", 0, 0, 4).orfs.is_empty());
        // The other two frames see neither that start nor that stop.
        assert!(read_frame("ATGAAACCCTAAGG", 1, 1, 3).starts.is_empty());
        // A second ATG inside does not start a new frame; no stop: it runs off the end.
        let f = read_frame("CATGATGAAACCC", 1, 1, 3);
        assert_eq!(f.orfs, vec![Orf { frame: 1, start: 1, end: 13, codons: 4, stopped: false }]);
    }

    #[test]
    fn the_other_strand_is_read_too() {
        // The reverse complement of ATGAAACCCTAA is TTAGGGTTTCAT.
        let frames = six_frames("TTAGGGTTTCAT", 3);
        assert!(frames[0].orfs.is_empty() && frames[1].orfs.is_empty() && frames[2].orfs.is_empty());
        assert_eq!(frames[3].orfs.len(), 1);
        assert_eq!(frames[3].orfs[0].codons, 3);
        let mut p = Params::default();
        p.set_number("min", 3.0);
        let r = Orfs.run("TTAGGGTTTCAT", &p);
        assert_eq!(r.out.get("longest_protein").and_then(|p| p.as_str()), Some("MKP"));
        assert!((6..=40).contains(&r.steps.len()));
    }

    #[test]
    fn gc_content_and_skew_by_hand() {
        // GGGC: all four G or C; skew (3 − 1) / 4 = 0.5. ATAT: none.
        let w = gc_windows("GGGCATAT", 4, 4);
        assert_eq!(w.len(), 2);
        assert_eq!((w[0].1, w[0].2), (1.0, 0.5));
        assert_eq!((w[1].1, w[1].2), (0.0, 0.0));
        assert_eq!(w[0].0, 2.5);
        // CCCG leans the other way.
        assert_eq!(gc_windows("CCCG", 4, 1)[0].2, -0.5);
    }

    #[test]
    fn the_example_has_a_gene() {
        let r = Orfs.run(Orfs.example(), &Params::default());
        assert_eq!(r.out.get("longest_protein").and_then(|p| p.as_str()), Some("MAEGLRKPDFEAILH"));
    }
}
