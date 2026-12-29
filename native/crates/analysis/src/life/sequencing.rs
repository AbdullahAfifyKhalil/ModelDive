//! Sequencing by synthesis: clusters on a flow cell take one fluorescent base per cycle, a
//! camera reads the colour, and every call gets a Phred quality. The reads, their places and
//! their errors are simulated from a seeded generator; the letters come from the DNA given.

use super::{base_color, mark, step, Chart, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::Run;
use modeldive_core::{obj, Json};

pub struct Sequencing;

/// The longest read followed here (one cycle is one step).
pub const READ: usize = 24;
/// No quality is reported above this (as on real machines, which cap near Q40).
pub const Q_MAX: f64 = 40.0;
/// How many reads are drawn letter by letter.
const DRAWN: usize = 8;

const GREY: [u8; 3] = [150, 156, 170];

const PARAMS: &[Param] = &[
    Param::whole("reads", mark("Reads"), "Sequencing, assembly and variant calling: how many simulated reads to take.", 8.0, 4.0, 24.0),
    Param::number("error", mark("Error (%)"), "Sequencing and variant calling: the average chance, in percent, that a base is read wrongly.", 0.3, 0.0, 10.0),
];

/// The Phred quality of an error chance: Q = -10 log10 p, never above [`Q_MAX`].
pub fn phred(p: f64) -> f64 {
    if p <= 0.0 { Q_MAX } else { (-10.0 * p.log10()).clamp(0.0, Q_MAX) }
}

/// How the error chance grows along a read of `len` cycles: a quarter of the average at the
/// first cycle, rising in a straight line to 1.75 times the average at the last (mean 1).
pub fn ramp(i: usize, len: usize) -> f64 {
    if len < 2 { 1.0 } else { 0.25 + 1.5 * i as f64 / (len - 1) as f64 }
}

/// Where letter `i` of `n` stands on the board.
pub(super) fn xpos(i: usize, n: usize) -> f32 {
    -0.92 + 1.84 * (i as f32 + 0.5) / n.max(1) as f32
}

/// A stretch of a sequence of `n` letters, from `start` on: every letter when the whole is short
/// enough to draw, a bar otherwise.
pub(super) fn segment(id: &str, seq: &str, start: usize, n: usize, y: f32, info: String) -> Shape {
    if n <= 100 {
        Shape::strand(id, seq, y, info).from(xpos(start, n), 1.84 / n.max(1) as f32)
    } else {
        let len = seq.len().max(1);
        let mid = (xpos(start, n) + xpos(start + len - 1, n)) / 2.0;
        Shape::block(id, mid, y, (0.92 * len as f32 / n as f32).max(0.004), 0.018, GREY).info(info)
    }
}

/// Rows for intervals (start, end exclusive) so that none in a row overlap: the row of each.
pub(super) fn rows(spans: &[(usize, usize)]) -> Vec<usize> {
    let mut ends: Vec<usize> = Vec::new();
    spans
        .iter()
        .map(|&(a, b)| {
            let row = ends.iter().position(|&e| e <= a).unwrap_or(ends.len());
            if row == ends.len() {
                ends.push(b);
            } else {
                ends[row] = b;
            }
            row
        })
        .collect()
}

/// One simulated read.
#[derive(Clone, Debug, PartialEq)]
pub struct Read {
    /// Where it starts in the DNA (from 0).
    pub start: usize,
    pub truth: String,
    pub called: String,
    /// The error chance of each cycle.
    pub p: Vec<f64>,
    /// The Phred quality of each cycle, rounded.
    pub q: Vec<u8>,
}

impl Read {
    /// The quality line of a FASTQ record (Phred + 33).
    pub fn fastq_quality(&self) -> String {
        self.q.iter().map(|&q| (33 + q.min(60)) as char).collect()
    }
    pub fn wrong(&self) -> usize {
        self.truth.bytes().zip(self.called.bytes()).filter(|(a, b)| a != b).count()
    }
}

/// The simulated reads: `reads` of them, each `min(len(dna), READ)` long, with an average error
/// chance of `error` (a fraction) shaped by [`ramp`] and by each cluster's own factor (0.5 to 2).
pub fn simulate(dna: &str, reads: usize, error: f64) -> Vec<Read> {
    let bytes = dna.as_bytes();
    let n = bytes.len();
    let len = n.min(READ);
    let mut rng = Rng::new(0x5E9_0001);
    let mut out = Vec::with_capacity(reads);
    if n == 0 {
        return out;
    }
    for _ in 0..reads {
        let start = rng.below(n - len + 1);
        let factor = 0.5 + 1.5 * rng.unit();
        let mut r = Read { start, truth: String::new(), called: String::new(), p: Vec::new(), q: Vec::new() };
        for i in 0..len {
            let p = (error * ramp(i, len) * factor).min(0.75);
            let t = bytes[start + i] as char;
            let miss = rng.unit() < p;
            let pick = rng.below(3);
            let c = if miss { "ACGT".chars().filter(|&c| c != t).nth(pick).unwrap_or(t) } else { t };
            r.truth.push(t);
            r.called.push(c);
            r.p.push(p);
            r.q.push(phred(p).round() as u8);
        }
        out.push(r);
    }
    out
}

fn mean_q(reads: &[Read], i: usize) -> f64 {
    let v: Vec<f64> = reads.iter().filter_map(|r| r.p.get(i)).map(|&p| phred(p)).collect();
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn q_color(q: f64) -> [u8; 3] {
    if q >= 30.0 {
        [90, 200, 120]
    } else if q >= 20.0 {
        [250, 200, 90]
    } else {
        [240, 110, 110]
    }
}

/// The picture after `upto` cycles; `check` marks the wrong calls.
fn draw(reads: &[Read], len: usize, upto: usize, check: bool) -> Vec<Shape> {
    let mut v = vec![Shape::text("tf", -0.6, 0.97, "Flow cell: one dot is one cluster").info("Each cluster is about a thousand copies of one piece of the DNA, grown in place.")];
    for (r, read) in reads.iter().enumerate() {
        let (col, row) = (r % 6, r / 6);
        let lit = if upto > 0 { read.called.chars().nth(upto - 1) } else { None };
        let mut d = Shape::dot(format!("c{r}"), -0.75 + col as f32 * 0.3, 0.82 - row as f32 * 0.13, 0.045, lit.map_or(GREY, base_color));
        d = match lit {
            Some(c) => d.label(c.to_string()).info(format!("Cluster {}: copies of the piece that starts at base {}. In cycle {upto} it lit up in the colour of {c}.", r + 1, read.start + 1)),
            None => d.info(format!("Cluster {}: copies of the piece that starts at base {}. No base added yet.", r + 1, read.start + 1)),
        };
        v.push(d);
    }
    if upto > 0 {
        v.push(Shape::text("tr", -0.72, 0.31, format!("The first {} reads, growing", reads.len().min(DRAWN))).info("One letter is added to every read in every cycle."));
        for (r, read) in reads.iter().take(DRAWN).enumerate() {
            let y = 0.22 - r as f32 * 0.1;
            let seq: String = read.called.chars().take(upto).collect();
            v.push(Shape::strand(format!("r{r}_"), seq, y, format!("Read {}: the bases called so far, from base {} of the DNA on.", r + 1, read.start + 1)).from(-0.86, 0.075));
            if check {
                for (i, (t, c)) in read.truth.chars().zip(read.called.chars()).enumerate().filter(|(_, (t, c))| t != c) {
                    v.push(Shape::block(format!("x{r}_{i}"), -0.86 + i as f32 * 0.075, y - 0.04, 0.03, 0.008, [240, 60, 60]).info(format!("Read {}, cycle {}: called {c}, but the DNA has {t} there.", r + 1, i + 1)));
                }
            }
        }
        v.push(Shape::text("tq", -0.7, -0.64, "Mean quality per cycle").info("Q = -10 log10 of the chance that the call is wrong. Green is Q30 or better, yellow Q20 or better."));
        for i in 0..upto.min(len) {
            let q = mean_q(reads, i);
            let hh = 0.015 + (q / Q_MAX) as f32 * 0.1;
            v.push(Shape::block(format!("q{i}"), -0.86 + i as f32 * 0.075, -0.97 + hh, 0.03, hh, q_color(q)).info(format!("Cycle {}: mean quality Q{q:.0}, a chance of {:.2} % that a call is wrong.", i + 1, 100.0 * 10f64.powf(-q / 10.0))));
        }
    }
    v
}

fn chart(reads: &[Read], upto: usize) -> Chart {
    let line: Vec<(f64, f64)> = (0..upto).map(|i| ((i + 1) as f64, mean_q(reads, i))).collect();
    let points = reads.iter().flat_map(|r| r.q.iter().take(upto).enumerate().map(|(i, &q)| ((i + 1) as f64, f64::from(q), GREY))).collect();
    Chart { title: "Quality along the read".into(), x: "cycle".into(), y: "Phred quality Q".into(), lines: vec![("mean".into(), [90, 200, 120], line)], points, mark: Some(upto as f64) }
}

impl Process for Sequencing {
    fn key(&self) -> &'static str {
        "sequencing"
    }
    fn name(&self) -> &'static str {
        mark("Sequencing by synthesis")
    }
    fn about(&self) -> &'static str {
        mark("A machine reads DNA by building its partner strand one glowing base at a time, and says how sure it is of every letter.")
    }
    fn group(&self) -> Group {
        Group::Lab
    }
    fn example(&self) -> &'static str {
        "CACTTCTACTGATACTCCAAGAGCCTCGTAATTAAGTATTGCAATAGCTGCAGAAGTGCTAACCAACGACTT"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = dna.len();
        let count = params.whole(self, "reads").clamp(4, 24);
        let pct = params.number(self, "error");
        let reads = simulate(dna, count, pct / 100.0);
        let len = n.min(READ);
        let first = reads.first().cloned().unwrap_or(Read { start: 0, truth: String::new(), called: String::new(), p: Vec::new(), q: Vec::new() });
        let mut steps = Vec::new();

        let mut lib = vec![segment("t", dna, 0, n, 0.9, format!("The DNA to be read, {n} letters."))];
        let spans: Vec<(usize, usize)> = reads.iter().map(|r| (r.start, r.start + len)).collect();
        for (r, (read, row)) in reads.iter().zip(rows(&spans)).enumerate() {
            let mid = (xpos(read.start, n) + xpos(read.start + len - 1, n)) / 2.0;
            lib.push(Shape::block(format!("f{r}"), mid, 0.75 - row as f32 * 0.07, (0.92 * len as f32 / n as f32).max(0.004), 0.025, [100, 160, 250]).label(format!("{}", r + 1)).info(format!("Piece {}: bases {} to {} of the DNA.", r + 1, read.start + 1, read.start + len)));
        }
        steps.push(
            step(
                "library",
                format!(
                    "The DNA ({n} letters) is broken into pieces and {count} of them are followed here; the machine will read the first {len} letters of each. Where each piece starts is simulated: drawn from a seeded generator, so it is the same every time."
                ),
            )
            .a(dna)
            .sketch(lib),
        );
        steps.push(
            step(
                "clusters",
                format!("Each piece sticks to the glass of the flow cell and is copied where it stands into a cluster of about a thousand identical strands, so that its light is bright enough for the camera. {count} clusters are ready."),
            )
            .a(dna)
            .sketch(draw(&reads, len, 0, false)),
        );
        for c in 1..=len {
            let calls: Vec<char> = reads.iter().filter_map(|r| r.called.chars().nth(c - 1)).collect();
            let tally: Vec<String> = "ACGT".chars().map(|b| (b, calls.iter().filter(|&&x| x == b).count())).filter(|(_, k)| *k > 0).map(|(b, k)| format!("{b} x {k}")).collect();
            let q = mean_q(&reads, c - 1);
            steps.push(
                step(
                    "cycle",
                    format!(
                        "Cycle {c} of {len}: one fluorescent base with a blocked end is added to every strand, the camera takes a picture, then dye and block are cut off. Calls: {}. Mean quality Q{q:.0} (simulated error chance {:.2} %).",
                        tally.join(", "),
                        100.0 * (pct / 100.0) * ramp(c - 1, len)
                    ),
                )
                .at(c)
                .a(first.called.chars().take(c).collect::<String>())
                .b(first.fastq_quality().chars().take(c).collect::<String>())
                .nums(vec![q])
                .sketch(draw(&reads, len, c, false))
                .chart(chart(&reads, c)),
            );
        }
        let bases = count * len;
        let q30 = reads.iter().flat_map(|r| r.q.iter()).filter(|&&q| q >= 30).count();
        let mean = if len == 0 { 0.0 } else { (0..len).map(|i| mean_q(&reads, i)).sum::<f64>() / len as f64 };
        steps.push(
            step(
                "quality",
                format!(
                    "Every call carries a Phred quality, Q = -10 x log10(chance it is wrong): Q20 is 1 wrong in 100, Q30 is 1 in 1000. Here the mean falls from Q{:.0} at cycle 1 to Q{:.0} at cycle {len}, because the strands of a cluster drift out of step. {q30} of {bases} calls are Q30 or better. The model: the chance of error rises in a straight line from 0.25 to 1.75 times {pct:.1} %, times each cluster's own factor (0.5 to 2); qualities stop at Q{Q_MAX:.0}.",
                    mean_q(&reads, 0),
                    mean_q(&reads, len.saturating_sub(1))
                ),
            )
            .a(first.called.clone())
            .b(first.fastq_quality())
            .nums(vec![mean])
            .sketch(draw(&reads, len, len, false))
            .chart(chart(&reads, len)),
        );
        let wrong: usize = reads.iter().map(Read::wrong).sum();
        let expected: f64 = reads.iter().flat_map(|r| r.p.iter()).sum();
        steps.push(
            step(
                "check",
                format!(
                    "Because the reads are simulated, the truth is known: {wrong} of {bases} calls are wrong ({:.1} %), where the model expected about {expected:.1}. The wrong calls are marked in red; most sit late in the reads, where the quality is low.",
                    100.0 * wrong as f64 / bases.max(1) as f64
                ),
            )
            .a(first.truth.clone())
            .b(first.called.clone())
            .nums(vec![wrong as f64, expected])
            .sketch(draw(&reads, len, len, true))
            .chart(chart(&reads, len)),
        );
        steps.push(
            step("done", format!("The run is over: {count} reads of {len} letters, each with its quality line, ready to be written as FASTQ. Assembly or mapping comes next, and both lean on these qualities to tell a real difference from a reading error."))
                .a(first.called.clone())
                .b(first.fastq_quality())
                .sketch(draw(&reads, len, len, false))
                .chart(chart(&reads, len)),
        );
        let out = obj! {
            "reads" => Json::Array(reads.iter().map(|r| Json::from(r.called.as_str())).collect()),
            "qualities" => Json::Array(reads.iter().map(|r| Json::from(r.fastq_quality())).collect()),
            "starts" => Json::Array(reads.iter().map(|r| Json::from(r.start + 1)).collect()),
            "read_length" => len,
            "bases" => bases,
            "wrong_calls" => wrong,
            "expected_wrong_calls" => expected,
            "mean_quality" => mean,
            "q30_calls" => q30,
            "simulated" => "Read positions, cluster factors and errors come from a seeded generator.",
        };
        Run { process: "sequencing".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phred_is_minus_ten_log_ten() {
        assert!((phred(0.001) - 30.0).abs() < 1e-9);
        assert!((phred(0.01) - 20.0).abs() < 1e-9);
        assert!((phred(0.0) - Q_MAX).abs() < 1e-9);
        assert!((phred(1e-9) - Q_MAX).abs() < 1e-9);
    }

    #[test]
    fn the_error_chance_rises_and_averages_to_the_setting() {
        let mean: f64 = (0..READ).map(|i| ramp(i, READ)).sum::<f64>() / READ as f64;
        assert!((mean - 1.0).abs() < 1e-9);
        assert!(ramp(0, READ) < ramp(READ - 1, READ));
    }

    #[test]
    fn reads_come_from_the_dna_and_no_error_means_no_wrong_call() {
        let dna = Sequencing.example();
        let clean = simulate(dna, 12, 0.0);
        assert_eq!(clean.len(), 12);
        for r in &clean {
            assert_eq!(r.called, dna[r.start..r.start + READ]);
            assert!(r.q.iter().all(|&q| q == 40));
        }
        let noisy = simulate(dna, 24, 0.10);
        assert!(noisy.iter().map(Read::wrong).sum::<usize>() > 0);
        for r in &noisy {
            assert_eq!(r.truth, dna[r.start..r.start + READ]);
            assert!(r.q[0] > r.q[READ - 1], "quality falls along the read");
            assert_eq!(r.fastq_quality().len(), READ);
        }
    }

    #[test]
    fn one_step_per_cycle() {
        let r = Sequencing.run(Sequencing.example(), &Params::default());
        assert_eq!(r.steps.iter().filter(|s| s.stage == "cycle").count(), READ);
        assert!(r.steps.len() <= 40);
        assert!(Sequencing.run("A", &Params::default()).steps.len() >= 6);
    }
}
