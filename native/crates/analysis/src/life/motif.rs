//! A motif and its sequence logo: from a handful of aligned binding sites to a count matrix, a
//! position weight matrix, the information of each column, and a scan of both strands of the
//! DNA. The sites are teaching sites written for this app in the style of a TATA box; they are
//! not taken from a database.

use super::{base_color, mark, step, Chart, Group, Param, Params, Process, Shape};
use crate::bio5::{revcomp, Run};
use modeldive_core::{obj, Json};

pub struct Motif;

const PARAMS: &[Param] = &[Param::number("threshold", mark("Threshold"), "Motif only: how good a window must be to count as a hit, as a share of the best possible score.", 0.7, 0.5, 1.0)];

/// The aligned sites (teaching sites made for this app, TATA-box-like).
pub const SITES: [&str; 10] = ["TATAAAAG", "TATATAAG", "TATAAATA", "TATAAAAA", "TATATATA", "TATAAAGG", "CATAAAAG", "TATAAGAG", "TTTAAAAG", "TATAAATG"];
const BASES: [char; 4] = ['A', 'C', 'G', 'T'];
/// Added to every count so that a letter never seen is unlikely, not impossible.
const PSEUDO: f64 = 0.5;
const SHOWN: usize = 100;

fn index(c: u8) -> Option<usize> {
    b"ACGT".iter().position(|&b| b == c)
}

/// The motif worked out from a set of aligned sites.
pub struct Matrix {
    pub sites: usize,
    /// Per column: how often A, C, G, T stand there.
    pub counts: Vec<[f64; 4]>,
    /// Per column: the share of each letter, with the pseudocount.
    pub freq: Vec<[f64; 4]>,
    /// Per column: log2 of that share over the background 0.25.
    pub weight: Vec<[f64; 4]>,
    /// Per column: the information in bits, small-sample correction taken off.
    pub bits: Vec<f64>,
}

/// The information of one column in bits: 2 minus its entropy, minus the small-sample
/// correction 3 / (2 ln 2 · n) of Schneider and Stephens; never below 0.
pub fn column_bits(counts: &[f64; 4]) -> f64 {
    let n: f64 = counts.iter().sum();
    if n <= 0.0 {
        return 0.0;
    }
    let entropy: f64 = counts.iter().filter(|&&c| c > 0.0).map(|&c| -(c / n) * (c / n).log2()).sum();
    (2.0 - entropy - 3.0 / (2.0 * std::f64::consts::LN_2 * n)).max(0.0)
}

impl Matrix {
    pub fn from_sites(sites: &[&str]) -> Matrix {
        let width = sites.iter().map(|s| s.len()).min().unwrap_or(0);
        let mut counts = vec![[0.0; 4]; width];
        for s in sites {
            for (k, c) in s.bytes().take(width).enumerate() {
                if let Some(b) = index(c) {
                    counts[k][b] += 1.0;
                }
            }
        }
        let n = sites.len() as f64;
        let freq: Vec<[f64; 4]> = counts.iter().map(|c| c.map(|v| (v + PSEUDO) / (n + 4.0 * PSEUDO))).collect();
        let weight = freq.iter().map(|f| f.map(|v| (v / 0.25).log2())).collect();
        let bits = counts.iter().map(column_bits).collect();
        Matrix { sites: sites.len(), counts, freq, weight, bits }
    }
    pub fn width(&self) -> usize {
        self.counts.len()
    }
    /// The score of a window as wide as the motif (the sum of its letters' weights).
    pub fn score(&self, window: &[u8]) -> f64 {
        window.iter().zip(&self.weight).map(|(&c, w)| index(c).map_or(0.0, |b| w[b])).sum()
    }
    pub fn best(&self) -> f64 {
        self.weight.iter().map(|w| w.iter().copied().fold(f64::MIN, f64::max)).sum()
    }
    /// The most common letter of each column.
    pub fn consensus(&self) -> String {
        self.counts.iter().map(|c| BASES[(0..4).fold(0, |m, b| if c[b] > c[m] { b } else { m })]).collect()
    }
}

/// A place where the motif was found.
pub struct Hit {
    /// Where the window starts on the given strand (0-based).
    pub at: usize,
    pub reverse: bool,
    pub score: f64,
    /// The word as the motif reads it.
    pub word: String,
}

/// The score of every window on both strands: (forward, reverse), by the window's start.
pub fn scan(m: &Matrix, dna: &str) -> (Vec<f64>, Vec<f64>) {
    let (w, b) = (m.width(), dna.as_bytes());
    if w == 0 || b.len() < w {
        return (Vec::new(), Vec::new());
    }
    let fwd = b.windows(w).map(|x| m.score(x)).collect();
    let rev = (0..=b.len() - w).map(|p| m.score(revcomp(&dna[p..p + w]).as_bytes())).collect();
    (fwd, rev)
}

fn ramp(t: f64, lo: [u8; 3], hi: [u8; 3]) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [0, 1, 2].map(|k| (lo[k] as f64 + (hi[k] as f64 - lo[k] as f64) * t) as u8)
}

fn col_x(c: usize) -> f32 {
    -0.35 + c as f32 * 0.1
}

/// One of the matrices as a small table of blocks.
fn grid(values: &[[f64; 4]], lo: f64, hi: f64, digits: usize, what: &str) -> Vec<Shape> {
    let mut out = Vec::new();
    for (b, base) in BASES.iter().enumerate() {
        let y = 0.75 - b as f32 * 0.13;
        out.push(Shape::text(format!("row{b}"), -0.5, y, base.to_string()).info(format!("The row of the letter {base}.")));
        for (c, v) in values.iter().enumerate() {
            let t = (v[b] - lo) / (hi - lo).max(1e-9);
            out.push(Shape::block(format!("m{b}_{c}"), col_x(c), y, 0.045, 0.055, ramp(t, [40, 48, 70], base_color(*base))).label(format!("{:.digits$}", v[b])).info(format!("{base} at place {} of the motif: {what} {:.digits$}.", c + 1, v[b])));
        }
    }
    out
}

/// The logo: in each column the letters stacked, each as high as its share of the column's bits.
fn logo(m: &Matrix) -> Vec<Shape> {
    let mut out = Vec::new();
    for c in 0..m.width() {
        let n: f64 = m.counts[c].iter().sum::<f64>().max(1.0);
        let mut order = [0usize, 1, 2, 3];
        order.sort_by(|&a, &b| m.counts[c][a].total_cmp(&m.counts[c][b]).then(a.cmp(&b)));
        let mut y = 0.2f32;
        for b in order {
            let bits = m.counts[c][b] / n * m.bits[c];
            let h = (bits as f32 * 0.3).max(0.004);
            let mut s = Shape::block(format!("l{c}_{b}"), col_x(c), y + h / 2.0, 0.045, h / 2.0, base_color(BASES[b])).info(format!("{} at place {}: {:.0} of {} sites, {bits:.2} of the column's {:.2} bits.", BASES[b], c + 1, m.counts[c][b], m.sites, m.bits[c]));
            if h > 0.05 {
                s = s.label(BASES[b].to_string());
            }
            out.push(s);
            y += h;
        }
    }
    out.push(Shape::text("logo", -0.75, 0.5, "logo (bits)").info("A sequence logo: the higher a column, the more it matters; 2 bits is a place that is always the same letter."));
    out
}

struct Track {
    n: usize,
    apart: f32,
}

impl Track {
    fn new(n: usize) -> Track {
        Track { n, apart: (1.8 / n.saturating_sub(1).max(1) as f32).min(0.06) }
    }
    fn x(&self, at: f32) -> f32 {
        -self.apart * (self.n.saturating_sub(1)) as f32 / 2.0 + at * self.apart
    }
    /// The DNA: its letters when it is short, and always a bar for the whole of it.
    fn shapes(&self, dna: &str) -> Vec<Shape> {
        let mut out = vec![Shape::block("track", 0.0, -0.62, (self.apart * self.n as f32 / 2.0).max(0.01), 0.012, [120, 126, 140]).info(format!("The whole DNA, {} letters. Hits on the given strand are marked above it, hits on the other strand below.", self.n))];
        if self.n <= SHOWN {
            out.push(Shape::strand("d", dna, -0.4, format!("The DNA that is searched, {} letters, 5' to 3'.", self.n)).from(self.x(0.0), self.apart));
        }
        out
    }
    fn window(&self, at: usize, w: usize, label: String, info: String) -> Shape {
        Shape::block("win", self.x(at as f32 + (w as f32 - 1.0) / 2.0), -0.5, (self.apart * w as f32 / 2.0).max(0.006), 0.07, [250, 200, 90]).z(0.03).label(label).info(info)
    }
    fn hits(&self, hits: &[Hit], w: usize) -> Vec<Shape> {
        hits.iter()
            .take(40)
            .enumerate()
            .map(|(k, h)| {
                let (y, color, strand) = if h.reverse { (-0.68, [240, 150, 80], "the other strand") } else { (-0.56, [90, 200, 120], "the given strand") };
                Shape::block(format!("hit{k}"), self.x(h.at as f32 + (w as f32 - 1.0) / 2.0), y, (self.apart * w as f32 / 2.0).max(0.006), 0.03, color).z(0.05).label(if h.reverse { "−" } else { "+" }).info(format!("Hit at base {} on {strand}: {} scores {:.2}.", h.at + 1, h.word, h.score))
            })
            .collect()
    }
}

impl Process for Motif {
    fn key(&self) -> &'static str {
        "motif"
    }
    fn name(&self) -> &'static str {
        mark("Motif and sequence logo")
    }
    fn about(&self) -> &'static str {
        mark("A few known binding sites become a weight matrix and a logo, and the matrix is slid along both strands to find more.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "GCGCCGTATAAAAGGCGGCTGACCGTCAGGCATCTTTATATGCCGGATCGCATATAAGGCCTGA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let share = params.number(self, "threshold").clamp(0.5, 1.0);
        let m = Matrix::from_sites(&SITES);
        let (w, n) = (m.width(), dna.len());
        let track = Track::new(n);
        let consensus = m.consensus();
        let best = m.best();
        let cutoff = share * best;
        let mut steps = Vec::new();

        let mut sk: Vec<Shape> = SITES.iter().enumerate().map(|(k, s)| Shape::strand(format!("s{k}"), *s, 0.85 - k as f32 * 0.12, format!("Teaching site {} of {}: {s}.", k + 1, SITES.len())).from(col_x(0), 0.1)).collect();
        sk.push(Shape::text("title", 0.0, 0.97, "ten aligned sites").info("Sites written for this app in the style of a TATA box, lined up letter under letter."));
        steps.push(
            step("sites", format!("A motif starts from examples. Here are {} short sites, {w} letters each, lined up one under the other. They are teaching sites written for this app in the style of a TATA box, the word many genes carry just before their start; they are not measured data.", SITES.len()))
                .a(SITES.join(" "))
                .sketch(sk),
        );

        let top = m.sites as f64;
        let mut sk = grid(&m.counts, 0.0, top, 0, "seen");
        sk.push(Shape::text("title", 0.0, 0.95, "counts").info("How often each letter stands at each place of the sites."));
        steps.push(
            step("counts", format!("Count, column by column, how often each letter appears. The first column has T {:.0} times and C {:.0} time; the fourth is A in all {} sites. Reading the most common letter of each column gives the consensus {consensus}.", m.counts[0][3], m.counts[0][1], m.sites))
                .a(consensus.clone())
                .sketch(sk),
        );

        let mut sk = grid(&m.freq, 0.0, 1.0, 2, "share");
        sk.push(Shape::text("title", 0.0, 0.95, "shares").info("Counts turned into shares, with half a count added to every letter."));
        steps.push(
            step("frequencies", format!("Counts become shares. Half a count is added to every letter first (a pseudocount), because ten sites cannot prove that a letter never occurs: an A seen {:.0} of {} times gets ({:.0} + 0.5) / ({} + 2) = {:.3}, and a letter never seen gets {:.3} instead of zero.", m.counts[3][0], m.sites, m.counts[3][0], m.sites, m.freq[3][0], PSEUDO / (top + 4.0 * PSEUDO)))
                .a(consensus.clone())
                .sketch(sk),
        );

        let lo = m.weight.iter().flatten().copied().fold(f64::MAX, f64::min);
        let hi = m.weight.iter().flatten().copied().fold(f64::MIN, f64::max);
        let mut sk = grid(&m.weight, lo, hi, 1, "weight");
        sk.push(Shape::text("title", 0.0, 0.95, "weights (log2 odds)").info("Each share against the quarter that chance would give, as a base-2 logarithm."));
        steps.push(
            step("weights", format!("Each share is compared with chance. With four letters equally likely, chance is 0.25; the weight is log2(share / 0.25). A letter more common than chance gets a positive weight (the always-A column: {:+.2}), a letter never seen a negative one ({:+.2}). This table is the position weight matrix. The best possible window scores {best:.2}.", m.weight[3][0], lo))
                .a(consensus.clone())
                .nums(vec![best])
                .sketch(sk),
        );

        let correction = 3.0 / (2.0 * std::f64::consts::LN_2 * top);
        let total_bits: f64 = m.bits.iter().sum();
        let bits_text: Vec<String> = m.bits.iter().map(|b| format!("{b:.2}")).collect();
        let bits_chart = |mark: Option<f64>| Chart {
            title: "Information of each column".into(),
            x: "place in the motif".into(),
            y: "bits".into(),
            lines: vec![("bits".into(), [250, 200, 90], m.bits.iter().enumerate().map(|(c, b)| ((c + 1) as f64, *b)).collect())],
            points: Vec::new(),
            mark,
        };
        steps.push(
            step("information", format!("How much does each column tell? A column that is always the same letter carries 2 bits, one where all four are equally common carries 0. From so few sites the measure comes out a little too high, so a small-sample correction of 3 / (2 ln 2 × {}) = {correction:.3} bits is taken off each column. The columns hold {} bits, {total_bits:.2} in all.", m.sites, bits_text.join(", ")))
                .a(consensus.clone())
                .nums(m.bits.clone())
                .sketch(logo(&m))
                .chart(bits_chart(None)),
        );

        let base = |extra: Vec<Shape>| {
            let mut sk = logo(&m);
            sk.extend(track.shapes(dna));
            sk.extend(extra);
            sk
        };
        steps.push(
            step("logo", format!("The logo draws that: each column is as high as its bits, and inside it each letter takes its share. The tall letters, {consensus} read along the top, are what the protein that binds here really needs; the low columns are places it does not care about."))
                .a(consensus.clone())
                .b(dna)
                .sketch(base(Vec::new()))
                .chart(bits_chart(None)),
        );

        if n < w {
            steps.push(
                step("too short", format!("The matrix is {w} letters wide and this DNA has only {n}, so there is no window to score. Give at least {w} letters to search it."))
                    .a(dna)
                    .sketch(base(Vec::new())),
            );
            let out = obj! { "consensus" => consensus.as_str(), "width" => w, "sites" => m.sites, "information_bits" => total_bits, "best_score" => best, "hits" => Json::Array(Vec::new()) };
            return Run { process: "motif".into(), dna: dna.to_string(), steps, out };
        }

        let (fwd, rev) = scan(&m, dna);
        let mut hits: Vec<Hit> = Vec::new();
        for p in 0..fwd.len() {
            if fwd[p] >= cutoff {
                hits.push(Hit { at: p, reverse: false, score: fwd[p], word: dna[p..p + w].to_string() });
            }
            if rev[p] >= cutoff {
                hits.push(Hit { at: p, reverse: true, score: rev[p], word: revcomp(&dna[p..p + w]) });
            }
        }
        let chart = |mark: Option<f64>| Chart {
            title: "Score of every window".into(),
            x: "start of the window (base)".into(),
            y: "score".into(),
            lines: vec![
                ("given strand".into(), [90, 200, 120], fwd.iter().enumerate().map(|(p, s)| ((p + 1) as f64, *s)).collect()),
                ("other strand".into(), [240, 150, 80], rev.iter().enumerate().map(|(p, s)| ((p + 1) as f64, *s)).collect()),
                ("threshold".into(), [150, 156, 170], vec![(1.0, cutoff), (fwd.len() as f64, cutoff)]),
            ],
            points: Vec::new(),
            mark,
        };
        let windows = fwd.len();
        let top_at = (0..windows).fold(0, |b, p| if fwd[p].max(rev[p]) > fwd[b].max(rev[b]) { p } else { b });
        let mut stops: Vec<usize> = (0..4).map(|q| (windows - 1) * q / 4).collect();
        stops.push(top_at);
        stops.sort_unstable();
        stops.dedup();
        for (q, &p) in stops.iter().enumerate() {
            let word = &dna[p..p + w];
            let back = revcomp(word);
            let verdict = if fwd[p] >= cutoff || rev[p] >= cutoff { "a hit" } else { "not a hit" };
            let lead = if q == 0 { format!("Now the matrix is slid along the DNA, one letter at a time: {windows} windows of {w} letters. Each window is scored by adding the weights of its letters, once as written and once as the other strand reads it, because a protein may bind either strand. ") } else { String::new() };
            steps.push(
                step("scan", format!("{lead}Window at base {}: {word} scores {:+.2}; read on the other strand it is {back} and scores {:+.2}. The threshold is {:.0}% of the best possible, {cutoff:.2}, so this is {verdict}.", p + 1, fwd[p], rev[p], share * 100.0))
                    .at(p)
                    .a(dna)
                    .b(word)
                    .span(p, p + w, "window")
                    .nums(vec![fwd[p], rev[p], cutoff])
                    .sketch(base(vec![track.window(p, w, format!("{:+.1}", fwd[p].max(rev[p])), format!("The window at base {}: {word}, {:+.2} as written and {:+.2} on the other strand.", p + 1, fwd[p], rev[p]))]))
                    .chart(chart(Some((p + 1) as f64))),
            );
        }

        let listed: Vec<String> = hits.iter().take(6).map(|h| format!("{} at base {} on {} ({:.2})", h.word, h.at + 1, if h.reverse { "the other strand" } else { "the given strand" }, h.score)).collect();
        let found = if hits.is_empty() {
            format!("No window reaches the threshold of {cutoff:.2}. The best is at base {} with {:.2}. Lower the threshold, or the DNA simply has no such site.", top_at + 1, fwd[top_at].max(rev[top_at]))
        } else {
            format!("{} of the {} scores (two per window) reach the threshold of {cutoff:.2}: {}{}.", hits.len(), 2 * windows, listed.join("; "), if hits.len() > 6 { "; and more" } else { "" })
        };
        let mut step_hits = step("hits", found).a(dna).nums(vec![hits.len() as f64, cutoff]).sketch(base(track.hits(&hits, w))).chart(chart(None));
        for h in hits.iter().take(20) {
            step_hits = step_hits.span(h.at, h.at + w, if h.reverse { "hit_reverse" } else { "hit" });
        }
        steps.push(step_hits);

        // By chance alone: how often would a random window of equally likely letters pass?
        steps.push(
            step("done", format!("The motif {consensus}, {total_bits:.2} bits, was looked for in {n} letters on both strands and found {} times at {:.0}% of the best score. A match is only a candidate: short words turn up by chance, and the lower the threshold the more of them do. The sites behind this matrix are teaching examples, so read the hits as a lesson in the method, not as real promoters.", hits.len(), share * 100.0))
                .a(dna)
                .b(consensus.clone())
                .nums(vec![hits.len() as f64])
                .sketch(base(track.hits(&hits, w)))
                .chart(chart(Some((top_at + 1) as f64))),
        );

        let out = obj! {
            "consensus" => consensus.as_str(),
            "width" => w,
            "sites" => m.sites,
            "information_bits" => total_bits,
            "bits" => Json::Array(m.bits.iter().map(|b| Json::from(*b)).collect()),
            "best_score" => best,
            "threshold_score" => cutoff,
            "windows" => windows,
            "hits" => Json::Array(hits.iter().map(|h| obj! { "at" => h.at + 1, "strand" => if h.reverse { "-" } else { "+" }, "word" => h.word.as_str(), "score" => h.score }).collect()),
        };
        Run { process: "motif".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_column_of_one_letter_has_two_bits_less_the_correction() {
        let b = column_bits(&[10.0, 0.0, 0.0, 0.0]);
        assert!((b - (2.0 - 3.0 / (2.0 * std::f64::consts::LN_2 * 10.0))).abs() < 1e-12);
        assert!((b - 1.7836).abs() < 1e-4);
        // Two letters half and half: 1 bit before the correction.
        assert!((column_bits(&[5.0, 5.0, 0.0, 0.0]) - (1.0 - 0.21640)).abs() < 1e-4);
        // All four alike: nothing, and never below zero.
        assert_eq!(column_bits(&[5.0, 5.0, 5.0, 5.0]), 0.0);
    }

    #[test]
    fn counts_shares_and_weights() {
        let m = Matrix::from_sites(&SITES);
        assert_eq!(m.width(), 8);
        assert!(SITES.iter().all(|s| s.len() == 8 && s.bytes().all(|c| index(c).is_some())));
        // Column 4 is A in every site.
        assert_eq!(m.counts[3], [10.0, 0.0, 0.0, 0.0]);
        assert!((m.freq[3][0] - 10.5 / 12.0).abs() < 1e-12);
        assert!((m.weight[3][0] - (10.5f64 / 12.0 / 0.25).log2()).abs() < 1e-12);
        assert!((m.weight[3][1] - (0.5f64 / 12.0 / 0.25).log2()).abs() < 1e-12);
        for f in &m.freq {
            assert!((f.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        assert_eq!(m.consensus(), "TATAAAAG");
        assert!((m.score(b"TATAAAAG") - m.best()).abs() < 1e-12);
    }

    #[test]
    fn both_strands_are_searched() {
        let m = Matrix::from_sites(&SITES);
        // The consensus on the given strand, and its reverse complement further on.
        let dna = "GGCCTATAAAAGGCGCGCCTTTTATAGGCC";
        let (fwd, rev) = scan(&m, dna);
        assert!((fwd[4] - m.best()).abs() < 1e-12);
        let at = dna.find("CTTTTATA").unwrap();
        assert!((rev[at] - m.best()).abs() < 1e-12);
        let r = Motif.run(dna, &Params::default());
        let hits = r.out.get("hits").and_then(|h| h.as_array()).map_or(0, |h| h.len());
        assert!(hits >= 2);
        assert!((6..=40).contains(&r.steps.len()));
        // At the highest threshold only the perfect windows pass.
        let mut p = Params::default();
        p.set_number("threshold", 1.0);
        let r = Motif.run(dna, &p);
        assert_eq!(r.out.get("hits").and_then(|h| h.as_array()).map_or(0, |h| h.len()), 2);
    }
}
