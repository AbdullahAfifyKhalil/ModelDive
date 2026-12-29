//! Reverse transcription, at textbook level: an RNA copy of the DNA is read back into DNA. A
//! primer binds the 3' end of the RNA, reverse transcriptase writes the first DNA strand (the
//! complement of the RNA), RNase H removes the RNA, the second strand is written, and the result
//! is double-stranded DNA — what a retrotransposon pastes back into a genome and what the lab
//! calls cDNA. Then the lab's use of it: cDNA made from a spliced messenger RNA has no introns,
//! and RT-PCR counts transcripts by how many cycles they need to reach a threshold.

use super::{mark, step, Chart, Group, Param, Params, Process, Shape};
use crate::bio5::{self, Run};
use modeldive_core::{obj, Json};

pub struct Retro;

const PARAMS: &[Param] = &[Param::whole("primer", mark("Primer length"), "Reverse transcription only: how many letters the primer has.", 12.0, 6.0, 20.0)];

/// The shortest RNA a primer of the smallest length can sit on.
pub const MIN_LEN: usize = 6;
/// Copies at which a PCR machine sees the signal, in the counting example.
pub const THRESHOLD: f64 = 1e10;
const RNA: [u8; 3] = [240, 150, 90];
const DNA1: [u8; 3] = [100, 160, 250];
const DNA2: [u8; 3] = [120, 210, 130];

/// The primer for the first strand: DNA that pairs with the last `k` letters of the RNA, 5'→3'.
pub fn primer(dna: &str, k: usize) -> String {
    let k = k.min(dna.len());
    bio5::revcomp(&dna[dna.len() - k..])
}

/// The first cDNA strand for an RNA, 5'→3': the reverse complement of the RNA, written as DNA.
pub fn first_strand(rna: &str) -> String {
    bio5::revcomp(&bio5::to_dna(rna))
}

/// The second strand, 5'→3': the reverse complement of the first.
pub fn second_strand(first: &str) -> String {
    bio5::revcomp(first)
}

/// The rule of thumb for where a short primer lets go: 2 °C for each A or T, 4 °C for each G or C.
pub fn wallace(primer: &str) -> usize {
    primer.chars().map(|c| if matches!(c, 'G' | 'C') { 4 } else { 2 }).sum()
}

/// The gene without its introns (GT…AG, as `bio5::find_introns` finds them), and the introns.
pub fn spliced(dna: &str) -> (String, Vec<(usize, usize)>) {
    let introns = bio5::find_introns(dna);
    let mut out = String::new();
    let mut at = 0;
    for &(s, e) in &introns {
        out.push_str(dna.get(at..s).unwrap_or(""));
        at = e;
    }
    out.push_str(dna.get(at..).unwrap_or(""));
    (out, introns)
}

/// The cycle at which `start` copies, doubling every cycle, reach the threshold.
pub fn threshold_cycle(start: f64) -> f64 {
    (THRESHOLD / start.max(1.0)).log2().max(0.0)
}

/// The picture: the letters around `at` of both strands in columns, and bars for the whole.
struct Scene {
    n: usize,
}

impl Scene {
    /// `top` and `bottom` are written in columns (a space = nothing there yet); `done` of the n
    /// letters of the growing strand are written.
    fn draw(&self, top: (&str, &str, [u8; 3]), bottom: (&str, &str, [u8; 3]), at: usize, done: usize, machine: Option<(&str, &str)>) -> Vec<Shape> {
        let width = self.n.min(31);
        let from = at.saturating_sub(width / 2).min(self.n - width);
        let apart = 1.8 / width.max(12) as f32;
        let cut = |s: &str| {
            let w: String = s.chars().skip(from).take(width).collect();
            if w.is_empty() { " ".to_string() } else { w }
        };
        let frac = |k: usize| k as f32 / self.n.max(1) as f32;
        let mut v = Vec::new();
        if !top.0.trim().is_empty() {
            v.push(Shape::strand("t", cut(top.0), 0.12, format!("{} Shown from letter {}.", top.1, from + 1)).from(-0.9, apart));
            let present = top.0.chars().filter(|c| *c != ' ').count();
            v.push(Shape::block("topbar", -0.9 + 0.9 * frac(present), -0.55, 0.9 * frac(present) + 0.003, 0.03, top.2).info(format!("{} The whole strand: {present} of {} letters.", top.1, self.n)));
        }
        if !bottom.0.trim().is_empty() {
            v.push(Shape::strand("b", cut(bottom.0), -0.12, format!("{} Shown from letter {}.", bottom.1, from + 1)).from(-0.9, apart));
            // The lower strand grows from the right: its 5' end pairs with the upper strand's 3' end.
            v.push(Shape::block("botbar", 0.9 - 0.9 * frac(done), -0.7, 0.9 * frac(done) + 0.003, 0.03, bottom.2).info(format!("{} The whole strand: {done} of {} letters written.", bottom.1, self.n)));
        }
        if let Some((name, what)) = machine {
            let x = -0.9 + (at.saturating_sub(from)).min(width.saturating_sub(1)) as f32 * apart;
            v.push(Shape::enzyme("machine", x, 0.5, 0.13, [200, 170, 240]).z(0.1).label(name).info(what));
        }
        v.push(Shape::text("progress", 0.0, -0.88, format!("{done} of {} letters", self.n)).info("How much of the new strand is written."));
        v
    }
}

impl Process for Retro {
    fn key(&self) -> &'static str {
        "retro"
    }
    fn name(&self) -> &'static str {
        mark("Reverse transcription")
    }
    fn about(&self) -> &'static str {
        mark("RNA is read back into DNA: a primer binds, reverse transcriptase writes a DNA strand, the RNA is removed and the second strand is made.")
    }
    fn group(&self) -> Group {
        Group::Cell
    }
    fn example(&self) -> &'static str {
        "ATGGCTAAAGAACTGGTAAGTCTTTCACTTCCAGCGCCAGCTGGAAGAAGCTCTGAAACGCGGCGATCCATAA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = dna.len();
        if n < MIN_LEN {
            let note = format!("This sequence has only {n} letter(s). A primer needs at least {MIN_LEN} letters of RNA to hold on to, so reverse transcription cannot start; please give a longer sequence.");
            return Run { process: "retro".into(), dna: dna.to_string(), steps: vec![step("short", note).a(dna)], out: obj! { "too_short" => true, "needed" => MIN_LEN } };
        }
        let k = params.whole(self, "primer").clamp(MIN_LEN, 20).min(n);
        let rna = bio5::to_rna(dna);
        let pr = primer(dna, k);
        let first = first_strand(&rna);
        // Under the RNA, the first strand stands 3'→5': letter for letter the RNA's partner.
        let under = bio5::complement_str(dna);
        let second = second_strand(&first);
        let scene = Scene { n };
        let rna_info = "The RNA, 5'→3'.";
        let first_info = "The first DNA strand, written here 3'→5' so that each letter stands under its partner.";
        let second_info = "The second DNA strand, 5'→3'.";
        let grown = |written: usize| format!("{}{}", " ".repeat(n - written), &under[n - written..]);
        let mut steps = Vec::new();

        steps.push(
            step("rna", format!("We start from RNA, not DNA: the {n}-letter copy of this sequence, with U where DNA has T. Cells normally go from DNA to RNA; some viruses, the jumping genes called retrotransposons, and every lab that studies gene activity go the other way."))
                .a(rna.clone())
                .sketch(scene.draw((&rna, rna_info, RNA), ("", "", DNA1), n - 1, 0, None)),
        );
        let tm = wallace(&pr);
        steps.push(
            step("primer", format!("No polymerase can start from nothing. A primer of {k} DNA letters, {pr}, pairs with the last {k} letters of the RNA (bases {}–{n}). By the rule of thumb for short primers it holds up to about {tm} °C. In the lab a run of T's on the RNA's poly-A tail is often used instead; a retrotransposon borrows one of the cell's tRNAs.", n - k + 1))
                .at(n - k)
                .a(rna.clone())
                .b(grown(k))
                .span(n - k, n, "primer_r")
                .nums(vec![k as f64, tm as f64])
                .sketch(scene.draw((&rna, rna_info, RNA), (&grown(k), "The primer, paired with the end of the RNA.", DNA1), n - k, k, None)),
        );
        let parts = 4.min(n - k);
        for i in 1..=parts {
            let written = k + (n - k) * i / parts;
            let at = n - written;
            let piece = &under[at..(at + 12).min(n)];
            steps.push(
                step("first_strand", format!("Reverse transcriptase lengthens the primer, reading the RNA from its 3' end towards its 5' end and writing the DNA partner of each letter (A under U, T under A, G under C, C under G). {written} of {n} letters are written; the newest are {piece}, under RNA bases {}–{}.", at + 1, (at + 12).min(n)))
                    .at(at)
                    .a(rna.clone())
                    .b(grown(written))
                    .span(at, n, "written")
                    .nums(vec![written as f64, n as f64])
                    .sketch(scene.draw((&rna, rna_info, RNA), (&grown(written), first_info, DNA1), at, written, Some(("reverse transcriptase", "The enzyme that writes DNA from an RNA template.")))),
            );
        }
        steps.push(
            step("rnase_h", format!("The result is a hybrid: one strand RNA, one strand DNA. RNase H, an activity that cuts only RNA paired with DNA, removes the RNA. What is left is a single DNA strand of {n} letters. Read 5'→3' it is {}: the reverse complement of the RNA.", short(&first)))
                .a(first.clone())
                .b(under.clone())
                .sketch(scene.draw(("", "", RNA), (&under, first_info, DNA1), 0, n, Some(("RNase H", "It destroys the RNA strand of an RNA–DNA pair.")))),
        );
        for i in 1..=2usize {
            let written = n * i / 2;
            let top: String = format!("{}{}", &second[..written], " ".repeat(n - written));
            steps.push(
                step("second_strand", format!("Now the new DNA strand is itself the template. A polymerase writes its partner, the second DNA strand: {written} of {n} letters. It comes out with the same letters as the RNA we started from, T in place of U."))
                    .at(written.saturating_sub(1))
                    .a(top.clone())
                    .b(under.clone())
                    .span(0, written, "written")
                    .nums(vec![written as f64, n as f64])
                    .sketch(scene.draw((&top, second_info, DNA2), (&under, first_info, DNA1), written.saturating_sub(1), n, Some(("polymerase", "It writes the second DNA strand, reading the first.")))),
            );
        }
        let same = second == dna;
        steps.push(
            step("duplex", format!("Double-stranded DNA, {n} base pairs, made from RNA. Checked letter by letter, the second strand {} the sequence we began with. A retrotransposon would now be pasted into a new place in the genome by its integrase; in the lab this molecule is called cDNA, complementary DNA.", if same { "equals" } else { "differs from" }))
                .a(second.clone())
                .b(under.clone())
                .sketch(vec![Shape::helix('h', second.chars().take(31).collect::<String>(), 0.0, "The finished double-stranded DNA (its first letters): a copy of the RNA in DNA."), Shape::text("cdna", 0.0, 0.6, "cDNA").info("Complementary DNA: DNA made from an RNA template.")]),
        );

        // The lab's use: cDNA from a spliced mRNA has no introns.
        let (mature, introns) = spliced(dna);
        let cdna_first = first_strand(&bio5::to_rna(&mature));
        let mut intron_step = if introns.is_empty() {
            step("no_introns", format!("Why the lab does this: in a cell with introns, the messenger RNA has them already cut out, so cDNA made from it is the gene without introns. This sequence has no piece that begins with GT and ends with AG at least {} letters later, so nothing is missing here: the cDNA is as long as the gene, {n} letters.", bio5::MIN_INTRON))
        } else {
            let list = introns.iter().map(|&(s, e)| format!("{}–{} ({})", s + 1, e, short(&dna[s..e]))).collect::<Vec<_>>().join(", ");
            step("introns", format!("Why the lab does this: a messenger RNA has its introns already cut out, so cDNA made from it is the gene without them. By the GT…AG rule this sequence has {} intron(s): bases {list}. The spliced RNA is {} letters, so its cDNA is {} letters shorter than the gene. That is why a human gene can be put into bacteria, which cannot splice, only as cDNA.", introns.len(), mature.len(), n - mature.len()))
        }
        .a(dna)
        .b(mature.clone())
        .nums(vec![n as f64, mature.len() as f64]);
        intron_step.spans = introns.iter().map(|&(s, e)| (s, e, "intron")).collect();
        let mut blocks = vec![Shape::text("gene", -0.6, 0.45, format!("gene: {n} letters")).info("The DNA of the gene, introns included."), Shape::text("made", -0.6, -0.15, format!("cDNA: {} letters", mature.len())).info("The cDNA made from the spliced messenger RNA.")];
        let (mut at, mut x2, mut piece) = (0usize, -0.9f32, 0usize);
        let mut bar = |from: usize, to: usize, intron: bool, x2: &mut f32, piece: &mut usize| {
            if to <= from {
                return;
            }
            let (hw, mid) = ((to - from) as f32 * 0.9 / n as f32, -0.9 + (from + to) as f32 * 0.9 / n as f32);
            let what = if intron { "An intron: in the gene, but cut out of the messenger RNA and so missing from the cDNA." } else { "An exon: it stays in the messenger RNA and is in the cDNA." };
            blocks.push(Shape::block(format!("g{piece}"), mid, 0.25, hw, 0.05, if intron { [150, 140, 190] } else { DNA2 }).info(format!("{what} Bases {}–{to}.", from + 1)));
            if !intron {
                blocks.push(Shape::block(format!("c{piece}"), *x2 + hw, -0.35, hw, 0.05, DNA1).info(format!("In the cDNA: the exon of bases {}–{to}, joined to its neighbours.", from + 1)));
                *x2 += 2.0 * hw;
            }
            *piece += 1;
        };
        for &(s, e) in introns.iter().take(100) {
            bar(at, s, false, &mut x2, &mut piece);
            bar(s, e, true, &mut x2, &mut piece);
            at = e;
        }
        let rest = introns.get(100).map_or(n, |&(s, _)| s);
        bar(at, rest.max(at), false, &mut x2, &mut piece);
        steps.push(intron_step.sketch(blocks));

        // RT-PCR: counting transcripts by the cycle at which they are seen.
        let (few, many) = (1_000.0, 8_000.0);
        let (ct_few, ct_many) = (threshold_cycle(few), threshold_cycle(many));
        let curve = |start: f64| (0..=30).map(|c| (c as f64, (start * 2f64.powi(c)).min(THRESHOLD * 4.0).log10())).collect::<Vec<_>>();
        let chart = Chart {
            title: "RT-PCR: copies after each cycle (powers of ten)".into(),
            x: "cycle".into(),
            y: "log10 copies".into(),
            lines: vec![("1 000 transcripts".into(), DNA1, curve(few)), ("8 000 transcripts".into(), RNA, curve(many)), ("threshold".into(), [150, 156, 170], vec![(0.0, THRESHOLD.log10()), (30.0, THRESHOLD.log10())])],
            points: vec![(ct_few, THRESHOLD.log10(), DNA1), (ct_many, THRESHOLD.log10(), RNA)],
            mark: Some(ct_many),
        };
        let tube = |id: &str, x: f32, start: f64, ct: f64, color: [u8; 3]| {
            vec![
                Shape::block(format!("{id}bar"), x, -0.6 + ct as f32 * 0.02, 0.1, ct as f32 * 0.02, color).label(format!("{ct:.2} cycles")).info(format!("A sample that started with {start:.0} cDNA copies crosses the threshold after {ct:.2} cycles.")),
                Shape::text(format!("{id}name"), x, -0.75, format!("{start:.0} copies")).info("How many transcripts the sample held at the start (chosen for this example)."),
            ]
        };
        let mut tubes = tube("few", -0.4, few, ct_few, DNA1);
        tubes.extend(tube("many", 0.4, many, ct_many, RNA));
        steps.push(
            step("rt_pcr", format!("Counting transcripts: turn the RNA of a sample into cDNA, then run PCR and watch the cycle at which the copies pass a threshold. Each cycle doubles them, so a sample with more transcripts gets there sooner. An example with chosen numbers: 1 000 copies need {ct_few:.2} cycles to reach ten thousand million, 8 000 copies need {ct_many:.2}. Three cycles apart is a factor of 2³ = 8."))
                .nums(vec![ct_few, ct_many])
                .sketch(tubes)
                .chart(chart),
        );
        steps.push(
            step("result", format!("From {n} letters of RNA: a {k}-letter primer, a first strand that is the RNA's reverse complement, and a second strand with the RNA's own letters. The double-stranded copy is {n} base pairs; made from the spliced messenger RNA it would be {}.", mature.len()))
                .a(second.clone())
                .b(first.clone())
                .sketch(vec![Shape::helix('h', second.chars().take(31).collect::<String>(), 0.0, "The double-stranded DNA made from the RNA (its first letters)."), Shape::text("cdna", 0.0, 0.6, format!("{n} base pairs")).info("The length of the finished copy.")]),
        );

        let out = obj! {
            "rna" => rna.as_str(),
            "primer" => pr.as_str(),
            "primer_melts_near_c" => tm,
            "first_strand" => first.as_str(),
            "second_strand" => second.as_str(),
            "second_strand_equals_dna" => same,
            "introns" => Json::Array(introns.iter().map(|&(s, e)| Json::Array(vec![(s + 1).into(), e.into()])).collect()),
            "spliced_length" => mature.len(),
            "cdna_of_spliced_mrna" => cdna_first.as_str(),
            "threshold_cycle_1000" => ct_few,
            "threshold_cycle_8000" => ct_many,
        };
        Run { process: "retro".into(), dna: dna.to_string(), steps, out }
    }
}

/// A long run of letters, shortened for a sentence.
fn short(s: &str) -> String {
    if s.len() <= 24 { s.to_string() } else { format!("{}…{}", &s[..10], &s[s.len() - 10..]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_strand_is_the_reverse_complement_of_the_rna() {
        // By hand: RNA AUGGCU → DNA partner read backwards: AGCCAT.
        assert_eq!(first_strand("AUGGCU"), "AGCCAT");
        assert_eq!(second_strand("AGCCAT"), "ATGGCT");
        let dna = Retro.example();
        let first = first_strand(&bio5::to_rna(dna));
        assert_eq!(first, bio5::revcomp(dna));
        assert_eq!(second_strand(&first), dna);
        // The primer is the start of the first strand: that is where the enzyme begins.
        for k in [6, 12, 20] {
            assert!(first.starts_with(&primer(dna, k)));
        }
        assert_eq!(primer("ATGGCTAAAG", 6), "CTTTAG");
        assert_eq!(wallace("CTTTAG"), 2 * 4 + 4 * 2);
    }

    #[test]
    fn cdna_of_a_spliced_message_lacks_the_introns() {
        let dna = Retro.example();
        let (mature, introns) = spliced(dna);
        assert_eq!(introns, bio5::find_introns(dna));
        assert_eq!(introns, vec![(15, 34)]);
        assert_eq!(&dna[15..17], "GT");
        assert_eq!(&dna[32..34], "AG");
        assert_eq!(mature.len(), dna.len() - 19);
        assert_eq!(mature, format!("{}{}", &dna[..15], &dna[34..]));
        // With the intron gone the message reads through to its stop codon.
        assert_eq!(bio5::translate_orf(&mature), (0, "MAKELRQLEEALKRGDP".to_string(), true));
        assert_eq!(spliced("ACGT"), ("ACGT".to_string(), vec![]));
    }

    #[test]
    fn eight_times_the_transcripts_is_three_cycles_sooner() {
        assert!((threshold_cycle(1_000.0) - threshold_cycle(8_000.0) - 3.0).abs() < 1e-9);
        // 10^10 / 10^3 = 10^7 = 2^23.25…
        assert!((threshold_cycle(1_000.0) - 7.0 * 10f64.log2()).abs() < 1e-9);
        assert_eq!(threshold_cycle(THRESHOLD), 0.0);
    }

    #[test]
    fn the_run_grows_the_strand_and_checks_itself() {
        for len in [6.0, 12.0, 20.0] {
            let mut p = Params::default();
            p.set_number("primer", len);
            let r = Retro.run(Retro.example(), &p);
            assert!(r.steps.len() >= 6 && r.steps.len() <= 40);
            assert_eq!(r.out.get("second_strand_equals_dna"), Some(&Json::Bool(true)));
            assert_eq!(r.out.get("primer").and_then(Json::as_str).map(str::len), Some(len as usize));
            // Every letter written under the RNA is that letter's partner.
            for s in r.steps.iter().filter(|s| s.stage == "first_strand" || s.stage == "primer") {
                assert!(s.a.chars().zip(s.b.chars()).all(|(u, d)| d == ' ' || bio5::complement(u) == d));
            }
            let last = r.steps.iter().rfind(|s| s.stage == "first_strand").unwrap();
            assert!(!last.b.contains(' '));
        }
        let short = Retro.run("ACGTA", &Params::default());
        assert_eq!((short.steps.len(), short.steps[0].stage), (1, "short"));
        assert_eq!(Retro.run("ACGTAC", &Params::default()).out.get("primer").and_then(Json::as_str), Some("GTACGT"));
    }
}
