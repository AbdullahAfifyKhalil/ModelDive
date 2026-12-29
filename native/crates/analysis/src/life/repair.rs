//! DNA repair, three textbook pathways in turn on the DNA given: mismatch repair (a wrong base in
//! the newly made strand is found, a stretch is cut out and filled in again from the template),
//! base excision repair (a C that lost its amino group reads as U; a glycosylase removes it, the
//! backbone is nicked, one base is put in, the nick sealed), and a double-strand break mended
//! from the sister copy (resection, strand invasion, copying, ligation) against end joining,
//! which loses letters. Every intermediate strand is worked out and the result is checked
//! against the original. The top strand is written 5'→3', its partner underneath 3'→5', so the
//! pairs stand in columns.

use super::{mark, step, Group, Param, Params, Process, Rng, Shape};
use crate::bio5::{self, Run, Step};
use modeldive_core::obj;

pub struct Repair;

const PARAMS: &[Param] = &[Param::whole("position", mark("Damage at base"), "DNA repair only: where the damage is, counting from 1 (kept inside the sequence).", 20.0, 1.0, 600.0)];

/// The shortest DNA the three pathways can be shown on.
pub const MIN_LEN: usize = 8;
/// How many letters on each side of a mismatch are cut out with it (a cell removes hundreds).
pub const PATCH: usize = 4;
/// How many letters of each 5' end are chewed back at a break (a cell removes hundreds).
pub const RESECT: usize = 4;
/// A missing letter in a strand.
const GAP: char = ' ';

fn put(s: &str, at: usize, c: char) -> String {
    s.chars().enumerate().map(|(k, x)| if k == at { c } else { x }).collect()
}

fn blank(s: &str, from: usize, to: usize) -> String {
    s.chars().enumerate().map(|(k, x)| if k >= from && k < to { GAP } else { x }).collect()
}

/// Mismatch repair.
#[derive(Clone, Debug, PartialEq)]
pub struct Mismatch {
    pub at: usize,
    /// The wrong base put into the new strand.
    pub wrong: char,
    /// The new strand with the wrong base, 3'→5'.
    pub damaged: String,
    /// What is cut out: from, to (exclusive).
    pub cut: (usize, usize),
    /// The new strand with the stretch removed.
    pub gapped: String,
    /// The letters written back, read off the template.
    pub patch: String,
    pub repaired: String,
}

/// A wrong base opposite letter `at` of the template `dna`, and its repair.
pub fn mismatch_repair(dna: &str, at: usize, rng: &mut Rng) -> Mismatch {
    let at = at.min(dna.len().saturating_sub(1));
    let right = dna[at..].chars().next().map_or('N', bio5::complement);
    let others: Vec<char> = "ACGT".chars().filter(|&c| c != right).collect();
    let wrong = others[rng.below(others.len())];
    let partner = bio5::complement_str(dna);
    let damaged = put(&partner, at, wrong);
    let cut = (at.saturating_sub(PATCH), (at + PATCH + 1).min(dna.len()));
    let gapped = blank(&damaged, cut.0, cut.1);
    // The polymerase reads the template and writes the partner of each letter.
    let patch = bio5::complement_str(&dna[cut.0..cut.1]);
    let repaired = format!("{}{patch}{}", &gapped[..cut.0], &gapped[cut.1..]);
    Mismatch { at, wrong, damaged, cut, gapped, patch, repaired }
}

/// Base excision repair.
#[derive(Clone, Debug, PartialEq)]
pub struct Excision {
    /// Whether the damaged C is on the top strand (otherwise on its partner).
    pub top: bool,
    pub at: usize,
    /// The damaged strand: U where the C was.
    pub deaminated: String,
    /// What the strand would be copied into if nothing were done: T where the C was.
    pub if_left: String,
    /// The base removed ('_' = sugar without a base).
    pub abasic: String,
    /// The sugar removed too: a one-letter gap.
    pub gapped: String,
    /// The base put in, read off the other strand.
    pub filled: char,
    pub repaired: String,
}

/// The C nearest to `at` loses its amino group and is repaired. `None` when neither strand has a C.
pub fn base_excision(dna: &str, at: usize) -> Option<Excision> {
    let nearest = |s: &str| s.char_indices().filter(|&(_, c)| c == 'C').map(|(k, _)| k).min_by_key(|&k| k.abs_diff(at));
    let partner = bio5::complement_str(dna);
    let (top, strand, other, c) = match nearest(dna) {
        Some(c) => (true, dna.to_string(), partner, c),
        None => (false, partner.clone(), dna.to_string(), nearest(&partner)?),
    };
    let filled = other[c..].chars().next().map_or('N', bio5::complement);
    let gapped = put(&strand, c, GAP);
    Some(Excision { top, at: c, deaminated: put(&strand, c, 'U'), if_left: put(&strand, c, 'T'), abasic: put(&strand, c, '_'), repaired: put(&gapped, c, filled), gapped, filled })
}

/// A double-strand break and its two repairs.
#[derive(Clone, Debug, PartialEq)]
pub struct Break {
    /// The break is between letter `at` and letter `at + 1` (so `at` letters lie to its left).
    pub at: usize,
    pub resected: usize,
    /// Both strands after the 5' ends are chewed back.
    pub top_resected: String,
    pub bottom_resected: String,
    /// The 3' tail of the left piece that goes into the sister copy, and what it pairs with there.
    pub tail: String,
    pub pairs_with: String,
    /// Where in the sister copy the tail found its match (0-based).
    pub found_at: usize,
    /// What the polymerase writes onto the tail, read off the sister copy.
    pub copied: String,
    pub top_repaired: String,
    pub bottom_repaired: String,
    /// End joining: letters lost on the left and on the right of the break, and the result.
    pub lost: (usize, usize),
    pub joined: String,
}

/// Break `dna` after letter `at` and repair it both ways. `sister` is the intact second copy.
pub fn double_strand_break(dna: &str, sister: &str, at: usize, rng: &mut Rng) -> Break {
    let n = dna.len();
    let at = at.clamp(1.min(n), n.saturating_sub(1));
    let r = RESECT.min(at).min(n - at);
    let partner = bio5::complement_str(dna);
    // The left piece's bottom strand and the right piece's top strand end 5' at the break.
    let top_resected = blank(dna, at, at + r);
    let bottom_resected = blank(&partner, at - r, at);
    let tail = dna[at - r..at].to_string();
    // The tail looks for its own letters in the sister copy; the match nearest the break counts.
    let found_at = (0..=sister.len().saturating_sub(r)).filter(|&k| sister[k..].starts_with(&tail)).min_by_key(|&k| k.abs_diff(at - r)).unwrap_or(at - r);
    let sister_bottom = bio5::complement_str(sister);
    let pairs_with = sister_bottom.chars().skip(found_at).take(r).collect();
    // The polymerase lengthens the tail, writing the partner of each letter of the sister's bottom strand.
    let copied = bio5::complement_str(&sister_bottom.chars().skip(found_at + r).take(r).collect::<String>());
    let top_repaired = format!("{}{copied}{}", &dna[..at], dna.get(at + copied.len()..).unwrap_or(""));
    // The bottom strand's gap is then filled from the mended top strand.
    let fill = bio5::complement_str(top_repaired.get(at - r..at).unwrap_or(""));
    let bottom_repaired = format!("{}{fill}{}", &partner[..at - r], &partner[at..]);
    // End joining trims the ends before gluing them: 1 to 3 letters from each side.
    let lost = ((1 + rng.below(3)).min(at.saturating_sub(1)), (1 + rng.below(3)).min((n - at).saturating_sub(1)));
    let joined = format!("{}{}", &dna[..at - lost.0], &dna[at + lost.1..]);
    Break { at, resected: r, top_resected, bottom_resected, tail, pairs_with, found_at, copied, top_repaired, bottom_repaired, lost, joined }
}

/// The picture: a window of both strands around `at`, with a marker and the machine at work.
struct Scene {
    from: usize,
    width: usize,
}

impl Scene {
    fn new(len: usize, at: usize) -> Scene {
        let width = len.min(31);
        Scene { from: at.saturating_sub(width / 2).min(len - width), width }
    }
    fn apart(&self) -> f32 {
        1.8 / self.width.max(12) as f32
    }
    fn x(&self, k: usize) -> f32 {
        -0.9 + (k.saturating_sub(self.from)).min(self.width.saturating_sub(1)) as f32 * self.apart()
    }
    fn cut(&self, s: &str) -> String {
        let w: String = s.chars().skip(self.from).take(self.width).collect();
        if w.is_empty() { GAP.to_string() } else { w }
    }
    /// Two strands in columns; `mark` = (letter, on the top strand?, what it is).
    fn strands(&self, top: &str, bottom: &str, mark: Option<(usize, bool, &str)>, machine: Option<(usize, &str, &str)>) -> Vec<Shape> {
        let mut v = vec![
            Shape::strand("t", self.cut(top), 0.1, format!("The top strand, 5'→3', from letter {}.", self.from + 1)).from(-0.9, self.apart()),
            Shape::strand("b", self.cut(bottom), -0.1, format!("The partner strand, 3'→5', from letter {}: each letter pairs with the one above it.", self.from + 1)).from(-0.9, self.apart()),
        ];
        if let Some((k, on_top, what)) = mark {
            v.push(Shape::dot("mark", self.x(k), if on_top { 0.24 } else { -0.24 }, 0.03, [245, 90, 90]).z(0.05).label("here").info(what));
        }
        if let Some((k, name, what)) = machine {
            v.push(Shape::enzyme("machine", self.x(k), 0.5, 0.13, [200, 170, 240]).z(0.1).label(name).info(what));
        }
        v
    }
    fn helix(&self, dna: &str, what: &str) -> Vec<Shape> {
        vec![Shape::helix('h', self.cut(dna), 0.0, what), Shape::text("ok", 0.0, 0.6, "whole again").info("Both strands are complete and every letter pairs with its partner.")]
    }
}

fn protein_note(before: &str, after: &str) -> String {
    let (_, p0, _) = bio5::translate_orf(before);
    let (_, p1, _) = bio5::translate_orf(after);
    let same = p0.chars().zip(p1.chars()).take_while(|(a, b)| a == b).count();
    if p0 == p1 {
        "The protein read from it happens to be unchanged.".to_string()
    } else {
        format!("The protein read from it goes from {} to {} amino acids and is the same only for the first {same}.", p0.chars().count(), p1.chars().count())
    }
}

impl Process for Repair {
    fn key(&self) -> &'static str {
        "repair"
    }
    fn name(&self) -> &'static str {
        mark("DNA repair")
    }
    fn about(&self) -> &'static str {
        mark("Three ways a cell mends its DNA: a wrong letter after copying, a damaged base, and a break through both strands.")
    }
    fn group(&self) -> Group {
        Group::Cell
    }
    fn example(&self) -> &'static str {
        "ATGGCTAAAGAACTGGTTCGTCAGCTGGAAGAAGCTCTGAAACGTGGTGATCCGGTTTAA"
    }
    fn params(&self) -> &'static [Param] {
        PARAMS
    }
    fn run(&self, dna: &str, params: &Params) -> Run {
        let n = dna.len();
        if n < MIN_LEN {
            let note = format!("This DNA has only {n} letter(s). To show a stretch being cut out and a break being mended, the repair needs at least {MIN_LEN}; please give a longer sequence.");
            return Run { process: "repair".into(), dna: dna.to_string(), steps: vec![step("short", note).a(dna)], out: obj! { "too_short" => true, "needed" => MIN_LEN } };
        }
        let at = params.whole(self, "position").clamp(1, n) - 1;
        let mut rng = Rng::new(n as u64 * 31 + at as u64);
        let partner = bio5::complement_str(dna);
        let scene = Scene::new(n, at);
        let mut steps: Vec<Step> = Vec::new();

        // ---- 1. mismatch repair
        let m = mismatch_repair(dna, at, &mut rng);
        let (old, right) = (&dna[at..at + 1], &partner[at..at + 1]);
        steps.push(
            step("mismatch", format!("The DNA has just been copied, and the polymerase slipped: opposite {old} at base {} the new strand got {} instead of {right}. (Which wrong letter is drawn with a fixed seed.) The two do not pair, so the helix has a small bump there.", at + 1, m.wrong))
                .at(at)
                .a(dna)
                .b(m.damaged.clone())
                .span(at, at + 1, "site")
                .sketch(scene.strands(dna, &m.damaged, Some((at, false, "The wrong base in the new strand: it does not pair with the letter above it.")), None)),
        );
        steps.push(
            step("detect", format!("A repair protein (MutS in bacteria) slides along and stops at the bump. Which strand is wrong? The old one is the template, so the cell trusts it and marks the new strand, the one that still has loose ends, for cutting near base {}.", at + 1))
                .at(at)
                .a(dna)
                .b(m.damaged.clone())
                .span(at, at + 1, "site")
                .sketch(scene.strands(dna, &m.damaged, Some((at, false, "The mismatch the repair protein has found.")), Some((at, "MutS", "The mismatch sensor: it feels the bump where two letters do not pair.")))),
        );
        steps.push(
            step("excise", format!("An exonuclease removes the wrong letter together with its neighbours: bases {}–{} of the new strand, {} letters, are gone. (A cell removes hundreds; here {PATCH} on each side.) The template strand is untouched.", m.cut.0 + 1, m.cut.1, m.cut.1 - m.cut.0))
                .at(at)
                .a(dna)
                .b(m.gapped.clone())
                .span(m.cut.0, m.cut.1, "cut")
                .sketch(scene.strands(dna, &m.gapped, None, Some((at, "exonuclease", "It chews away the stretch of the new strand that holds the wrong letter.")))),
        );
        let mmr_ok = m.repaired == partner;
        steps.push(
            step("resynthesis", format!("DNA polymerase reads the template across the gap and writes the partner of each letter: {}. Ligase seals the last bond. The new strand now {} the true partner of the template, letter for letter.", m.patch, if mmr_ok { "equals" } else { "differs from" }))
                .at(at)
                .a(dna)
                .b(m.repaired.clone())
                .span(m.cut.0, m.cut.1, "written")
                .sketch(scene.strands(dna, &m.repaired, None, Some((at, "polymerase", "It fills the gap, reading the template strand above.")))),
        );

        // ---- 2. base excision repair
        let ber = base_excision(dna, at);
        let mut ber_ok = None;
        match &ber {
            None => steps.push(
                step("no_c", "Base excision repair is shown on a C that loses its amino group, and this sequence has no C on either strand (it is all A and T). So this pathway is skipped here.")
                    .a(dna)
                    .b(partner.clone())
                    .sketch(scene.strands(dna, &partner, None, None)),
            ),
            Some(e) => {
                let which = if e.top { "the top strand" } else { "the partner strand" };
                let pair = |s: &str| if e.top { (s.to_string(), partner.clone()) } else { (dna.to_string(), s.to_string()) };
                let intact = if e.top { dna } else { partner.as_str() };
                let sc = Scene::new(n, e.at);
                let draw = |s: &str, mark: Option<&str>, machine: Option<(&str, &str)>| {
                    let (t, b) = pair(s);
                    sc.strands(&t, &b, mark.map(|w| (e.at, e.top, w)), machine.map(|(a, w)| (e.at, a, w)))
                };
                let stp = |stage: &'static str, note: String, s: &str| {
                    let (t, b) = pair(s);
                    step(stage, note).at(e.at).a(t).b(b).span(e.at, e.at + 1, "site")
                };
                steps.push(
                    stp("deaminate", format!("A different kind of damage, with no copying involved: the C at base {} of {which} (the C nearest to your position) loses its amino group, as happens by itself about a hundred times a day in a human cell. What is left is U, a letter that does not belong in DNA. Left alone, U is read like T, and after the next copying this place would be T: a mutation.", e.at + 1), &e.deaminated)
                        .sketch(draw(&e.deaminated, Some("A C that lost its amino group: it is now U."), None)),
                );
                steps.push(
                    stp("glycosylase", "The enzyme uracil-DNA glycosylase finds the U, flips it out of the helix and cuts the base off its sugar. The backbone is still whole, but one sugar now carries no letter (shown as _).".to_string(), &e.abasic)
                        .sketch(draw(&e.abasic, Some("A sugar without its base."), Some(("glycosylase", "Uracil-DNA glycosylase: it removes a U from DNA and leaves the backbone alone.")))),
                );
                steps.push(
                    stp("nick", "An AP endonuclease cuts the backbone next to the empty sugar, and the sugar is removed. A gap of exactly one letter is left, with the partner letter facing it.".to_string(), &e.gapped)
                        .sketch(draw(&e.gapped, None, Some(("endonuclease", "AP endonuclease: it nicks the backbone where a base is missing.")))),
                );
                let facing = if e.top { &partner[e.at..e.at + 1] } else { &dna[e.at..e.at + 1] };
                let ok = e.repaired == intact;
                ber_ok = Some(ok);
                steps.push(
                    stp("replace", format!("A polymerase reads the letter on the other strand, {facing}, and puts in its partner: {}. One base, no more.", e.filled), &e.repaired)
                        .sketch(draw(&e.repaired, None, Some(("polymerase", "It puts in the one missing base, read off the other strand.")))),
                );
                steps.push(
                    stp("seal", format!("Ligase closes the nick. The strand {} what it was before the damage; the mutation to T never happened.", if ok { "is again exactly" } else { "is not" }), &e.repaired)
                        .sketch(draw(&e.repaired, None, Some(("ligase", "It joins the two ends of the backbone.")))),
                );
            }
        }

        // ---- 3. double-strand break
        let d = double_strand_break(dna, dna, at.max(1), &mut rng);
        let (b0, r) = (d.at, d.resected);
        let sc = Scene::new(n, b0);
        steps.push(
            step("break", format!("The worst damage: both strands break between base {b0} and base {}, for example from radiation. The DNA is in two pieces of {b0} and {} letters, and nothing on the spot says how they belonged together.", b0 + 1, n - b0))
                .at(b0)
                .a(dna)
                .b(partner.clone())
                .span(b0 - 1, (b0 + 1).min(n), "cut")
                .sketch(sc.strands(dna, &partner, Some((b0, true, "The break: both strands are cut just before this letter.")), None)),
        );
        steps.push(
            step("resect", format!("Homologous recombination begins by making the damage look worse: nucleases chew back the strand that ends 5' on each side of the break, {r} letters here (hundreds in a cell). Two single-stranded tails with 3' ends are left; the left one reads {}.", d.tail))
                .at(b0)
                .a(d.top_resected.clone())
                .b(d.bottom_resected.clone())
                .span(b0 - r, b0 + r, "open")
                .sketch(sc.strands(&d.top_resected, &d.bottom_resected, None, Some((b0, "nuclease", "It trims the 5' ends at the break, leaving tails that can search for a match.")))),
        );
        let sister_bottom = bio5::complement_str(dna);
        let mut invade = sc.strands(&d.top_resected, &d.bottom_resected, None, Some((d.found_at, "Rad51", "Rad51 coats the tail and searches the sister copy for the same letters.")));
        invade.push(Shape::strand("s", sc.cut(&sister_bottom), -0.6, "The sister copy's matching strand, 3'→5': the intact second copy made when the DNA was replicated.").from(-0.9, sc.apart()));
        invade.push(Shape::text("sister", 0.0, -0.8, "sister copy").info("After replication the cell holds two identical copies; the intact one serves as the template."));
        steps.push(
            step("invade", format!("After replication the cell has a second, intact copy: the sister. The tail {} searches it and finds its match at bases {}–{}, where it pairs with {} on the sister's strand, pushing the sister's own strand aside.", d.tail, d.found_at + 1, d.found_at + r, d.pairs_with))
                .at(d.found_at)
                .a(d.top_resected.clone())
                .b(sister_bottom.clone())
                .span(d.found_at, d.found_at + r, "site")
                .sketch(invade),
        );
        let mut copy = sc.strands(&d.top_repaired, &d.bottom_resected, None, Some((b0, "polymerase", "It lengthens the tail, reading the sister copy.")));
        copy.push(Shape::strand("s", sc.cut(&sister_bottom), -0.6, "The sister copy's strand that is being read.").from(-0.9, sc.apart()));
        copy.push(Shape::text("sister", 0.0, -0.8, "sister copy").info("The intact second copy, used as the template."));
        steps.push(
            step("copy", format!("A polymerase lengthens the tail, reading the sister: it writes {}, the letters the top strand had lost. The tail lets go of the sister and pairs with the other side of the break; the top strand reaches across again.", d.copied))
                .at(b0)
                .a(d.top_repaired.clone())
                .b(d.bottom_resected.clone())
                .span(b0, b0 + d.copied.len(), "written")
                .sketch(copy),
        );
        let hr_ok = d.top_repaired == dna && d.bottom_repaired == partner;
        steps.push(
            step("ligate", format!("The gap in the partner strand is filled from the mended top strand and ligase seals every nick. Checked letter by letter, both strands {}: 0 letters lost.", if hr_ok { "equal the original" } else { "differ from the original" }))
                .at(b0)
                .a(d.top_repaired.clone())
                .b(d.bottom_repaired.clone())
                .sketch(sc.helix(&d.top_repaired, "The DNA after repair from the sister copy: the same letters as before the break.")),
        );
        let lost = d.lost.0 + d.lost.1;
        let frame = if lost.is_multiple_of(3) { "a multiple of three, so the reading frame holds but amino acids are missing" } else { "not a multiple of three, so every codon after the join is read differently" };
        let joined_partner = bio5::complement_str(&d.joined);
        let mut nhej = Scene::new(d.joined.len(), b0.saturating_sub(d.lost.0)).strands(&d.joined, &joined_partner, Some((b0 - d.lost.0, true, "The join: the letters that stood here are gone.")), Some((b0 - d.lost.0, "Ku + ligase", "Ku holds the two ends and a ligase glues them, whatever letters are left.")));
        nhej.push(Shape::text("lost", 0.0, -0.6, format!("{lost} letters lost")).info("End joining has no template, so what was trimmed from the ends is not written back."));
        steps.push(
            step("end_joining", format!("Without a sister copy (before replication) the cell uses end joining instead: the ends are trimmed, here {} letter(s) on the left and {} on the right (drawn with a fixed seed), and glued. The DNA is {} letters instead of {n}: {lost} lost, {frame}. {}", d.lost.0, d.lost.1, d.joined.len(), protein_note(dna, &d.joined)))
                .at(b0 - d.lost.0)
                .a(d.joined.clone())
                .b(joined_partner)
                .sketch(nhej),
        );
        let ber_word = match ber_ok {
            Some(true) => "base excision repair gave back the original",
            Some(false) => "base excision repair did not give back the original",
            None => "base excision repair had no C to work on",
        };
        steps.push(
            step("result", format!("Three kinds of damage, three answers. Mismatch repair {}; {ber_word}; recombination with the sister copy lost 0 letters, end joining lost {lost}. Repair that has a template to read is exact; repair without one is quick and leaves a scar.", if mmr_ok { "gave back the original" } else { "did not give back the original" }))
                .a(dna)
                .b(d.joined.clone())
                .sketch(scene.helix(dna, "The DNA as it was and, after template-based repair, as it is again.")),
        );

        let out = obj! {
            "position" => at + 1,
            "mismatch_wrong_base" => m.wrong.to_string(),
            "mismatch_cut" => vec![m.cut.0 + 1, m.cut.1],
            "mismatch_patch" => m.patch.as_str(),
            "mismatch_repaired" => mmr_ok,
            "excision_at" => ber.as_ref().map(|e| e.at + 1),
            "excision_on_top_strand" => ber.as_ref().map(|e| e.top),
            "excision_repaired" => ber_ok,
            "break_after" => b0,
            "resected" => r,
            "invading_tail" => d.tail.as_str(),
            "copied_from_sister" => d.copied.as_str(),
            "recombination_repaired" => hr_ok,
            "end_joining_lost" => lost,
            "end_joining_dna" => d.joined.as_str(),
        };
        Run { process: "repair".into(), dna: dna.to_string(), steps, out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_core::Json;

    const DNA: &str = "ATGGCTAAAGAACTGGTTCG";

    #[test]
    fn mismatch_repair_gives_back_the_true_partner() {
        for at in 0..DNA.len() {
            let m = mismatch_repair(DNA, at, &mut Rng::new(at as u64));
            let partner = bio5::complement_str(DNA);
            // Exactly one wrong letter, and it is not the partner of the template's letter.
            assert_eq!(m.damaged.chars().zip(partner.chars()).filter(|(a, b)| a != b).count(), 1);
            assert_ne!(m.wrong, bio5::complement(DNA.as_bytes()[at] as char));
            assert_eq!(m.gapped.matches(' ').count(), m.cut.1 - m.cut.0);
            assert!(m.cut.0 <= at && at < m.cut.1);
            assert_eq!(m.repaired, partner);
        }
        // By hand: template ACGTACGTACGT, damage at letter 6 (index 5): letters 2–10 are cut out.
        let m = mismatch_repair("ACGTACGTACGT", 5, &mut Rng::new(1));
        assert_eq!(m.cut, (1, 10));
        assert_eq!(m.patch, "GCATGCATG");
    }

    #[test]
    fn base_excision_puts_the_c_back() {
        let e = base_excision(DNA, 5).unwrap();
        // The C nearest to index 5 is index 4 (ATGG C TAAAG…).
        assert!(e.top);
        assert_eq!(e.at, 4);
        assert_eq!(e.deaminated, "ATGGUTAAAGAACTGGTTCG");
        assert_eq!(e.if_left, "ATGGTTAAAGAACTGGTTCG");
        assert_eq!(e.abasic, "ATGG_TAAAGAACTGGTTCG");
        assert_eq!(e.gapped, "ATGG TAAAGAACTGGTTCG");
        assert_eq!(e.filled, 'C');
        assert_eq!(e.repaired, DNA);
        // No C on top: the C is on the partner strand, opposite a G.
        let e = base_excision("AAGTTAAA", 0).unwrap();
        assert!(!e.top);
        assert_eq!(e.at, 2);
        assert_eq!(e.repaired, bio5::complement_str("AAGTTAAA"));
        assert!(base_excision("ATATATAT", 3).is_none());
    }

    #[test]
    fn recombination_is_exact_and_end_joining_loses_letters() {
        for at in 0..=DNA.len() {
            let d = double_strand_break(DNA, DNA, at, &mut Rng::new(at as u64 + 1));
            assert_eq!(d.top_repaired, DNA, "break at {at}");
            assert_eq!(d.bottom_repaired, bio5::complement_str(DNA));
            assert_eq!(d.joined.len(), DNA.len() - d.lost.0 - d.lost.1);
            assert!(DNA.starts_with(&d.joined[..d.at - d.lost.0]) && DNA.ends_with(&d.joined[d.at - d.lost.0..]));
        }
        // By hand, a break after letter 10 of ATGGCTAAAG|AACTGGTTCG.
        let d = double_strand_break(DNA, DNA, 10, &mut Rng::new(1));
        assert_eq!(d.tail, "AAAG");
        assert_eq!(d.pairs_with, "TTTC");
        assert_eq!(d.found_at, 6);
        assert_eq!(d.copied, "AACT");
        assert_eq!(d.top_resected, "ATGGCTAAAG    GGTTCG");
        assert_eq!(d.bottom_resected, "TACCGA    TTGACCAAGC");
        assert!(d.lost.0 >= 1 && d.lost.1 >= 1);
    }

    #[test]
    fn the_run_checks_itself_at_every_position() {
        for pos in [1.0, 2.0, 20.0, 59.0, 60.0, 600.0] {
            let mut p = Params::default();
            p.set_number("position", pos);
            let r = Repair.run(Repair.example(), &p);
            assert!(r.steps.len() >= 6 && r.steps.len() <= 40);
            for k in ["mismatch_repaired", "excision_repaired", "recombination_repaired"] {
                assert_eq!(r.out.get(k), Some(&Json::Bool(true)), "{k} at {pos}");
            }
            assert!(r.out.get("end_joining_lost").and_then(Json::as_f64).unwrap() >= 1.0);
        }
        let short = Repair.run("ACG", &Params::default());
        assert_eq!(short.steps.len(), 1);
        assert_eq!(short.steps[0].stage, "short");
    }
}
