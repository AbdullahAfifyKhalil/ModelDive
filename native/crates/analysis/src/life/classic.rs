//! The first ten processes (worked out in `bio5`), as members of the registry.

use super::{mark, Group, Param, Params, Process};
use crate::bio5::{self, Run};

pub struct Classic {
    key: &'static str,
    name: &'static str,
    about: &'static str,
    group: Group,
    params: &'static [Param],
}

const MUTATION_PARAMS: &[Param] = &[
    Param::whole("kind_number", mark("Kind"), "Mutation only: 0 changes a letter, 1 adds one, 2 removes one (the `kind` word does the same).", 0.0, 0.0, 2.0),
    Param::whole("position", mark("At base"), "Mutation only: which letter, counting from 1.", 20.0, 1.0, 600.0),
];
const CRISPR_PARAMS: &[Param] = &[Param::letters("template", mark("Repair template"), "CRISPR only: the letters to put in at the cut; left out, the break is repaired by end joining, which loses bases.", 60)];
const PCR_PARAMS: &[Param] = &[Param::whole("cycles", mark("Cycles"), "PCR only: how many cycles to run.", 6.0, 1.0, 12.0)];

const fn classic(key: &'static str, name: &'static str, about: &'static str, group: Group, params: &'static [Param]) -> Classic {
    Classic { key, name, about, group, params }
}

pub static REPLICATION: Classic = classic("replication", mark("DNA replication"), mark("A cell copies its DNA: helicase opens the two strands and each one is copied into a new partner."), Group::Cell, &[]);
pub static TRANSCRIPTION: Classic = classic("transcription", mark("Transcription"), mark("A gene is read into messenger RNA, the working copy the cell translates."), Group::Cell, &[]);
pub static SPLICING: Classic = classic("splicing", mark("Splicing"), mark("The raw RNA copy is cut: the introns come out, the exons are joined, and the ends are capped."), Group::Cell, &[]);
pub static TRANSLATION: Classic = classic("translation", mark("Protein synthesis"), mark("The ribosome reads the messenger RNA three letters at a time and builds a chain of amino acids."), Group::Cell, &[]);
pub static FOLDING: Classic = classic("folding", mark("Folding (simplified model)"), mark("The finished chain collapses so that its water-fearing parts hide inside, shown here on a simple grid."), Group::Cell, &[]);
pub static MUTATION: Classic = classic("mutation", mark("Mutation"), mark("One letter of the DNA is changed, added or removed, and both proteins are translated to see what it did."), Group::Cell, MUTATION_PARAMS);
pub static PCR: Classic = classic("pcr", mark("PCR"), mark("A piece of DNA is copied again and again in a tube: heat separates, primers stick, the enzyme extends."), Group::Lab, PCR_PARAMS);
pub static DIGEST: Classic = classic("digest", mark("Restriction digest and gel"), mark("Enzymes cut the DNA where they recognise their own short word; the pieces are sorted by length on a gel."), Group::Lab, &[]);
pub static CRISPR: Classic = classic("crispr", mark("CRISPR-Cas9"), mark("A guide RNA leads Cas9 to one place with an NGG tag next to it, Cas9 cuts, and the cell repairs the break."), Group::Lab, CRISPR_PARAMS);

impl Process for Classic {
    fn key(&self) -> &'static str {
        self.key
    }
    fn name(&self) -> &'static str {
        self.name
    }
    fn about(&self) -> &'static str {
        self.about
    }
    fn group(&self) -> Group {
        self.group
    }
    fn example(&self) -> &'static str {
        bio5::example(self.key)
    }
    fn params(&self) -> &'static [Param] {
        self.params
    }
    fn run(&self, dna: &str, p: &Params) -> Run {
        match self.key {
            "mutation" => {
                let kind = bio5::MUTATIONS[p.whole(self, "kind_number").min(2)];
                let base = p.letters.iter().find(|(n, _)| n == "base").and_then(|(_, v)| bio5::clean_dna(v).chars().next());
                bio5::mutation(dna, kind, p.whole(self, "position").clamp(1, dna.len().max(1)), base)
            }
            "pcr" => bio5::pcr(dna, p.whole(self, "cycles")),
            "crispr" => {
                let t = p.letters(self, "template");
                bio5::crispr(dna, (!t.is_empty()).then_some(t.as_str()))
            }
            k => bio5::run(k, dna, "substitution", 1, None, None),
        }
    }
}
