//! Not written yet.

use super::{mark, step, Group, Params, Process};
use crate::bio5::Run;

pub struct RnaFold;

impl Process for RnaFold {
    fn key(&self) -> &'static str {
        "rna_fold"
    }
    fn name(&self) -> &'static str {
        mark("rna_fold")
    }
    fn about(&self) -> &'static str {
        mark("This process is still being written, rna_fold.")
    }
    fn group(&self) -> Group {
        Group::Data
    }
    fn example(&self) -> &'static str {
        "ATGGCTAGCAAGGGCGAGGAACTGTTCACCGGC"
    }
    fn run(&self, dna: &str, _: &Params) -> Run {
        Run { dna: dna.to_string(), steps: vec![step("soon", "This process is still being written.").a(dna)], ..Default::default() }
    }
}
