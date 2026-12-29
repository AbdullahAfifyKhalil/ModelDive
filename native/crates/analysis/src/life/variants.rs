//! Not written yet.

use super::{mark, step, Group, Params, Process};
use crate::bio5::Run;

pub struct Variants;

impl Process for Variants {
    fn key(&self) -> &'static str {
        "variants"
    }
    fn name(&self) -> &'static str {
        mark("variants")
    }
    fn about(&self) -> &'static str {
        mark("This process is still being written, variants.")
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
