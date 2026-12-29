//! The live processes of the Bioinformatics view, one file each.
//!
//! To add a process: write `life/<name>.rs` with a unit struct that implements [`Process`], and
//! add it to [`ALL`]. Nothing else: the page's list, the action's choices, the headset and the
//! tests all read the registry. Wrap every text a person reads as a name, a description or the
//! label of a setting in [`mark`], so that it is found for translation.
//!
//! A process works everything out from the letters it is given. Where something is simulated
//! (reads, counts, a population), it is drawn from a seeded generator and the step says so.
//!
//! Each step may carry a [`Shape`] sketch, drawn in 3-D as it stands (on the page and in a
//! headset), and a [`Chart`] for the page. The sketch lives on a board: x from -1 (left) to 1,
//! y from -1 (bottom) to 1, z a little towards the viewer. At most about 600 shapes a step.

use crate::bio5::{self, Run, Step};

mod classic;
pub mod assembly;
pub mod compare;
pub mod evolution;
pub mod expression;
pub mod kinetics;
pub mod motif;
pub mod orfs;
pub mod repair;
pub mod retro;
pub mod rna_fold;
pub mod search;
pub mod sequencing;
pub mod variants;

/// Marks a text for translation (the app translates it where it is shown).
pub const fn mark(english: &'static str) -> &'static str {
    english
}

/// Where a process stands in the page's list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// What a cell does by itself.
    Cell,
    /// What is done at the bench.
    Lab,
    /// What is done to the data afterwards.
    Data,
}

impl Group {
    pub const ALL: [Group; 3] = [Group::Cell, Group::Lab, Group::Data];
    pub fn name(self) -> &'static str {
        match self {
            Group::Cell => mark("In the cell"),
            Group::Lab => mark("In the lab"),
            Group::Data => mark("With the data"),
        }
    }
}

/// A setting of a process that a person may change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Param {
    /// The name in the action (lower case, no spaces).
    pub name: &'static str,
    /// What the page calls it (marked for translation).
    pub label: &'static str,
    /// One plain sentence for the action's description.
    pub about: &'static str,
    pub kind: ParamKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamKind {
    /// A number between `min` and `max`; `whole` numbers have no fraction.
    Number { default: f64, min: f64, max: f64, whole: bool },
    /// Letters of a second sequence (A, C, G, T), at most `max` of them; empty = the process's own.
    Letters { max: usize },
}

impl Param {
    pub const fn number(name: &'static str, label: &'static str, about: &'static str, default: f64, min: f64, max: f64) -> Param {
        Param { name, label, about, kind: ParamKind::Number { default, min, max, whole: false } }
    }
    pub const fn whole(name: &'static str, label: &'static str, about: &'static str, default: f64, min: f64, max: f64) -> Param {
        Param { name, label, about, kind: ParamKind::Number { default, min, max, whole: true } }
    }
    pub const fn letters(name: &'static str, label: &'static str, about: &'static str, max: usize) -> Param {
        Param { name, label, about, kind: ParamKind::Letters { max } }
    }
}

/// The settings a run was asked for. What is not given takes the process's default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Params {
    pub numbers: Vec<(String, f64)>,
    pub letters: Vec<(String, String)>,
}

impl Params {
    /// The number called `name` of this process: what was given, kept inside its range, or the default.
    pub fn number(&self, of: &dyn Process, name: &str) -> f64 {
        let Some(Param { kind: ParamKind::Number { default, min, max, whole }, .. }) = of.params().iter().find(|p| p.name == name) else { return 0.0 };
        let v = self.numbers.iter().find(|(n, _)| n == name).map_or(*default, |(_, v)| *v);
        let v = if v.is_finite() { v.clamp(*min, *max) } else { *default };
        if *whole { v.round() } else { v }
    }
    pub fn whole(&self, of: &dyn Process, name: &str) -> usize {
        self.number(of, name).max(0.0) as usize
    }
    /// The letters called `name`, cleaned to A, C, G, T and cut to the longest allowed; empty when not given.
    pub fn letters(&self, of: &dyn Process, name: &str) -> String {
        let max = of.params().iter().find(|p| p.name == name).map_or(0, |p| if let ParamKind::Letters { max } = p.kind { max } else { 0 });
        self.letters.iter().find(|(n, _)| n == name).map(|(_, v)| bio5::clean_dna(v).chars().take(max).collect()).unwrap_or_default()
    }
    pub fn set_number(&mut self, name: &str, v: f64) {
        self.numbers.retain(|(n, _)| n != name);
        self.numbers.push((name.to_string(), v));
    }
    pub fn set_letters(&mut self, name: &str, v: &str) {
        self.letters.retain(|(n, _)| n != name);
        self.letters.push((name.to_string(), v.to_string()));
    }
}

/// One process of the Life tab.
pub trait Process: Sync {
    /// The key in the action and in the scene's family (`life-<key>`): lower case, no spaces.
    fn key(&self) -> &'static str;
    /// Its name, marked for translation.
    fn name(&self) -> &'static str;
    /// What it is, in one plain sentence, marked for translation.
    fn about(&self) -> &'static str;
    fn group(&self) -> Group;
    /// The DNA it opens with, built to show what the process does.
    fn example(&self) -> &'static str;
    /// The settings a person may change (few).
    fn params(&self) -> &'static [Param] {
        &[]
    }
    /// Work it out, step by step. `dna` is clean (A, C, G, T) and not empty.
    fn run(&self, dna: &str, params: &Params) -> Run;
}

/// Every process, in the order the page shows them.
pub static ALL: &[&dyn Process] = &[
    &classic::REPLICATION,
    &classic::TRANSCRIPTION,
    &classic::SPLICING,
    &classic::TRANSLATION,
    &classic::FOLDING,
    &classic::MUTATION,
    &repair::Repair,
    &retro::Retro,
    &evolution::Evolution,
    &kinetics::Kinetics,
    &classic::PCR,
    &classic::DIGEST,
    &classic::CRISPR,
    &sequencing::Sequencing,
    &assembly::Assembly,
    &variants::Variants,
    &compare::Compare,
    &search::Search,
    &motif::Motif,
    &orfs::Orfs,
    &rna_fold::RnaFold,
    &expression::Expression,
];

/// The process with this key.
pub fn find(key: &str) -> Option<&'static dyn Process> {
    ALL.iter().copied().find(|p| p.key() == key)
}

/// The keys, in order.
pub fn keys() -> &'static [&'static str] {
    static KEYS: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    KEYS.get_or_init(|| ALL.iter().map(|p| p.key()).collect())
}

/// Every setting of any process, once each (the action offers them all).
pub fn all_params() -> Vec<Param> {
    let mut out: Vec<Param> = Vec::new();
    for p in ALL.iter().flat_map(|p| p.params()) {
        if !out.iter().any(|q| q.name == p.name) {
            out.push(*p);
        }
    }
    out
}

// ---------------------------------------------------------------- what a step shows

/// One thing of a step's picture. Ids are short and stable from step to step where the thing is
/// the same, so that it moves instead of being drawn anew.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// A box (a bar, a tile, a cell of a table): centre, half width and half height on the board.
    Block { id: String, at: [f32; 3], half: [f32; 2], color: [u8; 3], label: String, info: String },
    /// A ball (a molecule, a point of a plot).
    Dot { id: String, at: [f32; 3], r: f32, color: [u8; 3], label: String, info: String },
    /// A double helix along the board at height `y`, ids starting with `id` (one letter).
    Helix { id: char, seq: String, y: f32, info: String },
    /// One strand of letters at height `y` from `x` on, `step` apart (0 = spread over the board);
    /// its balls are `<id><k>`. A space in `seq` is a gap.
    Strand { id: String, seq: String, x: f32, y: f32, step: f32, info: String },
    /// An enzyme or another machine: a folded body.
    Enzyme { id: String, at: [f32; 3], r: f32, color: [u8; 3], label: String, info: String },
    /// Words standing in the picture.
    Text { id: String, at: [f32; 3], label: String, info: String },
    /// A line between two shapes, by their ids.
    Link { id: String, a: String, b: String, color: [u8; 3] },
}

impl Shape {
    pub fn block(id: impl Into<String>, x: f32, y: f32, hw: f32, hh: f32, color: [u8; 3]) -> Shape {
        Shape::Block { id: id.into(), at: [x, y, 0.0], half: [hw, hh], color, label: String::new(), info: String::new() }
    }
    pub fn dot(id: impl Into<String>, x: f32, y: f32, r: f32, color: [u8; 3]) -> Shape {
        Shape::Dot { id: id.into(), at: [x, y, 0.0], r, color, label: String::new(), info: String::new() }
    }
    pub fn enzyme(id: impl Into<String>, x: f32, y: f32, r: f32, color: [u8; 3]) -> Shape {
        Shape::Enzyme { id: id.into(), at: [x, y, 0.0], r, color, label: String::new(), info: String::new() }
    }
    pub fn text(id: impl Into<String>, x: f32, y: f32, label: impl Into<String>) -> Shape {
        Shape::Text { id: id.into(), at: [x, y, 0.0], label: label.into(), info: String::new() }
    }
    pub fn helix(id: char, seq: impl Into<String>, y: f32, info: impl Into<String>) -> Shape {
        Shape::Helix { id, seq: seq.into(), y, info: info.into() }
    }
    pub fn strand(id: impl Into<String>, seq: impl Into<String>, y: f32, info: impl Into<String>) -> Shape {
        Shape::Strand { id: id.into(), seq: seq.into(), x: -1.0, y, step: 0.0, info: info.into() }
    }
    pub fn link(id: impl Into<String>, a: impl Into<String>, b: impl Into<String>, color: [u8; 3]) -> Shape {
        Shape::Link { id: id.into(), a: a.into(), b: b.into(), color }
    }
    /// A strand that starts at `x` with its letters `step` apart.
    pub fn from(mut self, from_x: f32, apart: f32) -> Shape {
        if let Shape::Strand { x, step, .. } = &mut self {
            *x = from_x;
            *step = apart;
        }
        self
    }
    /// The short words on it.
    pub fn label(mut self, text: impl Into<String>) -> Shape {
        if let Shape::Block { label, .. } | Shape::Dot { label, .. } | Shape::Enzyme { label, .. } | Shape::Text { label, .. } = &mut self {
            *label = text.into();
        }
        self
    }
    /// What it is, said when it is pressed.
    pub fn info(mut self, text: impl Into<String>) -> Shape {
        match &mut self {
            Shape::Block { info, .. } | Shape::Dot { info, .. } | Shape::Enzyme { info, .. } | Shape::Text { info, .. } | Shape::Helix { info, .. } | Shape::Strand { info, .. } => *info = text.into(),
            Shape::Link { .. } => {}
        }
        self
    }
    /// Towards the viewer (0 = on the board; keep within 0..0.3).
    pub fn z(mut self, depth: f32) -> Shape {
        if let Shape::Block { at, .. } | Shape::Dot { at, .. } | Shape::Enzyme { at, .. } | Shape::Text { at, .. } = &mut self {
            at[2] = depth;
        }
        self
    }
}

/// A small chart for the page, beside the picture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Chart {
    pub title: String,
    pub x: String,
    pub y: String,
    /// Lines: a name, a colour and the points in order.
    pub lines: Vec<(String, [u8; 3], Vec<(f64, f64)>)>,
    /// Loose points.
    pub points: Vec<(f64, f64, [u8; 3])>,
    /// A place along x to mark (where the step is).
    pub mark: Option<f64>,
}

/// The colours of the four bases, as everywhere in the view.
pub fn base_color(c: char) -> [u8; 3] {
    match c.to_ascii_uppercase() {
        'A' => [90, 200, 120],
        'T' | 'U' => [240, 110, 110],
        'G' => [250, 200, 90],
        'C' => [100, 160, 250],
        _ => [150, 156, 170],
    }
}

/// A seeded generator (xorshift64*): the same seed always gives the same run.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Evenly in 0..1.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// A whole number below `n`.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.unit() * n as f64) as usize % n }
    }
    /// From the bell curve (mean 0, spread 1).
    pub fn normal(&mut self) -> f64 {
        let (a, b) = (self.unit().max(1e-12), self.unit());
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

/// A new step (for the files of this folder).
pub fn step(stage: &'static str, note: impl Into<String>) -> Step {
    Step { stage, note: note.into(), ..Default::default() }
}

/// Run the process with this key (`None` when there is none). An empty sequence takes the example.
pub fn run(key: &str, dna: &str, params: &Params) -> Option<Run> {
    let p = find(key)?;
    let clean = bio5::clean_dna(dna);
    let dna = if clean.is_empty() { p.example().to_string() } else { clean };
    let mut r = p.run(&dna, params);
    r.process = key.to_string();
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What every process owes the page, whoever wrote it.
    #[test]
    fn every_process_keeps_the_contract() {
        let mut seen = std::collections::HashSet::new();
        for p in ALL {
            let k = p.key();
            assert!(seen.insert(k), "{k} is there twice");
            assert!(!k.is_empty() && k.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{k}");
            assert!(!p.name().is_empty() && p.about().len() > 20, "{k} does not say what it is");
            assert!(p.params().len() <= 4, "{k} has too many settings");
            assert_eq!(bio5::clean_dna(p.example()), p.example(), "{k}: example");
            let a = run(k, "", &Params::default()).unwrap();
            assert_eq!(a, run(k, "", &Params::default()).unwrap(), "{k} is not the same twice");
            assert!(!a.steps.is_empty() && a.steps.len() <= 400, "{k}: {} steps", a.steps.len());
            for (i, s) in a.steps.iter().enumerate() {
                assert!(s.note.len() > 15, "{k} step {i} says nothing");
                assert!(s.sketch.len() <= 600, "{k} step {i}: {} shapes", s.sketch.len());
                let mut ids = std::collections::HashSet::new();
                for sh in &s.sketch {
                    match sh {
                        Shape::Block { id, at, label, info, .. } | Shape::Dot { id, at, label, info, .. } | Shape::Enzyme { id, at, label, info, .. } | Shape::Text { id, at, label, info } => {
                            assert!(ids.insert(id.clone()), "{k} step {i}: {id} twice");
                            assert!(at[0].abs() <= 1.05 && at[1].abs() <= 1.05 && (-0.05..=0.35).contains(&at[2]), "{k} step {i}: {id} at {at:?}");
                            assert!(!label.is_empty() || !info.is_empty(), "{k} step {i}: {id} says nothing");
                        }
                        Shape::Helix { y, info, seq, .. } | Shape::Strand { y, info, seq, .. } => assert!(y.abs() <= 1.0 && !info.is_empty() && !seq.is_empty(), "{k} step {i}: a strand"),
                        Shape::Link { .. } => {}
                    }
                }
                for sh in &s.sketch {
                    if let Shape::Link { id, a, b, .. } = sh {
                        let has = |x: &String| ids.contains(x) || s.sketch.iter().any(|q| matches!(q, Shape::Strand { id: p, .. } if x.starts_with(p.as_str())));
                        assert!(has(a) && has(b), "{k} step {i}: link {id} hangs loose");
                    }
                }
            }
            // Any sequence at all is taken, and so is every setting at both ends of its range.
            for dna in ["A", "ACGT", &"ACGTTGCA".repeat(75)] {
                let mut ps = vec![Params::default()];
                for end in 0..2 {
                    let mut q = Params::default();
                    for prm in p.params() {
                        match prm.kind {
                            ParamKind::Number { min, max, .. } => q.set_number(prm.name, if end == 0 { min } else { max }),
                            ParamKind::Letters { max } => q.set_letters(prm.name, &if end == 0 { "G".to_string() } else { "GATTACA".repeat(max / 7 + 1) }),
                        }
                    }
                    ps.push(q);
                }
                for q in &ps {
                    let r = run(k, dna, q).unwrap();
                    assert!(!r.steps.is_empty() && r.steps.len() <= 400, "{k} on {} letters", dna.len());
                    assert!(r.steps.iter().all(|s| s.sketch.len() <= 600), "{k} on {} letters draws too much", dna.len());
                }
            }
        }
    }
}
