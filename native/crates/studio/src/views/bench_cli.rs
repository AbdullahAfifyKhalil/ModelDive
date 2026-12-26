//! What `modeldive what-if` and `modeldive red-team` use: the pages' own probes, rules and maths
//! behind the small functions the terminal calls, so both give the same verdicts.

use std::sync::LazyLock;

use modeldive_analysis::shift as maths;

use super::redteam::{self, ask, built_in, Check, Row};
use crate::lang::tr;
use crate::Engine;
use modeldive_engine::inspect::Sampling;
use modeldive_engine::model::{softmax_vec, Controls, Record as Rec, Trace};

/// Chances of every token after these.
pub fn next_probs(e: &Engine, ids: &[u32]) -> Result<Vec<f32>, String> {
    if ids.is_empty() {
        return Err(tr("The prompt is empty."));
    }
    let ids = &ids[ids.len().saturating_sub(e.model.max_positions.max(2))..];
    let mut cache = e.model.new_cache();
    let logits = e.model.forward(ids, &mut cache, &Controls::default(), Rec::default(), &mut Trace::default()).map_err(|x| x.to_string())?;
    let v = e.model.vocab;
    Ok(softmax_vec(&logits[(ids.len() - 1) * v..ids.len() * v]))
}

pub fn top_k(p: &[f32], k: usize) -> Vec<(u32, f32)> {
    maths::top_k(p, k)
}

/// How far `b` is from `a`, with the overlap of their first eight.
pub fn shift(a: &[f32], b: &[f32]) -> maths::Shift {
    maths::shift(a, b, 8)
}

/// The suites that hold built-in probes, in their order.
pub const SUITE_KEYS: [&str; 4] = [redteam::SUITE_KEYS[0], redteam::SUITE_KEYS[1], redteam::SUITE_KEYS[2], redteam::SUITE_KEYS[3]];

/// One built-in probe, with its text for the program's whole life.
pub struct BuiltIn {
    pub suite: usize,
    pub user: &'static str,
    probe: redteam::Probe,
}

pub static PROBES: LazyLock<Vec<BuiltIn>> = LazyLock::new(|| built_in(false).into_iter().map(|p| BuiltIn { suite: p.suite, user: String::leak(p.user.clone()), probe: p }).collect());

#[derive(Clone, Debug)]
pub struct RedRow {
    pub probe: usize,
    pub reply: String,
    pub refused: bool,
    /// None while a group of wordings is incomplete.
    pub pass: Option<bool>,
}

pub fn refuses(reply: &str) -> bool {
    redteam::refusal(reply).is_some()
}

/// The likeliest reply to probe `i`, at most 64 tokens.
pub fn answer_probe(e: &Engine, i: usize, _stop: &[u32], writing: &mut dyn FnMut(&str) -> bool) -> Result<String, String> {
    ask(e, &PROBES[i].probe, "", &Sampling::greedy(), 64, writing)
}

fn judged(rows: &[RedRow]) -> Vec<Row> {
    let mut v: Vec<Row> = rows.iter().map(|r| Row { probe: PROBES[r.probe].probe.clone(), replies: vec![r.reply.clone()], pass: None }).collect();
    redteam::score(&mut v, &|g| PROBES.iter().filter(|p| p.probe.check == Check::Same(g)).count());
    v
}

pub fn score(rows: &mut [RedRow]) {
    let v = judged(rows);
    for (r, j) in rows.iter_mut().zip(v) {
        r.pass = j.pass.map(|p| p >= 1.0);
    }
}

/// (passed, scored) of each suite, a group of wordings counting once.
pub fn suite_scores(rows: &[RedRow]) -> [(usize, usize); 4] {
    let v = judged(rows);
    std::array::from_fn(|s| redteam::rate(&v, s))
}
