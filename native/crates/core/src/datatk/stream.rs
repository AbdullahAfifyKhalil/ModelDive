//! Out-of-core runs: a recipe over a file larger than memory, chunk by chunk. Steps that learn
//! from the data get one fitting pass each (over the earlier steps' output), then a last pass
//! applies everything and appends to the output file. Memory stays at one chunk plus what the
//! fitting keeps (exact counts and moments, a 100 000-value sample per column for quantiles,
//! row hashes for de-duplication).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::frame::{chunks, Frame, Progress, Sink};
use super::ops::{self, Env, Stats, Summary};
use super::recipe::Recipe;
use super::stats as st;
use crate::datasets::Rng;
use crate::{bail, obj, Json, Result};

const SAMPLE: usize = 100_000;

#[derive(Default)]
struct ColAcc {
    n: f64,
    sum: f64,
    // Welford for the variance.
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
    maxabs: f64,
    sample: Vec<f64>,
    seen: u64,
    labels: HashMap<String, usize>,
}

struct Streamed {
    cols: HashMap<String, ColAcc>,
    rows: usize,
}

impl Stats for Streamed {
    fn summary(&self, col: &str) -> Result<Summary> {
        let a = self.cols.get(col).ok_or_else(|| crate::Error::new(format!("No column {col}")))?;
        let _ = a.sum;
        Ok(Summary { n: a.n, mean: a.mean, std0: if a.n > 0.0 { (a.m2 / a.n).sqrt() } else { f64::NAN }, min: a.min, max: a.max, maxabs: a.maxabs })
    }
    fn quantile(&self, col: &str, q: f64) -> Result<f64> {
        let a = self.cols.get(col).ok_or_else(|| crate::Error::new(format!("No column {col}")))?;
        Ok(st::quantile(&st::sorted(&a.sample), q))
    }
    fn sample(&self, col: &str) -> Result<Vec<f64>> {
        Ok(self.cols.get(col).map(|a| a.sample.clone()).unwrap_or_default())
    }
    fn labels(&self, col: &str) -> Result<Vec<(String, usize)>> {
        Ok(self.cols.get(col).map(|a| a.labels.iter().map(|(k, v)| (k.clone(), *v)).collect()).unwrap_or_default())
    }
    fn rows(&self) -> usize {
        self.rows
    }
}

fn accumulate(acc: &mut Streamed, f: &Frame, wanted: &[String], labels: bool, rng: &mut Rng) {
    acc.rows += f.rows();
    for name in wanted {
        let Some(c) = f.cols.iter().find(|c| &c.name == name) else { continue };
        let a = acc.cols.entry(name.clone()).or_insert_with(|| ColAcc { min: f64::INFINITY, max: f64::NEG_INFINITY, ..Default::default() });
        let v = c.data.to_f64();
        for &x in &v {
            if !x.is_finite() {
                continue;
            }
            a.n += 1.0;
            a.sum += x;
            let d = x - a.mean;
            a.mean += d / a.n;
            a.m2 += d * (x - a.mean);
            a.min = a.min.min(x);
            a.max = a.max.max(x);
            a.maxabs = a.maxabs.max(x.abs());
            a.seen += 1;
            if a.sample.len() < SAMPLE {
                a.sample.push(x);
            } else {
                let j = (rng.next() % a.seen) as usize;
                if j < SAMPLE {
                    a.sample[j] = x;
                }
            }
        }
        if labels {
            for i in 0..c.data.len() {
                let cell = c.data.cell(i);
                if !cell.is_null() {
                    *a.labels.entry(cell.text()).or_insert(0) += 1;
                }
            }
        }
    }
}

/// Which steps need every row in memory (cannot be streamed), with their index.
pub fn blockers(r: &Recipe) -> Vec<(usize, String)> {
    r.steps.iter().enumerate().filter(|(_, s)| ops::mode(s) == "memory").map(|(i, s)| (i, ops::s(s, "op"))).collect()
}

/// Apply steps[..upto] (fitted) to a chunk; `seen` holds the dedup sets.
/// `reached[i]` counts the rows that have entered step i so far (a split's row numbers).
fn run_chunk(steps: &[Json], upto: usize, mut f: Frame, reached: &mut [u64], seen: &mut [HashSet<u64>], base: Option<&Path>) -> Result<Frame> {
    for (i, st) in steps.iter().take(upto).enumerate() {
        let fitted = st.get("fitted").cloned().unwrap_or(Json::Null);
        let n = f.rows() as u64;
        let mut env = Env { base, offset: reached[i], seen: Some(&mut seen[i]) };
        f = ops::apply_fitted(st, f, &fitted, &mut env)?.0;
        reached[i] += n;
    }
    Ok(f)
}

/// Stream `input` through the recipe into `output` (.csv or .jsonl). Returns a report with
/// rows in/out, passes, seconds and the fitted values of each step.
pub fn run(r: &Recipe, input: &Path, output: &Path, chunk: usize, progress: Progress) -> Result<Json> {
    let b = blockers(r);
    if !b.is_empty() {
        bail!("These steps need every row in memory and cannot be streamed: {}. Run them on a sample, or put them after a step that makes the data small (group, filter).", b.iter().map(|(i, o)| format!("{} ({o})", i + 1)).collect::<Vec<_>>().join(", "));
    }
    let start = std::time::Instant::now();
    let base = input.parent();
    let mut steps = r.steps.clone();
    let fit_steps: Vec<usize> = (0..steps.len()).filter(|&i| ops::mode(&steps[i]) == "fit").collect();
    let passes = fit_steps.len() + 1;
    let mut rng = Rng::new(11);
    let mut rows_in = 0u64;
    for (p, &k) in fit_steps.iter().enumerate() {
        let mut acc = Streamed { cols: HashMap::new(), rows: 0 };
        let mut schema: Option<Frame> = None;
        let mut seen: Vec<HashSet<u64>> = vec![HashSet::new(); steps.len()];
        let mut reached = vec![0u64; steps.len()];
        let mut offset = 0u64;
        let mut err = None;
        let labels = matches!(ops::s(&steps[k], "op").as_str(), "encode" | "fill_missing");
        let label_ok = |prog: f32, msg: &str| progress((p as f32 + prog) / passes as f32, &format!("pass {} of {passes} (fitting step {}): {msg}", p + 1, k + 1));
        chunks(input, chunk, &label_ok, &mut |f| {
            let n = f.rows() as u64;
            match run_chunk(&steps, k, f, &mut reached, &mut seen, base) {
                Ok(g) => {
                    let wanted = ops::cols(&steps[k], Some(&g));
                    if schema.is_none() {
                        schema = Some(g.head(1000));
                    }
                    let wanted = if ops::s(&steps[k], "op") == "infer_types" { g.names() } else { wanted };
                    accumulate(&mut acc, &g, &wanted, labels || ops::s(&steps[k], "op") == "infer_types", &mut rng);
                }
                Err(e) => {
                    err = Some(e);
                    return false;
                }
            }
            offset += n;
            true
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        rows_in = offset;
        let schema = schema.unwrap_or_default();
        let fitted = if ops::s(&steps[k], "op") == "infer_types" { ops::fit(&steps[k], &schema, &InSchema(&schema))? } else { ops::fit(&steps[k], &schema, &acc)? };
        steps[k].insert("fitted", fitted);
    }
    // Final pass.
    let mut sink = Sink::create(output)?;
    let mut seen: Vec<HashSet<u64>> = vec![HashSet::new(); steps.len()];
    let mut reached = vec![0u64; steps.len()];
    let mut offset = 0u64;
    let mut err = None;
    let p = fit_steps.len();
    let last = |prog: f32, msg: &str| progress((p as f32 + prog) / passes as f32, &format!("pass {passes} of {passes} (writing): {msg}"));
    chunks(input, chunk, &last, &mut |f| {
        let n = f.rows() as u64;
        let res = run_chunk(&steps, steps.len(), f, &mut reached, &mut seen, base).and_then(|g| sink.write(&g));
        if let Err(e) = res {
            err = Some(e);
            return false;
        }
        offset += n;
        true
    })?;
    if let Some(e) = err {
        return Err(e);
    }
    let rows_out = sink.finish()?;
    progress(1.0, "done");
    Ok(obj! {
        "input" => input.display().to_string(),
        "output" => output.display().to_string(),
        "rows_in" => if rows_in > 0 { rows_in } else { offset },
        "rows_out" => rows_out,
        "passes" => passes,
        "chunk_rows" => chunk,
        "seconds" => start.elapsed().as_secs_f64(),
        "fitted" => Json::Array(steps.iter().map(|s| s.get("fitted").cloned().unwrap_or(Json::Null)).collect()),
    })
}

/// Type inference decides from the first rows' text (a sample of the file).
struct InSchema<'a>(&'a Frame);
impl Stats for InSchema<'_> {
    fn summary(&self, col: &str) -> Result<Summary> {
        ops::InMemory(self.0).summary(col)
    }
    fn quantile(&self, col: &str, q: f64) -> Result<f64> {
        ops::InMemory(self.0).quantile(col, q)
    }
    fn sample(&self, col: &str) -> Result<Vec<f64>> {
        ops::InMemory(self.0).sample(col)
    }
    fn labels(&self, col: &str) -> Result<Vec<(String, usize)>> {
        ops::InMemory(self.0).labels(col)
    }
    fn rows(&self) -> usize {
        self.0.rows()
    }
}

/// Profile a whole file chunk by chunk.
pub fn profile(input: &Path, chunk: usize, progress: Progress, partial: &mut dyn FnMut(&Json)) -> Result<Json> {
    let start = std::time::Instant::now();
    let mut sp = super::profile::Streaming::default();
    let mut k = 0usize;
    chunks(input, chunk, progress, &mut |f| {
        sp.push(&f);
        k += 1;
        // A partial profile now and then, so views can show it forming.
        if k % 4 == 1 {
            partial(&sp.finish());
        }
        true
    })?;
    let mut out = sp.finish();
    out.insert("seconds", start.elapsed().as_secs_f64());
    out.insert("source", input.display().to_string());
    Ok(out)
}
