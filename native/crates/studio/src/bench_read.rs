//! What a benchmark result says: the plain name of each number, how far the true value may lie
//! from the measured one, what guessing would get, whether two runs really differ, and how long a
//! test will take. The questions of each run are kept in a file of their own, so an old run can be
//! read again and compared question by question.

use std::collections::HashMap;
use std::path::PathBuf;

use modeldive_analysis::probe_fit::wilson;
use modeldive_analysis::shift::sign_test;
use modeldive_core::datatk::stats::erfc;
use modeldive_core::Json;

use crate::bench::{self, Metric, Run, Sample};
use crate::lang::{mark, tr, tr_dyn, trf};

/// The tests that live in "Multiple choice" and "Exact match" runs are known by their task.
pub fn test_of(run: &Run) -> &str {
    if matches!(run.suite.as_str(), "Multiple choice" | "Exact match") { &run.task } else { &run.suite }
}

/// The name a reader sees for a test.
pub fn title(test: &str) -> String {
    match test {
        "speed" | "t2t speed" | "Speed" => tr("Speed"),
        "image speed" => tr("Picture speed"),
        "diffusion speed" => tr("Drawing speed"),
        "Custom multiple choice" | "custom" => tr("Your own questions"),
        "quick sample" => tr("Quick sample"),
        "quick maths sample" => tr("Quick maths sample"),
        "Serving" => tr("Endpoint latency"),
        _ => tr_dyn(test),
    }
}

/// Which way a number is better: more, or less. None when it only describes the run.
pub fn more_is_better(metric: &str) -> Option<bool> {
    let m = metric.to_ascii_lowercase();
    if m == "chance" || m == "always the average" || m == "memory" || m == "tokens" || m.starts_with("mean episode") || m.starts_with("model card") || m.starts_with("coverage") {
        return None;
    }
    let less = ["perplexity", "loss", "bits per", "time to", "latency", "ms", "milliseconds", "microseconds", "real-time factor", "wer", "cer", "mase", "smape", "crps", "average miss", "rmse", "negative log", "s/image", "s/step", "one row", "forward pass", "query (all", "encode", "prefill", "cost", "gap", "end to end", "ttft", "inter-token", "end-to-end", "p50", "p90", "p95", "p99"];
    Some(!less.iter().any(|l| m.starts_with(l)))
}

/// The plain name of a number.
pub fn plain(metric: &str) -> String {
    let digits = |p: &str| metric.strip_prefix(p).and_then(|d| d.parse::<usize>().ok());
    if let Some(n) = digits("pp") {
        return trf("Reading {} tokens", &[&n]);
    }
    if let Some(n) = digits("tg") {
        return trf("Writing {} tokens", &[&n]);
    }
    if let Some(n) = digits("write at ") {
        return trf("Writing after {} tokens", &[&n]);
    }
    if let Some(n) = digits("read at ") {
        return trf("Reading after {} tokens", &[&n]);
    }
    if let Some(n) = metric.strip_prefix("noise ") {
        return trf("Right with noise of {} spreads", &[&n]);
    }
    if let Some(n) = metric.strip_prefix("real-time factor at ").and_then(|s| s.strip_suffix(" s")) {
        return trf("Work per second, clip of {} s", &[&n]);
    }
    if let Some(n) = digits("recall@") {
        return trf("Found in the first {}", &[&n]);
    }
    if metric.starts_with("CRPS") {
        return tr("Miss as a share of the values");
    }
    match metric {
        "VQA accuracy" => tr("Right answers"),
        "ANLS" => tr("Right, nearly right in part"),
        "HR@10" => tr("Share found in the first ten"),
        "NDCG@10" | "nDCG@10" => tr("Found high in the first ten"),
        "MRR" => tr("One over its place, on average"),
        "MASE" => tr("Miss against repeating the last season"),
        "sMAPE" => tr("Miss in percent"),
        "coverage of the 80% interval" => tr("Truth inside the 80% band"),
        "mean return" => tr("Reward of an episode"),
        "mean episode length" => tr("Length of an episode"),
        "steps per second" => tr("Decisions a second"),
        "microseconds per step" => tr("Time for a decision"),
        "forecasts per second" => tr("Forecasts a second"),
        "milliseconds per forecast" => tr("Time for a forecast"),
        "milliseconds per picture" => tr("Time for a picture"),
        "nodes per second" => tr("Points a second"),
        "forward pass" => tr("Time for the whole graph"),
        "items scored per second" => tr("Items weighed in a second"),
        "query (all items)" => tr("Time for one person's list"),
        "one at a time" => tr("Rows a second, one by one"),
        "encode" => tr("Time to look at the picture"),
        "prefill" => tr("Time to read the question"),
        "bits per dimension" => tr("Bits for each number of an example"),
        "train accuracy" => tr("Right on what it learned from"),
        "acc" | "accuracy" | "exact match" | "test accuracy" => tr("Right answers"),
        "acc_norm" => tr("Right, judged per letter"),
        "chance" => tr("Guessing gets"),
        "balanced accuracy" => tr("Right, every class counted the same"),
        "macro F1" => tr("F1, averaged over the classes"),
        "average miss" => tr("Average miss"),
        "always the average" => tr("Miss of always saying the average"),
        "time to first token" => tr("Wait for the first token"),
        "memory" => tr("Memory in use"),
        "loss per token" => tr("Loss per token"),
        "bits per byte" => tr("Bits per byte"),
        "perplexity" => tr("Perplexity"),
        "real-time factor" => tr("Seconds of work per second of sound"),
        "signal to noise after coding" => tr("Sound kept after coding"),
        "audio seconds per second" | "speech seconds per second" => tr("Seconds of sound done in a second"),
        "tokens/s" => tr("Tokens a second"),
        "sentences/s" => tr("Sentences a second"),
        "images/s" | "pictures per second" => tr("Pictures a second"),
        "texts/s" => tr("Texts a second"),
        "rows per second" => tr("Rows a second"),
        "one row p50" => tr("One row, usual wait"),
        "one row p95" => tr("One row, slow wait"),
        "WER" => tr("Words wrong"),
        "CER" => tr("Letters wrong"),
        "latency" => tr("Time per question"),
        "cost" => tr("Cost"),
        "tokens" => tr("Tokens used"),
        _ => tr_dyn(metric),
    }
}

/// A number with its unit, as it is read.
pub fn amount(m: &Metric) -> String {
    let v = match m.unit.as_str() {
        "%" => return crate::util::ltr(crate::lang::digits(&format!("{:.1}%", m.value))),
        // The name says what is counted in a second.
        "tok/s" | "/s" | "pictures/s" | "forecasts/s" | "steps/s" | "rows/s" => return few_or_whole(if m.value >= 100.0 { m.value.round() } else { m.value }),
        "" => return few_or_whole(m.value),
        "GB" if m.value < 1.0 => return crate::util::ltr(format!("{} MB", few_or_whole((m.value * 1000.0).round()))),
        "s" if m.value < 0.1 => return crate::util::ltr(format!("{} ms", few(m.value * 1000.0))),
        _ => few(m.value),
    };
    crate::util::ltr(format!("{v} {}", m.unit))
}

/// The number that carries the verdict.
pub fn main_metric(run: &Run) -> Option<&Metric> {
    let first = ["tg", "write at "];
    if run.suite == "Speed" || run.suite == "Speed by length" {
        if let Some(m) = run.metrics.iter().find(|m| first.iter().any(|f| m.name.starts_with(f))) {
            return Some(m);
        }
    }
    run.metrics.first()
}

/// Questions asked: the ones kept, or the "n=" of the settings.
pub fn asked(run: &Run) -> usize {
    if !run.samples.is_empty() {
        return run.samples.len();
    }
    let at = |s: &str| s.split(|c: char| !(c.is_alphanumeric() || c == '=')).find_map(|w| w.strip_prefix("n=").and_then(|n| n.parse().ok()));
    at(&run.config).unwrap_or(0)
}

/// Right and asked, for a test whose score is a share of right answers.
pub fn right_of(run: &Run) -> Option<(usize, usize)> {
    let m = run.metrics.first()?;
    if !matches!(m.name.as_str(), "acc" | "accuracy" | "exact match") {
        return None;
    }
    let n = asked(run);
    (n > 0).then(|| ((m.value / 100.0 * n as f64).round() as usize, n))
}

/// What guessing gets, in the unit of the main number.
pub fn chance(run: &Run) -> Option<f64> {
    if let Some(m) = run.metrics.iter().find(|m| m.name == "chance") {
        return Some(m.value);
    }
    match test_of(run) {
        "CIFAR-10 zero-shot" | "Imagenette zero-shot" => Some(10.0),
        "Imagenette top-1" => Some(0.1),
        "SST-2" => Some(50.0),
        "MMLU" | "HellaSwag" | "ARC-Easy" | "ARC-Challenge" => Some(25.0),
        "PIQA" | "WinoGrande" | "BoolQ" => Some(50.0),
        "GSM8K" => Some(0.0),
        _ => None,
    }
}

/// What people score, as the papers of the tests report it.
pub fn people(test: &str) -> Option<f64> {
    match test {
        "MMLU" => Some(89.8),
        "HellaSwag" => Some(95.6),
        "PIQA" => Some(94.9),
        "WinoGrande" => Some(94.0),
        "BoolQ" => Some(90.0),
        _ => None,
    }
}

/// Where the true value of the main number lies, 95 times in 100: Wilson's interval for a share of
/// right answers, else 1.96 standard errors.
pub fn interval(run: &Run) -> Option<(f64, f64)> {
    if let Some((k, n)) = right_of(run) {
        let (a, b) = wilson(k, n);
        return Some((a * 100.0, b * 100.0));
    }
    let m = main_metric(run)?;
    let se = standard_error(run, m)?;
    Some((m.value - 1.96 * se, m.value + 1.96 * se))
}

/// The standard error of a number. The spread kept with a speed is between repetitions; with a
/// score it is a standard error already.
fn standard_error(run: &Run, m: &Metric) -> Option<f64> {
    let s = m.spread.filter(|s| s.is_finite())?;
    if run.suite == "Speed" || run.suite == "Speed by length" {
        let r = run.config.split_whitespace().find_map(|w| w.strip_prefix("r=")?.parse::<f64>().ok()).unwrap_or(1.0);
        return (r > 1.0).then(|| s / r.sqrt());
    }
    let error = matches!(m.name.as_str(), "loss per token" | "VQA accuracy" | "ANLS" | "CLIP score" | "bits per dimension" | "average miss");
    error.then_some(s)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tone {
    Good,
    Plain,
    /// The number cannot be relied on, or is no better than guessing.
    Warn,
}

fn p0(v: f64) -> String {
    format!("{v:.0}%")
}

/// A number short enough for a sentence.
pub fn few(v: f64) -> String {
    let a = v.abs();
    if a >= 1000.0 {
        crate::util::thousands(v.round().max(0.0) as u64)
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else if a >= 0.1 || a == 0.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

/// `few`, without decimals for a whole number.
pub fn few_or_whole(v: f64) -> String {
    if v.fract() == 0.0 && v >= 0.0 { crate::util::thousands(v as u64) } else { few(v) }
}

/// The result in words.
pub fn sentence(run: &Run) -> (String, Tone) {
    if run.config.contains("NOT A REAL SCORE") || run.config.contains("not a real score") {
        return (tr("The test data could not be fetched, so made-up stand-ins were used. This shows that the test runs, not how good the model is."), Tone::Warn);
    }
    let get = |n: &str| run.metrics.iter().find(|m| m.name == n).map(|m| m.value);
    let starts = |p: &str| run.metrics.iter().find(|m| m.name.starts_with(p));
    if let Some((k, n)) = right_of(run) {
        let (lo, hi) = interval(run).unwrap_or_default();
        let mut s = trf("{} of {} right ({}). With this many questions the true score is likely between {} and {}.", &[&k, &n, &p0(run.metrics[0].value), &p0(lo), &p0(hi)]);
        let tone = match chance(run).filter(|c| *c > 0.0) {
            Some(c) if lo > c => {
                s += " ";
                s += &trf("Guessing gets {}, so the model really knows some of this.", &[&p0(c)]);
                Tone::Good
            }
            Some(c) if hi < c => {
                s += " ";
                s += &trf("Guessing gets {}, so this is worse than guessing.", &[&p0(c)]);
                Tone::Warn
            }
            Some(c) => {
                s += " ";
                s += &trf("Guessing gets {}, so this cannot be told from guessing.", &[&p0(c)]);
                Tone::Warn
            }
            None => Tone::Plain,
        };
        return (s, tone);
    }
    if run.suite == "Speed" {
        let (pp, tg) = (starts("pp"), starts("tg"));
        if let Some(tg) = tg {
            let s = trf("It writes {} tokens a second. People read about 5 a second, so a reader {}.", &[&few(tg.value), &if tg.value >= 5.0 { tr("never waits for it") } else { tr("would wait for it") }]);
            let r = pp.map(|p| trf("It reads a prompt at {} tokens a second.", &[&few(p.value)])).unwrap_or_default();
            return (format!("{s} {r}"), if tg.value >= 5.0 { Tone::Good } else { Tone::Warn });
        }
        if let Some(pp) = pp {
            return (trf("It reads a prompt at {} tokens a second.", &[&few(pp.value)]), Tone::Plain);
        }
    }
    if run.suite == "Speed by length" {
        let w: Vec<(usize, f64)> = curve(run, "write at ");
        if let (Some(a), Some(b)) = (w.first(), w.last()) {
            let kept = b.1 / a.1.max(1e-9);
            let s = if kept > 0.9 {
                trf("Writing stays at about {} tokens a second up to {} tokens of context.", &[&few(b.1), &b.0])
            } else {
                trf("Writing slows from {} to {} tokens a second when {} tokens are already in: {} of its first speed.", &[&few(a.1), &few(b.1), &b.0, &p0(kept * 100.0)])
            };
            return (s, if b.1 >= 5.0 { Tone::Plain } else { Tone::Warn });
        }
    }
    if let Some(p) = get("perplexity") {
        let mut s = trf("At each token the model is as unsure as if it chose between {} equally likely ones.", &[&few(p)]);
        if let Some(v) = chance(run) {
            s += " ";
            s += &trf("Guessing over its whole vocabulary would give {}.", &[&crate::util::thousands(v as u64)]);
            return (s, if p < v { Tone::Good } else { Tone::Warn });
        }
        return (s, Tone::Plain);
    }
    if let (Some(m), Some(a)) = (get("average miss"), get("always the average")) {
        let s = trf("It misses by {} on average. Always saying the average would miss by {}.", &[&few(m), &few(a)]);
        return (s, if m < a { Tone::Good } else { Tone::Warn });
    }
    if let Some(c) = starts("noise 0") {
        let v = noise(run);
        if let Some(l) = v.iter().find(|x| x.0 >= 0.99) {
            let calm = v.iter().filter(|x| x.0 <= 0.26).map(|x| x.1).fold(f64::INFINITY, f64::min);
            let s = trf("Without noise it gets {} right. Errors of a quarter of each column's spread leave {}; errors as large as the spread leave {}.", &[&p0(c.value), &p0(calm), &p0(l.1)]);
            return (s, if c.value - calm > 15.0 { Tone::Warn } else { Tone::Good });
        }
    }
    if let Some(w) = get("WER") {
        return (trf("{} words in 100 are wrong. Good systems get about 2 to 5 wrong on clear speech.", &[&few(w)]), if w <= 10.0 { Tone::Good } else { Tone::Plain });
    }
    if let Some(m) = get("MASE") {
        let s = trf("Its miss is {} times that of simply repeating the last season.", &[&few(m)]);
        let s = format!("{s} {}", if m < 1.0 { tr("Below 1 the model earns its place.") } else { tr("Above 1 the simple rule is better.") });
        return (s, if m < 1.0 { Tone::Good } else { Tone::Warn });
    }
    if let Some(r) = get("real-time factor").or_else(|| starts("real-time factor").map(|m| m.value)) {
        let s = if r < 1.0 { trf("One second of sound takes {} seconds of work, so it keeps up with live sound.", &[&few(r)]) } else { trf("One second of sound takes {} seconds of work, so it cannot keep up with live sound.", &[&few(r)]) };
        let noise = get("signal to noise after coding");
        let s = match noise {
            Some(d) if d < 0.0 => format!("{s} {}", tr("Turned to codes and back, little of the sound is left: what the coding got wrong is louder than the sound itself.")),
            Some(d) => format!("{s} {}", trf("Turned to codes and back, the sound is {} decibels louder than what the coding got wrong.", &[&few(d)])),
            None => s,
        };
        return (s, if r < 1.0 && noise.is_none_or(|d| d >= 0.0) { Tone::Good } else { Tone::Warn });
    }
    if let Some(r) = get("Spearman") {
        return (trf("Its order of similar sentences agrees with people's at {} out of 100. 0 would be no agreement; good sentence encoders reach about 80 to 86.", &[&few(r)]), if r > 70.0 { Tone::Good } else { Tone::Plain });
    }
    if let Some(r) = get("HR@10") {
        return (trf("For {} of the users the hidden item is among the first ten it recommends.", &[&p0(r * 100.0)]), Tone::Plain);
    }
    if let (Some(m), c) = (get("mean return"), starts("model card return")) {
        let s = trf("One episode earns {} on average.", &[&few(m)]);
        return (match c { Some(c) => format!("{s} {}", trf("The model card reports {}.", &[&few(c.value)])), None => s }, Tone::Plain);
    }
    if let Some(r) = starts("BLEU").or_else(|| starts("ROUGE-1")) {
        return (trf("{} out of 100: how much of the wording is the same as in the human text. Two good people would not reach 100 either.", &[&few(r.value)]), Tone::Plain);
    }
    // Any other number, by its name and unit.
    let Some(m) = main_metric(run) else { return (tr("This run kept no numbers."), Tone::Warn) };
    let s = trf("{}: {}.", &[&plain(&m.name), &amount(m)]);
    let s = match more_is_better(&m.name) {
        Some(true) => format!("{s} {}", tr("More is better.")),
        Some(false) => format!("{s} {}", tr("Less is better.")),
        None => s,
    };
    (s, Tone::Plain)
}

/// The points of a "speed by length" run: (tokens already in, tokens a second).
pub fn curve(run: &Run, prefix: &str) -> Vec<(usize, f64)> {
    let mut v: Vec<(usize, f64)> = run.metrics.iter().filter_map(|m| Some((m.name.strip_prefix(prefix)?.parse().ok()?, m.value))).collect();
    v.sort_by_key(|x| x.0);
    v
}

/// The points of a noise run: (noise in spreads, % right).
pub fn noise(run: &Run) -> Vec<(f64, f64)> {
    run.metrics.iter().filter_map(|m| Some((m.name.strip_prefix("noise ")?.parse().ok()?, m.value))).collect()
}

// ---------------------------------------------------------------------------------------------
// Two runs

#[derive(Debug, Clone, PartialEq)]
pub struct Versus {
    /// The main number of each.
    pub a: f64,
    pub b: f64,
    /// On the questions both were asked: both right, only A, only B, neither.
    pub pairs: Option<[usize; 4]>,
    /// How often luck alone gives a difference at least this large.
    pub p: Option<f64>,
}

impl Versus {
    pub fn real(&self) -> Option<bool> {
        self.p.map(|p| p < 0.05)
    }
}

/// Whether two runs were the same test, so that their numbers can be set side by side.
pub fn comparable(a: &Run, b: &Run) -> bool {
    test_of(a) == test_of(b) && main_metric(a).map(|m| &m.name) == main_metric(b).map(|m| &m.name)
}

/// Compare two runs of the same test. With the questions of both at hand the test is paired
/// (McNemar's exact test on the questions where they differ), else of two separate samples.
pub fn versus(a: &Run, b: &Run) -> Option<Versus> {
    if !comparable(a, b) {
        return None;
    }
    let (ma, mb) = (main_metric(a)?, main_metric(b)?);
    let mut v = Versus { a: ma.value, b: mb.value, pairs: None, p: None };
    let (ra, rb) = (right_of(a), right_of(b));
    if ra.is_some() && rb.is_some() && !a.samples.is_empty() && !b.samples.is_empty() {
        let key = |s: &Sample| (clip(&s.prompt), clip(&s.expected));
        let seen: HashMap<_, bool> = a.samples.iter().map(|s| (key(s), s.correct)).collect();
        let mut t = [0usize; 4];
        for s in &b.samples {
            if let Some(x) = seen.get(&key(s)) {
                t[usize::from(!s.correct) + 2 * usize::from(!x)] += 1;
            }
        }
        // [both, only A, only B, neither]
        if t.iter().sum::<usize>() * 2 >= a.samples.len().min(b.samples.len()) {
            v.p = Some(sign_test(t[1], t[2]));
            v.pairs = Some(t);
            return Some(v);
        }
    }
    if let (Some((ka, na)), Some((kb, nb))) = (ra, rb) {
        v.p = Some(two_shares(ka, na, kb, nb));
    } else if let (Some(sa), Some(sb)) = (standard_error(a, ma), standard_error(b, mb)) {
        v.p = Some(two_means(ma.value, sa, mb.value, sb));
    }
    Some(v)
}

/// Two-sided test that two shares are the same (pooled z test).
pub fn two_shares(ka: usize, na: usize, kb: usize, nb: usize) -> f64 {
    let (na, nb) = (na.max(1) as f64, nb.max(1) as f64);
    let p = (ka + kb) as f64 / (na + nb);
    let se = (p * (1.0 - p) * (1.0 / na + 1.0 / nb)).sqrt();
    let d = ka as f64 / na - kb as f64 / nb;
    if se <= 0.0 { 1.0 } else { erfc((d / se).abs() / std::f64::consts::SQRT_2) }
}

fn two_means(a: f64, sa: f64, b: f64, sb: f64) -> f64 {
    let se = (sa * sa + sb * sb).sqrt();
    if se <= 0.0 { if a == b { 1.0 } else { 0.0 } } else { erfc(((a - b) / se).abs() / std::f64::consts::SQRT_2) }
}

/// A chance said as people say it.
pub fn odds(p: f64) -> String {
    if p < 0.001 {
        tr("less than 1 time in 1,000")
    } else if p >= 0.5 {
        tr("more often than not")
    } else {
        trf("about 1 time in {}", &[&(1.0 / p).round()])
    }
}

/// The comparison in words.
pub fn versus_sentence(v: &Versus, a: &str, b: &str, metric: &str) -> (String, Tone) {
    let better = more_is_better(metric).unwrap_or(true);
    let diff = v.b - v.a;
    if diff == 0.0 {
        return (tr("Both have the same score."), Tone::Plain);
    }
    let win = if (diff > 0.0) == better { b } else { a };
    let share = matches!(metric, "acc" | "accuracy" | "exact match");
    let by = if share { trf("{} points", &[&few(diff.abs())]) } else { few(diff.abs()) };
    let mut s = trf("{} is ahead by {}.", &[&win, &by]);
    s += " ";
    let tone = match v.p {
        Some(p) if p < 0.05 => {
            s += &trf("Luck alone gives a gap this large {}, so the difference is real.", &[&odds(p)]);
            Tone::Good
        }
        Some(p) => {
            s += &trf("Luck alone gives a gap this large {}, so this does not show which is better. Ask more questions.", &[&odds(p)]);
            Tone::Warn
        }
        None => {
            s += &tr("How much of that is luck cannot be said: the runs kept no error bar.");
            Tone::Plain
        }
    };
    (s, tone)
}

// ---------------------------------------------------------------------------------------------
// The questions of each run

fn clip(s: &str) -> String {
    s.trim().chars().take(160).collect()
}

fn samples_file(run: &Run) -> PathBuf {
    let mut h = 0xcbf29ce484222325u64;
    for b in format!("{}|{}|{}|{}|{}", run.when, run.model, run.suite, run.task, run.config).bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    crate::settings::dir().join("benchmark-questions").join(format!("{h:016x}.json"))
}

/// Keep the questions of a run (at most 5,000), to read and compare later.
pub fn keep_samples(run: &Run) {
    if run.samples.is_empty() {
        return;
    }
    let rows = run.samples.iter().take(5000).map(|s| Json::Array(vec![s.prompt.chars().take(300).collect::<String>().into(), clip(&s.expected).into(), clip(&s.got).into(), s.correct.into(), s.score.into()])).collect();
    let _ = modeldive_core::map::atomic_write(&samples_file(run), Json::Array(rows).to_compact().as_bytes());
}

/// The questions of a run from the history, when they were kept.
pub fn samples_of(run: &Run) -> Vec<Sample> {
    if !run.samples.is_empty() {
        return run.samples.clone();
    }
    let Some(j) = std::fs::read_to_string(samples_file(run)).ok().and_then(|t| Json::parse(&t).ok()) else { return Vec::new() };
    let s = |v: &Json| v.as_str().unwrap_or("").to_string();
    j.as_array().unwrap_or(&[]).iter().filter_map(|r| r.as_array().filter(|r| r.len() == 5)).map(|r| Sample { prompt: s(&r[0]), expected: s(&r[1]), got: s(&r[2]), correct: r[3].as_bool().unwrap_or(false), score: r[4].as_f64().unwrap_or(0.0) }).collect()
}

// ---------------------------------------------------------------------------------------------
// How long

/// Seconds a test of `n` questions will take, from earlier runs of the same model: the same test,
/// else any test that asks questions the same way. `n` is 0 for a test that counts nothing.
pub fn estimate(history: &[Run], model: &str, test: &str, n: usize) -> Option<f64> {
    let per = |r: &Run| {
        let k = asked(r);
        (k > 0).then(|| r.seconds / k as f64)
    };
    let own = || history.iter().rev().filter(|r| r.model == model);
    if let Some(r) = own().find(|r| test_of(r) == test) {
        return Some(per(r).filter(|_| n > 0).map_or(r.seconds, |s| s * n as f64));
    }
    let choice = bench::task(test).is_some_and(|t| !t.generative) || matches!(test, "Practice quiz" | "Custom multiple choice");
    own().filter(|_| choice).find(|r| r.suite == "Multiple choice").and_then(per).map(|s| s * n as f64)
}

pub fn duration(s: f64) -> String {
    if s < 1.5 {
        tr("about a second")
    } else if s < 90.0 {
        trf("about {} seconds", &[&s.round()])
    } else if s < 5400.0 {
        trf("about {} minutes", &[&(s / 60.0).round()])
    } else {
        trf("about {} hours", &[&few(s / 3600.0)])
    }
}

/// Verdicts of a run against guessing, for the assistant and the API.
pub fn to_json(run: &Run) -> Json {
    let mut j = run.to_json();
    j.insert("test", test_of(run));
    j.insert("reading", sentence(run).0);
    if let Some((lo, hi)) = interval(run) {
        j.insert("likely_between", Json::Array(vec![lo.into(), hi.into()]));
    }
    if let Some(c) = chance(run) {
        j.insert("guessing_gets", c);
    }
    if let Some(p) = people(test_of(run)) {
        j.insert("people_get", p);
    }
    j
}

/// Names of tests, for the translation files.
#[allow(dead_code)]
const NAMES: [&str; 4] = [mark("Practice quiz"), mark("Speed by length"), mark("Labelled table"), mark("Noise")];

#[cfg(test)]
mod tests {
    use super::*;

    fn quiz(model: &str, right: &[bool], chance: f64) -> Run {
        let k = right.iter().filter(|r| **r).count();
        Run {
            suite: "Multiple choice".into(),
            task: "Practice quiz".into(),
            model: model.into(),
            when: "2026-01-01 00:00 UTC".into(),
            config: format!("n={} zero-shot", right.len()),
            metrics: vec![Metric::new("acc", 100.0 * k as f64 / right.len() as f64, None, "%"), Metric::new("chance", chance, None, "%")],
            samples: right.iter().enumerate().map(|(i, r)| Sample { prompt: format!("q{i}"), expected: "a".into(), got: if *r { "a" } else { "b" }.into(), correct: *r, score: 0.0 }).collect(),
            seconds: 4.0,
        }
    }

    #[test]
    fn a_score_is_read_against_guessing() {
        // statsmodels proportion_confint(8, 10, method="wilson") = (0.4901625, 0.9433178)
        let r = quiz("m", &[true, true, true, true, true, true, true, true, false, false], 33.3);
        let (lo, hi) = interval(&r).unwrap();
        assert!((lo - 49.01625).abs() < 1e-3 && (hi - 94.33178).abs() < 1e-3);
        assert_eq!(right_of(&r), Some((8, 10)));
        assert_eq!(sentence(&r).1, Tone::Good);
        // The same score is no news where guessing gets half.
        assert_eq!(sentence(&quiz("m", &[true, true, true, true, true, true, true, true, false, false], 50.0)).1, Tone::Warn);
        // Read back from the history, without its questions, it says the same.
        let mut old = r.clone();
        old.samples.clear();
        assert_eq!((right_of(&old), interval(&old)), (right_of(&r), interval(&r)));
    }

    #[test]
    fn the_same_questions_are_compared_in_pairs() {
        // Ten questions: both right on 2, only B on 7, only A on 1. Exact McNemar on 1 and 7:
        // 2 · (1 + 8) / 2^8 = 0.0703125.
        let a: Vec<bool> = (0..10).map(|i| i < 3).collect();
        let b: Vec<bool> = (0..10).map(|i| i != 2).collect();
        let v = versus(&quiz("a", &a, 25.0), &quiz("b", &b, 25.0)).unwrap();
        assert_eq!(v.pairs, Some([2, 1, 7, 0]));
        assert!((v.p.unwrap() - 0.0703125).abs() < 1e-12);
        assert_eq!(v.real(), Some(false));
        // Without the questions the two shares are compared: 45 of 100 and 30 of 100, z = 2.1909.
        assert!((two_shares(45, 100, 30, 100) - 0.028460).abs() < 1e-5);
        let mut other = quiz("c", &a, 25.0);
        other.task = "MMLU".into();
        assert!(versus(&other, &quiz("b", &b, 25.0)).is_none());
    }

    #[test]
    fn speed_is_compared_against_its_wobble() {
        let run = |v: f64, sd: f64| Run { suite: "Speed".into(), task: "pp64 tg16".into(), model: "m".into(), when: String::new(), config: "r=4 d=0".into(), metrics: vec![Metric::new("pp64", 500.0, Some(9.0), "tok/s"), Metric::new("tg16", v, Some(sd), "tok/s")], samples: Vec::new(), seconds: 1.0 };
        // Standard errors 2 and 2, difference 10: z = 3.5355, p = 0.000407.
        let v = versus(&run(50.0, 4.0), &run(60.0, 4.0)).unwrap();
        assert!((v.p.unwrap() - 0.000407).abs() < 2e-6 && v.a == 50.0);
        assert_eq!(sentence(&run(4.0, 0.1)).1, Tone::Warn);
        assert!(more_is_better("tg128") == Some(true) && more_is_better("time to first token") == Some(false) && more_is_better("chance").is_none());
    }

    #[test]
    fn time_is_told_from_earlier_runs() {
        let h = [quiz("m", &[true; 10], 25.0)];
        assert_eq!(estimate(&h, "m", "Practice quiz", 40), Some(16.0));
        assert_eq!(estimate(&h, "m", "MMLU", 100), Some(40.0));
        assert_eq!(estimate(&h, "other", "MMLU", 100), None);
        assert_eq!(estimate(&h, "m", "GSM8K", 100), None);
    }
}
