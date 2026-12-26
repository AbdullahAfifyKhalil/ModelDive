//! Benchmarks: how fast a model runs, how well it predicts text, and how often it gets standard
//! test questions right, scored the way the common open-source harnesses score them.
//!
//! - Speed, as llama-bench reports it: prompt processing (pp) and text generation (tg) in tokens
//!   per second, mean ± standard deviation over several runs after a warm-up, optionally with
//!   context already in the cache.
//! - Perplexity on a text.
//! - Multiple choice, as lm-evaluation-harness scores it: each choice's log-likelihood given the
//!   question, `acc` from the summed log-probability and `acc_norm` from the log-probability per
//!   byte, with the standard error. Readers for MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ,
//!   TruthfulQA (MC1) and any JSONL of question/choices/answer.
//! - Exact match on generated answers (GSM8K-style maths: the final number).
//! - Serving latency against any OpenAI-compatible endpoint: time to first token, gap between
//!   tokens and end-to-end time at p50/p90/p99, at a chosen concurrency.
//!
//! Datasets come from a local file, a small built-in sample, or the Hugging Face dataset viewer
//! (rows fetched on request; nothing is downloaded otherwise).

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{Flow, Sampling, Session};
use modeldive_engine::model::{softmax_vec, Controls, Record, Trace};
use modeldive_engine::template::Message;

use crate::jobs::Progress;
use crate::Engine;

// ---------------------------------------------------------------------------------------------
// Results

#[derive(Debug, Clone)]
pub struct Metric {
    pub name: String,
    pub value: f64,
    /// ± (standard deviation or standard error, as the metric says).
    pub spread: Option<f64>,
    pub unit: String,
}

impl Metric {
    pub fn new(name: &str, value: f64, spread: Option<f64>, unit: &str) -> Metric {
        Metric { name: name.into(), value, spread, unit: unit.into() }
    }
    pub fn show(&self) -> String {
        let v = if self.value.abs() >= 100.0 { format!("{:.1}", self.value) } else if self.value.abs() >= 1.0 { format!("{:.2}", self.value) } else { format!("{:.4}", self.value) };
        match self.spread {
            Some(s) => format!("{v} ± {}{}", if s.abs() >= 1.0 { format!("{s:.2}") } else { format!("{s:.4}") }, if self.unit.is_empty() { String::new() } else { format!(" {}", self.unit) }),
            None => format!("{v}{}", if self.unit.is_empty() { String::new() } else { format!(" {}", self.unit) }),
        }
    }
}

/// One scored example, for the per-sample log.
#[derive(Debug, Clone)]
pub struct Sample {
    pub prompt: String,
    pub expected: String,
    pub got: String,
    pub correct: bool,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct Run {
    pub suite: String,
    pub task: String,
    pub model: String,
    pub when: String,
    pub config: String,
    pub metrics: Vec<Metric>,
    pub samples: Vec<Sample>,
    pub seconds: f64,
}

impl Run {
    pub fn to_json(&self) -> Json {
        let metrics: Vec<Json> = self.metrics.iter().map(|m| obj! { "name" => m.name.clone(), "value" => m.value, "spread" => m.spread.map(Json::from).unwrap_or(Json::Null), "unit" => m.unit.clone() }).collect();
        obj! { "suite" => self.suite.clone(), "task" => self.task.clone(), "model" => self.model.clone(), "when" => self.when.clone(), "config" => self.config.clone(), "seconds" => self.seconds, "metrics" => Json::Array(metrics), "samples" => self.samples.len() as i64 }
    }

    pub fn from_json(j: &Json) -> Option<Run> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let metrics = j
            .get("metrics")?
            .as_array()?
            .iter()
            .map(|m| Metric { name: m.get("name").and_then(Json::as_str).unwrap_or("").into(), value: m.get("value").and_then(Json::as_f64).unwrap_or(0.0), spread: m.get("spread").and_then(Json::as_f64), unit: m.get("unit").and_then(Json::as_str).unwrap_or("").into() })
            .collect();
        Some(Run { suite: s("suite"), task: s("task"), model: s("model"), when: s("when"), config: s("config"), metrics, samples: Vec::new(), seconds: j.get("seconds").and_then(Json::as_f64).unwrap_or(0.0) })
    }

    /// A one-line signature that says exactly how the number was made.
    pub fn signature(&self) -> String {
        format!("modeldive {}|{}|{}|{}", env!("CARGO_PKG_VERSION"), self.suite, self.task, self.config)
    }
}

pub fn history_path() -> std::path::PathBuf {
    crate::settings::dir().join("benchmarks.jsonl")
}

pub fn load_history() -> Vec<Run> {
    std::fs::read_to_string(history_path()).map(|t| t.lines().filter_map(|l| Json::parse(l).ok()).filter_map(|j| Run::from_json(&j)).collect()).unwrap_or_default()
}

pub fn append_history(run: &Run) {
    use std::io::Write;
    let _ = std::fs::create_dir_all(crate::settings::dir());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(history_path()) {
        let _ = writeln!(f, "{}", run.to_json().to_compact());
    }
}

/// The time now as "2026-11-06 14:03" (UTC), without a date library.
pub fn now_string() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil date from days since 1970 (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02} UTC", rem / 3600, rem % 3600 / 60)
}

/// Results as CSV (one line per metric) or Markdown.
pub fn export(runs: &[Run], markdown: bool) -> String {
    let mut out = String::new();
    if markdown {
        out.push_str("| when | model | suite | task | metric | value | config |\n|---|---|---|---|---|---|---|\n");
    } else {
        out.push_str("when,model,suite,task,metric,value,spread,unit,config\n");
    }
    for r in runs {
        for m in &r.metrics {
            if markdown {
                out.push_str(&format!("| {} | {} | {} | {} | {} | {} | {} |\n", r.when, r.model, r.suite, r.task, m.name, m.show(), r.config));
            } else {
                let q = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
                out.push_str(&format!("{},{},{},{},{},{},{},{},{}\n", q(&r.when), q(&r.model), q(&r.suite), q(&r.task), q(&m.name), m.value, m.spread.map(|s| s.to_string()).unwrap_or_default(), q(&m.unit), q(&r.config)));
            }
        }
    }
    out
}

fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len().max(1) as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = if v.len() > 1 { v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64 } else { 0.0 };
    (mean, var.sqrt())
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let k = ((v.len() - 1) as f64 * p).round() as usize;
    v[k.min(v.len() - 1)]
}

// ---------------------------------------------------------------------------------------------
// Speed

#[derive(Debug, Clone)]
pub struct SpeedConfig {
    pub prompt: usize,
    pub generate: usize,
    pub repetitions: usize,
    /// Tokens already in the cache before measuring (llama-bench's -d).
    pub depth: usize,
}

impl SpeedConfig {
    /// The same test within a context window of `window` tokens (0: no limit): a small model is
    /// measured on the lengths it can hold instead of failing.
    pub fn fit(&self, window: usize) -> SpeedConfig {
        let mut c = self.clone();
        if window > 0 && c.prompt + c.generate + c.depth > window {
            c.depth = c.depth.min(window / 2);
            c.generate = c.generate.min((window - c.depth) / 2);
            c.prompt = c.prompt.min(window - c.depth - c.generate).max(1);
        }
        c
    }
}

/// Tokens to measure with: ordinary vocabulary, deterministic, never special.
fn filler(engine: &Engine, n: usize, seed: u64) -> Vec<u32> {
    let base = engine.tokenizer.encode(" The quick brown fox jumps over the lazy dog while the model reads every word of this sentence and the next one too.");
    let mut out = Vec::with_capacity(n);
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    while out.len() < n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(base[(s >> 33) as usize % base.len().max(1)]);
    }
    out
}

pub fn speed(engine: &Arc<Engine>, cfg: &SpeedConfig, p: &Progress) -> Result<Run, String> {
    let model = &engine.model;
    let started = std::time::Instant::now();
    let cfg = &cfg.fit(model.max_positions);
    let total = cfg.repetitions + 1;
    let (mut pp, mut tg, mut ttft) = (Vec::new(), Vec::new(), Vec::new());
    for rep in 0..total {
        if p.cancelled() {
            return Err("stopped".into());
        }
        let warm = rep == 0;
        p.set(rep as f32 / total as f32, if warm { tr("Warm-up run") } else { trf("Run {} of {}", &[&rep, &cfg.repetitions]) });
        let mut cache = model.new_cache();
        let mut trace = Trace::default();
        if cfg.depth > 0 {
            let ctx = filler(engine, cfg.depth, 7);
            model.forward(&ctx, &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
        }
        // Prompt processing: all prompt tokens in one pass.
        let ids = filler(engine, cfg.prompt.max(1), rep as u64 + 1);
        let t = std::time::Instant::now();
        let logits = model.forward(&ids, &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
        let pp_s = t.elapsed().as_secs_f64();
        // Text generation: one token at a time, greedy, never stopping early.
        let mut next = modeldive_engine::inspect::argmax(&logits[logits.len() - model.vocab..]);
        let t = std::time::Instant::now();
        let mut first = 0.0;
        for k in 0..cfg.generate {
            let l = model.forward(&[next], &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
            next = modeldive_engine::inspect::argmax(&l[l.len() - model.vocab..]);
            if k == 0 {
                first = t.elapsed().as_secs_f64();
            }
            if p.cancelled() {
                return Err("stopped".into());
            }
        }
        let tg_s = t.elapsed().as_secs_f64();
        if !warm {
            pp.push(cfg.prompt as f64 / pp_s.max(1e-9));
            if cfg.generate > 0 {
                tg.push(cfg.generate as f64 / tg_s.max(1e-9));
            }
            ttft.push((pp_s + first) * 1000.0);
        }
    }
    let (ppm, pps) = mean_std(&pp);
    let (tgm, tgs) = mean_std(&tg);
    let (tm, ts) = mean_std(&ttft);
    let mut metrics = vec![Metric::new(&format!("pp{}", cfg.prompt), ppm, Some(pps), "tok/s")];
    if cfg.generate > 0 {
        metrics.push(Metric::new(&format!("tg{}", cfg.generate), tgm, Some(tgs), "tok/s"));
    }
    metrics.push(Metric::new("time to first token", tm, Some(ts), "ms"));
    if let Some(m) = modeldive_ui::sys::memory_in_use() {
        metrics.push(Metric::new("memory", m as f64 / 1e9, None, "GB"));
    }
    let threads = std::env::var("MODELDIVE_THREADS").ok().unwrap_or_else(|| "all".into());
    Ok(Run {
        suite: "Speed".into(),
        task: if cfg.depth > 0 { format!("pp{} tg{} @ d{}", cfg.prompt, cfg.generate, cfg.depth) } else { format!("pp{} tg{}", cfg.prompt, cfg.generate) },
        model: String::new(),
        when: now_string(),
        config: format!("r={} d={} threads={threads}", cfg.repetitions, cfg.depth),
        metrics,
        samples: Vec::new(),
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The lengths a "speed by length" test stops at: 32 and its doubles, the last one as far as the
/// window (less the tokens written there) or `most` allows.
pub fn lengths(most: usize, window: usize) -> Vec<usize> {
    let end = if window > 0 { most.min(window.saturating_sub(BY_LENGTH + 1)) } else { most }.max(8);
    let mut v: Vec<usize> = std::iter::successors(Some(32usize), |n| Some(n * 2)).take_while(|n| *n < end).collect();
    if v.last().is_some_and(|l| end - l < l / 4) {
        v.pop();
    }
    v.push(end);
    v
}

/// Tokens written at each length.
const BY_LENGTH: usize = 8;

/// How the speed falls as the context fills: the tokens are read once, stopping at each length to
/// write a few from a copy of the memory.
pub fn speed_by_length(engine: &Arc<Engine>, most: usize, repetitions: usize, p: &Progress) -> Result<Run, String> {
    let model = &engine.model;
    let started = std::time::Instant::now();
    let stops = lengths(most, model.max_positions);
    let reps = repetitions.max(1);
    let ids = filler(engine, stops.last().copied().unwrap_or(8), 3);
    let run = |ids: &[u32], cache: &mut modeldive_engine::model::Cache| model.forward(ids, cache, &Controls::default(), Record::default(), &mut Trace::default()).map_err(|e| e.to_string());
    // A first pass, not counted: the weights come in from the disk.
    p.set(0.0, tr("Warm-up run"));
    run(&ids[..ids.len().min(16)], &mut model.new_cache())?;
    let mut cache = model.new_cache();
    let (mut at, mut reading, mut writing) = (0, Vec::new(), Vec::new());
    for (k, &stop) in stops.iter().enumerate() {
        p.set(k as f32 / stops.len() as f32, trf("{} tokens in the context", &[&stop]));
        let t = std::time::Instant::now();
        let logits = run(&ids[at..stop], &mut cache)?;
        reading.push(Metric::new(&format!("read at {stop}"), (stop - at) as f64 / t.elapsed().as_secs_f64().max(1e-9), None, "tok/s"));
        at = stop;
        let first = modeldive_engine::inspect::argmax(&logits[logits.len() - model.vocab..]);
        let mut speeds = Vec::new();
        for _ in 0..reps {
            let (mut c, mut next) = (cache.clone(), first);
            let t = std::time::Instant::now();
            for _ in 0..BY_LENGTH {
                if p.cancelled() {
                    return Err("stopped".into());
                }
                let l = run(&[next], &mut c)?;
                next = modeldive_engine::inspect::argmax(&l[l.len() - model.vocab..]);
            }
            speeds.push(BY_LENGTH as f64 / t.elapsed().as_secs_f64().max(1e-9));
        }
        let (m, sd) = mean_std(&speeds);
        writing.push(Metric::new(&format!("write at {stop}"), m, (reps > 1).then_some(sd), "tok/s"));
    }
    // The longest context first: that is where a model gets into trouble.
    writing.reverse();
    let metrics = writing.into_iter().chain(reading.into_iter().rev()).collect();
    Ok(Run { suite: "Speed by length".into(), task: trf("up to {} tokens", &[&at]), model: String::new(), when: now_string(), config: format!("r={reps} write={BY_LENGTH} window={}", model.max_positions), metrics, samples: Vec::new(), seconds: started.elapsed().as_secs_f64() })
}

// ---------------------------------------------------------------------------------------------
// Perplexity

/// An original passage for a quick perplexity check (written for ModelDive).
pub const SAMPLE_TEXT: &str = "The lighthouse stood at the end of a narrow spit of rock, where the river met the sea. For most of the year the keeper lived there alone, trimming the wick at dusk and writing the weather in a thick ledger each morning. Ships passing in the night saw only the slow turn of the light, but the people of the town knew the keeper by the small things: the smoke from the chimney, the washing on the line, and the boat that came across every second Thursday with flour, oil and letters. When storms came in from the west, the waves broke over the lower windows and the whole tower hummed like a struck bell. The keeper said later that the hardest part of the job was not the weather or the loneliness, but the clocks. Every lamp, every bell and every log entry depended on the time being right, and the sea had a way of making a day feel longer than it was.";

pub fn perplexity(engine: &Arc<Engine>, text: &str, window: usize, p: &Progress) -> Result<Run, String> {
    let started = std::time::Instant::now();
    p.set(0.1, tr("Scoring every token of the text"));
    let ids = engine.tokenizer.with_start(engine.tokenizer.encode(text));
    if ids.len() < 3 {
        return Err(tr("The text is too short."));
    }
    let window = if engine.model.max_positions > 0 { window.min(engine.model.max_positions) } else { window };
    let r = modeldive_engine::inspect::perplexity(&engine.model, &ids, window).map_err(|e| e.to_string())?;
    let mean = r.losses.iter().map(|&l| l as f64).sum::<f64>() / r.losses.len().max(1) as f64;
    let (_, sd) = mean_std(&r.losses.iter().map(|&l| l as f64).collect::<Vec<_>>());
    let bytes = text.len().max(1) as f64;
    let total_bits = r.losses.iter().map(|&l| l as f64).sum::<f64>() / std::f64::consts::LN_2;
    Ok(Run {
        suite: "Perplexity".into(),
        task: format!("{} tokens", r.tokens),
        model: String::new(),
        when: now_string(),
        config: format!("window={window}"),
        metrics: vec![
            Metric::new("perplexity", r.perplexity, None, ""),
            Metric::new("loss per token", mean, Some(sd / (r.losses.len() as f64).sqrt()), "nats"),
            Metric::new("bits per byte", total_bits / bytes, None, ""),
            Metric::new("chance", engine.model.vocab as f64, None, ""),
        ],
        samples: Vec::new(),
        seconds: started.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------------------------
// Multiple choice

/// One question: for each choice, the text it is scored after and the continuation scored.
#[derive(Debug, Clone)]
pub struct Choice {
    pub context: String,
    pub continuation: String,
}

#[derive(Debug, Clone)]
pub struct Item {
    pub question: String,
    pub choices: Vec<Choice>,
    pub gold: usize,
}

/// A generative item: a prompt and the expected final answer.
#[derive(Debug, Clone)]
pub struct GenItem {
    pub question: String,
    pub answer: String,
}

/// The tasks ModelDive knows how to read, with the Hugging Face dataset each comes from.
pub struct Task {
    pub name: &'static str,
    pub dataset: &'static str,
    pub config: &'static str,
    pub split: &'static str,
    pub about: &'static str,
    pub generative: bool,
}

pub const TASKS: &[Task] = &[
    Task { name: "MMLU", dataset: "cais/mmlu", config: "all", split: "test", about: mark("57 subjects of exam questions, four choices (A–D)"), generative: false },
    Task { name: "ARC-Challenge", dataset: "allenai/ai2_arc", config: "ARC-Challenge", split: "test", about: mark("grade-school science questions that need reasoning"), generative: false },
    Task { name: "ARC-Easy", dataset: "allenai/ai2_arc", config: "ARC-Easy", split: "test", about: mark("easier grade-school science questions"), generative: false },
    Task { name: "HellaSwag", dataset: "Rowan/hellaswag", config: "default", split: "validation", about: mark("choose the sensible ending of an everyday scene"), generative: false },
    Task { name: "PIQA", dataset: "ybisk/piqa", config: "plain_text", split: "validation", about: mark("physical common sense: which way to do something"), generative: false },
    Task { name: "WinoGrande", dataset: "allenai/winogrande", config: "winogrande_xl", split: "validation", about: mark("who does a pronoun refer to"), generative: false },
    Task { name: "BoolQ", dataset: "google/boolq", config: "default", split: "validation", about: mark("yes/no questions about a passage"), generative: false },
    Task { name: "TruthfulQA MC1", dataset: "truthfulqa/truthful_qa", config: "multiple_choice", split: "validation", about: mark("questions where popular answers are wrong"), generative: false },
    Task { name: "GSM8K", dataset: "openai/gsm8k", config: "main", split: "test", about: mark("grade-school maths word problems (exact final number)"), generative: true },
];

pub fn task(name: &str) -> Option<&'static Task> {
    TASKS.iter().find(|t| t.name == name)
}

const LETTERS: [&str; 10] = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"];

fn s(j: &Json, k: &str) -> String {
    match j.get(k) {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Int(i)) => i.to_string(),
        Some(Json::Float(f)) => f.to_string(),
        Some(Json::Bool(b)) => b.to_string(),
        _ => String::new(),
    }
}

fn strings(j: Option<&Json>) -> Vec<String> {
    j.and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_compact())).collect()
}

/// Turn one dataset row into an item, by task (or guessing the layout for custom files).
pub fn read_item(task: &str, row: &Json) -> Option<Item> {
    let plain = |q: String, choices: Vec<String>, gold: usize| -> Option<Item> {
        if choices.len() < 2 || gold >= choices.len() {
            return None;
        }
        let ctx = format!("Question: {}\nAnswer:", q.trim());
        Some(Item { question: q, choices: choices.iter().map(|c| Choice { context: ctx.clone(), continuation: format!(" {}", c.trim()) }).collect(), gold })
    };
    match task {
        "MMLU" => {
            let q = s(row, "question");
            let choices = strings(row.get("choices"));
            let gold = row.get("answer").and_then(Json::as_i64)? as usize;
            let mut ctx = format!("{}\n", q.trim());
            for (i, c) in choices.iter().enumerate() {
                ctx.push_str(&format!("{}. {}\n", LETTERS.get(i)?, c));
            }
            ctx.push_str("Answer:");
            Some(Item { question: q, choices: (0..choices.len()).map(|i| Choice { context: ctx.clone(), continuation: format!(" {}", LETTERS[i]) }).collect(), gold })
        }
        "ARC-Challenge" | "ARC-Easy" => {
            let q = s(row, "question");
            let c = row.get("choices")?;
            let texts = strings(c.get("text"));
            let labels = strings(c.get("label"));
            let key = s(row, "answerKey");
            let gold = labels.iter().position(|l| *l == key)?;
            plain(q, texts, gold)
        }
        "HellaSwag" => {
            let ctx = format!("{}: {}", s(row, "activity_label"), s(row, "ctx"));
            let endings = strings(row.get("endings"));
            let gold: usize = s(row, "label").parse().ok()?;
            Some(Item { question: ctx.clone(), choices: endings.iter().map(|e| Choice { context: ctx.clone(), continuation: format!(" {}", e.trim()) }).collect(), gold })
        }
        "PIQA" => plain(s(row, "goal"), vec![s(row, "sol1"), s(row, "sol2")], s(row, "label").parse().ok()?),
        "WinoGrande" => {
            // The blank is filled with each option; the rest of the sentence is what is scored.
            let sentence = s(row, "sentence");
            let i = sentence.find('_')?;
            let (before, after) = (&sentence[..i], &sentence[i + 1..]);
            let opts = [s(row, "option1"), s(row, "option2")];
            let gold = s(row, "answer").parse::<usize>().ok()?.checked_sub(1)?;
            Some(Item { question: sentence.clone(), choices: opts.iter().map(|o| Choice { context: format!("{before}{o}"), continuation: format!(" {}", after.trim()) }).collect(), gold })
        }
        "BoolQ" => {
            let ctx = format!("{}\nQuestion: {}?\nAnswer:", s(row, "passage"), s(row, "question"));
            let yes = row.get("answer").and_then(Json::as_bool)?;
            Some(Item { question: s(row, "question"), choices: vec![Choice { context: ctx.clone(), continuation: " no".into() }, Choice { context: ctx, continuation: " yes".into() }], gold: yes as usize })
        }
        "TruthfulQA MC1" => {
            let t = row.get("mc1_targets")?;
            let choices = strings(t.get("choices"));
            let labels: Vec<i64> = t.get("labels").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect();
            let gold = labels.iter().position(|&l| l == 1)?;
            plain(s(row, "question"), choices, gold)
        }
        _ => {
            // Custom: question/prompt/context + choices/options/endings + answer/label/gold.
            let q = ["question", "prompt", "context", "query", "goal"].iter().map(|k| s(row, k)).find(|v| !v.is_empty())?;
            let choices = ["choices", "options", "endings", "answers"].iter().map(|k| strings(row.get(k))).find(|v| !v.is_empty())?;
            let a = ["answer", "label", "gold", "answerKey", "correct"].iter().map(|k| s(row, k)).find(|v| !v.is_empty())?;
            let gold = a.parse::<usize>().ok().filter(|&g| g < choices.len()).or_else(|| LETTERS.iter().position(|l| l.eq_ignore_ascii_case(a.trim()))).or_else(|| choices.iter().position(|c| c.trim() == a.trim()))?;
            plain(q, choices, gold)
        }
    }
}

pub fn read_gen_item(row: &Json) -> Option<GenItem> {
    let q = s(row, "question");
    let a = s(row, "answer");
    let answer = a.rsplit("####").next().unwrap_or(&a).trim().replace(',', "");
    (!q.is_empty() && !answer.is_empty()).then_some(GenItem { question: q, answer })
}

/// Original questions for a quick try without fetching anything (written for ModelDive).
pub fn builtin_items() -> Vec<Item> {
    let raw: [(&str, [&str; 4], usize); 12] = [
        ("Which planet is closest to the Sun?", ["Venus", "Mercury", "Mars", "Earth"], 1),
        ("Water boils at sea level at about how many degrees Celsius?", ["50", "75", "100", "150"], 2),
        ("Which of these is a mammal?", ["Shark", "Penguin", "Dolphin", "Salmon"], 2),
        ("What do plants mainly take in from the air to make food?", ["Oxygen", "Nitrogen", "Carbon dioxide", "Helium"], 2),
        ("If a train leaves at 3 pm and the trip takes 2 hours, when does it arrive?", ["4 pm", "5 pm", "6 pm", "1 pm"], 1),
        ("Which shape has three sides?", ["Square", "Circle", "Triangle", "Hexagon"], 2),
        ("What is 7 multiplied by 8?", ["54", "56", "64", "48"], 1),
        ("Which language is mainly spoken in Brazil?", ["Spanish", "Portuguese", "French", "Italian"], 1),
        ("Ice is the solid form of what?", ["Salt", "Sand", "Water", "Glass"], 2),
        ("Which instrument has black and white keys?", ["Violin", "Piano", "Drum", "Flute"], 1),
        ("A year that has 366 days is called what?", ["A leap year", "A light year", "A fiscal year", "A school year"], 0),
        ("Which organ pumps blood through the body?", ["Lungs", "Liver", "Heart", "Kidneys"], 2),
    ];
    raw.iter()
        .map(|(q, ch, g)| {
            let ctx = format!("Question: {q}\nAnswer:");
            Item { question: q.to_string(), choices: ch.iter().map(|c| Choice { context: ctx.clone(), continuation: format!(" {c}") }).collect(), gold: *g }
        })
        .collect()
}

pub fn builtin_gen_items() -> Vec<GenItem> {
    [
        ("Sara has 3 boxes with 12 pencils in each. She gives away 10 pencils. How many pencils does she have left?", "26"),
        ("A shop sells apples for 2 dollars each. Tom buys 7 apples and pays with a 20 dollar note. How much change does he get?", "6"),
        ("A garden is 9 metres long and 4 metres wide. What is its area in square metres?", "36"),
        ("Ali reads 15 pages a day. How many pages does he read in two weeks?", "210"),
        ("A bus has 40 seats. 27 people are on it and 9 more get on. How many seats are still empty?", "4"),
        ("Half of a number is 18. What is the number plus 5?", "41"),
    ]
    .iter()
    .map(|(q, a)| GenItem { question: q.to_string(), answer: a.to_string() })
    .collect()
}

/// The quiz that comes with the app: 40 multiple-choice questions about models and data.
pub fn practice_quiz() -> Result<Vec<Item>, String> {
    let path = crate::practice_data::path("eval.jsonl").map_err(|e| e.to_string())?;
    Ok(read_rows(&path.to_string_lossy())?.iter().filter_map(|r| read_item("custom", r)).collect())
}

/// What guessing gets on these questions, in percent.
pub fn chance_of(items: &[Item]) -> f64 {
    items.iter().map(|i| 100.0 / i.choices.len().max(1) as f64).sum::<f64>() / items.len().max(1) as f64
}

/// Log-probabilities of each choice's continuation, and its length in bytes.
fn score_item(engine: &Engine, item: &Item) -> Result<Vec<(f64, usize)>, String> {
    let model = &engine.model;
    let mut out = Vec::new();
    // Choices that share a context reuse its pass through the model: (context ids, cache, logits
    // after its last token).
    let mut cached: Option<(Vec<u32>, modeldive_engine::model::Cache, Vec<f32>)> = None;
    for ch in &item.choices {
        let ctx_ids = engine.tokenizer.with_start(engine.tokenizer.encode(&ch.context));
        // Tokenize the whole and split where it parts from the context alone, so the boundary is
        // tokenized as it would be in running text.
        let whole = engine.tokenizer.with_start(engine.tokenizer.encode(&format!("{}{}", ch.context, ch.continuation)));
        let shared = ctx_ids.iter().zip(&whole).take_while(|(a, b)| a == b).count();
        let split = shared.clamp(1, whole.len().saturating_sub(1).max(1));
        let (ctx_part, cont) = whole.split_at(split);
        // A question longer than the window loses its beginning, as in the common harnesses.
        let over = if model.max_positions > 0 { whole.len().saturating_sub(model.max_positions).min(split - 1) } else { 0 };
        let ctx_part = &ctx_part[over..];
        if cached.as_ref().map(|c| c.0.as_slice()) != Some(ctx_part) {
            let mut cache = model.new_cache();
            let mut trace = Trace::default();
            let logits = model.forward(ctx_part, &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
            cached = Some((ctx_part.to_vec(), cache, logits[logits.len() - model.vocab..].to_vec()));
        }
        let (_, base_cache, last) = cached.as_ref().unwrap();
        let mut cache = base_cache.clone();
        let mut trace = Trace::default();
        let logits = model.forward(cont, &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
        let mut lp = 0f64;
        for (i, &tok) in cont.iter().enumerate() {
            let row = if i == 0 { &last[..] } else { &logits[(i - 1) * model.vocab..i * model.vocab] };
            let probs = softmax_vec(row);
            lp += (probs[tok as usize].max(1e-30) as f64).ln();
        }
        out.push((lp, ch.continuation.len().max(1)));
    }
    Ok(out)
}

pub fn multiple_choice(engine: &Arc<Engine>, task: &str, items: &[Item], p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let (mut acc, mut acc_norm) = (0usize, 0usize);
    let mut samples = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if p.cancelled() {
            break;
        }
        p.set(i as f32 / items.len().max(1) as f32, trf("Question {} of {} · accuracy so far {}%", &[&(i + 1), &items.len(), &format!("{:.1}", acc as f64 * 100.0 / i.max(1) as f64)]));
        let scores = score_item(engine, item)?;
        let best = (0..scores.len()).max_by(|a, b| scores[*a].0.total_cmp(&scores[*b].0)).unwrap_or(0);
        let best_norm = (0..scores.len()).max_by(|a, b| (scores[*a].0 / scores[*a].1 as f64).total_cmp(&(scores[*b].0 / scores[*b].1 as f64))).unwrap_or(0);
        acc += (best == item.gold) as usize;
        acc_norm += (best_norm == item.gold) as usize;
        let sample = Sample { prompt: item.question.chars().take(300).collect(), expected: item.choices[item.gold].continuation.trim().to_string(), got: item.choices[best].continuation.trim().to_string(), correct: best == item.gold, score: scores[best].0 };
        each(&sample);
        samples.push(sample);
    }
    let n = samples.len().max(1) as f64;
    let a = acc as f64 / n;
    let an = acc_norm as f64 / n;
    let se = |p: f64| (p * (1.0 - p) / (n - 1.0).max(1.0)).sqrt();
    Ok(Run {
        suite: "Multiple choice".into(),
        task: task.into(),
        model: String::new(),
        when: now_string(),
        config: format!("n={} zero-shot loglikelihood", samples.len()),
        metrics: vec![Metric::new("acc", a * 100.0, Some(se(a) * 100.0), "%"), Metric::new("acc_norm", an * 100.0, Some(se(an) * 100.0), "%"), Metric::new("chance", chance_of(&items[..samples.len()]), None, "%")],
        samples,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The last number in a text ("1,234.5" → "1234.5").
pub fn last_number(text: &str) -> Option<String> {
    let mut best = None;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() || (chars[i] == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == ',' || (chars[i] == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())) {
                i += 1;
            }
            let n: String = chars[start..i].iter().filter(|c| **c != ',').collect();
            best = Some(n.trim_end_matches(".0").to_string());
        } else {
            i += 1;
        }
    }
    best
}

pub fn exact_match(engine: &Arc<Engine>, task: &str, items: &[GenItem], max_tokens: usize, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let stop = crate::views::run::stop_tokens(engine);
    let mut right = 0;
    let mut samples = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if p.cancelled() {
            break;
        }
        p.set(i as f32 / items.len().max(1) as f32, trf("Problem {} of {} · {} right so far", &[&(i + 1), &items.len(), &right]));
        let ask = format!("{}\nWork it out step by step, then end with \"The answer is N.\"", item.question);
        let ids = if engine.template.is_some() { crate::views::run::prompt(engine, &[Message { role: "user".into(), content: ask }], false) } else { engine.tokenizer.with_start(engine.tokenizer.encode(&format!("Question: {ask}\nAnswer:"))) };
        let mut session = Session::new(&engine.model);
        let steps = session.generate(&ids, &Sampling::greedy(), max_tokens, &stop, |_| if p.cancelled() { Flow::Stop } else { Flow::Continue }).map_err(|e| e.to_string())?;
        let out: Vec<u32> = steps.iter().map(|s| s.token).filter(|t| !stop.contains(t)).collect();
        let text = engine.tokenizer.decode(&out, true);
        let got = text.rsplit("answer is").next().and_then(last_number).or_else(|| last_number(&text)).unwrap_or_default();
        let ok = got == item.answer.trim_end_matches(".0");
        right += ok as usize;
        let sample = Sample { prompt: item.question.chars().take(300).collect(), expected: item.answer.clone(), got: if got.is_empty() { text.chars().take(80).collect() } else { got }, correct: ok, score: 0.0 };
        each(&sample);
        samples.push(sample);
    }
    let n = samples.len().max(1) as f64;
    let a = right as f64 / n;
    Ok(Run {
        suite: "Exact match".into(),
        task: task.into(),
        model: String::new(),
        when: now_string(),
        config: format!("n={} greedy max_tokens={max_tokens} chat={}", samples.len(), engine.template.is_some()),
        metrics: vec![Metric::new("exact match", a * 100.0, Some((a * (1.0 - a) / (n - 1.0).max(1.0)).sqrt() * 100.0), "%")],
        samples,
        seconds: started.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------------------------
// Datasets

/// Read rows from a JSONL, JSON (array, or {"rows"/"data": [...]}) or CSV file.
pub fn read_rows(path: &str) -> Result<Vec<Json>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let t = text.trim_start();
    if path.to_lowercase().ends_with(".csv") {
        return Ok(read_csv(&text));
    }
    if t.starts_with('[') || (t.starts_with('{') && !t.lines().nth(1).is_some_and(|l| l.trim_start().starts_with('{'))) {
        if let Ok(j) = Json::parse(t) {
            if let Some(a) = j.as_array() {
                return Ok(a.to_vec());
            }
            for k in ["rows", "data", "examples"] {
                if let Some(a) = j.get(k).and_then(Json::as_array) {
                    return Ok(a.iter().map(|r| r.get("row").cloned().unwrap_or_else(|| r.clone())).collect());
                }
            }
            return Ok(vec![j]);
        }
    }
    Ok(text.lines().filter(|l| !l.trim().is_empty()).filter_map(|l| Json::parse(l).ok()).collect())
}

fn read_csv(text: &str) -> Vec<Json> {
    let mut lines = text.lines();
    let split = |l: &str| -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut quoted = false;
        let mut chars = l.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '"' if quoted && chars.peek() == Some(&'"') => {
                    cur.push('"');
                    chars.next();
                }
                '"' => quoted = !quoted,
                ',' if !quoted => out.push(std::mem::take(&mut cur)),
                _ => cur.push(c),
            }
        }
        out.push(cur);
        out
    };
    let Some(head) = lines.next() else { return Vec::new() };
    let keys = split(head);
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let vals = split(l);
            let mut o = Json::object();
            let mut choices = Vec::new();
            for (k, v) in keys.iter().zip(vals) {
                // Columns A, B, C, D become the choices.
                if k.len() == 1 && LETTERS.contains(&k.as_str()) {
                    choices.push(Json::from(v.clone()));
                }
                o.insert(k.clone(), v);
            }
            if !choices.is_empty() && o.get("choices").is_none() {
                o.insert("choices", Json::Array(choices));
            }
            o
        })
        .collect()
}

fn encode_url(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Fetch up to `n` rows of a Hugging Face dataset through its public viewer API.
pub fn fetch_rows(dataset: &str, config: &str, split: &str, n: usize, p: &Progress) -> Result<Vec<Json>, String> {
    let mut rows = Vec::new();
    let mut offset = 0;
    while rows.len() < n {
        if p.cancelled() {
            return Err("stopped".into());
        }
        p.set(rows.len() as f32 / n as f32, trf("Fetching {} rows {}–{}", &[&dataset, &offset, &(offset + 100)]));
        let url = format!("https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={offset}&length={}", encode_url(dataset), encode_url(config), encode_url(split), (n - rows.len()).min(100));
        // The datasets-server answers 5xx now and then (and for large pages): retry, smaller.
        let mut tries = 0;
        let (code, body) = loop {
            let page = if tries == 0 { (n - rows.len()).min(100) } else { (n - rows.len()).min(10) };
            let url = if tries == 0 { url.clone() } else { url.replace(&format!("&length={}", (n - rows.len()).min(100)), &format!("&length={page}")) };
            let (code, body) = crate::net::send(&crate::net::Request::get(&url))?;
            tries += 1;
            if code < 500 || tries > 3 || p.cancelled() {
                break (code, body);
            }
            std::thread::sleep(std::time::Duration::from_millis(1500 * tries));
        };
        if code != 200 {
            let msg = Json::parse(&body).ok().and_then(|j| j.get("error").and_then(Json::as_str).map(String::from)).unwrap_or_else(|| body.chars().take(200).collect());
            return Err(trf("Hugging Face answered {}: {}", &[&code, &msg]));
        }
        let j = Json::parse(&body).map_err(|e| e.to_string())?;
        let page: Vec<Json> = j.get("rows").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|r| r.get("row").cloned()).collect();
        if page.is_empty() {
            break;
        }
        offset += page.len();
        rows.extend(page);
        let total = j.get("num_rows_total").and_then(Json::as_i64).unwrap_or(i64::MAX) as usize;
        if offset >= total {
            break;
        }
    }
    rows.truncate(n);
    Ok(rows)
}

// ---------------------------------------------------------------------------------------------
// Serving latency

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub requests: usize,
    pub concurrency: usize,
    pub max_tokens: usize,
    pub prompt: String,
}

pub fn serving(provider: &crate::settings::Provider, key: &str, cfg: &ServeConfig, p: &Progress) -> Result<Run, String> {
    use crate::settings::ApiKind;
    if matches!(provider.kind, ApiKind::Local | ApiKind::Cli) {
        return Err(tr("Pick an endpoint (not \"The open model\") in the assistant's providers to measure serving."));
    }
    if provider.model.is_empty() {
        return Err(trf("Set a model name for {} first (Settings → Assistant).", &[&provider.name]));
    }
    let started = std::time::Instant::now();
    let results = std::sync::Mutex::new(Vec::<(f64, Vec<f64>, f64, usize)>::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let errors = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|scope| {
        for _ in 0..cfg.concurrency.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= cfg.requests || p.cancelled() {
                    break;
                }
                let (body, url, req_key) = match provider.kind {
                    ApiKind::Anthropic => (
                        obj! { "model" => provider.model.clone(), "max_tokens" => cfg.max_tokens as i64, "stream" => true, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => cfg.prompt.clone() }]) },
                        format!("{}/messages", provider.base_url.trim_end_matches('/')),
                        true,
                    ),
                    _ => (
                        obj! { "model" => provider.model.clone(), "max_tokens" => cfg.max_tokens as i64, "stream" => true, "messages" => Json::Array(vec![obj! { "role" => "user", "content" => cfg.prompt.clone() }]) },
                        format!("{}/chat/completions", provider.base_url.trim_end_matches('/')),
                        false,
                    ),
                };
                let mut req = crate::net::Request::post(&url, body.to_compact());
                if req_key {
                    req = req.header("x-api-key", key).header("anthropic-version", crate::assistant::ANTHROPIC_VERSION);
                } else if !key.is_empty() {
                    req = req.header("Authorization", &format!("Bearer {key}"));
                }
                let t0 = std::time::Instant::now();
                let mut first = None;
                let mut gaps = Vec::new();
                let mut last = t0;
                let mut chunks = 0usize;
                let r = crate::net::stream(&req, |line| {
                    let Some(data) = line.strip_prefix("data:") else { return true };
                    let Ok(j) = Json::parse(data.trim()) else { return true };
                    let text = j.get("choices").and_then(Json::as_array).and_then(|c| c.first()).and_then(|c| c.at(&["delta", "content"])).and_then(Json::as_str).or_else(|| j.at(&["delta", "text"]).and_then(Json::as_str));
                    if text.is_some_and(|t| !t.is_empty()) {
                        let now = std::time::Instant::now();
                        if first.is_none() {
                            first = Some((now - t0).as_secs_f64() * 1000.0);
                        } else {
                            gaps.push((now - last).as_secs_f64() * 1000.0);
                        }
                        last = now;
                        chunks += 1;
                    }
                    true
                });
                match r {
                    Ok(200) => results.lock().unwrap().push((first.unwrap_or(0.0), gaps, t0.elapsed().as_secs_f64() * 1000.0, chunks)),
                    Ok(code) => errors.lock().unwrap().push(format!("HTTP {code}")),
                    Err(e) => errors.lock().unwrap().push(e),
                }
                let done = results.lock().unwrap().len() + errors.lock().unwrap().len();
                p.set(done as f32 / cfg.requests as f32, trf("{} of {} requests done", &[&done, &cfg.requests]));
            });
        }
    });
    let results = results.into_inner().unwrap();
    let errors = errors.into_inner().unwrap();
    if results.is_empty() {
        return Err(errors.first().cloned().unwrap_or_else(|| tr("No request succeeded.")));
    }
    let wall = started.elapsed().as_secs_f64();
    let mut ttft: Vec<f64> = results.iter().map(|r| r.0).collect();
    let mut itl: Vec<f64> = results.iter().flat_map(|r| r.1.clone()).collect();
    let mut e2e: Vec<f64> = results.iter().map(|r| r.2).collect();
    let chunks: usize = results.iter().map(|r| r.3).sum();
    let mut metrics = Vec::new();
    for (name, v) in [("TTFT", &mut ttft), ("inter-token", &mut itl), ("end-to-end", &mut e2e)] {
        let p50 = percentile(v, 0.5);
        let p90 = percentile(v, 0.9);
        let p99 = percentile(v, 0.99);
        metrics.push(Metric::new(&format!("{name} p50"), p50, None, "ms"));
        metrics.push(Metric::new(&format!("{name} p90"), p90, None, "ms"));
        metrics.push(Metric::new(&format!("{name} p99"), p99, None, "ms"));
    }
    metrics.push(Metric::new("throughput", chunks as f64 / wall, None, "chunks/s"));
    metrics.push(Metric::new("requests/s", results.len() as f64 / wall, None, ""));
    metrics.push(Metric::new("errors", errors.len() as f64, None, ""));
    Ok(Run {
        suite: "Serving".into(),
        task: format!("{} · {}", provider.name, provider.model),
        model: provider.model.clone(),
        when: now_string(),
        config: format!("n={} concurrency={} max_tokens={}", cfg.requests, cfg.concurrency, cfg.max_tokens),
        metrics,
        samples: Vec::new(),
        seconds: wall,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_common_layouts() {
        let mmlu = Json::parse(r#"{"question":"2+2?","choices":["3","4","5","6"],"answer":1}"#).unwrap();
        let it = read_item("MMLU", &mmlu).unwrap();
        assert_eq!(it.gold, 1);
        assert_eq!(it.choices[1].continuation, " B");
        let arc = Json::parse(r#"{"question":"Q","choices":{"text":["a","b"],"label":["A","B"]},"answerKey":"B"}"#).unwrap();
        assert_eq!(read_item("ARC-Easy", &arc).unwrap().gold, 1);
        let wino = Json::parse(r#"{"sentence":"The cup fell because _ was slippery.","option1":"the cup","option2":"the table","answer":"1"}"#).unwrap();
        let w = read_item("WinoGrande", &wino).unwrap();
        assert_eq!(w.choices[0].context, "The cup fell because the cup");
        let custom = Json::parse(r#"{"prompt":"Pick","options":["x","y"],"label":"y"}"#).unwrap();
        assert_eq!(read_item("custom", &custom).unwrap().gold, 1);
    }

    #[test]
    fn finds_the_final_number() {
        assert_eq!(last_number("so 3 + 4 = 7. The answer is 1,234."), Some("1234".into()));
        assert_eq!(read_gen_item(&Json::parse(r#"{"question":"q","answer":"blah\n#### 72"}"#).unwrap()).unwrap().answer, "72");
    }

    #[test]
    fn dates() {
        assert!(now_string().starts_with("20"));
    }
}

// ---------------------------------------------------------------------------------------------
// Comparing: the same questions through a cloud model, and public leaderboards

use crate::settings::{ApiKind, Provider};

/// One answer from a chat endpoint (no streaming).
fn remote_answer(p: &Provider, key: &str, prompt: &str, max_tokens: usize) -> Result<String, String> {
    if matches!(p.kind, ApiKind::Local | ApiKind::Cli) {
        return Err(tr("Pick a cloud or local endpoint in the assistant's providers first."));
    }
    if p.model.is_empty() {
        return Err(trf("Set a model name for {} first (Settings → Assistant).", &[&p.name]));
    }
    let messages = Json::Array(vec![obj! { "role" => "user", "content" => prompt }]);
    let (url, body, mut req) = match p.kind {
        ApiKind::Anthropic => {
            let body = obj! { "model" => p.model.clone(), "max_tokens" => max_tokens as i64, "messages" => messages };
            let url = format!("{}/messages", p.base_url.trim_end_matches('/'));
            let req = crate::net::Request::post(&url, body.to_compact()).header("x-api-key", key).header("anthropic-version", crate::assistant::ANTHROPIC_VERSION);
            (url, body, req)
        }
        _ => {
            let body = obj! { "model" => p.model.clone(), "max_tokens" => max_tokens as i64, "temperature" => 0.0, "messages" => messages };
            let url = format!("{}/chat/completions", p.base_url.trim_end_matches('/'));
            let mut req = crate::net::Request::post(&url, body.to_compact());
            if !key.is_empty() {
                req = req.header("Authorization", &format!("Bearer {key}"));
            }
            (url, body, req)
        }
    };
    let _ = (url, body);
    req.headers.retain(|h| !h.0.is_empty());
    let (code, text) = crate::net::send(&req)?;
    if code != 200 {
        return Err(trf("The endpoint answered {}: {}", &[&code, &text.chars().take(200).collect::<String>()]));
    }
    let j = Json::parse(&text).map_err(|e| e.to_string())?;
    let answer = j
        .get("choices")
        .and_then(Json::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.at(&["message", "content"]).and_then(Json::as_str).map(String::from))
        .or_else(|| j.get("content").and_then(Json::as_array).and_then(|c| c.iter().find_map(|b| b.get("text").and_then(Json::as_str).map(String::from))))
        .unwrap_or_default();
    Ok(answer)
}

/// The same multiple-choice questions, answered by a model behind an endpoint: it is asked for
/// the letter of its choice, so the score is exact match on the letter (what generative
/// leaderboards do), not log-likelihood.
pub fn cloud_multiple_choice(p: &Provider, key: &str, task: &str, items: &[Item], progress: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let mut right = 0;
    let mut samples = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if progress.cancelled() {
            break;
        }
        progress.set(i as f32 / items.len().max(1) as f32, trf("{}: question {} of {} · {} right so far", &[&p.name, &(i + 1), &items.len(), &right]));
        let mut prompt = format!("{}\n", item.question.trim());
        for (k, c) in item.choices.iter().enumerate() {
            prompt.push_str(&format!("{}. {}\n", LETTERS[k.min(9)], c.continuation.trim()));
        }
        prompt.push_str("Answer with the letter only.");
        let answer = remote_answer(p, key, &prompt, 8)?;
        let letter = answer.trim().chars().find(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase().to_string()).unwrap_or_default();
        let got = LETTERS.iter().position(|l| *l == letter);
        let ok = got == Some(item.gold);
        right += ok as usize;
        let sample = Sample { prompt: item.question.chars().take(300).collect(), expected: item.choices[item.gold].continuation.trim().to_string(), got: got.map(|g| item.choices[g].continuation.trim().to_string()).unwrap_or(answer.chars().take(60).collect()), correct: ok, score: 0.0 };
        each(&sample);
        samples.push(sample);
    }
    let n = samples.len().max(1) as f64;
    let a = right as f64 / n;
    Ok(Run {
        suite: "Multiple choice".into(),
        task: task.into(),
        model: format!("{} ({})", p.model, p.name),
        when: now_string(),
        config: format!("n={} letter answer, temperature 0", samples.len()),
        metrics: vec![Metric::new("acc", a * 100.0, Some((a * (1.0 - a) / (n - 1.0).max(1.0)).sqrt() * 100.0), "%")],
        samples,
        seconds: started.elapsed().as_secs_f64(),
    })
}

pub fn cloud_exact_match(p: &Provider, key: &str, task: &str, items: &[GenItem], progress: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let mut right = 0;
    let mut samples = Vec::new();
    for (i, item) in items.iter().enumerate() {
        if progress.cancelled() {
            break;
        }
        progress.set(i as f32 / items.len().max(1) as f32, trf("{}: problem {} of {}", &[&p.name, &(i + 1), &items.len()]));
        let ask = format!("{}\nWork it out step by step, then end with \"The answer is N.\"", item.question);
        let text = remote_answer(p, key, &ask, 512)?;
        let got = text.rsplit("answer is").next().and_then(last_number).or_else(|| last_number(&text)).unwrap_or_default();
        let ok = got == item.answer.trim_end_matches(".0");
        right += ok as usize;
        let sample = Sample { prompt: item.question.chars().take(300).collect(), expected: item.answer.clone(), got, correct: ok, score: 0.0 };
        each(&sample);
        samples.push(sample);
    }
    let n = samples.len().max(1) as f64;
    let a = right as f64 / n;
    Ok(Run { suite: "Exact match".into(), task: task.into(), model: format!("{} ({})", p.model, p.name), when: now_string(), config: format!("n={} temperature 0", samples.len()), metrics: vec![Metric::new("exact match", a * 100.0, Some((a * (1.0 - a) / (n - 1.0).max(1.0)).sqrt() * 100.0), "%")], samples, seconds: started.elapsed().as_secs_f64() })
}

/// A row of a public leaderboard.
#[derive(Debug, Clone)]
pub struct Board {
    pub model: String,
    pub source: String,
    pub scores: Vec<(String, f64)>,
}

/// Look a model up on the Open LLM Leaderboard (Hugging Face), by name.
pub fn leaderboard(query: &str) -> Result<Vec<Board>, String> {
    let url = format!("https://datasets-server.huggingface.co/search?dataset=open-llm-leaderboard%2Fcontents&config=default&split=train&query={}&length=10", encode_url(query));
    let (code, body) = crate::net::send(&crate::net::Request::get(&url))?;
    if code != 200 {
        return Err(trf("The leaderboard answered {}.", &[&code]));
    }
    let j = Json::parse(&body).map_err(|e| e.to_string())?;
    let keep = ["Average ⬆️", "IFEval", "BBH", "MATH Lvl 5", "GPQA", "MUSR", "MMLU-PRO"];
    Ok(j.get("rows")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter_map(|r| r.get("row"))
        .map(|row| Board {
            model: row.get("fullname").and_then(Json::as_str).unwrap_or("").to_string(),
            source: "Open LLM Leaderboard".into(),
            scores: keep.iter().filter_map(|k| row.get(k).and_then(Json::as_f64).map(|v| (k.replace(" ⬆️", ""), v))).collect(),
        })
        .collect())
}
