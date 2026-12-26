//! Bring-your-own eval (ROADMAP E16): run the open model and any loaded model sessions over a
//! user's eval set and keep every example's outcome.
//!
//! Tasks:
//! - `classify`: one fixed label set for every row; each label is scored as the continuation of
//!   the prompt by log-likelihood, the probabilities over labels go to Calibration.
//! - `choice`: multiple choice, each row with its own choices, scored by log-likelihood (accuracy
//!   and length-normalised accuracy as lm-evaluation-harness's `acc` / `acc_norm`).
//! - `match`: greedy generation, then exact match and contains match against the answer(s)
//!   (SQuAD-style normalisation: lower case, no punctuation or articles, single spaces).
//! - `perplexity`: each row's text is scored token by token.
//!
//! Every example keeps its metadata (any other scalar field) for slicing and a 32-number sketch of
//! the model's final hidden state (mean over the prompt, random ±1 projection) for clustering and
//! nearest-example lookup in the failure explorer (E15). Each model's run goes to the results
//! store (kind `eval`) with its rows in `<settings>/evals/<id>.jsonl` and, for classify/choice,
//! a predictions file Calibration reads (`<id>.predictions.jsonl`).

use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_engine::inspect::{Flow, Sampling, Session};
use modeldive_engine::model::{softmax_vec, Controls, Record, Trace};

use crate::jobs::Progress;
use crate::lang::{tr, trf};
use crate::Engine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Classify,
    Choice,
    Match,
    Perplexity,
}

impl Task {
    pub const IDS: [&'static str; 4] = ["classify", "choice", "match", "perplexity"];
    pub fn id(self) -> &'static str {
        Task::IDS[self as usize]
    }
    pub fn from_id(s: &str) -> Option<Task> {
        match s {
            "classify" | "classification" => Some(Task::Classify),
            "choice" | "multiple_choice" | "mc" => Some(Task::Choice),
            "match" | "exact" | "contains" | "generate" => Some(Task::Match),
            "perplexity" | "ppl" => Some(Task::Perplexity),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Example {
    pub prompt: String,
    pub choices: Vec<String>,
    pub gold: Option<usize>,
    pub answers: Vec<String>,
    pub meta: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct EvalSet {
    pub name: String,
    pub path: String,
    pub task: Task,
    /// The label set of a classify task.
    pub labels: Vec<String>,
    pub rows: Vec<Example>,
}

const PROMPT_KEYS: [&str; 7] = ["prompt", "question", "input", "query", "context", "sentence", "text"];
const ANSWER_KEYS: [&str; 7] = ["answer", "label", "gold", "target", "answerKey", "output", "expected"];
const CHOICE_KEYS: [&str; 4] = ["choices", "options", "endings", "candidates"];

fn scalar(j: &Json) -> Option<String> {
    match j {
        Json::Str(s) => Some(s.clone()),
        Json::Int(i) => Some(i.to_string()),
        Json::Float(f) => Some(format!("{f}")),
        Json::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn strings(j: &Json) -> Vec<String> {
    match j {
        Json::Array(a) => a.iter().filter_map(scalar).collect(),
        // ARC / OpenBookQA: {"text": [...], "label": [...]}.
        Json::Object(_) => j.get("text").map(strings).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Read an eval set (JSON lines, JSON or CSV; see the module notes). `task` forces the task,
/// otherwise it is guessed from the fields. `limit` keeps the first rows (0 = all).
pub fn load(path: &str, task: Option<Task>, limit: usize) -> Result<EvalSet, String> {
    let rows = crate::bench::read_rows(path)?;
    if rows.is_empty() {
        return Err(tr("The eval set has no rows."));
    }
    let first = &rows[0];
    let has = |keys: &[&str]| keys.iter().find(|k| first.get(k).is_some()).map(|k| k.to_string());
    let choice_key = has(&CHOICE_KEYS);
    let answer_key = has(&ANSWER_KEYS);
    let prompt_key = has(&PROMPT_KEYS).ok_or_else(|| tr("No prompt field (prompt, question, input or text)."))?;
    let task = task.unwrap_or_else(|| {
        if choice_key.is_some() {
            Task::Choice
        } else if answer_key.is_none() {
            Task::Perplexity
        } else {
            let mut seen: Vec<String> = rows.iter().filter_map(|r| answer_key.as_ref().and_then(|k| r.get(k)).and_then(scalar)).collect();
            let short = seen.iter().all(|s| s.split_whitespace().count() <= 4);
            seen.sort();
            seen.dedup();
            if short && seen.len() >= 2 && seen.len() <= 20.max(rows.len() / 50).min(50) && seen.len() * 2 <= rows.len() {
                Task::Classify
            } else {
                Task::Match
            }
        }
    });
    let mut labels: Vec<String> = Vec::new();
    if task == Task::Classify {
        // Labels: a "labels" field on the first row, else every answer value in order of appearance.
        labels = first.get("labels").map(strings).unwrap_or_default();
        if labels.is_empty() {
            for r in &rows {
                if let Some(a) = answer_key.as_ref().and_then(|k| r.get(k)).and_then(scalar) {
                    if !labels.contains(&a) {
                        labels.push(a);
                    }
                }
            }
        }
    }
    let used: Vec<&str> = [Some(prompt_key.as_str()), choice_key.as_deref(), answer_key.as_deref(), Some("answers"), Some("labels"), Some("id")].into_iter().flatten().collect();
    let mut out = Vec::new();
    for (n, r) in rows.iter().enumerate() {
        if limit > 0 && out.len() >= limit {
            break;
        }
        let prompt = r.get(&prompt_key).and_then(scalar).unwrap_or_default();
        let mut ex = Example { prompt, ..Default::default() };
        let answer = answer_key.as_ref().and_then(|k| r.get(k));
        match task {
            Task::Choice => {
                let ch = choice_key.as_ref().and_then(|k| r.get(k)).cloned().unwrap_or(Json::Null);
                ex.choices = strings(&ch);
                let letters = ch.get("label").map(strings).unwrap_or_default();
                ex.gold = answer.and_then(|a| match a {
                    Json::Int(i) => Some(*i as usize),
                    Json::Float(f) => Some(*f as usize),
                    Json::Str(s) => letters
                        .iter()
                        .position(|l| l == s)
                        .or_else(|| ex.choices.iter().position(|c| c.trim() == s.trim()))
                        .or_else(|| s.trim().parse::<usize>().ok())
                        .or_else(|| (s.len() == 1 && s.as_bytes()[0].is_ascii_uppercase()).then(|| (s.as_bytes()[0] - b'A') as usize)),
                    _ => None,
                });
                if ex.choices.len() < 2 || ex.gold.is_none_or(|g| g >= ex.choices.len()) {
                    return Err(trf("Row {}: needs two or more choices and an answer among them.", &[&(n + 1)]));
                }
            }
            Task::Classify => {
                ex.choices = labels.clone();
                let a = answer.and_then(scalar).unwrap_or_default();
                ex.gold = labels.iter().position(|l| *l == a);
                if ex.gold.is_none() {
                    return Err(trf("Row {}: the answer \"{}\" is not one of the labels.", &[&(n + 1), &a]));
                }
            }
            Task::Match => {
                ex.answers = r.get("answers").map(strings).filter(|a| !a.is_empty()).unwrap_or_else(|| answer.and_then(scalar).into_iter().collect());
                if ex.answers.is_empty() {
                    return Err(trf("Row {}: no answer to match.", &[&(n + 1)]));
                }
            }
            Task::Perplexity => {}
        }
        if let Json::Object(fields) = r {
            for (k, v) in fields {
                if used.contains(&k.as_str()) {
                    continue;
                }
                if let Some(s) = scalar(v).filter(|s| s.chars().count() <= 60) {
                    ex.meta.push((k.clone(), s));
                }
            }
        }
        out.push(ex);
    }
    let name = std::path::Path::new(path).file_name().and_then(|f| f.to_str()).unwrap_or(path).to_string();
    Ok(EvalSet { name, path: path.to_string(), task, labels, rows: out })
}

/// SQuAD's answer normalisation: lower case, no punctuation, no articles, single spaces.
pub fn normalise(s: &str) -> String {
    let lower: String = s.to_lowercase().chars().map(|c| if c.is_alphanumeric() || c.is_whitespace() { c } else { ' ' }).collect();
    lower.split_whitespace().filter(|w| !matches!(*w, "a" | "an" | "the")).collect::<Vec<_>>().join(" ")
}

pub const SKETCH: usize = 32;

/// The final hidden state averaged over the prompt, projected to `SKETCH` numbers by a fixed
/// random ±1 matrix (Johnson–Lindenstrauss), so cosine similarities are kept roughly.
fn sketch(states: &[f32], d: usize) -> Vec<f32> {
    let t = states.len() / d.max(1);
    if t == 0 {
        return vec![0.0; SKETCH];
    }
    let mut mean = vec![0f32; d];
    for row in states.chunks(d) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v / t as f32;
        }
    }
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = [0f32; SKETCH];
    for &m in &mean {
        for o in out.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *o += if s & 1 == 0 { m } else { -m };
        }
    }
    let n = out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    out.iter().map(|v| ((v / n) * 1e4).round() / 1e4).collect()
}

/// Run the model over `ids` keeping the final layer's states: (logits, cache, sketch).
fn pass(engine: &Engine, ids: &[u32]) -> Result<(Vec<f32>, modeldive_engine::model::Cache, Vec<f32>), String> {
    let model = &engine.model;
    let mut cache = model.new_cache();
    let mut trace = Trace::default();
    let logits = model.forward(ids, &mut cache, &Controls::default(), Record { states: true, ..Default::default() }, &mut trace).map_err(|e| e.to_string())?;
    let sk = trace.states.last().map(|s| sketch(s, model.hidden)).unwrap_or_else(|| vec![0.0; SKETCH]);
    Ok((logits, cache, sk))
}

/// Log-likelihood of each continuation after `context`, its token count, and the context sketch.
/// The whole text is tokenized and split where it parts from the context (as lm-eval-harness).
pub fn score_choices(engine: &Engine, context: &str, conts: &[String]) -> Result<(Vec<f64>, Vec<usize>, Vec<f32>), String> {
    let model = &engine.model;
    let ctx_ids = engine.tokenizer.with_start(engine.tokenizer.encode(context));
    let mut cached: Option<(Vec<u32>, modeldive_engine::model::Cache, Vec<f32>)> = None;
    let mut sk = Vec::new();
    let (mut lps, mut ns) = (Vec::new(), Vec::new());
    for c in conts {
        let whole = engine.tokenizer.with_start(engine.tokenizer.encode(&format!("{context}{c}")));
        let shared = ctx_ids.iter().zip(&whole).take_while(|(a, b)| a == b).count();
        let split = shared.clamp(1, whole.len().saturating_sub(1).max(1));
        let (ctx_part, cont) = whole.split_at(split);
        if cached.as_ref().map(|c| c.0.as_slice()) != Some(ctx_part) {
            let (logits, cache, s) = pass(engine, ctx_part)?;
            if sk.is_empty() {
                sk = s;
            }
            cached = Some((ctx_part.to_vec(), cache, logits[logits.len() - model.vocab..].to_vec()));
        }
        let Some((_, base, last)) = cached.as_ref() else { continue };
        let mut cache = base.clone();
        let mut trace = Trace::default();
        let logits = model.forward(cont, &mut cache, &Controls::default(), Record::default(), &mut trace).map_err(|e| e.to_string())?;
        let mut lp = 0f64;
        for (i, &tok) in cont.iter().enumerate() {
            let row = if i == 0 { &last[..] } else { &logits[(i - 1) * model.vocab..i * model.vocab] };
            lp += (softmax_vec(row)[tok as usize].max(1e-30) as f64).ln();
        }
        lps.push(lp);
        ns.push(cont.len());
    }
    Ok((lps, ns, sk))
}

/// The text a choice is scored as: the choice after one space, unless the prompt ends in white space.
fn continuation(prompt: &str, choice: &str) -> String {
    if prompt.ends_with(char::is_whitespace) || choice.starts_with(char::is_whitespace) {
        choice.to_string()
    } else {
        format!(" {choice}")
    }
}

fn argmax(v: &[f64]) -> usize {
    (0..v.len()).max_by(|a, b| v[*a].total_cmp(&v[*b])).unwrap_or(0)
}

fn round(v: f64, k: i32) -> f64 {
    let m = 10f64.powi(k);
    (v * m).round() / m
}

/// Score one example; the row as JSON (see the module notes).
pub fn run_example(engine: &Engine, task: Task, i: usize, ex: &Example, max_tokens: usize) -> Result<Json, String> {
    let mut row = obj! { "i" => i, "prompt" => ex.prompt.chars().take(2000).collect::<String>() };
    let meta = Json::Object(ex.meta.iter().map(|(k, v)| (k.clone(), Json::from(v.as_str()))).collect());
    match task {
        Task::Classify | Task::Choice => {
            let conts: Vec<String> = ex.choices.iter().map(|c| continuation(&ex.prompt, c)).collect();
            let (lp, ntok, sk) = score_choices(engine, &ex.prompt, &conts)?;
            let m = lp.iter().cloned().fold(f64::MIN, f64::max);
            let z: f64 = lp.iter().map(|v| (v - m).exp()).sum();
            let probs: Vec<f64> = lp.iter().map(|v| (v - m).exp() / z).collect();
            let pred = argmax(&lp);
            let norm: Vec<f64> = lp.iter().zip(&conts).map(|(l, c)| l / c.len().max(1) as f64).collect();
            let pred_norm = argmax(&norm);
            let gold = ex.gold.unwrap_or(0);
            row.insert("choices", ex.choices.clone());
            row.insert("gold", gold);
            row.insert("pred", pred);
            row.insert("pred_norm", pred_norm);
            row.insert("correct", pred == gold);
            row.insert("correct_norm", pred_norm == gold);
            row.insert("confidence", round(probs[pred], 6));
            row.insert("probs", probs.iter().map(|p| round(*p, 6)).collect::<Vec<_>>());
            row.insert("logprobs", lp.iter().map(|p| round(*p, 6)).collect::<Vec<_>>());
            row.insert("choice_tokens", ntok);
            row.insert("vec", sk);
        }
        Task::Match => {
            let ids = engine.tokenizer.with_start(engine.tokenizer.encode(&ex.prompt));
            let (_, _, sk) = pass(engine, &ids)?;
            let stop = crate::views::run::stop_tokens(engine);
            let mut session = Session::new(&engine.model);
            let mut out: Vec<u32> = Vec::new();
            let mut probs_sum = 0f64;
            session
                .generate(&ids, &Sampling::greedy(), max_tokens, &stop, |step| {
                    if stop.contains(&step.token) {
                        return Flow::Stop;
                    }
                    out.push(step.token);
                    probs_sum += step.probability as f64;
                    // One line answers: stop at the first new line after some text.
                    let text = engine.tokenizer.decode(&out, true);
                    if text.trim_start().contains('\n') {
                        Flow::Stop
                    } else {
                        Flow::Continue
                    }
                })
                .map_err(|e| e.to_string())?;
            let text = engine.tokenizer.decode(&out, true);
            let line = text.trim_start().lines().next().unwrap_or("").trim().to_string();
            let got = normalise(&line);
            let exact = ex.answers.iter().any(|a| normalise(a) == got);
            let all = normalise(&text);
            let contains = ex.answers.iter().any(|a| {
                let a = normalise(a);
                !a.is_empty() && format!(" {all} ").contains(&format!(" {a} "))
            });
            row.insert("answers", ex.answers.clone());
            row.insert("output", line);
            row.insert("correct", exact);
            row.insert("contains", contains);
            row.insert("confidence", round(probs_sum / out.len().max(1) as f64, 6));
            row.insert("vec", sk);
        }
        Task::Perplexity => {
            let mut ids = engine.tokenizer.with_start(engine.tokenizer.encode(&ex.prompt));
            ids.truncate(engine.model.max_positions.clamp(2, 2048));
            if ids.len() < 2 {
                return Err(trf("Row {}: the text is shorter than two tokens.", &[&(i + 1)]));
            }
            let (logits, _, sk) = pass(engine, &ids)?;
            let v = engine.model.vocab;
            let nll: f64 = (0..ids.len() - 1).map(|k| -(softmax_vec(&logits[k * v..(k + 1) * v])[ids[k + 1] as usize].max(1e-30) as f64).ln()).sum();
            let n = ids.len() - 1;
            row.insert("nll", round(nll, 6));
            row.insert("tokens", n);
            row.insert("perplexity", round((nll / n as f64).exp(), 6));
            row.insert("vec", sk);
        }
    }
    row.insert("meta", meta);
    Ok(row)
}

/// Metrics over the rows scored so far.
pub fn summary(task: Task, rows: &[Json]) -> Vec<(String, f64)> {
    let n = rows.len() as f64;
    let share = |k: &str| rows.iter().filter(|r| r.get(k).and_then(Json::as_bool) == Some(true)).count() as f64 / n.max(1.0);
    let se = |p: f64| (p * (1.0 - p) / (n - 1.0).max(1.0)).sqrt();
    let mut m = vec![("examples".to_string(), n)];
    match task {
        Task::Classify | Task::Choice => {
            let a = share("correct");
            m.push(("accuracy".into(), a));
            m.push(("accuracy_se".into(), se(a)));
            m.push(("acc_norm".into(), share("correct_norm")));
            let nll: f64 = rows.iter().map(|r| {
                let g = r.get("gold").and_then(Json::as_i64).unwrap_or(0) as usize;
                -r.get("probs").and_then(Json::as_array).and_then(|p| p.get(g)).and_then(Json::as_f64).unwrap_or(1e-30).max(1e-30).ln()
            }).sum();
            m.push(("nll".into(), nll / n.max(1.0)));
        }
        Task::Match => {
            let a = share("correct");
            m.push(("exact_match".into(), a));
            m.push(("exact_match_se".into(), se(a)));
            m.push(("contains".into(), share("contains")));
        }
        Task::Perplexity => {
            let (nll, toks) = rows.iter().fold((0.0, 0.0), |(a, b), r| (a + r.get("nll").and_then(Json::as_f64).unwrap_or(0.0), b + r.get("tokens").and_then(Json::as_f64).unwrap_or(0.0)));
            m.push(("perplexity".into(), (nll / toks.max(1.0)).exp()));
            m.push(("tokens".into(), toks));
        }
    }
    m
}

/// The headline number of a task (higher is better except perplexity).
pub fn headline(task: Task) -> &'static str {
    match task {
        Task::Classify | Task::Choice => "accuracy",
        Task::Match => "exact_match",
        Task::Perplexity => "perplexity",
    }
}

/// One model taking part in a run.
#[derive(Clone)]
pub struct Contender {
    pub name: String,
    pub path: String,
    pub engine: Arc<Engine>,
}

/// What a run shows while it goes: per model, its rows so far.
#[derive(Debug, Clone, Default)]
pub struct LiveRun {
    pub task: Option<Task>,
    pub total: usize,
    pub models: Vec<(String, Vec<Json>)>,
    /// Which model is running now.
    pub current: usize,
    pub examples_per_second: f64,
}

pub fn evals_dir() -> std::path::PathBuf {
    crate::settings::dir().join("evals")
}

/// Run every contender over the set; each model's rows are written and recorded as they finish.
pub fn run(set: &EvalSet, models: &[Contender], max_tokens: usize, live: &Mutex<LiveRun>, p: &Progress) -> Result<Json, String> {
    if models.is_empty() {
        return Err(tr("No model to run: open a text model or load a session in Models."));
    }
    if let Ok(mut l) = live.lock() {
        *l = LiveRun { task: Some(set.task), total: set.rows.len(), models: models.iter().map(|m| (m.name.clone(), Vec::new())).collect(), current: 0, examples_per_second: 0.0 };
    }
    let total = set.rows.len() * models.len();
    let mut out = Vec::new();
    for (mi, m) in models.iter().enumerate() {
        let started = std::time::Instant::now();
        let mut rows = Vec::new();
        if let Ok(mut l) = live.lock() {
            l.current = mi;
        }
        for (i, ex) in set.rows.iter().enumerate() {
            if p.cancelled() {
                break;
            }
            let row = run_example(&m.engine, set.task, i, ex, max_tokens)?;
            rows.push(row.clone());
            let done = mi * set.rows.len() + i + 1;
            let head = summary(set.task, &rows).into_iter().find(|(k, _)| k == headline(set.task)).map(|(_, v)| v).unwrap_or(0.0);
            let shown = if set.task == Task::Perplexity { format!("{head:.2}") } else { format!("{:.1}%", head * 100.0) };
            p.set(done as f32 / total.max(1) as f32, trf("{}: example {} of {} · {}", &[&m.name, &(i + 1), &set.rows.len(), &shown]));
            if let Ok(mut l) = live.lock() {
                if let Some(slot) = l.models.get_mut(mi) {
                    slot.1.push(row);
                }
                l.examples_per_second = (i + 1) as f64 / started.elapsed().as_secs_f64().max(1e-6);
            }
        }
        if rows.is_empty() {
            break;
        }
        out.push(record(set, m, &rows, started.elapsed().as_secs_f64(), p.cancelled()));
        if p.cancelled() {
            break;
        }
    }
    Ok(obj! { "set" => set.name.clone(), "path" => set.path.clone(), "task" => set.task.id(), "examples" => set.rows.len(), "labels" => set.labels.clone(), "models" => Json::Array(out), "stopped" => p.cancelled() })
}

/// Write one model's rows (and predictions) and add its record to the results store.
pub fn record(set: &EvalSet, m: &Contender, rows: &[Json], seconds: f64, partial: bool) -> Json {
    let mut metrics = summary(set.task, rows);
    metrics.push(("seconds".into(), seconds));
    let title = format!("{} · {} · {} examples", set.name, set.task.id(), rows.len());
    let mut rec = crate::results::Record::new("eval", &m.name, &title, metrics.clone());
    let dir = evals_dir();
    let _ = std::fs::create_dir_all(&dir);
    let rows_file = dir.join(format!("{}.jsonl", rec.id));
    let _ = std::fs::write(&rows_file, rows.iter().map(|r| r.to_compact()).collect::<Vec<_>>().join("\n") + "\n");
    let mut preds_file = String::new();
    if matches!(set.task, Task::Classify | Task::Choice) {
        let k = rows.iter().filter_map(|r| r.get("probs").and_then(Json::as_array).map(|a| a.len())).max().unwrap_or(2);
        let group_key = set.rows.first().and_then(|e| e.meta.first()).map(|(k, _)| k.clone());
        let lines: Vec<String> = rows
            .iter()
            .map(|r| {
                let mut probs: Vec<f64> = r.get("probs").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_default();
                probs.resize(k, 0.0);
                let mut j = obj! { "label" => r.get("gold").and_then(Json::as_i64).unwrap_or(0), "probs" => probs };
                if let Some(g) = group_key.as_ref().and_then(|g| r.get("meta").and_then(|m| m.get(g))).and_then(Json::as_str) {
                    j.insert("group", g);
                }
                j.to_compact()
            })
            .collect();
        let p = dir.join(format!("{}.predictions.jsonl", rec.id));
        if std::fs::write(&p, lines.join("\n") + "\n").is_ok() {
            preds_file = p.display().to_string();
        }
    }
    rec.detail = obj! { "set" => set.name.clone(), "set_path" => set.path.clone(), "task" => set.task.id(), "model_path" => m.path.clone(), "rows_file" => rows_file.display().to_string(), "predictions_file" => preds_file.clone(), "labels" => set.labels.clone(), "partial" => partial };
    crate::results::append(&rec);
    crate::journal::note(crate::journal::EVALUATED, {
        let head = metrics.iter().find(|(k, _)| k == headline(set.task)).map_or(Json::Null, |(_, v)| Json::from(*v));
        let mut all = Json::object();
        metrics.iter().for_each(|(k, v)| {
            all.insert(k.as_str(), *v);
        });
        obj! { "model" => m.path.clone(), "set" => set.path.clone(), "task" => set.task.id(), "rows" => rows.len(), "partial" => partial, "score" => if set.task == Task::Perplexity { Json::Null } else { head }, "metrics" => all }
    });
    let mut mj = Json::object();
    for (k, v) in &metrics {
        mj.insert(k.as_str(), *v);
    }
    obj! { "name" => m.name.clone(), "path" => m.path.clone(), "record" => rec.id.clone(), "metrics" => mj, "rows_file" => rows_file.display().to_string(), "predictions_file" => preds_file, "partial" => partial }
}

/// The rows of a finished run: a results-store record id, or a rows file path.
pub fn load_rows(id_or_path: &str) -> Result<(Json, Vec<Json>), String> {
    let (detail, file) = if std::path::Path::new(id_or_path).is_file() {
        (obj! { "rows_file" => id_or_path }, id_or_path.to_string())
    } else {
        let recs = crate::results::load("eval");
        let r = if id_or_path.is_empty() { recs.last() } else { recs.iter().find(|r| r.id == id_or_path) };
        let r = r.ok_or_else(|| tr("No eval run in the results history yet."))?;
        let mut d = r.detail.clone();
        d.insert("record", r.id.clone());
        d.insert("model", r.model.clone());
        d.insert("when", r.when.clone());
        let f = d.get("rows_file").and_then(Json::as_str).unwrap_or("").to_string();
        (d, f)
    };
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
    Ok((detail, text.lines().filter_map(|l| Json::parse(l).ok()).collect()))
}

/// Load a text model's engine from a path (the CLI; the app uses the open model and sessions).
pub fn open_engine(path: &str) -> Result<Contender, String> {
    let p = std::path::Path::new(path);
    let src = modeldive_engine::gguf::open(p).map_err(|e| e.to_string())?;
    let engine = crate::load_engine(src.as_ref(), &Progress::default())?;
    let name = p.file_name().and_then(|f| f.to_str()).unwrap_or(path).to_string();
    Ok(Contender { name, path: path.to_string(), engine: Arc::new(engine) })
}
