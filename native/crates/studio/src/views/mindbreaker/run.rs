//! Trying the model as it is on the table: the same input goes to the model as it was and to the
//! model as it is now, whatever kind it is, and both answers come back in one form.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::edited::{self, Change, Edits};
use modeldive_core::{obj, Json, Source};
use modeldive_engine::audio_model::AudioModel;
use modeldive_engine::edit::last::{self, Goal, Lesson, Taught, Way};
use modeldive_engine::edit::room::{self, Cut, Harm, Healthy};
use modeldive_engine::edit::table::Table;
use modeldive_engine::graph::Tensor;
use modeldive_engine::kind::ModelKind;
use modeldive_engine::measure::Scale;
use modeldive_engine::model::Controls;
use modeldive_engine::rely::{Measure, Picture, Unit};

use super::super::f3d_concept::{floor, mean_states, Floor};
use super::super::relies_input::{self as input, Ask, Held};
use crate::jobs::Progress;
use crate::lang::{tr, trf};
use crate::opened::{Engine, Opened, Runner};

fn e2s(e: modeldive_core::Error) -> String {
    e.to_string()
}

/// The running model, whatever it does.
#[derive(Clone)]
pub enum Body {
    Text(Arc<Engine>),
    Any(Held),
    Paint(Arc<modeldive_engine::sd_pipe::Pipeline>),
    Speak(Arc<AudioModel>),
}

pub enum Got {
    Loading(f32, String),
    Ready(Body),
    Failed(String),
}

fn got<T>(r: Runner<T>, f: impl FnOnce(Arc<T>) -> Body) -> Got {
    match r {
        Runner::Loading(k, m) => Got::Loading(k, m),
        Runner::Ready(m) => Got::Ready(f(m)),
        Runner::Failed(e) => Got::Failed(e),
    }
}

pub fn body(m: &mut Opened) -> Got {
    match m.kind {
        ModelKind::TextGeneration => {
            if let Some(e) = m.engine() {
                return Got::Ready(Body::Text(e));
            }
            match m.engine_state() {
                crate::EngineState::Loading(k, s) => Got::Loading(k, s),
                crate::EngineState::Failed(e) => Got::Failed(e),
                _ => Got::Failed(m.remote_gate().unwrap_or_else(|| tr("This model cannot run here"))),
            }
        }
        ModelKind::ImageGeneration => got(m.diffusion(&[]), Body::Paint),
        ModelKind::TextToSpeech => got(m.audio(), Body::Speak),
        ModelKind::Unknown => Got::Failed(tr("ModelDive cannot run this kind of model, so changes are made without a try. They can still be saved.")),
        _ => match input::held_of(m) {
            input::Got::Loading(k, s) => Got::Loading(k, s),
            input::Got::Ready(h) => Got::Ready(Body::Any(h)),
            input::Got::Failed(e) => Got::Failed(e),
        },
    }
}

/// What both models are asked.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Question {
    pub text: String,
    /// The second text: descriptions to choose between, what holds the answer, what it is compared with.
    pub other: String,
    /// Which row, digit, node… of the example (as many as the kind counts).
    pub which: Option<usize>,
    /// Words of a text, or steps of a picture.
    pub long: usize,
}

/// An answer in a form that any two models of a kind share.
#[derive(Debug, Clone, Default)]
pub struct Reading {
    pub text: String,
    /// The best answers and how strongly each is given.
    pub says: Vec<(String, f32)>,
    /// All of them, in the model's own order.
    pub every: Vec<(String, f32)>,
    /// Everything it gave, to compare number by number.
    pub numbers: Vec<f32>,
    pub picture: Option<Picture>,
    pub sound: Option<(Vec<f32>, u32)>,
    pub note: String,
    pub which: usize,
    pub choices: usize,
    pub seconds: f64,
    /// Words a second, for models that write.
    pub speed: f64,
    /// Towards the texts with the behaviour (+1) or without it (−1).
    pub leans: f32,
}

impl Reading {
    /// How alike two answers are, 1 = the same.
    pub fn alike(&self, o: &Reading) -> Option<f32> {
        if !self.numbers.is_empty() && self.numbers.len() == o.numbers.len() {
            return Some(modeldive_engine::encoder::cosine(&self.numbers, &o.numbers));
        }
        if self.text.is_empty() && o.text.is_empty() {
            return None;
        }
        let words = |s: &str| s.split_whitespace().map(str::to_lowercase).collect::<Vec<_>>();
        let (a, b) = (words(&self.text), words(&o.text));
        let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        Some(if a == b { 1.0 } else { same as f32 / a.len().max(b.len()).max(1) as f32 })
    }

    /// Whether the answer itself is another one.
    pub fn differs(&self, o: &Reading) -> bool {
        match (self.says.first(), o.says.first()) {
            (Some(a), Some(b)) if self.text.is_empty() => a.0 != b.0,
            _ => self.text != o.text || self.alike(o).is_some_and(|v| v < 0.999),
        }
    }

    pub fn to_json(&self) -> Json {
        obj! {
            "text" => self.text.clone(), "input" => self.note.clone(), "seconds" => self.seconds, "words_per_second" => self.speed,
            "says" => Json::Array(self.says.iter().map(|(n, v)| obj! { "answer" => n.clone(), "strength" => f64::from(*v) }).collect()),
            "leans" => self.leans.is_finite().then(|| f64::from(self.leans)),
            "picture" => self.picture.as_ref().map(|p| Json::from(format!("{}×{}", p.w, p.h))), "sound_seconds" => self.sound.as_ref().map(|s| s.0.len() as f64 / f64::from(s.1))
        }
    }
}

/// How a written answer is read back: by the model as it was, at the layer where the behaviour is.
pub type Reader = Option<(Arc<Engine>, Arc<Scale>, usize)>;

/// A question as the model reads it in a chat, when it has a chat form.
pub fn prompt_ids(e: &Engine, text: &str) -> Vec<u32> {
    if let Some(t) = &e.template {
        let chat = modeldive_engine::train::finetune::Chat { tok: &e.tokenizer, template: Some(t.clone()) };
        if let Ok(s) = chat.render(&[modeldive_engine::template::Message { role: "user".into(), content: text.into() }], true) {
            return chat.ids_chat(&s);
        }
    }
    e.tokenizer.with_start(e.tokenizer.encode(text))
}

fn stops(e: &Engine) -> Vec<u32> {
    let mut s = e.tokenizer.eos.clone();
    s.extend(["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>"].iter().filter_map(|t| e.tokenizer.id(t)));
    s
}

pub fn read(b: &Body, q: &Question, c: &Controls, reader: &Reader, p: &Progress, on: &dyn Fn(&str) -> bool) -> Result<Reading, String> {
    let started = std::time::Instant::now();
    let mut r = match b {
        Body::Text(e) => {
            let ids = prompt_ids(e, &q.text);
            if ids.is_empty() {
                return Err(tr("The prompt is empty."));
            }
            let max = q.long.clamp(8, 256);
            let a = room::answer(&e.model, c, &ids, reader.as_ref().map(|(m, s, l)| (&m.model, s.as_ref(), *l)), max, &stops(e), &mut |t| {
                p.set(t.len() as f32 / max as f32, tr("Writing"));
                !p.cancelled() && on(&e.tokenizer.decode(t, true))
            })
            .map_err(e2s)?;
            let took = started.elapsed().as_secs_f64();
            Reading { text: e.tokenizer.decode(&a.tokens, true).trim().to_string(), speed: a.tokens.len() as f64 / took.max(1e-6), leans: a.leans, note: q.text.clone(), choices: 1, ..Default::default() }
        }
        Body::Any(h) => {
            let ask = Ask { input: q.text.clone(), other: q.other.clone(), which: q.which.unwrap_or(usize::MAX), ..Ask::default() };
            let r = input::prepare(h, &ask, p)?;
            let s = &r.bench.subject;
            let numbers = if s.raw.is_empty() { r.whole.to_vec() } else { s.raw.clone() };
            let (mut says, mut text) = (Vec::new(), String::new());
            let mut every = Vec::new();
            match s.unit {
                Unit::Words => text = r.outputs.iter().skip(1).map(|w| w.trim()).collect::<Vec<_>>().join(" "),
                Unit::Amount if !s.raw.is_empty() => {}
                Unit::Amount => {
                    every = r.outputs.iter().cloned().zip(r.whole.iter().copied()).collect::<Vec<_>>();
                    says = every.iter().take(6).cloned().collect();
                }
                u => {
                    let m = if matches!(u, Unit::Ranks) { Measure::Score } else { Measure::Chance };
                    says = r.outputs.iter().enumerate().map(|(i, n)| (n.clone(), s.value(&r.whole, i, m))).collect();
                    every = says.clone();
                    says.sort_by(|a, b| b.1.total_cmp(&a.1));
                    says.truncate(5);
                }
            }
            Reading { text, says, every, numbers, picture: r.drawn, note: r.note, which: r.which, choices: r.choices, leans: f32::NAN, ..Default::default() }
        }
        Body::Paint(pipe) => {
            let side = pipe.native_size().min(512);
            let steps = q.long.clamp(1, 50);
            let req = modeldive_engine::sd_pipe::Request { prompt: q.text.clone(), steps, width: side, height: side, seed: 7, ..Default::default() };
            let o = pipe.generate(&req, &mut |s| p.set(s.index as f32 / steps as f32, tr("Painting")), &mut |_, _| {}).map_err(e2s)?;
            let px = o.rgb.chunks(3).map(|c| u32::from_le_bytes([c[0], c[1], c[2], 255])).collect();
            Reading { numbers: o.rgb.iter().map(|v| f32::from(*v) - 128.0).collect(), picture: Some(Picture { w: o.width, h: o.height, px }), note: q.text.clone(), choices: 1, leans: f32::NAN, ..Default::default() }
        }
        Body::Speak(m) => match m.as_ref() {
            AudioModel::Vits(v) => {
                let s = v.synthesize(&q.text, &v.deterministic(), |_| {}).map_err(e2s)?;
                Reading { sound: Some((s.waveform, s.sample_rate)), note: q.text.clone(), choices: 1, leans: f32::NAN, ..Default::default() }
            }
            _ => return Err(tr("This voice needs more than a text to speak. Save the changed model and open it in Speak to hear it.")),
        },
    };
    r.seconds = started.elapsed().as_secs_f64();
    Ok(r)
}

/// The behaviour found in a language model.
#[derive(Clone)]
pub struct Found {
    pub floors: Arc<Vec<Floor>>,
    pub best: usize,
    pub scale: Arc<Scale>,
    pub texts: usize,
}

impl std::fmt::Debug for Found {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Found(best {}, {} texts)", self.best, self.texts)
    }
}

pub fn find(e: &Engine, with: &[String], without: &[String], p: &Progress) -> Result<Found, String> {
    if with.len() < 2 || without.len() < 2 {
        return Err(tr("Give at least two texts with the behaviour and two without it, one on each line."));
    }
    let all: Vec<&String> = with.iter().chain(without).collect();
    let mut states = Vec::new();
    for (i, t) in all.iter().enumerate() {
        if p.cancelled() {
            return Err(tr("Cancelled"));
        }
        p.set(i as f32 / all.len() as f32, trf("Reading text {} of {}", &[&(i + 1), &all.len()]));
        states.push(mean_states(e, t)?);
    }
    let floors: Vec<Floor> = (0..states[0].len()).map(|l| floor(&states.iter().map(|s| &s[l][..]).collect::<Vec<_>>(), with.len())).collect();
    let best = (0..floors.len()).max_by(|a, b| floors[*a].fisher.total_cmp(&floors[*b].fisher)).unwrap_or(0);
    let mean = |r: std::ops::Range<usize>| -> Vec<f32> {
        let n = r.len() as f32;
        let mut m = vec![0f32; states[0][best].len()];
        for s in &states[r] {
            m.iter_mut().zip(&s[best]).for_each(|(a, b)| *a += b / n);
        }
        m
    };
    let scale = Scale::between(&mean(0..with.len()), &mean(with.len()..all.len()));
    Ok(Found { floors: Arc::new(floors), best, scale: Arc::new(scale), texts: all.len() })
}

/// What was measured of one of the two models.
#[derive(Debug, Clone, Default)]
pub struct Measured {
    pub values: u64,
    pub zeros: u64,
    /// For language models: how well ordinary text is foreseen.
    pub harm: Option<Harm>,
    /// On the data given, and over how many examples.
    pub score: Option<(f32, usize)>,
    pub seconds: f64,
}

/// How far one piece moved: ‖new − old‖ / ‖old‖ over its weights.
#[derive(Debug, Clone)]
pub struct Moved {
    pub id: u32,
    pub name: String,
    pub by: f32,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub was: Measured,
    pub now: Measured,
    pub moved: Vec<Moved>,
    pub score: Score,
}

/// What a number that judges a model means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Score {
    /// The share of right answers.
    #[default]
    Right,
    /// The mean distance from the right number (less is better).
    Off,
    /// The loss of a language model (less is better).
    Loss,
    /// How close the answers are to the right ones, up to 1.
    Close,
    /// Points in a game.
    Points,
}

fn weigh(s: &dyn Source) -> Result<(u64, u64), String> {
    let (mut n, mut zero) = (0, 0);
    for t in s.tensors().iter().filter(|t| t.readable) {
        n += t.numel();
        s.for_each_chunk(&t.name, &mut |v| zero += v.iter().filter(|x| **x == 0.0).count() as u64).map_err(e2s)?;
    }
    Ok((n, zero))
}

/// Plain text to see what a cut costs elsewhere.
fn plain_texts(e: &Engine) -> Vec<Vec<u32>> {
    let t = modeldive_engine::weights::ops::CALIBRATION;
    let ids = e.tokenizer.encode(&t.chars().take(4000).collect::<String>());
    ids.chunks(96).filter(|c| c.len() > 32).take(5).map(<[u32]>::to_vec).collect()
}

pub struct Pair {
    pub was: Option<Body>,
    pub now: Option<Body>,
    pub edits: Arc<Edits>,
    pub cut: Controls,
    pub table: Table,
    pub data: String,
}

pub fn measure(x: &Pair, p: &Progress) -> Result<Report, String> {
    let mut r = Report::default();
    let plain = edited::with(None, || modeldive_core::open(&x.edits.path)).map_err(e2s)?;
    let changed = edited::with(Some(x.edits.clone()), || modeldive_core::open(&x.edits.path)).map_err(e2s)?;
    p.set(0.1, tr("Weighing both models"));
    (r.was.values, r.was.zeros) = weigh(plain.as_ref())?;
    (r.now.values, r.now.zeros) = weigh(changed.as_ref())?;
    p.set(0.4, tr("Seeing how far each part moved"));
    for piece in x.table.pieces.iter().filter(|q| q.touched()) {
        if piece.off {
            r.moved.push(Moved { id: piece.id, name: piece.name.clone(), by: 1.0 });
            continue;
        }
        let (mut d, mut n) = (0f64, 0f64);
        for name in x.edits.changes.iter().filter(|(_, c)| !c.is_empty()).map(|c| c.0).filter(|n| x.table.locate(n).is_some_and(|l| l.0 == piece.id)) {
            let rest = x.table.locate(name).map(|l| l.1).unwrap_or_default();
            let new = changed.read(name).map_err(e2s)?.data;
            let was = piece.full(&rest);
            let Ok(old) = plain.read(&was) else { continue };
            for (a, b) in new.iter().zip(&old.data) {
                d += f64::from(a - b).powi(2);
                n += f64::from(*b).powi(2);
            }
        }
        r.moved.push(Moved { id: piece.id, name: piece.name.clone(), by: (d / n.max(1e-30)).sqrt() as f32 });
    }
    r.moved.sort_by(|a, b| b.by.total_cmp(&a.by));
    if let (Some(Body::Text(a)), Some(Body::Text(b))) = (&x.was, &x.now) {
        p.set(0.6, tr("Reading ordinary text with both"));
        let texts = if x.data.trim().is_empty() {
            plain_texts(a)
        } else {
            let t = std::fs::read_to_string(x.data.trim()).map_err(|e| format!("{}: {e}", x.data.trim()))?;
            a.tokenizer.encode(&t.chars().take(12_000).collect::<String>()).chunks(128).filter(|c| c.len() > 8).take(8).map(<[u32]>::to_vec).collect()
        };
        if texts.is_empty() {
            return Err(tr("There is no text in this file."));
        }
        let t0 = std::time::Instant::now();
        let h = Healthy::new(&a.model, texts).map_err(e2s)?;
        r.was.seconds = t0.elapsed().as_secs_f64();
        r.was.harm = Some(Harm { perplexity: h.perplexity, kl: 0.0, same: 1.0 });
        let t0 = std::time::Instant::now();
        r.now.harm = Some(h.harm(&b.model, &x.cut).map_err(e2s)?);
        r.now.seconds = t0.elapsed().as_secs_f64();
    } else if !x.data.trim().is_empty() || matches!(&x.was, Some(Body::Any(Held::Policy(_) | Held::Rec(_)))) {
        p.set(0.6, tr("Asking both about your data"));
        for (b, m) in [(&x.was, &mut r.was), (&x.now, &mut r.now)] {
            let Some(b) = b else { continue };
            let t0 = std::time::Instant::now();
            match examples(b, x.data.trim())? {
                Some(d) => {
                    r.score = if matches!(d.lesson.goal, Goal::Number(_)) { Score::Off } else { Score::Right };
                    m.score = Some((d.score(), d.lesson.seen.len()));
                }
                None => {
                    let (v, n, s) = super::tries::score(b, x.data.trim(), p)?;
                    r.score = s;
                    m.score = Some((v, n));
                }
            }
            m.seconds = t0.elapsed().as_secs_f64();
        }
    }
    Ok(r)
}

/// Data as the last layer meets it: what it reads for each example, what it answers and what is right.
pub struct Examples {
    pub lesson: Lesson,
    gave: Vec<Vec<f32>>,
    right: Vec<f32>,
    weight: String,
    bias: Option<String>,
    outputs_first: bool,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Examples {
    fn score(&self) -> f32 {
        let n = self.gave.len().max(1) as f32;
        match &self.lesson.goal {
            Goal::Class(c) => self.gave.iter().zip(c).filter(|(g, c)| modeldive_engine::inspect::argmax(g) as usize == **c).count() as f32 / n,
            Goal::Number(_) => self.gave.iter().zip(&self.right).map(|(g, r)| (g[0] - r).abs()).sum::<f32>() / n,
        }
    }
}

/// The class an answer in the data means: its name, or its number.
fn class_of(labels: &[String], text: &str, outs: usize) -> Option<usize> {
    let t = text.trim();
    labels.iter().position(|l| l.trim().eq_ignore_ascii_case(t)).or_else(|| t.parse::<f32>().ok().filter(|v| *v >= 0.0 && v.fract() == 0.0).map(|v| v as usize).filter(|v| *v < outs))
}

/// Pictures in folders named after what they show.
fn picture_folders(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v = Vec::new();
    for d in std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|d| d.path().is_dir()) {
        let name = d.file_name().to_string_lossy().to_string();
        let mut files: Vec<PathBuf> = std::fs::read_dir(d.path()).into_iter().flatten().flatten().map(|f| f.path()).filter(|f| f.extension().and_then(|e| e.to_str()).is_some_and(|e| ["png", "jpg", "jpeg", "bmp", "webp"].contains(&e.to_ascii_lowercase().as_str()))).collect();
        files.sort();
        v.extend(files.into_iter().take(200).map(|f| (name.clone(), f)));
    }
    v
}

/// Read labelled data with a model: a table whose last column (or one named like an answer) is
/// what should be said, or a folder with one folder of pictures for each answer.
/// None when the answer of this kind does not come from one last layer.
pub fn examples(b: &Body, data: &str) -> Result<Option<Examples>, String> {
    let path = Path::new(data);
    if !path.exists() {
        return Err(trf("There is no file or folder {}", &[&data]));
    }
    match b {
        Body::Any(Held::Net(net)) => {
            let Some(l) = last::find(net).filter(|_| net.inputs.first().is_some_and(|_| !matches!(modeldive_engine::rely_kinds::reads(net), modeldive_engine::graph::input::Wants::Tokens | modeldive_engine::graph::input::Wants::Sequence { .. }))) else { return Ok(None) };
            let w = net.weights.get(&l.weight).ok_or("no last layer")?;
            let port = net.inputs.first().ok_or_else(|| tr("This network has no inputs."))?;
            let mut feeds: Vec<(Vec<(String, Tensor)>, String)> = Vec::new();
            if path.is_dir() {
                for (name, f) in picture_folders(path) {
                    feeds.push((net.feed_file(&f).map_err(e2s)?, name));
                }
            } else {
                let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
                let width: usize = port.concrete(1).iter().skip(1).product();
                for (row, goal) in table(&text, &net.feature_names, width)? {
                    feeds.push((vec![(port.name.clone(), Tensor::new(port.concrete(1), row))], goal));
                }
            }
            if feeds.is_empty() {
                return Err(tr("No examples were found. Give a table with the answer in its last column, or a folder with one folder of pictures for each answer."));
            }
            let (mut seen, mut gave, mut goals) = (Vec::new(), Vec::new(), Vec::new());
            for (f, g) in feeds.into_iter().take(4000) {
                let (s, y, _) = last::look(net, &l, f).map_err(e2s)?;
                if s.is_empty() || y.len() != l.outs {
                    return Ok(None);
                }
                seen.push(s);
                gave.push(y);
                goals.push(g);
            }
            let bias = l.bias.as_ref().and_then(|b| net.weights.get(b)).map(|b| b.data.clone()).unwrap_or_default();
            // One output of a kind of number, or one for each answer.
            let (goal, right) = goal_of(&goals, &net.labels, l.outs)?;
            Ok(Some(Examples { lesson: Lesson { seen, goal }, gave, right, weight: l.weight.clone(), bias: l.bias.clone(), outputs_first: l.outputs_first, w: if l.outputs_first { w.data.clone() } else { last::turn(&w.data, w.shape[0]) }, b: bias }))
        }
        Body::Any(Held::Vit(v)) if v.labels.len() > 1 || !v.labels.is_empty() => {
            let files = picture_folders(path);
            if files.is_empty() {
                return Err(tr("Give a folder with one folder of pictures for each answer."));
            }
            let (mut seen, mut gave, mut goals) = (Vec::new(), Vec::new(), Vec::new());
            for (name, f) in files.into_iter().take(1000) {
                let px = v.prepare(&modeldive_engine::image::open(&f).map_err(e2s)?);
                let o = v.forward(&px.values, px.height, px.width, modeldive_engine::vit::Focus::Class, |_| {}).map_err(e2s)?;
                seen.push(o.features);
                gave.push(o.logits);
                goals.push(name);
            }
            let outs = gave[0].len();
            let (goal, right) = goal_of(&goals, &v.labels, outs)?;
            Ok(Some(head(seen, gave, goal, right, "classifier")))
        }
        Body::Any(Held::Text(e)) if e.task == modeldive_engine::encoder::Task::Classify => {
            let (mut seen, mut gave, mut goals) = (Vec::new(), Vec::new(), Vec::new());
            for x in super::tries::pairs(path)? {
                let pass = e.forward(&x.input, (!x.other.is_empty()).then_some(x.other.as_str()), true).map_err(e2s)?;
                let Some(s) = e.seen_by_last(&pass) else { return Ok(None) };
                seen.push(s);
                gave.push(e.head_output(&pass).map_err(e2s)?);
                goals.push(x.answer);
            }
            let outs = gave[0].len();
            let labels: Vec<String> = (0..outs).map(|i| e.label(i)).collect();
            let (goal, right) = goal_of(&goals, &labels, outs)?;
            Ok(Some(head(seen, gave, goal, right, "classifier")))
        }
        _ => Ok(None),
    }
}

fn head(seen: Vec<Vec<f32>>, gave: Vec<Vec<f32>>, goal: Goal, right: Vec<f32>, name: &str) -> Examples {
    Examples { lesson: Lesson { seen, goal }, gave, right, weight: format!("{name}.weight"), bias: Some(format!("{name}.bias")), outputs_first: true, w: Vec::new(), b: Vec::new() }
}

fn goal_of(goals: &[String], labels: &[String], outs: usize) -> Result<(Goal, Vec<f32>), String> {
    if outs == 1 {
        let v: Vec<f32> = goals.iter().map(|g| g.trim().parse::<f32>().map_err(|_| trf("\"{}\" is not a number, and this model answers with a number.", &[g]))).collect::<Result<_, _>>()?;
        return Ok((Goal::Number(v.clone()), v));
    }
    // Names the model does not know are numbered in the order of the alphabet, when they are as many as its answers.
    let mut names: Vec<String> = goals.iter().map(|g| g.trim().to_string()).collect();
    names.sort();
    names.dedup();
    let stand_in = if goals.iter().all(|g| class_of(labels, g, outs).is_some()) { labels.to_vec() } else if names.len() <= outs { names } else { return Err(trf("The data has {} different answers and the model can give {}.", &[&names.len(), &outs])) };
    let v: Vec<usize> = goals.iter().map(|g| class_of(&stand_in, g, outs).unwrap_or(0)).collect();
    Ok((Goal::Class(v), Vec::new()))
}

/// Rows of a table and the answer each has.
fn table(text: &str, names: &[String], width: usize) -> Result<Vec<(Vec<f32>, String)>, String> {
    use modeldive_core::datasets::csv;
    let sep = csv::sniff(text.as_bytes());
    let mut r = csv::CsvReader::new(text.as_bytes(), sep);
    let head: Vec<String> = r.record().unwrap_or_default().iter().map(|h| h.trim().trim_start_matches('\u{feff}').to_string()).collect();
    let named = !names.is_empty() && names.iter().all(|n| head.contains(n));
    let at: Vec<usize> = if named { names.iter().filter_map(|n| head.iter().position(|h| h == n)).collect() } else { (0..head.len().saturating_sub(1)).collect() };
    if at.len() != width {
        return Err(trf("The model reads {} numbers; {} were given.", &[&width, &at.len()]));
    }
    let answer = (0..head.len()).rev().find(|i| !at.contains(i)).ok_or_else(|| tr("The table has no column with the answers."))?;
    let mut out = Vec::new();
    // Without a heading the first line is a row like the others.
    let first: Vec<String> = if head.iter().enumerate().all(|(i, h)| i == answer || h.parse::<f32>().is_ok()) { head } else { Vec::new() };
    let mut take = |cells: &[String]| {
        let row: Option<Vec<f32>> = at.iter().map(|i| cells.get(*i).and_then(|c| c.trim().parse::<f32>().ok()).filter(|v| v.is_finite())).collect();
        if let (Some(row), Some(goal)) = (row, cells.get(answer).filter(|c| !c.trim().is_empty())) {
            out.push((row, goal.trim().to_string()));
        }
    };
    take(&first);
    while let Some(cells) = r.record() {
        take(&cells.iter().map(ToString::to_string).collect::<Vec<_>>());
    }
    Ok(out)
}

/// What teaching gave: changes of tensors by their name in the changed model, and how it went.
#[derive(Debug, Clone, Default)]
pub struct Lessons {
    pub changes: Vec<(String, Change)>,
    pub before: f32,
    pub after: f32,
    pub taught: usize,
    pub kept_back: usize,
    /// The loss as it was taught, or the best score so far.
    pub loss: Vec<f32>,
    pub score: Score,
}

/// Teach the last layer from a table or from pictures.
pub fn teach_last(kind: ModelKind, b: &Body, edits: &Arc<Edits>, data: &str, steps: usize, p: &Progress) -> Result<Lessons, String> {
    p.set(0.1, tr("Seeing your examples through the model"));
    let own = matches!(b, Body::Any(Held::Policy(_) | Held::Rec(_) | Held::Gnn(_) | Held::Series(_)));
    let Some(mut d) = (if own { None } else { examples(b, data)? }) else {
        return super::tries::teach(kind, b, edits, data, steps, p);
    };
    let src = edited::with(Some(edits.clone()), || modeldive_core::open(&edits.path)).map_err(e2s)?;
    let has = |n: &str| src.info(n).is_ok();
    if d.w.is_empty() && !has(&d.weight) && has("classifier.out_proj.weight") {
        (d.weight, d.bias) = ("classifier.out_proj.weight".into(), Some("classifier.out_proj.bias".into()));
    }
    // A last layer worked out from other numbers cannot be put back into the file.
    if !has(&d.weight) || d.lesson.seen.len() < 10 {
        return super::tries::teach(kind, b, edits, data, steps, p);
    }
    if d.w.is_empty() {
        d.w = src.read(&d.weight).map_err(e2s)?.data;
        d.b = d.bias.as_ref().filter(|b| has(b)).map(|b| src.read(b)).transpose().map_err(e2s)?.map(|v| v.data).unwrap_or_default();
    }
    let steps = steps.clamp(20, 5000);
    let t: Taught = last::teach(&d.lesson, &d.w, &d.b, Way { steps, ..Way::default() }, &mut |i, l| {
        p.set(0.3 + 0.7 * i as f32 / steps as f32, trf("Step {} of {}, loss {}", &[&(i + 1), &steps, &format!("{l:.3}")]));
        !p.cancelled()
    })
    .map_err(e2s)?;
    let outs = d.w.len() / d.lesson.seen[0].len();
    let weight = if d.outputs_first { t.weight } else { last::turn(&t.weight, outs) };
    let mut changes = vec![(d.weight, Change::Add(Arc::new(weight)))];
    if let Some(b) = d.bias.filter(|b| has(b)) {
        changes.push((b, Change::Add(Arc::new(t.bias))));
    }
    Ok(Lessons { changes, before: t.before, after: t.after, taught: t.taught, kept_back: t.kept_back, loss: t.loss, score: if matches!(d.lesson.goal, Goal::Number(_)) { Score::Off } else { Score::Right } })
}

/// Teach a language model from texts or conversations: a LoRA is trained on the model as it is on
/// the table and becomes a change of its weights.
pub fn teach_text(edits: &Arc<Edits>, data: &str, steps: usize, dir: &Path, p: &Progress) -> Result<Lessons, String> {
    use crate::finetune_job::{run_plan, Msg, Plan};
    use modeldive_engine::train::finetune::Event;
    let recipe = obj! { "method" => "lora", "r" => 8, "lora_alpha" => 16, "steps" => steps.clamp(5, 2000), "lr" => 2e-4, "accum" => 1, "seq_len" => 256, "eval_every" => (steps / 4).max(5) };
    let plan = Plan { model: edits.path.clone(), data: data.into(), recipe, out_dir: dir.to_path_buf(), prompts: Vec::new(), resume: None };
    let control = modeldive_engine::train::run::Control::default();
    let seen: std::sync::Mutex<(Vec<f32>, Vec<f32>, usize, usize)> = Default::default();
    let send = |m: Msg| {
        if let Ok(mut s) = seen.lock() {
            match m {
                Msg::Ready { train, val, .. } => (s.2, s.3) = (train, val),
                Msg::Event(Event::Step(e)) => s.0.push(e.loss),
                Msg::Event(Event::Eval { loss, .. }) => s.1.push(loss),
                _ => {}
            }
        }
        !p.cancelled()
    };
    edited::with(Some(edits.clone()), || run_plan(&plan, &control, &send, &|k, m| p.set(k as f32, m.to_string()))).map_err(e2s)?;
    if p.cancelled() {
        return Err(tr("Cancelled"));
    }
    let ad = modeldive_engine::weights::lora::load(&dir.join("adapter")).map_err(e2s)?;
    let scale = (if ad.rslora { ad.alpha / (ad.r as f64).sqrt() } else { ad.alpha / ad.r as f64 }) as f32;
    let src = edited::with(Some(edits.clone()), || modeldive_core::open(&edits.path)).map_err(e2s)?;
    let mut changes = Vec::new();
    for (name, (a, b, r, ..)) in ad.pairs {
        let now = src.tensors().iter().map(|t| t.name.as_str()).find(|n| **n == name || n.ends_with(&format!(".{name}"))).ok_or_else(|| tr("What was learned belongs to weights that this file names in its own way. Use Train for this model."))?;
        changes.push((now.to_string(), Change::Low { a: Arc::new(a), b: Arc::new(b), r, scale }));
    }
    changes.sort_by(|a, b| a.0.cmp(&b.0));
    let (loss, eval, taught, kept_back) = seen.into_inner().map_err(|_| "busy".to_string())?;
    let at = |v: Option<&f32>| v.or(None).copied().unwrap_or(f32::NAN);
    Ok(Lessons { changes, before: at(eval.first().or(loss.first())), after: at(eval.last().or(loss.last())), taught, kept_back, loss, score: Score::Loss })
}

/// Write the model as it is on the table: a real copy where its format allows it, else a small
/// file that opens it changed.
pub fn keep(edits: &Arc<Edits>, cut: &Cut, out: &Path, p: &Progress) -> Result<Json, String> {
    use modeldive_engine::edit::{self, keep};
    let show = |k: f64, m: &str| p.set(k as f32, m.to_string());
    let steps = cut.steps();
    if !steps.is_empty() {
        let j = edited::with(Some(edits.clone()), || edit::apply(&edits.path, out, &edit::Resolved { steps, reports: Vec::new() }, &obj! { "mindbreaker" => true }, &show)).map_err(e2s)?;
        return Ok(obj! { "file" => out.to_string_lossy().to_string(), "bytes" => j.get("bytes").cloned().unwrap_or(Json::Null), "copy" => true });
    }
    match keep::can_copy(edits) {
        Ok(()) => match keep::save_copy(edits, out, &show) {
            Ok(j) => Ok(j),
            Err(e) if edits.path.is_dir() => Err(e.to_string()),
            // The format holds its numbers in a way that cannot be written over: the small file does.
            Err(e) => {
                let mut j = keep::save_recipe(edits, &out.with_extension(edited::recipe::EXTENSION)).map_err(e2s)?;
                j.insert("why", e.to_string());
                Ok(j)
            }
        },
        Err(why) => {
            let mut j = keep::save_recipe(edits, &out.with_extension(edited::recipe::EXTENSION)).map_err(e2s)?;
            j.insert("why", why);
            Ok(j)
        }
    }
}
