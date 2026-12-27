//! "What it relies on": the open model, the input it is asked about (its own example until another
//! is given), and the subject the engine measures.

use std::sync::Arc;

use modeldive_core::Json;
use modeldive_engine::audio_model::AudioModel;
use modeldive_engine::encoder::Task;
use modeldive_engine::graph::input::{signal, Wants};
use modeldive_engine::graph::{Network, Tensor};
use modeldive_engine::image::Image;
use modeldive_engine::kind::ModelKind;
use modeldive_engine::rely::{Bench, Cut, Picture, Shown};
use modeldive_engine::{rely_kinds as kinds, rely_more as more};

use crate::jobs::Progress;
use crate::lang::{mark, tr, trf};
use crate::opened::Runner;
use crate::Ctx;

/// The running model of whatever kind is open.
#[derive(Clone)]
pub enum Held {
    Net(Arc<Network>),
    Vit(Arc<modeldive_engine::vit::Vit>),
    Clip(Arc<modeldive_engine::clip::Clip>),
    Vision(Arc<modeldive_engine::vision::Vision>),
    Series(Arc<modeldive_engine::ts::Forecaster>),
    Rec(Arc<super::rec_run::RecRun>),
    Gnn(Arc<modeldive_engine::gnn::Gnn>),
    Text(Arc<modeldive_engine::encoder::Encoder>),
    Policy(Arc<modeldive_engine::rl_policy::Policy>),
    Sound(AudioModel),
    Translator(Arc<modeldive_engine::seq2seq::Seq2Seq>),
    Maker(Arc<modeldive_engine::gen::Gen>),
    /// A text to speech or music.
    Voice(Arc<AudioModel>),
    /// A text to a picture.
    Painter(Arc<modeldive_engine::sd_pipe::Pipeline>),
}

impl Held {
    /// One run takes so long that it is only started when somebody asks for it.
    pub fn slow(&self) -> bool {
        matches!(self, Held::Voice(_) | Held::Painter(_))
    }
}

pub enum Got {
    Loading(f32, String),
    Ready(Held),
    Failed(String),
}

fn got<T>(r: Runner<T>, f: impl FnOnce(Arc<T>) -> Held) -> Got {
    match r {
        Runner::Loading(k, m) => Got::Loading(k, m),
        Runner::Ready(m) => Got::Ready(f(m)),
        Runner::Failed(e) => Got::Failed(e),
    }
}

pub fn supports(kind: ModelKind) -> bool {
    use ModelKind as K;
    matches!(kind, K::Network(_) | K::VisionEncoder | K::Forecaster | K::Recommender | K::Gnn | K::Encoder | K::Policy | K::SpeechToText | K::Translation | K::Generative | K::TextToSpeech | K::ImageGeneration)
}

pub fn held(ctx: &mut Ctx) -> Got {
    match ctx.model.as_mut() {
        Some(m) => held_of(m),
        None => Got::Failed(tr("Open a model first.")),
    }
}

/// The running model behind an opened one.
pub fn held_of(m: &mut crate::opened::Opened) -> Got {
    match m.kind {
        ModelKind::Network(_) => got(m.network(), Held::Net),
        ModelKind::VisionEncoder if m.contrastive => got(m.clip(), Held::Clip),
        ModelKind::VisionEncoder if m.image_classifier => got(m.vit(), Held::Vit),
        ModelKind::VisionEncoder => got(m.vision(), Held::Vision),
        ModelKind::Forecaster => got(m.forecaster(), Held::Series),
        ModelKind::Recommender => got(m.rec(), Held::Rec),
        ModelKind::Gnn => got(m.gnn(), Held::Gnn),
        ModelKind::Encoder => got(m.encoder(), Held::Text),
        ModelKind::Policy => got(m.policy(), Held::Policy),
        ModelKind::SpeechToText if m.audio_runner_kind().is_some_and(|k| k != "whisper") => got(m.audio(), |a| Held::Sound((*a).clone())),
        ModelKind::SpeechToText => got(m.listener(), |w| Held::Sound(AudioModel::Whisper(w))),
        ModelKind::Translation => got(m.translator(), Held::Translator),
        ModelKind::Generative => got(m.generative(), Held::Maker),
        ModelKind::TextToSpeech => got(m.audio(), Held::Voice),
        ModelKind::ImageGeneration => got(m.diffusion(&[]), Held::Painter),
        _ => Got::Failed(tr("This kind of model cannot be measured here.")),
    }
}

/// What the page asks for.
#[derive(Clone, Default, PartialEq)]
pub struct Ask {
    /// A file, a text or numbers; empty is the model's example.
    pub input: String,
    /// The second text: what it is compared with, or the descriptions to choose between.
    pub other: String,
    /// Which row, digit, moment, node, user or starting point.
    pub which: usize,
    pub cut: Cut,
    /// For policies: the moments of the game to choose from (empty: of a game this one plays).
    pub moments: Arc<Vec<Vec<f32>>>,
}

/// Which field the input has, by kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field {
    None,
    Picture,
    Sound,
    Table,
    Text,
}

/// The input a kind reads, the second field's hint, and what `which` counts.
pub fn fields(h: &Held) -> (Field, Option<&'static str>, Option<&'static str>) {
    match h {
        Held::Net(n) => match kinds::reads(n) {
            Wants::Picture { .. } | Wants::Clip { .. } => (Field::Picture, None, digits(n).then_some(mark("Digit"))),
            Wants::Tokens => (Field::Text, None, None),
            Wants::Vector { .. } if digits(n) => (Field::Picture, None, Some(mark("Digit"))),
            Wants::Vector { .. } => (Field::Table, None, Some(mark("Row"))),
            Wants::Sequence { .. } => (Field::Table, None, Some(mark("Wave"))),
        },
        Held::Vit(_) | Held::Vision(_) => (Field::Picture, None, None),
        Held::Clip(_) => (Field::Picture, Some(mark("Descriptions, with commas")), None),
        Held::Series(_) => (Field::Table, None, None),
        Held::Rec(_) => (Field::None, None, Some(mark("User"))),
        Held::Gnn(g) => (Field::None, None, Some(if g.task == modeldive_engine::gnn::Task::Graph { mark("Graph") } else { mark("Node") })),
        Held::Text(e) => (Field::Text, matches!(e.task, Task::Answer | Task::Embed).then_some(if e.task == Task::Answer { mark("The text that holds the answer") } else { mark("Compare with (blank = itself)") }), None),
        Held::Policy(_) => (Field::None, None, Some(mark("Moment"))),
        Held::Sound(m) => (Field::Sound, matches!(m, AudioModel::Clap(_)).then_some(mark("Descriptions, with commas")), None),
        Held::Translator(_) | Held::Voice(_) | Held::Painter(_) => (Field::Text, None, None),
        Held::Maker(_) => (Field::None, None, Some(mark("Starting point"))),
    }
}

/// A network that reads small light-on-dark pictures, as the shipped digit readers do.
fn digits(n: &Network) -> bool {
    match kinds::reads(n) {
        Wants::Picture { channels: 1, height, width } => height == width && height <= 32,
        Wants::Vector { width } => n.feature_names.is_empty() && matches!(width, 64 | 784),
        _ => false,
    }
}

/// A subject ready to be measured, and what the page shows of its input.
pub struct Ready {
    pub bench: Arc<Bench>,
    pub whole: Arc<Vec<f32>>,
    /// The output explained unless another is chosen.
    pub answer: usize,
    pub note: String,
    /// How many values `which` can take.
    pub choices: usize,
    /// Which one was used.
    pub which: usize,
    /// The whole input as it is shown.
    pub shown: Shown,
    /// Values a second, for sound.
    pub rate: f32,
    /// Places of a graph's nodes, by node.
    pub places: Vec<[f32; 2]>,
    pub node_names: Vec<String>,
    pub drawn: Option<Picture>,
    pub outputs: Vec<String>,
    /// The forecast that follows a series.
    pub ahead: Vec<f32>,
}

fn e2s(e: modeldive_core::Error) -> String {
    e.to_string()
}

/// A path's last part.
fn base(p: &str) -> String {
    std::path::Path::new(p.trim()).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| p.trim().to_string())
}

fn list(s: &str) -> Vec<String> {
    s.split([',', '\n']).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
}

fn clip_labels(other: &str) -> Vec<String> {
    let l = list(other);
    if l.len() >= 2 { l } else { ["a drawing of shapes", "a photo of a cat", "a photo of a building", "a page of text"].map(String::from).to_vec() }
}

fn picture(path: &str) -> Result<(Image, String), String> {
    if path.trim().is_empty() {
        let side = 384;
        return Ok((Image { width: side, height: side, rgb: super::tutorial_data::test_picture(side, side) }, tr("A built-in test picture")));
    }
    let p = std::path::Path::new(path.trim());
    let mut img = modeldive_engine::image::open(p).map_err(e2s)?;
    // Tiles are cut from the picture as the model reads it: a huge one only costs time.
    let long = img.width.max(img.height);
    if long > 1024 {
        img = img.resize((img.width * 1024 / long).max(1), (img.height * 1024 / long).max(1));
    }
    Ok((img, base(path)))
}

/// The rows a table network can be asked about: a file, typed numbers, the practice table it was
/// trained on, or one made-up row.
fn rows(net: &Network, input: &str, width: usize) -> Result<(Vec<Vec<f32>>, String), String> {
    let text = input.trim();
    let from = |body: &str| -> Result<Vec<Vec<f32>>, String> { Ok(crate::catalog::runners::table_rows(net, body)?.rows.into_iter().filter(|r| r.len() == width && r.iter().all(|v| v.is_finite())).collect()) };
    if !text.is_empty() && std::path::Path::new(text).is_file() {
        let r = from(&std::fs::read_to_string(text).map_err(|e| e.to_string())?)?;
        return if r.is_empty() { Err(trf("No row of this file has the {} numbers the model reads.", &[&width])) } else { Ok((r, base(text))) };
    }
    if !text.is_empty() {
        let v = modeldive_engine::graph::input::numbers(text);
        return if v.len() == width { Ok((vec![v], tr("The numbers you typed"))) } else { Err(trf("The model reads {} numbers; {} were given.", &[&width, &v.len()])) };
    }
    for p in crate::practice_data::for_use("table") {
        let Ok(path) = crate::practice_data::path(p.name) else { continue };
        let body = std::fs::read_to_string(path).unwrap_or_default();
        let head = body.lines().next().unwrap_or("");
        if !net.feature_names.is_empty() && net.feature_names.iter().all(|n| head.split(',').any(|h| h.trim() == n)) {
            return Ok((from(&body)?, tr(p.title)));
        }
    }
    // Nothing to read from: near the middle of what it was trained on, each value a little off.
    let middle = net.weights.get("input.mean").filter(|m| m.data.len() == width).map_or_else(|| vec![0.0; width], |m| m.data.clone());
    let spread = net.weights.get("input.spread").filter(|m| m.data.len() == width).map_or_else(|| vec![1.0; width], |m| m.data.clone());
    let made = |seed: usize| (0..width).map(|i| middle[i] + spread[i] * ((i * 37 + seed * 53) % 19) as f32 / 9.0 - spread[i]).collect();
    Ok(((0..6).map(made).collect(), tr("Made-up rows. Give a table (CSV) for real ones")))
}

/// What a policy sees, moment by moment, in a game it plays.
pub fn moments(m: &modeldive_engine::rl_policy::Policy) -> Result<Arc<Vec<Vec<f32>>>, String> {
    Ok(Arc::new(match m.env {
        Some(env) => modeldive_engine::rl_policy::episode(m, env, 3).map_err(e2s)?.into_iter().map(|f| f.obs).collect(),
        None => (0..8).map(|s| signal(m.obs_dim, 1, 3, s)).collect(),
    }))
}

/// Cut the input and run the model once on all of it and once on none.
pub fn prepare(h: &Held, ask: &Ask, p: &Progress) -> Result<Ready, String> {
    p.set(0.1, tr("Preparing the input"));
    let cut = &ask.cut;
    let (mut choices, mut rate, mut places, mut node_names) = (1, 0.0, Vec::new(), Vec::new());
    let mut which = ask.which;
    let (subject, note) = match h {
        Held::Net(net) => {
            if net.torch.as_ref().is_some_and(|t| t.unverified_chain) {
                return Err(tr("How the layers of this file are wired is not known, so its answers cannot be trusted. Open Live network to choose how to run it."));
            }
            let Some(port) = net.inputs.first() else { return Err(tr("This network has no inputs.")) };
            let name = port.name.clone();
            let mut feed = kinds::Feed::default();
            let text = ask.input.trim();
            let file = !text.is_empty() && std::path::Path::new(text).is_file();
            let note;
            if digits(net) && text.is_empty() {
                choices = 10;
                which = if which == usize::MAX { 3 } else { which % 10 };
                let n: usize = port.concrete(1).iter().product();
                let side = (n as f32).sqrt().round() as usize;
                feed.feeds = vec![(name, Tensor::new(port.concrete(1), crate::examples::digit(which, side)))];
                note = trf("A built-in picture of the digit {}", &[&which]);
            } else {
                match kinds::reads(net) {
                    w @ (Wants::Picture { .. } | Wants::Clip { .. }) => {
                        let (img, n) = picture(text)?;
                        let t = if matches!(w, Wants::Clip { .. }) { net.clip_tensor(&img) } else { net.picture_tensor(&img) }.map_err(e2s)?;
                        feed.feeds = vec![(name, t)];
                        note = n;
                    }
                    Wants::Vector { .. } if file && digits(net) => {
                        feed.feeds = net.feed_file(std::path::Path::new(text)).map_err(e2s)?;
                        note = base(text);
                    }
                    Wants::Vector { width } => {
                        let (all, n) = rows(net, text, width)?;
                        choices = all.len();
                        which = if which == usize::MAX { 0 } else { which.min(all.len() - 1) };
                        feed.feeds = vec![(name, Tensor::new(port.concrete(1), all[which].clone()))];
                        if all.len() > 2 {
                            feed.rows = all;
                        }
                        note = n;
                    }
                    Wants::Tokens => {
                        let text = if text.is_empty() { crate::examples::SENTENCES[0] } else { text };
                        let feeds = net.feed_text(text).map_err(e2s)?;
                        feed.typed = feeds[0].1.data.len();
                        feed.feeds = net.fit_tokens(feeds);
                        feed.text = text.trim_end().to_string();
                        note = text.to_string();
                    }
                    Wants::Sequence { features } if text.is_empty() => {
                        choices = 4;
                        which = if which == usize::MAX { 1 } else { which % 4 };
                        feed.feeds = vec![(name, net.sequence_tensor(&signal(48, features, which, 7)))];
                        note = trf("A made-up wave: {}", &[&crate::examples::answer("wave", which).unwrap_or_default()]);
                    }
                    Wants::Sequence { .. } => {
                        feed.feeds = if file { net.feed_file(std::path::Path::new(text)) } else { net.feed_text(text) }.map_err(e2s)?;
                        note = if file { base(text) } else { tr("The numbers you typed") };
                    }
                }
            }
            (kinds::network(net.clone(), &feed, cut).map_err(e2s)?, note)
        }
        Held::Vit(v) => {
            let (img, n) = picture(&ask.input)?;
            (kinds::vit(v.clone(), &img, cut).map_err(e2s)?, n)
        }
        Held::Clip(c) => {
            let (img, n) = picture(&ask.input)?;
            (kinds::clip(c.clone(), &img, &clip_labels(&ask.other), cut).map_err(e2s)?, n)
        }
        Held::Vision(v) => {
            let (img, n) = picture(&ask.input)?;
            (kinds::vision(v.clone(), &img, cut).map_err(e2s)?, n)
        }
        Held::Series(f) => {
            use modeldive_engine::ts::Arch;
            let s = if ask.input.trim().is_empty() { super::forecast::Series::example(matches!(f.arch, Arch::Tst | Arch::Informer | Arch::Autoformer)) } else { super::forecast::Series::load(ask.input.trim())? };
            let horizon = f.prediction_length().clamp(1, 64);
            let input = f.input_from_table(&s.table, &s.targets(f.channels()), s.time, horizon);
            let options = modeldive_engine::ts::Options { horizon, samples: 10, seed: 1, ..Default::default() };
            (kinds::forecaster(f.clone(), &input, &options, cut).map_err(e2s)?, s.label)
        }
        Held::Rec(r) => {
            let user = if r.users.is_empty() { None } else { choices = r.users.len(); which = if which == usize::MAX { 0 } else { which.min(choices - 1) }; Some(r.users[which]) };
            let typed: Vec<usize> = list(&ask.input).iter().filter_map(|x| x.parse().ok()).collect();
            let mut q = user.map(|u| r.user_query(u)).unwrap_or_default();
            if r.model.arch.sequential() && !typed.is_empty() {
                q.history = typed;
            } else if r.model.arch.sequential() && q.history.is_empty() {
                q.history = r.model.item_ids().take(6).collect();
            }
            let model = Arc::new(more::with_body(&r.model, r.model.body.clone()));
            let note = user.map_or_else(|| tr("An example history"), |u| trf("User {}", &[&u]));
            (more::recommender(model, &q, r.data.clone().map(Arc::new), cut).map_err(e2s)?, note)
        }
        Held::Gnn(net) => {
            let spec = match net.dataset.clone().filter(|_| ask.input.trim().is_empty()) {
                Some(d) => d,
                None if !ask.input.trim().is_empty() => ask.input.trim().to_string(),
                None => modeldive_engine::gnn_data::fitting(net.in_features, net.edge_features).unwrap_or(super::graph_core::EXAMPLE).to_string(),
            };
            let all = if spec == super::graph_core::EXAMPLE { super::graph_core::measure(net, &spec)?.data.as_ref().clone() } else { super::graph_core::load_data(&spec)? };
            let one = net.task == modeldive_engine::gnn::Task::Graph;
            choices = if one { all.graph_count() } else { all.n };
            which = if which == usize::MAX { 0 } else { which.min(choices.saturating_sub(1)) };
            let s = more::graph(net.clone(), &all, which, cut).map_err(e2s)?;
            let g = if one { all.subgraph(which) } else { all };
            node_names = g.names.clone();
            // Only the nodes that are shown are laid out.
            if let Shown::Graph { nodes, links, .. } = (s.show)(&vec![true; s.parts.len()]) {
                let at = |i: usize| nodes.iter().position(|n| *n == i).unwrap_or(0) as u32;
                let (a, b): (Vec<u32>, Vec<u32>) = links.iter().map(|l| (at(l.0), at(l.1))).unzip();
                let mut l = modeldive_engine::gnn_layout::Layout::new(nodes.len(), &a, &b, &vec![0; nodes.len()], 5);
                l.settle(400);
                places = vec![[0.0; 2]; g.n];
                nodes.iter().zip(&l.pos).for_each(|(n, p)| places[*n] = *p);
            }
            (s, g.title.clone())
        }
        Held::Text(m) => {
            let mask = m.tokenizer.mask_text().unwrap_or("[MASK]").to_string();
            let (a, b) = match m.task {
                Task::FillMask => (format!("Paris is the {mask} of France."), ""),
                Task::Answer => ("Where is the station?".to_string(), "The station is near the river, two streets from the old bridge."),
                Task::Tag => ("John Smith works at Google in London.".to_string(), ""),
                Task::Classify => ("I love this movie, it is great.".to_string(), ""),
                Task::Embed => ("A man is playing a guitar.".to_string(), "A person plays an instrument."),
            };
            let given = !ask.input.trim().is_empty();
            let text = if given { ask.input.trim().to_string() } else { a };
            let other = if given || !ask.other.trim().is_empty() { ask.other.trim().to_string() } else { b.to_string() };
            (more::encoder(m.clone(), &text, (!other.is_empty()).then_some(other.as_str()), cut).map_err(e2s)?, text)
        }
        Held::Policy(m) => {
            let seen = if ask.moments.is_empty() { moments(m)? } else { ask.moments.clone() };
            if seen.is_empty() {
                return Err(tr("The policy's episode is empty."));
            }
            choices = seen.len();
            which = if ask.which == usize::MAX { choices / 3 } else { ask.which.min(choices - 1) };
            let note = if m.env.is_some() { trf("Moment {} of a game it played", &[&(which + 1)]) } else { tr("A made-up observation. This environment is not built in") };
            (more::policy(m.clone(), &seen[which], &seen, cut).map_err(e2s)?, note)
        }
        Held::Sound(m) => {
            let want = if let AudioModel::Clap(c) = m { c.sample_rate } else { 16_000 };
            rate = want as f32;
            let (samples, note) = if ask.input.trim().is_empty() {
                let (s, r) = modeldive_engine::audio::read_wav(super::tutorial_seq::CLIP).map_err(e2s)?;
                (if r == want { s } else { modeldive_engine::audio::resample(&s, r, want) }, tr("A built-in recording"))
            } else {
                let s = modeldive_engine::audio::load(std::path::Path::new(ask.input.trim())).map_err(e2s)?;
                (if want == 16_000 { s } else { modeldive_engine::audio::resample(&s, 16_000, want) }, base(&ask.input))
            };
            let most = 30 * want as usize;
            let note = if samples.len() > most { trf("{}, the first 30 seconds", &[&note]) } else { note };
            let labels = if list(&ask.other).len() >= 2 { list(&ask.other) } else { ["a person speaking", "music", "a dog barking", "rain"].map(String::from).to_vec() };
            (more::sound(m, &samples[..samples.len().min(most)], None, &labels, cut).map_err(e2s)?, note)
        }
        Held::Translator(m) => {
            let text = if ask.input.trim().is_empty() { "The boat came home before the storm.".to_string() } else { ask.input.trim().to_string() };
            // The model's own task prefix, when it needs one (T5).
            let full = match m.prefixes.first() {
                Some((_, p)) if !text.starts_with(p.as_str()) => format!("{p}{text}"),
                _ => text.clone(),
            };
            let g = m.gen.clone().greedy(40);
            (more::translation(m.clone(), &full, None, &g, cut).map_err(e2s)?, text)
        }
        Held::Voice(m) => {
            let blank = if matches!(m.as_ref(), AudioModel::MusicGen(_)) { "a calm piano melody with soft drums" } else { "The boat came home before the storm." };
            let text = if ask.input.trim().is_empty() { blank.to_string() } else { ask.input.trim().to_string() };
            let m = m.clone();
            (more::spoken(Arc::new(move |t| m.say(t, 2.0)), &text, cut).map_err(e2s)?, text)
        }
        Held::Painter(m) => {
            let text = if ask.input.trim().is_empty() { "a red boat on a calm lake at sunset".to_string() } else { ask.input.trim().to_string() };
            let (m, side) = (m.clone(), m.native_size().min(512));
            let paint = move |t: &str| {
                let req = modeldive_engine::sd_pipe::Request { prompt: t.into(), steps: 4, width: side, height: side, seed: 7, ..Default::default() };
                m.generate(&req, &mut |_| {}, &mut |_, _| {}).map(|o| (o.rgb, o.width, o.height))
            };
            (more::painted(Arc::new(paint), &text, cut).map_err(e2s)?, text)
        }
        Held::Maker(m) => {
            choices = 1000;
            which = if which == usize::MAX { 7 } else { which.min(999) };
            let z = m.z_from_seed(which as u64);
            (more::generator(m.clone(), &z, 0.8, 0.7, cut).map_err(e2s)?, trf("Starting point {}", &[&which]))
        }
    };
    p.set(0.4, tr("Running the model"));
    let bench = Bench::new(subject).map_err(e2s)?;
    let whole = bench.whole().map_err(e2s)?;
    let every = vec![true; bench.n()];
    let shown = (bench.subject.show)(&every);
    let drawn = bench.subject.drawn.as_ref().and_then(|d| d(&every));
    let answer = bench.subject.answer(&whole);
    let ahead = if matches!(h, Held::Series(_)) { whole[1..].to_vec() } else { Vec::new() };
    let id = ask_example(h);
    let outputs = bench.subject.outputs.iter().enumerate().map(|(i, o)| if matches!(h, Held::Series(_)) { if i == 0 { tr("the mean of the forecast") } else { trf("step {} of the forecast", &[&i]) } } else { id.and_then(|id| crate::examples::answer(id, i)).unwrap_or_else(|| if *o == i.to_string() { if matches!(h, Held::Policy(_)) { trf("action {}", &[&i]) } else { trf("class {}", &[&i]) } } else { known(o) }) }).collect();
    Ok(Ready { bench: Arc::new(bench), whole, answer, note, choices, which: which.min(choices.max(1) - 1), shown, rate, places, node_names, drawn, outputs, ahead })
}

/// The shipped example a small network looks like, for the names of its answers.
fn ask_example(h: &Held) -> Option<&'static str> {
    let Held::Net(n) = h else { return None };
    if !n.labels.is_empty() || n.output_width().is_none() {
        return None;
    }
    if digits(n) && n.output_width() == Some(10) { Some("digits") } else if matches!(kinds::reads(n), Wants::Sequence { features: 1 }) && n.output_width() == Some(4) && n.params < 20_000 { Some("wave") } else { None }
}

/// Names the engine gives, in the reader's language. Everything else is the model's own word.
const NAMES: [&str; 35] = [
    mark("seconds"),
    mark("loudness"),
    mark("brightness (Hz)"),
    mark("likeness"),
    mark("mean"),
    mark("no"),
    mark("yes"),
    mark("value"),
    mark("top left"),
    mark("top right"),
    mark("bottom left"),
    mark("bottom right"),
    mark("cart position"),
    mark("cart speed"),
    mark("pole angle"),
    mark("pole speed"),
    mark("position"),
    mark("speed"),
    mark("cos of angle"),
    mark("sin of angle"),
    mark("turning speed"),
    mark("cos of angle 1"),
    mark("sin of angle 1"),
    mark("cos of angle 2"),
    mark("sin of angle 2"),
    mark("speed 1"),
    mark("speed 2"),
    mark("bias"),
    mark("user"),
    mark("item"),
    mark("age"),
    mark("gender"),
    mark("occupation"),
    mark("genre"),
    mark("genres"),
];

pub fn known(s: &str) -> String {
    if NAMES.contains(&s) { crate::lang::tr_dyn(s) } else { s.trim().to_string() }
}

/// The measured facts of a ready subject, for `data()`.
pub fn facts(r: &Ready) -> Json {
    let p = &r.bench.subject.plan;
    modeldive_core::obj! {
        "input" => r.note.clone(), "which" => r.which, "choices" => r.choices, "parts" => r.bench.n(),
        "blank" => p.blank.map(|b| b.key()), "blanks" => Json::Array(p.blanks.iter().map(|b| Json::from(b.key())).collect()),
        "way" => p.ways.get(p.way).copied(), "ways" => Json::Array(p.ways.iter().map(|w| Json::from(*w)).collect()),
        "runs" => r.bench.runs(), "seconds_per_run" => r.bench.pace()
    }
}
