//! Benchmark: standard tests on the open model, read in a sentence, charted, kept, and compared
//! with other runs and models. What each test is lives in `bench_tests`, the result pages in
//! `bench_show`.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::bench_tests::{about, counted, has_source, kinds, needs, offline, tests, Kinds};
use super::View;
use crate::bench::{self, Run, Sample};
use crate::bench_read as read;
use crate::components::act;
use crate::components::stagecraft::{self, Sign};
use crate::jobs::{Job, Progress, Stream};
use crate::{Ctx, Engine, Runner};

pub(super) enum Event {
    Sample(Sample),
    ClearLive,
    Done(Run),
    Failed(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Builtin,
    HuggingFace,
    File,
}

/// What the file dialog that is open will choose.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pick {
    Questions,
    Table,
    Pictures,
    Clap,
}

pub(super) const TABS: [&str; 4] = [mark("Result"), mark("Compare"), mark("Questions"), mark("All runs")];
const TAB_KEYS: [&str; 4] = ["result", "compare", "questions", "runs"];

pub struct Benchmark {
    pub(super) suite: String,
    pub(super) source: Source,
    samples: f32,
    env_ran: bool,
    /// The files of the tests that read one: questions, a labelled table, a folder of pictures.
    file: String,
    table_file: String,
    pictures: String,
    // Speed.
    pp: f32,
    tg: f32,
    reps: f32,
    depth: f32,
    /// The longest context of "Speed by length".
    longest: f32,
    // Perplexity.
    text: String,
    // Serving.
    requests: f32,
    concurrency: f32,
    serve_prompt: String,
    max_tokens: f32,
    pub(super) job: Option<Stream<Event>>,
    pub(super) live: Vec<Sample>,
    /// How many questions the running test was asked for (tiles still empty on the wall).
    pub(super) expected: usize,
    pub(super) error: Option<String>,
    pub(super) history: Vec<Run>,
    pub(super) table: crate::components::table::Table,
    choosing: Option<Pick>,
    pub(super) export_kind: usize,
    /// Also run the same questions through the assistant's endpoint.
    with_cloud: bool,
    pub(super) tab: usize,
    /// The run on show (a place in the history); None: the newest of this test and this model.
    pub(super) shown: Option<usize>,
    /// The runs to compare (places in the history).
    pub(super) picked: Vec<usize>,
    /// Which questions are listed: all, wrong, right.
    pub(super) filter: usize,
    /// The questions of old runs, read from disk once.
    pub(super) questions: std::collections::HashMap<usize, Arc<Vec<Sample>>>,
    /// History indices written by the active job (compared at once when both this model and the
    /// assistant's finish).
    job_runs: Vec<usize>,
    pub(super) board: Option<Job<Vec<bench::Board>>>,
    pub(super) board_rows: Vec<bench::Board>,
    /// Start on the next frame (asked for by `act`, or waiting for the model to load).
    start_requested: bool,
    /// The first quick test has been offered to this model.
    greeted: bool,
    /// The model file is read, so the tests that fit it are known.
    settled: bool,
    /// Image generation settings (sampler, steps, size, companion CLIP model).
    sd: super::bench_sd_ui::SdBench,
    /// MusicGen CLAP score: the companion CLAP folder and clip length.
    clap: String,
    clap_seconds: f32,
}

impl Default for Benchmark {
    fn default() -> Self {
        Benchmark {
            suite: "Practice quiz".into(),
            source: Source::HuggingFace,
            samples: 100.0,
            env_ran: false,
            file: String::new(),
            table_file: String::new(),
            pictures: String::new(),
            pp: 512.0,
            tg: 128.0,
            reps: 3.0,
            depth: 0.0,
            longest: 4096.0,
            text: bench::SAMPLE_TEXT.into(),
            requests: 16.0,
            concurrency: 4.0,
            serve_prompt: "Write a short paragraph about lighthouses.".into(),
            max_tokens: 128.0,
            job: None,
            live: Vec::new(),
            expected: 0,
            error: None,
            history: bench::load_history(),
            table: Default::default(),
            choosing: None,
            export_kind: 0,
            with_cloud: false,
            tab: std::env::var("MODELDIVE_BENCH_TAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(TABS.len() - 1),
            shown: None,
            picked: Vec::new(),
            filter: 0,
            questions: Default::default(),
            job_runs: Vec::new(),
            board: None,
            board_rows: Vec::new(),
            start_requested: false,
            greeted: false,
            settled: false,
            sd: Default::default(),
            clap: std::env::var("MODELDIVE_BENCH_CLAP").unwrap_or_default(),
            clap_seconds: 2.0,
        }
    }
}

/// The LoRA adapters of the pipeline already loaded (Generate's), so a run does not reload it.
fn loaded_loras(ctx: &Ctx) -> Vec<(String, f32)> {
    ctx.model.as_ref().and_then(|m| m.diffusion.as_ref()).map(|(l, _)| l.clone()).unwrap_or_default()
}

fn hosted(ctx: &Ctx) -> bool {
    ctx.model.as_ref().and_then(|m| m.remote.as_ref()).is_some_and(|r| r.mode == crate::remote::RunMode::Hosted)
}

/// What training kept beside a table network's weights (columns, answer, averages).
fn prep_of(ctx: &Ctx) -> Option<Json> {
    ctx.model.as_ref()?.source.metadata().get("prep").and_then(Json::as_str).and_then(|s| Json::parse(s).ok())
}

impl Benchmark {
    /// `MODELDIVE_BENCH_RUN=1` (with `MODELDIVE_BENCH_SUITE`, `MODELDIVE_BENCH_N`,
    /// `MODELDIVE_BENCH_CLOUD=1`): start the chosen suite once, for off-screen checks.
    fn env_run(&mut self, ctx: &Ctx) {
        if self.env_ran || std::env::var_os("MODELDIVE_BENCH_RUN").is_none() {
            return;
        }
        self.env_ran = true;
        let var = |n: &str| std::env::var(n).ok();
        if let Some((_, name)) = var("MODELDIVE_BENCH_SUITE").and_then(|s| tests(kinds(ctx)).into_iter().find(|x| x.1.eq_ignore_ascii_case(&s))) {
            self.suite = name.into();
        }
        if let Some(n) = var("MODELDIVE_BENCH_N").and_then(|v| v.parse::<f32>().ok()) {
            self.samples = n;
        }
        self.with_cloud |= var("MODELDIVE_BENCH_CLOUD").is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        self.start_requested = true;
    }

    fn as_pipeline(&self, ctx: &Ctx) -> crate::pipeline::Pipeline {
        let model = ctx.model.as_ref().map(|m| m.path.to_string_lossy().to_string()).unwrap_or_default();
        crate::pipeline::recipes::benchmark(&model, &self.suite, self.samples as usize)
    }

    /// Questions a run will ask with the settings as they are.
    fn how_many(&self, kind: Kinds) -> usize {
        match counted(kind, &self.suite, self.source) {
            Some((_, lo, hi)) => self.samples.clamp(lo, hi) as usize,
            None => self.samples as usize,
        }
    }

    /// The tests of the open model, with the chosen one among them.
    fn settle_test(&mut self, ctx: &mut Ctx, kind: Kinds) -> Vec<(&'static str, &'static str)> {
        let mut list = tests(kind);
        // What the file is decides which of these tests fit; until it is read, all are listed.
        let (own, ready) = match (kind, ctx.model.as_mut()) {
            (Kinds::Gnn, Some(m)) => match m.gnn() {
                Runner::Ready(g) => (Some(crate::bench_gnn::default_suite(&g)), true),
                Runner::Loading(..) => (None, false),
                Runner::Failed(_) => (None, true),
            },
            (Kinds::Gen, Some(m)) => match m.generative() {
                Runner::Ready(g) => {
                    list.retain(|t| g.is_flow() || t.1 != crate::bench_gen::SUITES[1]);
                    (Some(crate::bench_gen::SUITES[0]), true)
                }
                Runner::Loading(..) => (None, false),
                Runner::Failed(_) => (None, true),
            },
            _ => (None, true),
        };
        let first_time = ready && !self.settled;
        self.settled = ready;
        if !list.iter().any(|t| t.1 == self.suite) || (first_time && own.is_some() && !self.greeted) {
            self.suite = own.unwrap_or(list[0].1).into();
            self.shown = None;
        }
        list
    }

    /// The place in the history of the run on show.
    pub(super) fn current(&self, ctx: &Ctx) -> Option<usize> {
        let fits = |i: &usize| self.history.get(*i).is_some_and(|r| read::test_of(r) == self.test_key());
        self.shown.filter(fits).or_else(|| {
            let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            self.history.iter().enumerate().rev().find(|(_, r)| read::test_of(r) == self.test_key() && (r.model == model || self.suite == "Endpoint latency")).map(|x| x.0)
        })
    }

    /// The name a run of the chosen test carries ("quick sample" when its questions are the app's).
    pub(super) fn test_key(&self) -> &str {
        match self.suite.as_str() {
            "Endpoint latency" => "Serving",
            s if self.source == Source::Builtin && bench::task(s).is_some_and(|t| t.generative) => "quick maths sample",
            s if self.source == Source::Builtin && (bench::task(s).is_some() || s == "Custom multiple choice") => "quick sample",
            s => s,
        }
    }

    /// The questions of a run, read from disk the first time.
    pub(super) fn samples_at(&mut self, i: usize) -> Arc<Vec<Sample>> {
        let history = &self.history;
        self.questions.entry(i).or_insert_with(|| Arc::new(history.get(i).map(read::samples_of).unwrap_or_default())).clone()
    }

    /// A small model gets the offline test at once, so the page opens with a result.
    fn greet(&mut self, ctx: &mut Ctx, kind: Kinds) {
        if self.greeted || self.job.is_some() || self.start_requested || std::env::var_os("MODELDIVE_BENCH_RUN").is_some() {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let small = m.remote.is_none() && m.summary.get("bytes").and_then(Json::as_f64).is_some_and(|b| b < 60e6);
        let first = tests(kind)[0].1;
        let quick = match kind {
            Kinds::Llm | Kinds::Encoder => first == "Practice quiz",
            Kinds::Net => match m.network() {
                Runner::Ready(n) => crate::bench_net::practice_fits(&n),
                Runner::Loading(..) => return,
                Runner::Failed(_) => false,
            },
            Kinds::Gnn | Kinds::Gen => match self.settled {
                true => false,
                false => return,
            },
            _ => false,
        };
        self.greeted = true;
        if !small || self.current(ctx).is_some() || (self.suite != first && self.source != Source::Builtin && kind == Kinds::Llm) {
            return;
        }
        // Without a practice test that fits, the first one that needs nothing from outside.
        let start = match quick {
            true => Some(first),
            false if matches!(kind, Kinds::Llm | Kinds::Encoder) => None,
            false => tests(kind).iter().map(|t| t.1).find(|t| *t == self.suite && offline(kind, t)).or_else(|| tests(kind).iter().map(|t| t.1).find(|t| offline(kind, t))),
        };
        let Some(start) = start else { return };
        if quick && self.suite != first {
            return;
        }
        self.suite = start.into();
        self.start_requested = true;
    }
}

impl View for Benchmark {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Benchmark")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Speed, perplexity, MMLU, ARC, HellaSwag, PIQA, WinoGrande, BoolQ, TruthfulQA, GSM8K and endpoint latency, with saved results")
    }
    fn busy(&self) -> bool {
        self.job.is_some() || self.start_requested || (!self.env_ran && std::env::var_os("MODELDIVE_BENCH_RUN").is_some())
    }
    fn reset(&mut self) {
        self.job = None;
        self.live.clear();
        self.error = None;
        self.job_runs.clear();
        self.board = None;
        self.start_requested = false;
        self.greeted = false;
        self.settled = false;
        self.shown = None;
    }
    fn wants_path(&self) -> bool {
        self.choosing.is_some() || self.sd.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = None;
        self.sd.choosing = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        if std::mem::take(&mut self.sd.choosing) {
            self.sd.clip = path.to_string();
            return;
        }
        match self.choosing.take() {
            Some(Pick::Clap) => self.clap = path.to_string(),
            Some(Pick::Table) => self.table_file = path.to_string(),
            Some(Pick::Pictures) => self.pictures = path.to_string(),
            _ => {
                self.file = path.to_string();
                self.source = Source::File;
            }
        }
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        let runs: Vec<Run> = self.history.clone();
        let text = match self.export_kind {
            1 => bench::export(&runs, true),
            2 => Json::Array(runs.iter().map(|r| r.to_json()).collect()).to_pretty(),
            _ => bench::export(&runs, false),
        };
        match std::fs::write(path, text) {
            Ok(()) => ctx.notify(modeldive_ui::NoticeKind::Success, trf("Saved {}", &[&path])),
            Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, trf("Could not save {}: {}", &[&path, &e])),
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        use modeldive_core::obj;
        let list = tests(kinds(ctx)).into_iter().map(|(g, n)| obj! { "group" => g, "name" => n, "measures" => about(kinds(ctx), n) }).collect();
        let now = self.current(ctx).map(|i| {
            let mut j = read::to_json(&self.history[i]);
            j.insert("run", i);
            let q = self.questions.get(&i).map_or(&self.history[i].samples, |q| q.as_ref());
            j.insert("questions", Json::Array(q.iter().map(|s| obj! { "question" => s.prompt.clone(), "expected" => s.expected.clone(), "answered" => s.got.clone(), "right" => s.correct, "score" => s.score }).collect()));
            j
        });
        let runs = self.history.iter().enumerate().rev().take(200).map(|(i, r)| { let mut j = read::to_json(r); j.insert("run", i); j }).collect();
        obj! { "suite" => self.suite.clone(), "tab" => TAB_KEYS[self.tab], "running" => self.busy(), "error" => self.error.clone().map_or(Json::Null, Json::from), "tests" => Json::Array(list), "last" => now.unwrap_or(Json::Null), "compared" => self.compared_json(ctx), "runs" => self.history.len(), "history" => Json::Array(runs) }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        use crate::catalog::spec::{object, t};
        vec![
            A::new("open_in_canvas", mark("Open in canvas"), "Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block.").returns("data", t("object", "The view's state.")),
            A::new("suite", mark("Choose a test"), "Choose a benchmark for the open model and set it up (names as in data.tests, e.g. Practice quiz, Speed, Speed by length, MMLU, Labelled table, STS-B, CLIP score).").str("name", "The test.").req().int("n", "How many questions, rows or pictures.").range(1.0, 5000.0).path("file", "Your own questions, labelled table (CSV, JSON) or folder of pictures, for the tests that read one.").choice("source", "Where the questions come from: hf (Hugging Face), file, or sample (a few that come with the app, nothing fetched).", &["hf", "file", "sample"]).bool("cloud", "Also ask the assistant's cloud provider the same questions to compare.").int("read", "Speed: tokens to read.").range(16.0, 4096.0).int("write", "Speed: tokens to write.").range(0.0, 512.0).int("repeat", "Speed: how many times.").range(1.0, 10.0).int("filled", "Speed: tokens already in the context.").range(0.0, 8192.0).int("longest", "Speed by length: the longest context.").range(64.0, 32768.0).str("text", "Perplexity: the text to score.").path("clip", "Diffusion CLIP score: the CLIP model folder.").str("sampler", "Diffusion: sampler short name.").int("steps", "Diffusion: steps.").range(1.0, 50.0).int("size", "Diffusion: picture size.").range(64.0, 1024.0).num("guidance", "Diffusion: guidance.").range(0.0, 20.0).path("clap", "MusicGen CLAP score: the companion CLAP model folder.").num("seconds", "MusicGen CLAP score: seconds per clip.").range(0.5, 10.0),
            A::new("start", mark("Start the test"), "Run the chosen test and wait for its result, read in a sentence with its error bar and what guessing gets (data.last).").long().returns("data", object(&[("last", object(&[("reading", t("string", "The result in words.")), ("metrics", t("array", "Every number.")), ("likely_between", t("array", "Where the true value lies 95 times in 100.")), ("guessing_gets", t("number", "What chance alone scores."))]))])),
            A::new("stop", mark("Stop the test"), "Stop the test that is running."),
            A::new("show", mark("Show a page of results"), "Show one page of the results, and with run the result of an earlier run (its place in data.history).").choice("tab", "Which page.", &TAB_KEYS).req().int("run", "The run to show.").range(0.0, 1e9).choice("questions", "Which questions to list.", &["all", "wrong", "right"]),
            A::new("compare", mark("Compare two runs"), "Set two runs of the same test side by side and say whether the difference is more than luck (data.compared).").int("a", "The first run (its place in data.history).").range(0.0, 1e9).req().int("b", "The second run.").range(0.0, 1e9).req().returns("data", object(&[("compared", object(&[("reading", t("string", "The comparison in words.")), ("luck", t("number", "How often luck alone gives such a gap."))]))])),
            A::new("leaderboard", mark("Look up published scores"), "Look the open model up on public leaderboards on Hugging Face.").long(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let num = |k: &str| args.get(k).and_then(Json::as_f64);
        let word = |k: &str| args.get(k).and_then(Json::as_str);
        match action {
            "open_in_canvas" => {
                ctx.to_canvas = Some(self.as_pipeline(ctx));
                ctx.open_in("Canvas", crate::workspace::Target::new());
                Some("opened on the canvas".into())
            }
            "suite" => {
                let name = word("name")?;
                let kind = kinds(ctx);
                let found = tests(kind).into_iter().find(|s| s.1.eq_ignore_ascii_case(name)).or_else(|| tests(kind).into_iter().find(|s| s.0.eq_ignore_ascii_case(name)))?;
                self.choose(found.1);
                if let Some(n) = num("n") {
                    self.samples = n.clamp(1.0, 5000.0) as f32;
                }
                for (key, v, lo, hi) in [("read", &mut self.pp, 16.0, 4096.0), ("write", &mut self.tg, 0.0, 512.0), ("repeat", &mut self.reps, 1.0, 10.0), ("filled", &mut self.depth, 0.0, 8192.0), ("longest", &mut self.longest, 64.0, 32768.0), ("seconds", &mut self.clap_seconds, 0.5, 10.0)] {
                    if let Some(x) = args.get(key).and_then(Json::as_f64) {
                        *v = x.clamp(lo, hi) as f32;
                    }
                }
                if let Some(t) = word("text") {
                    self.text = t.into();
                }
                self.sd.act(args);
                if let Some(c) = word("clap") {
                    self.clap = c.to_string();
                }
                if let Some(f) = word("file") {
                    match self.suite.as_str() {
                        "Labelled table" | "Noise" => self.table_file = f.into(),
                        crate::bench_image::FOLDER => self.pictures = f.into(),
                        _ => {
                            self.file = f.to_string();
                            self.source = Source::File;
                        }
                    }
                }
                match word("source") {
                    Some("sample") => self.source = Source::Builtin,
                    Some("hf") => self.source = Source::HuggingFace,
                    Some("file") => self.source = Source::File,
                    _ => {}
                }
                if let Some(c) = args.get("cloud").and_then(Json::as_bool) {
                    self.with_cloud = c;
                }
                Some(format!("Chose {}", self.suite))
            }
            "start" if self.job.is_none() => {
                self.start_requested = true;
                Some(format!("Starting {}", self.suite))
            }
            "stop" => {
                self.start_requested = false;
                self.job.as_ref()?.progress.cancel();
                Some("Stopping".into())
            }
            "show" => {
                self.tab = TAB_KEYS.iter().position(|k| Some(*k) == word("tab"))?;
                if let Some(f) = word("questions") {
                    self.filter = ["all", "wrong", "right"].iter().position(|k| *k == f)?;
                }
                if let Some(i) = num("run") {
                    self.show_run(ctx, i as usize)?;
                }
                Some(format!("Showing {}", TAB_KEYS[self.tab]))
            }
            "compare" => {
                let (a, b) = (num("a")? as usize, num("b")? as usize);
                let (ra, rb) = (self.history.get(a)?, self.history.get(b)?);
                if !read::comparable(ra, rb) {
                    return Some("Those two runs are of different tests, so their numbers cannot be compared.".into());
                }
                self.picked = vec![a, b];
                self.show_run(ctx, b)?;
                self.tab = 1;
                self.samples_at(a);
                self.samples_at(b);
                self.compared_json(ctx).get("reading").and_then(Json::as_str).map(String::from)
            }
            "leaderboard" if self.board.is_none() => {
                self.look_up(ctx);
                Some("Looking up published scores".into())
            }
            _ => None,
        }
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        // A prompt brought here is the text the speed and serving tests use.
        if let Some(p) = &target.prompt {
            self.text = p.clone();
            self.serve_prompt = p.clone();
        }
    }
    fn context(&self, ctx: &Ctx) -> String {
        let mut s = format!("Benchmark view. Chosen test: {} ({})", self.suite, about(kinds(ctx), &self.suite));
        if let Some(r) = self.current(ctx).map(|i| &self.history[i]) {
            s.push_str(&format!(" Result on show, from {}: {} All its numbers: {}.", r.when, read::sentence(r).0, r.metrics.iter().map(|m| format!("{} {}", m.name, m.show())).collect::<Vec<_>>().join(", ")));
            let wrong: Vec<String> = r.samples.iter().filter(|x| !x.correct).take(5).map(|x| format!("Q: {} | expected {} got {}", x.prompt.chars().take(120).collect::<String>(), x.expected, x.got)).collect();
            if !wrong.is_empty() {
                s.push_str(&format!(" Some misses: {}", wrong.join(" / ")));
            }
        }
        if let Some(c) = self.compared_json(ctx).get("reading").and_then(Json::as_str) {
            s.push_str(&format!(" Comparison: {c}"));
        }
        if self.job.is_some() {
            s.push_str(&format!(" Running: {} scored so far, {} right.", self.live.len(), self.live.iter().filter(|x| x.correct).count()));
        }
        if let Some(e) = &self.error {
            s.push_str(&format!(" The last try failed: {e}"));
        }
        s.push_str(&format!(" The history has {} runs.", self.history.len()));
        s
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        let kind = kinds(ctx);
        let list = self.settle_test(ctx, kind);
        self.env_run(ctx);
        self.greet(ctx, kind);
        // On a narrow page the title needs the room of this button; the canvas opens it as well.
        let (roomy, canvas) = (r.w >= 520.0, [tr("Open in canvas")]);
        let (r, canvas_click) = crate::components::header::header_bound(ui, r, &tr("Benchmark"), &tr("How good and how fast the open model is. Every result is kept with its settings, so models and runs can be compared."), if roomy { &canvas[..] } else { &[] }, if roomy { &["open_in_canvas"] } else { &[] });
        if canvas_click == Some(0) {
            self.act(ctx, "open_in_canvas", &Json::object());
        }
        super::depth_parts::tall(ui, id("bench-whole"), r, if r.w >= 660.0 { 420.0 } else { 560.0 }, |ui, r| self.draw_body(ui, ctx, r, kind, &list));
    }
}

impl Benchmark {
    fn draw_body(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, kind: Kinds, list: &[(&'static str, &'static str)]) {
        // The tests: a list beside the results, or one control above them on a narrow page.
        let main = if r.w >= 660.0 {
            let (side, main) = ui.lead(r, 216.0);
            let side = ui.at(side, 0.0, 200.0, side.y, side.h);
            self.draw_list(ui, ctx, side, list);
            main
        } else {
            let names: Vec<String> = list.iter().map(|t| read::title(t.1)).collect();
            let at = list.iter().position(|t| t.1 == self.suite).unwrap_or(0);
            let w = r.w.min(320.0);
            if let Some(i) = act::dropdown(ui, "suite", id("bench-test"), ui.at(r, 0.0, w, r.y, 28.0), &names, at) {
                self.choose(list[i].1);
            }
            r.pad(0.0, 38.0, 0.0, 0.0)
        };
        let y = self.draw_setup(ui, ctx, main, kind);
        self.draw_results(ui, ctx, Rect::new(main.x, y, main.w, (main.bottom() - y).max(120.0)));
    }
}

impl Benchmark {
    fn choose(&mut self, test: &str) {
        if self.suite != test {
            self.suite = test.into();
            self.error = None;
            self.shown = None;
            self.picked.clear();
        }
    }

    /// Show a run of the history, with the test it belongs to.
    pub(super) fn show_run(&mut self, ctx: &Ctx, i: usize) -> Option<()> {
        let test = read::test_of(self.history.get(i)?).to_string();
        let list = tests(kinds(ctx));
        if let Some(t) = list.iter().find(|t| t.1 == test) {
            self.suite = t.1.into();
            if self.source == Source::Builtin {
                self.source = Source::HuggingFace;
            }
        } else if test == "quick maths sample" && kinds(ctx) == Kinds::Llm {
            self.source = Source::Builtin;
            self.suite = "GSM8K".into();
        } else if test == "quick sample" && kinds(ctx) == Kinds::Llm {
            self.source = Source::Builtin;
            if !has_source(Kinds::Llm, &self.suite) {
                self.suite = "Custom multiple choice".into();
            }
        } else if test == "Serving" {
            self.suite = "Endpoint latency".into();
        } else {
            // A run of a test this kind of model does not have: it can still be read.
            self.suite = test;
        }
        self.shown = Some(i);
        self.samples_at(i);
        Some(())
    }

    fn draw_list(&mut self, ui: &mut Ui, ctx: &Ctx, r: Rect, list: &[(&'static str, &'static str)]) {
        let t = ui.theme.clone();
        let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        let mut chosen = None;
        let (suite, busy, history) = (self.suite.clone(), self.job.is_some(), &self.history);
        ui.scroll(id("bench-tests"), r, |ui, area| {
            let (mut y, mut group) = (area.y, "");
            for (g, name) in list {
                if *g != group {
                    y += if group.is_empty() { 0.0 } else { 8.0 };
                    group = g;
                    ui.label(ui.at(area, 10.0, area.w - 12.0, y, 18.0), &tr(g), 11.5, Font::Medium, t.muted);
                    y += 21.0;
                }
                let row = ui.at(area, 0.0, area.w - 8.0, y, 36.0);
                let on = suite == *name;
                let (kind, tint) = look_of(g, name, &t);
                // The last score of this model, where the main number is a share or a speed.
                let mut score = history.iter().rev().find(|r| r.model == model && read::test_of(r) == *name).and_then(short_score).unwrap_or_default();
                let label = read::title(name);
                if ui.text_width(&score, 11.5, Font::Bold) + ui.text_width(&label, 12.5, Font::Medium) + 58.0 > row.w {
                    score.clear();
                }
                modeldive_ui::audit::bind("suite");
                if stagecraft::card(ui, row, &label, kind, if busy && !on { t.muted } else { tint }, on, "") && !busy {
                    chosen = Some(*name);
                }
                ui.label_right(ui.at(row, 10.0, row.w - 20.0, y, 36.0), &score, 11.5, Font::Bold, t.ink2);
                y += 40.0;
            }
            y - area.y
        });
        if let Some(n) = chosen {
            self.choose(n);
        }
    }

    /// What the test is, its settings and the Run button; returns where the results start.
    fn draw_setup(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, kind: Kinds) -> f32 {
        let t = ui.theme.clone();
        let suite = self.suite.clone();
        let mut y = r.y;
        if r.w >= 440.0 {
            ui.label(ui.at(r, 0.0, r.w, y - 2.0, 24.0), &read::title(&suite), 16.0, Font::Bold, t.ink);
            y += 26.0;
        }
        let w = r.w.min(760.0);
        let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        let mut line = needs(kind, &suite, self.source, self.how_many(kind));
        if let Some(s) = read::estimate(&self.history, &model, self.test_key(), if counted(kind, &suite, self.source).is_some() { self.how_many(kind) } else { 0 }) {
            line = format!("{line} {}", trf("Takes {}.", &[&read::duration(s)]));
        }
        // One sentence of what it is; the rest when it is pointed at.
        let what = about(kind, &suite);
        let first = stagecraft::one_sentence(&what);
        let h = ui.paragraph(ui.at(r, 0.0, w, y, 20.0), &first, 13.0, Font::Regular, t.ink2);
        ui.tooltip(ui.at(r, 0.0, w, y, h), format!("{what}\n{line}"));
        y += h + 8.0;
        y = self.draw_settings(ui, ctx, r, y, kind);

        // Run, and what is happening.
        let run_w = ui.button_width(&tr("Run")).max(ui.button_width(&tr("Stop"))).max(96.0);
        let run_r = ui.at(r, 0.0, run_w, y, 30.0);
        let rest = ui.at(r, run_w + 14.0, (r.w - run_w - 14.0).max(40.0), y + 5.0, 20.0);
        if let Some(job) = &self.job {
            if act::button(ui, "stop", run_r, &tr("Stop"), ButtonKind::Normal) {
                job.progress.cancel();
            }
            let (k, msg) = job.progress.get();
            super::depth_parts::working(ui, rest, k, &msg);
            ui.state.animating = true;
        } else if self.start_requested {
            if act::button(ui, "stop", run_r, &tr("Stop"), ButtonKind::Normal) {
                self.start_requested = false;
            } else {
                self.start_requested = false;
                self.start(ctx);
            }
            if self.start_requested {
                let k = ctx.model.as_mut().map_or(0.0, |m| if let crate::opened::EngineState::Loading(k, _) = m.status_state() { k } else { 0.0 });
                super::depth_parts::working(ui, rest, k, &tr("Loading the model. The test starts by itself."));
                ui.state.animating = true;
            }
        } else {
            let can = ctx.model.is_some() || suite == "Endpoint latency";
            if act::button_enabled(ui, "start", run_r, &tr("Run"), ButtonKind::Primary, can) {
                self.start_requested = true;
            }
            if !can {
                ui.label(rest, &tr("Open a model first."), 12.5, Font::Regular, t.muted);
            } else if has_source(kind, &suite) {
                let p = ctx.settings.provider().clone();
                let label = trf("Also ask {} ({}) the same questions", &[&p.name, &cloud_model_name(&p)]);
                let lw = (ui.text_width(&label, 13.0, Font::Regular) + 36.0).min(rest.w);
                act::checkbox(ui, "suite", ui.at(r, run_w + 14.0, lw, y + 3.0, 24.0), &label, &mut self.with_cloud);
                // What the test needs, beside it where there is room.
                if rest.w - lw >= ui.text_width(&line, 12.0, Font::Regular) + 14.0 {
                    ui.label_right(ui.at(rest, lw + 10.0, rest.w - lw - 10.0, rest.y, 20.0), &line, 12.0, Font::Regular, t.muted);
                    line.clear();
                }
            }
            if !line.is_empty() {
                y += 34.0;
                y += ui.paragraph(ui.at(r, 0.0, w, y, 18.0), &line, 12.0, Font::Regular, t.muted) - 34.0;
            }
        }
        y += 40.0;
        if let Some(e) = self.error.clone() {
            y += super::depth_parts::warn(ui, ui.at(r, 0.0, w, y, 20.0), &e);
        }
        y
    }

    /// The settings of the chosen test, in columns; returns the next free y.
    fn draw_settings(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, mut y: f32, kind: Kinds) -> f32 {
        let t = ui.theme.clone();
        let suite = self.suite.clone();
        // Sliders side by side, as many as fit: (name, id, value, lowest, highest, step).
        fn sliders(ui: &mut Ui, r: Rect, y: f32, items: &mut [(&'static str, &'static str, &mut f32, f32, f32, f32)]) -> f32 {
            let t = ui.theme.clone();
            let across = ((r.w + 18.0) / 178.0).floor().clamp(1.0, 4.0) as usize;
            let w = ((r.w.min(800.0) - 18.0 * (across - 1) as f32) / across as f32).min(210.0);
            for (i, (label, wid, v, lo, hi, step)) in items.iter_mut().enumerate() {
                let c = ui.at(r, (i % across) as f32 * (w + 18.0), w, y + (i / across) as f32 * 46.0, 42.0);
                ui.label(ui.at(c, 0.0, c.w - 46.0, c.y, 18.0), &tr(label), 12.0, Font::Regular, t.ink2);
                act::slider(ui, "suite", id(wid), ui.at(c, 0.0, c.w, c.y + 19.0, 20.0), v, *lo, *hi);
                **v = ((**v / *step).round() * *step).clamp(*lo, *hi);
                ui.label_right(ui.at(c, 0.0, c.w, c.y, 18.0), &read::few_or_whole(f64::from(**v)), 12.0, Font::Medium, t.ink);
            }
            y + items.len().div_ceil(across) as f32 * 46.0 + 4.0
        }
        // A file with its button; `folder` asks for a folder.
        let file_row = |ui: &mut Ui, y: f32, path: &str, none: &str| -> bool {
            let label = tr("Choose…");
            let bw = ui.button_width(&label);
            let hit = act::button(ui, "suite", ui.at(r, 0.0, bw, y, 28.0), &label, ButtonKind::Normal);
            let name = std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| none.to_string());
            let at = ui.at(r, bw + 12.0, (r.w - bw - 12.0).max(40.0), y, 28.0);
            ui.label(at, &name, 12.5, Font::Regular, if path.is_empty() { t.muted } else { t.ink });
            if !path.is_empty() {
                ui.tooltip(at, path.to_string());
            }
            hit
        };
        match suite.as_str() {
            "Speed" => {
                let mut y = sliders(ui, r, y, &mut [(mark("Tokens to read"), "b-pp", &mut self.pp, 16.0, 4096.0, 16.0), (mark("Tokens to write"), "b-tg", &mut self.tg, 0.0, 512.0, 8.0), (mark("Times"), "b-reps", &mut self.reps, 1.0, 10.0, 1.0), (mark("Already in the context"), "b-depth", &mut self.depth, 0.0, 8192.0, 256.0)]);
                let window = ctx.model.as_mut().and_then(|m| m.engine().map(|e| e.model.max_positions)).unwrap_or(0);
                let asked = (self.pp + self.tg + self.depth) as usize;
                if window > 0 && asked > window {
                    y += ui.paragraph(ui.at(r, 0.0, r.w.min(760.0), y, 18.0), &trf("This model holds {} tokens at once, so the test is made smaller to fit.", &[&window]), 12.0, Font::Regular, t.ink2) + 8.0;
                }
                return y;
            }
            "Speed by length" => return sliders(ui, r, y, &mut [(mark("Longest context"), "b-long", &mut self.longest, 64.0, 32768.0, 64.0), (mark("Times"), "b-reps", &mut self.reps, 1.0, 10.0, 1.0)]),
            "Perplexity" => {
                act::text_area(ui, "suite", id("b-text"), ui.at(r, 0.0, r.w.min(760.0), y, 72.0), &mut self.text, &tr("Paste the text to score"));
                return y + 82.0;
            }
            "Endpoint latency" => {
                let p = ctx.settings.provider().clone();
                let model = if p.model.is_empty() { tr("no model set") } else { p.model.clone() };
                y += ui.paragraph(ui.at(r, 0.0, r.w.min(760.0), y, 20.0), &trf("Asks {} ({}). Another one can be chosen in Settings, under Assistant.", &[&crate::lang::tr_dyn(&p.name), &model]), 12.5, Font::Regular, t.ink2) + 6.0;
                act::text_field(ui, "suite", id("b-sprompt"), ui.at(r, 0.0, r.w.min(760.0), y, 28.0), &mut self.serve_prompt, &tr("What to ask"));
                y += 36.0;
                return sliders(ui, r, y, &mut [(mark("Requests"), "b-req", &mut self.requests, 1.0, 200.0, 1.0), (mark("At the same time"), "b-conc", &mut self.concurrency, 1.0, 32.0, 1.0), (mark("Longest answer"), "b-maxt", &mut self.max_tokens, 16.0, 1024.0, 16.0)]);
            }
            "Labelled table" | "Noise" => {
                if self.table_file.is_empty() {
                    if let Some(Runner::Ready(n)) = ctx.model.as_mut().map(|m| m.network()) {
                        if crate::bench_net::practice_fits(&n) {
                            self.table_file = crate::practice_data::path("flowers.csv").map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
                        }
                    }
                }
                if file_row(ui, y, &self.table_file, &tr("A CSV or JSON table with the network's columns and the right answer")) {
                    self.choosing = Some(Pick::Table);
                    modeldive_ui::request_open(false);
                }
                y += 36.0;
            }
            crate::bench_image::FOLDER => {
                if file_row(ui, y, &self.pictures, &tr("No folder chosen")) {
                    self.choosing = Some(Pick::Pictures);
                    modeldive_ui::request_open(true);
                }
                y += 36.0;
            }
            "CLAP score" => {
                if file_row(ui, y, &self.clap, &tr("No CLAP model chosen, for example laion/clap-htsat-unfused")) {
                    self.choosing = Some(Pick::Clap);
                    modeldive_ui::request_open(true);
                }
                y += 36.0;
                return sliders(ui, r, y, &mut [(mark("Prompts"), "b-n", &mut self.samples, 1.0, 10.0, 1.0), (mark("Seconds of music"), "b-clap-secs", &mut self.clap_seconds, 0.5, 10.0, 0.5)]);
            }
            _ if has_source(kind, &suite) => {
                let known = bench::task(&suite).is_some();
                let opts: &[&'static str] = if known { &[mark("Hugging Face"), mark("My file"), mark("Quick sample")] } else { &[mark("My file"), mark("Quick sample")] };
                let of = |i: usize| [Source::HuggingFace, Source::File, Source::Builtin][i + usize::from(!known)];
                if !known && self.source == Source::HuggingFace {
                    self.source = Source::File;
                }
                let at = (0..opts.len()).position(|i| of(i) == self.source).unwrap_or(0);
                let words: Vec<String> = opts.iter().map(|o| tr(o)).collect();
                let words: Vec<&str> = words.iter().map(String::as_str).collect();
                let w = super::segmented_width(ui, opts).min(r.w);
                let one = r.w - w >= 240.0 && self.source != Source::File && !bench::task(&suite).is_some_and(|t| t.generative) && counted(kind, &suite, self.source).is_some();
                if let Some(i) = act::tabs(ui, "suite", ui.at(r, 0.0, w, y + if one { 7.0 } else { 0.0 }, 28.0), &words, at) {
                    self.source = of(i);
                    self.shown = None;
                }
                if let Some((name, lo, hi)) = counted(kind, &suite, self.source).filter(|_| one) {
                    let step = if hi >= 1000.0 { 10.0 } else { 1.0 };
                    self.samples = self.samples.clamp(lo, hi);
                    return sliders(ui, ui.at(r, w + 20.0, r.w - w - 20.0, y, 42.0), y, &mut [(name, "b-n", &mut self.samples, lo, hi, step)]);
                }
                y += 36.0;
                if self.source == Source::File {
                    if file_row(ui, y, &self.file, &tr("No file chosen. JSON lines, JSON or CSV with question, choices and answer.")) {
                        self.choosing = Some(Pick::Questions);
                        modeldive_ui::request_open(false);
                    }
                    y += 36.0;
                }
                if bench::task(&suite).is_some_and(|t| t.generative) {
                    y = sliders(ui, r, y, &mut [(mark("Longest answer"), "b-maxt", &mut self.max_tokens, 64.0, 1024.0, 32.0)]);
                }
            }
            _ => {}
        }
        if let Some((name, lo, hi)) = counted(kind, &suite, self.source) {
            let step = if hi >= 1000.0 { 10.0 } else { 1.0 };
            self.samples = self.samples.clamp(lo, hi);
            y = sliders(ui, r, y, &mut [(name, "b-n", &mut self.samples, lo, hi, step)]);
        }
        if kind == Kinds::Diffusion {
            y = self.sd.draw(ui, r, y, (r.w * 0.3).clamp(90.0, 150.0), suite == "CLIP score");
        }
        y
    }

    /// Run `f` on its own thread, sending each question and the finished run.
    fn spawn(&mut self, model: String, f: impl FnOnce(&Progress, &dyn Fn(&Sample)) -> Result<Run, String> + Send + 'static) {
        self.job = Some(
            Stream::spawn_model(
                move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match f(p, &each) {
                        Ok(mut run) => {
                            if !model.is_empty() {
                                run.model = model;
                            }
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                },
                Event::Failed,
            )
            .named(&tr("Benchmark")),
        );
    }

    fn start(&mut self, ctx: &mut Ctx) {
        self.error = None;
        self.live.clear();
        self.job_runs.clear();
        self.shown = None;
        self.tab = if matches!(self.tab, 1 | 3) { 0 } else { self.tab };
        let kind = kinds(ctx);
        let suite = self.suite.clone();
        let name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        let n = self.how_many(kind);
        self.expected = if counted(kind, &suite, self.source).is_some() && n <= 2000 { n } else { 0 };
        if suite == "Endpoint latency" {
            let p = ctx.settings.provider().clone();
            let key = p.key(&ctx.settings);
            let cfg = bench::ServeConfig { requests: self.requests as usize, concurrency: self.concurrency as usize, max_tokens: self.max_tokens as usize, prompt: self.serve_prompt.clone() };
            return self.spawn(String::new(), move |p2, _| bench::serving(&p, &key, &cfg, p2));
        }
        // A model on Hugging Face run by hosted inference: the question suites go to the hosted
        // provider only (nothing loads here).
        if hosted(ctx) {
            if !has_source(Kinds::Llm, &suite) {
                self.error = Some(tr("This model runs on Hugging Face, so only the tests with questions and Endpoint latency work here. This one needs the weights on this computer."));
                return;
            }
            let provider = ctx.settings.provider().clone();
            let key = provider.key(&ctx.settings);
            let (source, file) = (self.source, self.file.clone());
            return self.spawn(String::new(), move |p, each| cloud_suite(&provider, &key, &suite, source, n, &file, p, each));
        }
        let prep = prep_of(ctx);
        let loras = loaded_loras(ctx);
        let Some(m) = ctx.model.as_mut() else {
            self.error = Some(tr("Open a model first."));
            return;
        };
        // The runner when it is ready; else wait for it, or say why it cannot run.
        macro_rules! ready {
            ($r:expr) => {
                match $r {
                    Runner::Ready(x) => x,
                    Runner::Loading(..) => {
                        self.start_requested = true;
                        return;
                    }
                    Runner::Failed(e) => {
                        self.error = Some(e);
                        return;
                    }
                }
            };
        }
        match kind {
            Kinds::Diffusion => {
                let pipe = ready!(m.diffusion(&loras));
                let settings = self.sd.settings(loras);
                self.spawn(name, move |p, each| crate::bench_sd::run(&pipe, &suite, n, &settings, p, each));
            }
            Kinds::Ts => {
                let x = ready!(m.forecaster());
                self.spawn(name, move |p, each| crate::bench_ts::run(&x, &suite, n, p, each));
            }
            Kinds::Gen => {
                let x = ready!(m.generative());
                self.spawn(name, move |p, each| crate::bench_gen::run(&x, &suite, n, p, each));
            }
            Kinds::Rec => {
                let x = ready!(m.rec());
                self.spawn(name, move |p, each| crate::bench_rec::run(&x, &suite, n, p, each));
            }
            Kinds::Gnn => {
                let x = ready!(m.gnn());
                self.spawn(name, move |p, each| crate::bench_gnn::run(&x, &suite, n, p, each));
            }
            Kinds::Rl => {
                let x = ready!(m.policy());
                self.spawn(name, move |p, each| crate::bench_rl::run(&x, &suite, n, p, each));
            }
            Kinds::Net => {
                let x = ready!(m.network());
                if self.table_file.is_empty() && crate::bench_net::practice_fits(&x) {
                    self.table_file = crate::practice_data::path("flowers.csv").map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
                }
                let path = self.table_file.clone();
                self.spawn(name, move |p, each| crate::bench_net::run(&x, prep.as_ref(), &suite, &path, n, p, each));
            }
            Kinds::Music | Kinds::Speech => {
                let x = ready!(m.audio());
                let settings = crate::bench_sound::Settings { clap: self.clap.clone(), seconds: self.clap_seconds };
                self.spawn(name, move |p, each| crate::bench_sound::run(&x, &suite, n, &settings, p, each));
            }
            Kinds::Audio | Kinds::Ear | Kinds::Hum => {
                let x = if m.audio_runner_kind().is_some() { crate::bench_audio::Model::Other(ready!(m.audio())) } else { crate::bench_audio::Model::Whisper(ready!(m.listener())) };
                self.spawn(name, move |p, each| crate::bench_audio::run(&x, &suite, n, p, each));
            }
            Kinds::Vlm => {
                let x = ready!(m.vlm());
                self.spawn(name, move |p, each| crate::bench_vqa::run(&x, &suite, n, p, each));
            }
            Kinds::Clip => {
                let x = ready!(m.clip());
                let path = self.pictures.clone();
                self.spawn(name, move |p, each| if suite == crate::bench_image::FOLDER { crate::bench_image::run_folder(Some(&x), None, &path, n, p, each) } else { crate::bench_image::run_clip(&x, &suite, n, p, each) });
            }
            Kinds::Vit => {
                let x = ready!(m.vit());
                let path = self.pictures.clone();
                self.spawn(name, move |p, each| if suite == crate::bench_image::FOLDER { crate::bench_image::run_folder(None, Some(&x), &path, n, p, each) } else { crate::bench_image::run_vit(&x, &suite, n, p, each) });
            }
            Kinds::T2t => {
                let x = ready!(m.translator());
                self.spawn(name, move |p, each| crate::bench_t2t::run(&x, &suite, n, p, each));
            }
            Kinds::Encoder => {
                let x = ready!(m.encoder());
                self.spawn(name, move |p, each| crate::bench_encoder::run(&x, &suite, n, p, each));
            }
            Kinds::Llm => {
                let Some(engine) = m.engine() else {
                    match m.engine_state() {
                        crate::opened::EngineState::Failed(e) => self.error = Some(e),
                        _ => self.start_requested = true,
                    }
                    return;
                };
                let set = Settings { source: self.source, n, file: self.file.clone(), speed: bench::SpeedConfig { prompt: self.pp as usize, generate: self.tg as usize, repetitions: self.reps as usize, depth: self.depth as usize }, longest: self.longest as usize, text: self.text.clone(), max_tokens: self.max_tokens as usize };
                let cloud = (self.with_cloud && has_source(kind, &suite)).then(|| {
                    let p = ctx.settings.provider().clone();
                    let key = p.key(&ctx.settings);
                    (p, key)
                });
                let Some((provider, key)) = cloud else { return self.spawn(name, move |p, each| run_suite(&engine, &suite, &set, p, each)) };
                self.job = Some(
                    Stream::spawn_model(move |send, p| {
                        let each = |s: &Sample| {
                            send(Event::Sample(s.clone()));
                        };
                        match run_suite(&engine, &suite, &set, p, &each) {
                            Ok(mut run) => {
                                run.model = name;
                                send(Event::Done(run));
                            }
                            Err(e) => {
                                send(Event::Failed(e));
                                return;
                            }
                        }
                        send(Event::ClearLive);
                        match cloud_suite(&provider, &key, &suite, set.source, n, &set.file, p, &each) {
                            Ok(run) => send(Event::Done(run)),
                            Err(e) => send(Event::Failed(e)),
                        };
                    }, Event::Failed)
                    .named(&tr("Benchmark")),
                );
            }
        }
    }

    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(job) = self.job.as_mut() else { return };
        job.pump();
        let open = job.open;
        for ev in std::mem::take(&mut job.items) {
            match ev {
                Event::ClearLive => self.live.clear(),
                Event::Sample(s) => {
                    self.live.push(s);
                    // Live score with a 95% Wilson interval, recorded per question (6p).
                    let n = self.live.len();
                    let k = self.live.iter().filter(|x| x.correct).count();
                    let (low, high) = modeldive_analysis::probe_fit::wilson(k, n);
                    let mean = self.live.iter().map(|x| x.score).sum::<f64>() / n as f64;
                    let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
                    let note = self.live.last().map(|x| x.prompt.chars().take(60).collect::<String>()).unwrap_or_default();
                    crate::recordings::push("Benchmark", "questions", &model, n, -1.0, &note, &[("accuracy", k as f64 / n as f64), ("low", low), ("high", high), ("score", mean)]);
                }
                Event::Done(run) => {
                    crate::recordings::finish("Benchmark");
                    bench::append_history(&run);
                    read::keep_samples(&run);
                    // Also in the shared results store, where every kind of run is kept.
                    let mut rec = crate::results::Record::new("benchmark", &run.model, &format!("{} · {}", run.suite, run.task), run.metrics.iter().map(|m| (m.name.clone(), m.value)).collect());
                    rec.detail = run.to_json();
                    crate::results::append(&rec);
                    ctx.ws.last_result = Some((rec.kind.clone(), rec.id.clone()));
                    let idx = self.history.len();
                    self.history.push(run);
                    self.job_runs.push(idx);
                    self.shown = Some(idx);
                    self.picked.clear();
                    if self.job_runs.len() >= 2 {
                        self.picked = self.job_runs.clone();
                        self.tab = 1;
                    }
                }
                Event::Failed(e) => {
                    crate::recordings::finish("Benchmark");
                    self.error = (e != "stopped").then_some(e)
                }
            }
        }
        if !open {
            self.job = None;
        }
    }

    /// Look the model up on public leaderboards.
    pub(super) fn look_up(&mut self, ctx: &Ctx) {
        let name = self.current(ctx).map(|i| self.history[i].model.clone()).or_else(|| ctx.model.as_ref().map(|m| m.name())).unwrap_or_default();
        let q = name.split('/').next_back().unwrap_or(&name).to_string();
        self.board = Some(Job::spawn(move |_| bench::leaderboard(&q)).named(&tr("Leaderboard")));
    }
}

/// The sign and colour of a test's card.
fn look_of(group: &str, test: &str, t: &modeldive_ui::Theme) -> (Sign, modeldive_ui::Color) {
    match group {
        "Speed" | "Service" => (if test == "Speed by length" { Sign::Curve } else { Sign::Reads }, t.palette[1]),
        "Maths" => (Sign::Table, t.palette[2]),
        "Knowledge and reasoning" => {
            let kind = match test {
                "HellaSwag" => Sign::Chain,
                "PIQA" => Sign::Tube,
                "WinoGrande" => Sign::States,
                "BoolQ" => Sign::Dots,
                "TruthfulQA MC1" => Sign::Orbit,
                "Custom multiple choice" => Sign::Letters,
                "ARC-Challenge" | "ARC-Easy" => Sign::Table,
                _ => Sign::Tree,
            };
            (kind, t.palette[3])
        }
        _ => (if test == "Perplexity" { Sign::Letters } else { Sign::Dots }, t.series),
    }
}

fn short_score(run: &Run) -> Option<String> {
    let m = read::main_metric(run)?;
    Some(match m.unit.as_str() {
        "%" => format!("{:.0}%", m.value),
        "tok/s" | "/s" => trf("{} a second", &[&read::few_or_whole(if m.value >= 10.0 { m.value.round() } else { m.value })]),
        _ => read::few(m.value),
    })
}

/// The settings of the language model tests.
struct Settings {
    source: Source,
    n: usize,
    file: String,
    speed: bench::SpeedConfig,
    longest: usize,
    text: String,
    max_tokens: usize,
}

const CLOUD_LETTERS: [&str; 10] = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"];

struct CloudReply {
    text: String,
    usage: crate::assistant::Usage,
    ms: f64,
}

fn cloud_model_name(p: &crate::settings::Provider) -> String {
    if p.model.is_empty() && p.kind == crate::settings::ApiKind::Anthropic {
        "claude-sonnet-5-6".to_string()
    } else {
        p.model.clone()
    }
}

/// One cloud benchmark question: Anthropic Messages API (2026-10-21, omitting deprecated
/// `temperature`) or OpenAI-compatible Chat Completions, returning answer text, token usage and
/// per-question latency.
fn cloud_remote_answer(p: &crate::settings::Provider, key: &str, prompt: &str, max_tokens: usize) -> Result<CloudReply, String> {
    use crate::settings::ApiKind;
    use modeldive_core::obj;
    if matches!(p.kind, ApiKind::Local | ApiKind::Cli) {
        return Err(tr("Pick a cloud or local endpoint in the assistant's providers first."));
    }
    let model = cloud_model_name(p);
    if model.is_empty() {
        return Err(trf("Set a model name for {} first (Settings → Assistant).", &[&p.name]));
    }
    let local = ["http://localhost", "http://127.0.0.1", "http://[::1]"].iter().any(|h| p.base_url.starts_with(h));
    if !local && (modeldive_core::remote::offline() || std::env::var_os("MODELDIVE_OFFLINE").is_some()) {
        return Err(trf("Working offline: {} was not asked. Turn off offline mode, or use the open model or a server on this computer.", &[&p.name]));
    }
    let messages = Json::Array(vec![obj! { "role" => "user", "content" => prompt }]);
    let mut req = match p.kind {
        ApiKind::Anthropic => {
            // Anthropic API 2026-10-21 and Claude 5.5 models reject `temperature`, so omit it.
            let body = obj! { "model" => model, "max_tokens" => max_tokens as i64, "messages" => messages };
            let url = format!("{}/messages", p.base_url.trim_end_matches('/'));
            crate::net::Request::post(&url, body.to_compact())
                .header("x-api-key", key)
                .header("anthropic-version", crate::assistant::ANTHROPIC_VERSION)
        }
        _ => {
            let body = obj! { "model" => model, "max_tokens" => max_tokens as i64, "temperature" => 0.0, "messages" => messages };
            let url = format!("{}/chat/completions", p.base_url.trim_end_matches('/'));
            let mut r = crate::net::Request::post(&url, body.to_compact());
            if !key.is_empty() {
                r = r.header("Authorization", &format!("Bearer {key}"));
            }
            r
        }
    };
    req.headers.retain(|h| !h.0.is_empty());
    let t0 = std::time::Instant::now();
    let (code, text) = crate::net::send(&req)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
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
    let mut usage = crate::assistant::Usage { requests: 1, ..Default::default() };
    if let Some(u) = j.get("usage") {
        if p.kind == ApiKind::Anthropic {
            usage.input = u.get("input_tokens").and_then(Json::as_i64).unwrap_or(0);
            usage.output = u.get("output_tokens").and_then(Json::as_i64).unwrap_or(0);
            usage.cache_write = u.get("cache_creation_input_tokens").and_then(Json::as_i64).unwrap_or(0);
            usage.cache_read = u.get("cache_read_input_tokens").and_then(Json::as_i64).unwrap_or(0);
        } else {
            let prompt = u.get("prompt_tokens").and_then(Json::as_i64).unwrap_or(0);
            let cached = u.at(&["prompt_tokens_details", "cached_tokens"]).and_then(Json::as_i64).unwrap_or(0);
            usage.input = (prompt - cached).max(0);
            usage.cache_read = cached;
            usage.output = u.get("completion_tokens").and_then(Json::as_i64).unwrap_or(0);
        }
    }
    Ok(CloudReply { text: answer, usage, ms })
}

fn mean_sd(xs: &[f64]) -> (f64, Option<f64>) {
    if xs.is_empty() {
        return (0.0, None);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let sd = if xs.len() > 1 {
        Some((xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt())
    } else {
        None
    };
    (mean, sd)
}

fn cloud_metrics(acc_name: &str, right: usize, n: usize, latencies_ms: &[f64], usage: &crate::assistant::Usage, model: &str) -> (Vec<bench::Metric>, String) {
    let nf = n.max(1) as f64;
    let a = right as f64 / nf;
    let se = if n > 1 { Some((a * (1.0 - a) / (nf - 1.0)).sqrt() * 100.0) } else { None };
    let mut metrics = vec![bench::Metric::new(acc_name, a * 100.0, se, "%")];
    let (lat_mean, lat_sd) = mean_sd(latencies_ms);
    if !latencies_ms.is_empty() {
        metrics.push(bench::Metric::new("latency", lat_mean, lat_sd, "ms"));
    }
    let total_in = usage.input + usage.cache_write + usage.cache_read;
    let total_tok = total_in + usage.output;
    if total_tok > 0 {
        metrics.push(bench::Metric::new("tokens", total_tok as f64, None, ""));
    }
    let mut extra = String::new();
    if total_tok > 0 {
        extra.push_str(&format!(" · {total_in} in / {} out", usage.output));
    }
    if let Some(cost) = usage.cost(model) {
        if total_tok > 0 {
            metrics.push(bench::Metric::new("cost", cost, None, "USD"));
            extra.push_str(&format!(" · ≈ ${cost:.4}"));
        }
    }
    (metrics, extra)
}

fn cloud_multiple_choice_tracked(p: &crate::settings::Provider, key: &str, task: &str, items: &[bench::Item], progress: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let model = cloud_model_name(p);
    let mut right = 0;
    let mut samples = Vec::new();
    let mut latencies = Vec::new();
    let mut usage = crate::assistant::Usage::default();
    for (i, item) in items.iter().enumerate() {
        if progress.cancelled() {
            break;
        }
        progress.set(i as f32 / items.len().max(1) as f32, trf("{}: question {} of {} · {} right so far", &[&p.name, &(i + 1), &items.len(), &right]));
        let mut prompt = format!("{}\n", item.question.trim());
        for (k, c) in item.choices.iter().enumerate() {
            prompt.push_str(&format!("{}. {}\n", CLOUD_LETTERS[k.min(9)], c.continuation.trim()));
        }
        prompt.push_str("Answer with the letter only.");
        let reply = cloud_remote_answer(p, key, &prompt, 16)?;
        latencies.push(reply.ms);
        usage.requests += reply.usage.requests;
        usage.input += reply.usage.input;
        usage.output += reply.usage.output;
        usage.cache_write += reply.usage.cache_write;
        usage.cache_read += reply.usage.cache_read;
        let letter = reply.text.trim().chars().find(|c| c.is_ascii_alphabetic()).map(|c| c.to_ascii_uppercase().to_string()).unwrap_or_default();
        let got = CLOUD_LETTERS.iter().position(|l| *l == letter);
        let ok = got == Some(item.gold);
        right += ok as usize;
        let sample = Sample {
            prompt: item.question.chars().take(300).collect(),
            expected: item.choices[item.gold].continuation.trim().to_string(),
            got: got.map(|g| item.choices[g].continuation.trim().to_string()).unwrap_or(reply.text.chars().take(60).collect()),
            correct: ok,
            score: reply.ms,
        };
        each(&sample);
        samples.push(sample);
    }
    let (metrics, extra) = cloud_metrics("acc", right, samples.len(), &latencies, &usage, &model);
    Ok(Run {
        suite: "Multiple choice".into(),
        task: task.into(),
        model: format!("{model} ({})", p.name),
        when: bench::now_string(),
        config: format!("n={} letter answer{extra}", samples.len()),
        metrics,
        samples,
        seconds: started.elapsed().as_secs_f64(),
    })
}

fn cloud_exact_match_tracked(p: &crate::settings::Provider, key: &str, task: &str, items: &[bench::GenItem], progress: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let started = std::time::Instant::now();
    let model = cloud_model_name(p);
    let mut right = 0;
    let mut samples = Vec::new();
    let mut latencies = Vec::new();
    let mut usage = crate::assistant::Usage::default();
    for (i, item) in items.iter().enumerate() {
        if progress.cancelled() {
            break;
        }
        progress.set(i as f32 / items.len().max(1) as f32, trf("{}: problem {} of {}", &[&p.name, &(i + 1), &items.len()]));
        let ask = format!("{}\nWork it out step by step, then end with \"The answer is N.\"", item.question);
        let reply = cloud_remote_answer(p, key, &ask, 512)?;
        latencies.push(reply.ms);
        usage.requests += reply.usage.requests;
        usage.input += reply.usage.input;
        usage.output += reply.usage.output;
        usage.cache_write += reply.usage.cache_write;
        usage.cache_read += reply.usage.cache_read;
        let got = reply.text.rsplit("answer is").next().and_then(bench::last_number).or_else(|| bench::last_number(&reply.text)).unwrap_or_default();
        let ok = got == item.answer.trim_end_matches(".0");
        right += ok as usize;
        let sample = Sample { prompt: item.question.chars().take(300).collect(), expected: item.answer.clone(), got, correct: ok, score: reply.ms };
        each(&sample);
        samples.push(sample);
    }
    let (metrics, extra) = cloud_metrics("exact match", right, samples.len(), &latencies, &usage, &model);
    Ok(Run {
        suite: "Exact match".into(),
        task: task.into(),
        model: format!("{model} ({})", p.name),
        when: bench::now_string(),
        config: format!("n={}{extra}", samples.len()),
        metrics,
        samples,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[allow(clippy::too_many_arguments)]
fn cloud_suite(provider: &crate::settings::Provider, key: &str, suite: &str, source: Source, n: usize, file: &str, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let task = bench::task(suite);
    let rows: Option<Vec<Json>> = match source {
        Source::HuggingFace => {
            let tk = task.ok_or(&tr("This suite reads files only."))?;
            Some(bench::fetch_rows(tk.dataset, tk.config, tk.split, n, p)?)
        }
        Source::File => {
            let mut r = bench::read_rows(file)?;
            r.truncate(n);
            Some(r)
        }
        Source::Builtin => None,
    };
    if task.is_some_and(|t| t.generative) {
        let mut items: Vec<bench::GenItem> = rows.map(|r| r.iter().filter_map(bench::read_gen_item).collect()).unwrap_or_else(bench::builtin_gen_items);
        if source == Source::Builtin && n > 0 && n < items.len() {
            items.truncate(n);
        }
        cloud_exact_match_tracked(provider, key, if source == Source::Builtin { "quick maths sample" } else { suite }, &items, p, each)
    } else {
        let name = task.map(|t| t.name).unwrap_or("custom");
        let mut items: Vec<bench::Item> = rows.map(|r| r.iter().filter_map(|row| bench::read_item(name, row)).collect()).unwrap_or_else(bench::builtin_items);
        if source == Source::Builtin && n > 0 && n < items.len() {
            items.truncate(n);
        }
        cloud_multiple_choice_tracked(provider, key, if source == Source::Builtin { "quick sample" } else { suite }, &items, p, each)
    }
}

fn run_suite(engine: &Arc<Engine>, suite: &str, set: &Settings, p: &Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    let (source, n, file) = (set.source, set.n, set.file.as_str());
    match suite {
        "Speed" => bench::speed(engine, &set.speed, p),
        "Speed by length" => bench::speed_by_length(engine, set.longest, set.speed.repetitions, p),
        "Perplexity" => bench::perplexity(engine, &set.text, 512, p),
        "Practice quiz" => {
            let mut items = bench::practice_quiz()?;
            items.truncate(n.max(5));
            bench::multiple_choice(engine, suite, &items, p, each)
        }
        _ => {
            let task = bench::task(suite);
            let rows: Option<Vec<Json>> = match source {
                Source::HuggingFace => {
                    let tk = task.ok_or(&tr("This suite reads files only."))?;
                    Some(bench::fetch_rows(tk.dataset, tk.config, tk.split, n, p)?)
                }
                Source::File => {
                    if file.is_empty() {
                        return Err(tr("Choose a file first."));
                    }
                    let mut r = bench::read_rows(file)?;
                    r.truncate(n);
                    Some(r)
                }
                Source::Builtin => None,
            };
            if task.is_some_and(|t| t.generative) {
                let mut items = match rows {
                    Some(r) => r.iter().filter_map(bench::read_gen_item).collect(),
                    None => bench::builtin_gen_items(),
                };
                if source == Source::Builtin && n > 0 && n < items.len() {
                    items.truncate(n);
                }
                if items.is_empty() {
                    return Err(tr("No usable problems were found (expected question and answer fields)."));
                }
                bench::exact_match(engine, if source == Source::Builtin { "quick maths sample" } else { suite }, &items, set.max_tokens, p, each)
            } else {
                let name = task.map(|t| t.name).unwrap_or("custom");
                let mut items: Vec<bench::Item> = match rows {
                    Some(r) => r.iter().filter_map(|row| bench::read_item(name, row)).collect(),
                    None => bench::builtin_items(),
                };
                if source == Source::Builtin && n > 0 && n < items.len() {
                    items.truncate(n);
                }
                if items.is_empty() {
                    return Err(tr("No usable questions were found. Expected fields like question, choices and answer."));
                }
                bench::multiple_choice(engine, if source == Source::Builtin { "quick sample" } else { suite }, &items, p, each)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{ApiKind, Provider};
    use modeldive_core::obj;

    #[test]
    fn anthropic_cloud_comparison_omits_temperature_and_tracks_metrics() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, String)>::new()));
        let seen_srv = seen.clone();
        let items: Vec<bench::Item> = bench::builtin_items().into_iter().take(2).collect();
        let gold_letters: Vec<&'static str> = items.iter().map(|i| CLOUD_LETTERS[i.gold]).collect();
        std::thread::spawn(move || {
            for (idx, conn) in listener.incoming().take(2).enumerate() {
                let Ok(mut s) = conn else { continue };
                let Ok(req) = crate::server::http::read_request(&mut s, crate::server::http::LIMITS) else { continue };
                let ver = req.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("anthropic-version")).map(|(_, v)| v.clone()).unwrap_or_default();
                let body = String::from_utf8_lossy(&req.body).into_owned();
                seen_srv.lock().unwrap().push((ver, body));
                let reply = obj! {
                    "content" => Json::Array(vec![obj! { "type" => "text", "text" => gold_letters[idx] }]),
                    "usage" => obj! { "input_tokens" => 40i64, "output_tokens" => 3i64, "cache_creation_input_tokens" => 0i64, "cache_read_input_tokens" => 0i64 },
                };
                crate::server::http::respond(&mut s, 200, "application/json", &[], reply.to_compact().as_bytes());
            }
        });
        let p = Provider { name: "Anthropic".into(), kind: ApiKind::Anthropic, base_url: format!("http://127.0.0.1:{port}/v1"), model: "claude-sonnet-5-5".into(), needs_key: true };
        let run = cloud_multiple_choice_tracked(&p, "test-key", "quick sample", &items, &Progress::default(), &|_| {}).expect("cloud mc");
        assert_eq!(run.samples.len(), 2);
        assert!(run.samples.iter().all(|s| s.correct));
        assert_eq!(run.metrics[0].name, "acc");
        assert!((run.metrics[0].value - 100.0).abs() < 1e-6);
        assert!(run.metrics.iter().any(|m| m.name == "latency" && m.unit == "ms"));
        assert!(run.metrics.iter().any(|m| m.name == "tokens" && (m.value - 86.0).abs() < 1e-6));
        assert!(run.metrics.iter().any(|m| m.name == "cost" && m.unit == "USD" && m.value > 0.0));
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        for (ver, body) in seen.iter() {
            assert_eq!(ver, crate::assistant::ANTHROPIC_VERSION);
            let j = Json::parse(body).unwrap();
            assert!(j.get("temperature").is_none(), "Anthropic 2026-10-21 / Claude 5.5 must not send temperature: {body}");
        }
    }

    #[test]
    fn suite_action_toggles_cloud_and_n() {
        let mut b = Benchmark::default();
        let mut ctx = Ctx::new(crate::settings::Settings::default(), Vec::new());
        let msg = b.act(&mut ctx, "suite", &obj! { "name" => "MMLU", "source" => "sample", "n" => 3, "cloud" => true });
        assert_eq!(msg.as_deref(), Some("Chose MMLU"));
        assert_eq!(b.suite, "MMLU");
        assert_eq!(b.samples as usize, 3);
        assert!(b.with_cloud);
    }
}
