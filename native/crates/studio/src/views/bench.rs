//! Benchmark: run standard tests on the open model and keep the results.

use crate::lang::{mark, tr, trf};
use std::sync::Arc;

use modeldive_core::Json;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::View;
use crate::bench::{self, Run, Sample};
use crate::jobs::{Job, Stream};
use crate::{Ctx, Engine};

enum Event {
    Sample(Sample),
    ClearLive,
    Done(Run),
    Failed(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Builtin,
    HuggingFace,
    File,
}

pub struct Benchmark {
    suite: String,
    source: Source,
    samples: f32,
    env_ran: bool,
    file: String,
    // Speed.
    pp: f32,
    tg: f32,
    reps: f32,
    depth: f32,
    // Perplexity.
    text: String,
    // Serving.
    requests: f32,
    concurrency: f32,
    serve_prompt: String,
    max_tokens: f32,
    job: Option<Stream<Event>>,
    live: Vec<Sample>,
    last: Option<Run>,
    error: Option<String>,
    history: Vec<Run>,
    table: crate::components::table::Table,
    choosing: bool,
    export_kind: usize,
    /// Also run the same questions through the assistant's endpoint.
    with_cloud: bool,
    /// History rows picked for a side-by-side chart.
    picked: Vec<usize>,
    /// History indices written by the active job (auto-picked together when local + cloud finish).
    job_runs: Vec<usize>,
    board: Option<Job<Vec<bench::Board>>>,
    board_rows: Vec<bench::Board>,
    /// Start on the next frame (asked for by `act`).
    start_requested: bool,
    /// Image generation settings (sampler, steps, size, companion CLIP model).
    sd: super::bench_sd_ui::SdBench,
    /// MusicGen CLAP score: the companion CLAP folder, clip length, and the file picker flag.
    clap: String,
    clap_seconds: f32,
    choosing_clap: bool,
}

impl Default for Benchmark {
    fn default() -> Self {
        Benchmark {
            suite: "Speed".into(),
            source: Source::Builtin,
            samples: 100.0,
            env_ran: false,
            file: String::new(),
            pp: 512.0,
            tg: 128.0,
            reps: 3.0,
            depth: 0.0,
            text: bench::SAMPLE_TEXT.into(),
            requests: 16.0,
            concurrency: 4.0,
            serve_prompt: "Write a short paragraph about lighthouses.".into(),
            max_tokens: 128.0,
            job: None,
            live: Vec::new(),
            last: None,
            error: None,
            history: bench::load_history(),
            table: Default::default(),
            choosing: false,
            export_kind: 0,
            with_cloud: false,
            picked: Vec::new(),
            job_runs: Vec::new(),
            board: None,
            board_rows: Vec::new(),
            start_requested: false,
            sd: Default::default(),
            clap: std::env::var("MODELDIVE_BENCH_CLAP").unwrap_or_default(),
            clap_seconds: 2.0,
            choosing_clap: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kinds {
    Llm,
    Encoder,
    T2t,
    /// Two-tower image–text models (zero-shot) and image classifiers (top-1).
    Clip,
    Vit,
    /// Image generation pipelines (Stable Diffusion).
    Diffusion,
    /// Speech and sound models (Whisper, wav2vec 2.0 family, AST).
    Audio,
    /// MusicGen (speed by length, CLAP score) and SpeechT5 (speed).
    Music,
    Speech,
    /// Vision-language models (visual question answering).
    Vlm,
    /// Reinforcement-learning policies (episodic return in the built-in environments).
    Rl,
    /// Time-series forecasters (MASE, sMAPE, CRPS, coverage).
    Ts,
    /// Graph neural networks (Cora, MUTAG, Karate club accuracy; speed).
    Gnn,
    /// GANs and normalising flows (speed; flow bits per dimension).
    Gen,
    /// Recommenders (leave-one-out ranking; speed).
    Rec,
}

fn kinds(ctx: &Ctx) -> Kinds {
    if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Policy) {
        Kinds::Rl
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Gnn) {
        Kinds::Gnn
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Recommender) {
        Kinds::Rec
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Generative) {
        Kinds::Gen
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Forecaster) {
        Kinds::Ts
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::ImageGeneration) {
        Kinds::Diffusion
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::SpeechToText) {
        Kinds::Audio
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextToSpeech && m.audio_runner_kind() == Some("musicgen")) {
        Kinds::Music
    } else if ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::TextToSpeech && m.audio_runner_kind() == Some("speecht5")) {
        Kinds::Speech
    } else if ctx.model.as_ref().is_some_and(|m| m.vlm_model) {
        Kinds::Vlm
    } else if ctx.model.as_ref().is_some_and(|m| m.contrastive) {
        Kinds::Clip
    } else if ctx.model.as_ref().is_some_and(|m| m.image_classifier) {
        Kinds::Vit
    } else if is_t2t(ctx) {
        Kinds::T2t
    } else if super::probe::is_encoder(ctx) {
        Kinds::Encoder
    } else {
        Kinds::Llm
    }
}

/// Whether the open model is an encoder that has finished loading.
fn encoder_ready(ctx: &mut Ctx) -> bool {
    super::probe::is_encoder(ctx) && ctx.model.as_mut().is_some_and(|m| matches!(m.encoder(), crate::Runner::Ready(_)))
}

/// The encoder suites (sentence similarity, classification, retrieval, speed).
fn encoder_suites() -> Vec<(&'static str, String, String, bool)> {
    vec![
        (mark("SIMILARITY"), "STS-B".into(), tr("Sentence similarity: Spearman correlation of the cosine of two sentence vectors with human scores (sentence-transformers/stsb, test)."), true),
        (mark("CLASSIFICATION"), "SST-2".into(), tr("Sentiment accuracy with the model's own classification head (GLUE SST-2, validation)."), true),
        (mark("CLASSIFICATION"), "MRPC".into(), tr("Paraphrase accuracy with the model's own pair head (GLUE MRPC, validation)."), true),
        (mark("RETRIEVAL"), "SciFact-mini".into(), tr("Retrieval nDCG@10 on a small subset of MTEB SciFact (its queries' relevant abstracts plus distractors); not comparable with the full benchmark."), true),
        (mark("SPEED"), "speed".into(), tr("Sentences and tokens per second, encoding one sentence at a time."), true),
    ]
}

/// The text-to-text suites (translation, summarisation, speed).
fn t2t_suites() -> Vec<(&'static str, String, String, bool)> {
    vec![
        (mark("TRANSLATION"), "FLORES-101".into(), tr("BLEU and chrF (sacreBLEU-compatible) on FLORES-101 devtest, in the language pair the model translates."), true),
        (mark("TRANSLATION"), "WMT14 en-de".into(), tr("BLEU and chrF on WMT14 English→German news test sentences."), true),
        (mark("TRANSLATION"), "WMT14 en-fr".into(), tr("BLEU and chrF on WMT14 English→French news test sentences."), true),
        (mark("SUMMARISATION"), "CNN/DailyMail".into(), tr("ROUGE-1/2/L/Lsum (rouge-score, no stemmer) on CNN/DailyMail test articles."), true),
        (mark("SUMMARISATION"), "XSum".into(), tr("ROUGE-1/2/L/Lsum on XSum test articles (one-sentence summaries)."), true),
        (mark("SPEED"), "t2t speed".into(), tr("Written tokens per second, greedy and with four beams."), true),
    ]
}

/// Whether the open model is an encoder-decoder (text-to-text) model.
fn is_t2t(ctx: &Ctx) -> bool {
    ctx.model.as_ref().is_some_and(|m| m.kind == crate::ModelKind::Translation)
}

fn t2t_ready(ctx: &mut Ctx) -> bool {
    is_t2t(ctx) && ctx.model.as_mut().is_some_and(|m| matches!(m.translator(), crate::Runner::Ready(_)))
}

/// Image suites: zero-shot for two-tower models, top-1 for classifiers, and speed.
fn image_suites(clip: bool) -> Vec<(&'static str, String, String, bool)> {
    let mut v = if clip {
        vec![
            (mark("ZERO-SHOT"), "CIFAR-10 zero-shot".into(), tr("Zero-shot accuracy on CIFAR-10 test pictures with OpenAI's 18 prompts per class (uoft-cs/cifar10)."), true),
            (mark("ZERO-SHOT"), "Imagenette zero-shot".into(), tr("Zero-shot accuracy on Imagenette's ten ImageNet classes with the 7-prompt ImageNet set (rows spread over johnowhitaker/imagenette2-320)."), true),
        ]
    } else {
        vec![(mark("CLASSIFICATION"), "Imagenette top-1".into(), tr("Top-1 over all 1000 ImageNet classes on Imagenette pictures (ImageNet-1k classifiers only)."), true)]
    };
    v.push((mark("SPEED"), "image speed".into(), tr("Pictures per second (and texts per second for two-tower models)."), true));
    v
}

/// Visual question answering suites for vision-language models.
fn vqa_suites() -> Vec<(&'static str, String, String, bool)> {
    vec![
        (mark("VISUAL QUESTIONS"), "VQAv2".into(), tr("VQA accuracy (each of the ten human answers left out in turn, min(1, matches/3)) on VQAv2 validation questions, answers normalised as the VQA script does."), true),
        (mark("VISUAL QUESTIONS"), "TextVQA".into(), tr("VQA accuracy on TextVQA validation: questions that need the text in the picture read."), true),
        (mark("VISUAL QUESTIONS"), "DocVQA".into(), tr("ANLS (1 − normalised edit distance, 0 below 0.5) on DocVQA validation pages."), true),
    ]
}

/// The LoRA adapters of the pipeline already loaded (Generate's), so a run does not reload it.
fn loaded_loras(ctx: &Ctx) -> Vec<(String, f32)> {
    ctx.model.as_ref().and_then(|m| m.diffusion.as_ref()).map(|(l, _)| l.clone()).unwrap_or_default()
}

/// Image generation suites: speed and CLIP score.
fn diffusion_suites() -> Vec<(&'static str, String, String, bool)> {
    vec![
        (mark("SPEED"), "diffusion speed".into(), tr("Seconds per step and per picture at 256, 384 and 512 px."), true),
        (mark("QUALITY"), "CLIP score".into(), tr("How well pictures match their prompts: 100 × the cosine of a CLIP model's picture and text vectors (PartiPrompts, or 20 bundled prompts)."), true),
    ]
}

fn image_ready(ctx: &mut Ctx) -> bool {
    match kinds(ctx) {
        Kinds::Diffusion => {
            let loras = loaded_loras(ctx);
            ctx.model.as_mut().is_some_and(|m| matches!(m.diffusion(&loras), crate::Runner::Ready(_)))
        }
        Kinds::Clip => ctx.model.as_mut().is_some_and(|m| matches!(m.clip(), crate::Runner::Ready(_))),
        Kinds::Vlm => ctx.model.as_mut().is_some_and(|m| matches!(m.vlm(), crate::Runner::Ready(_))),
        Kinds::Vit => ctx.model.as_mut().is_some_and(|m| matches!(m.vit(), crate::Runner::Ready(_))),
        Kinds::Rl => ctx.model.as_mut().is_some_and(|m| matches!(m.policy(), crate::Runner::Ready(_))),
        Kinds::Ts => ctx.model.as_mut().is_some_and(|m| matches!(m.forecaster(), crate::Runner::Ready(_))),
        Kinds::Gnn => ctx.model.as_mut().is_some_and(|m| matches!(m.gnn(), crate::Runner::Ready(_))),
        Kinds::Rec => ctx.model.as_mut().is_some_and(|m| matches!(m.rec(), crate::Runner::Ready(_))),
        Kinds::Gen => ctx.model.as_mut().is_some_and(|m| matches!(m.generative(), crate::Runner::Ready(_))),
        Kinds::Music | Kinds::Speech => ctx.model.as_mut().is_some_and(|m| matches!(m.audio(), crate::Runner::Ready(_))),
        Kinds::Audio => ctx.model.as_mut().is_some_and(|m| if m.audio_runner_kind().is_some() { matches!(m.audio(), crate::Runner::Ready(_)) } else { matches!(m.listener(), crate::Runner::Ready(_)) }),
        _ => false,
    }
}

/// Whether a suite is run by a specialised runner (no question source, no cloud comparison).
fn runner_suite(name: &str) -> bool {
    crate::bench_rl::suites().iter().any(|s| s.1 == name) || crate::bench_gnn::SUITES.contains(&name) || crate::bench_rec::SUITES.contains(&name) || crate::bench_gen::SUITES.contains(&name) || crate::bench_ts::suites().iter().any(|s| s.1 == name) || crate::bench_audio::suites().iter().any(|s| s.1 == name) || crate::bench_sound::SUITES.contains(&name) || encoder_suites().iter().chain(t2t_suites().iter()).chain(diffusion_suites().iter()).chain(image_suites(true).iter()).chain(image_suites(false).iter()).chain(vqa_suites().iter()).any(|s| s.1 == name)
}

/// The suites for the open model: the encoder ones for an encoder, otherwise the generative ones.
fn suites_for(kind: Kinds) -> Vec<(&'static str, String, String, bool)> {
    if kind == Kinds::Rl {
        crate::bench_rl::suites()
    } else if kind == Kinds::Gnn {
        crate::bench_gnn::suites()
    } else if kind == Kinds::Rec {
        crate::bench_rec::suites()
    } else if kind == Kinds::Gen {
        crate::bench_gen::suites()
    } else if kind == Kinds::Ts {
        crate::bench_ts::suites()
    } else if kind == Kinds::Audio {
        crate::bench_audio::suites()
    } else if kind == Kinds::Music {
        crate::bench_sound::suites("musicgen")
    } else if kind == Kinds::Speech {
        crate::bench_sound::suites("speecht5")
    } else if kind == Kinds::Diffusion {
        diffusion_suites()
    } else if kind == Kinds::Vlm {
        vqa_suites()
    } else if kind == Kinds::Clip || kind == Kinds::Vit {
        image_suites(kind == Kinds::Clip)
    } else if kind == Kinds::T2t {
        t2t_suites()
    } else if kind == Kinds::Encoder {
        encoder_suites()
    } else {
        suites()
    }
}

/// The suites in the list, grouped: (group, name, what it measures, needs the engine).
fn suites() -> Vec<(&'static str, String, String, bool)> {
    let mut v = vec![
        (mark("SPEED"), mark("Speed").to_string(), tr("Prompt processing and generation speed, llama-bench style (pp/tg tokens per second, mean ± sd)."), true),
        (mark("QUALITY"), mark("Perplexity").to_string(), tr("How surprised the model is by a text: lower is better. Also bits per byte, comparable across tokenizers."), true),
    ];
    for t in bench::TASKS.iter().filter(|t| !t.generative) {
        v.push((mark("KNOWLEDGE & REASONING"), t.name.to_string(), trf("{} — {}/{}. Scored like lm-evaluation-harness.", &[&crate::lang::tr_dyn(t.about), &t.dataset, &t.config]), true));
    }
    v.push((mark("KNOWLEDGE & REASONING"), mark("Custom multiple choice").into(), tr("Your own JSONL, JSON or CSV with question, choices and answer (index, letter or text)."), true));
    for t in bench::TASKS.iter().filter(|t| t.generative) {
        v.push((mark("MATH"), t.name.to_string(), format!("{} — {}/{}.", crate::lang::tr_dyn(t.about), t.dataset, t.config), true));
    }
    v.push((mark("SERVING"), mark("Endpoint latency").into(), tr("Time to first token, gaps between tokens and end-to-end time at p50/p90/p99 for the assistant's chosen endpoint, at a set concurrency."), false));
    v
}

impl Benchmark {
    /// `MODELDIVE_BENCH_RUN=1` (with `MODELDIVE_BENCH_SUITE`, `MODELDIVE_BENCH_N`,
    /// `MODELDIVE_BENCH_CLOUD=1`): start the chosen suite once, for off-screen checks.
    fn env_run(&mut self, ctx: &mut Ctx) -> bool {
        if self.env_ran || std::env::var_os("MODELDIVE_BENCH_RUN").is_none() || !image_ready(ctx) && kinds(ctx) == Kinds::Audio {
            return false;
        }
        self.env_ran = true;
        if let Ok(s) = std::env::var("MODELDIVE_BENCH_SUITE") {
            if let Some(found) = suites_for(kinds(ctx)).into_iter().find(|x| x.1.eq_ignore_ascii_case(&s)) {
                self.suite = found.1;
            }
        }
        if let Some(n) = std::env::var("MODELDIVE_BENCH_N").ok().and_then(|v| v.parse::<f32>().ok()) {
            self.samples = n;
        }
        if std::env::var("MODELDIVE_BENCH_CLOUD").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
            self.with_cloud = true;
        }
        true
    }
}

impl Benchmark {
    fn as_pipeline(&self, ctx: &Ctx) -> crate::pipeline::Pipeline {
        let model = ctx.model.as_ref().map(|m| m.path.to_string_lossy().to_string()).unwrap_or_default();
        crate::pipeline::recipes::benchmark(&model, &self.suite, self.samples as usize)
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
        self.last = None;
        self.error = None;
        self.job_runs.clear();
        self.board = None;
        self.start_requested = false;
    }
    fn wants_path(&self) -> bool {
        self.choosing || self.sd.choosing || self.choosing_clap
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
        self.sd.choosing = false;
        self.choosing_clap = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        if self.choosing_clap {
            self.choosing_clap = false;
            self.clap = path.to_string();
            return;
        }
        if self.sd.choosing {
            self.sd.choosing = false;
            self.sd.clip = path.to_string();
            return;
        }
        self.choosing = false;
        self.file = path.to_string();
        self.source = Source::File;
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
    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        use modeldive_core::{obj, Json};
        let last = self.history.last().map(|r| {
            let mut m = Json::object();
            for x in &r.metrics {
                m.insert(x.name.clone(), x.value);
            }
            obj! { "suite" => r.suite.clone(), "seconds" => r.seconds, "metrics" => m }
        });
        obj! { "suite" => self.suite.clone(), "running" => self.busy(), "runs" => self.history.len(), "last" => last.unwrap_or(Json::Null) }
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("open_in_canvas", mark("Open in canvas"), "Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block.").returns("data", crate::catalog::spec::t("object", "The view's state.")),
            A::new("suite", mark("Choose a test"), "Choose a benchmark suite for the open model (names as listed in the view, e.g. ARC-Easy, MMLU, speed, perplexity, STS-B, FLORES-101, diffusion speed, CLIP score).").str("name", "The suite.").req().int("n", "How many samples.").range(1.0, 5000.0).path("file", "A local file of questions.").choice("source", "Where the questions come from: hf (Hugging Face), file, or sample (the built-in quick sample, nothing fetched).", &["hf", "file", "sample"]).bool("cloud", "Also ask the assistant's cloud provider the same questions to compare.").path("clip", "Diffusion CLIP score: the CLIP model folder.").str("sampler", "Diffusion: sampler short name.").int("steps", "Diffusion: steps.").range(1.0, 50.0).int("size", "Diffusion: picture size.").range(64.0, 1024.0).num("guidance", "Diffusion: guidance.").range(0.0, 20.0).path("clap", "MusicGen CLAP score: the companion CLAP model folder.").num("seconds", "MusicGen CLAP score: seconds per clip.").range(0.5, 10.0),
            A::new("start", mark("Start the test"), "Start the chosen benchmark and wait for its result (written to the results store).").long(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &modeldive_core::Json) -> Option<String> {
        match action {
            "open_in_canvas" => {
                ctx.to_canvas = Some(self.as_pipeline(ctx));
                ctx.open_in("Canvas", crate::workspace::Target::new());
                Some("opened on the canvas".into())
            }
            "suite" => {
                let name = args.get("name").and_then(modeldive_core::Json::as_str)?;
                let found = suites_for(kinds(ctx)).into_iter().find(|s| s.1.eq_ignore_ascii_case(name) || s.0.eq_ignore_ascii_case(name))?;
                self.suite = found.1.clone();
                self.picked.clear();
                if let Some(n) = args.get("n").and_then(modeldive_core::Json::as_f64) {
                    self.samples = n.clamp(1.0, 5000.0) as f32;
                }
                self.sd.act(args);
                if let Some(c) = args.get("clap").and_then(modeldive_core::Json::as_str) {
                    self.clap = c.to_string();
                }
                if let Some(v) = args.get("seconds").and_then(modeldive_core::Json::as_f64) {
                    self.clap_seconds = v.clamp(0.5, 10.0) as f32;
                }
                // A local file of questions, when given.
                if let Some(f) = args.get("file").and_then(modeldive_core::Json::as_str) {
                    self.file = f.to_string();
                    self.source = Source::File;
                }
                match args.get("source").and_then(modeldive_core::Json::as_str) {
                    Some("sample") => self.source = Source::Builtin,
                    Some("hf") => self.source = Source::HuggingFace,
                    _ => {}
                }
                if let Some(c) = args.get("cloud").and_then(modeldive_core::Json::as_bool) {
                    self.with_cloud = c;
                }
                Some(format!("Chose {}", self.suite))
            }
            "start" if self.job.is_none() => {
                self.start_requested = true;
                let _ = ctx;
                Some(format!("Starting {}", self.suite))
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
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = format!("Benchmark view. Selected suite: {}.", self.suite);
        if let Some(r) = &self.last {
            s.push_str(&format!(" Last result: {} {} — {}.", r.suite, r.task, r.metrics.iter().map(|m| format!("{} {}", m.name, m.show())).collect::<Vec<_>>().join(", ")));
            let wrong: Vec<String> = r.samples.iter().filter(|x| !x.correct).take(5).map(|x| format!("Q: {} | expected {} got {}", x.prompt.chars().take(120).collect::<String>(), x.expected, x.got)).collect();
            if !wrong.is_empty() {
                s.push_str(&format!(" Some misses: {}", wrong.join(" / ")));
            }
        }
        if self.job.is_some() {
            s.push_str(&format!(" Running: {} samples scored so far, {} right.", self.live.len(), self.live.iter().filter(|x| x.correct).count()));
        }
        s.push_str(&format!(" History has {} runs.", self.history.len()));
        s
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.pump(ctx);
        let (r, canvas_click) = crate::components::header::header_bound(ui, r, &tr("Benchmark"), &tr("Standard tests on the open model, scored the way the open-source harnesses score them. Every result is kept, with the settings that made it."), &[tr("Open in canvas")], &["open_in_canvas"]);
        if canvas_click == Some(0) {
            self.act(ctx, "open_in_canvas", &modeldive_core::Json::object());
        }
        let (list, main) = ui.lead(r, 250.0);
        let list = if ui.state.rtl { list.pad(16.0, 0.0, 0.0, 0.0) } else { list.pad(0.0, 0.0, 16.0, 0.0) };
        // Suite list.
        let mut y = list.y;
        let mut group = "";
        let encoder = kinds(ctx);
        if encoder == Kinds::Encoder && !encoder_suites().iter().any(|s| s.1 == self.suite) {
            self.suite = "STS-B".into();
        }
        if matches!(encoder, Kinds::Clip | Kinds::Vit) && !image_suites(encoder == Kinds::Clip).iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| image_suites(encoder == Kinds::Clip).iter().any(|t| &t.1 == s)).unwrap_or_else(|| image_suites(encoder == Kinds::Clip)[0].1.clone());
        }
        if encoder == Kinds::Vlm && !vqa_suites().iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| vqa_suites().iter().any(|t| &t.1 == s)).unwrap_or_else(|| "VQAv2".into());
        }
        if encoder == Kinds::Ts && !crate::bench_ts::suites().iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| crate::bench_ts::suites().iter().any(|t| &t.1 == s)).unwrap_or_else(|| "ETTh1 forecast".into());
        }
        if encoder == Kinds::Gnn && !crate::bench_gnn::SUITES.contains(&self.suite.as_str()) {
            let own = ctx.model.as_mut().and_then(|m| match m.gnn() {
                crate::Runner::Ready(g) => Some(crate::bench_gnn::default_suite(&g)),
                _ => None,
            });
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| crate::bench_gnn::SUITES.contains(&s.as_str())).unwrap_or_else(|| own.unwrap_or("Cora node classification").into());
        }
        if encoder == Kinds::Rec && !crate::bench_rec::SUITES.contains(&self.suite.as_str()) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| crate::bench_rec::SUITES.contains(&s.as_str())).unwrap_or_else(|| crate::bench_rec::SUITES[0].into());
        }
        if encoder == Kinds::Gen && !crate::bench_gen::SUITES.contains(&self.suite.as_str()) {
            let flow = ctx.model.as_mut().is_some_and(|m| matches!(m.generative(), crate::Runner::Ready(g) if g.is_flow()));
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| crate::bench_gen::SUITES.contains(&s.as_str())).unwrap_or_else(|| crate::bench_gen::SUITES[usize::from(flow)].into());
        }
        if encoder == Kinds::Rl && !crate::bench_rl::suites().iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| crate::bench_rl::suites().iter().any(|t| &t.1 == s)).unwrap_or_else(|| "Episodic return".into());
        }
        if matches!(encoder, Kinds::Music | Kinds::Speech) && !suites_for(encoder).iter().any(|s| s.1 == self.suite) {
            let own = suites_for(encoder);
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| own.iter().any(|t| &t.1 == s)).unwrap_or_else(|| own[0].1.clone());
        }
        if encoder == Kinds::Audio && !crate::bench_audio::suites().iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| crate::bench_audio::suites().iter().any(|t| &t.1 == s)).unwrap_or_else(|| "LibriSpeech WER".into());
        }
        if encoder == Kinds::Diffusion && !diffusion_suites().iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| diffusion_suites().iter().any(|t| &t.1 == s)).unwrap_or_else(|| "CLIP score".into());
        }
        if encoder == Kinds::T2t && !t2t_suites().iter().any(|s| s.1 == self.suite) {
            self.suite = std::env::var("MODELDIVE_BENCH_SUITE").ok().filter(|s| t2t_suites().iter().any(|t| &t.1 == s)).unwrap_or_else(|| "FLORES-101".into());
        }
        for (g, name, about, _) in suites_for(encoder) {
            if g != group {
                group = g;
                y += 6.0;
                ui.label(Rect::new(list.x + 4.0, y, list.w - 8.0, 16.0), &tr(g), 10.0, Font::Bold, t.muted);
                y += 20.0;
            }
            let row = Rect::new(list.x, y, list.w, 28.0);
            let on = self.suite == name;
            if on {
                ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(0.15));
            } else if ui.hover(row) {
                ui.canvas.fill_round_rect(row, 6.0, t.wash);
            }
            ui.label(row.pad(10.0, 0.0, 6.0, 0.0), &crate::lang::tr_dyn(&name), 13.0, if on { Font::Medium } else { Font::Regular }, t.ink);
            ui.tooltip(row, about.clone());
            if ui.clicked(row) && self.job.is_none() {
                self.suite = name.clone();
                self.error = None;
            }
            y += 30.0;
        }

        // Settings for the suite, the run button and results.
        let main = if ui.state.rtl { main.pad(0.0, 0.0, 12.0, 0.0) } else { main.pad(12.0, 0.0, 0.0, 0.0) };
        let about = suites_for(encoder).into_iter().find(|s| s.1 == self.suite).map(|s| s.2).unwrap_or_default();
        ui.label(Rect::new(main.x, main.y, main.w, 24.0), &crate::lang::tr_dyn(&self.suite), 17.0, Font::Bold, t.ink);
        let h = ui.paragraph(Rect::new(main.x, main.y + 28.0, main.w.min(760.0), 60.0), &about, 12.5, Font::Regular, t.ink2);
        let mut y = main.y + 36.0 + h;
        // The label column is as wide as its longest label in this language.
        let labels = [mark("prompt tokens (pp)"), mark("generated (tg)"), mark("repetitions"), mark("context already in"), mark("requests"), mark("at once"), mark("max tokens"), mark("prompt"), mark("questions from"), mark("questions")];
        let natural_lw = labels.iter().map(|l| ui.text_width(&tr(l), 12.5, Font::Regular)).fold(134.0, f32::max) + 16.0;
        let label_w = natural_lw.min((main.w * 0.44).max(96.0));
        let val_w = 56.0;
        let slider = |ui: &mut Ui, y: &mut f32, label: &str, wid: &str, v: &mut f32, lo: f32, hi: f32, step: f32| {
            let sl_space = main.w - label_w - val_w - 16.0;
            if sl_space >= 72.0 {
                let sl_w = sl_space.min(220.0);
                ui.label(ui.at(main, 0.0, label_w, *y, 26.0), label, 12.5, Font::Regular, t.ink2);
                ui.slider(id(wid), ui.at(main, label_w, sl_w, *y + 2.0, 22.0), v, lo, hi);
                *v = (*v / step).round() * step;
                ui.label(ui.at(main, label_w + sl_w + 10.0, val_w, *y, 26.0), &format!("{}", *v as i64), 12.5, Font::Mono, t.ink);
                *y += 32.0;
            } else {
                let sl_w = (main.w - val_w - 10.0).max(60.0);
                ui.label(ui.at(main, 0.0, main.w, *y, 18.0), label, 12.0, Font::Regular, t.ink2);
                ui.slider(id(wid), ui.at(main, 0.0, sl_w, *y + 20.0, 22.0), v, lo, hi);
                *v = (*v / step).round() * step;
                ui.label(ui.at(main, sl_w + 10.0, val_w, *y + 18.0, 24.0), &format!("{}", *v as i64), 12.5, Font::Mono, t.ink);
                *y += 46.0;
            }
        };
        let task = bench::task(&self.suite);
        match self.suite.as_str() {
            "Speed" => {
                slider(ui, &mut y, &tr("prompt tokens (pp)"), "b-pp", &mut self.pp, 16.0, 4096.0, 16.0);
                slider(ui, &mut y, &tr("generated (tg)"), "b-tg", &mut self.tg, 0.0, 512.0, 8.0);
                slider(ui, &mut y, &tr("repetitions"), "b-reps", &mut self.reps, 1.0, 10.0, 1.0);
                slider(ui, &mut y, &tr("context already in"), "b-depth", &mut self.depth, 0.0, 8192.0, 256.0);
            }
            "Perplexity" => {
                let area = Rect::new(main.x, y, main.w.min(760.0), 120.0);
                ui.text_area(id("b-text"), area, &mut self.text, &tr("Paste the text to score"));
                y += 128.0;
            }
            "Endpoint latency" => {
                let p = ctx.settings.provider().clone();
                ui.label(Rect::new(main.x, y, main.w, 22.0), &trf("Endpoint: {} · {} (change it in Settings → Assistant)", &[&crate::lang::tr_dyn(&p.name), &if p.model.is_empty() { tr("no model set") } else { p.model.clone() }]), 12.5, Font::Regular, t.ink2);
                y += 30.0;
                slider(ui, &mut y, &tr("requests"), "b-req", &mut self.requests, 1.0, 200.0, 1.0);
                slider(ui, &mut y, &tr("at once"), "b-conc", &mut self.concurrency, 1.0, 32.0, 1.0);
                slider(ui, &mut y, &tr("max tokens"), "b-maxt", &mut self.max_tokens, 16.0, 1024.0, 16.0);
                ui.label(ui.at(main, 0.0, label_w, y, 28.0), &tr("prompt"), 12.5, Font::Regular, t.ink2);
                ui.text_field(id("b-sprompt"), ui.at(main, label_w, (main.w - label_w).min(600.0), y, 28.0), &mut self.serve_prompt, &tr("prompt"));
                y += 36.0;
            }
            s if matches!(encoder, Kinds::Music | Kinds::Speech) => {
                if s == "CLAP score" {
                    slider(ui, &mut y, &tr("prompts"), "b-n", &mut self.samples, 1.0, 10.0, 1.0);
                    slider(ui, &mut y, &tr("seconds"), "b-clap-secs", &mut self.clap_seconds, 0.5, 10.0, 0.5);
                    ui.label(ui.at(main, 0.0, label_w, y, 28.0), &tr("CLAP model"), 12.5, Font::Regular, t.ink2);
                    let shown = if self.clap.is_empty() { tr("none chosen — pick a CLAP folder (e.g. laion/clap-htsat-unfused)") } else { self.clap.clone() };
                    let bw = ui.button_width(&tr("Choose…")).max(96.0).min(main.w);
                    let path_w = (main.w - label_w - bw - 12.0).max(40.0);
                    ui.label(ui.at(main, label_w, path_w, y, 28.0), &shown, 12.0, Font::Mono, t.ink2);
                    if ui.button(ui.at(main, (main.w - bw).max(0.0), bw, y, 28.0), &tr("Choose…"), ButtonKind::Normal) {
                        self.choosing_clap = true;
                        modeldive_ui::request_open(true);
                    }
                    y += 36.0;
                } else if s == "Speech speed" {
                    slider(ui, &mut y, &tr("sentences"), "b-n", &mut self.samples, 1.0, 5.0, 1.0);
                }
            }
            s if encoder == Kinds::Diffusion => {
                if s == "CLIP score" {
                    slider(ui, &mut y, &tr("prompts"), "b-n", &mut self.samples, 1.0, 60.0, 1.0);
                }
                y = self.sd.draw(ui, main, y, label_w, s == "CLIP score");
            }
            s if runner_suite(s) => {
                // Runner suites (encoders, text to text) fetch their own rows: only the size is a setting.
                if s != "speed" {
                    slider(ui, &mut y, &tr("questions"), "b-n", &mut self.samples, 10.0, 2000.0, 10.0);
                }
            }
            _ => {
                ui.label(ui.at(main, 0.0, label_w, y, 28.0), &tr("questions from"), 12.5, Font::Regular, t.ink2);
                let opts = if task.is_some() { vec![mark("Hugging Face"), mark("A file"), mark("Quick sample")] } else { vec![mark("A file"), mark("Quick sample")] };
                let cur = match (self.source, task.is_some()) {
                    (Source::HuggingFace, true) => 0,
                    (Source::File, true) => 1,
                    (Source::Builtin, true) => 2,
                    (Source::File, false) => 0,
                    _ => 1,
                };
                if let Some(i) = super::segmented(ui, ui.at(main, label_w, 340.0, y, 28.0), &opts, cur) {
                    self.source = match opts[i] {
                        "Hugging Face" => Source::HuggingFace,
                        "A file" => Source::File,
                        _ => Source::Builtin,
                    };
                }
                y += 36.0;
                match self.source {
                    Source::HuggingFace if task.is_some() => {
                        let tk = task.unwrap();
                        ui.label(ui.at(main, label_w, main.w - label_w, y, 20.0), &trf("{} · {} · {} — rows are fetched when you press Run", &[&tk.dataset, &tk.config, &tk.split]), 12.0, Font::Mono, t.muted);
                        y += 26.0;
                        slider(ui, &mut y, &tr("questions"), "b-n", &mut self.samples, 10.0, 2000.0, 10.0);
                    }
                    Source::File => {
                        let shown = if self.file.is_empty() { tr("no file chosen") } else { self.file.clone() };
                        ui.label(ui.at(main, label_w, (main.w - label_w - 110.0).max(100.0), y, 28.0), &shown, 12.0, Font::Mono, t.ink2);
                        if ui.button(ui.at(main, label_w + (main.w - label_w - 100.0).max(100.0), 96.0, y, 28.0), &tr("Choose…"), ButtonKind::Normal) {
                            self.choosing = true;
                            modeldive_ui::request_open(false);
                        }
                        y += 36.0;
                        slider(ui, &mut y, &tr("questions"), "b-n", &mut self.samples, 10.0, 5000.0, 10.0);
                    }
                    _ => {
                        let n = if task.is_some_and(|t| t.generative) { bench::builtin_gen_items().len() } else { bench::builtin_items().len() };
                        ui.label(ui.at(main, label_w, main.w - label_w, y, 20.0), &trf("{} short original questions, to try the runner in seconds (not a real score)", &[&n]), 12.0, Font::Regular, t.muted);
                        y += 28.0;
                    }
                }
                if task.is_some_and(|t| t.generative) {
                    slider(ui, &mut y, &tr("max tokens"), "b-maxt", &mut self.max_tokens, 64.0, 1024.0, 32.0);
                }
                let p = ctx.settings.provider().clone();
                let model = if p.model.is_empty() && p.kind == crate::settings::ApiKind::Anthropic { "claude-sonnet-5-5".to_string() } else { p.model.clone() };
                let cloud_label = trf("also ask {} {} the same questions (compare)", &[&p.name, &model]);
                ui.checkbox(Rect::new(main.x, y, main.w, 24.0), &cloud_label, &mut self.with_cloud);
                y += 30.0;
            }
        }

        // Run.
        y += 6.0;
        let run_w = ui.button_width(&tr("Run")).max(ui.button_width(&tr("Stop"))).max(120.0);
        let run_r = ui.at(main, 0.0, run_w, y, 32.0);
        if let Some(job) = &self.job {
            if ui.button(run_r, &tr("Stop"), ButtonKind::Normal) {
                job.progress.cancel();
            }
            let (k, msg) = job.progress.get();
            ui.progress(ui.at(main, run_w + 14.0, 200.0, y + 14.0, 4.0), k);
            ui.label(ui.at(main, run_w + 224.0, main.w - run_w - 240.0, y, 32.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.state.animating = true;
        } else if ui.button(run_r, &tr("Run"), ButtonKind::Primary)
            || self.env_run(ctx)
            || (self.start_requested && (ctx.model.as_ref().and_then(|m| m.remote.as_ref()).is_some_and(|r| r.mode == crate::remote::RunMode::Hosted) || encoder_ready(ctx) || t2t_ready(ctx) || image_ready(ctx) || (kinds(ctx) == Kinds::Llm && ctx.model.as_mut().and_then(|m| m.engine()).is_some())))
        {
            self.start_requested = false;
            self.start(ui, ctx);
        }
        if self.start_requested {
            ui.label(ui.at(main, run_w + 14.0, main.w - run_w - 20.0, y, 32.0), &tr("Starts as soon as the model has loaded…"), 12.0, Font::Regular, t.ink2);
            ui.state.animating = true;
        }
        y += 46.0;
        if let Some(e) = &self.error {
            y += ui.paragraph(Rect::new(main.x, y, main.w.min(760.0), 60.0), &format!("⚠ {e}"), 12.5, Font::Regular, t.critical) + 8.0;
        }

        // Results: the run in progress or the last one, then the history.
        let (hist_r, res_r) = Rect::new(main.x, y, main.w, main.bottom() - y).take_bottom(((main.bottom() - y) * 0.42).max(140.0));
        self.results(ui, ctx, res_r);
        self.history_table(ui, ctx, hist_r);
    }
}

impl Benchmark {
    fn start(&mut self, _ui: &mut Ui, ctx: &mut Ctx) {
        self.error = None;
        self.live.clear();
        self.job_runs.clear();
        let suite = self.suite.clone();
        let model_name = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        if suite == "Endpoint latency" {
            let p = ctx.settings.provider().clone();
            let key = p.key(&ctx.settings);
            let cfg = bench::ServeConfig { requests: self.requests as usize, concurrency: self.concurrency as usize, max_tokens: self.max_tokens as usize, prompt: self.serve_prompt.clone() };
            self.job = Some(
                Stream::spawn(move |send, p2| match bench::serving(&p, &key, &cfg, p2) {
                    Ok(r) => {
                        send(Event::Done(r));
                    }
                    Err(e) => {
                        send(Event::Failed(e));
                    }
                })
                .named(&tr("Benchmark")),
            );
            return;
        }
        // A model on Hugging Face run by hosted inference: the question suites go to the hosted
        // provider only (nothing loads here).
        if ctx.model.as_ref().and_then(|m| m.remote.as_ref()).is_some_and(|r| r.mode == crate::remote::RunMode::Hosted) {
            if bench::task(&suite).is_none() && suite != "Custom multiple choice" {
                self.error = Some(tr("A hosted model runs the question suites and Endpoint latency here; this test needs the weights in memory."));
                return;
            }
            let provider = ctx.settings.provider().clone();
            let key = provider.key(&ctx.settings);
            let (source, n, file) = (self.source, self.samples as usize, self.file.clone());
            self.job = Some(
                Stream::spawn(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match cloud_suite(&provider, &key, &suite, source, n, &file, p, &each) {
                        Ok(run) => {
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                })
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Diffusion {
            let loras = loaded_loras(ctx);
            let Some(pipe) = ctx.model.as_mut().and_then(|m| match m.diffusion(&loras) {
                crate::Runner::Ready(p) => Some(p),
                _ => None,
            }) else {
                self.error = None;
                self.start_requested = true;
                return;
            };
            let n = self.samples as usize;
            let settings = self.sd.settings(loras);
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_sd::run(&pipe, &suite, n, &settings, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Ts {
            let n = self.samples as usize;
            let Some(fc) = ctx.model.as_mut().and_then(|m| match m.forecaster() {
                crate::Runner::Ready(p) => Some(p),
                _ => None,
            }) else {
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_ts::run(&fc, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Gen {
            let n = self.samples as usize;
            let Some(g) = ctx.model.as_mut().and_then(|m| match m.generative() {
                crate::Runner::Ready(p) => Some(p),
                _ => None,
            }) else {
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_gen::run(&g, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Rec {
            let n = self.samples as usize;
            let Some(g) = ctx.model.as_mut().and_then(|m| match m.rec() {
                crate::Runner::Ready(p) => Some(p),
                _ => None,
            }) else {
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_rec::run(&g, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Gnn {
            let n = self.samples as usize;
            let Some(g) = ctx.model.as_mut().and_then(|m| match m.gnn() {
                crate::Runner::Ready(p) => Some(p),
                _ => None,
            }) else {
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_gnn::run(&g, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Rl {
            let n = self.samples as usize;
            let Some(policy) = ctx.model.as_mut().and_then(|m| match m.policy() {
                crate::Runner::Ready(p) => Some(p),
                _ => None,
            }) else {
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_rl::run(&policy, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if matches!(kinds(ctx), Kinds::Music | Kinds::Speech) {
            let n = self.samples as usize;
            let Some(model) = ctx.model.as_mut().and_then(|m| match m.audio() {
                crate::Runner::Ready(a) => Some(a),
                _ => None,
            }) else {
                self.start_requested = true;
                return;
            };
            let settings = crate::bench_sound::Settings { clap: self.clap.clone(), seconds: self.clap_seconds };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_sound::run(&model, &suite, n, &settings, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Audio {
            let n = self.samples as usize;
            let model = ctx.model.as_mut().and_then(|m| {
                if m.audio_runner_kind().is_some() {
                    match m.audio() {
                        crate::Runner::Ready(a) => Some(crate::bench_audio::Model::Other(a)),
                        _ => None,
                    }
                } else {
                    match m.listener() {
                        crate::Runner::Ready(w) => Some(crate::bench_audio::Model::Whisper(w)),
                        _ => None,
                    }
                }
            });
            let Some(model) = model else {
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_audio::run(&model, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if kinds(ctx) == Kinds::Vlm {
            let n = self.samples as usize;
            let Some(vlm) = ctx.model.as_mut().and_then(|m| match m.vlm() {
                crate::Runner::Ready(v) => Some(v),
                _ => None,
            }) else {
                self.error = None;
                self.start_requested = true;
                return;
            };
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_vqa::run(&vlm, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if matches!(kinds(ctx), Kinds::Clip | Kinds::Vit) {
            let n = self.samples as usize;
            let clip = ctx.model.as_mut().and_then(|m| if m.contrastive { match m.clip() { crate::Runner::Ready(c) => Some(c), _ => None } } else { None });
            let vit = ctx.model.as_mut().and_then(|m| if m.image_classifier { match m.vit() { crate::Runner::Ready(v) => Some(v), _ => None } } else { None });
            if clip.is_none() && vit.is_none() {
                self.error = None;
                self.start_requested = true;
                return;
            }
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    let r = match (&clip, &vit) {
                        (Some(c), _) => crate::bench_image::run_clip(c, &suite, n, p, &each),
                        (_, Some(v)) => crate::bench_image::run_vit(v, &suite, n, p, &each),
                        _ => Err(tr("no image model")),
                    };
                    match r {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if is_t2t(ctx) {
            let Some(m) = ctx.model.as_mut().and_then(|m| match m.translator() {
                crate::Runner::Ready(e) => Some(e),
                _ => None,
            }) else {
                self.error = None;
                self.start_requested = true;
                return;
            };
            let n = self.samples as usize;
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_t2t::run(&m, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        if super::probe::is_encoder(ctx) {
            let Some(enc) = ctx.model.as_mut().and_then(|m| match m.encoder() {
                crate::Runner::Ready(e) => Some(e),
                _ => None,
            }) else {
                self.error = None;
                self.start_requested = true;
                return;
            };
            let n = self.samples as usize;
            self.job = Some(
                Stream::spawn_model(move |send, p| {
                    let each = |s: &Sample| {
                        send(Event::Sample(s.clone()));
                    };
                    match crate::bench_encoder::run(&enc, &suite, n, p, &each) {
                        Ok(mut run) => {
                            run.model = model_name;
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }, Event::Failed)
                .named(&tr("Benchmark")),
            );
            return;
        }
        let Some(engine) = ctx.model.as_mut().and_then(|m| m.engine()) else {
            // Start by itself once the engine is ready.
            self.error = None;
            self.start_requested = true;
            return;
        };
        let source = self.source;
        let n = self.samples as usize;
        let file = self.file.clone();
        let (pp, tg, reps, depth) = (self.pp as usize, self.tg as usize, self.reps as usize, self.depth as usize);
        let text = self.text.clone();
        let max_tokens = self.max_tokens as usize;
        let cloud = (self.with_cloud && bench::task(&suite).is_some() || self.with_cloud && suite == "Custom multiple choice").then(|| {
            let p = ctx.settings.provider().clone();
            let key = p.key(&ctx.settings);
            (p, key)
        });
        self.job = Some(
            Stream::spawn_model(move |send, p| {
                let each = |s: &Sample| {
                    send(Event::Sample(s.clone()));
                };
                let r = run_suite(&engine, &suite, source, n, &file, (pp, tg, reps, depth), &text, max_tokens, p, &each);
                match r {
                    Ok(mut run) => {
                        run.model = model_name;
                        send(Event::Done(run));
                    }
                    Err(e) => {
                        send(Event::Failed(e));
                        return;
                    }
                }
                if let Some((provider, key)) = cloud {
                    send(Event::ClearLive);
                    let r = cloud_suite(&provider, &key, &suite, source, n, &file, p, &each);
                    match r {
                        Ok(run) => {
                            send(Event::Done(run));
                        }
                        Err(e) => {
                            send(Event::Failed(e));
                        }
                    }
                }
            }, Event::Failed)
            .named(&tr("Benchmark")),
        );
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
                    let n = self.live.len() as f64;
                    let k = self.live.iter().filter(|x| x.correct).count() as f64;
                    let p = k / n;
                    let z = 1.96f64;
                    let mid = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
                    let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n);
                    let mean = self.live.iter().map(|x| x.score).sum::<f64>() / n;
                    let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
                    let note = self.live.last().map(|x| x.prompt.chars().take(60).collect::<String>()).unwrap_or_default();
                    crate::recordings::push("Benchmark", "questions", &model, self.live.len(), -1.0, &note, &[("accuracy", p), ("low", (mid - half).max(0.0)), ("high", (mid + half).min(1.0)), ("score", mean)]);
                }
                Event::Done(run) => {
                    crate::recordings::finish("Benchmark");
                    bench::append_history(&run);
                    // Also in the shared results store, where every kind of run is kept.
                    let mut rec = crate::results::Record::new("benchmark", &run.model, &format!("{} · {}", run.suite, run.task), run.metrics.iter().map(|m| (m.name.clone(), m.value)).collect());
                    rec.detail = run.to_json();
                    crate::results::append(&rec);
                    ctx.ws.last_result = Some((rec.kind.clone(), rec.id.clone()));
                    let idx = self.history.len();
                    self.history.push(run.clone());
                    self.job_runs.push(idx);
                    if self.job_runs.len() >= 2 {
                        self.picked = self.job_runs.clone();
                    }
                    self.last = Some(run);
                }
                Event::Failed(e) => {
                    crate::recordings::finish("Benchmark");
                    self.error = Some(e)
                }
            }
        }
        if !open {
            self.job = None;
        }
    }

    fn results(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let running = self.job.is_some();
        let samples: Vec<Sample> = if running { self.live.clone() } else { self.last.as_ref().map(|r| r.samples.clone()).unwrap_or_default() };
        let (metrics_r, rest) = r.take_top(if self.last.is_some() || running { 74.0 } else { 0.0 });
        // Metric tiles.
        if let Some(run) = self.last.as_ref().filter(|_| !running) {
            let tiles = run.metrics.len().min(6);
            let w = ((metrics_r.w - 10.0 * tiles as f32) / tiles.max(1) as f32).min(220.0);
            for (i, m) in run.metrics.iter().take(tiles).enumerate() {
                let tile = Rect::new(metrics_r.x + i as f32 * (w + 10.0), metrics_r.y, w, 62.0);
                ui.card(tile);
                ui.label(Rect::new(tile.x + 12.0, tile.y + 8.0, tile.w - 20.0, 16.0), &m.name, 11.5, Font::Regular, t.muted);
                ui.label(Rect::new(tile.x + 12.0, tile.y + 28.0, tile.w - 20.0, 26.0), &m.show(), 17.0, Font::Bold, t.ink);
            }
            ui.tooltip(metrics_r, run.signature());
        } else if running && !self.live.is_empty() {
            let right = self.live.iter().filter(|s| s.correct).count();
            let acc = right as f64 * 100.0 / self.live.len() as f64;
            ui.label(Rect::new(metrics_r.x, metrics_r.y, metrics_r.w, 30.0), &trf("{} scored · {}% right so far", &[&self.live.len(), &format!("{:.1}", acc)]), 16.0, Font::Bold, t.ink);
            // Running accuracy line.
            let pts: Vec<(f32, f32)> = self
                .live
                .iter()
                .scan((0usize, 0usize), |st, s| {
                    st.0 += 1;
                    st.1 += s.correct as usize;
                    Some(st.1 as f32 / st.0 as f32)
                })
                .enumerate()
                .map(|(i, a)| (metrics_r.x + i as f32 / self.live.len().max(2).saturating_sub(1) as f32 * metrics_r.w.min(500.0), metrics_r.y + 66.0 - a * 28.0))
                .collect();
            ui.canvas.polyline(&pts, 1.5, t.series);
        }
        if samples.is_empty() {
            return;
        }
        // Per-sample log.
        let wid = id("bench-samples");
        if running {
            ui.scroll_to_bottom(wid);
        }
        ui.scroll(wid, rest.pad(0.0, 6.0, 0.0, 6.0), |ui, area| {
            let mut y = area.y;
            for (i, s) in samples.iter().enumerate() {
                let row = Rect::new(area.x, y, area.w - 10.0, 22.0);
                if i % 2 == 0 {
                    ui.canvas.fill_rect(row, t.wash);
                }
                ui.label(ui.at(row, 6.0, 22.0, y, 22.0), if s.correct { "✓" } else { "✗" }, 12.5, Font::Bold, if s.correct { t.good } else { t.critical });
                let q = s.prompt.replace('\n', " ");
                ui.label(ui.at(row, 30.0, row.w * 0.6 - 30.0, y, 22.0), &q, 12.0, Font::Regular, t.ink);
                let ow = if s.correct { 0.0 } else { crate::components::open_in_width(ui) + 6.0 };
                ui.label(ui.at(row, row.w * 0.6, row.w * 0.4 - ow, y, 22.0), &trf("expected {} · got {}", &[&s.expected, &s.got]), 12.0, Font::Regular, t.ink2);
                ui.tooltip(row, trf("{}\n\nexpected: {}\nanswered: {}", &[&s.prompt, &s.expected, &s.got]));
                // A wrong answer can be looked at closely in the views that run one prompt.
                if !s.correct {
                    let target = crate::workspace::Target::new().prompt(&s.prompt).about(&format!("A wrong benchmark answer.\nQuestion: {}\nExpected: {}\nThe model answered: {}", s.prompt, s.expected, s.got));
                    let choices: Vec<crate::components::OpenIn> = [mark("Live"), mark("Chat"), mark("Text to text"), mark("Attribution"), mark("Logit lens")].into_iter().map(|v| (v, target.clone())).collect();
                    crate::components::open_in_menu(ui, ctx, ui.at(row, row.w - ow + 2.0, ow - 6.0, y + 2.0, 18.0), Some(row), modeldive_ui::id2("bench-open", i), &choices);
                }
                y += 22.0;
            }
            y - area.y
        });
    }

    fn history_table(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        ui.divider_h(r.x, r.right(), r.y);
        let title = tr("Results so far");
        let title_w = ui.text_width(&title, 13.5, Font::Bold) + 14.0;
        ui.label(ui.at(r, 0.0, title_w, r.y + 6.0, 24.0), &title, 13.5, Font::Bold, t.ink);
        let fetching = self.board.as_mut().is_some_and(|j| j.running());
        let board_lbl = if fetching { tr("Looking up…") } else { tr("Leaderboard") };
        let board_w = ui.button_width(&board_lbl).clamp(108.0, 140.0);
        let exp_lbl = tr("Export…");
        let exp_w = ui.button_width(&exp_lbl).clamp(84.0, 110.0);
        let kinds = ["CSV", "Markdown", "JSON"];
        let seg_w = 210.0f32.min((r.w - board_w - exp_w - 20.0).max(140.0));
        let ctrl_w = board_w + 10.0 + seg_w + 10.0 + exp_w;
        let single_row = r.w >= title_w + ctrl_w + 8.0;
        let hint = tr("tick rows to compare");
        let hint_need = ui.text_width(&hint, 11.5, Font::Regular) + 6.0;
        if single_row && r.w - title_w - ctrl_w - 16.0 >= hint_need {
            ui.label(ui.at(r, title_w, r.w - title_w - ctrl_w - 12.0, r.y + 6.0, 24.0), &hint, 11.5, Font::Regular, t.muted);
        }
        let cy = if single_row { r.y + 4.0 } else { r.y + 34.0 };
        let cx = if single_row { r.w - ctrl_w } else { 0.0 };
        // Too narrow for the three controls on one row: the export pair goes under the button.
        let stacked = !single_row && ctrl_w > r.w;
        let (ex, ey) = if stacked { (0.0, cy + 32.0) } else { (cx + board_w + 10.0, cy) };
        // Narrower still: "Export…" has a row of its own.
        let own_row = stacked && r.w < exp_w + 190.0;
        let seg_w = match (own_row, stacked) {
            (true, _) => r.w.min(210.0),
            (_, true) => (r.w - exp_w - 10.0).min(210.0),
            _ => seg_w,
        };
        let (bx, by) = if own_row { (0.0, ey + 32.0) } else { (ex + seg_w + 10.0, ey) };
        if ui.button_enabled(ui.at(r, cx, board_w, cy, 26.0), &board_lbl, ButtonKind::Normal, !fetching) {
            let name = self.last.as_ref().map(|r| r.model.clone()).or_else(|| self.history.last().map(|r| r.model.clone())).unwrap_or_default();
            let q = name.split('/').next_back().unwrap_or(&name).to_string();
            self.board = Some(Job::spawn(move |_| bench::leaderboard(&q)).named(&tr("Leaderboard")));
        }
        if let Some(j) = self.board.as_mut() {
            match j.done() {
                Some(Ok(rows)) => {
                    self.board_rows = rows.clone();
                    if self.board_rows.is_empty() {
                        self.error = Some(tr("The leaderboard has no entry with that name."));
                    }
                    self.board = None;
                }
                Some(Err(e)) => {
                    self.error = Some(e.clone());
                    self.board = None;
                }
                None => {}
            }
        }
        if let Some(k) = ui.segmented(ui.at(r, ex, seg_w, ey, 26.0), &kinds, self.export_kind) {
            self.export_kind = k;
        }
        if ui.button_enabled(ui.at(r, bx, exp_w, by, 26.0), &exp_lbl, ButtonKind::Normal, !self.history.is_empty()) {
            let ext = ["csv", "md", "json"][self.export_kind];
            modeldive_ui::request_save(&format!("modeldive-benchmarks.{ext}"));
        }
        let mut body = r.pad(0.0, if single_row { 36.0 } else { by + 32.0 - r.y }, 0.0, 0.0);
        // Side-by-side chart of the ticked runs (and leaderboard rows), on metrics they share.
        let picked: Vec<Run> = self.picked.iter().filter_map(|&i| self.history.get(i).cloned()).collect();
        if picked.len() + self.board_rows.len() >= 1 && (picked.len() >= 2 || !self.board_rows.is_empty()) {
            let (chart, rest) = body.take_top(96.0);
            body = rest;
            let mut names: Vec<String> = Vec::new();
            let mut series: Vec<(String, Vec<f64>)> = Vec::new();
            let mut metrics: Vec<String> = picked.iter().flat_map(|r| r.metrics.iter().map(|m| m.name.clone())).collect();
            metrics.extend(self.board_rows.iter().flat_map(|b| b.scores.iter().map(|s| s.0.clone())));
            metrics.sort();
            metrics.dedup();
            metrics.retain(|m| picked.iter().filter(|r| r.metrics.iter().any(|x| &x.name == m)).count() + self.board_rows.iter().filter(|b| b.scores.iter().any(|s| &s.0 == m)).count() >= 1);
            for r in &picked {
                names.push(format!("{} · {}", r.model, r.task));
                series.push((names.last().unwrap().clone(), metrics.iter().map(|m| r.metrics.iter().find(|x| &x.name == m).map(|x| x.value).unwrap_or(f64::NAN)).collect()));
            }
            for b in &self.board_rows {
                series.push((format!("{} ({})", b.model, b.source), metrics.iter().map(|m| b.scores.iter().find(|s| &s.0 == m).map(|s| s.1).unwrap_or(f64::NAN)).collect()));
            }
            let gw = chart.w / metrics.len().max(1) as f32;
            for (mi, m) in metrics.iter().enumerate() {
                let col_top = series.iter().filter_map(|(_, vals)| vals.get(mi).copied()).filter(|v| v.is_finite()).fold(1e-9, f64::max);
                let gx = chart.x + mi as f32 * gw;
                ui.label_center(Rect::new(gx, chart.bottom() - 16.0, gw, 14.0), m, 10.0, Font::Mono, t.muted);
                let bw = ((gw - 12.0) / series.len() as f32).min(28.0);
                for (si, (name, vals)) in series.iter().enumerate() {
                    let v = vals[mi];
                    if !v.is_finite() {
                        continue;
                    }
                    let h = (v / col_top) as f32 * (chart.h - 42.0).max(16.0);
                    let bar = Rect::new(gx + 6.0 + si as f32 * bw, chart.bottom() - 18.0 - h, bw - 2.0, h);
                    ui.canvas.fill_round_rect(bar, 2.0, t.palette[si % 8]);
                    ui.tooltip(bar, format!("{name}\n{m}: {v:.2}"));
                }
            }
            let mut lx = chart.x;
            for (si, (name, _)) in series.iter().enumerate() {
                ui.canvas.fill_round_rect(Rect::new(lx, chart.y + 2.0, 10.0, 10.0), 2.0, t.palette[si % 8]);
                let w = ui.text_width(name, 10.5, Font::Regular).min(260.0) + 6.0;
                ui.label(Rect::new(lx + 14.0, chart.y - 2.0, w, 18.0), name, 10.5, Font::Regular, t.ink2);
                lx += w + 26.0;
                if lx > chart.right() - 100.0 {
                    break;
                }
            }
        }
        use crate::components::table::{Column, Value};
        let cols = [Column::new("", 0.04), Column::new(mark("when"), 0.14), Column::new(mark("model"), 0.19), Column::new(mark("suite"), 0.12), Column::new(mark("task"), 0.16), Column::new(mark("result"), 0.35)];
        // Newest first.
        let history: Vec<(usize, Run)> = self.history.iter().cloned().enumerate().rev().collect();
        let picked = self.picked.clone();
        let cell = |r: usize, c: usize| {
            let (idx, run) = &history[r];
            match c {
                0 => Value::Check(picked.contains(idx)),
                1 => Value::Text(run.when.clone()),
                2 => Value::Text(run.model.clone()),
                3 => Value::Text(run.suite.clone()),
                4 => Value::Text(run.task.clone()),
                _ => Value::Text(run.metrics.iter().take(3).map(|m| format!("{} {}", m.name, m.show())).collect::<Vec<_>>().join(" · ")),
            }
        };
        let ev = self.table.draw(ui, ctx, "bench-history", body, &cols, history.len(), 26.0, &cell, None);
        if let Some((r, _)) = ev.toggled {
            if let Some((idx, _)) = history.get(r) {
                if self.picked.contains(idx) {
                    self.picked.retain(|p| p != idx);
                } else {
                    self.picked.push(*idx);
                }
            }
        }
    }
}

const CLOUD_LETTERS: [&str; 10] = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"];

struct CloudReply {
    text: String,
    usage: crate::assistant::Usage,
    ms: f64,
}

fn cloud_model_name(p: &crate::settings::Provider) -> String {
    if p.model.is_empty() && p.kind == crate::settings::ApiKind::Anthropic {
        "claude-sonnet-5-5".to_string()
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

fn cloud_multiple_choice_tracked(p: &crate::settings::Provider, key: &str, task: &str, items: &[bench::Item], progress: &crate::jobs::Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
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

fn cloud_exact_match_tracked(p: &crate::settings::Provider, key: &str, task: &str, items: &[bench::GenItem], progress: &crate::jobs::Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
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
fn cloud_suite(provider: &crate::settings::Provider, key: &str, suite: &str, source: Source, n: usize, file: &str, p: &crate::jobs::Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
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
        cloud_exact_match_tracked(provider, key, suite, &items, p, each)
    } else {
        let name = task.map(|t| t.name).unwrap_or("custom");
        let mut items: Vec<bench::Item> = rows.map(|r| r.iter().filter_map(|row| bench::read_item(name, row)).collect()).unwrap_or_else(bench::builtin_items);
        if source == Source::Builtin && n > 0 && n < items.len() {
            items.truncate(n);
        }
        cloud_multiple_choice_tracked(provider, key, if source == Source::Builtin { "quick sample" } else { suite }, &items, p, each)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_suite(engine: &Arc<Engine>, suite: &str, source: Source, n: usize, file: &str, speed: (usize, usize, usize, usize), text: &str, max_tokens: usize, p: &crate::jobs::Progress, each: &dyn Fn(&Sample)) -> Result<Run, String> {
    match suite {
        "Speed" => bench::speed(engine, &bench::SpeedConfig { prompt: speed.0, generate: speed.1, repetitions: speed.2, depth: speed.3 }, p),
        "Perplexity" => bench::perplexity(engine, text, 512, p),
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
                bench::exact_match(engine, suite, &items, max_tokens, p, each)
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
        let run = cloud_multiple_choice_tracked(&p, "test-key", "quick sample", &items, &crate::jobs::Progress::default(), &|_| {}).expect("cloud mc");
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
