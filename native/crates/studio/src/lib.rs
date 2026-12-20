//! The ModelDive app: one window, every view of a model, all kept in step.
//!
//! Opening a model reads its header (instant, the weights stay on disk), then every view works
//! from that one open model. The engine that runs it loads once, in the background, the first time
//! a view needs it, and is shared by chat, the lens, attention, attribution and the rest.

pub mod agentlab;
pub mod algos;
pub mod assistant;
pub mod bench;
pub mod bench_encoder;
pub mod bench_audio;
pub mod bench_sound;
pub mod bench_rl;
pub mod bench_gnn;
pub mod bench_rec;
pub mod bench_gen;
pub mod bench_ts;
pub mod bench_image;
pub mod bench_vqa;
pub mod bench_sd;
pub mod bench_t2t;
pub mod catalog;
pub mod crash;
pub mod components;
pub mod demo_model;
pub mod design;
pub mod glossary;
pub mod glossary_forms;
pub mod icon;
pub mod lang;
pub mod mnist16;
pub mod jobs;
pub mod mcp;
pub mod net;
pub mod notes;
pub mod remote;
pub mod report;
pub mod results;
pub mod recordings;
pub mod replay_html;
pub mod pipeline;
pub mod shell;
pub mod server;
pub mod sessions;
pub mod settings;
pub mod text_metrics;
pub mod finetune_job;
pub mod train_job;
pub mod pro;
pub mod trust;
pub mod undo;
pub mod updater;
pub mod util;
pub mod voice;
pub mod views;
pub mod workspace;
pub mod xr;

use crate::lang::{mark, tr, trf};
use std::path::PathBuf;
use std::sync::Arc;

use modeldive_core::{Json, Source};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use jobs::Job;

/// What runs the model: the engine, its tokenizer and its chat template.
pub struct Engine {
    pub model: modeldive_engine::model::Model,
    pub tokenizer: modeldive_engine::Tokenizer,
    pub template: Option<String>,
    pub seconds: f64,
    /// The template takes content as parts (`[{"type": "text", …}]`), as vision-language models' do.
    pub parts: bool,
}

pub use modeldive_engine::kind::ModelKind;

/// The engine's names for the kinds of model, listed here so they are translated.
pub const KIND_TITLES: [&str; 6] = [mark("Text generation"), mark("Translation"), mark("Speech to text"), mark("Vision encoder"), mark("Neural network"), mark("Not runnable")];

/// The open model, shared by every view.
pub struct Opened {
    pub path: PathBuf,
    pub source: Arc<dyn Source>,
    /// The same file as the engine sees it (GGUF names translated).
    pub runnable: Arc<dyn Source>,
    pub summary: Json,
    pub tokens: Option<Arc<Vec<String>>>,
    pub engine: Option<Job<Arc<Engine>>>,
    /// What runs it: text generation, translation, speech or vision.
    pub kind: ModelKind,
    pub kind_description: String,
    /// Set when the engine starts for a model that does not fit in memory.
    pub memory_warning: Option<String>,
    pub translator: Option<Job<Arc<modeldive_engine::seq2seq::Seq2Seq>>>,
    pub listener: Option<Job<Arc<modeldive_engine::whisper::Whisper>>>,
    /// Audio models other than Whisper (wav2vec 2.0 / HuBERT / WavLM, AST, VITS), by `engine::audio_model`.
    pub audio: Option<Job<Arc<modeldive_engine::audio_model::AudioModel>>>,
    /// Cached `audio_model::detect(&self.path)` result computed once when the model opens.
    pub audio_kind: Option<&'static str>,
    pub policy: Option<Job<Arc<modeldive_engine::rl_policy::Policy>>>,
    /// A time-series forecaster (PatchTST, TST, Informer, Autoformer, Chronos, Chronos-Bolt).
    pub forecaster: Option<Job<Arc<modeldive_engine::ts::Forecaster>>>,
    /// A graph neural network (PyG GCN / GraphSAGE / GAT / GIN), by `engine::gnn`.
    pub gnn: Option<Job<Arc<modeldive_engine::gnn::Gnn>>>,
    /// A recommender with its dataset and item map (`views::rec_run`), by `engine::rec`.
    pub rec: Option<Job<Arc<crate::views::rec_run::RecRun>>>,
    /// A GAN or normalising flow (DCGAN, StyleGAN2, Glow, RealNVP), by `engine::gen`.
    pub generative: Option<Job<Arc<modeldive_engine::gen::Gen>>>,
    pub vision: Option<Job<Arc<modeldive_engine::vision::Vision>>>,
    /// Image classifiers and encoders (ViT, DeiT, DINOv2, BEiT, timm), run by `engine::vit`.
    pub vit: Option<Job<Arc<modeldive_engine::vit::Vit>>>,
    /// Whether this vision model is one of those (otherwise the Qwen2.5-VL encoder).
    pub image_classifier: bool,
    /// A two-tower image–text model (CLIP, SigLIP): the See view's zero-shot and similarity tools.
    pub contrastive: bool,
    pub clip: Option<Job<Arc<modeldive_engine::clip::Clip>>>,
    /// A Stable Diffusion pipeline (Generate and Live share it) and the LoRA files (with their
    /// strengths) it was loaded with.
    pub diffusion: Option<(Vec<(String, f32)>, Job<Arc<modeldive_engine::sd_pipe::Pipeline>>)>,
    pub encoder: Option<Job<Arc<modeldive_engine::encoder::Encoder>>>,
    pub network: Option<Job<Arc<modeldive_engine::graph::Network>>>,
    /// Set when the weights are on Hugging Face (nothing runs until the user chooses how).
    pub remote: Option<remote::RemoteModel>,
    /// The registry's family (drives which views the sidebar lists).
    pub family: modeldive_engine::family::Match,
    /// A vision-language model (SmolVLM, LLaVA, Qwen2-VL, PaliGemma): Chat takes pictures, See has Look.
    pub vlm_model: bool,
    pub vlm: Option<Job<Arc<modeldive_engine::vlm::Vlm>>>,
    /// Detected Google DeepMind CellGemma single-cell perturbation model (Gemma 4 E4B + decoders/).
    pub cellgemma: Option<modeldive_engine::bio_cellgemma::CellGemmaInfo>,
}

/// A model runner of some kind, loading in the background.
pub enum Runner<T> {
    Loading(f32, String),
    Ready(Arc<T>),
    Failed(String),
}

fn runner<T: Send + Sync + 'static>(job: &mut Job<Arc<T>>) -> Runner<T> {
    match job.done() {
        None => {
            let (k, m) = job.progress.get();
            Runner::Loading(k, m)
        }
        Some(Ok(v)) => Runner::Ready(v.clone()),
        Some(Err(e)) => Runner::Failed(e.clone()),
    }
}

impl Opened {
    pub fn name(&self) -> String {
        self.summary.get("name").and_then(Json::as_str).unwrap_or("model").to_string()
    }

    /// Why nothing may load yet: a remote model whose run mode is not chosen (or is hosted).
    pub fn remote_gate(&self) -> Option<String> {
        match self.remote.as_ref().map(|r| r.mode) {
            Some(remote::RunMode::Choose) => Some(tr("This model is on Hugging Face. Choose how to run it first: stream it into memory, or use hosted inference.")),
            Some(remote::RunMode::Hosted) => Some(tr("This model runs on Hugging Face servers (hosted inference): use Chat, or Benchmark's comparison.")),
            _ => None,
        }
    }

    /// The translator (encoder-decoder models), loading on first use.
    pub fn translator(&mut self) -> Runner<modeldive_engine::seq2seq::Seq2Seq> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.translator.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the translation model"));
                modeldive_engine::seq2seq::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the translator"))
        });
        runner(job)
    }

    /// The speech recogniser, loading on first use.
    pub fn listener(&mut self) -> Runner<modeldive_engine::whisper::Whisper> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.listener.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the speech model"));
                modeldive_engine::whisper::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the speech model"))
        });
        runner(job)
    }

    /// Whether this model runs through `audio_model` rather than the Whisper listener.
    pub fn audio_runner_kind(&self) -> Option<&'static str> {
        self.audio_kind
    }

    /// The audio model (wav2vec 2.0 family, AST, VITS), loading on first use.
    pub fn audio(&mut self) -> Runner<modeldive_engine::audio_model::AudioModel> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.audio.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the audio model"));
                modeldive_engine::audio_model::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the audio model"))
        });
        runner(job)
    }

    /// The reinforcement-learning policy, loading on first use.
    pub fn policy(&mut self) -> Runner<modeldive_engine::rl_policy::Policy> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.policy.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the policy"));
                modeldive_engine::rl_policy::Policy::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the policy"))
        });
        runner(job)
    }

    /// The graph neural network, loading on first use.
    pub fn gnn(&mut self) -> Runner<modeldive_engine::gnn::Gnn> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.gnn.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the graph network"));
                modeldive_engine::gnn_load::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the graph network"))
        });
        runner(job)
    }

    /// The recommender and its dataset, loading on first use.
    pub fn rec(&mut self) -> Runner<crate::views::rec_run::RecRun> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.rec.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the recommender"));
                crate::views::rec_run::open(&path).map(Arc::new)
            })
            .named(&tr("Loading the recommender"))
        });
        runner(job)
    }

    /// The GAN or normalising flow, loading on first use.
    pub fn generative(&mut self) -> Runner<modeldive_engine::gen::Gen> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.generative.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the generative model"));
                modeldive_engine::gen::Gen::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the generative model"))
        });
        runner(job)
    }

    /// The time-series forecaster, loading on first use.
    pub fn forecaster(&mut self) -> Runner<modeldive_engine::ts::Forecaster> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.forecaster.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the forecaster"));
                modeldive_engine::ts::Forecaster::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the forecaster"))
        });
        runner(job)
    }

    /// The text encoder (BERT family), loading on first use.
    pub fn encoder(&mut self) -> Runner<modeldive_engine::encoder::Encoder> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.encoder.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the encoder"));
                modeldive_engine::encoder::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the encoder"))
        });
        runner(job)
    }

    /// The vision encoder, loading on first use.
    pub fn vision(&mut self) -> Runner<modeldive_engine::vision::Vision> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.vision.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the vision encoder"));
                modeldive_engine::vision::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the vision encoder"))
        });
        runner(job)
    }

    /// The image classifier or encoder (ViT family), loading on first use.
    pub fn vit(&mut self) -> Runner<modeldive_engine::vit::Vit> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.vit.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the image model"));
                modeldive_engine::vit::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the image model"))
        });
        runner(job)
    }

    /// The vision-language model (tower + connector + LLM), loading on first use.
    pub fn vlm(&mut self) -> Runner<modeldive_engine::vlm::Vlm> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.vlm.get_or_insert_with(|| {
            Job::spawn_model(move |p| {
                p.set(0.2, tr("Reading the vision tower, connector and language model"));
                modeldive_engine::vlm::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the vision-language model"))
        });
        runner(job)
    }

    /// The two-tower image–text model (CLIP, SigLIP), loading on first use.
    /// The diffusion pipeline with these LoRA adapters merged, loading (or reloading, when the
    /// adapters changed) on first use.
    pub fn diffusion(&mut self, loras: &[(String, f32)]) -> Runner<modeldive_engine::sd_pipe::Pipeline> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        if self.diffusion.as_ref().is_some_and(|(l, _)| l.as_slice() != loras) {
            // Drop the old pipeline first: two UNets at once may not fit.
            self.diffusion = None;
        }
        let path = self.path.clone();
        let list = loras.to_vec();
        let (_, job) = self.diffusion.get_or_insert_with(|| {
            let adapters: Vec<modeldive_engine::sd_lora::Adapter> = list.iter().map(|(f, s)| modeldive_engine::sd_lora::Adapter { path: f.into(), strength: *s }).collect();
            let job = Job::spawn_model(move |p| {
                p.set(0.1, if adapters.is_empty() { tr("Loading the UNet, VAE and text encoder") } else { tr("Loading the pipeline and merging the LoRA weights") });
                modeldive_engine::sd_pipe::set_available_memory(modeldive_ui::sys::memory_available().unwrap_or(0));
                modeldive_engine::sd_pipe::Pipeline::open_with(&path, &adapters).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the pipeline"));
            (list, job)
        });
        runner(job)
    }

    pub fn clip(&mut self) -> Runner<modeldive_engine::clip::Clip> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let path = self.path.clone();
        let job = self.clip.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the image and text towers"));
                modeldive_engine::clip::open(&path).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the image–text model"))
        });
        runner(job)
    }

    /// The general network runner (CNNs, recurrent nets, MLPs…), loading on first use.
    pub fn network(&mut self) -> Runner<modeldive_engine::graph::Network> {
        if let Some(msg) = self.remote_gate() {
            return Runner::Failed(msg);
        }
        let source = self.source.clone();
        let job = self.network.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the network"));
                modeldive_engine::graph::Network::from_source(source.as_ref()).map(Arc::new).map_err(|e| e.to_string())
            })
            .named(&tr("Loading the network"))
        });
        runner(job)
    }

    /// Start loading the engine if nothing has yet; returns it once ready.
    pub fn engine(&mut self) -> Option<Arc<Engine>> {
        if self.remote_gate().is_some() {
            return None;
        }
        if self.engine.is_none() && self.vlm_model {
            // A vision-language model chats in text with its language half (the assistant uses it).
            let runnable = self.runnable.clone();
            self.engine = Some(Job::spawn(move |p| load_vlm_engine(runnable.as_ref(), p).map(Arc::new)).named(&tr("Loading the model")));
        }
        if self.engine.is_none() && self.kind != ModelKind::TextGeneration && self.kind != ModelKind::Unknown {
            let msg = lang::trf("This is a {} model ({}). Use the {} view to run it.", &[&lang::tr_dyn(self.kind.title()).to_lowercase(), &self.kind_description, &lang::tr(match self.kind {
                ModelKind::Translation => mark("Text to text"),
                ModelKind::SpeechToText => mark("Listen"),
                ModelKind::VisionEncoder => mark("See"),
                ModelKind::Encoder => mark("Encode"),
                ModelKind::Network(_) => mark("Live network"),
                ModelKind::ImageGeneration => mark("Generate"),
                ModelKind::TextToSpeech => mark("Speak"),
                ModelKind::Policy => mark("Live"),
                ModelKind::Forecaster => mark("Forecast"),
                ModelKind::Gnn => mark("Graph"),
                ModelKind::Recommender => mark("Recommend"),
                ModelKind::Generative => mark("Generate"),
                _ => mark("Run"),
            })]);
            self.engine = Some(Job::spawn(move |_| Err(msg)));
        }
        if self.engine.is_none() {
            // Say so before a model that cannot fit starts: it still runs (weights are mapped and
            // paged from disk), but slowly, and the user should know.
            let bytes = self.summary.get("bytes").and_then(Json::as_f64).unwrap_or(0.0);
            let avail = modeldive_ui::sys::memory_available().unwrap_or(u64::MAX) as f64;
            let total = modeldive_ui::sys::memory_installed().unwrap_or(u64::MAX) as f64;
            self.memory_warning = if bytes > total * 0.95 {
                Some(trf("This model is {} — more than this computer's {} of memory. It will run from disk, slowly. The Hardware view has the details.", &[&util::bytes(bytes), &util::bytes(total)]))
            } else if bytes > avail {
                Some(trf("This model is {}, and only {} of memory is free right now. It will run, with parts read from disk as needed; closing other apps will make it faster.", &[&util::bytes(bytes), &util::bytes(avail)]))
            } else {
                None
            };
            let runnable = self.runnable.clone();
            self.engine = Some(Job::spawn(move |p| load_engine(runnable.as_ref(), p).map(Arc::new)).named(&tr("Loading the model")));
        }
        self.engine.as_mut().and_then(|j| j.ok().cloned())
    }

    /// The state the status bar shows: the LLM engine for text generators, otherwise whichever
    /// specialised runner (translator, encoder…) this model uses — never the engine's "use the
    /// other view" refusal.
    pub fn status_state(&mut self) -> EngineState {
        if matches!(self.kind, ModelKind::TextGeneration | ModelKind::Unknown) {
            return self.engine_state();
        }
        fn job_state<T: Send + Sync + 'static>(j: &mut Job<T>) -> EngineState {
            match j.done() {
                None => EngineState::Loading(j.progress.get().0, j.progress.get().1),
                Some(Ok(_)) => EngineState::Ready,
                Some(Err(e)) => EngineState::Failed(e.clone()),
            }
        }
        fn state<T: Send + Sync + 'static>(j: &mut Option<Job<Arc<T>>>) -> Option<EngineState> {
            j.as_mut().map(job_state)
        }
        state(&mut self.vlm)
            .or_else(|| state(&mut self.translator))
            .or_else(|| state(&mut self.encoder))
            .or_else(|| state(&mut self.listener))
            .or_else(|| state(&mut self.audio))
            .or_else(|| state(&mut self.vision))
            .or_else(|| state(&mut self.vit))
            .or_else(|| state(&mut self.clip))
            .or_else(|| self.diffusion.as_mut().map(|(_, j)| job_state(j)))
            .or_else(|| state(&mut self.gnn))
            .or_else(|| state(&mut self.rec))
            .or_else(|| state(&mut self.generative))
            .or_else(|| state(&mut self.network))
            .or_else(|| state(&mut self.policy))
            .or_else(|| state(&mut self.forecaster))
            .unwrap_or(EngineState::NotStarted)
    }

    pub fn engine_state(&mut self) -> EngineState {
        match self.engine.as_mut() {
            None => EngineState::NotStarted,
            Some(j) => match j.done() {
                None => EngineState::Loading(j.progress.get().0, j.progress.get().1),
                Some(Ok(_)) => EngineState::Ready,
                Some(Err(e)) => EngineState::Failed(e.clone()),
            },
        }
    }
}

/// Load the engine for a model (weights stay mapped from disk).
pub fn load_engine(runnable: &dyn Source, p: &jobs::Progress) -> Result<Engine, String> {
    p.set(0.0, tr("Reading the weights"));
    let started = std::time::Instant::now();
    let model = modeldive_engine::model::Model::load(runnable, &|f, m| p.set(f as f32, m.to_string())).map_err(|e| e.to_string())?;
    p.set(0.9, tr("Reading the tokenizer"));
    let tokenizer = modeldive_engine::gguf::tokenizer(runnable).map_err(|e| e.to_string())?;
    let template = modeldive_engine::gguf::chat_template(runnable);
    Ok(Engine { model, tokenizer, template, seconds: started.elapsed().as_secs_f64(), parts: false })
}

/// A vision-language model's language half as a text engine (the assistant's "open model"): the
/// decoder from `text_config`, the tokenizer and the processor's chat template, which takes parts.
pub fn load_vlm_engine(runnable: &dyn Source, p: &jobs::Progress) -> Result<Engine, String> {
    let mut e = load_engine(runnable, p)?;
    let folder = runnable.folder();
    let read = |f: &str| std::fs::read_to_string(folder.join(f)).ok().and_then(|t| modeldive_core::Json::parse(&t).ok());
    let shipped = read("chat_template.json").and_then(|j| j.get("chat_template").and_then(modeldive_core::Json::as_str).map(String::from)).or_else(|| std::fs::read_to_string(folder.join("chat_template.jinja")).ok());
    if shipped.is_some() {
        e.template = shipped;
    }
    e.parts = e.template.is_some();
    Ok(e)
}

pub enum EngineState {
    NotStarted,
    Loading(f32, String),
    Ready,
    Failed(String),
}

/// Shared in-app software update state owned by `Ctx` so `Studio::poll`, the Topbar badge, and
/// the `About` view always stay 100% in sync (even when navigating away during a download).
#[derive(Default)]
pub struct UpdateState {
    pub check: Option<Job<Option<updater::ReleaseInfo>>>,
    pub download: Option<Job<updater::InstallOutcome>>,
    pub info: Option<updater::ReleaseInfo>,
    pub status: Option<String>,
    pub restart_at: Option<std::time::Instant>,
    pub request_check: bool,
    pub request_download: Option<updater::ReleaseInfo>,
    pub modal_open: bool,
    pub modal_just_opened: bool,
    pub banner_dismissed: bool,
    pub background_check: bool,
    pub monitor_enabled: bool,
    pub last_auto_check: Option<std::time::Instant>,
}

impl UpdateState {
    pub fn busy(&self) -> bool {
        self.check.is_some() || self.download.is_some() || self.restart_at.is_some()
    }

    /// The available update if one exists and has not been explicitly skipped by the user.
    pub fn visible_update(&self, settings: &settings::Settings) -> Option<&updater::ReleaseInfo> {
        self.info.as_ref().filter(|rel| settings.skipped_update_version != rel.version)
    }
}

pub struct Ctx {
    pub model: Option<Opened>,
    pub opening: Option<Job<Opened>>,
    pub recent: Vec<String>,
    /// A second model for comparisons.
    pub other: Option<Opened>,
    pub notice: Option<(String, f64)>,
    /// The kind of `notice`, keyed by its text: a notice set directly on `notice` (older call
    /// sites) has no entry and shows as an error. Set both with `Ctx::notify`.
    pub notice_kind: Option<(modeldive_ui::NoticeKind, String)>,
    pub settings: settings::Settings,
    /// A question for the assistant from a view, sent at once.
    pub ask: Option<String>,
    /// A question put in the assistant's input to edit, with something attached (label, data):
    /// "Ask AI" in a view header, "Ask the assistant" in an "Open in…" menu.
    pub ask_draft: Option<(String, Option<(String, String)>)>,
    /// What the user is looking at, shared by every view (kept per model).
    pub ws: workspace::Workspace,
    /// A hand-off asked for this frame (`open_in`), carried out by the shell after drawing.
    pub go: Option<workspace::Target>,
    /// The views that apply to the open model (English names), for hand-offs to offer only those.
    pub views_here: Vec<&'static str>,
    /// The capability catalog, for views that call it (Serve's "Try it").
    pub api: Option<catalog::owner::Handle>,
    /// The local server as the shell runs it (the Serve view shows it).
    pub server: Option<ServerInfo>,
    pub server_error: Option<String>,
    /// Client tokens (Settings API-clients tab and Serve manage them; the server checks them).
    pub clients: Option<Arc<catalog::clients::Clients>>,
    /// Set by Serve when the user rotates the app API token so `Studio::server_tick` refreshes
    /// `clients` and the running server immediately.
    pub token_rotated: Option<String>,
    /// Set by views that actually render client tokens (e.g. Settings → API clients), so opening
    /// Settings → General never touches the OS Keychain for the API token.
    pub need_clients: bool,
    /// Questions from clients waiting for the user (the confirmation sheet).
    pub confirm: Option<Arc<catalog::confirm::Confirmer>>,
    /// A token just made, shown once: (client name, token).
    pub new_token: Option<(String, String)>,
    /// Pipeline block outputs by input hash, shared by the canvas and `pipeline.run`.
    pub pipeline_cache: pipeline::exec::Cache,
    /// A pipeline handed to the canvas ("Open in canvas" from a view's recipe).
    pub to_canvas: Option<pipeline::Pipeline>,
    /// Headset mode (the Headset view drives it; `Studio::xr_tick` runs it).
    pub xr: xr::XrCtx,
    /// Extra models running beside the open one (the Models view; headset live towers).
    pub sessions: sessions::Sessions,
    /// Shared software update state (polled by `Studio::poll`, rendered by Topbar & About).
    pub update: UpdateState,
}

/// What the Serve view shows about the running server.
#[derive(Clone)]
pub struct ServerInfo {
    pub port: u16,
    pub has_engine: bool,
    pub sessions: usize,
    pub log: Arc<std::sync::Mutex<Vec<server::LogLine>>>,
    pub served: u64,
}

impl Ctx {
    /// Show a transient notice of this kind at the bottom of the window.
    pub fn notify(&mut self, kind: modeldive_ui::NoticeKind, msg: impl Into<String>) {
        let msg = msg.into();
        self.notice_kind = Some((kind, msg.clone()));
        self.notice = Some((msg, 0.0));
    }

    /// The kind of the notice now showing (Error for notices set without a kind).
    pub fn notice_kind_of(&self, msg: &str) -> modeldive_ui::NoticeKind {
        match &self.notice_kind {
            Some((k, m)) if m == msg => *k,
            _ => modeldive_ui::NoticeKind::Error,
        }
    }

    /// Go to `view` with this selection (the one way views hand work to each other).
    pub fn open_in(&mut self, view: &str, mut target: workspace::Target) {
        target.view = view.to_string();
        self.go = Some(target);
    }

    /// A Ctx with nothing open (tests, and the start of the app).
    pub fn new(settings: settings::Settings, recent: Vec<String>) -> Ctx {
        let mut ctx = Ctx { model: None, opening: None, recent, other: None, notice: None, notice_kind: None, settings, ask: None, ask_draft: None, ws: workspace::Workspace::default(), go: None, views_here: Vec::new(), api: None, server: None, server_error: None, clients: None, token_rotated: None, need_clients: false, confirm: None, new_token: None, pipeline_cache: Default::default(), to_canvas: None, xr: Default::default(), sessions: Default::default(), update: UpdateState::default() };
        // MODELDIVE_NOTICE=kind:text shows a notice from the first frame (snapshots of the kinds).
        if let Some((k, m)) = std::env::var("MODELDIVE_NOTICE").ok().as_deref().and_then(|v| v.split_once(':')) {
            let kind = match k {
                "info" => modeldive_ui::NoticeKind::Info,
                "success" => modeldive_ui::NoticeKind::Success,
                "warning" => modeldive_ui::NoticeKind::Warning,
                _ => modeldive_ui::NoticeKind::Error,
            };
            ctx.notify(kind, lang::tr_dyn(m));
        }
        ctx
    }
}

pub fn open(path: PathBuf) -> Job<Opened> {
    Job::spawn(move |p| open_now(path, p)).named(&tr("Opening"))
}

/// Generate (if needed) and open the built-in instant <1 MB demo Transformer off the UI thread.
pub fn open_demo() -> Job<Opened> {
    Job::spawn(move |p| {
        p.set(0.1, tr("Preparing demo model"));
        let dir = crate::demo_model::ensure()?;
        open_now(dir, p)
    })
    .named(&tr("Opening demo model"))
}

/// Open chosen files of a Hub repository (weights stay on the server).
pub fn open_remote(info: modeldive_core::remote::hub::RepoInfo, chosen: Vec<String>) -> Job<Opened> {
    Job::spawn(move |p| {
        let path = modeldive_core::remote::hub::materialize(&info, &chosen, &|k, f| p.set(0.05 + 0.5 * k, trf("Fetching {}", &[&f]))).map_err(|e| remote::explain(&e))?;
        open_now(path, p)
    })
    .named(&tr("Opening"))
}

/// Open a Kaggle model variation version (large files stay on Kaggle, read by range).
pub fn open_kaggle(spec: modeldive_core::remote::kaggle::Spec, version: u32, files: Vec<modeldive_core::remote::kaggle::KFile>, licence: String) -> Job<Opened> {
    Job::spawn(move |p| {
        let path = modeldive_core::remote::kaggle::materialize_model(&spec, version, &files, &licence, &|k, f| p.set(0.05 + 0.5 * k, trf("Fetching {}", &[&f]))).map_err(|e| remote::explain(&e))?;
        open_now(path, p)
    })
    .named(&tr("Opening"))
}

fn open_now(path: PathBuf, p: &jobs::Progress) -> Result<Opened, String> {
    {
        // `hf://…`, a Hub URL or an https file: a stub folder whose weights stay on the server.
        let path = match modeldive_core::remote::hub::resolve(&path.to_string_lossy(), &|k, f| p.set(0.05 + 0.5 * k, trf("Fetching {}", &[&f]))) {
            Some(r) => r.map_err(|e| remote::explain(&e))?,
            None => path,
        };
        let remote = remote::RemoteModel::of(&path);
        if let Some(r) = &remote {
            modeldive_core::remote::reset_stats(r.total);
        }
        p.set(0.6, tr("Reading the file"));
        let source: Arc<dyn Source> = Arc::from(modeldive_core::open(&path).map_err(|e| remote::explain_text(&e.to_string()))?);
        let runnable: Arc<dyn Source> = if source.format() == "gguf" {
            Arc::from(modeldive_engine::gguf::open(&path).map_err(|e| e.to_string())?)
        } else {
            source.clone()
        };
        p.set(0.6, tr("Summarising"));
        let mut summary = modeldive_core::summary::summarize(source.as_ref());
        let tokens = modeldive_core::tokens::tokens(source.as_ref()).map(Arc::new);
        let detected = modeldive_engine::kind::detect(&path);
        summary.insert("runs_as", detected.kind.title());
        summary.insert("runs_as_description", detected.description.clone());
        // Hugging Face cache blobs are named by their hash; the repo's folder says what they are.
        let name = summary.get("name").and_then(Json::as_str).unwrap_or("").to_string();
        if name.len() >= 32 && name.chars().all(|c| c.is_ascii_hexdigit()) || name == "model" || name.is_empty() {
            if let Some(repo) = path.ancestors().find_map(|a| a.file_name().and_then(|n| n.to_str()).filter(|n| n.starts_with("models--")).map(|n| n.trim_start_matches("models--").replace("--", "/"))) {
                summary.insert("name", repo);
            } else if let Some(parent) = path.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).filter(|_| name == "model") {
                summary.insert("name", format!("{parent}/model"));
            }
        }
        if let Some(r) = &remote {
            if !r.repo.is_empty() {
                summary.insert("name", r.repo.clone());
            }
            summary.insert("remote", modeldive_core::obj! { "repo" => r.repo.clone(), "revision" => r.revision.clone(), "sha" => r.sha.clone(), "total" => r.total });
        }
        if detected.kind != modeldive_engine::kind::ModelKind::Unknown && summary.at(&["kind", "label"]).and_then(Json::as_str).is_none_or(|l| l.starts_with("Unknown")) {
            summary.insert("kind", modeldive_core::obj! { "label" => detected.kind.title(), "confidence" => 1.0, "reasons" => Json::Array(vec![Json::from(detected.description.clone())]) });
        }
        let family = if detected.kind == ModelKind::Policy {
            // An SB3 zip opens as an archive: name it after the file, not the unpacked folder.
            summary.insert("name", path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
            detected.family.clone()
        } else if detected.kind == ModelKind::Forecaster || detected.kind == ModelKind::Gnn || detected.kind == ModelKind::Generative || detected.kind == ModelKind::Recommender {
            detected.family.clone()
        } else {
            crate::views::model::family_of(source.as_ref())
        };
        let contrastive = detected.kind == ModelKind::VisionEncoder && modeldive_engine::clip::supports(&source.folder(), &source.config());
        let vlm_model = detected.kind == ModelKind::VisionEncoder && modeldive_engine::vlm::supports(&source.config());
        let image_classifier = !vlm_model && !contrastive && detected.kind == ModelKind::VisionEncoder && modeldive_engine::vit::supports(&source.config());
        let cellgemma = modeldive_engine::bio_cellgemma::detect(&path, &source.config());
        let audio_kind = modeldive_engine::audio_model::detect(&path).filter(|k| *k != "whisper");
        Ok(Opened { path, source, runnable, summary, tokens, engine: None, kind: detected.kind, kind_description: detected.description, memory_warning: None, translator: None, listener: None, audio: None, audio_kind, policy: None, forecaster: None, gnn: None, rec: None, generative: None, vision: None, vit: None, image_classifier, contrastive, clip: None, diffusion: None, encoder: None, network: None, remote, family, vlm_model, vlm: None, cellgemma })
    }
}

pub struct Studio {
    pub ctx: Ctx,
    pub section: usize,
    pub(crate) views: Vec<Box<dyn views::View>>,
    /// The capability catalog's owner side: API, MCP and assistant calls arrive here.
    pub(crate) api: Option<catalog::owner::Owner>,
    /// No window: the headless owner thread (`catalog::headless`).
    pub headless: bool,
    /// A snapshot is being drawn (its frames must not take API calls), in this theme.
    pub(crate) in_snapshot: bool,
    pub(crate) snapshot_dark: Option<bool>,
    /// A theme fixed from outside (the `snapshot --theme` command), over the setting.
    forced_dark: Option<bool>,
    /// The local server (API, MCP, OpenAI routes) while it runs in the window.
    pub server: Option<server::Server>,
    pub server_error: Option<(u16, String)>,
    pub(crate) api_token: Option<String>,
    /// View → the API call waiting on it: jobs the view starts while drawing are that call's.
    pub(crate) view_origin: std::collections::HashMap<&'static str, u64>,
    sidebar_scroll: u64,
    assistant: assistant::Assistant,
    saved: settings::Settings,
    /// When settings last changed, to debounce disk writes while dragging sliders or resizing.
    settings_dirty_at: Option<std::time::Instant>,
    /// The workspace as last saved, to write it only when it changes (debounced while dragging).
    saved_ws: workspace::Workspace,
    ws_dirty_at: Option<std::time::Instant>,
    pub history: workspace::History,
    pub(crate) undo: undo::UndoManager,
    history_dirty_at: Option<std::time::Instant>,
    text_field_focused: bool,
    suppress_undo_capture: bool,
    sidebar_state: shell::sidebar::SidebarState,
    palette: shell::palette::Palette,
    /// The status bar's list of running jobs is open.
    jobs_open: bool,
    /// Narrow-window Topbar `⋯` overflow menu is open.
    pub(crate) topbar_overflow: bool,
    /// The unified History popover (Visited, Actions, Results).
    pub results: shell::history::History,
    /// "Open from Hugging Face…".
    pub hub: shell::hub::HubBrowser,
    pub kaggle: shell::kaggle::KaggleBrowser,
    /// Interactive App Tour with real-time motion graphics.
    pub tour: shell::tour::Tour,
    /// Personalised 3-step onboarding pipeline (tunes layout, guides & starter workspace).
    pub onboarding: shell::onboarding::Onboarding,
    /// Queued first-run onboarding that opens automatically as soon as the launch intro finishes.
    pending_first_run_onboarding: bool,
    /// Queued first-run tour that opens automatically as soon as the launch intro finishes.
    pending_first_run_tour: bool,
    /// Branded animated launch intro (SVG-drawn ModelDive logo + "an [Afify] application" footer).
    pub intro: shell::intro::Intro,
    /// Incremental workspace warm-up cursor stepped once per frame while `intro.is_opaque()` so
    /// the dissolve into Welcome hits warm CoreText & icon caches with zero frame drop.
    intro_warm_step: u8,
    /// Unified Import & Export hub (portable `.modeldive.json` bundles, models, reports, notes).
    pub port: shell::port::Port,
    /// Non-blocking background scan of local Ollama / LM Studio / Hugging Face models for Welcome.
    pub(crate) welcome_zoo_stream: Option<jobs::Stream<modeldive_analysis::zoo::Entry>>,
    pub(crate) welcome_zoo: Vec<modeldive_analysis::zoo::Entry>,
    pub(crate) welcome_zoo_started: bool,
    /// When no model is open, true while showing the Welcome/Home screen instead of a view.
    pub(crate) showing_welcome: bool,
    /// Optional side-by-side companion view synced via `ctx.ws` (split-pane investigation workspace).
    pub(crate) split_view: Option<usize>,
    split_ratio: f32,
    split_dragging: bool,
    /// Cached companion dropdown list keyed by `(primary_idx, split_idx, has_model, lang_code)`.
    split_dd_cache: Option<((usize, usize, bool, &'static str), Vec<usize>, Vec<String>)>,
    /// Active Goal-Driven Guided Workflow stepper pinned under the top bar.
    pub(crate) workflow: shell::workflows::WorkflowState,
    /// Background research report export job (avoids blocking UI thread on `results.jsonl` / I/O).
    report_job: Option<jobs::Job<String>>,
    /// Timestamp of first close attempt while jobs were running (second click within 5 s closes).
    close_warned_at: Option<std::time::Instant>,
    /// Each view's own recorder strip (Live everywhere): playhead and open/closed (None = open
    /// while the view records, closed otherwise).
    pub(crate) rec_inline: std::collections::HashMap<&'static str, (components::recorder::Replay, Option<bool>)>,
    /// Headset mode while it runs.
    pub xr: Option<xr::Xr>,
}

impl Studio {
    pub fn new(path: Option<PathBuf>) -> Studio {
        let recent = util::load_recent();
        let mut settings = settings::Settings::load();
        settings.apply_at_launch();
        settings.apply_hub();
        if settings.language.is_empty() {
            settings.language = lang::system().to_string();
        }
        lang::set(&settings.language);
        lang::set_western_digits(settings.western_digits);
        if std::env::var_os("MODELDIVE_ASSISTANT").is_some() {
            settings.assistant_open = true;
        }
        let saved = settings.clone();
        let mut ctx = Ctx::new(settings, recent);
        let mut initial_bundle: Option<PathBuf> = None;
        let showing_welcome = match &path {
            None => true,
            Some(p) if shell::port::is_bundle_path(p) => {
                initial_bundle = Some(p.clone());
                true
            }
            Some(_) => false,
        };
        if let Some(p) = path {
            if initial_bundle.is_none() {
                ctx.opening = Some(open(p));
            }
        }
        modeldive_ui::sys::prewarm_gpu();
        shell::topbar::prewarm_icon();
        let initial_focus = if ctx.settings.is_advanced() {
            shell::sidebar::FocusMode::All
        } else {
            shell::sidebar::FocusMode::Simple
        };
        let (history, saved_undo) = workspace::History::load_with_undo();
        let baseline = undo::AppSnapshot::capture(&ctx.settings, &ctx.ws, initial_focus, None);
        let mut undo_mgr = undo::UndoManager::new(baseline);
        if let Some(uj) = saved_undo {
            undo_mgr.load_json(&uj);
        }
        let mut sidebar_state = shell::sidebar::SidebarState::default();
        sidebar_state.focus = initial_focus;
        let studio = Studio { ctx, section: 0, views: views::all(), api: Some(catalog::owner::Owner::new()), headless: false, in_snapshot: false, snapshot_dark: None, forced_dark: None, server: None, server_error: None, api_token: None, view_origin: Default::default(), sidebar_scroll: modeldive_ui::id("sidebar"), assistant: assistant::Assistant::default(), saved, settings_dirty_at: None, saved_ws: workspace::Workspace::default(), ws_dirty_at: None, history, undo: undo_mgr, history_dirty_at: None, text_field_focused: false, suppress_undo_capture: false, sidebar_state, palette: Default::default(), jobs_open: false, topbar_overflow: false, results: Default::default(), hub: Default::default(), kaggle: Default::default(), tour: Default::default(), onboarding: Default::default(), pending_first_run_onboarding: false, pending_first_run_tour: false, intro: Default::default(), intro_warm_step: 0, port: Default::default(), welcome_zoo_stream: None, welcome_zoo: Vec::new(), welcome_zoo_started: false, showing_welcome, split_view: None, split_ratio: 0.50, split_dragging: false, split_dd_cache: None, workflow: Default::default(), report_job: None, close_warned_at: None, rec_inline: Default::default(), xr: None };
        // MODELDIVE_HUB=words|owner/name: open the Hugging Face browser (snapshots and flows).
        let mut studio = studio;
        studio.ctx.api = studio.api_handle();
        if let Some(bp) = initial_bundle {
            studio.port.open_dropped_bundle(&bp, &mut studio.ctx);
        }
        // MODELDIVE_KAGGLE=words|models:words|kaggle://…: open the Kaggle browser (snapshots).
        if let Ok(q) = std::env::var("MODELDIVE_KAGGLE") {
            studio.kaggle.show(&q);
        }
        if let Ok(q) = std::env::var("MODELDIVE_HUB") {
            studio.hub.show(&q);
        }
        // MODELDIVE_PORT=import|export: open the Import & Export modal (snapshots).
        if let Ok(tab) = std::env::var("MODELDIVE_PORT") {
            if tab.eq_ignore_ascii_case("export") {
                studio.port.show(shell::port::Tab::Export);
            } else if !tab.is_empty() && tab != "0" {
                studio.port.show(shell::port::Tab::Import);
            }
        }
        // MODELDIVE_INTRO=1 (and optional MODELDIVE_INTRO_AT=0.0..1.0): preview the launch intro.
        if std::env::var("MODELDIVE_INTRO").as_deref() == Ok("1") {
            if let Some(at) = std::env::var("MODELDIVE_INTRO_AT").ok().and_then(|s| s.parse::<f32>().ok()) {
                studio.intro.freeze_at(at);
            } else {
                studio.intro.play();
            }
        }
        // MODELDIVE_TOUR=1 (and optional MODELDIVE_TOUR_STEP=0..7): open the interactive app tour.
        if std::env::var("MODELDIVE_TOUR").as_deref() == Ok("1") {
            let step = std::env::var("MODELDIVE_TOUR_STEP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            studio.tour.show(step);
        }
        // MODELDIVE_ONBOARDING=1 (and optional MODELDIVE_ONBOARDING_STEP=0..2): open onboarding wizard.
        if std::env::var("MODELDIVE_ONBOARDING").as_deref() == Ok("1") {
            let step = std::env::var("MODELDIVE_ONBOARDING_STEP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            studio.open_onboarding();
            studio.onboarding.go_step(step);
        }
        // MODELDIVE_HISTORY=visited|actions|results: open the unified History popover (snapshots).
        if let Ok(tab) = std::env::var("MODELDIVE_HISTORY") {
            let ht = if tab.eq_ignore_ascii_case("actions") {
                Some(shell::history::HistoryTab::Actions)
            } else if tab.eq_ignore_ascii_case("results") {
                Some(shell::history::HistoryTab::Results)
            } else if !tab.is_empty() && tab != "0" {
                Some(shell::history::HistoryTab::Visited)
            } else {
                None
            };
            if let Some(ht) = ht {
                studio.results.open_at(ht, true);
            }
        }
        studio
    }

    /// Switch the entire app between Simple (calm, default) and Advanced (all 92 pro views & controls).
    pub fn set_advanced_layout(&mut self, advanced: bool) {
        self.ctx.settings.advanced_controls = advanced;
        self.sidebar_state.focus = if advanced {
            shell::sidebar::FocusMode::All
        } else {
            shell::sidebar::FocusMode::Simple
        };
    }

    /// Configure interactive desktop launch choreography: plays the branded SVG launch intro and,
    /// on the user's first run (`!settings.onboarding_done`), opens the personalised Onboarding
    /// wizard right as the intro finishes dissolving (or the App Tour if already onboarded with
    /// `!settings.tour_seen`). Never runs for CLI commands, snapshots, or tests.
    pub fn prepare_desktop_launch(&mut self) {
        let suppressed = std::env::var_os("MODELDIVE_STARTUP_PROBE").is_some()
            || std::env::var_os("MODELDIVE_RECTS_OUT").is_some()
            || std::env::var_os("MODELDIVE_VIEW").is_some()
            || std::env::var_os("MODELDIVE_CONFIRM_DEMO").is_some();
        // Sync sidebar focus with the persisted Simple (default) vs Advanced layout setting.
        if !suppressed {
            self.sidebar_state.focus = if self.ctx.settings.is_advanced() {
                shell::sidebar::FocusMode::All
            } else {
                shell::sidebar::FocusMode::Simple
            };
        }
        let modal_blocking = self.port.open || self.hub.open || self.kaggle.open;
        if !suppressed && !modal_blocking {
            let explicit_modal = std::env::var("MODELDIVE_TOUR").as_deref() == Ok("1")
                || std::env::var("MODELDIVE_ONBOARDING").as_deref() == Ok("1");
            if !self.intro.active && !explicit_modal && std::env::var("MODELDIVE_INTRO").as_deref() != Ok("0") {
                self.intro.play();
            }
            let first_run_disabled = std::env::var("MODELDIVE_FIRST_RUN").as_deref() == Ok("0");
            let tour_disabled = first_run_disabled || std::env::var("MODELDIVE_TOUR").as_deref() == Ok("0");
            let onboarding_disabled = first_run_disabled || std::env::var("MODELDIVE_ONBOARDING").as_deref() == Ok("0");
            if !self.ctx.settings.onboarding_done && !self.onboarding.open && !self.tour.open && !onboarding_disabled {
                if self.intro.active {
                    self.pending_first_run_onboarding = true;
                } else {
                    self.open_onboarding();
                }
            } else if !self.ctx.settings.tour_seen && !self.tour.open && !self.onboarding.open && !tour_disabled {
                if self.intro.active {
                    // Start Chapter 1 cleanly at t=0 the instant the intro finishes fading out.
                    self.pending_first_run_tour = true;
                } else {
                    self.open_tour(0);
                }
            } else if self.ctx.settings.onboarding_done
                && self.ctx.model.is_none()
                && self.ctx.opening.is_none()
                && !self.ctx.settings.start_view.is_empty()
            {
                let sv = self.ctx.settings.effective_start_view();
                if sv == "Home" {
                    self.go_home();
                } else {
                    self.select(sv);
                }
            }
        }
        if !suppressed {
            self.ctx.update.monitor_enabled = true;
            if self.ctx.settings.auto_update_check {
                if self.ctx.update.info.is_none() {
                    if let Some(cached) = updater::load_cached_update() {
                        self.ctx.update.status = Some(trf("ModelDive {} is available!", &[&cached.version]));
                        self.ctx.update.info = Some(cached);
                    }
                }
                if self.ctx.update.check.is_none() && updater::should_auto_check() {
                    self.ctx.update.background_check = true;
                    self.ctx.update.last_auto_check = Some(std::time::Instant::now());
                    self.ctx.update.check = Some(jobs::Job::spawn(|_| updater::check_latest_conditional()));
                }
            }
        }
    }

    /// Pick a smart companion view for split-pane investigation mode, or close split if already on.
    pub(crate) fn toggle_split(&mut self) {
        if self.split_view.is_some() {
            self.split_view = None;
            return;
        }
        let cur = self.current();
        let preferred = match cur {
            "Chat" | "Live" | "3-D world" => "Logit lens",
            "Logit lens" => "Attention",
            "Attention" => "Logit lens",
            "Patching" => "Attribution",
            "Attribution" | "Steering" => "Logit lens",
            "Convert" => "Architecture map",
            "Train" => "Hardware",
            "Bioinformatics" => "Datasets",
            _ if self.ctx.model.is_some() => "Logit lens",
            _ => "Architecture map",
        };
        if let Some(i) = self.views.iter().position(|v| v.name() == preferred && v.name() != cur) {
            self.split_view = Some(i);
            self.showing_welcome = false;
        } else if let Some(i) = self.views.iter().position(|v| v.name() != cur) {
            self.split_view = Some(i);
            self.showing_welcome = false;
        }
    }

    /// Start one of the Goal-Driven Guided Workflows from Welcome or elsewhere.
    pub(crate) fn start_workflow(&mut self, idx: usize) {
        if let Some(act) = self.workflow.start(idx) {
            self.apply_workflow_action(act);
        }
    }

    fn apply_workflow_action(&mut self, act: shell::workflows::WorkflowAction) {
        let had_split = self.split_view;
        if act.needs_model && self.ctx.model.is_none() && self.ctx.opening.is_none() {
            self.open_demo_model();
        }
        if let Some(acc) = act.bio_accession {
            self.go(workspace::Target {
                view: act.view.into(),
                action: Some(("alphafold".into(), modeldive_core::obj! { "uniprot" => acc })),
                ..Default::default()
            });
        } else {
            self.go(workspace::Target { view: act.view.into(), ..Default::default() });
        }
        if let Some(comp) = act.companion {
            if let Some(i) = self.views.iter().position(|v| v.name() == comp && v.name() != act.view) {
                self.split_view = Some(i);
            }
        } else if let Some(prev) = had_split {
            // Preserve the user's open split pane across workflow steps; if the new primary matches
            // the previous companion, swap in a sensible companion instead of silently closing split.
            if prev == self.section {
                self.split_view = self.views.iter().position(|v| v.name() != act.view && v.syncs_workspace());
            } else {
                self.split_view = Some(prev);
            }
        }
    }

    fn export_research_report(&mut self, path: &std::path::Path, html: bool) {
        let model_name = self.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        let model_path = self.ctx.model.as_ref().map(|m| m.path.display().to_string()).unwrap_or_default();
        let model_summary = self.ctx.model.as_ref().map(|m| m.summary.clone());
        let active_view = self.current();
        let active_data = self.views.get(self.section).map(|v| v.data(&self.ctx));
        let (companion_view, companion_data) = match self.split_view.filter(|&i| i != self.section) {
            Some(ci) => (
                self.views.get(ci).map(|v| v.name()),
                self.views.get(ci).map(|v| v.data(&self.ctx)),
            ),
            None => (None, None),
        };
        let prompt = self.ctx.ws.prompt.clone();
        let layer = self.ctx.ws.layer.unwrap_or(0);
        let head = self.ctx.ws.head.unwrap_or(0);
        let token = self.ctx.ws.token.unwrap_or(0);
        let out_path = path.to_path_buf();
        let fname = out_path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        self.report_job = Some(
            jobs::Job::spawn(move |p| {
                p.set(0.2, lang::tr("Collecting experiment history and notes"));
                let results_list = results::load("");
                let notes_title = if model_name.is_empty() { "ModelDive Workspace" } else { model_name.as_str() };
                let notes_md = notes::markdown(notes_title, &notes::all());
                let input = report::ReportInput {
                    model_name: &model_name,
                    model_path: &model_path,
                    model_summary,
                    active_view,
                    active_data,
                    companion_view,
                    companion_data,
                    prompt: &prompt,
                    layer,
                    head,
                    token,
                    results: results_list,
                    notes_md,
                };
                p.set(0.7, lang::tr("Writing report"));
                if html {
                    report::export_html(&input, &out_path)?;
                } else {
                    report::export_markdown(&input, &out_path)?;
                }
                p.set(1.0, lang::tr("Report exported"));
                Ok(lang::trf("Exported research report to {}", &[&fname]))
            })
            .named(&lang::tr("Exporting report")),
        );
    }

    /// Draw in this theme whatever the setting says (None: follow the setting again).
    pub fn force_theme(&mut self, dark: Option<bool>) {
        self.forced_dark = dark;
    }

    pub fn select(&mut self, name: &str) {
        if let Some(i) = self.views.iter().position(|v| v.name().eq_ignore_ascii_case(name)) {
            self.section = i;
            self.showing_welcome = false;
            self.hub.open = false;
            self.kaggle.open = false;
            let sec = self.views[i].section();
            self.sidebar_state.unfold(sec);
        }
    }

    /// Return to the Welcome screen (when no model is open) or Overview (when a model is open),
    /// closing any open Hub/Kaggle overlay and recording where we came from in History.
    pub fn go_home(&mut self) {
        if self.is_welcome() {
            return;
        }
        let here = self.here();
        let had_overlay = self.hub.open || self.kaggle.open;
        self.hub.open = false;
        self.kaggle.open = false;
        let dst_view = if self.ctx.model.is_none() {
            self.showing_welcome = true;
            "Home"
        } else {
            if self.section == 0 && !had_overlay {
                return;
            }
            self.section = 0;
            "Overview"
        };
        let model = self.model_name();
        let dst = self.ctx.ws.target(dst_view);
        if !here.same_place(&dst) {
            self.history.push_with(here, &dst, &model);
            self.mark_history_dirty();
        }
    }

    /// Name of the currently open model (empty string if standalone).
    fn model_name(&self) -> String {
        self.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default()
    }

    /// Whether the main pane is currently showing the Welcome/Home screen.
    pub fn is_welcome(&self) -> bool {
        self.ctx.model.is_none() && self.showing_welcome && !self.hub.open && !self.kaggle.open
    }

    /// Open the Hugging Face browser (closing Kaggle if open).
    pub(crate) fn open_hub(&mut self, query: &str) {
        self.kaggle.open = false;
        self.hub.show(query);
    }

    /// Open the Kaggle browser (closing Hugging Face if open).
    pub(crate) fn open_kaggle_browser(&mut self, query: &str) {
        self.hub.open = false;
        self.kaggle.show(query);
    }

    /// The name of the view showing now.
    pub fn current(&self) -> &'static str {
        self.views.get(self.section).map(|v| v.name()).unwrap_or("")
    }

    /// Toggle the unified History popover anchored below the Topbar History button.
    pub fn toggle_history_topbar(&mut self) {
        self.jobs_open = false;
        self.topbar_overflow = false;
        self.results.toggle_top();
    }

    /// Clear saved navigation (Back/Forward + Visited) history and persist immediately.
    pub fn clear_navigation_history(&mut self) {
        self.history.clear_navigation();
        self.mark_history_dirty();
        self.flush_history_sync();
    }

    /// Clear Undo/Redo stacks and saved activity timeline and persist immediately.
    pub fn clear_action_history(&mut self) {
        self.undo.clear();
        self.undo.baseline = self.capture_app_snapshot();
        self.history.clear_activity();
        self.mark_history_dirty();
        self.flush_history_sync();
    }

    fn mark_history_dirty(&mut self) {
        if !self.in_snapshot {
            self.history_dirty_at.get_or_insert_with(std::time::Instant::now);
        }
    }

    /// Synchronously flush `history.json` to disk (used on shutdown, explicit clear, and tests).
    pub fn flush_history_sync(&mut self) {
        if self.in_snapshot {
            return;
        }
        self.history_dirty_at = None;
        self.history.save_with_undo(self.undo.to_json());
    }

    fn capture_app_snapshot(&self) -> undo::AppSnapshot {
        let split_name = self.split_view.and_then(|i| self.views.get(i)).map(|v| v.name());
        undo::AppSnapshot::capture(&self.ctx.settings, &self.ctx.ws, self.sidebar_state.focus, split_name)
    }

    fn apply_app_snapshot(&mut self, snap: &undo::AppSnapshot) {
        snap.apply_to_settings(&mut self.ctx.settings);
        if !self.ctx.settings.language.is_empty() {
            lang::set(&self.ctx.settings.language);
        }
        lang::set_western_digits(self.ctx.settings.western_digits);
        self.sidebar_state.focus = undo::focus_from_u8(snap.sidebar_focus);
        self.split_view = snap
            .split_view
            .as_deref()
            .and_then(|name| self.views.iter().position(|v| v.name().eq_ignore_ascii_case(name)));
        self.split_dd_cache = None;
        snap.ws.apply_to(&mut self.ctx.ws);
    }

    fn view_undo_depth_by_name(&self, name: &str) -> usize {
        self.views.iter().find(|v| v.name().eq_ignore_ascii_case(name)).map_or(0, |v| v.undo_depth())
    }

    fn view_redo_depth_by_name(&self, name: &str) -> usize {
        self.views.iter().find(|v| v.name().eq_ignore_ascii_case(name)).map_or(0, |v| v.redo_depth())
    }

    /// True if there is any undoable app-level or active-view change.
    pub fn can_undo(&self) -> bool {
        self.undo_label().is_some()
    }

    /// True if there is any redoable app-level or active-view change.
    pub fn can_redo(&self) -> bool {
        self.redo_label().is_some()
    }

    /// Human-readable label for the next Undo step (shown in Topbar tooltip & Command Palette).
    pub fn undo_label(&self) -> Option<String> {
        for entry in self.undo.undo.iter().rev() {
            match &entry.op {
                undo::UndoOp::App { .. } => return Some(entry.label.clone()),
                undo::UndoOp::View { view } => {
                    if self.view_undo_depth_by_name(view) > 0 {
                        return Some(entry.label.clone());
                    }
                }
            }
        }
        if !self.is_welcome() {
            if let Some(v) = self.views.get(self.section) {
                if v.undo_depth() > 0 {
                    return v.undo_label().or_else(|| Some(tr(shell::sidebar::display_name(v.name()))));
                }
            }
        }
        None
    }

    /// Human-readable label for the next Redo step (shown in Topbar tooltip & Command Palette).
    pub fn redo_label(&self) -> Option<String> {
        for entry in self.undo.redo.iter().rev() {
            match &entry.op {
                undo::UndoOp::App { .. } => return Some(entry.label.clone()),
                undo::UndoOp::View { view } => {
                    if self.view_redo_depth_by_name(view) > 0 {
                        return Some(entry.label.clone());
                    }
                }
            }
        }
        if !self.is_welcome() {
            if let Some(v) = self.views.get(self.section) {
                if v.redo_depth() > 0 {
                    return v.redo_label().or_else(|| Some(tr(shell::sidebar::display_name(v.name()))));
                }
            }
        }
        None
    }

    /// Undo the most recent view-local or app-wide change.
    pub fn undo(&mut self) -> bool {
        // Flush any newly mutated live state before popping so immediate Undo after a programmatic
        // change (e.g. `set_advanced_layout` followed by `undo()` on the same frame) always works.
        self.capture_undo_immediate();
        let model = self.model_name();
        while let Some(entry) = self.undo.undo.pop() {
            match &entry.op {
                undo::UndoOp::App { before, .. } => {
                    self.suppress_undo_capture = true;
                    self.apply_app_snapshot(before);
                    self.undo.baseline = self.capture_app_snapshot();
                    self.suppress_undo_capture = false;
                    let label = entry.label.clone();
                    let view = entry.view.clone();
                    self.undo.redo.push(entry);
                    if self.undo.redo.len() > undo::MAX_UNDO {
                        self.undo.redo.remove(0);
                    }
                    self.history.record_activity(trf("Undid: {}", &[&label]), &view, &model);
                    self.ctx.notify(modeldive_ui::NoticeKind::Info, trf("Undid: {}", &[&label]));
                    self.mark_history_dirty();
                    return true;
                }
                undo::UndoOp::View { view } => {
                    let Some(idx) = self.views.iter().position(|v| v.name().eq_ignore_ascii_case(view)) else {
                        continue;
                    };
                    if self.views[idx].undo_depth() == 0 {
                        // User already undid this via the view's own inline Undo button; skip stale marker.
                        self.undo.view_depths.insert(self.views[idx].name(), 0);
                        continue;
                    }
                    let vname = self.views[idx].name();
                    if let Some(msg) = self.views[idx].undo(&mut self.ctx) {
                        let new_depth = self.views[idx].undo_depth();
                        self.undo.view_depths.insert(vname, new_depth);
                        let label = if msg.is_empty() { entry.label.clone() } else { msg };
                        self.undo.redo.push(entry);
                        if self.undo.redo.len() > undo::MAX_UNDO {
                            self.undo.redo.remove(0);
                        }
                        self.history.record_activity(trf("Undid: {}", &[&label]), vname, &model);
                        self.ctx.notify(modeldive_ui::NoticeKind::Info, trf("Undid: {}", &[&label]));
                        self.mark_history_dirty();
                        return true;
                    }
                }
            }
        }
        // Fallback: active view has local edits not yet synced into the unified timeline.
        if !self.is_welcome() {
            if let Some(v) = self.views.get_mut(self.section) {
                let vname = v.name();
                if v.undo_depth() > 0 {
                    if let Some(msg) = v.undo(&mut self.ctx) {
                        let new_depth = v.undo_depth();
                        self.undo.view_depths.insert(vname, new_depth);
                        self.undo.redo.push(undo::UndoEntry {
                            label: msg.clone(),
                            view: vname.to_string(),
                            when: crate::bench::now_string(),
                            model: model.clone(),
                            op: undo::UndoOp::View { view: vname.to_string() },
                        });
                        self.history.record_activity(trf("Undid: {}", &[&msg]), vname, &model);
                        self.ctx.notify(modeldive_ui::NoticeKind::Info, trf("Undid: {}", &[&msg]));
                        self.mark_history_dirty();
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Redo the most recently undone view-local or app-wide change.
    pub fn redo(&mut self) -> bool {
        let model = self.model_name();
        while let Some(entry) = self.undo.redo.pop() {
            match &entry.op {
                undo::UndoOp::App { after, .. } => {
                    self.suppress_undo_capture = true;
                    self.apply_app_snapshot(after);
                    self.undo.baseline = self.capture_app_snapshot();
                    self.suppress_undo_capture = false;
                    let label = entry.label.clone();
                    let view = entry.view.clone();
                    self.undo.undo.push(entry);
                    if self.undo.undo.len() > undo::MAX_UNDO {
                        self.undo.undo.remove(0);
                    }
                    self.history.record_activity(trf("Redid: {}", &[&label]), &view, &model);
                    self.ctx.notify(modeldive_ui::NoticeKind::Info, trf("Redid: {}", &[&label]));
                    self.mark_history_dirty();
                    return true;
                }
                undo::UndoOp::View { view } => {
                    let Some(idx) = self.views.iter().position(|v| v.name().eq_ignore_ascii_case(view)) else {
                        continue;
                    };
                    if self.views[idx].redo_depth() == 0 {
                        continue;
                    }
                    let vname = self.views[idx].name();
                    if let Some(msg) = self.views[idx].redo(&mut self.ctx) {
                        let new_depth = self.views[idx].undo_depth();
                        self.undo.view_depths.insert(vname, new_depth);
                        let label = if msg.is_empty() { entry.label.clone() } else { msg };
                        self.undo.undo.push(entry);
                        if self.undo.undo.len() > undo::MAX_UNDO {
                            self.undo.undo.remove(0);
                        }
                        self.history.record_activity(trf("Redid: {}", &[&label]), vname, &model);
                        self.ctx.notify(modeldive_ui::NoticeKind::Info, trf("Redid: {}", &[&label]));
                        self.mark_history_dirty();
                        return true;
                    }
                }
            }
        }
        if !self.is_welcome() {
            if let Some(v) = self.views.get_mut(self.section) {
                let vname = v.name();
                if v.redo_depth() > 0 {
                    if let Some(msg) = v.redo(&mut self.ctx) {
                        let new_depth = v.undo_depth();
                        self.undo.view_depths.insert(vname, new_depth);
                        self.undo.undo.push(undo::UndoEntry {
                            label: msg.clone(),
                            view: vname.to_string(),
                            when: crate::bench::now_string(),
                            model: model.clone(),
                            op: undo::UndoOp::View { view: vname.to_string() },
                        });
                        self.history.record_activity(trf("Redid: {}", &[&msg]), vname, &model);
                        self.ctx.notify(modeldive_ui::NoticeKind::Info, trf("Redid: {}", &[&msg]));
                        self.mark_history_dirty();
                        return true;
                    }
                }
            }
        }
        false
    }

    fn capture_undo_immediate(&mut self) {
        if self.in_snapshot || self.intro.active || self.onboarding.open || self.suppress_undo_capture {
            return;
        }
        let view_here = if self.is_welcome() { "Home" } else { self.current() };
        let model = self.model_name();
        // Sync active view's local undo depth into the unified timeline.
        if !self.is_welcome() {
            if let Some(v) = self.views.get(self.section) {
                let vname = v.name();
                let depth = v.undo_depth();
                let prev = self.undo.view_depths.get(vname).copied().unwrap_or(0);
                if depth > prev {
                    let lbl = v.undo_label().unwrap_or_else(|| tr(shell::sidebar::display_name(vname)));
                    for _ in prev..depth {
                        self.undo.push_view(lbl.clone(), vname, &model);
                    }
                    self.history.record_activity(lbl, vname, &model);
                    self.mark_history_dirty();
                }
                self.undo.view_depths.insert(vname, depth);
            }
        }
        // Capture any settled app/settings/layout/split/workspace mutation.
        let cur = self.capture_app_snapshot();
        if cur != self.undo.baseline {
            let before = self.undo.baseline.clone();
            let label = undo::AppSnapshot::diff_label(&before, &cur);
            self.undo.push_app(before, cur, label.clone(), view_here, &model);
            self.history.record_activity(label, view_here, &model);
            self.mark_history_dirty();
        }
    }

    fn capture_undo_frame(&mut self, pointer_down: bool) {
        if self.in_snapshot || self.intro.active || self.onboarding.open || self.suppress_undo_capture {
            return;
        }
        let view_here = if self.is_welcome() { "Home" } else { self.current() };
        let model = self.model_name();
        // Sync active view's local undo depth immediately (even while dragging on Canvas/3-D).
        if !self.is_welcome() {
            if let Some(v) = self.views.get(self.section) {
                let vname = v.name();
                let depth = v.undo_depth();
                let prev = self.undo.view_depths.get(vname).copied().unwrap_or(0);
                if depth > prev {
                    let lbl = v.undo_label().unwrap_or_else(|| tr(shell::sidebar::display_name(vname)));
                    for _ in prev..depth {
                        self.undo.push_view(lbl.clone(), vname, &model);
                    }
                    self.history.record_activity(lbl, vname, &model);
                    self.mark_history_dirty();
                }
                self.undo.view_depths.insert(vname, depth);
            }
        }
        let cur = self.capture_app_snapshot();
        if cur != self.undo.baseline {
            let now = std::time::Instant::now();
            let since = *self.undo.pending_since.get_or_insert(now);
            // Debounce continuous slider/prompt drags into a single clean undo step.
            if !pointer_down || since.elapsed() >= std::time::Duration::from_millis(400) {
                let before = self.undo.baseline.clone();
                let label = undo::AppSnapshot::diff_label(&before, &cur);
                self.undo.push_app(before, cur, label.clone(), view_here, &model);
                self.history.record_activity(label, view_here, &model);
                self.mark_history_dirty();
            }
        } else {
            self.undo.pending_since = None;
        }
    }

    /// Switch to the view a target names, keeping where we were in the persistent navigation history.
    pub fn go(&mut self, target: workspace::Target) {
        let here = self.here();
        let same = here.same_place(&target) && target.action.is_none() && !target.run && !self.hub.open && !self.kaggle.open;
        if same {
            return;
        }
        let dst = target.clone();
        if self.navigate(target) {
            let model = self.model_name();
            self.history.push_with(here, &dst, &model);
            self.mark_history_dirty();
        }
    }

    /// Back (⌘[ / Alt+←) and forward (⌘] / Alt+→) through the views visited, selection included.
    pub fn back(&mut self) -> bool {
        let here = self.here();
        let model = self.model_name();
        match self.history.back_with(here, &model) {
            Some(t) => {
                self.suppress_undo_capture = true;
                self.ctx.ws.restore(&t);
                let ok = self.navigate(t);
                self.undo.baseline = self.capture_app_snapshot();
                self.suppress_undo_capture = false;
                if ok {
                    self.mark_history_dirty();
                }
                ok
            }
            None => false,
        }
    }
    pub fn forward(&mut self) -> bool {
        let here = self.here();
        let model = self.model_name();
        match self.history.forward_with(here, &model) {
            Some(t) => {
                self.suppress_undo_capture = true;
                self.ctx.ws.restore(&t);
                let ok = self.navigate(t);
                self.undo.baseline = self.capture_app_snapshot();
                self.suppress_undo_capture = false;
                if ok {
                    self.mark_history_dirty();
                }
                ok
            }
            None => false,
        }
    }

    /// The current view (including `"Home"` when on the Welcome screen) and its selection.
    fn here(&self) -> workspace::Target {
        if self.is_welcome() {
            self.ctx.ws.target("Home")
        } else {
            self.views.get(self.section).map(|v| v.selection(&self.ctx)).unwrap_or_default()
        }
    }

    /// Show the target's view with its selection; false when there is no such view.
    fn navigate(&mut self, target: workspace::Target) -> bool {
        if target.view.eq_ignore_ascii_case("Home") {
            self.hub.open = false;
            self.kaggle.open = false;
            if self.ctx.model.is_none() {
                self.showing_welcome = true;
            } else {
                self.section = 0;
                self.showing_welcome = false;
            }
            return true;
        }
        let Some(i) = self.views.iter().position(|v| v.name().eq_ignore_ascii_case(&target.view)) else { return false };
        self.ctx.ws.apply(&target);
        self.section = i;
        self.showing_welcome = false;
        self.hub.open = false;
        self.kaggle.open = false;
        let sec = self.views[i].section();
        self.sidebar_state.unfold(sec);
        let ctx = &mut self.ctx;
        self.views[i].apply(ctx, &target);
        if let Some((action, args)) = &target.action {
            if let Some(said) = self.views[i].act(&mut self.ctx, action, args) {
                self.ctx.notify(modeldive_ui::NoticeKind::Info, said);
            }
        }
        true
    }

    /// The shared workspace (tests and the CLI).
    pub fn workspace(&self) -> &workspace::Workspace {
        &self.ctx.ws
    }

    /// What a view would tell the assistant now.
    pub fn view_context(&self, name: &str) -> String {
        self.views.iter().find(|v| v.name().eq_ignore_ascii_case(name)).map(|v| v.context(&self.ctx)).unwrap_or_default()
    }

    /// A view's data (`View::data`).
    pub fn view_data(&self, name: &str) -> Json {
        self.views.iter().find(|v| v.name().eq_ignore_ascii_case(name)).map(|v| v.data(&self.ctx)).unwrap_or(Json::Null)
    }

    /// Ask a view to do one of its actions, as the assistant and the palette do.
    pub fn act(&mut self, view: &str, action: &str, args: &Json) -> Option<String> {
        let v = self.views.iter_mut().find(|v| v.name().eq_ignore_ascii_case(view))?;
        v.act(&mut self.ctx, action, args)
    }

    /// Is a model open (the opening has finished)?
    pub fn has_model(&self) -> bool {
        self.ctx.model.is_some()
    }

    pub fn view_names(&self) -> Vec<&'static str> {
        self.views.iter().map(|v| v.name()).collect()
    }

    /// Names of views that work without a loaded model.
    pub fn standalone_view_names(&self) -> Vec<&'static str> {
        self.views.iter().filter(|v| v.works_without_model()).map(|v| v.name()).collect()
    }

    /// What each view contributes to the capability catalog.
    pub fn view_infos(&self) -> Vec<catalog::ViewInfo> {
        self.views.iter().map(|v| catalog::ViewInfo { name: v.name(), hint: v.hint(), kinds: catalog::view_kinds(v.as_ref()), actions: v.actions() }).collect()
    }

    /// The capability catalog as it stands (every capability, whatever is open).
    pub fn capabilities(&self) -> Vec<catalog::Capability> {
        catalog::build(&self.view_infos())
    }

    /// Close the open model (the views forget it).
    pub fn close_model(&mut self) {
        trust::cancel_on_open();
        self.ctx.model = None;
        self.ctx.other = None;
        self.ctx.opening = None;
        self.ctx.pipeline_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.ctx.views_here.clear();
        self.ctx.ws = workspace::Workspace::default();
        self.saved_ws = self.ctx.ws.clone();
        self.section = 0;
        self.split_view = None;
        self.split_dd_cache = None;
        self.showing_welcome = true;
        self.hub.open = false;
        self.kaggle.open = false;
        self.assistant.for_model("");
        for v in &mut self.views {
            v.reset();
        }
        self.undo.view_depths.clear();
        self.undo.baseline = self.capture_app_snapshot();
    }

    /// Inject or clear an available GitHub release (used by tests & UI previews without network I/O).
    pub fn set_available_update(&mut self, info: Option<updater::ReleaseInfo>) {
        self.ctx.update.banner_dismissed = false;
        self.ctx.update.status = info.as_ref().map(|r| trf("ModelDive {} is available!", &[&r.version]));
        self.ctx.update.info = info;
    }

    /// Close every transient modal overlay and popover cleanly so two overlays never stack.
    pub(crate) fn close_overlays(&mut self) {
        self.palette.open = false;
        self.jobs_open = false;
        self.results.open = false;
        self.topbar_overflow = false;
        self.tour.close();
        if self.onboarding.open {
            // Restore live-previewed settings if onboarding was closed implicitly by another overlay.
            self.onboarding.restore_preview(&mut self.ctx.settings);
            self.set_advanced_layout(self.ctx.settings.advanced_controls);
            self.onboarding.close();
        }
        self.port.close();
        self.ctx.update.modal_open = false;
        self.ctx.update.modal_just_opened = false;
    }

    /// True while a modal overlay or popover is active (blocks background navigation shortcuts).
    pub(crate) fn modal_open(&self) -> bool {
        self.intro.active
            || self.onboarding.open
            || self.port.open
            || self.palette.open
            || self.tour.open
            || self.ctx.update.modal_open
            || self.jobs_open
            || self.results.open
            || self.topbar_overflow
            || self.hub.open
            || self.kaggle.open
            || self.ctx.confirm.as_ref().is_some_and(|c| !c.pending().is_empty())
    }

    /// Execute a Studio-level action emitted by the Import & Export modal.
    fn apply_port_action(&mut self, action: shell::port::Action) {
        match action {
            shell::port::Action::OpenModel(p) => {
                self.ctx.opening = Some(open(p));
            }
            shell::port::Action::OpenDataset(path) => {
                if let Some(i) = self.views.iter().position(|v| v.name() == "Datasets") {
                    self.views[i].act(&mut self.ctx, "open", &modeldive_core::obj! { "path" => path });
                }
                self.select("Datasets");
            }
            shell::port::Action::OpenBio(path) => {
                if let Some(i) = self.views.iter().position(|v| v.name() == "Bioinformatics") {
                    self.views[i].act(&mut self.ctx, "open", &modeldive_core::obj! { "path" => path });
                }
                self.select("Bioinformatics");
            }
            shell::port::Action::OpenView(name) => {
                self.go(workspace::Target { view: name.into(), ..Default::default() });
            }
            shell::port::Action::OpenHub => {
                self.open_hub("");
            }
            shell::port::Action::SettingsImported => {
                self.saved = self.ctx.settings.clone();
                self.settings_dirty_at = None;
            }
            shell::port::Action::SessionRestored(sf) => {
                self.ctx.settings.assistant_open = sf.assistant_open;
                let ws = sf.workspace();
                let view = if sf.view.is_empty() { "Overview".to_string() } else { sf.view.clone() };
                let mut candidates: Vec<PathBuf> = self.ctx.recent.iter().map(PathBuf::from).collect();
                candidates.push(notes::sessions_dir());
                let mut skipped: Vec<String> = Vec::new();
                // Restore comparison model (`other`) if present and locatable.
                if let Some(other) = sf.other.as_deref().filter(|s| !s.is_empty()) {
                    match notes::locate_model(other, &candidates) {
                        Ok(loc) => {
                            if let Ok(m) = open_now(PathBuf::from(loc), &jobs::Progress::default()) {
                                self.ctx.other = Some(m);
                            }
                        }
                        Err(why) => skipped.push(why),
                    }
                }
                // Restore extra parallel model sessions (`sf.extra`).
                for ex in &sf.extra {
                    if ex.is_empty() {
                        continue;
                    }
                    match notes::locate_model(ex, &candidates) {
                        Ok(loc) => {
                            let _ = self.ctx.sessions.add(std::path::Path::new(&loc));
                        }
                        Err(why) => skipped.push(why),
                    }
                }
                // Restore primary model (`sf.model`), or apply workspace & view directly when already open.
                let mut opened_new = false;
                if let Some(mp) = sf.model.as_deref().filter(|s| !s.is_empty()) {
                    let already = self
                        .ctx
                        .model
                        .as_ref()
                        .is_some_and(|m| m.path.display().to_string() == mp || notes::same_model(mp, &m.path.display().to_string()));
                    if !already {
                        match notes::locate_model(mp, &candidates) {
                            Ok(loc) => {
                                notes::set_after_open(&loc, &view, ws.clone());
                                self.ctx.opening = Some(open(PathBuf::from(loc)));
                                opened_new = true;
                            }
                            Err(why) => skipped.push(why),
                        }
                    }
                }
                if !opened_new {
                    self.ctx.ws = ws;
                    let target = self.ctx.ws.target(&view);
                    self.navigate(target);
                }
                if !skipped.is_empty() {
                    self.ctx.notify(modeldive_ui::NoticeKind::Warning, skipped.join(" · "));
                }
            }
            shell::port::Action::ExportResearchHtml(path) => {
                self.export_research_report(&path, true);
            }
            shell::port::Action::ExportResearchMd(path) => {
                self.export_research_report(&path, false);
            }
        }
    }

    /// The client-token store and the window's confirmer (made on first use).
    pub fn ensure_clients(&mut self) {
        if self.ctx.clients.is_none() {
            let token = self.api_token();
            self.ctx.clients = Some(Arc::new(catalog::clients::Clients::load(&token)));
        }
        if self.ctx.confirm.is_none() {
            let secs = std::env::var("MODELDIVE_CONFIRM_SECONDS").ok().and_then(|v| v.parse().ok()).unwrap_or(60u64).clamp(1, 3600);
            let c = catalog::confirm::Confirmer::new(std::time::Duration::from_secs(secs));
            // Set window presence once from `!self.headless` (never flipped to `false` during snapshots).
            c.set_window(!self.headless);
            // Snapshots of the sheet: a sample question nobody waits for.
            if let Ok(demo) = std::env::var("MODELDIVE_CONFIRM_DEMO") {
                c.demo(&demo);
            }
            self.ctx.confirm = Some(c);
        }
    }

    /// The API token (made on first use, then kept for the session).
    pub fn api_token(&mut self) -> String {
        if self.api_token.is_none() {
            self.api_token = Some(self.ctx.settings.api_token());
        }
        self.api_token.clone().unwrap_or_default()
    }

    /// Start or stop the local server as the settings say, and give the OpenAI routes the
    /// open language model's engine once it is loaded (never loads it by itself).
    pub fn server_tick(&mut self) {
        if self.headless || self.in_snapshot {
            return;
        }
        // Apply immediate app-token rotation from Serve so the old token is invalidated right away
        // and the new token works immediately without restarting the application.
        if let Some(rotated) = self.ctx.token_rotated.take() {
            self.api_token = Some(rotated.clone());
            self.ctx.clients = Some(Arc::new(catalog::clients::Clients::load(&rotated)));
            if let Some(s) = self.server.take() {
                s.stop();
            }
            self.server_error = None;
        }
        let want = self.ctx.settings.api_enabled;
        let port = self.ctx.settings.api_port;
        if self.ctx.clients.is_none() && (self.current() == "Serve" || self.ctx.need_clients) {
            self.ensure_clients();
        }
        if self.server.as_ref().is_some_and(|s| !want || s.port != port || s.open_model_routes != self.ctx.settings.api_open_model_routes) {
            if let Some(s) = self.server.take() {
                s.stop();
            }
        }
        if want && self.server.is_none() && self.server_error.as_ref().is_none_or(|(p, _)| *p != port) {
            self.ensure_clients();
            let access = server::Access { clients: self.ctx.clients.clone().unwrap_or_else(|| Arc::new(catalog::clients::Clients::memory(""))), confirm: self.ctx.confirm.clone(), open_model_routes: self.ctx.settings.api_open_model_routes, ceiling: None };
            if let Some(h) = self.api_handle() {
                match server::Server::start_with(h, access, port, Default::default()) {
                    Ok(s) => {
                        self.server = Some(s);
                        self.server_error = None;
                    }
                    Err(e) => self.server_error = Some((port, e)),
                }
            }
        }
        if !want {
            self.server_error = None;
        }
        if let Some(s) = &self.server {
            let ready = self.ctx.model.as_mut().filter(|m| m.kind == ModelKind::TextGeneration).and_then(|m| {
                let name = m.name();
                m.engine.as_mut().and_then(|j| j.ok().cloned()).map(|e| (e, name))
            });
            let same = s.engine.lock().map(|e| match (&*e, &ready) {
                (Some((a, _)), Some((b, _))) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            });
            if same.ok() == Some(false) {
                s.set_engine(ready);
            }
            // A vision-language model answers the chat route with pictures once its runner is already loaded
            // (never triggers an eager multi-GB load on every frame).
            let vready = self.ctx.model.as_mut().filter(|m| m.vlm_model).and_then(|m| {
                let name = m.name();
                m.vlm.as_mut().and_then(|j| j.ok().cloned()).map(|v| (v, name))
            });
            if let Ok(mut v) = s.vlm.lock() {
                let same = match (&*v, &vready) {
                    (Some((a, _)), Some((b, _))) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                };
                if !same {
                    *v = vready;
                }
            }
        }
        self.ctx.server_error = self.server_error.as_ref().map(|e| e.1.clone());
        self.ctx.server = self.server.as_ref().map(|s| ServerInfo { port: s.port, has_engine: s.has_engine(), sessions: s.mcp.sessions.lock().map(|m| m.len()).unwrap_or(0), log: s.log.clone(), served: s.served.load(std::sync::atomic::Ordering::Relaxed) });
    }

    /// Record every running job's progress under the view showing (ROADMAP 6p, `recordings`).
    pub fn rec_tick(&mut self) {
        let model = self.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        recordings::sample_jobs(self.current(), &model);
        recordings::sample_download(self.ctx.opening.is_some(), &model);
    }

    /// Flush persistent settings, workspace, recordings, and cleanly stop background servers
    /// before exiting for an in-place software update restart (never skipping cleanup).
    fn graceful_shutdown_and_exit(&mut self) -> ! {
        if !self.in_snapshot {
            self.ctx.settings.save();
            self.saved = self.ctx.settings.clone();
            if let Some(m) = &self.ctx.model {
                self.ctx.ws.save(&m.path);
            }
            self.saved_ws = self.ctx.ws.clone();
            self.flush_history_sync();
        }
        recordings::finish_all();
        if let Some(s) = self.server.take() {
            s.stop();
        }
        self.xr = None;
        for v in &mut self.views {
            v.reset();
        }
        self.ctx.model = None;
        self.ctx.other = None;
        self.ctx.opening = None;
        std::process::exit(0);
    }

    fn poll(&mut self) {
        // Shared software-update lifecycle (Topbar + Banner + Modal + About stay 100% in sync).
        if self.ctx.update.request_check {
            self.ctx.update.request_check = false;
            self.ctx.update.background_check = false;
            self.ctx.update.status = None;
            self.ctx.update.last_auto_check = Some(std::time::Instant::now());
            self.ctx.update.check = Some(Job::spawn(|_| updater::check_latest()).named(&tr("Checking for updates")));
        } else if self.ctx.update.monitor_enabled
            && self.ctx.settings.auto_update_check
            && self.ctx.update.check.is_none()
            && self.ctx.update.download.is_none()
            && !self.in_snapshot
            && !self.headless
            && !modeldive_core::remote::offline()
            && std::env::var_os("MODELDIVE_OFFLINE").is_none()
        {
            let due = self
                .ctx
                .update
                .last_auto_check
                .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(updater::MONITOR_INTERVAL_SECS));
            if due {
                self.ctx.update.background_check = true;
                self.ctx.update.last_auto_check = Some(std::time::Instant::now());
                self.ctx.update.check = Some(Job::spawn(|_| updater::check_latest_conditional()));
            }
        }
        if let Some(rel) = self.ctx.update.request_download.take() {
            self.ctx.update.download = Some(
                Job::spawn(move |p| {
                    let path = updater::download_and_verify(&rel, p)?;
                    p.set(0.95, tr("Installing update…"));
                    updater::install_and_restart(&path)
                })
                .named(&tr("Installing ModelDive update")),
            );
        }
        if let Some(j) = self.ctx.update.check.as_mut() {
            if let Some(res) = j.done() {
                let was_bg = std::mem::replace(&mut self.ctx.update.background_check, false);
                match res {
                    Ok(Some(info)) => {
                        let is_new_ver = self.ctx.update.info.as_ref().map(|r| r.version.as_str()) != Some(info.version.as_str());
                        if is_new_ver {
                            self.ctx.update.banner_dismissed = false;
                        }
                        // Explicit manual check un-skips the release if the user explicitly asked for updates,
                        // and any newly published version clears an older skipped version tag.
                        if !was_bg || (!self.ctx.settings.skipped_update_version.is_empty() && self.ctx.settings.skipped_update_version != info.version) {
                            self.ctx.settings.skipped_update_version.clear();
                        }
                        self.ctx.update.status = Some(trf("ModelDive {} is available!", &[&info.version]));
                        self.ctx.update.info = Some(info.clone());
                    }
                    Ok(None) => {
                        self.ctx.update.info = None;
                        if !was_bg {
                            self.ctx.update.status = Some(trf("You are on the latest version ({}).", &[&env!("CARGO_PKG_VERSION")]));
                        }
                    }
                    Err(e) => {
                        if !was_bg {
                            self.ctx.update.status = Some(trf("Update check failed: {}", &[e]));
                        }
                    }
                }
                self.ctx.update.check = None;
            }
        }
        if let Some(j) = self.ctx.update.download.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(updater::InstallOutcome::RestartNow) => {
                        let msg = tr("Update installed — restarting ModelDive…");
                        self.ctx.update.status = Some(msg.clone());
                        self.ctx.notify(modeldive_ui::NoticeKind::Success, msg);
                        self.ctx.update.restart_at = Some(std::time::Instant::now() + std::time::Duration::from_millis(250));
                    }
                    Ok(updater::InstallOutcome::OpenedInstaller(path)) => {
                        // `install_and_restart` already opened the installer directly — no duplicate `sys::reveal`.
                        let fname = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        let msg = trf("Downloaded & verified {}", &[&fname]);
                        self.ctx.update.status = Some(msg.clone());
                        self.ctx.notify(modeldive_ui::NoticeKind::Success, msg);
                    }
                    Err(e) => {
                        let msg = trf("Update download failed: {}", &[e]);
                        self.ctx.update.status = Some(msg.clone());
                        self.ctx.notify(modeldive_ui::NoticeKind::Error, msg);
                    }
                }
                self.ctx.update.download = None;
            }
        }
        if let Some(at) = self.ctx.update.restart_at {
            if std::time::Instant::now() >= at {
                self.graceful_shutdown_and_exit();
            }
        }
        if let Some(j) = self.report_job.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(msg) => self.ctx.notify(modeldive_ui::NoticeKind::Success, msg.clone()),
                    Err(e) => self.ctx.notify(modeldive_ui::NoticeKind::Error, e.clone()),
                }
                self.report_job = None;
            }
        }
        self.port.poll(&mut self.ctx);
        views::notes::poll(&mut self.ctx);
        if let Some(alert) = trust::take_alert() {
            self.ctx.notify(modeldive_ui::NoticeKind::Warning, alert);
        }
        if let Some(job) = self.ctx.opening.as_mut() {
            if !job.running() {
                match self.ctx.opening.take().and_then(|mut j| j.result.take()) {
                    Some(Ok(m)) => {
                        let p = m.path.display().to_string();
                        self.ctx.recent.retain(|r| r != &p);
                        self.ctx.recent.insert(0, p);
                        self.ctx.recent.truncate(self.ctx.settings.recent_limit);
                        util::save_recent(&self.ctx.recent);
                        let (kind, fam) = (m.kind, m.family.family);
                        self.ctx.ws = workspace::Workspace::load(&m.path);
                        self.saved_ws = self.ctx.ws.clone();
                        self.ctx.views_here = self.views.iter().filter(|v| shell::sidebar::listed(v.as_ref(), kind, fam)).map(|v| v.name()).collect();
                        if let Some(r) = m.remote.as_ref().filter(|r| modeldive_core::remote::hub::parse(&r.repo).is_some()) {
                            self.ctx.settings.hub_opened(&r.repo);
                        }
                        if m.remote.is_none() {
                            trust::scan_on_open(&m.path, m.source.metadata());
                        }
                        self.ctx.model = Some(m);
                        self.showing_welcome = false;
                        self.hub.open = false;
                        self.kaggle.open = false;
                        // MODELDIVE_REMOTE_MODE=stream|hosted: choose for a remote model (flows, tests).
                        match std::env::var("MODELDIVE_REMOTE_MODE").as_deref() {
                            Ok("stream") => components::remote::choose(&mut self.ctx, remote::RunMode::Stream),
                            Ok("hosted") => components::remote::choose(&mut self.ctx, remote::RunMode::Hosted),
                            _ => {}
                        }
                        if self.current() == "Model zoo" || self.views.get(self.section).is_none_or(|v| !shell::sidebar::listed(v.as_ref(), kind, fam)) {
                            self.section = 0;
                        }
                        // Revalidate split companion view against the newly opened model's kind/family.
                        if let Some(ci) = self.split_view {
                            let valid = ci != self.section
                                && self.views.get(ci).is_some_and(|v| shell::sidebar::listed(v.as_ref(), kind, fam));
                            if !valid {
                                self.split_view = None;
                            }
                        }
                        self.split_dd_cache = None;
                        for v in &mut self.views {
                            v.reset();
                        }
                        self.undo.view_depths.clear();
                        self.undo.baseline = self.capture_app_snapshot();
                        let cur_t = self.here();
                        let mname = self.model_name();
                        self.history.record_visit(cur_t, &mname);
                        self.mark_history_dirty();
                        // A restored session (the Notes view) puts its view and selection back.
                        let path = self.ctx.model.as_ref().map(|m| m.path.clone()).unwrap_or_default();
                        if let Some((view, ws)) = notes::take_after_open(&path) {
                            self.ctx.ws = ws;
                            if !view.is_empty() {
                                let target = self.ctx.ws.target(&view);
                                self.ctx.open_in(&view, target);
                            }
                        }
                    }
                    Some(Err(e)) => self.ctx.notify(modeldive_ui::NoticeKind::Error, e),
                    None => {}
                }
            }
        }
    }

    /// What the assistant can see right now.
    pub(crate) fn snapshot(&mut self) -> assistant::Snapshot {
        let view = self.views.get(self.section).map(|v| v.name().to_string()).unwrap_or_default();
        let screen = self.views.get(self.section).map(|v| v.context(&self.ctx)).unwrap_or_default();
        let views = self.views.iter().map(|v| (v.name().to_string(), v.hint().to_string())).collect();
        let (model, engine, source) = match self.ctx.model.as_mut() {
            Some(m) => {
                let mut summary = m.summary.clone();
                summary.insert("path", m.path.display().to_string());
                let engine = m.engine.as_mut().and_then(|j| j.ok().cloned());
                (Some(summary), engine, Some(m.source.clone()))
            }
            None => (None, None, None),
        };
        // While a catalog call runs (assistant.open from the API, MCP or a flow) the owner is
        // out of `self.api`; the context keeps a copy of its handle.
        let handle = self.api_handle().or_else(|| self.ctx.api.clone());
        let meta = handle.as_ref().map(|h| h.meta()).unwrap_or_default();
        // The assistant does not drive its own panel.
        let tools = meta.caps.iter().filter(|c| c.applies(meta.kind) && !c.name.starts_with("assistant.")).cloned().collect();
        assistant::Snapshot { model, engine, source, view, views, screen, handle, tools }
    }

    /// Incrementally warm CoreText font/glyph caches, sidebar icon masks, and the assistant key
    /// check in tiny ~0.5–1.0 ms slices while the launch intro backdrop is opaque, eliminating
    /// any cold-cache stutter when the intro dissolves into Welcome.
    fn prewarm_workspace_step(&mut self, ui: &mut Ui) {
        let step = self.intro_warm_step;
        if step >= 20 {
            return;
        }
        self.intro_warm_step = step + 1;
        // Let the first 4 frames settle cleanly before warming workspace caches.
        if step < 4 {
            return;
        }
        let s = ui.canvas.scale;
        let warm_str = |ui: &mut Ui, txt: &str, sz: f32, font: Font| {
            ui.text.prewarm(txt, sz, font, s);
        };
        const SIDEBAR_VIEWS: &[&str] = &[
            "Home", "Overview", "Tensors", "Architecture", "Architecture map", "Model MRI",
            "Chat", "Hardware", "Health", "Logit lens", "Attention", "Model zoo",
            "Benchmark", "Compare", "Datasets", "Algorithms", "Settings", "About",
        ];
        match step {
            4..=9 => {
                let base = (step - 4) as usize * 3;
                for &vname in SIDEBAR_VIEWS.iter().skip(base).take(3) {
                    shell::icons::prewarm_view(vname, s);
                    let lbl = lang::tr_s(shell::sidebar::display_name(vname));
                    warm_str(ui, lbl, 13.0, Font::Regular);
                    warm_str(ui, lbl, 13.0, Font::Medium);
                }
            }
            10 => {
                for pill in ["Simple", "Run", "Inside", "All"] {
                    warm_str(ui, lang::tr_s(pill), 11.5, Font::Medium);
                }
                for hdr in ["START & LEARN", "INSPECT & RUN", "EXPLAIN", "BUILD & BIO"] {
                    warm_str(ui, lang::tr_s(hdr), 10.5, Font::Bold);
                }
                warm_str(ui, lang::tr_s("Filter views"), 12.0, Font::Regular);
            }
            11 => {
                warm_str(ui, "ModelDive", 15.0, Font::Bold);
                warm_str(ui, lang::tr_s("Open…"), 13.0, Font::Medium);
                let ask = format!("✦ {}", lang::tr_s("Assistant"));
                warm_str(ui, &ask, 13.0, Font::Medium);
                warm_str(ui, lang::tr_s("Simple"), 11.5, Font::Medium);
                warm_str(ui, lang::tr_s("Advanced"), 11.5, Font::Medium);
                warm_str(ui, lang::tr_s("Tour"), 12.0, Font::Medium);
                warm_str(ui, lang::tr_s("Personalise"), 12.0, Font::Medium);
                let search = format!("{} {}K", lang::tr_s("Search"), lang::MOD);
                warm_str(ui, &search, 12.0, Font::Regular);
            }
            12 => {
                warm_str(ui, lang::tr_s("Look inside a model"), 26.0, Font::Bold);
                warm_str(ui, lang::tr_s("Open a model…"), 13.0, Font::Medium);
                warm_str(ui, lang::tr_s("Try Demo Model (Instant)"), 13.0, Font::Regular);
                warm_str(ui, lang::tr_s("Open from Hugging Face…"), 13.0, Font::Regular);
            }
            13 => {
                let intro = lang::tr_s("Open any AI model file or folder — or try the built-in instant demo to explore live chat, attention, quantisation, and 3-D views right away.");
                let lines = ui.text.wrap(intro, 680.0, 14.0, Font::Regular, s);
                for l in &lines {
                    warm_str(ui, l, 14.0, Font::Regular);
                }
                let drop_hint = lang::shortcuts(lang::tr_s("Drop a model or .modeldive.json bundle, or press ⌘V to paste any Hugging Face URL"));
                warm_str(ui, &drop_hint, 12.0, Font::Regular);
                warm_str(ui, lang::tr_s("What do you want to do?"), 11.0, Font::Bold);
            }
            14..=17 => {
                if let Some(wf) = shell::workflows::WORKFLOWS.get((step - 14) as usize) {
                    warm_str(ui, lang::tr_s(wf.title), 13.0, Font::Medium);
                    let lines = ui.text.wrap(lang::tr_s(wf.summary), 311.0, 11.5, Font::Regular, s);
                    for l in &lines {
                        warm_str(ui, l, 11.5, Font::Regular);
                    }
                }
            }
            18 => {
                for l in ["Open from Kaggle…", "Model Zoo", "Qwen2.5-0.5B", "AlphaFold p53", "1,041 Algorithms"] {
                    warm_str(ui, lang::tr_s(l), 12.5, Font::Regular);
                }
                for st in ["No model open", "History", "Jobs"] {
                    warm_str(ui, lang::tr_s(st), 11.5, Font::Regular);
                }
            }
            19 => {
                // Warm the Keychain-backed assistant setup cache while the intro is still opaque.
                let _ = self.assistant_look(ui.input.time);
            }
            _ => {}
        }
    }
}

impl modeldive_ui::App for Studio {
    fn title(&self) -> String {
        match &self.ctx.model {
            Some(m) => format!("{} — ModelDive", m.name()),
            None => "ModelDive".into(),
        }
    }

    fn busy(&self) -> bool {
        if std::env::var_os("MODELDIVE_BUSY_LOG").is_some() {
            let jobs: Vec<String> = jobs::active().iter().map(|a| a.label.clone()).collect();
            modeldive_core::log::diag(&format!("busy: api {} opening {} view {} assistant {} jobs {:?} hold {}", self.api_active(), self.ctx.opening.is_some(), self.views.get(self.section).is_some_and(|v| v.busy()), self.assistant.busy(), jobs, self.views.get(self.section).is_some_and(|v| v.snapshot_hold())));
        }
        self.intro.is_animating() || self.ctx.update.busy() || self.report_job.is_some() || self.port.busy() || self.api_active() || self.ctx.opening.is_some() || self.views.get(self.section).is_some_and(|v| v.busy()) || self.split_view.and_then(|i| self.views.get(i)).is_some_and(|v| v.busy()) || self.assistant.busy() || self.xr.as_ref().is_some_and(|x| !x.hub().peers().is_empty()) || (!jobs::active().is_empty() && !self.views.get(self.section).is_some_and(|v| v.snapshot_hold()))
    }

    fn should_close(&mut self) -> bool {
        if self.in_snapshot || self.headless || modeldive_ui::probing() || self.ctx.update.restart_at.is_some() {
            return true;
        }
        let active_jobs = jobs::active();
        if !active_jobs.is_empty() {
            let recently_warned = self
                .close_warned_at
                .is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(5));
            if !recently_warned {
                self.close_warned_at = Some(std::time::Instant::now());
                self.ctx.notify(
                    modeldive_ui::NoticeKind::Warning,
                    lang::trf("{} background jobs are still running — close again within 5 s to quit anyway.", &[&active_jobs.len()]),
                );
                return false;
            }
        }
        // Flush state cleanly right before window closes.
        if self.ctx.settings != self.saved {
            self.ctx.settings.save();
            self.saved = self.ctx.settings.clone();
        }
        if self.ctx.ws != self.saved_ws {
            if let Some(m) = &self.ctx.model {
                self.ctx.ws.save(&m.path);
            }
            self.saved_ws = self.ctx.ws.clone();
        }
        self.flush_history_sync();
        recordings::finish_all();
        if let Some(s) = self.server.take() {
            s.stop();
        }
        self.xr = None;
        true
    }

    fn appearance(&self) -> Option<bool> {
        if let Some(d) = self.snapshot_dark.or(self.forced_dark) {
            return Some(d);
        }
        match self.ctx.settings.appearance {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    fn icon(&self) -> Option<Vec<u8>> {
        Some(icon::png(512))
    }

    fn frame(&mut self, ui: &mut Ui) {
        components::help::begin_frame();
        components::help::set_enabled(self.ctx.settings.hover_explanations);
        components::terms::set_hover_enabled(self.ctx.settings.hover_explanations);
        self.poll();
        self.rec_tick();
        // MODELDIVE_RECTS_OUT=file: where the last frame drew its click targets (real-window
        // scripts read it), rewritten when it changes.
        if let Some(p) = std::env::var_os("MODELDIVE_RECTS_OUT") {
            let mut j = shell::ask::rects_json();
            j.insert("view", self.current());
            j.insert("focus", ui.state.focus.map(|f| f as i64));
            j.insert("key_field_focused", ui.state.focus.is_some() && (ui.state.focus == Some(modeldive_ui::id("prov-key")) || ui.state.focus == Some(modeldive_ui::id("assistant-key"))));
            let text = j.to_compact();
            thread_local! { static LAST: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) }; }
            if LAST.with(|l| *l.borrow() != text) {
                let _ = std::fs::write(&p, &text);
                LAST.with(|l| *l.borrow_mut() = text);
            }
        }
        if let Some(m) = &self.ctx.model {
            jobs::set_need(views::hardware::job_need(m), &m.name());
        }
        if ui.input.dialog_cancelled {
            if self.port.wants_path() {
                self.port.cancel_path();
            } else {
                if let Some(v) = self.views.get_mut(self.section) {
                    v.cancel_path();
                }
                if let Some(ci) = self.split_view.filter(|&i| i != self.section) {
                    if let Some(cv) = self.views.get_mut(ci) {
                        cv.cancel_path();
                    }
                }
            }
        }
        let showing_view = !self.kaggle.open
            && !self.hub.open
            && !self.port.open
            && !(self.ctx.model.is_none()
                && (self.ctx.opening.is_some()
                    || self.showing_welcome
                    || self.views.get(self.section).is_some_and(|v| !v.works_without_model())));
        let split_companion = self.split_view.filter(|&i| i != self.section && !self.kaggle.open && !self.hub.open && !self.port.open);
        let drop_modal_blocked = self.intro.active || self.onboarding.open || self.tour.open || self.ctx.update.modal_open;
        for path in ui.input.dropped.clone() {
            if self.port.wants_path() {
                if let Some(act) = self.port.path_chosen(&path, &mut self.ctx) {
                    self.apply_port_action(act);
                }
            } else if drop_modal_blocked {
                continue;
            } else if let Some(p) = path.strip_prefix("save:") {
                let comp_wants = split_companion.is_some_and(|ci| self.views.get(ci).is_some_and(|v| v.wants_path()));
                if comp_wants {
                    if let Some(cv) = split_companion.and_then(|ci| self.views.get_mut(ci)) {
                        cv.save_to(&mut self.ctx, p);
                    }
                } else if let Some(v) = self.views.get_mut(self.section) {
                    v.save_to(&mut self.ctx, p);
                }
            } else if shell::port::is_bundle_path(std::path::Path::new(&path)) {
                self.close_overlays();
                self.port.open_dropped_bundle(std::path::Path::new(&path), &mut self.ctx);
            } else if showing_view && self.views.get(self.section).is_some_and(|v| v.wants_path() || v.accepts_drop(&path)) {
                if let Some(v) = self.views.get_mut(self.section) {
                    v.path_chosen(&mut self.ctx, &path);
                }
            } else if let Some(ci) = split_companion.filter(|&ci| self.views.get(ci).is_some_and(|v| v.wants_path() || v.accepts_drop(&path))) {
                if let Some(cv) = self.views.get_mut(ci) {
                    cv.path_chosen(&mut self.ctx, &path);
                }
            } else {
                self.ctx.opening = Some(open(PathBuf::from(path)));
            }
        }
        let t = ui.theme.clone();
        let (w, h) = ui.canvas.size();
        ui.canvas.clear(t.page);
        let all = Rect::new(0.0, 0.0, w, h);
        ui.state.rtl = lang::rtl();
        // Fast path while the launch intro backdrop is 100% opaque: skip drawing the occluded
        // workspace behind it so the intro runs effortlessly at full 120 Hz until fade-out starts.
        if !self.in_snapshot && self.intro.is_opaque(ui.input.time) {
            ui.state.modal_active = true;
            let _ = self.intro.draw_on_page(ui, all, true);
            // Spread cold workspace glyph/icon warm-up (~0.6–1.2 ms/frame) across early opaque
            // intro frames so the dissolve into Welcome never hits a cold-cache frame spike.
            self.prewarm_workspace_step(ui);
            self.api_tick();
            self.server_tick();
            self.xr_tick();
            return;
        }
        let (top, body) = all.take_top(52.0);
        let (status, body) = body.take_bottom(26.0);
        let side_w = if w < 820.0 { 184.0 } else { 224.0 };
        let (side, main) = ui.lead(body, side_w);
        if !self.intro.active
            && !self.onboarding.open
            && !self.tour.open
            && !self.ctx.update.modal_open
            && !self.palette.open
            && !self.port.open
            && ui.input.command_key('j')
        {
            self.toggle_assistant();
        }
        self.shortcuts(ui);
        if !self.intro.active && !self.onboarding.open && !self.tour.open && !self.pending_first_run_onboarding && !self.pending_first_run_tour {
            self.first_run();
        }
        let pref_w = assistant::width(&self.ctx.settings);
        let avail_w = main.w - 420.0;
        let show_assistant = self.ctx.settings.assistant_open;
        let assistant_drawer = show_assistant && avail_w < 280.0;
        let (panel, view_main) = if show_assistant && !assistant_drawer {
            ui.trail(main, pref_w.min(avail_w).max(280.0))
        } else if assistant_drawer {
            let drawer_w = main.w.min(360.0);
            let (p, _) = ui.trail(main, drawer_w);
            (p, main)
        } else {
            (Rect::default(), main)
        };
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum EscTarget {
            None,
            Intro,
            Palette,
            Confirm,
            Port,
            Update,
            Onboarding,
            Tour,
            Popover,
            Browser,
            AssistantDrawer,
            CrashNotice,
            SidebarFilter,
        }
        let has_confirm = self.ctx.confirm.as_ref().is_some_and(|c| !c.pending().is_empty());
        let has_popover = self.jobs_open || self.results.open || self.topbar_overflow;
        let has_browser = self.kaggle.open || self.hub.open;
        let has_crash = !self.in_snapshot && crate::crash::pending().is_some();
        // Strictly mirrors top-to-bottom draw Z-order; active dropdown/menu popups own Escape first.
        let esc_target = if !ui.input.key(modeldive_ui::Key::Escape) || ui.state.popup.is_some() {
            EscTarget::None
        } else if self.intro.active {
            EscTarget::Intro
        } else if has_confirm {
            EscTarget::Confirm
        } else if self.palette.open {
            EscTarget::Palette
        } else if self.port.open {
            EscTarget::Port
        } else if self.ctx.update.modal_open {
            EscTarget::Update
        } else if self.tour.open {
            EscTarget::Tour
        } else if self.onboarding.open {
            EscTarget::Onboarding
        } else if has_popover {
            EscTarget::Popover
        } else if has_browser {
            EscTarget::Browser
        } else if assistant_drawer {
            EscTarget::AssistantDrawer
        } else if has_crash {
            EscTarget::CrashNotice
        } else {
            EscTarget::SidebarFilter
        };
        // While a modal overlay (intro, onboarding, update, import/export, palette, tour, popovers) or confirmation sheet is open,
        // prevent underlying views from catching clicks meant for the overlay.
        let blocked = ui.blocked;
        let sheet_rect = components::client_tokens::sheet_bounds(&self.ctx);
        let modal_blocked = if self.intro.active
            || self.onboarding.open
            || self.ctx.update.modal_open
            || self.port.open
            || self.palette.open
            || self.tour.open
            || self.jobs_open
            || self.results.open
            || self.topbar_overflow
        {
            Some(all)
        } else if blocked.is_none() {
            sheet_rect
        } else {
            blocked
        };
        ui.blocked = modal_blocked;
        // When the interactive spotlight tour is open (and no higher modal is above it), leave its
        // highlighted live UI landmark clickable while everything dimmed outside stays blocked.
        let tour_active = self.tour.open
            && !self.intro.active
            && !self.onboarding.open
            && !self.ctx.update.modal_open
            && !self.port.open
            && !self.palette.open;
        if tour_active {
            ui.state.spotlight_hole = self.tour.interactive_hole();
            ui.state.spotlight_card = self.tour.card_rect();
        } else {
            ui.state.spotlight_hole = None;
            ui.state.spotlight_card = None;
        }
        // Keep sidebar FocusMode strictly synced with the global Simple/Advanced setting
        // (even when changed from Settings → General or an Assistant capability call).
        if !self.ctx.settings.advanced_controls && self.sidebar_state.focus != shell::sidebar::FocusMode::Simple {
            self.sidebar_state.focus = shell::sidebar::FocusMode::Simple;
        } else if self.ctx.settings.advanced_controls && self.sidebar_state.focus == shell::sidebar::FocusMode::Simple {
            self.sidebar_state.focus = shell::sidebar::FocusMode::All;
        }
        self.sidebar(ui, side, esc_target == EscTarget::SidebarFilter);
        let prev_a11y_skip = ui.state.a11y_skip;
        if assistant_drawer {
            if ui.blocked.is_none() {
                ui.blocked = Some(main);
            }
            // Hide dimmed background view controls from screen readers while the opaque
            // slide-over Assistant drawer covers `main`.
            ui.state.a11y_skip = true;
        }
        let view_main = self.update_banner(ui, view_main);
        let view_main = if self.workflow.is_active() {
            let (wf_bar, rest_main) = view_main.take_top(36.0);
            if let Some(act) = self.workflow.draw_bar(ui, wf_bar) {
                self.apply_workflow_action(act);
            }
            rest_main
        } else {
            view_main
        };
        let content = view_main.inset(20.0);
        // Prevent split pane from ever duplicating the primary view.
        if self.split_view == Some(self.section) {
            self.split_view = None;
        }
        let split_idx = self.split_view.filter(|_| !self.kaggle.open && !self.hub.open && !(self.ctx.model.is_none() && self.showing_welcome) && content.w >= 640.0);
        let mut ask_override_view: Option<&'static str> = None;

        if self.kaggle.open {
            components::header::begin_view();
            match self.kaggle.draw_with_escape(ui, &mut self.ctx, content, esc_target == EscTarget::Browser) {
                Some(shell::kaggle::Action::OpenModel(spec, version, files, licence)) => self.ctx.opening = Some(open_kaggle(*spec, version, files, licence)),
                Some(shell::kaggle::Action::OpenDataset(path, three_d)) => {
                    let view = if three_d { "Datasets 3-D" } else { "Datasets" };
                    if let Some(i) = self.views.iter().position(|v| v.name() == view) {
                        self.views[i].act(&mut self.ctx, "open", &modeldive_core::obj! { "path" => path });
                    }
                    self.select(view);
                }
                None => {}
            }
            if components::header::take_ask() {
                let label = lang::tr("Open from Kaggle");
                self.ctx.ask_draft = Some((lang::trf("Explain what {} is showing right now.", &[&label]), Some((label, "Browsing Kaggle datasets, models, and competitions in ModelDive.".into()))));
            }
        } else if self.hub.open {
            components::header::begin_view();
            if let Some(shell::hub::Action::Open(info, chosen)) = self.hub.draw_with_escape(ui, &mut self.ctx, content, esc_target == EscTarget::Browser) {
                self.ctx.opening = Some(open_remote(*info, chosen));
            }
            if components::header::take_ask() {
                let label = lang::tr("Open from Hugging Face");
                self.ctx.ask_draft = Some((lang::trf("Explain what {} is showing right now.", &[&label]), Some((label, "Browsing Hugging Face Hub repositories to stream directly in ModelDive.".into()))));
            }
        } else if self.ctx.model.is_none() && self.ctx.opening.is_some() {
            ui.spinner(content.x + content.w / 2.0, content.y + content.h / 2.5, 14.0);
        } else if self.ctx.model.is_none() && self.showing_welcome {
            self.welcome(ui, view_main);
        } else {
            // Compute primary & optional companion split pane rectangles + RTL-aware draggable divider.
            let (primary_r, companion_r) = if split_idx.is_some() {
                let div_w = 12.0;
                let lead_w = ((content.w - div_w) * self.split_ratio).clamp(260.0, (content.w - div_w - 260.0).max(260.0));
                let rtl = ui.state.rtl;
                let div_x = if rtl { content.right() - lead_w - div_w } else { content.x + lead_w };
                let div_r = Rect::new(div_x, content.y, div_w, content.h);
                if ui.hover(div_r) || self.split_dragging {
                    ui.set_cursor(modeldive_ui::Cursor::ResizeH);
                }
                if ui.hover(div_r) && ui.input.pressed {
                    self.split_dragging = true;
                }
                if !ui.input.down {
                    self.split_dragging = false;
                }
                if self.split_dragging {
                    let raw = if rtl {
                        (content.right() - ui.input.mouse.0) / (content.w - div_w).max(1.0)
                    } else {
                        (ui.input.mouse.0 - content.x) / (content.w - div_w).max(1.0)
                    };
                    self.split_ratio = raw.clamp(0.28, 0.72);
                }
                let lx = div_r.x + div_w * 0.5;
                ui.canvas.fill_rect(Rect::new(lx - 0.5, div_r.y, 1.0, div_r.h), if self.split_dragging || ui.hover(div_r) { t.series } else { t.border });
                let (p_r, c_r) = if rtl {
                    let p_r = Rect::new(div_r.right() + 4.0, content.y, (content.right() - div_r.right() - 4.0).max(200.0), content.h);
                    let c_r = Rect::new(content.x, content.y, (div_r.x - content.x - 4.0).max(200.0), content.h);
                    (p_r, c_r)
                } else {
                    let p_r = Rect::new(content.x, content.y, (lead_w - 4.0).max(200.0), content.h);
                    let c_r = Rect::new(div_r.right() + 4.0, content.y, (content.right() - div_r.right() - 4.0).max(200.0), content.h);
                    (p_r, c_r)
                };
                (p_r, Some(c_r))
            } else {
                (content, None)
            };

            // Primary pane.
            if self.ctx.model.is_none() && self.views.get(self.section).is_some_and(|v| !v.works_without_model()) {
                let (name, hint) = self.views.get(self.section).map(|v| (v.name(), v.hint())).unwrap_or(("", ""));
                components::header::begin_view_named(name);
                let mn_r = Rect::new(primary_r.x, primary_r.y, primary_r.w, (view_main.bottom() - primary_r.y).max(primary_r.h));
                if companion_r.is_some() {
                    ui.canvas.push_clip(mn_r);
                }
                self.model_needed(ui, mn_r, name, hint, "primary");
                if companion_r.is_some() {
                    ui.canvas.pop_clip();
                }
                if components::header::take_ask() {
                    ask_override_view = Some(name);
                }
            } else if let Some(v) = self.views.get_mut(self.section) {
                let origin = self.view_origin.get(v.name()).copied();
                let name = v.name();
                components::header::begin_view_named(name);
                modeldive_ui::audit::in_view(true);
                // Track beginner Learning Path progress as the user explores real views.
                if let Some(lid) = components::learn::lesson_for_view(name) {
                    let counts = self.ctx.model.is_some() || v.works_without_model();
                    if counts {
                        self.ctx.settings.mark_lesson_done(lid);
                    }
                }
                // Full-page scrollable views extend flush to the status bar divider so scrolling
                // content is never sliced off mid-row by an invisible bottom margin.
                let view_r = if matches!(name, "Settings" | "About") {
                    Rect::new(primary_r.x, primary_r.y, primary_r.w, (view_main.bottom() - primary_r.y).max(primary_r.h))
                } else {
                    primary_r
                };
                if companion_r.is_some() {
                    ui.canvas.push_clip(view_r);
                }
                let recurrent = self.ctx.model.as_ref().is_some_and(|m| modeldive_engine::family::recurrent(m.family.family.id));
                let (after_guide, guide_action) = components::learn::draw_banner(ui, &self.ctx.settings, view_r, name, recurrent);
                let full = after_guide;
                let pane_content = if components::recorder::INLINE.contains(&name) {
                    let (rep, open) = self.rec_inline.entry(name).or_default();
                    components::recorder::strip(ui, &mut self.ctx, full, name, rep, open)
                } else {
                    full
                };
                let clipped = pane_content.h < full.h;
                if clipped {
                    ui.canvas.push_clip(Rect::new(full.x - 20.0, full.y - 20.0, full.w + 40.0, pane_content.bottom() - full.y + 24.0));
                }
                let strip = Rect::new(full.x, pane_content.bottom(), full.w, full.bottom() - pane_content.bottom());
                let before = ui.blocked;
                if clipped && before.is_none() {
                    ui.blocked = Some(strip);
                }
                let draw_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    jobs::with_origin(origin, || v.draw(ui, &mut self.ctx, pane_content));
                }));
                if draw_res.is_err() {
                    let msg = format!("View \"{name}\" encountered an internal error and recovered.");
                    let Ui { canvas, text, .. } = ui;
                    canvas.fill_round_rect(Rect::new(pane_content.x + 16.0, pane_content.y + 16.0, (pane_content.w - 32.0).max(200.0), 56.0), 10.0, t.surface);
                    text.draw(canvas, &msg, pane_content.x + 30.0, pane_content.y + 50.0, 14.0, Font::Medium, t.ink);
                }
                if clipped && ui.blocked == Some(strip) {
                    ui.blocked = before;
                }
                if clipped {
                    ui.canvas.pop_clip();
                }
                notes::set_here(name);
                views::notes::badge(ui, &mut self.ctx, pane_content, name);
                if companion_r.is_some() {
                    ui.canvas.pop_clip();
                }
                if components::header::take_ask() {
                    ask_override_view = Some(name);
                }
                match guide_action {
                    components::learn::BannerAction::None => {}
                    components::learn::BannerAction::Go(target) => {
                        self.ctx.go = Some(workspace::Target { view: target.into(), ..Default::default() });
                    }
                    components::learn::BannerAction::GoGlossary => {
                        self.ctx.open_in("Tutorial", workspace::Target::new().term(""));
                    }
                    components::learn::BannerAction::DismissAll => {
                        self.ctx.settings.learning_hints = false;
                    }
                }
                modeldive_ui::audit::in_view(false);
            }

            // Optional side-by-side companion pane.
            if let (Some(sec_idx), Some(comp_r)) = (split_idx, companion_r) {
                ui.state.rtl = lang::rtl();
                let (bar_r, comp_body) = comp_r.take_top(34.0);
                ui.canvas.fill_round_rect(Rect::new(bar_r.x, bar_r.y, bar_r.w, 28.0), 7.0, t.surface);
                ui.canvas.stroke_round_rect(Rect::new(bar_r.x, bar_r.y, bar_r.w, 28.0), 7.0, 1.0, t.border);

                // Cached companion dropdown choices (avoids allocating 90 translated strings twice/frame).
                let cache_key = (self.section, sec_idx, self.ctx.model.is_some(), lang::code());
                if self.split_dd_cache.as_ref().is_none_or(|(k, _, _)| *k != cache_key) {
                    let cur_primary = self.views.get(self.section).map(|v| v.name()).unwrap_or("");
                    let mut indices = Vec::new();
                    let mut labels = Vec::new();
                    for (i, v) in self.views.iter().enumerate() {
                        if i != self.section
                            && v.name() != cur_primary
                            && !shell::sidebar::is_footer_view(v.name())
                            && (self.ctx.model.is_some() || v.works_without_model() || i == sec_idx)
                        {
                            indices.push(i);
                            labels.push(lang::tr(shell::sidebar::display_name(v.name())));
                        }
                    }
                    self.split_dd_cache = Some((cache_key, indices, labels));
                }
                let (_, cand_indices, opts) = self.split_dd_cache.as_ref().unwrap();
                let cur_pos = cand_indices.iter().position(|&i| i == sec_idx).unwrap_or(0);
                let dd_w = (bar_r.w * 0.44).clamp(110.0, 196.0);
                let dd_r = ui.at(bar_r, 2.0, dd_w, bar_r.y + 1.0, 26.0);
                let picked_next = ui.dropdown(modeldive_ui::id("split-companion-dd"), dd_r, opts, cur_pos).and_then(|p| cand_indices.get(p).copied());
                if let Some(new_i) = picked_next {
                    self.split_view = Some(new_i);
                }

                // Truthful workspace sync badge: only shown when BOTH panes actively sync `ctx.ws`.
                let active_sec = self.split_view.unwrap_or(sec_idx);
                let both_sync = self.views.get(self.section).is_some_and(|v| v.syncs_workspace())
                    && self.views.get(active_sec).is_some_and(|v| v.syncs_workspace());
                let close_r = ui.at(bar_r, bar_r.w - 26.0, 24.0, bar_r.y + 2.0, 24.0);
                let swap_r = ui.at(bar_r, bar_r.w - 54.0, 24.0, bar_r.y + 2.0, 24.0);
                let sync_off = dd_w + 10.0;
                let sync_w = (bar_r.w - sync_off - 60.0).max(0.0);
                if both_sync && sync_w >= 86.0 {
                    let sync_txt = format!(
                        "● {} · L{} H{} · #{}",
                        lang::tr_s("Synced"),
                        self.ctx.ws.layer.unwrap_or(0),
                        self.ctx.ws.head.unwrap_or(0),
                        self.ctx.ws.token.unwrap_or(0)
                    );
                    ui.label(ui.at(bar_r, sync_off, sync_w, bar_r.y, 28.0), &sync_txt, 11.0, modeldive_ui::Font::Mono, t.good);
                }
                let mut do_swap = false;
                let mut do_close = false;
                if ui.button(swap_r, "⇄", modeldive_ui::ButtonKind::Ghost) {
                    do_swap = true;
                }
                if ui.hover(swap_r) {
                    ui.tooltip(swap_r, lang::tr("Swap left and right views"));
                }
                if ui.button(close_r, "×", modeldive_ui::ButtonKind::Ghost) {
                    do_close = true;
                }
                if ui.hover(close_r) {
                    ui.tooltip(close_r, lang::shortcuts(&lang::tr("Close split view (⌘\\)")));
                }

                // Draw companion view clipped cleanly to `comp_body`.
                if self.ctx.model.is_none() && self.views.get(active_sec).is_some_and(|v| !v.works_without_model()) {
                    let (cname, chint) = self.views.get(active_sec).map(|v| (v.name(), v.hint())).unwrap_or(("", ""));
                    components::header::begin_view_named(cname);
                    ui.canvas.push_clip(comp_body);
                    self.model_needed(ui, comp_body, cname, chint, "companion");
                    ui.canvas.pop_clip();
                    if components::header::take_ask() {
                        ask_override_view = Some(cname);
                    }
                } else if let Some(cv) = self.views.get_mut(active_sec) {
                    let cname = cv.name();
                    components::header::begin_view_named(cname);
                    ui.canvas.push_clip(comp_body);
                    let comp_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        cv.draw(ui, &mut self.ctx, comp_body);
                    }));
                    if comp_res.is_err() {
                        let msg = format!("Companion view \"{cname}\" encountered an internal error.");
                        let Ui { canvas, text, .. } = ui;
                        canvas.fill_round_rect(Rect::new(comp_body.x + 12.0, comp_body.y + 12.0, (comp_body.w - 24.0).max(160.0), 48.0), 8.0, t.surface);
                        text.draw(canvas, &msg, comp_body.x + 24.0, comp_body.y + 40.0, 13.0, Font::Medium, t.ink);
                    }
                    ui.canvas.pop_clip();
                    if components::header::take_ask() {
                        ask_override_view = Some(cname);
                    }
                }
                if do_swap {
                    if let Some(sv) = self.split_view {
                        let prev = self.section;
                        self.section = sv;
                        self.split_view = Some(prev);
                    }
                }
                if do_close {
                    self.split_view = None;
                }
            }
        }
        // A view with dense charts may have switched mirroring off for itself.
        ui.state.rtl = lang::rtl();
        ui.state.a11y_skip = prev_a11y_skip;
        ui.blocked = modal_blocked;
        if let Some(w) = self.ctx.model.as_mut().and_then(|m| m.memory_warning.take()) {
            self.ctx.notify(modeldive_ui::NoticeKind::Warning, w);
        }
        // Topbar stays clickable while only its own `⋯` overflow popover or top-anchored History popover is open.
        let bar_blocked = ui.blocked;
        let full_modal = self.intro.active || self.onboarding.open || self.ctx.update.modal_open || self.port.open || self.palette.open || self.tour.open;
        if !full_modal && !self.jobs_open && (!self.results.open || self.results.anchor_top) {
            ui.blocked = blocked;
        }
        self.topbar(ui, top);
        // Status bar stays clickable even when its own popover is open (so clicking History/Jobs toggles it closed).
        if !full_modal && !self.topbar_overflow && !(self.results.open && self.results.anchor_top) {
            ui.blocked = blocked;
        } else {
            ui.blocked = bar_blocked;
        }
        self.statusbar(ui, status);
        ui.blocked = bar_blocked;
        if let Some(vname) = ask_override_view {
            let context = self.view_context(vname);
            let label = lang::tr(shell::sidebar::display_name(vname));
            self.ctx.ask_draft = Some((lang::trf("Explain what {} is showing right now.", &[&label]), Some((label, context))));
        } else if components::header::take_ask() {
            self.ask_about_view();
        }
        if let Some((q, label, mut data, with_view)) = components::ask::take() {
            if with_view {
                let view = self.current();
                let context = self.view_context(view);
                data = format!("view: {view}\n{data}\n\n{context}");
            }
            self.ctx.ask_draft = Some((q, Some((label, data))));
        }
        if let Some((q, attach)) = self.ctx.ask_draft.take() {
            self.assistant.prefill(&q, attach);
            self.ctx.settings.assistant_open = true;
            ui.state.focus = Some(modeldive_ui::id("assistant-input"));
            ui.state.animating = true;
        }
        if let Some(m) = &self.ctx.model {
            let key = m.path.display().to_string();
            self.assistant.for_model(&key);
        }
        if self.assistant.waiting_engine {
            // A question for the open model: load its engine, then ask; if it cannot load, say why.
            let ready = self.ctx.model.as_mut().map(|m| (m.engine().is_some(), m.engine_state()));
            match ready {
                Some((true, _)) => {
                    let settings = self.ctx.settings.clone();
                    let snap = self.snapshot();
                    self.assistant.resume(&settings, snap);
                }
                Some((false, EngineState::Failed(e))) => self.assistant.engine_failed(&e),
                Some((false, _)) => ui.state.animating = true,
                None => self.assistant.waiting_engine = false,
            }
        }
        if show_assistant {
            let mut close_drawer = false;
            if assistant_drawer {
                ui.canvas.fill_rect(main, modeldive_ui::Color::rgba(0, 0, 0, 0.28));
                let shadow_x = if ui.state.rtl { panel.right() } else { panel.x - 8.0 };
                ui.canvas.fill_rect(Rect::new(shadow_x, panel.y, 8.0, panel.h), modeldive_ui::Color::rgba(0, 0, 0, 0.14));
                if esc_target == EscTarget::AssistantDrawer || (ui.input.pressed && ui.hover(main) && !ui.hover(panel.inset(-4.0))) {
                    close_drawer = true;
                }
            }
            let info = self.assistant_info();
            if let Some(q) = self.ctx.ask.take() {
                let snap = self.snapshot();
                self.assistant.ask(&q, &self.ctx.settings, snap);
            }
            // Move `Settings` out with a zero-allocation placeholder instead of cloning `Settings`
            // and `Vec<Provider>` every frame while the assistant panel is open, temporarily
            // swapping the real `Settings` back in whenever `take_snapshot` queries views.
            let mut settings = std::mem::replace(&mut self.ctx.settings, settings::Settings::empty_placeholder());
            let mut assistant = std::mem::take(&mut self.assistant);
            let actions = {
                let me = std::cell::RefCell::new(&mut *self);
                let take_snapshot = |s: &mut settings::Settings| {
                    let mut m = me.borrow_mut();
                    std::mem::swap(&mut m.ctx.settings, s);
                    let snap = m.snapshot();
                    std::mem::swap(&mut m.ctx.settings, s);
                    snap
                };
                assistant.draw(ui, panel, &mut settings, &info, &take_snapshot)
            };
            self.assistant = assistant;
            self.ctx.settings = settings;
            if close_drawer {
                self.ctx.settings.assistant_open = false;
                ui.state.focus = None;
            }
            for a in actions {
                match a {
                    assistant::PanelAction::AddKey => {
                        self.open_key_settings();
                        ui.state.focus = Some(modeldive_ui::id("prov-key"));
                    }
                    assistant::PanelAction::Go(v) => self.ctx.open_in(&v, self.ctx.ws.target(&v)),
                    assistant::PanelAction::Close => self.ctx.settings.assistant_open = false,
                }
            }
        } else if self.ctx.ask.is_some() {
            self.ctx.settings.assistant_open = true;
            ui.state.animating = true;
        }
        // Hand-offs asked for while drawing, and glossary terms clicked in any view.
        if let Some(term) = components::terms::take_click() {
            self.ctx.open_in("Tutorial", workspace::Target::new().term(term));
        }
        if let Some(target) = self.ctx.go.take() {
            self.go(target);
        }
        if self.ctx.ws != self.saved_ws {
            catalog::events::bump();
            let now = std::time::Instant::now();
            let since = *self.ws_dirty_at.get_or_insert(now);
            // Debounce disk writes while scrubbing sliders or playback timelines.
            if !ui.input.down || since.elapsed() >= std::time::Duration::from_millis(500) {
                if let Some(m) = &self.ctx.model {
                    self.ctx.ws.save(&m.path);
                }
                self.saved_ws = self.ctx.ws.clone();
                self.ws_dirty_at = None;
            }
        } else {
            self.ws_dirty_at = None;
        }
        ui.blocked = blocked;
        ui.state.spotlight_hole = None;
        ui.state.spotlight_card = None;
        self.crash_notice(ui, all, esc_target == EscTarget::CrashNotice);
        if shell::tour::take_open() {
            self.open_tour(0);
        }
        if shell::onboarding::take_open() {
            self.open_onboarding();
        }
        if shell::intro::take_play() {
            self.close_overlays();
            self.intro.play();
        }
        if let Some(tab) = shell::port::take_open() {
            self.close_overlays();
            self.port.show(tab);
        }
        self.topbar_overflow_popover(ui, top, esc_target == EscTarget::Popover);
        self.status_popovers(ui, top, status, esc_target == EscTarget::Popover);
        if !self.intro.active {
            self.onboarding_frame(ui, all, esc_target == EscTarget::Onboarding);
            self.tour_frame(ui, all, main, esc_target == EscTarget::Tour);
            self.update_modal_frame(ui, all, esc_target == EscTarget::Update);
        }
        if let Some(act) = self.port.draw(ui, &mut self.ctx, all, esc_target == EscTarget::Port) {
            self.apply_port_action(act);
        }
        self.palette_frame(ui, all, esc_target == EscTarget::Palette);
        components::client_tokens::sheet_with_escape(ui, &self.ctx, all, esc_target == EscTarget::Confirm);
        if self.ctx.settings.hover_explanations {
            components::terms::draw_card(ui, ui.input.time as f32);
            components::help::draw_card(ui);
        } else {
            let _ = components::terms::take_hover();
            components::help::begin_frame();
            ui.state.tooltip = None;
            ui.state.tooltip_avoid = None;
        }
        let intro_running = self.intro.draw(ui, all, esc_target == EscTarget::Intro);
        if !intro_running && self.pending_first_run_onboarding {
            self.pending_first_run_onboarding = false;
            self.open_onboarding();
            ui.state.animating = true;
        } else if !intro_running && self.pending_first_run_tour {
            self.pending_first_run_tour = false;
            self.open_tour(0);
            ui.state.animating = true;
        }
        // Keep `ui.state.modal_active` truthful through `ui.finish()` so Wayland CSD compositors
        // (GNOME/Mutter on Ubuntu, Fedora, Debian, Pop!_OS) never hijack clicks on open modals.
        if self.intro.active
            || self.onboarding.open
            || self.tour.open
            || self.ctx.update.modal_open
            || self.port.open
            || self.palette.open
            || self.jobs_open
            || self.results.open
            || self.topbar_overflow
        {
            ui.state.modal_active = true;
        }
        // Calls from the API, MCP and the assistant, then the server's on/off switch (skipped in snapshots).
        if !self.in_snapshot {
            self.api_tick();
            self.server_tick();
            self.xr_tick();
        }
        // Remember whether a text input held focus this frame so ⌘Z/⇧⌘Z next frame stays inside
        // text fields when editing text and routes to app/view Undo/Redo otherwise.
        self.text_field_focused = ui.state.focus_is_text;
        self.capture_undo_frame(ui.input.down);
        if let Some(since) = self.history_dirty_at {
            if !self.in_snapshot && (!ui.input.down || since.elapsed() >= std::time::Duration::from_millis(250)) {
                self.history.save_with_undo_async(self.undo.to_json());
                self.history_dirty_at = None;
            }
        }
        if self.ctx.settings != self.saved && !self.in_snapshot && !self.onboarding.open {
            let now = std::time::Instant::now();
            let since = *self.settings_dirty_at.get_or_insert(now);
            // Debounce and flush settings asynchronously off the UI thread while dragging sliders.
            if !ui.input.down || since.elapsed() >= std::time::Duration::from_millis(400) {
                self.ctx.settings.save_async();
                self.saved = self.ctx.settings.clone();
                self.settings_dirty_at = None;
            }
        } else {
            self.settings_dirty_at = None;
        }
        if let Some((msg, since)) = self.ctx.notice.clone() {
            let since = if since == 0.0 { ui.input.time } else { since };
            self.ctx.notice = Some((msg.clone(), since));
            let max_tw = (w - 120.0).max(160.0);
            let single_w = ui.text_width(&msg, 13.0, Font::Regular);
            let tw = single_w.min(max_tw);
            let wrapped_h = if single_w > max_tw {
                ui.paragraph_height(tw, &msg, 13.0, Font::Regular).min(66.0)
            } else {
                18.0
            };
            let th = (wrapped_h + 22.0).max(40.0);
            let r = Rect::new((w - tw - 40.0) / 2.0, (h - 24.0 - th).max(60.0), tw + 40.0, th);
            let (fill, ink) = t.notice(self.ctx.notice_kind_of(&msg));
            ui.canvas.fill_round_rect(r, 10.0, fill);
            if single_w > max_tw {
                ui.canvas.push_clip(r.inset(8.0));
                ui.paragraph(Rect::new(r.x + 20.0, r.y + 11.0, tw, th - 16.0), &msg, 13.0, Font::Regular, ink);
                ui.canvas.pop_clip();
                if ui.hover(r) {
                    ui.tooltip(r, msg.clone());
                }
            } else {
                ui.label_center(r, &msg, 13.0, Font::Regular, ink);
            }
            if ui.input.time - since > 6.0 || ui.clicked(r) {
                self.ctx.notice = None;
                self.ctx.notice_kind = None;
            } else {
                ui.wake_in((6.0 - (ui.input.time - since)).clamp(0.1, 6.0));
            }
        }
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        if self.onboarding.open {
            self.onboarding.restore_preview(&mut self.ctx.settings);
        }
        if self.ctx.settings != self.saved && !self.in_snapshot {
            self.ctx.settings.save();
        }
        if self.ctx.ws != self.saved_ws && !self.in_snapshot {
            if let Some(m) = &self.ctx.model {
                self.ctx.ws.save(&m.path);
            }
        }
        if self.history_dirty_at.is_some() && !self.in_snapshot {
            self.history.save_with_undo(self.undo.to_json());
        }
    }
}
