//! Open model session state (`Opened`, `Engine`, `Runner`, `Ctx`, `UpdateState`, `ServerInfo`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_core::{Json, Source};

use crate::jobs::{self, Job};
use crate::lang::{self, mark, tr, trf};
use crate::{catalog, pipeline, remote, server, sessions, settings, updater, util, workspace, xr};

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
pub const KIND_TITLES: [&str; 7] = [mark("Classic machine learning"), mark("Text generation"), mark("Translation"), mark("Speech to text"), mark("Vision encoder"), mark("Neural network"), mark("Not runnable")];

/// The open model, shared by every view.
pub struct Opened {
    pub path: PathBuf,
    pub source: Arc<dyn Source>,
    /// Changes being tried on it (Mindbreaker): everything this model runs is loaded with them.
    pub edits: Option<Arc<modeldive_core::edited::Edits>>,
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.translator.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the translation model"));
                modeldive_core::edited::with(edits, || modeldive_engine::seq2seq::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.listener.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the speech model"));
                modeldive_core::edited::with(edits, || modeldive_engine::whisper::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.audio.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the audio model"));
                modeldive_core::edited::with(edits, || modeldive_engine::audio_model::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.policy.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the policy"));
                modeldive_core::edited::with(edits, || modeldive_engine::rl_policy::Policy::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.gnn.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the graph network"));
                modeldive_core::edited::with(edits, || modeldive_engine::gnn_load::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.rec.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the recommender"));
                modeldive_core::edited::with(edits, || crate::views::rec_run::open(&path)).map(Arc::new)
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.generative.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the generative model"));
                modeldive_core::edited::with(edits, || modeldive_engine::gen::Gen::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.forecaster.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the forecaster"));
                modeldive_core::edited::with(edits, || modeldive_engine::ts::Forecaster::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.encoder.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the encoder"));
                modeldive_core::edited::with(edits, || modeldive_engine::encoder::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.vision.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the vision encoder"));
                modeldive_core::edited::with(edits, || modeldive_engine::vision::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.vit.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the image model"));
                modeldive_core::edited::with(edits, || modeldive_engine::vit::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.vlm.get_or_insert_with(|| {
            Job::spawn_model(move |p| {
                p.set(0.2, tr("Reading the vision tower, connector and language model"));
                modeldive_core::edited::with(edits, || modeldive_engine::vlm::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let list = loras.to_vec();
        let (_, job) = self.diffusion.get_or_insert_with(|| {
            let adapters: Vec<modeldive_engine::sd_lora::Adapter> = list.iter().map(|(f, s)| modeldive_engine::sd_lora::Adapter { path: f.into(), strength: *s }).collect();
            let job = Job::spawn_model(move |p| {
                p.set(0.1, if adapters.is_empty() { tr("Loading the UNet, VAE and text encoder") } else { tr("Loading the pipeline and merging the LoRA weights") });
                modeldive_engine::sd_pipe::set_available_memory(modeldive_ui::sys::memory_available().unwrap_or(0));
                modeldive_core::edited::with(edits, || modeldive_engine::sd_pipe::Pipeline::open_with(&path, &adapters)).map(Arc::new).map_err(|e| e.to_string())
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
        let (path, edits) = (self.path.clone(), self.edits.clone());
        let job = self.clip.get_or_insert_with(|| {
            Job::spawn(move |p| {
                p.set(0.2, tr("Reading the image and text towers"));
                modeldive_core::edited::with(edits, || modeldive_engine::clip::open(&path)).map(Arc::new).map_err(|e| e.to_string())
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
    /// When `poll` last looked whether the daily check is due.
    pub last_due_look: Option<std::time::Instant>,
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

/// Secrets left out of a picture made for a client that may not have them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hide {
    /// The headset pairing code and its QR link.
    pub pairing: bool,
    /// The app's own token, and results of calls the user tried.
    pub tokens: bool,
}

pub struct Ctx {
    /// The Equations style: its switch, cards and camera, shared by every view that has it.
    pub eq: crate::views::eqflow::pane::Pane,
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
    /// What each of those views is for, in a sentence (the headset says it beside the name).
    pub hints_here: Vec<&'static str>,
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
    /// What the picture being drawn for an API client must leave out (nothing in the window).
    pub hide: Hide,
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
        let mut ctx = Ctx { model: None, opening: None, recent, other: None, notice: None, notice_kind: None, settings, ask: None, ask_draft: None, ws: workspace::Workspace::default(), go: None, views_here: Vec::new(), hints_here: Vec::new(), api: None, server: None, server_error: None, clients: None, token_rotated: None, need_clients: false, confirm: None, new_token: None, pipeline_cache: Default::default(), to_canvas: None, xr: Default::default(), sessions: Default::default(), update: UpdateState::default(), hide: Hide::default(), eq: Default::default() };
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

/// The model file of a folder that has no config: recommenders, graph networks, GANs and policies
/// are known by their file, so the folder opens as that file.
fn lone_model(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() || ["config.json", "model_index.json"].iter().any(|f| dir.join(f).exists()) {
        return None;
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["pt", "pth", "ckpt", "onnx"].contains(&e))).collect();
    // A folder of many files is a collection, not one model.
    if files.len() > 4 {
        return None;
    }
    files.sort_by_key(|p| (p.file_stem().is_none_or(|s| s != "model"), p.extension().is_some_and(|e| e == "onnx"), p.clone()));
    files.into_iter().find(|p| matches!(modeldive_engine::kind::detect(p).kind, ModelKind::Recommender | ModelKind::Gnn | ModelKind::Generative | ModelKind::Policy))
}

/// The same model with changes in front of its weights: every page runs it changed, and nothing
/// is written.
pub fn open_edited(edits: Arc<modeldive_core::edited::Edits>) -> Job<Opened> {
    Job::spawn(move |p| edited_now(edits, p)).named(&tr("Waking the changed model"))
}

pub(crate) fn edited_now(edits: Arc<modeldive_core::edited::Edits>, p: &jobs::Progress) -> Result<Opened, String> {
    let mut m = modeldive_core::edited::with(Some(edits.clone()), || open_now(edits.path.clone(), p))?;
    m.edits = Some(edits);
    let name = trf("{} (changed)", &[&m.name()]);
    m.summary.insert("name", name);
    Ok(m)
}

pub(crate) fn open_now(path: PathBuf, p: &jobs::Progress) -> Result<Opened, String> {
    // Changes kept by Mindbreaker: the model they belong to, changed.
    if path.extension().is_some_and(|e| e == modeldive_core::edited::recipe::EXTENSION) {
        let e = modeldive_core::edited::Edits::load(&path).map_err(|e| e.to_string())?;
        return edited_now(Arc::new(e), p);
    }
    {
        // `hf://…`, a Hub URL or an https file: a stub folder whose weights stay on the server.
        let path = match modeldive_core::remote::hub::resolve(&path.to_string_lossy(), &|k, f| p.set(0.05 + 0.5 * k, trf("Fetching {}", &[&f]))) {
            Some(r) => r.map_err(|e| remote::explain(&e))?,
            None => path,
        };
        let path = lone_model(&path).unwrap_or(path);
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
        // A regression or a forest is run as a graph, but nobody would call it a neural network.
        let about = source.metadata().to_compact();
        let neural = about.contains("MLP") || about.contains("MultilayerPerceptron") || about.contains("NeuralNetwork");
        if matches!(source.format().as_str(), "sklearn" | "xgboost" | "lightgbm" | "catboost" | "pmml") && !neural && matches!(detected.kind, ModelKind::Network(_)) {
            summary.insert("kind", modeldive_core::obj! { "label" => KIND_TITLES[0], "confidence" => 1.0, "reasons" => Json::Array(vec![Json::from(detected.description.clone())]) });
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
        Ok(Opened { path, edits: None, source, runnable, summary, tokens, engine: None, kind: detected.kind, kind_description: detected.description, memory_warning: None, translator: None, listener: None, audio: None, audio_kind, policy: None, forecaster: None, gnn: None, rec: None, generative: None, vision: None, vit: None, image_classifier, contrastive, clip: None, diffusion: None, encoder: None, network: None, remote, family, vlm_model, vlm: None, cellgemma })
    }
}

#[cfg(test)]
mod lone_model_tests {
    use super::*;

    #[test]
    fn a_folder_with_a_recommender_opens_as_its_model_file() {
        let all = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures");
        for (dir, file) in [("runners18/rec_mf", "model.pt"), ("runners18/rec_sasrec", "model.pt")] {
            assert_eq!(lone_model(&all.join(dir)), Some(all.join(dir).join(file)), "{dir}");
        }
        // A model with a config, and a folder of many models, stay as they are.
        assert_eq!(lone_model(&all.join("runners18/nomic_embed")), None);
        assert_eq!(lone_model(&all.join("runners16")), None);
    }
}
