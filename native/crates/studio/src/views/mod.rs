//! The views, in the order the sidebar shows them.

mod attribution;
pub mod codelab;
mod codelab_tasks;
mod steering;
pub mod experts;
pub mod guided;
pub mod paper;
pub mod learning;
pub mod perplexity;
pub mod perplexity_read;
pub mod probes;
pub mod secrets;
mod routing;
mod tokenizer;
pub mod agentlab;
pub mod algo_draw;
#[cfg(feature = "algorithms")]
pub mod algorithms;
pub mod app;
pub mod archmap;
pub mod bench;
pub mod bench_sd_ui;
mod bench_show;
mod bench_tests;
pub mod data_link;
pub mod canvas;
pub mod compare;
pub mod creative;
pub mod creative2;
pub mod creative3;
pub mod creative4;
pub mod creative5;
pub mod f3d;
pub mod f3d_focus;
pub mod f3d_labels;
pub mod world3d_rooms;
pub mod f3d_bio;
pub mod f3d_concept;
pub mod f3d_land;
pub mod f3d_mri;
pub mod f3d_thought;
pub mod space3d_embed;
pub mod space3d_layout;
pub mod space3d_tok;
pub mod world3d;
pub mod world_any;
pub mod creative6;
pub mod convert;
pub mod edit;
pub mod data;
pub mod data3d;
pub mod datatk;
pub mod datatk_draw;
pub mod data3d_draw;
pub mod data3d_gpu;
pub mod data3d_embed;
pub mod data3d_graph;
pub mod data3d_scene;
pub mod build_parts;
pub mod data_draw;
pub mod design;
pub mod design_draw;
pub mod encode;
pub mod eqflow;
pub mod gen_draw;
pub mod gen_extras;
pub mod generate;
pub mod gen_gan;
pub mod gen_run;
pub mod live_gen;
pub mod tutorial_gen;
pub mod live_sd;
pub mod sd_run;
pub mod hardware;
pub mod hosted;
pub mod upstream;
pub mod recordings;
pub mod heads;
pub mod inside;
pub mod interp_circuits;
pub mod interp_features;
pub mod interp_tokens;
pub mod compose;
pub mod media;
pub mod listen_clap;
pub mod listen_codec;
pub mod listen_enc;
pub mod speak;
pub mod speak_t5;
pub mod forecast;
pub mod graph;
pub mod graph_core;
pub mod rec_run;
pub mod relies;
pub mod relies_draw;
pub mod relies_input;
pub mod recommend;
pub mod ts_draw;
pub mod live_ts;
pub mod tutorial_ts;
pub mod tutorial_gnn;
pub mod tutorial_rec;
pub mod tutorial_sound;
pub mod live_gnn;
pub mod live_rec;
pub mod live_clip;
pub mod live_cell;
pub mod live_vlm;
pub mod live_audio;
pub mod live_speak;
pub mod live_rl;
pub mod live_recur;
pub mod live_scene3d;
pub mod live_scene3d_gpu;
pub mod see_clip;
pub mod see_vit;
pub mod probe;
pub mod live;
pub mod live_net;
pub mod math;
pub mod notes;
pub mod math_tex;
pub mod live_t2t;
pub mod look;
pub mod look_inside;
pub mod mindbreaker;
pub mod model;
pub mod model_pipe;
pub mod run;
pub mod serve;
#[cfg(feature = "xr")]
pub mod headset;
pub mod models;
pub mod state;
pub mod space;
pub mod t2t_controls;
pub mod course;
pub mod tutorial;
pub mod tutorial_data;
pub mod tutorial_enc;
pub mod tutorial_quant;
pub mod tutorial_sd;
pub mod tutorial_vlm;
pub mod tutorial_seq;
pub mod tutorial_seq_draw;
pub mod train;
pub mod train_draw;
pub mod train_ft;
pub mod trust;
pub mod calibration;
pub mod deploy;
pub mod pro4;
pub mod eval;
pub mod failures;
pub mod arena;
pub mod profiler;
#[cfg(feature = "bio")]
pub mod bio;
pub mod bio_genome;
pub mod bio_life;
pub mod bio_mol3d;

use modeldive_ui::canvas::Rect;
use modeldive_ui::Ui;

use crate::workspace::Target;
use crate::Ctx;

// The shared components, under the names the views have always used.
pub use crate::catalog::spec::ActionSpec;
pub use creative5::depth_parts;
pub use crate::components::{button_width, empty, empty_button, error, header, need_engine, pairs, segmented, segmented_strip, segmented_width, stat, working};

/// Where a view sits in the sidebar. Groups with no view for the open model are not shown; the
/// later ones (Convert, Build, Train) are the places for the tabs still to come.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Section {
    Run,
    Understand,
    Inspect,
    Evaluate,
    Data,
    Convert,
    Build,
    Train,
    Learn,
    App,
}

impl Section {
    pub const ALL: [Section; 10] = [
        Section::Run,
        Section::Understand,
        Section::Inspect,
        Section::Evaluate,
        Section::Data,
        Section::Convert,
        Section::Build,
        Section::Train,
        Section::Learn,
        Section::App,
    ];
    pub fn title(self) -> &'static str {
        use crate::lang::mark;
        match self {
            Section::Inspect => mark("Inspect"),
            Section::Run => mark("Run"),
            Section::Understand => mark("Interpret"),
            Section::Evaluate => mark("Evaluate"),
            Section::Data => mark("Data & Bio"),
            Section::Convert => mark("Convert"),
            Section::Build => mark("Build"),
            Section::Train => mark("Train"),
            Section::Learn => mark("Learn"),
            Section::App => mark("Workspace"),
        }
    }
}

pub trait View {
    fn name(&self) -> &'static str;
    fn group(&self) -> &'static str;
    fn hint(&self) -> &'static str;
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect);
    /// A new model was opened: forget everything about the old one.
    fn reset(&mut self) {}
    fn busy(&self) -> bool {
        false
    }
    /// A snapshot run may be taken now although a job still runs (a diffusion run held
    /// mid-way for the picture, `MODELDIVE_SD_PAUSE_AT` / `MODELDIVE_SD_NOTBUSY`).
    fn snapshot_hold(&self) -> bool {
        false
    }
    /// A save dialog returned this path.
    fn save_to(&mut self, _ctx: &mut Ctx, _path: &str) {}
    /// True when an open dialog was started by this view, so the chosen path is its own.
    fn wants_path(&self) -> bool {
        false
    }
    /// The user cancelled the open/save dialog started by this view.
    fn cancel_path(&mut self) {}
    /// True when this view accepts a file dropped onto the window (e.g. a dataset, image, audio or DNA file).
    fn accepts_drop(&self, _path: &str) -> bool {
        false
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, _path: &str) {}
    /// Does this view make sense for a model of this kind? (The sidebar hides the others.)
    fn applies(&self, kind: crate::ModelKind) -> bool {
        use crate::ModelKind::*;
        // By default a view is for text generation models; the model pages are for all.
        matches!(kind, TextGeneration | Unknown) || matches!(self.group(), "Model" | "Compare" | "App" | "Test")
    }
    /// Whether this view works meaningfully without a model open (shown directly at launch;
    /// model-only views instead open a dedicated screen prompting the user to open a model).
    fn works_without_model(&self) -> bool {
        false
    }
    /// Whether this view actively syncs shared workspace coordinates (`layer`, `head`, `token`,
    /// `prompt`, or `tensor` via `ctx.ws`) so the Split-Pane `"Synced"` badge is truthful.
    fn syncs_workspace(&self) -> bool {
        false
    }
    /// What this view is showing, in words and numbers, for the assistant.
    fn context(&self, _ctx: &Ctx) -> String {
        String::new()
    }
    /// What the view shows, as data (API results carry it as `data`): numbers, lists, the
    /// selection. Null when the view has nothing structured to add to its context.
    fn data(&self, _ctx: &Ctx) -> modeldive_core::Json {
        modeldive_core::Json::Null
    }
    /// Do something the assistant asked for ("run" with a prompt…). Returns what happened.
    fn act(&mut self, _ctx: &mut Ctx, _action: &str, _args: &modeldive_core::Json) -> Option<String> {
        None
    }
    /// The actions `act` understands, typed: the command palette lists them, and the catalog
    /// makes each one an API capability, an MCP tool and an assistant tool
    /// (`view.<view>.<action>`). Every action `act` handles must be listed here.
    fn actions(&self) -> Vec<ActionSpec> {
        Vec::new()
    }
    /// What the view shows in 3-D, as a shared scene (the headset, `xr`): None for views without
    /// a 3-D stage of their own (the headset then shows the model's layers).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        None
    }
    /// The picture this view made (a generated image), as PNG, for API results.
    fn output_png(&self) -> Option<Vec<u8>> {
        None
    }
    /// Where the view sits in the sidebar (from its group unless it says otherwise).
    fn section(&self) -> Section {
        match self.group() {
            "Model" => Section::Inspect,
            "Run" => Section::Run,
            "Look inside" => Section::Understand,
            "Compare" | "Test" => Section::Evaluate,
            "Data" => Section::Data,
            "Learn" => Section::Learn,
            _ => Section::App,
        }
    }
    /// What this view has chosen, to carry to another view or keep in the history. By default the
    /// shared workspace selection, which views that use it keep up to date.
    fn selection(&self, ctx: &Ctx) -> Target {
        ctx.ws.target(self.name())
    }
    /// Arrived here from another view (or back/forward). The workspace already holds the target's
    /// selection; a view reacts to what is not in it (a term to show, a prompt to run now).
    fn apply(&mut self, _ctx: &mut Ctx, _target: &Target) {}
    /// Number of view-local undoable edits currently held by this view.
    fn undo_depth(&self) -> usize {
        0
    }
    /// Number of view-local redoable edits currently held by this view.
    fn redo_depth(&self) -> usize {
        0
    }
    /// Human-readable label for the next view-local undo step, if any.
    fn undo_label(&self) -> Option<String> {
        None
    }
    /// Human-readable label for the next view-local redo step, if any.
    fn redo_label(&self) -> Option<String> {
        None
    }
    /// Undo the last view-local edit; returns a short status message on success.
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        None
    }
    /// Redo the last undone view-local edit; returns a short status message on success.
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        None
    }
}

/// Cached lightweight metadata for every registered view (computed once via `OnceLock`, never
/// instantiating all 96 views per frame).
pub struct ViewMeta {
    pub name: &'static str,
    pub slug: String,
    pub hint: &'static str,
    pub group: &'static str,
    pub works_without_model: bool,
    pub actions: Vec<(&'static str, &'static str)>,
}

/// Static cached view metadata for lookup by name/slug/action without calling `all()`.
pub fn meta() -> &'static [ViewMeta] {
    static META: std::sync::OnceLock<Vec<ViewMeta>> = std::sync::OnceLock::new();
    META.get_or_init(|| {
        all()
            .into_iter()
            .map(|v| {
                let name = v.name();
                let slug = crate::catalog::slug(name);
                let hint = v.hint();
                let group = v.group();
                let works_without_model = v.works_without_model();
                let actions = v.actions().into_iter().map(|a| (a.name, a.label)).collect();
                ViewMeta { name, slug, hint, group, works_without_model, actions }
            })
            .collect()
    })
}

pub fn all() -> Vec<Box<dyn View>> {
    vec![
        Box::new(model::Overview::default()),
        Box::new(model::Tensors::default()),
        Box::new(model::Architecture::default()),
        Box::new(archmap::ArchMap::default()),
        Box::new(f3d_mri::Mri::default()),
        Box::new(math::MathView::default()),
        Box::new(model::Health::default()),
        Box::new(trust::Trust::default()),
        Box::new(creative3::ModelCard::default()),
        Box::new(deploy::Deploy::default()),
        Box::new(experts::Experts::default()),
        Box::new(space::Embeddings::default()),
        Box::new(tokenizer::Tokenizer::default()),
        Box::new(space3d_embed::EmbedSpace::new_default()),
        Box::new(space3d_tok::TokSpace::default()),
        Box::new(course::Course::default()),
        Box::new(codelab::CodeLab::default()),
        Box::new(tutorial::Tutorial::default()),
        Box::new(creative4::Explain::default()),
        Box::new(guided::Guided::default()),
        Box::new(live::LiveView::default()),
        Box::new(encode::Encode::default()),
        Box::new(media::Translate::default()),
        Box::new(media::Listen::default()),
        Box::new(speak::Speak::default()),
        Box::new(forecast::ForecastView::default()),
        Box::new(graph::GraphView::default()),
        Box::new(recommend::Recommend::default()),
        Box::new(media::See::default()),
        Box::new(generate::Generate::default()),
        Box::new(live_net::LiveNet::default()),
        Box::new(run::Chat::default()),
        Box::new(perplexity::Perplexity::default()),
        Box::new(calibration::Calibration::default()),
        Box::new(eval::Eval::default()),
        Box::new(failures::Failures::default()),
        Box::new(profiler::Profiler::default()),
        Box::new(serve::Serve::default()),
        Box::new(creative5::Watch::default()),
        #[cfg(feature = "xr")]
        Box::new(headset::Headset::default()),
        Box::new(models::Models::default()),
        Box::new(hardware::Hardware::default()),
        Box::new(interp_tokens::InspectTokens::default()),
        Box::new(inside::Lens::default()),
        Box::new(world3d::World::default()),
        Box::new(f3d_thought::Thought::default()),
        Box::new(f3d_bio::BioView::default()),
        Box::new(f3d_concept::Concept::default()),
        Box::new(inside::Attention::default()),
        Box::new(state::StateView::default()),
        Box::new(attribution::Attribution::default()),
        Box::new(relies::Relies::default()),
        Box::new(heads::Heads::default()),
        Box::new(routing::Routing::default()),
        Box::new(inside::Patching::default()),
        Box::new(steering::Steering::default()),
        Box::new(interp_circuits::Circuits::default()),
        Box::new(interp_features::Features::default()),
        Box::new(compare::Compare::default()),
        Box::new(compare::Code::default()),
        Box::new(arena::Arena::default()),
        Box::new(creative5::WhatIf::default()),
        Box::new(creative::Fingerprint::default()),
        Box::new(creative::CostMeter::default()),
        Box::new(creative2::Sound::default()),
        Box::new(probes::Probes::default()),
        Box::new(creative3::Memorisation::default()),
        Box::new(paper::PaperMode::default()),
        Box::new(creative5::RedTeam::default()),
        Box::new(creative2::TimeMachine::default()),
        Box::new(f3d_land::Landscape::default()),
        Box::new(pro4::TrainingRuns::default()),
        Box::new(creative2::Franken::default()),
        Box::new(mindbreaker::Mindbreaker::default()),
        Box::new(creative6::Surgery::default()),
        Box::new(bench::Benchmark::default()),
        Box::new(agentlab::AgentLab::default()),
        Box::new(data::Datasets::default()),
        Box::new(data3d::Data3d::default()),
        Box::new(datatk::DataPrep::default()),
        #[cfg(feature = "bio")]
        Box::new(bio::Bio::default()),
        Box::new(data_link::DataLink::default()),
        Box::new(convert::Convert::default()),
        Box::new(edit::Edit::default()),
        Box::new(design::DesignView::default()),
        Box::new(canvas::Canvas::default()),
        Box::new(train::Train::default()),
        Box::new(upstream::Upstream::default()),
        Box::new(recordings::Recordings::default()),
        Box::new(pro4::ScriptConsole::default()),
        Box::new(pro4::Plugins::default()),
        Box::new(notes::Notes::default()),
        #[cfg(feature = "algorithms")]
        Box::new(algorithms::Algorithms::default()),
        Box::new(creative::Zoo::default()),
        Box::new(app::Settings::default()),
        Box::new(app::About::default()),
    ]
}

