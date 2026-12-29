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
pub mod bench_net;
pub mod bench_read;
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
pub mod dims;
pub mod foundations;
pub mod glossary;
pub mod glossary_forms;
pub mod icon;
pub mod journal;
pub mod lang;
pub mod mnist16;
pub mod jobs;
pub mod mcp;
pub mod minipy;
pub mod net;
pub mod notes;
pub mod practice_data;
pub mod ready;
pub mod remote;
pub mod examples;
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
mod app;
mod opened;
pub mod xr;

pub use opened::*;

use crate::lang::{tr, trf};
use std::path::PathBuf;
use std::sync::Arc;

use modeldive_core::Json;
use modeldive_ui::{Font, Ui};

use jobs::Job;


pub struct Studio {
    pub ctx: Ctx,
    /// Each page flat or in space (the top bar's switch).
    pub(crate) dims: dims::Dims,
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
    /// What to do on a page, acted out the first time it is opened.
    pub guide: shell::guide::Guide,
    /// The lesson behind what a view shows, over that view.
    pub idea: views::course::Sheet,
    /// Personalised 3-step onboarding pipeline (tunes layout, guides & starter workspace).
    pub onboarding: shell::onboarding::Onboarding,
    /// Queued first-run onboarding that opens automatically as soon as the launch intro finishes.
    pending_first_run_onboarding: bool,
    /// Queued first-run tour that opens automatically as soon as the launch intro finishes.
    pending_first_run_tour: bool,
    /// Branded animated launch intro (SVG-drawn ModelDive logo + "an [Afify] application" footer).
    pub intro: shell::intro::Intro,
    /// The introduction film, and whether it comes after the logo of this launch.
    pub film: shell::film::Film,
    pending_film: bool,
    /// A model being opened by "Use now".
    using: Option<Using>,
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
    /// The user opened the assistant in this session. Until then it only shows where the window
    /// has room for it beside the views (`assistant_shows`), never over them.
    pub(crate) assistant_called: bool,
    /// It is open in the settings but had no room in the last frame.
    pub(crate) assistant_waits: bool,
    /// Headset mode while it runs.
    pub xr: Option<xr::Xr>,
}

/// "Use now": the repository, whether Hugging Face runs it, and whether to stay on this page.
struct Using {
    repo: String,
    hosted: bool,
    stay: bool,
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
        // MODELDIVE_ASSISTANT=1 opens the panel, =0 keeps it closed (pictures, tests).
        let asked_open = std::env::var("MODELDIVE_ASSISTANT").ok();
        if let Some(v) = &asked_open {
            settings.assistant_open = v != "0";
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
        let studio = Studio {
            dims: dims::Dims::default(), ctx, section: 0, views: views::all(), api: Some(catalog::owner::Owner::new()), headless: false, in_snapshot: false, snapshot_dark: None, forced_dark: None, server: None, server_error: None, api_token: None, view_origin: Default::default(), sidebar_scroll: modeldive_ui::id("sidebar"), assistant: assistant::Assistant::default(), saved, settings_dirty_at: None, saved_ws: workspace::Workspace::default(), ws_dirty_at: None, history, undo: undo_mgr, history_dirty_at: None, text_field_focused: false, suppress_undo_capture: false, sidebar_state, palette: Default::default(), jobs_open: false, topbar_overflow: false, results: Default::default(), hub: Default::default(), kaggle: Default::default(), guide: Default::default(), tour: Default::default(), onboarding: Default::default(), pending_first_run_onboarding: false, pending_first_run_tour: false, intro: Default::default(), intro_warm_step: 0, port: Default::default(), welcome_zoo_stream: None, welcome_zoo: Vec::new(), welcome_zoo_started: false, showing_welcome, split_view: None, split_ratio: 0.50, split_dragging: false, split_dd_cache: None, workflow: Default::default(), report_job: None, close_warned_at: None, rec_inline: Default::default(), assistant_called: asked_open.is_some_and(|v| v != "0"), assistant_waits: false, film: Default::default(), pending_film: false, idea: Default::default(), using: None, xr: None };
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
        // MODELDIVE_FILM_AT=seconds: the introduction film, held at one moment.
        if let Some(at) = std::env::var("MODELDIVE_FILM_AT").ok().and_then(|s| s.parse::<f32>().ok()) {
            studio.film.freeze_at(at);
        }
        // MODELDIVE_INTRO=1 (and optional MODELDIVE_INTRO_AT=0.0..1.0): preview the launch intro.
        if std::env::var("MODELDIVE_INTRO").as_deref() == Ok("1") {
            if let Some(at) = std::env::var("MODELDIVE_INTRO_AT").ok().and_then(|s| s.parse::<f32>().ok()) {
                studio.intro.freeze_at(at);
            } else {
                studio.intro.play();
            }
        }
        // MODELDIVE_GUIDE=1 (and optional MODELDIVE_GUIDE_STEP=0..3, MODELDIVE_GUIDE_AT=seconds): hold a page's guide in a picture.
        if std::env::var("MODELDIVE_GUIDE").as_deref() == Ok("1") {
            let step = std::env::var("MODELDIVE_GUIDE_STEP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            let at = std::env::var("MODELDIVE_GUIDE_AT").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
            studio.guide.offscreen = true;
            studio.guide.freeze = Some((step, at));
        }
        // MODELDIVE_TOUR=1 (and optional MODELDIVE_TOUR_STEP=0..6): open the interactive app tour.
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

    /// Switch the entire app between Simple (calm, default) and Advanced (all 96 pro views & controls).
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
                    // The film stands between the logo and the setup, once.
                    if !self.ctx.settings.film_seen && std::env::var("MODELDIVE_FILM").as_deref() != Ok("0") {
                        self.pending_film = true;
                        self.film.prepare();
                    }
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
            #[cfg(all(unix, not(target_os = "macos")))]
            std::thread::spawn(updater::linux::give_way_to_newer_package);
            if self.ctx.settings.auto_update_check {
                if self.ctx.update.info.is_none() {
                    if let Some(cached) = updater::load_cached_update() {
                        self.ctx.update.status = Some(trf("ModelDive {} is available!", &[&cached.version]));
                        self.ctx.update.info = Some(cached);
                    }
                }
                if self.ctx.update.check.is_none() && updater::should_auto_check() {
                    self.ctx.update.background_check = true;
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
        // Pages made of words say nothing about a model that reads something else.
        let words = self.ctx.model.as_ref().is_none_or(|m| matches!(m.kind, ModelKind::TextGeneration | ModelKind::Unknown));
        let preferred = match cur {
            "3-D world" | "Live" | "What it relies on" if !words => "Architecture",
            _ if !words && self.ctx.model.is_some() && !matches!(cur, "Convert" | "Train" | "Bioinformatics") => "What it relies on",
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

    /// "Use now" and "Run on Hugging Face": open a model and start it with an example.
    pub(crate) fn use_model(&mut self, repo: &str, hosted: bool) {
        self.hub.open = false;
        self.kaggle.open = false;
        self.using = Some(Using { repo: repo.to_string(), hosted, stay: false });
        self.ctx.opening = Some(open(PathBuf::from(format!("hf://{repo}"))));
    }

    /// Open and start a model for the page that is showing.
    pub(crate) fn use_model_here(&mut self, repo: &str) {
        self.use_model(repo, false);
        if let Some(u) = self.using.as_mut() {
            u.stay = true;
        }
    }

    /// The model asked for by `use_model` is open: choose how it runs and go to its page.
    fn start_using(&mut self) {
        let Some(Using { repo, hosted, stay }) = self.using.take() else { return };
        let Some(m) = self.ctx.model.as_ref() else { return };
        // Something else was opened meanwhile.
        if m.remote.as_ref().is_some_and(|r| !r.repo.eq_ignore_ascii_case(&repo)) {
            return;
        }
        let (kind, need, kept_away) = (m.kind, m.remote.as_ref().map_or(0, |r| r.total), m.remote.is_some());
        let purpose = ready::entries().find(|(_, e)| e.repo.eq_ignore_ascii_case(&repo)).map(|(p, _)| p);
        let mut target = ready::landing(kind, purpose, &repo);
        if hosted && kept_away {
            components::remote::choose(&mut self.ctx, remote::RunMode::Hosted);
            target.action = None;
            if kind == ModelKind::Unknown {
                target.view = "Chat".into();
            }
        } else if kept_away {
            // Not enough memory: the page shows the choice, with the numbers.
            if modeldive_ui::sys::memory_available().is_some_and(|free| need > free) {
                target.action = None;
            } else {
                components::remote::choose(&mut self.ctx, remote::RunMode::Stream);
            }
        }
        if !stay {
            self.go(target);
        }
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
    pub fn go(&mut self, mut target: workspace::Target) {
        // A plain network has its own live view; whoever says "Live" means that one.
        if target.view == "Live" && self.ctx.model.as_ref().is_some_and(|m| matches!(m.kind, ModelKind::Network(_))) {
            target.view = "Live network".into();
        }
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
        self.views.iter().map(|v| catalog::ViewInfo { name: v.name(), hint: v.hint(), kinds: catalog::view_kinds(v.as_ref()), without_model: v.works_without_model(), actions: v.actions() }).collect()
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
        self.ctx.hints_here.clear();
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
            // A question from outside loads the open model, as opening a view that needs it does.
            let asked = s.loader.load(std::sync::atomic::Ordering::SeqCst) == server::LOAD_ASKED;
            let can = self.ctx.model.as_mut().filter(|m| m.kind == ModelKind::TextGeneration && !m.vlm_model).is_some_and(|m| {
                if asked {
                    m.engine();
                }
                m.engine.as_mut().and_then(|j| j.done()).is_none_or(|r| r.is_ok())
            });
            let next = if !can { server::LOAD_NONE } else if asked { server::LOAD_ASKED } else { server::LOAD_CAN };
            let _ = s.loader.compare_exchange(if asked { server::LOAD_ASKED } else { server::LOAD_CAN }, next, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
            if next == server::LOAD_CAN {
                let _ = s.loader.compare_exchange(server::LOAD_NONE, next, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
            }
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
            // The time of the last check is on disk; looking there every few minutes is enough.
            let look = self.ctx.update.last_due_look.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(600));
            if look {
                self.ctx.update.last_due_look = Some(std::time::Instant::now());
            }
            if look && updater::should_auto_check() {
                self.ctx.update.background_check = true;
                self.ctx.update.check = Some(Job::spawn(|_| updater::check_latest_conditional()));
            }
        }
        if let Some(rel) = self.ctx.update.request_download.take() {
            self.ctx.update.download = Some(
                Job::spawn(move |p| {
                    let path = updater::download_and_verify(&rel, p)?;
                    p.set(
                        0.95,
                        if path.extension().is_some_and(|e| e == "deb") { tr("Installing update… your system may ask for your password.") } else { tr("Installing update…") },
                    );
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
                        (self.ctx.views_here, self.ctx.hints_here) = self.views.iter().filter(|v| shell::sidebar::listed(v.as_ref(), kind, fam)).map(|v| (v.name(), v.hint())).unzip();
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
                        self.start_using();
                    }
                    Some(Err(e)) => {
                        self.using = None;
                        self.ctx.notify(modeldive_ui::NoticeKind::Error, e);
                    }
                    None => self.using = None,
                }
            }
        }
        for (repo, failed) in self.hub.ready.finished() {
            match failed {
                None => self.ctx.notify(modeldive_ui::NoticeKind::Success, lang::trf("{} is on this computer now", &[&repo])),
                Some(e) => self.ctx.notify(modeldive_ui::NoticeKind::Warning, e),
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

