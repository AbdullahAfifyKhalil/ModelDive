//! The navigation sidebar: grouped views across 10 sections (`Inspect`, `Run`, `Interpret`,
//! `Evaluate`, `Data & Bio`, `Convert`, `Build`, `Train`, `Learn`, `Workspace`), with `Settings`
//! and `About` pinned in the footer and either `Home` or the active model chip pinned at the top.
//! Before a model is open, standalone views appear first and model-only views sit under a
//! collapsible "Model tools" disclosure. Sections fold individually or all at once; the filter
//! box fuzzy-matches canonical, display, and translated names; ↑ ↓ + Return navigate; ⌘1…9 open
//! the first nine visible views.

use crate::lang::{mark, tr, tr_s, trf};

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Key, Ui};

use crate::settings::{UserGoal, WorkspaceModule};
use crate::views::Section;
use crate::workspace::Target;
use crate::Studio;

/// Views pinned in the sidebar footer rather than inside the scrollable sections list.
pub const FOOTER_VIEWS: [&str; 2] = ["Settings", "About"];

/// Whether `name` is pinned in the sidebar footer.
pub fn is_footer_view(name: &str) -> bool {
    FOOTER_VIEWS.contains(&name)
}

/// Polished, non-redundant display label shown in the Sidebar and Command Palette while keeping
/// every canonical `View::name()` unchanged for CLI, API capabilities, MCP tools, and tests.
pub fn display_name(canonical: &str) -> &str {
    match canonical {
        "Architecture map" => mark("Architecture Map"),
        "Model card" => mark("Model Card"),
        "Math" => mark("Math & Equations"),
        "Health" => mark("Weight Health"),
        "Trust" => mark("Trust & Safety"),
        "Deploy" => mark("Deploy & Export"),
        "Experts" => mark("MoE Experts"),
        "Live" => mark("Live Galaxy"),
        "Text to text" => mark("Text-to-Text"),
        "Listen" => mark("Listen (Speech)"),
        "Speak" => mark("Speak (TTS)"),
        "See" => mark("Vision (See)"),
        "Graph" => mark("Graph (GNN)"),
        "Live network" => mark("Live Network"),
        "Serve" => mark("API & MCP Server"),
        "Headset" => mark("VR / WebXR Headset"),
        "Models" => mark("Loaded Models"),
        "Hardware" => mark("System & Hardware"),
        "3-D world" => mark("3-D World"),
        "Logit lens" => mark("Logit Lens"),
        "Inspect tokens" => mark("Token Inspector"),
        "Heads" => mark("Attention Heads"),
        "Routing" => mark("MoE Routing"),
        "Patching" => mark("Activation Patching"),
        "Steering" => mark("Steering Vectors"),
        "Features" => mark("SAE Features"),
        "State" => mark("Recurrent State"),
        "Thought timeline" => mark("Thought Timeline"),
        "Neuron biographies" => mark("Neuron Biographies"),
        "Concept search" => mark("Concept Search"),
        "Embedding space" => mark("Embedding Space"),
        "Tokenization space" => mark("Tokenization Space"),
        "What-if lab" => mark("What-If Lab"),
        "Sound of the model" => mark("Model Sonification"),
        "Probes" => mark("Linear Probes"),
        "Eval" => mark("Eval Suites"),
        "Failures" => mark("Failure Analysis"),
        "How it learns" => mark("Training Code"),
        "Cost & carbon" => mark("Cost & Carbon"),
        "Memorisation & privacy" => mark("Privacy & Memorisation"),
        "Paper mode" => mark("Paper Figures"),
        "Red-team bench" => mark("Red-Team Bench"),
        "Agent lab" => mark("Agent Lab"),
        "Data prep" => mark("Data Prep"),
        "Dataset link" => mark("Dataset Link"),
        "Convert" => mark("Quantise & Convert"),
        "Edit" => mark("Weight Editor"),
        "Model surgery" => mark("Model Surgery"),
        "Design" => mark("Architecture Designer"),
        "Canvas" => mark("Node Pipeline"),
        "Franken-model" => mark("Franken-Model"),
        "Train" => mark("Fine-Tune & Train"),
        "Training runs" => mark("Training Runs"),
        "Loss landscape" => mark("Loss Landscape"),
        "Time machine" => mark("Checkpoint Timeline"),
        "Tutorial" => mark("Interactive Tutorial"),
        "Explain this screen" => mark("Explain Screen"),
        "Guided investigations" => mark("Guided Labs"),
        "Model zoo" => mark("Model Zoo"),
        "Watch mode" => mark("Watch Mode"),
        "Script console" => mark("Script Console"),
        "Upstream" => mark("Upstream Releases"),
        other => other,
    }
}

/// The page that carries a small "New" in the list.
const NEWEST: &str = "Mindbreaker";

/// Workspace focus preset shown at the top of the sidebar so users can narrow 96 views to a calm
/// task-focused workspace or return to All views in one click.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum FocusMode {
    Simple,
    Interp,
    Bio,
    #[default]
    All,
}

impl FocusMode {
    const ADVANCED_TABS: [FocusMode; 3] = [FocusMode::All, FocusMode::Interp, FocusMode::Bio];
    fn label(self) -> &'static str {
        match self {
            FocusMode::Simple => mark("Simple"),
            FocusMode::Interp => mark("Inside"),
            FocusMode::Bio => mark("Bio"),
            FocusMode::All => mark("All"),
        }
    }
    fn hint(self) -> &'static str {
        match self {
            FocusMode::Simple => mark("Calm starter workspace with the essential everyday tools"),
            FocusMode::Interp => mark("Look inside the model: logit lens, attention, circuits, patching, steering, and features"),
            FocusMode::Bio => mark("Bioinformatics, 3-D proteins, datasets, and interactive algorithms"),
            FocusMode::All => mark("Show all 96 pro views in the sidebar"),
        }
    }
    fn matches(self, name: &str, model_kind: Option<crate::ModelKind>, goal: UserGoal, modules_mask: u8) -> bool {
        use crate::ModelKind;
        match self {
            FocusMode::All => true,
            FocusMode::Simple => {
                let has = |m: WorkspaceModule| (modules_mask & m.bit()) != 0;
                let customised = modules_mask != 0b0001_1111;
                // What a model is, and what can be done to it, whenever one is open.
                if model_kind.is_some() && matches!(name, "Overview" | NEWEST) {
                    return true;
                }
                // Core Simple views, strictly filtered by the user's active workspace modules.
                let in_core = (has(WorkspaceModule::Learn)
                    && matches!(name, "Start here" | "Code lab" | "Tutorial" | "Explain this screen" | "Algorithms" | "Model zoo"))
                    || (has(WorkspaceModule::Run) && matches!(name, "Hardware" | "Chat" | "Live" | "Headset" | "Serve"))
                    || (has(WorkspaceModule::Inspect)
                        && matches!(
                            name,
                            "Overview" | "Architecture map" | "Math" | "Tokenizer" | "Attention" | "Logit lens" | "3-D world"
                        ))
                    || (has(WorkspaceModule::Build) && matches!(name, NEWEST | "Convert" | "Design" | "Train"))
                    || (has(WorkspaceModule::Bio) && matches!(name, "Datasets" | "Bioinformatics"));
                if in_core {
                    return true;
                }
                // Secondary toolkit views: included for the user's primary goal, or whenever the user
                // narrowed their workspace to focused modules so each chosen module feels complete.
                let extra_match = (has(WorkspaceModule::Learn)
                    && (customised || goal == UserGoal::LearnAi)
                    && matches!(name, "Guided investigations"))
                    || (has(WorkspaceModule::Run)
                        && (customised || goal == UserGoal::RunChat || goal == UserGoal::BuildTrain)
                        && matches!(name, "Benchmark" | "Models" | "Serve"))
                    || (has(WorkspaceModule::Inspect)
                        && (customised || goal == UserGoal::LearnAi)
                        && matches!(name, "Embeddings"))
                    || (has(WorkspaceModule::Inspect)
                        && (customised || goal == UserGoal::InspectDebug)
                        && matches!(name, "Attribution" | "What it relies on" | "Heads" | "Model MRI" | "Health"))
                    || (has(WorkspaceModule::Build)
                        && (customised || goal == UserGoal::BuildTrain)
                        && matches!(name, "Data prep" | "Canvas" | "Training runs"))
                    || (has(WorkspaceModule::Bio)
                        && (customised || goal == UserGoal::BioScience)
                        && matches!(name, "Datasets 3-D" | "Data prep" | "Recordings"));
                if extra_match {
                    return true;
                }
                match model_kind {
                    Some(ModelKind::Translation) => matches!(name, "Text to text"),
                    Some(ModelKind::SpeechToText) => matches!(name, "Listen"),
                    Some(ModelKind::TextToSpeech) => matches!(name, "Speak"),
                    Some(ModelKind::VisionEncoder) => matches!(name, "See" | "Chat" | "Live"),
                    Some(ModelKind::Encoder) => matches!(name, "Encode" | "Embeddings" | "Embedding space"),
                    Some(ModelKind::ImageGeneration) | Some(ModelKind::Generative) => matches!(name, "Generate"),
                    Some(ModelKind::Network(_)) => matches!(name, "Live network"),
                    Some(ModelKind::Policy) => matches!(name, "Live"),
                    Some(ModelKind::Forecaster) => matches!(name, "Forecast"),
                    Some(ModelKind::Gnn) => matches!(name, "Graph"),
                    Some(ModelKind::Recommender) => matches!(name, "Recommend"),
                    _ => false,
                }
            }
            FocusMode::Interp => matches!(
                name,
                "Overview"
                    | "3-D world"
                    | "Live"
                    | "Logit lens"
                    | "Attention"
                    | "Attribution"
                    | "What it relies on"
                    | "Heads"
                    | "Patching"
                    | "Steering"
                    | "Circuits"
                    | "Features"
                    | "Neuron biographies"
                    | "Thought timeline"
                    | "Concept search"
                    | "Embedding space"
                    | "Tokenization space"
                    | "Math"
                    | "Model MRI"
                    | "Architecture map"
                    | "What-if lab"
                    | "Mindbreaker"
                    | "Probes"
                    | "State"
                    | "Routing"
            ),
            FocusMode::Bio => matches!(
                name,
                "Bioinformatics"
                    | "Datasets"
                    | "Datasets 3-D"
                    | "Data prep"
                    | "Algorithms"
                    | "Math"
                    | "3-D world"
                    | "Paper mode"
                    | "Recordings"
                    | "Architecture map"
            ),
        }
    }
}

pub struct SidebarState {
    pub filter: String,
    pub focus: FocusMode,
    pub folded: Vec<Section>,
    /// Independent folded state for sections under the "Model tools" disclosure when no model is open.
    pub model_folded: Vec<Section>,
    /// The row picked with the arrow keys (an index into the listed views).
    pub cursor: Option<usize>,
    /// When no model is open, whether the collapsed "Model tools" list is expanded.
    pub show_model_tools: bool,
    /// True once Advanced mode has seeded its calm default fold (only Run & Interpret open).
    advanced_fold_seeded: bool,
    /// Cached filtered/sorted sidebar rows keyed by `(model, advanced, goal, focus, filter, lang)`.
    row_cache: Option<RowCache>,
}

impl Default for SidebarState {
    fn default() -> Self {
        Self {
            filter: String::new(),
            focus: FocusMode::default(),
            folded: Vec::new(),
            // Keep flagship Run & Interpret open under "Model tools"; fold secondary categories
            // by default so the sidebar stays calm and scannable instead of a 60-item wall.
            model_folded: vec![
                Section::Inspect,
                Section::Evaluate,
                Section::Data,
                Section::Convert,
                Section::Build,
                Section::Train,
                Section::Learn,
                Section::App,
            ],
            cursor: None,
            show_model_tools: false,
            advanced_fold_seeded: false,
            row_cache: None,
        }
    }
}

struct RowCache {
    model: Option<(crate::ModelKind, &'static str)>,
    advanced: bool,
    goal: UserGoal,
    modules_mask: u8,
    focus: FocusMode,
    filter: String,
    lang: &'static str,
    ready: Vec<Row>,
    model_only: Vec<Row>,
    visible_sections: Vec<Section>,
}

impl SidebarState {
    /// Ensure `section` is expanded (called when navigating to a view via palette, tour, or link).
    pub fn unfold(&mut self, section: Section) {
        self.folded.retain(|&s| s != section);
        self.model_folded.retain(|&s| s != section);
    }
}

/// A view as the sidebar lists it.
#[derive(Clone, Copy)]
struct Row {
    index: usize,
    name: &'static str,
    label: &'static str,
    hint: &'static str,
    section: Section,
    needs_model: bool,
}

/// Does `query` match `text` loosely (every query letter, in order)? Lower is a better match.
pub fn fuzzy(query: &str, text: &str) -> Option<usize> {
    let q: Vec<char> = query.to_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
    if q.is_empty() {
        return Some(0);
    }
    let low = text.to_lowercase();
    if let Some(at) = low.find(&query.to_lowercase()) {
        return Some(at);
    }
    let mut gaps = 0;
    let mut qi = 0;
    let mut last = None;
    for (i, c) in low.chars().enumerate() {
        if qi < q.len() && c == q[qi] {
            if let Some(l) = last {
                gaps += i - l - 1;
            }
            last = Some(i);
            qi += 1;
        }
    }
    (qi == q.len()).then_some(100 + gaps)
}

/// Draw a crisp 7×7 vector chevron pointing down (expanded) or right/left (collapsed).
fn draw_chevron(ui: &mut Ui, cx: f32, cy: f32, expanded: bool, col: modeldive_ui::canvas::Color) {
    let d = 3.0f32;
    if expanded {
        ui.canvas.line(cx - d, cy - 1.5, cx, cy + 2.0, 1.35, col);
        ui.canvas.line(cx, cy + 2.0, cx + d, cy - 1.5, 1.35, col);
    } else if ui.state.rtl {
        ui.canvas.line(cx + 1.5, cy - d, cx - 2.0, cy, 1.35, col);
        ui.canvas.line(cx - 2.0, cy, cx + 1.5, cy + d, 1.35, col);
    } else {
        ui.canvas.line(cx - 1.5, cy - d, cx + 2.0, cy, 1.35, col);
        ui.canvas.line(cx + 2.0, cy, cx - 1.5, cy + d, 1.35, col);
    }
}

/// Draw a subtle 3px vertical accent indicator pill along the leading edge of an active row.
fn draw_active_bar(ui: &mut Ui, item: Rect, col: modeldive_ui::canvas::Color) {
    let bx = if ui.state.rtl { item.right() - 4.5 } else { item.x + 1.5 };
    let bh = (item.h - 12.0).max(12.0);
    ui.canvas.fill_round_rect(Rect::new(bx, item.y + (item.h - bh) * 0.5, 3.0, bh), 1.5, col);
}

/// Whether the sidebar lists a view for a model. A kind ModelDive runs keeps each view's own
/// rule. Otherwise the registry decides: the model pages, the views every model has, and the
/// views its family lists (inspect-only families get no run views, so nothing fails to start).
pub(crate) fn listed(v: &dyn crate::views::View, kind: crate::ModelKind, family: &modeldive_engine::family::Family) -> bool {
    use crate::ModelKind;
    // Runnable families (and models the registry cannot place) keep the kind's rule.
    // A runnable vision-language model: Chat takes pictures, See has Look.
    if kind == ModelKind::VisionEncoder && family.id == "vlm" && matches!(v.name(), "Chat" | "Attention" | "Logit lens" | "Attribution") {
        return true;
    }
    // Live has picture styles for two-tower image–text models and vision-language models.
    if kind == ModelKind::VisionEncoder && v.name() == "Live" {
        return family.id == "clip" || family.id == "vlm";
    }
    // The State view is for recurrent language models; attention views are not for them.
    let recurrent = modeldive_engine::family::recurrent(family.id);
    if v.name() == "State" {
        return recurrent && family.runnable();
    }
    if recurrent && family.runnable() && matches!(v.name(), "Attention" | "Heads" | "Routing" | "Experts") {
        return false;
    }
    if (family.id == "unknown" || family.runnable()) && kind != ModelKind::Unknown {
        return v.applies(kind);
    }
    let everywhere = v.applies(ModelKind::SpeechToText) && v.applies(ModelKind::Translation);
    everywhere || matches!(v.group(), "Model" | "Compare" | "App" | "Test") || family.views.contains(&v.name())
}

impl Studio {
    /// Refresh the cached scrollable sidebar rows only when model, layout mode, goal, focus, filter, or language changes.
    fn refresh_sidebar_rows(&mut self) {
        let model_key = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family.id));
        let filter = self.sidebar_state.filter.trim();
        let advanced = self.ctx.settings.is_advanced();
        // In Advanced mode, collapse secondary sections by default so only the 2 flagship
        // categories (`Run` and `Interpret`) start open instead of an 80-view wall.
        if advanced && !self.sidebar_state.advanced_fold_seeded {
            self.sidebar_state.advanced_fold_seeded = true;
            if self.sidebar_state.folded.is_empty() {
                self.sidebar_state.folded = vec![
                    Section::Inspect,
                    Section::Evaluate,
                    Section::Data,
                    Section::Convert,
                    Section::Build,
                    Section::Train,
                    Section::Learn,
                    Section::App,
                ];
            }
        }
        let goal = self.ctx.settings.goal;
        let modules_mask = self.ctx.settings.modules_mask();
        let focus = if advanced {
            if self.sidebar_state.focus == FocusMode::Simple { FocusMode::All } else { self.sidebar_state.focus }
        } else {
            FocusMode::Simple
        };
        let lang_code = crate::lang::code();
        if let Some(c) = &self.sidebar_state.row_cache {
            if c.model == model_key && c.advanced == advanced && c.goal == goal && c.modules_mask == modules_mask && c.focus == focus && c.lang == lang_code && c.filter == filter {
                return;
            }
        }
        let model = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family));
        let model_kind = model.map(|(k, _)| k);
        let matches_filter = |name: &'static str, label: &'static str, sec: Section| {
            if !filter.is_empty() {
                fuzzy(filter, tr_s(label)).is_some()
                    || fuzzy(filter, label).is_some()
                    || fuzzy(filter, tr_s(name)).is_some()
                    || fuzzy(filter, name).is_some()
                    || fuzzy(filter, tr_s(sec.title())).is_some()
            } else {
                focus.matches(name, model_kind, goal, modules_mask)
            }
        };
        let (ready, model_only) = if let Some((k, f)) = model {
            let mut rows: Vec<Row> = self
                .views
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_footer_view(v.name()) && listed(v.as_ref(), k, f) && matches_filter(v.name(), display_name(v.name()), v.section()))
                .map(|(index, v)| Row { index, name: v.name(), label: display_name(v.name()), hint: v.hint(), section: v.section(), needs_model: false })
                .collect();
            rows.sort_by_key(|r| (r.section, r.index));
            (rows, Vec::new())
        } else {
            let mut ready: Vec<Row> = self
                .views
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_footer_view(v.name()) && v.works_without_model() && matches_filter(v.name(), display_name(v.name()), v.section()))
                .map(|(index, v)| Row { index, name: v.name(), label: display_name(v.name()), hint: v.hint(), section: v.section(), needs_model: false })
                .collect();
            ready.sort_by_key(|r| (r.section, r.index));
            let mut model_only: Vec<Row> = self
                .views
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_footer_view(v.name()) && !v.works_without_model() && matches_filter(v.name(), display_name(v.name()), v.section()))
                .map(|(index, v)| Row { index, name: v.name(), label: display_name(v.name()), hint: v.hint(), section: v.section(), needs_model: true })
                .collect();
            model_only.sort_by_key(|r| (r.section, r.index));
            (ready, model_only)
        };
        let mut visible_sections: Vec<Section> = Vec::new();
        for row in &ready {
            if !visible_sections.contains(&row.section) {
                visible_sections.push(row.section);
            }
        }
        self.sidebar_state.row_cache = Some(RowCache {
            model: model_key,
            advanced,
            goal,
            modules_mask,
            focus,
            filter: filter.to_string(),
            lang: lang_code,
            ready,
            model_only,
            visible_sections,
        });
    }

    pub(crate) fn sidebar(&mut self, ui: &mut Ui, r: Rect, allow_escape: bool) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.chrome);
        let edge = if ui.state.rtl { r.x } else { r.right() - 1.0 };
        ui.canvas.fill_rect(Rect::new(edge, r.y, 1.0, r.h), t.border.with_alpha(0.5));
        let advanced = self.ctx.settings.is_advanced();
        // In Advanced mode, collapse secondary sections by default so only the 2 flagship
        // categories (`Run` and `Interpret`) start open instead of an 80-view wall.
        if advanced && !self.sidebar_state.advanced_fold_seeded {
            self.sidebar_state.advanced_fold_seeded = true;
            if self.sidebar_state.folded.is_empty() {
                self.sidebar_state.folded = vec![
                    Section::Inspect,
                    Section::Evaluate,
                    Section::Data,
                    Section::Convert,
                    Section::Build,
                    Section::Train,
                    Section::Learn,
                    Section::App,
                ];
            }
        }
        let (filter_r, rest_r) = r.take_top(46.0);
        let (focus_r, rest_r) = if advanced {
            let (fr, rr) = rest_r.take_top(30.0);
            (Some(fr), rr)
        } else {
            (None, rest_r)
        };
        let (footer_r, list_r) = rest_r.take_bottom(78.0);
        // Record real landmark rects for the interactive spotlight tour.
        let nav_h = (footer_r.y - r.y).min(360.0).max(filter_r.h);
        SIDEBAR_NAV.with(|c| c.set(Some(Rect::new(r.x + 4.0, r.y + 4.0, (r.w - 8.0).max(20.0), (nav_h - 6.0).max(40.0)))));
        SIDEBAR_SETTINGS.with(|c| c.set(None));
        NEW_PAGE.with(|c| c.set(None));

        // Filter row: text box + inline clear × when searching + collapse/expand all micro button.
        let inner_f = filter_r.pad(10.0, 9.0, 10.0, 9.0);
        let toggle_sz = 28.0;
        let field_w = (inner_f.w - toggle_sz - 6.0).max(80.0);
        let field_r = ui.at(inner_f, 0.0, field_w, inner_f.y, inner_f.h);
        let toggle_r = ui.at(inner_f, field_w + 6.0, toggle_sz, inner_f.y + (inner_f.h - toggle_sz) * 0.5, toggle_sz);
        let fid = id("sidebar-filter");
        let enter = ui.text_field(fid, field_r, &mut self.sidebar_state.filter, &tr("Filter views"));
        let searching = !self.sidebar_state.filter.trim().is_empty();
        if searching {
            let clr = ui.at(field_r, field_r.w - 22.0, 20.0, field_r.y + (field_r.h - 20.0) * 0.5, 20.0);
            if ui.hover(clr) {
                ui.canvas.fill_round_rect(clr, 5.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.label_center(clr, "×", 14.0, Font::Regular, t.muted);
            if ui.clicked(clr) {
                self.sidebar_state.filter.clear();
                self.sidebar_state.cursor = None;
            }
        }

        self.refresh_sidebar_rows();
        let searching = !self.sidebar_state.filter.trim().is_empty();
        // Temporarily take the cached vectors to avoid per-frame clones while borrowing `self` below;
        // restored immediately before `sidebar()` returns.
        let cache = self.sidebar_state.row_cache.take().unwrap();
        let ready_rows = &cache.ready;
        let model_rows = &cache.model_only;
        let visible_sections = &cache.visible_sections;
        let all_folded = !visible_sections.is_empty() && visible_sections.iter().all(|s| self.sidebar_state.folded.contains(s));
        let thov = ui.hover(toggle_r);
        if thov {
            ui.canvas.fill_round_rect(toggle_r, 6.0, t.wash);
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        let tcol = if thov { t.ink } else { t.muted };
        let tcx = toggle_r.x + toggle_r.w * 0.5;
        let tcy = toggle_r.y + toggle_r.h * 0.5;
        // Double-chevron icon (expand/collapse all sections).
        if all_folded {
            ui.canvas.line(tcx - 3.0, tcy - 3.5, tcx, tcy - 0.5, 1.3, tcol);
            ui.canvas.line(tcx, tcy - 0.5, tcx + 3.0, tcy - 3.5, 1.3, tcol);
            ui.canvas.line(tcx - 3.0, tcy + 0.5, tcx, tcy + 3.5, 1.3, tcol);
            ui.canvas.line(tcx, tcy + 3.5, tcx + 3.0, tcy + 0.5, 1.3, tcol);
        } else {
            ui.canvas.line(tcx - 3.0, tcy - 0.5, tcx, tcy - 3.5, 1.3, tcol);
            ui.canvas.line(tcx, tcy - 3.5, tcx + 3.0, tcy - 0.5, 1.3, tcol);
            ui.canvas.line(tcx - 3.0, tcy + 3.5, tcx, tcy + 0.5, 1.3, tcol);
            ui.canvas.line(tcx, tcy + 0.5, tcx + 3.0, tcy + 3.5, 1.3, tcol);
        }
        let fold_tip = if all_folded { tr("Expand all sections") } else { tr("Collapse all sections") };
        ui.tooltip(toggle_r, fold_tip.clone());
        if ui.clicked(toggle_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, toggle_r, &fold_tip, all_folded) {
            if all_folded {
                self.sidebar_state.folded.clear();
                self.sidebar_state.model_folded.clear();
            } else {
                self.sidebar_state.folded = visible_sections.clone();
                self.sidebar_state.model_folded = Section::ALL.to_vec();
            }
        }

        // In Advanced mode, show the sub-focus filter strip (All · Inside · Bio).
        // In Simple mode, the global Topbar Simple|Advanced switcher controls the workspace cleanly.
        if let Some(focus_r) = focus_r {
            let pill_bar = focus_r.pad(10.0, 2.0, 10.0, 3.0);
            ui.canvas.fill_rect(Rect::new(pill_bar.x, pill_bar.bottom() - 1.0, pill_bar.w, 1.0), t.border.with_alpha(0.45));
            let active_mode = if self.sidebar_state.focus == FocusMode::Simple { FocusMode::All } else { self.sidebar_state.focus };
            let labels: [&'static str; 3] = FocusMode::ADVANCED_TABS.map(|m| tr_s(m.label()));
            let weights: [f32; 3] = labels.map(|l| ui.text_width(l, 11.5, Font::Medium) + 12.0);
            let wsum: f32 = weights.iter().sum::<f32>().max(1.0);
            let mut ox = 0.0f32;
            for (i, &mode) in FocusMode::ADVANCED_TABS.iter().enumerate() {
                let sw = if i + 1 == FocusMode::ADVANCED_TABS.len() {
                    (pill_bar.w - ox).max(16.0)
                } else {
                    (pill_bar.w * (weights[i] / wsum)).round()
                };
                let sr = ui.at(pill_bar, ox, sw, pill_bar.y, pill_bar.h);
                ox += sw;
                let active = active_mode == mode;
                let shov = ui.hover(sr);
                if shov && !active {
                    ui.canvas.fill_round_rect(sr.inset(1.0), 5.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                } else if shov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                if active {
                    ui.canvas.fill_round_rect(Rect::new(sr.x + 6.0, pill_bar.bottom() - 2.0, (sr.w - 12.0).max(8.0), 2.0), 1.0, t.series);
                }
                ui.label_center(sr, labels[i], 11.5, if active { Font::Medium } else { Font::Regular }, if active { t.series_strong } else if shov { t.ink } else { t.muted });
                if shov {
                    ui.tooltip(sr, tr(mode.hint()));
                }
                if ui.clicked(sr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, sr, labels[i], active) {
                    self.sidebar_state.focus = mode;
                }
            }
        }

        let show_model_rows = self.ctx.model.is_none() && (searching || self.sidebar_state.show_model_tools);
        // Combined keyboard-navigable list for arrow keys + Return in the filter box.
        let mut nav_names: Vec<&'static str> = ready_rows.iter().map(|r| r.name).collect();
        if show_model_rows {
            nav_names.extend(model_rows.iter().map(|r| r.name));
        }
        if searching {
            let q = self.sidebar_state.filter.trim();
            for &fnm in &FOOTER_VIEWS {
                if fuzzy(q, &tr(fnm)).is_some() || fuzzy(q, fnm).is_some() {
                    nav_names.push(fnm);
                }
            }
        }
        // Keyboard: arrows move through the listed views while the filter has focus; Escape clears it when no modal is open.
        let filtering = ui.state.focus == Some(fid);
        if filtering && allow_escape && ui.input.key(Key::Escape) {
            self.sidebar_state.filter.clear();
            self.sidebar_state.cursor = None;
            ui.state.focus = None;
        } else if filtering && !nav_names.is_empty() {
            let c = self.sidebar_state.cursor.unwrap_or(0).min(nav_names.len() - 1);
            let c = if ui.input.key(Key::Down) { (c + 1).min(nav_names.len() - 1) } else if ui.input.key(Key::Up) { c.saturating_sub(1) } else { c };
            self.sidebar_state.cursor = Some(c);
            if enter {
                let name = nav_names[c];
                self.go(Target { view: name.into(), ..Default::default() });
            }
        } else {
            self.sidebar_state.cursor = None;
        }
        let mut chosen: Option<&'static str> = None;
        let mut home_clicked = false;
        let mut close_model_clicked = false;
        let mut clear_filter_clicked = false;
        let mut fold: Option<(bool, Section)> = None;
        let mut toggle_fav: Option<&'static str> = None;
        let mut toggle_model_tools = false;
        let favorites = self.ctx.settings.favorites.clone();
        let no_model = self.ctx.model.is_none();
        let on_welcome = self.is_welcome();
        let overlay_open = self.hub.open || self.kaggle.open;
        let active_section = if on_welcome || overlay_open { None } else { Some(self.section) };
        let cursor_name = self.sidebar_state.cursor.and_then(|c| nav_names.get(c).copied());
        let folded = self.sidebar_state.folded.clone();
        let model_folded = self.sidebar_state.model_folded.clone();
        // An inspect-only family says so, instead of offering views that cannot run.
        let inspect_note = self.ctx.model.as_ref().filter(|m| !m.family.family.runnable() && m.family.family.id != "unknown").map(|_| tr("Inspect only — runner not built yet"));

        // Pinned top slot: Home when no model is open, or an Active Model chip with quick close when loaded.
        let list_r = if no_model {
            let (home_r, below_r) = list_r.take_top(42.0);
            let hitem = Rect::new(home_r.x + 10.0, home_r.y + 3.0, home_r.w - 20.0, 30.0);
            let hlabel = tr(mark("Home"));
            let hhover = ui.hover(hitem);
            if on_welcome {
                ui.canvas.fill_round_rect(hitem, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                draw_active_bar(ui, hitem, t.series);
            } else if hhover {
                ui.canvas.fill_round_rect(hitem, 6.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let icon_col = if on_welcome { t.series_strong } else if hhover { t.ink } else { t.muted };
            let ir = ui.at(hitem, 11.0, 14.0, hitem.y + (hitem.h - 14.0) / 2.0, 14.0);
            super::icons::draw_for_view(ui, "Home", ir, icon_col);
            ui.label(
                ui.at(hitem, 32.0, hitem.w - 38.0, hitem.y, hitem.h),
                &hlabel,
                13.0,
                if on_welcome { Font::Medium } else { Font::Regular },
                if on_welcome { t.series_strong } else if hhover { t.ink } else { t.ink2 },
            );
            ui.tooltip(hitem, tr("Welcome screen: open a model from disk, Hugging Face or Kaggle"));
            if ui.clicked(hitem) | ui.a11y_control(modeldive_ui::a11y::Role::Button, hitem, &hlabel, on_welcome) {
                home_clicked = true;
            }
            ui.canvas.fill_rect(Rect::new(home_r.x + 10.0, home_r.bottom() - 1.0, home_r.w - 20.0, 1.0), t.border.with_alpha(0.75));
            below_r
        } else {
            let model_name = self.ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
            let (chip_bar, below_r) = list_r.take_top(42.0);
            let chip = Rect::new(chip_bar.x + 10.0, chip_bar.y + 3.0, chip_bar.w - 20.0, 30.0);
            let close_r = ui.at(chip, chip.w - 24.0, 20.0, chip.y + 5.0, 20.0);
            let main_r = ui.at(chip, 0.0, chip.w - 26.0, chip.y, chip.h);
            let mhov = ui.hover(main_r);
            if mhov {
                ui.canvas.fill_round_rect(chip, 6.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let dot_x = if ui.state.rtl { chip.right() - 11.0 } else { chip.x + 11.0 };
            ui.canvas.fill_circle(dot_x, chip.y + chip.h * 0.5, 3.5, t.good);
            let name_r = ui.at(chip, 21.0, (chip.w - 46.0).max(20.0), chip.y, chip.h);
            ui.canvas.push_clip(name_r);
            ui.label(name_r, &model_name, 12.0, Font::Medium, if mhov { t.series_strong } else { t.ink });
            ui.canvas.pop_clip();
            ui.tooltip(main_r, model_name.clone());
            if ui.clicked(main_r) {
                chosen = Some("Overview");
            }
            let chov = ui.hover(close_r);
            if chov {
                ui.canvas.fill_round_rect(close_r, 5.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.label_center(close_r, "×", 14.0, Font::Regular, if chov { t.ink } else { t.muted });
            let close_tip = tr("Close model");
            ui.tooltip(close_r, close_tip.clone());
            if ui.clicked(close_r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, close_r, &close_tip, false) {
                close_model_clicked = true;
            }
            ui.canvas.fill_rect(Rect::new(chip_bar.x + 10.0, chip_bar.bottom() - 1.0, chip_bar.w - 20.0, 1.0), t.border.with_alpha(0.75));
            below_r
        };

        // Pad top & bottom of the scroll viewport slightly so items never collide with the dividers.
        let scroll_r = list_r.pad(0.0, 4.0, 0.0, 6.0);
        let mut show_all_clicked = false;
        let is_simple_mode = !advanced;
        ui.scroll(self.sidebar_scroll, scroll_r, |ui, area| {
            let mut y = area.y + 4.0;
            let list = id("sidebar-views");
            ui.a11y_node(modeldive_ui::a11y::Node::new(list, modeldive_ui::a11y::Role::List, &tr("Views"), area));

            // Empty search state when filtering matches nothing (including footer views).
            if searching && nav_names.is_empty() {
                y += 18.0;
                ui.label_center(Rect::new(area.x + 12.0, y, area.w - 24.0, 20.0), &tr("No matching views"), 12.5, Font::Medium, t.muted);
                y += 28.0;
                let clr_lbl = tr("Clear filter");
                let bw = (ui.text_width(&clr_lbl, 12.0, Font::Medium) + 22.0).min(area.w - 32.0);
                let br = Rect::new(area.x + (area.w - bw) * 0.5, y, bw, 28.0);
                if ui.button(br, &clr_lbl, ButtonKind::Ghost) {
                    clear_filter_clicked = true;
                }
                return y + 42.0 - area.y;
            }

            let vis_top = scroll_r.y;
            let vis_bot = scroll_r.bottom();
            let row_w = (area.w - 26.0).max(60.0);

            // Pinned favorites section at the very top of the sidebar whenever the user has starred views.
            if !searching && !favorites.is_empty() {
                let mut fav_rows: Vec<Row> = Vec::new();
                for fav in &favorites {
                    if let Some(r) = ready_rows.iter().chain(model_rows.iter()).find(|r| r.name == fav.as_str()) {
                        if !fav_rows.iter().any(|x| x.name == r.name) {
                            fav_rows.push(*r);
                        }
                    }
                }
                if !fav_rows.is_empty() {
                    y += 2.0;
                    let head = Rect::new(area.x + 10.0, y, row_w, 24.0);
                    let sir = ui.at(head, 4.0, 12.0, head.y + 6.0, 12.0);
                    super::icons::draw(ui, super::icons::Icon::Star, sir, t.series);
                    let count_s = crate::lang::digits(&fav_rows.len().to_string());
                    let count_w = (ui.text_width(&count_s, 10.0, Font::Medium) + 10.0).max(20.0);
                    ui.label(ui.at(head, 20.0, (head.w - 26.0 - count_w).max(20.0), head.y, head.h), "Pinned", 11.0, Font::Medium, t.ink2);
                    let pill = ui.at(head, head.w - count_w - 4.0, count_w, head.y + 4.0, 16.0);
                    ui.canvas.fill_round_rect(pill, 5.0, t.series.with_alpha(if t.dark { 0.20 } else { 0.12 }));
                    ui.label_center(pill, &count_s, 10.0, Font::Medium, t.series_strong);
                    y += 26.0;
                    for row in &fav_rows {
                        let item = Rect::new(area.x + 10.0, y, row_w, 27.0);
                        let on = Some(row.index) == active_section;
                        let label_tr = tr_s(row.label);
                        let item_vis = item.bottom() >= vis_top && item.y <= vis_bot;
                        let star_r = ui.at(item, item.w - 24.0, 20.0, item.y + 3.5, 20.0);
                        let star_hov = item_vis && ui.hover(star_r);
                        let hover = item_vis && ui.hover(item);
                        if item_vis {
                            if on {
                                ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                                draw_active_bar(ui, item, t.series);
                            } else if hover {
                                ui.canvas.fill_round_rect(item, 6.0, t.wash);
                            }
                            if hover {
                                ui.set_cursor(modeldive_ui::Cursor::Hand);
                            }
                            let label_color = if on { t.series_strong } else if hover { t.ink } else { t.ink2 };
                            let icon_col = if on { t.series_strong } else if hover { t.ink } else { t.muted };
                            let ir = ui.at(item, 11.0, 14.0, item.y + (item.h - 14.0) / 2.0, 14.0);
                            super::icons::draw_for_view(ui, row.name, ir, icon_col);
                            let lr = ui.at(item, 32.0, (item.w - 58.0).max(20.0), item.y, item.h);
                            ui.canvas.push_clip(lr);
                            ui.label(lr, label_tr, 12.5, if on { Font::Medium } else { Font::Regular }, label_color);
                            ui.canvas.pop_clip();
                            let scol = if star_hov { t.series_strong } else { t.series };
                            super::icons::draw(ui, super::icons::Icon::Star, Rect::new(star_r.x + 4.0, star_r.y + 4.0, 12.0, 12.0), scol);
                            if star_hov {
                                ui.tooltip(star_r, "Unpin from top".to_string());
                            }
                        }
                        if star_hov && ui.clicked(star_r) {
                            toggle_fav = Some(row.name);
                        } else if item_vis && ui.clicked(item) {
                            chosen = Some(row.name);
                        }
                        y += 28.0;
                    }
                    y += 4.0;
                    ui.canvas.fill_rect(Rect::new(area.x + 12.0, y, (row_w - 4.0).max(20.0), 1.0), t.border.with_alpha(0.45));
                    y += 6.0;
                }
            }

            let mut draw_group_rows = |ui: &mut Ui, rows: &[Row], is_model_group: bool, y: &mut f32| {
                let active_folded = if is_model_group { &model_folded } else { &folded };
                let mut group = None;
                for (k, row) in rows.iter().enumerate() {
                    if group != Some(row.section) {
                        group = Some(row.section);
                        let sec_count = rows.iter().filter(|r| r.section == row.section).count();
                        if k == 0 {
                            *y += 2.0;
                        } else {
                            *y += 6.0;
                            ui.canvas.fill_rect(Rect::new(area.x + 12.0, *y, (row_w - 4.0).max(20.0), 1.0), t.border.with_alpha(0.35));
                            *y += 6.0;
                        }
                        let head = Rect::new(area.x + 10.0, *y, row_w, 26.0);
                        let closed = active_folded.contains(&row.section) && !searching;
                        let sec_tr = tr_s(row.section.title());
                        let mark_ch = if closed { "▸" } else { "▾" };
                        let head_vis = head.bottom() >= vis_top && head.y <= vis_bot;
                        if head_vis {
                            let hhover = ui.hover(head);
                            if hhover {
                                ui.canvas.fill_round_rect(head, 6.0, t.wash);
                                ui.set_cursor(modeldive_ui::Cursor::Hand);
                            }
                            let chev_x = if ui.state.rtl { head.right() - 9.0 } else { head.x + 9.0 };
                            let head_col = if hhover { t.ink } else if closed { t.muted } else { t.ink2 };
                            draw_chevron(ui, chev_x, head.y + head.h * 0.5, !closed, head_col);
                            let count_s = crate::lang::digits(&sec_count.to_string());
                            let count_w = if sec_count > 1 || closed { (ui.text_width(&count_s, 10.0, Font::Medium) + 10.0).max(20.0) } else { 0.0 };
                            let title_r = ui.at(head, 19.0, (head.w - 26.0 - count_w).max(20.0), head.y, head.h);
                            ui.canvas.push_clip(title_r);
                            ui.label(title_r, sec_tr, 11.0, Font::Medium, head_col);
                            ui.canvas.pop_clip();
                            if count_w > 0.0 {
                                let pill = ui.at(head, head.w - count_w - 4.0, count_w, head.y + 5.0, 16.0);
                                ui.canvas.fill_round_rect(pill, 5.0, t.wash);
                                ui.label_center(pill, &count_s, 10.0, Font::Medium, if closed { t.ink2 } else { t.muted });
                            }
                        }
                        if head_vis && ui.clicked(head) {
                            fold = Some((is_model_group, row.section));
                        } else if !ui.state.a11y_skip || ui.state.focus.is_some() {
                            let a11y_title = format!("{mark_ch} {sec_tr}");
                            if ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &a11y_title, !closed) {
                                fold = Some((is_model_group, row.section));
                            }
                        } else {
                            // Still register keyboard Tab stop without allocating the a11y title string.
                            let wid = ui.auto_id("control", sec_tr);
                            let focused = ui.focus_stop(wid, head, false);
                            if ui.activated(wid, focused) {
                                fold = Some((is_model_group, row.section));
                            }
                        }
                        *y += 28.0;
                    }
                    if active_folded.contains(&row.section) && !searching && Some(row.index) != active_section {
                        continue;
                    }
                    let item = Rect::new(area.x + 10.0, *y, row_w, 27.0);
                    let on = Some(row.index) == active_section;
                    let is_fav = favorites.iter().any(|f| f == row.name);
                    let label_tr = tr_s(row.label);
                    let item_vis = item.bottom() >= vis_top && item.y <= vis_bot;
                    let star_r = ui.at(item, item.w - 24.0, 20.0, item.y + 3.5, 20.0);
                    let star_hov = item_vis && ui.hover(star_r);
                    if row.name == NEWEST && item.y >= vis_top && item.bottom() <= vis_bot {
                        NEW_PAGE.with(|c| c.set(Some(item)));
                    }
                    if item_vis {
                        let is_cursor = cursor_name == Some(row.name);
                        let hover = ui.hover(item);
                        if on {
                            ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                            draw_active_bar(ui, item, t.series);
                        } else if hover || is_cursor {
                            ui.canvas.fill_round_rect(item, 6.0, t.wash);
                        }
                        if hover {
                            ui.set_cursor(modeldive_ui::Cursor::Hand);
                        }
                        if is_cursor {
                            ui.canvas.stroke_round_rect(item, 6.0, 1.0, t.series);
                        }
                        let label_color = if on {
                            t.series_strong
                        } else if row.needs_model {
                            if hover { t.ink2 } else { t.muted }
                        } else if hover {
                            t.ink
                        } else {
                            t.ink2
                        };
                        let icon_col = if on {
                            t.series_strong
                        } else if row.needs_model {
                            if hover { t.ink2 } else { t.muted.with_alpha(0.72) }
                        } else if hover {
                            t.ink
                        } else {
                            t.muted
                        };
                        let ir = ui.at(item, 11.0, 14.0, item.y + (item.h - 14.0) / 2.0, 14.0);
                        super::icons::draw_for_view(ui, row.name, ir, icon_col);
                        let show_star = hover || is_fav;
                        if row.name == NEWEST && !show_star && !on {
                            let word = tr_s("New!");
                            let w = ui.text_width(word, 10.0, Font::Bold) + 12.0;
                            let pill = ui.at(item, item.w - w - 8.0, w, item.y + 6.0, 15.0);
                            ui.canvas.fill_round_rect(pill, 7.5, t.series.with_alpha(if t.dark { 0.26 } else { 0.14 }));
                            ui.label_center(pill, word, 10.0, Font::Bold, t.series_strong);
                        }
                        let right_pad = if show_star { 56.0 } else { 38.0 };
                        let lr = ui.at(item, 32.0, (item.w - right_pad).max(20.0), item.y, item.h);
                        ui.canvas.push_clip(lr);
                        ui.label(lr, label_tr, 12.5, if on { Font::Medium } else { Font::Regular }, label_color);
                        ui.canvas.pop_clip();
                        if show_star {
                            let scol = if is_fav { t.series } else if star_hov { t.ink } else { t.muted.with_alpha(0.65) };
                            super::icons::draw(ui, super::icons::Icon::Star, Rect::new(star_r.x + 4.0, star_r.y + 4.0, 12.0, 12.0), scol);
                            if star_hov {
                                ui.tooltip(star_r, if is_fav { "Unpin from top".to_string() } else { "Pin to top".to_string() });
                            }
                        }
                        if hover && !star_hov {
                            let tip = if row.needs_model {
                                format!("{} — {} ({})", label_tr, tr_s(row.hint), tr_s("Open a model to use"))
                            } else {
                                format!("{} — {}", label_tr, tr_s(row.hint))
                            };
                            ui.tooltip(item, tip);
                        }
                    }
                    if star_hov && ui.clicked(star_r) {
                        toggle_fav = Some(row.name);
                    } else if (item_vis && ui.clicked(item)) | ui.a11y_item(list, item, label_tr, on) {
                        chosen = Some(row.name);
                    }
                    *y += 28.0;
                }
            };

            draw_group_rows(ui, ready_rows, false, &mut y);

            // When no model is open, tuck model-only tools under a clean expandable disclosure so
            // the launch sidebar shows ready-to-use tools first while keeping every model tool discoverable.
            if no_model && !model_rows.is_empty() {
                y += 12.0;
                ui.canvas.fill_rect(Rect::new(area.x + 12.0, y, (row_w - 4.0).max(20.0), 1.0), t.border.with_alpha(0.75));
                y += 10.0;
                let head = Rect::new(area.x + 10.0, y, row_w, 28.0);
                let expanded = show_model_rows;
                let mark_ch = if expanded { "▾" } else { "▸" };
                let a11y_title = format!("{mark_ch} {}", trf("Model tools ({})", &[&model_rows.len()]));
                let hhover = ui.hover(head);
                if hhover {
                    ui.canvas.fill_round_rect(head, 6.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                } else {
                    ui.canvas.fill_round_rect(head, 6.0, t.wash.with_alpha(0.45));
                }
                let chev_x = if ui.state.rtl { head.right() - 10.0 } else { head.x + 10.0 };
                draw_chevron(ui, chev_x, head.y + head.h * 0.5, expanded, if hhover { t.ink } else { t.ink2 });
                let count_s = crate::lang::digits(&model_rows.len().to_string());
                let count_w = (ui.text_width(&count_s, 10.5, Font::Medium) + 12.0).max(24.0);
                let title_r = ui.at(head, 22.0, (head.w - 28.0 - count_w).max(20.0), head.y, head.h);
                ui.label(title_r, &tr("Model tools"), 12.0, Font::Bold, if hhover { t.ink } else { t.ink2 });
                let pill = ui.at(head, head.w - count_w - 5.0, count_w, head.y + 6.0, 16.0);
                ui.canvas.fill_round_rect(pill, 5.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.14 }));
                ui.label_center(pill, &count_s, 10.0, Font::Medium, t.series_strong);
                ui.tooltip(head, tr("Views that inspect or run a loaded model — click any to preview and open a model"));
                if !searching && (ui.clicked(head) | ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &a11y_title, expanded)) {
                    toggle_model_tools = true;
                }
                y += 32.0;
                if expanded {
                    draw_group_rows(ui, model_rows, true, &mut y);
                } else if let Some(act_row) = active_section.and_then(|idx| model_rows.iter().find(|r| r.index == idx)) {
                    // Keep the active model-only view highlighted even while collapsed.
                    let item = Rect::new(area.x + 10.0, y, row_w, 27.0);
                    ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                    draw_active_bar(ui, item, t.series);
                    let ir = ui.at(item, 11.0, 14.0, item.y + (item.h - 14.0) / 2.0, 14.0);
                    super::icons::draw_for_view(ui, act_row.name, ir, t.series_strong);
                    let label_tr = tr(act_row.label);
                    let lr = ui.at(item, 32.0, (item.w - 38.0).max(20.0), item.y, item.h);
                    ui.canvas.push_clip(lr);
                    ui.label(lr, &label_tr, 12.5, Font::Medium, t.series_strong);
                    ui.canvas.pop_clip();
                    if ui.clicked(item) | ui.a11y_item(list, item, &label_tr, true) {
                        chosen = Some(act_row.name);
                    }
                    y += 30.0;
                }
            }
            if let Some(note) = &inspect_note {
                y += 10.0;
                y += ui.paragraph(Rect::new(area.x + 16.0, y, area.w - 32.0, 60.0), note, 11.5, Font::Regular, t.muted) + 6.0;
            }
            if is_simple_mode && !searching {
                y += 10.0;
                let all_r = Rect::new(area.x + 12.0, y, area.w - 24.0, 28.0);
                let raw_all = tr_s("Show all 96 pro tools →");
                let all_lbl = if ui.state.rtl { raw_all.replace('→', "←") } else { raw_all.to_string() };
                if ui.button(all_r, &all_lbl, ButtonKind::Ghost) {
                    show_all_clicked = true;
                }
                y += 32.0;
            }
            y - area.y + 16.0
        });
        if show_all_clicked {
            self.set_advanced_layout(true);
        }

        // Subtle 18 px bottom fade mask so scrolled sidebar items dissolve cleanly above the footer divider
        // instead of hard-clipping mid-glyph.
        let fade_h = 18.0f32.min(scroll_r.h * 0.25);
        if fade_h >= 6.0 {
            let steps = 6;
            let sh = fade_h / steps as f32;
            for s in 0..steps {
                let frac = (s as f32 + 1.0) / steps as f32;
                let alpha = frac * frac * 0.92;
                let fy0 = scroll_r.bottom() - fade_h + s as f32 * sh;
                ui.canvas.fill_rect(Rect::new(scroll_r.x, fy0, scroll_r.w, sh + 0.5), t.chrome.with_alpha(alpha));
            }
        }

        // Pinned footer: Settings and About always sit at the bottom of the sidebar with crisp vector icons.
        ui.canvas.fill_rect(footer_r, t.chrome);
        ui.canvas.fill_rect(Rect::new(footer_r.x, footer_r.y, footer_r.w, 1.0), t.border);
        let mut fy = footer_r.y + 8.0;
        for &fname in &FOOTER_VIEWS {
            let Some((fidx, hint)) = self.views.iter().enumerate().find(|(_, v)| v.name() == fname).map(|(i, v)| (i, v.hint())) else {
                continue;
            };
            let item = Rect::new(footer_r.x + 10.0, fy, footer_r.w - 20.0, 30.0);
            if fname == "Settings" {
                SIDEBAR_SETTINGS.with(|c| c.set(Some(item)));
            }
            let on = Some(fidx) == active_section;
            let is_cursor = cursor_name == Some(fname);
            let hover = ui.hover(item);
            if on {
                ui.canvas.fill_round_rect(item, 6.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                draw_active_bar(ui, item, t.series);
            } else if hover || is_cursor {
                ui.canvas.fill_round_rect(item, 6.0, t.wash);
            }
            if hover {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if is_cursor {
                ui.canvas.stroke_round_rect(item, 6.0, 1.0, t.series);
            }
            let icon_col = if on { t.series_strong } else if hover { t.ink } else { t.muted };
            let ir = ui.at(item, 11.0, 14.0, item.y + (item.h - 14.0) / 2.0, 14.0);
            super::icons::draw_for_view(ui, fname, ir, icon_col);
            ui.label(ui.at(item, 32.0, item.w - 38.0, item.y, item.h), &tr(fname), 13.0, if on { Font::Medium } else { Font::Regular }, if on { t.series_strong } else if hover { t.ink } else { t.ink2 });
            ui.tooltip(item, tr(hint));
            if ui.clicked(item) | ui.a11y_control(modeldive_ui::a11y::Role::Button, item, &tr(fname), on) {
                chosen = Some(fname);
            }
            fy += 32.0;
        }
        if clear_filter_clicked {
            self.sidebar_state.filter.clear();
            self.sidebar_state.cursor = None;
        }
        if home_clicked {
            self.go_home();
        }
        if close_model_clicked {
            self.close_model();
        }
        if toggle_model_tools {
            self.sidebar_state.show_model_tools = !self.sidebar_state.show_model_tools;
        }
        if let Some(fav_name) = toggle_fav {
            self.ctx.settings.toggle_favorite(fav_name);
        }
        if let Some((is_model_group, s)) = fold {
            let f = if is_model_group { &mut self.sidebar_state.model_folded } else { &mut self.sidebar_state.folded };
            if let Some(i) = f.iter().position(|x| *x == s) {
                f.remove(i);
            } else {
                f.push(s);
            }
        }
        if let Some(name) = chosen {
            self.go(Target { view: name.into(), ..Default::default() });
        }
        // Keyboard: Command-1…9 open the first nine ready views listed (suppressed while a modal is open).
        let mut cmd_target: Option<&'static str> = None;
        if !self.modal_open() {
            for (k, c) in "123456789".chars().enumerate() {
                if ui.input.command_key(c) {
                    if let Some(row) = ready_rows.get(k) {
                        cmd_target = Some(row.name);
                        break;
                    }
                }
            }
        }
        self.sidebar_state.row_cache = Some(cache);
        if let Some(name) = cmd_target {
            self.go(Target { view: name.into(), ..Default::default() });
        }
    }
}

thread_local! {
    static SIDEBAR_NAV: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static NEW_PAGE: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
    static SIDEBAR_SETTINGS: std::cell::Cell<Option<Rect>> = const { std::cell::Cell::new(None) };
}

/// Where the sidebar drew its filter box and top navigation section (for the interactive tour spotlight).
pub fn nav_rect() -> Option<Rect> {
    SIDEBAR_NAV.with(|c| c.get())
}

/// Where the sidebar drew the newest page (for the tour), when it is in sight.
pub fn new_page_rect() -> Option<Rect> {
    NEW_PAGE.with(|c| c.get())
}

/// Where the sidebar drew its pinned Settings button (for the interactive tour spotlight).
pub fn settings_rect() -> Option<Rect> {
    SIDEBAR_SETTINGS.with(|c| c.get())
}

#[cfg(test)]
mod tests {
    use super::{display_name, fuzzy};

    #[test]
    fn fuzzy_matches_in_order() {
        assert_eq!(fuzzy("att", "Attention"), Some(0));
        assert!(fuzzy("lgl", "Logit lens").is_some());
        assert!(fuzzy("xyz", "Logit lens").is_none());
        assert!(fuzzy("lens", "Logit lens") < fuzzy("lgl", "Logit lens"));
    }

    #[test]
    fn no_section_repeats_its_own_view_label() {
        assert_ne!(display_name("Convert"), "Convert");
        assert_ne!(display_name("Train"), "Train");
    }

    #[test]
    fn simple_focus_includes_active_model_kind_primary_views() {
        use super::FocusMode;
        use crate::settings::{UserGoal, WorkspaceModule};
        use crate::ModelKind;
        let g = UserGoal::LearnAi;
        let all_mask = 0b0001_1111;
        assert!(FocusMode::Simple.matches("Listen", Some(ModelKind::SpeechToText), g, all_mask));
        assert!(FocusMode::Simple.matches("See", Some(ModelKind::VisionEncoder), g, all_mask));
        assert!(FocusMode::Simple.matches("Text to text", Some(ModelKind::Translation), g, all_mask));
        assert!(FocusMode::Simple.matches("Encode", Some(ModelKind::Encoder), g, all_mask));
        assert!(FocusMode::Simple.matches("Generate", Some(ModelKind::ImageGeneration), g, all_mask));
        assert!(FocusMode::Simple.matches("Forecast", Some(ModelKind::Forecaster), g, all_mask));
        assert!(FocusMode::Simple.matches("Graph", Some(ModelKind::Gnn), g, all_mask));
        assert!(FocusMode::Simple.matches("Recommend", Some(ModelKind::Recommender), g, all_mask));

        // Customised module selection strictly hides disabled toolkits in Simple mode.
        let run_learn = WorkspaceModule::Run.bit() | WorkspaceModule::Learn.bit();
        assert!(FocusMode::Simple.matches("Chat", None, g, run_learn));
        assert!(FocusMode::Simple.matches("Tutorial", None, g, run_learn));
        assert!(!FocusMode::Simple.matches("Bioinformatics", None, g, run_learn));
        assert!(!FocusMode::Simple.matches("Train", None, g, run_learn));
        assert!(FocusMode::All.matches("Bioinformatics", None, g, run_learn));
    }
}
