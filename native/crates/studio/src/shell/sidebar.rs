//! The navigation sidebar: grouped views across 10 sections (`Inspect`, `Run`, `Interpret`,
//! `Evaluate`, `Data & Bio`, `Convert`, `Build`, `Train`, `Learn`, `Workspace`), with `Settings`
//! and `About` pinned in the footer and either `Home` or the active model chip pinned at the top.
//! Before a model is open, standalone views appear first and model-only views sit under a
//! collapsible "Model tools" disclosure. Sections fold individually or all at once; the filter
//! box fuzzy-matches canonical, display, and translated names; ↑ ↓ + Return navigate; ⌘1…9 open
//! the first nine visible views.

use crate::lang::{mark, tr, trf};

use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Key, Ui};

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
pub fn display_name(canonical: &'static str) -> &'static str {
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

/// Workspace focus preset shown at the top of the sidebar so users can narrow 92 views to a calm
/// task-focused workspace or return to All views in one click.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum FocusMode {
    #[default]
    All,
    Ai,
    Interp,
    Bio,
}

impl FocusMode {
    const ALL: [FocusMode; 4] = [FocusMode::All, FocusMode::Ai, FocusMode::Interp, FocusMode::Bio];
    fn label(self) -> &'static str {
        match self {
            FocusMode::All => mark("All"),
            FocusMode::Ai => mark("AI"),
            FocusMode::Interp => mark("Interp"),
            FocusMode::Bio => mark("Bio"),
        }
    }
    fn matches(self, name: &str) -> bool {
        match self {
            FocusMode::All => true,
            FocusMode::Ai => matches!(
                name,
                "Overview"
                    | "Live"
                    | "Chat"
                    | "Generate"
                    | "Convert"
                    | "Serve"
                    | "Hardware"
                    | "Models"
                    | "Benchmark"
                    | "Eval"
                    | "Model zoo"
                    | "Datasets"
                    | "Health"
                    | "Trust"
                    | "Deploy"
                    | "Train"
                    | "Recordings"
            ),
            FocusMode::Interp => matches!(
                name,
                "Overview"
                    | "3-D world"
                    | "Live"
                    | "Logit lens"
                    | "Attention"
                    | "Attribution"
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

#[derive(Default)]
pub struct SidebarState {
    pub filter: String,
    pub focus: FocusMode,
    pub folded: Vec<Section>,
    /// The row picked with the arrow keys (an index into the listed views).
    pub cursor: Option<usize>,
    /// When no model is open, whether the collapsed "Model tools" list is expanded.
    pub show_model_tools: bool,
}

impl SidebarState {
    /// Ensure `section` is expanded (called when navigating to a view via palette, tour, or link).
    pub fn unfold(&mut self, section: Section) {
        self.folded.retain(|&s| s != section);
    }
}

/// A view as the sidebar lists it.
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
    /// Scrollable sidebar rows: `(primary_rows, model_only_rows_when_no_model)`.
    /// Footer views (Settings, About) are excluded here and rendered in the pinned footer.
    fn sidebar_rows(&self) -> (Vec<Row>, Vec<Row>) {
        let model = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family));
        let filter = self.sidebar_state.filter.trim().to_string();
        let focus = self.sidebar_state.focus;
        let matches_filter = |name: &'static str, label: &'static str, sec: Section| {
            if !filter.is_empty() {
                fuzzy(&filter, &tr(label)).is_some()
                    || fuzzy(&filter, label).is_some()
                    || fuzzy(&filter, &tr(name)).is_some()
                    || fuzzy(&filter, name).is_some()
                    || fuzzy(&filter, &tr(sec.title())).is_some()
            } else {
                focus.matches(name)
            }
        };
        if let Some((k, f)) = model {
            let mut rows: Vec<Row> = self
                .views
                .iter()
                .enumerate()
                .filter(|(_, v)| !is_footer_view(v.name()) && listed(v.as_ref(), k, f) && matches_filter(v.name(), display_name(v.name()), v.section()))
                .map(|(index, v)| Row { index, name: v.name(), label: display_name(v.name()), hint: v.hint(), section: v.section(), needs_model: false })
                .collect();
            rows.sort_by_key(|r| (r.section, r.index));
            return (rows, Vec::new());
        }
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
    }

    pub(crate) fn sidebar(&mut self, ui: &mut Ui, r: Rect, allow_escape: bool) {
        let t = ui.theme.clone();
        ui.canvas.fill_rect(r, t.chrome);
        let edge = if ui.state.rtl { r.x } else { r.right() - 1.0 };
        ui.canvas.fill_rect(Rect::new(edge, r.y, 1.0, r.h), t.border);
        let (filter_r, rest_r) = r.take_top(46.0);
        let (focus_r, rest_r) = rest_r.take_top(30.0);
        let (footer_r, list_r) = rest_r.take_bottom(78.0);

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

        let (ready_rows, model_rows) = self.sidebar_rows();
        let searching = !self.sidebar_state.filter.trim().is_empty();

        // Collect all visible sections for the collapse/expand-all button.
        let mut visible_sections: Vec<Section> = Vec::new();
        for row in &ready_rows {
            if !visible_sections.contains(&row.section) {
                visible_sections.push(row.section);
            }
        }
        let all_folded = !visible_sections.is_empty() && visible_sections.iter().all(|s| self.sidebar_state.folded.contains(s));
        let thov = ui.hover(toggle_r);
        if thov {
            ui.canvas.fill_round_rect(toggle_r, 6.0, t.wash);
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        ui.canvas.stroke_round_rect(toggle_r, 6.0, 1.0, if thov { t.border } else { t.border.with_alpha(0.55) });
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
            } else {
                self.sidebar_state.folded = visible_sections.clone();
            }
        }

        // Workspace focus mode pills: All · AI · Interp · Bio.
        let pill_bar = focus_r.pad(10.0, 2.0, 10.0, 4.0);
        ui.canvas.fill_round_rect(pill_bar, 7.0, t.wash.with_alpha(0.55));
        let seg_w = pill_bar.w / FocusMode::ALL.len() as f32;
        for (i, &mode) in FocusMode::ALL.iter().enumerate() {
            let sr = ui.at(pill_bar, i as f32 * seg_w, seg_w, pill_bar.y + 1.0, pill_bar.h - 2.0).inset(1.0);
            let active = self.sidebar_state.focus == mode;
            let shov = ui.hover(sr);
            if active {
                ui.canvas.fill_round_rect(sr, 5.5, t.surface);
                ui.canvas.stroke_round_rect(sr, 5.5, 1.0, t.border.with_alpha(0.7));
            } else if shov {
                ui.canvas.fill_round_rect(sr, 5.5, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let lbl = tr(mode.label());
            ui.label_center(sr, &lbl, 11.0, if active { Font::Medium } else { Font::Regular }, if active { t.series_strong } else if shov { t.ink } else { t.muted });
            if ui.clicked(sr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, sr, &lbl, active) {
                self.sidebar_state.focus = mode;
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
        let mut fold: Option<Section> = None;
        let mut toggle_model_tools = false;
        let no_model = self.ctx.model.is_none();
        let on_welcome = self.is_welcome();
        let overlay_open = self.hub.open || self.kaggle.open;
        let active_section = if on_welcome || overlay_open { None } else { Some(self.section) };
        let cursor_name = self.sidebar_state.cursor.and_then(|c| nav_names.get(c).copied());
        let folded = self.sidebar_state.folded.clone();
        // An inspect-only family says so, instead of offering views that cannot run.
        let inspect_note = self.ctx.model.as_ref().filter(|m| !m.family.family.runnable() && m.family.family.id != "unknown").map(|_| tr("Inspect only — runner not built yet"));

        // Pinned top slot: Home when no model is open, or an Active Model chip with quick close when loaded.
        let list_r = if no_model {
            let (home_r, below_r) = list_r.take_top(42.0);
            let hitem = Rect::new(home_r.x + 10.0, home_r.y + 3.0, home_r.w - 20.0, 30.0);
            let hlabel = tr(mark("Home"));
            let hhover = ui.hover(hitem);
            if on_welcome {
                ui.canvas.fill_round_rect(hitem, 7.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                draw_active_bar(ui, hitem, t.series);
            } else if hhover {
                ui.canvas.fill_round_rect(hitem, 7.0, t.wash);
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
            ui.canvas.fill_round_rect(chip, 7.0, t.surface);
            ui.canvas.stroke_round_rect(chip, 7.0, 1.0, t.border.with_alpha(0.8));
            let close_r = ui.at(chip, chip.w - 24.0, 20.0, chip.y + 5.0, 20.0);
            let main_r = ui.at(chip, 0.0, chip.w - 26.0, chip.y, chip.h);
            let mhov = ui.hover(main_r);
            if mhov {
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
        ui.scroll(self.sidebar_scroll, scroll_r, |ui, area| {
            let mut y = area.y + 4.0;
            let list = id("sidebar-views");
            ui.a11y_node(modeldive_ui::a11y::Node::new(list, modeldive_ui::a11y::Role::List, &tr("Views"), area));

            // Empty search state when filtering matches nothing.
            if searching && ready_rows.is_empty() && model_rows.is_empty() {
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

            let mut draw_group_rows = |ui: &mut Ui, rows: &[Row], allow_fold: bool, y: &mut f32| {
                let mut group = None;
                for (k, row) in rows.iter().enumerate() {
                    if group != Some(row.section) {
                        group = Some(row.section);
                        let sec_count = rows.iter().filter(|r| r.section == row.section).count();
                        *y += if k == 0 { 2.0 } else { 12.0 };
                        let head = Rect::new(area.x + 10.0, *y, area.w - 20.0, 24.0);
                        let closed = allow_fold && folded.contains(&row.section) && !searching;
                        let sec_tr = tr(row.section.title());
                        let mark_ch = if closed { "▸" } else { "▾" };
                        let a11y_title = format!("{mark_ch} {sec_tr}");
                        let hhover = ui.hover(head);
                        if hhover && allow_fold {
                            ui.canvas.fill_round_rect(head, 6.0, t.wash);
                            ui.set_cursor(modeldive_ui::Cursor::Hand);
                        }
                        let chev_x = if ui.state.rtl { head.right() - 9.0 } else { head.x + 9.0 };
                        let head_col = if hhover && allow_fold { t.ink } else { t.muted };
                        draw_chevron(ui, chev_x, head.y + head.h * 0.5, !closed, head_col);
                        let display_sec = sec_tr.to_uppercase();
                        let count_s = crate::lang::digits(&sec_count.to_string());
                        let count_w = if sec_count > 1 || closed { (ui.text_width(&count_s, 10.0, Font::Medium) + 10.0).max(18.0) } else { 0.0 };
                        let title_r = ui.at(head, 19.0, (head.w - 24.0 - count_w).max(20.0), head.y, head.h);
                        ui.canvas.push_clip(title_r);
                        ui.label(title_r, &display_sec, 10.5, Font::Bold, head_col);
                        ui.canvas.pop_clip();
                        if count_w > 0.0 {
                            let pill = ui.at(head, head.w - count_w - 4.0, count_w, head.y + 4.0, 16.0);
                            ui.canvas.fill_round_rect(pill, 8.0, t.wash.with_alpha(if closed { 0.95 } else { 0.55 }));
                            ui.label_center(pill, &count_s, 10.0, Font::Medium, if closed { t.ink2 } else { t.muted });
                        }
                        if allow_fold && (ui.clicked(head) | ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &a11y_title, !closed)) {
                            fold = Some(row.section);
                        }
                        *y += 26.0;
                    }
                    if allow_fold && folded.contains(&row.section) && !searching && Some(row.index) != active_section {
                        continue;
                    }
                    let item = Rect::new(area.x + 10.0, *y, area.w - 20.0, 28.0);
                    let on = Some(row.index) == active_section;
                    let is_cursor = cursor_name == Some(row.name);
                    let hover = ui.hover(item);
                    if on {
                        ui.canvas.fill_round_rect(item, 7.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                        draw_active_bar(ui, item, t.series);
                    } else if hover || is_cursor {
                        ui.canvas.fill_round_rect(item, 7.0, t.wash);
                        ui.set_cursor(modeldive_ui::Cursor::Hand);
                    }
                    if is_cursor {
                        ui.canvas.stroke_round_rect(item, 7.0, 1.0, t.series);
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
                    let label_tr = tr(row.label);
                    let lr = ui.at(item, 32.0, (item.w - 38.0).max(20.0), item.y, item.h);
                    ui.canvas.push_clip(lr);
                    ui.label(lr, &label_tr, 12.5, if on { Font::Medium } else { Font::Regular }, label_color);
                    ui.canvas.pop_clip();
                    let tip = if row.needs_model {
                        format!("{} — {} ({})", label_tr, tr(row.hint), tr("Open a model to use"))
                    } else {
                        format!("{} — {}", label_tr, tr(row.hint))
                    };
                    ui.tooltip(item, tip);
                    if ui.clicked(item) | ui.a11y_item(list, item, &label_tr, on) {
                        chosen = Some(row.name);
                    }
                    *y += 29.0;
                }
            };

            draw_group_rows(ui, &ready_rows, true, &mut y);

            // When no model is open, tuck model-only tools under a clean expandable disclosure so
            // the launch sidebar shows ready-to-use tools first while keeping every model tool discoverable.
            if no_model && !model_rows.is_empty() {
                y += 12.0;
                ui.canvas.fill_rect(Rect::new(area.x + 12.0, y, area.w - 24.0, 1.0), t.border.with_alpha(0.75));
                y += 10.0;
                let head = Rect::new(area.x + 10.0, y, area.w - 20.0, 28.0);
                let expanded = show_model_rows;
                let mark_ch = if expanded { "▾" } else { "▸" };
                let a11y_title = format!("{mark_ch} {}", trf("Model tools ({})", &[&model_rows.len()]));
                let hhover = ui.hover(head);
                if hhover {
                    ui.canvas.fill_round_rect(head, 7.0, t.wash);
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                } else {
                    ui.canvas.fill_round_rect(head, 7.0, t.wash.with_alpha(0.45));
                }
                let chev_x = if ui.state.rtl { head.right() - 10.0 } else { head.x + 10.0 };
                draw_chevron(ui, chev_x, head.y + head.h * 0.5, expanded, if hhover { t.ink } else { t.ink2 });
                let count_s = crate::lang::digits(&model_rows.len().to_string());
                let count_w = (ui.text_width(&count_s, 10.5, Font::Medium) + 12.0).max(24.0);
                let title_r = ui.at(head, 22.0, (head.w - 28.0 - count_w).max(20.0), head.y, head.h);
                ui.label(title_r, &tr("Model tools"), 12.0, Font::Bold, if hhover { t.ink } else { t.ink2 });
                let pill = ui.at(head, head.w - count_w - 5.0, count_w, head.y + 6.0, 16.0);
                ui.canvas.fill_round_rect(pill, 8.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.14 }));
                ui.label_center(pill, &count_s, 10.0, Font::Medium, t.series_strong);
                ui.tooltip(head, tr("Views that inspect or run a loaded model — click any to preview and open a model"));
                if !searching && (ui.clicked(head) | ui.a11y_control(modeldive_ui::a11y::Role::Button, head, &a11y_title, expanded)) {
                    toggle_model_tools = true;
                }
                y += 32.0;
                if expanded {
                    draw_group_rows(ui, &model_rows, false, &mut y);
                } else if let Some(act_row) = active_section.and_then(|idx| model_rows.iter().find(|r| r.index == idx)) {
                    // Keep the active model-only view highlighted even while collapsed.
                    let item = Rect::new(area.x + 10.0, y, area.w - 20.0, 28.0);
                    ui.canvas.fill_round_rect(item, 7.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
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
            y - area.y + 16.0
        });

        // Pinned footer: Settings and About always sit at the bottom of the sidebar with crisp vector icons.
        ui.canvas.fill_rect(footer_r, t.chrome);
        ui.canvas.fill_rect(Rect::new(footer_r.x, footer_r.y, footer_r.w, 1.0), t.border);
        let mut fy = footer_r.y + 8.0;
        for &fname in &FOOTER_VIEWS {
            let Some((fidx, hint)) = self.views.iter().enumerate().find(|(_, v)| v.name() == fname).map(|(i, v)| (i, v.hint())) else {
                continue;
            };
            let item = Rect::new(footer_r.x + 10.0, fy, footer_r.w - 20.0, 30.0);
            let on = Some(fidx) == active_section;
            let is_cursor = cursor_name == Some(fname);
            let hover = ui.hover(item);
            if on {
                ui.canvas.fill_round_rect(item, 7.0, t.series.with_alpha(if t.dark { 0.22 } else { 0.13 }));
                draw_active_bar(ui, item, t.series);
            } else if hover || is_cursor {
                ui.canvas.fill_round_rect(item, 7.0, t.wash);
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            if is_cursor {
                ui.canvas.stroke_round_rect(item, 7.0, 1.0, t.series);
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
        if let Some(s) = fold {
            let f = &mut self.sidebar_state.folded;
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
        if ui.input.command && !self.modal_open() {
            for (k, c) in "123456789".chars().enumerate() {
                if ui.input.text.contains(c) {
                    if let Some(row) = ready_rows.get(k) {
                        let name = row.name;
                        self.go(Target { view: name.into(), ..Default::default() });
                    }
                }
            }
        }
    }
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
}
