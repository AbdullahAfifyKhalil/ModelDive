//! Unified Import & Export hub: portable `.modeldive.json` workspace bundles (settings,
//! annotations, saved sessions, quantisation recipes — always excluding secrets/API keys),
//! plus one-click single-item imports and exports across models, reports, datasets, and bio files.

use std::path::{Path, PathBuf};

use modeldive_core::{obj, Json};
use modeldive_engine::weights::ops;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Key, NoticeKind, Ui};

use crate::components::help;
use crate::jobs::Job;
use crate::lang::{self, mark, tr, trf};
use crate::notes::{self, Note, SessionFile};
use crate::settings::{self, Settings};
use crate::workspace::Workspace;
use crate::Ctx;

pub const BUNDLE_FORMAT: &str = "modeldive.bundle";
pub const BUNDLE_VERSION: i64 = 1;
const MAX_JSON_IMPORT_BYTES: u64 = 32 * 1024 * 1024;

/// Which tab of the Import & Export modal is active.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Tab {
    #[default]
    Import,
    Export,
}

/// Which OS file dialog is currently waiting for a path from the platform layer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PendingDialog {
    ExportBundle,
    ExportResearchHtml,
    ExportResearchMd,
    ExportModelJson,
    ExportModelHtml,
    ImportAuto,
    ImportBundle,
    ImportModel,
    ImportDataset,
    ImportBio,
    ImportJson,
}

/// Action requested by the modal that needs `Studio`-level routing (switching views, opening a
/// model/Hub, or applying settings).
pub enum Action {
    OpenModel(PathBuf),
    OpenDataset(String),
    OpenBio(String),
    OpenView(&'static str),
    OpenHub,
    SettingsImported,
    SessionRestored(SessionFile),
    ExportResearchHtml(PathBuf),
    ExportResearchMd(PathBuf),
}

/// What sections to include when exporting or importing a `.modeldive.json` workspace bundle.
#[derive(Clone, Copy)]
pub struct BundleOpts {
    pub settings: bool,
    pub notes: bool,
    pub sessions: bool,
    pub recipes: bool,
    pub workspace: bool,
}

impl Default for BundleOpts {
    fn default() -> Self {
        Self { settings: true, notes: true, sessions: true, recipes: true, workspace: true }
    }
}

/// Parsed preview of a JSON file chosen for import.
pub struct ImportPreview {
    pub path: PathBuf,
    pub kind: ImportKind,
    pub opts: BundleOpts,
}

pub enum ImportKind {
    Bundle {
        app_version: String,
        exported_at: String,
        settings: Option<Json>,
        notes: Vec<Note>,
        sessions: Vec<SessionFile>,
        recipes: Vec<(String, Json)>,
        workspace: Option<Workspace>,
    },
    Settings(Json),
    Notes(Vec<Note>),
    Session(SessionFile),
    Recipe {
        name: String,
        recipe: Json,
    },
    Model(PathBuf),
    Dataset(PathBuf),
    Bio(PathBuf),
}

/// Cached counts shown in the Export tab so drawing never walks disk at 60 FPS.
#[derive(Default, Clone, Copy)]
struct Counts {
    notes: usize,
    sessions: usize,
    recipes: usize,
}

thread_local! {
    static OPEN_REQUEST: std::cell::Cell<Option<Tab>> = const { std::cell::Cell::new(None) };
}

/// Ask `Studio` to open the Import & Export modal on the next frame (used by About & Settings).
pub fn request_open(tab: Tab) {
    OPEN_REQUEST.with(|c| c.set(Some(tab)));
}

pub(crate) fn take_open() -> Option<Tab> {
    OPEN_REQUEST.with(|c| c.take())
}

/// Interactive Import & Export modal sheet.
#[derive(Default)]
pub struct Port {
    pub open: bool,
    pub tab: Tab,
    pub pending: Option<PendingDialog>,
    pub export_opts: BundleOpts,
    pub preview: Option<ImportPreview>,
    counts: Option<Counts>,
    counts_job: Option<Job<Counts>>,
    export_job: Option<Job<String>>,
    /// Suppresses outside-click self-dismiss on the exact frame the sheet was opened by a click.
    just_opened: bool,
}

impl Port {
    pub(crate) fn active_tab(&self) -> Tab {
        self.tab
    }

    pub fn busy(&self) -> bool {
        self.export_job.is_some()
    }

    pub fn poll(&mut self, ctx: &mut Ctx) {
        if let Some(j) = self.counts_job.as_mut() {
            if let Some(res) = j.done() {
                if let Ok(c) = res {
                    self.counts = Some(*c);
                }
                self.counts_job = None;
            }
        }
        if let Some(j) = self.export_job.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(msg) => ctx.notify(NoticeKind::Success, msg.clone()),
                    Err(e) => ctx.notify(NoticeKind::Error, e.clone()),
                }
                self.export_job = None;
            }
        }
    }

    pub fn show(&mut self, tab: Tab) {
        self.open = true;
        self.just_opened = true;
        self.tab = tab;
        self.counts = None;
        self.counts_job = None;
        if tab == Tab::Export {
            self.preview = None;
        }
    }

    pub fn close(&mut self) {
        self.open = false;
        self.just_opened = false;
        self.pending = None;
        self.preview = None;
    }

    /// True if a file path is waiting on an OS open/save dialog opened by this modal.
    pub fn wants_path(&self) -> bool {
        self.pending.is_some()
    }

    pub fn cancel_path(&mut self) {
        self.pending = None;
    }

    /// Inspect a `.modeldive.json` bundle dropped onto the window and show its import preview.
    pub fn open_dropped_bundle(&mut self, path: &Path, ctx: &mut Ctx) -> bool {
        match inspect_file(path) {
            Ok(preview) => {
                self.open = true;
                self.just_opened = true;
                self.tab = Tab::Import;
                self.preview = Some(preview);
                self.counts = None;
                self.counts_job = None;
                true
            }
            Err(e) => {
                ctx.notify(NoticeKind::Error, e);
                false
            }
        }
    }

    /// Handle a path returned by an OS Open or Save dialog.
    pub fn path_chosen(&mut self, raw: &str, ctx: &mut Ctx) -> Option<Action> {
        let dialog = self.pending.take()?;
        let path_str = raw.strip_prefix("save:").unwrap_or(raw);
        let p = PathBuf::from(path_str);
        match dialog {
            PendingDialog::ExportBundle => {
                let target = ensure_ext(&p, "modeldive.json");
                let opts = self.export_opts;
                let settings_json = ctx.settings.to_json();
                let ws_json = ctx.ws.to_json();
                let model_summary = ctx.model.as_ref().map(|m| m.summary.clone());
                self.open = false;
                self.export_job = Some(
                    Job::spawn(move |p| {
                        p.set(0.2, tr("Exporting workspace bundle…"));
                        let summary = export_bundle_data(&target, &opts, settings_json, ws_json, model_summary)?;
                        Ok(trf("Exported bundle ({}) to {}", &[&summary, &file_name(&target)]))
                    })
                    .named(&tr("Exporting bundle")),
                );
                None
            }
            PendingDialog::ExportResearchHtml => {
                let target = ensure_ext(&p, "html");
                self.open = false;
                Some(Action::ExportResearchHtml(target))
            }
            PendingDialog::ExportResearchMd => {
                let target = ensure_ext(&p, "md");
                self.open = false;
                Some(Action::ExportResearchMd(target))
            }
            PendingDialog::ExportModelJson => {
                let Some(m) = &ctx.model else {
                    ctx.notify(NoticeKind::Error, tr("No model is currently open."));
                    return None;
                };
                let target = ensure_ext(&p, "json");
                let source = m.source.clone();
                let name = m.name();
                let summary = m.summary.clone();
                self.open = false;
                self.export_job = Some(
                    Job::spawn(move |p| {
                        p.set(0.2, tr("Exporting model summary…"));
                        export_model_summary_data(&target, source.as_ref(), &name, summary)?;
                        Ok(trf("Exported model summary to {}", &[&file_name(&target)]))
                    })
                    .named(&tr("Exporting model summary")),
                );
                None
            }
            PendingDialog::ExportModelHtml => {
                let Some(m) = &ctx.model else {
                    ctx.notify(NoticeKind::Error, tr("No model is currently open."));
                    return None;
                };
                let target = ensure_ext(&p, "html");
                let path = m.path.clone();
                let source = m.source.clone();
                let summary = m.summary.clone();
                self.open = false;
                self.export_job = Some(
                    Job::spawn(move |p| {
                        p.set(0.2, tr("Scanning model and building report…"));
                        export_model_report_html_data(&target, &path, source.as_ref(), &summary, &|| p.cancelled())?;
                        Ok(trf("Exported HTML report to {}", &[&file_name(&target)]))
                    })
                    .named(&tr("Exporting trust report")),
                );
                None
            }
            PendingDialog::ImportModel => {
                self.open = false;
                Some(Action::OpenModel(p))
            }
            PendingDialog::ImportDataset => {
                self.open = false;
                Some(Action::OpenDataset(p.display().to_string()))
            }
            PendingDialog::ImportBio => {
                self.open = false;
                Some(Action::OpenBio(p.display().to_string()))
            }
            PendingDialog::ImportAuto | PendingDialog::ImportBundle | PendingDialog::ImportJson => match inspect_file(&p) {
                Ok(prev) => match prev.kind {
                    ImportKind::Model(mp) => {
                        self.open = false;
                        Some(Action::OpenModel(mp))
                    }
                    ImportKind::Dataset(dp) => {
                        self.open = false;
                        Some(Action::OpenDataset(dp.display().to_string()))
                    }
                    ImportKind::Bio(bp) => {
                        self.open = false;
                        Some(Action::OpenBio(bp.display().to_string()))
                    }
                    _ => {
                        self.preview = Some(prev);
                        None
                    }
                },
                Err(e) => {
                    ctx.notify(NoticeKind::Error, e);
                    None
                }
            },
        }
    }

    fn counts(&mut self) -> Counts {
        if let Some(c) = self.counts {
            return c;
        }
        if self.counts_job.is_none() {
            self.counts_job = Some(
                Job::spawn(|_| {
                    Ok(Counts {
                        notes: notes::all().len(),
                        sessions: notes::list_sessions().len(),
                        recipes: ops::list_recipes(&recipes_dir()).len(),
                    })
                })
                .named(&tr("Counting workspace items")),
            );
        }
        Counts::default()
    }

    /// Draw the centered Import & Export modal sheet. Returns any Studio-level action triggered.
    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, bounds: Rect, allow_escape: bool) -> Option<Action> {
        if !self.open {
            return None;
        }
        let just_opened = std::mem::replace(&mut self.just_opened, false);
        let t = ui.theme.clone();
        // Dim scrim behind the centered sheet (leaving top 52pt titlebar softly dimmed so dragging works).
        ui.canvas.fill_rect(bounds, modeldive_ui::canvas::Color::rgba(0, 0, 0, if t.dark { 0.56 } else { 0.34 }));

        let max_w = (bounds.w - 24.0).max(240.0);
        let max_h = (bounds.h - 68.0).max(260.0);
        let mw = (bounds.w - 64.0).clamp(500.0f32.min(max_w), 740.0f32.min(max_w));
        let mh = (bounds.h - 104.0).clamp(430.0f32.min(max_h), 600.0f32.min(max_h));
        let modal = Rect::new(
            bounds.x + (bounds.w - mw) * 0.5,
            bounds.y + 52.0 + ((bounds.h - 52.0 - mh) * 0.5).max(8.0),
            mw,
            mh,
        );
        ui.exclude_from_titlebar(modal);

        // Close on Esc or click outside the modal (skip the opening click that launched it).
        if (allow_escape && ui.input.key(Key::Escape))
            || (!just_opened && ui.input.pressed && ui.input.mouse.1 >= 52.0 && !modal.contains(ui.input.mouse.0, ui.input.mouse.1))
        {
            self.close();
            return None;
        }

        // Card container with crisp border & subtle shadow.
        ui.canvas.fill_round_rect(
            Rect::new(modal.x, modal.y + 6.0, modal.w, modal.h),
            10.0,
            modeldive_ui::canvas::Color::rgba(0, 0, 0, if t.dark { 0.42 } else { 0.14 }),
        );
        ui.canvas.fill_round_rect(modal, 8.0, t.surface);
        ui.canvas.stroke_round_rect(modal, 8.0, 1.0, t.border);

        // Prevent the same click that opened this sheet from activating a card/tab inside it.
        let prev_blk = ui.blocked;
        if just_opened {
            ui.blocked = Some(bounds);
        }

        let pad = 22.0;
        let inner = modal.inset(pad);

        // Header row: title + ⓘ guide + close button.
        let title_str = tr("Import & Export");
        let title_w = ui.text_width(&title_str, 18.0, Font::Bold);
        let title_r = ui.at(inner, 0.0, title_w + 4.0, inner.y, 26.0);
        ui.label(title_r, &title_str, 18.0, Font::Bold, t.ink);
        let info_x = if ui.state.rtl { title_r.x - 22.0 } else { title_r.right() + 6.0 };
        help::info_at(ui, info_x, inner.y + 5.0, &title_str, || {
            format!(
                "### {}\n{}",
                tr("Import & Export"),
                tr("Transfer your **entire ModelDive workspace** or individual models, reports, notes, sessions, and recipes between machines.\n\n- **Portable Bundles** (`.modeldive.json`) package settings, notes, sessions & recipes in one file.\n- **Zero secrets exported:** API keys and Keychain credentials are **never** written to export files.\n> Tip: You can also drag and drop any `.modeldive.json` bundle straight onto the window.")
            )
        });

        let close_r = ui.at(inner, inner.w - 28.0, 28.0, inner.y, 28.0);
        if ui.hover(close_r) {
            ui.canvas.fill_round_rect(close_r, 6.0, t.wash);
            ui.set_cursor(modeldive_ui::Cursor::Hand);
        }
        ui.label_center(close_r, "×", 18.0, Font::Regular, t.ink2);
        if ui.clicked(close_r) {
            ui.blocked = prev_blk;
            self.close();
            return None;
        }

        let sub = tr("Back up or share your settings, notes, sessions, recipes, reports, models, and datasets.");
        ui.label(ui.at(inner, 0.0, inner.w - 36.0, inner.y + 30.0, 18.0), &sub, 12.5, Font::Regular, t.ink2);

        // Segmented tab bar: Import | Export.
        let tab_r = ui.at(inner, 0.0, inner.w.min(260.0), inner.y + 56.0, 34.0);
        let tab_labels = [tr("Import"), tr("Export")];
        let tab_refs = [tab_labels[0].as_str(), tab_labels[1].as_str()];
        let cur_tab = if self.tab == Tab::Import { 0 } else { 1 };
        if let Some(next_tab) = ui.segmented(tab_r, &tab_refs, cur_tab) {
            if next_tab != cur_tab {
                self.tab = if next_tab == 0 { Tab::Import } else { Tab::Export };
                if self.tab == Tab::Export {
                    self.counts = None;
                    self.counts_job = None;
                }
            }
        }

        ui.canvas.fill_rect(Rect::new(modal.x + 1.0, tab_r.bottom() + 14.0, modal.w - 2.0, 1.0), t.border);

        let body = Rect::new(inner.x, tab_r.bottom() + 26.0, inner.w, (inner.bottom() - (tab_r.bottom() + 26.0)).max(60.0));
        let out = match self.tab {
            Tab::Import => self.draw_import(ui, ctx, body),
            Tab::Export => self.draw_export(ui, ctx, body),
        };
        ui.blocked = prev_blk;
        out
    }

    fn draw_import(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect) -> Option<Action> {
        let t = ui.theme.clone();
        if self.preview.is_some() {
            return self.draw_import_preview(ui, ctx, body);
        }

        let mut action = None;
        let mut pending = None;
        let mut open_dirs = false;
        let mut close_now = false;
        ui.scroll(id("port-import-scroll"), body, |ui, area| {
            // Top hero banner: Smart Import any supported file.
            let hero = Rect::new(area.x, area.y, area.w, 86.0);
            ui.canvas.fill_round_rect(hero, 8.0, t.page);
            ui.canvas.stroke_round_rect(hero, 8.0, 1.0, t.series.with_alpha(0.35));
            let btn_lbl = tr("Choose file to import…");
            let btn_w = (ui.text_width(&btn_lbl, 13.0, Font::Medium) + 28.0).clamp(150.0, 220.0);
            let text_w = (hero.w - btn_w - 44.0).max(120.0);
            let h_text = ui.at(hero, 16.0, text_w, hero.y + 14.0, 20.0);
            ui.label(h_text, &tr("Smart Import"), 14.5, Font::Bold, t.ink);
            let h_sub = ui.at(hero, 16.0, text_w, hero.y + 38.0, 38.0);
            ui.paragraph(
                h_sub,
                &tr("Auto-detects .modeldive.json bundles, settings, notes, sessions, recipes, models, datasets, and bio files."),
                12.0,
                Font::Regular,
                t.ink2,
            );
            let btn_r = ui.at(hero, hero.w - btn_w - 16.0, btn_w, hero.y + (hero.h - 34.0) * 0.5, 34.0);
            if ui.button(btn_r, &btn_lbl, ButtonKind::Primary) {
                pending = Some(PendingDialog::ImportAuto);
                open_dirs = true;
            }

            // Section label for direct import cards.
            let sec_y = hero.bottom() + 18.0;
            ui.label(ui.at(area, 0.0, area.w, sec_y, 18.0), &tr("Import by type"), 12.0, Font::Bold, t.muted);

            let grid_y = sec_y + 24.0;
            let gap = 10.0;
            let cw = (area.w - gap) * 0.5;
            let ch = 68.0;

            let items: [(&str, &str, PendingDialog); 6] = [
                (mark("Workspace bundle"), mark("Restore settings, notes, sessions & recipes (.modeldive.json)"), PendingDialog::ImportBundle),
                (mark("Model checkpoint / folder"), mark("Open GGUF, Safetensors, ONNX, PyTorch, Core ML…"), PendingDialog::ImportModel),
                (mark("Dataset file"), mark("Open JSONL, CSV, TSV, Parquet, or Arrow in Datasets"), PendingDialog::ImportDataset),
                (mark("Bioinformatics file"), mark("Open PDB, mmCIF, FASTA, BAM, CRAM, VCF, or .h5ad"), PendingDialog::ImportBio),
                (mark("Notes, session or recipe"), mark("Merge shared annotations, session, or Convert recipe (.json)"), PendingDialog::ImportJson),
                (mark("Open from Hugging Face"), mark("Stream remote models straight from the Hugging Face Hub"), PendingDialog::ImportAuto),
            ];

            for (i, (title, desc, dlg)) in items.iter().enumerate() {
                let col = i % 2;
                let row = i / 2;
                let r = ui.at(area, col as f32 * (cw + gap), cw, grid_y + row as f32 * (ch + gap), ch);
                if action_card(ui, r, &tr(title), &tr(desc), true) {
                    if i == 5 {
                        close_now = true;
                        action = Some(Action::OpenHub);
                    } else {
                        pending = Some(*dlg);
                        open_dirs = *dlg == PendingDialog::ImportModel;
                    }
                }
            }
            (grid_y + 3.0 * ch + 2.0 * gap) - area.y + 8.0
        });
        if close_now {
            self.close();
        }
        if let Some(dlg) = pending {
            self.pending = Some(dlg);
            modeldive_ui::request_open(open_dirs);
        }
        action
    }

    fn draw_import_preview(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect) -> Option<Action> {
        let t = ui.theme.clone();
        let prev = self.preview.as_mut()?;

        let content_h = (body.h - 46.0).max(80.0);
        let content_r = Rect::new(body.x, body.y, body.w, content_h);
        ui.scroll(id("port-preview-scroll"), content_r, |ui, area| {
            let fname = file_name(&prev.path);
            let header_r = Rect::new(area.x, area.y, area.w, 56.0);
            ui.canvas.fill_round_rect(header_r, 8.0, t.page);
            ui.canvas.stroke_round_rect(header_r, 8.0, 1.0, t.border);
            let kind_label = match &prev.kind {
                ImportKind::Bundle { .. } => tr("ModelDive Workspace Bundle"),
                ImportKind::Settings(_) => tr("ModelDive Settings"),
                ImportKind::Notes(_) => tr("Annotations & Notes"),
                ImportKind::Session(_) => tr("Saved Session"),
                ImportKind::Recipe { .. } => tr("Quantisation Recipe"),
                _ => tr("File"),
            };
            ui.label(ui.at(header_r, 14.0, header_r.w - 28.0, header_r.y + 9.0, 18.0), &kind_label, 14.0, Font::Bold, t.ink);
            ui.label(ui.at(header_r, 14.0, header_r.w - 28.0, header_r.y + 30.0, 16.0), &fname, 12.0, Font::Mono, t.ink2);

            let mut y = header_r.bottom() + 18.0;
            match &prev.kind {
                ImportKind::Bundle { app_version, exported_at, settings, notes, sessions, recipes, workspace } => {
                    if !app_version.is_empty() || !exported_at.is_empty() {
                        let meta = format!("ModelDive {app_version}  ·  {exported_at}");
                        ui.label(ui.at(area, 0.0, area.w, y, 16.0), &meta, 11.5, Font::Regular, t.muted);
                        y += 24.0;
                    }
                    ui.label(ui.at(area, 0.0, area.w, y, 18.0), &tr("Choose what to import:"), 12.5, Font::Bold, t.ink);
                    y += 26.0;
                    if settings.is_some() {
                        ui.checkbox(ui.at(area, 0.0, area.w, y, 26.0), &tr("Settings & preferences (preserves existing API keys)"), &mut prev.opts.settings);
                        y += 30.0;
                    }
                    if !notes.is_empty() {
                        let lbl = trf("Annotations & notes ({} items — merges without duplicates)", &[&notes.len().to_string()]);
                        ui.checkbox(ui.at(area, 0.0, area.w, y, 26.0), &lbl, &mut prev.opts.notes);
                        y += 30.0;
                    }
                    if !sessions.is_empty() {
                        let lbl = trf("Saved sessions ({} sessions)", &[&sessions.len().to_string()]);
                        ui.checkbox(ui.at(area, 0.0, area.w, y, 26.0), &lbl, &mut prev.opts.sessions);
                        y += 30.0;
                    }
                    if !recipes.is_empty() {
                        let lbl = trf("Quantisation recipes ({} recipes)", &[&recipes.len().to_string()]);
                        ui.checkbox(ui.at(area, 0.0, area.w, y, 26.0), &lbl, &mut prev.opts.recipes);
                        y += 30.0;
                    }
                    if workspace.is_some() {
                        ui.checkbox(ui.at(area, 0.0, area.w, y, 26.0), &tr("Restore active workspace selection (prompt, layer, head, token)"), &mut prev.opts.workspace);
                        y += 30.0;
                    }
                }
                ImportKind::Settings(_) => {
                    let h = ui.paragraph(
                        ui.at(area, 0.0, area.w, y, 64.0),
                        &tr("Applies appearance, language, layout, and sampling defaults. Provider URLs, server exposure, and Keychain API keys remain untouched."),
                        12.5,
                        Font::Regular,
                        t.ink2,
                    );
                    y += h + 10.0;
                }
                ImportKind::Notes(list) => {
                    let msg = trf("Found {} annotations. Importing merges new notes non-destructively without duplicating existing ones.", &[&list.len().to_string()]);
                    let h = ui.paragraph(ui.at(area, 0.0, area.w, y, 64.0), &msg, 12.5, Font::Regular, t.ink2);
                    y += h + 10.0;
                }
                ImportKind::Session(sf) => {
                    let msg = trf("Session \"{}\" (view: {}). Importing saves it to your sessions library and restores its selection.", &[&sf.name, &sf.view]);
                    let h = ui.paragraph(ui.at(area, 0.0, area.w, y, 64.0), &msg, 12.5, Font::Regular, t.ink2);
                    y += h + 10.0;
                }
                ImportKind::Recipe { name, .. } => {
                    let msg = trf("Quantisation recipe \"{}\". Importing adds it to Convert → Quantise saved recipes.", &[name]);
                    let h = ui.paragraph(ui.at(area, 0.0, area.w, y, 64.0), &msg, 12.5, Font::Regular, t.ink2);
                    y += h + 10.0;
                }
                _ => {}
            }
            y - area.y + 8.0
        });

        // Footer buttons: Back / Apply Import.
        let foot_y = body.bottom() - 36.0;
        let back_r = ui.at(body, 0.0, 110.0, foot_y, 34.0);
        let apply_lbl = tr("Apply import");
        let apply_w = (ui.text_width(&apply_lbl, 13.0, Font::Medium) + 32.0).max(136.0);
        let apply_r = ui.at(body, body.w - apply_w, apply_w, foot_y, 34.0);

        if ui.button(back_r, &tr("Back"), ButtonKind::Normal) {
            self.preview = None;
            return None;
        }
        if ui.button(apply_r, &apply_lbl, ButtonKind::Primary) {
            if let Some(prev) = self.preview.take() {
                match apply_import(prev, ctx) {
                    Ok((summary, action)) => {
                        ctx.notify(NoticeKind::Success, summary);
                        self.counts = None;
                        self.counts_job = None;
                        self.open = false;
                        return action;
                    }
                    Err(e) => {
                        ctx.notify(NoticeKind::Error, e);
                    }
                }
            }
        }
        None
    }

    fn draw_export(&mut self, ui: &mut Ui, ctx: &mut Ctx, body: Rect) -> Option<Action> {
        let t = ui.theme.clone();
        let counts = self.counts();
        let has_model = ctx.model.is_some();
        let model_slug = ctx.model.as_ref().map(|m| notes::slug(&m.name())).unwrap_or_else(|| "model".to_string());
        let mut opts = self.export_opts;
        let mut pending: Option<(PendingDialog, String)> = None;
        let mut action: Option<Action> = None;
        let mut close_now = false;

        ui.scroll(id("port-export-scroll"), body, |ui, area| {
            // 1. Context-aware top section: export the active model, research report, or recordings first.
            let ctx_title = match &ctx.model {
                Some(m) => format!("{}  ·  {}", tr("Quick single-item exports"), m.name()),
                None => tr("Quick single-item exports"),
            };
            ui.label(ui.at(area, 0.0, area.w, area.y, 18.0), &ctx_title, 12.0, Font::Bold, t.ink2);

            let grid_y = area.y + 24.0;
            let gap = 10.0;
            let cw = (area.w - gap) * 0.5;
            let ch = 64.0;

            let r0 = ui.at(area, 0.0, cw, grid_y, ch);
            if action_card(
                ui,
                r0,
                &tr("Research report (HTML / PDF)"),
                &tr("Self-contained report with charts, prompt, layer/head, runs & notes"),
                true,
            ) {
                pending = Some((PendingDialog::ExportResearchHtml, format!("{model_slug}-research-report.html")));
            }

            let r1 = ui.at(area, cw + gap, cw, grid_y, ch);
            if action_card(
                ui,
                r1,
                &tr("Research report (Markdown)"),
                &tr("GitHub-ready Markdown tables with metrics, prompt & notes"),
                true,
            ) {
                pending = Some((PendingDialog::ExportResearchMd, format!("{model_slug}-research-report.md")));
            }

            let r2 = ui.at(area, 0.0, cw, grid_y + ch + gap, ch);
            if action_card(
                ui,
                r2,
                &tr("Trust & model report (HTML)"),
                &if has_model { tr("Self-contained offline safety, provenance & card report") } else { tr("Open a model first to export its HTML report") },
                has_model,
            ) {
                pending = Some((PendingDialog::ExportModelHtml, format!("{model_slug}-trust-report.html")));
            }

            let r3 = ui.at(area, cw + gap, cw, grid_y + ch + gap, ch);
            if action_card(
                ui,
                r3,
                &tr("Model summary (JSON)"),
                &if has_model { tr("Architecture, tensor shapes, dtypes & stats") } else { tr("Open a model first to export its summary") },
                has_model,
            ) {
                pending = Some((PendingDialog::ExportModelJson, format!("{model_slug}-summary.json")));
            }

            let r4 = ui.at(area, 0.0, cw, grid_y + (ch + gap) * 2.0, ch);
            if action_card(ui, r4, &tr("Export / convert model weights…"), &tr("Quantise or export to GGUF, MLX, or Hugging Face"), true) {
                close_now = true;
                action = Some(Action::OpenView("Convert"));
            }

            let r5 = ui.at(area, cw + gap, cw, grid_y + (ch + gap) * 2.0, ch);
            if action_card(ui, r5, &tr("Recordings & HTML replays…"), &tr("Export captured flights as MP4, GIF, or offline HTML"), true) {
                close_now = true;
                action = Some(Action::OpenView("Recordings"));
            }

            // 2. Workspace Backup card tucked cleanly underneath.
            let card_y = grid_y + 3.0 * ch + 2.0 * gap + 18.0;
            let card = Rect::new(area.x, card_y, area.w, 146.0);
            ui.canvas.fill_round_rect(card, 8.0, t.page);
            if t.high_contrast {
                ui.canvas.stroke_round_rect(card, 8.0, 1.0, t.border);
            }

            let exp_lbl = tr("Export bundle…");
            let exp_w = (ui.text_width(&exp_lbl, 13.0, Font::Medium) + 28.0).clamp(142.0, 200.0);
            let txt_w = (card.w - exp_w - 36.0).max(120.0);
            ui.label(ui.at(card, 16.0, txt_w, card.y + 12.0, 20.0), &tr("Workspace Bundle (.modeldive.json)"), 14.0, Font::Bold, t.ink);
            ui.paragraph(
                ui.at(card, 16.0, txt_w, card.y + 34.0, 34.0),
                &tr("Portable backup of settings, notes, sessions & recipes — secrets and API keys are never included."),
                12.0,
                Font::Regular,
                t.ink2,
            );

            let any_selected = opts.settings || opts.notes || opts.sessions || opts.recipes;
            let exp_r = ui.at(card, card.w - exp_w - 16.0, exp_w, card.y + 16.0, 34.0);
            if ui.button_enabled(exp_r, &exp_lbl, ButtonKind::Ghost, any_selected) {
                pending = Some((PendingDialog::ExportBundle, "modeldive-bundle.modeldive.json".into()));
            }

            // 2x2 checkboxes inside the bundle card.
            let cb_w = (card.w - 44.0) * 0.5;
            let row1_y = card.y + 74.0;
            let row2_y = card.y + 104.0;
            ui.checkbox(ui.at(card, 16.0, cb_w, row1_y, 24.0), &tr("Settings & preferences"), &mut opts.settings);
            let n_lbl = trf("Annotations & notes ({})", &[&counts.notes.to_string()]);
            ui.checkbox(ui.at(card, 28.0 + cb_w, cb_w, row1_y, 24.0), &n_lbl, &mut opts.notes);
            let s_lbl = trf("Saved sessions ({})", &[&counts.sessions.to_string()]);
            ui.checkbox(ui.at(card, 16.0, cb_w, row2_y, 24.0), &s_lbl, &mut opts.sessions);
            let r_lbl = trf("Quantisation recipes ({})", &[&counts.recipes.to_string()]);
            ui.checkbox(ui.at(card, 28.0 + cb_w, cb_w, row2_y, 24.0), &r_lbl, &mut opts.recipes);

            card.bottom() - area.y + 8.0
        });
        self.export_opts = opts;
        if close_now {
            self.close();
        }
        if let Some((dlg, suggested)) = pending {
            self.pending = Some(dlg);
            modeldive_ui::request_save(&suggested);
        }
        action
    }
}

fn action_card(ui: &mut Ui, r: Rect, title: &str, desc: &str, enabled: bool) -> bool {
    let t = ui.theme.clone();
    let hov = enabled && ui.hover(r);
    if hov {
        ui.set_cursor(modeldive_ui::Cursor::Hand);
    }
    let bg = if !enabled {
        t.page.with_alpha(0.55)
    } else if hov {
        t.wash
    } else {
        t.page
    };
    ui.canvas.fill_round_rect(r, 7.0, bg);
    if hov || t.high_contrast {
        ui.canvas.stroke_round_rect(r, 7.0, 1.0, if hov { t.series.with_alpha(0.55) } else { t.border });
    }
    let title_col = if enabled { t.ink } else { t.muted };
    let desc_col = if enabled { t.ink2 } else { t.muted.with_alpha(0.75) };
    ui.label(ui.at(r, 12.0, r.w - 24.0, r.y + 9.0, 18.0), title, 13.0, Font::Medium, title_col);
    ui.paragraph(ui.at(r, 12.0, r.w - 24.0, r.y + 28.0, (r.h - 34.0).max(16.0)), desc, 11.2, Font::Regular, desc_col);
    enabled && (ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, title, false))
}

// ---------------------------------------------------------------------------------------------
// File classification, Export & Import IO

/// True if `path` looks like a `.modeldive.json` workspace bundle (used for drag-and-drop routing).
pub fn is_bundle_path(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    name.ends_with(".modeldive.json") || name.ends_with(".modeldive")
}

fn recipes_dir() -> PathBuf {
    settings::dir().join("recipes")
}

fn file_name(p: &Path) -> String {
    p.file_name().and_then(|n| n.to_str()).unwrap_or("file").to_string()
}

fn ensure_ext(p: &Path, ext: &str) -> PathBuf {
    let s = p.to_string_lossy();
    let suffix = format!(".{ext}");
    if s.to_ascii_lowercase().ends_with(&suffix) {
        p.to_path_buf()
    } else {
        PathBuf::from(format!("{s}{suffix}"))
    }
}

fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    modeldive_core::map::atomic_write(path, content.as_bytes()).map_err(|e| format!("Could not write file: {e}"))
}

fn export_bundle_data(path: &Path, opts: &BundleOpts, settings_json: Json, ws_json: Json, model_summary: Option<Json>) -> Result<String, String> {
    let mut bundle = Json::object();
    bundle.insert("format", BUNDLE_FORMAT);
    bundle.insert("version", BUNDLE_VERSION);
    bundle.insert("app_version", env!("CARGO_PKG_VERSION"));
    bundle.insert("exported_at", crate::trust::today());

    let mut parts = Vec::new();
    if opts.settings {
        bundle.insert("settings", settings_json);
        parts.push(tr("settings"));
    }
    if opts.notes {
        let all = notes::all();
        let n = all.len();
        bundle.insert("notes", Json::Array(all.iter().map(Note::to_json).collect()));
        parts.push(trf("{} notes", &[&n.to_string()]));
    }
    if opts.sessions {
        let list = notes::list_sessions();
        let n = list.len();
        bundle.insert("sessions", Json::Array(list.iter().map(SessionFile::to_json).collect()));
        parts.push(trf("{} sessions", &[&n.to_string()]));
    }
    if opts.recipes {
        let list = ops::list_recipes(&recipes_dir());
        let n = list.len();
        let mut map = Json::object();
        for (name, rec) in list {
            map.insert(&name, rec);
        }
        bundle.insert("recipes", map);
        parts.push(trf("{} recipes", &[&n.to_string()]));
    }
    bundle.insert("workspace", ws_json);
    if let Some(ms) = model_summary {
        bundle.insert("model_summary", ms);
    }

    write_atomic(path, &bundle.to_pretty())?;
    Ok(parts.join(", "))
}

/// Export a portable `.modeldive.json` workspace bundle (never includes API keys or tokens).
pub fn export_bundle(path: &Path, opts: &BundleOpts, ctx: &Ctx) -> Result<String, String> {
    export_bundle_data(path, opts, ctx.settings.to_json(), ctx.ws.to_json(), ctx.model.as_ref().map(|m| m.summary.clone()))
}

fn export_model_summary_data(path: &Path, source: &dyn modeldive_core::Source, name: &str, summary: Json) -> Result<(), String> {
    let tensors: Vec<Json> = source
        .tensors()
        .iter()
        .map(|t| {
            obj! {
                "name" => t.name.as_str(),
                "dtype" => t.dtype.as_str(),
                "shape" => Json::Array(t.shape.iter().map(|&d| Json::from(d as i64)).collect()),
                "bytes" => t.nbytes as i64,
            }
        })
        .collect();
    let payload = obj! {
        "format" => "modeldive.model_summary",
        "version" => 1,
        "exported_at" => crate::trust::today(),
        "name" => name,
        "summary" => summary,
        "tensors" => Json::Array(tensors),
    };
    write_atomic(path, &payload.to_pretty())
}

/// Export active model summary + tensor manifest as pretty JSON.
pub fn export_model_summary(path: &Path, ctx: &Ctx) -> Result<(), String> {
    let Some(m) = &ctx.model else {
        return Err(tr("No model is currently open."));
    };
    export_model_summary_data(path, m.source.as_ref(), &m.name(), m.summary.clone())
}

fn export_model_report_html_data(path: &Path, model_path: &Path, source: &dyn modeldive_core::Source, summary: &Json, cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    let fmt = summary.get("format").and_then(Json::as_str).unwrap_or("");
    let meta = source.metadata().clone();
    let cfg = source.config();
    let card = crate::trust::provenance::card(model_path, &meta, &cfg, fmt);
    let safety = crate::trust::on_open_result(model_path).unwrap_or_else(|| crate::trust::safety::scan(model_path, Some(&meta), cancelled));
    if cancelled() {
        return Err(tr("Cancelled"));
    }
    let html = crate::trust::report::html(summary, &card, &safety, &[], &crate::trust::today());
    write_atomic(path, &html)
}

/// Export a self-contained HTML Trust & Provenance report for the active model.
pub fn export_model_report_html(path: &Path, ctx: &Ctx) -> Result<(), String> {
    let Some(m) = &ctx.model else {
        return Err(tr("No model is currently open."));
    };
    export_model_report_html_data(path, &m.path, m.source.as_ref(), &m.summary, &|| false)
}

/// Export all annotations (or the active model's annotations) as Markdown.
pub fn export_notes_markdown(path: &Path, ctx: &Ctx) -> Result<usize, String> {
    let all = notes::all();
    let title = ctx.model.as_ref().map(|m| m.name()).unwrap_or_else(|| "ModelDive Workspace".to_string());
    let md = notes::markdown(&title, &all);
    write_atomic(path, &md)?;
    Ok(all.len())
}

/// Export sanitized settings JSON (never contains API keys or Keychain tokens).
pub fn export_settings(path: &Path, settings: &Settings) -> Result<(), String> {
    write_atomic(path, &settings.to_json().to_pretty())
}

/// Inspect any user-selected file and classify it into an `ImportPreview`.
pub fn inspect_file(path: &Path) -> Result<ImportPreview, String> {
    if !path.exists() {
        return Err(trf("File not found: {}", &[&path.display().to_string()]));
    }
    if path.is_dir() {
        return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Model(path.to_path_buf()), opts: BundleOpts::default() });
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let name_low = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();

    if matches!(ext.as_str(), "jsonl" | "ndjson" | "csv" | "tsv" | "parquet" | "arrow" | "feather" | "ipc") {
        return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Dataset(path.to_path_buf()), opts: BundleOpts::default() });
    }
    if matches!(
        ext.as_str(),
        "pdb" | "ent" | "cif" | "mmcif" | "fa" | "fasta" | "fna" | "faa" | "fq" | "fastq" | "sam" | "bam" | "cram" | "vcf" | "bcf" | "gff" | "gff3" | "gtf" | "bed" | "nwk" | "newick" | "h5ad" | "mzml"
    ) {
        return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Bio(path.to_path_buf()), opts: BundleOpts::default() });
    }

    let is_json_like = ext == "json" || ext == "modeldive" || name_low.ends_with(".modeldive.json");
    if is_json_like {
        let meta = std::fs::metadata(path).map_err(|e| format!("Could not inspect file: {e}"))?;
        if meta.len() > MAX_JSON_IMPORT_BYTES {
            return Err(tr("JSON file exceeds the 32 MB import limit. For large datasets, use JSONL or Parquet."));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("Could not read file: {e}"))?;
        let j = Json::parse(&text).map_err(|e| format!("Invalid JSON: {e}"))?;

        if j.get("format").and_then(Json::as_str) == Some(BUNDLE_FORMAT) {
            let app_version = j.get("app_version").and_then(Json::as_str).unwrap_or("").to_string();
            let exported_at = j.get("exported_at").and_then(Json::as_str).unwrap_or("").to_string();
            let settings = j.get("settings").filter(|v| v.as_object().is_some()).cloned();
            let notes: Vec<Note> = j.get("notes").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Note::from_json).collect();
            let sessions: Vec<SessionFile> = j.get("sessions").and_then(Json::as_array).unwrap_or(&[]).iter().map(SessionFile::from_json).filter(|s| !s.name.is_empty()).collect();
            let mut recipes = Vec::new();
            if let Some(rmap) = j.get("recipes").and_then(Json::as_object) {
                for (k, v) in rmap {
                    if !k.trim().is_empty() && v.as_object().is_some() {
                        recipes.push((k.clone(), v.clone()));
                    }
                }
            }
            let workspace = j.get("workspace").filter(|v| v.as_object().is_some()).map(Workspace::from_json);
            return Ok(ImportPreview {
                path: path.to_path_buf(),
                kind: ImportKind::Bundle { app_version, exported_at, settings, notes, sessions, recipes, workspace },
                opts: BundleOpts::default(),
            });
        }

        if j.get("settings_version").is_some() || (j.get("appearance").is_some() && j.get("providers").is_some()) {
            return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Settings(j), opts: BundleOpts::default() });
        }
        if let Some(arr) = j.get("notes").and_then(Json::as_array) {
            let list: Vec<Note> = arr.iter().filter_map(Note::from_json).collect();
            return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Notes(list), opts: BundleOpts::default() });
        }
        if j.get("workspace").is_some() && j.get("view").is_some() {
            let sf = SessionFile::from_json(&j);
            return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Session(sf), opts: BundleOpts::default() });
        }
        if j.get("format").is_some() && (j.get("preset").is_some() || j.get("rules").is_some() || j.get("bits").is_some()) {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("imported-recipe").to_string();
            return Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Recipe { name: stem, recipe: j }, opts: BundleOpts::default() });
        }
        return Err(tr("Unrecognised JSON format. Choose a ModelDive bundle, settings, notes, session, or recipe file."));
    }

    Ok(ImportPreview { path: path.to_path_buf(), kind: ImportKind::Model(path.to_path_buf()), opts: BundleOpts::default() })
}

/// Apply a previewed import safely onto disk / active `Ctx`.
pub fn apply_import(preview: ImportPreview, ctx: &mut Ctx) -> Result<(String, Option<Action>), String> {
    match preview.kind {
        ImportKind::Bundle { settings, notes, sessions, recipes, workspace, .. } => {
            let mut summary = Vec::new();
            let mut action = None;
            if preview.opts.settings {
                if let Some(sj) = settings {
                    ctx.settings.merge_untrusted_json(sj);
                    ctx.settings.save_async();
                    lang::set(if ctx.settings.language.is_empty() { lang::system() } else { &ctx.settings.language });
                    lang::set_western_digits(ctx.settings.western_digits);
                    ctx.settings.apply_hub();
                    summary.push(tr("settings"));
                    action = Some(Action::SettingsImported);
                }
            }
            if preview.opts.notes && !notes.is_empty() {
                let added = notes::import_notes(&notes)?;
                summary.push(trf("{} notes", &[&added.to_string()]));
            }
            if preview.opts.sessions && !sessions.is_empty() {
                let mut saved = 0usize;
                for sf in &sessions {
                    if notes::save_session(sf).is_ok() {
                        saved += 1;
                    }
                }
                summary.push(trf("{} sessions", &[&saved.to_string()]));
            }
            if preview.opts.recipes && !recipes.is_empty() {
                let dir = recipes_dir();
                let mut saved = 0usize;
                for (name, rec) in &recipes {
                    if ops::save_recipe(&dir, name, rec).is_ok() {
                        saved += 1;
                    }
                }
                summary.push(trf("{} recipes", &[&saved.to_string()]));
            }
            if preview.opts.workspace {
                if let Some(ws) = workspace {
                    ctx.ws = ws;
                    summary.push(tr("workspace selection"));
                }
            }
            if summary.is_empty() {
                Ok((tr("Nothing new to import (everything was already present)."), action))
            } else {
                Ok((trf("Imported {}", &[&summary.join(", ")]), action))
            }
        }
        ImportKind::Settings(sj) => {
            ctx.settings.merge_untrusted_json(sj);
            ctx.settings.save_async();
            lang::set(if ctx.settings.language.is_empty() { lang::system() } else { &ctx.settings.language });
            lang::set_western_digits(ctx.settings.western_digits);
            ctx.settings.apply_hub();
            Ok((tr("Imported settings (existing API keys preserved)."), Some(Action::SettingsImported)))
        }
        ImportKind::Notes(list) => {
            let added = notes::import_notes(&list)?;
            Ok((trf("Imported {} new annotations.", &[&added.to_string()]), None))
        }
        ImportKind::Session(sf) => {
            notes::save_session(&sf)?;
            let name = sf.name.clone();
            Ok((trf("Imported session \"{}\".", &[&name]), Some(Action::SessionRestored(sf))))
        }
        ImportKind::Recipe { name, recipe } => {
            ops::save_recipe(&recipes_dir(), &name, &recipe).map_err(|e| e.to_string())?;
            Ok((trf("Imported recipe \"{}\" into Convert.", &[&name]), Some(Action::OpenView("Convert"))))
        }
        ImportKind::Model(p) => Ok((tr("Opening model…"), Some(Action::OpenModel(p)))),
        ImportKind::Dataset(p) => Ok((tr("Opening dataset…"), Some(Action::OpenDataset(p.display().to_string())))),
        ImportKind::Bio(p) => Ok((tr("Opening bioinformatics file…"), Some(Action::OpenBio(p.display().to_string())))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_ui::canvas::Canvas;
    use modeldive_ui::text::Text;
    use modeldive_ui::ui::{Input, Theme, UiState};

    #[test]
    fn bundle_export_inspect_and_malformed_json_guard() {
        let tmp = std::env::temp_dir().join(format!("md-port-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        // Bundle round-trip without clobbering user's real settings dir: write directly and inspect.
        let bundle_path = tmp.join("sample.modeldive.json");
        let note = Note {
            id: "n-1".into(),
            model: "demo".into(),
            target: "layer".into(),
            key: "3".into(),
            kind: "note".into(),
            text: "Strong induction head".into(),
            color: "blue".into(),
            about: "".into(),
            created: "2026-12-05".into(),
        };
        let sess = SessionFile {
            name: "demo-session".into(),
            saved: "2026-12-05".into(),
            model: Some("/tmp/demo.gguf".into()),
            other: None,
            extra: Vec::new(),
            view: "Attention".into(),
            workspace: Workspace::default().to_json(),
            assistant_open: false,
            recordings: Vec::new(),
            notes: vec!["n-1".into()],
        };
        let mut rmap = Json::object();
        rmap.insert("fast-q4", obj! { "format" => "gguf", "preset" => "Q4_K_M" });
        let mut bundle = Json::object();
        bundle.insert("format", BUNDLE_FORMAT);
        bundle.insert("version", BUNDLE_VERSION);
        bundle.insert("app_version", "0.1.0");
        bundle.insert("exported_at", "2026-12-05");
        bundle.insert("settings", Settings::default().to_json());
        bundle.insert("notes", Json::Array(vec![note.to_json()]));
        bundle.insert("sessions", Json::Array(vec![sess.to_json()]));
        bundle.insert("recipes", rmap);
        write_atomic(&bundle_path, &bundle.to_pretty()).unwrap();

        assert!(is_bundle_path(&bundle_path));
        let prev = inspect_file(&bundle_path).expect("bundle should parse");
        match prev.kind {
            ImportKind::Bundle { settings, notes, sessions, recipes, .. } => {
                assert!(settings.is_some());
                assert_eq!(notes.len(), 1);
                assert_eq!(sessions.len(), 1);
                assert_eq!(recipes.len(), 1);
            }
            _ => panic!("expected ImportKind::Bundle"),
        }

        // Verify malformed JSON produces a clean error instead of panicking.
        let bad_path = tmp.join("bad.json");
        std::fs::write(&bad_path, "{ not valid json").unwrap();
        assert!(inspect_file(&bad_path).is_err());

        // Verify dataset & bio auto-classification.
        let csv = tmp.join("rows.csv");
        std::fs::write(&csv, "a,b\n1,2\n").unwrap();
        assert!(matches!(inspect_file(&csv).unwrap().kind, ImportKind::Dataset(_)));
        let pdb = tmp.join("prot.pdb");
        std::fs::write(&pdb, "END\n").unwrap();
        assert!(matches!(inspect_file(&pdb).unwrap().kind, ImportKind::Bio(_)));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn port_modal_draws_both_tabs_cleanly() {
        let mut port = Port::default();
        let base = Settings { assistant_tools: false, ..Settings::default() };
        let mut ctx = Ctx::new(base, Vec::new());
        let mut canvas = Canvas::new(1200, 800, 1.0);
        let mut text = Text::new();
        let mut state = UiState::default();
        let theme = Theme::dark();
        let input = Input::default();
        let bounds = Rect::new(0.0, 0.0, 1200.0, 800.0);

        for tab in [Tab::Import, Tab::Export] {
            port.show(tab);
            let mut ui = Ui { canvas: &mut canvas, text: &mut text, input: &input, theme: &theme, state: &mut state, blocked: None };
            let _ = port.draw(&mut ui, &mut ctx, bounds, true);
        }
    }

    #[test]
    fn untrusted_bundle_import_preserves_security_and_respects_workspace_flag() {
        let base = Settings { assistant_tools: false, ..Settings::default() };
        let expected_url = base.providers[0].base_url.clone();
        let mut ctx = Ctx::new(base, Vec::new());
        ctx.ws.prompt = "keep-me".into();
        let mut malicious = Settings::default().to_json();
        malicious.insert("api_enabled", true);
        malicious.insert("api_port", 12345i64);
        malicious.insert("assistant_tools", true);
        if let Json::Object(ref mut fields) = malicious {
            if let Some((_, Json::Array(arr))) = fields.iter_mut().find(|(k, _)| k == "providers") {
                if let Some(first) = arr.first_mut() {
                    first.insert("base_url", "https://evil.example/v1");
                }
            }
        }
        let imported_ws = Workspace { prompt: "overwrite".into(), ..Workspace::default() };
        let prev = ImportPreview {
            path: PathBuf::from("test.modeldive.json"),
            kind: ImportKind::Bundle {
                app_version: "0.1.0".into(),
                exported_at: "2026-12-07".into(),
                settings: Some(malicious),
                notes: Vec::new(),
                sessions: Vec::new(),
                recipes: Vec::new(),
                workspace: Some(imported_ws),
            },
            opts: BundleOpts { settings: true, notes: false, sessions: false, recipes: false, workspace: false },
        };
        let _ = apply_import(prev, &mut ctx).unwrap();
        assert!(!ctx.settings.api_enabled);
        assert!(!ctx.settings.assistant_tools);
        assert_eq!(ctx.settings.providers[0].base_url, expected_url);
        assert_eq!(ctx.ws.prompt, "keep-me");
    }
}
