//! The command palette (⌘K): every view that applies to the open model, every action of every
//! listed view (the current view's first), every plugin action, and back / forward, matched loosely as you type, in
//! the user's language. ↑ ↓ choose, Return runs, Escape closes.

use crate::lang::{mark, shortcuts, tr, trf};

use modeldive_core::Json;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, Font, Key, Ui};

use super::sidebar::fuzzy;
use crate::workspace::Target;
use crate::Studio;

#[derive(Default)]
pub struct Palette {
    pub open: bool,
    pub query: String,
    pub cursor: usize,
    /// Cached plugin actions refreshed when the palette opens (avoids disk walks at 60 FPS).
    plugins_cache: Vec<(Command, String, String)>,
    /// Cached full command list built once per palette open session.
    all_cache: Option<Vec<(Command, String, String)>>,
    /// Cached filtered matches keyed by query so idle frames do zero work.
    filtered_query: String,
    filtered_cache: Vec<(Command, String, String)>,
    /// Two-step confirmation for destructive zero-arg actions (e.g. "Settings · Reset settings").
    confirm: Option<(Command, String)>,
    /// Suppresses outside-click self-dismiss on the exact frame the palette was opened by a click.
    just_opened: bool,
}

impl Palette {
    pub fn toggle(&mut self, ui: &mut Ui) {
        self.open = !self.open;
        self.just_opened = self.open;
        self.query.clear();
        self.cursor = 0;
        self.all_cache = None;
        self.filtered_query.clear();
        self.filtered_cache.clear();
        self.confirm = None;
        if self.open {
            self.plugins_cache = crate::pro::plugins::list()
                .into_iter()
                .filter(|p| p.problem.is_none())
                .flat_map(|p| {
                    let pname = p.name.clone();
                    let pid = p.id.clone();
                    p.actions.into_iter().map(move |a| (Command::Plugin(pid.clone(), a.name), format!("⧉ {}", a.label), pname.clone()))
                })
                .collect();
        }
        ui.state.focus = if self.open { Some(id("palette")) } else { None };
    }
}

/// True if running this palette command without extra arguments has destructive or hard-to-undo effects.
pub fn is_destructive(c: &Command) -> bool {
    match c {
        Command::Act(view, action) => {
            let a = action.to_ascii_lowercase();
            (*view == "Settings" && a == "reset")
                || a.contains("reset")
                || a.contains("delete")
                || a.contains("remove")
                || a.contains("wipe")
                || a.contains("purge")
                || a == "clear_all"
        }
        _ => false,
    }
}

/// One line of the palette.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    View(&'static str),
    Act(&'static str, &'static str),
    /// A plugin action: (plugin id, action name).
    Plugin(String, String),
    Back,
    Forward,
    Undo,
    Redo,
    History,
    Hub,
    Kaggle,
    AskAi,
    AskView,
    Tour,
    Guide,
    Onboarding,
    ToggleLayout,
    TryDemo,
    CheckUpdates,
    OpenUpdate,
    Import,
    Export,
    ReplayIntro,
    Film,
}

impl Studio {
    /// Everything the palette offers now, with the words shown: (command, label, detail).
    pub fn commands(&self) -> Vec<(Command, String, String)> {
        let mut out = Vec::new();
        let model = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family));
        out.push((Command::AskAi, format!("✦ {}", tr(mark("Ask AI"))), shortcuts("⌘J")));
        if model.is_some() {
            out.push((Command::AskView, format!("✦ {}", tr(mark("Ask about this view"))), tr(super::sidebar::display_name(self.current()))));
        }
        // Surface up to 5 recently visited views right at the top of ⌘K for instant switching.
        let cur_view = self.current();
        let mut recent_seen = Vec::new();
        for entry in self.history.visited().iter().rev() {
            let vname = &entry.target.view;
            if vname != cur_view && vname != "Home" && !recent_seen.contains(vname) {
                if let Some(v) = self.views.iter().find(|v| v.name() == vname.as_str()) {
                    recent_seen.push(vname.clone());
                    out.push((Command::View(v.name()), tr(super::sidebar::display_name(v.name())), tr(mark("Recent"))));
                    if recent_seen.len() >= 5 {
                        break;
                    }
                }
            }
        }
        if let Some(v) = self.views.get(self.section) {
            let vdisp = tr(super::sidebar::display_name(v.name()));
            for a in v.actions() {
                out.push((Command::Act(v.name(), a.name), tr(a.label), vdisp.clone()));
            }
        }
        if model.is_none() {
            for v in self.views.iter().filter(|v| v.works_without_model()) {
                out.push((Command::View(v.name()), tr(super::sidebar::display_name(v.name())), tr(v.section().title())));
            }
            for v in self.views.iter().filter(|v| !v.works_without_model()) {
                out.push((Command::View(v.name()), tr(super::sidebar::display_name(v.name())), format!("{} · {}", tr(v.section().title()), tr(mark("Needs model")))));
            }
        } else {
            for v in self.views.iter().filter(|v| model.is_none_or(|(k, f)| super::sidebar::listed(v.as_ref(), k, f))) {
                out.push((Command::View(v.name()), tr(super::sidebar::display_name(v.name())), tr(v.section().title())));
            }
        }
        // Every action of every other listed view (ROADMAP E28: palette entries for every action).
        let here = self.views.get(self.section).map(|v| v.name());
        for v in self.views.iter().filter(|v| Some(v.name()) != here && model.is_none_or(|(k, f)| super::sidebar::listed(v.as_ref(), k, f))) {
            let vdisp = tr(super::sidebar::display_name(v.name()));
            for a in v.actions() {
                if a.read_only && a.name == "read" {
                    continue;
                }
                out.push((Command::Act(v.name(), a.name), format!("{vdisp} · {}", tr(a.label)), vdisp.clone()));
            }
        }
        if self.palette.open {
            out.extend(self.palette.plugins_cache.iter().cloned());
        } else {
            for p in crate::pro::plugins::list().into_iter().filter(|p| p.problem.is_none()) {
                for a in &p.actions {
                    out.push((Command::Plugin(p.id.clone(), a.name.clone()), format!("⧉ {}", a.label), p.name.clone()));
                }
            }
        }
        out.push((Command::Hub, tr(mark("Open from Hugging Face…")), "Hugging Face".into()));
        out.push((Command::Kaggle, tr(mark("Open from Kaggle…")), "Kaggle".into()));
        out.push((Command::TryDemo, tr(mark("Try Demo Model (Instant)")), tr(mark("Offline"))));
        let layout_lbl = if self.ctx.settings.is_advanced() {
            tr(mark("Switch to Simple layout"))
        } else {
            tr(mark("Switch to Advanced layout"))
        };
        out.push((Command::ToggleLayout, layout_lbl, shortcuts("⇧⌘A")));
        out.push((Command::Onboarding, tr(mark("Personalise workspace")), tr(mark("Setup"))));
        if let Some(rel) = self.ctx.update.visible_update(&self.ctx.settings) {
            out.push((Command::OpenUpdate, trf("Update available (v{})", &[&rel.version]), tr(mark("Update"))));
        }
        out.push((Command::CheckUpdates, tr(mark("Check for updates")), "GitHub".into()));
        out.push((Command::Import, format!("⇅ {}", tr(mark("Import…"))), shortcuts("⇧⌘I")));
        out.push((Command::Export, format!("⇅ {}", tr(mark("Export…"))), shortcuts("⇧⌘E")));
        out.push((Command::Tour, format!("▶ {}", tr(mark("Take the app tour"))), tr(mark("Tour"))));
        out.push((Command::Guide, format!("▶ {}", tr(mark("Show me what I can do on this page"))), tr(mark("Tour"))));
        out.push((Command::ReplayIntro, format!("✦ {}", tr(mark("Replay launch intro"))), "ModelDive".into()));
        out.push((Command::Film, format!("▶ {}", tr(mark("Watch the introduction film"))), "ModelDive".into()));
        if self.history.can_back() {
            out.push((Command::Back, tr(mark("Back")), shortcuts("⌘[")));
        }
        if self.history.can_forward() {
            out.push((Command::Forward, tr(mark("Forward")), shortcuts("⌘]")));
        }
        if let Some(ul) = self.undo_label() {
            out.push((Command::Undo, trf("Undo: {}", &[&ul]), shortcuts("⌘Z")));
        }
        if let Some(rl) = self.redo_label() {
            out.push((Command::Redo, trf("Redo: {}", &[&rl]), shortcuts("⇧⌘Z")));
        }
        out.push((Command::History, tr(mark("History — visited views, actions & runs")), shortcuts("⇧⌘H")));
        out
    }

    fn filter_commands(commands: &[(Command, String, String)], query: &str) -> Vec<(Command, String, String)> {
        let q = query.trim().to_lowercase();
        let rank = |text: &str| -> Option<(u8, usize, usize)> {
            if q.is_empty() {
                return Some((0, 0, 0));
            }
            let low = text.to_lowercase();
            if low == q {
                return Some((0, 0, 0));
            }
            if low.starts_with(&q) {
                return Some((1, 0, low.len().saturating_sub(q.len())));
            }
            if let Some(at) = low.find(&q) {
                return Some((2, at, low.len().saturating_sub(q.len())));
            }
            fuzzy(&q, text).map(|s| (3, s, low.len()))
        };
        let mut list: Vec<((u8, u8, usize, usize), (Command, String, String))> = commands
            .iter()
            .filter_map(|c| {
                let english = match &c.0 {
                    Command::View(n) => *n,
                    Command::Act(_, a) => a,
                    Command::Plugin(_, a) => a.as_str(),
                    Command::AskAi => "Ask AI assistant chat",
                    Command::AskView => "Ask about this view assistant explain",
                    Command::Tour => "Take the app tour walkthrough guide features motion",
                    Command::Guide => "Show me what I can do on this page help demo guide actions how",
                    Command::Onboarding => "Customise Personalise workspace modules onboarding setup beginner experience goal theme language wizard",
                    Command::ToggleLayout => "Switch Simple Advanced layout mode workspace controls",
                    Command::TryDemo => "Try Demo Model Instant offline beginner learn ai",
                    Command::CheckUpdates => "Check for updates GitHub release latest version upgrade",
                    Command::OpenUpdate => "Update ModelDive install upgrade download release new version",
                    Command::Import => "Import bundle settings notes sessions recipes model dataset bio",
                    Command::Export => "Export bundle settings notes sessions recipes report summary html json",
                    Command::ReplayIntro => "Replay launch intro splash logo animation afify",
                    Command::Film => "Watch the introduction film intro video movie what can I do overview",
                    Command::Undo => "Undo revert previous edit action",
                    Command::Redo => "Redo reapply edit action",
                    Command::History => "History visited views timeline actions log back forward",
                    _ => "",
                };
                let (tier, pos, extra) = rank(&c.1).into_iter().chain(rank(english)).min()?;
                let kind_rank = match &c.0 {
                    Command::View(_) => 0u8,
                    Command::AskAi
                    | Command::AskView
                    | Command::Hub
                    | Command::Kaggle
                    | Command::Tour
                    | Command::Guide
                    | Command::Onboarding
                    | Command::ToggleLayout
                    | Command::TryDemo
                    | Command::CheckUpdates
                    | Command::OpenUpdate
                    | Command::Import
                    | Command::Export
                    | Command::ReplayIntro
                    | Command::Film => 1,
                    Command::Back | Command::Forward | Command::Undo | Command::Redo | Command::History => 2,
                    Command::Act(_, _) => 3,
                    Command::Plugin(_, _) => 4,
                };
                Some(((tier, kind_rank, pos, extra), c.clone()))
            })
            .collect();
        list.sort_by_key(|(s, _)| *s);
        list.into_iter().map(|(_, c)| c).collect()
    }

    /// The commands matching `query`, best first (exact > prefix > substring > fuzzy, views before actions on ties).
    pub fn matching(&self, query: &str) -> Vec<(Command, String, String)> {
        let all = self.commands();
        Self::filter_commands(&all, query)
    }

    pub fn run_command(&mut self, c: Command) {
        match c {
            Command::View(name) => self.go(Target { view: name.into(), ..Default::default() }),
            Command::Act(view, action) => {
                if let Some(said) = self.act(view, action, &Json::object()) {
                    self.ctx.notify(modeldive_ui::NoticeKind::Info, said);
                } else {
                    // Action requires arguments or context: take the user directly to that view.
                    self.go(Target { view: view.into(), ..Default::default() });
                }
            }
            Command::Plugin(plugin, action) => {
                if let Some(said) = self.act("Plugins", "run", &modeldive_core::obj! { "plugin" => plugin, "action" => action }) {
                    self.ctx.notify(modeldive_ui::NoticeKind::Info, said);
                }
            }
            Command::Back => {
                self.back();
            }
            Command::Forward => {
                self.forward();
            }
            Command::Undo => {
                self.undo();
            }
            Command::Redo => {
                self.redo();
            }
            Command::History => {
                self.toggle_history_topbar();
            }
            Command::Hub => self.open_hub(""),
            Command::Kaggle => self.open_kaggle_browser(""),
            Command::AskAi => self.show_assistant(),
            Command::AskView => self.ask_about_view(),
            Command::Tour => self.open_tour(0),
            Command::Guide => super::guide::request(),
            Command::Onboarding => self.open_onboarding(),
            Command::ToggleLayout => self.set_advanced_layout(!self.ctx.settings.advanced_controls),
            Command::TryDemo => self.open_demo_model(),
            Command::CheckUpdates => {
                self.ctx.update.request_check = true;
                self.go(Target { view: "About".into(), ..Default::default() });
            }
            Command::OpenUpdate => self.open_update_modal(),
            Command::Import => {
                self.close_overlays();
                self.port.show(super::port::Tab::Import);
            }
            Command::Export => {
                self.close_overlays();
                self.port.show(super::port::Tab::Export);
            }
            Command::ReplayIntro => {
                self.close_overlays();
                self.intro.play();
            }
            Command::Film => self.play_film(),
        }
    }

    pub(crate) fn palette_frame(&mut self, ui: &mut Ui, all: Rect, allow_escape: bool) {
        if !self.palette.open {
            return;
        }
        let just_opened = std::mem::replace(&mut self.palette.just_opened, false);
        let t = ui.theme.clone();
        ui.canvas.fill_rect(all, Color::rgba(0, 0, 0, 0.28));
        if self.palette.all_cache.is_none() {
            let cmds = self.commands();
            self.palette.filtered_cache = Self::filter_commands(&cmds, &self.palette.query);
            self.palette.filtered_query = self.palette.query.clone();
            self.palette.all_cache = Some(cmds);
        }
        let w = 560.0f32.min((all.w - 40.0).max(200.0));
        let max_rows_h = ((all.h * 0.62) - 96.0).clamp(110.0f32.min((all.h * 0.5).max(80.0)), 340.0);
        let total = self.palette.filtered_cache.len();
        let list_h = (total as f32 * 34.0).min(max_rows_h);
        let confirm_h = if self.palette.confirm.is_some() { 34.0 } else { 0.0 };
        let card = Rect::new(all.x + (all.w - w) / 2.0, all.y + all.h * 0.14, w, 60.0 + list_h + confirm_h + 10.0);
        ui.exclude_from_titlebar(card);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 4.0, card.w, card.h), 12.0, Color::rgba(0, 0, 0, 0.2));
        ui.canvas.fill_round_rect(card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
        let prev_blk = ui.blocked;
        if just_opened {
            ui.blocked = Some(all);
        }
        let pid = id("palette");
        ui.state.focus = Some(pid);
        let prev_query = self.palette.query.clone();
        let enter = ui.text_field(pid, Rect::new(card.x + 12.0, card.y + 12.0, card.w - 24.0, 38.0), &mut self.palette.query, &tr("Go to a view or run an action…"));
        let mut cursor_moved = false;
        if self.palette.query != prev_query {
            self.palette.confirm = None;
            self.palette.cursor = 0;
            cursor_moved = true;
            if let Some(cmds) = self.palette.all_cache.as_deref() {
                self.palette.filtered_cache = Self::filter_commands(cmds, &self.palette.query);
                self.palette.filtered_query = self.palette.query.clone();
            }
        }
        let total = self.palette.filtered_cache.len();
        if total == 0 {
            self.palette.cursor = 0;
        } else {
            if ui.input.key(Key::Down) {
                self.palette.cursor = (self.palette.cursor + 1).min(total - 1);
                self.palette.confirm = None;
                cursor_moved = true;
            }
            if ui.input.key(Key::Up) {
                self.palette.cursor = self.palette.cursor.saturating_sub(1);
                self.palette.confirm = None;
                cursor_moved = true;
            }
            self.palette.cursor = self.palette.cursor.min(total - 1);
        }
        let list_r = Rect::new(card.x + 8.0, card.y + 58.0, card.w - 16.0, list_h.max(0.0));
        let list_id = id("palette-list");
        // Keep the keyboard-selected row visible inside the scrollable viewport.
        if cursor_moved && list_r.h > 0.0 {
            let row_top = self.palette.cursor as f32 * 34.0;
            let row_bot = row_top + 34.0;
            let cur = ui.state.scroll.entry(list_id).or_insert((0.0, 0.0));
            if row_top < cur.1 {
                cur.1 = row_top;
            } else if row_bot > cur.1 + list_r.h {
                cur.1 = (row_bot - list_r.h).max(0.0);
            }
            let sy = cur.1;
            ui.state.scroll_target.entry(list_id).or_insert((0.0, sy)).1 = sy;
        }
        let mut chosen: Option<(Command, String)> = None;
        let cursor = self.palette.cursor;
        let vis_top = list_r.y - 34.0;
        let vis_bot = list_r.bottom() + 34.0;
        ui.scroll(list_id, list_r, |ui, area| {
            for (i, (c, label, detail)) in self.palette.filtered_cache.iter().enumerate() {
                let y = area.y + i as f32 * 34.0;
                if y + 32.0 < vis_top || y > vis_bot {
                    continue;
                }
                let row = Rect::new(area.x, y, area.w, 32.0);
                let on = i == cursor;
                let hov = ui.hover(row);
                if on || hov {
                    ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(if on { 0.16 } else { 0.08 }));
                }
                if hov {
                    ui.set_cursor(modeldive_ui::Cursor::Hand);
                }
                let dw = (ui.text_width(detail, 11.5, Font::Regular) + 4.0).min(row.w * 0.36);
                let lw = (row.w - dw - 28.0).max(60.0);
                let lr = ui.at(row, 12.0, lw, row.y, row.h);
                ui.canvas.push_clip(lr);
                ui.label(lr, label, 13.5, if on { Font::Medium } else { Font::Regular }, t.ink);
                ui.canvas.pop_clip();
                let dr = ui.at(row, row.w - dw - 12.0, dw, row.y, row.h);
                ui.canvas.push_clip(dr);
                ui.label_right(dr, detail, 11.5, Font::Regular, t.muted);
                ui.canvas.pop_clip();
                if ui.clicked(row) {
                    chosen = Some((c.clone(), label.clone()));
                }
            }
            self.palette.filtered_cache.len() as f32 * 34.0
        });
        ui.blocked = prev_blk;
        if let Some((_, ref lbl)) = self.palette.confirm {
            let cr = Rect::new(card.x + 12.0, list_r.bottom() + 4.0, card.w - 24.0, 28.0);
            ui.canvas.fill_round_rect(cr, 6.0, t.warning.with_alpha(0.16));
            ui.label_center(cr, &trf("Press Enter again to confirm: {}", &[lbl]), 12.0, Font::Medium, t.warning);
        }
        if enter {
            if let Some((c, label, _)) = self.palette.filtered_cache.get(self.palette.cursor) {
                chosen = Some((c.clone(), label.clone()));
            }
        }
        let mut run = None;
        if let Some((cmd, lbl)) = chosen {
            if is_destructive(&cmd) {
                if self.palette.confirm.as_ref().is_some_and(|(prev, _)| *prev == cmd) {
                    self.palette.confirm = None;
                    run = Some(cmd);
                } else {
                    self.palette.confirm = Some((cmd, lbl));
                }
            } else {
                run = Some(cmd);
            }
        }
        let outside = !just_opened && ui.input.pressed && !ui.hover(card);
        if run.is_some() || (allow_escape && ui.input.key(Key::Escape)) || outside {
            self.palette.open = false;
            self.palette.just_opened = false;
            self.palette.confirm = None;
            self.palette.all_cache = None;
            ui.state.focus = None;
        }
        if let Some(c) = run {
            self.run_command(c);
        }
    }
}

#[cfg(test)]
mod tool_tests {
    use super::*;

    /// The tool that does what a palette command does, for the assistant and MCP. Written as a
    /// whole `match`, so a new command does not compile until someone answers for it here.
    fn tool(c: &Command) -> Option<&'static str> {
        Some(match c {
            // Views and their actions are in the catalog by themselves (`actions_audit`).
            Command::View(_) | Command::Act(..) => "views.open",
            Command::Plugin(..) => return None,
            Command::Back => "history.back",
            Command::Forward => "history.forward",
            Command::Hub => "models.ready",
            Command::Kaggle => "kaggle.open",
            Command::AskAi | Command::AskView => "assistant.open",
            Command::Tour | Command::Guide | Command::Onboarding => "app.tour",
            Command::TryDemo => "model.example",
            Command::Film => "app.film",
            // The window's own: what the user undoes, looks up or replaces stays in their hands.
            Command::Undo | Command::Redo | Command::History | Command::ToggleLayout | Command::CheckUpdates | Command::OpenUpdate | Command::Import | Command::Export | Command::ReplayIntro => return None,
        })
    }

    #[test]
    fn every_command_has_its_tool() {
        let studio = Studio::new(None);
        let caps: Vec<String> = studio.capabilities().into_iter().map(|c| c.name).collect();
        for (c, label, _) in studio.commands() {
            if let Some(t) = tool(&c) {
                assert!(caps.iter().any(|n| n == t), "{label}: the assistant and MCP have no {t}");
            }
        }
        for t in ["models.ready", "models.use", "models.download", "learn.why", "app.film", "app.tour"] {
            assert!(caps.iter().any(|n| n == t), "no {t}");
        }
    }
}
