//! The command palette (⌘K): every view that applies to the open model, every action of every
//! listed view (the current view's first), every plugin action, and back / forward, matched loosely as you type, in
//! the user's language. ↑ ↓ choose, Return runs, Escape closes.

use crate::lang::{mark, tr};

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
}

impl Palette {
    pub fn toggle(&mut self, ui: &mut Ui) {
        self.open = !self.open;
        self.query.clear();
        self.cursor = 0;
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

/// One line of the palette.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    View(&'static str),
    Act(&'static str, &'static str),
    /// A plugin action: (plugin id, action name).
    Plugin(String, String),
    Back,
    Forward,
    Hub,
    Kaggle,
    AskAi,
    AskView,
    Tour,
    Import,
    Export,
    ReplayIntro,
}

impl Studio {
    /// Everything the palette offers now, with the words shown: (command, label, detail).
    pub fn commands(&self) -> Vec<(Command, String, String)> {
        let mut out = Vec::new();
        let model = self.ctx.model.as_ref().map(|m| (m.kind, m.family.family));
        out.push((Command::AskAi, format!("✦ {}", tr(mark("Ask AI"))), "⌘J".into()));
        if model.is_some() {
            out.push((Command::AskView, format!("✦ {}", tr(mark("Ask about this view"))), tr(self.current())));
        }
        if let Some(v) = self.views.get(self.section) {
            for a in v.actions() {
                out.push((Command::Act(v.name(), a.name), tr(a.label), tr(v.name())));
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
            for a in v.actions() {
                if a.read_only && a.name == "read" {
                    continue;
                }
                out.push((Command::Act(v.name(), a.name), format!("{} · {}", tr(v.name()), tr(a.label)), tr(v.name())));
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
        out.push((Command::Import, format!("⇅ {}", tr(mark("Import…"))), "⇧⌘I".into()));
        out.push((Command::Export, format!("⇅ {}", tr(mark("Export…"))), "⇧⌘E".into()));
        out.push((Command::Tour, format!("▶ {}", tr(mark("Take the app tour"))), tr(mark("Tour"))));
        out.push((Command::ReplayIntro, format!("✦ {}", tr(mark("Replay launch intro"))), "ModelDive".into()));
        if self.history.can_back() {
            out.push((Command::Back, tr(mark("Back")), "⌘[".into()));
        }
        if self.history.can_forward() {
            out.push((Command::Forward, tr(mark("Forward")), "⌘]".into()));
        }
        out
    }

    /// The commands matching `query`, best first (exact > prefix > substring > fuzzy, views before actions on ties).
    pub fn matching(&self, query: &str) -> Vec<(Command, String, String)> {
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
        let mut list: Vec<((u8, u8, usize, usize), (Command, String, String))> = self
            .commands()
            .into_iter()
            .filter_map(|c| {
                let english = match &c.0 {
                    Command::View(n) => *n,
                    Command::Act(_, a) => a,
                    Command::Plugin(_, a) => a.as_str(),
                    Command::AskAi => "Ask AI assistant chat",
                    Command::AskView => "Ask about this view assistant explain",
                    Command::Tour => "Take the app tour walkthrough guide features motion",
                    Command::Import => "Import bundle settings notes sessions recipes model dataset bio",
                    Command::Export => "Export bundle settings notes sessions recipes report summary html json",
                    Command::ReplayIntro => "Replay launch intro splash logo animation afify",
                    _ => "",
                };
                let (tier, pos, extra) = rank(&c.1).into_iter().chain(rank(english)).min()?;
                let kind_rank = match &c.0 {
                    Command::View(_) => 0u8,
                    Command::AskAi | Command::AskView | Command::Hub | Command::Kaggle | Command::Tour | Command::Import | Command::Export | Command::ReplayIntro => 1,
                    Command::Back | Command::Forward => 2,
                    Command::Act(_, _) => 3,
                    Command::Plugin(_, _) => 4,
                };
                Some(((tier, kind_rank, pos, extra), c))
            })
            .collect();
        list.sort_by_key(|(s, _)| *s);
        list.into_iter().map(|(_, c)| c).collect()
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
            Command::Hub => self.open_hub(""),
            Command::Kaggle => self.open_kaggle_browser(""),
            Command::AskAi => self.ctx.settings.assistant_open = true,
            Command::AskView => self.ask_about_view(),
            Command::Tour => self.open_tour(0),
            Command::Import => self.port.show(super::port::Tab::Import),
            Command::Export => self.port.show(super::port::Tab::Export),
            Command::ReplayIntro => self.intro.play(),
        }
    }

    pub(crate) fn palette_frame(&mut self, ui: &mut Ui, all: Rect) {
        if !self.palette.open {
            return;
        }
        let t = ui.theme.clone();
        ui.canvas.fill_rect(all, Color::rgba(0, 0, 0, 0.28));
        let w = 560.0f32.min(all.w - 40.0);
        let card = Rect::new(all.x + (all.w - w) / 2.0, all.y + all.h * 0.14, w, 0.0);
        let list = self.matching(&self.palette.query.clone());
        let shown = list.len().min(10);
        let card = Rect::new(card.x, card.y, card.w, 60.0 + shown as f32 * 34.0 + 10.0);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 4.0, card.w, card.h), 12.0, Color::rgba(0, 0, 0, 0.2));
        ui.canvas.fill_round_rect(card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);
        let pid = id("palette");
        ui.state.focus = Some(pid);
        let enter = ui.text_field(pid, Rect::new(card.x + 12.0, card.y + 12.0, card.w - 24.0, 38.0), &mut self.palette.query, &tr("Go to a view or run an action…"));
        if shown == 0 {
            self.palette.cursor = 0;
        } else {
            if ui.input.key(Key::Down) {
                self.palette.cursor = (self.palette.cursor + 1).min(shown - 1);
            }
            if ui.input.key(Key::Up) {
                self.palette.cursor = self.palette.cursor.saturating_sub(1);
            }
            self.palette.cursor = self.palette.cursor.min(shown - 1);
        }
        let mut run = None;
        for (i, (c, label, detail)) in list.iter().take(shown).enumerate() {
            let row = Rect::new(card.x + 8.0, card.y + 58.0 + i as f32 * 34.0, card.w - 16.0, 32.0);
            let on = i == self.palette.cursor;
            if on || ui.hover(row) {
                ui.canvas.fill_round_rect(row, 6.0, t.series.with_alpha(if on { 0.16 } else { 0.08 }));
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            ui.label(ui.at(row, 12.0, row.w * 0.65, row.y, row.h), label, 13.5, if on { Font::Medium } else { Font::Regular }, t.ink);
            let dw = ui.text_width(detail, 11.5, Font::Regular) + 4.0;
            ui.label(ui.at(row, row.w - dw - 12.0, dw, row.y, row.h), detail, 11.5, Font::Regular, t.muted);
            if ui.clicked(row) {
                run = Some(c.clone());
            }
        }
        if enter {
            run = list.get(self.palette.cursor).map(|c| c.0.clone());
        }
        let outside = ui.input.pressed && !ui.hover(card);
        if run.is_some() || ui.input.key(Key::Escape) || outside {
            self.palette.open = false;
            ui.state.focus = None;
        }
        if let Some(c) = run {
            self.run_command(c);
        }
    }
}
