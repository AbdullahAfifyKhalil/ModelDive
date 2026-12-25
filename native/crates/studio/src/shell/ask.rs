//! The shell's side of the assistant: toggling it, the first-run welcome, "Ask AI" about the
//! view on screen, the way to the key in Settings, and the button that shows its state (closed,
//! open, thinking, needs setup), used by the top bar, the sidebar and the welcome page.

use crate::lang::{tr, trf};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use crate::assistant::{self, suggest};
use crate::workspace::Target;
use crate::{ModelKind, Studio};

/// The assistant's state as its buttons show it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Look {
    Closed,
    Open,
    Thinking,
    NeedsSetup,
}

impl Studio {
    pub fn toggle_assistant(&mut self) {
        if self.assistant_waits {
            self.show_assistant();
        } else {
            self.ctx.settings.assistant_open = !self.ctx.settings.assistant_open;
            self.assistant_called = true;
        }
    }

    /// Open the panel because the user asked for it: in a narrow window it may cover the view.
    pub fn show_assistant(&mut self) {
        self.ctx.settings.assistant_open = true;
        self.assistant_called = true;
        self.assistant_waits = false;
    }

    /// On the first model ever opened, the panel opens by itself once, with its welcome.
    /// `MODELDIVE_FIRST_RUN=0` skips it (the `snapshot` command sets that unless it is given,
    /// so every other picture and bench stays as it was).
    pub(crate) fn first_run(&mut self) {
        if self.ctx.settings.assistant_welcomed || self.ctx.model.is_none() || self.headless {
            return;
        }
        let asked = std::env::var("MODELDIVE_FIRST_RUN").ok();
        if asked.as_deref() == Some("0") || (self.in_snapshot && asked.is_none()) {
            return;
        }
        self.ctx.settings.assistant_welcomed = true;
        self.show_assistant();
        self.assistant.welcome = true;
    }

    /// "Ask AI" about the view on screen: the panel opens with the view's context attached and
    /// a question to edit.
    pub fn ask_about_view(&mut self) {
        let view = self.current();
        let context = self.view_context(view);
        let name = crate::lang::tr_dyn(crate::shell::sidebar::display_name(view));
        let attach = (!context.is_empty()).then(|| (trf("{} view", &[&name]), context));
        self.ctx.ask_draft = Some((trf("Explain what the {} view is showing me.", &[&name]), attach));
    }

    /// Settings → Assistant, where keys are entered.
    pub fn open_key_settings(&mut self) {
        let _ = self.act("Settings", "section", &obj! { "section" => "assistant" });
        self.go(Target { view: "Settings".into(), ..Default::default() });
    }

    /// What the panel is told about the app this frame.
    pub(crate) fn assistant_info(&self) -> assistant::Info {
        let model = self.ctx.model.as_ref();
        let here = suggest::Here { model: model.map(|m| m.kind), view: self.current().to_string(), layer: self.ctx.ws.layer.unwrap_or(0), head: self.ctx.ws.head.unwrap_or(0) };
        let local_chat = model.is_some_and(|m| (m.kind == ModelKind::TextGeneration || m.vlm_model) && chat_capable(&m.path));
        assistant::Info { here, local_chat }
    }

    /// The state the assistant's buttons show.
    pub(crate) fn assistant_look(&mut self, now: f64) -> Look {
        let local_chat = self.assistant_info().local_chat;
        if self.assistant.busy() {
            Look::Thinking
        } else if self.assistant.needs_setup(&self.ctx.settings, now, local_chat).0 {
            Look::NeedsSetup
        } else if self.ctx.settings.assistant_open && !self.assistant_waits {
            Look::Open
        } else {
            Look::Closed
        }
    }

    /// Send a question now (with an attachment), as a suggestion click does.
    pub fn assistant_send(&mut self, q: &str, attach: Option<(String, String)>) {
        self.assistant.prefill(q, attach);
        let snap = self.snapshot();
        let settings = self.ctx.settings.clone();
        self.assistant.send_now(&settings, snap);
    }

    /// The `assistant.state` capability: panel, provider, conversation.
    pub fn assistant_state(&mut self) -> Json {
        let look = self.assistant_look(0.0);
        let p = self.ctx.settings.provider().clone();
        let mut j = self.assistant.state_json();
        j.insert("open", self.ctx.settings.assistant_open);
        j.insert("kind", p.kind.name());
        j.insert("look", format!("{look:?}"));
        j.insert("provider", p.name.clone());
        j.insert("model", p.model.clone());
        j.insert("width", self.ctx.settings.assistant_width as i64);
        j.insert("welcomed", self.ctx.settings.assistant_welcomed);
        j
    }
}

/// Draw a crisp 4-point sparkle glyph centered at `(cx, cy)` with radius `rad`.
fn draw_sparkle(ui: &mut Ui, cx: f32, cy: f32, rad: f32, col: Color) {
    let inner = rad * 0.28;
    let pts = [
        (cx, cy - rad),
        (cx + inner, cy - inner),
        (cx + rad, cy),
        (cx + inner, cy + inner),
        (cx, cy + rad),
        (cx - inner, cy + inner),
        (cx - rad, cy),
        (cx - inner, cy - inner),
    ];
    for i in 0..8 {
        ui.canvas.fill_triangle([(cx, cy), pts[i], pts[(i + 1) % 8]], col);
    }
}

/// An "Ask AI" pill button in the accent colour, showing the assistant's state: a filled pill when
/// open, a subtle pulsing inline dot while thinking, or a quiet inline amber dot when setup is
/// needed. Returns true on click.
pub fn ask_button(ui: &mut Ui, r: Rect, look: Look, label: &str, tip: &str) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(r);
    let filled = matches!(look, Look::Open | Look::Thinking);
    let rad = 8.0;
    if filled {
        ui.canvas.fill_round_rect(r, rad, t.series);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(r, rad, 1.0, t.series_strong);
        }
    } else {
        let bg = if hover { t.series.with_alpha(if t.dark { 0.22 } else { 0.16 }) } else { t.series.with_alpha(if t.dark { 0.13 } else { 0.09 }) };
        ui.canvas.fill_round_rect(r, rad, bg);
        if t.high_contrast {
            ui.canvas.stroke_round_rect(r, rad, 1.0, t.series);
        }
    }
    let ink = if filled { Color::WHITE } else { t.series_strong };
    let has_dot = matches!(look, Look::Thinking | Look::NeedsSetup);
    let icon_w = 12.0;
    let gap = 6.0;
    let dot_space = if has_dot { 12.0 } else { 0.0 };
    let txt_w = ui.text_width(label, 12.5, Font::Medium);
    let content_w = icon_w + gap + txt_w + dot_space;
    let start_dx = ((r.w - content_w) * 0.5).max(8.0);
    let icon_r = ui.at(r, start_dx, icon_w, r.y + (r.h - icon_w) * 0.5, icon_w);
    draw_sparkle(ui, icon_r.x + icon_r.w * 0.5, icon_r.y + icon_r.h * 0.5, 5.2, ink);
    ui.label(ui.at(r, start_dx + icon_w + gap, txt_w + 4.0, r.y, r.h), label, 12.5, Font::Medium, ink);

    if has_dot {
        let dot_r = ui.at(r, start_dx + icon_w + gap + txt_w + 5.0, 6.0, r.y + (r.h - 6.0) * 0.5, 6.0);
        let dcx = dot_r.x + 3.0;
        let dcy = dot_r.y + 3.0;
        match look {
            Look::Thinking => {
                if ui.state.reduced_motion {
                    ui.canvas.fill_circle(dcx, dcy, 3.0, Color::WHITE.with_alpha(0.85));
                } else {
                    let k = (ui.input.time * 3.2).sin() as f32 * 0.5 + 0.5;
                    ui.canvas.fill_circle(dcx, dcy, 2.2 + k * 1.4, Color::WHITE.with_alpha(0.55 + 0.45 * k));
                    ui.state.animating = true;
                }
            }
            Look::NeedsSetup => {
                ui.canvas.fill_circle(dcx, dcy, 3.2, t.warning.with_alpha(0.24));
                ui.canvas.fill_circle(dcx, dcy, 2.3, t.warning);
            }
            _ => {}
        }
    }
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    ui.tooltip(r, tip.to_string());
    ui.clicked(r) | ui.a11y_control(modeldive_ui::a11y::Role::Button, r, label, matches!(look, Look::Open))
}

/// Its tooltip for a state.
pub fn ask_tip(look: Look) -> String {
    let raw = match look {
        Look::Closed => tr("Ask AI about the model and this screen (⌘J)"),
        Look::Open => tr("Hide the assistant (⌘J)"),
        Look::Thinking => tr("The assistant is working… (⌘J)"),
        Look::NeedsSetup => tr("The assistant needs an API key or the open model (⌘J)"),
    };
    crate::lang::shortcuts(&raw)
}

/// Where the assistant's buttons and the panel's parts were drawn last, in points (scripted
/// flows click them): `{name: [x, y, w, h]}`.
pub fn rects_json() -> Json {
    let mut j = Json::object();
    let mut put = |n: &str, r: Rect| j.insert(n, Json::Array(vec![Json::from(r.x as f64), Json::from(r.y as f64), Json::from(r.w as f64), Json::from(r.h as f64)]));
    if let Some(r) = super::topbar::ask_rect() {
        put("topbar_ask", r);
    }
    if let Some(r) = crate::components::header::ask_rect() {
        put("header_ask", r);
    }
    let (failed, why) = super::statusbar::failure_rects();
    if let Some(r) = failed {
        put("jobs_failed", r);
    }
    if let Some(r) = why {
        put("job_ask_why", r);
    }
    for (n, r) in crate::components::table::first_rows() {
        put(&format!("row0:{n}"), r);
    }
    for (n, r) in crate::components::client_tokens::sheet_rects() {
        put(n, r);
    }
    for (n, r) in assistant::panel_rects() {
        put(n, r);
    }
    j
}

/// `local_tools::chat_capable`, remembered for the open model's path (asked every frame).
fn chat_capable(path: &std::path::Path) -> bool {
    thread_local! {
        static LAST: std::cell::RefCell<Option<(std::path::PathBuf, bool)>> = const { std::cell::RefCell::new(None) };
    }
    LAST.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((p, v)) = c.as_ref().filter(|(p, _)| p == path) {
            let _ = p;
            return *v;
        }
        let v = assistant::local_tools::chat_capable(path);
        *c = Some((path.to_path_buf(), v));
        v
    })
}
