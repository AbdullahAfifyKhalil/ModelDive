//! The assistant's side panel: header (provider and model, quick switch, new chat, close), the
//! setup card when no provider can answer yet, the welcome and suggested questions, the
//! conversation with each tool call as a step, the attachment chip and the input. Its edge can
//! be dragged; the width is remembered.


use modeldive_ui::a11y::Role;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{connect, markdown, steps, suggest, Assistant, Snapshot, Turn, ATTACHED};
use crate::lang::{tr, tr_dyn, trf};
use crate::settings::{ApiKind, Settings, HF_PROVIDER};

/// What the shell tells the panel about the app.
pub struct Info {
    pub here: suggest::Here,
    /// The open model can answer (a chat-capable model with its engine loaded or loadable).
    pub local_chat: bool,
}

/// What the panel asks the shell to do.
#[derive(Debug, Clone, PartialEq)]
pub enum PanelAction {
    /// Settings → Assistant, on the key field.
    AddKey,
    /// Go to a view (a step's "Open" link).
    Go(String),
    Close,
}

/// The rows the panel lays out, for tests and scripted flows (name, rect).
pub fn rects() -> Vec<(&'static str, Rect)> {
    RECTS.with(|r| r.borrow().clone())
}

thread_local! {
    static RECTS: std::cell::RefCell<Vec<(&'static str, Rect)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn note(name: &'static str, r: Rect) {
    RECTS.with(|v| {
        let mut v = v.borrow_mut();
        v.retain(|(n, _)| *n != name);
        v.push((name, r));
    });
}

/// Split a sent question into what the user typed and the attachment's label.
fn split_attached(text: &str) -> (&str, Option<&str>) {
    match text.split_once(ATTACHED) {
        Some((q, rest)) => (q, Some(rest.split_once(']').map(|x| x.0).unwrap_or(rest))),
        None => (text, None),
    }
}

impl Assistant {
    /// Draw the panel. Tool calls go to the app through the capability catalog.
    pub fn draw(&mut self, ui: &mut Ui, r: Rect, settings: &mut Settings, info: &Info, snap: &dyn Fn(&mut Settings) -> Snapshot) -> Vec<PanelAction> {
        let mut actions = Vec::new();
        self.maybe_load_env_image();
        let calls = self.pump();
        if !calls.is_empty() {
            self.take_calls(calls, settings, snap);
        }
        let t = ui.theme.clone();
        let rtl = ui.state.rtl;
        ui.canvas.fill_rect(r, t.surface);
        // The edge that faces the views: a thin line, and a handle to drag the width.
        let edge_x = if rtl { r.right() - 1.0 } else { r.x };
        let handle = Rect::new(edge_x - 3.0, r.y, 7.0, r.h);
        note("resize", Rect::new(handle.x, r.y + r.h * 0.4, handle.w, 40.0));
        let hot = ui.hover(handle) || self.resizing;
        ui.canvas.fill_rect(Rect::new(edge_x - if hot { 1.0 } else { 0.0 }, r.y, if hot { 3.0 } else { 1.0 }, r.h), if hot { t.series } else { t.border });
        if hot {
            ui.set_cursor(Cursor::ResizeH);
        }
        if ui.input.pressed && ui.hover(handle) {
            self.resizing = true;
        }
        if self.resizing {
            if ui.input.down {
                let (cw, _) = ui.canvas.size();
                let w = if rtl { ui.input.mouse.0 } else { cw - ui.input.mouse.0 };
                settings.assistant_width = (w.round() as usize).clamp(320, 760);
            } else {
                self.resizing = false;
            }
            ui.state.animating = true;
        }
        let inner = r.pad(14.0, 12.0, 14.0, 12.0);

        // Header: title, new chat, close; then the provider (quick switch) and its model.
        let new_chat = tr("New chat");
        let nw = ui.button_width(&new_chat).max(74.0);
        ui.label(ui.at(inner, 0.0, inner.w - nw - 44.0, inner.y, 24.0), &format!("✦ {}", tr("Assistant")), 15.0, Font::Bold, t.series_strong);
        if ui.button(ui.at(inner, inner.w - nw - 36.0, nw, inner.y, 26.0), &new_chat, ButtonKind::Ghost) {
            self.clear();
        }
        let close = ui.at(inner, inner.w - 28.0, 28.0, inner.y, 26.0);
        if ui.button(close, "✕", ButtonKind::Ghost) {
            actions.push(PanelAction::Close);
        }
        ui.tooltip(close, crate::lang::shortcuts(&tr("Hide the assistant (⌘J)")));
        // Command-line tools that are not on this computer would only make the list long.
        let listed: Vec<usize> = settings.providers.iter().enumerate().filter(|(i, p)| *i == settings.provider || super::cli::tool_of(p).is_none() || super::cli::ready(p) == Some(true)).map(|x| x.0).collect();
        let names: Vec<String> = listed.iter().map(|i| tr_dyn(&settings.providers[*i].name)).collect();
        let pr = Rect::new(inner.x, inner.y + 32.0, inner.w, 30.0);
        if let Some(i) = ui.dropdown(id("assistant-provider"), pr, &names, listed.iter().position(|i| *i == settings.provider).unwrap_or(0)) {
            settings.provider = listed[i];
            self.key_draft.clear();
            self.setup = None;
        }
        let provider = settings.provider().clone();
        let (needs_setup, has_hf) = self.needs_setup(settings, ui.input.time, info.local_chat);
        let mut y = pr.bottom() + 8.0;
        if provider.kind != ApiKind::Local {
            let mut model = provider.model.clone();
            let label = tr("model");
            let lw = ui.text_width(&label, 12.0, Font::Regular) + 12.0;
            ui.label(ui.at(inner, 0.0, lw, y, 28.0), &label, 12.0, Font::Regular, t.muted);
            if ui.text_field(id("assistant-model"), ui.at(inner, lw, inner.w - lw, y, 28.0), &mut model, &if provider.kind == ApiKind::Cli { tr("the tool's own choice") } else { tr("model name, e.g. from the provider's list") }) || model != provider.model {
                if let Some(p) = settings.providers.get_mut(settings.provider) {
                    p.model = model;
                }
            }
            y += 34.0;
        } else {
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr("Answers come from the open model, on this computer."), 12.0, Font::Regular, t.muted);
            y += 24.0;
        }
        ui.divider_h(r.x, r.right(), y);

        // Suggestions follow the model and the view.
        if self.suggested.as_ref().is_none_or(|(h, _)| *h != info.here) {
            self.suggested = Some((info.here.clone(), suggest::suggestions(&info.here)));
        }
        let suggestions = self.suggested.as_ref().map(|s| s.1.clone()).unwrap_or_default();
        let offers = if self.history.is_empty() { suggest::offers(&info.here) } else { Vec::new() };

        // Conversation.
        let attach_chip_h = if self.attached.is_some() { 28.0 } else { 0.0 };
        let img_chip_h = (self.images.len().min(3) as f32) * 34.0;
        let bottom_h = 110.0 + attach_chip_h + img_chip_h;
        let (input_r, conv) = Rect::new(inner.x, y + 6.0, inner.w, inner.bottom() - y - 6.0).take_bottom(bottom_h);
        let wid = id("assistant-conv");
        if self.follow && (self.worker.is_some() || !self.partial.is_empty()) {
            ui.scroll_to_bottom(wid);
        }
        // A new error is written under what the panel shows: bring it into sight once.
        if self.error != self.error_seen.0 {
            self.error_seen = (self.error.clone(), if self.error.is_some() { 3 } else { 0 });
        }
        if self.error_seen.1 > 0 {
            self.error_seen.1 -= 1;
            ui.scroll_to_bottom(wid);
            ui.wake_in(0.02);
        }
        // Held for the user's yes: no spinner (nothing runs until they answer).
        let working = self.worker.is_some() && self.confirming.is_none();
        let empty = self.history.is_empty() && self.partial.is_empty() && !working;
        let mut picked: Option<String> = None;
        let mut toggle: Option<String> = None;
        let mut go: Option<String> = None;
        let mut copy: Option<String> = None;
        let mut retry = false;
        let mut confirm_pick: Option<&'static str> = None;
        let mut setup_pick: Option<usize> = None;
        let mut connect_pick: Option<connect::Pick> = None;
        let mut add_key = false;
        let mut save_key = false;
        let mut dismiss_notice = false;
        let local_index = settings.providers.iter().position(|p| p.kind == ApiKind::Local);
        let hf_index = settings.providers.iter().position(|p| p.name == HF_PROVIDER);
        let mut key_draft = std::mem::take(&mut self.key_draft);
        let mut checks = std::mem::take(&mut self.checks);
        let shared: &Settings = settings;
        let me = &*self;
        ui.scroll(wid, conv, |ui, area| {
            let mut y = area.y + 4.0;
            let w = area.w - 8.0;
            // The scroll bar's side is kept free (the left one in Arabic).
            let x = ui.at(area, 0.0, w, area.y, 1.0).x;
            let can_do = |ui: &mut Ui, y: &mut f32| {
                for s in suggest::CAN_DO {
                    ui.label(ui.at(Rect::new(x, *y, w, 19.0), 2.0, 12.0, *y, 19.0), "•", 13.0, Font::Regular, t.series_strong);
                    *y += ui.paragraph(ui.at(Rect::new(x, *y, w, 60.0), 16.0, w - 16.0, *y, 60.0), &tr(s), 12.5, Font::Regular, t.ink2).max(18.0) + 2.0;
                }
                *y += 10.0;
            };
            // In a short window the ways to connect come first, what it can do after them.
            let short = conv.h < 330.0;
            if empty {
                ui.label(Rect::new(x, y, w, 22.0), &if me.welcome || needs_setup { tr("Hello! I can work this app for you.") } else { tr("What shall we do?") }, 15.0, Font::Bold, t.ink);
                y += 28.0;
                if needs_setup && !short {
                    can_do(ui, &mut y);
                }
            }
            if needs_setup {
                let head = |ui: &mut Ui, y: &mut f32, s: &str| {
                    ui.label(Rect::new(x, *y, w, 20.0), s, 13.0, Font::Bold, t.ink);
                    *y += 26.0;
                };
                let top = y;
                head(ui, &mut y, &tr("Connect an AI to start"));
                let (h, pick) = connect::rows(ui, Rect::new(x, y, w, 0.0), shared, &mut checks, connect::Style::Use, None, &mut |k, r| note(["connect0", "connect1", "connect2", "connect3"][k.min(3)], r));
                connect_pick = pick;
                y += h + 6.0;
                head(ui, &mut y, &tr("Or paste an API key"));
                let save_l = tr("Save");
                let sw = ui.button_width(&save_l).max(60.0);
                let line = Rect::new(x, y, w, 30.0);
                let entered = ui.secret_field(id("assistant-key"), ui.at(line, 0.0, (w - sw - 6.0).max(60.0), y, 30.0), &mut key_draft, &tr("paste the key"));
                if (ui.button(ui.at(line, w - sw, sw, y, 30.0), &save_l, ButtonKind::Primary) || entered) && !key_draft.trim().is_empty() {
                    save_key = true;
                }
                y += 36.0;
                let hint = match crate::settings::provider_for_key(&key_draft) {
                    Some(n) => trf("This is a key for {}.", &[&tr_dyn(n)]),
                    None if key_draft.trim().is_empty() || !provider.needs_key => tr("The service is found from the key when its beginning says so."),
                    None => trf("It will be kept for {}. Choose another service at the top if that is wrong.", &[&tr_dyn(&provider.name)]),
                };
                y += ui.paragraph(Rect::new(x, y, w, 60.0), &hint, 11.0, Font::Regular, t.muted) + 8.0;
                // Other ways, packed into rows that fit.
                let mut more: Vec<(String, u8)> = Vec::new();
                if info.local_chat {
                    more.push((tr("Use the open model"), 1));
                }
                if has_hf {
                    more.push((tr("Use a hosted Hugging Face model"), 2));
                }
                more.push((tr("All choices in Settings"), 0));
                let mut bx = 0.0;
                for (label, what) in &more {
                    let bw = (ui.button_width(label) + 4.0).min(w);
                    if bx > 0.0 && bx + bw > w {
                        bx = 0.0;
                        y += 34.0;
                    }
                    let b = ui.at(line, bx, bw, y, 28.0);
                    note(["setup_key", "setup_local", "setup_hf"][*what as usize], b);
                    if ui.button(b, label, if *what == 0 { ButtonKind::Ghost } else { ButtonKind::Normal }) {
                        match what {
                            0 => add_key = true,
                            1 => setup_pick = local_index,
                            _ => setup_pick = hf_index,
                        }
                    }
                    bx += bw + 6.0;
                }
                y += 36.0;
                y += ui.paragraph(Rect::new(x, y, w, 80.0), &tr("When you ask, your question and what is on screen go to the service you chose. The open model, Ollama and LM Studio answer on this computer."), 11.0, Font::Regular, t.muted) + 14.0;
                note("setup", Rect::new(x, top, w, y - top));
                if empty && short {
                    can_do(ui, &mut y);
                }
            }
            if empty && !needs_setup {
                let mut offer = |ui: &mut Ui, y: &mut f32, title: Option<&str>, s: &str, name: &'static str| {
                    let th = if title.is_some() { 19.0 } else { 0.0 };
                    let (size, ink) = if title.is_some() { (11.5, t.muted) } else { (12.5, t.ink) };
                    let h = ui.paragraph_height(w - 22.0, s, size, Font::Regular).max(16.0) + 16.0 + th;
                    let row = Rect::new(x, *y, w, h);
                    let hover = ui.hover(row);
                    ui.canvas.fill_round_rect(row, 8.0, if hover { t.wash.mix(t.series, 0.12) } else { t.wash });
                    if let Some(title) = title {
                        ui.label(Rect::new(row.x + 11.0, row.y + 7.0, row.w - 22.0, 18.0), title, 12.5, Font::Bold, t.ink);
                    }
                    ui.paragraph(Rect::new(row.x + 11.0, row.y + 8.0 + th, row.w - 22.0, h), s, size, Font::Regular, ink);
                    note(name, row);
                    if hover {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(row) | ui.a11y_control(Role::Button, row, title.unwrap_or(s), false) {
                        picked = Some(s.to_string());
                    }
                    *y += h + 6.0;
                };
                for (k, (title, s)) in offers.iter().enumerate() {
                    offer(ui, &mut y, Some(title), s, ["offer0", "offer1", "offer2", "offer3", "offer4"][k.min(4)]);
                }
                y += 8.0;
                ui.label(Rect::new(x, y, w, 16.0), &tr("Try asking").to_uppercase(), 10.5, Font::Bold, t.muted);
                y += 22.0;
                for (k, s) in suggestions.iter().enumerate() {
                    offer(ui, &mut y, None, s, ["suggest0", "suggest1", "suggest2", "suggest3"][k.min(3)]);
                }
            }
            let last_reply = me.history.iter().rposition(|t| matches!(t, Turn::Assistant { text, .. } if !text.trim().is_empty()));
            for (i, turn) in me.history.iter().enumerate() {
                match turn {
                    Turn::User { text, images } => {
                        let (q, label) = split_attached(text);
                        // A pasted book is sent whole, but only its start is drawn.
                        let short = q.char_indices().nth(4000).map(|(i, _)| format!("{} …", q[..i].trim_end()));
                        let q = short.as_deref().unwrap_or(q);
                        let lines = if q.is_empty() { Vec::new() } else { ui.text.wrap(q, w - 40.0, 13.0, Font::Regular, ui.canvas.scale) };
                        let img_row_h = if images.is_empty() { 0.0 } else { 52.0 };
                        let extra = if label.is_some() { 20.0 } else { 0.0 };
                        let h = lines.len() as f32 * 19.0 + 14.0 + img_row_h + extra;
                        let min_w = if !images.is_empty() {
                            let img_w = images.iter().map(|img| (46.0 + ui.text_width(&img.name, 10.5, Font::Regular) + 12.0).min(w - 22.0)).sum::<f32>();
                            img_w.min(w - 22.0)
                        } else if label.is_some() {
                            120.0
                        } else {
                            0.0
                        };
                        let tw = lines.iter().map(|l| ui.text_width(l, 13.0, Font::Regular)).fold(min_w, f32::max) + 22.0;
                        let tw = tw.min(w);
                        let bubble = Rect::new(if rtl { x } else { x + w - tw }, y, tw, h);
                        ui.canvas.fill_round_rect(bubble, 12.0, t.series.with_alpha(if t.dark { 0.3 } else { 0.14 }));
                        let mut by = bubble.y + 7.0;
                        if !images.is_empty() {
                            let mut ix = 11.0;
                            for img in images {
                                let avail = (bubble.w - 11.0 - ix).max(0.0);
                                if avail < 68.0 {
                                    break;
                                }
                                let want_w = if img.thumb.is_some() { 48.0 + ui.text_width(&img.name, 10.5, Font::Regular) + 12.0 } else { ui.text_width(&img.name, 10.5, Font::Regular) + 16.0 };
                                let tile_w = want_w.clamp(68.0, avail);
                                let tile = ui.at(bubble, ix, tile_w, by, 44.0);
                                ui.canvas.fill_round_rect(tile, 6.0, t.wash);
                                if let Some((iw, ih, px)) = &img.thumb {
                                    let thumb_r = ui.at(tile, 2.0, 40.0, tile.y + 2.0, 40.0);
                                    ui.canvas.draw_image(px, *iw, *ih, thumb_r, true);
                                    let text_w = (tile.w - 48.0).max(16.0);
                                    let cap = ui.text.fit(&img.name, text_w, 10.5, Font::Regular, ui.canvas.scale);
                                    ui.label(ui.at(tile, 46.0, text_w, tile.y + 13.0, 18.0), &cap, 10.5, Font::Regular, t.ink2);
                                } else {
                                    let cap = ui.text.fit(&img.name, tile.w - 8.0, 10.5, Font::Regular, ui.canvas.scale);
                                    ui.label_center(tile, &cap, 10.5, Font::Regular, t.ink2);
                                }
                                ui.tooltip(tile, img.chip_label());
                                ix += tile_w + 6.0;
                            }
                            by += img_row_h;
                        }
                        for (k, l) in lines.iter().enumerate() {
                            ui.label(Rect::new(bubble.x + 11.0, by + k as f32 * 19.0, bubble.w - 22.0, 19.0), l, 13.0, Font::Regular, t.ink);
                        }
                        if let Some(label) = label {
                            let lr = Rect::new(bubble.x + 11.0, bubble.bottom() - 26.0, bubble.w - 22.0, 18.0);
                            let s = ui.text.fit(&format!("⧉ {label}"), lr.w, 11.0, Font::Regular, ui.canvas.scale);
                            ui.label(lr, &s, 11.0, Font::Regular, t.ink2);
                        }
                        y += h + 10.0;
                    }
                    Turn::Assistant { text, calls } => {
                        if !text.trim().is_empty() {
                            y += markdown(ui, Rect::new(x, y, w, 0.0), text) + 4.0;
                        }
                        for c in calls {
                            let result = me.history[i + 1..].iter().find_map(|t| match t {
                                Turn::Tool { id, content } if *id == c.id => Some(content.as_str()),
                                _ => None,
                            });
                            let (h, act) = step(ui, Rect::new(x, y, w, 0.0), c, &me.names, result, me.open_steps.contains(&c.id), false);
                            match act {
                                Some(StepAct::Toggle) => toggle = Some(c.id.clone()),
                                Some(StepAct::Go(v)) => go = Some(v),
                                None => {}
                            }
                            y += h + 4.0;
                        }
                        if Some(i) == last_reply && !working {
                            let row = Rect::new(x, y, w, 20.0);
                            let (cl, rl, tl) = (tr("Copy"), tr("Retry"), tr("Open as a trace"));
                            let cw = ui.text_width(&cl, 11.5, Font::Medium) + 14.0;
                            let rw = ui.text_width(&rl, 11.5, Font::Medium) + 14.0;
                            let tw = ui.text_width(&tl, 11.5, Font::Medium) + 14.0;
                            let cr = ui.at(row, 0.0, cw, y, 20.0);
                            let rr = ui.at(row, cw + 6.0, rw, y, 20.0);
                            let trr = ui.at(row, cw + rw + 12.0, tw, y, 20.0);
                            if link(ui, cr, &cl) {
                                copy = Some(text.clone());
                            }
                            if link(ui, rr, &rl) {
                                retry = true;
                            }
                            // The question's run (requests, prompt parts, tool calls) in Agent lab.
                            if link(ui, trr, &tl) {
                                crate::agentlab::request_open("live");
                                go = Some("Agent lab".to_string());
                            }
                            ui.tooltip(trr, tr("See this answer's requests, prompt parts and tool calls as a graph in Agent lab"));
                            note("retry", rr);
                            note("trace", trr);
                            y += 26.0;
                        }
                        y += 4.0;
                    }
                    Turn::Tool { .. } => {}
                }
            }
            if !me.partial.is_empty() {
                y += markdown(ui, Rect::new(x, y, w, 0.0), &me.partial) + 8.0;
            }
            for c in &me.pending {
                let (h, act) = step(ui, Rect::new(x, y, w, 0.0), c, &me.names, None, false, true);
                if let Some(StepAct::Go(v)) = act {
                    go = Some(v);
                }
                y += h + 4.0;
            }
            // Calls that write files, use the network or change settings wait for a yes.
            let held: Vec<String> = me.to_confirm().iter().map(|c| steps::line(c, &me.names).0).collect();
            if !held.is_empty() {
                let labels = [(tr("Allow once"), "allow", 0usize), (tr("Always in this chat"), "always", 1), (tr("Deny"), "deny", 2)];
                let max_bw = (w - 20.0).max(60.0);
                let mut rows: Vec<Vec<(String, &'static str, usize, f32)>> = Vec::new();
                for (label, what, k) in labels {
                    let bw = (ui.text_width(&label, 12.0, Font::Medium) + 22.0).min(max_bw);
                    let fits = rows.last().is_some_and(|r| r.iter().map(|x| x.3 + 6.0).sum::<f32>() + bw <= max_bw);
                    if fits {
                        rows.last_mut().unwrap().push((label, what, k, bw));
                    } else {
                        rows.push(vec![(label, what, k, bw)]);
                    }
                }
                let h = 30.0 + held.len() as f32 * 18.0 + rows.len() as f32 * 32.0 + 6.0;
                let card = Rect::new(x, y, w, h);
                ui.canvas.fill_round_rect(card, 8.0, t.warning.with_alpha(0.1));
                ui.canvas.stroke_round_rect(card, 8.0, 1.0, t.warning.with_alpha(0.6));
                ui.label(ui.at(card, 10.0, w - 20.0, y + 6.0, 18.0), &tr("The assistant wants to:"), 12.5, Font::Medium, t.ink);
                let mut yy = y + 26.0;
                for l in &held {
                    ui.label(ui.at(card, 14.0, w - 28.0, yy, 18.0), &format!("• {l}"), 12.0, Font::Regular, t.ink);
                    yy += 18.0;
                }
                let mut by = yy + 4.0;
                for row in &rows {
                    let mut bx = 10.0;
                    for (label, what, k, bw) in row {
                        let b = ui.at(card, bx, *bw, by, 26.0);
                        note(["confirm_allow", "confirm_always", "confirm_deny"][*k], b);
                        if ui.button(b, label, if *k == 0 { ButtonKind::Primary } else { ButtonKind::Normal }) {
                            confirm_pick = Some(*what);
                        }
                        bx += bw + 6.0;
                    }
                    by += 32.0;
                }
                y += h + 8.0;
            }
            if working {
                ui.spinner(if rtl { x + w - 8.0 } else { x + 8.0 }, y + 10.0, 6.0);
                ui.label(ui.at(Rect::new(x, y, w, 20.0), 22.0, w - 22.0, y, 20.0), &tr("thinking…"), 12.0, Font::Regular, t.muted);
                y += 28.0;
            }
            if let Some(e) = &me.error {
                let (fill, ink) = t.notice(modeldive_ui::NoticeKind::Error);
                let text = format!("⚠ {e}");
                let eh = ui.paragraph_height(w - 20.0, &text, 12.0, Font::Regular) + 14.0;
                let er = Rect::new(x, y, w, eh);
                ui.canvas.fill_round_rect(er, 8.0, fill);
                ui.paragraph(Rect::new(er.x + 10.0, er.y + 7.0, er.w - 20.0, eh), &text, 12.0, Font::Regular, ink);
                y += eh + 8.0;
            } else if let Some((kind, msg, _)) = &me.notice {
                let (fill, ink) = t.notice(*kind);
                let nh = ui.paragraph_height(w - 20.0, msg, 11.5, Font::Regular) + 12.0;
                let nr = Rect::new(x, y, w, nh);
                ui.canvas.fill_round_rect(nr, 8.0, fill);
                ui.paragraph(Rect::new(nr.x + 10.0, nr.y + 6.0, nr.w - 20.0, nh), msg, 11.5, Font::Regular, ink);
                if ui.clicked(nr) {
                    dismiss_notice = true;
                }
                y += nh + 6.0;
            }
            // What this conversation used with a hosted provider (tokens, estimated cost).
            if me.usage.requests > 0 && !working {
                y += ui.paragraph(Rect::new(x, y, w, 40.0), &me.usage.line_estimated(&me.usage_model, me.usage_estimated), 11.0, Font::Regular, t.muted) + 6.0;
            }
            y - area.y + 8.0
        });
        self.key_draft = key_draft;
        self.checks = checks;
        if let Some(p) = connect_pick {
            p.apply(settings);
            self.setup = None;
            self.error = None;
        }
        if save_key && !self.key_draft.trim().is_empty() {
            let known = crate::settings::provider_for_key(&self.key_draft);
            // A plain "sk-" key is not Anthropic's, and a tool or local server takes none.
            let unclear = known.is_none() && (!provider.needs_key || (provider.kind == ApiKind::Anthropic && self.key_draft.trim().starts_with("sk-")));
            if unclear {
                self.error = Some(tr("Choose the service this key is from at the top of this panel, then press Save again."));
            } else if connect::save_key(settings, known.unwrap_or(&provider.name), &self.key_draft) {
                self.key_draft.clear();
                self.error = None;
                self.setup = None;
            } else {
                self.error = Some(tr("The Keychain refused to store the key. You can keep keys in a private file instead (Settings → Assistant)."));
            }
        }
        if let Some((kind, msg, since)) = self.notice.clone() {
            let since = if since == 0.0 { ui.input.time } else { since };
            if dismiss_notice || ui.input.time - since > 4.0 {
                self.notice = None;
            } else {
                self.notice = Some((kind, msg, since));
            }
        }
        if let Some(i) = setup_pick {
            settings.provider = i;
            self.setup = None;
        }
        if add_key {
            actions.push(PanelAction::AddKey);
        }
        if let Some(id) = toggle {
            if !self.open_steps.remove(&id) {
                self.open_steps.insert(id);
            }
        }
        if let Some(v) = go {
            actions.push(PanelAction::Go(v));
        }
        if let Some(c) = copy {
            ui.state.clipboard_out = Some(c);
            self.notify(modeldive_ui::NoticeKind::Success, tr("Copied"));
        }
        if let Some(a) = confirm_pick {
            let s = snap(settings);
            self.confirm(a, s);
        }
        if retry {
            if let Some(k) = self.history.iter().rposition(|t| matches!(t, Turn::User { .. })) {
                if let Some(Turn::User { text: q, images }) = self.history.get(k).cloned() {
                    self.history.truncate(k);
                    self.input = q;
                    self.images = images;
                    let s = snap(settings);
                    self.send(settings, s);
                }
            }
        }
        if let Some(s) = picked {
            self.input = s;
            let sp = snap(settings);
            self.send(settings, sp);
        }

        // Context and image attachment chips, then the input and its action bar.
        let mut field_top = input_r.y + 6.0;
        if let Some((label, _)) = self.attached.clone() {
            let chip = Rect::new(input_r.x, field_top, input_r.w, 24.0);
            ui.canvas.fill_round_rect(chip, 6.0, t.wash);
            let x_r = ui.at(chip, chip.w - 24.0, 24.0, chip.y, 24.0);
            let s = ui.text.fit(&trf("Attached: {}", &[&label]), chip.w - 40.0, 11.5, Font::Regular, ui.canvas.scale);
            ui.label(ui.at(chip, 8.0, chip.w - 36.0, chip.y, 24.0), &s, 11.5, Font::Regular, t.ink2);
            note("attached", chip);
            if link(ui, x_r, "✕") {
                self.attached = None;
            }
            field_top += 28.0;
        }
        let mut remove_img: Option<usize> = None;
        for (idx, img) in self.images.iter().take(3).enumerate() {
            let chip = Rect::new(input_r.x, field_top, input_r.w, 30.0);
            ui.canvas.fill_round_rect(chip, 6.0, t.wash);
            ui.canvas.stroke_round_rect(chip, 6.0, 1.0, t.border);
            let mut text_off = 8.0;
            if let Some((iw, ih, px)) = &img.thumb {
                let tr_rect = ui.at(chip, 4.0, 22.0, chip.y + 4.0, 22.0);
                ui.canvas.draw_image(px, *iw, *ih, tr_rect, true);
                text_off = 32.0;
            }
            let x_r = ui.at(chip, chip.w - 26.0, 24.0, chip.y + 3.0, 24.0);
            let s = ui.text.fit(&trf("Attached: {}", &[&img.chip_label()]), (chip.w - text_off - 32.0).max(20.0), 11.5, Font::Regular, ui.canvas.scale);
            ui.label(ui.at(chip, text_off, (chip.w - text_off - 30.0).max(20.0), chip.y, 30.0), &s, 11.5, Font::Regular, t.ink2);
            if idx == 0 {
                note("attached_image", chip);
                note("clear_image", x_r);
            }
            if link(ui, x_r, "✕") {
                remove_img = Some(idx);
            }
            field_top += 34.0;
        }
        if let Some(idx) = remove_img {
            self.remove_image(idx);
        }
        let bar_h = 32.0;
        let field_h = (input_r.bottom() - field_top - bar_h - 4.0).max(48.0);
        let field = Rect::new(input_r.x, field_top, input_r.w, field_h);
        note("input", field);
        let submitted = ui.chat_input(id("assistant-input"), field, &mut self.input, &tr("Ask about the model…  (Enter sends, Shift-Enter for a new line)"));
        let bar = Rect::new(input_r.x, field.bottom() + 6.0, input_r.w, 26.0);
        let bw = ui.button_width(&tr("Send")).max(ui.button_width(&tr("Stop"))).max(58.0);
        let attach_l = tr("Attach a picture");
        let clear_l = tr("Clear");
        let clear_w = if self.images.is_empty() { 0.0 } else { ui.button_width(&clear_l).max(50.0) + 6.0 };
        let attach_w = ui.button_width(&attach_l).min((bar.w - bw - clear_w - 10.0).max(60.0));
        let attach_r = ui.at(bar, 0.0, attach_w, bar.y, 26.0);
        note("attach_image", attach_r);
        if ui.button_enabled(attach_r, &attach_l, ButtonKind::Ghost, self.worker.is_none() && self.image_picker.is_none()) {
            self.image_picker = Some(super::image::pick_file_async());
        }
        ui.tooltip(attach_r, tr("Attach a picture"));
        if !self.images.is_empty() {
            let clear_r = ui.at(bar, attach_w + 6.0, clear_w - 6.0, bar.y, 26.0);
            note("clear_images", clear_r);
            if ui.button(clear_r, &clear_l, ButtonKind::Ghost) {
                self.clear_images();
            }
        }
        let br = ui.at(bar, bar.w - bw, bw, bar.y, 26.0);
        note("send", br);
        if self.worker.is_some() {
            if ui.button(br, &tr("Stop"), ButtonKind::Normal) {
                self.stop();
            }
        } else if ui.button(br, &tr("Send"), ButtonKind::Primary) || submitted {
            let sp = snap(settings);
            self.send(settings, sp);
        }
        if working {
            if ui.state.reduced_motion {
                ui.wake_in(0.2);
            } else {
                ui.state.animating = true;
            }
        } else if self.image_picker.is_some() {
            ui.wake_in(0.15);
        }
        actions
    }
}

enum StepAct {
    Toggle,
    Go(String),
}

/// A small text button.
fn link(ui: &mut Ui, r: Rect, s: &str) -> bool {
    let t = ui.theme.clone();
    let hover = ui.hover(r);
    if hover {
        ui.canvas.fill_round_rect(r, 5.0, t.wash);
        ui.set_cursor(Cursor::Hand);
    }
    ui.label_center(r, s, 11.5, Font::Medium, t.series_strong);
    ui.clicked(r)
}

/// One tool call as a compact step: "⚙ Opened Attention · layer 12", folded; open, its
/// arguments and result. Returns its height and what was clicked.
fn step(ui: &mut Ui, r: Rect, c: &super::Call, names: &std::collections::HashMap<String, (String, Option<&'static str>)>, result: Option<&str>, open: bool, running: bool) -> (f32, Option<StepAct>) {
    let t = ui.theme.clone();
    let (text, view) = steps::line(c, names);
    let open_l = tr("Open");
    let ow = if view.is_some() { ui.text_width(&open_l, 11.5, Font::Medium) + 14.0 } else { 0.0 };
    let row = Rect::new(r.x, r.y, r.w, 24.0);
    let head_w = (row.w - ow - 4.0).max(0.0);
    let head = ui.at(row, 0.0, head_w, row.y, row.h);
    let hover = ui.hover(head);
    ui.canvas.fill_round_rect(row, 6.0, if hover { t.wash.mix(t.ink, 0.05) } else { t.wash });
    let mark = if running { "…" } else if open { "▾" } else { "▸" };
    let s = ui.text.fit(&format!("{mark} ⚙ {text}"), (head.w - 12.0).max(0.0), 11.5, Font::Regular, ui.canvas.scale);
    ui.label(ui.at(row, 8.0, (head.w - 10.0).max(0.0), row.y, row.h), &s, 11.5, Font::Regular, t.ink2);
    note("step", row);
    let mut act = None;
    if hover {
        ui.set_cursor(Cursor::Hand);
    }
    if ui.clicked(head) {
        act = Some(StepAct::Toggle);
    }
    if let Some(v) = view {
        if link(ui, ui.at(row, row.w - ow, ow, row.y + 2.0, 20.0), &open_l) {
            act = Some(StepAct::Go(v));
        }
    }
    let mut h = row.h;
    if open {
        let body = format!("{}\n→ {}", c.args.to_compact(), result.unwrap_or("").chars().take(600).collect::<String>());
        let bh = ui.paragraph_height(r.w - 16.0, &body, 11.0, Font::Regular);
        ui.paragraph(Rect::new(r.x + 8.0, r.y + h + 4.0, r.w - 16.0, bh + 2.0), &body, 11.0, Font::Regular, t.muted);
        h += bh + 8.0;
    }
    (h, act)
}

#[cfg(test)]
mod tests {
    use super::split_attached;

    #[test]
    fn attachments_split_from_questions() {
        let q = format!("Why?{}tensor x]\ndata", super::ATTACHED);
        assert_eq!(split_attached(&q), ("Why?", Some("tensor x")));
        assert_eq!(split_attached("plain"), ("plain", None));
    }
}
