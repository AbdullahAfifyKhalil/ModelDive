//! Everything around the table: the list of pieces, the tools for the chosen one, and what the two
//! models answer.

use std::sync::Arc;

use modeldive_core::edited::{recipe, Change};
use modeldive_core::Json;
use modeldive_engine::edit::room::Tool;
use modeldive_engine::edit::table::Spot;
use modeldive_engine::kind::ModelKind;
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{line_chart, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::super::relies_input::{self as input, Field};
use super::run::{Body, Reading, Score};
use super::{places, shape, texts, Choosing, Mindbreaker, Numbers, LOOKS, TABS};
use crate::components::{act, segmented_fit, small_pill};
use crate::jobs::Job;
use crate::lang::{digits, mark, tr, trf};
use crate::util::{self, count};
use crate::Ctx;

const PAINTS: [&str; 4] = [mark("Zero"), mark("Double"), mark("Turn round"), mark("Set to")];
/// Numbers shown at once under the magnifying glass.
const WINDOW: (usize, usize) = (24, 32);
/// Not read whole for the magnifying glass.
const LARGE: u64 = 400_000_000;

/// Other pages that change a model: (page, what for).
const ONWARD: [(&str, &str); 7] = [
    ("Convert", mark("Make it smaller, change its format, merge it or add a LoRA")),
    ("Train", mark("Train or fine-tune with every setting")),
    ("Edit", mark("Edit with recipes: remove, prune, teach a fact")),
    ("Franken-model", mark("Build one model out of several")),
    ("Model surgery", mark("Ask for a change in words")),
    ("Compare", mark("Compare every weight with another model")),
    ("Chat", mark("Talk with it")),
];

fn say(ui: &mut Ui, a: Rect, y: f32, s: &str, color: modeldive_ui::canvas::Color) -> f32 {
    ui.paragraph(Rect::new(a.x, y, a.w, 2000.0), s, 12.0, Font::Regular, color) + 6.0
}

fn head(ui: &mut Ui, a: Rect, y: f32, s: &str) -> f32 {
    let ink = ui.theme.ink;
    ui.label(Rect::new(a.x, y, a.w, 18.0), s, 12.5, Font::Bold, ink);
    22.0
}

/// A named slider with its value; returns whether it moved.
#[allow(clippy::too_many_arguments)]
fn dial(ui: &mut Ui, action: &'static str, wid: &str, a: Rect, y: &mut f32, name: &str, shown: &str, v: &mut f32, lo: f32, hi: f32) -> bool {
    let t = ui.theme;
    ui.label(Rect::new(a.x, *y, a.w, 16.0), name, 12.0, Font::Medium, t.ink2);
    ui.label_right(Rect::new(a.x, *y, a.w, 16.0), &digits(shown), 12.0, Font::Medium, t.ink);
    let moved = act::slider(ui, action, id(wid), Rect::new(a.x + 7.0, *y + 17.0, a.w - 14.0, 20.0), v, lo, hi);
    *y += 43.0;
    moved
}

/// Buttons over as many rows as they need; returns the one that was pressed.
fn buttons(ui: &mut Ui, a: Rect, y: &mut f32, all: &[(&'static str, String, ButtonKind, bool)]) -> Option<usize> {
    let mut hit = None;
    let mut x = 0.0;
    for (i, (action, text, kind, on)) in all.iter().enumerate() {
        let w = ui.button_width(text).min(a.w);
        if x > 0.0 && x + w > a.w {
            x = 0.0;
            *y += 34.0;
        }
        let at = ui.at(a, x, w, *y, 28.0);
        if act::button_enabled(ui, action, at, text, *kind, *on) {
            hit = Some(i);
        }
        x += w + 6.0;
    }
    *y += 36.0;
    hit
}

use crate::util::percent;

fn waiting<T>(ui: &mut Ui, a: Rect, y: f32, j: &Job<T>) -> f32 {
    let (k, m) = j.progress.get();
    let ink = ui.theme.ink2;
    ui.label(Rect::new(a.x, y, a.w, 16.0), &m, 12.0, Font::Regular, ink);
    ui.progress(Rect::new(a.x, y + 19.0, a.w, 4.0), k);
    ui.state.animating = true;
    32.0
}

impl Mindbreaker {
    pub(super) fn page(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let body = crate::components::waiting::header(ui, r, &tr("Mindbreaker"), &tr("Your open model, in pieces. Drag a block to move it, away from the model to take it out, and see at once what the model says without it. Every change is a try: the original file never changes."));
        if ctx.model.is_none() {
            return super::super::empty(ui, body, &tr("Open a model first"), &tr("Any model works: open one, and it lies here in pieces."));
        }
        if self.table.pieces.is_empty() {
            return super::super::empty(ui, body, &tr("Nothing to take apart"), &tr("This file holds no weights that can be changed."));
        }
        self.tick(ctx, !ui.input.down);
        let list_w = if body.w >= 1080.0 { 214.0 } else { 0.0 };
        // Beside the model also in a low, middling window: under it they would leave the model no height.
        let tools_w = if body.w >= 760.0 { (body.w * 0.29).clamp(270.0, 340.0) } else if body.w >= 620.0 && body.h < 620.0 { 262.0 } else { 0.0 };
        let low = if body.h < 520.0 { 0.34 } else { 0.4 };
        let (tools, rest) = if tools_w > 0.0 { ui.trail(body, tools_w) } else { (Rect::new(body.x, body.bottom() - body.h * low, body.w, body.h * low), Rect::new(body.x, body.y, body.w, body.h * (1.0 - low) - 8.0)) };
        let mut middle = rest;
        if list_w > 0.0 {
            let (l, m) = ui.lead(rest, list_w);
            self.list(ui, l);
            middle = if ui.state.rtl { m.pad(0.0, 0.0, 12.0, 0.0) } else { m.pad(12.0, 0.0, 0.0, 0.0) };
        }
        if tools_w > 0.0 {
            middle = if ui.state.rtl { middle.pad(12.0, 0.0, 0.0, 0.0) } else { middle.pad(0.0, 0.0, 12.0, 0.0) };
        }
        let bar = self.toolbar(ui, middle);
        let stage_top = middle.y + bar;
        // In a low window the stage gives way first, and nothing leaves its own part of the page.
        let answers_h = (middle.h * 0.27).clamp(118.0, 220.0).min((middle.h - bar) * 0.62);
        let stage = Rect::new(middle.x, stage_top, middle.w, (middle.h - bar - answers_h - 10.0).max(0.0));
        if stage.h > 24.0 {
            self.draw_stage(ui, ctx, stage);
        }
        ui.canvas.push_clip(Rect::new(middle.x, middle.y, middle.w, middle.h));
        self.answers(ui, ctx, Rect::new(middle.x, stage.bottom() + 10.0, middle.w, (middle.bottom() - stage.bottom() - 10.0).max(0.0)));
        ui.canvas.pop_clip();

        // Two rows when the words do not fit in one, so that no tool is out of sight.
        let one = crate::components::segmented_width(ui, &TABS) <= tools.w;
        let half = TABS.len() / 2;
        modeldive_ui::audit::bind("look");
        if one {
            if let Some(i) = segmented_fit(ui, Rect::new(tools.x, tools.y, tools.w, 28.0), &TABS, self.tab) {
                self.tab = i;
            }
        } else {
            for (k, names) in TABS.chunks(half).enumerate() {
                let row = Rect::new(tools.x, tools.y + k as f32 * 32.0, tools.w, 28.0);
                if let Some(i) = segmented_fit(ui, row, names, self.tab.checked_sub(k * half).unwrap_or(half)) {
                    self.tab = k * half + i;
                }
            }
        }
        let mut top = tools.y + if one { 38.0 } else { 70.0 };
        if let Some(e) = self.error.clone() {
            let h = ui.paragraph_height(tools.w - 20.0, &e, 12.0, Font::Regular) + 16.0;
            let card = Rect::new(tools.x, top, tools.w, h);
            ui.canvas.fill_round_rect(card, 7.0, t.critical.with_alpha(0.12));
            ui.paragraph(card.inset(8.0), &e, 12.0, Font::Regular, t.ink);
            top += h + 8.0;
        }
        let area = Rect::new(tools.x, top, tools.w, (tools.bottom() - top).max(40.0));
        ui.scroll(id(TABS[self.tab]) ^ id("mindbreaker"), area, |ui, a| {
            let a = Rect::new(a.x, a.y, a.w - 10.0, a.h);
            let end = match self.tab {
                0 => self.tools_shape(ui, ctx, a),
                1 => self.tools_weights(ui, a),
                2 => self.tools_behaviour(ui, a),
                3 => self.tools_teach(ui, ctx, a),
                4 => self.tools_measure(ui, ctx, a),
                _ => self.tools_more(ui, ctx, a),
            };
            end - a.y + 12.0
        });
    }

    /// How the model is drawn, how far apart, and back and forth in time.
    fn toolbar(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let (undo, redo, all) = (tr("Undo"), tr("Redo"), tr("Put everything back"));
        let looks_w = crate::components::segmented_width(ui, &LOOKS).min(r.w);
        let bw: Vec<f32> = [&undo, &redo, &all].iter().map(|s| ui.button_width(s)).collect();
        let all_w = bw.iter().sum::<f32>() + 8.0;
        // The slider keeps its 60 whatever the word before it needs, so no button lies on it.
        let word = tr("Explode");
        let ww = ui.text_width(&word, 12.0, Font::Medium) + 18.0;
        let slide_w = (r.w - all_w - 8.0).clamp(130.0, 170.0).max(ww + 60.0);
        let one_row = looks_w + slide_w + bw.iter().sum::<f32>() + 40.0 <= r.w;
        modeldive_ui::audit::bind("look");
        let at = ui.at(r, 0.0, looks_w, r.y, 28.0);
        if let Some(i) = segmented_fit(ui, at, &LOOKS, self.look) {
            self.look = i;
        }
        let row = if one_row { r.y } else { r.y + 34.0 };
        let start = if one_row { looks_w + 14.0 } else { 0.0 };
        // Long words get a row of their own, so that none of the three is left out.
        let apart = !one_row && slide_w + all_w > r.w;
        ui.label(ui.at(r, start, ww, row, 28.0), &word, 12.0, Font::Medium, t.ink2);
        let at = ui.at(r, start + ww, slide_w - ww, row + 4.0, 20.0);
        act::slider(ui, "look", id("mindbreaker-explode"), at, &mut self.explode, 0.0, 1.0);
        let mut x = r.w;
        for (k, (label, action, on)) in [(&all, "reset", self.touched()), (&redo, "redo", !self.undone.is_empty()), (&undo, "undo", !self.done.is_empty())].into_iter().enumerate() {
            let w = bw[2 - k];
            x -= w;
            if x < if apart { -1.0 } else { start + slide_w } {
                break;
            }
            let at = ui.at(r, x, w, if apart { row + 32.0 } else { row }, 28.0);
            if act::button_enabled(ui, action, at, label, ButtonKind::Ghost, on) {
                match action {
                    "reset" => self.put_back(),
                    "undo" => {
                        self.step_back(true);
                    }
                    _ => {
                        self.step_back(false);
                    }
                }
            }
            x -= 4.0;
        }
        // What the colours mean, and what is being tried on.
        let mut h = if one_row { 34.0 } else if apart { 100.0 } else { 68.0 };
        if self.look == 2 {
            ui.label(Rect::new(r.x, r.y + h, r.w, 16.0), &self.heat_means(), 11.5, Font::Regular, t.muted);
            h += 20.0;
        } else if self.look == 3 && self.found.is_none() {
            let text = tr("Find a behaviour first (Behaviour, on the side): then arrows show which way it points after every block.");
            ui.label(Rect::new(r.x, r.y + h, r.w, 16.0), &text, 11.5, Font::Regular, t.muted);
            h += 20.0;
        }
        h
    }

    fn text_model(&self, ctx: &Ctx) -> bool {
        ctx.model.as_ref().is_some_and(|m| m.kind == ModelKind::TextGeneration)
    }

    /// Every piece on one line, from the way out at the top to the way in, as they stand.
    fn list(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.label(Rect::new(r.x, r.y, r.w, 18.0), &trf("{} pieces", &[&self.table.pieces.len()]), 12.5, Font::Bold, t.ink);
        ui.label_right(Rect::new(r.x, r.y, r.w, 18.0), &tr("out ↑ in ↓"), 11.0, Font::Regular, t.muted);
        let area = Rect::new(r.x, r.y + 24.0, r.w, r.h - 24.0);
        let ids: Vec<u32> = self.table.pieces.iter().rev().map(|p| p.id).collect();
        const ROW: f32 = 30.0;
        let (mut flip, mut twice, mut drop) = (None, None, None);
        let (mx, my) = ui.input.mouse;
        ui.scroll(id("mindbreaker-list"), area, |ui, a| {
            let w = a.w - 10.0;
            for (i, pid) in ids.iter().enumerate() {
                let row = Rect::new(a.x, a.y + i as f32 * ROW, w, ROW - 3.0);
                if row.bottom() < area.y || row.y > area.bottom() {
                    continue;
                }
                let Some(p) = self.table.get(*pid) else { continue };
                let title = self.title(p);
                let on = self.chosen == Some(*pid);
                let hov = ui.hover(row);
                if on || hov {
                    ui.canvas.fill_round_rect(row, 6.0, if on { t.series.with_alpha(0.18) } else { t.inset });
                }
                // The heat as a bar under the name.
                let k = self.heat(p).clamp(0.0, 1.0);
                let line = ui.at(row, 8.0, (w - 16.0) * k, row.bottom() - 3.5, 2.0);
                ui.canvas.fill_round_rect(line, 1.0, t.sequential(0.25 + 0.7 * k));
                let ink = if p.off { t.muted } else if p.touched() { t.warning } else { t.ink };
                let changed = if p.off { tr("out") } else if p.level != 1.0 { percent(p.level) } else if p.touched() { tr("changed") } else { String::new() };
                let eye = ui.at(row, w - 26.0, 22.0, row.y + 3.0, 20.0);
                let two = ui.at(row, w - 50.0, 22.0, row.y + 3.0, 20.0);
                let block = p.stack.is_some();
                let tail = if hov || on { 52.0 } else { 0.0 };
                ui.label(ui.at(row, 8.0, w - 16.0 - tail, row.y, 22.0), &title, 12.0, if on { Font::Bold } else { Font::Regular }, ink);
                if tail == 0.0 && !changed.is_empty() {
                    ui.label_right(row.pad(0.0, 0.0, 8.0, 4.0), &digits(&changed), 11.0, Font::Regular, t.muted);
                }
                if tail > 0.0 {
                    if small_pill(ui, eye, if p.off { "+" } else { "×" }, false, Some(&if p.off { tr("Put it back") } else if block { tr("Take it out") } else { tr("Silence it") })) {
                        flip = Some(*pid);
                    }
                    if block && !p.off && small_pill(ui, two, "×2", false, Some(&tr("Double it"))) {
                        twice = Some(*pid);
                    }
                }
                let name = Rect::new(row.x, row.y, row.w - tail, row.h);
                let name = if ui.state.rtl { Rect::new(row.x + tail, row.y, row.w - tail, row.h) } else { name };
                if ui.clicked(name) {
                    self.chosen = Some(*pid);
                    self.part.clear();
                    let args = modeldive_core::obj! { "id" => format!("p{pid}") };
                    let _ = self.stage.s3.op("select", &args);
                    self.list_drag = Some((*pid, my, false));
                }
            }
            // Dragged in the list: a line shows where it goes.
            if let Some((pid, from, moving)) = self.list_drag {
                let moving = moving || (my - from).abs() > 6.0;
                self.list_drag = Some((pid, from, moving));
                let at = ((my - a.y) / ROW).round().clamp(0.0, ids.len() as f32) as usize;
                if moving {
                    let y = a.y + at as f32 * ROW - 2.0;
                    ui.canvas.fill_round_rect(Rect::new(a.x, y, w, 3.0), 1.5, t.series);
                    ui.set_cursor(modeldive_ui::Cursor::Grab);
                    ui.state.animating = true;
                }
                if !ui.input.down {
                    if moving && mx >= area.x - 40.0 && mx <= area.right() + 40.0 {
                        drop = Some((pid, at));
                    }
                    self.list_drag = None;
                }
            }
            ids.len() as f32 * ROW
        });
        let r = if let Some(i) = flip {
            self.toggle(i)
        } else if let Some(i) = twice {
            self.double(i)
        } else if let Some((pid, at)) = drop {
            self.drop_in_list(&ids, pid, at)
        } else {
            Ok(())
        };
        if let Err(e) = r {
            self.error = Some(e);
        }
    }

    /// Let go between two lines of the list (which runs from the way out down to the way in).
    fn drop_in_list(&mut self, ids: &[u32], pid: u32, at: usize) -> Result<(), String> {
        let was = ids.iter().position(|i| *i == pid).unwrap_or(0);
        if at == was || at == was + 1 {
            return Ok(());
        }
        let stack = self.table.get(pid).and_then(|p| p.stack);
        let Some(s) = stack else {
            // Beside the blocks nothing moves: it changes places with what it is dropped on.
            let on = ids[at.min(ids.len() - 1)];
            return self.put(pid, Spot::With(on));
        };
        // What stands right above the gap comes after it in the model.
        let above = ids[..at].iter().rev().find(|i| **i != pid && self.table.get(**i).is_some_and(|p| p.stack == Some(s)));
        self.put(pid, above.map_or(Spot::End(s), |a| Spot::Before(*a)))
    }

    /// The bench below the table: what both models say to one input.
    fn answers(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        // What this kind reads.
        let (field, second, which) = match &self.was_model {
            Some(Body::Any(h)) => {
                let f = input::fields(h);
                (f.0, f.1, f.2)
            }
            Some(_) => (Field::Text, None, None),
            None => (if self.question.is_empty() { Field::None } else { Field::Text }, None, None),
        };
        let mut x = 0.0;
        let go = tr("Ask both");
        let gw = ui.button_width(&go);
        let (n, of) = self.reading(0).and_then(|r| r.as_ref().ok()).map_or((0, 0), |r| (r.which, r.choices));
        let step = which.filter(|_| of > 1);
        let step_w = if step.is_some() { 170.0 } else { 0.0 };
        let pick = matches!(field, Field::Picture | Field::Sound | Field::Table);
        let choose = tr("Choose…");
        let pw = if pick { ui.button_width(&choose) + 6.0 } else { 0.0 };
        let mut run = false;
        if field != Field::None {
            let all = (r.w - gw - step_w - pw - 12.0).max(80.0);
            let w = if second.is_some() { (all * 0.55).floor() } else { all };
            let hint = if pick { tr("A file (blank: the model's own example)") } else { tr("What both models are asked") };
            let at = ui.at(r, 0.0, w, r.y, 30.0);
            run |= act::text_field(ui, "try", id("mindbreaker-ask"), at, &mut self.question, &hint);
            x = w + 6.0;
            if let Some(hint) = second {
                let at = ui.at(r, x, all - w - 6.0, r.y, 30.0);
                run |= act::text_field(ui, "try", id("mindbreaker-beside"), at, &mut self.beside, &tr(hint));
                x = all + 6.0;
            }
            if pick {
                let at = ui.at(r, x, pw - 6.0, r.y, 30.0);
                if act::button(ui, "try", at, &choose, ButtonKind::Normal) {
                    self.choosing = Some(Choosing::Question);
                    modeldive_ui::request_open(false);
                }
                x += pw;
            }
        }
        if let Some(name) = step {
            let (prev, next) = if ui.state.rtl { ("›", "‹") } else { ("‹", "›") };
            let (a, m, b) = (ui.at(r, x, 28.0, r.y, 30.0), ui.at(r, x + 30.0, step_w - 66.0, r.y, 30.0), ui.at(r, x + step_w - 34.0, 28.0, r.y, 30.0));
            if act::button_enabled(ui, "try", a, prev, ButtonKind::Normal, n > 0) {
                (self.which, run) = (Some(n - 1), true);
            }
            ui.label_center(m, &trf("{} {} of {}", &[&tr(name), &(n + 1), &of]), 12.0, Font::Medium, t.ink);
            if act::button_enabled(ui, "try", b, next, ButtonKind::Normal, n + 1 < of) {
                (self.which, run) = (Some(n + 1), true);
            }
            x += step_w;
        }
        let at = ui.at(r, x, gw, r.y, 30.0);
        run |= act::button(ui, "try", at, &go, ButtonKind::Primary);
        if run {
            self.ask_now = true;
        }
        let area = Rect::new(r.x, r.y + 38.0, r.w, (r.h - 38.0).max(20.0));
        let third = self.other.is_some();
        let cols = if third { 3 } else { 2 };
        let w = (area.w - 10.0 * (cols as f32 - 1.0)) / cols as f32;
        let same = match (self.reading(0), self.reading(1)) {
            (Some(Ok(a)), Some(Ok(b))) => Some((a.differs(b), a.alike(b))),
            _ => None,
        };
        let titles = [tr("As it was"), tr("As it is now"), tr("Random push (to compare)")];
        for (k, title) in titles.iter().enumerate().take(cols) {
            let card = ui.at(area, k as f32 * (w + 10.0), w, area.y, area.h);
            ui.canvas.fill_round_rect(card, 9.0, t.surface);
            ui.canvas.stroke_round_rect(card, 9.0, 1.0, if k == 1 && same.is_some_and(|s| s.0) { t.warning } else { t.border });
            let a = card.inset(11.0);
            ui.label(Rect::new(a.x, a.y, a.w, 16.0), title, 12.0, Font::Bold, if k == 1 { t.series_strong } else { t.ink2 });
            if k == 1 {
                if let Some((differs, alike)) = same {
                    let text = match (differs, alike) {
                        (false, _) => tr("same answer"),
                        (true, Some(v)) => trf("{} alike", &[&percent(v)]),
                        _ => tr("another answer"),
                    };
                    ui.label_right(Rect::new(a.x, a.y, a.w, 16.0), &digits(&text), 11.5, Font::Medium, if differs { t.warning } else { t.good });
                }
            }
            let inner = Rect::new(a.x, a.y + 21.0, a.w, (a.h - 21.0).max(8.0));
            if k == 1 && !self.touched() {
                let hint = tr("Nothing is changed yet. Drag a block, or turn something in the tools on the side.");
                // Whole where it fits; a low card says its first sentence and the rest on hover.
                let size = [12.0, 11.0].into_iter().find(|s| ui.paragraph_height(inner.w, &hint, *s, Font::Regular) <= inner.h);
                if size.is_none() {
                    ui.tooltip(card, hint.clone());
                }
                let shown = if size.is_some() { hint.as_str() } else { hint.split_inclusive(['.', '。', '।', '۔']).next().unwrap_or(&hint) };
                ui.paragraph(inner, shown, size.unwrap_or(12.0), Font::Regular, t.muted);
                continue;
            }
            let running = match k {
                0 => self.was.as_ref().map(|w| &w.1),
                1 => self.now.as_ref().map(|w| &w.1),
                _ => self.other.as_ref().map(|w| &w.1),
            };
            let progress = running.filter(|j| j.result.is_none()).map(|j| j.progress.get());
            match self.reading(k).cloned() {
                Some(Ok(rd)) => self.show(ui, inner, k, &rd),
                Some(Err(e)) => {
                    ui.paragraph(inner, &e, 12.0, Font::Regular, t.critical);
                }
                None => {
                    let so_far = self.writing[k].lock().map(|w| w.clone()).unwrap_or_default();
                    let (at, text) = progress.or(self.waiting.clone()).unwrap_or((0.0, if self.asked.is_some() { tr("Waiting its turn") } else { tr("Press Ask both.") }));
                    if so_far.is_empty() || running.is_none() {
                        ui.label(Rect::new(inner.x, inner.y, inner.w, 16.0), &text, 12.0, Font::Regular, t.muted);
                        if self.asked.is_some() {
                            ui.progress(Rect::new(inner.x, inner.y + 20.0, inner.w.min(220.0), 4.0), at);
                            ui.state.animating = true;
                        }
                    } else {
                        ui.canvas.push_clip(inner);
                        ui.paragraph(inner, &so_far, 12.5, Font::Regular, t.ink);
                        ui.canvas.pop_clip();
                        ui.state.animating = true;
                    }
                }
            }
        }
        let _ = ctx;
    }

    fn show(&mut self, ui: &mut Ui, a: Rect, k: usize, r: &Reading) {
        let t = ui.theme.clone();
        let foot = Rect::new(a.x, a.bottom() - 15.0, a.w, 15.0);
        let mut facts = Vec::new();
        if r.leans.is_finite() {
            facts.push(trf("leans {} (1 with, -1 without)", &[&util::ltr(format!("{:+.2}", r.leans))]));
        }
        if r.speed > 0.0 {
            facts.push(trf("{} words a second", &[&format!("{:.1}", r.speed)]));
        } else {
            facts.push(if r.seconds >= 1.0 { trf("{} s", &[&format!("{:.1}", r.seconds)]) } else { trf("{} ms", &[&format!("{:.0}", r.seconds * 1000.0)]) });
        }
        ui.label(foot, &digits(&facts.join(" · ")), 11.0, Font::Regular, t.muted);
        let a = Rect::new(a.x, a.y, a.w, (a.h - 19.0).max(4.0));
        let mut top = a.y;
        if let Some(p) = &r.picture {
            let side = a.h.min(a.w);
            let at = ui.at(a, 0.0, side, a.y, side);
            self.pixels[k.min(1)].draw(ui, at, p);
            return;
        }
        if let Some((wave, rate)) = &r.sound {
            let bw = ui.button_width(&tr("Play"));
            let playing = self.player.as_ref().is_some_and(|p| p.0 == k);
            let at = ui.at(a, 0.0, bw, a.y, 28.0);
            if act::button(ui, "try", at, &if playing { tr("Stop") } else { tr("Play") }, ButtonKind::Normal) {
                self.player = if playing { None } else {
                    let samples: Vec<i16> = wave.iter().flat_map(|v| [(v.clamp(-1.0, 1.0) * 32767.0) as i16; 2]).collect();
                    modeldive_ui::audio::Player::open(modeldive_ui::audio::Pcm { rate: *rate, samples: Arc::new(samples) }).map(|p| {
                        p.play();
                        (k, p)
                    })
                };
            }
            let long = wave.len() as f64 / f64::from(*rate).max(1.0);
            let line = Rect::new(a.x, a.y + 34.0, a.w, (a.h - 34.0).max(10.0));
            let n = (line.w as usize).clamp(8, 900);
            for i in 0..n {
                let part = &wave[i * wave.len() / n..((i + 1) * wave.len() / n).max(i * wave.len() / n)];
                let m = part.iter().fold(0f32, |m, v| m.max(v.abs()));
                ui.canvas.fill_rect(Rect::new(line.x + i as f32 * line.w / n as f32, line.y + line.h / 2.0 * (1.0 - m), 1.0, (line.h * m).max(1.0)), t.series);
            }
            let mut over = false;
            if let Some((_, p)) = self.player.as_ref().filter(|p| p.0 == k) {
                p.beat();
                let at = p.position();
                ui.canvas.fill_rect(Rect::new(line.x + (at / long.max(1e-6)) as f32 * line.w, line.y, 2.0, line.h), t.warning);
                ui.state.animating = true;
                over = at >= long;
            }
            if over {
                self.player = None;
            }
            return;
        }
        if !r.text.is_empty() {
            ui.scroll(id("mindbreaker-answer") ^ k as u64, a, |ui, a| ui.paragraph(Rect::new(a.x, a.y, a.w - 10.0, 4000.0), &r.text, 12.5, Font::Regular, t.ink));
            return;
        }
        // Chances are written as such and drawn from nothing. Scores have no nothing: they are
        // written as they are and drawn from the lowest one.
        let chances = r.says.iter().all(|s| (0.0..=1.0).contains(&s.1));
        let floor = if chances { 0.0 } else { r.says.iter().map(|s| s.1).fold(f32::MAX, f32::min) };
        let most = r.says.iter().map(|s| s.1 - floor).fold(1e-9, f32::max);
        for (i, (name, v)) in r.says.iter().enumerate() {
            if top + 20.0 > a.bottom() + 2.0 {
                break;
            }
            let nw = a.w * 0.42;
            ui.label(ui.at(a, 0.0, nw, top, 18.0), name, 12.0, if i == 0 { Font::Bold } else { Font::Regular }, t.ink);
            let track = ui.at(a, nw + 6.0, (a.w - nw - 60.0).max(10.0), top + 6.0, 6.0);
            ui.canvas.fill_round_rect(track, 3.0, t.track);
            let w = track.w * ((v - floor) / most).clamp(0.0, 1.0);
            let x = if ui.state.rtl { track.right() - w } else { track.x };
            ui.canvas.fill_round_rect(Rect::new(x, track.y, w, track.h), 3.0, t.series);
            ui.label_right(Rect::new(a.x, top, a.w, 18.0), &digits(&util::ltr(if chances { percent(*v) } else { util::num(f64::from(*v)) })), 11.5, Font::Medium, t.ink2);
            top += 21.0;
        }
        if r.says.is_empty() {
            let shown: Vec<String> = r.numbers.iter().take(8).map(|v| util::num(f64::from(*v))).collect();
            ui.paragraph(Rect::new(a.x, top, a.w, a.h), &trf("It answers with {} numbers: {}…", &[&r.numbers.len(), &util::ltr(shown.join(", "))]), 12.0, Font::Regular, t.ink);
        }
    }

    fn tools_shape(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let Some(p) = self.chosen.and_then(|c| self.table.get(c)).cloned() else { return y };
        let title = self.title(&p);
        y += head(ui, a, y, &title);
        y += say(ui, a, y, &trf("{} weights", &[&count(p.numel as f64)]), t.muted);
        let (mut level, mut noise, mut prune) = (p.level, p.noise, p.prune);
        let mut moved = dial(ui, "piece", "mb-level", a, &mut y, &tr("How loud"), &percent(level), &mut level, 0.0, 2.0);
        moved |= dial(ui, "piece", "mb-prune", a, &mut y, &tr("Smallest weights set to zero"), &percent(prune), &mut prune, 0.0, 1.0);
        moved |= dial(ui, "piece", "mb-noise", a, &mut y, &tr("Random noise added"), &percent(noise), &mut noise, 0.0, 1.0);
        if moved {
            // Back to exactly 100% when it is close: the piece is then untouched again.
            level = if (level - 1.0).abs() < 0.02 { 1.0 } else { level };
            if let Some(q) = self.table.get_mut(p.id) {
                (q.level, q.noise, q.prune) = (level, noise, prune);
            }
            self.dirty = Some(trf("{} changed", &[&title]));
        }
        let block = p.stack.is_some();
        let out = if p.off { tr("Put it back") } else if block { tr("Take it out") } else { tr("Silence it") };
        let mut row = vec![("piece", out, ButtonKind::Normal, true)];
        if block {
            row.push(("double", tr("Double it"), ButtonKind::Normal, !p.off));
        }
        row.push(("piece", tr("As it was"), ButtonKind::Normal, p.touched()));
        let hit = buttons(ui, a, &mut y, &row);
        let r = match hit {
            Some(0) => self.toggle(p.id),
            Some(1) if block => self.double(p.id),
            Some(_) => {
                if let Some(q) = self.table.get_mut(p.id) {
                    (q.level, q.noise, q.prune, q.off, q.wears) = (1.0, 0.0, 0.0, false, None);
                    q.fine.clear();
                }
                self.commit(trf("{} as it was", &[&title]));
                Ok(())
            }
            None => Ok(()),
        };
        if let Err(e) = r {
            self.error = Some(e);
        }
        // Change places.
        let fits: Vec<(u32, String)> = self.table.pieces.iter().filter(|q| q.id != p.id && !q.off).filter(|q| self.table.fits(&self.own, p.id, q.id)).map(|q| (q.id, self.title(q))).take(200).collect();
        if !fits.is_empty() && !p.off {
            y += head(ui, a, y, &tr("Change places with"));
            let mut names = vec![tr("Choose…")];
            names.extend(fits.iter().map(|f| f.1.clone()));
            if let Some(i) = act::dropdown(ui, "move", id("mb-with"), Rect::new(a.x, y, a.w, 28.0), &names, 0).filter(|i| *i > 0) {
                if let Err(e) = self.put(p.id, Spot::With(fits[i - 1].0)) {
                    self.error = Some(e);
                }
            }
            y += 40.0;
        }
        // Another model's block.
        if !self.table.stacks.is_empty() {
            y += head(ui, a, y, &tr("Bring a block from another model"));
            let choose = tr("Choose…");
            let cw = ui.button_width(&choose);
            let at = ui.at(a, 0.0, a.w - cw - 6.0, y, 28.0);
            if act::text_field(ui, "graft", id("mb-donor"), at, &mut self.donor_path, &tr("A model with blocks of the same shape")) {
                self.open_donor();
            }
            let at = ui.at(a, a.w - cw, cw, y, 28.0);
            if act::button(ui, "graft", at, &choose, ButtonKind::Normal) {
                self.choosing = Some(Choosing::Donor);
                modeldive_ui::request_open(true);
            }
            y += 36.0;
            let opened = self.donor.as_mut().and_then(|d| d.done().cloned());
            match opened {
                Some(Ok((src, name))) => {
                    let s = p.stack.unwrap_or(0);
                    let prefix = self.table.stacks[s].prefix.clone();
                    let n = modeldive_core::edited::stacks(src.tensors()).into_iter().find(|x| x.prefix == prefix).map_or(0, |x| x.blocks);
                    if n == 0 {
                        y += say(ui, a, y, &trf("{} has no blocks named like these.", &[&name]), t.critical);
                    } else {
                        let names: Vec<String> = (0..n).map(|b| trf("Block {}", &[&(b + 1)])).collect();
                        self.donor_block = self.donor_block.min(n - 1);
                        let put = tr("Put it in here");
                        let bw = ui.button_width(&put);
                        let at = ui.at(a, 0.0, a.w - bw - 6.0, y, 28.0);
                        if let Some(i) = act::dropdown(ui, "graft", id("mb-donor-block"), at, &names, self.donor_block) {
                            self.donor_block = i;
                        }
                        let at = ui.at(a, a.w - bw, bw, y, 28.0);
                        if act::button(ui, "graft", at, &put, ButtonKind::Primary) {
                            if let Err(e) = self.graft(None) {
                                self.error = Some(e);
                            }
                        }
                        y += 36.0;
                    }
                }
                Some(Err(e)) => y += say(ui, a, y, &e, t.critical),
                None => {
                    if let Some(d) = &self.donor {
                        y += waiting(ui, a, y, d);
                    }
                }
            }
        }
        let _ = ctx;
        y
    }

    fn tools_weights(&mut self, ui: &mut Ui, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let Some(p) = self.chosen.and_then(|c| self.table.get(c)).cloned() else { return y };
        y += head(ui, a, y, &self.title(&p));
        let all = self.tensors(&p);
        if all.is_empty() {
            return y + say(ui, a, y, &tr("It holds no numbers that can be read."), t.muted);
        }
        let k = all.iter().position(|x| x.0 == self.part).or_else(|| all.iter().position(|x| x.1.shape.len() > 1)).unwrap_or(0);
        self.part = all[k].0.clone();
        let names: Vec<String> = all.iter().map(|(r, x)| format!("{}  {}", if r.is_empty() { x.name.as_str() } else { r.trim_start_matches(['.', '/']) }, util::ltr(x.shape.iter().map(u64::to_string).collect::<Vec<_>>().join("×")))).collect();
        if let Some(i) = act::dropdown(ui, "weights", id("mb-part"), Rect::new(a.x, y, a.w, 28.0), &names, k) {
            (self.part, self.corner, self.cell) = (all[i].0.clone(), (0, 0), None);
        }
        y += 36.0;
        let (rest, info) = all[k].clone();
        let (rows, cols) = shape(&info);
        if p.off && p.stack.is_some() {
            return y + say(ui, a, y, &tr("This block is taken out. Put it back to change its weights."), t.muted);
        }
        // The numbers as they are now.
        let key = (p.id, rest.clone(), self.weights_rev);
        if info.numel() <= LARGE && self.numbers.as_ref().is_none_or(|n| n.key != key) && self.dirty.is_none() && !ui.input.down {
            let (edits, piece, table) = (self.edits(), p.id, self.table.clone());
            let part = rest.clone();
            self.numbers = Some(Numbers {
                key,
                job: Job::spawn(move |_| {
                    let s = modeldive_core::edited::with(Some(edits.clone()), || modeldive_core::open(&edits.path)).map_err(|e| e.to_string())?;
                    let name = s.tensors().iter().map(|t| t.name.as_str()).find(|n| table.locate(n).is_some_and(|l| l.0 == piece && l.1 == part)).ok_or("no such tensor")?.to_string();
                    let v = s.read(&name).map_err(|e| e.to_string())?.data;
                    Ok((v, cols))
                }),
            });
            self.painted.clear();
        }
        let (wr, wc) = (WINDOW.0.min(rows), WINDOW.1.min(cols));
        self.corner = (self.corner.0.min(rows - wr), self.corner.1.min(cols - wc));
        let cell_w = a.w / wc as f32;
        let cell_h = (cell_w.min(14.0)).max(if wr < 6 { 18.0 } else { 7.0 });
        let grid = Rect::new(a.x, y, a.w, cell_h * wr as f32);
        ui.canvas.fill_round_rect(grid, 4.0, t.inset);
        let ready = self.numbers.as_mut().filter(|n| n.key.0 == p.id && n.key.1 == rest).and_then(|n| match n.job.done() {
            Some(Ok((v, _))) if v.len() == rows * cols => {
                let mut w = Vec::with_capacity(wr * wc);
                for r in 0..wr {
                    let at = (self.corner.0 + r) * cols + self.corner.1;
                    w.extend_from_slice(&v[at..at + wc]);
                }
                Some(w)
            }
            _ => None,
        });
        if let Some(mut w) = ready {
            let place = |r: usize, c: usize| (self.corner.0 + r) * cols + self.corner.1 + c;
            for r in 0..wr {
                for c in 0..wc {
                    if let Some(v) = self.painted.get(&place(r, c)) {
                        w[r * wc + c] = *v;
                    }
                }
            }
            let most = w.iter().map(|v| v.abs()).fold(1e-12, f32::max);
            for r in 0..wr {
                for c in 0..wc {
                    ui.canvas.fill_rect(Rect::new(grid.x + c as f32 * cell_w, grid.y + r as f32 * cell_h, cell_w - 0.5, cell_h - 0.5), t.diverging(w[r * wc + c] / most));
                }
            }
            let (mx, my) = ui.input.mouse;
            if ui.hover(grid) {
                let c = (((mx - grid.x) / cell_w) as usize).min(wc - 1);
                let r = (((my - grid.y) / cell_h) as usize).min(wr - 1);
                let at = place(r, c);
                let v = w[r * wc + c];
                ui.tooltip(grid, trf("Row {}, column {}: {}", &[&(self.corner.0 + r), &(self.corner.1 + c), &util::ltr(format!("{v:.5}"))]));
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                if ui.input.down {
                    let new = match self.paint {
                        0 => 0.0,
                        1 => v * 2.0,
                        2 => -v,
                        _ => self.typed.trim().parse().unwrap_or(v),
                    };
                    self.painted.entry(at).or_insert(new);
                    self.cell = Some((self.corner.0 + r, self.corner.1 + c));
                }
            }
            if let Some((r, c)) = self.cell.filter(|(r, c)| (self.corner.0..self.corner.0 + wr).contains(r) && (self.corner.1..self.corner.1 + wc).contains(c)) {
                ui.canvas.stroke_round_rect(Rect::new(grid.x + (c - self.corner.1) as f32 * cell_w, grid.y + (r - self.corner.0) as f32 * cell_h, cell_w, cell_h), 1.0, 2.0, t.selection);
            }
            if !self.painted.is_empty() && !ui.input.down {
                let v: Vec<(usize, f32)> = std::mem::take(&mut self.painted).into_iter().collect();
                self.fine(p.id, &rest, Change::Set(v.clone()), trf("{} numbers painted", &[&v.len()]));
            }
        } else if let Some(Err(e)) = self.numbers.as_ref().and_then(|n| n.job.result.as_ref()) {
            ui.paragraph(grid.inset(8.0), e, 12.0, Font::Regular, t.critical);
        } else if info.numel() > LARGE {
            ui.paragraph(grid.inset(8.0), &tr("Too many numbers to show. Rows, columns and the whole can still be changed below."), 12.0, Font::Regular, t.muted);
        } else {
            ui.spinner(grid.x + grid.w / 2.0, grid.y + grid.h / 2.0, 8.0);
            ui.state.animating = true;
        }
        y = grid.bottom() + 8.0;
        y += say(ui, a, y, &tr("Drag over the numbers to paint them. Blue and red are the two signs, strong colours large numbers."), t.muted);
        modeldive_ui::audit::bind("weights");
        if let Some(i) = segmented_fit(ui, Rect::new(a.x, y, a.w, 26.0), &PAINTS, self.paint) {
            self.paint = i;
        }
        y += 34.0;
        if self.paint == 3 {
            act::text_field(ui, "weights", id("mb-value"), Rect::new(a.x, y, a.w, 28.0), &mut self.typed, &tr("The new value, such as 0.5"));
            y += 36.0;
        }
        for (k, (name, all, seen)) in [(tr("From row"), rows, wr), (tr("From column"), cols, wc)].into_iter().enumerate() {
            if all > seen {
                let mut v = if k == 0 { self.corner.0 } else { self.corner.1 } as f32;
                if dial(ui, "weights", if k == 0 { "mb-row0" } else { "mb-col0" }, a, &mut y, &name, &format!("{v:.0} / {all}"), &mut v, 0.0, (all - seen) as f32) {
                    if k == 0 { self.corner.0 = v as usize } else { self.corner.1 = v as usize }
                }
            }
        }
        if let Some((r, c)) = self.cell {
            y += head(ui, a, y, &trf("Row {}, column {}", &[&r, &c]));
            let hit = buttons(ui, a, &mut y, &[
                ("weights", tr("Silence the row"), ButtonKind::Normal, true),
                ("weights", tr("Double the row"), ButtonKind::Normal, true),
                ("weights", tr("Silence the column"), ButtonKind::Normal, true),
                ("weights", tr("Double the column"), ButtonKind::Normal, true),
            ]);
            if let Some(i) = hit {
                let by = if i % 2 == 0 { 0.0 } else { 2.0 };
                // A vector is one row on the screen and one number a row in the file.
                let change = match (i < 2, info.shape.len() < 2) {
                    (true, true) => Change::Scale(by),
                    (false, true) => Change::Rows { rows: vec![c], by },
                    (true, false) => Change::Rows { rows: vec![r], by },
                    (false, false) => Change::Cols { cols: vec![c], by },
                };
                self.fine(p.id, &rest, change, if i < 2 { trf("Row {} changed", &[&r]) } else { trf("Column {} changed", &[&c]) });
            }
        }
        y += head(ui, a, y, &tr("Many at once"));
        let half = (a.w - 8.0) / 2.0;
        let at = ui.at(a, 0.0, half, y, 28.0);
        act::text_field(ui, "weights", id("mb-rows"), at, &mut self.rows, &tr("0-15, 20 (blank: all)"));
        let at = ui.at(a, half + 8.0, half, y + 4.0, 20.0);
        act::slider(ui, "weights", id("mb-times"), at, &mut self.times, 0.0, 2.0);
        y += 34.0;
        let by = percent(self.times);
        let hit = buttons(ui, a, &mut y, &[("weights", trf("These rows to {}", &[&digits(&by)]), ButtonKind::Normal, true), ("weights", trf("These columns to {}", &[&digits(&by)]), ButtonKind::Normal, info.shape.len() > 1)]);
        if let Some(i) = hit {
            let vector = info.shape.len() < 2;
            let n = if i == 0 && !vector { rows } else { cols };
            let c = if self.rows.trim().is_empty() {
                Ok(Change::Scale(self.times))
            } else {
                places(&self.rows, n).map(|v| if i == 0 { Change::Rows { rows: v, by: self.times } } else { Change::Cols { cols: v, by: self.times } })
            };
            match c {
                Ok(c) => self.fine(p.id, &rest, c, trf("{} changed", &[&rest.trim_start_matches('.')])),
                Err(e) => self.error = Some(e),
            }
        }
        // Attention heads, where the tensor joins them.
        let heads = self.heads(&info.name, cols);
        if heads > 1 {
            y += head(ui, a, y, &tr("Attention heads (press to silence)"));
            let each = cols / heads;
            let quiet: Vec<usize> = p.fine.get(&rest).into_iter().flatten().filter_map(|c| match c { Change::Cols { cols, by } if *by == 0.0 && cols.len() == each => Some(cols[0] / each), _ => None }).collect();
            let w = 30.0;
            let per = ((a.w + 4.0) / (w + 4.0)).floor().max(1.0) as usize;
            modeldive_ui::audit::bind("weights");
            for h in 0..heads {
                let at = ui.at(a, (h % per) as f32 * (w + 4.0), w, y + (h / per) as f32 * 26.0, 22.0);
                if small_pill(ui, at, &digits(&(h + 1).to_string()), quiet.contains(&h), None) && !quiet.contains(&h) {
                    self.fine(p.id, &rest, Change::Cols { cols: (h * each..(h + 1) * each).collect(), by: 0.0 }, trf("Head {} silenced", &[&(h + 1)]));
                }
            }
            y += heads.div_ceil(per) as f32 * 26.0 + 8.0;
        }
        y
    }

    /// How many attention heads this tensor joins (its columns are theirs), or 0.
    fn heads(&self, name: &str, cols: usize) -> usize {
        if !["o_proj.weight", "attn_output.weight", "out_proj.weight", "attention.dense.weight", "attention.output.dense.weight"].iter().any(|w| name.ends_with(w)) {
            return 0;
        }
        let find = |j: &Json| ["num_attention_heads", "n_head", "num_heads", "encoder_attention_heads", "head_count"].iter().find_map(|k| j.get(k).and_then(Json::as_i64));
        let n = self.config.as_ref().and_then(|c| find(c).or_else(|| c.get("text_config").and_then(find))).unwrap_or(0).max(0) as usize;
        if n > 1 && cols.is_multiple_of(n) { n } else { 0 }
    }

    fn tools_behaviour(&mut self, ui: &mut Ui, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let Some(body) = self.was_model.clone() else {
            return y + say(ui, a, y, &tr("The model is still waking up. Try again in a moment."), t.muted);
        };
        let writes = matches!(body, Body::Text(_));
        // What an example is for this kind of model.
        let (reads, counted) = match &body {
            Body::Any(h) => {
                let f = input::fields(h);
                (f.0, f.2)
            }
            _ => (Field::Text, None),
        };
        y += say(ui, a, y, &tr("Examples with a behaviour and examples without it show where in the model it lives. Then take it out, or push it in."), t.ink2);
        let how = match (reads, counted) {
            (Field::Text, _) => tr("Each example is a text."),
            (Field::None, Some(what)) => trf("Each example is one of the model's own, by its number: #3 is number 3 of what is counted under “{}”.", &[&tr(what)]),
            (_, Some(what)) => trf("Each example is a file, or one of the model's own by its number: #3 is number 3 of what is counted under “{}”.", &[&tr(what)]),
            _ => tr("Each example is a file. The path of a folder stands for all the files in it."),
        };
        y += say(ui, a, y, &how, t.muted);
        let ready = texts::ready(&body);
        let mut names: Vec<String> = ready.iter().map(|p| tr(p.0)).collect();
        names.push(tr("My own examples"));
        self.preset = self.preset.min(ready.len());
        if let Some(i) = act::dropdown(ui, "find", id("mb-ready"), Rect::new(a.x, y, a.w, 28.0), &names, self.preset) {
            self.preset = i;
            if let Some(p) = ready.get(i) {
                (self.with, self.without) = (p.1.into(), p.2.into());
            } else {
                (self.with, self.without) = (String::new(), String::new());
            }
        }
        y += 36.0;
        for (k, name) in [(0, tr("Examples with it, one on each line")), (1, tr("Examples without it, one on each line"))] {
            ui.label(Rect::new(a.x, y, a.w, 16.0), &name, 11.5, Font::Medium, t.ink2);
            let slot = if k == 0 { &mut self.with } else { &mut self.without };
            act::text_area(ui, "find", id("mb-texts") ^ (k + 1), Rect::new(a.x, y + 18.0, a.w, 74.0), slot, &name);
            y += 100.0;
        }
        if let Some(j) = &self.finding {
            y += waiting(ui, a, y, j);
        } else if buttons(ui, a, &mut y, &[("find", if self.found.is_some() { tr("Find again") } else { tr("Find it") }, ButtonKind::Primary, true)]).is_some() {
            self.find();
        }
        let Some(f) = self.found.clone() else { return y };
        let best = &f.floors[f.best];
        let line = if best.correct * 4 < best.xy.len() * 3 { trf("No clear direction: the best layer, {}, sorts {} of {} examples, and a coin sorts half.", &[&(f.best + 1), &best.correct, &best.xy.len()]) } else { trf("Clearest after layer {}: {} of {} examples sorted right.", &[&(f.best + 1), &best.correct, &best.xy.len()]) };
        y += say(ui, a, y, &line, t.ink);
        let sep: Vec<f32> = f.floors.iter().map(|x| x.fisher).collect();
        line_chart(ui, Rect::new(a.x, y, a.w, 92.0), &[Series { name: &tr("Separation"), values: &sep, color: t.series }], &|i| trf("Layer {}", &[&(i + 1)]));
        y += 100.0;
        let what = tr("Behaviour changed");
        modeldive_ui::audit::bind("behaviour");
        const TOOLS: [&str; 2] = [mark("Take it out"), mark("Push it")];
        if let Some(i) = segmented_fit(ui, Rect::new(a.x, y, a.w, 28.0), &TOOLS, usize::from(self.cut.tool == Tool::Push)) {
            self.cut.tool = if i == 0 { Tool::Remove } else { Tool::Push };
            self.dirty = Some(what.clone());
        }
        y += 36.0;
        let push = self.cut.tool == Tool::Push;
        let lo = if push { -3.0 } else { 0.0 };
        self.cut.strength = self.cut.strength.clamp(lo, 3.0);
        let shown = util::ltr(format!("{:.2}", self.cut.strength));
        let mut moved = dial(ui, "behaviour", "mb-strength", a, &mut y, &tr("Strength"), &shown, &mut self.cut.strength, lo, if push { 3.0 } else { 2.0 });
        let layers = self.cut.dirs.len().max(2);
        let mut centre = self.cut.centre + 1.0;
        moved |= dial(ui, "behaviour", "mb-centre", a, &mut y, &tr("Middle of the brush"), &trf("layer {}", &[&format!("{centre:.0}")]), &mut centre, 1.0, layers as f32);
        self.cut.centre = centre - 1.0;
        moved |= dial(ui, "behaviour", "mb-radius", a, &mut y, &tr("How many layers it reaches"), &format!("{:.1}", self.cut.radius), &mut self.cut.radius, 0.3, layers as f32);
        if !push && writes {
            for (name, slot) in [(tr("From attention"), &mut self.cut.attention), (tr("From the feed-forward part"), &mut self.cut.mlp), (tr("Keep the length of the weights"), &mut self.cut.keep_norm)] {
                moved |= act::checkbox(ui, "behaviour", Rect::new(a.x, y, a.w, 22.0), &name, slot);
                y += 26.0;
            }
        }
        let mut control = self.control;
        if act::checkbox(ui, "behaviour", Rect::new(a.x, y, a.w, 22.0), &tr("Also try a random push of the same size"), &mut control) {
            self.control = control;
        }
        y += 28.0;
        if moved {
            self.dirty = Some(what);
        }
        if !writes {
            y += say(ui, a, y, &tr("The change is made inside the model while it answers. Saving writes it into the weights where they can hold it exactly, checks the written model, and says so when they cannot."), t.muted);
        }
        y + say(ui, a, y, &tr("If the random push changes the answer as much, it is the push and not the behaviour."), t.muted)
    }

    fn file_row(&mut self, ui: &mut Ui, a: Rect, y: &mut f32, action: &'static str, choosing: Choosing, hint: &str) {
        let choose = tr("Choose…");
        let cw = ui.button_width(&choose);
        let at = ui.at(a, 0.0, a.w - cw - 6.0, *y, 28.0);
        let slot = if choosing == Choosing::Data { &mut self.data } else { &mut self.exam };
        act::text_field(ui, action, id(hint), at, slot, hint);
        let at = ui.at(a, a.w - cw, cw, *y, 28.0);
        if act::button(ui, action, at, &choose, ButtonKind::Normal) {
            self.choosing = Some(choosing);
            modeldive_ui::request_open(true);
        }
        *y += 36.0;
    }

    fn tools_teach(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let kind = ctx.model.as_ref().map(|m| m.kind);
        let text = kind == Some(ModelKind::TextGeneration);
        let last = ctx.model.as_ref().is_some_and(super::by_last_layer);
        let what = match kind {
            Some(ModelKind::TextGeneration) => tr("Give texts, or questions with their answers. The model as it stands here learns from them, and what it learned becomes one more change you can undo."),
            Some(ModelKind::Policy) => tr("It plays its own game again and again. Small changes that win more points are kept. No data is needed."),
            Some(ModelKind::Recommender) => tr("It guesses what its users chose last. Small changes that guess better are kept. No data is needed when its own is beside it."),
            Some(ModelKind::Gnn) => tr("It answers about a graph whose answers are known. Small changes that answer better are kept. Blank: the graph it was made for."),
            Some(ModelKind::Forecaster) => tr("Give a table of numbers over time. It foresees stretches that are already known, and small changes that come closer are kept."),
            Some(ModelKind::Generative) => tr("Give a folder of pictures. Small changes that make its own pictures more like them are kept."),
            Some(ModelKind::TextToSpeech) => tr("Give a table: a text and a recording of it on each line. Small changes that sound closer to the recordings are kept."),
            Some(ModelKind::ImageGeneration) => tr("Give a table: a description and a picture on each line. Small changes that paint closer to the pictures are kept. This takes long."),
            _ if last => tr("Give a table with the right answer in its last column, or a folder with one folder of pictures for each answer. The last layer learns from it; every fifth example is kept back to judge by."),
            _ => tr("Give a table with what is asked and the right answer in its last column, or a folder with one folder for each answer. Small changes that answer better are kept; every fifth example is kept back to judge by."),
        };
        y += say(ui, a, y, &what, t.ink2);
        self.file_row(ui, a, &mut y, "teach", Choosing::Data, &tr("The data: a file or a folder"));
        if text {
            let ready = crate::practice_data::for_use("chat");
            if let Some(p) = ready.first() {
                if buttons(ui, a, &mut y, &[("teach", trf("Use the example: {}", &[&tr(p.title)]), ButtonKind::Normal, true)]).is_some() {
                    match crate::practice_data::path(p.name) {
                        Ok(f) => self.data = f.to_string_lossy().into_owned(),
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
            }
        }
        let shown = format!("{:.0}", self.steps);
        dial(ui, "teach", "mb-steps", a, &mut y, &if text || last { tr("Steps") } else { tr("Tries") }, &shown, &mut self.steps, if last { 50.0 } else { 10.0 }, if last { 2000.0 } else { 400.0 });
        if let Some((_, j)) = &self.teaching {
            y += waiting(ui, a, y, j);
            if buttons(ui, a, &mut y, &[("teach", tr("Stop"), ButtonKind::Normal, true)]).is_some() {
                self.teaching = None;
            }
        } else if buttons(ui, a, &mut y, &[("teach", tr("Teach it"), ButtonKind::Primary, true)]).is_some() {
            if self.was_model.is_none() {
                self.ask_now = true;
            }
            self.teach(ctx);
        }
        if let Some(l) = &self.taught {
            let whole = matches!(l.score, Score::Right | Score::Close);
            let (b, n) = if whole { (percent(l.before), percent(l.after)) } else { (util::num(f64::from(l.before)), util::num(f64::from(l.after))) };
            let line = match l.score {
                Score::Loss => trf("Its error on what was kept back went from {} to {} (less is better).", &[&b, &n]),
                Score::Off => trf("On examples it was not taught with, it is off by {} on average; before by {}.", &[&n, &b]),
                Score::Right => trf("On examples it was not taught with, {} are right; before {}.", &[&n, &b]),
                Score::Close => trf("On examples it was not taught with, its answers are {} of the way to the right ones; before {}.", &[&n, &b]),
                Score::Points => trf("In games it had not played before, it gets {} points; before {}.", &[&n, &b]),
            };
            if l.changes.is_empty() {
                y += say(ui, a, y, &tr("No change helped with examples it had not seen, so the model stays as it was."), t.warning);
            }
            y += say(ui, a, y, &digits(&line), t.ink);
            y += say(ui, a, y, &if l.kept_back == 0 { trf("Taught with {} examples. None could be kept back, so this is measured on what it was taught with.", &[&l.taught]) } else { trf("Taught with {} examples, judged by {}.", &[&l.taught, &l.kept_back]) }, t.muted);
            if l.loss.len() > 1 {
                line_chart(ui, Rect::new(a.x, y, a.w, 110.0), &[Series { name: &if matches!(l.score, Score::Close | Score::Points) { tr("Best so far") } else { tr("Loss") }, values: &l.loss, color: t.series }], &|i| trf("Step {}", &[&(i + 1)]));
                y += 118.0;
            }
        }
        y
    }

    fn tools_measure(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let text = self.text_model(ctx);
        y += say(ui, a, y, &if text { tr("Weighs both models and lets both read ordinary text, or your own.") } else { tr("Weighs both models and shows how far each piece moved. With your own data it also says how good the answers are.") }, t.ink2);
        self.file_row(ui, a, &mut y, "measure", Choosing::Measure, &if text { tr("Own text to test with (may stay blank)") } else { tr("Own data to test with (may stay blank)") });
        if let Some((_, j)) = &self.measuring {
            y += waiting(ui, a, y, j);
        } else {
            let ready = !self.table.touched() || self.changed.as_ref().is_some_and(|c| c.0 == self.weights_rev && matches!(c.1.result, Some(Ok(_)))) || self.was_model.is_none();
            if buttons(ui, a, &mut y, &[("measure", tr("Measure both"), ButtonKind::Primary, ready)]).is_some() {
                self.measure();
            }
        }
        let Some((rev, r)) = &self.report else { return y };
        if *rev != self.rev {
            y += say(ui, a, y, &tr("The model has changed since; measure again."), t.warning);
        }
        let mut rows: Vec<(String, String, String)> = vec![
            (tr("Weights"), count(r.was.values as f64), count(r.now.values as f64)),
            (tr("Of them zero"), percent(r.was.zeros as f32 / r.was.values.max(1) as f32), percent(r.now.zeros as f32 / r.now.values.max(1) as f32)),
        ];
        if let (Some(a), Some(b)) = (r.was.harm, r.now.harm) {
            rows.push((tr("Words it hesitates between"), format!("{:.1}", a.perplexity), if b.perplexity < 1e5 { format!("{:.1}", b.perplexity) } else { "∞".into() }));
            rows.push((tr("Same next word"), percent(1.0), percent(b.same as f32)));
            rows.push((tr("Distance of its guesses"), util::ltr("0"), format!("{:.3}", b.kl)));
        }
        if let (Some(a), Some(b)) = (r.was.score, r.now.score) {
            let f = |v: f32| if matches!(r.score, Score::Right | Score::Close) { percent(v) } else { util::num(f64::from(v)) };
            let name = match r.score {
                Score::Off => tr("Off by, on average"),
                Score::Right => tr("Right answers"),
                Score::Close => tr("How close its answers are"),
                Score::Points => tr("Points in its game"),
                Score::Loss => tr("Loss"),
            };
            rows.push((name, f(a.0), f(b.0)));
            rows.push((tr("Examples"), a.1.to_string(), b.1.to_string()));
        }
        if r.was.seconds > 0.0 {
            rows.push((tr("Seconds for the test"), format!("{:.2}", r.was.seconds), format!("{:.2}", r.now.seconds)));
        }
        let (c1, c2) = (a.w * 0.5, a.w * 0.25);
        ui.label(ui.at(a, c1, c2, y, 18.0), &tr("was"), 11.5, Font::Medium, t.muted);
        ui.label(ui.at(a, c1 + c2, c2, y, 18.0), &tr("now"), 11.5, Font::Medium, t.muted);
        y += 20.0;
        for (name, was, now) in &rows {
            let h = ui.paragraph_height(c1 - 6.0, name, 12.0, Font::Regular).max(20.0);
            ui.paragraph(ui.at(a, 0.0, c1 - 6.0, y, h), name, 12.0, Font::Regular, t.ink2);
            ui.label(ui.at(a, c1, c2, y, 18.0), &digits(was), 12.0, Font::Medium, t.ink);
            ui.label(ui.at(a, c1 + c2, c2, y, 18.0), &digits(now), 12.0, Font::Bold, if was == now { t.ink } else { t.warning });
            y += h + 4.0;
        }
        if !r.moved.is_empty() {
            y += 8.0;
            y += head(ui, a, y, &tr("How far each piece moved"));
            let most = r.moved.iter().map(|m| m.by).fold(1e-9, f32::max);
            for m in r.moved.iter().take(40) {
                let name = self.table.get(m.id).map(|p| self.title(p)).unwrap_or_else(|| m.name.clone());
                ui.label(ui.at(a, 0.0, a.w * 0.5, y, 18.0), &name, 12.0, Font::Regular, t.ink);
                let track = ui.at(a, a.w * 0.52, a.w * 0.3, y + 6.0, 6.0);
                ui.canvas.fill_round_rect(track, 3.0, t.track);
                let w = track.w * m.by / most;
                ui.canvas.fill_round_rect(Rect::new(if ui.state.rtl { track.right() - w } else { track.x }, track.y, w, track.h), 3.0, t.warning);
                ui.label_right(Rect::new(a.x, y, a.w, 18.0), &digits(&percent(m.by)), 11.5, Font::Medium, t.ink2);
                y += 21.0;
            }
        }
        y
    }

    fn tools_more(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = a.y;
        let any = self.touched() || self.base.is_some();
        y += head(ui, a, y, &tr("Keep it"));
        y += say(ui, a, y, &if any { tr("A copy is a model like any other. A small .mindbreaker file only holds the changes and opens the model with them.") } else { tr("Nothing is changed yet. What you change can be kept here as a copy.") }, t.ink2);
        if let Some((_, j)) = &self.saving {
            y += waiting(ui, a, y, j);
        } else {
            let hit = buttons(ui, a, &mut y, &[
                ("save", tr("Save a copy…"), ButtonKind::Primary, any),
                ("save", tr("Save only the changes…"), ButtonKind::Normal, any && !self.cut.touches()),
                ("use", tr("Use it in the whole app"), ButtonKind::Normal, self.touched()),
            ]);
            match hit {
                Some(0) => {
                    self.choosing = Some(Choosing::Save { file: false });
                    modeldive_ui::request_save(&self.copy_name());
                }
                Some(1) => {
                    self.choosing = Some(Choosing::Save { file: true });
                    let stem = self.copy_name();
                    let stem = stem.rsplit_once('.').map_or(stem.as_str(), |s| s.0).to_string();
                    modeldive_ui::request_save(&format!("{stem}.{}", recipe::EXTENSION));
                }
                Some(_) => {
                    if let Err(e) = self.use_it(ctx) {
                        self.error = Some(e);
                    }
                }
                None => {}
            }
        }
        if let Some(j) = self.saved.clone() {
            let f = j.get("file").and_then(Json::as_str).unwrap_or("").to_string();
            y += say(ui, a, y, &trf("Saved: {} ({})", &[&util::short_path(&f), &util::bytes(util::f(&j, "bytes"))]), t.good);
            if let Some(w) = j.get("why").and_then(Json::as_str) {
                y += say(ui, a, y, &trf("Only the changes were saved, because a full copy is not possible: {}.", &[&w]), t.warning);
            }
            if buttons(ui, a, &mut y, &[("save", tr("Open it"), ButtonKind::Normal, true)]).is_some() {
                ctx.opening = Some(crate::open(f.into()));
            }
        }
        if self.base.is_some() {
            y += say(ui, a, y, &tr("The open model already has changes in front of its file. New changes go on from them."), t.muted);
            if buttons(ui, a, &mut y, &[("use", tr("Open the original again"), ButtonKind::Normal, true)]).is_some() {
                ctx.opening = Some(crate::open(self.path.clone()));
            }
        }
        y += 6.0;
        y += head(ui, a, y, &tr("Go on with it"));
        y += say(ui, a, y, &if any { tr("Each of these works on a copy with your changes, which then becomes the open model.") } else { tr("Everything else that can be done to a model.") }, t.ink2);
        for (view, what) in ONWARD {
            if !ctx.views_here.is_empty() && !ctx.views_here.contains(&view) {
                continue;
            }
            let row = Rect::new(a.x, y, a.w, 44.0);
            let hov = ui.hover(row);
            ui.canvas.fill_round_rect(row, 8.0, if hov { t.inset.mix(t.ink, 0.06) } else { t.inset });
            ui.label(Rect::new(row.x + 10.0, row.y + 5.0, row.w - 20.0, 18.0), &tr(view), 12.5, Font::Bold, t.ink);
            ui.label(Rect::new(row.x + 10.0, row.y + 22.0, row.w - 20.0, 16.0), &tr(what), 11.5, Font::Regular, t.ink2);
            if hov {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
            }
            let hit = ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Button, row, &tr(view), false);
            if hit && self.saving.is_none() {
                self.go_on(ctx, view);
            }
            y += 50.0;
        }
        y
    }
}
