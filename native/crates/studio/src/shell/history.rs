//! Unified History popover (opened from the Topbar clock button `⇧⌘H` or the Statusbar
//! `History` trigger):
//! - **Visited**: persistent navigation history across sessions with Back/Forward controls and
//!   one-click jump back to any visited view & selection.
//! - **Actions**: live Undo / Redo timeline (click any step to undo or redo directly to it) plus
//!   saved activity history persisted in `history.json`.
//! - **Results**: stored benchmark, generation, and perplexity runs with side-by-side metric
//!   comparison, Agent Lab trace launch, Ask AI, and report export.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use crate::lang::{mark, shortcuts, tr, tr_dyn, tr_s, trf};
use crate::results::{self, Record};
use crate::shell::sidebar::display_name;
use crate::workspace::Target;
use crate::Studio;

/// Active tab inside the unified History popover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HistoryTab {
    #[default]
    Visited,
    Actions,
    Results,
}

impl HistoryTab {
    const ALL: [HistoryTab; 3] = [HistoryTab::Visited, HistoryTab::Actions, HistoryTab::Results];
    fn label(self) -> &'static str {
        match self {
            HistoryTab::Visited => mark("Visited"),
            HistoryTab::Actions => mark("Actions"),
            HistoryTab::Results => mark("Results"),
        }
    }
}

/// Cached per-row display summary so opening History with hundreds of records does zero JSON
/// serialization or Vec<Record> clones per frame.
struct RowSummary {
    id: String,
    what: String,
    right: String,
    traceable: bool,
    ask_label: String,
    ask_data: String,
}

/// The popover's state, kept by the studio.
#[derive(Default)]
pub struct History {
    pub open: bool,
    pub tab: HistoryTab,
    /// True when opened from the Topbar `History` button; false when opened from the Statusbar.
    pub anchor_top: bool,
    records: Vec<Record>,
    summaries: Vec<RowSummary>,
    summary_lang: &'static str,
    /// Ids of the ticked runs (at most two).
    picked: Vec<String>,
}

impl History {
    /// Toggle anchored from the Statusbar (opens directly to Results).
    pub fn toggle(&mut self) {
        if self.open && !self.anchor_top && self.tab == HistoryTab::Results {
            self.open = false;
        } else {
            self.open_at(HistoryTab::Results, false);
        }
    }

    /// Toggle anchored from the Topbar (opens to Visited by default).
    pub fn toggle_top(&mut self) {
        if self.open && self.anchor_top {
            self.open = false;
        } else {
            self.open_at(HistoryTab::Visited, true);
        }
    }

    /// Open directly to a specific tab and anchor edge.
    pub fn open_at(&mut self, tab: HistoryTab, anchor_top: bool) {
        self.open = true;
        self.tab = tab;
        self.anchor_top = anchor_top;
        self.refresh_results();
    }

    fn refresh_results(&mut self) {
        self.records = results::load("");
        self.records.reverse();
        self.picked.retain(|p| self.records.iter().any(|r| &r.id == p));
        self.rebuild_summaries();
    }

    fn rebuild_summaries(&mut self) {
        self.summary_lang = crate::lang::code();
        self.summaries = self
            .records
            .iter()
            .map(|rec| {
                let what = format!("{} · {} · {}", crate::components::results::kind_title(&rec.kind), rec.model, rec.title);
                let first = rec.metrics.first().map(|(k, v)| format!("{} {}", tr_dyn(k), crate::util::num(*v))).unwrap_or_default();
                let right = if first.is_empty() { rec.when.clone() } else { format!("{first}  ·  {}", rec.when) };
                let traceable = crate::agentlab::traceable(rec);
                let metrics: Vec<String> = rec.metrics.iter().map(|(k, v)| format!("{k}: {}", crate::util::num(*v))).collect();
                let detail_short: String = rec.detail.to_compact().chars().take(3000).collect();
                let ask_data = format!("result kind: {}\nmodel: {}\nwhat: {}\nwhen: {}\nmetrics: {}\ndetail: {}", rec.kind, rec.model, rec.title, rec.when, metrics.join(", "), detail_short);
                RowSummary {
                    id: rec.id.clone(),
                    what,
                    right,
                    traceable,
                    ask_label: trf("result {}", &[&rec.title]),
                    ask_data,
                }
            })
            .collect();
    }

    /// Tick or untick a run; a run of another kind than the ticked one starts a new pair.
    fn pick(&mut self, r: &Record) {
        if let Some(i) = self.picked.iter().position(|p| *p == r.id) {
            self.picked.remove(i);
            return;
        }
        let same_kind = self.picked.first().and_then(|p| self.records.iter().find(|x| &x.id == p)).is_none_or(|x| x.kind == r.kind);
        if !same_kind || self.picked.len() >= 2 {
            self.picked.clear();
        }
        self.picked.push(r.id.clone());
    }

    fn pair(&self) -> Option<(&Record, &Record)> {
        let get = |i: usize| self.picked.get(i).and_then(|p| self.records.iter().find(|r| &r.id == p));
        Some((get(0)?, get(1)?))
    }
}

/// Format an ISO-like UTC timestamp (`"2026-12-14 04:15:22 UTC"`) compactly (`"04:15"` or `"Dec 14 · 04:15"`).
fn short_when(when: &str) -> String {
    let trimmed = when.trim().trim_end_matches(" UTC");
    if let Some((date, time)) = trimmed.split_once(' ') {
        let hm = time.get(..5).unwrap_or(time);
        let today = crate::bench::now_string();
        if today.starts_with(date) {
            return hm.to_string();
        }
        if let Some(md) = date.get(5..) {
            return format!("{md} · {hm}");
        }
    }
    trimmed.to_string()
}

/// Both runs' values of one metric as bars, with the change.
fn compare_rows(ui: &mut Ui, r: Rect, a: &Record, b: &Record) {
    let t = ui.theme.clone();
    let rows = results::compare(a, b);
    if rows.is_empty() {
        ui.label(r, &tr("These two runs share no measure."), 12.0, Font::Regular, t.muted);
        return;
    }
    let name_w = 150.0f32.min(r.w * 0.30);
    let delta_w = 90.0f32.min(r.w * 0.22);
    let val_w = 90.0f32.min(r.w * 0.22);
    let max_bar = (r.w - name_w - delta_w - val_w - 22.0).max(24.0);
    for (i, (name, va, vb, change)) in rows.iter().enumerate() {
        let y = r.y + i as f32 * 34.0;
        if y + 30.0 > r.bottom() {
            break;
        }
        let top = va.abs().max(vb.abs()).max(1e-12);
        ui.label(ui.at(r, 0.0, (name_w - 6.0).max(20.0), y, 16.0), &tr_dyn(name), 11.5, Font::Medium, t.ink2);
        for (k, (v, col)) in [(va, t.palette[0]), (vb, t.palette[1])].into_iter().enumerate() {
            let bw = (max_bar * (v.abs() / top) as f32).max(1.0);
            ui.canvas.fill_round_rect(ui.at(r, name_w, bw, y + 2.0 + k as f32 * 13.0, 10.0), 2.0, col);
            ui.label(ui.at(r, name_w + bw + 6.0, val_w, y - 1.0 + k as f32 * 13.0, 14.0), &crate::util::num(*v), 10.5, Font::Mono, t.ink2);
        }
        let sign = if *change > 0.0 { "+" } else { "" };
        ui.label_right(ui.at(r, r.w - delta_w, delta_w, y, 16.0), &format!("{sign}{}", crate::util::num(*change)), 11.0, Font::Mono, t.ink2);
    }
}

impl Studio {
    /// Draw the unified History popover anchored either under the Topbar `History` button
    /// or above the Statusbar `History` button.
    pub(crate) fn history_popover(&mut self, ui: &mut Ui, top: Rect, bar: Rect, allow_escape: bool) {
        let t = ui.theme.clone();
        let tab = self.results.tab;
        let pref_w: f32 = if tab == HistoryTab::Results { 640.0 } else { 520.0 };
        let w = pref_w.min((bar.w - 24.0).max(260.0));
        let avail_h = (bar.y - top.bottom() - 20.0).max(180.0);
        let h = 470.0f32.min(avail_h);

        let anchor_rect = if self.results.anchor_top {
            super::topbar::history_rect().unwrap_or(Rect::new(top.x + 240.0, top.y, 84.0, top.h))
        } else {
            bar
        };

        let card = if self.results.anchor_top {
            let cx = if ui.state.rtl {
                (anchor_rect.right() - w).clamp(top.x + 12.0, (top.right() - w - 12.0).max(top.x + 12.0))
            } else {
                anchor_rect.x.clamp(top.x + 12.0, (top.right() - w - 12.0).max(top.x + 12.0))
            };
            Rect::new(cx, top.bottom() + 6.0, w, h)
        } else {
            ui.at(bar, bar.w - w - 12.0, w, (bar.y - h - 6.0).max(top.bottom() + 8.0), h)
        };

        // Crisp elevated popover card.
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 4.0, card.w, card.h), 12.0, Color::rgba(0, 0, 0, if t.dark { 0.42 } else { 0.16 }));
        ui.canvas.fill_round_rect(card, 12.0, t.surface);
        ui.canvas.stroke_round_rect(card, 12.0, 1.0, t.border);

        let inner = card.pad(14.0, 12.0, 14.0, 12.0);
        let mut close_now = false;

        // Header row: Title + Close button.
        let close_lbl = tr_s("Close");
        let close_w = (ui.text_width(close_lbl, 12.0, Font::Medium) + 20.0).clamp(58.0, 84.0);
        let title_r = ui.at(inner, 0.0, (inner.w - close_w - 8.0).max(80.0), inner.y, 22.0);
        ui.label(title_r, tr_s("History"), 14.0, Font::Bold, t.ink);
        if ui.button(ui.at(inner, inner.w - close_w, close_w, inner.y - 2.0, 24.0), close_lbl, ButtonKind::Ghost) {
            close_now = true;
        }

        // Single-line 3-tab segmented switcher: Visited | Actions | Results.
        let tab_bar = Rect::new(inner.x, inner.y + 28.0, inner.w, 28.0);
        ui.canvas.fill_round_rect(tab_bar, 7.0, t.inset);
        ui.canvas.stroke_round_rect(tab_bar, 7.0, 1.0, t.border.with_alpha(0.65));
        let seg_w = tab_bar.w / 3.0;
        let nav_count = self.history.visited().len();
        let act_count = self.undo.undo.len() + self.undo.redo.len() + self.history.activity().len();
        let res_count = self.results.records.len();
        let counts = [nav_count, act_count, res_count];
        for (i, &ht) in HistoryTab::ALL.iter().enumerate() {
            let sr = ui.at(tab_bar, i as f32 * seg_w, seg_w, tab_bar.y, tab_bar.h);
            let active = tab == ht;
            let hov = ui.hover(sr);
            if active {
                ui.canvas.fill_round_rect(sr.pad(2.0, 2.0, 2.0, 2.0), 5.5, t.surface);
                ui.canvas.stroke_round_rect(sr.pad(2.0, 2.0, 2.0, 2.0), 5.5, 1.0, t.border.with_alpha(0.75));
            } else if hov {
                ui.canvas.fill_round_rect(sr.pad(2.0, 2.0, 2.0, 2.0), 5.5, t.wash.with_alpha(0.7));
            }
            if hov {
                ui.set_cursor(Cursor::Hand);
            }
            let lbl = if counts[i] > 0 {
                format!("{} ({})", tr_s(ht.label()), counts[i])
            } else {
                tr(ht.label())
            };
            ui.label_center(sr, &lbl, 11.5, if active { Font::Bold } else { Font::Medium }, if active { t.series_strong } else if hov { t.ink } else { t.muted });
            if ui.clicked(sr) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, sr, &lbl, active) {
                self.results.tab = ht;
                if ht == HistoryTab::Results {
                    self.results.refresh_results();
                }
            }
        }

        let body = Rect::new(inner.x, tab_bar.bottom() + 10.0, inner.w, (inner.bottom() - tab_bar.bottom() - 10.0).max(80.0));

        match self.results.tab {
            HistoryTab::Visited => {
                // Quick Back / Forward / Clear bar with crisp pure-vector chevrons.
                let can_back = self.history.can_back();
                let can_fwd = self.history.can_forward();
                let back_txt = tr_s("Back");
                let fwd_txt = tr_s("Forward");
                let bw = (ui.text_width(back_txt, 11.5, Font::Medium) + 32.0).clamp(70.0, 114.0);
                let fw = (ui.text_width(fwd_txt, 11.5, Font::Medium) + 32.0).clamp(78.0, 124.0);
                let back_r = ui.at(body, 0.0, bw, body.y, 26.0);
                let fwd_r = ui.at(body, bw + 6.0, fw, body.y, 26.0);
                let draw_nav_pill = |ui: &mut Ui, r: Rect, txt: &str, back: bool, enabled: bool| -> bool {
                    let hov = ui.hover(r);
                    ui.canvas.fill_round_rect(r, 6.0, if enabled && hov { t.wash } else { t.page });
                    ui.canvas.stroke_round_rect(r, 6.0, 1.0, t.border.with_alpha(if enabled { 0.85 } else { 0.45 }));
                    if enabled && hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let col = if !enabled { t.muted.with_alpha(0.42) } else if hov { t.ink } else { t.ink2 };
                    let tw = ui.text_width(txt, 11.5, Font::Medium);
                    let dx = ((r.w - (12.0 + 4.0 + tw)) * 0.5).max(8.0);
                    if back {
                        super::topbar::draw_chevron_nav(ui, ui.at(r, dx, 12.0, r.y + (r.h - 12.0) * 0.5, 12.0), true, col);
                        ui.label(ui.at(r, dx + 16.0, tw + 2.0, r.y, r.h), txt, 11.5, Font::Medium, col);
                    } else {
                        ui.label(ui.at(r, dx, tw + 2.0, r.y, r.h), txt, 11.5, Font::Medium, col);
                        super::topbar::draw_chevron_nav(ui, ui.at(r, dx + tw + 4.0, 12.0, r.y + (r.h - 12.0) * 0.5, 12.0), false, col);
                    }
                    enabled && ui.clicked(r)
                };
                if draw_nav_pill(ui, back_r, back_txt, true, can_back) {
                    self.back();
                    close_now = true;
                }
                if ui.hover(back_r) {
                    ui.tooltip(back_r, shortcuts(tr_s("Go back (⌘[)")));
                }
                if draw_nav_pill(ui, fwd_r, fwd_txt, false, can_fwd) {
                    self.forward();
                    close_now = true;
                }
                if ui.hover(fwd_r) {
                    ui.tooltip(fwd_r, shortcuts(tr_s("Go forward (⌘])")));
                }
                if !self.history.visited().is_empty() || can_back || can_fwd {
                    let clr = tr_s("Clear");
                    let cw = (ui.text_width(clr, 11.5, Font::Medium) + 18.0).clamp(52.0, 82.0);
                    if ui.button(ui.at(body, body.w - cw, cw, body.y, 26.0), clr, ButtonKind::Ghost) {
                        self.clear_navigation_history();
                    }
                }

                // Current location highlight row.
                let cur_y = body.y + 34.0;
                let cur_box = Rect::new(body.x, cur_y, body.w, 32.0);
                ui.canvas.fill_round_rect(cur_box, 7.0, t.series.with_alpha(if t.dark { 0.16 } else { 0.09 }));
                ui.canvas.stroke_round_rect(cur_box, 7.0, 1.0, t.series.with_alpha(0.32));
                let cur_view = if self.is_welcome() { "Home" } else { self.current() };
                let cur_icon_r = ui.at(cur_box, 10.0, 14.0, cur_box.y + 9.0, 14.0);
                super::icons::draw_for_view(ui, cur_view, cur_icon_r, t.series_strong);
                let cur_name = tr_dyn(display_name(cur_view));
                let cur_tag = tr_s("Current");
                let tag_w = ui.text_width(cur_tag, 10.5, Font::Bold) + 14.0;
                ui.label(ui.at(cur_box, 30.0, (cur_box.w - 40.0 - tag_w).max(60.0), cur_box.y, cur_box.h), &cur_name, 12.5, Font::Bold, t.ink);
                let tag_r = ui.at(cur_box, cur_box.w - tag_w - 8.0, tag_w, cur_box.y + 7.0, 18.0);
                ui.canvas.fill_round_rect(tag_r, 5.0, t.series.with_alpha(0.18));
                ui.label_center(tag_r, cur_tag, 10.0, Font::Bold, t.series_strong);

                // Saved Visited timeline.
                let list_r = Rect::new(body.x, cur_box.bottom() + 8.0, body.w, (body.bottom() - cur_box.bottom() - 8.0).max(40.0));
                let entries: Vec<crate::workspace::NavEntry> = self.history.visited().to_vec();
                if entries.is_empty() {
                    ui.label(list_r, tr_s("Views you visit are saved automatically so you can jump back across sessions."), 12.0, Font::Regular, t.muted);
                } else {
                    let mut jump: Option<Target> = None;
                    let vis_top = list_r.y - 40.0;
                    let vis_bot = list_r.bottom() + 40.0;
                    ui.scroll(id("nav-history-list"), list_r, |ui, a| {
                        let mut y = a.y;
                        for (i, e) in entries.iter().enumerate() {
                            let sub = e.subtitle();
                            let row_h = if sub.is_empty() { 32.0 } else { 44.0 };
                            if y + row_h >= vis_top && y <= vis_bot {
                                let row = Rect::new(a.x, y, (a.w - 4.0).max(100.0), row_h);
                                let hov = ui.hover(row);
                                if hov {
                                    ui.canvas.fill_round_rect(row, 7.0, t.wash);
                                    ui.set_cursor(Cursor::Hand);
                                }
                                let ic = ui.at(row, 8.0, 14.0, row.y + (row_h - 14.0) * 0.5, 14.0);
                                super::icons::draw_for_view(ui, &e.target.view, ic, if hov { t.series_strong } else { t.muted });
                                let when_s = short_when(&e.when);
                                let ww = (ui.text_width(&when_s, 10.5, Font::Mono) + 10.0).min(110.0);
                                let title_w = (row.w - 34.0 - ww).max(60.0);
                                let lbl = tr_dyn(display_name(&e.target.view));
                                if sub.is_empty() {
                                    ui.label(ui.at(row, 28.0, title_w, row.y, row_h), &lbl, 12.5, Font::Medium, if hov { t.ink } else { t.ink2 });
                                } else {
                                    ui.label(ui.at(row, 28.0, title_w, row.y + 5.0, 18.0), &lbl, 12.5, Font::Medium, if hov { t.ink } else { t.ink2 });
                                    ui.label(ui.at(row, 28.0, title_w, row.y + 23.0, 16.0), &sub, 10.5, Font::Regular, t.muted);
                                }
                                ui.label_right(ui.at(row, row.w - ww - 6.0, ww, row.y, row_h), &when_s, 10.5, Font::Mono, t.muted);
                                ui.canvas.fill_rect(Rect::new(row.x + 8.0, row.bottom() - 1.0, (row.w - 16.0).max(0.0), 1.0), t.grid.with_alpha(0.6));
                                if ui.clicked(row) {
                                    jump = Some(e.target.clone());
                                }
                            }
                            let _ = i;
                            y += row_h + 2.0;
                        }
                        y - a.y + 4.0
                    });
                    if let Some(target) = jump {
                        self.go(target);
                        close_now = true;
                    }
                }
            }

            HistoryTab::Actions => {
                let can_u = self.can_undo();
                let can_r = self.can_redo();
                let u_txt = tr_s("Undo");
                let r_txt = tr_s("Redo");
                let uw = (ui.text_width(u_txt, 11.5, Font::Medium) + 34.0).clamp(72.0, 116.0);
                let rw = (ui.text_width(r_txt, 11.5, Font::Medium) + 34.0).clamp(72.0, 116.0);
                let ur = ui.at(body, 0.0, uw, body.y, 26.0);
                let rr = ui.at(body, uw + 6.0, rw, body.y, 26.0);
                let draw_ur_pill = |ui: &mut Ui, r: Rect, txt: &str, undo: bool, enabled: bool| -> bool {
                    let hov = ui.hover(r);
                    ui.canvas.fill_round_rect(r, 6.0, if enabled && hov { t.wash } else { t.page });
                    ui.canvas.stroke_round_rect(r, 6.0, 1.0, t.border.with_alpha(if enabled { 0.85 } else { 0.45 }));
                    if enabled && hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let col = if !enabled { t.muted.with_alpha(0.42) } else if hov { t.ink } else { t.ink2 };
                    let tw = ui.text_width(txt, 11.5, Font::Medium);
                    let dx = ((r.w - (12.0 + 5.0 + tw)) * 0.5).max(8.0);
                    super::topbar::draw_undo_redo_icon(ui, ui.at(r, dx, 12.0, r.y + (r.h - 12.0) * 0.5, 12.0), undo, col);
                    ui.label(ui.at(r, dx + 17.0, tw + 2.0, r.y, r.h), txt, 11.5, Font::Medium, col);
                    enabled && ui.clicked(r)
                };
                if draw_ur_pill(ui, ur, u_txt, true, can_u) {
                    self.undo();
                }
                if ui.hover(ur) {
                    let tip = self
                        .undo_label()
                        .map(|l| shortcuts(&trf("Undo: {} (⌘Z)", &[&l])))
                        .unwrap_or_else(|| shortcuts(tr_s("Nothing to undo (⌘Z)")));
                    ui.tooltip(ur, tip);
                }
                if draw_ur_pill(ui, rr, r_txt, false, can_r) {
                    self.redo();
                }
                if ui.hover(rr) {
                    let tip = self
                        .redo_label()
                        .map(|l| shortcuts(&trf("Redo: {} (⇧⌘Z)", &[&l])))
                        .unwrap_or_else(|| shortcuts(tr_s("Nothing to redo (⇧⌘Z)")));
                    ui.tooltip(rr, tip);
                }
                if can_u || can_r || !self.history.activity().is_empty() {
                    let clr = tr_s("Clear");
                    let cw = (ui.text_width(clr, 11.5, Font::Medium) + 18.0).clamp(52.0, 82.0);
                    if ui.button(ui.at(body, body.w - cw, cw, body.y, 26.0), clr, ButtonKind::Ghost) {
                        self.clear_action_history();
                    }
                }

                let list_r = Rect::new(body.x, body.y + 34.0, body.w, (body.h - 34.0).max(40.0));
                let redo_items: Vec<(String, String, String)> = self
                    .undo
                    .redo
                    .iter()
                    .map(|e| (e.label.clone(), e.view.clone(), e.when.clone()))
                    .collect();
                let undo_items: Vec<(String, String, String)> = self
                    .undo
                    .undo
                    .iter()
                    .rev()
                    .map(|e| (e.label.clone(), e.view.clone(), e.when.clone()))
                    .collect();
                let saved_act: Vec<crate::workspace::ActivityEntry> = self.history.activity().to_vec();

                if redo_items.is_empty() && undo_items.is_empty() && saved_act.is_empty() {
                    ui.label(
                        list_r,
                        tr_s("Edits, layout switches, settings changes, and recipe steps are recorded here for Undo / Redo."),
                        12.0,
                        Font::Regular,
                        t.muted,
                    );
                } else {
                    let mut redo_steps: Option<usize> = None;
                    let mut undo_steps: Option<usize> = None;
                    let vis_top = list_r.y - 40.0;
                    let vis_bot = list_r.bottom() + 40.0;
                    ui.scroll(id("action-history-list"), list_r, |ui, a| {
                        let mut y = a.y;
                        let aw = (a.w - 4.0).max(100.0);

                        // 1. Redoable future steps (furthest future first, click to redo up to step).
                        if !redo_items.is_empty() {
                            ui.label(Rect::new(a.x + 4.0, y, aw, 18.0), tr_s("REDO STACK"), 10.0, Font::Bold, t.muted);
                            y += 20.0;
                            let n_redo = redo_items.len();
                            for (idx, (lbl, view, when)) in redo_items.iter().enumerate() {
                                let row = Rect::new(a.x, y, aw, 32.0);
                                if y + 32.0 >= vis_top && y <= vis_bot {
                                    let hov = ui.hover(row);
                                    if hov {
                                        ui.canvas.fill_round_rect(row, 6.0, t.wash);
                                        ui.set_cursor(Cursor::Hand);
                                    }
                                    super::topbar::draw_undo_redo_icon(ui, ui.at(row, 8.0, 12.0, row.y + 10.0, 12.0), false, if hov { t.ink } else { t.muted });
                                    let ws = short_when(when);
                                    let ww = (ui.text_width(&ws, 10.0, Font::Mono) + 10.0).min(90.0);
                                    let txt = if view.is_empty() { lbl.clone() } else { format!("{lbl} · {}", tr_dyn(display_name(view))) };
                                    ui.label(ui.at(row, 28.0, (aw - 36.0 - ww).max(60.0), row.y, 32.0), &txt, 12.0, Font::Regular, if hov { t.ink } else { t.muted });
                                    ui.label_right(ui.at(row, aw - ww - 6.0, ww, row.y, 32.0), &ws, 10.0, Font::Mono, t.muted);
                                    if ui.clicked(row) {
                                        // Redo stack's top is `n_redo - 1`; clicking index `idx` redoes `n_redo - idx` steps.
                                        redo_steps = Some(n_redo - idx);
                                    }
                                }
                                y += 34.0;
                            }
                            y += 4.0;
                        }

                        // 2. Active Undo stack (newest first, click to undo back through step).
                        if !undo_items.is_empty() {
                            ui.label(Rect::new(a.x + 4.0, y, aw, 18.0), tr_s("UNDO STACK (CLICK TO REVERT)"), 10.0, Font::Bold, t.series_strong);
                            y += 20.0;
                            for (idx, (lbl, view, when)) in undo_items.iter().enumerate() {
                                let row = Rect::new(a.x, y, aw, 34.0);
                                if y + 34.0 >= vis_top && y <= vis_bot {
                                    let hov = ui.hover(row);
                                    let bg = if idx == 0 {
                                        t.series.with_alpha(if t.dark { 0.14 } else { 0.08 })
                                    } else if hov {
                                        t.wash
                                    } else {
                                        Color::rgba(0, 0, 0, 0.0)
                                    };
                                    if bg.a > 0.0 {
                                        ui.canvas.fill_round_rect(row, 6.0, bg);
                                    }
                                    if hov {
                                        ui.set_cursor(Cursor::Hand);
                                    }
                                    super::topbar::draw_undo_redo_icon(ui, ui.at(row, 8.0, 12.0, row.y + 11.0, 12.0), true, if idx == 0 || hov { t.series_strong } else { t.muted });
                                    let ws = short_when(when);
                                    let ww = (ui.text_width(&ws, 10.0, Font::Mono) + 10.0).min(90.0);
                                    let txt = if view.is_empty() { lbl.clone() } else { format!("{lbl} · {}", tr_dyn(display_name(view))) };
                                    ui.label(ui.at(row, 28.0, (aw - 36.0 - ww).max(60.0), row.y, 34.0), &txt, 12.0, if idx == 0 { Font::Medium } else { Font::Regular }, if idx == 0 || hov { t.ink } else { t.ink2 });
                                    ui.label_right(ui.at(row, aw - ww - 6.0, ww, row.y, 34.0), &ws, 10.0, Font::Mono, t.muted);
                                    ui.canvas.fill_rect(Rect::new(row.x + 8.0, row.bottom() - 1.0, (row.w - 16.0).max(0.0), 1.0), t.grid.with_alpha(0.6));
                                    if ui.clicked(row) {
                                        undo_steps = Some(idx + 1);
                                    }
                                }
                                y += 36.0;
                            }
                            y += 6.0;
                        }

                        // 3. Saved chronological activity log (persisted across restarts).
                        if !saved_act.is_empty() {
                            ui.label(Rect::new(a.x + 4.0, y, aw, 18.0), tr_s("SAVED ACTIVITY LOG"), 10.0, Font::Bold, t.muted);
                            y += 20.0;
                            for act in &saved_act {
                                let row = Rect::new(a.x, y, aw, 30.0);
                                if y + 30.0 >= vis_top && y <= vis_bot {
                                    let ic = ui.at(row, 8.0, 12.0, row.y + 9.0, 12.0);
                                    if !act.view.is_empty() {
                                        super::icons::draw_for_view(ui, &act.view, ic, t.muted);
                                    } else {
                                        ui.canvas.fill_circle(ic.x + 6.0, ic.y + 6.0, 2.5, t.muted);
                                    }
                                    let ws = short_when(&act.when);
                                    let ww = (ui.text_width(&ws, 10.0, Font::Mono) + 10.0).min(90.0);
                                    ui.label(ui.at(row, 26.0, (aw - 34.0 - ww).max(60.0), row.y, 30.0), &act.label, 11.5, Font::Regular, t.ink2);
                                    ui.label_right(ui.at(row, aw - ww - 6.0, ww, row.y, 30.0), &ws, 10.0, Font::Mono, t.muted);
                                    ui.canvas.fill_rect(Rect::new(row.x + 8.0, row.bottom() - 1.0, (row.w - 16.0).max(0.0), 1.0), t.grid.with_alpha(0.5));
                                }
                                y += 31.0;
                            }
                        }

                        y - a.y + 4.0
                    });
                    if let Some(steps) = redo_steps {
                        for _ in 0..steps {
                            if !self.redo() {
                                break;
                            }
                        }
                    } else if let Some(steps) = undo_steps {
                        for _ in 0..steps {
                            if !self.undo() {
                                break;
                            }
                        }
                    }
                }
            }

            HistoryTab::Results => {
                let exp_lbl = tr("Export report…");
                let exp_w = ui.button_width(&exp_lbl).clamp(112.0, 152.0);
                ui.label(ui.at(body, 0.0, (body.w - exp_w - 8.0).max(80.0), body.y + 2.0, 18.0), &tr("Tick two runs of the same kind to compare them."), 11.5, Font::Regular, t.muted);
                if ui.button(ui.at(body, body.w - exp_w, exp_w, body.y - 2.0, 24.0), &exp_lbl, ButtonKind::Normal) {
                    self.close_overlays();
                    self.port.show(super::port::Tab::Export);
                    return;
                }
                let list_top = body.y + 28.0;
                let compare_h = if self.results.pair().is_some() { 150.0f32.min((body.bottom() - list_top - 60.0).max(0.0)) } else { 0.0 };
                let list = Rect::new(body.x, list_top, body.w, (body.bottom() - list_top - compare_h).max(40.0));
                if self.results.records.is_empty() {
                    ui.label(list, &tr("Nothing yet: benchmarks, generations in Live and perplexity measurements appear here."), 12.0, Font::Regular, t.muted);
                }
                if self.results.summary_lang != crate::lang::code() || self.results.summaries.len() != self.results.records.len() {
                    self.results.rebuild_summaries();
                }
                let mut clicked = None;
                let mut trace_pick: Option<String> = None;
                let summaries = &self.results.summaries;
                let picked = &self.results.picked;
                let ask_w = crate::components::ask::width(ui);
                let ask_q = tr("What does this result tell me?");
                let trace_lbl = tr("Trace");
                let trace_tip = tr("Open this run as a trace in Agent lab");
                let tw = ui.text_width(&trace_lbl, 11.0, Font::Medium) + 16.0;
                let vis_top = list.y - 30.0;
                let vis_bot = list.bottom() + 30.0;
                ui.scroll(id("results-history"), list, |ui, a| {
                    for (i, sum) in summaries.iter().enumerate() {
                        let y = a.y + i as f32 * 30.0;
                        if y + 28.0 < vis_top || y > vis_bot {
                            continue;
                        }
                        let row = Rect::new(a.x, y, a.w, 28.0);
                        let mut on = picked.iter().any(|p| p == &sum.id);
                        if ui.checkbox(ui.at(row, 0.0, 22.0, y, 28.0), "", &mut on) {
                            clicked = Some(i);
                        }
                        ui.label(ui.at(row, 28.0, row.w * 0.62 - 28.0, y + 5.0, 18.0), &sum.what, 12.0, Font::Regular, t.ink);
                        if sum.traceable {
                            let tr_r = ui.at(row, row.w - ask_w - tw - 6.0, tw, y + 4.0, 20.0);
                            if ui.button(tr_r, &trace_lbl, ButtonKind::Ghost) {
                                trace_pick = Some(sum.id.clone());
                            }
                            ui.tooltip(tr_r, trace_tip.clone());
                        }
                        let right_w = ask_w + if sum.traceable { tw + 6.0 } else { 0.0 };
                        ui.label_right(ui.at(row, row.w * 0.62, (row.w * 0.38 - right_w - 6.0).max(20.0), y + 5.0, 18.0), &sum.right, 11.0, Font::Regular, t.muted);
                        crate::components::ask::pill(ui, ui.at(row, row.w - ask_w, ask_w, y + 4.0, 20.0), &ask_q, &sum.ask_label, &sum.ask_data);
                        ui.canvas.fill_rect(Rect::new(row.x, row.bottom(), row.w, 1.0), t.grid);
                    }
                    summaries.len() as f32 * 30.0
                });
                if let Some(id) = trace_pick {
                    crate::agentlab::request_open(&format!("result:{id}"));
                    self.results.open = false;
                    self.go(Target { view: "Agent lab".into(), ..Default::default() });
                }
                if let Some(i) = clicked {
                    if let Some(r) = self.results.records.get(i).cloned() {
                        self.results.pick(&r);
                    }
                }
                if let Some((a, b)) = self.results.pair() {
                    let (a, b) = (a.clone(), b.clone());
                    let cr = Rect::new(body.x, body.bottom() - compare_h + 8.0, body.w, compare_h - 8.0);
                    ui.canvas.fill_rect(Rect::new(cr.x, cr.y - 4.0, cr.w, 1.0), t.border);
                    let mut lx = 0.0;
                    for (k, rec) in [&a, &b].into_iter().enumerate() {
                        ui.canvas.fill_round_rect(ui.at(cr, lx, 10.0, cr.y + 4.0, 10.0), 2.0, t.palette[k]);
                        let label = format!("{} · {}", rec.when, rec.title);
                        let w = (ui.text_width(&label, 11.0, Font::Regular) + 8.0).min(cr.w / 2.0 - 20.0);
                        ui.label(ui.at(cr, lx + 14.0, w, cr.y, 18.0), &label, 11.0, Font::Regular, t.ink2);
                        lx += w + 30.0;
                    }
                    compare_rows(ui, cr.pad(0.0, 24.0, 0.0, 0.0), &a, &b);
                }
            }
        }

        let outside_click = ui.input.pressed
            && !ui.hover(card)
            && !ui.hover(anchor_rect)
            && !(self.results.anchor_top && ui.hover(top));
        if close_now || (allow_escape && ui.input.key(modeldive_ui::Key::Escape)) || outside_click {
            self.results.open = false;
        }
    }
}
