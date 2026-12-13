//! The results history, opened from the status bar: every stored run (benchmarks, generations,
//! perplexity measurements…), newest first. Tick two runs of the same kind to compare them metric
//! by metric, side by side as in the Benchmark view.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::lang::{tr, tr_dyn, trf};
use crate::results::{self, Record};
use crate::Studio;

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
    records: Vec<Record>,
    summaries: Vec<RowSummary>,
    summary_lang: &'static str,
    /// Ids of the ticked runs (at most two).
    picked: Vec<String>,
}

impl History {
    pub fn toggle(&mut self) {
        self.open = !self.open;
        if self.open {
            self.records = results::load("");
            self.records.reverse();
            self.picked.retain(|p| self.records.iter().any(|r| &r.id == p));
            self.rebuild_summaries();
        }
    }

    fn rebuild_summaries(&mut self) {
        self.summary_lang = crate::lang::code();
        self.summaries = self
            .records
            .iter()
            .map(|rec| {
                let what = format!("{} · {} · {}", tr_dyn(&rec.kind), rec.model, rec.title);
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
        // Whether more is better depends on the measure, so the change is shown plainly.
        let sign = if *change > 0.0 { "+" } else { "" };
        ui.label_right(ui.at(r, r.w - delta_w, delta_w, y, 16.0), &format!("{sign}{}", crate::util::num(*change)), 11.0, Font::Mono, t.ink2);
    }
}

impl Studio {
    /// The results history over the status bar.
    pub(crate) fn history_popover(&mut self, ui: &mut Ui, bar: Rect, allow_escape: bool) {
        let t = ui.theme.clone();
        let w = 640.0f32.min((bar.w - 24.0).max(220.0));
        let max_h = (bar.y - 16.0).max(160.0);
        let h = 460.0f32.min((bar.y - 80.0).max(160.0)).min(max_h);
        let card = ui.at(bar, bar.w - w - 12.0, w, (bar.y - h - 6.0).max(8.0), h);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 3.0, card.w, card.h), 10.0, Color::rgba(0, 0, 0, 0.18));
        ui.canvas.fill_round_rect(card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);
        let inner = card.pad(14.0, 10.0, 14.0, 10.0);
        let exp_lbl = tr("Export report…");
        let exp_w = ui.button_width(&exp_lbl).clamp(112.0, 152.0);
        let title_r = ui.at(inner, 0.0, (inner.w - 92.0 - exp_w).max(80.0), inner.y, 20.0);
        ui.canvas.push_clip(title_r);
        ui.label(title_r, &tr("Results history"), 13.0, Font::Bold, t.ink);
        ui.canvas.pop_clip();
        ui.label(ui.at(inner, 0.0, inner.w, inner.y + 20.0, 18.0), &tr("Tick two runs of the same kind to compare them."), 11.5, Font::Regular, t.muted);
        let list_top = inner.y + 44.0;
        let compare_h = if self.results.pair().is_some() { 150.0f32.min((inner.bottom() - list_top - 60.0).max(0.0)) } else { 0.0 };
        let list = Rect::new(inner.x, list_top, inner.w, (inner.bottom() - list_top - compare_h).max(40.0));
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
            self.go(crate::workspace::Target { view: "Agent lab".into(), ..Default::default() });
        }
        if let Some(i) = clicked {
            if let Some(r) = self.results.records.get(i).cloned() {
                self.results.pick(&r);
            }
        }
        if let Some((a, b)) = self.results.pair() {
            let (a, b) = (a.clone(), b.clone());
            let cr = Rect::new(inner.x, inner.bottom() - compare_h + 8.0, inner.w, compare_h - 8.0);
            ui.canvas.fill_rect(Rect::new(cr.x, cr.y - 4.0, cr.w, 1.0), t.border);
            // Which colour is which run.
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
        if ui.button(ui.at(inner, inner.w - 84.0 - exp_w, exp_w, inner.y - 2.0, 24.0), &exp_lbl, ButtonKind::Normal) {
            self.close_overlays();
            self.port.show(super::port::Tab::Export);
        }
        if ui.button(ui.at(inner, inner.w - 80.0, 80.0, inner.y - 2.0, 24.0), &tr("Close"), ButtonKind::Ghost) || (allow_escape && ui.input.key(modeldive_ui::Key::Escape)) || (ui.input.pressed && !ui.hover(card) && !ui.hover(bar)) {
            self.results.open = false;
        }
    }
}
