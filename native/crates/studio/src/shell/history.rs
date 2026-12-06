//! The results history, opened from the status bar: every stored run (benchmarks, generations,
//! perplexity measurements…), newest first. Tick two runs of the same kind to compare them metric
//! by metric, side by side as in the Benchmark view.

use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use crate::lang::{tr, tr_dyn, trf};
use crate::results::{self, Record};
use crate::Studio;

/// The popover's state, kept by the studio.
#[derive(Default)]
pub struct History {
    pub open: bool,
    records: Vec<Record>,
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
        }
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
        let w = 640.0f32.min(bar.w - 24.0);
        let h = 460.0f32.min(bar.y - 80.0);
        let card = ui.at(bar, bar.w - w - 12.0, w, bar.y - h - 6.0, h);
        ui.canvas.fill_round_rect(Rect::new(card.x, card.y + 3.0, card.w, card.h), 10.0, Color::rgba(0, 0, 0, 0.18));
        ui.canvas.fill_round_rect(card, 10.0, t.surface);
        ui.canvas.stroke_round_rect(card, 10.0, 1.0, t.border);
        let inner = card.pad(14.0, 10.0, 14.0, 10.0);
        ui.label(ui.at(inner, 0.0, inner.w, inner.y, 20.0), &tr("Results history"), 13.0, Font::Bold, t.ink);
        ui.label(ui.at(inner, 0.0, inner.w, inner.y + 20.0, 18.0), &tr("Tick two runs of the same kind to compare them."), 11.5, Font::Regular, t.muted);
        let list_top = inner.y + 44.0;
        let compare_h = if self.results.pair().is_some() { 150.0 } else { 0.0 };
        let list = Rect::new(inner.x, list_top, inner.w, inner.bottom() - list_top - compare_h);
        if self.results.records.is_empty() {
            ui.label(list, &tr("Nothing yet: benchmarks, generations in Live and perplexity measurements appear here."), 12.0, Font::Regular, t.muted);
        }
        let records = self.results.records.clone();
        let mut clicked = None;
        let mut trace_pick: Option<String> = None;
        let picked = self.results.picked.clone();
        ui.scroll(id("results-history"), list, |ui, a| {
            for (i, rec) in records.iter().enumerate() {
                let y = a.y + i as f32 * 30.0;
                let row = Rect::new(a.x, y, a.w, 28.0);
                let mut on = picked.contains(&rec.id);
                if ui.checkbox(ui.at(row, 0.0, 22.0, y, 28.0), "", &mut on) {
                    clicked = Some(i);
                }
                let what = format!("{} · {} · {}", tr_dyn(&rec.kind), rec.model, rec.title);
                ui.label(ui.at(row, 28.0, row.w * 0.62 - 28.0, y + 5.0, 18.0), &what, 12.0, Font::Regular, t.ink);
                let first = rec.metrics.first().map(|(k, v)| format!("{} {}", tr_dyn(k), crate::util::num(*v))).unwrap_or_default();
                let ask_w = crate::components::ask::width(ui);
                // Runs made of steps (pipelines, investigations, model surgery) open as a trace.
                let trace = crate::agentlab::traceable(rec);
                let tl = tr("Trace");
                let tw = if trace { ui.text_width(&tl, 11.0, Font::Medium) + 16.0 } else { 0.0 };
                if trace {
                    let tr_r = ui.at(row, row.w - ask_w - tw - 6.0, tw, y + 4.0, 20.0);
                    if ui.button(tr_r, &tl, ButtonKind::Ghost) {
                        trace_pick = Some(rec.id.clone());
                    }
                    ui.tooltip(tr_r, tr("Open this run as a trace in Agent lab"));
                }
                let right_w = ask_w + if trace { tw + 6.0 } else { 0.0 };
                ui.label_right(ui.at(row, row.w * 0.62, (row.w * 0.38 - right_w - 6.0).max(20.0), y + 5.0, 18.0), &format!("{first}  ·  {}", rec.when), 11.0, Font::Regular, t.muted);
                let metrics: Vec<String> = rec.metrics.iter().map(|(k, v)| format!("{k}: {}", crate::util::num(*v))).collect();
                let data = format!("result kind: {}\nmodel: {}\nwhat: {}\nwhen: {}\nmetrics: {}\ndetail: {}", rec.kind, rec.model, rec.title, rec.when, metrics.join(", "), rec.detail.to_compact().chars().take(3000).collect::<String>());
                crate::components::ask::pill(ui, ui.at(row, row.w - ask_w, ask_w, y + 4.0, 20.0), &tr("What does this result tell me?"), &trf("result {}", &[&rec.title]), &data);
                ui.canvas.fill_rect(Rect::new(row.x, row.bottom(), row.w, 1.0), t.grid);
            }
            records.len() as f32 * 30.0
        });
        if let Some(id) = trace_pick {
            crate::agentlab::request_open(&format!("result:{id}"));
            self.results.open = false;
            self.go(crate::workspace::Target { view: "Agent lab".into(), ..Default::default() });
        }
        if let Some(i) = clicked {
            if let Some(r) = records.get(i) {
                self.results.pick(r);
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
        let exp_lbl = tr("Export report…");
        let exp_w = ui.button_width(&exp_lbl).clamp(112.0, 152.0);
        if ui.button(ui.at(inner, inner.w - 84.0 - exp_w, exp_w, inner.y - 2.0, 24.0), &exp_lbl, ButtonKind::Normal) {
            self.results.open = false;
            self.port.show(super::port::Tab::Export);
        }
        if ui.button(ui.at(inner, inner.w - 80.0, 80.0, inner.y - 2.0, 24.0), &tr("Close"), ButtonKind::Ghost) || (allow_escape && ui.input.key(modeldive_ui::Key::Escape)) || (ui.input.pressed && !ui.hover(card) && !ui.hover(bar)) {
            self.results.open = false;
        }
    }
}
