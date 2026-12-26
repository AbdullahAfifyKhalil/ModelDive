//! How Data prep looks: the open bar, the profile, the step form, checks, wrong labels and the
//! recipe. The state and the work are in `datatk`.

use std::path::Path;

use modeldive_core::datatk::{self, ops, Data, Recipe};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::super::depth_parts::{bar, warn};
use super::draw::{self, short};
use super::steps::{self, Col, STEPS};
use super::{default_output, media_column, DataPrep, CHARTS, TABS};
use crate::components::table::{Column, Value};
use crate::components::{act, practice};
use crate::jobs::Job;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::Ctx;

/// The checks, in the order of their buttons.
pub const CHECKS: [(&str, &str); 3] = [("splits", mark("Train and test")), ("anomalies", mark("Unusual rows")), ("schema", mark("Rules of the columns"))];

fn num(j: &Json, k: &str) -> f64 {
    j.get(k).and_then(Json::as_f64).unwrap_or(f64::NAN)
}

fn text<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(Json::as_str).unwrap_or("")
}

fn list<'a>(j: &'a Json, k: &str) -> &'a [Json] {
    j.get(k).and_then(Json::as_array).unwrap_or(&[])
}

/// The result in a sentence, with a bar in the colour of how it is.
fn reading(ui: &mut Ui, r: Rect, s: &str, fine: bool) -> f32 {
    let t = ui.theme.clone();
    let w = (r.w - 12.0).min(860.0);
    let h = ui.paragraph_height(w, s, 13.0, Font::Medium);
    let line = ui.at(r, 0.0, 3.0, r.y + 1.0, h);
    ui.canvas.fill_round_rect(line, 1.5, if fine { t.good } else { t.warning });
    let at = ui.at(r, 12.0, w, r.y, h);
    ui.paragraph(at, s, 13.0, Font::Medium, t.ink);
    h + 12.0
}

impl DataPrep {
    /// The file, undo and redo, and the practice table. Returns the space under them.
    pub(super) fn draw_bar(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> Rect {
        let words = [tr("Choose…"), tr("Undo"), tr("Redo")];
        let ws: Vec<f32> = words.iter().map(|w| crate::views::button_width(ui, w, 70.0)).collect();
        let need = ws.iter().sum::<f32>() + 8.0 * ws.len() as f32;
        let two = r.w - need < 240.0;
        let field_w = if two { r.w } else { r.w - need };
        if act::text_field(ui, "open", id("dtk-path"), ui.at(r, 0.0, field_w, r.y, 32.0), &mut self.path, &tr("A table: CSV, TSV, JSON lines, JSON, Parquet or Arrow")) {
            let p = self.path.clone();
            self.open(&p);
        }
        let (mut x, y) = if two { (0.0, r.y + 40.0) } else { (field_w + 8.0, r.y) };
        let can = [true, self.hist.as_ref().is_some_and(|h| h.cursor > 0), self.hist.as_ref().is_some_and(|h| h.cursor < h.recipe.steps.len())];
        for (k, action) in ["open", "undo", "redo"].into_iter().enumerate() {
            if act::button_enabled(ui, action, ui.at(r, x, ws[k], y, 32.0), &words[k], ButtonKind::Normal, can[k]) {
                if k == 0 {
                    self.choosing = true;
                    modeldive_ui::request_open(false);
                } else {
                    use crate::views::View;
                    self.act(ctx, action, &Json::Null);
                }
            }
            x += ws[k] + 8.0;
        }
        let mut y = y + 40.0;
        if r.h > 520.0 {
            let (chosen, h) = practice::row(ui, Rect::new(r.x, y, r.w, 28.0), &["clean", "table"]);
            match chosen {
                Some(Ok(p)) => self.open(&p),
                Some(Err(e)) => self.error = Some(e),
                None => {}
            }
            y += h + 4.0;
        }
        modeldive_ui::audit::bind("tab");
        if let Some(k) = crate::views::segmented_strip(ui, "dtk-tabs", Rect::new(r.x, y, r.w, 30.0), &TABS, self.tab) {
            self.tab = k;
            self.error = None;
            self.notice = None;
        }
        Rect::new(r.x, y + 42.0, r.w, (r.bottom() - y - 42.0).max(80.0))
    }

    /// Record several steps, one after the other; the first that fails stops them.
    pub(super) fn push_all(&mut self, all: Vec<Json>) {
        self.error = None;
        for s in all {
            if let Err(e) = self.push_step(s) {
                self.error = Some(e);
                return;
            }
        }
    }

    pub(super) fn found(&mut self) -> steps::Faults {
        let Some(h) = &self.hist else { return Default::default() };
        let key = (h.cursor, h.recipe.steps.len());
        if self.faults.as_ref().map(|f| f.0) != Some(key) {
            self.faults = Some((key, steps::faults(h.current())));
        }
        self.faults.as_ref().map(|f| f.1.clone()).unwrap_or_default()
    }

    /// What the table needs, in a sentence, with one button that does it.
    fn draw_needs(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let bad = self.found();
        let Some(h) = &self.hist else { return 0.0 };
        let f = h.current();
        let mut h = reading(ui, r, &bad.sentence(f.rows(), f.cols.len()), bad.none());
        let mend = bad.mend();
        if !mend.is_empty() {
            let label = tr("Clean it");
            let w = ui.button_width(&label);
            let b = ui.at(r, 12.0, w, r.y + h - 4.0, 30.0);
            let tip = mend.iter().map(steps::words).collect::<Vec<_>>().join("\n");
            ui.tooltip(b, tip.clone());
            if act::button(ui, "clean", b, &label, ButtonKind::Primary) {
                self.push_all(mend);
            }
            let t = ui.theme.clone();
            let at = ui.at(r, w + 24.0, (r.w - w - 24.0).max(60.0), b.y, 30.0);
            let line = tip.replace('\n', " · ");
            if ui.text_width(&line, 12.0, Font::Regular) <= at.w {
                ui.label(at, &line, 12.0, Font::Regular, t.muted);
            }
            h += 38.0;
        }
        h
    }

    pub(super) fn draw_profile(&mut self, ui: &mut Ui, r: Rect) {
        let whole = self.whole_profile();
        let p = self.profile_now().cloned().unwrap_or(Json::Null);
        let steps_done = self.hist.as_ref().map_or(0, |h| h.cursor);
        ui.scroll(id("dtk-profile"), r, |ui, a| {
            let t = ui.theme.clone();
            let mut y = a.y + self.draw_needs(ui, a);
            if let Some((w, done, k)) = &whole {
                // The file is only another thing than the rows in memory when it is larger or a step ran.
                if !*done {
                    ui.progress(ui.at(a, 0.0, 180.0, y + 6.0, 5.0), *k);
                    ui.label(ui.at(a, 192.0, a.w - 192.0, y, 18.0), &tr("Reading the whole file"), 12.0, Font::Regular, t.muted);
                    y += 24.0;
                } else if steps_done > 0 || num(w, "rows") > num(&p, "rows") {
                    let s = trf("The file itself has {} rows, {} of them repeated. The steps have not changed it.", &[&short(num(w, "rows")), &short(num(w, "duplicate_rows"))]);
                    y += ui.paragraph(ui.at(a, 12.0, (a.w - 12.0).min(860.0), y, 18.0), &s, 12.0, Font::Regular, t.muted) + 8.0;
                }
            }
            if let Some(im) = p.get("imbalance").filter(|x| !x.is_null()) {
                let ratio = num(im, "ratio");
                if ratio >= 3.0 {
                    let s = trf("In {}, the most common value appears {} times as often as the rarest. A model may learn to say the common one always.", &[&text(im, "column"), &short(ratio)]);
                    y += warn(ui, Rect::new(a.x, y, a.w, 20.0), &s);
                }
            }
            let beside = a.w >= 900.0;
            let cols = list(&p, "column_profiles");
            let table_w = if beside { a.w * 0.64 } else { a.w };
            let th = draw::columns_table(ui, ui.at(a, 0.0, table_w, y, 40.0), cols);
            let (hx, hw, hy) = if beside { (table_w + 18.0, a.w - table_w - 18.0, y) } else { (0.0, a.w.min(460.0), y + th + 14.0) };
            let c = p.get("correlations").cloned().unwrap_or(Json::Null);
            let hh = draw::links(ui, ui.at(a, hx, hw, hy, 400.0), &c);
            let end = if beside { y + th.max(hh) } else { hy + hh };
            end - a.y + 12.0
        });
    }

    pub(super) fn draw_steps(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let wide = r.w >= 820.0;
        let side_w = if wide { 236.0 } else { 0.0 };
        if wide {
            let side = ui.at(r, 0.0, side_w, r.y, r.h);
            ui.scroll(id("dtk-steps"), side, |ui, a| {
                let mut y = a.y;
                let mut group = "";
                for (k, s) in STEPS.iter().enumerate() {
                    if s.group != group {
                        group = s.group;
                        y += if k > 0 { 8.0 } else { 0.0 };
                        ui.label(ui.at(a, 8.0, a.w - 8.0, y, 18.0), &tr(group), 11.5, Font::Medium, t.muted);
                        y += 22.0;
                    }
                    let row = Rect::new(a.x, y, a.w - 6.0, 27.0);
                    let on = self.form.step == k;
                    let hov = ui.hover(row);
                    if on || hov {
                        ui.canvas.fill_round_rect(row, 6.0, if on { t.series.with_alpha(0.14) } else { t.wash });
                    }
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    let label = tr(s.label);
                    ui.label(ui.at(row, 10.0, row.w - 14.0, row.y, row.h), &label, 12.5, if on { Font::Medium } else { Font::Regular }, if on { t.series_strong } else { t.ink });
                    modeldive_ui::audit::bind("step");
                    if ui.clicked(row) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, row, &label, on) {
                        self.choose_step(k);
                    }
                    y += 28.0;
                }
                y - a.y + 8.0
            });
        }
        let main = ui.at(r, if wide { side_w + 16.0 } else { 0.0 }, r.w - if wide { side_w + 16.0 } else { 0.0 }, r.y, r.h);
        let mut y = main.y;
        if !wide {
            let names: Vec<String> = STEPS.iter().map(|s| format!("{}: {}", tr(s.group), tr(s.label))).collect();
            if let Some(k) = act::dropdown(ui, "step", id("dtk-step-pick"), ui.at(main, 0.0, main.w.min(420.0), y, 30.0), &names, self.form.step) {
                self.choose_step(k);
            }
            y += 38.0;
        }
        y += self.draw_form(ui, Rect::new(main.x, y, main.w, main.bottom() - y));
        y += self.draw_done(ui, ctx, Rect::new(main.x, y, main.w, 30.0));
        // The rows as they are now.
        let Some(h) = &self.hist else { return };
        let f = h.current();
        ui.label(ui.at(main, 0.0, main.w, y, 18.0), &trf("The table now: {} rows, {} columns", &[&f.rows(), &f.cols.len()]), 12.5, Font::Medium, t.ink2);
        y += 24.0;
        let area = Rect::new(main.x, y, main.w, (main.bottom() - y).max(90.0));
        let most = ((area.w / 92.0) as usize).clamp(3, 14).min(f.cols.len());
        let cols: Vec<Column> = f.cols.iter().take(most).map(|c| Column::named(&c.name, 1.0)).collect();
        let cell = |r: usize, c: usize| -> Value {
            match f.cols[c].data.cell(r) {
                datatk::frame::Cell::Num(v) => Value::Num(v, steps::shown(datatk::frame::Cell::Num(v), 0)),
                // An empty cell stands under the numbers of its column.
                x @ datatk::frame::Cell::Null if matches!(f.cols[c].data, Data::Num(_)) => Value::Num(f64::NAN, steps::shown(x, 80)),
                x => Value::Text(steps::shown(x, 80)),
            }
        };
        ui.card(area);
        self.table.draw(ui, ctx, "dtk-rows", area.inset(6.0), &cols, f.rows().min(2000), 25.0, &cell, None);
    }

    fn choose_step(&mut self, k: usize) {
        self.form = super::Form { step: k, ..Default::default() };
        self.error = None;
        if let Some(h) = &self.hist {
            let f = h.current();
            let names = f.names();
            let of = |c: Option<String>| c.and_then(|c| names.iter().position(|n| *n == c)).map_or(0, |i| i + 1);
            self.form.column = match STEPS[k].col {
                Col::Label => of(steps::label_of(f)),
                Col::Files(pics) => of(media_column(f, pics)),
                Col::One if STEPS[k].op == "encode" => of(steps::label_of(f)),
                Col::One => 1.min(names.len()),
                _ => 0,
            };
            if STEPS[k].op == "derive" {
                let n = steps::numbers_of(f);
                if n.len() >= 2 {
                    self.form.text = format!("ratio = {} / {}", n[0], n[1]);
                }
            } else if STEPS[k].op == "filter" {
                if let Some(c) = steps::numbers_of(f).last() {
                    self.form.text = format!("{c} >= 3");
                }
            } else if STEPS[k].op == "sample" {
                self.form.text = (f.rows() / 2).max(1).to_string();
            }
        }
    }

    /// The step the form describes now.
    pub(super) fn formed(&self) -> Result<Json, String> {
        let h = self.hist.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let f = h.current();
        let names = f.names();
        let c = self.form.column.checked_sub(1).and_then(|i| names.get(i)).map(String::as_str);
        steps::build(&STEPS[self.form.step], c, self.form.pick, &self.form.text, f)
    }

    /// The chosen step's question, its settings and what it would do. Returns the height.
    fn draw_form(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let s = &STEPS[self.form.step];
        let mut y = r.y;
        ui.label(ui.at(r, 0.0, r.w, y, 22.0), &tr(s.label), 15.0, Font::Bold, t.ink);
        y += 26.0;
        y += ui.paragraph(ui.at(r, 0.0, r.w.min(760.0), y, 18.0), &tr(s.about), 12.5, Font::Regular, t.ink2) + 8.0;
        let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
        let any = matches!(s.col, Col::Any | Col::No);
        let mut x = 0.0;
        let line = r.w;
        let mut place = |w: f32, y: &mut f32| {
            let w = w.min(line);
            if x > 0.0 && x + w > line {
                x = 0.0;
                *y += 38.0;
            }
            let at = x;
            x += w + 10.0;
            (at, w)
        };
        if s.col != Col::No {
            let mut opts = vec![if any { tr("Every column it can use") } else { tr("Choose a column") }];
            opts.extend(names.iter().cloned());
            let (dx, w) = place(220.0, &mut y);
            if let Some(i) = act::dropdown(ui, "step", id("dtk-form-col"), ui.at(r, dx, w, y, 30.0), &opts, self.form.column.min(names.len())) {
                self.form.column = i;
            }
        }
        if let Some((_, all)) = s.pick {
            let opts: Vec<String> = all.iter().map(|x| tr(x.1)).collect();
            let need = opts.iter().map(|o| ui.text_width(o, 12.5, Font::Regular) + 44.0).fold(170.0f32, f32::max);
            let (dx, w) = place(need, &mut y);
            if let Some(i) = act::dropdown(ui, "step", id("dtk-form-pick"), ui.at(r, dx, w, y, 30.0), &opts, self.form.pick.min(opts.len() - 1)) {
                self.form.pick = i;
            }
        }
        if let Some((_, example)) = s.text {
            let (dx, w) = place(if s.op == "sample" { 110.0 } else { 420.0 }, &mut y);
            let at = ui.at(r, dx, w, y, 30.0);
            act::text_field(ui, "step", id("dtk-form-text"), at, &mut self.form.text, example);
            if s.op.is_empty() && ui.hover(at) {
                let help: Vec<String> = ops::OPS.iter().chain(ops::ops2_table()).map(|o| format!("{}: {}", o.0, datatk::params(o.0))).collect();
                ui.tooltip(at, help.join("\n"));
            }
        }
        let made = self.formed();
        let label = tr("Add this step");
        let bw = ui.button_width(&label);
        let (dx, bw) = place(bw, &mut y);
        if act::button_enabled(ui, "step", ui.at(r, dx, bw, y, 30.0), &label, ButtonKind::Primary, made.is_ok()) {
            if let Ok(j) = made.clone() {
                self.error = None;
                if let Err(e) = self.push_step(j) {
                    self.error = Some(e);
                }
                return y + 40.0 - r.y;
            }
        }
        y += 38.0;
        let (say, c) = match made {
            Err(e) if s.text.is_none() || !self.form.text.trim().is_empty() => (e, t.muted),
            Err(_) => (String::new(), t.muted),
            Ok(j) => self.foresee(&j).map_or_else(|e| (e, t.critical), |e| (e, t.ink)),
        };
        if !say.is_empty() {
            y += ui.paragraph(ui.at(r, 0.0, r.w.min(860.0), y, 18.0), &say, 12.5, Font::Medium, c) + 8.0;
        }
        y - r.y + 4.0
    }

    /// What the step would change, worked out while the form is filled in (kept until it changes).
    fn foresee(&mut self, j: &Json) -> Result<String, String> {
        let Some(h) = &self.hist else { return Ok(String::new()) };
        let f = h.current();
        if !steps::quick(j, f.rows()) {
            return Ok(tr("This step takes a while on this table. Add it to see what it changes; undo takes it back."));
        }
        let key = format!("{}#{}#{}", h.cursor, h.recipe.steps.len(), j.to_compact());
        if self.foreseen.as_ref().map(|x| &x.0) != Some(&key) {
            let e = steps::effect(f, j, Path::new(&self.path).parent()).map(|e| e.sentence());
            self.foreseen = Some((key, e));
        }
        self.foreseen.as_ref().map(|x| x.1.clone()).unwrap_or(Ok(String::new()))
    }

    /// The steps recorded so far, one line, each with a cross. Returns the height.
    fn draw_done(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let Some(h) = &self.hist else { return 0.0 };
        if h.recipe.steps.is_empty() {
            return 0.0;
        }
        let items: Vec<(String, bool)> = h.recipe.steps.iter().enumerate().map(|(i, s)| (format!("{}. {}", i + 1, steps::words(s)), i < h.cursor)).collect();
        let ws: Vec<f32> = items.iter().map(|x| ui.text_width(&x.0, 12.0, Font::Medium) + 40.0).collect();
        let total = ws.iter().sum::<f32>() + 6.0 * (ws.len() - 1) as f32;
        let mut remove = None;
        crate::components::hstrip(ui, id("dtk-done"), Rect::new(r.x, r.y, r.w, 32.0), total, t.page, |ui, sr, sx| {
            let mut x = -sx;
            for (i, ((s, on), w)) in items.iter().zip(&ws).enumerate() {
                let c = ui.at(sr, x, *w, sr.y + 1.0, 27.0);
                ui.canvas.fill_round_rect(c, 7.0, t.surface);
                ui.canvas.stroke_round_rect(c, 7.0, 1.0, t.border);
                ui.label(ui.at(c, 10.0, c.w - 34.0, c.y, c.h), s, 12.0, Font::Medium, if *on { t.ink } else { t.muted });
                let cross = ui.at(c, c.w - 26.0, 22.0, c.y + 2.0, 23.0);
                if act::button(ui, "remove", cross, "×", ButtonKind::Ghost) {
                    remove = Some(i + 1);
                }
                x += w + 6.0;
            }
        });
        if let Some(i) = remove {
            use crate::views::View;
            self.act(ctx, "remove", &obj! {"index" => i});
        }
        40.0
    }

    /// Start with a chart that says something: the first number column, coloured by the label.
    fn first_chart(&mut self) {
        let Some(h) = &self.hist else { return };
        if self.chart_ready {
            return;
        }
        self.chart_ready = true;
        let f = h.current();
        let names = f.names();
        let at = |c: &String| names.iter().position(|n| n == c);
        let n = steps::numbers_of(f);
        if let Some(i) = n.first().and_then(at) {
            self.chart_x = i;
        }
        if let Some(i) = n.get(1).or(n.first()).and_then(at) {
            self.chart_y = i;
        }
        self.chart_by = steps::label_of(f).as_ref().and_then(at).map_or(0, |i| i + 1);
    }

    pub(super) fn draw_charts(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.first_chart();
        let t = ui.theme.clone();
        let names = self.hist.as_ref().map(|h| h.current().names()).unwrap_or_default();
        if names.is_empty() {
            return;
        }
        let kind = datatk::chart::KINDS[self.chart_kind];
        let (use_x, use_y, use_by) = match kind {
            "scatter" => (true, true, true),
            "timeseries" => (true, true, false),
            "box" | "violin" => (false, true, true),
            "sankey" => (true, true, false),
            "histogram" | "ecdf" | "kde" => (true, false, true),
            "bar" | "qq" => (true, false, false),
            "parallel" => (false, false, true),
            _ => (false, false, false),
        };
        let mut boxes: Vec<(u8, Vec<String>, usize)> = vec![(0, CHARTS.iter().map(|c| tr(c)).collect(), self.chart_kind)];
        let last = names.len() - 1;
        if use_x {
            let word = if use_y { mark("Across: {}") } else { mark("Column: {}") };
            boxes.push((1, names.iter().map(|n| trf(word, &[n])).collect(), self.chart_x.min(last)));
        }
        if use_y {
            let word = if use_x { mark("Up: {}") } else { mark("Column: {}") };
            boxes.push((2, names.iter().map(|n| trf(word, &[n])).collect(), self.chart_y.min(last)));
        }
        if use_by {
            let by: Vec<String> = std::iter::once(tr("No colours")).chain(names.iter().map(|n| trf("Colour: {}", &[n]))).collect();
            boxes.push((3, by, self.chart_by.min(names.len())));
        }
        let across = if r.w >= 700.0 { 4 } else { 2 };
        let w = ((r.w - 10.0 * (across - 1) as f32) / across as f32).min(230.0);
        for (k, (what, opts, at)) in boxes.iter().enumerate() {
            let c = ui.at(r, (k % across) as f32 * (w + 10.0), w, r.y + (k / across) as f32 * 38.0, 30.0);
            let wid = id(["dtk-kind", "dtk-x", "dtk-y", "dtk-by"][*what as usize]);
            if let Some(i) = act::dropdown(ui, "chart", wid, c, opts, *at) {
                match what {
                    0 => self.chart_kind = i,
                    1 => self.chart_x = i,
                    2 => self.chart_y = i,
                    _ => self.chart_by = i,
                }
            }
        }
        let mut y = r.y + boxes.len().div_ceil(across) as f32 * 38.0 + 2.0;
        if let Some(h) = &self.hist {
            let f = h.current();
            let v = |i: usize| f.cols.get(i).filter(|c| matches!(c.data, Data::Num(_))).map(|c| c.data.to_f64());
            let (x, yv) = (v(self.chart_x), v(self.chart_y));
            let empty = f.cols.iter().map(|c| (0..c.data.len()).filter(|&i| c.data.is_null(i)).count()).sum();
            let s = steps::chart_words(kind, x.as_deref(), yv.as_deref(), (&names[self.chart_x.min(last)], &names[self.chart_y.min(last)]), empty);
            if !s.is_empty() {
                y += ui.paragraph(ui.at(r, 0.0, r.w.min(860.0), y, 18.0), &s, 12.5, Font::Medium, t.ink) + 6.0;
            }
        }
        self.draw_chart_stage(ui, ctx, Rect::new(r.x, y, r.w, (r.bottom() - y).max(120.0)));
    }

    /// The settings the shown check depends on.
    pub(super) fn check_key(&self) -> String {
        let (c, n) = self.hist.as_ref().map_or((0, 0), |h| (h.cursor, h.recipe.steps.len()));
        format!("{}#{c}#{n}#{}#{}", CHECKS[self.check_kind].0, self.check_split, self.check_target)
    }

    pub(super) fn draw_checks(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let Some(h) = &self.hist else { return };
        let names = h.current().names();
        let rows = h.current().rows();
        let has_split = names.iter().any(|n| n == "split");
        if self.check_split == 0 {
            self.check_split = names.iter().position(|n| n == "split").map_or(0, |i| i + 1);
        }
        if !self.check_ready {
            self.check_ready = true;
            self.check_target = steps::label_of(h.current()).and_then(|l| names.iter().position(|n| *n == l)).map_or(0, |i| i + 1);
        }
        let mut y = r.y;
        let labels: Vec<&'static str> = CHECKS.iter().map(|c| c.1).collect();
        modeldive_ui::audit::bind("check");
        if let Some(k) = crate::views::segmented_strip(ui, "dtk-checks", Rect::new(r.x, y, r.w, 30.0), &labels, self.check_kind) {
            self.check_kind = k;
        }
        y += 40.0;
        if self.check_kind == 0 {
            let w = ((r.w - 10.0) / 2.0).min(260.0);
            let mut splits = vec![tr("Divide 80 / 10 / 10 by chance")];
            splits.extend(names.iter().map(|n| trf("Parts: {}", &[n])));
            let mut targets = vec![tr("No label column")];
            targets.extend(names.iter().map(|n| trf("Label: {}", &[n])));
            if let Some(i) = act::dropdown(ui, "check", id("dtk-split"), ui.at(r, 0.0, w, y, 30.0), &splits, self.check_split.min(names.len())) {
                self.check_split = i;
            }
            if let Some(i) = act::dropdown(ui, "check", id("dtk-target"), ui.at(r, w + 10.0, w, y, 30.0), &targets, self.check_target.min(names.len())) {
                self.check_target = i;
            }
            y += 40.0;
        }
        let key = self.check_key();
        if self.check_job.is_none() && self.check_done != key && rows <= 100_000 {
            let of = |i: usize| i.checked_sub(1).and_then(|i| names.get(i)).cloned().unwrap_or_default();
            let (split, target) = (of(self.check_split), of(self.check_target));
            self.error = None;
            if let Err(e) = self.start_check(CHECKS[self.check_kind].0, &split, &target, "") {
                self.error = Some(e);
            }
            self.check_done = key;
        } else if self.check_job.is_none() && self.check_done != key {
            let label = tr("Check now");
            let w = ui.button_width(&label);
            if act::button(ui, "check", ui.at(r, 0.0, w, y, 30.0), &label, ButtonKind::Primary) {
                let of = |i: usize| i.checked_sub(1).and_then(|i| names.get(i)).cloned().unwrap_or_default();
                let (split, target) = (of(self.check_split), of(self.check_target));
                let _ = self.start_check(CHECKS[self.check_kind].0, &split, &target, "");
                self.check_done = key;
            }
            return;
        }
        if let Some(j) = &self.check_job {
            let (k, m) = j.progress.get();
            super::super::depth_parts::working(ui, Rect::new(r.x, y, r.w, 20.0), k, &m);
            ui.state.animating = true;
            return;
        }
        let Some(c) = self.checks.clone() else { return };
        let body = Rect::new(r.x, y, r.w, (r.bottom() - y).max(80.0));
        match text(&c, "kind") {
            "schema" => self.show_rules(ui, body, &c),
            "anomalies" => self.show_unusual(ui, body, &c),
            _ => self.show_parts(ui, body, &c, has_split),
        }
        let _ = t;
    }

    fn show_parts(&mut self, ui: &mut Ui, r: Rect, c: &Json, has_split: bool) {
        let t = ui.theme.clone();
        let mut add = false;
        ui.scroll(id("dtk-parts"), r, |ui, a| {
            let mut y = a.y;
            let lk = c.get("leakage").cloned().unwrap_or(Json::Null);
            let shared = num(&lk, "duplicate_rows");
            let tried = list(c, "drift").len();
            let drift: Vec<&Json> = list(c, "drift").iter().filter(|d| apart(d, tried) == Apart::Yes).collect();
            if c.get("temporary").and_then(Json::as_bool) == Some(true) {
                let s = tr("This table is not split, so its rows were divided by chance for this check only.");
                y += ui.paragraph(ui.at(a, 0.0, a.w.min(860.0), y, 18.0), &s, 12.5, Font::Regular, t.ink2) + 8.0;
                if !has_split {
                    let label = tr("Keep this split");
                    let w = ui.button_width(&label);
                    if act::button(ui, "split", ui.at(a, 0.0, w, y, 28.0), &label, ButtonKind::Normal) {
                        add = true;
                    }
                    y += 38.0;
                }
            }
            if shared > 0.0 {
                y += reading(ui, Rect::new(a.x, y, a.w, 20.0), &if shared < 1.5 { tr("One row is in more than one part. A model can remember it, so its test score would be a little too good. Remove repeated rows before splitting.") } else { trf("{} rows are in more than one part. A model can remember them, so its test score would be too good. Remove repeated rows before splitting.", &[&short(shared)]) }, false);
            } else {
                y += reading(ui, Rect::new(a.x, y, a.w, 20.0), &tr("No row is in more than one part."), true);
            }
            if drift.is_empty() {
                y += reading(ui, Rect::new(a.x, y, a.w, 20.0), &if list(c, "drift").iter().any(|d| apart(d, tried) == Apart::Unknown) { tr("No column differs between the parts by more than luck. Some parts are small, so a difference could still hide.") } else { tr("Every column looks alike in every part.") }, true);
            } else {
                let mut cols: Vec<&str> = drift.iter().map(|d| text(d, "column")).collect();
                cols.dedup();
                y += reading(ui, Rect::new(a.x, y, a.w, 20.0), &trf("Different between the parts: {}. A model learns from one kind of rows and is judged on another.", &[&cols.join(", ")]), false);
            }
            let leaks = list(&lk, "target_leaks");
            if !leaks.is_empty() {
                let s = leaks.iter().map(|x| text(x, "column")).collect::<Vec<_>>().join(", ");
                y += reading(ui, Rect::new(a.x, y, a.w, 20.0), &trf("These columns nearly give the label away: {}. Check that they are known before the answer is.", &[&s]), false);
            }
            // One row for each column and part: how far apart, how likely by chance.
            let heads = [tr("Column"), tr("Part"), tr("How far from the first part"), tr("Chance alone"), tr("Verdict")];
            let xs = [0.0, 0.24, 0.38, 0.68, 0.82];
            y += 4.0;
            for (h, x) in heads.iter().zip(xs) {
                ui.label(ui.at(a, x * a.w, a.w * 0.29, y, 18.0), h, 11.5, Font::Medium, t.muted);
            }
            y += 22.0;
            ui.divider_h(a.x, a.right(), y);
            y += 4.0;
            // One scale for every bar, so that they can be compared.
            let top = list(c, "drift").iter().map(|d| num(d, "psi")).filter(|x| x.is_finite()).fold(0.5, f64::max);
            for d in list(c, "drift") {
                let psi = num(d, "psi");
                let is = apart(d, tried);
                let row = Rect::new(a.x, y, a.w, 26.0);
                ui.label(ui.at(row, 0.0, a.w * 0.23, y, 26.0), text(d, "column"), 12.5, Font::Regular, t.ink);
                ui.label(ui.at(row, xs[1] * a.w, a.w * 0.13, y, 26.0), text(d, "split"), 12.5, Font::Regular, t.ink2);
                let bw = a.w * 0.18;
                let b = ui.at(row, xs[2] * a.w, bw, y + 10.0, 6.0);
                bar(ui, b, (psi / top) as f32, if is == Apart::Yes { t.warning } else { t.series });
                ui.label(ui.at(row, xs[2] * a.w + bw + 8.0, a.w * 0.1, y, 26.0), &format!("{psi:.2}"), 12.0, Font::Mono, t.ink2);
                let p = num(d, "p");
                ui.label(ui.at(row, xs[3] * a.w, a.w * 0.13, y, 26.0), &super::super::depth_parts::pct(p), 12.0, Font::Mono, t.ink2);
                ui.label(ui.at(row, xs[4] * a.w, a.w * 0.18, y, 26.0), &match is { Apart::Yes => tr("Different"), Apart::No => tr("Alike"), Apart::Unknown => tr("Could be luck") }, 12.5, Font::Medium, match is { Apart::Yes => t.warning, Apart::No => t.good, Apart::Unknown => t.ink2 });
                if ui.hover(row) {
                    let stat = if d.get("ks").is_some() { trf("Largest gap between the two curves (Kolmogorov-Smirnov): {}", &[&short(num(d, "ks"))]) } else { trf("Chi squared: {}", &[&short(num(d, "chi2"))]) };
                    ui.tooltip(row, format!("{}\n{stat}", tr("This column shows the population stability index: under 0.1 the parts are alike, over 0.2 they are different.")));
                }
                y += 26.0;
            }
            y - a.y + 10.0
        });
        if add {
            if let Ok(j) = steps::build(&STEPS[20], None, 0, "", self.hist.as_ref().map(|h| h.current()).unwrap_or(&datatk::Frame::default())) {
                self.push_all(vec![j]);
                self.check_split = 0;
            }
        }
    }

    fn show_unusual(&mut self, ui: &mut Ui, r: Rect, c: &Json) {
        let t = ui.theme.clone();
        let n = num(c, "anomalies");
        let rows = self.hist.as_ref().map_or(0, |h| h.current().rows());
        let mut y = r.y;
        let s = if n > 0.0 { trf("{} of {} rows look unusual when all their numbers are taken together.", &[&short(n), &rows]) } else { tr("No row looks unusual when all its numbers are taken together.") };
        y += reading(ui, Rect::new(r.x, y, r.w, 20.0), &s, n == 0.0);
        y += ui.paragraph(ui.at(r, 0.0, r.w.min(860.0), y, 18.0), &tr("A forest of 100 random trees cuts the rows apart; a row that is alone after few cuts scores high. Above 0.6 is unusual."), 12.0, Font::Regular, t.muted) + 8.0;
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(80.0));
        ui.scroll(id("dtk-unusual"), area, |ui, a| {
            let mut y = a.y;
            for v in list(c, "top") {
                let sc = num(v, "score");
                let row = Rect::new(a.x, y, a.w, 28.0);
                ui.label(ui.at(row, 0.0, 80.0, y, 28.0), &trf("Row {}", &[&(num(v, "row") as i64 + 1)]), 12.5, Font::Medium, t.ink);
                let bw = (a.w * 0.25).min(200.0);
                let b = ui.at(row, 86.0, bw, y + 11.0, 6.0);
                bar(ui, b, sc as f32, if sc > 0.6 { t.warning } else { t.series });
                ui.label(ui.at(row, 94.0 + bw, 44.0, y, 28.0), &format!("{sc:.2}"), 12.0, Font::Mono, t.ink2);
                let why = v.get("why").filter(|w| !w.is_null()).map(|w| trf("{} is {}; the middle value is {}", &[&text(w, "column"), &short(num(w, "value")), &short(num(w, "middle"))])).unwrap_or_default();
                let x = 144.0 + bw;
                ui.label(ui.at(row, x, (a.w - x).max(40.0), y, 28.0), &why, 12.5, Font::Regular, t.ink2);
                y += 28.0;
            }
            y - a.y + 8.0
        });
    }

    fn show_rules(&mut self, ui: &mut Ui, r: Rect, c: &Json) {
        let t = ui.theme.clone();
        let bad = num(c, "invalid_rows");
        let original = c.get("original").and_then(Json::as_bool) == Some(true);
        let mut y = r.y;
        let s = match (bad > 0.0, original) {
            (true, true) => trf("{} rows of the file as you opened it break the rules the cleaned table follows.", &[&short(bad)]),
            (true, false) => trf("{} rows break the rules.", &[&short(bad)]),
            (false, true) => tr("Every row of the file as you opened it follows the rules of the cleaned table."),
            (false, false) => tr("These rules were read from the rows as they are, so every row follows them. Clean the table and the original rows are checked against the clean ones."),
        };
        y += reading(ui, Rect::new(r.x, y, r.w, 20.0), &s, bad == 0.0);
        let schema = c.get("schema").cloned().unwrap_or(Json::Null);
        let broken = list(c, "violations").to_vec();
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(80.0));
        ui.scroll(id("dtk-rules"), area, |ui, a| {
            let mut y = a.y;
            let heads = [tr("Column"), tr("Holds"), tr("May be empty"), tr("Allowed"), tr("Rows that break it")];
            let xs = if a.w < 560.0 { [0.0, 0.24, 0.37, 0.57, 0.76] } else { [0.0, 0.22, 0.34, 0.48, 0.84] };
            for (k, h) in heads.iter().enumerate() {
                let end = xs.get(k + 1).copied().unwrap_or(1.0);
                ui.label(ui.at(a, xs[k] * a.w, (end - xs[k]) * a.w - 4.0, y, 18.0), h, 11.5, Font::Medium, t.muted);
            }
            y += 22.0;
            ui.divider_h(a.x, a.right(), y);
            y += 4.0;
            let fields = schema.as_object().map(|o| o.iter().map(|(k, v)| (k.to_string(), v.clone())).collect::<Vec<_>>()).unwrap_or_default();
            for (name, rule) in &fields {
                let row = Rect::new(a.x, y, a.w, 26.0);
                ui.label(ui.at(row, 0.0, a.w * 0.21, y, 26.0), name, 12.5, Font::Medium, t.ink);
                ui.label(ui.at(row, xs[1] * a.w, a.w * 0.11, y, 26.0), &tr_dyn(text(rule, "type")), 12.5, Font::Regular, t.ink2);
                let may = rule.get("nullable").and_then(Json::as_bool) == Some(true);
                ui.label(ui.at(row, xs[2] * a.w, a.w * 0.13, y, 26.0), &if may { tr("yes") } else { tr("no") }, 12.5, Font::Regular, t.ink2);
                let allowed = if rule.get("min").is_some() {
                    trf("{} to {}", &[&short(num(rule, "min")), &short(num(rule, "max"))])
                } else {
                    list(rule, "allowed").iter().map(|v| v.as_str().map_or_else(|| v.to_compact(), String::from)).collect::<Vec<_>>().join(", ")
                };
                let at = ui.at(row, xs[3] * a.w, (xs[4] - xs[3]) * a.w - 8.0, y, 26.0);
                ui.label(at, &if allowed.is_empty() { tr("anything") } else { allowed.clone() }, 12.5, Font::Regular, t.ink2);
                if ui.text_width(&allowed, 12.5, Font::Regular) > at.w {
                    ui.tooltip(at, allowed);
                }
                let n: f64 = broken.iter().filter(|b| text(b, "column") == name).map(|b| num(b, "rows")).filter(|x| x.is_finite()).sum();
                ui.label(ui.at(row, xs[4] * a.w, a.w * 0.16, y, 26.0), &short(n), 12.5, Font::Mono, if n > 0.0 { t.warning } else { t.muted });
                y += 26.0;
            }
            y - a.y + 8.0
        });
    }

    /// Find the labels that disagree with their neighbours, on a copy: nothing is recorded until
    /// fixes are applied.
    pub(super) fn start_labels(&mut self, label: &str) -> Result<(), String> {
        let h = self.hist.as_ref().ok_or_else(|| tr("Open a dataset first"))?;
        let f = h.current().clone();
        let key = format!("{}#{}#{label}", h.cursor, h.recipe.steps.len());
        self.label_key = key;
        self.labels = None;
        self.review.clear();
        let label = label.to_string();
        self.label_job = Some(
            Job::spawn(move |p| {
                p.set(0.1, tr("Comparing every row with the ten most like it"));
                let step = obj! {"op" => "label_noise", "label" => label.clone(), "action" => "flag"};
                let (g, _) = Recipe { source: String::new(), steps: vec![step] }.apply(f, None).map_err(|e| e.to_string())?;
                Ok(datatk::ops2::review_queue(&g, &label, 2000))
            })
            .named(&tr("Finding wrong labels")),
        );
        Ok(())
    }

    pub(super) fn draw_review(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let Some(h) = &self.hist else { return };
        let f = h.current();
        let names = f.names();
        let rows = f.rows();
        if !self.label_ready {
            self.label_ready = true;
            self.review_label = steps::label_of(f).and_then(|l| names.iter().position(|n| *n == l)).unwrap_or(usize::MAX);
        }
        let mut opts = vec![tr("Choose the label column")];
        opts.extend(names.iter().map(|n| trf("Label: {}", &[n])));
        let at = if self.review_label < names.len() { self.review_label + 1 } else { 0 };
        let w = 240.0f32.min(r.w);
        if let Some(i) = act::dropdown(ui, "review", id("dtk-label"), ui.at(r, 0.0, w, r.y, 30.0), &opts, at) {
            self.review_label = i.checked_sub(1).unwrap_or(usize::MAX);
        }
        let mut y = r.y + 40.0;
        let Some(label) = names.get(self.review_label).cloned() else {
            ui.paragraph(ui.at(r, 0.0, r.w.min(700.0), y, 18.0), &tr("No column looks like a label here. Choose the one that holds the answer a model should learn."), 12.5, Font::Regular, t.ink2);
            return;
        };
        let key = format!("{}#{}#{label}", h.cursor, h.recipe.steps.len());
        if self.label_key != key && self.label_job.is_none() {
            if rows > 3000 {
                let word = tr("Find wrong labels");
                let bw = ui.button_width(&word);
                if act::button(ui, "review", ui.at(r, 0.0, bw, y, 30.0), &word, ButtonKind::Primary) {
                    let _ = self.start_labels(&label);
                }
                return;
            }
            let _ = self.start_labels(&label);
        }
        if let Some(j) = &self.label_job {
            let (k, m) = j.progress.get();
            super::super::depth_parts::working(ui, Rect::new(r.x, y, r.w, 20.0), k, &m);
            ui.state.animating = true;
            return;
        }
        let Some(queue) = self.labels.clone() else { return };
        let items = queue.as_array().map(<[Json]>::to_vec).unwrap_or_default();
        if items.is_empty() {
            reading(ui, Rect::new(r.x, y, r.w, 20.0), &trf("Every {} agrees with the rows most like it.", &[&label]), true);
            return;
        }
        let s = trf("{} of {} labels disagree with the ten rows most like them. Look at each: the row may be right and only unusual.", &[&items.len(), &rows]);
        y += reading(ui, Rect::new(r.x, y, r.w, 20.0), &s, false);
        let accepted = self.review.len();
        let words = [tr("Accept all"), tr("Clear"), trf("Change {} labels", &[&accepted])];
        let mut x = 0.0;
        for (k, word) in words.iter().enumerate() {
            let w = ui.button_width(word);
            let on = k == 0 || accepted > 0;
            if act::button_enabled(ui, "review", ui.at(r, x, w, y, 30.0), word, if k == 2 { ButtonKind::Primary } else { ButtonKind::Normal }, on) {
                match k {
                    0 => self.review = items.iter().filter_map(|it| Some((it.get("row")?.as_i64()? as usize, text(it, "suggested").to_string()))).collect(),
                    1 => self.review.clear(),
                    _ => {
                        let fixes: Vec<Json> = self.review.iter().map(|(r, to)| obj! {"row" => *r, "to" => to.clone()}).collect();
                        self.review.clear();
                        self.push_all(vec![obj! {"op" => "relabel", "column" => label.clone(), "fixes" => Json::Array(fixes)}]);
                        return;
                    }
                }
            }
            x += w + 8.0;
        }
        y += 40.0;
        let Some(h) = &self.hist else { return };
        let f = h.current();
        let accept_w = ui.button_width(&tr("Accept")).max(ui.button_width(&tr("Accepted")));
        let most = (((r.w - 280.0 - accept_w) / 110.0) as usize).min(5);
        let feats: Vec<&datatk::Column> = f.cols.iter().filter(|c| matches!(c.data, Data::Num(_))).take(most).collect();
        let area = Rect::new(r.x, y, r.w, (r.bottom() - y).max(80.0));
        let mut flip = None;
        ui.scroll(id("dtk-review"), area, |ui, a| {
            let step = (a.w - 280.0 - accept_w - 14.0) / most.max(1) as f32;
            let mut y = a.y;
            for (h, x, w) in [(tr("Row"), 0.0, 50.0), (tr("Label now"), 56.0, 92.0), (tr("Its neighbours say"), 152.0, 122.0)] {
                let at = ui.at(a, x, w, y, 18.0);
                ui.label(at, &h, 11.5, Font::Medium, t.muted);
                ui.tooltip(at, h);
            }
            for (k, c) in feats.iter().enumerate() {
                ui.label(ui.at(a, 280.0 + k as f32 * step, step - 8.0, y, 18.0), &c.name, 11.5, Font::Medium, t.muted);
            }
            y += 22.0;
            ui.divider_h(a.x, a.right(), y);
            y += 4.0;
            for it in &items {
                let row = it.get("row").and_then(Json::as_i64).unwrap_or(0) as usize;
                let on = self.review.contains_key(&row);
                ui.label(ui.at(a, 0.0, 50.0, y, 28.0), &(row + 1).to_string(), 12.0, Font::Mono, t.muted);
                ui.label(ui.at(a, 56.0, 92.0, y, 28.0), text(it, "label"), 12.5, Font::Regular, t.ink);
                ui.label(ui.at(a, 152.0, 92.0, y, 28.0), text(it, "suggested"), 12.5, Font::Medium, t.series_strong);
                for (k, c) in feats.iter().enumerate() {
                    ui.label(ui.at(a, 280.0 + k as f32 * step, step - 8.0, y, 28.0), &steps::shown(c.data.cell(row), 20), 12.0, Font::Mono, t.ink2);
                }
                let word = if on { tr("Accepted") } else { tr("Accept") };
                if act::button(ui, "review", ui.at(a, a.w - accept_w - 6.0, accept_w, y + 2.0, 25.0), &word, if on { ButtonKind::Primary } else { ButtonKind::Normal }) {
                    flip = Some((row, text(it, "suggested").to_string()));
                }
                y += 30.0;
            }
            y - a.y + 8.0
        });
        if let Some((row, to)) = flip {
            if self.review.remove(&row).is_none() {
                self.review.insert(row, to);
            }
        }
    }

    pub(super) fn draw_recipe(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let Some(h) = &self.hist else { return };
        if h.recipe.steps.is_empty() {
            let t = ui.theme.clone();
            let y = r.y + ui.paragraph(ui.at(r, 0.0, r.w.min(760.0), r.y, 18.0), &tr("Every change is kept here as a step, so the same cleaning can be run again on the whole file, on a new file, or as a Python script. There are no steps yet."), 12.5, Font::Regular, t.ink2) + 12.0;
            self.draw_needs(ui, Rect::new(r.x, y, r.w, 60.0));
            return;
        }
        let wide = r.w >= 860.0;
        let lw = if wide { (r.w * 0.5).min(520.0) } else { r.w };
        if wide {
            let left = ui.at(r, 0.0, lw, r.y, r.h);
            ui.scroll(id("dtk-recipe"), left, |ui, a| {
                let inner = ui.at(a, 0.0, a.w - 8.0, a.y, a.h);
                self.recipe_left(ui, ctx, inner) + 8.0
            });
            let right = ui.at(r, lw + 20.0, r.w - lw - 20.0, r.y, r.h);
            self.recipe_code(ui, right);
        } else {
            ui.scroll(id("dtk-recipe"), r, |ui, a| {
                let a = ui.at(a, 0.0, a.w - 12.0, a.y, a.h);
                let h = self.recipe_left(ui, ctx, a);
                self.recipe_code(ui, Rect::new(a.x, a.y + h + 12.0, a.w, 300.0));
                h + 320.0
            });
        }
    }

    fn recipe_code(&mut self, ui: &mut Ui, r: Rect) {
        let Some(h) = &self.hist else { return };
        let recipe = h.applied();
        let words = [mark("Python script"), mark("Recipe file")];
        modeldive_ui::audit::bind("export");
        if let Some(k) = crate::views::segmented_strip(ui, "dtk-code", Rect::new(r.x, r.y, r.w, 30.0), &words, self.code) {
            self.code = k;
        }
        let body = if self.code == 0 { recipe.python() } else { recipe.to_json().to_pretty() };
        draw::code_box(ui, Rect::new(r.x, r.y + 40.0, r.w, (r.h - 40.0).max(80.0)), &body);
    }

    fn recipe_left(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let Some(h) = &self.hist else { return 0.0 };
        let mut y = r.y;
        let mut remove = None;
        for (i, st) in h.recipe.steps.iter().enumerate() {
            let on = i < h.cursor;
            let c = if on { t.ink } else { t.muted };
            let words = steps::words(st);
            let w = r.w - 60.0;
            let ph = ui.paragraph_height(w, &words, 12.5, Font::Medium);
            ui.label(ui.at(r, 0.0, 24.0, y, 19.0), &(i + 1).to_string(), 12.5, Font::Mono, t.muted);
            ui.paragraph(ui.at(r, 26.0, w, y, ph), &words, 12.5, Font::Medium, c);
            if act::button(ui, "remove", ui.at(r, r.w - 28.0, 26.0, y - 3.0, 24.0), "×", ButtonKind::Ghost) {
                remove = Some(i + 1);
            }
            y += ph;
            let rows = |k: &str| h.reports.get(i).and_then(|r| r.get(k)).and_then(Json::as_i64);
            let line = match (rows("rows_before"), rows("rows_after")) {
                (Some(a), Some(b)) if a != b => trf("{} rows became {}", &[&a, &b]),
                (Some(_), Some(b)) => trf("{} rows", &[&b]),
                _ => String::new(),
            };
            ui.label(ui.at(r, 26.0, w, y, 16.0), &line, 11.5, Font::Regular, t.muted);
            y += 25.0;
        }
        let recipe = h.applied();
        if let Some(i) = remove {
            use crate::views::View;
            self.act(ctx, "remove", &obj! {"index" => i});
            return y - r.y;
        }
        ui.divider_h(r.x, r.right(), y);
        y += 12.0;
        ui.label(ui.at(r, 0.0, r.w, y, 18.0), &tr("Run on the whole file"), 13.0, Font::Bold, t.ink);
        y += 24.0;
        let go = tr("Run");
        let gw = crate::views::button_width(ui, &go, 70.0);
        act::text_field(ui, "run", id("dtk-out"), ui.at(r, 0.0, r.w - gw - 8.0, y, 30.0), &mut self.run_out, &default_output(&self.path));
        if act::button_enabled(ui, "run", ui.at(r, r.w - gw, gw, y, 30.0), &go, ButtonKind::Primary, self.run_job.is_none()) {
            let o = self.run_out.clone();
            self.error = None;
            match self.start_run(&o) {
                Ok(m) => self.notice = Some(m),
                Err(e) => self.error = Some(e),
            }
        }
        y += 36.0;
        let blocked = datatk::stream::blockers(&recipe);
        let note = if blocked.is_empty() {
            tr("Writes a new file (.csv, .jsonl, .parquet, .arrow or .tar) and leaves yours as it is. The file is read piece by piece, so it may be larger than the memory.")
        } else {
            tr("Writes a new file (.csv, .jsonl, .parquet, .arrow or .tar) and leaves yours as it is. One of the steps needs every row at once, so only the rows in memory are written.")
        };
        y += ui.paragraph(ui.at(r, 0.0, r.w, y, 18.0), &note, 12.0, Font::Regular, t.muted) + 8.0;
        if let Some(j) = &self.run_job {
            let (k, m) = j.progress.get();
            y += super::super::depth_parts::working(ui, Rect::new(r.x, y, r.w, 20.0), k, &m);
        }
        if let Some(rep) = &self.run_report {
            let out = Path::new(text(rep, "output")).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            y += reading(ui, Rect::new(r.x, y, r.w, 20.0), &trf("Wrote {} rows to {}.", &[&short(num(rep, "rows_out")), &out]), true);
            let at = ui.at(r, 0.0, r.w, y - 20.0, 20.0);
            ui.tooltip(at, text(rep, "output").to_string());
        }
        ui.label(ui.at(r, 0.0, r.w, y, 18.0), &tr("Save"), 13.0, Font::Bold, t.ink);
        y += 24.0;
        let stem = Path::new(&self.path).file_stem().and_then(|s| s.to_str()).unwrap_or("data").to_string();
        let mut x = 0.0;
        for (label, what, name) in [(mark("Python script…"), "python", "recipe.py".to_string()), (mark("Recipe…"), "json", "recipe.json".into()), (mark("Table as Parquet…"), "parquet", format!("{stem}.parquet")), (mark("Table as Arrow…"), "arrow", format!("{stem}.arrow")), (mark("Table as shards…"), "tar", format!("{stem}.tar"))] {
            let word = tr(label);
            let w = ui.button_width(&word).min(r.w);
            if x > 0.0 && x + w > r.w {
                x = 0.0;
                y += 36.0;
            }
            if act::button(ui, "export", ui.at(r, x, w, y, 30.0), &word, ButtonKind::Normal) {
                self.saving = Some(what);
                modeldive_ui::request_save(&name);
            }
            x += w + 8.0;
        }
        y + 38.0 - r.y
    }
}

/// Whether a column differs between two parts.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Apart {
    Yes,
    No,
    /// It looks different, but luck gives a gap like it too often.
    Unknown,
}

/// The stability index alone is large in every small part, so a difference counts only when luck
/// would seldom give it (under 1%, shared among the `tried` comparisons).
fn apart(d: &Json, tried: usize) -> Apart {
    let (psi, p) = (num(d, "psi"), num(d, "p"));
    if p.is_finite() && p < 0.01 / tried.max(1) as f64 {
        Apart::Yes
    } else if psi > 0.2 {
        Apart::Unknown
    } else {
        Apart::No
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gap_that_luck_often_gives_is_not_called_a_difference() {
        let d = |psi: f64, p: f64| modeldive_core::obj! {"psi" => psi, "p" => p};
        // The practice table: a large index from 8 rows, which luck gives two times in three.
        assert_eq!(apart(&d(2.49, 0.679), 10), Apart::Unknown);
        assert_eq!(apart(&d(0.05, 0.9), 10), Apart::No);
        assert_eq!(apart(&d(0.4, 0.0001), 10), Apart::Yes);
        // One in two hundred is not rare when ten columns were tried.
        assert_eq!(apart(&d(0.4, 0.005), 10), Apart::Unknown);
    }
}
