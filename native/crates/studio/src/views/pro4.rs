//! Pro round four (ROADMAP E24, E25, E26, E28): Training runs, Dataset link, Script console and
//! Plugins. The work is in `pro::runs`, `pro::datalink`, `pro::plugins`; these views show it.

use crate::lang::{mark, tr, trf};
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::charts::{fmt, sane_range, ticks};
use modeldive_ui::{id, ButtonKind, Font, Ui};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::{empty, header, stat, Section, View};
use crate::catalog::spec::t;
use crate::jobs::{Job, Stream};
use crate::pro::{datalink, plugins, runs};
use crate::Ctx;

type A = super::ActionSpec;

fn short(s: &str, n: usize) -> String {
    let s = s.replace('\n', " ");
    if s.chars().count() <= n {
        s
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

/// An x/y line chart with real x positions (steps), several series, ticks on both axes.
fn xy_chart(ui: &mut Ui, r: Rect, series: &[(Vec<(f64, f64)>, Color, Option<Vec<(f64, f64)>>)], log_y: bool) {
    let t = ui.theme.clone();
    let tf = |v: f64| if log_y { v.max(1e-12).log10() } else { v };
    let pts = series.iter().flat_map(|s| s.0.iter()).filter(|p| p.0.is_finite() && p.1.is_finite());
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in pts {
        x0 = x0.min(p.0);
        x1 = x1.max(p.0);
        y0 = y0.min(tf(p.1));
        y1 = y1.max(tf(p.1));
    }
    if x0 > x1 {
        ui.label(r, &tr("No points in this curve."), 12.0, Font::Regular, t.muted);
        return;
    }
    let (ylo, yhi) = sane_range(y0 as f32, y1 as f32);
    let (xlo, xhi) = if x1 > x0 { (x0 as f32, x1 as f32) } else { (x0 as f32 - 1.0, x0 as f32 + 1.0) };
    let plot = Rect::new(r.x + 56.0, r.y + 6.0, (r.w - 66.0).max(10.0), (r.h - 30.0).max(10.0));
    let px = |x: f64| plot.x + ((x as f32 - xlo) / (xhi - xlo)) * plot.w;
    let py = |y: f64| plot.bottom() - ((tf(y) as f32 - ylo) / (yhi - ylo)).clamp(-0.05, 1.05) * plot.h;
    for v in ticks(ylo, yhi, 5) {
        let y = plot.bottom() - (v - ylo) / (yhi - ylo) * plot.h;
        ui.canvas.line(plot.x, y, plot.right(), y, 1.0, t.grid);
        let label = if log_y { fmt(10f32.powf(v)) } else { fmt(v) };
        ui.label(Rect::new(r.x, y - 8.0, 50.0, 16.0), &label, 10.0, Font::Mono, t.muted);
    }
    for v in ticks(xlo, xhi, 6) {
        let x = plot.x + (v - xlo) / (xhi - xlo) * plot.w;
        ui.canvas.line(x, plot.bottom(), x, plot.bottom() + 4.0, 1.0, t.border);
        ui.label(Rect::new(x - 30.0, plot.bottom() + 6.0, 60.0, 16.0), &fmt(v), 10.0, Font::Mono, t.muted);
    }
    ui.canvas.line(plot.x, plot.bottom(), plot.right(), plot.bottom(), 1.0, t.border);
    for (raw, color, smooth) in series {
        let line: Vec<(f32, f32)> = raw.iter().filter(|p| p.1.is_finite()).map(|p| (px(p.0), py(p.1))).collect();
        match smooth {
            Some(sm) => {
                ui.canvas.polyline(&line, 1.0, color.with_alpha(0.28));
                let s: Vec<(f32, f32)> = sm.iter().filter(|p| p.1.is_finite()).map(|p| (px(p.0), py(p.1))).collect();
                ui.canvas.polyline(&s, 2.0, *color);
            }
            None => ui.canvas.polyline(&line, 2.0, *color),
        }
        if line.len() == 1 {
            ui.canvas.fill_circle(line[0].0, line[0].1, 3.0, *color);
        }
    }
    // Hover: the nearest step's values.
    if ui.hover(plot) {
        let mx = ui.input.mouse.0;
        let xs = xlo as f64 + ((mx - plot.x) / plot.w) as f64 * (xhi - xlo) as f64;
        let mut lines = Vec::new();
        for (raw, _, smooth) in series {
            let src = smooth.as_ref().unwrap_or(raw);
            if let Some(p) = src.iter().min_by(|a, b| (a.0 - xs).abs().total_cmp(&(b.0 - xs).abs())) {
                lines.push(format!("{} {} · {}", tr("step"), p.0, fmt(p.1 as f32)));
            }
        }
        ui.canvas.line(mx, plot.y, mx, plot.bottom(), 1.0, t.border);
        if !lines.is_empty() {
            ui.tip_here(lines.join("\n"));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Training runs (E24)

pub struct TrainingRuns {
    path: String,
    looked: String,
    job: Option<Job<Vec<runs::Run>>>,
    runs: Vec<runs::Run>,
    on: Vec<bool>,
    tag: String,
    smoothing: f32,
    log_y: bool,
    watch: bool,
    polled: std::time::Instant,
    poll_job: Option<Job<u64>>,
    stamp: u64,
    checkpoints_cached: Option<PathBuf>,
    error: Option<String>,
    table: crate::components::table::Table,
}

impl Default for TrainingRuns {
    fn default() -> Self {
        TrainingRuns { path: std::env::var("MODELDIVE_RUNS_PATH").unwrap_or_default(), looked: String::new(), job: None, runs: Vec::new(), on: Vec::new(), tag: std::env::var("MODELDIVE_RUNS_TAG").unwrap_or_default(), smoothing: std::env::var("MODELDIVE_RUNS_SMOOTHING").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6), log_y: false, watch: true, polled: std::time::Instant::now(), poll_job: None, stamp: 0, checkpoints_cached: None, error: None, table: Default::default() }
    }
}

/// Newest modification time under a path (seconds), to notice a run that is still writing.
fn newest(p: &Path, depth: usize) -> u64 {
    let m = std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    if !p.is_dir() || depth > 3 {
        return m;
    }
    std::fs::read_dir(p).map(|rd| rd.flatten().map(|e| newest(&e.path(), depth + 1)).max().unwrap_or(0).max(m)).unwrap_or(m)
}

impl TrainingRuns {
    fn open(&mut self, path: &str) {
        let p = PathBuf::from(path.trim());
        self.path = path.trim().to_string();
        self.looked = self.path.clone();
        self.stamp = newest(&p, 0);
        self.job = Some(Job::spawn(move |_| runs::load(&p)).named(&tr("Reading training logs")));
    }
    fn pump(&mut self) {
        let Some(j) = self.job.as_mut() else { return };
        let Some(r) = j.done().cloned() else { return };
        self.job = None;
        match r {
            Ok(list) => {
                // Keep the choices of runs already shown.
                let old: Vec<(String, bool)> = self.runs.iter().map(|r| r.name.clone()).zip(self.on.iter().copied()).collect();
                self.on = list.iter().enumerate().map(|(i, r)| old.iter().find(|(n, _)| *n == r.name).map_or(i < 6, |x| x.1)).collect();
                self.runs = list;
                self.error = if self.runs.is_empty() { Some(tr("No training logs here: TensorBoard event files, trainer_state.json, W&B history or CSV, or MLflow runs.")) } else { None };
                let tags = self.tags();
                if !tags.contains(&self.tag) {
                    self.tag = runs::default_tag(&tags).unwrap_or_default();
                }
                self.checkpoints_cached = self.checkpoints_dir();
            }
            Err(e) => {
                self.checkpoints_cached = None;
                self.error = Some(e);
            }
        }
    }
    fn tags(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        for (r, on) in self.runs.iter().zip(&self.on) {
            if *on {
                for t in r.tags() {
                    if !v.contains(&t) {
                        v.push(t);
                    }
                }
            }
        }
        v.sort();
        v
    }
    fn shown(&self) -> Vec<&runs::Run> {
        self.runs.iter().zip(&self.on).filter(|(_, o)| **o).map(|(r, _)| r).collect()
    }
    fn checkpoints_dir(&self) -> Option<PathBuf> {
        let r = self.shown().first().map(|r| r.path.clone()).or_else(|| (!self.looked.is_empty()).then(|| PathBuf::from(&self.looked)))?;
        let dir = modeldive_analysis::timeline::run_folder(&r);
        (modeldive_analysis::timeline::checkpoints(&dir).len() >= 2).then_some(dir)
    }
}

impl View for TrainingRuns {
    fn name(&self) -> &'static str {
        mark("Training runs")
    }
    fn group(&self) -> &'static str {
        mark("Train")
    }
    fn section(&self) -> Section {
        Section::Train
    }
    fn hint(&self) -> &'static str {
        mark("Curves and hyper-parameters from TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer; compare runs side by side")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.job.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        if self.runs.is_empty() {
            return format!("Training runs view: nothing open{}.", self.error.as_ref().map(|e| format!(" ({e})")).unwrap_or_default());
        }
        let rows: Vec<String> = self.shown().iter().map(|r| format!("{} ({}): {} last {}, best {}", r.name, r.source, self.tag, r.last(&self.tag).map_or("—".into(), |v| format!("{v:.4}")), r.best(&self.tag).map_or("—".into(), |v| format!("{v:.4}")))).collect();
        format!("Training runs view over {}: {} runs, {} shown, curve {}, smoothing {:.2}. {}", self.looked, self.runs.len(), self.shown().len(), self.tag, self.smoothing, rows.join("; "))
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! { "path" => self.looked.as_str(), "tag" => self.tag.as_str(), "smoothing" => self.smoothing as f64, "runs" => Json::Array(self.runs.iter().zip(&self.on).map(|(r, on)| { let mut j = r.to_json(true); j.insert("shown", *on); j }).collect()), "time_machine" => self.checkpoints_dir().map(|d| Json::from(d.display().to_string())).unwrap_or(Json::Null), "error" => self.error.clone().map(Json::from).unwrap_or(Json::Null) }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "path, tag, smoothing, runs [{name, source (tensorboard | trainer_state | wandb | wandb_csv | mlflow), path, shown, tags [{tag, points, first_step, last_step, last, best, steps, values}], hparams {key: value}, skipped}], time_machine (checkpoint folder or null), error.");
        vec![
            A::new("open", mark("Open training logs"), "Read every run under a folder or file: TensorBoard event files (scalars), Hugging Face trainer_state.json (log_history + settings), W&B run folders (wandb-history.jsonl + config.yaml) or W&B CSV exports, MLflow runs (mlruns/<exp>/<run>). Re-read every 5 s while the files change.").path("path", "Folder or file.").req().long().read_only().returns("data", d.clone()),
            A::new("tag", mark("Choose a curve"), "Choose which scalar (e.g. loss, eval_loss, train/loss) the chart shows for every shown run.").str("tag", "Tag name.").req().read_only().returns("data", d.clone()),
            A::new("smoothing", mark("Set the smoothing"), "TensorBoard's debiased exponential moving average weight (0 = raw, 0.99 = heavy).").num("value", "Weight 0…0.99.").range(0.0, 0.99).req().read_only().returns("data", d.clone()),
            A::new("compare", mark("Choose runs to compare"), "Show only these runs (names as listed, comma separated; empty shows all).").str("runs", "Run names, comma separated.").read_only().returns("data", d.clone()),
            A::new("time_machine", mark("Open in Time machine"), "Open the run's checkpoint folder in Train → Time machine (weights drift per checkpoint).").returns("data", d.clone()),
            A::new("read", mark("Read the training runs"), "Every run with its curves (steps and values) and hyper-parameters, as data.").read_only().returns("data", d),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let a = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        match action {
            "open" => {
                let p = a("path")?;
                self.open(&p);
                Some(format!("reading {p}"))
            }
            "tag" => {
                self.tag = a("tag")?;
                Some(format!("curve {}", self.tag))
            }
            "smoothing" => {
                self.smoothing = args.get("value").and_then(Json::as_f64)?.clamp(0.0, 0.99) as f32;
                Some(format!("smoothing {:.2}", self.smoothing))
            }
            "compare" => {
                let want: Vec<String> = a("runs").unwrap_or_default().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                self.on = self.runs.iter().map(|r| want.is_empty() || want.contains(&r.name)).collect();
                Some(format!("{} runs shown", self.on.iter().filter(|x| **x).count()))
            }
            "time_machine" => {
                let d = self.checkpoints_dir()?;
                ctx.open_in("Time machine", crate::workspace::Target::new().action("look", obj! { "path" => d.display().to_string() }));
                Some(format!("Time machine on {}", d.display()))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if self.looked.is_empty() && self.job.is_none() && !self.path.is_empty() {
            let p = self.path.clone();
            self.open(&p);
        }
        if let Some(pj) = self.poll_job.as_mut() {
            if let Some(res) = pj.done().cloned() {
                self.poll_job = None;
                if let Ok(s) = res {
                    if s != self.stamp {
                        self.stamp = s;
                        let p = self.looked.clone();
                        self.open(&p);
                    }
                }
            }
        } else if self.watch && self.job.is_none() && !self.looked.is_empty() && self.polled.elapsed().as_secs_f32() > 5.0 {
            self.polled = std::time::Instant::now();
            let p = PathBuf::from(&self.looked);
            self.poll_job = Some(Job::spawn(move |_| Ok(newest(&p, 0))));
        }
        self.pump();
        ui.state.animating |= self.job.is_some() || self.poll_job.is_some();
        let th = ui.theme.clone();
        let r = header(ui, r, &tr("Training runs"), &tr("The curves and settings a trainer logged — TensorBoard, Weights & Biases, MLflow or a Hugging Face trainer_state.json — with runs side by side. A run still writing updates by itself."));
        let mut y = r.y;
        let fw = (r.w - 460.0).clamp(160.0, 620.0);
        let enter = ui.text_field(id("runs-path"), ui.at(r, 0.0, fw, y, 30.0), &mut self.path, &tr("Folder or file with training logs…"));
        if (crate::components::act::button_enabled(ui, "open", ui.at(r, fw + 10.0, 100.0, y, 30.0), &tr("Open"), ButtonKind::Primary, !self.path.trim().is_empty()) || enter) && !self.path.trim().is_empty() {
            let p = self.path.clone();
            self.open(&p);
        }
        let mut w = self.watch;
        if ui.checkbox(ui.at(r, fw + 122.0, 150.0, y + 5.0, 20.0), &tr("Follow changes"), &mut w) {
            self.watch = w;
        }
        let tm = self.checkpoints_cached.as_ref();
        if crate::components::act::button_enabled(ui, "time_machine", ui.at(r, fw + 280.0, 170.0, y, 30.0), &tr("Open in Time machine"), ButtonKind::Normal, tm.is_some()) {
            self.act(ctx, "time_machine", &Json::object());
        }
        y += 42.0;
        if let Some(e) = &self.error {
            ui.paragraph(ui.at(r, 0.0, r.w.min(900.0), y, 18.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, th.warning);
            y += 26.0;
        }
        if self.runs.is_empty() {
            if self.job.is_some() {
                super::working(ui, Rect::new(r.x, y, r.w, 120.0), &tr("Reading training logs"), 0.3);
            } else if self.error.is_none() {
                empty(ui, Rect::new(r.x, y, r.w, r.bottom() - y), &tr("Open a run"), &tr("Point at a training output folder: TensorBoard runs/, a Hugging Face output_dir with trainer_state.json, a W&B run folder or CSV export, or an mlruns folder."));
            }
            return;
        }
        let shown = self.shown();
        let tags = self.tags();
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(4, 10.0);
        stat(ui, tiles[0], &tr("Runs"), &format!("{} / {}", shown.len(), self.runs.len()));
        stat(ui, tiles[1], &tr("Curves"), &tags.len().to_string());
        let pts: usize = shown.iter().map(|r| r.scalars.get(&self.tag).map_or(0, Vec::len)).sum();
        stat(ui, tiles[2], &tr("Points in this curve"), &pts.to_string());
        let best = shown.iter().filter_map(|r| r.best(&self.tag).map(|b| (r.name.clone(), b))).fold(None::<(String, f64)>, |acc, x| {
            let lower = !(self.tag.contains("acc") || self.tag.contains("f1") || self.tag.contains("reward"));
            match acc {
                Some(a) if (x.1 < a.1) != lower => Some(a),
                _ => Some(x),
            }
        });
        stat(ui, tiles[3], &tr("Best"), &best.map_or("—".into(), |(n, v)| format!("{} · {}", fmt(v as f32), short(&n, 18))));
        y += 76.0;
        // Run list (left), chart (right).
        let lw = 250.0f32.min(r.w * 0.3);
        let body_h = (r.bottom() - y).max(200.0);
        let chart_h = (body_h * 0.6).max(180.0);
        let list = ui.panel(ui.at(r, 0.0, lw, y, chart_h), &tr("Runs"));
        let mut yy = list.y;
        let mut toggles = Vec::new();
        for (i, run) in self.runs.iter().enumerate() {
            if yy + 22.0 > list.bottom() {
                break;
            }
            let color = th.palette[i % th.palette.len()];
            let row = Rect::new(list.x, yy, list.w, 22.0);
            let mut on = self.on[i];
            ui.canvas.fill_round_rect(Rect::new(ui.at(row, 0.0, 10.0, yy + 6.0, 10.0).x, yy + 6.0, 10.0, 10.0), 3.0, if on { color } else { th.border });
            if ui.checkbox(ui.at(row, 16.0, row.w - 16.0, yy + 1.0, 20.0), &short(&format!("{} · {}", run.name, run.source), 34), &mut on) {
                toggles.push((i, on));
            }
            yy += 24.0;
        }
        for (i, on) in toggles {
            self.on[i] = on;
        }
        let right = ui.at(r, lw + 12.0, r.w - lw - 12.0, y, chart_h);
        let panel = ui.panel(right, &trf("{} by step", &[&self.tag]));
        let (bar, plot) = panel.take_top(34.0);
        let opts: Vec<String> = tags.clone();
        let chosen = opts.iter().position(|x| *x == self.tag).unwrap_or(0);
        let dd_w = 240.0f32.min(bar.w * 0.34);
        if !opts.is_empty() {
            if let Some(k) = ui.dropdown(id("runs-tag"), ui.at(bar, 0.0, dd_w, bar.y, 28.0), &opts, chosen) {
                self.tag = opts[k].clone();
            }
        }
        let sm_lbl = tr("Smoothing");
        let sm_lw = (ui.text_width(&sm_lbl, 11.5, Font::Regular) + 8.0).min(80.0);
        let log_lbl = tr("Log scale");
        let log_w = (ui.text_width(&log_lbl, 12.0, Font::Regular) + 28.0).min(120.0);
        let x0 = dd_w + 10.0;
        let val_w = 36.0;
        let slider_w = (bar.w - x0 - sm_lw - val_w - log_w - 22.0).clamp(40.0, 140.0);
        ui.label(ui.at(bar, x0, sm_lw, bar.y + 5.0, 18.0), &sm_lbl, 11.5, Font::Regular, th.muted);
        let mut sm = self.smoothing;
        if ui.slider(id("runs-smooth"), ui.at(bar, x0 + sm_lw + 4.0, slider_w, bar.y + 1.0, 26.0), &mut sm, 0.0, 0.99) {
            self.smoothing = sm;
        }
        let vx = x0 + sm_lw + 4.0 + slider_w + 4.0;
        ui.label(ui.at(bar, vx, val_w, bar.y + 5.0, 18.0), &format!("{:.2}", self.smoothing), 11.5, Font::Mono, th.ink2);
        let lx = (bar.w - log_w).max(vx + val_w + 4.0);
        let mut lg = self.log_y;
        if ui.checkbox(ui.at(bar, lx, (bar.w - lx).max(0.0), bar.y + 4.0, 20.0), &log_lbl, &mut lg) {
            self.log_y = lg;
        }
        let series: Vec<(Vec<(f64, f64)>, Color, Option<Vec<(f64, f64)>>)> = self
            .runs
            .iter()
            .enumerate()
            .filter(|(i, _)| self.on[*i])
            .filter_map(|(i, run)| {
                let v = run.scalars.get(&self.tag)?;
                let raw: Vec<(f64, f64)> = v.iter().map(|p| (p.0, p.1)).collect();
                let sm = (self.smoothing > 0.0).then(|| {
                    let s = runs::smooth(&raw.iter().map(|p| p.1).collect::<Vec<_>>(), self.smoothing as f64);
                    raw.iter().zip(s).map(|(p, s)| (p.0, s)).collect()
                });
                Some((raw, th.palette[i % th.palette.len()], sm))
            })
            .collect();
        xy_chart(ui, plot, &series, self.log_y);
        y += chart_h + 12.0;
        // Hyper-parameters: what differs between the shown runs first.
        let shown = self.shown();
        let (diff, same) = runs::hparam_table(&shown);
        let rows: Vec<(String, Vec<String>, bool)> = diff.into_iter().map(|(k, v)| (k, v, true)).chain(same.into_iter().map(|(k, v)| (k, vec![v; shown.len().max(1)], false))).collect();
        let hp = ui.panel(ui.at(r, 0.0, r.w, y, (r.bottom() - y).max(80.0)), &tr("Hyper-parameters (different ones first)"));
        if rows.is_empty() {
            ui.label(hp, &tr("These logs carry no hyper-parameters."), 12.0, Font::Regular, th.muted);
            return;
        }
        use crate::components::table::{Column, Value};
        let names: Vec<String> = shown.iter().take(5).map(|r| short(&r.name, 22)).collect();
        let mut cols = vec![Column::new(mark("Setting"), 0.28)];
        for n in &names {
            cols.push(Column::named(n, 0.72 / names.len().max(1) as f32));
        }
        let cell = |row: usize, c: usize| {
            let (k, v, d) = &rows[row];
            if c == 0 {
                Value::Text(if *d { format!("● {k}") } else { k.clone() })
            } else {
                Value::Text(v.get(c - 1).cloned().unwrap_or_default())
            }
        };
        self.table.draw(ui, ctx, "runs-hparams", hp, &cols, rows.len(), 24.0, &cell, None);
    }
}

// ---------------------------------------------------------------------------------------------
// Dataset link (E25)

#[derive(Clone)]
struct LossRow {
    index: usize,
    text: String,
    nll: f64,
    ppl: f64,
    min_k: f64,
    tokens: usize,
}

#[derive(Clone)]
struct ContRow {
    index: usize,
    text: String,
    overlap: f64,
    seen: usize,
    total: usize,
    min_k: Option<f64>,
    verdict: &'static str,
}

enum LinkEvent {
    Loss(LossRow),
    Cont(ContRow),
    Note(String),
    Failed(String),
}

pub struct DataLink {
    tab: usize,
    dataset: String,
    eval: String,
    limit: f32,
    ngram: f32,
    use_model: bool,
    stream: Option<Stream<LinkEvent>>,
    loss: Vec<LossRow>,
    cont: Vec<ContRow>,
    note: String,
    error: Option<String>,
    started: bool,
    table: crate::components::table::Table,
}

impl Default for DataLink {
    fn default() -> Self {
        let tab = match std::env::var("MODELDIVE_LINK_TAB").as_deref() {
            Ok("contamination") => 1,
            _ => 0,
        };
        DataLink { tab, dataset: std::env::var("MODELDIVE_LINK_DATASET").unwrap_or_default(), eval: std::env::var("MODELDIVE_LINK_EVAL").unwrap_or_default(), limit: 200.0, ngram: 13.0, use_model: true, stream: None, loss: Vec::new(), cont: Vec::new(), note: String::new(), error: None, started: false, table: Default::default() }
    }
}

const LINK_TABS: [&str; 2] = [mark("Loss per row"), mark("Contamination")];

impl DataLink {
    fn trained(&self, ctx: &Ctx) -> Vec<(String, String)> {
        let Some(m) = ctx.model.as_ref() else { return Vec::new() };
        datalink::trained_on(&m.path, &m.source.metadata(), &m.source.config(), &m.source.format())
    }
    fn start_loss(&mut self, ctx: &mut Ctx) -> String {
        let Some(engine) = ctx.model.as_mut().and_then(|m| m.engine()) else { return tr("Open a text model first (its engine must be loaded).") };
        let rows = match crate::bench::read_rows(self.dataset.trim()) {
            Ok(r) => r,
            Err(e) => return trf("Could not read the dataset: {}", &[&e]),
        };
        let limit = self.limit as usize;
        self.loss.clear();
        self.error = None;
        self.tab = 0;
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let n = rows.len().min(limit);
                    for (i, row) in rows.iter().take(limit).enumerate() {
                        if modeldive_core::stop::check().is_err() {
                            return;
                        }
                        p.set(i as f32 / n.max(1) as f32, format!("{} / {}", i + 1, n));
                        let text = datalink::row_text(row);
                        match datalink::row_loss(&engine, &text, 512) {
                            Ok((nll, ppl, min_k, tokens)) => {
                                if !send(LinkEvent::Loss(LossRow { index: i, text, nll, ppl, min_k, tokens })) {
                                    return;
                                }
                            }
                            Err(e) => {
                                send(LinkEvent::Note(format!("row {}: {e}", i + 1)));
                            }
                        }
                    }
                },
                LinkEvent::Failed,
            )
            .named(&tr("Loss per dataset row")),
        );
        self.started = true;
        tr("Scoring every row")
    }
    fn start_contamination(&mut self, ctx: &mut Ctx) -> String {
        let train = match crate::bench::read_rows(self.dataset.trim()) {
            Ok(r) => r,
            Err(e) => return trf("Could not read the training set: {}", &[&e]),
        };
        let eval = match crate::bench::read_rows(self.eval.trim()) {
            Ok(r) => r,
            Err(e) => return trf("Could not read the eval set: {}", &[&e]),
        };
        let engine = if self.use_model { ctx.model.as_mut().and_then(|m| m.engine()) } else { None };
        let (n, limit) = (self.ngram as usize, self.limit as usize);
        self.cont.clear();
        self.error = None;
        self.tab = 1;
        let work = move |send: &dyn Fn(LinkEvent) -> bool, p: &crate::jobs::Progress| {
            p.set(0.0, format!("indexing {} training rows", train.len()));
            let texts: Vec<String> = train.iter().map(datalink::row_text).collect();
            let ix = datalink::Index::build(texts.iter().map(String::as_str), n);
            send(LinkEvent::Note(format!("{} training rows, {}-word n-grams", ix.rows, n)));
            let total = eval.len().min(limit);
            for (i, row) in eval.iter().take(limit).enumerate() {
                if modeldive_core::stop::check().is_err() {
                    return;
                }
                p.set(i as f32 / total.max(1) as f32, format!("{} / {}", i + 1, total));
                let text = datalink::row_text(row);
                let (overlap, seen, tot) = ix.overlap(&text);
                let min_k = engine.as_ref().and_then(|e| datalink::row_loss(e, &text, 256).ok()).map(|x| x.2);
                if !send(LinkEvent::Cont(ContRow { index: i, verdict: datalink::row_verdict(overlap, min_k), text, overlap, seen, total: tot, min_k })) {
                    return;
                }
            }
        };
        self.stream = Some(if self.use_model { Stream::spawn_model(work, LinkEvent::Failed) } else { Stream::spawn(work) }.named(&tr("Contamination check")));
        self.started = true;
        tr("Checking the eval set against the training set")
    }
    fn pump(&mut self, ctx: &Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for ev in std::mem::take(&mut s.items) {
            match ev {
                LinkEvent::Loss(r) => self.loss.push(r),
                LinkEvent::Cont(r) => self.cont.push(r),
                LinkEvent::Note(n) => self.note = n,
                LinkEvent::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
            let model = ctx.model.as_ref().map(|m| m.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()).unwrap_or_default();
            if self.tab == 0 && !self.loss.is_empty() {
                let n = self.loss.len() as f64;
                let mean = self.loss.iter().map(|r| r.nll).sum::<f64>() / n;
                let mut rec = crate::results::Record::new("dataset_loss", &model, &trf("Loss on {}", &[&short(&self.dataset, 40)]), vec![("mean_nll".into(), mean), ("rows".into(), n)]);
                rec.detail = self.data(ctx);
                crate::results::append(&rec);
            } else if self.tab == 1 && !self.cont.is_empty() {
                let s = datalink::summary(&self.cont_json());
                let mut rec = crate::results::Record::new("contamination", &model, &trf("Contamination of {}", &[&short(&self.eval, 40)]), vec![("contaminated".into(), s.get("contaminated").and_then(Json::as_f64).unwrap_or(0.0)), ("rows".into(), self.cont.len() as f64)]);
                rec.detail = s;
                crate::results::append(&rec);
            }
        }
    }
    fn cont_json(&self) -> Vec<Json> {
        self.cont.iter().map(|r| obj! { "row" => r.index as i64, "text" => short(&r.text, 300), "overlap" => r.overlap, "ngrams_seen" => r.seen as i64, "ngrams" => r.total as i64, "min_k" => r.min_k.map(Json::from).unwrap_or(Json::Null), "verdict" => r.verdict }).collect()
    }
}

impl View for DataLink {
    fn name(&self) -> &'static str {
        mark("Dataset link")
    }
    fn group(&self) -> &'static str {
        mark("Data")
    }
    fn section(&self) -> Section {
        Section::Data
    }
    fn hint(&self) -> &'static str {
        mark("Which data a model was trained on, its loss on every row of a dataset, and whether an eval set leaked into the training data")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn reset(&mut self) {
        self.stream = None;
        self.loss.clear();
        self.cont.clear();
        self.note.clear();
        self.error = None;
        self.started = false;
        self.table = Default::default();
    }
    fn context(&self, ctx: &Ctx) -> String {
        let tr_on: Vec<String> = self.trained(ctx).into_iter().map(|(d, f)| format!("{d} ({f})")).collect();
        let mut s = format!("Dataset link view, tab {}. Trained on (claimed): {}.", LINK_TABS[self.tab], if tr_on.is_empty() { "nothing stated".into() } else { tr_on.join(", ") });
        if !self.loss.is_empty() {
            let mean = self.loss.iter().map(|r| r.nll).sum::<f64>() / self.loss.len() as f64;
            s.push_str(&format!(" Loss on {}: {} rows, mean {:.3} nats/token.", self.dataset, self.loss.len(), mean));
        }
        if !self.cont.is_empty() {
            s.push_str(&format!(" Contamination of {}: {}.", self.eval, datalink::summary(&self.cont_json()).to_compact()));
        }
        s
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let mut hard: Vec<&LossRow> = self.loss.iter().collect();
        hard.sort_by(|a, b| b.nll.total_cmp(&a.nll));
        obj! {
            "trained_on" => Json::Array(self.trained(ctx).into_iter().map(|(d, f)| obj! { "dataset" => d, "from" => f }).collect()),
            "dataset" => self.dataset.as_str(), "eval" => self.eval.as_str(),
            "loss" => Json::Array(hard.iter().map(|r| obj! { "row" => r.index as i64, "text" => short(&r.text, 300), "nll" => r.nll, "perplexity" => r.ppl, "min_k" => r.min_k, "tokens" => r.tokens as i64 }).collect()),
            "contamination" => Json::Array(self.cont_json()),
            "summary" => datalink::summary(&self.cont_json()),
            "running" => self.stream.is_some(),
            "error" => self.error.clone().map(Json::from).unwrap_or(Json::Null),
        }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "trained_on [{dataset, from}], dataset, eval, loss [{row, text, nll (nats/token), perplexity, min_k, tokens}] hardest first, contamination [{row, text, overlap (share of the row's n-grams in the training set), ngrams_seen, ngrams, min_k, verdict contaminated | partial overlap | familiar to the model | clean}], summary, running, error.");
        vec![
            A::new("tab", mark("Show a Dataset link tab"), "Switch between the loss and contamination tabs.").choice("tab", "loss or contamination.", &["loss", "contamination"]).req().read_only().returns("data", d.clone()),
            A::new("loss", mark("Score every row"), "The open text model's loss on every row of a dataset (JSON lines, JSON, CSV): mean negative log-likelihood per token, perplexity and Min-20% log-probability; hardest rows first.").path("dataset", "Dataset file.").int("limit", "Most rows (default 200).").range(1.0, 100000.0).long().read_only().returns("data", d.clone()),
            A::new("contamination", mark("Check for contamination"), "Which rows of an eval set appear in a training set: share of each eval row's n-grams (13 words by default, as GPT-3 and lm-eval-harness decontamination) found in the training rows, plus the open model's Min-20% familiarity with the row when use_model.").path("train", "Training set file.").path("eval", "Eval set file.").int("ngram", "n-gram length in words (default 13).").range(3.0, 50.0).int("limit", "Most eval rows (default 200).").range(1.0, 100000.0).bool("use_model", "Also score each eval row with the open model (default true).").long().read_only().returns("data", d.clone()),
            A::new("stop", mark("Stop"), "Stop the running scoring.").read_only().returns("data", d.clone()),
            A::new("read", mark("Read the dataset link"), "Claimed training datasets, per-row losses and the contamination table, as data.").read_only().returns("data", d),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let a = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        if let Some(l) = args.get("limit").and_then(Json::as_f64) {
            self.limit = l as f32;
        }
        match action {
            "tab" => {
                self.tab = usize::from(a("tab")? == "contamination");
                Some(LINK_TABS[self.tab].to_string())
            }
            "loss" => {
                if let Some(d) = a("dataset") {
                    self.dataset = d;
                }
                Some(self.start_loss(ctx))
            }
            "contamination" => {
                if let Some(d) = a("train") {
                    self.dataset = d;
                }
                if let Some(e) = a("eval") {
                    self.eval = e;
                }
                if let Some(n) = args.get("ngram").and_then(Json::as_f64) {
                    self.ngram = n as f32;
                }
                if let Some(u) = args.get("use_model").and_then(Json::as_bool) {
                    self.use_model = u;
                }
                Some(self.start_contamination(ctx))
            }
            "stop" => {
                if let Some(s) = self.stream.as_ref() {
                    s.progress.cancel();
                }
                Some("stopped".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        // MODELDIVE_AUTOSTART: run the tab's job once (snapshots).
        if !self.started && std::env::var_os("MODELDIVE_AUTOSTART").is_some() && !self.dataset.is_empty() {
            if self.tab == 0 {
                if ctx.model.as_mut().and_then(|m| m.engine()).is_some() {
                    self.start_loss(ctx);
                }
            } else if !self.eval.is_empty() && (!self.use_model || ctx.model.as_mut().and_then(|m| m.engine()).is_some()) {
                self.start_contamination(ctx);
            }
        }
        self.pump(ctx);
        let th = ui.theme.clone();
        ui.state.animating |= self.stream.is_some();
        let r = header(ui, r, &tr("Dataset link"), &tr("What the model's files say it was trained on, how hard each row of a dataset is for it, and whether rows of an eval set were in the training data."));
        let mut y = r.y;
        // Trained on.
        let claimed = self.trained(ctx);
        let line = if claimed.is_empty() { tr("Trained on: the model's files name no dataset.") } else { trf("Trained on (claimed): {}", &[&claimed.iter().map(|(d, f)| format!("{d} · {f}")).collect::<Vec<_>>().join(", ")]) };
        ui.paragraph(ui.at(r, 0.0, r.w.min(1000.0), y, 18.0), &line, 12.5, Font::Medium, if claimed.is_empty() { th.muted } else { th.ink });
        y += 28.0;
        let words: Vec<String> = LINK_TABS.iter().map(|x| tr(x)).collect();
        let names: Vec<&str> = words.iter().map(String::as_str).collect();
        if let Some(k) = crate::components::act::tabs(ui, "tab", ui.at(r, 0.0, 360.0f32.min(r.w), y, 30.0), &names, self.tab) {
            self.tab = k;
        }
        y += 42.0;
        let fw = ((r.w - 300.0) / if self.tab == 1 { 2.0 } else { 1.0 }).clamp(140.0, 520.0);
        ui.text_field(id("link-data"), ui.at(r, 0.0, fw, y, 30.0), &mut self.dataset, &if self.tab == 0 { tr("Dataset file (JSON lines, JSON or CSV)…") } else { tr("Training set file…") });
        let mut x = fw + 10.0;
        if self.tab == 1 {
            ui.text_field(id("link-eval"), ui.at(r, x, fw, y, 30.0), &mut self.eval, &tr("Eval set file…"));
            x += fw + 10.0;
        }
        let running = self.stream.is_some();
        if running {
            if crate::components::act::button(ui, "stop", ui.at(r, x, 120.0, y, 30.0), &tr("Stop"), ButtonKind::Normal) {
                self.act(ctx, "stop", &Json::object());
            }
        } else {
            let (label, action) = if self.tab == 0 { (tr("Score every row"), "loss") } else { (tr("Check"), "contamination") };
            if crate::components::act::button_enabled(ui, action, ui.at(r, x, 150.0, y, 30.0), &label, ButtonKind::Primary, !self.dataset.trim().is_empty() && (self.tab == 0 || !self.eval.trim().is_empty())) {
                let said = self.act(ctx, action, &Json::object());
                if let Some(s) = said {
                    ctx.notify(modeldive_ui::NoticeKind::Info, s);
                }
            }
        }
        if self.tab == 1 {
            let mut u = self.use_model;
            if ui.checkbox(ui.at(r, x + 160.0, 200.0, y + 5.0, 20.0), &tr("Also ask the model"), &mut u) {
                self.use_model = u;
            }
        }
        y += 40.0;
        if let Some(e) = &self.error {
            ui.paragraph(ui.at(r, 0.0, r.w.min(900.0), y, 18.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, th.warning);
            y += 24.0;
        }
        if let Some(s) = self.stream.as_ref() {
            let (k, msg) = s.progress.get();
            ui.progress(ui.at(r, 0.0, 200.0, y + 6.0, 6.0), k);
            ui.label(ui.at(r, 210.0, r.w - 210.0, y, 18.0), &format!("{msg}  {}", self.note), 11.5, Font::Regular, th.muted);
            y += 24.0;
        }
        use crate::components::table::{Column, Value};
        let rest = Rect::new(r.x, y, r.w, (r.bottom() - y).max(120.0));
        if self.tab == 0 {
            if self.loss.is_empty() {
                return empty(ui, rest, &tr("No rows scored yet"), &tr("Choose a dataset and score it: the rows the model finds hardest come first, the easiest (perhaps memorised) last."));
            }
            let n = self.loss.len() as f64;
            let mean = self.loss.iter().map(|r| r.nll).sum::<f64>() / n;
            let tiles = Rect::new(rest.x, rest.y, rest.w, 64.0).columns(4, 10.0);
            stat(ui, tiles[0], &tr("Rows"), &self.loss.len().to_string());
            stat(ui, tiles[1], &tr("Mean loss (nats/token)"), &format!("{mean:.3}"));
            stat(ui, tiles[2], &tr("Perplexity"), &format!("{:.2}", mean.exp()));
            stat(ui, tiles[3], &tr("Very familiar rows"), &self.loss.iter().filter(|r| r.min_k > -3.0).count().to_string());
            let mut rows = self.loss.clone();
            rows.sort_by(|a, b| b.nll.total_cmp(&a.nll));
            let body = Rect::new(rest.x, rest.y + 76.0, rest.w, rest.h - 76.0);
            ui.card(body);
            let cols = [Column::new(mark("Row"), 0.07), Column::new(mark("Loss"), 0.1), Column::new(mark("Perplexity"), 0.1), Column::new(mark("Min-20%"), 0.1), Column::new(mark("Tokens"), 0.08), Column::new(mark("Text"), 0.55)];
            let cell = |i: usize, c: usize| {
                let x = &rows[i];
                match c {
                    0 => Value::Num(x.index as f64, (x.index + 1).to_string()),
                    1 => Value::Num(x.nll, format!("{:.3}", x.nll)),
                    2 => Value::Num(x.ppl, format!("{:.2}", x.ppl)),
                    3 => Value::Num(x.min_k, format!("{:.2}", x.min_k)),
                    4 => Value::Num(x.tokens as f64, x.tokens.to_string()),
                    _ => Value::Text(short(&x.text, 140)),
                }
            };
            self.table.draw(ui, ctx, "link-loss", body.inset(6.0), &cols, rows.len(), 26.0, &cell, None);
        } else {
            if self.cont.is_empty() {
                return empty(ui, rest, &tr("Nothing checked yet"), &tr("Give a training set and an eval set: every eval row's 13-word n-grams are looked up in the training rows, and the model says how familiar each row is."));
            }
            let s = datalink::summary(&self.cont_json());
            let g = |k: &str| s.get(k).and_then(Json::as_i64).unwrap_or(0).to_string();
            let tiles = Rect::new(rest.x, rest.y, rest.w, 64.0).columns(4, 10.0);
            stat(ui, tiles[0], &tr("Eval rows"), &g("rows"));
            stat(ui, tiles[1], &tr("Contaminated"), &g("contaminated"));
            stat(ui, tiles[2], &tr("Partial overlap"), &g("partial"));
            stat(ui, tiles[3], &tr("Familiar to the model"), &g("familiar"));
            let mut rows = self.cont.clone();
            rows.sort_by(|a, b| b.overlap.total_cmp(&a.overlap).then(b.min_k.unwrap_or(-99.0).total_cmp(&a.min_k.unwrap_or(-99.0))));
            let body = Rect::new(rest.x, rest.y + 76.0, rest.w, rest.h - 76.0);
            ui.card(body);
            let cols = [Column::new(mark("Row"), 0.07), Column::new(mark("Overlap"), 0.1), Column::new(mark("n-grams"), 0.1), Column::new(mark("Min-20%"), 0.09), Column::new(mark("Verdict"), 0.16), Column::new(mark("Text"), 0.48)];
            let cell = |i: usize, c: usize| {
                let x = &rows[i];
                match c {
                    0 => Value::Num(x.index as f64, (x.index + 1).to_string()),
                    1 => Value::Num(x.overlap, format!("{:.0}%", x.overlap * 100.0)),
                    2 => Value::Num(x.seen as f64, format!("{} / {}", x.seen, x.total)),
                    3 => Value::Num(x.min_k.unwrap_or(f64::NAN), x.min_k.map_or("—".into(), |m| format!("{m:.2}"))),
                    4 => Value::Text(tr(x.verdict)),
                    _ => Value::Text(short(&x.text, 120)),
                }
            };
            self.table.draw(ui, ctx, "link-cont", body.inset(6.0), &cols, rows.len(), 26.0, &cell, None);
        }
    }
}

/// Verdict words, for the translation files.
#[allow(dead_code)]
const VERDICTS: [&str; 4] = [mark("contaminated"), mark("partial overlap"), mark("familiar to the model"), mark("clean")];

// ---------------------------------------------------------------------------------------------
// Script console (E26)

#[derive(Default)]
struct ScriptRun {
    lines: Vec<(bool, String)>,
    done: bool,
    results: Vec<Json>,
}

pub struct ScriptConsole {
    script: String,
    run: Arc<Mutex<ScriptRun>>,
    job: Option<crate::jobs::Job<()>>,
    running: bool,
    started: bool,
}

const EXAMPLE_SCRIPT: &str = "# One capability call per line: name {json arguments}\n# $last.key uses a field of the previous result.\nmodel.current\nviews.current\nresults.list {\"limit\": 3}\n";

impl Default for ScriptConsole {
    fn default() -> Self {
        let script = std::env::var("MODELDIVE_SCRIPT").ok().map(|s| std::fs::read_to_string(&s).unwrap_or(s)).unwrap_or_else(|| EXAMPLE_SCRIPT.to_string());
        ScriptConsole { script, run: Default::default(), job: None, running: false, started: false }
    }
}

/// Parse a script line into (capability, args). Blank lines and `#` comments give None.
pub fn parse_line(line: &str, last: &Json) -> Option<Result<(String, Json), String>> {
    let l = line.trim();
    if l.is_empty() || l.starts_with('#') {
        return None;
    }
    let (name, rest) = l.split_once(char::is_whitespace).unwrap_or((l, ""));
    let mut rest = rest.trim().to_string();
    // $last.key → the previous result's field, as JSON. Advance cursor past each replacement
    // so a previous result containing "$last." cannot trigger an infinite loop.
    let mut cursor = 0usize;
    while let Some(rel) = rest[cursor..].find("$last.") {
        let i = cursor + rel;
        let tail = &rest[i + 6..];
        let end = tail.find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.')).unwrap_or(tail.len());
        let mut v = last.clone();
        for k in tail[..end].split('.') {
            v = v.get(k).cloned().unwrap_or(Json::Null);
        }
        let rep = v.to_compact();
        let after = tail[end..].to_string();
        rest.truncate(i);
        rest.push_str(&rep);
        cursor = rest.len();
        rest.push_str(&after);
    }
    let args = if rest.is_empty() { Ok(Json::object()) } else { Json::parse(&rest).map_err(|e| format!("{name}: arguments are not JSON ({e})")) };
    Some(args.map(|a| (name.to_string(), a)))
}

/// Capabilities forbidden inside ScriptConsole (prevents privilege escalation via pipelines,
/// assistant auto-approval, settings tampering, token management, plugins, recursion, or
/// arbitrary file writes / network exfiltration).
pub fn script_allows(name: &str, args: &Json) -> Result<(), String> {
    let norm = name.trim().to_ascii_lowercase().replace('.', "_");
    if norm.starts_with("view_script_console_")
        || norm.starts_with("view_plugins_")
        || norm.starts_with("tokens_")
        || norm.starts_with("pipeline_")
        || norm.starts_with("assistant_")
        || norm == "settings_set"
        || norm.starts_with("settings_set_")
    {
        return Err(format!("{name}: blocked in Script console (scripts cannot run scripts, plugins, pipelines, assistant actions, settings changes or manage tokens)"));
    }
    // Check catalog flags & dynamic scopes when registered: disallow file writes, network access, and admin scopes.
    let dot_name = name.trim().to_ascii_lowercase().replace('_', ".");
    if let Some(cap) = crate::catalog::all().iter().find(|c| c.name == name || c.name == dot_name || c.name.replace('.', "_") == norm) {
        let req = crate::catalog::scopes::required_for(cap, args);
        if req.contains(&crate::catalog::scopes::Scope::Admin)
            || req.contains(&crate::catalog::scopes::Scope::Files)
            || req.contains(&crate::catalog::scopes::Scope::Network)
        {
            return Err(format!("{name}: blocked in Script console (file writes, network calls and admin actions are restricted)"));
        }
    }
    // Also reject explicit remote URI or save_to file-write arguments even on dynamically named capabilities.
    if args.get("save_to").and_then(Json::as_str).is_some_and(|s| !s.is_empty())
        || args.get("path").and_then(Json::as_str).is_some_and(crate::catalog::scopes::is_remote_uri)
        || args.get("url").and_then(Json::as_str).is_some_and(crate::catalog::scopes::is_remote_uri)
    {
        return Err(format!("{name}: blocked in Script console (file writes and remote network URIs are restricted)"));
    }
    Ok(())
}

impl ScriptConsole {
    fn start(&mut self, ctx: &Ctx) -> String {
        let Some(h) = ctx.api.clone() else { return tr("The app's call queue is not available here.") };
        if self.running {
            return tr("A script is running.");
        }
        let script = self.script.clone();
        let run = Arc::new(Mutex::new(ScriptRun::default()));
        self.run = run.clone();
        self.running = true;
        let run_bg = run.clone();
        self.job = Some(
            crate::jobs::Job::spawn(move |p| {
                let mut last = Json::Null;
                for line in script.lines() {
                    if p.cancelled() {
                        break;
                    }
                    let Some(parsed) = parse_line(line, &last) else { continue };
                    let say = |ok: bool, s: String| {
                        if let Ok(mut r) = run_bg.lock() {
                            r.lines.push((ok, s));
                        }
                    };
                    let (name, args) = match parsed {
                        Ok(x) => x,
                        Err(e) => {
                            say(false, e);
                            break;
                        }
                    };
                    if let Err(reason) = script_allows(&name, &args) {
                        say(false, reason);
                        break;
                    }
                    say(true, format!("› {name} {}", short(&args.to_compact(), 200)));
                    match h.call_wait(&name, args, "script", std::time::Duration::from_secs(1800), &mut |_, _| !p.cancelled()) {
                        Ok(v) => {
                            say(true, short(&v.json.to_compact(), 600));
                            last = v.json.clone();
                            if let Ok(mut r) = run_bg.lock() {
                                r.results.push(v.json);
                            }
                        }
                        Err(e) => {
                            say(false, format!("{}: {}", e.code, e.message));
                            break;
                        }
                    }
                }
                if let Ok(mut r) = run_bg.lock() {
                    r.done = true;
                }
                Ok(())
            })
            .named(&tr("Running the script")),
        );
        tr("Running the script")
    }
}

impl View for ScriptConsole {
    fn name(&self) -> &'static str {
        mark("Script console")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn section(&self) -> Section {
        Section::App
    }
    fn hint(&self) -> &'static str {
        mark("Drive the app with a few lines: one capability call per line, results below; the Python bridge does the same from a notebook")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.running
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let r = self.run.lock().map(|r| r.lines.iter().rev().take(6).map(|l| l.1.clone()).collect::<Vec<_>>().join(" | ")).unwrap_or_default();
        format!("Script console{}. Script:\n{}\nLast output: {r}", if self.running { " (running)" } else { "" }, self.script)
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let r = self.run.lock();
        let (lines, results) = r.map(|r| (r.lines.clone(), r.results.clone())).unwrap_or_default();
        obj! { "script" => self.script.as_str(), "running" => self.running, "output" => Json::Array(lines.into_iter().map(|(ok, s)| obj! { "ok" => ok, "text" => s }).collect()), "results" => Json::Array(results) }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "script, running, output [{ok, text}], results [each call's result].");
        vec![
            A::new("run", mark("Run the script"), "Run a script in the app's console: one capability call per line, `name {json args}`, `#` comments, `$last.key` for a field of the previous result. Stops at the first error. Scripts cannot run scripts.").str("script", "The script (default: the console's text).").long().returns("data", d.clone()),
            A::new("example", mark("Load the example script"), "Put the example script in the console.").returns("data", d.clone()),
            A::new("read", mark("Read the console"), "The script, its output lines and every call's result, as data.").read_only().returns("data", d),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "run" => {
                if let Some(s) = args.get("script").and_then(Json::as_str) {
                    self.script = s.to_string();
                }
                Some(self.start(ctx))
            }
            "example" => {
                self.script = EXAMPLE_SCRIPT.to_string();
                Some("example loaded".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if let Some(j) = self.job.as_mut() {
            if j.done().is_some() {
                self.job = None;
                self.running = false;
            }
        }
        if self.running && self.run.lock().is_ok_and(|r| r.done) {
            self.running = false;
            self.job = None;
        }
        if !self.started && std::env::var_os("MODELDIVE_AUTOSTART").is_some() {
            self.started = true;
            self.start(ctx);
        }
        ui.state.animating |= self.running;
        let th = ui.theme.clone();
        let r = header(ui, r, &tr("Script console"), &tr("Every feature of the app is a capability. Write one call per line — the same names the API, MCP and the Python bridge use — and run them in order."));
        let (left, right) = r.take_left((r.w * 0.45).max(280.0));
        let (bar, edit) = left.pad(0.0, 0.0, 12.0, 0.0).take_bottom(44.0);
        crate::components::act::text_area(ui, "run", id("script-text"), edit, &mut self.script, "model.current");
        let bar = bar.pad(0.0, 10.0, 0.0, 0.0);
        if crate::components::act::button_enabled(ui, "run", ui.at(bar, 0.0, 120.0, bar.y, 32.0), &tr("Run"), ButtonKind::Primary, !self.running) {
            let s = self.start(ctx);
            ctx.notify(modeldive_ui::NoticeKind::Info, s);
        }
        if crate::components::act::button(ui, "example", ui.at(bar, 130.0, 130.0, bar.y, 32.0), &tr("Example"), ButtonKind::Ghost) {
            self.script = EXAMPLE_SCRIPT.to_string();
        }
        let out = ui.panel(right, &tr("Output"));
        let lines = self.run.lock().map(|r| r.lines.clone()).unwrap_or_default();
        if lines.is_empty() {
            ui.paragraph(Rect::new(out.x, out.y, out.w, 18.0), &tr("Run the script to see each call and its result here."), 12.0, Font::Regular, th.muted);
            return;
        }
        ui.scroll(id("script-out"), out, |ui, area| {
            let mut y = area.y;
            for (ok, l) in &lines {
                let color = if !ok { th.critical } else if l.starts_with('›') { th.ink } else { th.ink2 };
                let h = ui.paragraph(Rect::new(area.x, y, area.w, 16.0), l, 11.5, Font::Mono, color);
                y += h.max(16.0) + 4.0;
            }
            y - area.y
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Plugins (E28)

#[derive(Default)]
pub struct Plugins {
    list: Vec<plugins::Plugin>,
    listed: Option<std::time::Instant>,
    list_job: Option<crate::jobs::Job<Vec<plugins::Plugin>>>,
    run_job: Option<crate::jobs::Job<()>>,
    log: Arc<Mutex<plugins::RunLog>>,
    running: Option<String>,
    last: Option<String>,
}

const EXAMPLE_PLUGIN: &str = r#"{
  "id": "model-summary",
  "name": "Model summary",
  "version": "1",
  "description": "Prints what the app knows about the open model. An example: edit main.py to make your own.",
  "command": ["python3", "main.py"],
  "scopes": ["read"],
  "actions": [{ "name": "summary", "label": "Summarise the open model", "description": "Reads model.current and views.current and answers with a short summary." }]
}
"#;

const EXAMPLE_MAIN: &str = r#"# A ModelDive plugin: JSON lines on stdin/stdout. See plugin.json.
import json, os, sys

def call(name, **args):
    print(json.dumps({"call": name, "args": args}), flush=True)
    reply = json.loads(sys.stdin.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"]["message"])
    return reply["result"]

def log(text):
    print(json.dumps({"log": text}), flush=True)

action = os.environ.get("MODELDIVE_PLUGIN_ACTION", "summary")
model = call("model.current")
log("model: " + json.dumps(model)[:200])
view = call("views.current")
print(json.dumps({"done": {"action": action, "model": model.get("name") or model.get("path"), "view": view.get("view") or view}}), flush=True)
"#;

/// Write the example plugin into the plugins folder (never over an existing one).
pub fn write_example() -> Result<PathBuf, String> {
    let dir = plugins::folder().join("model-summary");
    if dir.join("plugin.json").exists() {
        return Ok(dir);
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("plugin.json"), EXAMPLE_PLUGIN).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("main.py"), EXAMPLE_MAIN).map_err(|e| e.to_string())?;
    Ok(dir)
}

impl Plugins {
    fn schedule_refresh(&mut self) {
        if self.list_job.is_none() {
            self.list_job = Some(crate::jobs::Job::spawn(|_| Ok(plugins::list())).named(&tr("Reading plugins")));
        }
    }

    pub fn start(&mut self, ctx: &Ctx, plugin: &str, action: &str, args: &Json) -> String {
        if let Some(r) = &self.running {
            return trf("{} is running; wait for it.", &[r]);
        }
        let Some(p) = self.list.iter().find(|p| p.id == plugin).cloned() else { return trf("No plugin {}", &[&plugin]) };
        let action = if action.is_empty() { p.actions.first().map(|a| a.name.clone()).unwrap_or_default() } else { action.to_string() };
        let log = Arc::new(Mutex::new(plugins::RunLog::default()));
        self.log = log.clone();
        let label = format!("{} · {}", p.name, action);
        self.running = Some(label.clone());
        let (h, args) = (ctx.api.clone(), args.clone());
        self.run_job = Some(
            crate::jobs::Job::spawn(move |_| {
                plugins::run(&p, &action, &args, h, log);
                Ok(())
            })
            .named(&trf("Running {}", &[&label])),
        );
        trf("Running {}", &[&label])
    }
}

impl View for Plugins {
    fn name(&self) -> &'static str {
        mark("Plugins")
    }
    fn group(&self) -> &'static str {
        mark("App")
    }
    fn section(&self) -> Section {
        Section::App
    }
    fn hint(&self) -> &'static str {
        mark("Programs that add actions to the app: each runs in a sandbox and talks to the app through its capabilities, with the scopes its manifest asks for")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.running.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let l: Vec<String> = self.list.iter().map(|p| format!("{} ({}; actions {})", p.id, scopes_text(p), p.actions.iter().map(|a| a.name.clone()).collect::<Vec<_>>().join(", "))).collect();
        format!("Plugins view: folder {}; {} plugins: {}.{}", plugins::folder().display(), self.list.len(), l.join("; "), self.last.as_ref().map(|s| format!(" Last run: {s}.")).unwrap_or_default())
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let log = self.log.lock().map(|l| l.clone()).unwrap_or_default();
        obj! {
            "folder" => plugins::folder().display().to_string(),
            "plugins" => Json::Array(self.list.iter().map(plugins::Plugin::to_json).collect()),
            "running" => self.running.clone().map(Json::from).unwrap_or(Json::Null),
            "log" => Json::Array(log.lines.iter().map(|l| Json::from(l.as_str())).collect()),
            "calls" => log.calls as i64, "refused" => log.refused as i64,
            "result" => match &log.done { Some(Ok(j)) => j.clone(), _ => Json::Null },
            "error" => match &log.done { Some(Err(e)) => Json::from(e.as_str()), _ => Json::Null },
        }
    }
    fn actions(&self) -> Vec<A> {
        let d = t("object", "folder, plugins [{id, name, version, description, folder, command, scopes, actions [{name, label, description}], problem}], running, log [lines], calls, refused, result (the plugin's answer), error.");
        vec![
            A::new("list", mark("List the plugins"), "Re-read the plugins folder (<settings>/plugins/<id>/plugin.json) and list every plugin with its actions and scopes.").read_only().returns("data", d.clone()),
            A::new("run", mark("Run a plugin"), "Run one action of a plugin: the plugin's program starts in a sandbox (macOS: no network, writes only in its folder) and calls the app's capabilities over JSON lines, limited to its manifest's scopes; the call waits for its answer.").str("plugin", "Plugin id.").req().str("action", "Action name (default: its first).").str("args", "Arguments for the plugin as a JSON object string.").long().returns("data", d.clone()),
            A::new("example", mark("Add the example plugin"), "Write the example plugin (model-summary, Python) into the plugins folder if it is not there.").returns("data", d.clone()),
            A::new("read", mark("Read the plugins"), "Plugins, the running one, its log and its last answer, as data.").read_only().returns("data", d),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "list" => {
                self.list = plugins::list();
                Some(format!("{} plugins", self.list.len()))
            }
            "run" => {
                let id = args.get("plugin").and_then(Json::as_str)?.to_string();
                let act = args.get("action").and_then(Json::as_str).unwrap_or("").to_string();
                let a = match args.get("args") {
                    Some(Json::Str(s)) if !s.trim().is_empty() => Json::parse(s).unwrap_or_else(|_| Json::object()),
                    Some(j @ Json::Object(_)) => j.clone(),
                    _ => Json::object(),
                };
                self.list = plugins::list();
                Some(self.start(ctx, &id, &act, &a))
            }
            "example" => {
                let r = write_example();
                self.list = plugins::list();
                Some(match r {
                    Ok(d) => trf("Example plugin in {}", &[&d.display().to_string()]),
                    Err(e) => e,
                })
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if let Some(j) = self.list_job.as_mut() {
            if let Some(res) = j.done() {
                if let Ok(list) = res {
                    self.list = list.clone();
                }
                self.listed = Some(std::time::Instant::now());
                self.list_job = None;
            }
        } else if self.listed.is_none_or(|t| t.elapsed().as_secs_f32() > 10.0) {
            self.schedule_refresh();
        }
        if let Some(j) = self.run_job.as_mut() {
            if j.done().is_some() {
                self.run_job = None;
            }
        }
        if self.running.is_some() && (self.run_job.is_none() || self.log.lock().is_ok_and(|l| l.done.is_some())) {
            let l = self.log.lock().map(|l| l.clone()).unwrap_or_default();
            self.last = Some(format!("{} → {}", self.running.take().unwrap_or_default(), match &l.done { Some(Ok(j)) => short(&j.to_compact(), 200), Some(Err(e)) => e.clone(), None => String::new() }));
            self.run_job = None;
        }
        ui.state.animating |= self.running.is_some() || self.list_job.is_some();
        let th = ui.theme.clone();
        let r = header(ui, r, &tr("Plugins"), &crate::lang::shortcuts(&tr("Each plugin is a folder with a plugin.json and a program. Its actions appear here and in the command palette (⌘K); it runs sandboxed and reaches the app only through the capabilities its scopes allow.")));
        let mut y = r.y;
        ui.label(ui.at(r, 0.0, r.w - 200.0, y + 6.0, 18.0), &trf("Folder: {}", &[&plugins::folder().display().to_string()]), 11.5, Font::Mono, th.muted);
        if crate::components::act::button(ui, "example", ui.at(r, r.w - 190.0, 190.0, y, 30.0), &tr("Add the example plugin"), ButtonKind::Normal) {
            if let Some(s) = self.act(ctx, "example", &Json::object()) {
                ctx.notify(modeldive_ui::NoticeKind::Success, s);
            }
        }
        y += 42.0;
        let (lr, rr) = Rect::new(r.x, y, r.w, r.bottom() - y).take_left((r.w * 0.5).max(300.0));
        let mut run = None;
        if self.list.is_empty() && self.list_job.is_none() {
            empty(ui, lr.pad(0.0, 0.0, 12.0, 0.0), &tr("No plugins yet"), &tr("Add the example plugin, or put a folder with a plugin.json in the plugins folder."));
        } else {
            let list = &self.list;
            let running = self.running.is_some();
            ui.scroll(id("plugins-list"), lr.pad(0.0, 0.0, 12.0, 0.0), |ui, area| {
                let mut yy = area.y;
                for p in list {
                    let h = 62.0 + p.actions.len() as f32 * 36.0;
                    let card = Rect::new(area.x, yy, area.w, h);
                    ui.card(card);
                    ui.label(ui.at(card, 14.0, card.w - 28.0, yy + 8.0, 20.0), &format!("{}  {}", p.name, p.version), 13.5, Font::Bold, th.ink);
                    let sub = p.problem.clone().unwrap_or_else(|| format!("{} · {}", scopes_text(p), short(&p.description, 90)));
                    ui.label(ui.at(card, 14.0, card.w - 28.0, yy + 30.0, 18.0), &sub, 11.5, Font::Regular, if p.problem.is_some() { th.critical } else { th.muted });
                    for (i, a) in p.actions.iter().enumerate() {
                        let br = ui.at(card, 14.0, (card.w - 28.0).min(360.0), yy + 56.0 + i as f32 * 36.0, 30.0);
                        if crate::components::act::button_enabled(ui, "run", br, &a.label, ButtonKind::Normal, !running && p.problem.is_none()) {
                            run = Some((p.id.clone(), a.name.clone()));
                        }
                    }
                    yy += h + 10.0;
                }
                yy - area.y
            });
        }
        if let Some((id, a)) = run {
            let s = self.start(ctx, &id, &a, &Json::object());
            ctx.notify(modeldive_ui::NoticeKind::Info, s);
        }
        let out = ui.panel(rr, &self.running.as_ref().map(|r| trf("Running {}", &[r])).unwrap_or_else(|| tr("Last run")));
        let log = self.log.lock().map(|l| l.clone()).unwrap_or_default();
        let mut lines = log.lines.clone();
        match &log.done {
            Some(Ok(j)) => lines.push(format!("✓ {} ({:.1} s, {} calls, {} refused)", short(&j.to_compact(), 400), log.seconds, log.calls, log.refused)),
            Some(Err(e)) => lines.push(format!("✕ {e}")),
            None => {}
        }
        if lines.is_empty() {
            ui.label(Rect::new(out.x, out.y, out.w, 18.0), &tr("Nothing run yet."), 12.0, Font::Regular, th.muted);
            return;
        }
        ui.scroll(id("plugin-log"), out, |ui, area| {
            let mut y = area.y;
            for l in &lines {
                let c = if l.starts_with('✕') { th.critical } else if l.starts_with('✓') { th.good } else { th.ink2 };
                let h = ui.paragraph(Rect::new(area.x, y, area.w, 16.0), l, 11.5, Font::Mono, c);
                y += h.max(16.0) + 4.0;
            }
            y - area.y
        });
    }
}

fn scopes_text(p: &plugins::Plugin) -> String {
    trf("scopes: {}", &[&crate::catalog::scopes::list_string(&p.scopes)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_lines() {
        assert!(parse_line("# hi", &Json::Null).is_none());
        let (n, a) = parse_line("results.list {\"limit\": 3}", &Json::Null).unwrap().unwrap();
        assert_eq!(n, "results.list");
        assert_eq!(a.get("limit").and_then(Json::as_i64), Some(3));
        let last = Json::parse(r#"{"id":"r7","x":{"y":2}}"#).unwrap();
        let (_, a) = parse_line("results.get {\"id\": $last.id, \"n\": $last.x.y}", &last).unwrap().unwrap();
        assert_eq!(a.get("id").and_then(Json::as_str), Some("r7"));
        assert_eq!(a.get("n").and_then(Json::as_i64), Some(2));
        assert!(parse_line("x {bad", &Json::Null).unwrap().is_err());
    }

    #[test]
    fn script_denylist_blocks_escalation() {
        let empty = Json::object();
        assert!(script_allows("model.current", &empty).is_ok());
        assert!(script_allows("results.list", &empty).is_ok());
        assert!(script_allows("pipeline.run", &empty).is_err());
        assert!(script_allows("pipeline.run_json", &empty).is_err());
        assert!(script_allows("assistant.open", &empty).is_err());
        assert!(script_allows("settings.set", &empty).is_err());
        assert!(script_allows("tokens.create", &empty).is_err());
        assert!(script_allows("view.plugins.run", &empty).is_err());
        assert!(script_allows("view.script_console.run", &empty).is_err());
        assert!(script_allows("snapshot.view", &obj! { "save_to" => "/tmp/out.png" }).is_err());
        assert!(script_allows("model.open", &obj! { "path" => "hf://org/repo" }).is_err());
    }
}
