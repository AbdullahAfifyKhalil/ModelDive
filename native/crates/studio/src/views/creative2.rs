//! Creative features, round two (ROADMAP F): Time machine over a fine-tuning run (F37, watching
//! the run folder as F48 asks), Franken-models (F36) and the Sound of a model (F33).
//! The work is in `analysis::{timeline, sonify}` and `engine::weights::franken`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use modeldive_analysis::{sonify, timeline as tl};
use modeldive_core::{obj, Json, Source};
use modeldive_engine::weights::franken;
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{stat, ActionSpec, Section, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::Ctx;

fn pct(v: f64) -> String {
    if v.is_finite() { format!("{:.2}%", v * 100.0) } else { "∞".into() }
}

// ---------------------------------------------------------------------------------------------
// Time machine

enum TmEvent {
    Point(tl::Point),
    Failed(String),
}

pub struct TimeMachine {
    folder: String,
    looked: String,
    list: Vec<tl::Checkpoint>,
    points: Vec<tl::Point>,
    losses: Vec<(u64, Option<f64>, Option<f64>)>,
    stream: Option<Stream<TmEvent>>,
    watch: bool,
    polled: std::time::Instant,
    pick: f32,
    error: Option<String>,
}

impl Default for TimeMachine {
    fn default() -> Self {
        TimeMachine { folder: String::new(), looked: String::new(), list: Vec::new(), points: Vec::new(), losses: Vec::new(), stream: None, watch: true, polled: std::time::Instant::now(), pick: 0.0, error: None }
    }
}

impl TimeMachine {
    /// Find the run's checkpoints and measure those not measured yet.
    fn look(&mut self, folder: &str) -> bool {
        if self.stream.is_some() {
            return false;
        }
        let dir = tl::run_folder(Path::new(folder.trim()));
        let list = tl::checkpoints(&dir);
        let dir_s = dir.display().to_string();
        let same_run = dir_s == self.looked && self.points.len() <= list.len() && self.points.iter().zip(&list).all(|(p, c)| p.checkpoint == *c);
        if !same_run {
            self.points.clear();
            self.pick = 0.0;
        }
        self.looked = dir_s;
        self.folder = self.looked.clone();
        self.losses = tl::losses(&dir, &list);
        self.list = list.clone();
        self.error = if list.len() < 2 { Some(tr("No checkpoints here: a run folder holds checkpoint-N folders (or numbered weight files) of the same model.")) } else { None };
        let done = self.points.len();
        if list.len() < 2 || done >= list.len() {
            return false;
        }
        self.stream = Some(
            Stream::spawn(move |send, p| {
                let progress = modeldive_analysis::Progress::new();
                let r = tl::run(&list, done, &progress, &mut |pt| {
                    p.set(0.0, pt.checkpoint.label.clone());
                    send(TmEvent::Point(pt)) && !p.cancelled()
                });
                if let Err(e) = r {
                    send(TmEvent::Failed(e.to_string()));
                }
            })
            .named(&tr("Time machine")),
        );
        true
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        let follow = self.points.is_empty() || self.pick as usize + 1 >= self.points.len();
        for e in s.items.drain(..) {
            match e {
                TmEvent::Point(p) => self.points.push(p),
                TmEvent::Failed(e) => self.error = Some(e),
            }
        }
        if follow && !self.points.is_empty() {
            self.pick = (self.points.len() - 1) as f32;
        }
        if !open {
            self.stream = None;
        }
    }

    fn picked(&self) -> Option<&tl::Point> {
        self.points.get((self.pick.round() as usize).min(self.points.len().saturating_sub(1)))
    }

    fn summary(&self) -> String {
        let mut s = format!("Time machine over {} ({} checkpoints, {} measured{}).", self.looked, self.list.len(), self.points.len(), if self.watch { ", watching for new ones" } else { "" });
        for p in &self.points {
            s += &format!(" {} (step {}): drift {} from the first, {} from the previous.", p.checkpoint.label, p.checkpoint.step, pct(p.drift), pct(p.step));
        }
        if let Some((st, l, e)) = self.losses.last() {
            s += &format!(" Last logged loss at step {st}: {}{}.", l.map_or("-".into(), |v| format!("{v:.4}")), e.map_or(String::new(), |v| format!(", eval {v:.4}")));
        }
        s
    }
}

impl View for TimeMachine {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Time machine")
    }
    fn group(&self) -> &'static str {
        mark("Train")
    }
    fn section(&self) -> Section {
        Section::Train
    }
    fn hint(&self) -> &'static str {
        mark("Scrub through a fine-tuning run's checkpoints: which layers moved, when, and how far")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        let watch = self.watch;
        *self = TimeMachine { watch, ..Default::default() };
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let losses: Vec<Json> = self.losses.iter().map(|(s, l, e)| obj! { "step" => *s as i64, "loss" => *l, "eval_loss" => *e }).collect();
        obj! { "run" => self.looked.clone(), "watching" => self.watch, "checkpoints" => self.list.len(), "points" => Json::Array(self.points.iter().map(|p| p.to_json(8)).collect()), "losses" => losses, "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("look", mark("Look at a training run"), "Find the checkpoints of a fine-tuning run (checkpoint-N folders or numbered weight files, plus the final weights) and measure, for every checkpoint, how far each tensor moved from the first checkpoint (drift) and from the previous one (step), as relative L2 norms over whole tensors; also reads the loss curve from trainer_state.json. Points arrive one checkpoint at a time.")
                .path("path", "The run folder, or one checkpoint of it (defaults to the open model's run).")
                .long(),
            A::new("watch", mark("Watch the run for new checkpoints"), "While on, new checkpoints written into the run folder are measured as they appear (checked every 3 seconds).").bool("on", "Watch (true) or stop watching (false).").req(),
            A::new("pick", mark("Show one checkpoint"), "Move the timeline to a checkpoint and return its most-changed tensors and per-layer drift.").num("index", "Checkpoint index, 0 = the first.").req().read_only(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "look" => {
                let p = args.get("path").and_then(Json::as_str).map(String::from).or_else(|| ctx.model.as_ref().map(|m| m.path.display().to_string())).unwrap_or_default();
                let started = self.look(&p);
                Some(if started { format!("measuring {} checkpoints of {}", self.list.len(), self.looked) } else { self.error.clone().unwrap_or_else(|| self.summary()) })
            }
            "watch" => {
                self.watch = args.get("on").and_then(Json::as_bool).unwrap_or(true);
                Some(if self.watch { "watching for new checkpoints".into() } else { "stopped watching".into() })
            }
            "pick" => {
                let i = args.get("index").and_then(Json::as_f64).unwrap_or(0.0).max(0.0);
                self.pick = (i as f32).min(self.points.len().saturating_sub(1) as f32);
                Some(self.picked().map_or("nothing measured yet".into(), |p| p.to_json(10).to_compact()))
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if self.looked.is_empty() && self.stream.is_none() {
            let start = std::env::var("MODELDIVE_TM_DIR").ok().or_else(|| ctx.model.as_ref().map(|m| m.path.display().to_string()));
            if let Some(s) = start {
                self.look(&s);
            }
        }
        if self.watch && self.stream.is_none() && !self.looked.is_empty() && self.polled.elapsed().as_secs_f32() > 3.0 {
            self.polled = std::time::Instant::now();
            let f = self.looked.clone();
            self.look(&f);
        }
        self.pump();
        let t = ui.theme.clone();
        let running = self.stream.is_some();
        ui.state.animating |= running || self.watch;
        let r = super::header(ui, r, &tr("Time machine"), &tr("A fine-tuning run, checkpoint by checkpoint: how far every tensor has moved from the first checkpoint (drift) and since the previous one (step), next to the loss the trainer logged. New checkpoints appear as the run writes them."));
        let mut y = r.y;
        let fw = (r.w - 330.0).clamp(160.0, 560.0);
        ui.text_field(id("tm-folder"), ui.at(r, 0.0, fw, y, 30.0), &mut self.folder, &tr("Run folder (with checkpoint-N folders)…"));
        if ui.button_enabled(ui.at(r, fw + 10.0, 110.0, y, 30.0), &tr("Look"), ButtonKind::Primary, !running && !self.folder.trim().is_empty()) {
            let f = self.folder.clone();
            self.look(&f);
        }
        let mut w = self.watch;
        if ui.checkbox(ui.at(r, fw + 130.0, 190.0, y + 5.0, 20.0), &tr("Watch for new checkpoints"), &mut w) {
            self.watch = w;
        }
        y += 42.0;
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(4, 10.0);
        let last = self.points.last();
        let biggest = self.points.iter().skip(1).max_by(|a, b| a.step.total_cmp(&b.step));
        stat(ui, tiles[0], &tr("Checkpoints"), &format!("{} / {}", self.points.len(), self.list.len()));
        stat(ui, tiles[1], &tr("Drift from the first"), &last.map_or("…".into(), |p| pct(p.drift)));
        stat(ui, tiles[2], &tr("Biggest step"), &biggest.map_or("…".into(), |p| format!("{} · {}", pct(p.step), p.checkpoint.label)));
        stat(ui, tiles[3], &tr("Last logged loss"), &self.losses.iter().rev().find_map(|l| l.1).map_or("—".into(), |v| format!("{v:.4}")));
        y += 76.0;
        if let Some(e) = &self.error {
            ui.paragraph(ui.at(r, 0.0, r.w.min(860.0), y, 18.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, t.warning);
            y += 26.0;
        }
        if running {
            let (_, what) = self.stream.as_ref().map(|s| s.progress.get()).unwrap_or_default();
            ui.progress(ui.at(r, 0.0, 200.0, y + 6.0, 6.0), self.points.len() as f32 / self.list.len().max(1) as f32);
            ui.label(ui.at(r, 210.0, r.w - 210.0, y, 18.0), &trf("Measuring {}", &[&what]), 11.5, Font::Regular, t.muted);
            y += 24.0;
        }
        if self.points.is_empty() {
            return;
        }
        // Drift and step per checkpoint, and the logged loss.
        let half = (r.w - 12.0) / 2.0;
        let hc = 190.0;
        let drift: Vec<f32> = self.points.iter().map(|p| (p.drift * 100.0) as f32).collect();
        let step: Vec<f32> = self.points.iter().map(|p| (p.step * 100.0) as f32).collect();
        let labels: Vec<String> = self.points.iter().map(|p| p.checkpoint.step.to_string()).collect();
        let a = ui.panel(ui.at(r, 0.0, half, y, hc), &tr("Weights moved, % of their norm"));
        charts::line_chart(ui, a, &[Series { name: &tr("drift"), values: &drift, color: t.series_strong }, Series { name: &tr("step"), values: &step, color: t.palette[2] }], &|i| labels.get(i).cloned().unwrap_or_default());
        let b = ui.panel(ui.at(r, half + 12.0, half, y, hc), &tr("Loss the trainer logged"));
        let loss: Vec<f32> = self.losses.iter().filter_map(|l| l.1).map(|v| v as f32).collect();
        let lsteps: Vec<String> = self.losses.iter().filter(|l| l.1.is_some()).map(|l| l.0.to_string()).collect();
        if loss.is_empty() {
            ui.label(b, &tr("No trainer_state.json with a loss history in this run."), 12.0, Font::Regular, t.muted);
        } else {
            charts::line_chart(ui, b, &[Series { name: &tr("loss"), values: &loss, color: t.palette[3] }], &|i| lsteps.get(i).cloned().unwrap_or_default());
        }
        y += hc + 12.0;
        // The timeline: scrub to a checkpoint.
        let n = self.points.len();
        if n > 1 {
            let mut k = self.pick;
            ui.slider(id("tm-pick"), ui.at(r, 0.0, r.w - 180.0, y, 26.0), &mut k, 0.0, (n - 1) as f32);
            self.pick = k.round();
        }
        let Some(p) = self.picked().cloned() else { return };
        ui.label(ui.at(r, r.w - 170.0, 170.0, y + 4.0, 18.0), &trf("{} · step {}", &[&p.checkpoint.label, &p.checkpoint.step]), 12.5, Font::Bold, t.ink);
        y += 36.0;
        // Layers × checkpoints heatmap of drift, and the picked checkpoint's most-moved tensors.
        let layers: Vec<usize> = self.points.iter().flat_map(|p| p.layers().into_iter().map(|l| l.0)).fold(Vec::new(), |mut v, l| {
            if !v.contains(&l) {
                v.push(l);
            }
            v
        });
        let rest = (r.bottom() - y).max(120.0);
        let hm = ui.panel(ui.at(r, 0.0, half, y, rest), &tr("Drift by layer (rows) and checkpoint (columns)"));
        if !layers.is_empty() {
            let mut vals = vec![0.0f32; layers.len() * n];
            for (c, pt) in self.points.iter().enumerate() {
                for (l, d) in pt.layers() {
                    if let Some(row) = layers.iter().position(|&x| x == l) {
                        vals[row * n + c] = d as f32;
                    }
                }
            }
            let pts = &self.points;
            charts::heatmap(ui, hm, &vals, layers.len(), n, false, &|row, col, v| format!("layer {} · {} · {}", layers[row], pts[col].checkpoint.label, pct(v as f64)));
        }
        let list = ui.panel(ui.at(r, half + 12.0, half, y, rest), &trf("Most moved at {}", &[&p.checkpoint.label]));
        let mut top: Vec<&(String, Option<usize>, f64, f64)> = p.tensors.iter().collect();
        top.sort_by(|a, b| b.2.total_cmp(&a.2));
        let max = top.first().map_or(1.0, |x| x.2.max(1e-12));
        let mut yy = list.y;
        for (name, _, d, s) in top.iter().take(((list.h / 24.0) as usize).max(1)) {
            let bw = (list.w * 0.3) as f64;
            ui.canvas.fill_rect(Rect::new(list.x, yy + 5.0, (bw * (d / max)).max(1.0) as f32, 10.0), t.series);
            ui.label(Rect::new(list.x + list.w * 0.32, yy, list.w * 0.48, 18.0), name, 11.5, Font::Regular, t.ink);
            ui.label(Rect::new(list.x + list.w * 0.80, yy, list.w * 0.20, 18.0), &format!("{} · {}", pct(*d), pct(*s)), 11.5, Font::Medium, t.ink2);
            yy += 24.0;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Franken-models

struct SliceRow {
    path: String,
    start: f32,
    end: f32,
    layers: usize,
    counted: String,
}

impl SliceRow {
    fn new(path: &str) -> SliceRow {
        let mut s = SliceRow { path: path.to_string(), start: 0.0, end: 0.0, layers: 0, counted: String::new() };
        s.count();
        s.end = s.layers as f32;
        s
    }
    /// The model's layer count, reread when its path changes.
    fn count(&mut self) {
        if self.counted == self.path {
            return;
        }
        self.counted = self.path.clone();
        self.layers = modeldive_engine::gguf::open(Path::new(self.path.trim())).map(|s| franken::layer_count(&*s)).unwrap_or(0);
        self.end = self.end.min(self.layers as f32);
    }
    fn slice(&self) -> franken::Slice {
        franken::Slice { model: PathBuf::from(self.path.trim()), start: self.start.round() as usize, end: self.end.round() as usize }
    }
}

enum FrEvent {
    Wrote(Option<usize>),
    Done(Json),
    Failed(String),
}

#[derive(Default)]
pub struct Franken {
    rows: Vec<SliceRow>,
    out: String,
    stream: Option<Stream<FrEvent>>,
    written: Vec<usize>,
    result: Option<Json>,
    error: Option<String>,
}

impl Franken {
    fn slices(&self) -> Vec<franken::Slice> {
        self.rows.iter().map(SliceRow::slice).filter(|s| s.end > s.start).collect()
    }
    fn layers(&self) -> usize {
        self.slices().iter().map(|s| s.end - s.start).sum()
    }
    fn build(&mut self) -> bool {
        if self.stream.is_some() {
            return false;
        }
        let slices = self.slices();
        if slices.is_empty() || self.out.trim().is_empty() {
            self.error = Some(tr("Give at least one slice of layers and where to write the model."));
            return false;
        }
        let out = PathBuf::from(self.out.trim());
        self.written.clear();
        self.result = None;
        self.error = None;
        self.stream = Some(
            Stream::spawn(move |send, p| {
                let r = franken::run(&slices, &out, &|f, what| p.set(f as f32, what.to_string()), &mut |pick| {
                    send(FrEvent::Wrote(pick.layer));
                });
                send(match r {
                    Ok(j) => FrEvent::Done(j),
                    Err(e) => FrEvent::Failed(e.to_string()),
                });
            })
            .named(&tr("Franken-model")),
        );
        true
    }
    fn pump(&mut self, ctx: &mut Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for e in s.items.drain(..) {
            match e {
                FrEvent::Wrote(Some(l)) => {
                    if !self.written.contains(&l) {
                        self.written.push(l)
                    }
                }
                FrEvent::Wrote(None) => {}
                FrEvent::Done(j) => {
                    ctx.notify(modeldive_ui::NoticeKind::Success, trf("Franken-model written: {}", &[&j.get("file").and_then(Json::as_str).unwrap_or_default()]));
                    self.result = Some(j);
                }
                FrEvent::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }
    fn ensure(&mut self, ctx: &Ctx) {
        if !self.rows.is_empty() {
            return;
        }
        if let Ok(spec) = std::env::var("MODELDIVE_FRANKEN") {
            for s in spec.split(',').filter_map(|s| franken::parse_slice(s.trim()).ok()) {
                let mut row = SliceRow::new(&s.model.display().to_string());
                row.start = s.start as f32;
                row.end = s.end.min(row.layers) as f32;
                self.rows.push(row);
            }
        }
        if self.rows.is_empty() {
            if let Some(m) = &ctx.model {
                self.rows.push(SliceRow::new(&m.path.display().to_string()));
            }
        }
        if self.out.is_empty() {
            self.out = std::env::var("MODELDIVE_FRANKEN_OUT").ok().or_else(|| ctx.model.as_ref().map(|m| {
                let dir = if m.path.is_dir() { m.path.clone() } else { m.path.parent().map(Path::to_path_buf).unwrap_or_default() };
                format!("{}-franken", dir.display())
            })).unwrap_or_default();
        }
    }
}

impl View for Franken {
    fn name(&self) -> &'static str {
        mark("Franken-model")
    }
    fn group(&self) -> &'static str {
        mark("Build")
    }
    fn section(&self) -> Section {
        Section::Build
    }
    fn hint(&self) -> &'static str {
        mark("Stack slices of layers from models of the same width into a new, deeper or shallower model")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let recipe: Vec<String> = self.slices().iter().map(|s| format!("{}:{}-{}", s.model.display(), s.start, s.end)).collect();
        format!("Franken-model: {} layers from slices [{}] to {}. {}", self.layers(), recipe.join(", "), self.out, self.result.as_ref().map_or(String::new(), |j| format!("Written: {}", j.to_compact())))
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let slices: Vec<Json> = self.slices().iter().map(|s| obj! { "model" => s.model.display().to_string(), "start" => s.start as i64, "end" => s.end as i64 }).collect();
        obj! { "slices" => slices, "layers" => self.layers() as i64, "output" => self.out.clone(), "building" => self.stream.is_some(), "result" => self.result.clone(), "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("build", mark("Build a franken-model"), "Stack slices of layers from one or more models of the same width into a new safetensors model (mergekit's passthrough): layers are renumbered in order, embeddings / final norm / output head come from the first slice's model, config.json's layer count is updated. Ranges are half-open, like mergekit's layer_range.")
                .str("slices", "Comma-separated PATH:START-END slices, e.g. /m/a:0-16,/m/b:8-24.").req()
                .path("output", "Folder (or .safetensors path) to write.").req()
                .long(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        if action != "build" {
            return None;
        }
        let spec = args.get("slices").and_then(Json::as_str).unwrap_or_default();
        let mut rows = Vec::new();
        for s in spec.split(',').filter(|s| !s.trim().is_empty()) {
            match franken::parse_slice(s.trim()) {
                Ok(sl) => {
                    let mut row = SliceRow::new(&sl.model.display().to_string());
                    if row.layers < sl.end {
                        return Some(format!("{} has {} layers; the slice asks for {}-{}", sl.model.display(), row.layers, sl.start, sl.end));
                    }
                    row.start = sl.start as f32;
                    row.end = sl.end as f32;
                    rows.push(row);
                }
                Err(e) => return Some(e.to_string()),
            }
        }
        self.rows = rows;
        self.out = args.get("output").and_then(Json::as_str).unwrap_or_default().to_string();
        let _ = ctx;
        Some(if self.build() { format!("building {} layers into {}", self.layers(), self.out) } else { self.error.clone().unwrap_or_else(|| "a build is already running".into()) })
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.ensure(ctx);
        if std::env::var("MODELDIVE_AUTOSTART").is_ok() && self.result.is_none() && self.stream.is_none() && self.error.is_none() && self.written.is_empty() {
            self.build();
        }
        self.pump(ctx);
        let t = ui.theme.clone();
        let running = self.stream.is_some();
        ui.state.animating |= running;
        let r = super::header(ui, r, &tr("Franken-model"), &tr("Stack slices of layers — from this model or others of the same width — into a new model, as mergekit's passthrough does. Repeating middle layers makes a deeper model; dropping some makes a smaller one. The result is untrained: test it before trusting it."));
        let tower_w = 220.0_f32.min(r.w * 0.3);
        let left = ui.at(r, 0.0, r.w - tower_w - 16.0, r.y, r.h);
        let tower = ui.at(r, r.w - tower_w, tower_w, r.y, r.h);
        let mut y = left.y;
        let mut remove = None;
        for (i, row) in self.rows.iter_mut().enumerate() {
            let c = t.palette[i % 8];
            let card = ui.at(left, 0.0, left.w, y, 78.0);
            ui.card(card);
            let inner = card.inset(10.0);
            ui.canvas.fill_round_rect(Rect::new(inner.x, inner.y + 6.0, 10.0, 10.0), 2.0, c);
            ui.text_field(id(&format!("fr-path{i}")), ui.at(inner, 18.0, inner.w - 110.0, inner.y, 26.0), &mut row.path, &tr("Model path…"));
            if ui.button_enabled(ui.at(inner, inner.w - 84.0, 84.0, inner.y, 26.0), &tr("Remove"), ButtonKind::Normal, !running) {
                remove = Some(i);
            }
            row.count();
            let n = row.layers.max(1) as f32;
            let sw = (inner.w - 260.0).max(80.0) / 2.0;
            ui.label(ui.at(inner, 0.0, 60.0, inner.y + 36.0, 18.0), &tr("from"), 12.0, Font::Regular, t.ink2);
            ui.slider(id(&format!("fr-s{i}")), ui.at(inner, 50.0, sw, inner.y + 32.0, 26.0), &mut row.start, 0.0, n);
            ui.label(ui.at(inner, 60.0 + sw, 40.0, inner.y + 36.0, 18.0), &tr("to"), 12.0, Font::Regular, t.ink2);
            ui.slider(id(&format!("fr-e{i}")), ui.at(inner, 90.0 + sw, sw, inner.y + 32.0, 26.0), &mut row.end, 0.0, n);
            row.start = row.start.round().min(n - 1.0).max(0.0);
            row.end = row.end.round().max(row.start + 1.0).min(n);
            ui.label(ui.at(inner, inner.w - 150.0, 150.0, inner.y + 36.0, 18.0), &trf("layers {}–{} of {}", &[&(row.start as usize), &(row.end as usize), &row.layers]), 12.0, Font::Medium, t.ink);
            y += 88.0;
        }
        if let Some(i) = remove {
            self.rows.remove(i);
        }
        if ui.button_enabled(ui.at(left, 0.0, 140.0, y, 30.0), &tr("Add a slice"), ButtonKind::Normal, !running) {
            let p = self.rows.last().map(|r| r.path.clone()).or_else(|| ctx.model.as_ref().map(|m| m.path.display().to_string())).unwrap_or_default();
            self.rows.push(SliceRow::new(&p));
        }
        y += 44.0;
        let ow = (left.w - 150.0).max(120.0);
        ui.text_field(id("fr-out"), ui.at(left, 0.0, ow, y, 30.0), &mut self.out, &tr("Where to write the new model…"));
        if ui.button_enabled(ui.at(left, ow + 10.0, 140.0, y, 30.0), &tr("Build"), ButtonKind::Primary, !running && self.layers() > 0) {
            self.build();
        }
        y += 44.0;
        if running {
            let (f, what) = self.stream.as_ref().map(|s| s.progress.get()).unwrap_or_default();
            ui.progress(ui.at(left, 0.0, 200.0, y + 6.0, 6.0), f);
            ui.label(ui.at(left, 210.0, left.w - 210.0, y, 18.0), &what, 11.5, Font::Regular, t.muted);
            y += 26.0;
        }
        if let Some(e) = &self.error {
            ui.paragraph(ui.at(left, 0.0, left.w, y, 18.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, t.critical);
            y += 26.0;
        }
        if let Some(j) = &self.result {
            let msg = trf("Written: {} layers, {} tensors, {} — {}", &[&j.get("layers").and_then(Json::as_i64).unwrap_or(0), &j.get("tensors").and_then(Json::as_i64).unwrap_or(0), &util::bytes(j.get("bytes").and_then(Json::as_f64).unwrap_or(0.0)), &j.get("file").and_then(Json::as_str).unwrap_or_default()]);
            ui.paragraph(ui.at(left, 0.0, left.w, y, 18.0), &msg, 12.5, Font::Medium, t.good);
        }
        // The tower: the new model's layers bottom to top, coloured by slice; filled as written.
        let panel = ui.panel(tower, &trf("New model · {} layers", &[&self.layers()]));
        let slices = self.slices();
        let total = self.layers().max(1);
        let h = ((panel.h - 8.0) / total as f32).clamp(1.0, 22.0);
        let mut k = 0;
        for (si, s) in slices.iter().enumerate() {
            for l in s.start..s.end {
                let yy = panel.y + panel.h - (k + 1) as f32 * h;
                if yy < panel.y {
                    break;
                }
                let c = t.palette[si % 8];
                let done = self.result.is_some() || self.written.contains(&k);
                let fill = if done || !running { c } else { t.track.mix(c, 0.35) };
                ui.canvas.fill_round_rect(Rect::new(panel.x, yy + 1.0, panel.w, (h - 2.0).max(1.0)), 3.0, fill);
                if h >= 14.0 {
                    ui.label(Rect::new(panel.x + 6.0, yy + (h - 14.0) / 2.0, panel.w - 12.0, 14.0), &format!("{k} ← {} #{l}", modeldive_core::source::display_name(&s.model)), 10.5, Font::Medium, t.on_accent);
                }
                k += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sound of a model

enum SoundEvent {
    Scored(usize, usize),
    Done(Arc<sonify::Piece>),
    Failed(String),
}

#[derive(Default)]
pub struct Sound {
    stream: Option<Stream<SoundEvent>>,
    piece: Option<Arc<sonify::Piece>>,
    scored: (usize, usize),
    player: Option<std::process::Child>,
    playing: Option<std::time::Instant>,
    save: String,
    saved: Option<String>,
    error: Option<String>,
}

impl Sound {
    fn make(&mut self, ctx: &Ctx) -> bool {
        let Some(m) = &ctx.model else { return false };
        if self.stream.is_some() {
            return false;
        }
        let src: Arc<dyn Source> = m.source.clone();
        self.piece = None;
        self.error = None;
        self.stream = Some(
            Stream::spawn(move |send, _p| {
                let progress = modeldive_analysis::Progress::new();
                let r = sonify::piece(&*src, &progress, &mut |i, n| {
                    if i % 4 == 0 || i == n {
                        send(SoundEvent::Scored(i, n));
                    }
                });
                send(match r {
                    Ok(p) => SoundEvent::Done(Arc::new(p)),
                    Err(e) => SoundEvent::Failed(e.to_string()),
                });
            })
            .named(&tr("Sound of the model")),
        );
        true
    }
    fn pump(&mut self) {
        if let Some(s) = self.stream.as_mut() {
            let open = s.pump();
            for e in s.items.drain(..) {
                match e {
                    SoundEvent::Scored(i, n) => self.scored = (i, n),
                    SoundEvent::Done(p) => self.piece = Some(p),
                    SoundEvent::Failed(e) => self.error = Some(e),
                }
            }
            if !open {
                self.stream = None;
            }
        }
        if let (Some(at), Some(p)) = (self.playing, &self.piece) {
            if at.elapsed().as_secs_f64() > p.seconds() + 0.2 {
                self.stop();
            }
        }
    }
    fn stop(&mut self) {
        if let Some(mut c) = self.player.take() {
            let _ = c.kill();
        }
        self.playing = None;
    }
    fn play(&mut self) -> bool {
        if self.playing.is_some() {
            self.stop();
            return false;
        }
        let Some(p) = &self.piece else { return false };
        let path = crate::settings::dir().join("model-sound.wav");
        let _ = std::fs::create_dir_all(crate::settings::dir());
        if std::fs::write(&path, sonify::wav(&p.samples)).is_err() {
            return false;
        }
        self.player = crate::voice::player(&path).and_then(|mut c| c.spawn().ok());
        self.playing = Some(std::time::Instant::now());
        true
    }
    fn write(&mut self, path: &str) -> Result<(), String> {
        let p = self.piece.as_ref().ok_or("make the sound first")?;
        std::fs::write(path, sonify::wav(&p.samples)).map_err(|e| e.to_string())?;
        self.saved = Some(path.to_string());
        Ok(())
    }
}

impl View for Sound {
    fn name(&self) -> &'static str {
        mark("Sound of the model")
    }
    fn group(&self) -> &'static str {
        mark("Look inside")
    }
    fn hint(&self) -> &'static str {
        mark("Hear the weights: every tensor a note — spread sets the pitch, heavy tails the brightness, size the loudness")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn reset(&mut self) {
        self.stop();
        *self = Sound::default();
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn context(&self, _ctx: &Ctx) -> String {
        match &self.piece {
            Some(p) => format!("Sound of the model: {} notes (one per tensor), {:.1} s at {} Hz{}.", p.notes.len(), p.seconds(), sonify::RATE, if self.playing.is_some() { ", playing" } else { "" }),
            None => "Sound of the model: not made yet.".into(),
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        obj! { "piece" => self.piece.as_ref().map(|p| p.to_json(32)), "playing" => self.playing.is_some(), "saved" => self.saved.clone(), "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use super::ActionSpec as A;
        vec![
            A::new("make", mark("Make the model's sound"), "Turn the open model's weights into sound: one note per tensor in file order; pitch from the tensor's spread (ranked, A-minor pentatonic over three octaves from 220 Hz), brightness from heavy tails (kurtosis), loudness from size. Deterministic; reads 256 values per tensor.").long(),
            A::new("play", mark("Play or stop the sound"), "Play the model's sound through the speakers, or stop it if playing."),
            A::new("save", mark("Save the sound as WAV"), "Write the sound as a 16-bit mono WAV file at 22,050 Hz.").path("path", "Where to write the .wav file.").req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "make" => Some(if self.make(ctx) { "making the sound".into() } else { "no model is open, or work is running".into() }),
            "play" => Some(if self.piece.is_none() { "make the sound first".into() } else if self.play() { "playing".into() } else { "stopped".into() }),
            "save" => {
                let p = args.get("path").and_then(Json::as_str).unwrap_or_default().to_string();
                Some(match self.write(&p) {
                    Ok(()) => format!("saved {p}"),
                    Err(e) => e,
                })
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let r = super::header(ui, r, &tr("Sound of the model"), &tr("Every tensor becomes one note, in the order the file stores them. Wide tensors sound high, tensors with heavy tails sound brassy, big tensors sound loud. Two copies of one model sound the same; a fine-tune keeps the tune."));
        if ctx.model.is_none() {
            super::empty(ui, r, &tr("No model open"), &tr("Open a model to hear it."));
            return;
        }
        if self.piece.is_none() && self.stream.is_none() && self.error.is_none() {
            self.make(ctx);
        }
        self.pump();
        let t = ui.theme.clone();
        let running = self.stream.is_some();
        ui.state.animating |= running || self.playing.is_some();
        let mut y = r.y;
        let label = if self.playing.is_some() { tr("Stop") } else { tr("Play") };
        if ui.button_enabled(ui.at(r, 0.0, 110.0, y, 30.0), &label, ButtonKind::Primary, self.piece.is_some()) {
            self.play();
        }
        let fw = (r.w - 260.0).clamp(140.0, 460.0);
        ui.text_field(id("snd-save"), ui.at(r, 122.0, fw, y, 30.0), &mut self.save, &tr("Save as… (path ending in .wav)"));
        if ui.button_enabled(ui.at(r, 132.0 + fw, 110.0, y, 30.0), &tr("Save WAV"), ButtonKind::Normal, self.piece.is_some() && !self.save.trim().is_empty()) {
            let p = self.save.trim().to_string();
            if let Err(e) = self.write(&p) {
                self.error = Some(e);
            }
        }
        y += 42.0;
        let tiles = Rect::new(r.x, y, r.w, 64.0).columns(4, 10.0);
        let p = self.piece.clone();
        stat(ui, tiles[0], &tr("Notes"), &p.as_ref().map_or(format!("{} / {}", self.scored.0, self.scored.1), |p| p.notes.len().to_string()));
        stat(ui, tiles[1], &tr("Length"), &p.as_ref().map_or("…".into(), |p| format!("{:.1} s", p.seconds())));
        stat(ui, tiles[2], &tr("Lowest note"), &p.as_ref().and_then(|p| p.notes.iter().map(|n| n.hz).reduce(f64::min)).map_or("…".into(), |v| format!("{v:.0} Hz")));
        stat(ui, tiles[3], &tr("Highest note"), &p.as_ref().and_then(|p| p.notes.iter().map(|n| n.hz).reduce(f64::max)).map_or("…".into(), |v| format!("{v:.0} Hz")));
        y += 76.0;
        if let Some(e) = &self.error {
            ui.label(ui.at(r, 0.0, r.w, y, 18.0), &trf("⚠ {}", &[e]), 12.5, Font::Medium, t.critical);
            y += 24.0;
        }
        if let Some(s) = &self.saved {
            ui.label(ui.at(r, 0.0, r.w, y, 18.0), &trf("Saved {}", &[s]), 12.0, Font::Regular, t.good);
            y += 22.0;
        }
        if running {
            ui.progress(ui.at(r, 0.0, 200.0, y + 6.0, 6.0), self.scored.0 as f32 / self.scored.1.max(1) as f32);
            ui.label(ui.at(r, 210.0, r.w - 210.0, y, 18.0), &trf("Listening to tensor {} of {}", &[&self.scored.0, &self.scored.1]), 11.5, Font::Regular, t.muted);
            y += 24.0;
        }
        let Some(p) = p else { return };
        // The score: a piano roll, time left to right, pitch bottom to top; a playhead while playing.
        let roll = ui.panel(Rect::new(r.x, y, r.w, (r.bottom() - y - 52.0).max(140.0)), &tr("The score, tensor by tensor"));
        let end = p.notes.last().map_or(1.0, |n| n.start + n.seconds).max(1e-6);
        let now = self.playing.map(|a| a.elapsed().as_secs_f64());
        let (lo, hi) = (sonify::pitch(0).ln(), sonify::pitch(14).ln());
        let mirror = ui.state.rtl;
        let mut hovered = None;
        for (i, n) in p.notes.iter().enumerate() {
            let x0 = (n.start / end) as f32 * roll.w;
            let w = ((n.seconds / end) as f32 * roll.w).max(1.0);
            let x = if mirror { roll.right() - x0 - w } else { roll.x + x0 };
            let yy = roll.bottom() - ((n.hz.ln() - lo) / (hi - lo)) as f32 * (roll.h - 10.0) - 10.0;
            let on = now.is_some_and(|s| s >= n.start && s < n.start + n.seconds);
            let c = t.series_strong.mix(t.warning, n.bright as f32);
            let c = if on { t.critical } else { t.track.mix(c, 0.4 + 0.6 * n.loud as f32) };
            let cell = Rect::new(x, yy, w, 8.0);
            ui.canvas.fill_rect(cell, c);
            if ui.hover(Rect::new(x, roll.y, w, roll.h)) {
                hovered = Some(i);
            }
        }
        if let Some(s) = now {
            let x0 = (s / end).min(1.0) as f32 * roll.w;
            let x = if mirror { roll.right() - x0 } else { roll.x + x0 };
            ui.canvas.fill_rect(Rect::new(x, roll.y, 2.0, roll.h), t.critical);
        }
        let caption = match hovered {
            Some(i) => {
                let n = &p.notes[i];
                trf("{} · {} Hz · brightness {} · loudness {}", &[&n.tensor, &format!("{:.0}", n.hz), &format!("{:.2}", n.bright), &format!("{:.2}", n.loud)])
            }
            None => tr("Point at a note to see its tensor. Colour: blue for smooth tensors, amber for heavy-tailed ones."),
        };
        ui.paragraph(ui.at(r, 0.0, r.w, roll.bottom() + 12.0, 18.0), &caption, 11.5, Font::Regular, t.muted);
    }
}

impl Drop for Sound {
    fn drop(&mut self) {
        self.stop();
    }
}
