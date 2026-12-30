//! Time machine: a training run, checkpoint by checkpoint. How far the weights moved from any
//! checkpoint chosen as the reference and between neighbours, where most of the movement was,
//! whether the run went straight or turned back, every tensor's own path, and what each
//! checkpoint writes for the same prompt beside its score on the same text. The measuring is in
//! `analysis::timeline`.

use std::path::{Path, PathBuf};

use modeldive_analysis::timeline as tl;
use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::super::creative5::depth_parts::{self as parts, short, Trial};
use super::super::{ActionSpec, Section, View};
use crate::catalog::spec::{array_of, object, t as ty};
use crate::components::stagecraft;
use crate::components::table::{Column, Table, Value};
use crate::components::{act, segmented_strip};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::util;
use crate::Ctx;

const TABS: [&str; 4] = [mark("The run"), mark("Layers"), mark("Tensors"), mark("What it writes")];
const TAB_KEYS: [&str; 4] = ["run", "layers", "tensors", "writing"];
const METERS: [&str; 2] = [mark("From the reference"), mark("Since the one before")];
const METER_KEYS: [&str; 2] = ["drift", "step"];
/// The most checkpoints tried on a text at once: evenly spread, the first and the last included.
const TRIED: usize = 12;
/// Tensor paths drawn together.
const PATHS: usize = 6;

fn pct(v: f64) -> String {
    if !v.is_finite() {
        return "∞".into();
    }
    let p = v * 100.0;
    util::ltr(crate::lang::digits(&if p != 0.0 && p.abs() < 0.01 { format!("{p:.1e}%") } else { format!("{p:.2}%") }))
}

enum Event {
    Point(Box<tl::Point>),
    Failed(String),
}

pub struct TimeMachine {
    folder: String,
    looked: String,
    list: Vec<tl::Checkpoint>,
    points: Vec<tl::Point>,
    /// Place of the reference in the list.
    reference: usize,
    losses: Vec<(u64, Option<f64>, Option<f64>)>,
    stream: Option<Stream<Event>>,
    watch: bool,
    polled: std::time::Instant,
    pick: f32,
    tab: usize,
    meter: usize,
    filter: String,
    /// Tensors whose paths are drawn.
    paths: Vec<String>,
    table: Table,
    error: Option<String>,
    choosing: bool,
    // The same text and prompt for every checkpoint.
    prompt: String,
    text: String,
    trials: Vec<(usize, Result<Trial, String>)>,
    tried: Option<(String, String)>,
    trying: Option<Stream<(usize, Result<Trial, String>)>>,
}

impl Default for TimeMachine {
    fn default() -> Self {
        TimeMachine {
            folder: String::new(),
            looked: String::new(),
            list: Vec::new(),
            points: Vec::new(),
            reference: 0,
            losses: Vec::new(),
            stream: None,
            watch: true,
            polled: std::time::Instant::now(),
            pick: 0.0,
            tab: std::env::var("MODELDIVE_TM_TAB").ok().and_then(|v| TAB_KEYS.iter().position(|k| *k == v)).unwrap_or(0),
            meter: 0,
            filter: String::new(),
            paths: Vec::new(),
            table: Table::default(),
            error: None,
            choosing: false,
            prompt: "The old captain".into(),
            text: parts::PLAIN_TEXT.into(),
            trials: Vec::new(),
            tried: None,
            trying: None,
        }
    }
}

/// `n` places out of `len`, evenly spread with both ends.
fn spread(len: usize, n: usize) -> Vec<usize> {
    if len <= n {
        return (0..len).collect();
    }
    (0..n).map(|i| (i * (len - 1) + (n - 1) / 2) / (n - 1)).collect()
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
            self.reference = 0;
            self.paths.clear();
            self.trials.clear();
            self.tried = None;
            self.trying = None;
        }
        // Typing a new folder is not undone by the look the watching does.
        if self.folder.trim().is_empty() || self.folder.trim() == folder.trim() {
            self.folder = dir_s.clone();
        }
        self.looked = dir_s;
        self.losses = tl::losses(&dir, &list);
        self.error = (list.len() < 2).then(|| tr("No checkpoints here: a run folder holds checkpoint-N folders (or numbered weight files) of the same model."));
        self.list = list.clone();
        let (done, reference) = (self.points.len(), self.reference);
        if list.len() < 2 || done >= list.len() {
            return false;
        }
        self.stream = Some(
            Stream::spawn(move |send, p| {
                let progress = modeldive_analysis::Progress::new();
                let r = tl::run_from(&list, reference, done, &progress, &mut |pt| {
                    p.set(0.0, pt.checkpoint.label.clone());
                    send(Event::Point(Box::new(pt))) && !p.cancelled()
                });
                if let Err(e) = r {
                    send(Event::Failed(e.to_string()));
                }
            })
            .named(&tr("Time machine")),
        );
        true
    }
    /// Measure the drift from another checkpoint.
    fn measure_from(&mut self, k: usize) -> bool {
        if k >= self.list.len() || self.stream.is_some() {
            return false;
        }
        self.reference = k;
        self.points.clear();
        let f = self.looked.clone();
        self.look(&f)
    }
    fn try_all(&mut self) -> bool {
        if self.trying.is_some() || self.list.is_empty() {
            return false;
        }
        self.trials.clear();
        self.tried = Some((self.prompt.clone(), self.text.clone()));
        let list: Vec<(usize, PathBuf)> = spread(self.list.len(), TRIED).into_iter().map(|i| (i, self.list[i].path.clone())).collect();
        let (prompt, text) = (self.prompt.clone(), self.text.clone());
        self.trying = Some(
            Stream::spawn_model(
                move |send, p| {
                    for (n, (i, path)) in list.iter().enumerate() {
                        p.set(n as f32 / list.len() as f32, trf("Trying checkpoint {} of {}", &[&(n + 1), &list.len()]));
                        if !send((*i, parts::try_model(path, &text, &prompt, 40, p))) || p.cancelled() {
                            return;
                        }
                    }
                },
                |e| (0, Err(e)),
            )
            .named(&tr("Time machine")),
        );
        true
    }
    fn pump(&mut self) {
        if let Some(s) = self.stream.as_mut() {
            let open = s.pump();
            let follow = self.points.is_empty() || self.pick as usize + 1 >= self.points.len();
            for e in s.items.drain(..) {
                match e {
                    Event::Point(p) => self.points.push(*p),
                    Event::Failed(e) => self.error = Some(e),
                }
            }
            if follow && !self.points.is_empty() {
                self.pick = (self.points.len() - 1) as f32;
            }
            if !open {
                self.stream = None;
            }
        }
        if let Some(s) = self.trying.as_mut() {
            let open = s.pump();
            self.trials.append(&mut s.items);
            if !open {
                self.trying = None;
            }
        }
    }
    fn at(&self) -> usize {
        (self.pick.round().max(0.0) as usize).min(self.points.len().saturating_sub(1))
    }
    fn picked(&self) -> Option<&tl::Point> {
        self.points.get(self.at())
    }
    fn biggest(&self) -> Option<&tl::Point> {
        self.points.iter().skip(1).max_by(|a, b| a.step.total_cmp(&b.step))
    }
    /// The run in one or two sentences, and whether it is sound.
    fn verdict(&self) -> Option<(String, bool)> {
        if self.points.len() < 2 || self.stream.is_some() {
            return None;
        }
        let way: f64 = self.points.iter().skip(1).map(|p| p.walked).sum();
        if way == 0.0 {
            return Some((tr("The weights are the same in every checkpoint: nothing was trained, or one file was copied."), false));
        }
        if !way.is_finite() {
            return Some((tr("Some weights are not numbers: the run broke down. The first checkpoint with an endless step is where to look."), false));
        }
        if self.points.len() == 2 {
            return Some((trf("Between its two checkpoints the weights moved by {} of their size. Save more checkpoints to see when it happened.", &[&pct(self.points[1].step)]), true));
        }
        let mut sum = 0.0;
        let half = self.points.iter().skip(1).position(|p| {
            sum += p.walked;
            sum >= way / 2.0
        })? + 1;
        let last = self.points.last()?.step / self.biggest()?.step.max(1e-300);
        let mut s = trf("Half of all the movement was done by {}.", &[&self.points[half].checkpoint.label]) + " ";
        s += &if last < 0.25 { trf("The last step is {} of the largest: the run was settling.", &[&parts::pct(last)]) } else { trf("The last step is still {} of the largest: the weights were moving when the run ended.", &[&parts::pct(last)]) };
        if let Some(k) = tl::straight(&self.points, self.reference) {
            s += " ";
            s += &if k > 0.8 { trf("It went almost straight ({} of the way walked is distance gained).", &[&parts::pct(k)]) } else { trf("It wandered: only {} of the way walked is distance gained.", &[&parts::pct(k)]) };
        }
        Some((s, true))
    }
    /// Which of the tried checkpoints reads the text best.
    fn best(&self) -> Option<(usize, f64)> {
        self.trials.iter().filter_map(|(i, t)| Some((*i, t.as_ref().ok()?.bits))).filter(|x| x.1.is_finite()).min_by(|a, b| a.1.total_cmp(&b.1))
    }
    fn summary(&self) -> String {
        let mut s = format!("Time machine over {} ({} checkpoints, {} measured{}).", self.looked, self.list.len(), self.points.len(), if self.watch { ", watching for new ones" } else { "" });
        if let Some(r) = self.list.get(self.reference) {
            s += &format!(" Drift is measured from {}.", r.label);
        }
        for p in &self.points {
            s += &format!(" {} (step {}): drift {}, {} from the previous.", p.checkpoint.label, p.checkpoint.step, pct(p.drift), pct(p.step));
        }
        if let Some((v, _)) = self.verdict() {
            s += &format!(" {v}");
        }
        if let Some((st, l, e)) = self.losses.last() {
            s += &format!(" Last logged loss at step {st}: {}{}.", l.map_or("-".into(), |v| format!("{v:.4}")), e.map_or(String::new(), |v| format!(", eval {v:.4}")));
        }
        for (i, t) in &self.trials {
            if let (Some(c), Ok(t)) = (self.list.get(*i), t) {
                s += &format!(" {} needs {:.3} bits per character and writes {:?}.", c.label, t.bits, short(&t.writes, 120));
            }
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
        self.stream.is_some() || self.trying.is_some()
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.folder = path.into();
        self.look(path);
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let losses: Vec<Json> = self.losses.iter().map(|(s, l, e)| obj! { "step" => *s as i64, "loss" => *l, "eval_loss" => *e }).collect();
        let trials = self.trials.iter().filter_map(|(i, t)| {
            let c = self.list.get(*i)?;
            Some(match t {
                Ok(t) => obj! { "label" => c.label.clone(), "step" => c.step, "bits_per_character" => t.bits, "perplexity" => t.perplexity, "tokens" => t.tokens, "writes" => t.writes.clone() },
                Err(e) => obj! { "label" => c.label.clone(), "step" => c.step, "error" => e.clone() },
            })
        });
        let paths = self.paths.iter().map(|n| obj! { "tensor" => n.clone(), "drift" => Json::Array(self.track(n).iter().map(|v| Json::from(f64::from(*v))).collect()) });
        obj! { "run" => self.looked.clone(), "watching" => self.watch, "checkpoints" => self.list.len(), "reference" => self.list.get(self.reference).map(|c| c.label.clone()), "says" => self.verdict().map(|v| v.0), "straightness" => tl::straight(&self.points, self.reference), "points" => Json::Array(self.points.iter().map(|p| p.to_json(8)).collect()), "chosen" => self.picked().map(|p| p.checkpoint.label.clone()), "tensors" => self.picked().map(|p| p.to_json(usize::MAX)).and_then(|j| j.get("most_changed").cloned()), "paths" => Json::Array(paths.collect()), "losses" => losses, "tried" => Json::Array(trials.collect()), "best_on_text" => self.best().map(|b| self.list[b.0].label.clone()), "error" => self.error.clone() }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use ActionSpec as A;
        let point = object(&[("label", ty("string", "The checkpoint.")), ("step", ty("integer", "Its training step.")), ("drift", ty("number", "Distance from the reference over its size.")), ("step_change", ty("number", "Distance from the checkpoint before over its size.")), ("layers", ty("array", "Drift of each layer's most moved tensor.")), ("most_changed", ty("array", "The most moved tensors."))]);
        let data = object(&[("points", array_of(point, "One per checkpoint.")), ("reference", ty("string", "The checkpoint drift is measured from.")), ("straightness", ty("number", "Distance between the ends over the way walked: 1 is a straight line.")), ("says", ty("string", "The run in words.")), ("tried", ty("array", "Per checkpoint tried: bits per character and perplexity on the text, and what it writes for the prompt."))]);
        vec![
            A::new("look", mark("Look at a training run"), "Find the checkpoints of a fine-tuning run (checkpoint-N folders or numbered weight files, plus the final weights) and measure, for every checkpoint, how far each tensor moved from the reference checkpoint (drift) and from the previous one (step), as relative L2 norms over whole tensors; also reads the loss curve from trainer_state.json. Points arrive one checkpoint at a time.")
                .path("path", "The run folder, or one checkpoint of it (defaults to the open model's run).")
                .long().returns("data", data.clone()),
            A::new("reference", mark("Measure from another checkpoint"), "Measure every checkpoint's drift from this one: from the last, it shows how far each still was from where the run ended.").int("index", "Its place in the list, 0 = the first; -1 = the last.").range(-1.0, 1.0e6).req().long().returns("data", data.clone()),
            A::new("watch", mark("Watch the run for new checkpoints"), "While on, new checkpoints written into the run folder are measured as they appear (checked every 3 seconds).").bool("on", "Watch (true) or stop watching (false).").req(),
            A::new("pick", mark("Show one checkpoint"), "Move the timeline to a checkpoint and return its most-changed tensors and per-layer drift.").num("index", "Checkpoint index, 0 = the first.").req().read_only(),
            A::new("show", mark("Show the run, its layers, its tensors or its writing"), "Choose the tab and the measure.").choice("what", "The tab.", &TAB_KEYS).choice("measure", "drift (from the reference) or step (since the checkpoint before).", &METER_KEYS),
            A::new("path", mark("Draw a tensor's path"), "Add a tensor to the chart of paths, or take it out.").str("tensor", "The tensor's name.").req(),
            A::new("try", mark("Try every checkpoint on the same text"), "Load each checkpoint (at most 12, evenly spread) and measure its bits per character and perplexity on one text and its likeliest continuation of one prompt. Language models only.").str("prompt", "What each continues.").str("text", "The text each is scored on.").long().returns("data", data),
            A::new("open", mark("Open a checkpoint"), "Open a checkpoint of the run as the model.").num("index", "Checkpoint index, 0 = the first.").range(0.0, 1.0e6).req(),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let index = args.get("index").and_then(Json::as_f64);
        match action {
            "look" => {
                let p = s("path").or_else(|| ctx.model.as_ref().map(|m| m.path.display().to_string())).unwrap_or_default();
                self.folder = p.clone();
                let started = self.look(&p);
                Some(if started { format!("measuring {} checkpoints of {}", self.list.len(), self.looked) } else { self.error.clone().unwrap_or_else(|| self.summary()) })
            }
            "reference" => {
                let i = index?;
                let k = if i < 0.0 { self.list.len().saturating_sub(1) } else { i as usize };
                Some(if self.measure_from(k) { format!("measuring from {}", self.list[k].label) } else { format!("there are {} checkpoints, or a measurement is running", self.list.len()) })
            }
            "watch" => {
                self.watch = args.get("on").and_then(Json::as_bool).unwrap_or(true);
                Some(if self.watch { "watching for new checkpoints".into() } else { "stopped watching".into() })
            }
            "pick" => {
                self.pick = (index.unwrap_or(0.0).max(0.0) as f32).min(self.points.len().saturating_sub(1) as f32);
                Some(self.picked().map_or("nothing measured yet".into(), |p| p.to_json(10).to_compact()))
            }
            "show" => {
                self.tab = s("what").and_then(|w| TAB_KEYS.iter().position(|k| *k == w)).unwrap_or(self.tab);
                self.meter = s("measure").and_then(|w| METER_KEYS.iter().position(|k| *k == w)).unwrap_or(self.meter);
                Some(format!("showing {}", TAB_KEYS[self.tab]))
            }
            "path" => {
                let n = s("tensor")?;
                if !self.points.iter().any(|p| p.tensors.iter().any(|t| t.0 == n)) {
                    return Some(format!("no tensor called {n}"));
                }
                self.tab = 2;
                self.toggle(&n);
                Some(format!("drawing {}", self.paths.join(", ")))
            }
            "try" => {
                self.prompt = s("prompt").unwrap_or(std::mem::take(&mut self.prompt));
                self.text = s("text").unwrap_or(std::mem::take(&mut self.text));
                self.tab = 3;
                Some(if self.try_all() { format!("trying {} checkpoints", spread(self.list.len(), TRIED).len()) } else { "look at a run first, or wait for the trial that is running".into() })
            }
            "open" => {
                let c = self.list.get(index? as usize).cloned();
                Some(match c {
                    Some(c) => {
                        ctx.opening = Some(crate::open(c.path));
                        format!("opening {}", c.label)
                    }
                    None => format!("there are {} checkpoints", self.list.len()),
                })
            }
            _ => None,
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if self.looked.is_empty() && self.stream.is_none() {
            let start = std::env::var("MODELDIVE_TM_DIR").ok().or_else(|| ctx.model.as_ref().map(|m| m.path.display().to_string()));
            if let Some(s) = start {
                self.folder = s.clone();
                self.look(&s);
            }
        }
        if self.watch && self.stream.is_none() && !self.looked.is_empty() && self.polled.elapsed().as_secs_f32() > 3.0 {
            self.polled = std::time::Instant::now();
            let f = self.looked.clone();
            self.look(&f);
        }
        self.pump();
        ui.state.animating |= self.busy() || self.watch;
        let body = super::super::header(ui, r, &tr("Time machine"), &tr("A training run, checkpoint by checkpoint: how far the weights moved and when, which layers and tensors moved most, and what each checkpoint writes for the same prompt. New checkpoints appear as the run writes them."));
        ui.scroll(id("tm-page"), body, |ui, page| {
            let page = ui.at(page, 0.0, page.w - 10.0, page.y, page.h);
            let mut y = page.y + self.inputs(ui, page);
            if let Some(e) = &self.error {
                // A run without its run: the path is drawn pale, with no figures.
                let t = ui.theme.clone();
                let stage = Rect::new(page.x, y, page.w, (body.bottom() - y - 6.0).max(240.0));
                stagecraft::ground(ui, stage);
                let foot = stagecraft::caption(ui, stage, &stagecraft::one_sentence(e), e, 14.0).y - 24.0;
                ui.label_center(Rect::new(stage.x, stage.y + 18.0, stage.w, 24.0), &tr("No run to show"), 16.0, Font::Bold, t.ink);
                let top = stage.y + 70.0;
                let pts: Vec<(f32, f32)> = (0..7).map(|k| { let u = k as f32 / 6.0; (ui.at(stage, 60.0 + u * (stage.w - 120.0), 0.0, 0.0, 0.0).x, foot - (1.0 - (-2.4 * u).exp()) * (foot - top)) }).collect();
                ui.canvas.polyline(&pts, 3.0, t.track);
                for (k, p) in pts.iter().enumerate() {
                    let rad = 26.0 - k as f32 * 2.6;
                    ui.canvas.fill_circle(p.0, p.1, rad, t.track);
                    ui.canvas.fill_circle(p.0, p.1, rad - 4.0, t.surface);
                }
                return stage.bottom() - page.y;
            }
            if let Some(s) = &self.stream {
                let (_, what) = s.progress.get();
                y += parts::working(ui, Rect::new(page.x, y, page.w, 24.0), self.points.len() as f32 / self.list.len().max(1) as f32, &trf("Measuring {}", &[&what]));
            }
            if self.points.is_empty() {
                return y + 20.0 - page.y;
            }
            y += self.top(ui, ctx, Rect::new(page.x, y, page.w, 100.0));
            modeldive_ui::audit::bind("show");
            if let Some(k) = segmented_strip(ui, "tm-tabs", Rect::new(page.x, y, page.w, 30.0), &TABS, self.tab) {
                self.tab = k;
            }
            y += 42.0;
            let left = Rect::new(page.x, y, page.w, (body.bottom() - y).max(300.0));
            y += match self.tab {
                0 => self.run_tab(ui, left),
                1 => self.layers_tab(ui, ctx, left),
                2 => self.tensors_tab(ui, ctx, left),
                _ => self.writing_tab(ui, left),
            };
            y + 10.0 - page.y
        });
    }
}

impl TimeMachine {
    fn toggle(&mut self, name: &str) {
        match self.paths.iter().position(|p| p == name) {
            Some(i) => {
                self.paths.remove(i);
            }
            None => {
                self.paths.push(name.into());
                if self.paths.len() > PATHS {
                    self.paths.remove(0);
                }
            }
        }
    }
    /// A tensor's drift or step at every checkpoint, in percent.
    fn track(&self, name: &str) -> Vec<f32> {
        self.points.iter().map(|p| p.tensors.iter().find(|t| t.0 == name).map_or(f32::NAN, |t| 100.0 * if self.meter == 0 { t.2 } else { t.3 } as f32)).collect()
    }
    fn steps(&self) -> Vec<String> {
        self.points.iter().map(|p| if p.checkpoint.label == "final" { tr("final") } else { trf("step {}", &[&p.checkpoint.step]) }).collect()
    }

    fn inputs(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let running = self.stream.is_some();
        let (look, choose) = (tr("Look"), tr("Choose…"));
        let (lw, cw) = (ui.button_width(&look).max(80.0), ui.button_width(&choose).max(84.0));
        let mut y = r.y;
        let fw = r.w - lw - cw - 18.0;
        let enter = act::text_field(ui, "look", id("tm-folder"), ui.at(r, 0.0, fw, y, 30.0), &mut self.folder, &tr("Run folder (with checkpoint-N folders)…"));
        if ui.button(ui.at(r, fw + 8.0, cw, y, 30.0), &choose, ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(true);
        }
        let ready = !running && !self.folder.trim().is_empty();
        if (act::button_enabled(ui, "look", ui.at(r, r.w - lw, lw, y, 30.0), &look, ButtonKind::Primary, ready) || enter) && ready {
            let f = self.folder.clone();
            self.look(&f);
        }
        y += 40.0;
        let row = Rect::new(r.x, y, r.w, 28.0);
        let mut x = 0.0;
        if self.list.len() > 1 {
            x = parts::name(ui, row, 0.0, &tr("Measure from"));
            let names: Vec<String> = self.list.iter().map(|c| util::ltr(&c.label)).collect();
            let w = 220.0f32.min(r.w * 0.4);
            if let Some(i) = act::dropdown(ui, "reference", id("tm-reference"), ui.at(row, x, w, y, 28.0), &names, self.reference) {
                self.measure_from(i);
            }
            x += w + 16.0;
        }
        let name = tr("Watch for new checkpoints");
        let w = ui.text_width(&name, 13.0, Font::Regular) + 34.0;
        if x + w > r.w {
            x = 0.0;
            y += 32.0;
        }
        act::checkbox(ui, "watch", ui.at(r, x, w, y + 4.0, 20.0), &name, &mut self.watch);
        y + 40.0 - r.y
    }

    /// The numbers, the sentence and the timeline.
    fn top(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let n = self.points.len();
        let Some(p) = self.picked().cloned() else { return 0.0 };
        let from = self.list.get(self.reference).map(|c| c.label.clone()).unwrap_or_default();
        let loss = self.losses.iter().rev().find_map(|l| l.1).map_or("·".to_string(), |v| util::ltr(crate::lang::digits(&format!("{v:.4}"))));
        let items = [(tr("Checkpoints"), if n == self.list.len() { n.to_string() } else { trf("{} of {}", &[&n, &self.list.len()]) }), (tr("Chosen, from the reference"), pct(p.drift)), (tr("Largest step"), self.biggest().map_or("·".into(), |b| pct(b.step))), (tr("Last logged loss"), loss)];
        let said: Vec<(String, Option<modeldive_ui::Color>, String)> = items.iter().enumerate().map(|(i, (k, v))| (format!("{k} {v}"), (i == 1).then_some(t.series), String::new())).collect();
        parts::facts(ui, r, &said);
        y += 34.0;
        if let Some((s, sound)) = self.verdict() {
            let at = Rect::new(r.x, y, r.w, 20.0);
            let first = stagecraft::one_sentence(&s);
            let h = if sound { parts::say(ui, at, &first, t.ink) } else { parts::warn(ui, at, &first) };
            if first.len() < s.len() {
                ui.tooltip(Rect::new(r.x, y, r.w, h), s);
            }
            y += h + 4.0;
        }
        // The timeline.
        let open = tr("Open this checkpoint");
        let bw = ui.button_width(&open);
        let row = Rect::new(r.x, y, r.w, 28.0);
        if n > 1 {
            let mut k = self.pick;
            act::slider(ui, "pick", id("tm-pick"), ui.at(row, 0.0, (r.w - bw - 16.0).max(80.0), y + 1.0, 26.0), &mut k, 0.0, (n - 1) as f32);
            self.pick = k.round();
        }
        if act::button_enabled(ui, "open", ui.at(row, r.w - bw, bw, y, 28.0), &open, ButtonKind::Normal, true) {
            ctx.opening = Some(crate::open(p.checkpoint.path.clone()));
        }
        y += 34.0;
        let text = if p.checkpoint.label == from { trf("{} is the reference.", &[&util::ltr(&p.checkpoint.label)]) } else { trf("{}: {} away from {}, {} since the one before.", &[&util::ltr(&p.checkpoint.label), &pct(p.drift), &util::ltr(&from), &pct(p.step)]) };
        ui.label(Rect::new(r.x, y, r.w, 18.0), &text, 12.5, Font::Bold, t.ink);
        y + 32.0 - r.y
    }

    fn run_tab(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let wide = r.w >= 700.0;
        let first = if wide { (r.w * 0.6).floor() } else { r.w };
        let h = if wide { (r.h - 8.0).max(300.0) } else { 280.0 };
        if let Some(i) = self.path_walked(ui, ui.at(r, 0.0, first, r.y, h)) {
            self.pick = i as f32;
        }
        let by = if wide { r.y } else { r.y + h + 12.0 };
        let b = ui.panel(ui.at(r, if wide { first + 12.0 } else { 0.0 }, if wide { r.w - first - 12.0 } else { r.w }, by, h), &tr("Loss the trainer logged"));
        let of = |k: usize| self.losses.iter().filter_map(move |l| Some((l.0, if k == 0 { l.1 } else { l.2 }?))).collect::<Vec<_>>();
        let (train, eval) = (of(0), of(1));
        if train.is_empty() && eval.is_empty() {
            ui.paragraph(b, &tr("No trainer_state.json with a loss history in this run."), 12.0, Font::Regular, t.muted);
        } else {
            // The evaluation is logged less often: it is drawn on the training steps, held between them.
            let main = if train.is_empty() { &eval } else { &train };
            let vals: Vec<f32> = main.iter().map(|l| l.1 as f32).collect();
            let held: Vec<f32> = main.iter().map(|(s, _)| eval.iter().rev().find(|e| e.0 <= *s).or(eval.first()).map_or(f32::NAN, |e| e.1 as f32)).collect();
            let (a, b2) = (tr("loss"), tr("on held-out text"));
            let mut series = vec![Series { name: &a, values: &vals, color: t.palette[3] }];
            if !train.is_empty() && !eval.is_empty() {
                series.push(Series { name: &b2, values: &held, color: t.palette[1] });
            }
            charts::line_chart(ui, b, &series, &|i| main.get(i).map(|l| trf("step {}", &[&l.0])).unwrap_or_default());
        }
        by + h - r.y
    }

    /// The run as a path: every checkpoint a disc at its step, as high as the weights are from the
    /// reference and as large as the step that led to it. Returns the one clicked.
    fn path_walked(&self, ui: &mut Ui, stage: Rect) -> Option<usize> {
        let t = ui.theme.clone();
        stagecraft::ground(ui, stage);
        let title = tr("Weights moved, % of their norm");
        ui.label(ui.at(stage, 16.0, stage.w - 32.0, stage.y + 12.0, 18.0), &title, 13.0, Font::Bold, t.ink);
        let mut foot = stage.bottom() - 36.0;
        if self.points.len() < 5 {
            foot = stagecraft::caption(ui, stage, &tr("With so few checkpoints the lines show the ends of each stretch, not what happened inside it."), "", 10.0).y - 32.0;
        }
        let names = self.steps();
        let n = self.points.len();
        let far = self.points.iter().map(|p| p.drift).fold(1e-12, f64::max);
        let big = self.points.iter().map(|p| p.step).fold(1e-12, f64::max);
        let top = stage.y + 84.0;
        let grown = parts::grow(ui, id("tm-path"), id(&self.looked) ^ n as u64 ^ (self.reference as u64) << 20, 1.0);
        // Evenly spaced: runs often log their last checkpoint at an uneven step.
        let x = |ui: &Ui, i: usize| ui.at(stage, 54.0 + if n > 1 { i as f32 / (n - 1) as f32 } else { 0.5 } * (stage.w - 108.0), 0.0, 0.0, 0.0).x;
        let pts: Vec<(f32, f32)> = self.points.iter().enumerate().map(|(i, p)| (x(ui, i), foot - (p.drift / far) as f32 * (foot - top) * grown)).collect();
        let mut hill = pts.clone();
        if ui.state.rtl {
            hill.reverse();
        }
        ui.canvas.fill_under(&hill, foot, t.series.with_alpha(0.14));
        ui.canvas.fill_rect(Rect::new(stage.x + 24.0, foot, stage.w - 48.0, 1.0), t.border);
        ui.canvas.polyline(&pts, 3.0, t.series);
        // A light walks the path once it is drawn.
        if n > 1 && !ui.state.reduced_motion && ui.input.time > 0.0 && self.watch {
            let u = (ui.input.time as f32 * 0.35).fract() * (n - 1) as f32;
            let (i, v) = (u as usize, u.fract());
            let (a, b) = (pts[i], pts[(i + 1).min(n - 1)]);
            ui.canvas.fill_circle(a.0 + (b.0 - a.0) * v, a.1 + (b.1 - a.1) * v, 4.5, t.warning);
        }
        let mut hit = None;
        let every = (n as f32 * 62.0 / (stage.w - 108.0)).ceil().max(1.0) as usize;
        for (i, p) in self.points.iter().enumerate() {
            let at = pts[i];
            let on = i == self.at();
            let rad = 6.0 + 18.0 * ((p.step / big) as f32).sqrt().min(1.0);
            let c = if on { t.series_strong } else { t.series.mix(t.surface, 0.3) };
            ui.canvas.fill_circle(at.0, at.1, rad + 2.0, t.surface);
            ui.canvas.fill_circle(at.0, at.1, rad, c);
            if on {
                ui.canvas.stroke_circle(at.0, at.1, rad + 5.0, 2.0, t.series_strong);
            }
            if on || i % every == 0 {
                ui.label_center(Rect::new(at.0 - 44.0, foot + 6.0, 88.0, 16.0), &names[i], 11.0, if on { Font::Bold } else { Font::Regular }, if on { t.ink } else { t.muted });
                // A steep way up leaves the figure the room before it.
                let aside = if pts.get(i + 1).is_some_and(|q| at.1 - q.1 > 60.0) { if ui.state.rtl { 24.0 } else { -24.0 } } else { 0.0 };
                ui.label_center(Rect::new(at.0 - 44.0 + aside, at.1 - rad - 22.0, 88.0, 16.0), &pct(p.drift), 12.0, Font::Bold, if on { t.ink } else { t.ink2 });
            }
            let b = Rect::new(at.0 - rad - 4.0, at.1 - rad - 4.0, rad * 2.0 + 8.0, rad * 2.0 + 8.0);
            modeldive_ui::audit::bind("pick");
            if ui.hover(b) {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                ui.tooltip(b, format!("{}\n{}: {}\n{}: {}", names[i], tr("from the reference"), pct(p.drift), tr("since the one before"), pct(p.step)));
            }
            if ui.clicked(b) {
                hit = Some(i);
            }
        }
        hit
    }

    fn meter(&mut self, ui: &mut Ui, r: Rect) {
        modeldive_ui::audit::bind("show");
        if let Some(k) = segmented_strip(ui, "tm-meter", r, &METERS, self.meter) {
            self.meter = k;
        }
    }

    fn layers_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        self.meter(ui, Rect::new(r.x, r.y, r.w, 28.0));
        let mut y = r.y + 40.0;
        let per: Vec<Vec<(usize, f64)>> = self.points.iter().map(|p| p.layer_values(self.meter == 1)).collect();
        let layers: Vec<usize> = per.iter().flatten().map(|l| l.0).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        if layers.is_empty() {
            return y - r.y + parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("The tensor names hold no layer numbers. The Tensors tab lists every one."), t.ink2);
        }
        let n = self.points.len();
        let mut vals = vec![0.0f32; layers.len() * n];
        for (c, l) in per.iter().enumerate() {
            for (l, v) in l {
                if let Ok(row) = layers.binary_search(l) {
                    vals[(layers.len() - 1 - row) * n + c] = *v as f32;
                }
            }
        }
        if let Some((l, v)) = per[self.at()].iter().max_by(|a, b| a.1.total_cmp(&b.1)).filter(|x| x.1 > 0.0) {
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &trf("At {} layer {} has moved most: its most changed tensor by {}.", &[&self.points[self.at()].checkpoint.label, l, &pct(*v)]), t.ink);
        }
        let h = (layers.len() as f32 * 18.0).clamp((r.bottom() - y - 80.0).clamp(80.0, 520.0), 560.0);
        let inner = ui.panel(Rect::new(r.x, y, r.w, h + 68.0), &tr("Each layer's most moved tensor (rows) at each checkpoint (columns)"));
        let lw = 60.0;
        let map = Rect::new(inner.x + lw, inner.y, inner.w - lw, h);
        let pts = &self.points;
        let hit = charts::heatmap(ui, map, &vals, layers.len(), n, false, &|row, col, v| format!("{} · {} · {}", trf("layer {}", &[&layers[layers.len() - 1 - row]]), pts[col].checkpoint.label, pct(f64::from(v))));
        let step = h / layers.len() as f32;
        let every = (13.0 / step).ceil().max(1.0) as usize;
        for (i, l) in layers.iter().enumerate().filter(|x| x.0 % every == 0) {
            ui.label_right(Rect::new(inner.x, map.y + (layers.len() - 1 - i) as f32 * step, lw - 6.0, step.max(12.0)), &trf("layer {}", &[l]), 10.5, Font::Regular, t.ink2);
        }
        let cw = map.w / n as f32;
        let names = self.steps();
        let each = (64.0 / cw).ceil().max(1.0) as usize;
        for (c, s) in names.iter().enumerate().filter(|x| x.0 % each == 0) {
            ui.label_center(Rect::new(map.x + c as f32 * cw, map.bottom() + 4.0, cw.max(60.0), 14.0), s, 10.5, if c == self.at() { Font::Bold } else { Font::Regular }, t.ink2);
        }
        if let Some((row, col)) = hit.filter(|_| ui.input.pressed) {
            self.pick = col as f32;
            ctx.ws.layer = Some(layers[layers.len() - 1 - row]);
        }
        y + h + 80.0 - r.y
    }

    fn tensors_tab(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let Some(p) = self.picked().cloned() else { return 0.0 };
        self.meter(ui, ui.at(r, 0.0, r.w * 0.62, r.y, 28.0));
        ui.text_field(id("tm-filter"), ui.at(r, r.w * 0.62 + 12.0, r.w * 0.38 - 12.0, r.y, 28.0), &mut self.filter, &tr("Find a tensor…"));
        let mut y = r.y + 40.0;
        // The paths: those chosen, or the most moved ones.
        let most = |n: usize| {
            let mut v: Vec<_> = p.tensors.iter().collect();
            v.sort_by(|a, b| if self.meter == 0 { b.2.total_cmp(&a.2) } else { b.3.total_cmp(&a.3) });
            v.into_iter().take(n).map(|x| x.0.clone()).collect::<Vec<_>>()
        };
        let own = !self.paths.is_empty();
        let names = if own { self.paths.clone() } else { most(4) };
        let tracks: Vec<Vec<f32>> = names.iter().map(|n| self.track(n)).collect();
        let steps = self.steps();
        let panel = ui.panel(Rect::new(r.x, y, r.w, 210.0), &if own { tr("The tensors you chose, % of their size") } else { tr("The most moved tensors, % of their size") });
        let series: Vec<Series> = names.iter().zip(&tracks).enumerate().map(|(i, (n, v))| Series { name: n, values: v, color: t.palette[i % t.palette.len()] }).collect();
        charts::line_chart(ui, panel, &series, &|i| steps.get(i).cloned().unwrap_or_default());
        y += 220.0;
        let find = self.filter.trim().to_lowercase();
        let rows: Vec<_> = p.tensors.iter().filter(|x| find.is_empty() || x.0.to_lowercase().contains(&find)).collect();
        // Where each tensor made its largest step.
        let mut top: std::collections::HashMap<&str, (f64, usize)> = std::collections::HashMap::new();
        for (i, q) in self.points.iter().enumerate().skip(1) {
            for x in &q.tensors {
                let e = top.entry(x.0.as_str()).or_insert((x.3, i));
                if x.3 > e.0 {
                    *e = (x.3, i);
                }
            }
        }
        let cols = [Column::new(mark("Tensor"), 0.46).mono(), Column::new(mark("From the reference"), 0.18), Column::new(mark("Since the one before"), 0.18), Column::new(mark("Largest step at"), 0.18)];
        let cell = |k: usize, c: usize| {
            let x = rows[k];
            match c {
                0 => Value::Text(x.0.clone()),
                1 => Value::Num(x.2, pct(x.2)),
                2 => Value::Num(x.3, pct(x.3)),
                _ => top.get(x.0.as_str()).map_or(Value::Num(-1.0, "·".into()), |s| Value::Num(s.1 as f64, steps.get(s.1).cloned().unwrap_or_default())),
            }
        };
        let h = (rows.len() as f32 * 28.0 + 44.0).clamp(80.0, 420.0);
        let card = Rect::new(r.x, y, r.w, h);
        ui.card(card);
        self.table.selected = self.paths.last().and_then(|n| rows.iter().position(|x| x.0 == *n));
        let mut table = std::mem::take(&mut self.table);
        modeldive_ui::audit::bind("path");
        let ev = table.draw(ui, ctx, "tm-tensors", card.inset(6.0), &cols, rows.len(), 28.0, &cell, None);
        self.table = table;
        if let Some(n) = ev.clicked.map(|k| rows[k].0.clone()) {
            self.toggle(&n);
        }
        y += h + 8.0;
        y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("Click a tensor to draw its path, and again to take it out. Click a heading to sort."), t.muted);
        y - r.y
    }

    fn writing_tab(&mut self, ui: &mut Ui, r: Rect) -> f32 {
        let t = ui.theme.clone();
        let mut y = r.y;
        let label = tr("Try the checkpoints");
        let bw = ui.button_width(&label);
        act::text_field(ui, "try", id("tm-prompt"), ui.at(r, 0.0, r.w - bw - 10.0, y, 30.0), &mut self.prompt, &tr("A prompt every checkpoint continues"));
        if act::button_enabled(ui, "try", ui.at(r, r.w - bw, bw, y, 30.0), &label, ButtonKind::Primary, self.trying.is_none() && self.text.trim().len() > 3) {
            self.try_all();
        }
        y += 38.0;
        act::text_area(ui, "try", id("tm-text"), Rect::new(r.x, y, r.w, 64.0), &mut self.text, &tr("A text every checkpoint is scored on"));
        y += 74.0;
        if let Some(s) = &self.trying {
            let (k, what) = s.progress.get();
            y += parts::working(ui, Rect::new(r.x, y, r.w, 24.0), k, &what);
        }
        if self.trials.is_empty() {
            return y - r.y + parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &tr("Each checkpoint is loaded in turn, scored on the text and asked to continue the prompt. Choose a text the run was not trained on: that is where training too long shows."), t.muted);
        }
        if let (Some((best, bits)), None) = (self.best(), &self.trying) {
            let last = self.trials.iter().rev().find_map(|(i, t)| Some((*i, t.as_ref().ok()?.bits)));
            let text = match last {
                Some((l, b)) if l != best => trf("{} reads this text best, {} bits per character. The last one tried needs {}: training went on past its best for this text.", &[&util::ltr(&self.list[best].label), &format!("{bits:.3}"), &format!("{b:.3}")]),
                _ => trf("The last checkpoint reads this text best, {} bits per character: more training was still helping here.", &[&format!("{bits:.3}")]),
            };
            y += parts::say(ui, Rect::new(r.x, y, r.w, 20.0), &text, t.ink);
        }
        let most = self.trials.iter().filter_map(|x| x.1.as_ref().ok()).map(|x| x.bits).filter(|b| b.is_finite()).fold(1e-9, f64::max);
        let best = self.best().map(|b| b.0);
        let prompt = self.tried.as_ref().map(|t| t.0.clone()).unwrap_or_default();
        for (i, trial) in &self.trials {
            let name = self.list.get(*i).map(|c| util::ltr(&c.label)).unwrap_or_default();
            let (text, col) = match trial {
                Ok(x) => (parts::own(ui, &format!("{} {}", prompt.trim(), x.writes.trim())), t.ink),
                Err(e) => (trf("Could not be tried: {}", &[e]), t.critical),
            };
            let h = 40.0 + ui.paragraph_height(r.w - 28.0, &text, 12.5, Font::Regular) + 12.0;
            let card = Rect::new(r.x, y, r.w, h);
            ui.card(card);
            ui.label(ui.at(card, 14.0, r.w * 0.45, y + 10.0, 18.0), &name, 12.5, Font::Bold, t.ink);
            if let Ok(x) = trial {
                let w = (r.w * 0.2).min(180.0);
                parts::bar(ui, ui.at(card, r.w - w - 14.0, w, y + 16.0, 7.0), (x.bits / most) as f32, if best == Some(*i) { t.good } else { t.series });
                let at = ui.at(card, r.w * 0.45, r.w * 0.55 - w - 26.0, y + 10.0, 18.0);
                ui.label_right(at, &trf("{} bits per character", &[&format!("{:.3}", x.bits)]), 12.0, Font::Medium, t.ink2);
                if ui.hover(at) {
                    ui.tooltip(at, trf("Perplexity {} over {} tokens", &[&util::num(x.perplexity), &x.tokens]));
                }
            }
            ui.paragraph(ui.at(card, 14.0, r.w - 28.0, y + 36.0, h), &text, 12.5, Font::Regular, col);
            y += h + 8.0;
        }
        y - r.y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tried_checkpoints_are_spread_with_both_ends() {
        assert_eq!(spread(3, 12), [0, 1, 2]);
        let v = spread(100, 12);
        assert_eq!((v.len(), v[0], v[11]), (12, 0, 99));
        assert!(v.windows(2).all(|w| (8..=10).contains(&(w[1] - w[0]))));
    }
}
