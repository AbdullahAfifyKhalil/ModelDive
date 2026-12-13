//! Train: pick a network (a preset sized to the data, or the open Llama-family model for a full
//! fine-tune), a dataset from the Datasets tab and a recipe; see what the run will cost before it
//! starts; then watch it learn — loss and validation curves, the learning rate, gradient norm
//! per layer over time, the size of each update next to its weights, activation statistics,
//! and sample predictions (generations on fixed prompts, or a confusion matrix). Every run lands
//! in the results store, and any two can be compared. The engine is `modeldive_engine::train`.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::train::run::{Control, EvalEvent, Event, StepEvent, Task};
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{ButtonKind, Font, Ui};

use super::{stat, ActionSpec, Section, View};
use crate::components::act;
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, trf};
use crate::train_job::{self, DataOpts, Msg, Plan, Source};
use crate::util::bytes;
use crate::{Ctx, ModelKind};

const TABS: [&str; 4] = [mark("Recipe"), mark("Training"), mark("Runs"), mark("Fine-tune")];
const TAB_IDS: [&str; 4] = ["recipe", "training", "runs", "finetune"];
const OPTIMISERS: [&str; 4] = ["adamw", "adam", "sgd", "lion"];
const SCHEDULES: [&str; 3] = ["cosine", "linear", "constant"];
const PRESET_NAMES: [&str; 5] = ["MLP", "CNN", "LSTM", "GRU", "Decoder · 2 layers"];
const FIELDS: [(&str, &str); 11] = [
    ("lr", mark("Learning rate")),
    ("warmup", mark("Warm-up steps")),
    ("batch", mark("Batch")),
    ("epochs", mark("Epochs")),
    ("accumulation", mark("Accumulation")),
    ("clip", mark("Clip norm")),
    ("weight_decay", mark("Weight decay")),
    ("momentum", "Momentum"),
    ("seed", mark("Seed")),
    ("max_steps", mark("Step limit")),
    ("seq_len", mark("Tokens per window")),
];

#[derive(Default)]
struct Live {
    ready: Option<Msg>,
    steps: Vec<StepEvent>,
    evals: Vec<EvalEvent>,
    samples: Vec<(usize, Vec<String>)>,
    checkpoints: Vec<(usize, PathBuf)>,
    done: Option<(usize, f64, bool)>,
    failed: Option<String>,
    recorded: bool,
    // Caches rebuilt when a step arrives.
    version: usize,
    built: usize,
    loss: Vec<f32>,
    val: Vec<f32>,
    lr: Vec<f32>,
    gnorm: Vec<f32>,
    heat: Vec<f32>,
    ratio: Vec<f32>,
    cols: usize,
    layer_names: Vec<String>,
}

pub struct Train {
    tab: usize,
    source: usize,
    dataset: String,
    resume: String,
    optimiser: usize,
    schedule: usize,
    fields: Vec<String>,
    rows: String,
    estimate: Option<Job<Json>>,
    estimate_key: String,
    stream: Option<Stream<Msg>>,
    control: Arc<Control>,
    live: Live,
    started_at: Option<std::time::Instant>,
    plan_label: String,
    runs: Option<Vec<crate::results::Record>>,
    picked: Vec<usize>,
    auto_done: bool,
    pause_at: Option<usize>,
    ft: super::train_ft::FineTune,
    /// A network from Build → Design (the last Model choice while set).
    designed: Option<(String, Json)>,
}

impl Default for Train {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok();
        let mut t = Train {
            tab: 0,
            source: 0,
            dataset: env("MODELDIVE_TRAIN_DATA").unwrap_or_default(),
            resume: String::new(),
            optimiser: 0,
            schedule: 0,
            fields: ["0.001", "20", "64", "1", "1", "1.0", "0.01", "0.9", "0", "", "64"].iter().map(|s| s.to_string()).collect(),
            rows: "20000".into(),
            estimate: None,
            estimate_key: String::new(),
            stream: None,
            control: Arc::new(Control::default()),
            live: Live::default(),
            started_at: None,
            plan_label: String::new(),
            runs: None,
            picked: Vec::new(),
            auto_done: false,
            pause_at: env("MODELDIVE_TRAIN_PAUSE_AT").and_then(|v| v.parse().ok()),
            ft: Default::default(),
            designed: None,
        };
        if let Some(p) = env("MODELDIVE_TRAIN_PRESET") {
            t.source = train_job::PRESETS.iter().position(|x| *x == p).unwrap_or(0);
        }
        if let Some(r) = env("MODELDIVE_TRAIN_RECIPE").and_then(|r| Json::parse(&r).ok()) {
            t.set_recipe(&r);
        }
        if let Some(c) = env("MODELDIVE_TRAIN_COMPARE") {
            t.picked = c.split(',').filter_map(|v| v.trim().parse().ok()).collect();
        }
        if let Some(k) = env("MODELDIVE_TRAIN_TAB").and_then(|v| v.parse().ok()) {
            t.tab = k;
        }
        t
    }
}

fn field_f(v: &str) -> Option<f64> {
    v.trim().parse().ok()
}

/// The open model, when it is a Llama-family folder that can be fine-tuned in full.
fn finetunable(ctx: &Ctx) -> Option<PathBuf> {
    let m = ctx.model.as_ref()?;
    let c = m.source.config();
    let t = c.get("model_type").and_then(Json::as_str)?;
    matches!(t, "llama" | "qwen2" | "mistral").then_some(m.path.clone())
}

impl Train {
    fn running(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| s.open)
    }

    fn paused(&self) -> bool {
        self.control.pause.load(Ordering::Relaxed)
    }

    fn set_recipe(&mut self, a: &Json) {
        if let Some(o) = a.get("optimizer").and_then(Json::as_str) {
            self.optimiser = OPTIMISERS.iter().position(|x| *x == o).unwrap_or(self.optimiser);
        }
        if let Some(s) = a.get("schedule").and_then(Json::as_str) {
            self.schedule = SCHEDULES.iter().position(|x| *x == s).unwrap_or(self.schedule);
        }
        for (i, (k, _)) in FIELDS.iter().enumerate() {
            if let Some(v) = a.get(k) {
                self.fields[i] = match v {
                    Json::Str(s) => s.clone(),
                    other => other.to_compact(),
                };
            }
        }
        if let Some(spec) = a.get("spec").filter(|s| !s.is_null()) {
            let spec = match spec {
                Json::Str(s) => Json::parse(s).unwrap_or(Json::Null),
                other => other.clone(),
            };
            if spec.get("decoder").is_some() || spec.get("layers").is_some() {
                let name = a.get("design_name").and_then(Json::as_str).unwrap_or("design").to_string();
                self.designed = Some((name, spec));
                self.source = train_job::PRESETS.len() + 2;
            }
        }
        if let Some(p) = a.get("model").and_then(Json::as_str) {
            if let Some(i) = train_job::PRESETS.iter().position(|x| *x == p) {
                self.source = i;
            } else if p == "open" {
                self.source = train_job::PRESETS.len();
            }
        }
        if let Some(d) = a.get("dataset").and_then(Json::as_str) {
            self.dataset = d.to_string();
        }
        if let Some(r) = a.get("resume").and_then(Json::as_str) {
            self.resume = r.to_string();
            self.source = train_job::PRESETS.len() + 1;
        }
        if let Some(r) = a.get("rows").and_then(Json::as_i64) {
            self.rows = r.to_string();
        }
    }

    fn recipe_json(&self) -> Json {
        let mut j = obj! { "optimizer" => OPTIMISERS[self.optimiser], "schedule" => SCHEDULES[self.schedule], "eval_every" => 25, "sample_every" => 50, "checkpoint_every" => 200 };
        for (i, (k, _)) in FIELDS.iter().enumerate() {
            if let Some(v) = field_f(&self.fields[i]) {
                if ["lr", "clip", "weight_decay", "momentum"].contains(k) {
                    j.insert(*k, v);
                } else {
                    j.insert(*k, v as i64);
                }
            }
        }
        if self.optimiser == 2 && field_f(&self.fields[7]).is_some_and(|m| m > 0.0) {
            j.insert("nesterov", true);
        }
        j
    }

    fn plan(&self, ctx: &Ctx) -> Result<Plan, String> {
        if self.dataset.trim().is_empty() {
            return Err(tr("Choose a dataset (open one in Datasets, or type its path)."));
        }
        let n = train_job::PRESETS.len();
        let source = if self.source < n {
            Source::Preset(train_job::PRESETS[self.source].to_string())
        } else if self.source == n + 2 && self.designed.is_some() {
            Source::Spec(self.designed.as_ref().map(|d| d.1.clone()).unwrap_or_default())
        } else if self.source == n {
            Source::Weights(finetunable(ctx).ok_or_else(|| tr("The open model cannot be fine-tuned here (Llama-family folders only)."))?)
        } else {
            Source::Resume(PathBuf::from(&self.resume))
        };
        let recipe = self.recipe_json();
        let mut data = DataOpts::from_json(Path::new(self.dataset.trim()), &recipe);
        if let Some(r) = field_f(&self.rows) {
            data.rows = r.max(1.0) as usize;
        }
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        Ok(Plan { source, data, recipe, out_dir: crate::settings::dir().join("train").join(format!("run-{stamp}")), prompts: vec!["The model".into(), "Training".into()], dump: false })
    }

    fn start_estimate(&mut self, ctx: &Ctx) -> Result<(), String> {
        let plan = self.plan(ctx)?;
        self.estimate_key = format!("{:?}{}", plan.source, plan.recipe.to_compact());
        self.estimate = Some(
            Job::spawn(move |p| {
                let (e, d, params, layers) = train_job::estimate(&plan, &|k, m| p.set(k, m.to_string())).map_err(|e| e.to_string())?;
                let mut j = e.to_json();
                j.insert("train", d.train.n);
                j.insert("val", d.val.n);
                j.insert("all_params", params);
                j.insert("budget", train_job::memory_budget() as f64);
                j.insert("layers", Json::Array(layers.into_iter().map(Json::from).collect()));
                Ok(j)
            })
            .named(&tr("Estimating the run")),
        );
        Ok(())
    }

    fn start(&mut self, ctx: &Ctx) -> Result<String, String> {
        if self.running() {
            return Err(tr("A run is going; stop it first."));
        }
        let plan = self.plan(ctx)?;
        self.control = Arc::new(Control::default());
        self.live = Live::default();
        self.plan_label = plan.label();
        self.started_at = Some(std::time::Instant::now());
        let control = self.control.clone();
        let stream = Stream::spawn_model(
            move |send, p| {
                if let Err(e) = train_job::run_plan(&plan, &control, &|m| send(m), &|k, m| p.set(k, m.to_string())) {
                    send(Msg::Failed(e.to_string()));
                }
            },
            Msg::Failed,
        )
        .named(&tr("Training"));
        self.stream = Some(stream);
        self.tab = 1;
        Ok(format!("started {}", self.plan_label))
    }

    fn pump(&mut self, ctx: &Ctx) {
        let Some(s) = self.stream.as_mut() else { return };
        s.pump();
        let items: Vec<Msg> = std::mem::take(&mut s.items);
        let open = s.open;
        for m in items {
            match m {
                Msg::Event(Event::Step(e)) => {
                    if self.pause_at.is_some_and(|n| e.step >= n) {
                        self.control.pause.store(true, Ordering::Relaxed);
                    }
                    let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
                    let mut v = vec![("loss", e.loss as f64), ("learning rate", e.lr as f64), ("gradient norm", e.grad_norm as f64)];
                    if let Some(a) = e.train_acc {
                        v.push(("accuracy", a as f64));
                    }
                    crate::recordings::push("Train", &self.plan_label, &model, e.step, -1.0, "", &v);
                    self.live.steps.push(e)
                }
                Msg::Event(Event::Eval(e)) => self.live.evals.push(e),
                Msg::Event(Event::Checkpoint { step, path }) => self.live.checkpoints.push((step, path)),
                Msg::Event(Event::Done { steps, seconds, stopped }) => self.live.done = Some((steps, seconds, stopped)),
                Msg::Samples(step, texts) => self.live.samples.push((step, texts)),
                Msg::Failed(e) => self.live.failed = Some(e),
                r @ Msg::Ready { .. } => self.live.ready = Some(r),
                Msg::Estimate(_) => {}
            }
            self.live.version += 1;
        }
        if !open && !self.live.recorded && (self.live.done.is_some() || self.live.failed.is_some()) {
            self.live.recorded = true;
            crate::recordings::finish("Train");
            if self.live.done.is_some() && !self.live.steps.is_empty() {
                let secs = self.started_at.map_or(0.0, |t| t.elapsed().as_secs_f64());
                let model = ctx.model.as_ref().map(|m| m.path.to_string_lossy().to_string()).unwrap_or_default();
                let rec = train_job::record(&self.plan_label, &model, &self.live.steps, &self.live.evals, secs, &self.recipe_json(), obj! { "dataset" => self.dataset.as_str() });
                crate::results::append(&rec);
                self.runs = None;
            }
        }
    }

    /// Curves and heat maps from the steps so far (only when something new arrived).
    fn rebuild(&mut self) {
        let l = &mut self.live;
        if l.built == l.version {
            return;
        }
        l.built = l.version;
        let n = l.steps.len();
        let keep = 400usize;
        let every = n.div_ceil(keep).max(1);
        l.loss = l.steps.iter().step_by(every).map(|s| s.loss).collect();
        l.lr = l.steps.iter().step_by(every).map(|s| s.lr).collect();
        l.gnorm = l.steps.iter().step_by(every).map(|s| s.grad_norm).collect();
        // Validation loss on the same x axis (carried between evaluations).
        let mut val = Vec::with_capacity(l.loss.len());
        let mut cur = f32::NAN;
        for (i, s) in l.steps.iter().enumerate().step_by(every) {
            let _ = i;
            if let Some(e) = l.evals.iter().rev().find(|e| e.step <= s.step) {
                cur = e.loss;
            }
            val.push(cur);
        }
        l.val = val;
        l.layer_names = l.steps.last().map(|s| s.layers.iter().map(|x| x.name.clone()).collect()).unwrap_or_default();
        let rows = l.layer_names.len();
        let cols = n.clamp(1, 120);
        l.cols = cols;
        l.heat = vec![f32::NAN; rows * cols];
        l.ratio = vec![f32::NAN; rows * cols];
        if n > 0 && rows > 0 {
            for c in 0..cols {
                let (a, b) = (c * n / cols, ((c + 1) * n / cols).max(c * n / cols + 1));
                for r in 0..rows {
                    let (mut g, mut u, mut k) = (0f32, 0f32, 0f32);
                    for s in &l.steps[a..b.min(n)] {
                        if let Some(x) = s.layers.get(r) {
                            g += x.grad_norm.max(1e-12).log10();
                            u += x.update_ratio.max(1e-12).log10();
                            k += 1.0;
                        }
                    }
                    if k > 0.0 {
                        l.heat[r * cols + c] = g / k;
                        l.ratio[r * cols + c] = u / k;
                    }
                }
            }
        }
    }

    fn draw_recipe(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let (left, right) = (Rect::new(r.x, r.y, (r.w * 0.5).min(560.0), r.h), Rect::new(r.x + (r.w * 0.5).min(560.0) + 16.0, r.y, r.w - (r.w * 0.5).min(560.0) - 16.0, r.h));
        let inner = ui.panel(left, &tr("Recipe"));
        let mut y = inner.y;
        let lw = 150.0;
        let row = |ui: &mut Ui, y: f32, label: &str| ui.label(Rect::new(inner.x, y + 6.0, lw, 20.0), label, 12.0, Font::Regular, t.muted);
        row(ui, y, &tr("Model"));
        let mut opts: Vec<String> = PRESET_NAMES.iter().map(|s| s.to_string()).collect();
        let open = finetunable(ctx);
        opts.push(match &open {
            Some(p) => trf("Fine-tune {}", &[&p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()]),
            None => tr("Fine-tune the open model (Llama-family folders)"),
        });
        opts.push(tr("Resume a checkpoint"));
        if let Some((name, _)) = &self.designed {
            opts.push(trf("Designed: {}", &[name]));
        }
        if let Some(k) = act::dropdown(ui, "recipe", 0x7A_01, Rect::new(inner.x + lw, y, inner.w - lw, 30.0), &opts, self.source) {
            self.source = k;
        }
        y += 38.0;
        if self.source == train_job::PRESETS.len() + 1 {
            row(ui, y, &tr("Checkpoint"));
            let mut v = self.resume.clone();
            act::text_field(ui, "recipe", 0x7A_02, Rect::new(inner.x + lw, y, inner.w - lw, 30.0), &mut v, "step-000200.safetensors");
            self.resume = v;
            y += 38.0;
        }
        row(ui, y, &tr("Dataset"));
        if self.dataset.is_empty() {
            if let Some(d) = &ctx.ws.dataset {
                self.dataset = d.clone();
            }
        }
        let mut v = self.dataset.clone();
        act::text_field(ui, "recipe", 0x7A_03, Rect::new(inner.x + lw, y, inner.w - lw - 92.0, 30.0), &mut v, "mnist_train.parquet");
        self.dataset = v;
        let mut rows = self.rows.clone();
        act::text_field(ui, "recipe", 0x7A_04, Rect::new(inner.right() - 84.0, y, 84.0, 30.0), &mut rows, "rows");
        self.rows = rows;
        y += 38.0;
        row(ui, y, &tr("Optimiser"));
        let o: Vec<String> = ["AdamW", "Adam", "SGD", "Lion"].iter().map(|s| s.to_string()).collect();
        if let Some(k) = act::dropdown(ui, "recipe", 0x7A_05, Rect::new(inner.x + lw, y, 130.0, 30.0), &o, self.optimiser) {
            self.optimiser = k;
        }
        let s: Vec<String> = SCHEDULES.iter().map(|s| s.to_string()).collect();
        ui.label(Rect::new(inner.x + lw + 142.0, y + 6.0, 90.0, 20.0), &tr("Schedule"), 12.0, Font::Regular, t.muted);
        if let Some(k) = act::dropdown(ui, "recipe", 0x7A_06, Rect::new(inner.x + lw + 232.0, y, (inner.w - lw - 232.0).max(90.0), 30.0), &s, self.schedule) {
            self.schedule = k;
        }
        y += 40.0;
        let half = (inner.w - 12.0) / 2.0;
        for (i, (_, label)) in FIELDS.iter().enumerate() {
            let x = inner.x + (i % 2) as f32 * (half + 12.0);
            let yy = y + (i / 2) as f32 * 36.0;
            ui.label(Rect::new(x, yy + 6.0, half - 92.0, 20.0), &tr(label), 12.0, Font::Regular, t.muted);
            let mut v = self.fields[i].clone();
            act::text_field(ui, "recipe", 0x7A_10 + i as u64, Rect::new(x + half - 88.0, yy, 88.0, 30.0), &mut v, "");
            self.fields[i] = v;
        }
        y += FIELDS.len().div_ceil(2) as f32 * 36.0 + 8.0;
        let can = !self.dataset.trim().is_empty() && !self.running();
        if act::button_enabled(ui, "estimate", Rect::new(inner.x, y, 130.0, 34.0), &tr("Estimate"), ButtonKind::Normal, can) {
            if let Err(e) = self.start_estimate(ctx) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        if act::button_enabled(ui, "start", Rect::new(inner.x + 142.0, y, 130.0, 34.0), &tr("Start"), ButtonKind::Primary, can) {
            if let Err(e) = self.start(ctx) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        // The estimate.
        let inner = ui.panel(right, &tr("Before the run"));
        let Some(job) = self.estimate.as_mut() else {
            ui.paragraph(Rect::new(inner.x, inner.y, inner.w, 80.0), &tr("Estimate probes one training step: memory for weights, gradients, optimiser state and activations, and the time per step."), 12.5, Font::Regular, t.ink2);
            return;
        };
        let (k, msg) = job.progress.get();
        match job.done() {
            None => {
                super::working(ui, Rect::new(inner.x, inner.y, inner.w, 80.0), &msg, k);
            }
            Some(Err(e)) => ui.label(Rect::new(inner.x, inner.y, inner.w, 60.0), &e.clone(), 12.5, Font::Regular, t.critical),
            Some(Ok(e)) => {
                let f = |k: &str| e.get(k).and_then(Json::as_f64).unwrap_or(0.0);
                let w = (inner.w - 24.0) / 3.0;
                let cells = [
                    (tr("Parameters"), crate::util::count(f("params"))),
                    (tr("Memory"), bytes(f("total_bytes"))),
                    (tr("Per step"), format!("{:.1} ms", f("step_seconds") * 1000.0)),
                    (tr("Weights + gradients"), bytes(f("weight_bytes") + f("grad_bytes"))),
                    (tr("Optimiser state"), bytes(f("optim_bytes"))),
                    (tr("Activations"), bytes(f("activation_bytes"))),
                ];
                for (i, (l, v)) in cells.iter().enumerate() {
                    stat(ui, Rect::new(inner.x + (i % 3) as f32 * (w + 12.0), inner.y + (i / 3) as f32 * 72.0, w, 62.0), l, v);
                }
                let yy = inner.y + 152.0;
                let steps = f("steps");
                let line = trf("{} steps over {} training and {} validation examples: about {}", &[&(steps as i64), &(f("train") as i64), &(f("val") as i64), &secs_text(steps * f("step_seconds"))]);
                ui.label(Rect::new(inner.x, yy, inner.w, 20.0), &line, 12.5, Font::Medium, t.ink2);
                let layers: Vec<&str> = e.get("layers").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).collect()).unwrap_or_default();
                ui.label(Rect::new(inner.x, yy + 54.0, inner.w, 18.0), &tr("Network"), 12.0, Font::Medium, t.ink2);
                for (i, name) in layers.iter().enumerate().take(((inner.bottom() - yy - 80.0) / 20.0).max(0.0) as usize) {
                    ui.label(Rect::new(inner.x + 8.0, yy + 76.0 + i as f32 * 20.0, inner.w - 8.0, 18.0), &format!("{i:>2}  {name}"), 11.5, Font::Mono, t.ink);
                }
                if f("total_bytes") > f("budget") {
                    ui.label(Rect::new(inner.x, yy + 24.0, inner.w, 20.0), &tr("This is more than the memory guard allows; lower the batch or the model size."), 12.5, Font::Regular, t.critical);
                }
            }
        }
    }

    fn draw_training(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.rebuild();
        let l = &self.live;
        if self.stream.is_none() {
            super::empty(ui, r, &tr("Training"), &tr("No run yet: set a recipe and press Start."));
            return;
        }
        // Status line with the controls.
        let total = match &l.ready {
            Some(Msg::Ready { total_steps, .. }) => *total_steps,
            _ => 0,
        };
        let step = l.steps.last().map_or(0, |s| s.step);
        // The shared clock: the Math view (and any view following it) shows this step.
        if !l.steps.is_empty() {
            ctx.ws.tick("train", None, Some(step), l.done.is_none() && l.failed.is_none());
        }
        let status = if let Some(e) = &l.failed {
            trf("Failed: {}", &[e])
        } else if let Some((steps, secs, stopped)) = l.done {
            if stopped {
                trf("Stopped at step {} after {}", &[&steps, &secs_text(secs)])
            } else {
                trf("Done: {} steps in {}", &[&steps, &secs_text(secs)])
            }
        } else if l.ready.is_none() {
            self.stream.as_ref().map(|s| s.progress.get().1).unwrap_or_default()
        } else {
            let ms = l.steps.iter().rev().take(20).map(|s| s.seconds).sum::<f64>() / l.steps.len().clamp(1, 20) as f64 * 1000.0;
            let mut s = trf("Step {} of {}", &[&step, &total]);
            s.push_str(&format!(" · {ms:.1} ms/step"));
            if let Some(last) = l.steps.last() {
                s.push_str(&format!(" · loss {:.4}", last.loss));
            }
            if let Some(a) = l.evals.last().and_then(|e| e.accuracy) {
                s.push_str(&format!(" · val {:.1}%", a * 100.0));
            }
            if self.paused() {
                s = format!("{} — {}", tr("Paused"), s);
            }
            s
        };
        let bar = Rect::new(r.x, r.y, r.w, 40.0);
        ui.label(Rect::new(bar.x, bar.y, bar.w - 300.0, 20.0), &format!("{} · {}", self.plan_label, status), 13.0, Font::Medium, if l.failed.is_some() { t.critical } else { t.ink });
        ui.progress(Rect::new(bar.x, bar.y + 26.0, bar.w - 300.0, 6.0), if total > 0 { step as f32 / total as f32 } else { 0.0 });
        let running = self.running();
        let pr = Rect::new(bar.right() - 280.0, bar.y, 130.0, 32.0);
        if self.paused() {
            if act::button_enabled(ui, "resume", pr, &tr("Resume"), ButtonKind::Primary, running) {
                self.control.pause.store(false, Ordering::Relaxed);
                self.pause_at = None;
            }
        } else if act::button_enabled(ui, "pause", pr, &tr("Pause"), ButtonKind::Normal, running) {
            self.control.pause.store(true, Ordering::Relaxed);
        }
        if act::button_enabled(ui, "stop", Rect::new(bar.right() - 140.0, bar.y, 130.0, 32.0), &tr("Stop"), ButtonKind::Normal, running) {
            self.control.pause.store(false, Ordering::Relaxed);
            self.control.stop.store(true, Ordering::Relaxed);
        }
        let l = &self.live;
        let body = Rect::new(r.x, r.y + 52.0, r.w, r.h - 52.0);
        let gap = 14.0;
        let h1 = (body.h * 0.34).max(170.0);
        let w3 = (body.w - 2.0 * gap) / 3.0;
        let x_of = |i: usize| {
            let n = l.loss.len().max(1);
            let s = l.steps.len();
            format!("{}", (i * s / n).max(1))
        };
        let p = ui.panel(Rect::new(body.x, body.y, w3, h1), &tr("Loss"));
        let (loss_name, val_name) = (tr("Training"), tr("Validation"));
        charts::line_chart(ui, p, &[Series { name: &loss_name, values: &l.loss, color: t.palette[0] }, Series { name: &val_name, values: &l.val, color: t.palette[1] }], &x_of);
        let p = ui.panel(Rect::new(body.x + w3 + gap, body.y, w3, h1), &tr("Learning rate"));
        charts::line_chart(ui, p, &[Series { name: "lr", values: &l.lr, color: t.palette[2] }], &x_of);
        let p = ui.panel(Rect::new(body.x + 2.0 * (w3 + gap), body.y, w3, h1), &tr("Gradient norm"));
        charts::line_chart(ui, p, &[Series { name: "‖g‖", values: &l.gnorm, color: t.palette[3] }], &x_of);
        let y2 = body.y + h1 + gap;
        let h2 = (body.h * 0.33).max(160.0);
        let w2 = (body.w - gap) / 2.0;
        let rows = l.layer_names.len();
        let names = &l.layer_names;
        let cols = l.cols;
        let steps_n = l.steps.len();
        let p = ui.panel(Rect::new(body.x, y2, w2, h2), &tr("Gradient norm per layer over time (log₁₀)"));
        if rows > 0 {
            let lab = Rect::new(p.x, p.y, 120.0, p.h);
            for (i, n) in names.iter().enumerate() {
                let rh = p.h / rows as f32;
                if rh >= 9.0 {
                    ui.label(Rect::new(lab.x, p.y + i as f32 * rh + (rh - 14.0) / 2.0, 116.0, 14.0), n, 10.5, Font::Regular, t.ink2);
                }
            }
            charts::heatmap(ui, Rect::new(p.x + 120.0, p.y, p.w - 120.0, p.h), &l.heat, rows, cols, false, &|r, c, v| format!("{} · ~step {}\nlog₁₀ ‖g‖ = {v:.2}", names.get(r).cloned().unwrap_or_default(), (c + 1) * steps_n / cols.max(1)));
        }
        let p = ui.panel(Rect::new(body.x + w2 + gap, y2, w2, h2), &tr("Update size ÷ weight size per layer (log₁₀)"));
        if rows > 0 {
            for (i, n) in names.iter().enumerate() {
                let rh = p.h / rows as f32;
                if rh >= 9.0 {
                    ui.label(Rect::new(p.x, p.y + i as f32 * rh + (rh - 14.0) / 2.0, 116.0, 14.0), n, 10.5, Font::Regular, t.ink2);
                }
            }
            charts::heatmap(ui, Rect::new(p.x + 120.0, p.y, p.w - 120.0, p.h), &l.ratio, rows, cols, false, &|r, c, v| format!("{} · ~step {}\nlog₁₀ ‖Δw‖/‖w‖ = {v:.2}", names.get(r).cloned().unwrap_or_default(), (c + 1) * steps_n / cols.max(1)));
        }
        let y3 = y2 + h2 + gap;
        let h3 = (body.bottom() - y3).max(120.0);
        let wa = (body.w - gap) * 0.42;
        let p = ui.panel(Rect::new(body.x, y3, wa, h3), &tr("Activations (mean, spread, share ≤ 0)"));
        if let Some(last) = l.steps.last() {
            let rh = 20.0;
            for (i, a) in last.acts.iter().enumerate().take(((p.h - 4.0) / rh) as usize) {
                let yy = p.y + i as f32 * rh;
                ui.label(Rect::new(p.x, yy, p.w * 0.4, rh), &a.name, 11.0, Font::Regular, t.ink2);
                ui.label(Rect::new(p.x + p.w * 0.4, yy, p.w * 0.35, rh), &format!("{:+.3} ± {:.3}", a.mean, a.std), 11.0, Font::Mono, t.ink);
                let bw = p.w * 0.22;
                let br = Rect::new(p.right() - bw, yy + 6.0, bw, 8.0);
                ui.canvas.fill_rect(br, t.track);
                ui.canvas.fill_rect(Rect::new(br.x, br.y, bw * a.zeros.clamp(0.0, 1.0), br.h), if a.zeros > 0.9 { t.critical } else { t.series });
            }
        }
        let side = Rect::new(body.x + wa + gap, y3, body.w - wa - gap, h3);
        let task = match &l.ready {
            Some(Msg::Ready { task, .. }) => Some(*task),
            _ => None,
        };
        if task == Some(Task::Language) {
            let p = ui.panel(side, &tr("Generations on fixed prompts, as training goes"));
            let rh = 19.0;
            let fit = ((p.h - 4.0) / rh) as usize;
            // Evenly spread evaluations from the first to the latest, so the change shows.
            let per = l.samples.first().map_or(1, |(_, t)| t.len().max(1));
            let rounds = (fit / per).max(1);
            let n = l.samples.len();
            let picks: Vec<usize> = if n <= rounds { (0..n).collect() } else { (0..rounds).map(|i| i * (n - 1) / (rounds - 1).max(1)).collect() };
            let lines: Vec<(usize, String)> = picks.iter().flat_map(|&k| l.samples[k].1.iter().map(move |x| (l.samples[k].0, x.replace('\n', "⏎")))).collect();
            for (i, (s, text)) in lines.iter().take(fit).enumerate() {
                let yy = p.y + i as f32 * rh;
                ui.label(Rect::new(p.x, yy, 70.0, rh), &format!("{s}"), 11.0, Font::Mono, t.muted);
                ui.label(Rect::new(p.x + 72.0, yy, p.w - 72.0, rh), text, 11.5, Font::Mono, t.ink);
            }
        } else if let Some(e) = l.evals.last().filter(|e| !e.confusion.is_empty()) {
            let p = ui.panel(side, &tr("Confusion matrix (validation): true class by row, prediction by column"));
            let k = e.confusion.len();
            let vals: Vec<f32> = e.confusion.iter().flat_map(|r| {
                let s = r.iter().sum::<u32>().max(1) as f32;
                r.iter().map(move |&v| v as f32 / s)
            }).collect();
            let labels = match &l.ready {
                Some(Msg::Ready { labels, .. }) => labels.clone(),
                _ => Vec::new(),
            };
            let conf = &e.confusion;
            let side = p.h.min(p.w * 0.7);
            charts::heatmap(ui, Rect::new(p.x, p.y, side, side), &vals, k, k, false, &|r, c, v| format!("{} → {}: {} ({:.0}%)", labels.get(r).cloned().unwrap_or_default(), labels.get(c).cloned().unwrap_or_default(), conf[r][c], v * 100.0));
            let mut yy = p.y;
            ui.label(Rect::new(p.x + side + 12.0, yy, p.w - side - 12.0, 18.0), &tr("Checkpoints"), 12.0, Font::Medium, t.ink2);
            yy += 22.0;
            for (s, path) in l.checkpoints.iter().rev().take(6) {
                ui.label(Rect::new(p.x + side + 12.0, yy, p.w - side - 12.0, 18.0), &format!("{s:>6} · {}", path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default()), 11.0, Font::Mono, t.ink);
                yy += 20.0;
            }
        }
        let _ = ctx;
    }

    fn draw_runs(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        if self.runs.is_none() {
            self.runs = Some(crate::results::load("train"));
        }
        let runs = self.runs.as_ref().unwrap();
        if runs.is_empty() {
            super::empty(ui, r, &tr("Runs"), &tr("No training runs yet."));
            return;
        }
        let lw = (r.w * 0.38).min(460.0);
        let p = ui.panel(Rect::new(r.x, r.y, lw, r.h), &tr("Pick two runs to compare"));
        let rh = 44.0;
        let mut toggle = None;
        let picked_now = &self.picked;
        ui.scroll(modeldive_ui::id("train-runs-list"), p, |ui, a| {
            let rw = (a.w - 6.0).max(80.0);
            for (pos, (i, rec)) in runs.iter().enumerate().rev().enumerate() {
                let ry = a.y + pos as f32 * rh;
                let row = Rect::new(a.x, ry, rw, rh - 4.0);
                if ry + rh >= p.y && ry <= p.bottom() {
                    let on = picked_now.contains(&i);
                    if on {
                        ui.canvas.fill_round_rect(row, 6.0, t.wash);
                    }
                    let acc = rec.metric("accuracy").map(|a| format!(" · {:.1}%", a * 100.0)).unwrap_or_default();
                    ui.label(Rect::new(row.x + 8.0, row.y + 2.0, row.w - 16.0, 18.0), &rec.title, 12.0, Font::Medium, t.ink);
                    ui.label(Rect::new(row.x + 8.0, row.y + 20.0, row.w - 16.0, 16.0), &format!("{} · val {:.4}{acc} · {} steps", rec.when, rec.metric("val_loss").unwrap_or(f64::NAN), rec.metric("steps").unwrap_or(0.0)), 10.5, Font::Regular, t.muted);
                    if act::button(ui, "compare", row, "", ButtonKind::Ghost) {
                        toggle = Some(i);
                    }
                }
            }
            runs.len() as f32 * rh
        });
        if let Some(i) = toggle {
            if let Some(k) = self.picked.iter().position(|&p| p == i) {
                self.picked.remove(k);
            } else {
                self.picked.push(i);
                if self.picked.len() > 2 {
                    self.picked.remove(0);
                }
            }
        }
        let right = Rect::new(r.x + lw + 16.0, r.y, r.w - lw - 16.0, r.h);
        let picked: Vec<&crate::results::Record> = self.picked.iter().filter_map(|&i| runs.get(i)).collect();
        if picked.is_empty() {
            return;
        }
        let curves: Vec<Vec<f32>> = picked
            .iter()
            .map(|rec| rec.detail.get("loss").and_then(Json::as_array).map(|a| a.iter().filter_map(|p| p.as_array().and_then(|p| p.get(1)).and_then(Json::as_f64)).map(|v| v as f32).collect()).unwrap_or_default())
            .collect();
        let names: Vec<String> = picked.iter().map(|r| r.title.clone()).collect();
        let series: Vec<Series> = curves.iter().zip(&names).enumerate().map(|(i, (c, n))| Series { name: n, values: c, color: t.palette[i] }).collect();
        let p = ui.panel(Rect::new(right.x, right.y, right.w, right.h * 0.62), &tr("Loss"));
        for (i, n) in names.iter().enumerate() {
            let yy = p.y + i as f32 * 18.0;
            ui.canvas.fill_rect(Rect::new(p.x + 50.0, yy + 5.0, 10.0, 10.0), t.palette[i]);
            ui.label(Rect::new(p.x + 66.0, yy, p.w - 70.0, 18.0), n, 11.5, Font::Regular, t.ink2);
        }
        let top = names.len() as f32 * 18.0 + 4.0;
        charts::line_chart(ui, Rect::new(p.x, p.y + top, p.w, p.h - top), &series, &|i| format!("{i}"));
        let p = ui.panel(Rect::new(right.x, right.y + right.h * 0.62 + 14.0, right.w, right.h * 0.38 - 14.0), &tr("Runs"));
        let rows: Vec<(String, String)> = if picked.len() == 2 {
            crate::results::compare(picked[0], picked[1]).into_iter().map(|(k, a, b, d)| (k, format!("{a:.4}  →  {b:.4}   ({d:+.4})"))).collect()
        } else {
            picked[0].metrics.iter().map(|(k, v)| (k.clone(), format!("{v:.4}"))).collect()
        };
        super::pairs(ui, p, &rows);
    }
}

impl Train {
    fn as_pipeline(&self, ctx: &Ctx) -> crate::pipeline::Pipeline {
        let model = ctx.model.as_ref().map(|m| m.path.to_string_lossy().to_string()).unwrap_or_default();
        if self.tab == 3 {
            return crate::pipeline::recipes::finetune(&model, &self.ft.dataset, &self.ft.recipe());
        }
        let preset = if self.source < train_job::PRESETS.len() { train_job::PRESETS[self.source] } else { "open" };
        crate::pipeline::recipes::train(&model, &self.dataset, preset, &self.recipe_json())
    }
}

impl View for Train {
    /// The run recorded while it formed, as curves in the headset (6p).
    fn scene(&self, _ctx: &Ctx) -> Option<crate::xr::scene::Scene> {
        crate::recordings::view_scene(self.name())
    }
    fn name(&self) -> &'static str {
        mark("Train")
    }
    fn group(&self) -> &'static str {
        mark("Train")
    }
    fn hint(&self) -> &'static str {
        mark("Train a network or fine-tune a small language model on a dataset, and watch it learn")
    }
    fn section(&self) -> Section {
        Section::Train
    }
    fn applies(&self, _kind: ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        (self.running() && !self.snapshot_hold()) || self.estimate.as_ref().is_some_and(|j| !j_done(j)) || (self.ft.busy() && !self.snapshot_hold())
    }
    fn snapshot_hold(&self) -> bool {
        std::env::var_os("MODELDIVE_TRAIN_NOTBUSY").is_some() || (self.pause_at.is_some() && self.paused()) || (self.ft.pause_at.is_some() && self.ft.paused())
    }
    fn reset(&mut self) {
        self.control.pause.store(false, Ordering::Relaxed);
        self.control.stop.store(true, Ordering::Relaxed);
        self.control = Arc::new(Control::default());
        self.estimate = None;
        self.estimate_key.clear();
        self.stream = None;
        self.live = Live::default();
        self.started_at = None;
        self.ft.reset();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let l = &self.live;
        let mut c = format!("Train view, {} tab. Recipe: {}; dataset {}.", TAB_IDS[self.tab.min(3)], self.recipe_json().to_compact(), self.dataset);
        if let Some(s) = l.steps.last() {
            c.push_str(&format!(" Run {}: step {}, loss {:.4}, lr {:.2e}, grad norm {:.3}.", self.plan_label, s.step, s.loss, s.lr, s.grad_norm));
        }
        if let Some(e) = l.evals.last() {
            c.push_str(&format!(" Validation loss {:.4}{}.", e.loss, e.accuracy.map(|a| format!(", accuracy {:.1}%", a * 100.0)).unwrap_or_default()));
        }
        if self.tab == 3 {
            c.push_str(&format!(" Fine-tune: {}.", self.ft.data().to_compact().chars().take(1500).collect::<String>()));
        }
        c
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let l = &self.live;
        let total = match &l.ready {
            Some(Msg::Ready { total_steps, .. }) => *total_steps,
            _ => 0,
        };
        obj! {
            "tab" => TAB_IDS[self.tab.min(3)], "recipe" => self.recipe_json(), "dataset" => self.dataset.as_str(),
            "model" => if self.source < train_job::PRESETS.len() { train_job::PRESETS[self.source] } else if self.source == train_job::PRESETS.len() { "open" } else if self.source == train_job::PRESETS.len() + 2 { "design" } else { "resume" },
            "running" => self.running(), "paused" => self.paused(), "step" => l.steps.last().map_or(0, |s| s.step), "total_steps" => total,
            "loss" => l.steps.last().map_or(Json::Null, |s| Json::from(s.loss as f64)),
            "val_loss" => l.evals.last().map_or(Json::Null, |e| Json::from(e.loss as f64)),
            "accuracy" => l.evals.last().and_then(|e| e.accuracy).map_or(Json::Null, |a| Json::from(a as f64)),
            "confusion" => l.evals.last().filter(|e| !e.confusion.is_empty()).map_or(Json::Null, |e| Json::Array(e.confusion.iter().map(|r| Json::Array(r.iter().map(|v| Json::from(*v)).collect())).collect())),
            "samples" => Json::Array(l.samples.iter().map(|(s, t)| obj! { "step" => *s, "texts" => Json::Array(t.iter().map(|x| Json::from(x.as_str())).collect()) }).collect()),
            "checkpoints" => Json::Array(l.checkpoints.iter().map(|(s, p)| obj! { "step" => *s, "path" => p.to_string_lossy().to_string() }).collect()),
            "error" => l.failed.clone().map_or(Json::Null, Json::from),
            "estimate" => self.estimate.as_ref().and_then(j_ok).unwrap_or(Json::Null),
            "finetune" => self.ft.data(),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let res = t("object", "tab, recipe, dataset, model, running, paused, step, total_steps, loss, val_loss, accuracy, samples [{step, texts}], checkpoints [{step, path}], estimate, error.");
        vec![
            ActionSpec::new("open_in_canvas", mark("Open in canvas"), "Turn the current recipe into a pipeline of blocks on Build → Canvas, with the open model as a Parameter block.").returns("data", crate::catalog::spec::t("object", "The view's state.")),
            ActionSpec::new("tab", mark("Show a Train tab"), "Switch the Train view to recipe, training (the live run) or runs (compare past runs).").choice("tab", "The tab.", &TAB_IDS).req().returns("data", res.clone()),
            ActionSpec::new("recipe", mark("Set the training recipe"), "Set what to train and how: model (mlp, cnn, lstm, gru, decoder, or open = full fine-tune of the open Llama-family model), dataset (a file from the Datasets tab: Parquet/CSV/JSONL with a picture or numeric columns and a label, or text), optimizer (adamw, adam, sgd, lion), schedule (cosine, linear, constant), lr, warmup, batch, epochs, accumulation, clip, weight_decay, momentum, seed, max_steps, seq_len, rows, resume (a checkpoint).")
                .str("model", "mlp, cnn, lstm, gru, decoder or open.").path("dataset", "Dataset file.").choice("optimizer", "Optimiser.", &OPTIMISERS).choice("schedule", "Learning-rate schedule after warm-up.", &SCHEDULES)
                .num("lr", "Peak learning rate.").int("warmup", "Warm-up steps.").int("batch", "Examples per micro-batch.").int("epochs", "Passes over the training split.").int("accumulation", "Micro-batches per optimiser step.")
                .num("clip", "Global gradient-norm clip (0 = off).").num("weight_decay", "Weight decay.").num("momentum", "SGD momentum (Nesterov when > 0).").int("seed", "Seed for the data order and initial weights.")
                .int("max_steps", "Stop after this many optimiser steps.").int("seq_len", "Tokens per window for text.").int("rows", "Rows to read from the dataset.").path("resume", "A checkpoint to continue.").any("spec", "A network designed in Build → Design: {\"decoder\": Llama config} or {\"input\": shape, \"layers\": [engine layers]} (view.design.train sends it).").str("design_name", "Name shown for the designed network.")
                .returns("data", res.clone()),
            ActionSpec::new("estimate", mark("Estimate the run"), "Probe one training step with the recipe: parameters, memory (weights, gradients, optimiser state, activations), time per step and for the whole run.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("start", mark("Start training"), "Start the run with the current recipe (cancellable, one model job at a time, memory-guarded). The run is recorded in the results store when it ends.").long().returns("data", res.clone()),
            ActionSpec::new("pause", mark("Pause training"), "Pause the running training after the current micro-batch.").returns("data", res.clone()),
            ActionSpec::new("resume", mark("Resume training"), "Continue a paused training run.").returns("data", res.clone()),
            ActionSpec::new("stop", mark("Stop training"), "Stop the run; a checkpoint of the weights and optimiser state is written.").returns("data", res.clone()),
            ActionSpec::new("compare", mark("Compare two runs"), "Show two recorded training runs side by side (loss curves and metrics). Indices count from the oldest run (0).").int("a", "First run index.").req().int("b", "Second run index.").returns("data", res.clone()),
            ActionSpec::new("finetune", mark("Set the fine-tuning recipe"), "Set up a fine-tune of the open language model (Fine-tune tab): method (lora, qlora = LoRA on a quantised GGUF base, dpo, simpo, orpo, or full = the Recipe tab's full fine-tune), dataset (JSON/JSONL rows: messages / conversations, prompt + completion, instruction + output (Alpaca), text, or prompt + chosen + rejected for preference methods), r, lora_alpha, lora_dropout, target_modules (q_proj k_proj v_proj o_proj gate_proj up_proj down_proj), use_rslora, lr, steps, accum, seq_len, beta (DPO β / ORPO λ / SimPO β), checkpointing, prompts (eval prompts answered by base and tuned).")
                .choice("method", "Fine-tuning method.", &["lora", "qlora", "dpo", "simpo", "orpo", "full"]).path("dataset", "Dataset file.").int("r", "LoRA rank.").num("lora_alpha", "LoRA alpha (scale α/r, or α/√r with rsLoRA).")
                .num("lora_dropout", "Dropout on the adapter input.").str("target_modules", "Comma-separated module names (or all-linear).").bool("use_rslora", "Rank-stabilised scaling α/√r.").num("lr", "Peak learning rate.")
                .int("steps", "Optimiser steps.").int("accum", "Sequences per optimiser step (gradient accumulation).").int("seq_len", "Longest sequence in tokens (longer rows are cut).").num("beta", "DPO β, SimPO β or ORPO λ.")
                .bool("checkpointing", "Activation checkpointing per block (recompute in the backward pass).").str("prompts", "Eval prompts separated by |.").returns("data", res.clone()),
            ActionSpec::new("ft_estimate", mark("Estimate the fine-tune"), "Probe one fine-tuning step: base weight memory, adapter parameters, gradients and optimiser state for the adapters only, activations with and without checkpointing, time per step and for the run.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("ft_start", mark("Start fine-tuning"), "Start the fine-tune of the open model (one model job at a time, refused above 60% of RAM). Writes a PEFT adapter folder (adapter_config.json + adapter_model.safetensors) and checkpoints.").long().returns("data", res.clone()),
            ActionSpec::new("ft_pause", mark("Pause fine-tuning"), "Pause (pause=true) or continue (pause=false) the running fine-tune.").bool("pause", "Pause or continue.").returns("data", res.clone()),
            ActionSpec::new("ft_stop", mark("Stop fine-tuning"), "Stop the fine-tune; the adapter so far is saved.").returns("data", res.clone()),
            ActionSpec::new("ft_chat", mark("Chat with the adapter"), "Hot-swap the run's adapter (or a PEFT adapter folder) into the loaded model, without reloading it, and open Chat. adapter=none removes it.").path("adapter", "A PEFT adapter folder, or none.").returns("data", res.clone()),
            ActionSpec::new("ft_compare", mark("Compare base and tuned"), "Answer the eval prompts with the base model and with the adapter, side by side.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("ft_export", mark("Export the fine-tuned model"), "Merge the adapter into the base model (safetensors, Convert's LoRA merge), and optionally write a GGUF of it.").choice("gguf", "GGUF preset, or none.", &["none", "Q8_0", "Q6_K", "Q4_K_M", "F16"]).long().returns("data", res.clone()),
            ActionSpec::new("read", mark("Read the Train state"), "The Train view's recipe, live run state, samples, checkpoints and estimate, as data.").read_only().returns("data", res),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "open_in_canvas" => {
                ctx.to_canvas = Some(self.as_pipeline(ctx));
                ctx.open_in("Canvas", crate::workspace::Target::new());
                Some("opened on the canvas".into())
            }
            "tab" => {
                self.tab = TAB_IDS.iter().position(|x| Some(*x) == args.get("tab").and_then(Json::as_str))?;
                Some(TAB_IDS[self.tab].into())
            }
            "recipe" => {
                self.set_recipe(args);
                Some("recipe set".into())
            }
            "estimate" => Some(match self.start_estimate(ctx) {
                Ok(()) => "estimating".into(),
                Err(e) => e,
            }),
            "start" => Some(self.start(ctx).unwrap_or_else(|e| e)),
            "pause" => {
                self.control.pause.store(true, Ordering::Relaxed);
                Some("paused".into())
            }
            "resume" => {
                self.control.pause.store(false, Ordering::Relaxed);
                self.pause_at = None;
                Some("resumed".into())
            }
            "stop" => {
                self.control.pause.store(false, Ordering::Relaxed);
                self.control.stop.store(true, Ordering::Relaxed);
                Some("stopping".into())
            }
            "compare" => {
                let a = args.get("a").and_then(Json::as_i64).filter(|&v| v >= 0)? as usize;
                let b = args.get("b").and_then(Json::as_i64).filter(|&v| v >= 0).map(|v| v as usize);
                self.picked = std::iter::once(a).chain(b).collect();
                self.runs = None;
                self.tab = 2;
                Some("comparing".into())
            }
            "finetune" => {
                self.ft.set(args);
                if self.ft.wants_full() {
                    self.source = train_job::PRESETS.len();
                    self.tab = 0;
                } else {
                    self.tab = 3;
                }
                Some("fine-tune recipe set".into())
            }
            "ft_estimate" => {
                self.tab = 3;
                Some(self.ft.start_estimate(ctx).map(|_| "estimating".to_string()).unwrap_or_else(|e| e))
            }
            "ft_start" => {
                self.tab = 3;
                Some(self.ft.start(ctx).unwrap_or_else(|e| e))
            }
            "ft_pause" => {
                self.ft.pause(args.get("pause").and_then(Json::as_bool).unwrap_or(true));
                Some(if self.ft.paused() { "paused" } else { "running" }.into())
            }
            "ft_stop" => {
                self.ft.stop();
                Some("stopping".into())
            }
            "ft_chat" => {
                if args.get("adapter").and_then(Json::as_str) == Some("none") {
                    crate::finetune_job::hot_swap(&ctx.model.as_mut()?.engine()?.model, Path::new(""), None).ok()?;
                    *crate::finetune_job::ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    return Some("adapter removed".into());
                }
                if let Some(p) = args.get("adapter").and_then(Json::as_str) {
                    self.ft.set_adapter(PathBuf::from(p));
                }
                Some(self.ft.open_chat(ctx).unwrap_or_else(|e| e))
            }
            "ft_compare" => {
                self.tab = 3;
                Some(self.ft.start_compare(ctx).map(|_| "comparing".to_string()).unwrap_or_else(|e| e))
            }
            "ft_export" => {
                let g = args.get("gguf").and_then(Json::as_str).filter(|g| *g != "none").map(String::from);
                Some(self.ft.start_export(ctx, g).map(|_| "exporting".to_string()).unwrap_or_else(|e| e))
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        if let Some(j) = self.estimate.as_mut() {
            j.running();
        }
        if !self.auto_done && self.tab != 3 && std::env::var_os("MODELDIVE_AUTOSTART").is_some() && !self.dataset.is_empty() {
            self.auto_done = true;
            if std::env::var_os("MODELDIVE_TRAIN_ESTIMATE").is_some() {
                let _ = self.start_estimate(ctx);
            } else if let Err(e) = self.start(ctx) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        let (body, canvas_click) = crate::components::header::header_bound(ui, r, &tr("Train"), &tr(self.hint()), &[tr("Open in canvas")], &["open_in_canvas"]);
        if canvas_click == Some(0) {
            self.act(ctx, "open_in_canvas", &Json::object());
        }
        let words: Vec<String> = TABS.iter().map(|t| tr(t)).collect();
        let names: Vec<&str> = words.iter().map(String::as_str).collect();
        if let Some(k) = act::tabs(ui, "tab", Rect::new(body.x, body.y, body.w.min(420.0), 30.0), &names, self.tab) {
            self.tab = k;
        }
        let area = Rect::new(body.x, body.y + 44.0, body.w, (r.bottom() - body.y - 52.0).max(240.0));
        match self.tab {
            0 => self.draw_recipe(ui, ctx, area),
            1 => self.draw_training(ui, ctx, area),
            2 => self.draw_runs(ui, area),
            _ => {
                let was_full = self.ft.wants_full();
                self.ft.draw(ui, ctx, area);
                if !was_full && self.ft.wants_full() && finetunable(ctx).is_some() {
                    self.source = train_job::PRESETS.len();
                    self.tab = 0;
                }
            }
        }
    }
}

fn j_done(j: &Job<Json>) -> bool {
    j.result.is_some()
}

fn j_ok(j: &Job<Json>) -> Option<Json> {
    match &j.result {
        Some(Ok(v)) => Some(v.clone()),
        _ => None,
    }
}

fn secs_text(v: f64) -> String {
    if v < 90.0 {
        format!("{v:.1} s")
    } else if v < 5400.0 {
        format!("{:.1} min", v / 60.0)
    } else {
        format!("{:.1} h", v / 3600.0)
    }
}
