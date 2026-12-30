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
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{stat, ActionSpec, Section, View};
use crate::components::{act, pill_width, small_pill};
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
    /// Pending OS file picker target: 1 = Recipe dataset, 2 = Recipe checkpoint, 3 = Fine-tune dataset.
    pick_target: Option<u8>,
    /// The column to predict; empty = the guess.
    label: String,
    /// A tokenizer to learn text with (Design's), as a folder or its tokenizer.json; empty = the
    /// model's own, or plain bytes.
    tokenizer: String,
    /// What the chosen dataset has, and the path it was read from.
    columns: Option<Job<train_job::Columns>>,
    columns_of: String,
    /// The recipe values and the network as last proposed: replaced for another dataset only
    /// while nobody has changed them.
    proposed: Vec<String>,
    proposed_source: Option<usize>,
    /// The trained file a save dialog is open for.
    saving: Option<PathBuf>,
}

/// The losses a kept run went through.
fn losses(rec: &crate::results::Record) -> Vec<f32> {
    rec.detail.get("loss").and_then(Json::as_array).map(|a| a.iter().filter_map(|p| p.as_array().and_then(|p| p.get(1)).and_then(Json::as_f64)).map(|v| v as f32).collect()).unwrap_or_default()
}

/// What can be done with a finished run's model.
const USES: [&str; 5] = ["open", "chat", "try", "export", "again"];

/// Buttons in a row that go on below when the width is used up. Returns the pressed one and the height.
fn button_row(ui: &mut Ui, r: Rect, buttons: &[(&'static str, String)]) -> (Option<&'static str>, f32) {
    let (mut x, mut y, mut hit) = (0.0, r.y, None);
    for (i, (what, label)) in buttons.iter().enumerate() {
        let w = (ui.button_width(label) + 6.0).min(r.w);
        if x > 0.0 && x + w > r.w {
            (x, y) = (0.0, y + 40.0);
        }
        if act::button(ui, "use_result", ui.at(r, x, w, y, 32.0), label, if i == 0 { ButtonKind::Primary } else { ButtonKind::Normal }) {
            hit = Some(*what);
        }
        x += w + 8.0;
    }
    (hit, y + 32.0 - r.y)
}

/// The end of a run: how good it is, where it is, and what to do next.
fn draw_result(ui: &mut Ui, r: Rect, l: &Live, language: bool, chosen: &mut Option<&'static str>) -> f32 {
    let t = ui.theme.clone();
    let green = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
    let Some((_, path)) = l.checkpoints.last() else { return 0.0 };
    let mut buttons: Vec<(&'static str, String)> = if language { vec![("chat", tr("Chat with it"))] } else { vec![("try", tr("Try it on data"))] };
    buttons.extend([("open", tr("Open this model")), ("export", tr("Export")), ("again", tr("Train again"))]);
    let regress = matches!(&l.ready, Some(Msg::Ready { task: Task::Regress, .. }));
    let score = l.evals.last().map(|e| match e.accuracy {
        Some(a) if !language => trf("On rows it never saw, {} of its answers are right.", &[&format!("{:.1}%", a * 100.0)]),
        _ if language => trf("Validation loss {}: on average it gives the right next token a chance of {}.", &[&format!("{:.3}", e.loss), &format!("{:.1}%", (-e.loss).exp() * 100.0)]),
        _ if regress => trf("Validation loss {} (0 is perfect; 1 is no better than always answering the average).", &[&format!("{:.3}", e.loss)]),
        _ => trf("Validation loss {}", &[&format!("{:.3}", e.loss)]),
    });
    let key = id("train-result-height");
    let known = ui.state.floats.get(&key).copied().unwrap_or(128.0);
    let card = Rect::new(r.x, r.y, r.w, known);
    ui.canvas.fill_round_rect(card, 10.0, t.surface.mix(green, if t.dark { 0.10 } else { 0.05 }));
    ui.canvas.stroke_round_rect(card, 10.0, 1.0, green.with_alpha(0.5));
    let mut inner = card.pad(16.0, 12.0, 16.0, 12.0);
    // The way the loss came down fills the trailing half; the answers stand before the words.
    if card.w >= 620.0 {
        let half = (inner.w * 0.44).min(560.0);
        let hill = ui.at(inner, inner.w - half, half, inner.y, inner.h.max(100.0));
        let low = match l.evals.last() {
            Some(e) => trf("Validation loss {}", &[&format!("{:.3}", e.loss)]),
            None => format!("{} {:.3}", tr("Loss"), l.steps.last().map_or(0.0, |s| s.loss)),
        };
        super::train_draw::descent(ui, hill, &l.loss, &l.val, &low);
        inner = ui.at(inner, 0.0, inner.w - half - 24.0, inner.y, inner.h);
        if let (Some(a), false) = (l.evals.last().and_then(|e| e.accuracy), language) {
            let side = inner.h.clamp(96.0, 128.0);
            super::train_draw::answers(ui, ui.at(inner, 0.0, side, inner.y, side), a, green);
            inner = ui.at(inner, side + 18.0, inner.w - side - 18.0, inner.y, inner.h);
        }
    }
    let inner = inner;
    let mut y = inner.y;
    ui.label(ui.at(inner, 0.0, inner.w, y, 20.0), &tr("Your model is ready"), 14.5, Font::Bold, t.ink);
    y += 22.0;
    if let Some(s) = score {
        y += ui.paragraph(Rect::new(inner.x, y, inner.w, 20.0), &s, 12.5, Font::Regular, t.ink2) + 2.0;
    }
    // The file's name; where it is stands on hover.
    let file = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let line = ui.at(inner, 0.0, inner.w, y, 18.0);
    ui.label(line, &trf("Saved in {}", &[&file]), 11.0, Font::Regular, t.muted);
    ui.tooltip(line, path.display().to_string());
    y += 26.0;
    let (hit, h) = button_row(ui, Rect::new(inner.x, y, inner.w, 32.0), &buttons);
    *chosen = hit.or(*chosen);
    let height = (y + h + 12.0 - card.y).max(if card.w >= 620.0 { 140.0 } else { 0.0 });
    ui.state.floats.insert(key, height);
    height + 14.0
}

/// A run that failed: the whole reason, and the way back.
fn draw_failed(ui: &mut Ui, r: Rect, why: &str, chosen: &mut Option<&'static str>) -> f32 {
    let t = ui.theme.clone();
    let mut y = r.y;
    ui.label(ui.at(r, 0.0, r.w, y, 20.0), &tr("The run did not finish"), 14.0, Font::Bold, t.critical);
    y += 24.0;
    y += ui.paragraph(Rect::new(r.x, y, r.w, 20.0), why, 12.5, Font::Regular, t.ink2) + 10.0;
    let (hit, h) = button_row(ui, Rect::new(r.x, y, r.w, 32.0), &[("again", tr("Back to the recipe"))]);
    *chosen = hit.or(*chosen);
    y + h + 16.0 - r.y
}

const DEFAULTS: [&str; 11] = ["0.001", "20", "64", "1", "1", "1.0", "0.01", "0.9", "0", "", "64"];

/// A recipe that fits a kind of data: the network, and the values that differ from `DEFAULTS`.
fn proposal(c: &train_job::Columns) -> (usize, Vec<String>) {
    let mut f: Vec<String> = DEFAULTS.iter().map(|s| s.to_string()).collect();
    let mut set = |k: &str, v: &str| {
        if let Some(i) = FIELDS.iter().position(|(n, _)| *n == k) {
            f[i] = v.into();
        }
    };
    let source = if c.text {
        [("lr", "0.003"), ("batch", "16"), ("epochs", "8"), ("max_steps", "400"), ("seq_len", "128"), ("warmup", "20")].iter().for_each(|(k, v)| set(k, v));
        4
    } else {
        if c.small {
            // A few hundred rows are over in five steps: go through them many times.
            [("lr", "0.01"), ("batch", "16"), ("epochs", "40"), ("warmup", "10")].iter().for_each(|(k, v)| set(k, v));
        }
        usize::from(c.pictures)
    };
    (source, f)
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
            fields: DEFAULTS.iter().map(|s| s.to_string()).collect(),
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
            pick_target: None,
            label: String::new(),
            tokenizer: String::new(),
            columns: None,
            columns_of: String::new(),
            proposed: DEFAULTS.iter().map(|s| s.to_string()).collect(),
            proposed_source: Some(0),
            saving: None,
        };
        if let Some(p) = env("MODELDIVE_TRAIN_PRESET") {
            t.source = train_job::PRESETS.iter().position(|x| *x == p).unwrap_or(0);
            t.proposed_source = None;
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

/// Why `v` cannot be the value of the recipe's `key`, in words for the person.
fn problem(key: &str, label: &str, v: &str) -> Option<String> {
    use modeldive_engine::train::keys;
    keys::want(&keys::RUN, key).and_then(|w| problem_with(w, key, label, v))
}

pub(super) fn problem_with(want: modeldive_engine::train::keys::Want, key: &str, label: &str, v: &str) -> Option<String> {
    use modeldive_engine::train::keys::{self, Want};
    let json = v.parse::<f64>().map_or(Json::from(v), |x| if x.fract() == 0.0 && x.abs() < 1e15 { Json::from(x as i64) } else { Json::from(x) });
    keys::wrong(key, &json, want)?;
    Some(match want {
        Want::Above0(hi) => trf("{}: write a number above 0 and at most {}", &[&label, &hi]),
        Want::Num(lo, hi) => trf("{}: write a number from {} to {}", &[&label, &lo, &hi]),
        Want::Whole(lo) => trf("{}: write a whole number, {} or more", &[&label, &lo]),
        _ => trf("{}: this value cannot be used", &[&label]),
    })
}

/// Open a trained model and go to a view with it, carrying an input file along.
pub(super) fn open_trained(ctx: &mut Ctx, path: &Path, view: &str, file: Option<&str>) {
    let ws = crate::workspace::Workspace { file: file.map(String::from), dataset: file.map(String::from), ..Default::default() };
    crate::notes::set_after_open(&path.to_string_lossy(), view, ws);
    ctx.opening = Some(crate::open(path.to_path_buf()));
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
            if let Some(v) = a.get(k).filter(|v| !v.is_null()) {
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
                self.proposed_source = None;
            }
        }
        if let Some(p) = a.get("model").and_then(Json::as_str) {
            self.proposed_source = None;
            if let Some(i) = train_job::PRESETS.iter().position(|x| *x == p) {
                self.source = i;
            } else if p == "open" {
                self.source = train_job::PRESETS.len();
            }
        }
        if let Some(d) = a.get("dataset").and_then(Json::as_str) {
            self.dataset = d.to_string();
        }
        if let Some(l) = a.get("label").and_then(Json::as_str) {
            self.label = l.trim().to_string();
        }
        if let Some(t) = a.get("tokenizer").and_then(Json::as_str) {
            self.tokenizer = t.trim().to_string();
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
        for (k, v) in [("label", &self.label), ("tokenizer", &self.tokenizer)] {
            if !v.is_empty() {
                j.insert(k, v.as_str());
            }
        }
        if self.optimiser == 2 && field_f(&self.fields[7]).is_some_and(|m| m > 0.0) {
            j.insert("nesterov", true);
        }
        j
    }

    /// Look at a newly chosen dataset: its columns, and a recipe that suits it.
    fn meet_dataset(&mut self) {
        let path = self.dataset.trim().to_string();
        if path != self.columns_of {
            let p = PathBuf::from(&path);
            self.columns = p.is_file().then(|| Job::spawn(move |_| train_job::look_at(&p).map_err(|e| e.to_string())));
            self.columns_of = path;
        }
        let Some(c) = self.columns.as_mut().and_then(|j| if j.running() { None } else { j.done() }).and_then(|r| r.as_ref().ok()) else { return };
        if !self.label.is_empty() && !c.names.contains(&self.label) {
            self.label.clear();
        }
        let (source, fields) = proposal(c);
        // A value somebody typed stays; the others follow the data.
        for i in 0..FIELDS.len() {
            if self.fields[i] == self.proposed[i] {
                self.fields[i] = fields[i].clone();
            }
        }
        self.proposed = fields;
        if self.proposed_source == Some(self.source) {
            self.source = source;
            self.proposed_source = Some(source);
        }
    }

    /// What is wrong with a value of the recipe, in words.
    fn field_problem(&self, i: usize) -> Option<String> {
        let (key, label) = FIELDS[i];
        let v = self.fields[i].trim();
        let may_be_empty = !matches!(key, "lr" | "batch" | "epochs");
        if v.is_empty() && may_be_empty {
            return None;
        }
        // Momentum belongs to SGD, tokens per window to text.
        if key == "momentum" && self.optimiser != 2 {
            return None;
        }
        problem(key, &tr(label), v)
    }

    /// Why the run cannot start as it stands.
    fn blocked(&self) -> Option<String> {
        if self.dataset.trim().is_empty() {
            return Some(tr("Choose a dataset (open one in Datasets, or type its path)."));
        }
        if !Path::new(self.dataset.trim()).exists() {
            return Some(trf("There is no file at {}", &[&self.dataset.trim()]));
        }
        if let Some(e) = (0..FIELDS.len()).find_map(|i| self.field_problem(i)).or_else(|| problem("rows", &tr("Rows to read"), self.rows.trim())) {
            return Some(e);
        }
        if self.source == train_job::PRESETS.len() + 1 && !Path::new(self.resume.trim()).is_file() {
            return Some(tr("Choose the checkpoint to continue from (a step-….safetensors file)."));
        }
        match self.columns.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Err(e)) => Some(e.clone()),
            Some(Ok(c)) if self.label.is_empty() && c.label.is_none() && !c.text => Some(trf("Choose the column to predict. The columns are: {}", &[&c.names.join(", ")])),
            _ => None,
        }
    }

    fn plan(&self, ctx: &Ctx) -> Result<Plan, String> {
        if let Some(why) = self.blocked() {
            return Err(why);
        }
        let n = train_job::PRESETS.len();
        let source = if self.source < n {
            Source::Preset(train_job::PRESETS[self.source].to_string())
        } else if self.source == n + 2 && self.designed.is_some() {
            Source::Spec(self.designed.as_ref().map(|d| d.1.clone()).unwrap_or_default())
        } else if self.source == n {
            Source::Weights(finetunable(ctx).ok_or_else(|| tr("The open model cannot be fine-tuned here (Llama-family folders only)."))?)
        } else {
            Source::Resume(PathBuf::from(self.resume.trim()))
        };
        let recipe = self.recipe_json();
        let mut data = DataOpts::from_json(Path::new(self.dataset.trim()), &recipe);
        if data.label.is_none() {
            // The one that is shown, not another guess from more rows.
            data.label = self.columns.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).filter(|c| !c.text).and_then(|c| c.label.clone());
        }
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
        // A start right after the dataset was named must not run ahead of the look at it.
        self.meet_dataset();
        for _ in 0..200 {
            if !self.columns.as_mut().is_some_and(|j| j.running()) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        self.meet_dataset();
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
        Ok(trf("Training {} started", &[&self.plan_label]))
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
                let rec = train_job::record(&self.plan_label, &model, &self.live.steps, &self.live.evals, secs, &self.recipe_json(), obj! { "dataset" => self.dataset.as_str(), "checkpoint" => self.live.checkpoints.last().map(|(_, p)| p.to_string_lossy().to_string()).unwrap_or_default() });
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
        self.meet_dataset();
        let t = ui.theme.clone();
        let accent = if t.dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) };
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        let advanced = ctx.settings.is_advanced();
        let lw_panel = (r.w * 0.46).clamp(300.0, 520.0).min((r.w - 220.0).max(240.0));
        let (left, right) = if ui.state.rtl {
            let (l, rest) = r.take_right(lw_panel);
            (l, Rect::new(rest.x, rest.y, (rest.w - 16.0).max(180.0), rest.h))
        } else {
            let (l, rest) = r.take_left(lw_panel);
            (l, Rect::new(rest.x + 16.0, rest.y, (rest.w - 16.0).max(180.0), rest.h))
        };

        // ================= LEFT: Scratch Network & Recipe Builder =================
        let inner_box = ui.panel(left, &tr("What to train, and how"));
        ui.scroll(id("train-recipe-scroll"), inner_box, |ui, inner| {
            // Room for the scroll bar beside the fields.
            let inner = ui.at(inner, 0.0, inner.w - 10.0, inner.y, inner.h);
            let mut y = inner.y;
            let lw = if inner.w < 340.0 { 96.0 } else { 124.0 };
            let row = |ui: &mut Ui, y: f32, label: &str| ui.label(ui.at(inner, 0.0, lw, y + 6.0, 20.0), label, 12.0, Font::Regular, t.muted);

            // 1) Quick 1-click starter architecture chips.
            ui.label(ui.at(inner, 0.0, inner.w, y, 18.0), &tr("Starter architectures"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            const QUICK_ARCHS: [(&str, &str); 5] = [
                ("MLP", "Tabular & vectors"),
                ("CNN", "Images & grids"),
                ("LSTM", "Sequences & time"),
                ("GRU", "Fast recurrent"),
                ("Decoder", "2-layer mini-LLM"),
            ];
            let chip_ws: Vec<f32> = QUICK_ARCHS.iter().map(|(lbl, _)| pill_width(ui, lbl)).collect();
            let chip_tot: f32 = chip_ws.iter().sum::<f32>() + (QUICK_ARCHS.len().saturating_sub(1)) as f32 * 6.0;
            let mut pick_arch = None;
            crate::components::hstrip(ui, id("train-arch-pills"), Rect::new(inner.x, y, inner.w, 26.0), chip_tot, t.surface, |ui, sr, sx| {
                let mut px = 0.0f32;
                for (i, (&(lbl, tip), &w)) in QUICK_ARCHS.iter().zip(&chip_ws).enumerate() {
                    if small_pill(ui, ui.at(sr, px - sx, w, sr.y + 1.0, 24.0), lbl, self.source == i, Some(&tr(tip))) {
                        pick_arch = Some(i);
                    }
                    px += w + 6.0;
                }
            });
            if let Some(i) = pick_arch {
                self.source = i;
                self.proposed_source = None;
            }
            y += 34.0;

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
            if let Some(k) = act::dropdown(ui, "recipe", 0x7A_01, ui.at(inner, lw, (inner.w - lw).max(80.0), y, 30.0), &opts, self.source) {
                self.source = k;
                self.proposed_source = None;
            }
            y += 38.0;
            if self.source == train_job::PRESETS.len() + 1 {
                row(ui, y, &tr("Checkpoint"));
                let brw = ui.button_width(&tr("Browse…")).clamp(66.0, 92.0);
                let cw = (inner.w - lw - brw - 6.0).max(60.0);
                let mut v = self.resume.clone();
                act::text_field(ui, "recipe", 0x7A_02, ui.at(inner, lw, cw, y, 30.0), &mut v, "step-000200.safetensors");
                self.resume = v;
                if ui.button(ui.at(inner, lw + cw + 6.0, brw, y, 30.0), &tr("Browse…"), ButtonKind::Normal) {
                    self.pick_target = Some(2);
                    modeldive_ui::request_open(false);
                }
                y += 38.0;
            }

            // 2) Dataset path + native Browse… button + row cap.
            row(ui, y, &tr("Dataset"));
            if self.dataset.is_empty() {
                if let Some(d) = &ctx.ws.dataset {
                    self.dataset = d.clone();
                }
            }
            let browse_lbl = tr("Browse…");
            let brw = ui.button_width(&browse_lbl).clamp(66.0, 92.0);
            let rows_w = if inner.w < 340.0 { 65.0 } else { 68.0 };
            let ds_w = (inner.w - lw - brw - rows_w - 12.0).max(48.0);
            let mut v = self.dataset.clone();
            act::text_field(ui, "recipe", 0x7A_03, ui.at(inner, lw, ds_w, y, 30.0), &mut v, "mnist_train.parquet");
            self.dataset = v;
            if ui.button(ui.at(inner, lw + ds_w + 6.0, brw, y, 30.0), &browse_lbl, ButtonKind::Normal) {
                self.pick_target = Some(1);
                modeldive_ui::request_open(false);
            }
            let mut rows = self.rows.clone();
            act::text_field(ui, "recipe", 0x7A_04, ui.at(inner, lw + ds_w + brw + 12.0, rows_w, y, 30.0), &mut rows, "rows");
            self.rows = rows;
            y += 34.0;
            y += ui.paragraph(ui.at(inner, lw, (inner.w - lw).max(80.0), y, 16.0), &tr("Parquet, CSV, JSONL or plain text. The small box: how many rows to read"), 10.5, Font::Regular, t.muted);
            y += 8.0;
            let (chosen, h) = crate::components::practice::row(ui, Rect::new(inner.x, y, inner.w, 24.0), &["table", "text"]);
            match chosen {
                Some(Ok(p)) => {
                    self.dataset = p;
                    self.label.clear();
                    self.tokenizer.clear();
                }
                Some(Err(e)) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                None => {}
            }
            y += h + 6.0;
            // The column to predict, once the file has been read.
            let found = self.columns.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
            if let Some(c) = found.filter(|c| c.names.len() > 1) {
                row(ui, y, &tr("Label column"));
                let first = match &c.label {
                    Some(g) => trf("{} (guessed)", &[g]),
                    None if c.text => tr("None: learn the text itself"),
                    None => tr("Choose a column"),
                };
                let opts: Vec<String> = std::iter::once(first).chain(c.names.iter().cloned()).collect();
                let now = c.names.iter().position(|n| *n == self.label).map_or(0, |i| i + 1);
                if let Some(k) = act::dropdown(ui, "recipe", 0x7A_07, ui.at(inner, lw, (inner.w - lw).max(80.0), y, 30.0), &opts, now) {
                    self.label = if k == 0 { String::new() } else { c.names[k - 1].clone() };
                }
                y += 34.0;
                y += ui.paragraph(ui.at(inner, lw, (inner.w - lw).max(80.0), y, 16.0), &tr("What the network learns to predict from the other columns"), 10.5, Font::Regular, t.muted);
                y += 10.0;
            }
            if !self.tokenizer.is_empty() {
                row(ui, y, &tr("Tokeniser"));
                let cw = ui.button_width(&tr("Remove")).clamp(66.0, 92.0);
                let p = Path::new(&self.tokenizer);
                let named = if p.extension().is_some() { p.parent().and_then(|p| p.file_name()) } else { p.file_name() };
                let name = named.map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| self.tokenizer.clone());
                ui.label(ui.at(inner, lw, (inner.w - lw - cw - 6.0).max(40.0), y + 6.0, 20.0), &name, 12.5, Font::Medium, t.ink);
                if act::button(ui, "recipe", ui.at(inner, inner.w - cw, cw, y, 30.0), &tr("Remove"), ButtonKind::Normal) {
                    self.tokenizer.clear();
                }
                y += 38.0;
            }

            // 3) Optimiser & Schedule.
            ui.canvas.fill_rect(Rect::new(inner.x, y, inner.w, 1.0), t.border.with_alpha(if t.dark { 0.35 } else { 0.45 }));
            y += 12.0;
            let half = (inner.w - 12.0) / 2.0;
            let o: Vec<String> = ["AdamW", "Adam", "SGD", "Lion"].iter().map(|s| s.to_string()).collect();
            let s: Vec<String> = SCHEDULES.iter().map(|s| s.to_string()).collect();
            let dd_w = (half - 78.0).max(76.0);
            ui.label(ui.at(inner, 0.0, 74.0, y + 6.0, 20.0), &tr("Optimiser"), 12.0, Font::Regular, t.muted);
            if let Some(k) = act::dropdown(ui, "recipe", 0x7A_05, ui.at(inner, half - dd_w, dd_w, y, 30.0), &o, self.optimiser) {
                self.optimiser = k;
            }
            ui.label(ui.at(inner, half + 12.0, 74.0, y + 6.0, 20.0), &tr("Schedule"), 12.0, Font::Regular, t.muted);
            if let Some(k) = act::dropdown(ui, "recipe", 0x7A_06, ui.at(inner, half + 12.0 + half - dd_w, dd_w, y, 30.0), &s, self.schedule) {
                self.schedule = k;
            }
            y += 40.0;

            // 4) Progressive disclosure: 4 core knobs in Simple mode, all 11 in Advanced mode.
            let shown_fields: Vec<usize> = if advanced {
                (0..FIELDS.len()).collect()
            } else {
                vec![0, 2, 3, 9] // Learning rate, Batch, Epochs, Step limit
            };
            let fw = 84.0f32.min(half * 0.50);
            for (slot, &i) in shown_fields.iter().enumerate() {
                let col_off = (slot % 2) as f32 * (half + 12.0);
                let yy = y + (slot / 2) as f32 * 36.0;
                ui.label(ui.at(inner, col_off, (half - fw - 4.0).max(24.0), yy + 6.0, 20.0), &tr(FIELDS[i].1), 12.0, Font::Regular, t.muted);
                let mut v = self.fields[i].clone();
                let field = ui.at(inner, col_off + half - fw, fw, yy, 30.0);
                act::text_field(ui, "recipe", 0x7A_10 + i as u64, field, &mut v, "");
                self.fields[i] = v;
                if let Some(why) = self.field_problem(i) {
                    ui.canvas.stroke_round_rect(field, 6.0, 1.6, t.critical);
                    ui.tooltip(field, why);
                }
            }
            y += shown_fields.len().div_ceil(2) as f32 * 36.0 + 10.0;

            let has_data = !self.dataset.trim().is_empty();
            let blocked = if self.running() { Some(tr("A run is going; stop it first.")) } else { self.blocked() };
            let can = blocked.is_none();
            let bw = (inner.w - 12.0) / 2.0;
            if act::button_enabled(ui, "estimate", ui.at(inner, 0.0, bw, y, 34.0), &tr("Estimate"), ButtonKind::Normal, can) {
                if let Err(e) = self.start_estimate(ctx) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            if act::button_enabled(ui, "start", ui.at(inner, bw + 12.0, bw, y, 34.0), &tr("Start Training →"), ButtonKind::Primary, can) {
                if let Err(e) = self.start(ctx) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            y += 42.0;
            if let Some(why) = blocked {
                let msg = if has_data { why } else { tr("Press a practice set or Browse… above (or open a file in Datasets) to begin.") };
                let mh = ui.paragraph(Rect::new(inner.x, y, inner.w, 60.0), &msg, 11.5, Font::Medium, if has_data && !self.running() { t.critical } else { accent });
                y += mh + 6.0;
            }
            (y + 8.0 - inner.y).max(0.0)
        });

        // ================= RIGHT: Training Blueprint & Pre-Run Estimate =================
        let right_box = ui.panel(right, &tr("Check before you start"));
        if let Some(job) = self.estimate.as_mut() {
            let (k, msg) = job.progress.get();
            match job.done() {
                None => {
                    super::working(ui, Rect::new(right_box.x, right_box.y, right_box.w, 90.0), &msg, k);
                }
                Some(Err(e)) => ui.label(Rect::new(right_box.x, right_box.y, right_box.w, 60.0), &e.clone(), 12.5, Font::Regular, t.critical),
                Some(Ok(e)) => {
                    let e = e.clone();
                    let f = |k: &str| e.get(k).and_then(Json::as_f64).unwrap_or(0.0);
                    let w = (right_box.w - 24.0) / 3.0;
                    let cells = [
                        (tr("Parameters"), crate::util::count(f("params"))),
                        (tr("Memory"), bytes(f("total_bytes"))),
                        (tr("Per step"), format!("{:.1} ms", f("step_seconds") * 1000.0)),
                        (tr("Weights + gradients"), bytes(f("weight_bytes") + f("grad_bytes"))),
                        (tr("Optimiser state"), bytes(f("optim_bytes"))),
                        (tr("Activations"), bytes(f("activation_bytes"))),
                    ];
                    for (i, (l, v)) in cells.iter().enumerate() {
                        stat(ui, Rect::new(right_box.x + (i % 3) as f32 * (w + 12.0), right_box.y + (i / 3) as f32 * 72.0, w, 62.0), l, v);
                    }
                    let yy = right_box.y + 152.0;
                    let steps = f("steps");
                    let line = trf("{} steps over {} training and {} validation examples: about {}", &[&(steps as i64), &(f("train") as i64), &(f("val") as i64), &secs_text(steps * f("step_seconds"))]);
                    ui.label(Rect::new(right_box.x, yy, right_box.w, 20.0), &line, 12.5, Font::Medium, t.ink2);
                    if f("total_bytes") > f("budget") {
                        ui.label(Rect::new(right_box.x, yy + 24.0, right_box.w, 20.0), &tr("This is more than the memory guard allows; lower the batch or the model size."), 12.5, Font::Regular, t.critical);
                    }
                    // Proportional rounded memory breakdown bar.
                    let parts = [f("weight_bytes") + f("grad_bytes"), f("optim_bytes"), f("activation_bytes")];
                    let p_tot = parts.iter().sum::<f64>().max(1.0);
                    let bar = Rect::new(right_box.x, yy + 48.0, right_box.w, 12.0);
                    ui.canvas.fill_round_rect(bar, 6.0, t.track);
                    let mut bx = bar.x;
                    for (i, &v) in parts.iter().enumerate() {
                        let pw = (v / p_tot) as f32 * bar.w;
                        if pw > 1.0 {
                            ui.canvas.fill_round_rect(Rect::new(bx, bar.y, pw, bar.h), 4.0, t.palette[i]);
                        }
                        bx += pw;
                    }
                    let layers: Vec<&str> = e.get("layers").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).collect()).unwrap_or_default();
                    ui.label(Rect::new(right_box.x, yy + 72.0, right_box.w, 18.0), &tr("Network"), 12.0, Font::Bold, t.ink);
                    for (i, name) in layers.iter().enumerate().take(((right_box.bottom() - yy - 96.0) / 20.0).max(0.0) as usize) {
                        ui.label(Rect::new(right_box.x + 8.0, yy + 94.0 + i as f32 * 20.0, right_box.w - 8.0, 18.0), &format!("{i:>2}  {name}"), 11.5, Font::Mono, t.ink);
                    }
                }
            }
            return;
        }

        // Rich pre-run Blueprint when Estimate hasn't run yet.
        let arch_name = if self.source < PRESET_NAMES.len() {
            PRESET_NAMES[self.source].to_string()
        } else if self.source == train_job::PRESETS.len() {
            tr("Open Model (Full)")
        } else if self.source == train_job::PRESETS.len() + 1 {
            tr("Checkpoint Resume")
        } else {
            self.designed.as_ref().map(|d| d.0.clone()).unwrap_or_else(|| tr("Custom Design"))
        };
        let opt_name = ["AdamW", "Adam", "SGD", "Lion"][self.optimiser.min(3)];
        let sched_name = SCHEDULES[self.schedule.min(2)];
        let lr = self.fields[0].trim().to_string();
        let batch = self.fields[2].trim().to_string();
        let has_data = !self.dataset.trim().is_empty();
        let ds_name = Path::new(self.dataset.trim())
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| self.dataset.trim().to_string());
        let budget = bytes(train_job::memory_budget() as f64);
        let mut open_datasets = false;

        ui.scroll(id("train-blueprint-scroll"), right_box, |ui, a| {
            let mut y = a.y;
            // What will happen, as a picture that follows the choices beside it.
            let steps = self.fields[1].trim().parse::<f32>().unwrap_or(0.0);
            let warm = if steps > 0.0 { 0.12 } else { 0.0 };
            let data = if has_data { ds_name.clone() } else { tr("The data") };
            let high = (right_box.h - 290.0).clamp(190.0, 330.0);
            super::train_draw::recipe(
                ui,
                Rect::new(a.x, y, a.w, high),
                &super::train_draw::Recipe { data: &data, ready: has_data, net: super::train_draw::Net::of(self.source), network: &arch_name, optimiser: opt_name, rate: &lr, schedule: &|u| super::train_draw::rate_at(sched_name, warm, u) },
            );
            y += high + 10.0;
            // 3) Readiness Checklist.
            ui.label(ui.at(a, 0.0, a.w, y, 18.0), &tr("Before it starts"), 14.0, Font::Bold, t.ink);
            y += 24.0;
            let checks = [
                ((0..FIELDS.len()).all(|i| self.field_problem(i).is_none()), tr("The network and how it learns"), trf("{} with {}, learning rate {}, {} schedule, {} examples at a time", &[&arch_name, &opt_name, &lr, &sched_name, &batch])),
                (
                    has_data,
                    tr("The data"),
                    if has_data {
                        trf("Ready: {}", &[&ds_name])
                    } else {
                        tr("Choose a practice set or a file of yours beside this.")
                    },
                ),
                (false, tr("How long and how much memory"), trf("Estimate runs one real step and tells you. A run may use up to {} here; a bigger one is refused rather than freezing the computer.", &[&budget])),
            ];
            for (done, title, sub) in &checks {
                let sub_h = ui.paragraph_height((a.w - 52.0).max(40.0), sub, 12.0, Font::Regular);
                let row = Rect::new(a.x, y, a.w, 34.0 + sub_h);
                let col = if *done { ok_col } else { t.muted };
                ui.canvas.fill_round_rect(row, 8.0, t.surface);
                ui.canvas.stroke_round_rect(row, 8.0, 1.0, if *done { ok_col.with_alpha(0.38) } else { t.border.with_alpha(0.60) });
                let ic = ui.at(row, 12.0, 20.0, row.y + 13.0, 20.0);
                ui.canvas.fill_circle(ic.x + 10.0, ic.y + 10.0, 9.5, col.with_alpha(if t.dark { 0.22 } else { 0.12 }));
                if *done {
                    ui.canvas.polyline(&[(ic.x + 6.5, ic.y + 10.2), (ic.x + 9.0, ic.y + 12.8), (ic.x + 13.8, ic.y + 7.4)], 1.5, ok_col);
                } else {
                    ui.canvas.stroke_circle(ic.x + 10.0, ic.y + 10.0, 4.0, 1.2, col);
                }
                ui.label(ui.at(row, 40.0, (row.w - 52.0).max(40.0), row.y + 6.0, 16.0), title, 12.0, Font::Bold, t.ink);
                ui.paragraph(ui.at(row, 40.0, (row.w - 52.0).max(40.0), row.y + 25.0, sub_h), sub, 12.0, Font::Regular, t.ink2);
                y += row.h + 8.0;
            }
            if !has_data {
                y += 4.0;
                let ds_btn = tr("Open Datasets");
                let dbw = ui.button_width(&ds_btn).clamp(140.0, 220.0);
                if ui.button(ui.at(a, 0.0, dbw, y, 30.0), &ds_btn, ButtonKind::Normal) {
                    open_datasets = true;
                }
                y += 38.0;
            }
            y + 8.0 - a.y
        });
        if open_datasets {
            ctx.open_in("Datasets", crate::workspace::Target::new());
        }
    }

    fn draw_training(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.rebuild();
        let l = &self.live;
        if self.stream.is_none() {
            let mut pressed = None;
            ui.scroll(id("train-monitor-idle"), r, |ui, a| {
                let labels = [tr("Fill in the flower example"), tr("Set up my own"), tr("Fine-tune the open model")];
                let names: Vec<&str> = labels.iter().map(String::as_str).collect();
                let (p, h) = crate::components::showcase::draw(
                    ui,
                    a,
                    "Loss landscape",
                    &tr("Nothing is training yet"),
                    &tr("The curves appear here while a run goes on, and stay after it. The flower example learns to name a flower from four measurements, in a few seconds on any computer."),
                    &names,
                );
                pressed = p;
                let mut y = a.y + h + 22.0;
                ui.label(Rect::new(a.x, y, a.w, 20.0), &tr("What to look at while it learns"), 14.0, Font::Bold, t.ink);
                y += 30.0;
                let reads = [
                    (tr("Loss"), tr("How wrong it is. The training line should fall. When the validation line stops falling or turns up while the other goes on, it is learning the examples by heart: stop there.")),
                    (tr("Learning rate"), tr("How big each step is. A loss that jumps about or grows means it is too big; one that hardly moves means it is too small.")),
                    (tr("Gradient norm"), tr("How hard each step pulls. Sudden spikes come before a run falls apart.")),
                    (tr("Layers"), tr("Which layers are changing, and whether any have gone quiet and stopped learning.")),
                ];
                // Each with a small drawing of the shape to look for.
                let across = if a.w >= 940.0 { 4 } else if a.w >= 460.0 { 2 } else { 1 };
                let w = (a.w - 12.0 * (across - 1) as f32) / across as f32;
                let words: Vec<f32> = reads.iter().map(|(_, text)| ui.paragraph_height(w - 28.0, text, 12.0, Font::Regular)).collect();
                let words = words.iter().copied().fold(0.0f32, f32::max);
                let down = reads.len().div_ceil(across) as f32;
                let high = ((r.bottom() - y - 10.0) / down - 12.0).clamp(words + 150.0, words + 260.0);
                for (k, (head, text)) in reads.iter().enumerate() {
                    let c = ui.at(a, (k % across) as f32 * (w + 12.0), w, y + (k / across) as f32 * (high + 12.0), high);
                    crate::components::stagecraft::ground(ui, c);
                    super::train_draw::sign(ui, c.pad(14.0, 14.0, 14.0, words + 54.0), k);
                    ui.label(ui.at(c, 14.0, c.w - 28.0, c.bottom() - words - 42.0, 20.0), head, 13.5, Font::Bold, t.ink);
                    ui.paragraph(ui.at(c, 14.0, c.w - 28.0, c.bottom() - words - 18.0, words), text, 12.0, Font::Regular, t.ink2);
                }
                y += down * (high + 12.0);
                y - a.y
            });
            self.start_choice(ctx, pressed);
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
            {
            let _ = e;
            tr("The run did not finish")
        }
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
        let bb = (bar.w * 0.18).clamp(84.0, 130.0);
        let tw = bar.w - 2.0 * bb - 24.0;
        ui.label(ui.at(bar, 0.0, tw, bar.y, 20.0), &format!("{} · {}", self.plan_label, status), 13.0, Font::Medium, if l.failed.is_some() { t.critical } else { t.ink });
        ui.progress(ui.at(bar, 0.0, tw, bar.y + 26.0, 6.0), if total > 0 { step as f32 / total as f32 } else { 0.0 });
        let running = self.running();
        let pr = ui.at(bar, bar.w - 2.0 * bb - 10.0, bb, bar.y, 32.0);
        if self.paused() {
            if act::button_enabled(ui, "resume", pr, &tr("Resume"), ButtonKind::Primary, running) {
                self.control.pause.store(false, Ordering::Relaxed);
                self.pause_at = None;
            }
        } else if act::button_enabled(ui, "pause", pr, &tr("Pause"), ButtonKind::Normal, running) {
            self.control.pause.store(true, Ordering::Relaxed);
        }
        if act::button_enabled(ui, "stop", ui.at(bar, bar.w - bb, bb, bar.y, 32.0), &tr("Stop"), ButtonKind::Normal, running) {
            self.control.pause.store(false, Ordering::Relaxed);
            self.control.stop.store(true, Ordering::Relaxed);
        }
        let l = &self.live;
        let area = Rect::new(r.x, r.y + 52.0, r.w, r.h - 52.0);
        let gap = 14.0;
        let mut chosen = None;
        let language = matches!(&l.ready, Some(Msg::Ready { task: Task::Language, .. }));
        ui.scroll(id("train-live"), area, |ui, a| {
        let mut top = a.y;
        if let Some(why) = &l.failed {
            top += draw_failed(ui, Rect::new(a.x, top, a.w, 60.0), why, &mut chosen);
        } else if let (Some(_), false) = (l.done, running) {
            top += draw_result(ui, Rect::new(a.x, top, a.w, 60.0), l, language, &mut chosen);
        } else if let Some((n, p)) = l.checkpoints.last() {
            ui.label(ui.at(a, 0.0, a.w, top, 18.0), &trf("Saved at step {}: {}", &[n, &p.display()]), 11.0, Font::Regular, t.muted);
            top += 24.0;
        }
        // Nothing is squeezed out of a small window: below this height the page scrolls.
        let body = Rect::new(a.x, top, a.w, area.h.max(620.0));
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
        body.bottom() + 6.0 - a.y
        });
        if let Some(what) = chosen {
            if let Err(e) = self.use_result(ctx, what) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
    }

    /// The model of the run that ended (or of a run in the list): where it is and what it learned from.
    fn result(&self) -> Option<(PathBuf, bool)> {
        let (_, p) = self.live.checkpoints.last()?;
        Some((p.clone(), matches!(&self.live.ready, Some(Msg::Ready { task: Task::Language, .. }))))
    }

    /// Go on with the trained model: `USES`.
    fn use_result(&mut self, ctx: &mut Ctx, what: &str) -> Result<String, String> {
        if what == "again" {
            self.tab = 0;
            return Ok(tr("The recipe is ready in Train"));
        }
        let (file, language) = self.result().ok_or_else(|| tr("Nothing has been trained yet: start a run first."))?;
        // A language model is its whole folder: weights, config.json and tokenizer.
        let model = if language { file.parent().map(Path::to_path_buf).unwrap_or(file.clone()) } else { file.clone() };
        match what {
            "open" => open_trained(ctx, &model, "Overview", None),
            "chat" if language => open_trained(ctx, &model, "Chat", None),
            "chat" => return Err(tr("Only a language model can chat; try this one on data.")),
            "try" if language => open_trained(ctx, &model, "Chat", None),
            "try" => open_trained(ctx, &model, "Live network", Some(self.dataset.trim()).filter(|d| d.ends_with(".csv"))),
            "export" if language => open_trained(ctx, &model, "Convert", None),
            "export" => {
                self.saving = Some(file.clone());
                modeldive_ui::request_save(&format!("{}.safetensors", self.plan_label.split_whitespace().next().unwrap_or("model").to_lowercase()));
                return Ok(tr("Choose where to save the model"));
            }
            _ => return Err(tr("Nothing has been trained yet: start a run first.")),
        }
        Ok(trf("Opening {}", &[&model.display()]))
    }

    /// The three ways to begin, from a tab that has nothing to show yet.
    fn start_choice(&mut self, ctx: &mut Ctx, pressed: Option<usize>) {
        match pressed {
            Some(0) => match crate::practice_data::path("flowers.csv") {
                Ok(p) => {
                    self.dataset = p.to_string_lossy().to_string();
                    self.label.clear();
                    self.tokenizer.clear();
                    self.source = 0;
                    self.tab = 0;
                }
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e.to_string()),
            },
            Some(1) => self.tab = 0,
            Some(2) => self.tab = 3,
            _ => {}
        }
    }

    fn draw_runs(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = train_tab_color(2, t.dark);
        if self.runs.is_none() {
            self.runs = Some(crate::results::load("train"));
        }
        let runs = self.runs.as_ref().unwrap();
        if runs.is_empty() {
            let mut pressed = None;
            ui.scroll(id("train-runs-empty"), r, |ui, a| {
                let labels = [tr("Fill in the flower example"), tr("Set up my own"), tr("Fine-tune the open model")];
                let names: Vec<&str> = labels.iter().map(String::as_str).collect();
                let (p, h) = crate::components::showcase::draw(
                    ui,
                    a,
                    "Training runs",
                    &tr("No runs yet"),
                    &tr("Every run is kept here with its settings, its curves and its result. Change one thing, run again, then choose both: their curves are drawn on the same axes and the difference is given in numbers. That is how to tell what helped."),
                    &names,
                );
                pressed = p;
                h + 8.0
            });
            self.start_choice(ctx, pressed);
            return;
        }
        let lw = (r.w * 0.36).clamp(240.0, 440.0);
        let (left, right) = if ui.state.rtl {
            let (l, rest) = r.take_right(lw);
            (l, Rect::new(rest.x, rest.y, (rest.w - 16.0).max(180.0), rest.h))
        } else {
            let (l, rest) = r.take_left(lw);
            (l, Rect::new(rest.x + 16.0, rest.y, (rest.w - 16.0).max(180.0), rest.h))
        };
        let p = ui.panel(left, &tr("Experiment Ledger (pick up to 2)"));
        let card_h = 56.0;
        let card_gap = 7.0;
        let rh = card_h + card_gap;
        let mut toggle = None;
        let picked_now = &self.picked;
        ui.scroll(modeldive_ui::id("train-runs-list"), p, |ui, a| {
            let rw = (a.w - 8.0).max(100.0);
            for (pos, (i, rec)) in runs.iter().enumerate().rev().enumerate() {
                let ry = a.y + pos as f32 * rh;
                let row = Rect::new(a.x, ry, rw, card_h);
                if ry + card_h >= p.y && ry <= p.bottom() {
                    let slot = picked_now.iter().position(|&k| k == i);
                    let hov = ui.hover(row);
                    let slot_col = match slot {
                        Some(0) => t.palette[0],
                        Some(_) => t.palette[1],
                        None => accent,
                    };
                    ui.canvas.fill_round_rect(
                        row,
                        9.0,
                        if slot.is_some() {
                            t.surface.mix(slot_col, if t.dark { 0.16 } else { 0.08 })
                        } else if hov {
                            t.surface.mix(accent, if t.dark { 0.08 } else { 0.04 })
                        } else {
                            t.surface
                        },
                    );
                    ui.canvas.stroke_round_rect(
                        row,
                        9.0,
                        if slot.is_some() { 1.3 } else { 1.0 },
                        if slot.is_some() {
                            slot_col.with_alpha(0.75)
                        } else if hov {
                            accent.with_alpha(0.45)
                        } else {
                            t.border.with_alpha(0.65)
                        },
                    );
                    if act::button(ui, "compare", row, "", ButtonKind::Link) {
                        toggle = Some(i);
                    }
                    let badge = ui.at(row, 10.0, 24.0, row.y + 16.0, 24.0);
                    if let Some(s) = slot {
                        ui.canvas.fill_circle(badge.x + 12.0, badge.y + 12.0, 11.5, slot_col);
                        ui.label_center(badge, if s == 0 { "A" } else { "B" }, 11.0, Font::Bold, Color::WHITE);
                    } else {
                        ui.canvas.stroke_circle(badge.x + 12.0, badge.y + 12.0, 10.0, 1.2, t.border);
                    }
                    let acc = rec.metric("accuracy").map(|a| format!(" · {:.1}%", a * 100.0)).unwrap_or_default();
                    let val_s = rec.metric("val_loss").map(|v| format!("val {v:.4}")).unwrap_or_else(|| "—".into());
                    let st_s = trf("{} steps", &[&(rec.metric("steps").unwrap_or(0.0) as i64)]);
                    ui.label(ui.at(row, 42.0, (row.w - 52.0).max(40.0), row.y + 8.0, 18.0), &rec.title, 12.0, Font::Bold, t.ink);
                    ui.label(ui.at(row, 42.0, (row.w - 52.0).max(40.0), row.y + 29.0, 16.0), &format!("{val_s}{acc} · {st_s} · {}", rec.when), 10.5, Font::Mono, t.muted);
                }
            }
            runs.len() as f32 * rh + 4.0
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
        let picked: Vec<&crate::results::Record> = self.picked.iter().filter_map(|&i| runs.get(i)).collect();
        if picked.is_empty() {
            let ep = ui.panel(right, &tr("Side-by-Side Comparator"));
            let mut y = ep.y + 12.0;
            ui.label(ui.at(ep, 0.0, ep.w, y, 20.0), &tr("Select 1 or 2 runs from the ledger"), 14.0, Font::Bold, t.ink);
            y += 26.0;
            ui.paragraph(ui.at(ep, 0.0, ep.w, y, 42.0), &tr("Pick Run A and Run B in the list to overlay their loss curves and inspect exact metric deltas."), 12.0, Font::Regular, t.ink2);
            y += 48.0;
            if runs.len() >= 2 {
                let cmp_l = tr("Compare Latest 2 Runs");
                let cbw = ui.button_width(&cmp_l).clamp(150.0, 220.0);
                if ui.button(ui.at(ep, 0.0, cbw, y, 30.0), &cmp_l, ButtonKind::Primary) {
                    let n = runs.len();
                    self.picked = vec![n - 2, n - 1];
                }
                y += 44.0;
            }
            // Until then, the newest runs one behind another.
            let from = runs.len().saturating_sub(6);
            let ways: Vec<(String, Vec<f32>)> = runs[from..].iter().map(|x| (format!("{} · {}", x.title, x.when), losses(x))).collect();
            let room = Rect::new(ep.x, y + 6.0, ep.w, ep.bottom() - y - 10.0);
            if room.h >= 130.0 {
                if let Some(i) = super::train_draw::trails(ui, room, &ways) {
                    self.picked = vec![from + i];
                }
            }
            return;
        }
        let curves: Vec<Vec<f32>> = picked
            .iter()
            .map(|rec| losses(rec))
            .collect();
        let names: Vec<String> = picked.iter().map(|r| r.title.clone()).collect();
        let series: Vec<Series> = curves.iter().zip(&names).enumerate().map(|(i, (c, n))| Series { name: n, values: c, color: t.palette[i] }).collect();
        let p = ui.panel(Rect::new(right.x, right.y, right.w, right.h * 0.62), &tr("Overlay Loss Curves"));
        for (i, n) in names.iter().enumerate() {
            let yy = p.y + i as f32 * 20.0;
            let badge = ui.at(p, 0.0, 18.0, yy + 1.0, 16.0);
            ui.canvas.fill_round_rect(badge, 4.0, t.palette[i]);
            ui.label_center(badge, if i == 0 { "A" } else { "B" }, 9.5, Font::Bold, Color::WHITE);
            ui.label(ui.at(p, 24.0, (p.w - 30.0).max(40.0), yy, 18.0), n, 11.5, Font::Medium, t.ink2);
        }
        let top = names.len() as f32 * 20.0 + 6.0;
        charts::line_chart(ui, Rect::new(p.x, p.y + top, p.w, p.h - top), &series, &|i| format!("{i}"));
        let p = ui.panel(Rect::new(right.x, right.y + right.h * 0.62 + 14.0, right.w, right.h * 0.38 - 14.0), &tr("Metric Comparison"));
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
    fn wants_path(&self) -> bool {
        self.pick_target.is_some()
    }
    fn cancel_path(&mut self) {
        self.pick_target = None;
        self.saving = None;
    }
    fn save_to(&mut self, ctx: &mut Ctx, path: &str) {
        let Some(from) = self.saving.take() else { return };
        match std::fs::copy(&from, path) {
            Ok(_) => {
                crate::journal::exported("save", &from.to_string_lossy(), path, "");
                ctx.notify(modeldive_ui::NoticeKind::Success, trf("Saved {}", &[&path]));
            }
            Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, trf("Could not save {}: {}", &[&path, &e])),
        }
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        match self.pick_target.take() {
            Some(1) => {
                self.dataset = path.to_string();
                self.estimate = None;
            }
            Some(2) => {
                self.resume = path.to_string();
                self.estimate = None;
            }
            Some(3) => {
                self.ft.dataset = path.to_string();
            }
            _ => {}
        }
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
        // A run that ended keeps its curves and buttons, also after its own model was opened.
        if self.live.done.is_none() || self.running() {
            self.stream = None;
            self.live = Live::default();
            self.started_at = None;
        }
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
            "label" => self.label.as_str(), "tokenizer" => self.tokenizer.as_str(), "blocked" => self.blocked().map_or(Json::Null, Json::from),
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
                .int("max_steps", "Stop after this many optimiser steps.").int("seq_len", "Tokens per window for text.").int("rows", "Rows to read from the dataset.").str("label", "The column to predict (guessed when empty).").path("tokenizer", "Text: a tokenizer folder or tokenizer.json to learn with (plain bytes when empty).").path("resume", "A checkpoint to continue.").any("spec", "A network designed in Build → Design: {\"decoder\": Llama config} or {\"input\": shape, \"layers\": [engine layers]} (view.design.train sends it).").str("design_name", "Name shown for the designed network.")
                .returns("data", res.clone()),
            ActionSpec::new("estimate", mark("Estimate the run"), "Probe one training step with the recipe: parameters, memory (weights, gradients, optimiser state, activations), time per step and for the whole run.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("start", mark("Start training"), "Start the run with the current recipe (cancellable, one model job at a time, memory-guarded). The run is recorded in the results store when it ends.").long().returns("data", res.clone()),
            ActionSpec::new("pause", mark("Pause training"), "Pause the running training after the current micro-batch.").returns("data", res.clone()),
            ActionSpec::new("resume", mark("Resume training"), "Continue a paused training run.").returns("data", res.clone()),
            ActionSpec::new("stop", mark("Stop training"), "Stop the run; a checkpoint of the weights and optimiser state is written.").returns("data", res.clone()),
            ActionSpec::new("use_result", mark("Use the trained model"), "Go on with the model of the run that ended: open it, chat with it (language models), try it on data (tables and pictures: the Live network view), export it (Convert for language models; a copy of the file for others), or go back to the recipe to train again.").choice("what", "What to do.", &USES).returns("data", res.clone()),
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
                self.tab = 0;
                Some(tr("The recipe is ready in Train"))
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
            "use_result" => Some(self.use_result(ctx, args.get("what").and_then(Json::as_str).unwrap_or("open")).unwrap_or_else(|e| e)),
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
                Some(tr("The fine-tune recipe is ready in Train"))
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
        let run_count = self.runs.as_ref().map(|v| v.len()).unwrap_or(0);
        if let Some(k) = draw_train_mode_bar(ui, Rect::new(body.x, body.y, body.w, 36.0), self.tab, self.running() || self.ft.running(), run_count) {
            self.tab = k;
        }
        let area = Rect::new(body.x, body.y + 48.0, body.w, (r.bottom() - body.y - 54.0).max(240.0));
        match self.tab {
            0 => self.draw_recipe(ui, ctx, area),
            1 => self.draw_training(ui, ctx, area),
            2 => self.draw_runs(ui, ctx, area),
            _ => {
                let was_full = self.ft.wants_full();
                self.ft.draw(ui, ctx, area);
                if self.ft.take_browse() {
                    self.pick_target = Some(3);
                    modeldive_ui::request_open(false);
                }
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

/// The page's one accent: every tab uses it, so colour is left to say something in the results.
fn train_tab_color(_tab: usize, dark: bool) -> Color {
    if dark {
        Color::hex(0x4e8eff)
    } else {
        Color::hex(0x2563eb)
    }
}

/// Crisp pure-vector icon per Train studio interface.
fn draw_train_tab_icon(c: &mut Canvas, r: Rect, idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    let sw = 1.35;
    match idx {
        0 => {
            // Recipe: layered architecture sliders.
            c.line(cx - 5.2 * k, cy - 3.6 * k, cx + 5.2 * k, cy - 3.6 * k, 1.2, col.with_alpha(0.75));
            c.line(cx - 5.2 * k, cy, cx + 5.2 * k, cy, 1.2, col.with_alpha(0.75));
            c.line(cx - 5.2 * k, cy + 3.6 * k, cx + 5.2 * k, cy + 3.6 * k, 1.2, col.with_alpha(0.75));
            c.fill_circle(cx - 1.8 * k, cy - 3.6 * k, 1.8 * k, col);
            c.fill_circle(cx + 2.2 * k, cy, 1.8 * k, col);
            c.fill_circle(cx - 0.6 * k, cy + 3.6 * k, 1.8 * k, col);
        }
        1 => {
            // Training: live telemetry heartbeat pulse.
            c.polyline(
                &[
                    (cx - 5.6 * k, cy + 1.0 * k),
                    (cx - 2.6 * k, cy + 1.0 * k),
                    (cx - 1.0 * k, cy - 4.4 * k),
                    (cx + 1.2 * k, cy + 4.4 * k),
                    (cx + 2.8 * k, cy - 0.6 * k),
                    (cx + 5.6 * k, cy - 0.6 * k),
                ],
                sw,
                col,
            );
        }
        2 => {
            // Runs: comparison bar chart.
            let bw = 2.6 * k;
            let gap = 1.6 * k;
            let x0 = cx - (bw * 3.0 + gap * 2.0) * 0.5;
            let base = cy + 5.2 * k;
            for (i, &bh) in [5.5f32, 10.2, 7.8].iter().enumerate() {
                c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + gap), base - bh * k, bw, bh * k), 1.0, col.with_alpha(0.65 + i as f32 * 0.17));
            }
        }
        _ => {
            // Fine-tune: 4-point adapter sparkle.
            c.line(cx, cy - 5.2 * k, cx, cy + 5.2 * k, sw, col);
            c.line(cx - 5.2 * k, cy, cx + 5.2 * k, cy, sw, col);
            c.fill_circle(cx, cy, 2.0 * k, col);
            c.fill_circle(cx + 3.8 * k, cy - 3.6 * k, 1.25 * k, col.with_alpha(0.75));
        }
    }
}

/// 4-interface icon workspace switcher bar (single horizontal line, RTL-safe, capability-bound).
fn draw_train_mode_bar(ui: &mut Ui, r: Rect, active: usize, is_live: bool, run_count: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let subs = [
        tr("Build from scratch"),
        tr("Live monitor"),
        tr("Compare history"),
        tr("LoRA & alignment"),
    ];
    let items: Vec<(String, String, Color, f32)> = TABS
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let lbl = tr(name);
            let sub = subs[i].clone();
            let col = train_tab_color(i, t.dark);
            let w_main = ui.text_width(&lbl, 12.0, Font::Bold);
            let badge_w = if i == 1 && is_live { 14.0 } else if i == 2 && run_count > 0 { 26.0 } else { 0.0 };
            let w = (w_main + 44.0 + badge_w).max(114.0);
            (lbl, sub, col, w)
        })
        .collect();
    let total_w: f32 = items.iter().map(|it| it.3).sum::<f32>() + (items.len().saturating_sub(1)) as f32 * 8.0;
    let mut picked = None;
    modeldive_ui::audit::bind("tab");
    crate::components::hstrip(ui, id("train-mode-tabs"), r, total_w, t.page, |ui, sr, sx| {
        let mut ox = 0.0f32;
        for (i, (lbl, sub, col, w)) in items.iter().enumerate() {
            let cr = ui.at(sr, ox - sx, *w, sr.y + 1.0, 34.0);
            let on = i == active;
            let hov = ui.hover(cr);
            let bg = if on {
                col.with_alpha(if t.dark { 0.22 } else { 0.12 })
            } else if hov {
                t.surface.mix(*col, if t.dark { 0.10 } else { 0.05 })
            } else {
                t.surface
            };
            let bd = if on {
                col.with_alpha(if t.dark { 0.78 } else { 0.62 })
            } else if hov {
                col.with_alpha(0.42)
            } else {
                t.border.with_alpha(if t.dark { 0.50 } else { 0.72 })
            };
            ui.canvas.fill_round_rect(cr, 9.0, bg);
            ui.canvas.stroke_round_rect(cr, 9.0, if on { 1.35 } else { 1.0 }, bd);
            let ic = ui.at(cr, 10.0, 16.0, cr.y + 9.0, 16.0);
            draw_train_tab_icon(ui.canvas, ic, i, if on || hov { *col } else { t.muted });
            let tw = (cr.w - 36.0).max(24.0);
            ui.label(
                ui.at(cr, 31.0, tw, cr.y + 8.0, 18.0),
                lbl,
                12.0,
                if on { Font::Bold } else { Font::Medium },
                if on { *col } else if hov { t.ink } else { t.ink2 },
            );
            if i == 1 && is_live {
                let d = ui.at(cr, cr.w - 15.0, 7.0, cr.y + 13.5, 7.0);
                ui.canvas.fill_circle(d.x + 3.5, d.y + 3.5, 3.5, *col);
            } else if i == 2 && run_count > 0 {
                let cnt = run_count.to_string();
                let bdg = ui.at(cr, cr.w - 26.0, 20.0, cr.y + 9.0, 16.0);
                ui.canvas.fill_round_rect(bdg, 8.0, col.with_alpha(if t.dark { 0.26 } else { 0.16 }));
                ui.label_center(bdg, &cnt, 9.5, Font::Bold, *col);
            }
            if hov {
                ui.set_cursor(Cursor::Hand);
                ui.tooltip(cr, sub.clone());
            }
            if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Tab, cr, lbl, on) {
                picked = Some(i);
            }
            ox += *w + 8.0;
        }
    });
    picked
}

