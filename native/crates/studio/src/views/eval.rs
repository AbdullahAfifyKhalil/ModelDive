//! Eval: run the open model and any loaded sessions over your own eval set (ROADMAP E16) —
//! classification and multiple choice by log-likelihood, exact / contains match on generations,
//! perplexity — with live scores per model, every example kept, the runs in the results history
//! and one click to Calibration (E21) or the failure explorer (E15). Scoring is `pro::eval`.

use std::sync::{Arc, Mutex};

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::{empty, error, header, working, View};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::pro::eval::{self, Contender, LiveRun, Task};
use crate::util::{arr, f, s};
use crate::Ctx;

const TASKS: [&str; 5] = [mark("Automatic"), mark("Classification"), mark("Multiple choice"), mark("Exact match"), mark("Perplexity")];
const TASK_IDS: [&str; 5] = ["auto", "classify", "choice", "match", "perplexity"];

pub struct Eval {
    input: String,
    task: usize,
    limit: f32,
    max_tokens: f32,
    /// Which models take part: "open" and session ids, as keys.
    off: Vec<String>,
    job: Option<Job<Json>>,
    live: Arc<Mutex<LiveRun>>,
    pending: bool,
    started: bool,
    shown: usize,
    table: crate::components::table::Table,
    last_error: String,
    choosing: bool,
}

impl Default for Eval {
    fn default() -> Self {
        Eval { input: String::new(), task: 0, limit: 200.0, max_tokens: 32.0, off: Vec::new(), job: None, live: Arc::default(), pending: false, started: false, shown: 0, table: Default::default(), last_error: String::new(), choosing: false }
    }
}

/// The models that can take part now: (key, name, engine). The open model first.
pub fn contenders(ctx: &mut Ctx) -> Vec<(String, Contender)> {
    let mut out = Vec::new();
    if let Some(m) = ctx.model.as_mut() {
        if matches!(m.kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown) {
            let name = m.path.file_name().and_then(|f| f.to_str()).unwrap_or("model").to_string();
            let path = m.path.display().to_string();
            if let Some(e) = m.engine() {
                out.push(("open".to_string(), Contender { name, path, engine: e }));
            }
        }
    }
    for sess in &ctx.sessions.list {
        if let Some(e) = sess.engine() {
            let mut name = sess.name.clone();
            if out.iter().any(|(_, c): &(String, Contender)| c.name == name) {
                name = format!("{name} #{}", sess.id);
            }
            out.push((format!("s{}", sess.id), Contender { name, path: sess.path.display().to_string(), engine: e }));
        }
    }
    out
}

impl Eval {
    fn result(&self) -> Option<&Json> {
        self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    fn start(&mut self, ctx: &mut Ctx) {
        let path = self.input.trim().to_string();
        if path.is_empty() {
            return;
        }
        let models: Vec<Contender> = contenders(ctx).into_iter().filter(|(k, _)| !self.off.contains(k)).map(|(_, c)| c).collect();
        let task = Task::from_id(TASK_IDS[self.task]);
        let (limit, max_tokens) = (self.limit as usize, self.max_tokens as usize);
        let live = self.live.clone();
        self.shown = 0;
        self.table = Default::default();
        self.job = Some(
            Job::spawn(move |p| {
                p.set(0.0, tr("Reading the eval set"));
                let set = eval::load(&path, task, limit)?;
                eval::run(&set, &models, max_tokens, &live, p)
            })
            .named(&tr("Eval")),
        );
    }

    fn snapshot(&self) -> LiveRun {
        self.live.lock().map(|l| l.clone()).unwrap_or_default()
    }
}

fn pct(v: f64) -> String {
    format!("{:.1}%", v * 100.0)
}

impl View for Eval {
    fn name(&self) -> &'static str {
        mark("Eval")
    }
    fn group(&self) -> &'static str {
        mark("Test")
    }
    fn hint(&self) -> &'static str {
        mark("Run the open model and loaded sessions over your own eval set: classification, multiple choice, exact match or perplexity, live")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn reset(&mut self) {
        self.job = None;
        self.live = Arc::default();
        self.pending = false;
        self.shown = 0;
        self.table = Default::default();
        self.last_error.clear();
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("csv" | "tsv" | "json" | "jsonl"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.input = path.to_string();
    }
    fn busy(&self) -> bool {
        self.pending || self.job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let l = self.snapshot();
        if l.models.is_empty() {
            return "Eval view: no eval run yet (JSON lines / JSON / CSV with prompt + choices + answer, prompt + label, prompt + answer, or text).".into();
        }
        let task = l.task.unwrap_or(Task::Choice);
        let parts: Vec<String> = l.models.iter().map(|(n, rows)| {
            let m = eval::summary(task, rows);
            format!("{n}: {}", m.iter().map(|(k, v)| format!("{k} {v:.4}")).collect::<Vec<_>>().join(", "))
        }).collect();
        format!("Eval view, task {}, {} examples per model. {}", task.id(), l.total, parts.join("; "))
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "file, task, examples, running, models [{name, metrics {examples, accuracy, accuracy_se, acc_norm, nll | exact_match, contains | perplexity, tokens}, done}], result {set, task, models [{name, record, metrics, rows_file, predictions_file}]} once finished, available [model names].");
        vec![
            A::new("run", mark("Run the eval"), "Run the open model and every loaded model session (unless excluded) over an eval set: JSON lines/JSON/CSV rows with prompt + choices + answer (multiple choice by log-likelihood), prompt + label (classification over the label set), prompt + answer(s) (greedy generation, exact and contains match) or text (perplexity). Extra scalar fields become metadata for slicing. Each model's run goes to the results history; classification/choice also writes a predictions file for Calibration.")
                .path("file", "The eval set.").req()
                .choice("task", "Task (default auto: guessed from the fields).", &TASK_IDS)
                .int("limit", "First N rows (default 200, 0 = all).")
                .int("max_tokens", "Tokens to generate for exact match (default 32).")
                .str("exclude", "Comma-separated model names to leave out.")
                .long().returns("data", data.clone()),
            A::new("stop", mark("Stop the eval"), "Stop the running eval (finished models keep their records).").returns("data", data.clone()),
            A::new("calibration", mark("Open in Calibration"), "Open the last run's predictions (first model) in Calibration.").returns("data", data.clone()),
            A::new("failures", mark("Explore failures"), "Open the last run in the failure explorer.").returns("data", data.clone()),
            A::new("read", mark("Read the eval"), "Scores so far and the finished run, as data.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "run" => {
                self.input = args.get("file").and_then(Json::as_str)?.to_string();
                self.task = args.get("task").and_then(Json::as_str).and_then(|t| TASK_IDS.iter().position(|x| *x == t)).unwrap_or(0);
                if let Some(n) = args.get("limit").and_then(Json::as_i64) {
                    self.limit = n.max(0) as f32;
                }
                if let Some(n) = args.get("max_tokens").and_then(Json::as_i64) {
                    self.max_tokens = n.clamp(1, 512) as f32;
                }
                let ex: Vec<String> = args.get("exclude").and_then(Json::as_str).unwrap_or("").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                self.off = contenders(ctx).into_iter().filter(|(_, c)| ex.contains(&c.name)).map(|(k, _)| k).collect();
                self.pending = true;
                Some(format!("running {}", self.input))
            }
            "stop" => {
                if let Some(j) = &self.job {
                    j.progress.cancel();
                }
                Some("stopping".into())
            }
            "calibration" => {
                let p = self.result().and_then(|r| arr(r, "models").first().map(|m| s(m, "predictions_file").to_string())).filter(|p| !p.is_empty())?;
                ctx.open_in("Calibration", crate::workspace::Target::new().action("analyse", obj! { "file" => p }));
                Some("opening Calibration".into())
            }
            "failures" => {
                let rec = self.result().and_then(|r| arr(r, "models").first().map(|m| s(m, "record").to_string()))?;
                ctx.open_in("Failures", crate::workspace::Target::new().action("open", obj! { "run" => rec }));
                Some("opening Failures".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, ctx: &Ctx) -> Json {
        let l = self.snapshot();
        let task = l.task.unwrap_or(Task::Choice);
        let models: Vec<Json> = l.models.iter().enumerate().map(|(i, (n, rows))| {
            let mut m = Json::object();
            for (k, v) in eval::summary(task, rows) {
                m.insert(k, v);
            }
            obj! { "name" => n.clone(), "metrics" => m, "done" => rows.len() >= l.total || i < l.current }
        }).collect();
        let mut j = obj! { "file" => self.input.clone(), "task" => l.task.map(|t| t.id()).unwrap_or(TASK_IDS[self.task]), "examples" => l.total, "running" => self.busy(), "models" => Json::Array(models) };
        j.insert("available", Json::Array(ctx.sessions.list.iter().map(|s| Json::from(s.name.as_str())).collect()));
        if let Some(r) = self.result() {
            j.insert("result", r.clone());
        }
        if let Some(Some(Err(e))) = self.job.as_ref().map(|j| j.result.as_ref()) {
            j.insert("error", e.to_string());
        }
        j
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        if !self.started {
            self.started = true;
            if let Ok(p) = std::env::var("MODELDIVE_EVAL_FILE") {
                self.input = p;
                if let Ok(k) = std::env::var("MODELDIVE_EVAL_TASK") {
                    self.task = TASK_IDS.iter().position(|x| *x == k).unwrap_or(0);
                }
                if let Some(n) = std::env::var("MODELDIVE_EVAL_LIMIT").ok().and_then(|v| v.parse().ok()) {
                    self.limit = n;
                }
                self.pending = true;
            } else if self.input.trim().is_empty() {
                // The practice quiz stands ready, one press away.
                self.input = crate::practice_data::path("eval.jsonl").map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
            }
        }
        let r = header(ui, r, &tr("Eval"), &tr("Bring your own eval set and run the open model, and any models loaded in Models, over it. Every example is kept: scores go to the results history, probabilities to Calibration, mistakes to the failure explorer."));
        // The open model's engine loads as soon as someone wants to judge it.
        if let Some(m) = ctx.model.as_mut().filter(|m| m.kind == crate::ModelKind::TextGeneration && m.engine.is_none()) {
            let _ = m.engine();
        }
        let all = contenders(ctx);
        let waiting_engine = ctx.model.as_ref().is_some_and(|m| m.engine.as_ref().is_some_and(|j| j.result.is_none()));
        if self.pending && !waiting_engine {
            self.pending = false;
            if all.is_empty() {
                self.last_error = tr("No model to run: open a text model or load a session in Models.");
            } else {
                self.last_error.clear();
                self.start(ctx);
            }
        }
        // The file bar.
        let (bar, rest) = r.take_top(44.0);
        let bw = 110.0;
        let field = ui.at(bar, 0.0, (bar.w - 2.0 * bw - 20.0).max(80.0), bar.y + 3.0, 32.0);
        ui.text_field(id("eval-input"), field, &mut self.input, &tr("Eval set: JSON lines, JSON or CSV"));
        if ui.button(ui.at(bar, bar.w - 2.0 * bw - 10.0, bw, bar.y + 3.0, 32.0), &tr("Choose…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        let running = self.job.as_ref().is_some_and(|j| j.result.is_none());
        let can = !self.input.trim().is_empty() && !all.iter().all(|(k, _)| self.off.contains(k));
        if ui.button_enabled(ui.at(bar, bar.w - bw, bw, bar.y + 3.0, 32.0), &if running { tr("Stop") } else { tr("Run") }, if running { ButtonKind::Normal } else { ButtonKind::Primary }, running || can) {
            if running {
                if let Some(j) = &self.job {
                    j.progress.cancel();
                }
            } else {
                self.start(ctx);
            }
        }
        let (chosen, h) = crate::components::practice::row(ui, Rect::new(rest.x, rest.y, rest.w, 24.0), &["eval"]);
        match chosen {
            Some(Ok(p)) => {
                self.input = p;
                self.task = 0;
                self.last_error.clear();
            }
            Some(Err(e)) => self.last_error = e,
            None => {}
        }
        let rest = rest.pad(0.0, h + 4.0, 0.0, 0.0);
        // Task, limits and the models taking part.
        let seg_need = crate::components::segmented_width(ui, &TASKS);
        let lim = if self.limit < 1.0 { tr("all rows") } else { trf("first {} rows", &[&(self.limit as usize)]) };
        let tok_lbl = trf("{} tokens to write", &[&(self.max_tokens as usize)]);
        let rest = if seg_need + 16.0 + 240.0 <= rest.w {
            let (opts, rest) = rest.take_top(44.0);
            if let Some(k) = crate::components::segmented_fit(ui, ui.at(opts, 0.0, seg_need, opts.y + 4.0, 30.0), &TASKS, self.task) {
                self.task = k;
            }
            let sx = seg_need + 16.0;
            let sw = ((opts.w - sx - 12.0) / 2.0).max(80.0);
            ui.label(ui.at(opts, sx, sw, opts.y, 14.0), &lim, 11.0, Font::Regular, t.ink2);
            if ui.slider(id("eval-limit"), ui.at(opts, sx, sw, opts.y + 18.0, 20.0), &mut self.limit, 0.0, 2000.0) {
                self.limit = (self.limit / 10.0).round() * 10.0;
            }
            ui.label(ui.at(opts, sx + sw + 12.0, sw, opts.y, 14.0), &tok_lbl, 11.0, Font::Regular, t.ink2);
            ui.slider(id("eval-max"), ui.at(opts, sx + sw + 12.0, sw, opts.y + 18.0, 20.0), &mut self.max_tokens, 1.0, 256.0);
            self.max_tokens = self.max_tokens.round();
            rest
        } else {
            let (row1, rest) = rest.take_top(38.0);
            if let Some(k) = crate::components::segmented_fit(ui, ui.at(row1, 0.0, seg_need.min(row1.w), row1.y + 4.0, 30.0), &TASKS, self.task) {
                self.task = k;
            }
            let (row2, rest) = rest.take_top(44.0);
            let sw = ((row2.w - 16.0) / 2.0).max(80.0);
            ui.label(ui.at(row2, 0.0, sw, row2.y, 14.0), &lim, 11.0, Font::Regular, t.ink2);
            if ui.slider(id("eval-limit"), ui.at(row2, 0.0, sw, row2.y + 18.0, 20.0), &mut self.limit, 0.0, 2000.0) {
                self.limit = (self.limit / 10.0).round() * 10.0;
            }
            ui.label(ui.at(row2, sw + 16.0, sw, row2.y, 14.0), &tok_lbl, 11.0, Font::Regular, t.ink2);
            ui.slider(id("eval-max"), ui.at(row2, sw + 16.0, sw, row2.y + 18.0, 20.0), &mut self.max_tokens, 1.0, 256.0);
            self.max_tokens = self.max_tokens.round();
            rest
        };
        let (chips, rest) = rest.take_top(34.0);
        let mut x = 0.0;
        ui.label(ui.at(chips, x, 80.0, chips.y + 6.0, 18.0), &tr("Models"), 11.5, Font::Medium, t.ink2);
        x += 70.0;
        for (k, c) in &all {
            let mut on = !self.off.contains(k);
            let w = ui.text_width(&c.name, 12.0, Font::Regular) + 36.0;
            if x + w > chips.w {
                break;
            }
            if ui.checkbox(ui.at(chips, x, w, chips.y + 4.0, 24.0), &c.name, &mut on) {
                self.off.retain(|o| o != k);
                if !on {
                    self.off.push(k.clone());
                }
            }
            x += w + 10.0;
        }
        if all.is_empty() {
            let open = ctx.model.as_ref().filter(|m| m.kind == crate::ModelKind::TextGeneration);
            let (say, col) = match (open, open.and_then(|m| m.engine.as_ref()).and_then(|j| j.result.as_ref())) {
                (Some(m), Some(Err(e))) => (trf("{} cannot run: {}", &[&m.name(), &e]), t.critical),
                (Some(m), _) => (trf("{} is open and still loading; it can run in a moment.", &[&m.name()]), t.ink2),
                (None, _) if ctx.model.is_some() => (tr("The open model does not write text. Eval judges language models: open one, or load sessions in Models."), t.warning),
                (None, _) => (tr("No text model is ready: open one, or load sessions in Models."), t.warning),
            };
            if waiting_engine {
                ui.wake_in(0.2);
            }
            ui.label(ui.at(chips, x, chips.w - x, chips.y + 6.0, 18.0), &say, 11.5, Font::Regular, col);
        } else if all.len() == 1 && x + 300.0 < chips.w {
            ui.label(ui.at(chips, x, chips.w - x, chips.y + 6.0, 18.0), &tr("Load more models in Models to compare them on the same set."), 11.5, Font::Regular, t.muted);
        }
        let rest = rest.pad(0.0, 6.0, 0.0, 0.0);
        if !self.last_error.is_empty() {
            return error(ui, rest, &self.last_error.clone());
        }
        let Some(job) = self.job.as_mut() else {
            let quiz = crate::practice_data::of(std::path::Path::new(self.input.trim())).is_some();
            if quiz && can {
                if super::empty_button(ui, rest, &tr("40 questions are ready"), &tr("Each has three answers and one is right. The model's choice is the answer it finds likeliest, so guessing gives 33%. Every question is kept, and the wrong ones open in Failures."), &tr("Run the quiz")) {
                    self.start(ctx);
                }
                return;
            }
            return empty(ui, rest, &tr("No eval run yet"), &tr("One row per example. Multiple choice: prompt, choices, answer (index, letter or text). Classification: prompt and label. Exact match: prompt and answer (or answers). Perplexity: text. Any other field (source, language…) becomes metadata to slice the results by."));
        };
        let finished = job.done().cloned();
        if let Some(Err(e)) = &finished {
            return error(ui, rest, e);
        }
        let (k, msg) = job.progress.get();
        let l = self.snapshot();
        if l.models.is_empty() {
            return working(ui, rest, &if msg.is_empty() { tr("Reading the eval set") } else { msg }, k);
        }
        let task = l.task.unwrap_or(Task::Choice);
        // One card per model: the headline score so far, its interval, the running curve.
        let (cards, rest) = rest.take_top(118.0);
        let n = l.models.len().clamp(1, 4);
        let cols = cards.pad(0.0, 0.0, 0.0, 10.0).columns(n, 10.0);
        let head = eval::headline(task);
        for (i, (name, rows)) in l.models.iter().enumerate().take(4) {
            let c = cols[i];
            let sel = self.shown == i;
            ui.card(c);
            if sel {
                ui.canvas.stroke_round_rect(c, t.radius, 1.5, t.series);
            }
            if ui.clicked(c) {
                self.shown = i;
                self.table = Default::default();
            }
            let m = eval::summary(task, rows);
            let get = |k: &str| m.iter().find(|(x, _)| x == k).map(|(_, v)| *v).unwrap_or(0.0);
            let inner = c.inset(12.0);
            ui.label(Rect::new(inner.x, inner.y, inner.w, 16.0), name, 12.0, Font::Medium, t.ink);
            let big = if task == Task::Perplexity { format!("{:.2}", get(head)) } else { pct(get(head)) };
            ui.label(Rect::new(inner.x, inner.y + 20.0, inner.w, 28.0), &big, 22.0, Font::Bold, t.ink);
            let sub = match task {
                Task::Perplexity => trf("{} tokens", &[&crate::util::thousands(get("tokens") as u64)]),
                Task::Match => trf("± {} · contains {}", &[&pct(1.96 * get("exact_match_se")), &pct(get("contains"))]),
                _ => trf("± {} · normalised {}", &[&pct(1.96 * get("accuracy_se")), &pct(get("acc_norm"))]),
            };
            ui.label(Rect::new(inner.x, inner.y + 50.0, inner.w, 16.0), &sub, 11.0, Font::Regular, t.ink2);
            let done = rows.len();
            let bar = Rect::new(inner.x, inner.bottom() - 18.0, inner.w, 5.0);
            ui.canvas.fill_round_rect(bar, 2.5, t.track);
            ui.canvas.fill_round_rect(Rect::new(bar.x, bar.y, bar.w * (done as f32 / l.total.max(1) as f32), bar.h), 2.5, if done >= l.total { t.good } else { t.series });
            let status = if done >= l.total { trf("{} examples", &[&done]) } else if i == l.current && running { trf("{} of {} · {}/s", &[&done, &l.total, &format!("{:.1}", l.examples_per_second)]) } else { trf("{} of {}", &[&done, &l.total]) };
            ui.label(Rect::new(inner.x, inner.bottom() - 12.0, inner.w, 14.0), &status, 10.5, Font::Regular, t.muted);
            // The running score as a thin line along the card's right half.
            if task != Task::Perplexity && rows.len() > 2 && inner.w > 200.0 {
                let pr = Rect::new(inner.x + inner.w * 0.55, inner.y + 22.0, inner.w * 0.45, 40.0);
                let mut good = 0.0;
                let pts: Vec<(f32, f32)> = rows.iter().enumerate().map(|(k, r)| {
                    good += (r.get("correct").and_then(Json::as_bool) == Some(true)) as u8 as f32;
                    (pr.x + pr.w * k as f32 / (rows.len() - 1) as f32, pr.bottom() - pr.h * good / (k + 1) as f32)
                }).collect();
                ui.canvas.line(pr.x, pr.bottom(), pr.right(), pr.bottom(), 1.0, t.grid);
                for w in pts.windows(2) {
                    ui.canvas.line(w[0].0, w[0].1, w[1].0, w[1].1, 1.5, t.series);
                }
            }
        }
        // The run as a picture: every example a tile, green where the model was right, in the
        // order they were asked. They fill in while the run goes; the newest one rings.
        let seen: Vec<Json> = l.models.get(self.shown).map(|m| m.1.clone()).unwrap_or_default();
        let mut jump = None;
        let rest = if task != Task::Perplexity && !seen.is_empty() && rest.h > 380.0 {
            let (wall, rest) = rest.take_top((rest.h - 230.0).clamp(96.0, 520.0));
            let wall = wall.pad(0.0, 0.0, 0.0, 10.0);
            crate::components::stagecraft::ground(ui, wall);
            let room = wall.inset(12.0);
            let total = l.total.max(seen.len()).max(1);
            let mut side = (room.w * room.h / total as f32).sqrt().clamp(5.0, 90.0).floor();
            while ((room.w / side).floor() * (room.h / side).floor()) < total as f32 && side > 3.0 {
                side -= 1.0;
            }
            let per = ((room.w / side).floor() as usize).max(1);
            let lines = total.div_ceil(per);
            let (x0, y0) = ((room.w - per.min(total) as f32 * side) / 2.0, room.y + (room.h - lines as f32 * side).max(0.0) / 2.0);
            let pulse = (ui.input.time * 2.4).fract() as f32;
            for k in 0..total {
                let cell = ui.at(room, x0 + (k % per) as f32 * side, side - 2.0, y0 + (k / per) as f32 * side, side - 2.0);
                let Some(r) = seen.get(k) else {
                    ui.canvas.fill_round_rect(cell, (side / 4.0).min(5.0), t.track.with_alpha(0.6));
                    continue;
                };
                let right = r.get("correct").and_then(Json::as_bool) == Some(true);
                let c = if right { t.good } else { t.critical };
                ui.canvas.fill_round_rect(cell, (side / 4.0).min(5.0), c.with_alpha(if right { 0.75 } else { 0.9 }));
                if running && k + 1 == seen.len() {
                    ui.canvas.stroke_round_rect(Rect::new(cell.x - 2.0 - 4.0 * pulse, cell.y - 2.0 - 4.0 * pulse, cell.w + 4.0 + 8.0 * pulse, cell.h + 4.0 + 8.0 * pulse), 6.0, 1.5, c.with_alpha(0.8 * (1.0 - pulse)));
                    ui.state.animating = true;
                }
                if ui.hover(cell) {
                    ui.canvas.stroke_round_rect(cell, (side / 4.0).min(5.0), 1.6, t.ink);
                    ui.tooltip(cell, format!("{} · {}", k + 1, s(r, "prompt").replace('\n', " ").chars().take(120).collect::<String>()));
                    if ui.clicked(cell) {
                        jump = Some(k);
                    }
                }
            }
            rest
        } else {
            rest
        };
        // Hand-offs once a run is done.
        let (acts, rest) = rest.take_top(40.0);
        if let Some(Ok(res)) = &finished {
            let first = arr(res, "models").get(self.shown).cloned().unwrap_or(Json::Null);
            let mut x = 0.0;
            let preds = s(&first, "predictions_file").to_string();
            if !preds.is_empty() {
                let lab = tr("Open in Calibration");
                let w = ui.button_width(&lab).max(150.0);
                if ui.button(ui.at(acts, x, w, acts.y, 30.0), &lab, ButtonKind::Normal) {
                    ctx.open_in("Calibration", crate::workspace::Target::new().action("analyse", obj! { "file" => preds }));
                }
                x += w + 10.0;
            }
            let lab = tr("Explore failures");
            let w = ui.button_width(&lab).max(150.0);
            if ui.button(ui.at(acts, x, w, acts.y, 30.0), &lab, ButtonKind::Primary) {
                ctx.open_in("Failures", crate::workspace::Target::new().action("open", obj! { "run" => s(&first, "record").to_string() }));
            }
            x += w + 16.0;
            ui.label(ui.at(acts, x, acts.w - x, acts.y + 6.0, 18.0), &trf("Saved to the results history as {}", &[&s(&first, "record")]), 11.0, Font::Regular, t.muted);
        } else {
            ui.label(ui.at(acts, 0.0, acts.w, acts.y + 6.0, 18.0), &msg, 11.5, Font::Regular, t.ink2);
        }
        // Every example of the chosen model.
        let rows: Vec<Json> = l.models.get(self.shown).map(|m| m.1.clone()).unwrap_or_default();
        ui.card(rest);
        use crate::components::table::{Column, Value};
        let cols: Vec<Column> = match task {
            Task::Perplexity => vec![Column::new(mark("Row"), 0.08), Column::new(mark("Text"), 0.62), Column::new(mark("Tokens"), 0.12), Column::new(mark("Perplexity"), 0.18)],
            Task::Match => vec![Column::new(mark("Row"), 0.07), Column::new(mark("Prompt"), 0.4), Column::new(mark("Expected"), 0.17), Column::new(mark("Got"), 0.2), Column::new(mark("Right"), 0.08), Column::new(mark("Contains"), 0.08)],
            _ => vec![Column::new(mark("Row"), 0.07), Column::new(mark("Prompt"), 0.43), Column::new(mark("Expected"), 0.16), Column::new(mark("Predicted"), 0.16), Column::new(mark("Confidence"), 0.1), Column::new(mark("Right"), 0.08)],
        };
        let cell = |ri: usize, c: usize| -> Value {
            let r = &rows[ri];
            let one = |p: &str| p.replace('\n', " ⏎ ").chars().take(160).collect::<String>();
            let choice = |k: &str| {
                let i = r.get(k).and_then(Json::as_i64).unwrap_or(0) as usize;
                arr(r, "choices").get(i).and_then(Json::as_str).unwrap_or("").to_string()
            };
            match (task, c) {
                (_, 0) => Value::Num(f(r, "i") + 1.0, format!("{}", f(r, "i") as i64 + 1)),
                (_, 1) => Value::Text(one(s(r, "prompt"))),
                (Task::Perplexity, 2) => Value::Num(f(r, "tokens"), format!("{}", f(r, "tokens"))),
                (Task::Perplexity, _) => Value::Num(f(r, "perplexity"), format!("{:.2}", f(r, "perplexity"))),
                (Task::Match, 2) => Value::Text(arr(r, "answers").iter().filter_map(Json::as_str).collect::<Vec<_>>().join(" | ")),
                (Task::Match, 3) => Value::Text(one(s(r, "output"))),
                (Task::Match, 4) => Value::Check(r.get("correct").and_then(Json::as_bool) == Some(true)),
                (Task::Match, _) => Value::Check(r.get("contains").and_then(Json::as_bool) == Some(true)),
                (_, 2) => Value::Text(choice("gold")),
                (_, 3) => Value::Text(choice("pred")),
                (_, 4) => Value::Num(f(r, "confidence"), pct(f(r, "confidence"))),
                _ => Value::Check(r.get("correct").and_then(Json::as_bool) == Some(true)),
            }
        };
        let ev = self.table.draw(ui, ctx, "eval-rows", rest.inset(6.0), &cols, rows.len(), 28.0, &cell, None);
        if let (Some(i), Some(Ok(res))) = (ev.activated.or(jump), &finished) {
            let rec = arr(res, "models").get(self.shown).map(|m| s(m, "record").to_string()).unwrap_or_default();
            ctx.open_in("Failures", crate::workspace::Target::new().action("open", obj! { "run" => rec, "row" => i }));
        }
    }
}
