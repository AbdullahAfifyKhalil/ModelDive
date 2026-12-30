//! Train → Fine-tune: LoRA / QLoRA / DPO / SimPO / ORPO on the open language model. A recipe
//! (method, target modules, rank, alpha, dropout, rsLoRA, steps, accumulation, sequence length,
//! checkpointing), a before-run estimate (memory by part with and without checkpointing, probed
//! time per step), the live run (loss, adapter norm per module kind, reward margins for
//! preference methods, eval prompts answered by the base and by the tuned model side by side),
//! then: open in Chat with the adapter hot-swapped (no reload), compare base vs tuned on the
//! same prompts, export the adapter / a merged model / a GGUF. The job is `finetune_job`.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::train::finetune::{Event, StepEvent};
use modeldive_engine::train::run::Control;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::stat;
use crate::components::{act, pill_width, small_pill};
use crate::finetune_job::{self, Msg, Plan};
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, trf};
use crate::util::bytes;
use crate::Ctx;

pub const METHOD_NAMES: [&str; 6] = ["LoRA", "QLoRA", "DPO", "SimPO", "ORPO", mark("Full fine-tune")];
pub const MODULES: [&str; 7] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
const FIELDS: [(&str, &str); 8] = [
    ("r", mark("Rank")),
    ("lora_alpha", "Alpha"),
    ("lora_dropout", mark("Dropout")),
    ("lr", mark("Learning rate")),
    ("steps", mark("Steps")),
    ("accum", mark("Accumulation")),
    ("seq_len", mark("Tokens per window")),
    ("beta", "β"),
];

#[derive(Default)]
struct Live {
    ready: Option<Msg>,
    est: Option<modeldive_engine::train::finetune::Estimate>,
    steps: Vec<StepEvent>,
    evals: Vec<(usize, f32)>,
    samples: Vec<(usize, Vec<String>)>,
    checkpoints: Vec<(usize, PathBuf)>,
    done: Option<(usize, f64, bool)>,
    failed: Option<String>,
    recorded: bool,
}

pub struct FineTune {
    method: usize,
    pub dataset: String,
    modules: [bool; 7],
    rslora: bool,
    ckpt: bool,
    fields: Vec<String>,
    warmup: String,
    weight_decay: String,
    advanced: bool,
    prompts: String,
    estimate: Option<Job<Json>>,
    stream: Option<Stream<Msg>>,
    control: Arc<Control>,
    live: Live,
    started: Option<std::time::Instant>,
    label: String,
    adapter: Option<PathBuf>,
    compare: Option<Job<Vec<(String, String, String)>>>,
    export: Option<Job<Json>>,
    pub pause_at: Option<usize>,
    pub auto_done: bool,
    pending_browse: bool,
}

impl Default for FineTune {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok();
        let mut f = FineTune {
            method: 0,
            dataset: env("MODELDIVE_FT_DATA").unwrap_or_default(),
            modules: [true; 7],
            rslora: false,
            ckpt: true,
            fields: ["16", "32", "0.05", "0.0002", "200", "4", "256", "0.1"].iter().map(|s| s.to_string()).collect(),
            warmup: "5".into(),
            weight_decay: "0.01".into(),
            advanced: false,
            prompts: env("MODELDIVE_FT_PROMPTS").unwrap_or_else(|| "Write a haiku about the sea.|Explain what a CPU does in one sentence.".into()),
            estimate: None,
            stream: None,
            control: Arc::new(Control::default()),
            live: Live::default(),
            started: None,
            label: String::new(),
            adapter: env("MODELDIVE_FT_ADAPTER").map(PathBuf::from),
            compare: None,
            export: None,
            pause_at: env("MODELDIVE_TRAIN_PAUSE_AT").and_then(|v| v.parse().ok()),
            auto_done: false,
            pending_browse: false,
        };
        if let Some(r) = env("MODELDIVE_FT_RECIPE").and_then(|r| Json::parse(&r).ok()) {
            f.set(&r);
        }
        f
    }
}

fn method_id(k: usize) -> &'static str {
    ["lora", "qlora", "dpo", "simpo", "orpo", "full"][k.min(5)]
}

impl FineTune {
    pub fn running(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| s.open)
    }
    pub fn paused(&self) -> bool {
        self.control.pause.load(Ordering::Relaxed)
    }
    pub fn busy(&self) -> bool {
        (!self.auto_done && std::env::var_os("MODELDIVE_AUTOSTART").is_some() && std::env::var_os("MODELDIVE_FT_COMPARE").is_some())
            || self.running() || self.estimate.as_ref().is_some_and(|j| j.result.is_none()) || self.compare.as_ref().is_some_and(|j| j.result.is_none()) || self.export.as_ref().is_some_and(|j| j.result.is_none())
    }
    /// Full fine-tune is the Recipe tab's path (the whole model trained).
    pub fn wants_full(&self) -> bool {
        self.method == 5
    }
    /// Take any pending "Browse dataset…" request so `Train` can open the OS file picker.
    pub fn take_browse(&mut self) -> bool {
        std::mem::replace(&mut self.pending_browse, false)
    }

    pub fn set(&mut self, a: &Json) {
        if let Some(m) = a.get("method").and_then(Json::as_str) {
            self.method = ["lora", "qlora", "dpo", "simpo", "orpo", "full"].iter().position(|x| *x == m).unwrap_or(self.method);
        }
        let l = a.get("lora").unwrap_or(a);
        for (i, (k, _)) in FIELDS.iter().enumerate() {
            if let Some(v) = l.get(k).or_else(|| a.get(k)) {
                self.fields[i] = match v {
                    Json::Str(s) => s.clone(),
                    other => other.to_compact(),
                };
            }
        }
        if let Some(t) = l.get("target_modules").and_then(Json::as_array) {
            let names: Vec<&str> = t.iter().filter_map(Json::as_str).collect();
            for (i, m) in MODULES.iter().enumerate() {
                self.modules[i] = names.contains(m) || names.contains(&"all-linear");
            }
        }
        if let Some(b) = l.get("use_rslora").and_then(Json::as_bool) {
            self.rslora = b;
        }
        if let Some(b) = a.get("checkpointing").and_then(Json::as_bool) {
            self.ckpt = b;
        }
        if let Some(d) = a.get("dataset").and_then(Json::as_str) {
            self.dataset = d.to_string();
        }
        if let Some(v) = a.get("warmup") {
            self.warmup = match v {
                Json::Str(s) => s.clone(),
                other => other.to_compact(),
            };
        }
        if let Some(v) = a.get("weight_decay") {
            self.weight_decay = match v {
                Json::Str(s) => s.clone(),
                other => other.to_compact(),
            };
        }
        if let Some(p) = a.get("prompts") {
            self.prompts = match p {
                Json::Array(v) => v.iter().filter_map(Json::as_str).collect::<Vec<_>>().join("|"),
                Json::Str(s) => s.clone(),
                _ => self.prompts.clone(),
            };
        }
    }

    pub fn recipe(&self) -> Json {
        let f = |i: usize| self.fields[i].trim().parse::<f64>().ok();
        let targets: Vec<Json> = MODULES.iter().zip(self.modules).filter(|(_, on)| *on).map(|(m, _)| Json::from(*m)).collect();
        let mut lora = obj! { "target_modules" => Json::Array(targets), "use_rslora" => self.rslora };
        for (i, k) in ["r", "lora_alpha", "lora_dropout"].iter().enumerate() {
            if let Some(v) = f(i) {
                lora.insert(*k, v);
            }
        }
        let warmup = self.warmup.trim().parse::<i64>().unwrap_or(5);
        let mut j = obj! { "method" => method_id(self.method), "lora" => lora, "checkpointing" => self.ckpt, "eval_every" => 25, "sample_every" => 25, "sample_tokens" => 48, "schedule" => "cosine", "warmup" => warmup };
        if let Ok(wd) = self.weight_decay.trim().parse::<f64>() {
            j.insert("weight_decay", wd);
        }
        for (i, (k, _)) in FIELDS.iter().enumerate().skip(3) {
            if let Some(v) = f(i) {
                if ["lr", "beta"].contains(k) {
                    j.insert(*k, v);
                } else {
                    j.insert(*k, v as i64);
                }
            }
        }
        j
    }

    /// What is wrong with a value of the recipe, in words.
    fn field_problem(&self, i: usize) -> Option<String> {
        use modeldive_engine::train::keys;
        let (key, label) = FIELDS[i];
        let v = self.fields[i].trim();
        if (key == "beta" && !(2..5).contains(&self.method)) || (v.is_empty() && !matches!(key, "r" | "lr" | "steps")) {
            return None;
        }
        let want = if key == "steps" { keys::Want::Whole(1) } else { keys::want(&keys::FINETUNE, key)? };
        super::train::problem_with(want, key, &tr(label), v)
    }

    /// Why the run cannot start as it stands (besides a missing model).
    fn blocked(&self) -> Option<String> {
        let d = self.dataset.trim();
        if d.is_empty() {
            return Some(tr("Choose a dataset (open one in Datasets, or type its path)."));
        }
        if !Path::new(d).exists() {
            return Some(trf("There is no file at {}", &[&d]));
        }
        if !self.modules.iter().any(|m| *m) {
            return Some(tr("Choose at least one target module."));
        }
        (0..FIELDS.len()).find_map(|i| self.field_problem(i))
    }

    fn prompt_list(&self) -> Vec<String> {
        self.prompts.split('|').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    }

    fn plan(&self, ctx: &Ctx) -> Result<Plan, String> {
        let m = ctx.model.as_ref().ok_or_else(|| tr("Open a language model first."))?;
        if let Some(why) = self.blocked() {
            return Err(why);
        }
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        Ok(Plan { model: m.path.clone(), data: PathBuf::from(self.dataset.trim()), recipe: self.recipe(), out_dir: crate::settings::dir().join("train").join(format!("finetune-{stamp}")), prompts: self.prompt_list(), resume: None })
    }

    pub fn start_estimate(&mut self, ctx: &Ctx) -> Result<(), String> {
        let plan = self.plan(ctx)?;
        self.estimate = Some(
            Job::spawn_model(move |p| {
                let (e, train, val, modules) = finetune_job::estimate(&plan, &|k, m| p.set(k as f32, m.to_string())).map_err(|e| e.to_string())?;
                let mut j = e.to_json();
                j.insert("train", train);
                j.insert("val", val);
                j.insert("modules", modules.len());
                j.insert("budget", crate::train_job::memory_budget() as f64);
                Ok(j)
            })
            .named(&tr("Estimating the run")),
        );
        Ok(())
    }

    pub fn start(&mut self, ctx: &Ctx) -> Result<String, String> {
        if self.running() {
            return Err(tr("A run is going; stop it first."));
        }
        let plan = self.plan(ctx)?;
        self.control = Arc::new(Control::default());
        self.live = Live::default();
        self.label = plan.label();
        self.started = Some(std::time::Instant::now());
        self.adapter = Some(plan.out_dir.join("adapter"));
        let control = self.control.clone();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    if let Err(e) = finetune_job::run_plan(&plan, &control, &|m| send(m), &|k, m| p.set(k as f32, m.to_string())) {
                        send(Msg::Failed(e.to_string()));
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Fine-tuning")),
        );
        Ok(trf("Training {} started", &[&self.label]))
    }

    pub fn pause(&mut self, on: bool) {
        self.control.pause.store(on, Ordering::Relaxed);
        if !on {
            self.pause_at = None;
        }
    }
    pub fn stop(&mut self) {
        self.control.pause.store(false, Ordering::Relaxed);
        self.control.stop.store(true, Ordering::Relaxed);
    }

    pub fn reset(&mut self) {
        self.control.pause.store(false, Ordering::Relaxed);
        self.control.stop.store(true, Ordering::Relaxed);
        self.control = Arc::new(Control::default());
        self.estimate = None;
        self.stream = None;
        self.live = Live::default();
        self.started = None;
        self.label.clear();
        self.compare = None;
        self.export = None;
    }

    pub fn set_adapter(&mut self, p: PathBuf) {
        self.adapter = Some(p);
    }

    /// Hot-swaps the run's adapter into the Chat engine and opens Chat.
    pub fn open_chat(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        let dir = self.adapter.clone().filter(|d| d.join("adapter_model.safetensors").exists()).ok_or_else(|| tr("No adapter yet: run a fine-tune first."))?;
        let path = ctx.model.as_ref().map(|m| m.path.clone()).ok_or_else(|| tr("Open a language model first."))?;
        let engine = ctx.model.as_mut().and_then(|m| m.engine()).ok_or_else(|| tr("The model is still loading; try again in a moment."))?;
        let n = finetune_job::hot_swap(&engine.model, &path, Some(&dir)).map_err(|e| e.to_string())?;
        *finetune_job::ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.clone());
        let t = crate::workspace::Target { prompt: self.prompt_list().into_iter().next(), ..Default::default() };
        ctx.open_in("Chat", t);
        Ok(format!("adapter with {n} modules hot-swapped into Chat"))
    }

    /// Base vs tuned answers to the eval prompts with the Chat engine (adapter off, then on).
    pub fn start_compare(&mut self, ctx: &mut Ctx) -> Result<(), String> {
        let dir = self.adapter.clone().filter(|d| d.join("adapter_model.safetensors").exists()).ok_or_else(|| tr("No adapter yet: run a fine-tune first."))?;
        let path = ctx.model.as_ref().map(|m| m.path.clone()).ok_or_else(|| tr("Open a language model first."))?;
        let engine = ctx.model.as_mut().and_then(|m| m.engine()).ok_or_else(|| tr("The model is still loading; try again in a moment."))?;
        let prompts = self.prompt_list();
        self.compare = Some(
            Job::spawn_model(move |p| {
                use modeldive_engine::train::lora::{qk_permuted, Adapter};
                let ad = Adapter::load_peft(&engine.model, &dir, qk_permuted(&engine.model, &path)).map_err(|e| e.to_string())?;
                let chat = modeldive_engine::train::finetune::Chat { tok: &engine.tokenizer, template: engine.template.clone() };
                let mut eos = engine.tokenizer.eos.clone();
                if let Some(id) = engine.tokenizer.id("<|im_end|>") {
                    eos.push(id);
                }
                let mut out = Vec::new();
                for (i, q) in prompts.iter().enumerate() {
                    p.set(i as f32 / prompts.len().max(1) as f32, q.clone());
                    let msgs = [modeldive_engine::template::Message { role: "user".into(), content: q.clone() }];
                    let ids = chat.ids_chat(&chat.render(&msgs, true).map_err(|e| e.to_string())?);
                    let a = modeldive_engine::train::finetune::generate_with(&engine.model, None, &ids, 64, &eos).map_err(|e| e.to_string())?;
                    let b = modeldive_engine::train::finetune::generate_with(&engine.model, Some(&ad), &ids, 64, &eos).map_err(|e| e.to_string())?;
                    out.push((q.clone(), engine.tokenizer.decode(&a, true), engine.tokenizer.decode(&b, true)));
                }
                Ok(out)
            })
            .named(&tr("Comparing base and tuned")),
        );
        Ok(())
    }

    /// Export the adapter merged into the base (and optionally as a GGUF).
    pub fn start_export(&mut self, ctx: &Ctx, gguf: Option<String>) -> Result<(), String> {
        let dir = self.adapter.clone().filter(|d| d.join("adapter_model.safetensors").exists()).ok_or_else(|| tr("No adapter yet: run a fine-tune first."))?;
        let base = ctx.model.as_ref().map(|m| m.path.clone()).ok_or_else(|| tr("Open a language model first."))?;
        let out = dir.parent().unwrap_or(Path::new(".")).join("merged");
        self.export = Some(
            Job::spawn_model(move |p| finetune_job::export(&base, &dir, &out, gguf.as_deref(), &|k, m| p.set(k as f32, m.to_string())).map_err(|e| e.to_string())).named(&tr("Exporting the fine-tuned model")),
        );
        Ok(())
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
                    if let Some((_, _, acc)) = e.rewards {
                        v.push(("reward accuracy", acc as f64));
                    }
                    crate::recordings::push("Train", &self.label, &model, e.step, -1.0, "", &v);
                    self.live.steps.push(e)
                }
                Msg::Event(Event::Eval { step, loss, .. }) => self.live.evals.push((step, loss)),
                Msg::Event(Event::Samples { step, texts }) => self.live.samples.push((step, texts)),
                Msg::Event(Event::Checkpoint { step, path }) => self.live.checkpoints.push((step, path)),
                Msg::Event(Event::Done { steps, seconds, stopped }) => self.live.done = Some((steps, seconds, stopped)),
                Msg::Estimate(e) => self.live.est = Some(e),
                Msg::Failed(e) => self.live.failed = Some(e),
                r @ Msg::Ready { .. } => self.live.ready = Some(r),
            }
        }
        if !open && !self.live.recorded && (self.live.done.is_some() || self.live.failed.is_some()) {
            crate::recordings::finish("Train");
        }
        if !open && !self.live.recorded && self.live.done.is_some() && !self.live.steps.is_empty() {
            self.live.recorded = true;
            let secs = self.started.map_or(0.0, |t| t.elapsed().as_secs_f64());
            let model = ctx.model.as_ref().map(|m| m.path.to_string_lossy().to_string()).unwrap_or_default();
            let rec = finetune_job::record(&self.label, &model, &self.live.steps, &self.live.evals, secs, &self.recipe(), obj! { "dataset" => self.dataset.as_str(), "adapter" => self.adapter.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default() });
            crate::results::append(&rec);
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump(ctx);
        for j in [&mut self.estimate, &mut self.export].into_iter().flatten() {
            j.running();
        }
        if let Some(j) = self.compare.as_mut() {
            j.running();
        }
        if !self.auto_done && std::env::var_os("MODELDIVE_AUTOSTART").is_some() && !self.dataset.is_empty() {
            // Comparing needs the Chat engine: wait until it has loaded.
            if std::env::var_os("MODELDIVE_FT_COMPARE").is_some() && ctx.model.as_mut().and_then(|m| m.engine()).is_none() {
                return self.draw_wait(ui, ctx, r);
            }
            self.auto_done = true;
            let r = if std::env::var_os("MODELDIVE_TRAIN_ESTIMATE").is_some() {
                self.start_estimate(ctx).map(|_| String::new())
            } else if std::env::var_os("MODELDIVE_FT_COMPARE").is_some() {
                self.start_compare(ctx).map(|_| String::new())
            } else {
                self.start(ctx)
            };
            if let Err(e) = r {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        let lw = (r.w * 0.42).clamp(280.0, 480.0).min((r.w - 220.0).max(240.0));
        let (left, right) = if ui.state.rtl {
            let (l, rest) = r.take_right(lw);
            (l, Rect::new(rest.x, rest.y, (rest.w - 16.0).max(160.0), rest.h))
        } else {
            let (l, rest) = r.take_left(lw);
            (l, Rect::new(rest.x + 16.0, rest.y, (rest.w - 16.0).max(160.0), rest.h))
        };
        self.draw_recipe(ui, ctx, left);
        if self.stream.is_some() || self.compare.is_some() {
            self.draw_live(ui, ctx, right);
        } else {
            self.draw_estimate(ui, ctx, right);
        }
    }

    fn draw_wait(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let lw = (r.w * 0.42).clamp(280.0, 480.0).min((r.w - 220.0).max(240.0));
        let left = if ui.state.rtl { r.take_right(lw).0 } else { r.take_left(lw).0 };
        self.draw_recipe(ui, ctx, left);
    }

    fn draw_recipe(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = if t.dark { Color::hex(0xf472b6) } else { Color::hex(0xdb2777) };
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        let warn_col = if t.dark { Color::hex(0xfbbf24) } else { Color::hex(0xb45309) };
        let model = ctx.model.as_ref().and_then(|m| m.path.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let has_model = !model.is_empty();
        let fits = ctx.model.as_ref().is_none_or(|m| crate::finetune_job::covers(m.source.as_ref()));
        let ok_col = if fits { ok_col } else { warn_col };
        let panel_title = if has_model {
            trf("Fine-tune {}", &[&model])
        } else {
            tr("LLM Fine-tune Studio")
        };
        let inner_box = ui.panel(r, &panel_title);
        ui.scroll(id("ft-recipe-scroll"), inner_box, |ui, inner| {
        let lw = if inner.w < 320.0 { 86.0 } else { 112.0 };
        let mut y = inner.y;

        // 1) Base Model connection banner so users immediately know whether a model is ready.
        if has_model {
            let banner = Rect::new(inner.x, y, inner.w, 42.0);
            ui.canvas.fill_round_rect(banner, 9.0, ok_col.with_alpha(if t.dark { 0.14 } else { 0.08 }));
            ui.canvas.stroke_round_rect(banner, 9.0, 1.0, ok_col.with_alpha(if t.dark { 0.40 } else { 0.32 }));
            let dot = ui.at(banner, 12.0, 8.0, banner.y + 17.0, 8.0);
            ui.canvas.fill_circle(dot.x + 4.0, dot.y + 4.0, 4.0, ok_col);
            ui.label(ui.at(banner, 28.0, (banner.w - 40.0).max(40.0), banner.y + 5.0, 16.0), &model, 12.0, Font::Bold, t.ink);
            ui.label(ui.at(banner, 28.0, (banner.w - 40.0).max(40.0), banner.y + 22.0, 14.0), &if fits { tr("Base weights ready for low-rank adapters") } else { tr("This kind of model cannot be fine-tuned here yet") }, 10.5, Font::Regular, ok_col);
            y += banner.h + 14.0;
        } else {
            let banner = Rect::new(inner.x, y, inner.w, 76.0);
            ui.canvas.fill_round_rect(banner, 9.0, warn_col.with_alpha(if t.dark { 0.13 } else { 0.075 }));
            ui.canvas.stroke_round_rect(banner, 9.0, 1.0, warn_col.with_alpha(if t.dark { 0.40 } else { 0.32 }));
            let bar = ui.at(banner, 0.0, 3.5, banner.y + 8.0, banner.h - 16.0);
            ui.canvas.fill_round_rect(bar, 1.75, warn_col);
            ui.label(ui.at(banner, 14.0, (banner.w - 24.0).max(60.0), banner.y + 8.0, 16.0), &tr("No language model open yet"), 12.0, Font::Bold, t.ink);
            ui.label(ui.at(banner, 14.0, (banner.w - 24.0).max(60.0), banner.y + 24.0, 14.0), &tr("Open a local GGUF / safetensors model or grab one from Model Zoo."), 10.5, Font::Regular, t.ink2);
            let open_l = tr("Open Model…");
            let zoo_l = tr("Model Zoo");
            let ow = ui.button_width(&open_l).clamp(96.0, 140.0);
            let zw = ui.button_width(&zoo_l).clamp(84.0, 120.0);
            if ui.button(ui.at(banner, 14.0, ow, banner.y + 42.0, 26.0), &open_l, ButtonKind::Primary) {
                modeldive_ui::request_open(true);
            }
            if 14.0 + ow + 8.0 + zw <= banner.w - 10.0
                && ui.button(ui.at(banner, 14.0 + ow + 8.0, zw, banner.y + 42.0, 26.0), &zoo_l, ButtonKind::Normal)
            {
                ctx.open_in("Model zoo", crate::workspace::Target::new());
            }
            y += banner.h + 14.0;
        }

        // 2) 1-click starter recipes (global Simple/Advanced mode controls detailed knobs below).
        self.advanced = ctx.settings.is_advanced();
        ui.label(ui.at(inner, 0.0, inner.w, y, 18.0), &tr("Quick recipes"), 11.5, Font::Bold, t.muted);
        y += 22.0;
        const PRESETS: [(&str, usize, &str, &str, &str, &str); 4] = [
            (mark("Fast LoRA"), 0, "8", "16", "0.0002", "100"),
            (mark("Balanced LoRA"), 0, "16", "32", "0.0002", "200"),
            (mark("QLoRA 4-bit"), 1, "16", "32", "0.0002", "200"),
            (mark("DPO Align"), 2, "16", "32", "0.00005", "150"),
        ];
        let p_ws: Vec<(String, f32)> = PRESETS
            .iter()
            .map(|(lbl, ..)| {
                let text = tr(lbl);
                let pw = pill_width(ui, &text);
                (text, pw)
            })
            .collect();
        let p_tot: f32 = p_ws.iter().map(|(_, pw)| *pw).sum::<f32>() + (PRESETS.len().saturating_sub(1)) as f32 * 6.0;
        let mut pick_p: Option<usize> = None;
        crate::components::hstrip(ui, id("ft-quick-recipes"), Rect::new(inner.x, y, inner.w, 26.0), p_tot, t.surface, |ui, sr, sx| {
            let mut px = 0.0f32;
            for (i, (&(_, meth, rank, _, _, steps), (text, pw))) in PRESETS.iter().zip(&p_ws).enumerate() {
                let active = self.method == meth && self.fields[0] == rank && self.fields[4] == steps;
                if small_pill(ui, ui.at(sr, px - sx, *pw, sr.y + 1.0, 24.0), text, active, None) {
                    pick_p = Some(i);
                }
                px += *pw + 6.0;
            }
        });
        if let Some(i) = pick_p {
            let (_, meth, rank, alpha, lr, steps) = PRESETS[i];
            self.method = meth;
            self.fields[0] = rank.into();
            self.fields[1] = alpha.into();
            self.fields[3] = lr.into();
            self.fields[4] = steps.into();
            self.fields[5] = "4".into();
            self.fields[6] = "256".into();
            if meth == 2 {
                self.fields[7] = "0.1".into();
            }
        }
        y += 36.0;

        let row = |ui: &mut Ui, y: f32, label: &str| ui.label(ui.at(inner, 0.0, lw, y + 6.0, 20.0), label, 12.0, Font::Regular, t.muted);
        let meth_lbl = tr("Method");
        let mlw = ui.text_width(&meth_lbl, 12.0, Font::Regular).min(lw - 22.0);
        ui.label(ui.at(inner, 0.0, mlw + 4.0, y + 6.0, 20.0), &meth_lbl, 12.0, Font::Regular, t.muted);
        let info_r = ui.at(inner, mlw + 6.0, 16.0, y + 7.0, 16.0);
        crate::components::help::info_at(ui, info_r.x, info_r.y, &meth_lbl, || {
            "### Fine-Tuning Method\n- **LoRA / QLoRA**: Trains lightweight low-rank adapters (`r`, `alpha`) while freezing base weights.\n- **DPO / SimPO / ORPO**: Preference alignment on `(prompt, chosen, rejected)` pairs.\n- **Full fine-tune**: Updates every weight (configure on the Recipe tab).".into()
        });
        let opts: Vec<String> = METHOD_NAMES.iter().map(|s| tr(s)).collect();
        if let Some(k) = act::dropdown(ui, "finetune", 0x7B_01, ui.at(inner, lw, (inner.w - lw).max(80.0), y, 30.0), &opts, self.method) {
            self.method = k;
        }
        y += 38.0;

        // 3) Dataset path + native Browse… picker button.
        row(ui, y, &tr("Dataset"));
        if self.dataset.is_empty() {
            if let Some(d) = &ctx.ws.dataset {
                self.dataset = d.clone();
            }
        }
        let browse_lbl = tr("Browse…");
        let brw = ui.button_width(&browse_lbl).clamp(66.0, 92.0);
        let ds_w = (inner.w - lw - brw - 6.0).max(70.0);
        let mut v = self.dataset.clone();
        act::text_field(ui, "finetune", 0x7B_02, ui.at(inner, lw, ds_w, y, 30.0), &mut v, "chat.jsonl");
        self.dataset = v;
        if ui.button(ui.at(inner, lw + ds_w + 6.0, brw, y, 30.0), &browse_lbl, ButtonKind::Normal) {
            self.pending_browse = true;
        }
        y += 36.0;
        let is_pref = (2..5).contains(&self.method);
        let hint = if is_pref { tr("Rows with prompt, chosen and rejected (text or messages); the frozen base is the reference.") } else { tr("Rows with messages, prompt + completion, instruction + output, or text; loss on the assistant's tokens.") };
        let hh = ui.paragraph(Rect::new(inner.x, y, inner.w, 40.0), &hint, 11.0, Font::Regular, t.muted);
        y += hh + 6.0;
        if !is_pref {
            let (chosen, h) = crate::components::practice::row(ui, Rect::new(inner.x, y, inner.w, 24.0), &["chat"]);
            match chosen {
                Some(Ok(p)) => self.dataset = p,
                Some(Err(e)) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                None => {}
            }
            y += h + 6.0;
        }

        // 4) Core LoRA parameters in a crisp 2x2 grid (Rank, Alpha, Learning rate, Steps).
        ui.canvas.fill_rect(Rect::new(inner.x, y, inner.w, 1.0), t.border.with_alpha(if t.dark { 0.35 } else { 0.45 }));
        y += 10.0;
        let half = (inner.w - 12.0) / 2.0;
        let field_w = 82.0f32.min(half * 0.52);
        let core_slots = [(0usize, FIELDS[0].1), (1usize, FIELDS[1].1), (3usize, FIELDS[3].1), (4usize, FIELDS[4].1)];
        for (slot, (idx, label)) in core_slots.into_iter().enumerate() {
            let col_off = (slot % 2) as f32 * (half + 12.0);
            let yy = y + (slot / 2) as f32 * 34.0;
            ui.label(ui.at(inner, col_off, (half - field_w - 4.0).max(24.0), yy + 6.0, 20.0), &tr(label), 12.0, Font::Regular, t.muted);
            let mut v = self.fields[idx].clone();
            let field = ui.at(inner, col_off + half - field_w, field_w, yy, 28.0);
            act::text_field(ui, "finetune", 0x7B_10 + idx as u64, field, &mut v, "");
            self.fields[idx] = v;
            if let Some(why) = self.field_problem(idx) {
                ui.canvas.stroke_round_rect(field, 6.0, 1.6, t.critical);
                ui.tooltip(field, why);
            }
        }
        y += 74.0;

        if self.advanced {
            ui.label(ui.at(inner, 0.0, inner.w, y, 18.0), &tr("Target modules"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            let cw = (inner.w - 8.0) / 4.0;
            for (i, m) in MODULES.iter().enumerate() {
                let rr = ui.at(inner, (i % 4) as f32 * cw, cw - 4.0, y + (i / 4) as f32 * 26.0, 24.0);
                let mut on = self.modules[i];
                act::checkbox(ui, "finetune", rr, m.trim_end_matches("_proj"), &mut on);
                self.modules[i] = on;
            }
            y += 56.0;
            let mut slot = 0usize;
            for (i, (key, label)) in FIELDS.iter().enumerate() {
                if matches!(i, 0 | 1 | 3 | 4) || (*key == "beta" && !is_pref) {
                    continue;
                }
                let col_off = (slot % 2) as f32 * (half + 12.0);
                let yy = y + (slot / 2) as f32 * 34.0;
                ui.label(ui.at(inner, col_off, (half - field_w - 4.0).max(24.0), yy + 6.0, 20.0), &tr(label), 12.0, Font::Regular, t.muted);
                let mut v = self.fields[i].clone();
                let field = ui.at(inner, col_off + half - field_w, field_w, yy, 28.0);
                act::text_field(ui, "finetune", 0x7B_10 + i as u64, field, &mut v, "");
                self.fields[i] = v;
                if let Some(why) = self.field_problem(i) {
                    ui.canvas.stroke_round_rect(field, 6.0, 1.6, t.critical);
                    ui.tooltip(field, why);
                }
                slot += 1;
            }
            // Warm-up steps & Weight decay in Advanced mode.
            for (extra_i, (label, val_ref)) in [(mark("Warm-up steps"), &mut self.warmup), (mark("Weight decay"), &mut self.weight_decay)].into_iter().enumerate() {
                let col_off = (slot % 2) as f32 * (half + 12.0);
                let yy = y + (slot / 2) as f32 * 34.0;
                ui.label(ui.at(inner, col_off, (half - field_w - 4.0).max(24.0), yy + 6.0, 20.0), &tr(label), 12.0, Font::Regular, t.muted);
                let mut v = val_ref.clone();
                act::text_field(ui, "finetune", 0x7B_30 + extra_i as u64, ui.at(inner, col_off + half - field_w, field_w, yy, 28.0), &mut v, "");
                *val_ref = v;
                slot += 1;
            }
            y += slot.div_ceil(2) as f32 * 34.0 + 4.0;
            let mut on = self.rslora;
            act::checkbox(ui, "finetune", ui.at(inner, 0.0, half, y, 24.0), "rsLoRA", &mut on);
            self.rslora = on;
            let mut on = self.ckpt;
            act::checkbox(ui, "finetune", ui.at(inner, half + 12.0, half, y, 24.0), &tr("Checkpointing"), &mut on);
            self.ckpt = on;
            y += 32.0;
            row(ui, y, &tr("Eval prompts"));
            let mut v = self.prompts.clone();
            act::text_field(ui, "finetune", 0x7B_03, ui.at(inner, lw, (inner.w - lw).max(80.0), y, 30.0), &mut v, "a|b");
            self.prompts = v;
            y += 40.0;
        }
        let has_data = !self.dataset.trim().is_empty();
        let wrong = self.blocked();
        let has_model = has_model && fits;
        let can = has_model && wrong.is_none() && !self.running() && !self.wants_full();
        let bw = (inner.w - 12.0) / 2.0;
        let running = self.running();
        if running {
            let bw3 = (inner.w - 20.0) / 3.0;
            let _ = act::button_enabled(ui, "ft_estimate", ui.at(inner, 0.0, bw3, y, 34.0), &tr("Estimate"), ButtonKind::Normal, false);
            let _ = act::button_enabled(ui, "ft_start", ui.at(inner, bw3 + 10.0, bw3, y, 34.0), &tr("Start"), ButtonKind::Primary, false);
            if act::button(ui, "ft_stop", ui.at(inner, 2.0 * (bw3 + 10.0), bw3, y, 34.0), &tr("Stop"), ButtonKind::Normal) {
                self.stop();
            }
        } else {
            if act::button_enabled(ui, "ft_estimate", ui.at(inner, 0.0, bw, y, 34.0), &tr("Estimate"), ButtonKind::Normal, can) {
                if let Err(e) = self.start_estimate(ctx) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            if act::button_enabled(ui, "ft_start", ui.at(inner, bw + 12.0, bw, y, 34.0), &tr("Start"), ButtonKind::Primary, can) {
                if let Err(e) = self.start(ctx) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
        }
        y += 42.0;
        if !can && !running && !self.wants_full() {
            let why = match (has_model, has_data) {
                (false, false) => tr("Open a language model and pick a dataset file to enable Estimate & Start."),
                (false, true) => tr("Open a language model above to enable Estimate & Start."),
                (true, false) => tr("Press the practice set, or Browse… to choose a JSONL dataset file."),
                (true, true) => wrong.unwrap_or_default(),
            };
            if !why.is_empty() {
                let wh = ui.paragraph(Rect::new(inner.x, y, inner.w, 34.0), &why, 11.5, Font::Medium, if has_model && has_data { t.critical } else { accent });
                y += wh + 6.0;
            }
        }
        if self.wants_full() {
            ui.paragraph(Rect::new(inner.x, y, inner.w, 40.0), &tr("A full fine-tune trains every weight: set it up on the Recipe tab."), 11.5, Font::Regular, t.ink2);
            return (y + 44.0 - inner.y).max(0.0);
        }
        // After a run: what to do with the adapter.
        let has = self.adapter.as_ref().is_some_and(|d| d.join("adapter_model.safetensors").exists());
        if has && !running {
            if act::button(ui, "ft_chat", ui.at(inner, 0.0, bw, y, 30.0), &tr("Open in Chat with the adapter"), ButtonKind::Primary) {
                match self.open_chat(ctx) {
                    Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                    Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                }
            }
            if act::button(ui, "ft_compare", ui.at(inner, bw + 12.0, bw, y, 30.0), &tr("Compare base and tuned"), ButtonKind::Normal) {
                if let Err(e) = self.start_compare(ctx) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            y += 38.0;
            if act::button(ui, "ft_export", ui.at(inner, 0.0, bw, y, 30.0), &tr("Export merged model"), ButtonKind::Normal) {
                if let Err(e) = self.start_export(ctx, None) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            if act::button(ui, "ft_export", ui.at(inner, bw + 12.0, bw, y, 30.0), &tr("Export GGUF (Q8_0)"), ButtonKind::Normal) {
                if let Err(e) = self.start_export(ctx, Some("Q8_0".into())) {
                    ctx.notify(modeldive_ui::NoticeKind::Error, e);
                }
            }
            y += 36.0;
            let path = self.adapter.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
            y += ui.paragraph(Rect::new(inner.x, y, inner.w, 16.0), &trf("Adapter (PEFT): {}", &[&path]), 10.5, Font::Regular, t.muted) + 6.0;
            if let Some(j) = &self.export {
                let s = match &j.result {
                    None => j.progress.get().1,
                    Some(Ok(v)) => trf("Exported to {}", &[&v.get("merged").and_then(Json::as_str).unwrap_or("")]),
                    Some(Err(e)) => e.clone(),
                };
                let done = match &j.result {
                    Some(Ok(v)) => v.get("merged").and_then(Json::as_str).map(PathBuf::from),
                    _ => None,
                };
                y += ui.paragraph(Rect::new(inner.x, y, inner.w, 16.0), &s, 11.5, Font::Regular, if matches!(j.result, Some(Err(_))) { t.critical } else { t.ink2 }) + 6.0;
                if let Some(p) = done {
                    if act::button(ui, "ft_export", ui.at(inner, 0.0, bw, y, 30.0), &tr("Open the merged model"), ButtonKind::Normal) {
                        super::train::open_trained(ctx, &p, "Chat", None);
                    }
                    y += 38.0;
                }
            }
        }
        (y + 12.0 - inner.y).max(0.0)
        });
    }

    fn draw_estimate(&mut self, ui: &mut Ui, ctx: &Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = if t.dark { Color::hex(0xf472b6) } else { Color::hex(0xdb2777) };
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        let inner_box = ui.panel(r, &tr("Adapter Blueprint & Pre-Run Check"));
        if let Some(job) = self.estimate.as_mut() {
            let (k, msg) = job.progress.get();
            let e = match &job.result {
                None => {
                    super::working(ui, Rect::new(inner_box.x, inner_box.y, inner_box.w, 90.0), &msg, k);
                    return;
                }
                Some(Err(e)) => {
                    ui.label(Rect::new(inner_box.x, inner_box.y, inner_box.w, 60.0), &e.clone(), 12.5, Font::Regular, t.critical);
                    return;
                }
                Some(Ok(e)) => e.clone(),
            };
            let f = |k: &str| e.get(k).and_then(Json::as_f64).unwrap_or(0.0);
            let w = (inner_box.w - 24.0) / 3.0;
            let cells = [
                (tr("Base weights"), bytes(f("base_bytes"))),
                (tr("Adapters"), format!("{} · {}", crate::util::count(f("adapter_params")), bytes(f("adapter_bytes")))),
                (tr("Gradients + optimiser"), bytes(f("grad_bytes") + f("optim_bytes"))),
                (tr("Activations, checkpointed"), bytes(f("activations_checkpointed"))),
                (tr("Activations, all kept"), bytes(f("activations_full"))),
                (tr("Memory"), bytes(f("total_bytes"))),
            ];
            for (i, (l, v)) in cells.iter().enumerate() {
                stat(ui, Rect::new(inner_box.x + (i % 3) as f32 * (w + 12.0), inner_box.y + (i / 3) as f32 * 72.0, w, 62.0), l, v);
            }
            let yy = inner_box.y + 152.0;
            let line = trf("{} steps over {} training and {} validation examples: about {} ({} s per step)", &[&(f("total_steps") as i64), &(f("train") as i64), &(f("val") as i64), &mins(f("minutes_total")), &format!("{:.1}", f("seconds_per_step"))]);
            ui.label(Rect::new(inner_box.x, yy, inner_box.w, 20.0), &line, 12.5, Font::Medium, t.ink2);
            ui.label(Rect::new(inner_box.x, yy + 24.0, inner_box.w, 20.0), &trf("{} adapted modules; the memory guard allows {}", &[&(f("modules") as i64), &bytes(f("budget"))]), 12.0, Font::Regular, t.muted);
            if f("total_bytes") > f("budget") {
                ui.label(Rect::new(inner_box.x, yy + 48.0, inner_box.w, 20.0), &tr("This is more than the memory guard allows; lower the batch or the model size."), 12.5, Font::Regular, t.critical);
            }
            // Memory by part as rounded bars.
            let parts = [f("base_bytes"), f("adapter_bytes"), f("grad_bytes") + f("optim_bytes"), if e.get("checkpointing").and_then(Json::as_bool).unwrap_or(true) { f("activations_checkpointed") } else { f("activations_full") }];
            let names = [tr("Base weights"), tr("Adapters"), tr("Gradients + optimiser"), tr("Activations")];
            let total: f64 = parts.iter().sum::<f64>().max(1.0);
            let bar = Rect::new(inner_box.x, yy + 80.0, inner_box.w, 16.0);
            ui.canvas.fill_round_rect(bar, 8.0, t.track);
            let mut x = bar.x;
            for (i, v) in parts.iter().enumerate() {
                let pw = (v / total) as f32 * bar.w;
                if pw > 1.0 {
                    ui.canvas.fill_round_rect(Rect::new(x, bar.y, pw, bar.h), 4.0, t.palette[i]);
                }
                x += pw;
            }
            for (i, n) in names.iter().enumerate() {
                let lx = inner_box.x + i as f32 * (inner_box.w / 4.0);
                ui.canvas.fill_circle(lx + 5.0, bar.bottom() + 14.0, 4.5, t.palette[i]);
                ui.label(Rect::new(lx + 14.0, bar.bottom() + 5.0, inner_box.w / 4.0 - 16.0, 18.0), n, 11.0, Font::Regular, t.ink2);
            }
            return;
        }

        // Rich pre-run Adapter Blueprint (zero empty white desert!).
        let model_name = ctx.model.as_ref().and_then(|m| m.path.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let has_model = !model_name.is_empty();
        let has_data = !self.dataset.trim().is_empty();
        let active_mods = self.modules.iter().filter(|&&m| m).count();
        let method_lbl = tr(METHOD_NAMES[self.method.min(5)]);
        let is_pref = (2..5).contains(&self.method);
        let rank = self.fields[0].trim();
        let alpha = self.fields[1].trim();
        let steps = self.fields[4].trim();
        let budget = bytes(crate::train_job::memory_budget() as f64);

        ui.scroll(id("ft-blueprint-scroll"), inner_box, |ui, a| {
            let mut y = a.y;
            // 1) Dynamic visual LoRA / DPO architecture schematic card.
            let diag = Rect::new(a.x, y, a.w, if is_pref { 174.0 } else { 250.0 });
            ui.canvas.fill_round_rect(diag, 10.0, t.surface.mix(accent, if t.dark { 0.08 } else { 0.03 }));
            ui.canvas.stroke_round_rect(diag, 10.0, 1.0, accent.with_alpha(if t.dark { 0.34 } else { 0.24 }));
            let hdr_lbl = if is_pref {
                trf("{} Preference Alignment Pipeline", &[&method_lbl])
            } else {
                trf("{} Low-Rank Adapter Pipeline", &[&method_lbl])
            };
            ui.label(ui.at(diag, 14.0, diag.w - 28.0, diag.y + 10.0, 18.0), &hdr_lbl, 12.0, Font::Bold, accent);
            // The figures of the run stand on the picture.
            let figures = [
                (format!("{method_lbl} · r={rank}"), Some(accent), tr("Adapter")),
                (format!("{active_mods}/{} linear", MODULES.len()), None, tr("Target layers")),
                (budget.clone(), None, tr("Memory guard")),
            ];
            crate::components::stagecraft::chips(ui, Rect::new(diag.x, diag.y + 22.0, diag.w, 40.0), 12.0, &figures);
            let inside = Rect::new(diag.x + 14.0, diag.y + 62.0, diag.w - 28.0, diag.h - 70.0);
            if is_pref {
                draw_adapter_diagram(ui, inside, is_pref, self.method == 1, rank, alpha, accent, ok_col, &t);
            } else {
                // The frozen square of weights, and the two thin matrices that learn.
                super::convert::lora_picture(ui, inside, 0, rank.parse().unwrap_or(16.0), accent);
                ui.tooltip(inside, format!("{} · {}\n{} · {}", if self.method == 1 { tr("Frozen Base (4-bit)") } else { tr("Frozen Base W") }, tr("0% weights modified"), trf("Trainable A × B (r={})", &[&rank]), trf("Scale α={} · <1% params", &[&alpha])));
            }
            y += diag.h + 14.0;

            // 3) 3-Step Readiness Checklist.
            ui.label(ui.at(a, 0.0, a.w, y, 18.0), &tr("Run readiness checklist"), 12.5, Font::Bold, t.ink);
            y += 24.0;
            let ds_name = Path::new(self.dataset.trim())
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| self.dataset.trim().to_string());
            let checks = [
                (
                    has_model,
                    tr("1. Base language model"),
                    if has_model {
                        trf("Loaded: {}", &[&model_name])
                    } else {
                        tr("Press Open Model… in the recipe, or get a model from Model Zoo.")
                    },
                ),
                (
                    has_data,
                    tr("2. Training dataset"),
                    if has_data {
                        trf("Selected: {}", &[&ds_name])
                    } else {
                        tr("Click Browse… to pick a local JSONL file (chat, Alpaca, or preference pairs).")
                    },
                ),
                (
                    false,
                    tr("3. Probe memory & speed"),
                    trf("Estimate runs 1 forward + backward step ({} steps planned) and checks your {} RAM guard.", &[&steps, &budget]),
                ),
            ];
            for (done, title, sub) in &checks {
                let row = Rect::new(a.x, y, a.w, 46.0);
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
                ui.label(ui.at(row, 40.0, (row.w - 52.0).max(40.0), row.y + 24.0, 15.0), sub, 10.5, Font::Regular, if *done { ok_col } else { t.muted });
                y += row.h + 8.0;
            }
            y += 8.0;

            // 4) Post-Run Payoff strip (what unlocks once the adapter finishes).
            ui.label(ui.at(a, 0.0, a.w, y, 18.0), &tr("After fine-tuning completes"), 12.5, Font::Bold, t.ink);
            y += 24.0;
            let pw = (a.w - 16.0) / 3.0;
            let next_steps = [
                (tr("Hot-swap in Chat"), tr("Test your new PEFT adapter live with zero reload")),
                (tr("Base vs Tuned"), tr("Compare answers side by side on your eval prompts")),
                (tr("Merge & GGUF"), tr("Export a merged checkpoint or Q8_0 GGUF file")),
            ];
            for (i, (nt, nd)) in next_steps.iter().enumerate() {
                let nc = ui.at(Rect::new(a.x, y, a.w, 66.0), i as f32 * (pw + 8.0), pw, y, 66.0);
                ui.canvas.fill_round_rect(nc, 8.0, t.wash.with_alpha(if t.dark { 0.70 } else { 0.85 }));
                ui.canvas.stroke_round_rect(nc, 8.0, 1.0, t.border.with_alpha(0.45));
                ui.label(ui.at(nc, 10.0, (nc.w - 20.0).max(20.0), nc.y + 8.0, 16.0), nt, 11.5, Font::Bold, t.ink);
                ui.paragraph(ui.at(nc, 10.0, (nc.w - 20.0).max(20.0), nc.y + 26.0, 34.0), nd, 10.0, Font::Regular, t.muted);
            }
            y + 74.0 - a.y
        });
    }

    fn draw_live(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let l = &self.live;
        let total = match &l.ready {
            Some(Msg::Ready { total_steps, .. }) => *total_steps,
            _ => 0,
        };
        let pref = matches!(&l.ready, Some(Msg::Ready { preference: true, .. }));
        let step = l.steps.last().map_or(0, |s| s.step);
        if !l.steps.is_empty() {
            ctx.ws.tick("train", None, Some(step), l.done.is_none() && l.failed.is_none());
        }
        let status = if let Some(e) = &l.failed {
            trf("Failed: {}", &[e])
        } else if let Some((steps, secs, stopped)) = l.done {
            if stopped {
                trf("Stopped at step {} after {}", &[&steps, &format!("{:.0} s", secs)])
            } else {
                trf("Done: {} steps in {}", &[&steps, &format!("{:.0} s", secs)])
            }
        } else if l.ready.is_none() {
            self.stream.as_ref().map(|s| s.progress.get().1).unwrap_or_default()
        } else {
            let secs = l.steps.iter().rev().take(10).map(|s| s.seconds).sum::<f64>() / l.steps.len().clamp(1, 10) as f64;
            let mut s = trf("Step {} of {}", &[&step, &total]);
            s.push_str(&format!(" · {secs:.1} s/step"));
            if let Some(last) = l.steps.last() {
                s.push_str(&format!(" · loss {:.4} · {}", last.loss, bytes(last.peak_bytes as f64)));
            }
            if self.paused() {
                s = format!("{} — {}", tr("Paused"), s);
            }
            s
        };
        let mut y = r.y;
        if self.stream.is_some() {
            ui.label(Rect::new(r.x, y, r.w, 20.0), &format!("{} · {}", self.label, status), 13.0, Font::Medium, if l.failed.is_some() { t.critical } else { t.ink });
            ui.progress(Rect::new(r.x, y + 26.0, r.w, 6.0), if total > 0 { step as f32 / total as f32 } else { 0.0 });
            y += 44.0;
        }
        let gap = 14.0;
        let h1 = ((r.bottom() - y) * 0.42).max(160.0);
        let w2 = (r.w - gap) / 2.0;
        if self.stream.is_some() {
            let every = l.steps.len().div_ceil(300).max(1);
            let loss: Vec<f32> = l.steps.iter().step_by(every).map(|s| s.loss).collect();
            let mut cur = f32::NAN;
            let val: Vec<f32> = l.steps.iter().step_by(every).map(|s| {
                if let Some(e) = l.evals.iter().rev().find(|e| e.0 <= s.step) {
                    cur = e.1;
                }
                cur
            }).collect();
            let x_of = |i: usize| format!("{}", i * every + 1);
            let loss_rect = if self.advanced { Rect::new(r.x, y, w2, h1) } else { Rect::new(r.x, y, r.w, h1) };
            let p = ui.panel(loss_rect, &tr("Loss"));
            let (a, b) = (tr("Training"), tr("Validation"));
            charts::line_chart(ui, p, &[Series { name: &a, values: &loss, color: t.palette[0] }, Series { name: &b, values: &val, color: t.palette[1] }], &x_of);
            if self.advanced {
                let p2 = Rect::new(r.x + w2 + gap, y, w2, h1);
                if pref {
                    let p = ui.panel(p2, &tr("Rewards: chosen, rejected and margin"));
                    let pick = |f: &dyn Fn((f32, f32, f32)) -> f32| -> Vec<f32> { l.steps.iter().step_by(every).map(|s| s.rewards.map_or(f32::NAN, f)).collect() };
                    let (c, rj, m) = (pick(&|r| r.0), pick(&|r| r.1), pick(&|r| r.0 - r.1));
                    let (a, b, cc) = (tr("Chosen"), tr("Rejected"), tr("Margin"));
                    charts::line_chart(ui, p, &[Series { name: &a, values: &c, color: t.palette[2] }, Series { name: &b, values: &rj, color: t.palette[3] }, Series { name: &cc, values: &m, color: t.palette[0] }], &x_of);
                } else {
                    let p = ui.panel(p2, &tr("Adapter norm ‖s·B·A‖ per module kind"));
                    let kinds: Vec<String> = l.steps.last().map(|s| s.norms.iter().map(|(k, _)| k.clone()).collect()).unwrap_or_default();
                    let curves: Vec<Vec<f32>> = kinds.iter().map(|k| l.steps.iter().step_by(every).map(|s| s.norms.iter().find(|(n, _)| n == k).map_or(f32::NAN, |x| x.1)).collect()).collect();
                    let series: Vec<Series> = kinds.iter().zip(&curves).enumerate().map(|(i, (k, c))| Series { name: k, values: c, color: t.palette[i % t.palette.len()] }).collect();
                    charts::line_chart(ui, p, &series, &x_of);
                }
            }
            y += h1 + gap;
        }
        // Answers: base vs tuned.
        let p = ui.panel(Rect::new(r.x, y, r.w, (r.bottom() - y).max(120.0)), &tr("Eval prompts: the base model and the tuned one"));
        let rows: Vec<(String, String, String, String)> = if let Some(j) = &self.compare {
            match &j.result {
                Some(Ok(v)) => v.iter().map(|(q, a, b)| (q.clone(), a.clone(), b.clone(), tr("Chat engine"))).collect(),
                Some(Err(e)) => vec![(e.clone(), String::new(), String::new(), String::new())],
                None => {
                    let (k, m) = j.progress.get();
                    super::working(ui, Rect::new(p.x, p.y, p.w, 60.0), &m, k);
                    Vec::new()
                }
            }
        } else if let Some((s, texts)) = l.samples.last() {
            texts.chunks(3).map(|c| (c.first().cloned().unwrap_or_default(), c.get(1).cloned().unwrap_or_default(), c.get(2).cloned().unwrap_or_default(), trf("step {}", &[s]))).collect()
        } else {
            Vec::new()
        };
        if rows.is_empty() {
            return;
        }
        let cw = [p.w * 0.22, p.w * 0.39, p.w * 0.39];
        let heads = [tr("Prompt"), tr("Base"), tr("Tuned")];
        let mut x = p.x;
        for (i, h) in heads.iter().enumerate() {
            let h = if i == 2 { format!("{h} · {}", rows[0].3) } else { h.clone() };
            ui.label(Rect::new(x, p.y, cw[i] - 8.0, 18.0), &h, 12.0, Font::Medium, t.ink2);
            x += cw[i];
        }
        let mut yy = p.y + 24.0;
        for (q, a, b, _) in &rows {
            if yy > p.bottom() - 20.0 {
                break;
            }
            let room = p.bottom() - yy;
            let cell = |ui: &mut Ui, x: f32, w: f32, s: &str, c| ui.paragraph(Rect::new(x, yy, w - 10.0, room), s, 11.5, Font::Regular, c);
            let h0 = cell(ui, p.x, cw[0], q, t.ink);
            let h1 = cell(ui, p.x + cw[0], cw[1], a, t.ink2);
            let h2 = cell(ui, p.x + cw[0] + cw[1], cw[2], b, t.ink);
            yy += h0.max(h1).max(h2) + 12.0;
            ui.canvas.fill_rect(Rect::new(p.x, yy - 6.0, p.w, 1.0), t.track);
        }
    }

    pub fn data(&self) -> Json {
        let l = &self.live;
        let last = l.steps.last();
        obj! {
            "recipe" => self.recipe(), "dataset" => self.dataset.as_str(), "running" => self.running(), "paused" => self.paused(),
            "step" => last.map_or(0, |s| s.step), "loss" => last.map_or(Json::Null, |s| Json::from(s.loss as f64)),
            "peak_activation_bytes" => last.map_or(0.0, |s| s.peak_bytes as f64),
            "rewards" => last.and_then(|s| s.rewards).map_or(Json::Null, |(c, r, a)| obj! { "chosen" => c as f64, "rejected" => r as f64, "margin" => (c - r) as f64, "accuracy" => a as f64 }),
            "norms" => last.map_or(Json::Null, |s| Json::Object(s.norms.iter().map(|(k, v)| (k.clone(), Json::from(*v as f64))).collect())),
            "val_loss" => l.evals.last().map_or(Json::Null, |e| Json::from(e.1 as f64)),
            "samples" => Json::Array(l.samples.iter().map(|(s, t)| obj! { "step" => *s, "texts" => Json::Array(t.iter().map(|x| Json::from(x.as_str())).collect()) }).collect()),
            "adapter" => self.adapter.as_ref().map_or(Json::Null, |p| Json::from(p.to_string_lossy().to_string())),
            "estimate" => self.estimate.as_ref().and_then(|j| match &j.result { Some(Ok(v)) => Some(v.clone()), _ => None }).unwrap_or(Json::Null),
            "compare" => self.compare.as_ref().and_then(|j| match &j.result { Some(Ok(v)) => Some(Json::Array(v.iter().map(|(q, a, b)| obj! { "prompt" => q.as_str(), "base" => a.as_str(), "tuned" => b.as_str() }).collect())), _ => None }).unwrap_or(Json::Null),
            "error" => l.failed.clone().map_or(Json::Null, Json::from),
        }
    }
}

fn mins(m: f64) -> String {
    if m < 1.5 {
        format!("{:.0} s", m * 60.0)
    } else if m < 90.0 {
        format!("{m:.0} min")
    } else {
        format!("{:.1} h", m / 60.0)
    }
}

/// Crisp horizontal arrow helper for pipeline diagrams.
fn draw_h_arrow(c: &mut Canvas, x0: f32, y: f32, x1: f32, col: Color) {
    c.line(x0, y, x1, y, 1.35, col);
    let dir = (x1 - x0).signum();
    c.polyline(&[(x1 - 4.2 * dir, y - 3.2), (x1, y), (x1 - 4.2 * dir, y + 3.2)], 1.35, col);
}

/// Pure-vector schematic showing what is frozen vs trained for LoRA/QLoRA or DPO/SimPO/ORPO.
#[allow(clippy::too_many_arguments)]
fn draw_adapter_diagram(
    ui: &mut Ui,
    r: Rect,
    is_pref: bool,
    is_qlora: bool,
    rank: &str,
    alpha: &str,
    accent: Color,
    ok_col: Color,
    t: &modeldive_ui::Theme,
) {
    let mid_y = r.y + r.h * 0.5;
    let node_w = ((r.w - 64.0) / 3.0).clamp(76.0, 175.0);
    let gap = ((r.w - node_w * 3.0) * 0.5).max(16.0);
    let n0 = ui.at(r, 0.0, node_w, r.y + 18.0, 58.0);
    let n1_top = ui.at(r, node_w + gap, node_w, r.y + 2.0, 42.0);
    let n1_bot = ui.at(r, node_w + gap, node_w, r.y + 52.0, 42.0);
    let n2 = ui.at(r, 2.0 * (node_w + gap), node_w, r.y + 18.0, 58.0);

    // Connectors between left input, parallel middle branches, and right output.
    let (l_edge, m_in, m_out, r_edge) = if ui.state.rtl {
        (n0.x - 2.0, n1_top.right() + 2.0, n1_top.x - 2.0, n2.right() + 2.0)
    } else {
        (n0.right() + 2.0, n1_top.x - 2.0, n1_top.right() + 2.0, n2.x - 2.0)
    };
    let mid_l = (l_edge + m_in) * 0.5;
    let mid_r = (m_out + r_edge) * 0.5;
    let wire = t.border.mix(t.ink2, 0.35);
    ui.canvas.line(l_edge, mid_y, mid_l, mid_y, 1.3, wire);
    ui.canvas.line(mid_l, n1_top.y + n1_top.h * 0.5, mid_l, n1_bot.y + n1_bot.h * 0.5, 1.3, wire);
    draw_h_arrow(ui.canvas, mid_l, n1_top.y + n1_top.h * 0.5, m_in, wire);
    draw_h_arrow(ui.canvas, mid_l, n1_bot.y + n1_bot.h * 0.5, m_in, accent);

    ui.canvas.line(m_out, n1_top.y + n1_top.h * 0.5, mid_r, n1_top.y + n1_top.h * 0.5, 1.3, wire);
    ui.canvas.line(m_out, n1_bot.y + n1_bot.h * 0.5, mid_r, n1_bot.y + n1_bot.h * 0.5, 1.3, accent);
    ui.canvas.line(mid_r, n1_top.y + n1_top.h * 0.5, mid_r, n1_bot.y + n1_bot.h * 0.5, 1.3, wire);
    draw_h_arrow(ui.canvas, mid_r, mid_y, r_edge, ok_col);

    let time = super::build_parts::clock(ui);
    for (b, c) in [(n1_top, wire), (n1_bot, accent)] {
        let y = b.y + b.h * 0.5;
        let way = modeldive_ui::motion::Path::new(vec![(l_edge, mid_y), (mid_l, mid_y), (mid_l, y), (m_in, y), (m_out, y), (mid_r, y), (mid_r, mid_y), (r_edge, mid_y)]);
        modeldive_ui::motion::particles(ui.canvas, &way, time, 2, 0.25, 3.0, c);
    }

    // Input node.
    ui.canvas.fill_round_rect(n0, 8.0, t.surface);
    ui.canvas.stroke_round_rect(n0, 8.0, 1.0, t.border);
    if is_pref {
        ui.label_center(Rect::new(n0.x, n0.y + 11.0, n0.w, 16.0), &tr("Prompt Pair"), 11.0, Font::Bold, t.ink);
        ui.label_center(Rect::new(n0.x, n0.y + 30.0, n0.w, 14.0), &tr("Chosen vs Rejected"), 9.5, Font::Regular, t.muted);
    } else {
        ui.label_center(Rect::new(n0.x, n0.y + 11.0, n0.w, 16.0), &tr("Token Hidden x"), 11.0, Font::Bold, t.ink);
        ui.label_center(Rect::new(n0.x, n0.y + 30.0, n0.w, 14.0), &tr("Each transformer block"), 9.5, Font::Regular, t.muted);
    }

    // Top middle branch: Frozen base weights / reference model.
    ui.canvas.fill_round_rect(n1_top, 8.0, t.wash);
    ui.canvas.stroke_round_rect(n1_top, 8.0, 1.0, t.border);
    let top_t = if is_pref {
        tr("Frozen Reference")
    } else if is_qlora {
        tr("Frozen Base (4-bit)")
    } else {
        tr("Frozen Base W")
    };
    let top_s = if is_pref { tr("No gradient updates") } else { tr("0% weights modified") };
    ui.label_center(Rect::new(n1_top.x, n1_top.y + 6.0, n1_top.w, 15.0), &top_t, 10.5, Font::Bold, t.ink2);
    ui.label_center(Rect::new(n1_top.x, n1_top.y + 22.0, n1_top.w, 14.0), &top_s, 9.5, Font::Regular, t.muted);

    // Bottom middle branch: Trainable LoRA / Policy adapter.
    ui.canvas.fill_round_rect(n1_bot, 8.0, accent.with_alpha(if t.dark { 0.22 } else { 0.12 }));
    ui.canvas.stroke_round_rect(n1_bot, 8.0, 1.2, accent.with_alpha(0.65));
    let bot_t = if is_pref {
        trf("Policy + LoRA (r={})", &[&rank])
    } else {
        trf("Trainable A × B (r={})", &[&rank])
    };
    let bot_s = if is_pref {
        tr("Learns preference margin")
    } else {
        trf("Scale α={} · <1% params", &[&alpha])
    };
    ui.label_center(Rect::new(n1_bot.x, n1_bot.y + 6.0, n1_bot.w, 15.0), &bot_t, 10.5, Font::Bold, accent);
    ui.label_center(Rect::new(n1_bot.x, n1_bot.y + 22.0, n1_bot.w, 14.0), &bot_s, 9.5, Font::Regular, accent);

    // Output node.
    ui.canvas.fill_round_rect(n2, 8.0, ok_col.with_alpha(if t.dark { 0.18 } else { 0.10 }));
    ui.canvas.stroke_round_rect(n2, 8.0, 1.1, ok_col.with_alpha(0.55));
    if is_pref {
        ui.label_center(Rect::new(n2.x, n2.y + 11.0, n2.w, 16.0), &tr("Aligned Adapter"), 11.0, Font::Bold, ok_col);
        ui.label_center(Rect::new(n2.x, n2.y + 30.0, n2.w, 14.0), &tr("Higher chosen reward"), 9.5, Font::Regular, t.ink2);
    } else {
        ui.label_center(Rect::new(n2.x, n2.y + 11.0, n2.w, 16.0), &tr("W·x + s·B·A·x"), 11.0, Font::Mono, ok_col);
        ui.label_center(Rect::new(n2.x, n2.y + 30.0, n2.w, 14.0), &tr("PEFT safetensors"), 9.5, Font::Regular, t.ink2);
    }
}
