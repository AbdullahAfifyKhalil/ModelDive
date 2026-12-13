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
use modeldive_ui::canvas::Rect;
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

    fn prompt_list(&self) -> Vec<String> {
        self.prompts.split('|').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    }

    fn plan(&self, ctx: &Ctx) -> Result<Plan, String> {
        let m = ctx.model.as_ref().ok_or_else(|| tr("Open a language model first."))?;
        if self.dataset.trim().is_empty() {
            return Err(tr("Choose a dataset (open one in Datasets, or type its path)."));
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
        Ok(format!("started {}", self.label))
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
        let lw = (r.w * 0.38).clamp(260.0, 470.0).min((r.w - 180.0).max(220.0));
        self.draw_recipe(ui, ctx, Rect::new(r.x, r.y, lw, r.h));
        let right = Rect::new(r.x + lw + 16.0, r.y, (r.w - lw - 16.0).max(160.0), r.h);
        if self.stream.is_some() || self.compare.is_some() {
            self.draw_live(ui, ctx, right);
        } else {
            self.draw_estimate(ui, right);
        }
    }

    fn draw_wait(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let lw = (r.w * 0.38).clamp(260.0, 470.0).min((r.w - 180.0).max(220.0));
        self.draw_recipe(ui, ctx, Rect::new(r.x, r.y, lw, r.h));
    }

    fn draw_recipe(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let model = ctx.model.as_ref().and_then(|m| m.path.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let inner_box = ui.panel(r, &trf("Fine-tune {}", &[&model]));
        ui.scroll(id("ft-recipe-scroll"), inner_box, |ui, inner| {
        let lw = if inner.w < 300.0 { 92.0 } else { 120.0 };
        let mut y = inner.y;
        // 1-click starter recipes (global Simple/Advanced mode controls detailed knobs below).
        self.advanced = ctx.settings.is_advanced();
        ui.label(ui.at(inner, 0.0, inner.w, y + 4.0, 20.0), &tr("Quick recipes"), 12.0, Font::Medium, t.ink2);
        y += 28.0;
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
        y += 34.0;

        let row = |ui: &mut Ui, y: f32, label: &str| ui.label(Rect::new(inner.x, y + 6.0, lw, 20.0), label, 12.0, Font::Regular, t.muted);
        let meth_lbl = tr("Method");
        let mlw = ui.text_width(&meth_lbl, 12.0, Font::Regular).min(lw - 22.0);
        ui.label(Rect::new(inner.x, y + 6.0, mlw + 4.0, 20.0), &meth_lbl, 12.0, Font::Regular, t.muted);
        crate::components::help::info_at(ui, inner.x + mlw + 6.0, y + 7.0, &meth_lbl, || {
            "### Fine-Tuning Method\n- **LoRA / QLoRA**: Trains lightweight low-rank adapters (`r`, `alpha`) while freezing base weights.\n- **DPO / SimPO / ORPO**: Preference alignment on `(prompt, chosen, rejected)` pairs.\n- **Full fine-tune**: Updates every weight (configure on the Recipe tab).".into()
        });
        let opts: Vec<String> = METHOD_NAMES.iter().map(|s| tr(s)).collect();
        if let Some(k) = act::dropdown(ui, "finetune", 0x7B_01, Rect::new(inner.x + lw, y, inner.w - lw, 30.0), &opts, self.method) {
            self.method = k;
        }
        y += 38.0;
        row(ui, y, &tr("Dataset"));
        if self.dataset.is_empty() {
            if let Some(d) = &ctx.ws.dataset {
                self.dataset = d.clone();
            }
        }
        let mut v = self.dataset.clone();
        act::text_field(ui, "finetune", 0x7B_02, Rect::new(inner.x + lw, y, inner.w - lw, 30.0), &mut v, "chat.jsonl");
        self.dataset = v;
        y += 36.0;
        let is_pref = (2..5).contains(&self.method);
        let hint = if is_pref { tr("Rows with prompt, chosen and rejected (text or messages); the frozen base is the reference.") } else { tr("Rows with messages, prompt + completion, instruction + output, or text; loss on the assistant's tokens.") };
        let hh = ui.paragraph(Rect::new(inner.x, y, inner.w, 40.0), &hint, 11.0, Font::Regular, t.ink2);
        y += hh + 8.0;

        // Essential LoRA rank & steps always visible in Basic & Advanced.
        let half = (inner.w - 12.0) / 2.0;
        let field_w = 76.0f32.min(half * 0.55);
        for (slot, (idx, label)) in [(0usize, FIELDS[0].1), (4usize, FIELDS[4].1)].into_iter().enumerate() {
            let x = inner.x + slot as f32 * (half + 12.0);
            ui.label(Rect::new(x, y + 6.0, (half - field_w - 4.0).max(24.0), 20.0), &tr(label), 12.0, Font::Regular, t.muted);
            let mut v = self.fields[idx].clone();
            act::text_field(ui, "finetune", 0x7B_10 + idx as u64, Rect::new(x + half - field_w, y, field_w, 28.0), &mut v, "");
            self.fields[idx] = v;
        }
        y += 36.0;

        if self.advanced {
            ui.label(Rect::new(inner.x, y, inner.w, 18.0), &tr("Target modules"), 12.0, Font::Medium, t.ink2);
            y += 22.0;
            let cw = (inner.w - 8.0) / 4.0;
            for (i, m) in MODULES.iter().enumerate() {
                let rr = Rect::new(inner.x + (i % 4) as f32 * cw, y + (i / 4) as f32 * 26.0, cw - 4.0, 24.0);
                let mut on = self.modules[i];
                act::checkbox(ui, "finetune", rr, m.trim_end_matches("_proj"), &mut on);
                self.modules[i] = on;
            }
            y += 56.0;
            let mut slot = 0usize;
            for (i, (key, label)) in FIELDS.iter().enumerate() {
                if i == 0 || i == 4 || (*key == "beta" && !is_pref) {
                    continue;
                }
                let x = inner.x + (slot % 2) as f32 * (half + 12.0);
                let yy = y + (slot / 2) as f32 * 34.0;
                ui.label(Rect::new(x, yy + 6.0, (half - field_w - 4.0).max(24.0), 20.0), &tr(label), 12.0, Font::Regular, t.muted);
                let mut v = self.fields[i].clone();
                act::text_field(ui, "finetune", 0x7B_10 + i as u64, Rect::new(x + half - field_w, yy, field_w, 28.0), &mut v, "");
                self.fields[i] = v;
                slot += 1;
            }
            // Warm-up steps & Weight decay in Advanced mode.
            for (extra_i, (label, val_ref)) in [(mark("Warm-up steps"), &mut self.warmup), (mark("Weight decay"), &mut self.weight_decay)].into_iter().enumerate() {
                let x = inner.x + (slot % 2) as f32 * (half + 12.0);
                let yy = y + (slot / 2) as f32 * 34.0;
                ui.label(Rect::new(x, yy + 6.0, (half - field_w - 4.0).max(24.0), 20.0), &tr(label), 12.0, Font::Regular, t.muted);
                let mut v = val_ref.clone();
                act::text_field(ui, "finetune", 0x7B_30 + extra_i as u64, Rect::new(x + half - field_w, yy, field_w, 28.0), &mut v, "");
                *val_ref = v;
                slot += 1;
            }
            y += slot.div_ceil(2) as f32 * 34.0 + 4.0;
            let mut on = self.rslora;
            act::checkbox(ui, "finetune", Rect::new(inner.x, y, half, 24.0), "rsLoRA", &mut on);
            self.rslora = on;
            let mut on = self.ckpt;
            act::checkbox(ui, "finetune", Rect::new(inner.x + half + 12.0, y, half, 24.0), &tr("Checkpointing"), &mut on);
            self.ckpt = on;
            y += 32.0;
            row(ui, y, &tr("Eval prompts"));
            let mut v = self.prompts.clone();
            act::text_field(ui, "finetune", 0x7B_03, Rect::new(inner.x + lw, y, inner.w - lw, 30.0), &mut v, "a|b");
            self.prompts = v;
            y += 40.0;
        }
        let can = !self.dataset.trim().is_empty() && !self.running() && !self.wants_full();
        let bw = (inner.w - 24.0) / 3.0;
        if act::button_enabled(ui, "ft_estimate", Rect::new(inner.x, y, bw, 32.0), &tr("Estimate"), ButtonKind::Normal, can) {
            if let Err(e) = self.start_estimate(ctx) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        if act::button_enabled(ui, "ft_start", Rect::new(inner.x + bw + 12.0, y, bw, 32.0), &tr("Start"), ButtonKind::Primary, can) {
            if let Err(e) = self.start(ctx) {
                ctx.notify(modeldive_ui::NoticeKind::Error, e);
            }
        }
        let running = self.running();
        if running && act::button(ui, "ft_stop", Rect::new(inner.x + 2.0 * (bw + 12.0), y, bw, 32.0), &tr("Stop"), ButtonKind::Normal) {
            self.stop();
        }
        y += 44.0;
        if self.wants_full() {
            ui.paragraph(Rect::new(inner.x, y, inner.w, 40.0), &tr("A full fine-tune trains every weight: set it up on the Recipe tab."), 11.5, Font::Regular, t.ink2);
            return (y + 44.0 - inner.y).max(0.0);
        }
        // After a run: what to do with the adapter.
        let has = self.adapter.as_ref().is_some_and(|d| d.join("adapter_model.safetensors").exists());
        if has && !running {
            if self.advanced {
                if act::button(ui, "ft_chat", Rect::new(inner.x, y, bw * 1.5 + 6.0, 30.0), &tr("Open in Chat with the adapter"), ButtonKind::Primary) {
                    match self.open_chat(ctx) {
                        Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                        Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                    }
                }
                if act::button(ui, "ft_compare", Rect::new(inner.x + bw * 1.5 + 18.0, y, bw * 1.5 - 6.0, 30.0), &tr("Compare base and tuned"), ButtonKind::Normal) {
                    if let Err(e) = self.start_compare(ctx) {
                        ctx.notify(modeldive_ui::NoticeKind::Error, e);
                    }
                }
                y += 38.0;
                if act::button(ui, "ft_export", Rect::new(inner.x, y, bw * 1.5 + 6.0, 30.0), &tr("Export merged model"), ButtonKind::Normal) {
                    if let Err(e) = self.start_export(ctx, None) {
                        ctx.notify(modeldive_ui::NoticeKind::Error, e);
                    }
                }
                if act::button(ui, "ft_export", Rect::new(inner.x + bw * 1.5 + 18.0, y, bw * 1.5 - 6.0, 30.0), &tr("Export GGUF (Q8_0)"), ButtonKind::Normal) {
                    if let Err(e) = self.start_export(ctx, Some("Q8_0".into())) {
                        ctx.notify(modeldive_ui::NoticeKind::Error, e);
                    }
                }
                y += 36.0;
                let path = self.adapter.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
                ui.label(Rect::new(inner.x, y, inner.w, 16.0), &trf("Adapter (PEFT): {}", &[&path]), 10.5, Font::Mono, t.muted);
                y += 20.0;
                if let Some(j) = &self.export {
                    let s = match &j.result {
                        None => j.progress.get().1,
                        Some(Ok(v)) => trf("Exported to {}", &[&v.get("merged").and_then(Json::as_str).unwrap_or("")]),
                        Some(Err(e)) => e.clone(),
                    };
                    ui.label(Rect::new(inner.x, y, inner.w, 16.0), &s, 10.5, Font::Regular, t.ink2);
                    y += 20.0;
                }
            } else {
                if act::button(ui, "ft_chat", Rect::new(inner.x, y, inner.w, 30.0), &tr("Open in Chat with the adapter"), ButtonKind::Primary) {
                    match self.open_chat(ctx) {
                        Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                        Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                    }
                }
                y += 38.0;
            }
        }
        (y + 12.0 - inner.y).max(0.0)
        });
    }

    fn draw_estimate(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let inner = ui.panel(r, &tr("Before the run"));
        let Some(job) = self.estimate.as_mut() else {
            ui.paragraph(Rect::new(inner.x, inner.y, inner.w, 60.0), &tr("Estimate probes one training step on the open model: memory for its weights (as stored: mapped or quantised), the adapters, their gradients and optimiser state, and activations with and without checkpointing; and the time per step."), 12.5, Font::Regular, t.ink2);
            return;
        };
        let (k, msg) = job.progress.get();
        let e = match &job.result {
            None => {
                super::working(ui, Rect::new(inner.x, inner.y, inner.w, 80.0), &msg, k);
                return;
            }
            Some(Err(e)) => {
                ui.label(Rect::new(inner.x, inner.y, inner.w, 60.0), &e.clone(), 12.5, Font::Regular, t.critical);
                return;
            }
            Some(Ok(e)) => e.clone(),
        };
        let f = |k: &str| e.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let w = (inner.w - 24.0) / 3.0;
        let cells = [
            (tr("Base weights"), bytes(f("base_bytes"))),
            (tr("Adapters"), format!("{} · {}", crate::util::count(f("adapter_params")), bytes(f("adapter_bytes")))),
            (tr("Gradients + optimiser"), bytes(f("grad_bytes") + f("optim_bytes"))),
            (tr("Activations, checkpointed"), bytes(f("activations_checkpointed"))),
            (tr("Activations, all kept"), bytes(f("activations_full"))),
            (tr("Memory"), bytes(f("total_bytes"))),
        ];
        for (i, (l, v)) in cells.iter().enumerate() {
            stat(ui, Rect::new(inner.x + (i % 3) as f32 * (w + 12.0), inner.y + (i / 3) as f32 * 72.0, w, 62.0), l, v);
        }
        let yy = inner.y + 152.0;
        let line = trf("{} steps over {} training and {} validation examples: about {} ({} s per step)", &[&(f("total_steps") as i64), &(f("train") as i64), &(f("val") as i64), &mins(f("minutes_total")), &format!("{:.1}", f("seconds_per_step"))]);
        ui.label(Rect::new(inner.x, yy, inner.w, 20.0), &line, 12.5, Font::Medium, t.ink2);
        ui.label(Rect::new(inner.x, yy + 24.0, inner.w, 20.0), &trf("{} adapted modules; the memory guard allows {}", &[&(f("modules") as i64), &bytes(f("budget"))]), 12.0, Font::Regular, t.muted);
        if f("total_bytes") > f("budget") {
            ui.label(Rect::new(inner.x, yy + 48.0, inner.w, 20.0), &tr("This is more than the memory guard allows; lower the batch or the model size."), 12.5, Font::Regular, t.critical);
        }
        // Memory by part as bars.
        let parts = [f("base_bytes"), f("adapter_bytes"), f("grad_bytes") + f("optim_bytes"), if e.get("checkpointing").and_then(Json::as_bool).unwrap_or(true) { f("activations_checkpointed") } else { f("activations_full") }];
        let names = [tr("Base weights"), tr("Adapters"), tr("Gradients + optimiser"), tr("Activations")];
        let total: f64 = parts.iter().sum::<f64>().max(1.0);
        let bar = Rect::new(inner.x, yy + 80.0, inner.w, 18.0);
        let mut x = bar.x;
        for (i, v) in parts.iter().enumerate() {
            let w = (v / total) as f32 * bar.w;
            ui.canvas.fill_rect(Rect::new(x, bar.y, w.max(1.0), bar.h), t.palette[i]);
            x += w;
        }
        for (i, n) in names.iter().enumerate() {
            let lx = inner.x + i as f32 * (inner.w / 4.0);
            ui.canvas.fill_rect(Rect::new(lx, bar.bottom() + 9.0, 10.0, 10.0), t.palette[i]);
            ui.label(Rect::new(lx + 14.0, bar.bottom() + 5.0, inner.w / 4.0 - 16.0, 18.0), n, 11.0, Font::Regular, t.ink2);
        }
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
