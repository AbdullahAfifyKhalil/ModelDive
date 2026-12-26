//! Build → Design: design a model from scratch for any family (blocks from the registry in
//! `crate::design`), watch shapes, parameters, memory, FLOPs and time per device update as you
//! edit, get a recommendation from your goal, prepare data (quality report, cleaning, mixing,
//! tokeniser training), set the recipe, check it with short real probe runs (streamed live,
//! kept in the results store, replayable), then train it here (Train view) or export a
//! ready-to-run project.

use std::collections::HashMap;
use std::path::PathBuf;

use modeldive_core::{obj, Json};
use modeldive_engine::train::run::Event;
use modeldive_ui::canvas::{Canvas, Color, Rect};
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{id, ButtonKind, Cursor, Font, Ui};

use super::{pairs, ActionSpec, Section, View};
use crate::components::act;
use crate::design::{self as dz, estimate, probe, Design, Inst, Registry, Report};
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::Ctx;

const TABS: [&str; 6] = [mark("Design"), mark("Guide"), mark("Data"), mark("Recipe"), mark("Probes"), mark("Blocks")];
const TAB_IDS: [&str; 6] = ["design", "guide", "data", "recipe", "probes", "blocks"];
const PROBES: [&str; 4] = [mark("Pilot runs"), mark("Learning-rate test"), mark("Overfit one batch"), mark("Search")];

/// The recipe fields the Recipe tab edits as text (key, label).
const FIELDS: [(&str, &str); 14] = [
    ("lr", mark("Learning rate")), ("warmup", mark("Warm-up steps")), ("batch", mark("Batch")), ("accumulation", mark("Accumulation")),
    ("steps", mark("Steps")), ("clip", mark("Gradient clip")), ("weight_decay", mark("Weight decay")), ("dropout", mark("Dropout")),
    ("seed", mark("Seed")), ("checkpoint_every", mark("Checkpoint every")), ("eval_every", mark("Evaluate every")),
    ("dataset_tokens", mark("Dataset tokens")), ("dataset_examples", mark("Dataset examples")), ("hours", mark("Hours available")),
];
const CHOICES: [(&str, &str, &[&str]); 7] = [
    ("stage", mark("Stage"), &estimate::STAGES),
    ("optimizer", mark("Optimiser"), &["adamw", "adam", "sgd", "lion", "adam8bit"]),
    ("schedule", mark("Schedule"), &["cosine", "linear", "constant"]),
    ("precision", mark("Precision"), &["bf16", "fp32"]),
    ("init", mark("Initialisation"), &estimate::INITS),
    ("curriculum", mark("Curriculum"), &estimate::CURRICULA),
    ("device", mark("Device"), &["cpu", "m2", "m3max", "rtx3060", "rtx4090", "a100", "h100", "8xh100"]),
];

/// A recipe choice as people write it: "adamw" is AdamW, "8xh100" is 8 × NVIDIA H100.
fn choice_name(id: &str) -> String {
    let fixed = match id {
        "adamw" => "AdamW",
        "adam" => "Adam",
        "sgd" => "SGD",
        "lion" => "Lion",
        "adam8bit" => "Adam 8-bit",
        "cpu" => "CPU",
        "m2" => "Apple M2",
        "m3max" => "Apple M3 Max",
        "rtx3060" => "NVIDIA RTX 3060",
        "rtx4090" => "NVIDIA RTX 4090",
        "a100" => "NVIDIA A100",
        "h100" => "NVIDIA H100",
        "8xh100" => "8 × NVIDIA H100",
        "dpo" => "DPO",
        "causal_lm" => return tr("predict the next token"),
        "masked_lm" => return tr("fill in hidden tokens"),
        "seq2seq" => return tr("turn one text into another"),
        "none" => return tr("None"),
        _ => "",
    };
    if !fixed.is_empty() {
        return fixed.into();
    }
    let words = id.replace('_', " ");
    let mut c = words.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().collect::<String>() + c.as_str())
}

pub enum PMsg {
    Step { run: usize, step: usize, loss: f32 },
    Failed(usize, String),
    Done,
}

pub struct DesignView {
    reg: Registry,
    design: Design,
    recipe: Json,
    report: Report,
    tab: usize,
    fam: usize,
    sel: usize,
    add_pick: usize,
    bufs: HashMap<String, String>,
    dataset: String,
    data_job: Option<Job<Json>>,
    data_result: Option<Json>,
    /// The tokenizer.json trained here, handed to Train with the design.
    tokenizer: Option<PathBuf>,
    tok_vocab: String,
    probe_kind: usize,
    probe: Option<Stream<PMsg>>,
    runs: Vec<probe::ProbeRun>,
    curves: Vec<Vec<(usize, f32)>>,
    run_errors: Vec<String>,
    summary: Option<Json>,
    recorded: bool,
    history: Vec<crate::results::Record>,
    replaying: Option<usize>,
    guide: usize,
    why: Vec<String>,
    exported: Option<Json>,
    message: String,
    advanced: bool,
    target_size: usize,
    picking_data: bool,
    undo_stack: Vec<Design>,
    redo_stack: Vec<Design>,
    undo_ready: bool,
}

impl Default for DesignView {
    fn default() -> Self {
        let reg = Registry::load();
        let id = std::env::var("MODELDIVE_DESIGN_TEMPLATE").unwrap_or_else(|_| "tiny_llm".into());
        let design = reg.template(&id).or_else(|| reg.templates.first()).map(|t| t.design.clone()).unwrap_or_default();
        let mut v = DesignView {
            recipe: estimate::recipe_defaults(&design),
            report: Report::default(),
            fam: 0,
            tab: std::env::var("MODELDIVE_DESIGN_TAB").ok().and_then(|t| TAB_IDS.iter().position(|x| *x == t)).unwrap_or(0),
            sel: 0,
            add_pick: 0,
            bufs: HashMap::new(),
            dataset: std::env::var("MODELDIVE_DESIGN_DATA").unwrap_or_default(),
            data_job: None,
            data_result: None,
            tokenizer: None,
            tok_vocab: "1024".into(),
            probe_kind: 0,
            probe: None,
            runs: Vec::new(),
            curves: Vec::new(),
            run_errors: Vec::new(),
            summary: None,
            recorded: false,
            history: crate::results::load("design_probe"),
            replaying: None,
            guide: 0,
            why: Vec::new(),
            exported: None,
            message: String::new(),
            advanced: false,
            target_size: 0,
            picking_data: false,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            undo_ready: false,
            design,
            reg,
        };
        v.set_design(v.design.clone());
        v.undo_ready = true;
        v
    }
}

fn human(n: f64) -> String {
    let a = n.abs();
    if a >= 1e12 {
        format!("{:.2}T", n / 1e12)
    } else if a >= 1e9 {
        format!("{:.2}B", n / 1e9)
    } else if a >= 1e6 {
        format!("{:.2}M", n / 1e6)
    } else if a >= 1e3 {
        format!("{:.1}k", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

fn bytes(n: f64) -> String {
    if n >= 1e9 {
        format!("{:.1} GB", n / 1e9)
    } else {
        format!("{:.0} MB", n / 1e6)
    }
}

fn secs(s: f64) -> String {
    if s < 1.0 {
        "< 1 s".into()
    } else if s < 120.0 {
        format!("{s:.0} s")
    } else if s < 7200.0 {
        format!("{:.0} min", s / 60.0)
    } else if s < 172_800.0 {
        format!("{:.1} h", s / 3600.0)
    } else {
        format!("{:.1} d", s / 86400.0)
    }
}

impl DesignView {
    fn push_undo(&mut self) {
        if !self.undo_ready {
            return;
        }
        self.undo_stack.push(self.design.clone());
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }
    fn set_design(&mut self, d: Design) {
        if self.undo_ready && d.to_json() != self.design.to_json() {
            self.push_undo();
        }
        self.fam = dz::FAMILIES.iter().position(|f| f.0 == d.family).unwrap_or(self.fam);
        self.design = d;
        self.recompute();
    }
    fn restore_design(&mut self, d: Design) {
        self.fam = dz::FAMILIES.iter().position(|f| f.0 == d.family).unwrap_or(self.fam);
        self.design = d;
        self.recompute();
    }
    fn recompute(&mut self) {
        self.report = dz::evaluate(&self.design, &self.reg);
        self.recipe.insert("objective", self.design.objective.as_str());
        self.sel = self.sel.min(self.design.blocks.len().saturating_sub(1));
        self.bufs.clear();
    }
    fn running(&self) -> bool {
        self.probe.as_ref().is_some_and(|s| s.open)
    }

    fn state(&self) -> Json {
        let costs = estimate::costs(&self.design, &self.report, &self.recipe);
        let warns: Vec<Json> = estimate::warnings(&self.design, &self.report, &self.recipe).into_iter().map(|(id, sev, msg)| obj! { "id" => id, "severity" => sev, "message" => msg }).collect();
        obj! {
            "tab" => TAB_IDS[self.tab], "design" => self.design.to_json(), "report" => self.report.to_json(), "recipe" => self.recipe.clone(),
            "costs" => costs, "scaling" => estimate::scaling(&self.design, &self.report, &self.recipe), "warnings" => Json::Array(warns),
            "family_profile" => dz::family_profile(&self.design.family), "trains_here" => dz::engine_spec(&self.design, &self.reg, &self.report).is_ok(),
            "selected_block" => self.sel, "dataset" => self.dataset.as_str(), "data" => self.data_result.clone().unwrap_or(Json::Null),
            "probe" => obj! { "kind" => probe::KINDS[self.probe_kind], "running" => self.running(), "runs" => Json::Array(self.runs.iter().map(|r| Json::from(r.label.as_str())).collect()),
                              "last_loss" => Json::Array(self.curves.iter().map(|c| c.last().map_or(Json::Null, |x| Json::from(x.1 as f64))).collect()),
                              "errors" => Json::Array(self.run_errors.iter().map(|e| Json::from(e.as_str())).collect()), "summary" => self.summary.clone().unwrap_or(Json::Null),
                              "history" => self.history.len(), "replaying" => self.replaying.map_or(Json::Null, Json::from) },
            "recommendation" => Json::Array(self.why.iter().map(|w| Json::from(w.as_str())).collect()), "guide_step" => estimate::GUIDE[self.guide].0,
            "exported" => self.exported.clone().unwrap_or(Json::Null), "message" => self.message.as_str(),
        }
    }

    fn start_probe(&mut self, kind: &str, args: &Json) -> Result<String, String> {
        if self.running() {
            return Err(tr("A probe is already running."));
        }
        if self.dataset.trim().is_empty() {
            return Err(tr("Choose a dataset first (Data tab, or open one in Datasets)."));
        }
        let runs = probe::plan(kind, &self.design, &self.reg, &self.recipe, args)?;
        self.probe_kind = probe::KINDS.iter().position(|k| *k == kind).unwrap_or(0);
        self.curves = vec![Vec::new(); runs.len()];
        self.run_errors.clear();
        self.summary = None;
        self.recorded = false;
        self.replaying = None;
        self.runs = runs.clone();
        let path = PathBuf::from(self.dataset.trim());
        let out = crate::settings::dir().join("design").join("probes");
        let n = runs.len();
        self.probe = Some(
            Stream::spawn_model(
                move |send, p| {
                    for (i, r) in runs.into_iter().enumerate() {
                        if p.cancelled() {
                            break;
                        }
                        let plan = crate::train_job::Plan {
                            source: crate::train_job::Source::Spec(r.spec.clone()),
                            data: crate::train_job::DataOpts::from_json(&path, &r.recipe),
                            recipe: r.recipe.clone(),
                            out_dir: out.join(format!("run-{i}")),
                            prompts: Vec::new(),
                            dump: false,
                        };
                        let ctl = modeldive_engine::train::run::Control::default();
                        let fwd = |m: crate::train_job::Msg| match m {
                            crate::train_job::Msg::Event(Event::Step(s)) => send(PMsg::Step { run: i, step: s.step, loss: s.loss }),
                            _ => true,
                        };
                        let prog = |f: f32, m: &str| p.set((i as f32 + f) / n as f32, format!("{} · {m}", r.label));
                        if let Err(e) = crate::train_job::run_plan(&plan, &ctl, &fwd, &prog) {
                            send(PMsg::Failed(i, e.to_string()));
                        }
                    }
                    send(PMsg::Done);
                },
                |why| PMsg::Failed(0, why),
            )
            .named(&tr("Probe runs")),
        );
        Ok(trf("{} probe runs started", &[&n]))
    }

    fn pump(&mut self) {
        let Some(s) = self.probe.as_mut() else { return };
        s.pump();
        let mut done = !s.open;
        for m in s.items.drain(..) {
            match m {
                PMsg::Step { run, step, loss } => {
                    if let Some(c) = self.curves.get_mut(run) {
                        c.push((step, loss));
                    }
                }
                PMsg::Failed(i, e) => self.run_errors.push(format!("{}: {e}", self.runs.get(i).map_or("", |r| r.label.as_str()))),
                PMsg::Done => done = true,
            }
        }
        if done && !self.recorded {
            self.recorded = true;
            let kind = probe::KINDS[self.probe_kind];
            let target = if kind == "pilot" { self.report.params } else { 0.0 };
            let target = if kind == "pilot" {
                dz::engine_spec(&self.design, &self.reg, &self.report).ok().and_then(|s| s.get("decoder").map(probe::llama_params)).unwrap_or(target)
            } else {
                target
            };
            let sum = probe::summarise(kind, &self.runs, &self.curves, target);
            let mut metrics = Vec::new();
            for (i, c) in self.curves.iter().enumerate() {
                if let Some(l) = c.last() {
                    metrics.push((format!("final_loss_{i}"), l.1 as f64));
                }
            }
            if let Some(p) = sum.at(&["fit", "predicted_loss"]).and_then(Json::as_f64) {
                metrics.push(("predicted_loss".into(), p));
            }
            let mut rec = crate::results::Record::new("design_probe", &self.design.name, &format!("{kind} · {}", self.design.name), metrics);
            rec.detail = obj! { "summary" => sum.clone(), "labels" => Json::Array(self.runs.iter().map(|r| Json::from(r.label.as_str())).collect()),
                                "curves" => Json::Array(self.curves.iter().map(|c| Json::Array(c.iter().map(|x| Json::Array(vec![Json::from(x.0 as i64), Json::from(x.1 as f64)])).collect())).collect()),
                                "design" => self.design.to_json(), "recipe" => self.recipe.clone(), "errors" => Json::Array(self.run_errors.iter().map(|e| Json::from(e.as_str())).collect()) };
            crate::results::append(&rec);
            self.history = crate::results::load("design_probe");
            self.summary = Some(sum);
            self.probe = None;
        }
    }

    fn replay(&mut self, i: usize) -> Result<String, String> {
        let r = self.history.get(i).ok_or_else(|| tr("No such recorded probe."))?;
        let d = &r.detail;
        self.curves = d.get("curves").and_then(Json::as_array).unwrap_or(&[]).iter().map(|c| c.as_array().unwrap_or(&[]).iter().filter_map(|p| Some((p.as_array()?.first()?.as_i64()? as usize, p.as_array()?.get(1)?.as_f64()? as f32))).collect()).collect();
        let labels: Vec<String> = d.get("labels").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|l| l.as_str().map(String::from)).collect();
        self.runs = labels.into_iter().map(|label| probe::ProbeRun { label, spec: Json::Null, recipe: Json::Null, params: 0.0, x: 0.0 }).collect();
        self.summary = d.get("summary").cloned();
        self.probe_kind = self.summary.as_ref().and_then(|s| s.get("kind")).and_then(Json::as_str).and_then(|k| probe::KINDS.iter().position(|x| *x == k)).unwrap_or(0);
        self.replaying = Some(i);
        self.recorded = true;
        Ok(r.title.clone())
    }

    fn start_data(&mut self, what: &str, args: &Json) -> Result<String, String> {
        if let Some(p) = args.get("path").and_then(Json::as_str) {
            self.dataset = p.to_string();
        }
        if self.dataset.trim().is_empty() {
            return Err(tr("Choose a dataset first (Data tab, or open one in Datasets)."));
        }
        let path = PathBuf::from(self.dataset.trim());
        let filters = dz::data::Filters::from_json(args);
        let a = args.clone();
        let vocab: usize = args.get("vocab").and_then(Json::as_i64).map(|v| v as usize).unwrap_or_else(|| self.tok_vocab.trim().parse().unwrap_or(1024)).clamp(260, 16384);
        let out = args.get("out").and_then(Json::as_str).map(PathBuf::from).unwrap_or_else(|| crate::settings::dir().join("design").join("data"));
        let job = match what {
            "report" => Job::spawn(move |p| {
                p.set(0.1, tr("reading"));
                let docs = dz::data::documents(&path, 200_000)?;
                Ok(obj! { "kind" => "report", "path" => path.to_string_lossy().to_string(), "hash" => dz::data::file_hash(&path).unwrap_or_default(), "report" => dz::data::report(&docs, &filters) })
            }),
            "clean" => Job::spawn(move |p| {
                let mut sources = vec![(path.clone(), 1.0)];
                if let Some(extra) = a.get("mix").and_then(Json::as_array) {
                    for m in extra {
                        if let (Some(pp), w) = (m.get("path").and_then(Json::as_str), m.get("weight").and_then(Json::as_f64).unwrap_or(1.0)) {
                            sources.push((PathBuf::from(pp), w));
                        }
                    }
                }
                let r = dz::data::clean(&sources, &filters, &out, 500_000, &|f, m| p.set(f, m.to_string()))?;
                Ok(obj! { "kind" => "clean", "result" => r })
            }),
            _ => Job::spawn(move |p| {
                let docs: Vec<String> = dz::data::documents(&path, 50_000)?.into_iter().map(|d| d.0).collect();
                let mut budget = 0usize;
                let cut = docs.iter().position(|d| {
                    budget += d.len();
                    budget > 1_500_000
                });
                // Some to learn from, whatever the number of documents and however long the first.
                let (train, held) = docs.split_at(cut.unwrap_or(docs.len() * 9 / 10).clamp(1, docs.len()));
                let bpe = dz::tokenizer::Bpe::train(train, vocab, &|f| p.set(f, tr("training the tokeniser")));
                if bpe.merges.is_empty() {
                    return Err(tr("No two letters come together often enough to learn from: this text is too short. Choose a longer one."));
                }
                std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
                let file = out.join("tokenizer.json");
                std::fs::write(&file, bpe.to_hf().to_compact()).map_err(|e| e.to_string())?;
                let held: Vec<String> = if held.is_empty() { train.iter().take(50).cloned().collect() } else { held.iter().take(500).cloned().collect() };
                Ok(obj! { "kind" => "tokenizer", "file" => file.to_string_lossy().to_string(), "analysis" => bpe.analyse(&held) })
            }),
        };
        self.data_job = Some(job.named(&tr("Preparing data")));
        Ok(tr("started"))
    }

    fn edit(&mut self, args: &Json) -> Result<String, String> {
        let i = args.get("block").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(self.sel);
        if i >= self.design.blocks.len() {
            return Err(tr("No such block."));
        }
        self.push_undo();
        let b = &mut self.design.blocks[i];
        if let Some(r) = args.get("repeat").and_then(Json::as_i64) {
            b.repeat = r.clamp(1, 10_000) as usize;
        }
        if let (Some(k), Some(v)) = (args.get("param").and_then(Json::as_str), args.get("value").and_then(Json::as_f64)) {
            b.set(k, v);
        }
        if let Some(ps) = args.get("params").and_then(Json::as_object) {
            for (k, v) in ps {
                if let Some(v) = v.as_f64() {
                    b.set(k, v);
                }
            }
        }
        self.sel = i;
        self.recompute();
        Ok(self.report.errors.first().cloned().unwrap_or_else(|| format!("{} parameters", human(self.report.params))))
    }

    fn train_here(&mut self, ctx: &mut Ctx) -> Result<String, String> {
        let spec = dz::engine_spec(&self.design, &self.reg, &self.report)?;
        let mut r = probe::engine_recipe(&self.recipe, &self.design);
        r.insert("spec", spec);
        r.insert("design_name", self.design.name.as_str());
        if !self.dataset.trim().is_empty() {
            r.insert("dataset", self.dataset.trim());
        }
        // The tokenizer made on the Data tab is the one the network should learn with.
        if self.design.family == "llm" {
            r.insert("tokenizer", self.tokenizer.as_ref().filter(|p| p.is_file()).map(|p| p.to_string_lossy().to_string()).unwrap_or_default());
        }
        let mut t = crate::workspace::Target::new();
        t.action = Some(("recipe".to_string(), r));
        ctx.open_in("Train", t);
        Ok(tr("Opened in Train with the design"))
    }

    fn export(&mut self, folder: Option<&str>) -> Result<String, String> {
        let dir = folder.map(PathBuf::from).unwrap_or_else(|| crate::settings::dir().join("design").join("export").join(&self.design.name));
        let r = dz::export::write_project(&dir, &self.design, &self.reg, &self.recipe, self.dataset.trim())?;
        self.exported = Some(r);
        Ok(trf("Project written to {}", &[&dir.display()]))
    }

    fn apply_target_size(&mut self, sz: usize) {
        self.target_size = sz;
        let (dim, layers, heads, kv_heads, ff) = match sz {
            0 => (128.0, 2usize, 4.0, 2.0, 344.0),
            1 => (768.0, 12usize, 12.0, 4.0, 2048.0),
            2 => (2048.0, 16usize, 16.0, 4.0, 5632.0),
            _ => (4096.0, 32usize, 32.0, 8.0, 11008.0),
        };
        for b in &mut self.design.blocks {
            match b.id.as_str() {
                "embedding" | "patch_embed" => {
                    b.set("dim", dim);
                }
                "decoder_layer" => {
                    b.repeat = layers;
                    b.set("heads", heads);
                    if b.get("kv_heads").is_some() {
                        b.set("kv_heads", kv_heads);
                    }
                    b.set("ff", ff);
                    b.params.retain(|(k, _)| k != "head_dim");
                }
                "encoder_layer" => {
                    b.repeat = layers;
                    b.set("heads", heads);
                    b.set("ff", ff);
                }
                "mamba_layer" | "rwkv_layer" | "xlstm_layer" => {
                    b.repeat = layers;
                }
                _ => {}
            }
        }
        self.recompute();
        self.recipe = estimate::recipe_defaults(&self.design);
    }
}

fn arr_f(j: &Json) -> Vec<f64> {
    match j {
        Json::Str(s) => s.split([',', 'x', ' ']).filter_map(|x| x.trim().parse().ok()).collect(),
        _ => j.as_array().map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_default(),
    }
}

impl View for DesignView {
    fn name(&self) -> &'static str {
        mark("Design")
    }
    fn group(&self) -> &'static str {
        mark("Build")
    }
    fn hint(&self) -> &'static str {
        mark("Design and train a model from scratch, for any family: blocks, checks, estimates, recipe, probes, export")
    }
    fn section(&self) -> Section {
        Section::Build
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        self.running() || self.data_job.as_ref().is_some_and(|j| j.result.is_none())
    }
    fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }
    fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }
    fn undo_label(&self) -> Option<String> {
        (!self.undo_stack.is_empty()).then(|| tr("Architecture Designer edit"))
    }
    fn redo_label(&self) -> Option<String> {
        (!self.redo_stack.is_empty()).then(|| tr("Architecture Designer edit"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(self.design.clone());
        self.restore_design(prev);
        Some(tr("Architecture Designer edit"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(self.design.clone());
        self.restore_design(next);
        Some(tr("Architecture Designer edit"))
    }
    fn wants_path(&self) -> bool {
        self.picking_data
    }
    fn cancel_path(&mut self) {
        self.picking_data = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        if self.picking_data {
            self.picking_data = false;
            self.dataset = path.to_string();
        }
    }
    fn context(&self, _ctx: &Ctx) -> String {
        format!("Design view. {}", self.state().to_compact().chars().take(3500).collect::<String>())
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        self.state()
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let res = t("object", "design, report {params, active_params, forward_flops_per_example, blocks[{in,out,params,error}], errors}, recipe, costs {train_memory_bytes, per_device[{seconds, fits_training}]}, scaling, warnings, probe {running, runs, last_loss, summary}, data, exported.");
        let fams: Vec<&'static str> = dz::FAMILIES.iter().map(|f| f.0).collect();
        let fams: &'static [&'static str] = Box::leak(fams.into_boxed_slice());
        vec![
            ActionSpec::new("tab", mark("Show a Design tab"), "Switch to design, guide, data, recipe, probes or blocks.").choice("tab", "The tab.", &TAB_IDS).req().returns("data", res.clone()),
            ActionSpec::new("template", mark("Start from a template"), "Replace the design with a registry template (ids from view.design.read → or the Blocks tab; e.g. gpt2, llama2_7b, mistral_7b, t5_small, bert_base, mamba_130m, rwkv_169m, resnet18, vit_b16, unet_seg, ddpm_unet, dit_s2, whisper_tiny, clip_b32, gcn_cora, xgb, ppo, kan).").str("id", "Template id.").req().returns("data", res.clone()),
            ActionSpec::new("family", mark("Pick a model family"), "Switch family and load its first template.").choice("family", "Family.", fams).req().returns("data", res.clone()),
            ActionSpec::new("set", mark("Set the whole design"), "Replace the design: {name, family, objective, input: [shape], blocks: [{id, params: {...}, repeat}]}.").any("design", "The design JSON.").req().returns("data", res.clone()),
            ActionSpec::new("from_model", mark("Start from the open model"), "Read the open model's config.json and rebuild its architecture as blocks (decoder-only transformers).").returns("data", res.clone()),
            ActionSpec::new("add", mark("Add a block"), "Insert a registry block (id) at position at (default: after the selected block) with params and repeat.").str("id", "Block id.").req().int("at", "Position (0-based).").any("params", "Parameters.").int("repeat", "Repetitions.").returns("data", res.clone()),
            ActionSpec::new("remove", mark("Remove a block"), "Remove block number block (0-based).").int("block", "Block index.").req().returns("data", res.clone()),
            ActionSpec::new("edit", mark("Change a block"), "Set a block's parameter (param, value), several (params) or repeat.").int("block", "Block index.").str("param", "Parameter name.").num("value", "Value.").any("params", "Several parameters.").int("repeat", "Repetitions.").returns("data", res.clone()),
            ActionSpec::new("input", mark("Set the input shape"), "The input shape: [tokens] for text, [c, h, w] for pictures, [samples] for audio, [t, features] for series, [nodes, features] for graphs.").any("shape", "List of sizes (or \"3x224x224\").").req().returns("data", res.clone()),
            ActionSpec::new("recipe", mark("Set the recipe"), "Change recipe keys: stage, objective, optimizer, lr, schedule, warmup, batch, accumulation, steps, precision, clip, weight_decay, dropout, init, curriculum, checkpointing, optimizer_8bit, ema, checkpoint_every, eval_every, seed, dataset_tokens, dataset_examples, device, hours.").any("values", "Object of recipe keys.").req().returns("data", res.clone()),
            ActionSpec::new("recommend", mark("Recommend a design"), "Propose architecture + recipe from the goal, with reasons: family, dataset_tokens (text) or dataset_examples, device (cpu, m2, m3max, rtx3060, rtx4090, a100, h100, 8xh100), hours, vocab, context.").any("goal", "The goal object.").returns("data", res.clone()),
            ActionSpec::new("dataset", mark("Choose the dataset"), "The data file for probes, data tools and training (Parquet, CSV, JSON/JSONL, text).").path("path", "Dataset file.").req().returns("data", res.clone()),
            ActionSpec::new("data_report", mark("Data quality report"), "Documents, lengths, exact/near duplicates, filtered rows, formats (pretraining/instruction/chat/preference), scripts, token estimate.").path("path", "Dataset file (default: the chosen one).").int("min_chars", "Shortest kept document.").int("max_chars", "Longest kept document.").long().read_only().returns("data", res.clone()),
            ActionSpec::new("clean", mark("Clean, deduplicate and mix"), "Filter, de-duplicate, mix with other sources by weight and write train.jsonl / val.jsonl.").any("mix", "Extra sources [{path, weight}].").path("out", "Output folder.").int("min_chars", "Shortest kept document.").int("max_chars", "Longest kept document.").bool("dedup", "Remove duplicates.").num("val_fraction", "Validation share.").long().returns("data", res.clone()),
            ActionSpec::new("tokenizer", mark("Train a tokeniser"), "Train a byte-level BPE tokeniser on the dataset, write tokenizer.json (Hugging Face format) and analyse it (bytes per token, tokens per word, use).").int("vocab", "Vocabulary size (260–16384).").path("out", "Output folder.").long().returns("data", res.clone()),
            ActionSpec::new("probe", mark("Run probe trainings"), "Short real training runs on the dataset, streamed live and recorded: pilot (2–3 scales, power-law fit, forecast with interval), lr_range, overfit (one batch), search (grid/random over lrs × batches).").choice("kind", "Probe kind.", &probe::KINDS).req().int("steps", "Steps per run.").any("lrs", "Learning rates.").any("batches", "Batch sizes.").choice("mode", "Search mode.", &["grid", "random"]).int("trials", "Random trials.").long().returns("data", res.clone()),
            ActionSpec::new("cancel", mark("Cancel the probes"), "Stop the running probe runs.").returns("data", res.clone()),
            ActionSpec::new("replay", mark("Replay a recorded probe"), "Show a probe from the results store (index from the oldest, 0).").int("index", "Record index.").req().read_only().returns("data", res.clone()),
            ActionSpec::new("train", mark("Train here"), "Hand the design (if every block maps to the training engine) and the recipe to the Train view for a live run.").returns("data", res.clone()),
            ActionSpec::new("export", mark("Export the project"), "Write a ready-to-run PyTorch project (model.py, data.py, train.py, configs, SLURM script, cloud job spec, reproducibility bundle).").path("folder", "Output folder.").returns("data", res.clone()),
            ActionSpec::new("custom_block", mark("Add a custom block"), "Add a block definition (registry format: id, title, in, out, p, v, w, f, a, kv, chk, eng, torch, paper) saved to <settings>/blocks/custom.json.").any("block", "The block definition.").req().returns("data", res.clone()),
            ActionSpec::new("coverage", mark("List every technique"), "The registry coverage table: id, category, families, paper, trains_here, pytorch_export.").read_only().returns("coverage", t("array", "One row per block.")),
            ActionSpec::new("guide", mark("Go to a guide step"), "Guided mode: goal, template, architecture, data, recipe, check, run.").choice("step", "Step.", &["goal", "template", "architecture", "data", "recipe", "check", "run"]).req().returns("data", res.clone()),
            ActionSpec::new("read", mark("Read the Design state"), "Everything the view shows, as data.").read_only().returns("data", res),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).map(String::from);
        let r: Result<String, String> = match action {
            "tab" => {
                self.tab = TAB_IDS.iter().position(|t| Some(t.to_string()) == s("tab")).unwrap_or(self.tab);
                Ok(TAB_IDS[self.tab].into())
            }
            "template" => match self.reg.template(&s("id").unwrap_or_default()).cloned() {
                Some(t) => {
                    self.set_design(t.design);
                    self.recipe = estimate::recipe_defaults(&self.design);
                    Ok(t.title)
                }
                None => Err(tr("No such template.")),
            },
            "family" => {
                let f = s("family").unwrap_or_default();
                match self.reg.templates_of(&f).first().map(|t| t.design.clone()) {
                    Some(d) => {
                        self.set_design(d);
                        Ok(f)
                    }
                    None => Err(tr("No such family.")),
                }
            }
            "set" => {
                let j = match args.get("design") {
                    Some(Json::Str(x)) => Json::parse(x).unwrap_or(Json::Null),
                    Some(x) => x.clone(),
                    None => Json::Null,
                };
                Design::from_json(&j).map(|d| {
                    self.set_design(d);
                    format!("{} parameters", human(self.report.params))
                })
            }
            "from_model" => {
                let cfg = ctx.model.as_ref().map(|m| if m.path.is_dir() { m.path.join("config.json") } else { m.path.with_file_name("config.json") });
                match cfg.and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| Json::parse(&t).ok()).and_then(|c| dz::from_hf_config(&c)) {
                    Some(d) => {
                        self.set_design(d);
                        Ok(format!("{} parameters", human(self.report.params)))
                    }
                    None => Err(tr("The open model has no decoder config.json the designer can read.")),
                }
            }
            "add" => {
                let id = s("id").unwrap_or_default();
                if self.reg.block(&id).is_none() {
                    Err(tr("No such block."))
                } else {
                    let mut b = Inst::new(&id);
                    b.repeat = args.get("repeat").and_then(Json::as_i64).unwrap_or(1).max(1) as usize;
                    for (k, v) in args.get("params").and_then(Json::as_object).unwrap_or(&[]) {
                        if let Some(v) = v.as_f64() {
                            b.set(k, v);
                        }
                    }
                    let at = args.get("at").and_then(Json::as_i64).map(|v| v as usize).unwrap_or(if self.design.blocks.is_empty() { 0 } else { self.sel + 1 }).min(self.design.blocks.len());
                    self.push_undo();
                    self.design.blocks.insert(at, b);
                    self.sel = at;
                    self.recompute();
                    Ok(format!("{} blocks", self.design.blocks.len()))
                }
            }
            "remove" => {
                let i = args.get("block").and_then(Json::as_i64).unwrap_or(-1);
                if i >= 0 && (i as usize) < self.design.blocks.len() {
                    self.push_undo();
                    self.design.blocks.remove(i as usize);
                    self.recompute();
                    Ok(format!("{} blocks", self.design.blocks.len()))
                } else {
                    Err(tr("No such block."))
                }
            }
            "edit" => self.edit(args),
            "input" => {
                let v = arr_f(args.get("shape").unwrap_or(&Json::Null));
                if v.is_empty() {
                    Err(tr("Give the input shape."))
                } else {
                    self.push_undo();
                    self.design.input = v;
                    self.recompute();
                    Ok(self.report.errors.first().cloned().unwrap_or_else(|| "ok".into()))
                }
            }
            "recipe" => {
                let v = match args.get("values") {
                    Some(Json::Str(x)) => Json::parse(x).unwrap_or(Json::Null),
                    Some(x) => x.clone(),
                    None => args.clone(),
                };
                for (k, val) in v.as_object().unwrap_or(&[]) {
                    self.recipe.insert(k.as_str(), val.clone());
                    if k == "objective" {
                        if let Some(o) = val.as_str() {
                            self.design.objective = o.to_string();
                        }
                    }
                }
                self.bufs.clear();
                Ok("recipe set".into())
            }
            "recommend" => {
                let mut goal = args.get("goal").cloned().unwrap_or_else(|| args.clone());
                if goal.get("family").is_none() {
                    goal.insert("family", self.design.family.as_str());
                }
                for k in ["device", "hours", "dataset_tokens", "dataset_examples"] {
                    if goal.get(k).is_none() {
                        if let Some(v) = self.recipe.get(k) {
                            goal.insert(k, v.clone());
                        }
                    }
                }
                let (d, recipe, why) = estimate::recommend(&goal, &self.reg);
                self.set_design(d);
                self.recipe = recipe;
                self.why = why;
                Ok(self.why.join(" "))
            }
            "dataset" => {
                self.dataset = s("path").unwrap_or_default();
                Ok(self.dataset.clone())
            }
            "data_report" => self.start_data("report", args),
            "clean" => self.start_data("clean", args),
            "tokenizer" => self.start_data("tokenizer", args),
            "probe" => self.start_probe(&s("kind").unwrap_or_else(|| "lr_range".into()), args),
            "cancel" => {
                if let Some(p) = &self.probe {
                    p.progress.cancel();
                }
                Ok("cancelling".into())
            }
            "replay" => self.replay(args.get("index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize),
            "train" => self.train_here(ctx),
            "export" => self.export(s("folder").as_deref()),
            "custom_block" => {
                let b = match args.get("block") {
                    Some(Json::Str(x)) => Json::parse(x).unwrap_or(Json::Null),
                    Some(x) => x.clone(),
                    None => Json::Null,
                };
                match dz::BlockDef::from_json(&b, "custom.json") {
                    Ok(d) => {
                        let file = dz::user_dir().join("custom.json");
                        let mut all = std::fs::read_to_string(&file).ok().and_then(|t| Json::parse(&t).ok()).and_then(|j| j.get("blocks").and_then(Json::as_array).map(|a| a.to_vec())).unwrap_or_default();
                        all.retain(|x| x.get("id").and_then(Json::as_str) != Some(d.id.as_str()));
                        all.push(b);
                        let saved = std::fs::create_dir_all(dz::user_dir())
                            .and_then(|()| modeldive_core::map::atomic_write(&file, obj! { "format" => "modeldive-blocks/1", "blocks" => Json::Array(all) }.to_pretty().as_bytes()));
                        match saved {
                            Ok(()) => {
                                let id = d.id.clone();
                                self.reg.put(d);
                                self.recompute();
                                Ok(id)
                            }
                            Err(e) => {
                                let msg = trf("Could not save custom block: {}", &[&e]);
                                ctx.notify(modeldive_ui::NoticeKind::Error, msg.clone());
                                Err(msg)
                            }
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            "coverage" => Ok(self.reg.coverage().to_compact()),
            "guide" => {
                self.guide = estimate::GUIDE.iter().position(|g| Some(g.0.to_string()) == s("step")).unwrap_or(self.guide);
                self.tab = 1;
                Ok(estimate::GUIDE[self.guide].0.into())
            }
            "read" => Ok("read".into()),
            _ => return None,
        };
        Some(match r {
            Ok(m) => {
                self.message = m.clone();
                m
            }
            Err(e) => {
                self.message = e.clone();
                e
            }
        })
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(d) = &target.dataset {
            self.dataset = d.clone();
        }
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        if let Some(j) = self.data_job.as_mut() {
            if let Some(res) = j.done() {
                match res {
                    Ok(v) => {
                        if v.get("kind").and_then(Json::as_str) == Some("tokenizer") {
                            self.tokenizer = v.get("file").and_then(Json::as_str).map(PathBuf::from);
                        }
                        self.data_result = Some(v.clone())
                    }
                    Err(e) => {
                        self.message = e.clone();
                        self.data_result = Some(obj! { "kind" => "error", "error" => e.clone() });
                    }
                }
                self.data_job = None;
            }
        }
        if self.dataset.is_empty() {
            if let Some(d) = &ctx.ws.dataset {
                self.dataset = d.clone();
            }
        }
        if let Ok(steps) = std::env::var("MODELDIVE_DESIGN_ACTS") {
            // Snapshot/test hook: "action {json};action {json}" run once.
            if !self.recorded && self.message.is_empty() {
                for part in steps.split(';').filter(|p| !p.trim().is_empty()) {
                    let (a, j) = part.trim().split_once(' ').unwrap_or((part.trim(), "{}"));
                    let args = Json::parse(j).unwrap_or_else(|_| Json::object());
                    self.act(ctx, a, &args);
                }
                if self.message.is_empty() {
                    self.message = " ".into();
                }
            }
        }
        let (body, click) = crate::components::header::header_bound(ui, r, &tr("Design"), &tr(self.hint()), &[tr("Train here"), tr("Export project")], &["train", "export"]);
        match click {
            Some(0) => {
                match self.train_here(ctx) {
                    Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                    Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                }
            }
            Some(1) => {
                match self.export(None) {
                    Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                    Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                }
            }
            _ => {}
        }
        self.advanced = ctx.settings.is_advanced();
        let show_all_tabs = self.advanced || self.tab >= 3;
        let tab_count = if show_all_tabs { TABS.len() } else { 3 };
        if let Some(k) = draw_design_mode_bar(ui, Rect::new(body.x, body.y, body.w, 36.0), tab_count, self.tab.min(tab_count - 1)) {
            self.tab = k;
        }
        let inner = Rect::new(body.x, body.y + 46.0, body.w, (body.h - 46.0).max(200.0));
        match self.tab {
            0 => self.draw_design(ui, ctx, inner),
            1 => self.draw_guide(ui, ctx, inner),
            2 => self.draw_data(ui, inner),
            3 => self.draw_recipe(ui, inner),
            4 => self.draw_probes(ui, inner),
            _ => self.draw_blocks(ui, inner),
        }
    }
}

impl DesignView {
    fn draw_design(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = design_tab_color(0, t.dark);
        let lw = (r.w * 0.51).max(290.0).min((r.w - 260.0).max(260.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(200.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(180.0), r.y, r.h);
        if !self.advanced {
            let mut y = left.y;
            // 1) Starter architecture family strip with bespoke pure-vector family icons.
            ui.label(ui.at(left, 0.0, left.w, y, 18.0), &tr("Architecture starter templates"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            // (template_id, title, tag, family_icon_kind)
            const STARTERS: [(&str, &str, &str, u8); 6] = [
                ("llama32_1b", "Llama", "LLM", 0),
                ("gemma2b", "Gemma", "LLM", 0),
                ("qwen25_05b", "Qwen", "LLM", 0),
                ("mixtral", "MoE", "Sparse", 1),
                ("mamba_130m", "Mamba", "SSM", 2),
                ("vit_b16", "ViT", "Vision", 3),
            ];
            let tpl_ws: Vec<f32> = STARTERS
                .iter()
                .map(|(_, lbl, tag, _)| ui.text_width(lbl, 11.5, Font::Bold) + ui.text_width(tag, 9.0, Font::Regular) + 46.0)
                .collect();
            let tpl_tot: f32 = tpl_ws.iter().sum::<f32>() + (STARTERS.len().saturating_sub(1)) as f32 * 7.0;
            let mut pick_tpl: Option<&str> = None;
            crate::components::hstrip(ui, id("design-tpl-strip"), Rect::new(left.x, y, left.w, 32.0), tpl_tot, t.page, |ui, sr, sx| {
                let mut px = 0.0f32;
                for (&(tid, lbl, tag, kind), &pw) in STARTERS.iter().zip(&tpl_ws) {
                    let cr = ui.at(sr, px - sx, pw, sr.y + 1.0, 30.0);
                    let active = self.design.name == tid;
                    let hov = ui.hover(cr);
                    let col = starter_kind_color(kind, t.dark);
                    ui.canvas.fill_round_rect(
                        cr,
                        8.0,
                        if active {
                            col.with_alpha(if t.dark { 0.24 } else { 0.13 })
                        } else if hov {
                            t.surface.mix(col, if t.dark { 0.10 } else { 0.05 })
                        } else {
                            t.surface
                        },
                    );
                    ui.canvas.stroke_round_rect(
                        cr,
                        8.0,
                        if active { 1.3 } else { 1.0 },
                        if active { col.with_alpha(0.75) } else if hov { col.with_alpha(0.42) } else { t.border.with_alpha(0.70) },
                    );
                    let ic = ui.at(cr, 8.0, 15.0, cr.y + 7.5, 15.0);
                    draw_starter_icon(ui.canvas, ic, kind, if active || hov { col } else { t.muted });
                    let lw_t = ui.text_width(lbl, 11.5, Font::Bold);
                    ui.label(ui.at(cr, 27.0, lw_t + 4.0, cr.y + 6.0, 18.0), lbl, 11.5, if active { Font::Bold } else { Font::Medium }, if active { col } else { t.ink });
                    let tag_w = ui.text_width(tag, 9.0, Font::Regular) + 8.0;
                    let tr_r = ui.at(cr, cr.w - tag_w - 6.0, tag_w, cr.y + 7.0, 16.0);
                    ui.canvas.fill_round_rect(tr_r, 4.0, col.with_alpha(if t.dark { 0.18 } else { 0.10 }));
                    ui.label_center(tr_r, tag, 9.0, Font::Medium, col);
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cr, lbl, active) {
                        pick_tpl = Some(tid);
                    }
                    px += pw + 7.0;
                }
            });
            if let Some(tid) = pick_tpl {
                if let Some(tpl) = self.reg.template(tid).cloned() {
                    self.set_design(tpl.design);
                    self.recipe = estimate::recipe_defaults(&self.design);
                }
            }
            y += 40.0;

            // 2) Target scale selector with ascending scale-bar icons.
            ui.label(ui.at(left, 0.0, left.w, y, 18.0), &tr("Target size"), 11.5, Font::Bold, t.muted);
            y += 22.0;
            let sizes = [
                (0usize, tr("Tiny (trains here)")),
                (1, tr("Small (~125M)")),
                (2, tr("Medium (~1B)")),
                (3, tr("Large (~7B)")),
            ];
            let sz_ws: Vec<f32> = sizes.iter().map(|(_, lbl)| ui.text_width(lbl, 11.5, Font::Bold) + 44.0).collect();
            let sz_tot: f32 = sz_ws.iter().sum::<f32>() + (sizes.len().saturating_sub(1)) as f32 * 7.0;
            let mut pick_sz: Option<usize> = None;
            crate::components::hstrip(ui, id("design-sz-strip"), Rect::new(left.x, y, left.w, 30.0), sz_tot, t.page, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for ((sz, lbl), &sw) in sizes.iter().zip(&sz_ws) {
                    let cr = ui.at(sr, ox - sx, sw, sr.y + 1.0, 28.0);
                    let active = self.target_size == *sz;
                    let hov = ui.hover(cr);
                    ui.canvas.fill_round_rect(
                        cr,
                        8.0,
                        if active { accent.with_alpha(if t.dark { 0.24 } else { 0.13 }) } else if hov { t.surface.mix(accent, 0.06) } else { t.surface },
                    );
                    ui.canvas.stroke_round_rect(
                        cr,
                        8.0,
                        if active { 1.25 } else { 1.0 },
                        if active { accent.with_alpha(0.75) } else { t.border.with_alpha(0.70) },
                    );
                    let ic = ui.at(cr, 8.0, 14.0, cr.y + 7.0, 14.0);
                    draw_scale_bars(ui.canvas, ic, *sz, if active { accent } else { t.muted });
                    ui.label(ui.at(cr, 26.0, (cr.w - 32.0).max(20.0), cr.y + 5.0, 18.0), lbl, 11.5, if active { Font::Bold } else { Font::Medium }, if active { accent } else { t.ink2 });
                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(cr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, cr, lbl, active) {
                        pick_sz = Some(*sz);
                    }
                    ox += sw + 7.0;
                }
            });
            if let Some(sz) = pick_sz {
                self.apply_target_size(sz);
            }
            y += 38.0;

            // 3) Interactive Visual Neural-Network Layer Flow Stack + Educational Block Explainer!
            let explain_h = 74.0;
            let list_h = (left.bottom() - y - explain_h - 10.0).max(140.0);
            let p = ui.panel(Rect::new(left.x, y, left.w, list_h), &trf("Architecture Flow · {}", &[&self.design.name]));
            let sel = self.sel;
            let total_p = self.report.params.max(1.0);
            let mut clicked = None;
            let blocks_info: Vec<(usize, String, String, usize, String, f64, bool)> = self
                .report
                .blocks
                .iter()
                .map(|b| {
                    let title = if b.title.is_empty() { b.id.clone() } else { b.title.clone() };
                    let shape = format!("{:?}", b.shape_out.iter().map(|v| *v as i64).collect::<Vec<_>>());
                    (b.index, b.id.clone(), title, b.repeat, shape, b.weights * b.repeat as f64, b.error.is_some())
                })
                .collect();
            let n_blocks = blocks_info.len();
            ui.scroll(0xD5_11, p, |ui, area| {
                let mut cy = area.y;
                let bw = (area.w - 10.0).max(120.0);
                for (i, (idx, bid, title, rep, shape, w_params, bad)) in blocks_info.iter().enumerate() {
                    let card = Rect::new(area.x, cy, bw, 54.0);
                    let on = *idx == sel;
                    let hov = ui.hover(card);
                    let col = if *bad { t.critical } else { layer_block_color(bid, t.dark) };
                    ui.canvas.fill_round_rect(
                        Rect::new(card.x + 0.5, card.y + 1.5, card.w - 1.0, card.h),
                        9.0,
                        Color::BLACK.with_alpha(if t.dark { 0.24 } else { 0.04 }),
                    );
                    ui.canvas.fill_round_rect(
                        card,
                        9.0,
                        if on { t.surface.mix(col, if t.dark { 0.16 } else { 0.07 }) } else if hov { t.surface.mix(col, if t.dark { 0.08 } else { 0.035 }) } else { t.surface },
                    );
                    ui.canvas.stroke_round_rect(
                        card,
                        9.0,
                        if on { 1.35 } else { 1.0 },
                        if on { col.with_alpha(0.80) } else if hov { col.with_alpha(0.45) } else { t.border.with_alpha(0.68) },
                    );
                    if on {
                        let rail = ui.at(card, 2.5, 3.2, card.y + 9.0, card.h - 18.0);
                        ui.canvas.fill_round_rect(rail, 1.6, col);
                    }

                    // Leading machined 30x30 layer icon badge.
                    let ic = ui.at(card, 11.0, 30.0, card.y + 12.0, 30.0);
                    draw_layer_block_icon(ui.canvas, ic, bid, col, on, t.dark);

                    // Top row: Title + repeat pill (leading) | shape pill + param count (trailing).
                    let tx = 49.0;
                    let shape_w = (ui.text_width(shape, 9.5, Font::Mono) + 12.0).min(bw * 0.28);
                    let param_txt = human(*w_params);
                    let param_w = (ui.text_width(&param_txt, 10.5, Font::Mono) + 6.0).max(40.0);
                    let trail_w = shape_w + param_w + 8.0;
                    let rep_txt = if *rep > 1 { format!("×{rep}") } else { String::new() };
                    let rep_w = if rep_txt.is_empty() { 0.0 } else { ui.text_width(&rep_txt, 9.5, Font::Bold) + 12.0 };
                    let title_max = (bw - tx - trail_w - rep_w - 14.0).max(40.0);
                    let title_w = ui.text_width(title, 12.0, Font::Bold).min(title_max);
                    ui.label(ui.at(card, tx, title_max, card.y + 8.0, 16.0), title, 12.0, if on { Font::Bold } else { Font::Medium }, if *bad { t.critical } else { t.ink });
                    if !rep_txt.is_empty() {
                        let rr = ui.at(card, tx + title_w + 6.0, rep_w, card.y + 8.0, 16.0);
                        ui.canvas.fill_round_rect(rr, 4.5, col.with_alpha(if t.dark { 0.28 } else { 0.16 }));
                        ui.label_center(rr, &rep_txt, 9.5, Font::Bold, col);
                    }

                    // Trailing shape badge + parameter count.
                    let pr = ui.at(card, bw - param_w - 10.0, param_w, card.y + 8.0, 16.0);
                    ui.label_right(pr, &param_txt, 10.5, Font::Mono, if on { col } else { t.ink2 });
                    let sr = ui.at(card, bw - param_w - shape_w - 16.0, shape_w, card.y + 8.0, 16.0);
                    ui.canvas.fill_round_rect(sr, 4.5, t.wash);
                    ui.label_center(sr, shape, 9.5, Font::Mono, t.muted);

                    // Bottom inline parameter share bar inside card.
                    let share = (*w_params / total_p).clamp(0.0, 1.0) as f32;
                    let pct = format!("{:.0}%", share * 100.0);
                    let bar_w = (bw - tx - 46.0).max(40.0);
                    let bar_r = ui.at(card, tx, bar_w, card.y + 34.0, 6.0);
                    ui.canvas.fill_round_rect(bar_r, 3.0, t.track);
                    if share > 0.005 {
                        ui.canvas.fill_round_rect(ui.at(bar_r, 0.0, (bar_r.w * share).max(4.0), bar_r.y, bar_r.h), 3.0, col.with_alpha(0.75));
                    }
                    ui.label_right(ui.at(card, bw - 42.0, 32.0, card.y + 30.0, 14.0), &pct, 9.5, Font::Mono, t.muted);

                    if hov {
                        ui.set_cursor(Cursor::Hand);
                    }
                    if ui.clicked(card) {
                        clicked = Some(*idx);
                    }
                    cy += card.h;
                    // Downward tensor-flow arrow connector between layers.
                    if i + 1 < n_blocks {
                        let ax = card.x + if ui.state.rtl { card.w - 26.0 } else { 26.0 };
                        let arrow_col = t.border.mix(col, 0.45);
                        ui.canvas.line(ax, cy + 2.0, ax, cy + 12.0, 1.35, arrow_col);
                        ui.canvas.polyline(&[(ax - 3.2, cy + 8.8), (ax, cy + 12.2), (ax + 3.2, cy + 8.8)], 1.35, arrow_col);
                        cy += 14.0;
                    }
                }
                cy + 6.0 - area.y
            });
            if let Some(i) = clicked {
                self.sel = i;
            }

            // 4) Interactive Block Explainer card at bottom of left column.
            let exp_r = Rect::new(left.x, y + list_h + 10.0, left.w, explain_h);
            if let Some(b) = self.design.blocks.get(self.sel) {
                if let Some(def) = self.reg.block(&b.id) {
                    let bcol = layer_block_color(&b.id, t.dark);
                    ui.canvas.fill_round_rect(exp_r, 9.0, t.surface.mix(bcol, if t.dark { 0.08 } else { 0.035 }));
                    ui.canvas.stroke_round_rect(exp_r, 9.0, 1.0, bcol.with_alpha(0.32));
                    let heading = if def.paper.is_empty() { def.title.clone() } else { format!("{} · {}", def.title, def.paper) };
                    ui.label(ui.at(exp_r, 12.0, exp_r.w - 24.0, exp_r.y + 8.0, 16.0), &heading, 11.5, Font::Bold, bcol);
                    ui.paragraph(ui.at(exp_r, 12.0, exp_r.w - 24.0, exp_r.y + 27.0, 40.0), &def.about, 10.5, Font::Regular, t.ink2);
                }
            }
            self.draw_numbers(ui, ctx, right);
            return;
        }
        // Advanced mode: Family, template, input shape, visual block stack, add/remove, and parameter inspector.
        let fams: Vec<String> = dz::FAMILIES.iter().map(|f| tr(f.1)).collect();
        let hw = (left.w - 10.0) / 2.0;
        if let Some(k) = act::dropdown(ui, "family", 0xD5_01, ui.at(left, 0.0, hw, left.y, 30.0), &fams, self.fam) {
            if let Some(d) = self.reg.templates_of(dz::FAMILIES[k].0).first().map(|t| t.design.clone()) {
                self.fam = k;
                self.set_design(d);
                self.recipe = estimate::recipe_defaults(&self.design);
            }
        }
        let temps: Vec<(String, Design)> = self.reg.templates_of(dz::FAMILIES[self.fam].0).iter().map(|t| (t.title.clone(), t.design.clone())).collect();
        let names: Vec<String> = temps.iter().map(|t| t.0.clone()).collect();
        let cur = temps.iter().position(|t| t.1.name == self.design.name).unwrap_or(0);
        if let Some(k) = act::dropdown(ui, "template", 0xD5_02, ui.at(left, hw + 10.0, hw, left.y, 30.0), &names, cur) {
            self.set_design(temps[k].1.clone());
            self.recipe = estimate::recipe_defaults(&self.design);
        }
        let y = left.y + 38.0;
        ui.label(ui.at(left, 0.0, 90.0, y + 6.0, 20.0), &tr("Input shape"), 12.0, Font::Regular, t.muted);
        let key = "input".to_string();
        let mut v = self.bufs.get(&key).cloned().unwrap_or_else(|| self.design.input.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(" x "));
        if act::text_field(ui, "input", 0xD5_03, ui.at(left, 96.0, left.w - 96.0, y, 28.0), &mut v, "3 x 224 x 224") {
            let s = arr_f(&Json::from(v.as_str()));
            if !s.is_empty() && s != self.design.input {
                self.push_undo();
                self.design.input = s;
                self.report = dz::evaluate(&self.design, &self.reg);
            }
        }
        self.bufs.insert(key, v);
        let list = Rect::new(left.x, y + 36.0, left.w, (left.h - 36.0 - 38.0) * 0.54);
        let p = ui.panel(list, &tr("Blocks"));
        let rows: Vec<(usize, String, String, usize, String, String, bool)> = self
            .report
            .blocks
            .iter()
            .map(|b| {
                let title = if b.title.is_empty() { b.id.clone() } else { b.title.clone() };
                (b.index, b.id.clone(), title, b.repeat, format!("{:?}", b.shape_out.iter().map(|v| *v as i64).collect::<Vec<_>>()), human(b.weights * b.repeat as f64), b.error.is_some())
            })
            .collect();
        let mut clicked = None;
        let sel = self.sel;
        ui.scroll(0xD5_10, p, |ui, area| {
            let mut cy = area.y;
            let bw = (area.w - 8.0).max(100.0);
            for (idx, bid, title, rep, shape, w_txt, bad) in &rows {
                let row = Rect::new(area.x, cy, bw, 36.0);
                let on = *idx == sel;
                let col = if *bad { t.critical } else { layer_block_color(bid, t.dark) };
                ui.canvas.fill_round_rect(
                    row,
                    7.0,
                    if on { t.surface.mix(col, if t.dark { 0.18 } else { 0.09 }) } else if ui.hover(row) { t.wash } else { t.surface },
                );
                ui.canvas.stroke_round_rect(row, 7.0, if on { 1.2 } else { 1.0 }, if on { col.with_alpha(0.70) } else { t.border.with_alpha(0.55) });
                if ui.hover(row) {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(row) {
                    clicked = Some(*idx);
                }
                let ic = ui.at(row, 7.0, 22.0, row.y + 7.0, 22.0);
                draw_layer_block_icon(ui.canvas, ic, bid, col, on, t.dark);
                let rep_s = if *rep > 1 { format!(" ×{rep}") } else { String::new() };
                ui.label(ui.at(row, 35.0, (bw * 0.56 - 35.0).max(40.0), row.y + 9.0, 18.0), &format!("{title}{rep_s}"), 11.5, if on { Font::Bold } else { Font::Medium }, if *bad { t.critical } else { t.ink });
                ui.label_right(ui.at(row, bw * 0.56, bw * 0.44 - 8.0, row.y + 9.0, 18.0), &format!("{shape} · {w_txt}"), 10.5, Font::Mono, t.muted);
                cy += 41.0;
            }
            cy - area.y
        });
        if let Some(i) = clicked {
            self.sel = i;
            self.bufs.retain(|k, _| k == "input");
        }
        // Add / remove.
        let ay = list.bottom() + 6.0;
        let fam = dz::FAMILIES[self.fam].0;
        let avail: Vec<(String, String)> = self.reg.blocks_of(fam).iter().map(|b| (b.id.clone(), b.title.clone())).collect();
        let anames: Vec<String> = avail.iter().map(|a| a.1.clone()).collect();
        let bw = 110.0;
        if let Some(k) = act::dropdown(ui, "add", 0xD5_04, ui.at(left, 0.0, left.w - 2.0 * bw - 20.0, ay, 30.0), &anames, self.add_pick.min(anames.len().saturating_sub(1))) {
            self.add_pick = k;
        }
        if act::button(ui, "add", ui.at(left, left.w - 2.0 * bw - 10.0, bw, ay, 30.0), &tr("Add block"), ButtonKind::Ghost) {
            if let Some(a) = avail.get(self.add_pick) {
                let id = a.0.clone();
                self.act(ctx, "add", &obj! { "id" => id });
            }
        }
        if act::button_enabled(ui, "remove", ui.at(left, left.w - bw, bw, ay, 30.0), &tr("Remove"), ButtonKind::Ghost, !self.design.blocks.is_empty()) {
            let i = self.sel as i64;
            self.act(ctx, "remove", &obj! { "block" => i });
        }
        // Selected block's settings.
        let insp = Rect::new(left.x, ay + 38.0, left.w, (left.bottom() - ay - 38.0).max(90.0));
        if let Some(b) = self.design.blocks.get(self.sel).cloned() {
            if let Some(def) = self.reg.block(&b.id).cloned() {
                let p = ui.panel(insp, &def.title);
                let mut keys: Vec<(String, f64)> = def.params.iter().map(|(k, d)| (k.clone(), b.get(k).unwrap_or(*d))).collect();
                keys.insert(0, ("repeat".into(), b.repeat as f64));
                let cols = 3usize;
                let cw = p.w / cols as f32;
                let mut changed: Vec<(String, f64)> = Vec::new();
                for (i, (k, val)) in keys.iter().enumerate() {
                    let (cx, cy) = ((i % cols) as f32 * cw, p.y + (i / cols) as f32 * 30.0);
                    if cy + 26.0 > p.bottom() - 34.0 {
                        break;
                    }
                    ui.label(ui.at(p, cx, cw * 0.45, cy + 5.0, 16.0), k, 11.0, Font::Regular, t.muted);
                    let bk = format!("{}:{k}", self.sel);
                    let mut s = self.bufs.get(&bk).cloned().unwrap_or_else(|| format!("{val}"));
                    if act::text_field(ui, "edit", 0xD6_00 + i as u64, ui.at(p, cx + cw * 0.45, cw * 0.55 - 8.0, cy, 26.0), &mut s, "") {
                        if let Ok(x) = s.trim().parse::<f64>() {
                            changed.push((k.clone(), x));
                        }
                    }
                    self.bufs.insert(bk, s);
                }
                if !changed.is_empty() {
                    self.push_undo();
                }
                for (k, x) in changed {
                    if let Some(bb) = self.design.blocks.get_mut(self.sel) {
                        if k == "repeat" {
                            bb.repeat = (x.max(1.0)) as usize;
                        } else {
                            bb.set(&k, x);
                        }
                    }
                    self.report = dz::evaluate(&self.design, &self.reg);
                }
                let about = if def.paper.is_empty() { def.about.clone() } else { format!("{} ({})", def.about, def.paper) };
                ui.paragraph(Rect::new(p.x, p.bottom() - 34.0, p.w, 34.0), &about, 10.5, Font::Regular, t.ink2);
            }
        }
        self.draw_numbers(ui, ctx, right);
    }

    fn draw_numbers(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = design_tab_color(0, t.dark);
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        let warn_col = if t.dark { Color::hex(0xfbbf24) } else { Color::hex(0xb45309) };
        let costs = estimate::costs(&self.design, &self.report, &self.recipe);
        let sc = estimate::scaling(&self.design, &self.report, &self.recipe);
        let g = |k: &str| costs.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let trains_local = dz::engine_spec(&self.design, &self.reg, &self.report).is_ok();
        let chinchilla = if sc.get("applies").and_then(Json::as_bool) == Some(true) {
            Some(format!("{:.2}", sc.get("expected_loss").and_then(Json::as_f64).unwrap_or(0.0)))
        } else {
            None
        };
        let devs: Vec<(String, f64, bool)> = costs
            .get("per_device")
            .and_then(Json::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|d| {
                        (
                            d.get("name").and_then(Json::as_str).unwrap_or("").to_string(),
                            d.get("seconds").and_then(Json::as_f64).unwrap_or(0.0),
                            d.get("fits_training").and_then(Json::as_bool) == Some(true),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let warns = estimate::warnings(&self.design, &self.report, &self.recipe);
        let mut do_recommend = false;
        let mut do_train = false;

        ui.scroll(id("design-telemetry-scroll"), r, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 8.0).max(180.0);

            // 1) 2x2 Visual KPI Hero Grid (with semantic icons + sub-metrics).
            let kw = (aw - 10.0) / 2.0;
            let kh = 68.0;
            let out_shape = format!("{:?}", self.report.output.iter().map(|v| *v as i64).collect::<Vec<_>>());
            let kpis = [
                (
                    tr("Parameters"),
                    human(self.report.params),
                    trf("Active / tok: {}", &[&human(self.report.active_params)]),
                    accent,
                    0u8,
                ),
                (
                    tr("Memory to train"),
                    bytes(g("train_memory_bytes")),
                    trf("Run (bf16): {}", &[&bytes(g("inference_memory_bytes_bf16"))]),
                    if t.dark { Color::hex(0x38bdf8) } else { Color::hex(0x0284c7) },
                    1u8,
                ),
                (
                    tr("Forward FLOPs"),
                    human(self.report.flops),
                    trf("Output: {}", &[&out_shape]),
                    if t.dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) },
                    2u8,
                ),
                (
                    tr("Execution"),
                    if trains_local { tr("Trains locally") } else { tr("Export PyTorch") },
                    chinchilla.as_deref().map(|l| trf("Chinchilla loss ~{}", &[&l])).unwrap_or_else(|| tr("Ready to export")),
                    if trains_local { ok_col } else { warn_col },
                    3u8,
                ),
            ];
            for (i, (label, val, sub, col, ik)) in kpis.iter().enumerate() {
                let row_r = Rect::new(a.x, y + (i / 2) as f32 * (kh + 10.0), aw, kh);
                let tile = ui.at(row_r, (i % 2) as f32 * (kw + 10.0), kw, row_r.y, kh);
                ui.card(tile);
                let ic = ui.at(tile, 12.0, 26.0, tile.y + 12.0, 26.0);
                ui.canvas.fill_round_rect(ic, 7.0, col.with_alpha(if t.dark { 0.22 } else { 0.11 }));
                draw_kpi_icon(ui.canvas, ic.inset(5.0), *ik, *col);
                ui.label(ui.at(tile, 46.0, (tile.w - 56.0).max(40.0), tile.y + 9.0, 14.0), label, 10.5, Font::Medium, t.muted);
                ui.label(ui.at(tile, 46.0, (tile.w - 56.0).max(40.0), tile.y + 24.0, 20.0), val, 15.5, Font::Bold, if i == 3 { *col } else { t.ink });
                ui.label(ui.at(tile, 12.0, (tile.w - 24.0).max(40.0), tile.y + 47.0, 14.0), sub, 10.0, Font::Mono, t.muted);
            }
            y += 2.0 * kh + 22.0;

            // 2) Hardware Fit & Training Time Visual Bar Chart Card.
            let dev_h = 46.0 + devs.len() as f32 * 26.0 + 10.0;
            let dp = ui.panel(Rect::new(a.x, y, aw, dev_h), &tr("Hardware Fit & Training Time"));
            let max_log = devs.iter().map(|(_, s, _)| (*s + 1.0).ln()).fold(1.0f64, f64::max);
            for (i, (name, sec, fits)) in devs.iter().enumerate() {
                let ry = dp.y + i as f32 * 26.0;
                let row = Rect::new(dp.x, ry, dp.w, 22.0);
                let hw_col = if *fits { ok_col } else { warn_col };
                let ic = ui.at(row, 0.0, 16.0, ry + 3.0, 16.0);
                draw_device_icon(ui.canvas, ic, name, if *fits { t.ink2 } else { warn_col });

                let name_w = (dp.w * 0.44).clamp(110.0, 208.0);
                ui.label(ui.at(row, 22.0, name_w - 22.0, ry + 2.0, 18.0), name, 11.0, Font::Regular, t.ink2);

                let status_w = 56.0;
                let time_w = 50.0;
                let bar_x = name_w + 6.0;
                let bar_w = (dp.w - bar_x - time_w - status_w - 14.0).max(28.0);
                let frac = ((*sec + 1.0).ln() / max_log).clamp(0.06, 1.0) as f32;
                let br = ui.at(row, bar_x, bar_w, ry + 7.0, 8.0);
                ui.canvas.fill_round_rect(br, 4.0, t.track);
                ui.canvas.fill_round_rect(ui.at(br, 0.0, (br.w * frac).max(4.0), br.y, br.h), 4.0, hw_col.with_alpha(0.75));

                ui.label_right(ui.at(row, dp.w - status_w - time_w - 6.0, time_w, ry + 2.0, 18.0), &secs(*sec), 11.0, Font::Mono, t.ink);
                let badge = ui.at(row, dp.w - status_w, status_w, ry + 2.0, 18.0);
                ui.canvas.fill_round_rect(badge, 5.0, hw_col.with_alpha(if t.dark { 0.20 } else { 0.11 }));
                let fit_lbl = if *fits { tr("✓ Fits") } else { tr("✕ OOM") };
                ui.label_center(badge, &fit_lbl, 9.5, Font::Bold, hw_col);
            }
            y += dev_h + 12.0;

            // 3) Architecture Health & Checks Card.
            if warns.is_empty() {
                let hc = Rect::new(a.x, y, aw, 54.0);
                ui.canvas.fill_round_rect(hc, 10.0, ok_col.with_alpha(if t.dark { 0.14 } else { 0.08 }));
                ui.canvas.stroke_round_rect(hc, 10.0, 1.0, ok_col.with_alpha(if t.dark { 0.40 } else { 0.32 }));
                let ic = ui.at(hc, 14.0, 26.0, hc.y + 14.0, 26.0);
                ui.canvas.fill_circle(ic.x + 13.0, ic.y + 13.0, 12.5, ok_col.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                ui.canvas.polyline(&[(ic.x + 8.0, ic.y + 13.2), (ic.x + 11.5, ic.y + 16.8), (ic.x + 18.2, ic.y + 9.4)], 1.7, ok_col);
                ui.label(ui.at(hc, 48.0, (hc.w - 60.0).max(40.0), hc.y + 9.0, 17.0), &tr("All architecture checks passed"), 12.0, Font::Bold, ok_col);
                ui.label(ui.at(hc, 48.0, (hc.w - 60.0).max(40.0), hc.y + 28.0, 16.0), &tr("Tensor shapes, residual dims, and memory estimates are valid."), 10.5, Font::Regular, t.ink2);
                y += hc.h + 12.0;
            } else {
                let has_err = warns.iter().any(|w| w.1 == "error");
                let wc = if has_err { t.critical } else { warn_col };
                let text = warns.iter().map(|w| format!("• {}", w.2)).collect::<Vec<_>>().join("\n");
                let wh = ui.paragraph_height(aw - 28.0, &text, 11.5, Font::Regular) + 46.0;
                let wp = ui.panel(Rect::new(a.x, y, aw, wh), &tr("Checks"));
                ui.paragraph(wp, &text, 11.5, Font::Regular, wc);
                y += wh + 12.0;
            }

            // 4) Quick Action Footer (Recommend + Train here).
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let rec_l = tr("✦ Auto-Recommend");
            let tr_l = format!("{} {arrow}", tr("Train this design"));
            let rw = ui.button_width(&rec_l).clamp(132.0, 185.0);
            let tw = ui.button_width(&tr_l).clamp(140.0, 200.0);
            if act::button(ui, "recommend", ui.at(Rect::new(a.x, y, aw, 32.0), 0.0, rw, y, 32.0), &rec_l, ButtonKind::Normal) {
                do_recommend = true;
            }
            if rw + 10.0 + tw <= aw
                && act::button(ui, "train", ui.at(Rect::new(a.x, y, aw, 32.0), rw + 10.0, tw, y, 32.0), &tr_l, ButtonKind::Primary)
            {
                do_train = true;
            }
            y + 42.0 - a.y
        });
        if do_recommend {
            self.act(ctx, "recommend", &Json::object());
        }
        if do_train {
            match self.train_here(ctx) {
                Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
            }
        }
    }

    fn draw_guide(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let accent = design_tab_color(1, t.dark);
        let ok_col = if t.dark { Color::hex(0x34d399) } else { Color::hex(0x059669) };
        let lw = (r.w * 0.45).clamp(260.0, 460.0).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(200.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(200.0), r.y, r.h);

        // Left: Interactive 7-step visual roadmap cards (bold title + full wrapped description, zero truncation).
        let lp = ui.panel(left, &tr("7-Step Model Design Roadmap"));
        let mut next_click = false;
        ui.scroll(id("design-guide-steps"), lp, |ui, a| {
            let mut y = a.y;
            let sw = (a.w - 8.0).max(120.0);
            let text_w = (sw - 54.0).max(40.0);
            for (i, (_, raw)) in estimate::GUIDE.iter().enumerate() {
                let full = tr(raw);
                let (head, desc) = full
                    .split_once(": ")
                    .or_else(|| full.split_once(':'))
                    .or_else(|| full.split_once('：'))
                    .map(|(h, d)| (h.trim(), d.trim()))
                    .unwrap_or((full.as_str(), ""));
                let desc_h = if desc.is_empty() { 0.0 } else { ui.paragraph_height(text_w, desc, 10.5, Font::Regular).max(14.0) };
                let row_h = if desc.is_empty() { 42.0 } else { (34.0 + desc_h).max(56.0) };
                let row = Rect::new(a.x, y, sw, row_h);
                let on = i == self.guide;
                let done = i < self.guide;
                let hov = ui.hover(row);
                ui.canvas.fill_round_rect(
                    row,
                    9.0,
                    if on { accent.with_alpha(if t.dark { 0.20 } else { 0.10 }) } else if hov { t.wash } else { t.surface },
                );
                ui.canvas.stroke_round_rect(
                    row,
                    9.0,
                    if on { 1.3 } else { 1.0 },
                    if on { accent.with_alpha(0.75) } else if done { ok_col.with_alpha(0.35) } else { t.border.with_alpha(0.65) },
                );
                let bdg = ui.at(row, 11.0, 24.0, row.y + 11.0, 24.0);
                if done {
                    ui.canvas.fill_circle(bdg.x + 12.0, bdg.y + 12.0, 11.5, ok_col.with_alpha(if t.dark { 0.24 } else { 0.14 }));
                    ui.canvas.polyline(&[(bdg.x + 7.5, bdg.y + 12.2), (bdg.x + 10.5, bdg.y + 15.2), (bdg.x + 16.5, bdg.y + 8.8)], 1.6, ok_col);
                } else {
                    ui.canvas.fill_circle(bdg.x + 12.0, bdg.y + 12.0, 11.5, if on { accent } else { t.wash });
                    ui.label_center(bdg, &(i + 1).to_string(), 11.0, Font::Bold, if on { Color::WHITE } else { t.muted });
                }
                ui.label(ui.at(row, 44.0, text_w, row.y + 8.0, 17.0), head, 12.0, Font::Bold, if on { accent } else { t.ink });
                if !desc.is_empty() {
                    ui.paragraph(ui.at(row, 44.0, text_w, row.y + 26.0, desc_h + 2.0), desc, 10.5, Font::Regular, if on { t.ink2 } else { t.muted });
                }
                if hov {
                    ui.set_cursor(Cursor::Hand);
                }
                if ui.clicked(row) {
                    self.guide = i;
                }
                y += row_h + 7.0;
            }
            y += 6.0;
            let arrow = if ui.state.rtl { "←" } else { "→" };
            let next_lbl = format!("{} {arrow}", tr("Next step"));
            let nbw = ui.button_width(&next_lbl).clamp(124.0, 170.0);
            if act::button_enabled(ui, "guide", ui.at(a, 0.0, nbw, y, 32.0), &next_lbl, ButtonKind::Primary, self.guide + 1 < estimate::GUIDE.len()) {
                next_click = true;
            }
            y + 42.0 - a.y
        });
        if next_click {
            self.guide += 1;
            self.tab = match estimate::GUIDE[self.guide].0 {
                "data" => 2,
                "recipe" => 3,
                "check" => 4,
                "template" | "architecture" => 0,
                _ => 1,
            };
        }

        // Right: Inline Goal Recommender (works directly in Simple & Advanced!) + Rationale cards.
        let rp = ui.panel(right, &tr("Goal-Based Architecture Recommender"));
        let mut do_rec = false;
        ui.scroll(id("design-guide-rec"), rp, |ui, a| {
            let mut y = a.y;
            let aw = (a.w - 6.0).max(160.0);
            ui.paragraph(Rect::new(a.x, y, aw, 36.0), &tr("Tell ModelDive your target device, time budget, and dataset size — it picks an architecture and recipe automatically."), 12.0, Font::Regular, t.ink2);
            y += 42.0;

            let devs_opts: Vec<String> = CHOICES[6].2.iter().map(|s| s.to_string()).collect();
            let cur_dev = self.recipe.get("device").and_then(Json::as_str).and_then(|v| CHOICES[6].2.iter().position(|o| *o == v)).unwrap_or(0);
            let cols3 = (aw - 20.0) / 3.0;
            // Device dropdown
            ui.label(ui.at(Rect::new(a.x, y, aw, 16.0), 0.0, cols3, y, 16.0), &tr("Target device"), 11.0, Font::Medium, t.muted);
            if let Some(n) = act::dropdown(ui, "recipe", 0xD7_01, ui.at(Rect::new(a.x, y + 20.0, aw, 30.0), 0.0, cols3, y + 20.0, 30.0), &devs_opts, cur_dev) {
                self.recipe.insert("device", CHOICES[6].2[n]);
            }
            // Hours available
            ui.label(ui.at(Rect::new(a.x, y, aw, 16.0), cols3 + 10.0, cols3, y, 16.0), &tr("Hours available"), 11.0, Font::Medium, t.muted);
            let mut hrs = self.bufs.get("guide:hours").cloned().unwrap_or_else(|| self.recipe.get("hours").map(|v| v.to_compact()).unwrap_or_else(|| "1".into()));
            if act::text_field(ui, "recipe", 0xD7_02, ui.at(Rect::new(a.x, y + 20.0, aw, 30.0), cols3 + 10.0, cols3, y + 20.0, 30.0), &mut hrs, "1") {
                if let Ok(x) = hrs.trim().parse::<f64>() {
                    self.recipe.insert("hours", dz::num(x));
                }
            }
            self.bufs.insert("guide:hours".into(), hrs);
            // Dataset tokens
            ui.label(ui.at(Rect::new(a.x, y, aw, 16.0), 2.0 * (cols3 + 10.0), cols3, y, 16.0), &tr("Dataset tokens"), 11.0, Font::Medium, t.muted);
            let mut toks = self.bufs.get("guide:tokens").cloned().unwrap_or_else(|| self.recipe.get("dataset_tokens").map(|v| v.to_compact()).unwrap_or_else(|| "1000000".into()));
            if act::text_field(ui, "recipe", 0xD7_03, ui.at(Rect::new(a.x, y + 20.0, aw, 30.0), 2.0 * (cols3 + 10.0), cols3, y + 20.0, 30.0), &mut toks, "1000000") {
                if let Ok(x) = toks.trim().parse::<f64>() {
                    self.recipe.insert("dataset_tokens", dz::num(x));
                }
            }
            self.bufs.insert("guide:tokens".into(), toks);
            y += 62.0;

            let rec_l = tr("✦ Recommend Best Design");
            let rbw = ui.button_width(&rec_l).clamp(160.0, 240.0);
            if act::button(ui, "recommend", ui.at(a, 0.0, rbw, y, 34.0), &rec_l, ButtonKind::Primary) {
                do_rec = true;
            }
            y += 48.0;

            ui.label(ui.at(a, 0.0, aw, y, 18.0), &tr("Why this design"), 12.5, Font::Bold, t.ink);
            y += 24.0;
            if self.why.is_empty() {
                let empty_c = Rect::new(a.x, y, aw, 64.0);
                ui.canvas.fill_round_rect(empty_c, 9.0, t.wash.with_alpha(if t.dark { 0.65 } else { 0.80 }));
                ui.paragraph(empty_c.inset(14.0), &tr("Click Recommend Best Design above to auto-size layers, width, heads, and learning rate for your hardware budget."), 11.5, Font::Regular, t.muted);
                y += 74.0;
            } else {
                for reason in &self.why {
                    let rh = ui.paragraph_height(aw - 48.0, reason, 12.0, Font::Regular).max(20.0) + 20.0;
                    let rc = Rect::new(a.x, y, aw, rh);
                    ui.card(rc);
                    let dot = ui.at(rc, 12.0, 18.0, rc.y + 11.0, 18.0);
                    ui.canvas.fill_circle(dot.x + 9.0, dot.y + 9.0, 8.5, accent.with_alpha(if t.dark { 0.24 } else { 0.13 }));
                    ui.canvas.polyline(&[(dot.x + 5.8, dot.y + 9.2), (dot.x + 8.0, dot.y + 11.5), (dot.x + 12.4, dot.y + 6.8)], 1.4, accent);
                    ui.paragraph(ui.at(rc, 38.0, aw - 48.0, rc.y + 10.0, rh - 16.0), reason, 12.0, Font::Regular, t.ink2);
                    y += rh + 8.0;
                }
            }
            y + 10.0 - a.y
        });
        if do_rec {
            self.act(ctx, "recommend", &Json::object());
        }
    }

    fn draw_data(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let accent = design_tab_color(2, t.dark);
        let mut y = r.y;

        // 1) Dataset path bar + native Browse… picker button.
        let ds_lbl = tr("Dataset");
        let lbl_w = (ui.text_width(&ds_lbl, 12.0, Font::Bold) + 14.0).clamp(64.0, 120.0);
        let browse_lbl = tr("Browse…");
        let brw = ui.button_width(&browse_lbl).clamp(74.0, 110.0);
        let fw = (r.w - lbl_w - brw - 12.0).max(100.0);
        ui.label(ui.at(r, 0.0, lbl_w, y + 6.0, 20.0), &ds_lbl, 12.0, Font::Bold, t.ink);
        let mut d = self.dataset.clone();
        act::text_field(ui, "dataset", 0xD5_20, ui.at(r, lbl_w, fw, y, 30.0), &mut d, "data.jsonl / train.parquet");
        self.dataset = d;
        if ui.button(ui.at(r, lbl_w + fw + 8.0, brw, y, 30.0), &browse_lbl, ButtonKind::Normal) {
            self.picking_data = true;
            modeldive_ui::request_open(false);
        }
        y += 40.0;
        if self.dataset.trim().is_empty() {
            let mut x = 0.0;
            let l = tr("Practice data");
            let lw = ui.text_width(&l, 12.0, Font::Regular) + 12.0;
            ui.label(ui.at(r, x, lw, y + 4.0, 18.0), &l, 12.0, Font::Regular, t.muted);
            x += lw;
            for p in ["text", "chat"].iter().flat_map(|u| crate::practice_data::for_use(u)) {
                let name = tr(p.title);
                let w = ui.button_width(&name);
                if ui.button(ui.at(r, x, w, y, 26.0), &name, ButtonKind::Normal) {
                    if let Ok(f) = crate::practice_data::path(p.name) {
                        self.dataset = f.to_string_lossy().into_owned();
                    }
                }
                x += w + 8.0;
            }
            y += 36.0;
        }

        // 2) 3 Visual Data Action Cards (Quality Audit, Clean & Deduplicate, Train BPE Tokeniser).
        let busy = self.data_job.is_some();
        let has_data = !self.dataset.trim().is_empty();
        let gap = 12.0;
        let cw = (r.w - 2.0 * gap) / 3.0;
        let ch = 124.0;
        let mut trigger: Option<&str> = None;
        let actions_meta = [
            ("data_report", tr("Quality Audit"), tr("Inspect document lengths, exact/near duplicates, scripts & token count."), tr("Run Audit")),
            ("clean", tr("Clean & Deduplicate"), tr("Filter noisy rows, remove duplicates & write train.jsonl / val.jsonl."), tr("Clean Dataset")),
            ("tokenizer", tr("Train BPE Tokeniser"), tr("Train a custom byte-level BPE tokenizer.json tuned to your corpus."), tr("Train Tokeniser")),
        ];
        for (i, (act_name, title, desc, btn_lbl)) in actions_meta.iter().enumerate() {
            let card = ui.at(Rect::new(r.x, y, r.w, ch), i as f32 * (cw + gap), cw, y, ch);
            ui.card(card);
            let ic = ui.at(card, 12.0, 26.0, card.y + 12.0, 26.0);
            ui.canvas.fill_round_rect(ic, 7.0, accent.with_alpha(if t.dark { 0.22 } else { 0.11 }));
            draw_data_action_icon(ui.canvas, ic.inset(5.0), i, accent);
            ui.label(ui.at(card, 46.0, (card.w - 58.0).max(40.0), card.y + 14.0, 18.0), title, 12.5, Font::Bold, t.ink);
            ui.paragraph(ui.at(card, 12.0, (card.w - 24.0).max(40.0), card.y + 44.0, 38.0), desc, 10.5, Font::Regular, t.muted);

            let by = card.bottom() - 36.0;
            if i == 2 {
                // Inline Vocab field beside Train Tokeniser button.
                let vw = 68.0;
                let bw = (card.w - vw - 34.0).max(76.0);
                let mut v = self.tok_vocab.clone();
                act::text_field(ui, "tokenizer", 0xD5_21, ui.at(card, 12.0, vw, by, 26.0), &mut v, "1024");
                self.tok_vocab = v;
                if act::button_enabled(ui, act_name, ui.at(card, 12.0 + vw + 8.0, bw, by, 26.0), btn_lbl, ButtonKind::Primary, !busy && has_data) {
                    trigger = Some(act_name);
                }
            } else {
                let bw = ui.button_width(btn_lbl).clamp(96.0, card.w - 24.0);
                if act::button_enabled(ui, act_name, ui.at(card, 12.0, bw, by, 26.0), btn_lbl, if i == 0 { ButtonKind::Primary } else { ButtonKind::Normal }, !busy && has_data) {
                    trigger = Some(act_name);
                }
            }
        }
        if let Some(name) = trigger {
            let what = match name {
                "data_report" => "report",
                "clean" => "clean",
                _ => "tokenizer",
            };
            if let Err(e) = self.start_data(what, &Json::object()) {
                self.message = e;
            }
        }
        y += ch + 14.0;

        // 3) Results & Family Data Profile Card.
        let p = ui.panel(Rect::new(r.x, y, r.w, (r.bottom() - y).max(110.0)), &tr("Dataset Profile & Results"));
        if let Some(j) = &self.data_job {
            let (f, m) = j.progress.get();
            super::working(ui, Rect::new(p.x, p.y, p.w, 80.0), &m, f);
            return;
        }
        let profile = dz::family_profile(&self.design.family);
        let mut rows = vec![(tr("Expected format for this family"), profile.get("data").and_then(Json::as_str).unwrap_or("").to_string())];
        let failed = self.data_result.as_ref().and_then(|r| r.get("error")).and_then(Json::as_str).map(String::from);
        if let Some(why) = failed {
            ui.paragraph(p, &why, 13.0, Font::Medium, t.critical);
            return;
        }
        if let Some(res) = &self.data_result {
            let word = |k: &str| match k {
                "vocab_size" => tr("Tokens in the vocabulary"),
                "merges" => tr("Pairs joined"),
                "tokens" => tr("Tokens in the text"),
                "bytes_per_token" => tr("Letters in a token, on average"),
                "tokens_per_word" => tr("Tokens in a word, on average"),
                "learned_tokens_used" => tr("Learned tokens that were used (share)"),
                "top_tokens" => tr("Most frequent tokens"),
                "documents" => tr("Documents"),
                "bytes" => tr("Size in bytes"),
                "estimated_tokens_bpe" => tr("Tokens, estimated"),
                "chars_median" => tr("Letters in a typical document"),
                "chars_p95" => tr("Letters in a long document (95 of 100 are shorter)"),
                "chars_max" => tr("Letters in the longest document"),
                "exact_duplicates" => tr("Exact copies"),
                "near_duplicates" => tr("Near copies"),
                "filtered" => tr("Left out by the filters"),
                "formats" => tr("Formats found"),
                "scripts" => tr("Writing systems (share)"),
                "kept_after_cleaning" => tr("Kept after cleaning"),
                "quality" => tr("Quality (1 is best)"),
                "val_documents" => tr("Kept aside for validation"),
                other => other.replace('_', " "),
            };
            let flat = |j: &Json, pre: &str, rows: &mut Vec<(String, String)>| {
                for (k, v) in j.as_object().unwrap_or(&[]) {
                    let s = match v {
                        Json::Float(f) => format!("{f:.3}"),
                        Json::Str(s) => s.clone(),
                        other => other.to_compact().chars().take(90).collect(),
                    };
                    rows.push((format!("{pre}{}", word(k)), s));
                }
            };
            for key in ["report", "result", "analysis"] {
                if let Some(x) = res.get(key) {
                    flat(x, "", &mut rows);
                }
            }
            if let Some(f) = res.get("file").and_then(Json::as_str) {
                rows.push((tr("Saved file"), f.to_string()));
                rows.push((tr("Next"), tr("\"Train here\" gives this tokeniser to Train together with a language design.")));
            }
        } else if !has_data {
            rows.push((tr("Status"), tr("Click Browse… above to select a JSONL, Parquet, CSV, or text dataset.")));
        }
        pairs(ui, p, &rows);
    }

    fn draw_recipe(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let cols = 3usize;
        let cw = r.w / cols as f32;
        let mut y = r.y;
        for (i, (k, label, opts)) in CHOICES.iter().enumerate() {
            let (cx, cy) = ((i % cols) as f32 * cw, y + (i / cols) as f32 * 36.0);
            ui.label(ui.at(r, cx, cw * 0.4, cy + 6.0, 18.0), &tr(label), 11.5, Font::Regular, t.muted);
            let names: Vec<String> = opts.iter().map(|o| choice_name(o)).collect();
            let cur = self.recipe.get(k).and_then(Json::as_str).and_then(|v| opts.iter().position(|o| *o == v)).unwrap_or(0);
            if let Some(n) = act::dropdown(ui, "recipe", 0xD5_40 + i as u64, ui.at(r, cx + cw * 0.4, cw * 0.6 - 10.0, cy, 28.0), &names, cur) {
                self.recipe.insert(*k, opts[n]);
            }
        }
        y += (CHOICES.len().div_ceil(cols)) as f32 * 36.0 + 6.0;
        for (i, (k, label)) in FIELDS.iter().enumerate() {
            let (cx, cy) = ((i % cols) as f32 * cw, y + (i / cols) as f32 * 34.0);
            ui.label(ui.at(r, cx, cw * 0.45, cy + 6.0, 18.0), &tr(label), 11.5, Font::Regular, t.muted);
            let bk = format!("recipe:{k}");
            let mut s = self.bufs.get(&bk).cloned().unwrap_or_else(|| self.recipe.get(k).map(|v| v.to_compact()).unwrap_or_default());
            if act::text_field(ui, "recipe", 0xD5_60 + i as u64, ui.at(r, cx + cw * 0.45, cw * 0.55 - 10.0, cy, 26.0), &mut s, "") {
                if let Ok(x) = s.trim().parse::<f64>() {
                    self.recipe.insert(*k, dz::num(x));
                }
            }
            self.bufs.insert(bk, s);
        }
        y += FIELDS.len().div_ceil(cols) as f32 * 34.0 + 6.0;
        let mut x = 0.0;
        for (k, label) in [("checkpointing", tr("Activation checkpointing")), ("optimizer_8bit", tr("8-bit optimiser")), ("ema", tr("EMA of weights"))] {
            let mut on = self.recipe.get(k).and_then(Json::as_bool).unwrap_or(false);
            let w = ui.button_width(&label) + 40.0;
            if act::checkbox(ui, "recipe", ui.at(r, x, w, y, 24.0), &label, &mut on) {
                self.recipe.insert(k, on);
            }
            x += w + 16.0;
        }
        let objs = dz::family_profile(&self.design.family);
        let list = |k: &str| objs.get(k).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).map(choice_name).collect::<Vec<_>>().join(", ")).unwrap_or_default();
        let text = format!("{}: {}\n{}: {}", tr("It can learn to"), list("objectives"), tr("Watch while it trains"), list("metrics"));
        let p = ui.panel(Rect::new(r.x, y + 34.0, r.w, r.bottom() - y - 34.0), &tr("Checks"));
        let warns = estimate::warnings(&self.design, &self.report, &self.recipe);
        let w = if warns.is_empty() { tr("No problems found.") } else { warns.iter().map(|w| format!("• {}", w.2)).collect::<Vec<_>>().join("\n") };
        let h = ui.paragraph(p, &w, 12.5, Font::Medium, if warns.is_empty() { t.good } else { t.warning });
        ui.paragraph(p.pad(0.0, h + 8.0, 0.0, 0.0), &text, 12.0, Font::Regular, t.ink2);
    }

    fn draw_probes(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        if let Some(k) = super::segmented(ui, ui.at(r, 0.0, (r.w - 130.0).min(560.0), r.y, 30.0), &PROBES, self.probe_kind) {
            self.probe_kind = k;
        }
        let running = self.running();
        let label = if running { tr("Cancel") } else { tr("Run") };
        if act::button(ui, if running { "cancel" } else { "probe" }, ui.at(r, r.w - 120.0, 120.0, r.y, 30.0), &label, if running { ButtonKind::Ghost } else { ButtonKind::Primary }) {
            if running {
                if let Some(p) = &self.probe {
                    p.progress.cancel();
                }
            } else {
                let k = probe::KINDS[self.probe_kind];
                if let Err(e) = self.start_probe(k, &Json::object()) {
                    self.message = e;
                }
            }
        }
        let status = if let Some(s) = &self.probe {
            let (f, m) = s.progress.get();
            format!("{:.0}% · {m}", f * 100.0)
        } else if let Some(i) = self.replaying {
            trf("Replaying record {}", &[&i])
        } else {
            // "probes" alone is only the name of the open tab.
            if self.message == "probes" { String::new() } else { self.message.clone() }
        };
        if status.is_empty() && self.curves.iter().all(|c| c.is_empty()) {
            let what = [
                tr("Several small versions of the design train for a moment. From how their loss falls with size, the page forecasts what the full model would reach."),
                tr("The learning rate rises from tiny to huge during one short run. The rate where the loss falls fastest is the one to use; past it the loss explodes."),
                tr("The model sees the same few examples again and again. If it cannot learn even those by heart, something in the design is wired wrong."),
                tr("Several learning rates and sizes are tried, a short run each, and ranked by the loss they reach."),
            ];
            if super::empty_button(ui, r.pad(0.0, 48.0, 0.0, 0.0), &tr(PROBES[self.probe_kind.min(PROBES.len() - 1)]), &what[self.probe_kind.min(3)], &tr("Run it on this design")) {
                if let Err(e) = self.start_probe(probe::KINDS[self.probe_kind], &Json::object()) {
                    self.message = e;
                }
            }
            return;
        }
        ui.label(ui.at(r, 0.0, r.w, r.y + 36.0, 18.0), &status, 11.5, Font::Regular, t.ink2);
        let cw = r.w * 0.62;
        let chart = ui.panel(ui.at(r, 0.0, cw - 8.0, r.y + 60.0, r.h - 60.0), &tr("Loss per run, live"));
        let series_v: Vec<Vec<f32>> = self.curves.iter().map(|c| c.iter().map(|x| x.1).collect()).collect();
        let names: Vec<String> = self.runs.iter().map(|r| r.label.clone()).collect();
        let series: Vec<Series> = series_v.iter().enumerate().map(|(i, v)| Series { name: names.get(i).map_or("", |s| s.as_str()), values: v, color: t.palette[i % 8] }).collect();
        if series.iter().any(|s| !s.values.is_empty()) {
            charts::line_chart(ui, chart, &series, &|i| format!("{i}"));
        } else {
            ui.paragraph(chart, &tr("Short real runs on your data: pilot runs fit a scaling curve and forecast the full model's loss, the learning-rate test finds a safe rate, overfitting one batch proves the wiring, search tries combinations. Every probe is kept in the results store."), 11.5, Font::Regular, t.muted);
        }
        let side = ui.panel(ui.at(r, cw, r.w - cw, r.y + 60.0, r.h - 60.0), &tr("Verdict"));
        let mut rows: Vec<(String, String)> = Vec::new();
        if let Some(s) = &self.summary {
            if let Some(f) = s.get("fit") {
                let g = |k: &str| f.get(k).and_then(Json::as_f64).unwrap_or(0.0);
                rows.push((tr("Forecast loss"), format!("{:.3} ({:.3}–{:.3})", g("predicted_loss"), g("low"), g("high"))));
                rows.push((tr("Exponent"), format!("{:.3}", g("b"))));
            }
            if let Some(b) = s.get("best") {
                rows.push((tr("Best"), b.get("label").and_then(Json::as_str).unwrap_or("").to_string()));
            }
            if let Some(p) = s.get("passed").and_then(Json::as_bool) {
                rows.push((tr("Overfit check"), if p { tr("Passed") } else { tr("Failed") }));
            }
            for run in s.get("runs").and_then(Json::as_array).unwrap_or(&[]) {
                rows.push((run.get("label").and_then(Json::as_str).unwrap_or("").to_string(), run.get("final_loss").and_then(Json::as_f64).map_or("—".into(), |l| format!("{l:.4}"))));
            }
        }
        for e in &self.run_errors {
            rows.push((tr("Error"), e.chars().take(120).collect()));
        }
        rows.push((tr("Recorded probes"), format!("{}", self.history.len())));
        let h = pairs(ui, side, &rows);
        // Replay buttons for the last few records.
        let n = self.history.len();
        let mut pick = None;
        for (k, i) in (n.saturating_sub(4)..n).rev().enumerate() {
            let y = side.y + h + 8.0 + k as f32 * 30.0;
            if y + 26.0 > side.bottom() {
                break;
            }
            let title: String = self.history[i].title.chars().take(34).collect();
            if act::button(ui, "replay", Rect::new(side.x, y, side.w, 26.0), &title, ButtonKind::Ghost) {
                pick = Some(i);
            }
        }
        if let Some(i) = pick {
            let _ = self.replay(i);
        }
    }

    fn draw_blocks(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let errs = self.reg.errors.clone();
        let blocks = &self.reg.blocks;
        let p = ui.panel(r, &trf("{} blocks to build with", &[&blocks.len()]));
        // One card per block, under its group: what it is, who introduced it, whether it trains here.
        let mut cats: Vec<&str> = Vec::new();
        for b in blocks {
            if !cats.contains(&b.cat.as_str()) {
                cats.push(&b.cat);
            }
        }
        ui.scroll(0xD5_80, p, |ui, area| {
            let mut y = area.y;
            for e in &errs {
                ui.label(Rect::new(area.x, y, area.w, 18.0), e, 11.0, Font::Regular, t.critical);
                y += 20.0;
            }
            let cols = if area.w >= 700.0 { 2 } else { 1 };
            let cw = (area.w - 10.0 * (cols - 1) as f32) / cols as f32;
            for cat in &cats {
                let of: Vec<_> = blocks.iter().filter(|b| b.cat == *cat).collect();
                ui.label(Rect::new(area.x, y, area.w, 20.0), &format!("{} · {}", tr_dyn(cat), of.len()), 12.5, Font::Bold, t.ink);
                y += 26.0;
                for row in of.chunks(cols) {
                    // A row is as tall as its longest description.
                    let about = row.iter().map(|b| ui.paragraph_height(cw - 24.0, &tr_dyn(&b.about), 10.5, Font::Regular)).fold(16.0f32, f32::max);
                    let h = about + 46.0;
                    for (i, b) in row.iter().enumerate() {
                        let c = ui.at(area, i as f32 * (cw + 10.0), cw, y, h);
                        if c.bottom() < p.y || c.y > p.bottom() {
                            continue;
                        }
                        ui.canvas.fill_round_rect(c, 8.0, t.inset);
                        let inner = c.pad(12.0, 7.0, 12.0, 6.0);
                        let here = if b.engine.is_some() { tr("trains here") } else { String::new() };
                        let hw = if here.is_empty() { 0.0 } else { ui.text_width(&here, 10.5, Font::Medium) + 6.0 };
                        ui.label(ui.at(inner, 0.0, inner.w - hw - 6.0, inner.y, 18.0), &tr_dyn(&b.title), 12.5, Font::Medium, t.ink);
                        if hw > 0.0 {
                            ui.label(ui.at(inner, inner.w - hw, hw, inner.y, 18.0), &here, 10.5, Font::Medium, t.good);
                        }
                        ui.paragraph(Rect::new(inner.x, inner.y + 19.0, inner.w, about), &tr_dyn(&b.about), 10.5, Font::Regular, t.ink2);
                        let src = if b.source == "built-in" { b.paper.clone() } else { format!("{} · {}", b.paper, b.source) };
                        ui.label(Rect::new(inner.x, inner.bottom() - 14.0, inner.w, 14.0), &src, 10.0, Font::Regular, t.muted);
                    }
                    y += h + 8.0;
                }
                y += 10.0;
            }
            y - area.y
        });
    }
}

/// The page's one accent: every tab uses it, so colour is left to say something in the results.
fn design_tab_color(_tab: usize, dark: bool) -> Color {
    if dark {
        Color::hex(0x4e8eff)
    } else {
        Color::hex(0x2563eb)
    }
}

/// Crisp pure-vector icon per Architecture Designer workspace tab.
fn draw_design_tab_icon(c: &mut Canvas, r: Rect, idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.75);
    let sw = 1.35;
    match idx {
        0 => {
            // Design: stacked neural architecture layers.
            c.polyline(&[(cx, cy - 5.2 * k), (cx + 5.6 * k, cy - 2.2 * k), (cx, cy + 0.8 * k), (cx - 5.6 * k, cy - 2.2 * k), (cx, cy - 5.2 * k)], sw, col);
            c.polyline(&[(cx - 5.4 * k, cy + 1.4 * k), (cx, cy + 4.4 * k), (cx + 5.4 * k, cy + 1.4 * k)], 1.25, col.with_alpha(0.75));
        }
        1 => {
            // Guide: compass / roadmap needle.
            c.stroke_circle(cx, cy, 5.2 * k, 1.25, col.with_alpha(0.8));
            c.polyline(&[(cx - 2.2 * k, cy + 2.2 * k), (cx + 2.6 * k, cy - 2.6 * k)], 1.5, col);
            c.fill_circle(cx + 2.2 * k, cy - 2.2 * k, 1.4 * k, col);
        }
        2 => {
            // Data: database cylinder / corpus rows.
            c.stroke_round_rect(Rect::new(cx - 4.8 * k, cy - 5.0 * k, 9.6 * k, 3.6 * k), 1.8, 1.2, col);
            c.stroke_round_rect(Rect::new(cx - 4.8 * k, cy - 0.6 * k, 9.6 * k, 5.4 * k), 1.6, 1.2, col.with_alpha(0.75));
            c.line(cx - 2.6 * k, cy + 2.1 * k, cx + 2.6 * k, cy + 2.1 * k, 1.1, col);
        }
        3 => {
            // Recipe: sliders.
            c.line(cx - 5.0 * k, cy - 3.2 * k, cx + 5.0 * k, cy - 3.2 * k, 1.15, col.with_alpha(0.75));
            c.line(cx - 5.0 * k, cy + 2.4 * k, cx + 5.0 * k, cy + 2.4 * k, 1.15, col.with_alpha(0.75));
            c.fill_circle(cx - 1.5 * k, cy - 3.2 * k, 1.8 * k, col);
            c.fill_circle(cx + 2.0 * k, cy + 2.4 * k, 1.8 * k, col);
        }
        4 => {
            // Probes: scaling curve.
            c.polyline(&[(cx - 5.0 * k, cy - 4.0 * k), (cx - 1.8 * k, cy + 0.8 * k), (cx + 1.6 * k, cy + 2.8 * k), (cx + 5.0 * k, cy + 3.8 * k)], sw, col);
            c.fill_circle(cx + 5.0 * k, cy + 3.8 * k, 1.6 * k, col);
        }
        _ => {
            // Blocks: 2x2 module cubes.
            let s = 4.0 * k;
            let g = 1.6 * k;
            let x0 = cx - s - g * 0.5;
            let y0 = cy - s - g * 0.5;
            c.fill_round_rect(Rect::new(x0, y0, s, s), 1.1, col);
            c.stroke_round_rect(Rect::new(x0 + s + g, y0, s, s), 1.1, 1.1, col);
            c.stroke_round_rect(Rect::new(x0, y0 + s + g, s, s), 1.1, 1.1, col);
            c.fill_round_rect(Rect::new(x0 + s + g, y0 + s + g, s, s), 1.1, col.with_alpha(0.7));
        }
    }
}

/// Icon-equipped horizontal mode bar for Architecture Designer (single line, RTL-safe, capability-bound).
fn draw_design_mode_bar(ui: &mut Ui, r: Rect, count: usize, active: usize) -> Option<usize> {
    let t = ui.theme.clone();
    let subs = [
        tr("Visual architecture studio & live costs"),
        tr("7-step guided wizard & auto-recommender"),
        tr("Dataset audit, cleaning & BPE tokeniser"),
        tr("Training hyperparameters & objectives"),
        tr("Real scaling pilot runs & LR sweeps"),
        tr("Browse all registry building blocks"),
    ];
    let items: Vec<(String, String, Color, f32)> = TABS[..count]
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let lbl = tr(name);
            let col = design_tab_color(i, t.dark);
            let w = (ui.text_width(&lbl, 12.0, Font::Bold) + 42.0).max(106.0);
            (lbl, subs[i].clone(), col, w)
        })
        .collect();
    let total_w: f32 = items.iter().map(|it| it.3).sum::<f32>() + (items.len().saturating_sub(1)) as f32 * 8.0;
    let mut picked = None;
    modeldive_ui::audit::bind("tab");
    crate::components::hstrip(ui, id("design-mode-tabs"), r, total_w, t.page, |ui, sr, sx| {
        let mut ox = 0.0f32;
        for (i, (lbl, sub, col, w)) in items.iter().enumerate() {
            let cr = ui.at(sr, ox - sx, *w, sr.y + 1.0, 34.0);
            let on = i == active;
            let hov = ui.hover(cr);
            ui.canvas.fill_round_rect(
                cr,
                9.0,
                if on { col.with_alpha(if t.dark { 0.22 } else { 0.12 }) } else if hov { t.surface.mix(*col, if t.dark { 0.10 } else { 0.05 }) } else { t.surface },
            );
            ui.canvas.stroke_round_rect(
                cr,
                9.0,
                if on { 1.35 } else { 1.0 },
                if on { col.with_alpha(0.78) } else if hov { col.with_alpha(0.42) } else { t.border.with_alpha(0.70) },
            );
            let ic = ui.at(cr, 10.0, 16.0, cr.y + 9.0, 16.0);
            draw_design_tab_icon(ui.canvas, ic, i, if on || hov { *col } else { t.muted });
            ui.label(
                ui.at(cr, 31.0, (cr.w - 38.0).max(24.0), cr.y + 8.0, 18.0),
                lbl,
                12.0,
                if on { Font::Bold } else { Font::Medium },
                if on { *col } else if hov { t.ink } else { t.ink2 },
            );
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

fn starter_kind_color(kind: u8, dark: bool) -> Color {
    match kind {
        0 => if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }, // Dense LLM
        1 => if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }, // Sparse MoE
        2 => if dark { Color::hex(0x22d3ee) } else { Color::hex(0x0891b2) }, // SSM Mamba
        _ => if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }, // Vision ViT
    }
}

fn draw_starter_icon(c: &mut Canvas, r: Rect, kind: u8, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 15.0).max(0.75);
    match kind {
        0 => {
            // Transformer stack bars.
            for (i, dy) in [-3.4f32, 0.0, 3.4].iter().enumerate() {
                c.fill_round_rect(Rect::new(cx - 5.0 * k, cy + dy * k - 1.0 * k, 10.0 * k, 2.0 * k), 0.9, col.with_alpha(0.65 + i as f32 * 0.17));
            }
        }
        1 => {
            // MoE branching router.
            c.fill_circle(cx - 4.4 * k, cy, 1.8 * k, col);
            c.line(cx - 2.8 * k, cy, cx + 3.4 * k, cy - 3.6 * k, 1.2, col);
            c.line(cx - 2.8 * k, cy, cx + 3.4 * k, cy + 3.6 * k, 1.2, col.with_alpha(0.6));
            c.fill_circle(cx + 4.0 * k, cy - 3.6 * k, 1.7 * k, col);
            c.fill_circle(cx + 4.0 * k, cy + 3.6 * k, 1.7 * k, col.with_alpha(0.6));
        }
        2 => {
            // SSM continuous state wave.
            let mut pts = [(0.0f32, 0.0f32); 7];
            for (i, pt) in pts.iter_mut().enumerate() {
                let u = i as f32 / 6.0;
                *pt = (cx - 5.2 * k + u * 10.4 * k, cy - (u * std::f32::consts::TAU).sin() * 3.4 * k);
            }
            c.polyline(&pts, 1.4, col);
        }
        _ => {
            // ViT 2x2 image patch grid.
            let s = 3.8 * k;
            let g = 1.4 * k;
            let x0 = cx - s - g * 0.5;
            let y0 = cy - s - g * 0.5;
            c.fill_round_rect(Rect::new(x0, y0, s, s), 1.0, col);
            c.fill_round_rect(Rect::new(x0 + s + g, y0, s, s), 1.0, col.with_alpha(0.6));
            c.fill_round_rect(Rect::new(x0, y0 + s + g, s, s), 1.0, col.with_alpha(0.75));
            c.fill_round_rect(Rect::new(x0 + s + g, y0 + s + g, s, s), 1.0, col.with_alpha(0.9));
        }
    }
}

fn draw_scale_bars(c: &mut Canvas, r: Rect, sz: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let base = r.bottom() - 2.0;
    let bw = 2.2;
    let gap = 1.4;
    let x0 = cx - (bw * 4.0 + gap * 3.0) * 0.5;
    for (i, &bh) in [3.2f32, 5.4, 7.6, 10.0].iter().enumerate() {
        let on = i <= sz;
        c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + gap), base - bh, bw, bh), 0.9, col.with_alpha(if on { 0.95 } else { 0.25 }));
    }
}

fn layer_block_color(bid: &str, dark: bool) -> Color {
    if bid.contains("embed") || bid.contains("patch") {
        if dark { Color::hex(0x60a5fa) } else { Color::hex(0x2563eb) }
    } else if bid.contains("moe") || bid.contains("expert") {
        if dark { Color::hex(0xfbbf24) } else { Color::hex(0xd97706) }
    } else if bid.contains("mamba") || bid.contains("rwkv") || bid.contains("ssm") || bid.contains("lstm") || bid.contains("gru") {
        if dark { Color::hex(0x22d3ee) } else { Color::hex(0x0891b2) }
    } else if bid.contains("norm") {
        if dark { Color::hex(0x2dd4bf) } else { Color::hex(0x0d9488) }
    } else if bid.contains("head") || bid.contains("classifier") || bid.contains("linear") || bid.contains("out") {
        if dark { Color::hex(0x34d399) } else { Color::hex(0x059669) }
    } else if bid.contains("conv") || bid.contains("res") || bid.contains("unet") {
        if dark { Color::hex(0x818cf8) } else { Color::hex(0x4f46e5) }
    } else {
        if dark { Color::hex(0xa78bfa) } else { Color::hex(0x7c3aed) }
    }
}

fn draw_layer_block_icon(c: &mut Canvas, r: Rect, bid: &str, col: Color, selected: bool, dark: bool) {
    let bg_a = if selected { if dark { 0.28 } else { 0.16 } } else if dark { 0.16 } else { 0.10 };
    c.fill_round_rect(r, 7.5, col.with_alpha(bg_a));
    c.stroke_round_rect(r, 7.5, 1.0, col.with_alpha(if selected { 0.50 } else { 0.24 }));
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 26.0).max(0.7);
    if bid.contains("embed") || bid.contains("patch") {
        // Lookup vector grid.
        c.fill_round_rect(Rect::new(cx - 5.4 * k, cy - 3.6 * k, 4.6 * k, 2.8 * k), 1.0, col);
        c.fill_round_rect(Rect::new(cx + 0.8 * k, cy - 3.6 * k, 4.6 * k, 2.8 * k), 1.0, col.with_alpha(0.6));
        c.fill_round_rect(Rect::new(cx - 5.4 * k, cy + 0.8 * k, 10.8 * k, 2.8 * k), 1.0, col.with_alpha(0.8));
    } else if bid.contains("norm") {
        // Bell / centered scaling line.
        c.line(cx - 5.4 * k, cy + 3.8 * k, cx + 5.4 * k, cy + 3.8 * k, 1.0, col.with_alpha(0.45));
        c.polyline(&[(cx - 5.0 * k, cy + 3.2 * k), (cx - 2.0 * k, cy + 1.8 * k), (cx, cy - 4.2 * k), (cx + 2.0 * k, cy + 1.8 * k), (cx + 5.0 * k, cy + 3.2 * k)], 1.4, col);
    } else if bid.contains("head") || bid.contains("classifier") || bid.contains("out") {
        // Output softmax bars.
        let bw = 2.4 * k;
        let gap = 1.5 * k;
        let x0 = cx - (bw * 3.0 + gap * 2.0) * 0.5;
        let base = cy + 5.0 * k;
        for (i, &bh) in [4.2f32, 9.8, 6.2].iter().enumerate() {
            c.fill_round_rect(Rect::new(x0 + i as f32 * (bw + gap), base - bh * k, bw, bh * k), 1.0, col.with_alpha(0.55 + (i % 2) as f32 * 0.45));
        }
    } else if bid.contains("mamba") || bid.contains("rwkv") || bid.contains("lstm") || bid.contains("gru") {
        // State wave.
        let mut pts = [(0.0f32, 0.0f32); 7];
        for (i, pt) in pts.iter_mut().enumerate() {
            let u = i as f32 / 6.0;
            *pt = (cx - 5.2 * k + u * 10.4 * k, cy - (u * std::f32::consts::TAU).sin() * 3.6 * k);
        }
        c.polyline(&pts, 1.4, col);
    } else {
        // Transformer attention arcs + nodes.
        let yb = cy + 3.6 * k;
        let xs = [cx - 4.6 * k, cx, cx + 4.6 * k];
        c.polyline(&[(xs[0], yb), (cx - 2.2 * k, cy - 2.0 * k), (xs[1], yb)], 1.2, col.with_alpha(0.75));
        c.polyline(&[(xs[0], yb), (cx, cy - 4.6 * k), (xs[2], yb)], 1.35, col);
        for &nx in &xs {
            c.fill_circle(nx, yb, 1.8 * k, col);
        }
    }
}

fn draw_kpi_icon(c: &mut Canvas, r: Rect, kind: u8, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.7);
    match kind {
        0 => {
            // Parameters: 3x3 weight dots.
            for dx in [-3.4f32, 0.0, 3.4] {
                for dy in [-3.4f32, 0.0, 3.4] {
                    c.fill_circle(cx + dx * k, cy + dy * k, 1.2 * k, col);
                }
            }
        }
        1 => {
            // Memory: stacked RAM bars.
            c.stroke_round_rect(Rect::new(cx - 5.0 * k, cy - 4.4 * k, 10.0 * k, 3.6 * k), 1.2, 1.2, col);
            c.stroke_round_rect(Rect::new(cx - 5.0 * k, cy + 0.8 * k, 10.0 * k, 3.6 * k), 1.2, 1.2, col.with_alpha(0.75));
        }
        2 => {
            // FLOPs: lightning bolt.
            c.polyline(&[(cx + 1.0 * k, cy - 5.4 * k), (cx - 3.2 * k, cy + 0.4 * k), (cx + 0.6 * k, cy + 0.4 * k), (cx - 1.2 * k, cy + 5.4 * k)], 1.5, col);
        }
        _ => {
            // Readiness checkmark circle.
            c.stroke_circle(cx, cy, 5.2 * k, 1.25, col);
            c.polyline(&[(cx - 2.4 * k, cy + 0.2 * k), (cx - 0.5 * k, cy + 2.2 * k), (cx + 2.8 * k, cy - 2.0 * k)], 1.4, col);
        }
    }
}

fn draw_device_icon(c: &mut Canvas, r: Rect, name: &str, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let low = name.to_lowercase();
    if low.contains("cpu") {
        // CPU chip square + pins.
        c.stroke_round_rect(Rect::new(cx - 3.8, cy - 3.8, 7.6, 7.6), 1.4, 1.15, col);
        c.fill_round_rect(Rect::new(cx - 1.6, cy - 1.6, 3.2, 3.2), 0.7, col.with_alpha(0.75));
        c.line(cx - 5.6, cy - 1.6, cx - 3.8, cy - 1.6, 1.0, col);
        c.line(cx - 5.6, cy + 1.6, cx - 3.8, cy + 1.6, 1.0, col);
        c.line(cx + 3.8, cy - 1.6, cx + 5.6, cy - 1.6, 1.0, col);
        c.line(cx + 3.8, cy + 1.6, cx + 5.6, cy + 1.6, 1.0, col);
    } else if low.contains("apple") || low.contains("m2") || low.contains("m3") {
        // Apple Silicon unified memory diamond.
        c.polyline(&[(cx, cy - 5.2), (cx + 5.2, cy), (cx, cy + 5.2), (cx - 5.2, cy), (cx, cy - 5.2)], 1.25, col);
        c.fill_circle(cx, cy, 1.8, col);
    } else {
        // Discrete NVIDIA / datacenter GPU card.
        c.stroke_round_rect(Rect::new(cx - 5.6, cy - 3.8, 11.2, 7.6), 1.6, 1.2, col);
        c.stroke_circle(cx - 1.8, cy, 2.0, 1.0, col);
        c.line(cx + 2.2, cy - 1.8, cx + 3.8, cy - 1.8, 1.1, col);
        c.line(cx + 2.2, cy + 1.8, cx + 3.8, cy + 1.8, 1.1, col);
    }
}

fn draw_data_action_icon(c: &mut Canvas, r: Rect, idx: usize, col: Color) {
    let cx = r.x + r.w * 0.5;
    let cy = r.y + r.h * 0.5;
    let k = (r.w.min(r.h) / 16.0).max(0.7);
    match idx {
        0 => {
            // Quality Audit: magnifying lens.
            c.stroke_circle(cx - 1.2 * k, cy - 1.2 * k, 4.0 * k, 1.35, col);
            c.line(cx + 1.8 * k, cy + 1.8 * k, cx + 5.0 * k, cy + 5.0 * k, 1.6, col);
        }
        1 => {
            // Clean & Deduplicate: filter funnel.
            c.polyline(&[(cx - 5.2 * k, cy - 4.4 * k), (cx + 5.2 * k, cy - 4.4 * k), (cx + 1.2 * k, cy + 0.6 * k), (cx + 1.2 * k, cy + 5.0 * k), (cx - 1.2 * k, cy + 3.8 * k), (cx - 1.2 * k, cy + 0.6 * k), (cx - 5.2 * k, cy - 4.4 * k)], 1.25, col);
        }
        _ => {
            // BPE Tokeniser: segmented token chips.
            c.fill_round_rect(Rect::new(cx - 5.4 * k, cy - 3.2 * k, 4.8 * k, 2.6 * k), 1.0, col);
            c.fill_round_rect(Rect::new(cx + 0.6 * k, cy - 3.2 * k, 4.8 * k, 2.6 * k), 1.0, col.with_alpha(0.65));
            c.fill_round_rect(Rect::new(cx - 5.4 * k, cy + 0.8 * k, 6.8 * k, 2.6 * k), 1.0, col.with_alpha(0.85));
            c.fill_round_rect(Rect::new(cx + 2.4 * k, cy + 0.8 * k, 3.0 * k, 2.6 * k), 1.0, col.with_alpha(0.50));
        }
    }
}
