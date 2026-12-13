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
use modeldive_ui::canvas::Rect;
use modeldive_ui::charts::{self, Series};
use modeldive_ui::{ButtonKind, Font, Ui};

use super::{pairs, ActionSpec, Section, View};
use crate::components::{act, pill_width, small_pill};
use crate::design::{self as dz, estimate, probe, Design, Inst, Registry, Report};
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, trf};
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
            design,
            reg,
        };
        v.set_design(v.design.clone());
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
    if s < 120.0 {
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
    fn set_design(&mut self, d: Design) {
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
                let (train, held) = docs.split_at(cut.unwrap_or(docs.len() * 9 / 10).min(docs.len()));
                let bpe = dz::tokenizer::Bpe::train(train, vocab, &|f| p.set(f, tr("training the tokeniser")));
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
        let b = self.design.blocks.get_mut(i).ok_or_else(|| tr("No such block."))?;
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
                    self.design.blocks.insert(at, b);
                    self.sel = at;
                    self.recompute();
                    Ok(format!("{} blocks", self.design.blocks.len()))
                }
            }
            "remove" => {
                let i = args.get("block").and_then(Json::as_i64).unwrap_or(-1);
                if i >= 0 && (i as usize) < self.design.blocks.len() {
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
                            .and_then(|()| std::fs::write(&file, obj! { "format" => "modeldive-blocks/1", "blocks" => Json::Array(all) }.to_pretty()));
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
                    Ok(v) => self.data_result = Some(v.clone()),
                    Err(e) => self.message = e.clone(),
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
        let tab_slice: &[&str] = if show_all_tabs { &TABS } else { &TABS[..3] };
        let names: Vec<String> = tab_slice.iter().map(|t| tr(t)).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let tabs_w = body.w.clamp(160.0, 760.0);
        if let Some(k) = act::tabs(ui, "tab", ui.at(body, 0.0, tabs_w, body.y, 30.0), &names, self.tab.min(names.len().saturating_sub(1))) {
            self.tab = k;
        }
        let inner = Rect::new(body.x, body.y + 40.0, body.w, body.h - 40.0);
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
        let lw = (r.w * 0.5).clamp(260.0, (r.w - 220.0).max(240.0)).min(r.w);
        let left = ui.at(r, 0.0, (lw - 8.0).max(200.0), r.y, r.h);
        let right = ui.at(r, lw + 8.0, (r.w - lw - 8.0).max(160.0), r.y, r.h);
        if !self.advanced {
            let mut y = left.y;
            ui.label(ui.at(left, 0.0, left.w, y, 20.0), &tr("Architecture starter templates"), 12.0, Font::Medium, t.ink2);
            y += 24.0;
            const STARTERS: [(&str, &str); 6] = [
                ("llama32_1b", "Llama"),
                ("gemma2b", "Gemma"),
                ("qwen25_05b", "Qwen"),
                ("mixtral", "MoE"),
                ("mamba_130m", "Mamba"),
                ("vit_b16", "ViT"),
            ];
            let tpl_ws: Vec<f32> = STARTERS.iter().map(|(_, lbl)| pill_width(ui, lbl)).collect();
            let tpl_tot: f32 = tpl_ws.iter().sum::<f32>() + (STARTERS.len().saturating_sub(1)) as f32 * 6.0;
            let mut pick_tpl: Option<&str> = None;
            crate::components::hstrip(ui, modeldive_ui::id("design-tpl-strip"), Rect::new(left.x, y, left.w, 28.0), tpl_tot, t.surface, |ui, sr, sx| {
                let mut px = 0.0f32;
                for (&(tid, lbl), &pw) in STARTERS.iter().zip(&tpl_ws) {
                    let active = self.design.name == tid;
                    if small_pill(ui, ui.at(sr, px - sx, pw, sr.y + 1.0, 26.0), lbl, active, None) {
                        pick_tpl = Some(tid);
                    }
                    px += pw + 6.0;
                }
            });
            if let Some(tid) = pick_tpl {
                if let Some(tpl) = self.reg.template(tid).cloned() {
                    self.set_design(tpl.design);
                    self.recipe = estimate::recipe_defaults(&self.design);
                }
            }
            y += 38.0;

            ui.label(ui.at(left, 0.0, left.w, y, 20.0), &tr("Target size"), 12.0, Font::Medium, t.ink2);
            y += 24.0;
            let sizes = [
                (0usize, tr("Tiny (trains here)")),
                (1, tr("Small (~125M)")),
                (2, tr("Medium (~1B)")),
                (3, tr("Large (~7B)")),
            ];
            let sz_ws: Vec<f32> = sizes.iter().map(|(_, lbl)| pill_width(ui, lbl)).collect();
            let sz_tot: f32 = sz_ws.iter().sum::<f32>() + (sizes.len().saturating_sub(1)) as f32 * 6.0;
            let mut pick_sz: Option<usize> = None;
            crate::components::hstrip(ui, modeldive_ui::id("design-sz-strip"), Rect::new(left.x, y, left.w, 28.0), sz_tot, t.surface, |ui, sr, sx| {
                let mut ox = 0.0f32;
                for ((sz, lbl), &sw) in sizes.iter().zip(&sz_ws) {
                    if small_pill(ui, ui.at(sr, ox - sx, sw, sr.y + 1.0, 26.0), lbl, self.target_size == *sz, None) {
                        pick_sz = Some(*sz);
                    }
                    ox += sw + 6.0;
                }
            });
            if let Some(sz) = pick_sz {
                self.apply_target_size(sz);
            }
            y += 38.0;

            // Essential build / estimate actions.
            let mut bx = 0.0f32;
            let tr_lbl = tr("Train here");
            let tw = ui.button_width(&tr_lbl).min(left.w);
            if act::button(ui, "train", ui.at(left, bx, tw, y, 32.0), &tr_lbl, ButtonKind::Primary) {
                match self.train_here(ctx) {
                    Ok(m) => ctx.notify(modeldive_ui::NoticeKind::Success, m),
                    Err(e) => ctx.notify(modeldive_ui::NoticeKind::Error, e),
                }
            }
            bx += tw + 8.0;
            let rec_lbl = tr("Recommend");
            let rw = ui.button_width(&rec_lbl);
            if bx + rw <= left.w && act::button(ui, "recommend", ui.at(left, bx, rw, y, 32.0), &rec_lbl, ButtonKind::Normal) {
                self.act(ctx, "recommend", &Json::object());
            }
            y += 42.0;

            // Architecture overview stack.
            let list_h = (left.bottom() - y - 28.0).max(80.0);
            let p = ui.panel(Rect::new(left.x, y, left.w, list_h), &trf("Architecture · {}", &[&self.design.name]));
            let rows: Vec<(String, String, bool)> = self
                .report
                .blocks
                .iter()
                .map(|b| {
                    let rep = if b.repeat > 1 { format!(" ×{}", b.repeat) } else { String::new() };
                    (format!("{}. {}{rep}", b.index + 1, if b.title.is_empty() { &b.id } else { &b.title }), format!("{:?} · {}", b.shape_out.iter().map(|v| *v as i64).collect::<Vec<_>>(), human(b.weights * b.repeat as f64)), b.error.is_some())
                })
                .collect();
            ui.scroll(0xD5_11, p, |ui, area| {
                for (i, (a, b, bad)) in rows.iter().enumerate() {
                    let row = Rect::new(area.x, area.y + i as f32 * 22.0, area.w, 22.0);
                    let c = if *bad { t.critical } else { t.ink };
                    ui.label(ui.at(row, 4.0, row.w * 0.55, row.y + 3.0, 16.0), a, 11.5, Font::Medium, c);
                    ui.label(ui.at(row, row.w * 0.56, row.w * 0.44 - 4.0, row.y + 3.0, 16.0), b, 11.0, Font::Regular, t.muted);
                }
                rows.len() as f32 * 22.0
            });
            ui.label(Rect::new(left.x, left.bottom() - 22.0, left.w, 18.0), &tr("Switch to Advanced for hidden/head/FFN/RoPE/vocab knobs & scaling probes."), 11.0, Font::Regular, t.muted);
            self.draw_numbers(ui, right);
            return;
        }
        // Family and template.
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
        // Input shape.
        let y = left.y + 38.0;
        ui.label(ui.at(left, 0.0, 90.0, y + 6.0, 20.0), &tr("Input shape"), 12.0, Font::Regular, t.muted);
        let key = "input".to_string();
        let mut v = self.bufs.get(&key).cloned().unwrap_or_else(|| self.design.input.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(" x "));
        if act::text_field(ui, "input", 0xD5_03, ui.at(left, 96.0, left.w - 96.0, y, 28.0), &mut v, "3 x 224 x 224") {
            let s = arr_f(&Json::from(v.as_str()));
            if !s.is_empty() && s != self.design.input {
                self.design.input = s;
                self.report = dz::evaluate(&self.design, &self.reg);
            }
        }
        self.bufs.insert(key, v);
        // Block list.
        let list = Rect::new(left.x, y + 36.0, left.w, (left.h - 36.0 - 38.0) * 0.55);
        let p = ui.panel(list, &tr("Blocks"));
        let rows: Vec<(String, String, bool)> = self
            .report
            .blocks
            .iter()
            .map(|b| {
                let rep = if b.repeat > 1 { format!(" ×{}", b.repeat) } else { String::new() };
                (format!("{}. {}{rep}", b.index + 1, if b.title.is_empty() { &b.id } else { &b.title }), format!("{:?} · {}", b.shape_out.iter().map(|v| *v as i64).collect::<Vec<_>>(), human(b.weights * b.repeat as f64)), b.error.is_some())
            })
            .collect();
        let mut clicked = None;
        let sel = self.sel;
        ui.scroll(0xD5_10, p, |ui, area| {
            for (i, (a, b, bad)) in rows.iter().enumerate() {
                let row = Rect::new(area.x, area.y + i as f32 * 22.0, area.w, 22.0);
                if i == sel {
                    ui.canvas.fill_round_rect(row, 5.0, t.wash);
                }
                if ui.clicked(row) {
                    clicked = Some(i);
                }
                let c = if *bad { t.critical } else { t.ink };
                ui.label(ui.at(row, 4.0, row.w * 0.55, row.y + 3.0, 16.0), a, 11.5, Font::Medium, c);
                ui.label(ui.at(row, row.w * 0.56, row.w * 0.44 - 4.0, row.y + 3.0, 16.0), b, 11.0, Font::Regular, t.muted);
            }
            rows.len() as f32 * 22.0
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
        let insp = Rect::new(left.x, ay + 38.0, left.w, left.bottom() - ay - 38.0);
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
        self.draw_numbers(ui, right);
    }

    fn draw_numbers(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        let costs = estimate::costs(&self.design, &self.report, &self.recipe);
        let sc = estimate::scaling(&self.design, &self.report, &self.recipe);
        let g = |k: &str| costs.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let mut rows = vec![
            (tr("Parameters"), human(self.report.params)),
            (tr("Active per token"), human(self.report.active_params)),
            (tr("Forward FLOPs per example"), human(self.report.flops)),
            (tr("Output shape"), format!("{:?}", self.report.output.iter().map(|v| *v as i64).collect::<Vec<_>>())),
            (tr("Memory to train"), bytes(g("train_memory_bytes"))),
            (tr("Memory to run (bf16)"), bytes(g("inference_memory_bytes_bf16"))),
            (tr("Trains here"), if dz::engine_spec(&self.design, &self.reg, &self.report).is_ok() { tr("Yes") } else { tr("Export to train") }),
        ];
        if sc.get("applies").and_then(Json::as_bool) == Some(true) {
            rows.push((tr("Expected loss (Chinchilla)"), format!("{:.2}", sc.get("expected_loss").and_then(Json::as_f64).unwrap_or(0.0))));
        }
        let est_h = 36.0 + rows.len() as f32 * 26.0 + 12.0;
        let p = ui.panel(Rect::new(r.x, r.y, r.w, est_h), &tr("Live estimate"));
        pairs(ui, p, &rows);
        let dev_y = r.y + est_h + 10.0;
        let devs = costs.get("per_device").and_then(Json::as_array);
        let dev_n = devs.map(|a| a.len()).unwrap_or(0).clamp(3, 8);
        let dev_h = (36.0 + dev_n as f32 * 20.0 + 14.0).min((r.bottom() - dev_y - 74.0).max(110.0));
        let dp = ui.panel(Rect::new(r.x, dev_y, r.w, dev_h), &tr("Training time per device"));
        for (i, d) in devs.unwrap_or(&[]).iter().enumerate() {
            let y = dp.y + i as f32 * 20.0;
            if y + 18.0 > dp.bottom() {
                break;
            }
            let fits = d.get("fits_training").and_then(Json::as_bool) == Some(true);
            ui.label(ui.at(dp, 0.0, dp.w * 0.6, y, 18.0), d.get("name").and_then(Json::as_str).unwrap_or(""), 11.0, Font::Regular, t.ink2);
            let v = format!("{}{}", secs(d.get("seconds").and_then(Json::as_f64).unwrap_or(0.0)), if fits { String::new() } else { format!(" · {}", tr("does not fit")) });
            ui.label(ui.at(dp, dp.w * 0.6, dp.w * 0.4, y, 18.0), &v, 11.0, Font::Medium, if fits { t.ink } else { t.warning });
        }
        let check_y = dev_y + dev_h + 10.0;
        let wp = ui.panel(Rect::new(r.x, check_y, r.w, (r.bottom() - check_y).max(60.0)), &tr("Checks"));
        let warns = estimate::warnings(&self.design, &self.report, &self.recipe);
        let text = if warns.is_empty() { tr("No problems found.") } else { warns.iter().map(|w| format!("• {}", w.2)).collect::<Vec<_>>().join("\n") };
        ui.paragraph(wp, &text, 11.0, Font::Regular, if warns.iter().any(|w| w.1 == "error") { t.critical } else { t.ink2 });
    }

    fn draw_guide(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        let p = ui.panel(Rect::new(r.x, r.y, r.w, 230.0), &tr("Guided mode"));
        for (i, (_, text)) in estimate::GUIDE.iter().enumerate() {
            let row = Rect::new(p.x, p.y + i as f32 * 28.0, p.w, 26.0);
            if i == self.guide {
                ui.canvas.fill_round_rect(row, 5.0, t.wash);
            }
            if ui.clicked(row) {
                self.guide = i;
            }
            ui.label(ui.at(row, 6.0, row.w - 12.0, row.y + 5.0, 18.0), &format!("{}. {}", i + 1, tr(text)), 11.5, if i == self.guide { Font::Medium } else { Font::Regular }, if i <= self.guide { t.ink } else { t.muted });
        }
        let by = r.y + 240.0;
        if act::button(ui, "recommend", ui.at(r, 0.0, 170.0, by, 32.0), &tr("Recommend a design"), ButtonKind::Primary) {
            self.act(ctx, "recommend", &Json::object());
        }
        if act::button_enabled(ui, "guide", ui.at(r, 180.0, 120.0, by, 32.0), &tr("Next step"), ButtonKind::Ghost, self.guide + 1 < estimate::GUIDE.len()) {
            self.guide += 1;
            self.tab = match estimate::GUIDE[self.guide].0 {
                "data" => 2,
                "recipe" => 3,
                "check" => 4,
                "template" | "architecture" => 0,
                _ => 1,
            };
        }
        let wp = ui.panel(Rect::new(r.x, by + 42.0, r.w, r.bottom() - by - 42.0), &tr("Why this design"));
        let text = if self.why.is_empty() { tr("Set the dataset size, device and hours in Recipe, then press Recommend.") } else { self.why.join("\n\n") };
        ui.paragraph(wp, &text, 11.5, Font::Regular, t.ink2);
    }

    fn draw_data(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.label(ui.at(r, 0.0, 80.0, r.y + 6.0, 20.0), &tr("Dataset"), 12.0, Font::Regular, t.muted);
        let mut d = self.dataset.clone();
        act::text_field(ui, "dataset", 0xD5_20, ui.at(r, 86.0, r.w - 86.0, r.y, 28.0), &mut d, "data.jsonl");
        self.dataset = d;
        let by = r.y + 38.0;
        let busy = self.data_job.is_some();
        let mut x = 0.0;
        let mut ctx_dummy: Option<&str> = None;
        for (name, label) in [("data_report", tr("Quality report")), ("clean", tr("Clean and deduplicate")), ("tokenizer", tr("Train a tokeniser"))] {
            let w = ui.button_width(&label) + 12.0;
            if act::button_enabled(ui, name, ui.at(r, x, w, by, 30.0), &label, ButtonKind::Ghost, !busy) {
                ctx_dummy = Some(name);
            }
            x += w + 10.0;
        }
        ui.label(ui.at(r, x, 90.0, by + 6.0, 20.0), &tr("Vocabulary"), 12.0, Font::Regular, t.muted);
        let mut v = self.tok_vocab.clone();
        act::text_field(ui, "tokenizer", 0xD5_21, ui.at(r, x + 92.0, 80.0, by, 28.0), &mut v, "1024");
        self.tok_vocab = v;
        if let Some(name) = ctx_dummy {
            let what = match name {
                "data_report" => "report",
                "clean" => "clean",
                _ => "tokenizer",
            };
            if let Err(e) = self.start_data(what, &Json::object()) {
                self.message = e;
            }
        }
        let p = ui.panel(Rect::new(r.x, by + 40.0, r.w, r.bottom() - by - 40.0), &tr("Data"));
        if let Some(j) = &self.data_job {
            let (f, m) = j.progress.get();
            ui.label(p, &format!("{} {:.0}% · {m}", tr("Working…"), f * 100.0), 12.0, Font::Regular, t.ink2);
            return;
        }
        let profile = dz::family_profile(&self.design.family);
        let mut rows = vec![(tr("This family reads"), profile.get("data").and_then(Json::as_str).unwrap_or("").to_string())];
        if let Some(res) = &self.data_result {
            let flat = |j: &Json, pre: &str, rows: &mut Vec<(String, String)>| {
                for (k, v) in j.as_object().unwrap_or(&[]) {
                    let s = match v {
                        Json::Float(f) => format!("{f:.3}"),
                        Json::Str(s) => s.clone(),
                        other => other.to_compact().chars().take(90).collect(),
                    };
                    rows.push((format!("{pre}{k}"), s));
                }
            };
            for key in ["report", "result", "analysis"] {
                if let Some(x) = res.get(key) {
                    flat(x, "", &mut rows);
                }
            }
            if let Some(f) = res.get("file").and_then(Json::as_str) {
                rows.push(("file".into(), f.to_string()));
            }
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
            let names: Vec<String> = opts.iter().map(|o| o.to_string()).collect();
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
        let text = format!(
            "{}: {}\n{}: {}\n{}: {}",
            tr("Objectives for this family"),
            objs.get("objectives").map(|o| o.to_compact()).unwrap_or_default(),
            tr("Metrics"),
            objs.get("metrics").map(|o| o.to_compact()).unwrap_or_default(),
            tr("Live training view"),
            objs.get("live_view").and_then(Json::as_str).unwrap_or("")
        );
        let p = ui.panel(Rect::new(r.x, y + 34.0, r.w, r.bottom() - y - 34.0), &tr("Checks"));
        let warns = estimate::warnings(&self.design, &self.report, &self.recipe);
        let w = if warns.is_empty() { tr("No problems found.") } else { warns.iter().map(|w| format!("• {}", w.2)).collect::<Vec<_>>().join("\n") };
        ui.paragraph(p, &format!("{text}\n\n{w}"), 11.0, Font::Regular, t.ink2);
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
            self.message.clone()
        };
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
        let rows: Vec<[String; 4]> = self.reg.blocks.iter().map(|b| [b.title.clone(), b.cat.clone(), b.paper.clone(), format!("{}{}", if b.engine.is_some() { tr("trains here") } else { String::new() }, if b.source != "built-in" { format!(" · {}", b.source) } else { String::new() })]).collect();
        let errs = self.reg.errors.clone();
        let p = ui.panel(r, &trf("{} techniques in the registry", &[&rows.len()]));
        ui.scroll(0xD5_80, p, |ui, area| {
            let ws = [0.3, 0.12, 0.42, 0.16];
            let mut y = area.y;
            for e in &errs {
                ui.label(Rect::new(area.x, y, area.w, 18.0), e, 11.0, Font::Regular, t.critical);
                y += 20.0;
            }
            for row in &rows {
                let mut x = 0.0;
                for (k, cell) in row.iter().enumerate() {
                    let w = area.w * ws[k];
                    ui.label(ui.at(area, x, w - 6.0, y, 18.0), cell, 11.0, if k == 0 { Font::Medium } else { Font::Regular }, if k == 0 { t.ink } else { t.muted });
                    x += w;
                }
                y += 20.0;
            }
            y - area.y
        });
    }
}
