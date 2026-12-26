//! `modeldive train SOURCE DATASET ['{recipe json}'] [label=COLUMN] [tokenizer=FILE] [out=DIR] [log=FILE] [dump] [estimate]
//! [rows=N] [seq=N] [val=F] [prompts=a|b] [resume=CHECKPOINT]`: train a preset (mlp, cnn, lstm,
//! gru, decoder) or fully fine-tune a Llama-family model folder on a dataset file, printing a
//! JSON summary. `log=` writes one JSON line per step and evaluation; `dump` writes the initial
//! weights and the exact data tensors (PyTorch parity); `estimate` only probes one step.

use std::io::Write;
use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Json, Result};
use modeldive_engine::train::run::{Control, Event};
use modeldive_studio::finetune_job;
use modeldive_studio::train_job::{self, DataOpts, Msg, Plan, Source};

pub fn train_cmd(rest: &[String]) -> Result<Json> {
    if let Some(j) = rest.iter().find(|a| a.trim_start().starts_with('{')) {
        if Json::parse(j).ok().and_then(|r| r.get("method").and_then(Json::as_str).map(String::from)).is_some_and(|m| finetune_job::METHODS.contains(&m.as_str())) {
            return finetune_cmd(rest);
        }
    }
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let flag = |k: &str| rest.iter().any(|a| a == k);
    let free: Vec<&String> = rest.iter().filter(|a| !a.contains('=') || a.trim_start().starts_with('{')).filter(|a| !matches!(a.as_str(), "dump" | "estimate")).collect();
    if free.len() < 2 && opt("resume").is_none() {
        bail!("usage: modeldive train mlp|cnn|lstm|gru|decoder|MODEL_FOLDER DATASET ['{{recipe}}'] [label=COLUMN] [tokenizer=FILE] [out=DIR] [log=FILE] [dump] [estimate]");
    }
    let recipe = match free.iter().find(|a| a.trim_start().starts_with('{')) {
        Some(j) => Json::parse(j)?,
        None => Json::object(),
    };
    let positional: Vec<&String> = free.iter().filter(|a| !a.trim_start().starts_with('{')).copied().collect();
    let (source, dataset) = match opt("resume") {
        Some(p) => {
            let ds = positional.last().map(|s| PathBuf::from(s.as_str())).ok_or_else(|| modeldive_core::Error::new("Name a dataset file"))?;
            (Source::Resume(PathBuf::from(p)), ds)
        }
        None => {
            if positional.len() < 2 {
                bail!("usage: modeldive train mlp|cnn|lstm|gru|decoder|MODEL_FOLDER DATASET ['{{recipe}}'] [label=COLUMN] [tokenizer=FILE] [out=DIR] [log=FILE] [dump] [estimate]");
            }
            let s = positional[0].as_str();
            let src = if train_job::PRESETS.contains(&s) {
                Source::Preset(s.to_string())
            } else {
                Source::Weights(PathBuf::from(s))
            };
            (src, PathBuf::from(positional[1].as_str()))
        }
    };
    if let Source::Weights(p) = &source {
        if !p.exists() && !p.to_string_lossy().contains("://") {
            bail!("{} is neither a kind of network nor a model on this computer; the kinds are {}", p.display(), train_job::PRESETS.join(", "));
        }
    }
    if !dataset.exists() && !dataset.to_string_lossy().contains("://") {
        bail!("There is no dataset at {}", dataset.display());
    }
    let mut recipe = recipe;
    for k in ["label", "tokenizer"] {
        if let Some(v) = opt(k) {
            recipe.insert(k, v);
        }
    }
    let mut data = DataOpts::from_json(&dataset, &recipe);
    if let Some(v) = opt("rows").and_then(|v| v.parse().ok()) {
        data.rows = v;
    }
    if let Some(v) = opt("seq").and_then(|v| v.parse().ok()) {
        data.seq_len = v;
    }
    if let Some(v) = opt("val").and_then(|v| v.parse().ok()) {
        data.val_fraction = v;
    }
    let out_dir = opt("out").map(PathBuf::from).unwrap_or_else(|| modeldive_studio::settings::dir().join("train").join(format!("cli-{}", std::process::id())));
    let prompts = opt("prompts").map(|p| p.split('|').map(str::to_string).collect()).unwrap_or_default();
    let plan = Plan { source, data, recipe: recipe.clone(), out_dir: out_dir.clone(), prompts, dump: flag("dump") };
    let quiet = std::env::var("MODELDIVE_QUIET").is_ok();
    let progress = |k: f32, m: &str| {
        if !quiet {
            eprintln!("[{:>3.0}%] {m}", k * 100.0);
        }
    };
    if flag("estimate") {
        let (e, d, params, layers) = train_job::estimate(&plan, &progress)?;
        return Ok(obj! { "estimate" => e.to_json(), "params" => params, "train" => d.train.n, "val" => d.val.n, "memory_budget" => train_job::memory_budget() as f64, "layers" => Json::Array(layers.into_iter().map(Json::from).collect()) });
    }
    let log = opt("log").map(|p| std::fs::File::create(Path::new(&p))).transpose()?;
    let log = std::sync::Mutex::new(log);
    let steps = std::sync::Mutex::new(Vec::new());
    let evals = std::sync::Mutex::new(Vec::new());
    let samples = std::sync::Mutex::new(Vec::<Json>::new());
    let ready = std::sync::Mutex::new(Json::Null);
    let est = std::sync::Mutex::new(Json::Null);
    let done = std::sync::Mutex::new(Json::Null);
    let write = |j: Json| {
        if let Some(f) = log.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let _ = writeln!(f, "{}", j.to_compact());
        }
    };
    let send = |m: Msg| -> bool {
        match m {
            Msg::Ready { params, layers, train, val, total_steps, .. } => {
                *ready.lock().unwrap_or_else(|e| e.into_inner()) = obj! { "params" => params, "layers" => Json::Array(layers.into_iter().map(Json::from).collect()), "train" => train, "val" => val, "total_steps" => total_steps };
            }
            Msg::Estimate(e) => *est.lock().unwrap_or_else(|e| e.into_inner()) = e.to_json(),
            Msg::Samples(step, texts) => {
                let j = obj! { "step" => step, "samples" => Json::Array(texts.into_iter().map(Json::from).collect()) };
                write(obj! { "kind" => "samples", "step" => step, "samples" => j.get("samples").cloned().unwrap_or(Json::Null) });
                samples.lock().unwrap_or_else(|e| e.into_inner()).push(j);
            }
            Msg::Event(Event::Step(s)) => {
                write(obj! { "kind" => "step", "step" => s.step, "epoch" => s.epoch, "loss" => s.loss as f64, "lr" => s.lr as f64, "grad_norm" => s.grad_norm as f64, "seconds" => s.seconds });
                steps.lock().unwrap_or_else(|e| e.into_inner()).push(s);
            }
            Msg::Event(Event::Eval(e)) => {
                write(obj! { "kind" => "eval", "step" => e.step, "loss" => e.loss as f64, "accuracy" => e.accuracy.map_or(Json::Null, |a| Json::from(a as f64)) });
                evals.lock().unwrap_or_else(|e| e.into_inner()).push(e);
            }
            Msg::Event(Event::Checkpoint { step, path }) => write(obj! { "kind" => "checkpoint", "step" => step, "path" => path.to_string_lossy().to_string() }),
            Msg::Event(Event::Done { steps, seconds, stopped }) => *done.lock().unwrap_or_else(|e| e.into_inner()) = obj! { "steps" => steps, "seconds" => seconds, "stopped" => stopped },
            Msg::Failed(_) => {}
        }
        true
    };
    let control = Control::default();
    let started = std::time::Instant::now();
    train_job::run_plan(&plan, &control, &send, &progress)?;
    let steps = steps.into_inner().unwrap_or_else(|e| e.into_inner());
    let evals = evals.into_inner().unwrap_or_else(|e| e.into_inner());
    let secs = started.elapsed().as_secs_f64();
    let rec = train_job::record(&plan.label(), &plan.label(), &steps, &evals, secs, &recipe, Json::Null);
    modeldive_studio::results::append(&rec);
    let last = evals.last();
    Ok(obj! {
        "run" => plan.label(), "out_dir" => out_dir.to_string_lossy().to_string(), "ready" => ready.into_inner().unwrap_or_else(|e| e.into_inner()), "estimate" => est.into_inner().unwrap_or_else(|e| e.into_inner()),
        "done" => done.into_inner().unwrap_or_else(|e| e.into_inner()), "final_train_loss" => steps.last().map_or(0.0, |s| s.loss as f64),
        "val_loss" => last.map_or(Json::Null, |e| Json::from(e.loss as f64)), "accuracy" => last.and_then(|e| e.accuracy).map_or(Json::Null, |a| Json::from(a as f64)),
        "step_ms" => steps.iter().map(|s| s.seconds).sum::<f64>() / steps.len().max(1) as f64 * 1000.0,
        "evals" => Json::Array(evals.iter().map(|e| obj! { "step" => e.step, "loss" => e.loss as f64, "accuracy" => e.accuracy.map_or(Json::Null, |a| Json::from(a as f64)) }).collect()),
        "samples" => Json::Array(samples.into_inner().unwrap_or_else(|e| e.into_inner())),
        "result_id" => rec.id,
    })
}

/// `modeldive finetune MODEL DATASET [recipe] …`, plus the `logits` / `generate` test hooks.
pub fn finetune_cmd(rest: &[String]) -> Result<Json> {
    use modeldive_engine::train::finetune::{self, Event};
    use modeldive_engine::train::lora::{self, Adapter};
    let opt = |k: &str| rest.iter().find_map(|a| a.strip_prefix(&format!("{k}=")).map(str::to_string));
    let flag = |k: &str| rest.iter().any(|a| a == k);
    let free: Vec<&String> = rest.iter().filter(|a| a.trim_start().starts_with('{') || !a.contains('=')).filter(|a| !matches!(a.as_str(), "estimate" | "tokens")).collect();
    if free.len() < 2 {
        bail!("usage: modeldive finetune MODEL DATASET ['{{recipe}}'] [out=DIR] [log=FILE] [estimate] [tokens] [prompts=a|b]");
    }
    let model_path = PathBuf::from(free[0].as_str());
    let quiet = std::env::var("MODELDIVE_QUIET").is_ok();
    let progress = |k: f64, m: &str| {
        if !quiet {
            eprintln!("[{:>3.0}%] {m}", k * 100.0);
        }
    };
    if matches!(free[1].as_str(), "logits" | "generate") {
        let base = finetune_job::Base::open(&model_path, &progress)?;
        let ad = match free.get(2).map(|s| s.as_str()) {
            Some("none") | None => None,
            Some(p) => Some(Adapter::load_peft(&base.model, Path::new(p), lora::qk_permuted(&base.model, &model_path))?),
        };
        if free[1] == "logits" {
            let ids: Vec<u32> = opt("ids").unwrap_or_default().split(',').filter_map(|v| v.trim().parse().ok()).collect();
            if ids.is_empty() {
                bail!("finetune logits needs ids=1,2,3");
            }
            let fallback = match &ad {
                Some(a) => a.clone(),
                None => Adapter::new(&base.model, lora::LoraConfig::default())?,
            };
            let logits = finetune::logits(&base.model, &fallback, &ids, ad.is_some())?;
            // The inference path with the adapter hot-swapped, for comparison.
            let hot = {
                lora::uninstall();
                if let Some(a) = &ad {
                    a.install(&base.model);
                }
                let mut cache = base.model.new_cache();
                let mut trace = modeldive_engine::model::Trace::default();
                let l = base.model.forward(&ids, &mut cache, &Default::default(), Default::default(), &mut trace);
                lora::uninstall();
                l?
            };
            let v = base.model.vocab;
            if hot.len() < v {
                bail!("inference returned {} logits, expected at least {v}", hot.len());
            }
            return Ok(obj! { "vocab" => v, "logits" => Json::Array(logits.iter().map(|&x| Json::from(x as f64)).collect()), "last_inference" => Json::Array(hot[hot.len() - v..].iter().map(|&x| Json::from(x as f64)).collect()) });
        }
        let prompt = free.get(3).map(|s| s.to_string()).unwrap_or_default();
        let n = opt("n").and_then(|v| v.parse().ok()).unwrap_or(64);
        let ids = base.prompt_ids(&prompt);
        let out = finetune::generate_with(&base.model, ad.as_ref(), &ids, n, &base.eos())?;
        return Ok(obj! { "prompt" => prompt, "answer" => base.tok.decode(&out, true) });
    }
    let recipe = match free.iter().find(|a| a.trim_start().starts_with('{')) {
        Some(j) => Json::parse(j)?,
        None => Json::object(),
    };
    let data = PathBuf::from(free.iter().filter(|a| !a.trim_start().starts_with('{')).nth(1).map(|s| s.as_str()).unwrap_or(""));
    if flag("tokens") {
        let base = finetune_job::Base::open(&model_path, &progress)?;
        let r = finetune::Recipe::from_json(&recipe)?;
        let mut o = r.data.clone();
        o.val_fraction = 0.0;
        let (train, _) = finetune::load_data(&data, &base.chat(), &o)?;
        let ex = |e: &finetune::Example| obj! { "ids" => Json::Array(e.ids.iter().map(|&v| Json::from(v as i64)).collect()), "labels" => Json::Array(e.labels.iter().map(|&v| Json::from(v)).collect()) };
        // Unshuffled order: re-read without the split permutation.
        let rows = match train {
            finetune::Dataset::Sft(v) => v.iter().map(ex).collect(),
            finetune::Dataset::Pref(v) => v.iter().map(|p| obj! { "chosen" => ex(&p.chosen), "rejected" => ex(&p.rejected) }).collect(),
        };
        return Ok(obj! { "rows" => Json::Array(rows) });
    }
    let out_dir = opt("out").map(PathBuf::from).unwrap_or_else(|| modeldive_studio::settings::dir().join("train").join(format!("finetune-{}", std::process::id())));
    let prompts = opt("prompts").map(|p| p.split('|').map(str::to_string).collect()).unwrap_or_default();
    let plan = finetune_job::Plan { model: model_path.clone(), data, recipe: recipe.clone(), out_dir: out_dir.clone(), prompts, resume: opt("resume").map(PathBuf::from) };
    if flag("estimate") {
        let (e, train, val, modules) = finetune_job::estimate(&plan, &progress)?;
        return Ok(obj! { "estimate" => e.to_json(), "train" => train, "val" => val, "modules" => modules.len(), "memory_budget" => train_job::memory_budget() as f64 });
    }
    let log = opt("log").map(|p| std::fs::File::create(Path::new(&p))).transpose()?;
    let log = std::sync::Mutex::new(log);
    let steps = std::sync::Mutex::new(Vec::new());
    let evals = std::sync::Mutex::new(Vec::<(usize, f32)>::new());
    let samples = std::sync::Mutex::new(Vec::<Json>::new());
    let ready = std::sync::Mutex::new(Json::Null);
    let est = std::sync::Mutex::new(Json::Null);
    let done = std::sync::Mutex::new(Json::Null);
    let write = |j: Json| {
        if let Some(f) = log.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let _ = writeln!(f, "{}", j.to_compact());
        }
    };
    let rewards = |r: Option<(f32, f32, f32)>| r.map_or(Json::Null, |(c, j, a)| obj! { "chosen" => c as f64, "rejected" => j as f64, "margin" => (c - j) as f64, "accuracy" => a as f64 });
    let send = |m: finetune_job::Msg| -> bool {
        match m {
            finetune_job::Msg::Ready { trainable, modules, train, val, total_steps, .. } => {
                *ready.lock().unwrap_or_else(|e| e.into_inner()) = obj! { "trainable" => trainable, "modules" => modules.len(), "train" => train, "val" => val, "total_steps" => total_steps };
            }
            finetune_job::Msg::Estimate(e) => *est.lock().unwrap_or_else(|e| e.into_inner()) = e.to_json(),
            finetune_job::Msg::Event(Event::Step(s)) => {
                write(obj! { "kind" => "step", "step" => s.step, "loss" => s.loss as f64, "lr" => s.lr as f64, "grad_norm" => s.grad_norm as f64, "seconds" => s.seconds, "tokens" => s.tokens, "peak_bytes" => s.peak_bytes as f64, "rewards" => rewards(s.rewards), "norms" => Json::Object(s.norms.iter().map(|(k, v)| (k.clone(), Json::from(*v as f64))).collect()) });
                steps.lock().unwrap_or_else(|e| e.into_inner()).push(s);
            }
            finetune_job::Msg::Event(Event::Eval { step, loss, rewards: r }) => {
                write(obj! { "kind" => "eval", "step" => step, "loss" => loss as f64, "rewards" => rewards(r) });
                evals.lock().unwrap_or_else(|e| e.into_inner()).push((step, loss));
            }
            finetune_job::Msg::Event(Event::Samples { step, texts }) => {
                let j = obj! { "step" => step, "samples" => Json::Array(texts.into_iter().map(Json::from).collect()) };
                write(obj! { "kind" => "samples", "step" => step, "samples" => j.get("samples").cloned().unwrap_or(Json::Null) });
                samples.lock().unwrap_or_else(|e| e.into_inner()).push(j);
            }
            finetune_job::Msg::Event(Event::Checkpoint { step, path }) => write(obj! { "kind" => "checkpoint", "step" => step, "path" => path.to_string_lossy().to_string() }),
            finetune_job::Msg::Event(Event::Done { steps, seconds, stopped }) => *done.lock().unwrap_or_else(|e| e.into_inner()) = obj! { "steps" => steps, "seconds" => seconds, "stopped" => stopped },
            finetune_job::Msg::Failed(_) => {}
        }
        true
    };
    let control = Control::default();
    let started = std::time::Instant::now();
    finetune_job::run_plan(&plan, &control, &send, &progress)?;
    let steps = steps.into_inner().unwrap_or_else(|e| e.into_inner());
    let evals = evals.into_inner().unwrap_or_else(|e| e.into_inner());
    let secs = started.elapsed().as_secs_f64();
    let rec = finetune_job::record(&plan.label(), &plan.model.to_string_lossy(), &steps, &evals, secs, &recipe, Json::Null);
    modeldive_studio::results::append(&rec);
    Ok(obj! {
        "run" => plan.label(), "out_dir" => out_dir.to_string_lossy().to_string(), "adapter" => out_dir.join("adapter").to_string_lossy().to_string(),
        "ready" => ready.into_inner().unwrap_or_else(|e| e.into_inner()), "estimate" => est.into_inner().unwrap_or_else(|e| e.into_inner()), "done" => done.into_inner().unwrap_or_else(|e| e.into_inner()),
        "first_loss" => steps.first().map_or(0.0, |s| s.loss as f64), "final_train_loss" => steps.last().map_or(0.0, |s| s.loss as f64),
        "val_loss" => evals.last().map_or(Json::Null, |e| Json::from(e.1 as f64)),
        "step_ms" => steps.iter().map(|s| s.seconds).sum::<f64>() / steps.len().max(1) as f64 * 1000.0,
        "peak_activation_bytes" => steps.iter().map(|s| s.peak_bytes).max().unwrap_or(0) as f64,
        "losses" => Json::Array(steps.iter().map(|s| Json::from(s.loss as f64)).collect()),
        "rewards" => rewards(steps.last().and_then(|s| s.rewards)),
        "samples" => Json::Array(samples.into_inner().unwrap_or_else(|e| e.into_inner())),
        "result_id" => rec.id,
    })
}
