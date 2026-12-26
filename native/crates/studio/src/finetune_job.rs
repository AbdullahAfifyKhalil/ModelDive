//! Fine-tuning the open language model: LoRA / QLoRA / DPO / SimPO / ORPO runs on a dataset
//! file (`engine::train::finetune`), shared by the Train view, the CLI and the API. One model
//! job at a time; refused above the memory guard (60 % of installed RAM).

use std::path::{Path, PathBuf};

use modeldive_core::{bail, obj, Json, Result};
use modeldive_engine::model::Model;
use modeldive_engine::train::finetune::{self, Chat, Dataset, Estimate, Event, Recipe, Tuner};
use modeldive_engine::train::lora::{self, Adapter};
use modeldive_engine::train::run::Control;
use modeldive_engine::Tokenizer;

pub const METHODS: [&str; 5] = ["lora", "qlora", "dpo", "simpo", "orpo"];

/// A fine-tuning job.
#[derive(Debug, Clone)]
pub struct Plan {
    pub model: PathBuf,
    pub data: PathBuf,
    pub recipe: Json,
    pub out_dir: PathBuf,
    pub prompts: Vec<String>,
    /// Continue from a checkpoint folder written by an earlier run.
    pub resume: Option<PathBuf>,
}

impl Plan {
    pub fn label(&self) -> String {
        let m = self.recipe.get("method").and_then(Json::as_str).unwrap_or("lora");
        let name = self.model.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let data = self.data.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        format!("{m} · {name} · {data}")
    }
}

/// A base model opened for fine-tuning.
pub struct Base {
    pub model: Model,
    pub tok: Tokenizer,
    pub template: Option<String>,
    pub path: PathBuf,
}

/// Whether the training tape can cover this kind of model, from its configuration alone (the
/// loaded weights are checked again when a run starts).
pub fn covers(source: &dyn modeldive_core::Source) -> bool {
    thread_local!(static LAST: std::cell::RefCell<(PathBuf, bool)> = const { std::cell::RefCell::new((PathBuf::new(), true)) });
    // Asked on every frame: read once for each model.
    if let Some(known) = LAST.with(|l| (l.borrow().0 == source.path()).then(|| l.borrow().1)) {
        return known;
    }
    let (config, meta) = (source.config(), source.metadata());
    let kind = [config.get("model_type"), meta.get("general.architecture")].into_iter().flatten().find_map(Json::as_str).unwrap_or_default().to_lowercase();
    let fits = !["mamba", "rwkv", "moe", "mixtral", "deepseek", "jamba", "griffin", "recurrent", "mpt", "dbrx"].iter().any(|x| kind.contains(x));
    LAST.with(|l| *l.borrow_mut() = (source.path().to_path_buf(), fits));
    fits
}

impl Base {
    pub fn open(path: &Path, progress: &dyn Fn(f64, &str)) -> Result<Base> {
        let source = modeldive_engine::gguf::open(path)?;
        let tok = modeldive_engine::gguf::tokenizer(source.as_ref())?;
        let template = modeldive_engine::gguf::chat_template(source.as_ref());
        let model = Model::load(source.as_ref(), progress)?;
        if !modeldive_engine::train::engine_grad::supported(&model) {
            bail!("Fine-tuning covers attention + dense feed-forward language models (Llama, Qwen, Mistral, Gemma, Phi…); this one has layer kinds the training tape does not cover yet");
        }
        Ok(Base { model, tok, template, path: path.to_path_buf() })
    }
    pub fn chat(&self) -> Chat<'_> {
        Chat { tok: &self.tok, template: self.template.clone() }
    }
    /// A fixed prompt as the model sees it in chat (template with the generation prompt).
    pub fn prompt_ids(&self, text: &str) -> Vec<u32> {
        let chat = self.chat();
        if self.template.is_some() {
            let msgs = [modeldive_engine::template::Message { role: "user".into(), content: text.into() }];
            if let Ok(s) = chat.render(&msgs, true) {
                return chat.ids_chat(&s);
            }
        }
        chat.ids_text(text)
    }
    pub fn eos(&self) -> Vec<u32> {
        let mut e = self.tok.eos.clone();
        for t in ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>"] {
            if let Some(id) = self.tok.id(t) {
                if !e.contains(&id) {
                    e.push(id);
                }
            }
        }
        e
    }
}

/// What the job sends to the view.
#[derive(Debug, Clone)]
pub enum Msg {
    Ready { trainable: usize, modules: Vec<String>, train: usize, val: usize, total_steps: usize, prompts: Vec<String>, out_dir: PathBuf, preference: bool },
    Estimate(Estimate),
    Event(Event),
    Failed(String),
}

fn tuner<'m>(base: &'m Base, plan: &Plan) -> Result<(Tuner<'m>, Dataset, Dataset)> {
    let mut recipe = Recipe::from_json(&plan.recipe)?;
    // Layers frozen by an Edit-view `freeze` (modeldive_freeze.json beside the weights) stay frozen.
    if recipe.lora.layers.is_none() {
        recipe.lora.layers = modeldive_engine::edit::trainable_layers(&plan.model);
    }
    let chat = base.chat();
    let (train, val) = finetune::load_data(&plan.data, &chat, &recipe.data)?;
    let pref = matches!(train, Dataset::Pref(_));
    if pref != recipe.pref().is_some() {
        bail!(
            "The {} method needs {} data; {} has {}",
            recipe.method,
            if pref { "instruction" } else { "preference (prompt, chosen, rejected)" },
            plan.data.display(),
            if pref { "preference pairs" } else { "instruction / text rows" }
        );
    }
    let mut t = Tuner::new(&base.model, recipe)?;
    t.adapter.qk_permuted = lora::qk_permuted(&base.model, &base.path);
    t.base_name = base.path.to_string_lossy().to_string();
    t.prompts = plan.prompts.iter().map(|p| (p.clone(), base.prompt_ids(p))).collect();
    t.eos = base.eos();
    t.tok = Some(&base.tok);
    t.out_dir = Some(plan.out_dir.clone());
    if let Some(r) = &plan.resume {
        t.resume(r)?;
    }
    Ok((t, train, val))
}

/// Adapted module names (`model.layers.0.self_attn.q_proj`, …).
pub fn modules(ad: &Adapter) -> Vec<String> {
    ad.slots.keys().map(|(l, r)| format!("model.layers.{l}.{}", r.module())).collect()
}

/// The before-run estimate (one probed micro-batch).
pub fn estimate(plan: &Plan, progress: &dyn Fn(f64, &str)) -> Result<(Estimate, usize, usize, Vec<String>)> {
    let base = Base::open(&plan.model, progress)?;
    progress(0.8, "probing one step");
    let (mut t, train, val) = tuner(&base, plan)?;
    let e = finetune::estimate(&mut t, &train)?;
    Ok((e, train.len(), val.len(), modules(&t.adapter)))
}

/// Runs a plan on this thread, sending messages; `control` pauses and stops it.
pub fn run_plan(plan: &Plan, control: &Control, send: &dyn Fn(Msg) -> bool, progress: &dyn Fn(f64, &str)) -> Result<()> {
    let base = Base::open(&plan.model, progress)?;
    let (mut t, train, val) = tuner(&base, plan)?;
    progress(0.9, "probing one step");
    let est = finetune::estimate(&mut t, &train)?;
    let budget = crate::train_job::memory_budget();
    if est.total() as u64 > budget {
        bail!("This fine-tune needs about {} MB (base weights, adapters, gradients, optimiser state and activations) but the memory guard allows {} MB; shorten the sequences, turn on checkpointing or use a quantised copy", est.total() >> 20, budget >> 20);
    }
    let total = t.recipe.total_steps(train.len());
    send(Msg::Ready {
        trainable: t.adapter.trainable(),
        modules: modules(&t.adapter),
        train: train.len(),
        val: val.len(),
        total_steps: total,
        prompts: plan.prompts.clone(),
        out_dir: plan.out_dir.clone(),
        preference: matches!(train, Dataset::Pref(_)),
    });
    send(Msg::Estimate(est));
    std::fs::create_dir_all(&plan.out_dir)?;
    let mut ended = crate::train_job::Ended::new(&plan.out_dir, &plan.recipe);
    ended.checkpoint = plan.out_dir.join("adapter").to_string_lossy().to_string();
    let mut cb = |e: Event| {
        match &e {
            Event::Eval { step, loss, .. } => ended.eval(*step, *loss, None),
            Event::Step(s) => ended.step(s.step, s.loss, s.lr),
            Event::Done { steps, stopped, .. } => (ended.steps, ended.stopped) = (*steps, *stopped),
            _ => {}
        }
        if let Event::Step(s) = &e {
            if s.step % 5 == 0 {
                progress(s.step as f64 / total.max(1) as f64, &format!("step {} / {total} · loss {:.4}", s.step, s.loss));
            }
        }
        if !send(Msg::Event(e)) {
            control.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    t.run(&train, &val, control, &mut cb)?;
    ended.log(true);
    ended.note(&t.recipe.method, &plan.label(), &plan.out_dir, &plan.data);
    Ok(())
}

/// The run's record for the results store.
pub fn record(label: &str, model: &str, steps: &[finetune::StepEvent], evals: &[(usize, f32)], seconds: f64, recipe: &Json, extra: Json) -> crate::results::Record {
    let mut metrics = Vec::new();
    if let Some(s) = steps.last() {
        metrics.push(("train_loss".to_string(), s.loss as f64));
        metrics.push(("steps".to_string(), s.step as f64));
        if let Some((_, _, acc)) = s.rewards {
            metrics.push(("reward_accuracy".to_string(), acc as f64));
        }
    }
    if let Some(e) = evals.last() {
        metrics.push(("val_loss".to_string(), e.1 as f64));
    }
    metrics.push(("seconds".to_string(), seconds));
    if !steps.is_empty() {
        metrics.push(("step_ms".to_string(), steps.iter().map(|s| s.seconds).sum::<f64>() / steps.len() as f64 * 1000.0));
    }
    let every = steps.len().div_ceil(400).max(1);
    let curve: Vec<Json> = steps.iter().step_by(every).map(|s| Json::Array(vec![Json::from(s.step as i64), Json::from(s.loss as f64)])).collect();
    let val: Vec<Json> = evals.iter().map(|e| Json::Array(vec![Json::from(e.0 as i64), Json::from(e.1 as f64), Json::from(-1.0)])).collect();
    let mut r = crate::results::Record::new("train", model, label, metrics);
    r.detail = obj! { "loss" => Json::Array(curve), "val" => Json::Array(val), "recipe" => recipe.clone(), "extra" => extra };
    r
}

/// Hot-swaps a PEFT adapter folder into the loaded model (no reload); None removes adapters.
pub fn hot_swap(model: &Model, model_path: &Path, adapter: Option<&Path>) -> Result<usize> {
    match adapter {
        Some(dir) => {
            let ad = Adapter::load_peft(model, dir, lora::qk_permuted(model, model_path))?;
            ad.install(model);
            Ok(ad.slots.len())
        }
        None => {
            lora::uninstall();
            Ok(0)
        }
    }
}

/// The adapter that is hot-swapped into the Chat engine (its folder), for labels.
pub static ACTIVE: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Export: the base with the adapter merged in (`out/model.safetensors` + config and tokenizer
/// files copied), and optionally a GGUF of it (`out.gguf` with the given preset).
pub fn export(base: &Path, adapter: &Path, out: &Path, gguf: Option<&str>, progress: &dyn Fn(f64, &str)) -> Result<Json> {
    if base.extension().is_some_and(|e| e == "gguf") {
        bail!("Merging needs the Hugging Face (safetensors) base; this adapter was trained on a GGUF copy — export the adapter, or merge it into the original model's folder");
    }
    std::fs::create_dir_all(out)?;
    let mut j = modeldive_engine::weights::lora::merge(base, adapter, out, &|k, m| progress(k * if gguf.is_some() { 0.5 } else { 1.0 }, m))?;
    let folder = if base.is_dir() { base.to_path_buf() } else { base.parent().unwrap_or(Path::new(".")).to_path_buf() };
    for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "chat_template.jinja", "tokenizer.model"] {
        if folder.join(f).exists() {
            std::fs::copy(folder.join(f), out.join(f))?;
        }
    }
    j.insert("merged", out.to_string_lossy().to_string());
    crate::journal::exported("merge", &base.to_string_lossy(), &out.to_string_lossy(), "");
    if let Some(preset) = gguf {
        let file = modeldive_engine::weights::output::gguf_beside(out);
        let a = obj! { "input" => out.to_string_lossy().to_string(), "output" => file.to_string_lossy().to_string(), "preset" => preset };
        let q = modeldive_engine::weights::ops::run("quantize", &a, &|k, m| progress(0.5 + 0.5 * k, m))?;
        j.insert("gguf", q);
        crate::journal::exported("quantise", &out.to_string_lossy(), &file.to_string_lossy(), preset);
    }
    Ok(j)
}

#[cfg(test)]
mod tests {
    use super::*;
    use modeldive_engine::weights::st_write::{Decl, Dtype, StWriter};

    fn write(file: &Path, tensors: &[(&str, &[u64])]) {
        let decls = tensors.iter().map(|(n, s)| Decl::new(n, s, Dtype::F32)).collect();
        let mut w = StWriter::create(file, decls, &[]).unwrap();
        for (_, s) in tensors {
            w.tensor(&0.5f32.to_le_bytes().repeat(s.iter().product::<u64>() as usize)).unwrap();
        }
        w.finish().unwrap();
    }

    #[test]
    fn exports_with_versions_in_their_names_get_their_own_gguf() {
        let root = std::env::temp_dir().join(format!("modeldive-export-{}", std::process::id()));
        std::fs::remove_dir_all(&root).ok();
        let (base, adapter) = (root.join("base"), root.join("adapter"));
        std::fs::create_dir_all(&base).unwrap();
        std::fs::create_dir_all(&adapter).unwrap();
        let q = "model.layers.0.self_attn.q_proj";
        let (query, a, b) = (format!("{q}.weight"), format!("base_model.model.{q}.lora_A.weight"), format!("base_model.model.{q}.lora_B.weight"));
        write(&base.join("model.safetensors"), &[
            ("model.embed_tokens.weight", &[8, 32]),
            ("model.layers.0.input_layernorm.weight", &[32]),
            (&query, &[32, 32]),
            ("model.layers.0.self_attn.k_proj.weight", &[32, 32]),
            ("model.layers.0.self_attn.v_proj.weight", &[32, 32]),
            ("model.layers.0.self_attn.o_proj.weight", &[32, 32]),
            ("model.layers.0.post_attention_layernorm.weight", &[32]),
            ("model.layers.0.mlp.gate_proj.weight", &[64, 32]),
            ("model.layers.0.mlp.up_proj.weight", &[64, 32]),
            ("model.layers.0.mlp.down_proj.weight", &[32, 64]),
            ("model.norm.weight", &[32]),
        ]);
        let config = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":8,"max_position_embeddings":64,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
        std::fs::write(base.join("config.json"), config).unwrap();
        let tokenizer = r#"{"added_tokens":[],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7},"merges":[]}}"#;
        std::fs::write(base.join("tokenizer.json"), tokenizer).unwrap();
        write(&adapter.join("adapter_model.safetensors"), &[(&a, &[2, 32]), (&b, &[32, 2])]);
        std::fs::write(adapter.join("adapter_config.json"), r#"{"r":2,"lora_alpha":2,"peft_type":"LORA"}"#).unwrap();
        for name in ["Qwen2.5-0.5B", "Qwen2.5-1.5B"] {
            let out = root.join(name);
            export(&base, &adapter, &out, Some("F16"), &|_, _| {}).unwrap();
            assert!(out.join("model.safetensors").is_file() && root.join(format!("{name}.gguf")).is_file());
        }
        assert!(!root.join("Qwen2.gguf").exists() && !root.join("Qwen2.5-0.gguf").exists());
        // The base is not a place to export to.
        let before = std::fs::read(base.join("model.safetensors")).unwrap();
        assert!(export(&base, &adapter, &base, None, &|_, _| {}).is_err());
        assert!(std::fs::read(base.join("model.safetensors")).unwrap() == before);
        std::fs::remove_dir_all(&root).ok();
    }
}
