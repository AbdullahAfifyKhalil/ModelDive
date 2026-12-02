//! Build → Design: a model drawn as a chain of blocks from a declarative registry
//! (`assets/design/blocks.json` plus the user's own `<settings>/blocks/*.json`), checked for
//! shapes, counted (parameters, FLOPs, activation and cache memory), estimated per device and,
//! for language models, against a scaling law; then trained here (when every block maps to the
//! training engine), probed with short real runs, or exported as a ready-to-run project.
//!
//! A block definition is data: input dimension names (`["c","h","w"]`, `["...","d"]` for "any
//! leading dims, last is d", `["..."]` for any shape), output dimensions as formulas, default
//! parameters, helper variables, and formulas for weights, forward FLOPs per example,
//! activations kept for the backward pass, cache, plus checks with messages. See `expr` for the
//! formula language.

pub mod data;
pub mod estimate;
pub mod export;
pub mod expr;
pub mod probe;
pub mod tokenizer;

use modeldive_core::{obj, Json};

use expr::Vars;

/// The model families of the Build tab (registry `fam` ids), with what each trains on.
pub const FAMILIES: [(&str, &str); 14] = [
    ("llm", crate::lang::mark("Language models")),
    ("vision", crate::lang::mark("Vision")),
    ("generative", crate::lang::mark("Image, video and 3-D generation")),
    ("audio", crate::lang::mark("Audio and speech")),
    ("multimodal", crate::lang::mark("Multimodal")),
    ("sequence", crate::lang::mark("Sequences and time series")),
    ("embedding", crate::lang::mark("Embeddings and retrieval")),
    ("recsys", crate::lang::mark("Recommenders")),
    ("graph", crate::lang::mark("Graph neural networks")),
    ("tabular", crate::lang::mark("Tabular and classical ML")),
    ("rl", crate::lang::mark("Reinforcement learning")),
    ("science", crate::lang::mark("Scientific")),
    ("classical", crate::lang::mark("Probabilistic and classical NLP")),
    ("novel", crate::lang::mark("Spiking, KAN, liquid, hyper, energy")),
];

/// Per family: the data it reads, its objectives, the metrics to watch, the live view style the
/// Train view uses, and the export formats that make sense. English ids (shown as they are).
pub fn family_profile(fam: &str) -> Json {
    let (data, objectives, metrics, live, export): (&str, &[&str], &[&str], &str, &[&str]) = match fam {
        "llm" => ("text (pretraining, instruction, chat; tokenised)", &["causal_lm", "masked_lm", "seq2seq", "distillation", "dpo", "contrastive"], &["loss", "perplexity", "tokens/s", "benchmarks"], "text: loss, generations on fixed prompts, layer heat maps", &["safetensors (HF Llama)", "GGUF via Convert", "PyTorch project"]),
        "vision" => ("pictures with labels/boxes/masks; augmentation (crop, flip, colour)", &["classification", "detection", "segmentation", "keypoints", "depth", "ctc", "contrastive"], &["accuracy", "top-5", "mAP", "mIoU", "PCK", "AbsRel", "CER"], "classifier: confusion matrix, per-layer gradients", &["safetensors", "ONNX (from the PyTorch project)", "PyTorch project"]),
        "generative" => ("pictures / video frames / posed views; latents", &["diffusion", "flow_matching", "vae", "vqvae", "gan", "causal_lm", "volume_render"], &["loss", "FID (export)", "PSNR", "bits/dim"], "samples over training, loss", &["safetensors", "PyTorch project"]),
        "audio" => ("waveforms (resampled, mel features), transcripts, speaker labels", &["ctc", "transducer", "seq2seq", "classification", "regression", "gan", "causal_lm"], &["WER", "CER", "accuracy", "MOS proxy", "EER"], "loss, decoded samples", &["safetensors", "PyTorch project"]),
        "multimodal" => ("paired image-text / audio-text", &["contrastive", "causal_lm", "alignment"], &["recall@k", "zero-shot accuracy", "VQA accuracy"], "loss, similarity matrix", &["safetensors", "PyTorch project"]),
        "sequence" => ("time series windows (lookback, horizon), sequences with labels", &["regression", "classification", "reconstruction", "causal_lm"], &["MAE", "MSE", "MASE", "accuracy", "anomaly AUC"], "loss, forecast vs truth", &["safetensors", "ONNX", "PyTorch project"]),
        "embedding" => ("pairs / triplets / query-document with hard negatives", &["contrastive", "classification", "distillation"], &["recall@k", "nDCG@10", "MRR", "STS Spearman"], "loss, retrieval scores", &["safetensors", "PyTorch project"]),
        "recsys" => ("user-item interactions (ratings, clicks, sessions)", &["regression", "contrastive", "causal_lm", "bpr"], &["HR@10", "NDCG@10", "RMSE", "AUC"], "loss, hit rate", &["safetensors", "PyTorch project"]),
        "graph" => ("graphs: node features, edges, node/graph labels", &["node_classification", "classification", "regression", "link_prediction"], &["accuracy", "ROC-AUC", "MAE"], "loss, accuracy", &["safetensors", "PyTorch project"]),
        "tabular" => ("tables (numeric + categorical columns, label)", &["classification", "regression", "boosting", "bagging", "clustering"], &["accuracy", "AUC", "log loss", "RMSE", "silhouette"], "classifier: confusion matrix", &["safetensors", "ONNX", "PyTorch project"]),
        "rl" => ("environments (Gymnasium-style reset/step), offline trajectories", &["td", "ppo", "sac", "causal_lm"], &["episode return", "episode length", "value loss", "entropy"], "episode return over time", &["safetensors", "PyTorch project"]),
        "science" => ("sequences of residues/atoms, molecular graphs, PDE collocation points, gridded fields", &["masked_lm", "regression", "pde_residual"], &["MAE", "RMSE", "perplexity", "PDE residual"], "loss", &["safetensors", "PyTorch project"]),
        "classical" => ("token sequences, tags, small tables", &["crf", "counting", "em", "elbo"], &["accuracy", "F1", "perplexity", "log likelihood"], "log likelihood", &["JSON parameters", "PyTorch project"]),
        _ => ("depends on the model: images, sequences, tables", &["classification", "regression", "contrastive_divergence"], &["accuracy", "loss"], "loss", &["safetensors", "PyTorch project"]),
    };
    let list = |v: &[&str]| Json::Array(v.iter().map(|s| Json::from(*s)).collect());
    obj! { "family" => fam, "data" => data, "objectives" => list(objectives), "metrics" => list(metrics), "live_view" => live, "export" => list(export) }
}

#[derive(Debug, Clone)]
pub struct BlockDef {
    pub id: String,
    pub title: String,
    pub cat: String,
    pub fam: Vec<String>,
    pub paper: String,
    pub about: String,
    pub ins: Vec<String>,
    pub outs: Vec<String>,
    pub params: Vec<(String, f64)>,
    pub vars: Vec<(String, String)>,
    pub weights: String,
    pub active: Option<String>,
    pub flops: String,
    pub acts: Option<String>,
    pub cache: Option<String>,
    pub checks: Vec<(String, String)>,
    pub engine: Option<Json>,
    pub torch: String,
    /// "built-in" or the file it came from.
    pub source: String,
}

fn strs(j: Option<&Json>) -> Vec<String> {
    j.and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default()
}

impl BlockDef {
    pub fn from_json(j: &Json, source: &str) -> Result<BlockDef, String> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let id = s("id");
        if id.is_empty() {
            return Err("a block has no \"id\"".into());
        }
        let ins = strs(j.get("in"));
        let outs = strs(j.get("out"));
        if ins.is_empty() || outs.is_empty() {
            return Err(format!("block {id}: \"in\" and \"out\" are needed"));
        }
        let params = j.get("p").and_then(Json::as_object).map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect()).unwrap_or_default();
        let vars = j.get("v").and_then(Json::as_object).map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()).unwrap_or_default();
        let checks = j.get("chk").and_then(Json::as_array).map(|a| a.iter().filter_map(|c| Some((c.as_array()?.first()?.as_str()?.to_string(), c.as_array()?.get(1)?.as_str()?.to_string()))).collect()).unwrap_or_default();
        let opt = |k: &str| j.get(k).and_then(Json::as_str).map(String::from);
        let w = s("w");
        if w.is_empty() {
            return Err(format!("block {id}: \"w\" (weights) is needed"));
        }
        let d = BlockDef {
            title: if s("title").is_empty() { id.clone() } else { s("title") },
            id,
            cat: if s("cat").is_empty() { "Custom".into() } else { s("cat") },
            fam: strs(j.get("fam")),
            paper: s("paper"),
            about: s("about"),
            ins,
            outs,
            params,
            vars,
            weights: w,
            active: opt("wa"),
            flops: opt("f").unwrap_or_else(|| "2*weights*lead".into()),
            acts: opt("a"),
            cache: opt("kv"),
            checks,
            engine: j.get("eng").cloned(),
            torch: opt("torch").unwrap_or_default(),
            source: source.to_string(),
        };
        // Every formula must at least parse: evaluate with a lenient scope of 1s.
        let probe = |src: &str| expr::eval_with(src, &|_| Some(1.0)).map(|_| ()).map_err(|e| format!("block {}: {e}", d.id));
        for f in d.outs.iter().filter(|o| o.as_str() != "...").chain([&d.weights, &d.flops]).chain(d.vars.iter().map(|v| &v.1)).chain(d.checks.iter().map(|c| &c.0)) {
            probe(f)?;
        }
        Ok(d)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Inst {
    pub id: String,
    pub params: Vec<(String, f64)>,
    pub repeat: usize,
}

impl Inst {
    pub fn new(id: &str) -> Inst {
        Inst { id: id.to_string(), params: Vec::new(), repeat: 1 }
    }
    pub fn get(&self, k: &str) -> Option<f64> {
        self.params.iter().find(|p| p.0 == k).map(|p| p.1)
    }
    pub fn set(&mut self, k: &str, v: f64) {
        match self.params.iter_mut().find(|p| p.0 == k) {
            Some(p) => p.1 = v,
            None => self.params.push((k.to_string(), v)),
        }
    }
    pub fn to_json(&self) -> Json {
        obj! { "id" => self.id.as_str(), "params" => Json::Object(self.params.iter().map(|(k, v)| (k.clone(), num(*v))).collect()), "repeat" => self.repeat }
    }
    pub fn from_json(j: &Json) -> Option<Inst> {
        // Both {"id","params","repeat"} and the template form ["id", {params}, repeat].
        if let Some(a) = j.as_array() {
            let id = a.first()?.as_str()?.to_string();
            let params = a.get(1).and_then(Json::as_object).map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect()).unwrap_or_default();
            let repeat = a.get(2).and_then(Json::as_i64).unwrap_or(1).max(1) as usize;
            return Some(Inst { id, params, repeat });
        }
        let id = j.get("id")?.as_str()?.to_string();
        let params = j.get("params").and_then(Json::as_object).map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect()).unwrap_or_default();
        Some(Inst { id, params, repeat: j.get("repeat").and_then(Json::as_i64).unwrap_or(1).clamp(1, 100_000) as usize })
    }
}

/// A whole number stays an integer in JSON.
pub fn num(v: f64) -> Json {
    if v.fract() == 0.0 && v.abs() < 9e15 {
        Json::Int(v as i64)
    } else {
        Json::Float(v)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    pub name: String,
    pub family: String,
    pub objective: String,
    pub input: Vec<f64>,
    pub blocks: Vec<Inst>,
}

impl Default for Design {
    fn default() -> Self {
        Design { name: "untitled".into(), family: "llm".into(), objective: "causal_lm".into(), input: vec![128.0], blocks: Vec::new() }
    }
}

impl Design {
    pub fn to_json(&self) -> Json {
        obj! { "format" => "modeldive-design/1", "name" => self.name.as_str(), "family" => self.family.as_str(), "objective" => self.objective.as_str(),
               "input" => Json::Array(self.input.iter().map(|v| num(*v)).collect()), "blocks" => Json::Array(self.blocks.iter().map(Inst::to_json).collect()) }
    }
    pub fn from_json(j: &Json) -> Result<Design, String> {
        let blocks = j.get("blocks").and_then(Json::as_array).ok_or("a design needs \"blocks\"")?;
        let blocks: Vec<Inst> = blocks.iter().map(|b| Inst::from_json(b).ok_or_else(|| format!("a block entry is not understood: {}", b.to_compact()))).collect::<Result<_, _>>()?;
        let input: Vec<f64> = j.get("input").and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).collect()).unwrap_or_default();
        if input.is_empty() {
            return Err("a design needs an \"input\" shape".into());
        }
        let s = |k: &str, d: &str| j.get(k).and_then(Json::as_str).unwrap_or(d).to_string();
        Ok(Design { name: s("name", "untitled"), family: s("family", "llm"), objective: s("objective", "causal_lm"), input, blocks })
    }
    /// Tokens per example for language-like inputs (a 1-D input of token positions).
    pub fn tokens_per_example(&self) -> f64 {
        if self.input.len() == 1 && matches!(self.family.as_str(), "llm" | "multimodal" | "recsys" | "science" | "embedding" | "classical") {
            self.input[0]
        } else {
            1.0
        }
    }
    pub fn param(&self, block: usize, k: &str, reg: &Registry) -> Option<f64> {
        let b = self.blocks.get(block)?;
        b.get(k).or_else(|| reg.block(&b.id)?.params.iter().find(|p| p.0 == k).map(|p| p.1))
    }
}

#[derive(Debug, Clone)]
pub struct Template {
    pub id: String,
    pub fam: String,
    pub title: String,
    pub design: Design,
}

#[derive(Debug, Clone, Default)]
pub struct Registry {
    pub blocks: Vec<BlockDef>,
    pub templates: Vec<Template>,
    /// Problems in user block files (shown in the Blocks tab, never fatal).
    pub errors: Vec<String>,
}

const BLOCKS: &str = include_str!("../../assets/design/blocks.json");
const TEMPLATES: &str = include_str!("../../assets/design/templates.json");

/// Where the user's own block files live (`*.json`, same format as the built-in registry).
pub fn user_dir() -> std::path::PathBuf {
    crate::settings::dir().join("blocks")
}

impl Registry {
    pub fn builtin() -> Registry {
        let mut r = Registry::default();
        r.add_file(BLOCKS, "built-in");
        if let Ok(j) = Json::parse(TEMPLATES) {
            for t in j.get("templates").and_then(Json::as_array).unwrap_or(&[]) {
                let s = |k: &str| t.get(k).and_then(Json::as_str).unwrap_or("").to_string();
                let mut d = t.clone();
                d.insert("name", s("id"));
                d.insert("family", s("fam"));
                match Design::from_json(&d) {
                    Ok(design) => r.templates.push(Template { id: s("id"), fam: s("fam"), title: s("title"), design }),
                    Err(e) => r.errors.push(format!("template {}: {e}", s("id"))),
                }
            }
        }
        r
    }
    /// The built-in registry plus every block file in the user folder (later ids replace earlier).
    pub fn load() -> Registry {
        let mut r = Registry::builtin();
        if let Ok(rd) = std::fs::read_dir(user_dir()) {
            let mut files: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
            files.sort();
            for f in files {
                match std::fs::read_to_string(&f) {
                    Ok(t) => r.add_file(&t, &f.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()),
                    Err(e) => r.errors.push(format!("{}: {e}", f.display())),
                }
            }
        }
        r
    }
    pub fn add_file(&mut self, text: &str, source: &str) {
        let j = match Json::parse(text) {
            Ok(j) => j,
            Err(e) => {
                self.errors.push(format!("{source}: {e}"));
                return;
            }
        };
        let list: Vec<Json> = match j.get("blocks").and_then(Json::as_array) {
            Some(a) => a.to_vec(),
            None if j.get("id").is_some() => vec![j.clone()],
            None => {
                self.errors.push(format!("{source}: no \"blocks\" list"));
                return;
            }
        };
        for b in &list {
            match BlockDef::from_json(b, source) {
                Ok(d) => self.put(d),
                Err(e) => self.errors.push(format!("{source}: {e}")),
            }
        }
    }
    pub fn put(&mut self, d: BlockDef) {
        if let Some(old) = self.blocks.iter_mut().find(|b| b.id == d.id) {
            *old = d;
        } else {
            self.blocks.push(d);
        }
    }
    pub fn block(&self, id: &str) -> Option<&BlockDef> {
        self.blocks.iter().find(|b| b.id == id)
    }
    pub fn template(&self, id: &str) -> Option<&Template> {
        self.templates.iter().find(|t| t.id == id)
    }
    pub fn templates_of(&self, fam: &str) -> Vec<&Template> {
        self.templates.iter().filter(|t| t.fam == fam).collect()
    }
    pub fn blocks_of(&self, fam: &str) -> Vec<&BlockDef> {
        self.blocks.iter().filter(|b| b.fam.iter().any(|f| f == fam) || b.fam.is_empty()).collect()
    }
    /// The coverage table: every technique with its category, families and paper.
    pub fn coverage(&self) -> Json {
        Json::Array(
            self.blocks
                .iter()
                .map(|b| obj! { "id" => b.id.as_str(), "title" => b.title.as_str(), "category" => b.cat.as_str(), "families" => Json::Array(b.fam.iter().map(|f| Json::from(f.as_str())).collect()),
                                "paper" => b.paper.as_str(), "trains_here" => b.engine.is_some(), "pytorch_export" => !b.torch.is_empty() && !b.torch.starts_with("Todo("), "source" => b.source.as_str() })
                .collect(),
        )
    }
}

/// What one block does to the shape and what it costs (one repetition times `repeat`).
#[derive(Debug, Clone, Default)]
pub struct BlockReport {
    pub index: usize,
    pub id: String,
    pub title: String,
    pub repeat: usize,
    pub shape_in: Vec<f64>,
    pub shape_out: Vec<f64>,
    pub weights: f64,
    pub active: f64,
    pub flops: f64,
    pub acts: f64,
    pub cache: f64,
    pub error: Option<String>,
    /// The training engine's layers for this block (when it maps), already evaluated.
    pub engine: Option<Vec<Json>>,
    /// The PyTorch line for the export, with values filled in.
    pub torch: String,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub blocks: Vec<BlockReport>,
    pub params: f64,
    pub active_params: f64,
    /// Forward FLOPs per example.
    pub flops: f64,
    /// Activation values kept per example for the backward pass.
    pub acts: f64,
    /// Cache values per example at full context (KV cache, recurrent state).
    pub cache: f64,
    pub output: Vec<f64>,
    pub errors: Vec<String>,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }
    pub fn to_json(&self) -> Json {
        let shape = |s: &[f64]| Json::Array(s.iter().map(|v| num(*v)).collect());
        obj! {
            "params" => num(self.params), "active_params" => num(self.active_params), "forward_flops_per_example" => num(self.flops.round()),
            "activation_values_per_example" => num(self.acts.round()), "cache_values_per_example" => num(self.cache.round()), "output" => shape(&self.output),
            "errors" => Json::Array(self.errors.iter().map(|e| Json::from(e.as_str())).collect()),
            "blocks" => Json::Array(self.blocks.iter().map(|b| obj! { "index" => b.index, "id" => b.id.as_str(), "repeat" => b.repeat, "in" => shape(&b.shape_in), "out" => shape(&b.shape_out),
                "params" => num(b.weights * b.repeat as f64), "flops" => num((b.flops * b.repeat as f64).round()), "error" => b.error.clone().map_or(Json::Null, Json::from) }).collect()),
        }
    }
}

fn fmt_shape(s: &[f64]) -> String {
    format!("[{}]", s.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", "))
}

/// Runs one block once over `shape`: the scope of names, the output shape and the costs.
fn apply(def: &BlockDef, inst: &Inst, shape: &[f64]) -> Result<(Vars, Vec<f64>, [f64; 5]), String> {
    let mut v = Vars::new();
    for (k, d) in &def.params {
        v.insert(k.clone(), *d);
    }
    for (k, d) in &inst.params {
        if !def.params.iter().any(|p| &p.0 == k) {
            return Err(format!("has no parameter \"{k}\" (it has: {})", def.params.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", ")));
        }
        v.insert(k.clone(), *d);
    }
    let numel: f64 = shape.iter().product();
    v.insert("n".into(), numel);
    let lead_form = def.ins.first().is_some_and(|s| s == "...");
    if lead_form {
        let named = &def.ins[1..];
        if shape.len() < named.len() {
            return Err(format!("expects at least {} dimensions, gets {}", named.len(), fmt_shape(shape)));
        }
        let lead_n = shape.len() - named.len();
        for (i, name) in named.iter().enumerate() {
            v.insert(name.clone(), shape[lead_n + i]);
        }
        v.insert("lead".into(), shape[..lead_n].iter().product());
        if named.is_empty() {
            v.insert("d".into(), *shape.last().unwrap_or(&1.0));
            v.insert("lead".into(), numel / shape.last().copied().unwrap_or(1.0).max(1.0));
        }
    } else {
        if shape.len() != def.ins.len() {
            return Err(format!("expects [{}] but gets {}", def.ins.join(", "), fmt_shape(shape)));
        }
        for (name, d) in def.ins.iter().zip(shape) {
            v.insert(name.clone(), *d);
        }
        v.insert("lead".into(), 1.0);
    }
    for (k, src) in &def.vars {
        let x = expr::eval(src, &v)?;
        v.insert(k.clone(), x);
    }
    let mut out = Vec::new();
    if def.outs.first().is_some_and(|s| s == "...") {
        let lead_n = if lead_form { shape.len() + 1 - def.ins.len() } else { shape.len() };
        out.extend_from_slice(&shape[..lead_n]);
        if def.outs.len() == 1 {
            out = shape.to_vec();
        }
    }
    for o in def.outs.iter().filter(|o| o.as_str() != "...") {
        out.push(expr::eval(o, &v)?);
    }
    for (i, d) in out.iter_mut().enumerate() {
        if (*d - d.round()).abs() > 1e-6 || d.round() < 1.0 {
            return Err(format!("output dimension {i} would be {d} (not a whole positive size) from {}", fmt_shape(shape)));
        }
        *d = d.round();
    }
    for (i, d) in out.iter().enumerate() {
        v.insert(format!("o{i}"), *d);
    }
    let onumel: f64 = out.iter().product();
    v.insert("onumel".into(), onumel);
    for (c, msg) in &def.checks {
        if expr::eval(c, &v)? == 0.0 {
            return Err(msg.clone());
        }
    }
    let w = expr::eval(&def.weights, &v)?;
    v.insert("weights".into(), w);
    let wa = def.active.as_deref().map(|s| expr::eval(s, &v)).transpose()?.unwrap_or(w);
    let f = expr::eval(&def.flops, &v)?;
    let a = def.acts.as_deref().map(|s| expr::eval(s, &v)).transpose()?.unwrap_or(onumel * 2.0);
    let kv = def.cache.as_deref().map(|s| expr::eval(s, &v)).transpose()?.unwrap_or(0.0);
    Ok((v, out, [w, wa, f, a, kv]))
}

/// Fills `{name}` in a template from the scope (`{name_py}` gives True/False).
pub fn fill(template: &str, v: &Vars) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(a) = rest.find('{') {
        out.push_str(&rest[..a]);
        let Some(b) = rest[a..].find('}') else {
            out.push_str(&rest[a..]);
            return out;
        };
        let key = &rest[a + 1..a + b];
        let (name, py) = key.strip_suffix("_py").map_or((key, false), |k| (k, true));
        match v.get(name) {
            Some(x) if py => out.push_str(if *x != 0.0 { "True" } else { "False" }),
            Some(x) if x.fract() == 0.0 => out.push_str(&format!("{}", *x as i64)),
            Some(x) => out.push_str(&format!("{x}")),
            None => out.push_str(&rest[a..a + b + 1]),
        }
        rest = &rest[a + b + 1..];
    }
    out.push_str(rest);
    out
}

fn engine_layer(spec: &Json, v: &Vars) -> Option<Json> {
    let mut o = Json::object();
    for (k, val) in spec.as_object()? {
        match val {
            Json::Str(s) if k != "type" => {
                let x = expr::eval(s, v).ok()?;
                if k == "bias" {
                    o.insert(k.as_str(), x != 0.0);
                } else if k == "p" {
                    o.insert(k.as_str(), x);
                } else {
                    o.insert(k.as_str(), num(x));
                }
            }
            Json::Int(i) if k == "bias" => o.insert(k.as_str(), *i != 0),
            other => o.insert(k.as_str(), other.clone()),
        }
    }
    Some(o)
}

/// Checks and counts a design.
pub fn evaluate(design: &Design, reg: &Registry) -> Report {
    let mut r = Report::default();
    let mut shape = design.input.clone();
    if shape.iter().any(|d| *d < 1.0 || d.fract() != 0.0) {
        r.errors.push(format!("the input shape {} must be whole positive sizes", fmt_shape(&shape)));
        return r;
    }
    for (i, inst) in design.blocks.iter().enumerate() {
        let mut br = BlockReport { index: i, id: inst.id.clone(), repeat: inst.repeat.max(1), shape_in: shape.clone(), ..Default::default() };
        let Some(def) = reg.block(&inst.id) else {
            let msg = format!("Block {} ({}): there is no such block in the registry", i + 1, inst.id);
            br.error = Some(msg.clone());
            r.errors.push(msg);
            r.blocks.push(br);
            continue;
        };
        br.title = def.title.clone();
        let mut first = true;
        for rep in 0..br.repeat {
            match apply(def, inst, &shape) {
                Ok((v, out, [w, wa, f, a, kv])) => {
                    if first {
                        br.weights = w;
                        br.active = wa;
                        br.flops = f;
                        br.acts = a;
                        br.cache = kv;
                        br.engine = def.engine.as_ref().and_then(|e| engine_layer(e, &v)).map(|l| vec![l]);
                        br.torch = fill(&def.torch, &v);
                        first = false;
                    }
                    if rep > 0 && out != shape {
                        // Repeats must keep the shape; otherwise costs differ per repetition.
                        let msg = format!("Block {} ({}): repeated {}×, but it changes the shape {} → {}; repeat only shape-keeping blocks", i + 1, def.title, br.repeat, fmt_shape(&shape), fmt_shape(&out));
                        br.error = Some(msg.clone());
                        r.errors.push(msg);
                        break;
                    }
                    shape = out;
                }
                Err(e) => {
                    let msg = format!("Block {} ({}): {e}", i + 1, def.title);
                    br.error = Some(msg.clone());
                    r.errors.push(msg);
                    break;
                }
            }
        }
        br.shape_out = shape.clone();
        let k = br.repeat as f64;
        r.params += br.weights * k;
        r.active_params += br.active * k;
        r.flops += br.flops * k;
        r.acts += br.acts * k;
        r.cache += br.cache * k;
        r.blocks.push(br);
        if r.errors.len() > 20 {
            break;
        }
    }
    r.output = shape;
    r
}

/// The trainer spec for the in-app training engine, when the design maps onto it: a Llama-style
/// decoder config, or a stack of engine layers.
pub fn engine_spec(design: &Design, reg: &Registry, report: &Report) -> Result<Json, String> {
    if !report.ok() {
        return Err(report.errors[0].clone());
    }
    if let Some(c) = llama_config(design, reg) {
        return Ok(obj! { "decoder" => c });
    }
    let mut layers = Vec::new();
    for b in &report.blocks {
        for _ in 0..b.repeat {
            match &b.engine {
                Some(l) => layers.extend(l.iter().cloned()),
                None => return Err(format!("Block {} ({}) cannot be trained in the app yet; export the project to train it with PyTorch.", b.index + 1, b.title)),
            }
        }
    }
    Ok(obj! { "input" => Json::Array(design.input.iter().map(|v| num(*v)).collect()), "layers" => Json::Array(layers) })
}

/// A Hugging Face Llama `config.json` when the design is exactly embedding → identical
/// SwiGLU/RoPE/RMSNorm decoder layers → RMSNorm → LM head.
pub fn llama_config(design: &Design, reg: &Registry) -> Option<Json> {
    let b = &design.blocks;
    if b.len() < 4 || b[0].id != "embedding" || b[b.len() - 2].id != "rmsnorm" || b[b.len() - 1].id != "lm_head" {
        return None;
    }
    let mid = &b[1..b.len() - 2];
    if mid.is_empty() || mid.iter().any(|m| m.id != "decoder_layer" || m.params != mid[0].params) {
        return None;
    }
    let p = |i: usize, k: &str| design.param(i, k, reg).unwrap_or(0.0);
    let (vocab, dim) = (p(0, "vocab"), p(0, "dim"));
    if p(0, "segments") != 0.0 || p(b.len() - 1, "vocab") != vocab {
        return None;
    }
    for (k, want) in [("glu", 1.0), ("experts", 1.0), ("window", 0.0), ("diff", 0.0), ("rope", 1.0), ("normw", 1.0), ("shared", 0.0)] {
        if p(1, k) != want {
            return None;
        }
    }
    let heads = p(1, "heads");
    let hd = if p(1, "head_dim") > 0.0 { p(1, "head_dim") } else { dim / heads };
    let layers: usize = mid.iter().map(|m| m.repeat).sum();
    Some(obj! {
        "architectures" => Json::Array(vec![Json::from("LlamaForCausalLM")]), "model_type" => "llama", "vocab_size" => num(vocab), "hidden_size" => num(dim),
        "num_hidden_layers" => layers, "num_attention_heads" => num(heads), "num_key_value_heads" => num(if p(1, "kv_heads") > 0.0 { p(1, "kv_heads") } else { heads }), "head_dim" => num(hd),
        "intermediate_size" => num(p(1, "ff")), "max_position_embeddings" => num(design.input[0]), "rope_theta" => 10000.0, "rms_norm_eps" => 1e-6,
        "tie_word_embeddings" => p(b.len() - 1, "tied") != 0.0, "attention_bias" => p(1, "bias") != 0.0, "hidden_act" => "silu", "torch_dtype" => "float32",
    })
}

/// A design from an opened model's `config.json` (start from any opened model's architecture).
/// Covers the decoder-only transformer families; others return None.
pub fn from_hf_config(c: &Json) -> Option<Design> {
    let u = |k: &str| c.get(k).and_then(Json::as_f64);
    let mt = c.get("model_type").and_then(Json::as_str).unwrap_or("");
    let d = u("hidden_size").or_else(|| u("n_embd"))?;
    let layers = u("num_hidden_layers").or_else(|| u("n_layer"))?;
    let heads = u("num_attention_heads").or_else(|| u("n_head"))?;
    let vocab = u("vocab_size")?;
    let ctx = u("max_position_embeddings").or_else(|| u("n_positions")).unwrap_or(2048.0).min(1_048_576.0);
    let gpt2 = mt == "gpt2";
    let mut layer = Inst::new("decoder_layer");
    layer.repeat = layers as usize;
    layer.set("heads", heads);
    layer.set("kv_heads", u("num_key_value_heads").unwrap_or(heads));
    if let Some(hd) = u("head_dim") {
        if (hd - d / heads).abs() > 0.5 {
            layer.set("head_dim", hd);
        }
    }
    layer.set("ff", u("intermediate_size").or_else(|| u("n_inner")).unwrap_or(4.0 * d));
    if let Some(w) = u("sliding_window").filter(|w| *w > 0.0 && c.get("use_sliding_window").and_then(Json::as_bool) != Some(false) && mt == "mistral") {
        layer.set("window", w);
    }
    if let Some(e) = u("num_local_experts").or_else(|| u("num_experts")).filter(|e| *e > 1.0) {
        layer.set("experts", e);
        layer.set("top_k", u("num_experts_per_tok").unwrap_or(2.0));
        if let Some(mf) = u("moe_intermediate_size") {
            layer.set("ff", mf);
        }
    }
    if mt == "qwen2" || c.get("attention_bias").and_then(Json::as_bool) == Some(true) {
        layer.set("bias", 1.0);
    }
    let mut blocks = vec![{
        let mut e = Inst::new("embedding");
        e.set("vocab", vocab);
        e.set("dim", d);
        e
    }];
    if gpt2 || mt == "phi" {
        layer.set("glu", 0.0);
        layer.set("normw", 2.0);
        layer.set("bias", 1.0);
        if gpt2 {
            layer.set("rope", 0.0);
            layer.set("ff", u("n_inner").unwrap_or(4.0 * d));
            let mut p = Inst::new("pos_absolute");
            p.set("max_pos", ctx);
            blocks.push(p);
        }
    }
    blocks.push(layer);
    blocks.push(Inst::new(if gpt2 || mt == "phi" { "layernorm" } else { "rmsnorm" }));
    let mut head = Inst::new("lm_head");
    head.set("vocab", vocab);
    head.set("tied", if c.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(gpt2) { 1.0 } else { 0.0 });
    blocks.push(head);
    Some(Design { name: format!("{mt}-from-config"), family: "llm".into(), objective: "causal_lm".into(), input: vec![ctx.min(4096.0)], blocks })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(id: &str) -> f64 {
        let reg = Registry::builtin();
        let t = reg.template(id).unwrap_or_else(|| panic!("template {id}"));
        let r = evaluate(&t.design, &reg);
        assert!(r.ok(), "{id}: {:?}", r.errors);
        r.params
    }

    #[test]
    fn registry_loads_cleanly() {
        let reg = Registry::builtin();
        assert!(reg.errors.is_empty(), "{:?}", reg.errors);
        assert!(reg.blocks.len() >= 90, "{} blocks", reg.blocks.len());
        for (fam, _) in FAMILIES {
            assert!(!reg.templates_of(fam).is_empty(), "no template for {fam}");
        }
        // Every template checks out.
        for t in &reg.templates {
            let r = evaluate(&t.design, &reg);
            assert!(r.ok(), "{}: {:?}", t.id, r.errors);
            assert!(r.params > 0.0, "{} has no parameters", t.id);
        }
    }

    #[test]
    fn parameter_counts_match_the_published_models() {
        // Exact counts from the reference implementations (HF transformers / torchvision).
        assert_eq!(params("gpt2"), 124_439_808.0);
        assert_eq!(params("llama2_7b"), 6_738_415_616.0);
        assert_eq!(params("bert_base"), 109_482_240.0);
        assert_eq!(params("vit_b16"), 86_567_656.0);
        assert_eq!(params("resnet18"), 11_689_512.0);
        assert_eq!(params("qwen25_05b"), 494_032_768.0 - 24.0 * (896.0 + 2.0 * 128.0));
        // Mixtral: 46.7B total, ~12.9B active.
        let reg = Registry::builtin();
        let r = evaluate(&reg.template("mixtral").unwrap().design, &reg);
        assert!((r.params / 1e9 - 46.70).abs() < 0.05, "{}", r.params);
        assert!((r.active_params / 1e9 - 12.88).abs() < 0.05, "{}", r.active_params);
    }

    #[test]
    fn shape_errors_are_clear() {
        let reg = Registry::builtin();
        let mut d = reg.template("mnist_cnn").unwrap().design.clone();
        d.blocks.insert(0, Inst::new("lstm"));
        let r = evaluate(&d, &reg);
        assert!(r.errors[0].contains("Block 1 (LSTM): expects [t, d] but gets [1, 28, 28]"), "{:?}", r.errors);
        let mut d = reg.template("gpt2").unwrap().design.clone();
        d.blocks[2].set("heads", 7.0);
        d.blocks[2].set("kv_heads", 7.0);
        let r = evaluate(&d, &reg);
        assert!(r.errors[0].contains("must divide by the number of heads"), "{:?}", r.errors);
        let mut d = reg.template("gpt2").unwrap().design.clone();
        d.input = vec![2048.0];
        assert!(evaluate(&d, &reg).errors[0].contains("longer than the position table"));
        let mut d = reg.template("mnist_cnn").unwrap().design.clone();
        d.blocks[0].repeat = 2;
        d.blocks[0].set("stride", 2.0);
        assert!(evaluate(&d, &reg).errors[0].contains("changes the shape"));
    }

    #[test]
    fn engine_specs_for_trainable_designs() {
        let reg = Registry::builtin();
        let d = &reg.template("tiny_llm").unwrap().design;
        let s = engine_spec(d, &reg, &evaluate(d, &reg)).unwrap();
        assert_eq!(s.at(&["decoder", "num_key_value_heads"]).and_then(Json::as_i64), Some(2));
        let d = &reg.template("mnist_cnn").unwrap().design;
        let s = engine_spec(d, &reg, &evaluate(d, &reg)).unwrap();
        let layers = s.get("layers").and_then(Json::as_array).unwrap();
        assert_eq!(layers.len(), 10);
        assert_eq!(layers[7].get("in").and_then(Json::as_i64), Some(64 * 7 * 7));
        // The engine builds it.
        let mut p = modeldive_engine::train::params::Params::default();
        let mut rng = modeldive_engine::train::params::Rng::new(0);
        assert!(modeldive_engine::train::run::Net::from_spec(&s, &mut p, &mut rng).is_ok());
        let d = &reg.template("vit_b16").unwrap().design;
        assert!(engine_spec(d, &reg, &evaluate(d, &reg)).unwrap_err().contains("export the project"));
    }

    #[test]
    fn user_blocks_and_hf_configs() {
        let mut reg = Registry::builtin();
        reg.add_file(r#"{"id":"my_gate","title":"My gate","in":["...","d"],"out":["...","d"],"w":"2*d","p":{}}"#, "mine.json");
        reg.add_file(r#"{"id":"broken","in":["x"],"out":["x +"],"w":"1"}"#, "bad.json");
        assert!(reg.block("my_gate").is_some());
        assert_eq!(reg.errors.len(), 1);
        let c = Json::parse(r#"{"model_type":"llama","hidden_size":2048,"num_hidden_layers":16,"num_attention_heads":32,"num_key_value_heads":8,"intermediate_size":8192,"vocab_size":128256,"max_position_embeddings":131072,"tie_word_embeddings":true}"#).unwrap();
        let d = from_hf_config(&c).unwrap();
        let r = evaluate(&d, &reg);
        assert_eq!(r.params, 1_235_814_400.0);
        assert!(llama_config(&d, &reg).is_some());
    }
}
