//! The paradigm registry: which family of model a repository or file holds, from evidence.
//!
//! Evidence is whatever small files and headers are at hand (config.json, model_index.json,
//! modules.json, adapter_config.json, Hub card fields, GGUF metadata, an ONNX operator census,
//! tensor names). Each clue votes for a family with a weight; the family with the most support
//! wins and the agreeing clues give the confidence. Nothing here reads weights or the network,
//! so it works the same for a local folder and for a remote repository.

mod families;
pub mod tables;

use modeldive_core::Json;

pub use families::FAMILIES;

/// Whether ModelDive can run a family today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Run {
    /// Runs: the note says with what.
    Yes(&'static str),
    /// Runs in some formats or variants only; the note says which.
    Partly(&'static str),
    /// Can be opened and inspected; no runner is built yet.
    InspectOnly,
}

/// One family of models.
#[derive(Debug)]
pub struct Family {
    pub id: &'static str,
    /// Display name (English; the studio translates it).
    pub name: &'static str,
    /// One short sentence (English; the studio translates it).
    pub description: &'static str,
    /// Views (English names) that apply beyond the model pages every family has.
    pub views: &'static [&'static str],
    pub run: Run,
    /// Glossary term ids that explain the family.
    pub terms: &'static [&'static str],
    /// What it was checked on with real files, empty when only fixtures.
    pub tested: &'static str,
}

impl Family {
    pub fn runnable(&self) -> bool {
        !matches!(self.run, Run::InspectOnly)
    }
}

/// Families of attention-free language models (State view, conveyor Live style).
pub fn recurrent(id: &str) -> bool {
    matches!(id, "mamba" | "rwkv")
}

/// The family with this id (the registry's "unknown" for ids not in it).
pub fn by_id(id: &str) -> &'static Family {
    FAMILIES.iter().find(|f| f.id == id).unwrap_or_else(|| unknown())
}

pub fn unknown() -> &'static Family {
    // The last entry is always "unknown" (checked by a test).
    &FAMILIES[FAMILIES.len() - 1]
}

/// Everything known about a model before reading its weights. Empty fields are fine.
#[derive(Debug, Clone, Default)]
pub struct Evidence {
    /// config.json (transformers, timm, diffusers component, ...).
    pub config: Json,
    /// model_index.json (a diffusers pipeline).
    pub model_index: Json,
    /// modules.json (sentence-transformers).
    pub modules: Json,
    /// adapter_config.json (PEFT).
    pub adapter: Json,
    /// From the Hub's model API.
    pub pipeline_tag: Option<String>,
    pub library: Option<String>,
    pub tags: Vec<String>,
    /// GGUF metadata (`general.architecture`, `<arch>.expert_count`, ...).
    pub gguf: Json,
    /// ONNX operator census: (op, count).
    pub onnx_ops: Vec<(String, usize)>,
    /// Tensor names (a sample is enough).
    pub tensor_names: Vec<String>,
    /// File names in the repository or folder (relative).
    pub files: Vec<String>,
    /// A CTranslate2 model's spec ("WhisperSpec", "TransformerSpec", ...).
    pub ct2_spec: Option<String>,
    /// A network trained in ModelDive: its family, and what it was trained for.
    pub trained: Option<(&'static str, String)>,
}

/// One piece of evidence and what it pointed to.
#[derive(Debug, Clone, PartialEq)]
pub struct Clue {
    /// Where it came from: "config.json model_type", "Hub pipeline tag", "tensor names", ...
    pub source: &'static str,
    pub value: String,
    pub family: &'static str,
    pub weight: f32,
}

/// The registry's verdict.
#[derive(Debug, Clone)]
pub struct Match {
    pub family: &'static Family,
    /// 0..1: how strongly the evidence agrees.
    pub confidence: f32,
    /// The clues that support the family, strongest first.
    pub evidence: Vec<Clue>,
    /// Clues that pointed elsewhere.
    pub against: Vec<Clue>,
}

impl Match {
    pub fn to_json(&self) -> Json {
        let clue = |c: &Clue| modeldive_core::obj! { "source" => c.source, "value" => c.value.clone(), "family" => c.family, "weight" => c.weight as f64 };
        modeldive_core::obj! {
            "id" => self.family.id,
            "name" => self.family.name,
            "description" => self.family.description,
            "runnable" => self.family.runnable(),
            "confidence" => self.confidence as f64,
            "evidence" => Json::Array(self.evidence.iter().map(clue).collect()),
            "against" => Json::Array(self.against.iter().map(clue).collect()),
        }
    }
}

fn s(j: &Json, k: &str) -> Option<String> {
    j.get(k).and_then(Json::as_str).map(str::to_string)
}

fn clue(source: &'static str, value: impl Into<String>, family: &'static str, weight: f32) -> Clue {
    Clue { source, value: value.into(), family, weight }
}

/// All clues the evidence gives, before voting.
pub fn clues(e: &Evidence) -> Vec<Clue> {
    let mut out = Vec::new();

    // PEFT adapters are add-ons whatever their base model is.
    if let Some(kind) = s(&e.adapter, "peft_type") {
        let base = s(&e.adapter, "base_model_name_or_path").unwrap_or_default();
        out.push(clue("adapter_config.json peft_type", if base.is_empty() { kind } else { format!("{kind} for {base}") }, "adapter", 3.0));
    }

    // The file says which layers it was built from: nothing is guessed.
    if let Some((family, what)) = &e.trained {
        out.push(clue("trained in ModelDive", what.clone(), family, 4.0));
    }

    // A diffusers pipeline.
    if let Some(class) = s(&e.model_index, "_class_name") {
        out.push(clue("model_index.json _class_name", class.clone(), tables::diffusers_family(&class), 2.5));
    }

    // sentence-transformers.
    let st_modules = e.modules.as_array().map(|m| m.iter().filter_map(|x| s(x, "type")).collect::<Vec<_>>()).unwrap_or_default();
    if st_modules.iter().any(|t| t.starts_with("sentence_transformers")) {
        out.push(clue("modules.json", st_modules.join(", "), "embedding", 2.0));
    }

    let c = &e.config;
    // A diffusers component on its own (a UNet, a VAE, a transformer).
    if let Some(class) = s(c, "_class_name") {
        out.push(clue("config.json _class_name", class.clone(), tables::diffusers_family(&class), 2.0));
    }
    // timm and open_clip configs.
    if c.get("pretrained_cfg").is_some() || (c.get("architecture").is_some() && c.get("num_classes").is_some()) {
        let arch = s(c, "architecture").unwrap_or_default();
        out.push(clue("config.json architecture (timm)", arch.clone(), tables::timm_family(&arch), 2.0));
    }
    if c.get("model_cfg").and_then(|m| m.get("vision_cfg")).is_some() {
        out.push(clue("open_clip config", "model_cfg.vision_cfg", "clip", 2.0));
    }

    if let Some(mt) = s(c, "model_type") {
        match tables::model_type_family(&mt) {
            Some(f) => out.push(clue("config.json model_type", mt.clone(), f, 2.0)),
            None => {
                // An unknown type that still has a vision tower and a language model is a VLM.
                if c.get("vision_config").is_some() && c.get("text_config").is_some() {
                    out.push(clue("config.json vision_config + text_config", mt.clone(), "vlm", 1.2));
                }
            }
        }
    }
    let archs: Vec<String> = c.get("architectures").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_str).map(str::to_string).collect();
    for a in &archs {
        if let Some(f) = tables::architecture_family(a, c) {
            out.push(clue("config.json architectures", a.clone(), f, 1.0));
        }
    }
    // Experts make a language model a mixture of experts.
    let experts = ["num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts", "num_experts_per_tok"]
        .iter()
        .filter_map(|k| c.get(k).or_else(|| c.get("text_config").and_then(|t| t.get(k))).and_then(Json::as_i64))
        .max()
        .unwrap_or(0);
    let typed = out.iter().find(|x| x.source == "config.json model_type").map(|x| x.family);
    if experts > 1 && matches!(typed, None | Some("causal-lm")) && out.iter().any(|x| x.family == "causal-lm") {
        out.push(clue("config.json experts", experts.to_string(), "moe-lm", 2.5));
    }
    // A sequence classifier published for sentence-transformers is a cross-encoder.
    let st = e.library.as_deref() == Some("sentence-transformers") || e.tags.iter().any(|t| t == "sentence-transformers");
    if st && st_modules.is_empty() && archs.iter().any(|a| a.ends_with("ForSequenceClassification")) {
        out.push(clue("config.json architectures + sentence-transformers", "sequence classifier", "reranker", 3.5));
    }
    if c.get("sentence_transformers").is_some() {
        out.push(clue("config.json sentence_transformers", "cross-encoder settings", "reranker", 2.5));
    }

    // CTranslate2 converted models.
    if let Some(spec) = &e.ct2_spec {
        let f = match spec.as_str() {
            "WhisperSpec" => "asr",
            "TransformerDecoderSpec" | "TransformerDecoderModelSpec" => "causal-lm",
            "TransformerEncoderSpec" | "TransformerEncoderModelSpec" => "encoder",
            _ => "enc-dec",
        };
        out.push(clue("CTranslate2 spec", spec.clone(), f, 2.0));
    }

    // GGUF metadata.
    if let Some(arch) = s(&e.gguf, "general.architecture") {
        let expert_count = e.gguf.get(&format!("{arch}.expert_count")).and_then(Json::as_i64).unwrap_or(0);
        let f = if expert_count > 1 { "moe-lm" } else { tables::gguf_family(&arch) };
        out.push(clue("GGUF general.architecture", arch, f, 2.0));
    }

    // Hub card fields.
    if let Some(tag) = &e.pipeline_tag {
        if let Some(f) = tables::pipeline_family(tag) {
            out.push(clue("Hub pipeline tag", tag.clone(), f, 0.8));
        }
    }
    if let Some(lib) = &e.library {
        if let Some(f) = tables::library_family(lib) {
            out.push(clue("Hub library", lib.clone(), f, 1.5));
        }
    }
    for t in &e.tags {
        if let Some(class) = t.strip_prefix("diffusers:") {
            out.push(clue("Hub tags", t.clone(), tables::diffusers_family(class), 1.5));
        } else if let Some(f) = tables::tag_family(t) {
            out.push(clue("Hub tags", t.clone(), f, 0.6));
        }
    }

    // Files that only some ecosystems write.
    for f in &e.files {
        let name = f.rsplit('/').next().unwrap_or(f).to_lowercase();
        if let Some(fam) = tables::file_family(&name) {
            out.push(clue("files", f.clone(), fam, 0.8));
        }
    }

    // ONNX operators.
    if !e.onnx_ops.is_empty() {
        if let Some((f, why)) = tables::onnx_family(&e.onnx_ops) {
            out.push(clue("ONNX operators", why, f, 0.7));
        }
    }

    // Tensor names.
    if let Some((f, why)) = tables::tensor_family(&e.tensor_names) {
        out.push(clue("tensor names", why, f, 0.9));
    }
    out
}

/// Some families refine others: a vote for the specific one also counts for its parent.
fn refines(specific: &str, general: &str) -> bool {
    matches!(
        (specific, general),
        ("moe-lm", "causal-lm")
            | ("translation" | "asr", "enc-dec")
            | ("reranker", "encoder")
            | ("embedding", "encoder")
            | ("sd1" | "sdxl" | "sd3" | "flux" | "dit-image" | "video-diffusion", "diffusion-other")
            | ("hybrid-ssm", "causal-lm")
            | ("mamba" | "rwkv" | "xlstm", "causal-lm")
            | ("clip", "vision-encoder")
            | ("cnn-vision", "network")
            | ("rnn" | "mlp" | "autoencoder", "network")
            | ("vlm", "causal-lm")
    )
}

/// Decide the family from the evidence.
pub fn detect_from(e: &Evidence) -> Match {
    let mut all = clues(e);
    all.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    if all.is_empty() {
        return Match { family: unknown(), confidence: 0.0, evidence: Vec::new(), against: Vec::new() };
    }
    // An adapter is an adapter, whatever the rest says.
    let mut best: (&str, f32) = ("unknown", -1.0);
    let mut ids: Vec<&'static str> = all.iter().map(|c| c.family).collect();
    ids.dedup();
    for &id in &ids {
        let score: f32 = all.iter().filter(|c| c.family == id || refines(id, c.family)).map(|c| c.weight).sum::<f32>()
            + if id == "adapter" { 10.0 } else { 0.0 };
        // A more specific family wins ties against the one it refines.
        if score > best.1 || (score == best.1 && refines(id, best.0)) {
            best = (id, score);
        }
    }
    let family = by_id(best.0);
    let (evidence, against): (Vec<Clue>, Vec<Clue>) = all.into_iter().partition(|c| c.family == family.id || refines(family.id, c.family));
    let support: f32 = evidence.iter().map(|c| c.weight).sum();
    let contra: f32 = against.iter().map(|c| c.weight).sum();
    // Saturating support, reduced by contradicting clues.
    let confidence = ((1.0 - (-support / 1.6).exp()) * support / (support + contra * 0.7)).clamp(0.0, 0.99);
    Match { family, confidence, evidence, against }
}

/// Collect evidence from a local folder (and the file opened in it).
pub fn evidence_from_folder(folder: &std::path::Path) -> Evidence {
    let json = |name: &str| -> Json {
        let p = folder.join(name);
        let ok = std::fs::metadata(&p).map(|m| m.is_file() && m.len() < 8 << 20).unwrap_or(false);
        if !ok {
            return Json::object();
        }
        std::fs::read_to_string(&p).ok().and_then(|t| Json::parse(&t).ok()).unwrap_or_default()
    };
    let mut files = Vec::new();
    if let Ok(rd) = std::fs::read_dir(folder) {
        for entry in rd.flatten().take(500) {
            files.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    files.sort();
    let readme = std::fs::read_to_string(folder.join("README.md")).unwrap_or_default();
    let (pipeline_tag, library, tags) = card_fields(&readme);
    Evidence {
        config: json("config.json"),
        model_index: json("model_index.json"),
        modules: json("modules.json"),
        adapter: json("adapter_config.json"),
        pipeline_tag,
        library,
        tags,
        files,
        ..Evidence::default()
    }
}

/// Evidence for a model file or folder. When a single file is opened, other standalone model files
/// in the same folder (a Keras file beside tree models, say) are not evidence about it: only the
/// opened file and the folder's repo-layout files (config.json, model_index.json, …) count.
pub fn evidence_for_path(path: &std::path::Path) -> Evidence {
    let folder = if path.is_dir() { path.to_path_buf() } else { path.parent().map(std::path::Path::to_path_buf).unwrap_or_default() };
    let mut e = evidence_from_folder(&folder);
    if path.is_file() {
        let own = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        e.files.retain(|f| f == &own || !is_standalone_model_file(f));
        if !e.files.contains(&own) {
            e.files.push(own);
        }
    }
    e
}

/// A file that is a whole model by itself (as opposed to one piece of a repo layout).
fn is_standalone_model_file(name: &str) -> bool {
    let n = name.to_lowercase();
    let ext = n.rsplit('.').next().unwrap_or("");
    let layout = matches!(n.as_str(), "adapter_model.safetensors" | "adapter_model.bin" | "open_clip_pytorch_model.bin" | "open_clip_model.safetensors");
    !layout
        && (n == "skops.pkl"
            || matches!(ext, "joblib" | "skops" | "cbm" | "ubj" | "pmml" | "pt" | "pth" | "onnx" | "keras" | "h5" | "hdf5" | "tflite" | "mlmodel" | "pkl" | "pickle" | "gguf" | "pdmodel" | "pdparams" | "caffemodel" | "mnn" | "weights" | "pte" | "ptl" | "ot" | "ort" | "mar" | "msgpack" | "eqx" | "mat" | "ggml" | "ggla"))
}

/// Add what an opened source shows: tensor names, GGUF metadata, ONNX operators, its config.
pub fn add_source(e: &mut Evidence, source: &dyn modeldive_core::Source) {
    e.tensor_names = source.tensors().iter().take(4000).map(|t| t.name.clone()).collect();
    let meta = source.metadata();
    // CTranslate2 names a class ("WhisperSpec"); networks trained here keep their layers under the same key.
    if let Some(spec) = meta.get("spec").and_then(Json::as_str).filter(|v| v.ends_with("Spec")) {
        e.ct2_spec = Some(spec.to_string());
    }
    e.trained = crate::graph::trained::recognize(source).map(|(f, what)| (if matches!(f, crate::graph::Family::Convolutional) { "cnn-vision" } else { "mlp" }, what));
    if meta.get("general.architecture").is_some() {
        e.gguf = meta;
    }
    if let Some(ops) = source.extras().get("ops").and_then(Json::as_array) {
        e.onnx_ops = ops.iter().filter_map(|o| Some((s(o, "op")?, o.get("count").and_then(Json::as_i64).unwrap_or(1).max(0) as usize))).collect();
    }
    // Graph formats other than ONNX (TFLite, Keras, TensorFlow, Core ML, OpenVINO): the census of
    // the lowered ONNX-style graph.
    if e.onnx_ops.is_empty() && source.format() != "onnx" {
        if let Some(g) = source.graph() {
            let mut counts: Vec<(String, usize)> = Vec::new();
            // Loop/If bodies (TensorFlow control flow) count too, one level down.
            let top: &[Json] = g.get("nodes").and_then(Json::as_array).unwrap_or(&[]);
            let mut all: Vec<&Json> = top.iter().collect();
            for n in top {
                if let Some(Json::Object(attrs)) = n.get("attrs") {
                    for (_, v) in attrs {
                        if v.get("graph").and_then(Json::as_bool) == Some(true) {
                            all.extend(v.get("nodes").and_then(Json::as_array).unwrap_or(&[]).iter());
                        }
                    }
                }
            }
            for n in all {
                let Some(op) = n.get("op").and_then(Json::as_str) else { continue };
                if matches!(op, "Constant" | "Identity" | "Transpose" | "Reshape" | "Softmax" | "LogSoftmax") {
                    continue;
                }
                match counts.iter_mut().find(|c| c.0 == op) {
                    Some(c) => c.1 += 1,
                    None => counts.push((op.to_string(), 1)),
                }
            }
            e.onnx_ops = counts;
        }
    }
    if e.config.as_object().is_none_or(|o| o.is_empty()) {
        e.config = source.config();
    }
    // A classical-ML file format says which library wrote it.
    let format = source.format();
    if e.library.is_none() && matches!(format.as_str(), "sklearn" | "xgboost" | "lightgbm" | "catboost" | "pmml") {
        e.library = Some(format.to_string());
    }
    // Core ML tree ensembles, GLMs and their pipelines are classical models too.
    let kind = source.metadata().get("model_type").and_then(Json::as_str).unwrap_or("").to_string();
    if e.library.is_none() && format.starts_with("coreml") && (kind.starts_with("tree") || kind.starts_with("glm") || kind.starts_with("supportVector")) {
        e.library = Some("coreml-classical".into());
    }
}

/// `pipeline_tag`, `library_name` and `tags` from a model card's YAML front matter.
pub fn card_fields(readme: &str) -> (Option<String>, Option<String>, Vec<String>) {
    let Some(rest) = readme.strip_prefix("---") else { return (None, None, Vec::new()) };
    let front = rest.split("\n---").next().unwrap_or("");
    let (mut pipeline, mut library, mut tags) = (None, None, Vec::new());
    let mut in_tags = false;
    for line in front.lines().take(400) {
        let clean = |v: &str| v.trim().trim_matches(['"', '\'']).to_string();
        if let Some(v) = line.strip_prefix("pipeline_tag:") {
            pipeline = Some(clean(v));
        } else if let Some(v) = line.strip_prefix("library_name:") {
            library = Some(clean(v));
        }
        if line.starts_with("tags:") {
            in_tags = true;
            continue;
        }
        if in_tags {
            match line.trim_start().strip_prefix("- ") {
                Some(t) if line.starts_with(' ') || line.starts_with('-') => tags.push(clean(t)),
                _ => in_tags = false,
            }
        }
    }
    (pipeline, library, tags)
}

/// Every transformers model_type the table knows, with its family (for coverage reports).
pub fn model_types() -> Vec<(&'static str, &'static str)> {
    tables::all_model_types()
}

/// The coverage table in Markdown: family × format × open / inspect / run / tested.
pub fn coverage_markdown() -> String {
    let types = model_types();
    let mut out = String::from(
        "# Coverage: model families × formats\n\nGenerated from the paradigm registry (`native/crates/engine/src/family/`) by\n`cargo test -p modeldive-engine coverage_report -- --ignored --nocapture`. Do not edit by hand.\n\n\
         Open = the file can be opened and its tensors listed (every family, every format ModelDive reads:\nsafetensors, GGUF, ONNX, PyTorch, NumPy, MLX, CTranslate2, folders). Inspect = header views\n(Overview, Tensors, Architecture, Health, Hardware, Compare). Run = a runner exists today.\n\n",
    );
    out.push_str(&format!("{} families, {} transformers model types in the table.\n\n", FAMILIES.len(), types.len()));
    out.push_str("| Family | Typical formats | Open | Inspect | Run | Tested on real files | Model types |\n|---|---|---|---|---|---|---|\n");
    for f in FAMILIES {
        let run = match f.run {
            Run::Yes(n) => format!("yes — {n}"),
            Run::Partly(n) => format!("partly — {n}"),
            Run::InspectOnly => "inspect only — runner not built yet".into(),
        };
        let n = types.iter().filter(|t| t.1 == f.id).count();
        let formats = families::formats(f.id);
        let tested = if f.tested.is_empty() { "fixtures only" } else { f.tested };
        out.push_str(&format!("| {} (`{}`) | {formats} | yes | yes | {run} | {tested} | {n} |\n", f.name, f.id));
    }
    out
}

#[cfg(test)]
mod tests;
