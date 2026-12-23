//! Staying up to date (ROADMAP 6n): what the upstream projects list (GGUF types and
//! architectures, safetensors dtypes, transformers model types, mlx-lm models, diffusers
//! pipelines, ONNX operators and opsets, TFLite operators and tensor types, release versions)
//! against what ModelDive's own tables support.
//!
//! - `assets/upstream.txt` is the pinned manifest: for each category, the upstream list as last
//!   reviewed and the part of it our code supports (a test keeps `ours` equal to the code).
//! - `status()` diffs the pinned lists with no network.
//! - `check()` reads the current lists from public files only (raw GitHub sources, the GitHub
//!   API for one directory listing and the latest llama.cpp release, PyPI JSON for versions),
//!   with the User-Agent "ModelDive" and nothing about the user; it is run only when asked.
//! - `manifest_text(report)` writes a new manifest, `roadmap_block(report)` the gap list that
//!   `modeldive upstream regen --roadmap` puts into ROADMAP.md.
//!
//! "Supports" means a reader or runner knows the value: GGUF/safetensors dtypes decode, GGUF
//! architectures have a family entry, model types are in the family registry, ONNX operators run
//! in `engine::graph`, TFLite operators are named, and so on (`supports`).

use std::collections::BTreeSet;

use modeldive_core::{obj, Json};

/// The pinned manifest (regenerate with `modeldive upstream regen --write`).
pub const MANIFEST: &str = include_str!("../assets/upstream.txt");
/// Where the manifest lives in a source checkout (for `regen --write`).
pub const MANIFEST_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/upstream.txt");

/// The highest opset per domain whose version-dependent changes `engine::graph` handles
/// explicitly (the newest `opset >= N` check in the operators).
pub const ONNX_OPSET_REVIEWED: &[(&str, i64)] = &[("ai.onnx", 29), ("ai.onnx.ml", 5)];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    High,
    Medium,
    Low,
    Info,
}

impl Severity {
    pub fn name(self) -> &'static str {
        match self {
            Severity::High => "high",
            Severity::Medium => "medium",
            Severity::Low => "low",
            Severity::Info => "info",
        }
    }
}

/// One thing we follow upstream.
pub struct Category {
    pub id: &'static str,
    pub title: &'static str,
    /// The upstream project and file.
    pub upstream: &'static str,
    /// What is fetched (raw file, API or PyPI URL; several for `releases`).
    pub url: &'static str,
    /// A page for people.
    pub page: &'static str,
    /// How much an unsupported item matters: High = a file opens but values cannot be read.
    pub severity: Severity,
    /// What an unsupported item means for the user.
    pub effect: &'static str,
}

const LLAMA_CONSTANTS: &str = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/gguf-py/gguf/constants.py";

pub const CATEGORIES: &[Category] = &[
    Category { id: "gguf_types", title: "GGUF tensor types", upstream: "llama.cpp gguf-py constants.py (GGMLQuantizationType)", url: LLAMA_CONSTANTS, page: "https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py", severity: Severity::High, effect: "tensors of this type are listed with shape and bytes, but values cannot be decoded" },
    Category { id: "gguf_value_types", title: "GGUF metadata value types", upstream: "llama.cpp gguf-py constants.py (GGUFValueType)", url: LLAMA_CONSTANTS, page: "https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py", severity: Severity::High, effect: "the header is read up to the first such key; tensors after it cannot be located" },
    Category { id: "gguf_archs", title: "GGUF architectures", upstream: "llama.cpp gguf-py constants.py (MODEL_ARCH_NAMES)", url: LLAMA_CONSTANTS, page: "https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py", severity: Severity::Medium, effect: "the family is guessed as a causal language model; it may not run" },
    Category { id: "gguf_pre_tokenizers", title: "GGUF pre-tokenizers", upstream: "llama.cpp src/llama-vocab.cpp (tokenizer_pre)", url: "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-vocab.cpp", page: "https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp", severity: Severity::Medium, effect: "text is split with the Llama 3 pattern, which can differ from the model's" },
    Category { id: "safetensors_dtypes", title: "safetensors dtypes", upstream: "safetensors src/tensor.rs (Dtype)", url: "https://raw.githubusercontent.com/huggingface/safetensors/main/safetensors/src/tensor.rs", page: "https://github.com/huggingface/safetensors/blob/main/safetensors/src/tensor.rs", severity: Severity::High, effect: "tensors of this dtype are listed with shape and bytes, but values cannot be decoded" },
    Category { id: "transformers_model_types", title: "transformers model types", upstream: "transformers models/auto/auto_mappings.py (CONFIG_MAPPING_NAMES)", url: "https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/auto/auto_mappings.py", page: "https://github.com/huggingface/transformers/tree/main/src/transformers/models", severity: Severity::Low, effect: "the family comes from the architecture class name or the weights instead of the model type" },
    Category { id: "mlx_lm_models", title: "mlx-lm model types", upstream: "mlx-lm mlx_lm/models (directory listing)", url: "https://api.github.com/repos/ml-explore/mlx-lm/contents/mlx_lm/models", page: "https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models", severity: Severity::Medium, effect: "an MLX folder of this type opens, but its family is not recognised from the model type" },
    Category { id: "diffusers_pipelines", title: "diffusers pipelines", upstream: "diffusers pipelines/__init__.py", url: "https://raw.githubusercontent.com/huggingface/diffusers/main/src/diffusers/pipelines/__init__.py", page: "https://github.com/huggingface/diffusers/tree/main/src/diffusers/pipelines", severity: Severity::Low, effect: "the pipeline is shown as 'other diffusion' instead of its family" },
    Category { id: "onnx_ops", title: "ONNX operators", upstream: "onnx docs/Operators.md", url: "https://raw.githubusercontent.com/onnx/onnx/main/docs/Operators.md", page: "https://onnx.ai/onnx/operators/", severity: Severity::Medium, effect: "the graph opens and is drawn, but a model using this operator cannot run" },
    Category { id: "onnx_opset", title: "ONNX opset versions", upstream: "onnx onnx/defs/schema.h (DomainToVersionRange)", url: "https://raw.githubusercontent.com/onnx/onnx/main/onnx/defs/schema.h", page: "https://github.com/onnx/onnx/blob/main/docs/Changelog.md", severity: Severity::Medium, effect: "operators changed in newer opsets run with the semantics of the newest reviewed one" },
    Category { id: "tflite_ops", title: "TFLite builtin operators", upstream: "tensorflow lite schema.fbs (BuiltinOperator)", url: "https://raw.githubusercontent.com/tensorflow/tensorflow/master/tensorflow/compiler/mlir/lite/schema/schema.fbs", page: "https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs", severity: Severity::Low, effect: "the operator is shown by number (BUILTIN_n) instead of its name" },
    Category { id: "tflite_types", title: "TFLite tensor types", upstream: "tensorflow lite schema.fbs (TensorType)", url: "https://raw.githubusercontent.com/tensorflow/tensorflow/master/tensorflow/compiler/mlir/lite/schema/schema.fbs", page: "https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs", severity: Severity::Medium, effect: "tensors of this type are listed as 'unknown' and their values are not read" },
    Category { id: "releases", title: "Release versions", upstream: "PyPI JSON and the llama.cpp GitHub release", url: "https://pypi.org/pypi/<package>/json", page: "https://pypi.org/", severity: Severity::Info, effect: "a new release may bring new formats, types or model families: review its notes" },
];

/// PyPI packages whose versions `releases` follows (Core ML, OpenVINO and TFLite op sets are
/// followed by version only).
pub const PYPI: &[&str] = &["transformers", "diffusers", "mlx", "mlx-lm", "gguf", "safetensors", "onnx", "onnxruntime", "coremltools", "openvino", "tensorflow", "torch"];

pub fn category(id: &str) -> Option<&'static Category> {
    CATEGORIES.iter().find(|c| c.id == id)
}

// ---------------------------------------------------------------------------------------------
// The manifest.

/// One category of the manifest.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pinned {
    pub id: String,
    pub checked: String,
    pub reference: String,
    pub upstream: Vec<String>,
    pub ours: Vec<String>,
}

pub fn parse_manifest(text: &str) -> Vec<Pinned> {
    let mut out: Vec<Pinned> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(id) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            out.push(Pinned { id: id.to_string(), ..Default::default() });
            continue;
        }
        let Some(p) = out.last_mut() else { continue };
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "checked" => p.checked = rest.trim().to_string(),
            "ref" => p.reference = rest.trim().to_string(),
            "upstream" => p.upstream.extend(rest.split_whitespace().map(str::to_string)),
            "ours" => p.ours.extend(rest.split_whitespace().map(str::to_string)),
            _ => {}
        }
    }
    out
}

pub fn pinned() -> Vec<Pinned> {
    parse_manifest(MANIFEST)
}

fn wrapped(out: &mut String, key: &str, items: &[String]) {
    let mut line = String::new();
    for it in items {
        if !line.is_empty() && line.len() + it.len() > 96 {
            out.push_str(&format!("{key} {line}\n"));
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(it);
    }
    if !line.is_empty() {
        out.push_str(&format!("{key} {line}\n"));
    }
}

/// A manifest from a report: the upstream lists it saw (live where the check reached them,
/// pinned otherwise) and what the code supports of them.
pub fn manifest_text(report: &Report) -> String {
    let mut out = String::from(
        "# ModelDive upstream manifest (ROADMAP 6n). One section per category: when it was checked,\n\
         # the upstream reference, the upstream list as reviewed, and the part of it ModelDive supports.\n\
         # Regenerate: modeldive upstream regen --write   (the test upstream_manifest keeps `ours` honest)\n",
    );
    for c in &report.categories {
        out.push_str(&format!("\n[{}]\nchecked {}\nref {}\n", c.id, c.checked, c.reference));
        wrapped(&mut out, "upstream", &c.upstream);
        wrapped(&mut out, "ours", &c.ours);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// What our code supports.

fn split_code(item: &str) -> (&str, Option<i64>) {
    match item.rsplit_once(':') {
        Some((n, c)) => (n, c.parse().ok()),
        None => (item, None),
    }
}

fn onnx_runs(op: &str) -> bool {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(&v) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(op) {
        return v;
    }
    // Ask the evaluator with one tiny input: an unknown operator says so; a known one fails on its
    // inputs (or panics on them, caught here without mutating the process-global panic hook).
    let node = crate::graph::Node::new("probe", op, &[], &["y"], Json::object());
    let x = crate::graph::Tensor::new(vec![1], vec![1.0]);
    let r = std::panic::catch_unwind(|| crate::graph::eval(&node, &[Some(&x)], 21).map(|_| ()));
    let runs = match r {
        Ok(Err(e)) => !e.to_string().contains("is not supported yet"),
        _ => true,
    };
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(op.to_string(), runs);
    runs
}

/// Does our code support this upstream item?
pub fn supports(category: &str, item: &str) -> bool {
    let (name, code) = split_code(item);
    match category {
        "gguf_types" => code.is_some_and(|c| {
            let c = c as u32;
            modeldive_core::readers::gguf::type_name(c) == name && (modeldive_core::readers::quant::can_decode(c) || matches!(c, 0 | 1 | 24..=28 | 30 | 43))
        }),
        "gguf_value_types" => code.is_some_and(|c| (0..=12).contains(&c)),
        "gguf_archs" => crate::family::tables::gguf_arches().iter().any(|(n, _)| *n == item),
        "gguf_pre_tokenizers" => crate::gguf::PRE_TOKENIZERS.iter().any(|(_, names)| names.contains(&item)),
        "safetensors_dtypes" => modeldive_core::readers::safetensors::DTYPES.contains(&item),
        "transformers_model_types" | "mlx_lm_models" => crate::family::tables::model_type_family(item).is_some(),
        "diffusers_pipelines" => crate::family::tables::diffusers_pipeline_family(item).is_some(),
        "onnx_ops" => onnx_runs(item),
        "onnx_opset" => code.is_some_and(|v| ONNX_OPSET_REVIEWED.iter().any(|(d, r)| *d == name && v <= *r)),
        "tflite_ops" => code.is_some_and(|c| modeldive_core::readers::tflite::builtin_name(c as i32) == name),
        "tflite_types" => code.is_some_and(|c| (0..=255).contains(&c) && modeldive_core::readers::tflite::tensor_type(c as u8).0 != "unknown"),
        // Versions are followed, not supported.
        "releases" => true,
        _ => false,
    }
}

/// The items of `upstream` our code supports, in upstream order.
pub fn ours_of(category: &str, upstream: &[String]) -> Vec<String> {
    if category == "releases" {
        return Vec::new();
    }
    upstream.iter().filter(|i| supports(category, i)).cloned().collect()
}

// ---------------------------------------------------------------------------------------------
// Recognised is not the same as runnable.

/// `assets/upstream_runs.txt`: what `runs_text()` says, for `scripts/gen_readme_tables.py`, which
/// writes the README tables without building anything (a test keeps the file equal to the code).
pub const RUNS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/upstream_runs.txt");

/// Does a model of this upstream type run, only open, or run in some variants? It is the family's
/// answer (`family::Run`): a type of a family that runs may still use a layer we do not have.
/// None: the item is not a kind of model (a dtype, an operator), or we do not know it.
pub fn runs(category: &str, item: &str) -> Option<crate::family::Run> {
    use crate::family::tables;
    let id = match category {
        "gguf_archs" if supports(category, item) => tables::gguf_family(item),
        "transformers_model_types" | "mlx_lm_models" => tables::model_type_family(item)?,
        "diffusers_pipelines" => tables::diffusers_pipeline_family(item)?,
        _ => return None,
    };
    Some(crate::family::by_id(id).run)
}

/// One line per category of the pinned manifest: id, upstream entries, recognised, and for the
/// kinds of model how many run, run partly and are inspect only ("-" for the others).
pub fn runs_text() -> String {
    use crate::family::Run;
    let mut out = String::from("# Generated from the code: MODELDIVE_WRITE_RUNS=1 cargo test -p modeldive-engine --test upstream_manifest\n# category upstream recognised runs partly inspect_only\n");
    for p in pinned().iter().filter(|p| p.id != "releases") {
        let found: Vec<Run> = p.upstream.iter().filter_map(|i| runs(&p.id, i)).collect();
        let n = |f: fn(&Run) -> bool| if found.is_empty() { "-".to_string() } else { found.iter().filter(|r| f(r)).count().to_string() };
        let (yes, partly, inspect) = (n(|r| matches!(r, Run::Yes(_))), n(|r| matches!(r, Run::Partly(_))), n(|r| matches!(r, Run::InspectOnly)));
        out.push_str(&format!("{} {} {} {yes} {partly} {inspect}\n", p.id, p.upstream.len(), ours_of(&p.id, &p.upstream).len()));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Parsing the upstream sources (pure functions on the fetched text).

fn block<'a>(text: &'a str, start: &str, end_at_blank: bool) -> Option<&'a str> {
    let at = text.find(start)? + start.len();
    let rest = &text[at..];
    let end = if end_at_blank { rest.find("\n\n").unwrap_or(rest.len()) } else { rest.find('}').unwrap_or(rest.len()) };
    Some(&rest[..end])
}

/// `NAME = 3` lines of a Python IntEnum class.
pub fn python_enum(text: &str, class: &str) -> Vec<String> {
    let Some(body) = block(text, &format!("class {class}("), true) else { return Vec::new() };
    body.lines()
        .skip(1)
        .filter_map(|l| {
            let (n, v) = l.split_once('=')?;
            let (n, v) = (n.trim(), v.split('#').next()?.trim());
            (n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !n.is_empty()).then_some(())?;
            Some(format!("{n}:{}", v.parse::<i64>().ok()?))
        })
        .collect()
}

/// The values of `MODEL_ARCH_NAMES`.
pub fn gguf_arch_names(text: &str) -> Vec<String> {
    let Some(body) = block(text, "MODEL_ARCH_NAMES", false) else { return Vec::new() };
    body.lines().filter_map(|l| l.split_once(':').map(|(_, v)| v)).filter_map(|v| v.split('"').nth(1)).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

/// Every `tokenizer_pre == "name"` in llama-vocab.cpp.
pub fn pre_tokenizer_names(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for piece in text.split("tokenizer_pre == \"").skip(1) {
        if let Some(name) = piece.split('"').next() {
            if !out.iter().any(|o: &String| o == name) {
                out.push(name.to_string());
            }
        }
    }
    out
}

/// The variants of safetensors' `pub enum Dtype`.
pub fn rust_enum(text: &str, start: &str) -> Vec<String> {
    let Some(body) = block(text, start, false) else { return Vec::new() };
    body.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("//") && !l.starts_with('#') && !l.is_empty())
        .filter_map(|l| {
            let n = l.trim_end_matches(',').split(['(', ' ', '=']).next()?.trim();
            (!n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then(|| n.to_string())
        })
        .collect()
}

/// The keys of `CONFIG_MAPPING_NAMES` in auto_mappings.py.
pub fn config_mapping_names(text: &str) -> Vec<String> {
    let Some(at) = text.find("CONFIG_MAPPING_NAMES = OrderedDict(") else { return Vec::new() };
    let rest = &text[at..];
    let end = rest.find("\n)").unwrap_or(rest.len());
    rest[..end].lines().filter_map(|l| l.trim().strip_prefix("(\"")).filter_map(|l| l.split('"').next()).map(str::to_string).collect()
}

/// Directory names of a GitHub contents listing.
pub fn github_dirs(text: &str) -> Vec<String> {
    let Ok(Json::Array(items)) = Json::parse(text) else { return Vec::new() };
    items.iter().filter(|i| i.get("type").and_then(Json::as_str) == Some("dir")).filter_map(|i| i.get("name").and_then(Json::as_str)).filter(|n| !n.starts_with('_')).map(str::to_string).collect()
}

/// The pipeline classes diffusers exports.
pub fn diffusers_pipeline_names(text: &str) -> Vec<String> {
    let mut out: BTreeSet<String> = BTreeSet::new();
    for piece in text.split('"').skip(1).step_by(2) {
        if piece.ends_with("Pipeline") && piece.len() > "Pipeline".len() && piece.starts_with(|c: char| c.is_ascii_uppercase()) && piece.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && piece != "DiffusionPipeline" {
            out.insert(piece.to_string());
        }
    }
    out.into_iter().collect()
}

/// The operator names of ONNX's Operators.md (default domain; the preview and training
/// domains are left out).
pub fn onnx_operator_names(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in text.lines() {
        let Some(rest) = l.strip_prefix("|<a href=\"#") else { continue };
        let Some(name) = rest.split('"').next() else { continue };
        if name.contains('.') || name.is_empty() || out.iter().any(|o| o == name) {
            continue;
        }
        out.push(name.to_string());
    }
    out
}

/// `domain:max_opset` from ONNX's schema.h.
pub fn onnx_opsets(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (konst, domain) in [("ONNX_DOMAIN", "ai.onnx"), ("AI_ONNX_ML_DOMAIN", "ai.onnx.ml")] {
        let needle = format!("map_[{konst}] = std::make_pair(");
        if let Some(at) = text.find(&needle) {
            let rest = &text[at + needle.len()..];
            if let Some(v) = rest.split(')').next().and_then(|p| p.split(',').nth(1)).and_then(|v| v.trim().parse::<i64>().ok()) {
                out.push(format!("{domain}:{v}"));
            }
        }
    }
    out
}

/// `NAME = 3,` lines of a FlatBuffers enum.
pub fn fbs_enum(text: &str, name: &str) -> Vec<String> {
    let Some(body) = block(text, &format!("enum {name} "), false) else { return Vec::new() };
    body.lines()
        .filter_map(|l| {
            let l = l.split("//").next()?.trim().trim_end_matches(',');
            let (n, v) = l.split_once('=')?;
            Some(format!("{}:{}", n.trim(), v.trim().parse::<i64>().ok()?))
        })
        .collect()
}

/// The upstream list of a category from the text of its source.
pub fn parse_source(category: &str, text: &str) -> Vec<String> {
    match category {
        "gguf_types" => python_enum(text, "GGMLQuantizationType"),
        "gguf_value_types" => python_enum(text, "GGUFValueType"),
        "gguf_archs" => gguf_arch_names(text),
        "gguf_pre_tokenizers" => pre_tokenizer_names(text),
        "safetensors_dtypes" => rust_enum(text, "pub enum Dtype {"),
        "transformers_model_types" => config_mapping_names(text),
        "mlx_lm_models" => github_dirs(text),
        "diffusers_pipelines" => diffusers_pipeline_names(text),
        "onnx_ops" => onnx_operator_names(text),
        "onnx_opset" => onnx_opsets(text),
        "tflite_ops" => fbs_enum(text, "BuiltinOperator"),
        "tflite_types" => fbs_enum(text, "TensorType"),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Reports.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapKind {
    /// Upstream has it, we do not support it.
    Unsupported,
    /// New upstream since the pinned review (and supported already: nothing to do but pin it).
    NewSupported,
    /// Gone upstream since the pinned review.
    Removed,
    /// A newer release than the pinned one.
    Release,
}

impl GapKind {
    pub fn name(self) -> &'static str {
        match self {
            GapKind::Unsupported => "unsupported",
            GapKind::NewSupported => "new, already supported",
            GapKind::Removed => "removed upstream",
            GapKind::Release => "new release",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Gap {
    pub category: &'static str,
    pub item: String,
    pub kind: GapKind,
    /// Not in the pinned upstream list (appeared since the last review).
    pub new: bool,
    pub severity: Severity,
    pub link: String,
    pub note: String,
}

#[derive(Debug, Clone, Default)]
pub struct CategoryReport {
    pub id: &'static str,
    pub title: &'static str,
    pub checked: String,
    pub reference: String,
    /// The upstream list used (live when `live`).
    pub upstream: Vec<String>,
    pub ours: Vec<String>,
    pub live: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Whether any category was read live.
    pub live: bool,
    pub date: String,
    pub categories: Vec<CategoryReport>,
    pub gaps: Vec<Gap>,
}

fn link_for(c: &Category, item: &str) -> String {
    let (name, _) = split_code(item);
    match c.id {
        "transformers_model_types" => format!("https://github.com/huggingface/transformers/tree/main/src/transformers/models/{}", name.replace('-', "_")),
        "mlx_lm_models" => format!("https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/{name}"),
        "onnx_ops" => format!("https://onnx.ai/onnx/operators/onnx__{name}.html"),
        "releases" => match name {
            "llama.cpp" => "https://github.com/ggml-org/llama.cpp/releases".into(),
            p => format!("https://pypi.org/project/{p}/"),
        },
        _ => c.page.to_string(),
    }
}

/// Diff one category's upstream list (and the pinned one) against our support.
fn gaps_of(c: &'static Category, upstream: &[String], pinned: &[String], live: bool) -> Vec<Gap> {
    let pinned_set: BTreeSet<&str> = pinned.iter().map(String::as_str).collect();
    let now: BTreeSet<&str> = upstream.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    if c.id == "releases" {
        for item in upstream {
            let (pkg, _) = split_code(item);
            let before = pinned.iter().find(|p| split_code(p).0 == pkg);
            if before.is_some_and(|b| b != item) || (live && before.is_none()) {
                let was = before.map_or("not pinned".to_string(), |b| b.rsplit_once(':').map_or(b.clone(), |(_, v)| v.to_string()));
                out.push(Gap { category: c.id, item: item.clone(), kind: GapKind::Release, new: true, severity: Severity::Info, link: link_for(c, item), note: format!("pinned {was}; {}", c.effect) });
            }
        }
        return out;
    }
    for item in upstream {
        let new = live && !pinned_set.contains(item.as_str());
        if supports(c.id, item) {
            if new {
                out.push(Gap { category: c.id, item: item.clone(), kind: GapKind::NewSupported, new, severity: Severity::Info, link: link_for(c, item), note: "already supported; pin it with `modeldive upstream regen --write`".into() });
            }
        } else {
            out.push(Gap { category: c.id, item: item.clone(), kind: GapKind::Unsupported, new, severity: c.severity, link: link_for(c, item), note: c.effect.to_string() });
        }
    }
    if live {
        for p in pinned {
            if !now.contains(p.as_str()) {
                out.push(Gap { category: c.id, item: p.clone(), kind: GapKind::Removed, new: false, severity: Severity::Info, link: c.page.to_string(), note: "in the pinned list but not upstream now (renamed or removed)".into() });
            }
        }
    }
    out
}

fn sort_gaps(gaps: &mut [Gap]) {
    gaps.sort_by(|a, b| (a.severity, !a.new, a.category, &a.item).cmp(&(b.severity, !b.new, b.category, &b.item)));
}

/// The pinned state, no network: what upstream had at the last review that we do not support.
pub fn status() -> Report {
    let pins = pinned();
    let mut report = Report { live: false, date: today(), ..Default::default() };
    for c in CATEGORIES {
        let p = pins.iter().find(|p| p.id == c.id).cloned().unwrap_or_default();
        report.gaps.extend(gaps_of(c, &p.upstream, &p.upstream, false));
        report.categories.push(CategoryReport { id: c.id, title: c.title, checked: p.checked, reference: p.reference, ours: ours_of(c.id, &p.upstream), upstream: p.upstream, live: false, error: None });
    }
    sort_gaps(&mut report.gaps);
    report
}

fn fetch(url: &str, json: bool) -> Result<String, String> {
    if modeldive_core::remote::offline() {
        return Err("offline mode is on".into());
    }
    let mut get = modeldive_core::remote::http::Get::new(url);
    get.max_time = 60;
    get.accept_json = json;
    modeldive_core::remote::http::get(&get).map(|r| String::from_utf8_lossy(&r.body).into_owned()).map_err(|e| {
        let d = e.detail();
        if d.is_empty() { e.to_string() } else { d }
    })
}

/// Read the current upstream lists (public files only) and diff them. `progress(fraction, what)`
/// is called before each fetch; a category whose fetch fails keeps its pinned list and says why.
pub fn check(progress: &dyn Fn(f32, &str)) -> Report {
    check_with(progress, &|url, json| fetch(url, json))
}

/// `check` with a given fetcher (tests use canned text).
pub fn check_with(progress: &dyn Fn(f32, &str), get: &dyn Fn(&str, bool) -> Result<String, String>) -> Report {
    let pins = pinned();
    let date = today();
    let mut report = Report { live: false, date: date.clone(), ..Default::default() };
    let mut texts: Vec<(&str, Result<String, String>)> = Vec::new();
    let steps = CATEGORIES.len() as f32;
    // The latest llama.cpp release names the reference of its master-branch lists.
    let llama_tag = get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest", true).ok().and_then(|t| Json::parse(&t).ok()).and_then(|j| j.get("tag_name").and_then(Json::as_str).map(str::to_string)).unwrap_or_default();
    for (i, c) in CATEGORIES.iter().enumerate() {
        progress(i as f32 / steps, c.title);
        let p = pins.iter().find(|p| p.id == c.id).cloned().unwrap_or_default();
        let (got, reference) = if c.id == "releases" {
            let mut items = Vec::new();
            let mut errors = Vec::new();
            if llama_tag.is_empty() {
                errors.push("llama.cpp: no release tag".to_string());
            } else {
                items.push(format!("llama.cpp:{llama_tag}"));
            }
            for pkg in PYPI {
                match get(&format!("https://pypi.org/pypi/{pkg}/json"), true).and_then(|t| Json::parse(&t).map_err(|e| e.to_string())) {
                    Ok(j) => match j.at(&["info", "version"]).and_then(Json::as_str) {
                        Some(v) => items.push(format!("{pkg}:{v}")),
                        None => errors.push(format!("{pkg}: no version")),
                    },
                    Err(e) => errors.push(format!("{pkg}: {e}")),
                }
            }
            if items.is_empty() {
                (Err(errors.join("; ")), String::new())
            } else {
                (Ok((items, errors)), "PyPI + GitHub releases".to_string())
            }
        } else {
            // One fetch per URL (several categories share llama.cpp's constants.py).
            let text = match texts.iter().find(|(u, _)| *u == c.url) {
                Some((_, t)) => t.clone(),
                None => {
                    let t = get(c.url, c.url.contains("api.github.com"));
                    texts.push((c.url, t.clone()));
                    t
                }
            };
            match text {
                Ok(t) => {
                    let items = parse_source(c.id, &t);
                    if items.is_empty() {
                        (Err("the source was read but nothing was found in it (its layout changed?)".to_string()), String::new())
                    } else {
                        (Ok((items, Vec::new())), String::new())
                    }
                }
                Err(e) => (Err(e), String::new()),
            }
        };
        let cr = match got {
            Ok((items, errors)) => {
                report.live = true;
                report.gaps.extend(gaps_of(c, &items, &p.upstream, true));
                let reference = if !reference.is_empty() {
                    reference
                } else if c.url.contains("llama.cpp") && !llama_tag.is_empty() {
                    format!("{} (master, latest release {llama_tag})", c.upstream)
                } else {
                    format!("{} (default branch)", c.upstream)
                };
                CategoryReport { id: c.id, title: c.title, checked: date.clone(), reference, ours: ours_of(c.id, &items), upstream: items, live: true, error: (!errors.is_empty()).then(|| errors.join("; ")) }
            }
            Err(e) => {
                report.gaps.extend(gaps_of(c, &p.upstream, &p.upstream, false));
                CategoryReport { id: c.id, title: c.title, checked: p.checked, reference: p.reference, ours: ours_of(c.id, &p.upstream), upstream: p.upstream, live: false, error: Some(e) }
            }
        };
        report.categories.push(cr);
    }
    progress(1.0, "done");
    sort_gaps(&mut report.gaps);
    report
}

impl Report {
    pub fn counts(&self) -> [usize; 4] {
        let mut n = [0; 4];
        for g in self.gaps.iter().filter(|g| matches!(g.kind, GapKind::Unsupported)) {
            n[g.severity as usize] += 1;
        }
        n
    }

    pub fn to_json(&self) -> Json {
        let cats: Vec<Json> = self
            .categories
            .iter()
            .map(|c| {
                let unsupported = self.gaps.iter().filter(|g| g.category == c.id && g.kind == GapKind::Unsupported).count();
                let new = self.gaps.iter().filter(|g| g.category == c.id && g.new).count();
                obj! { "id" => c.id, "title" => c.title, "checked" => c.checked.clone(), "ref" => c.reference.clone(), "live" => c.live, "upstream" => c.upstream.len(), "supported" => c.ours.len(), "unsupported" => unsupported, "new" => new, "error" => c.error.clone().map_or(Json::Null, Json::from) }
            })
            .collect();
        let gaps: Vec<Json> = self.gaps.iter().map(|g| obj! { "category" => g.category, "item" => g.item.clone(), "kind" => g.kind.name(), "new" => g.new, "severity" => g.severity.name(), "link" => g.link.clone(), "note" => g.note.clone() }).collect();
        let n = self.counts();
        obj! { "live" => self.live, "date" => self.date.clone(), "unsupported" => obj! { "high" => n[0], "medium" => n[1], "low" => n[2] }, "categories" => Json::Array(cats), "gaps" => Json::Array(gaps) }
    }

    /// Plain text for the terminal and the assistant.
    pub fn text(&self, max_items: usize) -> String {
        let n = self.counts();
        let mut out = format!(
            "Upstream {} ({}): {} high, {} medium, {} low unsupported.\n",
            if self.live { "check" } else { "status from the pinned manifest" },
            self.date,
            n[0],
            n[1],
            n[2]
        );
        for c in &self.categories {
            let un = self.gaps.iter().filter(|g| g.category == c.id && g.kind == GapKind::Unsupported).count();
            let new = self.gaps.iter().filter(|g| g.category == c.id && g.new).count();
            out.push_str(&format!("  {:<26} {:>4} upstream, {:>4} supported, {:>4} unsupported, {:>3} new{}{}\n", c.title, c.upstream.len(), c.ours.len(), un, new, if c.live { "" } else { " (pinned)" }, c.error.as_ref().map_or(String::new(), |e| format!(" — {e}"))));
        }
        for g in self.gaps.iter().filter(|g| g.kind != GapKind::NewSupported).take(max_items) {
            out.push_str(&format!("  [{}] {} {}{} ({}) {}\n", g.severity.name(), g.category, g.item, if g.new { " NEW" } else { "" }, g.kind.name(), g.link));
        }
        out
    }
}

pub const ROADMAP_START: &str = "<!-- upstream-gaps:start (modeldive upstream regen --roadmap) -->";
pub const ROADMAP_END: &str = "<!-- upstream-gaps:end -->";

/// The ROADMAP entries for a report: one line per category with unsupported items (high and
/// medium items named; low ones counted, with a few examples).
pub fn roadmap_block(report: &Report) -> String {
    let mut out = format!("{ROADMAP_START}\n   - Upstream gaps ({}{}):\n", report.date, if report.live { ", live check" } else { ", pinned manifest" });
    for c in &report.categories {
        let gaps: Vec<&Gap> = report.gaps.iter().filter(|g| g.category == c.id && matches!(g.kind, GapKind::Unsupported | GapKind::Release)).collect();
        if gaps.is_empty() {
            continue;
        }
        let sev = gaps.iter().map(|g| g.severity).min().unwrap_or(Severity::Info);
        let names: Vec<String> = gaps.iter().map(|g| format!("{}{}", g.item, if g.new { "*" } else { "" })).collect();
        let shown = if matches!(sev, Severity::High | Severity::Medium | Severity::Info) && names.len() <= 40 { names.join(", ") } else { format!("{} … ({} in all)", names[..names.len().min(12)].join(", "), names.len()) };
        let cat = category(c.id).map_or("", |c| c.effect);
        out.push_str(&format!("     - [ ] {} [{}] ({}): {shown}. Effect: {cat}.\n", c.title, sev.name(), c.reference));
    }
    out.push_str("     (* = new since the pinned manifest. Full list with links: `modeldive upstream check`.)\n");
    out.push_str(ROADMAP_END);
    out
}

/// Put `block` into a ROADMAP text: replace an earlier block, else add it after the 6n entry.
pub fn update_roadmap(text: &str, block: &str) -> String {
    if let (Some(a), Some(b)) = (text.find(ROADMAP_START), text.find(ROADMAP_END)) {
        if a < b {
            return format!("{}{}{}", &text[..a], block, &text[b + ROADMAP_END.len()..]);
        }
    }
    let at = text.find("\n6n. ").map(|i| i + 1);
    match at {
        Some(i) => {
            let end = text[i..].find('\n').map_or(text.len(), |e| i + e);
            format!("{}\n{}{}", &text[..end], block, &text[end..])
        }
        None => format!("{text}\n{block}\n"),
    }
}

/// Today's date (UTC) as YYYY-MM-DD, from the system clock.
pub fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (y, m, d) = civil(secs.div_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}")
}

/// Days since 1970-01-01 → (year, month, day) (Howard Hinnant's algorithm).
fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(20_416), (2025, 11, 24));
    }

    #[test]
    fn parsers() {
        let py = "class GGMLQuantizationType(IntEnum):\n    F32 = 0\n    Q4_0    = 2  # x\n    NEW_T = 99\n\n\nclass X:\n    Y = 1\n";
        assert_eq!(python_enum(py, "GGMLQuantizationType"), ["F32:0", "Q4_0:2", "NEW_T:99"]);
        let arch = "MODEL_ARCH_NAMES: dict[MODEL_ARCH, str] = {\n    MODEL_ARCH.MMPROJ: \"clip\", # dummy\n    MODEL_ARCH.LLAMA: \"llama\",\n}\n";
        assert_eq!(gguf_arch_names(arch), ["clip", "llama"]);
        assert_eq!(pre_tokenizer_names("if (tokenizer_pre == \"a\") {} else if (tokenizer_pre == \"b-c\" || tokenizer_pre == \"a\")"), ["a", "b-c"]);
        let rs = "pub enum Dtype {\n    /// Boolean\n    BOOL,\n    #[allow(x)]\n    F8_E8M0,\n    F32,\n}\n";
        assert_eq!(rust_enum(rs, "pub enum Dtype {"), ["BOOL", "F8_E8M0", "F32"]);
        let am = "X = 1\nCONFIG_MAPPING_NAMES = OrderedDict(\n    [\n        (\"afmoe\", \"AfmoeConfig\"),\n        (\"gpt-sw3\", \"G\"),\n    ]\n)\nOTHER = (\"no\", 1)\n";
        assert_eq!(config_mapping_names(am), ["afmoe", "gpt-sw3"]);
        assert_eq!(github_dirs("[{\"name\":\"llama\",\"type\":\"dir\"},{\"name\":\"base.py\",\"type\":\"file\"},{\"name\":\"__pycache__\",\"type\":\"dir\"}]"), ["llama"]);
        assert_eq!(diffusers_pipeline_names("\"FluxPipeline\", \"AudioPipelineOutput\", \"DiffusionPipeline\", \"flux\""), ["FluxPipeline"]);
        let md = "|<a href=\"#Abs\">Abs</a>|1|\n|<a href=\"#ai.onnx.preview.training.Adam\">x</a>|\n|<a href=\"#Abs\">Abs</a>|\n";
        assert_eq!(onnx_operator_names(md), ["Abs"]);
        assert_eq!(onnx_opsets("map_[ONNX_DOMAIN] = std::make_pair(1, 29);\n map_[AI_ONNX_ML_DOMAIN] = std::make_pair(1, 5);"), ["ai.onnx:29", "ai.onnx.ml:5"]);
        let fbs = "enum TensorType : byte {\n  FLOAT32 = 0,\n  // c\n  FLOAT16 = 1,\n}\n";
        assert_eq!(fbs_enum(fbs, "TensorType"), ["FLOAT32:0", "FLOAT16:1"]);
    }

    #[test]
    fn support_rules() {
        assert!(supports("gguf_types", "Q4_K:12"));
        assert!(supports("gguf_types", "F8_E4M3:43"));
        assert!(supports("gguf_types", "NVFP4:40") && supports("gguf_types", "Q1_0:41") && supports("gguf_types", "Q2_0:42"));
        assert!(!supports("gguf_types", "FUTURE:99"));
        assert!(supports("gguf_value_types", "FLOAT64:12") && !supports("gguf_value_types", "X:13"));
        assert!(supports("safetensors_dtypes", "BF16") && supports("safetensors_dtypes", "F4") && !supports("safetensors_dtypes", "Z9_FUTURE"));
        assert!(supports("onnx_ops", "MatMul") && !supports("onnx_ops", "NoSuchOperatorEver"));
        assert!(supports("onnx_opset", "ai.onnx:17") && supports("onnx_opset", "ai.onnx:29") && !supports("onnx_opset", "ai.onnx:30"));
        assert!(supports("onnx_opset", "ai.onnx.ml:5") && !supports("onnx_opset", "ai.onnx.ml:6"));
        assert!(supports("diffusers_pipelines", "FluxPipeline") && supports("diffusers_pipelines", "KandinskyV22Pipeline") && !supports("diffusers_pipelines", "ZzFuturePipeline"));
        assert!(supports("transformers_model_types", "llama") && !supports("transformers_model_types", "zz_future_model"));
        assert!(supports("tflite_ops", "ADD:0") && supports("tflite_ops", "IMAG:133") && !supports("tflite_ops", "FUTURE_OP:999"));
        assert!(supports("tflite_types", "BFLOAT16:18") && !supports("tflite_types", "FUTURE_T:99"));
    }

    #[test]
    fn live_check_with_canned_sources() {
        let fake = |url: &str, _json: bool| -> Result<String, String> {
            if url.contains("constants.py") {
                Ok("class GGMLQuantizationType(IntEnum):\n    F32 = 0\n    Q4_K = 12\n    BRAND_NEW = 77\n\nclass GGUFValueType(IntEnum):\n    UINT8 = 0\n\nMODEL_ARCH_NAMES: dict = {\n    MODEL_ARCH.LLAMA: \"llama\",\n    MODEL_ARCH.X: \"zz-new-arch\",\n}\n".into())
            } else if url.contains("pypi.org/pypi/transformers") {
                Ok("{\"info\":{\"version\":\"99.0.0\"}}".into())
            } else {
                Err("not in this test".into())
            }
        };
        let r = check_with(&|_, _| {}, &fake);
        assert!(r.live);
        let new: Vec<&str> = r.gaps.iter().filter(|g| g.new && g.kind == GapKind::Unsupported).map(|g| g.item.as_str()).collect();
        assert!(new.contains(&"BRAND_NEW:77"), "{new:?}");
        assert!(new.contains(&"zz-new-arch"), "{new:?}");
        assert!(r.gaps.iter().any(|g| g.kind == GapKind::Release && g.item == "transformers:99.0.0"));
        // Categories that could not be fetched keep their pinned lists and say why.
        let st = r.categories.iter().find(|c| c.id == "safetensors_dtypes").unwrap();
        assert!(!st.live && st.error.is_some() && !st.upstream.is_empty());
        let m = manifest_text(&r);
        let back = parse_manifest(&m);
        assert_eq!(back.iter().find(|p| p.id == "gguf_types").unwrap().upstream, ["F32:0", "Q4_K:12", "BRAND_NEW:77"]);
        let block = roadmap_block(&r);
        assert!(block.contains("BRAND_NEW:77*"));
        let road = update_roadmap("a\n6n. Stay up to date.\n6o. next\n", &block);
        assert!(road.contains("6n. Stay up to date.\n<!-- upstream-gaps:start"));
        let again = update_roadmap(&road, &roadmap_block(&status()));
        assert_eq!(again.matches(ROADMAP_START).count(), 1);
    }
}
