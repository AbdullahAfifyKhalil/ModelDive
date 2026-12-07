//! Code that rebuilds a model: its architecture, and the training run that fills it.
//!
//! A weights file records what was learned, not how. This writes the other half: a script, in
//! notebook-style cells, that creates the same architecture with fresh weights and trains it.
//!
//! `library`: the configuration names an architecture the transformers library implements, so the
//! code builds that class. `skeleton`: only tensor names and shapes are known, so every layer is
//! declared with its exact shape and the forward pass is left to the user.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use modeldive_core::{bail, obj, Error, Json, Result, Source, TensorInfo};

use crate::templates as t;

const NATIVE_FORMATS: [&str; 2] = ["safetensors", "pytorch"];
const EMBEDDING_HINTS: [&str; 5] = ["emb", "wte", "wpe", "token_embd", "lookup"];
const PYTHON_KEYWORDS: [&str; 35] = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
];

/// Fill a template the way Python's `str.format` does: `{name}` (any `:spec` is ignored, values
/// come pre-formatted), and `{{`/`}}` for literal braces.
pub fn fill(template: &str, values: &[(&str, String)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '{' => {
                let mut field = String::new();
                for d in chars.by_ref() {
                    if d == '}' {
                        break;
                    }
                    field.push(d);
                }
                let key = field.split([':', '!']).next().unwrap_or("");
                out.push_str(values.iter().find(|(k, _)| *k == key).map(|(_, v)| v.as_str()).unwrap_or(""));
            }
            c => out.push(c),
        }
    }
    out
}

fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_') && chars.all(|c| c.is_alphanumeric() || c == '_') && !PYTHON_KEYWORDS.contains(&name)
}

fn py_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of a float: shortest round-trip digits, exponent form outside 1e-4 .. 1e16.
pub fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "float('nan')".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "float('inf')".into() } else { "float('-inf')".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let exponent = f.abs().log10().floor() as i32;
    if !(-4..16).contains(&exponent) {
        let text = format!("{f:e}");
        let (mantissa, exp) = text.split_once('e').unwrap();
        let exp: i32 = exp.parse().unwrap_or(0);
        return format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let text = format!("{f}");
    if text.contains('.') {
        text
    } else {
        format!("{text}.0")
    }
}

fn py_flat(value: &Json) -> String {
    match value {
        Json::Null => "None".into(),
        Json::Bool(b) => if *b { "True" } else { "False" }.into(),
        Json::Int(i) => i.to_string(),
        Json::Float(f) => py_float(*f),
        Json::Str(s) => py_str(s),
        Json::Array(items) => format!("[{}]", items.iter().map(py_flat).collect::<Vec<_>>().join(", ")),
        Json::Object(entries) => format!("{{{}}}", entries.iter().map(|(k, v)| format!("{}: {}", py_str(k), py_flat(v))).collect::<Vec<_>>().join(", ")),
    }
}

/// A Python literal for a JSON value, laid out like `pprint` (width 96, compact).
pub fn literal(value: &Json) -> String {
    fn layout(value: &Json, indent: usize, out: &mut String) {
        let flat = py_flat(value);
        if indent + flat.len() <= 96 {
            out.push_str(&flat);
            return;
        }
        match value {
            Json::Object(entries) if !entries.is_empty() => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                        out.push_str(&" ".repeat(indent + 1));
                    }
                    let key = format!("{}: ", py_str(k));
                    out.push_str(&key);
                    layout(v, indent + 1 + key.len(), out);
                }
                out.push('}');
            }
            Json::Array(items) if !items.is_empty() => {
                // Compact: as many items per line as fit.
                out.push('[');
                let mut column = indent + 1;
                for (i, item) in items.iter().enumerate() {
                    let text = py_flat(item);
                    if i > 0 {
                        out.push(',');
                        if column + text.len() + 2 > 96 {
                            out.push('\n');
                            out.push_str(&" ".repeat(indent + 1));
                            column = indent + 1;
                        } else {
                            out.push(' ');
                            column += 2;
                        }
                    }
                    if column + text.len() > 96 {
                        layout(item, column, out);
                    } else {
                        out.push_str(&text);
                    }
                    column += text.len();
                }
                out.push(']');
            }
            _ => out.push_str(&flat),
        }
    }
    let mut out = String::new();
    layout(value, 0, &mut out);
    out
}

// -- the skeleton: layers declared from tensor names and shapes ---------------------------------

#[derive(Default)]
struct Node {
    children: Vec<(String, Node)>,
    tensors: Vec<(String, TensorInfo)>,
}

impl Node {
    fn child(&mut self, key: &str) -> &mut Node {
        let i = match self.children.iter().position(|(k, _)| k == key) {
            Some(i) => i,
            None => {
                self.children.push((key.to_string(), Node::default()));
                self.children.len() - 1
            }
        };
        &mut self.children[i].1
    }
}

fn tree(tensors: &[TensorInfo]) -> Node {
    let mut root = Node::default();
    for info in tensors {
        let parts: Vec<&str> = info.name.split('.').collect();
        let (leaf, path) = parts.split_last().unwrap();
        let mut node = &mut root;
        for part in path {
            node = node.child(part);
        }
        node.tensors.push((leaf.to_string(), info.clone()));
    }
    root
}

fn is_integer(info: &TensorInfo) -> bool {
    let d = info.dtype.to_lowercase();
    ["int", "uint", "bool", "i8", "i16", "i32", "i64", "u8"].iter().any(|p| d.starts_with(p))
}

fn shape_tuple(shape: &[u64]) -> String {
    match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")),
    }
}

/// A standard PyTorch layer whose parameters are exactly this node's tensors, if there is one.
fn layer(key: &str, node: &Node) -> Option<String> {
    if !node.children.is_empty() {
        return None;
    }
    let get = |n: &str| node.tensors.iter().find(|(k, _)| k == n).map(|(_, i)| i.shape.clone());
    let weight = get("weight")?;
    if node.tensors.iter().any(|(n, i)| n != "num_batches_tracked" && is_integer(i)) {
        return None;
    }
    let bias = get("bias");
    let has_bias = bias.is_some();
    if bias.as_ref().is_some_and(|b| b != &vec![weight[0]]) {
        return None;
    }
    let names: HashSet<&str> = node.tensors.iter().map(|(k, _)| k.as_str()).collect();
    let py_bool = |b: bool| if b { "True" } else { "False" };
    if names.iter().all(|n| *n == "weight" || *n == "bias") {
        match weight.len() {
            2 => {
                if !has_bias && EMBEDDING_HINTS.iter().any(|h| key.to_lowercase().contains(h)) {
                    return Some(format!("nn.Embedding({}, {})", weight[0], weight[1]));
                }
                return Some(format!("nn.Linear({}, {}, bias={})", weight[1], weight[0], py_bool(has_bias)));
            }
            1 => return Some(if has_bias { format!("nn.LayerNorm({})", weight[0]) } else { format!("Scale({})", weight[0]) }),
            3..=5 => {
                let spatial = &weight[2..];
                let all_same = spatial.iter().all(|&s| s == spatial[0]);
                let kernel = if all_same { spatial[0].to_string() } else { shape_tuple(spatial) };
                return Some(format!("nn.Conv{}d({}, {}, kernel_size={kernel}, bias={})", weight.len() - 2, weight[1], weight[0], py_bool(has_bias)));
            }
            _ => {}
        }
    }
    let required = ["weight", "bias", "running_mean", "running_var"];
    if required.iter().all(|r| names.contains(r)) && names.iter().all(|n| required.contains(n) || *n == "num_batches_tracked") && weight.len() == 1 {
        return Some(format!("nn.BatchNorm1d({})  # or BatchNorm2d/3d: the stored values are the same", weight[0]));
    }
    None
}

fn signature(key: &str, node: &Node) -> String {
    if let Some(l) = layer(key, node) {
        return l;
    }
    let mut tensors: Vec<String> = node.tensors.iter().map(|(n, i)| format!("{n}:{:?}:{}", i.shape, is_integer(i))).collect();
    tensors.sort();
    let mut children: Vec<(String, String)> = node.children.iter().map(|(k, c)| (k.clone(), signature(k, c))).collect();
    children.sort();
    format!("({}|{})", tensors.join(","), children.iter().map(|(k, s)| format!("{k}={s}")).collect::<Vec<_>>().join(","))
}

fn class_name(path: &[String], taken: &mut HashSet<String>) -> String {
    let mut words: Vec<&String> = path.iter().filter(|p| !p.chars().all(|c| c.is_ascii_digit())).collect();
    if words.len() > 2 {
        words = words[words.len() - 2..].to_vec();
    }
    let block = "block".to_string();
    if words.is_empty() {
        words.push(&block);
    }
    let mut name: String = words
        .iter()
        .flat_map(|part| part.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect::<Vec<_>>())
        .map(|w| {
            let mut cs = w.chars();
            cs.next().map(|f| f.to_uppercase().collect::<String>() + cs.as_str()).unwrap_or_default()
        })
        .collect();
    if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
        name = format!("Block{name}");
    }
    let (mut candidate, mut count) = (name.clone(), 2);
    while taken.contains(&candidate) {
        candidate = format!("{name}{count}");
        count += 1;
    }
    taken.insert(candidate.clone());
    candidate
}

fn assign(name: &str, value: &str) -> String {
    if is_identifier(name) && name != "forward" && name != "training" {
        format!("self.{name} = {value}")
    } else {
        format!("self.add_module({}, {value})", py_str(name))
    }
}

fn is_list(node: &Node) -> bool {
    let keys: Vec<&String> = node.children.iter().map(|(k, _)| k).collect();
    if !node.tensors.is_empty() || keys.is_empty() || !keys.iter().all(|k| k.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let mut numbers: Vec<usize> = keys.iter().filter_map(|k| k.parse().ok()).collect();
    numbers.sort_unstable();
    numbers == (0..keys.len()).collect::<Vec<_>>()
}

/// PyTorch classes declaring every parameter under its own name, with its own shape.
pub fn skeleton(tensors: &[TensorInfo], root_name: &str) -> String {
    struct State {
        classes: HashMap<String, String>,
        taken: HashSet<String>,
        blocks: Vec<String>,
    }
    fn build(state: &mut State, path: &[String], node: &Node, name: Option<&str>) -> String {
        let key = path.last().map(String::as_str).unwrap_or("");
        if let Some(l) = layer(key, node) {
            return l;
        }
        let sig = signature(key, node);
        if name.is_none() {
            if let Some(cls) = state.classes.get(&sig) {
                return format!("{cls}()");
            }
        }
        let cls = match name {
            Some(n) => n.to_string(),
            None => {
                let c = class_name(path, &mut state.taken);
                state.classes.insert(sig, c.clone());
                c
            }
        };
        let mut lines = Vec::new();
        for (tensor, info) in &node.tensors {
            let shape = shape_tuple(&info.shape);
            if is_integer(info) {
                lines.push(format!("self.register_buffer({}, torch.zeros({shape}, dtype=torch.long))", py_str(tensor)));
            } else if is_identifier(tensor) {
                lines.push(format!("self.{tensor} = nn.Parameter(torch.empty({shape}))"));
            } else {
                lines.push(format!("self.register_parameter({}, nn.Parameter(torch.empty({shape})))", py_str(tensor)));
            }
        }
        for (child_key, child) in &node.children {
            let mut child_path = path.to_vec();
            child_path.push(child_key.clone());
            let value = if is_list(child) {
                let mut keys: Vec<&(String, Node)> = child.children.iter().collect();
                keys.sort_by_key(|(k, _)| k.parse::<usize>().unwrap_or(0));
                let made: Vec<String> = keys
                    .iter()
                    .map(|(k, c)| {
                        let mut p = child_path.clone();
                        p.push(k.clone());
                        build(state, &p, c, None)
                    })
                    .collect();
                if made.len() > 1 && made.iter().all(|m| *m == made[0]) {
                    format!("nn.ModuleList({} for _ in range({}))", made[0], made.len())
                } else {
                    format!("nn.ModuleList([\n{}        ])", made.iter().map(|m| format!("            {m},\n")).collect::<String>())
                }
            } else {
                build(state, &child_path, child, None)
            };
            lines.push(assign(child_key, &value));
        }
        let body = if lines.is_empty() { "        pass".to_string() } else { lines.iter().map(|l| format!("        {l}")).collect::<Vec<_>>().join("\n") };
        state.blocks.push(format!(
            "class {cls}(nn.Module):\n    def __init__(self):\n        super().__init__()\n{body}\n\n    def forward(self, *inputs):\n        raise NotImplementedError(\"How these layers are wired is not stored in the weights.\")\n"
        ));
        format!("{cls}()")
    }
    let mut state = State { classes: HashMap::new(), taken: HashSet::from([root_name.to_string()]), blocks: Vec::new() };
    build(&mut state, &[], &tree(tensors), Some(root_name));
    if state.blocks.iter().any(|b| b.contains("Scale(")) {
        state.blocks.insert(0, t::SCALE.to_string());
    }
    state.blocks.join("\n\n")
}

// -- what kind of model, and so what kind of training -------------------------------------------

/// (the class to build, what it is trained to do) for a transformers configuration.
pub fn task(config: &Json) -> (String, &'static str) {
    let name = config
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str)
        .filter(|s| is_identifier(s))
        .unwrap_or("");
    if name.is_empty() {
        return ("AutoModel".into(), "other");
    }
    let kind = if name.ends_with("ForCausalLM") || name.ends_with("LMHeadModel") {
        "causal"
    } else if name.ends_with("ForMaskedLM") {
        "masked"
    } else if name.ends_with("ForConditionalGeneration") {
        let two_part = config.get("is_encoder_decoder").and_then(Json::as_bool) == Some(true) || config.get("decoder_start_token_id").is_some();
        if two_part {
            "seq2seq"
        } else {
            "causal"
        }
    } else {
        "other"
    };
    (name.to_string(), kind)
}

fn context(config: &Json) -> i64 {
    let text = config.get("text_config").cloned().unwrap_or_else(Json::object);
    for scope in [config, &text] {
        for key in ["max_position_embeddings", "n_positions", "n_ctx", "max_seq_len"] {
            if let Some(v) = scope.get(key).and_then(Json::as_i64).filter(|&v| v > 0) {
                return v;
            }
        }
    }
    1024
}

fn dtype(source: &dyn Source) -> &'static str {
    let mut counts: Vec<(&str, u64)> = Vec::new();
    for info in source.tensors() {
        match counts.iter_mut().find(|(d, _)| *d == info.dtype) {
            Some(slot) => slot.1 += info.numel(),
            None => counts.push((info.dtype.as_str(), info.numel())),
        }
    }
    // The first of the most common, as Python's max() picks.
    let most = counts.iter().map(|(_, n)| *n).max().unwrap_or(0);
    match counts.iter().find(|(_, n)| *n == most).map(|(d, _)| *d) {
        Some("bfloat16") => "bfloat16",
        Some("float16") => "float16",
        _ => "float32",
    }
}

fn cell(id: &str, title: &str, explain: &str, code: &str) -> Json {
    obj! { "id" => id, "title" => title, "explain" => explain, "code" => format!("{}\n", code.trim_end()) }
}

fn model_name(source: &dyn Source) -> String {
    let path = source.path();
    let name = if path.is_file() { path.file_stem() } else { path.file_name() };
    name.map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into())
}

fn weight_files(source: &dyn Source) -> Vec<String> {
    let path = source.path();
    if path.is_file() {
        return if path.extension().is_some_and(|e| e == "safetensors") { vec![path.display().to_string()] } else { vec![] };
    }
    let mut files: Vec<String> = std::fs::read_dir(path)
        .map(|r| r.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).map(|p| p.display().to_string()).collect())
        .unwrap_or_default();
    files.sort();
    files
}

fn has_tokenizer(folder: &Path) -> bool {
    ["tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt"].iter().any(|n| folder.join(n).is_file())
}

fn py_list(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|s| py_str(s)).collect::<Vec<_>>().join(", "))
}

const SETTINGS_EXPLAIN: &str = "Where your data is, where the result goes, and the training recipe. The recipe is a starting point: a weights file does not record how it was trained.";
const OWN_DATA: &str = "What this model is trained on depends on its purpose, which the file does not state, so this cell is yours to fill in.";
const COMPARE_EXPLAIN: &str = "Confirms the result has the same tensors with the same shapes as the original file.";

fn library_cells(source: &dyn Source) -> Vec<Json> {
    let mut config = source.config();
    config.remove("_name_or_path");
    config.remove("transformers_version");
    config.remove("quantization_config");
    if let Json::Object(entries) = &mut config {
        for (k, v) in entries.iter_mut() {
            if k == "text_config" || k == "vision_config" {
                v.remove("quantization_config");
            }
        }
    }
    let (cls, kind) = task(&config);
    let ctor = if cls.starts_with("AutoModel") { format!("{cls}.from_config") } else { cls.clone() };
    let limit = context(&config);
    let text = matches!(kind, "causal" | "masked" | "seq2seq");
    let mut cells = vec![
        cell("setup", "1. Settings", SETTINGS_EXPLAIN, &fill(t::SETUP, &[("name", model_name(source)), ("context", limit.min(1024).to_string()), ("limit", crate::scan::thousands(limit as u64))])),
        cell(
            "architecture",
            "2. The architecture",
            &format!("Builds {cls} from the model's own configuration, with new random weights. This is the cell ModelDive can check against the file."),
            &fill(t::LIBRARY_ARCHITECTURE, &[("config", literal(&config)), ("cls", ctor)]),
        ),
        cell("create", "3. Create the model", "An untrained copy of the architecture, moved to your hardware.", t::CREATE),
    ];
    if text {
        let vocabulary = config.get("vocab_size").or_else(|| config.at(&["text_config", "vocab_size"])).map_or_else(|| "32000".to_string(), py_flat);
        let folder = source.folder();
        let explain = format!(
            "Turns text into the token numbers the model reads.{}",
            if has_tokenizer(&folder) { "" } else { " This folder has no tokenizer files, so point it at one." }
        );
        cells.push(cell("tokenizer", "4. The tokenizer", &explain, &fill(t::TOKENIZER, &[("folder", py_str(&folder.display().to_string())), ("vocabulary", vocabulary)])));
    }
    let (data, explain) = if kind == "seq2seq" {
        (t::SEQ2SEQ_DATA.to_string(), "Reads pairs of input and output text and turns them into batches.")
    } else if text {
        (format!("{}\n\n{}", t::TEXT_DATA, if kind == "masked" { t::MASKED_BATCH } else { t::CAUSAL_BATCH }), "Reads your text, turns it into tokens, and cuts it into training examples.")
    } else {
        (format!("dataset = []  # your examples\n\n\n{}", t::OTHER_BATCH), OWN_DATA)
    };
    cells.push(cell("data", &format!("{}. The data", cells.len() + 1), explain, &data));
    cells.push(cell(
        "train",
        &format!("{}. Train", cells.len() + 1),
        "The standard loop: predict, measure the error, adjust the weights; with warm-up, a falling learning rate and gradient clipping.",
        &fill(t::TRAIN, &[("loss", "model(**batch).loss".into())]),
    ));
    cells.push(cell(
        "save",
        &format!("{}. Save", cells.len() + 1),
        "Writes the trained model in the same layout as the original.",
        &fill(t::LIBRARY_SAVE, &[("dtype", dtype(source).into()), ("tokenizer", if text { "tokenizer.save_pretrained(OUT)\n".into() } else { String::new() })]),
    ));
    let files = weight_files(source);
    if !files.is_empty() {
        cells.push(cell("compare", &format!("{}. Compare with the original", cells.len() + 1), COMPARE_EXPLAIN, &fill(t::COMPARE, &[("files", py_list(&files))])));
    }
    cells
}

fn skeleton_cells(source: &dyn Source) -> Vec<Json> {
    let architecture = fill(t::SKELETON_ARCHITECTURE, &[("classes", skeleton(source.tensors(), "Model")), ("root", "Model".into())]);
    let mut cells = vec![
        cell("setup", "1. Settings", SETTINGS_EXPLAIN, &fill(t::SETUP, &[("name", model_name(source)), ("context", "1024".into()), ("limit", "1,024".into())])),
        cell(
            "architecture",
            "2. The layers",
            "Every layer in the file, declared with its exact name and shape. How the layers are connected (the forward pass) is not stored in weights, so each forward method is left for you to write.",
            &architecture,
        ),
        cell("create", "3. Create the model", "An untrained copy of the layers, moved to your hardware.", t::CREATE),
        cell("data", "4. The data", OWN_DATA, &format!("dataset = []  # your examples\n\n\n{}", t::OTHER_BATCH)),
        cell(
            "train",
            "5. Train",
            "The standard loop. It needs the forward methods above and a loss that suits the task.",
            &fill(t::TRAIN, &[("loss", "model(batch[\"inputs\"]).sub(batch[\"targets\"]).pow(2).mean()  # replace with your loss".into())]),
        ),
        cell("save", "6. Save", "Writes the trained weights under the original names.", &fill(t::SKELETON_SAVE, &[("dtype", dtype(source).into())])),
    ];
    let files = weight_files(source);
    if !files.is_empty() {
        cells.push(cell("compare", "7. Compare with the original", COMPARE_EXPLAIN, &fill(t::COMPARE, &[("files", py_list(&files))])));
    }
    cells
}

fn native(source: &dyn Source) -> bool {
    source.format().split('+').all(|p| NATIVE_FORMATS.contains(&p))
}

fn approach(source: &dyn Source) -> &'static str {
    let config = source.config();
    let library = config.get("model_type").and_then(Json::as_str).is_some()
        && config.get("components").is_none()
        && config.get("_class_name").is_none()
        && (native(source) || source.format() == "mlx");
    if library {
        "library"
    } else {
        "skeleton"
    }
}

/// The cells that rebuild `source`, and what can and cannot be promised about them.
pub fn generate(source: &dyn Source) -> Result<Json> {
    if source.tensors().is_empty() {
        bail!("This model has no tensors to write code for.");
    }
    let approach = approach(source);
    let config = source.config();
    let cells = if approach == "library" { library_cells(source) } else { skeleton_cells(source) };
    let (cls, kind) = if approach == "library" { task(&config) } else { ("Model".to_string(), "other") };
    let mut notes = vec![
        "Run on the same data with the same recipe, this code trains a model with this architecture. It does not copy anything from the original weights.".to_string(),
        "The exact numbers in the original also depend on things no weights file records: the learning rate and schedule, the batch size, the order of the data, the random seed and the hardware. Without those the result is a model of the same kind and shape, not the same numbers.".to_string(),
    ];
    if approach == "skeleton" {
        let reason = if config.get("components").is_some() {
            "This is a pipeline of several models"
        } else if config.get("_class_name").is_some() {
            "This is part of an image or video generator, which the transformers library does not build"
        } else {
            "No configuration naming a known architecture came with these weights"
        };
        notes.insert(0, format!("{reason}, so the layers are declared from the tensor names and shapes alone. Their names and shapes are exact; how data flows through them is not stored in a weights file and is left for you to write."));
    } else if kind == "other" {
        notes.push("What this model is trained to do is not stated in its files, so the data cell is left to you.".into());
    }
    let filename: String = model_name(source).chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '-' }).collect();
    let filename = filename.trim_matches('-').to_string();
    Ok(obj! {
        "approach" => approach,
        "class" => cls,
        "task" => kind,
        "checkable" => approach == "skeleton" || native(source),
        "cells" => Json::Array(cells),
        "notes" => notes,
        "filename" => if filename.is_empty() { "model".to_string() } else { filename },
    })
}

/// The Python that runs the check, found on the system: `MODELDIVE_PYTHON`, else `python3`.
fn python() -> String {
    std::env::var("MODELDIVE_PYTHON").unwrap_or_else(|_| "python3".into())
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn create_unique_temp_dir() -> Result<TempDirGuard> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..32 {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let folder = base.join(format!("modeldive-code-{pid}-{nanos}-{seq}"));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&folder) {
            Ok(()) => return Ok(TempDirGuard(folder)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    bail!("Failed to create a unique temporary directory for code verification.")
}

/// Run the architecture cell and compare the parameters it creates with those in the file.
/// This needs Python with PyTorch (and transformers, for the library approach) on the computer.
pub fn check(source: &dyn Source) -> Result<Json> {
    let generated = generate(source)?;
    if generated.get("checkable").and_then(Json::as_bool) != Some(true) {
        bail!("This model is stored as {}, which renames and repacks its tensors, so they cannot be compared one for one with what PyTorch creates.", source.format());
    }
    let code = generated
        .get("cells")
        .and_then(Json::as_array)
        .and_then(|c| c.iter().find(|c| c.get("id").and_then(Json::as_str) == Some("architecture")))
        .and_then(|c| c.get("code").and_then(Json::as_str))
        .unwrap_or("")
        .to_string();
    let folder = create_unique_temp_dir()?;
    let script = folder.0.join("architecture.py");
    std::fs::write(&script, code + t::HARNESS)?;
    let run = std::process::Command::new(python()).arg(&script).current_dir(&folder.0).output();
    drop(folder);
    let run = run.map_err(|e| Error::new(format!("Checking the code needs Python with PyTorch installed ({e}).")))?;
    let stdout = String::from_utf8_lossy(&run.stdout);
    let marker = stdout.lines().find(|l| l.starts_with("MODELDIVE-CHECK"));
    let Some(marker) = marker.filter(|_| run.status.success()) else {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let mut error = stderr.trim().lines().last().unwrap_or("no output").to_string();
        if error.contains("No module named") {
            error += ". Install PyTorch and transformers for that Python (or set MODELDIVE_PYTHON).";
        }
        bail!("The architecture code did not run: {error}");
    };
    let built = Json::parse(&marker["MODELDIVE-CHECK".len()..])?;
    let shape_of = |v: &Json| -> Vec<u64> { v.as_array().unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|d| d as u64).collect() };
    let mut mine: BTreeMap<String, Vec<u64>> = built.get("tensors").and_then(Json::as_object).unwrap_or(&[]).iter().map(|(k, v)| (k.clone(), shape_of(v))).collect();
    let theirs: BTreeMap<String, Vec<u64>> = source.tensors().iter().map(|t| (t.name.clone(), t.shape.clone())).collect();
    let tied: Vec<(String, String)> = built.get("tied").and_then(Json::as_object).unwrap_or(&[]).iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect();
    for (alias, kept) in &tied {
        if theirs.contains_key(alias) && mine.contains_key(kept) && !theirs.contains_key(kept) {
            let v = mine.remove(kept).unwrap();
            mine.insert(alias.clone(), v);
        }
    }
    let tied_names: HashSet<&String> = tied.iter().map(|(a, _)| a).collect();
    let missing: Vec<&String> = theirs.keys().filter(|n| !mine.contains_key(*n) && !tied_names.contains(n)).collect();
    let extra: Vec<&String> = mine.keys().filter(|n| !theirs.contains_key(*n)).collect();
    let different: Vec<&String> = mine.keys().filter(|n| theirs.get(*n).is_some_and(|s| s != &mine[*n])).collect();
    let common = mine.keys().filter(|n| theirs.contains_key(*n)).count();
    let exact = missing.is_empty() && extra.is_empty() && different.is_empty();
    let product = |s: &Vec<u64>| s.iter().product::<u64>();
    let (in_code, in_file): (u64, u64) = (mine.values().map(product).sum(), theirs.values().map(product).sum());
    let verdict = if exact {
        "exact"
    } else if in_code == in_file && different.is_empty() {
        "renamed"
    } else if extra.is_empty() && different.is_empty() {
        "subset"
    } else {
        "different"
    };
    Ok(obj! {
        "verdict" => verdict, "exact" => exact, "matched" => common - different.len(),
        "in_file" => theirs.len(), "in_code" => mine.len(), "parameters" => in_code, "file_parameters" => in_file,
        "missing" => missing.iter().take(50).map(|s| Json::from(s.as_str())).collect::<Vec<_>>(),
        "extra" => extra.iter().take(50).map(|s| Json::from(s.as_str())).collect::<Vec<_>>(),
        "different" => Json::Array(different.iter().take(50).map(|n| obj! { "name" => n.as_str(), "file" => theirs[*n].clone(), "code" => mine[*n].clone() }).collect()),
        "counts" => obj! { "missing" => missing.len(), "extra" => extra.len(), "different" => different.len() },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSource {
        cfg: Json,
        infos: Vec<TensorInfo>,
    }

    impl Source for MockSource {
        fn path(&self) -> &Path {
            Path::new("mock.safetensors")
        }
        fn format(&self) -> String {
            "safetensors".into()
        }
        fn config(&self) -> Json {
            self.cfg.clone()
        }
        fn tensors(&self) -> &[TensorInfo] {
            &self.infos
        }
        fn read_range(&self, _: &str, _: u64, _: u64) -> Result<Vec<f32>> {
            unreachable!()
        }
    }

    fn dummy_tensors() -> Vec<TensorInfo> {
        vec![TensorInfo::new("model.embed_tokens.weight", vec![100, 16], "bfloat16", 3200)]
    }

    fn cell_code(out: &Json, id: &str) -> String {
        out.get("cells")
            .and_then(Json::as_array)
            .and_then(|c| c.iter().find(|x| x.get("id").and_then(Json::as_str) == Some(id)))
            .and_then(|c| c.get("code").and_then(Json::as_str))
            .unwrap_or("")
            .to_string()
    }

    #[test]
    fn py_float_and_py_str_emit_valid_python_literals() {
        assert_eq!(py_float(f64::NAN), "float('nan')");
        assert_eq!(py_float(f64::INFINITY), "float('inf')");
        assert_eq!(py_float(f64::NEG_INFINITY), "float('-inf')");
        assert_eq!(py_str("line1\r\nline2\0"), "'line1\\r\\nline2\\x00'");
    }

    #[test]
    fn automodel_uses_from_config_and_strips_quantization_config() {
        let src = MockSource {
            cfg: obj! {
                "model_type" => "llama",
                "hidden_size" => 64,
                "quantization_config" => obj! { "quant_method" => "fp8" },
                "text_config" => obj! { "hidden_size" => 64, "quantization_config" => obj! { "quant_method" => "awq" } },
            },
            infos: dummy_tensors(),
        };
        let out = generate(&src).unwrap();
        let arch = cell_code(&out, "architecture");
        assert!(arch.contains("transformers.AutoModel.from_config(config)"), "arch={arch}");
        assert!(!arch.contains("quantization_config"), "quantization_config should be stripped: {arch}");
    }

    #[test]
    fn masked_batch_checks_mask_token_and_uses_80_10_10_and_train_flushes_trailing() {
        let src = MockSource {
            cfg: obj! {
                "model_type" => "bert",
                "architectures" => vec!["BertForMaskedLM"],
                "vocab_size" => 30522,
                "max_position_embeddings" => 512,
            },
            infos: dummy_tensors(),
        };
        let out = generate(&src).unwrap();
        let arch = cell_code(&out, "architecture");
        assert!(arch.contains("transformers.BertForMaskedLM(config)"), "arch={arch}");
        let data = cell_code(&out, "data");
        assert!(data.contains("tokenizer.mask_token_id is None"), "missing mask_token_id guard");
        assert!(data.contains("roll < 0.8") && data.contains("roll < 0.9"), "missing 80/10/10 BERT masking");
        let train = cell_code(&out, "train");
        assert!(train.contains("torch.cuda.is_bf16_supported()"), "missing safe bf16 autocast guard");
        assert!(train.contains("if pending > 0:") && train.contains("ACCUMULATE / pending"), "missing trailing grad-accum flush");
    }

    #[test]
    fn unique_temp_dir_creates_distinct_and_cleans_up() {
        let a = create_unique_temp_dir().unwrap();
        let b = create_unique_temp_dir().unwrap();
        assert_ne!(a.0, b.0);
        assert!(a.0.is_dir() && b.0.is_dir());
        let pa = a.0.clone();
        drop(a);
        drop(b);
        assert!(!pa.exists());
    }
}
