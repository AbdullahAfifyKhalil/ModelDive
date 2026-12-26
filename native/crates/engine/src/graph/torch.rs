//! Networks from PyTorch files that carry no graph: the architecture is rebuilt as an ONNX-style
//! graph from what the file records.
//!
//! Most is known when `torch.save(model)` stored the whole module: the pickled module tree gives
//! every layer's class and settings (kernel, stride, padding, activation, pooling) in the order they
//! were registered. A plain state dict gives only tensor names and shapes; then the layers are
//! recognised from those (`nn.LSTM` / `nn.GRU` / `nn.RNN` stacks with an optional embedding and
//! linear head, MLPs, sequential CNNs), settings saved beside the weights (`{"hparams": …}`, a
//! config.json) are read, and the pooling between the convolutions and the first linear layer is
//! worked out from the shapes: the flattened size the first linear layer takes must equal
//! channels × height × width after the convolutions. What still cannot be known (the activation;
//! max or average pooling; which of several fitting layouts) is a choice the caller can make
//! (`Choices`); every fact is reported with where it came from (`Guess`).

use std::collections::HashMap;
use std::sync::Arc;

use super::{Family, Network, Node, Port, Tensor};

mod script;
use modeldive_core::{bail, obj, Json, Result, Source, TensorInfo};

/// An activation between layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Relu,
    LeakyRelu,
    Gelu,
    Silu,
    Tanh,
    Sigmoid,
    Elu,
    None,
}

impl Act {
    pub const ALL: [Act; 8] = [Act::Relu, Act::LeakyRelu, Act::Gelu, Act::Silu, Act::Tanh, Act::Sigmoid, Act::Elu, Act::None];
    pub fn title(self) -> &'static str {
        match self {
            Act::Relu => "ReLU",
            Act::LeakyRelu => "LeakyReLU",
            Act::Gelu => "GELU",
            Act::Silu => "SiLU",
            Act::Tanh => "tanh",
            Act::Sigmoid => "sigmoid",
            Act::Elu => "ELU",
            Act::None => "none",
        }
    }
    fn op(self) -> Option<&'static str> {
        Some(match self {
            Act::Relu => "Relu",
            Act::LeakyRelu => "LeakyRelu",
            Act::Gelu => "Gelu",
            Act::Silu => "Swish",
            Act::Tanh => "Tanh",
            Act::Sigmoid => "Sigmoid",
            Act::Elu => "Elu",
            Act::None => return None,
        })
    }
    /// An activation named in a config ("relu", "gelu_new", "leaky_relu", "swish"…).
    pub fn parse(s: &str) -> Option<Act> {
        let s = s.to_ascii_lowercase().replace(['-', ' '], "_");
        let s = s.rsplit('.').next().unwrap_or(&s).to_string();
        Some(match s.as_str() {
            "relu" | "relu6" => Act::Relu,
            "leaky_relu" | "leakyrelu" | "lrelu" => Act::LeakyRelu,
            "silu" | "swish" => Act::Silu,
            "tanh" => Act::Tanh,
            "sigmoid" => Act::Sigmoid,
            "elu" => Act::Elu,
            "none" | "linear" | "identity" => Act::None,
            g if g.starts_with("gelu") => Act::Gelu,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    Max,
    Avg,
}

/// What the person chose where the file is silent. `None` keeps what was inferred or assumed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Choices {
    pub activation: Option<Act>,
    pub pool: Option<PoolKind>,
    /// Which of the CNN layouts that fit the shapes (`TorchInfo::layouts`).
    pub layout: Option<usize>,
    /// Run a pickled model's layers in registration order although nothing shows that is how
    /// its forward() wires them.
    pub chain: bool,
}

/// How a fact about the rebuilt network is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    /// Stored in the file (pickled modules, saved settings, config.json).
    Recorded,
    /// Worked out from tensor shapes.
    Inferred,
    /// Not known; a default was taken.
    Assumed,
    /// Set by the person.
    Chosen,
}

#[derive(Debug, Clone)]
pub struct Guess {
    /// "activation", "pooling", "layout", "input size", "layer order"…
    pub what: &'static str,
    pub value: String,
    pub how: How,
}

/// What was rebuilt from a graph-less PyTorch file, and what can still be chosen.
#[derive(Debug, Clone, Default)]
pub struct TorchInfo {
    pub guesses: Vec<Guess>,
    /// The activation in use, when it can be chosen (it was not fixed by pickled modules).
    pub activation: Option<Act>,
    /// The pooling kind in use, when it can be chosen.
    pub pool: Option<PoolKind>,
    /// CNN layouts (padding, pooling placement, input size) that fit the shapes; one is in use.
    pub layouts: Vec<String>,
    pub layout: usize,
    /// A pickled model whose forward() is not in the file and whose containers are not all
    /// nn.Sequential: its layers in registration order may not be what it computes. Running it
    /// needs the explicit "plain chain anyway" choice (`Choices::chain`).
    pub unverified_chain: bool,
}

// ---------------------------------------------------------------------------------------------
// Reading what the file says

/// A layer of a state dict: its prefix and its tensors by suffix ("weight", "bias"…).
struct Module<'a> {
    prefix: String,
    parts: Vec<(&'a str, &'a TensorInfo)>,
}

impl<'a> Module<'a> {
    fn get(&self, suffix: &str) -> Option<&'a TensorInfo> {
        self.parts.iter().find(|(s, _)| *s == suffix).map(|(_, t)| *t)
    }
}

fn modules(tensors: &[TensorInfo]) -> Vec<Module<'_>> {
    let mut out: Vec<Module> = Vec::new();
    for t in tensors {
        let (prefix, suffix) = t.name.rsplit_once('.').unwrap_or(("", t.name.as_str()));
        match out.iter_mut().find(|m| m.prefix == prefix) {
            Some(m) => m.parts.push((suffix, t)),
            None => out.push(Module { prefix: prefix.to_string(), parts: vec![(suffix, t)] }),
        }
    }
    out
}

fn find<'a>(tensors: &'a [TensorInfo], name: &str) -> Option<&'a TensorInfo> {
    tensors.iter().find(|t| t.name == name)
}

/// Settings saved beside the weights: top-level values of the checkpoint, dicts like `hparams`,
/// and a config.json next to the file. Keys are lower-cased; nested keys keep their last part.
fn hints(source: &dyn Source) -> HashMap<String, Json> {
    fn walk(j: &Json, depth: usize, out: &mut HashMap<String, Json>) {
        for (k, v) in j.as_object().unwrap_or(&[]) {
            if k == "modules" {
                continue;
            }
            match v {
                Json::Object(_) => {
                    if depth < 2 {
                        walk(v, depth + 1, out)
                    }
                }
                _ => {
                    out.entry(k.to_ascii_lowercase()).or_insert_with(|| v.clone());
                }
            }
        }
    }
    let mut out = HashMap::new();
    walk(&source.metadata(), 0, &mut out);
    walk(&source.config(), 0, &mut out);
    out
}

fn hint_act(h: &HashMap<String, Json>) -> Option<(Act, String)> {
    ["activation", "act", "act_fn", "activation_fn", "activation_function", "hidden_act", "nonlinearity", "non_linearity", "act_layer"]
        .iter()
        .find_map(|k| h.get(*k).and_then(Json::as_str).and_then(|s| Act::parse(s).map(|a| (a, format!("{k} = {s}")))))
}

fn hint_pool(h: &HashMap<String, Json>) -> Option<(PoolKind, String)> {
    ["pool", "pooling", "pool_type", "pooling_type", "pool_kind"].iter().find_map(|k| {
        let s = h.get(*k).and_then(Json::as_str)?.to_ascii_lowercase();
        let kind = if s.contains("avg") || s.contains("mean") || s.contains("average") {
            PoolKind::Avg
        } else if s.contains("max") {
            PoolKind::Max
        } else {
            return None;
        };
        Some((kind, format!("{k} = {s}")))
    })
}

fn hint_size(h: &HashMap<String, Json>) -> Option<usize> {
    ["input_size", "image_size", "img_size", "resolution"].iter().find_map(|k| match h.get(*k)? {
        Json::Int(v) if (8..=1024).contains(v) => Some(*v as usize),
        Json::Array(a) => a.last().and_then(Json::as_i64).filter(|v| (8..=1024).contains(v)).map(|v| v as usize),
        _ => None,
    })
}

// ---------------------------------------------------------------------------------------------
// State-dict plans

struct Recurrent {
    prefix: String,
    gates: usize,
    layers: usize,
    dirs: usize,
    hidden: usize,
    features: usize,
    embedding: Option<String>,
    head: Vec<(String, Option<String>)>,
}

struct Conv {
    weight: String,
    bias: Option<String>,
    /// Batch norm after it: (weight, bias, running_mean, running_var).
    norm: Option<[String; 4]>,
    k: usize,
}

/// Where pooling goes in a sequential CNN, and how its end meets the first linear layer.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Layout {
    size: usize,
    pad_same: bool,
    /// Pool 2×2 after every `every`-th convolution (0: never).
    every: usize,
    end: End,
}

/// How the last feature map becomes a vector.
#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    Flatten,
    Global,
    /// Adaptive average pooling to k×k.
    Adaptive(usize),
}

impl Layout {
    fn describe(&self) -> String {
        let pad = if self.pad_same { "same padding" } else { "no padding" };
        let pool = match self.every {
            0 => "no pooling".to_string(),
            1 => "2×2 pool after each conv".to_string(),
            n => format!("2×2 pool after every {n} convs"),
        };
        let end = match self.end {
            End::Flatten => format!("flatten, {}² input", self.size),
            End::Global => "global average pool".to_string(),
            End::Adaptive(k) => format!("adaptive pool to {k}×{k}"),
        };
        format!("{pad}, {pool}, {end}")
    }
    /// The side of the last feature map.
    fn side(&self, convs: &[Conv]) -> isize {
        let mut h = self.size as isize;
        for (i, c) in convs.iter().enumerate() {
            h = h + if self.pad_same { 2 * (c.k as isize / 2) } else { 0 } - c.k as isize + 1;
            if self.every > 0 && (i + 1) % self.every == 0 {
                h /= 2;
            }
        }
        h
    }
}

enum Plan {
    Recurrent(Recurrent),
    Mlp(Vec<(String, Option<String>)>),
    Cnn { convs: Vec<Conv>, layouts: Vec<Layout>, head: Vec<(String, Option<String>)> },
}

/// A chain of linear layers starting `cols` wide, in file order, skipping the names in `used`.
fn linear_chain(mods: &[Module], mut cols: u64, used: &[&str]) -> Vec<(String, Option<String>)> {
    let mut chain = Vec::new();
    for m in mods {
        let Some(w) = m.get("weight") else { continue };
        if used.contains(&w.name.as_str()) || w.shape.len() != 2 || w.shape[1] != cols || m.get("running_mean").is_some() {
            continue;
        }
        let bias = m.get("bias").filter(|b| b.shape == [w.shape[0]]).map(|b| b.name.clone());
        chain.push((w.name.clone(), bias));
        cols = w.shape[0];
    }
    chain
}

/// Every layout under which the convolutions end exactly `cols` wide.
fn layouts(convs: &[Conv], channels: usize, c_in: usize, cols: usize, size_hint: Option<usize>) -> Vec<Layout> {
    let mut sizes: Vec<usize> = size_hint.into_iter().collect();
    sizes.extend(if c_in == 1 { [28, 32, 64, 96, 128, 224, 256] } else { [32, 224, 64, 96, 128, 256, 28] });
    let mut out: Vec<Layout> = Vec::new();
    let push = |l: Layout, out: &mut Vec<Layout>| {
        if !out.iter().any(|o| o.describe() == l.describe()) {
            out.push(l);
        }
    };
    for pad_same in [true, false] {
        for every in [1usize, 2, 0, 3] {
            if every > convs.len() {
                continue;
            }
            for &size in &sizes {
                let l = Layout { size, pad_same, every, end: End::Flatten };
                let h = l.side(convs);
                if h > 0 && channels * (h * h) as usize == cols {
                    push(l, &mut out);
                    break;
                }
            }
        }
    }
    let default = size_hint.unwrap_or(if c_in == 1 { 28 } else { 224 });
    if cols == channels {
        for every in [1usize, 0] {
            push(Layout { size: default, pad_same: true, every, end: End::Global }, &mut out);
        }
    } else if cols.is_multiple_of(channels) {
        let k = ((cols / channels) as f32).sqrt().round() as usize;
        if k * k * channels == cols && k > 1 {
            for every in [1usize, 0] {
                let l = Layout { size: default, pad_same: true, every, end: End::Adaptive(k) };
                if l.side(convs) >= k as isize {
                    push(l, &mut out);
                }
            }
        }
    }
    out
}

fn plan(tensors: &[TensorInfo], size_hint: Option<usize>) -> Option<Plan> {
    let mods = modules(tensors);
    // Recurrent stacks.
    if let Some(ih) = tensors.iter().find(|t| t.name.ends_with("weight_ih_l0") && t.shape.len() == 2) {
        let prefix = ih.name.trim_end_matches("weight_ih_l0").to_string();
        let hh = find(tensors, &format!("{prefix}weight_hh_l0"))?;
        let hidden = hh.shape[1] as usize;
        let gates = ih.shape[0] as usize / hidden.max(1);
        if !matches!(gates, 1 | 3 | 4) {
            return None;
        }
        let layers = (0..).take_while(|k| find(tensors, &format!("{prefix}weight_ih_l{k}")).is_some()).count();
        let dirs = if find(tensors, &format!("{prefix}weight_ih_l0_reverse")).is_some() { 2 } else { 1 };
        let features = ih.shape[1] as usize;
        let rnn_names: Vec<&str> = tensors.iter().filter(|t| t.name.starts_with(&prefix) && t.name[prefix.len()..].contains("_l")).map(|t| t.name.as_str()).collect();
        let embedding = tensors
            .iter()
            .find(|t| t.shape.len() == 2 && t.shape[1] as usize == features && !rnn_names.contains(&t.name.as_str()) && (t.name.contains("embed") || t.name.contains("emb.") || t.name.starts_with("encoder.")))
            .map(|t| t.name.clone());
        let mut used = rnn_names.clone();
        if let Some(e) = &embedding {
            used.push(e);
        }
        let head = linear_chain(&mods, (dirs * hidden) as u64, &used);
        return Some(Plan::Recurrent(Recurrent { prefix, gates, layers, dirs, hidden, features, embedding, head }));
    }
    let convs: Vec<&Module> = mods.iter().filter(|m| m.get("weight").is_some_and(|w| w.shape.len() == 4)).collect();
    if convs.is_empty() {
        // An MLP: every weight is a linear layer, chained.
        let first = mods.iter().find_map(|m| m.get("weight").filter(|w| w.shape.len() == 2))?;
        let chain = linear_chain(&mods, first.shape[1], &[]);
        let all = mods.iter().filter(|m| m.get("weight").is_some()).count();
        return (chain.len() == all && !chain.is_empty()).then_some(Plan::Mlp(chain));
    }
    // A sequential CNN.
    let mut list = Vec::new();
    let mut channels = convs[0].get("weight")?.shape[1];
    let c_in = channels as usize;
    for (i, m) in mods.iter().enumerate() {
        let Some(w) = m.get("weight") else { continue };
        if w.shape.len() != 4 {
            continue;
        }
        if w.shape[1] != channels || w.shape[2] != w.shape[3] {
            return None;
        }
        channels = w.shape[0];
        let norm = mods.get(i + 1).filter(|n| n.get("running_mean").is_some_and(|r| r.shape == [channels])).and_then(|n| {
            Some([n.get("weight")?.name.clone(), n.get("bias")?.name.clone(), n.get("running_mean")?.name.clone(), n.get("running_var")?.name.clone()])
        });
        list.push(Conv { weight: w.name.clone(), bias: m.get("bias").map(|b| b.name.clone()), norm, k: w.shape[2] as usize });
    }
    let used: Vec<&str> = list.iter().map(|c| c.weight.as_str()).collect();
    let first_linear = mods.iter().find_map(|m| m.get("weight").filter(|w| w.shape.len() == 2 && !used.contains(&w.name.as_str())))?;
    let cols = first_linear.shape[1] as usize;
    let head = linear_chain(&mods, cols as u64, &used);
    let fits = layouts(&list, channels as usize, c_in, cols, size_hint);
    (!fits.is_empty()).then_some(Plan::Cnn { convs: list, layouts: fits, head })
}

/// What a graph-less PyTorch file holds, when it is a network ModelDive can build.
pub fn recognize(source: &dyn Source) -> Option<(Family, String)> {
    if let Some(known) = super::trained::recognize(source) {
        return Some(known);
    }
    if source.metadata().get("torchscript_code").is_some() {
        return script::build(source).ok().map(|net| (net.family, format!("a TorchScript model, {} layers", net.layers())));
    }
    if let Some(mods) = pickled_modules(source) {
        if let Ok(net) = from_modules(source, &mods) {
            return Some((net.family, format!("a whole pickled model, {} layers", net.layers())));
        }
    }
    Some(match plan(source.tensors(), None)? {
        Plan::Recurrent(r) => {
            let cell = match r.gates {
                4 => "LSTM",
                3 => "GRU",
                _ => "RNN",
            };
            let dirs = if r.dirs == 2 { "bidirectional " } else { "" };
            let emb = if r.embedding.is_some() { " with an embedding" } else { "" };
            (Family::Recurrent, format!("{} {dirs}{cell} layer(s) of {} units{emb}", r.layers, r.hidden))
        }
        Plan::Mlp(chain) => (Family::Mlp, format!("{} linear layers", chain.len())),
        Plan::Cnn { convs, head, .. } => (Family::Convolutional, format!("{} convolutions and {} linear layers", convs.len(), head.len())),
    })
}

// ---------------------------------------------------------------------------------------------
// Building

/// Turns tensors into the ONNX layouts the graph needs.
struct Builder<'a> {
    source: &'a dyn Source,
    weights: HashMap<String, Arc<Tensor>>,
    nodes: Vec<Node>,
}

impl Builder<'_> {
    fn read(&self, name: &str) -> Result<Tensor> {
        let v = self.source.read(name)?;
        Ok(Tensor::new(v.shape, v.data))
    }
    fn keep(&mut self, name: &str) -> Result<String> {
        if !self.weights.contains_key(name) {
            let t = self.read(name)?;
            self.weights.insert(name.to_string(), Arc::new(t));
        }
        Ok(name.to_string())
    }
    fn put(&mut self, name: &str, t: Tensor) -> String {
        self.weights.insert(name.to_string(), Arc::new(t));
        name.to_string()
    }
    fn node(&mut self, op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: Json) {
        self.nodes.push(Node::new(name, op, inputs, outputs, attrs));
    }
    /// `x` through an activation (nothing for `Act::None`); returns the new value's name.
    fn act(&mut self, x: &str, layer: &str, act: Act) -> String {
        let Some(op) = act.op() else { return x.to_string() };
        let r = format!("{layer}.{}", op.to_lowercase());
        self.node(op, &r, &[x], &[&r], Json::object());
        r
    }
    /// Linear layers (Gemm, the activation between); returns the last output.
    fn head(&mut self, x: &str, chain: &[(String, Option<String>)], act: Act) -> Result<String> {
        let mut x = x.to_string();
        for (i, (w, b)) in chain.iter().enumerate() {
            let w = self.keep(w)?;
            let b = match b {
                Some(b) => self.keep(b)?,
                None => String::new(),
            };
            let layer = w.trim_end_matches(".weight").to_string();
            let out = if i + 1 == chain.len() { "output".to_string() } else { format!("{layer}.out") };
            self.node("Gemm", &layer, &[&x, &w, &b], &[&out], obj! { "transB" => 1 });
            x = out;
            if i + 1 < chain.len() {
                x = self.act(&x, &layer, act);
            }
        }
        Ok(x)
    }
}

/// Rows of `t` regrouped from PyTorch's gate order to ONNX's.
fn reorder(t: &Tensor, gates: usize, order: &[usize]) -> Vec<f32> {
    let rows = t.shape[0] / gates;
    let cols = t.data.len() / t.shape[0].max(1);
    let mut out = Vec::with_capacity(t.data.len());
    for &g in order {
        out.extend_from_slice(&t.data[g * rows * cols..(g + 1) * rows * cols]);
    }
    out
}

/// An `nn.LSTM` / `nn.GRU` / `nn.RNN` stack as ONNX nodes from `x` ([T, 1, F]); returns
/// (all steps of the last layer [T, 1, dirs·H], its final state [1, dirs·H]).
#[allow(clippy::too_many_arguments)]
fn recurrent_layers(b: &mut Builder, tensors: &[TensorInfo], prefix: &str, gates: usize, layers: usize, dirs: usize, hidden: usize, x: &str) -> Result<(String, String)> {
    let (cell, order): (&str, &[usize]) = match gates {
        4 => ("LSTM", &[0, 3, 1, 2]),
        3 => ("GRU", &[1, 0, 2]),
        _ => ("RNN", &[0]),
    };
    let mut x = x.to_string();
    let mut final_h = String::new();
    let base = prefix.trim_end_matches('.');
    for k in 0..layers {
        let (mut w, mut rr, mut bias) = (Vec::new(), Vec::new(), Vec::new());
        for d in 0..dirs {
            let suffix = if d == 1 { "_reverse" } else { "" };
            let ih = b.read(&format!("{prefix}weight_ih_l{k}{suffix}"))?;
            let hh = b.read(&format!("{prefix}weight_hh_l{k}{suffix}"))?;
            w.extend(reorder(&ih, gates, order));
            rr.extend(reorder(&hh, gates, order));
            for part in ["bias_ih", "bias_hh"] {
                let name = format!("{prefix}{part}_l{k}{suffix}");
                match find(tensors, &name) {
                    Some(_) => bias.extend(reorder(&b.read(&name)?, gates, order)),
                    None => bias.extend(std::iter::repeat_n(0.0, gates * hidden)),
                }
            }
        }
        let gh = gates * hidden;
        let feat = w.len() / (dirs * gh);
        let layer = if base.is_empty() { format!("l{k}") } else { format!("{base}.l{k}") };
        let wn = b.put(&format!("{layer}.W"), Tensor::new(vec![dirs, gh, feat], w));
        let rn = b.put(&format!("{layer}.R"), Tensor::new(vec![dirs, gh, hidden], rr));
        let bn = b.put(&format!("{layer}.B"), Tensor::new(vec![dirs, 2 * gh], bias));
        let (y, h) = (format!("{layer}.Y"), format!("{layer}.Y_h"));
        let direction = if dirs == 2 { "bidirectional" } else { "forward" };
        let mut attrs = obj! { "hidden_size" => hidden as i64, "direction" => direction };
        if cell == "GRU" {
            attrs.insert("linear_before_reset", 1);
        }
        b.node(cell, &layer, &[&x, &wn, &rn, &bn], &[&y, &h], attrs);
        let t = format!("{layer}.Yt");
        b.node("Transpose", &format!("{layer}.order"), &[&y], &[&t], obj! { "perm" => vec![0i64, 2, 1, 3] });
        let next = format!("{layer}.out");
        b.node("Reshape", &format!("{layer}.join"), &[&t], &[&next], obj! { "shape" => vec![0i64, 0, -1] });
        x = next;
        final_h = h;
    }
    // The last layer's final state, directions side by side.
    let f = if base.is_empty() { "final".to_string() } else { format!("{base}.final") };
    b.node("Transpose", &format!("{f}.order"), &[&final_h], &[&format!("{f}.t")], obj! { "perm" => vec![1i64, 0, 2] });
    b.node("Reshape", &f, &[&format!("{f}.t")], &[&format!("{f}.state")], obj! { "shape" => vec![1i64, -1] });
    Ok((x, format!("{f}.state")))
}

pub fn build(source: &dyn Source) -> Result<Network> {
    build_with(source, &Choices::default())
}

pub fn build_with(source: &dyn Source, choices: &Choices) -> Result<Network> {
    // A network trained in ModelDive records its own layers.
    if let Some(net) = super::trained::build(source) {
        return net;
    }
    // A TorchScript archive carries its forward() code: run that, never a guess.
    if source.metadata().get("torchscript_code").is_some() {
        return script::build(source);
    }
    if let Some(mods) = pickled_modules(source) {
        match from_modules(source, &mods) {
            Ok(net) => return Ok(net),
            Err(e) if plan(source.tensors(), None).is_none() => return Err(e),
            Err(_) => {}
        }
    }
    let tensors = source.tensors();
    let h = hints(source);
    let Some(plan) = plan(tensors, hint_size(&h)) else {
        // The reader knows why it could not make a graph: say that.
        if let Some(why) = source.metadata().get("graph_note").and_then(Json::as_str) {
            bail!("This model can be looked at but not run: {why}");
        }
        bail!("This file has no graph, and its tensors do not look like an LSTM/GRU stack, an MLP or a simple CNN")
    };
    let mut info = TorchInfo::default();
    // The activation: chosen, else recorded beside the weights, else ReLU.
    let act = match (choices.activation, hint_act(&h)) {
        (Some(a), _) => {
            info.guesses.push(Guess { what: "activation", value: a.title().into(), how: How::Chosen });
            a
        }
        (None, Some((a, why))) => {
            info.guesses.push(Guess { what: "activation", value: format!("{} ({why})", a.title()), how: How::Recorded });
            a
        }
        (None, None) => {
            info.guesses.push(Guess { what: "activation", value: "ReLU".into(), how: How::Assumed });
            Act::Relu
        }
    };
    info.activation = Some(act);
    let mut b = Builder { source, weights: HashMap::new(), nodes: Vec::new() };
    let (inputs, origin, last) = match plan {
        Plan::Recurrent(r) => {
            let mut inputs = Vec::new();
            let x = match &r.embedding {
                Some(e) => {
                    let e = b.keep(e)?;
                    inputs.push(Port { name: "tokens".into(), dims: vec![None], integer: true });
                    b.node("Gather", "embedding", &[&e, "tokens"], &["embedded"], obj! { "axis" => 0 });
                    "embedded".to_string()
                }
                None => {
                    inputs.push(Port { name: "sequence".into(), dims: vec![None, Some(r.features)], integer: false });
                    "sequence".to_string()
                }
            };
            b.node("Unsqueeze", "batch", &[&x], &["steps"], obj! { "axes" => vec![1i64] });
            let (_, state) = recurrent_layers(&mut b, tensors, &r.prefix, r.gates, r.layers, r.dirs, r.hidden, "steps")?;
            let last = if r.head.is_empty() { state } else { b.head(&state, &r.head, act)? };
            let cell = match r.gates {
                4 => "LSTM",
                3 => "GRU",
                _ => "RNN",
            };
            info.guesses.push(Guess { what: "head input", value: "the last step's state".into(), how: How::Assumed });
            if r.head.len() < 2 {
                // No activation anywhere to choose.
                info.activation = None;
                info.guesses.retain(|g| g.what != "activation");
            }
            let dirs = if r.dirs == 2 { "bidirectional " } else { "" };
            (inputs, format!("PyTorch {dirs}{cell} state dict ({} layers)", r.layers), last)
        }
        Plan::Mlp(chain) => {
            let cols = source.info(&chain[0].0)?.shape[1] as usize;
            let last = b.head("input", &chain, act)?;
            (vec![Port { name: "input".into(), dims: vec![Some(1), Some(cols)], integer: false }], format!("PyTorch MLP state dict ({} linear layers)", chain.len()), last)
        }
        Plan::Cnn { convs, layouts, head } => {
            let pick = choices.layout.filter(|&i| i < layouts.len()).unwrap_or(0);
            let lay = layouts[pick];
            info.layouts = layouts.iter().map(Layout::describe).collect();
            info.layout = pick;
            let word = |k: PoolKind| if k == PoolKind::Max { "max" } else { "average" };
            let kind = match (choices.pool, hint_pool(&h)) {
                (Some(k), _) => {
                    info.guesses.push(Guess { what: "pooling", value: word(k).into(), how: How::Chosen });
                    k
                }
                (None, Some((k, why))) => {
                    info.guesses.push(Guess { what: "pooling", value: format!("{} ({why})", word(k)), how: How::Recorded });
                    k
                }
                (None, None) => {
                    info.guesses.push(Guess { what: "pooling", value: "max".into(), how: How::Assumed });
                    PoolKind::Max
                }
            };
            info.pool = Some(kind);
            let how = if choices.layout.is_some() { How::Chosen } else if layouts.len() == 1 { How::Inferred } else { How::Assumed };
            let of = if layouts.len() > 1 { format!(" (1 of {} layouts that fit the shapes)", layouts.len()) } else { String::new() };
            info.guesses.push(Guess { what: "layout", value: format!("{}{of}", lay.describe()), how });
            let c_in = source.info(&convs[0].weight)?.shape[1] as usize;
            let mut x = "image".to_string();
            let pool_op = if kind == PoolKind::Max { "MaxPool" } else { "AveragePool" };
            for (i, c) in convs.iter().enumerate() {
                let w = b.keep(&c.weight)?;
                let bias = match &c.bias {
                    Some(n) => b.keep(n)?,
                    None => String::new(),
                };
                let layer = c.weight.trim_end_matches(".weight").to_string();
                let p = if lay.pad_same { (c.k / 2) as i64 } else { 0 };
                let out = format!("{layer}.out");
                b.node("Conv", &layer, &[&x, &w, &bias], &[&out], obj! { "pads" => vec![p, p, p, p], "kernel_shape" => vec![c.k as i64, c.k as i64] });
                x = out;
                if let Some(n) = &c.norm {
                    let names: Vec<String> = n.iter().map(|t| b.keep(t)).collect::<Result<_>>()?;
                    let o = format!("{layer}.norm");
                    b.node("BatchNormalization", &o, &[&x, &names[0], &names[1], &names[2], &names[3]], &[&o], obj! { "epsilon" => 1e-5 });
                    x = o;
                }
                x = b.act(&x, &layer, act);
                if lay.every > 0 && (i + 1) % lay.every == 0 {
                    let o = format!("{layer}.pool");
                    b.node(pool_op, &o, &[&x], &[&o], obj! { "kernel_shape" => vec![2i64, 2], "strides" => vec![2i64, 2] });
                    x = o;
                }
            }
            match lay.end {
                End::Global => {
                    b.node("GlobalAveragePool", "gap", &[&x], &["gap"], Json::object());
                    x = "gap".into();
                }
                End::Adaptive(k) => {
                    // Adaptive pooling to k×k on an evenly divisible map: an average pool.
                    let win = (lay.side(&convs) as usize / k).max(1) as i64;
                    b.node("AveragePool", "adaptive", &[&x], &["adaptive"], obj! { "kernel_shape" => vec![win, win], "strides" => vec![win, win] });
                    x = "adaptive".into();
                }
                End::Flatten => {}
            }
            b.node("Flatten", "flatten", &[&x], &["flat"], obj! { "axis" => 1 });
            let last = b.head("flat", &head, act)?;
            (vec![Port { name: "image".into(), dims: vec![Some(1), Some(c_in), Some(lay.size), Some(lay.size)], integer: false }], format!("PyTorch CNN state dict ({} convolutions)", convs.len()), last)
        }
    };
    let origin = format!("{origin}; {}", describe(&info.guesses));
    finish(b, inputs, last, origin, Some(info))
}

/// "activation ReLU (assumed), pooling max (assumed)…"
pub fn describe(guesses: &[Guess]) -> String {
    guesses
        .iter()
        .map(|g| {
            let how = match g.how {
                How::Recorded => "recorded",
                How::Inferred => "inferred from shapes",
                How::Assumed => "assumed",
                How::Chosen => "chosen",
            };
            format!("{} {} ({how})", g.what, g.value)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn finish(b: Builder, inputs: Vec<Port>, last: String, origin: String, info: Option<TorchInfo>) -> Result<Network> {
    let family = super::classify(&b.nodes, &inputs, &[], &b.weights);
    let out_dims = match b.nodes.iter().rev().find(|n| n.outputs.contains(&last)) {
        Some(n) if n.op == "Gemm" => vec![Some(1), b.weights.get(&n.inputs[1]).map(|w| w.shape[0])],
        _ => vec![],
    };
    Ok(Network {
        nodes: b.nodes,
        weights: b.weights,
        inputs,
        outputs: vec![Port { name: last, dims: out_dims, integer: false }],
        family,
        params: 0,
        census: Vec::new(),
        origin,
        labels: Vec::new(),
        feature_names: Vec::new(),
        vocab: Vec::new(),
        embedding: None,
        opset: 17,
        dtypes: HashMap::new(),
        torch: info,
    })
}

// ---------------------------------------------------------------------------------------------
// Whole pickled models

/// One leaf module of a pickled model.
struct Leaf {
    path: String,
    class: String,
    settings: Json,
}

impl Leaf {
    fn ints(&self, key: &str, n: usize, default: i64) -> Vec<i64> {
        match self.settings.get(key) {
            Some(Json::Int(v)) => vec![*v; n],
            Some(Json::Array(a)) => {
                let v: Vec<i64> = a.iter().filter_map(Json::as_i64).collect();
                if v.len() == n {
                    v
                } else {
                    vec![v.first().copied().unwrap_or(default); n]
                }
            }
            _ => vec![default; n],
        }
    }
    fn float(&self, key: &str, default: f32) -> f32 {
        self.settings.get(key).and_then(Json::as_f64).map_or(default, |v| v as f32)
    }
    fn int(&self, key: &str, default: i64) -> i64 {
        self.settings.get(key).and_then(Json::as_i64).unwrap_or(default)
    }
    fn flag(&self, key: &str) -> bool {
        self.settings.get(key).and_then(Json::as_bool).unwrap_or(false)
    }
}

/// One step of a pickled model's forward pass, as rebuilt from its module classes.
#[derive(Debug, Clone, PartialEq)]
enum Instr {
    /// Apply leaf module i.
    Leaf(usize),
    /// Keep the current value on a stack (a skip connection or a branch starts).
    Push,
    /// Exchange the current value with the top of the stack (switch to the other branch).
    Swap,
    /// current = top + current (residual add); pops.
    AddPop,
    /// current = top · current (squeeze-and-excitation); pops.
    MulPop,
    /// current = concat(top, current) over channels; pops.
    ConcatPop,
    /// A functional step in a known forward(): "relu", "gelu", "global_avg", "flatten".
    Func(&'static str),
    /// Self-attention by the nn.MultiheadAttention at this path, with this many heads.
    Attention(String, usize),
}

/// What a pickled model holds: its leaf modules in registration order, whether every container
/// is an nn.Sequential, and, when every container is a class whose forward() is known, the
/// forward pass as steps with the classes that told us.
struct Pickled {
    leaves: Vec<Leaf>,
    sequential: bool,
    program: Option<(Vec<Instr>, Vec<String>)>,
}

/// A module of the pickled tree.
struct TreeNode {
    path: String,
    /// Full class path (torchvision.models.resnet.BasicBlock).
    class: String,
    settings: Json,
    children: Vec<usize>,
    /// Index into the leaves, for leaf modules.
    leaf: Option<usize>,
}

fn pickled_modules(source: &dyn Source) -> Option<Pickled> {
    let meta = source.metadata();
    let list = meta.get("modules")?.as_array()?;
    let mut sequential = true;
    let mut leaves = Vec::new();
    let mut tree: Vec<TreeNode> = Vec::new();
    for m in list {
        let class = m.get("class").and_then(Json::as_str).unwrap_or("");
        let short = class.rsplit('.').next().unwrap_or("").to_string();
        let path: String = m.get("path").and_then(Json::as_str).unwrap_or("").into();
        let settings = m.get("settings").cloned().unwrap_or_else(Json::object);
        let is_leaf = m.get("leaf").and_then(Json::as_bool) == Some(true);
        let leaf = if is_leaf {
            leaves.push(Leaf { path: path.clone(), class: short.clone(), settings: settings.clone() });
            Some(leaves.len() - 1)
        } else {
            if short != "Sequential" {
                sequential = false;
            }
            None
        };
        // The parent is the nearest earlier module whose path is a prefix of this one.
        let parent = if path.is_empty() {
            None
        } else {
            tree.iter().rposition(|t| t.path.is_empty() || path.starts_with(&format!("{}.", t.path)))
        };
        tree.push(TreeNode { path, class: class.to_string(), settings, children: Vec::new(), leaf });
        if let Some(p) = parent {
            let me = tree.len() - 1;
            tree[p].children.push(me);
        }
    }
    if leaves.is_empty() {
        return None;
    }
    let program = if sequential || tree.is_empty() {
        None
    } else {
        let mut prog = Vec::new();
        let mut used = Vec::new();
        forward_of(&tree, 0, &mut prog, &mut used).then_some((prog, used))
    };
    Some(Pickled { leaves, sequential, program })
}

/// Children of module `i` run by name, in the order given; false when one is missing or unknown.
fn run_named(tree: &[TreeNode], i: usize, names: &[&str], prog: &mut Vec<Instr>, used: &mut Vec<String>) -> bool {
    let t = &tree[i];
    names.iter().all(|n| {
        let c = t.children.iter().copied().find(|&c| tree[c].path.rsplit('.').next() == Some(*n));
        c.is_some_and(|c| forward_of(tree, c, prog, used))
    })
}

fn has_child(tree: &[TreeNode], i: usize, name: &str) -> Option<usize> {
    tree[i].children.iter().copied().find(|&c| tree[c].path.rsplit('.').next() == Some(name))
}

/// The forward pass of module `i` as steps, for the classes whose forward() is known: torchvision's
/// ResNet blocks, MobileNetV2, SqueezeNet, DenseNet, squeeze-and-excitation, conv-norm-activation,
/// and plain containers. False when some container's forward() is not known.
fn forward_of(tree: &[TreeNode], i: usize, prog: &mut Vec<Instr>, used: &mut Vec<String>) -> bool {
    let t = &tree[i];
    if let Some(l) = t.leaf {
        prog.push(Instr::Leaf(l));
        return true;
    }
    let short = t.class.rsplit('.').next().unwrap_or("").to_string();
    let torchvision = t.class.starts_with("torchvision.");
    let core = t.class.starts_with("torch.nn.");
    if short != "Sequential" && !used.contains(&short) {
        used.push(short.clone());
    }
    match short.as_str() {
        // Containers that call their children in order.
        "Sequential" | "Conv2dNormActivation" | "Conv3dNormActivation" | "ConvNormActivation" | "ConvBNActivation" | "ConvBNReLU" | "_Transition" => {
            t.children.iter().all(|&c| forward_of(tree, c, prog, used))
        }
        "BasicBlock" | "Bottleneck" if torchvision => {
            prog.push(Instr::Push);
            let body: &[&str] = if short == "BasicBlock" { &["conv1", "bn1", "relu", "conv2", "bn2"] } else { &["conv1", "bn1", "relu", "conv2", "bn2", "relu", "conv3", "bn3"] };
            if !run_named(tree, i, body, prog, used) {
                return false;
            }
            if let Some(d) = has_child(tree, i, "downsample") {
                prog.push(Instr::Swap);
                if !forward_of(tree, d, prog, used) {
                    return false;
                }
                prog.push(Instr::Swap);
            }
            prog.push(Instr::AddPop);
            run_named(tree, i, &["relu"], prog, used)
        }
        "ResNet" if torchvision => {
            if !run_named(tree, i, &["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"], prog, used) {
                return false;
            }
            prog.push(Instr::Func("flatten"));
            run_named(tree, i, &["fc"], prog, used)
        }
        "InvertedResidual" if torchvision => {
            let res = t.settings.get("use_res_connect").and_then(Json::as_bool).unwrap_or(false);
            if res {
                prog.push(Instr::Push);
            }
            let ok = run_named(tree, i, &["conv"], prog, used);
            if res {
                prog.push(Instr::AddPop);
            }
            ok
        }
        "MobileNetV2" if torchvision => {
            if !run_named(tree, i, &["features"], prog, used) {
                return false;
            }
            prog.push(Instr::Func("global_avg"));
            prog.push(Instr::Func("flatten"));
            run_named(tree, i, &["classifier"], prog, used)
        }
        "SqueezeExcitation" if torchvision => {
            prog.push(Instr::Push);
            let ok = run_named(tree, i, &["avgpool", "fc1", "activation", "fc2", "scale_activation"], prog, used);
            prog.push(Instr::MulPop);
            ok
        }
        "Fire" if torchvision => {
            if !run_named(tree, i, &["squeeze", "squeeze_activation"], prog, used) {
                return false;
            }
            prog.push(Instr::Push);
            let ok = run_named(tree, i, &["expand1x1", "expand1x1_activation"], prog, used);
            prog.push(Instr::Swap);
            let ok = ok && run_named(tree, i, &["expand3x3", "expand3x3_activation"], prog, used);
            prog.push(Instr::ConcatPop);
            ok
        }
        "SqueezeNet" if torchvision => {
            let ok = run_named(tree, i, &["features", "classifier"], prog, used);
            prog.push(Instr::Func("flatten"));
            ok
        }
        "TransformerEncoder" if core => {
            let Some(layers) = has_child(tree, i, "layers") else { return false };
            if !tree[layers].children.iter().all(|&c| forward_of(tree, c, prog, used)) {
                return false;
            }
            has_child(tree, i, "norm").is_none_or(|n| forward_of(tree, n, prog, used))
        }
        "TransformerEncoderLayer" if core => {
            let Some(sa) = has_child(tree, i, "self_attn") else { return false };
            let heads = tree[sa].settings.get("num_heads").and_then(Json::as_i64).unwrap_or(0);
            let act = match t.settings.get("activation_relu_or_gelu").and_then(Json::as_i64) {
                Some(1) => "relu",
                Some(2) => "gelu",
                _ => return false,
            };
            if heads < 1 || tree[sa].settings.get("_qkv_same_embed_dim").and_then(Json::as_bool) == Some(false) {
                return false;
            }
            let attn = Instr::Attention(tree[sa].path.clone(), heads as usize);
            let norm_first = t.settings.get("norm_first").and_then(Json::as_bool).unwrap_or(false);
            // x = norm1(x + sa(x)); x = norm2(x + ff(x)), or with the norms first inside each branch.
            prog.push(Instr::Push);
            if norm_first && !run_named(tree, i, &["norm1"], prog, used) {
                return false;
            }
            prog.extend([attn, Instr::AddPop]);
            if !norm_first && !run_named(tree, i, &["norm1"], prog, used) {
                return false;
            }
            prog.push(Instr::Push);
            if norm_first && !run_named(tree, i, &["norm2"], prog, used) {
                return false;
            }
            if !run_named(tree, i, &["linear1"], prog, used) {
                return false;
            }
            prog.push(Instr::Func(act));
            if !run_named(tree, i, &["linear2"], prog, used) {
                return false;
            }
            prog.push(Instr::AddPop);
            norm_first || run_named(tree, i, &["norm2"], prog, used)
        }
        "_DenseLayer" if torchvision => run_named(tree, i, &["norm1", "relu1", "conv1", "norm2", "relu2", "conv2"], prog, used),
        "_DenseBlock" if torchvision => {
            // Each layer reads everything so far; its output is concatenated on.
            t.children.iter().all(|&c| {
                prog.push(Instr::Push);
                let ok = forward_of(tree, c, prog, used);
                prog.push(Instr::ConcatPop);
                ok
            })
        }
        "DenseNet" if torchvision => {
            if !run_named(tree, i, &["features"], prog, used) {
                return false;
            }
            prog.extend([Instr::Func("relu"), Instr::Func("global_avg"), Instr::Func("flatten")]);
            run_named(tree, i, &["classifier"], prog, used)
        }
        _ => false,
    }
}

/// nn.MultiheadAttention over `x` ([T, 1, E]) as its own query, key and value; returns [T, 1, E].
fn self_attention(b: &mut Builder, path: &str, heads: usize, x: &str, name: &str) -> Result<String> {
    let w = b.read(&format!("{path}.in_proj_weight"))?;
    let e = w.shape.get(1).copied().unwrap_or(0);
    if e == 0 || w.shape[0] != 3 * e || e % heads != 0 {
        bail!("{path}: unexpected in_proj_weight shape {:?}", w.shape);
    }
    let d = e / heads;
    let bias = b.read(&format!("{path}.in_proj_bias")).ok();
    let shape = |b: &mut Builder, n: &str, v: &[i64]| b.put(&format!("{name}.{n}"), Tensor::new(vec![v.len()], v.iter().map(|&s| s as f32).collect()));
    let flat = format!("{name}.flat");
    let s2 = shape(b, "shape2", &[-1, e as i64]);
    b.node("Reshape", &format!("{name}.flatten"), &[x, &s2], &[&flat], Json::object());
    let heads_shape = shape(b, "heads", &[-1, heads as i64, d as i64]);
    let proj = |b: &mut Builder, k: usize, tag: &str, perm: &[i64]| -> String {
        // Rows k·E..(k+1)·E of the packed weight, transposed to [E, E].
        let mut t = vec![0f32; e * e];
        for r in 0..e {
            for c in 0..e {
                t[c * e + r] = w.data[(k * e + r) * e + c];
            }
        }
        let wn = b.put(&format!("{path}.w{tag}"), Tensor::new(vec![e, e], t));
        let mm = format!("{name}.{tag}.mm");
        b.node("MatMul", &format!("{name}.{tag}"), &[&flat, &wn], &[&mm], Json::object());
        let mut cur = mm;
        if let Some(bias) = &bias {
            let bn = b.put(&format!("{path}.b{tag}"), Tensor::new(vec![e], bias.data[k * e..(k + 1) * e].to_vec()));
            let o = format!("{name}.{tag}.b");
            b.node("Add", &format!("{name}.{tag}.bias"), &[&cur, &bn], &[&o], Json::object());
            cur = o;
        }
        let split = format!("{name}.{tag}.heads");
        b.node("Reshape", &format!("{name}.{tag}.split"), &[&cur, &heads_shape], &[&split], Json::object());
        let o = format!("{name}.{tag}.t");
        b.node("Transpose", &format!("{name}.{tag}.perm"), &[&split], &[&o], obj! { "perm" => perm.to_vec() });
        o
    };
    let q = proj(b, 0, "q", &[1, 0, 2]);
    let k = proj(b, 1, "k", &[1, 2, 0]);
    let v = proj(b, 2, "v", &[1, 0, 2]);
    let scale = b.put(&format!("{name}.scale"), Tensor::new(vec![], vec![1.0 / (d as f32).sqrt()]));
    let (sc, ss, p, ctx, ct) = (format!("{name}.scores"), format!("{name}.scaled"), format!("{name}.weights"), format!("{name}.context"), format!("{name}.context_t"));
    b.node("MatMul", &format!("{name}.qk"), &[&q, &k], &[&sc], Json::object());
    b.node("Mul", &format!("{name}.scale"), &[&sc, &scale], &[&ss], Json::object());
    b.node("Softmax", &format!("{name}.softmax"), &[&ss], &[&p], obj! { "axis" => -1 });
    b.node("MatMul", &format!("{name}.av"), &[&p, &v], &[&ctx], Json::object());
    b.node("Transpose", &format!("{name}.merge"), &[&ctx], &[&ct], obj! { "perm" => vec![1i64, 0, 2] });
    let s3 = shape(b, "shape3", &[-1, 1, e as i64]);
    let merged = format!("{name}.merged");
    b.node("Reshape", &format!("{name}.unflatten"), &[&ct, &s3], &[&merged], Json::object());
    // out_proj: [T, 1, E] · Wᵀ + b.
    let ow = b.read(&format!("{path}.out_proj.weight"))?;
    let mut t = vec![0f32; e * e];
    for r in 0..e {
        for c in 0..e {
            t[c * e + r] = ow.data[r * e + c];
        }
    }
    let own = b.put(&format!("{path}.out_proj.weight_t"), Tensor::new(vec![e, e], t));
    let out = format!("{name}.out");
    let mm = format!("{name}.out_proj");
    b.node("MatMul", &format!("{name}.out_proj"), &[&merged, &own], &[&mm], Json::object());
    match b.read(&format!("{path}.out_proj.bias")) {
        Ok(ob) => {
            let obn = b.put(&format!("{path}.out_proj.bias"), ob);
            b.node("Add", &format!("{name}.out_bias"), &[&mm, &obn], &[&out], Json::object());
            Ok(out)
        }
        Err(_) => Ok(mm),
    }
}

/// The digit in a class name like Conv2d / MaxPool3d (spatial dimensions).
fn dims_of(class: &str) -> usize {
    class.chars().rev().nth(1).and_then(|c| c.to_digit(10)).unwrap_or(2) as usize
}

/// The graph of a pickled model: its leaf modules applied one after another.
fn from_modules(source: &dyn Source, mods: &Pickled) -> Result<Network> {
    let (leaves, sequential) = (&mods.leaves, &mods.sequential);
    // The steps: the known classes' forward(), or every leaf in registration order.
    let steps: Vec<Instr> = match &mods.program {
        Some((p, _)) => p.clone(),
        None => (0..leaves.len()).map(Instr::Leaf).collect(),
    };
    let known = mods.program.is_some();
    let mut stack: Vec<String> = Vec::new();
    let mut uses: HashMap<usize, usize> = HashMap::new();
    let tensors = source.tensors();
    let mut b = Builder { source, weights: HashMap::new(), nodes: Vec::new() };
    let mut info = TorchInfo::default();
    let w_of = |l: &Leaf, s: &str| if l.path.is_empty() { s.to_string() } else { format!("{}.{s}", l.path) };
    let has = |n: &str| find(tensors, n).is_some();
    // The input: from the first layer that takes something.
    let first = leaves.iter().find(|l| !matches!(l.class.as_str(), "Dropout" | "Identity")).ok_or_else(|| modeldive_core::Error::new("The pickled model has no layers"))?;
    let w0 = find(tensors, &w_of(first, "weight"));
    let (input, mut x) = match first.class.as_str() {
        "Embedding" => (Port { name: "tokens".into(), dims: vec![None], integer: true }, "tokens".to_string()),
        "Conv1d" | "Conv2d" | "Conv3d" => {
            let c = w0.map_or(3, |w| w.shape[1] as usize);
            let mut dims = vec![Some(1), Some(c)];
            dims.extend(std::iter::repeat_n(None, dims_of(&first.class)));
            let name = ["signal", "image", "clip"][dims_of(&first.class).clamp(1, 3) - 1];
            (Port { name: name.into(), dims, integer: false }, name.to_string())
        }
        "LSTM" | "GRU" | "RNN" => {
            let f = first.int("input_size", 1) as usize;
            (Port { name: "sequence".into(), dims: vec![None, Some(f)], integer: false }, "sequence".into())
        }
        _ => {
            let f = w0.map_or(1, |w| w.shape.last().copied().unwrap_or(1) as usize);
            (Port { name: "input".into(), dims: vec![Some(1), Some(f)], integer: false }, "input".into())
        }
    };
    let rank = input.dims.len();
    let mut spatial = rank > 2;
    let mut sequence = false;
    for (k, step) in steps.iter().enumerate() {
        let i = match step {
            Instr::Leaf(i) => *i,
            other => {
                let out = format!("step{k}.out");
                let top = match other {
                    Instr::Push | Instr::Func(_) | Instr::Attention(..) => None,
                    _ => Some(stack.pop().ok_or_else(|| modeldive_core::Error::new("pickled model: unbalanced branches"))?),
                };
                x = match (other, top) {
                    (Instr::Push, _) => {
                        stack.push(x.clone());
                        x
                    }
                    (Instr::Swap, Some(top)) => {
                        stack.push(x);
                        top
                    }
                    (Instr::AddPop | Instr::MulPop | Instr::ConcatPop, Some(top)) => {
                        let (op, attrs) = match other {
                            Instr::AddPop => ("Add", Json::object()),
                            Instr::MulPop => ("Mul", Json::object()),
                            _ => ("Concat", obj! { "axis" => 1 }),
                        };
                        b.node(op, &format!("step{k}"), &[&top, &x], &[&out], attrs);
                        out
                    }
                    (Instr::Func("relu"), _) => {
                        b.node("Relu", &format!("step{k}"), &[&x], &[&out], Json::object());
                        out
                    }
                    (Instr::Func("gelu"), _) => {
                        b.node("Gelu", &format!("step{k}"), &[&x], &[&out], Json::object());
                        out
                    }
                    (Instr::Attention(path, heads), _) => {
                        if !sequence {
                            bail!("{path}: attention needs a sequence input (an embedding first)");
                        }
                        self_attention(&mut b, path, *heads, &x, &format!("step{k}"))?
                    }
                    (Instr::Func("global_avg"), _) => {
                        b.node("GlobalAveragePool", &format!("step{k}"), &[&x], &[&out], Json::object());
                        out
                    }
                    _ => {
                        // flatten(x, 1)
                        spatial = false;
                        b.node("Flatten", &format!("step{k}"), &[&x], &[&out], obj! { "axis" => 1 });
                        out
                    }
                };
                continue;
            }
        };
        let l = &leaves[i];
        // A module called twice (one ReLU after each conv) gets a fresh node name each time.
        let n_use = uses.entry(i).or_insert(0);
        *n_use += 1;
        let base = if l.path.is_empty() { format!("layer{i}") } else { l.path.clone() };
        let name = if *n_use > 1 { format!("{base}#{n_use}") } else { base };
        let out = format!("{name}.out");
        let class = l.class.as_str();
        let plain = |b: &mut Builder, op: &str, x: &str, attrs: Json| -> String {
            b.node(op, &name, &[x], &[&out], attrs);
            out.clone()
        };
        x = match class {
            "Conv1d" | "Conv2d" | "Conv3d" | "ConvTranspose1d" | "ConvTranspose2d" | "ConvTranspose3d" => {
                let n = dims_of(class);
                let w = b.keep(&w_of(l, "weight"))?;
                let bias = if has(&w_of(l, "bias")) { b.keep(&w_of(l, "bias"))? } else { String::new() };
                if let Some(m) = l.settings.get("padding_mode").and_then(Json::as_str).filter(|m| *m != "zeros") {
                    bail!("{name}: padding mode {m} is not supported");
                }
                let mut attrs = obj! { "kernel_shape" => l.ints("kernel_size", n, 1), "strides" => l.ints("stride", n, 1), "dilations" => l.ints("dilation", n, 1), "group" => l.int("groups", 1) };
                match l.settings.get("padding").and_then(Json::as_str) {
                    Some("same") => attrs.insert("auto_pad", "SAME_UPPER"),
                    Some("valid") => attrs.insert("auto_pad", "VALID"),
                    _ => {
                        let p = l.ints("padding", n, 0);
                        attrs.insert("pads", p.iter().chain(p.iter()).copied().collect::<Vec<i64>>());
                    }
                }
                let op = if class.starts_with("ConvTranspose") {
                    attrs.insert("output_padding", l.ints("output_padding", n, 0));
                    "ConvTranspose"
                } else {
                    "Conv"
                };
                b.node(op, &name, &[&x, &w, &bias], &[&out], attrs);
                out.clone()
            }
            "Linear" => {
                if spatial {
                    b.node("Flatten", &format!("{name}.flatten"), &[&x], &[&format!("{name}.flat")], obj! { "axis" => 1 });
                    x = format!("{name}.flat");
                    spatial = false;
                }
                let w = b.keep(&w_of(l, "weight"))?;
                let bias = if has(&w_of(l, "bias")) { b.keep(&w_of(l, "bias"))? } else { String::new() };
                if sequence {
                    // Applied to every step: x [T, 1, F] · Wᵀ (+ b).
                    let wt = b.read(&w)?;
                    let (o, f) = (wt.shape[0], wt.shape[1]);
                    let mut t = vec![0f32; o * f];
                    for r in 0..o {
                        for c in 0..f {
                            t[c * o + r] = wt.data[r * f + c];
                        }
                    }
                    let wn = b.put(&format!("{name}.weight_t"), Tensor::new(vec![f, o], t));
                    let mm = format!("{name}.mm");
                    b.node("MatMul", &name, &[&x, &wn], &[&mm], Json::object());
                    if bias.is_empty() {
                        mm
                    } else {
                        b.node("Add", &format!("{name}.bias"), &[&mm, &bias], &[&out], Json::object());
                        out.clone()
                    }
                } else {
                    b.node("Gemm", &name, &[&x, &w, &bias], &[&out], obj! { "transB" => 1 });
                    out.clone()
                }
            }
            "BatchNorm1d" | "BatchNorm2d" | "BatchNorm3d" => {
                let names: Vec<String> = ["weight", "bias", "running_mean", "running_var"].iter().map(|s| b.keep(&w_of(l, s))).collect::<Result<_>>()?;
                b.node("BatchNormalization", &name, &[&x, &names[0], &names[1], &names[2], &names[3]], &[&out], obj! { "epsilon" => l.float("eps", 1e-5) as f64 });
                out.clone()
            }
            "LayerNorm" => {
                let dims = match l.settings.get("normalized_shape") {
                    Some(Json::Array(a)) => a.len().max(1),
                    _ => 1,
                };
                let s = if has(&w_of(l, "weight")) { b.keep(&w_of(l, "weight"))? } else { String::new() };
                let bb = if has(&w_of(l, "bias")) { b.keep(&w_of(l, "bias"))? } else { String::new() };
                b.node("LayerNormalization", &name, &[&x, &s, &bb], &[&out], obj! { "axis" => -(dims as i64), "epsilon" => l.float("eps", 1e-5) as f64 });
                out.clone()
            }
            "ReLU" => plain(&mut b, "Relu", &x, Json::object()),
            "ReLU6" | "Hardtanh" => {
                // Clip takes its bounds as inputs (opset 11 on).
                let (lo, hi) = if class == "ReLU6" { (0.0, 6.0) } else { (l.float("min_val", -1.0), l.float("max_val", 1.0)) };
                let lo = b.put(&format!("{name}.min"), Tensor::scalar(lo));
                let hi = b.put(&format!("{name}.max"), Tensor::scalar(hi));
                b.node("Clip", &name, &[&x, &lo, &hi], &[&out], Json::object());
                out.clone()
            }
            "LeakyReLU" => plain(&mut b, "LeakyRelu", &x, obj! { "alpha" => l.float("negative_slope", 0.01) as f64 }),
            "GELU" => plain(&mut b, "Gelu", &x, obj! { "approximate" => l.settings.get("approximate").and_then(Json::as_str).unwrap_or("none") }),
            "SiLU" => plain(&mut b, "Swish", &x, Json::object()),
            "Tanh" => plain(&mut b, "Tanh", &x, Json::object()),
            "Sigmoid" => plain(&mut b, "Sigmoid", &x, Json::object()),
            "ELU" => plain(&mut b, "Elu", &x, obj! { "alpha" => l.float("alpha", 1.0) as f64 }),
            "SELU" => plain(&mut b, "Selu", &x, Json::object()),
            "CELU" => plain(&mut b, "Celu", &x, obj! { "alpha" => l.float("alpha", 1.0) as f64 }),
            "Hardswish" => plain(&mut b, "HardSwish", &x, Json::object()),
            "Hardsigmoid" => plain(&mut b, "HardSigmoid", &x, obj! { "alpha" => 1.0 / 6.0, "beta" => 0.5 }),
            "Mish" => plain(&mut b, "Mish", &x, Json::object()),
            "Softplus" => plain(&mut b, "Softplus", &x, Json::object()),
            "Softsign" => plain(&mut b, "Softsign", &x, Json::object()),
            "Softmax" | "LogSoftmax" => plain(&mut b, class, &x, obj! { "axis" => l.int("dim", -1) }),
            "PReLU" => {
                let w = b.read(&w_of(l, "weight"))?;
                let n = w.numel();
                let shape = if n > 1 && spatial {
                    let mut s = vec![n];
                    s.extend(std::iter::repeat_n(1, rank - 2));
                    s
                } else {
                    vec![n]
                };
                let wn = b.put(&format!("{name}.slope"), Tensor::new(shape, w.data));
                b.node("PRelu", &name, &[&x, &wn], &[&out], Json::object());
                out.clone()
            }
            "MaxPool1d" | "MaxPool2d" | "MaxPool3d" | "AvgPool1d" | "AvgPool2d" | "AvgPool3d" => {
                let n = dims_of(class);
                let k = l.ints("kernel_size", n, 1);
                let s = match l.settings.get("stride") {
                    None | Some(Json::Null) => k.clone(),
                    Some(Json::Array(a)) if a.is_empty() => k.clone(),
                    _ => l.ints("stride", n, 1),
                };
                let p = l.ints("padding", n, 0);
                let mut attrs = obj! { "kernel_shape" => k, "strides" => s, "pads" => p.iter().chain(p.iter()).copied().collect::<Vec<i64>>(), "ceil_mode" => l.flag("ceil_mode") as i64 };
                let op = if class.starts_with("Max") {
                    attrs.insert("dilations", l.ints("dilation", n, 1));
                    "MaxPool"
                } else {
                    attrs.insert("count_include_pad", l.settings.get("count_include_pad").and_then(Json::as_bool).unwrap_or(true) as i64);
                    "AveragePool"
                };
                b.node(op, &name, &[&x], &[&out], attrs);
                out.clone()
            }
            "AdaptiveAvgPool1d" | "AdaptiveAvgPool2d" | "AdaptiveAvgPool3d" | "AdaptiveMaxPool1d" | "AdaptiveMaxPool2d" | "AdaptiveMaxPool3d" => {
                let n = dims_of(class);
                let size: Vec<i64> = match l.settings.get("output_size") {
                    Some(Json::Int(v)) => vec![*v; n],
                    // None in a tuple keeps that axis (recorded as null → 0).
                    Some(Json::Array(a)) => a.iter().map(|v| v.as_i64().unwrap_or(0)).collect(),
                    _ => bail!("{name}: the adaptive pool's output size is not recorded"),
                };
                if size.iter().all(|&v| v == 1) {
                    plain(&mut b, if class.contains("Max") { "GlobalMaxPool" } else { "GlobalAveragePool" }, &x, Json::object())
                } else {
                    plain(&mut b, "AdaptivePool", &x, obj! { "output_size" => size, "max" => class.contains("Max") as i64 })
                }
            }
            "LPPool1d" | "LPPool2d" | "LPPool3d" => {
                let n = dims_of(class);
                let k = l.ints("kernel_size", n, 1);
                let st = match l.settings.get("stride") {
                    None | Some(Json::Null) => k.clone(),
                    _ => l.ints("stride", n, 1),
                };
                plain(&mut b, "LpPool", &x, obj! { "kernel_shape" => k, "strides" => st, "p" => l.float("norm_type", 2.0).round() as i64, "ceil_mode" => l.flag("ceil_mode") as i64 })
            }
            "PixelShuffle" => plain(&mut b, "DepthToSpace", &x, obj! { "blocksize" => l.int("upscale_factor", 2), "mode" => "CRD" }),
            "PixelUnshuffle" => plain(&mut b, "PixelUnshuffle", &x, obj! { "blocksize" => l.int("downscale_factor", 2) }),
            "Hardshrink" => plain(&mut b, "Shrink", &x, obj! { "lambd" => l.float("lambd", 0.5) as f64, "bias" => 0.0 }),
            "Softshrink" => plain(&mut b, "Shrink", &x, obj! { "lambd" => l.float("lambd", 0.5) as f64, "bias" => l.float("lambd", 0.5) as f64 }),
            "Softmax2d" => plain(&mut b, "Softmax", &x, obj! { "axis" => -3 }),
            "Unflatten" => {
                let dim = l.int("dim", 1);
                let sizes: Vec<i64> = match l.settings.get("unflattened_size") {
                    Some(Json::Array(a)) => a.iter().filter_map(Json::as_i64).collect(),
                    _ => bail!("{name}: Unflatten's sizes are not recorded"),
                };
                if dim < 0 {
                    bail!("{name}: Unflatten along a negative axis is not supported");
                }
                // Axes before `dim` are kept, `dim` (assumed the last) becomes `sizes`.
                let mut shape = vec![0i64; dim as usize];
                shape.extend(&sizes);
                let sn = b.put(&format!("{name}.shape"), Tensor::new(vec![shape.len()], shape.iter().map(|&v| v as f32).collect()));
                b.node("Reshape", &name, &[&x, &sn], &[&out], Json::object());
                spatial = shape.len() > 2;
                out.clone()
            }
            "Flatten" => {
                spatial = false;
                if l.int("end_dim", -1) != -1 {
                    bail!("{name}: Flatten with an end_dim other than -1 is not supported");
                }
                plain(&mut b, "Flatten", &x, obj! { "axis" => l.int("start_dim", 1) })
            }
            "Upsample" | "UpsamplingNearest2d" | "UpsamplingBilinear2d" => {
                if l.settings.get("size").is_some_and(|v| !matches!(v, Json::Null)) {
                    bail!("{name}: Upsample to a fixed size is not supported (only scale_factor)");
                }
                let f = l.float("scale_factor", 2.0);
                let mode = l.settings.get("mode").and_then(Json::as_str).unwrap_or(if class.contains("Bilinear") { "bilinear" } else { "nearest" });
                let mut scales = vec![1.0f32, 1.0];
                scales.extend(std::iter::repeat_n(f, rank.saturating_sub(2)));
                let sn = b.put(&format!("{name}.scales"), Tensor::new(vec![scales.len()], scales));
                let linear = mode.contains("linear");
                let ct = if (linear && l.flag("align_corners")) || class == "UpsamplingBilinear2d" {
                    "align_corners"
                } else if linear {
                    "pytorch_half_pixel"
                } else {
                    "asymmetric"
                };
                b.node("Resize", &name, &[&x, "", &sn], &[&out], obj! { "mode" => if linear { "linear" } else { "nearest" }, "coordinate_transformation_mode" => ct, "nearest_mode" => "floor" });
                out.clone()
            }
            "Embedding" => {
                let w = b.keep(&w_of(l, "weight"))?;
                b.node("Gather", &name, &[&w, &x], &[&out], obj! { "axis" => 0 });
                // [T, F] → [T, 1, F]: a batch of one, as recurrent layers want.
                let st = format!("{name}.steps");
                b.node("Unsqueeze", &format!("{name}.batch"), &[&out], &[&st], obj! { "axes" => vec![1i64] });
                sequence = true;
                st
            }
            "LSTM" | "GRU" | "RNN" => {
                if !sequence {
                    let st = format!("{name}.steps");
                    b.node("Unsqueeze", &format!("{name}.batch"), &[&x], &[&st], obj! { "axes" => vec![1i64] });
                    x = st;
                    sequence = true;
                }
                let hidden = l.int("hidden_size", 1) as usize;
                let layers = l.int("num_layers", 1) as usize;
                let dirs = if l.flag("bidirectional") { 2 } else { 1 };
                let gates = match class {
                    "LSTM" => 4,
                    "GRU" => 3,
                    _ => 1,
                };
                if class == "RNN" && l.settings.get("nonlinearity").and_then(Json::as_str) == Some("relu") {
                    bail!("{name}: RNNs with ReLU are not supported");
                }
                let prefix = if l.path.is_empty() { String::new() } else { format!("{}.", l.path) };
                let (steps, _) = recurrent_layers(&mut b, tensors, &prefix, gates, layers, dirs, hidden, &x)?;
                steps
            }
            "Dropout" | "Dropout1d" | "Dropout2d" | "Dropout3d" | "AlphaDropout" | "Identity" => x,
            other => {
                let owns = tensors.iter().any(|t| t.name.starts_with(&format!("{}.", l.path)));
                if owns {
                    bail!("{name}: the layer type {other} is not supported");
                }
                // A layer without weights we do not know: note it and go on.
                info.guesses.push(Guess { what: "skipped", value: format!("{name} ({other})"), how: How::Assumed });
                x
            }
        };
    }
    // A sequence model ends with its last step (as `output[-1]` in most classifiers).
    let mut last = x;
    if sequence && known {
        // The forward() is known (no recurrent layer's tuple in it): every step is the answer,
        // [T, 1, C] → [T, C] as PyTorch gives it for an unbatched sequence.
        b.node("Squeeze", "steps.out", &[&last], &["steps.squeezed"], obj! { "axes" => vec![1i64] });
        last = "steps.squeezed".into();
    } else if sequence {
        let idx = b.put("last.index", Tensor::scalar(-1.0));
        b.node("Gather", "last.step", &[&last, &idx], &["last.out"], obj! { "axis" => 0 });
        last = "last.out".into();
        info.guesses.push(Guess { what: "output", value: "the last step".into(), how: How::Assumed });
    }
    let mut net = finish(b, vec![input], last, String::new(), None)?;
    // Spatial inputs: the first size at which every layer fits (the first linear layer's width
    // must meet the flattened map).
    if net.inputs[0].dims.iter().skip(1).any(Option::is_none) && !sequence && rank > 2 {
        let c = net.inputs[0].dims[1].unwrap_or(3);
        let mut sizes: Vec<usize> = hint_size(&hints(source)).into_iter().collect();
        sizes.extend(if c == 1 { [28, 32, 64, 96, 128, 224, 256] } else { [224, 32, 64, 96, 128, 256, 28] });
        let small = |s: usize| if rank == 5 { s.min(32) } else { s };
        let mut fitted = None;
        for s in sizes {
            let dims: Vec<usize> = (0..rank).map(|i| if i == 0 { 1 } else if i == 1 { c } else { small(s) }).collect();
            let feeds = vec![(net.inputs[0].name.clone(), Tensor::new(dims.clone(), vec![0.0; dims.iter().product()]))];
            if net.run(feeds, &mut |_| super::Flow::Continue).is_ok() {
                fitted = Some(small(s));
                break;
            }
        }
        let s = fitted.ok_or_else(|| modeldive_core::Error::new("No input size makes the pickled model's layers fit together"))?;
        for d in net.inputs[0].dims.iter_mut().skip(2) {
            *d = Some(s);
        }
        info.guesses.push(Guess { what: "input size", value: format!("{s}"), how: How::Inferred });
    }
    let order = if *sequential || known { How::Recorded } else { How::Assumed };
    info.unverified_chain = !*sequential && !known;
    let wiring = match &mods.program {
        Some((_, classes)) => format!("the forward() of {}", classes.join(", ")),
        None if *sequential => "nn.Sequential".into(),
        None => "as registered (forward() is not stored)".into(),
    };
    info.guesses.insert(0, Guess { what: "layer order", value: wiring, how: order });
    net.origin = format!("Whole pickled PyTorch model ({} layers); {}", leaves.len(), describe(&info.guesses));
    net.torch = Some(info);
    Ok(net)
}
