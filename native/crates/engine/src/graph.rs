//! A general network runner: an ONNX graph interpreter in pure Rust.
//!
//! A `Network` is a list of nodes run in order on f32 tensors (NCHW). After every node a callback
//! sees what came out (its name, operator, shape, values and time), so the interface can watch the
//! activations appear one layer at a time, and stop the run.
//!
//! Networks come from ONNX files (their graph is read by `modeldive_core::readers::onnx`) or from
//! plain PyTorch state dicts and safetensors files whose architecture can be recognised from the
//! tensor names and shapes alone (LSTM/GRU stacks, MLPs, simple sequential CNNs); `torch` builds the
//! equivalent graph for those.

pub mod control;
pub mod input;
mod kernels;
pub mod ml;
pub mod more;
pub mod onnx_ext;
pub mod ops;
pub mod quant;
pub mod rnn;
pub mod seq;
pub mod steps;
pub mod torch;
pub mod trained;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use modeldive_core::{bail, Error, Json, Result, Source};

pub use crate::inspect::Flow;
pub use rnn::{Cell, RnnTrace};

/// Values of one tensor, row-major. Whole numbers (shapes, indices) are kept as f32 too.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// What an f32 array cannot hold: the tensors of an ONNX sequence, or the text of a string
    /// tensor. `data` is then empty (a sequence) or zeros of the tensor's size (strings).
    pub items: Option<Arc<Items>>,
}

/// The non-numeric payload of a value (see `Tensor::items`).
#[derive(Debug, Clone, PartialEq)]
pub enum Items {
    Sequence(Vec<Tensor>),
    Strings(Vec<String>),
    Optional(Option<Box<Tensor>>),
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
        debug_assert_eq!(ops::numel(&shape), data.len(), "shape {shape:?}");
        Tensor { shape, data, items: None }
    }
    pub fn scalar(v: f32) -> Tensor {
        Tensor { shape: Vec::new(), data: vec![v], items: None }
    }
    /// An ONNX sequence of tensors.
    pub fn sequence(items: Vec<Tensor>) -> Tensor {
        Tensor { shape: Vec::new(), data: Vec::new(), items: Some(Arc::new(Items::Sequence(items))) }
    }
    /// A string tensor.
    pub fn strings(shape: Vec<usize>, s: Vec<String>) -> Tensor {
        Tensor { data: vec![0.0; s.len()], shape, items: Some(Arc::new(Items::Strings(s))) }
    }
    /// An ONNX Optional value (present tensor/sequence or empty).
    pub fn optional(inner: Option<Tensor>) -> Tensor {
        Tensor { shape: Vec::new(), data: Vec::new(), items: Some(Arc::new(Items::Optional(inner.map(Box::new)))) }
    }
    pub fn as_sequence(&self) -> Option<&[Tensor]> {
        match self.items.as_deref() {
            Some(Items::Sequence(v)) => Some(v),
            _ => None,
        }
    }
    pub fn as_strings(&self) -> Option<&[String]> {
        match self.items.as_deref() {
            Some(Items::Strings(v)) => Some(v),
            _ => None,
        }
    }
    pub fn as_optional(&self) -> Option<Option<&Tensor>> {
        match self.items.as_deref() {
            Some(Items::Optional(v)) => Some(v.as_deref()),
            _ => None,
        }
    }
    pub fn numel(&self) -> usize {
        self.data.len()
    }
    pub fn ints(&self) -> Vec<i64> {
        self.data.iter().map(|&v| v as i64).collect()
    }
}

/// One operation of the graph.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Json,
    /// Graphs held by attributes (If's branches, Loop's and Scan's body), by attribute name.
    pub graphs: Vec<(String, Arc<Graph>)>,
    /// Values from the enclosing graph that those subgraphs read (kept alive until this node runs).
    pub captures: Vec<String>,
}

/// A graph held by a node attribute: its nodes, the names of its inputs and outputs, and its own
/// initializers. Names it does not define are read from the enclosing graph.
#[derive(Debug, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub weights: HashMap<String, Arc<Tensor>>,
    pub dtypes: HashMap<String, String>,
}

impl Node {
    pub fn new(name: &str, op: &str, inputs: &[&str], outputs: &[&str], attrs: Json) -> Node {
        Node { name: name.into(), op: op.into(), inputs: inputs.iter().map(|s| s.to_string()).collect(), outputs: outputs.iter().map(|s| s.to_string()).collect(), attrs, graphs: Vec::new(), captures: Vec::new() }
    }
    pub fn graph(&self, key: &str) -> Option<&Graph> {
        self.graphs.iter().find(|(k, _)| k == key).map(|(_, g)| g.as_ref())
    }
    pub fn int(&self, key: &str, default: i64) -> i64 {
        self.attrs.get(key).and_then(Json::as_i64).unwrap_or(default)
    }
    pub fn float(&self, key: &str, default: f32) -> f32 {
        self.attrs.get(key).and_then(Json::as_f64).map_or(default, |v| v as f32)
    }
    pub fn str(&self, key: &str) -> Option<&str> {
        self.attrs.get(key).and_then(Json::as_str)
    }
    pub fn ints(&self, key: &str) -> Option<Vec<i64>> {
        self.attrs.get(key).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_i64).collect())
    }
    pub fn floats(&self, key: &str) -> Option<Vec<f32>> {
        self.attrs.get(key).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_f64).map(|v| v as f32).collect())
    }
    pub fn strs(&self, key: &str) -> Option<Vec<String>> {
        self.attrs.get(key).and_then(Json::as_array).map(|a| a.iter().filter_map(Json::as_str).map(str::to_string).collect())
    }
    /// A tensor-valued attribute (Constant's `value`), when its values were kept.
    pub fn tensor(&self, key: &str) -> Option<Tensor> {
        let t = self.attrs.get(key)?;
        let shape: Vec<usize> = t.get("tensor")?.as_array()?.iter().filter_map(Json::as_i64).map(|d| d.max(0) as usize).collect();
        if let Some(s) = t.get("strings").and_then(Json::as_array) {
            let s: Vec<String> = s.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
            return (ops::numel(&shape) == s.len()).then(|| Tensor::strings(shape, s));
        }
        let data: Vec<f32> = t.get("values")?.as_array()?.iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
        (ops::numel(&shape) == data.len()).then(|| Tensor::new(shape, data))
    }
}

/// What kind of network this is, from its operators. Each is drawn its own way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    Convolutional,
    Recurrent,
    Mlp,
    Transformer,
    Autoencoder,
    Other,
}

impl Family {
    pub fn title(self) -> &'static str {
        match self {
            Family::Convolutional => "Convolutional network",
            Family::Recurrent => "Recurrent network",
            Family::Mlp => "Multilayer perceptron",
            Family::Transformer => "Transformer",
            Family::Autoencoder => "Autoencoder",
            Family::Other => "Neural network",
        }
    }
}

/// An input or output of the network. `None` dimensions are free (batch, sequence length).
#[derive(Debug, Clone)]
pub struct Port {
    pub name: String,
    pub dims: Vec<Option<usize>>,
    /// Whole numbers expected (token ids for an embedding lookup).
    pub integer: bool,
}

impl Port {
    /// The shape with free dimensions filled: 1 for the batch, `fill` elsewhere.
    pub fn concrete(&self, fill: usize) -> Vec<usize> {
        self.dims.iter().enumerate().map(|(i, d)| d.unwrap_or(if i == 0 && self.dims.len() > 1 { 1 } else { fill })).collect()
    }
}

pub struct Network {
    pub nodes: Vec<Node>,
    pub weights: HashMap<String, Arc<Tensor>>,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    pub family: Family,
    pub params: usize,
    /// Operators and how often each appears, most common first.
    pub census: Vec<(String, usize)>,
    /// Where the graph came from ("ONNX graph", "PyTorch LSTM state dict"…).
    pub origin: String,
    /// Class names for the output (labels.txt / labels.json beside the model), when they fit.
    pub labels: Vec<String>,
    /// Input feature names of a tabular model, when the file stores them (empty otherwise).
    pub feature_names: Vec<String>,
    /// Tokens for an embedding input (vocab.txt / vocab.json beside the model).
    pub vocab: Vec<String>,
    /// The embedding table, when the first thing done to the input is looking rows up in it.
    pub embedding: Option<String>,
    pub opset: i64,
    /// Element types of initializers and constants ("uint8", "int8", "float32"…), where known.
    /// Values are always held as f32; quantised operators read these to saturate correctly.
    pub dtypes: HashMap<String, String>,
    /// For graph-less PyTorch files: what was rebuilt, how each fact is known, what can be chosen.
    pub torch: Option<torch::TorchInfo>,
}

impl Network {
    /// The same network with its first input's free dimensions fixed (the Live view's shape
    /// control for files that store no input shape). `dims` must have the input's rank.
    pub fn with_input_dims(&self, dims: &[usize]) -> Option<Network> {
        let first = self.inputs.first()?;
        if dims.len() != first.dims.len() || dims.iter().any(|&d| d == 0 || d > 1 << 16) {
            return None;
        }
        let mut inputs = self.inputs.clone();
        inputs[0].dims = dims.iter().map(|&d| Some(d)).collect();
        Some(Network {
            nodes: self.nodes.clone(),
            weights: self.weights.clone(),
            inputs,
            outputs: self.outputs.clone(),
            family: self.family,
            params: self.params,
            census: self.census.clone(),
            origin: self.origin.clone(),
            labels: self.labels.clone(),
            feature_names: self.feature_names.clone(),
            vocab: self.vocab.clone(),
            embedding: self.embedding.clone(),
            opset: self.opset,
            dtypes: self.dtypes.clone(),
            torch: self.torch.clone(),
        })
    }

    /// Whether the first input is a picture whose channels or size the file leaves open.
    pub fn picture_shape_unknown(&self) -> bool {
        self.picture_input().is_some() && self.inputs.first().is_some_and(|p| p.dims.iter().skip(1).any(Option::is_none) || p.dims.len() == 3 && p.dims.iter().any(Option::is_none))
    }
}

/// Where a running graph finds the values it does not hold itself.
pub struct Scope<'a> {
    pub values: &'a HashMap<String, Arc<Tensor>>,
    pub weights: &'a HashMap<String, Arc<Tensor>>,
    pub dtypes: &'a HashMap<String, String>,
    pub parent: Option<&'a Scope<'a>>,
    pub opset: i64,
}

impl Scope<'_> {
    pub fn get(&self, name: &str) -> Option<Arc<Tensor>> {
        self.values.get(name).or_else(|| self.weights.get(name)).cloned().or_else(|| self.parent.and_then(|p| p.get(name)))
    }
    pub fn dtype(&self, name: &str) -> Option<&str> {
        self.dtypes.get(name).map(String::as_str).or_else(|| self.parent.and_then(|p| p.dtype(name)))
    }
}

/// Nodes from the reader's JSON, with their subgraphs parsed. Constants' element types are noted.
pub fn nodes_from_json(list: &[Json], dtypes: &mut HashMap<String, String>) -> Vec<Node> {
    let mut nodes = Vec::new();
    for (i, n) in list.iter().enumerate() {
        let names = |k: &str| n.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| v.as_str().unwrap_or("").to_string()).collect::<Vec<_>>();
        let op = n.get("op").and_then(Json::as_str).unwrap_or("").to_string();
        let mut name = n.get("name").and_then(Json::as_str).unwrap_or("").to_string();
        if name.is_empty() {
            name = format!("{op}_{i}");
        }
        let mut attrs = n.get("attrs").cloned().unwrap_or_else(Json::object);
        let mut graphs = Vec::new();
        if let Json::Object(entries) = &mut attrs {
            for (k, v) in entries.iter_mut() {
                if v.get("graph").and_then(Json::as_bool) == Some(true) {
                    graphs.push((k.clone(), Arc::new(graph_from_json(v))));
                    *v = Json::Str("subgraph".into());
                }
            }
        }
        let mut node = Node { name, op, inputs: names("inputs"), outputs: names("outputs"), attrs, graphs, captures: Vec::new() };
        if node.op == "Constant" {
            if let (Some(d), Some(o)) = (node.attrs.at(&["value", "dtype"]).and_then(Json::as_str), node.outputs.first()) {
                dtypes.insert(o.clone(), d.to_string());
            }
        }
        node.captures = node.graphs.iter().flat_map(|(_, g)| outer_names(g)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        nodes.push(node);
    }
    nodes
}

fn graph_from_json(j: &Json) -> Graph {
    let mut dtypes = HashMap::new();
    let mut weights = HashMap::new();
    for t in j.get("initializers").and_then(Json::as_array).unwrap_or(&[]) {
        let name = t.get("name").and_then(Json::as_str).unwrap_or("").to_string();
        let shape: Vec<usize> = t.get("tensor").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).map(|d| d.max(0) as usize).collect();
        let data: Vec<f32> = t.get("values").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_f64).map(|v| v as f32).collect();
        if ops::numel(&shape) == data.len() {
            weights.insert(name.clone(), Arc::new(Tensor::new(shape, data)));
        }
        if let Some(d) = t.get("dtype").and_then(Json::as_str) {
            dtypes.insert(name, d.to_string());
        }
    }
    let names = |k: &str| j.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().map(|e| e.get("name").and_then(Json::as_str).unwrap_or("").to_string()).collect::<Vec<_>>();
    let nodes = nodes_from_json(j.get("nodes").and_then(Json::as_array).unwrap_or(&[]), &mut dtypes);
    Graph { nodes, inputs: names("inputs"), outputs: names("outputs"), weights, dtypes }
}

/// Names a subgraph reads from outside itself.
fn outer_names(g: &Graph) -> Vec<String> {
    let mut made: std::collections::HashSet<&str> = g.inputs.iter().map(String::as_str).collect();
    made.extend(g.weights.keys().map(String::as_str));
    let mut out = Vec::new();
    for n in &g.nodes {
        for x in n.inputs.iter().chain(&n.captures) {
            if !x.is_empty() && !made.contains(x.as_str()) {
                out.push(x.clone());
            }
        }
        made.extend(n.outputs.iter().map(String::as_str));
    }
    for o in &g.outputs {
        if !made.contains(o.as_str()) {
            out.push(o.clone());
        }
    }
    out
}

/// Run `nodes` in order. Values not found in `values` or `weights` come from `parent`. Values are
/// dropped after their last use unless named in `keep`. `on_step` sees each node's first output.
#[allow(clippy::too_many_arguments)]
pub fn run_nodes(
    nodes: &[Node], values: &mut HashMap<String, Arc<Tensor>>, weights: &HashMap<String, Arc<Tensor>>, dtypes: &HashMap<String, String>, parent: Option<&Scope>, opset: i64, keep: &[&str],
    mut on_step: Option<&mut dyn FnMut(&Step) -> Flow>,
) -> Result<()> {
    let mut last: HashMap<&str, usize> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for name in n.inputs.iter().chain(&n.captures) {
            last.insert(name.as_str(), i);
        }
    }
    for (index, node) in nodes.iter().enumerate() {
        crate::stop::check()?;
        let started = std::time::Instant::now();
        let ins: Vec<Option<Arc<Tensor>>> = node
            .inputs
            .iter()
            .map(|name| {
                if name.is_empty() {
                    return Ok(None);
                }
                values.get(name).or_else(|| weights.get(name)).cloned().or_else(|| parent.and_then(|p| p.get(name))).map(Some).ok_or_else(|| Error::new(format!("{} ({}) needs {name}, which nothing made", node.name, node.op)))
            })
            .collect::<Result<_>>()?;
        let refs: Vec<Option<&Tensor>> = ins.iter().map(|t| t.as_deref()).collect();
        let scope = Scope { values: &*values, weights, dtypes, parent, opset };
        let (mut outs, trace) = eval_in(node, &refs, &scope).map_err(|e| if e.0.contains(&node.name) || e.0 == "Stopped" { e } else { Error::new(format!("{} ({}): {e}", node.name, node.op)) })?;
        let seconds = started.elapsed().as_secs_f64();
        drop(refs);
        drop(ins);
        // Only the network's own steps count as layers, not the ones inside a loop or a branch.
        if parent.is_none() && crate::inner::awake() && is_layer(&node.op) && node.inputs.iter().any(|i| weights.contains_key(i)) {
            // A recurrent layer gives its last state beside all of them: the same state, changed alike.
            let twice = matches!(node.op.as_str(), "LSTM" | "GRU" | "RNN") && crate::inner::turning();
            outs.iter_mut().take(1 + usize::from(twice)).for_each(|t| hand_on(index, node, t));
        }
        let mut first = None;
        for (name, t) in node.outputs.iter().zip(outs) {
            if name.is_empty() {
                continue;
            }
            let t = Arc::new(t);
            if first.is_none() {
                first = Some(t.clone());
            }
            values.insert(name.clone(), t);
        }
        for name in node.inputs.iter().chain(&node.captures) {
            if last.get(name.as_str()) == Some(&index) && !keep.contains(&name.as_str()) && !weights.contains_key(name) {
                values.remove(name);
            }
        }
        if let (Some(out), Some(f)) = (first, on_step.as_mut()) {
            if let Flow::Stop = f(&Step { index, node, output: &out, seconds, trace: trace.as_ref() }) {
                bail!("Stopped");
            }
        }
    }
    Ok(())
}

/// What a layer of the network hands on, through `inner`: convolutions keep their channels first.
fn hand_on(index: usize, node: &Node, t: &mut Tensor) {
    let s = t.shape.clone();
    if node.op.contains("Conv") && s.len() >= 3 {
        let one: usize = s[1..].iter().product();
        if one > 0 {
            t.data.chunks_mut(one).for_each(|b| crate::inner::planes(index, b, s[1]));
        }
    } else if let Some(&width) = s.last() {
        crate::inner::layer(index, &mut t.data, width);
    }
}

/// Run a subgraph on `feeds` (bound to its inputs in order) inside `parent`; its outputs in order.
pub fn run_graph(g: &Graph, feeds: Vec<Arc<Tensor>>, parent: &Scope) -> Result<Vec<Arc<Tensor>>> {
    let mut values: HashMap<String, Arc<Tensor>> = g.inputs.iter().cloned().zip(feeds).collect();
    let keep: Vec<&str> = g.outputs.iter().map(String::as_str).collect();
    run_nodes(&g.nodes, &mut values, &g.weights, &g.dtypes, Some(parent), parent.opset, &keep, None)?;
    let scope = Scope { values: &values, weights: &g.weights, dtypes: &g.dtypes, parent: Some(parent), opset: parent.opset };
    g.outputs.iter().map(|o| scope.get(o).ok_or_else(|| Error::new(format!("The subgraph never made its output {o}")))).collect()
}

/// What the callback sees after each node.
pub struct Step<'a> {
    pub index: usize,
    pub node: &'a Node,
    pub output: &'a Tensor,
    pub seconds: f64,
    /// Time steps of a recurrent layer.
    pub trace: Option<&'a RnnTrace>,
}

fn port(entry: &Json) -> Port {
    let name = entry.get("name").and_then(Json::as_str).unwrap_or("").to_string();
    let dims = entry.get("shape").and_then(Json::as_array).unwrap_or(&[]).iter().map(|d| d.as_i64().filter(|&v| v > 0).map(|v| v as usize)).collect();
    Port { name, dims, integer: false }
}

impl Network {
    /// Open a network from a model file: an ONNX graph, or a recognisable state dict.
    pub fn open(path: &Path) -> Result<Network> {
        let source = modeldive_core::open(path)?;
        Network::from_source(source.as_ref())
    }

    /// Open a graph-less PyTorch file with choices for what it does not record.
    pub fn open_with(path: &Path, choices: &torch::Choices) -> Result<Network> {
        let source = modeldive_core::open(path)?;
        let mut net = match source.graph() {
            Some(graph) => Network::from_graph(source.as_ref(), &graph)?,
            None => torch::build_with(source.as_ref(), choices)?,
        };
        net.finish(source.path());
        net.names_from(source.as_ref());
        Ok(net)
    }

    pub fn from_source(source: &dyn Source) -> Result<Network> {
        let mut net = match source.graph() {
            Some(graph) => Network::from_graph(source, &graph)?,
            None => torch::build(source)?,
        };
        net.finish(source.path());
        net.names_from(source);
        Ok(net)
    }

    fn from_graph(source: &dyn Source, graph: &Json) -> Result<Network> {
        let mut dtypes: HashMap<String, String> = source.tensors().iter().map(|t| (t.name.clone(), t.dtype.clone())).collect();
        let nodes = nodes_from_json(graph.get("nodes").and_then(Json::as_array).unwrap_or(&[]), &mut dtypes);
        let mut weights = HashMap::new();
        for t in source.tensors() {
            let v = source.read(&t.name)?;
            weights.insert(t.name.clone(), Arc::new(Tensor::new(v.shape, v.data)));
        }
        let inputs = graph.get("inputs").and_then(Json::as_array).unwrap_or(&[]).iter().map(port).filter(|p| !weights.contains_key(&p.name)).collect();
        let outputs = graph.get("outputs").and_then(Json::as_array).unwrap_or(&[]).iter().map(port).collect();
        let opset = source.metadata().at(&["opsets", "ai.onnx"]).and_then(Json::as_i64).unwrap_or(17);
        Ok(Network { nodes, weights, inputs, outputs, family: Family::Other, params: 0, census: Vec::new(), origin: "ONNX graph".into(), labels: Vec::new(), feature_names: Vec::new(), vocab: Vec::new(), embedding: None, opset, dtypes, torch: None })
    }

    /// Feature names and class labels the file itself stores (tabular readers' `extras`).
    fn names_from(&mut self, source: &dyn Source) {
        let extras = source.extras();
        let list = |k: &str| -> Vec<String> { extras.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().map(|v| v.as_str().unwrap_or("").to_string()).collect() };
        if self.feature_names.is_empty() {
            self.feature_names = list("feature_names");
        }
        if self.labels.is_empty() {
            self.labels = list("class_labels");
        }
    }

    /// Work out what the network is, and read the files beside it.
    fn finish(&mut self, path: &Path) {
        self.params = self.weights.values().filter(|t| t.data.len() > 1).map(|t| t.data.len()).sum();
        self.census = census(&self.nodes);
        let input_names: Vec<String> = self.inputs.iter().map(|p| p.name.clone()).collect();
        for p in &mut self.inputs {
            p.integer = self.nodes.iter().any(|n| n.op == "Gather" && n.inputs.get(1) == Some(&p.name) && self.weights.contains_key(&n.inputs[0]));
        }
        self.embedding = self.nodes.iter().find(|n| n.op == "Gather" && n.inputs.get(1).is_some_and(|i| input_names.contains(i)) && self.weights.contains_key(&n.inputs[0])).map(|n| n.inputs[0].clone());
        self.family = classify(&self.nodes, &self.inputs, &self.outputs, &self.weights);
        let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let stem = stem.trim_end_matches("_state").to_string();
        let width = self.output_width();
        let lists = |names: &[String]| -> Vec<Vec<String>> { names.iter().filter_map(|n| read_list(&folder.join(n))).collect() };
        let label_files: Vec<String> = [format!("{stem}.labels.txt"), format!("{stem}.labels.json"), "labels.txt".into(), "labels.json".into(), "classes.txt".into(), "synset.txt".into()].into();
        if self.labels.is_empty() {
            self.labels = lists(&label_files).into_iter().find(|l| width.is_some_and(|w| l.len() == w)).unwrap_or_default();
        }
        if let Some(table) = self.embedding.as_ref().and_then(|e| self.weights.get(e)) {
            let rows = table.shape[0];
            let vocab_files: Vec<String> = [format!("{stem}.vocab.txt"), format!("{stem}.vocab.json"), "vocab.txt".into(), "vocab.json".into()].into();
            self.vocab = lists(&vocab_files).into_iter().find(|v| v.len() == rows || v.len() + 1 == rows).unwrap_or_default();
        }
    }

    /// Classes in the main output, when it is a vector of scores.
    pub fn output_width(&self) -> Option<usize> {
        let o = self.outputs.first()?;
        match o.dims.as_slice() {
            [Some(n)] | [_, Some(n)] => Some(*n),
            _ => None,
        }
    }

    /// The input as a picture: (channels, height, width), when it is one.
    pub fn picture_input(&self) -> Option<(usize, usize, usize)> {
        let p = self.inputs.first()?;
        match p.dims.as_slice() {
            [_, c, h, w] => {
                let c = c.unwrap_or(3);
                (c <= 4).then(|| (c, h.unwrap_or(224), w.unwrap_or(224)))
            }
            // A single picture without a batch ([C, H, W], as detection models take a list of them).
            [Some(c), h, w] if *c <= 4 && self.nodes.iter().any(|n| n.op == "Conv") && h.is_none_or(|v| v >= 16) && w.is_none_or(|v| v >= 16) => Some((*c, h.unwrap_or(320), w.unwrap_or(320))),
            _ => None,
        }
    }

    /// Whether a node's output stays a picture-like map [N, C, H, W].
    pub fn layers(&self) -> usize {
        self.nodes.iter().filter(|n| is_layer(&n.op)).count()
    }

    /// Run the network on the given inputs; `on_step` sees every node's first output.
    pub fn run(&self, feeds: Vec<(String, Tensor)>, on_step: &mut dyn FnMut(&Step) -> Flow) -> Result<HashMap<String, Arc<Tensor>>> {
        let mut values: HashMap<String, Arc<Tensor>> = HashMap::new();
        for (name, t) in feeds {
            values.insert(name, Arc::new(t));
        }
        for p in &self.inputs {
            if !values.contains_key(&p.name) {
                bail!("No value given for the input {}", p.name);
            }
        }
        let keep: Vec<&str> = self.outputs.iter().map(|o| o.name.as_str()).collect();
        run_nodes(&self.nodes, &mut values, &self.weights, &self.dtypes, None, self.opset, &keep, Some(on_step))?;
        Ok(values.into_iter().filter(|(k, _)| keep.contains(&k.as_str())).collect())
    }
}

/// Lines of a text file, or the entries of a JSON list or {index: name} / {token: index} object.
fn read_list(path: &Path) -> Option<Vec<String>> {
    let text = std::fs::read_to_string(path).ok()?;
    let fix = |s: &str| if s == "<space>" { " ".to_string() } else { s.to_string() };
    if path.extension().is_some_and(|e| e == "json") {
        let j = Json::parse(&text).ok()?;
        if let Some(a) = j.as_array() {
            return Some(a.iter().map(|v| v.as_str().map(fix).unwrap_or_else(|| v.to_compact())).collect());
        }
        let o = j.as_object()?;
        // {"0": "cat"} or {"cat": 0}
        let mut pairs: Vec<(usize, String)> = o
            .iter()
            .filter_map(|(k, v)| match (k.parse::<usize>(), v.as_i64()) {
                (Ok(i), _) => Some((i, v.as_str().map(fix).unwrap_or_default())),
                (_, Some(i)) => Some((i as usize, fix(k))),
                _ => None,
            })
            .collect();
        pairs.sort();
        return Some(pairs.into_iter().map(|(_, s)| s).collect());
    }
    let lines: Vec<String> = text.lines().map(|l| fix(l.trim_end_matches('\r'))).collect();
    let lines = if lines.last().is_some_and(String::is_empty) { lines[..lines.len() - 1].to_vec() } else { lines };
    (!lines.is_empty()).then_some(lines)
}

/// Operators that do real work (as opposed to moving shapes around); "layers" in the interface.
pub fn is_layer(op: &str) -> bool {
    matches!(
        op,
        "Conv" | "ConvTranspose" | "DeformConv" | "CausalConvWithState" | "Gemm" | "MatMul" | "GroupedMatMul" | "LSTM" | "GRU" | "RNN" | "Attention" | "LinearAttention" | "QLinearConv" | "QLinearMatMul" | "ConvInteger" | "MatMulInteger" | "QGemm" | "Einsum"
    )
}

pub fn census(nodes: &[Node]) -> Vec<(String, usize)> {
    let mut c: Vec<(String, usize)> = Vec::new();
    for n in nodes {
        match c.iter_mut().find(|(o, _)| *o == n.op) {
            Some(s) => s.1 += 1,
            None => c.push((n.op.clone(), 1)),
        }
    }
    c.sort_by_key(|a| std::cmp::Reverse(a.1));
    c
}

/// Decide the family from the operator census and the input/output shapes.
pub fn classify(nodes: &[Node], inputs: &[Port], outputs: &[Port], weights: &HashMap<String, Arc<Tensor>>) -> Family {
    let count = |op: &str| nodes.iter().filter(|n| n.op == op).count();
    if count("LSTM") + count("GRU") + count("RNN") > 0 {
        return Family::Recurrent;
    }
    // A loop whose body gates with sigmoids and multiplies by weights: a recurrent cell (TF's
    // non-unrolled Keras LSTM/GRU, ONNX Loop/Scan exports).
    let recurrent_body = nodes.iter().filter(|n| n.op == "Loop" || n.op == "Scan").flat_map(|n| n.graphs.iter()).any(|(_, g)| {
        g.nodes.iter().any(|m| m.op == "Sigmoid") && g.nodes.iter().any(|m| m.op == "MatMul" || m.op == "Gemm")
    });
    if recurrent_body {
        return Family::Recurrent;
    }
    let products = count("MatMul") + count("Gemm") + count("QLinearMatMul") + count("MatMulInteger") + count("QGemm");
    // Attention: two activation × activation products around a softmax, and layer norms.
    let act_matmuls = nodes.iter().filter(|n| n.op == "MatMul" && n.inputs.iter().all(|i| !weights.contains_key(i))).count();
    if count("Attention") > 0 || (count("Softmax") > 0 && act_matmuls >= 2 && (count("LayerNormalization") > 0 || count("ReduceMean") >= 2)) {
        return Family::Transformer;
    }
    let same_out = match (inputs.first(), outputs.first()) {
        (Some(i), Some(o)) => i.dims.len() == o.dims.len() && i.dims.iter().zip(&o.dims).skip(1).all(|(a, b)| a.is_some() && a == b),
        _ => false,
    };
    let convs = count("Conv") + count("QLinearConv") + count("ConvInteger");
    if convs + count("ConvTranspose") > 0 {
        if count("ConvTranspose") > 0 && same_out || (same_out && (count("Resize") + count("Upsample") + count("DepthToSpace")) > 0) {
            return Family::Autoencoder;
        }
        return Family::Convolutional;
    }
    if products > 0 {
        if same_out && products >= 2 {
            return Family::Autoencoder;
        }
        return Family::Mlp;
    }
    Family::Other
}

/// Read axes given as an input (newer opsets) or an attribute (older ones).
fn axes_of(node: &Node, ins: &[Option<&Tensor>], at: usize, rank: usize) -> Result<Option<Vec<usize>>> {
    let raw = match ops::optional(ins, at) {
        Some(t) => Some(t.ints()),
        None => node.ints("axes"),
    };
    raw.map(|v| v.into_iter().map(|a| ops::axis(a, rank)).collect()).transpose()
}

/// Run one node with nothing around it (no subgraph values, no element types).
pub fn eval(node: &Node, ins: &[Option<&Tensor>], opset: i64) -> Result<(Vec<Tensor>, Option<RnnTrace>)> {
    let (values, weights, dtypes) = (HashMap::new(), HashMap::new(), HashMap::new());
    eval_in(node, ins, &Scope { values: &values, weights: &weights, dtypes: &dtypes, parent: None, opset })
}

/// Run one node with explicit input element-type metadata (for dtype-sensitive ops like BitCast,
/// Bitwise*, Pack, QuantizeLinear, etc.).
pub fn eval_with_dtypes(
    node: &Node,
    ins: &[Option<&Tensor>],
    dtypes: &HashMap<String, String>,
    opset: i64,
) -> Result<(Vec<Tensor>, Option<RnnTrace>)> {
    let (values, weights) = (HashMap::new(), HashMap::new());
    eval_in(node, ins, &Scope { values: &values, weights: &weights, dtypes, parent: None, opset })
}

/// Per-operator wall time, collected when `MODELDIVE_OPPROF` is set (see `op_profile`).
static OP_TIMES: std::sync::Mutex<Vec<(String, f64, usize)>> = std::sync::Mutex::new(Vec::new());

/// The collected per-operator times (op, seconds, calls), slowest first; clears them.
pub fn op_profile() -> Vec<(String, f64, usize)> {
    let mut v = std::mem::take(&mut *OP_TIMES.lock().unwrap_or_else(|e| e.into_inner()));
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

fn eval_in(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<(Vec<Tensor>, Option<RnnTrace>)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("MODELDIVE_OPPROF").is_some()) || matches!(node.op.as_str(), "Loop" | "If" | "Scan") {
        return eval_op(node, ins, scope);
    }
    let started = std::time::Instant::now();
    let r = eval_op(node, ins, scope);
    let dt = started.elapsed().as_secs_f64();
    let key = match (node.op.as_str(), node.int("group", 1)) {
        ("Conv", g) if g > 1 => format!("Conv(group {g})"),
        (op, _) => op.to_string(),
    };
    let mut t = OP_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    match t.iter_mut().find(|e| e.0 == key) {
        Some(e) => {
            e.1 += dt;
            e.2 += 1;
        }
        None => t.push((key, dt, 1)),
    }
    r
}

fn eval_op(node: &Node, ins: &[Option<&Tensor>], scope: &Scope) -> Result<(Vec<Tensor>, Option<RnnTrace>)> {
    use ops::input;
    let opset = scope.opset;
    if let Some(r) = control::eval_traced(node, ins, scope)? {
        return Ok(r);
    }
    if let Some(r) = onnx_ext::eval_pre(node, ins, scope)? {
        return Ok((r, None));
    }
    if let Some(r) = seq::eval(node, ins, scope)? {
        return Ok((r, None));
    }
    if let Some(r) = quant::eval(node, ins, scope)? {
        return Ok((r, None));
    }
    if let Some(r) = kernels::eval(node, ins)? {
        return Ok((r, None));
    }
    if let Some(r) = ml::eval(node, ins)? {
        return Ok((r, None));
    }
    if let Some(r) = more::eval(node, ins, opset)? {
        return Ok((r, None));
    }
    if let Some(r) = onnx_ext::eval(node, ins, scope)? {
        return Ok((r, None));
    }
    let x = || input(ins, 0, node);
    let one = |t: Tensor| Ok((vec![t], None));
    let op = node.op.as_str();
    if let Some(f) = ops::binary_fn(op) {
        if op == "Sum" || op == "Max" || op == "Min" || op == "Mean" {
            let mut acc = x()?.clone();
            for i in 1..ins.len() {
                acc = ops::binary(&acc, input(ins, i, node)?, f)?;
            }
            return one(acc);
        }
        return one(ops::binary(x()?, input(ins, 1, node)?, f)?);
    }
    if let Some(x0) = ins.first().copied().flatten() {
        if let Some(t) = ops::unary(node, x0) {
            return one(t);
        }
    }
    match op {
        "Mean" => {
            let mut acc = x()?.clone();
            for i in 1..ins.len() {
                acc = ops::binary(&acc, input(ins, i, node)?, |a, b| a + b)?;
            }
            let n = ins.len() as f32;
            acc.data.iter_mut().for_each(|v| *v /= n);
            one(acc)
        }
        "Conv" => one(ops::conv(node, x()?, input(ins, 1, node)?, ops::optional(ins, 2))?),
        "ConvTranspose" => one(ops::conv_transpose(node, x()?, input(ins, 1, node)?, ops::optional(ins, 2))?),
        "MaxPool" => {
            let (y, idx) = ops::pool_with_indices(node, x()?, true)?;
            Ok((vec![y, idx], None))
        }
        "AveragePool" => one(ops::pool(node, x()?, false)?),
        "GlobalAveragePool" => one(ops::global_pool(x()?, false)),
        "GlobalMaxPool" => one(ops::global_pool(x()?, true)),
        "BatchNormalization" => one(ops::batch_norm(x()?, input(ins, 1, node)?, input(ins, 2, node)?, input(ins, 3, node)?, input(ins, 4, node)?, node.float("epsilon", 1e-5))),
        "InstanceNormalization" => one(ops::instance_norm(x()?, input(ins, 1, node)?, input(ins, 2, node)?, node.float("epsilon", 1e-5))),
        "LayerNormalization" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", -1), x.shape.len())?;
            one(ops::layer_norm(x, ops::optional(ins, 1), ops::optional(ins, 2), ax, node.float("epsilon", 1e-5)))
        }
        "Clip" => {
            let (lo, hi) = if opset >= 11 {
                (ops::optional(ins, 1).map_or(f32::NEG_INFINITY, |t| t.data[0]), ops::optional(ins, 2).map_or(f32::INFINITY, |t| t.data[0]))
            } else {
                (node.float("min", f32::NEG_INFINITY), node.float("max", f32::INFINITY))
            };
            let x = x()?;
            one(Tensor::new(x.shape.clone(), x.data.iter().map(|v| v.clamp(lo, hi)).collect()))
        }
        "Softmax" | "LogSoftmax" => {
            let x = x()?;
            let default = if opset >= 13 { -1 } else { 1 };
            let ax = ops::axis(node.int("axis", default), x.shape.len())?;
            if opset < 13 && ax + 1 < x.shape.len() {
                // Older opsets flatten everything from the axis on.
                let outer: usize = x.shape[..ax].iter().product();
                let flat = Tensor::new(vec![outer, x.numel() / outer.max(1)], x.data.clone());
                let y = ops::softmax(&flat, 1, op == "LogSoftmax");
                return one(Tensor::new(x.shape.clone(), y.data));
            }
            one(ops::softmax(x, ax, op == "LogSoftmax"))
        }
        "Gemm" => one(ops::gemm_op(node, x()?, input(ins, 1, node)?, ops::optional(ins, 2))?),
        "MatMul" => one(ops::matmul(x()?, input(ins, 1, node)?)?),
        "Concat" => {
            let parts: Vec<&Tensor> = ins.iter().flatten().copied().collect();
            if parts.is_empty() {
                bail!("Concat with no inputs");
            }
            let rank = parts.iter().map(|p| p.shape.len()).max().unwrap_or(1);
            let ax = ops::axis(node.int("axis", 0), rank)?;
            let parts: Vec<&Tensor> = parts.into_iter().filter(|p| p.shape.len() == rank).collect();
            one(ops::concat(&parts, ax)?)
        }
        "Flatten" => {
            let x = x()?;
            let a = node.int("axis", 1);
            let a = if a < 0 { a + x.shape.len() as i64 } else { a } as usize;
            let outer: usize = x.shape[..a.min(x.shape.len())].iter().product();
            one(Tensor::new(vec![outer, x.numel() / outer.max(1)], x.data.clone()))
        }
        "Reshape" => {
            let spec = match ops::optional(ins, 1) {
                Some(s) => s.ints(),
                None => node.ints("shape").unwrap_or_default(),
            };
            one(ops::reshape(x()?, &spec, node.int("allowzero", 0) == 1)?)
        }
        "Transpose" => {
            let x = x()?;
            let rank = x.shape.len();
            let perm: Vec<usize> = match node.ints("perm") {
                Some(p) => p.into_iter().map(|v| ops::axis(v, rank)).collect::<Result<_>>()?,
                None => (0..rank).rev().collect(),
            };
            let mut seen = vec![false; rank];
            if perm.len() != rank || perm.iter().any(|&p| std::mem::replace(&mut seen[p], true)) {
                bail!("{}: permutation {perm:?} for a tensor of rank {rank}", node.name);
            }
            one(ops::transpose(x, &perm))
        }
        "Squeeze" => {
            let x = x()?;
            let axes = axes_of(node, ins, 1, x.shape.len())?;
            let shape: Vec<usize> = x.shape.iter().enumerate().filter(|(i, &d)| match &axes {
                Some(a) => !a.contains(i),
                None => d != 1,
            }).map(|(_, &d)| d).collect();
            one(Tensor::new(shape, x.data.clone()))
        }
        "Unsqueeze" => {
            let x = x()?;
            let raw = match ops::optional(ins, 1) {
                Some(t) => t.ints(),
                None => node.ints("axes").unwrap_or_default(),
            };
            let rank = x.shape.len() + raw.len();
            let mut axes: Vec<usize> = raw.into_iter().map(|a| ops::axis(a, rank)).collect::<Result<_>>()?;
            axes.sort();
            let mut shape = x.shape.clone();
            for a in axes {
                shape.insert(a.min(shape.len()), 1);
            }
            one(Tensor::new(shape, x.data.clone()))
        }
        "Slice" => {
            let x = x()?;
            if opset < 10 || ins.len() < 3 {
                let (s, e) = (node.ints("starts").unwrap_or_default(), node.ints("ends").unwrap_or_default());
                return one(ops::slice(x, &s, &e, node.ints("axes"), None)?);
            }
            let s = input(ins, 1, node)?.ints();
            let e = input(ins, 2, node)?.ints();
            one(ops::slice(x, &s, &e, ops::optional(ins, 3).map(Tensor::ints), ops::optional(ins, 4).map(Tensor::ints))?)
        }
        "Gather" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", 0), x.shape.len())?;
            let idx = input(ins, 1, node)?;
            let b = node.int("batch_dims", 0);
            if b > 0 {
                return one(ops::gather_batched(x, idx, ax, b as usize)?);
            }
            one(ops::gather(x, idx, ax)?)
        }
        "Shape" => {
            let x = x()?;
            let r = x.shape.len() as i64;
            let fix = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
            let (s, e) = (fix(node.int("start", 0)), fix(node.int("end", r)));
            let dims: Vec<f32> = x.shape[s..e.max(s)].iter().map(|&d| d as f32).collect();
            one(Tensor::new(vec![dims.len()], dims))
        }
        "Size" => one(Tensor::scalar(x()?.numel() as f32)),
        "Constant" => {
            if let Some(t) = node.tensor("value") {
                return one(t);
            }
            if let Some(v) = node.attrs.get("value_float").and_then(Json::as_f64) {
                return one(Tensor::scalar(v as f32));
            }
            if let Some(v) = node.attrs.get("value_int").and_then(Json::as_i64) {
                return one(Tensor::scalar(v as f32));
            }
            if let Some(v) = node.floats("value_floats") {
                return one(Tensor::new(vec![v.len()], v));
            }
            if let Some(v) = node.ints("value_ints") {
                return one(Tensor::new(vec![v.len()], v.into_iter().map(|v| v as f32).collect()));
            }
            bail!("{}: a Constant whose value could not be read", node.name)
        }
        "ConstantOfShape" => {
            let shape: Vec<usize> = x()?.ints().into_iter().map(|d| d.max(0) as usize).collect();
            let v = node.tensor("value").and_then(|t| t.data.first().copied()).unwrap_or(0.0);
            let n = ops::checked_numel(&shape, "ConstantOfShape")?;
            one(Tensor::new(shape, vec![v; n]))
        }
        "Cast" => one(ops::cast_with(x()?, node.int("to", 1), node.int("saturate", 1) != 0, node.str("round_mode").unwrap_or("up"))),
        "CastLike" => {
            let to = node.inputs.get(1).and_then(|n| scope.dtype(n)).and_then(ops::dtype_code).unwrap_or(1);
            one(ops::cast_with(x()?, to, node.int("saturate", 1) != 0, node.str("round_mode").unwrap_or("up")))
        }
        "Identity" => one(x()?.clone()),
        "Dropout" => {
            let x = x()?.clone();
            let n = x.numel();
            let shape = x.shape.clone();
            Ok((vec![x, Tensor::new(shape, vec![1.0; n])], None))
        }
        "Pad" => {
            let x = x()?;
            let mode = node.str("mode").unwrap_or("constant").to_string();
            let (mut pads, value) = if opset >= 11 {
                (input(ins, 1, node)?.ints(), ops::optional(ins, 2).and_then(|t| t.data.first().copied()).unwrap_or(0.0))
            } else {
                (node.ints("pads").unwrap_or_default(), node.float("value", 0.0))
            };
            if let Some(axes) = ops::optional(ins, 3) {
                // Pads for some axes only: spread them to all.
                let rank = x.shape.len();
                let axes: Vec<usize> = axes.ints().into_iter().map(|a| ops::axis(a, rank)).collect::<Result<_>>()?;
                let mut full = vec![0i64; 2 * rank];
                for (i, &a) in axes.iter().enumerate() {
                    full[a] = pads[i];
                    full[a + rank] = pads[i + axes.len()];
                }
                pads = full;
            }
            one(ops::pad(x, &pads, &mode, value)?)
        }
        "Resize" | "Upsample" => {
            let x = x()?;
            let (scales, sizes) = if op == "Upsample" {
                (ops::optional(ins, 1).map(|t| t.data.clone()).or_else(|| node.floats("scales")), None)
            } else if opset < 11 {
                (ops::optional(ins, 1).map(|t| t.data.clone()), None)
            } else {
                (ops::optional(ins, 2).map(|t| t.data.clone()), ops::optional(ins, 3).map(Tensor::ints))
            };
            let roi = if op == "Resize" && opset >= 11 { ops::optional(ins, 1).map(|t| t.data.clone()).filter(|r| !r.is_empty()) } else { None };
            one(ops::resize(node, x, scales, sizes, roi, op == "Upsample")?)
        }
        "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceSumSquare" | "ReduceL2" => {
            let x = x()?;
            let rank = x.shape.len();
            let from_input = op == "ReduceSum" && opset >= 13 || opset >= 18 || ops::optional(ins, 1).is_some();
            let axes = if from_input { axes_of(node, ins, 1, rank)? } else { node.ints("axes").map(|v| v.into_iter().map(|a| ops::axis(a, rank)).collect::<Result<Vec<_>>>()).transpose()? };
            let axes = match axes {
                Some(a) if !a.is_empty() => a,
                _ if node.int("noop_with_empty_axes", 0) == 1 => return one(x.clone()),
                _ => (0..rank).collect(),
            };
            let how = match op {
                "ReduceMean" => ops::Reduce::Mean,
                "ReduceSum" => ops::Reduce::Sum,
                "ReduceMax" => ops::Reduce::Max,
                "ReduceMin" => ops::Reduce::Min,
                "ReduceProd" => ops::Reduce::Prod,
                "ReduceSumSquare" => ops::Reduce::SumSquare,
                _ => ops::Reduce::L2,
            };
            one(ops::reduce(x, &axes, node.int("keepdims", 1) == 1, how))
        }
        "ArgMax" | "ArgMin" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", 0), x.shape.len())?;
            one(ops::argmax(x, ax, node.int("keepdims", 1) == 1, node.int("select_last_index", 0) == 1, op == "ArgMin"))
        }
        "Where" => one(ops::where_op(x()?, input(ins, 1, node)?, input(ins, 2, node)?)?),
        "Expand" => {
            let shape: Vec<usize> = input(ins, 1, node)?.ints().into_iter().map(|d| d.max(0) as usize).collect();
            one(ops::expand(x()?, &shape)?)
        }
        "Tile" => one(ops::tile(x()?, &input(ins, 1, node)?.ints())?),
        "Range" => {
            let first = |t: &Tensor| t.data.first().copied().ok_or_else(|| Error::new(format!("{}: Range with an empty input", node.name)));
            let (s, l, d) = (first(x()?)?, first(input(ins, 1, node)?)?, first(input(ins, 2, node)?)?);
            let steps = ((l - s) / d).ceil();
            if steps.is_nan() || steps == f32::INFINITY {
                bail!("{}: Range from {s} to {l} by {d} does not end", node.name);
            }
            let n = steps.max(0.0) as usize;
            ops::checked_numel(&[n], "Range")?;
            one(Tensor::new(vec![n], (0..n).map(|i| s + i as f32 * d).collect()))
        }
        "Split" => {
            let x = x()?;
            let ax = ops::axis(node.int("axis", 0), x.shape.len())?;
            let parts = node.outputs.len().max(1);
            let sizes: Vec<usize> = match ops::optional(ins, 1).map(Tensor::ints).or_else(|| node.ints("split")) {
                Some(s) => s.into_iter().map(|v| v as usize).collect(),
                None => {
                    let parts = node.int("num_outputs", parts as i64) as usize;
                    let each = x.shape[ax].div_ceil(parts);
                    (0..parts).map(|i| each.min(x.shape[ax].saturating_sub(i * each))).collect()
                }
            };
            Ok((ops::split(x, ax, &sizes)?, None))
        }
        "DepthToSpace" => one(ops::depth_to_space(x()?, node.int("blocksize", 2) as usize, node.str("mode") == Some("CRD"))?),
        "SpaceToDepth" => one(ops::space_to_depth_mode(x()?, node.int("blocksize", 2) as usize, node.str("mode") == Some("CRD"))?),
        "LSTM" | "GRU" | "RNN" => {
            let cell = match op {
                "LSTM" => Cell::Lstm,
                "GRU" => Cell::Gru,
                _ => Cell::Rnn,
            };
            let (outs, trace) = rnn::run(node, cell, ins)?;
            Ok((outs, Some(trace)))
        }
        other => bail!("The operator {other} (node {}) is not supported yet", node.name),
    }
}

#[cfg(test)]
mod tests;
