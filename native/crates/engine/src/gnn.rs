//! Graph neural networks: PyTorch Geometric layers run natively.
//!
//! A `Graph` is nodes with features plus directed edges `src → dst` (PyG's `edge_index[0]` and
//! `edge_index[1]`: messages flow from the source to the target, and every aggregation is over
//! a node's incoming edges). A `Gnn` is a list of `Step`s run in order: message-passing layers
//! (GCN, GraphSAGE, GAT, GATv2, GIN, GINE), per-node layers (linear, activations, batch norm),
//! a global pooling that turns node rows into graph rows, and a readout head. Loading lives in
//! `gnn_load`, datasets in `gnn_data`, the force-directed layout in `gnn_layout`.
//!
//! Every step's output is kept in a `Trace` (the embeddings after each layer, GAT attention
//! per edge and head), so the interface can show messages flowing layer by layer.

use modeldive_core::{bail, Result};

/// A graph, or a batch of graphs (`batch[node]` = which graph the node belongs to).
#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub n: usize,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    /// Node features, `n × f` row-major.
    pub x: Vec<f32>,
    pub f: usize,
    /// Edge features, `edges × edge_f` (MUTAG bond types, GINE), when present.
    pub edge_attr: Vec<f32>,
    pub edge_f: usize,
    /// Node labels (−1 = unknown).
    pub y: Vec<i64>,
    /// Graph id per node (all zero for a single graph) and the number of graphs.
    pub batch: Vec<u32>,
    pub graphs: usize,
    /// Graph labels, one per graph (graph classification).
    pub graph_y: Vec<i64>,
    pub names: Vec<String>,
    pub classes: Vec<String>,
    /// Planetoid's standard split (empty when the dataset has none).
    pub train: Vec<bool>,
    pub val: Vec<bool>,
    pub test: Vec<bool>,
    pub title: String,
}

impl Graph {
    pub fn edges(&self) -> usize {
        self.src.len()
    }
    /// The feature row of a node.
    pub fn row(&self, i: usize) -> &[f32] {
        &self.x[i * self.f..(i + 1) * self.f]
    }
    /// Check sizes and indices.
    pub fn validate(&self) -> Result<()> {
        let Some(x_req) = self.n.checked_mul(self.f) else {
            bail!("node feature dimensions overflow ({} × {})", self.n, self.f);
        };
        if self.x.len() != x_req {
            bail!("node features: {} values for {} nodes × {} features", self.x.len(), self.n, self.f);
        }
        if self.src.len() != self.dst.len() {
            bail!("edge list: {} sources, {} targets", self.src.len(), self.dst.len());
        }
        if let Some(bad) = self.src.iter().chain(&self.dst).find(|&&v| v as usize >= self.n) {
            bail!("edge list names node {bad}, but the graph has {} nodes", self.n);
        }
        if self.edge_f > 0 {
            let Some(e_req) = self.edges().checked_mul(self.edge_f) else {
                bail!("edge feature dimensions overflow ({} × {})", self.edges(), self.edge_f);
            };
            if self.edge_attr.len() != e_req {
                bail!("edge features: {} values for {} edges × {}", self.edge_attr.len(), self.edges(), self.edge_f);
            }
        }
        if !self.batch.is_empty() && self.batch.len() != self.n {
            bail!("batch vector has {} entries for {} nodes", self.batch.len(), self.n);
        }
        Ok(())
    }
    pub fn batch_of(&self, i: usize) -> usize {
        self.batch.get(i).copied().unwrap_or(0) as usize
    }
    pub fn graph_count(&self) -> usize {
        self.graphs.max(1)
    }
    /// Undirected neighbour lists (both directions, no duplicates, no self loops).
    pub fn neighbours(&self) -> Vec<Vec<u32>> {
        let mut nb = vec![Vec::new(); self.n];
        for (&a, &b) in self.src.iter().zip(&self.dst) {
            if a != b && (a as usize) < self.n && (b as usize) < self.n {
                nb[a as usize].push(b);
                nb[b as usize].push(a);
            }
        }
        for l in nb.iter_mut() {
            l.sort_unstable();
            l.dedup();
        }
        nb
    }
    /// Nodes within `k` hops of `centre` (undirected), with their hop distance, centre first.
    pub fn k_hop(&self, centre: usize, k: usize) -> Vec<(usize, usize)> {
        let nb = self.neighbours();
        let mut dist = vec![usize::MAX; self.n];
        let mut out = vec![(centre, 0)];
        if centre >= self.n {
            return Vec::new();
        }
        dist[centre] = 0;
        let mut at = 0;
        while at < out.len() {
            let (v, d) = out[at];
            at += 1;
            if d == k {
                continue;
            }
            for &w in &nb[v] {
                if dist[w as usize] == usize::MAX {
                    dist[w as usize] = d + 1;
                    out.push((w as usize, d + 1));
                }
            }
        }
        out
    }
    /// One graph of a batch, renumbered from 0.
    pub fn subgraph(&self, g: usize) -> Graph {
        let keep: Vec<usize> = (0..self.n).filter(|&i| self.batch_of(i) == g).collect();
        let mut map = vec![u32::MAX; self.n];
        for (j, &i) in keep.iter().enumerate() {
            map[i] = j as u32;
        }
        let mut out = Graph { n: keep.len(), f: self.f, edge_f: self.edge_f, graphs: 1, classes: self.classes.clone(), title: format!("{} #{g}", self.title), ..Default::default() };
        for &i in &keep {
            out.x.extend_from_slice(self.row(i));
            out.y.push(self.y.get(i).copied().unwrap_or(-1));
            out.names.push(self.names.get(i).cloned().unwrap_or_else(|| i.to_string()));
        }
        for e in 0..self.edges() {
            let (a, b) = (self.src[e] as usize, self.dst[e] as usize);
            if map[a] != u32::MAX && map[b] != u32::MAX {
                out.src.push(map[a]);
                out.dst.push(map[b]);
                if self.edge_f > 0 {
                    out.edge_attr.extend_from_slice(&self.edge_attr[e * self.edge_f..(e + 1) * self.edge_f]);
                }
            }
        }
        out.batch = vec![0; out.n];
        out.graph_y = vec![self.graph_y.get(g).copied().unwrap_or(-1)];
        out
    }
    /// Several graphs as one batch (PyG's `Batch.from_data_list`).
    pub fn batched(list: &[Graph]) -> Graph {
        let mut out = Graph { f: list.first().map_or(0, |g| g.f), edge_f: list.first().map_or(0, |g| g.edge_f), graphs: list.len(), ..Default::default() };
        for (gi, g) in list.iter().enumerate() {
            let base = out.n as u32;
            out.x.extend_from_slice(&g.x);
            out.y.extend(g.y.iter().copied().chain(std::iter::repeat(-1)).take(g.n));
            out.src.extend(g.src.iter().map(|&v| v + base));
            out.dst.extend(g.dst.iter().map(|&v| v + base));
            out.edge_attr.extend_from_slice(&g.edge_attr);
            out.batch.extend(std::iter::repeat_n(gi as u32, g.n));
            out.graph_y.push(g.graph_y.first().copied().unwrap_or(-1));
            out.n += g.n;
        }
        out.classes = list.first().map(|g| g.classes.clone()).unwrap_or_default();
        out
    }
}

/// A dense matrix stored like `nn.Linear.weight`: `rows = out`, `cols = in`.
#[derive(Debug, Clone, Default)]
pub struct Lin {
    pub w: Vec<f32>,
    pub out: usize,
    pub inp: usize,
    pub b: Option<Vec<f32>>,
}

impl Lin {
    pub fn apply(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut y = if self.inp == 0 || n == 0 { vec![0.0; n * self.out] } else { crate::nn::matmul_nt(x, n, self.inp, &self.w, self.out) };
        if let Some(b) = &self.b {
            for r in y.chunks_mut(self.out.max(1)) {
                for (v, bb) in r.iter_mut().zip(b) {
                    *v += bb;
                }
            }
        }
        y
    }
    pub fn params(&self) -> usize {
        self.w.len() + self.b.as_ref().map_or(0, Vec::len)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Act {
    Relu,
    Elu(f32),
    Leaky(f32),
    Tanh,
    Sigmoid,
    Gelu,
    Silu,
    Identity,
}

impl Act {
    pub fn from_class(class: &str, settings: &modeldive_core::Json) -> Option<Act> {
        let leaf = class.rsplit('.').next().unwrap_or(class);
        let f = |k: &str, d: f64| settings.get(k).and_then(modeldive_core::Json::as_f64).unwrap_or(d) as f32;
        Some(match leaf {
            "ReLU" => Act::Relu,
            "ELU" => Act::Elu(f("alpha", 1.0)),
            "LeakyReLU" => Act::Leaky(f("negative_slope", 0.01)),
            "Tanh" => Act::Tanh,
            "Sigmoid" => Act::Sigmoid,
            "GELU" => Act::Gelu,
            "SiLU" => Act::Silu,
            "Identity" => Act::Identity,
            _ => return None,
        })
    }
    pub fn from_name(s: &str) -> Option<Act> {
        Some(match s.to_ascii_lowercase().as_str() {
            "relu" => Act::Relu,
            "elu" => Act::Elu(1.0),
            "leaky_relu" | "leakyrelu" => Act::Leaky(0.01),
            "tanh" => Act::Tanh,
            "sigmoid" => Act::Sigmoid,
            "gelu" => Act::Gelu,
            "silu" | "swish" => Act::Silu,
            "none" | "identity" | "linear" => Act::Identity,
            _ => return None,
        })
    }
    pub fn f(self, v: f32) -> f32 {
        match self {
            Act::Relu => v.max(0.0),
            Act::Elu(a) => if v > 0.0 { v } else { a * (v.exp() - 1.0) },
            Act::Leaky(s) => if v > 0.0 { v } else { s * v },
            Act::Tanh => v.tanh(),
            Act::Sigmoid => 1.0 / (1.0 + (-v).exp()),
            Act::Gelu => 0.5 * v * (1.0 + erf(v / std::f32::consts::SQRT_2)),
            Act::Silu => v / (1.0 + (-v).exp()),
            Act::Identity => v,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Act::Relu => "ReLU",
            Act::Elu(_) => "ELU",
            Act::Leaky(_) => "LeakyReLU",
            Act::Tanh => "tanh",
            Act::Sigmoid => "sigmoid",
            Act::Gelu => "GELU",
            Act::Silu => "SiLU",
            Act::Identity => "identity",
        }
    }
}

fn erf(x: f32) -> f32 {
    // Abramowitz–Stegun 7.1.26 is too coarse for parity; use the f64 series/continued fraction.
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let y = 1.0 - t * (-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))).exp();
    (if x >= 0.0 { y } else { -y }) as f32
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pool {
    Mean,
    Max,
    Add,
}

impl Pool {
    pub fn name(self) -> &'static str {
        match self {
            Pool::Mean => "mean",
            Pool::Max => "max",
            Pool::Add => "add",
        }
    }
    pub fn from_name(s: &str) -> Option<Pool> {
        Some(match s {
            "mean" | "global_mean_pool" | "MeanAggregation" => Pool::Mean,
            "max" | "global_max_pool" | "MaxAggregation" => Pool::Max,
            "add" | "sum" | "global_add_pool" | "SumAggregation" => Pool::Add,
            _ => return None,
        })
    }
}

/// An LSTM (one layer, PyTorch gate order i, f, g, o) for GraphSAGE's LSTM aggregator.
#[derive(Debug, Clone, Default)]
pub struct Lstm {
    pub w_ih: Vec<f32>,
    pub w_hh: Vec<f32>,
    pub b: Vec<f32>,
    pub hidden: usize,
    pub inp: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Aggr {
    Mean,
    Max,
    Sum,
    Lstm,
}

impl Aggr {
    pub fn from_name(s: &str) -> Option<Aggr> {
        Some(match s {
            "mean" => Aggr::Mean,
            "max" => Aggr::Max,
            "add" | "sum" => Aggr::Sum,
            "lstm" => Aggr::Lstm,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Aggr::Mean => "mean",
            Aggr::Max => "max",
            Aggr::Sum => "sum",
            Aggr::Lstm => "LSTM",
        }
    }
}

/// One step of a GNN.
#[derive(Debug, Clone)]
pub enum Step {
    /// GCNConv: `D^-½ (A + I) D^-½ X W + b`.
    Gcn { lin: Lin, bias: Option<Vec<f32>>, self_loops: bool, normalize: bool, improved: bool },
    /// SAGEConv: `lin_l(aggr_j x_j) + lin_r(x_i)`, optionally projected first and L2-normalised.
    Sage { lin_l: Lin, lin_r: Option<Lin>, aggr: Aggr, normalize: bool, project: Option<Lin>, lstm: Option<Lstm> },
    /// GATConv: additive attention per head over incoming edges (plus self loops).
    Gat { lin: Lin, att_src: Vec<f32>, att_dst: Vec<f32>, heads: usize, ch: usize, concat: bool, slope: f32, self_loops: bool, bias: Option<Vec<f32>>, lin_edge: Option<Lin>, att_edge: Vec<f32>, res: Option<Lin> },
    /// GATv2Conv: `a · LeakyReLU(W_l x_j + W_r x_i)`.
    Gatv2 { lin_l: Lin, lin_r: Lin, att: Vec<f32>, heads: usize, ch: usize, concat: bool, slope: f32, self_loops: bool, bias: Option<Vec<f32>>, lin_edge: Option<Lin>, res: Option<Lin> },
    /// GINConv / GINEConv: `mlp((1 + ε) x_i + Σ_j m_j)`; GINE messages are `ReLU(x_j + lin(e_ji))`.
    Gin { mlp: Vec<Step>, eps: f32, edge: bool, lin_edge: Option<Lin> },
    Linear(Lin),
    Act(Act),
    /// Batch norm in evaluation mode (running statistics).
    Norm { mean: Vec<f32>, var: Vec<f32>, w: Vec<f32>, b: Vec<f32>, eps: f32 },
    /// Layer norm over the features of each row.
    LayerNorm { w: Vec<f32>, b: Vec<f32>, eps: f32 },
    /// Global pooling: node rows → one row per graph.
    Pool(Pool),
    /// Log-softmax (a no-op for the argmax; kept so outputs match the model's).
    LogSoftmax,
}

impl Step {
    pub fn kind(&self) -> &'static str {
        match self {
            Step::Gcn { .. } => "GCN",
            Step::Sage { .. } => "GraphSAGE",
            Step::Gat { .. } => "GAT",
            Step::Gatv2 { .. } => "GATv2",
            Step::Gin { edge: false, .. } => "GIN",
            Step::Gin { edge: true, .. } => "GINE",
            Step::Linear(_) => "Linear",
            Step::Act(a) => a.name(),
            Step::Norm { .. } => "BatchNorm",
            Step::LayerNorm { .. } => "LayerNorm",
            Step::Pool(p) => p.name(),
            Step::LogSoftmax => "log_softmax",
        }
    }
    /// Message passing (reads the edges).
    pub fn is_conv(&self) -> bool {
        matches!(self, Step::Gcn { .. } | Step::Sage { .. } | Step::Gat { .. } | Step::Gatv2 { .. } | Step::Gin { .. })
    }
    pub fn out_width(&self, inp: usize) -> usize {
        match self {
            Step::Gcn { lin, .. } => lin.out,
            Step::Sage { lin_l, .. } => lin_l.out,
            Step::Gat { heads, ch, concat, .. } | Step::Gatv2 { heads, ch, concat, .. } => if *concat { heads * ch } else { *ch },
            Step::Gin { mlp, .. } => mlp.iter().fold(inp, |w, s| s.out_width(w)),
            Step::Linear(l) => l.out,
            _ => inp,
        }
    }
    pub fn params(&self) -> usize {
        let o = |l: &Option<Lin>| l.as_ref().map_or(0, Lin::params);
        let v = |b: &Option<Vec<f32>>| b.as_ref().map_or(0, Vec::len);
        match self {
            Step::Gcn { lin, bias, .. } => lin.params() + v(bias),
            Step::Sage { lin_l, lin_r, project, lstm, .. } => lin_l.params() + o(lin_r) + o(project) + lstm.as_ref().map_or(0, |l| l.w_ih.len() + l.w_hh.len() + l.b.len()),
            Step::Gat { lin, att_src, att_dst, bias, lin_edge, att_edge, res, .. } => lin.params() + att_src.len() + att_dst.len() + v(bias) + o(lin_edge) + att_edge.len() + o(res),
            Step::Gatv2 { lin_l, lin_r, att, bias, lin_edge, res, .. } => lin_l.params() + lin_r.params() + att.len() + v(bias) + o(lin_edge) + o(res),
            Step::Gin { mlp, lin_edge, .. } => mlp.iter().map(Step::params).sum::<usize>() + o(lin_edge),
            Step::Linear(l) => l.params(),
            Step::Norm { w, b, .. } | Step::LayerNorm { w, b, .. } => w.len() + b.len(),
            _ => 0,
        }
    }
    /// Attention heads (GAT layers), else 0.
    pub fn heads(&self) -> usize {
        match self {
            Step::Gat { heads, .. } | Step::Gatv2 { heads, .. } => *heads,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Task {
    /// One class per node (Cora, Karate).
    Node,
    /// One class per graph (MUTAG): the model pools.
    Graph,
    /// Edge scores `σ(z_u · z_v)` from node embeddings (dot-product decoder).
    Link,
}

impl Task {
    pub fn name(self) -> &'static str {
        match self {
            Task::Node => "node classification",
            Task::Graph => "graph classification",
            Task::Link => "link prediction",
        }
    }
}

/// What one step produced.
#[derive(Debug, Clone)]
pub struct Layer {
    pub name: String,
    pub kind: &'static str,
    /// Rows (nodes, or graphs after pooling) × width.
    pub rows: usize,
    pub width: usize,
    pub values: Vec<f32>,
}

/// Attention of a GAT layer: per edge (the layer's edge list, self loops included) and head.
#[derive(Debug, Clone)]
pub struct Attention {
    pub layer: String,
    pub step: usize,
    pub heads: usize,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    /// `edges × heads`, each target's incoming weights sum to 1 per head.
    pub alpha: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct Trace {
    pub layers: Vec<Layer>,
    pub attention: Vec<Attention>,
}

impl Trace {
    pub fn output(&self) -> Option<&Layer> {
        self.layers.last()
    }
}

/// An ONNX export kept beside the description.
#[derive(Clone)]
pub struct OnnxNet(pub std::sync::Arc<crate::graph::Network>);

impl std::fmt::Debug for OnnxNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OnnxNet({} nodes)", self.0.nodes.len())
    }
}

impl std::ops::Deref for OnnxNet {
    type Target = crate::graph::Network;
    fn deref(&self) -> &crate::graph::Network {
        &self.0
    }
}

/// A loaded graph neural network.
#[derive(Debug, Clone)]
pub struct Gnn {
    pub steps: Vec<Step>,
    pub names: Vec<String>,
    pub task: Task,
    pub in_features: usize,
    pub edge_features: usize,
    pub classes: usize,
    /// "PyG state dict", "pickled torch_geometric model", "TorchScript", "ONNX graph".
    pub origin: String,
    pub class_name: String,
    /// Which bundled dataset fits the input width (cora, mutag, karate), from the file name/config.
    pub dataset: Option<String>,
    pub notes: Vec<String>,
    /// An ONNX export, run by the graph interpreter instead of `steps`.
    pub onnx: Option<OnnxNet>,
}

impl Gnn {
    pub fn params(&self) -> usize {
        if let Some(n) = &self.onnx {
            return n.params;
        }
        self.steps.iter().map(Step::params).sum()
    }
    pub fn convs(&self) -> usize {
        self.steps.iter().filter(|s| s.is_conv()).count()
    }
    /// A short description: "GCN 1433→16→7 (node classification)".
    pub fn summary(&self) -> String {
        let mut w = self.in_features;
        let mut dims = vec![w.to_string()];
        let mut kinds: Vec<&str> = Vec::new();
        for s in &self.steps {
            let o = s.out_width(w);
            if s.is_conv() || matches!(s, Step::Linear(_)) {
                dims.push(o.to_string());
                if s.is_conv() && !kinds.contains(&s.kind()) {
                    kinds.push(s.kind());
                }
            }
            w = o;
        }
        if self.onnx.is_some() && kinds.is_empty() {
            kinds.push("ONNX");
        }
        format!("{} {} ({})", kinds.join("+"), dims.join("→"), self.task.name())
    }

    /// Run on a graph, keeping every step's output.
    pub fn run(&self, g: &Graph) -> Result<Trace> {
        g.validate()?;
        if g.n == 0 {
            return Ok(Trace::default());
        }
        if g.f != self.in_features && self.in_features > 0 {
            bail!("the model expects {} node features, the graph has {}", self.in_features, g.f);
        }
        if let Some(net) = &self.onnx {
            return run_onnx(net, g, self.task);
        }
        let mut tr = Trace::default();
        let mut h = g.x.clone();
        let mut w = g.f;
        let mut rows = g.n;
        for (i, s) in self.steps.iter().enumerate() {
            crate::stop::check()?;
            let name = self.names.get(i).cloned().unwrap_or_else(|| format!("step{i}"));
            let (mut out, ow, orows) = apply(s, &h, w, rows, g, &mut tr, &name, i)?;
            if crate::rely::skipped(i) {
                // Passed over where the sizes allow it, silent otherwise.
                if ow == w && orows == rows {
                    out.copy_from_slice(&h);
                } else {
                    out.fill(0.0);
                }
            }
            h = out;
            w = ow;
            rows = orows;
            crate::inner::layer(i, &mut h, w);
            tr.layers.push(Layer { name, kind: s.kind(), rows, width: w, values: h.clone() });
        }
        Ok(tr)
    }

    /// Predicted class and its softmax probability, per output row.
    pub fn predict(&self, g: &Graph) -> Result<(Vec<usize>, Vec<f32>, Trace)> {
        let tr = self.run(g)?;
        let out = tr.output().ok_or_else(|| modeldive_core::Error::new("the model has no steps"))?;
        let (cls, conf) = argmax_rows(&out.values, out.width);
        Ok((cls, conf, tr))
    }

    /// Link-prediction scores `σ(z_u · z_v)` for node pairs, from the last node-level output.
    pub fn link_scores(&self, tr: &Trace, pairs: &[(usize, usize)]) -> Vec<f32> {
        let Some(z) = tr.layers.iter().rev().find(|l| l.rows > 1 || self.task != Task::Graph) else { return Vec::new() };
        pairs
            .iter()
            .map(|&(u, v)| {
                if u >= z.rows || v >= z.rows || z.width == 0 {
                    return 0.5;
                }
                let d: f32 = z.values[u * z.width..(u + 1) * z.width].iter().zip(&z.values[v * z.width..(v + 1) * z.width]).map(|(a, b)| a * b).sum();
                1.0 / (1.0 + (-d).exp())
            })
            .collect()
    }
}

pub fn argmax_rows(v: &[f32], width: usize) -> (Vec<usize>, Vec<f32>) {
    let mut cls = Vec::new();
    let mut conf = Vec::new();
    for r in v.chunks(width.max(1)) {
        let (mut best, mut bv) = (0, f32::NEG_INFINITY);
        for (j, &x) in r.iter().enumerate() {
            if x > bv {
                best = j;
                bv = x;
            }
        }
        let z: f32 = r.iter().map(|&x| (x - bv).exp()).sum();
        cls.push(best);
        conf.push(if r.len() == 1 { 1.0 / (1.0 + (-bv).exp()) } else { 1.0 / z });
    }
    (cls, conf)
}

/// Softmax of each row.
pub fn softmax_rows(v: &[f32], width: usize) -> Vec<f32> {
    let mut out = v.to_vec();
    for r in out.chunks_mut(width.max(1)) {
        let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.0;
        for x in r.iter_mut() {
            *x = (*x - m).exp();
            z += *x;
        }
        for x in r.iter_mut() {
            *x /= z;
        }
    }
    out
}

/// Edges with every self loop removed and one loop per node appended (PyG's
/// `remove_self_loops` + `add_self_loops`, which `add_remaining_self_loops` matches for weights of 1).
/// Returns (src, dst, the original edge each came from or `usize::MAX` for an added loop).
fn with_loops(g: &Graph, add: bool) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
    if !add {
        return (g.src.clone(), g.dst.clone(), (0..g.edges()).collect());
    }
    let mut s = Vec::with_capacity(g.edges() + g.n);
    let mut d = Vec::with_capacity(g.edges() + g.n);
    let mut from = Vec::with_capacity(g.edges() + g.n);
    for e in 0..g.edges() {
        if g.src[e] != g.dst[e] {
            s.push(g.src[e]);
            d.push(g.dst[e]);
            from.push(e);
        }
    }
    for i in 0..g.n as u32 {
        s.push(i);
        d.push(i);
        from.push(usize::MAX);
    }
    (s, d, from)
}

fn mlp_apply(mlp: &[Step], h: &[f32], w: usize, rows: usize, g: &Graph, tr: &mut Trace) -> Result<(Vec<f32>, usize)> {
    let mut h = h.to_vec();
    let mut w = w;
    for s in mlp {
        let (o, ow, _) = apply(s, &h, w, rows, g, tr, "", usize::MAX)?;
        h = o;
        w = ow;
    }
    Ok((h, w))
}

#[allow(clippy::too_many_arguments)]
fn apply(s: &Step, h: &[f32], w: usize, rows: usize, g: &Graph, tr: &mut Trace, name: &str, index: usize) -> Result<(Vec<f32>, usize, usize)> {
    let n = g.n;
    let need_nodes = || -> Result<()> {
        if rows != n {
            bail!("{name}: message passing after pooling");
        }
        Ok(())
    };
    Ok(match s {
        Step::Gcn { lin, bias, self_loops, normalize, improved } => {
            need_nodes()?;
            let xw = lin.apply(h, n);
            let o = lin.out;
            let (src, dst, from) = with_loops(g, *self_loops);
            // PyG quirk: `improved` (loop weight 2) only takes effect with edge weights; without
            // them `add_remaining_self_loops` returns no weights and every edge counts 1.
            let _ = improved;
            let ew = vec![1f32; src.len()];
            let _ = &from;
            let mut deg = vec![0f32; n];
            for (k, &t) in dst.iter().enumerate() {
                deg[t as usize] += ew[k];
            }
            let dis: Vec<f32> = deg.iter().map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }).collect();
            let mut out = vec![0f32; n * o];
            for k in 0..src.len() {
                let (j, i) = (src[k] as usize, dst[k] as usize);
                let c = if *normalize { dis[j] * ew[k] * dis[i] } else { ew[k] };
                let (row, msg) = (&mut out[i * o..(i + 1) * o], &xw[j * o..(j + 1) * o]);
                for (a, b) in row.iter_mut().zip(msg) {
                    *a += c * b;
                }
            }
            add_bias(&mut out, bias.as_deref(), o);
            (out, o, n)
        }
        Step::Sage { lin_l, lin_r, aggr, normalize, project, lstm } => {
            need_nodes()?;
            let xs = match project {
                Some(p) => p.apply(h, n).into_iter().map(|v| v.max(0.0)).collect(),
                None => h.to_vec(),
            };
            let agg = match aggr {
                Aggr::Lstm => {
                    let l = lstm.as_ref().ok_or_else(|| modeldive_core::Error::new(format!("{name}: LSTM aggregator without weights")))?;
                    lstm_aggr(l, &xs, w, g)
                }
                _ => aggregate(&xs, w, &g.src, &g.dst, n, *aggr),
            };
            let aw = if *aggr == Aggr::Lstm { lstm.as_ref().map_or(w, |l| l.hidden) } else { w };
            let _ = aw;
            let mut out = lin_l.apply(&agg, n);
            if let Some(r) = lin_r {
                for (a, b) in out.iter_mut().zip(r.apply(h, n)) {
                    *a += b;
                }
            }
            let o = lin_l.out;
            if *normalize {
                for r in out.chunks_mut(o.max(1)) {
                    let nrm = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                    r.iter_mut().for_each(|v| *v /= nrm);
                }
            }
            (out, o, n)
        }
        Step::Gat { lin, att_src, att_dst, heads, ch, concat, slope, self_loops, bias, lin_edge, att_edge, res } => {
            need_nodes()?;
            let (hh, c) = (*heads, *ch);
            let x = lin.apply(h, n);
            let (src, dst, from) = with_loops(g, *self_loops);
            let dot = |att: &[f32], row: &[f32]| -> Vec<f32> { (0..hh).map(|k| (0..c).map(|q| att[k * c + q] * row[k * c + q]).sum()).collect() };
            let a_s: Vec<Vec<f32>> = (0..n).map(|i| dot(att_src, &x[i * hh * c..(i + 1) * hh * c])).collect();
            let a_d: Vec<Vec<f32>> = (0..n).map(|i| dot(att_dst, &x[i * hh * c..(i + 1) * hh * c])).collect();
            let a_e: Option<Vec<Vec<f32>>> = lin_edge.as_ref().map(|le| {
                let ea = loop_edge_attr(g, &from, &dst);
                let e = le.apply(&ea, from.len());
                (0..from.len()).map(|k| dot(att_edge, &e[k * hh * c..(k + 1) * hh * c])).collect()
            });
            let mut logits = vec![0f32; src.len() * hh];
            for k in 0..src.len() {
                for q in 0..hh {
                    let mut v = a_s[src[k] as usize][q] + a_d[dst[k] as usize][q];
                    if let Some(ae) = &a_e {
                        v += ae[k][q];
                    }
                    logits[k * hh + q] = if v > 0.0 { v } else { v * slope };
                }
            }
            let alpha = edge_softmax(&logits, &dst, n, hh);
            let out = attend(&alpha, &x, &src, &dst, n, hh, c, *concat, res.as_ref().map(|r| r.apply(h, n)), bias.as_deref());
            tr.attention.push(Attention { layer: name.to_string(), step: index, heads: hh, src, dst, alpha });
            let ow = if *concat { hh * c } else { c };
            (out, ow, n)
        }
        Step::Gatv2 { lin_l, lin_r, att, heads, ch, concat, slope, self_loops, bias, lin_edge, res } => {
            need_nodes()?;
            let (hh, c) = (*heads, *ch);
            let xl = lin_l.apply(h, n);
            let xr = lin_r.apply(h, n);
            let (src, dst, from) = with_loops(g, *self_loops);
            let ee = lin_edge.as_ref().map(|le| le.apply(&loop_edge_attr(g, &from, &dst), from.len()));
            let mut logits = vec![0f32; src.len() * hh];
            let hc = hh * c;
            for k in 0..src.len() {
                let (j, i) = (src[k] as usize, dst[k] as usize);
                for q in 0..hh {
                    let mut sum = 0f32;
                    for p in 0..c {
                        let idx = q * c + p;
                        let mut v = xl[j * hc + idx] + xr[i * hc + idx];
                        if let Some(e) = &ee {
                            v += e[k * hc + idx];
                        }
                        let v = if v > 0.0 { v } else { v * slope };
                        sum += v * att[idx];
                    }
                    logits[k * hh + q] = sum;
                }
            }
            let alpha = edge_softmax(&logits, &dst, n, hh);
            let out = attend(&alpha, &xl, &src, &dst, n, hh, c, *concat, res.as_ref().map(|r| r.apply(h, n)), bias.as_deref());
            tr.attention.push(Attention { layer: name.to_string(), step: index, heads: hh, src, dst, alpha });
            (out, if *concat { hc } else { c }, n)
        }
        Step::Gin { mlp, eps, edge, lin_edge } => {
            need_nodes()?;
            let mut agg = vec![0f32; n * w];
            let e_proj = if *edge {
                if g.edge_f == 0 {
                    bail!("{name}: GINE needs edge features");
                }
                Some(match lin_edge {
                    Some(l) => l.apply(&g.edge_attr, g.edges()),
                    None => g.edge_attr.clone(),
                })
            } else {
                None
            };
            for k in 0..g.edges() {
                let (j, i) = (g.src[k] as usize, g.dst[k] as usize);
                let row = &mut agg[i * w..(i + 1) * w];
                match &e_proj {
                    Some(e) => {
                        for p in 0..w {
                            row[p] += (h[j * w + p] + e[k * w + p]).max(0.0);
                        }
                    }
                    None => {
                        for p in 0..w {
                            row[p] += h[j * w + p];
                        }
                    }
                }
            }
            for (a, b) in agg.iter_mut().zip(h) {
                *a += (1.0 + eps) * b;
            }
            let (out, ow) = mlp_apply(mlp, &agg, w, n, g, tr)?;
            (out, ow, n)
        }
        Step::Linear(l) => {
            if l.inp != w {
                bail!("{name}: a linear layer for {} features after a step of width {w}", l.inp);
            }
            (l.apply(h, rows), l.out, rows)
        }
        Step::Act(a) => (h.iter().map(|&v| a.f(v)).collect(), w, rows),
        Step::Norm { mean, var, w: gw, b, eps } => {
            let mut out = h.to_vec();
            if w > 0 {
                let lim = w.min(mean.len()).min(var.len());
                for r in out.chunks_mut(w) {
                    for p in 0..lim {
                        let gwp = gw.get(p).copied().unwrap_or(1.0);
                        let bp = b.get(p).copied().unwrap_or(0.0);
                        r[p] = (r[p] - mean[p]) / (var[p].max(0.0) + eps).sqrt() * gwp + bp;
                    }
                }
            }
            (out, w, rows)
        }
        Step::LayerNorm { w: gw, b, eps } => {
            let mut out = h.to_vec();
            if w > 0 {
                for r in out.chunks_mut(w) {
                    let m = r.iter().sum::<f32>() / w as f32;
                    let v = r.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / w as f32;
                    for p in 0..w {
                        r[p] = (r[p] - m) / (v + eps).sqrt() * gw.get(p).copied().unwrap_or(1.0) + b.get(p).copied().unwrap_or(0.0);
                    }
                }
            }
            (out, w, rows)
        }
        Step::Pool(p) => {
            need_nodes()?;
            let gc = g.graph_count();
            (pool(h, w, g, *p), w, gc)
        }
        Step::LogSoftmax => {
            let sm = softmax_rows(h, w);
            (sm.iter().map(|v| v.max(1e-38).ln()).collect(), w, rows)
        }
    })
}

fn add_bias(out: &mut [f32], bias: Option<&[f32]>, o: usize) {
    if let Some(b) = bias {
        for r in out.chunks_mut(o.max(1)) {
            for (v, bb) in r.iter_mut().zip(b) {
                *v += bb;
            }
        }
    }
}

/// Edge attributes for a layer's edge list; added self loops get the mean of the node's incoming
/// edge attributes (PyG's `fill_value="mean"`).
fn loop_edge_attr(g: &Graph, from: &[usize], dst: &[u32]) -> Vec<f32> {
    let ef = g.edge_f;
    let mut sum = vec![0f32; g.n * ef];
    let mut cnt = vec![0f32; g.n];
    for e in 0..g.edges() {
        if g.src[e] != g.dst[e] {
            let i = g.dst[e] as usize;
            cnt[i] += 1.0;
            for p in 0..ef {
                sum[i * ef + p] += g.edge_attr[e * ef + p];
            }
        }
    }
    let mut out = Vec::with_capacity(from.len() * ef);
    for (k, &e) in from.iter().enumerate() {
        if e == usize::MAX {
            let i = dst[k] as usize;
            out.extend((0..ef).map(|p| if cnt[i] > 0.0 { sum[i * ef + p] / cnt[i] } else { 0.0 }));
        } else {
            out.extend_from_slice(&g.edge_attr[e * ef..(e + 1) * ef]);
        }
    }
    out
}

/// Softmax of edge logits over each target's incoming edges, per head.
fn edge_softmax(logits: &[f32], dst: &[u32], n: usize, heads: usize) -> Vec<f32> {
    let mut mx = vec![f32::NEG_INFINITY; n * heads];
    for (k, &t) in dst.iter().enumerate() {
        for q in 0..heads {
            let m = &mut mx[t as usize * heads + q];
            *m = m.max(logits[k * heads + q]);
        }
    }
    let mut ex = vec![0f32; logits.len()];
    let mut z = vec![0f32; n * heads];
    for (k, &t) in dst.iter().enumerate() {
        for q in 0..heads {
            let v = (logits[k * heads + q] - mx[t as usize * heads + q]).exp();
            ex[k * heads + q] = v;
            z[t as usize * heads + q] += v;
        }
    }
    for (k, &t) in dst.iter().enumerate() {
        for q in 0..heads {
            ex[k * heads + q] /= z[t as usize * heads + q] + 1e-16;
        }
    }
    ex
}

#[allow(clippy::too_many_arguments)]
fn attend(alpha: &[f32], x: &[f32], src: &[u32], dst: &[u32], n: usize, hh: usize, c: usize, concat: bool, res: Option<Vec<f32>>, bias: Option<&[f32]>) -> Vec<f32> {
    let hc = hh * c;
    let mut acc = vec![0f32; n * hc];
    for k in 0..src.len() {
        let (j, i) = (src[k] as usize, dst[k] as usize);
        for q in 0..hh {
            let a = alpha[k * hh + q];
            for p in 0..c {
                acc[i * hc + q * c + p] += a * x[j * hc + q * c + p];
            }
        }
    }
    let ow = if concat { hc } else { c };
    let mut out = if concat {
        acc
    } else {
        let mut m = vec![0f32; n * c];
        for i in 0..n {
            for q in 0..hh {
                for p in 0..c {
                    m[i * c + p] += acc[i * hc + q * c + p] / hh as f32;
                }
            }
        }
        m
    };
    if let Some(r) = res {
        for (a, b) in out.iter_mut().zip(r) {
            *a += b;
        }
    }
    add_bias(&mut out, bias, ow);
    out
}

/// Mean / max / sum of incoming messages `x_src` at each target (0 for nodes without any).
pub fn aggregate(x: &[f32], w: usize, src: &[u32], dst: &[u32], n: usize, how: Aggr) -> Vec<f32> {
    if n == 0 || w == 0 {
        return Vec::new();
    }
    let mut out = vec![if how == Aggr::Max { f32::NEG_INFINITY } else { 0.0 }; n * w];
    let mut cnt = vec![0u32; n];
    for (&j, &i) in src.iter().zip(dst) {
        let (j, i) = (j as usize, i as usize);
        if j >= n || i >= n || (j + 1) * w > x.len() {
            continue;
        }
        cnt[i] += 1;
        let row = &mut out[i * w..(i + 1) * w];
        for p in 0..w {
            let v = x[j * w + p];
            match how {
                Aggr::Max => row[p] = row[p].max(v),
                _ => row[p] += v,
            }
        }
    }
    for i in 0..n {
        let row = &mut out[i * w..(i + 1) * w];
        match how {
            Aggr::Mean if cnt[i] > 0 => row.iter_mut().for_each(|v| *v /= cnt[i] as f32),
            Aggr::Max if cnt[i] == 0 => row.iter_mut().for_each(|v| *v = 0.0),
            _ => {}
        }
    }
    out
}

/// GraphSAGE's LSTM aggregator: each node's incoming messages (in edge order, the edges sorted by
/// target) padded with zero rows to the largest in-degree, run through the LSTM; the last output.
fn lstm_aggr(l: &Lstm, x: &[f32], w: usize, g: &Graph) -> Vec<f32> {
    let n = g.n;
    let mut order: Vec<usize> = (0..g.edges()).collect();
    order.sort_by_key(|&e| g.dst[e]);
    let mut lists: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &e in &order {
        lists[g.dst[e] as usize].push(g.src[e] as usize);
    }
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0);
    let hd = l.hidden;
    let mut out = vec![0f32; n * hd];
    let zero = vec![0f32; w];
    for i in 0..n {
        let mut h = vec![0f32; hd];
        let mut c = vec![0f32; hd];
        for t in 0..longest {
            let inp = lists[i].get(t).map_or(&zero[..], |&j| &x[j * w..(j + 1) * w]);
            let mut gates = l.b.clone();
            for r in 0..4 * hd {
                let wi = &l.w_ih[r * l.inp..(r + 1) * l.inp];
                let wh = &l.w_hh[r * hd..(r + 1) * hd];
                gates[r] += wi.iter().zip(inp).map(|(a, b)| a * b).sum::<f32>() + wh.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
            }
            let sg = |v: f32| 1.0 / (1.0 + (-v).exp());
            for k in 0..hd {
                let (ig, fg, gg, og) = (sg(gates[k]), sg(gates[hd + k]), gates[2 * hd + k].tanh(), sg(gates[3 * hd + k]));
                c[k] = fg * c[k] + ig * gg;
                h[k] = og * c[k].tanh();
            }
        }
        out[i * hd..(i + 1) * hd].copy_from_slice(&h);
    }
    out
}

/// Global pooling of node rows into one row per graph.
pub fn pool(h: &[f32], w: usize, g: &Graph, how: Pool) -> Vec<f32> {
    let gc = g.graph_count();
    let mut out = vec![if how == Pool::Max { f32::NEG_INFINITY } else { 0.0 }; gc * w];
    let mut cnt = vec![0u32; gc];
    for i in 0..g.n {
        let b = g.batch_of(i).min(gc - 1);
        cnt[b] += 1;
        for p in 0..w {
            let v = h[i * w + p];
            let o = &mut out[b * w + p];
            if how == Pool::Max {
                *o = o.max(v);
            } else {
                *o += v;
            }
        }
    }
    for b in 0..gc {
        for p in 0..w {
            let o = &mut out[b * w + p];
            match how {
                Pool::Mean if cnt[b] > 0 => *o /= cnt[b] as f32,
                Pool::Max if cnt[b] == 0 => *o = 0.0,
                _ => {}
            }
        }
    }
    out
}

/// An ONNX export: inputs named `x`, `edge_index` (and `batch` / `edge_attr` when present).
fn run_onnx(net: &crate::graph::Network, g: &Graph, task: Task) -> Result<Trace> {
    use crate::graph::Tensor;
    let mut feeds = Vec::new();
    for p in &net.inputs {
        let lname = p.name.to_ascii_lowercase();
        let t = if lname.contains("edge_index") || lname == "edges" {
            let mut d: Vec<f32> = g.src.iter().map(|&v| v as f32).collect();
            d.extend(g.dst.iter().map(|&v| v as f32));
            Tensor::new(vec![2, g.edges()], d)
        } else if lname.contains("edge_attr") {
            Tensor::new(vec![g.edges(), g.edge_f], g.edge_attr.clone())
        } else if lname.contains("batch") {
            Tensor::new(vec![g.n], (0..g.n).map(|i| g.batch_of(i) as f32).collect())
        } else {
            Tensor::new(vec![g.n, g.f], g.x.clone())
        };
        feeds.push((p.name.clone(), t));
    }
    let mut layers = Vec::new();
    let outs = net.run(feeds, &mut |st| {
        if matches!(st.node.op.as_str(), "MatMul" | "Gemm" | "ScatterElements" | "ScatterND") && st.output.shape.len() == 2 && (st.output.shape[0] == g.n || st.output.shape[0] == g.graph_count()) {
            layers.push(Layer { name: st.node.name.clone(), kind: "ONNX", rows: st.output.shape[0], width: st.output.shape[1], values: st.output.data.clone() });
        }
        crate::inspect::Flow::Continue
    })?;
    let first = net.outputs.first().ok_or_else(|| modeldive_core::Error::new("the ONNX graph has no outputs"))?;
    let y = outs.get(&first.name).ok_or_else(|| modeldive_core::Error::new("the ONNX graph produced no output"))?;
    let rows = if task == Task::Graph { g.graph_count() } else { g.n };
    let width = if y.shape.len() >= 2 { *y.shape.last().unwrap() } else { y.data.len() / rows.max(1) };
    layers.retain(|l| l.rows == g.n);
    layers.push(Layer { name: first.name.clone(), kind: "output", rows: y.data.len() / width.max(1), width, values: y.data.clone() });
    Ok(Trace { layers, attention: Vec::new() })
}

/// How similar node rows are: the mean pairwise cosine similarity over a fixed sample of pairs
/// (over-smoothing: deep GNNs drive this towards 1), and the mean distance to the mean row.
pub fn smoothness(values: &[f32], width: usize, rows: usize) -> (f32, f32) {
    if rows < 2 || width == 0 || values.len() < rows.saturating_mul(width) {
        return (1.0, 0.0);
    }
    let row = |i: usize| &values[i * width..(i + 1) * width];
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let max_pairs = (rows as u64).saturating_mul((rows - 1) as u64) / 2;
    let pairs = 4000u64.min(max_pairs) as usize;
    let mut sum = 0f64;
    let mut cnt = 0u64;
    for _ in 0..pairs {
        let a = (next() % rows as u64) as usize;
        let mut b = (next() % rows as u64) as usize;
        if a == b {
            b = (b + 1) % rows;
        }
        let (ra, rb) = (row(a), row(b));
        let mut d = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        for (&x, &y) in ra.iter().zip(rb) {
            let (xf, yf) = (x as f64, y as f64);
            d += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let (na, nb) = (na.sqrt(), nb.sqrt());
        if na > 1e-12 && nb > 1e-12 {
            sum += d / (na * nb);
            cnt += 1;
        } else {
            sum += 1.0;
            cnt += 1;
        }
    }
    let mut mean = vec![0f64; width];
    for i in 0..rows {
        for (m, &v) in mean.iter_mut().zip(row(i)) {
            *m += v as f64 / rows as f64;
        }
    }
    let spread = (0..rows)
        .map(|i| row(i).iter().zip(&mean).map(|(&a, &b)| (a as f64 - b).powi(2)).sum::<f64>().sqrt())
        .sum::<f64>()
        / rows as f64;
    ((sum / cnt.max(1) as f64) as f32, spread as f32)
}
