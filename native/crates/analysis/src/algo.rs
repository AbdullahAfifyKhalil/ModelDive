//! Algorithms (ROADMAP 6u): a registry of algorithms as declarative entries, our own
//! implementations, and the trace protocol every run emits.
//!
//! An entry ([`Entry`]) says what the algorithm is (id, names, family, problem, three levels of
//! description, complexity, parameters, input shape, data-structure kind, references, related
//! entries) and how it runs ([`Imp`]): a native Rust function, a program in the small step
//! language of [`dsl`] (so new algorithms can be added as data, without recompiling), or nothing
//! yet ([`Imp::Stub`], shown as "not implemented", never faked).
//!
//! A run gets an [`Input`] and a [`Tracer`]. The tracer counts comparisons, swaps, reads,
//! writes and other operations and keeps [`Step`]s: snapshots of the algorithm's data structure
//! ([`Frame`]: array, graph, grid, text, matrix, points, tree, bits, key/value table, series)
//! with highlights and a note. Views animate the steps, scrub and replay them, plot the counters
//! against the theoretical curve ([`curve`]), and race algorithms of the same problem.

use modeldive_core::{obj, Json};

#[path = "algo_dsl.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod dsl;
#[path = "algo_sort.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod sort;
#[path = "algo_graph.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod graph;
#[path = "algo_str.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod strings;
#[path = "algo_num.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod num;
#[path = "algo_crypto.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod crypto;
#[path = "algo_ds.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod ds;
#[path = "algo_geo.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod geo;
#[path = "algo_dp.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod dp;
#[path = "algo_ml.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod ml;
#[path = "algo_catalog.rs"]
pub mod catalog;
#[path = "algo_r2a.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil, clippy::needless_range_loop)]
pub mod r2a;
#[path = "algo_r2b.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
pub mod r2b;
#[path = "algo_r2c.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2c;
#[path = "algo_r2d.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2d;
#[path = "algo_r2e.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2e;
#[path = "algo_r2f.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2f;
#[path = "algo_r2g.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2g;
#[path = "algo_r2h.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2h;
#[path = "algo_r2i.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2i;
#[path = "algo_r2j.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2j;
#[path = "algo_r2k.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2k;
#[path = "algo_r2l.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2l;
#[path = "algo_r2m.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2m;
#[path = "algo_r2n.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2n;
#[path = "algo_r2o.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2o;
#[path = "algo_r2p.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::ptr_arg)]
pub mod r2p;
#[path = "algo_misc.rs"]
#[allow(clippy::manual_is_multiple_of, clippy::manual_isolate_lowest_one, clippy::manual_div_ceil)]
pub mod misc;

pub type Res = Result<Json, String>;
pub type NativeFn = fn(&Input, &mut Tracer) -> Res;

/// The data structure an algorithm works on: picks the 2-D view and the 3-D room.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    Array,
    Graph,
    Grid,
    Text,
    Matrix,
    Points,
    Tree,
    Bits,
    Table,
    Series,
}

impl Kind {
    pub const ALL: [Kind; 10] = [Kind::Array, Kind::Graph, Kind::Grid, Kind::Text, Kind::Matrix, Kind::Points, Kind::Tree, Kind::Bits, Kind::Table, Kind::Series];
    pub fn name(self) -> &'static str {
        match self {
            Kind::Array => "array",
            Kind::Graph => "graph",
            Kind::Grid => "grid",
            Kind::Text => "string",
            Kind::Matrix => "matrix",
            Kind::Points => "plane",
            Kind::Tree => "tree",
            Kind::Bits => "bits",
            Kind::Table => "table",
            Kind::Series => "series",
        }
    }
    pub fn parse(s: &str) -> Option<Kind> {
        Kind::ALL.iter().copied().find(|k| k.name() == s || (s == "text" && *k == Kind::Text) || (s == "points" && *k == Kind::Points))
    }
}

/// What an algorithm takes as input (the input form in the view and the generators).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// A list of numbers (`nums`), maybe a `target` / `k`.
    Nums,
    /// A text (`text`) and maybe a pattern (`pat`) or words (`words`).
    Text,
    /// A weighted graph (`graph`), source node `k`.
    Graph,
    /// Points in the plane (`pts`), maybe `labels`.
    Points,
    /// A square matrix (`mat`) and a right-hand side (`rhs`).
    Matrix,
    /// Only parameters (simulations, number theory on `target`/`k`, numerical methods).
    Params,
}

impl Shape {
    pub fn name(self) -> &'static str {
        match self {
            Shape::Nums => "numbers",
            Shape::Text => "text",
            Shape::Graph => "graph",
            Shape::Points => "points",
            Shape::Matrix => "matrix",
            Shape::Params => "parameters",
        }
    }
    pub fn parse(s: &str) -> Option<Shape> {
        [Shape::Nums, Shape::Text, Shape::Graph, Shape::Points, Shape::Matrix, Shape::Params].into_iter().find(|k| k.name() == s || (s == "array" && *k == Shape::Nums))
    }
}

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Graph {
    pub n: usize,
    pub edges: Vec<(usize, usize, f64)>,
    pub directed: bool,
}

impl Graph {
    /// Adjacency lists: (to, weight, edge index). Undirected edges appear both ways.
    pub fn adj(&self) -> Vec<Vec<(usize, f64, usize)>> {
        let mut a = vec![Vec::new(); self.n];
        for (i, &(u, v, w)) in self.edges.iter().enumerate() {
            if u < self.n && v < self.n {
                a[u].push((v, w, i));
                if !self.directed {
                    a[v].push((u, w, i));
                }
            }
        }
        a
    }
    pub fn to_json(&self) -> Json {
        obj! { "n" => self.n, "directed" => self.directed, "edges" => Json::Array(self.edges.iter().map(|&(u, v, w)| Json::Array(vec![u.into(), v.into(), w.into()])).collect()) }
    }
}

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub v: Vec<f64>,
}

impl Mat {
    pub fn new(r: usize, c: usize) -> Mat {
        Mat { r, c, v: vec![0.0; r * c] }
    }
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.c + j]
    }
    pub fn set(&mut self, i: usize, j: usize, x: f64) {
        self.v[i * self.c + j] = x;
    }
    pub fn rows(&self) -> Vec<Vec<f64>> {
        self.v.chunks(self.c.max(1)).map(|r| r.to_vec()).collect()
    }
}

/// Everything an algorithm may read; each uses the fields of its [`Shape`].
#[derive(Clone, Default, Debug)]
pub struct Input {
    pub nums: Vec<f64>,
    pub text: String,
    pub pat: String,
    pub words: Vec<String>,
    pub graph: Graph,
    pub pts: Vec<[f64; 2]>,
    pub labels: Vec<f64>,
    pub mat: Mat,
    pub rhs: Vec<f64>,
    pub target: f64,
    pub k: usize,
    pub seed: u64,
    pub params: Vec<(String, f64)>,
}

impl Input {
    pub fn nums(v: &[f64]) -> Input {
        Input { nums: v.to_vec(), ..Default::default() }
    }
    pub fn text(t: &str, p: &str) -> Input {
        Input { text: t.into(), pat: p.into(), ..Default::default() }
    }
    pub fn graph(n: usize, e: &[(usize, usize, f64)], directed: bool) -> Input {
        Input { graph: Graph { n, edges: e.to_vec(), directed }, ..Default::default() }
    }
    pub fn pts(p: &[[f64; 2]]) -> Input {
        Input { pts: p.to_vec(), ..Default::default() }
    }
    pub fn with(mut self, k: &str, v: f64) -> Input {
        self.params.retain(|p| p.0 != k);
        self.params.push((k.into(), v));
        self
    }
    /// A parameter, or `d` when not given.
    pub fn p(&self, k: &str, d: f64) -> f64 {
        self.params.iter().find(|p| p.0 == k).map(|p| p.1).unwrap_or(d)
    }
    pub fn to_json(&self) -> Json {
        obj! {
            "nums" => Json::Array(self.nums.iter().map(|&x| x.into()).collect()),
            "text" => self.text.as_str(), "pattern" => self.pat.as_str(),
            "words" => Json::Array(self.words.iter().map(|w| w.as_str().into()).collect()),
            "graph" => self.graph.to_json(),
            "points" => Json::Array(self.pts.iter().map(|p| Json::Array(vec![p[0].into(), p[1].into()])).collect()),
            "labels" => Json::Array(self.labels.iter().map(|&x| x.into()).collect()),
            "matrix" => Json::Array(self.mat.rows().into_iter().map(|r| Json::Array(r.into_iter().map(Json::from).collect())).collect()),
            "rhs" => Json::Array(self.rhs.iter().map(|&x| x.into()).collect()),
            "target" => self.target, "k" => self.k, "seed" => self.seed,
            "params" => Json::Object(self.params.iter().map(|(k, v)| (k.clone(), Json::from(*v))).collect()),
        }
    }
    /// Read an input back from JSON (the shape of [`Input::to_json`]; every field optional).
    pub fn from_json(j: &Json) -> Input {
        let f = |v: &Json| v.as_f64().unwrap_or(0.0);
        let list = |k: &str| j.get(k).and_then(Json::as_array).map(|a| a.iter().map(f).collect::<Vec<f64>>()).unwrap_or_default();
        let mut i = Input { nums: list("nums"), labels: list("labels"), rhs: list("rhs"), ..Default::default() };
        i.text = j.get("text").and_then(Json::as_str).unwrap_or("").into();
        i.pat = j.get("pattern").and_then(Json::as_str).unwrap_or("").into();
        i.words = j.get("words").and_then(Json::as_array).map(|a| a.iter().filter_map(|w| w.as_str().map(String::from)).collect()).unwrap_or_default();
        if let Some(g) = j.get("graph") {
            i.graph.n = g.get("n").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
            i.graph.directed = g.get("directed").and_then(Json::as_bool).unwrap_or(false);
            i.graph.edges = g.get("edges").and_then(Json::as_array).map(|a| a.iter().filter_map(|e| e.as_array()).filter(|e| e.len() >= 2).map(|e| (f(&e[0]) as usize, f(&e[1]) as usize, e.get(2).map(f).unwrap_or(1.0))).collect()).unwrap_or_default();
            if i.graph.n == 0 {
                i.graph.n = i.graph.edges.iter().map(|e| e.0.max(e.1) + 1).max().unwrap_or(0);
            }
        }
        i.pts = j.get("points").and_then(Json::as_array).map(|a| a.iter().filter_map(|p| p.as_array()).filter(|p| p.len() >= 2).map(|p| [f(&p[0]), f(&p[1])]).collect()).unwrap_or_default();
        if let Some(rows) = j.get("matrix").and_then(Json::as_array) {
            let rows: Vec<Vec<f64>> = rows.iter().map(|r| r.as_array().map(|r| r.iter().map(f).collect()).unwrap_or_default()).collect();
            let c = rows.iter().map(Vec::len).max().unwrap_or(0);
            i.mat = Mat { r: rows.len(), c, v: rows.iter().flat_map(|r| (0..c).map(|k| r.get(k).copied().unwrap_or(0.0))).collect() };
        }
        i.target = j.get("target").map(f).unwrap_or(0.0);
        i.k = j.get("k").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        i.seed = j.get("seed").and_then(Json::as_i64).unwrap_or(0).max(0) as u64;
        if let Some(p) = j.get("params").and_then(Json::as_object) {
            i.params = p.iter().map(|(k, v)| (k.clone(), f(v))).collect();
        }
        i
    }
}

/// A snapshot of the data structure at one step.
#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    /// Values with highlighted (compared) and selected (written / settled) indices and a range.
    Array { v: Vec<f64>, hi: Vec<usize>, sel: Vec<usize>, range: Option<(usize, usize)> },
    /// Node values (distance, colour, label), highlighted nodes and edges (by index).
    Graph { node: Vec<f64>, hi: Vec<usize>, edges: Vec<usize>, done: Vec<usize> },
    Grid { w: usize, h: usize, v: Vec<f64>, hi: Vec<usize> },
    /// A text, the pattern aligned at `at`, highlighted text positions and a side table.
    Text { text: String, pat: String, at: usize, hi: Vec<usize>, table: Vec<i64> },
    Matrix { m: Mat, hi: Vec<(usize, usize)> },
    /// Points with a polyline/polygon (`path`, indices), segments, highlighted points, labels.
    Points { pts: Vec<[f64; 2]>, path: Vec<usize>, segs: Vec<(usize, usize)>, hi: Vec<usize>, label: Vec<f64> },
    /// Nodes: (label, parent). Highlighted nodes.
    Tree { nodes: Vec<(String, Option<usize>)>, hi: Vec<usize> },
    Bits { bytes: Vec<u8>, hi: Vec<usize> },
    Table { rows: Vec<(String, String)>, hi: Vec<usize> },
    /// A curve (x, y) and the iterates / marked points.
    Series { xy: Vec<[f64; 2]>, marks: Vec<[f64; 2]> },
}

impl Frame {
    pub fn kind(&self) -> Kind {
        match self {
            Frame::Array { .. } => Kind::Array,
            Frame::Graph { .. } => Kind::Graph,
            Frame::Grid { .. } => Kind::Grid,
            Frame::Text { .. } => Kind::Text,
            Frame::Matrix { .. } => Kind::Matrix,
            Frame::Points { .. } => Kind::Points,
            Frame::Tree { .. } => Kind::Tree,
            Frame::Bits { .. } => Kind::Bits,
            Frame::Table { .. } => Kind::Table,
            Frame::Series { .. } => Kind::Series,
        }
    }
    pub fn arr(v: &[f64], hi: &[usize], sel: &[usize]) -> Frame {
        Frame::Array { v: v.to_vec(), hi: hi.to_vec(), sel: sel.to_vec(), range: None }
    }
    pub fn to_json(&self) -> Json {
        let us = |v: &[usize]| Json::Array(v.iter().map(|&x| x.into()).collect());
        let fs = |v: &[f64]| Json::Array(v.iter().map(|&x| x.into()).collect());
        let mut o = match self {
            Frame::Array { v, hi, sel, range } => obj! { "v" => fs(v), "hi" => us(hi), "sel" => us(sel), "range" => range.map(|r| Json::Array(vec![r.0.into(), r.1.into()])).unwrap_or(Json::Null) },
            Frame::Graph { node, hi, edges, done } => obj! { "node" => fs(node), "hi" => us(hi), "edges" => us(edges), "done" => us(done) },
            Frame::Grid { w, h, v, hi } => obj! { "w" => *w, "h" => *h, "v" => fs(v), "hi" => us(hi) },
            Frame::Text { text, pat, at, hi, table } => obj! { "text" => text.as_str(), "pattern" => pat.as_str(), "at" => *at, "hi" => us(hi), "table" => Json::Array(table.iter().map(|&x| x.into()).collect()) },
            Frame::Matrix { m, hi } => obj! { "rows" => Json::Array(m.rows().into_iter().map(|r| fs(&r)).collect()), "hi" => Json::Array(hi.iter().map(|h| Json::Array(vec![h.0.into(), h.1.into()])).collect()) },
            Frame::Points { pts, path, segs, hi, label } => obj! { "points" => Json::Array(pts.iter().map(|p| fs(p)).collect()), "path" => us(path), "segs" => Json::Array(segs.iter().map(|s| Json::Array(vec![s.0.into(), s.1.into()])).collect()), "hi" => us(hi), "label" => fs(label) },
            Frame::Tree { nodes, hi } => obj! { "nodes" => Json::Array(nodes.iter().map(|(l, p)| obj! { "label" => l.as_str(), "parent" => p.map(Json::from).unwrap_or(Json::Null) }).collect()), "hi" => us(hi) },
            Frame::Bits { bytes, hi } => obj! { "hex" => bytes.iter().map(|b| format!("{b:02x}")).collect::<String>(), "hi" => us(hi) },
            Frame::Table { rows, hi } => obj! { "rows" => Json::Array(rows.iter().map(|(k, v)| Json::Array(vec![k.as_str().into(), v.as_str().into()])).collect()), "hi" => us(hi) },
            Frame::Series { xy, marks } => obj! { "xy" => Json::Array(xy.iter().map(|p| fs(p)).collect()), "marks" => Json::Array(marks.iter().map(|p| fs(p)).collect()) },
        };
        o.insert("kind", self.kind().name());
        o
    }
}

/// Operation counters (live complexity).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Counters {
    pub cmp: u64,
    pub swap: u64,
    pub read: u64,
    pub write: u64,
    pub ops: u64,
}

impl Counters {
    /// The cost a curve is fitted to: every counted operation.
    pub fn total(&self) -> u64 {
        self.cmp + self.swap + self.read + self.write + self.ops
    }
    pub fn to_json(&self) -> Json {
        obj! { "comparisons" => self.cmp, "swaps" => self.swap, "reads" => self.read, "writes" => self.write, "ops" => self.ops, "total" => self.total() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub note: String,
    pub frame: Frame,
    pub at: Counters,
}

/// Internal unwind token used to abort runaway native implementations immediately when the op
/// budget is exceeded, without triggering the global panic hook.
struct BudgetExceeded;

/// Counts operations and keeps up to `limit` steps (later ones are counted, not kept).
pub struct Tracer {
    pub c: Counters,
    pub steps: Vec<Step>,
    pub limit: usize,
    pub dropped: usize,
    /// Operations allowed before the run stops with an error (guards user programs and huge inputs).
    pub budget: u64,
    abort_on_budget: bool,
}

impl Default for Tracer {
    fn default() -> Self {
        Tracer::new(4000)
    }
}

impl Tracer {
    pub fn new(limit: usize) -> Tracer {
        Tracer { c: Counters::default(), steps: Vec::new(), limit, dropped: 0, budget: 200_000_000, abort_on_budget: false }
    }
    /// A tracer that keeps no steps (scaling runs, races on big inputs).
    pub fn quiet() -> Tracer {
        Tracer::new(0)
    }
    /// Configure whether crossing `budget` unwinds immediately during `op`/`cmp`/`swap`/`read`/`write`.
    pub fn with_budget_abort(mut self, abort: bool) -> Tracer {
        self.abort_on_budget = abort;
        self
    }
    #[inline]
    fn check_budget(&self) {
        if self.abort_on_budget && self.c.total() > self.budget {
            std::panic::resume_unwind(Box::new(BudgetExceeded));
        }
    }
    pub fn cmp(&mut self) {
        self.c.cmp = self.c.cmp.saturating_add(1);
        self.check_budget();
    }
    pub fn swap(&mut self) {
        self.c.swap = self.c.swap.saturating_add(1);
        self.check_budget();
    }
    pub fn read(&mut self) {
        self.c.read = self.c.read.saturating_add(1);
        self.check_budget();
    }
    pub fn write(&mut self) {
        self.c.write = self.c.write.saturating_add(1);
        self.check_budget();
    }
    pub fn op(&mut self, n: u64) {
        self.c.ops = self.c.ops.saturating_add(n);
        self.check_budget();
    }
    /// Is a step wanted now? (Lets callers skip building a frame.)
    pub fn want(&mut self) -> bool {
        if self.steps.len() < self.limit {
            true
        } else {
            self.dropped += 1;
            false
        }
    }
    pub fn step(&mut self, note: impl Into<String>, frame: Frame) {
        if self.want() {
            self.steps.push(Step { note: note.into(), frame, at: self.c });
        }
    }
    /// A step whose frame is only built when it is kept.
    pub fn lazy(&mut self, note: impl FnOnce() -> String, frame: impl FnOnce() -> Frame) {
        if self.want() {
            self.steps.push(Step { note: note(), frame: frame(), at: self.c });
        }
    }
    pub fn over(&self) -> bool {
        self.c.total() > self.budget
    }
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub about: String,
}

#[derive(Clone)]
pub enum Imp {
    Native(NativeFn),
    /// A step-language program (see [`dsl`]).
    Dsl(String),
    /// Listed but not implemented yet.
    Stub,
}

#[derive(Clone)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub aliases: Vec<String>,
    pub family: String,
    pub problem: String,
    /// Plain words, how it works, and the expert note (complexity, proof idea, caveats).
    pub about: [String; 3],
    pub time: String,
    pub worst: String,
    pub space: String,
    pub params: Vec<Param>,
    pub shape: Shape,
    pub kind: Kind,
    pub refs: Vec<String>,
    pub related: Vec<String>,
    /// The key equation (TeX for the Math view), empty when none.
    pub eq: String,
    pub imp: Imp,
    /// "built-in", or the file a user entry came from.
    pub source: String,
    /// An example input (JSON of [`Input`]) and the output it must give, for user entries' checks.
    pub example: Option<(Json, Json)>,
}

impl Entry {
    pub fn implemented(&self) -> bool {
        !matches!(self.imp, Imp::Stub)
    }
    pub fn how(&self) -> &'static str {
        match self.imp {
            Imp::Native(_) => "native",
            Imp::Dsl(_) => "step language",
            Imp::Stub => "not implemented",
        }
    }
    pub fn param(mut self, name: &str, default: f64, min: f64, max: f64, about: &str) -> Entry {
        self.params.push(Param { name: name.into(), default, min, max, about: about.into() });
        self
    }
    pub fn alias(mut self, a: &str) -> Entry {
        self.aliases.extend(a.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
        self
    }
    pub fn refs(mut self, r: &str) -> Entry {
        self.refs.extend(r.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
        self
    }
    pub fn related(mut self, r: &str) -> Entry {
        self.related.extend(r.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
        self
    }
    pub fn eq(mut self, tex: &str) -> Entry {
        self.eq = tex.into();
        self
    }
    pub fn worst(mut self, w: &str) -> Entry {
        self.worst = w.into();
        self
    }
    /// "plain | how | expert" (the expert note is completed from the metadata when left out).
    pub fn about(mut self, s: &str) -> Entry {
        let mut p = s.split(" | ");
        let a = p.next().unwrap_or("").trim().to_string();
        let b = p.next().unwrap_or("").trim().to_string();
        let c = p.next().unwrap_or("").trim().to_string();
        self.about = [a, b, c];
        self
    }
    pub fn expert(&self) -> String {
        let mut s = format!("Time {} (worst {}), extra space {}.", self.time, if self.worst.is_empty() { &self.time } else { &self.worst }, self.space);
        if !self.about[2].is_empty() {
            s = format!("{} {s}", self.about[2]);
        }
        if let Some(r) = self.refs.first() {
            s.push_str(&format!(" Reference: {r}."));
        }
        s
    }
    pub fn to_json(&self) -> Json {
        let ss = |v: &[String]| Json::Array(v.iter().map(|x| x.as_str().into()).collect());
        obj! {
            "id" => self.id.as_str(), "name" => self.name.as_str(), "aliases" => ss(&self.aliases),
            "family" => self.family.as_str(), "problem" => self.problem.as_str(),
            "about" => Json::Array(vec![self.about[0].as_str().into(), self.about[1].as_str().into(), self.expert().into()]),
            "time" => self.time.as_str(), "worst" => if self.worst.is_empty() { self.time.as_str() } else { self.worst.as_str() }, "space" => self.space.as_str(),
            "params" => Json::Array(self.params.iter().map(|p| obj! { "name" => p.name.as_str(), "default" => p.default, "min" => p.min, "max" => p.max, "about" => p.about.as_str() }).collect()),
            "input" => self.shape.name(), "kind" => self.kind.name(),
            "refs" => ss(&self.refs), "related" => ss(&self.related), "equation" => self.eq.as_str(),
            "implementation" => self.how(), "source" => self.source.as_str(),
        }
    }
    /// True when the declared time complexity evaluates to a constant independent of `n`.
    pub fn is_constant_complexity(&self) -> bool {
        match (curve(&self.time, 8.0), curve(&self.time, 64.0)) {
            (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * (1.0 + a.abs() + b.abs()),
            _ => false,
        }
    }
    /// Empirically probes whether this entry emits multi-frame animation and whether its counted
    /// operations actually scale with input size `n`.
    pub fn probe_behavior(&self) -> BehaviorProbe {
        probe_behavior(self)
    }
}

/// Measured runtime behavior of an algorithm entry on small vs larger generated inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BehaviorProbe {
    /// Total trace frames emitted on the larger probe input (kept + dropped).
    pub frames: usize,
    /// True when the entry emits more than one trace frame (multi-step animation, not a single static frame).
    pub is_animated: bool,
    /// True when operation counts change with input size `n` (or when the algorithm is genuinely O(1)).
    pub scales_with_n: bool,
    pub ops_small: u64,
    pub ops_large: u64,
}

/// Empirically inspect an entry's animation frame count and input-size scaling behavior.
pub fn probe_behavior(x: &Entry) -> BehaviorProbe {
    if !x.implemented() {
        return BehaviorProbe { frames: 0, is_animated: false, scales_with_n: false, ops_small: 0, ops_large: 0 };
    }
    let (n_small, n_large) = match x.id.as_str() {
        "slowsort" => (5, 10),
        "bogosort" => (3, 5),
        _ => match x.shape {
            Shape::Nums => (6, 18),
            Shape::Text => (12, 36),
            Shape::Graph => (5, 11),
            Shape::Points => (8, 24),
            Shape::Matrix => (3, 6),
            Shape::Params => (8, 24),
        },
    };
    let r_small = run(x, &generate(x, "random", n_small, 7), 64);
    let r_large = run(x, &generate(x, "random", n_large, 7), 64);
    let frames = r_large.steps.len() + r_large.dropped;
    let ops_small = r_small.counters.total();
    let ops_large = r_large.counters.total();
    let scales_with_n = ops_large != ops_small || x.is_constant_complexity();
    BehaviorProbe { frames, is_animated: frames > 1, scales_with_n, ops_small, ops_large }
}

/// A new built-in entry.
pub fn e(id: &str, name: &str, family: &str, problem: &str, kind: Kind, shape: Shape, time: &str, space: &str, f: NativeFn) -> Entry {
    Entry {
        id: id.into(),
        name: name.into(),
        aliases: Vec::new(),
        family: family.into(),
        problem: problem.into(),
        about: Default::default(),
        time: time.into(),
        worst: String::new(),
        space: space.into(),
        params: Vec::new(),
        shape,
        kind,
        refs: Vec::new(),
        related: Vec::new(),
        eq: String::new(),
        imp: Imp::Native(f),
        source: "built-in".into(),
        example: None,
    }
}

/// A listed algorithm without an implementation yet.
pub fn stub(id: &str, name: &str, family: &str, problem: &str, kind: Kind, about: &str) -> Entry {
    let mut x = e(id, name, family, problem, kind, Shape::Params, "?", "?", |_, _| Err("not implemented".into())).about(about);
    x.imp = Imp::Stub;
    x
}

/// The families, in browsing order.
pub const FAMILIES: [&str; 44] = [
    "sorting", "searching", "selection", "graphs", "strings", "dynamic programming", "greedy", "divide and conquer", "geometry", "number theory", "cryptography", "compression", "coding theory", "numerical", "signal processing", "optimisation", "probability and statistics", "machine learning", "data structures", "automata and parsing", "scheduling", "distributed", "simulation", "bioinformatics",
    "game search", "satisfiability", "constraint solving", "planning", "quantum", "streaming and sketching", "online algorithms", "approximation", "computer graphics", "image processing", "computational linguistics", "databases", "operating systems", "networking", "concurrency", "computational finance", "robotics", "control",
    "user", "other",
];

/// The registry: built-ins, the step-language samples and the user's `<dir>/*.json` entries
/// (a later id replaces an earlier one; a broken file is listed in `errors`).
pub struct Registry {
    pub entries: Vec<Entry>,
    pub errors: Vec<(String, String)>,
}

pub fn builtin() -> Vec<Entry> {
    let mut v = Vec::new();
    v.extend(sort::entries());
    v.extend(graph::entries());
    v.extend(strings::entries());
    v.extend(num::entries());
    v.extend(crypto::entries());
    v.extend(ds::entries());
    v.extend(geo::entries());
    v.extend(dp::entries());
    v.extend(ml::entries());
    v.extend(misc::entries());
    v.extend(crate::bio::entries());
    v.extend(round2());
    v.extend(dsl::samples());
    // Round-one stubs that the bioinformatics module implements under its own ids.
    for (stub_id, real) in [("zuker", "bio.zuker_turner"), ("blast", "bio.blast"), ("bwa-mem", "bio.seed_extend")] {
        if let Some(x) = v.iter_mut().find(|x| x.id == real) {
            x.aliases.push(stub_id.into());
        }
    }
    let have: std::collections::HashSet<String> = v.iter().flat_map(|x| std::iter::once(x.id.clone()).chain(x.aliases.iter().cloned())).collect();
    v.extend(stubs().into_iter().filter(|x| !have.contains(&x.id)));
    v
}

/// One walk-inside room of the 3-D world: every algorithm whose data structure is `kind` shares
/// it (array bars, graph nodes, grid walls, string blocks, matrix, plane of points, tree, bits
/// panel, key/value table, curve). The connected-world agent places a door per room.
#[derive(Clone, Debug)]
pub struct Room {
    pub id: &'static str,
    pub title: &'static str,
    pub kind: Kind,
    pub algorithms: usize,
    pub implemented: usize,
    /// A few implemented algorithms to start the room with.
    pub featured: Vec<String>,
}

/// The rooms, in a stable order, with counts from the given entries.
pub fn rooms(entries: &[Entry]) -> Vec<Room> {
    let list: [(&'static str, &'static str, Kind); 10] = [
        ("algo-room-array", "Array hall", Kind::Array),
        ("algo-room-graph", "Graph garden", Kind::Graph),
        ("algo-room-grid", "Grid maze", Kind::Grid),
        ("algo-room-text", "String gallery", Kind::Text),
        ("algo-room-matrix", "Matrix vault", Kind::Matrix),
        ("algo-room-points", "Point plane", Kind::Points),
        ("algo-room-tree", "Tree house", Kind::Tree),
        ("algo-room-bits", "Bit panel room", Kind::Bits),
        ("algo-room-table", "Table archive", Kind::Table),
        ("algo-room-series", "Curve studio", Kind::Series),
    ];
    list.into_iter()
        .map(|(id, title, kind)| {
            let of: Vec<&Entry> = entries.iter().filter(|x| x.kind == kind).collect();
            Room { id, title, kind, algorithms: of.len(), implemented: of.iter().filter(|x| x.implemented()).count(), featured: of.iter().filter(|x| x.implemented()).take(6).map(|x| x.id.clone()).collect() }
        })
        .collect()
}

/// Round-two built-ins (each run reports `verified` against its own independent reference).
pub fn round2() -> Vec<Entry> {
    let mut v = Vec::new();
    v.extend(r2a::entries());
    v.extend(r2b::entries());
    v.extend(r2c::entries());
    v.extend(r2d::entries());
    v.extend(r2e::entries());
    v.extend(r2f::entries());
    v.extend(r2g::entries());
    v.extend(r2h::entries());
    v.extend(r2i::entries());
    v.extend(r2j::entries());
    v.extend(r2k::entries());
    v.extend(r2l::entries());
    v.extend(r2m::entries());
    v.extend(r2n::entries());
    v.extend(r2o::entries());
    v.extend(r2p::entries());
    v
}

impl Registry {
    pub fn load(user_dir: Option<&std::path::Path>) -> Registry {
        let mut r = Registry { entries: builtin(), errors: Vec::new() };
        if let Some(d) = user_dir {
            let mut files: Vec<_> = std::fs::read_dir(d).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect()).unwrap_or_default();
            files.sort();
            for f in files {
                match std::fs::read_to_string(&f).map_err(|e| e.to_string()).and_then(|t| dsl::entries_from_json(&t, &f.display().to_string())) {
                    Ok(es) => {
                        for x in es {
                            r.add(x);
                        }
                    }
                    Err(e) => r.errors.push((f.display().to_string(), e)),
                }
            }
        }
        r
    }
    pub fn add(&mut self, x: Entry) {
        if let Some(i) = self.entries.iter().position(|y| y.id == x.id) {
            self.entries[i] = x;
        } else {
            self.entries.push(x);
        }
    }
    pub fn get(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|x| x.id == id).or_else(|| {
            let l = id.to_lowercase();
            self.entries.iter().find(|x| x.name.to_lowercase() == l || x.aliases.iter().any(|a| a.to_lowercase() == l))
        })
    }
    pub fn implemented(&self) -> usize {
        self.entries.iter().filter(|x| x.implemented()).count()
    }
    /// Entries matching every word of the query (id, names, aliases, family, problem, words);
    /// best matches (name hits) first.
    pub fn search(&self, q: &str) -> Vec<&Entry> {
        let words: Vec<String> = q.to_lowercase().split_whitespace().map(String::from).collect();
        let mut hits: Vec<(i32, &Entry)> = self
            .entries
            .iter()
            .filter_map(|x| {
                let name = format!("{} {} {}", x.id, x.name, x.aliases.join(" ")).to_lowercase();
                let rest = format!("{} {} {} {}", x.family, x.problem, x.about[0], x.about[1]).to_lowercase();
                let mut score = if x.id == q.trim().to_lowercase() || x.name.to_lowercase() == q.trim().to_lowercase() { 100 } else { 0 };
                for w in &words {
                    if name.contains(w.as_str()) {
                        score += 3;
                    } else if rest.contains(w.as_str()) {
                        score += 1;
                    } else {
                        return None;
                    }
                }
                Some((score, x))
            })
            .collect();
        hits.sort_by_key(|h| -h.0);
        hits.into_iter().map(|h| h.1).collect()
    }
    pub fn family(&self, f: &str) -> Vec<&Entry> {
        self.entries.iter().filter(|x| x.family == f).collect()
    }
    pub fn problem(&self, p: &str) -> Vec<&Entry> {
        self.entries.iter().filter(|x| x.problem == p && x.implemented()).collect()
    }
    /// (family, implemented, listed) in [`FAMILIES`] order, then any other family names.
    pub fn table(&self) -> Vec<(String, usize, usize)> {
        let mut fams: Vec<String> = FAMILIES.iter().map(|s| s.to_string()).collect();
        for x in &self.entries {
            if !fams.contains(&x.family) {
                fams.push(x.family.clone());
            }
        }
        fams.into_iter()
            .map(|f| {
                let all = self.family(&f);
                (f, all.iter().filter(|x| x.implemented()).count(), all.len())
            })
            .filter(|t| t.2 > 0)
            .collect()
    }
}

/// One finished run.
pub struct Run {
    pub id: String,
    pub out: Res,
    pub steps: Vec<Step>,
    pub counters: Counters,
    pub dropped: usize,
    pub ms: f64,
}

impl Run {
    pub fn to_json(&self, with_steps: bool) -> Json {
        let mut o = obj! {
            "id" => self.id.as_str(),
            "ok" => self.out.is_ok(),
            "output" => self.out.clone().unwrap_or(Json::Null),
            "error" => self.out.clone().err().map(Json::from).unwrap_or(Json::Null),
            "counters" => self.counters.to_json(),
            "steps" => self.steps.len() + self.dropped, "kept" => self.steps.len(),
            "ms" => self.ms,
        };
        if with_steps {
            o.insert("trace", Json::Array(self.steps.iter().map(|s| obj! { "note" => s.note.as_str(), "frame" => s.frame.to_json(), "counters" => s.at.to_json() }).collect()));
        }
        o
    }
}

pub fn run(x: &Entry, input: &Input, limit: usize) -> Run {
    run_with_budget(x, input, limit, 200_000_000)
}

/// Run an entry with an explicit operation budget; native implementations abort immediately when
/// `t.op()`/`t.cmp()`/`t.swap()`/`t.read()`/`t.write()` cross `budget`.
pub fn run_with_budget(x: &Entry, input: &Input, limit: usize, budget: u64) -> Run {
    let mut t = Tracer::new(limit);
    t.budget = budget;
    let t0 = std::time::Instant::now();
    let out = match &x.imp {
        // A panicking implementation becomes an error for this run, not a crash of the app.
        Imp::Native(f) => {
            t.abort_on_budget = true;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(input, &mut t))) {
                Ok(r) => r,
                Err(payload) => {
                    if payload.is::<BudgetExceeded>() || t.over() {
                        Err("stopped: the operation budget ran out".into())
                    } else {
                        Err("the implementation crashed on this input".into())
                    }
                }
            }
        }
        Imp::Dsl(p) => dsl::run(p, input, &mut t),
        Imp::Stub => Err(format!("{} is listed but not implemented yet", x.name)),
    };
    let out = if t.over() { Err("stopped: the operation budget ran out".into()) } else { out };
    Run { id: x.id.clone(), out, steps: t.steps, counters: t.c, dropped: t.dropped, ms: t0.elapsed().as_secs_f64() * 1e3 }
}

// ---------- inputs from generators ----------

/// Input generators: random, sorted, reversed, few unique, nearly sorted, adversarial.
pub const GENS: [&str; 6] = ["random", "sorted", "reversed", "few unique", "nearly sorted", "adversarial"];

/// SplitMix64 (deterministic, seeded).
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
    pub fn normal(&mut self) -> f64 {
        let u = self.f().max(1e-300);
        let v = self.f();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// An input of the entry's shape with about `n` items.
pub fn generate(x: &Entry, gen: &str, n: usize, seed: u64) -> Input {
    let mut r = Rng(seed ^ 0x5eed);
    let n = n.max(1);
    let mut i = Input { seed, ..Default::default() };
    for p in &x.params {
        i.params.push((p.name.clone(), p.default));
    }
    match x.shape {
        Shape::Nums => {
            let mut v: Vec<f64> = (0..n).map(|_| (r.below(n * 4 + 10)) as f64).collect();
            match gen {
                "sorted" => v.sort_by(f64::total_cmp),
                "reversed" => v.sort_by(|a, b| b.total_cmp(a)),
                "few unique" => v.iter_mut().for_each(|x| *x = (*x as usize % 4) as f64),
                "nearly sorted" => {
                    v.sort_by(f64::total_cmp);
                    for _ in 0..(n / 10).max(1) {
                        let (a, b) = (r.below(n), r.below(n));
                        v.swap(a, b);
                    }
                }
                // Organ pipe: bad for naive pivots and many adaptive methods.
                "adversarial" => {
                    v.sort_by(f64::total_cmp);
                    let mut o = Vec::with_capacity(n);
                    for k in (0..n).step_by(2) {
                        o.push(v[k]);
                    }
                    for k in (1..n).step_by(2).rev() {
                        o.push(v[k]);
                    }
                    v = o;
                }
                _ => {}
            }
            if x.problem == "search" || x.problem == "search sorted" {
                v.sort_by(f64::total_cmp);
                i.target = v[r.below(n)];
            }
            i.k = n / 2;
            i.nums = v;
        }
        Shape::Text => {
            let alpha: &[u8] = if gen == "adversarial" { b"a" } else if gen == "few unique" { b"ab" } else { b"abcd" };
            let mut t: String = (0..n).map(|_| alpha[r.below(alpha.len())] as char).collect();
            if gen == "adversarial" {
                t.push('b');
            }
            let m = (n / 8).clamp(2, 12);
            i.pat = if gen == "adversarial" { format!("{}b", "a".repeat(m - 1)) } else { let s = r.below(t.len().saturating_sub(m).max(1)); t[s..(s + m).min(t.len())].to_string() };
            i.words = vec![i.pat.clone(), t.chars().take(3).collect(), "abc".into(), "dab".into()];
            if x.problem == "Hamming distance" {
                i.pat = t.chars().map(|c| if r.f() < 0.3 { 'x' } else { c }).collect();
            }
            i.text = t;
        }
        Shape::Graph => {
            // Up to 200,000 nodes (scaling runs reach the sizes the chart asks for); the duplicate
            // check is a hash set, so generation stays linear.
            let nn = n.clamp(2, 200_000);
            let mut edges = Vec::new();
            let mut have: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::with_capacity(nn * 3);
            // A random spanning tree keeps it connected, then extra edges (about 3n in total).
            for v in 1..nn {
                let u = r.below(v);
                edges.push((u, v, (1 + r.below(20)) as f64));
                have.insert((u.min(v), u.max(v)));
            }
            for _ in 0..(nn * 2) {
                let (u, v) = (r.below(nn), r.below(nn));
                if u != v && have.insert((u.min(v), u.max(v))) {
                    edges.push((u, v, (1 + r.below(20)) as f64));
                }
            }
            let directed = matches!(x.problem.as_str(), "topological order" | "strongly connected components" | "max flow" | "shortest paths (negative weights)" | "min-cost flow" | "longest path in a DAG");
            if directed {
                // Edges point from the lower to the higher number (a DAG) except for SCC,
                // where some go back.
                for e in edges.iter_mut() {
                    if e.0 > e.1 {
                        *e = (e.1, e.0, e.2);
                    }
                }
                if x.problem == "strongly connected components" {
                    for k in 0..nn / 3 {
                        let (a, b) = (r.below(nn), r.below(nn));
                        if a > b && k % 2 == 0 {
                            edges.push((a, b, 1.0));
                        }
                    }
                }
            }
            if x.problem == "Euler path" {
                // Two random cycles through every node: every degree is even.
                edges.clear();
                for _ in 0..2 {
                    let mut p: Vec<usize> = (0..nn).collect();
                    for k in (1..nn).rev() {
                        p.swap(k, r.below(k + 1));
                    }
                    for k in 0..nn {
                        edges.push((p[k], p[(k + 1) % nn], (1 + r.below(20)) as f64));
                    }
                }
            }
            if x.problem == "matching" || x.problem == "bipartite check" || x.problem == "assignment" {
                edges.retain(|e| (e.0 % 2) != (e.1 % 2));
            }
            i.graph = Graph { n: nn, edges, directed };
            i.k = 0;
        }
        Shape::Points => {
            i.pts = (0..n).map(|_| [r.f() * 100.0, r.f() * 100.0]).collect();
            if gen == "adversarial" {
                i.pts = (0..n).map(|k| {
                    let a = k as f64 / n as f64 * std::f64::consts::TAU;
                    [50.0 + 40.0 * a.cos(), 50.0 + 40.0 * a.sin()]
                }).collect();
            }
            // Two clusters with labels (classifiers, clustering).
            i.labels = i.pts.iter().map(|p| if p[0] + p[1] > 100.0 { 1.0 } else { 0.0 }).collect();
            i.k = 3;
        }
        Shape::Matrix => {
            let m = n.clamp(2, 60);
            let mut a = Mat::new(m, m);
            for p in 0..m {
                for q in 0..=p {
                    let v = r.f() * 2.0 - 1.0;
                    a.set(p, q, v);
                    a.set(q, p, v);
                }
                a.set(p, p, m as f64 + 1.0 + r.f());
            }
            i.mat = a;
            i.rhs = (0..m).map(|_| r.f() * 10.0 - 5.0).collect();
            i.nums = (0..n.max(2).next_power_of_two()).map(|k| (k as f64 * 0.7).sin() + 0.3 * r.normal()).collect();
        }
        Shape::Params => {
            i.target = n as f64;
            i.k = n;
            i.nums = (0..n).map(|_| (r.below(100)) as f64).collect();
            i.text = (0..n.min(64)).map(|_| (b'a' + r.below(4) as u8) as char).collect();
        }
    }
    i
}

/// The default input the view starts with (small enough to watch).
pub fn sample(x: &Entry) -> Input {
    let n = match x.id.as_str() {
        "slowsort" => 10,
        "bogosort" => 6,
        _ => match x.shape {
            Shape::Nums => 16,
            Shape::Text => 24,
            Shape::Graph => 8,
            Shape::Points => 16,
            Shape::Matrix => 4,
            Shape::Params => 24,
        },
    };
    let mut i = generate(x, "random", n, 7);
    if x.id == "luhn" {
        // Letters have no check digit: a number that passes.
        i.text = "79927398713".into();
    }
    i
}

// ---------- complexity curves ----------

/// The theoretical cost of a complexity text ("n log n", "V + E", "n^2", "E log V", "2^n"…)
/// at size n (m = edges, about 3n in the generated graphs). None when not understood.
pub fn curve(o: &str, n: f64) -> Option<f64> {
    // "O(m) per query" → "m": the text inside the outer O(…) when there is one.
    let o = o.trim();
    let inner = match o.strip_prefix("O(").or_else(|| o.strip_prefix("Θ(")) {
        Some(rest) => {
            let mut depth = 1;
            let end = rest.char_indices().find(|&(_, c)| {
                depth += match c {
                    '(' => 1,
                    ')' => -1,
                    _ => 0,
                };
                depth == 0
            });
            end.map(|(k, _)| &rest[..k]).unwrap_or(rest)
        }
        None => o,
    };
    // Strip trailing English qualifiers like "per query", "per bit", "amortised".
    let inner = inner.split(" per ").next().unwrap_or(inner);
    let s = inner
        .replace('Σ', " ")
        .to_lowercase()
        .replace(['·', '*'], " ")
        .replace("log²", "log^2")
        .replace('²', "^2")
        .replace('³', "^3")
        .replace('−', "-")
        .replace('{', "(")
        .replace('}', ")");
    // Collapse `|a - b|` differences to a positive size `d` and `(1 - rate)` factors to `0.8`.
    let mut norm = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '|' {
            let mut inside = String::new();
            while let Some(&nc) = chars.peek() {
                chars.next();
                if nc == '|' {
                    break;
                }
                inside.push(nc);
            }
            if inside.contains('-') {
                norm.push('d');
            } else {
                norm.push_str(inside.trim());
            }
        } else {
            norm.push(c);
        }
    }
    let s = norm.replace("(1 - loss)", "0.8");
    // "n^2l^2" → "n^2 l^2" and top-level `a/b` → `a / b` (keeping `n^(1/2)` intact).
    let mut spaced = String::with_capacity(s.len() + 8);
    let mut prev = ' ';
    let mut depth = 0i32;
    for c in s.chars() {
        if c == '(' {
            depth += 1;
        } else if c == ')' {
            depth = (depth - 1).max(0);
        }
        if depth == 0 && c == '/' {
            spaced.push_str(" / ");
            prev = ' ';
            continue;
        }
        if depth == 0 && prev.is_ascii_digit() && c.is_alphabetic() {
            spaced.push(' ');
        }
        spaced.push(c);
        prev = c;
    }
    let s = spaced;
    if s.is_empty() || s == "?" {
        return None;
    }
    // Check whether a primary problem-size variable (n, v, m, e) appears so auxiliary parameters
    // (p, b, d, w, k, …) stay fixed constants instead of collapsing ratios like O(n/p) to 1.0.
    let has_primary = s.split(|c: char| !c.is_alphabetic() && c != '_').any(|tok| {
        matches!(tok, "n" | "v" | "m" | "e" | "nm" | "mn" | "ve" | "ev" | "nv" | "vn" | "nk" | "kn" | "ne" | "en")
    });
    let m = 3.0 * n;
    let lg = |x: f64| x.max(2.0).log2();
    let is_qualifier = |v: &str| {
        matches!(
            v,
            "amortised" | "amortized" | "query" | "queries" | "per" | "site" | "pass" | "bit" | "hashes" | "gates" | "request" | "qubits" | "expected" | "average" | "worst"
        )
    };
    let mut sum = 0.0;
    for term in s.split('+') {
        let mut prod = 1.0;
        let mut div = false;
        let toks: Vec<&str> = term.split_whitespace().collect();
        let mut i = 0;
        while i < toks.len() {
            let t = toks[i].trim_matches(|c| matches!(c, '(' | ')' | '|'));
            if t.is_empty() {
                i += 1;
                continue;
            }
            if t == "/" {
                div = true;
                i += 1;
                continue;
            }
            let var = |v: &str, in_denom: bool| -> Option<f64> {
                let v = v.trim_matches(|c| matches!(c, '(' | ')' | '|'));
                if is_qualifier(v) {
                    return Some(1.0);
                }
                Some(match v {
                    "n" | "v" => n,
                    "m" | "e" => if in_denom && has_primary { 4.0 } else { m },
                    "nm" => m,
                    "ε" | "epsilon" => 0.1,
                    "loss" => 0.2,
                    "phi" => (1.0 + 5.0_f64.sqrt()) * 0.5,
                    "1" => 1.0,
                    // Secondary parameters stay fixed when a primary size (n/v/m/e) is present,
                    // preventing multi-parameter formulas like O(n/p) or O(n/b) from collapsing to O(1).
                    "w" => if has_primary { 8.0 } else { n },
                    "p" | "b" | "d" | "k" | "l" | "s" | "t" | "f" | "c" | "z" | "r" | "h" | "q" | "i" | "j" | "x" | "y" | "g" => {
                        if has_primary { 4.0 } else { n }
                    }
                    _ if !v.is_empty() && v.chars().all(|c| c.is_alphabetic() || c == '_') => {
                        if has_primary { 4.0 } else { n }
                    }
                    _ => v.parse::<f64>().ok()?,
                })
            };
            let factor = if t == "log" || t.starts_with("log^") || t == "lg" {
                let p = t.strip_prefix("log^").and_then(|p| p.parse::<f64>().ok()).unwrap_or(1.0);
                let arg = toks.get(i + 1).map(|a| a.trim_matches(|c| matches!(c, '(' | ')' | '|'))).unwrap_or("n");
                i += 2;
                lg(var(arg, false).unwrap_or(n)).powf(p)
            } else if t.starts_with('α') {
                // Inverse Ackermann: at most 4 for any real input.
                i += 1;
                1.0
            } else {
                i += 1;
                if let Some(a) = t.strip_prefix("log(").or_else(|| t.strip_prefix("log")) {
                    lg(var(a.trim_end_matches(')'), false).unwrap_or(n))
                } else if let Some(a) = t.strip_prefix("sqrt").or_else(|| t.strip_prefix('√')) {
                    var(a.trim_matches(|c| matches!(c, '(' | ')' | '|')), div).unwrap_or(n).sqrt()
                } else if t.ends_with('!') {
                    let k = var(t.trim_end_matches('!'), false).unwrap_or(n).min(20.0);
                    (1..=k as u64).map(|x| x as f64).product::<f64>()
                } else if let Some((b, e)) = t.split_once('^') {
                    let e = e.trim_matches(|c| matches!(c, '(' | ')' | '|'));
                    let ex = match e.split_once('/') {
                        Some((x, d)) => var(x, false)? / d.parse::<f64>().ok()?,
                        None => var(e, false)?,
                    };
                    var(b, div)?.powf(ex.min(60.0))
                } else if t == "nm" || t == "mn" {
                    n * n
                } else if t == "ve" {
                    n * m
                } else if t.len() == 2 && t.chars().all(|c| "nmvek".contains(c)) {
                    t.chars().map(|c| var(&c.to_string(), false).unwrap_or(n)).product::<f64>()
                } else {
                    var(t, div)?
                }
            };
            if div {
                prod /= factor.max(1e-9);
                div = false;
            } else {
                prod *= factor;
            }
        }
        sum += prod;
    }
    Some(sum)
}

/// Run an entry on generated inputs of growing size (no steps kept): (n, total operations).
pub fn scaling(x: &Entry, gen: &str, sizes: &[usize]) -> Vec<(usize, u64)> {
    sizes
        .iter()
        .map(|&n| {
            let i = generate(x, gen, n, 11 + n as u64);
            let r = run(x, &i, 0);
            (n, r.counters.total())
        })
        .collect()
}

/// Fit c·f(n) to the measured points (least squares through the origin); (c, R²).
/// When measured operation counts are constant (`ss <= 1e-12`), returns `R² = 1.0` only for
/// constant `O(1)` curves and `0.0` for any non-constant curve.
pub fn fit(points: &[(usize, u64)], f: impl Fn(f64) -> Option<f64>) -> Option<(f64, f64)> {
    let xs: Vec<(f64, f64)> = points.iter().filter_map(|&(n, y)| Some((f(n as f64)?, y as f64))).collect();
    if xs.len() < 2 {
        return None;
    }
    let c = xs.iter().map(|p| p.0 * p.1).sum::<f64>() / xs.iter().map(|p| p.0 * p.0).sum::<f64>().max(1e-300);
    let mean = xs.iter().map(|p| p.1).sum::<f64>() / xs.len() as f64;
    let ss = xs.iter().map(|p| (p.1 - mean).powi(2)).sum::<f64>();
    let res = xs.iter().map(|p| (p.1 - c * p.0).powi(2)).sum::<f64>();
    let r2 = if ss > 1e-12 {
        1.0 - res / ss
    } else {
        let x_mean = xs.iter().map(|p| p.0).sum::<f64>() / xs.len() as f64;
        let x_ss = xs.iter().map(|p| (p.0 - x_mean).powi(2)).sum::<f64>();
        let x_scale = x_mean * x_mean * xs.len() as f64 + 1.0;
        let y_scale = mean * mean * xs.len() as f64 + 1.0;
        if x_ss <= 1e-12 * x_scale && res <= 1e-12 * y_scale {
            1.0
        } else {
            0.0
        }
    };
    Some((c, r2))
}

/// Race: run each entry on the same input; ranked by total operations.
pub fn race(xs: &[&Entry], input: &Input, limit: usize) -> Vec<Run> {
    let mut v: Vec<Run> = xs.iter().map(|x| run(x, input, limit)).collect();
    v.sort_by_key(|r| (r.out.is_err(), r.counters.total()));
    v
}

// ---------- helpers for implementations ----------

pub fn nums_json(v: &[f64]) -> Json {
    Json::Array(v.iter().map(|&x| x.into()).collect())
}
pub fn idx_json(v: &[usize]) -> Json {
    Json::Array(v.iter().map(|&x| x.into()).collect())
}

/// Algorithms listed by family but not implemented yet (the registry grows by adding them).
pub fn stubs() -> Vec<Entry> {
    use Kind::*;
    [
        ("smoothsort", "Smoothsort", "sorting", "sort", Array, "Dijkstra's adaptive heapsort over Leonardo heaps."),
        ("block-sort", "Block sort (WikiSort)", "sorting", "sort", Array, "Stable in-place merge sort using blocks."),
        ("fm-index", "FM-index search", "strings", "pattern search", Text, "Backward search over the BWT with occurrence tables."),
        ("ukkonen", "Ukkonen suffix tree", "strings", "suffix structures", Text, "Online linear-time suffix tree construction."),
        ("fibonacci-heap", "Fibonacci heap", "data structures", "priority queue", Tree, "Amortised O(1) decrease-key heap."),
        ("van-emde-boas", "van Emde Boas tree", "data structures", "ordered set", Tree, "O(log log U) predecessor queries."),
        ("fortune-voronoi", "Fortune's Voronoi sweep", "geometry", "Voronoi diagram", Points, "Beach-line sweep for Voronoi diagrams in O(n log n)."),
        ("bentley-ottmann", "Bentley–Ottmann", "geometry", "segment intersections", Points, "Report all k intersections in O((n+k) log n)."),
        ("gomory-hu", "Gomory–Hu tree", "graphs", "all-pairs min cut", Graph, "n−1 max-flow computations give all pairwise min cuts."),
        ("blossom", "Edmonds' blossom", "graphs", "general matching", Graph, "Maximum matching in general graphs by shrinking odd cycles."),
        ("lll", "LLL lattice reduction", "number theory", "lattice reduction", Matrix, "Lenstra–Lenstra–Lovász basis reduction."),
        ("aks", "AKS primality test", "number theory", "primality", Table, "Deterministic polynomial-time primality."),
        ("qr-algorithm", "QR algorithm (shifted)", "numerical", "eigenvalues", Matrix, "All eigenvalues by repeated shifted QR steps."),
        ("svd-golub-kahan", "Golub–Kahan SVD", "numerical", "SVD", Matrix, "Bidiagonalisation then implicit QR."),
        ("interior-point", "Interior-point LP", "optimisation", "linear programming", Matrix, "Barrier / primal–dual path following."),
        ("hmc", "Hamiltonian Monte Carlo", "probability and statistics", "sampling", Series, "MCMC with Hamiltonian dynamics proposals."),
        ("random-forest", "Random forest", "machine learning", "classification", Points, "Bagged decision trees with feature subsampling."),
        ("gbdt-hist", "Histogram gradient boosting", "machine learning", "regression", Points, "Gradient-boosted trees on binned features."),
        ("lalr1", "LALR(1) parser generator", "automata and parsing", "parsing", Table, "Lookahead-merged LR(1) tables."),
        ("earley", "Earley parser", "automata and parsing", "parsing", Table, "General context-free parsing in O(n³)."),
        ("pbft", "PBFT", "distributed", "consensus", Graph, "Practical Byzantine fault tolerance with 3f+1 replicas."),
        ("chandy-lamport", "Chandy–Lamport snapshot", "distributed", "snapshot", Graph, "Consistent global snapshot with markers."),
        ("bwa-mem", "BWA-MEM style mapping", "bioinformatics", "read mapping", Text, "Seed-and-extend read mapping with an FM-index."),
        ("zuker", "Zuker RNA folding", "bioinformatics", "RNA folding", Matrix, "Minimum free energy folding with nearest-neighbour energies."),
        ("blast", "BLAST seeding", "bioinformatics", "local alignment", Text, "Word seeds, extension and E-values."),
        ("lattice-boltzmann", "Lattice Boltzmann", "simulation", "fluid simulation", Grid, "D2Q9 streaming and collision."),
        ("barnes-hut", "Barnes–Hut", "simulation", "n-body", Points, "Quadtree approximation of n-body forces."),
        ("schonhage-strassen", "Schönhage–Strassen", "number theory", "multiplication", Bits, "FFT-based big integer multiplication."),
        ("ldpc", "LDPC belief propagation", "coding theory", "decoding", Bits, "Sum-product decoding of low-density parity-check codes."),
        ("turbo", "Turbo decoding", "coding theory", "decoding", Bits, "Iterative BCJR decoding of parallel concatenated codes."),
    ]
    .into_iter()
    .map(|(i, n, f, p, k, a)| stub(i, n, f, p, k, a))
    .collect()
}

#[cfg(test)]
mod tests {
    /// Every round-two entry, on several generated inputs, must report `verified: true`.
    #[test]
    fn round_two_verified() {
        let mut bad = Vec::new();
        for x in round2() {
            for (gen, n, seed) in [("random", 0usize, 1u64), ("random", 1, 2), ("few unique", 0, 3), ("sorted", 1, 4), ("random", 2, 5)] {
                let size = match x.id.as_str() {
                    "slowsort" => [6, 10, 14][n],
                    "bogosort" => [4, 5, 6][n],
                    _ => match x.shape { Shape::Nums => [16, 37, 100][n], Shape::Text => [24, 50, 90][n], Shape::Graph => [7, 9, 12][n], Shape::Points => [12, 20, 30][n], Shape::Matrix => [3, 5, 8][n], Shape::Params => [12, 24, 40][n] },
                };
                let i = generate(&x, gen, size, seed);
                let r = run(&x, &i, 50);
                match r.out {
                    Ok(o) => {
                        if o.get("verified").and_then(Json::as_bool) != Some(true) {
                            bad.push(format!("{} {gen} {size}: {}", x.id, o.to_compact().chars().take(300).collect::<String>()));
                        }
                    }
                    Err(e) => bad.push(format!("{} {gen} {size}: error {e}", x.id)),
                }
                if r.steps.is_empty() {
                    bad.push(format!("{}: no trace steps", x.id));
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    use super::*;

    #[test]
    fn curves_parse() {
        assert_eq!(curve("n", 8.0), Some(8.0));
        assert_eq!(curve("n log n", 8.0), Some(24.0));
        assert_eq!(curve("n^2", 4.0), Some(16.0));
        assert_eq!(curve("V + E", 4.0), Some(16.0));
        assert_eq!(curve("E log V", 4.0), Some(24.0));
        assert_eq!(curve("2^n", 3.0), Some(8.0));
        assert!(curve("?", 3.0).is_none());
        assert_eq!(curve("log n", 16.0), Some(4.0));
    }

    #[test]
    fn registry_is_consistent() {
        let r = Registry::load(None);
        let mut problems = Vec::new();
        for x in &r.entries {
            if !FAMILIES.contains(&x.family.as_str()) {
                problems.push(format!("{}: unknown family {}", x.id, x.family));
            }
            if x.implemented() && curve(&x.time, 64.0).is_none() {
                problems.push(format!("{}: complexity {:?} not understood", x.id, x.time));
            }
            for rel in &x.related {
                if r.get(rel).is_none() {
                    problems.push(format!("{}: related {} missing", x.id, rel));
                }
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
        let mut ids = std::collections::HashSet::new();
        for x in &r.entries {
            assert!(ids.insert(x.id.clone()), "duplicate id {}", x.id);
            assert!(!x.name.is_empty() && !x.about[0].is_empty(), "{} needs a name and a description", x.id);
            assert!(FAMILIES.contains(&x.family.as_str()), "{}: unknown family {}", x.id, x.family);
            if x.implemented() {
                assert!(curve(&x.time, 64.0).is_some(), "{}: complexity {:?} not understood", x.id, x.time);
            }
        }
        for x in &r.entries {
            for rel in &x.related {
                assert!(r.get(rel).is_some(), "{}: related {} missing", x.id, rel);
            }
        }
    }

    /// Every implemented entry runs on its generated sample without error, keeps its steps
    /// bounded, and its output survives JSON.
    #[test]
    fn every_entry_runs_on_its_sample() {
        let r = Registry::load(None);
        let mut failed = Vec::new();
        for x in r.entries.iter().filter(|x| x.implemented()) {
            let i = sample(x);
            let out = run(x, &i, 500);
            match &out.out {
                Ok(j) => assert_eq!(Json::parse(&j.to_compact()).map(|_| ()).ok(), Some(()), "{}", x.id),
                Err(e) => failed.push(format!("{}: {e}", x.id)),
            }
            assert!(out.steps.len() <= 500);
        }
        assert!(failed.is_empty(), "failed: {failed:#?}");
    }

    #[test]
    fn search_and_user_entries() {
        let r = Registry::load(None);
        assert_eq!(r.search("dijkstra").first().map(|x| x.id.as_str()), Some("dijkstra"));
        assert!(!r.search("sort quick").is_empty());
        let dir = std::env::temp_dir().join(format!("md-algo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("mine.json"), r#"{"algorithms":[{"id":"my-max","name":"My max","family":"user","problem":"maximum","input":"numbers","kind":"array","time":"n","space":"1","about":["Finds the largest number."],"dsl":"let m = a[0]\nfor i = 1 to n\n  if a[i] > m\n    m = a[i]\n  end\nend\nreturn m","example":{"input":{"nums":[3,9,2]},"output":9}}]}"#).unwrap();
        std::fs::write(dir.join("broken.json"), "{nope").unwrap();
        let r = Registry::load(Some(&dir));
        assert_eq!(r.errors.len(), 1);
        let x = r.get("my-max").unwrap();
        let out = run(x, &Input::nums(&[3.0, 9.0, 2.0]), 100);
        assert_eq!(out.out.unwrap().get("result").and_then(Json::as_f64), Some(9.0));
        assert_eq!(dsl::check_example(x), Ok(()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scaling_follows_the_curve() {
        let r = Registry::load(None);
        let x = r.get("insertion-sort").unwrap();
        let pts = scaling(x, "random", &[32, 64, 128, 256]);
        let (_, r2) = fit(&pts, |n| curve(&x.time, n)).unwrap();
        assert!(r2 > 0.95, "insertion sort vs n^2: R² {r2}");
        let x = r.get("merge-sort").unwrap();
        let pts = scaling(x, "random", &[32, 64, 128, 256, 512]);
        assert!(fit(&pts, |n| curve(&x.time, n)).unwrap().1 > 0.98);
    }

    #[test]
    fn fit_constant_ops_and_multiparam_curves_are_honest() {
        // Constant measured ops must get R² = 0.0 against non-O(1) curves, and 1.0 against O(1).
        let flat = [(10usize, 5u64), (20, 5), (40, 5), (80, 5)];
        assert_eq!(fit(&flat, |n| curve("O(n)", n)).unwrap().1, 0.0);
        assert_eq!(fit(&flat, |n| curve("O(n log n)", n)).unwrap().1, 0.0);
        assert_eq!(fit(&flat, |n| curve("O(n^2)", n)).unwrap().1, 0.0);
        assert!((fit(&flat, |n| curve("O(1)", n)).unwrap().1 - 1.0).abs() < 1e-12);

        // Multi-parameter denominators must not alias to n and collapse O(n/p) -> 1.0.
        let a = curve("O(n / p)", 10.0).unwrap();
        let b = curve("O(n / p)", 100.0).unwrap();
        assert!(((b / a) - 10.0).abs() < 1e-9, "O(n/p) collapsed: a={a}, b={b}");
        let c = curve("O(n / b)", 10.0).unwrap();
        let d = curve("O(n / b)", 100.0).unwrap();
        assert!(((d / c) - 10.0).abs() < 1e-9, "O(n/b) collapsed: c={c}, d={d}");
        assert!((curve("log n amortised", 16.0).unwrap() - 4.0).abs() < 1e-9);
    }

    #[test]
    fn budget_aborts_runaway_native_during_execution() {
        fn runaway(_: &Input, t: &mut Tracer) -> Res {
            loop {
                t.cmp();
                t.op(1);
            }
        }
        let entry = e("test-runaway", "Runaway", "other", "test", Kind::Array, Shape::Nums, "n", "1", runaway);
        let r = run_with_budget(&entry, &Input::default(), 10, 500);
        assert!(r.out.is_err());
        assert!(r.counters.total() <= 502, "did not abort promptly: {}", r.counters.total());
    }

    #[test]
    fn behavior_probe_reports_animation_and_scaling() {
        let r = Registry::load(None);
        let p = r.get("merge-sort").unwrap().probe_behavior();
        assert!(p.is_animated && p.scales_with_n && p.ops_large > p.ops_small);
    }
}
