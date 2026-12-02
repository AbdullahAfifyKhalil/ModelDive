//! Pipelines: the drag-and-drop canvas's graphs (D12), built on the capability catalog.
//!
//! A pipeline is a set of blocks joined by typed wires. Every capability of the catalog is a
//! block (its parameters are input ports, typed from their JSON schemas; its result is an output
//! port), and a few control blocks (Parameter, Constant, For each, If, Compare, Note) come with
//! it. The same graph runs in the canvas (Build → Canvas), headless (`modeldive pipeline run
//! FILE.mdpipe`), over the API/MCP (`pipeline.run`) and as an exported script of
//! `modeldive call` lines.
//!
//! - `mod.rs`: the graph, its ports and their types, validation (types, cycles), JSON (`.mdpipe`).
//! - `exec`: running a graph as a DAG through a `Caller` (the catalog call path), with status per
//!   block, caching by input hash, run one / run to here / run all, and cancel.
//! - `templates`: ready-made pipelines.
//! - `script`: export as `modeldive call` lines, and run such a script in one session.
//! - `caps`: the `pipeline.*` capabilities.

pub mod caps;
pub mod exec;
pub mod recipes;
pub mod script;
pub mod templates;

use modeldive_core::{obj, Json};

use crate::catalog::spec::{Param, Ty};
use crate::catalog::Capability;

/// The `.mdpipe` format's version.
pub const FORMAT_VERSION: u32 = 1;

/// What travels on a wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortTy {
    Model,
    Dataset,
    Tensor,
    Text,
    Number,
    Bool,
    Image,
    Audio,
    Results,
    List,
    Path,
    Any,
}

impl PortTy {
    pub const ALL: [PortTy; 12] = [PortTy::Model, PortTy::Dataset, PortTy::Tensor, PortTy::Text, PortTy::Number, PortTy::Bool, PortTy::Image, PortTy::Audio, PortTy::Results, PortTy::List, PortTy::Path, PortTy::Any];
    pub fn slug(self) -> &'static str {
        match self {
            PortTy::Model => "model",
            PortTy::Dataset => "dataset",
            PortTy::Tensor => "tensor",
            PortTy::Text => "text",
            PortTy::Number => "number",
            PortTy::Bool => "bool",
            PortTy::Image => "image",
            PortTy::Audio => "audio",
            PortTy::Results => "results",
            PortTy::List => "list",
            PortTy::Path => "path",
            PortTy::Any => "any",
        }
    }
    pub fn from_slug(s: &str) -> PortTy {
        PortTy::ALL.iter().copied().find(|t| t.slug() == s).unwrap_or(PortTy::Any)
    }
    /// Index into the theme's categorical palette (the wire and port colour).
    pub fn colour(self) -> usize {
        match self {
            PortTy::Model => 0,
            PortTy::Dataset => 1,
            PortTy::Tensor | PortTy::Image | PortTy::Audio => 2,
            PortTy::Text | PortTy::Path => 3,
            PortTy::Number | PortTy::Bool => 4,
            PortTy::Results => 5,
            PortTy::List => 6,
            PortTy::Any => 7,
        }
    }
}

/// May a wire carry `from` into an input of type `to`? `pick` is set when the wire picks a field
/// out of a result (`data.ppl`), which turns a result into any value.
pub fn compatible(from: PortTy, to: PortTy, pick: bool) -> bool {
    use PortTy::*;
    if from == to || from == Any || to == Any || (from == Results && pick) {
        return true;
    }
    matches!(
        (from, to),
        (Path, Model) | (Path, Dataset) | (Model, Path) | (Dataset, Path) | (Text, Path) | (Path, Text) | (Model, Text) | (Dataset, Text) | (Number, Text) | (Bool, Number) | (Number, Bool) | (Text, Model) | (Text, Dataset) | (Text, List) | (List, Text) | (Image, Path) | (Audio, Path) | (Path, Image) | (Path, Audio)
    )
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortDef {
    pub name: String,
    pub ty: PortTy,
    pub required: bool,
}

fn port(name: &str, ty: PortTy) -> PortDef {
    PortDef { name: name.to_string(), ty, required: false }
}

/// A block's kind.
#[derive(Debug, Clone, PartialEq)]
pub enum BlockKind {
    /// A capability of the catalog, by name.
    Cap(String),
    /// A named value the run can override (`--set name=value`); params `name`, `type`, `value`.
    Param,
    /// A fixed value; param `value`.
    Constant,
    /// Runs every block downstream once per item of its `list`.
    ForEach,
    /// Passes `value` to `then` or `else` by `condition`; the other side's blocks are skipped.
    If,
    /// Compares `a` with `b` (param `op`).
    Compare,
    /// A comment on the canvas.
    Note,
}

impl BlockKind {
    pub fn slug(&self) -> String {
        match self {
            BlockKind::Cap(n) => n.clone(),
            BlockKind::Param => "control.parameter".into(),
            BlockKind::Constant => "control.constant".into(),
            BlockKind::ForEach => "control.for_each".into(),
            BlockKind::If => "control.if".into(),
            BlockKind::Compare => "control.compare".into(),
            BlockKind::Note => "control.note".into(),
        }
    }
    pub fn from_slug(s: &str) -> BlockKind {
        match s {
            "control.parameter" => BlockKind::Param,
            "control.constant" => BlockKind::Constant,
            "control.for_each" => BlockKind::ForEach,
            "control.if" => BlockKind::If,
            "control.compare" => BlockKind::Compare,
            "control.note" => BlockKind::Note,
            other => BlockKind::Cap(other.to_string()),
        }
    }
    pub fn is_control(&self) -> bool {
        !matches!(self, BlockKind::Cap(_))
    }
}

/// The control blocks the palette offers, with their English titles.
pub const CONTROL_BLOCKS: &[(&str, &str)] = &[("control.parameter", "Parameter"), ("control.constant", "Constant"), ("control.for_each", "For each"), ("control.if", "If"), ("control.compare", "Compare"), ("control.note", "Note")];

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: u32,
    pub kind: BlockKind,
    pub title: String,
    pub x: f32,
    pub y: f32,
    /// Parameter values (an object), edited inline on the block.
    pub params: Json,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: u32,
    pub out: String,
    pub to: u32,
    pub input: String,
    /// A field path picked out of the value (`data.ppl`, `items.0`), when set.
    pub pick: Option<String>,
}

/// A labelled frame drawn behind blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub title: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pipeline {
    pub name: String,
    pub description: String,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub groups: Vec<Group>,
}

/// A problem with a graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Issue {
    pub node: Option<u32>,
    pub message: String,
    /// Errors stop a run; warnings do not.
    pub error: bool,
}

/// How a parameter of a capability is typed as a port.
pub fn param_ty(cap: &str, p: &Param) -> PortTy {
    let model_names = ["model", "input", "base", "quant", "other", "output", "adapter", "with"];
    match p.ty {
        Ty::Path => {
            if p.name == "dataset" || (cap.starts_with("view.datasets.") && p.name == "path") {
                PortTy::Dataset
            } else if model_names.contains(&p.name) || (cap == "model.open" && p.name == "path") || (cap == "view.compare.with" && p.name == "path") {
                PortTy::Model
            } else {
                PortTy::Path
            }
        }
        Ty::Str => match p.name {
            "dataset" | "hub" if cap.starts_with("view.datasets.") || p.name == "dataset" => PortTy::Dataset,
            "tensor" => PortTy::Tensor,
            "models" => PortTy::Text,
            _ => PortTy::Text,
        },
        Ty::Int | Ty::Num => PortTy::Number,
        Ty::Bool => PortTy::Bool,
        Ty::List => PortTy::List,
        Ty::Any => PortTy::Any,
    }
}

/// Output ports that pass a parameter's value through (the file a block writes, the model it
/// opens): (port, parameter, type).
pub fn passthrough(cap: &Capability) -> Vec<(String, String, PortTy)> {
    let mut out = Vec::new();
    if cap.name == "model.open" {
        out.push(("model".to_string(), "path".to_string(), PortTy::Model));
    }
    if cap.name == "view.datasets.open" {
        out.push(("dataset".to_string(), "path".to_string(), PortTy::Dataset));
    }
    for p in &cap.params {
        if p.name == "output" {
            out.push(("output".to_string(), "output".to_string(), PortTy::Model));
        } else if p.name == "save_to" {
            out.push(("file".to_string(), "save_to".to_string(), if cap.name.starts_with("snapshot") { PortTy::Image } else { PortTy::Path }));
        }
    }
    out
}

/// The input that opens a block's model first: `model`, or `open_model` when the capability
/// has a parameter named model of its own.
pub fn model_port(cap: &Capability) -> &'static str {
    if cap.params.iter().any(|p| p.name == "model") {
        "open_model"
    } else {
        "model"
    }
}

/// The palette group a capability belongs to.
pub fn cap_group(name: &str) -> &'static str {
    let v = name.strip_prefix("view.").map(|r| r.split('.').next().unwrap_or("")).unwrap_or("");
    if name.starts_with("model.") || name.starts_with("hub.") || name.starts_with("kaggle.") || name.starts_with("tensors.") {
        return "Model";
    }
    if name.starts_with("pipeline.") || name.starts_with("app.") || name.starts_with("jobs.") || name.starts_with("workspace.") || name.starts_with("views.") || name.starts_with("history.") || name.starts_with("settings.") || name.starts_with("assistant.") {
        return "Control";
    }
    if name.starts_with("results.") || name.starts_with("snapshot.") {
        return "Export";
    }
    if name.starts_with("tokens.") {
        return "Control";
    }
    if name.starts_with("runner.") {
        return if name.ends_with("attention") || name.ends_with("logit_lens") { "Inspect" } else { "Run" };
    }
    match v {
        "datasets" => "Data",
        "convert" => {
            if name.ends_with("fidelity") {
                "Evaluate"
            } else {
                "Convert"
            }
        }
        "train" => {
            if name.contains(".ft_") || name.ends_with("finetune") {
                if name.ends_with("ft_export") {
                    "Export"
                } else {
                    "Fine-tune"
                }
            } else {
                "Train"
            }
        }
        "edit" => {
            if name.ends_with("export") {
                "Export"
            } else {
                "Edit"
            }
        }
        "benchmark" | "compare" | "perplexity" | "code" => "Evaluate",
        "chat" | "serve" | "generate" | "listen" | "see" | "speak" | "translate" | "encode" | "forecast" | "graph" | "recommend" | "live" | "live_net" => "Run",
        _ => "Inspect",
    }
}

/// The palette's groups, in order.
pub const GROUPS: &[&str] = &["Data", "Model", "Inspect", "Run", "Evaluate", "Convert", "Train", "Fine-tune", "Edit", "Export", "Control"];

impl Node {
    pub fn new(id: u32, kind: BlockKind, x: f32, y: f32) -> Node {
        Node { id, title: String::new(), kind, x, y, params: Json::object() }
    }
    pub fn param(&self, k: &str) -> Option<&Json> {
        self.params.get(k)
    }
    pub fn param_str(&self, k: &str) -> String {
        match self.params.get(k) {
            Some(Json::Str(s)) => s.clone(),
            Some(Json::Null) | None => String::new(),
            Some(j) => j.to_compact(),
        }
    }
    pub fn with(mut self, k: &str, v: impl Into<Json>) -> Node {
        self.params.insert(k, v.into());
        self
    }
    pub fn titled(mut self, t: &str) -> Node {
        self.title = t.to_string();
        self
    }
    /// The type a Parameter block declares.
    pub fn param_type(&self) -> PortTy {
        PortTy::from_slug(&self.param_str("type"))
    }

    /// Input and output ports, from the capability's schema (None: an unknown capability).
    pub fn ports(&self, caps: &[Capability]) -> Option<(Vec<PortDef>, Vec<PortDef>)> {
        Some(match &self.kind {
            BlockKind::Cap(name) => {
                let cap = caps.iter().find(|c| &c.name == name)?;
                let mut ins = vec![port("after", PortTy::Any)];
                if cap.needs_model && !cap.params.iter().any(|p| param_ty(name, p) == PortTy::Model && p.name != "output") {
                    ins.push(port(model_port(cap), PortTy::Model));
                }
                for p in &cap.params {
                    if p.name == "overwrite" {
                        continue;
                    }
                    ins.push(PortDef { name: p.name.to_string(), ty: param_ty(name, p), required: p.required });
                }
                let mut outs = vec![port("result", PortTy::Results)];
                for (o, _, ty) in passthrough(cap) {
                    outs.push(port(&o, ty));
                }
                if cap.output.get("properties").and_then(|p| p.get("image")).is_some() && !outs.iter().any(|o| o.ty == PortTy::Image) {
                    outs.push(port("image", PortTy::Image));
                }
                (ins, outs)
            }
            BlockKind::Param => (vec![], vec![port("value", self.param_type())]),
            BlockKind::Constant => {
                let ty = match self.params.get("value") {
                    Some(Json::Int(_) | Json::Float(_)) => PortTy::Number,
                    Some(Json::Bool(_)) => PortTy::Bool,
                    Some(Json::Array(_)) => PortTy::List,
                    Some(Json::Str(_)) => PortTy::Text,
                    _ => PortTy::Any,
                };
                (vec![], vec![port("value", ty)])
            }
            BlockKind::ForEach => (vec![port("list", PortTy::List)], vec![port("item", PortTy::Any), port("index", PortTy::Number)]),
            BlockKind::If => (vec![port("condition", PortTy::Bool), port("value", PortTy::Any)], vec![port("then", PortTy::Any), port("else", PortTy::Any)]),
            BlockKind::Compare => (vec![port("a", PortTy::Any), port("b", PortTy::Any)], vec![port("result", PortTy::Bool), port("difference", PortTy::Number)]),
            BlockKind::Note => (vec![], vec![]),
        })
    }

    /// The title the block shows (its own, or the capability's).
    pub fn display_title(&self, caps: &[Capability]) -> String {
        if !self.title.is_empty() {
            // Template titles are English in the file and translated where drawn.
            return crate::lang::tr_dyn(&self.title);
        }
        match &self.kind {
            BlockKind::Cap(n) => caps.iter().find(|c| &c.name == n).map(|c| crate::lang::tr_dyn(&c.title)).unwrap_or_else(|| n.clone()),
            k => CONTROL_BLOCKS.iter().find(|(s, _)| *s == k.slug()).map(|(_, t)| crate::lang::tr_dyn(t)).unwrap_or_default(),
        }
    }
}

impl Pipeline {
    pub fn new(name: &str) -> Pipeline {
        Pipeline { name: name.to_string(), ..Default::default() }
    }
    pub fn next_id(&self) -> u32 {
        self.nodes.iter().map(|n| n.id).max().unwrap_or(0) + 1
    }
    pub fn node(&self, id: u32) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }
    pub fn node_mut(&mut self, id: u32) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }
    /// Add a block; returns its id.
    pub fn add(&mut self, mut n: Node) -> u32 {
        let id = self.next_id();
        n.id = id;
        self.nodes.push(n);
        id
    }
    /// Add a capability block at (x, y) with parameters.
    pub fn add_cap(&mut self, name: &str, x: f32, y: f32, params: Json) -> u32 {
        let mut n = Node::new(0, BlockKind::Cap(name.to_string()), x, y);
        if let Json::Object(_) = params {
            n.params = params;
        }
        self.add(n)
    }
    pub fn connect(&mut self, from: u32, out: &str, to: u32, input: &str) {
        self.edges.retain(|e| !(e.to == to && e.input == input));
        self.edges.push(Edge { from, out: out.to_string(), to, input: input.to_string(), pick: None });
    }
    pub fn connect_pick(&mut self, from: u32, out: &str, to: u32, input: &str, pick: &str) {
        self.connect(from, out, to, input);
        if let Some(e) = self.edges.last_mut() {
            e.pick = Some(pick.to_string());
        }
    }
    pub fn remove(&mut self, ids: &[u32]) {
        self.nodes.retain(|n| !ids.contains(&n.id));
        self.edges.retain(|e| !ids.contains(&e.from) && !ids.contains(&e.to));
    }

    /// Would a wire from `from` to `to` close a loop?
    pub fn would_cycle(&self, from: u32, to: u32) -> bool {
        if from == to {
            return true;
        }
        // Is `from` reachable from `to`?
        let mut stack = vec![to];
        let mut seen = std::collections::HashSet::new();
        while let Some(n) = stack.pop() {
            if n == from {
                return true;
            }
            if seen.insert(n) {
                stack.extend(self.edges.iter().filter(|e| e.from == n).map(|e| e.to));
            }
        }
        false
    }

    /// Check a wire before it is made: ports exist, types fit, no loop. Err says why not.
    pub fn check_wire(&self, caps: &[Capability], from: u32, out: &str, to: u32, input: &str, pick: bool) -> Result<(), String> {
        let a = self.node(from).ok_or("no such block")?;
        let b = self.node(to).ok_or("no such block")?;
        let (_, outs) = a.ports(caps).ok_or("unknown capability")?;
        let (ins, _) = b.ports(caps).ok_or("unknown capability")?;
        let o = outs.iter().find(|p| p.name == out).ok_or_else(|| format!("{} has no output {out}", a.display_title(caps)))?;
        let i = ins.iter().find(|p| p.name == input).ok_or_else(|| format!("{} has no input {input}", b.display_title(caps)))?;
        if !compatible(o.ty, i.ty, pick) {
            return Err(format!("a {} cannot go into a {} input", o.ty.slug(), i.ty.slug()));
        }
        if self.would_cycle(from, to) {
            return Err("that wire would make a loop".into());
        }
        Ok(())
    }

    /// Blocks in an order where every block comes after the ones it depends on; Err when
    /// there is a cycle (with the blocks in it).
    pub fn topo_order(&self) -> Result<Vec<u32>, Vec<u32>> {
        let mut indeg: Vec<(u32, usize)> = self.nodes.iter().map(|n| (n.id, self.edges.iter().filter(|e| e.to == n.id && self.node(e.from).is_some()).count())).collect();
        let mut order = Vec::new();
        // Kahn's algorithm, picking ready blocks in their order on the canvas (top to bottom,
        // left to right) so runs are deterministic and read naturally.
        loop {
            let mut ready: Vec<u32> = indeg.iter().filter(|(_, d)| *d == 0).map(|(id, _)| *id).collect();
            if ready.is_empty() {
                break;
            }
            ready.sort_by(|a, b| {
                let (na, nb) = (self.node(*a).unwrap(), self.node(*b).unwrap());
                na.x.total_cmp(&nb.x).then(na.y.total_cmp(&nb.y)).then(a.cmp(b))
            });
            let id = ready[0];
            order.push(id);
            indeg.retain(|(i, _)| *i != id);
            for e in self.edges.iter().filter(|e| e.from == id) {
                if let Some(d) = indeg.iter_mut().find(|(i, _)| *i == e.to) {
                    d.1 -= 1;
                }
            }
        }
        if indeg.is_empty() {
            Ok(order)
        } else {
            Err(indeg.into_iter().map(|(i, _)| i).collect())
        }
    }

    /// Every block downstream of `id` (not `id` itself).
    pub fn descendants(&self, id: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut stack = vec![id];
        while let Some(n) = stack.pop() {
            for e in self.edges.iter().filter(|e| e.from == n) {
                if !out.contains(&e.to) {
                    out.push(e.to);
                    stack.push(e.to);
                }
            }
        }
        out
    }

    /// Every block `id` depends on (not `id` itself).
    pub fn ancestors(&self, id: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut stack = vec![id];
        while let Some(n) = stack.pop() {
            for e in self.edges.iter().filter(|e| e.to == n) {
                if !out.contains(&e.from) {
                    out.push(e.from);
                    stack.push(e.from);
                }
            }
        }
        out
    }

    /// Everything wrong with the graph: unknown capabilities, wires to missing ports or of the
    /// wrong type, two wires into one input, cycles, required inputs with no value.
    pub fn validate(&self, caps: &[Capability]) -> Vec<Issue> {
        let mut issues = Vec::new();
        let err = |node: Option<u32>, m: String| Issue { node, message: m, error: true };
        let mut ids = std::collections::HashSet::new();
        for n in &self.nodes {
            if !ids.insert(n.id) {
                issues.push(err(Some(n.id), format!("two blocks share the id {}", n.id)));
            }
            if n.ports(caps).is_none() {
                issues.push(err(Some(n.id), format!("unknown capability {}", n.kind.slug())));
            }
        }
        for (k, e) in self.edges.iter().enumerate() {
            let (Some(a), Some(b)) = (self.node(e.from), self.node(e.to)) else {
                issues.push(err(None, "a wire joins a block that is gone".into()));
                continue;
            };
            let (Some((_, outs)), Some((ins, _))) = (a.ports(caps), b.ports(caps)) else { continue };
            match (outs.iter().find(|p| p.name == e.out), ins.iter().find(|p| p.name == e.input)) {
                (Some(o), Some(i)) => {
                    if !compatible(o.ty, i.ty, e.pick.is_some()) {
                        issues.push(err(Some(e.to), format!("{} → {}: a {} cannot go into a {} input", e.out, e.input, o.ty.slug(), i.ty.slug())));
                    }
                }
                (None, _) => issues.push(err(Some(e.from), format!("no output port {}", e.out))),
                (_, None) => issues.push(err(Some(e.to), format!("no input port {}", e.input))),
            }
            if self.edges[..k].iter().any(|f| f.to == e.to && f.input == e.input) {
                issues.push(err(Some(e.to), format!("two wires go into {}", e.input)));
            }
        }
        if let Err(cycle) = self.topo_order() {
            for id in cycle {
                issues.push(err(Some(id), "this block is in a loop".into()));
            }
        }
        for n in &self.nodes {
            let Some((ins, _)) = n.ports(caps) else { continue };
            for p in ins.iter().filter(|p| p.required) {
                let wired = self.edges.iter().any(|e| e.to == n.id && e.input == p.name);
                if !wired && n.param(&p.name).is_none_or(|v| v.is_null() || v.as_str() == Some("")) {
                    issues.push(Issue { node: Some(n.id), message: format!("{} needs a value", p.name), error: false });
                }
            }
        }
        issues
    }

    // ----- JSON (.mdpipe) -------------------------------------------------------------------

    pub fn to_json(&self) -> Json {
        let nodes: Vec<Json> = self
            .nodes
            .iter()
            .map(|n| {
                let mut j = obj! { "id" => n.id, "block" => n.kind.slug(), "x" => n.x as f64, "y" => n.y as f64, "params" => n.params.clone() };
                if !n.title.is_empty() {
                    j.insert("title", n.title.clone());
                }
                j
            })
            .collect();
        let edges: Vec<Json> = self
            .edges
            .iter()
            .map(|e| {
                let mut j = obj! { "from" => e.from, "out" => e.out.clone(), "to" => e.to, "in" => e.input.clone() };
                if let Some(p) = &e.pick {
                    j.insert("pick", p.clone());
                }
                j
            })
            .collect();
        let groups: Vec<Json> = self.groups.iter().map(|g| obj! { "title" => g.title.clone(), "x" => g.x as f64, "y" => g.y as f64, "w" => g.w as f64, "h" => g.h as f64 }).collect();
        obj! { "format" => "modeldive-pipeline", "version" => FORMAT_VERSION, "name" => self.name.clone(), "description" => self.description.clone(), "nodes" => Json::Array(nodes), "edges" => Json::Array(edges), "groups" => Json::Array(groups) }
    }

    pub fn from_json(j: &Json) -> Result<Pipeline, String> {
        if j.get("format").and_then(Json::as_str).is_some_and(|f| f != "modeldive-pipeline") {
            return Err("not a ModelDive pipeline".into());
        }
        let v = j.get("version").and_then(Json::as_i64).unwrap_or(1);
        if v > FORMAT_VERSION as i64 {
            return Err(format!("this pipeline is format {v}; this app reads up to {FORMAT_VERSION}"));
        }
        let f = |o: &Json, k: &str| o.get(k).and_then(Json::as_f64).unwrap_or(0.0) as f32;
        let s = |o: &Json, k: &str| o.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let mut p = Pipeline { name: s(j, "name"), description: s(j, "description"), ..Default::default() };
        for n in j.get("nodes").and_then(Json::as_array).unwrap_or(&[]) {
            let id = n.get("id").and_then(Json::as_i64).ok_or("a block has no id")? as u32;
            let params = match n.get("params") {
                Some(o @ Json::Object(_)) => o.clone(),
                _ => Json::object(),
            };
            p.nodes.push(Node { id, kind: BlockKind::from_slug(&s(n, "block")), title: s(n, "title"), x: f(n, "x"), y: f(n, "y"), params });
        }
        for e in j.get("edges").and_then(Json::as_array).unwrap_or(&[]) {
            let id = |k: &str| e.get(k).and_then(Json::as_i64).map(|v| v as u32).ok_or("a wire has no end");
            p.edges.push(Edge { from: id("from")?, out: s(e, "out"), to: id("to")?, input: s(e, "in"), pick: e.get("pick").and_then(Json::as_str).map(String::from) });
        }
        for g in j.get("groups").and_then(Json::as_array).unwrap_or(&[]) {
            p.groups.push(Group { title: s(g, "title"), x: f(g, "x"), y: f(g, "y"), w: f(g, "w"), h: f(g, "h") });
        }
        Ok(p)
    }

    pub fn load(path: &std::path::Path) -> Result<Pipeline, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Pipeline::from_json(&Json::parse(&text).map_err(|e| e.to_string())?)
    }

    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        std::fs::write(path, self.to_json().to_pretty()).map_err(|e| e.to_string())
    }

    /// Lay blocks out left to right by depth (for pipelines built without positions), wrapping
    /// to a new band every three columns so long chains stay readable on a narrow canvas.
    pub fn auto_layout(&mut self) {
        let Ok(order) = self.topo_order() else { return };
        let mut depth: std::collections::HashMap<u32, usize> = Default::default();
        for id in &order {
            let d = self.edges.iter().filter(|e| e.to == *id).filter_map(|e| depth.get(&e.from)).max().map(|d| d + 1).unwrap_or(0);
            depth.insert(*id, d);
        }
        const COLS: usize = 3;
        let mut rows: std::collections::HashMap<usize, usize> = Default::default();
        for id in &order {
            *rows.entry(depth[id]).or_insert(0) += 1;
        }
        let max_d = depth.values().copied().max().unwrap_or(0);
        // Each band is as tall as its fullest column.
        let mut band_top = vec![40.0f32];
        for b in 0..=max_d / COLS {
            let tallest = (b * COLS..(b + 1) * COLS).map(|d| rows.get(&d).copied().unwrap_or(0)).max().unwrap_or(1).max(1);
            band_top.push(band_top[b] + tallest as f32 * 150.0 + 30.0);
        }
        let mut used: std::collections::HashMap<usize, usize> = Default::default();
        for id in order {
            let d = depth[&id];
            let r = used.entry(d).or_insert(0);
            if let Some(n) = self.node_mut(id) {
                n.x = 40.0 + (d % COLS) as f32 * 250.0;
                n.y = band_top[d / COLS] + *r as f32 * 150.0;
            }
            *r += 1;
        }
    }
}

/// Where saved pipelines live: `<settings>/pipelines/`.
pub fn folder() -> std::path::PathBuf {
    crate::settings::dir().join("pipelines")
}

/// Saved pipelines (name, path), newest first.
pub fn saved() -> Vec<(String, std::path::PathBuf)> {
    let mut out: Vec<(std::time::SystemTime, String, std::path::PathBuf)> = std::fs::read_dir(folder())
        .map(|d| {
            d.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "mdpipe"))
                .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.path().file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(), e.path()))
                .collect()
        })
        .unwrap_or_default();
    out.sort_by_key(|x| std::cmp::Reverse(x.0));
    out.into_iter().map(|(_, n, p)| (n, p)).collect()
}

/// Pick a field out of a value by a dotted path (`data.ppl`, `items.0.name`).
pub fn pick(v: &Json, path: &str) -> Json {
    let mut cur = v;
    for part in path.split('.').filter(|p| !p.is_empty()) {
        let next = match cur {
            Json::Array(a) => part.parse::<usize>().ok().and_then(|i| a.get(i)),
            _ => cur.get(part),
        };
        match next {
            Some(n) => cur = n,
            None => return Json::Null,
        }
    }
    cur.clone()
}

/// The palette's and templates' English names, listed for the translation check (shown with
/// `tr_dyn`).
#[allow(dead_code)]
fn names_for_translation() -> [&'static str; 21] {
    use crate::lang::mark;
    [
        mark("Data"), mark("Model"), mark("Inspect"), mark("Run"), mark("Evaluate"), mark("Convert"), mark("Train"), mark("Fine-tune"), mark("Edit"), mark("Export"), mark("Control"),
        mark("Parameter"), mark("Constant"), mark("For each"), mark("If"), mark("Compare"), mark("Note"),
        mark("Quantise → measure fidelity → benchmark"), mark("Fine-tune LoRA → evaluate → merge → export GGUF"), mark("Find a direction → edit → compare"), mark("Dataset → train classifier → confusion matrix"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn caps() -> Vec<Capability> {
        crate::catalog::standard()
    }

    #[test]
    fn wires_are_typed_and_loops_refused() {
        let caps = caps();
        let mut p = Pipeline::new("t");
        let open = p.add_cap("model.open", 0.0, 0.0, obj! { "path" => "/m" });
        let q = p.add_cap("view.convert.quantize", 300.0, 0.0, obj! { "output" => "/o.gguf", "preset" => "Q4_K_M" });
        let f = p.add_cap("view.convert.fidelity", 600.0, 0.0, Json::object());
        // model → input (model → model), output (model) → quant (model).
        assert!(p.check_wire(&caps, open, "model", q, "input", false).is_ok());
        p.connect(open, "model", q, "input");
        assert!(p.check_wire(&caps, q, "output", f, "quant", false).is_ok());
        p.connect(q, "output", f, "quant");
        // A result is not a model unless a field is picked.
        assert!(p.check_wire(&caps, q, "result", f, "base", false).is_err());
        assert!(p.check_wire(&caps, q, "result", f, "base", true).is_ok());
        // Number into a number input fine; bool into a model input refused.
        let c = p.add(Node::new(0, BlockKind::Compare, 0.0, 300.0));
        assert!(p.check_wire(&caps, c, "result", f, "base", false).is_err());
        assert!(p.check_wire(&caps, c, "difference", f, "chunks", false).is_ok());
        // Loops.
        assert!(p.check_wire(&caps, f, "result", open, "after", false).unwrap_err().contains("loop"));
        assert!(p.validate(&caps).iter().all(|i| !i.error), "{:?}", p.validate(&caps));
        p.edges.push(Edge { from: f, out: "result".into(), to: open, input: "after".into(), pick: None });
        let issues = p.validate(&caps);
        assert!(issues.iter().any(|i| i.error && i.message.contains("loop")));
        assert!(p.topo_order().is_err());
        // Wrong type and unknown capability are reported.
        let mut p2 = Pipeline::new("t2");
        let a = p2.add(Node::new(0, BlockKind::Compare, 0.0, 0.0));
        let b = p2.add_cap("view.convert.fidelity", 0.0, 0.0, Json::object());
        p2.edges.push(Edge { from: a, out: "result".into(), to: b, input: "base".into(), pick: None });
        p2.add_cap("no.such.thing", 0.0, 0.0, Json::object());
        let issues = p2.validate(&caps);
        assert!(issues.iter().any(|i| i.error && i.message.contains("cannot go into")));
        assert!(issues.iter().any(|i| i.error && i.message.contains("unknown capability")));
    }

    #[test]
    fn json_round_trip_and_picks() {
        let mut p = Pipeline::new("r");
        let a = p.add(Node::new(0, BlockKind::Param, 1.0, 2.0).with("name", "model").with("type", "model").with("value", "/x").titled("Model"));
        let b = p.add_cap("view.convert.fidelity", 3.0, 4.0, obj! { "ctx" => 64 });
        p.connect_pick(a, "value", b, "base", "");
        p.groups.push(Group { title: "g".into(), x: 0.0, y: 0.0, w: 10.0, h: 10.0 });
        let back = Pipeline::from_json(&Json::parse(&p.to_json().to_pretty()).unwrap()).unwrap();
        assert_eq!(back, p);
        let v = obj! { "data" => obj! { "items" => Json::Array(vec![obj! { "ppl" => 3.5 }]) } };
        assert_eq!(pick(&v, "data.items.0.ppl"), Json::from(3.5));
        assert_eq!(pick(&v, "data.nope"), Json::Null);
        assert!(Pipeline::from_json(&obj! { "format" => "x" }).is_err());
        assert!(Pipeline::from_json(&obj! { "version" => 99 }).is_err());
    }

    #[test]
    fn every_capability_is_a_block_with_ports() {
        let caps = caps();
        for c in &caps {
            let n = Node::new(1, BlockKind::Cap(c.name.clone()), 0.0, 0.0);
            let (ins, outs) = n.ports(&caps).expect("ports");
            assert!(!outs.is_empty() && !ins.is_empty(), "{}", c.name);
            assert!(GROUPS.contains(&cap_group(&c.name)), "{}", c.name);
        }
    }
}
