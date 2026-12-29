//! Loading graph neural networks: PyTorch Geometric state dicts, whole pickled models
//! (`torch.save(model)`: the `torch_geometric.nn` classes and their settings are read from the
//! pickle, nothing is run), TorchScript archives (`torch.jit.trace` / `script`: module classes
//! from the archive, the call order and activations from the recorded `forward` code) and ONNX
//! exports (run by the graph interpreter).
//!
//! What a file cannot say (whether a plain state dict's model pools, which activation its
//! `forward` applies) comes from a sidecar `<stem>.gnn.json` / `gnn.json` when present
//! (`{"task": "node|graph|link", "act": "relu", "pool": "mean|max|add", "aggr": "max",
//! "dataset": "cora"}`), else from the usual PyG conventions: ReLU between layers, none after
//! the last message-passing layer of a node classifier, a pooling before the first linear
//! layer of a graph classifier.

use std::path::Path;

use crate::gnn::{Act, Aggr, Gnn, Lin, Lstm, Pool, Step, Task};
use modeldive_core::{bail, Error, Json, Result, Source};

/// A module: its dotted path, class (last component, "GCNConv"), full class and settings.
#[derive(Debug, Clone)]
struct Module {
    path: String,
    class: String,
    settings: Json,
}

struct Ctx<'a> {
    src: &'a dyn Source,
    modules: Vec<Module>,
    side: Json,
    notes: Vec<String>,
    /// A BasicGNN / MLP was read: its activations are known, none are inferred.
    explicit: std::cell::Cell<bool>,
}

impl Ctx<'_> {
    fn has(&self, name: &str) -> bool {
        self.src.tensors().iter().any(|t| t.name == name)
    }
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.src.tensors().iter().find(|t| t.name == name).map(|t| t.shape.iter().map(|&d| d as usize).collect())
    }
    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.src.read(name)?.data)
    }
    fn opt(&self, name: &str) -> Result<Option<Vec<f32>>> {
        if self.has(name) {
            Ok(Some(self.vec(name)?))
        } else {
            Ok(None)
        }
    }
    fn lin(&self, p: &str) -> Result<Lin> {
        let wn = format!("{p}.weight");
        let shape = self.shape(&wn).ok_or_else(|| Error::new(format!("no {wn}")))?;
        if shape.len() != 2 {
            bail!("{wn}: expected a matrix, found shape {shape:?}");
        }
        Ok(Lin { w: self.vec(&wn)?, out: shape[0], inp: shape[1], b: self.opt(&format!("{p}.bias"))? })
    }
    fn opt_lin(&self, p: &str) -> Result<Option<Lin>> {
        if self.has(&format!("{p}.weight")) {
            Ok(Some(self.lin(p)?))
        } else {
            Ok(None)
        }
    }
    fn module(&self, path: &str) -> Option<&Module> {
        self.modules.iter().find(|m| m.path == path)
    }
    /// Direct children of a module, in registration order: from the module list when known, else
    /// from the tensor names (state dicts keep registration order).
    fn children(&self, path: &str) -> Vec<String> {
        let pre = if path.is_empty() { String::new() } else { format!("{path}.") };
        let mut out: Vec<String> = Vec::new();
        let names: Vec<String> = if self.modules.is_empty() { self.src.tensors().iter().map(|t| t.name.clone()).collect() } else { self.modules.iter().map(|m| format!("{}.", m.path)).collect() };
        for n in names {
            let Some(rest) = n.strip_prefix(&pre) else { continue };
            let Some((head, tail)) = rest.split_once('.') else { continue };
            if head.is_empty() || (self.modules.is_empty() && tail.is_empty()) {
                continue;
            }
            let child = format!("{pre}{head}");
            if !out.contains(&child) {
                out.push(child);
            }
        }
        out
    }
    fn setting(&self, path: &str, key: &str) -> Option<Json> {
        self.module(path).and_then(|m| m.settings.get(key).cloned()).or_else(|| self.side.get("layers").and_then(|l| l.get(path)).and_then(|l| l.get(key)).cloned())
    }
    fn flag(&self, path: &str, key: &str, default: bool) -> bool {
        self.setting(path, key).and_then(|j| j.as_bool()).unwrap_or(default)
    }
    /// A module's class: recorded, or recognised from its tensor names.
    fn class_of(&self, path: &str) -> String {
        if let Some(m) = self.module(path) {
            return m.class.clone();
        }
        let has = |s: &str| self.has(&format!("{path}.{s}"));
        let any = |s: &str| self.src.tensors().iter().any(|t| t.name.starts_with(&format!("{path}.{s}")));
        if has("att_src") {
            "GATConv".into()
        } else if has("att") && any("lin_l.") {
            "GATv2Conv".into()
        } else if any("lin_l.") {
            "SAGEConv".into()
        } else if any("nn.") && has("eps") {
            if any("lin.") { "GINEConv".into() } else { "GINConv".into() }
        } else if has("lin.weight") && has("bias") && !any("lin.bias") {
            "GCNConv".into()
        } else if has("running_mean") {
            "BatchNorm1d".into()
        } else if any("module.running_mean") {
            "BatchNorm".into()
        } else if any("lins.") {
            "MLP".into()
        } else if any("convs.") {
            "GCN".into()
        } else if has("weight") && self.shape(&format!("{path}.weight")).is_some_and(|s| s.len() == 2) {
            "Linear".into()
        } else if has("weight") && has("bias") {
            "LayerNorm".into()
        } else {
            "Sequential".into()
        }
    }
}

fn leaf(class: &str) -> String {
    class.rsplit('.').next().unwrap_or(class).to_string()
}

fn is_conv_class(c: &str) -> bool {
    matches!(c, "GCNConv" | "SAGEConv" | "GATConv" | "GATv2Conv" | "GINConv" | "GINEConv")
}

/// A sidecar settings file beside the model.
fn sidecar(path: &Path) -> Json {
    let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().map(Path::to_path_buf).unwrap_or_default() };
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = stem.trim_end_matches("_full").trim_end_matches("_ts").trim_end_matches("_state").to_string();
    for name in [format!("{stem}.gnn.json"), "gnn.json".into()] {
        if let Ok(t) = std::fs::read_to_string(dir.join(name)) {
            if let Ok(j) = Json::parse(&t) {
                return j;
            }
        }
    }
    Json::object()
}

/// Whether a `<stem>.gnn.json` beside the file says that it is a graph network. Weight names alone
/// (`conv1.nn.0.weight`) do not always tell.
pub fn said_beside(path: &Path) -> bool {
    path.is_file() && path.with_extension("gnn.json").is_file() && sidecar(path).get("task").and_then(Json::as_str).is_some()
}

/// Open a GNN file.
pub fn open(path: &Path) -> Result<Gnn> {
    let src = modeldive_core::open(path)?;
    let side = sidecar(path);
    if src.format().contains("onnx") {
        return open_onnx(path, src.as_ref(), &side);
    }
    let meta = src.metadata();
    let mut modules = Vec::new();
    let mut origin = "PyG state dict";
    let mut class_name = String::new();
    let mut code_order: Option<Vec<String>> = None;
    if let Some(list) = meta.get("modules").and_then(Json::as_array) {
        origin = "pickled torch_geometric model";
        for m in list {
            let path = m.get("path").and_then(Json::as_str).unwrap_or("").to_string();
            let full = m.get("class").and_then(Json::as_str).unwrap_or("").to_string();
            if path.is_empty() {
                class_name = full.clone();
            }
            modules.push(Module { path, class: leaf(&full), settings: m.get("settings").cloned().unwrap_or_else(Json::object) });
        }
    } else if let Some(tree) = meta.get("torchscript_modules") {
        origin = "TorchScript";
        class_name = tree.get("__class__").and_then(Json::as_str).unwrap_or("").to_string();
        script_modules(tree, "", &mut modules);
        let code = meta.get("torchscript_code");
        code_order = code.and_then(|c| c.get("__torch__.py")).and_then(Json::as_str).map(forward_calls);
    } else if let Some(c) = meta.get("model_class").and_then(Json::as_str) {
        class_name = c.to_string();
    }
    let mut cx = Ctx { src: src.as_ref(), modules, side: side.clone(), notes: Vec::new(), explicit: std::cell::Cell::new(false) };
    let top_class = leaf(&class_name);
    let (mut steps, mut names) = (Vec::new(), Vec::new());
    let basic = (is_basic(&top_class) || cx.modules.is_empty()) && cx.children("").iter().any(|c| c == "convs");
    if basic {
        basic_gnn(&cx, "", &mut steps, &mut names)?;
    } else if let Some(order) = code_order.filter(|o| !o.is_empty()) {
        for call in order {
            if let Some(a) = call.strip_prefix("act:") {
                steps.push(Step::Act(Act::from_name(a).unwrap_or(Act::Relu)));
                names.push(a.to_string());
            } else if let Some(p) = call.strip_prefix("pool:") {
                steps.push(Step::Pool(Pool::from_name(p).unwrap_or(Pool::Mean)));
                names.push(format!("global_{p}_pool"));
            } else {
                module_steps(&cx, &call, &mut steps, &mut names)?;
            }
        }
    } else {
        let kids = cx.children("");
        let explicit_acts = kids.iter().any(|k| Act::from_class(&cx.class_of(k), &Json::object()).is_some());
        for k in &kids {
            module_steps(&cx, k, &mut steps, &mut names)?;
        }
        if !explicit_acts && !cx.explicit.get() {
            insert_acts(&mut steps, &mut names, &side);
        }
    }
    if steps.is_empty() {
        bail!("no torch_geometric layers found (expected GCNConv / SAGEConv / GATConv / GATv2Conv / GINConv / GINEConv weights)");
    }
    // Task: pooling present → graph; the sidecar or file name can say link prediction.
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let mut task = match side.get("task").and_then(Json::as_str) {
        Some("graph") => Task::Graph,
        Some("link") => Task::Link,
        Some(_) => Task::Node,
        None if lower.contains("link") => Task::Link,
        None => Task::Node,
    };
    let pooled = steps.iter().any(|s| matches!(s, Step::Pool(_)));
    let after_conv_linear = {
        let last_conv = steps.iter().rposition(Step::is_conv);
        last_conv.is_some_and(|lc| steps[lc..].iter().any(|s| matches!(s, Step::Linear(_))))
    };
    if !pooled && (task == Task::Graph || (side.get("task").is_none() && after_conv_linear && (lower.contains("mutag") || lower.contains("graph") || lower.contains("mol")))) {
        task = Task::Graph;
        let pool = side.get("pool").and_then(Json::as_str).and_then(Pool::from_name).unwrap_or(Pool::Mean);
        let at = steps.iter().rposition(Step::is_conv).map_or(0, |i| i + 1);
        // After the activation that follows the last layer, before the head.
        let at = at + steps[at..].iter().take_while(|s| matches!(s, Step::Act(_))).count();
        steps.insert(at, Step::Pool(pool));
        names.insert(at, format!("global_{}_pool", pool.name()));
        cx.notes.push(format!("pooling ({}) assumed before the head", pool.name()));
    } else if pooled {
        task = Task::Graph;
    }
    let in_features = first_width(&steps);
    let edge_features = steps.iter().find_map(|s| match s {
        Step::Gin { lin_edge: Some(l), .. } => Some(l.inp),
        Step::Gat { lin_edge: Some(l), .. } | Step::Gatv2 { lin_edge: Some(l), .. } => Some(l.inp),
        _ => None,
    });
    let gnn_edge = steps.iter().any(|s| matches!(s, Step::Gin { edge: true, .. }));
    let mut w = in_features;
    for s in &steps {
        w = s.out_width(w);
    }
    let dataset = side.get("dataset").and_then(Json::as_str).map(str::to_string).or_else(|| crate::gnn_data::fitting(in_features, edge_features.unwrap_or(0)).map(str::to_string));
    Ok(Gnn {
        steps,
        names,
        task,
        in_features,
        edge_features: edge_features.unwrap_or(if gnn_edge { in_features } else { 0 }),
        classes: w,
        origin: origin.into(),
        class_name,
        dataset,
        notes: cx.notes,
        onnx: None,
    })
}

fn first_width(steps: &[Step]) -> usize {
    for s in steps {
        let w = match s {
            Step::Gcn { lin, .. } => lin.inp,
            Step::Sage { lin_l, lin_r, project, lstm, .. } => project.as_ref().map(|p| p.inp).or(lin_r.as_ref().map(|l| l.inp)).or(lstm.as_ref().map(|l| l.inp)).unwrap_or(lin_l.inp),
            Step::Gat { lin, .. } => lin.inp,
            Step::Gatv2 { lin_l, .. } => lin_l.inp,
            Step::Gin { mlp, .. } => first_width(mlp),
            Step::Linear(l) => l.inp,
            _ => 0,
        };
        if w > 0 {
            return w;
        }
    }
    0
}

/// ReLU (or the sidecar's `act`) after every message-passing layer and between head layers, except
/// after the very last step.
fn insert_acts(steps: &mut Vec<Step>, names: &mut Vec<String>, side: &Json) {
    let act = side.get("act").and_then(Json::as_str).and_then(Act::from_name).unwrap_or(Act::Relu);
    let mut i = 0;
    while i + 1 < steps.len() {
        let next_act = matches!(steps[i + 1], Step::Act(_));
        let after_conv = steps[i].is_conv();
        let between_linears = matches!(steps[i], Step::Linear(_)) && matches!(steps[i + 1], Step::Linear(_));
        if !next_act && (after_conv || between_linears) {
            steps.insert(i + 1, Step::Act(act));
            names.insert(i + 1, act.name().to_string());
            i += 1;
        }
        i += 1;
    }
}

fn script_modules(tree: &Json, path: &str, out: &mut Vec<Module>) {
    let class = tree.get("__class__").and_then(Json::as_str).unwrap_or("");
    let mut settings = Json::object();
    if let Some(o) = tree.as_object() {
        for (k, v) in o {
            if v.get("__class__").is_none() && !k.starts_with('_') && k != "training" {
                settings.insert(k.as_str(), v.clone());
            }
        }
    }
    out.push(Module { path: path.to_string(), class: leaf(class), settings });
    if let Some(o) = tree.as_object() {
        for (k, v) in o {
            if v.get("__class__").is_some() {
                script_modules(v, &if path.is_empty() { k.clone() } else { format!("{path}.{k}") }, out);
            }
        }
    }
}

/// The calls of a TorchScript top-level `forward`, in order: child modules (`conv1`), activations
/// (`act:relu`) and global pooling (`pool:mean`) recognised in the recorded code.
fn forward_calls(code: &str) -> Vec<String> {
    let Some(start) = code.find("def forward(") else { return Vec::new() };
    let body = &code[start..];
    // `conv1 = self.conv1` aliases.
    let mut alias = std::collections::HashMap::new();
    for line in body.lines() {
        let t = line.trim();
        if let Some((lhs, rhs)) = t.split_once(" = self.") {
            if !rhs.contains('(') {
                alias.insert(lhs.trim().to_string(), rhs.trim().to_string());
            }
        }
    }
    let mut out = Vec::new();
    for line in body.lines().skip(1) {
        let t = line.trim();
        if t.starts_with("def ") {
            break;
        }
        let mut found: Vec<(usize, String)> = Vec::new();
        let mut at = 0;
        while let Some(p) = t[at..].find(").forward(") {
            let end = at + p;
            let open = t[..end].rfind('(').unwrap_or(0);
            let name = &t[open + 1..end];
            if let Some(real) = alias.get(name) {
                found.push((end, real.clone()));
            }
            at = end + 10;
        }
        for (pat, a) in [("torch.relu(", "relu"), ("torch.elu(", "elu"), ("torch.tanh(", "tanh"), ("torch.sigmoid(", "sigmoid"), ("torch.leaky_relu(", "leaky_relu"), ("torch.gelu(", "gelu"), ("torch.silu(", "silu")] {
            if let Some(p) = t.find(pat) {
                // An activation wraps what follows it: it applies after the calls inside it.
                found.push((usize::MAX - 1000 + p, format!("act:{a}")));
            }
        }
        if t.contains("scatter_reduce") || t.contains("index_add") || t.contains("scatter_add") {
            let how = if t.contains("\"amax\"") || t.contains("\"max\"") { "max" } else if t.contains("\"mean\"") { "mean" } else { "add" };
            found.push((usize::MAX, format!("pool:{how}")));
        }
        found.sort_by_key(|f| f.0);
        out.extend(found.into_iter().map(|f| f.1));
    }
    // Several pooling lines (mean = sum / count) collapse into one.
    out.dedup_by(|a, b| a.starts_with("pool:") && b.starts_with("pool:"));
    out
}

/// PyG's `BasicGNN` models (`torch_geometric.nn.models.GCN`, `GraphSAGE`, `GAT`, `GIN`):
/// conv → (norm) → act between layers, none after the last; `lin` only with jumping knowledge.
fn is_basic(class: &str) -> bool {
    matches!(class, "GCN" | "GraphSAGE" | "GAT" | "GIN" | "PNA" | "EdgeCNN")
}

fn basic_gnn(cx: &Ctx, p: &str, steps: &mut Vec<Step>, names: &mut Vec<String>) -> Result<()> {
    cx.explicit.set(true);
    let j = |s: &str| if p.is_empty() { s.to_string() } else { format!("{p}.{s}") };
    let convs = cx.children(&j("convs"));
    let act = cx.module(&j("act")).and_then(|m| Act::from_class(&m.class, &m.settings)).unwrap_or(Act::Relu);
    let act_first = cx.flag(p, "act_first", false);
    if cx.setting(p, "jk_mode").is_some_and(|j| !matches!(j, Json::Null)) {
        bail!("BasicGNN with jumping knowledge (jk) is not supported yet");
    }
    let norms = cx.children(&j("norms"));
    for (i, c) in convs.iter().enumerate() {
        module_steps(cx, c, steps, names)?;
        if i + 1 < convs.len() {
            let push_norm = |steps: &mut Vec<Step>, names: &mut Vec<String>| -> Result<()> {
                if let Some(n) = norms.get(i) {
                    module_steps(cx, n, steps, names)?;
                }
                Ok(())
            };
            if act_first {
                steps.push(Step::Act(act));
                names.push(act.name().into());
                push_norm(steps, names)?;
            } else {
                push_norm(steps, names)?;
                steps.push(Step::Act(act));
                names.push(act.name().into());
            }
        }
    }
    Ok(())
}

/// PyG's `MLP`: lin → (act) → norm → (act) for all but the last lin (`plain_last`).
fn pyg_mlp(cx: &Ctx, p: &str, steps: &mut Vec<Step>, names: &mut Vec<String>) -> Result<()> {
    let lins = cx.children(&format!("{p}.lins"));
    let norms = cx.children(&format!("{p}.norms"));
    let act = cx.module(&format!("{p}.act")).and_then(|m| Act::from_class(&m.class, &m.settings)).unwrap_or(Act::Relu);
    let act_first = cx.flag(p, "act_first", false);
    let plain_last = cx.flag(p, "plain_last", true);
    for (i, l) in lins.iter().enumerate() {
        steps.push(Step::Linear(cx.lin(l)?));
        names.push(l.clone());
        if i + 1 < lins.len() || !plain_last {
            if act_first {
                steps.push(Step::Act(act));
                names.push(act.name().into());
            }
            if let Some(n) = norms.get(i) {
                module_steps(cx, n, steps, names)?;
            }
            if !act_first {
                steps.push(Step::Act(act));
                names.push(act.name().into());
            }
        }
    }
    Ok(())
}

fn lstm(cx: &Ctx, p: &str) -> Result<Lstm> {
    let ih = cx.shape(&format!("{p}.weight_ih_l0")).ok_or_else(|| Error::new(format!("no {p}.weight_ih_l0")))?;
    let hidden = ih[0] / 4;
    let mut b = cx.opt(&format!("{p}.bias_ih_l0"))?.unwrap_or_else(|| vec![0.0; 4 * hidden]);
    if let Some(bh) = cx.opt(&format!("{p}.bias_hh_l0"))? {
        for (a, c) in b.iter_mut().zip(bh) {
            *a += c;
        }
    }
    if cx.has(&format!("{p}.weight_ih_l1")) {
        bail!("{p}: multi-layer LSTM aggregators are not supported");
    }
    Ok(Lstm { w_ih: cx.vec(&format!("{p}.weight_ih_l0"))?, w_hh: cx.vec(&format!("{p}.weight_hh_l0"))?, b, hidden, inp: ih[1] })
}

fn heads_of(cx: &Ctx, p: &str, att: &str) -> Result<(usize, usize)> {
    let s = cx.shape(&format!("{p}.{att}")).ok_or_else(|| Error::new(format!("no {p}.{att}")))?;
    Ok(match s.len() {
        3 => (s[1], s[2]),
        2 => (s[0], s[1]),
        _ => (1, s.iter().product()),
    })
}

fn concat_of(cx: &Ctx, p: &str, heads: usize, ch: usize) -> bool {
    if let Some(b) = cx.setting(p, "concat").and_then(|j| j.as_bool()) {
        return b;
    }
    match cx.shape(&format!("{p}.bias")) {
        Some(s) if heads > 1 => s.iter().product::<usize>() == heads * ch,
        _ => true,
    }
}

/// The steps one module contributes.
fn module_steps(cx: &Ctx, p: &str, steps: &mut Vec<Step>, names: &mut Vec<String>) -> Result<()> {
    let class = cx.class_of(p);
    let settings = cx.module(p).map(|m| m.settings.clone()).or_else(|| cx.side.get("layers").and_then(|l| l.get(p)).cloned()).unwrap_or_else(Json::object);
    let slope = settings.get("negative_slope").and_then(Json::as_f64).unwrap_or(0.2) as f32;
    let step = match class.as_str() {
        "GCNConv" => Step::Gcn {
            lin: cx.lin(&format!("{p}.lin"))?,
            bias: cx.opt(&format!("{p}.bias"))?,
            self_loops: cx.flag(p, "add_self_loops", true),
            normalize: cx.flag(p, "normalize", true),
            improved: cx.flag(p, "improved", false),
        },
        "SAGEConv" => {
            let aggr_class = cx.module(&format!("{p}.aggr_module")).map(|m| m.class.clone()).unwrap_or_default();
            let aggr = settings
                .get("aggr")
                .and_then(Json::as_str)
                .and_then(Aggr::from_name)
                .or(match aggr_class.as_str() {
                    "MaxAggregation" => Some(Aggr::Max),
                    "SumAggregation" => Some(Aggr::Sum),
                    "LSTMAggregation" => Some(Aggr::Lstm),
                    "MeanAggregation" => Some(Aggr::Mean),
                    _ => None,
                })
                .or_else(|| cx.side.get("aggr").and_then(Json::as_str).and_then(Aggr::from_name))
                .unwrap_or(if cx.has(&format!("{p}.aggr_module.lstm.weight_ih_l0")) { Aggr::Lstm } else { Aggr::Mean });
            let lstm = if aggr == Aggr::Lstm { Some(lstm(cx, &format!("{p}.aggr_module.lstm"))?) } else { None };
            Step::Sage {
                lin_l: cx.lin(&format!("{p}.lin_l"))?,
                lin_r: cx.opt_lin(&format!("{p}.lin_r"))?,
                aggr,
                normalize: cx.flag(p, "normalize", false),
                project: cx.opt_lin(&format!("{p}.lin"))?,
                lstm,
            }
        }
        "GATConv" => {
            let (heads, ch) = heads_of(cx, p, "att_src")?;
            let lin = match cx.opt_lin(&format!("{p}.lin"))? {
                Some(l) => l,
                None => cx.lin(&format!("{p}.lin_src"))?,
            };
            Step::Gat {
                lin,
                att_src: cx.vec(&format!("{p}.att_src"))?,
                att_dst: cx.vec(&format!("{p}.att_dst"))?,
                heads,
                ch,
                concat: concat_of(cx, p, heads, ch),
                slope,
                self_loops: cx.flag(p, "add_self_loops", true),
                bias: cx.opt(&format!("{p}.bias"))?,
                lin_edge: cx.opt_lin(&format!("{p}.lin_edge"))?,
                att_edge: cx.opt(&format!("{p}.att_edge"))?.unwrap_or_default(),
                res: cx.opt_lin(&format!("{p}.res"))?,
            }
        }
        "GATv2Conv" => {
            let (heads, ch) = heads_of(cx, p, "att")?;
            let lin_l = cx.lin(&format!("{p}.lin_l"))?;
            let lin_r = match cx.opt_lin(&format!("{p}.lin_r"))? {
                Some(l) => l,
                None => lin_l.clone(),
            };
            Step::Gatv2 {
                lin_l,
                lin_r,
                att: cx.vec(&format!("{p}.att"))?,
                heads,
                ch,
                concat: concat_of(cx, p, heads, ch),
                slope,
                self_loops: cx.flag(p, "add_self_loops", true),
                bias: cx.opt(&format!("{p}.bias"))?,
                lin_edge: cx.opt_lin(&format!("{p}.lin_edge"))?,
                res: cx.opt_lin(&format!("{p}.res"))?,
            }
        }
        "GINConv" | "GINEConv" => {
            let mut mlp = Vec::new();
            let mut mn = Vec::new();
            module_steps(cx, &format!("{p}.nn"), &mut mlp, &mut mn)?;
            let eps = cx.opt(&format!("{p}.eps"))?.and_then(|v| v.first().copied()).or_else(|| settings.get("initial_eps").and_then(Json::as_f64).map(|v| v as f32)).unwrap_or(0.0);
            Step::Gin { mlp, eps, edge: class == "GINEConv", lin_edge: if class == "GINEConv" { cx.opt_lin(&format!("{p}.lin"))? } else { None } }
        }
        "Linear" | "LazyLinear" => Step::Linear(cx.lin(p)?),
        "BatchNorm1d" => Step::Norm {
            mean: cx.vec(&format!("{p}.running_mean"))?,
            var: cx.vec(&format!("{p}.running_var"))?,
            w: cx.opt(&format!("{p}.weight"))?.unwrap_or_else(|| vec![1.0; cx.shape(&format!("{p}.running_mean")).map_or(0, |s| s[0])]),
            b: cx.opt(&format!("{p}.bias"))?.unwrap_or_else(|| vec![0.0; cx.shape(&format!("{p}.running_mean")).map_or(0, |s| s[0])]),
            eps: cx.setting(p, "eps").and_then(|j| j.as_f64()).unwrap_or(1e-5) as f32,
        },
        // torch_geometric.nn.norm.BatchNorm wraps a torch BatchNorm1d as `module`.
        "BatchNorm" => return module_steps_as(cx, &format!("{p}.module"), "BatchNorm1d", steps, names),
        "LayerNorm" if cx.has(&format!("{p}.weight")) && cx.shape(&format!("{p}.weight")).is_some_and(|s| s.len() == 1) => Step::LayerNorm {
            w: cx.vec(&format!("{p}.weight"))?,
            b: cx.opt(&format!("{p}.bias"))?.unwrap_or_default(),
            eps: cx.setting(p, "eps").and_then(|j| j.as_f64()).unwrap_or(1e-5) as f32,
        },
        "MLP" => return pyg_mlp(cx, p, steps, names),
        c if is_basic(c) && cx.children(p).iter().any(|k| k.ends_with(".convs")) => return basic_gnn(cx, p, steps, names),
        "Dropout" | "Identity" | "SumAggregation" if p.contains('.') => return Ok(()),
        "Dropout" | "Identity" => return Ok(()),
        "MeanAggregation" | "MaxAggregation" | "SumAggregation" => Step::Pool(Pool::from_name(&class).unwrap_or(Pool::Mean)),
        c if Act::from_class(c, &settings).is_some() => Step::Act(Act::from_class(c, &settings).unwrap_or(Act::Relu)),
        "Sequential" | "ModuleList" | "ModuleDict" | "" => {
            let kids = cx.children(p);
            let before = steps.len();
            let mut last_index: Option<usize> = None;
            for k in &kids {
                // A state-dict Sequential: a gap in the indices (nn.0, nn.2) held a ReLU.
                if cx.modules.is_empty() {
                    let idx = k.rsplit('.').next().and_then(|s| s.parse::<usize>().ok());
                    if let (Some(a), Some(b)) = (last_index, idx) {
                        if b > a + 1 && !matches!(steps.last(), Some(Step::Act(_))) {
                            steps.push(Step::Act(Act::Relu));
                            names.push("ReLU (assumed)".into());
                        }
                    }
                    last_index = idx;
                }
                module_steps(cx, k, steps, names)?;
            }
            if steps.len() == before && !kids.is_empty() && cx.modules.is_empty() {
                bail!("{p}: nothing runnable inside");
            }
            return Ok(());
        }
        other if is_conv_class(other) => bail!("{p}: {other} is not supported"),
        other => {
            // A custom container: its children in registration order.
            let kids = cx.children(p);
            if kids.is_empty() {
                return Ok(());
            }
            let _ = other;
            for k in &kids {
                module_steps(cx, k, steps, names)?;
            }
            return Ok(());
        }
    };
    steps.push(step);
    names.push(p.to_string());
    Ok(())
}

fn module_steps_as(cx: &Ctx, p: &str, class: &str, steps: &mut Vec<Step>, names: &mut Vec<String>) -> Result<()> {
    if class == "BatchNorm1d" {
        let n = cx.shape(&format!("{p}.running_mean")).map_or(0, |s| s[0]);
        steps.push(Step::Norm {
            mean: cx.vec(&format!("{p}.running_mean"))?,
            var: cx.vec(&format!("{p}.running_var"))?,
            w: cx.opt(&format!("{p}.weight"))?.unwrap_or_else(|| vec![1.0; n]),
            b: cx.opt(&format!("{p}.bias"))?.unwrap_or_else(|| vec![0.0; n]),
            eps: cx.setting(p, "eps").and_then(|j| j.as_f64()).unwrap_or(1e-5) as f32,
        });
        names.push(p.trim_end_matches(".module").to_string());
        return Ok(());
    }
    module_steps(cx, p, steps, names)
}

/// An ONNX export: a graph whose inputs include `edge_index`.
fn open_onnx(path: &Path, src: &dyn Source, side: &Json) -> Result<Gnn> {
    let net = crate::graph::Network::from_source(src)?;
    if !net.inputs.iter().any(|p| p.name.to_ascii_lowercase().contains("edge_index")) {
        bail!("this ONNX graph has no `edge_index` input, so it is not read as a graph neural network");
    }
    let x = net.inputs.iter().find(|p| !p.name.to_ascii_lowercase().contains("edge") && !p.name.to_ascii_lowercase().contains("batch"));
    let in_features = x.and_then(|p| p.dims.last().copied().flatten()).unwrap_or(0);
    let edge_features = net.inputs.iter().find(|p| p.name.to_ascii_lowercase().contains("edge_attr")).and_then(|p| p.dims.last().copied().flatten()).unwrap_or(0);
    let has_batch = net.inputs.iter().any(|p| p.name.to_ascii_lowercase().contains("batch"));
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let task = match side.get("task").and_then(Json::as_str) {
        Some("graph") => Task::Graph,
        Some("link") => Task::Link,
        Some(_) => Task::Node,
        None if has_batch || lower.contains("mutag") => Task::Graph,
        None if lower.contains("link") => Task::Link,
        None => Task::Node,
    };
    let classes = net.outputs.first().and_then(|o| o.dims.last().copied().flatten()).unwrap_or(0);
    let dataset = side.get("dataset").and_then(Json::as_str).map(str::to_string).or_else(|| crate::gnn_data::fitting(in_features, edge_features).map(str::to_string));
    Ok(Gnn {
        steps: Vec::new(),
        names: Vec::new(),
        task,
        in_features,
        edge_features,
        classes,
        origin: "ONNX graph".into(),
        class_name: String::new(),
        dataset,
        notes: vec!["run by the ONNX interpreter: per-layer embeddings are the graph's matrix products; no attention view".into()],
        onnx: Some(crate::gnn::OnnxNet(std::sync::Arc::new(net))),
    })
}

/// Whether a file looks like a GNN: torch_geometric classes in a pickle / TorchScript archive,
/// PyG layer tensor names, or an ONNX graph with an `edge_index` input.
pub fn looks_like_gnn(src: &dyn Source) -> bool {
    let meta = src.metadata();
    let classes = meta.get("modules").and_then(Json::as_array).is_some_and(|l| l.iter().any(|m| m.get("class").and_then(Json::as_str).is_some_and(|c| c.contains("torch_geometric"))));
    if classes {
        return true;
    }
    if meta.get("torchscript_modules").is_some_and(|t| t.to_compact().contains("torch_geometric")) {
        return true;
    }
    if src.format().contains("onnx") {
        return src.graph().is_some_and(|g| g.get("inputs").and_then(Json::as_array).is_some_and(|ins| ins.iter().any(|i| i.get("name").and_then(Json::as_str).is_some_and(|n| n.contains("edge_index")))));
    }
    let names: Vec<&str> = src.tensors().iter().map(|t| t.name.as_str()).collect();
    names.iter().any(|n| n.ends_with(".att_src") || n.ends_with(".lin_l.weight") || (n.ends_with(".lin.weight") && !n.contains("bias")) && names.iter().any(|m| m.ends_with(".eps") || m.ends_with(".att")))
        || (names.iter().any(|n| n.ends_with(".lin.weight")) && names.iter().any(|n| n.ends_with("conv1.bias") || n.ends_with("convs.0.bias")))
}
