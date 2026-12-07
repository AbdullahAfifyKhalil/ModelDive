//! Running a pipeline: blocks in topological order through a `Caller` (the catalog call path),
//! one call at a time — so independent branches queue behind each other and the app's "one
//! model job at a time" rule and memory guards hold — with a status per block, results kept for
//! previews, caching of unchanged blocks by input hash, a target (all / only one block / up to a
//! block), overrides for Parameter blocks, and cancel.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};

use super::{pick, BlockKind, Pipeline, PortTy};
use crate::catalog::{CallError, Capability, Value};

/// What runs a capability. The app's is `HandleCaller` (calls go to the thread that owns the
/// Studio, as the API's do); tests use stand-ins.
pub trait Caller {
    fn call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError>;
    /// A second caller for running independent non-model blocks at the same time (None = one at a time).
    fn fork(&self) -> Option<Box<dyn Caller + Send>> {
        None
    }
    /// The model open before the run (its path), if any.
    fn current_model(&mut self) -> Option<String> {
        None
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    Idle,
    Queued,
    Running { progress: f32, message: String },
    Done,
    Cached,
    Failed(String),
    Skipped(String),
    Cancelled,
}

impl Status {
    pub fn slug(&self) -> &'static str {
        match self {
            Status::Idle => "idle",
            Status::Queued => "queued",
            Status::Running { .. } => "running",
            Status::Done => "done",
            Status::Cached => "cached",
            Status::Failed(_) => "failed",
            Status::Skipped(_) => "skipped",
            Status::Cancelled => "cancelled",
        }
    }
    pub fn finished_ok(&self) -> bool {
        matches!(self, Status::Done | Status::Cached)
    }
}

#[derive(Debug, Clone)]
pub struct BlockState {
    pub status: Status,
    /// Output port values.
    pub outputs: Vec<(String, Json)>,
    pub png: Option<Vec<u8>>,
    pub seconds: f64,
    pub hash: String,
}

impl Default for BlockState {
    fn default() -> Self {
        BlockState { status: Status::Idle, outputs: Vec::new(), png: None, seconds: 0.0, hash: String::new() }
    }
}

impl BlockState {
    pub fn output(&self, port: &str) -> Option<&Json> {
        self.outputs.iter().find(|(p, _)| p == port).map(|(_, v)| v)
    }
}

/// One capability call the run made, with its resolved arguments (what a script replays).
#[derive(Debug, Clone, PartialEq)]
pub struct CallRecord {
    pub node: u32,
    pub name: String,
    pub args: Json,
    pub ok: bool,
    /// The result (for checking a replay gives the same).
    pub result: Json,
}

/// What a run looks like while it goes, shared with whoever draws it.
#[derive(Debug, Default)]
pub struct RunState {
    pub blocks: HashMap<u32, BlockState>,
    pub log: Vec<CallRecord>,
    pub running: bool,
    /// Bumped on every change (the canvas redraws blocks whose state changed).
    pub version: u64,
    pub started: Option<Instant>,
}

impl RunState {
    fn set(&mut self, id: u32, f: impl FnOnce(&mut BlockState)) {
        f(self.blocks.entry(id).or_default());
        self.version += 1;
    }
    pub fn status(&self, id: u32) -> Status {
        self.blocks.get(&id).map(|b| b.status.clone()).unwrap_or(Status::Idle)
    }
}

pub type Shared = Arc<Mutex<RunState>>;
/// Outputs of finished blocks by input hash, kept between runs.
pub type Cache = Arc<Mutex<HashMap<String, (Vec<(String, Json)>, Option<Vec<u8>>)>>>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    All,
    /// Only this block (its inputs from the last run).
    Only(u32),
    /// This block and everything it depends on.
    UpTo(u32),
}

pub struct Opts {
    pub target: Target,
    /// Values for Parameter blocks, by name.
    pub overrides: Vec<(String, Json)>,
    pub cache: Cache,
    pub cancel: Arc<AtomicBool>,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { target: Target::All, overrides: Vec::new(), cache: Default::default(), cancel: Default::default() }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Report {
    pub done: usize,
    pub cached: usize,
    pub failed: usize,
    pub skipped: usize,
    pub cancelled: bool,
    pub seconds: f64,
    pub errors: Vec<(u32, String)>,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.failed == 0 && !self.cancelled
    }
}

struct Env<'a> {
    p: &'a Pipeline,
    caps: &'a [Capability],
    opts: &'a Opts,
    state: &'a Shared,
    caller: &'a mut dyn Caller,
    values: HashMap<(u32, String), Json>,
    skipped: HashMap<(u32, String), String>,
    hashes: HashMap<u32, String>,
    open_model: Option<String>,
    report: Report,
    cancelled: bool,
}

fn hash(s: &str) -> String {
    crate::catalog::sha256::hex(&crate::catalog::sha256::digest(s.as_bytes()))[..24].to_string()
}

fn truthy(v: &Json) -> bool {
    match v {
        Json::Bool(b) => *b,
        Json::Int(i) => *i != 0,
        Json::Float(f) => *f != 0.0,
        Json::Str(s) => !(s.is_empty() || s == "false" || s == "0"),
        Json::Array(a) => !a.is_empty(),
        Json::Object(_) => true,
        Json::Null => false,
    }
}

fn num(v: &Json) -> Option<f64> {
    match v {
        Json::Str(s) => s.trim().parse().ok(),
        Json::Bool(b) => Some(*b as u8 as f64),
        _ => v.as_f64(),
    }
}

/// Make a value fit an input of type `ty` (the compatible conversions of `super::compatible`).
pub fn coerce(v: Json, ty: PortTy) -> Json {
    match (ty, &v) {
        (PortTy::Number, Json::Str(_) | Json::Bool(_)) => num(&v).map(Json::from).unwrap_or(v),
        (PortTy::Bool, Json::Int(_) | Json::Float(_) | Json::Str(_)) => Json::Bool(truthy(&v)),
        (PortTy::Text | PortTy::Path | PortTy::Model | PortTy::Dataset, Json::Int(_) | Json::Float(_) | Json::Bool(_)) => Json::from(v.to_compact()),
        (PortTy::Text | PortTy::Path | PortTy::Model | PortTy::Dataset, Json::Array(a)) => Json::from(a.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_compact())).collect::<Vec<_>>().join("\n")),
        (PortTy::List, Json::Str(s)) => Json::Array(s.lines().map(str::trim).filter(|l| !l.is_empty()).map(Json::from).collect()),
        _ => v,
    }
}

impl Env<'_> {
    fn cap(&self, name: &str) -> Option<&Capability> {
        self.caps.iter().find(|c| c.name == name)
    }

    fn set(&self, id: u32, f: impl FnOnce(&mut BlockState)) {
        if let Ok(mut s) = self.state.lock() {
            s.set(id, f);
        }
    }

    fn finish(&mut self, id: u32, status: Status, outputs: Vec<(String, Json)>, png: Option<Vec<u8>>, seconds: f64) {
        for (k, v) in &outputs {
            self.values.insert((id, k.clone()), v.clone());
        }
        match &status {
            Status::Done => self.report.done += 1,
            Status::Cached => self.report.cached += 1,
            Status::Failed(e) => {
                self.report.failed += 1;
                self.report.errors.push((id, e.clone()));
            }
            Status::Skipped(_) => self.report.skipped += 1,
            _ => {}
        }
        let h = self.hashes.get(&id).cloned().unwrap_or_default();
        self.set(id, |b| {
            b.status = status;
            b.outputs = outputs;
            if png.is_some() {
                b.png = png;
            }
            b.seconds = seconds;
            b.hash = h;
        });
    }

    fn skip_all_outputs(&mut self, id: u32, why: &str) {
        if let Some((_, outs)) = self.p.node(id).and_then(|n| n.ports(self.caps)) {
            for o in outs {
                self.skipped.insert((id, o.name), "an upstream block was skipped".into());
            }
        }
        self.finish(id, Status::Skipped(why.to_string()), Vec::new(), None, 0.0);
    }

    /// The values wired into a block: (input, value); Err(why) when it must be skipped.
    fn inputs(&self, id: u32) -> Result<Vec<(String, Json)>, String> {
        let mut out = Vec::new();
        for e in self.p.edges.iter().filter(|e| e.to == id) {
            if let Some(why) = self.skipped.get(&(e.from, e.out.clone())) {
                return Err(why.clone());
            }
            let Some(v) = self.values.get(&(e.from, e.out.clone())) else {
                return Err(format!("no value for {} (an upstream block did not finish)", e.input));
            };
            let v = match &e.pick {
                Some(path) if !path.is_empty() => pick(v, path),
                _ => v.clone(),
            };
            out.push((e.input.clone(), v));
        }
        Ok(out)
    }

    fn upstream_hash(&self, id: u32) -> String {
        let mut ups: Vec<String> = self.p.edges.iter().filter(|e| e.to == id).map(|e| format!("{}:{}>{}={}", e.out, e.pick.clone().unwrap_or_default(), e.input, self.hashes.get(&e.from).cloned().unwrap_or_default())).collect();
        ups.sort();
        ups.join(",")
    }

    fn run_list(&mut self, order: &[u32]) {
        let mut consumed: HashSet<u32> = HashSet::new();
        for (k, &id) in order.iter().enumerate() {
            if consumed.contains(&id) {
                continue;
            }
            if self.cancelled || self.opts.cancel.load(Ordering::SeqCst) {
                self.cancelled = true;
                self.set(id, |b| b.status = Status::Cancelled);
                continue;
            }
            let Some(node) = self.p.node(id).cloned() else { continue };
            // Independent read-only non-model blocks that are ready together run at the same time.
            if self.parallel_ok(id) && self.ready(id) {
                let mut batch = vec![id];
                for &o in &order[k + 1..] {
                    if batch.len() >= 8 {
                        break;
                    }
                    if !consumed.contains(&o) && self.parallel_ok(o) && self.ready(o) {
                        batch.push(o);
                    }
                }
                if batch.len() > 1 && self.caller.fork().is_some() {
                    consumed.extend(batch.iter().copied());
                    self.run_parallel(&batch);
                    continue;
                }
            }
            let ins = match self.inputs(id) {
                Ok(i) => i,
                Err(why) => {
                    self.skip_all_outputs(id, &why);
                    continue;
                }
            };
            let get = |k: &str| ins.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
            match &node.kind {
                BlockKind::Note => self.finish(id, Status::Done, Vec::new(), None, 0.0),
                BlockKind::Param => {
                    let name = node.param_str("name");
                    let v = self.opts.overrides.iter().find(|(n, _)| *n == name).map(|(_, v)| v.clone()).or_else(|| node.param("value").cloned()).unwrap_or(Json::Null);
                    let v = coerce(v, node.param_type());
                    self.hashes.insert(id, hash(&v.to_compact()));
                    self.finish(id, Status::Done, vec![("value".into(), v)], None, 0.0);
                }
                BlockKind::Constant => {
                    let v = node.param("value").cloned().unwrap_or(Json::Null);
                    self.hashes.insert(id, hash(&v.to_compact()));
                    self.finish(id, Status::Done, vec![("value".into(), v)], None, 0.0);
                }
                BlockKind::Compare => {
                    let a = get("a").or_else(|| node.param("a").cloned()).unwrap_or(Json::Null);
                    let b = get("b").or_else(|| node.param("b").cloned()).unwrap_or(Json::Null);
                    let op = node.param("op").and_then(Json::as_str).unwrap_or(">").to_string();
                    let (r, d) = match (num(&a), num(&b)) {
                        (Some(x), Some(y)) => (
                            match op.as_str() {
                                "<" => x < y,
                                "<=" => x <= y,
                                ">=" => x >= y,
                                "==" => x == y,
                                "!=" => x != y,
                                _ => x > y,
                            },
                            Json::from(x - y),
                        ),
                        _ => (if op == "!=" { a != b } else { a == b }, Json::Null),
                    };
                    self.hashes.insert(id, hash(&format!("cmp{op}{}{}", a.to_compact(), b.to_compact())));
                    self.finish(id, Status::Done, vec![("result".into(), Json::Bool(r)), ("difference".into(), d)], None, 0.0);
                }
                BlockKind::If => {
                    let c = truthy(&get("condition").or_else(|| node.param("condition").cloned()).unwrap_or(Json::Null));
                    let v = get("value").unwrap_or(Json::Bool(c));
                    let (take, other) = if c { ("then", "else") } else { ("else", "then") };
                    self.skipped.insert((id, other.to_string()), "it is on the branch not taken".into());
                    self.hashes.insert(id, hash(&format!("if{c}{}{}", v.to_compact(), self.upstream_hash(id))));
                    self.finish(id, Status::Done, vec![(take.into(), v)], None, 0.0);
                }
                BlockKind::ForEach => {
                    let list = get("list").or_else(|| node.param("items").cloned()).map(|v| coerce(v, PortTy::List)).unwrap_or(Json::Array(Vec::new()));
                    let items = list.as_array().map(|a| a.to_vec()).unwrap_or_default();
                    let desc: HashSet<u32> = self.p.descendants(id).into_iter().collect();
                    let body: Vec<u32> = order[k + 1..].iter().copied().filter(|n| desc.contains(n)).collect();
                    consumed.extend(body.iter().copied());
                    let mut per: HashMap<u32, Vec<(String, Json)>> = HashMap::new();
                    let mut statuses: HashMap<u32, Status> = HashMap::new();
                    self.finish(id, Status::Running { progress: 0.0, message: String::new() }, Vec::new(), None, 0.0);
                    for (i, item) in items.iter().enumerate() {
                        self.hashes.insert(id, hash(&format!("each{i}{}", item.to_compact())));
                        self.values.insert((id, "item".into()), item.clone());
                        self.values.insert((id, "index".into()), Json::from(i));
                        for b in &body {
                            self.values.retain(|(n, _), _| n != b);
                            self.skipped.retain(|(n, _), _| n != b);
                        }
                        self.run_list(&body);
                        let st = self.state.lock().map(|s| body.iter().map(|b| (*b, s.blocks.get(b).cloned().unwrap_or_default())).collect::<Vec<_>>()).unwrap_or_default();
                        for (b, bs) in st {
                            let e = per.entry(b).or_default();
                            for (port, v) in bs.outputs {
                                match e.iter_mut().find(|(p, _)| *p == port) {
                                    Some((_, Json::Array(a))) => a.push(v),
                                    _ => e.push((port, Json::Array(vec![v]))),
                                }
                            }
                            let s = statuses.entry(b).or_insert(Status::Done);
                            if !bs.status.finished_ok() {
                                *s = bs.status.clone();
                            }
                        }
                        self.set(id, |b| b.status = Status::Running { progress: (i + 1) as f32 / items.len().max(1) as f32, message: format!("{} / {}", i + 1, items.len()) });
                    }
                    for b in &body {
                        let outs = per.remove(b).unwrap_or_default();
                        for (port, v) in &outs {
                            self.values.insert((*b, port.clone()), v.clone());
                        }
                        let s = statuses.remove(b).unwrap_or(Status::Done);
                        self.set(*b, |x| {
                            x.outputs = outs;
                            x.status = s;
                        });
                    }
                    self.hashes.insert(id, hash(&format!("each{}", list.to_compact())));
                    self.finish(id, Status::Done, vec![("item".into(), list), ("index".into(), Json::from(items.len()))], None, 0.0);
                }
                BlockKind::Cap(name) => self.run_cap(id, name, &node.params, ins),
            }
        }
    }

    /// A capability block's call arguments from its parameters and wired inputs, plus the model it
    /// names on a `model` port that is not a real parameter, and its input ports.
    fn build_args(&self, id: u32, cap: &Capability, params: &Json, ins: Vec<(String, Json)>) -> (Json, Option<String>, Vec<super::PortDef>) {
        let Some(node) = self.p.node(id).cloned() else { return (Json::object(), None, Vec::new()) };
        let (in_ports, _) = node.ports(self.caps).unwrap_or_default();
        let mut args = Json::object();
        for (k, v) in params.as_object().unwrap_or(&[]) {
            if k.starts_with('_') || v.is_null() || v.as_str() == Some("") || !cap.params.iter().any(|p| p.name == k) {
                continue;
            }
            args.insert(k.clone(), v.clone());
        }
        let mut model: Option<String> = None;
        for (k, v) in ins {
            let real = cap.params.iter().any(|p| p.name == k);
            match k.as_str() {
                "after" => {}
                "model" | "open_model" if !real => model = v.as_str().map(String::from).or_else(|| (!v.is_null()).then(|| v.to_compact())),
                _ => {
                    let ty = in_ports.iter().find(|p| p.name == k).map(|p| p.ty).unwrap_or(PortTy::Any);
                    let mut v = coerce(v, ty);
                    if let (Some(p), Json::Float(f)) = (cap.params.iter().find(|p| p.name == k), &v) {
                        if p.ty == crate::catalog::spec::Ty::Int {
                            v = Json::from(f.round() as i64);
                        }
                    }
                    args.insert(k, v);
                }
            }
        }
        (args, model, in_ports)
    }

    /// Whether a block may run beside others: a read-only capability that needs no model.
    fn parallel_ok(&self, id: u32) -> bool {
        match self.p.node(id).map(|n| &n.kind) {
            Some(BlockKind::Cap(name)) => self.cap(name).is_some_and(|c| c.read_only && !c.needs_model && !c.long),
            _ => false,
        }
    }

    /// Every input of a block is settled (a value or a skip): it could start now.
    fn ready(&self, id: u32) -> bool {
        self.p.edges.iter().filter(|e| e.to == id).all(|e| self.values.contains_key(&(e.from, e.out.clone())) || self.skipped.contains_key(&(e.from, e.out.clone())))
    }

    /// Run independent non-model blocks at the same time, each through its own forked caller
    /// (model jobs never come here, so they stay one at a time). False when it ran nothing.
    fn run_parallel(&mut self, batch: &[u32]) -> bool {
        struct Job {
            id: u32,
            name: String,
            args: Json,
            h: String,
            passthrough: Vec<(String, Json)>,
            caller: Box<dyn Caller + Send>,
        }
        let mut jobs = Vec::new();
        for &id in batch {
            let Some(node) = self.p.node(id).cloned() else { continue };
            let BlockKind::Cap(name) = &node.kind else { continue };
            let Some(cap) = self.cap(name).cloned() else { continue };
            let ins = match self.inputs(id) {
                Ok(i) => i,
                Err(why) => {
                    self.skip_all_outputs(id, &why);
                    continue;
                }
            };
            let (args, _, _) = self.build_args(id, &cap, &node.params, ins);
            let h = hash(&format!("{name}|{}|{}|{}", args.to_compact(), "", self.upstream_hash(id)));
            self.hashes.insert(id, h.clone());
            let nocache = node.params.get("_nocache").is_some_and(truthy);
            if !nocache {
                if let Some((outs, png)) = self.opts.cache.lock().ok().and_then(|c| c.get(&h).cloned()) {
                    self.finish(id, Status::Cached, outs, png, 0.0);
                    continue;
                }
            }
            let Some(caller) = self.caller.fork() else {
                let ins = self.inputs(id).unwrap_or_default();
                self.run_cap(id, name, &node.params, ins);
                continue;
            };
            let passthrough: Vec<(String, Json)> = super::passthrough(&cap).into_iter().filter_map(|(port, param, _)| args.get(&param).map(|v| (port, v.clone()))).collect();
            self.set(id, |b| b.status = Status::Running { progress: 0.0, message: String::new() });
            jobs.push(Job { id, name: name.clone(), args, h, passthrough, caller });
        }
        let state = self.state.clone();
        let results: Vec<(Job, Result<Value, CallError>, f64)> = std::thread::scope(|sc| {
            let handles: Vec<_> = jobs
                .into_iter()
                .map(|mut j| {
                    let state = state.clone();
                    sc.spawn(move || {
                        let id = j.id;
                        let mut progress = |f: f32, m: &str| {
                            if let Ok(mut s) = state.lock() {
                                s.set(id, |b| b.status = Status::Running { progress: f, message: m.to_string() });
                            }
                        };
                        let t = Instant::now();
                        let r = j.caller.call(&j.name, j.args.clone(), &mut progress);
                        (j, r, t.elapsed().as_secs_f64())
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for (j, r, secs) in results {
            let ok = r.is_ok();
            self.log(j.id, &j.name, j.args.clone(), r.as_ref().map(|v| v.json.clone()).unwrap_or(Json::Null), ok);
            match r {
                Ok(v) => {
                    let mut outs = vec![("result".to_string(), v.json.clone())];
                    outs.extend(j.passthrough);
                    if let Ok(mut c) = self.opts.cache.lock() {
                        c.insert(j.h, (outs.clone(), v.png.clone()));
                    }
                    self.finish(j.id, Status::Done, outs, v.png, secs);
                }
                Err(e) => {
                    if e.code == "cancelled" || self.opts.cancel.load(Ordering::SeqCst) {
                        self.cancelled = true;
                        self.set(j.id, |b| b.status = Status::Cancelled);
                    } else {
                        self.finish(j.id, Status::Failed(format!("{}: {}", e.code, e.message)), Vec::new(), None, secs);
                    }
                }
            }
        }
        true
    }

    fn run_cap(&mut self, id: u32, name: &str, params: &Json, ins: Vec<(String, Json)>) {
        let Some(cap) = self.cap(name).cloned() else {
            self.finish(id, Status::Failed(format!("unknown capability {name}")), Vec::new(), None, 0.0);
            return;
        };
        let (args, mut model, in_ports) = self.build_args(id, &cap, params, ins);
        let h = hash(&format!("{name}|{}|{}|{}", args.to_compact(), model.clone().unwrap_or_default(), self.upstream_hash(id)));
        self.hashes.insert(id, h.clone());
        let cacheable = (cap.long || cap.read_only) && !params.get("_nocache").is_some_and(truthy);
        let passthrough: Vec<(String, Json)> = super::passthrough(&cap).into_iter().filter_map(|(port, param, _)| args.get(&param).map(|v| (port, v.clone()))).collect();
        if cacheable {
            if let Some((outs, png)) = self.opts.cache.lock().ok().and_then(|c| c.get(&h).cloned()) {
                if name == "model.open" {
                    self.open_model = args.get("path").and_then(Json::as_str).map(String::from);
                }
                self.finish(id, Status::Cached, outs, png, 0.0);
                return;
            }
        }
        let started = Instant::now();
        self.set(id, |b| b.status = Status::Running { progress: 0.0, message: String::new() });
        let state = self.state.clone();
        let mut progress = move |f: f32, m: &str| {
            if let Ok(mut s) = state.lock() {
                s.set(id, |b| b.status = Status::Running { progress: f, message: m.to_string() });
            }
        };
        // A block that needs a model and has none wired, with nothing open yet: open the model its
        // own arguments name (quantise's input, fidelity's base).
        if model.as_deref().is_none_or(str::is_empty) && cap.needs_model && self.open_model.is_none() {
            model = in_ports.iter().filter(|p| p.ty == PortTy::Model && p.name != "output").find_map(|p| args.get(&p.name).and_then(Json::as_str).map(String::from));
        }
        // Open the block's model first when it is not the one open.
        if let Some(m) = model.as_ref().filter(|m| !m.is_empty()) {
            if cap.needs_model && self.open_model.as_deref() != Some(m.as_str()) {
                let a = obj! { "path" => m.clone() };
                let r = self.caller_call("model.open", a.clone(), &mut progress);
                let ok = r.is_ok();
                self.log(id, "model.open", a, r.as_ref().map(|v| v.json.clone()).unwrap_or(Json::Null), ok);
                match r {
                    Ok(_) => self.open_model = Some(m.clone()),
                    Err(e) => {
                        self.fail(id, &e, started);
                        return;
                    }
                }
            }
        }
        let r = self.caller_call(name, args.clone(), &mut progress);
        let ok = r.is_ok();
        self.log(id, name, args.clone(), r.as_ref().map(|v| v.json.clone()).unwrap_or(Json::Null), ok);
        match r {
            Ok(v) => {
                if v.json.get("done").and_then(Json::as_bool) == Some(false) {
                    self.finish(id, Status::Failed("timed out while still running".into()), vec![("result".into(), v.json)], v.png, started.elapsed().as_secs_f64());
                    return;
                }
                if name == "model.open" {
                    self.open_model = args.get("path").and_then(Json::as_str).map(String::from);
                }
                let mut outs = vec![("result".to_string(), v.json.clone())];
                outs.extend(passthrough);
                if v.png.is_some() && !outs.iter().any(|(p, _)| p == "image" || p == "file") {
                    outs.push(("image".into(), Json::from(format!("png:{} bytes", v.png.as_ref().map_or(0, |p| p.len())))));
                }
                if cacheable {
                    if let Ok(mut c) = self.opts.cache.lock() {
                        c.insert(h, (outs.clone(), v.png.clone()));
                    }
                }
                self.finish(id, Status::Done, outs, v.png, started.elapsed().as_secs_f64());
            }
            Err(e) => self.fail(id, &e, started),
        }
    }

    fn fail(&mut self, id: u32, e: &CallError, started: Instant) {
        if e.code == "cancelled" || self.opts.cancel.load(Ordering::SeqCst) {
            self.cancelled = true;
            self.set(id, |b| b.status = Status::Cancelled);
            return;
        }
        self.finish(id, Status::Failed(format!("{}: {}", e.code, e.message)), Vec::new(), None, started.elapsed().as_secs_f64());
    }

    fn caller_call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError> {
        if is_blocked_in_pipeline(name) {
            return Err(CallError::new("forbidden", format!("{name} cannot be invoked from inside a pipeline")));
        }
        self.caller.call(name, args, progress)
    }

    fn log(&mut self, node: u32, name: &str, args: Json, result: Json, ok: bool) {
        if let Ok(mut s) = self.state.lock() {
            s.log.push(CallRecord { node, name: name.to_string(), args, ok, result });
        }
    }
}

/// Run a pipeline. Statuses, outputs and the call log go into `state` as it runs.
pub fn run(p: &Pipeline, caps: &[Capability], caller: &mut dyn Caller, opts: &Opts, state: &Shared) -> Report {
    let started = Instant::now();
    let order = match p.topo_order() {
        Ok(o) => o,
        Err(cycle) => {
            let mut r = Report::default();
            for id in cycle {
                r.failed += 1;
                r.errors.push((id, "this block is in a loop".into()));
            }
            return r;
        }
    };
    let selected: Vec<u32> = match opts.target {
        Target::All => order.clone(),
        Target::Only(id) => vec![id],
        Target::UpTo(id) => {
            let anc = p.ancestors(id);
            order.iter().copied().filter(|n| *n == id || anc.contains(n)).collect()
        }
    };
    let open_model = caller.current_model();
    let mut env = Env { p, caps, opts, state, caller, values: HashMap::new(), skipped: HashMap::new(), hashes: HashMap::new(), open_model, report: Report::default(), cancelled: false };
    // Blocks outside the run keep their last outputs (run one block uses them as inputs).
    if let Ok(mut s) = state.lock() {
        for n in &p.nodes {
            if selected.contains(&n.id) {
                s.set(n.id, |b| b.status = Status::Queued);
            } else if let Some(b) = s.blocks.get(&n.id) {
                if b.status.finished_ok() {
                    for (k, v) in &b.outputs {
                        env.values.insert((n.id, k.clone()), v.clone());
                    }
                    env.hashes.insert(n.id, b.hash.clone());
                }
            }
        }
        s.running = true;
        s.started = Some(started);
        s.log.clear();
    }
    env.run_list(&selected);
    env.report.cancelled = env.cancelled;
    env.report.seconds = started.elapsed().as_secs_f64();
    if let Ok(mut s) = state.lock() {
        s.running = false;
        s.version += 1;
    }
    env.report
}

/// Capabilities that may never be invoked recursively from inside a pipeline or pipeline script
/// (prevents meta-executor recursion and privilege/confirmation bypass).
pub fn is_blocked_in_pipeline(name: &str) -> bool {
    let norm = name.replace('.', "_");
    norm.starts_with("pipeline_")
        || norm.starts_with("view_script_console_")
        || norm.starts_with("view_plugins_")
        || norm == "assistant_open"
}

/// The app's caller: through a catalog `Handle`, waiting for long calls as tasks and passing
/// their progress on; cancel stops the task in flight.
pub struct HandleCaller {
    pub handle: crate::catalog::owner::Handle,
    pub cancel: Arc<AtomicBool>,
    pub origin: String,
}

impl Caller for HandleCaller {
    fn fork(&self) -> Option<Box<dyn Caller + Send>> {
        Some(Box::new(HandleCaller { handle: self.handle.clone(), cancel: self.cancel.clone(), origin: self.origin.clone() }))
    }
    fn current_model(&mut self) -> Option<String> {
        let _ = self.handle.call("app.info", Json::object(), &self.origin);
        self.handle.meta().path
    }
    fn call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError> {
        if is_blocked_in_pipeline(name) {
            return Err(CallError::new("forbidden", format!("{name} cannot be invoked from inside a pipeline")));
        }
        let cancel = self.cancel.clone();
        self.handle.call_wait(name, args, &self.origin, Duration::from_secs(48 * 3600), &mut |_, ev| {
            if ev.get("type").and_then(Json::as_str) == Some("progress") {
                progress(ev.get("progress").and_then(Json::as_f64).unwrap_or(0.0) as f32, ev.get("message").and_then(Json::as_str).unwrap_or(""));
            }
            !cancel.load(Ordering::SeqCst)
        })
    }
}

/// Authorization-enforcing pipeline caller: every nested capability step (including implicit
/// `model.open` and parallel forked branches) runs `preflight` + `Gate::check` under the original
/// invoking caller's identity, scopes, ceiling, and confirmer.
pub struct CheckedHandleCaller {
    pub handle: crate::catalog::owner::Handle,
    pub cancel: Arc<AtomicBool>,
    pub origin: String,
    pub caller: Option<crate::catalog::clients::Caller>,
    pub gate: crate::catalog::confirm::Gate,
}

impl Caller for CheckedHandleCaller {
    fn fork(&self) -> Option<Box<dyn Caller + Send>> {
        Some(Box::new(CheckedHandleCaller {
            handle: self.handle.clone(),
            cancel: self.cancel.clone(),
            origin: self.origin.clone(),
            caller: self.caller.clone(),
            gate: self.gate.clone(),
        }))
    }
    fn current_model(&mut self) -> Option<String> {
        self.handle.meta().path
    }
    fn call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError> {
        if is_blocked_in_pipeline(name) {
            return Err(CallError::new("forbidden", format!("{name} cannot be invoked from inside a pipeline")));
        }
        let cancel = self.cancel.clone();
        self.handle.call_wait_checked(
            name,
            args,
            &self.origin,
            self.caller.clone(),
            &self.gate,
            Duration::from_secs(48 * 3600),
            &mut |_, ev| {
                if ev.get("type").and_then(Json::as_str) == Some("progress") {
                    progress(ev.get("progress").and_then(Json::as_f64).unwrap_or(0.0) as f32, ev.get("message").and_then(Json::as_str).unwrap_or(""));
                }
                !cancel.load(Ordering::SeqCst)
            },
        )
    }
}

/// A short preview of a block's result: a few numbers and a line of text.
pub fn preview(b: &BlockState) -> (Vec<(String, f64)>, String) {
    let Some(r) = b.output("result").or_else(|| b.outputs.first().map(|(_, v)| v)) else { return (Vec::new(), String::new()) };
    let mut nums = Vec::new();
    fn walk(prefix: &str, v: &Json, out: &mut Vec<(String, f64)>, depth: usize) {
        if out.len() >= 6 || depth > 3 {
            return;
        }
        match v {
            Json::Int(_) | Json::Float(_) => out.push((prefix.to_string(), v.as_f64().unwrap_or(0.0))),
            Json::Object(o) => {
                for (k, x) in o {
                    if matches!(k.as_str(), "id" | "seed" | "version" | "step" | "index") {
                        continue;
                    }
                    walk(k, x, out, depth + 1);
                }
            }
            _ => {}
        }
    }
    match r {
        Json::Object(_) => walk("", r.get("data").unwrap_or(r), &mut nums, 0),
        Json::Array(a) => {
            for (i, x) in a.iter().take(6).enumerate() {
                if let Some(f) = num(x) {
                    nums.push((format!("#{i}"), f));
                }
            }
        }
        other => {
            if let Some(f) = num(other) {
                nums.push((String::new(), f));
            }
        }
    }
    let text = match r {
        Json::Object(_) => r.get("message").and_then(Json::as_str).map(String::from).unwrap_or_else(|| r.to_compact()),
        Json::Str(s) => s.clone(),
        other => other.to_compact(),
    };
    (nums, text.chars().take(240).collect())
}

/// The numbers that matter most for a capability, in order (found anywhere in its result).
pub fn key_metrics(cap: &str) -> &'static [&'static str] {
    match cap {
        "view.convert.fidelity" => &["kld_mean", "top1_agreement", "ppl_ratio"],
        "view.convert.quantize" => &["bits_per_weight", "out_bytes"],
        "view.convert.imatrix" => &["chunks", "seconds"],
        c if c.starts_with("view.train.ft_") || c == "view.train.finetune" => &["val_loss", "loss", "accuracy"],
        c if c.starts_with("view.train.") => &["accuracy", "val_accuracy", "val_loss", "loss"],
        c if c.starts_with("view.benchmark.") => &["score", "accuracy", "tokens_per_second", "tg_tps", "pp_tps"],
        c if c.starts_with("view.edit.") => &["kl", "kld_mean", "behaviour_rate", "perplexity"],
        c if c.starts_with("view.compare.") => &["kld_mean", "kl", "top1_agreement"],
        _ => &[],
    }
}

/// `preview` with the capability's key numbers first (e.g. accuracy for Train, KL for fidelity).
pub fn preview_for(cap: Option<&str>, b: &BlockState) -> (Vec<(String, f64)>, String) {
    let (mut nums, text) = preview(b);
    let keys = cap.map(key_metrics).unwrap_or(&[]);
    if keys.is_empty() {
        return (nums, text);
    }
    fn find(v: &Json, key: &str, depth: usize) -> Option<f64> {
        if depth > 6 {
            return None;
        }
        match v {
            Json::Object(o) => {
                if let Some(f) = o.iter().find(|(k, _)| k.as_str() == key).and_then(|(_, x)| num(x)) {
                    return Some(f);
                }
                o.iter().find_map(|(_, x)| find(x, key, depth + 1))
            }
            _ => None,
        }
    }
    let Some(r) = b.output("result").or_else(|| b.outputs.first().map(|(_, v)| v)) else { return (nums, text) };
    let mut front: Vec<(String, f64)> = keys.iter().filter_map(|k| find(r, k, 0).map(|f| (k.to_string(), f))).collect();
    if front.is_empty() {
        return (nums, text);
    }
    // A finished job's snapshot can carry a stale "progress 0"; the key numbers say it finished.
    nums.retain(|(k, _)| !front.iter().any(|(f, _)| f == k) && k != "progress");
    front.extend(nums);
    front.truncate(6);
    (front, text)
}

/// The results-store record of a run, with the graph so it can be replayed.
pub fn record(p: &Pipeline, state: &RunState, report: &Report, model: &str) -> crate::results::Record {
    let mut metrics = vec![("blocks_done".to_string(), report.done as f64), ("blocks_cached".to_string(), report.cached as f64), ("blocks_failed".to_string(), report.failed as f64), ("seconds".to_string(), report.seconds)];
    // Numbers the end blocks produced (sinks), named by block.
    for n in &p.nodes {
        if p.edges.iter().any(|e| e.from == n.id) {
            continue;
        }
        if let Some(b) = state.blocks.get(&n.id) {
            let cap = match &n.kind {
                BlockKind::Cap(c) => Some(c.as_str()),
                _ => None,
            };
            for (k, v) in preview_for(cap, b).0.into_iter().take(4) {
                metrics.push((format!("{}{}{}", n.id, if k.is_empty() { "" } else { "." }, k), v));
            }
        }
    }
    let mut r = crate::results::Record::new("pipeline", model, &format!("Pipeline · {}", if p.name.is_empty() { "untitled" } else { &p.name }), metrics);
    let blocks: Vec<Json> = p.nodes.iter().map(|n| {
        let b = state.blocks.get(&n.id).cloned().unwrap_or_default();
        let err = match &b.status { Status::Failed(e) | Status::Skipped(e) => e.clone(), _ => String::new() };
        obj! { "id" => n.id, "status" => b.status.slug(), "error" => err, "seconds" => b.seconds, "hash" => b.hash.clone() }
    }).collect();
    let calls: Vec<Json> = state.log.iter().map(|c| obj! { "node" => c.node, "name" => c.name.clone(), "args" => c.args.clone(), "ok" => c.ok }).collect();
    r.detail = obj! { "pipeline" => p.to_json(), "blocks" => Json::Array(blocks), "calls" => Json::Array(calls) };
    r
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::pipeline::{Node, Pipeline};

    /// A stand-in for the app: records calls, returns a number derived from the arguments, can
    /// fail one capability and counts calls.
    pub struct Fake {
        pub calls: Vec<(String, Json)>,
        pub fail: Option<String>,
        pub cancel_on: Option<(String, Arc<AtomicBool>)>,
        /// The model the stand-in app has open.
        pub open: Option<String>,
    }

    impl Caller for Fake {
        fn current_model(&mut self) -> Option<String> {
            self.open.clone()
        }
        fn call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError> {
            progress(0.5, "half");
            if name == "model.open" {
                self.open = args.get("path").and_then(Json::as_str).map(String::from);
            }
            self.calls.push((name.to_string(), args.clone()));
            if self.fail.as_deref() == Some(name) {
                return Err(CallError::failed("it broke"));
            }
            if let Some((n, flag)) = &self.cancel_on {
                if n == name {
                    flag.store(true, Ordering::SeqCst);
                    return Err(CallError::new("cancelled", "stopped"));
                }
            }
            let score = args.to_compact().len() as f64;
            Ok(Value::json(obj! { "view" => "x", "message" => format!("{name} ok"), "done" => true, "data" => obj! { "score" => score } }))
        }
    }

    fn fake() -> Fake {
        Fake { calls: Vec::new(), fail: None, cancel_on: None, open: Some("/m".into()) }
    }

    fn graph() -> (Pipeline, u32, u32, u32, u32) {
        let mut p = Pipeline::new("t");
        let m = p.add(Node::new(0, BlockKind::Param, 0.0, 0.0).with("name", "model").with("type", "model").with("value", "/m"));
        let q = p.add_cap("view.convert.quantize", 200.0, 0.0, obj! { "output" => "/o.gguf", "preset" => "Q4_K_M" });
        p.connect(m, "value", q, "input");
        let f = p.add_cap("view.convert.fidelity", 400.0, 0.0, obj! { "ctx" => 64 });
        p.connect(m, "value", f, "base");
        p.connect(q, "output", f, "quant");
        let c = p.add(Node::new(0, BlockKind::Compare, 600.0, 0.0).with("op", ">").with("b", 10));
        p.connect_pick(f, "result", c, "a", "data.score");
        (p, m, q, f, c)
    }

    /// Counts calls running at once (and the most seen), sleeping in each call.
    struct Overlap {
        now: Arc<std::sync::atomic::AtomicUsize>,
        most: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Caller for Overlap {
        fn call(&mut self, name: &str, _args: Json, _progress: &mut dyn FnMut(f32, &str)) -> Result<Value, CallError> {
            let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(n, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(150));
            self.now.fetch_sub(1, Ordering::SeqCst);
            Ok(Value::json(obj! { "message" => format!("{name} ok"), "done" => true }))
        }
        fn fork(&self) -> Option<Box<dyn Caller + Send>> {
            Some(Box::new(Overlap { now: self.now.clone(), most: self.most.clone() }))
        }
    }

    #[test]
    fn independent_non_model_blocks_run_together_model_jobs_do_not() {
        let caps = crate::catalog::standard();
        let free: Vec<&Capability> = caps.iter().filter(|c| c.read_only && !c.needs_model && !c.long && c.params.iter().all(|p| !p.required)).take(3).collect();
        let model: Vec<&Capability> = caps.iter().filter(|c| c.needs_model && c.params.iter().all(|p| !p.required)).take(2).collect();
        assert_eq!(free.len(), 3);
        assert_eq!(model.len(), 2);
        let run_with = |names: &[&str]| {
            let mut p = Pipeline::new("par");
            for (i, n) in names.iter().enumerate() {
                p.add_cap(n, i as f32 * 300.0, 0.0, Json::object());
            }
            let mut c = Overlap { now: Default::default(), most: Default::default() };
            let state: Shared = Default::default();
            let opts = Opts::default();
            let t = Instant::now();
            let r = run(&p, &caps, &mut c, &opts, &state);
            (r, c.most.load(Ordering::SeqCst), t.elapsed())
        };
        let (r, most, took) = run_with(&free.iter().map(|c| c.name.as_str()).collect::<Vec<_>>());
        assert_eq!(r.done, 3, "{:?}", r.errors);
        assert_eq!(most, 3);
        assert!(took < Duration::from_millis(400), "{took:?}");
        let (r, most, _) = run_with(&model.iter().map(|c| c.name.as_str()).collect::<Vec<_>>());
        assert_eq!(r.failed + r.done, 2);
        assert_eq!(most, 1);
    }

    #[test]
    fn runs_in_order_caches_and_targets() {
        let caps = crate::catalog::standard();
        let (p, _m, q, f, c) = graph();
        let state: Shared = Default::default();
        let opts = Opts::default();
        let mut fk = fake();
        let r = run(&p, &caps, &mut fk, &opts, &state);
        assert!(r.ok(), "{r:?}");
        let names: Vec<&str> = fk.calls.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["view.convert.quantize", "view.convert.fidelity"]);
        assert_eq!(fk.calls[1].1.get("quant").and_then(Json::as_str), Some("/o.gguf"));
        assert_eq!(fk.calls[1].1.get("base").and_then(Json::as_str), Some("/m"));
        let s = state.lock().unwrap();
        assert_eq!(s.status(c), Status::Done);
        assert_eq!(s.blocks[&c].output("result"), Some(&Json::Bool(true)));
        drop(s);
        // Same inputs again: both long blocks come from the cache.
        let mut fk2 = fake();
        let r2 = run(&p, &caps, &mut fk2, &opts, &state);
        assert_eq!((r2.cached, fk2.calls.len()), (2, 0));
        // Change a parameter downstream: only fidelity runs again.
        let mut p2 = p.clone();
        p2.node_mut(f).unwrap().params.insert("ctx", 128);
        let mut fk3 = fake();
        run(&p2, &caps, &mut fk3, &opts, &state);
        assert_eq!(fk3.calls.len(), 1);
        // An override of the Parameter invalidates everything downstream of it.
        let o2 = Opts { overrides: vec![("model".into(), Json::from("/other"))], cache: opts.cache.clone(), ..Default::default() };
        let mut fk4 = fake();
        run(&p2, &caps, &mut fk4, &o2, &state);
        assert_eq!(fk4.calls.len(), 2);
        assert_eq!(fk4.calls[0].1.get("input").and_then(Json::as_str), Some("/other"));
        // Run one block (uses the last run's inputs) and run up to a block.
        let fresh = Opts::default();
        let mut fk5 = fake();
        run(&p2, &caps, &mut fk5, &Opts { target: Target::Only(f), cache: fresh.cache.clone(), ..Default::default() }, &state);
        assert_eq!(fk5.calls.len(), 1);
        assert_eq!(fk5.calls[0].1.get("base").and_then(Json::as_str), Some("/other"));
        let mut fk6 = fake();
        let st2: Shared = Default::default();
        run(&p2, &caps, &mut fk6, &Opts { target: Target::UpTo(q), ..Default::default() }, &st2);
        assert_eq!(fk6.calls.len(), 1);
        // Nothing open: the block's own model argument is opened first.
        let mut fk7 = Fake { open: None, ..fake() };
        run(&p2, &caps, &mut fk7, &Opts::default(), &Default::default());
        assert_eq!(fk7.calls.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["model.open", "view.convert.quantize", "view.convert.fidelity"]);
        assert_eq!(fk7.calls[0].1.get("path").and_then(Json::as_str), Some("/m"));
        assert_eq!(st2.lock().unwrap().status(f), Status::Idle);
    }

    #[test]
    fn failure_skips_downstream_and_cancel_stops() {
        let caps = crate::catalog::standard();
        let (p, _m, q, f, c) = graph();
        let state: Shared = Default::default();
        let mut fk = fake();
        fk.fail = Some("view.convert.quantize".into());
        let r = run(&p, &caps, &mut fk, &Opts::default(), &state);
        assert_eq!(r.failed, 1);
        let s = state.lock().unwrap();
        assert!(matches!(s.status(q), Status::Failed(e) if e.contains("it broke")));
        assert!(matches!(s.status(f), Status::Skipped(_)));
        assert!(matches!(s.status(c), Status::Skipped(_)));
        drop(s);
        let flag = Arc::new(AtomicBool::new(false));
        let mut fk2 = fake();
        fk2.cancel_on = Some(("view.convert.quantize".into(), flag.clone()));
        let st: Shared = Default::default();
        let r = run(&p, &caps, &mut fk2, &Opts { cancel: flag, ..Default::default() }, &st);
        assert!(r.cancelled);
        assert_eq!(fk2.calls.len(), 1);
        assert_eq!(st.lock().unwrap().status(f), Status::Cancelled);
    }

    #[test]
    fn for_each_and_if() {
        let caps = crate::catalog::standard();
        let mut p = Pipeline::new("loop");
        let list = p.add(Node::new(0, BlockKind::Constant, 0.0, 0.0).with("value", Json::Array(vec!["Q8_0".into(), "Q4_K_M".into()])));
        let each = p.add(Node::new(0, BlockKind::ForEach, 100.0, 0.0));
        p.connect(list, "value", each, "list");
        let q = p.add_cap("view.convert.quantize", 200.0, 0.0, obj! { "input" => "/m", "output" => "/o.gguf" });
        p.connect(each, "item", q, "preset");
        let cond = p.add(Node::new(0, BlockKind::Constant, 0.0, 200.0).with("value", false));
        let iff = p.add(Node::new(0, BlockKind::If, 100.0, 200.0));
        p.connect(cond, "value", iff, "condition");
        let yes = p.add_cap("view.benchmark.start", 200.0, 200.0, Json::object());
        p.connect(iff, "then", yes, "after");
        let no = p.add_cap("view.convert.read", 200.0, 300.0, Json::object());
        p.connect(iff, "else", no, "after");
        assert!(p.validate(&caps).iter().all(|i| !i.error), "{:?}", p.validate(&caps));
        let state: Shared = Default::default();
        let mut fk = fake();
        let r = run(&p, &caps, &mut fk, &Opts::default(), &state);
        assert!(r.ok(), "{r:?}");
        let presets: Vec<&str> = fk.calls.iter().filter(|(n, _)| n == "view.convert.quantize").map(|(_, a)| a.get("preset").and_then(Json::as_str).unwrap()).collect();
        assert_eq!(presets, ["Q8_0", "Q4_K_M"]);
        let s = state.lock().unwrap();
        assert_eq!(s.blocks[&q].output("result").and_then(Json::as_array).map(|a| a.len()), Some(2));
        assert!(matches!(s.status(yes), Status::Skipped(_)));
        assert_eq!(s.status(no), Status::Done);
    }

    #[test]
    fn blocks_recursive_meta_executors_inside_pipelines() {
        for bad in [
            "pipeline.run",
            "pipeline_run",
            "pipeline.run_script",
            "pipeline_run_script",
            "view.script_console.run",
            "view_script_console_run",
            "view.plugins.run",
            "view_plugins_run",
            "assistant.open",
            "assistant_open",
        ] {
            assert!(is_blocked_in_pipeline(bad), "{bad} must be blocked in pipelines");
        }
        assert!(!is_blocked_in_pipeline("workspace.get"));
        assert!(!is_blocked_in_pipeline("view.convert.quantize"));
    }
}
