//! The agents & prompt-engineering lab (ROADMAP 6t): one data model for a run of prompts and
//! agent work — nodes (prompt parts, agents, model requests, tool calls, gates, plans, diffs,
//! error watchers, queues, verdicts), the wires between them (what passed and when), a run log
//! and token counts — filled live by the assistant (`live`), from canvas pipeline records
//! (`from_pipeline`), from local-model experiments, and from imported traces (`import`).
//! Runs are saved as JSON (`save` / `load`) and replayed by time: every node and wire carries
//! the second it happened, so the view can scrub any run.

pub mod import;
pub mod layout;
pub mod prompt;

use modeldive_core::{obj, Json};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Prompt,
    Agent,
    Model,
    Tool,
    Gate,
    Plan,
    Diff,
    Watcher,
    Queue,
    Verdict,
}

impl Kind {
    pub const ALL: [Kind; 10] = [Kind::Prompt, Kind::Agent, Kind::Model, Kind::Tool, Kind::Gate, Kind::Plan, Kind::Diff, Kind::Watcher, Kind::Queue, Kind::Verdict];
    pub fn slug(self) -> &'static str {
        match self {
            Kind::Prompt => "prompt",
            Kind::Agent => "agent",
            Kind::Model => "model",
            Kind::Tool => "tool",
            Kind::Gate => "gate",
            Kind::Plan => "plan",
            Kind::Diff => "diff",
            Kind::Watcher => "watcher",
            Kind::Queue => "queue",
            Kind::Verdict => "verdict",
        }
    }
    pub fn from_slug(s: &str) -> Kind {
        Kind::ALL.iter().copied().find(|k| k.slug() == s).unwrap_or(Kind::Tool)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Waiting,
    Running,
    Done,
    Failed,
}

impl State {
    pub fn slug(self) -> &'static str {
        match self {
            State::Waiting => "waiting",
            State::Running => "running",
            State::Done => "done",
            State::Failed => "failed",
        }
    }
    pub fn from_slug(s: &str) -> State {
        match s {
            "waiting" => State::Waiting,
            "running" => State::Running,
            "failed" => State::Failed,
            _ => State::Done,
        }
    }
}

/// Token counts of one model request (Anthropic's split: plain input, cache write, cache read).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tokens {
    pub input: i64,
    pub output: i64,
    pub cache_write: i64,
    pub cache_read: i64,
}

impl Tokens {
    pub fn add(&mut self, o: &Tokens) {
        self.input += o.input;
        self.output += o.output;
        self.cache_write += o.cache_write;
        self.cache_read += o.cache_read;
    }
    pub fn total_in(&self) -> i64 {
        self.input + self.cache_write + self.cache_read
    }
    pub fn total(&self) -> i64 {
        self.total_in() + self.output
    }
    /// Dollars at `model`'s list prices (the assistant's table); None for unknown models.
    pub fn cost(&self, model: &str) -> Option<f64> {
        crate::assistant::Usage { requests: 1, input: self.input, output: self.output, cache_write: self.cache_write, cache_read: self.cache_read }.cost(model)
    }
}

/// The model the "all top model" baseline prices every request at.
pub const BASELINE_MODEL: &str = "claude-opus-5";

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Port {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: usize,
    pub kind: Kind,
    pub title: String,
    /// Role or model under the title ("worker · main session", "claude-sonnet-5-5").
    pub sub: String,
    pub state: State,
    pub ins: Vec<Port>,
    pub outs: Vec<Port>,
    /// The full input and output, for the inspector.
    pub input: String,
    pub output: String,
    /// Seconds from the run's start.
    pub t0: f64,
    pub t1: f64,
    pub model: String,
    pub tokens: Tokens,
    pub retries: u32,
    /// The agent (node id) this node works for; the dispatch panel groups by it.
    pub agent: Option<usize>,
    /// Short status chips ("passes", "reviewed", "done?").
    pub chips: Vec<String>,
}

impl Node {
    pub fn new(id: usize, kind: Kind, title: &str, t: f64) -> Node {
        Node { id, kind, title: title.into(), sub: String::new(), state: State::Running, ins: Vec::new(), outs: Vec::new(), input: String::new(), output: String::new(), t0: t, t1: t, model: String::new(), tokens: Tokens::default(), retries: 0, agent: None, chips: Vec::new() }
    }
    pub fn cost(&self) -> f64 {
        if self.model.is_empty() {
            0.0
        } else {
            self.tokens.cost(&self.model).unwrap_or(0.0)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub label: String,
    /// What passed along the wire (shown when hovered).
    pub payload: String,
    pub t: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogLine {
    pub t: f64,
    pub model: String,
    pub event: String,
    pub result: String,
    pub retries: u32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Run {
    pub id: String,
    pub title: String,
    /// "assistant", "pipeline", "local", "otel", "langsmith", "claude-code", "sample".
    pub source: String,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub log: Vec<LogLine>,
    /// Still being written (the live assistant run).
    pub live: bool,
    /// Seconds the run lasted (or so far).
    pub duration: f64,
    pub when: String,
}

/// Cut long text for storage and wires.
pub fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut o: String = s.chars().take(n).collect();
        o.push('…');
        o
    }
}

/// "12.3k" for counts.
pub fn kfmt(n: i64) -> String {
    if n.abs() >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n.abs() >= 10_000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

pub fn money(d: f64) -> String {
    let d = d.max(0.0);
    if d >= 10.0 {
        format!("${d:.2}")
    } else if d >= 0.01 {
        format!("${d:.3}")
    } else {
        format!("${d:.4}")
    }
}

/// One model's share of a run (the bottom strip's per-model panel).
#[derive(Debug, Clone, Default)]
pub struct ModelStat {
    pub model: String,
    pub role: String,
    pub requests: usize,
    pub running: bool,
    pub failed: usize,
    pub tokens: Tokens,
    pub cost: f64,
    /// Seconds of requests (load = busy / duration).
    pub busy: f64,
    /// Tokens per request in order (sparkline).
    pub spark: Vec<f32>,
}

impl ModelStat {
    /// Blended dollars per million tokens.
    pub fn per_m(&self) -> f64 {
        let t = self.tokens.total();
        if t == 0 {
            0.0
        } else {
            self.cost / t as f64 * 1e6
        }
    }
}

impl Run {
    pub fn new(source: &str, title: &str) -> Run {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        Run { id: format!("{source}-{stamp}"), title: title.into(), source: source.into(), when: crate::bench::now_string(), ..Default::default() }
    }

    pub fn add(&mut self, mut n: Node) -> usize {
        n.id = self.nodes.len();
        let id = n.id;
        self.duration = self.duration.max(n.t1);
        self.nodes.push(n);
        id
    }

    pub fn wire(&mut self, from: usize, to: usize, label: &str, payload: &str, t: f64) {
        if from < self.nodes.len() && to < self.nodes.len() && from != to {
            self.edges.push(Edge { from, to, label: label.into(), payload: clip(payload, 4000), t });
        }
    }

    pub fn log(&mut self, t: f64, model: &str, event: &str, result: &str, retries: u32) {
        self.log.push(LogLine { t, model: model.into(), event: event.into(), result: clip(result, 300), retries });
    }

    /// Per model, in order of first use. The first model is the main session; models that only
    /// work for sub-agents are scouts; a model that is asked rarely next to a busier one is the
    /// advisor.
    pub fn models(&self, upto: f64) -> Vec<ModelStat> {
        let mut out: Vec<ModelStat> = Vec::new();
        for n in self.nodes.iter().filter(|n| n.kind == Kind::Model && n.t0 <= upto) {
            let i = match out.iter().position(|m| m.model == n.model) {
                Some(i) => i,
                None => {
                    out.push(ModelStat { model: n.model.clone(), ..Default::default() });
                    out.len() - 1
                }
            };
            let m = &mut out[i];
            m.requests += 1;
            m.running |= n.state == State::Running && n.t1 >= upto - 1e-9;
            m.failed += (n.state == State::Failed) as usize;
            m.tokens.add(&n.tokens);
            m.cost += n.cost();
            m.busy += (n.t1.min(upto) - n.t0).max(0.0);
            m.spark.push(n.tokens.total() as f32);
            if m.role.is_empty() && !n.sub.is_empty() {
                m.role = n.sub.clone();
            }
        }
        let most = out.iter().map(|m| m.requests).max().unwrap_or(0);
        for (i, m) in out.iter_mut().enumerate() {
            if m.role.is_empty() {
                m.role = if i == 0 { "worker · main session".into() } else if m.requests * 4 <= most { "boss · advisor".into() } else { "scout".into() };
            }
        }
        out
    }

    /// (seconds, cost so far, cost if every request had gone to the top model) at each request end.
    pub fn cost_curve(&self, upto: f64) -> Vec<(f64, f64, f64)> {
        let mut reqs: Vec<&Node> = self.nodes.iter().filter(|n| n.kind == Kind::Model && n.t1 <= upto + 1e-9).collect();
        reqs.sort_by(|a, b| a.t1.partial_cmp(&b.t1).unwrap_or(std::cmp::Ordering::Equal));
        let (mut c, mut b) = (0.0, 0.0);
        let mut out = vec![(0.0, 0.0, 0.0)];
        for n in reqs {
            c += n.cost();
            b += n.tokens.cost(BASELINE_MODEL).unwrap_or(0.0);
            out.push((n.t1, c, b));
        }
        out
    }

    pub fn tokens(&self, upto: f64) -> Tokens {
        let mut t = Tokens::default();
        for n in self.nodes.iter().filter(|n| n.kind == Kind::Model && n.t0 <= upto) {
            t.add(&n.tokens);
        }
        t
    }

    pub fn to_json(&self) -> Json {
        let ports = |p: &[Port]| Json::Array(p.iter().map(|p| obj! { "name" => p.name.clone(), "value" => p.value.clone() }).collect());
        let nodes = self
            .nodes
            .iter()
            .map(|n| {
                obj! {
                    "id" => n.id, "kind" => n.kind.slug(), "title" => n.title.clone(), "sub" => n.sub.clone(), "state" => n.state.slug(),
                    "ins" => ports(&n.ins), "outs" => ports(&n.outs), "input" => clip(&n.input, 20000), "output" => clip(&n.output, 20000),
                    "t0" => n.t0, "t1" => n.t1, "model" => n.model.clone(),
                    "tokens" => obj! { "input" => n.tokens.input, "output" => n.tokens.output, "cache_write" => n.tokens.cache_write, "cache_read" => n.tokens.cache_read },
                    "retries" => n.retries as i64, "agent" => n.agent.map(Json::from).unwrap_or(Json::Null),
                    "chips" => Json::Array(n.chips.iter().map(|c| Json::from(c.clone())).collect()),
                }
            })
            .collect();
        let edges = self.edges.iter().map(|e| obj! { "from" => e.from, "to" => e.to, "label" => e.label.clone(), "payload" => e.payload.clone(), "t" => e.t }).collect();
        let log = self.log.iter().map(|l| obj! { "t" => l.t, "model" => l.model.clone(), "event" => l.event.clone(), "result" => l.result.clone(), "retries" => l.retries as i64 }).collect();
        obj! { "format" => "modeldive-agentrun-1", "id" => self.id.clone(), "title" => self.title.clone(), "source" => self.source.clone(), "when" => self.when.clone(), "duration" => self.duration, "nodes" => Json::Array(nodes), "edges" => Json::Array(edges), "log" => Json::Array(log) }
    }

    pub fn from_json(j: &Json) -> Option<Run> {
        if j.get("format").and_then(Json::as_str) != Some("modeldive-agentrun-1") {
            return None;
        }
        let s = |o: &Json, k: &str| o.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let f = |o: &Json, k: &str| o.get(k).and_then(Json::as_f64).unwrap_or(0.0);
        let i = |o: &Json, k: &str| o.get(k).and_then(Json::as_i64).unwrap_or(0);
        let ports = |o: Option<&Json>| o.and_then(Json::as_array).map(|a| a.iter().map(|p| Port { name: s(p, "name"), value: s(p, "value") }).collect()).unwrap_or_default();
        let mut run = Run { id: s(j, "id"), title: s(j, "title"), source: s(j, "source"), when: s(j, "when"), duration: f(j, "duration"), ..Default::default() };
        for n in j.get("nodes")?.as_array()? {
            let tk = n.get("tokens").cloned().unwrap_or_default();
            run.nodes.push(Node {
                id: run.nodes.len(),
                kind: Kind::from_slug(&s(n, "kind")),
                title: s(n, "title"),
                sub: s(n, "sub"),
                state: State::from_slug(&s(n, "state")),
                ins: ports(n.get("ins")),
                outs: ports(n.get("outs")),
                input: s(n, "input"),
                output: s(n, "output"),
                t0: f(n, "t0"),
                t1: f(n, "t1"),
                model: s(n, "model"),
                tokens: Tokens { input: i(&tk, "input"), output: i(&tk, "output"), cache_write: i(&tk, "cache_write"), cache_read: i(&tk, "cache_read") },
                retries: i(n, "retries").max(0) as u32,
                agent: n.get("agent").and_then(Json::as_i64).map(|a| a as usize),
                chips: n.get("chips").and_then(Json::as_array).map(|a| a.iter().filter_map(|c| c.as_str().map(String::from)).collect()).unwrap_or_default(),
            });
        }
        for e in j.get("edges").and_then(Json::as_array).unwrap_or(&[]) {
            run.edges.push(Edge { from: i(e, "from") as usize, to: i(e, "to") as usize, label: s(e, "label"), payload: s(e, "payload"), t: f(e, "t") });
        }
        run.edges.retain(|e| e.from < run.nodes.len() && e.to < run.nodes.len());
        for l in j.get("log").and_then(Json::as_array).unwrap_or(&[]) {
            run.log.push(LogLine { t: f(l, "t"), model: s(l, "model"), event: s(l, "event"), result: s(l, "result"), retries: i(l, "retries").max(0) as u32 });
        }
        Some(run)
    }
}

// ---------------------------------------------------------------------------------------------
// Saved runs

pub fn runs_dir() -> std::path::PathBuf {
    crate::settings::dir().join("agentlab").join("runs")
}

/// Save a run (recording); returns the file.
pub fn save(run: &Run) -> Option<std::path::PathBuf> {
    let d = runs_dir();
    std::fs::create_dir_all(&d).ok()?;
    let name: String = run.id.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    let p = d.join(format!("{name}.json"));
    std::fs::write(&p, run.to_json().to_compact()).ok()?;
    Some(p)
}

/// Saved runs, newest first: (file, title, source, when).
pub fn saved() -> Vec<(std::path::PathBuf, String, String, String)> {
    let mut out: Vec<(std::path::PathBuf, String, String, String)> = std::fs::read_dir(runs_dir())
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                .filter_map(|e| {
                    let j = Json::parse(&std::fs::read_to_string(e.path()).ok()?).ok()?;
                    let g = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
                    Some((e.path(), g("title"), g("source"), g("when")))
                })
                .collect()
        })
        .unwrap_or_default();
    out.sort_by(|a, b| b.3.cmp(&a.3).then(b.0.cmp(&a.0)));
    out
}

/// Read a run from any supported file: a saved run, an OpenTelemetry export, LangSmith runs or a
/// Claude Code / Agent SDK transcript.
pub fn load(path: &std::path::Path) -> Result<Run, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    import::any(&text, &name)
}

// ---------------------------------------------------------------------------------------------
// Canvas pipelines

/// A canvas pipeline record (`results.jsonl`, kind "pipeline") as a run: blocks become nodes,
/// wires the pipeline's edges, calls the log. Block times are laid end to end in call order
/// (the record keeps seconds per block, not start times).
pub fn from_pipeline(rec: &crate::results::Record) -> Option<Run> {
    let p = rec.detail.get("pipeline")?;
    let mut run = Run::new("pipeline", &rec.title);
    run.id = rec.id.clone();
    run.when = rec.when.clone();
    let blocks = rec.detail.get("blocks").and_then(Json::as_array).unwrap_or(&[]);
    let mut ids = std::collections::HashMap::new();
    let mut t = 0.0;
    for n in p.get("nodes").and_then(Json::as_array).unwrap_or(&[]) {
        let bid = n.get("id").and_then(Json::as_i64).unwrap_or(-1);
        let b = blocks.iter().find(|b| b.get("id").and_then(Json::as_i64) == Some(bid));
        let secs = b.and_then(|b| b.get("seconds")).and_then(Json::as_f64).unwrap_or(0.0);
        let status = b.and_then(|b| b.get("status")).and_then(Json::as_str).unwrap_or("idle");
        let kind = n.get("block").and_then(Json::as_str).unwrap_or("block").to_string();
        let title = n.get("title").and_then(Json::as_str).filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(|| kind.clone());
        let k = if kind.contains("compare") || kind.contains("if") { Kind::Gate } else if kind.contains("eval") || kind.contains("bench") { Kind::Verdict } else if kind.contains("each") { Kind::Queue } else if kind.contains("param") || kind.contains("const") || kind.contains("note") { Kind::Prompt } else { Kind::Tool };
        let mut node = Node::new(0, k, &title, t);
        node.t1 = t + secs;
        t += secs;
        node.sub = kind;
        node.state = match status {
            "failed" => State::Failed,
            "running" | "queued" => State::Running,
            "idle" | "skipped" | "cancelled" => State::Waiting,
            _ => State::Done,
        };
        node.input = n.get("params").map(Json::to_pretty).unwrap_or_default();
        if let Some(e) = b.and_then(|b| b.get("error")).and_then(Json::as_str).filter(|e| !e.is_empty()) {
            node.output = e.to_string();
        }
        node.chips.push(status.to_string());
        ids.insert(bid, run.add(node));
    }
    for e in p.get("edges").and_then(Json::as_array).unwrap_or(&[]) {
        let a = e.get("from").and_then(Json::as_i64).and_then(|x| ids.get(&x)).copied();
        let b = e.get("to").and_then(Json::as_i64).and_then(|x| ids.get(&x)).copied();
        if let (Some(a), Some(b)) = (a, b) {
            let tt = run.nodes[a].t1;
            let label = e.get("out").and_then(Json::as_str).unwrap_or("result").to_string();
            let input = e.get("in").and_then(Json::as_str).unwrap_or("").to_string();
            run.nodes[b].ins.push(Port { name: input.clone(), value: String::new() });
            run.nodes[a].outs.push(Port { name: label.clone(), value: String::new() });
            run.wire(a, b, &label, &format!("{label} → {input}"), tt);
        }
    }
    for c in rec.detail.get("calls").and_then(Json::as_array).unwrap_or(&[]) {
        let node = c.get("node").and_then(Json::as_i64).and_then(|x| ids.get(&x)).copied();
        let tt = node.map(|n| run.nodes[n].t1).unwrap_or(0.0);
        let name = c.get("name").and_then(Json::as_str).unwrap_or("");
        let ok = c.get("ok").and_then(Json::as_bool).unwrap_or(false);
        run.log(tt, "pipeline", name, if ok { "ok" } else { "failed" }, 0);
    }
    run.duration = t;
    Some(run)
}

/// Any results-history record as a trace (ROADMAP F49): canvas pipelines block by block, and
/// runs made of catalog calls (guided investigations, model surgery) call by call. None when the
/// record has neither.
pub fn from_record(rec: &crate::results::Record) -> Option<Run> {
    if let Some(r) = from_pipeline(rec) {
        return Some(r);
    }
    let steps = rec.detail.get("steps").and_then(Json::as_array)?;
    let mut run = Run::new(&rec.kind, &rec.title);
    run.id = rec.id.clone();
    run.when = rec.when.clone();
    let mut t = 0.0;
    let mut first = Node::new(0, Kind::Prompt, &clip(rec.detail.get("request").and_then(Json::as_str).unwrap_or(&rec.title), 60), 0.0);
    first.output = rec.detail.get("request").and_then(Json::as_str).unwrap_or(&rec.title).to_string();
    first.chips.push(rec.kind.clone());
    let mut prev = run.add(first);
    for s in steps {
        let call = s.get("call").or_else(|| s.get("tool")).and_then(Json::as_str).unwrap_or("call");
        let status = s.get("status").and_then(Json::as_str).unwrap_or("done");
        let secs = s.get("seconds").and_then(Json::as_f64).filter(|x| *x > 0.0).unwrap_or(1.0);
        let k = if call.ends_with(".check") || call.ends_with(".parity") { Kind::Gate } else { Kind::Tool };
        let mut node = Node::new(0, k, call, t);
        node.t1 = t + secs;
        node.sub = s.get("why").and_then(Json::as_str).unwrap_or("").to_string();
        node.input = s.get("args").map(Json::to_pretty).unwrap_or_default();
        node.output = s.get("summary").and_then(Json::as_str).unwrap_or("").to_string();
        node.state = match status {
            "failed" => State::Failed,
            "running" => State::Running,
            "waiting" | "planned" | "declined" => State::Waiting,
            _ => State::Done,
        };
        node.chips.push(status.to_string());
        let id = run.add(node);
        let payload = run.nodes[prev].output.chars().take(200).collect::<String>();
        run.wire(prev, id, "then", &payload, t);
        run.log(t + secs, &rec.kind, call, status, 0);
        t += secs;
        prev = id;
    }
    if let Some(p) = rec.detail.get("parity").filter(|p| !p.is_null()) {
        let mut v = Node::new(0, Kind::Verdict, p.get("verdict").and_then(Json::as_str).unwrap_or("parity"), t);
        v.t1 = t;
        v.output = p.to_pretty();
        v.state = if p.get("pass").and_then(Json::as_bool) == Some(false) { State::Failed } else { State::Done };
        let id = run.add(v);
        run.wire(prev, id, "parity", "", t);
    }
    run.duration = t;
    Some(run)
}

/// Kinds of results-history records that open as a trace.
pub fn traceable(rec: &crate::results::Record) -> bool {
    rec.kind == "pipeline" || rec.detail.get("steps").and_then(Json::as_array).is_some_and(|a| !a.is_empty())
}

/// A run another part of the app asked the lab to show ("live", "result:ID", …); the lab takes it
/// on its next frame.
static REQUEST: Mutex<Option<String>> = Mutex::new(None);
pub fn request_open(key: &str) {
    if let Ok(mut g) = REQUEST.lock() {
        *g = Some(key.to_string());
    }
}
pub fn take_request() -> Option<String> {
    REQUEST.lock().ok()?.take()
}

// ---------------------------------------------------------------------------------------------
// The live bus: the assistant writes its run here as it happens (main thread, from its event
// pump), the lab draws it. Cheap: a lock per event.

static LIVE: Mutex<Option<LiveRun>> = Mutex::new(None);
static FINISHED: Mutex<Vec<Run>> = Mutex::new(Vec::new());
static VERSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct LiveRun {
    run: Run,
    start: std::time::Instant,
    /// The model request being answered now.
    current: Option<usize>,
    /// Tool call id → node.
    calls: Vec<(String, usize)>,
    /// Prompt part nodes of this question.
    parts: Vec<usize>,
    /// Results of the last round, wired into the next request.
    feed: Vec<usize>,
    round: usize,
    model: String,
    queue: Option<usize>,
    watcher: Option<usize>,
    record: bool,
}

impl LiveRun {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn request(&mut self) {
        let t = self.now();
        self.round += 1;
        let mut n = Node::new(0, Kind::Model, &format!("{} · {}", short_model(&self.model), self.round), t);
        n.model = self.model.clone();
        n.sub = "worker · main session".into();
        n.ins = vec![Port { name: "prompt".into(), value: String::new() }];
        let id = self.run.add(n);
        let srcs: Vec<usize> = if self.round == 1 { self.parts.clone() } else { std::mem::take(&mut self.feed) };
        for s in srcs {
            let (label, payload) = (self.run.nodes[s].title.clone(), self.run.nodes[s].output.clone());
            self.run.wire(s, id, &label, &payload, t);
        }
        self.current = Some(id);
        let m = self.model.clone();
        self.run.log(t, &m, &format!("request {}", self.round), "sent", 0);
    }
}

pub fn version() -> u64 {
    VERSION.load(std::sync::atomic::Ordering::Relaxed)
}

fn bump() {
    VERSION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn short_model(m: &str) -> String {
    m.trim_start_matches("claude-").to_string()
}

/// A copy of the live run (None before the first question of this session).
pub fn live_run() -> Option<Run> {
    LIVE.lock().ok()?.as_ref().map(|l| {
        let mut r = l.run.clone();
        if r.live {
            r.duration = l.now();
        }
        r
    })
}

/// Finished assistant runs of this session, oldest first.
pub fn finished() -> Vec<Run> {
    FINISHED.lock().map(|f| f.clone()).unwrap_or_default()
}

/// Recording: save every finished assistant run under `<settings>/agentlab/runs`.
static RECORD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn set_record(on: bool) {
    RECORD.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn recording() -> bool {
    RECORD.load(std::sync::atomic::Ordering::Relaxed)
}

/// The hooks the assistant calls.
pub mod live {
    use super::*;

    fn with(f: impl FnOnce(&mut LiveRun)) {
        if let Ok(mut g) = LIVE.lock() {
            if let Some(l) = g.as_mut() {
                if l.run.live {
                    f(l);
                    bump();
                }
            }
        }
    }

    /// A question was sent: a new run with its prompt parts (name, text) and the first request.
    pub fn question(model: &str, provider: &str, parts: &[(&str, String)]) {
        let Ok(mut g) = LIVE.lock() else { return };
        if let Some(old) = g.take() {
            if old.run.live {
                let mut r = old.run;
                r.live = false;
                push_finished(r, old.record);
            }
        }
        let q = parts.iter().rev().find(|p| p.0 == "user").map(|p| p.1.clone()).unwrap_or_default();
        let mut run = Run::new("assistant", &clip(q.lines().next().unwrap_or(""), 60));
        run.live = true;
        let mut l = LiveRun { run, start: std::time::Instant::now(), current: None, calls: Vec::new(), parts: Vec::new(), feed: Vec::new(), round: 0, model: model.to_string(), queue: None, watcher: None, record: recording() };
        let mut agent = Node::new(0, Kind::Agent, "assistant", 0.0);
        agent.sub = provider.to_string();
        agent.model = String::new();
        agent.input = q.clone();
        agent.outs = vec![Port { name: "question".into(), value: clip(&q, 40) }];
        let a = l.run.add(agent);
        for (name, text) in parts {
            let mut n = Node::new(0, Kind::Prompt, name, 0.0);
            n.state = State::Done;
            n.output = text.clone();
            let est = prompt::estimate_tokens(text);
            n.outs = vec![Port { name: "tokens≈".into(), value: kfmt(est as i64) }];
            n.agent = Some(a);
            let id = l.run.add(n);
            if *name == "user" {
                l.run.wire(a, id, "question", &q, 0.0);
            }
            l.parts.push(id);
        }
        l.request();
        *g = Some(l);
        bump();
    }

    pub fn text(delta: &str) {
        with(|l| {
            if let Some(c) = l.current {
                let t = l.now();
                let n = &mut l.run.nodes[c];
                n.output.push_str(delta);
                n.t1 = t;
            }
        });
    }

    /// Token counts of the request answered last.
    pub fn usage(input: i64, output: i64, cache_write: i64, cache_read: i64) {
        with(|l| {
            let t = l.now();
            if let Some(c) = l.current {
                let n = &mut l.run.nodes[c];
                n.tokens = Tokens { input, output, cache_write, cache_read };
                n.t1 = t;
                n.state = State::Done;
                n.outs = vec![Port { name: "in".into(), value: kfmt(input + cache_write + cache_read) }, Port { name: "out".into(), value: kfmt(output) }, Port { name: "cache".into(), value: kfmt(cache_read) }];
                let m = l.model.clone();
                let r = format!("{} in · {} out · {} cached · {}", kfmt(input + cache_write + cache_read), kfmt(output), kfmt(cache_read), money(n.cost()));
                l.run.log(t, &m, &format!("answer {}", l.round), &r, 0);
            }
        });
    }

    /// The model asked for tools: (id, name, arguments).
    pub fn calls(calls: &[(String, String, String)]) {
        with(|l| {
            let t = l.now();
            let Some(c) = l.current else { return };
            l.run.nodes[c].state = State::Done;
            l.run.nodes[c].t1 = t;
            l.run.nodes[c].chips = vec!["tool_use".into()];
            let q = match l.queue {
                Some(q) => q,
                None => {
                    let mut n = Node::new(0, Kind::Queue, "catalog queue", t);
                    n.sub = "one call at a time".into();
                    let id = l.run.add(n);
                    l.queue = Some(id);
                    id
                }
            };
            l.run.nodes[q].state = State::Running;
            l.run.nodes[q].outs = vec![Port { name: "waiting".into(), value: calls.len().to_string() }];
            let ids: Vec<String> = calls.iter().map(|c| c.1.clone()).collect();
            l.run.wire(c, q, "tool_use", &ids.join(", "), t);
            for (id, name, args) in calls {
                let mut n = Node::new(0, Kind::Tool, name, t);
                n.input = args.clone();
                n.ins = vec![Port { name: "args".into(), value: clip(args, 40) }];
                n.agent = Some(0);
                let nid = l.run.add(n);
                l.run.wire(q, nid, name, args, t);
                l.calls.push((id.clone(), nid));
                let m = l.model.clone();
                l.run.log(t, &m, &format!("tool {name}"), "queued", 0);
            }
        });
    }

    /// Results came back from the app; the next request starts.
    pub fn results(results: &[(String, String)]) {
        with(|l| {
            let t = l.now();
            for (id, content) in results {
                let Some(&(_, nid)) = l.calls.iter().find(|c| &c.0 == id) else { continue };
                let failed = content.starts_with("error") || content.starts_with("Error");
                {
                    let n = &mut l.run.nodes[nid];
                    n.output = content.clone();
                    n.t1 = t;
                    n.state = if failed { State::Failed } else { State::Done };
                    n.outs = vec![Port { name: "result".into(), value: clip(content.lines().next().unwrap_or(""), 40) }];
                }
                let name = l.run.nodes[nid].title.clone();
                let m = l.model.clone();
                l.run.log(t, &m, &format!("tool {name}"), if failed { content } else { "ok" }, 0);
                if failed {
                    let w = match l.watcher {
                        Some(w) => w,
                        None => {
                            let n = Node::new(0, Kind::Watcher, "error watcher", t);
                            let w = l.run.add(n);
                            l.watcher = Some(w);
                            w
                        }
                    };
                    l.run.wire(nid, w, "error", content, t);
                    let k = l.run.edges.iter().filter(|e| e.to == w).count();
                    l.run.nodes[w].outs = vec![Port { name: "errors".into(), value: k.to_string() }];
                    l.run.nodes[w].t1 = t;
                }
                l.feed.push(nid);
            }
            if let Some(q) = l.queue {
                l.run.nodes[q].state = State::Done;
                l.run.nodes[q].t1 = t;
                l.run.nodes[q].outs = vec![Port { name: "waiting".into(), value: "0".into() }];
            }
            l.request();
        });
    }

    fn finish(ok: bool, why: &str) {
        let Ok(mut g) = LIVE.lock() else { return };
        let Some(l) = g.as_mut() else { return };
        if !l.run.live {
            return;
        }
        let t = l.now();
        if let Some(c) = l.current {
            let n = &mut l.run.nodes[c];
            n.t1 = t;
            n.state = if ok { State::Done } else { State::Failed };
            if !ok {
                n.output.push_str(&format!("\n⚠ {why}"));
            }
        }
        let mut v = Node::new(0, Kind::Verdict, if ok { "answer" } else { "failed" }, t);
        v.state = if ok { State::Done } else { State::Failed };
        let text = l.current.map(|c| l.run.nodes[c].output.clone()).unwrap_or_default();
        v.input = text.clone();
        v.chips = vec![if ok { "done".into() } else { "error".into() }];
        let vid = l.run.add(v);
        if let Some(c) = l.current {
            l.run.wire(c, vid, "answer", &text, t);
        }
        let m = l.model.clone();
        l.run.log(t, &m, "done", if ok { "answer" } else { why }, 0);
        l.run.live = false;
        l.run.duration = t;
        push_finished(l.run.clone(), l.record);
        bump();
    }

    pub fn done() {
        finish(true, "");
    }
    pub fn failed(why: &str) {
        finish(false, why);
    }
}

fn push_finished(run: Run, record: bool) {
    if record {
        save(&run);
    }
    if let Ok(mut f) = FINISHED.lock() {
        f.push(run);
        if f.len() > 50 {
            f.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_json_round_trips() {
        let mut r = Run::new("test", "t");
        let mut a = Node::new(0, Kind::Model, "m", 0.5);
        a.model = "claude-sonnet-5-5".into();
        a.tokens = Tokens { input: 10, output: 20, cache_write: 1000, cache_read: 50_000 };
        a.chips = vec!["done".into()];
        let a = r.add(a);
        let b = r.add(Node::new(0, Kind::Tool, "views_open", 1.0));
        r.wire(a, b, "tool_use", "{\"view\":\"Attention\"}", 1.0);
        r.log(1.0, "m", "tool", "ok", 2);
        let back = Run::from_json(&Json::parse(&r.to_json().to_compact()).unwrap()).unwrap();
        assert_eq!(back.nodes, r.nodes);
        assert_eq!(back.edges, r.edges);
        assert_eq!(back.log, r.log);
    }

    #[test]
    fn costs_follow_the_price_table() {
        // Sonnet 5.5: $2/M in, $10/M out, cache write 1.25×, cache read $0.10/M.
        let t = Tokens { input: 1_000_000, output: 100_000, cache_write: 0, cache_read: 1_000_000 };
        let c = t.cost("claude-sonnet-5-5").unwrap();
        assert!((c - (2.0 + 1.0 + 0.1)).abs() < 1e-9, "{c}");
        assert!(t.cost(BASELINE_MODEL).unwrap() > c);
    }

    #[test]
    fn live_hooks_build_a_graph() {
        set_record(false);
        live::question("claude-sonnet-5-5", "Anthropic", &[("tools", "x".repeat(400)), ("system", "be brief".into()), ("user", "what is layer 3?".into())]);
        live::text("Let me look.");
        live::usage(4, 90, 50_000, 0);
        live::calls(&[("c1".into(), "views_open".into(), "{\"view\":\"Attention\"}".into()), ("c2".into(), "view_attention_select".into(), "{}".into())]);
        live::results(&[("c1".into(), "ok".into()), ("c2".into(), "error: no such head".into())]);
        live::text("Done.");
        live::usage(2, 40, 100, 50_000);
        live::done();
        let r = live_run().unwrap();
        assert!(!r.live);
        let kinds: Vec<Kind> = r.nodes.iter().map(|n| n.kind).collect();
        assert_eq!(kinds.iter().filter(|k| **k == Kind::Model).count(), 2);
        assert_eq!(kinds.iter().filter(|k| **k == Kind::Tool).count(), 2);
        assert!(kinds.contains(&Kind::Watcher) && kinds.contains(&Kind::Verdict) && kinds.contains(&Kind::Queue));
        let m = r.models(f64::MAX);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].tokens.cache_read, 50_000);
        let curve = r.cost_curve(f64::MAX);
        assert!(curve.last().unwrap().2 > curve.last().unwrap().1);
    }
}
