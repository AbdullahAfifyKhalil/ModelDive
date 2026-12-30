//! Build → Canvas: the drag-and-drop pipeline editor (D12). Every capability of the catalog is a
//! block in the palette; wires are typed by the capabilities' schemas; the graph runs through the
//! catalog call path (`pipeline::exec`) with a status and a preview on every block.
//!
//! Editing: pan (scroll, or drag with ⌥), zoom (pinch, ⌘-scroll), drag blocks (snapped to the
//! grid), rubber-band and ⇧-click selection, wires dragged from an output to an input (refused
//! when the types do not fit or it would make a loop), copy/paste/duplicate, undo/redo,
//! align/distribute, groups, notes, a minimap, and keys for all of it. The graph stays left to
//! right in every language (the app's chart rule); the palette and the inspector mirror.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_ui::canvas::{Color, Grabbed, Rect};
use modeldive_ui::{ButtonKind, Font, Key, Ui};

use super::{ActionSpec, Section, View};
use crate::catalog::Capability;
use crate::components::{pill_width, small_pill};
use super::build_parts;
use crate::components::stagecraft::{self, Sign};
use crate::lang::{mark, tr, trf};
use crate::pipeline::exec::{self, Caller, Opts, Report, Shared, Status, Target};
use crate::pipeline::{self, templates, BlockKind, Group, Node, Pipeline, PortDef, PortTy};
use crate::Ctx;

const GRID: f32 = 20.0;
const BLOCK_W: f32 = 210.0;
const HEAD_H: f32 = 26.0;
const ROW_H: f32 = 18.0;
const PREVIEW_H: f32 = 46.0;
const PALETTE_W: f32 = 210.0;
const INSPECTOR_W: f32 = 270.0;

#[derive(Debug, Clone, PartialEq)]
enum Drag {
    None,
    Nodes { start: (f32, f32), orig: Vec<(u32, f32, f32)>, moved: bool },
    Pan((f32, f32)),
    Band((f32, f32)),
    Wire { from: u32, out: String, ty: PortTy },
    Palette(String),
}

/// One block's layout in graph units.
#[derive(Clone)]
struct Geom {
    h: f32,
    ins: Vec<(PortDef, f32)>,
    outs: Vec<(PortDef, f32)>,
    hidden: usize,
}

pub struct Canvas {
    pipe: Pipeline,
    file: Option<std::path::PathBuf>,
    caps: Vec<Capability>,
    ports: HashMap<String, Option<(Vec<PortDef>, Vec<PortDef>)>>,
    pan: (f32, f32),
    zoom: f32,
    sel: Vec<u32>,
    sel_edge: Option<usize>,
    drag: Drag,
    undo: Vec<Pipeline>,
    redo: Vec<Pipeline>,
    search: String,
    state: Shared,
    /// The run state's version last recorded (Live everywhere: data flowing along wires).
    rec_seen: u64,
    cancel: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<(Report, Option<String>)>>,
    report: Option<(Report, Option<String>)>,
    expanded: HashSet<u32>,
    notice: Option<String>,
    snap: bool,
    /// Bumped on every edit (with the run state's version, the key of the cached picture).
    version: u64,
    cache: Option<(u64, Grabbed)>,
    /// The (block, field) last typed into (keystrokes there share one undo step).
    typing: Option<(u32, String)>,
    /// The focused inspector field's raw text (field id, text).
    draft: Option<(u64, String)>,
    /// Per block: a signature of its run state when the cached picture was made (and whether it was skipped).
    block_sigs: HashMap<u32, (u64, bool)>,
    /// Blocks redrawn over the cached picture last frame (usize::MAX = a full redraw).
    patched: usize,
    thumbs: HashMap<u32, (u64, usize, usize, Vec<u32>)>,
    overrides: Vec<(String, Json)>,
    template: usize,
    started_env: bool,
    /// Graph area of the last frame (for actions that place blocks).
    area: Rect,
    hover_port: Option<(u32, String, bool)>,
    frame_ms: Vec<f32>,
    choosing: bool,
    sim: Option<usize>,
    paused: Arc<AtomicBool>,
    need_fit: bool,
    /// Blocks with a preview area this frame (they are taller).
    previewed: HashSet<u32>,
    issues: Option<(u64, Vec<pipeline::Issue>)>,
    advanced: bool,
    show_json: bool,
    json_buf: String,
    json_ver: u64,
}

impl Default for Canvas {
    fn default() -> Self {
        Canvas {
            rec_seen: 0,
            pipe: Pipeline::new(""),
            file: None,
            caps: Vec::new(),
            ports: HashMap::new(),
            pan: (0.0, 0.0),
            zoom: 1.0,
            sel: Vec::new(),
            sel_edge: None,
            drag: Drag::None,
            undo: Vec::new(),
            redo: Vec::new(),
            search: String::new(),
            state: Default::default(),
            cancel: Default::default(),
            worker: None,
            report: None,
            expanded: HashSet::new(),
            notice: None,
            snap: true,
            version: 1,
            cache: None,
            typing: None,
            draft: None,
            block_sigs: HashMap::new(),
            patched: 0,
            thumbs: HashMap::new(),
            overrides: Vec::new(),
            template: 0,
            started_env: false,
            area: Rect::new(0.0, 0.0, 800.0, 600.0),
            hover_port: None,
            frame_ms: Vec::new(),
            choosing: false,
            sim: None,
            paused: Default::default(),
            need_fit: false,
            previewed: HashSet::new(),
            issues: None,
            advanced: false,
            show_json: false,
            json_buf: String::new(),
            json_ver: 0,
        }
    }
}

fn rgb(c: Color) -> Color {
    c
}

impl Canvas {
    fn caps_ready(&mut self, ctx: &Ctx) {
        if self.caps.is_empty() {
            self.caps = ctx.api.as_ref().map(|h| h.meta().caps).filter(|c| !c.is_empty()).unwrap_or_else(|| {
                let mut c = crate::catalog::standard();
                c.extend(crate::pipeline::caps::capabilities());
                c
            });
        }
    }

    fn ports_of(&mut self, n: &Node) -> Option<(Vec<PortDef>, Vec<PortDef>)> {
        let key = match &n.kind {
            BlockKind::Cap(c) => c.clone(),
            BlockKind::Param => format!("param:{}", n.param_str("type")),
            BlockKind::Constant => format!("const:{}", n.params.get("value").map(|v| match v { Json::Int(_) | Json::Float(_) => "n", Json::Bool(_) => "b", Json::Array(_) => "l", Json::Str(_) => "s", _ => "a" }).unwrap_or("a")),
            k => k.slug(),
        };
        if let Some(p) = self.ports.get(&key) {
            return p.clone();
        }
        let p = n.ports(&self.caps);
        self.ports.insert(key, p.clone());
        p
    }

    fn edit(&mut self) {
        self.typing = None;
        self.undo.push(self.pipe.clone());
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.version += 1;
    }

    fn changed(&mut self) {
        self.version += 1;
    }

    /// Record the run as it flows: a frame each time a block changes state, with the wires that
    /// carried data into finished blocks (`wires`), the running block and the count done.
    fn record_flow(&mut self, ctx: &Ctx) {
        let running = self.running();
        let Ok(s) = self.state.lock() else { return };
        if s.version == self.rec_seen {
            if !running && self.worker.is_some() {
                crate::recordings::finish("Canvas");
            }
            return;
        }
        self.rec_seen = s.version;
        if !running && crate::recordings::live_for("Canvas").is_none() {
            return;
        }
        let done: Vec<u32> = s.blocks.iter().filter(|(_, b)| !matches!(b.status, Status::Queued | Status::Running { .. } | Status::Idle)).map(|(id, _)| *id).collect();
        let active = s.blocks.iter().find(|(_, b)| matches!(b.status, Status::Running { .. })).map(|(id, _)| *id);
        let wires = self.pipe.edges.iter().filter(|e| done.contains(&e.from)).count();
        let into = active.map(|a| self.pipe.edges.iter().filter(|e| e.to == a).map(|e| format!("{}→{}", e.from, e.to)).collect::<Vec<_>>().join(" ")).unwrap_or_default();
        let total = self.pipe.nodes.len().max(1);
        let model = ctx.model.as_ref().map(|m| m.name()).unwrap_or_default();
        let note = match active { Some(a) => format!("block {a} · {into}"), None => format!("{} / {total}", done.len()) };
        let mut values = vec![("done", done.len() as f64), ("wires", wires as f64)];
        if let Some(a) = active {
            values.push(("block", a as f64));
        }
        crate::recordings::push("Canvas", &self.pipe.name, &model, s.version as usize, done.len() as f32 / total as f32, &note, &values);
        if !running {
            drop(s);
            crate::recordings::finish("Canvas");
        }
    }

    fn running(&self) -> bool {
        self.worker.as_ref().is_some_and(|w| !w.is_finished())
    }

    fn geom(&mut self, n: &Node) -> Geom {
        let Some((ins, outs)) = self.ports_of(n) else { return Geom { h: HEAD_H + ROW_H, ins: Vec::new(), outs: Vec::new(), hidden: 0 } };
        if n.kind == BlockKind::Note {
            let lines = n.param_str("text").len() / 30 + 1;
            return Geom { h: HEAD_H + lines.min(8) as f32 * 15.0 + 8.0, ins: Vec::new(), outs: Vec::new(), hidden: 0 };
        }
        let expanded = self.expanded.contains(&n.id) || n.kind.is_control();
        let wired: Vec<&str> = self.pipe.edges.iter().filter(|e| e.to == n.id).map(|e| e.input.as_str()).collect();
        let mut shown = Vec::new();
        let mut hidden = 0;
        for p in ins.iter().filter(|p| p.name != "after") {
            let has = n.param(&p.name).is_some_and(|v| !v.is_null() && v.as_str() != Some(""));
            if expanded || p.required || has || wired.contains(&p.name.as_str()) || p.name == "model" {
                shown.push(p.clone());
            } else {
                hidden += 1;
            }
        }
        let rows = shown.len().max(outs.len()) + usize::from(hidden > 0);
        let y0 = HEAD_H + ROW_H / 2.0 + 2.0;
        let ins: Vec<(PortDef, f32)> = shown.into_iter().enumerate().map(|(i, p)| (p, y0 + i as f32 * ROW_H)).collect();
        let outs: Vec<(PortDef, f32)> = outs.into_iter().enumerate().map(|(i, p)| (p, y0 + i as f32 * ROW_H)).collect();
        let has_preview = self.previewed.contains(&n.id);
        Geom { h: HEAD_H + rows.max(1) as f32 * ROW_H + 6.0 + if has_preview { PREVIEW_H } else { 0.0 }, ins, outs, hidden }
    }

    fn to_screen(&self, a: Rect, x: f32, y: f32) -> (f32, f32) {
        (a.x + x * self.zoom + self.pan.0, a.y + y * self.zoom + self.pan.1)
    }
    fn to_graph(&self, a: Rect, x: f32, y: f32) -> (f32, f32) {
        ((x - a.x - self.pan.0) / self.zoom, (y - a.y - self.pan.1) / self.zoom)
    }

    fn block_rect(&self, a: Rect, n: &Node, g: &Geom) -> Rect {
        let (x, y) = self.to_screen(a, n.x, n.y);
        Rect::new(x, y, BLOCK_W * self.zoom, g.h * self.zoom)
    }

    fn port_pos(&self, a: Rect, n: &Node, g: &Geom, name: &str, input: bool) -> Option<(f32, f32)> {
        if input && name == "after" {
            return Some(self.to_screen(a, n.x, n.y + HEAD_H / 2.0));
        }
        let list = if input { &g.ins } else { &g.outs };
        let (_, y) = list.iter().find(|(p, _)| p.name == name)?;
        Some(self.to_screen(a, if input { n.x } else { n.x + BLOCK_W }, n.y + y))
    }

    /// Put a pipeline on the canvas (new, loaded, a template, from a view's recipe).
    pub fn set_pipeline(&mut self, p: Pipeline) {
        self.edit();
        self.pipe = p;
        self.sel.clear();
        self.sel_edge = None;
        self.state = Default::default();
        self.report = None;
        self.expanded.clear();
        self.need_fit = true;
    }

    fn fit(&mut self) {
        let a = self.area;
        if self.pipe.nodes.is_empty() {
            self.pan = (40.0, 40.0);
            self.zoom = 1.0;
            return;
        }
        let x0 = self.pipe.nodes.iter().map(|n| n.x).fold(f32::MAX, f32::min);
        let y0 = self.pipe.nodes.iter().map(|n| n.y).fold(f32::MAX, f32::min);
        let x1 = self.pipe.nodes.iter().map(|n| n.x + BLOCK_W).fold(f32::MIN, f32::max);
        let y1 = self.pipe.nodes.clone().iter().map(|n| n.y + self.geom(n).h).fold(f32::MIN, f32::max);
        self.zoom = ((a.w - 50.0) / (x1 - x0)).min((a.h - 50.0) / (y1 - y0)).clamp(0.15, 1.0);
        self.pan = (25.0 - x0 * self.zoom, 25.0 - y0 * self.zoom);
    }

    fn start_run(&mut self, ctx: &mut Ctx, target: Target) -> Result<String, String> {
        if self.running() {
            return Err(tr("A run is going already."));
        }
        let Some(handle) = ctx.api.clone() else { return Err(tr("The catalog is not running.")) };
        let issues = self.pipe.validate(&self.caps);
        if let Some(i) = issues.iter().find(|i| i.error) {
            if let Some(n) = i.node {
                self.sel = vec![n];
            }
            return Err(i.message.clone());
        }
        self.cancel = Arc::new(AtomicBool::new(false));
        let opts = Opts { target, overrides: self.overrides.clone(), cache: ctx.pipeline_cache.clone(), cancel: self.cancel.clone() };
        let (p, state) = (self.pipe.clone(), self.state.clone());
        self.report = None;
        let pause = std::env::var("MODELDIVE_CANVAS_PAUSE_AT").ok().and_then(|v| v.parse::<usize>().ok());
        self.sim = std::env::var("MODELDIVE_CANVAS_SIM").ok().and_then(|v| v.parse::<usize>().ok());
        let (sim, paused, caps) = (self.sim, self.paused.clone(), self.caps.clone());
        self.worker = Some(std::thread::spawn(move || {
            if let Some(rounds) = sim {
                // A stand-in run (frame-time tests): every block takes a few milliseconds, round
                // after round, so statuses change while frames are timed.
                let mut last = (Report::default(), None);
                for _ in 0..rounds.max(1) {
                    if opts.cancel.load(Ordering::SeqCst) {
                        break;
                    }
                    let o = Opts { target: opts.target, overrides: opts.overrides.clone(), cache: Default::default(), cancel: opts.cancel.clone() };
                    last = crate::pipeline::caps::run_with_caller(&p, &caps, &mut Sim, &o, &state, false, "");
                }
                return last;
            }
            let model = handle.meta().model.unwrap_or_default();
            let mut inner = exec::HandleCaller { handle: handle.clone(), cancel: opts.cancel.clone(), origin: "pipeline".into() };
            let mut caller = Pausing { inner: &mut inner, at: pause, calls: 0, paused, cancel: opts.cancel.clone() };
            crate::pipeline::caps::run_with_caller(&p, &caps, &mut caller, &opts, &state, true, &model)
        }));
        Ok("running".to_string())
    }

    fn add_block(&mut self, kind: BlockKind, x: f32, y: f32) -> u32 {
        self.edit();
        let mut n = Node::new(0, kind.clone(), snap(x, self.snap), snap(y, self.snap));
        match kind {
            BlockKind::Param => n = n.with("name", "value").with("type", "text").with("value", ""),
            BlockKind::Constant => n = n.with("value", ""),
            BlockKind::Compare => n = n.with("op", ">"),
            BlockKind::Note => n = n.with("text", tr("A note")),
            _ => {}
        }
        let id = self.pipe.add(n);
        self.sel = vec![id];
        id
    }

    fn delete_selection(&mut self) {
        if let Some(e) = self.sel_edge.take() {
            if e < self.pipe.edges.len() {
                self.edit();
                self.pipe.edges.remove(e);
            }
            return;
        }
        if !self.sel.is_empty() {
            self.edit();
            let ids = std::mem::take(&mut self.sel);
            self.pipe.remove(&ids);
        }
    }

    fn copy(&self) -> String {
        let mut p = Pipeline::new("clipboard");
        p.nodes = self.pipe.nodes.iter().filter(|n| self.sel.contains(&n.id)).cloned().collect();
        p.edges = self.pipe.edges.iter().filter(|e| self.sel.contains(&e.from) && self.sel.contains(&e.to)).cloned().collect();
        p.to_json().to_compact()
    }

    fn paste(&mut self, text: &str) -> bool {
        let Ok(j) = Json::parse(text) else { return false };
        let Ok(clip) = Pipeline::from_json(&j) else { return false };
        if clip.nodes.is_empty() {
            return false;
        }
        self.edit();
        let mut map = HashMap::new();
        self.sel.clear();
        for n in &clip.nodes {
            let mut m = n.clone();
            m.x += 40.0;
            m.y += 40.0;
            let id = self.pipe.add(m);
            map.insert(n.id, id);
            self.sel.push(id);
        }
        for e in &clip.edges {
            if let (Some(a), Some(b)) = (map.get(&e.from), map.get(&e.to)) {
                self.pipe.edges.push(pipeline::Edge { from: *a, to: *b, ..e.clone() });
            }
        }
        true
    }

    fn align(&mut self, how: &str) -> Result<String, String> {
        let ids = self.sel.clone();
        let pos: Vec<(u32, f32, f32)> = ids.iter().filter_map(|id| self.pipe.node(*id).map(|n| (*id, n.x, n.y))).collect();
        if pos.len() < 2 {
            return Err(tr("Select two blocks or more."));
        }
        self.edit();
        let (minx, maxx) = pos.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
        let (miny, maxy) = pos.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.2), b.max(p.2)));
        let mut sorted = pos.clone();
        match how {
            "left" => pos.iter().for_each(|p| self.pipe.node_mut(p.0).unwrap().x = minx),
            "right" => pos.iter().for_each(|p| self.pipe.node_mut(p.0).unwrap().x = maxx),
            "top" => pos.iter().for_each(|p| self.pipe.node_mut(p.0).unwrap().y = miny),
            "bottom" => pos.iter().for_each(|p| self.pipe.node_mut(p.0).unwrap().y = maxy),
            "distribute_h" => {
                sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
                let step = (maxx - minx) / (sorted.len() - 1) as f32;
                for (i, p) in sorted.iter().enumerate() {
                    self.pipe.node_mut(p.0).unwrap().x = snap(minx + step * i as f32, self.snap);
                }
            }
            "distribute_v" => {
                sorted.sort_by(|a, b| a.2.total_cmp(&b.2));
                let step = (maxy - miny) / (sorted.len() - 1) as f32;
                for (i, p) in sorted.iter().enumerate() {
                    self.pipe.node_mut(p.0).unwrap().y = snap(miny + step * i as f32, self.snap);
                }
            }
            other => return Err(format!("unknown alignment {other}")),
        }
        Ok("aligned".to_string())
    }

    fn group_selection(&mut self) {
        let ids = self.sel.clone();
        if ids.is_empty() {
            return;
        }
        self.edit();
        let mut r = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for id in &ids {
            let Some(n) = self.pipe.node(*id).cloned() else { continue };
            let g = self.geom(&n);
            r = (r.0.min(n.x), r.1.min(n.y), r.2.max(n.x + BLOCK_W), r.3.max(n.y + g.h));
        }
        self.pipe.groups.push(Group { title: tr("Group"), x: r.0 - 20.0, y: r.1 - 40.0, w: r.2 - r.0 + 40.0, h: r.3 - r.1 + 60.0 });
    }

    fn undo_step(&mut self) -> bool {
        match self.undo.pop() {
            Some(p) => {
                self.redo.push(std::mem::replace(&mut self.pipe, p));
                self.sel.retain(|id| self.pipe.node(*id).is_some());
                self.changed();
                true
            }
            None => false,
        }
    }
    fn redo_step(&mut self) -> bool {
        match self.redo.pop() {
            Some(p) => {
                self.undo.push(std::mem::replace(&mut self.pipe, p));
                self.changed();
                true
            }
            None => false,
        }
    }

    /// Environment hooks for off-screen flows and tests.
    fn apply_env(&mut self, ctx: &mut Ctx) {
        if self.started_env {
            return;
        }
        self.started_env = true;
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        if let Some(t) = env("MODELDIVE_CANVAS_TEMPLATE") {
            if let Some(p) = templates::build(&t).map(templates::localised) {
                self.set_pipeline(p);
            }
        }
        if let Some(f) = env("MODELDIVE_CANVAS_FILE") {
            match Pipeline::load(std::path::Path::new(&f)) {
                Ok(p) => {
                    self.set_pipeline(p);
                    self.file = Some(f.into());
                }
                Err(e) => self.notice = Some(e),
            }
        }
        if let Some(n) = env("MODELDIVE_CANVAS_RANDOM") {
            let n: usize = n.parse().unwrap_or(50);
            self.set_pipeline(random_graph(n, &self.caps));
        }
        if let Some(s) = env("MODELDIVE_CANVAS_SET") {
            for kv in s.split(';') {
                if let Some((k, v)) = kv.split_once('=') {
                    self.overrides.push((k.trim().to_string(), Json::from(v.trim())));
                    for n in self.pipe.nodes.iter_mut().filter(|n| n.kind == BlockKind::Param && n.param_str("name") == k.trim()) {
                        n.params.insert("value", v.trim());
                    }
                }
            }
        }
        if let Some(s) = env("MODELDIVE_CANVAS_SELECT") {
            self.sel = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        }
        if let Some(z) = env("MODELDIVE_CANVAS_ZOOM").and_then(|z| z.parse().ok()) {
            self.zoom = z;
        }
        if env("MODELDIVE_CANVAS_RUN").is_some() || env("MODELDIVE_AUTOSTART").is_some() && !self.pipe.nodes.is_empty() {
            if let Err(e) = self.start_run(ctx, Target::All) {
                self.notice = Some(e);
            }
        }
    }

    fn handle_keys(&mut self, ui: &mut Ui, ctx: &mut Ctx) {
        let inp = ui.input;
        if ui.state.focus.is_some() {
            return;
        }
        if inp.key(Key::Delete) || inp.key(Key::Backspace) {
            self.delete_selection();
        }
        if inp.key(Key::Escape) {
            self.sel.clear();
            self.sel_edge = None;
            self.drag = Drag::None;
            self.changed();
        }
        if inp.command_key('a') {
            self.sel = self.pipe.nodes.iter().map(|n| n.id).collect();
            self.changed();
        }
        if inp.command_key('c') && !self.sel.is_empty() {
            ui.state.clipboard_out = Some(self.copy());
        }
        if inp.command_key('x') && !self.sel.is_empty() {
            ui.state.clipboard_out = Some(self.copy());
            self.delete_selection();
        }
        if inp.command_key('d') && !self.sel.is_empty() {
            let c = self.copy();
            self.paste(&c);
        }
        if let Some(p) = inp.paste.clone() {
            self.paste(&p);
        }
        if inp.command_key('g') {
            self.group_selection();
        }
        if inp.command && inp.key(Key::Enter) {
            let r = match self.sel.first() {
                Some(id) if inp.shift => self.start_run(ctx, Target::UpTo(*id)),
                _ => self.start_run(ctx, Target::All),
            };
            if let Err(e) = r {
                self.notice = Some(e);
            }
        }
        if inp.key(Key::Tab) && !self.pipe.nodes.is_empty() {
            ui.claim_tab();
            let order = self.pipe.topo_order().unwrap_or_else(|_| self.pipe.nodes.iter().map(|n| n.id).collect());
            let at = self.sel.first().and_then(|s| order.iter().position(|o| o == s)).map(|i| (i + if inp.shift { order.len() - 1 } else { 1 }) % order.len()).unwrap_or(0);
            self.sel = vec![order[at]];
            self.changed();
        }
        let step = if inp.shift { GRID * 5.0 } else { GRID };
        let mv = [(Key::Left, -step, 0.0), (Key::Right, step, 0.0), (Key::Up, 0.0, -step), (Key::Down, 0.0, step)];
        if !self.sel.is_empty() && mv.iter().any(|(k, _, _)| inp.key(*k)) {
            self.edit();
            for (k, dx, dy) in mv {
                if inp.key(k) {
                    for id in self.sel.clone() {
                        if let Some(n) = self.pipe.node_mut(id) {
                            n.x += dx;
                            n.y += dy;
                        }
                    }
                }
            }
        }
        // Zoom keys: ⌘= ⌘- ⌘0 (fit).
        if inp.command && inp.text == "=" {
            self.zoom = (self.zoom * 1.2).min(3.0);
        }
        if inp.command && inp.text == "-" {
            self.zoom = (self.zoom / 1.2).max(0.1);
        }
        if inp.command && inp.text == "0" {
            self.fit();
        }
    }

    // ----- drawing ---------------------------------------------------------------------------

    fn toolbar(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        self.advanced = ctx.settings.is_advanced();
        let avail_w = r.w;

        let mut dx = 0.0f32;
        let running = self.running();
        let new_lbl = tr("New");
        let nw = ui.button_width(&new_lbl);
        if dx + nw <= avail_w {
            if ui.button_enabled(ui.at(r, dx, nw, r.y, r.h), &new_lbl, ButtonKind::Normal, !running) {
                self.set_pipeline(Pipeline::new(""));
                self.file = None;
            }
            dx += nw + 6.0;
        }
        let names: Vec<String> = std::iter::once(tr("Templates…")).chain(templates::TEMPLATES.iter().map(|(_, title, _)| crate::lang::tr_dyn(title))).collect();
        let tw = 172.0f32.min((avail_w - dx).max(0.0));
        if tw >= 90.0 {
            if let Some(i) = ui.dropdown(modeldive_ui::id("canvas-templates"), ui.at(r, dx, tw, r.y, r.h), &names, 0) {
                if i > 0 {
                    self.template = i - 1;
                    if let Some(p) = templates::build(templates::TEMPLATES[i - 1].0).map(templates::localised) {
                        self.set_pipeline(p);
                    }
                }
            }
            dx += tw + 6.0;
        }
        let mut btn = |ui: &mut Ui, label: &str, kind: ButtonKind, enabled: bool| -> bool {
            let w = ui.button_width(label);
            if dx + w > avail_w {
                return false;
            }
            let b = ui.at(r, dx, w, r.y, r.h);
            dx += w + 6.0;
            ui.button_enabled(b, label, kind, enabled)
        };
        if self.advanced {
            if btn(ui, &tr("Open…"), ButtonKind::Normal, !running) {
                modeldive_ui::request_open(false);
                self.choosing = true;
            }
            if btn(ui, &tr("Save"), ButtonKind::Normal, true) {
                let path = self.file.clone().unwrap_or_else(|| pipeline::folder().join(format!("{}.mdpipe", file_stem(&self.pipe.name))));
                self.notice = Some(match self.pipe.save(&path) {
                    Ok(()) => {
                        self.file = Some(path.clone());
                        trf("Saved to {}", &[&path.display()])
                    }
                    Err(e) => e,
                });
            }
            if btn(ui, &tr("Export script"), ButtonKind::Normal, !self.pipe.nodes.is_empty()) {
                self.notice = Some(self.export_script(None));
            }
            if btn(ui, &tr("Export Python"), ButtonKind::Normal, !self.pipe.nodes.is_empty()) {
                self.notice = Some(self.export_python());
            }
        }
        if running {
            if btn(ui, &tr("Cancel"), ButtonKind::Normal, true) {
                self.cancel.store(true, Ordering::SeqCst);
            }
        } else {
            if btn(ui, &tr("Run all"), ButtonKind::Primary, !self.pipe.nodes.is_empty()) {
                if let Err(e) = self.start_run(ctx, Target::All) {
                    self.notice = Some(e);
                }
            }
            if self.advanced {
                let one = self.sel.len() == 1;
                if btn(ui, &tr("Run to here"), ButtonKind::Normal, one) {
                    if let Err(e) = self.start_run(ctx, Target::UpTo(self.sel[0])) {
                        self.notice = Some(e);
                    }
                }
                if btn(ui, &tr("Run block"), ButtonKind::Normal, one) {
                    if let Err(e) = self.start_run(ctx, Target::Only(self.sel[0])) {
                        self.notice = Some(e);
                    }
                }
            }
        }
        if btn(ui, &tr("Undo"), ButtonKind::Ghost, !self.undo.is_empty()) {
            self.undo_step();
        }
        if btn(ui, &tr("Redo"), ButtonKind::Ghost, !self.redo.is_empty()) {
            self.redo_step();
        }
        if self.advanced {
            let cached_n = ctx.pipeline_cache.lock().map(|c| c.len()).unwrap_or(0);
            if btn(ui, &trf("Clear cache ({})", &[&cached_n]), ButtonKind::Ghost, cached_n > 0) {
                ctx.pipeline_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
                self.notice = Some(tr("Pipeline cache cleared."));
            }
        }
        let rest_w = (avail_w - dx - 6.0).max(0.0);
        if rest_w > 60.0 {
            let status = if let Some(n) = &self.notice {
                n.clone()
            } else if running {
                let s = self.state.lock().map(|s| (s.blocks.values().filter(|b| b.status.finished_ok()).count(), s.blocks.len())).unwrap_or_default();
                trf("Running: {} of {} blocks", &[&s.0, &s.1])
            } else if let Some((r, _)) = &self.report {
                trf("Last run: {} done, {} cached, {} failed, {} skipped in {} s", &[&r.done, &r.cached, &r.failed, &r.skipped, &format!("{:.1}", r.seconds)])
            } else {
                trf("{} blocks, {} wires", &[&self.pipe.nodes.len(), &self.pipe.edges.len()])
            };
            ui.label(ui.at(r, dx + 6.0, rest_w, r.y, r.h), &status, 12.0, Font::Regular, t.muted);
        }
    }

    fn export_script(&self, path: Option<&str>) -> String {
        let log = self.state.lock().map(|s| s.log.clone()).unwrap_or_default();
        let (calls, dry) = if log.is_empty() { (crate::pipeline::script::dry_calls(&self.pipe, &self.caps, &self.overrides), true) } else { (log, false) };
        let text = crate::pipeline::script::export(&self.pipe, &calls, dry);
        let path = path.map(std::path::PathBuf::from).unwrap_or_else(|| pipeline::folder().join(format!("{}.sh", file_stem(&self.pipe.name))));
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        match std::fs::write(&path, text) {
            Ok(()) => trf("Script written to {}", &[&path.display()]),
            Err(e) => e.to_string(),
        }
    }

    fn export_python(&self) -> String {
        let log = self.state.lock().map(|s| s.log.clone()).unwrap_or_default();
        let calls = if log.is_empty() {
            crate::pipeline::script::dry_calls(&self.pipe, &self.caps, &self.overrides)
        } else {
            log
        };
        let mut py = String::from("#!/usr/bin/env python3\nimport json, os, urllib.request\n\nBASE = os.environ.get('MODELDIVE_URL', 'http://127.0.0.1:8765')\nTOKEN = os.environ.get('MODELDIVE_TOKEN', '')\n\ndef call(cap, args):\n    req = urllib.request.Request(\n        f'{BASE}/v1/call/{cap}',\n        data=json.dumps(args).encode(),\n        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {TOKEN}'},\n    )\n    with urllib.request.urlopen(req) as resp:\n        return json.loads(resp.read().decode())\n\n");
        for c in &calls {
            let cap_esc = c.name.replace('\\', "\\\\").replace('\'', "\\'").replace(['\n', '\r'], " ");
            let args_json = c.args.to_compact();
            py.push_str(&format!("print(call('{cap_esc}', json.loads({:?})))\n", args_json));
        }
        let path = pipeline::folder().join(format!("{}.py", file_stem(&self.pipe.name)));
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        match std::fs::write(&path, py) {
            Ok(()) => trf("Python script written to {}", &[&path.display()]),
            Err(e) => e.to_string(),
        }
    }

    /// The ready pipelines drawn small, filling the empty canvas. A press opens one.
    fn ready_pipelines(&mut self, ui: &mut Ui, graph: Rect) {
        let t = ui.theme.clone();
        let time = build_parts::clock(ui);
        let a = graph.inset(if graph.w < 320.0 { 8.0 } else { 14.0 });
        let low = graph.h < 420.0;
        ui.canvas.fill_round_rect(graph, 6.0, t.page.with_alpha(0.55));
        ui.label(ui.at(a, 0.0, a.w, a.y, 24.0), &tr("Start with a ready pipeline"), 17.0, Font::Bold, t.ink);
        let say = tr("Each one is a chain of steps you can run, change and save. Or drag blocks in from the list.");
        let used = if low {
            ui.tooltip(ui.at(a, 0.0, a.w, a.y, 24.0), say);
            0.0
        } else {
            ui.paragraph(ui.at(a, 0.0, a.w.min(760.0), a.y + 26.0, 18.0), &say, 12.5, Font::Regular, t.ink2)
        };
        let room = a.pad(0.0, if low { 30.0 } else { 38.0 } + used, 0.0, 0.0);
        let n = templates::TEMPLATES.len();
        let across = if room.w >= 640.0 { 2 } else { 1 };
        let down = n.div_ceil(across);
        let gap = 12.0;
        // A low window scrolls, rather than losing the drawings.
        let least = down as f32 * 172.0 - gap;
        let mut picked = None;
        super::depth_parts::tall(ui, modeldive_ui::id("canvas-ready"), room, least, |ui, room| {
        let (w, h) = ((room.w - gap * (across - 1) as f32) / across as f32, (room.h - gap * (down - 1) as f32) / down as f32);
        for (k, (slug, title, what)) in templates::TEMPLATES.iter().enumerate() {
            let b = ui.at(room, (k % across) as f32 * (w + gap), w, room.y + (k / across) as f32 * (h + gap), h);
            let (title, what) = (crate::lang::tr_dyn(title), crate::lang::tr_dyn(what));
            let hot = ui.hover(b);
            ui.canvas.fill_round_rect(b, 12.0, t.surface);
            ui.canvas.stroke_round_rect(b, 12.0, if hot { 2.0 } else { 1.0 }, if hot { t.series } else { t.border.with_alpha(0.7) });
            ui.label(ui.at(b, 14.0, b.w - 28.0, b.y + 9.0, 20.0), &title, 13.5, Font::Bold, t.ink);
            // What it does stands under the picture where there is room, else on hover.
            let below = if h >= 210.0 { 44.0 } else { 6.0 };
            if h >= 210.0 {
                ui.canvas.push_clip(b.inset(2.0));
                ui.paragraph(ui.at(b, 14.0, b.w - 28.0, b.bottom() - below, 34.0), &what, 12.0, Font::Regular, t.ink2);
                ui.canvas.pop_clip();
            }
            if h >= 80.0 {
                if let Some(p) = templates::build(slug) {
                    let shown: Vec<&Node> = p.nodes.iter().filter(|n| n.kind != BlockKind::Note).collect();
                    let list: Vec<build_parts::Step> = shown
                        .iter()
                        .map(|n| {
                            let color = match &n.kind {
                                BlockKind::Cap(c) => t.palette[group_colour(pipeline::cap_group(c))],
                                _ => t.palette[7],
                            };
                            build_parts::Step { at: (n.x, n.y), name: n.display_title(&self.caps), color }
                        })
                        .collect();
                    let of = |id: u32| shown.iter().position(|n| n.id == id);
                    let links: Vec<(usize, usize)> = p.edges.iter().filter_map(|e| Some((of(e.from)?, of(e.to)?))).collect();
                    build_parts::steps(ui, b.pad(10.0, 36.0, 10.0, below + 4.0), &list, &links, time, None);
                }
            }
            if hot {
                ui.set_cursor(modeldive_ui::Cursor::Hand);
                ui.tooltip(Rect::new(b.x, b.y, b.w, 34.0), what);
            }
            if ui.clicked(b) | ui.a11y_control(modeldive_ui::a11y::Role::Button, b, &title, false) {
                picked = Some(k);
            }
        }
        });
        if let Some(k) = picked {
            self.template = k;
            if let Some(p) = templates::build(templates::TEMPLATES[k].0).map(templates::localised) {
                self.set_pipeline(p);
            }
        }
    }

    fn palette(&mut self, ui: &mut Ui, r: Rect) {
        let t = ui.theme.clone();
        ui.card(r);
        let inner = r.inset(8.0);
        let (top, list) = inner.take_top(30.0);
        ui.text_field(modeldive_ui::id("canvas-search"), top, &mut self.search, &tr("Search blocks"));
        let q = self.search.to_lowercase();
        let mut items: Vec<(&'static str, String, String)> = Vec::new();
        for (slug, title) in pipeline::CONTROL_BLOCKS {
            items.push(("Control", slug.to_string(), crate::lang::tr_dyn(title)));
        }
        for c in &self.caps {
            items.push((pipeline::cap_group(&c.name), c.name.clone(), crate::lang::tr_dyn(&c.title)));
        }
        let items: Vec<_> = items.into_iter().filter(|(_, n, t)| q.is_empty() || n.to_lowercase().contains(&q) || t.to_lowercase().contains(&q)).collect();
        let mut pick: Option<String> = None;
        let mut drag: Option<String> = None;
        let list = list.pad(0.0, 6.0, 0.0, 0.0);
        ui.scroll(modeldive_ui::id("canvas-palette"), list, |ui, area| {
            let mut y = area.y;
            for g in pipeline::GROUPS {
                let here: Vec<_> = items.iter().filter(|(gr, _, _)| gr == g).collect();
                if here.is_empty() {
                    continue;
                }
                // The group's sign and name, and a line in its colour down the side of its blocks.
                let color = t.palette[group_colour(g)];
                let head = Rect::new(area.x, y, area.w, 26.0);
                if head.bottom() >= list.y && head.y <= list.bottom() {
                    let time = if ui.hover(Rect::new(area.x, y, area.w, 26.0 + here.len() as f32 * 22.0)) { ui.state.animating = true; ui.input.time as f32 } else { 0.6 };
                    let plate = ui.at(head, 0.0, 26.0, y, 24.0);
                    ui.canvas.fill_round_rect(plate, 7.0, color.with_alpha(0.14));
                    stagecraft::sign(ui, plate.inset(3.0), group_sign(g), time, color);
                    ui.label(ui.at(head, 34.0, head.w - 34.0, y + 2.0, 20.0), &crate::lang::tr_dyn(g), 12.5, Font::Bold, t.ink);
                }
                y += 28.0;
                let side = ui.at(area, 12.0, 2.0, y, here.len() as f32 * 22.0);
                ui.canvas.fill_rect(side, color.with_alpha(0.35));
                for (_, name, title) in here {
                    let row = Rect::new(area.x, y, area.w, 22.0);
                    if row.bottom() >= list.y && row.y <= list.bottom() {
                        if ui.hover(row) {
                            ui.canvas.fill_round_rect(row, 4.0, t.wash);
                            ui.tip(name.clone(), row);
                            if ui.input.pressed {
                                drag = Some(name.clone());
                            }
                            if ui.input.double {
                                pick = Some(name.clone());
                            }
                        }
                        ui.a11y_node(modeldive_ui::a11y::Node::new(modeldive_ui::id(&format!("canvas-palette-{name}")), modeldive_ui::a11y::Role::ListItem, title, row));
                        let (_, rest) = ui.lead(row, 22.0);
                        ui.label(rest, title, 12.0, Font::Regular, t.ink);
                    }
                    y += 22.0;
                }
                y += 10.0;
            }
            y - area.y
        });
        if let Some(n) = drag {
            self.drag = Drag::Palette(n);
        }
        if let Some(n) = pick {
            let (cx, cy) = self.to_graph(self.area, self.area.x + self.area.w / 2.0, self.area.y + self.area.h / 2.0);
            self.add_block(BlockKind::from_slug(&n), cx, cy);
        }
    }

    fn inspector(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let t = ui.theme.clone();
        ui.card(r);
        let inner = r.inset(10.0);
        // Mode switcher: Block Inspector vs Pipeline JSON editor.
        let (mode_r, inner) = inner.take_top(30.0);
        let insp_l = tr("Inspector");
        let json_l = tr("JSON");
        let iw = pill_width(ui, &insp_l);
        let jw = pill_width(ui, &json_l);
        if small_pill(ui, ui.at(mode_r, 0.0, iw, mode_r.y, 24.0), &insp_l, !self.show_json, None) {
            self.show_json = false;
        }
        if small_pill(ui, ui.at(mode_r, iw + 6.0, jw, mode_r.y, 24.0), &json_l, self.show_json, None) {
            self.show_json = true;
            self.json_buf = self.pipe.to_json().to_pretty();
            self.json_ver = self.version;
        }
        if self.show_json {
            if self.json_ver != self.version {
                self.json_buf = self.pipe.to_json().to_pretty();
                self.json_ver = self.version;
            }
            let (btn_r, editor_r) = inner.take_bottom(34.0);
            let rtl = ui.state.rtl;
            ui.state.rtl = false;
            ui.text_area(modeldive_ui::id("canvas-json-ed"), editor_r.pad(0.0, 0.0, 0.0, 6.0), &mut self.json_buf, "{}");
            ui.state.rtl = rtl;
            let half = (btn_r.w - 6.0) / 2.0;
            if ui.button(ui.at(btn_r, 0.0, half, btn_r.y + 4.0, 28.0), &tr("Apply JSON"), ButtonKind::Primary) {
                match Json::parse(&self.json_buf).map_err(|e| e.to_string()).and_then(|j| Pipeline::from_json(&j)) {
                    Ok(p) => {
                        self.set_pipeline(p);
                        self.json_ver = self.version;
                        self.notice = Some(tr("Applied pipeline JSON."));
                    }
                    Err(e) => self.notice = Some(e),
                }
            }
            if ui.button(ui.at(btn_r, half + 6.0, half, btn_r.y + 4.0, 28.0), &tr("Copy JSON"), ButtonKind::Normal) {
                ui.state.clipboard_out = Some(self.json_buf.clone());
                self.notice = Some(tr("Copied pipeline JSON."));
            }
            return;
        }
        if self.sel.len() > 1 {
            ui.label(Rect::new(inner.x, inner.y, inner.w, 20.0), &trf("{} blocks selected", &[&self.sel.len()]), 13.0, Font::Medium, t.ink);
            let mut y = inner.y + 30.0;
            for (how, label) in [("left", mark("Align left")), ("top", mark("Align top")), ("right", mark("Align right")), ("bottom", mark("Align bottom")), ("distribute_h", mark("Distribute across")), ("distribute_v", mark("Distribute down"))] {
                if ui.button(Rect::new(inner.x, y, inner.w, 26.0), &crate::lang::tr_dyn(label), ButtonKind::Normal) {
                    let _ = self.align(how);
                }
                y += 32.0;
            }
            if ui.button(Rect::new(inner.x, y, inner.w, 26.0), &tr("Group (⌘G)"), ButtonKind::Normal) {
                self.group_selection();
            }
            return;
        }
        let Some(id) = self.sel.first().copied() else {
            let mut y = inner.y;
            ui.label(Rect::new(inner.x, y, inner.w, 20.0), &tr("Pipeline"), 13.0, Font::Medium, t.ink);
            y += 26.0;
            ui.label(Rect::new(inner.x, y, inner.w, 16.0), &tr("Name"), 11.0, Font::Regular, t.muted);
            y += 18.0;
            let mut name = self.pipe.name.clone();
            // Text fields return true only on Enter: keep every keystroke (the text is rebuilt from
            // the pipeline each frame, so an uncommitted edit would be lost).
            ui.text_field(modeldive_ui::id("canvas-name"), Rect::new(inner.x, y, inner.w, 26.0), &mut name, &tr("Untitled"));
            if name != self.pipe.name {
                self.pipe.name = name;
                self.changed();
            }
            y += 36.0;
            let help = tr("Drag a block from the palette, or double-click it. Drag from an output (right) to an input (left) to wire them; wires are coloured by what they carry and refused when the types do not fit or would make a loop. Select a block to edit its values here. ⌘↩ runs everything, ⇧⌘↩ runs up to the selected block.");
            let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 200.0), &help, 12.0, Font::Regular, t.ink2);
            y += h + 12.0;
            let mut snap = self.snap;
            if ui.checkbox(Rect::new(inner.x, y, inner.w, 22.0), &tr("Snap to grid"), &mut snap) {
                self.snap = snap;
            }
            y += 30.0;
            if self.issues.as_ref().is_none_or(|(v, _)| *v != self.version) {
                self.issues = Some((self.version, self.pipe.validate(&self.caps)));
            }
            let issues = self.issues.as_ref().map(|(_, i)| i.clone()).unwrap_or_default();
            if !issues.is_empty() {
                ui.label(Rect::new(inner.x, y, inner.w, 18.0), &trf("{} issues", &[&issues.len()]), 12.0, Font::Medium, t.warning);
                y += 20.0;
                for i in issues.iter().take(8) {
                    let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 60.0), &format!("• {}", i.message), 11.0, Font::Regular, if i.error { t.critical } else { t.muted });
                    y += h + 2.0;
                }
            }
            return;
        };
        let Some(node) = self.pipe.node(id).cloned() else { return };
        let mut y = inner.y;
        ui.label(Rect::new(inner.x, y, inner.w, 20.0), &node.display_title(&self.caps), 14.0, Font::Medium, t.ink);
        y += 22.0;
        ui.label(Rect::new(inner.x, y, inner.w, 16.0), &format!("#{} · {}", node.id, node.kind.slug()), 11.0, Font::Mono, t.muted);
        y += 22.0;
        // Status, error, preview.
        let bs = self.state.lock().ok().and_then(|s| s.blocks.get(&id).cloned()).unwrap_or_default();
        let status = status_label(&bs.status);
        ui.label(Rect::new(inner.x, y, inner.w, 18.0), &status, 12.0, Font::Medium, status_colour(&t, &bs.status));
        y += 20.0;
        if let Status::Failed(e) | Status::Skipped(e) = &bs.status {
            let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 120.0), e, 11.5, Font::Regular, if matches!(bs.status, Status::Failed(_)) { t.critical } else { t.muted });
            y += h + 6.0;
        }
        let cap = match &node.kind {
            BlockKind::Cap(c) => Some(c.as_str()),
            _ => None,
        };
        let (nums, text) = exec::preview_for(cap, &bs);
        for (k, v) in nums.iter().take(6) {
            ui.label(Rect::new(inner.x, y, inner.w * 0.6, 16.0), k, 11.0, Font::Regular, t.muted);
            ui.label_right(Rect::new(inner.x, y, inner.w, 16.0), &modeldive_ui::charts::fmt(*v as f32), 11.0, Font::Mono, t.ink);
            y += 16.0;
        }
        if !text.is_empty() && nums.is_empty() {
            let h = ui.paragraph(Rect::new(inner.x, y, inner.w, 48.0), &text, 11.0, Font::Regular, t.ink2);
            y += h.min(48.0) + 4.0;
        }
        // Buttons: run this block, open in view.
        let half = (inner.w - 6.0) / 2.0;
        if ui.button_enabled(Rect::new(inner.x, y + 4.0, half, 26.0), &tr("Run to here"), ButtonKind::Normal, !self.running()) {
            if let Err(e) = self.start_run(ctx, Target::UpTo(id)) {
                self.notice = Some(e);
            }
        }
        let view = match &node.kind {
            BlockKind::Cap(c) => self.caps.iter().find(|x| &x.name == c).and_then(|x| x.view.map(|v| v.0)),
            _ => None,
        };
        if ui.button_enabled(Rect::new(inner.x + half + 6.0, y + 4.0, half, 26.0), &tr("Open in view"), ButtonKind::Normal, view.is_some()) {
            if let Some(v) = view {
                ctx.open_in(v, crate::workspace::Target::new());
            }
        }
        y += 40.0;
        ui.divider_h(inner.x, inner.right(), y);
        y += 8.0;
        // The form, from the schema.
        let (ins, _) = self.ports_of(&node).unwrap_or_default();
        let cap = match &node.kind {
            BlockKind::Cap(c) => self.caps.iter().find(|x| &x.name == c).cloned(),
            _ => None,
        };
        let mut fields: Vec<(String, PortTy, &'static [&'static str], String)> = Vec::new();
        match &node.kind {
            BlockKind::Param => {
                fields.push(("name".into(), PortTy::Text, &[], tr("Name (for --set name=…)")));
                fields.push(("type".into(), PortTy::Text, &["model", "dataset", "text", "number", "bool", "path", "list", "any"], tr("Type")));
                fields.push(("value".into(), node.param_type(), &[], tr("Value")));
            }
            BlockKind::Constant => fields.push(("value".into(), PortTy::Any, &[], tr("Value (JSON)"))),
            BlockKind::Compare => {
                fields.push(("op".into(), PortTy::Text, &["<", "<=", ">", ">=", "==", "!="], tr("Test")));
                fields.push(("a".into(), PortTy::Any, &[], "a".into()));
                fields.push(("b".into(), PortTy::Any, &[], "b".into()));
            }
            BlockKind::ForEach => fields.push(("items".into(), PortTy::List, &[], tr("Items (one per line) when no list is wired"))),
            BlockKind::If => fields.push(("condition".into(), PortTy::Bool, &[], tr("Condition when none is wired"))),
            BlockKind::Note => fields.push(("text".into(), PortTy::Text, &[], tr("Text"))),
            BlockKind::Cap(_) => {
                for p in ins.iter().filter(|p| p.name != "after" && p.name != "model") {
                    let choices = cap.as_ref().and_then(|c| c.params.iter().find(|q| q.name == p.name)).map(|q| q.choices).unwrap_or(&[]);
                    fields.push((p.name.clone(), p.ty, choices, p.name.clone()));
                }
            }
        }
        let mut title = node.title.clone();
        let mut changed: Option<(String, Json)> = None;
        let mut new_title = None;
        let draft = self.draft.clone();
        let mut new_draft: Option<Option<(u64, String)>> = None;
        let wired: HashMap<String, String> = self.pipe.edges.iter().filter(|e| e.to == id).map(|e| (e.input.clone(), format!("← #{} {}{}", e.from, e.out, e.pick.as_ref().map(|p| format!(" · {p}")).unwrap_or_default()))).collect();
        let area = Rect::new(inner.x, y, inner.w, inner.bottom() - y);
        ui.scroll(modeldive_ui::id2("canvas-form", id as usize), area, |ui, a| {
            let mut yy = a.y;
            ui.label(Rect::new(a.x, yy, a.w, 16.0), &tr("Title"), 11.0, Font::Regular, t.muted);
            yy += 17.0;
            ui.text_field(modeldive_ui::id2("canvas-title", id as usize), Rect::new(a.x, yy, a.w, 26.0), &mut title, &tr("Default title"));
            if title != node.title {
                new_title = Some(title.clone());
            }
            yy += 32.0;
            for (k, (name, ty, choices, label)) in fields.iter().enumerate() {
                ui.label(Rect::new(a.x, yy, a.w, 16.0), label, 11.0, Font::Regular, t.muted);
                let dot = Rect::new(a.right() - 10.0, yy + 4.0, 8.0, 8.0);
                ui.canvas.fill_circle(dot.x + 4.0, dot.y + 4.0, 3.5, t.palette[ty.colour()]);
                yy += 17.0;
                let fr = Rect::new(a.x, yy, a.w, 26.0);
                if let Some(w) = wired.get(name) {
                    ui.label(fr, w, 12.0, Font::Mono, t.series);
                } else if !choices.is_empty() {
                    let cur = node.param_str(name);
                    let opts: Vec<String> = std::iter::once("—".to_string()).chain(choices.iter().map(|c| c.to_string())).collect();
                    let at = choices.iter().position(|c| *c == cur).map(|i| i + 1).unwrap_or(0);
                    if let Some(i) = ui.dropdown(modeldive_ui::id2("canvas-choice", id as usize * 64 + k), fr, &opts, at) {
                        changed = Some((name.clone(), if i == 0 { Json::Null } else { Json::from(choices[i - 1]) }));
                    }
                } else if *ty == PortTy::Bool {
                    let mut on = node.param(name).is_some_and(|v| v.as_bool() == Some(true));
                    if ui.checkbox(fr, label, &mut on) {
                        changed = Some((name.clone(), Json::Bool(on)));
                    }
                } else {
                    let big = matches!(ty, PortTy::Any | PortTy::List) || name == "text";
                    let fid = if big { modeldive_ui::id2("canvas-area", id as usize * 64 + k) } else { modeldive_ui::id2("canvas-field", id as usize * 64 + k) };
                    // While a field has focus its raw text is kept (so "0." or "[1," survive parsing).
                    let mut s = match &draft {
                        Some((w, d)) if *w == fid => d.clone(),
                        _ => node.param_str(name),
                    };
                    let before = s.clone();
                    let fr = if big { Rect::new(a.x, yy, a.w, 70.0) } else { fr };
                    let edited = if big { ui.text_area(fid, fr, &mut s, "") } else { ui.text_field(fid, fr, &mut s, "") };
                    if ui.state.focus == Some(fid) {
                        new_draft = Some(Some((fid, s.clone())));
                    } else if draft.as_ref().is_some_and(|(w, _)| *w == fid) {
                        new_draft = Some(None);
                    }
                    if edited || s != before {
                        changed = Some((name.clone(), parse_value(&s, *ty)));
                    }
                    if big {
                        yy += 44.0;
                    }
                }
                yy += 32.0;
            }
            yy - a.y
        });
        if let Some(d) = new_draft {
            self.draft = d;
        }
        if let Some(t) = new_title {
            if let Some(n) = self.pipe.node_mut(id) {
                n.title = t;
            }
            self.changed();
        }
        if let Some((k, v)) = changed {
            // One undo step per field being typed in, not per keystroke.
            if self.typing.as_ref() != Some(&(id, k.clone())) {
                self.edit();
                self.typing = Some((id, k.clone()));
            } else {
                self.changed();
            }
            if let Some(n) = self.pipe.node_mut(id) {
                n.params.insert(k.clone(), v.clone());
            }
            if node.kind == BlockKind::Param && k == "value" {
                let name = node.param_str("name");
                self.overrides.retain(|(n, _)| *n != name);
            }
        }
    }

    fn draw_graph(&mut self, ui: &mut Ui, a: Rect) {
        let t = ui.theme.clone();
        // One lock for the whole frame's drawing (the run's worker waits a few milliseconds).
        let st_arc = self.state.clone();
        let guard = st_arc.lock();
        let empty = HashMap::new();
        let statuses: &HashMap<u32, exec::BlockState> = guard.as_ref().map(|g| &g.blocks).unwrap_or(&empty);
        // The key of the cached picture: everything but the run's statuses that changes how the graph looks
        // (statuses are compared per block, so a run redraws only the blocks that changed).
        let key = {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for v in [self.version, self.zoom.to_bits() as u64, self.pan.0.to_bits() as u64, self.pan.1.to_bits() as u64, a.x.to_bits() as u64, a.y.to_bits() as u64, a.w.to_bits() as u64, a.h.to_bits() as u64, t.dark as u64, self.sel.iter().fold(0u64, |h, s| h.wrapping_mul(31).wrapping_add(*s as u64 + 1)), self.sel_edge.map_or(0, |e| e as u64 + 1), ui.canvas.scale.to_bits() as u64] {
                h = (h ^ v).wrapping_mul(0x100_0000_01b3);
            }
            h
        };
        let sigs: HashMap<u32, (u64, bool)> = statuses.iter().map(|(k, b)| (*k, block_sig(b))).collect();
        let live = !matches!(self.drag, Drag::None);
        let nocache = std::env::var_os("MODELDIVE_CANVAS_NOCACHE").is_some();
        let nodes = self.pipe.nodes.clone();
        let geoms: HashMap<u32, Geom> = nodes.iter().map(|n| (n.id, self.geom(n))).collect();
        // Which blocks changed since the cached picture (None = draw everything).
        let dirty: Option<Vec<Rect>> = if live || nocache || !self.cache.as_ref().is_some_and(|(k, _)| *k == key) {
            None
        } else {
            let mut rects = Vec::new();
            let mut full = false;
            for n in &nodes {
                let (now, old) = (sigs.get(&n.id), self.block_sigs.get(&n.id));
                if now.map(|s| s.0) == old.map(|s| s.0) {
                    continue;
                }
                // A skipped block dims its incoming wires: redraw everything.
                if now.is_some_and(|s| s.1) || old.is_some_and(|s| s.1) {
                    full = true;
                    break;
                }
                let br = self.block_rect(a, n, &geoms[&n.id]);
                // Taller by a preview either way (the block grows when it gets one).
                rects.push(Rect::new(br.x - 4.0, br.y - 4.0, br.w + 8.0, br.h + (PREVIEW_H + 8.0) * self.zoom));
            }
            (!full).then_some(rects)
        };
        ui.canvas.push_clip(a);
        match &dirty {
            Some(rects) => {
                if let Some((_, g)) = &self.cache {
                    ui.canvas.put(g);
                }
                for r in rects {
                    ui.canvas.push_clip(*r);
                    self.draw_scene(ui, a, *r, statuses, &geoms);
                    ui.canvas.pop_clip();
                    if let Some((_, g)) = self.cache.as_mut() {
                        ui.canvas.grab_into(g, *r);
                    }
                }
                self.patched = rects.len();
            }
            None => {
                self.draw_scene(ui, a, a, statuses, &geoms);
                self.patched = usize::MAX;
            }
        }
        drop(guard);
        if dirty.is_none() && !live {
            self.cache = Some((key, ui.canvas.grab(a)));
        }
        if !live {
            self.block_sigs = sigs;
        }
        // Live overlays (not cached): wire being dragged, rubber band, hover highlight.
        let (mx, my) = ui.input.mouse;
        if let Drag::Wire { from, out, ty } = self.drag.clone() {
            if let Some(n) = self.pipe.node(from).cloned() {
                let g = self.geom(&n);
                if let Some(p0) = self.port_pos(a, &n, &g, &out, false) {
                    let ok = self.hover_port.as_ref().map(|(to, input, is_in)| *is_in && self.pipe.check_wire(&self.caps, from, &out, *to, input, false).is_ok());
                    let col = match ok {
                        Some(true) => t.good,
                        Some(false) => t.critical,
                        None => t.palette[ty.colour()],
                    };
                    wire(ui, p0, (mx, my), 2.5, col);
                }
            }
        }
        if let Drag::Band(s) = self.drag {
            let r = Rect::new(s.0.min(mx), s.1.min(my), (s.0 - mx).abs(), (s.1 - my).abs());
            ui.canvas.fill_rect(r, t.series.with_alpha(0.12));
            ui.canvas.stroke_round_rect(r, 2.0, 1.0, t.series);
        }
        // Minimap (small, drawn every frame over the cached picture).
        self.minimap(ui, a);
        ui.canvas.pop_clip();
    }


    /// Draw the graph (grid, groups, wires, blocks) where it meets `cull` (the clip is set by the caller).
    fn draw_scene(&mut self, ui: &mut Ui, a: Rect, cull: Rect, statuses: &HashMap<u32, exec::BlockState>, geoms: &HashMap<u32, Geom>) {
        let t = ui.theme.clone();
        let def = exec::BlockState::default();
        ui.canvas.fill_rect(a, t.page);
        // Grid.
        let step = GRID * self.zoom * if self.zoom < 0.5 { 4.0 } else { 1.0 };
        if step >= 6.0 {
            let gc = t.grid.with_alpha(0.5);
            let mut x = a.x + self.pan.0.rem_euclid(step);
            while x < a.right() {
                ui.canvas.fill_rect(Rect::new(x, a.y, 1.0 / ui.canvas.scale, a.h), gc);
                x += step;
            }
            let mut y = a.y + self.pan.1.rem_euclid(step);
            while y < a.bottom() {
                ui.canvas.fill_rect(Rect::new(a.x, y, a.w, 1.0 / ui.canvas.scale), gc);
                y += step;
            }
        }
        // Groups.
        for g in self.pipe.groups.clone() {
            let (x, y) = self.to_screen(a, g.x, g.y);
            let r = Rect::new(x, y, g.w * self.zoom, g.h * self.zoom);
            if r.intersect(&cull).w <= 0.0 {
                continue;
            }
            ui.canvas.fill_round_rect(r, 10.0, t.wash.with_alpha(0.6));
            ui.canvas.stroke_round_rect(r, 10.0, 1.0, t.border);
            if self.zoom > 0.35 {
                ui.label(Rect::new(r.x + 10.0, r.y + 6.0, r.w - 20.0, 18.0), &g.title, 12.0 * self.zoom.max(0.7), Font::Medium, t.muted);
            }
        }
        // Geometry of every block, culled.
        let nodes = self.pipe.nodes.clone();
        // Wires.
        for (k, e) in self.pipe.edges.iter().enumerate() {
            let (Some(na), Some(nb)) = (self.pipe.node(e.from), self.pipe.node(e.to)) else { continue };
            let (Some(p0), Some(p1)) = (self.port_pos(a, na, &geoms[&na.id], &e.out, false), self.port_pos(a, nb, &geoms[&nb.id], &e.input, true)) else { continue };
            if (p0.0.max(p1.0) < cull.x || p0.0.min(p1.0) > cull.right()) || (p0.1.max(p1.1) < cull.y - 40.0 || p0.1.min(p1.1) > cull.bottom() + 40.0) {
                continue;
            }
            let ty = geoms[&na.id].outs.iter().find(|(p, _)| p.name == e.out).map(|(p, _)| p.ty).unwrap_or(PortTy::Any);
            let skipped = matches!(statuses.get(&e.to).map(|b| &b.status), Some(Status::Skipped(_)));
            let col = if e.input == "after" { t.muted } else { t.palette[ty.colour()] };
            let col = if skipped { col.with_alpha(0.3) } else { col };
            let w = if self.sel_edge == Some(k) { 3.5 } else { 2.0 } * self.zoom.clamp(0.5, 1.5);
            wire(ui, p0, p1, w, col);
            if let Some(pk) = &e.pick {
                if self.zoom > 0.6 && !pk.is_empty() {
                    let mid = ((p0.0 + p1.0) / 2.0, (p0.1 + p1.1) / 2.0);
                    let tw = ui.text_width(pk, 10.0, Font::Mono) + 8.0;
                    let r = Rect::new(mid.0 - tw / 2.0, mid.1 - 8.0, tw, 16.0);
                    ui.canvas.fill_round_rect(r, 4.0, t.surface);
                    ui.canvas.stroke_round_rect(r, 4.0, 1.0, col);
                    ui.label_center(r, pk, 10.0, Font::Mono, t.ink2);
                }
            }
        }
        // Blocks. Screen readers see them as a list (title, kind, status); pressing one selects it.
        let list = modeldive_ui::id("canvas.blocks");
        let mut ln = modeldive_ui::a11y::Node::new(list, modeldive_ui::a11y::Role::List, &crate::lang::tr("Pipeline blocks"), a);
        ln.value = Some(format!("{} blocks, {} wires", nodes.len(), self.pipe.edges.len()));
        ui.a11y_node(ln);
        for n in &nodes {
            let g = &geoms[&n.id];
            let br = self.block_rect(a, n, g);
            let st = statuses.get(&n.id).unwrap_or(&def);
            let label = format!("{} ({}), {}", n.display_title(&self.caps), n.kind.slug(), st.status.slug());
            if ui.a11y_item(list, br, &label, self.sel.contains(&n.id)) {
                self.sel = vec![n.id];
                self.changed();
            }
            if br.right() < cull.x || br.x > cull.right() || br.bottom() < cull.y || br.y > cull.bottom() {
                continue;
            }
            self.draw_block(ui, a, n, g, br, st);
        }
    }

    fn draw_block(&mut self, ui: &mut Ui, a: Rect, n: &Node, g: &Geom, br: Rect, st: &exec::BlockState) {
        let t = ui.theme.clone();
        let z = self.zoom;
        let selected = self.sel.contains(&n.id);
        let ty_col = match &n.kind {
            BlockKind::Cap(c) => t.palette[group_colour(pipeline::cap_group(c))],
            BlockKind::Note => t.warning,
            _ => t.palette[7],
        };
        if n.kind == BlockKind::Note {
            ui.canvas.fill_round_rect(br, 6.0 * z, t.warning.with_alpha(0.15));
            ui.canvas.stroke_round_rect(br, 6.0 * z, if selected { 2.0 } else { 1.0 }, if selected { t.series } else { t.warning.with_alpha(0.6) });
            if z > 0.4 {
                ui.paragraph(br.inset(8.0 * z), &crate::lang::tr_dyn(&n.param_str("text")), 11.5 * z, Font::Regular, t.ink2);
            }
            return;
        }
        ui.canvas.fill_round_rect(br, 8.0 * z, t.surface);
        let border = match &st.status {
            Status::Failed(_) => t.critical,
            Status::Running { .. } => t.series,
            _ if selected => t.series,
            _ => t.border,
        };
        ui.canvas.stroke_round_rect(br, 8.0 * z, if selected || matches!(st.status, Status::Failed(_) | Status::Running { .. }) { 2.0 } else { 1.0 }, border);
        // Header band with the group colour and the status.
        let head = Rect::new(br.x, br.y, br.w, HEAD_H * z);
        ui.canvas.fill_round_rect(Rect::new(head.x + 1.0, head.y + 1.0, head.w - 2.0, head.h - 1.0), 7.0 * z, ty_col.with_alpha(0.16));
        ui.canvas.fill_rect(Rect::new(head.x + 1.0, head.y + head.h - 2.0, head.w - 2.0, 1.0), ty_col.with_alpha(0.4));
        let sc = status_colour(&t, &st.status);
        ui.canvas.fill_circle(head.right() - 12.0 * z, head.y + head.h / 2.0, 4.5 * z, sc);
        if let Status::Running { progress, .. } = &st.status {
            ui.canvas.fill_rect(Rect::new(head.x + 2.0, head.bottom() - 3.0, (head.w - 4.0) * progress.clamp(0.02, 1.0), 3.0), t.series);
            ui.state.animating = true;
        }
        // The "after" port on the header's left.
        let after = self.to_screen(a, n.x, n.y + HEAD_H / 2.0);
        if !n.kind.is_control() {
            ui.canvas.fill_circle(after.0, after.1, 4.0 * z.max(0.6), t.muted);
        }
        if z < 0.32 {
            return;
        }
        let title = n.display_title(&self.caps);
        ui.label(Rect::new(head.x + 10.0 * z, head.y, head.w - 30.0 * z, head.h), &title, 12.5 * z, Font::Medium, t.ink);
        // Ports.
        for (p, y) in &g.ins {
            let (px, py) = self.to_screen(a, n.x, n.y + y);
            ui.canvas.fill_circle(px, py, 4.5 * z.max(0.6), t.palette[p.ty.colour()]);
            if z >= 0.55 {
                let wired = self.pipe.edges.iter().any(|e| e.to == n.id && e.input == p.name);
                let val = if wired { String::new() } else { short_value(n.param(&p.name)) };
                let lab = if val.is_empty() { p.name.clone() } else { format!("{} = {}", p.name, val) };
                let col = if p.required && !wired && val.is_empty() { t.warning } else { t.ink2 };
                ui.label(Rect::new(px + 9.0 * z, py - ROW_H * z / 2.0, BLOCK_W * z * 0.62, ROW_H * z), &lab, 11.0 * z, Font::Regular, col);
            }
        }
        if g.hidden > 0 && z >= 0.55 {
            let y = n.y + HEAD_H + ROW_H / 2.0 + 2.0 + g.ins.len().max(g.outs.len()) as f32 * ROW_H;
            let (px, py) = self.to_screen(a, n.x, y);
            ui.label(Rect::new(px + 9.0 * z, py - ROW_H * z / 2.0, BLOCK_W * z * 0.8, ROW_H * z), &trf("+ {} more", &[&g.hidden]), 10.5 * z, Font::Regular, t.muted);
        }
        for (p, y) in &g.outs {
            let (px, py) = self.to_screen(a, n.x + BLOCK_W, n.y + y);
            ui.canvas.fill_circle(px, py, 4.5 * z.max(0.6), t.palette[p.ty.colour()]);
            if z >= 0.55 {
                let w = BLOCK_W * z * 0.4;
                ui.label_right(Rect::new(px - 9.0 * z - w, py - ROW_H * z / 2.0, w, ROW_H * z), &p.name, 11.0 * z, Font::Regular, t.ink2);
            }
        }
        // Preview.
        if matches!(st.status, Status::Idle | Status::Queued) || z < 0.45 {
            return;
        }
        let pr = Rect::new(br.x + 8.0 * z, br.bottom() - PREVIEW_H * z, br.w - 16.0 * z, PREVIEW_H * z - 6.0 * z);
        ui.canvas.fill_rect(Rect::new(pr.x, pr.y - 3.0 * z, pr.w, 1.0), t.border);
        match &st.status {
            Status::Failed(e) => {
                ui.paragraph(pr, e, 10.5 * z, Font::Regular, t.critical);
                return;
            }
            Status::Running { message, .. } => {
                ui.label(pr, if message.is_empty() { "…" } else { message }, 10.5 * z, Font::Regular, t.series);
                return;
            }
            Status::Skipped(why) => {
                ui.paragraph(pr, &trf("Skipped: {}", &[why]), 10.5 * z, Font::Regular, t.muted);
                return;
            }
            Status::Cancelled => {
                ui.label(pr, &tr("Cancelled"), 10.5 * z, Font::Regular, t.muted);
                return;
            }
            _ => {}
        }
        // A thumbnail when the block made a picture.
        if let Some(png) = &st.png {
            let key = png.len() as u64 ^ (png.get(png.len() / 2).copied().unwrap_or(0) as u64) << 32;
            if self.thumbs.get(&n.id).is_none_or(|t| t.0 != key) {
                if let Some((w, h, px)) = modeldive_ui::png::decode(png) {
                    self.thumbs.insert(n.id, (key, w, h, px));
                }
            }
            if let Some((_, w, h, px)) = self.thumbs.get(&n.id) {
                let th = pr.h;
                let tw = th * *w as f32 / (*h).max(1) as f32;
                ui.canvas.draw_image(px, *w, *h, Rect::new(pr.x, pr.y, tw.min(pr.w * 0.5), th), true);
            }
        }
        let cap = match &n.kind {
            BlockKind::Cap(c) => Some(c.as_str()),
            _ => None,
        };
        let (nums, text) = exec::preview_for(cap, st);
        // Numbers from a For each run (arrays) become a tiny bar chart.
        let series: Vec<f32> = st.output("result").and_then(Json::as_array).map(|a| a.iter().filter_map(|x| exec::preview(&exec::BlockState { outputs: vec![("result".into(), x.clone())], ..Default::default() }).0.first().map(|v| v.1 as f32)).collect()).unwrap_or_default();
        if series.len() >= 2 {
            let hi = series.iter().cloned().fold(f32::MIN, f32::max).max(1e-9);
            let bw = pr.w / series.len() as f32;
            for (i, v) in series.iter().enumerate() {
                let h = (v / hi).clamp(0.0, 1.0) * (pr.h - 2.0);
                ui.canvas.fill_rect(Rect::new(pr.x + i as f32 * bw + 1.0, pr.bottom() - h, bw - 2.0, h), t.series);
            }
            return;
        }
        if !nums.is_empty() {
            let line = nums.iter().take(3).map(|(k, v)| if k.is_empty() { modeldive_ui::charts::fmt(*v as f32) } else { format!("{k} {}", modeldive_ui::charts::fmt(*v as f32)) }).collect::<Vec<_>>().join("  ·  ");
            ui.paragraph(pr, &line, 10.5 * z, Font::Mono, t.ink);
        } else {
            let badge = if st.status == Status::Cached { format!("{} · ", tr("cached")) } else { String::new() };
            ui.paragraph(pr, &format!("{badge}{text}"), 10.5 * z, Font::Regular, t.ink2);
        }
        if st.status == Status::Cached && !nums.is_empty() {
            ui.label_right(Rect::new(pr.x, pr.y - 2.0, pr.w, 12.0 * z), &tr("cached"), 9.5 * z, Font::Regular, t.muted);
        }
    }

    fn minimap(&mut self, ui: &mut Ui, a: Rect) {
        if self.pipe.nodes.len() < 2 {
            return;
        }
        let t = ui.theme.clone();
        let mr = Rect::new(a.right() - 170.0, a.bottom() - 110.0, 160.0, 100.0);
        let (x0, y0, x1, y1) = self.pipe.nodes.iter().fold((f32::MAX, f32::MAX, f32::MIN, f32::MIN), |b, n| (b.0.min(n.x), b.1.min(n.y), b.2.max(n.x + BLOCK_W), b.3.max(n.y + 120.0)));
        let vis0 = self.to_graph(a, a.x, a.y);
        let vis1 = self.to_graph(a, a.right(), a.bottom());
        let (x0, y0, x1, y1) = (x0.min(vis0.0), y0.min(vis0.1), x1.max(vis1.0), y1.max(vis1.1));
        let s = ((mr.w - 8.0) / (x1 - x0).max(1.0)).min((mr.h - 8.0) / (y1 - y0).max(1.0));
        ui.canvas.fill_round_rect(mr, 6.0, t.surface.with_alpha(0.92));
        ui.canvas.stroke_round_rect(mr, 6.0, 1.0, t.border);
        let m = |x: f32, y: f32| (mr.x + 4.0 + (x - x0) * s, mr.y + 4.0 + (y - y0) * s);
        let statuses: HashMap<u32, Status> = self.state.lock().map(|s| s.blocks.iter().map(|(k, b)| (*k, b.status.clone())).collect()).unwrap_or_default();
        for n in &self.pipe.nodes {
            let (x, y) = m(n.x, n.y);
            let c = statuses.get(&n.id).map(|s| status_colour(&t, s)).unwrap_or(t.muted);
            ui.canvas.fill_rect(Rect::new(x, y, (BLOCK_W * s).max(2.0), (60.0 * s).max(2.0)), c.with_alpha(0.8));
        }
        let (vx, vy) = m(vis0.0, vis0.1);
        let (vx1, vy1) = m(vis1.0, vis1.1);
        ui.canvas.stroke_round_rect(Rect::new(vx, vy, vx1 - vx, vy1 - vy), 2.0, 1.0, t.series);
        // Click or drag on the minimap moves the view there.
        if ui.hover(mr) && ui.input.down && matches!(self.drag, Drag::None | Drag::Pan(_)) {
            let gx = x0 + (ui.input.mouse.0 - mr.x - 4.0) / s;
            let gy = y0 + (ui.input.mouse.1 - mr.y - 4.0) / s;
            self.pan = (a.w / 2.0 - gx * self.zoom, a.h / 2.0 - gy * self.zoom);
            self.drag = Drag::Pan(ui.input.mouse);
        }
    }

    /// What is under the pointer: (block, port name, is input).
    fn hit_port(&mut self, a: Rect, mx: f32, my: f32) -> Option<(u32, String, bool)> {
        let r2 = (9.0 * self.zoom.max(0.7)).powi(2);
        for n in self.pipe.nodes.clone().iter().rev() {
            let g = self.geom(n);
            let br = self.block_rect(a, n, &g);
            if mx < br.x - 12.0 || mx > br.right() + 12.0 || my < br.y - 4.0 || my > br.bottom() + 4.0 {
                continue;
            }
            if !n.kind.is_control() {
                let p = self.to_screen(a, n.x, n.y + HEAD_H / 2.0);
                if (p.0 - mx).powi(2) + (p.1 - my).powi(2) < r2 {
                    return Some((n.id, "after".into(), true));
                }
            }
            for (p, y) in &g.ins {
                let s = self.to_screen(a, n.x, n.y + y);
                if (s.0 - mx).powi(2) + (s.1 - my).powi(2) < r2 {
                    return Some((n.id, p.name.clone(), true));
                }
            }
            for (p, y) in &g.outs {
                let s = self.to_screen(a, n.x + BLOCK_W, n.y + y);
                if (s.0 - mx).powi(2) + (s.1 - my).powi(2) < r2 {
                    return Some((n.id, p.name.clone(), false));
                }
            }
        }
        None
    }

    fn hit_block(&mut self, a: Rect, mx: f32, my: f32) -> Option<u32> {
        for n in self.pipe.nodes.clone().iter().rev() {
            let g = self.geom(n);
            if self.block_rect(a, n, &g).contains(mx, my) {
                return Some(n.id);
            }
        }
        None
    }

    fn hit_edge(&mut self, a: Rect, mx: f32, my: f32) -> Option<usize> {
        let mut best = None;
        for (k, e) in self.pipe.edges.clone().iter().enumerate() {
            let (Some(na), Some(nb)) = (self.pipe.node(e.from).cloned(), self.pipe.node(e.to).cloned()) else { continue };
            let (ga, gb) = (self.geom(&na), self.geom(&nb));
            let (Some(p0), Some(p1)) = (self.port_pos(a, &na, &ga, &e.out, false), self.port_pos(a, &nb, &gb, &e.input, true)) else { continue };
            for i in 0..=24 {
                let (x, y) = bezier(p0, p1, i as f32 / 24.0);
                let d = (x - mx).powi(2) + (y - my).powi(2);
                if d < 36.0 && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((k, d));
                }
            }
        }
        best.map(|(k, _)| k)
    }

    fn pointer(&mut self, ui: &mut Ui, ctx: &mut Ctx, a: Rect) {
        let inp = ui.input;
        let (mx, my) = inp.mouse;
        let inside = ui.hover(a);
        self.hover_port = if inside { self.hit_port(a, mx, my) } else { None };
        // Wheel: pan; ⌘-wheel or pinch: zoom about the pointer.
        if inside && (inp.scroll.0 != 0.0 || inp.scroll.1 != 0.0) {
            if inp.command {
                self.zoom_about(a, mx, my, (1.0 + inp.scroll.1 * 0.01).clamp(0.8, 1.25));
            } else {
                self.pan.0 += inp.scroll.0;
                self.pan.1 += inp.scroll.1;
            }
        }
        if inside && inp.zoom != 0.0 {
            self.zoom_about(a, mx, my, 1.0 + inp.zoom);
        }
        if inp.pressed && inside {
            if inp.option {
                self.drag = Drag::Pan((mx, my));
            } else if let Some((id, port, is_in)) = self.hover_port.clone() {
                if is_in {
                    // Pick a wire up from its input end.
                    if let Some(k) = self.pipe.edges.iter().position(|e| e.to == id && e.input == port) {
                        self.edit();
                        let e = self.pipe.edges.remove(k);
                        let ty = self.pipe.node(e.from).cloned().and_then(|n| self.ports_of(&n)).and_then(|(_, o)| o.into_iter().find(|p| p.name == e.out)).map(|p| p.ty).unwrap_or(PortTy::Any);
                        self.drag = Drag::Wire { from: e.from, out: e.out, ty };
                    }
                } else {
                    let ty = self.pipe.node(id).cloned().and_then(|n| self.ports_of(&n)).and_then(|(_, o)| o.into_iter().find(|p| p.name == port)).map(|p| p.ty).unwrap_or(PortTy::Any);
                    self.drag = Drag::Wire { from: id, out: port, ty };
                }
            } else if let Some(id) = self.hit_block(a, mx, my) {
                if inp.shift {
                    if let Some(i) = self.sel.iter().position(|s| *s == id) {
                        self.sel.remove(i);
                    } else {
                        self.sel.push(id);
                    }
                } else if !self.sel.contains(&id) {
                    self.sel = vec![id];
                }
                self.sel_edge = None;
                if inp.double {
                    // Double-click: show more ports (or fewer).
                    if !self.expanded.remove(&id) {
                        self.expanded.insert(id);
                    }
                }
                let orig = self.sel.iter().filter_map(|s| self.pipe.node(*s).map(|n| (*s, n.x, n.y))).collect();
                self.drag = Drag::Nodes { start: (mx, my), orig, moved: false };
                self.changed();
            } else if let Some(k) = self.hit_edge(a, mx, my) {
                self.sel_edge = Some(k);
                self.sel.clear();
                self.changed();
            } else {
                if !inp.shift {
                    self.sel.clear();
                }
                self.sel_edge = None;
                self.drag = Drag::Band((mx, my));
                self.changed();
            }
        }
        if inp.down {
            match self.drag.clone() {
                Drag::Pan((px, py)) => {
                    self.pan.0 += mx - px;
                    self.pan.1 += my - py;
                    self.drag = Drag::Pan((mx, my));
                }
                Drag::Nodes { start, orig, moved } => {
                    let (dx, dy) = ((mx - start.0) / self.zoom, (my - start.1) / self.zoom);
                    if !moved && dx.abs() + dy.abs() > 2.0 {
                        self.edit();
                    }
                    let moved = moved || dx.abs() + dy.abs() > 2.0;
                    if moved {
                        for (id, x, y) in &orig {
                            let s = self.snap;
                            if let Some(n) = self.pipe.node_mut(*id) {
                                n.x = snap(x + dx, s);
                                n.y = snap(y + dy, s);
                            }
                        }
                    }
                    self.drag = Drag::Nodes { start, orig, moved };
                }
                _ => {}
            }
        }
        if inp.released {
            match std::mem::replace(&mut self.drag, Drag::None) {
                Drag::Wire { from, out, .. } => {
                    if let Some((to, input, true)) = self.hover_port.clone() {
                        match self.pipe.check_wire(&self.caps, from, &out, to, &input, false) {
                            Ok(()) => {
                                self.edit();
                                self.pipe.connect(from, &out, to, &input);
                                self.notice = None;
                            }
                            Err(e) => self.notice = Some(e),
                        }
                    }
                }
                Drag::Band(s) => {
                    let r = Rect::new(s.0.min(mx), s.1.min(my), (s.0 - mx).abs(), (s.1 - my).abs());
                    for n in self.pipe.nodes.clone() {
                        let g = self.geom(&n);
                        let br = self.block_rect(a, &n, &g);
                        if br.intersect(&r).w > 0.0 && br.intersect(&r).h > 0.0 && !self.sel.contains(&n.id) {
                            self.sel.push(n.id);
                        }
                    }
                }
                Drag::Palette(name) if inside => {
                    let (gx, gy) = self.to_graph(a, mx - 20.0, my - 12.0);
                    self.add_block(BlockKind::from_slug(&name), gx, gy);
                }
                _ => {}
            }
            self.changed();
        }
        if !matches!(self.drag, Drag::None) {
            ui.state.animating = true;
        }
        if let Drag::Palette(name) = &self.drag {
            let t = ui.theme.clone();
            let r = Rect::new(mx - 20.0, my - 12.0, 180.0, 24.0);
            ui.canvas.fill_round_rect(r, 6.0, t.surface);
            ui.canvas.stroke_round_rect(r, 6.0, 1.0, t.series);
            ui.label(r.pad(8.0, 0.0, 8.0, 0.0), name, 11.0, Font::Mono, t.ink);
        }
        let _ = ctx;
    }

    fn zoom_about(&mut self, a: Rect, mx: f32, my: f32, k: f32) {
        let before = self.to_graph(a, mx, my);
        self.zoom = (self.zoom * k).clamp(0.1, 3.0);
        let after = self.to_screen(a, before.0, before.1);
        self.pan.0 += mx - after.0;
        self.pan.1 += my - after.1;
    }

    fn read(&self) -> Json {
        let s = self.state.lock();
        let blocks = s.as_ref().map(|s| crate::pipeline::caps::blocks_json(&self.pipe, &self.caps, s)).unwrap_or(Json::Null);
        let issues: Vec<Json> = self.pipe.validate(&self.caps).into_iter().map(|i| obj! { "block" => i.node.map(Json::from).unwrap_or(Json::Null), "message" => i.message, "error" => i.error }).collect();
        obj! {
            "pipeline" => self.pipe.to_json(), "file" => self.file.as_ref().map(|f| Json::from(f.display().to_string())).unwrap_or(Json::Null),
            "selected" => Json::Array(self.sel.iter().map(|s| Json::from(*s)).collect()), "running" => self.running(),
            "blocks" => blocks, "issues" => Json::Array(issues),
            "last_run" => self.report.as_ref().map(|(r, id)| { let mut j = crate::pipeline::caps::report_json(r); j.insert("record", id.clone().map(Json::from).unwrap_or(Json::Null)); j }).unwrap_or(Json::Null),
            "zoom" => self.zoom as f64, "patched_blocks" => if self.patched == usize::MAX { Json::from("all") } else { Json::from(self.patched) }, "frame_ms" => self.frame_ms.last().map(|f| Json::from(*f as f64)).unwrap_or(Json::Null),
        }
    }

    /// The assistant's and the API's way to build a graph: a list of operations.
    fn build_ops(&mut self, ops: &Json) -> Result<Json, String> {
        let list: Vec<Json> = match ops {
            Json::Array(a) => a.clone(),
            Json::Object(_) => vec![ops.clone()],
            _ => return Err("ops is a list of {op, …}".into()),
        };
        self.edit();
        let mut made = Vec::new();
        let (cx, cy) = self.to_graph(self.area, self.area.x + self.area.w / 2.0, self.area.y + self.area.h / 2.0);
        for (i, o) in list.iter().enumerate() {
            let s = |k: &str| o.get(k).and_then(Json::as_str).unwrap_or("").to_string();
            let u = |k: &str| o.get(k).and_then(Json::as_i64).map(|v| v as u32);
            match s("op").as_str() {
                "add" => {
                    let block = s("block");
                    let kind = BlockKind::from_slug(&block);
                    if let BlockKind::Cap(c) = &kind {
                        if !self.caps.iter().any(|x| &x.name == c) {
                            return Err(format!("op {i}: no capability {c}"));
                        }
                    }
                    let x = o.get("x").and_then(Json::as_f64).map(|v| v as f32).unwrap_or(cx + made.len() as f32 * 240.0);
                    let y = o.get("y").and_then(Json::as_f64).map(|v| v as f32).unwrap_or(cy);
                    let mut n = Node::new(0, kind, x, y);
                    if let Some(p @ Json::Object(_)) = o.get("params") {
                        n.params = p.clone();
                    }
                    n.title = s("title");
                    let id = self.pipe.add(n);
                    made.push(Json::from(id));
                }
                "connect" => {
                    let (Some(from), Some(to)) = (u("from"), u("to")) else { return Err(format!("op {i}: connect needs from and to")) };
                    let (out, input) = (if s("out").is_empty() { "result".to_string() } else { s("out") }, if s("in").is_empty() { "after".to_string() } else { s("in") });
                    let pick = s("pick");
                    self.pipe.check_wire(&self.caps, from, &out, to, &input, !pick.is_empty()).map_err(|e| format!("op {i}: {e}"))?;
                    if pick.is_empty() {
                        self.pipe.connect(from, &out, to, &input);
                    } else {
                        self.pipe.connect_pick(from, &out, to, &input, &pick);
                    }
                }
                "disconnect" => {
                    let (to, input) = (u("to"), s("in"));
                    self.pipe.edges.retain(|e| !(Some(e.to) == to && e.input == input));
                }
                "remove" => {
                    let ids: Vec<u32> = o.get("ids").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_i64().map(|x| x as u32)).collect()).or_else(|| u("id").map(|x| vec![x])).unwrap_or_default();
                    self.pipe.remove(&ids);
                }
                "set" => {
                    let id = u("id").or_else(|| u("node")).ok_or(format!("op {i}: set needs id"))?;
                    let n = self.pipe.node_mut(id).ok_or(format!("op {i}: no block {id}"))?;
                    if let Some(p) = o.get("params").and_then(Json::as_object) {
                        for (k, v) in p {
                            n.params.insert(k.clone(), v.clone());
                        }
                    }
                    if let Some(t) = o.get("title").and_then(Json::as_str) {
                        n.title = t.to_string();
                    }
                }
                "move" => {
                    let id = u("id").ok_or(format!("op {i}: move needs id"))?;
                    let n = self.pipe.node_mut(id).ok_or(format!("op {i}: no block {id}"))?;
                    n.x = o.get("x").and_then(Json::as_f64).unwrap_or(n.x as f64) as f32;
                    n.y = o.get("y").and_then(Json::as_f64).unwrap_or(n.y as f64) as f32;
                }
                "group" => {
                    self.sel = o.get("ids").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_i64().map(|x| x as u32)).collect()).unwrap_or_default();
                    self.group_selection();
                    if let (Some(g), t) = (self.pipe.groups.last_mut(), s("title")) {
                        if !t.is_empty() {
                            g.title = t;
                        }
                    }
                }
                "layout" => self.pipe.auto_layout(),
                "clear" => self.pipe = Pipeline::new(&self.pipe.name),
                "name" => self.pipe.name = s("name"),
                other => return Err(format!("op {i}: unknown op {other} (add, connect, disconnect, remove, set, move, group, layout, clear, name)")),
            }
        }
        self.changed();
        if self.pipe.nodes.len() <= 40 {
            self.need_fit = true;
        }
        Ok(obj! { "added" => Json::Array(made), "blocks" => self.pipe.nodes.len(), "wires" => self.pipe.edges.len() })
    }
}

fn file_stem(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
    let s = s.trim_matches('_').to_string();
    if s.is_empty() {
        "pipeline".into()
    } else {
        s.chars().take(60).collect()
    }
}

fn snap(v: f32, on: bool) -> f32 {
    if on {
        (v / GRID).round() * GRID
    } else {
        v
    }
}

fn parse_value(s: &str, ty: PortTy) -> Json {
    let t = s.trim();
    match ty {
        PortTy::Number => t.parse::<i64>().map(Json::from).or_else(|_| t.parse::<f64>().map(Json::from)).unwrap_or_else(|_| Json::from(s)),
        PortTy::Bool => Json::Bool(t == "true" || t == "1"),
        PortTy::Any => {
            if t.is_empty() {
                Json::Null
            } else {
                Json::parse(t).unwrap_or_else(|_| Json::from(s))
            }
        }
        PortTy::List => {
            if t.starts_with('[') {
                Json::parse(t).unwrap_or_else(|_| Json::from(s))
            } else {
                Json::Array(s.lines().map(str::trim).filter(|l| !l.is_empty()).map(Json::from).collect())
            }
        }
        _ => Json::from(s),
    }
}

fn short_value(v: Option<&Json>) -> String {
    let s = match v {
        None | Some(Json::Null) => return String::new(),
        Some(Json::Str(s)) => {
            // Paths: the last part.
            if s.contains('/') {
                s.trim_end_matches('/').rsplit('/').next().unwrap_or(s).to_string()
            } else {
                s.clone()
            }
        }
        Some(j) => j.to_compact(),
    };
    if s.chars().count() > 18 {
        format!("{}…", s.chars().take(17).collect::<String>())
    } else {
        s
    }
}

/// What a block's run state looks like on the canvas, as a hash (and whether it is skipped).
fn block_sig(b: &exec::BlockState) -> (u64, bool) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!("{:?}", b.status).hash(&mut h);
    b.outputs.len().hash(&mut h);
    b.hash.hash(&mut h);
    b.png.as_ref().map(|p| p.len()).hash(&mut h);
    (h.finish(), matches!(b.status, Status::Skipped(_)))
}

fn group_colour(g: &str) -> usize {
    pipeline::GROUPS.iter().position(|x| *x == g).unwrap_or(0) % 8
}

/// The small moving drawing that stands for a group of blocks.
fn group_sign(g: &str) -> Sign {
    match g {
        "Data" => Sign::Table,
        "Model" => Sign::Tree,
        "Inspect" => Sign::Orbit,
        "Run" => Sign::Letters,
        "Evaluate" => Sign::Reads,
        "Convert" => Sign::Tube,
        "Train" => Sign::Curve,
        "Fine-tune" => Sign::Chain,
        "Edit" => Sign::Dots,
        "Export" => Sign::Helix,
        _ => Sign::States,
    }
}

fn status_colour(t: &modeldive_ui::Theme, s: &Status) -> Color {
    rgb(match s {
        Status::Idle => t.border,
        Status::Queued => t.muted,
        Status::Running { .. } => t.series,
        Status::Done => t.good,
        Status::Cached => t.good.mix(t.muted, 0.5),
        Status::Failed(_) => t.critical,
        Status::Skipped(_) | Status::Cancelled => t.muted.with_alpha(0.5),
    })
}

fn status_label(s: &Status) -> String {
    match s {
        Status::Idle => tr("Not run yet"),
        Status::Queued => tr("Queued"),
        Status::Running { progress, message } => format!("{} {:.0}% {}", tr("Running"), progress * 100.0, message),
        Status::Done => tr("Done"),
        Status::Cached => tr("Done (from the cache: inputs unchanged)"),
        Status::Failed(_) => tr("Failed"),
        Status::Skipped(_) => tr("Skipped"),
        Status::Cancelled => tr("Cancelled"),
    }
}

fn bezier(p0: (f32, f32), p1: (f32, f32), u: f32) -> (f32, f32) {
    let dx = ((p1.0 - p0.0).abs() * 0.5).max(40.0);
    let c0 = (p0.0 + dx, p0.1);
    let c1 = (p1.0 - dx, p1.1);
    let v = 1.0 - u;
    (v * v * v * p0.0 + 3.0 * v * v * u * c0.0 + 3.0 * v * u * u * c1.0 + u * u * u * p1.0, v * v * v * p0.1 + 3.0 * v * v * u * c0.1 + 3.0 * v * u * u * c1.1 + u * u * u * p1.1)
}

fn wire(ui: &mut Ui, p0: (f32, f32), p1: (f32, f32), w: f32, c: Color) {
    let n = (((p1.0 - p0.0).abs() + (p1.1 - p0.1).abs()) / 14.0).clamp(8.0, 40.0) as usize;
    let pts: Vec<(f32, f32)> = (0..=n).map(|i| bezier(p0, p1, i as f32 / n as f32)).collect();
    ui.canvas.polyline(&pts, w, c);
}

/// A stand-in caller for frame-time tests: a few milliseconds per block, a number as the result.
struct Sim;

impl Caller for Sim {
    fn call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<crate::catalog::Value, crate::catalog::CallError> {
        for k in 0..4 {
            progress(k as f32 / 4.0, "working");
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
        Ok(crate::catalog::Value::json(obj! { "done" => true, "message" => format!("{name} done"), "data" => obj! { "score" => (args.to_compact().len() % 97) as f64 / 97.0 } }))
    }
    fn current_model(&mut self) -> Option<String> {
        Some(String::new())
    }
}

/// Holds a run before its n-th call (`MODELDIVE_CANVAS_PAUSE_AT`), for a picture of a run in
/// the middle: the block about to run shows as running.
struct Pausing<'a> {
    inner: &'a mut exec::HandleCaller,
    at: Option<usize>,
    calls: usize,
    paused: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

impl Caller for Pausing<'_> {
    fn fork(&self) -> Option<Box<dyn Caller + Send>> {
        // A held run stays one call at a time (the hold counts calls).
        if self.at.is_some() {
            return None;
        }
        self.inner.fork()
    }
    fn call(&mut self, name: &str, args: Json, progress: &mut dyn FnMut(f32, &str)) -> Result<crate::catalog::Value, crate::catalog::CallError> {
        self.calls += 1;
        if self.at.is_some_and(|n| self.calls > n) {
            self.back_to_canvas();
            progress(0.42, "…");
            self.paused.store(true, Ordering::SeqCst);
            while !self.cancel.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            return Err(crate::catalog::CallError::new("cancelled", "held for a picture"));
        }
        let r = self.inner.call(name, args, progress);
        // A view action shows its view while it works; the canvas comes back after it.
        if name.starts_with("view.") && !name.starts_with("view.canvas.") {
            self.back_to_canvas();
        }
        r
    }
    fn current_model(&mut self) -> Option<String> {
        self.inner.current_model()
    }
}

impl Pausing<'_> {
    fn back_to_canvas(&mut self) {
        let _ = self.inner.handle.call("views.open", obj! { "view" => "Canvas" }, "pipeline");
    }
}

/// A large graph of real capability blocks for frame-time tests (`MODELDIVE_CANVAS_RANDOM=n`).
pub fn random_graph(n: usize, caps: &[Capability]) -> Pipeline {
    let mut p = Pipeline::new("Stress");
    let names: Vec<&str> = caps.iter().filter(|c| c.name.starts_with("view.")).map(|c| c.name.as_str()).take(60).collect();
    let cols = (n as f32).sqrt().ceil() as usize;
    for i in 0..n {
        let name = names[i % names.len().max(1)];
        let id = p.add_cap(name, (i % cols) as f32 * 260.0, (i / cols) as f32 * 180.0, Json::object());
        if i > 0 {
            p.connect(id - 1, "result", id, "after");
        }
    }
    p
}

impl View for Canvas {
    fn name(&self) -> &'static str {
        mark("Canvas")
    }
    fn group(&self) -> &'static str {
        mark("Build")
    }
    fn hint(&self) -> &'static str {
        mark("Drag-and-drop pipelines: every feature of the app is a block; wire them and run the graph.")
    }
    fn section(&self) -> Section {
        Section::Build
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn works_without_model(&self) -> bool {
        true
    }
    fn busy(&self) -> bool {
        // A stand-in run and a run held for a picture do not keep a snapshot waiting.
        self.running() && self.sim.is_none() && !self.paused.load(Ordering::SeqCst)
    }
    fn undo_depth(&self) -> usize {
        self.undo.len()
    }
    fn redo_depth(&self) -> usize {
        self.redo.len()
    }
    fn undo_label(&self) -> Option<String> {
        (!self.undo.is_empty()).then(|| tr("Node Pipeline edit"))
    }
    fn redo_label(&self) -> Option<String> {
        (!self.redo.is_empty()).then(|| tr("Node Pipeline edit"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.undo_step().then(|| tr("Node Pipeline edit"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.redo_step().then(|| tr("Node Pipeline edit"))
    }
    fn snapshot_hold(&self) -> bool {
        // MODELDIVE_CANVAS_HOLD=n: a snapshot may be taken once n blocks have finished.
        let Some(n) = std::env::var("MODELDIVE_CANVAS_HOLD").ok().and_then(|v| v.parse::<usize>().ok()) else { return false };
        self.state.lock().is_ok_and(|s| s.blocks.values().filter(|b| !matches!(b.status, Status::Idle | Status::Queued | Status::Running { .. })).count() >= n)
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let started = modeldive_ui::cputime::thread_cpu_ms().unwrap_or(0.0);
        self.caps_ready(ctx);
        self.record_flow(ctx);
        if let Some(p) = ctx.to_canvas.take() {
            self.set_pipeline(p);
        }
        self.apply_env(ctx);
        if let Some(w) = self.worker.as_ref() {
            if w.is_finished() {
                if let Some(w) = self.worker.take() {
                    self.report = w.join().ok();
                    self.changed();
                }
            } else {
                ui.state.animating = true;
            }
        }
        let t = ui.theme.clone();
        let r = super::header(ui, r, &tr("Canvas"), &tr("Pipelines of blocks: every capability of the app, wired by type and run as a graph, with a status and a preview on each block."));
        let (bar, body) = r.take_top(30.0);
        self.toolbar(ui, ctx, bar);
        let body = body.pad(0.0, 10.0, 0.0, 0.0);
        let rtl = ui.state.rtl;
        // Palette on the leading side, inspector on the trailing side (only in Advanced; mirrored for RTL).
        let (pal, rest) = if rtl { body.take_right(PALETTE_W) } else { body.take_left(PALETTE_W) };
        let (insp, graph) = if self.advanced {
            let (i, g) = if rtl { rest.take_left(INSPECTOR_W) } else { rest.take_right(INSPECTOR_W) };
            (Some(i), g.pad(10.0, 0.0, 10.0, 0.0))
        } else {
            (None, if rtl { rest.pad(0.0, 0.0, 10.0, 0.0) } else { rest.pad(10.0, 0.0, 0.0, 0.0) })
        };
        self.area = graph;
        self.previewed = self.state.lock().map(|s| s.blocks.iter().filter(|(_, b)| !matches!(b.status, Status::Idle | Status::Queued)).map(|(k, _)| *k).collect()).unwrap_or_default();
        if std::mem::take(&mut self.need_fit) {
            self.fit();
            if let Some(z) = std::env::var("MODELDIVE_CANVAS_ZOOM").ok().and_then(|z| z.parse().ok()) {
                self.zoom = z;
            }
        }
        // The graph itself is always left to right.
        ui.state.rtl = false;
        self.pointer(ui, ctx, graph);
        self.draw_graph(ui, graph);
        ui.state.rtl = rtl;
        // An empty canvas shows the ready pipelines themselves.
        if self.pipe.nodes.is_empty() && graph.w >= 150.0 && graph.h >= 120.0 {
            self.ready_pipelines(ui, graph);
        }
        ui.canvas.stroke_round_rect(graph, 6.0, 1.0, t.border);
        self.handle_keys(ui, ctx);
        self.palette(ui, pal);
        if let Some(insp) = insp {
            self.inspector(ui, ctx, insp);
        }
        let ms = (modeldive_ui::cputime::thread_cpu_ms().unwrap_or(0.0) - started) as f32;
        self.frame_ms.push(ms);
        if self.frame_ms.len() > 240 {
            self.frame_ms.remove(0);
        }
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        match Pipeline::load(std::path::Path::new(path)) {
            Ok(p) => {
                self.set_pipeline(p);
                self.file = Some(path.into());
                self.notice = None;
            }
            Err(e) => self.notice = Some(e),
        }
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let s = self.state.lock();
        let mut out = format!("Canvas: pipeline \"{}\" with {} blocks and {} wires.", self.pipe.name, self.pipe.nodes.len(), self.pipe.edges.len());
        for n in &self.pipe.nodes {
            let st = s.as_ref().map(|s| s.status(n.id)).unwrap_or(Status::Idle);
            out.push_str(&format!("\n#{} {} ({}) — {}", n.id, n.display_title(&self.caps), n.kind.slug(), st.slug()));
            if let Status::Failed(e) = st {
                out.push_str(&format!(": {e}"));
            }
        }
        out
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        self.read()
    }
    fn actions(&self) -> Vec<ActionSpec> {
        use crate::catalog::spec::t;
        let res = t("object", "pipeline (the .mdpipe JSON), file, selected, running, blocks [{id, title, block, status, error, outputs}], issues, last_run.");
        vec![
            ActionSpec::new("build", mark("Build the pipeline"), "Change the canvas's graph with a list of operations, in order: {op: add, block (a capability name such as view.convert.quantize, or control.parameter / control.constant / control.for_each / control.if / control.compare / control.note), params {…}, title, x, y} (the result lists the new ids); {op: connect, from, out (default result), to, in (default after: run after), pick (a field path such as data.ppl)}; {op: disconnect, to, in}; {op: remove, ids}; {op: set, id, params, title}; {op: move, id, x, y}; {op: group, ids, title}; {op: layout}; {op: clear}; {op: name, name}. Wires are checked: types must fit and no loops.")
                .any("ops", "The operations.").req().returns("data", res.clone()),
            ActionSpec::new("template", mark("Start from a template"), "Replace the canvas with a built-in template.").choice("id", "The template.", &["quantise_fidelity_bench", "finetune_lora_export", "direction_edit_compare", "dataset_classifier"]).req().returns("data", res.clone()),
            ActionSpec::new("load", mark("Open a pipeline"), "Open a .mdpipe file on the canvas.").path("path", "The file.").req().returns("data", res.clone()),
            ActionSpec::new("save", mark("Save the pipeline"), "Save the canvas's pipeline as a .mdpipe file (default: the pipelines folder in the settings folder, under its name).").path("path", "Where (optional).").bool("overwrite", "Replace an existing file.").returns("data", res.clone()),
            ActionSpec::new("set", mark("Set a parameter"), "Give a Parameter block (by name) a value for the next runs.").str("name", "The Parameter block's name.").req().any("value", "Its value.").req().returns("data", res.clone()),
            ActionSpec::new("run", mark("Run the pipeline"), "Run the canvas's graph: all blocks, one (only, inputs from the last run) or a block and everything it depends on (upto). Waits until the run ends; each block's status, error and outputs are in the result.")
                .choice("target", "all (default), only or upto.", &["all", "only", "upto"]).int("node", "The block for only / upto.").range(0.0, 1.0e9).long().returns("data", res.clone()),
            ActionSpec::new("cancel", mark("Cancel the run"), "Stop the running pipeline (the block running stops at its next check).").returns("data", res.clone()),
            ActionSpec::new("select", mark("Select blocks"), "Select blocks by id (the inspector shows the first).").list("ids", "Block ids.").returns("data", res.clone()),
            ActionSpec::new("align", mark("Align the selection"), "Align or distribute the selected blocks.").choice("how", "How.", &["left", "right", "top", "bottom", "distribute_h", "distribute_v"]).req().returns("data", res.clone()),
            ActionSpec::new("undo", mark("Undo"), "Undo the last change to the graph.").returns("data", res.clone()),
            ActionSpec::new("redo", mark("Redo"), "Redo the change undone last.").returns("data", res.clone()),
            ActionSpec::new("export_script", mark("Export as a script"), "Write the pipeline as a shell script of modeldive call lines (the last run's calls exactly, or a dry run).").path("path", "Where (default: the pipelines folder).").returns("data", res.clone()),
            ActionSpec::new("open_view", mark("Open a block's view"), "Go to the view that shows a block's result.").int("node", "The block id.").req().range(0.0, 1.0e9).returns("data", res.clone()),
            ActionSpec::new("read", mark("Read the canvas"), "The canvas's pipeline, statuses, issues and last run.").read_only().returns("data", res),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        self.caps_ready(ctx);
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let r: Result<String, String> = match action {
            "build" => self.build_ops(args.get("ops").unwrap_or(&Json::Null)).map(|j| j.to_compact()),
            "template" => templates::build(&s("id")).map(templates::localised).map(|p| {
                self.set_pipeline(p);
                "template on the canvas".to_string()
            }).ok_or_else(|| "no such template".into()),
            "load" => Pipeline::load(std::path::Path::new(&s("path"))).map(|p| {
                self.set_pipeline(p);
                self.file = Some(s("path").into());
                "opened".to_string()
            }),
            "save" => {
                let path = if s("path").is_empty() { self.file.clone().unwrap_or_else(|| pipeline::folder().join(format!("{}.mdpipe", file_stem(&self.pipe.name)))) } else { s("path").into() };
                let over = args.get("overwrite").and_then(Json::as_bool).unwrap_or(false) || self.file.as_ref() == Some(&path);
                if path.exists() && !over {
                    Err(format!("{} exists (pass overwrite)", path.display()))
                } else {
                    self.pipe.save(&path).map(|_| {
                        self.file = Some(path.clone());
                        trf("Saved to {}", &[&path.display()])
                    })
                }
            }
            "set" => {
                let name = s("name");
                let v = args.get("value").cloned().unwrap_or(Json::Null);
                let mut found = false;
                for n in self.pipe.nodes.iter_mut().filter(|n| n.kind == BlockKind::Param && n.param_str("name") == name) {
                    n.params.insert("value", v.clone());
                    found = true;
                }
                self.changed();
                if found { Ok(format!("{name} set")) } else { Err(format!("no Parameter block named {name}")) }
            }
            "run" => {
                let node = args.get("node").and_then(Json::as_i64).map(|v| v as u32);
                let target = match (s("target").as_str(), node) {
                    ("only", Some(n)) => Target::Only(n),
                    ("upto", Some(n)) => Target::UpTo(n),
                    ("only" | "upto", None) => return Some("error: give node".into()),
                    _ => Target::All,
                };
                self.start_run(ctx, target)
            }
            "cancel" => {
                self.cancel.store(true, Ordering::SeqCst);
                Ok("cancelling".to_string())
            }
            "select" => {
                self.sel = args.get("ids").and_then(Json::as_array).map(|a| a.iter().filter_map(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).map(|x| x as u32)).collect()).unwrap_or_default();
                self.changed();
                Ok(format!("{} selected", self.sel.len()))
            }
            "align" => self.align(&s("how")),
            "undo" => Ok(if self.undo_step() { "undone".to_string() } else { "nothing to undo".to_string() }),
            "redo" => Ok(if self.redo_step() { "redone".to_string() } else { "nothing to redo".to_string() }),
            "export_script" => Ok(self.export_script(Some(&s("path")).filter(|p| !p.is_empty()).map(|x| x.as_str()))),
            "open_view" => {
                let id = args.get("node").and_then(Json::as_i64).unwrap_or(-1) as u32;
                let view = self.pipe.node(id).and_then(|n| match &n.kind {
                    BlockKind::Cap(c) => self.caps.iter().find(|x| &x.name == c).and_then(|x| x.view.map(|v| v.0)),
                    _ => None,
                });
                match view {
                    Some(v) => {
                        ctx.open_in(v, crate::workspace::Target::new());
                        Ok(format!("opened {v}"))
                    }
                    None => Err("that block has no view".into()),
                }
            }
            "read" => Ok("the canvas".to_string()),
            _ => return None,
        };
        Some(match r {
            Ok(m) => m,
            Err(e) => format!("error: {e}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_ops_validate_wires() {
        let mut c = Canvas { caps: crate::catalog::standard(), ..Default::default() };
        let r = c.build_ops(&Json::parse(r#"[{"op":"add","block":"control.parameter","params":{"name":"model","type":"model","value":"/m"}},{"op":"add","block":"view.convert.fidelity"}]"#).unwrap()).unwrap();
        assert_eq!(r.get("added").and_then(Json::as_array).map(|a| a.len()), Some(2));
        assert!(c.build_ops(&Json::parse(r#"{"op":"connect","from":1,"out":"value","to":2,"in":"base"}"#).unwrap()).is_ok());
        let e = c.build_ops(&Json::parse(r#"{"op":"connect","from":2,"out":"result","to":1,"in":"after"}"#).unwrap());
        assert!(e.is_err());
        // Undo restores the graph before the failed op list and the connect.
        assert!(c.undo_step());
        assert!(c.undo_step());
        assert!(c.pipe.edges.is_empty());
        // Copy / paste duplicates blocks with their inner wires.
        c.redo_step();
        c.sel = vec![1, 2];
        let clip = c.copy();
        assert!(c.paste(&clip));
        assert_eq!(c.pipe.nodes.len(), 4);
        assert_eq!(c.pipe.edges.len(), 2);
        assert!(c.align("left").is_ok());
        let xs: Vec<f32> = c.sel.iter().map(|id| c.pipe.node(*id).unwrap().x).collect();
        assert!(xs.windows(2).all(|w| w[0] == w[1]));
    }
}
