//! What the Graph view, the Live graph style, the Tutorial and the Benchmark share for graph
//! neural networks: one measured run (`GraphRun`: every layer's node embeddings, their 2-D
//! projections, predictions, GAT attention), a force-directed layout running on its own thread
//! (`LayoutWorker`), and a bounded, cached graph drawing (`GraphCanvas`).

use std::sync::{Arc, Mutex};

use modeldive_engine::gnn::{softmax_rows, Gnn, Graph, Task, Trace};
use modeldive_engine::gnn_layout::Layout;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Cursor, Font, Ui};

use crate::glossary::{c, BLUE, GOLD, INK, MUTED, ORANGE, PINK, PURPLE, TEAL};
use crate::lang::{tr, trf};

/// Categorical colours for classes (Cora's 7 topics, MUTAG's atoms…).
pub const CLASS: [u32; 10] = [BLUE, ORANGE, TEAL, PINK, GOLD, PURPLE, 0x8bd15a, 0xd9a066, 0x6ad0e8, 0xc8c8c8];

pub fn class_colour(k: i64) -> Color {
    if k < 0 {
        c(MUTED)
    } else {
        c(CLASS[k as usize % CLASS.len()])
    }
}

/// A colour for a point on the unit disc (embedding colouring): angle → hue, radius → saturation.
pub fn disc_colour(p: [f32; 2]) -> Color {
    let ang = p[1].atan2(p[0]);
    let rad = (p[0] * p[0] + p[1] * p[1]).sqrt().min(1.0);
    let h = (ang / std::f32::consts::TAU + 1.0) % 1.0;
    let (r, g, b) = hsv(h, 0.25 + 0.65 * rad, 0.95);
    Color { r, g, b, a: 1.0 }
}

fn hsv(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    match i as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// The first two principal components of `rows × width` values (power iteration with deflation on
/// the centred rows, no covariance matrix, so 1,433-wide inputs are cheap), scaled into [-1, 1].
pub fn pca2(v: &[f32], rows: usize, width: usize) -> Vec<[f32; 2]> {
    if rows == 0 || width == 0 {
        return vec![[0.0; 2]; rows];
    }
    let mut mean = vec![0f64; width];
    for r in 0..rows {
        for (m, x) in mean.iter_mut().zip(&v[r * width..(r + 1) * width]) {
            *m += *x as f64;
        }
    }
    mean.iter_mut().for_each(|m| *m /= rows as f64);
    let row = |r: usize| &v[r * width..(r + 1) * width];
    let mut comps: Vec<Vec<f64>> = Vec::new();
    let mut scores = vec![[0f32; 2]; rows];
    for k in 0..2.min(width) {
        let mut u: Vec<f64> = (0..width).map(|j| ((j * 7919 + k * 104729) % 1000) as f64 / 1000.0 - 0.5).collect();
        for _ in 0..40 {
            // w = Xcᵀ (Xc u), minus earlier components.
            let mut w = vec![0f64; width];
            let mu: f64 = mean.iter().zip(&u).map(|(a, b)| a * b).sum();
            for r in 0..rows {
                let s: f64 = row(r).iter().zip(&u).map(|(a, b)| *a as f64 * b).sum::<f64>() - mu;
                if s != 0.0 {
                    for (wj, (x, m)) in w.iter_mut().zip(row(r).iter().zip(&mean)) {
                        *wj += s * (*x as f64 - m);
                    }
                }
            }
            for c in &comps {
                let d: f64 = w.iter().zip(c).map(|(a, b)| a * b).sum();
                w.iter_mut().zip(c).for_each(|(a, b)| *a -= d * b);
            }
            let n = w.iter().map(|a| a * a).sum::<f64>().sqrt();
            if n < 1e-12 {
                break;
            }
            u = w.into_iter().map(|a| a / n).collect();
        }
        let mu: f64 = mean.iter().zip(&u).map(|(a, b)| a * b).sum();
        for (r, s) in scores.iter_mut().enumerate() {
            s[k] = (row(r).iter().zip(&u).map(|(a, b)| *a as f64 * b).sum::<f64>() - mu) as f32;
        }
        comps.push(u);
    }
    // Robust scale: the 98th percentile radius maps to 1.
    let mut rads: Vec<f32> = scores.iter().map(|s| (s[0] * s[0] + s[1] * s[1]).sqrt()).collect();
    rads.sort_by(|a, b| a.total_cmp(b));
    let top = rads.get(((rads.len() - 1) as f32 * 0.98) as usize).copied().unwrap_or(1.0).max(1e-9);
    scores.iter().map(|s| [(s[0] / top).clamp(-1.2, 1.2), (s[1] / top).clamp(-1.2, 1.2)]).collect()
}

/// One node-level layer the views can show: a trace layer index, its title, projections.
#[derive(Clone)]
pub struct NodeLayer {
    pub title: String,
    /// Index into `trace.layers`, or `usize::MAX` for the input features.
    pub at: usize,
    pub width: usize,
    pub pc: Vec<[f32; 2]>,
    /// Mean cosine similarity between node rows (over-smoothing).
    pub similarity: f32,
}

/// A measured run of a GNN on a graph (all nodes / all graphs of a batch).
pub struct GraphRun {
    pub data: Arc<Graph>,
    pub model: Arc<Gnn>,
    pub dataset: String,
    pub trace: Trace,
    /// Output rows (nodes, or graphs) × classes as probabilities.
    pub probs: Vec<f32>,
    pub classes: usize,
    pub pred: Vec<usize>,
    pub conf: Vec<f32>,
    pub layers: Vec<NodeLayer>,
    pub seconds: f64,
    /// Right / total on the test split (node tasks) or on all labelled graphs.
    pub accuracy: Option<(usize, usize)>,
    pub class_names: Vec<String>,
}

impl GraphRun {
    pub fn task(&self) -> Task {
        self.model.task
    }
    /// The values of node layer `k` for node `i`.
    pub fn node_row(&self, k: usize, i: usize) -> &[f32] {
        let l = &self.layers[k];
        if l.at == usize::MAX {
            return self.data.row(i);
        }
        let t = &self.trace.layers[l.at];
        &t.values[i * t.width..(i + 1) * t.width]
    }
    pub fn class_name(&self, k: usize) -> String {
        self.class_names.get(k).cloned().unwrap_or_else(|| k.to_string())
    }
    /// Mean attention (over heads) of the first GAT layer for each edge of the layer's list.
    pub fn attention_mean(&self) -> Option<(&modeldive_engine::gnn::Attention, Vec<f32>)> {
        let a = self.trace.attention.first()?;
        let h = a.heads.max(1);
        Some((a, a.alpha.chunks(h).map(|c| c.iter().sum::<f32>() / h as f32).collect()))
    }
}

/// Run the model on a dataset spec: a bundled id or an edge-list path (features beside it as
/// `<stem>.features.csv` when present).
pub fn load_data(spec: &str) -> Result<Graph, String> {
    if modeldive_engine::gnn_data::BUNDLED.iter().any(|(id, _, _)| id.eq_ignore_ascii_case(spec)) {
        return modeldive_engine::gnn_data::bundled(spec).map_err(|e| e.to_string());
    }
    let p = std::path::Path::new(spec);
    let feats = p.with_file_name(format!("{}.features.csv", p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()));
    modeldive_engine::gnn_data::from_edge_list(p, feats.is_file().then_some(feats.as_path()), false).map_err(|e| e.to_string())
}

/// A graph for a model of any width, when none of the real datasets fits it.
pub const EXAMPLE: &str = "example";

/// The karate club's friendships with as many plain numbers per member as `model` reads. Its
/// labels are left out: they are not what this model was trained to say.
fn example_graph(model: &Gnn) -> Result<Graph, String> {
    let mut g = modeldive_engine::gnn_data::bundled("karate").map_err(|e| e.to_string())?;
    let f = model.in_features.max(1);
    g.f = f;
    g.x = vec![0.0; g.n * f];
    for i in 0..g.n {
        g.x[i * f + i % f] = 1.0;
    }
    g.edge_f = model.edge_features;
    g.edge_attr = vec![0.0; g.src.len() * g.edge_f];
    if g.edge_f > 0 {
        for e in g.edge_attr.chunks_mut(g.edge_f) {
            e[0] = 1.0;
        }
    }
    g.y = vec![-1; g.n];
    g.classes.clear();
    g.train.clear();
    g.val.clear();
    g.test.clear();
    g.title = tr("Example graph");
    Ok(g)
}

pub fn measure(model: &Arc<Gnn>, spec: &str) -> Result<GraphRun, String> {
    let mut g = if spec == EXAMPLE { example_graph(model)? } else { load_data(spec)? };
    if g.f != model.in_features && model.in_features > 0 {
        return Err(trf("This graph has {} node features; the model expects {}.", &[&g.f, &model.in_features]));
    }
    if g.classes.is_empty() && model.classes > 0 && model.task != Task::Link {
        g.classes = (0..model.classes).map(|k| k.to_string()).collect();
    }
    let started = std::time::Instant::now();
    let (pred, conf, trace) = model.predict(&g).map_err(|e| e.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let out = trace.output().ok_or_else(|| tr("The model produced nothing."))?;
    let classes = out.width;
    let probs = softmax_rows(&out.values, classes);
    let mut layers = Vec::new();
    let input_pc = pca2(&g.x, g.n, g.f);
    let (sim, _) = modeldive_engine::gnn::smoothness(&g.x, g.f, g.n);
    layers.push(NodeLayer { title: tr("input features"), at: usize::MAX, width: g.f, pc: input_pc, similarity: sim });
    let mut conv_no = 0;
    for (i, l) in trace.layers.iter().enumerate() {
        if l.rows != g.n || l.rows == 0 {
            continue;
        }
        let is_conv = model.steps.get(i).is_some_and(|s| s.is_conv()) || (model.onnx.is_some() && l.kind == "ONNX");
        let last = i + 1 == trace.layers.len();
        if !is_conv && !last {
            continue;
        }
        conv_no += 1;
        let title = if last && model.task == Task::Node { trf("output ({})", &[&l.kind]) } else { trf("layer {} · {}", &[&conv_no, &l.kind]) };
        let (sim, _) = modeldive_engine::gnn::smoothness(&l.values, l.width, l.rows);
        layers.push(NodeLayer { title, at: i, width: l.width, pc: pca2(&l.values, l.rows, l.width), similarity: sim });
    }
    let accuracy = match model.task {
        Task::Graph => Some(modeldive_engine::gnn_data::accuracy(&pred, &g.graph_y, &[])),
        Task::Node => Some(modeldive_engine::gnn_data::accuracy(&pred, &g.y, &g.test)),
        Task::Link => None,
    }
    .filter(|(_, t)| *t > 0);
    let class_names = g.classes.clone();
    Ok(GraphRun { data: Arc::new(g), model: model.clone(), dataset: spec.to_string(), trace, probs, classes, pred, conf, layers, seconds, accuracy, class_names })
}

// ---------------------------------------------------------------------------------------------
// The layout thread

#[derive(Default)]
struct Shared {
    pos: Vec<[f32; 2]>,
    generation: u64,
    pin: Option<(usize, [f32; 2])>,
    release: bool,
    stop: bool,
    settled: bool,
    iteration: usize,
}

/// A force-directed layout advancing on its own thread; the window reads the latest positions.
pub struct LayoutWorker {
    shared: Arc<Mutex<Shared>>,
    /// What it lays out (dataset + graph index), to know when to restart.
    pub key: String,
    pub nodes: usize,
    pub edges: Vec<(u32, u32)>,
}

/// Iterations after which the layout is called settled whatever it still moves.
pub const MAX_ITER: usize = 700;

impl LayoutWorker {
    pub fn start(g: &Graph, seed: u64, key: String) -> LayoutWorker {
        let mut layout = Layout::new(g.n, &g.src, &g.dst, &g.batch, seed);
        let edges = layout.edges.clone();
        let shared = Arc::new(Mutex::new(Shared { pos: layout.pos.clone(), ..Default::default() }));
        let sh = shared.clone();
        let nodes = g.n;
        // A large graph is first settled roughly in one go (no copies), then refined in view.
        let _ = std::thread::Builder::new().spawn(move || {
            loop {
                let (pin, release, stop) = {
                    let mut s = sh.lock().unwrap_or_else(|e| e.into_inner());
                    (s.pin, std::mem::take(&mut s.release), s.stop)
                };
                if stop {
                    break;
                }
                if let Some((i, p)) = pin {
                    layout.pin(Some(i), Some(p));
                } else if release {
                    layout.pin(None, None);
                    // Let the neighbourhood relax around where the node was left.
                    layout.iteration = layout.iteration.min(MAX_ITER.saturating_sub(80));
                }
                let settled = layout.iteration >= MAX_ITER && pin.is_none();
                if settled {
                    sh.lock().unwrap_or_else(|e| e.into_inner()).settled = true;
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    continue;
                }
                let mv = layout.step();
                let done = mv < 1e-3 && pin.is_none();
                {
                    let mut s = sh.lock().unwrap_or_else(|e| e.into_inner());
                    if layout.iteration.is_multiple_of(2) || done || layout.iteration >= MAX_ITER {
                        s.pos.clone_from(&layout.pos);
                        s.generation += 1;
                    }
                    s.iteration = layout.iteration;
                    s.settled = false;
                }
                if done {
                    layout.iteration = layout.iteration.max(MAX_ITER);
                }
                if nodes < 200 {
                    std::thread::sleep(std::time::Duration::from_millis(4));
                }
            }
        });
        LayoutWorker { shared, key, nodes, edges }
    }
    /// The latest positions and their generation.
    pub fn positions(&self, out: &mut Vec<[f32; 2]>, have: u64) -> u64 {
        let s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        if s.generation != have || out.len() != s.pos.len() {
            out.clone_from(&s.pos);
        }
        s.generation
    }
    pub fn settled(&self) -> bool {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).settled
    }
    pub fn iteration(&self) -> usize {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).iteration
    }
    pub fn drag(&self, node: usize, at: [f32; 2]) {
        let mut s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        s.pin = Some((node, at));
        s.settled = false;
    }
    pub fn release(&self) {
        let mut s = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        s.pin = None;
        s.release = true;
    }
}

impl Drop for LayoutWorker {
    fn drop(&mut self) {
        if let Ok(mut s) = self.shared.lock() {
            s.stop = true;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Drawing

/// Pan and zoom over the fitted layout.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Cam {
    pub zoom: f32,
    pub pan: (f32, f32),
}

impl Default for Cam {
    fn default() -> Self {
        Cam { zoom: 1.0, pan: (0.0, 0.0) }
    }
}

/// World → screen for a rectangle: the layout's bounds fitted, then the camera.
#[derive(Clone, Copy)]
pub struct Xf {
    s: f32,
    ox: f32,
    oy: f32,
}

impl Xf {
    pub fn new(r: Rect, bounds: [f32; 4], cam: Cam) -> Xf {
        let (w, h) = ((bounds[2] - bounds[0]).max(1e-3), (bounds[3] - bounds[1]).max(1e-3));
        let s = ((r.w - 24.0) / w).min((r.h - 24.0) / h) * cam.zoom;
        let (cx, cy) = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0);
        Xf { s, ox: r.x + r.w / 2.0 - cx * s + cam.pan.0, oy: r.y + r.h / 2.0 - cy * s + cam.pan.1 }
    }
    pub fn to(&self, p: [f32; 2]) -> (f32, f32) {
        (p[0] * self.s + self.ox, p[1] * self.s + self.oy)
    }
    pub fn from(&self, x: f32, y: f32) -> [f32; 2] {
        [(x - self.ox) / self.s, (y - self.oy) / self.s]
    }
}

pub fn bounds(pos: &[[f32; 2]]) -> [f32; 4] {
    let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for p in pos {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    if pos.is_empty() {
        [0.0, 0.0, 1.0, 1.0]
    } else {
        b
    }
}

/// Most edges drawn per frame (the rest are thinned evenly); most node labels.
pub const MAX_EDGES: usize = 12_000;
/// Edges drawn per redraw while the layout settles or the user drags / pans.
pub const MAX_EDGES_MOVING: usize = 2_000;

/// What to draw for one frame of a graph.
pub struct Paint<'a> {
    pub pos: &'a [[f32; 2]],
    pub edges: &'a [(u32, u32)],
    pub node: &'a dyn Fn(usize) -> Color,
    /// Per-edge weight 0..1 (attention), or none for uniform edges.
    pub edge_w: Option<&'a [f32]>,
    /// Nodes drawn bright (a neighbourhood); others dimmed. Empty = all bright.
    pub focus: &'a [bool],
    pub selected: Option<usize>,
    pub radius: f32,
    pub labels: Option<&'a dyn Fn(usize) -> String>,
    /// Draw the nodes (Live draws its own over cached edges).
    pub nodes: bool,
}

/// The graph canvas: pan / zoom / drag / select, and a pixel cache so a still graph costs a copy.
#[derive(Default)]
pub struct GraphCanvas {
    pub cam: Cam,
    cache: Option<(u64, modeldive_ui::canvas::Grabbed)>,
    last_render: Option<std::time::Instant>,
    pub dragging: Option<usize>,
    panning: Option<(f32, f32)>,
    pub hovered: Option<usize>,
    /// Bounds frozen while the user drags a node (so the picture does not jump).
    frozen: Option<[f32; 4]>,
}

/// What happened on the canvas this frame.
#[derive(Default)]
pub struct Events {
    pub clicked: Option<usize>,
    pub drag: Option<(usize, [f32; 2])>,
    pub released: bool,
}

impl GraphCanvas {
    pub fn reset_cache(&mut self) {
        self.cache = None;
    }

    /// Draw and handle input. `key` identifies everything that changes the picture except the
    /// camera and rectangle (positions generation, colouring, selection).
    pub fn draw(&mut self, ui: &mut Ui, r: Rect, p: &Paint, key: u64, moving: bool) -> Events {
        let mut ev = Events::default();
        let b = self.frozen.unwrap_or_else(|| bounds(p.pos));
        let xf = Xf::new(r, b, self.cam);
        // Input: zoom about the pointer, drag a node, pan on empty space.
        let (mx, my) = ui.input.mouse;
        let inside = ui.hover(r);
        if inside && ui.input.scroll.1.abs() > 0.0 {
            let k = (1.0 + ui.input.scroll.1 * 0.01).clamp(0.5, 2.0);
            self.zoom_about(r, b, mx, my, k);
        }
        if inside && ui.input.zoom.abs() > 0.0 {
            self.zoom_about(r, b, mx, my, 1.0 + ui.input.zoom);
        }
        let xf = if inside { Xf::new(r, b, self.cam) } else { xf };
        let hit = |x: f32, y: f32| -> Option<usize> {
            let rr = (p.radius + 3.0).max(5.0);
            let mut best = None;
            let mut bd = rr * rr;
            for (i, q) in p.pos.iter().enumerate() {
                let (sx, sy) = xf.to(*q);
                let d = (sx - x) * (sx - x) + (sy - y) * (sy - y);
                if d < bd {
                    bd = d;
                    best = Some(i);
                }
            }
            best
        };
        self.hovered = if inside && self.panning.is_none() { hit(mx, my) } else { None };
        if ui.input.pressed && inside {
            if let Some(i) = self.hovered {
                self.dragging = Some(i);
                self.frozen = Some(b);
                ev.clicked = Some(i);
            } else {
                self.panning = Some((mx, my));
            }
        }
        if ui.input.down {
            if let Some(i) = self.dragging {
                ev.drag = Some((i, xf.from(mx, my)));
                ui.set_cursor(Cursor::Grab);
            } else if let Some((px, py)) = self.panning {
                self.cam.pan.0 += mx - px;
                self.cam.pan.1 += my - py;
                self.panning = Some((mx, my));
                ui.set_cursor(Cursor::Grab);
            }
        }
        if ui.input.released || !ui.input.down {
            if self.dragging.take().is_some() {
                ev.released = true;
            }
            self.frozen = None;
            self.panning = None;
        }
        if self.hovered.is_some() {
            ui.set_cursor(Cursor::Hand);
        }
        // The picture: from the cache when nothing changed; while the layout moves, at most every
        // 50 ms (the cached frame meanwhile), so drawing stays bounded on large graphs.
        let full_key = key ^ (self.cam.zoom.to_bits() as u64) << 1 ^ (self.cam.pan.0.to_bits() as u64) << 20 ^ (self.cam.pan.1.to_bits() as u64) << 40 ^ (r.w.to_bits() as u64) ^ (r.h.to_bits() as u64) << 7 ^ (r.x.to_bits() as u64) << 13 ^ (r.y.to_bits() as u64) << 3;
        let recent = self.last_render.is_some_and(|t| t.elapsed().as_millis() < 50);
        // MODELDIVE_GNN_NOCACHE=1 redraws every frame (to time the worst case: dragging, panning).
        let reuse = std::env::var_os("MODELDIVE_GNN_NOCACHE").is_none() && match &self.cache {
            Some((k, _)) if *k == full_key => true,
            Some(_) if moving && recent && self.dragging.is_none() && self.panning.is_none() => true,
            _ => false,
        };
        if reuse {
            if let Some((_, g)) = &self.cache {
                ui.canvas.put(g);
            }
        } else {
            ui.canvas.push_clip(r);
            ui.canvas.fill_rect(r, c(crate::glossary::BG));
            // While something moves, a thinner sample of the edges keeps each redraw bounded;
            // the full set is drawn once things are still (and then cached).
            let busy = moving || self.dragging.is_some() || self.panning.is_some() || std::env::var_os("MODELDIVE_GNN_NOCACHE").is_some();
            render(ui, r, p, &xf, if busy { MAX_EDGES_MOVING } else { MAX_EDGES });
            ui.canvas.pop_clip();
            self.cache = Some((full_key, ui.canvas.grab(r)));
            self.last_render = Some(std::time::Instant::now());
        }
        // Hover ring (not cached).
        if let Some(i) = self.hovered {
            let (x, y) = xf.to(p.pos[i]);
            ui.canvas.stroke_circle(x, y, p.radius + 3.0, 1.5, c(INK));
        }
        ev
    }

    fn zoom_about(&mut self, r: Rect, b: [f32; 4], mx: f32, my: f32, k: f32) {
        let before = Xf::new(r, b, self.cam).from(mx, my);
        self.cam.zoom = (self.cam.zoom * k).clamp(0.2, 40.0);
        let after = Xf::new(r, b, self.cam).to(before);
        self.cam.pan.0 += mx - after.0;
        self.cam.pan.1 += my - after.1;
    }

    /// Screen position of node `i` (for overlays drawn by the caller).
    pub fn screen(&self, r: Rect, pos: &[[f32; 2]], i: usize) -> (f32, f32) {
        Xf::new(r, self.frozen.unwrap_or_else(|| bounds(pos)), self.cam).to(pos[i])
    }
    pub fn xf(&self, r: Rect, pos: &[[f32; 2]]) -> Xf {
        Xf::new(r, self.frozen.unwrap_or_else(|| bounds(pos)), self.cam)
    }
}

fn render(ui: &mut Ui, r: Rect, p: &Paint, xf: &Xf, budget: usize) {
    let n = p.pos.len();
    let dim = !p.focus.is_empty();
    let lit = |i: usize| !dim || p.focus.get(i).copied().unwrap_or(false);
    let step = p.edges.len().div_ceil(budget.max(1)).max(1);
    let base = if n > 1000 { 0.10 } else { 0.28 };
    for (k, &(a, b)) in p.edges.iter().enumerate() {
        let w = p.edge_w.map(|w| w[k]);
        let both = lit(a as usize) && lit(b as usize);
        if step > 1 && k % step != 0 && !(dim && both) && w.is_none_or(|w| w < 0.75) {
            continue;
        }
        let (x0, y0) = xf.to(p.pos[a as usize]);
        let (x1, y1) = xf.to(p.pos[b as usize]);
        if !r.contains(x0, y0) && !r.contains(x1, y1) {
            continue;
        }
        let (alpha, width, col) = match w {
            Some(_) if dim && !both => (0.03, 0.6, c(INK)),
            Some(w) => (0.04 + 0.9 * w * w, 0.5 + 2.6 * w * w, c(PINK)),
            None => (if both { if dim { 0.55 } else { base } } else { 0.04 }, if dim && both { 1.2 } else { 0.8 }, c(INK)),
        };
        ui.canvas.line(x0, y0, x1, y1, width, col.with_alpha(alpha));
    }
    let rad = p.radius;
    for i in (0..n).filter(|_| p.nodes) {
        let (x, y) = xf.to(p.pos[i]);
        if !r.contains(x, y) {
            continue;
        }
        let col = (p.node)(i);
        let col = if lit(i) { col } else { col.with_alpha(0.18) };
        if rad <= 2.6 {
            ui.canvas.fill_rect(Rect::new(x - rad, y - rad, rad * 2.0, rad * 2.0), col);
        } else {
            ui.canvas.fill_circle(x, y, rad, col);
        }
    }
    if let Some(s) = p.selected.filter(|&s| s < n) {
        let (x, y) = xf.to(p.pos[s]);
        ui.canvas.stroke_circle(x, y, rad + 5.0, 2.0, c(GOLD));
    }
    if let Some(label) = p.labels {
        if n <= 80 && p.nodes {
            for i in 0..n {
                let (x, y) = xf.to(p.pos[i]);
                ui.label_center(Rect::new(x - 20.0, y - 6.0, 40.0, 12.0), &label(i), 8.5, Font::Bold, c(crate::glossary::BG));
            }
        }
    }
    let _ = (TEAL, MUTED);
}

/// A legend of class swatches along the bottom of a rectangle.
pub fn legend(ui: &mut Ui, r: Rect, names: &[String]) {
    let mut x = r.x;
    for (k, n) in names.iter().enumerate() {
        let w = ui.text_width(n, 9.5, Font::Mono) + 22.0;
        if x + w > r.right() {
            break;
        }
        ui.canvas.fill_circle(x + 5.0, r.y + 7.0, 4.0, class_colour(k as i64));
        ui.label(Rect::new(x + 12.0, r.y, w, 14.0), n, 9.5, Font::Mono, c(MUTED));
        x += w;
    }
}
