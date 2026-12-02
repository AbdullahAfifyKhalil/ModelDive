//! Tutorial scenes for graph neural networks, measured on the loaded model and its dataset:
//! message passing into one well-connected node, how its layer aggregates (mean, sum, max,
//! degree-weighted), the attention a GAT layer puts on each incoming edge (or the fixed weights
//! GCN uses instead), and over-smoothing — how fast node vectors become alike when messages are
//! passed again and again.

use std::sync::Arc;

use modeldive_engine::gnn::{smoothness, Aggr, Gnn, Step, Task};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{Font, Ui};

use super::graph_core::{class_colour, GraphRun};
use crate::glossary::{c, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, TEAL};
use crate::lang::{tr, trf};

pub struct GnnData {
    pub run: Arc<GraphRun>,
    /// The node the lessons follow (the best-connected one in graph 0) and its neighbours.
    pub hub: usize,
    pub neighbours: Vec<usize>,
    /// Weights the first layer gives each incoming edge of the hub (self loop first): attention,
    /// or GCN's 1/√(dᵢdⱼ), or 1/d for a mean.
    pub weights: Vec<(usize, f32)>,
    pub learned: bool,
    pub aggregator: String,
    /// Mean cosine similarity of node vectors after k = 0..=32 rounds of plain GCN propagation
    /// (starting from the first layer's output), and the model's own layers.
    pub curve: Vec<f32>,
    pub own: Vec<(String, f32)>,
}

impl std::fmt::Debug for GnnData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GnnData(hub {})", self.hub)
    }
}

fn aggregator_of(m: &Gnn) -> (String, bool) {
    for s in &m.steps {
        let a = match s {
            Step::Gcn { .. } => (tr("degree-weighted sum (GCN)"), false),
            Step::Sage { aggr, .. } => (
                match aggr {
                    Aggr::Mean => tr("mean (GraphSAGE)"),
                    Aggr::Max => tr("element-wise max (GraphSAGE)"),
                    Aggr::Sum => tr("sum (GraphSAGE)"),
                    Aggr::Lstm => tr("an LSTM over the neighbours (GraphSAGE)"),
                },
                false,
            ),
            Step::Gat { .. } | Step::Gatv2 { .. } => (tr("attention-weighted sum (GAT)"), true),
            Step::Gin { .. } => (tr("plain sum, then an MLP (GIN)"), false),
            _ => continue,
        };
        return a;
    }
    (tr("an exported graph (ONNX)"), false)
}

pub fn measure(m: &Arc<Gnn>) -> Result<super::tutorial_data::Measured, String> {
    let started = std::time::Instant::now();
    let spec = m.dataset.clone().ok_or_else(|| tr("No bundled dataset fits this model."))?;
    let run = Arc::new(super::graph_core::measure(m, &spec)?);
    let g = &run.data;
    let nb = g.neighbours();
    let in_first = |i: usize| g.batch_of(i) == 0;
    let hub = (0..g.n).filter(|&i| in_first(i)).max_by_key(|&i| (nb[i].len().min(12), usize::MAX - i)).unwrap_or(0);
    let neighbours: Vec<usize> = nb[hub].iter().map(|&v| v as usize).collect();
    let (aggregator, learned) = aggregator_of(m);
    let weights = if let Some(a) = run.trace.attention.first() {
        let h = a.heads.max(1);
        let mut w: Vec<(usize, f32)> = (0..a.src.len()).filter(|&k| a.dst[k] as usize == hub).map(|k| (a.src[k] as usize, a.alpha[k * h..(k + 1) * h].iter().sum::<f32>() / h as f32)).collect();
        w.sort_by(|a, b| b.1.total_cmp(&a.1));
        w
    } else {
        let deg = |i: usize| nb[i].len() as f32 + 1.0;
        let gcn = matches!(m.steps.iter().find(|s| s.is_conv()), Some(Step::Gcn { .. }));
        let mut w: Vec<(usize, f32)> = std::iter::once(hub).chain(neighbours.iter().copied()).map(|j| (j, if gcn { 1.0 / (deg(hub) * deg(j)).sqrt() } else { 1.0 / (neighbours.len().max(1)) as f32 })).collect();
        w.sort_by(|a, b| b.1.total_cmp(&a.1));
        w
    };
    // Over-smoothing: plain propagation H ← D^-½(A+I)D^-½ H from the first layer's output.
    let start = run.layers.get(1).unwrap_or(&run.layers[0]);
    let (mut h, w) = if start.at == usize::MAX { (g.x.clone(), g.f) } else { (run.trace.layers[start.at].values.clone(), start.width) };
    let deg: Vec<f32> = (0..g.n).map(|i| nb[i].len() as f32 + 1.0).collect();
    let mut curve = vec![smoothness(&h, w, g.n).0];
    for _ in 0..32 {
        let mut next = vec![0f32; g.n * w];
        for i in 0..g.n {
            let selfw = 1.0 / deg[i];
            for p in 0..w {
                next[i * w + p] += selfw * h[i * w + p];
            }
            for &j in &nb[i] {
                let j = j as usize;
                let cw = 1.0 / (deg[i] * deg[j]).sqrt();
                for p in 0..w {
                    next[i * w + p] += cw * h[j * w + p];
                }
            }
        }
        h = next;
        curve.push(smoothness(&h, w, g.n).0);
    }
    let own = run.layers.iter().map(|l| (l.title.clone(), l.similarity)).collect();
    let d = GnnData { run, hub, neighbours, weights, learned, aggregator, curve, own };
    Ok(super::tutorial_data::Measured { gnn: Some(Arc::new(d)), seconds: started.elapsed().as_secs_f64(), ..Default::default() })
}

fn frame(ui: &mut Ui, r: Rect) -> Rect {
    let w = r.w.min(900.0);
    let h = r.h.min(380.0);
    let g = Rect::new(r.x + (r.w - w) / 2.0, r.y + (r.h - h) / 2.0, w, h);
    ui.canvas.fill_round_rect(g, 10.0, c(PANEL));
    g.inset(14.0)
}

/// Places for the hub (centre) and up to 12 neighbours on a circle.
fn star(r: Rect, n: usize) -> ((f32, f32), Vec<(f32, f32)>) {
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    let rad = r.h.min(r.w) * 0.38;
    let pts = (0..n).map(|k| {
        let a = k as f32 / n.max(1) as f32 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        (cx + rad * a.cos(), cy + rad * a.sin())
    });
    ((cx, cy), pts.collect())
}

fn pred_colour(d: &GnnData, i: usize) -> modeldive_ui::canvas::Color {
    if d.run.task() == Task::Node {
        class_colour(d.run.pred[i] as i64)
    } else {
        class_colour(d.run.data.y.get(i).copied().unwrap_or(-1))
    }
}

/// Messages flowing from the neighbours into the hub.
pub fn passing(ui: &mut Ui, r: Rect, t: f32, d: &GnnData) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let shown: Vec<usize> = d.neighbours.iter().copied().take(12).collect();
    ui.label(head, &trf("node {} and its {} neighbours: each layer, every neighbour sends its vector along the edge", &[&d.hub, &d.neighbours.len()]), 11.0, Font::Bold, c(INK));
    let ((cx, cy), pts) = star(body, shown.len());
    let phase = (t * 0.6) % 1.0;
    for (k, &(x, y)) in pts.iter().enumerate() {
        ui.canvas.line(x, y, cx, cy, 1.2, c(INK).with_alpha(0.25));
        let f = ((phase + k as f32 * 0.07) % 1.0).powf(1.2);
        ui.canvas.fill_circle(x + (cx - x) * f, y + (cy - y) * f, 3.5, c(GOLD).with_alpha(1.0 - f * 0.5));
        ui.canvas.fill_circle(x, y, 9.0, pred_colour(d, shown[k]));
        ui.label_center(Rect::new(x - 20.0, y + 10.0, 40.0, 12.0), &shown[k].to_string(), 8.5, Font::Mono, c(MUTED));
    }
    ui.canvas.fill_circle(cx, cy, 14.0, pred_colour(d, d.hub));
    ui.canvas.stroke_circle(cx, cy, 17.0, 2.0, c(GOLD));
    let conf = if d.run.task() == Task::Node { trf("prediction for node {}: {} ({}% sure)", &[&d.hub, &d.run.class_name(d.run.pred[d.hub]), &format!("{:.0}", d.run.conf[d.hub] * 100.0)]) } else { tr("graph classifiers pool all node vectors into one at the end") };
    ui.label(Rect::new(g.x, g.bottom() - 14.0, g.w, 14.0), &conf, 10.0, Font::Mono, c(MUTED));
    ui.state.animating = true;
}

/// The weights the first layer gives each incoming edge of the hub.
pub fn weights(ui: &mut Ui, r: Rect, t: f32, d: &GnnData) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    let title = if d.learned { trf("learned attention of node {} over its incoming edges (mean of heads)", &[&d.hub]) } else { trf("node {}: the fixed weight of each incoming message — {}", &[&d.hub, &d.aggregator]) };
    ui.label(head, &title, 11.0, Font::Bold, c(if d.learned { PINK } else { INK }));
    let rows = d.weights.len().min(14);
    let top = d.weights.first().map(|w| w.1).unwrap_or(1.0).max(1e-6);
    let rh = (body.h / rows.max(1) as f32).min(20.0);
    let grow = (t / 1.5).clamp(0.0, 1.0);
    for (k, (j, w)) in d.weights.iter().take(rows).enumerate() {
        let y = body.y + k as f32 * rh;
        let lbl = if *j == d.hub { tr("itself") } else { trf("from {}", &[j]) };
        ui.canvas.fill_circle(body.x + 6.0, y + rh / 2.0, 4.5, pred_colour(d, *j));
        ui.label(Rect::new(body.x + 16.0, y, 110.0, rh), &lbl, 10.0, Font::Mono, c(INK));
        let bw = (body.w - 210.0) * w / top * grow;
        ui.canvas.fill_rect(Rect::new(body.x + 130.0, y + 4.0, bw, rh - 8.0), c(if d.learned { PINK } else { BLUE }).with_alpha(0.85));
        ui.label(Rect::new(body.x + 136.0 + bw, y, 80.0, rh), &format!("{:.3}", w), 10.0, Font::Mono, c(MUTED));
    }
    if grow < 1.0 {
        ui.state.animating = true;
    }
}

/// Over-smoothing: similarity of node vectors against rounds of propagation.
pub fn smoothing(ui: &mut Ui, r: Rect, t: f32, d: &GnnData) {
    let g = frame(ui, r);
    let (head, body) = g.take_top(20.0);
    ui.label(head, &tr("mean cosine similarity between node vectors after k rounds of message passing (this graph)"), 11.0, Font::Bold, c(INK));
    let (foot, plot) = body.take_bottom(30.0);
    let plot = plot.pad(36.0, 6.0, 10.0, 18.0);
    let n = d.curve.len();
    let lo = d.curve.iter().copied().fold(1.0f32, f32::min).min(0.0);
    let x = |k: f32| plot.x + k / (n.max(2) - 1) as f32 * plot.w;
    let y = |v: f32| plot.bottom() - (v - lo) / (1.0 - lo).max(1e-6) * plot.h;
    for v in [0.0, 0.5, 1.0] {
        if v >= lo {
            ui.canvas.line(plot.x, y(v), plot.right(), y(v), 1.0, c(INK).with_alpha(0.08));
            ui.label(Rect::new(plot.x - 34.0, y(v) - 6.0, 30.0, 12.0), &format!("{v:.1}"), 9.0, Font::Mono, c(MUTED));
        }
    }
    let upto = ((t / 3.0).clamp(0.0, 1.0) * (n - 1) as f32) as usize + 1;
    let pts: Vec<(f32, f32)> = d.curve.iter().take(upto).enumerate().map(|(k, &v)| (x(k as f32), y(v))).collect();
    ui.canvas.polyline(&pts, 2.0, c(ORANGE));
    for k in [1usize, 2, 4, 8, 16, 32] {
        if k < upto {
            ui.canvas.fill_circle(x(k as f32), y(d.curve[k]), 3.0, c(ORANGE));
            ui.label(Rect::new(x(k as f32) - 16.0, plot.bottom() + 2.0, 32.0, 12.0), &k.to_string(), 9.0, Font::Mono, c(MUTED));
        }
    }
    let own: Vec<String> = d.own.iter().map(|(t, s)| format!("{t}: {s:.2}")).collect();
    ui.label(Rect::new(foot.x, foot.y, foot.w, 14.0), &trf("the model's own layers: {}", &[&own.join(" · ")]), 9.5, Font::Mono, c(TEAL));
    ui.label(Rect::new(foot.x, foot.y + 15.0, foot.w, 14.0), &trf("after 1 round {}, after 8 {}, after 32 {}: deep stacks blur nodes together", &[&format!("{:.2}", d.curve[1.min(n - 1)]), &format!("{:.2}", d.curve[8.min(n - 1)]), &format!("{:.2}", d.curve[n - 1])]), 9.5, Font::Mono, c(MUTED));
    if upto < n {
        ui.state.animating = true;
    }
}
