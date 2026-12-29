//! Graph: run a graph neural network on a bundled dataset (Karate club, Cora, MUTAG) or an edge
//! list, and look at the result on the graph itself — a force-directed layout computed on its own
//! thread (pan, zoom, drag nodes), nodes coloured by prediction, true label, correctness,
//! confidence or embedding; per-node predictions and the k-hop neighbourhood of the selected node;
//! GAT attention on the edges; and the embedding map (each layer's node vectors projected to 2-D).
//! Graph classifiers (MUTAG) show one molecule at a time with the graph's prediction.

use std::collections::HashMap;
use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::gnn::{Gnn, Graph, Task};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::graph_core::{class_colour, disc_colour, legend, measure, GraphCanvas, GraphRun, LayoutWorker, Paint};
use super::media::{loading, panel, stage};
use super::View;
use crate::glossary::{c, GOLD, INK, MUTED, PINK, TEAL};
use crate::jobs::Job;
use crate::lang::{mark, tr, trf};
use crate::{Ctx, ModelKind};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Colour {
    Prediction,
    Label,
    Correct,
    Confidence,
    Embedding,
}

impl Colour {
    pub const ALL: [Colour; 5] = [Colour::Prediction, Colour::Label, Colour::Correct, Colour::Confidence, Colour::Embedding];
    pub fn title(self) -> &'static str {
        match self {
            Colour::Prediction => mark("colour: prediction"),
            Colour::Label => mark("colour: true label"),
            Colour::Correct => mark("colour: right / wrong"),
            Colour::Confidence => mark("colour: confidence"),
            Colour::Embedding => mark("colour: embedding"),
        }
    }
    pub fn parse(s: &str) -> Option<Colour> {
        Some(match s {
            "prediction" | "pred" => Colour::Prediction,
            "label" | "true" => Colour::Label,
            "correct" | "right" => Colour::Correct,
            "confidence" | "conf" => Colour::Confidence,
            "embedding" | "emb" => Colour::Embedding,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Node,
    Attention,
    Embedding,
}

/// What is laid out: the whole graph, or one graph of a batch (MUTAG molecule), with the offset
/// of its first node in the run's rows.
pub struct Shown {
    pub graph: Arc<Graph>,
    pub offset: usize,
    pub key: String,
}

pub fn shown(run: &GraphRun, molecule: usize) -> Shown {
    if run.task() == Task::Graph && run.data.graph_count() > 1 {
        let g = molecule.min(run.data.graph_count() - 1);
        let offset = (0..run.data.n).find(|&i| run.data.batch_of(i) == g).unwrap_or(0);
        Shown { graph: Arc::new(run.data.subgraph(g)), offset, key: format!("{}#{g}", run.dataset) }
    } else {
        Shown { graph: run.data.clone(), offset: 0, key: run.dataset.clone() }
    }
}

/// The datasets offered for a model: bundled ones whose width fits, its own first.
pub fn datasets_for(m: &Gnn) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(d) = &m.dataset {
        out.push(d.clone());
    }
    for (id, _, _) in modeldive_engine::gnn_data::BUNDLED {
        let w = match id {
            "cora" => 1433,
            "mutag" => 7,
            _ => 34,
        };
        if (w == m.in_features || m.in_features == 0) && !out.iter().any(|o| o == id) {
            out.push(id.to_string());
        }
    }
    // Any width: the karate club's friendships, with plain numbers on the members.
    if out.is_empty() {
        out.push(super::graph_core::EXAMPLE.to_string());
    }
    out
}

pub struct GraphView {
    data: Option<String>,
    job: Option<(String, Job<Arc<GraphRun>>)>,
    shown: Option<Shown>,
    layout: Option<LayoutWorker>,
    pos: Vec<[f32; 2]>,
    generation: u64,
    canvas: GraphCanvas,
    colour: Colour,
    layer: usize,
    hops: usize,
    selected: Option<usize>,
    tab: Tab,
    head: usize,
    molecule: usize,
    seed: u64,
    choosing: bool,
    error: Option<String>,
    focus: (Option<usize>, usize, String, Vec<bool>),
    att: Option<(String, Vec<f32>)>,
}

impl Default for GraphView {
    fn default() -> Self {
        let env = |k: &str| std::env::var(k).ok();
        GraphView {
            data: env("MODELDIVE_GNN_DATA"),
            job: None,
            shown: None,
            layout: None,
            pos: Vec::new(),
            generation: u64::MAX,
            canvas: GraphCanvas::default(),
            colour: env("MODELDIVE_GNN_COLOR").and_then(|v| Colour::parse(&v)).unwrap_or(Colour::Prediction),
            layer: env("MODELDIVE_GNN_LAYER").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX),
            hops: env("MODELDIVE_GNN_HOPS").and_then(|v| v.parse().ok()).unwrap_or(2),
            selected: env("MODELDIVE_GNN_NODE").and_then(|v| v.parse().ok()),
            tab: match env("MODELDIVE_GNN_TAB").as_deref() {
                Some("attention") => Tab::Attention,
                Some("embedding") => Tab::Embedding,
                _ => Tab::Node,
            },
            head: 0,
            molecule: env("MODELDIVE_GNN_GRAPH").and_then(|v| v.parse().ok()).unwrap_or(0),
            seed: env("MODELDIVE_GNN_SEED").and_then(|v| v.parse().ok()).unwrap_or(0),
            choosing: false,
            error: None,
            focus: (None, 0, String::new(), Vec::new()),
            att: None,
        }
    }
}

impl GraphView {
    fn start(&mut self, model: Arc<Gnn>, spec: String) {
        self.error = None;
        self.shown = None;
        self.layout = None;
        self.att = None;
        let s2 = spec.clone();
        let job = Job::spawn_model(move |p| {
            p.set(0.3, tr("Running the graph network"));
            measure(&model, &s2).map(Arc::new)
        })
        .named(&tr("Graph"));
        self.job = Some((spec, job));
    }

    /// Restart the layout when what is shown changed.
    fn ensure_layout(&mut self, run: &GraphRun) {
        let want = shown(run, self.molecule);
        if self.shown.as_ref().is_some_and(|s| s.key == want.key) {
            return;
        }
        self.layout = Some(LayoutWorker::start(&want.graph, self.seed, want.key.clone()));
        self.pos.clear();
        self.generation = u64::MAX;
        self.canvas = GraphCanvas::default();
        self.att = None;
        self.shown = Some(want);
    }

    fn attention_weights(&mut self, run: &GraphRun) -> Option<Vec<f32>> {
        let sh = self.shown.as_ref()?;
        let lw = self.layout.as_ref()?;
        let key = format!("{}|{}", sh.key, self.head);
        if let Some((k, w)) = &self.att {
            if *k == key {
                return Some(w.clone());
            }
        }
        let a = run.trace.attention.first()?;
        let h = a.heads.max(1);
        // Each edge's weight relative to a uniform split over the target's inputs (1 = as much
        // as any other input), so hubs and leaves read alike; log scale, ×4 above → full.
        let mut indeg = vec![0f32; run.data.n];
        for &d in &a.dst {
            indeg[d as usize] += 1.0;
        }
        let mut best: HashMap<(u32, u32), f32> = HashMap::new();
        let (lo, hi) = (sh.offset, sh.offset + sh.graph.n);
        for k in 0..a.src.len() {
            let (s, d) = (a.src[k] as usize, a.dst[k] as usize);
            if s == d || s < lo || s >= hi || d < lo || d >= hi {
                continue;
            }
            let v = if self.head == 0 { a.alpha[k * h..(k + 1) * h].iter().sum::<f32>() / h as f32 } else { a.alpha[k * h + (self.head - 1).min(h - 1)] };
            let ratio = v * indeg[d];
            let key = (((s - lo) as u32).min((d - lo) as u32), ((s - lo) as u32).max((d - lo) as u32));
            let e = best.entry(key).or_insert(0.0);
            *e = e.max(ratio);
        }
        let w: Vec<f32> = lw.edges.iter().map(|e| best.get(e).map_or(0.0, |r| ((r.max(1e-6).log2() + 2.0) / 4.0).clamp(0.0, 1.0))).collect();
        self.att = Some((key, w.clone()));
        Some(w)
    }

    fn node_colour<'a>(&self, run: &'a GraphRun, offset: usize) -> Box<dyn Fn(usize) -> Color + 'a> {
        let layer = self.layer.min(run.layers.len().saturating_sub(1));
        let graph_task = run.task() == Task::Graph;
        match self.colour {
            Colour::Prediction if !graph_task && run.task() != Task::Link => Box::new(move |i| class_colour(run.pred[offset + i] as i64)),
            Colour::Prediction | Colour::Label => Box::new(move |i| class_colour(run.data.y.get(offset + i).copied().unwrap_or(-1))),
            Colour::Correct => Box::new(move |i| {
                let gi = offset + i;
                let y = run.data.y.get(gi).copied().unwrap_or(-1);
                let in_test = run.data.test.is_empty() || run.data.test.get(gi).copied().unwrap_or(false);
                if graph_task || y < 0 || !in_test || run.task() == Task::Link {
                    c(MUTED)
                } else if run.pred[gi] as i64 == y {
                    c(TEAL)
                } else {
                    c(PINK)
                }
            }),
            Colour::Confidence => Box::new(move |i| {
                let conf = if graph_task { 1.0 } else { run.conf.get(offset + i).copied().unwrap_or(0.0) };
                c(MUTED).mix(c(GOLD), conf.clamp(0.0, 1.0))
            }),
            Colour::Embedding => Box::new(move |i| disc_colour(run.layers[layer].pc[offset + i])),
        }
    }

    fn focus(&mut self, g: &Graph) -> Vec<bool> {
        let key = self.shown.as_ref().map(|s| s.key.clone()).unwrap_or_default();
        if self.focus.0 == self.selected && self.focus.1 == self.hops && self.focus.2 == key {
            return self.focus.3.clone();
        }
        let f = match self.selected.filter(|&s| s < g.n && self.hops > 0) {
            Some(s) => {
                let mut v = vec![false; g.n];
                for (i, _) in g.k_hop(s, self.hops) {
                    v[i] = true;
                }
                v
            }
            None => Vec::new(),
        };
        self.focus = (self.selected, self.hops, key, f.clone());
        f
    }

    fn side(&mut self, ui: &mut Ui, r: Rect, run: &GraphRun) {
        let mut tabs: Vec<(Tab, String)> = vec![(Tab::Node, if run.task() == Task::Graph { tr("Molecule") } else { tr("Node") })];
        if !run.trace.attention.is_empty() {
            tabs.push((Tab::Attention, tr("Attention")));
        }
        tabs.push((Tab::Embedding, tr("Embedding map")));
        if !tabs.iter().any(|t| t.0 == self.tab) {
            self.tab = Tab::Node;
        }
        let (tr_r, body) = r.take_top(28.0);
        let labels: Vec<&str> = tabs.iter().map(|t| t.1.as_str()).collect();
        let cur = tabs.iter().position(|t| t.0 == self.tab).unwrap_or(0);
        if let Some(k) = ui.segmented(tr_r.pad(0.0, 0.0, 0.0, 4.0), &labels, cur) {
            self.tab = tabs[k].0;
        }
        let Some(sh) = self.shown.as_ref() else { return };
        let (g, offset) = (sh.graph.clone(), sh.offset);
        match self.tab {
            Tab::Node if run.task() == Task::Graph => {
                let gi = self.molecule.min(run.data.graph_count() - 1);
                let a = panel(ui, body, &trf("GRAPH {} · {} atoms · {} bonds", &[&gi, &g.n, &(g.edges() / 2)]));
                let y = run.data.graph_y.get(gi).copied().unwrap_or(-1);
                let pred = run.pred.get(gi).copied().unwrap_or(0);
                let label = if y >= 0 { run.class_name(y as usize) } else { "—".into() };
                ui.label(Rect::new(a.x, a.y, a.w, 16.0), &trf("true: {}", &[&label]), 11.0, Font::Medium, c(INK));
                let ok = y < 0 || pred as i64 == y;
                ui.label(Rect::new(a.x, a.y + 18.0, a.w, 16.0), &trf("predicted: {}", &[&run.class_name(pred)]), 11.0, Font::Bold, c(if ok { TEAL } else { PINK }));
                bars(ui, Rect::new(a.x, a.y + 44.0, a.w, (a.h - 120.0).max(40.0)), &run.probs[gi * run.classes..(gi + 1) * run.classes], &run.class_names);
                let atoms: Vec<String> = (0..7).map(|k| ["C", "N", "O", "F", "I", "Cl", "Br"][k].to_string()).collect();
                if run.data.f == 7 {
                    legend(ui, Rect::new(a.x, a.bottom() - 16.0, a.w, 16.0), &atoms);
                }
            }
            Tab::Node => {
                let Some(s) = self.selected.filter(|&s| s < g.n) else {
                    let a = panel(ui, body, &tr("NODE"));
                    ui.label(a, &tr("click a node to see its prediction and neighbourhood"), 10.5, Font::Mono, c(MUTED));
                    return;
                };
                let gi = offset + s;
                let name = g.names.get(s).cloned().unwrap_or_else(|| s.to_string());
                let a = panel(ui, body, &trf("NODE {} · {} neighbours", &[&name, &g.neighbours()[s].len()]));
                let mut y = a.y;
                if run.task() == Task::Link {
                    ui.label(Rect::new(a.x, y, a.w, 16.0), &tr("link prediction: the strongest links by σ(zᵤ·zᵥ)"), 10.5, Font::Mono, c(MUTED));
                    let mut scored: Vec<(usize, f32)> = (0..g.n).filter(|&j| j != s).map(|j| (j, run.model.link_scores(&run.trace, &[(gi, offset + j)])[0])).collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let nb = g.neighbours();
                    for (k, (j, p)) in scored.iter().take(12).enumerate() {
                        let yy = y + 22.0 + k as f32 * 16.0;
                        let known = nb[s].binary_search(&(*j as u32)).is_ok();
                        ui.label(Rect::new(a.x, yy, 90.0, 14.0), &j.to_string(), 10.0, Font::Mono, c(INK));
                        ui.canvas.fill_rect(Rect::new(a.x + 60.0, yy + 3.0, (a.w - 150.0) * p, 9.0), c(if known { TEAL } else { GOLD }).with_alpha(0.8));
                        ui.label(Rect::new(a.right() - 84.0, yy, 84.0, 14.0), &format!("{:.3}{}", p, if known { " ✓" } else { "" }), 10.0, Font::Mono, c(MUTED));
                    }
                    return;
                }
                let yl = run.data.y.get(gi).copied().unwrap_or(-1);
                let pred = run.pred[gi];
                if yl >= 0 {
                    let split = if run.data.test.get(gi).copied().unwrap_or(false) { tr("test") } else if run.data.train.get(gi).copied().unwrap_or(false) { tr("train") } else { tr("unlabelled split") };
                    ui.label(Rect::new(a.x, y, a.w, 16.0), &trf("true: {} ({})", &[&run.class_name(yl as usize), &split]), 11.0, Font::Medium, c(INK));
                    y += 18.0;
                }
                ui.label(Rect::new(a.x, y, a.w, 16.0), &trf("predicted: {} · {}% sure", &[&run.class_name(pred), &format!("{:.0}", run.conf[gi] * 100.0)]), 11.0, Font::Bold, c(if yl < 0 || pred as i64 == yl { TEAL } else { PINK }));
                y += 22.0;
                let bh = (run.classes as f32 * 15.0).min(a.h * 0.4);
                bars(ui, Rect::new(a.x, y, a.w, bh), &run.probs[gi * run.classes..(gi + 1) * run.classes], &run.class_names);
                y += bh + 10.0;
                // The neighbourhood: nodes per hop and what the model predicts for them.
                let hood = g.k_hop(s, self.hops.max(1));
                let mut per_hop = vec![0usize; self.hops.max(1) + 1];
                let mut counts = vec![0usize; run.classes];
                for &(i, d) in &hood {
                    per_hop[d] += 1;
                    if d > 0 {
                        counts[run.pred[offset + i].min(run.classes - 1)] += 1;
                    }
                }
                let hops_txt: Vec<String> = per_hop.iter().enumerate().skip(1).map(|(d, n)| trf("{} at {} hops", &[n, &d])).collect();
                ui.label(Rect::new(a.x, y, a.w, 14.0), &trf("NEIGHBOURHOOD · {}", &[&hops_txt.join(", ")]), 9.5, Font::Bold, c(INK));
                y += 16.0;
                let total = counts.iter().sum::<usize>().max(1);
                let mut x = a.x;
                for (k, &n) in counts.iter().enumerate() {
                    let w = a.w * n as f32 / total as f32;
                    ui.canvas.fill_rect(Rect::new(x, y, w, 10.0), class_colour(k as i64));
                    x += w;
                }
                y += 14.0;
                ui.label(Rect::new(a.x, y, a.w, 14.0), &tr("predicted classes around it (message passing mixes these)"), 9.0, Font::Mono, c(MUTED));
                y += 18.0;
                let nb = &g.neighbours()[s];
                for (k, &j) in nb.iter().take(((a.bottom() - y) / 14.0).max(0.0) as usize).enumerate() {
                    let j = j as usize;
                    let yy = y + k as f32 * 14.0;
                    ui.canvas.fill_circle(a.x + 5.0, yy + 7.0, 4.0, class_colour(run.pred[offset + j] as i64));
                    let nm = g.names.get(j).cloned().unwrap_or_else(|| j.to_string());
                    ui.label(Rect::new(a.x + 14.0, yy, a.w - 14.0, 14.0), &format!("{nm} · {} {:.0}%", run.class_name(run.pred[offset + j]), run.conf[offset + j] * 100.0), 9.5, Font::Mono, c(MUTED));
                }
            }
            Tab::Attention => {
                let Some(att) = run.trace.attention.first() else { return };
                let h = att.heads.max(1);
                let (hr, rest) = body.take_top(26.0);
                let mut names = vec![tr("mean")];
                names.extend((1..=h.min(6)).map(|k| trf("head {}", &[&k])));
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                if let Some(k) = ui.segmented(hr.pad(0.0, 0.0, 0.0, 4.0), &refs, self.head.min(refs.len() - 1)) {
                    self.head = k;
                    self.att = None;
                }
                let Some(s) = self.selected.filter(|&s| s < g.n) else {
                    let a = panel(ui, rest, &trf("{} · {} heads", &[&att.layer, &h]));
                    ui.label(a, &tr("edges are drawn by their attention weight; click a node to list what it attends to"), 10.5, Font::Mono, c(MUTED));
                    return;
                };
                let gi = offset + s;
                let a = panel(ui, rest, &trf("{} · what node {} attends to (incoming edges, self loop included)", &[&att.layer, &s]));
                let mut inc: Vec<(usize, f32)> = (0..att.src.len())
                    .filter(|&k| att.dst[k] as usize == gi)
                    .map(|k| (att.src[k] as usize, if self.head == 0 { att.alpha[k * h..(k + 1) * h].iter().sum::<f32>() / h as f32 } else { att.alpha[k * h + (self.head - 1).min(h - 1)] }))
                    .collect();
                inc.sort_by(|a, b| b.1.total_cmp(&a.1));
                let ent: f32 = -inc.iter().map(|(_, p)| if *p > 0.0 { p * p.ln() } else { 0.0 }).sum::<f32>();
                let uniform = (inc.len().max(1) as f32).ln();
                ui.label(Rect::new(a.x, a.y, a.w, 14.0), &trf("{} inputs · entropy {} of {} for uniform weights", &[&inc.len(), &format!("{ent:.2}"), &format!("{uniform:.2}")]), 9.5, Font::Mono, c(MUTED));
                let top = inc.first().map(|x| x.1).unwrap_or(1.0).max(1e-6);
                for (k, (j, p)) in inc.iter().take(((a.h - 20.0) / 15.0).max(0.0) as usize).enumerate() {
                    let yy = a.y + 20.0 + k as f32 * 15.0;
                    let lbl = if *j == gi { tr("itself") } else { (j - offset).to_string() };
                    ui.canvas.fill_circle(a.x + 5.0, yy + 7.0, 4.0, if run.task() == Task::Node { class_colour(run.pred[*j] as i64) } else { c(MUTED) });
                    ui.label(Rect::new(a.x + 14.0, yy, 60.0, 14.0), &lbl, 9.5, Font::Mono, c(INK));
                    ui.canvas.fill_rect(Rect::new(a.x + 76.0, yy + 3.0, (a.w - 140.0) * p / top, 9.0), c(PINK).with_alpha(0.85));
                    ui.label(Rect::new(a.right() - 56.0, yy, 56.0, 14.0), &format!("{:.3}", p), 9.5, Font::Mono, c(MUTED));
                }
            }
            Tab::Embedding => {
                let layer = self.layer.min(run.layers.len() - 1);
                let l = &run.layers[layer];
                let a = panel(ui, body, &trf("EMBEDDING MAP · {} ({} numbers per node) · first two principal components", &[&l.title, &l.width]));
                let (foot, plot) = a.take_bottom(16.0);
                let side = plot.w.min(plot.h);
                let p = Rect::new(plot.x + (plot.w - side) / 2.0, plot.y, side, side);
                ui.canvas.fill_rect(p, c(crate::glossary::BG));
                let colour = self.node_colour(run, offset);
                let focus = self.focus.3.clone();
                let to = |q: [f32; 2]| (p.x + (q[0] * 0.45 + 0.5) * p.w, p.y + (q[1] * 0.45 + 0.5) * p.h);
                for i in 0..g.n {
                    let (x, y) = to(l.pc[offset + i]);
                    let lit = focus.is_empty() || focus[i];
                    let col = if lit { colour(i) } else { colour(i).with_alpha(0.15) };
                    ui.canvas.fill_rect(Rect::new(x - 1.5, y - 1.5, 3.0, 3.0), col);
                }
                if let Some(s) = self.selected.filter(|&s| s < g.n) {
                    let (x, y) = to(l.pc[offset + s]);
                    ui.canvas.stroke_circle(x, y, 6.0, 2.0, c(GOLD));
                }
                if ui.clicked(p) {
                    let (mx, my) = ui.input.mouse;
                    let best = (0..g.n).min_by(|&a, &b| {
                        let d = |i: usize| {
                            let (x, y) = to(l.pc[offset + i]);
                            (x - mx).powi(2) + (y - my).powi(2)
                        };
                        d(a).total_cmp(&d(b))
                    });
                    self.selected = best;
                }
                ui.label(foot, &trf("mean cosine similarity between nodes: {} (1 = all alike: over-smoothing)", &[&format!("{:.3}", l.similarity)]), 9.0, Font::Mono, c(MUTED));
            }
        }
    }
}

/// Class probability bars.
pub fn bars(ui: &mut Ui, r: Rect, probs: &[f32], names: &[String]) {
    let n = probs.len().max(1);
    let rh = (r.h / n as f32).min(16.0);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
    for (row, &k) in order.iter().enumerate() {
        let y = r.y + row as f32 * rh;
        if y + rh > r.bottom() + 0.5 {
            break;
        }
        let name = names.get(k).cloned().unwrap_or_else(|| k.to_string());
        ui.label(Rect::new(r.x, y, 150.0, rh), &name, 9.5, Font::Mono, c(INK));
        let w = (r.w - 210.0).max(10.0) * probs[k];
        ui.canvas.fill_rect(Rect::new(r.x + 152.0, y + 3.0, w, rh - 6.0), class_colour(k as i64).with_alpha(0.85));
        ui.label(Rect::new(r.x + 156.0 + w, y, 60.0, rh), &format!("{:.1}%", probs[k] * 100.0), 9.5, Font::Mono, c(MUTED));
    }
}

impl View for GraphView {
    fn name(&self) -> &'static str {
        mark("Graph")
    }
    fn group(&self) -> &'static str {
        mark("Run")
    }
    fn hint(&self) -> &'static str {
        mark("Run a graph neural network on a graph: predictions on the nodes, a node's neighbourhood, attention on the edges, the embedding map")
    }
    fn applies(&self, kind: ModelKind) -> bool {
        kind == ModelKind::Gnn
    }
    fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|(_, j)| j.result.is_none()) || self.layout.as_ref().is_some_and(|l| !l.settled())
    }
    fn reset(&mut self) {
        *self = GraphView::default();
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn accepts_drop(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        matches!(std::path::Path::new(&lower).extension().and_then(|s| s.to_str()), Some("csv" | "tsv" | "edges" | "txt"))
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.data = Some(path.to_string());
        self.job = None;
    }
    fn actions(&self) -> Vec<super::ActionSpec> {
        use super::ActionSpec as A;
        let data = crate::catalog::spec::t("object", "dataset, model, task, nodes, edges, graphs, accuracy {right, total}, seconds, selected {node, predicted, confidence, label, neighbours, probabilities [..]}, colour, layer, hops, molecule, layout {iteration, settled}, layers [{title, width, similarity}].");
        vec![
            A::new("dataset", mark("Run on a dataset"), "Run the open graph neural network on a bundled dataset (karate, cora, mutag) or an edge-list CSV/TSV file (node features from <stem>.features.csv beside it).").str("name", "karate, cora or mutag.").path("file", "An edge list (source,target per line).").returns("data", data.clone()),
            A::new("select", mark("Select a node"), "Select a node: its prediction, confidence, neighbourhood and attention.").int("node", "Node index (in the shown graph).").req().int("hops", "Neighbourhood radius, 0–4.").returns("data", data.clone()),
            A::new("colour", mark("Colour the nodes"), "Colour nodes by prediction, true label, right/wrong, confidence or embedding (with the layer).").str("by", "prediction | label | correct | confidence | embedding").req().int("layer", "Which layer's embedding (0 = input features).").returns("data", data.clone()),
            A::new("molecule", mark("Show one graph of the dataset"), "Graph classification (MUTAG): show graph number `index` and its prediction.").int("index", "0-based graph index.").req().returns("data", data.clone()),
            A::new("tab", mark("Show a side panel"), "Side panel: node, attention or embedding.").str("tab", "node | attention | embedding").req(),
            A::new("read", mark("Read the graph results"), "The last run: accuracy, the selected node's prediction and neighbourhood.").read_only().returns("data", data),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "dataset" => {
                let d = args.get("file").and_then(Json::as_str).or_else(|| args.get("name").and_then(Json::as_str))?.to_string();
                self.data = Some(d.clone());
                self.job = None;
                self.selected = None;
                Some(format!("running on {d}"))
            }
            "select" => {
                self.selected = args.get("node").and_then(Json::as_i64).map(|v| v.max(0) as usize);
                if let Some(h) = args.get("hops").and_then(Json::as_i64) {
                    self.hops = h.clamp(0, 4) as usize;
                }
                Some(format!("node {:?}", self.selected))
            }
            "colour" => {
                self.colour = args.get("by").and_then(Json::as_str).and_then(Colour::parse).unwrap_or(self.colour);
                if let Some(l) = args.get("layer").and_then(Json::as_i64) {
                    self.layer = l.max(0) as usize;
                }
                Some(format!("{:?}", self.colour))
            }
            "molecule" => {
                self.molecule = args.get("index").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
                Some(format!("graph {}", self.molecule))
            }
            "tab" => {
                self.tab = match args.get("tab").and_then(Json::as_str) {
                    Some("attention") => Tab::Attention,
                    Some("embedding") => Tab::Embedding,
                    _ => Tab::Node,
                };
                Some("ok".into())
            }
            "read" => Some("read".into()),
            _ => None,
        }
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let mut j = obj! { "dataset" => self.data.clone(), "colour" => format!("{:?}", self.colour).to_lowercase(), "layer" => self.layer as i64, "hops" => self.hops as i64, "molecule" => self.molecule as i64 };
        if let Some(l) = &self.layout {
            j.insert("layout", obj! { "iteration" => l.iteration() as i64, "settled" => l.settled() });
        }
        let run = self.job.as_ref().and_then(|(_, jb)| jb.result.as_ref()).and_then(|r| r.as_ref().ok()).cloned();
        if let Some(run) = run {
            j.insert("model", run.model.summary());
            j.insert("task", run.task().name());
            j.insert("nodes", run.data.n as i64);
            j.insert("edges", run.data.edges() as i64);
            j.insert("graphs", run.data.graph_count() as i64);
            j.insert("seconds", run.seconds);
            if let Some((r, t)) = run.accuracy {
                j.insert("accuracy", obj! { "right" => r as i64, "total" => t as i64, "value" => r as f64 / t.max(1) as f64 });
            }
            j.insert("layers", Json::Array(run.layers.iter().map(|l| obj! {"title" => l.title.clone(), "width" => l.width as i64, "similarity" => l.similarity as f64}).collect()));
            if let (Some(s), Some(sh)) = (self.selected, self.shown.as_ref()) {
                let gi = sh.offset + s;
                if gi < run.pred.len() && run.task() != Task::Graph {
                    j.insert("selected", obj! {
                        "node" => s as i64,
                        "predicted" => run.class_name(run.pred[gi]),
                        "confidence" => run.conf[gi] as f64,
                        "label" => run.data.y.get(gi).copied().filter(|&y| y >= 0).map(|y| run.class_name(y as usize)),
                        "neighbours" => sh.graph.neighbours().get(s).map_or(0, |n| n.len()) as i64,
                        "probabilities" => Json::Array(run.probs[gi * run.classes..(gi + 1) * run.classes].iter().map(|&p| Json::from(p as f64)).collect()),
                    });
                }
            }
        }
        if let Some(e) = &self.error {
            j.insert("error", e.clone());
        }
        j
    }
    fn context(&self, ctx: &Ctx) -> String {
        let d = self.data(ctx);
        format!("Graph view (graph neural network). {}", d.to_compact().chars().take(1500).collect::<String>())
    }

    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        if crate::components::remote::run_choice(ui, ctx, r) {
            return;
        }
        let Some(m) = ctx.model.as_mut() else { return };
        let Some(model) = loading(ui, r, m.gnn(), &tr("Loading the graph network")) else { return };
        let options = datasets_for(&model);
        if self.data.is_none() {
            self.data = options.first().cloned();
        }
        let Some(spec) = self.data.clone() else {
            return super::empty(ui, r, &tr("No dataset fits this model"), &trf("It expects {} node features. Open an edge list with a features CSV beside it.", &[&model.in_features]));
        };
        if self.job.as_ref().is_none_or(|(k, _)| *k != spec) {
            self.start(model.clone(), spec.clone());
        }
        // Controls.
        let (bar, rest) = r.take_top(40.0);
        let bar = crate::components::header::ask_chip(ui, bar);
        let ow = ui.button_width(&tr("Open edge list…")) + 8.0;
        let (open_r, field) = bar.take_right(ow);
        if ui.button(open_r.pad(8.0, 3.0, 0.0, 3.0), &tr("Open edge list…"), ButtonKind::Normal) {
            self.choosing = true;
            modeldive_ui::request_open(false);
        }
        let cols = field.pad(0.0, 3.0, 4.0, 3.0).columns(4, 8.0);
        let mut names: Vec<String> = options.clone();
        if !names.contains(&spec) {
            names.push(spec.clone());
        }
        let chosen = names.iter().position(|n| *n == spec).unwrap_or(0);
        let shown_names: Vec<String> = names.iter().map(|n| modeldive_engine::gnn_data::BUNDLED.iter().find(|b| b.0 == n).map(|b| b.1.to_string()).or_else(|| (n == super::graph_core::EXAMPLE).then(|| tr("Example graph"))).unwrap_or_else(|| std::path::Path::new(n).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default())).collect();
        if let Some(k) = ui.dropdown(id("gnn-data"), cols[0], &shown_names, chosen) {
            self.data = Some(names[k].clone());
            self.selected = None;
            self.job = None;
        }
        let colours: Vec<String> = Colour::ALL.iter().map(|c| tr(c.title())).collect();
        if let Some(k) = ui.dropdown(id("gnn-colour"), cols[1], &colours, Colour::ALL.iter().position(|x| *x == self.colour).unwrap_or(0)) {
            self.colour = Colour::ALL[k];
        }
        let run = match self.job.as_mut().map(|(_, j)| j.done().cloned()) {
            Some(Some(Ok(run))) => run,
            Some(Some(Err(e))) => return super::error(ui, rest, &e),
            _ => {
                ui.state.animating = true;
                return super::working(ui, rest, &tr("Running the graph network"), 0.4);
            }
        };
        let nl = run.layers.len();
        if self.layer == usize::MAX || self.layer >= nl {
            self.layer = nl.saturating_sub(1);
        }
        let mut lv = self.layer as f32;
        ui.label(Rect::new(cols[2].x, cols[2].y - 2.0, cols[2].w, 12.0), &trf("layer: {}", &[&run.layers[self.layer].title]), 9.0, Font::Mono, c(MUTED));
        if ui.slider(id("gnn-layer"), cols[2].pad(0.0, 10.0, 0.0, 0.0), &mut lv, 0.0, (nl.max(2) - 1) as f32) {
            self.layer = lv.round() as usize;
        }
        if run.task() == Task::Graph {
            let gc = run.data.graph_count();
            let mut mv = self.molecule as f32;
            ui.label(Rect::new(cols[3].x, cols[3].y - 2.0, cols[3].w, 12.0), &trf("graph {} of {}", &[&self.molecule, &gc]), 9.0, Font::Mono, c(MUTED));
            if ui.slider(id("gnn-mol"), cols[3].pad(0.0, 10.0, 0.0, 0.0), &mut mv, 0.0, (gc.max(2) - 1) as f32) {
                self.molecule = mv.round() as usize;
                self.selected = None;
            }
        } else {
            let mut hv = self.hops as f32;
            ui.label(Rect::new(cols[3].x, cols[3].y - 2.0, cols[3].w, 12.0), &trf("neighbourhood: {} hops", &[&self.hops]), 9.0, Font::Mono, c(MUTED));
            if ui.slider(id("gnn-hops"), cols[3].pad(0.0, 10.0, 0.0, 0.0), &mut hv, 0.0, 4.0) {
                self.hops = hv.round() as usize;
            }
        }
        self.ensure_layout(&run);
        let Some(sh) = self.shown.as_ref() else { return };
        let (g, offset) = (sh.graph.clone(), sh.offset);
        let acc = run.accuracy.map(|(a, t)| format!("{:.1}% ({a}/{t})", a as f32 * 100.0 / t.max(1) as f32)).unwrap_or_else(|| "—".into());
        let lw = self.layout.as_ref().unwrap();
        let moving = !lw.settled();
        let items = [
            (mark("Model"), run.model.summary()),
            (mark("Data"), format!("{} · {}", run.data.title, trf("{} nodes · {} edges", &[&run.data.n, &run.data.edges()]))),
            (mark("Accuracy"), acc),
            (mark("Took"), format!("{:.1} ms", run.seconds * 1000.0)),
        ];
        let status = if moving { trf("● layout {}", &[&lw.iteration()]) } else { tr("ready") };
        let inner = stage(ui, rest.pad(0.0, 8.0, 0.0, 0.0), &items, &status, moving);
        let (gr, sr) = inner.take_left(inner.w * 0.62);
        let sr = sr.pad(10.0, 0.0, 0.0, 0.0);
        self.generation = lw.positions(&mut self.pos, self.generation);
        if self.pos.len() != g.n {
            return;
        }
        let focus = self.focus(&g);
        let att = if self.tab == Tab::Attention { self.attention_weights(&run) } else { None };
        let edges = self.layout.as_ref().unwrap().edges.clone();
        let colour = self.node_colour(&run, offset);
        let radius = if g.n > 1000 { 2.0 } else if g.n > 200 { 3.5 } else { 6.5 };
        let atom_names = ["C", "N", "O", "F", "I", "Cl", "Br"];
        let label_fn = |i: usize| -> String {
            if run.task() == Task::Graph && run.data.f == 7 {
                atom_names.get(g.y[i].max(0) as usize).copied().unwrap_or("").to_string()
            } else {
                i.to_string()
            }
        };
        let paint = Paint { pos: &self.pos, edges: &edges, node: &*colour, edge_w: att.as_deref(), focus: &focus, selected: self.selected, radius, labels: Some(&label_fn), nodes: true };
        let key = self.generation ^ (self.colour as u64) << 50 ^ (self.layer as u64) << 44 ^ self.selected.map_or(7, |s| s as u64 + 9) << 24 ^ (self.hops as u64) << 58 ^ att.as_ref().map_or(0, |_| 1 + self.head as u64) << 60;
        let (foot, graph_r) = gr.take_bottom(18.0);
        let ev = self.canvas.draw(ui, graph_r, &paint, key, moving);
        drop(colour);
        if let Some(i) = ev.clicked {
            self.selected = Some(i);
        }
        if let Some((i, at)) = ev.drag {
            if let Some(l) = &self.layout {
                l.drag(i, at);
            }
        }
        if ev.released {
            if let Some(l) = &self.layout {
                l.release();
            }
        }
        if let Some(h) = self.canvas.hovered {
            let gi = offset + h;
            let txt = if run.task() == Task::Graph || run.task() == Task::Link {
                format!("{} {}", g.names.get(h).cloned().unwrap_or_else(|| h.to_string()), g.neighbours()[h].len())
            } else {
                trf("node {}: {} ({}%)", &[&h, &run.class_name(run.pred[gi]), &format!("{:.0}", run.conf[gi] * 100.0)])
            };
            ui.tip_here(txt);
        }
        let names: Vec<String> = if run.task() == Task::Graph && run.data.f == 7 { atom_names.iter().map(|s| s.to_string()).collect() } else { run.class_names.clone() };
        if att.is_some() {
            ui.label(foot, &tr("edges: GAT attention relative to an even split (bright pink = several times more than even)"), 9.0, Font::Mono, c(PINK));
        } else {
            match self.colour {
            Colour::Prediction | Colour::Label => legend(ui, foot, &names),
            Colour::Correct => ui.label(foot, &tr("teal: right · pink: wrong · grey: not in the test split"), 9.0, Font::Mono, c(MUTED)),
            Colour::Confidence => ui.label(foot, &tr("grey → gold: less → more confident"), 9.0, Font::Mono, c(MUTED)),
            Colour::Embedding => ui.label(foot, &trf("hue and strength: direction of the node's vector after {} (2-D projection)", &[&run.layers[self.layer].title]), 9.0, Font::Mono, c(MUTED)),
            }
        }
        self.side(ui, sr, &run);
        if moving {
            ui.state.animating = true;
        }
    }
}
