//! Live style for graph neural networks: the graph laid out once, then the run replayed layer by
//! layer — messages (dots) travel along the edges into every node, and each node's colour turns
//! from the colour of its vector before the layer to the colour after it (the vectors' 2-D
//! projection as hue), ending on the predicted classes. The model is run once; only the replay
//! animates, and at most `MAX_DOTS` messages are drawn per frame.

use std::sync::Arc;
use std::time::Instant;

use modeldive_engine::gnn::{Gnn, Task};
use modeldive_engine::gnn_layout::Layout;
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{ButtonKind, Font, Ui};

use super::graph::shown;
use super::graph_core::{class_colour, disc_colour, legend, measure, GraphCanvas, GraphRun, LayoutWorker, Paint};
use super::{error, working};
use crate::glossary::{c, BG, GOLD, INK, MUTED};
use crate::jobs::Job;
use crate::lang::{tr, trf};
use super::eqflow::{families, Event, Knob, Opts};
use crate::Ctx;

const MAX_DOTS: usize = 1500;

pub struct LiveGnn {
    pub active: bool,
    job: Option<Job<Arc<GraphRun>>>,
    layout: Option<LayoutWorker>,
    pos: Vec<[f32; 2]>,
    generation: u64,
    canvas: GraphCanvas,
    started: Option<Instant>,
    /// Layers per second.
    pub speed: f32,
    dots: Vec<usize>,
    /// The app-wide clock revision last seen; another view's step pins the replay on that layer.
    clock_rev: u64,
    pinned: Option<usize>,
    /// The layer the replay is on (for the headset scene).
    pub layer: usize,
    /// Of many small graphs (molecules), the one on show; every run takes the next.
    molecule: usize,
    /// Where the nodes of a small graph stand when no window lays them out: the graph and its places.
    ground: std::sync::Mutex<(String, Vec<[f32; 2]>)>,
}

impl Default for LiveGnn {
    fn default() -> Self {
        LiveGnn { active: false, job: None, layout: None, pos: Vec::new(), generation: u64::MAX, canvas: GraphCanvas::default(), started: None, speed: 0.6, dots: Vec::new(), clock_rev: 0, pinned: None, layer: 0, molecule: 0, ground: Default::default() }
    }
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl LiveGnn {
    pub fn new() -> LiveGnn {
        LiveGnn::default()
    }

    pub fn run(&mut self) {
        self.started = None;
        if let Some(Ok(r)) = self.job.as_ref().and_then(|j| j.result.as_ref()).filter(|r| r.as_ref().is_ok_and(|r| r.task() == Task::Graph)) {
            self.molecule = (self.molecule + 1) % r.data.graph_count().max(1);
        }
        self.pinned = None;
    }

    pub fn busy(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.result.is_none()) || self.layout.as_ref().is_some_and(|l| !l.settled())
    }

    pub fn context(&self) -> String {
        match self.job.as_ref().and_then(|j| j.result.as_ref()) {
            Some(Ok(r)) => format!("Live view, graph network style: {} on {} ({} nodes); replaying {} layers of message passing; similarity per layer {}.", r.model.summary(), r.data.title, r.data.n, r.layers.len(), r.layers.iter().map(|l| format!("{:.2}", l.similarity)).collect::<Vec<_>>().join(", ")),
            _ => "Live view, graph network style: not run yet.".into(),
        }
    }

    pub fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect, model: Arc<Gnn>) {
        ui.canvas.fill_round_rect(r, 10.0, c(BG));
        let spec = std::env::var("MODELDIVE_GNN_DATA").ok().or_else(|| super::graph::datasets_for(&model).into_iter().next());
        let Some(spec) = spec else {
            return super::empty(ui, r, &tr("No dataset fits this model"), &tr("Open it in the Graph view with an edge list."));
        };
        if self.job.is_none() {
            let (m, s) = (model.clone(), spec.clone());
            self.job = Some(Job::spawn_model(move |p| {
                p.set(0.3, tr("Running the graph network"));
                measure(&m, &s).map(Arc::new)
            }));
        }
        let run = match self.job.as_mut().and_then(|j| j.done().cloned()) {
            Some(Ok(r)) => r,
            Some(Err(e)) => return error(ui, r, &e),
            None => {
                ui.state.animating = true;
                return working(ui, r, &tr("Running the graph network"), 0.4);
            }
        };
        if ctx.settings.equations {
            let n = run.data.n;
            let every = n.div_ceil(300).max(1);
            let node = ctx.eq.picks[1].min(n.saturating_sub(1)) / every * every;
            let name = |i: usize| run.data.names.get(i).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| i.to_string());
            let knobs = vec![Knob { name: tr("node"), options: (0..n).step_by(every).map(name).collect(), value: node / every }];
            let o = Opts { view: "Live", knobs, status: format!("{} · {}", run.model.summary(), run.data.title), live: false, action: "equations" };
            let key = format!("{:p}:{node}", Arc::as_ptr(&run));
            let ev = ctx.eq.show(ui, r.inset(12.0), "graph", key, &o, || {
                let run = run.clone();
                Box::new(move || Ok(families::graph(&run.model, &run.data, &run.trace, node, &run.class_names)))
            });
            for Event::Knob(_, v) in ev {
                ctx.eq.picks[1] = v * every;
            }
            return;
        }
        let sh = shown(&run, std::env::var("MODELDIVE_GNN_GRAPH").ok().and_then(|v| v.parse().ok()).unwrap_or(self.molecule));
        if self.layout.as_ref().is_none_or(|l| l.key != sh.key) {
            self.layout = Some(LayoutWorker::start(&sh.graph, 0, sh.key.clone()));
            self.generation = u64::MAX;
            self.started = None;
            // Messages shown: an even sample of the directed edges.
            let e = sh.graph.edges();
            let step = (e / MAX_DOTS).max(1);
            self.dots = (0..e).step_by(step).collect();
        }
        let lw = self.layout.as_ref().unwrap();
        self.generation = lw.positions(&mut self.pos, self.generation);
        let settled = lw.settled();
        let (bar, stage) = r.inset(12.0).take_top(40.0);
        ui.label(Rect::new(bar.x, bar.y + 6.0, bar.w * 0.6, 18.0), &format!("{} · {}", run.model.summary(), run.data.title), 13.0, Font::Bold, c(INK));
        let bw = ui.button_width(&tr("Replay")) + 16.0;
        if ui.button(Rect::new(bar.right() - bw, bar.y + 4.0, bw, 28.0), &tr("Replay"), ButtonKind::Normal) {
            self.started = Some(Instant::now());
            self.pinned = None;
        }
        if self.pos.len() != sh.graph.n {
            return;
        }
        // Time: replay starts once the layout settled; MODELDIVE_T freezes it (seconds).
        let frozen = std::env::var("MODELDIVE_T").ok().and_then(|v| v.parse::<f32>().ok());
        if settled && self.started.is_none() {
            self.started = Some(Instant::now());
        }
        let nl = run.layers.len();
        let span = (nl.max(2) - 1) as f32 + 1.0;
        let t = frozen.unwrap_or_else(|| self.started.map_or(0.0, |s| s.elapsed().as_secs_f32()));
        // One clock with Math, Live and the headset: another view's step pins the replay on that layer.
        let clk = &ctx.ws.clock;
        if clk.rev != self.clock_rev && clk.source != "live_gnn" {
            if let Some(s) = clk.step.filter(|s| *s < nl) {
                self.pinned = Some(s);
            }
        }
        let p = if let Some(l) = self.pinned { l as f32 } else if frozen.is_some() { (t * self.speed).min(span) } else { (t * self.speed) % (span + 0.6) };
        let (k, f) = if p >= (nl - 1) as f32 { (nl - 1, 1.0) } else { (p.floor() as usize, p.fract()) };
        let to_layer = (k + 1).min(nl - 1);
        let ending = p >= (nl - 1) as f32;
        self.layer = k;
        ctx.ws.tick("live_gnn", None, Some(k), self.pinned.is_none() && frozen.is_none());
        self.clock_rev = ctx.ws.clock.rev;
        let (gr, side) = stage.take_left(stage.w * 0.72);
        let offset = sh.offset;
        let pc_a = &run.layers[k].pc;
        let pc_b = &run.layers[to_layer].pc;
        let colour_at = |i: usize| -> Color {
            let gi = offset + i;
            if ending {
                let fin = smooth((p - (nl - 1) as f32) / 0.5);
                let emb = disc_colour(pc_b[gi]);
                let cls = if run.task() == Task::Node { class_colour(run.pred[gi] as i64) } else { emb };
                emb.mix(cls, fin)
            } else {
                // Dimmed while the messages travel, so they stand out.
                let dim = 1.0 - 0.45 * (std::f32::consts::PI * f.clamp(0.0, 1.0)).sin();
                disc_colour(pc_a[gi]).mix(disc_colour(pc_b[gi]), smooth(f)).with_alpha(dim)
            }
        };
        // Edges from the cache; nodes and messages drawn over them every frame.
        let edges = lw.edges.clone();
        let none = |_: usize| Color::TRANSPARENT;
        let paint = Paint { pos: &self.pos, edges: &edges, node: &none, edge_w: None, focus: &[], selected: None, radius: 0.0, labels: None, nodes: false };
        let graph_r = gr.pad(0.0, 4.0, 0.0, 22.0);
        self.canvas.draw(ui, graph_r, &paint, self.generation, !settled);
        let xf = self.canvas.xf(graph_r, &self.pos);
        ui.canvas.push_clip(graph_r);
        let rad = if sh.graph.n > 1000 { 2.0 } else if sh.graph.n > 200 { 3.5 } else { 7.0 };
        for i in 0..sh.graph.n {
            let (x, y) = xf.to(self.pos[i]);
            if !graph_r.contains(x, y) {
                continue;
            }
            if rad <= 2.6 {
                ui.canvas.fill_rect(Rect::new(x - rad, y - rad, rad * 2.0, rad * 2.0), colour_at(i));
            } else {
                ui.canvas.fill_circle(x, y, rad, colour_at(i));
            }
        }
        if !ending && settled {
            let g = &sh.graph;
            for &e in &self.dots {
                let (a, b) = (g.src[e] as usize, g.dst[e] as usize);
                let (x0, y0) = xf.to(self.pos[a]);
                let (x1, y1) = xf.to(self.pos[b]);
                // A short streak: where the message is, and a little behind it.
                let q = smooth(f * 1.15);
                let q0 = (q - 0.18).max(0.0);
                let (hx, hy) = (x0 + (x1 - x0) * q, y0 + (y1 - y0) * q);
                ui.canvas.line(x0 + (x1 - x0) * q0, y0 + (y1 - y0) * q0, hx, hy, 1.4, c(INK).with_alpha(0.55));
                ui.canvas.fill_rect(Rect::new(hx - 1.5, hy - 1.5, 3.0, 3.0), c(GOLD));
            }
        }
        ui.canvas.pop_clip();
        let foot = Rect::new(gr.x, gr.bottom() - 16.0, gr.w, 16.0);
        if ending && run.task() == Task::Node {
            legend(ui, foot, &run.class_names);
        } else {
            ui.label(foot, &tr("colour = direction of each node's vector (2-D projection); gold dots = messages"), 9.0, Font::Mono, c(MUTED));
        }
        // Side: where the replay is, layer by layer.
        let s = side.pad(12.0, 4.0, 0.0, 0.0);
        ui.label(Rect::new(s.x, s.y, s.w, 16.0), &tr("LAYER BY LAYER"), 10.0, Font::Bold, c(INK));
        for (j, l) in run.layers.iter().enumerate() {
            let y = s.y + 24.0 + j as f32 * 40.0;
            let now = j == k && !ending || (ending && j == nl - 1) || (j == to_layer && !ending && f > 0.5);
            ui.canvas.fill_round_rect(Rect::new(s.x, y, s.w, 34.0), 5.0, c(INK).with_alpha(if now { 0.10 } else { 0.03 }));
            ui.label(Rect::new(s.x + 8.0, y + 3.0, s.w - 16.0, 14.0), &l.title, 10.0, Font::Bold, c(if now { GOLD } else { INK }));
            ui.label(Rect::new(s.x + 8.0, y + 18.0, s.w - 16.0, 14.0), &trf("{} numbers per node · similarity {}", &[&l.width, &format!("{:.2}", l.similarity)]), 9.0, Font::Mono, c(MUTED));
        }
        let y = s.y + 30.0 + nl as f32 * 40.0;
        let msg = if !settled {
            trf("laying out the graph… {}", &[&lw.iteration()])
        } else if ending {
            match run.accuracy {
                Some((a, tt)) => trf("predictions: {}% right on the test nodes", &[&format!("{:.1}", a as f32 * 100.0 / tt.max(1) as f32)]),
                None => tr("predictions"),
            }
        } else {
            trf("messages along {} edges into every node", &[&sh.graph.edges()])
        };
        ui.label(Rect::new(s.x, y, s.w, 30.0), &msg, 10.0, Font::Mono, c(MUTED));
        if frozen.is_none() {
            ui.state.animating = true;
        }
    }
}

// The headset scene (6k round two): the graph's real nodes and edges (layout from the view),
// lifted per message-passing layer by the layer's 2-D projection, coloured by prediction.
impl LiveGnn {
    pub fn xr_scene(&self, model: &str) -> Option<crate::xr::scene::Scene> {
        use crate::xr::halls::{graph, GraphFloor, GraphHall};
        let r = self.job.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())?;
        let sh = shown(r, self.molecule);
        let (g, key) = (&sh.graph, &sh.key);
        // The places as they are now: a window in the background, or none at all, draws no frame
        // that would fetch them. Until there are any, the nodes stand where the first layer puts them.
        let mut pos = Vec::new();
        if let Some(l) = self.layout.as_ref().filter(|l| l.key == *key) {
            l.positions(&mut pos, u64::MAX);
        }
        if pos.len() < 2 && g.n <= 1000 {
            // A window that draws nothing never starts them: a small graph is settled here, once.
            let mut kept = self.ground.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0 != *key || kept.1.len() != g.n {
                let mut l = Layout::new(g.n, &g.src, &g.dst, &g.batch, 0);
                for _ in 0..200 {
                    if l.step() < 1e-3 {
                        break;
                    }
                }
                *kept = (key.clone(), l.pos.clone());
            }
            pos.clone_from(&kept.1);
        }
        if pos.len() < 2 {
            pos = r.layers.first().and_then(|l| l.pc.get(sh.offset..sh.offset + g.n)).filter(|p| p.len() > 1).map(<[_]>::to_vec).unwrap_or_else(|| {
                (0..g.n).map(|i| (i as f32 * 2.4).sin_cos()).zip(0..g.n).map(|((s, c), i)| [c, s].map(|v| v * (i as f32 + 0.5).sqrt())).collect()
            });
        }
        if r.task() == Task::Graph {
            // One molecule: its atoms are the colours, and the answer is about all of it.
            let k = self.molecule.min(r.data.graph_count().saturating_sub(1));
            let atoms = ["C", "N", "O", "F", "I", "Cl", "Br"];
            let kinds = if g.f == atoms.len() { atoms.iter().map(|a| a.to_string()).collect() } else { (0..g.f.clamp(1, 32)).map(|i| i.to_string()).collect::<Vec<_>>() };
            let kind = |i: usize| g.row(i).iter().take(kinds.len()).enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |b| b.0);
            let pred: Vec<usize> = (0..g.n).map(kind).collect();
            let answer = r.pred.get(k).map(|&c| format!(" · {} {:.0}%", r.class_names.get(c).cloned().unwrap_or_else(|| c.to_string()), r.conf.get(k).copied().unwrap_or(0.0) * 100.0)).unwrap_or_default();
            return Some(graph(&GraphHall {
                model: model.into(),
                dataset: format!("{} {}{answer}", g_title(r), k + 1),
                nodes: g.n,
                pos,
                src: g.src.clone(),
                dst: g.dst.clone(),
                classes: kinds.len(),
                probs: pred.iter().flat_map(|&p| (0..kinds.len()).map(move |c| f32::from(c == p))).collect(),
                conf: vec![1.0; g.n],
                truth: Vec::new(),
                pred,
                class_names: kinds,
                floors: r.layers.iter().map(|l| GraphFloor { title: l.title.clone(), width: l.width, pc: l.pc.get(sh.offset..sh.offset + g.n).map(<[_]>::to_vec).unwrap_or_default(), similarity: l.similarity }).collect(),
                chosen: self.layer,
                accuracy: r.accuracy,
            }));
        }
        Some(graph(&GraphHall {
            model: model.into(),
            dataset: g_title(r),
            nodes: g.n,
            pos,
            src: g.src.clone(),
            dst: g.dst.clone(),
            classes: r.classes,
            class_names: r.class_names.clone(),
            pred: r.pred.clone(),
            conf: r.conf.clone(),
            truth: g.y.clone(),
            probs: r.probs.clone(),
            floors: r.layers.iter().map(|l| GraphFloor { title: l.title.clone(), width: l.width, pc: l.pc.clone(), similarity: l.similarity }).collect(),
            chosen: self.layer,
            accuracy: r.accuracy,
        }))
    }
}

fn g_title(r: &super::graph_core::GraphRun) -> String {
    r.dataset.clone()
}
