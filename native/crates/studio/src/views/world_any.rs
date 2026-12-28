//! The 3-D world of every model that is not a language model: what it reads → every layer, with
//! the numbers it really handed on for this input → its answer. One run fills all of it
//! (`modeldive_engine::inner`), so a picture network, a voice, a forecaster and a game player are
//! walked through the same way, on the screen and in a headset.

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::inner::{self, Heard};
use modeldive_engine::rely::{Ask as Run, Picture, Shown};
use modeldive_ui::Theme;

use super::f3d::{mix, rgb, short};
use super::mindbreaker::run::{self, Body, Question, Reading, Touch};
use super::relies_input::{self as input, Ask, Field, Held};
use crate::jobs::Progress;
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::util::percent;
use crate::xr::scene::{Cell, Edge, Node, Pick, Scene};

/// The stops on the way.
pub const STOPS: [&str; 3] = [mark("What it reads"), mark("Layers"), mark("Its answer")];
/// Pages the doors at the end lead to, where the open model has them.
pub const DOORS: [&str; 8] = ["Live", "Live network", "What it relies on", "Mindbreaker", "Architecture map", "Tensors", "Health", "Benchmark"];
/// Walls of the gallery at most; a larger model shows ones spread over all of it.
const WALLS: usize = 48;
/// The way between two walls of one side, and where the first stands.
const STEP: f32 = 0.86;
const START: f32 = -1.7;
/// How high the entrance is: what is wider than the way hangs over it, and one walks in under it.
const GATE: f32 = 0.6;
/// How high each layer's strength hangs over the way, like a lamp: whoever walks passes under it.
const OVER: f32 = 0.64;

/// One layer as it was during the run.
pub struct Floor {
    /// Its number among the layers that hand something on.
    pub at: usize,
    pub name: String,
    pub heard: Heard,
}

/// One run of a model, from what it read to what it said.
pub struct Way {
    pub shown: Option<Shown>,
    pub places: Vec<[f32; 2]>,
    pub node_names: Vec<String>,
    pub names: Vec<String>,
    pub reading: Reading,
    pub floors: Vec<Floor>,
    /// How many layers there are, those not shown included.
    pub layers: usize,
}

/// The input a kind takes, the hint of a second one, and what the numbers of its examples count.
pub fn fields(b: &Body) -> (Field, Option<&'static str>, Option<&'static str>) {
    match b {
        Body::Any(h) => input::fields(h),
        _ => (Field::Text, None, None),
    }
}

/// Run the model once and keep what every layer handed on.
pub fn walk(b: &Body, q: &Question, p: &Progress) -> Result<Way, String> {
    let quiet = Progress::default();
    let mut names: Vec<String> = Vec::new();
    p.set(0.1, tr("Running the model"));
    let (shown, places, node_names, reading, heard) = match b {
        Body::Any(h) => {
            let started = std::time::Instant::now();
            let ask = Ask { input: q.text.clone(), other: q.other.clone(), which: q.which.unwrap_or(usize::MAX), ..Ask::default() };
            let r = input::prepare(h, &ask, &quiet)?;
            p.set(0.6, tr("Listening to every layer"));
            let all = vec![true; r.bench.n()];
            let (ran, heard) = inner::listening(|| (r.bench.subject.run)(Run::Keep(&all)));
            ran.map_err(|e| e.to_string())?;
            let mut said = run::said(&r);
            said.seconds = started.elapsed().as_secs_f64();
            // Every number of a short row has a name of its own.
            if let Shown::Numbers(v) = &r.shown {
                if r.bench.subject.parts.len() == v.len() {
                    names = r.bench.subject.parts.iter().map(|p| super::relies_draw::part_name(p, r.rate)).collect();
                }
            }
            if let Held::Net(n) = h {
                if !n.feature_names.is_empty() {
                    names = n.feature_names.clone();
                }
            }
            (Some(r.shown), r.places, r.node_names, said, heard)
        }
        _ => {
            let (r, heard) = inner::listening(|| run::read(b, q, &Touch::default(), &None, p, &|_| !p.cancelled()));
            let words = q.text.split_whitespace().map(str::to_string).collect();
            (Some(Shown::Words(words)), Vec::new(), Vec::new(), r?, heard)
        }
    };
    let (floors, layers) = floors(b, heard);
    if floors.is_empty() {
        return Err(tr("This model has no layers inside to walk through: it goes from its input to its answer in one step."));
    }
    Ok(Way { shown, places, node_names, names, reading, floors, layers })
}

/// The layers worth a wall, with names. In a network the steps that only change the shape of what
/// they are given are left out.
fn floors(b: &Body, heard: Vec<Heard>) -> (Vec<Floor>, usize) {
    let net = match b {
        Body::Any(Held::Net(n)) => Some(n),
        _ => None,
    };
    let still = |op: &str| matches!(op, "Reshape" | "Flatten" | "Identity" | "Squeeze" | "Unsqueeze" | "Cast" | "Transpose" | "Dropout" | "Shape" | "Constant" | "Gather" | "Slice" | "Concat" | "Split" | "Expand");
    let mut v: Vec<Floor> = Vec::new();
    for (i, h) in heard.into_iter().enumerate() {
        if h.rows == 0 || h.mean.is_empty() || h.mean.iter().any(|x| !x.is_finite()) {
            continue;
        }
        let name = match net {
            Some(n) => match n.nodes.get(i) {
                Some(node) if !still(&node.op) => crate::xr::net_scene::title(&node.op),
                _ => continue,
            },
            None => trf("Layer {}", &[&(v.len() + 1)]),
        };
        v.push(Floor { at: i, name, heard: h });
    }
    let all = v.len();
    if all > WALLS {
        let mut keep = vec![false; all];
        (0..WALLS).for_each(|k| keep[k * (all - 1) / (WALLS - 1)] = true);
        let mut i = 0;
        v.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
    (v, all)
}

/// Mean of every run of neighbours, so that a long list fits in `n` places.
fn pool(v: &[f32], n: usize) -> Vec<f32> {
    if v.len() <= n {
        return v.to_vec();
    }
    (0..n).map(|i| {
        let (a, b) = (i * v.len() / n, ((i + 1) * v.len() / n).max(i * v.len() / n + 1));
        // The strongest of them, so that one loud number is not lost among quiet ones.
        v[a..b].iter().copied().fold(0.0, |m: f32, x| if x.abs() > m.abs() { x } else { m })
    }).collect()
}

fn top(v: &[f32]) -> f32 {
    v.iter().fold(1e-9, |m, x| m.max(x.abs()))
}

/// A picture as a standing mosaic: every tile has the colour of its place, light ones stand out.
fn mosaic(id: &str, kind: &'static str, p: [f32; 3], high: f32, pic: &Picture, back: [u8; 3]) -> Node {
    let (w, h) = (pic.w.max(1), pic.h.max(1));
    let most = 26usize;
    let k = (w.max(h) as f32 / most as f32).max(1.0);
    let (nx, ny) = (((w as f32 / k) as usize).max(1), ((h as f32 / k) as usize).max(1));
    let size = high / ny.max(nx) as f32;
    let mut cells = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let (x0, x1) = (i * w / nx, ((i + 1) * w / nx).max(i * w / nx + 1));
            let (y0, y1) = (j * h / ny, ((j + 1) * h / ny).max(j * h / ny + 1));
            let (mut s, mut n) = ([0u32; 3], 0);
            for y in (y0..y1).step_by(((y1 - y0) / 4).max(1)) {
                for x in (x0..x1).step_by(((x1 - x0) / 4).max(1)) {
                    let c = pic.px.get(y * w + x).copied().unwrap_or(0).to_le_bytes();
                    (0..3).for_each(|i| s[i] += u32::from(c[i]));
                    n += 1;
                }
            }
            let c = s.map(|v| (v / n.max(1)) as u8);
            let light = c.iter().map(|v| f32::from(*v)).sum::<f32>() / 765.0;
            let deep = 0.004 + 0.02 * light;
            cells.push(Cell { d: [(i as f32 - (nx as f32 - 1.0) / 2.0) * size, ((ny as f32 - 1.0) / 2.0 - j as f32) * size, 0.008 + deep], h: [size * 0.46, size * 0.46, deep], c });
        }
    }
    let mut n = Node::cube(id, kind, p, [nx as f32 * size / 2.0 + 0.015, ny as f32 * size / 2.0 + 0.015, 0.008], back);
    n.cells = cells;
    n
}

/// Numbers side by side as standing bars, over and under a line.
fn bars(id: &str, kind: &'static str, p: [f32; 3], wide: f32, high: f32, v: &[f32], th: &Theme) -> Node {
    let v = pool(v, 96);
    let m = top(&v);
    let step = wide / v.len().max(1) as f32;
    let mut n = Node::cube(id, kind, p, [wide / 2.0 + 0.01, 0.004, 0.02], rgb(th.axis));
    n.cells = v.iter().enumerate().map(|(i, x)| {
        let h = (x.abs() / m * high / 2.0).max(0.002);
        Cell { d: [(i as f32 - (v.len() as f32 - 1.0) / 2.0) * step, h * x.signum(), 0.0], h: [step * 0.4, h, 0.012], c: rgb(th.diverging(x / m)) }
    }).collect();
    n.values = v;
    n
}

/// A layer's wall: one brick for every feature (or a few beside each other), as deep and as strong
/// in colour as what it handed on. It stands along the way, its face to whoever walks by.
fn wall(f: &Floor, k: usize, side: f32, z: f32, th: &Theme) -> Node {
    let v = pool(&f.heard.mean, 240);
    let m = top(&v);
    let cols = ((v.len() as f32 * 1.5).sqrt().ceil() as usize).max(1);
    let rows = v.len().div_ceil(cols);
    let pitch = (0.72 / cols as f32).min(0.5 / rows as f32).min(0.09);
    let (w, h) = (cols as f32 * pitch, rows as f32 * pitch);
    let mut n = Node::cube(format!("W{k}"), "layer", [side * 0.62, h / 2.0 + 0.09, z], [0.01, h / 2.0 + 0.02, w / 2.0 + 0.02], mix(th.axis, th.page, 0.35)).pick(Pick { layer: Some(k), ..Default::default() });
    // On both faces: whoever comes round it finds the same numbers, not a bare board.
    n.cells = [1.0f32, -1.0].iter().flat_map(|face| v.iter().enumerate().map(move |(i, x)| (*face, i, x))).map(|(face, i, x)| {
        let (r, c) = (i / cols, i % cols);
        let deep = 0.003 + 0.045 * x.abs() / m;
        Cell { d: [-side * face * (0.01 + deep), ((rows as f32 - 1.0) / 2.0 - r as f32) * pitch, (c as f32 - (cols as f32 - 1.0) / 2.0) * pitch], h: [deep, pitch * 0.42, pitch * 0.42], c: rgb(th.diverging(x / m)) }
    }).collect();
    n.values = v;
    n
}

/// What a wall says when it is pointed at.
fn story(w: &Way, k: usize) -> String {
    let f = &w.floors[k];
    let h = &f.heard;
    let best = h.mean.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map_or(0, |x| x.0);
    let quiet = h.mean.iter().filter(|v| v.abs() < top(&h.mean) * 0.01).count();
    let mut s = trf("{}: {} features at {} places", &[&f.name, &h.mean.len(), &h.rows]);
    s.push_str(&format!("\n{}", trf("Strongest: number {} ({}). Nearly silent: {}", &[&(best + 1), &crate::util::ltr(format!("{:.3}", h.mean[best])), &percent(quiet as f32 / h.mean.len().max(1) as f32)])));
    if let Some(b) = k.checked_sub(1).map(|b| &w.floors[b].heard).filter(|b| b.mean.len() == h.mean.len()) {
        s.push_str(&format!("\n{}", trf("{} like the layer before it", &[&percent(modeldive_engine::encoder::cosine(&b.mean, &h.mean).max(0.0))])));
    }
    s
}

/// Where the gallery ends and the answer begins.
fn end(floors: usize) -> f32 {
    START - (floors.saturating_sub(1)) as f32 * STEP / 2.0 - 1.3
}

/// Where to stand for a stop, and the point to look at. The first stands above the entrance, from
/// where the whole way can be seen; the others stand in it.
pub fn stand(w: &Way, stop: usize) -> ([f32; 3], [f32; 3]) {
    let e = end(w.floors.len());
    match stop {
        0 => {
            let long = (-e).min(9.0);
            ([0.5 + 0.12 * long, 1.35 + 0.14 * long, 1.55 + 0.05 * long], [0.0, 0.25, -0.42 * long])
        }
        1 => ([0.0, 0.62, START + 0.95], [0.0, 0.42, START - 1.0]),
        _ => ([0.35, 0.95, e + 1.75], [0.0, 0.38, e]),
    }
}

/// A standing gauge: bricks on a rod, as many of them as the share `v` of the highest one.
fn gauge(id: String, kind: &'static str, p: [f32; 2], half: f32, high: f32, v: f32, lit: [u8; 3], back: [u8; 3]) -> Node {
    const BRICKS: usize = 12;
    let step = high / BRICKS as f32;
    let on = ((v.abs().clamp(0.0, 1.0) * BRICKS as f32).round() as usize).max(usize::from(v != 0.0));
    let mut n = Node::cube(id, kind, [p[0], high / 2.0 + 0.02, p[1]], [half * 0.16, high / 2.0, half * 0.16], back);
    n.cells = (0..on).map(|k| {
        let c = [0, 1, 2].map(|i| (f32::from(lit[i]) * (0.62 + 0.38 * (k + 1) as f32 / on as f32)) as u8);
        Cell { d: [0.0, (k as f32 + 0.5) * step - high / 2.0, 0.0], h: [half, step * 0.4, half], c }
    }).collect();
    n
}

/// The floor of the way: slabs from the entrance to the answer.
fn paving(to: f32, th: &Theme) -> Node {
    let (from, wide) = (0.35f32, 0.2f32);
    let long = from - to;
    let n = ((long / 0.24) as usize).clamp(4, 120);
    let step = long / n as f32;
    let mut p = Node::cube("path", "path", [0.0, -0.012, (from + to) / 2.0], [wide + 0.02, 0.004, long / 2.0], mix(th.axis, th.page, 0.75));
    p.cells = (0..n).map(|k| Cell { d: [0.0, 0.006, long / 2.0 - (k as f32 + 0.5) * step], h: [wide, 0.004, step * 0.44], c: mix(th.series, th.page, 0.5 - 0.3 * k as f32 / n as f32) }).collect();
    p
}

pub fn build(w: &Way, th: &Theme, doors: &[&'static str], source: &str, title: String) -> Scene {
    let (mut nodes, mut edges) = (Vec::new(), Vec::new());
    let sign = |name: &str, z: f32| Node::sphere(format!("sign:{name}"), "label", [-0.95, 0.95, z], 0.008, rgb(th.muted)).label(tr_dyn(name));
    let back = mix(th.axis, th.page, 0.4);
    nodes.push(paving(end(w.floors.len()) - 0.3, th));
    // ---- what it reads ----
    let mut inlets: Vec<String> = Vec::new();
    match &w.shown {
        // Beside the way, so that whoever comes in sees the picture and all that stands behind it.
        Some(Shown::Picture(p)) => {
            nodes.push(mosaic("in", "input", [-0.66, 0.42, 0.0], 0.66, p, back).info(w.reading.note.clone()));
            inlets.push("in".into());
        }
        Some(Shown::Series(v, channels)) => {
            let c = (*channels).max(1);
            // All of it over the entrance: the line goes under its middle as well.
            let tall = (0.6 / c.min(6) as f32).min(0.36);
            for ch in 0..c.min(6) {
                let one: Vec<f32> = v.iter().skip(ch).step_by(c).copied().collect();
                let id = format!("in{ch}");
                nodes.push(bars(&id, "input", [0.0, GATE + (ch as f32 + 0.5) * tall, 0.0], 1.7, tall, &one, th).info(w.reading.note.clone()));
                inlets.push(id);
            }
        }
        Some(Shown::Numbers(v)) => {
            let m = top(v);
            let n = v.len().min(40);
            for (i, value) in v.iter().take(n).enumerate() {
                let name = w.names.get(i).cloned().unwrap_or_else(|| trf("Number {}", &[&(i + 1)]));
                // Half of them on each side of the way.
                let step = (1.4 / n as f32).min(0.26);
                let x = (i as f32 - (n as f32 - 1.0) / 2.0) * step;
                let x = if n == 1 { -0.4 } else { x + 0.24 * if 2 * i < n { -1.0 } else { 1.0 } };
                let mut b = gauge(format!("in{i}"), "input", [x, 0.0], (step * 0.36).min(0.07), 0.55, value / m, rgb(th.diverging(value / m)), back).info(format!("{name}: {}", crate::util::ltr(format!("{value:.3}"))));
                if n <= 12 {
                    b.label = format!("{} · {}", short(&name, 18), crate::util::ltr(if value.abs() < 0.095 { format!("{value:.3}") } else { format!("{value:.2}") }));
                }
                nodes.push(b);
                inlets.push(format!("in{i}"));
            }
        }
        Some(Shown::Words(v)) => words(&mut nodes, &mut inlets, "in", "text", [GATE, 0.0], v, th),
        Some(Shown::Items(v)) => {
            let v: Vec<String> = v.iter().map(|i| trf("Item {}", &[i])).collect();
            words(&mut nodes, &mut inlets, "in", "text", [GATE, 0.0], &v, th);
        }
        Some(Shown::Graph { nodes: near, links, focus }) => {
            // The dots shown fill the frame over the entrance, whatever units their places are in.
            let raw = |i: usize| w.places.get(i).copied().unwrap_or([0.5, 0.5]);
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
            for q in near.iter().map(|i| raw(*i)) {
                for k in 0..2 {
                    (lo[k], hi[k]) = (lo[k].min(q[k]), hi[k].max(q[k]));
                }
            }
            let at = |i: usize| [0, 1].map(|k| if hi[k] - lo[k] > 1e-6 { (raw(i)[k] - lo[k]) / (hi[k] - lo[k]) } else { 0.5 });
            for (k, i) in near.iter().enumerate() {
                let q = at(*i);
                let here = *focus == Some(*i);
                let mut s = Node::sphere(format!("in{i}"), "input", [(q[0] - 0.5) * 1.7, GATE + 0.7 * (1.0 - q[1]), 0.0], if here { 0.045 } else { 0.022 }, if here { rgb(th.selection) } else { rgb(th.palette[k % 4]) });
                s.info = w.node_names.get(*i).cloned().unwrap_or_else(|| trf("Node {}", &[i]));
                if here {
                    s.label = s.info.clone();
                    inlets.push(s.id.clone());
                }
                nodes.push(s);
            }
            for (k, (a, b)) in links.iter().take(600).enumerate().filter(|(_, (a, b))| near.contains(a) && near.contains(b)) {
                edges.push(Edge::new(format!("g{k}"), format!("in{a}"), format!("in{b}"), 0.12, rgb(th.muted)));
            }
            if inlets.is_empty() {
                inlets.extend(near.iter().take(8).map(|i| format!("in{i}")));
            }
        }
        None => {}
    }
    // ---- the layers ----
    let loud = w.floors.iter().map(|f| f.heard.norms.iter().sum::<f32>() / f.heard.norms.len().max(1) as f32).collect::<Vec<_>>();
    let most = top(&loud);
    let many = w.floors.len();
    for (k, f) in w.floors.iter().enumerate() {
        let side = if k % 2 == 0 { -1.0 } else { 1.0 };
        let z = START - k as f32 * STEP / 2.0;
        let info = story(w, k);
        nodes.push(wall(f, k, side, z, th).label(format!("{} · {}", k + 1, f.name)).info(info.clone()));
        // The way through the middle: a bead as large as what flows there.
        let size = 0.022 + 0.05 * (loud[k] / most).sqrt();
        nodes.push(Node::sphere(format!("L{k}"), "layer", [0.0, OVER, z], size, rgb(th.sequential(0.25 + 0.7 * loud[k] / most))).pick(Pick { layer: Some(k), ..Default::default() }).info(info));
        edges.push(Edge::new(format!("w{k}"), format!("L{k}"), format!("W{k}"), 0.18, rgb(th.muted)).arc(0.04));
        if k > 0 {
            edges.push(Edge::new(format!("LL{k}"), format!("L{}", k - 1), format!("L{k}"), 0.35 + 0.65 * loud[k] / most, rgb(th.series)));
        }
        // How long the row is at each place of the input, on the floor before the wall.
        if f.heard.norms.len() > 1 {
            let v = pool(&f.heard.norms, 32);
            let m = top(&v);
            let step = 0.7 / v.len() as f32;
            let mut strip = Node::cube(format!("N{k}"), "places", [side * 0.4, 0.006, z], [0.03, 0.004, 0.36], back).pick(Pick { layer: Some(k), ..Default::default() }).info(trf("{}: how strong it is at each of {} places of the input", &[&f.name, &f.heard.norms.len()]));
            strip.cells = v.iter().enumerate().map(|(i, x)| Cell { d: [0.0, 0.006 + 0.05 * x / m, (i as f32 - (v.len() as f32 - 1.0) / 2.0) * step], h: [0.02, 0.002 + 0.05 * x / m, step * 0.38], c: rgb(th.sequential(0.2 + 0.75 * x / m)) }).collect();
            strip.values = v;
            nodes.push(strip);
        }
    }
    for (k, id) in inlets.iter().enumerate().take(24) {
        edges.push(Edge::new(format!("i{k}"), id.clone(), "L0", 0.3, rgb(th.series)).arc(0.05));
    }
    // ---- its answer ----
    let ze = end(many);
    let last = format!("L{}", many - 1);
    let r = &w.reading;
    let mut outlets: Vec<String> = Vec::new();
    if let Some(p) = &r.picture {
        nodes.push(mosaic("out", "output", [0.0, 0.55, ze], 0.9, p, back).label(tr("The picture it made")));
        outlets.push("out".into());
    } else if let Some((s, rate)) = &r.sound {
        nodes.push(bars("out", "output", [0.0, 0.5, ze], 1.8, 0.7, s, th).label(trf("{} seconds of sound", &[&format!("{:.1}", s.len() as f32 / (*rate).max(1) as f32)])));
        outlets.push("out".into());
    } else if !r.text.is_empty() {
        let v: Vec<String> = r.text.split_whitespace().take(40).map(str::to_string).collect();
        words(&mut nodes, &mut outlets, "out", "output", [0.12, ze], &v, th);
    } else if !r.says.is_empty() && !r.amount {
        // The best answers on steps, the highest in the middle.
        let m = r.says.iter().map(|s| s.1.abs()).fold(1e-9, f32::max);
        let order = [2usize, 0, 1, 3, 4];
        for (i, (name, v)) in r.says.iter().take(5).enumerate() {
            let x = (order.iter().position(|o| *o == i).unwrap_or(i) as f32 - 2.0) * 0.36;
            let c = if i == 0 { rgb(th.selection) } else { mix(th.series, th.page, 0.15 * i as f32) };
            let value = if (0.0..=1.0).contains(v) { percent(*v) } else { crate::util::ltr(format!("{v:.2}")) };
            nodes.push(gauge(format!("out{i}"), "output", [x, ze], 0.1, 0.56, v / m, c, back).label(format!("{} · {value}", short(name, 22))).info(format!("{name}: {value}")));
            outlets.push(format!("out{i}"));
        }
    } else {
        let v = if r.numbers.is_empty() { r.every.iter().map(|x| x.1).collect() } else { r.numbers.clone() };
        let name = match r.says.first() {
            Some((n, v)) if r.says.len() == 1 => format!("{n}: {}", crate::util::ltr(format!("{v:.3}"))),
            _ => trf("{} numbers", &[&v.len()]),
        };
        nodes.push(bars("out", "output", [0.0, 0.45, ze], 1.7, 0.7, &v, th).label(name.clone()).info(name));
        outlets.push("out".into());
    }
    for (k, id) in outlets.iter().enumerate().take(24) {
        edges.push(Edge::new(format!("o{k}"), last.clone(), id.clone(), 0.5, rgb(th.selection)).arc(0.08));
    }
    // ---- signs and doors ----
    nodes.push(sign(STOPS[0], 0.0));
    nodes.push(sign(STOPS[1], START + 0.45));
    nodes.push(sign(STOPS[2], ze));
    let n = doors.len();
    for (i, room) in doors.iter().enumerate() {
        nodes.push(super::world3d::portal(&format!("wing:{room}"), [(i as f32 - (n as f32 - 1.0) / 2.0) * 0.34, 0.3, ze - 1.1], room, rgb(th.palette[6])));
    }
    Scene { source: source.into(), style: "world".into(), title, family: "way".into(), nodes, edges, timeline: None }
}

/// Words as tiles in rows, read from the left; `at`: the height of the lowest row, and how far in.
fn words(nodes: &mut Vec<Node>, ids: &mut Vec<String>, id: &str, kind: &'static str, at: [f32; 2], v: &[String], th: &Theme) {
    let per = 8usize;
    let shown = v.len().min(64);
    let rows = shown.div_ceil(per).max(1);
    for (i, word) in v.iter().take(shown).enumerate() {
        let (r, c) = (i / per, i % per);
        let here = if r + 1 == rows { shown - r * per } else { per };
        let x = (c as f32 - (here as f32 - 1.0) / 2.0) * 0.22;
        let y = at[0] + (rows - 1 - r) as f32 * 0.13;
        let n = format!("{id}{i}");
        let c = rgb(th.palette[(i * 5 + 1) % 8.min(th.palette.len())]);
        let mut tile = Node::cube(n.clone(), kind, [x, y, at[1]], [0.1, 0.045, 0.01], mix(th.palette[(i * 5 + 1) % 8.min(th.palette.len())], th.page, 0.45));
        // One brick for every letter.
        let letters = word.trim().chars().count().clamp(1, 16);
        let step = 0.184 / letters as f32;
        tile.cells = (0..letters).map(|k| Cell { d: [(k as f32 - (letters as f32 - 1.0) / 2.0) * step, 0.0, 0.018], h: [step * 0.42, 0.034, 0.01], c }).collect();
        nodes.push(tile.label(short(word.trim(), 14)).info(word.clone()).pick(Pick { token: Some(i), ..Default::default() }));
        ids.push(n);
    }
}

pub fn to_json(w: &Way) -> Json {
    obj! {
        "regions" => Json::Array(STOPS.iter().map(|r| Json::from(*r)).collect()),
        "answer" => w.reading.to_json(),
        "layers_in_all" => w.layers,
        "layers" => Json::Array(w.floors.iter().enumerate().map(|(k, f)| obj! {
            "layer" => k + 1, "name" => f.name.clone(), "features" => f.heard.mean.len(), "places" => f.heard.rows,
            "strongest_feature" => f.heard.mean.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map_or(0, |x| x.0 + 1),
            "mean_length" => f64::from(f.heard.norms.iter().sum::<f32>() / f.heard.norms.len().max(1) as f32)
        }).collect()),
    }
}

/// The same for a question that is sent off to run beside the page.
pub fn go(b: Body, q: Question, p: &Progress) -> Result<Arc<Way>, String> {
    walk(&b, &q, p).map(Arc::new)
}
