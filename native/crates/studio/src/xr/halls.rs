//! Round eight: the other families as places you stand in, not stacks you look at. Each builder
//! takes what its view measured (plain data, no view types) and lays out a scene in the shared
//! protocol, so the headset page and the desktop 3-D scene draw the same space.
//!
//! - `vision` — the nave: the picture stands at the entrance, every layer is a bay you walk
//!   through (the floor is the relief of where the class token looked, each head a window with
//!   its own attention map and a beam down to the patch it looked at most, the patch sizes a
//!   sheet overhead), the class token's path runs down the aisle to the classifier's pillars.
//! - `cnn` — the same nave for feature maps: a bay per operator, as wide as its map is, the
//!   strongest channels as windows, every channel's mean as a lantern.
//! - `audio` — the river: time runs along the walk; the sound is the river bed, every encoder
//!   layer a terrace of that layer's frame sizes above it, the query frames' attention arcs
//!   over it, the letters stand where they were heard and the words span them.
//! - `graph` — the lift: the graph on the ground, and every layer a floor above it where each
//!   node stands where that layer's features put it, joined to itself one floor down.
//!
//! Ids are the contract with the page: `IMG.r|g|b`, `S{i}` (stage floor), `S{i}.h{h}` (lantern),
//! `A{i}.{h}` (window), `pk{i}.{h}` (peak), `c{i}` (class token), `K{k}` (class pillar),
//! `L{l}` (layer), `fr{r}` (query frame), `w{i}` (letter), `W{k}` (word), `n{i}` (graph node),
//! `n{i}.{l}` (the node on floor l), `P.…` (panels: what the console reads).

use super::families::stats;
use super::scene::{tint, Edge, Node, Pick, Scene};
use crate::lang::{tr, trf};

/// Bays along the walk (−z): the gap for `n` stages.
fn bay(n: usize) -> f32 {
    (2.8 / n.max(1) as f32).clamp(0.1, 0.34)
}

/// One layer of a vision transformer.
#[derive(Clone, Debug, Default)]
pub struct VisionLayer {
    pub layer: usize,
    /// heads × patches: where the focus query looked.
    pub heads: Vec<f32>,
    /// Attention the query gave the extra tokens (class, registers), per head.
    pub to_prefix: Vec<f32>,
    /// Size of each patch's features after this layer.
    pub norms: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct VisionHall {
    pub source: String,
    pub model: String,
    pub grid: (usize, usize),
    /// The picture (width, height, ARGB).
    pub picture: Option<(usize, usize, Vec<u32>)>,
    pub layers: Vec<VisionLayer>,
    /// Top labels (name, probability), best first.
    pub classes: Vec<(String, f32)>,
    pub chosen: Option<usize>,
    pub head: Option<usize>,
    /// The query the attention belongs to ("class token" or a patch), already translated.
    pub query: String,
}

/// The picture as three value grids (≤ 64 × 64 each), which the page puts back together.
pub fn picture(nodes: &mut Vec<Node>, pic: &(usize, usize, Vec<u32>), at: [f32; 3], half: f32) {
    let (w, h, px) = (pic.0, pic.1, &pic.2);
    if w * h == 0 || px.len() < w * h {
        return;
    }
    let (gw, gh) = if w >= h { (64, (64 * h / w).max(1)) } else { ((64 * w / h).max(1), 64) };
    let aspect = gw as f32 / gh as f32;
    let (hw, hh) = if aspect >= 1.0 { (half, half / aspect) } else { (half * aspect, half) };
    for (c, shift) in [("r", 16u32), ("g", 8), ("b", 0)] {
        let mut v = Vec::with_capacity(gw * gh);
        for y in 0..gh {
            for x in 0..gw {
                // Block mean of the source pixels under this cell.
                let (x0, x1) = (x * w / gw, ((x + 1) * w / gw).max(x * w / gw + 1).min(w));
                let (y0, y1) = (y * h / gh, ((y + 1) * h / gh).max(y * h / gh + 1).min(h));
                let mut s = 0u32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        s += (px[yy * w + xx] >> shift) & 255;
                    }
                }
                v.push(s as f32 / (255.0 * ((x1 - x0) * (y1 - y0)).max(1) as f32));
            }
        }
        let mut n = Node::panel(format!("IMG.{c}"), at, hw * 2.0, hh * 2.0).heat(gh, gw, &v);
        if c == "r" {
            n = n.label(tr("Input picture")).info(format!("{w} × {h}"));
        }
        nodes.push(n);
    }
}

fn window_at(k: usize, n: usize, z: f32, dz: f32) -> ([f32; 3], f32) {
    // Windows stand left and right of the aisle, in up to three rows; the more heads, the smaller.
    let per_side = n.div_ceil(2).max(1);
    let rows = per_side.div_ceil(4).clamp(1, 3);
    let cols = per_side.div_ceil(rows);
    let side = if k.is_multiple_of(2) { -1.0 } else { 1.0 };
    let j = k / 2;
    let (row, col) = (j / cols, j % cols);
    let s = (dz * 0.8 / cols as f32).min(0.11);
    ([side * (0.36 + row as f32 * 0.02), 0.3 + row as f32 * (s * 2.0 + 0.03), z + (col as f32 - (cols as f32 - 1.0) / 2.0) * (dz / cols as f32)], s)
}

pub fn vision(h: &VisionHall) -> Scene {
    let (gh, gw) = h.grid;
    let np = (gh * gw).max(1);
    let n = h.layers.len();
    let dz = bay(n);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    if let Some(p) = &h.picture {
        picture(&mut nodes, p, [0.0, 0.42, 0.34], 0.3);
    }
    let floor = 0.26f32;
    let aspect = gw as f32 / gh.max(1) as f32;
    let (fx, fz) = if aspect >= 1.0 { (floor, (floor / aspect).min(dz * 0.42)) } else { (floor * aspect, floor.min(dz * 0.42)) };
    let mut headmap = Vec::new();
    let mut hn_max = 0;
    for (i, l) in h.layers.iter().enumerate() {
        let hn = l.heads.len() / np;
        hn_max = hn_max.max(hn);
        let z = -(i as f32 + 0.5) * dz;
        let lit = h.chosen == Some(l.layer);
        let mean: Vec<f32> = (0..np).map(|p| (0..hn).map(|k| l.heads[k * np + p]).sum::<f32>() / hn.max(1) as f32).collect();
        let pick = Pick { layer: Some(l.layer), ..Default::default() };
        nodes.push(
            Node::cube(format!("S{i}"), "terrain", [0.0, 0.05, z], [fx, 0.05, fz], if lit { [255, 176, 64] } else { tint(i as f32 / n.max(1) as f32) })
                .label(format!("L{}", l.layer))
                .heat(gh, gw, &mean)
                .pick(pick.clone())
                .info(format!("{} · {hn} {} · {} · {} {}", h.query, tr("heads"), stats(&mean), tr("patch sizes"), stats(&l.norms))),
        );
        // The arch you walk under: the layer itself.
        nodes.push(Node::cube(format!("L{}", l.layer), "layer", [0.0, 0.62, z], [0.5, 0.008, dz * 0.04], if lit { [255, 176, 64] } else { tint(i as f32 / n.max(1) as f32) }).pick(pick.clone()).alpha(if lit { 1.0 } else { 0.7 }).info(format!("{} {}", tr("layer"), l.layer)));
        if l.norms.len() == np {
            nodes.push(Node::cube(format!("N{i}"), "field", [0.0, 0.56, z], [fx, 0.03, fz], [120, 180, 255]).heat(gh, gw, &l.norms).pick(pick.clone()).info(format!("{} L{} · {}", tr("Patch sizes"), l.layer, stats(&l.norms))));
        }
        let top = (0..hn).map(|k| l.heads[k * np..(k + 1) * np].iter().cloned().fold(0.0, f32::max)).fold(1e-9, f32::max);
        for k in 0..hn.min(super::families::MAX_HEADS) {
            let map = &l.heads[k * np..(k + 1) * np];
            let (best, peak) = map.iter().enumerate().fold((0, 0f32), |a, (j, v)| if *v > a.1 { (j, *v) } else { a });
            headmap.push(peak);
            let (at, s) = window_at(k, hn, z, dz);
            let hp = Pick { layer: Some(l.layer), head: Some(k), ..Default::default() };
            let on = lit && h.head == Some(k);
            let prefix = l.to_prefix.get(k).copied().unwrap_or(0.0);
            nodes.push(Node::panel(format!("A{i}.{k}"), at, s * 2.0, s * 2.0).label(format!("L{} H{k}", l.layer)).heat(gh, gw, map).pick(hp.clone()).info(format!("{} {:.0}% · {} {:.0}% · {}", tr("strongest patch"), peak * 100.0, tr("to the extra tokens"), prefix * 100.0, stats(map))));
            let v = (peak / top).clamp(0.0, 1.0);
            let mut lantern = Node::sphere(format!("S{i}.h{k}"), "head", [at[0], at[1] + s + 0.02, at[2]], 0.006 + 0.01 * v, if on { [255, 176, 64] } else { [(80.0 + 175.0 * v) as u8, 170, (255.0 - 120.0 * v) as u8] }).pick(hp.clone()).label(format!("L{} H{k}", l.layer)).info(format!("{:.3}", peak));
            lantern.values = vec![v];
            nodes.push(lantern);
            // Where this head looked most: a peak on the floor and a beam up to its lantern.
            let (pr, pc) = (best / gw.max(1), best % gw.max(1));
            let px = -fx + (pc as f32 + 0.5) / gw as f32 * 2.0 * fx;
            let pz = z - fz + (pr as f32 + 0.5) / gh as f32 * 2.0 * fz;
            nodes.push(Node::sphere(format!("pk{i}.{k}"), "peak", [px, 0.1 + 0.1 * v, pz], 0.004 + 0.004 * v, [255, 200, 110]).pick(hp).info(format!("{} {pr},{pc} · {:.0}%", tr("patch"), peak * 100.0)));
            if peak >= 0.02 {
                edges.push(Edge::new(format!("hb{i}.{k}"), format!("pk{i}.{k}"), format!("S{i}.h{k}"), v, [255, 200, 110]));
            }
        }
        // The class token after this layer, down the aisle; its size is what the query still
        // gives the extra tokens (itself).
        let own = if l.to_prefix.is_empty() { 0.5 } else { l.to_prefix.iter().sum::<f32>() / l.to_prefix.len() as f32 };
        nodes.push(Node::sphere(format!("c{i}"), "stream", [0.0, 0.3, z], 0.01 + 0.012 * own.clamp(0.0, 1.0), [255, 190, 90]).pick(pick).info(format!("{} · L{} · {} {:.0}%", h.query, l.layer, tr("to the extra tokens"), own * 100.0)));
        if i > 0 {
            edges.push(Edge::new(format!("cs{i}"), format!("c{}", i - 1), format!("c{i}"), 0.7, [255, 190, 90]));
        }
    }
    // The classifier at the far end: a pillar per label, as tall as it is likely.
    let zk = -(n as f32 + 0.6) * dz;
    let kn = h.classes.len().min(8);
    for (k, (name, p)) in h.classes.iter().take(kn).enumerate() {
        let x = (k as f32 - (kn as f32 - 1.0) / 2.0) * 0.11;
        let hh = 0.02 + 0.3 * p.clamp(0.0, 1.0);
        let mut pillar = Node::cube(format!("K{k}"), "logit", [x, hh, zk], [0.035, hh, 0.035], if k == 0 { [255, 176, 64] } else { [120, 170, 230] }).label(format!("{} {:.0}%", name.chars().take(20).collect::<String>(), p * 100.0)).info(format!("{name} · {:.2}%", p * 100.0));
        pillar.values = vec![*p];
        nodes.push(pillar);
        if n > 0 {
            edges.push(Edge::new(format!("ck{k}"), format!("c{}", n - 1), format!("K{k}"), p.clamp(0.05, 1.0), [255, 190, 90]).arc(0.05));
        }
    }
    if !h.classes.is_empty() {
        nodes.push(Node::panel("P.classes", [0.75, 0.5, zk], 0.36, 0.2).label(tr("Top labels")).bars(&h.classes.iter().map(|c| c.1).collect::<Vec<_>>()).info(h.classes.iter().map(|(n, p)| format!("{n} {:.1}%", p * 100.0)).collect::<Vec<_>>().join(" · ")));
    }
    if hn_max > 0 && headmap.len() == n * hn_max {
        nodes.push(Node::panel("P.heads", [0.75, 0.75, -dz], 0.36, 0.24).label(tr("Heads: strongest look")).heat(n, hn_max, &headmap).info(stats(&headmap)));
    }
    let title = match h.classes.first() {
        Some((c, p)) => format!("{} — {c} {:.0}%", h.model, p * 100.0),
        None => h.model.clone(),
    };
    Scene { source: h.source.clone(), style: "nave".into(), title, family: "vision".into(), nodes, edges, timeline: None }
}

/// One operator's output in a convolutional network.
#[derive(Clone, Debug, Default)]
pub struct CnnStage {
    pub index: usize,
    pub label: String,
    pub info: String,
    /// (channels, height, width) when the output is a feature map.
    pub chw: Option<(usize, usize, usize)>,
    /// The whole output as one picture.
    pub thumb: (usize, usize, Vec<f32>),
    /// The strongest channels: (channel, map of `map_hw`).
    pub maps: Vec<(usize, Vec<f32>)>,
    pub map_hw: (usize, usize),
    pub channel_means: Vec<f32>,
    pub zeros: f32,
    pub seconds: f64,
}

pub fn cnn(source: &str, model: &str, stages: &[CnnStage], total: usize, chosen: Option<usize>, classes: &[(String, f32)]) -> Scene {
    let n = stages.len().min(super::families::MAX_LAYERS);
    let dz = bay(n);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let widest = stages.iter().filter_map(|s| s.chw.map(|c| c.2.max(c.1))).max().unwrap_or(1).max(1) as f32;
    let mut zero = Vec::new();
    let mut ms = Vec::new();
    for (i, s) in stages.iter().take(n).enumerate() {
        let z = -(i as f32 + 0.5) * dz;
        let lit = chosen == Some(i);
        let pick = Pick { layer: Some(s.index), ..Default::default() };
        // As wide as the map really is beside the widest one (a square root keeps small maps walkable).
        let rel = s.chw.map(|c| (c.2.max(c.1) as f32 / widest).sqrt()).unwrap_or(0.35).clamp(0.2, 1.0);
        let (rows, cols, vals) = match s.maps.first() {
            Some((_, m)) if s.map_hw.0 * s.map_hw.1 > 0 && m.len() >= s.map_hw.0 * s.map_hw.1 => (s.map_hw.0, s.map_hw.1, m.as_slice()),
            _ => (s.thumb.0, s.thumb.1, s.thumb.2.as_slice()),
        };
        let fx = 0.28 * rel;
        let fz = (0.28 * rel).min(dz * 0.42);
        let mut floor = Node::cube(format!("S{i}"), "terrain", [0.0, 0.04, z], [fx, 0.04, fz], if lit { [255, 176, 64] } else { tint(i as f32 / n.max(1) as f32) }).label(s.label.clone()).pick(pick.clone()).info(s.info.clone());
        if rows * cols > 0 && vals.len() >= rows * cols {
            floor = floor.heat(rows, cols, vals);
        }
        nodes.push(floor);
        if i > 0 {
            edges.push(Edge::new(format!("f{i}"), format!("S{}", i - 1), format!("S{i}"), 0.3, [140, 150, 170]));
        }
        // The strongest channels as windows left and right.
        let wn = s.maps.len().min(8);
        if s.map_hw.0 * s.map_hw.1 > 0 {
            for (k, (ch, m)) in s.maps.iter().take(wn).enumerate() {
                if m.len() < s.map_hw.0 * s.map_hw.1 {
                    continue;
                }
                let (at, sz) = window_at(k, wn, z, dz);
                nodes.push(Node::panel(format!("C{i}.{ch}"), at, sz * 2.0, sz * 2.0).label(format!("{} · ch {ch}", s.label.chars().take(14).collect::<String>())).heat(s.map_hw.0, s.map_hw.1, m).pick(Pick { layer: Some(s.index), unit: Some(*ch), ..Default::default() }).info(stats(m)));
            }
        }
        // Every channel's mean as a lantern over the bay (an arc from wall to wall).
        let hn = s.channel_means.len().min(super::families::MAX_HEADS);
        let top = s.channel_means.iter().cloned().fold(1e-9, f32::max);
        for (c, v) in s.channel_means.iter().take(hn).enumerate() {
            let t = (c as f32 + 0.5) / hn as f32;
            let a = std::f32::consts::PI * t;
            let v = (v / top).clamp(0.0, 1.0);
            let mut lantern = Node::sphere(format!("S{i}.h{c}"), "head", [-0.46 * a.cos(), 0.42 + 0.2 * a.sin(), z], 0.003 + 0.006 * v, [(80.0 + 175.0 * v) as u8, 170, (255.0 - 120.0 * v) as u8]).pick(Pick { layer: Some(s.index), head: Some(c), ..Default::default() }).label(format!("{} ch {c}", s.label)).info(format!("{:.3}", s.channel_means[c]));
            lantern.values = vec![v];
            nodes.push(lantern);
        }
        zero.push(s.zeros);
        ms.push((s.seconds * 1000.0) as f32);
    }
    let zk = -(n as f32 + 0.6) * dz;
    let kn = classes.len().min(8);
    for (k, (name, p)) in classes.iter().take(kn).enumerate() {
        let x = (k as f32 - (kn as f32 - 1.0) / 2.0) * 0.11;
        let hh = 0.02 + 0.3 * p.clamp(0.0, 1.0);
        let mut pillar = Node::cube(format!("K{k}"), "logit", [x, hh, zk], [0.035, hh, 0.035], if k == 0 { [255, 176, 64] } else { [120, 170, 230] }).label(format!("{} {:.0}%", name.chars().take(20).collect::<String>(), p * 100.0)).info(format!("{name} · {:.2}%", p * 100.0));
        pillar.values = vec![*p];
        nodes.push(pillar);
        if n > 0 {
            edges.push(Edge::new(format!("ck{k}"), format!("S{}", n - 1), format!("K{k}"), p.clamp(0.05, 1.0), [255, 190, 90]).arc(0.05));
        }
    }
    if !classes.is_empty() {
        nodes.push(Node::panel("P.classes", [0.75, 0.5, zk], 0.36, 0.2).label(tr("Top labels")).bars(&classes.iter().map(|c| c.1).collect::<Vec<_>>()).info(classes.iter().map(|(n, p)| format!("{n} {:.1}%", p * 100.0)).collect::<Vec<_>>().join(" · ")));
    }
    if !zero.is_empty() {
        nodes.push(Node::panel("P.zeros", [0.75, 0.75, -dz], 0.36, 0.16).label(tr("Share of zeros per stage")).bars(&zero).info(stats(&zero)));
        nodes.push(Node::panel("P.time", [0.75, 0.95, -dz], 0.36, 0.16).label(tr("Milliseconds per stage")).bars(&ms).info(stats(&ms)));
    }
    Scene { source: source.into(), style: "nave".into(), title: format!("{model} — {}/{total}", stages.len()), family: "cnn".into(), nodes, edges, timeline: Some((total, stages.len())) }
}

#[derive(Clone, Debug, Default)]
pub struct AudioHall {
    pub model: String,
    pub seconds: f32,
    /// RMS energy per bin over the recording.
    pub energy: Vec<f32>,
    pub frames: usize,
    pub frame_seconds: f32,
    pub layer_count: usize,
    /// Mean size per layer (what the run has reported so far).
    pub layer_mean: Vec<f32>,
    /// Per layer: each frame's size.
    pub layer_norms: Vec<Vec<f32>>,
    /// Query frames whose attention was kept and, per layer, rows × frames.
    pub rows: Vec<usize>,
    pub attention: Vec<Vec<f32>>,
    /// (piece, time in seconds, probability).
    pub pieces: Vec<(String, f32, f32)>,
    /// (word, start s, end s).
    pub words: Vec<(String, f32, f32)>,
    /// Per frame: the probability of what it emits (CTC).
    pub confidence: Vec<f32>,
    pub labels: Vec<(String, f32)>,
    pub chosen: Option<usize>,
    /// Playhead, 0..1 of the recording.
    pub playhead: Option<f32>,
}

/// Columns a strip over time is thinned to.
const TIME_COLS: usize = 256;

fn thin(v: &[f32], cols: usize) -> Vec<f32> {
    if v.len() <= cols {
        return v.to_vec();
    }
    (0..cols).map(|c| { let (a, b) = (c * v.len() / cols, ((c + 1) * v.len() / cols).max(c * v.len() / cols + 1)); v[a..b.min(v.len())].iter().sum::<f32>() / (b.min(v.len()) - a) as f32 }).collect()
}

pub fn audio(h: &AudioHall) -> Scene {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    // Time runs along −z: the recording is `len` long, starting where you stand.
    let len = 2.6f32;
    let secs = h.seconds.max(0.01);
    let zt = |t: f32| -(t / secs).clamp(0.0, 1.0) * len;
    let mid = -len / 2.0;
    let energy = thin(&h.energy, TIME_COLS);
    // The river bed: the sound itself (panel id kept for older pages and the console).
    nodes.push(Node::cube("P.wave", "field", [0.0, 0.02, mid], [0.1, 0.08, len / 2.0], [120, 180, 255]).label(tr("Sound (energy per frame)")).heat(energy.len(), 1, &energy).info(format!("{:.1} s · {} {}", h.seconds, h.frames, tr("frames"))));
    let n = h.layer_count.max(h.layer_norms.len()).min(super::families::MAX_LAYERS);
    let top_mean = h.layer_mean.iter().cloned().fold(1e-9, f32::max);
    // The terraces are a wall on the left bank (low enough to read at human scale).
    let dy = (0.5 / n.max(1) as f32).clamp(0.02, 0.06);
    let mut land = Vec::new();
    let mut cols = 0;
    for l in 0..n {
        let y = 0.16 + l as f32 * dy;
        let mean = h.layer_norms.get(l).filter(|v| !v.is_empty()).map(|v| v.iter().sum::<f32>() / v.len() as f32).or_else(|| h.layer_mean.get(l).copied());
        let lit = h.chosen == Some(l);
        let pick = Pick { layer: Some(l), ..Default::default() };
        let done = mean.is_some();
        let k = mean.map(|m| (m / top_mean.max(m)).clamp(0.0, 1.0)).unwrap_or(0.0);
        // A terrace: a beam along the whole recording on the left bank, wider where the layer is larger.
        let info = match (mean, h.layer_norms.get(l)) {
            (Some(m), Some(v)) if !v.is_empty() => format!("{} {m:.3} · {}", tr("mean size"), stats(v)),
            (Some(m), _) => format!("{} {m:.3}", tr("mean size")),
            _ => tr("not reached yet"),
        };
        nodes.push(Node::cube(format!("L{l}"), "layer", [-0.4 - 0.004 * l as f32, y, mid], [0.012 + 0.012 * k, 0.004, len / 2.0], if lit { [255, 176, 64] } else { tint(l as f32 / n.max(1) as f32) }).label(format!("L{l}")).pick(pick.clone()).alpha(if done { 0.9 } else { 0.25 }).info(info));
        if let Some(v) = h.layer_norms.get(l).filter(|v| !v.is_empty()) {
            let t = thin(v, TIME_COLS);
            cols = t.len();
            // The layer's frames as a strip of points over the river, at the terrace's height.
            nodes.push(Node::cube(format!("N{l}"), "field", [-0.3, y, mid], [0.05, dy * 0.45, len / 2.0], [255, 170, 90]).heat(t.len(), 1, &t).pick(pick.clone()).info(format!("{} L{l} · {} {} · {}", tr("frame sizes"), v.len(), tr("frames"), stats(v))));
            // Each layer scaled to itself, so the shape over time shows in every row.
            let (lo, hi) = t.iter().fold((f32::MAX, f32::MIN), |a, x| (a.0.min(*x), a.1.max(*x)));
            land.extend(t.iter().map(|x| if hi > lo { (x - lo) / (hi - lo) } else { 0.0 }));
        }
    }
    if cols > 1 && land.len() == cols * h.layer_norms.iter().filter(|v| !v.is_empty()).count().min(n) {
        let rows = land.len() / cols;
        // The landscape on the right bank: layers across, time along (rows = time so it runs with the walk).
        let mut t = vec![0f32; land.len()];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = land[r * cols + c];
            }
        }
        nodes.push(Node::cube("AT", "terrain", [0.5, 0.06, mid], [0.22, 0.06, len / 2.0], [200, 200, 200]).label(tr("Frame sizes: layers × time")).heat(cols, rows, &t).info(format!("{rows} {} × {cols} · {}", tr("layers"), tr("each layer scaled to itself"))));
        nodes.push(Node::panel("P.layers", [1.0, 0.75, mid], 0.5, 0.24).label(tr("Frame sizes: layers × time")).heat(rows, cols, &land));
    }
    // The query frames and where each looked most in the chosen layer (or the last one).
    let la = h.chosen.filter(|l| *l < h.attention.len()).or_else(|| h.attention.len().checked_sub(1));
    if let (Some(la), false) = (la, h.rows.is_empty()) {
        let att = &h.attention[la];
        let nr = h.rows.len();
        let nf = att.len() / nr.max(1);
        let y = 0.16 + la as f32 * dy;
        for (r, f) in h.rows.iter().enumerate() {
            let t = *f as f32 * h.frame_seconds;
            nodes.push(Node::sphere(format!("fr{r}"), "stream", [-0.3, y + 0.01, zt(t)], 0.006, [255, 190, 90]).pick(Pick { layer: Some(la), unit: Some(*f), ..Default::default() }).info(format!("{} {f} · {t:.2} s", tr("frame"))));
        }
        if nf > 0 {
            for r in 0..nr {
                let row = &att[r * nf..(r + 1) * nf];
                // The strongest look that is not the frame itself (±1).
                let own = h.rows[r];
                let (best, w) = row.iter().enumerate().filter(|(j, _)| j.abs_diff(own) > 1).fold((own, 0f32), |a, (j, v)| if *v > a.1 { (j, *v) } else { a });
                // Its nearest query frame stands for it.
                let to = (0..nr).min_by_key(|k| h.rows[*k].abs_diff(best)).unwrap_or(r);
                if to != r && w > 0.0 {
                    edges.push(Edge::new(format!("aa{r}"), format!("fr{r}"), format!("fr{to}"), (w * 8.0).clamp(0.1, 1.0), [120, 200, 255]).arc(0.06 + 0.1 * (h.rows[to].abs_diff(own) as f32 / nf as f32)));
                }
            }
            if nr * nf <= 64 * 512 {
                nodes.push(Node::panel("P.attention", [1.0, 0.45, mid], 0.5, 0.24).label(format!("{} L{la}", tr("Attention: query frames × frames"))).heat(nr, nf, att).info(stats(att)));
            }
        }
    }
    if !h.confidence.is_empty() {
        let c = thin(&h.confidence, TIME_COLS);
        nodes.push(Node::cube("CF", "field", [0.16, 0.1, mid], [0.03, 0.05, len / 2.0], [90, 220, 170]).heat(c.len(), 1, &c).info(format!("{} · {}", tr("confidence per frame"), stats(&h.confidence))));
    }
    // Letters stand where they were heard, above every terrace; words span them.
    let ytop = 0.16 + n as f32 * dy + 0.06;
    for (i, (p, at, prob)) in h.pieces.iter().enumerate().take(super::families::MAX_TOKENS * 2) {
        let shown = if p.trim().is_empty() { "␣".to_string() } else { p.trim().chars().take(16).collect() };
        let mut letter = Node::sphere(format!("w{i}"), "token", [0.0, ytop, zt(*at)], 0.008 + 0.006 * prob.clamp(0.0, 1.0), [255, 190, 90]).label(shown).pick(Pick { token: Some(i), ..Default::default() }).info(format!("{at:.2} s · {:.0}%", prob * 100.0));
        letter.values = vec![*prob];
        nodes.push(letter);
        if i > 0 {
            edges.push(Edge::new(format!("wt{i}"), format!("w{}", i - 1), format!("w{i}"), 0.2, [120, 130, 160]));
        }
    }
    for (k, (word, a, b)) in h.words.iter().enumerate().take(256) {
        let (za, zb) = (zt(*a), zt(*b));
        nodes.push(Node::cube(format!("W{k}"), "block", [0.0, ytop + 0.07, (za + zb) / 2.0], [0.05, 0.012, ((za - zb).abs() / 2.0).max(0.01)], [150, 190, 255]).label(word.chars().take(24).collect::<String>()).info(format!("{a:.2}–{b:.2} s")));
        // The letters heard inside the word hang from it.
        for (i, (_, at, _)) in h.pieces.iter().enumerate().take(super::families::MAX_TOKENS * 2) {
            if *at >= *a - 1e-3 && *at <= *b + 1e-3 {
                edges.push(Edge::new(format!("ww{k}.{i}"), format!("w{i}"), format!("W{k}"), 0.35, [150, 190, 255]));
            }
        }
    }
    if let Some(p) = h.playhead {
        nodes.push(Node::cube("PH", "marker", [0.0, ytop * 0.5, -p.clamp(0.0, 1.0) * len], [0.42, ytop * 0.5, 0.002], [255, 176, 64]).alpha(0.35).info(format!("{:.2} s", p * secs)));
    }
    if !h.labels.is_empty() {
        nodes.push(Node::panel("P.labels", [1.0, 0.15, mid], 0.5, 0.2).label(tr("Labels")).bars(&h.labels.iter().map(|l| l.1).collect::<Vec<_>>()).info(h.labels.iter().take(8).map(|(n, p)| format!("{n} {:.0}%", p * 100.0)).collect::<Vec<_>>().join(" · ")));
    }
    let text: String = h.pieces.iter().map(|p| p.0.as_str()).collect();
    let mut out = Node::panel("P.text", [1.0, 1.0, mid], 0.5, 0.1).label(tr("Heard")).info(text.trim().to_string());
    out.values = h.pieces.iter().map(|p| p.2).collect::<Vec<_>>();
    out.values.truncate(super::scene::MAX_VALUES);
    nodes.push(out);
    Scene { source: "Live".into(), style: "river".into(), title: format!("{} — {}", h.model, trf("{} layers", &[&h.layer_count])), family: "audio".into(), nodes, edges, timeline: None }
}

#[derive(Clone, Debug, Default)]
pub struct GraphFloor {
    pub title: String,
    pub width: usize,
    /// Each node's place on this layer's two main directions.
    pub pc: Vec<[f32; 2]>,
    pub similarity: f32,
}

#[derive(Clone, Debug, Default)]
pub struct GraphHall {
    pub model: String,
    pub dataset: String,
    pub nodes: usize,
    /// The drawing of the graph itself (ground floor).
    pub pos: Vec<[f32; 2]>,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    pub classes: usize,
    pub class_names: Vec<String>,
    pub pred: Vec<usize>,
    pub conf: Vec<f32>,
    pub truth: Vec<i64>,
    pub probs: Vec<f32>,
    pub floors: Vec<GraphFloor>,
    pub chosen: usize,
    pub accuracy: Option<(usize, usize)>,
}

/// Nodes shown on the ground, and nodes × floors shown above it.
pub const GRAPH_NODES: usize = 2000;
pub const GRAPH_LIFTED: usize = 4000;

fn unit(pts: &[[f32; 2]], cap: usize) -> Vec<[f32; 2]> {
    let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    for p in pts.iter().take(cap) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    pts.iter().take(cap).map(|p| [0, 1].map(|k| if hi[k] > lo[k] { (p[k] - lo[k]) / (hi[k] - lo[k]) - 0.5 } else { 0.0 })).collect()
}

pub fn graph(h: &GraphHall) -> Scene {
    let cap = h.nodes.min(GRAPH_NODES).min(h.pos.len().max(1));
    let ground = unit(&h.pos, cap);
    // The graph itself stands upright on the left, and every layer beside it, to the answer on the
    // right: read like the other networks, and nothing is seen edge-on.
    let span = 1.0f32;
    let nf = h.floors.len();
    let (dx, mid) = (span * 1.3, 0.62f32);
    let place = |k: usize, p: &[f32; 2]| [(k as f32 - nf as f32 / 2.0) * dx + p[0] * span, mid + p[1] * span, 0.0];
    // Above the ground a node stands on every floor while that stays drawable.
    let lifted = GRAPH_LIFTED.checked_div(nf).map_or(0, |n| n.min(cap));
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    // A small graph gets large nodes, a large one small ones.
    let big = (0.09 / (cap.max(1) as f32).sqrt()).clamp(0.006, 0.022);
    let colour = |i: usize| {
        let cls = h.pred.get(i).copied().unwrap_or(0);
        let t = h.truth.get(i).copied().unwrap_or(-1);
        // A wrong answer is red whatever its class.
        if t >= 0 && t as usize != cls { [255, 70, 70] } else { tint(cls as f32 / h.classes.max(1) as f32) }
    };
    for (i, g) in ground.iter().enumerate() {
        let cls = h.pred.get(i).copied().unwrap_or(0);
        let conf = h.conf.get(i).copied().unwrap_or(0.0);
        let name = h.class_names.get(cls).cloned().unwrap_or_else(|| cls.to_string());
        let probs: Vec<f32> = (0..h.classes).map(|c| h.probs.get(i * h.classes + c).copied().unwrap_or(0.0)).collect();
        let t = h.truth.get(i).copied().unwrap_or(-1);
        let truth = if t >= 0 { h.class_names.get(t as usize).cloned().unwrap_or_else(|| t.to_string()) } else { "—".into() };
        nodes.push(Node::sphere(format!("n{i}"), "point", place(0, g), big * (0.7 + 0.5 * conf), colour(i)).pick(Pick { unit: Some(i), ..Default::default() }).info(format!("{} {i} · {name} {:.0}% · {} {truth}", tr("node"), conf * 100.0, tr("label"))).bars(&probs));
    }
    for (k, (a, b)) in h.src.iter().zip(&h.dst).enumerate().filter(|(_, (a, b))| (**a as usize) < cap && (**b as usize) < cap && a < b).take(6000) {
        edges.push(Edge::new(format!("e{k}"), format!("n{a}"), format!("n{b}"), 0.15, [120, 130, 160]));
    }
    for (l, f) in h.floors.iter().enumerate() {
        let x = place(l + 1, &[0.0, 0.0])[0];
        let lit = l == h.chosen;
        let pick = Pick { layer: Some(l), ..Default::default() };
        // The floor itself: a thin glass slab with the layer's name.
        nodes.push(Node::cube(format!("L{l}"), "layer", [x, mid, -0.03], [span * 0.56, span * 0.56, 0.003], if lit { [255, 176, 64] } else { tint(l as f32 / nf.max(1) as f32) }).label(format!("{} · {:.2}", f.title, f.similarity)).pick(pick.clone()).alpha(if lit { 0.3 } else { 0.1 }).info(format!("{} {} · {} {:.3}", tr("width"), f.width, tr("similarity"), f.similarity)));
        nodes.push(Node::panel(format!("P.l{l}"), [x, mid - span * 0.56 - 0.12, 0.0], 0.3, 0.1).label(format!("{}{} · {:.2}", if lit { "▶ " } else { "" }, f.title, f.similarity)).bars(&f.pc.iter().take(512).map(|p| p[0]).collect::<Vec<_>>()).pick(pick).info(format!("{} {} · {} {:.3}", tr("width"), f.width, tr("similarity"), f.similarity)));
        let at = unit(&f.pc, cap);
        for (i, p) in at.iter().enumerate().take(lifted) {
            let conf = h.conf.get(i).copied().unwrap_or(0.0);
            nodes.push(Node::sphere(format!("n{i}.{l}"), "unit", place(l + 1, p), big * (0.5 + 0.4 * conf), colour(i)).pick(Pick { layer: Some(l), unit: Some(i), ..Default::default() }).info(format!("{} {i} · {}", tr("node"), f.title)));
            let below = if l == 0 { format!("n{i}") } else { format!("n{i}.{}", l - 1) };
            if l == 0 || h.floors[l - 1].pc.len() > i {
                edges.push(Edge::new(format!("u{i}.{l}"), below, format!("n{i}.{l}"), 0.12, colour(i)));
            }
        }
    }
    // The classes as a legend row with how many nodes each got.
    let mut count = vec![0f32; h.classes];
    for p in h.pred.iter().take(cap) {
        if *p < h.classes {
            count[*p] += 1.0;
        }
    }
    if h.classes > 0 {
        nodes.push(Node::panel("P.classes", [place(0, &[0.0, 0.0])[0], mid - span * 0.56 - 0.16, 0.0], 0.36, 0.2).label(tr("Nodes per class")).bars(&count).info((0..h.classes).map(|c| format!("{} {}", h.class_names.get(c).cloned().unwrap_or_else(|| c.to_string()), count[c] as usize)).collect::<Vec<_>>().join(" · ")));
    }
    let wrong = (0..cap).filter(|i| h.truth.get(*i).is_some_and(|t| *t >= 0 && Some(*t as usize) != h.pred.get(*i).copied())).count();
    let acc = h.accuracy.map(|(r, t)| format!(" · {} {r}/{t}", tr("accuracy"))).unwrap_or_default();
    Scene { source: "Live".into(), style: "lift".into(), title: format!("{} — {} ({} {}{acc} · {wrong} {})", h.model, h.dataset, h.nodes, tr("nodes"), tr("wrong")), family: "graph".into(), nodes, edges, timeline: None }
}

/// One denoising step of a latent diffusion run.
#[derive(Clone, Debug, Default)]
pub struct DiffusionStep {
    pub sigma: f32,
    pub t: f32,
    pub seconds: f32,
    /// The noisy sample the sampler held after the step: (channels, height, width, planar values).
    pub latent: (usize, usize, usize, Vec<f32>),
    /// Cross-attention per prompt token: `grid × tokens`.
    pub attn: Vec<f32>,
    pub grid: (usize, usize),
    pub tokens: usize,
}

#[derive(Clone, Debug, Default)]
pub struct DiffusionHall {
    pub model: String,
    pub steps: Vec<DiffusionStep>,
    pub total: usize,
    pub shown: Option<usize>,
    pub words: Vec<String>,
    pub word: Option<usize>,
    pub sigmas: Vec<f32>,
    pub guidance: f32,
    pub image: Option<(usize, usize, Vec<u32>)>,
}

/// The descent: you start in the noise at the top and walk down, a landing per step as high
/// as its noise level; each landing's floor is the latent, the prompt's words hang over it as
/// large as the picture attended to them, the shown step opens its latent channels and every
/// word's cross-attention map as windows, and the finished picture stands at the bottom.
pub fn diffusion(h: &DiffusionHall) -> Scene {
    let n = h.steps.len();
    let total = h.total.max(n).max(1);
    let dz = bay(total);
    let smax = h.sigmas.iter().chain(h.steps.iter().map(|s| &s.sigma)).cloned().fold(1e-6, f32::max);
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let words = h.words.len();
    for (i, s) in h.steps.iter().enumerate() {
        let z = -(i as f32 + 0.5) * dz;
        let y = 0.05 + 0.7 * (s.sigma / smax).clamp(0.0, 1.0);
        let lit = h.shown == Some(i);
        let (c, lh, lw, v) = (s.latent.0, s.latent.1, s.latent.2, &s.latent.3);
        let hw = lh * lw;
        let plane: Vec<f32> = (0..hw).map(|k| (0..c).map(|ch| v.get(ch * hw + k).copied().unwrap_or(0.0)).sum::<f32>() / c.max(1) as f32).collect();
        let pick = Pick { token: Some(i), ..Default::default() };
        let mut floor = Node::cube(format!("S{i}"), "terrain", [0.0, y, z], [0.26, 0.035, 0.26f32.min(dz * 0.42)], if lit { [255, 176, 64] } else { tint(i as f32 / total as f32) }).label(format!("{} {} · σ {:.2}", tr("step"), i + 1, s.sigma)).pick(pick.clone()).info(format!("t {:.0} · {:.2} s · latent {c}×{lh}×{lw} · {}", s.t, s.seconds, stats(&plane)));
        if hw > 0 && plane.len() == hw {
            floor = floor.heat(lh, lw, &plane);
        }
        nodes.push(floor);
        if i > 0 {
            edges.push(Edge::new(format!("f{i}"), format!("S{}", i - 1), format!("S{i}"), 0.5, [140, 150, 170]));
        }
        // The prompt's words over the landing: as large as the picture attended to them here.
        let g = s.grid.0 * s.grid.1;
        if g > 0 && s.tokens > 0 {
            let tn = words.min(s.tokens).min(super::families::MAX_HEADS);
            let sums: Vec<f32> = (0..tn).map(|t| (0..g).map(|k| s.attn.get(k * s.tokens + t).copied().unwrap_or(0.0)).sum::<f32>() / g as f32).collect();
            let top = sums.iter().cloned().fold(1e-9, f32::max);
            for (t, sum) in sums.iter().enumerate() {
                let f = (t as f32 + 0.5) / tn as f32;
                let a = std::f32::consts::PI * f;
                let k = (sum / top).clamp(0.0, 1.0);
                let on = lit && h.word == Some(t);
                let mut lantern = Node::sphere(format!("S{i}.h{t}"), "head", [-0.44 * a.cos(), y + 0.3 + 0.16 * a.sin(), z], 0.004 + 0.012 * k, if on { [255, 176, 64] } else { [(80.0 + 175.0 * k) as u8, 170, (255.0 - 120.0 * k) as u8] }).pick(Pick { token: Some(i), head: Some(t), ..Default::default() }).label(h.words[t].trim().chars().take(16).collect::<String>()).info(format!("{} {:.2}%", tr("mean attention"), sum * 100.0));
                lantern.values = vec![k];
                nodes.push(lantern);
            }
            if lit {
                // Every word's own map as a window around the landing.
                for t in 0..tn.min(16) {
                    let map: Vec<f32> = (0..g).map(|k| s.attn.get(k * s.tokens + t).copied().unwrap_or(0.0)).collect();
                    let (at, sz) = window_at(t, tn.min(16), z, dz.max(0.3));
                    nodes.push(Node::panel(format!("X{t}"), [at[0] * 1.5, y + at[1], at[2]], sz * 2.0, sz * 2.0).label(format!("“{}”", h.words[t].trim())).heat(s.grid.0, s.grid.1, &map).pick(Pick { token: Some(i), head: Some(t), ..Default::default() }).info(stats(&map)));
                }
                let tok = h.word.unwrap_or(0).min(s.tokens - 1);
                let map: Vec<f32> = (0..g).map(|k| s.attn.get(k * s.tokens + tok).copied().unwrap_or(0.0)).collect();
                nodes.push(Node::panel("P.cross", [0.95, y + 0.5, z], 0.36, 0.36).label(format!("{} “{}”", tr("Cross-attention"), h.words.get(tok).cloned().unwrap_or_default())).heat(s.grid.0, s.grid.1, &map).info(stats(&map)));
            }
        }
        if lit && hw > 0 {
            // The latent's own channels, standing behind the landing.
            for ch in 0..c.min(8) {
                let x = (ch as f32 - (c.min(8) as f32 - 1.0) / 2.0) * 0.2;
                nodes.push(Node::panel(format!("C{ch}"), [x, y + 0.62, z], 0.17, 0.17).label(format!("{} {ch}", tr("latent channel"))).heat(lh, lw, &v[ch * hw..((ch + 1) * hw).min(v.len())]).pick(pick.clone()).info(stats(&v[ch * hw..((ch + 1) * hw).min(v.len())])));
            }
        }
    }
    // Steps not taken yet: faint landings where they will be.
    for (i, sg) in h.sigmas.iter().enumerate().skip(n).take(total.saturating_sub(n)) {
        nodes.push(Node::cube(format!("S{i}"), "block", [0.0, 0.05 + 0.7 * (sg / smax).clamp(0.0, 1.0), -(i as f32 + 0.5) * dz], [0.26, 0.004, 0.26f32.min(dz * 0.42)], [120, 130, 150]).alpha(0.2).label(format!("{} {} · σ {sg:.2}", tr("step"), i + 1)).info(tr("not reached yet")));
    }
    if !h.sigmas.is_empty() {
        nodes.push(Node::panel("P.sigmas", [0.95, 0.3, -dz], 0.36, 0.18).label(tr("Noise level per step")).bars(&h.sigmas).info(format!("{} {}", tr("guidance"), h.guidance)));
    }
    if n > 0 {
        let secs: Vec<f32> = h.steps.iter().map(|s| s.seconds).collect();
        nodes.push(Node::panel("P.time", [0.95, 0.1, -dz], 0.36, 0.14).label(tr("Seconds per step")).bars(&secs).info(stats(&secs)));
    }
    if let Some(p) = &h.image {
        picture(&mut nodes, p, [0.0, 0.36, -(total as f32 + 0.8) * dz], 0.3);
    }
    Scene { source: "Live".into(), style: "descent".into(), title: format!("{} — {}", h.model, trf("{} of {} steps", &[&n, &h.total])), family: "diffusion".into(), nodes, edges, timeline: (n > 0).then(|| (n, h.shown.unwrap_or(0))) }
}

/// A tensor of the file, as the building needs it.
#[derive(Clone, Debug, Default)]
pub struct FileTensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub bytes: u64,
}

/// The layer a tensor belongs to, from its name (`…layers.7.…`, `…h.7.…`, `blk.7.…`, `…block.7.…`).
pub fn layer_of(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split(['.', '/']).collect();
    parts.windows(2).find(|w| matches!(w[0], "layers" | "layer" | "h" | "blk" | "blocks" | "block" | "resblocks" | "encoder_layers" | "decoder_layers")).and_then(|w| w[1].parse().ok())
}

fn bytes_text(b: u64) -> String {
    if b >= 1 << 30 { format!("{:.2} GB", b as f64 / (1u64 << 30) as f64) } else if b >= 1 << 20 { format!("{:.1} MB", b as f64 / (1u64 << 20) as f64) } else if b >= 1 << 10 { format!("{:.0} KB", b as f64 / 1024.0) } else { format!("{b} B") }
}

/// Rooms drawn (the smallest tensors beyond this are left out; the title says how many).
pub const BUILDING_ROOMS: usize = 3000;

/// The file as a building: a storey per layer (the ground floor holds what belongs to no
/// layer: embeddings, the head, norms), or per part when the model has no equal layers. A room
/// per tensor, as wide as its share of the storey's bytes, with a stripe that tells how it is
/// stored (float16, Q4_K, …). The table of contents is enough for the building to stand; its
/// fronts are the model's own weights (`facade`), as they are read.
pub fn file_building(source: &str, model: &str, tensors: &[FileTensor], chosen: Option<usize>, weights: &super::facade::Weights) -> Scene {
    use super::facade::{Front, FLOOR};
    let total: u64 = tensors.iter().map(|t| t.bytes).sum();
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|a, b| tensors[*b].bytes.cmp(&tensors[*a].bytes));
    order.truncate(BUILDING_ROOMS);
    let layers = tensors.iter().filter_map(|t| layer_of(&t.name)).max().map_or(0, |m| m + 1).min(super::families::MAX_LAYERS);
    // Storey 0 = the lobby; storey l + 1 = layer l. Without layers: a storey per part, in order.
    let parts = if layers == 0 { parts_of(tensors) } else { Vec::new() };
    let mut floors: Vec<Vec<usize>> = vec![Vec::new(); if layers == 0 { parts.len().max(1) } else { layers + 1 }];
    for i in order {
        let f = if layers == 0 { parts.iter().position(|p| p.1.contains(&i)).unwrap_or(0) } else { layer_of(&tensors[i].name).filter(|l| *l < layers).map_or(0, |l| l + 1) };
        floors[f].push(i);
    }
    let mut kinds: Vec<(String, u64)> = Vec::new();
    for t in tensors {
        match kinds.iter_mut().find(|k| k.0 == t.dtype) {
            Some(k) => k.1 += t.bytes,
            None => kinds.push((t.dtype.clone(), t.bytes)),
        }
    }
    kinds.sort_by_key(|k| std::cmp::Reverse(k.1));
    let dy = (2.2 / floors.len() as f32).clamp(0.05, 0.26);
    let biggest = floors.iter().map(|f| f.iter().map(|i| tensors[*i].bytes).sum::<u64>()).max().unwrap_or(1).max(1) as f32;
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut per_floor = Vec::new();
    let mut below = String::new();
    // The shaft that joins the storeys stands left of the widest one.
    let shaft = -0.6 - 0.09;
    let budget = (super::facade::ALL / floors.len()).max(120);
    for (f, list) in floors.iter().enumerate() {
        let y = 0.06 + f as f32 * dy;
        let bytes: u64 = list.iter().map(|i| tensors[*i].bytes).sum();
        per_floor.push(bytes as f32);
        let layer = if layers == 0 { None } else { f.checked_sub(1) };
        let lit = layer.is_some() && chosen == layer;
        let (id, name) = match (layer, parts.get(f)) {
            (Some(l), _) => (format!("L{l}"), format!("L{l}")),
            (None, Some(p)) => (format!("G{f}"), p.0.clone()),
            _ => ("lobby".to_string(), tr("lobby")),
        };
        let pick = Pick { layer, ..Default::default() };
        // A storey is as wide as it is heavy beside the heaviest one.
        let w = (0.25 + 0.75 * (bytes as f32 / biggest).sqrt()) * 1.2;
        let c = if lit { [255, 176, 64] } else { tint(f as f32 / floors.len() as f32) };
        // The plate at the shaft carries the name; the slab the rooms stand on belongs to it.
        let mut plate = Node::cube(id.clone(), "layer", [shaft, y, 0.0], [0.035, dy * 0.3, 0.05], c).label(format!("{name} · {}", bytes_text(bytes))).pick(pick.clone()).info(format!("{} {} · {} · {:.1}%", list.len(), tr("tensors"), bytes_text(bytes), bytes as f64 / total.max(1) as f64 * 100.0));
        // From the shaft to the end of its last room.
        let (from, to) = (shaft - 0.035, w * 0.5 + 0.02);
        let slab = [(to - from) * 0.5, dy * 0.03, DEEP + 0.022];
        let at = (from + to) * 0.5 - shaft;
        plate.cells.push(super::scene::Cell { d: [at, -dy * 0.42, 0.0], h: slab, c: std::array::from_fn(|k| (u16::from(FLOOR[k]) + u16::from(c[k]) * u16::from(if lit { 3u8 } else { 1 }) / 4).min(255) as u8) });
        plate.cells.push(super::scene::Cell { d: [at, -dy * 0.42, slab[2]], h: [slab[0], dy * 0.016, 0.0015], c });
        nodes.push(plate);
        if !below.is_empty() {
            edges.push(Edge::new(format!("lift{f}"), below, id.clone(), 0.3, [140, 150, 170]));
        }
        below = id;
        // Rooms side by side, largest first.
        let mut x = -w * 0.5;
        for i in list {
            let t = &tensors[*i];
            let share = (t.bytes as f32 / bytes.max(1) as f32).max(0.0);
            let rw = (w * share).max(0.004);
            let k = kinds.iter().position(|k| k.0 == t.dtype).unwrap_or(0);
            let short: String = t.name.rsplit(['.', '/']).take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join(".");
            let half = [rw * 0.47, dy * 0.34, DEEP];
            let mut room = Node::cube(format!("T{i}"), "block", [x + rw / 2.0, y, 0.0], half, FLOOR).pick(pick.clone()).info(format!("{} · {:?} · {} · {}", t.name, t.shape, t.dtype, bytes_text(t.bytes)));
            if rw > 0.05 {
                room = room.label(short.chars().take(22).collect::<String>());
            }
            room.values = vec![t.bytes as f32 / total.max(1) as f32];
            let top = f + 1 == floors.len() || dy > 0.12;
            room.cells = Front { half, stripe: tint(k as f32 / kinds.len().max(1) as f32), budget: ((budget as f32 * rw / w) as usize).max(4), top }.cells(weights.get(&t.name).map(|s| s.as_ref()));
            nodes.push(room);
            x += rw;
        }
    }
    nodes.push(Node::panel("P.classes", [1.5, 0.9, 0.0], 0.4, 0.24).label(tr("Bytes by storage type")).bars(&kinds.iter().map(|k| k.1 as f32 / total.max(1) as f32).collect::<Vec<_>>()).info(kinds.iter().map(|(n, b)| format!("{n} {:.1}%", *b as f64 / total.max(1) as f64 * 100.0)).collect::<Vec<_>>().join(" · ")));
    nodes.push(Node::panel("P.floors", [1.5, 0.5, 0.0], 0.4, 0.24).label(tr("Bytes per storey")).bars(&per_floor).info(format!("{} · {}", tr("lobby first"), stats(&per_floor))));
    let left = tensors.len().saturating_sub(BUILDING_ROOMS);
    let more = if left > 0 { format!(" · +{left}") } else { String::new() };
    Scene { source: source.into(), style: "building".into(), title: format!("{model} — {} {} · {}{more}", tensors.len(), tr("tensors"), bytes_text(total)), family: "file".into(), nodes, edges, timeline: None }
}

/// Half the depth of a room.
const DEEP: f32 = 0.1;
/// Storeys of a model without equal layers, at most.
const PARTS: usize = 40;

/// The parts of a model without equal layers, in the order of the file: what stands before the
/// last dot of its tensors' names. Too many parts are taken together by what they begin with.
fn parts_of(tensors: &[FileTensor]) -> Vec<(String, Vec<usize>)> {
    let deepest = tensors.iter().map(|t| t.name.split(['.', '/']).count()).max().unwrap_or(1);
    let mut out = Vec::new();
    for keep in (1..deepest.max(2)).rev() {
        out = Vec::<(String, Vec<usize>)>::new();
        let mut at = std::collections::HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            let p: Vec<&str> = t.name.split(['.', '/']).filter(|p| !p.is_empty()).collect();
            let name = p[..p.len().saturating_sub(1).clamp(p.len().min(1), keep)].join(".");
            let k = *at.entry(name.clone()).or_insert_with(|| {
                out.push((name, Vec::new()));
                out.len() - 1
            });
            out[k].1.push(i);
        }
        if out.len() <= PARTS {
            break;
        }
    }
    if out.len() > PARTS {
        let rest: Vec<usize> = out.drain(PARTS - 1..).flat_map(|p| p.1).collect();
        out.push((format!("+{}", rest.len()), rest));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_nave_has_every_head_window_and_the_classifier() {
        let layers = (0..4).map(|l| VisionLayer { layer: l, heads: (0..3 * 6).map(|k| if k % 6 == l { 0.6 } else { 0.08 }).collect(), to_prefix: vec![0.2; 3], norms: vec![1.0 + l as f32; 6] }).collect();
        let h = VisionHall { source: "See".into(), model: "tiny".into(), grid: (2, 3), picture: Some((4, 2, vec![0xFFFF0000; 8])), layers, classes: vec![("cat".into(), 0.7), ("dog".into(), 0.2)], chosen: Some(1), head: Some(2), query: "class token".into() };
        let s = vision(&h);
        assert_eq!((s.family.as_str(), s.style.as_str()), ("vision", "nave"));
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "terrain" && n.grid == Some([2, 3])).count(), 4, "a floor per layer");
        assert_eq!(s.nodes.iter().filter(|n| n.id.starts_with('A') && n.values.len() == 6).count(), 12, "a window per head per layer");
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "layer").count(), 4);
        // The picture comes back as three colour grids; this one is pure red.
        let r = s.nodes.iter().find(|n| n.id == "IMG.r").unwrap();
        assert!(r.values.iter().all(|v| (*v - 1.0).abs() < 1e-6) && s.nodes.iter().find(|n| n.id == "IMG.g").unwrap().values.iter().all(|v| *v == 0.0));
        // Head 0 of layer 2 looked most at patch 2 → row 0, column 2: its peak stands there.
        let pk = s.nodes.iter().find(|n| n.id == "pk2.0").unwrap();
        assert!(pk.info.contains("0,2") && pk.p[0] > 0.0, "{} {:?}", pk.info, pk.p);
        assert!(s.edges.iter().any(|e| e.id == "hb2.0" && e.b == "S2.h0"));
        let k0 = s.nodes.iter().find(|n| n.id == "K0").unwrap();
        assert!(k0.label.contains("cat") && k0.values == vec![0.7]);
        assert_eq!(s.nodes.iter().find(|n| n.id == "P.heads").unwrap().grid, Some([4, 3]));
        // You walk forward: later layers are further along −z.
        let z = |id: &str| s.nodes.iter().find(|n| n.id == id).unwrap().p[2];
        assert!(z("S3") < z("S0") && z("K0") < z("S3") && z("IMG.r") > z("S0"));
    }

    #[test]
    fn cnn_nave_scales_bays_by_map_size() {
        let st = |i: usize, hw: usize, ch: usize| CnnStage { index: i, label: format!("conv{i}"), info: String::new(), chw: Some((ch, hw, hw)), thumb: (1, 1, vec![0.0]), maps: (0..3).map(|c| (c, vec![c as f32; hw * hw])).collect(), map_hw: (hw, hw), channel_means: vec![0.5; ch], zeros: 0.25, seconds: 0.001 };
        let s = cnn("Live network", "net", &[st(0, 32, 4), st(1, 8, 16)], 5, Some(1), &[("seven".into(), 0.9)]);
        assert_eq!((s.family.as_str(), s.timeline), ("cnn", Some((5, 2))));
        let (a, b) = (s.nodes.iter().find(|n| n.id == "S0").unwrap(), s.nodes.iter().find(|n| n.id == "S1").unwrap());
        assert!(a.box_size.unwrap()[0] > b.box_size.unwrap()[0] * 1.5, "the 32-wide map's bay is wider than the 8-wide one");
        assert_eq!(s.nodes.iter().filter(|n| n.id.starts_with("C1.")).count(), 3);
        assert_eq!(s.nodes.iter().filter(|n| n.id.starts_with("S1.h")).count(), 16);
        assert_eq!(s.nodes.iter().find(|n| n.id == "P.zeros").unwrap().values, vec![0.25, 0.25]);
        assert!(s.nodes.iter().any(|n| n.id == "K0"));
    }

    #[test]
    fn audio_river_places_letters_in_time_and_keeps_every_layer() {
        let h = AudioHall {
            model: "w2v".into(),
            seconds: 2.0,
            energy: vec![0.1; 600],
            frames: 100,
            frame_seconds: 0.02,
            layer_count: 3,
            layer_mean: vec![1.0, 2.0],
            layer_norms: vec![(0..100).map(|f| f as f32).collect(), vec![2.0; 100], vec![]],
            rows: vec![0, 50, 99],
            attention: vec![vec![0.0; 300], { let mut a = vec![0.0; 300]; a[50] = 0.5; a }],
            pieces: vec![("H".into(), 0.5, 0.9), ("I".into(), 1.5, 0.8)],
            words: vec![("HI".into(), 0.5, 1.5)],
            confidence: vec![0.9; 100],
            labels: vec![],
            chosen: Some(1),
            playhead: Some(0.5),
        };
        let s = audio(&h);
        assert_eq!((s.family.as_str(), s.style.as_str()), ("audio", "river"));
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "layer").count(), 3);
        assert!(s.nodes.iter().find(|n| n.id == "L2").unwrap().alpha < 0.5, "a layer not reached yet is faint");
        assert_eq!(s.nodes.iter().find(|n| n.id == "P.wave").unwrap().values.len(), TIME_COLS);
        let z = |id: &str| s.nodes.iter().find(|n| n.id == id).unwrap().p[2];
        assert!(z("w1") < z("w0") && (z("w0") + 0.65).abs() < 1e-3, "0.5 s of 2 s is a quarter of the walk: {}", z("w0"));
        assert!(s.edges.iter().any(|e| e.id == "ww0.0") && s.edges.iter().any(|e| e.id == "ww0.1"));
        // In the chosen layer the first query frame looked at frame 50: an arc to that query frame.
        assert!(s.edges.iter().any(|e| e.id == "aa0" && e.b == "fr1"), "{:?}", s.edges.iter().map(|e| &e.id).collect::<Vec<_>>());
        // Two measured layers: the landscape is time × layers, each layer scaled to itself.
        let at = s.nodes.iter().find(|n| n.id == "AT").unwrap();
        assert_eq!(at.grid, Some([100, 2]));
        assert!((at.values[99 * 2] - 1.0).abs() < 1e-6 && at.values[0] == 0.0);
        assert!(s.nodes.iter().any(|n| n.id == "PH"));
    }

    #[test]
    fn graph_lift_stands_every_node_on_every_floor() {
        let n = 5;
        let h = GraphHall {
            model: "gcn".into(),
            dataset: "toy".into(),
            nodes: n,
            pos: (0..n).map(|i| [i as f32, (i * i) as f32]).collect(),
            src: vec![0, 1, 2, 3],
            dst: vec![1, 2, 3, 4],
            classes: 2,
            class_names: vec!["a".into(), "b".into()],
            pred: vec![0, 0, 1, 1, 1],
            conf: vec![0.9; n],
            truth: vec![0, 1, 1, 1, -1],
            probs: vec![0.5; n * 2],
            floors: (0..2).map(|l| GraphFloor { title: format!("conv{l}"), width: 4, pc: (0..n).map(|i| [i as f32, l as f32]).collect(), similarity: 0.5 }).collect(),
            chosen: 1,
            accuracy: Some((3, 4)),
        };
        let s = graph(&h);
        assert_eq!((s.family.as_str(), s.style.as_str()), ("graph", "lift"));
        assert_eq!(s.nodes.iter().filter(|x| x.kind == "point").count(), 5);
        assert_eq!(s.nodes.iter().filter(|x| x.kind == "unit").count(), 10);
        assert_eq!(s.edges.iter().filter(|e| e.id.starts_with('u')).count(), 10);
        assert_eq!(s.edges.iter().filter(|e| e.id.starts_with('e')).count(), 4);
        assert_eq!(s.nodes.iter().find(|x| x.id == "n1").unwrap().color, [255, 70, 70], "node 1 is wrong: red");
        assert!(s.nodes.iter().find(|x| x.id == "n4.1").unwrap().p[0] > s.nodes.iter().find(|x| x.id == "n4.0").unwrap().p[0]);
        assert!(s.title.contains("3/4") && s.title.contains("1 "), "{}", s.title);
        assert_eq!(s.nodes.iter().find(|x| x.id == "P.classes").unwrap().values, vec![2.0, 3.0]);
    }

    #[test]
    fn diffusion_descends_with_the_noise() {
        let step = |sigma: f32| DiffusionStep { sigma, t: sigma * 100.0, seconds: 0.5, latent: (4, 2, 2, (0..16).map(|k| k as f32).collect()), attn: (0..4 * 3).map(|k| if k % 3 == 1 { 0.5 } else { 0.1 }).collect(), grid: (2, 2), tokens: 3 };
        let h = DiffusionHall { model: "sd".into(), steps: vec![step(10.0), step(4.0)], total: 4, shown: Some(1), words: vec!["a".into(), "cat".into(), "sat".into()], word: Some(1), sigmas: vec![10.0, 4.0, 1.0, 0.1], guidance: 7.5, image: None };
        let s = diffusion(&h);
        assert_eq!((s.family.as_str(), s.style.as_str(), s.timeline), ("diffusion", "descent", Some((2, 1))));
        let y = |id: &str| s.nodes.iter().find(|n| n.id == id).unwrap().p[1];
        assert!(y("S0") > y("S1") && y("S1") > y("S3"), "less noise is lower");
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "terrain").count(), 2);
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "block").count(), 2, "the steps to come are faint landings");
        // "cat" got the most attention: the largest lantern over each landing.
        let l = |t: usize| s.nodes.iter().find(|n| n.id == format!("S1.h{t}")).unwrap().size;
        assert!(l(1) > l(0) && l(1) > l(2));
        assert_eq!(s.nodes.iter().filter(|n| n.id.starts_with('X')).count(), 3, "a window per word at the shown step");
        assert_eq!(s.nodes.iter().filter(|n| n.id.starts_with('C')).count(), 4, "a window per latent channel");
        assert_eq!(s.nodes.iter().find(|n| n.id == "C1").unwrap().values, vec![4.0, 5.0, 6.0, 7.0]);
        assert!(s.nodes.iter().find(|n| n.id == "P.cross").unwrap().label.contains("cat"));
    }

    #[test]
    fn building_has_a_storey_per_layer_and_rooms_by_bytes() {
        let t = |n: &str, b: u64, d: &str| FileTensor { name: n.into(), shape: vec![b, 1], dtype: d.into(), bytes: b };
        let ts = vec![t("model.embed_tokens.weight", 4000, "F16"), t("model.layers.0.attn.q_proj.weight", 3000, "Q4_K"), t("model.layers.0.mlp.up.weight", 1000, "Q4_K"), t("model.layers.1.attn.q_proj.weight", 2000, "Q4_K")];
        assert_eq!((layer_of("model.layers.12.x"), layer_of("blk.3.attn"), layer_of("lm_head.weight")), (Some(12), Some(3), None));
        let s = file_building("Tensors", "m", &ts, Some(1), &Default::default());
        assert_eq!((s.family.as_str(), s.style.as_str()), ("file", "building"));
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "layer").count(), 3, "lobby + two layers");
        assert_eq!(s.nodes.iter().filter(|n| n.kind == "block").count(), 4);
        let w = |id: &str| s.nodes.iter().find(|n| n.id == id).unwrap().box_size.unwrap()[0];
        assert!(w("T1") > w("T2") * 2.5, "3000 bytes beside 1000 on the same storey");
        let y = |id: &str| s.nodes.iter().find(|n| n.id == id).unwrap().p[1];
        assert!(y("T3") > y("T1") && y("T1") > y("T0"));
        let p = s.nodes.iter().find(|n| n.id == "P.classes").unwrap();
        assert!(p.info.starts_with("Q4_K 60.0%") && p.values == vec![0.6, 0.4], "{} {:?}", p.info, p.values);
        assert_eq!(s.nodes.iter().find(|n| n.id == "L1").unwrap().color, [255, 176, 64]);
    }

    #[test]
    fn every_room_shows_its_own_weights() {
        let src = modeldive_core::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/examples/cnn_digits.onnx")).unwrap();
        let ts: Vec<FileTensor> = src.tensors().iter().map(|t| FileTensor { name: t.name.clone(), shape: t.shape.clone(), dtype: t.dtype.clone(), bytes: t.nbytes }).collect();
        let weights = src.tensors().iter().filter_map(|t| Some((t.name.clone(), std::sync::Arc::new(crate::views::mindbreaker::inside::sample_of(src.as_ref(), t, 1 << 18)?)))).collect();
        let s = file_building("Overview", "m", &ts, None, &weights);
        let floors = s.nodes.iter().filter(|n| n.kind == "layer").count();
        assert!(floors > 3, "a model without equal layers has a storey per part, not one for all: {floors}");
        for n in s.nodes.iter().filter(|n| n.kind == "block") {
            assert!(n.cells.len() > 3, "{} is a plain box", n.info);
            // The cells stand on the room, not in the air beside it.
            let b = n.box_size.unwrap();
            assert!(n.cells.iter().all(|c| c.d[0].abs() <= b[0] + 1e-3 && c.d[1].abs() <= b[1] + 0.04 && c.d[2].abs() <= b[2] + 0.04), "{}", n.info);
        }
        let all: usize = s.nodes.iter().map(|n| n.cells.len()).sum();
        assert!(all < 4 * super::super::facade::ALL, "{all} cells");
        // Before a weight is read it stands already.
        assert_eq!(file_building("Overview", "m", &ts, None, &Default::default()).nodes.len(), s.nodes.len());
    }
}
