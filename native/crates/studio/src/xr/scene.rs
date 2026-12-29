//! The shared scene: what the 3-D Live views show, as data — nodes (stars, tokens, layers,
//! heads, units) and edges (attention arcs, trails, wires) — so a headset, a second screen or an
//! API client can draw it. A scene changes by deltas (added, changed, removed nodes and edges),
//! never by video. The JSON shape is the open protocol (`docs/xr-protocol.md`).

use modeldive_core::{obj, Json};

/// Protocol version (the client refuses a server with another major version).
pub const PROTOCOL: u32 = 1;

/// What a node stands for: picking it selects this in the app (Workspace) and offers "Open in…".
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pick {
    pub layer: Option<usize>,
    pub head: Option<usize>,
    pub token: Option<usize>,
    pub unit: Option<usize>,
}

impl Pick {
    pub fn is_empty(&self) -> bool {
        self.layer.is_none() && self.head.is_none() && self.token.is_none() && self.unit.is_none()
    }
    pub fn to_json(&self) -> Json {
        let mut o = Json::object();
        for (k, v) in [("layer", self.layer), ("head", self.head), ("token", self.token), ("unit", self.unit)] {
            if let Some(v) = v {
                o.insert(k, v);
            }
        }
        o
    }
    pub fn from_json(j: &Json) -> Pick {
        let g = |k: &str| j.get(k).and_then(Json::as_i64).filter(|v| *v >= 0).map(|v| v as usize);
        Pick { layer: g("layer"), head: g("head"), token: g("token"), unit: g("unit") }
    }
}

/// A small box that belongs to a node: it moves, hides and is picked with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// Its centre, from the node's.
    pub d: [f32; 3],
    /// Half its size.
    pub h: [f32; 3],
    pub c: [u8; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: String,
    /// star, token, layer, head, unit, panel, label…
    pub kind: &'static str,
    /// Metres in the scene's frame (y up); the client places the scene in the room.
    pub p: [f32; 3],
    /// Radius (spheres) or half extents for boxes (`kind` layer/panel use `box_size`).
    pub size: f32,
    pub box_size: Option<[f32; 3]>,
    pub color: [u8; 3],
    pub alpha: f32,
    pub label: String,
    pub pick: Pick,
    /// Real values the node carries for in-place panels: a bar chart, or a heatmap when `grid`
    /// is set (rows × cols, row-major). Kept to `MAX_VALUES`.
    pub values: Vec<f32>,
    pub grid: Option<[u16; 2]>,
    /// What it is built of, on top of its own box.
    pub cells: Vec<Cell>,
    /// Detail lines shown in the inspect panel (values, shapes, top-k), already translated.
    pub info: String,
}

/// Values a node may carry (a 64 × 64 heatmap).
pub const MAX_VALUES: usize = 4096;

impl Node {
    pub fn sphere(id: impl Into<String>, kind: &'static str, p: [f32; 3], size: f32, color: [u8; 3]) -> Node {
        Node { id: id.into(), kind, p, size, box_size: None, color, alpha: 1.0, label: String::new(), pick: Pick::default(), values: Vec::new(), grid: None, cells: Vec::new(), info: String::new() }
    }
    pub fn cube(id: impl Into<String>, kind: &'static str, p: [f32; 3], half: [f32; 3], color: [u8; 3]) -> Node {
        Node { id: id.into(), kind, p, size: half[0].max(half[1]).max(half[2]), box_size: Some(half), color, alpha: 1.0, label: String::new(), pick: Pick::default(), values: Vec::new(), grid: None, cells: Vec::new(), info: String::new() }
    }
    pub fn label(mut self, l: impl Into<String>) -> Node {
        self.label = l.into();
        self
    }
    pub fn pick(mut self, p: Pick) -> Node {
        self.pick = p;
        self
    }
    pub fn alpha(mut self, a: f32) -> Node {
        self.alpha = a;
        self
    }
    /// A bar chart of real values.
    pub fn bars(mut self, v: &[f32]) -> Node {
        self.values = v.iter().take(MAX_VALUES).copied().collect();
        self.grid = None;
        self
    }
    /// A heatmap of real values (rows × cols, row-major); downsampled to fit `MAX_VALUES`.
    pub fn heat(mut self, rows: usize, cols: usize, v: &[f32]) -> Node {
        let (r, c, v) = fit_grid(rows, cols, v);
        self.values = v;
        self.grid = Some([r as u16, c as u16]);
        self
    }
    pub fn info(mut self, s: impl Into<String>) -> Node {
        self.info = s.into();
        self
    }
    /// A flat panel (a box with a thin depth) that shows values in place.
    pub fn panel(id: impl Into<String>, p: [f32; 3], w: f32, h: f32) -> Node {
        Node::cube(id, "panel", p, [w * 0.5, h * 0.5, 0.004], [30, 36, 46])
    }

    pub fn to_json(&self) -> Json {
        let mut o = obj! { "id" => self.id.as_str(), "k" => self.kind, "p" => q3(self.p), "s" => q(self.size), "c" => hex(self.color) };
        if let Some(b) = self.box_size {
            o.insert("b", q3(b));
        }
        if self.alpha < 1.0 {
            o.insert("a", q(self.alpha));
        }
        if !self.label.is_empty() {
            o.insert("l", self.label.as_str());
        }
        if !self.pick.is_empty() {
            o.insert("t", self.pick.to_json());
        }
        if !self.values.is_empty() {
            o.insert("v", Json::Array(self.values.iter().map(|v| sig(*v)).collect()));
        }
        if let Some([r, c]) = self.grid {
            o.insert("g", Json::Array(vec![Json::from(r as i64), Json::from(c as i64)]));
        }
        if !self.cells.is_empty() {
            // Seven whole numbers a cell: centre and half size in tenths of a millimetre, colour.
            let mm = |v: f32| Json::from((v * 1e4).round() as i64);
            let mut v = Vec::with_capacity(self.cells.len() * 7);
            for x in &self.cells {
                v.extend(x.d.iter().chain(&x.h).map(|k| mm(*k)));
                v.push(Json::from(i64::from(x.c[0]) << 16 | i64::from(x.c[1]) << 8 | i64::from(x.c[2])));
            }
            o.insert("x", Json::Array(v));
        }
        if !self.info.is_empty() {
            o.insert("d", self.info.as_str());
        }
        o
    }

    pub fn from_json(j: &Json) -> Option<Node> {
        let id = j.get("id")?.as_str()?.to_string();
        let kind = intern(j.get("k").and_then(Json::as_str).unwrap_or("star"));
        let v3 = |k: &str| -> Option<[f32; 3]> {
            let a = j.get(k)?.as_array()?;
            Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, a.get(2)?.as_f64()? as f32])
        };
        Some(Node {
            id,
            kind,
            p: v3("p")?,
            size: j.get("s").and_then(Json::as_f64).unwrap_or(0.01) as f32,
            box_size: v3("b"),
            color: j.get("c").and_then(Json::as_str).and_then(unhex).unwrap_or([200, 200, 200]),
            alpha: j.get("a").and_then(Json::as_f64).unwrap_or(1.0) as f32,
            label: j.get("l").and_then(Json::as_str).unwrap_or("").to_string(),
            pick: j.get("t").map(Pick::from_json).unwrap_or_default(),
            values: j.get("v").and_then(Json::as_array).unwrap_or(&[]).iter().take(MAX_VALUES).filter_map(Json::as_f64).map(|v| v as f32).collect(),
            grid: j.get("g").and_then(Json::as_array).and_then(|a| Some([a.first()?.as_i64()? as u16, a.get(1)?.as_i64()? as u16])),
            cells: {
                let v: Vec<i64> = j.get("x").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Json::as_i64).collect();
                let m = |k: i64| k as f32 / 1e4;
                v.chunks_exact(7).map(|c| Cell { d: [m(c[0]), m(c[1]), m(c[2])], h: [m(c[3]), m(c[4]), m(c[5])], c: [(c[6] >> 16) as u8, (c[6] >> 8) as u8, c[6] as u8] }).collect()
            },
            info: j.get("d").and_then(Json::as_str).unwrap_or("").to_string(),
        })
    }

    /// Same as drawn (positions to the millimetre): no update needed.
    fn same(&self, o: &Node) -> bool {
        // Nearly every node is exactly as it was: writing both out is only for the rest.
        if self.id == o.id && self.kind == o.kind && self.p == o.p && self.size == o.size && self.box_size == o.box_size && self.color == o.color && self.alpha == o.alpha && self.label == o.label && self.pick == o.pick && self.grid == o.grid && self.info == o.info && self.values == o.values && self.cells == o.cells {
            return true;
        }
        self.to_json() == o.to_json()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Edge {
    pub id: String,
    pub a: String,
    pub b: String,
    /// Weight 0..1 (line width and brightness).
    pub w: f32,
    pub color: [u8; 3],
    /// Bend upwards (attention arcs), metres.
    pub arc: f32,
}

impl Edge {
    pub fn new(id: impl Into<String>, a: impl Into<String>, b: impl Into<String>, w: f32, color: [u8; 3]) -> Edge {
        Edge { id: id.into(), a: a.into(), b: b.into(), w, color, arc: 0.0 }
    }
    pub fn arc(mut self, h: f32) -> Edge {
        self.arc = h;
        self
    }

    pub fn same(&self, o: &Edge) -> bool {
        self.id == o.id
            && self.a == o.a
            && self.b == o.b
            && self.color == o.color
            && (self.w - o.w).abs() < 1e-4
            && (self.arc - o.arc).abs() < 1e-4
    }
    pub fn to_json(&self) -> Json {
        let mut o = obj! { "id" => self.id.as_str(), "a" => self.a.as_str(), "b" => self.b.as_str(), "w" => q(self.w), "c" => hex(self.color) };
        if self.arc != 0.0 {
            o.insert("h", q(self.arc));
        }
        o
    }
    pub fn from_json(j: &Json) -> Option<Edge> {
        Some(Edge {
            id: j.get("id")?.as_str()?.to_string(),
            a: j.get("a")?.as_str()?.to_string(),
            b: j.get("b")?.as_str()?.to_string(),
            w: j.get("w").and_then(Json::as_f64).unwrap_or(0.5) as f32,
            color: j.get("c").and_then(Json::as_str).and_then(unhex).unwrap_or([200, 200, 200]),
            arc: j.get("h").and_then(Json::as_f64).unwrap_or(0.0) as f32,
        })
    }
}

/// A whole scene. `source` names who made it (a view's English name), `style` how to read it
/// (tokens, layers, graph, diffusion…), `timeline` the playback (count, position) when the view
/// replays steps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
    pub source: String,
    pub style: String,
    pub title: String,
    /// The model family the scene is drawn for: text, diffusion, vision, cnn, graph, recurrent,
    /// vlm, audio, dataset, layers (fallback).
    pub family: String,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub timeline: Option<(usize, usize)>,
}

impl Scene {
    pub fn to_json(&self) -> Json {
        let mut o = obj! {
            "source" => self.source.as_str(),
            "style" => self.style.as_str(),
            "title" => self.title.as_str(),
            "family" => self.family.as_str(),
            "nodes" => Json::Array(self.nodes.iter().map(Node::to_json).collect()),
            "edges" => Json::Array(self.edges.iter().map(Edge::to_json).collect()),
        };
        if let Some((n, at)) = self.timeline {
            o.insert("timeline", obj! { "count" => n, "position" => at });
        }
        o
    }

    pub fn from_json(j: &Json) -> Scene {
        let s = |k: &str| j.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        Scene {
            source: s("source"),
            style: s("style"),
            title: s("title"),
            family: s("family"),
            nodes: j.get("nodes").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Node::from_json).collect(),
            edges: j.get("edges").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Edge::from_json).collect(),
            timeline: j.get("timeline").and_then(|t| Some((t.get("count")?.as_i64()? as usize, t.get("position")?.as_i64()? as usize))),
        }
    }

    /// The changes that turn `self` into `next`, or None when nothing changed. Deltas keep the
    /// order of `next` for added nodes; removed ids are listed.
    pub fn diff(&self, next: &Scene) -> Option<Json> {
        use std::collections::HashMap;
        let old: HashMap<&str, &Node> = self.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
        let new_ids: std::collections::HashSet<&str> = next.nodes.iter().map(|n| n.id.as_str()).collect();
        let mut add = Vec::new();
        let mut upd = Vec::new();
        for n in &next.nodes {
            match old.get(n.id.as_str()) {
                None => add.push(n.to_json()),
                Some(o) if !o.same(n) => upd.push(n.to_json()),
                _ => {}
            }
        }
        let del: Vec<Json> = self.nodes.iter().filter(|n| !new_ids.contains(n.id.as_str())).map(|n| Json::from(n.id.as_str())).collect();
        let olde: HashMap<&str, &Edge> = self.edges.iter().map(|e| (e.id.as_str(), e)).collect();
        let new_e: std::collections::HashSet<&str> = next.edges.iter().map(|e| e.id.as_str()).collect();
        let mut eadd = Vec::new();
        for e in &next.edges {
            match olde.get(e.id.as_str()) {
                Some(o) if o.same(e) => {}
                _ => eadd.push(e.to_json()),
            }
        }
        let edel: Vec<Json> = self.edges.iter().filter(|e| !new_e.contains(e.id.as_str())).map(|e| Json::from(e.id.as_str())).collect();
        let meta_changed = self.source != next.source || self.style != next.style || self.title != next.title || self.family != next.family || self.timeline != next.timeline;
        if add.is_empty() && upd.is_empty() && del.is_empty() && eadd.is_empty() && edel.is_empty() && !meta_changed {
            return None;
        }
        let mut d = Json::object();
        for (k, v) in [("add", add), ("upd", upd), ("del", del), ("eset", eadd), ("edel", edel)] {
            if !v.is_empty() {
                d.insert(k, Json::Array(v));
            }
        }
        if meta_changed {
            d.insert("source", next.source.as_str());
            d.insert("style", next.style.as_str());
            d.insert("title", next.title.as_str());
            d.insert("family", next.family.as_str());
            d.insert("timeline", match next.timeline {
                Some((n, at)) => obj! { "count" => n, "position" => at },
                None => Json::Null,
            });
        }
        Some(d)
    }

    /// Apply a delta made by `diff` (the client does the same in JavaScript).
    pub fn apply(&mut self, d: &Json) {
        let ids = |k: &str| -> Vec<String> { d.get(k).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|v| v.as_str().map(str::to_string)).collect() };
        let del = ids("del");
        self.nodes.retain(|n| !del.contains(&n.id));
        for u in d.get("upd").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Node::from_json) {
            if let Some(n) = self.nodes.iter_mut().find(|n| n.id == u.id) {
                *n = u;
            }
        }
        for a in d.get("add").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Node::from_json) {
            self.nodes.push(a);
        }
        let edel = ids("edel");
        self.edges.retain(|e| !edel.contains(&e.id));
        for e in d.get("eset").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(Edge::from_json) {
            match self.edges.iter_mut().find(|x| x.id == e.id) {
                Some(x) => *x = e,
                None => self.edges.push(e),
            }
        }
        if d.get("source").is_some() {
            let s = |k: &str| d.get(k).and_then(Json::as_str).unwrap_or("").to_string();
            self.source = s("source");
            self.style = s("style");
            self.title = s("title");
            self.family = s("family");
            self.timeline = d.get("timeline").and_then(|t| Some((t.get("count")?.as_i64()? as usize, t.get("position")?.as_i64()? as usize)));
        }
    }
}

/// Quantise to the millimetre so tiny float noise is not a change.
fn q(v: f32) -> Json {
    Json::Float(((v as f64) * 1000.0).round() / 1000.0)
}

/// Values to three significant digits (panels: enough to read, small on the wire).
fn sig(v: f32) -> Json {
    if !v.is_finite() || v == 0.0 {
        return Json::Float(0.0);
    }
    let m = 10f64.powi(2 - (v.abs() as f64).log10().floor() as i32);
    Json::Float(((v as f64) * m).round() / m)
}

/// Downsample a rows × cols grid (mean of blocks) until it fits `MAX_VALUES`.
pub fn fit_grid(rows: usize, cols: usize, v: &[f32]) -> (usize, usize, Vec<f32>) {
    let (rows, cols) = (rows.max(1), cols.max(1));
    if rows * cols <= MAX_VALUES {
        // Exact values; a last partial row is padded with zeros.
        let mut out = v[..v.len().min(rows * cols)].to_vec();
        out.resize(rows * cols, 0.0);
        return (rows, cols, out);
    }
    let k = ((rows * cols) as f32 / MAX_VALUES as f32).sqrt().ceil().max(1.0) as usize;
    let (r2, c2) = (rows.div_ceil(k), cols.div_ceil(k));
    let mut out = vec![0f32; r2 * c2];
    let mut n = vec![0f32; r2 * c2];
    for r in 0..rows {
        for c in 0..cols {
            if let Some(x) = v.get(r * cols + c) {
                out[(r / k) * c2 + c / k] += x;
                n[(r / k) * c2 + c / k] += 1.0;
            }
        }
    }
    for (o, n) in out.iter_mut().zip(n) {
        *o /= n.max(1.0);
    }
    (r2, c2, out)
}

fn q3(p: [f32; 3]) -> Json {
    Json::Array(p.iter().map(|v| q(*v)).collect())
}

pub fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

fn unhex(s: &str) -> Option<[u8; 3]> {
    let s = s.strip_prefix('#')?;
    if s.len() != 6 {
        return None;
    }
    let b = |i: usize| u8::from_str_radix(s.get(i..i + 2)?, 16).ok();
    Some([b(0)?, b(2)?, b(4)?])
}

fn intern(k: &str) -> &'static str {
    match k {
        "token" => "token",
        "layer" => "layer",
        "head" => "head",
        "unit" => "unit",
        "panel" => "panel",
        "label" => "label",
        "block" => "block",
        "patch" => "patch",
        "map" => "map",
        "point" => "point",
        "expert" => "expert",
        "kv" => "kv",
        "logit" => "logit",
        "step" => "step",
        "group" => "group",
        "stream" => "stream",
        "field" => "field",
        "terrain" => "terrain",
        "neuron" => "neuron",
        "char" => "char",
        "merge" => "merge",
        "cloud" => "cloud",
        "estar" => "estar",
        "nbr" => "nbr",
        "traj" => "traj",
        "peak" => "peak",
        "marker" => "marker",
        "portal" => "portal",
        "sample" => "sample",
        "text" => "text",
        "output" => "output",
        "byte" => "byte",
        "vocab" => "vocab",
        "lens" => "lens",
        "settle" => "settle",
        // The processes of life (the Bioinformatics view's Life tab).
        "base" => "base",
        "backbone" => "backbone",
        "enzyme" => "enzyme",
        "ribosome" => "ribosome",
        "trna" => "trna",
        "amino" => "amino",
        "lariat" => "lariat",
        "band" => "band",
        "copy" => "copy",
        _ => "star",
    }
}

/// A scene for any model: its layers as a tower of slabs (with the chosen layer lit), for views
/// that have no 3-D scene of their own.
pub fn layer_tower(source: &str, title: &str, layers: usize, chosen: Option<usize>, heads: usize) -> Scene {
    let n = layers.clamp(1, 512);
    let step = (1.6 / n as f32).clamp(0.012, 0.12);
    let mut nodes = Vec::with_capacity(n + 1 + heads.min(64));
    nodes.push(Node::cube("embed", "block", [0.0, 0.0, 0.0], [0.32, step * 0.3, 0.32], [110, 120, 140]).label("embedding"));
    for l in 0..n {
        let lit = chosen == Some(l);
        let c = if lit { [255, 176, 64] } else { tint(l as f32 / n as f32) };
        nodes.push(Node::cube(format!("L{l}"), "layer", [0.0, (l + 1) as f32 * step, 0.0], [0.3, step * 0.35, 0.3], c).label(format!("layer {l}")).pick(Pick { layer: Some(l), ..Default::default() }).alpha(if lit { 1.0 } else { 0.8 }));
    }
    if let Some(l) = chosen.filter(|l| *l < n) {
        let y = (l + 1) as f32 * step;
        let h = heads.min(64);
        for i in 0..h {
            let a = i as f32 / h.max(1) as f32 * std::f32::consts::TAU;
            nodes.push(Node::sphere(format!("H{l}.{i}"), "head", [0.42 * a.cos(), y, 0.42 * a.sin()], 0.018, [120, 200, 255]).label(format!("head {i}")).pick(Pick { layer: Some(l), head: Some(i), ..Default::default() }));
        }
    }
    let edges = (0..n).map(|l| Edge::new(format!("r{l}"), if l == 0 { "embed".to_string() } else { format!("L{}", l - 1) }, format!("L{l}"), 0.3, [140, 150, 170])).collect();
    Scene { source: source.into(), style: "layers".into(), title: title.into(), family: "layers".into(), nodes, edges, timeline: None }
}

/// A cool-to-warm tint along a 0..1 position.
pub fn tint(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [(60.0 + 140.0 * t) as u8, (120.0 + 60.0 * (1.0 - (2.0 * t - 1.0).abs())) as u8, (230.0 - 150.0 * t) as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Scene {
        layer_tower("Architecture", "tiny", 4, Some(1), 4)
    }

    #[test]
    fn json_round_trip() {
        let s = sample();
        let j = Json::parse(&s.to_json().to_compact()).unwrap();
        let back = Scene::from_json(&j);
        assert_eq!(back.nodes.len(), s.nodes.len());
        assert_eq!(back.to_json(), s.to_json());
        assert_eq!(back.nodes[2].pick.layer, Some(1));
    }

    #[test]
    fn diff_then_apply_reaches_the_new_scene() {
        let a = sample();
        let mut b = layer_tower("Architecture", "tiny", 5, Some(3), 2);
        b.timeline = Some((10, 4));
        b.edges.push(Edge::new("x", "L0", "L3", 0.9, [255, 0, 0]).arc(0.2));
        let d = a.diff(&b).expect("changed");
        let mut c = a.clone();
        c.apply(&Json::parse(&d.to_compact()).unwrap());
        let ids = |s: &Scene| s.nodes.iter().map(|n| n.id.clone()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids(&c), ids(&b));
        assert_eq!(c.timeline, Some((10, 4)));
        for n in &b.nodes {
            assert_eq!(c.nodes.iter().find(|x| x.id == n.id).unwrap().to_json(), n.to_json());
        }
        assert_eq!(c.edges.len(), b.edges.len());
        assert!(b.diff(&b).is_none());
    }

    #[test]
    fn float_noise_is_not_a_change() {
        let a = sample();
        let mut b = a.clone();
        b.nodes[1].p[0] += 0.00001;
        assert!(a.diff(&b).is_none());
    }
}
