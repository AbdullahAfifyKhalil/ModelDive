//! The 3-D world: one connected place you walk through along the model's own path — text →
//! tokenization → embedding → the layer stack → logit space → the sampler landscape → output —
//! every region built from real data of one prompt, with side wings that are portals into the
//! dedicated 3-D rooms (Model MRI weight room, Neuron biographies, Concept search, Thought
//! timeline, Embedding space, Loss landscape, Live's full model scene). A world map (the region
//! list over the stage) walks you to a region; the `go` action opens a room.
//!
//! The sampler landscape is live: temperature, top-k and top-p reshape the next-token
//! distribution you stand on (heights = probabilities after sampling rules, tokens cut by top-k /
//! top-p sink to the floor). The scene is public for the headset (`View::scene`).

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::model::{Controls, Record, Trace};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::f3d::{mix, rgb, scene_spec, Stage};
use super::f3d_thought::{lens_column, Column};
use super::mindbreaker::run as ask;
use super::relies_input::Field;
use super::world3d_rooms as rooms;
use super::world_any as any;
use super::{ActionSpec, View};
use crate::jobs::{Job, Stream};
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "3-D world";

/// Regions along the walk (−z), with the room each one's portal opens.
pub const REGIONS: [(&str, f32, &str); 7] = [
    (mark("Text"), 0.0, ""),
    (mark("Tokenization"), -1.2, "Tokenization space"),
    (mark("Embedding"), -2.6, "Embedding space"),
    (mark("Layers"), -4.0, "Live"),
    (mark("Logit space"), -6.2, "Thought timeline"),
    (mark("Sampler landscape"), -7.8, ""),
    (mark("Output"), -9.2, ""),
];

/// Side wings: rooms reached through portals beside the walk.
/// Round three moved Features, Time machine, Datasets 3-D, Architecture map, Agent lab and
/// Recordings inside the world (`world3d_rooms::ROOMS`); these still open their own view.
pub const WINGS: [(&str, f32, f32); 9] = [
    ("Model MRI", 1.6, -4.0),
    ("Neuron biographies", -1.6, -4.4),
    ("Concept search", -1.6, -3.4),
    ("Loss landscape", 1.6, -2.0),
    ("Embedding space", 1.6, -2.4),
    ("Math", -1.6, -7.8),
    ("Compare", -1.6, -9.2),
    // The Algorithms view gives a scene (`View::scene`): its rooms open through this door.
    ("Algorithms", 1.6, -9.2),
    // The Bioinformatics view gives a scene (`View::scene`): protein structure + landscapes open through this door.
    ("Bioinformatics", 1.6, -6.2),
];

/// The weight room beside the layer tower: (x, z) of its floor centre.
pub const WEIGHT_ROOM: [f32; 2] = [2.6, -4.6];

/// Sampling rules applied to logits: softmax(l / T), then top-k, then top-p (nucleus), renormalised.
pub fn sample_probs(logits: &[f32], t: f32, k: usize, p: f32) -> Vec<f32> {
    let t = t.max(1e-3);
    let m = logits.iter().copied().fold(f32::MIN, f32::max);
    let mut q: Vec<f32> = logits.iter().map(|l| ((l - m) / t).exp()).collect();
    let s: f32 = q.iter().sum();
    q.iter_mut().for_each(|v| *v /= s.max(1e-30));
    let mut order: Vec<usize> = (0..q.len()).collect();
    order.sort_by(|a, b| q[*b].total_cmp(&q[*a]));
    let mut keep = vec![false; q.len()];
    let mut acc = 0.0;
    for (r, &i) in order.iter().enumerate() {
        if (k > 0 && r >= k) || (r > 0 && acc >= p) {
            break;
        }
        keep[i] = true;
        acc += q[i];
    }
    let s: f32 = q.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| v).sum();
    q.iter().zip(&keep).map(|(v, k)| if *k { v / s.max(1e-30) } else { 0.0 }).collect()
}

/// What the world is built from: one prompt's real run.
#[derive(Clone, Debug, Default)]
pub struct Walk {
    pub ids: Vec<u32>,
    pub words: Vec<String>,
    /// Residual norm of the last token after every block.
    pub norms: Vec<f32>,
    /// Logit lens of the last position.
    pub lens: Column,
    /// Top 400 next tokens: (id, text, logit).
    pub top: Vec<(u32, String, f32)>,
    /// Embedding rows of the prompt (first 32 values).
    pub emb: Vec<Vec<f32>>,
    /// Matrix terrain of the embedding table: |w| averaged over a 24×24 grid of blocks.
    pub terrain: Vec<f32>,
    /// Int8 (per-row absmax) round-trip RMS error of 24 sampled embedding rows, and their RMS.
    pub quant: Vec<(f32, f32)>,
    /// Per attention layer, per head: the behaviour seen on this prompt (the headset's own
    /// `xr::families::head_roles`: index into `xr::families::ROLES`, share of tokens).
    pub head_roles: Vec<Vec<(u8, f32)>>,
}

/// Behaviour-based head roles from one recorded pass (`probs`: per attention layer heads × n × n).
pub fn roles_of(attention: &[Vec<f32>], ids: &[u32]) -> Vec<Vec<(u8, f32)>> {
    let n = ids.len();
    if n == 0 || attention.is_empty() {
        return Vec::new();
    }
    let per_pos: Vec<Vec<(usize, Vec<Vec<(usize, f32)>>)>> = (0..n)
        .map(|p| {
            attention
                .iter()
                .enumerate()
                .map(|(l, a)| {
                    let nh = a.len() / (n * n).max(1);
                    let heads = (0..nh)
                        .map(|h| {
                            let row = &a[h * n * n + p * n..h * n * n + p * n + p + 1];
                            let mut idx: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                            idx.sort_by(|x, y| y.1.total_cmp(&x.1));
                            idx.truncate(3);
                            idx
                        })
                        .collect();
                    (l, heads)
                })
                .collect()
        })
        .collect();
    let passes: Vec<(usize, &[(usize, Vec<Vec<(usize, f32)>>)])> = per_pos.iter().enumerate().map(|(p, v)| (p, v.as_slice())).collect();
    crate::xr::families::head_roles(&passes, ids, attention.len())
}

/// Real weight-room data from the embedding table: a 24×24 |w| terrain and int8 quantisation error.
pub fn weight_room(m: &modeldive_engine::model::Model) -> (Vec<f32>, Vec<(f32, f32)>) {
    const G: usize = 24;
    let (rows, cols) = (m.embed.rows, m.embed.cols);
    let mut terrain = vec![0f32; G * G];
    let mut quant = Vec::new();
    let mut r = vec![0f32; cols];
    for gi in 0..G {
        // One sampled row per block row keeps this cheap on 150k-row vocabularies.
        let ri = (gi * rows / G).min(rows.saturating_sub(1));
        m.embed.row(ri, &mut r);
        for gj in 0..G {
            let (a, b) = (gj * cols / G, ((gj + 1) * cols / G).max(gj * cols / G + 1).min(cols));
            terrain[gi * G + gj] = r[a..b].iter().map(|v| v.abs()).sum::<f32>() / (b - a).max(1) as f32;
        }
        let amax = r.iter().fold(0f32, |x, v| x.max(v.abs())).max(1e-12);
        let s = amax / 127.0;
        let err = (r.iter().map(|v| { let q = (v / s).round().clamp(-127.0, 127.0) * s; (q - v) * (q - v) }).sum::<f32>() / cols.max(1) as f32).sqrt();
        let rms = (r.iter().map(|v| v * v).sum::<f32>() / cols.max(1) as f32).sqrt();
        quant.push((err, rms));
    }
    (terrain, quant)
}

/// The world map: the walk's regions, then the rooms.
pub fn places() -> Vec<&'static str> {
    REGIONS.iter().map(|r| r.0).chain(rooms::ROOMS.iter().map(|r| r.0)).collect()
}

pub fn walk(e: &Engine, prompt: &str) -> Result<Walk, String> {
    let ids: Vec<u32> = e.tokenizer.with_start(e.tokenizer.encode(prompt)).into_iter().take(48).collect();
    if ids.is_empty() {
        return Err(tr("The prompt is empty."));
    }
    let d = e.model.hidden;
    let mut cache = e.model.new_cache();
    let mut t = Trace::default();
    let lg = e.model.forward(&ids, &mut cache, &Controls::default(), Record { states: true, attention: true, ..Default::default() }, &mut t).map_err(|x| x.to_string())?;
    let n = ids.len();
    let head_roles = roles_of(&t.attention, &ids);
    let norms = t.states.iter().skip(1).map(|s| s[(n - 1) * d..n * d].iter().map(|v| v * v).sum::<f32>().sqrt()).collect();
    let lens = lens_column(e, &t.states, n);
    let v = e.model.vocab;
    let last = &lg[(n - 1) * v..n * v];
    let mut idx: Vec<usize> = (0..v).collect();
    idx.sort_by(|a, b| last[*b].total_cmp(&last[*a]));
    let top = idx.into_iter().take(400).map(|i| (i as u32, e.tokenizer.decode(&[i as u32], false), last[i])).collect();
    let mut emb = Vec::new();
    for &i in &ids {
        let mut r = vec![0f32; e.model.embed.cols];
        e.model.embed.row((i as usize).min(e.model.embed.rows - 1), &mut r);
        r.truncate(32);
        emb.push(r);
    }
    let (terrain, quant) = weight_room(&e.model);
    Ok(Walk { words: ids.iter().map(|&i| e.tokenizer.decode(&[i], false)).collect(), ids, norms, lens, top, emb, terrain, quant, head_roles })
}

enum Msg {
    Walk(Box<Walk>),
    Failed(String),
}

enum RoomMsg {
    Weights(Box<rooms::Weights>),
    Training(Box<rooms::Training>),
    Cloud(Box<rooms::Cloud>),
    File(Result<Arc<modeldive_core::layout::Layout>, String>),
    Features(Box<rooms::Features>),
    Network(Box<rooms::Network>),
    /// The bay of the block the visitor walked up to.
    Bay(Box<rooms::Weights>),
    Failed(String),
}

pub struct World {
    prompt: String,
    temp: f32,
    top_k: f32,
    top_p: f32,
    walk: Option<Walk>,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    stage: Stage,
    region: Option<usize>,
    go: Option<String>,
    /// An empty room's "run it now": the view to open and run.
    run_view: Option<String>,
    /// Level of detail in the weight rooms: the bay follows the nearest block (job running).
    bay_stream: Option<Stream<RoomMsg>>,
    rooms: rooms::RoomsData,
    rooms_stream: Option<Stream<RoomMsg>>,
    rooms_rev: u64,
    rooms_next: bool,
    /// Block shown up close in the weight rooms (None = the middle block).
    focus_block: Option<usize>,
    checkpoints: Option<String>,
    live: rooms::Live,
    /// The way through a model that is not a language model.
    way: Option<Job<Arc<any::Way>>>,
    text: String,
    beside: String,
    which: Option<usize>,
    choosing: bool,
}

impl Default for World {
    fn default() -> Self {
        World { prompt: "The capital of France is".into(), temp: 1.0, top_k: 40.0, top_p: 0.9, walk: None, stream: None, error: None, start_next: false, stage: Stage::with_nav(), region: None, go: None, run_view: None, bay_stream: None, rooms: rooms::RoomsData::default(), rooms_stream: None, rooms_rev: 0, rooms_next: false, focus_block: None, checkpoints: None, live: rooms::Live::default(), way: None, text: String::new(), beside: String::new(), which: None, choosing: false }
    }
}

pub fn portal(id: &str, p: [f32; 3], room: &str, c: [u8; 3]) -> Node {
    let mut n = Node::cube(format!("portal:{id}"), "portal", p, [0.06, 0.09, 0.006], c).alpha(0.55).info(trf("Portal to {} (press go, or the world map)", &[&crate::lang::tr_dyn(room)]));
    n.label = crate::lang::tr_dyn(room);
    n
}

impl World {
    fn start(&mut self, e: Arc<Engine>) {
        self.error = None;
        let prompt = self.prompt.clone();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.2, tr("Running the prompt"));
                    match walk(&e, &prompt) {
                        Ok(w) => {
                            send(Msg::Walk(Box::new(w)));
                        }
                        Err(x) => {
                            send(Msg::Failed(x));
                        }
                    }
                },
                Msg::Failed,
            )
            .named(&tr("3-D world")),
        );
    }

    fn start_rooms(&mut self, e: Arc<Engine>, path: std::path::PathBuf, model: String) {
        self.rooms = rooms::RoomsData::default();
        self.rooms_rev += 1;
        let focus = self.focus_block.unwrap_or(e.model.layers() / 2);
        let (prompt, ck) = (self.prompt.clone(), self.checkpoints.clone());
        self.rooms_stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.0, tr("Mapping the file"));
                    let file = modeldive_core::layout::build(&path).map(Arc::new).map_err(|x| x.to_string());
                    let lay = file.as_ref().ok().cloned();
                    if !send(RoomMsg::File(file)) {
                        return;
                    }
                    p.set(0.05, tr("Reading the training results"));
                    if !send(RoomMsg::Training(Box::new(rooms::training(&model, ck.as_deref())))) || !send(RoomMsg::Network(Box::new(rooms::network(&model)))) {
                        return;
                    }
                    p.set(0.1, tr("Placing the dataset rows"));
                    if !send(RoomMsg::Cloud(Box::new(rooms::cloud(&e, &model)))) {
                        return;
                    }
                    p.set(0.15, tr("Opening the SAE and probes"));
                    if !send(RoomMsg::Features(Box::new(rooms::features(&e, &model, &prompt)))) {
                        return;
                    }
                    let w = rooms::weights(&e, lay.as_deref(), focus, &|f| {
                        p.set(0.2 + 0.8 * f, trf("Scanning block {} of {}", &[&((f * e.model.layers() as f32) as usize + 1), &e.model.layers()]));
                        !p.cancelled()
                    });
                    send(RoomMsg::Weights(Box::new(w)));
                },
                RoomMsg::Failed,
            )
            .named(&tr("3-D world rooms")),
        );
    }

    /// Walking up to a block in the weight rooms fills the bay with that block's spectra,
    /// neurons and raw weights (one job at a time; the eye within 0.6 of the block's row).
    fn approach(&mut self, e: &Arc<Engine>) {
        if let Some(s) = self.bay_stream.as_mut() {
            let open = s.pump();
            for m in std::mem::take(&mut s.items) {
                self.rooms_rev += 1;
                if let RoomMsg::Bay(b) = m {
                    if let Some(w) = self.rooms.weights.as_mut() {
                        w.focus = b.focus;
                        w.spectra = b.spectra;
                        w.neurons = b.neurons;
                        w.patch = b.patch;
                        w.patch_at = b.patch_at;
                    }
                }
            }
            if !open {
                self.bay_stream = None;
            }
            return;
        }
        let Some(w) = self.rooms.weights.as_ref() else { return };
        if self.rooms_stream.is_some() {
            return;
        }
        let eye = self.stage.s3.eye_now();
        let (ox, oz) = (rooms::ROOMS[0].1, rooms::ROOMS[0].2);
        let layers = e.model.layers();
        if (eye[0] - ox).abs() > 3.2 || layers == 0 {
            return;
        }
        let l = ((oz - eye[2]) / 0.5).round();
        if l < -1.0 || l > layers as f32 {
            return;
        }
        let l = (l.max(0.0) as usize).min(layers - 1);
        let near = (eye[2] - (oz - l as f32 * 0.5)).abs() < 0.6;
        if !near || l == w.focus {
            return;
        }
        let e = e.clone();
        self.bay_stream = Some(Stream::spawn(move |send, _| {
            let mut b = rooms::Weights::default();
            rooms::bay(&e, l, &mut b);
            send(RoomMsg::Bay(Box::new(b)));
        }));
    }

    fn pump_rooms(&mut self) {
        let Some(s) = self.rooms_stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            self.rooms_rev += 1;
            match m {
                RoomMsg::Weights(w) => self.rooms.weights = Some(*w),
                RoomMsg::Training(t) => self.rooms.training = Some(*t),
                RoomMsg::Cloud(c) => self.rooms.cloud = Some(*c),
                RoomMsg::File(Ok(l)) => self.rooms.file = Some(l),
                RoomMsg::File(Err(e)) => self.rooms.file_error = Some(e),
                RoomMsg::Features(f) => self.rooms.features = Some(*f),
                RoomMsg::Network(n) => self.rooms.network = Some(*n),
                RoomMsg::Bay(b) => {
                    if let Some(w) = self.rooms.weights.as_mut() {
                        w.focus = b.focus;
                        w.spectra = b.spectra;
                        w.neurons = b.neurons;
                        w.patch = b.patch;
                        w.patch_at = b.patch_at;
                    }
                }
                RoomMsg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.rooms_stream = None;
        }
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::Walk(w) => {
                    self.walk = Some(*w);
                    self.rooms_next = true;
                }
                Msg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn build(&self, ui: &Ui, e: &Engine) -> Scene {
        let th = ui.theme;
        let Some(w) = &self.walk else { return Scene::default() };
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let n = w.ids.len();
        let xs = |k: usize, span: f32| (k as f32 - (n as f32 - 1.0) / 2.0) * span / n.max(1) as f32;
        // Text: the prompt's words on the floor.
        for (k, word) in w.words.iter().enumerate() {
            let half = [0.6 / n as f32, 0.012, 0.045];
            let mut nd = Node::cube(format!("x{k}"), "text", [xs(k, 1.4), 0.012, 0.0], half, rgb(th.ink)).label(word.trim().to_string()).pick(Pick { token: Some(k), ..Default::default() });
            // What the word is to the model: the first numbers of its embedding stand on it.
            nd.cells = w.emb.get(k).map(|r| crate::xr::facade::tray(half, r)).unwrap_or_default();
            nodes.push(nd);
        }
        // Tokenization: the real structure, shrunk and placed in its region (no forest).
        let (tok, _) = super::space3d_tok::build_scene(th, e, None, &self.prompt, 0);
        let z0 = REGIONS[1].1;
        for mut nd in tok.nodes {
            nd.id = format!("k:{}", nd.id);
            nd.p = [nd.p[0] * 0.8, nd.p[1] * 0.8, nd.p[2] * 0.8 + z0];
            nd.size *= 0.8;
            if let Some(b) = nd.box_size.as_mut() {
                b.iter_mut().for_each(|v| *v *= 0.8);
            }
            nodes.push(nd);
        }
        for mut ed in tok.edges {
            ed.id = format!("k:{}", ed.id);
            ed.a = format!("k:{}", ed.a);
            ed.b = format!("k:{}", ed.b);
            edges.push(ed);
        }
        // Embedding: one panel per token with its row.
        let ze = REGIONS[2].1;
        for (k, r) in w.emb.iter().enumerate() {
            let mut p = Node::panel(format!("e{k}"), [xs(k, 1.6), 0.35, ze], 1.2 / n as f32, 0.2).heat(4, 8, r).info(trf("Embedding row of “{}” (first 32 values)", &[&w.words[k]]));
            p.pick = Pick { token: Some(k), unit: Some(w.ids[k] as usize), ..Default::default() };
            nodes.push(p);
            edges.push(Edge::new(format!("xe{k}"), format!("x{k}"), format!("e{k}"), 0.2, rgb(th.muted)));
        }
        // Layers: a tower of rings along the walk, sized by the residual norm, with the lens guess.
        let zl = REGIONS[3].1;
        let layers = w.norms.len().max(1);
        let nmax = w.norms.iter().copied().fold(1e-6, f32::max);
        for (l, nv) in w.norms.iter().enumerate() {
            let z = zl - l as f32 * (1.8 / layers as f32);
            let c = w.lens.cells.get(l);
            let mut s = Node::sphere(format!("L{l}"), "layer", [0.0, 0.4, z], 0.03 + 0.1 * nv / nmax, rgb(th.sequential(0.2 + 0.7 * c.map_or(0.0, |c| c.p_final)))).pick(Pick { layer: Some(l), ..Default::default() }).info(trf("Layer {}: residual norm {}, lens guess “{}” {}%", &[&(l + 1), &format!("{nv:.1}"), &c.map_or(String::new(), |c| c.top_text.clone()), &format!("{:.1}", c.map_or(0.0, |c| c.p_top) * 100.0)]));
            if l % 4 == 0 || l + 1 == layers {
                s.label = c.map_or(String::new(), |c| c.top_text.trim().to_string());
            }
            nodes.push(s);
            // Heads round the ring, coloured and named by what they did on this prompt.
            if let Some(hr) = w.head_roles.get(l) {
                let nh = hr.len().max(1);
                let rr = 0.05 + 0.1 * nv / nmax + 0.04;
                let mut count = [0usize; 7];
                for (h, (role, share)) in hr.iter().enumerate() {
                    let a = h as f32 / nh as f32 * std::f32::consts::TAU;
                    let ri = (*role as usize).min(6);
                    count[ri] += 1;
                    let name = crate::lang::tr_dyn(crate::xr::families::ROLES[ri]);
                    nodes.push(Node::sphere(format!("L{l}:h{h}"), "head", [rr * a.cos(), 0.4 + rr * a.sin(), z], 0.006 + 0.008 * share, rgb(th.palette[ri % th.palette.len()])).pick(Pick { layer: Some(l), head: Some(h), ..Default::default() }).info(trf("Layer {} head {}: {} on {} of this prompt's tokens", &[&(l + 1), &h, &name, &format!("{:.0}%", share * 100.0)])));
                }
                // Name the layer's most specific role (not diffuse) beside the ring.
                // Most heads rest on the sink: name the most common other role when there is one.
                let specific = count.iter().enumerate().filter(|(i, c)| *i != 1 && *i != 6 && **c > 0).max_by_key(|x| *x.1);
                let pick = specific.or_else(|| count.iter().enumerate().take(6).max_by_key(|x| *x.1));
                if let Some((ri, c)) = pick.filter(|x| *x.1 > 0 && (l % 3 == 0 || l + 1 == layers)) {
                    nodes.push(Node::sphere(format!("L{l}:roles"), "section", [rr + 0.05, 0.4, z], 0.002, rgb(th.ink2)).label(trf("{} × {}", &[c, &crate::lang::tr_dyn(crate::xr::families::ROLES[ri])])));
                }
            }
            if l > 0 {
                edges.push(Edge::new(format!("LL{l}"), format!("L{}", l - 1), format!("L{l}"), 0.6, rgb(th.series)));
            } else {
                edges.push(Edge::new("eL", format!("e{}", n - 1), "L0", 0.5, rgb(th.series)));
            }
        }
        // Logit space and the sampler landscape.
        let logits: Vec<f32> = w.top.iter().map(|t| t.2).collect();
        let raw = sample_probs(&logits, 1.0, 0, 1.0);
        let sampled = sample_probs(&logits, self.temp, self.top_k.round() as usize, self.top_p);
        let (zg, zs) = (REGIONS[4].1, REGIONS[5].1);
        let lmax = logits.first().copied().unwrap_or(1.0);
        let lmin = logits.last().copied().unwrap_or(0.0);
        for (r, (id, text, l)) in w.top.iter().enumerate() {
            let a = r as f32 * 2.399_963;
            let rad = 0.08 + 0.6 * ((r as f32 + 1.0) / 400.0).sqrt();
            let v = (l - lmin) / (lmax - lmin).max(1e-6);
            let mut g = Node::sphere(format!("g{r}"), "logit", [rad * a.cos(), 0.15 + 0.3 * v, zg + rad * a.sin()], 0.006 + 0.012 * v, rgb(th.sequential(0.15 + 0.8 * v))).pick(Pick { unit: Some(*id as usize), ..Default::default() }).info(trf("“{}”: logit {}, probability {}%", &[text, &format!("{l:.2}"), &format!("{:.2}", raw[r] * 100.0)]));
            if r < 6 {
                g.label = text.trim().to_string();
            }
            nodes.push(g);
            let h = 0.02 + 0.9 * sampled[r].sqrt();
            let kept = sampled[r] > 0.0;
            let mut s = Node::cube(format!("s{r}"), "sample", [rad * a.cos(), if kept { h / 2.0 } else { 0.004 }, zs + rad * a.sin()], [0.012, if kept { h / 2.0 } else { 0.004 }, 0.012], if kept { mix(th.series, th.selection, sampled[r].sqrt()) } else { rgb(th.muted) }).pick(Pick { unit: Some(*id as usize), ..Default::default() }).info(trf("“{}”: {}% after temperature {}, top-k {}, top-p {}{}", &[text, &format!("{:.2}", sampled[r] * 100.0), &format!("{:.2}", self.temp), &(self.top_k.round() as usize), &format!("{:.2}", self.top_p), &if kept { String::new() } else { format!(" {}", tr(" (cut)").trim_start()) }]));
            if r < 6 && kept {
                s.label = text.trim().to_string();
            }
            nodes.push(s);
        }
        if let Some((id, text, _)) = w.top.first() {
            nodes.push(Node::sphere("out", "output", [0.0, 0.3, REGIONS[6].1], 0.05, rgb(th.selection)).label(text.trim().to_string()).pick(Pick { unit: Some(*id as usize), ..Default::default() }).info(trf("Most likely next token “{}”", &[text])));
            edges.push(Edge::new("Lg", format!("L{}", layers - 1), "g0", 0.6, rgb(th.series)));
            edges.push(Edge::new("gs", "g0", "s0", 0.6, rgb(th.series)));
            edges.push(Edge::new("so", "s0", "out", 0.8, rgb(th.selection)).arc(0.1));
        }
        // Math at the part it describes, with live numbers.
        nodes.push(Node::sphere("math:sample", "math", [0.9, 0.7, REGIONS[5].1], 0.008, rgb(th.ink2)).label(format!("p = softmax(z / {:.2}), top-k {}, top-p {:.2}", self.temp, self.top_k.round(), self.top_p)));
        if let Some(nv) = w.norms.last() {
            nodes.push(Node::sphere("math:resid", "math", [0.9, 0.7, REGIONS[3].1], 0.008, rgb(th.ink2)).label(format!("h(l+1) = h(l) + attn + mlp, |h(L)| = {nv:.1}")));
        }
        // Portals: one at each region with a room, and the side wings.
        for (name, z, room) in REGIONS {
            nodes.push(Node::sphere(format!("sign:{name}"), "label", [-0.9, 0.7, z], 0.008, rgb(th.muted)).label(crate::lang::tr_dyn(name)));
            if !room.is_empty() {
                nodes.push(portal(room, [-0.9, 0.3, z], room, rgb(th.palette[5])));
            }
        }
        for (room, x, z) in WINGS {
            nodes.push(portal(&format!("wing:{room}"), [x, 0.3, z], room, rgb(th.palette[6])));
        }
        rooms::build(&mut nodes, &mut edges, th, &self.rooms, &self.live, w.norms.len());
        Scene { source: SOURCE.into(), style: "world".into(), title: tr("3-D world"), family: "text".into(), nodes, edges, timeline: None }
    }

    fn walk_to(&mut self, k: usize) {
        if let Some((_, x, z)) = k.checked_sub(REGIONS.len()).and_then(|r| rooms::ROOMS.get(r)) {
            let mut a = Json::object();
            a.insert("x", *x as f64);
            a.insert("y", 1.5);
            a.insert("z", (*z + 3.4) as f64);
            a.insert("ids", Json::Array(Vec::new()));
            a.insert("look_yaw", std::f64::consts::PI);
            a.insert("look_pitch", -0.32);
            let _ = self.stage.s3.op("walk", &a);
            self.region = Some(k);
            return;
        }
        if let Some((_, z, _)) = REGIONS.get(k) {
            let mut a = Json::object();
            a.insert("x", 0.0);
            a.insert("y", 0.45);
            a.insert("z", (*z + 0.9) as f64);
            a.insert("ids", Json::Array(Vec::new()));
            let _ = self.stage.s3.op("walk", &a);
            self.region = Some(k);
        }
    }
}

/// The open model is one of the kinds that are walked through by `world_any`.
fn other(ctx: &Ctx) -> bool {
    ctx.model.as_ref().is_some_and(|m| !matches!(m.kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown))
}

impl World {
    fn seen(&self) -> Option<&Arc<any::Way>> {
        self.way.as_ref().and_then(|j| j.result.as_ref()).and_then(|r| r.as_ref().ok())
    }

    fn walk_way(&mut self, k: usize) {
        let Some((e, to)) = self.seen().map(|w| any::stand(w, k)) else { return };
        let d = [0, 1, 2].map(|i| f64::from(to[i] - e[i]));
        let _ = self.stage.s3.op("walk", &obj! { "x" => f64::from(e[0]), "y" => f64::from(e[1]), "z" => f64::from(e[2]), "look_yaw" => d[0].atan2(d[2]), "look_pitch" => d[1].atan2(d[0].hypot(d[2])), "ids" => Json::Array(Vec::new()) });
        self.region = Some(k);
    }

    /// The page for every model that is not a language model.
    fn draw_way(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        use crate::components::act;
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("3-D world"), &tr("Walk through the model: from what it reads, past a wall for every layer with the numbers it really handed on, to its answer."));
        let Some(m) = ctx.model.as_mut() else { return };
        let b = match ask::body(m) {
            ask::Got::Ready(b) => b,
            ask::Got::Loading(k, s) => return super::working(ui, body, &s, k),
            ask::Got::Failed(e) => return super::error(ui, body, &e),
        };
        if let Some(j) = self.way.as_mut() {
            j.done();
        }
        let running = self.way.as_ref().filter(|j| j.result.is_none()).map(|j| j.progress.get());
        let (field, second, counted) = any::fields(&b);
        let mut run = std::mem::take(&mut self.start_next);
        // A text to begin with, so that the first press shows something.
        if field == Field::Text && self.text.is_empty() {
            self.text = "The weather is nice today, and the children play outside.".into();
        }
        let (n, of) = self.seen().map_or((0, 0), |w| (w.reading.which, w.reading.choices));
        let step = counted.filter(|_| of > 1);
        let file = matches!(field, Field::Picture | Field::Sound | Field::Table);
        let (go, choose) = (tr("Build the world"), tr("Choose…"));
        let gw = super::button_width(ui, &go, 120.0);
        let (sw, pw) = (if step.is_some() { 176.0 } else { 0.0 }, if file { ui.button_width(&choose) + 8.0 } else { 0.0 });
        let (mut x, y) = (0.0, body.y);
        if field != Field::None {
            let all = (body.w - gw - sw - pw - 12.0).max(80.0);
            let w = if second.is_some() { (all * 0.55).floor() } else { all };
            let hint = if file { tr("A file (blank: the model's own example)") } else { tr("The text it reads") };
            run |= act::text_field(ui, "build", id("world-text"), ui.at(body, 0.0, w, y, 30.0), &mut self.text, &hint);
            if let Some(hint) = second {
                run |= act::text_field(ui, "build", id("world-beside"), ui.at(body, w + 8.0, all - w - 8.0, y, 30.0), &mut self.beside, &tr(hint));
            }
            x = all + 8.0;
            if file {
                if act::button(ui, "build", ui.at(body, x, pw - 8.0, y, 30.0), &choose, ButtonKind::Normal) {
                    self.choosing = true;
                    modeldive_ui::request_open(false);
                }
                x += pw;
            }
        }
        if let Some(name) = step {
            let (prev, next) = if ui.state.rtl { ("›", "‹") } else { ("‹", "›") };
            if act::button_enabled(ui, "build", ui.at(body, x, 28.0, y, 30.0), prev, ButtonKind::Normal, n > 0 && running.is_none()) {
                (self.which, run) = (Some(n - 1), true);
            }
            ui.label_center(ui.at(body, x + 30.0, sw - 68.0, y, 30.0), &trf("{} {} of {}", &[&tr(name), &(n + 1), &of]), 12.0, Font::Medium, t.ink);
            if act::button_enabled(ui, "build", ui.at(body, x + sw - 36.0, 28.0, y, 30.0), next, ButtonKind::Normal, n + 1 < of && running.is_none()) {
                (self.which, run) = (Some(n + 1), true);
            }
        }
        run |= act::button_enabled(ui, "build", ui.at(body, body.w - gw, gw, y, 30.0), &go, crate::components::waiting::beside(self.error.is_none() && self.stage.s3.scene.is_none()), running.is_none());
        // The model's own example is walked through at once; a voice or a painter takes longer and waits.
        let quick = matches!(&b, ask::Body::Any(h) if !h.slow());
        run |= self.way.is_none() && (quick || std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1"));
        if run && running.is_none() {
            let q = ask::Question { text: self.text.trim().into(), other: self.beside.trim().into(), which: self.which, long: 4 };
            self.way = Some(Job::spawn_model(move |p| any::go(b, q, p)).named(&tr("3-D world")));
            ui.state.animating = true;
        }
        let stage = Rect::new(body.x, y + 40.0, body.w, (body.bottom() - y - 40.0).max(120.0));
        if let Some((k, s)) = running.clone().filter(|_| self.stage.s3.scene.is_none()) {
            return crate::components::waiting::working(ui, stage, crate::components::waiting::Ghost::World, 8, &s, k);
        }
        if let Some(Err(e)) = self.way.as_ref().and_then(|j| j.result.as_ref()) {
            return super::error(ui, ui.at(body, 0.0, body.w, stage.y, 80.0), e);
        }
        let Some(w) = self.seen().cloned() else {
            if self.stage.s3.scene.is_none() {
                self.start_next |= crate::components::waiting::stage(ui, stage, crate::components::waiting::Ghost::World, 8, &tr("Press Build the world: the model runs once, and what happened in it becomes a place to walk through."), "build", &go);
                return;
            }
            return self.stage.draw(ui, ctx, stage, &[], true);
        };
        let key = format!("way:{:p}:{}:{}", Arc::as_ptr(&w), t.dark, crate::lang::code());
        if key != self.stage.s3.key {
            let first = self.stage.s3.scene.is_none();
            let doors: Vec<&'static str> = any::DOORS.iter().copied().filter(|d| ctx.views_here.contains(d)).collect();
            self.stage.set(key, any::build(&w, t, &doors, SOURCE, tr("3-D world")), ui.input.time);
            if first {
                self.walk_way(0);
            }
        }
        // The three stops over the stage, and in a line what went in and what came out.
        let mw = 170.0f32.min(stage.w * 0.4);
        let map: Vec<Rect> = (0..any::STOPS.len()).map(|k| Rect::new(stage.right() - mw - 8.0, stage.y + 8.0 + k as f32 * 26.0, mw, 23.0)).collect();
        let out = w.reading.says.first().filter(|_| !w.reading.amount).map(|s| crate::util::ltr(format!("{} ({})", s.0, crate::util::percent(s.1.clamp(0.0, 1.0))))).or_else(|| (!w.reading.text.is_empty()).then(|| w.reading.text.clone()));
        let mut line = trf("{} of {} layers, one run in {} s", &[&w.floors.len(), &w.layers, &format!("{:.2}", w.reading.seconds)]);
        if let Some(o) = out {
            line = format!("{} · {line}", trf("Its answer: {}", &[&super::f3d::short(&o, 60)]));
        }
        let lw = (ui.text_width(&line, 12.0, Font::Medium) + 22.0).min(stage.w - 16.0);
        let lr = Rect::new(stage.x + 8.0, stage.bottom() - 26.0 - 58.0, lw, 24.0);
        let mut overlay = map.clone();
        overlay.push(lr);
        overlay.extend(self.stage.draw_controls_rects(stage));
        self.stage.draw(ui, ctx, stage, &overlay, running.is_some());
        self.stage.draw_controls(ui, stage);
        ui.canvas.fill_round_rect(lr, 6.0, t.surface.with_alpha(0.92));
        ui.label(lr.pad(11.0, 0.0, 6.0, 0.0), &line, 12.0, Font::Medium, t.ink);
        for (k, name) in any::STOPS.iter().enumerate() {
            let on = self.region == Some(k);
            ui.canvas.fill_round_rect(map[k], 5.0, if on { t.series.with_alpha(0.3) } else { t.surface.with_alpha(0.88) });
            let label = crate::lang::tr_dyn(name);
            ui.label(map[k].pad(8.0, 0.0, 4.0, 0.0), &format!("{} {label}", k + 1), 11.5, Font::Medium, t.ink);
            if ui.clicked(map[k]) | ui.a11y_control(modeldive_ui::a11y::Role::Button, map[k], &label, on) {
                self.walk_way(k);
            }
        }
    }
}

impl View for World {
    fn name(&self) -> &'static str {
        mark("3-D world")
    }
    fn group(&self) -> &'static str {
        "Look inside"
    }
    fn hint(&self) -> &'static str {
        mark("Walk through any model in one 3-D place: what it reads, every layer with its real numbers, and its answer")
    }
    fn applies(&self, _kind: crate::ModelKind) -> bool {
        true
    }
    fn wants_path(&self) -> bool {
        self.choosing
    }
    fn cancel_path(&mut self) {
        self.choosing = false;
    }
    fn path_chosen(&mut self, _ctx: &mut Ctx, path: &str) {
        self.choosing = false;
        self.text = path.into();
        self.start_next = true;
    }
    fn busy(&self) -> bool {
        self.stream.is_some() || self.rooms_stream.is_some() || self.rooms_next || self.way.as_ref().is_some_and(|w| w.result.is_none())
    }
    fn undo_depth(&self) -> usize {
        self.stage.undo_depth()
    }
    fn redo_depth(&self) -> usize {
        self.stage.redo_depth()
    }
    fn undo_label(&self) -> Option<String> {
        (self.stage.undo_depth() > 0).then(|| tr("3-D World edit"))
    }
    fn redo_label(&self) -> Option<String> {
        (self.stage.redo_depth() > 0).then(|| tr("3-D World edit"))
    }
    fn undo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.stage.undo().then(|| tr("3-D World edit"))
    }
    fn redo(&mut self, _ctx: &mut Ctx) -> Option<String> {
        self.stage.redo().then(|| tr("3-D World edit"))
    }
    fn reset(&mut self) {
        self.walk = None;
        self.stream = None;
        self.error = None;
        self.start_next = false;
        self.stage = Stage::with_nav();
        self.region = None;
        self.go = None;
        self.run_view = None;
        self.bay_stream = None;
        self.rooms = rooms::RoomsData::default();
        self.rooms_stream = None;
        self.rooms_rev = 0;
        self.rooms_next = false;
        self.focus_block = None;
        self.live = rooms::Live::default();
        self.way = None;
        (self.text, self.beside, self.which, self.choosing) = (String::new(), String::new(), None, false);
    }
    fn context(&self, ctx: &Ctx) -> String {
        if other(ctx) {
            let Some(w) = self.seen() else { return "3-D world: press Build the world to run the model once and walk from its input through every layer to its answer.".into() };
            let mut s = format!("3-D world, one run of the model: {} → {} layers → answer {}\n", w.reading.note, w.layers, w.reading.to_json().to_compact());
            if let Some(k) = self.region {
                s += &format!("You are at {}.\n", any::STOPS.get(k).copied().unwrap_or(""));
            }
            return s + &self.stage.stats();
        }
        let mut s = format!("3-D world for {:?}: regions {}. Sampler: temperature {:.2}, top-k {}, top-p {:.2}.\n", self.prompt, REGIONS.iter().map(|r| r.0).collect::<Vec<_>>().join(" → "), self.temp, self.top_k.round(), self.top_p);
        if let Some(w) = &self.walk {
            let p = sample_probs(&w.top.iter().map(|t| t.2).collect::<Vec<_>>(), self.temp, self.top_k.round() as usize, self.top_p);
            s += &format!("Next tokens after the sampling rules: {}\n", w.top.iter().zip(&p).take(8).map(|(t, q)| format!("{:?} {:.1}%", t.1, q * 100.0)).collect::<Vec<_>>().join(", "));
        }
        if let Some(k) = self.region {
            s += &format!("You are at {}.\n", places().get(k).copied().unwrap_or(""));
        }
        let r = &self.rooms;
        s += &format!("Rooms: weights {} matrices, training {} landscape points / {} loss steps / {} checkpoints, datasets {} rows, file {}, features {} / probes {}, agent-lab {} blocks, sessions {}, recordings {}.\n", r.weights.as_ref().map_or(0, |w| w.mats.len()), r.training.as_ref().map_or(0, |t| t.land.len()), r.training.as_ref().map_or(0, |t| t.curve.len()), r.training.as_ref().map_or(0, |t| t.drift.len()), r.cloud.as_ref().map_or(0, |c| c.rows.len()), r.file.as_ref().map_or("-".to_string(), |l| format!("{} regions", l.files.iter().map(|f| f.regions.len()).sum::<usize>())), r.features.as_ref().map_or(0, |f| f.feats.len()), r.features.as_ref().map_or(0, |f| f.probes.len()), r.network.as_ref().map_or(0, |n| n.nodes.len()), self.live.sessions.len(), self.live.ghosts.len());
        if let Some(f) = r.features.as_ref() {
            for (p, d) in f.probes.iter().zip(&f.probe_dirs) {
                s += &format!("Probe {:?} (best layer {}, held-out {:.0}%): {}.\n", p.0, p.1, p.2 * 100.0, d.as_ref().map_or("no stored direction".to_string(), |d| format!("beam to ({:.2}, {:.2}, {:.2}), best feature cosine {:.3}, points to {}", d.0[0], d.0[1], d.0[2], d.1, d.2.join(" "))));
            }
        }
        if let Some(t) = r.training.as_ref() {
            if !t.ck_path.is_empty() {
                s += &format!("Optimiser path on the landscape (checkpoint α β off-plane): {}.\n", t.ck_path.iter().map(|(l, _, a, b, o)| format!("{l} {a:.4} {b:.4} {o:.3}")).collect::<Vec<_>>().join("; "));
            }
            if !t.ck_note.is_empty() {
                s += &format!("Optimiser path: {}.\n", t.ck_note);
            }
        }
        if let Some(f) = &self.stage.nav.focus {
            s += &format!("Focused on {f}.\n");
        }
        s + &self.stage.stats()
    }
    fn data(&self, ctx: &Ctx) -> Json {
        if other(ctx) {
            return self.seen().map_or(Json::Null, |w| any::to_json(w));
        }
        let Some(w) = &self.walk else { return Json::Null };
        let p = sample_probs(&w.top.iter().map(|t| t.2).collect::<Vec<_>>(), self.temp, self.top_k.round() as usize, self.top_p);
        obj! {
            "regions" => Json::Array(REGIONS.iter().map(|r| Json::from(r.0)).collect()),
            "tokens" => Json::Array(w.words.iter().map(|t| Json::from(t.clone())).collect()),
            "residual_norms" => Json::Array(w.norms.iter().map(|v| Json::from(*v as f64)).collect()),
            "weight_room" => obj! { "terrain_max" => w.terrain.iter().copied().fold(0f32, f32::max) as f64, "int8_rel_error_mean" => (w.quant.iter().map(|(e, r)| e / r.max(1e-12)).sum::<f32>() / w.quant.len().max(1) as f32) as f64 },
            "rooms" => Json::Array(WINGS.iter().map(|r| Json::from(r.0)).collect()),
            "sampled" => Json::Array(w.top.iter().zip(&p).take(40).map(|(t, q)| obj! { "token" => t.1.clone(), "logit" => t.2 as f64, "p" => *q as f64 }).collect()),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("build", mark("Build the world"), "Run the open model once and build the 3-D world from what happened. Language models: `prompt`, then text, tokenization, embedding rows, layer tower, logit space, sampler landscape, output. Every other kind: what it reads, a wall for every layer with the numbers it really handed on, and its answer.").str("prompt", "The prompt or text. For pictures, sound and tables: the path of a file (blank: the model's own example).").str("other", "A second input, for kinds that take one (descriptions to choose between, a text to compare with).").int("which", "Which of the model's own examples (0-based): digit, row, user, node, moment.").long(),
            ActionSpec::new("sample", mark("Set the sampling rules"), "Reshape the sampler landscape: softmax(logits / temperature), then top-k, then top-p.").num("temperature", "0.05–3.").int("top_k", "0 = off, else 1–400.").num("top_p", "0.05–1."),
            ActionSpec::new("run_room", mark("Run it now"), "An empty room (Training wing, Datasets cloud, Features and probes, Agent-lab network, Recordings): open the view that fills it and run it.").str("room", "Room name.").req(),
            ActionSpec::new("go", mark("Go to a region or room"), "Walk to a region of the world (Text, Tokenization, Embedding, Layers, Logit space, Sampler landscape, Output), walk into a room inside the world (Weight rooms, Training wing, Datasets cloud, File building, Features and probes, Agent-lab network, Multi-model hall, Recordings); of a model that is not a language model: What it reads, Layers, Its answer; or open another view through its portal (a view name such as Model MRI).").str("to", "Region or view name.").req(),
            ActionSpec::new("rooms", mark("Set up the rooms"), "Rebuild the rooms inside the world: `focus_block` picks the block the weight rooms show up close (singular values, neurons, raw weights); `checkpoints` is a training run folder for the training wing's checkpoint drift.").int("focus_block", "Block index (0-based).").path("checkpoints", "Run folder with checkpoint-N folders."),
            scene_spec("The world: find a part, focus / step in / step out / back, pin board, saved viewpoints, select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "build" => {
                if let Some(p) = args.get("prompt").and_then(Json::as_str) {
                    if other(ctx) { self.text = p.to_string() } else { self.prompt = p.to_string() }
                }
                if let Some(p) = args.get("other").and_then(Json::as_str) {
                    self.beside = p.to_string();
                }
                if let Some(n) = args.get("which").and_then(Json::as_i64) {
                    self.which = Some(n.max(0) as usize);
                }
                self.start_next = true;
                Some("building the world".into())
            }
            "sample" => {
                if let Some(v) = args.get("temperature").and_then(Json::as_f64) {
                    self.temp = (v as f32).clamp(0.05, 3.0);
                }
                if let Some(v) = args.get("top_k").and_then(Json::as_i64) {
                    self.top_k = v.clamp(0, 400) as f32;
                }
                if let Some(v) = args.get("top_p").and_then(Json::as_f64) {
                    self.top_p = (v as f32).clamp(0.05, 1.0);
                }
                Some(format!("temperature {:.2}, top-k {}, top-p {:.2}", self.temp, self.top_k.round(), self.top_p))
            }
            "go" => {
                let to = args.get("to").and_then(Json::as_str).unwrap_or("").to_string();
                if other(ctx) {
                    if let Some(k) = any::STOPS.iter().position(|r| r.eq_ignore_ascii_case(&to) || crate::lang::tr_dyn(r).eq_ignore_ascii_case(&to)) {
                        self.walk_way(k);
                        return Some(format!("walked to {to}"));
                    }
                    self.go = Some(to.clone());
                    return Some(format!("opening {to}"));
                }
                if let Some(k) = places().iter().position(|r| r.eq_ignore_ascii_case(&to) || crate::lang::tr_dyn(r).eq_ignore_ascii_case(&to)) {
                    self.walk_to(k);
                    return Some(format!("walked to {to}"));
                }
                self.go = Some(to.clone());
                Some(format!("opening {to}"))
            }
            "run_room" => {
                let to = args.get("room").and_then(Json::as_str).unwrap_or("").to_string();
                let k = rooms::ROOMS.iter().position(|r| r.0.eq_ignore_ascii_case(&to) || crate::lang::tr_dyn(r.0).eq_ignore_ascii_case(&to))?;
                let view = rooms::RUN_IN[k]?;
                self.run_view = Some(view.to_string());
                Some(format!("running {view} for {to}"))
            }
            "rooms" => {
                if let Some(b) = args.get("focus_block").and_then(Json::as_i64) {
                    self.focus_block = Some(b.max(0) as usize);
                }
                if let Some(p) = args.get("checkpoints").and_then(Json::as_str) {
                    self.checkpoints = Some(p.to_string());
                }
                if other(ctx) {
                    return Some("error: these rooms belong to language models".into());
                }
                self.rooms_next = self.walk.is_some();
                Some("rebuilding the rooms".into())
            }
            "scene" => self.stage.op(args),
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.stage.scene()
    }
    fn apply(&mut self, _ctx: &mut Ctx, _target: &crate::workspace::Target) {
        if self.walk.is_some() {
            self.rooms_next = true;
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.pump();
        self.pump_rooms();
        self.live = rooms::Live::read(ctx);
        if let Some(v) = self.go.take() {
            if let Some(algo_id) = v.strip_prefix("algo:").and_then(|s| s.split_once(':')).map(|(_, id)| id) {
                ctx.go = Some(crate::workspace::Target { view: "Algorithms".into(), action: Some(("select".into(), obj! { "id" => algo_id })), ..Default::default() });
            } else {
                let prompt = (!other(ctx)).then(|| self.prompt.clone());
                ctx.go = Some(crate::workspace::Target { view: v, prompt, ..Default::default() });
            }
        }
        // Double-click a "run it now" pad, room door, or portal to enter it.
        if ui.input.double {
            if let Some(h) = self.stage.s3.hovered().map(str::to_string) {
                if let Some(k) = h.strip_prefix("run:R").and_then(|k| k.parse::<usize>().ok()) {
                    self.run_view = rooms::RUN_IN.get(k).copied().flatten().map(String::from);
                } else if let Some(k) = h.strip_prefix("door:").and_then(|k| k.parse::<usize>().ok()) {
                    self.walk_to(REGIONS.len() + k);
                } else if let Some(rest) = h.strip_prefix("portal:") {
                    self.go = Some(rest.strip_prefix("wing:").unwrap_or(rest).to_string());
                }
            }
        }
        if let Some(v) = self.run_view.take() {
            // The room rebuilds from the new results when the user walks back (rooms reread).
            self.rooms_next = true;
            ctx.go = Some(crate::workspace::Target { view: v, prompt: Some(self.prompt.clone()), run: true, ..Default::default() });
        }
        if other(ctx) {
            return self.draw_way(ui, ctx, r);
        }
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("3-D world"), &tr("Walk from tokens and embeddings up the layer tower into logit space and the live sampler landscape, with doors into weight, training, and dataset rooms."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        self.approach(&engine);
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.walk.is_none() && self.stream.is_none() && self.error.is_none() {
            self.start_next = true;
        }
        if ctx.go.is_none() && std::mem::take(&mut self.rooms_next) {
            if let Some(m) = &ctx.model {
                self.start_rooms(engine.clone(), m.path.clone(), super::f3d::model_name(ctx));
            }
        }
        let running = self.stream.is_some();
        let mut y = body.y;
        let bw = super::button_width(ui, &tr("Build the world"), 120.0);
        crate::components::act::text_field(ui, "build", id("world-prompt"), ui.at(body, 0.0, (body.w - bw - 12.0).max(100.0), y, 30.0), &mut self.prompt, &tr("Prompt"));
        if (crate::components::act::button_enabled(ui, "build", ui.at(body, body.w - bw, bw, y, 30.0), &tr("Build the world"), crate::components::waiting::beside(self.error.is_none() && self.walk.is_none()), !running) || std::mem::take(&mut self.start_next)) && !running {
            self.start(engine.clone());
        }
        y += 38.0;
        let third = (body.w - 24.0) / 3.0;
        let labels = [trf("Temperature {}", &[&format!("{:.2}", self.temp)]), trf("Top-k {}", &[&(self.top_k.round() as usize)]), trf("Top-p {}", &[&format!("{:.2}", self.top_p)])];
        for (i, l) in labels.iter().enumerate() {
            ui.label(ui.at(body, i as f32 * (third + 12.0), third, y, 16.0), l, 11.5, Font::Bold, t.ink2);
        }
        y += 18.0;
        crate::components::act::slider(ui, "sample", id("world-t"), ui.at(body, 0.0, third, y, 22.0), &mut self.temp, 0.05, 3.0);
        crate::components::act::slider(ui, "sample", id("world-k"), ui.at(body, third + 12.0, third, y, 22.0), &mut self.top_k, 0.0, 400.0);
        crate::components::act::slider(ui, "sample", id("world-p"), ui.at(body, 2.0 * (third + 12.0), third, y, 22.0), &mut self.top_p, 0.05, 1.0);
        y += 30.0;
        if let Some(e) = &self.error {
            return super::error(ui, ui.at(body, 0.0, body.w, y, 80.0), e);
        }
        let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
        if self.walk.is_none() {
            if running {
                return crate::components::waiting::working(ui, stage, crate::components::waiting::Ghost::World, engine.model.layers(), &tr("Running the prompt"), -1.0);
            }
            self.start_next |= crate::components::waiting::stage(ui, stage, crate::components::waiting::Ghost::World, engine.model.layers(), &tr(self.hint()), "build", &tr("Build the world"));
            return;
        }
        let key = format!("{}:{:.2}:{}:{:.2}:{}:{}:{}:{}", self.prompt, self.temp, self.top_k.round(), self.top_p, t.dark, self.rooms_rev, self.live.key(), crate::lang::code());
        if key != self.stage.s3.key {
            let first = self.stage.s3.scene.is_none();
            let s = self.build(ui, &engine);
            self.stage.set(key, s, ui.input.time);
            if first {
                self.walk_to(0);
            }
        }
        let mw = 170.0f32;
        let places = places();
        let map: Vec<Rect> = (0..places.len()).map(|k| Rect::new(stage.right() - mw - 8.0, stage.y + 8.0 + k as f32 * 22.0 + if k >= REGIONS.len() { 8.0 } else { 0.0 }, mw, 20.0)).collect();
        let here = self.region.and_then(|k| k.checked_sub(REGIONS.len()));
        let legend = if super::f3d_labels::legend() { here.map(|k| rooms::legend(k, t)).unwrap_or_default() } else { Vec::new() };
        let lh = 26.0 + 18.0 * legend.len() as f32;
        let lw = 330.0f32.min(stage.w * 0.5);
        let lr = Rect::new(stage.x + 8.0, stage.bottom() - lh - 66.0, lw, lh);
        let mut overlay = map.clone();
        overlay.push(lr);
        let ctl = self.stage.draw_controls_rects(stage);
        overlay.extend(ctl.iter().copied());
        self.stage.draw(ui, ctx, stage, &overlay, running || self.rooms_stream.is_some());
        self.stage.draw_controls(ui, stage);
        // "You are here" and the room's legend.
        if let Some(k) = self.region {
            ui.canvas.fill_round_rect(lr, 6.0, t.surface.with_alpha(0.94));
            ui.canvas.stroke_round_rect(lr, 6.0, 1.0, t.border);
            // The header toggles the legend (also the scene op `labels legend=…`).
            let tog = if super::f3d_labels::legend() { tr("Hide legend") } else { tr("Show legend") };
            let tw = ui.text_width(&tog, 10.5, Font::Medium) + 12.0;
            let rtl = ui.state.rtl || crate::lang::rtl();
            let tb = Rect::new(if rtl { lr.x + 6.0 } else { lr.right() - tw - 6.0 }, lr.y + 4.0, tw, 18.0);
            ui.label(tb, &tog, 10.5, Font::Medium, t.series);
            if ui.clicked(tb) | ui.a11y_control(modeldive_ui::a11y::Role::Button, tb, &tog, false) {
                let on = !super::f3d_labels::legend();
                super::f3d_labels::set_legend(on);
                super::f3d_labels::CHANGED.store(false, std::sync::atomic::Ordering::Relaxed);
                ctx.settings.legend_shown = on;
                ctx.settings.save();
            }
            // "You are here" in the space the toggle leaves.
            let here_r = if rtl { Rect::new(tb.right() + 6.0, lr.y + 4.0, lr.right() - tb.right() - 16.0, 18.0) } else { Rect::new(lr.x + 10.0, lr.y + 4.0, tb.x - lr.x - 16.0, 18.0) };
            ui.label(here_r, &trf("You are here: {}", &[&crate::lang::tr_dyn(places[k])]), 12.5, Font::Bold, t.ink);
            for (i, (c, text)) in legend.iter().enumerate() {
                let y = lr.y + 26.0 + i as f32 * 18.0;
                if rtl {
                    ui.canvas.fill_round_rect(Rect::new(lr.right() - 20.0, y + 3.0, 10.0, 10.0), 2.0, *c);
                    ui.label(Rect::new(lr.x + 10.0, y, lr.w - 36.0, 16.0), text, 11.0, Font::Medium, t.ink2);
                } else {
                    ui.canvas.fill_round_rect(Rect::new(lr.x + 10.0, y + 3.0, 10.0, 10.0), 2.0, *c);
                    ui.label(Rect::new(lr.x + 26.0, y, lr.w - 34.0, 16.0), text, 11.0, Font::Medium, t.ink2);
                }
            }
        }
        // The world map: regions and rooms over the stage, click to walk there.
        for (k, name) in places.iter().enumerate() {
            let rr = map[k];
            let on = self.region == Some(k);
            ui.canvas.fill_round_rect(rr, 4.0, if on { t.series.with_alpha(0.3) } else { t.surface.with_alpha(0.85) });
            let label = crate::lang::tr_dyn(name);
            ui.label(rr.pad(6.0, 0.0, 0.0, 0.0), &format!("{} {label}", k + 1), 11.0, Font::Medium, t.ink);
            if ui.clicked(rr) | ui.a11y_control(modeldive_ui::a11y::Role::Button, rr, &label, on) {
                self.walk_to(k);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wings_have_unique_rooms() {
        let mut v: Vec<&str> = WINGS.iter().map(|w| w.0).collect();
        v.sort();
        v.dedup();
        assert_eq!(v.len(), WINGS.len());
    }

    #[test]
    fn sampling_rules_cut_and_renormalise() {
        let l = [3.0, 2.0, 1.0, 0.0];
        let p = sample_probs(&l, 1.0, 2, 1.0);
        assert_eq!(p[2], 0.0);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let q = sample_probs(&l, 1.0, 0, 0.5);
        assert!(q[0] > 0.99 && q[1] == 0.0);
        let hot = sample_probs(&l, 100.0, 0, 1.0);
        assert!((hot[0] - hot[3]).abs() < 0.02);
    }
}
