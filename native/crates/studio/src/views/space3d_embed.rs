//! Embedding space (3-D): every vocabulary token of the real embedding matrix as a star in a
//! galaxy you can fly through. Principal components (our own `analysis::manifold::pca`, fitted on
//! an even sample of 8192 rows, then every row projected) give 20 coordinates per token: the
//! first three place it, k-means on all twenty (fitted on the sample) colours its cluster. Level
//! of detail: the first `points` ids (BPE ids follow merge order, roughly frequency) plus every
//! token in use; up to the whole vocabulary. On top: the prompt's tokens lit, each with its
//! trajectory through the layers (the residual stream after every block, centred and rescaled
//! into the galaxy's units, projected on the same axes) ending at the predicted next token;
//! nearest neighbours of a searched word (cosine over the full matrix); and analogy arrows
//! (a − b + c). The scene is public for the headset (`View::scene`).

use std::sync::Arc;

use modeldive_analysis::manifold;
use modeldive_core::{obj, Json};
use modeldive_engine::model::{Controls, Record, Trace};
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, ButtonKind, Font, Ui};

use super::f3d::{mix, model_name, rgb, scene_spec, short, Stage};
use super::{ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

use super::space3d_layout::{self as layout, Compare, Layout, Steer};

const SOURCE: &str = "Embedding space";
pub const DIMS: usize = 20;
const CLUSTERS: usize = 16;
/// Above this many drawn tokens the galaxy is one GPU point cloud rather than spheres.
const DENSE_FROM: usize = 30000;

/// The fitted galaxy: per token 20 PCA coordinates and a cluster.
#[derive(Clone, Debug, Default)]
pub struct Galaxy {
    pub vocab: usize,
    pub hidden: usize,
    pub mean: Vec<f32>,
    pub comps: Vec<f32>,
    pub ratio: Vec<f32>,
    pub coords: Vec<f32>,
    pub cluster: Vec<u8>,
    /// Scale that puts 99 % of tokens within radius 1.5.
    pub scale: f32,
    /// Mean row norm (for rescaling residual states).
    pub row_norm: f32,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Galaxy {
    /// 3-D position of a vector in embedding units.
    pub fn place(&self, v: &[f32]) -> [f32; 3] {
        let c: Vec<f32> = v.iter().zip(&self.mean).map(|(a, m)| a - m).collect();
        [0, 1, 2].map(|k| dot(&c, &self.comps[k * self.hidden..(k + 1) * self.hidden]) * self.scale)
    }
    pub fn pos(&self, id: usize) -> [f32; 3] {
        [0, 1, 2].map(|k| self.coords[id * DIMS + k] * self.scale)
    }
}

pub fn fit(e: &Engine, p: &crate::jobs::Progress) -> Result<Galaxy, String> {
    let emb = &e.model.embed;
    let (n, d) = (emb.rows, emb.cols);
    if n == 0 || d < 3 {
        return Err(tr("This model has no embedding table to show."));
    }
    p.set(0.05, tr("Fitting the principal axes on a sample"));
    let m = n.min(8192);
    let mut sample = vec![0f32; m * d];
    for (s, row) in sample.chunks_mut(d).enumerate() {
        emb.row(s * n / m, row);
    }
    let k = DIMS.min(d);
    let pc = manifold::pca(&sample, m, d, k);
    let km = manifold::kmeans(&pc.proj, m, k, CLUSTERS.min(m), 2, 7);
    p.set(0.3, tr("Placing every token"));
    let threads = std::thread::available_parallelism().map_or(4, |v| v.get()).clamp(1, 16);
    let chunk = n.div_ceil(threads);
    let parts: Vec<(Vec<f32>, Vec<u8>, f64)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                let (pc, km) = (&pc, &km);
                s.spawn(move || {
                    let mut row = vec![0f32; d];
                    let (mut c, mut cl, mut norm) = (Vec::new(), Vec::new(), 0f64);
                    for id in t * chunk..((t + 1) * chunk).min(n) {
                        emb.row(id, &mut row);
                        norm += dot(&row, &row).sqrt() as f64;
                        let x = manifold::project(&row, 1, d, &pc.mean, &pc.components, k);
                        let best = (0..km.centroids.len() / k).min_by(|a, b| {
                            let da: f32 = x.iter().zip(&km.centroids[a * k..(a + 1) * k]).map(|(u, v)| (u - v).powi(2)).sum();
                            let db: f32 = x.iter().zip(&km.centroids[b * k..(b + 1) * k]).map(|(u, v)| (u - v).powi(2)).sum();
                            da.total_cmp(&db)
                        });
                        let mut x = x;
                        x.resize(DIMS, 0.0);
                        c.extend(x);
                        cl.push(best.unwrap_or(0) as u8);
                    }
                    (c, cl, norm)
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let mut coords = Vec::with_capacity(n * DIMS);
    let mut cluster = Vec::with_capacity(n);
    let mut norm = 0f64;
    for (c, cl, nn) in parts {
        coords.extend(c);
        cluster.extend(cl);
        norm += nn;
    }
    let mut r: Vec<f32> = coords.chunks(DIMS).map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()).collect();
    r.sort_by(f32::total_cmp);
    let r99 = r.get(r.len() * 99 / 100).copied().unwrap_or(1.0).max(1e-9);
    let mut comps = pc.components.clone();
    comps.resize(DIMS.max(k) * d, 0.0);
    Ok(Galaxy { vocab: n, hidden: d, mean: pc.mean, comps, ratio: pc.ratio, coords, cluster, scale: 1.5 / r99, row_norm: (norm / n as f64) as f32 })
}

/// Cosine nearest neighbours of `v` over the whole embedding table.
pub fn nearest(e: &Engine, v: &[f32], k: usize, skip: &[u32]) -> Vec<(u32, f32)> {
    let emb = &e.model.embed;
    let vn = dot(v, v).sqrt().max(1e-12);
    let mut row = vec![0f32; emb.cols];
    let mut best: Vec<(u32, f32)> = Vec::new();
    for id in 0..emb.rows {
        emb.row(id, &mut row);
        let c = dot(&row, v) / (dot(&row, &row).sqrt().max(1e-12) * vn);
        if skip.contains(&(id as u32)) {
            continue;
        }
        if best.len() < k || c > best[best.len() - 1].1 {
            best.push((id as u32, c));
            best.sort_by(|a, b| b.1.total_cmp(&a.1));
            best.truncate(k);
        }
    }
    best
}

fn row_of(e: &Engine, id: u32) -> Vec<f32> {
    let mut v = vec![0f32; e.model.embed.cols];
    e.model.embed.row((id as usize).min(e.model.embed.rows - 1), &mut v);
    v
}

/// The prompt's trajectory: per token, its embedding then the residual after every block,
/// rescaled to embedding size; and the predicted next token.
pub fn trajectory(e: &Engine, prompt: &str) -> Result<(Vec<u32>, Vec<Vec<Vec<f32>>>, u32), String> {
    let ids: Vec<u32> = e.tokenizer.with_start(e.tokenizer.encode(prompt)).into_iter().take(32).collect();
    if ids.is_empty() {
        return Err(tr("The prompt is empty."));
    }
    let d = e.model.hidden;
    let mut cache = e.model.new_cache();
    let mut t = Trace::default();
    let lg = e.model.forward(&ids, &mut cache, &Controls::default(), Record { states: true, ..Default::default() }, &mut t).map_err(|x| x.to_string())?;
    let v = e.model.vocab;
    let last = &lg[(ids.len() - 1) * v..ids.len() * v];
    let next = (0..v).max_by(|a, b| last[*a].total_cmp(&last[*b])).unwrap_or(0) as u32;
    let per_token = (0..ids.len()).map(|k| t.states.iter().map(|s| s[k * d..(k + 1) * d].to_vec()).collect()).collect();
    Ok((ids, per_token, next))
}

enum Msg {
    Galaxy(Box<Galaxy>),
    Layout(Box<Layout>),
    Steered(Vec<Vec<Vec<f32>>>, u32),
    Compared(Box<Compare>),
    Path(Vec<u32>, Vec<Vec<Vec<f32>>>, u32),
    Failed(String),
}

#[derive(Default)]
pub struct EmbedSpace {
    points: usize,
    prompt: String,
    query: String,
    galaxy: Option<Arc<Galaxy>>,
    path: Option<(Vec<u32>, Vec<Vec<Vec<f32>>>, u32)>,
    /// Searched word: id and its neighbours.
    found: Option<(u32, Vec<(u32, f32)>)>,
    /// a − b + c → results.
    analogy: Option<([u32; 3], Vec<(u32, f32)>)>,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    stage: Stage,
    model: String,
    orbit: Option<Json>,
    /// 0 = PCA axes, 1 = UMAP (fitted on request).
    layout_kind: usize,
    layout: Option<Arc<Layout>>,
    /// Steering: words, layer, strength; the steered trail and its next token.
    steer_a: String,
    steer_b: String,
    steer_layer: f32,
    steer: Option<Steer>,
    steered: Option<(Vec<Vec<Vec<f32>>>, u32)>,
    /// The steering arrow is being dragged (shift-drag on its tip): pointer x at grab, strength then.
    grab: Option<(f32, f32)>,
    /// The tip's move while it is dragged without shift (a free 3-D direction), applied on release.
    free: Option<[f32; 3]>,
    compare: Option<Arc<Compare>>,
    /// Prompt position the app-wide clock (ws.clock) points at: its trail gets a portal ring.
    clock_token: Option<usize>,
    clock_rev: u64,
}

impl EmbedSpace {
    pub fn new_default() -> Self {
        EmbedSpace { points: std::env::var("MODELDIVE_EMBED_POINTS").ok().and_then(|v| v.parse().ok()).unwrap_or(30000), prompt: "The king and the queen walked to Paris".into(), query: "king".into(), steer_a: "queen".into(), steer_b: "king".into(), steer_layer: 8.0, ..Default::default() }
    }

    /// 3-D place of token `id` in the chosen layout.
    fn at(&self, g: &Galaxy, id: usize) -> [f32; 3] {
        match (&self.layout, self.layout_kind) {
            (Some(l), 1) => l.pos(id),
            _ => g.pos(id),
        }
    }

    /// 3-D place of a residual state (embedding units) in the chosen layout.
    fn place_state(&self, g: &Galaxy, v: &[f32]) -> [f32; 3] {
        match (&self.layout, self.layout_kind) {
            (Some(l), 1) => {
                let c: Vec<f32> = v.iter().zip(&g.mean).map(|(a, m)| a - m).collect();
                let x20: Vec<f32> = (0..DIMS).map(|k| if (k + 1) * g.hidden <= g.comps.len() { dot(&c, &g.comps[k * g.hidden..(k + 1) * g.hidden]) } else { 0.0 }).collect();
                l.place(&x20)
            }
            _ => g.place(v),
        }
    }

    fn start_layout(&mut self) {
        let Some(g) = self.galaxy.clone() else { return };
        self.stream = Some(
            Stream::spawn(
                move |send, p| {
                    p.set(0.1, tr("Fitting UMAP on a sample of tokens"));
                    let t0 = std::time::Instant::now();
                    let l = layout::umap(&g, 6000);
                    crate::recordings::push(SOURCE, &tr("Embedding galaxy"), "", 2, 1.0, "umap", &[("neighbours kept PCA %", l.kept_pca as f64 * 100.0), ("neighbours kept UMAP %", l.kept as f64 * 100.0), ("seconds", t0.elapsed().as_secs_f64())]);
                    send(Msg::Layout(Box::new(l)));
                },
            )
            .named(&tr("Embedding space")),
        );
    }

    fn start_steer(&mut self, e: Arc<Engine>) -> Result<String, String> {
        let Some((ids, _, _)) = &self.path else { return Err(tr("Map the embedding space first.")) };
        let a = Self::first_id(&e, &self.steer_a).ok_or_else(|| tr("A word has no token."))?;
        let b = Self::first_id(&e, &self.steer_b).ok_or_else(|| tr("A word has no token."))?;
        let strength = self.steer.as_ref().map_or(4.0, |s| s.strength);
        // A free turn stays while the same two tokens are steered.
        let (moved, extra) = match &self.steer {
            Some(o) if o.a == a && o.b == b => (o.moved, o.extra.clone()),
            _ => ([0.0; 3], Vec::new()),
        };
        let s = Steer { a, b, layer: (self.steer_layer.max(0.0) as usize).min(e.model.blocks.len().saturating_sub(1)), strength, moved, extra };
        self.steer = Some(s.clone());
        let ids = ids.clone();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.3, tr("Re-running the prompt with the steering vector"));
                    match layout::steered(&e, &ids, &s) {
                        Ok((st, next)) => {
                            send(Msg::Steered(st, next));
                        }
                        Err(x) => {
                            send(Msg::Failed(x));
                        }
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Embedding space")),
        );
        Ok(trf("Steering “{}” − “{}” after layer {}", &[&self.steer_a, &self.steer_b, &self.steer.as_ref().map_or(0, |s| s.layer)]))
    }

    fn start_compare(&mut self, a: Arc<Engine>, b: Arc<Engine>, name: String) {
        let Some(g) = self.galaxy.clone() else { return };
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    p.set(0.1, tr("Placing the second model's tokens"));
                    match fit(&b, p) {
                        Ok(gb) => {
                            send(Msg::Compared(Box::new(layout::compare(&a, &g, &b, &name, &gb, 20000))));
                        }
                        Err(x) => {
                            send(Msg::Failed(x));
                        }
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Embedding space")),
        );
    }

    fn start(&mut self, e: Arc<Engine>) {
        self.error = None;
        let prompt = self.prompt.clone();
        let have = self.galaxy.is_some();
        let model = self.model.clone();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    if !have {
                        let t0 = std::time::Instant::now();
                        match fit(&e, p) {
                            Ok(g) => {
                                crate::recordings::push(SOURCE, &tr("Embedding galaxy"), &model, 0, 0.8, "fit", &[("tokens", g.vocab as f64), ("variance in 3 axes %", g.ratio.iter().take(3).sum::<f32>() as f64 * 100.0), ("seconds", t0.elapsed().as_secs_f64())]);
                                if !send(Msg::Galaxy(Box::new(g))) {
                                    return;
                                }
                            }
                            Err(x) => {
                                send(Msg::Failed(x));
                                return;
                            }
                        }
                    }
                    p.set(0.9, tr("Tracing the prompt through the layers"));
                    match trajectory(&e, &prompt) {
                        Ok((ids, path, next)) => {
                            crate::recordings::push(SOURCE, &tr("Embedding galaxy"), &model, 1, 1.0, "prompt", &[("prompt tokens", ids.len() as f64)]);
                            crate::recordings::finish(SOURCE);
                            send(Msg::Path(ids, path, next));
                        }
                        Err(x) => {
                            send(Msg::Failed(x));
                        }
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Embedding space")),
        );
    }

    fn pump(&mut self) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::Galaxy(g) => self.galaxy = Some(Arc::new(*g)),
                Msg::Path(a, b, c) => self.path = Some((a, b, c)),
                Msg::Layout(l) => {
                    self.layout = Some(Arc::new(*l));
                    self.layout_kind = 1;
                }
                Msg::Steered(st, next) => self.steered = Some((st, next)),
                Msg::Compared(c) => self.compare = Some(Arc::new(*c)),
                Msg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
        }
    }

    fn first_id(e: &Engine, w: &str) -> Option<u32> {
        let spaced = format!(" {}", w.trim());
        e.tokenizer.encode(&spaced).first().copied().or_else(|| e.tokenizer.encode(w.trim()).first().copied())
    }

    fn find(&mut self, e: &Engine, word: &str) -> Result<String, String> {
        let id = Self::first_id(e, word).ok_or_else(|| tr("That word has no token."))?;
        let emb = &e.model.embed;
        let nn: Vec<(u32, f32)> = crate::xr::spaces::neighbours(&|i, o| emb.row(i, o), emb.rows, emb.cols, id as usize, 12).into_iter().map(|(i, c)| (i as u32, c)).collect();
        let s = format!("{:?} (id {id}) is nearest to {}", e.tokenizer.decode(&[id], false), nn.iter().map(|(i, c)| format!("{:?} {c:.3}", e.tokenizer.decode(&[*i], false))).collect::<Vec<_>>().join(", "));
        self.found = Some((id, nn));
        self.query = word.to_string();
        Ok(s)
    }

    fn analogy(&mut self, e: &Engine, a: &str, b: &str, c: &str) -> Result<String, String> {
        let ids = [a, b, c].map(|w| Self::first_id(e, w));
        let [Some(ia), Some(ib), Some(ic)] = ids else { return Err(tr("A word has no token.")) };
        let (va, vb, vc) = (row_of(e, ia), row_of(e, ib), row_of(e, ic));
        let v: Vec<f32> = va.iter().zip(&vb).zip(&vc).map(|((a, b), c)| a - b + c).collect();
        let nn = nearest(e, &v, 5, &[ia, ib, ic]);
        let s = format!("{a} − {b} + {c} ≈ {}", nn.iter().map(|(i, s)| format!("{:?} {s:.3}", e.tokenizer.decode(&[*i], false))).collect::<Vec<_>>().join(", "));
        self.analogy = Some(([ia, ib, ic], nn));
        Ok(s)
    }

    fn build(&self, ui: &Ui, e: &Engine) -> Scene {
        let th = ui.theme;
        let Some(g) = &self.galaxy else { return Scene::default() };
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut used: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if let Some((ids, _, next)) = &self.path {
            used.extend(ids.iter().copied());
            used.insert(*next);
        }
        if let Some((id, nn)) = &self.found {
            used.insert(*id);
            used.extend(nn.iter().map(|x| x.0));
        }
        if let Some((abc, nn)) = &self.analogy {
            used.extend(abc.iter().copied());
            used.extend(nn.iter().map(|x| x.0));
        }
        let n = self.points.min(g.vocab);
        let star = |id: u32, size: f32, lit: bool| {
            let i = id as usize;
            let c = th.palette[g.cluster[i] as usize % th.palette.len()];
            let text = e.tokenizer.decode(&[id], false);
            let mut nd = Node::sphere(format!("w{id}"), "token", self.at(g, i), size, if lit { rgb(th.selection) } else { mix(c, th.page, 0.25) }).alpha(if lit { 1.0 } else { 0.75 }).pick(Pick { unit: Some(i), ..Default::default() }).info(trf("Token {} “{}”: cluster {}, PCA ({}, {}, {})", &[&id, &text, &g.cluster[i], &format!("{:.2}", g.coords[i * DIMS]), &format!("{:.2}", g.coords[i * DIMS + 1]), &format!("{:.2}", g.coords[i * DIMS + 2])]));
            if lit {
                nd.label = text.trim().to_string();
            }
            nd
        };
        if n > DENSE_FROM {
            // The whole drawn vocabulary as one `cloud` (xr::spaces), drawn as GPU points: one
            // draw call instead of a sphere per token, so 151k tokens keep the frame rate.
            let mut xyz = Vec::with_capacity(n * 3);
            for i in 0..n {
                xyz.extend(layout::unflat(self.at(g, i)));
            }
            nodes.push(crate::xr::spaces::cloud(&xyz, &trf("{} tokens as points (pick one for its id)", &[&n])));
            // Invisible corners so framing the scene takes in the whole cloud, not only the lit parts.
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for i in (0..n).step_by(7) {
                let p = self.at(g, i);
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
            for c in 0..8 {
                let p = [0, 1, 2].map(|k| if c >> k & 1 == 1 { hi[k] } else { lo[k] } * 0.8);
                nodes.push(Node::sphere(format!("bound{c}"), "anchor", p, 0.0005, rgb(th.page)).alpha(0.0));
            }
        } else {
            for id in 0..n as u32 {
                if !used.contains(&id) {
                    nodes.push(star(id, 0.004, false));
                }
            }
        }
        for &id in &used {
            nodes.push(star(id, 0.012, true));
        }
        if let Some((ids, path, next)) = &self.path {
            let n_states = path.first().map_or(0, |p| p.len());
            for (k, states) in path.iter().enumerate() {
                let mut prev = format!("w{}", ids[k]);
                for (l, s) in states.iter().enumerate().skip(1) {
                    let norm = dot(s, s).sqrt().max(1e-9);
                    let v: Vec<f32> = s.iter().map(|x| x / norm * g.row_norm).collect();
                    let id = format!("r{k}_{l}");
                    let tl = l as f32 / n_states.max(1) as f32;
                    nodes.push(Node::sphere(id.clone(), "state", self.place_state(g, &v), 0.006, rgb(th.sequential(0.2 + 0.75 * tl))).pick(Pick { layer: Some(l - 1), token: Some(k), ..Default::default() }).info(trf("Token {} “{}” after layer {} (rescaled to embedding size)", &[&k, &e.tokenizer.decode(&[ids[k]], false), &l])));
                    edges.push(Edge::new(format!("rp{k}_{l}"), prev, id.clone(), 0.35, rgb(th.sequential(0.2 + 0.75 * tl))));
                    prev = id;
                }
                if k + 1 == path.len() {
                    edges.push(Edge::new("next", prev, format!("w{next}"), 0.9, rgb(th.selection)).arc(0.05));
                }
            }
        }
        // The app-wide clock's token: a portal ring round its first and last place.
        if let (Some(k), Some((ids, path, _))) = (self.clock_token, &self.path) {
            if let (Some(&tid), Some(states)) = (ids.get(k), path.get(k)) {
                let mut ring = Node::sphere(format!("clock:{k}"), "portal", self.at(g, tid as usize), 0.03, rgb(th.palette[6])).alpha(0.35).info(trf("Clock: token {} of the prompt (follows the shared clock)", &[&k]));
                ring.label = trf("Clock · token {}", &[&k]);
                nodes.push(ring);
                if let Some(s) = states.last() {
                    let norm = dot(s, s).sqrt().max(1e-9);
                    let v: Vec<f32> = s.iter().map(|x| x / norm * g.row_norm).collect();
                    nodes.push(Node::sphere(format!("clock:{k}:out"), "portal", self.place_state(g, &v), 0.02, rgb(th.palette[6])).alpha(0.35));
                }
            }
        }
        // Steering: the arrow b → a (shift-drag its tip to change the strength) and the steered trail.
        if let Some(st) = &self.steer {
            let t0 = self.at(g, st.a as usize);
            let tip = [0, 1, 2].map(|k| t0[k] + st.moved[k]);
            let base = self.at(g, st.b as usize);
            let mut t = Node::sphere("steer:tip", "steer", tip, 0.018 + 0.004 * st.strength.abs().min(10.0), rgb(th.warning)).info(trf("Steering vector “{}” − “{}” × {} after layer {}: shift-drag to change, release to re-run", &[&e.tokenizer.decode(&[st.a], false), &e.tokenizer.decode(&[st.b], false), &format!("{:.1}", st.strength), &st.layer]));
            t.info = format!("{}\n{}", t.info, if st.extra.is_empty() { tr("Drag the tip (no shift) to turn the direction freely in 3-D (PCA axes layout)") } else { trf("Turned freely by {} in the galaxy (through the three PCA axes)", &[&format!("{:.2}", (st.moved[0].powi(2) + st.moved[1].powi(2) + st.moved[2].powi(2)).sqrt())]) });
            t.label = trf("Steer × {}", &[&format!("{:.1}", st.strength)]);
            nodes.push(t);
            nodes.push(Node::sphere("steer:base", "steer", base, 0.01, rgb(th.warning)));
            edges.push(Edge::new("steer", "steer:base", "steer:tip", 1.0, rgb(th.warning)));
            if let (Some((st_path, next)), Some((ids, _, _))) = (&self.steered, &self.path) {
                for (k, states) in st_path.iter().enumerate() {
                    let mut prev = format!("w{}", ids[k]);
                    for (l, s) in states.iter().enumerate().skip(1) {
                        let norm = dot(s, s).sqrt().max(1e-9);
                        let v: Vec<f32> = s.iter().map(|x| x / norm * g.row_norm).collect();
                        let id = format!("s{k}_{l}");
                        nodes.push(Node::sphere(id.clone(), "state", self.place_state(g, &v), 0.005, rgb(th.warning)).alpha(0.8).pick(Pick { layer: Some(l - 1), token: Some(k), ..Default::default() }).info(trf("Steered: token {} after layer {}", &[&k, &l])));
                        edges.push(Edge::new(format!("sp{k}_{l}"), prev, id.clone(), 0.3, rgb(th.warning)));
                        prev = id;
                    }
                    if k + 1 == st_path.len() {
                        if !used.contains(next) {
                            nodes.push(star(*next, 0.012, true));
                        }
                        edges.push(Edge::new("steer:next", prev, format!("w{next}"), 0.9, rgb(th.warning)).arc(0.05));
                    }
                }
            }
        }
        // Second model, aligned (orthogonal Procrustes over shared ids).
        if let Some(c) = &self.compare {
            for (id, p) in &c.stars {
                nodes.push(Node::sphere(format!("m2:{id}"), "token2", *p, 0.003, rgb(th.diverge[0])).alpha(0.6).info(trf("{}: token {} (aligned)", &[&c.name, id])));
            }
        }
        if let Some((id, nn)) = &self.found {
            for (j, (o, c)) in nn.iter().enumerate() {
                edges.push(Edge::new(format!("nn{j}"), format!("w{id}"), format!("w{o}"), 0.2 + 0.8 * c.max(0.0), rgb(th.palette[4])));
            }
        }
        if let Some((abc, nn)) = &self.analogy {
            edges.push(Edge::new("an1", format!("w{}", abc[1]), format!("w{}", abc[0]), 0.9, rgb(th.diverge[1])));
            if let Some((r, _)) = nn.first() {
                edges.push(Edge::new("an2", format!("w{}", abc[2]), format!("w{r}"), 0.9, rgb(th.diverge[1])));
            }
        }
        Scene { source: SOURCE.into(), style: "embedding".into(), title: tr("Embedding space"), family: "text".into(), nodes, edges, timeline: None }
    }
}

impl View for EmbedSpace {
    fn name(&self) -> &'static str {
        mark("Embedding space")
    }
    fn group(&self) -> &'static str {
        "Model"
    }
    fn section(&self) -> super::Section {
        super::Section::Understand
    }
    fn hint(&self) -> &'static str {
        mark("Fly through every token of the vocabulary as a 3-D galaxy, with your prompt's path through the layers")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn syncs_workspace(&self) -> bool {
        true
    }
    fn reset(&mut self) {
        if let Some(s) = &self.stream {
            s.progress.cancel();
        }
        self.stream = None;
        self.galaxy = None;
        self.path = None;
        self.found = None;
        self.analogy = None;
        self.layout = None;
        self.layout_kind = 0;
        self.steer = None;
        self.steered = None;
        self.compare = None;
        self.clock_token = None;
        self.error = None;
        self.model.clear();
        self.start_next = false;
        self.stage.reset();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        let mut s = String::from("Embedding space. ");
        if let Some(g) = &self.galaxy {
            s += &format!("{} tokens × {} dims; 3 axes hold {:.1}% of the variance; {} shown.\n", g.vocab, g.hidden, g.ratio.iter().take(3).sum::<f32>() * 100.0, self.points.min(g.vocab));
        }
        if let Some((ids, _, next)) = &self.path {
            s += &format!("Prompt {:?}: {} tokens traced, predicted next id {next}.\n", self.prompt, ids.len());
        }
        if let Some((id, nn)) = &self.found {
            s += &format!("Searched id {id}: neighbours {:?}\n", nn);
        }
        if let Some(l) = &self.layout {
            s += &format!("Layout {}; neighbours kept (k=10, 6000-token sample): PCA axes {:.1}%, UMAP {:.1}%.\n", if self.layout_kind == 1 { "UMAP" } else { "PCA" }, l.kept_pca * 100.0, l.kept * 100.0);
        }
        if let (Some(st), Some((_, nx))) = (&self.steer, &self.steered) {
            s += &format!("Steering ids {} − {} × {:.1} after layer {}: next token id {} (plain {}).\n", st.a, st.b, st.strength, st.layer, nx, self.path.as_ref().map_or(0, |p| p.2));
            if !st.extra.is_empty() {
                s += &format!("Free turn of the direction: tip moved ({:.3}, {:.3}, {:.3}) in the galaxy.\n", st.moved[0], st.moved[1], st.moved[2]);
            }
        }
        if let Some(c) = &self.compare {
            s += &format!("Compared with {}: {} shared ids, {:.0}% same text, mean shift {:.3} after Procrustes (galaxy spread {:.3}, ratio {:.3}).\n", c.name, c.shared, c.same_text * 100.0, c.mean_shift, c.spread, c.mean_shift / c.spread.max(1e-9));
        }
        s + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let g = self.galaxy.as_ref();
        obj! {
            "tokens" => g.map(|g| g.vocab), "shown" => g.map(|g| self.points.min(g.vocab)),
            "variance_ratio" => g.map(|g| Json::Array(g.ratio.iter().map(|v| Json::from(*v as f64)).collect())),
            "found" => self.found.as_ref().map(|(id, nn)| obj! { "id" => *id as i64, "neighbours" => Json::Array(nn.iter().map(|(i, c)| obj! { "id" => *i as i64, "cosine" => *c as f64 }).collect()) }),
            "analogy" => self.analogy.as_ref().map(|(abc, nn)| obj! { "ids" => Json::Array(abc.iter().map(|v| Json::from(*v as i64)).collect()), "results" => Json::Array(nn.iter().map(|(i, c)| obj! { "id" => *i as i64, "cosine" => *c as f64 }).collect()) }),
            "prompt_ids" => self.path.as_ref().map(|p| Json::Array(p.0.iter().map(|v| Json::from(*v as i64)).collect())),
            "layout" => if self.layout_kind == 1 { "umap" } else { "pca" },
            "neighbours_kept" => self.layout.as_ref().map(|l| obj! { "pca" => l.kept_pca as f64, "umap" => l.kept as f64 }),
            "steer" => self.steer.as_ref().map(|st| obj! { "toward" => st.a as i64, "away" => st.b as i64, "layer" => st.layer as i64, "strength" => st.strength as f64, "steered_next" => self.steered.as_ref().map(|x| x.1 as i64), "plain_next" => self.path.as_ref().map(|p| p.2 as i64) }),
            "compare" => self.compare.as_ref().map(|c| obj! { "model" => c.name.as_str(), "shared" => c.shared as i64, "mean_shift" => c.mean_shift as f64, "spread" => c.spread as f64, "same_text" => c.same_text as f64 }),
            "clock_token" => self.clock_token.map(|k| k as i64),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("map", mark("Map the embedding space"), "Fit principal axes on the embedding table, place every token (20 coordinates, 16 k-means clusters), and trace `prompt` through the layers. Live, recorded.").str("prompt", "Prompt whose tokens are lit with their layer-by-layer path.").int("points", "How many tokens to draw (default 30000; up to the whole vocabulary).").long(),
            ActionSpec::new("find", mark("Find a word"), "Light a word's token and its 12 nearest neighbours by cosine over the whole embedding table, and fly the camera to it.").str("word", "The word.").req(),
            ActionSpec::new("analogy", mark("Analogy"), "a − b + c: the 5 nearest tokens to the vector, drawn as arrows.").str("a", "e.g. king").req().str("b", "e.g. man").req().str("c", "e.g. woman").req(),
            ActionSpec::new("layout", mark("Layout"), "Lay the galaxy out by the first three PCA axes or by UMAP (fitted on 6000 tokens, the rest placed through an HNSW index); reports neighbours kept for both.").choice("kind", "pca or umap", &["pca", "umap"]).req().long(),
            ActionSpec::new("steer", mark("Steer and re-run"), "Add (row(toward) − row(away)) × strength residual norms after `layer` and re-run the prompt; the steered trail and its next token are drawn beside the plain one.").str("toward", "e.g. queen").req().str("away", "e.g. king").req().int("layer", "Layer (default 8).").num("strength", "Residual norms (default 4).").long(),
            ActionSpec::new("compare", mark("Compare with a second model"), "Fit the first loaded extra session's embedding galaxy and align it to this one by orthogonal Procrustes over the shared token ids.").long(),
            scene_spec("The galaxy: select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        let s = |k: &str| args.get(k).and_then(Json::as_str).unwrap_or("").to_string();
        let engine = ctx.model.as_mut().and_then(|m| m.engine());
        match action {
            "map" => {
                if !s("prompt").is_empty() {
                    self.prompt = s("prompt");
                }
                if let Some(n) = args.get("points").and_then(Json::as_i64) {
                    self.points = n.clamp(100, 1_000_000) as usize;
                }
                self.path = None;
                self.start_next = true;
                Some("mapping".into())
            }
            "find" => {
                let e = engine?;
                let r = self.find(&e, &s("word"));
                if r.is_ok() {
                    if let Some((id, _)) = self.found {
                        let mut a = Json::object();
                        a.insert("id", format!("w{id}"));
                        a.insert("dist", 0.4);
                        self.stage.s3.key.clear();
                        self.pending_orbit(a);
                    }
                }
                Some(r.unwrap_or_else(|x| x))
            }
            "analogy" => {
                let e = engine?;
                Some(self.analogy(&e, &s("a"), &s("b"), &s("c")).unwrap_or_else(|x| x))
            }
            "layout" => {
                if s("kind") == "umap" {
                    if self.layout.is_some() {
                        self.layout_kind = 1;
                        Some("umap".into())
                    } else if self.galaxy.is_some() {
                        self.start_layout();
                        Some("fitting umap".into())
                    } else {
                        Some(tr("Map the embedding space first."))
                    }
                } else {
                    self.layout_kind = 0;
                    Some("pca".into())
                }
            }
            "steer" => {
                let e = engine?;
                self.steer_a = s("toward");
                self.steer_b = s("away");
                if let Some(l) = args.get("layer").and_then(Json::as_i64) {
                    self.steer_layer = l.max(0) as f32;
                }
                if let Some(v) = args.get("strength").and_then(Json::as_f64) {
                    let (a, b) = (Self::first_id(&e, &self.steer_a).unwrap_or(0), Self::first_id(&e, &self.steer_b).unwrap_or(0));
                    self.steer = Some(Steer { a, b, layer: 0, strength: v as f32, moved: [0.0; 3], extra: Vec::new() });
                }
                Some(self.start_steer(e).unwrap_or_else(|x| x))
            }
            "compare" => {
                let e = engine?;
                let other = ctx.sessions.list.iter().find_map(|m| m.engine().map(|x| (x, m.name.clone())));
                match other {
                    Some((b, name)) if self.galaxy.is_some() => {
                        self.start_compare(e, b, name);
                        Some("comparing".into())
                    }
                    Some(_) => Some(tr("Map the embedding space first.")),
                    None => Some(tr("Load a second model as a session first.")),
                }
            }
            "scene" => self.stage.op(args),
            _ => None,
        }
    }
    fn scene(&self, _ctx: &Ctx) -> Option<Scene> {
        self.stage.scene()
    }
    fn apply(&mut self, _ctx: &mut Ctx, target: &crate::workspace::Target) {
        if let Some(p) = &target.prompt {
            if !p.trim().is_empty() {
                self.prompt = p.clone();
            }
        }
        if target.run {
            self.start_next = true;
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        self.model = model_name(ctx);
        self.pump();
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("Embedding space"), &tr("Every token of the vocabulary placed by the first three principal axes of the embedding table and coloured by cluster. Your prompt's tokens are lit; their trails show the residual stream after every layer, ending at the predicted next token. Search a word for its nearest neighbours; drag to orbit, F to fly inside."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.galaxy.is_none() && self.stream.is_none() && self.error.is_none() {
            self.start_next = true;
        }
        let running = self.stream.is_some();
        let mut y = body.y;
        let map_label = tr("Map the embedding space");
        let bw = (ui.text_width(&map_label, 13.0, Font::Bold) + 32.0).max(super::button_width(ui, &map_label, 160.0));
        let fw = super::button_width(ui, &tr("Find a word"), 100.0);
        let half = ((body.w - bw - fw - 36.0) / 2.0).max(100.0);
        crate::components::act::text_field(ui, "map", id("emb-prompt"), ui.at(body, 0.0, half, y, 30.0), &mut self.prompt, &tr("Prompt"));
        let asked = std::mem::take(&mut self.start_next);
        if (crate::components::act::button_enabled(ui, "map", ui.at(body, half + 8.0, bw, y, 30.0), &map_label, crate::components::waiting::beside(self.error.is_none() && self.galaxy.is_none()), !running) || asked) && !running {
            self.start(engine.clone());
        }
        crate::components::act::text_field(ui, "find", id("emb-find"), ui.at(body, half + bw + 20.0, half, y, 30.0), &mut self.query, &tr("Word"));
        if crate::components::act::button_enabled(ui, "find", ui.at(body, body.w - fw, fw, y, 30.0), &tr("Find a word"), ButtonKind::Normal, self.galaxy.is_some()) {
            let q = self.query.clone();
            if let Err(e) = self.find(&engine, &q) {
                ctx.notify(modeldive_ui::NoticeKind::Warning, e);
            } else if let Some((id, _)) = self.found {
                let mut a = Json::object();
                a.insert("id", format!("w{id}"));
                a.insert("dist", 0.4);
                self.pending_orbit(a);
            }
        }
        y += 38.0;
        // Second row: layout, steering, comparison.
        if self.galaxy.is_some() {
            let lw = 180.0;
            let opts = [mark("PCA axes"), mark("UMAP")];
            let names: Vec<String> = opts.iter().map(|o| tr(o)).collect();
            let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
            if let Some(k) = crate::components::act::tabs(ui, "layout", ui.at(body, 0.0, lw, y, 28.0), &refs, self.layout_kind) {
                if k == 1 && self.layout.is_none() && !running {
                    self.start_layout();
                } else {
                    self.layout_kind = k;
                }
            }
            let fw2 = 110.0;
            crate::components::act::text_field(ui, "steer", id("emb-steer-a"), ui.at(body, lw + 10.0, fw2, y, 28.0), &mut self.steer_a, &tr("Toward"));
            crate::components::act::text_field(ui, "steer", id("emb-steer-b"), ui.at(body, lw + 16.0 + fw2, fw2, y, 28.0), &mut self.steer_b, &tr("Away from"));
            let layers = engine.model.blocks.len().max(1) as f32;
            self.steer_layer = self.steer_layer.clamp(0.0, layers - 1.0);
            let sl_x = lw + 22.0 + 2.0 * fw2;
            let sl_w = 82.0;
            crate::components::act::slider(ui, "steer", id("emb-steer-l"), ui.at(body, sl_x, sl_w, y + 6.0, 16.0), &mut self.steer_layer, 0.0, layers - 1.0);
            self.steer_layer = self.steer_layer.round();
            let lx = sl_x + sl_w + 8.0;
            let sw = super::button_width(ui, &tr("Steer and re-run"), 110.0);
            let sx = lx + 30.0;
            ui.label(ui.at(body, lx, 28.0, y + 6.0, 16.0), &format!("L{}", self.steer_layer as usize), 11.0, Font::Regular, t.ink2);
            if crate::components::act::button_enabled(ui, "steer", ui.at(body, sx, sw, y, 28.0), &tr("Steer and re-run"), ButtonKind::Normal, !running && self.path.is_some()) {
                match self.start_steer(engine.clone()) {
                    Ok(_) => {}
                    Err(e) => ctx.notify(modeldive_ui::NoticeKind::Warning, e),
                }
            }
            let other = ctx.sessions.list.iter().find_map(|m| m.engine().map(|e| (e, m.name.clone())));
            let cw = super::button_width(ui, &tr("Compare with a second model"), 160.0);
            // Offered once there is a second model, on a row of its own when this one is full.
            let mut cx = sx + sw + 10.0;
            if other.is_some() && cx + cw > body.w {
                y += 34.0;
                cx = 0.0;
            }
            if other.is_some() && crate::components::act::button_enabled(ui, "compare", ui.at(body, cx, cw, y, 28.0), &tr("Compare with a second model"), ButtonKind::Normal, !running) {
                if let Some((b, name)) = other {
                    self.start_compare(engine.clone(), b, name);
                }
            }
            y += 34.0;
        }
        // Follow the app-wide clock (a prompt position) with a portal on that token's trail.
        if ctx.ws.clock.rev != self.clock_rev {
            self.clock_rev = ctx.ws.clock.rev;
            self.clock_token = ctx.ws.clock.token.filter(|k| self.path.as_ref().is_some_and(|p| *k < p.0.len()));
        }
        if let Some(s) = &self.stream {
            let (k, msg) = s.progress.get();
            ui.label(ui.at(body, 0.0, body.w, y, 16.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(body, 0.0, body.w, y + 18.0, 4.0), k);
            ui.state.animating = true;
        } else if let Some(g) = &self.galaxy {
            let mut line = trf("{} tokens · {} drawn · 3 axes hold {}% of the variance", &[&g.vocab, &self.points.min(g.vocab), &format!("{:.1}", g.ratio.iter().take(3).sum::<f32>() * 100.0)]);
            if let (1, Some(l)) = (self.layout_kind, &self.layout) {
                line += &trf(" · UMAP keeps {}% of 10 nearest neighbours (PCA axes {}%)", &[&format!("{:.0}", l.kept * 100.0), &format!("{:.0}", l.kept_pca * 100.0)]);
            }
            if let Some(c) = &self.compare {
                line += &trf(" · {}: mean shift {} after alignment, {}% same text", &[&c.name, &format!("{:.2}", c.mean_shift), &format!("{:.0}", c.same_text * 100.0)]);
            }
            if let (Some(st), Some((_, nx))) = (&self.steer, &self.steered) {
                line += &trf(" · steered × {} → “{}”", &[&format!("{:.1}", st.strength), &engine.tokenizer.decode(&[*nx], false)]);
            }
            if let Some((id, nn)) = &self.found {
                line += &format!(" · {:?} ≈ {}", engine.tokenizer.decode(&[*id], false), nn.iter().take(5).map(|(i, _)| engine.tokenizer.decode(&[*i], false).trim().to_string()).collect::<Vec<_>>().join(", "));
            }
            ui.label(ui.at(body, 0.0, body.w, y, 16.0), &short(&line, 200), 12.0, Font::Regular, t.ink2);
        }
        y += 28.0;
        if let Some(e) = &self.error {
            return super::error(ui, ui.at(body, 0.0, body.w, y, 80.0), e);
        }
        let stage = Rect::new(body.x, y, body.w, (body.bottom() - y).max(120.0));
        if self.galaxy.is_none() {
            if running {
                return crate::components::waiting::working(ui, stage, crate::components::waiting::Ghost::Galaxy, 0, &tr("Fitting the principal axes on a sample"), -1.0);
            }
            self.start_next |= crate::components::waiting::stage(ui, stage, crate::components::waiting::Ghost::Galaxy, 0, &tr(self.hint()), "map", &map_label);
            return;
        }
        // Shift-drag the steering arrow's tip: strength follows the pointer; release re-runs.
        let shift_grab = self.grab.is_some();
        if let Some((x0, s0)) = self.grab {
            if let Some(st) = self.steer.as_mut() {
                st.strength = (s0 + (ui.input.mouse.0 - x0) * 0.02).clamp(-12.0, 12.0);
            }
            if !ui.input.down {
                self.grab = None;
                self.free = None;
                if let Err(e) = self.start_steer(engine.clone()) {
                    ctx.notify(modeldive_ui::NoticeKind::Warning, e);
                }
            }
        } else if ui.input.pressed && ui.input.shift && self.stage.s3.hovered() == Some("steer:tip") {
            self.grab = Some((ui.input.mouse.0, self.steer.as_ref().map_or(4.0, |s| s.strength)));
        }
        // Plain drag of the tip: a free 3-D direction. The stage moves the tip under the pointer (in
        // the view plane); on release that move is taken back into the embedding space through the
        // PCA axes (exact for the part of a row the axes see) and added to the direction.
        if !shift_grab && self.grab.is_none() && !ui.input.shift {
            match self.stage.s3.grabbed() {
                Some(("steer:tip", off)) => self.free = Some(off),
                _ => {
                    if let (Some(off), Some(g)) = (self.free.take(), self.galaxy.clone()) {
                        if off.iter().any(|v| v.abs() > 1e-4) {
                            if self.layout_kind != 0 {
                                ctx.notify(modeldive_ui::NoticeKind::Info, tr("A free direction needs the PCA axes layout: switch the layout and drag again."));
                            } else if let Some(st) = self.steer.as_mut() {
                                st.moved = [0, 1, 2].map(|k| st.moved[k] + off[k]);
                                st.extra = (0..g.hidden).map(|i| (0..3).map(|k| st.moved[k] / g.scale.max(1e-9) * g.comps[k * g.hidden + i]).sum()).collect();
                                if let Err(e) = self.start_steer(engine.clone()) {
                                    ctx.notify(modeldive_ui::NoticeKind::Warning, e);
                                }
                            }
                        }
                    }
                }
            }
        }
        let key = format!(
            "{}:{}:{:?}:{:?}:{}:{}:{}:{:?}:{}:{}:{:?}",
            self.points,
            self.path.as_ref().map_or(0, |p| p.0.len()),
            self.found.as_ref().map(|f| f.0),
            self.analogy.as_ref().map(|a| a.0),
            t.dark,
            self.layout_kind,
            self.layout.is_some(),
            self.steer.as_ref().map(|s| (s.a, s.b, s.layer, (s.strength * 10.0) as i32, (s.moved[0] * 1000.0) as i32, (s.moved[1] * 1000.0) as i32, (s.moved[2] * 1000.0) as i32)),
            self.steered.as_ref().map_or(0, |s| s.1),
            self.compare.as_ref().map_or(0, |c| c.stars.len()),
            self.clock_token,
        );
        if key != self.stage.s3.key {
            let s = self.build(ui, &engine);
            self.stage.set(key, s, ui.input.time);
            if let Some(a) = self.orbit.take() {
                let _ = self.stage.s3.op("orbit", &a);
            }
        }
        self.stage.draw(ui, ctx, stage, &[], running);
    }
}

impl EmbedSpace {
    fn pending_orbit(&mut self, a: Json) {
        self.orbit = Some(a);
    }
}
