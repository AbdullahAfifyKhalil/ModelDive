//! 3-D loss landscape (ROADMAP 6p "Train: 3-D loss landscape slice", with F29–F32): the loss on
//! a text around the current weights along two random directions, filter-normalised as in
//! Li et al. 2018 ("Visualizing the Loss Landscape of Neural Nets"): each direction is Gaussian
//! noise with every row (filter / output unit) of every matrix rescaled to that row's norm in
//! the weights, so a step of 1 is "as big as the weights themselves" everywhere. The loss
//! L(θ + α·d₁ + β·d₂) is measured on an n × n grid of (α, β) ∈ [−span, span]².
//!
//! Two spaces: the full projection matrices of a small model (a private copy of the open model
//! is loaded and its weights replaced per point; refused above 300 M parameters), or a LoRA
//! adapter of any supported model (the directions live in the adapter's A and B matrices; the
//! base stays frozen and shared; the loss is computed on the training tape, nothing installed
//! globally). Points arrive live and are recorded; the surface is the view's headset scene.
//! `MODELDIVE_LAND_DUMP=dir` writes the two directions as safetensors (reference checks).

use std::sync::Arc;

use modeldive_core::{obj, Json};
use modeldive_engine::train::finetune::{logp_only, Example};
use modeldive_engine::train::llm::{linear_of, ROLES};
use modeldive_engine::train::lora::{qk_permuted, Adapter};
use modeldive_engine::train::params::Rng;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

use super::f3d::{model_name, rgb, scene_spec, short, text_nll, Stage};
use super::{ActionSpec, View};
use crate::jobs::Stream;
use crate::lang::{mark, tr, trf};
use crate::xr::scene::{Edge, Node, Pick, Scene};
use crate::{Ctx, Engine};

const SOURCE: &str = "Loss landscape";
const TEXT: &str = "The quick brown fox jumps over the lazy dog. A journey of a thousand miles begins with a single step.";

/// A filter-normalised Gaussian direction for a `rows × cols` matrix `w`: each row of noise is
/// rescaled to the norm of the same row of `w` (zero rows stay zero).
pub fn filter_direction(w: &[f32], rows: usize, cols: usize, rng: &mut Rng) -> Vec<f32> {
    let mut d: Vec<f32> = (0..rows * cols).map(|_| rng.normal()).collect();
    for r in 0..rows {
        let (wr, dr) = (&w[r * cols..(r + 1) * cols], &mut d[r * cols..(r + 1) * cols]);
        let wn = wr.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let dn = dr.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt().max(1e-30);
        let k = (wn / dn) as f32;
        dr.iter_mut().for_each(|v| *v *= k);
    }
    d
}

/// The grid's α (or β) values: `n` evenly from −span to span.
pub fn axis(n: usize, span: f32) -> Vec<f32> {
    let n = n.max(2);
    (0..n).map(|i| -span + 2.0 * span * i as f32 / (n - 1) as f32).collect()
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Point {
    pub i: usize,
    pub j: usize,
    pub a: f32,
    pub b: f32,
    pub loss: f64,
}

enum Msg {
    Space(String, usize),
    Point(Point),
    Failed(String),
}

pub struct Landscape {
    adapter: String,
    text: String,
    n: f32,
    span: f32,
    seed: u64,
    /// A training run folder: map along its own path (two principal directions of its checkpoints).
    run: String,
    /// (model path, seed, full weights?, run folder) of the run being mapped.
    used: (String, u64, bool, String),
    points: Vec<Point>,
    space: String,
    params: usize,
    grid: usize,
    stream: Option<Stream<Msg>>,
    error: Option<String>,
    start_next: bool,
    stage: Stage,
}

impl Default for Landscape {
    fn default() -> Self {
        Landscape { adapter: String::new(), text: TEXT.into(), n: 11.0, span: 1.0, seed: 1, run: String::new(), used: (String::new(), 1, true, String::new()), points: Vec::new(), space: String::new(), params: 0, grid: 0, stream: None, error: None, start_next: false, stage: Stage::default() }
    }
}

fn dump(dir: &str, name: &str, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let refs: Vec<(String, Vec<usize>, &[f32])> = tensors.iter().map(|(n, s, v)| (n.clone(), s.clone(), &v[..])).collect();
    let p = std::path::Path::new(dir);
    let _ = std::fs::create_dir_all(p);
    if let Err(e) = modeldive_engine::interp::write_safetensors(&p.join(name), &refs, &[("format", "pt")]) {
        eprintln!("landscape dump: {e}");
    }
}

/// Map the landscape of the full projection matrices of a private copy of the model at `path`.
/// Every named projection matrix of the model at `path` (tag, rows, cols, values), or an error
/// over 300 M parameters.
pub type Mats = Vec<(String, usize, usize, Vec<f32>)>;

fn load_mats(path: &str) -> Result<(modeldive_engine::model::Model, Mats, usize), String> {
    let src = modeldive_engine::gguf::open(std::path::Path::new(path)).map_err(|x| x.to_string())?;
    let model = modeldive_engine::model::Model::load(src.as_ref(), &|_, _| {}).map_err(|x| x.to_string())?;
    let mut mats: Mats = Vec::new();
    let mut count = 0usize;
    for l in 0..model.layers() {
        for r in ROLES {
            let Some(w) = linear_of(&model, l, r) else { continue };
            let Some(tag) = w.tag.clone() else { continue };
            count += w.rows * w.cols;
            if count > 300_000_000 {
                return Err(tr("This model is too big for a full-weight landscape (over 300 M parameters in its matrices): choose a LoRA adapter instead."));
            }
            let mut v = vec![0f32; w.rows * w.cols];
            for rr in 0..w.rows {
                w.row(rr, &mut v[rr * w.cols..(rr + 1) * w.cols]);
            }
            mats.push((tag.to_string(), w.rows, w.cols, v));
        }
    }
    if mats.is_empty() {
        return Err(tr("No named weight matrices to move in this model."));
    }
    Ok((model, mats, count))
}

/// The checkpoints of the training run in `folder` (its `checkpoint-N` folders, or the folder above).
fn run_checkpoints(folder: &str) -> Vec<std::path::PathBuf> {
    use modeldive_analysis::timeline as tl;
    tl::checkpoints(&tl::run_folder(std::path::Path::new(folder.trim()))).into_iter().map(|c| c.path).collect()
}

/// The two directions of a training run's own path (Li et al. 2018, §7): the first two principal
/// components of the checkpoints' (θ_k − θ), from the eigenvectors of their small Gram matrix. Each
/// is scaled so the farthest checkpoint sits at ±1 along it, so a span a little over 1 takes in the
/// whole path, and random directions (almost orthogonal to it in a big weight space) are not needed.
pub fn path_directions(mats: &Mats, folder: &str) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
    let list = run_checkpoints(folder);
    if list.len() < 2 {
        return Err(trf("{} has fewer than two checkpoints", &[&folder]));
    }
    let mut deltas: Vec<Vec<Vec<f32>>> = Vec::new();
    for c in list.iter().take(16) {
        let (_, om, _) = load_mats(&c.display().to_string())?;
        let mut d = Vec::new();
        for (tag, r, cc, w) in mats {
            let Some((_, r2, c2, w2)) = om.iter().find(|m| &m.0 == tag) else { return Err(trf("{} has no tensor {}", &[&c.display(), tag])) };
            if r2 != r || c2 != cc {
                return Err(trf("{} has a different shape for {}", &[&c.display(), tag]));
            }
            d.push(w2.iter().zip(w).map(|(a, b)| a - b).collect::<Vec<f32>>());
        }
        deltas.push(d);
    }
    let n = deltas.len();
    let dot = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>()).sum::<f64>();
    let mut g = vec![0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let v = dot(&deltas[i], &deltas[j]);
            g[i * n + j] = v;
            g[j * n + i] = v;
        }
    }
    // Top two eigenvectors by power iteration with deflation.
    let mut vecs: Vec<Vec<f64>> = Vec::new();
    for k in 0..2 {
        let mut v: Vec<f64> = (0..n).map(|i| 1.0 + (i * (k + 1)) as f64 * 0.37).collect();
        for _ in 0..500 {
            let mut w: Vec<f64> = (0..n).map(|i| (0..n).map(|j| g[i * n + j] * v[j]).sum()).collect();
            for u in &vecs {
                let p: f64 = w.iter().zip(u).map(|(a, b)| a * b).sum();
                w.iter_mut().zip(u).for_each(|(a, b)| *a -= p * b);
            }
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm < 1e-300 {
                break;
            }
            v = w.iter().map(|x| x / norm).collect();
        }
        vecs.push(v);
    }
    let make = |v: &[f64]| -> Vec<Vec<f32>> {
        // Direction u = Σ v_i Δ_i (length √λ); a checkpoint's coordinate on it is Δ_k·u / |u|².
        let mut u: Vec<Vec<f32>> = mats.iter().map(|m| vec![0f32; m.3.len()]).collect();
        for (i, d) in deltas.iter().enumerate() {
            for (um, dm) in u.iter_mut().zip(d) {
                um.iter_mut().zip(dm).for_each(|(a, b)| *a += (v[i] * *b as f64) as f32);
            }
        }
        let uu = dot(&u, &u).max(1e-30);
        let far = deltas.iter().map(|d| (dot(d, &u) / uu).abs()).fold(0f64, f64::max).max(1e-12);
        u.iter_mut().for_each(|m| m.iter_mut().for_each(|x| *x *= far as f32));
        u
    };
    Ok((make(&vecs[0]), make(&vecs[1])))
}

/// The landscape's two directions for the weights at `path` (the same seeds give the same ones).
pub fn directions(mats: &Mats, seed: u64) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (mut r1, mut r2) = (Rng::new(seed), Rng::new(seed.wrapping_add(1)));
    let d1: Vec<Vec<f32>> = mats.iter().map(|(_, r, c, w)| filter_direction(w, *r, *c, &mut r1)).collect();
    let d2: Vec<Vec<f32>> = mats.iter().map(|(_, r, c, w)| filter_direction(w, *r, *c, &mut r2)).collect();
    (d1, d2)
}

/// Where the weights at `other` sit in the landscape around `path`'s weights: the least-squares
/// (α, β) of (θ_other − θ) on the landscape's own two directions (a 2×2 solve, since the two
/// directions are only nearly orthogonal). Errors when the tensors do not match.
///
/// `run` (the training run the landscape was mapped along, if any) rebuilds the path directions
/// instead of the seeded random ones. Each result also carries the share of ‖θ_other − θ‖ left
/// off the plane (0 = on it, 1 = orthogonal to both directions).
pub fn project_onto(path: &str, seed: u64, run: Option<&str>, others: &[std::path::PathBuf]) -> Result<Vec<(f32, f32, f32)>, String> {
    let (_, mats, _) = load_mats(path)?;
    let (d1, d2) = match run {
        Some(f) => path_directions(&mats, f)?,
        None => directions(&mats, seed),
    };
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    let (g11, g12, g22) = d1.iter().zip(&d2).fold((0f64, 0f64, 0f64), |(a, b, c), (x, y)| (a + dot(x, x), b + dot(x, y), c + dot(y, y)));
    let det = (g11 * g22 - g12 * g12).max(1e-30);
    let mut out = Vec::new();
    for o in others {
        let (_, om, _) = load_mats(&o.display().to_string())?;
        let (mut b1, mut b2, mut dd) = (0f64, 0f64, 0f64);
        for (k, (tag, r, c, w)) in mats.iter().enumerate() {
            let Some((_, r2, c2, w2)) = om.iter().find(|m| &m.0 == tag) else { return Err(trf("{} has no tensor {}", &[&o.display(), tag])) };
            if r2 != r || c2 != c {
                return Err(trf("{} has a different shape for {}", &[&o.display(), tag]));
            }
            let delta: Vec<f32> = w2.iter().zip(w).map(|(a, b)| a - b).collect();
            b1 += dot(&delta, &d1[k]);
            b2 += dot(&delta, &d2[k]);
            dd += dot(&delta, &delta);
        }
        let (a, b) = ((g22 * b1 - g12 * b2) / det, (g11 * b2 - g12 * b1) / det);
        // ‖Δ − αd₁ − βd₂‖² = ‖Δ‖² − (α b₁ + β b₂) for the least-squares (α, β).
        let off = if dd > 0.0 { ((dd - (a * b1 + b * b2)).max(0.0) / dd).sqrt() } else { 0.0 };
        out.push((a as f32, b as f32, off as f32));
    }
    Ok(out)
}

fn full(path: &str, ids: &[u32], n: usize, span: f32, seed: u64, run: &str, send: &dyn Fn(Msg) -> bool, p: &crate::jobs::Progress) -> Result<(), String> {
    p.set(0.0, tr("Loading a private copy of the weights"));
    let (mut model, mats, count) = load_mats(path)?;
    let (d1, d2) = if run.trim().is_empty() {
        directions(&mats, seed)
    } else {
        p.set(0.0, tr("Reading the run's checkpoints for its own directions"));
        path_directions(&mats, run)?
    };
    if let Ok(dir) = std::env::var("MODELDIVE_LAND_DUMP") {
        for (name, d) in [("d1.safetensors", &d1), ("d2.safetensors", &d2)] {
            dump(&dir, name, &mats.iter().zip(d).map(|((t, r, c, _), v)| (t.clone(), vec![*r, *c], v.clone())).collect::<Vec<_>>());
        }
    }
    send(Msg::Space(tr("full weights (all projection matrices)"), count));
    let ax = axis(n, span);
    let total = n * n;
    for (k, (i, j)) in order(n).into_iter().enumerate() {
        if p.cancelled() {
            return Ok(());
        }
        let (a, b) = (ax[i], ax[j]);
        p.set(k as f32 / total as f32, trf("Point {} of {}", &[&(k + 1), &total]));
        let get = |tag: &str| -> Option<Vec<f32>> {
            let m = mats.iter().position(|x| x.0 == tag)?;
            Some(mats[m].3.iter().zip(&d1[m]).zip(&d2[m]).map(|((w, x), y)| w + a * x + b * y).collect())
        };
        model.replace_weights(&get);
        let loss = text_nll(&model, ids)?;
        if !send(Msg::Point(Point { i, j, a, b, loss })) {
            return Ok(());
        }
    }
    Ok(())
}

/// Map the landscape of a LoRA adapter's A and B matrices on the frozen open model.
fn lora(e: &Engine, path: &str, ids: &[u32], n: usize, span: f32, seed: u64, send: &dyn Fn(Msg) -> bool, p: &crate::jobs::Progress) -> Result<(), String> {
    let path = std::path::Path::new(path);
    let ad = Adapter::load_peft(&e.model, path, qk_permuted(&e.model, path)).map_err(|x| x.to_string())?;
    let (mut r1, mut r2) = (Rng::new(seed), Rng::new(seed.wrapping_add(1)));
    let dirs = |rng: &mut Rng| -> Vec<Vec<f32>> { ad.params.list.iter().map(|q| filter_direction(&q.value, q.shape[0], q.value.len() / q.shape[0].max(1), rng)).collect() };
    let (d1, d2) = (dirs(&mut r1), dirs(&mut r2));
    if let Ok(dir) = std::env::var("MODELDIVE_LAND_DUMP") {
        for (name, d) in [("d1.safetensors", &d1), ("d2.safetensors", &d2)] {
            dump(&dir, name, &ad.params.list.iter().zip(d).map(|(q, v)| (q.name.clone(), q.shape.clone(), v.clone())).collect::<Vec<_>>());
        }
    }
    let count: usize = ad.params.list.iter().map(|q| q.value.len()).sum();
    send(Msg::Space(trf("LoRA adapter (rank {}, {} matrices)", &[&ad.cfg.r, &ad.params.list.len()]), count));
    let ex = Example { ids: ids.to_vec(), labels: ids.iter().map(|&v| v as i64).collect() };
    let ax = axis(n, span);
    let total = n * n;
    for (k, (i, j)) in order(n).into_iter().enumerate() {
        if p.cancelled() {
            return Ok(());
        }
        let (a, b) = (ax[i], ax[j]);
        p.set(k as f32 / total as f32, trf("Point {} of {}", &[&(k + 1), &total]));
        let mut moved = ad.clone();
        for (q, (x, y)) in moved.params.list.iter_mut().zip(d1.iter().zip(&d2)) {
            q.value = Arc::new(q.value.iter().zip(x).zip(y).map(|((w, x), y)| w + a * x + b * y).collect());
        }
        let (logp, cnt) = logp_only(&e.model, &moved, &ex, true).map_err(|x| x.to_string())?;
        if !send(Msg::Point(Point { i, j, a, b, loss: -logp / cnt.max(1) as f64 })) {
            return Ok(());
        }
    }
    Ok(())
}

/// Grid points from the centre outwards (rings), so the shape forms around the current weights.
pub fn order(n: usize) -> Vec<(usize, usize)> {
    let c = (n as i64 - 1) / 2;
    let mut v: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).collect();
    v.sort_by_key(|&(i, j)| {
        let (di, dj) = (i as i64 - c, j as i64 - c);
        (di.abs().max(dj.abs()), di * di + dj * dj, i, j)
    });
    v
}

impl Landscape {
    fn start(&mut self, e: Arc<Engine>, path: String, model: String) {
        self.error = None;
        self.points.clear();
        let n = (self.n.round() as usize).clamp(3, 41) | 1;
        self.grid = n;
        let (span, seed, adapter) = (self.span.max(0.01), self.seed, self.adapter.trim().to_string());
        let run = if adapter.is_empty() { self.run.trim().to_string() } else { String::new() };
        self.used = (path.clone(), seed, adapter.is_empty(), run.clone());
        let ids = e.tokenizer.with_start(e.tokenizer.encode(&self.text));
        let ids: Vec<u32> = ids.into_iter().take(256).collect();
        self.stream = Some(
            Stream::spawn_model(
                move |send, p| {
                    let title = if adapter.is_empty() { tr("Full weights") } else { short(&adapter, 40) };
                    let done = std::cell::Cell::new(0usize);
                    let fwd = |m: Msg| {
                        if let Msg::Point(pt) = &m {
                            done.set(done.get() + 1);
                            crate::recordings::push(SOURCE, &title, &model, done.get(), done.get() as f32 / (n * n) as f32, &format!("α {:+.2} β {:+.2}", pt.a, pt.b), &[("loss", pt.loss), ("alpha", pt.a as f64), ("beta", pt.b as f64)]);
                        }
                        send(m)
                    };
                    let r = if adapter.is_empty() { full(&path, &ids, n, span, seed, &run, &fwd, p) } else { lora(&e, &adapter, &ids, n, span, seed, &fwd, p) };
                    crate::recordings::finish(SOURCE);
                    if let Err(x) = r {
                        send(Msg::Failed(x));
                    }
                },
                Msg::Failed,
            )
            .named(&tr("Loss landscape")),
        );
    }

    fn pump(&mut self, model: &str) {
        let Some(s) = self.stream.as_mut() else { return };
        let open = s.pump();
        for m in std::mem::take(&mut s.items) {
            match m {
                Msg::Space(s, c) => {
                    self.space = s;
                    self.params = c;
                }
                Msg::Point(p) => self.points.push(p),
                Msg::Failed(e) => self.error = Some(e),
            }
        }
        if !open {
            self.stream = None;
            if self.error.is_none() && !self.points.is_empty() {
                let (c, lo, hi) = self.range();
                let mut rec = crate::results::Record::new("loss-landscape", model, &self.space, vec![("centre loss".into(), c), ("min loss".into(), lo), ("max loss".into(), hi), ("grid".into(), self.grid as f64), ("span".into(), self.span as f64)]);
                // Path, seed and mode let the 3-D world project checkpoints onto these same directions.
                rec.detail = obj! { "points" => Json::Array(self.points.iter().map(|p| Json::Array(vec![Json::from(p.a as f64), Json::from(p.b as f64), Json::from(p.loss)])).collect()), "path" => self.used.0.as_str(), "seed" => self.used.1 as i64, "mode" => if self.used.2 { "full" } else { "lora" }, "run" => if self.used.3.is_empty() { Json::Null } else { Json::from(self.used.3.as_str()) } };
                crate::results::append(&rec);
            }
        }
    }

    /// (centre loss, min, max) of the points so far.
    fn range(&self) -> (f64, f64, f64) {
        let c = (self.grid.max(1) - 1) / 2;
        let centre = self.points.iter().find(|p| p.i == c && p.j == c).map_or(f64::NAN, |p| p.loss);
        let lo = self.points.iter().map(|p| p.loss).fold(f64::INFINITY, f64::min);
        let hi = self.points.iter().map(|p| p.loss).fold(f64::NEG_INFINITY, f64::max);
        (centre, lo, hi)
    }

    fn build(&self, ui: &Ui) -> Scene {
        let th = ui.theme;
        let (_, lo, hi) = self.range();
        let n = self.grid.max(2);
        let c = (n - 1) / 2;
        let k = |l: f64| if hi > lo { ((l - lo) / (hi - lo)) as f32 } else { 0.0 };
        let pos = |p: &Point| [(p.i as f32 / (n - 1) as f32 - 0.5) * 1.4, 0.05 + 0.7 * k(p.loss), (p.j as f32 / (n - 1) as f32 - 0.5) * 1.4];
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let have: std::collections::HashSet<(usize, usize)> = self.points.iter().map(|p| (p.i, p.j)).collect();
        for p in &self.points {
            let centre = p.i == c && p.j == c;
            let v = k(p.loss);
            let mut node = Node::sphere(format!("p{}_{}", p.i, p.j), "point", pos(p), if centre { 0.03 } else { 0.012 + 0.004 * (24.0 / n as f32).min(2.0) }, if centre { rgb(th.selection) } else { rgb(th.sequential(0.1 + 0.85 * v)) }).pick(Pick { unit: Some(p.i * n + p.j), ..Default::default() }).info(trf("α {}, β {}: loss {} nats/token", &[&format!("{:+.2}", p.a), &format!("{:+.2}", p.b), &format!("{:.4}", p.loss)]));
            node.values = vec![p.loss as f32];
            if centre {
                node.label = tr("current weights");
            }
            nodes.push(node);
            for (di, dj) in [(1usize, 0usize), (0, 1)] {
                if have.contains(&(p.i + di, p.j + dj)) {
                    let w = 0.25 + 0.5 * (1.0 - v);
                    edges.push(Edge::new(format!("g{}_{}_{di}", p.i, p.j), format!("p{}_{}", p.i, p.j), format!("p{}_{}", p.i + di, p.j + dj), w, rgb(th.sequential(0.2 + 0.7 * v))));
                }
            }
        }
        // Floor corners, so the axes read.
        for (id, x, z, l) in [("ax-", -0.75, 0.0, "−α"), ("ax+", 0.75, 0.0, "+α"), ("bz-", 0.0, -0.75, "−β"), ("bz+", 0.0, 0.75, "+β")] {
            nodes.push(Node::sphere(id, "label", [x, 0.0, z], 0.006, rgb(th.muted)).label(l));
        }
        edges.push(Edge::new("ax", "ax-", "ax+", 0.3, rgb(th.muted)));
        edges.push(Edge::new("bz", "bz-", "bz+", 0.3, rgb(th.muted)));
        Scene { source: SOURCE.into(), style: "landscape".into(), title: tr("Loss landscape"), family: "layers".into(), nodes, edges, timeline: None }
    }

    fn summary(&self) -> String {
        let (c, lo, hi) = self.range();
        let mut s = format!("Loss landscape over {} ({} parameters), grid {}×{}, span ±{:.2}, {} points measured. Centre loss {:.4}, min {:.4}, max {:.4} nats/token.\n", self.space, self.params, self.grid, self.grid, self.span, self.points.len(), c, lo, hi);
        for p in self.points.iter().take(400) {
            s += &format!("({:+.2},{:+.2}) {:.4}; ", p.a, p.b, p.loss);
        }
        s
    }
}

impl View for Landscape {
    fn name(&self) -> &'static str {
        mark("Loss landscape")
    }
    fn group(&self) -> &'static str {
        "Train"
    }
    fn section(&self) -> super::Section {
        super::Section::Train
    }
    fn hint(&self) -> &'static str {
        mark("The loss around the current weights along two filter-normalised random directions, as a 3-D surface")
    }
    fn applies(&self, kind: crate::ModelKind) -> bool {
        matches!(kind, crate::ModelKind::TextGeneration | crate::ModelKind::Unknown)
    }
    fn busy(&self) -> bool {
        self.stream.is_some()
    }
    fn reset(&mut self) {
        self.used = (String::new(), 1, true, String::new());
        self.points.clear();
        self.space.clear();
        self.params = 0;
        self.grid = 0;
        self.stream = None;
        self.error = None;
        self.start_next = false;
        self.stage = Stage::default();
    }
    fn context(&self, _ctx: &Ctx) -> String {
        self.summary() + &self.stage.stats()
    }
    fn data(&self, _ctx: &Ctx) -> Json {
        let (c, lo, hi) = self.range();
        obj! {
            "space" => self.space.clone(), "parameters" => self.params, "grid" => self.grid, "span" => self.span as f64,
            "centre" => if c.is_finite() { Json::from(c) } else { Json::Null }, "min" => if lo.is_finite() { Json::from(lo) } else { Json::Null }, "max" => if hi.is_finite() { Json::from(hi) } else { Json::Null },
            "points" => Json::Array(self.points.iter().map(|p| obj! { "alpha" => p.a as f64, "beta" => p.b as f64, "loss" => p.loss }).collect()),
        }
    }
    fn actions(&self) -> Vec<ActionSpec> {
        vec![
            ActionSpec::new("map", mark("Map the landscape"), "Measure the loss (mean NLL, nats/token) on `text` at θ + α·d₁ + β·d₂ on an n × n grid, α, β ∈ [−span, span], with filter-normalised Gaussian directions (Li et al. 2018). With `adapter` (a PEFT LoRA folder) the directions move only the adapter; without it the full projection matrices of a private copy of the open model (models up to 300 M parameters). Points from the centre outwards, live, recorded.")
                .path("adapter", "A LoRA adapter folder (adapter_config.json + adapter_model.safetensors); empty = full weights.")
                .str("text", "The text the loss is measured on.")
                .int("grid", "Points per side (odd, 3–41; default 11).")
                .num("span", "Largest step along each direction (default 1).")
                .int("seed", "Seed of the two directions (default 1).")
                .path("run", "A training run folder with checkpoint-N folders (full weights only): map along the run's own path — its two principal directions — instead of random ones, so the checkpoints lie on the surface.")
                .long(),
            scene_spec("The loss surface (one bead per grid point, the current weights highlighted): select, isolate, colour, walk inside, orbit, spin, stats."),
        ]
    }
    fn act(&mut self, _ctx: &mut Ctx, action: &str, args: &Json) -> Option<String> {
        match action {
            "map" => {
                if let Some(v) = args.get("adapter").and_then(Json::as_str) {
                    self.adapter = v.to_string();
                }
                if let Some(v) = args.get("text").and_then(Json::as_str) {
                    self.text = v.to_string();
                }
                if let Some(v) = args.get("grid").and_then(Json::as_i64) {
                    self.n = v.clamp(3, 41) as f32;
                }
                if let Some(v) = args.get("span").and_then(Json::as_f64) {
                    self.span = (v as f32).clamp(0.01, 10.0);
                }
                if let Some(v) = args.get("seed").and_then(Json::as_i64) {
                    self.seed = v.max(0) as u64;
                }
                if let Some(v) = args.get("run").and_then(Json::as_str) {
                    self.run = v.to_string();
                }
                self.start_next = true;
                Some("mapping".into())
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
                self.text = p.clone();
            }
        }
        if target.run {
            self.start_next = true;
        }
    }
    fn draw(&mut self, ui: &mut Ui, ctx: &mut Ctx, r: Rect) {
        let model = model_name(ctx);
        self.pump(&model);
        let t = ui.theme;
        let body = crate::components::waiting::header(ui, r, &tr("Loss landscape"), &tr("The loss on a text around the current weights, along two random directions scaled to every row of the weights (filter-normalised). The middle bead is the model as it is; height and colour are the loss. Choose a LoRA adapter to explore an adapter of a big model, or leave it empty to move all matrices of a small one."));
        let Some(engine) = super::need_engine(ui, ctx, body) else { return };
        if std::env::var("MODELDIVE_AUTOSTART").is_ok_and(|v| v == "1") && self.points.is_empty() && self.stream.is_none() && self.error.is_none() {
            if let Ok(a) = std::env::var("MODELDIVE_LAND_ADAPTER") {
                self.adapter = a;
            }
            if let Ok(g) = std::env::var("MODELDIVE_LAND_GRID") {
                self.n = g.parse().unwrap_or(self.n);
            }
            self.start_next = true;
        }
        let running = self.stream.is_some();
        let (side, main) = ui.lead(body, 300.0f32.min(body.w * 0.36));
        let main = main.pad(12.0, 0.0, 0.0, 0.0);
        let mut y = side.y;
        crate::components::act::text_field(ui, "map", id("land-adapter"), ui.at(side, 0.0, side.w, y, 30.0), &mut self.adapter, &tr("LoRA adapter folder (empty = full weights)"));
        y += 38.0;
        crate::components::act::text_field(ui, "map", id("land-run"), ui.at(side, 0.0, side.w, y, 30.0), &mut self.run, &tr("Training run folder: map along its path (empty = random directions)"));
        y += 38.0;
        crate::components::act::text_area(ui, "map", id("land-text"), ui.at(side, 0.0, side.w, y, 80.0), &mut self.text, &tr("Text the loss is measured on"));
        y += 88.0;
        let g = (self.n.round() as usize) | 1;
        ui.label(ui.at(side, 0.0, side.w, y, 16.0), &trf("Grid {} × {}", &[&g, &g]), 12.0, Font::Bold, t.ink2);
        y += 20.0;
        crate::components::act::slider(ui, "map", id("land-grid"), ui.at(side, 0.0, side.w, y, 22.0), &mut self.n, 3.0, 31.0);
        y += 28.0;
        ui.label(ui.at(side, 0.0, side.w, y, 16.0), &trf("Span ±{}", &[&format!("{:.2}", self.span)]), 12.0, Font::Bold, t.ink2);
        y += 20.0;
        crate::components::act::slider(ui, "map", id("land-span"), ui.at(side, 0.0, side.w, y, 22.0), &mut self.span, 0.05, 2.0);
        y += 32.0;
        let asked = std::mem::take(&mut self.start_next);
        if (crate::components::act::button_enabled(ui, "map", ui.at(side, 0.0, side.w, y, 30.0), &tr("Map the landscape"), crate::components::waiting::beside(self.error.is_none() && self.points.is_empty()), !running) || asked) && !running {
            let path = ctx.model.as_ref().map(|m| m.path.clone()).unwrap_or_default();
            self.start(engine.clone(), path.display().to_string(), model.clone());
        }
        y += 40.0;
        if let Some(s) = &self.stream {
            let (k, msg) = s.progress.get();
            ui.label(ui.at(side, 0.0, side.w, y, 16.0), &msg, 12.0, Font::Regular, t.ink2);
            ui.progress(ui.at(side, 0.0, side.w, y + 18.0, 4.0), k);
            ui.state.animating = true;
            y += 30.0;
        }
        if !self.points.is_empty() {
            let (c, lo, hi) = self.range();
            for l in [self.space.clone(), trf("{} parameters moved", &[&crate::util::count(self.params as f64)]), trf("Current weights: loss {}", &[&format!("{c:.4}")]), trf("Lowest {} · highest {}", &[&format!("{lo:.4}"), &format!("{hi:.4}")])] {
                if y + 18.0 > side.bottom() {
                    break;
                }
                ui.label(ui.at(side, 0.0, side.w, y, 16.0), &l, 11.5, Font::Regular, t.ink);
                y += 18.0;
            }
        }
        if let Some(e) = &self.error {
            return super::error(ui, main, e);
        }
        if self.points.is_empty() {
            if running {
                return crate::components::waiting::working(ui, main, crate::components::waiting::Ghost::Land, 0, &tr("Preparing the directions"), -1.0);
            }
            self.start_next |= crate::components::waiting::stage(ui, main, crate::components::waiting::Ghost::Land, 0, &tr(self.hint()), "map", &tr("Map the landscape"));
            return;
        }
        let key = format!("{}:{}:{}", self.points.len(), self.grid, t.dark);
        if key != self.stage.s3.key {
            let s = self.build(ui);
            self.stage.set(key, s, ui.input.time);
        }
        self.stage.draw(ui, ctx, main, &[], running);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directions_match_row_norms() {
        let w: Vec<f32> = (0..12).map(|i| i as f32 - 3.0).collect();
        let mut rng = Rng::new(5);
        let d = filter_direction(&w, 3, 4, &mut rng);
        for r in 0..3 {
            let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((n(&d[r * 4..r * 4 + 4]) - n(&w[r * 4..r * 4 + 4])).abs() < 1e-4);
        }
    }

    #[test]
    fn order_starts_at_the_centre_and_covers_the_grid() {
        let o = order(5);
        assert_eq!(o[0], (2, 2));
        assert_eq!(o.len(), 25);
        let mut s = o.clone();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), 25);
        assert_eq!(axis(5, 1.0), vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
    }
}
