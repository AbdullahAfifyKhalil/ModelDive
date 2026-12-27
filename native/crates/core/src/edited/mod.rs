//! A model as it would be after changes, without writing anything: `Edited` stands in front of a
//! model's own reader and hands out changed weights, blocks in another order, blocks left out,
//! repeated or taken from another model. `with` puts the changes in place for everything opened on
//! this thread, so every kind of model, which all load through `open`, runs changed as it is.
//! The file itself is never touched.

pub mod recipe;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::source::check_range;
use crate::{bail, Error, Json, Result, Source, TensorInfo};

/// One change to the values of a tensor. A matrix is seen as rows × everything else.
#[derive(Debug, Clone, PartialEq)]
pub enum Change {
    /// Every value times this (0 silences the tensor).
    Scale(f32),
    /// Random numbers added, as large as this share of the tensor's own spread.
    Noise { share: f32, seed: u64 },
    /// The smallest values set to zero: this share of them (0…1).
    Prune(f32),
    /// These rows times a number: a unit, a channel, a word.
    Rows { rows: Vec<usize>, by: f32 },
    /// These columns times a number.
    Cols { cols: Vec<usize>, by: f32 },
    /// The part of every column along this unit direction times `scale` (rows = the direction's length).
    Along { dir: Arc<Vec<f32>>, scale: f32 },
    /// Numbers added to the whole tensor.
    Add(Arc<Vec<f32>>),
    /// A small matrix product added: `scale` · b (rows × r) · a (r × columns), as LoRA learns it.
    Low { a: Arc<Vec<f32>>, b: Arc<Vec<f32>>, r: usize, scale: f32 },
    /// Single numbers written over: (place in the flattened tensor, value).
    Set(Vec<(usize, f32)>),
    /// The values of a tensor of the same shape, here (None) or in another model.
    From { model: Option<usize>, name: String },
}

/// A block of a repeated part: its number, in this model (None) or another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Block {
    pub model: Option<usize>,
    pub index: usize,
}

impl Block {
    pub fn own(index: usize) -> Block {
        Block { model: None, index }
    }
}

/// Everything changed about one model.
#[derive(Clone, Default)]
pub struct Edits {
    /// The model these belong to.
    pub path: PathBuf,
    /// Changes already made before these, when the work goes on from an earlier result.
    pub base: Option<Arc<Edits>>,
    /// Changes by the tensor's name after the blocks were arranged, in the order they are made.
    pub changes: BTreeMap<String, Vec<Change>>,
    /// For each repeated part (the name before the number, `model.layers.`): its blocks in order.
    pub order: BTreeMap<String, Vec<Block>>,
    /// Other models that blocks and tensors are taken from.
    pub donors: Vec<Arc<dyn Source>>,
    /// How many changed tensors were read: 0 after loading means nothing reached the model.
    pub used: Arc<AtomicUsize>,
}

impl Edits {
    pub fn is_empty(&self) -> bool {
        self.changes.values().all(Vec::is_empty) && self.order.is_empty() && self.base.as_ref().is_none_or(|b| b.is_empty())
    }

    /// Whether any blocks were moved, here or before.
    pub fn moves(&self) -> bool {
        !self.order.is_empty() || self.base.as_ref().is_some_and(|b| b.moves())
    }

    /// The changed tensors, here and before (names mean the same thing while no block is moved).
    pub fn names(&self) -> std::collections::BTreeSet<String> {
        let mut n = self.base.as_ref().map(|b| b.names()).unwrap_or_default();
        n.extend(self.changes.iter().filter(|(_, c)| !c.is_empty()).map(|(k, _)| k.clone()));
        n
    }
}

/// A part that repeats: `prefix` + number + `.` + …, numbered from 0 without a gap.
#[derive(Debug, Clone, PartialEq)]
pub struct Stack {
    pub prefix: String,
    /// Lists that go with it, one entry per block (`attention_layernorms.` beside
    /// `attention_layers.`): they are arranged together.
    pub beside: Vec<String>,
    pub blocks: usize,
}

impl Stack {
    pub fn prefixes(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.prefix.as_str()).chain(self.beside.iter().map(String::as_str))
    }

    /// Whether every block can stand in every other's place.
    pub fn movable(&self, tensors: &[TensorInfo]) -> bool {
        self.prefixes().all(|p| (1..self.blocks).all(|b| alike(tensors, 0, tensors, b, p)))
    }
}

/// The first number in a tensor's name that stands between dots: (before, number, after).
pub fn numbered(name: &str) -> Option<(&str, usize, &str)> {
    let mut at = 0;
    for part in name.split('.') {
        let end = at + part.len();
        if at > 0 && end < name.len() && !part.is_empty() && part.len() < 7 && part.bytes().all(|b| b.is_ascii_digit()) {
            return Some((&name[..at], part.parse().ok()?, &name[end..]));
        }
        at = end + 1;
    }
    None
}

/// The repeated parts of a model, the longest first.
pub fn stacks(tensors: &[TensorInfo]) -> Vec<Stack> {
    let mut found: BTreeMap<&str, std::collections::BTreeSet<usize>> = BTreeMap::new();
    for t in tensors {
        if let Some((p, n, _)) = numbered(&t.name) {
            found.entry(p).or_default().insert(n);
        }
    }
    let mut v: Vec<Stack> = Vec::new();
    for (p, b) in found.into_iter().filter(|(_, b)| b.len() > 1 && b.iter().enumerate().all(|(i, n)| i == *n)) {
        // Lists of one length under the same name are read side by side, block by block, unless
        // they are blocks of their own (a U-Net's way down and way up).
        let parent = |p: &str| p.trim_end_matches('.').rfind(['.', '/']).map_or(0, |i| i + 1);
        let small = |p: &str| tensors.iter().filter(|t| numbered(&t.name).is_some_and(|(q, n, _)| q == p && n == 0)).count() <= 8;
        match v.iter_mut().find(|s| s.blocks == b.len() && parent(&s.prefix) == parent(p) && s.prefix[..parent(&s.prefix)] == p[..parent(p)] && small(p) && small(&s.prefix)) {
            Some(s) => s.beside.push(p.to_string()),
            None => v.push(Stack { prefix: p.to_string(), beside: Vec::new(), blocks: b.len() }),
        }
    }
    v.sort_by_key(|s| std::cmp::Reverse(s.blocks));
    v
}

/// The tensors of a block: (what follows the number, shape).
fn inside<'a>(tensors: &'a [TensorInfo], prefix: &str, index: usize) -> Vec<(&'a str, &'a TensorInfo)> {
    tensors.iter().filter_map(|t| numbered(&t.name).filter(|(p, n, _)| *p == prefix && *n == index).map(|(_, _, rest)| (rest, t))).collect()
}

/// Whether block `a` can stand where block `b` stood: the same tensors of the same shapes.
pub fn alike(ta: &[TensorInfo], a: usize, tb: &[TensorInfo], b: usize, prefix: &str) -> bool {
    let shapes = |t: &[TensorInfo], i: usize| -> BTreeMap<String, Vec<u64>> { inside(t, prefix, i).into_iter().map(|(r, t)| (r.to_string(), t.shape.clone())).collect() };
    let x = shapes(ta, a);
    !x.is_empty() && x == shapes(tb, b)
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<Edits>>> = const { RefCell::new(None) };
}

/// Run `f` with the changes in place for the model they belong to.
pub fn with<R>(edits: Option<Arc<Edits>>, f: impl FnOnce() -> R) -> R {
    struct Back(Option<Arc<Edits>>);
    impl Drop for Back {
        fn drop(&mut self) {
            ACTIVE.with(|a| *a.borrow_mut() = self.0.take());
        }
    }
    let _back = Back(ACTIVE.with(|a| std::mem::replace(&mut *a.borrow_mut(), edits)));
    f()
}

/// The changes in place on this thread, taken off while a reader opens its own parts.
pub(crate) fn active() -> Option<Arc<Edits>> {
    ACTIVE.with(|a| a.borrow().clone())
}

/// The changes in place on this thread, in front of a reader that opened the model by a side way.
pub fn here(source: Box<dyn Source>) -> Result<Box<dyn Source>> {
    match active().filter(|e| !e.is_empty()) {
        Some(e) => Ok(Box::new(Edited::over(source, e)?)),
        None => Ok(source),
    }
}

/// Put the changes in front of a reader when they are for this model.
pub(crate) fn wrap(source: Box<dyn Source>, edits: &Arc<Edits>) -> Result<Box<dyn Source>> {
    let clean = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    if edits.is_empty() || clean(source.path()) != clean(&edits.path) {
        return Ok(source);
    }
    Ok(Box::new(Edited::over(source, edits.clone())?))
}

/// Where a tensor of the changed model comes from.
struct Origin {
    model: Option<usize>,
    name: String,
}

pub struct Edited {
    inner: Box<dyn Source>,
    edits: Arc<Edits>,
    tensors: Vec<TensorInfo>,
    origin: HashMap<String, Origin>,
    /// Tensors that earlier changes touched, under the names they have there.
    below: std::collections::HashSet<String>,
    /// The last changed tensor worked out (tensors are read in pieces).
    last: Mutex<Option<(String, Arc<Vec<f32>>)>>,
}

impl Edited {
    /// These changes over the ones they go on from.
    pub fn over(source: Box<dyn Source>, edits: Arc<Edits>) -> Result<Edited> {
        let Some(b) = edits.base.clone().filter(|b| !b.is_empty()) else { return Edited::new(source, edits) };
        let first = Edited::over(source, b)?;
        let below = first.tensors.iter().filter(|t| first.touched(&t.name)).map(|t| t.name.clone()).collect();
        let mut e = Edited::new(Box::new(first), edits)?;
        e.below = below;
        Ok(e)
    }

    pub fn new(inner: Box<dyn Source>, edits: Arc<Edits>) -> Result<Edited> {
        let own = inner.tensors();
        let mut tensors = Vec::with_capacity(own.len());
        let mut origin = HashMap::new();
        let mut done: Vec<&str> = Vec::new();
        for t in own {
            let part = numbered(&t.name).and_then(|(p, _, _)| edits.order.get_key_value(p));
            let Some((prefix, order)) = part else {
                origin.insert(t.name.clone(), Origin { model: None, name: t.name.clone() });
                tensors.push(t.clone());
                continue;
            };
            if done.contains(&prefix.as_str()) {
                continue;
            }
            done.push(prefix);
            if order.is_empty() {
                bail!("At least one block of {prefix} must stay");
            }
            for (to, b) in order.iter().enumerate() {
                let from = match b.model {
                    None => own,
                    Some(d) => edits.donors.get(d).ok_or_else(|| Error::new("The other model is not open"))?.tensors(),
                };
                let parts = inside(from, prefix, b.index);
                if parts.is_empty() {
                    bail!("There is no block {} of {prefix}", b.index);
                }
                for (rest, t) in parts {
                    let mut t2 = t.clone();
                    t2.name = format!("{prefix}{to}{rest}");
                    origin.insert(t2.name.clone(), Origin { model: b.model, name: t.name.clone() });
                    tensors.push(t2);
                }
            }
        }
        for name in edits.changes.keys() {
            if !origin.contains_key(name) {
                bail!("The changed model has no tensor {name}");
            }
        }
        Ok(Edited { inner, edits, tensors, origin, below: Default::default(), last: Mutex::new(None) })
    }

    fn from(&self, name: &str) -> Result<(&dyn Source, &str)> {
        let o = self.origin.get(name).ok_or_else(|| Error::new(format!("No tensor named {name:?}")))?;
        Ok((self.source(o.model)?, &o.name))
    }

    fn source(&self, model: Option<usize>) -> Result<&dyn Source> {
        Ok(match model {
            None => self.inner.as_ref(),
            Some(d) => self.edits.donors.get(d).ok_or_else(|| Error::new("The other model is not open"))?.as_ref(),
        })
    }

    fn changed(&self, name: &str) -> Option<&[Change]> {
        self.edits.changes.get(name).map(Vec::as_slice).filter(|c| !c.is_empty())
    }

    /// Whether anything at all is different about this tensor.
    pub fn touched(&self, name: &str) -> bool {
        self.changed(name).is_some() || self.origin.get(name).is_some_and(|o| o.model.is_some() || o.name != name || self.below.contains(&o.name))
    }

    fn whole(&self, name: &str, changes: &[Change]) -> Result<Arc<Vec<f32>>> {
        if let Some((n, v)) = self.last.lock().map_err(|_| Error::new("busy"))?.as_ref() {
            if n == name {
                return Ok(v.clone());
            }
        }
        let (src, inner) = self.from(name)?;
        let info = src.info(inner)?.clone();
        let mut x = src.read(inner)?.data;
        for c in changes {
            if let Change::From { model, name: other } = c {
                let s = self.source(*model)?;
                if s.info(other)?.shape != info.shape {
                    bail!("{name} is {:?} here and {other} is {:?} there", info.shape, s.info(other)?.shape);
                }
                x = s.read(other)?.data;
            } else {
                apply(&mut x, info.matrix_shape().0 as usize, c, &info)?;
            }
        }
        self.edits.used.fetch_add(1, Ordering::Relaxed);
        let v = Arc::new(x);
        if let Ok(mut l) = self.last.lock() {
            *l = Some((name.to_string(), v.clone()));
        }
        Ok(v)
    }
}

/// Whether the steps of a graph have lists of numbers of their own.
fn holds_numbers(g: &Json) -> bool {
    g.get("nodes").and_then(Json::as_array).into_iter().flatten().filter_map(|n| n.get("attrs")).any(|a| matches!(a, Json::Object(m) if m.iter().any(|(_, v)| v.get("values").unwrap_or(v).as_array().is_some_and(|v| v.iter().any(|x| matches!(x, Json::Float(_)))))))
}

/// Write `new` where the numbers `old` stand in the steps of a graph, as they are or turned round
/// (a model of two classes has its line twice, once with every sign changed).
fn renumber(g: &mut Json, old: &[f32], new: &[f32]) {
    let n = old.len();
    if n == 0 || old == new {
        return;
    }
    let Json::Object(top) = g else { return };
    let Some((_, Json::Array(nodes))) = top.iter_mut().find(|e| e.0 == "nodes") else { return };
    for node in nodes {
        let Json::Object(node) = node else { continue };
        let Some((_, Json::Object(attrs))) = node.iter_mut().find(|e| e.0 == "attrs") else { continue };
        for (_, v) in attrs.iter_mut() {
            match v {
                Json::Array(v) => rewrite(v, old, new),
                // A constant: its shape beside its numbers.
                Json::Object(c) => c.iter_mut().filter(|e| e.0 == "values").for_each(|(_, v)| {
                    if let Json::Array(v) = v {
                        rewrite(v, old, new);
                    }
                }),
                _ => {}
            }
        }
    }
}

fn rewrite(v: &mut [Json], old: &[f32], new: &[f32]) {
    let n = old.len();
    if v.len() < n || !v.iter().all(|x| matches!(x, Json::Float(_) | Json::Int(_))) || !v.iter().any(|x| matches!(x, Json::Float(_))) {
        return;
    }
    let at: Vec<f32> = v.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
    let mut i = 0;
    // A single number is only sure to be this one where it stands in a list as short.
    while i + n <= at.len() && (n > 2 || at.len() <= 2 * n) {
        let sign = [1.0f32, -1.0].into_iter().find(|s| at[i..i + n].iter().zip(old).all(|(a, b)| *a == s * b));
        if let Some(s) = sign {
            v[i..i + n].iter_mut().zip(new).for_each(|(x, b)| *x = Json::Float(f64::from(s * b)));
            i += n;
        } else {
            i += 1;
        }
    }
}

fn apply(x: &mut [f32], rows: usize, c: &Change, info: &TensorInfo) -> Result<()> {
    // A vector is one number per row: a bias stands beside the rows of its matrix.
    let rows = if info.shape.len() == 1 { x.len() } else { rows };
    let cols = x.len().checked_div(rows).unwrap_or(0);
    match c {
        Change::Scale(k) => x.iter_mut().for_each(|v| *v *= k),
        Change::Noise { share, seed } => {
            let n = x.len().max(1) as f64;
            let mean = x.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
            let spread = (x.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / n).sqrt() as f32 * share;
            let mut s = *seed ^ info.name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
            let mut unit = || {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
            };
            for v in x.iter_mut() {
                *v += spread * (-2.0 * unit().max(1e-7).ln()).sqrt() * (std::f32::consts::TAU * unit()).cos();
            }
        }
        Change::Prune(share) => {
            let k = ((x.len() as f64 * f64::from(share.clamp(0.0, 1.0))).round() as usize).min(x.len());
            if k > 0 {
                let mut size: Vec<f32> = x.iter().map(|v| v.abs()).collect();
                let limit = *size.select_nth_unstable_by(k - 1, f32::total_cmp).1;
                let mut left = k;
                for v in x.iter_mut() {
                    if left > 0 && v.abs() <= limit {
                        *v = 0.0;
                        left -= 1;
                    }
                }
            }
        }
        Change::Rows { rows: which, by } => {
            for &r in which {
                if r >= rows {
                    bail!("{} has {rows} rows; there is no row {r}", info.name);
                }
                x[r * cols..(r + 1) * cols].iter_mut().for_each(|v| *v *= by);
            }
        }
        Change::Cols { cols: which, by } => {
            for &k in which {
                if k >= cols {
                    bail!("{} has {cols} columns; there is no column {k}", info.name);
                }
                (0..rows).for_each(|r| x[r * cols + k] *= by);
            }
        }
        Change::Along { dir, scale } => {
            if dir.len() != rows {
                bail!("{} has {rows} rows and the direction {} numbers", info.name, dir.len());
            }
            let mut along = vec![0f32; cols];
            for (row, d) in x.chunks(cols).zip(dir.iter()) {
                along.iter_mut().zip(row).for_each(|(a, v)| *a += d * v);
            }
            for (row, d) in x.chunks_mut(cols).zip(dir.iter()) {
                row.iter_mut().zip(&along).for_each(|(v, a)| *v += (scale - 1.0) * d * a);
            }
        }
        Change::Add(v) => {
            if v.len() != x.len() {
                bail!("{} has {} values and {} are to be added", info.name, x.len(), v.len());
            }
            x.iter_mut().zip(v.iter()).for_each(|(a, b)| *a += b);
        }
        Change::Low { a, b, r, scale } => {
            if a.len() != r * cols || b.len() != r * rows {
                bail!("{} is {rows} × {cols}; what was learned is for {} × {}", info.name, b.len().checked_div(*r).unwrap_or(0), a.len().checked_div(*r).unwrap_or(0));
            }
            for (row, bs) in x.chunks_mut(cols.max(1)).zip(b.chunks((*r).max(1))) {
                for (k, av) in bs.iter().zip(a.chunks(cols.max(1))) {
                    row.iter_mut().zip(av).for_each(|(v, q)| *v += scale * k * q);
                }
            }
        }
        Change::Set(v) => {
            for &(at, value) in v {
                let n = x.len();
                *x.get_mut(at).ok_or_else(|| Error::new(format!("{} has {n} values; there is no value {at}", info.name)))? = value;
            }
        }
        Change::From { .. } => {}
    }
    Ok(())
}

/// The names configurations give to a number of layers.
const COUNTS: [&str; 12] = ["num_hidden_layers", "n_layer", "n_layers", "num_layers", "num_encoder_layers", "num_decoder_layers", "encoder_layers", "decoder_layers", "depth", "block_count", "e_layers", "d_layers"];
/// Lists with one entry per layer.
const LISTS: [&str; 4] = ["layer_types", "sliding_window_pattern_list", "no_rope_layers", "attention_layers"];

/// Whether the part of a configuration under this name is about the blocks at `prefix`.
fn concerns(key: &str, prefix: &str) -> bool {
    let of = |s: &[&str]| s.iter().any(|x| prefix.contains(x));
    let (sees, hears) = (of(&["vision", "visual", "image"]), of(&["audio", "speech"]));
    match key {
        "vision_config" => sees,
        "audio_config" => hears,
        "text_config" => !sees && !hears,
        _ => true,
    }
}

/// A configuration that says how many blocks there are now (and lists them in the new order).
/// `halves`: the model has an encoder and a decoder, each with blocks of its own.
fn recount(j: &mut Json, prefix: &str, order: &[Block], was: usize, halves: bool) {
    let Json::Object(m) = j else { return };
    let mut keys: Vec<String> = m.iter().map(|(k, _)| k.to_string()).collect();
    // T5 says `num_layers` for its encoder, and for its decoder too unless `num_decoder_layers` is there.
    if halves && keys.iter().any(|k| k == "num_layers") {
        let decoder = prefix.contains("decoder");
        if decoder || !keys.iter().any(|k| k == "num_decoder_layers") {
            let own = j.get("num_decoder_layers").or(j.get("num_layers")).and_then(Json::as_i64).unwrap_or(was as i64);
            j.insert("num_decoder_layers", if decoder { order.len() as i64 } else { own });
        }
        keys.retain(|k| k != "num_decoder_layers" && !(decoder && k == "num_layers"));
    }
    for k in keys {
        let last = k.rsplit('.').next().unwrap_or(&k).to_string();
        let Some(v) = j.get(&k).cloned() else { continue };
        let side = |s: &str| last.contains(s) && !prefix.contains(s) && (prefix.contains("encoder") || prefix.contains("decoder"));
        match v {
            // The part that sees and the part that reads count their own blocks.
            Json::Object(_) if !concerns(&last, prefix) => {}
            Json::Object(_) => {
                let mut inner = v;
                recount(&mut inner, prefix, order, was, halves);
                j.insert(k.as_str(), inner);
            }
            Json::Array(a) if LISTS.contains(&last.as_str()) && a.len() == was => {
                j.insert(k.as_str(), Json::Array(order.iter().map(|b| a[b.index.min(was - 1)].clone()).collect()));
            }
            v if COUNTS.contains(&last.as_str()) && v.as_i64() == Some(was as i64) && !side("encoder") && !side("decoder") => j.insert(k.as_str(), order.len() as i64),
            _ => {}
        }
    }
}

impl Edits {
    /// A configuration as it reads after the blocks were arranged. `part`: the folder it stands in,
    /// for a model of several parts (`unet/`), whose blocks elsewhere do not concern it.
    pub fn recount(&self, own: &[TensorInfo], mut j: Json, part: &str) -> Json {
        let all = stacks(own);
        let halves = ["encoder", "decoder"].iter().all(|h| all.iter().any(|s| s.prefix.contains(h)));
        for (prefix, order) in self.order.iter().filter(|(p, _)| p.starts_with(part) && (part.is_empty() || !p[part.len()..].contains('/'))) {
            let was = all.iter().find(|s| s.prefixes().any(|p| p == prefix)).map_or(0, |s| s.blocks);
            if was == 0 {
                continue;
            }
            // A model of several parts keeps each part's configuration under its own name.
            match prefix.split_once('/').filter(|_| part.is_empty()) {
                None => recount(&mut j, prefix, order, was, halves),
                Some((name, _)) => {
                    if let Some(mut c) = j.at(&["components", name]).cloned() {
                        recount(&mut c, prefix, order, was, halves);
                        if let Some(mut all) = j.get("components").cloned() {
                            all.insert(name, c);
                            j.insert("components", all);
                        }
                    }
                }
            }
        }
        j
    }
}

impl Source for Edited {
    fn format(&self) -> String {
        self.inner.format()
    }
    fn path(&self) -> &Path {
        self.inner.path()
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn metadata(&self) -> Json {
        self.edits.recount(self.inner.tensors(), self.inner.metadata(), "")
    }
    fn config(&self) -> Json {
        self.edits.recount(self.inner.tensors(), self.inner.config(), "")
    }
    fn extras(&self) -> Json {
        self.inner.extras()
    }
    fn graph(&self) -> Option<Json> {
        let mut g = self.inner.graph()?;
        // Classic models (lines, trees) keep their numbers in the graph itself.
        for name in self.edits.changes.iter().filter(|(_, c)| !c.is_empty()).map(|c| c.0) {
            let (Ok((s, n)), Some(c)) = (self.from(name), self.changed(name)) else { continue };
            if !holds_numbers(&g) {
                break;
            }
            let (Ok(old), Ok(new)) = (s.read(n), self.whole(name, c)) else { continue };
            renumber(&mut g, &old.data, &new);
        }
        Some(g)
    }
    fn embedded_tokens(&self) -> Option<Vec<String>> {
        self.inner.embedded_tokens()
    }
    fn tokenizer_entries(&self) -> Option<Json> {
        self.inner.tokenizer_entries()
    }
    fn folder(&self) -> PathBuf {
        self.inner.folder()
    }
    fn read_range(&self, name: &str, start: u64, count: u64) -> Result<Vec<f32>> {
        let Some(c) = self.changed(name) else {
            let (s, n) = self.from(name)?;
            return s.read_range(n, start, count);
        };
        check_range(self.info(name)?, start, count)?;
        Ok(self.whole(name, c)?[start as usize..(start + count) as usize].to_vec())
    }
    fn mapped(&self, name: &str) -> Option<crate::map::Mapped> {
        if self.changed(name).is_some() {
            return None;
        }
        let (s, n) = self.from(name).ok()?;
        s.mapped(n)
    }
    fn quantized(&self, name: &str) -> Option<(u32, crate::map::Mapped)> {
        if self.changed(name).is_some() {
            return None;
        }
        let (s, n) = self.from(name).ok()?;
        s.quantized(n)
    }
    fn first_group(&self, name: &str) -> Option<(u32, usize, f32, f32)> {
        if self.changed(name).is_some() {
            return None;
        }
        let (s, n) = self.from(name).ok()?;
        s.first_group(n)
    }
    fn read_bytes(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        if self.changed(name).is_some() {
            // The changed values in the form the file has them.
            let x = self.read_range(name, start, count)?;
            return Ok(match self.info(name)?.dtype.as_str() {
                "float32" => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
                "float64" => x.iter().flat_map(|v| f64::from(*v).to_le_bytes()).collect(),
                "float16" => x.iter().flat_map(|v| crate::dtype::f32_to_f16(*v).to_le_bytes()).collect(),
                "bfloat16" => x.iter().flat_map(|v| crate::dtype::f32_to_bf16(*v).to_le_bytes()).collect(),
                _ => bail!("{name} was changed; read it as values"),
            });
        }
        let (s, n) = self.from(name)?;
        s.read_bytes(n, start, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t5_and_clip_count_only_the_blocks_that_changed() {
        let two = |n: usize| (0..n).map(Block::own).collect::<Vec<_>>();
        let parse = |s: &str| Json::parse(s).unwrap();
        let count = |mut j: Json, p: &str, n: usize| {
            recount(&mut j, p, &two(n), 2, true);
            (j.get("num_layers").and_then(Json::as_i64), j.get("num_decoder_layers").and_then(Json::as_i64))
        };
        assert_eq!(count(parse(r#"{"num_layers":2}"#), "decoder.block.", 1), (Some(2), Some(1)));
        assert_eq!(count(parse(r#"{"num_layers":2}"#), "encoder.block.", 3), (Some(3), Some(2)));
        assert_eq!(count(parse(r#"{"num_layers":2,"num_decoder_layers":2}"#), "encoder.block.", 1), (Some(1), Some(2)));
        let mut clip = parse(r#"{"text_config":{"num_hidden_layers":2},"vision_config":{"num_hidden_layers":2}}"#);
        recount(&mut clip, "vision_model.encoder.layers.", &two(1), 2, false);
        assert_eq!(clip.to_compact(), r#"{"text_config":{"num_hidden_layers":2},"vision_config":{"num_hidden_layers":1}}"#);
    }

    #[test]
    fn numbers_in_a_graph_follow_the_changed_weights() {
        let mut g = Json::parse(r#"{"nodes":[{"op":"LinearClassifier","attrs":{"coefficients":[-1.5,2.0,1.5,-2.0],"classes":[0,1]}}]}"#).unwrap();
        assert!(holds_numbers(&g));
        renumber(&mut g, &[1.5, -2.0], &[3.0, -4.0]);
        let v: Vec<f64> = g.get("nodes").unwrap().as_array().unwrap()[0].at(&["attrs", "coefficients"]).unwrap().as_array().unwrap().iter().filter_map(Json::as_f64).collect();
        assert_eq!(v, [-3.0, 4.0, 3.0, -4.0]);
    }

    fn info(shape: &[u64]) -> TensorInfo {
        TensorInfo::new("w", shape.to_vec(), "float32", 0)
    }

    #[test]
    fn names_give_their_blocks() {
        assert_eq!(numbered("model.layers.12.mlp.w"), Some(("model.layers.", 12, ".mlp.w")));
        assert_eq!(numbered("fc1.weight"), None);
        assert_eq!(numbered("0.weight"), None);
        let t: Vec<TensorInfo> = ["a.0.w", "a.1.w", "a.2.w", "b.0.w", "b.1.w", "c.0.w", "d"].iter().map(|n| TensorInfo::new(*n, vec![2], "float32", 8)).collect();
        let s = stacks(&t);
        assert_eq!(s.iter().map(|s| (s.prefix.as_str(), s.blocks)).collect::<Vec<_>>(), [("a.", 3), ("b.", 2)]);
        assert!(s[0].movable(&t));
        assert!(alike(&t, 0, &t, 2, "a."));
    }

    #[test]
    fn changes_do_what_they_say() {
        let i = info(&[2, 3]);
        let go = |c: Change| {
            let mut x = vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0];
            apply(&mut x, 2, &c, &i).unwrap();
            x
        };
        assert_eq!(go(Change::Scale(0.0)), [0.0; 6]);
        assert_eq!(go(Change::Prune(0.5)), [0.0, 0.0, 0.0, -4.0, 5.0, -6.0]);
        assert_eq!(go(Change::Rows { rows: vec![1], by: 2.0 }), [1.0, -2.0, 3.0, -8.0, 10.0, -12.0]);
        assert_eq!(go(Change::Cols { cols: vec![0], by: 0.0 }), [0.0, -2.0, 3.0, 0.0, 5.0, -6.0]);
        assert_eq!(go(Change::Low { a: Arc::new(vec![1.0, 0.0, 1.0]), b: Arc::new(vec![1.0, 2.0]), r: 1, scale: 0.5 }), [1.5, -2.0, 3.5, -3.0, 5.0, -5.0]);
        assert_eq!(go(Change::Set(vec![(4, 9.0)])), [1.0, -2.0, 3.0, -4.0, 9.0, -6.0]);
        assert_eq!(go(Change::Along { dir: Arc::new(vec![1.0, 0.0]), scale: 0.0 }), [0.0, 0.0, 0.0, -4.0, 5.0, -6.0]);
        assert_eq!(go(Change::Noise { share: 0.1, seed: 1 }), go(Change::Noise { share: 0.1, seed: 1 }));
        assert_ne!(go(Change::Noise { share: 0.1, seed: 1 }), go(Change::Noise { share: 0.1, seed: 2 }));
        let mut x = vec![1.0; 6];
        assert!(apply(&mut x, 2, &Change::Rows { rows: vec![2], by: 0.0 }, &i).is_err());
    }

    #[test]
    fn a_configuration_counts_the_blocks_again() {
        let mut j = crate::obj! { "num_hidden_layers" => 3, "num_attention_heads" => 3, "layer_types" => Json::Array(vec![Json::from("a"), Json::from("b"), Json::from("c")]), "text" => crate::obj! { "n_layer" => 3 } };
        recount(&mut j, "model.layers.", &[Block::own(2), Block::own(0)], 3, false);
        assert_eq!(j.to_compact(), r#"{"num_hidden_layers":2,"num_attention_heads":3,"layer_types":["c","a"],"text":{"n_layer":2}}"#);
        let mut j = crate::obj! { "encoder_layers" => 2, "decoder_layers" => 2 };
        recount(&mut j, "model.encoder.layers.", &[Block::own(0)], 2, false);
        assert_eq!(j.to_compact(), r#"{"encoder_layers":1,"decoder_layers":2}"#);
    }
}
