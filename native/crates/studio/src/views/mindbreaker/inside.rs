//! What a piece of the model is built of: its real weights as small raised cells on a tray.
//! Taller is stronger, the colour is the sign. A layer that looks for patterns shows its filters,
//! any other matrix a sample of its cells, a bias or a scale one row at the front.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use modeldive_core::source::{Source, TensorInfo};
use modeldive_engine::edit::table::Piece;
use modeldive_ui::Theme;

use super::super::f3d::rgb;
use super::Mindbreaker;
use crate::jobs::Job;
use crate::xr::scene::Cell;

/// Cells along a side of a sampled matrix, and the filters shown of a pattern layer.
const SIDE: usize = 24;
const FILTERS: usize = 48;
/// Cells on the whole table, on one piece at least, and on the chosen piece.
const ALL: usize = 4200;
const FEW: usize = 84;
const CHOSEN: usize = 760;
/// Tensors shown on one tray.
const PATCHES: usize = 9;
/// The most values read of a tensor at once.
const READ: usize = 1 << 20;

/// A sample of one tensor: real weights, -1 to 1 against its strongest ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    pub rows: usize,
    pub cols: usize,
    pub v: Vec<f32>,
    /// The size of one filter (rows, columns), when the tensor is a list of filters.
    pub filter: Option<(usize, usize)>,
}

type Key = (Option<usize>, String);

#[derive(Default)]
pub struct Inside {
    seen: Arc<Mutex<HashMap<Key, Arc<Sample>>>>,
    job: Option<Job<()>>,
    /// For how many donors the job was started.
    donors: Option<usize>,
}

/// `n` of the values, evenly spread: single weights, as they are.
pub(crate) fn some(v: &[f32], n: usize) -> Vec<f32> {
    let n = n.min(v.len()).max(1);
    (0..n).map(|i| v[i * v.len() / n]).collect()
}

/// The first `take` values of each of `n` rows of `one` values, evenly spread among the tensor's
/// `rows`. One read when it can be: a disk is slow at many small ones.
fn rows_of(src: &dyn Source, t: &TensorInfo, rows: usize, one: usize, n: usize, take: usize, most: usize) -> Option<Vec<f32>> {
    let read = |start: usize, count: usize| src.read_range(&t.name, start as u64, count as u64).ok().filter(|v| v.len() == count);
    let pick = |v: &[f32], step: &dyn Fn(usize) -> usize| (0..n).flat_map(|i| v[step(i) * one..step(i) * one + take].to_vec()).collect::<Vec<f32>>();
    if rows * one <= most {
        return Some(pick(&read(0, rows * one)?, &|i| i * rows / n));
    }
    if n * one <= most {
        return Some(pick(&read(0, n * one)?, &|i| i));
    }
    let mut v = Vec::with_capacity(n * take);
    for i in 0..n {
        v.extend(read(i * rows / n * one, take)?);
    }
    Some(v)
}

fn sample(src: &dyn Source, t: &TensorInfo) -> Option<Sample> {
    sample_of(src, t, READ)
}

/// The same with at most about `most` values read at once.
pub(crate) fn sample_of(src: &dyn Source, t: &TensorInfo, most: usize) -> Option<Sample> {
    let dims: Vec<usize> = t.shape.iter().map(|d| *d as usize).filter(|d| *d != 1).collect();
    let mut s = match dims.as_slice() {
        [] => Sample { rows: 1, cols: 1, v: rows_of(src, t, 1, 1, 1, 1, most)?, filter: None },
        [n] => {
            let v = some(&rows_of(src, t, 1, *n, 1, (*n).min(most), most)?, 2 * SIDE);
            Sample { rows: 1, cols: v.len(), v, filter: None }
        }
        // Filters: the first slice of each, whole when it is small.
        [n, rest @ ..] if t.shape.len() >= 3 && rest.last().is_some_and(|k| *k <= 16) => {
            let kw = rest[rest.len() - 1];
            let kh = if t.shape.len() >= 4 && rest.len() >= 2 && rest[rest.len() - 2] <= 16 { rest[rest.len() - 2] } else { 1 };
            let one: usize = rest.iter().product();
            let f = (*n).min(FILTERS);
            let mut v = rows_of(src, t, *n, one, f, kh * kw, most)?;
            let (h, w) = (kh.min(7), kw.min(7));
            if (h, w) != (kh, kw) {
                v = (0..f * h * w).map(|k| v[(k / (h * w)) * kh * kw + ((k / w) % h) * kh / h * kw + (k % w) * kw / w]).collect();
            }
            Sample { rows: f, cols: h * w, v, filter: Some((h, w)) }
        }
        [n, rest @ ..] => {
            let one: usize = rest.iter().product();
            let (r, c) = ((*n).min(SIDE), one.min(SIDE));
            let wide = one.min(most / SIDE);
            let v = rows_of(src, t, *n, one, r, wide, most)?.chunks_exact(wide).flat_map(|x| some(x, c)).collect();
            Sample { rows: r, cols: c, v, filter: None }
        }
    };
    let mut a: Vec<f32> = s.v.iter().map(|x| if x.is_finite() { x.abs() } else { 0.0 }).collect();
    a.sort_by(f32::total_cmp);
    // One huge value among thousands must not flatten the rest; a short row shows its largest.
    let top = a[if s.rows > 1 { (a.len() - 1) * 97 / 100 } else { a.len() - 1 }].max(1e-12);
    s.v.iter_mut().for_each(|x| *x = if x.is_finite() { (*x / top).clamp(-1.0, 1.0) } else { 0.0 });
    Some(s)
}

/// Where a tensor lies on its tray: the way the numbers go through the block.
fn turn(rest: &str) -> usize {
    let r = rest.to_ascii_lowercase();
    let at = |v: &[&str]| v.iter().any(|k| r.contains(k));
    if at(&["q_proj", "query", "attn_q", ".wq", "k_proj", "key", "attn_k", "v_proj", "value", "attn_v", "c_attn", "qkv", "in_proj", "in_layers"]) {
        1
    } else if at(&["o_proj", "attn_output", "attn.c_proj", "out_proj", "attention.output", "selfattention.o"]) {
        2
    } else if at(&["down_proj", "ffn_down", "mlp.c_proj", "fc2", "output.dense", "wo.weight", "lin2"]) {
        4
    } else if at(&["mlp", "ffn", "fc", "intermediate", "feed_forward", "densereludense", "gate"]) {
        3
    } else {
        2
    }
}

/// A piece on the stage: half the size of its tray, how far below the piece's place it lies, its
/// cells, and the tensors on it.
pub struct Built {
    pub half: [f32; 3],
    pub down: f32,
    pub cells: Vec<Cell>,
    pub parts: Vec<Patch>,
}

/// Where a tensor lies on the tray.
pub struct Patch {
    /// What follows the root in its name.
    pub rest: String,
    /// Its middle from the tray's, and half its size.
    pub d: [f32; 3],
    pub h: [f32; 3],
    /// Its cells among the tray's.
    pub cells: std::ops::Range<usize>,
}

impl Mindbreaker {
    /// Start reading, once; other models' pieces when they come.
    pub(super) fn look_inside(&mut self, src: &Arc<dyn Source>) {
        if self.inside.donors == Some(self.donors.len()) || self.inside.job.as_ref().is_some_and(|j| j.result.is_none()) {
            return;
        }
        self.inside.donors = Some(self.donors.len());
        let mut list: Vec<(Key, Arc<dyn Source>, TensorInfo)> = Vec::new();
        for p in &self.table.pieces {
            let from = p.block.model.and_then(|d| self.donors.get(d)).unwrap_or(src);
            list.extend(self.shown(p).into_iter().map(|(_, t)| ((p.block.model, t.name.clone()), from.clone(), t)));
        }
        let seen = self.inside.seen.clone();
        self.inside.job = Some(Job::spawn(move |_| {
            for (key, from, t) in list {
                modeldive_core::stop::check().map_err(|e| e.to_string())?;
                if seen.lock().is_ok_and(|s| s.contains_key(&key)) {
                    continue;
                }
                if let (Some(s), Ok(mut all)) = (sample(from.as_ref(), &t), seen.lock()) {
                    all.insert(key, Arc::new(s));
                }
            }
            Ok(())
        }));
    }

    pub(super) fn looking_inside(&self) -> bool {
        self.inside.job.as_ref().is_some_and(|j| j.result.is_none())
    }

    /// Changes while the weights come in, in a few steps: every one builds the scene anew.
    pub(super) fn inside_key(&mut self) -> usize {
        let done = self.inside.job.as_mut().is_none_or(|j| !j.running());
        let n = self.inside.seen.lock().map_or(0, |s| s.len());
        if done { usize::MAX - n } else { n / 48 }
    }

    /// The tensors of a piece that are shown: the largest, in the order they are used.
    fn shown(&self, p: &Piece) -> Vec<(String, TensorInfo)> {
        let mut v = self.tensors(p);
        v.sort_by_key(|(_, t)| std::cmp::Reverse((t.shape.iter().filter(|d| **d > 1).count() > 1, t.numel())));
        v.truncate(PATCHES);
        v.sort_by_key(|(r, _)| turn(r));
        v
    }

    /// The weights as the changes on the table make them.
    fn changed(p: &Piece, s: &Sample) -> Vec<f32> {
        let mut v = s.v.clone();
        if p.prune > 0.0 && s.rows > 1 {
            let mut a: Vec<f32> = v.iter().map(|x| x.abs()).collect();
            a.sort_by(f32::total_cmp);
            let least = a[((a.len() as f32 * p.prune) as usize).min(a.len() - 1)];
            v.iter_mut().filter(|x| x.abs() < least || p.prune >= 1.0).for_each(|x| *x = 0.0);
        }
        if p.noise > 0.0 && s.rows > 1 {
            let mut k = p.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for x in &mut v {
                k ^= k << 13;
                k ^= k >> 7;
                k ^= k << 17;
                *x += ((k >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * p.noise;
            }
        }
        v.iter().map(|x| x * if p.off { 0.0 } else { p.level }).collect()
    }

    /// Build a piece whose place is `half` around its centre. `tint`: the colour of its strength
    /// (heat), instead of the two signs; `apart`: every tensor in a colour of its own (X-ray).
    pub(super) fn built(&self, p: &Piece, half: [f32; 3], th: &Theme, tint: Option<[u8; 3]>, apart: bool) -> Built {
        let standing = self.table.pieces.iter().filter(|p| !p.off).count().max(1);
        let chosen = self.chosen == Some(p.id);
        let budget = if chosen { CHOSEN } else { (ALL / standing).clamp(FEW, 420) };
        let thick = (half[1] * 0.16).max(0.003);
        let down = half[1] - thick;
        let mut b = Built { half: [half[0], thick, half[2]], down, cells: Vec::new(), parts: Vec::new() };
        let floor = [18, 25, 39];
        // A dark floor inside the coloured frame.
        b.cells.push(Cell { d: [0.0, thick, 0.0], h: [half[0] * 0.955, thick * 0.14, half[2] * 0.935], c: floor });
        let (Ok(seen), room) = (self.inside.seen.lock(), half[1] * 2.0 - thick * 2.0) else { return b };
        // What it wears instead of its own weights.
        let worn: BTreeMap<String, String> = p.wears.as_ref().and_then(|w| self.table.pieces.iter().find(|q| q.root == *w)).map(|q| self.tensors(q).into_iter().map(|(r, t)| (r, t.name)).collect()).unwrap_or_default();
        let all: Vec<(String, Arc<Sample>, f32)> = self.shown(p).into_iter().filter_map(|(r, t)| {
            let name = worn.get(&r).cloned().unwrap_or_else(|| t.name.clone());
            seen.get(&(p.block.model, name)).map(|s| (r, s.clone(), (t.numel() as f32).ln_1p()))
        }).collect();
        drop(seen);
        let (flat, big): (Vec<_>, Vec<_>) = all.into_iter().partition(|(_, s, _)| s.rows < 2 && s.filter.is_none());
        let shade = |v: f32, part: usize| -> [u8; 3] {
            let k = v.abs().min(1.0).powf(0.6);
            let to = if apart { rgb(th.palette[(part + 1) % 8]) } else { tint.unwrap_or_else(|| rgb(th.diverge[usize::from(v >= 0.0)])) };
            std::array::from_fn(|i| (f32::from(floor[i]) + (f32::from(to[i]) - f32::from(floor[i])) * (0.22 + 0.78 * k)) as u8)
        };
        // One cell: from the floor up.
        let put = |b: &mut Built, x: f32, z: f32, w: f32, d: f32, v: f32, tall: f32| {
            let h = (tall * (0.05 + 0.95 * v.abs().min(1.6))).max(0.0008);
            b.cells.push(Cell { d: [x, thick * 1.14 + h * 0.5, z], h: [w * 0.5, h * 0.5, d * 0.5], c: shade(v, b.parts.len()) });
        };
        let (left, right) = (-half[0] * 0.92, half[0] * 0.92);
        let (back, front) = (-half[2] * 0.88, half[2] * 0.88);
        // Scales and biases have the front row, or the whole tray when there is nothing else.
        let row = if flat.is_empty() { 0.0 } else if big.is_empty() { front - back } else { (front - back) * 0.13 };
        let n = flat.len() as f32;
        for (i, (rest, s, _)) in flat.iter().enumerate() {
            let (w, from) = ((right - left) / n, b.cells.len());
            let x0 = left + i as f32 * w;
            let k = s.v.len().min((budget / 6 / flat.len()).max(8));
            let step = w * 0.94 / k as f32;
            for (j, v) in some(&Self::changed(p, s), k).iter().enumerate() {
                put(&mut b, x0 + (j as f32 + 0.5) * step, front - row * 0.5, step * 0.72, row * if big.is_empty() { 0.8 } else { 0.72 }, *v, room * 0.55);
            }
            b.parts.push(Patch { rest: rest.clone(), d: [x0 + w * 0.47, thick, front - row * 0.5], h: [w * 0.47, room, row * 0.45], cells: from..b.cells.len() });
        }
        let total: f32 = big.iter().map(|b| b.2).sum::<f32>().max(1e-6);
        let (deep, mut x0) = (front - back - row - if row > 0.0 { half[2] * 0.09 } else { 0.0 }, left);
        for (rest, s, share) in &big {
            let (w, start) = ((right - left) * share / total, b.cells.len());
            let wide = w * if big.len() > 1 { 0.9 } else { 1.0 };
            let v = Self::changed(p, s);
            let mine = ((budget as f32 * 0.86 * share / total) as usize).max(6);
            if let Some((kh, kw)) = s.filter {
                // Filters side by side, each with its own cells.
                let f = s.rows.min((mine / (kh * kw)).max(2));
                let across = ((f as f32 * wide / deep * kh as f32 / kw as f32).sqrt().round() as usize).clamp(1, f);
                let down = f.div_ceil(across);
                let (fw, fd) = (wide / across as f32, deep / down as f32);
                for i in 0..f {
                    let from = i * s.rows / f * kh * kw;
                    let (ox, oz) = (x0 + (i % across) as f32 * fw + fw * 0.09, back + (i / across) as f32 * fd + fd * 0.09);
                    let (cw, cd) = (fw * 0.82 / kw as f32, fd * 0.82 / kh as f32);
                    for k in 0..kh * kw {
                        put(&mut b, ox + ((k % kw) as f32 + 0.5) * cw, oz + ((k / kw) as f32 + 0.5) * cd, cw * 0.94, cd * 0.94, v[from + k], room);
                    }
                }
            } else {
                let cols = ((mine as f32 * wide / deep).sqrt().round() as usize).clamp(1, s.cols);
                let rows = (mine / cols).clamp(1, s.rows);
                let (cw, cd) = (wide / cols as f32, deep / rows as f32);
                for i in 0..rows {
                    let r = i * s.rows / rows;
                    for (j, v) in some(&v[r * s.cols..(r + 1) * s.cols], cols).iter().enumerate() {
                        put(&mut b, x0 + (j as f32 + 0.5) * cw, back + (i as f32 + 0.5) * cd, cw * 0.8, cd * 0.8, *v, room);
                    }
                }
            }
            b.parts.push(Patch { rest: rest.clone(), d: [x0 + wide * 0.5, thick, back + deep * 0.5], h: [wide * 0.5, room, deep * 0.5], cells: start..b.cells.len() });
            x0 += w;
        }
        // From below (a headset stands beside the tower) the same weights, flat, as on a chip.
        if !chosen && !apart {
            let under: Vec<Cell> = b.cells.iter().map(|c| Cell { d: [c.d[0], -thick - 0.0004, c.d[2]], h: [c.h[0], if c.h[0] > half[0] * 0.9 { 0.0003 } else { 0.0009 }, c.h[2]], c: c.c }).collect();
            b.cells.extend(under);
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_of_tensor_gives_its_own_weights() {
        let src = modeldive_core::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/examples/cnn_digits.onnx")).unwrap();
        for t in src.tensors().iter().filter(|t| t.readable && t.numel() > 0) {
            let s = sample(src.as_ref(), t).unwrap_or_else(|| panic!("{}", t.name));
            assert_eq!(s.v.len(), s.rows * s.cols, "{}", t.name);
            assert_eq!(s.filter.is_some(), t.shape.len() >= 3, "{}", t.name);
            assert!(s.v.iter().any(|v| *v != 0.0) && s.v.iter().all(|v| v.abs() <= 1.0), "{}", t.name);
        }
    }

    #[test]
    fn the_cells_are_weights_as_they_are() {
        assert_eq!(some(&[0.1, -0.5, 0.2, 0.3], 2), [0.1, 0.2]);
        assert_eq!(some(&[1.0], 9), [1.0]);
    }

    #[test]
    fn changes_on_the_table_show_on_the_cells() {
        let t = vec![TensorInfo::new("a.weight", vec![2, 2], "float32", 16)];
        let mut p = modeldive_engine::edit::table::Table::new(&t).pieces[0].clone();
        let s = Sample { rows: 2, cols: 2, v: vec![0.1, -0.2, 0.8, -1.0], filter: None };
        p.prune = 0.5;
        p.level = 0.5;
        assert_eq!(Mindbreaker::changed(&p, &s), [0.0, 0.0, 0.4, -0.5]);
    }
}
