//! The fronts of the file's building (`halls::file_building`): every room shows a sample of its
//! own weights, standing out of the wall. Further out is stronger, the colour is the sign.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use modeldive_core::source::{Source, TensorInfo};

use super::scene::Cell;
use crate::jobs::Job;
use crate::views::mindbreaker::inside::{sample_of, some, Sample};

/// A sample of one tensor.
pub type Weight = Sample;
/// Weights read so far, by tensor.
pub type Weights = HashMap<String, Arc<Sample>>;

/// Cells on the whole building, about.
pub const ALL: usize = 5600;
/// Tensors whose weights are read, the largest first; the rest are thin slices anyway.
const READ: usize = 1500;
/// Values read of one at most: the model itself may be loading from the same disk.
const AT_ONCE: usize = 1 << 18;
/// The dark wall behind the cells.
pub const FLOOR: [u8; 3] = [18, 25, 39];
/// Negative and positive weights, as in the app.
const SIGNS: [[u8; 3]; 2] = [[74, 144, 245], [255, 150, 62]];

/// The front of one room.
pub struct Front {
    pub half: [f32; 3],
    /// How the tensor is stored, as a stripe along the foot.
    pub stripe: [u8; 3],
    pub budget: usize,
    /// Its roof is seen too.
    pub top: bool,
}

impl Front {
    pub fn cells(&self, s: Option<&Sample>) -> Vec<Cell> {
        let [hx, hy, hz] = self.half;
        let mut out = vec![Cell { d: [0.0, -hy * 0.94, 0.0], h: [hx, hy * 0.06, hz + 0.004], c: self.stripe }];
        let Some(s) = s else { return out };
        // One strongest weight of a room sets how far its cells come out.
        let far = (hy * 0.28).clamp(0.006, 0.03);
        let (w, h) = (hx * 1.92, hy * 1.8);
        let mid = hy * 0.06;
        for [x, y, cw, ch, v] in laid(s, w, h, self.budget) {
            let out_by = far * (0.06 + 0.94 * v.abs().min(1.0));
            let c = shade(v);
            for side in [1.0, -1.0] {
                out.push(Cell { d: [x * side, mid + y, side * (hz + out_by * 0.5)], h: [cw * 0.5, ch * 0.5, out_by * 0.5], c });
            }
            if self.top {
                let up = out_by * 0.6;
                out.push(Cell { d: [x, hy + up * 0.5, -y * hz / hy], h: [cw * 0.5, up * 0.5, ch * 0.5 * hz / hy], c });
            }
        }
        out
    }
}

fn shade(v: f32) -> [u8; 3] {
    let (k, to) = (0.2 + 0.8 * v.abs().min(1.0).powf(0.6), SIGNS[usize::from(v >= 0.0)]);
    std::array::from_fn(|i| (f32::from(FLOOR[i]) + (f32::from(to[i]) - f32::from(FLOOR[i])) * k) as u8)
}

/// A plate on a wall beside the walk (an equation): a dark board in a frame of the plate's own
/// colour; on both faces the tensors the equation uses, side by side.
pub fn plate(half: [f32; 3], frame: [u8; 3], budget: usize, all: &[Arc<Sample>]) -> Vec<Cell> {
    let [hx, hy, hz] = half;
    let bar = 0.007;
    let mut out: Vec<Cell> = [-1.0f32, 1.0].iter().flat_map(|k| [Cell { d: [0.0, k * hy, 0.0], h: [hx + 0.003, bar, hz + bar], c: frame }, Cell { d: [0.0, 0.0, k * hz], h: [hx + 0.003, hy, bar], c: frame }]).collect();
    let one = hz * 1.9 / all.len().max(1) as f32;
    for (i, s) in all.iter().enumerate() {
        let z = -hz * 0.95 + one * (i as f32 + 0.5);
        for [x, y, cw, ch, v] in laid(s, one * 0.94, hy * 1.82, budget / all.len()) {
            let far = 0.002 + 0.022 * v.abs().min(1.0);
            for side in [-1.0, 1.0] {
                out.push(Cell { d: [side * (hx + far * 0.5), y, z + x], h: [far * 0.5, ch * 0.5, cw * 0.5], c: shade(v) });
            }
        }
    }
    out
}

/// Values standing on a tray, in two rows: taller is stronger, the colour is the sign.
pub fn tray(half: [f32; 3], v: &[f32]) -> Vec<Cell> {
    let m = v.iter().fold(1e-9f32, |m, x| m.max(x.abs()));
    let cols = v.len().div_ceil(2).max(1);
    let (w, d) = (half[0] * 1.88 / cols as f32, half[2] * 0.92);
    v.iter().enumerate().map(|(i, x)| {
        let h = 0.003 + 0.05 * (x / m).abs();
        let (c, r) = ((i % cols) as f32 - (cols as f32 - 1.0) / 2.0, (i / cols) as f32 - 0.5);
        Cell { d: [c * w, half[1] + h * 0.5, r * d], h: [w * 0.4, h * 0.5, d * 0.4], c: shade(x / m) }
    }).collect()
}

/// A sample laid out on a wall `w` by `h`, in about `budget` cells:
/// (across, up, wide, high, value), from the middle.
fn laid(s: &Sample, w: f32, h: f32, budget: usize) -> Vec<[f32; 5]> {
    let mut lay: Vec<[f32; 5]> = Vec::new();
    if let Some((kh, kw)) = s.filter {
        // Filters side by side, each with its own cells.
        let n = s.rows.min((budget / (kh * kw)).max(1));
        let across = ((n as f32 * w / h * kh as f32 / kw as f32).sqrt().round() as usize).clamp(1, n);
        // Whole rows only: no hole at the end of the wall.
        let (down, n) = (n / across, n / across * across);
        let (fw, fh) = (w / across as f32, h / down as f32);
        let (cw, ch) = (fw * 0.84 / kw as f32, fh * 0.84 / kh as f32);
        for i in 0..n {
            let from = i * s.rows / n * kh * kw;
            let (ox, oy) = ((i % across) as f32 * fw + fw * 0.08 - w * 0.5, h * 0.5 - (i / across) as f32 * fh - fh * 0.08);
            lay.extend((0..kh * kw).map(|k| [ox + ((k % kw) as f32 + 0.5) * cw, oy - ((k / kw) as f32 + 0.5) * ch, cw * 0.92, ch * 0.92, s.v[from + k]]));
        }
    } else {
        // A single row of values (a bias, a scale) goes up a narrow room, across a wide one.
        let (rows, cols, v) = if s.rows == 1 && w < h { (s.cols, 1, &s.v) } else { (s.rows, s.cols, &s.v) };
        let c = ((budget as f32 * w / h).sqrt().round() as usize).clamp(1, cols);
        let r = (budget / c).clamp(1, rows);
        let (cw, ch) = (w / c as f32, h / r as f32);
        for i in 0..r {
            let row = i * rows / r * cols;
            lay.extend(some(&v[row..row + cols], c).into_iter().enumerate().map(|(j, v)| [(j as f32 + 0.5) * cw - w * 0.5, h * 0.5 - (i as f32 + 0.5) * ch, cw * 0.84, ch * 0.84, v]));
        }
    }
    lay
}

/// The weights of the open model's building, read once in the background.
#[derive(Default)]
pub struct Reading(Mutex<State>);

#[derive(Default)]
struct State {
    of: (usize, usize),
    /// What the job has read, and what is shown of it: a few steps, not one per tensor.
    seen: Arc<Mutex<Weights>>,
    shown: Arc<Weights>,
    at: Option<Instant>,
    job: Option<Job<()>>,
}

impl Reading {
    pub fn of(&self, src: &Arc<dyn Source>) -> Arc<Weights> {
        let Ok(mut s) = self.0.lock() else { return Arc::default() };
        let of = (Arc::as_ptr(src).cast::<()>() as usize, src.tensors().len());
        if s.of != of {
            *s = State { of, at: Some(Instant::now()), ..Default::default() };
            let mut list: Vec<TensorInfo> = src.tensors().iter().filter(|t| t.readable && t.numel() > 0).cloned().collect();
            list.sort_by_key(|t| std::cmp::Reverse(t.nbytes));
            list.truncate(READ);
            let (src, seen) = (src.clone(), s.seen.clone());
            s.job = Some(Job::spawn(move |_| {
                for t in list {
                    modeldive_core::stop::check().map_err(|e| e.to_string())?;
                    if let (Some(v), Ok(mut all)) = (sample_of(src.as_ref(), &t, AT_ONCE), seen.lock()) {
                        all.insert(t.name, Arc::new(v));
                    }
                }
                Ok(())
            }));
        }
        if s.at.is_some() {
            let done = s.job.as_mut().is_none_or(|j| !j.running());
            if done || s.at.is_some_and(|t| t.elapsed() > Duration::from_millis(700)) {
                let now = s.seen.lock().map(|v| v.clone()).unwrap_or_default();
                s.shown = Arc::new(now);
                s.at = (!done).then(Instant::now);
            }
        }
        s.shown.clone()
    }
}
