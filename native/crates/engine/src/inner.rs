//! Inside any model while it runs: what each layer hands on, and changing it on the way.
//!
//! Every runner calls `layer` (rows of features) or `planes` (channels first) with what a layer
//! hands to the next. Outside `listening` and `changing` that costs one look at a thread's own
//! cell. `listening` keeps the mean of every layer; `changing` takes a direction out of what is
//! handed on, or adds one. This is how a behaviour is found and changed in models that are not
//! language models (those have their own controls).

use std::cell::RefCell;
use std::sync::Arc;

/// What one layer handed on, over a whole run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Heard {
    /// Mean of every feature over places (words, tiles, moments).
    pub mean: Vec<f32>,
    /// The length of the row at each place, in the last pass through this layer.
    pub norms: Vec<f32>,
    pub rows: usize,
}

/// What is done to one layer's output.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Turn {
    pub dir: Vec<f32>,
    /// The share of the direction taken out of every row.
    pub remove: f32,
    /// How much of the direction is added to every row.
    pub push: f32,
    /// Give every row the length it had.
    pub keep_norm: bool,
}

/// One output of a layer (or all of them) made weaker, stronger or silent: `h * scale + add`.
#[derive(Debug, Clone, PartialEq)]
pub struct Adjust {
    pub layer: usize,
    pub unit: Option<usize>,
    pub scale: f32,
    pub add: f32,
}

enum Ear {
    Adjust(Arc<Vec<Adjust>>),
    /// What was heard, and the one place listened to (a node of a graph) when it is not all of them.
    Listen(Vec<Heard>, Option<usize>),
    Change(Arc<Vec<Option<Turn>>>),
}

thread_local! {
    static EAR: RefCell<Option<Ear>> = const { RefCell::new(None) };
}

struct Back(Option<Ear>);
impl Drop for Back {
    fn drop(&mut self) {
        let old = self.0.take();
        EAR.with(|e| *e.borrow_mut() = old);
    }
}

fn with<R>(ear: Ear, f: impl FnOnce() -> R) -> (R, Option<Ear>) {
    let _back = Back(EAR.with(|e| e.borrow_mut().replace(ear)));
    let r = f();
    (r, EAR.with(|e| e.borrow_mut().take()))
}

/// Run `f` and hear what every layer of the model it runs hands on.
pub fn listening<R>(f: impl FnOnce() -> R) -> (R, Vec<Heard>) {
    listening_at(None, f)
}

/// The same at one place only, wherever a layer has that many.
pub fn listening_at<R>(place: Option<usize>, f: impl FnOnce() -> R) -> (R, Vec<Heard>) {
    let (r, ear) = with(Ear::Listen(Vec::new(), place), f);
    let heard = match ear {
        Some(Ear::Listen(v, _)) => v,
        _ => Vec::new(),
    };
    (r, heard)
}

/// Run `f` with the output of the layers changed.
pub fn changing<R>(turns: &Arc<Vec<Option<Turn>>>, f: impl FnOnce() -> R) -> R {
    if turns.iter().all(Option::is_none) {
        return f();
    }
    with(Ear::Change(turns.clone()), f).0
}

/// Run `f` with single outputs of its layers adjusted.
pub fn adjusting<R>(edits: &Arc<Vec<Adjust>>, f: impl FnOnce() -> R) -> R {
    if edits.is_empty() {
        return f();
    }
    with(Ear::Adjust(edits.clone()), f).0
}

/// Is anything listening or changing on this thread?
#[inline]
pub fn awake() -> bool {
    EAR.with(|e| e.borrow().is_some())
}

/// Is something being changed (and not only listened to) on this thread?
pub fn turning() -> bool {
    EAR.with(|e| matches!(*e.borrow(), Some(Ear::Change(_) | Ear::Adjust(_))))
}

/// Layer `l` hands on `h`: rows of `width` features.
#[inline]
pub fn layer(l: usize, h: &mut [f32], width: usize) {
    if awake() {
        turn(l, h, width, 1);
    }
}

/// Layer `l` hands on `h`: `channels` planes one after the other.
#[inline]
pub fn planes(l: usize, h: &mut [f32], channels: usize) {
    if awake() && channels > 0 {
        let places = h.len() / channels;
        turn(l, h, channels, places);
    }
}

/// `gap`: how far one feature of a place is from the next (1: rows, else planes).
fn turn(l: usize, h: &mut [f32], d: usize, gap: usize) {
    if d == 0 || h.is_empty() || !h.len().is_multiple_of(d) {
        return;
    }
    let rows = h.len() / d;
    let at = |r: usize, k: usize| if gap == 1 { r * d + k } else { k * gap + r };
    EAR.with(|e| match e.borrow_mut().as_mut() {
        Some(Ear::Listen(v, place)) => {
            if v.len() <= l {
                v.resize_with(l + 1, Heard::default);
            }
            let x = &mut v[l];
            if x.mean.len() != d {
                *x = Heard { mean: vec![0.0; d], ..Default::default() };
            }
            let one = place.filter(|p| *p < rows);
            let (from, to) = one.map_or((0, rows), |p| (p, p + 1));
            let (old, all) = (x.rows as f64, (x.rows + to - from) as f64);
            for k in 0..d {
                let s: f64 = (from..to).map(|r| f64::from(h[at(r, k)])).sum();
                x.mean[k] = ((f64::from(x.mean[k]) * old + s) / all) as f32;
            }
            x.rows += to - from;
            x.norms = (0..rows).map(|r| (0..d).map(|k| h[at(r, k)].powi(2)).sum::<f32>().sqrt()).collect();
        }
        Some(Ear::Adjust(edits)) => {
            for a in edits.iter().filter(|a| a.layer == l && a.unit.is_none_or(|u| u < d)) {
                for k in a.unit.map_or(0..d, |u| u..u + 1) {
                    (0..rows).for_each(|r| h[at(r, k)] = h[at(r, k)] * a.scale + a.add);
                }
            }
        }
        Some(Ear::Change(t)) => {
            let Some(Some(t)) = t.get(l) else { return };
            let long = t.dir.iter().map(|x| x * x).sum::<f32>();
            if t.dir.len() != d || long < 1e-20 {
                return;
            }
            for r in 0..rows {
                let was: f32 = if t.keep_norm { (0..d).map(|k| h[at(r, k)].powi(2)).sum::<f32>().sqrt() } else { 0.0 };
                let on: f32 = (0..d).map(|k| h[at(r, k)] * t.dir[k]).sum::<f32>() / long;
                let by = t.push - t.remove * on;
                (0..d).for_each(|k| h[at(r, k)] += by * t.dir[k]);
                if t.keep_norm {
                    let now: f32 = (0..d).map(|k| h[at(r, k)].powi(2)).sum::<f32>().sqrt();
                    if now > 1e-12 {
                        (0..d).for_each(|k| h[at(r, k)] *= was / now);
                    }
                }
            }
        }
        None => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_is_heard_the_same_in_rows_and_in_planes() {
        // Two places, three features.
        let rows = [1.0f32, 2.0, 3.0, 5.0, 6.0, 7.0];
        let flat = [1.0f32, 5.0, 2.0, 6.0, 3.0, 7.0];
        let (_, a) = listening(|| layer(1, &mut rows.clone(), 3));
        let (_, b) = listening(|| planes(1, &mut flat.clone(), 3));
        assert_eq!(a, b);
        assert_eq!(a[1].mean, [3.0, 4.0, 5.0]);
        assert_eq!((a.len(), a[0].rows, a[1].rows), (2, 0, 2));
        assert!(!awake());
    }

    #[test]
    fn a_direction_is_taken_out_or_added() {
        let t = |remove, push| Arc::new(vec![Some(Turn { dir: vec![2.0, 0.0], remove, push, keep_norm: false })]);
        let run = |t: &Arc<Vec<Option<Turn>>>| {
            let mut h = [3.0f32, 4.0];
            changing(t, || layer(0, &mut h, 2));
            h
        };
        assert_eq!(run(&t(1.0, 0.0)), [0.0, 4.0]);
        assert_eq!(run(&t(0.0, 0.5)), [4.0, 4.0]);
        let mut h = [3.0f32, 4.0];
        layer(0, &mut h, 2);
        assert_eq!(h, [3.0, 4.0]);
    }

    #[test]
    fn single_outputs_are_silenced_or_turned_up() {
        let run = |unit, scale, planar: bool| {
            let mut h = [1.0f32, 2.0, 3.0, 4.0];
            adjusting(&Arc::new(vec![Adjust { layer: 1, unit, scale, add: 0.0 }]), || if planar { planes(1, &mut h, 2) } else { layer(1, &mut h, 2) });
            h
        };
        assert_eq!(run(Some(0), 0.0, false), [0.0, 2.0, 0.0, 4.0]);
        assert_eq!(run(Some(0), 0.0, true), [0.0, 0.0, 3.0, 4.0]);
        assert_eq!(run(None, 2.0, false), [2.0, 4.0, 6.0, 8.0]);
        assert_eq!(run(Some(9), 0.0, false), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn a_failing_run_leaves_nothing_behind() {
        let r = std::panic::catch_unwind(|| listening(|| panic!("stop")));
        assert!(r.is_err() && !awake());
    }
}
