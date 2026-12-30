//! Drawing shared by the forecasting views (Forecast, the Live time-series style, the tutorial
//! lessons): the history line with the model's context window, the quantile fan (5–95 and 10–90
//! bands, median), sample paths, attention over the context, and the per-step distribution card.

use modeldive_engine::ts::{Forecast, Span};
use modeldive_ui::canvas::{Color, Rect};
use modeldive_ui::{Font, Ui};

use crate::glossary::{c, BLUE, GOLD, INK, MUTED, ORANGE, PANEL, PINK, TEAL};
use crate::lang::{tr, trf};

/// What to draw on the chart.
#[derive(Default)]
pub struct Fan<'a> {
    pub history: &'a [f32],
    /// Actual values after the history (a back-test), drawn as a dashed line.
    pub truth: &'a [f32],
    pub forecast: Option<&'a Forecast>,
    /// Show history from this index (zoom on the recent past).
    pub from: usize,
    /// Reveal only this many forecast steps (Live).
    pub upto: Option<usize>,
    /// Sample paths to draw (thin lines).
    pub paths: usize,
    /// Attention weights over the forecast's spans to shade on the history.
    pub weights: Option<&'a [f32]>,
    /// The highlighted forecast step.
    pub step: Option<usize>,
    /// Draw arcs from the highlighted step back to the heaviest spans.
    pub arcs: bool,
    /// The sliding context window [start, end) to outline (Live).
    pub window: Option<(usize, usize)>,
    /// Only the 10–90 band (Live: half the fill work).
    pub inner_only: bool,
}

/// The mapping from series index / value to pixels.
pub struct Frame {
    pub r: Rect,
    pub from: usize,
    pub total: usize,
    pub lo: f32,
    pub hi: f32,
    pub split: usize,
}

impl Frame {
    pub fn x(&self, i: f32) -> f32 {
        self.r.x + (i - self.from as f32) / ((self.total - self.from).max(2) - 1) as f32 * self.r.w
    }
    pub fn y(&self, v: f32) -> f32 {
        self.r.bottom() - (v - self.lo) / (self.hi - self.lo).max(1e-9) * self.r.h
    }
    /// The forecast step under pixel x, if any.
    pub fn step_at(&self, x: f32, horizon: usize) -> Option<usize> {
        let i = self.from as f32 + (x - self.r.x) / self.r.w * ((self.total - self.from).max(2) - 1) as f32;
        let t = (i - self.split as f32).round();
        (t >= 0.0 && (t as usize) < horizon).then_some(t as usize)
    }
}

fn finite(v: &[f32]) -> impl Iterator<Item = f32> + '_ {
    v.iter().copied().filter(|x| x.is_finite())
}

/// Band between two curves over steps (x per step), as triangles.
fn band(ui: &mut Ui, fr: &Frame, lo: &[f32], hi: &[f32], start: usize, color: Color) {
    for t in 1..lo.len().min(hi.len()) {
        let (x0, x1) = (fr.x((start + t - 1) as f32), fr.x((start + t) as f32));
        let (a0, a1, b0, b1) = (fr.y(lo[t - 1]), fr.y(lo[t]), fr.y(hi[t - 1]), fr.y(hi[t]));
        if [a0, a1, b0, b1].iter().any(|v| !v.is_finite()) {
            continue;
        }
        ui.canvas.fill_triangle([(x0, b0), (x1, b1), (x1, a1)], color);
        ui.canvas.fill_triangle([(x0, b0), (x1, a1), (x0, a0)], color);
    }
}

/// Draw the chart; returns the frame (for hit-testing) and the hovered forecast step.
pub fn fan(ui: &mut Ui, r: Rect, d: &Fan) -> (Frame, Option<usize>) {
    ui.canvas.fill_round_rect(r, 8.0, c(PANEL));
    let r = r.inset(10.0).pad(34.0, 4.0, 4.0, 16.0);
    let horizon = d.forecast.map(|f| f.horizon).unwrap_or(0).max(d.truth.len());
    let split = d.history.len();
    let from = d.from.min(split.saturating_sub(2));
    let total = split + horizon.max(1);
    let shown = d.upto.unwrap_or(horizon).min(horizon);
    // Value range over what is visible.
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for v in finite(&d.history[from..]).chain(finite(d.truth)) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let (q05, q10, q50, q90, q95) = match d.forecast {
        Some(f) => (f.quantiles(0.05), f.quantiles(0.1), f.median(), f.quantiles(0.9), f.quantiles(0.95)),
        None => Default::default(),
    };
    for v in finite(&q05).chain(finite(&q95)) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    let pad = (hi - lo).max(1e-6) * 0.06;
    let fr = Frame { r, from, total, lo: lo - pad, hi: hi + pad, split };
    // Grid and value labels.
    for k in 0..=3 {
        let v = fr.lo + (fr.hi - fr.lo) * k as f32 / 3.0;
        let y = fr.y(v);
        ui.canvas.line(r.x, y, r.right(), y, 1.0, c(MUTED).with_alpha(0.12));
        ui.label(Rect::new(r.x - 34.0, y - 7.0, 32.0, 14.0), &short(v), 9.0, Font::Mono, c(MUTED));
    }
    // The model's context (or the Live window) and the forecast region.
    if let Some(f) = d.forecast {
        let a = fr.x(f.context_start.max(from) as f32);
        ui.canvas.fill_rect(Rect::new(a, r.bottom() - 3.0, fr.x(split as f32 - 1.0) - a, 3.0), c(BLUE).with_alpha(0.5));
        ui.label(Rect::new(a + 4.0, r.bottom() + 1.0, 200.0, 14.0), &tr("context the model read"), 9.0, Font::Mono, c(BLUE).with_alpha(0.8));
    }
    if let Some((a, b)) = d.window {
        let (xa, xb) = (fr.x(a.max(from) as f32), fr.x(b as f32 - 1.0));
        ui.canvas.stroke_round_rect(Rect::new(xa, r.y, (xb - xa).max(2.0), r.h), 4.0, 1.5, c(BLUE).with_alpha(0.7));
    }
    let xs = fr.x(split as f32 - 1.0);
    ui.canvas.line(xs, r.y, xs, r.bottom(), 1.0, c(MUTED).with_alpha(0.35));
    // Attention shading over the context spans.
    if let (Some(f), Some(w)) = (d.forecast, d.weights) {
        let mx = w.iter().copied().fold(0f32, f32::max).max(1e-9);
        for (s, &wt) in f.spans.iter().zip(w) {
            if s.end <= from {
                continue;
            }
            let (a, b) = (fr.x(s.start.max(from) as f32 - 0.5), fr.x(s.end as f32 - 0.5));
            let k = (wt / mx).clamp(0.0, 1.0);
            ui.canvas.fill_rect(Rect::new(a, r.bottom() - 6.0 - k * r.h * 0.25, (b - a).max(1.0), 6.0 + k * r.h * 0.25), c(PINK).with_alpha(0.12 + 0.45 * k));
        }
    }
    ui.canvas.push_clip(Rect::new(r.x, r.y - 2.0, r.w + 4.0, r.h + 4.0));
    // History.
    let pts: Vec<(f32, f32)> = (from..split).filter(|&i| d.history[i].is_finite()).map(|i| (fr.x(i as f32), fr.y(d.history[i]))).collect();
    ui.canvas.polyline(&pts, 1.5, c(INK).with_alpha(0.85));
    // Truth after the history.
    if !d.truth.is_empty() {
        let mut prev = (fr.x(split as f32 - 1.0), fr.y(*d.history.last().unwrap_or(&0.0)));
        for (t, v) in d.truth.iter().enumerate() {
            let p = (fr.x((split + t) as f32), fr.y(*v));
            if t % 2 == 0 {
                ui.canvas.line(prev.0, prev.1, p.0, p.1, 1.2, c(INK).with_alpha(0.6));
            }
            prev = p;
        }
    }
    if let Some(f) = d.forecast {
        let last = d.history.last().copied().unwrap_or(0.0);
        let join = |q: &[f32]| -> Vec<f32> { std::iter::once(last).chain(q.iter().copied().take(shown)).collect() };
        let start = split - 1;
        if !f.point || !f.direct_quantiles.is_empty() {
            if !d.inner_only {
                band(ui, &fr, &join(&q05), &join(&q95), start, c(GOLD).with_alpha(0.16));
            }
            band(ui, &fr, &join(&q10), &join(&q90), start, c(GOLD).with_alpha(0.28));
        }
        // Sample paths.
        for s in f.samples.iter().take(d.paths) {
            let p: Vec<(f32, f32)> = std::iter::once((fr.x(start as f32), fr.y(last))).chain(s.iter().take(shown).enumerate().map(|(t, v)| (fr.x((split + t) as f32), fr.y(*v)))).collect();
            ui.canvas.polyline(&p, 1.0, c(TEAL).with_alpha(0.35));
        }
        let med = if f.point { f.point_forecast() } else { q50.clone() };
        let p: Vec<(f32, f32)> = join(&med).iter().enumerate().map(|(t, v)| (fr.x((start + t) as f32), fr.y(*v))).collect();
        ui.canvas.polyline(&p, 2.0, c(ORANGE));
    }
    ui.canvas.pop_clip();
    // Hover and the selected step.
    let hovered = if ui.hover(r) { fr.step_at(ui.input.mouse.0, horizon.min(shown.max(1))) } else { None };
    if let Some(t) = hovered.or(d.step) {
        let x = fr.x((split + t) as f32);
        ui.canvas.line(x, r.y, x, r.bottom(), 1.0, c(ORANGE).with_alpha(0.6));
        if let (Some(f), true, Some(w)) = (d.forecast, d.arcs, d.weights) {
            let y0 = f.median().get(t).map(|v| fr.y(*v)).unwrap_or(r.y);
            let mut order: Vec<usize> = (0..w.len().min(f.spans.len())).collect();
            order.sort_by(|a, b| w[*b].total_cmp(&w[*a]));
            let mx = order.first().map(|i| w[*i]).unwrap_or(1.0).max(1e-9);
            for &i in order.iter().take(6) {
                let s: &Span = &f.spans[i];
                if s.end <= from {
                    continue;
                }
                let xm = fr.x((s.start + s.end) as f32 / 2.0 - 0.5);
                arc(ui, (x, y0), (xm, r.bottom() - 4.0), c(PINK).with_alpha(0.25 + 0.6 * (w[i] / mx)));
            }
        }
    }
    (fr, hovered)
}

/// A curved arc from a forecast step back to a context span.
pub fn arc(ui: &mut Ui, a: (f32, f32), b: (f32, f32), col: Color) {
    let lift = ((a.0 - b.0).abs() * 0.35).min(90.0);
    let mid = ((a.0 + b.0) / 2.0, a.1.min(b.1) - lift);
    let mut prev = a;
    for k in 1..=24 {
        let t = k as f32 / 24.0;
        let u = 1.0 - t;
        let p = (u * u * a.0 + 2.0 * u * t * mid.0 + t * t * b.0, u * u * a.1 + 2.0 * u * t * mid.1 + t * t * b.1);
        ui.canvas.line(prev.0, prev.1, p.0, p.1, 1.3, col);
        prev = p;
    }
}

pub fn short(v: f32) -> String {
    let a = v.abs();
    if a >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if a >= 1e4 {
        format!("{:.0}k", v / 1e3)
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

/// The distribution of one forecast step: histogram of the samples (or the direct quantiles),
/// the quantiles, and the head's distribution parameters.
pub fn step_card(ui: &mut Ui, r: Rect, f: &Forecast, t: usize, when: &str) {
    ui.canvas.fill_round_rect(r, 8.0, c(PANEL));
    let r = r.inset(10.0);
    ui.label(Rect::new(r.x, r.y, r.w, 16.0), &trf("Step {} · {}", &[&(t + 1), &when]), 11.5, Font::Bold, c(INK));
    let q = |p: f32| f.quantiles(p).get(t).copied().unwrap_or(f32::NAN);
    let line = format!("5% {}   10% {}   median {}   90% {}   95% {}", short(q(0.05)), short(q(0.1)), short(q(0.5)), short(q(0.9)), short(q(0.95)));
    // A point forecast has one number; five equal ones would only look like a range.
    let one = f.direct_quantiles.is_empty() && f.step_values(t).len() <= 1;
    let used = ui.paragraph(Rect::new(r.x, r.y + 18.0, r.w, 30.0), &if one { trf("forecast {}", &[&short(q(0.5))]) } else { line }, 9.5, Font::Mono, c(MUTED));
    let r = r.pad(0.0, (used - 14.0).max(0.0), 0.0, 0.0);
    if let Some(d) = f.dists.get(t) {
        ui.label(Rect::new(r.x, r.y + 33.0, r.w, 14.0), &d.describe(), 9.5, Font::Mono, c(TEAL));
    }
    let hist = Rect::new(r.x, r.y + 52.0, r.w, (r.h - 56.0).max(10.0));
    let vals = f.step_values(t);
    if f.direct_quantiles.is_empty() && vals.len() > 1 {
        let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let bins = 24usize;
        let mut h = vec![0usize; bins];
        for v in &vals {
            let b = (((v - lo) / (hi - lo).max(1e-9)) * bins as f32) as usize;
            h[b.min(bins - 1)] += 1;
        }
        let mx = *h.iter().max().unwrap_or(&1) as f32;
        let bw = hist.w / bins as f32;
        for (i, k) in h.iter().enumerate() {
            let hh = *k as f32 / mx * hist.h;
            ui.canvas.fill_rect(Rect::new(hist.x + i as f32 * bw, hist.bottom() - hh, bw - 1.0, hh), c(GOLD).with_alpha(0.6));
        }
        ui.label(Rect::new(hist.x, hist.bottom() - 12.0, 80.0, 12.0), &short(lo), 9.0, Font::Mono, c(MUTED));
        ui.label_right(Rect::new(hist.right() - 80.0, hist.bottom() - 12.0, 80.0, 12.0), &short(hi), 9.0, Font::Mono, c(MUTED));
    } else if !f.direct_quantiles.is_empty() {
        // Direct quantiles as a step curve (the model's own CDF points).
        let n = f.direct_quantiles.len();
        let lo = q(0.0);
        let hi = q(1.0);
        for (i, (lv, v)) in f.direct_quantiles.iter().enumerate() {
            let x = hist.x + (v[t] - lo) / (hi - lo).max(1e-9) * hist.w;
            let hh = lv * hist.h;
            ui.canvas.fill_rect(Rect::new(x - 2.0, hist.bottom() - hh, 4.0, hh), c(GOLD).with_alpha(0.4 + 0.5 * i as f32 / n as f32));
        }
        ui.label(Rect::new(hist.x, hist.bottom() - 12.0, hist.w, 12.0), &tr("bars: the model's 9 quantiles (height = level)"), 9.0, Font::Mono, c(MUTED));
    } else {
        ui.paragraph(Rect::new(hist.x, hist.y, hist.w, 40.0), &tr("a point forecast: one value per step, no distribution"), 9.5, Font::Mono, c(MUTED));
    }
}

/// A heat strip of weights over the spans, under a mini series (Look inside).
pub fn weights_strip(ui: &mut Ui, r: Rect, history: &[f32], f: &Forecast, w: &[f32], colour: u32) {
    let n = f.spans.len().max(1);
    let a = f.context_start;
    let b = history.len();
    let lo = history[a..].iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min);
    let hi = history[a..].iter().copied().filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    let x = |i: f32| r.x + (i - a as f32) / ((b - a).max(2) - 1) as f32 * r.w;
    let mx = w.iter().copied().fold(0f32, f32::max).max(1e-9);
    for (s, wt) in f.spans.iter().zip(w) {
        let (x0, x1) = (x(s.start as f32 - 0.5).max(r.x), x(s.end as f32 - 0.5).min(r.right()));
        let hh = (r.h * (0.04 + 0.96 * wt / mx)).max(1.0);
        ui.canvas.fill_rect(Rect::new(x0, r.bottom() - hh, (x1 - x0).max(1.0), hh), c(colour).with_alpha(0.18 + 0.32 * wt / mx));
        if n <= 64 && ui.hover(Rect::new(x0, r.y, (x1 - x0).max(1.0), r.h)) {
            ui.tip_here(trf("steps {}–{} · weight {}", &[&s.start, &(s.end - 1), &format!("{:.3}", wt)]));
        }
    }
    let pts: Vec<(f32, f32)> = (a..b).filter(|&i| history[i].is_finite()).map(|i| (x(i as f32), r.bottom() - (history[i] - lo) / (hi - lo).max(1e-9) * r.h)).collect();
    ui.canvas.polyline(&pts, 1.2, c(INK).with_alpha(0.8));
}
