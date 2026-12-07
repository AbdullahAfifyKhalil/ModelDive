//! Motion: the small pieces animated explanations are made of.
//!
//! - easing curves (`ease`), `phase` for "how far into this beat are we", `pulse` and `wave`
//! - `Tween` (one value from A to B) and `Timeline` (keyframes)
//! - `Spring`, a damped spring that follows a target
//! - arrows (straight and curved) and `Path`, a polyline with even-speed sampling, and
//!   `particles`, dots flowing along a path
//!
//! Everything is a pure function of time, so any moment can be drawn again exactly (snapshots,
//! scrubbing) and nothing has to be stepped frame by frame except the spring.

use crate::canvas::{Canvas, Color};

/// Easing curves: map 0..1 to 0..1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ease {
    Linear,
    InQuad,
    OutQuad,
    InOutQuad,
    OutCubic,
    InOutCubic,
    OutBack,
    OutElastic,
    Smooth,
    /// Holds the start value until the end (a jump).
    Step,
}

pub fn ease(e: Ease, t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    match e {
        Ease::Linear => t,
        Ease::InQuad => t * t,
        Ease::OutQuad => 1.0 - (1.0 - t) * (1.0 - t),
        Ease::InOutQuad => {
            if t < 0.5 {
                2.0 * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(2) / 2.0
            }
        }
        Ease::OutCubic => 1.0 - (1.0 - t).powi(3),
        Ease::InOutCubic => {
            if t < 0.5 {
                4.0 * t * t * t
            } else {
                1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
            }
        }
        Ease::OutBack => {
            let (c1, c3) = (1.70158, 2.70158);
            1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
        }
        Ease::OutElastic => {
            if t == 0.0 || t == 1.0 {
                t
            } else {
                2f32.powf(-10.0 * t) * ((t * 10.0 - 0.75) * std::f32::consts::TAU / 3.0).sin() + 1.0
            }
        }
        Ease::Smooth => t * t * (3.0 - 2.0 * t),
        Ease::Step => {
            if t >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

pub fn lerp(a: f32, b: f32, k: f32) -> f32 {
    a + (b - a) * k
}

/// How far time `t` is into a beat that starts at `start` and lasts `dur`, eased: 0 before, 1 after.
pub fn phase(t: f32, start: f32, dur: f32, e: Ease) -> f32 {
    if dur <= 0.0 {
        return if t >= start { 1.0 } else { 0.0 };
    }
    ease(e, (t - start) / dur)
}

/// Reduced-motion variant of `phase`: jumps straight to the settled value when `reduced` is true.
pub fn phase_reduced(t: f32, start: f32, dur: f32, e: Ease, reduced: bool) -> f32 {
    if reduced {
        if t >= start { 1.0 } else { 0.0 }
    } else {
        phase(t, start, dur, e)
    }
}

/// Fade in over `[a, a + d]` and out over `[b - d, b]`.
pub fn window(t: f32, a: f32, b: f32, d: f32) -> f32 {
    phase(t, a, d, Ease::Smooth) * (1.0 - phase(t, b - d, d, Ease::Smooth))
}

/// Time folded into a loop of `period` seconds, as 0..1.
pub fn looped(t: f32, period: f32) -> f32 {
    (t / period.max(1e-6)).rem_euclid(1.0)
}

/// 0..1..0 once per period (a soft pulse).
pub fn pulse(t: f32, period: f32) -> f32 {
    0.5 - 0.5 * (looped(t, period) * std::f32::consts::TAU).cos()
}

/// A sine in -1..1 with a phase offset in turns.
pub fn wave(t: f32, period: f32, offset: f32) -> f32 {
    ((looped(t, period) + offset) * std::f32::consts::TAU).sin()
}

/// One value moving from `from` to `to` during `[start, start + dur]`.
#[derive(Debug, Clone, Copy)]
pub struct Tween {
    pub from: f32,
    pub to: f32,
    pub start: f32,
    pub dur: f32,
    pub ease: Ease,
}

impl Tween {
    pub fn new(from: f32, to: f32, start: f32, dur: f32, ease: Ease) -> Tween {
        Tween { from, to, start, dur, ease }
    }
    pub fn at(&self, t: f32) -> f32 {
        lerp(self.from, self.to, phase(t, self.start, self.dur, self.ease))
    }
    pub fn done(&self, t: f32) -> bool {
        t >= self.start + self.dur
    }
}

/// Keyframes: (time, value, easing into this key). Before the first key the first value holds,
/// after the last the last; between keys the later key's easing shapes the move.
#[derive(Debug, Clone, Default)]
pub struct Timeline {
    pub keys: Vec<(f32, f32, Ease)>,
}

impl Timeline {
    pub fn new() -> Timeline {
        Timeline::default()
    }
    pub fn key(mut self, time: f32, value: f32, e: Ease) -> Timeline {
        self.keys.push((time, value, e));
        self.keys.sort_by(|a, b| a.0.total_cmp(&b.0));
        self
    }
    pub fn at(&self, t: f32) -> f32 {
        let Some(first) = self.keys.first() else { return 0.0 };
        if t <= first.0 {
            return first.1;
        }
        for w in self.keys.windows(2) {
            let (a, b) = (w[0], w[1]);
            if t <= b.0 {
                return lerp(a.1, b.1, phase(t, a.0, b.0 - a.0, b.2));
            }
        }
        self.keys.last().map(|k| k.1).unwrap_or(0.0)
    }
    pub fn duration(&self) -> f32 {
        self.keys.last().map(|k| k.0).unwrap_or(0.0)
    }
}

/// A damped spring following `target` (for things that should feel physical: a pointer, a
/// highlight sliding to the chosen row).
#[derive(Debug, Clone, Copy)]
pub struct Spring {
    pub pos: f32,
    pub vel: f32,
    pub target: f32,
    pub stiffness: f32,
    pub damping: f32,
}

impl Default for Spring {
    fn default() -> Self {
        Spring { pos: 0.0, vel: 0.0, target: 0.0, stiffness: 170.0, damping: 26.0 }
    }
}

impl Spring {
    pub fn new(pos: f32) -> Spring {
        Spring { pos, target: pos, ..Default::default() }
    }
    /// Advance by `dt` seconds (in small steps, so long frames stay stable). True while moving.
    pub fn step(&mut self, dt: f32) -> bool {
        if !dt.is_finite() {
            return false;
        }
        let mut left = dt.clamp(0.0, 0.25);
        while left > 0.0 {
            let h = left.min(1.0 / 120.0);
            let a = -self.stiffness * (self.pos - self.target) - self.damping * self.vel;
            self.vel += a * h;
            self.pos += self.vel * h;
            left -= h;
        }
        let moving = (self.pos - self.target).abs() > 1e-3 || self.vel.abs() > 1e-3;
        if !moving {
            self.pos = self.target;
            self.vel = 0.0;
        }
        moving
    }

    /// Advance by `dt` seconds, snapping directly to `target` when `reduced_motion` is enabled.
    pub fn step_with(&mut self, dt: f32, reduced_motion: bool) -> bool {
        if reduced_motion {
            self.pos = self.target;
            self.vel = 0.0;
            return false;
        }
        self.step(dt)
    }
}

/// A straight arrow with a filled head.
pub fn arrow(c: &mut Canvas, from: (f32, f32), to: (f32, f32), width: f32, head: f32, color: Color) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-3 {
        return;
    }
    let (ux, uy) = (dx / len, dy / len);
    let base = (to.0 - ux * head, to.1 - uy * head);
    c.line(from.0, from.1, base.0, base.1, width, color);
    let (px, py) = (-uy * head * 0.55, ux * head * 0.55);
    c.fill_triangle([to, (base.0 + px, base.1 + py), (base.0 - px, base.1 - py)], color);
}

/// Points on a quadratic Bézier curve.
pub fn bezier(from: (f32, f32), control: (f32, f32), to: (f32, f32), n: usize) -> Vec<(f32, f32)> {
    (0..=n.max(1))
        .map(|i| {
            let k = i as f32 / n.max(1) as f32;
            let a = (1.0 - k) * (1.0 - k);
            let b = 2.0 * (1.0 - k) * k;
            let d = k * k;
            (a * from.0 + b * control.0 + d * to.0, a * from.1 + b * control.1 + d * to.1)
        })
        .collect()
}

/// A curved arrow bending by `bend` (a fraction of its length, sideways). `k` draws only the
/// first part of it (0..1), so arrows can grow.
pub fn curved_arrow(c: &mut Canvas, from: (f32, f32), to: (f32, f32), bend: f32, width: f32, head: f32, color: Color, k: f32) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let control = ((from.0 + to.0) / 2.0 - dy * bend, (from.1 + to.1) / 2.0 + dx * bend);
    let pts = bezier(from, control, to, 24);
    let path = Path::new(pts);
    let k = k.clamp(0.0, 1.0);
    if k <= 0.0 {
        return;
    }
    let part = path.part(0.0, k);
    if part.len() >= 2 {
        let n = part.len();
        c.polyline(&part[..n - 1], width, color);
        arrow(c, part[n - 2], part[n - 1], width, head, color);
    }
}

/// A polyline that can be sampled at even distances along its length.
#[derive(Debug, Clone, Default)]
pub struct Path {
    pub points: Vec<(f32, f32)>,
    lengths: Vec<f32>,
}

impl Path {
    pub fn new(points: Vec<(f32, f32)>) -> Path {
        let mut lengths = Vec::with_capacity(points.len());
        let mut sum = 0.0;
        for (i, p) in points.iter().enumerate() {
            if i > 0 {
                let q = points[i - 1];
                sum += ((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt();
            }
            lengths.push(sum);
        }
        Path { points, lengths }
    }
    pub fn length(&self) -> f32 {
        self.lengths.last().copied().unwrap_or(0.0)
    }
    /// The point a fraction `k` (0..1) of the way along.
    pub fn at(&self, k: f32) -> (f32, f32) {
        if self.points.len() < 2 {
            return self.points.first().copied().unwrap_or((0.0, 0.0));
        }
        let d = k.clamp(0.0, 1.0) * self.length();
        let i = self.lengths.partition_point(|&l| l < d).clamp(1, self.points.len() - 1);
        let (l0, l1) = (self.lengths[i - 1], self.lengths[i]);
        let f = if l1 > l0 { (d - l0) / (l1 - l0) } else { 0.0 };
        let (a, b) = (self.points[i - 1], self.points[i]);
        (lerp(a.0, b.0, f), lerp(a.1, b.1, f))
    }
    /// The piece between fractions `a` and `b`, as points.
    pub fn part(&self, a: f32, b: f32) -> Vec<(f32, f32)> {
        if self.points.len() < 2 {
            return self.points.clone();
        }
        let (a, b) = (a.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
        let (da, db) = (a * self.length(), b * self.length());
        let mut out = vec![self.at(a)];
        for (i, &l) in self.lengths.iter().enumerate() {
            if l > da && l < db {
                out.push(self.points[i]);
            }
        }
        out.push(self.at(b));
        out
    }
}

/// `n` dots flowing along `path` at `speed` laps per second, each fading in and out over its lap.
pub fn particles(c: &mut Canvas, path: &Path, t: f32, n: usize, speed: f32, size: f32, color: Color) {
    for i in 0..n {
        let k = (t * speed + i as f32 / n.max(1) as f32).rem_euclid(1.0);
        let (x, y) = path.at(k);
        let fade = (k * std::f32::consts::PI).sin();
        c.fill_circle(x, y, size, color.with_alpha(fade));
    }
}

/// A deterministic pseudo-random number in 0..1 for `(i, j)`: the same picture every frame.
pub fn hash01(i: u32, j: u32) -> f32 {
    let mut h = i.wrapping_mul(0x9E37_79B1) ^ j.wrapping_mul(0x85EB_CA77).rotate_left(13);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xFF_FFFF) as f32 / 0xFF_FFFF as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easing_ends_are_fixed() {
        for e in [Ease::Linear, Ease::InQuad, Ease::OutQuad, Ease::InOutQuad, Ease::OutCubic, Ease::InOutCubic, Ease::OutBack, Ease::OutElastic, Ease::Smooth] {
            assert!(ease(e, 0.0).abs() < 1e-4, "{e:?}");
            assert!((ease(e, 1.0) - 1.0).abs() < 1e-4, "{e:?}");
        }
    }

    #[test]
    fn timeline_interpolates() {
        let tl = Timeline::new().key(0.0, 0.0, Ease::Linear).key(2.0, 10.0, Ease::Linear);
        assert!((tl.at(1.0) - 5.0).abs() < 1e-4);
        assert_eq!(tl.at(5.0), 10.0);
    }

    #[test]
    fn spring_settles() {
        let mut s = Spring::new(0.0);
        s.target = 1.0;
        for _ in 0..200 {
            s.step(1.0 / 60.0);
        }
        assert!((s.pos - 1.0).abs() < 1e-3);
    }

    #[test]
    fn path_samples_evenly() {
        let p = Path::new(vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]);
        assert_eq!(p.length(), 20.0);
        let m = p.at(0.5);
        assert!((m.0 - 10.0).abs() < 1e-4 && m.1.abs() < 1e-4);
    }
}
