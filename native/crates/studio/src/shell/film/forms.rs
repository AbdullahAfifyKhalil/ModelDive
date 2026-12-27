//! The film's one actor: 2268 dots that never leave the screen. They are a speech bubble, a sealed
//! box, the layers of a model, a picture, a sound, a graph, a strand of DNA, a sorted list, a
//! staircase, and in the end the app's own logo. Every scene turns into the next one.
//!
//! Their colours are real: 2268 weights of the first attention layer of Qwen2.5 1.5B, green
//! above zero and amber below, stronger when further from zero.

use modeldive_ui::canvas::Color;
use modeldive_ui::motion::{hash01, lerp, looped, pulse, wave};
use std::f32::consts::{PI, TAU};

use super::stage::Pal;

pub const N: usize = 2268;
/// The model in the film: seven layers of 18 by 18 numbers.
pub const LAYERS: usize = 7;
pub const SIDE: usize = 18;
const PER_LAYER: usize = SIDE * SIDE;

static WEIGHTS: &[u8; N] = include_bytes!("../../../assets/film/weights.i8");

/// Weight `i`, from -1 to 1 of the range shown (0.05 in the model).
pub fn weight(i: usize) -> f32 {
    WEIGHTS[i % N] as i8 as f32 / 127.0
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Form {
    Bubble,
    Box,
    /// The layers, pulled apart as time goes by.
    Layers,
    /// The same, already open.
    Open,
    /// A quiet floor under the words.
    Sea,
    /// The layers as walls to walk through.
    World,
    Page,
    Picture,
    Sound,
    Graph,
    Helix,
    Sort,
    Stream,
    Slab,
    Twin,
    Loss,
    Small,
    /// The layers as blocks, one of which is taken out and put in again further up.
    Tower,
    Score,
    Dust,
    Zero,
    Stairs,
    Laptop,
    Logo,
}

/// One dot of a formation.
#[derive(Clone, Copy)]
pub struct Dot {
    pub p: [f32; 3],
    pub size: f32,
    pub color: Color,
    pub a: f32,
}

impl Dot {
    pub fn mix(self, o: Dot, k: f32) -> Dot {
        Dot { p: [0, 1, 2].map(|i| lerp(self.p[i], o.p[i], k)), size: lerp(self.size, o.size, k), color: self.color.mix(o.color, k), a: lerp(self.a, o.a, k) }
    }
}

/// The colour of a weight.
pub fn tint(pal: &Pal, w: f32) -> Color {
    let strong = (w.abs() * 1.6).min(1.0);
    pal.dust.mix(if w >= 0.0 { pal.teal } else { pal.amber }, 0.25 + 0.75 * strong)
}

pub const LAYER_GAP: f32 = 0.29;
/// How far apart the layers stand `s` seconds after the box opens.
/// The block that changes its place, and when it has arrived there.
pub const MOVED: usize = 2;
pub const ARRIVED: f32 = 4.6;
/// Where a block stands `s` seconds after the tower was built: across and up.
pub fn block(layer: usize, s: f32) -> [f32; 2] {
    let go = |from: f32, long: f32| {
        let k = ((s - from) / long).clamp(0.0, 1.0);
        k * k * (3.0 - 2.0 * k)
    };
    let up = go(2.7, 0.9);
    let (x, at) = match layer {
        MOVED => (1.3 * (go(1.5, 0.9) - go(ARRIVED - 0.9, 0.9)), lerp(2.0, 5.0, up)),
        3..=5 => (0.0, layer as f32 - up),
        _ => (0.0, layer as f32),
    };
    [x, (3.0 - at) * 0.2]
}
pub fn gap(s: f32) -> f32 {
    let k = super::stage::smooth(s, 0.5, 2.4);
    lerp(0.1, LAYER_GAP, k)
}

/// Odd-even sorting, worked out once: where each bar stands after each round.
fn sorted() -> &'static (Vec<[f32; SORT]>, [f32; SORT]) {
    static S: std::sync::OnceLock<(Vec<[f32; SORT]>, [f32; SORT])> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let height: [f32; SORT] = std::array::from_fn(|i| ((i * 8 + 5) % SORT + 1) as f32 / SORT as f32);
        let mut order: Vec<usize> = (0..SORT).collect();
        let place = |order: &[usize]| {
            let mut at = [0.0; SORT];
            for (x, &item) in order.iter().enumerate() {
                at[item] = x as f32;
            }
            at
        };
        let mut rounds = vec![place(&order)];
        for round in 0..SORT {
            for x in (round % 2..SORT - 1).step_by(2) {
                if height[order[x]] > height[order[x + 1]] {
                    order.swap(x, x + 1);
                }
            }
            rounds.push(place(&order));
        }
        (rounds, height)
    })
}
pub const SORT: usize = 21;

/// The nodes of the graph: four loose groups on a ball.
pub const NODES: usize = 28;
pub fn node(i: usize, amb: f32) -> [f32; 3] {
    let group = i % 4;
    let c = [[-0.72, -0.28, 0.2], [0.62, -0.42, -0.25], [0.78, 0.36, 0.3], [-0.42, 0.5, -0.3]][group];
    let spread = |j: u32| (hash01(i as u32, j) - 0.5) * 0.78;
    let float = |j: u32| 0.02 * wave(amb, 5.0 + j as f32, hash01(i as u32, j + 9));
    [c[0] + spread(1) + float(0), c[1] + spread(2) * 0.8 + float(1), c[2] + spread(3)]
}
/// Pairs of nodes that are joined: mostly inside a group, a few between.
pub fn edges() -> &'static [(usize, usize)] {
    static E: std::sync::OnceLock<Vec<(usize, usize)>> = std::sync::OnceLock::new();
    E.get_or_init(|| {
        let mut out = Vec::new();
        for i in 0..NODES {
            for j in i + 1..NODES {
                let h = hash01(i as u32, j as u32 + 50);
                if (i % 4 == j % 4 && h < 0.5) || h < 0.035 {
                    out.push((i, j));
                }
            }
        }
        out
    })
}

pub const STEPS: usize = 6;
/// The middle of the top of a stair.
pub fn stair(j: usize, flip: f32) -> [f32; 3] {
    [(-1.2 + j as f32 * 0.48) * flip, 0.62 - (j + 1) as f32 * 0.19, 0.0]
}

/// The training error in the film: falls fast, then slowly, never straight.
pub fn loss(x: f32) -> f32 {
    let bumps = 0.035 * (x * 31.0).sin() + 0.025 * (x * 53.0 + 1.0).sin() + 0.018 * (x * 97.0).sin();
    0.92 * (-3.4 * x).exp() + 0.08 + bumps * (1.0 - 0.7 * x)
}

pub const LOGO_SIZE: f32 = 1.18;
/// How far above the middle the logo stands.
pub const LOGO_UP: f32 = 0.24;

/// Where dot `i` is in formation `f`, `s` seconds after it began. `amb` is time that never stops;
/// `flip` is -1 in right-to-left languages, for what is read along a line.
pub fn dot(f: Form, i: usize, s: f32, amb: f32, flip: f32, pal: &Pal) -> Dot {
    let h = |j: u32| hash01(i as u32, j);
    let w = weight(i);
    let one = |p: [f32; 3], size: f32, color: Color, a: f32| Dot { p, size, color, a };
    let (layer, row, col) = (i / PER_LAYER, i % PER_LAYER / SIDE, i % SIDE);
    let grid = |n: usize| n as f32 / (SIDE - 1) as f32 * 2.0 - 1.0;
    match f {
        Form::Bubble => {
            if i < 1620 {
                // Around a rounded box with a small tail.
                let u = i as f32 / 1620.0;
                let (hw, hh, r) = (1.12, 0.52, 0.3);
                let (mut x, mut y) = around(u, hw, hh, r);
                // The tail pulls the lower edge down at one place.
                let d = (x - (-0.62 * flip)) / 0.17;
                if y > 0.0 && d.abs() < 1.0 {
                    y += 0.27 * (1.0 - d.abs());
                    x -= 0.1 * flip * (1.0 - d.abs());
                }
                let thick = 0.035;
                one([x + (h(1) - 0.5) * thick, y + (h(2) - 0.5) * thick, (h(3) - 0.5) * 0.12], 0.9, pal.blue.mix(pal.teal, u), 0.85)
            } else {
                // Three dots, as when someone is typing.
                let k = i % 3;
                let (a, r) = (h(1) * TAU, h(2).sqrt() * 0.095);
                let up = pulse(amb - k as f32 * 0.18, 1.15);
                one([(k as f32 - 1.0) * 0.36 * flip + a.cos() * r, a.sin() * r - 0.07 * up, 0.0], 1.0, pal.teal, 0.45 + 0.5 * up)
            }
        }
        Form::Box => {
            // Six faces of 18 by 21.
            let (face, u, v) = (i / 378, (i % 378 / 21) as f32 / 17.0 * 2.0 - 1.0, (i % 21) as f32 / 20.0 * 2.0 - 1.0);
            let r = 0.62;
            let p = match face {
                0 => [u, v, 1.0],
                1 => [u, v, -1.0],
                2 => [1.0, v, u],
                3 => [-1.0, v, u],
                4 => [u, 1.0, v],
                _ => [u, -1.0, v],
            };
            let edge = if u.abs() > 0.99 || v.abs() > 0.99 { 1.0 } else { 0.0 };
            let sweep = 1.0 - ((p[1] + 1.0) * 0.5 - looped(amb, 2.6) * 1.4 + 0.2).abs().min(0.2) / 0.2;
            one(p.map(|v| v * r), 0.75 + 0.4 * edge, pal.dust.mix(pal.teal, 0.35 * edge + 0.6 * sweep), 0.3 + 0.5 * edge + 0.35 * sweep)
        }
        Form::Layers | Form::Open => {
            let g = if f == Form::Layers { gap(s) } else { LAYER_GAP };
            let run = 1.0 - ((layer as f32 - looped(amb, 3.4) * 9.0 + 1.0).abs()).min(1.0);
            one([grid(col) * 0.86, (layer as f32 - 3.0) * g, grid(row) * 0.86], 0.85 + 0.6 * w.abs(), tint(pal, w), 0.6 + 0.3 * w.abs() + 0.3 * run)
        }
        Form::Tower => {
            let [x, y] = block(layer, s);
            let held = layer == MOVED;
            let c = if held { pal.amber.mix(tint(pal, w), 0.25) } else { tint(pal, w) };
            one([grid(col) * 0.62 + x * flip, y, grid(row) * 0.62], 0.85 + 0.5 * w.abs(), c, if held { 0.95 } else { 0.6 + 0.3 * w.abs() })
        }
        Form::Sea => {
            let (x, z) = ((i % 63) as f32 / 62.0 * 2.0 - 1.0, (i / 63) as f32 / 35.0 * 2.0 - 1.0);
            let y = 0.05 * wave(amb, 6.0, x * 0.9 + z * 0.4) + 0.035 * wave(amb, 4.3, z * 1.1 - x * 0.3);
            one([x * 2.7, 0.86 + y, z * 1.9 + 0.5], 0.7, pal.dust.mix(pal.blue, 0.4 + 4.0 * y), 0.4)
        }
        Form::World => {
            let run = 1.0 - ((layer as f32 - looped(amb, 2.8) * 8.5 + 0.7).abs() * 1.3).min(1.0);
            one([grid(col) * 1.35, grid(row) * 0.92, (layer as f32 - 3.0) * 1.05], 1.25 + 0.5 * w.abs() + 0.5 * run, tint(pal, w), 0.5 + 0.25 * w.abs() + 0.45 * run)
        }
        Form::Page => {
            // Nine lines of writing.
            let (l, u) = (i % 9, (i / 9) as f32 / 252.0);
            let len: f32 = [1.0, 0.92, 0.97, 0.55, 0.0, 1.0, 0.88, 0.95, 0.4][l];
            let word = (u * 9.0 + l as f32 * 0.37).fract();
            let seen = if word < 0.84 && len > 0.0 { 0.85 } else { 0.0 };
            one([(-1.0 + 2.0 * u * len.max(0.3)) * flip, (l as f32 - 4.0) * 0.15 + (h(1) - 0.5) * 0.05, 0.0], 1.3, pal.dust.mix(pal.blue, h(2) * 0.8), seen)
        }
        Form::Picture => {
            let (u, v) = ((i % 63) as f32 / 62.0, (i / 63) as f32 / 35.0);
            one([(u - 0.5) * 2.2, (v - 0.5) * 1.25, 0.05 * wave(amb, 5.0, u + v)], 2.3, landscape(u, v), 0.95)
        }
        Form::Sound => {
            let (x, k) = ((i % 63) as f32 / 62.0 * 2.0 - 1.0, (i / 63) as f32 / 35.0 * 2.0 - 1.0);
            let t = x * 3.0 - amb * 0.9;
            let loud = (0.5 + 0.5 * (t * 1.7).sin()) * (0.55 + 0.45 * (t * 4.9 + 1.0).sin().abs()) * (0.6 + 0.4 * (t * 11.0).sin()) * (1.0 - 0.6 * x * x) + 0.04;
            one([x * 1.35, k * loud * 0.66, 0.0], 0.95, pal.blue.mix(pal.teal, k.abs()), 0.85)
        }
        Form::Graph => {
            let n = node(i % NODES, amb);
            let (a, b, r) = (h(1) * TAU, (h(2) * 2.0 - 1.0).acos(), 0.045 + 0.035 * hash01((i % NODES) as u32, 77));
            let c = [pal.teal, pal.blue, pal.violet, pal.amber][i % 4];
            one([n[0] + a.cos() * b.sin() * r, n[1] + a.sin() * b.sin() * r, n[2] + b.cos() * r], 1.0, c, 0.8)
        }
        Form::Helix => {
            let turn = |x: f32| x * 4.4 + amb * 0.7;
            let r = 0.42;
            if i % 3 < 2 {
                let x = (i / 3) as f32 / 755.0 * 3.0 - 1.5;
                let a = turn(x) + if i.is_multiple_of(3) { 0.0 } else { PI };
                let j = 0.03;
                one([x, a.cos() * r + (h(1) - 0.5) * j, a.sin() * r + (h(2) - 0.5) * j], 1.15, if i.is_multiple_of(3) { pal.teal } else { pal.blue }, 0.9)
            } else {
                // The rungs: each is two halves that meet in the middle.
                let (rung, k) = ((i / 3) % 27, (i / 3 / 27) as f32 / 27.0 * 2.0 - 1.0);
                let x = rung as f32 / 26.0 * 2.8 - 1.4;
                let a = turn(x);
                let pair = [pal.amber, pal.violet][rung * 5 % 7 % 2];
                one([x, a.cos() * r * k * 0.94, a.sin() * r * k * 0.94], 0.75, if k < 0.0 { pair } else { pair.mix(pal.dust, 0.5) }, 0.65)
            }
        }
        Form::Sort => {
            let (rounds, height) = sorted();
            let (bar, k) = (i / 108, i % 108);
            let r = (s * 13.0 - 5.0).clamp(0.0, SORT as f32);
            let (r0, f) = (r as usize, r.fract());
            let at = lerp(rounds[r0][bar], rounds[(r0 + 1).min(SORT)][bar], f * f * (3.0 - 2.0 * f));
            let done = 1.0 - (at - (height[bar] * SORT as f32 - 1.0)).abs().min(1.0);
            let x = (at / (SORT - 1) as f32 * 2.0 - 1.0) * 1.2;
            let y = 0.62 - (k / 6) as f32 / 17.0 * height[bar] * 1.25;
            one([(x + ((k % 6) as f32 - 2.5) * 0.0155) * flip, y, 0.0], 0.95, pal.dust.mix(pal.teal, 0.25 + 0.75 * done), 0.85)
        }
        Form::Stream => {
            // Two streams run in from the leading side, one runs out on the other.
            let k = looped(amb * 0.16 + h(1), 1.0);
            let spread = |a: f32| (h(2) + h(3) - 1.0) * a;
            if i % 5 < 3 {
                let lane = if i.is_multiple_of(2) { -1.0 } else { 1.0 };
                let x = lerp(-2.7, -0.4, k);
                let y = lane * lerp(0.95, 0.1, k * k * (3.0 - 2.0 * k)) + spread(0.26 * (1.0 - 0.6 * k));
                one([x, y, spread(0.5)], 0.95, if lane < 0.0 { pal.teal } else { pal.blue }, 0.75 * (k * 8.0).min(1.0) * (1.0 - k).powf(1.3))
            } else {
                let y = lerp(0.35, 0.62, k) + spread(0.1 + 0.2 * k);
                one([lerp(0.3, 2.7, k), y, spread(0.4)], 1.0, pal.amber, 0.8 * k.powf(0.8) * ((1.0 - k) * 6.0).min(1.0))
            }
        }
        Form::Slab | Form::Small => {
            let (x, y) = ((i % 54) as f32 / 53.0 * 2.0 - 1.0, (i / 54) as f32 / 41.0 * 2.0 - 1.0);
            let k = if f == Form::Small { 0.5 } else { 1.0 };
            let v = if f == Form::Small { (w * 4.0).round() / 4.0 } else { w };
            one([x * 0.95 * k, y * 0.66 * k, 0.0], (0.95 + 0.5 * w.abs()) * if f == Form::Small { 0.78 } else { 1.0 }, tint(pal, v), 0.85)
        }
        Form::Twin => {
            let (side, j) = (i / 1134, i % 1134);
            let (x, y) = ((j % 27) as f32 / 26.0 * 2.0 - 1.0, (j / 27) as f32 / 41.0 * 2.0 - 1.0);
            // The same numbers twice, except in a few places.
            let differs = hash01(j as u32, 5) < 0.045;
            let v = weight(j);
            let lit = pulse(amb, 1.4);
            let c = if differs { pal.amber } else { pal.dust.mix(pal.teal, 0.2 + 0.4 * v.abs()) };
            one([(side as f32 * 2.0 - 1.0) * 0.72 + x * 0.55, y * 0.66, 0.0], if differs { 1.7 + 0.5 * lit } else { 0.95 }, c, if differs { 0.8 + 0.2 * lit } else { 0.5 })
        }
        Form::Loss => {
            let x = (i % 756) as f32 / 755.0;
            let on = i < 756;
            let seen = (super::stage::smooth(s, 0.25, 1.9) - x) * 30.0;
            let y = loss(x);
            let y = if on { y } else { y * h(3) };
            one([(x * 2.0 - 1.0) * 1.15 * flip, 0.62 - y * 1.15, 0.0], if on { 1.35 } else { 0.65 }, if on { pal.teal } else { pal.dust.mix(pal.teal, 0.4) }, (if on { 1.0 } else { 0.32 }) * seen.clamp(0.0, 1.0))
        }
        Form::Score => {
            // Four tests, each with a bar for before and one for after.
            let (bar, k) = (i % 8, i / 8);
            let height = [0.52, 0.6, 0.44, 0.71, 0.63, 0.66, 0.38, 0.57][bar] * super::stage::smooth(s, 0.15 + 0.07 * bar as f32, 0.9);
            let x = (bar / 2) as f32 * 0.62 - 0.93 + if bar % 2 == 0 { -0.12 } else { 0.12 };
            let (cx, cy) = ((k % 14) as f32 / 13.0 - 0.5, (k / 14) as f32 / 20.0);
            one([(x + cx * 0.19) * flip, 0.62 - cy * height * 1.55, 0.0], 0.95, if bar % 2 == 0 { pal.dust } else { pal.teal }, 0.85)
        }
        Form::Dust => {
            let (a, r) = (h(1) * TAU + amb * 0.03 * (0.4 + h(4)), 1.0 + 1.5 * h(2));
            one([a.cos() * r * 1.5, (h(3) - 0.5) * 2.3 + 0.03 * wave(amb, 7.0, h(5)), a.sin() * r], 0.5 + 0.8 * h(6), pal.dust.mix(tint(pal, w), 0.6), 0.4)
        }
        Form::Zero => {
            let a = i as f32 / N as f32 * TAU * 7.0 + amb * 0.22;
            let r = 1.0 + (h(1) - 0.5) * 0.3;
            one([a.cos() * 0.4 * r, a.sin() * 0.62 * r, (h(2) - 0.5) * 0.2], 0.95, pal.teal.mix(pal.blue, 0.5 + 0.5 * a.sin()), 0.8)
        }
        Form::Stairs => {
            let (j, k) = (i / 378, i % 378);
            let top = stair(j, flip);
            let (u, v) = ((k % 18) as f32 / 17.0 - 0.5, (k / 18) as f32 / 20.0);
            let rise = super::stage::smooth(s, 0.12 * j as f32, 0.9);
            let deep = 0.72 - top[1];
            let c = pal.blue.mix(pal.teal, j as f32 / 5.0);
            one([top[0] + u * 0.42, lerp(0.72, top[1] + v * deep, rise), 0.0], 0.95, c.mix(pal.dust, 0.65 * v), 0.95 - 0.6 * v)
        }
        Form::Laptop => {
            if i < 756 {
                let (x, y) = around(i as f32 / 756.0, 0.92, 0.57, 0.07);
                one([x + (h(1) - 0.5) * 0.02, y - 0.17 + (h(2) - 0.5) * 0.02, 0.0], 0.95, pal.ink2.mix(pal.blue, 0.3), 0.8)
            } else if i < 1512 {
                // The keyboard, lying in front of the screen.
                let k = i - 756;
                let (u, v) = ((k % 42) as f32 / 41.0 * 2.0 - 1.0, (k / 42) as f32 / 17.0);
                one([u * (0.95 + 0.2 * v), 0.44 + 0.16 * v, 0.0], 0.8, pal.dust, 0.35 + 0.35 * ((!(k % 42).is_multiple_of(3) && !(k / 42).is_multiple_of(3)) as u8 as f32))
            } else {
                // A small model turning on the screen.
                let k = i - 1512;
                let (l, u, v) = (k / 252, (k % 252 / 14) as f32 / 17.0 * 2.0 - 1.0, (k % 14) as f32 / 13.0 * 2.0 - 1.0);
                let a = amb * 0.35;
                let (x, z) = (u * a.cos() + v * a.sin(), v * a.cos() - u * a.sin());
                one([x * 0.34, -0.17 + (l as f32 - 1.0) * 0.2 + z * 0.12, 0.0], 0.95, tint(pal, w), 0.95)
            }
        }
        Form::Logo => {
            let at = |x: f32, y: f32| [x * 0.8047 * LOGO_SIZE, y * 0.8047 * LOGO_SIZE - LOGO_UP, 0.0];
            let l = i % 4;
            if l < 3 {
                let (cy, c) = [(0.205, Color::hex(0x8e7bff)), (0.085, Color::hex(0x5ba8ff)), (-0.035, Color::hex(0x45f0dc))][l];
                // Half the dots on the outline, half inside.
                let (a, b) = if h(4) < 0.5 {
                    let e = h(1) * 2.0 - 1.0;
                    let side = if h(3) < 0.5 { 1.0 } else { -1.0 };
                    if h(2) < 0.5 { (e, side) } else { (side, e) }
                } else {
                    (h(1) * 2.0 - 1.0, h(2) * 2.0 - 1.0)
                };
                one(at((a - b) * 0.5 * 0.3, cy + (a + b) * 0.5 * 0.122), 0.9, if pal.dark { c } else { c.mix(Color::BLACK, 0.25) }, 0.9)
            } else {
                let (y, side) = (h(1), h(2) * 2.0 - 1.0);
                one(at(side * 0.092 * (1.0 - y), -0.29 + 0.255 * y - 0.0 * side), 0.9, if pal.dark { Color::WHITE } else { pal.ink2 }, 0.9)
            }
        }
    }
}

/// A point on the edge of a rounded box, `u` of the way around it.
fn around(u: f32, hw: f32, hh: f32, r: f32) -> (f32, f32) {
    let (sx, sy, arc) = (2.0 * (hw - r), 2.0 * (hh - r), PI * 0.5 * r);
    let mut d = u.fract() * (2.0 * (sx + sy) + 4.0 * arc);
    for side in 0..4 {
        let (len, turn) = (if side % 2 == 0 { sx } else { sy }, side as f32 * PI * 0.5);
        // Each side runs along and then turns the corner; sides differ only by a quarter turn.
        let (half, out) = if side % 2 == 0 { (hw - r, hh) } else { (hh - r, hw) };
        let p = if d < len {
            (d - half, -out)
        } else if d < len + arc {
            let a = (d - len) / r;
            (half + a.sin() * r, -(out - r) - a.cos() * r)
        } else {
            d -= len + arc;
            continue;
        };
        return (p.0 * turn.cos() - p.1 * turn.sin(), p.0 * turn.sin() + p.1 * turn.cos());
    }
    (-(hw - r), -hh)
}

/// The picture: hills under an evening sun.
fn landscape(u: f32, v: f32) -> Color {
    let sky = Color::hex(0x2b3f86).mix(Color::hex(0xf49a6c), (v * 1.5).min(1.0).powf(1.3));
    let sun = ((u - 0.66).powi(2) * 3.1 + (v - 0.42).powi(2)).sqrt();
    let ridge = |base: f32, a: f32, f: f32, p: f32| base + a * (u * f + p).sin() + a * 0.4 * (u * f * 2.7 + p).sin();
    if v > ridge(0.8, 0.05, 7.0, 1.0) {
        Color::hex(0x1e5a52)
    } else if v > ridge(0.66, 0.07, 5.0, 4.0) {
        Color::hex(0x2f7f78)
    } else if v > ridge(0.55, 0.08, 6.3, 0.4) {
        Color::hex(0x5b5fa8)
    } else if sun < 0.13 {
        Color::hex(0xffe3a1)
    } else {
        sky.mix(Color::hex(0xffc98a), (1.0 - (sun - 0.13) / 0.25).clamp(0.0, 1.0) * 0.7)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_dot_of_every_form_has_a_place() {
        let pal = Pal::new(true);
        for f in [
            Form::Bubble, Form::Box, Form::Layers, Form::Open, Form::Sea, Form::World, Form::Page, Form::Picture, Form::Sound, Form::Graph, Form::Helix, Form::Sort, Form::Stream, Form::Slab, Form::Twin, Form::Loss, Form::Small, Form::Tower, Form::Score, Form::Dust, Form::Zero, Form::Stairs, Form::Laptop, Form::Logo,
        ] {
            for s in [0.0, 0.7, 2.0, 9.0] {
                for i in 0..N {
                    let d = dot(f, i, s, s + 3.0, 1.0, &pal);
                    assert!(d.p.iter().all(|v| v.is_finite() && v.abs() < 5.0) && d.size > 0.0 && (0.0..=1.6).contains(&d.a), "{f:?} {i} {s}: {:?} {}", d.p, d.a);
                }
            }
        }
    }

    #[test]
    fn the_bars_end_up_sorted() {
        let (rounds, height) = sorted();
        let last = rounds.last().unwrap();
        for i in 0..SORT {
            assert!((last[i] - (height[i] * SORT as f32 - 1.0)).abs() < 1e-3);
        }
    }

    #[test]
    fn around_walks_the_whole_edge() {
        let (mut x, mut y) = ((9.0f32, -9.0f32), (9.0f32, -9.0f32));
        let mut last = around(0.0, 1.0, 0.5, 0.2);
        for i in 0..=400 {
            let p = around(i as f32 / 400.0 * 0.9999, 1.0, 0.5, 0.2);
            assert!((p.0 - last.0).hypot(p.1 - last.1) < 0.03, "{i} {last:?} {p:?}");
            last = p;
            x = (x.0.min(p.0), x.1.max(p.0));
            y = (y.0.min(p.1), y.1.max(p.1));
        }
        assert!((x.1 - 1.0).abs() < 1e-3 && (x.0 + 1.0).abs() < 1e-3 && (y.1 - 0.5).abs() < 1e-3 && (y.0 + 0.5).abs() < 1e-3);
    }
}
