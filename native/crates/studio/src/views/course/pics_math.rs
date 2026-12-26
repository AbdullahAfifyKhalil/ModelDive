//! Pictures for "The maths behind it", one function per lesson of `maths.rs`.

use super::calc;
use super::pics_ai::digit;
use super::pics_use::{ruler, EDGES, NODES};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use modeldive_ui::canvas::Color;
use std::f32::consts::{PI, TAU};

/// Small raised digits for powers.
fn raised(n: i32) -> String {
    n.to_string().chars().map(|d| match d { '-' => '⁻', '0' => '⁰', '1' => '¹', '2' => '²', '3' => '³', '4' => '⁴', '5' => '⁵', '6' => '⁶', '7' => '⁷', '8' => '⁸', _ => '⁹' }).collect()
}

/// A plane with light grid lines around `o`, `u` sheet units to 1.
fn plane(s: &mut Stage, o: (f32, f32), u: f32, x: (f32, f32), y: (f32, f32)) {
    let (mut i, mut j) = (((x.0 - o.0) / u).ceil(), ((y.0 - o.1) / u).ceil());
    while o.0 + i * u <= x.1 {
        s.line((o.0 + i * u, y.0), (o.0 + i * u, y.1), 0.8, white(if i == 0.0 { 0.35 } else { 0.07 }));
        i += 1.0;
    }
    while o.1 + j * u <= y.1 {
        s.line((x.0, o.1 + j * u), (x.1, o.1 + j * u), 0.8, white(if j == 0.0 { 0.35 } else { 0.07 }));
        j += 1.0;
    }
}

pub fn numbers(s: &mut Stage) {
    if s.hands || s.n == 2 {
        let e = if s.hands { s.pick(0, 1, &tr("Power of ten"), &format!("10{}", raised(s.v[0].round() as i32)), 12) } else { 9.min((s.t * 1.8) as usize) };
        let v = 10u64.pow(e as u32);
        s.txt(320.0, 70.0, 300.0, &format!("10{}", raised(e as i32)), 54.0, c(GOLD));
        s.mono(320.0, 145.0, 600.0, &crate::util::thousands(v), 32.0, c(INK));
        for i in 0..=12 {
            s.fill(75.0 + i as f32 * 38.0, 192.0, 32.0, 14.0, 4.0, if i <= e { c(HUES[(i / 3) % 6]) } else { white(0.07) });
        }
        let what = [mark("one"), mark("fingers"), mark("a full cinema hall"), mark("letters on half a page"), mark("words in a small book"), mark("people in a city"), mark("pixels in a photo"), mark("weights of a small model"), mark("weights of a phone model"), mark("weights of a chat model"), mark("people on Earth, about"), mark("stars in our galaxy, about"), mark("tokens a chat model read")];
        s.txt(320.0, 250.0, 540.0, &tr(what[e]), 18.0, c(TEAL));
        s.result = trf("{} zeros", &[&e]);
        return;
    }
    let zoom = if s.n == 1 { s.on(0.5, 1.6) } else { 0.0 };
    // −5..5, or zoomed on −1..1.
    let half = lerp(5.0, 1.0, zoom);
    let at = |v: f32| 320.0 + v / half * 270.0;
    s.line((30.0, 150.0), (610.0, 150.0), 2.0, white(0.5));
    let tenth = zoom > 0.6;
    for i in -10..=10 {
        let v = i as f32 / if tenth { 10.0 } else { 2.0 };
        if v.abs() > half + 0.01 {
            continue;
        }
        let big = if tenth { i % 5 == 0 } else { i % 2 == 0 };
        s.line((at(v), 150.0 - if big { 10.0 } else { 5.0 }), (at(v), 150.0 + if big { 10.0 } else { 5.0 }), 1.6, white(0.5));
        if big {
            s.mono(at(v), 178.0, 60.0, &if tenth { n1(v) } else { n0(v) }, 16.0, c(if v < 0.0 { PINK } else if v > 0.0 { TEAL } else { INK }));
        }
    }
    if s.n == 0 {
        let v = 4.4 * (s.t * 0.9).sin();
        s.dot(at(v), 150.0, 9.0, c(GOLD));
        s.mono(at(v), 116.0, 80.0, &n1(v), 20.0, c(GOLD));
    } else {
        // Weight-like numbers: a bell around zero.
        for i in 0..60u32 {
            let g = (hash01(i, 1) + hash01(i, 2) + hash01(i, 3) + hash01(i, 4) - 2.0) * 0.55;
            let a = s.on(2.0 + 0.03 * i as f32, 0.4);
            s.dot(at(g), lerp(30.0, 132.0 - hash01(i, 7) * 60.0 * (1.0 - g.abs()), a), 4.0, dim(ORANGE, a * 0.8));
        }
    }
}

pub fn vectors(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        for (i, (v, w)) in [("3", TEAL), ("−1", ORANGE), ("0.5", BLUE), ("2", PINK)].iter().enumerate() {
            let a = s.on(0.3 + 0.5 * i as f32, 0.5);
            let y = 48.0 + i as f32 * 52.0;
            s.card(265.0, y, 110.0, 46.0, *w, a);
            s.mono(320.0, y + 23.0, 100.0, v, 24.0, dim(INK, a));
            s.mono(230.0, y + 23.0, 40.0, &(i + 1).to_string(), 14.0, dim(MUTED, a));
        }
        return;
    }
    let (o, u) = ((320.0, 200.0), 40.0);
    plane(s, o, u, (80.0, 560.0), (20.0, 280.0));
    let tip = if s.hands { s.drag(0, (80.0, 20.0), (560.0, 280.0), GOLD) } else { (440.0, 40.0) };
    let (x, y) = ((tip.0 - o.0) / u, (o.1 - tip.1) / u);
    s.line(o, (tip.0, o.1), 3.0, c(TEAL));
    s.line((tip.0, o.1), tip, 3.0, c(PINK));
    s.arrow(o, tip, s.on(0.3, 1.0), 4.0, c(GOLD));
    s.mono((o.0 + tip.0) / 2.0, o.1 + if y >= 0.0 { 16.0 } else { -16.0 }, 60.0, &n1(x), 16.0, c(TEAL));
    s.mono(tip.0 + if x >= 0.0 { 30.0 } else { -30.0 }, (o.1 + tip.1) / 2.0, 50.0, &n1(y), 16.0, c(PINK));
    let l = (x * x + y * y).sqrt();
    if s.n == 2 || s.hands {
        s.mono(150.0, 40.0, 130.0, &format!("L = {}", n2(l)), 19.0, dim(GOLD, s.on(1.2, 0.5)));
    }
    s.result = trf("[{}, {}], length {}", &[&n1(x), &n1(y), &n2(l)]);
}

pub fn dot_product(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let (a, b) = ([2.0f32, -1.0, 3.0], [1.0f32, 4.0, 2.0]);
        for i in 0..3 {
            let x = 170.0 + i as f32 * 150.0;
            let k = s.on(0.4 + 0.8 * i as f32, 0.5);
            s.cell(x - 34.0, 40.0, 70.0, 44.0, &n0(a[i]), TEAL, 1.6);
            s.cell(x - 34.0, 104.0, 70.0, 44.0, &n0(b[i]), ORANGE, 1.6);
            s.mono(x, 94.0, 20.0, "×", 15.0, dim(MUTED, k));
            s.mono(x, 180.0, 80.0, &n0(a[i] * b[i]), 24.0, dim(INK, k));
            if i > 0 {
                s.mono(x - 75.0, 180.0, 20.0, "+", 20.0, dim(MUTED, k));
            }
        }
        s.mono(320.0, 245.0, 200.0, &format!("= {}", n0(calc::dot(&a, &b))), 34.0, dim(GOLD, s.on(3.0, 0.6)));
        return;
    }
    let deg = if s.hands { s.slider(0, 1, &tr("Angle"), &format!("{}°", n0(s.v[0])), 0.0, 180.0) } else if s.n == 1 { 90.0 - 90.0 * (s.t * 0.7).cos() } else { 35.0 };
    let (o, r) = ((200.0, 235.0), 165.0);
    let dir = |d: f32| (o.0 + r * (d * PI / 180.0).cos(), o.1 - r * (d * PI / 180.0).sin());
    s.arrow(o, dir(0.0), 1.0, 4.0, c(TEAL));
    s.arrow(o, dir(deg), 1.0, 4.0, c(ORANGE));
    let v = (deg * PI / 180.0).cos();
    // The shadow of one arrow on the other.
    let foot = (o.0 + r * v, o.1);
    s.dashed(dir(deg), foot, white(0.35));
    s.line((o.0, o.1 + 9.0), (foot.0, o.1 + 9.0), 5.0, c(if v >= 0.0 { GOLD } else { PINK }));
    s.line((500.0, 30.0), (500.0, 270.0), 1.4, white(0.3));
    s.fill(478.0, 150.0 - v.max(0.0) * 110.0, 44.0, v.abs() * 110.0 + 1.0, 4.0, c(if v >= 0.0 { GOLD } else { PINK }));
    s.mono(575.0, 150.0, 90.0, &n2(v), 26.0, c(INK));
    s.result = trf("Dot product of two arrows of length 1: {}", &[&n2(v)]);
}

pub fn matrix(s: &mut Stage) {
    let a = [[2.0f32, 1.0, 0.0], [-1.0, 3.0, 2.0]];
    let b = [[1.0f32, 2.0], [0.0, 1.0], [4.0, -1.0]];
    if s.n == 2 && !s.hands {
        // Numbers in, matrix, numbers out.
        let x: Vec<f32> = (0..6).map(|i| hash01(i, 5)).collect();
        let w: Vec<f32> = (0..36).map(|i| hash01(i, 9)).collect();
        let y: Vec<f32> = (0..6).map(|r| (0..6).map(|q| w[r * 6 + q] * x[q]).sum::<f32>() / 3.0).collect();
        s.heat(220.0, 50.0, 32.0, 6, &w, BLUE);
        s.heat(450.0, 50.0, 32.0, 1, &x, TEAL);
        let row = ((s.t / 0.7) as usize).min(6);
        let out: Vec<f32> = y.iter().enumerate().map(|(i, v)| if i < row { *v } else { 0.0 }).collect();
        s.heat(100.0, 50.0, 32.0, 1, &out, ORANGE);
        if row < 6 {
            s.frame(218.0, 48.0 + row as f32 * 32.0, 194.0, 34.0, 4.0, c(GOLD));
        }
        s.txt(180.0, 146.0, 30.0, "=", 26.0, c(MUTED));
        s.txt(430.0, 146.0, 24.0, "×", 22.0, c(MUTED));
        for (w, x, col) in [(mark("out"), 116.0, ORANGE), (mark("layer"), 316.0, BLUE), (mark("in"), 466.0, TEAL)] {
            s.txt(x, 262.0, 130.0, &tr(w), 16.0, c(col));
        }
        return;
    }
    let (r, q) = if s.hands {
        let r = s.pick(0, 2, &tr("Row"), &n0(s.v[0] + 1.0), 1);
        (r, s.pick(1, 2, &tr("Column"), &n0(s.v[1] + 1.0), 1))
    } else {
        let i = (s.t / 1.8) as usize % 4;
        (i / 2, i % 2)
    };
    let work = s.n > 0 || s.hands;
    let cw = 50.0;
    for i in 0..2 {
        for j in 0..3 {
            s.cell(40.0 + j as f32 * cw, 95.0 + i as f32 * cw, cw, cw, &n0(a[i][j]), TEAL, if !work || i == r { 1.8 } else { 0.5 });
        }
    }
    if !work {
        s.txt(115.0, 225.0, 200.0, &trf("{} rows, {} columns", &[&2, &3]), 15.0, dim(MUTED, s.on(0.8, 0.5)));
    }
    for i in 0..3 {
        for j in 0..2 {
            s.cell(270.0 + j as f32 * cw, 70.0 + i as f32 * cw, cw, cw, &n0(b[i][j]), ORANGE, if !work || j == q { 1.8 } else { 0.5 });
        }
    }
    s.txt(228.0, 145.0, 30.0, "×", 24.0, c(MUTED));
    if !work {
        s.txt(500.0, 145.0, 240.0, &tr("tables of numbers"), 20.0, dim(GOLD, s.on(1.2, 0.6)));
        return;
    }
    s.txt(420.0, 145.0, 30.0, "=", 24.0, c(MUTED));
    let out = |i: usize, j: usize| (0..3).map(|k| a[i][k] * b[k][j]).sum::<f32>();
    for i in 0..2 {
        for j in 0..2 {
            let on = i == r && j == q;
            s.cell(470.0 + j as f32 * 62.0, 82.0 + i as f32 * 62.0, 62.0, 62.0, &if s.hands || on || i * 2 + j < r * 2 + q { n0(out(i, j)) } else { "·".into() }, if on { GOLD } else { BLUE }, if on { 2.2 } else { 0.8 });
        }
    }
    let line = (0..3).map(|k| format!("{}×{}", n0(a[r][k]), n0(b[k][q]))).collect::<Vec<_>>().join(" + ");
    s.mono(320.0, 262.0, 560.0, &format!("{line} = {}", n0(out(r, q))), 19.0, c(GOLD));
    s.result = trf("Row {}, column {}: {}", &[&(r + 1), &(q + 1), &n0(out(r, q))]);
}

pub fn similarity(s: &mut Stage) {
    let (o, u) = ((190.0, 240.0), 45.0);
    plane(s, o, u, (30.0, 600.0), (20.0, 285.0));
    let a = (330.0, 100.0);
    let b = if s.hands { s.drag(0, (30.0, 20.0), (600.0, 285.0), ORANGE) } else { (440.0, 150.0) };
    let v = |p: (f32, f32)| [(p.0 - o.0) / u, (o.1 - p.1) / u];
    let (va, vb) = (v(a), v(b));
    let dist = ((va[0] - vb[0]).powi(2) + (va[1] - vb[1]).powi(2)).sqrt();
    let cos = calc::cosine(&va, &vb);
    let show = (s.n == 0 || s.hands, s.n > 0 || s.hands);
    if show.1 {
        s.arrow(o, a, 1.0, 3.4, c(TEAL));
        s.arrow(o, b, 1.0, 3.4, c(ORANGE));
        let (p, q) = (va[1].atan2(va[0]), vb[1].atan2(vb[0]));
        let arc: Vec<(f32, f32)> = (0..=24).map(|i| lerp(p, q, i as f32 / 24.0)).map(|g| (o.0 + 58.0 * g.cos(), o.1 - 58.0 * g.sin())).collect();
        s.grow(&arc, s.on(0.6, 0.8), 2.4, c(GOLD));
    } else {
        s.dot(a.0, a.1, 9.0, c(TEAL));
        s.dot(b.0, b.1, 9.0, c(ORANGE));
    }
    if show.0 {
        let k = s.on(0.6, 1.0);
        s.line(a, (lerp(a.0, b.0, k), lerp(a.1, b.1, k)), 2.4, c(PINK));
        if !s.hands {
            s.mono(420.0, 105.0, 80.0, &n2(dist), 18.0, dim(PINK, s.on(1.6, 0.4)));
        }
    }
    if s.n > 0 && !s.hands {
        s.mono(530.0, 50.0, 130.0, &format!("cos = {}", n2(cos)), 18.0, dim(GOLD, s.on(1.4, 0.5)));
    }
    if s.n == 2 && !s.hands {
        // The closer the direction, the higher in the list.
        for (i, w) in [0.98, 0.91, 0.55].iter().enumerate() {
            let a = s.on(1.6 + 0.4 * i as f32, 0.5);
            s.card(480.0, 170.0 + i as f32 * 36.0, 110.0, 30.0, HUES[i], a);
            s.mono(535.0, 185.0 + i as f32 * 36.0, 90.0, &n2(*w), 14.0, dim(INK, a));
        }
    }
    s.result = trf("Distance {} · cosine {}", &[&n2(dist), &n2(cos)]);
}

pub fn projection(s: &mut Stage) {
    let deg = if s.hands { s.slider(0, 1, &tr("Direction of the wall"), &format!("{}°", n0(s.v[0])), 0.0, 180.0) } else { [30.0, 75.0 + 75.0 * (s.t * 0.6).cos(), lerp(110.0, 27.0, s.on(0.6, 2.4))][s.n.min(2)] };
    let g = deg * PI / 180.0;
    let (d, nrm) = ((g.cos(), -g.sin()), (g.sin(), g.cos()));
    // A long cloud lying at about 27 degrees.
    let pts: Vec<(f32, f32)> = (0..40u32).map(|i| {
        let (p, q) = ((hash01(i, 3) - 0.5) * 220.0, (hash01(i, 4) - 0.5) * 50.0);
        (p * 0.891 + q * 0.454, -p * 0.454 + q * 0.891)
    }).collect();
    let (o, off) = ((230.0, 135.0), 118.0);
    let wall = (o.0 + nrm.0 * off, o.1 + nrm.1 * off);
    s.line((wall.0 - d.0 * 135.0, wall.1 - d.1 * 135.0), (wall.0 + d.0 * 135.0, wall.1 + d.1 * 135.0), 3.0, white(0.45));
    let sh: Vec<f32> = pts.iter().map(|p| p.0 * d.0 + p.1 * d.1).collect();
    for (i, p) in pts.iter().enumerate() {
        let to = (wall.0 + d.0 * sh[i], wall.1 + d.1 * sh[i]);
        let from = (o.0 + p.0, o.1 + p.1);
        if i % 5 == 0 {
            s.dashed(from, to, white(0.16));
        }
        s.dot(from.0, from.1, 4.5, c(TEAL));
        s.dot(to.0, to.1, 4.0, dim(ORANGE, s.on(0.3, 0.8)));
    }
    let var = |v: &[f32]| calc::mean_sd(v).1.powi(2);
    let all = var(&pts.iter().map(|p| p.0).collect::<Vec<_>>()) + var(&pts.iter().map(|p| p.1).collect::<Vec<_>>());
    let kept = var(&sh) / all;
    s.fill(470.0, 80.0, 44.0, 150.0, 6.0, white(0.06));
    s.fill(470.0, 230.0 - 150.0 * kept, 44.0, 150.0 * kept, 6.0, c(ORANGE));
    s.mono(560.0, 155.0, 80.0, &pct(kept), 24.0, c(INK));
    s.txt(510.0, 256.0, 200.0, &tr("spread kept"), 15.0, c(MUTED));
    s.result = trf("The shadow keeps {} of the spread", &[&pct(kept)]);
}

/// The strongest `k` layers of a 16 × 16 picture (power iteration with deflation): the rebuilt
/// picture and the share of its energy kept.
pub fn layers_of(d: &[f32], k: usize) -> (Vec<f32>, f32) {
    let n = 16;
    let mut rest = d.to_vec();
    let mut out = vec![0.0f32; n * n];
    for l in 0..k {
        let mut v: Vec<f32> = (0..n).map(|i| 0.3 + hash01(i as u32, l as u32 + 11)).collect();
        for _ in 0..60 {
            let u: Vec<f32> = (0..n).map(|r| calc::dot(&rest[r * n..r * n + n], &v)).collect();
            v = (0..n).map(|q| (0..n).map(|r| rest[r * n + q] * u[r]).sum()).collect();
            let len = calc::dot(&v, &v).sqrt().max(1e-12);
            v.iter_mut().for_each(|x| *x /= len);
        }
        let u: Vec<f32> = (0..n).map(|r| calc::dot(&rest[r * n..r * n + n], &v)).collect();
        for i in 0..n * n {
            let p = u[i / n] * v[i % n];
            out[i] += p;
            rest[i] -= p;
        }
    }
    let kept = 1.0 - calc::dot(&rest, &rest) / calc::dot(d, d);
    (out, kept.clamp(0.0, 1.0))
}

pub fn svd(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        // The matrix [[1.6, 0.6], [0.6, 1.1]] at work on a circle of arrows.
        let (o, r) = ((320.0, 150.0), 62.0);
        let (a, b, d) = (1.6f32, 0.6f32, 1.1f32);
        let k = s.on(1.0, 1.6);
        let go = |g: f32| {
            let (x, y) = (g.cos(), g.sin());
            (lerp(x, a * x + b * y, k), lerp(y, b * x + d * y, k))
        };
        plane(s, o, r, (100.0, 540.0), (15.0, 285.0));
        let ring: Vec<(f32, f32)> = (0..=60).map(|i| go(i as f32 / 60.0 * TAU)).map(|p| (o.0 + p.0 * r, o.1 - p.1 * r)).collect();
        s.poly(&ring, 2.4, c(TEAL));
        for i in 0..12 {
            let p = go(i as f32 / 12.0 * TAU);
            s.line(o, (o.0 + p.0 * r, o.1 - p.1 * r), 1.4, dim(TEAL, 0.4));
        }
        if s.n == 1 {
            let main = 0.5 * (2.0 * b).atan2(a - d);
            for (g, col) in [(main, GOLD), (main + PI / 2.0, PINK)] {
                let p = go(g);
                s.arrow(o, (o.0 + p.0 * r, o.1 - p.1 * r), 1.0, 4.0, c(col));
                s.dashed((o.0 - g.cos() * 200.0 * 0.7, o.1 + g.sin() * 140.0), (o.0 + g.cos() * 200.0 * 0.7, o.1 - g.sin() * 140.0), dim(col, 0.4));
            }
        }
        return;
    }
    let d = digit(30);
    let k = if s.hands { 1 + s.pick(0, 1, &tr("Layers used"), &n0(s.v[0] + 1.0), 7) } else { 1 + ((s.t / 1.3) as usize).min(5) };
    let (out, kept) = layers_of(&d, k);
    s.heat(40.0, 45.0, 11.5, 16, &d, INK);
    s.txt(268.0, 137.0, 40.0, "≈", 34.0, c(MUTED));
    s.heat(316.0, 45.0, 11.5, 16, &out, ORANGE);
    for i in 0..8 {
        s.fill(530.0, 45.0 + i as f32 * 23.5, 70.0 * (1.0 - i as f32 * 0.09), 18.0, 4.0, if i < k { c(HUES[i % 6]) } else { white(0.07) });
    }
    s.txt(320.0, 262.0, 560.0, &trf("{} of 16 layers keep {}", &[&k, &pct(kept)]), 17.0, c(GOLD));
    s.result = trf("{} numbers instead of {}", &[&(k * 32), &256]);
}

pub fn functions(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let i = (s.t / 2.2) as usize % 4;
        let x = [1.0f32, 2.0, 3.0, -2.0][i];
        let u = (s.t / 2.2).fract();
        s.card(230.0, 95.0, 180.0, 110.0, PURPLE, 1.2);
        s.mono(320.0, 150.0, 160.0, "x² − 1", 26.0, c(INK));
        s.arrow((130.0, 150.0), (222.0, 150.0), 1.0, 2.4, white(0.4));
        s.arrow((418.0, 150.0), (510.0, 150.0), 1.0, 2.4, white(0.4));
        s.mono(85.0, 150.0, 80.0, &n0(x), 34.0, dim(TEAL, 1.0 - soft(u * 1.6 - 0.8).clamp(0.0, 1.0) * 0.8));
        s.mono(560.0, 150.0, 90.0, &n0(x * x - 1.0), 34.0, dim(ORANGE, soft(u * 3.0 - 1.0)));
        return;
    }
    if s.n == 2 && !s.hands {
        s.txt(120.0, 150.0, 190.0, &tr("“The cat …”"), 20.0, c(TEAL));
        s.net(250.0, 60.0, 180.0, 180.0, &[4, 6, 6, 4], s.turn(2.4) * 1.2);
        s.txt(535.0, 150.0, 160.0, &tr("sleeps"), 22.0, dim(ORANGE, s.beat(2.4)));
        return;
    }
    let (a, b) = if s.hands { (s.slider(0, 2, "a", &n1(s.v[0]), -2.0, 2.0), s.slider(1, 2, "b", &n1(s.v[1]), -3.0, 3.0)) } else { (1.0, -1.0) };
    let (o, u) = ((320.0, 150.0), 36.0);
    plane(s, o, u, (60.0, 580.0), (15.0, 285.0));
    let at = |x: f32| (o.0 + x * u * 1.6, o.1 - (a * x * x + b) * u);
    let mut run: Vec<(f32, f32)> = Vec::new();
    for i in 0..=120 {
        let p = at(-4.0 + i as f32 / 15.0);
        if (15.0..=285.0).contains(&p.1) {
            run.push(p);
        } else if run.len() > 1 {
            s.poly(&run, 3.0, dim(ORANGE, s.on(1.8, 1.2)));
            run.clear();
        } else {
            run.clear();
        }
    }
    s.poly(&run, 3.0, dim(ORANGE, s.on(1.8, 1.2)));
    for i in -3..=3 {
        let p = at(i as f32 * 0.75);
        if (15.0..=285.0).contains(&p.1) {
            s.dot(p.0, p.1, 5.0 * s.on(0.3 + 0.2 * (i + 3) as f32, 0.3), c(GOLD));
        }
    }
    s.result = trf("y = {} · x² + {}; at x = 1 it is {}", &[&n1(a), &n1(b), &n1(a + b)]);
}

pub fn mean(s: &mut Stage) {
    let at = |v: f32| 60.0 + v * 52.0;
    let row = |s: &mut Stage, v: &[f32], y: f32, col: u32| {
        s.line((60.0, y), (580.0, y), 1.6, white(0.35));
        for x in v {
            s.dot(at(*x), y - 11.0, 8.5, c(col));
        }
        let (m, sd) = calc::mean_sd(v);
        s.fill(at(m - sd), y + 7.0, 2.0 * sd * 52.0, 8.0, 4.0, dim(GOLD, 0.45));
        s.poly(&[(at(m), y + 2.0), (at(m) - 11.0, y + 24.0), (at(m) + 11.0, y + 24.0), (at(m), y + 2.0)], 2.4, c(GOLD));
        (m, sd)
    };
    if s.n == 2 && !s.hands {
        for (i, v) in [[4.0f32, 4.5, 5.0, 5.5, 6.0], [1.0, 3.0, 5.0, 7.0, 9.0]].iter().enumerate() {
            let y = 90.0 + i as f32 * 120.0;
            let (m, sd) = row(s, v, y, HUES[i]);
            s.txt(320.0, y + 42.0, 400.0, &trf("mean {}, spread {}", &[&n1(m), &n2(sd)]), 15.0, c(INK));
        }
        return;
    }
    let last = if s.hands { (s.drag(0, (60.0, 139.0), (580.0, 139.0), ORANGE).0 - 60.0) / 52.0 } else { 9.0 };
    let v = [2.0, 3.0, 4.0, last];
    let y = 150.0;
    let (m, sd) = row(s, &v, y, TEAL);
    if s.hands {
        s.dot(at(last), y - 11.0, 8.5, c(ORANGE));
    }
    s.txt(at(m).clamp(90.0, 550.0), y + 44.0, 160.0, &trf("mean {}", &[&n2(m)]), 17.0, dim(GOLD, s.on(1.0, 0.5)));
    if s.n == 1 && !s.hands {
        for (i, x) in v.iter().enumerate() {
            let a = s.on(0.6 + 0.5 * i as f32, 0.5);
            let yy = 100.0 - i as f32 * 20.0;
            s.arrow((at(m), yy), (at(*x), yy), a, 2.0, c(PINK));
        }
        s.txt(320.0, 240.0, 400.0, &trf("spread {}", &[&n2(sd)]), 17.0, dim(PINK, s.on(2.8, 0.5)));
    }
    s.result = trf("Mean {} · standard deviation {}", &[&n2(m), &n2(sd)]);
}

/// Chances of every total of `n` dice.
pub fn dice_totals(n: usize) -> Vec<f32> {
    let mut p = vec![1.0f32];
    for _ in 0..n {
        let mut q = vec![0.0; p.len() + 5];
        for (i, v) in p.iter().enumerate() {
            for d in 0..6 {
                q[i + d] += v / 6.0;
            }
        }
        p = q;
    }
    p
}

pub fn dice(s: &mut Stage) {
    let n = if s.hands { 1 + s.pick(0, 1, &tr("Dice"), &n0(s.v[0] + 1.0), 7) } else { [1, 1 + ((s.t / 1.5) as usize).min(3), 6][s.n.min(2)] };
    let p = dice_totals(n);
    let top = p.iter().copied().fold(0.0, f32::max);
    let k = s.on(0.2, 0.8);
    let b: Vec<f32> = p.iter().map(|v| v / top * if n == 1 { 0.45 } else { 0.92 } * k).collect();
    s.bars(50.0, 40.0, 540.0, 200.0, &b, |_| TEAL);
    if s.n == 2 || (s.hands && n > 2) {
        let (m, sd) = (3.5 * n as f32, (n as f32 * 35.0 / 12.0).sqrt());
        let w = p.len() as f32;
        let pts = s.plot(50.0, 40.0, 540.0, 200.0, |u| calc::bell(n as f32 + u * w - 0.5, m, sd) / top * 0.92);
        s.grow(&pts, s.on(1.4, 1.8), 2.8, c(GOLD));
    }
    s.mono(62.0, 262.0, 60.0, &n.to_string(), 15.0, c(MUTED));
    s.mono(578.0, 262.0, 60.0, &(6 * n).to_string(), 15.0, c(MUTED));
    s.txt(320.0, 262.0, 380.0, &trf("total of {} dice", &[&n]), 15.0, c(MUTED));
    s.result = trf("Most likely total: {}, chance {}", &[&n0((3.5 * n as f32).floor()), &pct(top)]);
}

/// The faces of `n` throws of a die, always the same ones.
fn throws(n: usize) -> impl Iterator<Item = usize> {
    (0..n).map(|i| (hash01(i as u32, 1234) * 6.0) as usize % 6)
}

pub fn probability(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        s.fill(60.0, 140.0, 520.0, 18.0, 9.0, white(0.08));
        let k = s.on(0.3, 2.4);
        s.fill(60.0, 140.0, (520.0 * k).max(2.0), 18.0, 9.0, dim(TEAL, 0.7));
        for (i, (v, w)) in [("0", mark("never")), ("0.5", mark("a coin")), ("1", mark("always"))].iter().enumerate() {
            let x = 60.0 + 260.0 * i as f32;
            let a = s.on(0.4 + 0.8 * i as f32, 0.5);
            s.mono(x, 110.0, 60.0, v, 24.0, dim(GOLD, a));
            s.txt(x, 192.0, 116.0, &tr(w), 18.0, dim(INK, a));
        }
        return;
    }
    let counts = |n: usize| throws(n).fold([0usize; 6], |mut a, f| { a[f] += 1; a });
    if s.n == 1 && !s.hands {
        for i in 0..6 {
            let a = s.on(0.25 * i as f32, 0.4);
            s.fill(50.0 + i as f32 * 90.0, 100.0, 88.0, 60.0, 5.0, dim(HUES[i], 0.8 * a));
            s.mono(94.0 + i as f32 * 90.0, 130.0, 80.0, "1/6", 20.0, dim(BG, a));
            s.mono(94.0 + i as f32 * 90.0, 76.0, 40.0, &(i + 1).to_string(), 17.0, dim(INK, a));
        }
        s.line((50.0, 180.0), (588.0, 180.0), 2.0, dim(GOLD, s.on(1.8, 0.5)));
        s.mono(320.0, 210.0, 200.0, "6 × 1/6 = 1", 24.0, dim(GOLD, s.on(1.8, 0.5)));
        return;
    }
    // 10, 20, 50, 100 … 5,000 throws.
    const TIMES: [usize; 9] = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
    let n = if s.hands { TIMES[s.pick(0, 1, &tr("Throws"), &TIMES[(s.v[0].round() as usize).min(8)].to_string(), 8)] } else { TIMES[((s.t / 0.8) as usize).min(8)] };
    let m = counts(n);
    let b: Vec<f32> = m.iter().map(|v| *v as f32 / n as f32 * 2.2).collect();
    s.bars(60.0, 30.0, 520.0, 205.0, &b, |i| if i == 5 { GOLD } else { TEAL });
    let y = 235.0 - 205.0 * 2.2 / 6.0;
    s.dashed((60.0, y), (580.0, y), c(PINK));
    for i in 0..6 {
        s.mono(103.0 + i as f32 * 86.7, 254.0, 40.0, &(i + 1).to_string(), 17.0, c(INK));
    }
    s.txt(320.0, 282.0, 400.0, &trf("{} throws", &[&n]), 14.0, c(MUTED));
    s.result = trf("Sixes: {} of {} = {} (1/6 is {})", &[&m[5], &n, &format!("{:.3}", m[5] as f32 / n as f32), &"0.167"]);
}

pub fn bayes(s: &mut Stage) {
    let prev = if s.hands { s.slider(0, 1, &tr("Ill people"), &format!("{}%", n0(s.v[0])), 1.0, 50.0).round() / 100.0 } else { 0.01 };
    let n = 1000usize;
    let ill = (prev * n as f32).round() as usize;
    let (hit, false_alarm) = ((ill as f32 * 0.9).round() as usize, ((n - ill) as f32 * 0.09).round() as usize);
    for i in 0..n {
        let (x, y) = (42.0 + (i % 40) as f32 * 8.8, 34.0 + (i / 40) as f32 * 9.6);
        let is_ill = i < ill;
        let alarm = if is_ill { i < hit } else { i - ill < false_alarm };
        s.dot(x, y, 2.9, if is_ill { c(PINK) } else { dim(TEAL, 0.55) });
        if alarm && (s.n > 0 || s.hands || s.t > 1.5) {
            s.ring(x, y, 4.0, 1.2, dim(GOLD, s.on(1.5, 0.6)));
        }
    }
    let p = 0.9 * prev / (0.9 * prev + 0.09 * (1.0 - prev));
    let a = if s.n == 0 && !s.hands { s.on(1.5, 0.5) } else { 1.0 };
    for (i, (w, v, col)) in [(mark("ill"), ill, PINK), (mark("healthy"), n - ill, TEAL), (mark("alarm"), hit + false_alarm, GOLD)].iter().enumerate() {
        s.dot(420.0, 45.0 + i as f32 * 34.0, 6.0, c(*col));
        s.left(436.0, 45.0 + i as f32 * 34.0, 120.0, &tr(w), 15.0, c(INK));
        s.mono(586.0, 45.0 + i as f32 * 34.0, 56.0, &v.to_string(), 16.0, dim(*col, a));
    }
    if s.n > 0 || s.hands {
        s.txt(510.0, 170.0, 220.0, &tr("chance to be ill after an alarm"), 14.0, c(MUTED));
        s.mono(510.0, 224.0, 200.0, &pct(p), 40.0, dim(GOLD, s.on(1.4, 0.6)));
        s.mono(510.0, 262.0, 200.0, &format!("{} / {}", hit, hit + false_alarm), 15.0, dim(MUTED, s.on(1.4, 0.6)));
    }
    s.result = trf("Alarm: {} chance to be ill", &[&pct(p)]);
}

const DRAW: [(&str, f32); 4] = [(mark("tea"), 0.5), (mark("coffee"), 0.3), (mark("juice"), 0.15), (mark("soup"), 0.05)];

pub fn sampling(s: &mut Stage) {
    let u = if s.hands { s.slider(0, 1, &tr("Random number"), &n2(s.v[0]), 0.0, 0.999) } else { hash01((s.t / 1.2) as u32, 55) };
    let (x, w) = (50.0, 540.0);
    let mut from = 0.0;
    let mut got = 0;
    for (i, (name, p)) in DRAW.iter().enumerate() {
        let a = s.on(0.3 * i as f32, 0.5);
        if u >= from && u < from + p {
            got = i;
        }
        s.fill(x + from * w, 110.0, w * p - 2.0, 52.0, 5.0, dim(HUES[i], 0.8 * a));
        let cx = x + (from + p / 2.0) * w;
        if *p > 0.1 {
            s.txt(cx, 128.0, w * p - 8.0, &tr(name), 16.0, dim(BG, a));
            s.mono(cx, 149.0, w * p - 8.0, &pct(*p), 13.0, dim(BG, a));
        } else {
            s.txt(cx, 184.0, 90.0, &format!("{} {}", tr(name), pct(*p)), 13.0, dim(HUES[i], a));
        }
        from += p;
    }
    s.mono(x, 184.0, 30.0, "0", 14.0, c(MUTED));
    if s.n > 0 || s.hands {
        let px = x + u * w;
        s.arrow((px, 62.0), (px, 104.0), 1.0, 3.0, c(INK));
        s.mono(px.clamp(75.0, 565.0), 46.0, 70.0, &n2(u), 18.0, c(INK));
        if s.n == 2 && !s.hands {
            // Many draws, counted.
            let n = (s.t * 14.0) as u32 + 1;
            for i in 0..n.min(110) {
                let r = hash01(i, 55);
                let mut acc = 0.0;
                let k = DRAW.iter().position(|d| { acc += d.1; r < acc }).unwrap_or(3);
                let nth = (0..i).filter(|j| { let r2 = hash01(*j, 55); let mut a2 = 0.0; DRAW.iter().position(|d| { a2 += d.1; r2 < a2 }).unwrap_or(3) == k }).count();
                s.dot(150.0 + nth as f32 * 7.4, 214.0 + k as f32 * 20.0, 2.9, c(HUES[k]));
            }
            for (k, d) in DRAW.iter().enumerate() {
                s.txt(95.0, 214.0 + k as f32 * 20.0, 86.0, &tr(d.0), 12.5, c(MUTED));
            }
        } else {
            s.txt(320.0, 240.0, 400.0, &format!("→ {}", tr(DRAW[got].0)), 26.0, c(HUES[got]));
        }
    }
    s.result = trf("{} lands on “{}”", &[&n2(u), &tr(DRAW[got].0)]);
}

pub fn softmax(s: &mut Stage) {
    let a = if s.hands { s.slider(0, 1, &tr("Score of A"), &n1(s.v[0]), -3.0, 5.0) } else { 2.0 };
    let z = [a, 1.0, -1.0];
    let e: Vec<f32> = z.iter().map(|v| v.exp()).collect();
    let sum: f32 = e.iter().sum();
    let stage = if s.hands { 2 } else { s.n };
    let heads = [mark("score"), "eˣ", mark("chance")];
    for col in 0..3 {
        let x = 160.0 + col as f32 * 190.0;
        let vis = if col < stage { 1.0 } else if col == stage { s.on(0.4, 0.6) } else { 0.0 };
        s.txt(x, 34.0, 150.0, &if col == 1 { heads[1].to_string() } else { tr(heads[col]) }, 17.0, dim([TEAL, ORANGE, GOLD][col], vis));
        for i in 0..3 {
            let y = 66.0 + i as f32 * 58.0;
            let v = [z[i], e[i], e[i] / sum][col];
            let k = [v / 5.0, v / sum, v][col] * vis;
            if col == 0 {
                s.line((x, y), (x, y + 40.0), 1.0, white(0.25 * vis));
                s.fill(x + (k * 75.0).min(0.0), y, (k * 75.0).abs() + 1.0, 40.0, 4.0, dim(if v < 0.0 { PINK } else { TEAL }, 0.55 * vis));
            } else {
                s.fill(x - 75.0, y, 150.0 * k + 1.0, 40.0, 4.0, dim([TEAL, ORANGE, GOLD][col], 0.5 * vis));
            }
            // The number stands beside its bar, or wholly inside a long one; never across its edge.
            let nx = match col {
                0 => x + if v < 0.0 { 40.0 } else { -40.0 },
                _ if k > 0.45 * vis => x - 40.0,
                _ => x - 75.0 + 150.0 * k + 36.0,
            };
            s.mono(nx, y + 20.0, 140.0, &if col == 2 { pct(v) } else { n2(v) }, 18.0, dim(INK, vis));
            if col > 0 {
                s.arrow((x - 108.0, y + 20.0), (x - 84.0, y + 20.0), vis, 1.6, white(0.4));
            }
        }
    }
    for i in 0..3 {
        s.txt(50.0, 86.0 + i as f32 * 58.0, 40.0, ["A", "B", "C"][i], 20.0, c(HUES[i]));
    }
    if stage > 0 {
        s.txt(350.0, 262.0, 180.0, &trf("total {}", &[&n2(sum)]), 16.0, dim(MUTED, s.on(1.0, 0.5)));
    }
    s.result = trf("A gets {}", &[&pct(e[0] / sum)]);
}

pub fn entropy(s: &mut Stage) {
    let p = if s.hands { s.slider(0, 1, &tr("Chance of heads"), &pct(s.v[0]), 0.01, 0.99) } else { [lerp(0.6, 0.98, s.on(0.6, 1.6)), lerp(0.98, 0.5, s.on(0.6, 1.6)), 0.5 + 0.48 * (s.t * 0.8).sin()][s.n.min(2)] };
    for (i, (w, v, col)) in [(mark("heads up"), p, GOLD), (mark("tails"), 1.0 - p, BLUE)].iter().enumerate() {
        let x = 90.0 + i as f32 * 110.0;
        let r = 14.0 + 36.0 * v.sqrt();
        s.dot(x, 120.0, r, dim(*col, 0.35));
        s.ring(x, 120.0, r, 2.4, c(*col));
        s.mono(x, 120.0, 90.0, &pct(*v), 18.0, c(INK));
        s.txt(x, 196.0, 106.0, &tr(w), 16.0, c(*col));
    }
    let (x, y, w, h) = (310.0, 40.0, 280.0, 200.0);
    s.axes(x, y, w, h);
    let f = |u: f32| calc::entropy(&[u, 1.0 - u]);
    let pts = s.plot(x, y, w, h, f);
    s.poly(&pts, 2.6, c(TEAL));
    let e = f(p);
    s.dashed((x + p * w, y + h), (x + p * w, y + h - e * h), white(0.4));
    s.dot(x + p * w, y + h - e * h, 8.0, c(PINK));
    s.mono(x - 18.0, y + 6.0, 26.0, "1", 14.0, c(MUTED));
    s.txt(x + w / 2.0, 262.0, 260.0, &tr("chance of heads"), 14.0, c(MUTED));
    s.result = trf("Average surprise: {} bits", &[&n2(e)]);
    if !s.hands {
        s.txt(145.0, 246.0, 240.0, &trf("{} bits", &[&n2(e)]), 22.0, c(PINK));
    }
}

/// 60 points whose two numbers go together about as `r` asks, and the r that comes out.
pub fn together(r: f32) -> (Vec<(f32, f32)>, f32) {
    let g = |i: u32, k: u32| (0..6).map(|j| hash01(i, k * 10 + j)).sum::<f32>() - 3.0;
    let p: Vec<(f32, f32)> = (0..60u32).map(|i| (g(i, 1), g(i, 2))).map(|(a, b)| (a, r * a + (1.0 - r * r).max(0.0).sqrt() * b)).collect();
    let (x, y): (Vec<f32>, Vec<f32>) = p.iter().copied().unzip();
    let ((mx, sx), (my, sy)) = (calc::mean_sd(&x), calc::mean_sd(&y));
    let cov = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum::<f32>() / 60.0;
    (p, cov / (sx * sy).max(1e-6))
}

pub fn correlation(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        let sun = (320.0, 75.0);
        s.dot(sun.0, sun.1, 34.0 + 3.0 * s.beat(2.0), dim(GOLD, 0.3));
        s.dot(sun.0, sun.1, 26.0, c(GOLD));
        for (i, (w, x)) in [(mark("ice cream"), 150.0), (mark("sunburn"), 490.0)].iter().enumerate() {
            let a = s.on(0.6 + 0.6 * i as f32, 0.6);
            s.arrow((sun.0 + if i == 0 { -34.0 } else { 34.0 }, 95.0), (*x, 180.0), a, 3.0, c(GOLD));
            s.card(x - 85.0, 186.0, 170.0, 54.0, HUES[i], a);
            s.txt(*x, 213.0, 156.0, &tr(w), 18.0, dim(INK, a));
        }
        let k = s.on(2.0, 0.6);
        s.dashed((240.0, 213.0), (400.0, 213.0), dim(MUTED, k));
        s.tick(320.0, 213.0, false, k);
        return;
    }
    let want = if s.hands { s.slider(0, 1, &tr("How closely"), &n1(s.v[0]), -1.0, 1.0) } else if s.n == 0 { 0.9 } else { (s.t * 0.7).cos() };
    let (p, r) = together(want);
    s.frame(180.0, 15.0, 280.0, 270.0, 10.0, white(0.15));
    for (i, q) in p.iter().enumerate() {
        let a = if s.n == 0 { s.on(0.02 * i as f32, 0.4) } else { 1.0 };
        s.dot(320.0 + (q.0 * 58.0).clamp(-132.0, 132.0), 150.0 - (q.1 * 58.0).clamp(-128.0, 128.0), 4.8, dim(TEAL, a));
    }
    s.mono(545.0, 150.0, 150.0, &format!("r = {}", n2(r)), 24.0, c(GOLD));
    s.result = trf("Measured from the 60 points: r = {}", &[&n2(r)]);
}

pub fn hypothesis(s: &mut Stage) {
    let k = if s.hands { s.slider(0, 1, &tr("Heads in 100"), &n0(s.v[0]), 35.0, 65.0).round() } else { 60.0 };
    if s.n == 0 && !s.hands {
        for i in 0..100 {
            let a = s.on(0.02 * i as f32, 0.3);
            let head = (i * 37) % 100 < 60;
            let (x, y) = (80.0 + (i % 20) as f32 * 25.0, 60.0 + (i / 20) as f32 * 34.0);
            s.dot(x, y, 10.0, dim(if head { GOLD } else { BLUE }, a * 0.85));
        }
        s.txt(320.0, 262.0, 400.0, &trf("{} heads, {} tails", &[&60, &40]), 19.0, dim(INK, s.on(2.2, 0.5)));
        return;
    }
    // Chances of 30..70 heads of a fair coin, exactly (binomial by logs).
    let ln = |n: u32| (1..=n).map(|i| (i as f64).ln()).sum::<f64>();
    let p: Vec<f64> = (30..=70u32).map(|h| (ln(100) - ln(h) - ln(100 - h) - 100.0 * 2f64.ln()).exp()).collect();
    let far = (k - 50.0).abs() as i32;
    let b: Vec<f32> = p.iter().map(|v| (*v / 0.0796 * 0.9) as f32 * if s.n == 1 { s.on(0.2, 1.2) } else { 1.0 }).collect();
    let mark_tail = s.n > 1 || s.hands;
    s.bars(40.0, 30.0, 560.0, 200.0, &b, |i| if (i as i32 - 20).abs() >= far && mark_tail { PINK } else { TEAL });
    let x = 40.0 + (k - 30.0 + 0.5) * 560.0 / 41.0;
    s.arrow((x, 120.0), (x, 190.0), s.on(1.4, 0.6), 3.0, c(GOLD));
    s.mono(x, 104.0, 60.0, &n0(k), 19.0, dim(GOLD, s.on(1.4, 0.6)));
    for h in [30, 40, 50, 60, 70] {
        s.mono(40.0 + (h as f32 - 29.5) * 560.0 / 41.0, 252.0, 50.0, &h.to_string(), 14.0, c(MUTED));
    }
    // Both tails, over every count from 0 to 100.
    let tail: f64 = (0..=100u32).filter(|h| (*h as i32 - 50).abs() >= far).map(|h| (ln(100) - ln(h) - ln(100 - h) - 100.0 * 2f64.ln()).exp()).sum();
    if s.n == 2 && !s.hands {
        s.txt(320.0, 280.0, 500.0, &trf("this far or further by luck: {}", &[&pct(tail as f32)]), 15.0, c(PINK));
    }
    s.result = trf("A fair coin does this or worse {} of the time", &[&format!("{:.1}%", tail * 100.0)]);
}

pub fn derivative(s: &mut Stage) {
    let f = |x: f32| 0.15 + 0.6 * x * x + 0.12 * (x * 9.0).sin();
    let df = |x: f32| 1.2 * x + 1.08 * (x * 9.0).cos();
    let (x0, y0, w, h) = (60.0, 20.0, 520.0, 245.0);
    s.axes(x0, y0, w, h);
    let pts = s.plot(x0, y0, w, h, f);
    s.poly(&pts, 3.0, c(TEAL));
    let x = if s.hands { s.slider(0, 1, &tr("Place"), &n2(s.v[0]), 0.05, 0.95) } else if s.n == 0 { 0.5 + 0.42 * (s.t * 0.8).sin() } else { 0.62 };
    let at = |x: f32, y: f32| (x0 + x * w, y0 + h - y * h);
    let step = if s.n == 0 || s.hands { 0.0 } else if s.n == 1 { 0.28 } else { lerp(0.28, 0.02, s.on(0.6, 3.0)) };
    let m = if step > 0.0 { (f(x + step) - f(x)) / step } else { df(x) };
    let p = at(x, f(x));
    let long = 0.17;
    s.line(at(x - long, f(x) - long * m), at(x + long, f(x) + long * m), 3.0, c(GOLD));
    s.dot(p.0, p.1, 7.0, c(ORANGE));
    if step > 0.0 {
        let q = at(x + step, f(x + step));
        s.line(p, (q.0, p.1), 2.0, c(BLUE));
        s.line((q.0, p.1), q, 2.0, c(PINK));
        s.dot(q.0, q.1, 5.0, c(PINK));
        if s.n == 1 {
            s.txt((p.0 + q.0) / 2.0, p.1 + 18.0, 130.0, &tr("across"), 14.0, dim(BLUE, s.on(0.6, 0.5)));
            s.left(q.0 + 8.0, (p.1 + q.1) / 2.0, 110.0, &tr("upwards"), 14.0, dim(PINK, s.on(1.2, 0.5)));
        }
    }
    s.mono(150.0, 40.0, 170.0, &trf("slope {}", &[&n2(m)]), 19.0, c(GOLD));
    s.result = trf("Slope here: {}", &[&n2(m)]);
}

/// Steps of gradient descent in the bowl x²/2 + 2y² (in sheet units of 1 = 100).
pub fn bowl(rate: f32, n: usize) -> Vec<(f32, f32)> {
    let mut p = (-2.2f32, 1.0f32);
    let mut v = vec![p];
    for _ in 0..n {
        p = (p.0 - rate * p.0, p.1 - rate * 4.0 * p.1);
        p = (p.0.clamp(-3.0, 3.0), p.1.clamp(-1.4, 1.4));
        v.push(p);
    }
    v
}

pub fn contour(s: &mut Stage) {
    let rate = if s.hands { s.slider(0, 1, &tr("Step size"), &n2(s.v[0]), 0.02, 0.55) } else { 0.12 };
    let o = (330.0, 150.0);
    let at = |p: (f32, f32)| (o.0 + p.0 * 100.0, o.1 - p.1 * 100.0);
    for i in 1..=6 {
        let l = (i as f32 / 6.0).powi(2) * 3.6;
        let pts: Vec<(f32, f32)> = (0..=60).map(|j| j as f32 / 60.0 * TAU).map(|g| at(((2.0 * l).sqrt() * g.cos(), (l / 2.0).sqrt() * g.sin()))).collect();
        s.poly(&pts, 1.6, dim(BLUE, 0.9 - 0.1 * i as f32));
    }
    s.dot(o.0, o.1, 5.0, c(TEAL));
    let path = bowl(rate, 25);
    let upto = if s.hands { 25 } else if s.n == 2 { ((s.t / 0.35) as usize).min(25) } else { 0 };
    for i in 0..upto {
        s.line(at(path[i]), at(path[i + 1]), 2.0, dim(GOLD, 0.8));
        s.dot(at(path[i]).0, at(path[i]).1, 3.2, c(GOLD));
    }
    let q = at(path[upto]);
    s.dot(q.0, q.1, 8.5, c(ORANGE));
    if s.n == 0 && !s.hands {
        s.txt(330.0, 172.0, 130.0, &tr("lowest"), 15.0, dim(TEAL, s.on(0.8, 0.5)));
    }
    if s.n == 1 && !s.hands {
        // Gradient (x, 4y), drawn short.
        let g = (path[0].0 * 0.16, path[0].1 * 4.0 * 0.16);
        s.arrow(q, (q.0 + g.0 * 100.0 * 0.8, q.1 - g.1 * 100.0 * 0.8), s.on(0.4, 0.8), 3.4, c(PINK));
        s.arrow(q, (q.0 - g.0 * 100.0, q.1 + g.1 * 100.0), s.on(1.6, 0.8), 3.4, c(TEAL));
        s.txt(175.0, 22.0, 150.0, &tr("uphill"), 14.0, dim(PINK, s.on(0.8, 0.5)));
        s.txt(232.0, 118.0, 120.0, &tr("our step"), 14.0, dim(TEAL, s.on(2.0, 0.5)));
    }
    let e = path[25];
    let l = e.0 * e.0 / 2.0 + 2.0 * e.1 * e.1;
    s.result = if l > 0.5 && rate > 0.4 { tr("Too big: it jumps from side to side") } else { trf("Height after 25 steps: {}", &[&format!("{l:.3}")]) };
}

fn gear(s: &mut Stage, x: f32, y: f32, r: f32, turn: f32, col: u32) {
    let teeth = (r / 5.0).round().max(6.0) as usize;
    for i in 0..teeth {
        let g = turn + i as f32 / teeth as f32 * TAU;
        s.line((x + (r - 3.0) * g.cos(), y + (r - 3.0) * g.sin()), (x + (r + 6.0) * g.cos(), y + (r + 6.0) * g.sin()), 5.5, dim(col, 0.75));
    }
    s.dot(x, y, r, c(col).mix(c(PANEL), 0.72));
    s.ring(x, y, r, 2.4, c(col));
    s.line((x, y), (x + (r - 6.0) * turn.cos(), y + (r - 6.0) * turn.sin()), 3.0, c(INK));
    s.dot(x, y, 4.0, c(INK));
}

pub fn gears(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        s.net(60.0, 50.0, 520.0, 170.0, &[3, 5, 5, 2], -1.0);
        let k = 1.0 - s.turn(3.0);
        s.line((60.0 + 520.0 * k, 36.0), (60.0 + 520.0 * k, 234.0), 3.0, dim(PINK, 0.8));
        for (i, w) in ["× a", "× b", "× c"].iter().enumerate() {
            s.mono(493.0 - i as f32 * 173.0, 256.0, 90.0, w, 18.0, dim(PINK, s.on(0.6 + 0.8 * i as f32, 0.4)));
        }
        return;
    }
    let (a, b) = if s.hands { (s.slider(0, 2, &tr("First ratio"), &n1(s.v[0]), 0.5, 4.0), s.slider(1, 2, &tr("Second ratio"), &n1(s.v[1]), 0.5, 4.0)) } else { (2.0, 3.0) };
    let g = if s.ui.state.reduced_motion { 0.4 } else { s.t * 0.5 };
    // Wheels on one axle change size: the big one of each pair drives the next small one.
    let at = [(130.0, 1.0, TEAL), (320.0, a, ORANGE), (510.0, a * b, GOLD)];
    for (i, (x, speed, col)) in at.iter().enumerate() {
        gear(s, *x, 125.0, 58.0, g * speed * if i == 1 { -1.0 } else { 1.0 }, *col);
        s.mono(*x, 212.0, 130.0, &format!("× {}", n1(*speed)), 20.0, c(*col));
        if i > 0 {
            s.arrow((x - 118.0, 125.0), (x - 74.0, 125.0), 1.0, 2.4, white(0.6));
            s.mono(x - 96.0, 100.0, 60.0, &n1([a, b][i - 1]), 18.0, c(INK));
        }
    }
    if s.n == 1 || s.hands {
        s.mono(320.0, 262.0, 420.0, &format!("{} × {} = {}", n1(a), n1(b), n1(a * b)), 24.0, dim(GOLD, s.on(0.8, 0.6)));
    }
    s.result = trf("The last wheel turns {} times as fast", &[&n1(a * b)]);
}

pub fn squares(s: &mut Stage) {
    let truth = 0.4;
    let g = if s.hands { s.slider(0, 1, &tr("Guess"), &n1(s.v[0] * 10.0), 0.0, 1.0) } else { [0.62, lerp(0.55, 0.7, s.on(1.0, 1.6)), 0.62][s.n.min(2)] };
    if s.n == 2 && !s.hands {
        let gaps = [0.8f32, 0.3, 0.55, 0.15, 0.9, 0.4];
        for (i, d) in gaps.iter().enumerate() {
            let side = d * 74.0;
            let a = s.on(0.2 * i as f32, 0.5);
            s.fill(50.0 + i as f32 * 92.0, 150.0 - side, side, side, 3.0, dim(PINK, 0.45 * a));
            s.frame(50.0 + i as f32 * 92.0, 150.0 - side, side, side, 3.0, dim(PINK, a));
            s.mono(82.0 + i as f32 * 92.0, 172.0, 80.0, &n2(d * d), 15.0, dim(INK, a));
        }
        let m = gaps.iter().map(|d| d * d).sum::<f32>() / 6.0;
        s.txt(320.0, 236.0, 400.0, &trf("mean {}", &[&n2(m)]), 26.0, dim(GOLD, s.on(2.0, 0.6)));
        return;
    }
    let at = |v: f32| 60.0 + v * 520.0;
    s.line((60.0, 220.0), (580.0, 220.0), 2.0, white(0.4));
    let side = (g - truth).abs() * 520.0;
    let side_y = side.min(200.0);
    let l = at(g.min(truth));
    if s.n > 0 || s.hands {
        s.fill(l, 220.0 - side_y, side, side_y, 2.0, dim(PINK, 0.35));
        s.frame(l, 220.0 - side_y, side.max(1.0), side_y.max(1.0), 2.0, c(PINK));
    } else {
        s.line((at(truth), 200.0), (at(g), 200.0), 3.0, dim(PINK, s.on(0.8, 0.6)));
    }
    s.dot(at(truth), 220.0, 9.0, c(TEAL));
    s.dot(at(g), 220.0, 9.0, c(ORANGE));
    let (tx, gx) = if g >= truth { (at(truth) - 45.0, at(g).max(at(truth) + 50.0) + 25.0) } else { (at(truth) + 45.0, at(g).min(at(truth) - 50.0) - 25.0) };
    s.txt(tx, 250.0, 86.0, &tr("truth"), 16.0, c(TEAL));
    s.txt(gx.clamp(60.0, 590.0), 250.0, 86.0, &tr("guess"), 16.0, c(ORANGE));
    let d = (g - truth) * 10.0;
    s.result = trf("Off by {}: loss {}", &[&n1(d.abs()), &n2(d * d)]);
    if !s.hands && s.n == 1 {
        s.mono(150.0, 60.0, 220.0, &format!("{}² = {}", n1(d), n2(d * d)), 26.0, c(PINK));
    }
}

/// The wavy points fitted by a degree-9 curve with a price `lam` on its weights.
pub fn ridge_fit(lam: f64) -> Vec<f64> {
    let n = 10;
    let mut m = vec![vec![0.0f64; n + 1]; n];
    for q in calc::wavy(0) {
        let b = calc::basis(q.0 as f64, n);
        for i in 0..n {
            for j in 0..n {
                m[i][j] += b[i] * b[j];
            }
            m[i][n] += b[i] * q.1 as f64;
        }
    }
    for (i, row) in m.iter_mut().enumerate() {
        // The flat part is free of charge.
        row[i] += if i == 0 { 1e-9 } else { lam + 1e-7 };
    }
    calc::solve(m)
}

pub fn ridge(s: &mut Stage) {
    let v = if s.hands { s.slider(0, 1, &tr("Price of big weights"), &n2(s.v[0]), 0.0, 1.0) } else { [0.0, 0.0, s.on(0.8, 3.0) * 0.6][s.n.min(2)] };
    let lam = if v < 0.005 { 0.0 } else { 10f64.powf(-5.0 + 5.5 * v as f64) };
    let w = ridge_fit(lam);
    let (x, y, cw, h) = (40.0, 20.0, 400.0, 245.0);
    s.axes(x, y, cw, h);
    let pts = s.plot(x, y, cw, h, |u| calc::poly_at(&w, u));
    s.poly(&pts, 3.0, c(ORANGE));
    for q in calc::wavy(0) {
        s.dot(x + q.0 * cw, y + h - q.1 * h, 5.5, c(TEAL));
    }
    for q in calc::wavy(1) {
        s.ring(x + q.0 * cw, y + h - q.1 * h, 5.0, 1.6, dim(PINK, if s.n == 2 || s.hands { 0.9 } else { 0.0 }));
    }
    // The weights themselves.
    for (i, q) in w.iter().skip(1).enumerate() {
        let l = (q.abs() as f32 / 0.5).min(1.0) * 62.0;
        let yy = 34.0 + i as f32 * 23.0;
        let a = if s.n == 0 && !s.hands { 0.0 } else { 1.0 };
        s.fill(545.0 - if *q < 0.0 { l } else { 0.0 }, yy, l.max(1.0), 15.0, 3.0, dim(if *q < 0.0 { PINK } else { BLUE }, 0.85 * a));
    }
    if s.n > 0 || s.hands {
        s.txt(545.0, 262.0, 160.0, &tr("weights"), 15.0, c(MUTED));
    }
    s.result = trf("Error on known points {}, on new points {}", &[&format!("{:.3}", calc::rms(&calc::wavy(0), &w)), &format!("{:.3}", calc::rms(&calc::wavy(1), &w))]);
}

pub fn activation(s: &mut Stage) {
    // GELU: x · Φ(x).
    let fs: [(&str, fn(f32) -> f32); 3] = [("sigmoid", calc::sigmoid), ("ReLU", |x| x.max(0.0)), ("GELU", |x| x * calc::below(x))];
    let which = if s.hands {
        let i = s.v[0].round().clamp(0.0, 2.0) as usize;
        s.pick(0, 2, &tr("Curve"), fs[i].0, 2)
    } else {
        [0, ((s.t / 2.6) as usize).min(1), 2][s.n.min(2)]
    };
    let v = if s.hands { s.slider(1, 2, &tr("Input"), &n1(s.v[1]), -3.0, 3.0) } else { 2.6 * (s.t * 0.9).sin() };
    let (o, ux, uy) = ((320.0, 220.0), 75.0, 62.0);
    s.line((70.0, o.1), (570.0, o.1), 1.4, white(0.35));
    s.line((o.0, 20.0), (o.0, 270.0), 1.4, white(0.35));
    for (i, (_, f)) in fs.iter().enumerate() {
        let on = i == which || (s.n == 2 && !s.hands && i == 1);
        if !on {
            continue;
        }
        let pts: Vec<(f32, f32)> = (0..=90).map(|j| -3.1 + j as f32 * 6.2 / 90.0).map(|x| (o.0 + x * ux, o.1 - f(x) * uy)).collect();
        s.poly(&pts, if i == which { 3.4 } else { 1.8 }, dim(HUES[i], if i == which { 1.0 } else { 0.45 }));
    }
    let y = fs[which].1(v);
    let p = (o.0 + v * ux, o.1 - y * uy);
    s.dashed((p.0, o.1), p, dim(GOLD, 0.7));
    s.dot(p.0, o.1, 5.0, c(INK));
    s.dot(p.0, p.1, 8.0, c(GOLD));
    s.txt(120.0, 50.0, 160.0, fs[which].0, 24.0, c(HUES[which]));
    s.mono(120.0, 90.0, 190.0, &format!("{} → {}", n1(v), n2(y)), 18.0, c(INK));
    s.result = format!("{}({}) = {}", fs[which].0, n1(v), n2(y));
}

pub fn normalise(s: &mut Stage) {
    let base = [0.1f32, 0.35, 0.45, 0.5, 0.62, 0.8, 0.95];
    let (sh, st) = if s.hands { (s.slider(0, 2, &tr("Shift"), &n1(s.v[0]), -1.0, 1.0), s.slider(1, 2, &tr("Stretch"), &n1(s.v[1]), 0.3, 2.0)) } else { (0.0, 1.0) };
    if s.n == 0 && !s.hands {
        for (i, (w, v, m)) in [(mark("rooms"), [2.0f32, 3.0, 4.0, 3.0], 5.0), (mark("price"), [180000.0, 240000.0, 390000.0, 265000.0], 400000.0)].iter().enumerate() {
            let x = 60.0 + i as f32 * 290.0;
            s.txt(x + 115.0, 40.0, 220.0, &tr(w), 18.0, c(HUES[i]));
            for (j, q) in v.iter().enumerate() {
                let a = s.on(0.3 + 0.2 * (i * 4 + j) as f32, 0.4);
                s.fill(x, 66.0 + j as f32 * 48.0, 230.0 * q / m, 36.0, 5.0, dim(HUES[i], 0.3 * a));
                s.mono(x + 48.0, 84.0 + j as f32 * 48.0, 90.0, &crate::util::thousands(*q as u64), 18.0, dim(INK, a));
            }
        }
        return;
    }
    let raw: Vec<f32> = base.iter().map(|v| (v - 0.5) * 3.0 * st + sh * 2.0).collect();
    let (m, sd) = calc::mean_sd(&raw);
    let at = |v: f32| 320.0 + v * 62.0;
    let k = if s.n == 1 && !s.hands { [s.on(0.8, 1.2), s.on(2.6, 1.2)] } else { [1.0, 1.0] };
    for (row, y) in [(0, 90.0), (1, 205.0)] {
        s.line((40.0, y), (600.0, y), 1.4, white(0.3));
        s.line((at(0.0), y - 26.0), (at(0.0), y + 8.0), 1.4, white(0.5));
        s.mono(at(0.0), y + 20.0, 30.0, "0", 13.0, c(MUTED));
        for (i, v) in raw.iter().enumerate() {
            let shifted = v - m * k[0];
            let out = lerp(shifted, (v - m) / sd, k[1]);
            let x = if row == 0 { *v } else { out };
            s.dot(at(x).clamp(30.0, 610.0), y - 10.0, 7.5, c(HUES[i % 6]));
        }
    }
    s.txt(110.0, 40.0, 180.0, &tr("before"), 16.0, c(MUTED));
    s.txt(110.0, 156.0, 180.0, &tr("after"), 16.0, c(GOLD));
    s.txt(420.0, 40.0, 330.0, &trf("mean {}, spread {}", &[&n2(m), &n2(sd)]), 15.0, c(INK));
    s.txt(420.0, 156.0, 330.0, &trf("mean {}, spread {}", &[&"0", &"1"]), 15.0, dim(GOLD, k[1]));
    s.result = trf("Before: mean {}, spread {}. After: 0 and 1.", &[&n2(m), &n2(sd)]);
}

pub fn convolve(s: &mut Stage) {
    let x = [1.0f32, 1.0, 1.0, 5.0, 5.0, 5.0, 2.0, 2.0];
    let k = [-1.0f32, 0.0, 1.0];
    let i = if s.hands { s.pick(0, 1, &tr("Place"), &n0(s.v[0] + 1.0), 5) } else if s.n == 0 { 0 } else { ((s.t / 1.2) as usize).min(5) };
    let out = |i: usize| (0..3).map(|j| x[i + j] * k[j]).sum::<f32>();
    let cw = 66.0;
    let at = |j: usize| 56.0 + j as f32 * cw;
    for (j, v) in x.iter().enumerate() {
        s.cell(at(j), 100.0, cw, 48.0, &n0(*v), TEAL, 0.8 + v / 3.0);
    }
    let kx = at(0) + (i as f32) * cw;
    for (j, v) in k.iter().enumerate() {
        s.cell(kx + j as f32 * cw, 40.0, cw, 42.0, &n0(*v), GOLD, 1.8);
    }
    s.frame(kx - 3.0, 36.0, cw * 3.0 + 4.0, 116.0, 8.0, c(GOLD));
    if s.n > 0 || s.hands {
        for j in 0..6 {
            if s.hands || j <= i {
                let v = out(j);
                s.cell(at(j) + cw, 190.0, cw, 48.0, &n0(v), if v > 0.0 { ORANGE } else if v < 0.0 { PINK } else { BLUE }, if j == i { 2.4 } else { 1.0 });
            }
        }
        s.arrow((kx + cw * 1.5, 156.0), (kx + cw * 1.5, 186.0), 1.0, 2.2, c(GOLD));
        s.mono(320.0, 268.0, 560.0, &format!("{} = {}", (0..3).map(|j| format!("{}×{}", n0(k[j]), n0(x[i + j]))).collect::<Vec<_>>().join(" + "), n0(out(i))), 17.0, c(INK));
    }
    s.result = trf("Here the sum is {}", &[&n0(out(i))]);
}

pub fn qkv(s: &mut Stage) {
    let deg = if s.hands { s.slider(0, 1, &tr("Direction of the question"), &format!("{}°", n0(s.v[0])), 0.0, 180.0) } else { 25.0 };
    let words = [mark("cat"), mark("slept"), mark("Monday")];
    let keys = [25.0f32, 95.0, 155.0];
    let g = |d: f32| (d * PI / 180.0).cos();
    // Arrows of length √8, so that the scores have some range.
    let score: Vec<f32> = keys.iter().map(|k| 8.0 * g(deg - k) / 2f32.sqrt()).collect();
    let p = calc::softmax(&score, 1.0);
    let (o, r) = ((160.0, 205.0), 128.0);
    let tip = |d: f32, r: f32| (o.0 + r * g(d), o.1 - r * (d * PI / 180.0).sin());
    for (i, k) in keys.iter().enumerate() {
        let a = s.on(0.5 + 0.4 * i as f32, 0.5);
        s.arrow(o, tip(*k, r), a, 3.0, c(HUES[i]));
        let q = tip(*k, r + 20.0);
        s.txt(q.0.clamp(48.0, 280.0), q.1.max(16.0), 92.0, &tr(words[i]), 15.0, dim(HUES[i], a));
    }
    s.arrow(o, tip(deg, r * 0.8), 1.0, 4.6, c(GOLD));
    s.txt(o.0, 236.0, 260.0, &tr("question of “it”"), 15.0, c(GOLD));
    if s.n == 0 && !s.hands {
        s.txt(470.0, 130.0, 260.0, &tr("labels of the other words"), 17.0, dim(INK, s.on(1.8, 0.5)));
        return;
    }
    for i in 0..3 {
        let y = 40.0 + i as f32 * 56.0;
        let a = s.on(0.4 + 0.4 * i as f32, 0.5);
        s.txt(350.0, y + 18.0, 90.0, &tr(words[i]), 15.0, dim(HUES[i], a));
        s.mono(430.0, y + 18.0, 60.0, &n1(score[i]), 17.0, dim(INK, a));
        s.arrow((466.0, y + 18.0), (486.0, y + 18.0), a, 1.6, white(0.4));
        s.fill(495.0, y, 110.0, 36.0, 5.0, white(0.06));
        s.fill(495.0, y, 110.0 * p[i] * a + 1.0, 36.0, 5.0, dim(HUES[i], 0.8));
        s.mono(550.0, y + 18.0, 90.0, &pct(p[i]), 16.0, dim(INK, a));
    }
    if s.n == 2 || s.hands {
        let mut x = 340.0;
        for (i, v) in p.iter().enumerate() {
            let w = 265.0 * v * s.on(1.4, 1.0);
            s.fill(x, 222.0, w.max(0.5), 36.0, 3.0, c(HUES[i]));
            x += w;
        }
        s.txt(472.0, 276.0, 260.0, &tr("the mix “it” takes in"), 14.0, c(MUTED));
    }
    let top = (0..3).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap_or(0);
    s.result = trf("Most weight: “{}”, {}", &[&tr(words[top]), &pct(p[top])]);
}

pub fn memory(s: &mut Stage) {
    let keep = if s.hands { s.slider(0, 1, &tr("Kept each step"), &pct(s.v[0]), 0.0, 0.98) } else { [0.8, 0.8, lerp(0.3, 0.92, s.on(1.5, 2.5))][s.n.min(2)] };
    let x = [1.0f32, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0];
    let shown = if s.hands || s.n == 2 { 8 } else { 1 + ((s.t / 0.8) as usize).min(7) };
    let mut h = 0.0;
    for i in 0..8 {
        let cx = 62.0 + i as f32 * 74.0;
        h = keep * h + x[i];
        let a = if i < shown { 1.0 } else { 0.15 };
        s.dot(cx, 250.0, 8.0 + 9.0 * x[i], dim(TEAL, if x[i] > 0.0 { a } else { 0.25 * a }));
        if x[i] > 0.0 {
            s.arrow((cx, 230.0), (cx, 206.0), a, 2.0, c(TEAL));
        }
        s.fill(cx - 22.0, 70.0, 44.0, 130.0, 6.0, white(0.05));
        let v = (h / 1.4).min(1.0) * 130.0;
        if i < shown {
            s.fill(cx - 22.0, 200.0 - v, 44.0, v.max(1.0), 6.0, dim(ORANGE, 0.85));
            s.mono(cx, 52.0, 66.0, &n2(h), 15.0, c(INK));
            if i > 0 {
                s.arrow((cx - 50.0, 135.0), (cx - 26.0, 135.0), 1.0, 2.0, white(0.6));
            }
        }
    }
    s.txt(105.0, 26.0, 190.0, &tr("memory"), 15.0, c(ORANGE));
    s.txt(105.0, 281.0, 190.0, &tr("what comes in"), 14.0, c(TEAL));
    s.result = trf("After 7 steps {} of the first signal is left", &[&pct(keep.powi(7))]);
}

pub fn fourier(s: &mut Stage) {
    let n = if s.hands { 1 + s.pick(0, 1, &tr("Waves"), &n0(s.v[0] + 1.0), 19) } else { [2, 1 + ((s.t / 0.7) as usize).min(9), 5][s.n.min(2)] };
    // Square wave: 4/π · Σ sin((2k+1)x)/(2k+1).
    let part = |k: usize, u: f32| (((2 * k + 1) as f32) * u * TAU * 2.0).sin() / (2 * k + 1) as f32;
    let sum = |u: f32| (0..n).map(|k| part(k, u)).sum::<f32>() * 4.0 / PI;
    let line = |s: &mut Stage, y: f32, amp: f32, w: f32, col: Color, f: &dyn Fn(f32) -> f32| {
        let pts: Vec<(f32, f32)> = (0..=240).map(|i| i as f32 / 240.0).map(|u| (40.0 + u * 560.0, y - f(u) * amp)).collect();
        s.poly(&pts, w, col);
    };
    if s.n == 0 && !s.hands {
        let k = s.on(1.6, 1.4);
        line(s, lerp(70.0, 150.0, k), 38.0, 2.4, dim(TEAL, 1.0 - k * 0.7), &|u| part(0, u));
        line(s, lerp(220.0, 150.0, k), 38.0, 2.4, dim(ORANGE, 1.0 - k * 0.7), &|u| part(1, u));
        line(s, 150.0, 60.0, 3.4, dim(GOLD, s.on(2.6, 0.8)), &|u| part(0, u) + part(1, u));
        return;
    }
    if s.n == 2 && !s.hands {
        line(s, 80.0, 40.0, 3.0, c(GOLD), &sum);
        s.arrow((320.0, 138.0), (320.0, 168.0), s.on(0.8, 0.5), 2.4, white(0.6));
        for k in 0..5 {
            let h = 85.0 / (2 * k + 1) as f32 * s.on(1.2 + 0.4 * k as f32, 0.5);
            let x = 100.0 + k as f32 * 100.0;
            s.fill(x, 262.0 - h, 46.0, h.max(1.0), 4.0, c(HUES[k]));
            s.mono(x + 23.0, 278.0, 60.0, &format!("× {}", 2 * k + 1), 14.0, c(MUTED));
        }
        return;
    }
    for k in 0..n.min(6) {
        line(s, 150.0, 70.0 * 4.0 / PI, 1.2, dim(HUES[k], 0.5), &|u| part(k, u));
    }
    let square = |u: f32| if (u * 2.0).fract() < 0.5 { 1.0 } else { -1.0 };
    line(s, 150.0, 70.0, 1.4, white(0.35), &square);
    line(s, 150.0, 70.0, 3.4, c(GOLD), &sum);
    let gap = (0..500).map(|i| (i as f32 + 0.5) / 500.0).map(|u| (sum(u) - square(u)).abs()).sum::<f32>() / 500.0;
    s.result = trf("{} waves, average gap to the square {}", &[&n, &n2(gap)]);
}

pub fn round(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let at = |v: f32| 60.0 + v * 520.0;
        s.line((60.0, 170.0), (580.0, 170.0), 2.0, white(0.5));
        for i in 0..=4 {
            s.line((at(i as f32 / 4.0), 155.0), (at(i as f32 / 4.0), 185.0), 3.0, c(TEAL));
            s.mono(at(i as f32 / 4.0), 208.0, 70.0, &n2(i as f32 / 4.0), 17.0, c(TEAL));
        }
        let k = s.on(1.4, 0.9);
        let v = lerp(0.68, 0.75, k);
        s.dot(at(0.68), 170.0, 7.0, white(0.25));
        s.dot(at(v), 170.0, 10.0, c(ORANGE));
        s.mono(at(v), 125.0, 100.0, &n2(v), 26.0, c(ORANGE));
        return;
    }
    let bits = if s.hands { 1 + s.pick(0, 1, &tr("Bits"), &n0(s.v[0] + 1.0), 7) } else if s.n == 1 { 2 + ((s.t / 1.8) as usize).min(3) } else { 3 };
    let e = ruler(s, bits, if s.n == 1 { 1.0 } else { s.on(1.0, 1.4) });
    if !s.hands {
        s.txt(350.0, 288.0, 500.0, &trf("{} bits: {} marks", &[&bits, &(1usize << bits)]), 15.0, c(GOLD));
    }
    s.result = trf("{} marks, average move {}", &[&(1usize << bits), &format!("{e:.4}")]);
}

/// Shortest path between two dots of the example graph (breadth first).
pub fn way(a: usize, b: usize) -> Vec<usize> {
    let mut from = [usize::MAX; 9];
    from[a] = a;
    let mut queue = vec![a];
    let mut i = 0;
    while i < queue.len() {
        let q = queue[i];
        i += 1;
        for (x, y) in EDGES.iter().chain(&[(6, 8)]) {
            for (p, r) in [(*x, *y), (*y, *x)] {
                if p == q && from[r] == usize::MAX {
                    from[r] = q;
                    queue.push(r);
                }
            }
        }
    }
    let mut out = vec![b];
    while *out.last().unwrap_or(&a) != a {
        out.push(from[out[out.len() - 1]]);
    }
    out.reverse();
    out
}

pub fn path(s: &mut Stage) {
    let small = s.n == 1 && !s.hands;
    let at = |i: usize| if small { (30.0 + NODES[i].0 * 0.5, 75.0 + NODES[i].1 * 0.55) } else { NODES[i] };
    let (a, b) = if s.hands { (s.pick(0, 2, &tr("From"), &n0(s.v[0] + 1.0), 8), s.pick(1, 2, &tr("To"), &n0(s.v[1] + 1.0), 8)) } else { (0, 8) };
    let mut links: Vec<(usize, usize)> = EDGES.to_vec();
    links.push((6, 8));
    for (i, (p, q)) in links.iter().enumerate() {
        let k = s.on(0.8 + 0.12 * i as f32, 0.4);
        let (x, y) = (at(*p), at(*q));
        s.line(x, (lerp(x.0, y.0, k), lerp(x.1, y.1, k)), 2.0, white(0.35));
    }
    if s.n == 2 || s.hands {
        let w = way(a, b);
        let pts: Vec<(f32, f32)> = w.iter().map(|i| at(*i)).collect();
        s.grow(&pts, s.on(0.8, 2.4), 5.0, c(GOLD));
        s.result = trf("{} links apart", &[&(w.len() - 1)]);
    }
    for i in 0..9 {
        let p = at(i);
        let r = if small { 13.0 } else { 20.0 };
        let on = (s.n == 2 || s.hands) && (i == a || i == b);
        s.dot(p.0, p.1, r, c(if on { ORANGE } else { TEAL }).mix(c(PANEL), 0.6));
        s.ring(p.0, p.1, r, 2.2, c(if on { ORANGE } else { TEAL }));
        s.mono(p.0, p.1, r * 1.8, &(i + 1).to_string(), if small { 13.0 } else { 16.0 }, c(INK));
    }
    if small {
        let (x0, y0, cw) = (375.0, 45.0, 24.0);
        for i in 0..9 {
            s.mono(x0 + (i as f32 + 0.5) * cw, y0 - 13.0, 22.0, &(i + 1).to_string(), 12.0, c(MUTED));
            s.mono(x0 - 13.0, y0 + (i as f32 + 0.5) * cw, 22.0, &(i + 1).to_string(), 12.0, c(MUTED));
            for j in 0..9 {
                let on = links.contains(&(i, j)) || links.contains(&(j, i));
                s.fill(x0 + j as f32 * cw, y0 + i as f32 * cw, cw - 2.0, cw - 2.0, 3.0, if on { dim(GOLD, 0.9 * s.on(1.0 + 0.1 * (i + j) as f32, 0.3)) } else { white(0.05) });
            }
        }
    }
}

pub fn group(s: &mut Stage) {
    let p = calc::blobs();
    let k = if s.hands { 1 + s.pick(0, 1, &tr("Groups"), &n0(s.v[0] + 1.0), 4) } else { 3 };
    let step = if s.hands { 12 } else { [0, ((s.t / 1.2) as usize).min(8), 12][s.n.min(2)] };
    let (c0, own, spread) = calc::k_means(&p, k, step);
    let at = |q: (f32, f32)| (90.0 + q.0 * 460.0, 285.0 - q.1 * 275.0);
    let named = s.n > 0 || s.hands;
    for (i, q) in p.iter().enumerate() {
        let a = at(*q);
        if named {
            let m = at(c0[own[i]]);
            s.line(a, m, 0.9, dim(HUES[own[i]], 0.22));
        }
        s.dot(a.0, a.1, 5.5 * if s.n == 0 { s.on(0.03 * i as f32, 0.4) } else { 1.0 }, if named { c(HUES[own[i]]) } else { c(MUTED) });
    }
    if named {
        for (i, m) in c0.iter().enumerate() {
            let q = at(*m);
            s.ring(q.0, q.1, 13.0, 3.0, c(INK));
            s.dot(q.0, q.1, 8.0, c(HUES[i]));
        }
    }
    s.result = trf("{} groups, average distance {}", &[&k, &n2(spread)]);
}

pub fn align(s: &mut Stage) {
    let hue = |b: char| match b { 'A' => TEAL, 'C' => BLUE, 'G' => GOLD, _ => PINK };
    // The lower text is letters 3..14 of the upper one with two changes.
    let up: Vec<char> = "GCTATGGCATTCGACGTA".chars().collect();
    let low: Vec<char> = "ATGGCTTTCGATG".chars().take(12).collect();
    let cw = 31.0;
    let at = |i: usize| 41.0 + i as f32 * cw;
    if s.n == 0 && !s.hands {
        let rows: [(&str, &str, u32); 3] = [("DNA", "ATGGCATTCGAC", TEAL), ("RNA", "AUGGCAUUCGAC", ORANGE), (mark("protein"), "MAFD", PINK)];
        for (r, (w, text, col)) in rows.iter().enumerate() {
            let y = 45.0 + r as f32 * 80.0;
            s.txt(75.0, y + 20.0, 116.0, &if r == 2 { tr(w) } else { w.to_string() }, 17.0, c(*col));
            for (i, b) in text.chars().enumerate() {
                let a = s.on(0.5 * r as f32 + 0.06 * i as f32, 0.3);
                // Three letters make one building block.
                let w = if r == 2 { 117.0 } else { 39.0 };
                s.cell(145.0 + i as f32 * w, y, w, 42.0, &b.to_string(), if r == 0 { hue(b) } else { *col }, 1.8 * a);
            }
        }
        return;
    }
    let shift = if s.hands { s.pick(0, 1, &tr("Shift"), &n0(s.v[0]), 6) } else if s.n == 1 { ((s.t / 1.3) as usize).min(3) } else { 3 };
    let hits = |sh: usize| low.iter().enumerate().filter(|(i, b)| up.get(i + sh) == Some(b)).count();
    for (i, b) in up.iter().enumerate() {
        s.cell(at(i), 70.0, cw, 44.0, &b.to_string(), hue(*b), 1.6);
    }
    for (i, b) in low.iter().enumerate() {
        let x = at(i + shift);
        let ok = up.get(i + shift) == Some(b);
        if ok {
            s.line((x + cw / 2.0 - 1.0, 117.0), (x + cw / 2.0 - 1.0, 137.0), 3.0, c(TEAL));
        }
        s.cell(x, 140.0, cw, 44.0, &b.to_string(), hue(*b), if ok { 1.8 } else { 0.4 });
    }
    for sh in 0..7 {
        let h = hits(sh) as f32 * 4.6;
        s.fill(170.0 + sh as f32 * 44.0, 268.0 - h, 32.0, h.max(1.0), 3.0, if sh == shift { c(GOLD) } else { white(0.15) });
    }
    s.mono(520.0, 240.0, 130.0, &format!("{} / {}", hits(shift), low.len()), 24.0, c(GOLD));
    s.result = trf("{} of {} letters match: {}", &[&hits(shift), &low.len(), &pct(hits(shift) as f32 / low.len() as f32)]);
}
