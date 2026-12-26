//! Pictures for chapters 4 to 6: neurons and training, seeing, reading and writing.

use super::calc;
use super::pics_ai::digit;
use super::stage::*;
use crate::lang::{mark, tr, trf};

// ---- 4 networks ----

pub fn neuron(s: &mut Stage) {
    let x = [1.0f32, 0.6];
    let bias = 0.2;
    let w = if s.hands {
        [s.slider(0, 2, &tr("Weight 1"), &n1(s.v[0]), -2.0, 2.0), s.slider(1, 2, &tr("Weight 2"), &n1(s.v[1]), -2.0, 2.0)]
    } else {
        [0.8, -0.5]
    };
    let sum = x[0] * w[0] + x[1] * w[1] + bias;
    let out = sum.max(0.0);
    let k = |s: &Stage, scene: usize, at: f32| if s.hands || s.n > scene { 1.0 } else if s.n == scene { s.on(at, 0.7) } else { 0.15 };
    for i in 0..2 {
        let y = 85.0 + i as f32 * 130.0;
        s.dot(70.0, y, 24.0, dim(TEAL, 0.25));
        s.ring(70.0, y, 24.0, 2.0, c(TEAL));
        s.mono(70.0, y, 44.0, &n1(x[i]), 17.0, c(INK));
        let a = k(s, 0, 0.6 + i as f32 * 0.8);
        let col = if w[i] < 0.0 { PINK } else { ORANGE };
        s.line((96.0, y), (266.0, 150.0 + (y - 150.0) * 0.25), 1.5 + w[i].abs() * 3.5, dim(col, 0.75 * a));
        s.fill(143.0, lerp(y, 150.0, 0.42) - 13.0, 74.0, 26.0, 6.0, dim(PANEL, 1.0));
        s.mono(180.0, lerp(y, 150.0, 0.42), 70.0, &format!("× {}", n1(w[i])), 15.0, dim(col, a));
    }
    let a = k(s, 1, 0.3);
    s.dot(315.0, 150.0, 46.0, c(PANEL));
    s.ring(315.0, 150.0, 46.0, 2.6, dim(BLUE, a));
    s.txt(315.0, 134.0, 76.0, &tr("sum"), 13.0, dim(MUTED, a));
    s.mono(315.0, 158.0, 80.0, &n2(sum), 20.0, dim(INK, a));
    s.txt(315.0, 226.0, 150.0, &format!("+ {} {}", tr("bias"), n1(bias)), 14.0, dim(GOLD, k(s, 1, 1.4)));
    let b = k(s, 2, 0.3);
    s.arrow((366.0, 150.0), (408.0, 150.0), b, 2.2, white(0.6 * b));
    // The bend, with the sum marked on it.
    s.frame(415.0, 105.0, 90.0, 90.0, 8.0, dim(PURPLE, 0.6 * b));
    s.poly(&[(423.0, 165.0), (460.0, 165.0), (497.0, 117.0)], 2.6, dim(PURPLE, b));
    let u = (sum / 2.5).clamp(-1.0, 1.0);
    s.dot(460.0 + u * 37.0, 165.0 - u.max(0.0) * 48.0, 5.0, dim(GOLD, b));
    s.arrow((511.0, 150.0), (545.0, 150.0), b, 2.2, white(0.6 * b));
    let fire = out > 0.0;
    s.dot(585.0, 150.0, 30.0, dim(if fire { ORANGE } else { MUTED }, (0.25 + 0.5 * out.min(1.5) / 1.5) * b));
    s.ring(585.0, 150.0, 30.0, 2.4, dim(if fire { ORANGE } else { MUTED }, b));
    s.mono(585.0, 150.0, 54.0, &n2(out), 17.0, dim(INK, b));
    s.txt(585.0, 200.0, 100.0, &if fire { tr("fires") } else { tr("silent") }, 14.0, dim(if fire { ORANGE } else { MUTED }, b));
    s.result = format!("{} × {} + {} × {} + {} = {}", n1(x[0]), n1(w[0]), n1(x[1]), n1(w[1]), n1(bias), n2(sum));
}

pub fn layers(s: &mut Stage) {
    if s.hands {
        let w = 1 + s.pick(0, 2, &tr("Neurons in a layer"), &n0(s.v[0] + 1.0), 7);
        let h = 1 + s.pick(1, 2, &tr("Hidden layers"), &n0(s.v[1] + 1.0), 5);
        let mut l = vec![3];
        l.extend(std::iter::repeat_n(w, h));
        l.push(2);
        s.net(60.0, 20.0, 520.0, 240.0, &l, -1.0);
        let p: usize = l.windows(2).map(|q| (q[0] + 1) * q[1]).sum();
        s.result = trf("{} parameters: weights and biases", &[&p]);
        return;
    }
    let l: &[usize] = match s.n {
        0 => &[3, 5, 5, 2],
        1 => &[3, 5, 5, 2],
        _ => &[3, 5, 5, 5, 5, 5, 5, 2],
    };
    let lit = s.turn(3.0) * 1.2;
    s.net(70.0, 30.0, 500.0, 200.0, l, lit);
    let words: &[(&str, f32, u32)] = match s.n {
        0 => &[(mark("input"), 70.0, TEAL), (mark("layers"), 320.0, BLUE), (mark("output"), 570.0, ORANGE)],
        1 => &[(mark("simple"), 236.0, BLUE), (mark("richer"), 403.0, BLUE), (mark("answer"), 570.0, ORANGE)],
        _ => &[(mark("deep"), 320.0, GOLD)],
    };
    for (i, (w, x, col)) in words.iter().enumerate() {
        s.txt(*x, 262.0, 130.0, &tr(w), 16.0, dim(*col, s.on(0.6 + 0.7 * i as f32, 0.5)));
    }
}

/// The curve the bends must follow.
fn hill(x: f32) -> f32 {
    0.45 + 0.33 * (x * 5.2 + 0.3).sin() + 0.1 * (x * 11.0).cos()
}

pub fn bends(s: &mut Stage) {
    let (x, y, w, h) = (70.0, 25.0, 500.0, 230.0);
    s.axes(x, y, w, h);
    if s.n == 1 && !s.hands {
        // One ReLU: flat, then up.
        let p = s.plot(x, y, w, h, |u| ((u - 0.45).max(0.0)) * 1.5 + 0.12);
        s.grow(&p, s.on(0.3, 1.8), 3.0, c(PURPLE));
        s.txt(190.0, 190.0, 200.0, &tr("below zero: nothing"), 15.0, dim(MUTED, s.on(1.0, 0.5)));
        s.txt(390.0, 80.0, 170.0, &tr("above: passes"), 15.0, dim(PURPLE, s.on(2.0, 0.5)));
        s.txt(545.0, 275.0, 110.0, "ReLU", 16.0, c(PURPLE));
        return;
    }
    let target = s.plot(x, y, w, h, hill);
    s.poly(&target, 2.0, dim(TEAL, 0.6));
    let n = if s.hands { 1 + s.pick(0, 1, &tr("Neurons"), &n0(s.v[0] + 1.0), 11) } else if s.n == 0 { 1 } else { 1 + ((s.t / 0.9) as usize).min(8) };
    // n straight pieces between n + 1 points: exactly what n ReLUs added up can draw.
    let knots: Vec<(f32, f32)> = (0..=n).map(|i| i as f32 / n as f32).map(|u| (u, hill(u))).collect();
    let at = |u: f32| {
        let i = ((u * n as f32) as usize).min(n - 1);
        lerp(knots[i].1, knots[i + 1].1, u * n as f32 - i as f32)
    };
    let p: Vec<(f32, f32)> = knots.iter().map(|k| (x + k.0 * w, y + h - k.1 * h)).collect();
    s.grow(&p, if s.n == 0 { s.on(0.5, 1.5) } else { 1.0 }, 3.0, c(GOLD));
    for q in &p[1..n] {
        s.dot(q.0, q.1, 4.5, c(GOLD));
    }
    let err = (0..=200).map(|i| i as f32 / 200.0).map(|u| (at(u) - hill(u)).abs()).sum::<f32>() / 201.0;
    if s.n == 0 && !s.hands {
        s.txt(320.0, 275.0, 460.0, &tr("sum of sums: still one straight line"), 16.0, dim(GOLD, s.on(2.0, 0.6)));
    }
    s.result = trf("{} bends, average gap {}", &[&(n - 1), &format!("{err:.3}")]);
}

pub fn loss(s: &mut Stage) {
    let p = if s.hands { s.slider(0, 1, &tr("Chance of the right word"), &pct(s.v[0]), 0.01, 0.99) } else { [0.3, lerp(0.3, 0.92, s.on(1.0, 2.0)), lerp(0.3, 0.02, s.on(1.0, 2.0))][s.n.min(2)] };
    let l = -p.ln();
    s.txt(150.0, 34.0, 280.0, &tr("The sky is …"), 17.0, c(INK));
    let words = [(mark("blue"), p), (mark("green"), (1.0 - p) * 0.7), (mark("loud"), (1.0 - p) * 0.3)];
    for (i, (w, v)) in words.iter().enumerate() {
        let y = 80.0 + i as f32 * 58.0;
        s.txt(62.0, y, 90.0, &tr(w), 15.0, c(if i == 0 { TEAL } else { MUTED }));
        s.fill(115.0, y - 13.0, 130.0, 26.0, 5.0, white(0.06));
        s.fill(115.0, y - 13.0, (130.0 * v).max(2.0), 26.0, 5.0, c(if i == 0 { TEAL } else { MUTED }));
        s.mono(278.0, y, 60.0, &pct(*v), 14.0, c(INK));
    }
    // The curve −ln p.
    let (x, y, w, h) = (360.0, 40.0, 240.0, 205.0);
    s.axes(x, y, w, h);
    let c1 = s.plot(x, y, w, h, |u| -(u.max(0.005)).ln() / 5.0);
    s.poly(&c1, 2.4, c(PINK));
    let q = (x + p * w, y + h - (l / 5.0).min(1.0) * h);
    s.dashed((q.0, y + h), q, white(0.4));
    s.dot(q.0, q.1, 7.0, c(GOLD));
    s.txt(x + w * 0.62, 66.0, 130.0, &trf("loss {}", &[&n2(l)]), 18.0, c(GOLD));
    s.txt(x + w / 2.0, 266.0, 230.0, &tr("chance of the right word"), 13.0, c(MUTED));
    s.result = format!("−ln({}) = {}", n2(p), n2(l));
}

pub fn descent(s: &mut Stage) {
    let rate = if s.hands { s.slider(0, 1, &tr("Step size"), &n2(s.v[0]), 0.01, 0.4) } else { [0.05, 0.05, 0.37][s.n.min(2)] };
    let (x, y, w, h) = (60.0, 20.0, 520.0, 240.0);
    let f = |u: f32| calc::valley(u) / 1.25;
    let p = s.plot(x, y, w, h, f);
    s.under(&p, y + h, dim(BLUE, 0.12));
    s.poly(&p, 2.4, c(BLUE));
    let path = calc::walk(rate, 24);
    let at = |v: f32| (x + v * w, y + h - f(v).clamp(0.0, 1.0) * h);
    let upto = if s.hands { path.len() - 1 } else if s.n == 0 { 0 } else { ((s.t / 0.45) as usize).min(24) };
    for i in 0..upto {
        let (a, b) = (path[i], path[i + 1]);
        if (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b) {
            s.line(at(a), at(b), 1.6, dim(GOLD, 0.55));
            s.dot(at(a).0, at(a).1, 3.4, dim(GOLD, 0.8));
        }
    }
    let v = path[upto].clamp(0.0, 1.0);
    let q = at(v);
    s.dot(q.0, q.1 - 9.0, 10.0, c(ORANGE));
    if s.n == 0 && !s.hands {
        s.txt(200.0, 60.0, 180.0, &tr("high: many mistakes"), 15.0, dim(PINK, s.on(0.8, 0.5)));
        s.txt(372.0, 200.0, 180.0, &tr("low: few mistakes"), 15.0, dim(TEAL, s.on(1.8, 0.5)));
    } else if s.n == 1 && !s.hands {
        let d = if calc::valley_slope(v) < 0.0 { 1.0 } else { -1.0 };
        s.arrow((q.0, q.1 - 34.0), (q.0 + 40.0 * d, q.1 - 24.0), 1.0, 2.4, c(TEAL));
    }
    let end = calc::valley(path[24]);
    s.result = if path[24] <= -0.4 || path[24] >= 1.6 || end > 0.6 { tr("Too big: it never settles") } else { trf("Loss after 24 steps: {}", &[&n2(end)]) };
}

pub fn backprop(s: &mut Stage) {
    let (w1, w2) = if s.hands { (s.slider(0, 2, &tr("Weight 1"), &n1(s.v[0]), -3.0, 3.0), s.slider(1, 2, &tr("Weight 2"), &n1(s.v[1]), -3.0, 3.0)) } else { (2.0, -1.0) };
    // x → ×w1 → ×w2 → y; error (y − 1)².
    let (x, aim) = (1.5f32, 1.0f32);
    let h = x * w1;
    let y = h * w2;
    let e = (y - aim).powi(2);
    let dy = 2.0 * (y - aim);
    let (g2, g1) = (dy * h, dy * w2 * x);
    let xs = [70.0, 235.0, 400.0, 560.0];
    let vals = [("x", x, TEAL), ("h", h, BLUE), ("y", y, ORANGE), (mark("error"), e, PINK)];
    for i in 0..4 {
        let a = s.on(0.4 * i as f32, 0.4);
        s.card(xs[i] - 44.0, 105.0, 88.0, 58.0, vals[i].2, a);
        s.txt(xs[i], 120.0, 82.0, &if i == 3 { tr(vals[3].0) } else { vals[i].0.to_string() }, 13.0, dim(MUTED, a));
        s.mono(xs[i], 144.0, 82.0, &n2(vals[i].1), 18.0, dim(INK, a));
        if i > 0 {
            s.arrow((xs[i - 1] + 48.0, 134.0), (xs[i] - 48.0, 134.0), a, 2.0, white(0.5));
        }
    }
    s.mono(152.0, 88.0, 100.0, &format!("× {}", n1(w1)), 16.0, c(GOLD));
    s.mono(317.0, 88.0, 100.0, &format!("× {}", n1(w2)), 16.0, c(GOLD));
    if s.n == 0 && !s.hands {
        s.txt(152.0, 50.0, 120.0, "?", 28.0, dim(PINK, s.beat(1.6)));
        s.txt(317.0, 50.0, 120.0, "?", 28.0, dim(PINK, s.beat(1.6)));
        return;
    }
    for (i, (from, to)) in [(560.0, 400.0), (400.0, 317.0), (317.0, 152.0)].iter().enumerate() {
        s.curve((*from, 172.0), (*to, 172.0), -0.28, s.on(0.6 + 0.9 * i as f32, 0.8), 2.2, dim(PINK, 0.8));
    }
    if s.n == 2 || s.hands {
        let m = g1.abs().max(g2.abs()).max(1e-3);
        for (cx, g) in [(152.0, g1), (317.0, g2)] {
            let a = s.on(1.0, 0.6);
            let bw = 60.0 * g.abs() / m;
            s.fill(cx - bw / 2.0, 226.0, bw.max(2.0), 14.0, 4.0, dim(PINK, a));
            s.mono(cx, 258.0, 150.0, &n2(g), 17.0, dim(PINK, a));
        }
        s.txt(480.0, 242.0, 200.0, &tr("share of the blame"), 14.0, dim(MUTED, s.on(1.0, 0.6)));
    }
    s.result = trf("Blame: weight 1 {} · weight 2 {}", &[&n2(g1), &n2(g2)]);
}

// ---- 5 seeing ----

pub const KERNELS: [(&str, [f32; 9]); 3] = [
    (mark("upright edges"), [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0]),
    (mark("level edges"), [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    (mark("blur"), [1.0 / 9.0; 9]),
];

/// The picture, the window sliding over it, and the map it writes.
pub fn sliding(s: &mut Stage, which: usize, upto: usize, numbers: bool) {
    let d = digit(30);
    let k = &KERNELS[which].1;
    let out = calc::filter(&d, 16, k);
    s.heat(30.0, 36.0, 14.0, 16, &d, INK);
    let shown: Vec<f32> = out.iter().enumerate().map(|(i, v)| if i < upto { *v } else { 0.0 }).collect();
    s.heat(410.0, 50.0, 14.0, 14, &shown, ORANGE);
    let i = upto.min(195);
    let (r, q) = ((i / 14) as f32, (i % 14) as f32);
    if upto < 196 {
        s.frame(30.0 + q * 14.0, 36.0 + r * 14.0, 42.0, 42.0, 2.0, c(GOLD));
        s.frame(410.0 + q * 14.0, 50.0 + r * 14.0, 14.0, 14.0, 1.0, c(GOLD));
    }
    for j in 0..9 {
        let (x, y) = (280.0 + (j % 3) as f32 * 32.0, 95.0 + (j / 3) as f32 * 32.0);
        let v = k[j];
        s.fill(x, y, 30.0, 30.0, 3.0, dim(if v < 0.0 { PINK } else { TEAL }, 0.12 + 0.5 * v.abs().min(1.0)));
        if numbers {
            s.mono(x + 15.0, y + 15.0, 29.0, &if v.fract() != 0.0 { "1/9".to_string() } else { n0(v) }, 13.0, c(INK));
        }
    }
    s.txt(327.0, 216.0, 130.0, &tr(KERNELS[which].0), 14.0, c(GOLD));
}

pub fn filters(s: &mut Stage) {
    if s.hands {
        let i = s.v[0].round().clamp(0.0, 2.0) as usize;
        let i = s.pick(0, 1, &tr("Filter"), &tr(KERNELS[i].0), 2);
        sliding(s, i, 196, true);
        let m = calc::filter(&digit(30), 16, &KERNELS[i].1);
        s.result = trf("{} of {} places light up", &[&m.iter().filter(|v| **v > 0.5).count(), &196]);
        return;
    }
    let upto = if s.n == 2 { 196 } else { ((s.t * 26.0) as usize).min(196) };
    sliding(s, 0, upto, s.n > 0);
    if s.n == 2 {
        s.frame(406.0, 46.0, 204.0, 204.0, 6.0, dim(ORANGE, 0.4 + 0.6 * s.beat(2.0)));
    }
}

pub fn cnn(s: &mut Stage) {
    let d = digit(30);
    if s.hands {
        let l = s.pick(0, 1, &tr("Layers of 3 × 3"), &n0(s.v[0]), 6);
        let side = 1 + 2 * l;
        s.heat(196.0, 20.0, 15.5, 16, &d, INK);
        let (cx, cy) = (196.0 + 8.0 * 15.5 - 7.75, 20.0 + 8.0 * 15.5 - 7.75);
        for i in (0..=l).rev() {
            let r = (1 + 2 * i) as f32 * 15.5;
            s.fill(cx - r / 2.0, cy - r / 2.0, r, r, 2.0, dim(HUES[i % 6], 0.14));
            s.frame(cx - r / 2.0, cy - r / 2.0, r, r, 2.0, c(HUES[i % 6]));
        }
        s.result = trf("One dot sees {} × {} pixels", &[&side, &side]);
        return;
    }
    let e1 = calc::filter(&d, 16, &KERNELS[0].1);
    let e2 = calc::filter(&d, 16, &KERNELS[1].1);
    let maps = [(d, 16usize, INK), (calc::pool(&e1, 14), 7, ORANGE), (calc::pool(&e2, 14), 7, TEAL)];
    s.heat(30.0, 70.0, 10.0, 16, &maps[0].0, maps[0].2);
    let a = s.on(0.5, 0.6);
    for i in 0..2 {
        let y = 34.0 + i as f32 * 128.0;
        s.arrow((196.0, 150.0), (236.0, y + 46.0), a, 1.8, white(0.45 * a));
        s.heat(242.0, y, 13.0, 7, &maps[i + 1].0, maps[i + 1].2);
        s.txt(287.0, y + 104.0, 116.0, &tr(KERNELS[i].0), 12.5, dim(MUTED, a));
    }
    let b = s.on(if s.n == 0 { 1.6 } else { 0.8 }, 0.6);
    // Both maps joined and pooled once more.
    let join: Vec<f32> = maps[1].0.iter().zip(&maps[2].0).map(|(p, q)| p.max(*q)).collect();
    let mean: Vec<f32> = (0..9).map(|i| (0..4).map(|j| join[(i / 3 * 2 + j / 2) * 7 + i % 3 * 2 + j % 2]).sum::<f32>() / 4.0).collect();
    let top = mean.iter().fold(1e-3f32, |a, b| a.max(*b));
    let shapes: Vec<f32> = mean.iter().map(|v| (v / top).powi(2)).collect();
    s.arrow((348.0, 150.0), (386.0, 150.0), b, 1.8, white(0.45 * b));
    s.heat(394.0, 115.0, 23.0, 3, &shapes, if b > 0.5 { GOLD } else { PANEL });
    s.txt(428.0, 205.0, 110.0, &tr("shapes"), 14.0, dim(GOLD, b));
    if s.n == 2 {
        let k = s.on(1.4, 0.8);
        s.arrow((470.0, 150.0), (508.0, 150.0), k, 1.8, white(0.5 * k));
        s.card(516.0, 110.0, 90.0, 80.0, TEAL, k);
        s.mono(561.0, 150.0, 80.0, "3", 44.0, dim(INK, k));
    } else if s.n == 1 {
        for (x, w) in [(110.0, "16 × 16"), (428.0, "3 × 3")] {
            s.mono(x, 250.0 - if x > 200.0 { 20.0 } else { 0.0 }, 120.0, w, 14.0, dim(TEAL, s.on(1.6, 0.5)));
        }
    }
}

// ---- 6 text ----

pub fn tokens(s: &mut Stage) {
    if s.hands {
        let words = ["low", "lower", "lowest", "slower", "newer", "newest"];
        let m = s.pick(0, 1, &tr("Pairs joined"), &n0(s.v[0]), 8);
        let (w, made) = calc::merges(&words, m);
        for (i, p) in w.iter().enumerate() {
            let (mut x, y) = (60.0 + (i % 2) as f32 * 280.0, 45.0 + (i / 2) as f32 * 62.0);
            for q in p {
                let cw = 14.0 + 12.0 * q.len() as f32;
                s.fill(x, y, cw, 36.0, 6.0, dim(HUES[q.len() % 6], 0.35));
                s.mono(x + cw / 2.0, y + 18.0, cw, q, 17.0, c(INK));
                x += cw + 4.0;
            }
        }
        s.txt(320.0, 262.0, 580.0, &made.iter().map(|m| format!("“{m}”")).collect::<Vec<_>>().join("  "), 14.0, c(GOLD));
        let n: usize = w.iter().map(Vec::len).sum();
        s.result = trf("{} pieces now, {} letters before", &[&n, &words.iter().map(|w| w.len()).sum::<usize>()]);
        return;
    }
    let parts = [("un", 403), ("believ", 31141), ("able", 481), ("!", 0)];
    let k = s.on(1.0, 1.0);
    let ws = [70.0, 150.0, 100.0, 40.0];
    let total: f32 = ws.iter().sum::<f32>() + 14.0 * k * 3.0;
    let mut x = 320.0 - total / 2.0;
    for (i, (p, id)) in parts.iter().enumerate() {
        s.fill(x, 90.0, ws[i], 62.0, 9.0, dim(HUES[i], 0.12 + 0.2 * k));
        s.mono(x + ws[i] / 2.0, 121.0, ws[i], p, 30.0, c(INK));
        if s.n == 2 {
            let a = s.on(1.8 + 0.3 * i as f32, 0.5);
            s.arrow((x + ws[i] / 2.0, 160.0), (x + ws[i] / 2.0, 190.0), a, 1.8, white(0.5));
            s.mono(x + ws[i] / 2.0, 210.0, 90.0, &id.to_string(), 17.0, dim(GOLD, a));
        }
        x += ws[i] + 14.0 * k;
    }
    if s.n == 1 {
        for (i, (w, x)) in [(mark("a part of a word"), 200.0), (mark("a sign"), 500.0)].iter().enumerate() {
            s.txt(*x, 200.0, 240.0, &tr(w), 16.0, dim(MUTED, s.on(1.8 + 0.6 * i as f32, 0.5)));
        }
    } else if s.n == 2 {
        s.txt(320.0, 258.0, 400.0, &tr("example numbers"), 13.0, dim(MUTED, s.on(2.6, 0.5)));
    }
}

/// A hand-made map of words (drawn to teach; a real one has hundreds of directions).
const PLACES: [(&str, f32, f32, u32); 11] = [
    (mark("cat"), 110.0, 70.0, TEAL),
    (mark("dog"), 165.0, 105.0, TEAL),
    (mark("horse"), 95.0, 135.0, TEAL),
    (mark("tea"), 455.0, 60.0, ORANGE),
    (mark("coffee"), 520.0, 90.0, ORANGE),
    (mark("juice"), 445.0, 118.0, ORANGE),
    (mark("man"), 240.0, 215.0, BLUE),
    (mark("woman"), 240.0, 265.0, PINK),
    (mark("king"), 420.0, 205.0, BLUE),
    (mark("queen"), 420.0, 255.0, PINK),
    (mark("seven"), 565.0, 200.0, GOLD),
];

pub fn embed_map(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        s.chip(100.0, 150.0, 120.0, &tr("cat"), TEAL, 1.0);
        s.arrow((168.0, 150.0), (220.0, 150.0), s.on(0.6, 0.6), 2.0, white(0.6));
        for i in 0..8 {
            let v = hash01(i, 5) * 2.0 - 1.0;
            let a = s.on(1.0 + 0.15 * i as f32, 0.4);
            let y = 38.0 + i as f32 * 28.0;
            s.fill(300.0, y + 4.0, 190.0, 18.0, 3.0, white(0.05));
            s.fill(395.0 + if v < 0.0 { v * 95.0 } else { 0.0 }, y + 4.0, v.abs() * 95.0 * a, 18.0, 3.0, dim(if v < 0.0 { PINK } else { TEAL }, 0.85));
            s.mono(535.0, y + 13.0, 70.0, &n2(v), 14.0, dim(INK, a));
        }
        return;
    }
    let me = if s.hands { s.drag(0, (30.0, 25.0), (610.0, 280.0), GOLD) } else { (0.0, 0.0) };
    let mut best = (f32::MAX, 0);
    for (i, (w, x, y, col)) in PLACES.iter().enumerate() {
        let a = s.on(0.12 * i as f32, 0.6);
        let (px, py) = (lerp(320.0, *x, a), lerp(150.0, *y, a));
        let d = ((x - me.0).powi(2) + (y - me.1).powi(2)).sqrt();
        if d < best.0 {
            best = (d, i);
        }
        s.dot(px, py, 5.5, dim(*col, a));
        if a > 0.9 {
            s.txt(px, py - 15.0, 90.0, &tr(w), 14.0, dim(INK, a));
        }
    }
    if s.hands {
        let p = PLACES[best.1];
        s.line(me, (p.1, p.2), 2.0, c(GOLD));
        s.result = trf("Closest word: {}", &[&tr(p.0)]);
    } else if s.n == 2 {
        for (i, (a, b)) in [(6, 7), (8, 9)].iter().enumerate() {
            let (p, q) = (PLACES[*a], PLACES[*b]);
            s.arrow((p.1 - 32.0, p.2), (q.1 - 32.0, q.2), s.on(1.8 + 0.8 * i as f32, 0.8), 2.6, c(GOLD));
        }
    } else {
        for (x, y, r, col) in [(125.0, 100.0, 72.0, TEAL), (475.0, 88.0, 78.0, ORANGE)] {
            s.ring(x, y, r * (0.98 + 0.03 * s.beat(3.0)), 1.6, dim(col, s.on(1.8, 0.6) * 0.7));
        }
    }
}

const LINE: [&str; 7] = [mark("The"), mark("cat"), mark("slept"), mark("because"), mark("it"), mark("was tired"), "."];
/// What each word offers and what it asks for, in three hand-set traits.
const OFFER: [[f32; 3]; 6] = [[0.1, 0.0, 0.0], [2.6, 0.2, 0.0], [0.4, 2.4, 0.0], [0.0, 0.3, 0.8], [1.0, 0.0, 0.0], [0.2, 1.5, 0.3]];
const WANT: [[f32; 3]; 6] = [[0.4, 0.0, 0.0], [0.6, 0.3, 0.0], [1.5, 0.2, 0.0], [0.3, 1.4, 0.3], [1.6, 0.2, 0.1], [1.3, 0.4, 0.3]];

/// Where word `i` looks: softmax of want · offer over the words before and itself.
fn looks(i: usize) -> Vec<f32> {
    let z: Vec<f32> = (0..=i).map(|j| calc::dot(&WANT[i], &OFFER[j])).collect();
    calc::softmax(&z, 1.0)
}

/// The sentence in a row and arcs from word `i` to the others, as wide as their share.
fn arcs(s: &mut Stage, i: usize, w: &[f32], k: f32, y: f32, percents: bool) {
    // Words run in the reading direction.
    let rtl = s.ui.state.rtl;
    let at = |j: usize| if rtl { 590.0 - j as f32 * 90.0 } else { 50.0 + j as f32 * 90.0 };
    let bend = if rtl { -0.38 } else { 0.38 };
    for (j, v) in w.iter().enumerate() {
        if j != i && *v > 0.01 {
            s.curve((at(i), y - 20.0), (at(j), y - 20.0), bend, k, 1.0 + v * 7.0, dim(ORANGE, 0.25 + 0.7 * v));
        }
        if percents {
            s.mono(at(j), y + 34.0, 80.0, &pct(*v), 15.0, dim(ORANGE, k * (0.45 + 0.55 * (v * 2.0).min(1.0))));
        }
    }
    for (j, word) in LINE.iter().enumerate() {
        let share = w.get(j).copied().unwrap_or(0.0);
        s.fill(at(j) - 42.0, y - 15.0, 84.0, 30.0, 7.0, dim(if j == i { GOLD } else { ORANGE }, if j == i { 0.35 } else { 0.06 + 0.6 * share * k }));
        s.txt(at(j), y, 80.0, &if j == 6 { ".".to_string() } else { tr(word) }, 15.0, c(INK));
    }
}

pub fn attention(s: &mut Stage) {
    if s.hands {
        let i = s.v[0].round().clamp(0.0, 5.0) as usize;
        let i = s.pick(0, 1, &tr("Word"), &tr(LINE[i]), 5);
        let w = looks(i);
        arcs(s, i, &w, 1.0, 190.0, true);
        let top = (0..w.len()).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
        s.result = trf("“{}” looks most at “{}”: {}", &[&tr(LINE[i]), &tr(LINE[top]), &pct(w[top])]);
        return;
    }
    let w = looks(4);
    match s.n {
        0 => {
            arcs(s, 4, &[], 0.0, 170.0, false);
            s.txt(410.0, 110.0, 80.0, "?", 40.0, dim(GOLD, 0.4 + 0.6 * s.beat(1.6)));
        }
        1 => arcs(s, 4, &w, s.on(0.6, 1.4), 190.0, false),
        _ => {
            arcs(s, 4, &w, 1.0, 170.0, true);
            // The shares as one bar: they add up to 100%.
            let k = s.on(1.2, 1.0);
            let mut x = 50.0;
            for (j, v) in w.iter().enumerate() {
                s.fill(x, 246.0, (540.0 * v * k - 2.0).max(0.5), 26.0, 4.0, dim(HUES[j % 6], 0.8));
                x += 540.0 * v * k;
            }
        }
    }
}

pub fn heads(s: &mut Stage) {
    let names = [mark("the word before"), mark("who is it?"), mark("same kind of word")];
    // Three hand-made habits over the same sentence, for the word "it" (4).
    let habit = |h: usize| -> Vec<f32> {
        let z = [[0.0, 0.2, 0.6, 3.2, 1.0], [0.4, 3.0, 0.3, 0.0, 1.0], [2.4, 0.6, 0.0, 0.2, 1.4]][h];
        calc::softmax(&z, 1.0)
    };
    if s.hands {
        let h = s.v[0].round().clamp(0.0, 2.0) as usize;
        let h = s.pick(0, 1, &tr("Head"), &tr(names[h]), 2);
        let w = habit(h);
        arcs(s, 4, &w, 1.0, 190.0, true);
        let top = (0..5).max_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap_or(0);
        s.result = trf("“{}” looks most at “{}”: {}", &[&tr(LINE[4]), &tr(LINE[top]), &pct(w[top])]);
        return;
    }
    if s.n < 2 {
        let shown = if s.n == 0 { 1 + ((s.t / 1.4) as usize).min(2) } else { 3 };
        for h in 0..shown {
            let y = 75.0 + h as f32 * 85.0;
            let w = habit(h);
            for j in 0..6 {
                let x = 200.0 + j as f32 * 72.0;
                s.dot(x, y + 18.0, 6.0, dim(if j == 4 { GOLD } else { MUTED }, 0.9));
            }
            for (j, v) in w.iter().enumerate().take(4) {
                s.curve((488.0, y + 8.0), (200.0 + j as f32 * 72.0, y + 8.0), 0.22, s.on(0.3 + h as f32 * 1.4, 0.8), 1.0 + v * 5.0, dim(HUES[h], 0.2 + 0.8 * v));
            }
            let label = if s.n == 0 { trf("Head {}", &[&(h + 1)]) } else { tr(names[h]) };
            s.txt(90.0, y + 10.0, 150.0, &label, 14.5, dim(HUES[h], s.on(0.5 * h as f32, 0.5)));
        }
        return;
    }
    // Noise at first, a clear habit later: the picture sharpens as training goes on.
    let k = s.on(0.8, 3.0);
    for h in 0..3 {
        let x0 = 60.0 + h as f32 * 190.0;
        for i in 0..36 {
            let (r, q) = (i / 6, i % 6);
            let goal: f32 = if q > r { 0.0 } else { [if q + 1 == r || r == 0 { 0.95 } else { 0.08 }, if q == 1 || r == 0 { 0.9 } else { 0.08 }, if (r + q) % 2 == 0 { 0.7 } else { 0.05 }][h] };
            let v = lerp(hash01(i as u32, h as u32 + 3) * 0.6, goal, k);
            s.fill(x0 + q as f32 * 24.0, 55.0 + r as f32 * 24.0, 22.0, 22.0, 3.0, dim(HUES[h], 0.06 + 0.9 * v));
        }
        s.txt(x0 + 71.0, 225.0, 170.0, &tr(names[h]), 14.0, dim(HUES[h], k));
    }
}

pub fn block(s: &mut Stage) {
    if s.hands {
        let l = s.slider(0, 2, &tr("Layers"), &n0(s.v[0]), 1.0, 80.0).round();
        let d = s.slider(1, 2, &tr("Width"), &n0(s.v[1]), 128.0, 8192.0).round();
        // Four attention matrices d×d and a feed-forward d → 4d → d: 12 d² a layer.
        let p = 12.0 * l * d * d;
        let shown = l as usize;
        for i in 0..shown.min(40) {
            let y = 262.0 - (i + 1) as f32 * 240.0 / shown.min(40) as f32;
            let w = 90.0 + 300.0 * d / 8192.0;
            s.fill(320.0 - w / 2.0, y, w, (240.0 / shown.min(40) as f32 - 2.0).min(40.0), 3.0, dim(HUES[i % 2 * 2], 0.7));
        }
        s.result = trf("About {} parameters (12 × layers × width²)", &[&crate::util::count(p as f64)]);
        return;
    }
    if s.n == 2 {
        for i in 0..9 {
            let a = s.on(0.25 * i as f32, 0.5);
            let y = 262.0 - i as f32 * 27.0;
            s.card(200.0, y - 20.0 * a, 240.0, 22.0, HUES[i % 2 * 2], a);
        }
        s.dot(320.0, lerp(276.0, 20.0, s.turn(3.5)), 6.0, c(GOLD));
        s.txt(540.0, 150.0, 170.0, &tr("dozens of blocks"), 16.0, dim(MUTED, s.on(2.2, 0.6)));
        return;
    }
    s.line((30.0, 220.0), (610.0, 220.0), 4.0, c(TEAL).with_alpha(0.5));
    for (i, (w, x, col)) in [(mark("attention: gather"), 190.0, ORANGE), (mark("small network: think"), 440.0, BLUE)].iter().enumerate() {
        let a = s.on(0.4 + 1.0 * i as f32, 0.6);
        s.card(x - 90.0, 70.0, 180.0, 76.0, *col, a);
        s.txt(*x, 108.0, 166.0, &tr(w), 16.0, dim(INK, a));
        s.curve((x - 105.0, 218.0), (x - 60.0, 150.0), -0.2, a, 2.0, white(0.5));
        s.curve((x + 60.0, 150.0), (x + 100.0, 210.0), -0.2, a, 2.0, dim(*col, 0.9));
        let k = if s.n == 1 { 1.0 } else { 0.4 };
        s.dot(x + 104.0, 220.0, 13.0, c(PANEL));
        s.ring(x + 104.0, 220.0, 13.0, 2.0, dim(GOLD, a * k));
        s.mono(x + 104.0, 219.0, 24.0, "+", 18.0, dim(GOLD, a * k));
    }
    let q = s.turn(4.0);
    s.dot(lerp(30.0, 600.0, q), 220.0, 7.0, c(GOLD));
    s.txt(90.0, 256.0, 160.0, &tr("the word"), 14.0, c(TEAL));
}

/// A tiny made-up language: for each word, what may follow and how often.
const NEXT: [(&str, &[(usize, f32)]); 12] = [
    (mark("the"), &[(1, 5.0), (2, 4.0), (3, 2.0)]),
    (mark("cat"), &[(4, 5.0), (5, 3.0), (6, 2.0)]),
    (mark("dog"), &[(5, 5.0), (4, 3.0), (6, 2.0)]),
    (mark("moon"), &[(6, 6.0), (7, 3.0), (4, 1.0)]),
    (mark("sleeps"), &[(8, 5.0), (9, 3.0), (10, 2.0)]),
    (mark("runs"), &[(9, 5.0), (8, 3.0), (10, 2.0)]),
    (mark("shines"), &[(10, 5.0), (8, 3.0), (9, 2.0)]),
    (mark("rises"), &[(9, 5.0), (10, 3.0), (8, 2.0)]),
    (mark("and"), &[(0, 9.0), (3, 0.6), (1, 0.4)]),
    (mark("slowly"), &[(11, 6.0), (8, 3.0), (10, 1.0)]),
    (mark("tonight"), &[(11, 8.0), (8, 1.0), (9, 1.0)]),
    (".", &[(0, 6.0), (1, 2.0), (2, 2.0)]),
];

fn word(i: usize) -> String {
    if i == 11 { ".".into() } else { tr(NEXT[i].0) }
}

pub fn next_word(s: &mut Stage) {
    // The sentence so far is kept as the picks (0..2) in base 4 in v[0], with a leading 1.
    let mut code = if s.hands { s.v[0].max(0.0) as u32 } else { 0 };
    let mut picks = Vec::new();
    while code > 0 {
        picks.push((code % 4).saturating_sub(1) as usize);
        code /= 4;
    }
    picks.reverse();
    if !s.hands {
        let told = if s.n == 0 { 0 } else { ((s.t / 1.6) as usize).min(5) };
        picks = [0usize, 0, 0, 0, 1, 0][..told].to_vec();
    }
    let mut line = vec![0usize];
    for p in &picks {
        let last = *line.last().unwrap_or(&0);
        line.push(NEXT[last].1[*p % 3].0);
    }
    let text = line.iter().map(|w| word(*w)).collect::<Vec<_>>().join(" ").replace(" .", ".");
    s.card(40.0, 24.0, 560.0, 60.0, TEAL, 1.0);
    s.txt(320.0, 54.0, 540.0, &format!("{text} …"), 21.0, c(INK));
    let last = *line.last().unwrap_or(&0);
    let next = NEXT[last].1;
    let total: f32 = next.iter().map(|q| q.1).sum();
    for (i, (w, n)) in next.iter().enumerate() {
        let y = 112.0 + i as f32 * 58.0;
        let a = if s.n == 0 { s.on(0.5 + 0.4 * i as f32, 0.6) } else { 1.0 };
        let p = n / total;
        s.fill(230.0, y, 290.0, 40.0, 7.0, white(0.05));
        s.fill(230.0, y, 290.0 * p * a, 40.0, 7.0, dim(HUES[i], 0.8));
        s.txt(140.0, y + 20.0, 150.0, &word(*w), 18.0, dim(INK, a));
        s.mono(565.0, y + 20.0, 70.0, &pct(p), 17.0, dim(INK, a));
        if s.click(50.0, y - 5.0, 552.0, 50.0, &word(*w)) && picks.len() < 9 {
            s.v[0] = s.v[0].max(0.0) * 4.0 + i as f32 + 1.0;
        }
    }
    s.result = if picks.len() >= 9 { tr("That is a whole story. Go on, or start again.") } else { trf("Words so far: {}", &[&line.len()]) };
}

pub const SCORES: [(&str, f32); 6] = [(mark("blue"), 3.2), (mark("clear"), 2.3), (mark("grey"), 1.9), (mark("green"), 1.2), (mark("falling"), 0.1), (mark("cheese"), -1.4)];

pub fn temperature(s: &mut Stage) {
    let t = if s.hands { s.slider(0, 1, &tr("Temperature"), &n2(s.v[0]), 0.1, 2.5) } else { [1.0, lerp(1.0, 0.3, s.on(1.0, 2.0)), lerp(1.0, 2.3, s.on(1.0, 2.0))][s.n.min(2)] };
    let z: Vec<f32> = SCORES.iter().map(|q| q.1).collect();
    let p = calc::softmax(&z, t);
    s.txt(210.0, 26.0, 380.0, &tr("The sky is …"), 17.0, c(MUTED));
    s.bars(50.0, 55.0, 540.0, 180.0, &p, |i| HUES[i]);
    for (i, (w, _)) in SCORES.iter().enumerate() {
        let x = 95.0 + i as f32 * 90.0;
        s.txt(x, 254.0, 86.0, &tr(w), 14.5, c(INK));
        s.mono(x, (222.0 - p[i] * 180.0).max(44.0), 80.0, &if p[i] < 0.01 { format!("{:.1}%", p[i] * 100.0) } else { pct(p[i]) }, 14.0, c(HUES[i]));
    }
    s.txt(530.0, 26.0, 180.0, &format!("T = {}", n1(t)), 17.0, c(GOLD));
    s.result = trf("“{}”: {} · bits of surprise: {}", &[&tr(SCORES[0].0), &pct(p[0]), &n2(calc::entropy(&p))]);
}

pub fn context(s: &mut Stage) {
    let msgs = [mark("I am Sami"), mark("Hello Sami!"), mark("I like tea"), mark("Good choice"), mark("And you?"), mark("I drink words"), mark("Ha!"), mark("What is my name?")];
    let size = if s.hands { 1 + s.pick(0, 1, &tr("Messages that fit"), &n0(s.v[0] + 1.0), 7) } else { [8, 5, 5][s.n.min(2)] };
    let shift = if s.hands || s.n == 0 { 0.0 } else { s.on(0.8, 1.6) };
    let keep = 8 - size;
    for (i, m) in msgs.iter().enumerate() {
        let (col, row) = (i / 4, i % 4);
        let (x, y) = (40.0 + col as f32 * 290.0 + if i % 2 == 1 { 30.0 } else { 0.0 }, 28.0 + row as f32 * 60.0);
        let gone = i < keep;
        let a = s.on(0.12 * i as f32, 0.4) * if gone { 1.0 - 0.78 * if s.hands { 1.0 } else { shift } } else { 1.0 };
        s.card(x, y, 230.0, 42.0, if i % 2 == 0 { TEAL } else { BLUE }, a);
        s.txt(x + 115.0, y + 21.0, 216.0, &tr(m), 15.0, dim(INK, a));
        if gone && a < 0.6 {
            s.line((x + 12.0, y + 21.0), (x + 218.0, y + 21.0), 1.6, dim(PINK, 0.8));
        }
    }
    let knows = size == 8 || (size == 7);
    if s.n == 2 || s.hands {
        let a = s.on(2.4, 0.6);
        s.chip(320.0, 278.0, 300.0, &if knows { tr("Your name is Sami.") } else { tr("Sorry, I do not know.") }, if knows { GOLD } else { PINK }, a);
    }
    s.result = trf("The model sees the last {} of {} messages", &[&size, &8]);
}

/// Eight answers: how sure the model was, and whether it was right (made up for the lesson).
const ANSWERS: [(f32, bool); 8] = [(0.97, true), (0.91, true), (0.84, true), (0.72, false), (0.63, true), (0.48, false), (0.35, false), (0.22, false)];

pub fn hallucinate(s: &mut Stage) {
    if s.hands {
        let level = s.slider(0, 1, &tr("Stay silent below"), &pct(s.v[0]), 0.0, 1.0);
        let (mut said, mut wrong) = (0, 0);
        for (i, (p, ok)) in ANSWERS.iter().enumerate() {
            let x = 50.0 + i as f32 * 70.0;
            let speaks = *p >= level;
            s.fill(x, 230.0 - 190.0 * p, 46.0, 190.0 * p, 5.0, dim(if !speaks { MUTED } else if *ok { TEAL } else { PINK }, if speaks { 0.9 } else { 0.25 }));
            s.mono(x + 23.0, 218.0 - 190.0 * p, 60.0, &pct(*p), 13.0, c(INK));
            if speaks {
                said += 1;
                wrong += usize::from(!ok);
                s.tick(x + 23.0, 252.0, *ok, 1.0);
            }
        }
        s.dashed((40.0, 230.0 - 190.0 * level), (600.0, 230.0 - 190.0 * level), c(GOLD));
        s.result = trf("{} answers given, {} wrong", &[&said, &wrong]);
        return;
    }
    if s.n == 0 {
        for (i, (w, col, y)) in [(mark("likely"), TEAL, 130.0), (mark("true"), ORANGE, 130.0)].iter().enumerate() {
            let x = 250.0 + 140.0 * i as f32;
            s.dot(x, *y, 110.0 * s.on(0.3 * i as f32, 0.7), dim(*col, 0.22));
            s.ring(x, *y, 110.0 * s.on(0.3 * i as f32, 0.7), 2.0, c(*col));
            s.txt(x + if i == 0 { -55.0 } else { 55.0 }, *y, 100.0, &tr(w), 18.0, c(INK));
        }
        s.txt(250.0, 268.0, 300.0, &tr("likely, but not true"), 14.0, dim(PINK, s.on(2.0, 0.6)));
        s.arrow((216.0, 254.0), (180.0, 190.0), s.on(2.2, 0.6), 1.8, c(PINK));
        return;
    }
    let rows: [(&str, &str, bool); 3] = [(mark("Capital of France?"), mark("Paris."), true), (mark("Who wrote this book?"), mark("Dr A. Miller, 1987."), false), (mark("Which page?"), mark("Page 214."), false)];
    for (i, (q, a, ok)) in rows.iter().enumerate() {
        let y = 40.0 + i as f32 * 80.0;
        let k = s.on(0.6 * i as f32, 0.5);
        s.card(40.0, y, 230.0, 48.0, BLUE, k);
        s.txt(155.0, y + 24.0, 214.0, &tr(q), 15.0, dim(INK, k));
        let b = s.on(0.6 * i as f32 + 0.5, 0.5);
        s.arrow((276.0, y + 24.0), (314.0, y + 24.0), b, 1.8, white(0.5));
        s.card(320.0, y, 210.0, 48.0, TEAL, b);
        s.txt(425.0, y + 24.0, 194.0, &tr(a), 15.0, dim(INK, b));
        if s.n == 2 {
            s.tick(570.0, y + 24.0, *ok, s.on(2.0 + 0.4 * i as f32, 0.4));
        }
    }
}
