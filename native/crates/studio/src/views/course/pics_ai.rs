//! Pictures for chapters 0 to 3: what AI is, data as numbers, learning, the simplest models.
//! Each draws the scenes of one lesson (`s.n`) and its "try it" (`s.hands`), where every number
//! shown is worked out from the hand's values.

use super::calc;
use super::stage::*;
use crate::lang::{mark, tr, trf};

// ---- 0 what AI is ----

/// Sizes in centimetres and whether each is an apple.
pub const FRUIT: [(f32, bool); 10] = [(2.0, false), (2.3, false), (2.6, false), (3.1, false), (3.4, false), (5.8, true), (6.4, true), (7.0, true), (7.5, true), (8.1, true)];

fn fruit(s: &mut Stage, x: f32, y: f32, size: f32, apple: bool, a: f32) {
    let r = size * 3.0;
    s.dot(x, y, r, dim(if apple { TEAL } else { PINK }, a));
    s.line((x, y - r), (x + 3.0, y - r - 7.0), 2.0, dim(GOLD, a));
}

pub fn rules(s: &mut Stage) {
    if s.hands || s.n == 1 {
        // Fruit along a ruler of sizes and the rule that splits them.
        let cut = if s.hands { s.slider(0, 1, &tr("Apple from this size"), &format!("{} cm", n1(1.0 + s.v[0] * 8.0)), 0.0, 1.0) * 8.0 + 1.0 } else { lerp(1.4, 4.6, s.on(3.0, 2.0)) };
        let at = |v: f32| 50.0 + (v - 1.0) / 8.0 * 540.0;
        s.line((40.0, 190.0), (600.0, 190.0), 1.4, white(0.3));
        for cm in 1..=9 {
            s.line((at(cm as f32), 186.0), (at(cm as f32), 194.0), 1.2, white(0.3));
            s.mono(at(cm as f32), 206.0, 40.0, &cm.to_string(), 11.0, c(MUTED));
        }
        let mut right = 0;
        for (i, (v, apple)) in FRUIT.iter().enumerate() {
            let a = s.on(0.15 * i as f32, 0.4);
            fruit(s, at(*v), 150.0, *v, *apple, a);
            let ok = (*v >= cut) == *apple;
            right += ok as usize;
            s.tick(at(*v), 232.0, ok, a * s.on(2.6, 0.5));
        }
        s.line((at(cut), 70.0), (at(cut), 200.0), 2.4, c(GOLD));
        s.chip((at(cut)).clamp(90.0, 550.0), 52.0, 150.0, &tr("the rule"), GOLD, 1.0);
        s.result = trf("{} of {} right", &[&right, &FRUIT.len()]);
        return;
    }
    if s.n == 0 {
        s.person(80.0, 150.0, 46.0, TEAL, 1.0);
        let a = s.on(0.8, 0.8);
        s.card(180.0, 95.0, 250.0, 110.0, TEAL, a);
        s.txt(305.0, 125.0, 230.0, &tr("if size > 5 cm: apple"), 15.0, dim(INK, a));
        s.txt(305.0, 170.0, 230.0, &tr("otherwise: cherry"), 15.0, dim(INK, a));
        s.arrow((118.0, 150.0), (174.0, 150.0), s.on(0.4, 0.6), 2.0, white(0.6));
        s.arrow((436.0, 150.0), (500.0, 150.0), s.on(2.0, 0.6), 2.0, white(0.6));
        let k = s.turn(4.0) < 0.5;
        fruit(s, 555.0, 150.0, if k { 7.0 } else { 3.0 }, k, s.on(2.4, 0.5));
        s.txt(555.0, 205.0, 120.0, &if k { tr("apple") } else { tr("cherry") }, 14.0, dim(INK, s.on(2.4, 0.5)));
        return;
    }
    // What it is good at, and what it is not.
    let yes = [mark("finds patterns"), mark("works fast"), mark("never gets tired")];
    let no = [mark("has no feelings"), mark("wants nothing"), mark("can be wrong")];
    for (i, w) in yes.iter().enumerate() {
        let a = s.on(0.3 + 0.5 * i as f32, 0.5);
        s.card(60.0, 60.0 + i as f32 * 66.0, 240.0, 50.0, TEAL, a);
        s.tick(86.0, 85.0 + i as f32 * 66.0, true, a);
        s.left(106.0, 85.0 + i as f32 * 66.0, 184.0, &tr(w), 15.0, dim(INK, a));
    }
    for (i, w) in no.iter().enumerate() {
        let a = s.on(2.0 + 0.5 * i as f32, 0.5);
        s.card(340.0, 60.0 + i as f32 * 66.0, 240.0, 50.0, PINK, a);
        s.tick(366.0, 85.0 + i as f32 * 66.0, false, a);
        s.left(386.0, 85.0 + i as f32 * 66.0, 184.0, &tr(w), 15.0, dim(INK, a));
    }
}

/// Bytes each parameter takes, by choice.
const WIDTHS: [(&str, f32); 4] = [("4 bit", 0.5), ("8 bit", 1.0), ("16 bit", 2.0), ("32 bit", 4.0)];

pub fn model_file(s: &mut Stage) {
    if s.hands {
        let b = s.slider(0, 2, &tr("Parameters (billions)"), &n1(s.v[0]), 0.5, 70.0);
        let i = s.pick(1, 2, &tr("Space for each"), WIDTHS[(s.v[1].round() as usize).min(3)].0, 3);
        let gb = b * WIDTHS[i].1;
        s.txt(320.0, 40.0, 560.0, &format!("{} × {} B = {} GB", n1(b), n1(WIDTHS[i].1), n1(gb)), 22.0, c(GOLD));
        // 280 GB fills the shelf: one block per 5 GB.
        let blocks = (gb / 5.0).ceil() as usize;
        for j in 0..56 {
            let (x, y) = (98.0 + (j % 14) as f32 * 32.0, 90.0 + (j / 14) as f32 * 38.0);
            s.fill(x, y, 28.0, 32.0, 4.0, if j < blocks { c(TEAL).with_alpha(0.85) } else { white(0.06) });
        }
        s.txt(320.0, 264.0, 400.0, &tr("one block = 5 GB"), 13.0, c(MUTED));
        s.result = trf("The file is about {} GB", &[&n1(gb)]);
        return;
    }
    if s.n == 0 {
        let a = s.on(0.0, 0.6);
        s.card(60.0, 60.0, 150.0, 180.0, BLUE, a);
        s.txt(135.0, 150.0, 130.0, "model.gguf", 15.0, dim(INK, a));
        for i in 0..60u32 {
            let k = s.on(0.8 + 0.03 * i as f32, 0.7);
            let (x, y) = (270.0 + (i % 6) as f32 * 58.0, 55.0 + (i / 6) as f32 * 21.0);
            let v = hash01(i, 3) * 2.0 - 1.0;
            let q = (lerp(210.0, x, k), lerp(150.0, y, k));
            if k > 0.95 {
                s.mono(q.0, q.1, 54.0, &n2(v), 12.0, dim(if v < 0.0 { ORANGE } else { TEAL }, 0.95));
            } else if k > 0.0 {
                s.dot(q.0, q.1, 2.0, dim(TEAL, k));
            }
        }
        return;
    }
    if s.n == 1 {
        // Areas on one scale: 1 million, 1 billion (drawn as side lengths of 10 and 316).
        let rows = [(mark("a small one"), "10 M", 0.01f32), (mark("a phone model"), "3 B", 3.0), (mark("a big one"), "70 B", 70.0)];
        for (i, (w, num, b)) in rows.iter().enumerate() {
            let a = s.on(0.3 + i as f32 * 0.9, 0.7);
            let r = (b / 70.0).sqrt() * 92.0;
            let x = [90.0, 250.0, 480.0][i];
            s.dot(x, 140.0, r.max(1.4) * a, dim(HUES[i], 0.85));
            s.mono(x, 262.0, 150.0, num, 18.0, dim(INK, a));
            s.txt(x, 284.0, 150.0, &tr(w), 13.0, dim(MUTED, a));
        }
        return;
    }
    s.page(40.0, 90.0, 110.0, 120.0, BLUE, s.on(0.0, 0.5));
    s.laptop(330.0, 190.0, 170.0, TEAL, s.on(0.5, 0.6));
    for i in 0..6 {
        let k = (s.turn(2.4) + i as f32 / 6.0).fract();
        s.dot(lerp(156.0, 240.0, k), 150.0 + 14.0 * (i as f32 - 2.5) * (1.0 - k), 3.0, dim(GOLD, s.on(1.0, 0.5)));
        s.dot(lerp(420.0, 500.0, k), 150.0, 3.0, dim(ORANGE, s.on(1.8, 0.5)));
    }
    s.mono(330.0, 140.0, 150.0, "× + × +", 20.0, dim(INK, s.on(1.0, 0.5)));
    s.chip(560.0, 150.0, 110.0, &tr("answer"), ORANGE, s.on(2.2, 0.5));
}

fn knob(s: &mut Stage, x: f32, y: f32, r: f32, v: f32, name: &str, col: u32) {
    s.ring(x, y, r, 3.0, c(col).with_alpha(0.35));
    let a = (-0.75 + 1.5 * v.clamp(0.0, 1.0)) * std::f32::consts::PI;
    s.line((x, y), (x + a.sin() * r * 0.8, y - a.cos() * r * 0.8), 4.0, c(col));
    s.dot(x, y, r * 0.18, c(INK));
    s.txt(x, y + r + 16.0, 110.0, name, 14.0, c(INK));
}

pub fn knobs(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        for i in 0..70u32 {
            let (x, y) = (50.0 + (i % 14) as f32 * 41.5, 45.0 + (i / 14) as f32 * 52.0);
            let v = 0.5 + 0.5 * wave(s.t, 6.0 + 4.0 * hash01(i, 1), hash01(i, 2));
            let a = s.on(0.02 * i as f32, 0.4);
            s.ring(x, y, 13.0, 1.6, dim(HUES[i as usize % 6], 0.6 * a));
            let g = (-0.75 + 1.5 * v) * std::f32::consts::PI;
            s.line((x, y), (x + g.sin() * 10.0, y - g.cos() * 10.0), 2.0, dim(INK, a));
        }
        return;
    }
    // y = w·x + b with x = 3; the aim is 10.
    let (w, b) = if s.hands {
        (s.slider(0, 2, &tr("Knob w"), &n1(s.v[0]), 0.0, 5.0), s.slider(1, 2, &tr("Knob b"), &n1(s.v[1]), 0.0, 5.0))
    } else if s.n == 0 {
        (2.0, 1.0)
    } else {
        // Real gradient steps on (w·3 + b − 10)², one every 0.6 s.
        let (mut w, mut b) = (0.5f32, 0.5f32);
        for _ in 0..((s.t / 0.6) as usize).min(14) {
            let e = w * 3.0 + b - 10.0;
            w -= 0.025 * 2.0 * e * 3.0 * 0.5;
            b -= 0.025 * 2.0 * e * 0.5;
        }
        (w, b)
    };
    let y = w * 3.0 + b;
    s.chip(70.0, 140.0, 90.0, "x = 3", TEAL, 1.0);
    s.arrow((120.0, 140.0), (172.0, 140.0), s.on(0.3, 0.5), 2.0, white(0.6));
    knob(s, 225.0, 140.0, 42.0, w / 5.0, &format!("w = {}", n1(w)), ORANGE);
    s.arrow((278.0, 140.0), (318.0, 140.0), s.on(0.8, 0.5), 2.0, white(0.6));
    knob(s, 370.0, 140.0, 42.0, b / 5.0, &format!("b = {}", n1(b)), BLUE);
    s.arrow((424.0, 140.0), (470.0, 140.0), s.on(1.3, 0.5), 2.0, white(0.6));
    let near = (y - 10.0).abs() < 0.15;
    s.card(480.0, 105.0, 120.0, 70.0, if near { TEAL } else { PINK }, 1.0);
    s.mono(540.0, 140.0, 110.0, &n1(y), 26.0, c(INK));
    s.txt(320.0, 40.0, 500.0, &format!("{} × 3 + {} = {}", n1(w), n1(b), n1(y)), 20.0, c(GOLD));
    if s.n > 0 {
        s.txt(540.0, 200.0, 140.0, &trf("aim: {}", &[&10]), 14.0, c(MUTED));
    }
    s.result = if near { tr("Hit! Many pairs of knobs work.") } else { trf("Off by {}", &[&n1((y - 10.0).abs())]) };
}

// ---- 1 data ----

/// Flats: size in m², rooms, price in thousands.
pub const FLATS: [(f32, f32, f32); 6] = [(35.0, 1.0, 120.0), (48.0, 2.0, 150.0), (60.0, 2.0, 190.0), (72.0, 3.0, 215.0), (90.0, 4.0, 280.0), (110.0, 4.0, 330.0)];

pub fn table(s: &mut Stage) {
    let row = if s.hands {
        let i = s.v[0].round().clamp(0.0, 5.0) as usize;
        s.pick(0, 1, &tr("Row"), &(i + 1).to_string(), 5)
    } else {
        (s.t / 1.2) as usize % 6
    };
    let heads = [mark("size m²"), mark("rooms"), mark("price")];
    for (j, h) in heads.iter().enumerate() {
        let hot = s.n == 1 && !s.hands;
        s.txt(80.0 + j as f32 * 84.0, 36.0, 80.0, &tr(h), 13.5, c(if j == 2 { ORANGE } else if hot { TEAL } else { MUTED }));
    }
    for (i, f) in FLATS.iter().enumerate() {
        let a = s.on(0.15 * i as f32, 0.4);
        let on = i == row && (s.hands || s.n != 1);
        for (j, v) in [f.0, f.1, f.2].iter().enumerate() {
            let col = if j == 2 { ORANGE } else { TEAL };
            s.cell(38.0 + j as f32 * 84.0, 56.0 + i as f32 * 36.0, 84.0, 34.0, &n0(*v), if on || s.n == 1 { col } else { MUTED }, a);
        }
        if on {
            s.frame(36.0, 54.0 + i as f32 * 36.0, 254.0, 34.0, 5.0, c(GOLD));
        }
    }
    if s.n == 2 || s.hands {
        let (x, y, w, h) = (360.0, 40.0, 240.0, 210.0);
        s.axes(x, y, w, h);
        for (i, f) in FLATS.iter().enumerate() {
            let a = s.on(0.6 + 0.25 * i as f32, 0.5);
            let q = (x + f.0 / 120.0 * w, y + h - f.2 / 360.0 * h);
            s.dot(q.0, q.1, if i == row { 9.0 } else { 6.0 }, dim(if i == row { GOLD } else { TEAL }, a));
        }
        s.txt(x + w / 2.0, 270.0, 200.0, &tr("size m²"), 13.0, c(MUTED));
        s.txt(x + 30.0, 26.0, 100.0, &tr("price"), 13.0, c(ORANGE));
    } else if s.n == 0 {
        for (i, w) in [mark("one row"), mark("one example")].iter().enumerate() {
            s.txt(470.0, 130.0 + i as f32 * 34.0, 260.0, &tr(w), 20.0 - 4.0 * i as f32, dim(if i == 0 { GOLD } else { MUTED }, s.on(1.2 + 0.6 * i as f32, 0.5)));
        }
    } else {
        s.txt(470.0, 110.0, 260.0, &tr("features: what we know"), 17.0, dim(TEAL, s.on(0.8, 0.5)));
        s.txt(470.0, 180.0, 260.0, &tr("target: what we guess"), 17.0, dim(ORANGE, s.on(2.4, 0.5)));
    }
    let f = FLATS[row];
    s.result = trf("{} m², {} rooms: {} thousand", &[&n0(f.0), &n0(f.1), &n0(f.2)]);
}

pub fn digit(i: usize) -> Vec<f32> {
    crate::mnist16::DIGITS[i % 32].iter().map(|v| *v as f32 / 255.0).collect()
}

pub fn pixels(s: &mut Stage) {
    if s.hands || s.n == 2 {
        let mut rgb = [240.0f32, 140.0, 60.0];
        if s.hands {
            let names = [mark("Red"), mark("Green"), mark("Blue")];
            for i in 0..3 {
                rgb[i] = s.slider(i, 3, &tr(names[i]), &n0(s.v[i]), 0.0, 255.0).round();
            }
        }
        let cols = [0xff4040u32, 0x40d060, 0x4d8dff];
        for i in 0..3 {
            let a = s.on(0.3 + 0.6 * i as f32, 0.5);
            let y = 70.0 + i as f32 * 62.0;
            s.fill(60.0, y, 200.0, 34.0, 6.0, white(0.07));
            s.fill(60.0, y, (200.0 * rgb[i] / 255.0 * a).max(1.0), 34.0, 6.0, c(cols[i]));
            s.mono(292.0, y + 17.0, 50.0, &n0(rgb[i]), 16.0, dim(INK, a));
            s.arrow((324.0, y + 17.0), (396.0, 150.0), s.on(1.8, 0.6), 1.6, white(0.35));
        }
        let col = modeldive_ui::Color::rgb(rgb[0] as u8, rgb[1] as u8, rgb[2] as u8);
        s.fill(410.0, 70.0, 160.0, 160.0, 14.0, col.with_alpha(s.on(2.2, 0.6)));
        s.frame(410.0, 70.0, 160.0, 160.0, 14.0, white(0.2));
        s.result = format!("({}, {}, {}) = #{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2], rgb[0] as u8, rgb[1] as u8, rgb[2] as u8);
        return;
    }
    let d = digit(18);
    if s.n == 0 {
        // The digit, then a closer and closer look.
        let k = s.on(1.5, 2.5);
        let cell = lerp(7.0, 17.0, k);
        s.heat(320.0 - 8.0 * cell, 150.0 - 8.0 * cell, cell, 16, &d, INK);
        return;
    }
    s.heat(40.0, 40.0, 13.5, 16, &d, INK);
    let (cx, cy) = (5usize, 3usize);
    s.frame(40.0 + cx as f32 * 13.5, 40.0 + cy as f32 * 13.5, 81.0, 81.0, 3.0, c(GOLD));
    s.dashed((121.0 + cx as f32 * 13.5, 40.0 + cy as f32 * 13.5), (340.0, 45.0), dim(GOLD, 0.6));
    s.dashed((121.0 + cx as f32 * 13.5, 121.0 + cy as f32 * 13.5), (340.0, 255.0), dim(GOLD, 0.6));
    for j in 0..36 {
        let v = d[(cy + j / 6) * 16 + cx + j % 6];
        let a = s.on(0.5 + 0.05 * j as f32, 0.4);
        let (x, y) = (342.0 + (j % 6) as f32 * 42.0, 46.0 + (j / 6) as f32 * 35.0);
        s.fill(x, y, 40.0, 33.0, 3.0, white(v * 0.9 * a + 0.03));
        s.mono(x + 20.0, y + 16.5, 38.0, &n0(v * 255.0), 13.0, dim(if v > 0.55 { 0x101010 } else { INK }, a));
    }
}

pub fn sound(s: &mut Stage) {
    let (f, m) = if s.hands {
        (s.slider(0, 2, &tr("Waves shown"), &n1(s.v[0]), 1.0, 8.0), s.slider(1, 2, &tr("Measurements"), &n0(s.v[1]), 6.0, 64.0).round())
    } else {
        (3.0, 28.0)
    };
    let y = |u: f32, f: f32| 0.5 + 0.42 * (u * f * std::f32::consts::TAU).sin();
    if s.n == 2 && !s.hands {
        for (i, (f, w, col)) in [(9.0, mark("high note"), TEAL), (3.0, mark("low note"), ORANGE)].iter().enumerate() {
            let y0 = 40.0 + i as f32 * 125.0;
            let shift = s.turn(3.0);
            let p = s.plot(150.0, y0, 450.0, 95.0, |u| y(u + shift / f, *f));
            s.poly(&p, 2.6, c(*col));
            s.txt(80.0, y0 + 48.0, 120.0, &tr(w), 15.0, c(*col));
        }
        return;
    }
    let p = s.plot(40.0, 50.0, 560.0, 200.0, |u| y(u, f));
    s.line((40.0, 150.0), (600.0, 150.0), 1.0, white(0.2));
    let k = s.on(0.0, 2.0);
    s.grow(&p, k, 2.4, dim(TEAL, if s.n > 0 { 0.45 } else { 1.0 }));
    if s.n > 0 {
        let m = m as usize;
        for i in 0..m {
            let u = i as f32 / (m - 1) as f32;
            let a = s.on(1.0 + 2.5 * u, 0.3);
            let q = (40.0 + u * 560.0, 250.0 - y(u, f) * 200.0);
            s.line((q.0, 150.0), q, 1.4, dim(GOLD, 0.6 * a));
            s.dot(q.0, q.1, 3.6, dim(GOLD, a));
        }
        if !s.hands {
            for i in 0..8 {
                let u = i as f32 / (m - 1) as f32;
                s.mono(80.0 + i as f32 * 68.0, 276.0, 64.0, &n2(y(u, f) * 2.0 - 1.0), 13.0, dim(GOLD, s.on(1.5 + 0.2 * i as f32, 0.3)));
            }
        }
        // Fewer than two measurements a wave cannot follow it.
        s.result = if (m as f32) < 2.0 * f { tr("Too few: the wave is lost") } else { trf("{} numbers for {} waves", &[&m, &n1(f)]) };
    } else {
        for i in 0..5 {
            let q = s.turn(3.0) + i as f32 * 0.2;
            s.ring(40.0, 150.0, 10.0 + 60.0 * q.fract(), 1.4, dim(TEAL, 0.4 * (1.0 - q.fract())));
        }
    }
}

const SIGNS: [&str; 12] = ["A", "B", "a", "z", "7", "?", "é", "ض", "ن", "Я", "愛", "あ"];

pub fn letters(s: &mut Stage) {
    if s.hands {
        let i = s.v[0].round().clamp(0.0, 11.0) as usize;
        let i = s.pick(0, 1, &tr("Letter"), SIGNS[i], 11);
        let code = SIGNS[i].chars().next().map_or(0, |c| c as u32);
        s.card(110.0, 60.0, 170.0, 170.0, TEAL, 1.0);
        s.txt(195.0, 145.0, 150.0, SIGNS[i], 84.0, c(INK));
        s.arrow((300.0, 145.0), (360.0, 145.0), 1.0, 2.4, white(0.6));
        s.mono(465.0, 145.0, 200.0, &code.to_string(), 40.0, c(GOLD));
        s.result = format!("{} = {}", SIGNS[i], code);
        return;
    }
    let row: &[&str] = match s.n {
        0 => &["H", "e", "l", "l", "o"],
        1 => &["A", "ض", "Я", "愛", "7"],
        _ => &["c", "a", "t"],
    };
    let n = row.len() as f32;
    let step = 110.0;
    for (i, ch) in row.iter().enumerate() {
        let x = 320.0 + (i as f32 - (n - 1.0) / 2.0) * step;
        let a = s.on(0.25 * i as f32, 0.4);
        s.card(x - 40.0, 50.0, 80.0, 80.0, HUES[i % 6], a);
        s.txt(x, 90.0, 74.0, ch, 40.0, dim(INK, a));
        let b = s.on(1.0 + 0.3 * i as f32, 0.5);
        s.arrow((x, 138.0), (x, 172.0), b, 1.8, white(0.5));
        s.mono(x, 195.0, 100.0, &ch.chars().next().map_or(0, |c| c as u32).to_string(), 21.0, dim(GOLD, b));
    }
    if s.n == 2 {
        s.txt(320.0, 250.0, 560.0, &tr("99, 97, 116: nothing furry here yet"), 16.0, dim(MUTED, s.on(2.6, 0.6)));
    }
}

// ---- 2 learning ----

/// Points near y = 0.2 + 0.6 x, in chart units.
pub const DOTS: [(f32, f32); 8] = [(0.06, 0.27), (0.18, 0.26), (0.3, 0.43), (0.42, 0.41), (0.55, 0.58), (0.68, 0.57), (0.8, 0.73), (0.93, 0.72)];

pub fn learn_loop(s: &mut Stage) {
    if s.hands {
        let rounds = s.pick(0, 1, &tr("Rounds"), &n0(s.v[0]), 40);
        let (a, b, err) = calc::descend_line(&DOTS, rounds, 0.4);
        chart(s, 60.0, 30.0, 330.0, 230.0, &DOTS, a, b, true);
        let hist: Vec<f32> = (0..=40).map(|k| calc::descend_line(&DOTS, k, 0.4).2).collect();
        s.axes(440.0, 60.0, 160.0, 150.0);
        let p: Vec<(f32, f32)> = hist.iter().enumerate().map(|(i, e)| (440.0 + i as f32 * 4.0, 210.0 - (e / hist[0]).sqrt() * 145.0)).collect();
        s.poly(&p[..=rounds.min(40)], 2.4, c(PINK));
        s.dot(p[rounds].0, p[rounds].1, 5.0, c(PINK));
        s.txt(520.0, 235.0, 160.0, &tr("error"), 14.0, c(PINK));
        s.result = trf("Error after {} rounds: {}", &[&rounds, &format!("{err:.4}")]);
        return;
    }
    let (cx, cy, r) = (320.0, 150.0, 95.0);
    let words = [(mark("guess"), TEAL), (mark("check"), PINK), (mark("correct"), GOLD)];
    for i in 0..3 {
        let a0 = -std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::TAU / 3.0;
        let arc: Vec<(f32, f32)> = (0..=20).map(|k| a0 + 0.42 + k as f32 / 20.0 * 1.25).map(|g| (cx + r * 1.7 * g.cos(), cy + r * g.sin())).collect();
        s.poly(&arc, 2.0, white(0.25));
        if let [.., p, q] = arc[..] {
            s.arrow(p, q, 1.0, 2.0, white(0.35));
        }
        let hot = i <= s.n;
        let (x, y) = (cx + r * 1.7 * a0.cos(), cy + r * a0.sin());
        let a = if hot { 1.0 } else { 0.35 };
        s.fill(x - 66.0, y - 22.0, 132.0, 44.0, 22.0, c(PANEL));
        s.card(x - 66.0, y - 22.0, 132.0, 44.0, words[i].1, if i == s.n { 0.7 + 0.6 * s.beat(1.6) } else { a });
        s.txt(x, y, 120.0, &tr(words[i].0), 17.0, dim(INK, a));
    }
    let shown = [("7", TEAL), ("7 − 10 = −3", PINK), ("7 → 8.5", GOLD)];
    s.mono(cx, cy + 8.0, 170.0, shown[s.n.min(2)].0, 22.0, dim(shown[s.n.min(2)].1, s.on(1.0, 0.6)));
}

/// Points and a line y = a + b·x in a chart box; `gaps` draws each error.
#[allow(clippy::too_many_arguments)]
fn chart(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, pts: &[(f32, f32)], a: f32, b: f32, gaps: bool) {
    s.axes(x, y, w, h);
    let at = |u: f32, v: f32| (x + u * w, y + h - v.clamp(0.0, 1.0) * h);
    if gaps {
        for (u, v) in pts {
            s.line(at(*u, *v), at(*u, a + b * u), 1.6, c(PINK).with_alpha(0.7));
        }
    }
    let line: Vec<(f32, f32)> = (0..=40).map(|i| i as f32 / 40.0).filter(|u| (0.0..=1.0).contains(&(a + b * u))).map(|u| at(u, a + b * u)).collect();
    s.poly(&line, 2.6, c(GOLD));
    for (u, v) in pts {
        let q = at(*u, *v);
        s.dot(q.0, q.1, 5.5, c(TEAL));
    }
}

pub fn splits(s: &mut Stage) {
    let (tr_, va) = if s.hands {
        let t = s.slider(0, 2, &tr("Training"), &format!("{}%", n0(s.v[0])), 40.0, 90.0).round();
        let v = s.slider(1, 2, &tr("Validation"), &format!("{}%", n0(s.v[1].min(100.0 - t))), 0.0, 30.0).round().min(100.0 - t);
        (t, v)
    } else {
        (70.0, 15.0)
    };
    let te = 100.0 - tr_ - va;
    let k = s.on(if s.n == 0 { 1.0 } else { 0.0 }, 1.2);
    let names = [(mark("training"), TEAL, tr_), (mark("validation"), GOLD, va), (mark("test"), PINK, te)];
    // 100 cards, each ten examples, sliding into three piles.
    let mut i = 0;
    for (g, (_, col, share)) in names.iter().enumerate() {
        for j in 0..*share as usize {
            let from = (95.0 + (i % 20) as f32 * 23.0, 70.0 + (i / 20) as f32 * 30.0);
            let cols = 10;
            let to = ([40.0, 296.0, 462.0][g] + (j % cols.min(if g == 0 { 10 } else { 6 })) as f32 * 22.0, 50.0 + (j / if g == 0 { 10 } else { 6 }) as f32 * 19.0);
            let hot = s.hands || s.n == 0 || (s.n == 1 && g < 2) || (s.n == 2 && g == 2);
            s.fill(lerp(from.0, to.0, k), lerp(from.1, to.1, k), 18.0, 14.0, 3.0, dim(*col, if hot { 0.9 } else { 0.25 }));
            i += 1;
        }
    }
    for (g, (w, col, share)) in names.iter().enumerate() {
        let x = [150.0, 362.0, 528.0][g];
        s.txt(x, 254.0, 150.0, &tr(w), 15.0, dim(*col, k));
        s.mono(x, 277.0, 120.0, &n0(share * 10.0), 16.0, dim(INK, k));
    }
    if s.n == 2 && !s.hands {
        s.frame(452.0, 38.0, 152.0, 196.0, 10.0, dim(PINK, 0.5 + 0.5 * s.beat(2.0)));
    }
    s.result = trf("Learn from {}, tune on {}, test on {}", &[&n0(tr_ * 10.0), &n0(va * 10.0), &n0(te * 10.0)]);
}

pub fn overfit(s: &mut Stage) {
    let deg = if s.hands { 1 + s.pick(0, 1, &tr("Flexibility"), &n0(s.v[0] + 1.0), 8) } else { [1, 9, 9][s.n.min(2)] };
    let (train, val) = (calc::wavy(0), calc::wavy(1));
    let w = calc::poly_fit(&train, deg);
    let (et, ev) = (calc::rms(&train, &w), calc::rms(&val, &w));
    let (x, y, cw, ch) = (50.0, 30.0, 400.0, 230.0);
    s.axes(x, y, cw, ch);
    let p: Vec<(f32, f32)> = (0..=160).map(|i| i as f32 / 160.0).map(|u| (x + u * cw, y + ch - calc::poly_at(&w, u).clamp(-0.02, 1.02) * ch)).collect();
    s.grow(&p, s.on(0.6, 2.0), 2.6, c(GOLD));
    for q in &train {
        s.dot(x + q.0 * cw, y + ch - q.1 * ch, 5.5, c(TEAL));
    }
    if s.n == 2 || s.hands {
        for (i, q) in val.iter().enumerate() {
            let a = s.on(1.5 + 0.1 * i as f32, 0.4);
            s.ring(x + q.0 * cw, y + ch - q.1 * ch, 5.5, 2.0, dim(PINK, a));
        }
        for (i, (word, e, col)) in [(mark("training"), et, TEAL), (mark("new points"), ev, PINK)].iter().enumerate() {
            let bx = 500.0 + i as f32 * 70.0;
            let h = (e / 0.3).clamp(0.02, 1.0) * 170.0 * s.on(1.0, 0.8);
            s.fill(bx, 230.0 - h, 40.0, h, 4.0, c(*col));
            s.mono(bx + 20.0, 218.0 - h, 66.0, &n2(*e), 13.0, c(INK));
            s.txt(bx + 20.0, 252.0, 68.0, &tr(word), 12.5, c(*col));
        }
        s.line((490.0, 230.0), (620.0, 230.0), 1.0, white(0.2));
    } else {
        s.txt(545.0, 150.0, 150.0, &if s.n == 0 { tr("too simple") } else { tr("too flexible") }, 17.0, dim(GOLD, s.on(2.2, 0.6)));
    }
    s.result = trf("Error on training points {}, on new points {}", &[&n2(et), &n2(ev)]);
}

// ---- 3 the simplest models ----

pub fn line_fit(s: &mut Stage) {
    let best = calc::least_squares(&DOTS);
    let (a, b) = if s.hands {
        (s.slider(0, 2, &tr("Height"), &n2(s.v[0]), 0.0, 0.8), s.slider(1, 2, &tr("Slope"), &n2(s.v[1]), -0.5, 1.2))
    } else if s.n == 0 {
        (best.0, best.1)
    } else {
        (lerp(0.6, best.0, s.on(1.0, 2.0)), lerp(0.0, best.1, s.on(1.0, 2.0)))
    };
    let (x, y, w, h) = (90.0, 25.0, 460.0, 225.0);
    chart(s, x, y, w, h, &DOTS, a, b, s.n > 0);
    s.txt(x + w / 2.0, 270.0, 200.0, &tr("size"), 14.0, c(MUTED));
    s.txt(50.0, 40.0, 76.0, &tr("price"), 14.0, c(MUTED));
    if s.n == 2 && !s.hands {
        let u = 0.62;
        let v = a + b * u;
        let k = s.on(3.0, 1.0);
        s.arrow((x + u * w, y + h), (x + u * w, y + h - v * h), k, 2.4, c(ORANGE));
        s.arrow((x + u * w, y + h - v * h), (x, y + h - v * h), s.on(4.0, 0.9), 2.4, c(ORANGE));
    }
    let (e, e0) = (calc::mse(&DOTS, a, b), calc::mse(&DOTS, best.0, best.1));
    s.result = trf("Your error {} · the best possible {}", &[&format!("{:.4}", e), &format!("{e0:.4}")]);
}

/// Two kinds of points for the border, the neighbours and the class pictures.
pub fn kinds() -> Vec<(f32, f32, usize)> {
    (0..24u32)
        .map(|i| {
            let g = (i % 2) as usize;
            let (cx, cy) = [(0.32, 0.62), (0.68, 0.38)][g];
            (cx + (hash01(i, 11) - 0.5) * 0.46, cy + (hash01(i, 12) - 0.5) * 0.56, g)
        })
        .collect()
}

pub fn classify(s: &mut Stage) {
    let (turn, shift) = if s.hands {
        (s.slider(0, 2, &tr("Turn"), &n2(s.v[0]), 0.0, 1.0), s.slider(1, 2, &tr("Move"), &n2(s.v[1]), 0.0, 1.0))
    } else {
        (lerp(0.1, 0.8, s.on(1.0, 2.0)), 0.5)
    };
    let (x, y, w, h) = (90.0, 20.0, 460.0, 260.0);
    // The border: n·p = d, n turning over half a circle.
    let g = (turn - 0.5) * std::f32::consts::PI;
    let (nx, ny) = (g.cos(), g.sin());
    let d = 0.5 * nx + 0.5 * ny + (shift - 0.5) * 0.9;
    let pts = kinds();
    let mut right = 0;
    s.frame(x, y, w, h, 8.0, white(0.12));
    let show = s.n > 0 || s.hands;
    for (i, (u, v, k)) in pts.iter().enumerate() {
        let a = s.on(0.05 * i as f32, 0.4);
        let side = u * nx + v * ny - d;
        let ok = (side > 0.0) == (*k == 1);
        right += ok as usize;
        let q = (x + u * w, y + (1.0 - v) * h);
        s.dot(q.0, q.1, 6.5, dim(HUES[*k], a));
        if show && !ok {
            s.ring(q.0, q.1, 11.0, 1.8, dim(PINK, a));
        }
        if s.n == 2 && !s.hands && side.abs() < 0.09 {
            s.ring(q.0, q.1, 11.0 + 3.0 * s.beat(1.4), 1.6, c(GOLD));
        }
    }
    if show {
        // Where the border crosses the box, in unit coordinates.
        let mut ends = Vec::new();
        for i in 0..=400 {
            let k = -1.2 + 2.4 * i as f32 / 400.0;
            let (u, v) = (nx * d - ny * k, ny * d + nx * k);
            if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                ends.push((x + u * w, y + (1.0 - v) * h));
            }
        }
        if let (Some(a), Some(b)) = (ends.first(), ends.last()) {
            s.line(*a, *b, 2.8, c(GOLD));
        }
    }
    s.result = trf("{} of {} right", &[&right.max(pts.len() - right), &pts.len()]);
}

pub fn neighbours(s: &mut Stage) {
    let k = if s.hands { 1 + 2 * s.pick(2, 1, &tr("Neighbours"), &n0(1.0 + 2.0 * s.v[2].min(5.0).round()), 5) } else { 5 };
    let (x, y, w, h) = (90.0, 20.0, 460.0, 260.0);
    s.frame(x, y, w, h, 8.0, white(0.12));
    let me = if s.hands { (s.v[0].clamp(100.0, 540.0), s.v[1].clamp(30.0, 270.0)) } else { (330.0, 130.0) };
    let mut pts: Vec<(f32, f32, usize, f32)> = kinds().iter().map(|(u, v, g)| (x + u * w, y + (1.0 - v) * h, *g, 0.0)).collect();
    for p in &mut pts {
        p.3 = ((p.0 - me.0).powi(2) + (p.1 - me.1).powi(2)).sqrt();
    }
    pts.sort_by(|a, b| a.3.total_cmp(&b.3));
    let votes = pts.iter().take(k).filter(|p| p.2 == 1).count();
    let show = s.n > 0 || s.hands;
    let a = if s.n == 1 { s.on(0.8, 1.0) } else { 1.0 };
    if show {
        for p in pts.iter().take(k) {
            s.line(me, (lerp(me.0, p.0, a), lerp(me.1, p.1, a)), 2.0, dim(HUES[p.2], 0.75));
        }
    }
    for p in &pts {
        s.dot(p.0, p.1, 6.5, c(HUES[p.2]));
    }
    let win = usize::from(votes * 2 > k);
    if s.hands {
        s.drag(0, (100.0, 30.0), (540.0, 270.0), HUES[win]);
    } else {
        s.dot(me.0, me.1, 9.0, c(if show && a > 0.95 { HUES[win] } else { INK }));
        s.ring(me.0, me.1, 14.0 + 3.0 * s.beat(1.5), 1.6, c(GOLD));
        if !show {
            s.txt(me.0, me.1 - 30.0, 60.0, "?", 22.0, c(GOLD));
        }
    }
    s.result = trf("{} say {}, {} say {}", &[&(k - votes), &tr("green"), &votes, &tr("orange")]);
}

pub fn tree(s: &mut Stage) {
    let (temp, rain) = if s.hands {
        (s.slider(0, 2, &tr("Temperature"), &format!("{} °C", n0(s.v[0])), 0.0, 40.0), s.slider(1, 2, &tr("Chance of rain"), &format!("{}%", n0(s.v[1])), 0.0, 100.0))
    } else {
        (24.0, 30.0)
    };
    if s.n == 2 && !s.hands {
        // A forest: small trees voting.
        for i in 0..5 {
            let (x, a) = (80.0 + i as f32 * 120.0, s.on(0.3 * i as f32, 0.5));
            let up = i != 3;
            for (p, q) in [((0.0, 60.0), (-26.0, 100.0)), ((0.0, 60.0), (26.0, 100.0)), ((-26.0, 100.0), (-38.0, 140.0)), ((-26.0, 100.0), (-12.0, 140.0))] {
                s.line((x + p.0, p.1), (x + q.0, q.1), 2.0, dim(MUTED, a));
                s.dot(x + q.0, q.1, 6.0, dim(BLUE, a));
            }
            s.dot(x, 60.0, 8.0, dim(BLUE, a));
            s.tick(x, 178.0, up, s.on(1.8 + 0.25 * i as f32, 0.4));
        }
        s.chip(320.0, 240.0, 220.0, &trf("{} of {} vote yes", &[&4, &5]), TEAL, s.on(3.4, 0.5));
        return;
    }
    let warm = temp >= 15.0;
    let dry = rain < 50.0;
    let hot = s.n > 0 || s.hands;
    let (q1, q2) = ((320.0, 50.0), (200.0, 145.0));
    let leaf = [(110.0, 245.0), (290.0, 245.0), (460.0, 145.0)];
    let path = |on: bool, a: f32| if hot && on { dim(GOLD, a) } else { white(0.25) };
    let (a, b) = (s.on(0.8, 0.6), s.on(2.0, 0.6));
    s.arrow((q1.0 - 50.0, q1.1 + 24.0), (q2.0 + 30.0, q2.1 - 26.0), a, 2.2, path(warm, 1.0));
    s.arrow((q1.0 + 50.0, q1.1 + 24.0), (leaf[2].0 - 10.0, leaf[2].1 - 24.0), a, 2.2, path(!warm, 1.0));
    s.arrow((q2.0 - 30.0, q2.1 + 24.0), (leaf[0].0 + 10.0, leaf[0].1 - 22.0), b, 2.2, path(warm && dry, 1.0));
    s.arrow((q2.0 + 30.0, q2.1 + 24.0), (leaf[1].0 - 10.0, leaf[1].1 - 22.0), b, 2.2, path(warm && !dry, 1.0));
    for (x, y, yes) in [(225.0, 92.0, true), (425.0, 92.0, false), (120.0, 194.0, true), (280.0, 194.0, false)] {
        s.txt(x, y, 60.0, &if yes { tr("yes") } else { tr("no") }, 13.0, c(MUTED));
    }
    s.card(q1.0 - 100.0, q1.1 - 23.0, 200.0, 46.0, BLUE, 1.0);
    s.txt(q1.0, q1.1, 190.0, &tr("15 °C or warmer?"), 15.0, c(INK));
    s.card(q2.0 - 90.0, q2.1 - 23.0, 180.0, 46.0, BLUE, a);
    s.txt(q2.0, q2.1, 170.0, &tr("rain under 50%?"), 15.0, dim(INK, a));
    let words = [mark("go for a walk"), mark("go to a museum"), mark("stay at home")];
    let pick = if !warm { 2 } else { usize::from(!dry) };
    for i in 0..3 {
        let on = hot && i == pick;
        let k = if i == 2 { a } else { b };
        s.card(leaf[i].0 - 82.0, leaf[i].1 - 21.0, 164.0, 42.0, if on { GOLD } else { TEAL }, k);
        s.txt(leaf[i].0, leaf[i].1, 152.0, &tr(words[i]), 14.0, dim(INK, k));
    }
    s.result = tr(words[pick]);
}

pub fn clusters(s: &mut Stage) {
    let (k, steps) = if s.hands {
        (1 + s.pick(0, 2, &tr("Groups"), &n0(s.v[0] + 1.0), 4), s.pick(1, 2, &tr("Steps"), &n0(s.v[1]), 8))
    } else {
        (3, if s.n == 0 { 0 } else { ((s.t / 1.3) as usize).min(8) })
    };
    let pts = calc::blobs();
    let (centres, own, spread) = calc::k_means(&pts, k, steps);
    let (x, y, w, h) = (90.0, 20.0, 460.0, 260.0);
    s.frame(x, y, w, h, 8.0, white(0.12));
    let show = s.hands || s.n > 0;
    for (i, p) in pts.iter().enumerate() {
        let q = (x + p.0 * w, y + p.1 * h);
        if show {
            let m = centres[own[i]];
            s.line(q, (x + m.0 * w, y + m.1 * h), 0.8, dim(HUES[own[i] % 6], 0.25));
        }
        let a = s.on(0.03 * i as f32, 0.4);
        s.dot(q.0, q.1, 5.0, dim(if show { HUES[own[i] % 6] } else { INK }, 0.9 * a));
    }
    if show {
        for (i, m) in centres.iter().enumerate() {
            let q = (x + m.0 * w, y + m.1 * h);
            s.dot(q.0, q.1, 11.0, c(PANEL));
            s.ring(q.0, q.1, 11.0, 3.0, c(HUES[i % 6]));
            s.dot(q.0, q.1, 3.5, c(HUES[i % 6]));
        }
    }
    s.result = trf("Average distance to the centre: {}", &[&n2(spread)]);
}
