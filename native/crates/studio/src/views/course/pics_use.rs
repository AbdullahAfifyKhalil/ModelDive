//! Pictures for chapters 7 to 13: chat models, pictures and sound, other kinds of AI, measuring,
//! running a model yourself, using it well, and ModelDive.

use super::calc;
use super::pics_ai::digit;
use super::stage::*;
use crate::lang::{mark, tr, trf};

// ---- 7 chat models ----

pub fn pretrain(s: &mut Stage) {
    if s.hands {
        // Trillions of tokens; about 0.75 words each; 250 words a minute, 8 hours a day.
        let t = s.slider(0, 1, &tr("Text read (trillion tokens)"), &n1(s.v[0]), 0.1, 20.0);
        let years = (t as f64 * 1e12 * 0.75 / 250.0 / 60.0 / 8.0 / 365.0) as f32;
        s.person(110.0, 130.0, 70.0, TEAL, 1.0);
        for i in 0..90 {
            let on = (i as f32) < t / 20.0 * 90.0;
            s.fill(230.0 + (i % 18) as f32 * 21.0, 200.0 - (i / 18) as f32 * 34.0, 17.0, 30.0, 2.0, if on { dim(HUES[i % 6], 0.8) } else { white(0.05) });
        }
        s.txt(320.0, 262.0, 580.0, &tr("250 words a minute, 8 hours a day"), 14.0, c(MUTED));
        s.result = trf("A person would need {} years", &[&crate::util::thousands(((years / 1000.0).round() * 1000.0) as u64)]);
        return;
    }
    match s.n {
        0 => {
            for i in 0..3 {
                s.page(30.0 + i as f32 * 62.0, 60.0 + i as f32 * 18.0, 90.0, 110.0, HUES[i], s.on(0.2 * i as f32, 0.4));
            }
            let a = s.on(1.0, 0.5);
            s.card(290.0, 90.0, 320.0, 60.0, TEAL, a);
            let k = s.turn(4.5) > 0.55;
            s.txt(415.0, 120.0, 220.0, &tr("The sun rises in the"), 17.0, dim(INK, a));
            s.chip(562.0, 120.0, 76.0, &if k { tr("east") } else { "?".into() }, if k { TEAL } else { GOLD }, a);
            s.txt(450.0, 190.0, 300.0, &tr("hide, guess, check"), 16.0, dim(MUTED, s.on(1.8, 0.5)));
        }
        1 => {
            for (i, (w, share)) in [(mark("grammar"), 0.95), (mark("facts"), 0.75), (mark("styles"), 0.82), (mark("code"), 0.6)].iter().enumerate() {
                let y = 45.0 + i as f32 * 56.0;
                let k = s.on(0.4 + 0.5 * i as f32, 2.4) * share;
                s.txt(110.0, y + 16.0, 150.0, &tr(w), 17.0, c(INK));
                s.fill(200.0, y, 380.0, 32.0, 8.0, white(0.06));
                s.fill(200.0, y, 380.0 * k + 1.0, 32.0, 8.0, dim(HUES[i], 0.8));
            }
        }
        _ => {
            for i in 0..32 {
                let (x, y) = (60.0 + (i % 8) as f32 * 66.0, 40.0 + (i / 8) as f32 * 58.0);
                let a = s.on(0.04 * i as f32, 0.4);
                s.card(x, y, 56.0, 46.0, BLUE, a);
                let on = 0.4 + 0.6 * wave(s.t, 1.6, hash01(i as u32, 1)).abs();
                s.dot(x + 14.0, y + 23.0, 4.5, dim(TEAL, on * a));
                s.fill(x + 26.0, y + 16.0, 22.0, 4.0, 2.0, dim(MUTED, a));
                s.fill(x + 26.0, y + 26.0, 22.0, 4.0, 2.0, dim(MUTED, a));
            }
        }
    }
}

pub fn finetune(s: &mut Stage) {
    // A 1,536-wide square matrix and its LoRA pair of rank r.
    let d = 1536.0f32;
    let r = if s.hands { s.slider(0, 1, &tr("Rank"), &n0(s.v[0]), 1.0, 128.0).round() } else { 8.0 };
    if s.n == 2 || s.hands {
        s.card(60.0, 50.0, 180.0, 180.0, BLUE, 1.0);
        s.txt(150.0, 126.0, 160.0, &tr("big weights"), 16.0, c(INK));
        s.txt(150.0, 152.0, 160.0, &tr("frozen"), 14.0, c(BLUE));
        s.txt(285.0, 140.0, 40.0, "+", 30.0, c(MUTED));
        let w = 6.0 + r / 128.0 * 50.0;
        let a = s.on(0.8, 0.7);
        s.fill(330.0, 50.0, w, 180.0, 3.0, dim(ORANGE, 0.85 * a));
        s.fill(404.0, 50.0, 180.0, w, 3.0, dim(ORANGE, 0.85 * a));
        s.txt(495.0, 150.0, 200.0, &tr("small ones that learn"), 15.0, dim(ORANGE, a));
        let (full, small) = (d * d, 2.0 * d * r);
        s.txt(320.0, 262.0, 560.0, &format!("{} + {}", crate::util::thousands(full as u64), crate::util::thousands(small as u64)), 16.0, c(INK));
        s.result = trf("Only {}% of the weights are trained", &[&n1(small / full * 100.0)]);
        return;
    }
    s.net(230.0, 40.0, 190.0, 180.0, &[4, 5, 5, 4], if s.n == 0 { s.turn(2.5) * 1.2 } else { -1.0 });
    for i in 0..3 {
        let k = (s.turn(4.0) + i as f32 / 3.0).fract();
        s.page(lerp(20.0, 150.0, k), 90.0, 60.0, 76.0, TEAL, (1.0 - k) * 1.2_f32.min(1.0));
    }
    let a = s.on(1.0, 0.6);
    for (i, w) in [mark("legal letters"), mark("your tone"), mark("medical notes")].iter().enumerate() {
        s.chip(530.0, 80.0 + i as f32 * 58.0, 170.0, &tr(w), HUES[i], a * if s.n == 0 { s.on(1.0 + 0.5 * i as f32, 0.5) } else { 1.0 });
    }
    s.txt(320.0, 262.0, 560.0, &if s.n == 0 { tr("a few hundred good examples") } else { tr("it keeps what it knew") }, 16.0, dim(MUTED, a));
}

pub fn feedback(s: &mut Stage) {
    const PAIRS: [(&str, &str, &str); 3] = [
        (mark("How do I boil an egg?"), mark("Boil water, then 8 minutes."), mark("Why boil an egg?")),
        (mark("I am sad today."), mark("Google it."), mark("I am sorry. What happened?")),
        (mark("What is 2 + 2?"), mark("4"), mark("A deep question with a long history.")),
    ];
    if s.n == 0 && !s.hands {
        s.card(40.0, 50.0, 250.0, 60.0, BLUE, 1.0);
        s.txt(165.0, 80.0, 236.0, &tr("How do I boil an egg?"), 16.0, c(INK));
        let a = s.on(1.2, 0.6);
        s.card(180.0, 150.0, 420.0, 90.0, MUTED, a);
        s.txt(390.0, 180.0, 400.0, &tr("How do I fry an egg?"), 16.0, dim(INK, a));
        s.txt(390.0, 212.0, 400.0, &tr("How do I peel an egg?"), 16.0, dim(INK, s.on(2.0, 0.6)));
        return;
    }
    // Rounds done and the two scores: v[1] help, v[2] unhelpful (Elo, 32 points a round).
    let round = if s.hands { s.v[0].max(0.0) as usize } else { 0 };
    let (q, a, b) = PAIRS[round % 3];
    s.txt(320.0, 28.0, 560.0, &tr(q), 18.0, c(GOLD));
    for (i, w) in [a, b].iter().enumerate() {
        let x = 40.0 + i as f32 * 290.0;
        s.card(x, 56.0, 270.0, 80.0, HUES[i], s.on(0.3 + 0.4 * i as f32, 0.5));
        s.txt(x + 135.0, 96.0, 250.0, &tr(w), 16.0, c(INK));
        if s.click(x, 56.0, 270.0, 80.0, &tr(w)) {
            let good = [0, 1, 0][round % 3];
            let (ra, rb) = (s.v[1], s.v[2]);
            // Elo: the winner gains K·(1 − expected).
            let e = 1.0 / (1.0 + 10f32.powf((rb - ra) / 400.0));
            let won = if i == good { 1.0 } else { 0.0 };
            s.v[1] = ra + 32.0 * (won - e);
            s.v[2] = rb - 32.0 * (won - e);
            s.v[0] += 1.0;
        }
    }
    if s.n == 1 && !s.hands {
        s.person(320.0, 210.0, 50.0, TEAL, s.on(1.0, 0.5));
        s.arrow((290.0, 190.0), (190.0, 145.0), s.on(1.8, 0.7), 2.6, c(GOLD));
        s.tick(175.0, 160.0, true, s.on(2.4, 0.4));
        return;
    }
    let (ra, rb) = if s.hands { (s.v[1], s.v[2]) } else { (60.0 * s.on(1.0, 2.5), -60.0 * s.on(1.0, 2.5)) };
    for (i, (w, r, col)) in [(mark("helpful style"), ra, TEAL), (mark("unhelpful style"), rb, PINK)].iter().enumerate() {
        let y = 170.0 + i as f32 * 52.0;
        s.txt(120.0, y + 14.0, 190.0, &tr(w), 15.0, c(INK));
        s.line((400.0, y - 4.0), (400.0, y + 32.0), 1.2, white(0.3));
        let l = (r / 100.0).clamp(-1.0, 1.0) * 170.0;
        s.fill(400.0 + l.min(0.0), y, l.abs().max(1.0), 28.0, 4.0, c(*col));
        s.mono(605.0, y + 14.0, 60.0, &n0(*r), 16.0, c(INK));
    }
    s.result = trf("Reward after {} choices: {} and {}", &[&round, &n0(ra), &n0(rb)]);
}

pub fn prompts(s: &mut Stage) {
    const PARTS: [(&str, &str); 4] = [(mark("Task"), mark("Write a thank-you note.")), (mark("Who"), mark("It is for Mona, who gave me a book.")), (mark("Form"), mark("Three warm lines, no emoji.")), (mark("Example"), mark("Like this: Dear Ali, your gift…"))];
    let on = if s.hands { 1 + s.pick(0, 1, &tr("Parts used"), &n0(s.v[0] + 1.0), 3) } else { [1, 1 + ((s.t / 1.2) as usize).min(3), 4][s.n.min(2)] };
    if s.n == 2 && !s.hands {
        let a = s.on(0.2, 0.6);
        s.card(60.0, 30.0, 520.0, 54.0, PURPLE, a);
        s.txt(320.0, 57.0, 500.0, &tr("System: you are a kind teacher. Keep it short."), 16.0, dim(INK, a));
        for i in 0..3 {
            let b = s.on(1.2 + 0.6 * i as f32, 0.5);
            let y = 110.0 + i as f32 * 58.0;
            s.card(100.0, y, 180.0, 42.0, TEAL, b);
            s.txt(190.0, y + 21.0, 164.0, &trf("question {}", &[&(i + 1)]), 14.0, dim(INK, b));
            s.arrow((286.0, y + 21.0), (344.0, y + 21.0), b, 1.8, white(0.5));
            s.card(350.0, y, 190.0, 42.0, PURPLE, b);
            s.txt(445.0, y + 21.0, 174.0, &tr("kind and short"), 14.0, dim(INK, b));
        }
        return;
    }
    let mut words = 0;
    for (i, (name, text)) in PARTS.iter().enumerate() {
        let a = if i < on { 1.0 } else { 0.18 };
        let y = 26.0 + i as f32 * 46.0;
        s.card(40.0, y, 400.0, 38.0, HUES[i], a);
        s.txt(92.0, y + 19.0, 88.0, &tr(name), 14.0, dim(HUES[i], a));
        s.left(146.0, y + 19.0, 286.0, &tr(text), 14.5, dim(INK, a));
        if i < on {
            words += tr(text).split_whitespace().count();
        }
    }
    s.arrow((320.0, 212.0), (320.0, 232.0), 1.0, 2.0, white(0.5));
    let out = [mark("Thanks!"), mark("Thank you for the book, Mona."), mark("Dear Mona, your book made my week. Thank you!"), mark("Dear Mona, your book made my week. Thank you!")];
    s.txt(320.0, 260.0, 580.0, &tr(out[on - 1]), 18.0, c(GOLD));
    // How sharply the parts pin the answer down.
    for i in 0..4 {
        let r = 62.0 - i as f32 * 15.0;
        s.ring(530.0, 118.0, r, 2.0, dim(HUES[i], if i < on { 1.0 } else { 0.15 }));
    }
    s.dot(530.0, 118.0, 5.0, c(GOLD));
    s.result = trf("{} parts, {} words", &[&on, &words]);
}

pub fn agent(s: &mut Stage) {
    let (a, b) = if s.hands {
        (s.slider(0, 3, "A", &n0(s.v[0]), 2.0, 99.0).round(), s.slider(1, 3, "B", &n0(s.v[1]), 2.0, 99.0).round())
    } else {
        (37.0, 49.0)
    };
    let step = if s.hands { s.pick(2, 3, &tr("Step"), &n0(s.v[2] + 1.0), 3) } else if s.n == 0 { 1 } else { ((s.t / 1.8) as usize).min(3) };
    let boxes = [(mark("think"), 110.0, 80.0, PURPLE), (mark("use a tool"), 330.0, 80.0, ORANGE), (mark("read the result"), 330.0, 215.0, TEAL), (mark("answer"), 110.0, 215.0, GOLD)];
    let links = [((180.0, 80.0), (258.0, 80.0)), ((330.0, 108.0), (330.0, 186.0)), ((258.0, 215.0), (182.0, 215.0)), ((110.0, 186.0), (110.0, 110.0))];
    for (i, (p, q)) in links.iter().enumerate() {
        let last = i == 3;
        if last {
            s.dashed(*p, *q, white(0.4));
        } else {
            s.arrow(*p, *q, 1.0, 2.0, if step > i { c(GOLD) } else { white(0.3) });
        }
    }
    if s.n == 2 && !s.hands {
        s.ring(219.0, 148.0, 30.0 + 4.0 * s.beat(1.6), 2.0, c(GOLD));
        s.txt(219.0, 148.0, 54.0, &tr("repeat"), 13.0, c(GOLD));
    }
    for (i, (w, x, y, col)) in boxes.iter().enumerate() {
        let on = i == step || (s.n == 0 && !s.hands && i < 2);
        s.card(x - 70.0, y - 26.0, 140.0, 52.0, *col, if on { 1.4 } else { 0.5 });
        s.txt(*x, *y, 128.0, &tr(w), 15.0, c(INK));
    }
    let lines = [trf("What is {} × {}?", &[&n0(a), &n0(b)]), format!("calculator({} × {})", n0(a), n0(b)), format!("{}", n0(a * b)), trf("It is {}.", &[&n0(a * b)])];
    for (i, l) in lines.iter().enumerate() {
        if i <= step {
            s.txt(520.0, 60.0 + i as f32 * 52.0, 210.0, l, 16.0, c(boxes[i].3));
        }
    }
    s.result = lines[step].clone();
}

const DOCS: [(&str, &str); 4] = [
    (mark("Opening hours"), "open shop hours monday sunday close time"),
    (mark("Returns"), "return money back days receipt broken"),
    (mark("Delivery"), "delivery send parcel days cost time"),
    (mark("Staff party"), "party cake music friday monday"),
];
const ASKS: [(&str, &str); 3] = [(mark("When do you open on Monday?"), "open monday time"), (mark("Can I get my money back?"), "money back return"), (mark("How many days does delivery take?"), "days delivery take")];

pub fn rag(s: &mut Stage) {
    let i = if s.hands {
        let q = s.v[0].round().clamp(0.0, 2.0) as usize;
        s.pick(0, 1, &tr("Question"), &(q + 1).to_string(), 2)
    } else {
        0
    };
    let (ask, keys) = ASKS[i];
    let keys: Vec<&str> = keys.split(' ').collect();
    let score: Vec<usize> = DOCS.iter().map(|d| d.1.split(' ').filter(|w| keys.contains(w)).count()).collect();
    let best = (0..4).max_by_key(|j| (score[*j], 9 - *j)).unwrap_or(0);
    s.card(30.0, 22.0, 580.0, 42.0, GOLD, 1.0);
    s.txt(320.0, 43.0, 560.0, &tr(ask), 18.0, c(INK));
    let search = s.n > 0 || s.hands;
    for (j, d) in DOCS.iter().enumerate() {
        let x = 40.0 + j as f32 * 144.0;
        let a = s.on(0.2 * j as f32, 0.4);
        let win = search && j == best;
        s.page(x, 92.0 - if win { 6.0 * s.on(1.4, 0.5) } else { 0.0 }, 126.0, 92.0, if win { TEAL } else { MUTED }, a);
        s.txt(x + 63.0, 204.0, 136.0, &tr(d.0), 14.0, dim(if win { TEAL } else { INK }, a));
        if search {
            s.txt(x + 63.0, 226.0, 136.0, &trf("{} words fit", &[&score[j]]), 13.0, dim(MUTED, s.on(0.8 + 0.2 * j as f32, 0.4)));
        }
    }
    if s.n == 2 && !s.hands {
        let k = s.on(1.6, 0.8);
        let x = 40.0 + best as f32 * 144.0 + 63.0;
        s.arrow((x, 236.0), (300.0, 262.0), k, 2.2, c(TEAL));
        s.chip(420.0, 270.0, 220.0, &tr("question + this page"), TEAL, s.on(2.2, 0.5));
    }
    s.result = trf("Best page: {}", &[&tr(DOCS[best].0)]);
}

// ---- 8 pictures and sound ----

/// The digit with a share of noise: x = √a·picture + √(1 − a)·noise.
fn noisy(d: &[f32], noise: f32, seed: u32) -> Vec<f32> {
    let a = (1.0 - noise).clamp(0.0, 1.0);
    d.iter().enumerate().map(|(i, v)| {
        let g = (hash01(i as u32, seed) + hash01(i as u32, seed + 1) + hash01(i as u32, seed + 2) - 1.5) * 1.3;
        ((v * 2.0 - 1.0) * a.sqrt() + g * (1.0 - a).sqrt()) * 0.5 + 0.5
    }).collect()
}

pub fn diffusion(s: &mut Stage) {
    let d = digit(4);
    if s.hands || s.n == 1 {
        let noise = if s.hands { s.slider(0, 1, &tr("Noise"), &pct(s.v[0]), 0.0, 1.0) } else { 0.5 };
        let x = noisy(&d, noise, 60);
        s.heat(50.0, 45.0, 12.0, 16, &x, INK);
        let a = s.on(0.8, 0.7);
        s.txt(268.0, 141.0, 30.0, "=", 26.0, dim(MUTED, a));
        let pic: Vec<f32> = d.iter().map(|v| v * (1.0 - noise).sqrt()).collect();
        let grain: Vec<f32> = noisy(&d, 1.0, 60).iter().map(|v| (v - 0.5).abs() * 2.0 * noise.sqrt()).collect();
        s.heat(296.0, 81.0, 7.5, 16, &pic, TEAL);
        s.txt(434.0, 141.0, 26.0, "+", 26.0, dim(MUTED, a));
        s.heat(456.0, 81.0, 7.5, 16, &grain, PINK);
        s.txt(356.0, 222.0, 130.0, &trf("picture × {}", &[&n2((1.0 - noise).sqrt())]), 14.0, dim(TEAL, a));
        s.txt(516.0, 222.0, 130.0, &trf("noise × {}", &[&n2(noise.sqrt())]), 14.0, dim(PINK, a));
        s.result = trf("{} of the picture, {} of the noise", &[&n2((1.0 - noise).sqrt()), &n2(noise.sqrt())]);
        return;
    }
    let steps = [0.0, 0.25, 0.55, 0.8, 1.0];
    for (i, n) in steps.iter().enumerate() {
        let n = if s.n == 0 { *n } else { 1.0 - n };
        let a = s.on(0.5 * i as f32, 0.6);
        let x: Vec<f32> = noisy(&d, n, 60).iter().map(|v| v * a).collect();
        s.heat(26.0 + i as f32 * 120.0, 90.0, 6.8, 16, &x, INK);
        if i > 0 {
            s.arrow((16.0 + i as f32 * 120.0 - 8.0, 226.0), (16.0 + i as f32 * 120.0 + 28.0, 226.0), a, 2.0, c(if s.n == 0 { PINK } else { TEAL }));
        }
    }
    s.txt(320.0, 262.0, 500.0, &if s.n == 0 { tr("add noise") } else { tr("take noise away") }, 17.0, c(if s.n == 0 { PINK } else { TEAL }));
}

pub fn guided(s: &mut Stage) {
    let g = if s.hands { s.slider(0, 1, &tr("Guidance"), &n1(s.v[0]), 0.0, 8.0) } else { [1.0, 1.0, lerp(1.0, 3.5, s.on(1.5, 1.6))][s.n.min(2)] };
    if s.n == 0 && !s.hands {
        let x = noisy(&digit(4), 0.75, 60);
        s.heat(60.0, 60.0, 11.0, 16, &x, INK);
        s.card(330.0, 110.0, 250.0, 70.0, TEAL, 1.0);
        s.txt(455.0, 145.0, 236.0, &tr("“a cat on a chair”"), 18.0, c(INK));
        s.arrow((322.0, 145.0), (246.0, 145.0), s.on(0.8, 0.8), 2.6, c(TEAL));
        return;
    }
    // Steps as arrows: without words, with words, and pushed on: u + g·(w − u).
    let o = (70.0, 235.0);
    let (u, w) = ((95.0, -20.0), (150.0, -62.0));
    let f = (u.0 + g * (w.0 - u.0), u.1 + g * (w.1 - u.1));
    let to = |v: (f32, f32)| (o.0 + v.0, o.1 + v.1);
    for (i, r) in [90.0, 60.0, 30.0].iter().enumerate() {
        s.ring(430.0, 70.0, *r * 0.7, 1.2, dim(GOLD, 0.2 + 0.2 * i as f32));
    }
    s.txt(430.0, 70.0, 60.0, &tr("cat"), 15.0, c(GOLD));
    s.arrow(o, to(u), s.on(0.3, 0.7), 3.0, c(MUTED));
    s.arrow(o, to(w), s.on(1.0, 0.7), 3.0, c(TEAL));
    if s.n == 2 || s.hands {
        let q = to(f);
        let q = (q.0.min(620.0), q.1.max(12.0));
        s.dashed(to(u), q, dim(ORANGE, 0.7));
        s.arrow(o, q, 1.0, 3.4, c(ORANGE));
    }
    for (i, (word, col)) in [(mark("without words"), MUTED), (mark("with your words"), TEAL), (mark("guided"), ORANGE)].iter().enumerate() {
        if i < 2 || s.n == 2 || s.hands {
            s.fill(400.0, 176.0 + i as f32 * 32.0, 18.0, 6.0, 3.0, c(*col));
            s.left(428.0, 179.0 + i as f32 * 32.0, 190.0, &tr(word), 14.0, c(INK));
        }
    }
    s.result = trf("without + {} × (with − without)", &[&n1(g)]);
}

pub fn speech(s: &mut Stage) {
    let secs = if s.hands { s.slider(0, 1, &tr("Seconds"), &n0(s.v[0]), 1.0, 30.0).round() } else { 5.0 };
    let loud = |u: f32| (0.15 + 0.85 * (u * 9.0).sin().abs()) * (0.5 + 0.5 * (u * 31.0 + 1.0).sin().abs());
    let draw_wave = |s: &mut Stage, x: f32, y: f32, w: f32, h: f32, k: f32| {
        for i in 0..70 {
            let u = i as f32 / 70.0;
            if u <= k {
                let a = loud(u) * h * 0.5;
                s.fill(x + u * w, y - a, w / 100.0, a * 2.0 + 1.0, 1.0, c(TEAL));
            }
        }
    };
    let spec = |s: &mut Stage, x: f32, y: f32, w: f32, h: f32, k: f32| {
        for i in 0..40 {
            for j in 0..14 {
                let u = i as f32 / 40.0;
                let v = loud(u) * (-((j as f32 / 14.0 - 0.25 - 0.3 * (u * 6.0).sin().abs()) * 4.0).powi(2)).exp() + 0.25 * loud(u) * hash01(i * 17 + j, 8);
                if u <= k {
                    s.fill(x + u * w, y + h - (j + 1) as f32 * h / 14.0, w / 40.0 + 0.4, h / 14.0 + 0.4, 0.0, c(ORANGE).mix(c(PANEL), 1.0 - v.clamp(0.05, 1.0)));
                }
            }
        }
    };
    if s.hands || s.n == 0 {
        let k = s.on(0.2, 2.0);
        draw_wave(s, 60.0, 80.0, 520.0, 100.0, k);
        spec(s, 60.0, 150.0, 520.0, 100.0, s.on(1.2, 2.2));
        s.txt(320.0, 268.0, 300.0, &tr("time"), 14.0, c(MUTED));
        s.txt(30.0, 200.0, 50.0, &tr("pitch"), 13.0, c(MUTED));
        // Whisper's numbers: 16,000 samples and 100 spectrogram columns a second.
        s.result = trf("{} samples become {} columns", &[&crate::util::thousands((secs * 16000.0) as u64), &crate::util::thousands((secs * 100.0) as u64)]);
        return;
    }
    let back = s.n == 2;
    let (a, b, d) = (s.on(0.2, 0.6), s.on(1.2, 0.8), s.on(2.4, 0.8));
    let xs = if back { [440.0, 235.0, 30.0] } else { [30.0, 235.0, 440.0] };
    draw_wave(s, xs[0], 140.0, 170.0, 100.0, if back { d } else { a });
    spec(s, xs[1], 90.0, 170.0, 100.0, b);
    let k = if back { a } else { d };
    s.card(xs[2], 105.0, 170.0, 70.0, BLUE, k);
    s.txt(xs[2] + 85.0, 140.0, 156.0, &tr("good morning"), 18.0, dim(INK, k));
    s.arrow((205.0, 140.0), (231.0, 140.0), b, 2.0, white(0.6));
    s.arrow((410.0, 140.0), (436.0, 140.0), d, 2.0, white(0.6));
    for (x, w) in [(xs[0], mark("wave")), (xs[1], mark("sound picture")), (xs[2], mark("words"))] {
        s.txt(x + 85.0, 222.0, 170.0, &tr(w), 15.0, c(MUTED));
    }
}

// ---- 9 other kinds ----

const FILMS: [(&str, f32, f32); 5] = [(mark("Space battle"), 0.95, 0.05), (mark("Love in Paris"), 0.1, 0.9), (mark("Robot romance"), 0.7, 0.7), (mark("Car chase"), 0.8, 0.1), (mark("Quiet village"), 0.05, 0.5)];

pub fn recommend(s: &mut Stage) {
    let me = if s.hands { [s.slider(0, 2, &tr("You like action"), &n1(s.v[0]), 0.0, 1.0), s.slider(1, 2, &tr("You like romance"), &n1(s.v[1]), 0.0, 1.0)] } else { [0.9, 0.2] };
    let mut order: Vec<(usize, f32)> = FILMS.iter().enumerate().map(|(i, f)| (i, calc::dot(&me, &[f.1, f.2]))).collect();
    if s.n == 2 || s.hands {
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    s.person(70.0, 110.0, 50.0, TEAL, 1.0);
    for (i, (w, col)) in [(mark("action"), ORANGE), (mark("romance"), PINK)].iter().enumerate() {
        let y = 180.0 + i as f32 * 48.0;
        s.txt(72.0, y, 110.0, &tr(w), 13.0, c(*col));
        s.fill(20.0, y + 11.0, 104.0, 10.0, 5.0, white(0.08));
        s.fill(20.0, y + 11.0, (104.0 * me[i] * s.on(0.4, 0.8)).max(1.0), 10.0, 5.0, c(*col));
    }
    if s.n == 0 && !s.hands {
        for i in 0..8 {
            s.card(200.0 + (i % 4) as f32 * 102.0, 60.0 + (i / 4) as f32 * 100.0, 88.0, 84.0, HUES[i % 6], s.on(0.3 + 0.15 * i as f32, 0.4));
            s.txt(244.0 + (i % 4) as f32 * 102.0, 102.0 + (i / 4) as f32 * 100.0, 60.0, "?", 26.0, dim(INK, s.on(0.5 + 0.15 * i as f32, 0.4)));
        }
        return;
    }
    for (row, (i, score)) in order.iter().enumerate() {
        let f = FILMS[*i];
        let y = 24.0 + row as f32 * 52.0;
        let a = s.on(0.3 + 0.2 * row as f32, 0.5);
        s.card(170.0, y, 440.0, 44.0, if row == 0 && s.n >= 2 { GOLD } else { BLUE }, a);
        s.left(186.0, y + 22.0, 150.0, &tr(f.0), 15.0, dim(INK, a));
        for (j, v) in [f.1, f.2].iter().enumerate() {
            s.fill(345.0, y + 12.0 + j as f32 * 13.0, (110.0 * v).max(1.0), 8.0, 4.0, dim([ORANGE, PINK][j], a));
        }
        if s.n == 2 || s.hands {
            s.mono(545.0, y + 22.0, 110.0, &n2(*score), 17.0, dim(GOLD, s.on(1.2, 0.6)));
        }
    }
    s.result = trf("Top: {} = {} × {} + {} × {}", &[&tr(FILMS[order[0].0].0), &n1(me[0]), &n2(FILMS[order[0].0].1), &n1(me[1]), &n2(FILMS[order[0].0].2)]);
}

pub const NODES: [(f32, f32); 9] = [(80.0, 150.0), (180.0, 80.0), (190.0, 215.0), (300.0, 150.0), (400.0, 70.0), (410.0, 220.0), (500.0, 145.0), (585.0, 75.0), (585.0, 220.0)];
pub const EDGES: [(usize, usize); 9] = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (6, 7)];

pub fn graph(s: &mut Stage) {
    let rounds = if s.hands { s.pick(0, 1, &tr("Rounds"), &n0(s.v[0]), 5) } else if s.n == 0 { 0 } else { ((s.t / 1.7) as usize).min(5) };
    let link = |i: usize| EDGES.iter().chain(&[(6, 8)]).filter_map(move |(a, b)| if *a == i { Some(*b) } else if *b == i { Some(*a) } else { None });
    // Each round a dot becomes the mean of itself and its neighbours.
    let mut v = [0.0f32; 9];
    v[0] = 1.0;
    for _ in 0..rounds {
        let old = v;
        for i in 0..9 {
            let (mut sum, mut n) = (old[i], 1.0);
            for j in link(i) {
                sum += old[j];
                n += 1.0;
            }
            v[i] = sum / n;
        }
    }
    let flow = s.turn(1.7);
    for (a, b) in EDGES.iter().chain(&[(6, 8)]) {
        s.line(NODES[*a], NODES[*b], 2.0, white(0.22));
        if s.n > 0 && !s.hands && rounds < 5 {
            for (p, q) in [(a, b), (b, a)] {
                if v[*p] > 0.0 {
                    s.dot(lerp(NODES[*p].0, NODES[*q].0, flow), lerp(NODES[*p].1, NODES[*q].1, flow), 3.5, c(GOLD));
                }
            }
        }
    }
    let mut reached = 0;
    for (i, p) in NODES.iter().enumerate() {
        let a = s.on(0.12 * i as f32, 0.4);
        s.dot(p.0, p.1, 23.0, c(PANEL));
        let hot = s.n > 0 || s.hands;
        if hot && v[i] > 0.0 {
            reached += 1;
            s.dot(p.0, p.1, 23.0, dim(ORANGE, 0.25 + 0.75 * v[i].sqrt()));
        }
        s.ring(p.0, p.1, 23.0, 2.0, dim(if hot && v[i] > 0.0 { ORANGE } else { TEAL }, a));
        if hot {
            s.mono(p.0, p.1, 42.0, &n2(v[i]), 13.0, c(INK));
        }
    }
    s.result = trf("{} of {} dots have heard the news", &[&reached, &9]);
}

pub fn forecast(s: &mut Stage) {
    let h = if s.hands { s.slider(0, 1, &tr("Months ahead"), &n0(s.v[0]), 1.0, 12.0).round() } else { 12.0 };
    let f = |m: f32| 0.38 + 0.012 * m + 0.13 * (m / 12.0 * std::f32::consts::TAU).sin();
    let (x, y, w, ht) = (50.0, 25.0, 550.0, 225.0);
    s.axes(x, y, w, ht);
    let px = |m: f32| x + m / 36.0 * w;
    let py = |v: f32| y + ht - v * ht;
    let past: Vec<(f32, f32)> = (0..=24).map(|m| (px(m as f32), py(f(m as f32) + (hash01(m, 9) - 0.5) * 0.07))).collect();
    s.grow(&past, s.on(0.0, 1.8), 2.6, c(TEAL));
    // Independent monthly errors add up: the spread grows with the square root of the distance.
    let sd = |a: f32| 0.022 * a.sqrt();
    if s.n > 0 || s.hands {
        let k = s.on(1.8, 1.8);
        let ahead = h * k;
        if s.n == 2 || s.hands {
            for i in 0..60 {
                let a = ahead * i as f32 / 60.0;
                let m = 24.0 + a;
                let e = 1.96 * sd(a);
                s.fill(px(m), py(f(m) + e), w / 36.0 * ahead / 60.0 + 0.7, 2.0 * e * ht, 0.0, dim(ORANGE, 0.22));
            }
        }
        let p: Vec<(f32, f32)> = (0..=40).map(|i| 24.0 + ahead * i as f32 / 40.0).map(|m| (px(m), py(f(m)))).collect();
        s.poly(&p, 2.6, c(ORANGE));
    }
    s.dashed((px(24.0), y), (px(24.0), y + ht), white(0.35));
    s.txt(px(12.0), 272.0, 200.0, &tr("past"), 14.0, c(TEAL));
    s.txt(px(30.0), 272.0, 180.0, &tr("future"), 14.0, c(ORANGE));
    let (v, e) = (f(24.0 + h) * 500.0, 1.96 * sd(h) * 500.0);
    s.result = trf("In {} months: {} to {}", &[&n0(h), &n0(v - e), &n0(v + e)]);
}

pub fn reward(s: &mut Stage) {
    let g = if s.hands { s.slider(0, 1, &tr("Value kept each step"), &n2(s.v[0]), 0.3, 0.99) } else { 0.9 };
    const COLS: usize = 7;
    // A wall in the middle; the prize top right. Steps to the prize by breadth-first search.
    let wall = [9usize, 16, 11, 18];
    let goal = 6usize;
    let mut dist = [99usize; 28];
    dist[goal] = 0;
    let mut queue = vec![goal];
    while let Some(q) = queue.first().copied() {
        queue.remove(0);
        for (dx, dy) in [(0i32, 1i32), (1, 0), (0, -1), (-1, 0)] {
            let (cx, cy) = (q as i32 % 7 + dx, q as i32 / 7 + dy);
            if (0..7).contains(&cx) && (0..4).contains(&cy) {
                let j = (cy * 7 + cx) as usize;
                if dist[j] == 99 && !wall.contains(&j) {
                    dist[j] = dist[q] + 1;
                    queue.push(j);
                }
            }
        }
    }
    let at = |i: usize| (72.0 + (i % COLS) as f32 * 72.0, 22.0 + (i / COLS) as f32 * 64.0);
    let show = s.n == 2 || s.hands;
    for i in 0..28 {
        let (x, y) = at(i);
        if wall.contains(&i) {
            s.fill(x, y, 68.0, 60.0, 6.0, white(0.2));
            continue;
        }
        let v = g.powi(dist[i] as i32);
        s.fill(x, y, 68.0, 60.0, 6.0, if show { dim(TEAL, 0.05 + 0.6 * v * s.on(0.02 * dist[i] as f32 + 0.3 * dist[i] as f32 * 0.5, 0.5)) } else { white(0.05) });
        if show && i != goal {
            s.mono(x + 34.0, y + 30.0, 62.0, &n2(v), 15.0, dim(INK, s.on(0.15 * dist[i] as f32, 0.5)));
        }
    }
    let gp = at(goal);
    s.fill(gp.0, gp.1, 68.0, 60.0, 6.0, dim(GOLD, 0.35 + 0.25 * s.beat(1.6)));
    s.txt(gp.0 + 34.0, gp.1 + 30.0, 64.0, "+1", 20.0, c(GOLD));
    if !show {
        let path: &[usize] = if s.n == 0 { &[21, 22, 15, 22, 23, 22, 21, 14, 7] } else { &[21, 22, 23, 24, 25, 26, 19, 12, 5, 6] };
        let k = (s.t * 1.6).min(path.len() as f32 - 1.001);
        let (a, b) = (at(path[k as usize]), at(path[k as usize + 1]));
        let e = soft(k.fract());
        for i in 0..k as usize {
            let (p, q) = (at(path[i]), at(path[i + 1]));
            s.line((p.0 + 34.0, p.1 + 30.0), (q.0 + 34.0, q.1 + 30.0), 2.0, dim(ORANGE, 0.5));
        }
        s.dot(lerp(a.0, b.0, e) + 34.0, lerp(a.1, b.1, e) + 30.0, 15.0, c(ORANGE));
    } else {
        let st = at(21);
        s.ring(st.0 + 34.0, st.1 + 30.0, 27.0, 2.4, c(ORANGE));
    }
    s.result = trf("From the start, {} steps away: {}", &[&dist[21], &n2(g.powi(dist[21] as i32))]);
}

pub fn biology(s: &mut Stage) {
    let hue = |b: char| match b { 'A' => TEAL, 'C' => BLUE, 'G' => GOLD, _ => PINK };
    if s.hands {
        let mut b = [0usize; 3];
        for i in 0..3 {
            let now = calc::BASES[(s.v[i].round() as usize).min(3)].to_string();
            b[i] = s.pick(i, 3, &trf("Letter {}", &[&(i + 1)]), &now, 3);
            let ch = calc::BASES[b[i]];
            s.card(80.0 + i as f32 * 92.0, 90.0, 80.0, 100.0, hue(ch), 1.0);
            s.mono(120.0 + i as f32 * 92.0, 140.0, 70.0, &ch.to_string(), 48.0, c(INK));
        }
        let aa = calc::codon(b[0], b[1], b[2]);
        s.arrow((366.0, 140.0), (412.0, 140.0), 1.0, 2.4, white(0.6));
        s.dot(500.0, 140.0, 56.0, dim(if aa == '*' { MUTED } else { ORANGE }, 0.35));
        s.ring(500.0, 140.0, 56.0, 2.4, c(if aa == '*' { MUTED } else { ORANGE }));
        let name = if aa == '*' { tr("stop") } else { calc::amino(aa).to_string() };
        s.txt(500.0, 140.0, 100.0, &name, 28.0, c(INK));
        s.result = format!("{}{}{} = {name}", calc::BASES[b[0]], calc::BASES[b[1]], calc::BASES[b[2]]);
        return;
    }
    // ATG GCT TGG AAA GAT TAA: read three at a time.
    let dna: Vec<char> = "ATGGCTTGGAAAGATTAA".chars().collect();
    if s.n == 2 {
        // A chain that folds from a line into a knot.
        let k = s.on(0.8, 3.0);
        let pts: Vec<(f32, f32)> = (0..26).map(|i| {
            let u = i as f32 / 25.0;
            let g = u * 13.0;
            let folded = (320.0 + (60.0 + 34.0 * (g * 0.7).sin()) * g.cos(), 150.0 + (46.0 + 40.0 * (g * 0.5).cos()) * g.sin());
            (lerp(40.0 + u * 560.0, folded.0, k), lerp(150.0, folded.1, k))
        }).collect();
        s.poly(&pts, 4.0, dim(BLUE, 0.7));
        for (i, p) in pts.iter().enumerate() {
            s.dot(p.0, p.1, 8.5, c(HUES[(hash01(i as u32, 77) * 6.0) as usize % 6]));
        }
        return;
    }
    for (i, b) in dna.iter().enumerate() {
        let gap = if s.n == 1 { (i / 3) as f32 * 9.0 * s.on(0.4, 0.8) } else { 0.0 };
        let x = if s.n == 1 { 24.0 } else { 46.0 } + i as f32 * 30.5 + gap;
        let a = s.on(0.08 * i as f32, 0.3);
        s.fill(x, 90.0, 27.0, 48.0, 5.0, dim(hue(*b), 0.35 * a));
        s.mono(x + 13.5, 114.0, 27.0, &b.to_string(), 20.0, dim(INK, a));
        if s.n == 0 {
            let pair = match b { 'A' => 'T', 'T' => 'A', 'C' => 'G', _ => 'C' };
            let k = s.on(1.8 + 0.05 * i as f32, 0.4);
            s.line((x + 13.5, 141.0), (x + 13.5, 153.0), 2.0, dim(MUTED, k));
            s.fill(x, 156.0, 27.0, 48.0, 5.0, dim(hue(pair), 0.22 * k));
            s.mono(x + 13.5, 180.0, 27.0, &pair.to_string(), 20.0, dim(INK, 0.8 * k));
        } else if i % 3 == 1 {
            let at = |c: char| calc::BASES.iter().position(|b| *b == c).unwrap_or(0);
            let aa = calc::codon(at(dna[i - 1]), at(*b), at(dna[i + 1]));
            let k = s.on(1.4 + 0.35 * (i / 3) as f32, 0.5);
            s.arrow((x + 13.5, 146.0), (x + 13.5, 180.0), k, 1.8, white(0.5));
            s.dot(x + 13.5, 212.0, 28.0, dim(if aa == '*' { MUTED } else { ORANGE }, 0.3 * k));
            s.txt(x + 13.5, 212.0, 54.0, &if aa == '*' { tr("stop") } else { calc::amino(aa).to_string() }, 16.0, dim(INK, k));
        }
    }
}

// ---- 10 measuring ----

/// 40 people: the alarm's score and whether they are really ill.
pub fn people() -> Vec<(f32, bool)> {
    (0..40u32).map(|i| {
        let ill = i % 4 == 0;
        ((if ill { 0.66 } else { 0.32 } + (hash01(i, 91) - 0.5) * 0.62).clamp(0.02, 0.98), ill)
    }).collect()
}
/// Found, false alarms, missed, rightly quiet.
pub fn boxes(level: f32) -> [usize; 4] {
    let mut b = [0; 4];
    for (v, ill) in people() {
        b[match (v >= level, ill) { (true, true) => 0, (true, false) => 1, (false, true) => 2, _ => 3 }] += 1;
    }
    b
}

/// The people along the score, and the alarm level.
fn crowd(s: &mut Stage, level: f32, x: f32, y: f32, w: f32, h: f32) {
    s.line((x, y + h), (x + w, y + h), 1.4, white(0.3));
    for (i, (v, ill)) in people().iter().enumerate() {
        let a = s.on(0.03 * i as f32, 0.4);
        let py = y + h - 12.0 - hash01(i as u32, 5) * (h - 26.0);
        s.dot(x + v * w, py, 6.0, dim(if *ill { PINK } else { TEAL }, a));
        if *v >= level {
            s.ring(x + v * w, py, 9.5, 1.5, c(GOLD));
        }
    }
    s.line((x + level * w, y - 4.0), (x + level * w, y + h + 4.0), 2.6, c(GOLD));
}

pub fn confusion(s: &mut Stage) {
    if s.n == 1 && !s.hands {
        for i in 0..100 {
            let (x, y) = (70.0 + (i % 20) as f32 * 26.0, 40.0 + (i / 20) as f32 * 38.0);
            let ill = i == 57;
            s.person(x, y + 14.0, 15.0, if ill { PINK } else { TEAL }, s.on(0.01 * i as f32, 0.3) * if ill { 1.0 } else { 0.6 });
            if ill {
                s.ring(x, y + 14.0, 18.0 + 2.0 * s.beat(1.4), 2.0, c(PINK));
            }
        }
        s.txt(320.0, 262.0, 560.0, &tr("“everyone is healthy”: 99 of 100 right"), 17.0, dim(GOLD, s.on(1.8, 0.6)));
        return;
    }
    let level = if s.hands { s.slider(0, 1, &tr("Alarm level"), &n2(s.v[0]), 0.05, 0.95) } else { 0.5 };
    let b = boxes(level);
    let acc = (b[0] + b[3]) as f32 / 40.0;
    if s.n == 0 && !s.hands {
        let right: Vec<bool> = people().iter().map(|(v, ill)| (*v >= level) == *ill).collect();
        for (i, ok) in right.iter().enumerate() {
            s.tick(74.0 + (i % 10) as f32 * 32.0, 70.0 + (i / 10) as f32 * 46.0, *ok, s.on(0.05 * i as f32, 0.3));
        }
        s.txt(500.0, 120.0, 220.0, &pct(acc), 50.0, dim(GOLD, s.on(2.0, 0.6)));
        s.txt(500.0, 172.0, 220.0, &trf("{} of {} right", &[&(b[0] + b[3]), &40]), 16.0, dim(MUTED, s.on(2.0, 0.6)));
        return;
    }
    crowd(s, level, 30.0, 40.0, 280.0, 200.0);
    s.txt(170.0, 262.0, 280.0, &tr("score of the test"), 13.0, c(MUTED));
    let names = [mark("ill, found"), mark("false alarm"), mark("ill, missed"), mark("healthy, quiet")];
    for i in 0..4 {
        let (x, y) = (345.0 + (i % 2) as f32 * 136.0, 40.0 + (i / 2) as f32 * 106.0);
        let a = s.on(0.6 + 0.3 * i as f32, 0.5);
        s.card(x, y, 128.0, 98.0, if i == 0 || i == 3 { TEAL } else { PINK }, a);
        s.mono(x + 64.0, y + 38.0, 110.0, &b[i].to_string(), 32.0, dim(INK, a));
        s.txt(x + 64.0, y + 76.0, 120.0, &tr(names[i]), 13.5, dim(MUTED, a));
    }
    s.result = trf("Accuracy {} · missed {} ill people", &[&pct(acc), &b[2]]);
}

pub fn precision(s: &mut Stage) {
    let level = if s.hands { s.slider(0, 1, &tr("Alarm level"), &n2(s.v[0]), 0.05, 0.9) } else { [0.5, 0.5, lerp(0.8, 0.25, s.on(1.0, 3.0))][s.n.min(2)] };
    if s.n == 0 && !s.hands {
        for (i, (w, bad, ok)) in [(mark("burnt toast"), mark("alarm!"), false), (mark("a real fire"), mark("silence"), false)].iter().enumerate() {
            let x = 170.0 + 300.0 * i as f32;
            let a = s.on(0.3 + 1.2 * i as f32, 0.6);
            s.card(x - 125.0, 40.0, 250.0, 200.0, if i == 0 { GOLD } else { PINK }, a);
            s.ring(x, 105.0, 34.0, 3.0, dim(INK, a));
            s.dot(x, 105.0, 10.0, dim(if i == 0 { PINK } else { MUTED }, a));
            if i == 0 {
                for q in 0..2 {
                    s.ring(x, 105.0, 42.0 + 16.0 * (s.turn(1.4) + 0.5 * q as f32).fract(), 1.6, dim(PINK, a * (1.0 - (s.turn(1.4) + 0.5 * q as f32).fract())));
                }
            }
            s.txt(x, 176.0, 230.0, &tr(w), 17.0, dim(INK, a));
            s.txt(x, 206.0, 200.0, &tr(bad), 15.0, dim(MUTED, a));
            s.tick(x + 100.0, 62.0, *ok, a);
        }
        return;
    }
    let b = boxes(level);
    let p = if b[0] + b[1] > 0 { b[0] as f32 / (b[0] + b[1]) as f32 } else { 1.0 };
    let r = b[0] as f32 / (b[0] + b[2]) as f32;
    crowd(s, level, 30.0, 40.0, 280.0, 200.0);
    s.txt(170.0, 262.0, 280.0, &tr("score of the alarm"), 13.0, c(MUTED));
    let rows = [(mark("precision"), p, b[0], b[0] + b[1], ORANGE), (mark("recall"), r, b[0], b[0] + b[2], BLUE)];
    for (i, (w, v, n, of, col)) in rows.iter().enumerate() {
        let y = 50.0 + i as f32 * 105.0;
        let a = if s.n == 1 && i == 1 { 0.25 } else { 1.0 };
        s.txt(410.0, y, 130.0, &tr(w), 17.0, dim(*col, a));
        s.mono(565.0, y, 90.0, &format!("{n} / {of}"), 16.0, dim(INK, a));
        s.fill(345.0, y + 18.0, 265.0, 30.0, 7.0, white(0.06));
        s.fill(345.0, y + 18.0, (265.0 * v).max(1.0), 30.0, 7.0, dim(*col, a));
        s.mono(380.0, y + 33.0, 60.0, &pct(*v), 15.0, dim(INK, a));
    }
    s.result = trf("Precision {} · recall {}", &[&pct(p), &pct(r)]);
}

pub fn benchmark(s: &mut Stage) {
    let n = if s.hands { s.slider(0, 1, &tr("Questions"), &n0(s.v[0]), 10.0, 1000.0).round() } else { [40.0, 40.0, lerp(10.0, 1000.0, s.on(1.0, 3.0)).round()][s.n.min(2)] };
    if s.n == 0 && !s.hands {
        for i in 0..4 {
            let a = s.on(0.4 * i as f32, 0.4);
            let y = 34.0 + i as f32 * 60.0;
            s.card(90.0, y, 460.0, 48.0, BLUE, a);
            s.mono(122.0, y + 24.0, 40.0, &(i + 1).to_string(), 18.0, dim(MUTED, a));
            for j in 0..4 {
                let x = 190.0 + j as f32 * 80.0;
                let pick = [2, 0, 3, 1][i] == j;
                s.ring(x, y + 24.0, 13.0, 1.8, dim(if pick { GOLD } else { MUTED }, a));
                s.txt(x, y + 24.0, 22.0, ["A", "B", "C", "D"][j], 13.0, dim(INK, a));
            }
            s.tick(516.0, y + 24.0, i != 2, s.on(1.4 + 0.4 * i as f32, 0.3));
        }
        return;
    }
    if s.n == 1 && !s.hands {
        s.bars(120.0, 40.0, 400.0, 190.0, &[0.25, 0.62, 0.81], |i| [MUTED, BLUE, TEAL][i]);
        for (i, (w, v)) in [(mark("guessing"), "25%"), (mark("model A"), "62%"), (mark("model B"), "81%")].iter().enumerate() {
            let x = 186.0 + i as f32 * 133.0;
            s.txt(x, 252.0, 126.0, &tr(w), 15.0, c(INK));
            s.mono(x, [168.0, 97.0, 61.0][i], 80.0, v, 16.0, c(INK));
        }
        s.dashed((110.0, 182.5), (530.0, 182.5), dim(GOLD, s.on(1.0, 0.5)));
        return;
    }
    // Two models at 70% and 60%: 95% ranges of the score with n questions.
    let mut e = [0.0; 2];
    for (i, p) in [0.7f32, 0.6].iter().enumerate() {
        e[i] = 1.96 * (p * (1.0 - p) / n).sqrt();
        let y = 80.0 + i as f32 * 90.0;
        let at = |v: f32| 110.0 + v.clamp(0.0, 1.0) * 480.0;
        s.txt(55.0, y, 100.0, &if i == 0 { tr("model A") } else { tr("model B") }, 15.0, c(HUES[i]));
        s.line((at(0.0), y), (at(1.0), y), 1.0, white(0.15));
        s.fill(at(p - e[i]), y - 14.0, at(p + e[i]) - at(p - e[i]), 28.0, 8.0, dim(HUES[i], 0.35));
        s.dot(at(*p), y, 8.0, c(HUES[i]));
    }
    for i in 0..=4 {
        s.mono(110.0 + i as f32 * 120.0, 232.0, 60.0, &format!("{}%", i * 25), 13.0, c(MUTED));
    }
    s.txt(320.0, 266.0, 400.0, &trf("{} questions", &[&n0(n)]), 17.0, c(GOLD));
    let diff = 1.96 * (0.7f32 * 0.3 / n + 0.6 * 0.4 / n).sqrt();
    s.result = if diff < 0.1 { trf("Score ± {} points: A is better", &[&n1(e[0] * 100.0)]) } else { trf("Score ± {} points: too close to call", &[&n1(e[0] * 100.0)]) };
}

// ---- 11 running it ----

const FORMATS: [(&str, &str, bool); 4] = [("safetensors", mark("numbers only, safe to open"), true), ("GGUF", mark("one file, ready for your computer"), true), ("ONNX", mark("moves between programs"), true), ("pickle (.pt, .bin)", mark("can run hidden code when opened in Python"), false)];

pub fn formats(s: &mut Stage) {
    let on = if s.hands {
        let i = s.v[0].round().clamp(0.0, 3.0) as usize;
        s.pick(0, 1, &tr("Format"), FORMATS[i].0, 3)
    } else {
        [9, ((s.t / 2.4) as usize).min(1), 2 + ((s.t / 2.4) as usize).min(1)][s.n.min(2)]
    };
    for (i, (name, what, safe)) in FORMATS.iter().enumerate() {
        let a = s.on(0.3 * i as f32, 0.5) * if on == i || on > 3 { 1.0 } else { 0.35 };
        let y = 22.0 + i as f32 * 66.0;
        let col = if *safe { TEAL } else { PINK };
        s.card(40.0, y, 200.0, 54.0, col, a);
        s.txt(140.0, y + 27.0, 186.0, name, 16.0, dim(INK, a));
        // The same numbers in every box.
        for j in 0..5 {
            s.fill(262.0 + j as f32 * 15.0, y + 14.0, 12.0, 26.0, 2.0, dim(HUES[j], 0.7 * a));
        }
        if !*safe {
            s.txt(349.0, y + 27.0, 24.0, "!", 24.0, dim(PINK, a));
        }
        if s.n > 0 || s.hands {
            s.left(370.0, y + 27.0, 240.0, &tr(what), 14.5, dim(INK, a));
        }
    }
    if on < 4 {
        s.result = format!("{}: {}", FORMATS[on].0, tr(FORMATS[on].1));
    }
}

pub fn memory(s: &mut Stage) {
    const HOLD: [(&str, f32); 4] = [(mark("phone"), 8.0), (mark("laptop"), 16.0), (mark("gaming card"), 24.0), (mark("workstation"), 96.0)];
    let (b, w) = if s.hands {
        let b = s.slider(0, 2, &tr("Parameters (billions)"), &n1(s.v[0]), 0.5, 40.0);
        const BYTES: [f32; 4] = [0.5, 1.0, 2.0, 4.0];
        let i = s.pick(1, 2, &tr("Bytes for each"), &n1(BYTES[(s.v[1].round() as usize).min(3)]), 3);
        (b, BYTES[i])
    } else {
        (7.0, 2.0)
    };
    let size = b * w;
    // A fifth on top for the conversation and the work itself.
    let need = size * if s.n == 2 || s.hands { 1.2 } else { 1.0 };
    if s.n == 1 && !s.hands {
        s.txt(320.0, 60.0, 580.0, &tr("7 billion parameters"), 20.0, dim(TEAL, s.on(0.2, 0.5)));
        s.txt(320.0, 105.0, 400.0, &tr("× 2 bytes each"), 20.0, dim(ORANGE, s.on(1.2, 0.5)));
        s.txt(320.0, 190.0, 500.0, "= 14 GB", 46.0, dim(GOLD, s.on(2.4, 0.6)));
        return;
    }
    for (i, (name, gb)) in HOLD.iter().enumerate() {
        let x = 60.0 + i as f32 * 142.0;
        let h = (gb / 96.0).sqrt() * 190.0;
        let ok = need <= *gb;
        let fill = (need / gb).min(1.0) * h * s.on(0.6 + 0.3 * i as f32, 0.8);
        s.fill(x, 225.0 - h, 100.0, h, 8.0, white(0.06));
        s.fill(x, 225.0 - fill, 100.0, fill.max(1.0), 8.0, dim(if ok { TEAL } else { PINK }, 0.75));
        s.frame(x, 225.0 - h, 100.0, h, 8.0, white(0.25));
        s.mono(x + 50.0, 225.0 - h - 14.0, 100.0, &format!("{} GB", n0(*gb)), 15.0, c(INK));
        s.txt(x + 50.0, 244.0, 134.0, &tr(name), 14.0, c(MUTED));
        s.tick(x + 50.0, 270.0, ok, s.on(1.4 + 0.3 * i as f32, 0.4));
    }
    s.result = trf("{} GB, about {} GB with room to talk", &[&n1(size), &n1(size * 1.2)]);
}

pub const WEIGHTS: [f32; 10] = [0.73, -0.41, 0.12, -0.88, 0.55, -0.07, 0.96, -0.62, 0.31, -0.24];

/// Weights beside a ruler with 2ᵇ even steps from −1 to 1, and the mean distance they move.
pub fn ruler(s: &mut Stage, bits: usize, k: f32) -> f32 {
    let steps = (1usize << bits) - 1;
    let snap = |v: f32| ((v + 1.0) / 2.0 * steps as f32).round() / steps as f32 * 2.0 - 1.0;
    let at = |v: f32| 150.0 - v * 112.0;
    if bits <= 5 {
        for i in 0..=steps {
            let v = i as f32 / steps as f32 * 2.0 - 1.0;
            s.line((70.0, at(v)), (600.0, at(v)), 0.8, white(if bits < 5 { 0.16 } else { 0.09 }));
        }
    }
    s.line((70.0, 34.0), (70.0, 266.0), 1.4, white(0.4));
    for (v, w) in [(1.0, "1"), (0.0, "0"), (-1.0, "−1")] {
        s.mono(46.0, at(v), 36.0, w, 13.0, c(MUTED));
    }
    let mut err = 0.0;
    for (i, v) in WEIGHTS.iter().enumerate() {
        let x = 105.0 + i as f32 * 52.0;
        let q = snap(*v);
        err += (q - v).abs();
        let now = lerp(*v, q, k);
        s.line((x, at(0.0)), (x, at(now)), 2.0, dim(TEAL, 0.5));
        s.ring(x, at(*v), 6.0, 1.4, dim(MUTED, 0.8));
        s.dot(x, at(now), 5.5, c(ORANGE));
    }
    err / WEIGHTS.len() as f32
}

pub fn quantise(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        for (i, (a, col, at)) in [("0.7312", TEAL, 0.2), ("0.73", ORANGE, 1.2), ("0.7", GOLD, 2.2)].iter().enumerate() {
            s.mono(130.0 + i as f32 * 190.0, 130.0, 180.0, a, 40.0 - i as f32 * 4.0, dim(*col, s.on(*at, 0.6)));
            if i > 0 {
                s.txt(35.0 + i as f32 * 190.0 + 4.0, 130.0, 24.0, "≈", 24.0, dim(MUTED, s.on(*at, 0.6)));
            }
        }
        return;
    }
    if s.n == 2 && !s.hands {
        for (i, (w, gb, col)) in [("16 bit", 16.0f32, TEAL), ("8 bit", 8.0, BLUE), ("4 bit", 4.0, ORANGE)].iter().enumerate() {
            let y = 50.0 + i as f32 * 76.0;
            s.txt(75.0, y + 22.0, 110.0, w, 17.0, c(*col));
            s.fill(140.0, y, 440.0 * gb / 16.0 * s.on(0.3 + 0.6 * i as f32, 0.8) + 1.0, 44.0, 8.0, dim(*col, 0.75));
            s.mono(190.0, y + 22.0, 90.0, &format!("{} GB", n0(*gb)), 17.0, dim(INK, s.on(0.8 + 0.6 * i as f32, 0.4)));
        }
        s.txt(420.0, 264.0, 340.0, &tr("a model with 8 billion parameters"), 14.0, c(MUTED));
        return;
    }
    let bits = if s.hands { 1 + s.pick(0, 1, &tr("Bits"), &n0(s.v[0] + 1.0), 7) } else { 3 };
    let e = ruler(s, bits, s.on(1.2, 1.2));
    s.result = trf("{} steps on the ruler, average error {}", &[&(1usize << bits), &format!("{e:.4}")]);
}

/// Licences and whether they allow: private use, selling, changing without sharing back.
const LICENCES: [(&str, [bool; 3]); 4] = [("MIT", [true, true, true]), ("Apache 2.0", [true, true, true]), ("CC BY-NC 4.0", [true, false, true]), ("GPL 3.0", [true, true, false])];

pub fn licences(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        for i in 0..18 {
            let a = s.on(0.08 * i as f32, 0.4);
            let (x, y) = (45.0 + (i % 6) as f32 * 94.0, 34.0 + (i / 6) as f32 * 78.0);
            s.card(x, y, 80.0, 64.0, HUES[(i * 5) % 6], a);
            s.fill(x + 12.0, y + 14.0, 40.0, 7.0, 3.0, dim(INK, 0.6 * a));
            s.fill(x + 12.0, y + 30.0, 56.0, 5.0, 2.0, dim(MUTED, 0.6 * a));
            s.fill(x + 12.0, y + 42.0, 30.0, 5.0, 2.0, dim(MUTED, 0.6 * a));
        }
        return;
    }
    if s.n == 1 && !s.hands {
        s.card(170.0, 20.0, 300.0, 256.0, BLUE, 1.0);
        for (i, w) in [mark("made for"), mark("tested on"), mark("fails when"), mark("licence")].iter().enumerate() {
            let a = s.on(0.5 + 0.6 * i as f32, 0.5);
            let y = 52.0 + i as f32 * 58.0;
            s.left(192.0, y, 250.0, &tr(w), 16.0, dim(HUES[i], a));
            s.fill(192.0, y + 16.0, 220.0, 6.0, 3.0, dim(INK, 0.3 * a));
            s.fill(192.0, y + 27.0, 150.0, 6.0, 3.0, dim(INK, 0.3 * a));
        }
        return;
    }
    let wants = [mark("use it at home"), mark("sell a product with it"), mark("change it and keep that closed")];
    let i = if s.hands {
        let q = s.v[0].round().clamp(0.0, 2.0) as usize;
        s.pick(0, 1, &tr("I want to"), &(q + 1).to_string(), 2)
    } else {
        1
    };
    s.chip(320.0, 34.0, 420.0, &tr(wants[i]), GOLD, 1.0);
    let mut ok = 0;
    for (j, (name, may)) in LICENCES.iter().enumerate() {
        let a = s.on(0.5 + 0.35 * j as f32, 0.5);
        let y = 72.0 + j as f32 * 50.0;
        s.card(140.0, y, 360.0, 40.0, if may[i] { TEAL } else { PINK }, a);
        s.txt(290.0, y + 20.0, 260.0, name, 17.0, dim(INK, a));
        s.tick(466.0, y + 20.0, may[i], a);
        ok += usize::from(may[i]);
    }
    s.result = trf("{} of {} of these licences allow it", &[&ok, &4]);
}

// ---- 12 using it well ----

/// Two groups whose best cut differs: people (score, wanted answer, group).
fn two_groups(share: f32) -> Vec<(f32, bool, usize)> {
    (0..200u32).map(|i| {
        let g = usize::from((i as f32 + 0.5) / 200.0 < share);
        let x = hash01(i, 71);
        (x, x > [0.6, 0.35][g], g)
    }).collect()
}

pub fn bias(s: &mut Stage) {
    let share = if s.hands { s.slider(0, 1, &tr("Share of the small group"), &pct(s.v[0]), 0.02, 0.5) } else { 0.1 };
    let all = two_groups(share);
    // The single cut with the fewest mistakes over everybody.
    let wrong = |cut: f32| all.iter().filter(|p| (p.0 > cut) != p.1).count();
    let cut = (0..=100).map(|i| i as f32 / 100.0).min_by_key(|v| wrong(*v)).unwrap_or(0.5);
    // Tested on a fair crowd: half and half.
    let test = two_groups(0.5);
    let acc = |g: usize| {
        let of: Vec<_> = test.iter().filter(|p| p.2 == g).collect();
        of.iter().filter(|p| (p.0 > cut) == p.1).count() as f32 / of.len() as f32
    };
    let k = s.on(0.2, 1.2);
    let small = (share * 60.0).round() as usize;
    for i in 0..60 {
        let (x, y) = (48.0 + (i % 10) as f32 * 27.0, 48.0 + (i / 10) as f32 * 34.0);
        s.person(x, y, 13.0, if i < small { ORANGE } else { TEAL }, (k * 60.0 - i as f32).clamp(0.0, 1.0));
    }
    s.txt(170.0, 266.0, 280.0, &tr("the examples"), 15.0, c(MUTED));
    if s.n > 0 || s.hands {
        s.arrow((330.0, 140.0), (372.0, 140.0), s.on(0.8, 0.5), 2.2, white(0.5));
        for (g, (w, col)) in [(mark("large group"), TEAL), (mark("small group"), ORANGE)].iter().enumerate() {
            let x = 400.0 + g as f32 * 110.0;
            let v = acc(g);
            let h = 180.0 * v * s.on(1.2 + 0.4 * g as f32, 0.8);
            s.fill(x, 225.0 - h, 76.0, h, 6.0, dim(*col, 0.85));
            s.mono(x + 38.0, 212.0 - h, 80.0, &pct(v), 18.0, c(INK));
            s.txt(x + 38.0, 246.0, 104.0, &tr(w), 14.0, c(*col));
        }
        s.txt(495.0, 274.0, 230.0, &tr("right answers"), 13.0, c(MUTED));
    }
    s.result = trf("Right for the large group {}, for the small one {}", &[&pct(acc(0)), &pct(acc(1))]);
}

pub fn privacy(s: &mut Stage) {
    let home = if s.hands {
        let i = s.v[0].round() as usize;
        s.pick(0, 1, &tr("Where it runs"), &if i == 0 { tr("online") } else { tr("at home") }, 1) == 1
    } else {
        s.n > 0
    };
    s.laptop(150.0, 180.0, 170.0, TEAL, 1.0);
    s.txt(150.0, 128.0, 150.0, &tr("my secret letter"), 14.0, c(INK));
    s.txt(150.0, 222.0, 220.0, &tr("your computer"), 15.0, c(MUTED));
    let a = if home { 0.3 } else { 1.0 };
    for i in 0..3 {
        s.card(450.0, 70.0 + i as f32 * 40.0, 130.0, 34.0, PINK, a);
        s.dot(468.0, 87.0 + i as f32 * 40.0, 4.0, dim(PINK, a));
    }
    s.txt(515.0, 222.0, 220.0, &tr("someone else's computer"), 15.0, dim(MUTED, if home { 0.5 } else { 1.0 }));
    if home {
        s.line((345.0, 50.0), (345.0, 240.0), 4.0, dim(TEAL, s.on(0.4, 0.6)));
        let k = s.turn(3.0) * std::f32::consts::TAU;
        s.dot(150.0 + 104.0 * k.cos(), 130.0 + 72.0 * k.sin(), 4.0, c(GOLD));
    } else {
        for i in 0..5 {
            let k = (s.turn(2.6) + i as f32 / 5.0).fract();
            s.dot(lerp(245.0, 440.0, k), 127.0 - 40.0 * (k * std::f32::consts::PI).sin(), 4.0, c(GOLD));
        }
    }
    if s.n == 2 && !s.hands {
        for (i, w) in [mark("passwords"), mark("health"), mark("secrets")].iter().enumerate() {
            let b = s.on(0.6 + 0.6 * i as f32, 0.5);
            s.chip(130.0 + i as f32 * 190.0, 270.0, 170.0, &tr(w), PINK, b);
        }
    }
    s.result = if home { tr("Nothing leaves your computer") } else { tr("The whole letter is sent") };
}

pub fn safety(s: &mut Stage) {
    if s.hands {
        let p = s.slider(0, 2, &tr("Wrong answers"), &format!("{}%", n1(s.v[0])), 0.1, 10.0);
        let u = 10f32.powi(s.pick(1, 2, &tr("Times used"), &crate::util::thousands(10u64.pow((s.v[1].round() as u32).clamp(1, 6))), 6).max(1) as i32);
        let wrong = p / 100.0 * u;
        for i in 0..400 {
            let bad = (i as f32) < p / 100.0 * 400.0;
            s.fill(60.0 + (i % 40) as f32 * 13.0, 30.0 + (i / 40) as f32 * 22.0, 10.0, 18.0, 2.0, if bad { c(PINK) } else { dim(TEAL, 0.4) });
        }
        s.result = trf("About {} wrong answers", &[&crate::util::thousands(wrong.round() as u64)]);
        return;
    }
    match s.n {
        0 => {
            for i in 0..100 {
                let bad = [23, 71].contains(&i);
                let a = s.on(0.02 * i as f32, 0.2);
                s.fill(70.0 + (i % 20) as f32 * 25.0, 40.0 + (i / 20) as f32 * 40.0, 20.0, 32.0, 3.0, if bad { dim(PINK, a) } else { dim(TEAL, 0.4 * a) });
            }
            s.txt(320.0, 264.0, 500.0, &tr("2 wrong in 100"), 17.0, dim(PINK, s.on(2.4, 0.5)));
        }
        1 => {
            s.net(50.0, 70.0, 130.0, 130.0, &[3, 4, 3], s.turn(2.2) * 1.2);
            s.arrow((200.0, 135.0), (262.0, 135.0), s.on(0.4, 0.6), 2.4, white(0.6));
            s.txt(230.0, 104.0, 110.0, &tr("advice"), 14.0, c(MUTED));
            s.person(330.0, 135.0, 70.0, TEAL, s.on(0.8, 0.6));
            s.arrow((395.0, 135.0), (452.0, 135.0), s.on(1.8, 0.6), 2.4, white(0.6));
            s.chip(535.0, 135.0, 150.0, &tr("decision"), GOLD, s.on(2.2, 0.5));
            s.txt(330.0, 225.0, 260.0, &tr("you"), 16.0, c(TEAL));
        }
        _ => {
            for (i, (w, col)) in [(mark("say that you use it"), TEAL), (mark("check the results"), BLUE), (mark("know how to stop it"), ORANGE)].iter().enumerate() {
                let a = s.on(0.3 + 0.8 * i as f32, 0.6);
                let y = 40.0 + i as f32 * 80.0;
                s.card(120.0, y, 400.0, 60.0, *col, a);
                s.tick(155.0, y + 30.0, true, a);
                s.left(185.0, y + 30.0, 320.0, &tr(w), 18.0, dim(INK, a));
            }
        }
    }
}

// ---- 13 ModelDive ----

const ASK_VIEW: [(&str, &str); 6] = [(mark("What is in this file?"), "Overview"), (mark("Does it fit my computer?"), "Hardware"), (mark("How is it built?"), "Architecture map"), (mark("How does it cut text?"), "Tokenizer"), (mark("Can I talk to it?"), "Chat"), (mark("What is it thinking?"), "Live")];

fn view_name(v: &str) -> String {
    crate::lang::tr_dyn(crate::shell::sidebar::display_name(v))
}

pub fn open_model(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        let k = s.on(0.4, 1.4);
        s.card(250.0, 40.0, 340.0, 200.0, BLUE, 1.0);
        s.fill(250.0, 40.0, 340.0, 24.0, 9.0, dim(BLUE, 0.25));
        if s.n == 0 {
            s.page(lerp(60.0, 380.0, k), lerp(180.0, 100.0, k), 74.0, 90.0, TEAL, 1.0);
            s.txt(420.0, 216.0, 320.0, &tr("drop a model here"), 15.0, dim(MUTED, 1.0 - 0.4 * k));
            s.chip(120.0, 80.0, 180.0, &tr("or: the small demo"), GOLD, s.on(2.4, 0.5));
        } else {
            for (i, (w, v)) in [(mark("kind"), "transformer"), (mark("parameters"), "1.5 B"), (mark("size"), "3.1 GB"), (mark("fits here"), "✓")].iter().enumerate() {
                let a = s.on(0.4 + 0.5 * i as f32, 0.4);
                let y = 90.0 + i as f32 * 38.0;
                s.left(272.0, y, 150.0, &tr(w), 15.0, dim(MUTED, a));
                s.txt(510.0, y, 140.0, v, 16.0, dim(INK, a));
            }
            s.txt(120.0, 140.0, 190.0, &view_name("Overview"), 22.0, c(GOLD));
        }
        return;
    }
    let pick = if s.hands { s.v[0].round().clamp(0.0, 5.0) as usize } else { (s.t / 1.3) as usize % 6 };
    for (i, (q, v)) in ASK_VIEW.iter().enumerate() {
        let y = 18.0 + i as f32 * 45.0;
        let on = i == pick;
        s.card(40.0, y, 300.0, 37.0, if on { GOLD } else { TEAL }, if on { 1.3 } else { 0.5 });
        s.txt(190.0, y + 18.5, 286.0, &tr(q), 15.0, c(INK));
        if on {
            s.arrow((348.0, y + 18.5), (396.0, y + 18.5), 1.0, 2.2, c(GOLD));
        }
        s.txt(500.0, y + 18.5, 200.0, &view_name(v), 15.0, if on { c(GOLD) } else { c(MUTED) });
        if s.click(40.0, y, 300.0, 37.0, &tr(q)) {
            s.v[0] = i as f32;
        }
    }
    s.result = format!("{} → {}", tr(ASK_VIEW[pick].0), view_name(ASK_VIEW[pick].1));
}

pub fn live(s: &mut Stage) {
    let speed = if s.hands { s.slider(0, 1, &tr("Tokens each second"), &n1(s.v[0]), 0.5, 30.0) } else { 2.0 };
    if s.n == 1 && !s.hands {
        // Layers as tilted plates to fly through.
        for i in 0..7 {
            let z = (i as f32 + s.turn(3.0)) / 7.0;
            let k = z * z;
            let (w, h) = (90.0 + 480.0 * k, 40.0 + 220.0 * k);
            s.frame(320.0 - w / 2.0, 145.0 - h / 2.0, w, h, 8.0, dim(HUES[i % 6], (z * 2.0).min(1.0) * (1.0 - z).min(0.25) * 4.0));
            for j in 0..6 {
                let (u, v) = (hash01(j, i as u32) - 0.5, hash01(j, i as u32 + 9) - 0.5);
                s.dot(320.0 + u * w * 0.9, 145.0 + v * h * 0.9, 1.5 + 4.0 * k, dim(HUES[i % 6], (1.0 - z).min(0.25) * 4.0));
            }
        }
        return;
    }
    let words = [mark("The"), mark("cat"), mark("sleeps"), mark("and"), mark("the")];
    let n = if s.hands { 5 } else { 1 + ((s.t / 1.1) as usize).min(4) };
    for (i, w) in words.iter().take(n).enumerate() {
        s.chip(75.0 + i as f32 * 98.0, 40.0, 88.0, &tr(w), HUES[i], 1.0);
    }
    s.net(60.0, 80.0, 230.0, 180.0, &[4, 6, 6, 4], s.turn(1.1) * 1.1);
    let p = calc::softmax(&[2.4 + 0.3 * n as f32, 1.6, 0.9, 0.1], 1.0);
    for (i, (w, v)) in [mark("dog"), mark("moon"), mark("cat"), "."].iter().zip(&p).enumerate() {
        let y = 92.0 + i as f32 * 42.0;
        s.txt(370.0, y + 14.0, 90.0, &if i == 3 { ".".to_string() } else { tr(w) }, 15.0, c(INK));
        s.fill(425.0, y, (150.0 * v).max(2.0), 28.0, 5.0, dim(HUES[i], 0.85));
        s.mono(605.0, y + 14.0, 60.0, &pct(*v), 14.0, c(MUTED));
    }
    if s.n == 2 && !s.hands {
        s.fill(270.0, 262.0, 8.0, 26.0, 2.0, c(GOLD));
        s.fill(284.0, 262.0, 8.0, 26.0, 2.0, c(GOLD));
    }
    s.result = trf("{} seconds to watch each token", &[&n2(1.0 / speed)]);
}

pub fn go_on(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        // Everything learned, as a path of stars.
        let pts: Vec<(f32, f32)> = (0..13).map(|i| (50.0 + i as f32 * 45.0, 215.0 - i as f32 * 11.0 - 26.0 * (i as f32 * 1.1).sin())).collect();
        s.grow(&pts, s.on(0.2, 3.0), 2.0, dim(GOLD, 0.6));
        for (i, p) in pts.iter().enumerate() {
            let a = s.on(0.2 + 0.23 * i as f32, 0.4);
            s.dot(p.0, p.1, 9.0 * a, dim(HUES[i % 6], a));
        }
        return;
    }
    if s.n == 1 && !s.hands {
        s.card(60.0, 40.0, 520.0, 210.0, BLUE, 1.0);
        s.txt(180.0, 72.0, 200.0, &view_name("Attention"), 20.0, c(INK));
        s.chip(335.0, 72.0, 90.0, &tr("Why?"), ORANGE, 0.6 + 0.6 * s.on(2.0, 0.5));
        s.chip(475.0, 72.0, 160.0, &format!("✦ {}", tr("Explain this")), GOLD, 0.6 + 0.6 * s.on(0.8, 0.5));
        s.heat(90.0, 110.0, 15.0, 8, &(0..64).map(|i| if i % 8 > i / 8 { 0.0 } else { hash01(i as u32, 6) }).collect::<Vec<_>>(), TEAL);
        for i in 0..4 {
            s.fill(250.0, 120.0 + i as f32 * 26.0, 280.0 * s.on(1.0 + 0.4 * i as f32, 0.8) * (1.0 - 0.12 * i as f32) + 1.0, 10.0, 5.0, dim(INK, 0.35));
        }
        return;
    }
    // Two models: small and quick, large and clever (figures of a made-up pair).
    let care = if s.hands { s.slider(0, 1, &tr("Quality matters more than speed"), &pct(s.v[0]), 0.0, 1.0) } else { 0.5 };
    let rows = [(mark("size"), 0.2f32, 0.85f32), (mark("speed"), 0.9, 0.35), (mark("quality"), 0.55, 0.9)];
    let mut score = [0.0f32; 2];
    for i in 0..2 {
        let x = 180.0 + i as f32 * 220.0;
        s.txt(x + 90.0, 30.0, 190.0, &if i == 0 { tr("small model") } else { tr("large model") }, 17.0, c(HUES[i]));
        for (j, (_, a, b)) in rows.iter().enumerate() {
            let v = [*a, *b][i];
            let y = 60.0 + j as f32 * 58.0;
            s.fill(x, y, 180.0, 34.0, 7.0, white(0.06));
            s.fill(x, y, 180.0 * v * s.on(0.3 + 0.4 * j as f32, 0.7) + 1.0, 34.0, 7.0, dim(HUES[i], 0.8));
        }
        score[i] = care * [rows[2].1, rows[2].2][i] + (1.0 - care) * [rows[1].1, rows[1].2][i];
        s.mono(x + 90.0, 256.0, 120.0, &n2(score[i]), 24.0, c(if s.hands { GOLD } else { PANEL }));
    }
    for (j, (w, ..)) in rows.iter().enumerate() {
        s.txt(90.0, 77.0 + j as f32 * 58.0, 150.0, &tr(w), 15.0, c(MUTED));
    }
    s.result = if score[0] > score[1] { tr("For you: the small model") } else { tr("For you: the large model") };
}
