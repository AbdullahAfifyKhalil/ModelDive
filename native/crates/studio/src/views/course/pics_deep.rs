//! Training deep networks, and more of what they see. Lessons and their pictures side by side.

use super::calc;
use super::lessons::{l, Lesson};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::thousands;
use modeldive_ui::canvas::Color;
use std::f32::consts::{PI, TAU};

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[("init", "mlp-backprop")];

pub const LESSONS: &[Lesson] = &[
    // ---- 17 train deep networks ----
    l("batches", 17, mark("A handful at a time"),
        &[mark("The model learns from thousands of examples. Should it look at all of them before every single step?"), mark("All at once gives a sure step, but a slow one. One at a time gives quick steps that wobble."), mark("So we take a handful, called a batch. When every example was used once, one epoch is over.")],
        batches, mark("Change the batch size. The model always reads 256 examples in total."), [3.0, 0.0, 0.0, 0.0],
        mark("1,000 examples, batches of 100. How many steps make one epoch?"),
        [(mark("1"), mark("That would be all examples in one batch.")), (mark("10"), mark("Right: 1,000 divided by 100.")), (mark("100"), mark("That is the size of one batch."))], 1, "Train", true),
    l("learning-rate", 17, mark("How big a step"),
        &[mark("The learning rate sets the length of each step. If it is too small, you are still far away after many steps."), mark("If it is too big, every step lands higher on the other side. The loss explodes."), mark("Just right goes down fast and stays calm. Try a few rates, each about three times the last, and keep the best.")],
        learning_rate, mark("Move the learning rate. Find where it begins to explode."), [0.3, 0.0, 0.0, 0.0],
        mark("After a few steps the loss is a huge number. What do you try first?"),
        [(mark("A smaller learning rate"), mark("Yes. The steps jumped out of the valley.")), (mark("More steps"), mark("Each of them would make it worse.")), (mark("A bigger model"), mark("The step size is the problem, not the model."))], 0, "Loss landscape", true),
    l("momentum", 17, mark("A heavy ball"),
        &[mark("Plain descent only feels the slope under its feet. In a small dip it stops."), mark("Momentum remembers the last steps, like a heavy ball. It rolls through small dips."), mark("It also calms a zigzag: steps to and fro cancel out, and steps forward add up.")],
        momentum, mark("Give the ball more momentum until it leaves the small dip."), [0.3, 0.0, 0.0, 0.0],
        mark("What does momentum add to a step?"),
        [(mark("A random push"), mark("Nothing is random here.")), (mark("A look at the whole landscape"), mark("It still sees only the slope where it is.")), (mark("A part of the steps before"), mark("Yes. That is what keeps it rolling."))], 2, "Loss landscape", true),
    l("adam", 17, mark("A step for every weight"),
        &[mark("Some weights sit on a steep slope, others on a flat one. One step size cannot suit them all."), mark("Adam gives each weight its own step. It divides by how large the slopes of this weight usually are."), mark("So steep and flat directions move equally well. Many language models are trained with Adam or a close relative.")],
        adam, mark("Stretch the valley. Compare plain steps with Adam."), [60.0, 40.0, 0.0, 0.0],
        mark("When does Adam help most?"),
        [(mark("When slopes differ a lot between weights"), mark("Yes. Each weight gets a step that fits.")), (mark("When the valley is perfectly round"), mark("There plain steps do very well.")), (mark("When there is only one weight"), mark("Then there is nothing to balance between weights."))], 0, "Train", true),
    l("warm-up", 17, mark("Start slow, end slow"),
        &[mark("At the start the weights are random and the slopes are wild. A big step could do harm."), mark("So the learning rate climbs slowly at first. This is called warm-up."), mark("After the top it falls along a smooth curve. Small steps at the end let the model settle.")],
        warm_up, mark("Drag the top of the curve."), [132.0, 70.0, 0.0, 0.0],
        mark("Why make the steps smaller at the end?"),
        [(mark("To save electricity"), mark("A small step costs as much work as a big one.")), (mark("To settle in the valley and not jump over it"), mark("Right. Near the goal, small steps are best.")), (mark("Because the data runs out"), mark("The data can be read again."))], 1, "Training runs", false),
    l("init", 17, mark("A good start"),
        &[mark("If all weights begin at zero, all neurons of a layer do the same. They get the same correction and stay twins."), mark("So we begin with small random numbers. Now every neuron can become different."), mark("How small? With too little spread the signal dies from layer to layer. With too much it explodes.")],
        init, mark("Change the spread of the random weights. Keep the signal alive."), [0.1, 0.0, 0.0, 0.0],
        mark("Why not begin with all weights at zero?"),
        [(mark("Zero takes more memory"), mark("Every number takes the same space.")), (mark("Computers cannot multiply by zero"), mark("They can, and the result is zero.")), (mark("All neurons would learn the same thing"), mark("Yes. Equal at the start, equal for ever."))], 2, "Algorithms", false),
    l("vanishing", 17, mark("The signal fades"),
        &[mark("When a network learns, the blame walks back from layer to layer. At each layer it is multiplied by a slope."), mark("The S-shaped bend has a slope of one quarter at most. After four layers only 1 part in 256 is left."), mark("So the first layers learn almost nothing. ReLU has slope 1 where it is active, and the signal survives.")],
        vanishing, mark("Add layers and change the slope of each one."), [8.0, 0.5, 0.0, 0.0],
        mark("Each layer halves the signal. What is left after ten layers?"),
        [(mark("About a tenth"), mark("It is halved ten times, not divided by ten.")), (mark("About a thousandth"), mark("Yes: one half, ten times over, is 1 in 1,024.")), (mark("Half"), mark("That is after one layer."))], 1, "Math", true),
    l("residual", 17, mark("A road past the layer"),
        &[mark("In a very deep network the signal must pass through every layer. Each one changes it, and little is left at the end."), mark("A shortcut leads past the layer. What comes out is the input, plus whatever the layer adds."), mark("The way back is free too: the slope is now 1 plus something small. So even a hundred layers can learn.")],
        residual, mark("Switch the shortcuts on and off, and add layers."), [0.0, 20.0, 0.0, 0.0],
        mark("With a shortcut, what does a layer have to learn?"),
        [(mark("Only what to add to its input"), mark("Yes. To change nothing, it just adds zero.")), (mark("To copy the input"), mark("The shortcut already does that.")), (mark("When to switch itself off"), mark("It always runs. It may add very little."))], 0, "Architecture map", true),
    l("norm-layers", 17, mark("Keep it level"),
        &[mark("Inside a network the numbers drift. In one layer they are tiny, in the next they are huge."), mark("A norm layer takes the mean away and divides by the spread. The numbers come out level."), mark("Batch norm compares one neuron over many examples. Layer norm compares the neurons of one example. Language models use this kind, or a simpler form of it.")],
        norm_layers, mark("Shift and stretch what goes in. Look at what comes out."), [1.5, 2.0, 0.0, 0.0],
        mark("Why put norm layers in a network?"),
        [(mark("To make the file smaller"), mark("They even add a few numbers.")), (mark("To remove wrong examples"), mark("They change the scale, not the data.")), (mark("To keep the numbers in a good range"), mark("Yes. Then training stays calm."))], 2, "Architecture map", true),
    l("dropout", 17, mark("Some take a rest"),
        &[mark("A network can lean on a few neurons and let the others sleep. Then it easily learns by heart."), mark("Dropout switches off a random share of the neurons in each training step. The others must learn to do without them."), mark("When the model is in use, all neurons work. Nothing is switched off any more.")],
        dropout, mark("Change the share that rests."), [0.3, 0.0, 0.0, 0.0],
        mark("When is dropout active?"),
        [(mark("Only while the model is used"), mark("Then it would give a different answer each time.")), (mark("Only in training"), mark("Yes. In use, everyone works.")), (mark("Always"), mark("In use you want all the neurons."))], 1, "Train", true),
    l("loss-curves", 17, mark("Read the curves"),
        &[mark("Two curves tell how training goes: the loss on the training pile, and the loss on the validation pile. Here both fall. Good."), mark("If validation turns up while training still falls, the model learns by heart. Stop at the lowest point, or find more data."), mark("If both stay high, the model is too small or learns too slowly. If the curves jump, the steps are too big.")],
        loss_curves, mark("Choose a picture and read the cure."), [1.0, 0.0, 0.0, 0.0],
        mark("Training loss falls, validation loss rises. What now?"),
        [(mark("Train much longer"), mark("Validation would get even worse.")), (mark("Stop, and keep the best point"), mark("Yes. This is called early stopping.")), (mark("Take bigger steps"), mark("The step size is not the problem here."))], 1, "Training runs", false),
    // ---- 5 how AI sees, continued ----
    l("augment", 5, mark("The same cat, turned"),
        &[mark("Do you have only a few pictures? Mirror them, turn them, zoom in. A cat stays a cat."), mark("For the network every version is a new set of numbers. So it cannot learn one picture by heart."), mark("But take care: a 6 turned upside down is a 9. Only make changes that keep the answer true.")],
        augment, mark("Choose a picture and turn it. When does the answer become wrong?"), [0.0, 20.0, 0.0, 0.0],
        mark("You train a model to read road signs. Which change is dangerous?"),
        [(mark("Making it a little darker"), mark("Signs look like that in the evening.")), (mark("Moving it a little to the side"), mark("The sign still means the same.")), (mark("Mirroring it"), mark("Yes. Turn left would become turn right."))], 2, "Train", true),
    l("transfer", 5, mark("Start from someone who can see"),
        &[mark("A network trained on a million pictures already knows edges, curves, fur and wheels."), mark("Keep those layers as they are. This is called freezing. Only the last layer is new, for your own question."), mark("Now a few hundred pictures can be enough. Many real projects begin like this.")],
        transfer, mark("Freeze more parts of a real network, ResNet-18. Count what is left to learn."), [0.0, 0.0, 0.0, 0.0],
        mark("You have 300 photos of leaves. What is a good start?"),
        [(mark("A network that has already learned from many pictures"), mark("Yes. It can see, you only teach it leaves.")), (mark("A new, very large network"), mark("With 300 photos it would learn them by heart.")), (mark("Wait for a million photos"), mark("You do not need that many."))], 0, "Model zoo", false),
    l("detection", 5, mark("Where is it?"),
        &[mark("Not only what, but also where. A detector draws a box around each thing and names it."), mark("How good is a box? Take the area both boxes share, and divide it by the area they cover together."), mark("This number is called IoU. 1 is a perfect fit, 0 is no touch. Often 0.5 already counts as found.")],
        detection, mark("Drag the box onto the cat. Then set its size."), [210.0, 120.0, 110.0, 0.0],
        mark("Two boxes do not touch at all. What is their IoU?"),
        [(mark("0"), mark("Right. They share no area.")), (mark("0.5"), mark("For that they must share a good part.")), (mark("1"), mark("That is a perfect fit."))], 0, "Model zoo", false),
    l("segmentation", 5, mark("Colour every pixel"),
        &[mark("Now every single pixel gets an answer: is it cat, or background?"), mark("The network gives each pixel a chance. A cut-off turns the chances into a clean shape, the mask."), mark("The same idea finds the road for a car, or measures an organ in a scan.")],
        segmentation, mark("Move the cut-off. Which mask fits the cat best?"), [0.8, 0.0, 0.0, 0.0],
        mark("What does segmentation give you that a box does not?"),
        [(mark("The name of the thing"), mark("A box comes with a name as well.")), (mark("The exact shape"), mark("Yes, pixel by pixel.")), (mark("A sharper photo"), mark("The photo stays as it is."))], 1, "Model zoo", false),
    l("patches", 5, mark("A picture read like text"),
        &[mark("A picture can be read almost like a sentence. First cut it into small squares, called patches."), mark("Each patch becomes one list of numbers. The network reads them in a row, like words."), mark("Then every patch looks at all the others. An ear here and an eye there make a cat. This is a vision transformer.")],
        patches, mark("Change the size of the patches in a picture of 224 × 224 pixels."), [1.0, 0.0, 0.0, 0.0],
        mark("You halve the side of each patch. How many patches are there now?"),
        [(mark("Twice as many"), mark("Halved across and halved down: that counts twice.")), (mark("The same number"), mark("Smaller squares, so more of them.")), (mark("Four times as many"), mark("Yes, two across times two down."))], 2, "Attention", true),
];

// ---- helpers ----

/// A size written so that very small and very large ones can be read: "1 / 4,096", "0.25", "81,920".
fn size_of(v: f32) -> String {
    let v = v.max(0.0);
    if v == 0.0 {
        "0".into()
    } else if v < 0.095 {
        let q = 1.0 / v as f64;
        if q < 1e9 { format!("1 / {}", thousands(q.round() as u64)) } else { format!("10^−{:.0}", q.log10()) }
    } else if v < 100.0 {
        n2(v)
    } else if v < 1e9 {
        thousands(v.round() as u64)
    } else {
        format!("10^{:.0}", v.log10())
    }
}
fn normal(i: u32, j: u32) -> f32 {
    (-2.0 * hash01(i, j).max(1e-6).ln()).sqrt() * (TAU * hash01(i, j + 5000)).cos()
}
/// Ellipses of equal height around (cx, cy); radii grow evenly.
fn bowl(s: &mut Stage, o: (f32, f32), rx: f32, ry: f32, n: usize) {
    for i in 1..=n {
        let k = i as f32 / n as f32;
        let p: Vec<(f32, f32)> = (0..=72).map(|j| j as f32 / 72.0 * TAU).map(|g| (o.0 + rx * k * g.cos(), o.1 - ry * k * g.sin())).collect();
        s.poly(&p, 1.5, dim(BLUE, 0.85 - 0.55 * k));
    }
    s.dot(o.0, o.1, 4.5, c(TEAL));
}
/// A walked path up to step `k` (with a fraction), its last point marked.
fn trail(s: &mut Stage, p: &[(f32, f32)], k: f32, col: u32) {
    let n = (k.max(0.0) as usize).min(p.len() - 1);
    for w in p[..=n].windows(2) {
        s.line(w[0], w[1], 1.8, dim(col, 0.65));
    }
    if p.len() <= 45 {
        for q in &p[..n] {
            s.dot(q.0, q.1, 3.0, dim(col, 0.9));
        }
    }
    s.dot(p[n].0, p[n].1, 7.5, c(col));
}

// ---- 17 train deep networks ----

/// 64 examples of a line with noise.
fn sixty_four() -> Vec<(f32, f32)> {
    (0..64u32).map(|i| { let x = hash01(i, 401) * 2.0 - 1.0; (x, 0.3 + 0.8 * x + 0.62 * normal(i, 402)) }).collect()
}
/// Descent on the line's error in batches of `size`, reading `total` examples: the (a, b) walked.
fn sgd(p: &[(f32, f32)], size: usize, total: usize) -> Vec<(f32, f32)> {
    let mut q = (-1.05f32, -0.35f32);
    let mut out = vec![q];
    for step in 0..total / size {
        let b = (0..size).map(|i| p[(step * size + i) % p.len()]);
        let (mut ga, mut gb) = (0.0, 0.0);
        for (x, y) in b {
            let e = q.0 + q.1 * x - y;
            ga += 2.0 * e;
            gb += 2.0 * e * x;
        }
        q = (q.0 - 0.2 * ga / size as f32, q.1 - 0.2 * gb / size as f32);
        out.push(q);
    }
    out
}

fn batches(s: &mut Stage) {
    let data = sixty_four();
    let (ba, bb) = calc::least_squares(&data);
    let o = (330.0, 128.0);
    let at = |q: (f32, f32)| ((o.0 + (q.0 - ba) * 190.0).clamp(34.0, 606.0), (o.1 - (q.1 - bb) * 118.0).clamp(10.0, 290.0));
    if s.hands {
        let e = s.v[0].round().clamp(0.0, 6.0);
        let size = 1usize << s.pick(0, 1, &tr("Batch size"), &(1usize << e as usize).to_string(), 6);
        let o2 = (230.0, 140.0);
        let to = |q: (f32, f32)| { let p = at(q); (p.0 - o.0 + o2.0, p.1 - o.1 + o2.1) };
        bowl(s, o2, 196.0, 212.0 * 0.62, 5);
        let path = sgd(&data, size, 256);
        let pts: Vec<(f32, f32)> = path.iter().map(|q| to(*q)).map(|p| (p.0.clamp(16.0, 440.0), p.1.clamp(8.0, 290.0))).collect();
        trail(s, &pts, pts.len() as f32, ORANGE);
        let end = path[path.len() - 1];
        let over = calc::mse(&data, end.0, end.1) - calc::mse(&data, ba, bb);
        for (i, (w, v)) in [(mark("steps"), path.len() - 1), (mark("examples per step"), size)].iter().enumerate() {
            let y = 70.0 + 100.0 * i as f32;
            s.mono(540.0, y, 160.0, &v.to_string(), 34.0, c(if i == 0 { ORANGE } else { TEAL }));
            s.txt(540.0, y + 38.0, 190.0, &tr(w), 14.0, c(MUTED));
        }
        s.result = trf("{} steps, {} above the lowest loss", &[&(path.len() - 1), &format!("{over:.3}")]);
        return;
    }
    match s.n {
        0 => {
            // A field of examples, all of them asked before one step.
            let k = s.turn(4.2);
            for i in 0..240 {
                let (x, y) = (34.0 + (i % 20) as f32 * 16.5, 40.0 + (i / 20) as f32 * 18.0);
                let lit = (i as f32) < k * 1.15 * 240.0;
                s.fill(x, y, 13.0, 14.0, 3.0, dim(TEAL, if lit { 0.9 } else { 0.2 }));
            }
            s.arrow((378.0, 148.0), (434.0, 148.0), 1.0, 2.2, white(0.5));
            let j = ((k - 0.87) / 0.13).clamp(0.0, 1.0);
            let p = s.plot(446.0, 60.0, 170.0, 170.0, |u| 0.1 + 0.8 * (1.0 - u).powi(2));
            s.poly(&p, 2.6, c(BLUE));
            let q = p[6 + (8.0 * soft(j)) as usize];
            s.dot(q.0, q.1 - 9.0, 9.0, c(ORANGE));
            s.txt(531.0, 258.0, 180.0, &tr("one step"), 16.0, dim(ORANGE, 0.45 + 0.55 * j));
        }
        1 => {
            for g in 0..2 {
                let o2 = (166.0 + 310.0 * g as f32, 138.0);
                bowl(s, o2, 138.0, 96.0, 5);
                let path = sgd(&data, if g == 0 { 64 } else { 1 }, 512);
                let pts: Vec<(f32, f32)> = path.iter().map(|q| (o2.0 + (q.0 - ba) * 96.0, o2.1 - (q.1 - bb) * 74.0)).map(|p| (p.0.clamp(12.0, 628.0), p.1.clamp(8.0, 262.0))).collect();
                let k = if g == 0 { (s.t - 0.6) / 1.1 } else { (s.t - 0.6) * 17.0 };
                trail(s, &pts, k, if g == 0 { GOLD } else { ORANGE });
                s.txt(o2.0, 272.0, 280.0, &if g == 0 { tr("all at once") } else { tr("one at a time") }, 16.0, c(if g == 0 { GOLD } else { ORANGE }));
            }
        }
        _ => {
            let k = s.turn(6.4) * 1.08;
            let now = ((k * 8.0) as usize).min(8);
            for i in 0..64 {
                let b = i / 8;
                let (x, y) = (40.0 + b as f32 * 71.0, 44.0 + (i % 8) as f32 * 20.0);
                let up = if b == now { -4.0 } else { 0.0 };
                s.fill(x, y + up, 52.0, 15.0, 4.0, dim(if b == now { ORANGE } else { TEAL }, if b <= now { 0.9 } else { 0.22 }));
            }
            if now < 8 {
                s.frame(33.0 + now as f32 * 71.0, 32.0, 66.0, 170.0, 9.0, c(ORANGE));
            }
            meter(s, 40.0, 228.0, 549.0, 16.0, k.min(1.0), GOLD);
            s.txt(320.0, 268.0, 400.0, &if k >= 1.0 { tr("one epoch") } else { trf("batch {} of {}", &[&(now + 1).min(8), &8]) }, 17.0, c(GOLD));
        }
    }
}
fn meter(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, v: f32, col: u32) {
    s.fill(x, y, w, h, h * 0.3, white(0.06));
    s.fill(x, y, (w * v.clamp(0.0, 1.0)).max(2.0), h, h * 0.3, dim(col, 0.9));
}

/// Loss after 0..=n steps at `rate` in the valley x² / 2, from a loss of 1.
fn losses(rate: f32, n: usize) -> Vec<f32> {
    (0..=n).map(|i| (1.0 - rate).powi(2 * i as i32)).collect()
}

fn learning_rate(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        let (x, y, w, h) = (60.0, 24.0, 400.0, 220.0);
        s.axes(x, y, w, h);
        for (i, (rate, col, name)) in [(0.02f32, BLUE, mark("too small")), (2.03, PINK, mark("too big")), (0.25, GOLD, mark("just right"))].iter().enumerate() {
            let v = losses(*rate, 24);
            let p: Vec<(f32, f32)> = v.iter().enumerate().map(|(j, q)| (x + j as f32 / 24.0 * w, y + h - q / 2.6 * h)).filter(|q| q.1 > y - 4.0).collect();
            s.grow(&p, s.on(0.5 + 1.2 * i as f32, 1.2), 3.0, c(*col));
            s.txt(552.0, [168.0, 48.0, 226.0][i], 156.0, &tr(name), 16.0, dim(*col, s.on(1.0 + 1.2 * i as f32, 0.5)));
        }
        s.txt(x + w / 2.0, 266.0, 240.0, &tr("steps"), 14.0, c(MUTED));
        s.txt(28.0, 40.0, 50.0, &tr("loss"), 13.5, c(MUTED));
        return;
    }
    let rate = if s.hands { s.slider(0, 1, &tr("Learning rate"), &n2(s.v[0]), 0.02, 2.3) } else { [0.04, 2.12][s.n.min(1)] };
    // The valley and the feet of the walk.
    let (cx, base, half, high) = (178.0, 248.0, 150.0, 222.0);
    let at = |u: f32| (cx + u * half * 0.72, base - u * u * high * 0.518);
    let p: Vec<(f32, f32)> = (-40..=40).map(|i| at(i as f32 / 40.0 * 1.388)).collect();
    s.under(&p, base, dim(BLUE, 0.1));
    s.poly(&p, 2.6, c(BLUE));
    let n = 20;
    let k = if s.hands { n } else { (((s.t - 0.7) / 0.42).max(0.0) as usize).min(n) };
    let mut u = -1.0f32;
    let mut inside = true;
    for _ in 0..k {
        let v = u * (1.0 - rate);
        if v.abs() > 1.388 {
            inside = false;
            break;
        }
        s.line(at(u), at(v), 1.8, dim(GOLD, 0.6));
        s.dot(at(u).0, at(u).1, 3.4, c(GOLD));
        u = v;
    }
    let q = at(u);
    if inside {
        s.dot(q.0, q.1 - 9.0, 10.0, c(ORANGE));
    } else {
        let d = -u.signum();
        s.arrow(q, (q.0.clamp(60.0, 296.0) + d * 40.0, 14.0), 1.0, 3.0, c(PINK));
    }
    // Its loss, step by step.
    let (x, y, w, h) = (384.0, 26.0, 228.0, 220.0);
    s.axes(x, y, w, h);
    let v = losses(rate, n);
    let c1: Vec<(f32, f32)> = v.iter().take(k + 1).take_while(|q| **q < 2.75).enumerate().map(|(i, q)| (x + i as f32 / n as f32 * w, y + h - (q / 2.6).min(1.0) * h)).collect();
    s.poly(&c1, 3.0, c(if rate > 2.0 { PINK } else { GOLD }));
    s.txt(x + w / 2.0, 266.0, 200.0, &tr("steps"), 14.0, c(MUTED));
    s.txt(x + w / 2.0, 14.0, 200.0, &tr("loss"), 14.0, c(MUTED));
    let f = 1.0 - rate;
    s.result = if rate > 2.0 { trf("Distance × {} at each step: it explodes", &[&n2(f)]) } else { trf("Distance × {} at each step. Loss after 20: {}", &[&n2(f), &size_of(v[n])]) };
}

/// A valley with a small dip on the way down.
fn dip(x: f32) -> f32 {
    1.55 * (x - 0.78).powi(2) - 0.12 * (-((x - 0.36) / 0.055).powi(2)).exp() + 0.06
}
fn dip_slope(x: f32) -> f32 {
    3.1 * (x - 0.78) + 0.24 * (x - 0.36) / 0.055f32.powi(2) * (-((x - 0.36) / 0.055).powi(2)).exp()
}
/// `n` steps of descent with momentum `m`.
fn roll(m: f32, n: usize) -> Vec<f32> {
    let (mut x, mut v) = (0.05f32, 0.0f32);
    let mut out = vec![x];
    for _ in 0..n {
        v = m * v - 0.01 * dip_slope(x);
        x += v;
        out.push(x);
    }
    out
}

fn momentum(s: &mut Stage) {
    if s.n == 2 && !s.hands {
        for g in 0..2 {
            let m = [0.0f32, 0.3][g];
            let o = (150.0 + 316.0 * g as f32, 136.0);
            // Slopes x and 12·y: the rings are √12 times wider than high.
            s.dot(o.0 + 50.0, o.1, 4.5, c(TEAL));
            for i in 1..=4 {
                let r = i as f32 * 45.0;
                let p: Vec<(f32, f32)> = (0..=72).map(|j| j as f32 / 72.0 * TAU).map(|a| (o.0 + 50.0 + r * a.cos(), o.1 - r / 12f32.sqrt() * a.sin())).filter(|q| q.0 < o.0 + 146.0 && q.0 > o.0 - 146.0).collect();
                s.poly(&p, 1.4, dim(BLUE, 0.8 - 0.14 * i as f32));
            }
            let (mut q, mut v) = ((-2.0f32, 1.0f32), (0.0f32, 0.0f32));
            let mut pts = vec![q];
            for _ in 0..14 {
                v = (m * v.0 - 0.15 * q.0, m * v.1 - 0.15 * 12.0 * q.1);
                q = (q.0 + v.0, q.1 + v.1);
                pts.push(q);
            }
            let pts: Vec<(f32, f32)> = pts.iter().map(|q| (o.0 + 50.0 + q.0 * 86.0, o.1 - q.1 * 84.0)).collect();
            trail(s, &pts, (s.t - 0.6) / 0.32, if g == 0 { GOLD } else { ORANGE });
            s.txt(o.0 + 10.0, 266.0, 290.0, &if g == 0 { tr("without momentum") } else { tr("with momentum") }, 16.0, c(if g == 0 { GOLD } else { ORANGE }));
        }
        return;
    }
    let m = if s.hands { s.slider(0, 1, &tr("Momentum"), &n2(s.v[0]), 0.0, 0.95) } else { [0.0, 0.85][s.n.min(1)] };
    let (x, y, w, h) = (40.0, 18.0, 560.0, 240.0);
    let at = |u: f32| (x + u / 1.32 * w, y + h - (dip(u) / 1.0).min(1.02) * h);
    let p: Vec<(f32, f32)> = (0..=200).map(|i| at(i as f32 / 200.0 * 1.32)).filter(|q| q.1 >= y - 5.0).collect();
    s.under(&p, y + h, dim(BLUE, 0.12));
    s.poly(&p, 2.6, c(BLUE));
    let path = roll(m, 150);
    let k = if s.hands { 150 } else { (((s.t - 0.6) * 24.0).max(0.0) as usize).min(150) };
    for v in path[..k].iter().step_by(if s.hands { 1 } else { 2 }) {
        let q = at(*v);
        s.dot(q.0, q.1 - 10.0, 2.6, dim(GOLD, 0.6));
    }
    let q = at(path[k]);
    let r = 7.0 + 8.0 * m;
    s.dot(q.0, q.1 - r - 1.0, r, c(ORANGE));
    s.ring(q.0, q.1 - r - 1.0, r, 1.6, white(0.5));
    s.txt(at(0.36).0, y + h + 18.0, 150.0, &tr("small dip"), 14.0, c(MUTED));
    s.txt(at(0.78).0, y + h + 18.0, 170.0, &tr("valley"), 14.0, c(TEAL));
    let end = path[150];
    s.result = if (end - 0.377).abs() < 0.03 { tr("It stops in the small dip") } else if (end - 0.78).abs() < 0.02 { trf("In the valley. Farthest swing past it: {}", &[&n2((path.iter().fold(0.0f32, |a, b| a.max(*b)) - 0.78).max(0.0))]) } else { tr("It left the small dip and is still swinging") };
}

/// Plain steps and Adam on x² / 2 + k·y² / 2 from the same start.
fn two_ways(k: f32, n: usize) -> [Vec<(f32, f32)>; 2] {
    let start = (-2.2f32, 1.0f32);
    // The longest step that stays calm in the steep direction.
    let rate = 0.8f32.min(1.6 / k);
    let mut a = start;
    let mut plain = vec![a];
    let mut b = [start.0, start.1];
    let (mut m, mut v) = ([0.0f32; 2], [0.0f32; 2]);
    let mut own = vec![start];
    for t in 1..=n as i32 {
        a = (a.0 - rate * a.0, a.1 - rate * k * a.1);
        plain.push(a);
        let g = [b[0], k * b[1]];
        for i in 0..2 {
            m[i] = 0.9 * m[i] + 0.1 * g[i];
            v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
            b[i] -= 0.15 * (m[i] / (1.0 - 0.9f32.powi(t))) / ((v[i] / (1.0 - 0.999f32.powi(t))).sqrt() + 1e-8);
        }
        own.push((b[0], b[1]));
    }
    [plain, own]
}

fn adam(s: &mut Stage) {
    if s.n == 1 && !s.hands {
        // Two weights: their slopes, and the step each one gets.
        for (i, (g, name)) in [(3.6f32, mark("steep weight")), (0.3, mark("flat weight"))].iter().enumerate() {
            let y = 74.0 + 128.0 * i as f32;
            let a = s.on(0.2 + 0.4 * i as f32, 0.5);
            s.card(20.0, y - 48.0, 600.0, 104.0, HUES[2 * i], 0.6 * a);
            s.txt(108.0, y - 24.0, 160.0, &tr(name), 15.0, dim(HUES[2 * i], a));
            let len = 170.0 * (g / 3.6);
            // Its slopes of late.
            for j in 0..8u32 {
                let z = g / 3.6 * (0.75 + 0.5 * hash01(j, 5 + i as u32)) * 44.0;
                s.fill(56.0 + 13.0 * j as f32, y + 42.0 - z * a, 9.0, (z * a).max(1.5), 2.0, dim(HUES[2 * i], 0.75));
            }
            s.fill(206.0, y - 1.0, len * a, 12.0, 6.0, dim(HUES[2 * i], 0.85));
            let b = s.on(1.6, 0.7);
            s.mono(428.0, y + 5.0, 90.0, &format!("÷ {}", n1(*g)), 20.0, dim(GOLD, b));
            let e = s.on(2.8, 0.8);
            s.arrow((502.0, y + 5.0), (586.0, y + 5.0), e, 4.0, c(ORANGE));
        }
        s.txt(290.0, 277.0, 200.0, &tr("slope"), 14.0, c(MUTED));
        s.txt(108.0, 277.0, 150.0, &tr("lately"), 14.0, c(MUTED));
        s.txt(544.0, 277.0, 150.0, &tr("step"), 14.0, dim(ORANGE, s.on(2.8, 0.8)));
        return;
    }
    let (k, n) = if s.hands { (s.slider(0, 2, &tr("Stretch"), &format!("× {}", n0(s.v[0])), 1.0, 100.0), s.slider(1, 2, &tr("Steps"), &n0(s.v[1]), 1.0, 60.0).round() as usize) } else { (60.0, 60) };
    let o = (400.0, 138.0);
    let at = |q: (f32, f32)| (o.0 + q.0 * 158.0, o.1 - q.1 * 112.0);
    for i in 1..=6 {
        let r = i as f32 * 0.42;
        let p: Vec<(f32, f32)> = (0..=90).map(|j| j as f32 / 90.0 * TAU).map(|g| at((r * g.cos(), r / k.sqrt() * 1.0 * g.sin()))).filter(|q| q.0 < 626.0 && q.1 > 4.0 && q.1 < 272.0).collect();
        s.poly(&p, 1.4, dim(BLUE, 0.9 - 0.11 * i as f32));
    }
    s.dot(o.0, o.1, 5.0, c(TEAL));
    let [plain, own] = two_ways(k, n);
    let upto = if s.hands { n as f32 } else { (s.t - 0.7) / 0.09 };
    let put = |v: &[(f32, f32)]| v.iter().map(|q| at(*q)).collect::<Vec<_>>();
    trail(s, &put(&plain), upto, PINK);
    if s.n > 0 || s.hands {
        trail(s, &put(&own), upto, GOLD);
    }
    let left = |q: (f32, f32)| (q.0 * q.0 + q.1 * q.1).sqrt();
    s.txt(150.0, 284.0, 270.0, &tr("plain steps"), 15.0, c(PINK));
    if s.n > 0 || s.hands {
        s.txt(490.0, 284.0, 200.0, "Adam", 15.0, c(GOLD));
    }
    s.result = trf("Distance left after {} steps: plain {}, Adam {}", &[&n, &n2(left(plain[n])), &n2(left(own[n]))]);
}

/// The learning rate at step `t` of 1,000: a straight climb, then half a cosine wave down.
fn schedule(t: f32, warm: f32, top: f32) -> f32 {
    if t < warm { top * t / warm } else { top * 0.5 * (1.0 + (PI * (t - warm) / (1000.0 - warm)).cos()) }
}

fn warm_up(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // Two starts on the same rough ground.
        for g in 0..2 {
            let x = 24.0 + 306.0 * g as f32;
            let f = |u: f32| 0.48 + 0.2 * (u * 8.0).cos() + 0.1 * (u * 21.0 + 0.5).sin();
            let p = s.plot(x, 40.0, 286.0, 190.0, f);
            s.under(&p, 230.0, dim(BLUE, 0.12));
            s.poly(&p, 2.6, c(BLUE));
            let k = s.turn(3.6);
            let q = |u: f32| (x + u * 286.0, 230.0 - f(u) * 190.0 - 10.0);
            if g == 0 {
                let j = soft((k * 1.8).min(1.0));
                let (a, b) = (q(0.12), (x + 250.0, 34.0));
                let at = (lerp(a.0, b.0, j), lerp(a.1, b.1, j) - 60.0 * j * (1.0 - j));
                s.curve(a, b, -0.2, j, 2.0, dim(PINK, 0.7));
                s.dot(at.0, at.1, 9.5, c(PINK));
            } else {
                let u = 0.12 + 0.22 * soft((k * 1.5).min(1.0));
                for i in 0..7 {
                    let v = 0.12 + 0.034 * i as f32;
                    if v < u {
                        s.dot(q(v).0, q(v).1, 3.2, dim(TEAL, 0.8));
                    }
                }
                s.dot(q(u).0, q(u).1, 9.5, c(TEAL));
            }
            s.txt(x + 143.0, 262.0, 280.0, &if g == 0 { tr("a big first step") } else { tr("small first steps") }, 16.0, c(if g == 0 { PINK } else { TEAL }));
        }
        return;
    }
    let (x, y, w, h) = (60.0, 20.0, 540.0, 220.0);
    s.axes(x, y, w, h);
    let hand = (s.v[0].clamp(x + 5.4, x + 270.0), s.v[1].clamp(y, y + 200.0));
    let (warm, top) = if s.hands { (((hand.0 - x) / w * 1000.0).max(1.0), (y + h - hand.1) / h) } else { (100.0, 0.86) };
    let at = |t: f32| (x + t / 1000.0 * w, y + h - schedule(t, warm, top) * h);
    // Exactly through the top.
    let mut p: Vec<(f32, f32)> = (0..=20).map(|i| at(warm * i as f32 / 20.0)).collect();
    let climb = p.len();
    p.extend((1..=80).map(|i| at(warm + (1000.0 - warm) * i as f32 / 80.0)));
    let k = if s.hands { 1.0 } else if s.n == 1 { s.on(0.8, 2.6) * climb as f32 / p.len() as f32 } else { lerp(climb as f32 / p.len() as f32, 1.0, s.on(0.6, 3.6)) };
    s.fill(x, y, warm / 1000.0 * w, h, 0.0, dim(TEAL, 0.09));
    if s.hands || s.n == 2 {
        s.under(&p[..=((p.len() - 1) as f32 * k) as usize], y + h, dim(GOLD, 0.1));
    }
    s.grow(&p[..climb], (k * p.len() as f32 / climb as f32).min(1.0), 3.4, c(TEAL));
    if k * p.len() as f32 > climb as f32 {
        let q = (k * p.len() as f32 - climb as f32) / (p.len() - climb) as f32;
        s.grow(&p[climb - 1..], q, 3.4, c(GOLD));
    }
    if !s.hands {
        let q = p[((p.len() - 1) as f32 * k) as usize];
        s.dot(q.0, q.1, 8.0, c(ORANGE));
    }
    for i in 0..=4 {
        s.mono(x + i as f32 / 4.0 * w, 256.0, 70.0, &thousands(i * 250), 13.0, c(MUTED));
    }
    s.txt(330.0, 282.0, 300.0, &tr("steps"), 14.0, c(MUTED));
    s.txt(500.0, 40.0, 210.0, &tr("learning rate"), 15.0, c(MUTED));
    if s.hands {
        s.drag(0, (x + 5.4, y), (x + 270.0, y + 200.0), ORANGE);
    } else if s.n == 1 {
        s.txt(230.0, 150.0, 170.0, &tr("warm-up"), 19.0, dim(TEAL, s.on(1.2, 0.6)));
    }
    s.result = trf("Top {} at step {}. At step 750: {}", &[&format!("{:.4}", top * 0.001), &n0(warm), &format!("{:.5}", schedule(750.0, warm, top) * 0.001)]);
}

/// How large the numbers are after each of ten layers of 48 ReLU neurons with weights of spread
/// 1; a spread of g multiplies layer k by g^k.
fn signal() -> Vec<f32> {
    const N: u32 = 48;
    let mut x: Vec<f32> = (0..N).map(|i| normal(i, 7)).collect();
    let rms = |v: &[f32]| (v.iter().map(|q| q * q).sum::<f32>() / v.len() as f32).sqrt();
    let first = rms(&x);
    let mut size = 1.0f32;
    let mut out = vec![1.0];
    x.iter_mut().for_each(|v| *v /= first);
    for l in 0..10u32 {
        let y: Vec<f32> = (0..N).map(|i| (0..N).map(|j| normal(i * N + j, 20 + l) * x[j as usize]).sum::<f32>().max(0.0)).collect();
        let r = rms(&y).max(1e-9);
        size *= r;
        out.push(size);
        x = y.iter().map(|v| v / r).collect();
    }
    out
}

fn init(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        // Inputs, three neurons, output: the same or different weights.
        let (ins, mids) = ([70.0f32, 150.0, 230.0], [70.0f32, 150.0, 230.0]);
        let go = s.on(1.0, 2.2);
        for (j, my) in mids.iter().enumerate() {
            for (i, iy) in ins.iter().enumerate() {
                let w = if s.n == 0 { 0.0 } else { (hash01((i * 3 + j) as u32, 88) * 2.0 - 1.0) * go };
                let col = if s.n == 0 { MUTED } else if w < 0.0 { PINK } else { ORANGE };
                s.line((102.0, *iy), (278.0, *my), 1.2 + w.abs() * 5.0, dim(col, if s.n == 0 { 0.4 } else { 0.3 + 0.6 * w.abs() }));
            }
            s.line((322.0, *my), (426.0, 150.0), 1.6, white(0.25));
        }
        for y in ins {
            s.dot(80.0, y, 21.0, dim(TEAL, 0.25));
            s.ring(80.0, y, 21.0, 2.2, c(TEAL));
        }
        for (j, y) in mids.iter().enumerate() {
            let col = if s.n == 0 { BLUE } else { [BLUE, GOLD, PURPLE][j] };
            // The dial of each neuron: together, or each its own way.
            let g = if s.n == 0 { 0.8 * (s.t * 0.9).sin() } else { (j as f32 - 1.0) * 1.9 * go + 0.5 * (s.t * (0.7 + 0.35 * j as f32)).sin() };
            s.dot(300.0, *y, 28.0, dim(col, 0.22));
            s.ring(300.0, *y, 28.0, 2.6, c(col));
            s.line((300.0, *y), (300.0 + 20.0 * g.sin(), y - 20.0 * g.cos()), 3.4, c(INK));
        }
        s.dot(448.0, 150.0, 21.0, dim(ORANGE, 0.25));
        s.ring(448.0, 150.0, 21.0, 2.2, c(ORANGE));
        let a = s.on(2.0, 0.6);
        if s.n == 0 {
            s.txt(554.0, 130.0, 150.0, &tr("three twins"), 18.0, dim(BLUE, a));
            s.txt(554.0, 168.0, 150.0, &tr("as good as one"), 14.0, dim(MUTED, a));
        } else {
            s.txt(554.0, 150.0, 150.0, &tr("each one different"), 18.0, dim(GOLD, a));
        }
        return;
    }
    let base = signal();
    let show = |s: &mut Stage, g: f32, x: f32, w: f32, col: u32, a: f32| {
        // A scale of tens: the middle line is the size that came in.
        let (y, h) = (134.0, 104.0);
        s.line((x, y), (x + w, y), 1.4, white(0.35));
        for (i, v) in base.iter().enumerate() {
            let z = ((v.log10() + g.max(1e-6).log10() * i as f32) / 5.0).clamp(-1.0, 1.0) * h * a;
            let step = w / 11.0;
            let bx = x + (i as f32 + 0.16) * step;
            s.fill(bx, if z > 0.0 { y - z } else { y }, step * 0.68, z.abs().max(3.0), 3.0, dim(if i == 0 { TEAL } else { col }, 0.9));
        }
    };
    if s.hands {
        let g = s.slider(0, 1, &tr("Spread of the weights"), &n2(s.v[0]), 0.02, 0.6);
        let last = base[10] * g.powi(10);
        let col = if last < 0.05 { BLUE } else if last > 20.0 { PINK } else { GOLD };
        show(s, g, 40.0, 560.0, col, 1.0);
        for i in 0..=10 {
            s.mono(40.0 + (i as f32 + 0.5) * 560.0 / 11.0, 258.0, 50.0, &i.to_string(), 13.0, c(MUTED));
        }
        s.txt(320.0, 280.0, 300.0, &tr("layer"), 14.0, c(MUTED));
        s.txt(320.0, 16.0, 500.0, &if last < 0.05 { tr("the signal dies") } else if last > 20.0 { tr("the signal explodes") } else { tr("the signal lives") }, 18.0, c(col));
        s.result = trf("After 10 layers: signal × {}", &[&size_of(last)]);
        return;
    }
    for (i, (g, col, name)) in [(0.09f32, BLUE, mark("too small")), (0.204, GOLD, mark("just right")), (0.48, PINK, mark("too big"))].iter().enumerate() {
        let x = 18.0 + 208.0 * i as f32;
        show(s, *g, x, 188.0, *col, s.on(0.4 + 1.1 * i as f32, 1.0));
        s.txt(x + 94.0, 264.0, 190.0, &tr(name), 17.0, c(*col));
    }
}

fn vanishing(s: &mut Stage) {
    // A row of layers; what is left of the blame at each, walking from the right.
    let row = |s: &mut Stage, y: f32, n: usize, slope: f32, lit: f32, col: u32| {
        let w = (560.0 / n as f32).min(112.0);
        let x1 = 320.0 + w * n as f32 / 2.0;
        for i in 0..n {
            let v = slope.powi(i as i32).min(1.6);
            let on = (lit - i as f32).clamp(0.0, 1.0);
            let bw = (w * 0.62).min(46.0);
            let cx = x1 - w * (i as f32 + 0.5);
            s.fill(cx - bw / 2.0, y - 34.0, bw, 68.0, 7.0, white(0.06));
            let h = (68.0 * v * on).min(74.0);
            if h > 0.3 {
                s.fill(cx - bw / 2.0, y + 34.0 - h, bw, h, (h / 3.0).min(7.0), dim(col, 0.35 + 0.6 * v.min(1.0)));
            }
            if i > 0 && w > 40.0 {
                s.arrow((cx + w - bw / 2.0 - 4.0, y), (cx + bw / 2.0 + 4.0, y), on, 1.6 + 1.4 * v.min(1.0), dim(col, 0.4 + 0.5 * v.min(1.0)));
            }
        }
    };
    if s.hands {
        let n = s.slider(0, 2, &tr("Layers"), &n0(s.v[0]), 1.0, 20.0).round() as usize;
        let g = s.slider(1, 2, &tr("Slope of each layer"), &n2(s.v[1]), 0.1, 1.3);
        row(s, 110.0, n + 1, g, 30.0, PINK);
        let left = g.powi(n as i32);
        s.txt(540.0, 166.0, 180.0, &tr("last layer"), 14.0, c(MUTED));
        s.txt(100.0, 166.0, 180.0, &tr("first layer"), 14.0, c(MUTED));
        s.mono(320.0, 220.0, 580.0, &format!("{}{} = {}", n2(g), raised(n), size_of(left)), 30.0, c(GOLD));
        s.result = trf("The first layer gets {} of the blame", &[&size_of(left)]);
        return;
    }
    match s.n {
        0 => {
            let lit = s.on(0.6, 3.6) * 5.0;
            row(s, 126.0, 5, 0.62, lit, PINK);
            for i in 0..4 {
                s.txt(488.0 - 112.0 * i as f32, 74.0, 92.0, &tr("× slope"), 14.0, dim(GOLD, (lit - i as f32 - 0.8).clamp(0.0, 1.0)));
            }
            s.txt(544.0, 188.0, 150.0, &tr("error"), 16.0, c(PINK));
            s.txt(96.0, 188.0, 150.0, &tr("first layer"), 16.0, dim(TEAL, s.on(3.6, 0.6)));
            s.arrow((520.0, 232.0), (120.0, 232.0), s.on(0.6, 3.6), 2.2, dim(PINK, 0.6));
        }
        1 => {
            // The S and its steepest place.
            let (x, y, w, h) = (28.0, 36.0, 190.0, 180.0);
            s.axes(x, y, w, h);
            let p = s.plot(x, y, w, h, |u| calc::sigmoid((u - 0.5) * 11.0));
            s.grow(&p, s.on(0.2, 1.0), 3.0, c(PURPLE));
            let a = s.on(1.2, 0.6);
            let d = 0.25 * 11.0;
            s.line((x + 0.36 * w, y + h * (0.5 + 0.14 * d)), (x + 0.64 * w, y + h * (0.5 - 0.14 * d)), 2.6, dim(GOLD, a));
            s.txt(x + w / 2.0, 244.0, 210.0, &trf("slope {}", &[&"1 / 4"]), 17.0, dim(GOLD, a));
            for i in 0..5 {
                let v = 0.25f32.powi(i);
                let k = s.on(1.6 + 0.7 * i as f32, 0.6);
                let bx = 556.0 - 76.0 * i as f32;
                s.fill(bx, 40.0, 54.0, 176.0, 8.0, white(0.05));
                s.fill(bx, 216.0 - (176.0 * v * k).max(1.5 * k), 54.0, (176.0 * v * k).max(1.5 * k), 5.0, c(PINK));
                s.mono(bx + 27.0, 240.0, 74.0, &if i == 0 { "1".to_string() } else { format!("1/{}", 4u32.pow(i as u32)) }, 17.0, dim(INK, k));
            }
        }
        _ => {
            for (i, (name, g, col)) in [(mark("S-shaped bend"), 0.25f32, PINK), ("ReLU", 1.0, TEAL)].iter().enumerate() {
                let y = 88.0 + 138.0 * i as f32;
                let lit = s.on(0.5 + 1.6 * i as f32, 2.2) * 6.0;
                s.txt(320.0, y - 52.0, 300.0, &if i == 0 { tr(name) } else { name.to_string() }, 16.0, c(*col));
                row(s, y, 6, *g, lit, *col);
            }
        }
    }
}
/// `n` as a small raised number.
fn raised(n: usize) -> String {
    n.to_string().chars().map(|d| ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d.to_digit(10).unwrap_or(0) as usize]).collect()
}

/// The slope a small layer adds at place `i`, between −0.3 and 0.3.
fn bent_slope(i: usize) -> f32 {
    (hash01(i as u32, 611) - 0.5) * 0.6
}

fn residual(s: &mut Stage) {
    if s.n == 1 && !s.hands {
        let y = 176.0;
        s.dot(74.0, y, 24.0, dim(TEAL, 0.25));
        s.ring(74.0, y, 24.0, 2.4, c(TEAL));
        s.mono(74.0, y, 40.0, "x", 21.0, c(INK));
        s.arrow((102.0, y), (208.0, y), 1.0, 2.4, white(0.5));
        s.card(214.0, y - 40.0, 170.0, 80.0, BLUE, 1.0);
        s.txt(299.0, y - 12.0, 150.0, &tr("layer"), 16.0, c(BLUE));
        s.mono(299.0, y + 16.0, 120.0, "f(x)", 18.0, c(INK));
        s.arrow((388.0, y), (446.0, y), 1.0, 2.4, white(0.5));
        s.dot(470.0, y, 20.0, dim(GOLD, 0.25));
        s.ring(470.0, y, 20.0, 2.4, c(GOLD));
        s.mono(470.0, y, 30.0, "+", 24.0, c(INK));
        s.arrow((494.0, y), (536.0, y), 1.0, 2.4, white(0.5));
        s.mono(582.0, y, 92.0, "x + f(x)", 17.0, c(ORANGE));
        // The road past it.
        let p: Vec<(f32, f32)> = [(150.0, y)].into_iter().chain((0..=12).map(|i| i as f32 / 12.0 * PI / 2.0).map(|g| (150.0 + 40.0 * (1.0 - g.cos()), y - 60.0 - 50.0 * g.sin()))).chain((0..=12).map(|i| i as f32 / 12.0 * PI / 2.0).map(|g| (430.0 + 40.0 * g.sin(), y - 60.0 - 50.0 * g.cos()))).chain([(470.0, y - 24.0)]).collect();
        s.grow(&p, s.on(1.0, 1.4), 3.6, c(TEAL));
        s.txt(310.0, 44.0, 260.0, &tr("shortcut"), 16.0, dim(TEAL, s.on(2.0, 0.5)));
        if s.t > 2.4 {
            let u = s.turn(2.2) * (p.len() - 1) as f32;
            let (i, f) = (u as usize, u.fract());
            if i + 1 < p.len() {
                s.dot(lerp(p[i].0, p[i + 1].0, f), lerp(p[i].1, p[i + 1].1, f), 6.5, c(GOLD));
            }
        }
        return;
    }
    let (short, n) = if s.hands {
        let on = s.v[0].round() >= 1.0;
        let on = s.pick(0, 2, &tr("Shortcuts"), &if on { tr("on") } else { tr("off") }, 1) == 1;
        (on, s.slider(1, 2, &tr("Layers"), &n0(s.v[1]), 2.0, 100.0).round() as usize)
    } else {
        (s.n == 2, if s.n == 2 { 100 } else { 12 })
    };
    // Without shortcuts a layer passes its own small slope on; with them, 1 plus that slope.
    let mut left = vec![1.0f32];
    for i in 0..n {
        left.push(left[i] * if short { 1.0 + bent_slope(i) * 0.35 } else { bent_slope(i).abs() + 0.45 });
    }
    let k = if s.hands { 1.0 } else { s.on(0.5, 3.4) };
    let forward = s.n == 0 && !s.hands;
    let show = n.min(100);
    let w = 580.0 / show as f32;
    for i in 0..show {
        // Forward the signal enters at the left, the blame at the right.
        let x = if forward { 30.0 + w * i as f32 } else { 30.0 + w * (show - 1 - i) as f32 };
        let v = left[i + 1].min(1.35);
        let on = (k * show as f32 - i as f32).clamp(0.0, 1.0);
        let bw = (w * 0.72).max(1.6);
        s.fill(x + (w - bw) / 2.0, 84.0, bw, 136.0, (bw / 4.0).min(7.0), white(0.055));
        let h = 100.0 * v * on;
        s.fill(x + (w - bw) / 2.0, 220.0 - h.max(1.2 * on), bw, h.max(1.2 * on), (bw / 4.0).min(5.0), dim(if forward { TEAL } else { PINK }, 0.9));
        if short && show <= 24 {
            s.curve((x + w * 0.96, 80.0), (x + w * 0.04, 80.0), 0.5, on, 1.8, dim(GOLD, 0.85));
        }
    }
    if short && show > 24 {
        s.arrow((610.0, 62.0), (30.0, 62.0), k, 3.0, c(GOLD));
    }
    s.txt(320.0, 30.0, 420.0, &if short { tr("with shortcuts") } else { tr("without shortcuts") }, 17.0, c(if short { GOLD } else { MUTED }));
    s.txt(105.0, 246.0, 170.0, &tr("first layer"), 14.0, c(MUTED));
    s.txt(535.0, 246.0, 170.0, &tr("last layer"), 14.0, c(MUTED));
    s.txt(320.0, 276.0, 400.0, &trf("left at the end: {}", &[&size_of(left[n])]), 16.0, dim(if forward { TEAL } else { PINK }, if s.hands { 1.0 } else { s.on(3.6, 0.6) }));
    s.result = trf("{} layers: {} of the blame reaches the first one", &[&n, &size_of(left[n])]);
}

const EIGHT: [f32; 8] = [0.4, -1.1, 0.9, -0.2, 1.5, -0.7, 0.1, -1.4];

fn norm_layers(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        // The spread of the numbers in four layers in a row.
        for (i, (m, sd)) in [(0.0f32, 1.0f32), (-0.6, 0.22), (1.1, 2.0), (3.0, 3.6)].iter().enumerate() {
            let x = 22.0 + 152.0 * i as f32;
            let a = s.on(0.3 + 0.8 * i as f32, 0.7);
            s.card(x, 22.0, 138.0, 216.0, BLUE, 0.6 * a);
            s.line((x + 10.0, 130.0), (x + 128.0, 130.0), 1.2, white(0.3 * a));
            for (j, v) in EIGHT.iter().enumerate() {
                let z = (v * sd + m) * 15.0 * a;
                let h = z.abs().clamp(1.5, 102.0);
                s.fill(x + 13.0 + 14.2 * j as f32, if z > 0.0 { 130.0 - h } else { 130.0 }, 11.0, h, 2.5, dim(if z > 0.0 { ORANGE } else { PINK }, 0.9 * a));
            }
            s.txt(x + 69.0, 262.0, 140.0, &trf("layer {}", &[&(i + 1)]), 15.0, dim(MUTED, a));
            if i > 0 {
                s.arrow((x - 13.0, 252.0), (x - 1.0, 252.0), 0.0, 1.5, white(0.5));
            }
        }
        return;
    }
    if s.n == 2 && !s.hands {
        // The same table read two ways.
        for g in 0..2 {
            let x = 86.0 + 292.0 * g as f32;
            let sweep = ((s.t / 0.7) as usize) % if g == 0 { 8 } else { 6 };
            for r in 0..6 {
                for j in 0..8 {
                    let v = hash01((r * 8 + j) as u32, 45);
                    let hot = if g == 0 { j == sweep } else { r == sweep };
                    s.fill(x + 29.0 * j as f32, 44.0 + 29.0 * r as f32, 26.0, 26.0, 4.0, dim(if hot { GOLD } else { BLUE }, if hot { 0.5 + 0.5 * v } else { 0.1 + 0.35 * v }));
                }
            }
            if g == 0 {
                s.frame(x + 29.0 * sweep as f32 - 3.0, 41.0, 32.0, 177.0, 6.0, c(GOLD));
            } else {
                s.frame(x - 3.0, 41.0 + 29.0 * sweep as f32, 235.0, 32.0, 6.0, c(GOLD));
            }
            s.txt(x + 115.0, 20.0, 210.0, &tr("neurons"), 14.0, c(MUTED));
            s.txt(x + 115.0, 248.0, 270.0, if g == 0 { "Batch norm" } else { "Layer norm" }, 18.0, c(GOLD));
            s.txt(x + 115.0, 276.0, 280.0, &if g == 0 { tr("one neuron, all examples") } else { tr("one example, all neurons") }, 14.0, c(MUTED));
        }
        s.txt(41.0, 130.0, 78.0, &tr("examples"), 12.5, c(MUTED));
        return;
    }
    let (m, sd) = if s.hands { (s.slider(0, 2, &tr("Shift"), &n1(s.v[0]), -3.0, 3.0), s.slider(1, 2, &tr("Stretch"), &n1(s.v[1]), 0.2, 3.0)) } else { (2.0, 2.2) };
    let raw: Vec<f32> = EIGHT.iter().map(|v| v * sd + m).collect();
    let (rm, rs) = calc::mean_sd(&raw);
    let (k1, k2) = (s.on(1.2, 1.1), s.on(3.0, 1.1));
    for g in 0..2 {
        let x = 26.0 + 340.0 * g as f32;
        let mid = 128.0;
        s.line((x, mid), (x + 248.0, mid), 1.4, white(0.35));
        let vals: Vec<f32> = raw.iter().map(|v| if g == 0 { *v } else { lerp(v - rm * k1, (v - rm) / rs, k2) }).collect();
        for (i, v) in vals.iter().enumerate() {
            let h = (v.abs() * 16.0).clamp(2.0, 112.0);
            s.fill(x + 4.0 + 30.8 * i as f32, if *v > 0.0 { mid - h } else { mid }, 24.0, h, 4.0, dim(if *v > 0.0 { ORANGE } else { PINK }, if g == 0 { 0.55 } else { 0.95 }));
        }
        let (a, b) = calc::mean_sd(&vals);
        s.dashed((x, mid - a.clamp(-6.5, 6.5) * 16.0), (x + 248.0, mid - a.clamp(-6.5, 6.5) * 16.0), c(GOLD));
        s.txt(x + 124.0, 258.0, 280.0, &trf("mean {}, spread {}", &[&n2(a), &n2(b)]), 16.0, c(if g == 0 { MUTED } else { GOLD }));
    }
    s.arrow((290.0, 128.0), (350.0, 128.0), 1.0, 3.0, c(GOLD));
    s.result = trf("In: mean {}, spread {}. Out: always 0 and 1.", &[&n2(rm), &n2(rs)]);
}

fn dropout(s: &mut Stage) {
    let (n, xs) = (9usize, [60.0f32, 220.0, 380.0, 540.0]);
    let count = [4usize, n, n, 2];
    let p = if s.hands { s.slider(0, 1, &tr("Share that rests"), &pct(s.v[0]), 0.0, 0.8) } else { 0.4 };
    let round = if s.hands { 3 } else { (s.t / 1.3) as u32 };
    let rests = |l: usize, i: usize| (s.hands || s.n == 1) && (l == 1 || l == 2) && hash01((l * n + i) as u32, 710 + round) < p;
    let at = |l: usize, i: usize| (xs[l], 20.0 + 224.0 * (i as f32 + 0.5) / count[l] as f32);
    // In the first scene one path carries everything.
    let star = |l: usize, i: usize| [1usize, 4, 2, 0][l] == i;
    let lean = s.n == 0 && !s.hands;
    let k = s.on(0.8, 1.4);
    let off: Vec<Vec<bool>> = (0..4).map(|l| (0..count[l]).map(|i| rests(l, i)).collect()).collect();
    let up = if s.hands { 1.0 / (1.0 - p) } else { 1.0 };
    for l in 0..3 {
        for i in 0..count[l] {
            for j in 0..count[l + 1] {
                if off[l][i] || off[l + 1][j] {
                    continue;
                }
                let h = hash01((l * 97 + i * 13) as u32, j as u32);
                let (w, a, col) = if lean {
                    if star(l, i) && star(l + 1, j) { (1.0 + 6.0 * k, 0.35 + 0.6 * k, GOLD) } else { (0.8, 0.22 - 0.14 * k, BLUE) }
                } else {
                    (0.6 + 1.1 * h * up.min(3.0), 0.16 + 0.34 * h, BLUE)
                };
                s.line(at(l, i), at(l + 1, j), w, dim(col, a));
            }
        }
    }
    let mut rest = 0;
    for l in 0..4 {
        for i in 0..count[l] {
            let q = at(l, i);
            let col = [TEAL, BLUE, BLUE, ORANGE][l];
            if off[l][i] {
                rest += 1;
                s.ring(q.0, q.1, 9.0, 1.4, dim(MUTED, 0.6));
                s.line((q.0 - 4.5, q.1 - 4.5), (q.0 + 4.5, q.1 + 4.5), 1.8, dim(PINK, 0.8));
                s.line((q.0 + 4.5, q.1 - 4.5), (q.0 - 4.5, q.1 + 4.5), 1.8, dim(PINK, 0.8));
            } else {
                let sleepy = lean && !star(l, i) && (l == 1 || l == 2);
                s.dot(q.0, q.1, 10.0, c(PANEL));
                s.dot(q.0, q.1, 10.0, dim(if lean && star(l, i) { GOLD } else { col }, if sleepy { 0.6 - 0.45 * k } else { 0.75 }));
            }
        }
    }
    let words = match (s.hands, s.n) {
        (true, _) => String::new(),
        (_, 0) => tr("two do all the work"),
        (_, 1) => trf("training step {}", &[&(round + 1)]),
        _ => tr("in use: everyone works"),
    };
    s.txt(300.0, 272.0, 500.0, &words, 17.0, c(if lean { GOLD } else if s.n == 1 { PINK } else { TEAL }));
    s.result = trf("{} of {} neurons rest, the others count × {}", &[&rest, &(2 * n), &n2(up)]);
}

const CURES: [(&str, &str); 4] = [
    (mark("both fall"), mark("All is well. Go on.")),
    (mark("validation turns up"), mark("Learning by heart. Stop at the lowest point.")),
    (mark("both stay high"), mark("Too small or too slow. Try a bigger model or bigger steps.")),
    (mark("wild jumps"), mark("The steps are too big. Lower the learning rate.")),
];
/// Training and validation loss at `u` of the way, for each of the four pictures.
fn runs(kind: usize, u: f32) -> (f32, f32) {
    let shake = |j: u32, k: f32| (hash01((u * 60.0).round() as u32, j) - 0.5) * k;
    match kind {
        0 => { let t = 0.1 + 0.8 * (-4.2 * u).exp(); (t + shake(1, 0.02), t + 0.07 * u.sqrt() + shake(2, 0.025)) }
        1 => { let t = 0.04 + 0.86 * (-4.6 * u).exp(); (t + shake(1, 0.02), t + 0.05 + 0.62 * (u - 0.12).max(0.0).powf(1.5) + shake(2, 0.02)) }
        2 => { let t = 0.68 + 0.22 * (-3.0 * u).exp(); (t + shake(1, 0.02), t + 0.04 + shake(2, 0.02)) }
        _ => { let t = 0.45 + 0.35 * (-3.0 * u).exp(); (t + shake(3, 0.62), t + 0.03 + shake(4, 0.66)) }
    }
}
/// The two curves in a box, the first `k` of them. Returns where validation is lowest.
fn curves(s: &mut Stage, kind: usize, x: f32, y: f32, w: f32, h: f32, k: f32) -> (f32, f32) {
    s.axes(x, y, w, h);
    let mut low = (0.0, f32::MAX);
    for (which, col) in [(0, TEAL), (1, PINK)] {
        let p: Vec<(f32, f32)> = (0..=60).map(|i| i as f32 / 60.0).map(|u| {
            let r = runs(kind, u);
            let v = if which == 0 { r.0 } else { r.1 };
            if which == 1 && v < low.1 {
                low = (u, v);
            }
            (x + u * w, y + h - v.clamp(0.0, 1.0) * h)
        }).collect();
        s.grow(&p, k, 2.8, c(col));
    }
    (x + low.0 * w, y + h - low.1 * h)
}

fn loss_curves(s: &mut Stage) {
    let legend = |s: &mut Stage, y: f32| {
        for (i, (w, col)) in [(mark("training"), TEAL), (mark("validation"), PINK)].iter().enumerate() {
            let x = 178.0 + 180.0 * i as f32;
            s.line((x - 26.0, y), (x - 6.0, y), 3.2, c(*col));
            s.left(x + 2.0, y, 130.0, &tr(w), 14.0, c(*col));
        }
    };
    if s.n == 2 && !s.hands {
        for g in 0..2 {
            let x = 40.0 + 300.0 * g as f32;
            curves(s, 2 + g, x, 24.0, 262.0, 178.0, s.on(0.3 + 1.8 * g as f32, 2.0));
            s.txt(x + 131.0, 230.0, 280.0, &tr(CURES[2 + g].0), 17.0, dim(GOLD, s.on(1.4 + 1.8 * g as f32, 0.5)));
        }
        legend(s, 272.0);
        return;
    }
    let kind = if s.hands {
        let i = s.v[0].round().clamp(0.0, 3.0) as usize;
        s.pick(0, 1, &tr("Picture"), &tr(CURES[i].0), 3)
    } else {
        s.n.min(1)
    };
    let (x, y, w, h) = (60.0, 18.0, 540.0, 212.0);
    let k = s.on(0.4, 3.4);
    let low = curves(s, kind, x, y, w, h, k);
    if kind == 1 {
        let a = s.on(3.8, 0.6);
        s.fill(low.0, y, x + w - low.0, h, 0.0, dim(PINK, 0.07 * a));
        s.dashed((low.0, y), (low.0, y + h), dim(GOLD, a));
        s.ring(low.0, low.1, 11.0 + 2.0 * s.beat(1.6), 2.6, dim(GOLD, a));
        s.left(low.0 + 10.0, y + 18.0, 180.0, &tr("stop here"), 16.0, dim(GOLD, a));
    }
    s.txt(30.0, 124.0, 52.0, &tr("loss"), 14.0, c(MUTED));
    s.txt(560.0, 250.0, 120.0, &tr("steps"), 14.0, c(MUTED));
    legend(s, 274.0);
    s.result = tr(CURES[kind].1);
}

// ---- 5 how AI sees, continued ----

/// The brightness of the cat at (x, y) in −1..1 (y down), or none beside it.
fn cat_at(x: f32, y: f32) -> Option<f32> {
    let head = (x / 0.68).powi(2) + ((y - 0.14) / 0.6).powi(2) <= 1.0;
    // Ears: triangles from the head to a tip.
    let ear = |sx: f32| {
        let u = x * sx;
        let k = (y + 0.86) / 0.62;
        (0.0..=1.0).contains(&k) && (u - lerp(0.52, 0.4, k)).abs() < 0.26 * k
    };
    if !head && !ear(1.0) && !ear(-1.0) {
        return None;
    }
    let near = |a: f32, b: f32, ra: f32, rb: f32| ((x - a) / ra).powi(2) + ((y - b) / rb).powi(2) < 1.0;
    if near(0.27, 0.06, 0.1, 0.14) || near(-0.27, 0.06, 0.1, 0.14) {
        return Some(0.06);
    }
    if near(0.0, 0.33, 0.1, 0.07) {
        return Some(0.2);
    }
    if y > 0.36 && near(0.0, 0.42, 0.26, 0.17) {
        return Some(0.98);
    }
    // One dark patch around the right eye and ear, so left and right differ.
    if x > 0.08 && y < 0.3 && near(0.42, -0.2, 0.44, 0.52) {
        return Some(0.42);
    }
    Some(0.75)
}
/// A 6, drawn with a thick pen.
fn six_at(x: f32, y: f32) -> Option<f32> {
    let ring = ((x * x + (y - 0.3).powi(2)).sqrt() - 0.33).abs() < 0.12;
    let r = ((x - 0.52).powi(2) + (y - 0.3).powi(2)).sqrt();
    let stem = (r - 0.85).abs() < 0.12 && y < 0.3 && x < 0.18;
    (ring || stem).then_some(0.95)
}
/// A picture of `n` × `n` pixels, turned by `deg`, mirrored, zoomed; 0.04 is the background.
fn raster(f: fn(f32, f32) -> Option<f32>, n: usize, deg: f32, mirror: bool, zoom: f32) -> Vec<f32> {
    let (sn, cs) = deg.to_radians().sin_cos();
    (0..n * n).map(|i| {
        let u = ((i % n) as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        let v = ((i / n) as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        let (x, y) = ((u * cs + v * sn) / zoom, (v * cs - u * sn) / zoom);
        f(if mirror { -x } else { x }, y).unwrap_or(0.04)
    }).collect()
}
/// The cat as fur-coloured pixels.
fn picture(s: &mut Stage, px: &[f32], n: usize, x: f32, y: f32, w: f32, a: f32) {
    let k = w / n as f32;
    let gap = (k * 0.1).min(1.0);
    s.fill(x - 3.0, y - 3.0, w + 6.0, w + 6.0, 6.0, dim(BLUE, 0.1 * a));
    for (i, v) in px.iter().enumerate() {
        if *v > 0.05 {
            s.fill(x + (i % n) as f32 * k, y + (i / n) as f32 * k, k - gap, k - gap, 1.0, c(ORANGE).mix(c(BG), 1.0 - v).with_alpha(a));
        }
    }
}

fn augment(s: &mut Stage) {
    if s.hands {
        let six = s.v[0].round() >= 1.0;
        let six = s.pick(0, 2, &tr("Picture"), &if six { "6".to_string() } else { tr("cat") }, 1) == 1;
        let deg = s.slider(1, 2, &tr("Turn"), &format!("{}°", n0(s.v[1])), 0.0, 180.0);
        let f = if six { six_at } else { cat_at };
        let (a, b) = (raster(f, 28, 0.0, false, 0.92), raster(f, 28, deg, false, 0.92));
        picture(s, &a, 28, 44.0, 28.0, 220.0, 0.9);
        s.arrow((284.0, 138.0), (348.0, 138.0), 1.0, 3.0, c(GOLD));
        picture(s, &b, 28, 372.0, 28.0, 220.0, 1.0);
        let moved = a.iter().zip(&b).filter(|(p, q)| (*p - *q).abs() > 0.02).count();
        let wrong = six && deg > 120.0;
        s.txt(154.0, 276.0, 240.0, &if six { "6".to_string() } else { tr("cat") }, 19.0, c(TEAL));
        s.txt(482.0, 276.0, 200.0, &if wrong { "9".to_string() } else if six { "6".to_string() } else { tr("cat") }, 19.0, c(if wrong { PINK } else { TEAL }));
        s.tick(590.0, 276.0, !wrong, 1.0);
        s.result = if wrong { trf("{} of {} pixels changed, and now it reads as a 9", &[&moved, &784]) } else { trf("{} of {} pixels changed, and the answer is still true", &[&moved, &784]) };
        return;
    }
    match s.n {
        0 => {
            picture(s, &raster(cat_at, 26, 0.0, false, 0.95), 26, 34.0, 64.0, 172.0, 1.0);
            let ways = [(0.0f32, true, 0.95f32), (18.0, false, 0.9), (-24.0, true, 0.88), (0.0, false, 1.5), (10.0, false, 0.62), (-14.0, false, 1.25)];
            for (i, (deg, mirror, zoom)) in ways.iter().enumerate() {
                let a = s.on(0.9 + 0.5 * i as f32, 0.6);
                let to = (262.0 + (i % 3) as f32 * 122.0, 28.0 + (i / 3) as f32 * 126.0);
                let at = (lerp(90.0, to.0, a), lerp(110.0, to.1, a));
                if a > 0.02 {
                    picture(s, &raster(cat_at, 20, *deg, *mirror, *zoom), 20, at.0, at.1, 108.0, a);
                }
            }
        }
        1 => {
            // The same place in both pictures, as numbers.
            let n = 26;
            let (a, b) = (raster(cat_at, n, 0.0, false, 0.95), raster(cat_at, n, 0.0, true, 0.95));
            for (g, px) in [&a, &b].iter().enumerate() {
                let x = 40.0 + 320.0 * g as f32;
                let k = s.on(0.2 + 1.6 * g as f32, 0.6);
                picture(s, px, n, x, 18.0, 156.0, k);
                let (c0, r0) = (5usize, 9usize);
                let u = 156.0 / n as f32;
                s.frame(x + c0 as f32 * u, 18.0 + r0 as f32 * u, 5.0 * u, 3.0 * u, 2.0, dim(GOLD, k));
                for i in 0..15 {
                    let v = px[(r0 + i / 5) * n + c0 + i % 5];
                    s.cell(x - 14.0 + (i % 5) as f32 * 52.0, 194.0 + (i / 5) as f32 * 32.0, 52.0, 32.0, &n2(v), ORANGE, k);
                }
            }
            s.arrow((222.0, 96.0), (332.0, 96.0), s.on(1.4, 0.6), 2.6, c(GOLD));
        }
        _ => {
            let deg = 180.0 * s.on(1.0, 2.2);
            picture(s, &raster(six_at, 28, 0.0, false, 0.95), 28, 60.0, 34.0, 200.0, 1.0);
            s.curve((280.0, 90.0), (360.0, 90.0), -0.5, s.on(0.8, 0.8), 3.0, c(GOLD));
            picture(s, &raster(six_at, 28, deg, false, 0.95), 28, 380.0, 34.0, 200.0, 1.0);
            s.mono(160.0, 266.0, 80.0, "6", 26.0, c(TEAL));
            let a = s.on(3.0, 0.5);
            s.mono(470.0, 266.0, 80.0, "9", 26.0, dim(PINK, a));
            s.tick(505.0, 266.0, false, a);
        }
    }
}

/// The parts of ResNet-18 and how many numbers each holds; the last one is for 1,000 classes.
const RESNET: [u32; 6] = [9_536, 147_968, 525_568, 2_099_712, 8_393_728, 513_000];

fn transfer(s: &mut Stage) {
    if s.hands {
        let f = s.pick(0, 1, &tr("Frozen parts"), &n0(s.v[0]), 5);
        // The new last part tells two things apart: 512 weights and a bias for each.
        let mut parts = RESNET;
        parts[5] = 1_026;
        let all: u32 = parts.iter().sum();
        let left: u32 = parts[f..].iter().sum();
        for (i, p) in parts.iter().enumerate() {
            let x = 32.0 + 98.0 * i as f32;
            let cold = i < f;
            // Heights on a scale of tens, or the small ones could not be seen.
            let h = ((*p as f32).log10() - 2.5) / 4.6 * 168.0;
            s.fill(x, 200.0 - h, 84.0, h, 7.0, dim(if cold { BLUE } else if i == 5 { GOLD } else { ORANGE }, if cold { 0.28 } else { 0.85 }));
            if cold {
                flake(s, x + 42.0, 200.0 - h / 2.0, 13.0);
            }
            s.mono(x + 42.0, 218.0 + 18.0 * (i % 2) as f32, 110.0, &thousands(*p as u64), 13.5, c(if cold { MUTED } else { INK }));
        }
        s.txt(170.0, 270.0, 260.0, &tr("frozen"), 16.0, dim(BLUE, if f > 0 { 1.0 } else { 0.35 }));
        s.txt(470.0, 270.0, 260.0, &tr("learns"), 16.0, c(ORANGE));
        s.result = trf("{} of {} numbers still learn", &[&thousands(left as u64), &thousands(all as u64)]);
        return;
    }
    match s.n {
        0 => {
            let words = [mark("outlines"), mark("curves"), mark("fur"), mark("wheels")];
            for (i, w) in words.iter().enumerate() {
                let (cx, cy) = (88.0 + 155.0 * i as f32, 122.0);
                let a = s.on(0.3 + 0.8 * i as f32, 0.7);
                s.card(cx - 64.0, cy - 64.0, 128.0, 128.0, HUES[i], 0.8 * a);
                let col = dim(HUES[i], a);
                match i {
                    0 => {
                        for j in 0..5 {
                            let d = -36.0 + 18.0 * j as f32;
                            s.line((cx + d - 12.0, cy + 40.0), (cx + d + 12.0, cy - 40.0), 5.0, col);
                        }
                    }
                    1 => {
                        for j in 0..3 {
                            let r = 18.0 + 15.0 * j as f32;
                            let p: Vec<(f32, f32)> = (0..=24).map(|q| PI * (0.95 + 0.6 * q as f32 / 24.0)).map(|g| (cx + 24.0 + r * 1.3 * g.cos(), cy + 26.0 + r * 1.3 * g.sin())).collect();
                            s.poly(&p, 5.0, col);
                        }
                    }
                    2 => {
                        for j in 0..42u32 {
                            let (x, y) = (cx - 50.0 + (j % 7) as f32 * 16.0, cy - 42.0 + (j / 7) as f32 * 16.0);
                            let g = 1.1 + 0.9 * hash01(j, 3);
                            s.line((x, y), (x + 11.0 * g.cos(), y + 11.0 * g.sin()), 2.4, col);
                        }
                    }
                    _ => {
                        s.ring(cx, cy, 42.0, 8.0, col);
                        s.dot(cx, cy, 9.0, col);
                        for j in 0..6 {
                            let g = j as f32 / 6.0 * TAU + s.t * 0.6;
                            s.line((cx, cy), (cx + 40.0 * g.cos(), cy + 40.0 * g.sin()), 3.0, col);
                        }
                    }
                }
                s.txt(cx, 212.0, 146.0, &tr(w), 17.0, dim(INK, a));
                if i > 0 {
                    s.arrow((cx - 89.0, cy), (cx - 67.0, cy), a, 2.2, white(0.55));
                }
            }
            s.txt(320.0, 262.0, 560.0, &tr("from early layers to later ones"), 15.0, c(MUTED));
        }
        1 => {
            for i in 0..5 {
                let x = 28.0 + 86.0 * i as f32;
                let a = s.on(0.5 + 0.3 * i as f32, 0.6);
                s.fill(x, 76.0, 70.0, 130.0, 9.0, dim(BLUE, 0.4 - 0.12 * a));
                s.frame(x, 76.0, 70.0, 130.0, 9.0, dim(BLUE, 0.6));
                if a > 0.02 {
                    flake(s, x + 35.0, 141.0, 17.0 * a);
                }
            }
            // The old end drops out, a new one slides in.
            let (o, n) = (s.on(2.4, 0.9), s.on(3.3, 0.9));
            s.fill(468.0, 76.0 + 90.0 * o, 70.0, 130.0, 9.0, dim(MUTED, 0.35 * (1.0 - o)));
            s.fill(lerp(640.0, 468.0, n), 76.0, 70.0 * n, 130.0, 9.0, dim(GOLD, 0.9 * n));
            for (i, col) in [TEAL, ORANGE].iter().enumerate() {
                let y = 112.0 + 58.0 * i as f32;
                s.arrow((544.0, y), (578.0, y), n, 2.4, white(0.6 * n));
                s.dot(600.0, y, 14.0, dim(*col, n));
            }
            s.txt(235.0, 238.0, 400.0, &tr("frozen"), 17.0, dim(BLUE, s.on(1.6, 0.5)));
            s.txt(520.0, 238.0, 150.0, &tr("new"), 17.0, dim(GOLD, n));
        }
        _ => {
            // Dots: one stands for 1,000 pictures; a few hundred are less than half a dot.
            let a = s.on(0.2, 1.4);
            for i in 0..1281 {
                if (i as f32) < 1281.0 * a {
                    s.fill(30.0 + (i % 61) as f32 * 6.3, 34.0 + (i / 61) as f32 * 8.6, 4.7, 6.4, 1.2, dim(MUTED, 0.55));
                }
            }
            s.txt(222.0, 242.0, 380.0, &trf("from zero: {} pictures", &[&"1,281,167"]), 16.0, c(MUTED));
            let b = s.on(2.0, 0.7);
            s.fill(520.0 - 2.35, 120.0, 4.7, 6.4 * 0.4, 1.0, dim(GOLD, b));
            s.ring(520.0, 121.0, 16.0 + 6.0 * s.beat(1.8), 2.2, dim(GOLD, b));
            s.txt(530.0, 242.0, 200.0, &trf("yours: {}", &[&"400"]), 16.0, dim(GOLD, b));
            s.txt(320.0, 278.0, 560.0, &trf("one small box is {} pictures", &[&"1,000"]), 13.5, c(MUTED));
        }
    }
}
/// A snowflake: this part is frozen.
fn flake(s: &mut Stage, x: f32, y: f32, r: f32) {
    for i in 0..3 {
        let g = i as f32 * PI / 3.0 + PI / 2.0;
        let d = (g.cos(), g.sin());
        s.line((x - r * d.0, y - r * d.1), (x + r * d.0, y + r * d.1), 2.2, c(INK));
        for e in [-1.0f32, 1.0] {
            let q = (x + e * r * 0.62 * d.0, y + e * r * 0.62 * d.1);
            for t in [-0.7f32, 0.7] {
                let h = g + t + if e < 0.0 { PI } else { 0.0 };
                s.line(q, (q.0 + r * 0.36 * h.cos(), q.1 + r * 0.36 * h.sin()), 1.8, c(INK));
            }
        }
    }
}

type Box4 = (f32, f32, f32, f32);
/// Area both boxes share, over the area they cover together: (shared, covered, ratio).
fn iou(a: Box4, b: Box4) -> (f32, f32, f32) {
    let w = ((a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0)).max(0.0);
    let h = ((a.1 + a.3).min(b.1 + b.3) - a.1.max(b.1)).max(0.0);
    let all = a.2 * a.3 + b.2 * b.3 - w * h;
    (w * h, all, w * h / all.max(1e-6))
}
fn ball(s: &mut Stage, x: f32, y: f32, r: f32) {
    s.dot(x, y, r, c(PINK));
    s.ring(x, y, r * 0.62, 3.0, white(0.65));
    s.dot(x, y, r * 0.2, white(0.65));
}
fn boxed(s: &mut Stage, b: Box4, col: u32, a: f32) {
    s.fill(b.0, b.1, b.2, b.3, 3.0, dim(col, 0.1 * a));
    for d in [0.0, 1.2] {
        s.frame(b.0 - d, b.1 - d, b.2 + 2.0 * d, b.3 + 2.0 * d, 3.0, dim(col, a));
    }
}

fn detection(s: &mut Stage) {
    let cat = raster(cat_at, 30, 0.0, false, 0.98);
    if s.n == 0 && !s.hands {
        s.fill(20.0, 206.0, 600.0, 76.0, 10.0, white(0.05));
        picture_bare(s, &cat, 30, 90.0, 74.0, 176.0);
        ball(s, 474.0, 200.0, 40.0);
        // The boxes close in on what they found.
        for (i, (b, word, col)) in [((96.0, 82.0, 164.0, 152.0), mark("cat"), TEAL), ((430.0, 156.0, 88.0, 88.0), mark("ball"), GOLD)].iter().enumerate() {
            let k = s.on(0.8 + 1.4 * i as f32, 1.1);
            if k > 0.01 {
                let g = 90.0 * (1.0 - k);
                boxed(s, (b.0 - g * 0.8, b.1 - g * 0.6, b.2 + g * 1.6, b.3 + g * 1.2), *col, k);
                let a = s.on(1.9 + 1.4 * i as f32, 0.4);
                s.fill(b.0 + b.2 / 2.0 - 56.0, b.1 - 32.0, 112.0, 27.0, 6.0, dim(*col, 0.25 * a));
                s.txt(b.0 + b.2 / 2.0, b.1 - 18.5, 104.0, &tr(word), 16.0, dim(INK, a));
            }
        }
        return;
    }
    let truth: Box4 = if s.hands { (236.0, 62.0, 142.0, 134.0) } else { (110.0, 52.0, 150.0, 142.0) };
    let mine: Box4 = if s.hands {
        let size = s.slider(2, 1, &tr("Size"), &n0(s.v[2]), 40.0, 220.0);
        let q = (s.v[0].clamp(60.0, 420.0), s.v[1].clamp(40.0, 240.0));
        (q.0 - size / 2.0, q.1 - size * 0.472, size, size * 0.944)
    } else if s.n == 1 {
        (170.0, 88.0, 150.0, 142.0)
    } else {
        let k = 0.5 + 0.5 * (s.t * 0.7 + 0.6).cos();
        (110.0 + 190.0 * k, 52.0 + 60.0 * k, 150.0, 142.0)
    };
    picture_bare(s, &cat, 30, truth.0 - 5.0, truth.1 - 7.0, truth.2 + 12.0);
    let (shared, all, v) = iou(truth, mine);
    boxed(s, truth, TEAL, 0.9);
    boxed(s, mine, ORANGE, 1.0);
    let both = (truth.0.max(mine.0), truth.1.max(mine.1));
    let end = ((truth.0 + truth.2).min(mine.0 + mine.2), (truth.1 + truth.3).min(mine.1 + mine.3));
    let k = if s.n == 1 { s.on(1.0, 0.7) } else { 1.0 };
    if shared > 0.0 {
        s.fill(both.0, both.1, end.0 - both.0, end.1 - both.1, 2.0, dim(GOLD, 0.45 * k));
    }
    if s.hands {
        s.drag(0, (60.0, 40.0), (420.0, 240.0), ORANGE);
    }
    if s.n == 1 && !s.hands {
        // Shared over covered, as shapes.
        let u = 0.42;
        let place = |b: Box4, y: f32| (452.0 + (b.0 - 110.0) * u, y + (b.1 - 52.0) * u, b.2 * u, b.3 * u);
        s.frame(both.0 * u + 452.0 - 110.0 * u, 34.0 + (both.1 - 52.0) * u, (end.0 - both.0) * u, (end.1 - both.1) * u, 2.0, dim(GOLD, k));
        s.fill(both.0 * u + 452.0 - 110.0 * u, 34.0 + (both.1 - 52.0) * u, (end.0 - both.0) * u, (end.1 - both.1) * u, 2.0, dim(GOLD, 0.6 * k));
        let e = s.on(2.0, 0.6);
        s.line((436.0, 122.0), (556.0, 122.0), 3.0, white(0.6 * e));
        let f = s.on(2.6, 0.7);
        for b in [truth, mine] {
            let q = place(b, 136.0);
            s.fill(q.0, q.1, q.2, q.3, 2.0, c(BLUE).with_alpha(0.75 * f));
        }
        s.mono(596.0, 122.0, 74.0, &format!("= {}", n2(v)), 18.0, dim(GOLD, s.on(3.6, 0.5)));
        s.txt(150.0, 268.0, 250.0, &trf("shared {}", &[&thousands(shared.round() as u64)]), 15.0, dim(GOLD, k));
        s.txt(420.0, 268.0, 270.0, &trf("together {}", &[&thousands(all.round() as u64)]), 15.0, dim(BLUE, f));
        return;
    }
    s.txt(540.0, 44.0, 150.0, "IoU", 18.0, c(MUTED));
    s.mono(540.0, 84.0, 160.0, &n2(v), 38.0, c(if v >= 0.5 { TEAL } else { PINK }));
    s.fill(526.0, 118.0, 28.0, 140.0, 7.0, white(0.06));
    s.fill(526.0, 258.0 - 140.0 * v, 28.0, (140.0 * v).max(2.0), 7.0, c(if v >= 0.5 { TEAL } else { PINK }));
    s.dashed((512.0, 188.0), (568.0, 188.0), c(GOLD));
    s.mono(594.0, 188.0, 44.0, "0.5", 15.0, c(GOLD));
    s.txt(540.0, 278.0, 190.0, &if v >= 0.5 { tr("found") } else { tr("not found") }, 16.0, c(if v >= 0.5 { TEAL } else { PINK }));
    s.result = trf("Shared {} of {} together: IoU {}", &[&thousands(shared.round() as u64), &thousands(all.round() as u64), &n2(v)]);
}
/// The picture without its ground.
fn picture_bare(s: &mut Stage, px: &[f32], n: usize, x: f32, y: f32, w: f32) {
    let k = w / n as f32;
    for (i, v) in px.iter().enumerate() {
        if *v > 0.05 {
            s.fill(x + (i % n) as f32 * k, y + (i / n) as f32 * k, k + 0.3, k + 0.3, 0.0, c(ORANGE).mix(c(BG), 1.0 - v));
        }
    }
}

const SEG: usize = 26;
/// Which pixels are cat, and the chance a (made-up) network gives each: right in the middle of
/// things, unsure at the edges, a little noisy.
fn chances() -> (Vec<bool>, Vec<f32>) {
    let truth: Vec<bool> = raster(cat_at, SEG, 0.0, false, 0.92).iter().map(|v| *v > 0.05).collect();
    let n = SEG as i32;
    let ch = (0..n * n).map(|i| {
        let (r, q) = (i / n, i % n);
        let (mut sum, mut m) = (0.0, 0.0);
        for dr in -2..=2 {
            for dq in -2..=2 {
                if (0..n).contains(&(r + dr)) && (0..n).contains(&(q + dq)) {
                    m += 1.0;
                    sum += f32::from(u8::from(truth[((r + dr) * n + q + dq) as usize]));
                }
            }
        }
        (0.05 + 0.9 * sum / m + (hash01(i as u32, 820) - 0.5) * 0.36).clamp(0.01, 0.99)
    }).collect();
    (truth, ch)
}
/// How well the mask at `cut` fits: (cat pixels in the mask, IoU).
fn fit_of(truth: &[bool], ch: &[f32], cut: f32) -> (usize, f32) {
    let both = truth.iter().zip(ch).filter(|(t, v)| **t && **v >= cut).count();
    let any = truth.iter().zip(ch).filter(|(t, v)| **t || **v >= cut).count();
    (ch.iter().filter(|v| **v >= cut).count(), both as f32 / any.max(1) as f32)
}

fn segmentation(s: &mut Stage) {
    let (truth, ch) = chances();
    let cat = raster(cat_at, SEG, 0.0, false, 0.92);
    let mask = |s: &mut Stage, x: f32, y: f32, w: f32, upto: f32, f: &dyn Fn(usize) -> Color| {
        let k = w / SEG as f32;
        for i in 0..SEG * SEG {
            if (i as f32) < upto * (SEG * SEG) as f32 {
                s.fill(x + (i % SEG) as f32 * k, y + (i / SEG) as f32 * k, k - 0.8, k - 0.8, 1.2, f(i));
            }
        }
    };
    if s.n == 0 && !s.hands {
        picture(s, &cat, SEG, 36.0, 24.0, 240.0, 1.0);
        s.arrow((296.0, 144.0), (346.0, 144.0), 1.0, 2.6, c(GOLD));
        s.fill(361.0, 21.0, 246.0, 246.0, 6.0, white(0.04));
        let k = s.on(0.6, 4.0);
        mask(s, 364.0, 24.0, 240.0, k, &|i| dim(if truth[i] { TEAL } else { PURPLE }, if truth[i] { 0.95 } else { 0.35 }));
        let i = ((k * (SEG * SEG) as f32) as usize).min(SEG * SEG - 1);
        if k < 1.0 {
            let u = 240.0 / SEG as f32;
            for x in [36.0, 364.0] {
                s.frame(x + (i % SEG) as f32 * u - 2.0, 24.0 + (i / SEG) as f32 * u - 2.0, u + 4.0, u + 4.0, 2.0, c(GOLD));
            }
        }
        s.txt(420.0, 284.0, 110.0, &tr("cat"), 15.0, c(TEAL));
        s.txt(540.0, 284.0, 130.0, &tr("background"), 15.0, c(PURPLE));
        return;
    }
    if s.n == 2 && !s.hands {
        let k = s.on(1.2, 1.6);
        // A street seen from a car.
        let (x, y, w) = (24.0, 24.0, 330.0);
        let tint = |a: u32, k: f32| c(MUTED).mix(c(a), k);
        s.fill(x, y, w, 110.0, 6.0, tint(BLUE, k).with_alpha(0.35));
        s.fill(x, y + 108.0, w, 110.0, 0.0, tint(PURPLE, k).with_alpha(0.35));
        s.under(&[(x + 40.0, y + 218.0), (x + 150.0, y + 108.0), (x + 180.0, y + 108.0), (x + 290.0, y + 218.0)], y + 218.0, tint(TEAL, k).with_alpha(0.9));
        for i in 0..4 {
            let u = (i as f32 + s.turn(1.4)) / 4.0;
            let v = u * u;
            s.fill(x + 165.0 - 1.0 - 3.0 * v, y + 110.0 + 100.0 * v, 2.0 + 6.0 * v, 4.0 + 14.0 * v, 1.0, white(0.75));
        }
        let (cx, cy) = (x + 214.0, y + 152.0);
        s.fill(cx - 30.0, cy - 12.0, 60.0, 24.0, 6.0, tint(ORANGE, k));
        s.fill(cx - 20.0, cy - 28.0, 40.0, 20.0, 7.0, tint(ORANGE, k));
        s.dot(cx - 17.0, cy + 13.0, 7.0, c(BG));
        s.dot(cx + 17.0, cy + 13.0, 7.0, c(BG));
        for (i, (word, col)) in [(mark("road"), TEAL), (mark("car"), ORANGE)].iter().enumerate() {
            s.txt(x + 100.0 + 130.0 * i as f32, 266.0, 124.0, &tr(word), 16.0, dim(*col, k));
        }
        // A scan, one organ coloured and measured by its pixels.
        let (ox, oy) = (500.0, 132.0);
        let e = s.on(3.0, 1.2);
        for (rx, ry, a) in [(108.0f32, 94.0f32, 0.16f32), (92.0, 80.0, 0.12)] {
            let p: Vec<(f32, f32)> = (0..=60).map(|i| PI + PI * i as f32 / 60.0).map(|g| (ox + rx * g.cos(), oy + ry * g.sin())).collect();
            let q: Vec<(f32, f32)> = (0..=60).map(|i| PI - PI * i as f32 / 60.0).map(|g| (ox + rx * g.cos(), oy + ry * g.sin())).collect();
            s.under(&p, oy, white(a));
            s.under(&q, oy, white(a));
        }
        let mut n = 0;
        for i in 0..900 {
            let (u, v) = ((i % 30) as f32 * 6.0 - 87.0, (i / 30) as f32 * 6.0 - 87.0);
            let organ = ((u + 26.0) / 44.0).powi(2) + ((v + 6.0) / 34.0).powi(2) < 1.0 && ((u - 16.0) / 30.0).powi(2) + ((v - 26.0) / 26.0).powi(2) > 1.0;
            if organ {
                n += 1;
                s.fill(ox + u - 2.6, oy + v - 2.6, 5.2, 5.2, 1.0, c(MUTED).mix(c(GOLD), e));
            }
        }
        s.txt(ox, 266.0, 230.0, &trf("{} pixels", &[&n]), 16.0, dim(GOLD, e));
        return;
    }
    let cut = if s.hands { s.slider(0, 1, &tr("Cut-off"), &pct(s.v[0]), 0.05, 0.95) } else { 0.5 };
    // The chances, then the mask they become.
    let (x, y, w) = (36.0, 20.0, 236.0);
    s.fill(x - 3.0, y - 3.0, w + 6.0, w + 6.0, 6.0, white(0.04));
    mask(s, x, y, w, 1.0, &|i| dim(BLUE, 0.06 + 0.94 * ch[i]));
    s.arrow((288.0, 138.0), (334.0, 138.0), 1.0, 2.6, c(GOLD));
    let k = s.on(1.4, 2.0);
    let level = lerp(0.98, cut, k);
    let x2 = 348.0;
    s.fill(x2 - 3.0, y - 3.0, w + 6.0, w + 6.0, 6.0, white(0.04));
    mask(s, x2, y, w, 1.0, &|i| {
        let on = ch[i] >= level;
        match (on, truth[i]) { (true, true) => c(TEAL), (true, false) => c(PINK), (false, true) if s_hands(cut, level) => dim(GOLD, 0.35), _ => white(0.03) }
    });
    s.txt(x + w / 2.0, 278.0, 260.0, &tr("chance of cat"), 15.0, c(BLUE));
    s.txt(x2 + w / 2.0, 278.0, 260.0, &trf("mask from {}", &[&pct(level)]), 15.0, c(TEAL));
    let (n, v) = fit_of(&truth, &ch, cut);
    if s.hands {
        s.txt(611.0, 104.0, 48.0, "IoU", 14.0, c(MUTED));
        s.mono(611.0, 130.0, 52.0, &n2(v), 18.0, c(GOLD));
    }
    s.result = trf("{} pixels in the mask, {} are cat. IoU {}", &[&n, &truth.iter().filter(|t| **t).count(), &n2(v)]);
}
/// Missed pixels are shown once the cut-off has arrived.
fn s_hands(cut: f32, level: f32) -> bool {
    (cut - level).abs() < 0.01
}

fn patches(s: &mut Stage) {
    let n = 32;
    let cat = raster(cat_at, n, 0.0, false, 0.95);
    if s.hands {
        let sizes = [8usize, 16, 32, 56];
        let i = s.v[0].round().clamp(0.0, 3.0) as usize;
        let size = sizes[s.pick(0, 1, &tr("Side of a patch"), &sizes[i].to_string(), 3)];
        let side = 224 / size;
        picture(s, &cat, n, 40.0, 16.0, 256.0, 1.0);
        for j in 0..=side {
            let d = 256.0 * j as f32 / side as f32;
            s.line((40.0 + d, 16.0), (40.0 + d, 272.0), 1.2, dim(GOLD, 0.75));
            s.line((40.0, 16.0 + d), (296.0, 16.0 + d), 1.2, dim(GOLD, 0.75));
        }
        let count = side * side;
        for (j, (w, v)) in [(mark("patches"), thousands(count as u64)), (mark("numbers in each"), thousands((size * size * 3) as u64)), (mark("pairs to compare"), thousands((count * count) as u64))].iter().enumerate() {
            let y = 48.0 + 86.0 * j as f32;
            s.mono(470.0, y, 280.0, v, 28.0, c([GOLD, TEAL, PINK][j]));
            s.txt(470.0, y + 30.0, 290.0, &tr(w), 14.0, c(MUTED));
        }
        s.result = trf("{} × {} = {} patches", &[&side, &side, &count]);
        return;
    }
    let g = 4usize;
    let part = |k: usize| -> Vec<f32> { (0..64).map(|i| cat[(k / g * 8 + i / 8) * n + k % g * 8 + i % 8]).collect() };
    match s.n {
        0 => {
            // The picture comes apart into sixteen squares.
            let gap = 14.0 * s.on(1.0, 1.6);
            for k in 0..16 {
                let (x, y) = (207.0 + (k % g) as f32 * (56.0 + gap) - 1.5 * gap, 34.0 + (k / g) as f32 * (56.0 + gap) - 1.5 * gap + 1.0);
                picture(s, &part(k), 8, x, y, 56.0, 1.0);
                s.frame(x - 2.0, y - 2.0, 60.0, 60.0, 4.0, dim(GOLD, s.on(0.5, 0.6)));
            }
        }
        1 => {
            let k = s.on(0.4, 2.2);
            for i in 0..16 {
                let from = (250.0 + (i % g) as f32 * 36.0, 20.0 + (i / g) as f32 * 36.0);
                let to = (24.0 + i as f32 * 37.4, 62.0);
                let u = soft((k * 1.6 - 0.04 * i as f32).clamp(0.0, 1.0));
                let q = (lerp(from.0, to.0, u), lerp(from.1, to.1, u));
                picture(s, &part(i), 8, q.0, q.1, 31.0, 1.0);
                // Its list of numbers: the first means of its rows.
                let a = s.on(2.4 + 0.1 * i as f32, 0.5);
                let px = part(i);
                for r in 0..8 {
                    let v = px[r * 8..r * 8 + 8].iter().sum::<f32>() / 8.0;
                    s.fill(to.0, 126.0 + 15.0 * r as f32, 31.0, 12.0, 2.5, dim(TEAL, (0.12 + 0.85 * v) * a));
                }
                s.mono(to.0 + 15.5, 264.0, 37.0, &(i + 1).to_string(), 13.0, dim(MUTED, a));
            }
        }
        _ => {
            let w = 60.0;
            let at = |k: usize| (200.0 + (k % g) as f32 * w + w / 2.0, 24.0 + (k / g) as f32 * w + w / 2.0);
            for k in 0..16 {
                let q = at(k);
                picture(s, &part(k), 8, q.0 - 26.0, q.1 - 26.0, 52.0, 0.9);
            }
            // One patch asks all the others; the ones that make a cat answer louder.
            let from = [3usize, 5, 9][((s.t / 2.6) as usize) % 3];
            let k = s.on(0.5, 1.2);
            for j in 0..16 {
                if j != from {
                    let strong = [0usize, 3, 5, 6, 9, 10].contains(&j);
                    let (a, b) = (at(from), at(j));
                    s.line(a, (lerp(a.0, b.0, k), lerp(a.1, b.1, k)), if strong { 3.2 } else { 1.0 }, dim(GOLD, if strong { 0.85 } else { 0.28 }));
                }
            }
            let q = at(from);
            s.frame(q.0 - 29.0, q.1 - 29.0, 58.0, 58.0, 5.0, c(GOLD));
            let a = s.on(2.0, 0.6);
            s.arrow((452.0, 144.0), (500.0, 144.0), a, 2.6, white(0.6));
            s.card(510.0, 116.0, 110.0, 56.0, TEAL, a);
            s.txt(565.0, 144.0, 98.0, &tr("cat"), 20.0, dim(INK, a));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_told_numbers_are_true() {
        assert_eq!(RESNET.iter().sum::<u32>(), 11_689_512);
        assert!((0.25f32.powi(4) - 1.0 / 256.0).abs() < 1e-9 && size_of(0.5f32.powi(10)) == "1 / 1,024");
        // The dip holds a light ball and lets a heavy one go.
        assert!((roll(0.0, 150)[150] - 0.377).abs() < 0.01 && (roll(0.85, 150)[150] - 0.78).abs() < 0.02);
        let [p, a] = two_ways(60.0, 60);
        println!("adam {:?} {:?}", p[60], a[60]);
        assert!(a[60].0.abs() < p[60].0.abs());
        let g = signal();
        println!("signal {:?}", [0.09f32, 0.15, 0.18, 0.204, 0.23, 0.3, 0.48].map(|v| (v, g[10] * v.powi(10))));
        let d = sixty_four();
        let best = calc::least_squares(&d);
        println!("line {best:?}");
        for k in 0..7 {
            let w = sgd(&d, 1 << k, 256);
            let e = w[w.len() - 1];
            println!("batch {} {}", 1 << k, calc::mse(&d, e.0, e.1) - calc::mse(&d, best.0, best.1));
        }
        let (t, c) = chances();
        println!("mask {:?}", (1..19).map(|i| fit_of(&t, &c, i as f32 * 0.05).1).collect::<Vec<_>>());
        assert_eq!(iou((0.0, 0.0, 2.0, 2.0), (1.0, 0.0, 2.0, 2.0)).2, 1.0 / 3.0);
        assert_eq!(iou((0.0, 0.0, 1.0, 1.0), (2.0, 0.0, 1.0, 1.0)).2, 0.0);
        for n in [12, 100] {
            println!("residual {n}: plain {} short {}", (0..n).map(|i| bent_slope(i).abs() + 0.45).product::<f32>(), (0..n).map(|i| 1.0 + 0.35 * bent_slope(i)).product::<f32>());
        }
    }
}
