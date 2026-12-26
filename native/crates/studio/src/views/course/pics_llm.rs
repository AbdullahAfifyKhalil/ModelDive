//! What happens inside a language model, and other kinds of model that make and choose. Lessons and their pictures side by side.

use super::calc::*;
use super::lessons::{l, Lesson};
use super::pics_ai::digit;
use super::pics_math::layers_of;
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::{count, thousands};
use modeldive_ui::motion::Ease;
use std::f32::consts::TAU;

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[("q-table", "q-learning"), ("explore", "ucb1-bandit")];

pub const LESSONS: &[Lesson] = &[
    // ---- 18 inside a language model ----
    l("bpe", 18, mark("How the pieces were made"),
        &[mark("Nobody types the list of tokens by hand. A program builds it by counting."), mark("It starts with single letters. The two neighbours that meet most often are joined into one piece."), mark("After thousands of joins, common words are whole. Rare words stay in parts.")],
        bpe, mark("Join pair after pair. Which one comes next?"), [1.0, 0.0, 0.0, 0.0],
        mark("Which pair is joined first?"),
        [(mark("The first pair in the alphabet"), mark("The alphabet plays no part.")), (mark("The longest one"), mark("Every pair starts as two single letters.")), (mark("The pair seen most often"), mark("Yes. It is all counting."))], 2, "Tokenizer", true),
    l("positions", 18, mark("Who came first?"),
        &[mark("Attention alone does not see the order of words. Both sentences would look the same to it."), mark("So the numbers of each word are turned a little, like a clock hand. Later words are turned further."), mark("What counts is the angle between two hands. It only depends on how far apart the words are.")],
        positions, mark("Move two words and watch the angle between their hands."), [2.0, 5.0, 0.0, 0.0],
        mark("Two words both move ten places on. What happens to their angle?"),
        [(mark("It stays the same"), mark("Yes. Both hands turn by the same amount.")), (mark("It grows"), mark("Only a larger distance changes it.")), (mark("It becomes zero"), mark("That would mean the same place."))], 0, "Architecture", true),
    l("qkv", 18, mark("Ask, label, content"),
        &[mark("In attention each word asks a question: what do I need? This list of numbers is its query."), mark("Every word also wears a label, its key. The better question and label fit, the higher the score."), mark("Scores become shares. The word takes home a mix of the contents, which are called values.")],
        qkv, mark("Turn the question. Which word answers it?"), [60.0, 0.0, 0.0, 0.0],
        mark("What decides how much one word looks at another?"),
        [(mark("How long the other word is"), mark("Length does not count here.")), (mark("How well query and key fit"), mark("Yes, that is the score.")), (mark("The value alone"), mark("The value is what is taken, after the choice."))], 1, "Attention", true),
    l("mask", 18, mark("No peeking"),
        &[mark("In training the whole sentence is already there. The model could simply copy the next word."), mark("So everything that comes later is covered. A word sees only itself and the words before it."), mark("Now one sentence gives many exercises at once: guess word two, word three, and so on.")],
        mask, mark("Choose a word and see what it may look at."), [3.0, 0.0, 0.0, 0.0],
        mark("Why are later words covered?"),
        [(mark("To save memory"), mark("The memory is used either way.")), (mark("They are not important"), mark("They matter so much that they would give the answer away.")), (mark("Or guessing would be copying"), mark("Yes. Only an honest guess teaches something."))], 2, "Attention", true),
    l("mlp-memory", 18, mark("Where facts live"),
        &[mark("After attention, each word goes through a small network of its own. It gets wide, bends, and gets narrow again."), mark("The wide part has thousands of neurons. Many facts seem to be stored here, spread over several neurons."), mark("In a typical model most of the weights are here, not in attention.")],
        mlp_memory, mark("Make the middle wider and count the weights."), [4.0, 0.0, 0.0, 0.0],
        mark("Where are most weights of a typical language model?"),
        [(mark("In the small networks after attention"), mark("Yes, about two thirds of each block.")), (mark("In attention"), mark("It is famous, but smaller.")), (mark("In the list of tokens"), mark("That is only a small part of a large model."))], 0, "Neuron biographies", true),
    l("kv-cache", 18, mark("Don't read it twice"),
        &[mark("For each new word the model looks back at all the words before it."), mark("It does not work them out again. It keeps their keys and values as notes: the cache."), mark("The notes save a lot of work, but they fill memory. A long chat needs room.")],
        kv_cache, mark("Make the chat longer. Compare the work, and the memory."), [4000.0, 0.0, 0.0, 0.0],
        mark("What is the price of the cache?"),
        [(mark("Worse answers"), mark("The answers stay the same.")), (mark("Memory that grows with the chat"), mark("Yes. Every word adds its notes.")), (mark("More work for each word"), mark("The opposite: much less."))], 1, "Profiler", true),
    l("sampling-tricks", 18, mark("Cutting the tail"),
        &[mark("The list of possible next words is very long. All the unlikely ones together still have a real chance."), mark("Top-k keeps a fixed number of words. Top-p keeps the best until their chances reach a sum, such as 90%."), mark("Min-p compares with the favourite. Words far below its chance are dropped.")],
        sampling, mark("Choose a rule and how strict it is."), [1.0, 0.9, 0.0, 0.0],
        mark("The model is very sure of one word. How many words does top-p 90% keep?"),
        [(mark("Perhaps only that one"), mark("Yes. It alone may reach 90%.")), (mark("Always ninety"), mark("It is a sum of chances, not a number of words.")), (mark("All of them"), mark("That would be 100%."))], 0, "Chat", true),
    l("experts", 18, mark("Only a few work"),
        &[mark("Some large models hold many small networks side by side. They are called experts."), mark("For every token a router picks a few of them, here two of eight. The others rest."), mark("So each word costs little work. But all the experts must still fit in memory.")],
        experts, mark("Change how many experts there are, and how many work."), [8.0, 2.0, 0.0, 0.0],
        mark("8 experts, 2 at work. What does the memory have to hold?"),
        [(mark("Only the 2 at work"), mark("The next token may need others.")), (mark("Half of them"), mark("Any of them can be called at any time.")), (mark("All 8"), mark("Yes. Less work, but not less memory."))], 2, "Design", false),
    l("scaling-laws", 18, mark("Bigger, longer, more"),
        &[mark("Three things make a language model better: more weights, more text and more computing."), mark("The loss falls along a smooth curve. Each time you compute ten times more, you win a little less."), mark("Weights and text must grow together. A big model with little text is a waste, and so is the opposite.")],
        scaling, mark("Choose the computing and how to split it."), [23.0, 0.5, 0.0, 0.0],
        mark("You have ten times more computing. What is the best plan?"),
        [(mark("Only a bigger model"), mark("It would run out of text to learn from.")), (mark("A bigger model and more text"), mark("Yes, both grow together.")), (mark("Only more text"), mark("A small model cannot hold it all."))], 1, "Training runs", false),
    l("reasoning", 18, mark("Thinking on paper"),
        &[mark("Ask for a hard sum in one go, and a model often slips."), mark("Let it write down the steps. Each one is easy, and the next can build on it."), mark("Steps cost time and tokens, and one early slip is carried along. So check the result.")],
        reasoning, mark("How sure must each step be? Change it, and the number of steps."), [0.97, 8.0, 0.0, 0.0],
        mark("Why does writing the steps help?"),
        [(mark("Long answers are always right"), mark("A long answer can be wrong from start to end.")), (mark("The model learns new facts"), mark("Its weights do not change while it writes.")), (mark("Each step is easier than the whole"), mark("Yes, and it can read what it wrote."))], 2, "Chat", true),
    l("see-and-read", 18, mark("Eyes for a language model"),
        &[mark("Some language models also take pictures. The picture is cut into squares, and each becomes a list of numbers."), mark("A small bridge turns these lists into the same form as the tokens of a text."), mark("Then squares and words stand in one row, and attention runs over both.")],
        see_and_read, mark("Pick a square and find it again in the row."), [5.0, 0.0, 0.0, 0.0],
        mark("What does the language model get from a photo?"),
        [(mark("Numbers in the form of tokens"), mark("Yes, one for each square.")), (mark("The file name"), mark("It would not say much.")), (mark("A finished description"), mark("The description is what it writes itself."))], 0, "Model zoo", false),
    // ---- 8 making pictures and sound ----
    l("autoencoder", 8, mark("Squeeze and rebuild"),
        &[mark("An autoencoder has a strange job. It must give back exactly what it was given."), mark("The trick is the narrow middle. Only a few numbers fit through, so it keeps what matters most."), mark("Those few numbers are a short code. Many picture generators work on such codes, because they are small.")],
        autoencoder, mark("Change how many numbers fit through the middle."), [2.0, 0.0, 0.0, 0.0],
        mark("What does a very narrow middle do?"),
        [(mark("It makes the copy perfect"), mark("Too little fits through for that.")), (mark("It loses the fine details"), mark("Yes. The rough shape stays.")), (mark("It adds new colours"), mark("Nothing new can come from the middle."))], 1, "Model zoo", false),
    l("gan", 8, mark("The forger and the judge"),
        &[mark("Two networks play against each other. One forges pictures. The other judges: real or fake?"), mark("When a fake is caught, the forger learns from it. When a fake gets through, the judge learns."), mark("Round after round both get better. In the end the judge can only guess.")],
        gan, mark("Let them play and watch the fakes move towards the real ones."), [4.0, 0.0, 0.0, 0.0],
        mark("The judge is right half of the time. What does it mean?"),
        [(mark("The judge is broken"), mark("It may be very good and still not see a difference.")), (mark("Half of the fakes are bad"), mark("Then it would be right more often.")), (mark("The fakes look real"), mark("Yes. It might as well toss a coin."))], 2, "Model zoo", false),
    l("clip", 8, mark("Words and pictures on one map"),
        &[mark("Two networks learn side by side. One reads pictures, one reads captions. Both answer with a place on the same map."), mark("A picture and its own caption are pulled together. Wrong pairs are pushed apart."), mark("Now you can search photos with words. It also helps words to steer a picture.")],
        clip, mark("Choose a caption. Which picture fits best?"), [0.0, 0.0, 0.0, 0.0],
        mark("How does the search find the right photo?"),
        [(mark("Its place is close to the place of the words"), mark("Yes. Close on the map means similar.")), (mark("It reads the name of the file"), mark("The name is never looked at.")), (mark("A person labelled every photo"), mark("Pairs were only needed for training."))], 0, "Model zoo", false),
    // ---- 9 other kinds ----
    l("q-table", 9, mark("A map of good moves"),
        &[mark("Give the agent a notebook. For every place and every move it keeps one number: how good is it?"), mark("At first the notebook is empty. Only the moves right next to the goal bring something."), mark("Then the good news flows back. A move is worth its reward plus the best move that follows, counted a bit less.")],
        q_table, mark("Go over the notebook again and again."), [2.0, 0.0, 0.0, 0.0],
        mark("How does a place far from the goal get a value?"),
        [(mark("Somebody writes it down"), mark("The agent fills the notebook itself.")), (mark("From the best move of its neighbour"), mark("Yes, step by step, back from the goal.")), (mark("By measuring the distance"), mark("It never sees a map. It only learns from moves."))], 1, "Algorithms", false),
    l("explore", 9, mark("Try something new?"),
        &[mark("Three machines pay out, each with its own chance. Nobody tells you which one is best."), mark("Stay with the first good one, and you may miss a better one. Try at random forever, and you waste turns."), mark("A simple rule: mostly take the best so far, and now and then pick one at random.")],
        explore, mark("How often should it try something at random?"), [0.0, 0.0, 0.0, 0.0],
        mark("Why pick at random now and then?"),
        [(mark("Because it is more fun"), mark("The machines do not mind either way.")), (mark("To save turns"), mark("It costs turns, and pays back later.")), (mark("The best so far may not be the best"), mark("Yes. Only trying can show it."))], 2, "Algorithms", false),
];

// ---- helpers ----

/// The middle of place `i` of `n` between `a` and `b`, in the reading direction.
fn along(s: &Stage, i: usize, n: usize, a: f32, b: f32) -> f32 {
    let u = (i as f32 + 0.5) / n as f32;
    lerp(a, b, if s.ui.state.rtl { 1.0 - u } else { u })
}
/// Which of `n` turns of `sec` seconds it is, stopping at the last.
fn stepped(s: &Stage, sec: f32, n: usize) -> usize {
    ((s.t / sec) as usize).min(n.saturating_sub(1))
}
fn arc(x: f32, y: f32, r: f32, from: f32, to: f32) -> Vec<(f32, f32)> {
    (0..=24).map(|i| lerp(from, to, i as f32 / 24.0)).map(|a| (x + r * a.cos(), y - r * a.sin())).collect()
}
const LINE: [&str; 6] = [mark("The"), mark("cat"), mark("slept"), mark("because"), mark("it"), mark("was tired")];

// ---- 18 inside a language model ----

/// A tiny text: words and how often they occur.
const BAG: [(&str, u32); 5] = [("sun", 8), ("run", 6), ("runs", 5), ("fun", 3), ("bus", 4)];

struct Pieces {
    words: Vec<Vec<String>>,
    made: Vec<String>,
    /// Neighbours still apart, the most frequent first.
    next: Vec<(String, String, u32)>,
}
fn join_pairs(n: usize) -> Pieces {
    let mut w: Vec<Vec<String>> = BAG.iter().map(|b| b.0.chars().map(String::from).collect()).collect();
    let mut made = Vec::new();
    loop {
        let mut next: Vec<(String, String, u32)> = Vec::new();
        for (p, b) in w.iter().zip(&BAG) {
            for q in p.windows(2) {
                match next.iter_mut().find(|c| c.0 == q[0] && c.1 == q[1]) {
                    Some(c) => c.2 += b.1,
                    None => next.push((q[0].clone(), q[1].clone(), b.1)),
                }
            }
        }
        next.sort_by_key(|c| std::cmp::Reverse(c.2));
        if made.len() == n || next.is_empty() {
            return Pieces { words: w, made, next };
        }
        let (a, b, _) = next[0].clone();
        for p in &mut w {
            let mut i = 0;
            while i + 1 < p.len() {
                if p[i] == a && p[i + 1] == b {
                    p[i] = format!("{a}{b}");
                    p.remove(i + 1);
                }
                i += 1;
            }
        }
        made.push(format!("{a}{b}"));
    }
}
/// The words as pieces, one under the other; the pair `hot` is ringed.
fn bag_rows(s: &mut Stage, x: f32, p: &Pieces, hot: Option<&(String, String, u32)>, glow: f32) {
    for (i, w) in p.words.iter().enumerate() {
        let y = 34.0 + i as f32 * 48.0;
        let a = s.on(0.15 * i as f32, 0.4);
        s.mono(x + 18.0, y + 17.0, 44.0, &format!("{} ×", BAG[i].1), 14.0, dim(MUTED, a));
        let mut q = x + 52.0;
        let mut at = Vec::new();
        for t in w {
            let cw = 18.0 + 12.0 * t.len() as f32;
            s.fill(q, y, cw, 34.0, 6.0, dim(HUES[(t.len() - 1) % 6], 0.32 * a));
            s.mono(q + cw / 2.0, y + 17.0, cw, t, 18.0, dim(INK, a));
            at.push((q, cw));
            q += cw + 4.0;
        }
        if let Some(h) = hot {
            for j in 0..w.len().saturating_sub(1) {
                if w[j] == h.0 && w[j + 1] == h.1 {
                    s.frame(at[j].0 - 2.0, y - 2.0, at[j].1 + at[j + 1].1 + 8.0, 38.0, 8.0, dim(GOLD, glow));
                }
            }
        }
    }
}
/// The most frequent pairs as bars.
fn pair_bars(s: &mut Stage, p: &Pieces, x: f32, w: f32, k: f32) {
    for (i, (a, b, n)) in p.next.iter().take(5).enumerate() {
        let y = 34.0 + i as f32 * 48.0;
        let col = if i == 0 { GOLD } else { BLUE };
        let e = (k * 3.0 - i as f32 * 0.4).clamp(0.0, 1.0);
        s.mono(x + 40.0, y + 17.0, 88.0, &format!("{a} + {b}"), 16.0, dim(if i == 0 { GOLD } else { INK }, e));
        s.fill(x + 90.0, y + 5.0, (w - 130.0) * *n as f32 / 22.0 * e + 1.0, 24.0, 5.0, dim(col, 0.8));
        s.mono(x + 90.0 + (w - 130.0) * *n as f32 / 22.0 + 22.0, y + 17.0, 34.0, &n.to_string(), 15.0, dim(INK, e));
    }
}

fn bpe(s: &mut Stage) {
    if s.hands {
        let m = s.pick(0, 1, &tr("Pairs joined"), &n0(s.v[0]), 7);
        let p = join_pairs(m);
        bag_rows(s, 40.0, &p, p.next.first(), 1.0);
        pair_bars(s, &p, 330.0, 280.0, 1.0);
        s.result = match p.next.first() {
            Some((a, b, n)) => trf("Next pair: “{}” + “{}”, seen {} times", &[a, b, n]),
            None => tr("Every word is one piece now. Nothing is left to join."),
        };
        return;
    }
    match s.n {
        0 => {
            let p = join_pairs(0);
            s.page(40.0, 50.0, 170.0, 200.0, TEAL, 1.0);
            // A reader's eye moving down the page while the counts appear.
            let y = lerp(58.0, 236.0, s.turn(3.4));
            s.fill(44.0, y, 162.0, 9.0, 3.0, dim(GOLD, 0.35));
            s.arrow((226.0, 150.0), (296.0, 150.0), s.on(0.5, 0.7), 2.4, white(0.6));
            bag_rows(s, 330.0, &p, None, 0.0);
        }
        1 => {
            let joined = s.t > 4.2;
            let p = join_pairs(0);
            let top = p.next[0].clone();
            if joined {
                bag_rows(s, 40.0, &join_pairs(1), None, 0.0);
            } else {
                bag_rows(s, 40.0, &p, Some(&top), s.on(2.2, 0.5) * (0.6 + 0.4 * s.beat(1.2)));
            }
            pair_bars(s, &p, 330.0, 280.0, s.on(0.5, 2.0));
        }
        _ => {
            let p = join_pairs(stepped(s, 0.9, 8));
            bag_rows(s, 40.0, &p, None, 0.0);
            // The list grows: letters first, then the pieces made.
            let list: Vec<String> = ["s", "u", "n", "r", "f", "b"].iter().map(|c| c.to_string()).chain(p.made.iter().cloned()).collect();
            for (i, t) in list.iter().enumerate() {
                let (x, y) = (362.0 + (i % 4) as f32 * 64.0, 34.0 + (i / 4) as f32 * 48.0);
                s.fill(x, y, 58.0, 34.0, 6.0, dim(HUES[(t.len() - 1) % 6], 0.32));
                s.mono(x + 29.0, y + 17.0, 54.0, t, 17.0, c(INK));
            }
            s.frame(350.0, 22.0, 270.0, 202.0, 10.0, white(0.2));
            s.txt(485.0, 250.0, 260.0, &tr("the list of tokens"), 14.0, c(MUTED));
        }
    }
}

/// Degrees the pictures turn a word for each place.
const TURN: f32 = 20.0;

/// A clock face with one hand, `deg` from the top.
fn dial(s: &mut Stage, x: f32, y: f32, r: f32, deg: f32, col: u32, a: f32) {
    let t = deg.to_radians();
    s.dot(x, y, r, dim(col, 0.12 * a));
    s.ring(x, y, r, 1.6, dim(col, 0.7 * a));
    s.line((x, y), (x + r * 0.84 * t.sin(), y - r * 0.84 * t.cos()), 2.8, dim(col, a));
    s.dot(x, y, 2.6, dim(col, a));
}
/// Two hands on one face and the angle between them.
fn two_hands(s: &mut Stage, x: f32, y: f32, r: f32, a: f32, b: f32) {
    s.dot(x, y, r, c(PANEL));
    s.ring(x, y, r, 1.6, white(0.35));
    let rad = |d: f32| std::f32::consts::FRAC_PI_2 - d.to_radians();
    for q in [0.28, 0.32, 0.36] {
        s.poly(&arc(x, y, r * q, rad(a), rad(b)), 3.4, dim(GOLD, 0.7));
    }
    for (d, col) in [(a, TEAL), (b, ORANGE)] {
        let t = d.to_radians();
        s.line((x, y), (x + r * 0.88 * t.sin(), y - r * 0.88 * t.cos()), 4.0, c(col));
    }
    s.dot(x, y, 4.0, c(INK));
}

fn positions(s: &mut Stage) {
    if s.hands {
        let a = 1 + s.pick(0, 2, &tr("First word"), &n0(s.v[0] + 1.0), 11);
        let b = 1 + s.pick(1, 2, &tr("Second word"), &n0(s.v[1] + 1.0), 11);
        for i in 1..=12usize {
            let x = along(s, i - 1, 12, 24.0, 616.0);
            let col = if i == a { TEAL } else if i == b { ORANGE } else { MUTED };
            let on = i == a || i == b;
            dial(s, x, 52.0, 20.0, i as f32 * TURN, col, if on { 1.0 } else { 0.4 });
            s.mono(x, 88.0, 40.0, &i.to_string(), 13.5, dim(if on { INK } else { MUTED }, 1.0));
        }
        two_hands(s, 230.0, 196.0, 78.0, a as f32 * TURN, b as f32 * TURN);
        let gap = a.abs_diff(b);
        let deg = gap as f32 * TURN;
        s.txt(450.0, 172.0, 250.0, &format!("{gap} × {}° = {}°", n0(TURN), n0(deg)), 24.0, c(GOLD));
        // What attention gets from these two hands: the cosine of the angle.
        s.txt(450.0, 212.0, 250.0, &trf("fit of the hands: {}", &[&n2(deg.to_radians().cos())]), 15.0, c(INK));
        s.result = trf("{} places apart: {}° between the hands", &[&gap, &n0(deg)]);
        return;
    }
    match s.n {
        0 => {
            let rows = [[0usize, 1, 2], [2, 1, 0]];
            let words = [mark("dog"), mark("bites"), mark("man")];
            for (r, row) in rows.iter().enumerate() {
                let y = 85.0 + r as f32 * 130.0;
                for (i, w) in row.iter().enumerate() {
                    let x = along(s, i, 3, 24.0, 330.0);
                    s.chip(x, y, 92.0, &tr(words[*w]), HUES[*w], s.on(0.2 + 0.25 * i as f32 + 0.8 * r as f32, 0.4));
                }
                s.arrow((338.0, y), (408.0, lerp(y, 150.0, 0.55)), s.on(1.8 + 0.3 * r as f32, 0.6), 2.2, white(0.55));
            }
            let a = s.on(2.2, 0.6);
            s.dot(512.0, 150.0, 96.0, dim(PURPLE, 0.12 * a));
            s.ring(512.0, 150.0, 96.0, 1.8, dim(PURPLE, 0.7 * a));
            for (i, (x, y)) in [(500.0, 96.0), (540.0, 150.0), (490.0, 204.0)].iter().enumerate() {
                s.chip(*x, y + 3.0 * wave(s.t, 3.0, i as f32 * 0.3), 92.0, &tr(words[i]), HUES[i], a);
            }
        }
        _ => {
            let o = if s.n == 2 { stepped(s, 2.2, 4) } else { 9 };
            for (i, w) in LINE.iter().enumerate() {
                let x = along(s, i, 6, 20.0, 620.0);
                let on = s.n == 1 || i == o || i == o + 2;
                let col = if s.n == 1 { HUES[i] } else if i == o { TEAL } else if i == o + 2 { ORANGE } else { MUTED };
                let k = if s.n == 1 { s.on(0.6 + 0.5 * i as f32, 0.8) } else { 1.0 };
                let y = if s.n == 1 { 80.0 } else { 34.0 };
                s.chip(x, y, 94.0, &tr(w), col, if on { 1.0 } else { 0.45 });
                let r = if s.n == 1 { 38.0 } else { 26.0 };
                dial(s, x, y + r + 30.0, r, (i + 1) as f32 * TURN * k, col, if on { 1.0 } else { 0.4 });
                if s.n == 1 {
                    s.mono(x, 212.0, 80.0, &format!("{}°", n0((i + 1) as f32 * TURN * k)), 17.0, dim(INK, (k * 2.0).min(1.0)));
                }
            }
            if s.n == 2 {
                let e = s.on(o as f32 * 2.2, 0.7).max(if o == 0 { 1.0 } else { 0.0 });
                let from = lerp(o.saturating_sub(1) as f32, o as f32, e) + 1.0;
                two_hands(s, 320.0, 206.0, 72.0, from * TURN, (from + 2.0) * TURN);
                s.mono(450.0, 206.0, 100.0, &format!("{}°", n0(2.0 * TURN)), 30.0, c(GOLD));
            }
        }
    }
}

/// Labels as directions (degrees), and what each word holds (made up for the lesson).
const KEYS: [(&str, f32, [f32; 4], u32); 3] = [(mark("cat"), 65.0, [0.9, 0.2, 0.7, 0.1], TEAL), (mark("slept"), 165.0, [0.1, 0.8, 0.2, 0.5], BLUE), (mark("because"), 285.0, [0.2, 0.1, 0.1, 0.9], PINK)];

fn list_of(s: &mut Stage, x: f32, y: f32, w: f32, v: &[f32], col: u32, a: f32) {
    let step = w / v.len() as f32;
    for (i, q) in v.iter().enumerate() {
        s.fill(x + i as f32 * step, y - 13.0, step - 3.0, 26.0, 3.0, white(0.06 * a));
        let h = (26.0 * q.clamp(0.0, 1.0)).max(1.0);
        s.fill(x + i as f32 * step, y + 13.0 - h, step - 3.0, h, 3.0, dim(col, 0.9 * a));
    }
}

fn qkv(s: &mut Stage) {
    let deg = if s.hands { s.slider(0, 1, &tr("Direction of the question"), &format!("{}°", n0(s.v[0])), 0.0, 360.0) } else if s.n == 0 { lerp(150.0, 60.0, s.on(1.0, 1.4)) } else { 60.0 };
    let (x, y, r) = (132.0, 150.0, 76.0);
    let q = [1.8 * deg.to_radians().cos(), 1.8 * deg.to_radians().sin()];
    let unit = |d: f32| [d.to_radians().cos(), d.to_radians().sin()];
    let z: Vec<f32> = KEYS.iter().map(|k| dot(&q, &unit(k.1))).collect();
    let p = softmax(&z, 1.0);
    s.ring(x, y, r, 1.4, white(0.25));
    s.line((x - r, y), (x + r, y), 1.0, white(0.12));
    s.line((x, y - r), (x, y + r), 1.0, white(0.12));
    let told = |s: &Stage, n: usize, at: f32| if s.hands || s.n > n { 1.0 } else if s.n == n { s.on(at, 0.6) } else { 0.0 };
    for (i, k) in KEYS.iter().enumerate() {
        let a = told(s, 1, 0.3 + 0.4 * i as f32);
        let u = unit(k.1);
        s.arrow((x, y), (x + u[0] * r, y - u[1] * r), a, 2.4, dim(k.3, 0.9 * a));
        s.txt(x + u[0] * (r + 30.0), y - u[1] * (r + 18.0), 76.0, &tr(k.0), 13.5, dim(k.3, a));
    }
    let u = unit(deg);
    s.arrow((x, y), (x + u[0] * r * 1.02, y - u[1] * r * 1.02), 1.0, 4.4, c(GOLD));
    if s.n == 0 && !s.hands {
        s.card(300.0, 52.0, 310.0, 62.0, GOLD, 1.0);
        s.chip(346.0, 83.0, 62.0, &tr("it"), GOLD, 1.0);
        s.txt(495.0, 83.0, 214.0, &tr("Which word do I stand for?"), 15.5, dim(INK, s.on(0.4, 0.5)));
        let a = s.on(1.4, 0.6);
        s.arrow((455.0, 120.0), (455.0, 152.0), a, 2.0, white(0.5));
        for (i, v) in q.iter().enumerate() {
            s.cell(370.0 + i as f32 * 86.0, 162.0, 84.0, 46.0, "", GOLD, a);
            s.mono(411.0 + i as f32 * 86.0, 184.0, 78.0, &n1(*v), 21.0, dim(INK, a));
        }
        s.txt(455.0, 232.0, 260.0, &tr("query"), 15.0, dim(GOLD, a));
        return;
    }
    // Key, score, share and content of each word, then the mix.
    let b = told(s, 1, 1.4);
    let e = told(s, 2, 0.4);
    for (w, tx, col, a) in [(mark("score"), 392.0, INK, b), (mark("share"), 470.0, ORANGE, e), (mark("value"), 572.0, INK, e)] {
        s.txt(tx, 32.0, 88.0, &tr(w), 13.5, dim(if col == INK { MUTED } else { col }, a));
    }
    let mut mix = [0.0f32; 4];
    for (i, k) in KEYS.iter().enumerate() {
        let yy = 68.0 + i as f32 * 52.0;
        s.chip(308.0, yy, 90.0, &tr(k.0), k.3, told(s, 1, 0.3 + 0.4 * i as f32));
        s.mono(392.0, yy, 66.0, &n1(z[i]), 17.0, dim(INK, b));
        s.fill(432.0, yy - 13.0, 76.0, 26.0, 5.0, white(0.05 * e));
        s.fill(432.0, yy - 13.0, (76.0 * p[i] * e).max(0.5), 26.0, 5.0, dim(ORANGE, 0.8 * e));
        s.mono(470.0, yy, 70.0, &pct(p[i]), 14.0, dim(INK, e));
        list_of(s, 528.0, yy, 92.0, &k.2, k.3, e * (0.35 + 0.65 * p[i]));
        for j in 0..4 {
            mix[j] += p[i] * k.2[j];
        }
    }
    let m = told(s, 2, 1.6);
    s.line((432.0, 212.0), (620.0, 212.0), 1.2, white(0.3 * m));
    s.txt(400.0, 244.0, 236.0, &tr("the mix it takes home"), 14.5, dim(GOLD, m));
    list_of(s, 528.0, 244.0, 92.0, &mix, GOLD, m);
    let top = (0..3).max_by(|a, b| p[*a].total_cmp(&p[*b])).unwrap_or(0);
    s.result = trf("“{}” looks most at “{}”: {}", &[&tr("it"), &tr(KEYS[top].0), &pct(p[top])]);
}

/// One row of the sentence: words up to `seen` are open, the rest is covered.
fn covered_row(s: &mut Stage, y: f32, h: f32, me: usize, lid: f32, ask: bool) {
    for (j, w) in LINE.iter().enumerate() {
        let x = along(s, j, 6, 20.0, 620.0);
        let open = j <= me;
        let k = if open { 0.0 } else { lid };
        s.fill(x - 47.0, y - h / 2.0, 94.0, h, 7.0, if j == me { dim(GOLD, 0.35) } else if open { dim(TEAL, 0.22) } else { white(0.05) });
        if k < 0.98 {
            s.txt(x, y, 86.0, &tr(w), 14.5, dim(INK, 1.0 - k));
        }
        if k > 0.0 {
            s.fill(x - 47.0, y - h / 2.0, 94.0, h * k, 7.0, c(PURPLE).mix(c(PANEL), 0.55));
            if ask && j == me + 1 && k > 0.9 {
                s.txt(x, y, 40.0, "?", 17.0, c(GOLD));
            }
        }
    }
}
/// Which word may look at which.
fn stairs(s: &mut Stage, y: f32, cell: f32, me: usize, k: f32) {
    let x0 = 320.0 - 3.0 * cell;
    for i in 0..36 {
        let (r, q) = (i / 6, i % 6);
        let x = if s.ui.state.rtl { x0 + (5 - q) as f32 * cell } else { x0 + q as f32 * cell };
        let open = q <= r;
        let col = if !open { c(PURPLE).mix(c(PANEL), 0.7) } else if r == me { c(GOLD) } else { dim(TEAL, 0.5) };
        s.fill(x, y + r as f32 * cell, cell - 2.5, cell - 2.5, 3.0, col.with_alpha(col.a * k));
    }
}

fn mask(s: &mut Stage) {
    if s.hands {
        let i = s.v[0].round().clamp(0.0, 5.0) as usize;
        let i = s.pick(0, 1, &tr("Word"), &tr(LINE[i]), 5);
        covered_row(s, 62.0, 40.0, i, 1.0, false);
        stairs(s, 110.0, 27.0, i, 1.0);
        s.result = trf("“{}” sees {} words, {} are covered", &[&tr(LINE[i]), &(i + 1), &(5 - i)]);
        return;
    }
    match s.n {
        0 => {
            covered_row(s, 170.0, 44.0, 5, 0.0, false);
            let i = (s.t / 1.3) as usize % 5;
            let k = phase((s.t / 1.3).fract());
            let (a, b) = (along(s, i, 6, 20.0, 620.0), along(s, i + 1, 6, 20.0, 620.0));
            s.curve((a, 142.0), (b, 142.0), if a < b { -0.6 } else { 0.6 }, k, 3.0, c(PINK));
            s.frame(b - 49.0, 146.0, 98.0, 48.0, 9.0, dim(PINK, k));
            s.txt((a + b) / 2.0, 76.0, 170.0, &tr("just copy it"), 15.0, dim(PINK, k));
        }
        1 => {
            covered_row(s, 62.0, 40.0, 2, s.on(0.6, 1.0), false);
            stairs(s, 110.0, 27.0, 2, s.on(1.8, 0.8));
        }
        _ => {
            for i in 0..5 {
                let a = s.on(0.7 * i as f32, 0.4);
                if a > 0.5 {
                    covered_row(s, 38.0 + i as f32 * 56.0, 38.0, i, 1.0, true);
                }
            }
        }
    }
}
/// Quick out, short rest: for things that repeat.
fn phase(u: f32) -> f32 {
    modeldive_ui::motion::ease(Ease::InOutCubic, (u * 2.4).min(1.0))
}

fn mlp_memory(s: &mut Stage) {
    if s.n == 2 || s.hands {
        let f = if s.hands { s.slider(0, 1, &tr("Times wider"), &format!("{} ×", n0(s.v[0])), 1.0, 8.0).round() as usize } else { 4 };
        // With width d: attention holds 4·d² weights, the small network d·fd + fd·d = 2f·d².
        s.net(50.0, 28.0, 170.0, 232.0, &[2, 2 * f, 2], if s.hands { -1.0 } else { s.turn(2.4) * 1.1 });
        let side = 33.0;
        for i in 0..4 + 2 * f {
            let (row, q) = if i < 4 { (0, i) } else { (1 + (i - 4) / 8, (i - 4) % 8) };
            let y = if row == 0 { 58.0 } else { 134.0 + (row - 1) as f32 * (side + 2.0) };
            s.fill(300.0 + q as f32 * (side + 4.0), y, side, side, 4.0, dim(if i < 4 { ORANGE } else { BLUE }, 0.85 * s.on(0.3 + 0.12 * i as f32, 0.3)));
        }
        let share = 2.0 * f as f32 / (4.0 + 2.0 * f as f32);
        s.left(300.0, 42.0, 220.0, &tr("attention"), 14.0, c(ORANGE));
        s.left(300.0, 118.0, 220.0, &tr("small network"), 14.0, c(BLUE));
        s.mono(570.0, 42.0, 70.0, &pct(1.0 - share), 17.0, c(ORANGE));
        s.mono(570.0, 118.0, 70.0, &pct(share), 17.0, dim(BLUE, s.on(1.6, 0.5)));
        s.txt(446.0, 236.0, 300.0, &tr("one square = width × width weights"), 13.0, c(MUTED));
        s.result = trf("{} of the weights of a block are in the small network", &[&pct(share)]);
        return;
    }
    if s.n == 0 {
        s.chip(66.0, 150.0, 86.0, &tr("cat"), TEAL, 1.0);
        s.arrow((114.0, 150.0), (150.0, 150.0), 1.0, 2.0, white(0.5));
        s.net(172.0, 24.0, 300.0, 226.0, &[4, 13, 4], s.turn(2.6) * 1.15);
        s.arrow((494.0, 150.0), (530.0, 150.0), 1.0, 2.0, white(0.5));
        s.chip(576.0, 150.0, 86.0, &tr("cat"), ORANGE, 1.0);
        for (x, w, at) in [(172.0, mark("narrow"), 0.2), (322.0, mark("wide"), 0.9), (472.0, mark("narrow"), 1.6)] {
            s.txt(x, 276.0, 130.0, &tr(w), 14.0, dim(MUTED, s.on(at, 0.5)));
        }
        return;
    }
    // Two facts light up different neurons.
    let f = (s.t / 3.2) as usize % 2;
    let u = (s.t / 3.2).fract();
    let k = |at: f32| ((u - at) * 5.0).clamp(0.0, 1.0);
    let (ask, told) = [(mark("France"), mark("Paris")), (mark("Japan"), mark("Tokyo"))][f];
    s.chip(74.0, 150.0, 108.0, &tr(ask), TEAL, 1.0);
    for i in 0..60u32 {
        let (x, y) = (200.0 + (i % 10) as f32 * 27.0, 72.0 + (i / 10) as f32 * 31.0);
        let hot = hash01(i, 50 + f as u32) > 0.88;
        s.dot(x, y, 9.0, if hot { dim(GOLD, 0.15 + 0.85 * k(0.12)) } else { dim(BLUE, 0.12 + 0.12 * hash01(i, 3)) });
        if hot {
            s.line((130.0, 150.0), (x - 9.0, y), 1.2, dim(TEAL, 0.5 * k(0.05)));
            s.line((x + 9.0, y), (508.0, 150.0), 1.2, dim(ORANGE, 0.5 * k(0.3)));
        }
    }
    s.chip(566.0, 150.0, 108.0, &tr(told), ORANGE, k(0.4));
}

/// Gigabytes of notes for `n` tokens: keys and values, 32 layers, 4,096 numbers of 2 bytes.
fn notes_gb(n: f32) -> f32 {
    n * 2.0 * 32.0 * 4096.0 * 2.0 / 1e9
}
/// A graphics card with 24 GB: the weights of 7 billion parameters, and the notes on top.
fn card_memory(s: &mut Stage, x: f32, tokens: f32) {
    let (y, h, w) = (28.0, 200.0, 120.0);
    let g = notes_gb(tokens);
    let px = h / 24.0;
    s.fill(x, y, w, h, 9.0, white(0.06));
    s.fill(x, y + h - 14.0 * px, w, 14.0 * px, 9.0, dim(BLUE, 0.6));
    let top = (g * px).min(10.0 * px);
    s.fill(x, y + h - 14.0 * px - top, w, top.max(1.0), 4.0, dim(if g > 10.0 { PINK } else { ORANGE }, 0.85));
    s.frame(x, y, w, h, 9.0, white(0.35));
    s.txt(x + w / 2.0, y + h - 7.0 * px, w - 10.0, &tr("weights"), 14.0, c(INK));
    s.mono(x + w / 2.0, 14.0, w + 30.0, "24 GB", 14.0, c(MUTED));
    s.txt(x + w / 2.0, 252.0, w + 70.0, &trf("notes: {} GB", &[&n1(g)]), 15.0, c(if g > 10.0 { PINK } else { ORANGE }));
}

fn kv_cache(s: &mut Stage) {
    if s.hands {
        let n = (s.slider(0, 1, &tr("Tokens in the chat"), &thousands((s.v[0] / 100.0).round().max(1.0) as u64 * 100), 100.0, 32000.0) / 100.0).round() * 100.0;
        card_memory(s, 60.0, n);
        // Words worked out: 1 + 2 + … + n without notes, n with them. Bars grow by tenfold steps.
        let rows = [(mark("without notes"), n as f64 * (n as f64 + 1.0) / 2.0, PINK), (mark("with notes"), n as f64, TEAL)];
        for (i, (w, v, col)) in rows.iter().enumerate() {
            let y = 62.0 + i as f32 * 90.0;
            s.left(270.0, y, 190.0, &tr(w), 15.0, c(*col));
            s.mono(545.0, y, 140.0, &thousands(*v as u64), 15.0, c(INK));
            s.fill(270.0, y + 16.0, 340.0, 28.0, 6.0, white(0.05));
            s.fill(270.0, y + 16.0, 340.0 * (v.log10() / 9.0) as f32, 28.0, 6.0, dim(*col, 0.8));
        }
        s.txt(440.0, 252.0, 340.0, &tr("words worked out so far"), 14.0, c(MUTED));
        s.result = trf("{} times less work, {} GB of notes", &[&thousands(((n + 1.0) / 2.0).round() as u64), &n1(notes_gb(n))]);
        return;
    }
    match s.n {
        0 => {
            let now = 1 + ((s.t / 0.9) as usize) % 9;
            let k = phase((s.t / 0.9).fract());
            for i in 0..10 {
                let x = along(s, i, 10, 24.0, 616.0);
                let a = if i < now { 1.0 } else if i == now { k } else { 0.0 };
                s.fill(x - 26.0, 186.0, 52.0, 34.0, 7.0, white(0.05));
                s.fill(x - 26.0, 186.0, 52.0, 34.0, 7.0, dim(if i == now { GOLD } else { TEAL }, 0.6 * a));
                if i < now {
                    let me = along(s, now, 10, 24.0, 616.0);
                    s.curve((me, 180.0), (x, 180.0), if me > x { 0.42 } else { -0.42 }, k, 2.0, dim(ORANGE, 0.75));
                }
            }
        }
        1 => {
            // Row by row: the words worked out for each new word.
            let rows = 1 + stepped(s, 0.55, 10);
            for side in 0..2 {
                let x0 = 50.0 + side as f32 * 310.0;
                for r in 0..rows {
                    for q in 0..=r {
                        let fresh = side == 0 || q == r;
                        let x = if s.ui.state.rtl { x0 + (9 - q) as f32 * 23.0 } else { x0 + q as f32 * 23.0 };
                        s.fill(x, 20.0 + r as f32 * 19.5, 20.5, 17.0, 3.0, if fresh { dim(if side == 0 { PINK } else { TEAL }, 0.85) } else { dim(TEAL, 0.14) });
                    }
                }
                let v = if side == 0 { rows * (rows + 1) / 2 } else { rows };
                s.mono(x0 + 34.0, 240.0, 60.0, &v.to_string(), 24.0, c(if side == 0 { PINK } else { TEAL }));
                s.left(x0 + 72.0, 240.0, 170.0, &if side == 0 { tr("without notes") } else { tr("with notes") }, 15.0, c(INK));
            }
        }
        _ => {
            let n = 24000.0 * s.on(0.6, 6.0);
            card_memory(s, 60.0, n);
            let (x, y, w, h) = (290.0, 50.0, 310.0, 170.0);
            s.axes(x, y, w, h);
            let line = s.plot(x, y, w, h, |u| notes_gb(24000.0 * u) / 14.0);
            s.grow(&line, n / 24000.0, 3.2, c(ORANGE));
            let room = y + h - 10.0 / 14.0 * h;
            s.dashed((x, room), (x + w, room), c(PINK));
            s.txt(x + 90.0, room - 16.0, 170.0, &tr("memory is full"), 13.5, c(PINK));
            s.txt(x + w / 2.0, 252.0, 300.0, &trf("{} tokens", &[&thousands((n / 100.0).round() as u64 * 100)]), 16.0, c(INK));
        }
    }
}

const TAIL: [f32; 14] = [3.3, 2.5, 2.2, 1.8, 1.4, 1.1, 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0];

/// How many of the sorted chances a rule keeps: 0 top-k, 1 top-p, 2 min-p.
fn keep(p: &[f32], rule: usize, v: f32) -> usize {
    match rule {
        0 => (v as usize).clamp(1, p.len()),
        1 => {
            let mut sum = 0.0;
            p.iter().take_while(|q| { let more = sum < v - 1e-5; sum += **q; more }).count().max(1)
        }
        _ => p.iter().filter(|q| **q >= p[0] * v).count().max(1),
    }
}

fn sampling(s: &mut Stage) {
    let p = softmax(&TAIL, 1.0);
    let names = ["Top-k", "Top-p", "Min-p"];
    let (rule, v, shown) = if s.hands {
        let r = s.v[0].round().clamp(0.0, 2.0) as usize;
        let r = s.pick(0, 2, &tr("Rule"), &tr(names[r]), 2);
        let a = s.v[1].clamp(0.0, 1.0);
        let of = |a: f32| [(1.0 + 13.0 * a).round(), (a * 20.0).round().max(1.0) / 20.0, (a * 20.0).round() / 20.0][r];
        let text = |v: f32| if r == 0 { n0(v) } else { pct(v) };
        let a = s.slider(1, 2, &tr("Limit"), &text(of(a)), 0.0, 1.0);
        (r, of(a), text(of(a)))
    } else if s.n == 1 {
        if s.t < 3.6 { (0, 5.0, "5".into()) } else { (1, 0.9, pct(0.9)) }
    } else {
        (2, 0.2, pct(0.2))
    };
    let kept = if s.n == 0 && !s.hands { 14 } else { keep(&p, rule, v) };
    let (x, y, w, h) = (30.0, 62.0, 580.0, 176.0);
    let step = w / 14.0;
    s.line((x, y + h), (x + w, y + h), 1.2, white(0.25));
    let from = if s.n == 1 && s.t >= 3.6 { 4.4 } else { 1.0 };
    let cut = s.on(from, 0.7);
    for (i, q) in p.iter().enumerate() {
        let on = i < kept;
        let bh = q / p[0] * h * s.on(0.05 * i as f32, 0.5);
        let tail = s.n == 0 && !s.hands && i >= 6;
        let col = if tail { PINK } else if on { TEAL } else { MUTED };
        s.fill(x + step * (i as f32 + 0.12), y + h - bh, step * 0.76, bh.max(1.0), 4.0, dim(col, if on { 0.9 } else { lerp(0.9, 0.25, cut) }));
        s.mono(x + step * (i as f32 + 0.5), y + h + 15.0, step - 1.0, &pct(*q), 12.5, dim(if on { INK } else { MUTED }, 1.0));
    }
    if s.n == 0 && !s.hands {
        let tail: f32 = p[6..].iter().sum();
        let a = s.on(1.6, 0.7);
        s.frame(x + step * 6.0 - 2.0, 158.0, step * 8.0 + 2.0, 110.0, 9.0, dim(PINK, a));
        s.mono(x + step * 10.0, 100.0, 130.0, &pct(tail), 34.0, dim(PINK, a));
        s.txt(x + step * 10.0, 136.0, 280.0, &tr("all the unlikely words together"), 14.0, dim(INK, a));
        return;
    }
    let edge = x + step * kept as f32;
    s.dashed((edge, 50.0), (edge, y + h + 24.0), dim(GOLD, cut));
    if rule == 2 {
        let top = y + h - v * h;
        s.dashed((x, top), (x + w, top), dim(ORANGE, cut));
    }
    if rule == 1 {
        // The sum so far, as a line that climbs.
        let mut sum = 0.0;
        let pts: Vec<(f32, f32)> = p.iter().enumerate().map(|(i, q)| { sum += q; (x + step * (i as f32 + 0.5), y + h - sum * h) }).collect();
        s.grow(&pts, cut, 2.4, c(ORANGE));
        for q in &pts[..kept] {
            s.dot(q.0, q.1, 4.0, dim(ORANGE, cut));
        }
    }
    s.txt(320.0, 26.0, 400.0, &format!("{} = {shown}", tr(names[rule])), 21.0, c(GOLD));
    let sum: f32 = p[..kept].iter().sum();
    s.result = trf("{} of {} words stay. The favourite goes from {} to {}", &[&kept, &14, &pct(p[0]), &pct(p[0] / sum)]);
}

fn experts(s: &mut Stage) {
    let (n, k) = if s.hands {
        let n = s.slider(0, 2, &tr("Experts"), &n0(s.v[0]), 2.0, 16.0).round() as usize;
        let k = s.slider(1, 2, &tr("At work"), &n0(s.v[1]), 1.0, 4.0).round() as usize;
        (n, k.min(n))
    } else {
        (8, 2)
    };
    let routed = s.hands || s.n > 0;
    // Which experts the router likes best for this token (a fixed, made-up taste).
    let token = if s.hands { 1 } else { (s.t / 1.8) as usize % 6 };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| hash01(*b as u32 + 3, token as u32 + 70).total_cmp(&hash01(*a as u32 + 3, token as u32 + 70)));
    let flow = if s.hands { 1.0 } else { phase((s.t / 1.8).fract()) };
    let (x0, w) = (24.0, 592.0 / n as f32);
    let y = if s.n == 0 && !s.hands { 90.0 } else { 122.0 };
    let bh = if s.n == 0 && !s.hands { 120.0 } else { 66.0 };
    if routed {
        s.chip(320.0, 26.0, 110.0, &tr(LINE[token]), GOLD, 1.0);
        s.dot(320.0, 68.0, 11.0, dim(PURPLE, 0.5));
        s.ring(320.0, 68.0, 11.0, 2.0, c(PURPLE));
        s.left(344.0, 68.0, 130.0, &tr("router"), 14.0, c(PURPLE));
        s.line((320.0, 40.0), (320.0, 56.0), 2.0, white(0.5));
    }
    for i in 0..n {
        let x = x0 + w * (i as f32 + 0.5);
        let on = !routed || order[..k].contains(&i);
        let a = s.on(0.12 * i as f32, 0.4) * if on { if routed { 0.35 + 0.65 * flow } else { 1.0 } } else { 0.28 };
        let half = (w * 0.44).min(34.0);
        s.card(x - half, y, half * 2.0, bh, if routed { ORANGE } else { HUES[i % 6] }, a);
        for j in 0..6 {
            let (dx, dy) = ((j % 2) as f32 - 0.5, (j / 2) as f32 - 1.0);
            let r = if n > 12 { 3.4 } else { 4.6 };
            let glow = if on { 0.55 + 0.45 * wave(s.t, 1.8, hash01(i as u32, j as u32)).abs() } else { 0.5 };
            s.dot(x + dx * half * 0.9, y + bh / 2.0 + dy * bh * 0.27, r, dim(if routed { ORANGE } else { HUES[i % 6] }, a * glow));
        }
        if routed {
            s.line((320.0, 80.0), (x, y - 4.0), if on { 2.6 } else { 1.0 }, if on { dim(GOLD, flow) } else { white(0.1) });
        }
    }
    if s.n == 2 || s.hands {
        // 1.6 billion shared weights and 5.6 billion for each expert (about the size of Mixtral 8×7B).
        let (all, busy) = (1.6 + 5.6 * n as f32, 1.6 + 5.6 * k as f32);
        for (i, (word, v, col)) in [(mark("in memory"), all, BLUE), (mark("at work"), busy, ORANGE)].iter().enumerate() {
            let yy = 216.0 + i as f32 * 38.0;
            let g = s.on(0.6 + 0.8 * i as f32, 0.8);
            s.txt(86.0, yy + 13.0, 124.0, &tr(word), 14.0, c(*col));
            s.fill(156.0, yy, 350.0, 26.0, 6.0, white(0.05));
            s.fill(156.0, yy, 350.0 * v / 92.0 * g + 1.0, 26.0, 6.0, dim(*col, 0.85));
            s.mono(566.0, yy + 13.0, 96.0, &count(*v as f64 * 1e9), 15.0, dim(INK, g));
        }
        s.result = trf("{} weights stored, {} at work", &[&count(all as f64 * 1e9), &count(busy as f64 * 1e9)]);
    }
}

/// Weights, tokens and loss for 10^`c10` sums split at `ratio` tokens for each weight.
/// Sums = 6 · weights · tokens; the loss is the published fit of the Chinchilla paper.
fn chinchilla(c10: f32, ratio: f32) -> (f64, f64, f32) {
    let n = (10f64.powf(c10 as f64) / (6.0 * ratio as f64)).sqrt();
    let d = n * ratio as f64;
    (n, d, (1.69 + 406.4 * n.powf(-0.34) + 410.7 * d.powf(-0.28)) as f32)
}
/// The slider 0..1 as tokens for each weight, from 65 times too few to 65 times too many; the
/// lowest loss is in the middle (where the slope of the fit along equal sums is zero).
fn split(c10: f32, u: f32) -> f32 {
    let k = c10 * std::f32::consts::LN_10 - 6f32.ln();
    let best = ((0.03 * k - (0.34f32 * 406.4 / (0.28 * 410.7)).ln()) / 0.31).exp();
    best * 65f32.powf(2.0 * u - 1.0)
}

fn scaling(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let step = stepped(s, 1.8, 3);
        let e = s.on(step as f32 * 1.8, 0.8).max(if step == 0 { 1.0 } else { 0.0 });
        let size = lerp(step.saturating_sub(1) as f32, step as f32, e);
        for (i, w) in [mark("weights"), mark("text"), mark("computing")].iter().enumerate() {
            let x = 120.0 + i as f32 * 200.0;
            let m = [4usize, 9, 25][step];
            let side = (m as f32).sqrt() as usize;
            let g = 34.0;
            for j in 0..m {
                let (qx, qy) = (x + ((j % side) as f32 - (side as f32 - 1.0) / 2.0) * g, 128.0 + ((j / side) as f32 - (side as f32 - 1.0) / 2.0) * g);
                let a = if j == 0 { 1.0 } else { e.max(0.3) };
                match i {
                    0 => {
                        s.dot(qx, qy, 10.0, dim(BLUE, 0.3 * a));
                        s.ring(qx, qy, 10.0, 1.8, dim(BLUE, a));
                    }
                    1 => s.page(qx - 12.0, qy - 14.0, 24.0, 28.0, TEAL, a),
                    _ => {
                        s.fill(qx - 11.0, qy - 11.0, 22.0, 22.0, 4.0, dim(ORANGE, 0.35 * a));
                        s.fill(qx - 5.0, qy - 5.0, 10.0, 10.0, 2.0, dim(ORANGE, a));
                    }
                }
            }
            s.txt(x, 254.0, 180.0, &tr(w), 16.0, c([BLUE, TEAL, ORANGE][i]));
        }
        s.fill(40.0, 280.0, 560.0 * (size + 1.0) / 3.0, 4.0, 2.0, dim(GOLD, 0.7));
        return;
    }
    let (x, y, w, h) = (64.0, 30.0, 540.0, 200.0);
    if s.n == 1 && !s.hands {
        // Loss against computing, 10^19 … 10^25, each at the best split.
        let v = |u: f32| { let e = 19.0 + 6.0 * u; (chinchilla(e, split(e, 0.5)).2 - 1.6) / 1.6 };
        s.axes(x, y, w, h);
        let line = s.plot(x, y, w, h, v);
        let k = s.on(0.4, 4.6);
        s.grow(&line, k, 3.4, c(ORANGE));
        for i in 0..=6 {
            let u = i as f32 / 6.0;
            if k + 0.01 >= u {
                let q = (x + u * w, y + h - v(u) * h);
                s.dot(q.0, q.1, 6.0, c(GOLD));
                if i > 0 {
                    let last = y + h - v(u - 1.0 / 6.0) * h;
                    s.line((q.0, last), (q.0, q.1), 1.8, dim(TEAL, 0.7));
                    s.mono(q.0 - 2.0, (last - 16.0).max(20.0), 80.0, &format!("−{}", n2((v(u - 1.0 / 6.0) - v(u)) * 1.6)), 14.0, c(TEAL));
                }
            }
            if i > 0 {
                s.mono(x + u * w - 4.0, 248.0, 80.0, &format!("× {}", ["1", "10", "100", "1K", "10K", "100K", "1M"][i]), 13.0, c(MUTED));
            }
        }
        s.txt(32.0, 24.0, 56.0, &tr("loss"), 13.5, c(ORANGE));
        s.txt(320.0, 278.0, 300.0, &tr("computing"), 13.5, c(MUTED));
        return;
    }
    let (c10, u) = if s.hands {
        let e = (s.v[0].clamp(19.0, 26.0) * 4.0).round() / 4.0;
        let e = s.slider(0, 2, &tr("Computing (sums)"), &format!("10^{e}"), 19.0, 26.0).max(19.0);
        let r = split(e, s.v[1].clamp(0.0, 1.0));
        ((e * 4.0).round() / 4.0, s.slider(1, 2, &tr("Tokens for each weight"), &if r < 9.5 { n1(r) } else { n0(r) }, 0.0, 1.0))
    } else {
        (23.0, 0.5 + 0.42 * (s.t * 0.9).sin())
    };
    // A close look: from the best loss up, a third of what is still to win.
    let low = chinchilla(c10, split(c10, 0.5)).2;
    let v = |u: f32| 0.12 + (chinchilla(c10, split(c10, u)).2 - low) / (low - 1.69) * 2.6;
    s.axes(x, y, w, h);
    let line = s.plot(x, y, w, h, v);
    s.under(&line, y + h, dim(ORANGE, 0.12));
    s.poly(&line, 3.2, c(ORANGE));
    let q = (x + u * w, y + h - v(u).clamp(0.0, 1.0) * h);
    s.dashed((x + w * 0.5, y + 10.0), (x + w * 0.5, y + h), dim(TEAL, 0.7));
    s.ring(q.0, q.1, 13.0, 1.5, dim(GOLD, 0.6));
    s.dot(q.0, q.1, 7.5, c(GOLD));
    s.txt(32.0, 24.0, 56.0, &tr("loss"), 13.5, c(ORANGE));
    s.txt(154.0, 258.0, 180.0, &tr("big model, little text"), 14.0, c(BLUE));
    s.txt(334.0, 258.0, 150.0, &tr("in balance"), 14.0, c(TEAL));
    s.txt(514.0, 258.0, 180.0, &tr("small model, much text"), 14.0, c(BLUE));
    let (n, d, loss) = chinchilla(c10, split(c10, u));
    s.result = trf("{} weights, {} tokens: loss {}", &[&count(n), &count(d), &n2(loss)]);
}

fn reasoning(s: &mut Stage) {
    if s.hands {
        let p = (s.slider(0, 2, &tr("Each step is right"), &pct(s.v[0]), 0.8, 1.0) * 100.0).round() / 100.0;
        let n = s.slider(1, 2, &tr("Steps"), &n0(s.v[1]), 1.0, 12.0).round();
        let all = p.powf(n);
        // A hundred tries: how many get every step right.
        let good = (all * 100.0).round() as usize;
        for i in 0..100 {
            let (x, y) = (62.0 + (i % 20) as f32 * 27.0, 104.0 + (i / 20) as f32 * 30.0);
            s.dot(x, y, 10.0, if i < good { dim(TEAL, 0.85) } else { dim(PINK, 0.8) });
        }
        for i in 0..n as usize {
            let x = 320.0 + (i as f32 - (n - 1.0) / 2.0) * 44.0;
            if i > 0 {
                s.line((x - 31.0, 44.0), (x - 13.0, 44.0), 2.0, white(0.4));
            }
            s.dot(x, 44.0, 13.0, dim(GOLD, 0.25));
            s.ring(x, 44.0, 13.0, 1.8, c(GOLD));
            s.mono(x, 44.0, 24.0, &(i + 1).to_string(), 12.5, c(INK));
        }
        s.mono(320.0, 264.0, 400.0, &format!("{}^{} = {}", n2(p), n0(n), n2(all)), 18.0, c(TEAL));
        s.result = trf("All steps right in {} of 100 tries", &[&good]);
        return;
    }
    s.card(170.0, 18.0, 300.0, 52.0, BLUE, 1.0);
    s.mono(320.0, 44.0, 280.0, "17 × 24 = ?", 24.0, c(INK));
    if s.n == 0 {
        let a = s.on(1.0, 0.5);
        s.arrow((320.0, 78.0), (320.0, 128.0), a, 2.6, white(0.55));
        s.card(240.0, 138.0, 160.0, 76.0, PINK, a);
        s.mono(320.0, 176.0, 150.0, "398", 40.0, dim(INK, a));
        s.tick(430.0, 176.0, false, s.on(2.0, 0.4));
        s.txt(320.0, 246.0, 400.0, &tr("the right answer is 408"), 15.0, dim(MUTED, s.on(2.6, 0.5)));
        return;
    }
    let slip = s.n == 2;
    let rows = if slip { ["17 × 20 = 340", "17 × 4 = 58", "340 + 58 = 398"] } else { ["17 × 20 = 340", "17 × 4 = 68", "340 + 68 = 408"] };
    for (i, r) in rows.iter().enumerate() {
        let a = s.on(0.5 + 1.1 * i as f32, 0.5);
        let y = 92.0 + i as f32 * 62.0;
        let bad = slip && i > 0;
        s.card(170.0, y, 300.0, 48.0, if bad { PINK } else if i == 2 { GOLD } else { TEAL }, a);
        s.mono(320.0, y + 24.0, 286.0, r, 21.0, dim(INK, a));
        s.tick(496.0, y + 24.0, !bad, s.on(0.9 + 1.1 * i as f32, 0.4));
        s.dot(138.0, y + 24.0, 13.0, dim(GOLD, 0.25 * a));
        s.ring(138.0, y + 24.0, 13.0, 1.8, dim(GOLD, a));
        s.mono(138.0, y + 24.0, 24.0, &(i + 1).to_string(), 13.0, dim(INK, a));
        if slip {
            // What the step costs: a small square for each token.
            for j in 0..8 {
                s.fill(522.0 + j as f32 * 12.0, y + 19.0, 9.0, 10.0, 2.0, dim(PURPLE, s.on(0.6 + 1.1 * i as f32 + 0.06 * j as f32, 0.2)));
            }
        }
        if i > 0 {
            s.arrow((138.0, y - 21.0), (138.0, y + 7.0), a, 2.0, if bad && i == 2 { c(PINK) } else { white(0.5) });
        }
    }
}

const SQUARES: usize = 16;
/// The digit cut into 4 × 4 squares of 4 × 4 pixels, `gap` apart; `hot` is ringed.
fn cut_up(s: &mut Stage, x: f32, y: f32, px: f32, gap: f32, d: &[f32], hot: usize) {
    for i in 0..SQUARES {
        let (r, q) = (i / 4, i % 4);
        let part = square(d, i);
        let (qx, qy) = (x + q as f32 * (4.0 * px + gap), y + r as f32 * (4.0 * px + gap));
        s.heat(qx, qy, px, 4, &part, INK);
        if i == hot {
            s.frame(qx - 2.0, qy - 2.0, 4.0 * px + 3.0, 4.0 * px + 3.0, 3.0, c(GOLD));
        }
    }
}
fn square(d: &[f32], i: usize) -> Vec<f32> {
    (0..16).map(|j| d[(i / 4 * 4 + j / 4) * 16 + i % 4 * 4 + j % 4]).collect()
}
fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}
/// Squares and the words of the question in one row; arcs from the question to bright squares.
fn one_row(s: &mut Stage, y: f32, d: &[f32], hot: usize, looks: f32) {
    for i in 0..SQUARES {
        let x = 22.0 + i as f32 * 25.0;
        let v = mean(&square(d, i));
        s.fill(x, y, 22.0, 34.0, 4.0, dim(TEAL, 0.25));
        s.heat(x + 3.0, y + 9.0, 4.0, 4, &square(d, i), INK);
        if i == hot {
            s.frame(x - 2.0, y - 2.0, 26.0, 38.0, 5.0, c(GOLD));
        }
        if looks > 0.0 && v > 0.12 {
            s.curve((520.0, y - 4.0), (x + 11.0, y - 4.0), 0.36, looks, 1.0 + 5.0 * v, dim(ORANGE, 0.3 + v));
        }
    }
    s.card(430.0, y, 188.0, 34.0, ORANGE, 1.0);
    s.txt(524.0, y + 17.0, 176.0, &tr("What digit is this?"), 14.0, c(INK));
}

fn see_and_read(s: &mut Stage) {
    let d = digit(30);
    if s.hands {
        let i = s.pick(0, 1, &tr("Square"), &n0(s.v[0].clamp(0.0, 15.0) + 1.0), 15);
        cut_up(s, 60.0, 18.0, 10.0, 5.0, &d, i);
        s.arrow((250.0, 96.0), (306.0, 96.0), 1.0, 2.2, c(GOLD));
        let part = square(&d, i);
        for (j, v) in part.iter().enumerate() {
            let (x, y) = (330.0 + (j % 4) as f32 * 58.0, 18.0 + (j / 4) as f32 * 41.0);
            s.fill(x, y, 55.0, 38.0, 5.0, c(INK).mix(c(PANEL), 1.0 - (0.06 + 0.5 * v)));
            s.mono(x + 27.5, y + 19.0, 52.0, &n0(v * 255.0), 14.5, c(INK));
        }
        one_row(s, 226.0, &d, i, 0.0);
        s.result = trf("Square {} is token {} of the row. Its light: {}", &[&(i + 1), &(i + 1), &pct(mean(&part))]);
        return;
    }
    match s.n {
        0 => {
            let g = 9.0 * s.on(0.8, 1.0);
            let hot = 5;
            cut_up(s, 50.0, 28.0, 13.0, g, &d, if s.t > 2.2 { hot } else { 99 });
            let a = s.on(2.4, 0.7);
            s.arrow((320.0, 150.0), (384.0, 150.0), a, 2.4, c(GOLD));
            for (j, v) in square(&d, hot).iter().take(8).enumerate() {
                let y = 34.0 + j as f32 * 29.0;
                let k = s.on(2.8 + 0.12 * j as f32, 0.3);
                s.fill(410.0, y, 150.0, 24.0, 4.0, white(0.05 * k));
                s.fill(410.0, y, (150.0 * v * k).max(1.0), 24.0, 4.0, dim(TEAL, 0.8 * k));
                s.mono(592.0, y + 12.0, 50.0, &n0(v * 255.0), 14.0, dim(INK, k));
            }
        }
        1 => {
            // Lists go into the bridge from the left and leave it in token form.
            s.card(262.0, 84.0, 116.0, 132.0, PURPLE, 1.0);
            s.txt(320.0, 150.0, 104.0, &tr("bridge"), 17.0, c(INK));
            for i in 0..4 {
                let u = (s.turn(5.0) + i as f32 / 4.0).fract();
                let part = square(&d, [5, 6, 9, 10][i]);
                let y = lerp(48.0 + i as f32 * 66.0, 150.0, soft((u * 2.4).min(1.0)));
                if u < 0.45 {
                    s.heat(lerp(30.0, 226.0, u / 0.45), y - 14.0, 7.0, 4, &part, INK);
                } else if u > 0.55 {
                    let k = (u - 0.55) / 0.45;
                    let x = lerp(392.0, 580.0, k);
                    s.fill(x, 134.0, 24.0, 32.0, 5.0, dim(TEAL, 0.9 * (1.0 - (k - 0.85).max(0.0) * 6.0)));
                }
            }
            s.txt(130.0, 262.0, 220.0, &tr("squares of the picture"), 14.0, c(MUTED));
            s.txt(500.0, 262.0, 200.0, &tr("tokens"), 14.0, c(TEAL));
        }
        _ => one_row(s, 206.0, &d, 99, s.on(0.8, 1.6)),
    }
}

// ---- 8 making pictures and sound ----

/// The funnel between two pictures: bars that get short and long again; the middle is `mid` high.
fn neck(s: &mut Stage, x: f32, w: f32, mid: f32, lit: f32) {
    for i in 0..11 {
        let u = i as f32 / 10.0;
        let h = lerp(mid, 170.0, ((u - 0.5).abs() * 2.0).powf(1.4));
        let near = 1.0 - ((lit - u).abs() * 5.0).min(1.0);
        let col = if i < 5 { TEAL } else if i == 5 { GOLD } else { ORANGE };
        s.fill(x + u * (w - 13.0), 140.0 - h / 2.0, 13.0, h, 4.0, dim(col, 0.35 + 0.6 * near));
    }
}

fn autoencoder(s: &mut Stage) {
    let d = digit(11);
    if s.hands {
        let k = 1 + s.pick(0, 1, &tr("Numbers for each row"), &n0(s.v[0].clamp(0.0, 7.0) + 1.0), 7);
        // The best a linear autoencoder with this neck can do: the strongest layers.
        let (out, kept) = layers_of(&d, k);
        s.heat(28.0, 60.0, 10.0, 16, &d, INK);
        neck(s, 214.0, 212.0, 10.0 + 15.0 * k as f32, 9.0);
        s.mono(320.0, 254.0, 200.0, &format!("16 → {k} → 16"), 16.0, c(GOLD));
        s.heat(452.0, 60.0, 10.0, 16, &out, ORANGE);
        s.result = trf("{} of 16 numbers bring back {} of the picture", &[&k, &pct(kept)]);
        return;
    }
    if s.n == 2 {
        // True to size: 512 × 512 × 3 numbers against 64 × 64 × 4.
        let a = s.on(0.3, 0.6);
        s.fill(70.0, 28.0, 194.0, 194.0, 10.0, dim(TEAL, 0.35 * a));
        s.frame(70.0, 28.0, 194.0, 194.0, 10.0, dim(TEAL, a));
        let b = s.on(1.5, 0.8);
        s.arrow((286.0, 125.0), (410.0, 125.0), b, 2.6, white(0.6));
        let side = 194.0 / 48f32.sqrt();
        s.fill(470.0 - side / 2.0, 125.0 - side / 2.0, side, side, 4.0, dim(GOLD, b));
        s.ring(470.0, 125.0, 32.0 + 5.0 * s.beat(1.8), 1.6, dim(GOLD, 0.6 * b));
        s.txt(167.0, 252.0, 270.0, &trf("{} numbers", &[&thousands(512 * 512 * 3)]), 16.0, dim(TEAL, a));
        s.txt(470.0, 252.0, 270.0, &trf("{} numbers", &[&thousands(64 * 64 * 4)]), 16.0, dim(GOLD, b));
        s.txt(470.0, 190.0, 260.0, &trf("{} times smaller", &[&48]), 15.0, dim(INK, s.on(2.4, 0.5)));
        return;
    }
    let (out, _) = layers_of(&d, if s.n == 0 { 8 } else { 2 });
    s.heat(28.0, 60.0, 10.0, 16, &d, INK);
    let u = s.turn(3.2) * 1.3;
    neck(s, 214.0, 212.0, if s.n == 0 { 150.0 } else { lerp(150.0, 26.0, s.on(0.4, 1.2)) }, u);
    let k = s.on(if s.n == 0 { 1.4 } else { 1.8 }, 0.9);
    let shown: Vec<f32> = out.iter().map(|v| v * k).collect();
    s.heat(452.0, 60.0, 10.0, 16, &shown, ORANGE);
    if s.n == 0 {
        s.txt(108.0, 252.0, 160.0, &tr("in"), 15.0, c(MUTED));
        s.txt(532.0, 252.0, 160.0, &tr("the same, please"), 15.0, dim(ORANGE, k));
    } else {
        s.txt(320.0, 252.0, 260.0, &tr("only a few numbers"), 15.0, dim(GOLD, s.on(1.2, 0.6)));
    }
}

const REAL: (f32, f32) = (0.64, 0.085);
/// The forger after `rounds`: centre and spread of its fakes, and how often the best possible
/// judge is right. Each round every fake moves to where the judge finds it more real.
fn duel(rounds: usize) -> (f32, f32, f32) {
    let (mut m, mut sd) = (0.22f32, 0.14f32);
    let trust = |x: f32, m: f32, sd: f32| { let p = bell(x, REAL.0, REAL.1) + 1e-6; (p / (p + bell(x, m, sd))).ln() };
    for _ in 0..rounds {
        let (mut gm, mut gs, mut w) = (0.0, 0.0, 0.0);
        for k in 0..21 {
            let z = -2.0 + k as f32 * 0.2;
            let x = m + sd * z;
            let g = ((trust(x + 2e-3, m, sd) - trust(x - 2e-3, m, sd)) / 4e-3).clamp(-20.0, 20.0);
            let p = bell(z, 0.0, 1.0);
            gm += g * p;
            gs += g * z * p;
            w += p;
        }
        m += 0.0022 * gm / w;
        sd = (sd + 0.0022 * gs / w).clamp(0.04, 0.3);
    }
    // Right in half the cases, plus half of the area where the two curves differ.
    let apart: f32 = (0..400).map(|i| i as f32 / 200.0 - 0.5).map(|x| (bell(x, REAL.0, REAL.1) - bell(x, m, sd)).abs()).sum::<f32>() / 200.0;
    (m, sd, 0.5 + apart / 4.0)
}
/// A forged digit: the worse the forger, the more it is noise.
fn forged(which: usize, bad: f32) -> Vec<f32> {
    digit(which).iter().enumerate().map(|(i, v)| lerp(*v, hash01(i as u32, which as u32 + 40), bad.clamp(0.0, 1.0))).collect()
}

fn gan(s: &mut Stage) {
    if s.hands {
        let r = s.pick(0, 1, &tr("Rounds"), &n0(s.v[0]), 24);
        let (m, sd, right) = duel(r);
        let (x, y, w, h) = (30.0, 40.0, 420.0, 190.0);
        s.line((x, y + h), (x + w, y + h), 1.2, white(0.3));
        for ((m, sd), col) in [(REAL, TEAL), ((m, sd), PINK)] {
            let line = s.plot(x, y, w, h, |u| bell(u, m, sd) / 5.4);
            s.under(&line, y + h, dim(col, 0.2));
            s.poly(&line, 3.0, c(col));
        }
        s.txt(110.0, 254.0, 160.0, &tr("fake"), 15.0, c(PINK));
        s.txt(300.0, 254.0, 160.0, &tr("real"), 15.0, c(TEAL));
        s.heat(485.0, 44.0, 7.5, 16, &forged(4, (right - 0.5) * 1.9), PINK);
        s.txt(545.0, 188.0, 184.0, &tr("the judge is right"), 13.5, c(MUTED));
        s.mono(545.0, 222.0, 120.0, &pct(right), 26.0, c(GOLD));
        s.result = trf("After {} rounds the judge is right {} of the time", &[&r, &pct(right)]);
        return;
    }
    match s.n {
        0 => {
            for (i, (w, y, col)) in [(mark("forger"), 74.0, PINK), (mark("real pictures"), 216.0, TEAL)].iter().enumerate() {
                let a = s.on(0.3 + 0.6 * i as f32, 0.5);
                s.card(18.0, y - 32.0, 148.0, 64.0, *col, a);
                s.txt(92.0, *y, 134.0, &tr(w), 16.0, dim(INK, a));
                let u = (s.turn(3.0) + 0.5 * i as f32).fract();
                let pic = if i == 0 { forged(4, 0.55) } else { digit(4) };
                let fade = a * (1.0 - ((u - 0.8) * 5.0).max(0.0));
                let pic: Vec<f32> = pic.iter().map(|v| v * fade).collect();
                s.heat(lerp(176.0, 330.0, soft(u)), lerp(y - 40.0, 110.0, soft(u)), 5.0, 16, &pic, *col);
            }
            s.card(440.0, 90.0, 160.0, 120.0, GOLD, 1.0);
            s.txt(520.0, 126.0, 146.0, &tr("judge"), 18.0, c(INK));
            s.txt(520.0, 172.0, 146.0, &tr("real or fake?"), 15.0, dim(GOLD, 0.5 + 0.5 * s.beat(1.6)));
        }
        1 => {
            let caught = ((s.t / 3.0) as usize).is_multiple_of(2);
            let k = phase((s.t / 3.0).fract() * 1.4);
            for (x, w, col, on) in [(130.0, mark("forger"), PINK, caught), (510.0, mark("judge"), GOLD, !caught)] {
                s.card(x - 85.0, 96.0, 170.0, 90.0, col, if on { 0.6 + 0.8 * k } else { 0.5 });
                s.txt(x, 141.0, 150.0, &tr(w), 18.0, c(INK));
            }
            s.heat(290.0, 96.0, 3.8, 16, &forged(4, 0.35), PINK);
            s.arrow((222.0, 126.0), (282.0, 126.0), 1.0, 2.0, white(0.5));
            s.arrow((358.0, 126.0), (418.0, 126.0), 1.0, 2.0, white(0.5));
            s.tick(320.0, 74.0, !caught, k);
            let (a, b) = if caught { ((510.0, 196.0), (130.0, 196.0)) } else { ((130.0, 196.0), (510.0, 196.0)) };
            s.curve(a, b, if caught { 0.14 } else { -0.14 }, k, 3.0, c(if caught { PINK } else { GOLD }));
            s.txt(320.0, 270.0, 420.0, &if caught { tr("caught: the forger learns") } else { tr("fooled: the judge learns") }, 16.0, c(if caught { PINK } else { GOLD }));
        }
        _ => {
            let (x, y, w, h) = (50.0, 30.0, 360.0, 190.0);
            s.axes(x, y, w, h);
            let pts: Vec<(f32, f32)> = (0..=24).map(|r| (x + r as f32 / 24.0 * w, y + h - (duel(r).2 - 0.4) / 0.6 * h)).collect();
            let k = s.on(0.4, 5.0);
            s.grow(&pts, k, 3.2, c(GOLD));
            let half = y + h - 0.1 / 0.6 * h;
            s.dashed((x, half), (x + w, half), white(0.35));
            s.mono(26.0, half, 44.0, "50%", 13.5, c(MUTED));
            s.txt(x + w / 2.0, 250.0, 300.0, &tr("rounds"), 14.0, c(MUTED));
            let right = duel((k * 24.0) as usize).2;
            s.heat(464.0, 46.0, 8.0, 16, &forged(4, (right - 0.5) * 1.9), PINK);
            s.txt(528.0, 196.0, 170.0, &tr("the judge is right"), 13.5, c(MUTED));
            s.mono(528.0, 226.0, 120.0, &pct(right), 26.0, c(GOLD));
        }
    }
}

/// Four little drawings, their captions, and where both networks put them (made up).
const PAIRS: [(&str, [f32; 3], [f32; 3], u32); 4] = [
    (mark("the sun over the sea"), [0.95, 0.25, 0.05], [0.9, 0.35, 0.0], GOLD),
    (mark("a green tree"), [0.3, 0.9, 0.1], [0.25, 0.95, 0.2], TEAL),
    (mark("a small house"), [0.1, 0.5, 0.85], [0.0, 0.4, 0.95], ORANGE),
    (mark("a red car"), [0.25, 0.05, 0.95], [0.35, 0.0, 0.9], PINK),
];
fn drawing(s: &mut Stage, i: usize, x: f32, y: f32, k: f32, a: f32) {
    s.fill(x - 34.0 * k, y - 24.0 * k, 68.0 * k, 48.0 * k, 6.0, c(PANEL));
    match i {
        0 => {
            s.dot(x, y + 2.0 * k, 12.0 * k, dim(GOLD, a));
            for j in 0..5 {
                let t = (j as f32 + 0.5) * TAU / 10.0;
                s.line((x - t.cos() * 15.0 * k, y + 2.0 * k - t.sin() * 15.0 * k), (x - t.cos() * 20.0 * k, y + 2.0 * k - t.sin() * 20.0 * k), 2.0 * k, dim(GOLD, a));
            }
            s.fill(x - 34.0 * k, y + 6.0 * k, 68.0 * k, 18.0 * k, 4.0, c(BLUE).mix(c(PANEL), 1.0 - 0.8 * a));
        }
        1 => {
            s.fill(x - 3.0 * k, y + 2.0 * k, 6.0 * k, 19.0 * k, 1.5, dim(ORANGE, 0.8 * a));
            for (dx, dy, r) in [(-9.0, -2.0, 10.0), (9.0, -2.0, 10.0), (0.0, -10.0, 11.0)] {
                s.dot(x + dx * k, y + dy * k, r * k, c(TEAL).mix(c(PANEL), 1.0 - a));
            }
        }
        2 => {
            s.fill(x - 14.0 * k, y - 2.0 * k, 28.0 * k, 22.0 * k, 1.5, dim(ORANGE, 0.75 * a));
            for j in 0..12 {
                let u = j as f32 / 11.0;
                s.fill(x - 19.0 * u * k, y - (19.0 - 17.0 * u) * k, 38.0 * u * k + 0.5, 2.0 * k, 0.0, dim(PINK, 0.9 * a));
            }
            s.fill(x - 3.5 * k, y + 8.0 * k, 7.0 * k, 12.0 * k, 1.0, c(PANEL));
        }
        _ => {
            s.fill(x - 14.0 * k, y - 11.0 * k, 26.0 * k, 14.0 * k, 5.0 * k, dim(PINK, 0.6 * a));
            s.fill(x - 25.0 * k, y - 1.0 * k, 50.0 * k, 13.0 * k, 5.0 * k, dim(PINK, a));
            for dx in [-13.0, 13.0] {
                s.dot(x + dx * k, y + 13.0 * k, 6.0 * k, dim(INK, a));
                s.dot(x + dx * k, y + 13.0 * k, 2.6 * k, c(PANEL));
            }
        }
    }
    s.frame(x - 34.0 * k, y - 24.0 * k, 68.0 * k, 48.0 * k, 6.0, white(0.3 * a));
}

fn clip(s: &mut Stage) {
    if s.n < 2 && !s.hands {
        if s.n == 0 {
            // Both roads end at the same place.
            let i = (s.t / 3.4) as usize % 2 + 1;
            let u = (s.t / 3.4).fract();
            let k = |at: f32| ((u - at) * 6.0).clamp(0.0, 1.0);
            drawing(s, i, 82.0, 84.0, 1.5, 1.0);
            s.chip(92.0, 218.0, 164.0, &tr(PAIRS[i].0), PAIRS[i].3, 1.0);
            for (y, col) in [(84.0, BLUE), (218.0, PURPLE)] {
                s.arrow((178.0, y), (212.0, y), k(0.05), 2.2, white(0.55));
                s.net(236.0, y - 38.0, 80.0, 76.0, &[3, 4, 2], if u < 0.4 { u * 2.6 } else { -1.0 });
                s.arrow((332.0, y), (508.0, 150.0 + (y - 150.0) * 0.16), k(0.35), 2.2, dim(col, 0.8));
            }
            s.frame(400.0, 36.0, 216.0, 228.0, 12.0, white(0.25));
            for j in 1..5 {
                s.line((400.0 + j as f32 * 43.2, 40.0), (400.0 + j as f32 * 43.2, 260.0), 0.8, white(0.07));
                s.line((404.0, 36.0 + j as f32 * 45.6), (612.0, 36.0 + j as f32 * 45.6), 0.8, white(0.07));
            }
            s.dot(524.0, 143.0, 8.0, dim(BLUE, k(0.5)));
            s.dot(524.0, 157.0, 8.0, dim(PURPLE, k(0.5)));
            s.ring(524.0, 150.0, 24.0, 1.6, dim(GOLD, k(0.55)));
            return;
        }
        // Pictures start beside a wrong caption and are pulled to their own.
        let k = s.on(1.4, 2.4);
        let wrong = [2usize, 0, 3, 1];
        for (i, p) in PAIRS.iter().enumerate() {
            let y = |r: usize| 42.0 + r as f32 * 72.0;
            let (from, to) = ((110.0, y(wrong[i])), (330.0, y(i)));
            let (x, yy) = (lerp(from.0, to.0, k), lerp(from.1, to.1, k));
            s.dashed((x + 40.0, yy), (406.0, y(i)), dim(p.3, 0.7));
            drawing(s, i, x, yy, 1.15, 1.0);
            s.chip(510.0, y(i), 200.0, &tr(p.0), p.3, 1.0);
        }
        return;
    }
    let i = if s.hands {
        let i = s.v[0].round().clamp(0.0, 3.0) as usize;
        s.pick(0, 1, &tr("Caption"), &tr(PAIRS[i].0), 3)
    } else {
        (s.t / 3.6) as usize % 4
    };
    let g = if s.hands { 1.0 } else { phase((s.t / 3.6).fract() * 2.0) };
    s.chip(320.0, 30.0, 300.0, &tr(PAIRS[i].0), PAIRS[i].3, 1.0);
    let fit: Vec<f32> = PAIRS.iter().map(|p| cosine(&p.1, &PAIRS[i].2)).collect();
    let best = (0..4).max_by(|a, b| fit[*a].total_cmp(&fit[*b])).unwrap_or(0);
    for (j, v) in fit.iter().enumerate() {
        let x = 92.0 + j as f32 * 152.0;
        drawing(s, j, x, 108.0, 1.6, 1.0);
        if j == best {
            s.frame(x - 60.0, 64.0, 120.0, 88.0, 10.0, dim(GOLD, g));
        }
        s.fill(x - 54.0, 176.0, 108.0, 22.0, 6.0, white(0.06));
        s.fill(x - 54.0, 176.0, (108.0 * v.max(0.0) * g).max(1.0), 22.0, 6.0, dim(if j == best { GOLD } else { BLUE }, 0.85));
        s.mono(x, 218.0, 90.0, &n2(*v), 17.0, c(if j == best { GOLD } else { INK }));
    }
    s.txt(320.0, 256.0, 560.0, &tr("1 = the same direction on the map, 0 = nothing in common"), 13.5, c(MUTED));
    s.result = trf("Picture {} fits best: {}", &[&(best + 1), &n2(fit[best])]);
}

// ---- 9 other kinds of AI ----

const GOAL: usize = 4;
const PIT: usize = 9;
const WALL: usize = 6;
/// Up, right, down, left.
const MOVES: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

fn next_place(i: usize, m: usize) -> usize {
    let (x, y) = (i as i32 % 5 + MOVES[m].0, i as i32 / 5 + MOVES[m].1);
    let j = (y * 5 + x) as usize;
    if !(0..5).contains(&x) || !(0..3).contains(&y) || j == WALL { i } else { j }
}
/// The notebook after `sweeps` passes: reward + 0.9 · the best move of the next place.
fn notebook(sweeps: usize) -> [[f32; 4]; 15] {
    let mut q = [[0.0f32; 4]; 15];
    for _ in 0..sweeps {
        let old = q;
        for i in 0..15 {
            if [GOAL, PIT, WALL].contains(&i) {
                continue;
            }
            for m in 0..4 {
                let j = next_place(i, m);
                q[i][m] = match j {
                    GOAL => 1.0,
                    PIT => -1.0,
                    _ => 0.9 * old[j].iter().copied().fold(f32::MIN, f32::max),
                };
            }
        }
    }
    q
}
fn best_move(q: &[f32; 4]) -> Option<usize> {
    let m = (0..4).rev().max_by(|a, b| q[*a].total_cmp(&q[*b]))?;
    (q[m] > 0.0).then_some(m)
}

fn q_table(s: &mut Stage) {
    let sweeps = if s.hands { s.pick(0, 1, &tr("Times over the notebook"), &n0(s.v[0]), 8) } else { [0, (s.t > 2.0) as usize, 1 + stepped(s, 1.1, 7)][s.n.min(2)] };
    let q = notebook(sweeps);
    let (cw, ch) = (112.0, 88.0);
    let at = |i: usize| (40.0 + (i % 5) as f32 * cw, 18.0 + (i / 5) as f32 * ch);
    let mut known = 0;
    for i in 0..15 {
        let (x, y) = at(i);
        let (mx, my) = (x + cw / 2.0 - 2.0, y + ch / 2.0 - 2.0);
        if i == WALL {
            s.fill(x, y, cw - 4.0, ch - 4.0, 8.0, white(0.2));
            continue;
        }
        if i == GOAL || i == PIT {
            let col = if i == GOAL { GOLD } else { PINK };
            s.fill(x, y, cw - 4.0, ch - 4.0, 8.0, dim(col, 0.3 + 0.15 * s.beat(1.8)));
            s.mono(mx, my, 80.0, if i == GOAL { "+1" } else { "−1" }, 25.0, c(col));
            continue;
        }
        let best = best_move(&q[i]);
        let v = best.map_or(0.0, |m| q[i][m]);
        s.fill(x, y, cw - 4.0, ch - 4.0, 8.0, if v > 0.0 { dim(TEAL, 0.08 + 0.42 * v * v) } else { white(0.05) });
        for m in 0..4 {
            let (dx, dy) = (MOVES[m].0 as f32, MOVES[m].1 as f32);
            let w = q[i][m];
            let col = if Some(m) == best { c(GOLD) } else if w < 0.0 { c(PINK) } else { dim(MUTED, if w == 0.0 { 0.55 } else { 1.0 }) };
            s.mono(mx + dx * 35.0, my + dy * 29.0, 36.0, &if w.fract() == 0.0 { n0(w) } else { n2(w) }, 12.5, col);
        }
        if let Some(m) = best {
            known += 1;
            let (dx, dy) = (MOVES[m].0 as f32, MOVES[m].1 as f32);
            s.arrow((mx - dx * 11.0, my - dy * 11.0), (mx + dx * 11.0, my + dy * 11.0), 1.0, 3.0, c(GOLD));
        }
    }
    if s.n == 0 && !s.hands {
        // The agent walks about; the notebook is still empty.
        let path = [10usize, 11, 12, 7, 2, 1, 0, 5, 10];
        let k = (s.t * 1.1) % (path.len() as f32 - 1.0);
        let (a, b) = (at(path[k as usize]), at(path[k as usize + 1]));
        let e = soft(k.fract());
        s.dot(lerp(a.0, b.0, e) + cw / 2.0 - 2.0, lerp(a.1, b.1, e) + ch / 2.0 - 2.0, 11.0, c(ORANGE));
    } else {
        let p = at(10);
        s.frame(p.0 + 2.0, p.1 + 2.0, cw - 8.0, ch - 8.0, 7.0, c(ORANGE));
    }
    s.result = trf("{} of {} places know a way to the goal", &[&known, &12]);
}

/// The chance that each machine pays.
const PAYS: [f32; 3] = [0.35, 0.5, 0.7];
const TRIES: usize = 200;
/// Mean reward and the share of turns on each machine: 120 players, 200 turns each, who pick
/// at random with chance `eps` and else take what paid best so far (at the start: the first).
fn play(eps: f32) -> (f32, [f32; 3]) {
    let mut seed = 0x2545_F491u32;
    let mut roll = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / 16_777_216.0
    };
    let (mut sum, mut share) = (0.0f32, [0.0f32; 3]);
    let players = 120;
    for _ in 0..players {
        let (mut won, mut tried) = ([0.0f32; 3], [0.0f32; 3]);
        for _ in 0..TRIES {
            let paid = |a: usize| won[a] / f32::max(tried[a], 1.0);
            let arm = if roll() < eps { ((roll() * 3.0) as usize).min(2) } else { (0..3).rev().max_by(|a, b| paid(*a).total_cmp(&paid(*b))).unwrap_or(0) };
            let r = if roll() < PAYS[arm] { 1.0 } else { 0.0 };
            won[arm] += r;
            tried[arm] += 1.0;
            sum += r;
            share[arm] += 1.0;
        }
    }
    let n = (players * TRIES) as f32;
    (sum / n, share.map(|v| v / n))
}
fn plays() -> &'static Vec<(f32, [f32; 3])> {
    static ALL: std::sync::OnceLock<Vec<(f32, [f32; 3])>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| (0..=20).map(|i| play(i as f32 / 20.0)).collect())
}
/// A machine with a window and a slot.
fn machine(s: &mut Stage, x: f32, y: f32, k: f32, i: usize, word: &str, glow: f32) {
    s.card(x - 46.0 * k, y - 58.0 * k, 92.0 * k, 116.0 * k, HUES[i], 0.8 + 0.6 * glow);
    s.fill(x - 34.0 * k, y - 44.0 * k, 68.0 * k, 44.0 * k, 6.0, dim(HUES[i], 0.25));
    s.txt(x, y - 22.0 * k, 64.0 * k, word, 20.0 * k, c(INK));
    s.fill(x - 22.0 * k, y + 28.0 * k, 44.0 * k, 8.0 * k, 4.0, white(0.3));
    s.line((x + 46.0 * k, y - 6.0 * k), (x + 58.0 * k, y - 26.0 * k), 3.0 * k, dim(HUES[i], 0.9));
    s.dot(x + 58.0 * k, y - 28.0 * k, 5.0 * k, c(HUES[i]));
}
fn turns(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, share: &[f32; 3], k: f32) {
    let v = share.map(|q| q * k);
    s.bars(x, y, w, h, &v, |i| HUES[i]);
    for i in 0..3 {
        let cx = x + w / 3.0 * (i as f32 + 0.5);
        s.mono(cx, y + h - v[i] * h - 13.0, w / 3.0, &pct(share[i]), 14.0, dim(INK, k));
        s.txt(cx, y + h + 16.0, w / 3.0, ["A", "B", "C"][i], 15.0, c(HUES[i]));
    }
}

fn explore(s: &mut Stage) {
    if s.hands {
        let i = s.pick(0, 1, &tr("Picks at random"), &pct(s.v[0].clamp(0.0, 20.0) / 20.0), 20);
        let all = plays();
        let (won, share) = all[i];
        turns(s, 40.0, 50.0, 210.0, 170.0, &share, 1.0);
        s.txt(145.0, 268.0, 230.0, &tr("turns on each machine"), 13.5, c(MUTED));
        let (x, y, w, h) = (330.0, 50.0, 270.0, 170.0);
        s.axes(x, y, w, h);
        let at = |j: usize| (x + j as f32 / 20.0 * w, y + h - (all[j].0 - 0.3) / 0.43 * h);
        let top = y + h - (PAYS[2] - 0.3) / 0.43 * h;
        s.dashed((x, top), (x + w, top), dim(PINK, 0.7));
        let pts: Vec<(f32, f32)> = (0..=20).map(at).collect();
        s.poly(&pts, 2.8, c(GOLD));
        s.dot(at(i).0, at(i).1, 7.5, c(GOLD));
        s.ring(at(i).0, at(i).1, 13.0, 1.5, dim(GOLD, 0.6));
        s.txt(x + w / 2.0, 30.0, 270.0, &tr("coins in 100 turns"), 13.5, c(GOLD));
        s.txt(x + w / 2.0, 244.0, 270.0, &tr("picks at random"), 13.5, c(MUTED));
        s.result = trf("{} at random: {} coins in 100 turns", &[&pct(i as f32 / 20.0), &n0(won * 100.0)]);
        return;
    }
    match s.n {
        0 => {
            for i in 0..3 {
                let x = 130.0 + i as f32 * 190.0;
                let turn = (s.t / 0.8) as usize;
                let mine = turn % 3 == i;
                let u = (s.t / 0.8).fract();
                machine(s, x, 116.0, 1.35, i, "?", if mine { 1.0 - u } else { 0.0 });
                // Coins that fell so far.
                let tried = turn / 3 + usize::from(turn % 3 > i);
                let won = (0..tried).filter(|r| hash01(*r as u32 + 1, 30 + i as u32) < PAYS[i]).count();
                for j in 0..won.min(8) {
                    s.dot(x - 42.0 + (j % 4) as f32 * 28.0, 222.0 + (j / 4) as f32 * 28.0, 10.0, c(GOLD));
                    s.ring(x - 42.0 + (j % 4) as f32 * 28.0, 222.0 + (j / 4) as f32 * 28.0, 6.0, 1.2, dim(PANEL, 0.6));
                }
            }
        }
        1 => {
            let all = plays();
            for (i, (w, j)) in [(mark("always the first good one"), 0usize), (mark("always at random"), 20)].iter().enumerate() {
                let x = 50.0 + i as f32 * 310.0;
                let k = s.on(0.4 + 1.4 * i as f32, 1.0);
                turns(s, x, 40.0, 230.0, 140.0, &all[*j].1, k);
                s.txt(x + 115.0, 228.0, 270.0, &tr(w), 16.0, c(INK));
                s.txt(x + 115.0, 258.0, 270.0, &trf("{} coins in 100 turns", &[&n0(all[*j].0 * 100.0)]), 14.5, dim(GOLD, k));
            }
        }
        _ => {
            // Ten turns: nine take the best so far, one is a surprise.
            let now = (s.t / 0.55) as usize % 10;
            for i in 0..10 {
                let x = along(s, i, 10, 30.0, 610.0);
                let col = if i == 6 { PINK } else { GOLD };
                let on = i == now;
                s.dot(x, 84.0, if on { 25.0 } else { 20.0 }, dim(col, if on { 0.95 } else { 0.35 }));
                s.txt(x, 84.0, 30.0, if i == 6 { "?" } else { "C" }, 16.0, c(INK));
            }
            for i in 0..3 {
                let glow = if now == 6 { 0.0 } else if i == 2 { 1.0 } else { 0.0 };
                let lucky = now == 6 && i == 0;
                machine(s, 180.0 + i as f32 * 140.0, 196.0, 0.95, i, ["A", "B", "C"][i], if lucky { 1.0 } else { glow });
            }
            s.txt(320.0, 26.0, 560.0, &if now == 6 { tr("a surprise") } else { tr("best so far") }, 16.0, c(if now == 6 { PINK } else { GOLD }));
        }
    }
}
