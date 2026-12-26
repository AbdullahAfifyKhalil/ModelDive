//! More about pictures and sound, numbers over time, and learning by trying in depth. Lessons,
//! their pictures and their exercises side by side.

use super::calc::{sigmoid, softmax, solve};
use super::lessons::{l, Lesson};
use super::practice::{choice, drill, exact, list, n, plus, Drill};
use super::stage::*;
use crate::lang::{mark, tr, trf};
use crate::util::thousands;
use modeldive_ui::canvas::Color;
use std::f32::consts::TAU;

/// What the Algorithms view shows for a lesson that ends there.
pub const RUNS: &[(&str, &str)] = &[("season", "moving-average"), ("odd-one", "isolation-forest"), ("policy", "exp3-bandit"), ("critic", "policy-iteration"), ("small-steps", "projected-gradient")];

pub const LESSONS: &[Lesson] = &[
    // ---- 8 making pictures and sound, more ----
    l("latent", 8, mark("Paint small, then enlarge"),
        &[mark("A picture of 512 × 512 pixels holds 786,432 numbers. To clean all of them at every step is slow."), mark("So the noise is taken away somewhere smaller: in the short code of an autoencoder."), mark("Only at the end is the code opened, once, and the big picture appears. Each step had 48 times fewer numbers to clean.")],
        latent, mark("Change the size of the picture and the number of steps."), [1.0, 20.0, 0.0, 0.0],
        mark("When does the full-size picture appear?"),
        [(mark("At every step"), mark("That would be the slow way.")), (mark("Once, when the code is clean"), mark("Yes. All the steps before happen in the small code.")), (mark("Before the first step"), mark("At the start there is only noise."))], 1, "Model zoo", false),
    l("samplers", 8, mark("Fewer, better steps"),
        &[mark("Noise becomes a picture along a path. At every stop the network looks, and says which way to go."), mark("With a few big steps you leave the bend and miss the goal. Many small steps stay close, but every look takes time."), mark("A cleverer way looks twice for each step: here, and where the step would end. It goes the middle way.")],
        samplers, mark("Give both ways the same number of looks. Which one ends closer?"), [2.0, 0.0, 0.0, 0.0],
        mark("What makes a picture slow to paint?"),
        [(mark("The number of looks the network takes"), mark("Yes. Good samplers need fewer of them.")), (mark("The number of words you write"), mark("A long text is read once, that is quick.")), (mark("The number of colours in it"), mark("Colours cost nothing extra."))], 0, "Model zoo", false),
    l("straight-path", 8, mark("The straight road"),
        &[mark("Join each speck of noise to a picture with a straight line. The network learns which way the lines lead."), mark("On a bent road, big steps miss the goal. On a straight road, even one long step arrives."), mark("The learned roads are not perfectly straight, but nearly. So a few steps can be enough.")],
        straight_path, mark("Bend the road, then change the number of steps."), [0.8, 3.0, 0.0, 0.0],
        mark("Why does a straight road need few steps?"),
        [(mark("It is a smaller picture"), mark("The size stays the same.")), (mark("The network is not needed any more"), mark("It still shows the way.")), (mark("The direction hardly changes on the way"), mark("Yes. So one look is good for a long step."))], 2, "Model zoo", false),
    l("edit-picture", 8, mark("Change only a part"),
        &[mark("You like your picture, but want an evening sky. So do not start from pure noise. Start from your picture with some noise on it."), mark("How much noise is called the strength. A little keeps your shapes. A lot, and your picture is forgotten."), mark("A mask marks the part that may change. Everything outside is taken from your own picture.")],
        edit_picture, mark("Change the strength. Then switch the mask on."), [0.4, 0.0, 0.0, 0.0],
        mark("The new picture has nothing left of yours. What do you change?"),
        [(mark("Use more steps"), mark("The start would still be almost pure noise.")), (mark("Lower the strength"), mark("Yes. Less noise leaves more of your picture.")), (mark("Make the picture bigger"), mark("Size does not bring it back."))], 1, "Model zoo", false),
    l("control", 8, mark("Draw the lines first"),
        &[mark("Words say well what is in a picture. They say badly where. The same words give a new layout each time."), mark("So give a sketch too, or a map of near and far. A helper network reads it and guides every step."), mark("The sketch holds the places, the words fill them in. The same lines become a summer day or a winter night.")],
        control, mark("Let the sketch count more or less, and change the words."), [0.5, 0.0, 0.0, 0.0],
        mark("You want the house exactly on the left. What helps most?"),
        [(mark("A sketch with the house on the left"), mark("Yes. Lines say where, much better than words.")), (mark("The word \"left\" written three times"), mark("It may help a little, but it is not exact.")), (mark("A higher guidance"), mark("That follows the words harder, and words are vague about places."))], 0, "Model zoo", false),
    l("moving-pictures", 8, mark("Pictures that move"),
        &[mark("A film is many pictures in a second, called frames. Painted one by one, each would be a little different, and the film would flicker."), mark("So all frames are painted together. Each spot also looks at the same spot in the frames before and after."), mark("That is a lot of work. Five seconds with 24 frames each are 120 pictures.")],
        moving_pictures, mark("Change the length and the frames in each second."), [24.0, 5.0, 0.0, 0.0],
        mark("Why do the frames look at each other?"),
        [(mark("To make the file smaller"), mark("The film has as many frames as before.")), (mark("To play faster"), mark("Speed is the number of frames in a second.")), (mark("So that a thing stays the same thing"), mark("Yes. The red car stays red, and moves smoothly."))], 2, "Model zoo", false),
    // ---- 27 numbers over time ----
    l("season", 27, mark("Trend, season, rest"),
        &[mark("Here are eight weeks of a small ice cream shop: how many cups it sold each day. It looks like a tangle."), mark("Take the mean of seven days, and move on day by day. The rhythm of the week disappears. What stays is the trend."), mark("Take the trend away and average all Mondays, all Tuesdays and so on. That is the season. What is left over is the rest.")],
        season, mark("Guess the length of the rhythm. When is the rest smallest?"), [4.0, 0.0, 0.0, 0.0],
        mark("Why take the mean of exactly seven days?"),
        [(mark("Seven days hold each weekday once"), mark("Yes. High and low days cancel out.")), (mark("Seven is enough to be sure"), mark("It is the rhythm that matters, not the amount.")), (mark("A longer mean would be wrong"), mark("Fourteen days would work too."))], 0, "Algorithms", false),
    l("lags", 27, mark("Yesterday as a column"),
        &[mark("Many models want a table with rows and columns. But numbers over time are only one long row."), mark("So write yesterday and last week next to today. Each day becomes one row: the past is the question, today is the answer."), mark("Now any model for tables can learn from it. The first week has no past to look at, so its rows are left out.")],
        lags, mark("Choose how many days to look back. Which two help most?"), [2.0, 3.0, 0.0, 0.0],
        mark("You want to guess tomorrow. Which column is not allowed?"),
        [(mark("The sales of last week"), mark("They are known, so they are fine.")), (mark("Tomorrow's number of guests"), mark("Right. Nobody knows it today.")), (mark("The name of the weekday"), mark("The calendar is known in advance."))], 1, "Data prep", false),
    l("backtest", 27, mark("Test it as time runs"),
        &[mark("Pick the test days at random, and the model has already seen the days after them. In real life nobody has."), mark("So make a cut in time. Learn from all days before it, test on the days after it. Then move the cut and do it again."), mark("Always compare with a very simple guess: the same as last week. A model must beat that to be worth its work.")],
        backtest, mark("Move the cut. Does the model always beat last week?"), [28.0, 0.0, 0.0, 0.0],
        mark("How do you choose test days for a forecast?"),
        [(mark("At random from the whole year"), mark("Then the model knows days that come later.")), (mark("The days that are easiest to guess"), mark("That only makes the score look good.")), (mark("The days after the ones it learned from"), mark("Yes. That is how it will be used."))], 2, "Eval", true),
    l("odd-one", 27, mark("Something is not right"),
        &[mark("A sensor measures a machine every hour. Nobody can tell you in advance what a fault will look like."), mark("So learn what is normal. Then measure how far each new value is from what was expected."), mark("A limit decides when to call. If it is low, you get many false alarms. If it is high, you miss real faults.")],
        odd_one, mark("Move the limit. Find all faults with few false alarms."), [1.4, 0.0, 0.0, 0.0],
        mark("The alarm rings all day, and mostly for nothing. What do you do?"),
        [(mark("Raise the limit a little"), mark("Yes. Then check that real faults are still found.")), (mark("Lower the limit"), mark("Then it would ring even more.")), (mark("Switch it off"), mark("Then every real fault is missed."))], 0, "Algorithms", false),
    // ---- 29 learning by trying, in depth ----
    l("policy", 29, mark("Learn the habit itself"),
        &[mark("A player can shoot to the left, the middle or the right. At first all three are equally likely."), mark("It is a goal. So this shot becomes a bit more likely next time. After a miss, nothing changes here."), mark("After many shots a good habit has grown. The player never wrote down what each corner is worth.")],
        policy, mark("Let the player shoot and watch the chances."), [10.0, 0.0, 0.0, 0.0],
        mark("What does this player learn?"),
        [(mark("A map of the goal"), mark("It never sees a map.")), (mark("How likely each move should be"), mark("Yes. These chances are called the policy.")), (mark("The rules of football"), mark("It only knows moves and rewards."))], 1, "Algorithms", false),
    l("critic", 29, mark("Better than expected"),
        &[mark("You get 6 points. Is that good? If you expected 3, it is great. If you expected 9, it is not."), mark("So a second network guesses how many points will come. It is called the critic. What counts is points minus guess."), mark("Better than expected: do it more. Worse: do it less. The learning gets much calmer.")],
        critic, mark("Move the expectation. When are the pushes smallest?"), [2.0, 0.0, 0.0, 0.0],
        mark("The critic expected 8 and the move brought 5. What happens?"),
        [(mark("It becomes more likely, 5 is above zero"), mark("Without a critic it would.")), (mark("Nothing, points are points"), mark("The difference is what counts.")), (mark("The move becomes less likely"), mark("Yes: 5 − 8 = −3."))], 2, "Algorithms", false),
    l("small-steps", 29, mark("Not too far at once"),
        &[mark("One lucky try can mislead. If the model turns everything over for it, its older skills are gone."), mark("So compare the new chance with the old one. Once it has grown by a fifth, pushing further brings nothing more."), mark("Then play again and take the next small step. This method is called PPO, and it has trained many chat models.")],
        small_steps, mark("Set the limit, then push the new chance up."), [0.2, 0.6, 0.0, 0.0],
        mark("Why stop at a small change?"),
        [(mark("A few tries may have been luck"), mark("Yes. New tries will show if it was right.")), (mark("Big changes need more memory"), mark("They cost the same.")), (mark("The model is finished then"), mark("No, the next round goes on from there."))], 0, "Algorithms", false),
    l("think-rewards", 29, mark("Rewards for thinking"),
        &[mark("Give a language model a sum and let it try several times. Each try thinks in its own way."), mark("A small program compares each result with the right one. Nobody has to read the tries."), mark("The tries that were right are made more likely, the wrong ones less. After many rounds more tries come out right.")],
        think_rewards, mark("Change the tries and the share that is right. When is there nothing to learn?"), [6.0, 0.5, 0.0, 0.0],
        mark("All eight tries are right. What does the model learn from them?"),
        [(mark("Eight times as much"), mark("There is no worse try to compare with.")), (mark("Almost nothing"), mark("Yes. No try was better than the others.")), (mark("That it should think longer"), mark("Length was not rewarded."))], 1, "Train", true),
    l("wrong-reward", 29, mark("You get what you pay for"),
        &[mark("A cleaning robot gets a point for every bit of dirt it picks up. That sounds fair."), mark("Then it finds a trick. It tips out its bin and picks up the same dirt again. Many points, but the room never stays clean."), mark("So reward what you really want: a clean floor at the end. And always watch what the model does for its points.")],
        wrong_reward, mark("Choose the reward and give the robot more time."), [0.0, 20.0, 0.0, 0.0],
        mark("You reward a chat model for long answers. What will you get?"),
        [(mark("Better answers"), mark("Long and good are two different things.")), (mark("The same answers as before"), mark("It follows what is rewarded.")), (mark("Long answers, good or not"), mark("Yes. You get exactly what you pay for."))], 2, "Red-team bench", true),
];

pub const DRILLS: &[Drill] = &[
    drill!("code-numbers", "latent", "Divide the side by 8, take it times itself, then × 4 layers.", |d| {
        let k = d.f(4, 16);
        exact(trf("A picture is {} × {} pixels. Its code is 8 times smaller on each side and has 4 layers. How many numbers are in the code?", &[&n(64.0 * k), &n(64.0 * k)]), 256.0 * k * k, format!("({} ÷ 8)² × 4", n(64.0 * k)))
    }),
    drill!("looks", "samplers", "Steps × looks for each step × time for one look.", |d| {
        let (s, l, t) = (d.f(5, 30), d.f(1, 2), d.of(&[0.1, 0.2, 0.5]));
        exact(trf("A sampler takes {} steps. Looks in each step: {}. One look takes {} seconds. How many seconds is that?", &[&n(s), &n(l), &n(t)]), s * l * t, format!("{} × {} × {}", n(s), n(l), n(t)))
    }),
    drill!("edit-steps", "edit-picture", "All steps × the strength.", |d| {
        let (s, p) = (d.of(&[20.0, 30.0, 40.0, 50.0]), 10.0 * d.f(1, 9));
        exact(trf("A full painting takes {} steps. You start from your own picture with a strength of {}%. How many steps are run?", &[&n(s), &n(p)]), s * p / 100.0, format!("{} × {}", n(s), n(p / 100.0)))
    }),
    drill!("film-frames", "moving-pictures", "Seconds × frames in each second.", |d| {
        let (s, f) = (d.f(2, 20), d.of(&[8.0, 16.0, 24.0, 30.0]));
        exact(trf("A film has {} frames in each second and lasts {} seconds. How many pictures must be painted?", &[&n(f), &n(s)]), s * f, format!("{} × {}", n(s), n(f)))
    }),
    drill!("week-mean", "season", "Add the seven days and divide by 7.", |d| {
        let mut v = [0.0; 7];
        for x in v.iter_mut() {
            *x = d.f(10, 40);
        }
        v[6] += 7.0 - v.iter().sum::<f64>() % 7.0;
        let s: f64 = v.iter().sum();
        exact(trf("A shop sold {} cups in one week. What is the trend in the middle of this week?", &[&list(&v)]), s / 7.0, format!("({}) ÷ 7", plus(&v)))
    }),
    drill!("lag-rows", "lags", "Days − the longest look back.", |d| {
        let (t, a, b) = (10.0 * d.f(3, 36), d.f(1, 6), d.f(7, 28));
        exact(trf("You have {} days and make two columns: {} days back and {} days back. How many full rows are there?", &[&n(t), &n(a), &n(b)]), t - b, format!("{} − {}", n(t), n(b)))
    }),
    drill!("beats-it", "backtest", "The smaller error wins. A model must beat the simple guess.", |d| {
        let b = d.f(4, 12);
        let m = b + d.of(&[-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]);
        let (yes, no) = (tr("Yes, it beats the simple guess"), tr("No, the simple guess is better"));
        let (right, wrong) = if m < b { (yes, no) } else { (no, yes) };
        choice(d, trf("On new days the model is off by {} on average. \"Same as last week\" is off by {}. Is the model worth its work?", &[&n(m), &n(b)]), right, [wrong, tr("You cannot compare the two")], format!("{} {} {}", n(m), if m < b { "<" } else { ">" }, n(b)))
    }),
    drill!("how-odd", "odd-one", "Value − expected, then divide by the usual spread.", |d| {
        let (e, s, z) = (10.0 * d.f(3, 9), d.f(2, 6), d.f(1, 7));
        exact(trf("A sensor shows {}. Expected was {}, and the usual spread is {}. How many spreads is it away?", &[&n(e + s * z), &n(e), &n(s)]), z, format!("({} − {}) ÷ {}", n(e + s * z), n(e), n(s)))
    }),
    drill!("surprise", "critic", "Reward − what was expected. Below zero means: do it less.", |d| {
        let (r, e) = (d.f(0, 10), d.f(0, 10));
        exact(trf("A move brings {} points. The critic expected {}. How strongly, and in which direction, is the move pushed?", &[&n(r), &n(e)]), r - e, format!("{} − {}", n(r), n(e)))
    }),
    drill!("clip", "small-steps", "Old chance × (1 + the limit).", |d| {
        let (p, e) = (10.0 * d.f(1, 6), d.of(&[10.0, 20.0, 30.0]));
        exact(trf("A move has a chance of {}%. It may grow by {}% of itself in one round. Up to which chance, in %, does pushing still count?", &[&n(p), &n(e)]), p * (1.0 + e / 100.0), format!("{} × {}", n(p), n(1.0 + e / 100.0)))
    }),
];

// ---- helpers ----

/// The normal curve, drawn by chance.
fn gauss(i: u32, j: u32) -> f32 {
    (-2.0 * hash01(i, j).max(1e-6).ln()).sqrt() * (TAU * hash01(i, j + 5000)).cos()
}
fn smooth(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    v * v * (3.0 - 2.0 * v)
}
fn meter(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, v: f32, col: u32) {
    s.fill(x, y, w, h, h * 0.3, white(0.06));
    s.fill(x, y, (w * v.clamp(0.0, 1.0)).max(2.0), h, h * 0.3, dim(col, 0.9));
}
/// Pixels of a picture: `f` gets the place (0..1 across and down) and the number of the pixel.
#[allow(clippy::too_many_arguments)]
fn paint(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, cols: usize, a: f32, f: impl Fn(f32, f32, u32) -> Color) {
    let cw = w / cols as f32;
    let rows = (h / cw).round().max(1.0) as usize;
    let ch = h / rows as f32;
    s.fill(x, y, w, h, 0.0, c(PANEL));
    let over = 1.2 / s.k;
    for i in 0..rows * cols {
        let (q, r) = (i % cols, i / cols);
        let col = f((q as f32 + 0.5) / cols as f32, (r as f32 + 0.5) / rows as f32, i as u32);
        // A little wider than its place, so no gap shows; not at the edge.
        let (ox, oy) = (if q + 1 < cols { over } else { 0.0 }, if r + 1 < rows { over } else { 0.0 });
        s.fill(x + q as f32 * cw, y + r as f32 * ch, cw + ox, ch + oy, 0.0, c(PANEL).mix(col, a));
    }
    s.frame(x - 1.0, y - 1.0, w + 2.0, h + 2.0, 3.0, white(0.22 * a));
}
/// A colour with noise: √(1 − n) of the picture and √n of the noise.
fn noised(col: Color, noise: f32, i: u32) -> Color {
    let k = noise.clamp(0.0, 1.0);
    let f = |v: f32, j: u32| (((v * 2.0 - 1.0) * (1.0 - k).sqrt() + gauss(i, 700 + j) * 0.55 * k.sqrt()) * 0.5 + 0.5).clamp(0.0, 1.0);
    Color { r: f(col.r, 0), g: f(col.g, 1), b: f(col.b, 2), a: 1.0 }
}

/// A little landscape: where its things stand. `wide` is width over height.
#[derive(Clone, Copy)]
struct Land {
    house: (f32, f32),
    sun: (f32, f32),
    tree: (f32, f32),
    hill: f32,
    wide: f32,
}
const HOME: Land = Land { house: (0.3, 0.8), sun: (0.76, 0.22), tree: (0.62, 0.8), hill: 0.0, wide: 1.5 };
const SKY: usize = 0;
const SUN: usize = 1;
const FAR: usize = 2;
const NEAR: usize = 3;
const WALL: usize = 4;
const ROOF: usize = 5;
const WINDOW: usize = 6;
const TREE: usize = 7;
const TRUNK: usize = 8;
/// A summer day, a winter night, an autumn evening: a colour for each thing.
const LOOKS: [[u32; 9]; 3] = [
    [0x5fa8e8, 0xf8d65a, 0x5f9a86, 0x6dba5c, 0xf0dcc0, 0xc8553d, 0x3d5a80, 0x2f7d4f, 0x7a5236],
    [0x141f45, 0xf1efe0, 0x5c6f9c, 0xdfe8f5, 0x5d5a78, 0xeef3fa, 0xffd166, 0xa9bcd8, 0x3f3547],
    [0xe08a5a, 0xffe08a, 0x7d4f63, 0xb9793f, 0xe6c3a0, 0x7a3040, 0xffe9a8, 0xd9632f, 0x4d3328],
];
const LOOK_NAMES: [&str; 3] = [mark("a summer day"), mark("a winter night"), mark("an autumn evening")];

impl Land {
    fn mix(&self, o: &Land, k: f32) -> Land {
        let two = |a: (f32, f32), b: (f32, f32)| (lerp(a.0, b.0, k), lerp(a.1, b.1, k));
        Land { house: two(self.house, o.house), sun: two(self.sun, o.sun), tree: two(self.tree, o.tree), hill: lerp(self.hill, o.hill, k), wide: self.wide }
    }
    fn far(&self, u: f32) -> f32 {
        0.55 + 0.08 * (u * 6.4 + self.hill * 1.7 + 1.0).sin()
    }
    fn near(&self, u: f32) -> f32 {
        0.73 + 0.04 * (u * 5.0 + self.hill).sin()
    }
    /// What is seen at a place.
    fn part(&self, u: f32, v: f32) -> usize {
        let across = |x: f32| (u - x) * self.wide;
        let (dx, up) = (across(self.house.0).abs(), self.house.1 - v);
        if dx < 0.035 && (0.06..0.14).contains(&up) {
            return WINDOW;
        }
        if dx < 0.13 && (0.0..0.2).contains(&up) {
            return WALL;
        }
        if (0.2..0.36).contains(&up) && dx < 0.18 * (0.36 - up) / 0.16 {
            return ROOF;
        }
        let up = self.tree.1 - v;
        if across(self.tree.0).powi(2) + (up - 0.21).powi(2) < 0.0145 {
            return TREE;
        }
        if across(self.tree.0).abs() < 0.016 && (0.0..0.2).contains(&up) {
            return TRUNK;
        }
        if v > self.near(u) {
            return NEAR;
        }
        if v > self.far(u) {
            return FAR;
        }
        if across(self.sun.0).powi(2) + (v - self.sun.1).powi(2) < 0.0095 { SUN } else { SKY }
    }
    /// Its colour there: look `a` turning into look `b`.
    fn colour(&self, u: f32, v: f32, a: usize, b: usize, k: f32) -> Color {
        let p = self.part(u, v);
        let col = c(LOOKS[a][p]).mix(c(LOOKS[b][p]), k);
        if p == SKY { col.mix(white(1.0), 0.28 * v) } else { col }
    }
}
/// Only the lines of it.
fn sketch(s: &mut Stage, x: f32, y: f32, w: f32, h: f32, g: &Land, lw: f32, col: Color) {
    let at = |u: f32, v: f32| (x + u * w, y + v * h);
    for (near, part) in [(false, FAR), (true, NEAR)] {
        let mut run: Vec<(f32, f32)> = Vec::new();
        for i in 0..=90 {
            let u = i as f32 / 90.0;
            let v = if near { g.near(u) } else { g.far(u) };
            if g.part(u, v + 0.004) == part {
                run.push(at(u, v));
            } else if run.len() > 1 {
                s.poly(&std::mem::take(&mut run), lw, col);
            } else {
                run.clear();
            }
        }
        if run.len() > 1 {
            s.poly(&run, lw, col);
        }
    }
    let (hx, hy) = g.house;
    let (a, b) = (0.13 / g.wide, 0.18 / g.wide);
    s.poly(&[at(hx - a, hy - 0.2), at(hx - a, hy), at(hx + a, hy), at(hx + a, hy - 0.2)], lw, col);
    s.poly(&[at(hx - b, hy - 0.2), at(hx, hy - 0.36), at(hx + b, hy - 0.2), at(hx - b, hy - 0.2)], lw, col);
    let q = at(g.sun.0, g.sun.1);
    s.ring(q.0, q.1, 0.0975 * h, lw, col);
    let q = at(g.tree.0, g.tree.1 - 0.21);
    s.ring(q.0, q.1, 0.12 * h, lw, col);
    s.line(at(g.tree.0, g.tree.1 - 0.09), at(g.tree.0, g.tree.1), lw, col);
}

// ---- 8 making pictures and sound, more ----

const SQUARE: Land = Land { house: (0.33, 0.8), sun: (0.77, 0.2), tree: (0.73, 0.82), hill: 0.0, wide: 1.0 };
/// One of the four layers of a code: a coarse mix of the colours, with noise.
fn layer(s: &mut Stage, x: f32, y: f32, side: f32, cells: usize, i: usize, noise: f32) {
    let w = [[1.0, -0.5, 0.3], [-0.4, 1.0, 0.2], [0.1, -0.3, 1.0], [0.4, 0.4, 0.3]][i % 4];
    paint(s, x, y, side, side, cells, 1.0, |u, v, j| {
        let q = SQUARE.colour(u, v, 0, 0, 0.0);
        let g = (w[0] * q.r + w[1] * q.g + w[2] * q.b).clamp(0.0, 1.0);
        let n = noised(Color { r: g, g, b: g, a: 1.0 }, noise, j + 900 * i as u32).r;
        c(PANEL).mix(c([TEAL, ORANGE, BLUE, PINK][i % 4]), 0.08 + 0.92 * n)
    });
}

fn latent(s: &mut Stage) {
    if s.hands {
        let e = s.v[0].round().clamp(0.0, 3.0) as usize;
        let side = [256usize, 512, 768, 1024][s.pick(0, 2, &tr("Picture size"), &format!("{0} × {0}", [256, 512, 768, 1024][e]), 3)];
        let steps = s.slider(1, 2, &tr("Steps"), &n0(s.v[1]), 1.0, 50.0).round() as usize;
        let (big, small) = (side * side * 3, (side / 8) * (side / 8) * 4);
        // Both true to the same scale.
        let px = side as f32 / 1024.0 * 210.0;
        paint(s, 136.0 - px / 2.0, 232.0 - px, px, px, 36, 1.0, |u, v, _| SQUARE.colour(u, v, 0, 0, 0.0));
        let q = px / 8.0;
        for i in 0..4 {
            let o = i as f32 * 5.0;
            s.fill(312.0 - q / 2.0 + o, 232.0 - q - o, q, q, 1.0, c([TEAL, ORANGE, BLUE, PINK][i]));
        }
        s.mono(136.0, 256.0, 220.0, &format!("{side} × {side} × 3"), 15.0, c(TEAL));
        s.mono(318.0, 256.0, 140.0, &format!("{0} × {0} × 4", side / 8), 15.0, c(GOLD));
        for (i, (word, v, col)) in [(mark("in the picture"), big, TEAL), (mark("in the code"), small, GOLD)].iter().enumerate() {
            let y = 50.0 + 100.0 * i as f32;
            s.txt(515.0, y, 210.0, &tr(word), 14.5, c(MUTED));
            s.mono(515.0, y + 26.0, 210.0, &thousands((v * steps) as u64), 19.0, c(*col));
            meter(s, 410.0, y + 44.0, 210.0, 12.0, *v as f32 / big as f32, *col);
        }
        s.result = trf("{} numbers instead of {}", &[&thousands((small * steps) as u64), &thousands((big * steps) as u64)]);
        return;
    }
    match s.n {
        0 => {
            // A sweep over all pixels for every step.
            let k = (s.t / 1.5).min(5.98);
            let (step, u0) = (k.floor(), k.fract());
            paint(s, 40.0, 30.0, 240.0, 240.0, 40, 1.0, |u, v, i| {
                let done = step + if v < u0 { 1.0 } else { 0.0 };
                noised(SQUARE.colour(u, v, 0, 0, 0.0), 1.0 - done / 6.0, i)
            });
            let y = 30.0 + 240.0 * u0;
            s.line((34.0, y), (286.0, y), 2.4, c(GOLD));
            s.mono(462.0, 84.0, 300.0, "512 × 512 × 3", 19.0, c(MUTED));
            s.mono(462.0, 126.0, 300.0, &thousands(786_432), 34.0, c(TEAL));
            s.txt(462.0, 166.0, 300.0, &tr("numbers in every step"), 15.0, c(INK));
            s.txt(462.0, 216.0, 300.0, &trf("step {} of {}", &[&(step as usize + 1), &6]), 16.0, c(GOLD));
        }
        1 => {
            let k = (s.t / 0.9).min(6.0).floor();
            for i in 0..4 {
                let x = 41.0 + i as f32 * 145.0;
                layer(s, x, 40.0, 123.0, 16, i, 1.0 - k / 6.0);
            }
            s.mono(200.0, 204.0, 240.0, "64 × 64 × 4", 19.0, c(MUTED));
            s.mono(440.0, 204.0, 220.0, &thousands(16_384), 30.0, c(GOLD));
            s.txt(200.0, 246.0, 260.0, &trf("step {} of {}", &[&(k as usize).max(1), &6]), 16.0, c(GOLD));
            s.txt(440.0, 246.0, 260.0, &tr("numbers in every step"), 15.0, c(INK));
        }
        _ => {
            for i in 0..4 {
                let o = i as f32 * 11.0;
                layer(s, 40.0 + o, 118.0 - o, 56.0, 12, i, 0.0);
            }
            let k = s.on(0.6, 2.2);
            for i in 0..9 {
                let u = i as f32 / 8.0;
                let h = lerp(50.0, 200.0, u);
                let glow = (1.0 - (k * 1.4 - u).abs() * 3.0).clamp(0.0, 1.0);
                s.fill(172.0 + 20.0 * i as f32, 140.0 - h / 2.0, 12.0, h, 4.0, dim(GOLD, 0.18 + 0.7 * glow));
            }
            paint(s, 384.0, 26.0, 228.0, 228.0, 44, s.on(2.2, 1.4), |u, v, _| SQUARE.colour(u, v, 0, 0, 0.0));
            s.mono(84.0, 200.0, 150.0, &thousands(16_384), 16.0, c(GOLD));
            s.mono(498.0, 276.0, 220.0, &thousands(786_432), 16.0, dim(TEAL, s.on(2.6, 0.6)));
            s.txt(258.0, 272.0, 220.0, &trf("{} times smaller", &[&48]), 15.0, dim(INK, s.on(3.2, 0.6)));
        }
    }
}

/// The pull along the way from noise to picture: round the middle and inwards.
const PULL: (f32, f32) = (-0.8, -2.6);
fn pull(q: (f32, f32)) -> (f32, f32) {
    (PULL.0 * q.0 - PULL.1 * q.1, PULL.1 * q.0 + PULL.0 * q.1)
}
fn start_point() -> (f32, f32) {
    (3.3f32.cos(), 3.3f32.sin())
}
/// The true way at time `t`, by the closed formula.
fn true_way(t: f32) -> (f32, f32) {
    let (r, g) = ((PULL.0 * t).exp(), 3.3 + PULL.1 * t);
    (r * g.cos(), r * g.sin())
}
/// `n` steps: one look for each (Euler), or two (Heun, the middle of both directions).
fn sample(n: usize, twice: bool) -> Vec<(f32, f32)> {
    let h = 1.0 / n as f32;
    let mut q = start_point();
    let mut out = vec![q];
    for _ in 0..n {
        let a = pull(q);
        let there = (q.0 + h * a.0, q.1 + h * a.1);
        q = if twice {
            let b = pull(there);
            (q.0 + h * (a.0 + b.0) / 2.0, q.1 + h * (a.1 + b.1) / 2.0)
        } else {
            there
        };
        out.push(q);
    }
    out
}
fn far_off(p: &[(f32, f32)]) -> f32 {
    let (a, b, e) = (start_point(), true_way(1.0), p[p.len() - 1]);
    ((e.0 - b.0).powi(2) + (e.1 - b.1).powi(2)).sqrt() / ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

fn samplers(s: &mut Stage) {
    let (cx, cy, kx, ky) = if s.hands { (196.0, 158.0, 148.0, 118.0) } else { (330.0, 168.0, 232.0, 132.0) };
    let at = |q: (f32, f32)| (cx + q.0 * kx, cy - q.1 * ky);
    // The way the network points at each place.
    for i in 0..11 {
        for j in 0..6 {
            let q = (-1.1 + i as f32 * 0.22, -0.72 + j as f32 * 0.34);
            let d = pull(q);
            let m = (d.0 * d.0 + d.1 * d.1).sqrt().max(0.3);
            let (a, b) = (at((q.0 - d.0 / m * 0.05, q.1 - d.1 / m * 0.05)), at((q.0 + d.0 / m * 0.05, q.1 + d.1 / m * 0.05)));
            s.line(a, b, 1.2, white(0.12));
            s.dot(b.0, b.1, 1.7, white(0.22));
        }
    }
    let way: Vec<(f32, f32)> = (0..=60).map(|i| at(true_way(i as f32 / 60.0))).collect();
    let (from, goal) = (way[0], way[60]);
    let walk = |s: &mut Stage, p: &[(f32, f32)], k: f32, col: u32| {
        let p: Vec<(f32, f32)> = p.iter().map(|q| at(*q)).collect();
        s.grow(&p, k, 2.6, c(col));
        let n = ((p.len() - 1) as f32 * k + 0.01) as usize;
        for q in &p[..=n.min(p.len() - 1)] {
            s.dot(q.0, q.1, if p.len() > 14 { 2.8 } else { 4.6 }, c(col));
        }
    };
    if s.hands {
        let e = s.v[0].round().clamp(0.0, 18.0);
        let looks = 4 + 2 * s.pick(0, 1, &tr("Looks"), &n0(4.0 + 2.0 * e), 18);
        s.poly(&way, 2.0, white(0.4));
        let (one, two) = (sample(looks, false), sample(looks / 2, true));
        walk(s, &one, 1.0, PINK);
        walk(s, &two, 1.0, TEAL);
        s.ring(goal.0, goal.1, 11.0, 2.4, c(GOLD));
        s.dot(from.0, from.1, 6.0, c(INK));
        // How far off, for every number of looks.
        let (x, y, w, h) = (412.0, 34.0, 204.0, 150.0);
        s.axes(x, y, w, h);
        for (twice, col) in [(false, PINK), (true, TEAL)] {
            let p: Vec<(f32, f32)> = (0..=18).map(|i| 4 + 2 * i).map(|m| (x + (m - 4) as f32 / 36.0 * w, y + h - far_off(&sample(if twice { m / 2 } else { m }, twice)) / 0.55 * h)).map(|q| (q.0, q.1.max(y))).collect();
            s.poly(&p, 2.6, c(col));
            let q = p[(looks - 4) / 2];
            s.dot(q.0, q.1, 6.0, c(col));
        }
        s.txt(x + w / 2.0, 16.0, 204.0, &tr("how far off"), 13.5, c(MUTED));
        s.txt(x + w / 2.0, y + h + 16.0, 204.0, &tr("looks"), 13.5, c(MUTED));
        for (i, (word, v, col)) in [(mark("one look"), far_off(&one), PINK), (mark("two looks"), far_off(&two), TEAL)].iter().enumerate() {
            let y = 232.0 + 28.0 * i as f32;
            s.dot(418.0, y, 5.0, c(*col));
            s.left(430.0, y, 134.0, &tr(word), 13.5, c(INK));
            s.mono(594.0, y, 52.0, &pct(*v), 15.0, c(*col));
        }
        s.result = trf("Off by {} with one look a step, by {} with two", &[&pct(far_off(&one)), &pct(far_off(&two))]);
        return;
    }
    let thumb = |s: &mut Stage, q: (f32, f32), noise: f32| paint(s, q.0 - 27.0, q.1 - 27.0, 54.0, 54.0, 18, 1.0, |u, v, i| noised(SQUARE.colour(u, v, 0, 0, 0.0), noise, i));
    s.poly(&way, if s.n == 0 { 3.0 } else { 1.8 }, white(if s.n == 0 { 0.18 } else { 0.35 }));
    match s.n {
        0 => {
            thumb(s, (from.0 - 48.0, from.1 + 30.0), 1.0);
            let k = s.on(0.5, 4.4);
            s.grow(&way, k, 3.4, c(GOLD));
            for i in 0..7 {
                let t = i as f32 / 7.0;
                if k > t {
                    let (a, d) = (true_way(t), pull(true_way(t)));
                    s.arrow(at(a), at((a.0 + d.0 * 0.11, a.1 + d.1 * 0.11)), 1.0, 2.2, c(ORANGE));
                    let p = at(a);
                    s.dot(p.0, p.1, 5.0, c(GOLD));
                }
            }
            let q = at(true_way(k));
            thumb(s, (q.0, q.1 + 56.0), 1.0 - k);
            s.dot(q.0, q.1, 8.0, c(INK));
        }
        1 => {
            walk(s, &sample(4, false), s.on(0.4, 1.8), PINK);
            walk(s, &sample(24, false), s.on(2.4, 2.2), GOLD);
            s.ring(goal.0, goal.1, 13.0, 2.4, c(TEAL));
            s.dot(from.0, from.1, 6.0, c(INK));
            for (i, (n, col)) in [(4usize, PINK), (24, GOLD)].iter().enumerate() {
                s.txt(230.0 + 180.0 * i as f32, 276.0, 170.0, &trf("{} steps", &[n]), 16.0, dim(*col, s.on(0.6 + 2.0 * i as f32, 0.5)));
            }
        }
        _ => {
            // One step in slow motion, then the whole way.
            let (q, h) = (start_point(), 0.25);
            let a = pull(q);
            let there = (q.0 + h * a.0, q.1 + h * a.1);
            let b = pull(there);
            let k = s.on(3.4, 1.8);
            let fade = 1.0 - 0.6 * k;
            s.arrow(at(q), at(there), s.on(0.3, 0.7), 2.6, dim(PINK, fade));
            s.arrow(at(there), at((there.0 + h * b.0, there.1 + h * b.1)), s.on(1.2, 0.7), 2.6, dim(BLUE, fade));
            s.arrow(at(q), at((q.0 + h * (a.0 + b.0) / 2.0, q.1 + h * (a.1 + b.1) / 2.0)), s.on(2.2, 0.8), 3.6, c(TEAL));
            if k > 0.0 {
                walk(s, &sample(4, true), 0.25 + 0.75 * k, TEAL);
            }
            s.ring(goal.0, goal.1, 13.0, 2.4, c(GOLD));
            s.dot(from.0, from.1, 6.0, c(INK));
            for (i, (w, col, t)) in [(mark("first look"), PINK, 0.4), (mark("second look"), BLUE, 1.3), (mark("the middle way"), TEAL, 2.3)].iter().enumerate() {
                s.txt(125.0 + 195.0 * i as f32, 276.0, 180.0, &tr(w), 15.5, dim(*col, s.on(*t, 0.5)));
            }
        }
    }
}

/// `n` steps along a road that turns evenly by `bend` in all, from (0, 0) to (1, 0).
fn road(bend: f32, n: usize) -> Vec<(f32, f32)> {
    let len = if bend < 1e-3 { 1.0 } else { bend / (2.0 * (bend / 2.0).sin()) };
    let mut q = (0.0f32, 0.0f32);
    let mut out = vec![q];
    for i in 0..n {
        let g = bend * (0.5 - i as f32 / n as f32);
        q = (q.0 + len * g.cos() / n as f32, q.1 + len * g.sin() / n as f32);
        out.push(q);
    }
    out
}
fn road_miss(bend: f32, n: usize) -> f32 {
    let p = road(bend, n);
    ((p[n].0 - 1.0).powi(2) + p[n].1.powi(2)).sqrt()
}
fn roads(s: &mut Stage, o: (f32, f32), d: f32, bend: f32, n: usize, k: f32, col: u32) {
    let at = |q: &(f32, f32)| (o.0 + q.0 * d, o.1 - q.1 * d);
    let fine: Vec<(f32, f32)> = road(bend, 240).iter().map(at).collect();
    s.poly(&fine, 9.0, white(0.08));
    s.poly(&fine, 1.4, white(0.4));
    let p: Vec<(f32, f32)> = road(bend, n).iter().map(at).collect();
    s.grow(&p, k, 3.0, c(col));
    for q in &p[..=(((n as f32) * k + 0.01) as usize).min(n)] {
        s.dot(q.0, q.1, 4.6, c(col));
    }
    s.ring(o.0 + d, o.1, 12.0, 2.4, c(GOLD));
    s.dot(o.0, o.1, 6.5, c(INK));
    if k > 0.99 && road_miss(bend, n) * d > 14.0 {
        s.dashed(p[n], (o.0 + d, o.1), dim(PINK, 0.9));
    }
}

fn straight_path(s: &mut Stage) {
    if s.hands {
        let bend = s.slider(0, 2, &tr("Bend"), &format!("{}°", n0(s.v[0].clamp(0.0, 1.571).to_degrees())), 0.0, 1.571);
        let n = s.slider(1, 2, &tr("Steps"), &n0(s.v[1]), 1.0, 20.0).round() as usize;
        roads(s, (130.0, 262.0), 330.0, bend, n, 1.0, ORANGE);
        let miss = road_miss(bend, n);
        s.txt(555.0, 58.0, 150.0, &tr("how far off"), 14.0, c(MUTED));
        s.mono(555.0, 92.0, 150.0, &pct(miss), 30.0, c(if miss < 0.1 { TEAL } else { PINK }));
        s.result = trf("{} steps, {} of the way off at the end", &[&n, &pct(miss)]);
        return;
    }
    match s.n {
        0 => {
            let k = soft(((s.turn(6.5) - 0.12) / 0.55).clamp(0.0, 1.0));
            for i in 0..190u32 {
                let a = (130.0 + 42.0 * gauss(i, 31).clamp(-2.3, 2.3), 138.0 + 42.0 * gauss(i, 32).clamp(-2.3, 2.3));
                // A heart, evenly filled: the first throw that falls inside it.
                let b = (0..60).map(|j| (hash01(i, 800 + j) * 2.4 - 1.2, hash01(i, 900 + j) * 2.4 - 1.1)).find(|q| (q.0 * q.0 + q.1 * q.1 - 1.0).powi(3) < q.0 * q.0 * q.1.powi(3)).unwrap_or((0.0, 0.0));
                let b = (500.0 + 86.0 * b.0, 144.0 - 86.0 * b.1);
                s.line(a, b, 0.8, white(0.07));
                let p = (lerp(a.0, b.0, k), lerp(a.1, b.1, k));
                s.dot(p.0, p.1, 4.2, c(MUTED).mix(c(ORANGE), k));
            }
            s.txt(130.0, 272.0, 200.0, &tr("noise"), 15.5, c(MUTED));
            s.txt(500.0, 272.0, 200.0, &tr("picture"), 15.5, c(ORANGE));
        }
        1 => {
            roads(s, (150.0, 156.0), 400.0, 1.571, 3, s.on(0.4, 1.8), PINK);
            roads(s, (150.0, 246.0), 400.0, 0.0, 1, s.on(2.8, 1.2), TEAL);
            s.txt(74.0, 156.0, 110.0, &trf("{} steps", &[&3]), 15.0, c(PINK));
            s.txt(74.0, 246.0, 110.0, &tr("one step"), 15.0, c(TEAL));
        }
        _ => {
            for i in 0..5 {
                let a = s.on(0.2 + 0.9 * i as f32, 0.6);
                let x = 20.0 + 124.0 * i as f32;
                let t = i as f32 / 4.0;
                // Along the straight line: t of the picture and 1 − t of the noise.
                paint(s, x, 72.0, 104.0, 104.0, 26, a, |u, v, j| {
                    let q = SQUARE.colour(u, v, 0, 0, 0.0);
                    let f = |v: f32, k: u32| lerp(0.5 + 0.27 * gauss(j, 700 + k), v, t).clamp(0.0, 1.0);
                    Color { r: f(q.r, 0), g: f(q.g, 1), b: f(q.b, 2), a: 1.0 }
                });
                s.mono(x + 52.0, 48.0, 90.0, &pct(t), 14.5, dim(MUTED, a));
                if i > 0 {
                    s.curve((x - 72.0, 190.0), (x + 52.0, 190.0), -0.22, a, 2.4, dim(TEAL, a));
                }
            }
            s.txt(320.0, 258.0, 300.0, &trf("{} steps", &[&4]), 17.0, c(TEAL));
        }
    }
}

/// The picture after painting it anew from `strength`: colours change first, shapes later.
fn edited(u: f32, v: f32, strength: f32) -> Color {
    let away = Land { house: (0.7, 0.86), sun: (0.24, 0.3), tree: (0.32, 0.84), hill: 2.4, wide: 1.5 };
    HOME.mix(&away, smooth((strength - 0.45) / 0.5)).colour(u, v, 0, 2, smooth(strength / 0.6))
}
fn sky_mask(u: f32, v: f32) -> bool {
    matches!(HOME.part(u, v), SKY | SUN)
}

fn edit_picture(s: &mut Stage) {
    let mine = |u: f32, v: f32, _: u32| HOME.colour(u, v, 0, 0, 0.0);
    if s.hands {
        let k = s.slider(0, 2, &tr("Strength"), &pct(s.v[0]), 0.0, 1.0);
        let on = s.v[1].round().clamp(0.0, 1.0) as usize;
        let masked = s.pick(1, 2, &tr("Mask"), &tr([mark("off"), mark("on")][on]), 1) == 1;
        let (w, h) = (192.0, 128.0);
        paint(s, 14.0, 44.0, w, h, 45, 1.0, mine);
        paint(s, 224.0, 44.0, w, h, 45, 1.0, |u, v, i| if masked && !sky_mask(u, v) { mine(u, v, i) } else { noised(mine(u, v, i), k, i) });
        paint(s, 434.0, 44.0, w, h, 45, 1.0, |u, v, i| if masked && !sky_mask(u, v) { mine(u, v, i) } else { edited(u, v, k) });
        for (i, (word, col)) in [(mark("your picture"), TEAL), (mark("with noise"), MUTED), (mark("new picture"), ORANGE)].iter().enumerate() {
            s.txt(110.0 + 210.0 * i as f32, 24.0, 190.0, &tr(word), 14.5, c(*col));
        }
        // The road has 50 steps; the painting joins it on the way.
        let steps = (k * 50.0).round() as usize;
        for i in 0..50 {
            s.fill(22.0 + i as f32 * 12.0, 204.0, 8.0, 26.0, 2.5, if i >= 50 - steps { dim(ORANGE, 0.9) } else { white(0.1) });
        }
        s.txt(320.0, 256.0, 460.0, &trf("{} of {} steps", &[&steps, &50]), 15.0, c(ORANGE));
        let kept = (0..1350).filter(|i| !sky_mask((i % 45) as f32 / 45.0 + 0.011, (i / 45) as f32 / 30.0 + 0.0167)).count() as f32 / 1350.0;
        s.result = if masked { trf("{} of 50 steps, {} of your picture stays", &[&steps, &pct(kept)]) } else { trf("{} of 50 steps, every spot may change", &[&steps]) };
        return;
    }
    match s.n {
        0 => {
            let k = s.on(1.4, 1.4);
            let e = s.on(3.2, 1.6);
            paint(s, 14.0, 74.0, 192.0, 128.0, 45, 1.0, mine);
            paint(s, 224.0, 74.0, 192.0, 128.0, 45, s.on(1.0, 0.5), |u, v, i| noised(mine(u, v, i), 0.45 * k, i));
            paint(s, 434.0, 74.0, 192.0, 128.0, 45, s.on(2.9, 0.5), |u, v, i| noised(edited(u, v, 0.45), 0.45 * (1.0 - e), i));
            for (i, (word, col, t)) in [(mark("your picture"), TEAL, 0.0), (mark("with noise"), MUTED, 1.0), (mark("new picture"), ORANGE, 2.9)].iter().enumerate() {
                s.txt(110.0 + 210.0 * i as f32, 230.0, 190.0, &tr(word), 15.5, dim(*col, s.on(*t, 0.5)));
            }
        }
        1 => {
            for (i, k) in [0.2f32, 0.55, 0.95].iter().enumerate() {
                let x = 26.0 + 204.0 * i as f32;
                let a = s.on(0.3 + 1.3 * i as f32, 0.6);
                s.mono(x + 90.0, 20.0, 120.0, &pct(*k), 17.0, dim(GOLD, a));
                paint(s, x + 24.0, 38.0, 132.0, 88.0, 36, a, |u, v, j| noised(mine(u, v, j), *k, j));
                s.arrow((x + 90.0, 131.0), (x + 90.0, 151.0), a, 2.2, white(0.5));
                paint(s, x, 156.0, 180.0, 120.0, 45, s.on(0.9 + 1.3 * i as f32, 0.6), |u, v, _| edited(u, v, *k));
            }
        }
        _ => {
            let k = s.on(0.5, 1.2);
            let hot = 0.4 + 0.2 * s.beat(2.0);
            paint(s, 26.0, 46.0, 280.0, 187.0, 54, 1.0, |u, v, i| if sky_mask(u, v) { mine(u, v, i).mix(c(GOLD), hot * k) } else { mine(u, v, i) });
            s.arrow((311.0, 139.0), (329.0, 139.0), s.on(1.8, 0.4), 2.6, white(0.6));
            let e = s.on(2.2, 1.8);
            paint(s, 334.0, 46.0, 280.0, 187.0, 54, 1.0, |u, v, i| if sky_mask(u, v) { HOME.colour(u, v, 0, 2, e) } else { mine(u, v, i) });
            s.txt(166.0, 260.0, 260.0, &tr("mask"), 16.0, dim(GOLD, k));
            s.txt(474.0, 260.0, 260.0, &tr("only the sky is new"), 16.0, dim(ORANGE, e));
        }
    }
}

const DRAWN: Land = Land { house: (0.24, 0.84), sun: (0.55, 0.2), tree: (0.78, 0.86), hill: 0.8, wide: 1.5 };
const ANY: [Land; 3] = [
    Land { house: (0.72, 0.8), sun: (0.2, 0.22), tree: (0.36, 0.82), hill: 3.2, wide: 1.5 },
    Land { house: (0.5, 0.88), sun: (0.82, 0.3), tree: (0.14, 0.84), hill: 5.0, wide: 1.5 },
    Land { house: (0.2, 0.78), sun: (0.42, 0.16), tree: (0.52, 0.88), hill: 1.9, wide: 1.5 },
];
/// The share of the picture where the same thing stands as in the sketch.
fn follows(g: &Land) -> f32 {
    let same = (0..2400).filter(|i| {
        let (u, v) = (((i % 60) as f32 + 0.5) / 60.0, ((i / 60) as f32 + 0.5) / 40.0);
        g.part(u, v) == DRAWN.part(u, v)
    });
    same.count() as f32 / 2400.0
}

fn control(s: &mut Stage) {
    if s.hands {
        let k = s.slider(0, 2, &tr("Sketch"), &pct(s.v[0]), 0.0, 1.0);
        let e = s.v[1].round().clamp(0.0, 2.0) as usize;
        let look = s.pick(1, 2, &tr("Words"), &tr(LOOK_NAMES[e]), 2);
        let g = ANY[0].mix(&DRAWN, k);
        s.fill(22.0, 50.0, 230.0, 153.0, 4.0, white(0.04));
        sketch(s, 22.0, 50.0, 230.0, 153.0, &DRAWN, 2.4, c(INK));
        s.frame(22.0, 50.0, 230.0, 153.0, 4.0, white(0.25));
        s.arrow((262.0, 126.0), (296.0, 126.0), 1.0, 1.0 + 4.0 * k, dim(TEAL, 0.25 + 0.75 * k));
        paint(s, 306.0, 24.0, 312.0, 208.0, 60, 1.0, |u, v, _| g.colour(u, v, look, look, 0.0));
        sketch(s, 306.0, 24.0, 312.0, 208.0, &DRAWN, 1.4, white(0.55));
        s.txt(137.0, 228.0, 230.0, &tr("sketch"), 15.0, c(TEAL));
        s.txt(462.0, 256.0, 300.0, &tr(LOOK_NAMES[look]), 15.0, c(ORANGE));
        s.result = trf("{} of the picture agrees with the sketch", &[&pct(follows(&g))]);
        return;
    }
    match s.n {
        0 => {
            s.chip(320.0, 40.0, 320.0, &tr("a house, a tree and the sun"), TEAL, 1.0);
            for (i, g) in ANY.iter().enumerate() {
                let x = 18.0 + 206.0 * i as f32;
                let a = s.on(0.5 + 1.1 * i as f32, 0.8);
                s.arrow((320.0 + (i as f32 - 1.0) * 60.0, 60.0), (x + 96.0, 96.0), a, 2.0, white(0.45));
                paint(s, x, 104.0, 192.0, 128.0, 48, a, |u, v, _| g.colour(u, v, 0, 0, 0.0));
            }
        }
        1 => {
            let a = s.on(0.2, 0.7);
            s.fill(24.0, 18.0, 180.0, 120.0, 4.0, white(0.04));
            sketch(s, 24.0, 18.0, 180.0, 120.0, &DRAWN, 2.2, dim(INK, a));
            s.frame(24.0, 18.0, 180.0, 120.0, 4.0, white(0.25));
            // Near is bright, far is dark.
            let b = s.on(1.2, 0.7);
            paint(s, 24.0, 160.0, 180.0, 120.0, 45, b, |u, v, _| {
                let d = [0.04, 0.04, 0.24, 0.35 + 0.5 * v, 0.86, 0.86, 0.86, 0.94, 0.94][DRAWN.part(u, v)];
                c(PANEL).mix(c(INK), d)
            });
            s.net(262.0, 104.0, 90.0, 92.0, &[3, 4, 3], if s.t > 2.0 { s.turn(2.2) * 1.2 } else { -1.0 });
            s.arrow((212.0, 78.0), (250.0, 122.0), a, 2.2, white(0.5));
            s.arrow((212.0, 220.0), (250.0, 178.0), b, 2.2, white(0.5));
            s.arrow((362.0, 150.0), (390.0, 150.0), s.on(2.4, 0.5), 2.6, c(TEAL));
            let k = s.on(2.6, 2.8);
            paint(s, 398.0, 72.0, 222.0, 148.0, 48, s.on(2.2, 0.4), |u, v, i| noised(DRAWN.colour(u, v, 0, 0, 0.0), 1.0 - k, i));
            s.txt(307.0, 224.0, 170.0, &tr("helper network"), 14.0, c(BLUE));
        }
        _ => {
            s.fill(20.0, 82.0, 168.0, 112.0, 4.0, white(0.04));
            sketch(s, 20.0, 82.0, 168.0, 112.0, &DRAWN, 2.2, c(INK));
            s.frame(20.0, 82.0, 168.0, 112.0, 4.0, white(0.25));
            s.txt(104.0, 218.0, 168.0, &tr("sketch"), 15.0, c(TEAL));
            for i in 0..2 {
                let y = 12.0 + 142.0 * i as f32;
                let a = s.on(0.6 + 1.6 * i as f32, 0.9);
                s.arrow((198.0, 138.0), (232.0, y + 66.0), a, 2.4, c(TEAL));
                paint(s, 242.0, y, 201.0, 134.0, 51, a, |u, v, _| DRAWN.colour(u, v, i, i, 0.0));
                s.txt(542.0, y + 67.0, 180.0, &tr(LOOK_NAMES[i]), 16.0, dim(ORANGE, a));
            }
        }
    }
}

/// One frame of a small film: a car on a road. `wild` frames were painted without the others.
fn film(s: &mut Stage, x: f32, y: f32, w: f32, u: f32, wild: Option<u32>, a: f32) {
    let h = w / 1.5;
    let r = |j: u32| wild.map_or(0.0, |i| hash01(i, j) - 0.5);
    s.fill(x, y, w, h, 3.0, c(PANEL).mix(c(0x5fa8e8), 0.8 * a));
    let hill: Vec<(f32, f32)> = (0..=30).map(|i| i as f32 / 30.0).map(|q| (x + q * w, y + h * (0.45 + 0.1 * r(1) + 0.09 * (q * 7.0 + 9.0 * r(2)).sin()))).collect();
    s.under(&hill, y + h * 0.75, c(PANEL).mix(c(0x5f9a86), a));
    s.fill(x, y + h * 0.7, w, h * 0.3, 0.0, c(PANEL).mix(c(0x4a4d57), a));
    for i in 0..4 {
        s.fill(x + w * (0.06 + 0.25 * i as f32), y + h * 0.87, w * 0.12, h * 0.018, 0.0, white(0.6 * a));
    }
    let col = wild.map_or(0xe2473f, |i| HUES[(hash01(i, 7) * 6.0) as usize % 6]);
    let (cx, k) = (x + w * (u + 0.22 * r(3)).clamp(0.17, 0.83), w / 180.0 * (1.0 + 0.6 * r(4)));
    let cy = y + h * 0.76;
    s.fill(cx - 13.0 * k, cy - 17.0 * k, 28.0 * k, 16.0 * k, 6.0 * k, c(PANEL).mix(c(col).mix(white(1.0), 0.35), a));
    s.fill(cx - 27.0 * k, cy - 5.0 * k, 54.0 * k, 15.0 * k, 5.0 * k, c(PANEL).mix(c(col), a));
    for d in [-14.0, 14.0] {
        s.dot(cx + d * k, cy + 10.0 * k, 6.5 * k, c(PANEL));
        s.dot(cx + d * k, cy + 10.0 * k, 3.0 * k, dim(INK, a));
    }
    s.frame(x, y, w, h, 3.0, white(0.25 * a));
}

fn moving_pictures(s: &mut Stage) {
    match s.n {
        0 if !s.hands => {
            let f = (s.t / 0.32) as u32;
            let place = |i: u32| 0.2 + 0.6 * ((i % 16) as f32 / 15.0);
            film(s, 30.0, 20.0, 390.0, place(f), Some(f), 1.0);
            for j in 0..3u32 {
                film(s, 466.0, 20.0 + 89.0 * j as f32, 123.0, place(f + j + 1), Some(f + j + 1), 0.85);
            }
        }
        1 if !s.hands => {
            for i in 0..4 {
                let x = 14.0 + 156.0 * i as f32;
                film(s, x, 74.0, 144.0, 0.24 + 0.17 * i as f32, None, s.on(0.2 * i as f32, 0.5));
            }
            // One spot, in all the frames.
            let from = ((s.t / 1.6) as usize) % 4;
            let u = phase_of(s.t / 1.6);
            for i in 0..4 {
                let spot = |j: usize| 14.0 + 156.0 * j as f32 + 72.0;
                s.frame(spot(i) - 11.0, 131.0, 22.0, 22.0, 4.0, c(if i == from { GOLD } else { TEAL }));
                if i != from {
                    let up = i > from;
                    s.curve((spot(from), if up { 66.0 } else { 178.0 }), (spot(i), if up { 66.0 } else { 178.0 }), 0.28 / i.abs_diff(from) as f32, u, 2.4, dim(GOLD, 0.9));
                }
            }
            s.txt(320.0, 262.0, 480.0, &tr("the same spot, before and after"), 16.0, c(GOLD));
        }
        _ => {
            let (fps, secs) = if s.hands { (s.slider(0, 2, &tr("Frames in a second"), &n0(s.v[0]), 8.0, 60.0).round() as usize, s.slider(1, 2, &tr("Seconds"), &n0(s.v[1]), 1.0, 20.0).round() as usize) } else { (24, 5) };
            let cw = (580.0 / fps as f32).min(36.0);
            let ch = (cw * 0.667).min(196.0 / secs as f32);
            let x0 = 320.0 - cw * fps as f32 / 2.0;
            let y0 = 114.0 - ch * secs as f32 / 2.0;
            let shown = (s.on(0.3, 3.6) * (fps * secs) as f32) as usize;
            for i in 0..fps * secs {
                let (q, r) = (i % fps, i / fps);
                let lit = i < shown;
                s.fill(x0 + q as f32 * cw, y0 + r as f32 * ch, cw - 1.2, ch - 1.2, 1.2, if lit { c(TEAL).mix(c(ORANGE), i as f32 / (fps * secs) as f32) } else { white(0.07) });
            }
            let per = 512 * 512 * 3u64;
            let count = if s.hands { fps * secs } else { shown };
            s.txt(170.0, 236.0, 280.0, &trf("{} frames", &[&count]), 20.0, c(GOLD));
            s.txt(460.0, 236.0, 320.0, &trf("{} numbers", &[&thousands(count as u64 * per)]), 17.0, c(INK));
            s.mono(320.0, 272.0, 400.0, &format!("{secs} × {fps} × 512 × 512 × 3"), 14.0, c(MUTED));
            s.result = trf("{} frames, {} numbers", &[&count, &thousands(count as u64 * per)]);
        }
    }
}
fn phase_of(u: f32) -> f32 {
    modeldive_ui::motion::ease(modeldive_ui::motion::Ease::InOutCubic, (u.fract() * 1.8).min(1.0))
}

// ---- 27 numbers over time ----

const DAYS: usize = 56;
/// Cups of ice cream sold on 56 days: a slow climb, a weekly rhythm and chance.
fn sales() -> Vec<f32> {
    const WEEK: [f32; 7] = [-13.0, -11.0, -6.0, -3.0, 6.0, 17.0, 10.0];
    (0..DAYS).map(|t| (52.0 + 0.55 * t as f32 + WEEK[t % 7] + 3.0 * gauss(t as u32, 61)).round()).collect()
}
/// The moving mean over `p` days round each day (an even length gives its two ends half weight).
fn trend_of(y: &[f32], p: usize) -> Vec<Option<f32>> {
    let h = p / 2;
    (0..y.len())
        .map(|t| {
            if t < h || t + h >= y.len() {
                return None;
            }
            let w = |j: usize| if p.is_multiple_of(2) && (j == t - h || j == t + h) { 0.5 } else { 1.0 };
            Some((t - h..=t + h).map(|j| w(j) * y[j]).sum::<f32>() / p as f32)
        })
        .collect()
}
/// Trend, season and rest for a rhythm of `p` days, and the mean size of the rest.
type Parts = (Vec<Option<f32>>, Vec<f32>, Vec<Option<f32>>, f32);
fn take_apart(y: &[f32], p: usize) -> Parts {
    let trend = trend_of(y, p);
    let mut season: Vec<f32> = (0..p)
        .map(|k| {
            let v: Vec<f32> = (0..y.len()).filter(|t| t % p == k).filter_map(|t| trend[t].map(|m| y[t] - m)).collect();
            v.iter().sum::<f32>() / v.len().max(1) as f32
        })
        .collect();
    let mid = season.iter().sum::<f32>() / p as f32;
    season.iter_mut().for_each(|v| *v -= mid);
    let rest: Vec<Option<f32>> = (0..y.len()).map(|t| trend[t].map(|m| y[t] - m - season[t % p])).collect();
    let known: Vec<f32> = rest.iter().flatten().map(|v| v.abs()).collect();
    let size = known.iter().sum::<f32>() / known.len().max(1) as f32;
    (trend, (0..y.len()).map(|t| season[t % p]).collect(), rest, size)
}
fn day_x(t: usize, x: f32, w: f32) -> f32 {
    x + t as f32 / (DAYS - 1) as f32 * w
}
/// Values over the days, joined; days without a value are left out.
fn series(s: &mut Stage, b: (f32, f32, f32, f32), lo: f32, hi: f32, v: &[Option<f32>], k: f32, w: f32, col: Color) {
    let p: Vec<(f32, f32)> = v.iter().enumerate().filter_map(|(t, q)| q.map(|q| (day_x(t, b.0, b.2), b.1 + b.3 - ((q - lo) / (hi - lo)).clamp(-0.05, 1.05) * b.3))).collect();
    s.grow(&p, k, w, col);
}
fn all_known(v: &[f32]) -> Vec<Option<f32>> {
    v.iter().map(|q| Some(*q)).collect()
}

fn season(s: &mut Stage) {
    let y = sales();
    if s.n < 2 && !s.hands {
        let b = (50.0, 24.0, 560.0, 216.0);
        let at = |v: f32| b.1 + b.3 - (v - 30.0) / 85.0 * b.3;
        for w in 0..8 {
            // The weeks, light and dark in turn.
            let (x0, x1) = (day_x(w * 7, b.0, b.2), day_x((w * 7 + 7).min(DAYS - 1), b.0, b.2));
            s.fill(x0, b.1, x1 - x0, b.3, 0.0, white(if w % 2 == 0 { 0.045 } else { 0.015 }));
        }
        s.axes(b.0, b.1, b.2, b.3);
        for v in [40.0, 70.0, 100.0] {
            s.mono(28.0, at(v), 40.0, &n0(v), 12.5, c(MUTED));
        }
        let k = if s.n == 0 { s.on(0.2, 3.4) } else { 1.0 };
        series(s, b, 30.0, 115.0, &all_known(&y), k, 2.4, dim(TEAL, if s.n == 0 { 1.0 } else { 0.5 }));
        for (t, v) in y.iter().enumerate().take((k * DAYS as f32) as usize) {
            s.dot(day_x(t, b.0, b.2), at(*v), 3.2, dim(TEAL, if s.n == 0 { 1.0 } else { 0.55 }));
        }
        if s.n == 1 {
            let trend = trend_of(&y, 7);
            let u = (s.on(0.5, 4.6) * 49.0) as usize;
            let mid = 3 + u.min(49);
            let (x0, x1) = (day_x(mid - 3, b.0, b.2) - 4.0, day_x(mid + 3, b.0, b.2) + 4.0);
            s.fill(x0, b.1, x1 - x0, b.3, 5.0, dim(GOLD, 0.12));
            s.frame(x0, b.1, x1 - x0, b.3, 5.0, dim(GOLD, 0.7));
            let cut: Vec<Option<f32>> = trend.iter().enumerate().map(|(t, v)| if t <= mid { *v } else { None }).collect();
            series(s, b, 30.0, 115.0, &cut, 1.0, 4.0, c(ORANGE));
            if let Some(v) = trend[mid] {
                s.dot(day_x(mid, b.0, b.2), at(v), 7.0, c(ORANGE));
            }
        }
        s.txt(330.0, 266.0, 400.0, &if s.n == 0 { tr("cups sold, day by day") } else { tr("trend") }, 16.0, c(if s.n == 0 { TEAL } else { ORANGE }));
        return;
    }
    let p = if s.hands { s.slider(0, 1, &tr("Rhythm in days"), &n0(s.v[0]), 2.0, 10.0).round() as usize } else { 7 };
    let (trend, wave, rest, size) = take_apart(&y, p);
    for (i, word) in [mark("trend"), mark("season"), mark("rest")].iter().enumerate() {
        let col = [ORANGE, GOLD, PINK][i];
        let a = s.on([0.0, 1.0, 2.8][i], 0.6);
        let (yy, h) = ([12.0, 104.0, 190.0][i], [82.0, 76.0, 76.0][i]);
        let b = (128.0, yy, 490.0, h);
        s.fill(b.0 - 8.0, yy, b.2 + 16.0, h, 6.0, white(0.03));
        s.txt(62.0, yy + h / 2.0, 108.0, &tr(word), 16.0, dim(col, a));
        match i {
            0 => {
                series(s, b, 28.0, 112.0, &all_known(&y), 1.0, 1.6, dim(TEAL, 0.55));
                series(s, b, 28.0, 112.0, &trend, 1.0, 3.4, c(col));
            }
            // Season and rest on the same scale, so their sizes can be compared.
            1 => {
                s.line((b.0, yy + h / 2.0), (b.0 + b.2, yy + h / 2.0), 1.0, white(0.18));
                series(s, b, -23.0, 23.0, &all_known(&wave), s.on(1.0, 1.6), 2.8, c(col));
            }
            _ => {
                s.line((b.0, yy + h / 2.0), (b.0 + b.2, yy + h / 2.0), 1.0, white(0.18));
                let k = s.on(2.8, 1.2);
                for (t, v) in rest.iter().enumerate() {
                    if let Some(v) = v {
                        let d = (v / 46.0 * h).clamp(-h / 2.0, h / 2.0) * k;
                        s.fill(day_x(t, b.0, b.2) - 2.6, yy + h / 2.0 - d.max(0.0), 5.2, d.abs().max(1.0), 1.0, dim(col, 0.9));
                    }
                }
            }
        }
    }
    s.result = trf("Rhythm of {} days: the rest is {} cups a day", &[&p, &n1(size)]);
}

/// A line of the form a + b·(day − l1) + c·(day − l2), fitted to the days before `until`.
fn lag_fit(y: &[f32], l1: usize, l2: usize, until: usize) -> [f64; 3] {
    let mut m = vec![vec![0.0f64; 4]; 3];
    for t in l1.max(l2)..until {
        let r = [1.0, y[t - l1] as f64, y[t - l2] as f64];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += r[i] * r[j];
            }
            m[i][3] += r[i] * y[t] as f64;
        }
    }
    // A whisper of ridge: the two columns may be the same one.
    m[1][1] += 1e-3;
    m[2][2] += 1e-3;
    let w = solve(m);
    [w[0], w[1], w[2]]
}
fn lag_guess(y: &[f32], w: &[f64; 3], l1: usize, l2: usize, t: usize) -> f32 {
    (w[0] + w[1] * y[t - l1] as f64 + w[2] * y[t - l2] as f64) as f32
}
/// Mean miss of `f` over the days `from..to`.
fn mean_miss(y: &[f32], from: usize, to: usize, f: impl Fn(usize) -> f32) -> f32 {
    (from..to).map(|t| (f(t) - y[t]).abs()).sum::<f32>() / (to - from) as f32
}
fn heads(s: &mut Stage, x: f32, y: f32, w: f32, words: [String; 3]) {
    for (i, h) in words.iter().enumerate() {
        s.txt(x + w * (i as f32 + 0.5), y, w - 6.0, h, 13.5, c([BLUE, TEAL, ORANGE][i]));
    }
}

fn lags(s: &mut Stage) {
    let y = sales();
    if s.hands {
        let l1 = 1 + s.pick(0, 2, &tr("First look back"), &n0(s.v[0].clamp(0.0, 9.0) + 1.0), 9);
        let l2 = 1 + s.pick(1, 2, &tr("Second look back"), &n0(s.v[1].clamp(0.0, 9.0) + 1.0), 9);
        heads(s, 24.0, 22.0, 82.0, [format!("−{l1}"), format!("−{l2}"), tr("today")]);
        for r in 0..8 {
            let t = DAYS - 8 + r;
            for (i, v) in [y[t - l1], y[t - l2], y[t]].iter().enumerate() {
                s.cell(24.0 + 82.0 * i as f32, 38.0 + 28.0 * r as f32, 82.0, 28.0, &n0(*v), [BLUE, TEAL, ORANGE][i], 1.0);
            }
        }
        // Learned on six weeks, shown on the last two.
        let w = lag_fit(&y, l1, l2, 42);
        let miss = mean_miss(&y, 42, DAYS, |t| lag_guess(&y, &w, l1, l2, t));
        let (x, yy, ww, h) = (316.0, 40.0, 300.0, 180.0);
        s.axes(x, yy, ww, h);
        let at = |t: usize, v: f32| (x + 10.0 + (t - 42) as f32 / 13.0 * (ww - 20.0), yy + h - ((v - 55.0) / 58.0).clamp(0.0, 1.0) * h);
        let truth: Vec<(f32, f32)> = (42..DAYS).map(|t| at(t, y[t])).collect();
        let guess: Vec<(f32, f32)> = (42..DAYS).map(|t| at(t, lag_guess(&y, &w, l1, l2, t))).collect();
        for (a, b) in truth.iter().zip(&guess) {
            s.line(*a, *b, 1.4, dim(PINK, 0.7));
        }
        s.poly(&truth, 2.6, c(ORANGE));
        s.poly(&guess, 2.6, c(GOLD));
        s.txt(x + ww * 0.25, 246.0, 145.0, &tr("true"), 14.5, c(ORANGE));
        s.txt(x + ww * 0.75, 246.0, 145.0, &tr("guess"), 14.5, c(GOLD));
        s.result = trf("{} rows left, the guess is off by {} cups", &[&(DAYS - l1.max(l2)), &n1(miss)]);
        return;
    }
    // The long row: fourteen days.
    let cw = 43.0;
    let x0 = 19.0;
    let now = if s.n == 1 { 7 + ((s.t - 0.4).max(0.0) / 0.9) as usize } else { 0 }.min(12);
    if s.n < 2 {
        let yy = if s.n == 0 { 206.0 } else { 26.0 };
        for t in 0..14 {
            let a = if s.n == 0 { s.on(0.6 + 0.2 * t as f32, 0.4) } else { 1.0 };
            let (col, k) = if s.n == 1 && t == now { (ORANGE, 2.4) } else if s.n == 1 && t + 1 == now { (BLUE, 2.4) } else if s.n == 1 && t + 7 == now { (TEAL, 2.4) } else { (TEAL, if s.n == 0 { 1.0 } else { 0.35 }) };
            s.fill(x0 + cw * t as f32, yy, cw - 2.0, 32.0, 4.0, dim(col, 0.16 * k * a));
            s.mono(x0 + cw * (t as f32 + 0.5) - 1.0, yy + 16.0, cw - 5.0, &n0(y[t]), 14.0, dim(INK, a));
        }
    }
    if s.n == 0 {
        let at = |t: usize| (x0 + cw * (t as f32 + 0.5), 180.0 - (y[t] - 34.0) / 50.0 * 140.0);
        let p: Vec<(f32, f32)> = (0..14).map(at).collect();
        s.grow(&p, s.on(0.6, 3.0), 2.6, c(TEAL));
        for (t, q) in p.iter().enumerate() {
            s.dot(q.0, q.1, 5.0, dim(TEAL, s.on(0.6 + 0.2 * t as f32, 0.4)));
        }
        return;
    }
    let (tx, tw) = (155.0, 110.0);
    let top = if s.n == 1 { 88.0 } else { 26.0 };
    let words = [tr("yesterday"), tr("last week"), tr("today")];
    heads(s, tx, top, tw, words);
    let rows = if s.n == 1 { 6 } else { 10 };
    let gone = s.on(2.2, 1.0);
    for r in 0..rows {
        let t = if s.n == 1 { 7 + r } else { 2 + r };
        if s.n == 1 && t > now {
            break;
        }
        let h = if s.n == 1 { 30.0 } else { 24.5 };
        let yy = top + 16.0 + h * r as f32;
        let past = [(t >= 1).then(|| y[t - 1]), (t >= 7).then(|| y[t - 7]), Some(y[t])];
        let whole = t >= 7;
        for (i, v) in past.iter().enumerate() {
            let a = if whole { 1.0 } else { 1.0 - 0.75 * gone };
            s.cell(tx + tw * i as f32, yy, tw, h, &v.map_or("?".into(), n0), if v.is_none() { PINK } else { [BLUE, TEAL, ORANGE][i] }, a);
        }
        if s.n == 2 {
            s.tick(tx + tw * 3.0 + 24.0, yy + h / 2.0 - 1.0, whole, gone);
        }
    }
}

/// Mean miss of the two-lag model and of "same as last week" in the seven days after `cut`.
fn duel(y: &[f32], cut: usize) -> (f32, f32) {
    let w = lag_fit(y, 1, 7, cut);
    let to = (cut + 7).min(DAYS);
    (mean_miss(y, cut, to, |t| lag_guess(y, &w, 1, 7, t)), mean_miss(y, cut, to, |t| y[t - 7]))
}
fn two_misses(s: &mut Stage, m: (f32, f32), y: f32, k: f32) {
    for (i, (word, v, col)) in [(mark("model"), m.0, GOLD), (mark("same as last week"), m.1, BLUE)].iter().enumerate() {
        let yy = y + 32.0 * i as f32;
        s.txt(120.0, yy, 200.0, &tr(word), 14.5, c(*col));
        meter(s, 236.0, yy - 9.0, 300.0, 18.0, v / 12.0 * k, *col);
        s.mono(580.0, yy, 70.0, &n1(*v), 16.0, dim(*col, k));
    }
}

fn backtest(s: &mut Stage) {
    let y = sales();
    if s.n == 2 || s.hands {
        let cut = if s.hands { s.slider(0, 1, &tr("Day of the cut"), &n0(s.v[0]), 21.0, 49.0).round() as usize } else { [21usize, 28, 35, 42, 49][((s.t / 1.7) as usize).min(4)] };
        let b = (30.0, 14.0, 586.0, 170.0);
        s.axes(b.0, b.1, b.2, b.3);
        let xc = day_x(cut, b.0, b.2) - 5.0;
        let xe = day_x((cut + 6).min(DAYS - 1), b.0, b.2) + 5.0;
        s.fill(xc, b.1, xe - xc, b.3, 4.0, dim(ORANGE, 0.12));
        s.line((xc, b.1), (xc, b.1 + b.3), 2.4, c(ORANGE));
        let show = |f: &dyn Fn(usize) -> Option<f32>| (0..DAYS).map(f).collect::<Vec<_>>();
        series(s, b, 30.0, 115.0, &show(&|t| (t < cut).then_some(y[t])), 1.0, 2.6, c(TEAL));
        series(s, b, 30.0, 115.0, &show(&|t| (t + 1 >= cut && t < cut + 7).then_some(y[t])), 1.0, 2.6, c(ORANGE));
        let w = lag_fit(&y, 1, 7, cut);
        series(s, b, 30.0, 115.0, &show(&|t| (t >= cut && t < cut + 7).then(|| y[t - 7])), 1.0, 2.2, c(BLUE));
        series(s, b, 30.0, 115.0, &show(&|t| (t >= cut && t < cut + 7).then(|| lag_guess(&y, &w, 1, 7, t))), 1.0, 2.6, c(GOLD));
        s.txt((30.0 + xc) / 2.0, 200.0, (xc - 40.0).min(260.0), &tr("learn"), 14.0, c(TEAL));
        s.txt(((xc + xe) / 2.0).min(570.0), 200.0, 90.0, &tr("test"), 14.0, c(ORANGE));
        let m = duel(&y, cut);
        two_misses(s, m, 232.0, 1.0);
        s.result = trf("Day {}: the model is off by {}, last week by {}", &[&cut, &n1(m.0), &n1(m.1)]);
        return;
    }
    if s.n == 0 {
        // Test days among the others: each has a neighbour from later on.
        let tests = [4usize, 9, 12, 18, 22];
        for t in 0..28 {
            let (x, yy) = (28.0 + (t % 14) as f32 * 42.0, 78.0 + (t / 14) as f32 * 104.0);
            let test = tests.contains(&t);
            let a = s.on(0.05 * t as f32, 0.4);
            s.fill(x, yy, 38.0, 42.0, 6.0, dim(if test { ORANGE } else { TEAL }, if test { 0.95 } else { 0.4 } * a));
            s.mono(x + 19.0, yy + 21.0, 34.0, &(t + 1).to_string(), 15.0, dim(if test { BG } else { INK }, a));
        }
        for (i, t) in tests.iter().enumerate() {
            let (x, yy) = (28.0 + (t % 14) as f32 * 42.0 + 19.0, 78.0 + (t / 14) as f32 * 104.0);
            s.curve((x + 44.0, yy - 5.0), (x, yy - 5.0), 0.6, s.on(2.0 + 0.4 * i as f32, 0.5), 2.4, c(PINK));
        }
        s.txt(200.0, 260.0, 230.0, &tr("learn"), 16.0, c(TEAL));
        s.txt(440.0, 260.0, 230.0, &tr("test"), 16.0, c(ORANGE));
        return;
    }
    for r in 0..5 {
        let a = s.on(0.3 + 0.9 * r as f32, 0.6);
        let cut = 21 + 7 * r;
        for t in 0..DAYS {
            let (x, yy) = (22.0 + t as f32 * 10.7, 26.0 + r as f32 * 44.0);
            let col = if t < cut { dim(TEAL, 0.75 * a) } else if t < cut + 7 { dim(ORANGE, a) } else { white(0.06) };
            s.fill(x, yy, 8.7, 30.0, 2.0, col);
        }
        let x = 22.0 + cut as f32 * 10.7 - 1.0;
        s.line((x, 20.0 + r as f32 * 44.0), (x, 62.0 + r as f32 * 44.0), 2.4, dim(INK, a));
    }
    s.txt(200.0, 268.0, 230.0, &tr("learn"), 16.0, c(TEAL));
    s.txt(440.0, 268.0, 230.0, &tr("test"), 16.0, c(ORANGE));
}

const HOURS: usize = 72;
/// Hour and size of the real faults.
const FAULTS: [(usize, f32); 5] = [(13, 11.5), (27, -15.0), (41, 24.0), (52, 9.5), (64, -19.0)];
const NOISE: f32 = 3.0;
fn usual(t: usize) -> f32 {
    50.0 + 13.0 * (t as f32 / 24.0 * TAU).sin()
}
/// What the sensor measured.
fn sensor() -> Vec<f32> {
    (0..HOURS).map(|t| usual(t) + NOISE * gauss(t as u32, 83).clamp(-2.7, 2.7) * if FAULTS.iter().any(|f| f.0 == t) { 0.2 } else { 1.0 } + FAULTS.iter().filter(|f| f.0 == t).map(|f| f.1).sum::<f32>()).collect()
}
/// How far a value is from the expected one, in usual spreads.
fn oddness(y: &[f32], t: usize) -> f32 {
    (y[t] - usual(t)).abs() / NOISE
}
/// Faults found and false alarms at a limit.
fn alarms(y: &[f32], limit: f32) -> (usize, usize) {
    let hit = (0..HOURS).filter(|t| oddness(y, *t) > limit);
    let found = hit.clone().filter(|t| FAULTS.iter().any(|f| f.0 == *t)).count();
    (found, hit.count() - found)
}

fn odd_one(s: &mut Stage) {
    let y = sensor();
    let limit = if s.hands { s.slider(0, 1, &tr("Limit"), &trf("{} spreads", &[&n1(s.v[0])]), 1.0, 7.0) } else { 4.0 - 2.7 * (s.t * 0.75).cos() };
    let (x, w) = (30.0, 586.0);
    let px = |t: usize| x + (t as f32 + 0.5) / HOURS as f32 * w;
    let (y0, h) = if s.n == 0 && !s.hands { (30.0, 220.0) } else { (12.0, 136.0) };
    let py = |v: f32| y0 + h - (v - 20.0) / 62.0 * h;
    let is_fault = |t: usize| FAULTS.iter().any(|f| f.0 == t);
    s.axes(x, y0, w, h);
    let deep = s.n == 2 || s.hands;
    if s.n > 0 || s.hands {
        // What is expected, and how far off is still allowed.
        let k = if deep { limit } else { 2.0 };
        for t in 0..HOURS {
            let (a, b) = (py(usual(t) + k * NOISE).max(y0), py(usual(t) - k * NOISE).min(y0 + h));
            s.fill(px(t) - w / 144.0, a, w / 72.0 + 0.4, b - a, 0.0, dim(BLUE, 0.17));
        }
        let mid: Vec<(f32, f32)> = (0..HOURS).map(|t| (px(t), py(usual(t)))).collect();
        s.grow(&mid, s.on(0.2, 1.4), 2.0, dim(BLUE, 0.9));
    }
    let seen = if s.n == 0 { (s.on(0.2, 3.8) * HOURS as f32) as usize } else { HOURS };
    let line: Vec<(f32, f32)> = (0..seen).map(|t| (px(t), py(y[t]))).collect();
    s.poly(&line, 1.3, dim(TEAL, 0.45));
    for (t, q) in line.iter().enumerate() {
        s.dot(q.0, q.1, 3.2, c(TEAL));
        if deep && oddness(&y, t) > limit {
            s.ring(q.0, q.1, 8.0, 2.2, c(if is_fault(t) { GOLD } else { PINK }));
        }
    }
    if s.n == 0 && !s.hands {
        s.txt(323.0, 272.0, 400.0, &tr("every hour, for three days"), 15.0, c(MUTED));
        return;
    }
    // The distance alone.
    let (yy, hh) = (164.0, 88.0);
    s.line((x, yy + hh), (x + w, yy + hh), 1.2, white(0.25));
    let k = s.on(1.6, 1.4);
    for t in 0..HOURS {
        let v = (oddness(&y, t) / 8.4).min(1.0) * hh * k;
        let col = if !deep { c(TEAL) } else if oddness(&y, t) > limit { c(if is_fault(t) { GOLD } else { PINK }) } else if is_fault(t) { dim(GOLD, 0.45) } else { dim(TEAL, 0.5) };
        s.fill(px(t) - 2.8, yy + hh - v, 5.6, v.max(1.0), 1.5, col);
    }
    if deep {
        let q = yy + hh - (limit / 8.4).min(1.0) * hh;
        s.dashed((x, q), (x + w, q), c(INK));
        let (found, wrong) = alarms(&y, limit);
        s.txt(180.0, 276.0, 280.0, &trf("{} of {} faults found", &[&found, &FAULTS.len()]), 15.0, c(GOLD));
        s.txt(470.0, 276.0, 280.0, &trf("{} false alarms", &[&wrong]), 15.0, c(PINK));
        s.result = trf("Limit {}: {} of {} faults found, {} false alarms", &[&n1(limit), &found, &FAULTS.len(), &wrong]);
    } else {
        s.txt(323.0, 274.0, 460.0, &tr("distance from what was expected"), 15.0, dim(TEAL, k));
    }
}

// ---- 29 learning by trying, in depth ----

/// How often a shot goes in: left, middle, right.
const GOALS: [f32; 3] = [0.35, 0.5, 0.8];
const SHOTS: usize = 200;
/// The chances after a shot at `a` that brought `r`: each moves by rate · r · (chosen − chance).
fn push(z: &mut [f32; 3], a: usize, r: f32, rate: f32) {
    let p = softmax(z, 1.0);
    for i in 0..3 {
        z[i] += rate * r * (if i == a { 1.0 } else { 0.0 } - p[i]);
    }
}
/// The chances before each shot, the shot and whether it went in.
fn training() -> &'static Vec<([f32; 3], usize, bool)> {
    static ALL: std::sync::OnceLock<Vec<([f32; 3], usize, bool)>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let mut z = [0.0f32; 3];
        (0..=SHOTS as u32)
            .map(|i| {
                let p = softmax(&z, 1.0);
                let a = draw(&p, hash01(i, 211));
                let hit = hash01(i, 212) < GOALS[a];
                push(&mut z, a, if hit { 1.0 } else { 0.0 }, 0.3);
                ([p[0], p[1], p[2]], a, hit)
            })
            .collect()
    })
}
/// The move that a number 0..1 picks.
fn draw(p: &[f32], u: f32) -> usize {
    let mut sum = 0.0;
    p.iter().position(|q| { sum += q; u < sum }).unwrap_or(p.len() - 1)
}
/// The goal with the chances standing in it, and a ball on its way.
fn goal(s: &mut Stage, p: &[f32], shot: Option<(usize, bool, f32)>) {
    let (x, y, w, h) = (40.0, 34.0, 360.0, 150.0);
    for i in 0..=24 {
        s.line((x + 15.0 * i as f32, y), (x + 15.0 * i as f32, y + h), 0.8, white(0.07));
    }
    for i in 0..=10 {
        s.line((x, y + 15.0 * i as f32), (x + w, y + 15.0 * i as f32), 0.8, white(0.07));
    }
    for (i, q) in p.iter().enumerate() {
        let cx = x + 120.0 * i as f32;
        s.fill(cx + 10.0, y + h - h * q, 100.0, h * q, 4.0, dim(HUES[i], 0.55));
        s.mono(cx + 60.0, 204.0, 100.0, &pct(*q), 17.0, c(HUES[i]));
    }
    s.poly(&[(x, y + h), (x, y), (x + w, y), (x + w, y + h)], 5.0, c(INK));
    s.line((14.0, y + h + 2.0), (426.0, y + h + 2.0), 1.4, white(0.3));
    let from = (220.0, 262.0);
    match shot {
        Some((a, hit, u)) => {
            let to = (x + 60.0 + 120.0 * a as f32, if hit { y + 48.0 } else { y - 18.0 });
            s.dashed(from, to, white(0.25));
            let q = (lerp(from.0, to.0, u), lerp(from.1, to.1, u));
            s.dot(q.0, q.1, lerp(12.0, 8.0, u), c(INK));
            if u >= 1.0 {
                s.ring(q.0, q.1, 14.0, 2.4, c(if hit { GOLD } else { PINK }));
            }
        }
        None => s.dot(from.0, from.1, 12.0, c(INK)),
    }
}

fn policy(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        let u = (s.t / 1.5).fract();
        goal(s, &[1.0 / 3.0; 3], None);
        let a = ((s.t / 1.5) as usize) % 3;
        s.arrow((220.0, 246.0), (100.0 + 120.0 * a as f32, 96.0), soft((u * 1.8).min(1.0)), 3.0, c(HUES[a]));
        s.person(530.0, 150.0, 58.0, TEAL, 1.0);
        s.txt(530.0, 232.0, 190.0, &tr("three moves, equal chances"), 15.0, c(MUTED));
        return;
    }
    if s.n == 1 && !s.hands {
        // A goal raises its own chance; a miss changes nothing.
        let late = s.t > 4.2;
        let t = if late { s.t - 4.2 } else { s.t - 0.3 };
        let u = soft((t / 1.0).clamp(0.0, 1.0));
        let mut z = [0.0f32; 3];
        push(&mut z, 2, 1.0, 0.6);
        let after = softmax(&z, 1.0);
        let k = if late { 1.0 } else { soft(((t - 1.3) / 1.0).clamp(0.0, 1.0)) };
        let p: Vec<f32> = after.iter().map(|q| lerp(1.0 / 3.0, *q, k)).collect();
        goal(s, &p, Some(if late { (0, false, u) } else { (2, true, u) }));
        let a = ((t - 0.9) / 0.4).clamp(0.0, 1.0);
        let col = if late { PINK } else { GOLD };
        s.tick(530.0, 92.0, !late, a);
        s.txt(530.0, 134.0, 190.0, &if late { tr("a miss") } else { tr("a goal") }, 20.0, dim(col, a));
        s.txt(530.0, 176.0, 190.0, &if late { tr("nothing changes") } else { tr("more of this") }, 15.5, dim(INK, a));
        return;
    }
    let all = training();
    let m = if s.hands { s.pick(0, 1, &tr("Shots"), &n0(s.v[0]), SHOTS) } else { (s.on(0.2, 5.0) * SHOTS as f32) as usize };
    let last = if m > 0 { Some((all[m - 1].1, all[m - 1].2, 1.0)) } else { None };
    goal(s, &all[m].0, last);
    let (x, y, w, h) = (452.0, 34.0, 164.0, 170.0);
    s.axes(x, y, w, h);
    for i in 0..3 {
        let line: Vec<(f32, f32)> = all[..=m].iter().enumerate().map(|(t, q)| (x + t as f32 / SHOTS as f32 * w, y + h - q.0[i] * h)).collect();
        s.poly(&line, 2.6, c(HUES[i]));
        let q = line[m];
        s.dot(q.0, q.1, 5.0, c(HUES[i]));
    }
    s.txt(x + w / 2.0, 14.0, 170.0, &tr("chance"), 13.5, c(MUTED));
    s.txt(x + w / 2.0, 226.0, 170.0, &trf("{} shots", &[&m]), 14.5, c(GOLD));
    let hits = all[..m].iter().filter(|q| q.2).count();
    s.result = trf("After {} shots and {} goals: the right corner has {}", &[&m, &hits, &pct(all[m].0[2])]);
}

const BROUGHT: [f32; 4] = [4.0, 6.0, 7.0, 9.0];
/// Three moves that always bring points (4, 5 or 6 on average): the chance of the best one over
/// `n` rounds, with or without a critic that keeps the mean of the points so far.
fn learner(run: u32, watch: bool, n: usize) -> Vec<f32> {
    let mut z = [0.0f32; 3];
    let mut mean = 0.0f32;
    let mut out = Vec::new();
    for t in 0..=n as u32 {
        let p = softmax(&z, 1.0);
        out.push(p[2]);
        let a = draw(&p, hash01(t + 1000 * run, 311));
        let r = 4.0 + a as f32 + gauss(t + 1000 * run, 312);
        if t == 0 {
            mean = r;
        }
        push(&mut z, a, if watch { r - mean } else { r }, 0.12);
        mean += (r - mean) * 0.1;
    }
    out
}

fn critic(s: &mut Stage) {
    if s.n == 0 && !s.hands {
        for (i, e) in [3.0f32, 9.0].iter().enumerate() {
            let x = 190.0 + 260.0 * i as f32;
            let at = |v: f32| 246.0 - v / 10.0 * 216.0;
            s.fill(x - 23.0, 30.0, 46.0, 216.0, 8.0, white(0.05));
            let k = s.on(0.3, 0.8);
            s.fill(x - 23.0, at(6.0 * k), 46.0, 6.0 * k * 21.6, 8.0, dim(TEAL, 0.45));
            s.mono(x, at(1.3), 40.0, "6", 26.0, dim(INK, k));
            let a = s.on(1.3 + 1.4 * i as f32, 0.6);
            s.dashed((x - 42.0, at(*e)), (x + 42.0, at(*e)), dim(GOLD, a));
            s.txt(x + if i == 0 { -104.0 } else { 104.0 }, at(*e), 112.0, &trf("expected {}", &[&n0(*e)]), 15.0, dim(GOLD, a));
            let good = 6.0 > *e;
            let col = if good { TEAL } else { PINK };
            let b = s.on(2.0 + 1.4 * i as f32, 0.7);
            let ax = x + if i == 0 { 52.0 } else { -52.0 };
            s.arrow((ax, at(*e)), (ax, at(6.0)), b, 3.6, c(col));
            s.mono(ax + if i == 0 { 30.0 } else { -30.0 }, at((6.0 + e) / 2.0), 46.0, if good { "+3" } else { "−3" }, 21.0, dim(col, b));
        }
        return;
    }
    if s.n == 2 && !s.hands {
        for g in 0..2 {
            let (x, y, w, h) = (36.0 + 304.0 * g as f32, 30.0, 264.0, 190.0);
            s.axes(x, y, w, h);
            let k = s.on(0.4 + 1.6 * g as f32, 2.4);
            for run in 0..7u32 {
                let p: Vec<(f32, f32)> = learner(run, g == 1, 120).iter().enumerate().map(|(t, q)| (x + t as f32 / 120.0 * w, y + h - q * h)).collect();
                s.grow(&p, k, 2.0, dim(if g == 0 { PINK } else { TEAL }, 0.75));
            }
            s.txt(x + w / 2.0, 246.0, 270.0, &if g == 0 { tr("without a critic") } else { tr("with a critic") }, 16.0, c(if g == 0 { PINK } else { TEAL }));
        }
        s.txt(320.0, 278.0, 420.0, &tr("chance of the best move, seven runs each"), 13.5, c(MUTED));
        return;
    }
    let e = if s.hands { s.slider(0, 1, &tr("Expected"), &n1(s.v[0]), 0.0, 10.0) } else { 6.5 * s.on(1.6, 1.8) };
    let (x, y, w, h) = (60.0, 22.0, 420.0, 220.0);
    let at = |v: f32| y + h - v / 10.0 * h;
    s.line((x, y + h), (x + w, y + h), 1.2, white(0.25));
    for (i, r) in BROUGHT.iter().enumerate() {
        let cx = x + 105.0 * (i as f32 + 0.5);
        let d = r - e;
        let col = if d >= 0.0 { TEAL } else { PINK };
        // The points as a thin shape, the push as the solid one.
        s.fill(cx - 30.0, at(*r), 60.0, y + h - at(*r), 5.0, white(0.06));
        let (top, low) = (at(r.max(e)), at(r.min(e)));
        s.fill(cx - 30.0, top, 60.0, (low - top).max(1.5), 5.0, dim(col, 0.75));
        s.mono(cx, y + h + 20.0, 60.0, &n0(*r), 17.0, c(INK));
        let near = if d >= 0.0 { top - 12.0 } else { low + 12.0 };
        if e > 0.05 {
            let sign = if d > 0.05 { "+" } else { "" };
            s.mono(cx, near.clamp(10.0, y + h - 8.0), 70.0, &format!("{sign}{}", n1(d)), 15.0, c(col));
        }
    }
    s.line((x - 14.0, at(e)), (x + w + 14.0, at(e)), 2.6, c(GOLD));
    let ty = at(e).clamp(30.0, 226.0);
    s.txt(562.0, ty - 9.0, 132.0, &tr("critic"), 15.0, c(GOLD));
    s.mono(562.0, ty + 12.0, 80.0, &n1(e), 17.0, c(GOLD));
    let up = BROUGHT.iter().filter(|r| **r > e).count();
    let size = BROUGHT.iter().map(|r| (r - e).abs()).sum::<f32>() / 4.0;
    s.result = trf("{} of 4 moves are raised. Mean size of a push: {}", &[&up, &n1(size)]);
}

const SKILLS: [f32; 4] = [0.4, 0.3, 0.2, 0.1];
/// The four chances after the last one was pushed by `z` with nothing to hold it.
fn shoved(z: f32) -> Vec<f32> {
    let mut v: Vec<f32> = SKILLS.iter().map(|p| p.ln()).collect();
    v[3] += z;
    softmax(&v, 1.0)
}

fn small_steps(s: &mut Stage) {
    if s.hands || s.n == 1 {
        let old = 0.4f32;
        let e = if s.hands { s.slider(0, 2, &tr("Limit"), &format!("± {}", pct(s.v[0])), 0.05, 0.5) } else { 0.2 };
        let new = if s.hands { s.slider(1, 2, &tr("New chance"), &pct(s.v[1]), 0.0, 1.0) } else { old + 0.24 * s.on(1.2, 3.0) };
        let (y, h) = (28.0, 210.0);
        let at = |v: f32| y + h - v * h;
        s.line((30.0, y + h), (290.0, y + h), 1.2, white(0.25));
        // Where a change still counts in full.
        s.fill(30.0, at(old * (1.0 + e)), 260.0, old * 2.0 * e * h, 3.0, dim(GOLD, 0.14));
        s.dashed((30.0, at(old * (1.0 + e))), (290.0, at(old * (1.0 + e))), c(GOLD));
        for (i, (word, v, col)) in [(mark("old"), old, BLUE), (mark("new"), new, TEAL)].iter().enumerate() {
            let x = 62.0 + 116.0 * i as f32;
            let free = v.min(old * (1.0 + e));
            s.fill(x, at(free), 80.0, (free * h).max(1.5), 5.0, dim(*col, 0.8));
            if *v > free + 1e-4 {
                s.fill(x, at(*v), 80.0, (v - free) * h, 5.0, dim(PINK, 0.55));
            }
            s.mono(x + 40.0, if i == 0 { at(*v) + 18.0 } else { (at(*v) - 14.0).max(12.0) }, 80.0, &pct(*v), 17.0, c(INK));
            s.txt(x + 40.0, y + h + 20.0, 110.0, &tr(word), 15.0, c(*col));
        }
        // What the push is worth: rises, then flat.
        let (x, w, y2, h2) = (356.0, 254.0, 44.0, 178.0);
        s.axes(x, y2, w, h2);
        let q = |r: f32| (x + r / 2.5 * w, y2 + h2 - r.min(1.0 + e) / 1.7 * h2);
        s.poly(&[q(0.0), q(1.0 + e), q(2.5)], 3.0, c(TEAL));
        s.dashed((q(1.0 + e).0, y2 + h2), q(1.0 + e), dim(GOLD, 0.8));
        let r = new / old;
        let flat = r > 1.0 + e;
        let p = q(r);
        s.dot(p.0, p.1, 8.0, c(if flat { PINK } else { ORANGE }));
        s.txt(x + w / 2.0, 22.0, 254.0, &tr("what the push is worth"), 14.0, c(MUTED));
        s.txt(x + w / 2.0, y2 + h2 + 18.0, 254.0, &tr("new chance ÷ old chance"), 14.0, c(MUTED));
        s.mono(x + w / 2.0, y2 + h2 + 46.0, 254.0, &format!("{} ÷ {} = {}", n2(new), n2(old), n2(r)), 15.0, c(if flat { PINK } else { INK }));
        s.result = trf("{} times the old chance, but it counts as {}", &[&n2(r), &n2(r.min(1.0 + e))]);
        if !flat {
            s.result = trf("{} times the old chance, and it counts in full", &[&n2(r)]);
        }
        return;
    }
    if s.n == 0 {
        let k = s.on(2.0, 1.4);
        for g in 0..2 {
            let v = if g == 0 { SKILLS.to_vec() } else { shoved(5.0 * k) };
            let x = 40.0 + 310.0 * g as f32;
            let a = if g == 0 { 1.0 } else { s.on(1.4, 0.5) };
            s.line((x, 220.0), (x + 250.0, 220.0), 1.2, white(0.25));
            for (i, p) in v.iter().enumerate() {
                let cx = x + 62.0 * (i as f32 + 0.5);
                let col = if i == 3 { GOLD } else { BLUE };
                s.fill(cx - 22.0, 220.0 - 168.0 * p, 44.0, (168.0 * p).max(1.5), 4.0, dim(col, 0.85 * a));
                s.mono(cx, 220.0 - 168.0 * p - 14.0, 58.0, &pct(*p), 14.5, dim(INK, a));
            }
            s.txt(x + 125.0, 252.0, 250.0, &if g == 0 { tr("before") } else { tr("after one lucky try") }, 16.0, dim(if g == 0 { BLUE } else { GOLD }, a));
        }
        s.arrow((298.0, 130.0), (338.0, 130.0), s.on(1.4, 0.5), 3.0, white(0.6));
        return;
    }
    // Round by round, a fifth more each time.
    let (x, y, w, h) = (50.0, 20.0, 560.0, 214.0);
    s.axes(x, y, w, h);
    let k = s.on(0.4, 4.8) * 9.0;
    let mut p = 0.1f32;
    for i in 0..9 {
        let a = (k - i as f32).clamp(0.0, 1.0);
        let next = p * 1.2;
        let cx = x + 14.0 + 61.0 * i as f32;
        let at = |v: f32| y + h - v / 0.56 * h;
        s.fill(cx, at(p), 48.0, y + h - at(p), 4.0, dim(BLUE, 0.7 * a));
        s.fill(cx, at(next), 48.0, at(p) - at(next), 3.0, dim(TEAL, 0.95 * a));
        s.mono(cx + 24.0, at(next) - 13.0, 58.0, &pct(next), 14.5, dim(INK, a));
        p = next;
    }
    s.txt(x + w / 2.0, 260.0, 400.0, &tr("round after round, a fifth more"), 16.0, c(TEAL));
}

/// The chance that `n` tries hold both right and wrong ones.
fn mixed(n: usize, p: f32) -> f32 {
    (1.0 - p.powi(n as i32) - (1.0 - p).powi(n as i32)).clamp(0.0, 1.0)
}
/// Share of right tries round by round: each round pushes by its mean slope, p · (1 − p).
fn sharper(rounds: usize) -> Vec<f32> {
    let mut z = -1.4f32;
    (0..=rounds)
        .map(|_| {
            let p = sigmoid(z);
            z += 0.9 * p * (1.0 - p);
            p
        })
        .collect()
}
/// A train of thought: a line that wanders from step to step.
fn thought(s: &mut Stage, x: f32, y: f32, w: f32, seed: u32, k: f32, col: u32) {
    let n = 5 + (hash01(seed, 5) * 4.0) as usize;
    let p: Vec<(f32, f32)> = (0..=n).map(|i| (x + w * i as f32 / n as f32, y + if i == 0 || i == n { 0.0 } else { (hash01(seed + i as u32, 9) - 0.5) * 34.0 })).collect();
    s.grow(&p, k, 2.0, dim(col, 0.7));
    for (i, q) in p.iter().enumerate() {
        if k * n as f32 >= i as f32 {
            s.dot(q.0, q.1, 3.8, c(col));
        }
    }
}

fn think_rewards(s: &mut Stage) {
    if s.hands {
        let e = s.v[0].clamp(0.0, 14.0);
        let m = 2 + s.pick(0, 2, &tr("Tries"), &n0(2.0 + e), 14);
        let p = s.slider(1, 2, &tr("Share right"), &pct(s.v[1]), 0.0, 1.0);
        let right = (m as f32 * p).round() as usize;
        let mean = right as f32 / m as f32;
        let step = 560.0 / m as f32;
        // Each try gets its reward minus the mean of all.
        s.line((40.0, 140.0), (600.0, 140.0), 1.4, white(0.3));
        for i in 0..m {
            // Right and wrong ones spread evenly.
            let ok = (i + 1) * right / m > i * right / m;
            let cx = 40.0 + step * (i as f32 + 0.5);
            let d = if ok { 1.0 - mean } else { -mean };
            let bw = (step * 0.62).min(46.0);
            let v = d * 78.0;
            s.fill(cx - bw / 2.0, 140.0 - v.max(0.0), bw, v.abs().max(1.5), 4.0, dim(if ok { TEAL } else { PINK }, 0.85));
            s.dot(cx, 30.0, 11.0, dim(if ok { TEAL } else { PINK }, 0.22));
            s.tick(cx, 30.0, ok, 1.0);
        }
        s.txt(180.0, 246.0, 300.0, &tr("chance of right and wrong tries together"), 14.0, c(MUTED));
        let q = mixed(m, p);
        meter(s, 346.0, 236.0, 190.0, 20.0, q, GOLD);
        s.mono(580.0, 246.0, 76.0, &pct(q), 18.0, c(GOLD));
        s.result = if right == 0 || right == m { trf("{} of {} right: nothing to learn", &[&right, &m]) } else { trf("{} of {} right: +{} for right, −{} for wrong", &[&right, &m, &n2(1.0 - mean), &n2(mean)]) };
        return;
    }
    let answers = [102, 96, 102, 112];
    if s.n < 2 {
        s.card(20.0, 104.0, 136.0, 76.0, TEAL, 1.0);
        s.mono(88.0, 142.0, 124.0, "17 × 6 = ?", 18.0, c(INK));
        let row = |i: usize| 44.0 + 66.0 * i as f32;
        for (i, v) in answers.iter().enumerate() {
            let k = if s.n == 0 { s.on(0.5 + 0.7 * i as f32, 1.8) } else { 1.0 };
            let ok = *v == 102;
            let judged = if s.n == 1 { s.on(1.0 + 0.8 * i as f32, 0.4) } else { 0.0 };
            let col = if judged < 0.5 { BLUE } else if ok { TEAL } else { PINK };
            s.line((158.0, 142.0), (186.0, row(i)), 1.4, white(0.25));
            let w = if s.n == 0 { 290.0 } else { 160.0 };
            thought(s, 190.0, row(i), w, 40 + 10 * i as u32, k, col);
            let x = 190.0 + w + 54.0;
            s.card(x - 34.0, row(i) - 19.0, 68.0, 38.0, col, k);
            s.mono(x, row(i), 60.0, &v.to_string(), 18.0, dim(INK, k));
            if s.n == 1 {
                s.arrow((x + 42.0, row(i)), (x + 78.0, row(i)), judged, 2.0, white(0.5));
                s.mono(x + 110.0, row(i), 44.0, if ok { "= " } else { "≠ " }.trim(), 20.0, dim(col, judged));
                s.tick(x + 160.0, row(i), ok, judged);
                s.mono(x + 198.0, row(i), 40.0, if ok { "+1" } else { "0" }, 19.0, dim(if ok { GOLD } else { MUTED }, judged));
            }
        }
        if s.n == 1 {
            // The program with the right result.
            s.frame(484.0, 16.0, 60.0, 254.0, 10.0, dim(GOLD, 0.5));
            s.mono(514.0, 284.0, 90.0, "102", 15.0, c(GOLD));
        }
        return;
    }
    let share = sharper(24);
    let k = s.on(0.5, 4.8);
    let now = (k * 24.0) as usize;
    let (x, y, w, h) = (380.0, 34.0, 230.0, 180.0);
    s.axes(x, y, w, h);
    let line: Vec<(f32, f32)> = share.iter().enumerate().map(|(i, p)| (x + i as f32 / 24.0 * w, y + h - p * h)).collect();
    s.grow(&line, k, 3.2, c(TEAL));
    s.txt(x + w / 2.0, 14.0, 230.0, &tr("share right"), 14.0, c(TEAL));
    s.txt(x + w / 2.0, 234.0, 230.0, &tr("rounds"), 14.0, c(MUTED));
    let right = (share[now] * 8.0).round() as usize;
    for i in 0..8 {
        // The tries turn right one after another.
        let ok = [2usize, 5, 0, 7, 4, 1, 6, 3][i] < right;
        let yy = 34.0 + 27.0 * i as f32;
        thought_line(s, 30.0, yy, 230.0, 90 + 10 * i as u32, if ok { TEAL } else { MUTED });
        s.tick(292.0, yy, ok, 1.0);
    }
    s.txt(165.0, 268.0, 290.0, &trf("{} of {} right", &[&right, &8]), 16.0, c(GOLD));
}
/// A flatter train of thought, for many under each other.
fn thought_line(s: &mut Stage, x: f32, y: f32, w: f32, seed: u32, col: u32) {
    let n = 6 + (hash01(seed, 5) * 4.0) as usize;
    let p: Vec<(f32, f32)> = (0..=n).map(|i| (x + w * i as f32 / n as f32, y + (hash01(seed + i as u32, 9) - 0.5) * 13.0)).collect();
    s.poly(&p, 1.8, dim(col, 0.6));
    for q in &p {
        s.dot(q.0, q.1, 3.0, c(col));
    }
}

const SPECKS: usize = 12;
/// Where the dirt lies, in the order of the robot's round.
fn speck(i: usize) -> (f32, f32) {
    let (r, q) = (i / 4, i % 4);
    let q = if r % 2 == 1 { 3 - q } else { q };
    (76.0 + 92.0 * q as f32 + 34.0 * (hash01(i as u32, 401) - 0.5), 66.0 + 72.0 * r as f32 + 26.0 * (hash01(i as u32, 402) - 0.5))
}
/// After `m` minutes: bits picked up in all, and spots clean now. One bit takes a minute; with
/// the trick the full bin is tipped out in the minute after.
fn cleaning(trick: bool, m: usize) -> (usize, usize) {
    if !trick {
        return (m.min(SPECKS), m.min(SPECKS));
    }
    let (rounds, now) = (m / (SPECKS + 1), m % (SPECKS + 1));
    (rounds * SPECKS + now, now)
}
/// What the robot does: the way that brings more points; the honest one when both bring the same.
fn chosen(goal: bool, m: usize) -> bool {
    let points = |trick: bool| { let (picked, clean) = cleaning(trick, m); if goal { clean } else { picked } };
    points(true) > points(false)
}
/// The room after `m` minutes (with a fraction).
fn room(s: &mut Stage, trick: bool, m: f32) {
    s.fill(22.0, 20.0, 384.0, 240.0, 12.0, white(0.05));
    for i in 1..6 {
        s.line((22.0 + 64.0 * i as f32, 22.0), (22.0 + 64.0 * i as f32, 258.0), 1.0, white(0.05));
    }
    s.frame(22.0, 20.0, 384.0, 240.0, 12.0, white(0.3));
    let clean = cleaning(trick, m as usize).1;
    for i in clean..SPECKS {
        let q = speck(i);
        for j in 0..4u32 {
            s.dot(q.0 + 15.0 * (hash01(i as u32 * 7 + j, 403) - 0.5), q.1 + 15.0 * (hash01(i as u32 * 7 + j, 404) - 0.5), 3.6, c(0xa87b52));
        }
    }
    let dock = (376.0, 234.0);
    let place = |i: usize| if i < SPECKS { speck(i) } else { dock };
    let from = if clean == 0 { dock } else { place(clean - 1) };
    let u = soft(((m.fract() - 0.1) * 1.3).clamp(0.0, 1.0));
    let to = place(clean);
    let q = (lerp(from.0, to.0, u), lerp(from.1, to.1, u));
    s.dot(q.0, q.1, 21.0, c(PANEL));
    s.dot(q.0, q.1, 19.0, dim(BLUE, 0.85));
    s.ring(q.0, q.1, 21.0, 2.0, c(INK));
    // How full its bin is.
    let full = clean as f32 / SPECKS as f32;
    s.fill(q.0 - 9.0, q.1 - 4.0, 18.0, 8.0, 3.0, dim(PANEL, 0.7));
    s.fill(q.0 - 9.0, q.1 - 4.0, (18.0 * full).max(1.0), 8.0, 3.0, c(0xd9a066));
}

fn wrong_reward(s: &mut Stage) {
    let (goal, m) = if s.hands {
        let e = s.v[0].round().clamp(0.0, 1.0) as usize;
        let g = s.pick(0, 2, &tr("Reward"), &tr([mark("dirt"), mark("clean floor")][e]), 1) == 1;
        (g, s.slider(1, 2, &tr("Minutes"), &n0(s.v[1]), 1.0, 60.0).round())
    } else {
        match s.n {
            0 => (false, (s.t * 1.3).min(11.0)),
            1 => (false, 11.0 + s.t * 3.0),
            _ => (true, (s.t * 2.8).min(26.0)),
        }
    };
    let trick = if s.hands { chosen(goal, m as usize) } else { s.n == 1 };
    room(s, trick, m);
    let (picked, clean) = cleaning(trick, m as usize);
    let points = if goal { clean } else { picked };
    s.txt(522.0, 48.0, 200.0, &tr("points"), 15.5, c(GOLD));
    s.mono(522.0, 88.0, 160.0, &points.to_string(), 42.0, c(GOLD));
    s.txt(522.0, 150.0, 200.0, &tr("clean floor"), 15.5, c(TEAL));
    meter(s, 432.0, 170.0, 180.0, 18.0, clean as f32 / SPECKS as f32, TEAL);
    s.mono(522.0, 210.0, 160.0, &format!("{clean} / {SPECKS}"), 17.0, c(TEAL));
    if s.hands || s.n == 1 {
        let word = if trick { tr("tips out its bin") } else { tr("cleans, then rests") };
        s.txt(522.0, 246.0, 200.0, &word, 14.5, c(if trick { PINK } else { MUTED }));
    }
    s.result = trf("After {} minutes: {} points, {} of {} spots clean", &[&n0(m), &points, &clean, &SPECKS]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the lessons say is what the sums give.
    #[test]
    fn the_new_sums_hold() {
        // Two looks a step end closer than one, with the same number of looks.
        for looks in [8usize, 12, 20, 40] {
            assert!(far_off(&sample(looks / 2, true)) < far_off(&sample(looks, false)), "{looks}");
        }
        assert!(far_off(&sample(4000, false)) < 0.01);
        assert!(road_miss(0.0, 1) < 1e-5 && road_miss(1.5, 1) > 0.5 && road_miss(1.5, 400) < 0.01);
        assert!((follows(&DRAWN) - 1.0).abs() < 1e-6 && follows(&ANY[0]) < 0.9);
        // The week is the rhythm with the smallest rest.
        let y = sales();
        let best = (2..=10).min_by(|a, b| take_apart(&y, *a).3.total_cmp(&take_apart(&y, *b).3));
        assert_eq!(best, Some(7), "{:?}", (2..=10).map(|p| take_apart(&y, p).3).collect::<Vec<_>>());
        // Looking back a week helps.
        let miss = |a: usize, b: usize| { let w = lag_fit(&y, a, b, 42); mean_miss(&y, 42, DAYS, |t| lag_guess(&y, &w, a, b, t)) };
        assert!(miss(1, 7) < miss(3, 4) && miss(1, 7) < miss(1, 2), "{} {} {}", miss(1, 7), miss(3, 4), miss(1, 2));
        let duels: Vec<_> = [21, 28, 35, 42, 49].iter().map(|c| duel(&y, *c)).collect();
        assert!(duels.iter().map(|d| d.0).sum::<f32>() < duels.iter().map(|d| d.1).sum::<f32>(), "{duels:?}");
        // A low limit cries often, a high one misses; between them there is a good one.
        let v = sensor();
        let (low, mid, high) = (alarms(&v, 1.2), alarms(&v, 2.9), alarms(&v, 6.5));
        assert!(low.0 == 5 && low.1 >= 8 && mid == (5, 0) && high.0 < 4 && high.1 == 0, "{low:?} {mid:?} {high:?}");
        // The player finds the best corner.
        let t = training();
        assert!(t[SHOTS].0[2] > 0.8, "{:?}", t[SHOTS].0);
        // With a critic all runs find the best move; without one they scatter.
        let ends = |w: bool| (0..7).map(|r| learner(r, w, 120)[120]).collect::<Vec<_>>();
        let least = |v: &[f32]| v.iter().copied().fold(1.0f32, f32::min);
        assert!(least(&ends(true)) > 0.6 && least(&ends(false)) < 0.3, "{:?} {:?}", ends(true), ends(false));
        assert!((mixed(2, 0.5) - 0.5).abs() < 1e-6 && mixed(8, 1.0) == 0.0);
        assert!(!chosen(false, 12) && chosen(false, 20) && !chosen(true, 20));
    }
}
