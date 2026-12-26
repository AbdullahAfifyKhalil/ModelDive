//! Practice: small exercises with fresh numbers every time, corrected at once with the sum
//! worked out, and brought back days later (each right answer waits longer, a wrong one comes
//! back today). `DRILLS` make the exercises; `Desk` is the page that asks them.

use super::lessons::Lesson;
use super::player::{answer_cards, stage_button};
use super::stage::{self, c, BG, GOLD, INK, MUTED, ORANGE, TEAL};
use super::{all, done, find};
use crate::lang::{mark, tr, tr_dyn, trf};
use crate::settings::Settings;
use modeldive_ui::canvas::Rect;
use modeldive_ui::{id, Font, Ui};

/// Whole and simple fractions drawn at random; the same seed gives the same exercise.
pub struct Dice(u64);
impl Dice {
    pub fn new(seed: u64) -> Dice {
        Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16
    }
    /// A whole number from `lo` to `hi`, both included.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    pub fn of<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.int(0, v.len() as i64 - 1) as usize]
    }
    pub fn f(&mut self, lo: i64, hi: i64) -> f64 {
        self.int(lo, hi) as f64
    }
}

pub enum Answer {
    /// A number, and how far off still counts (rounding).
    Number(f64, f64),
    /// Three choices and the right one.
    Choice([String; 3], usize),
}

pub struct Task {
    pub ask: String,
    pub answer: Answer,
    /// The sum, worked out: numbers and signs only.
    pub sum: String,
}

pub struct Drill {
    pub id: &'static str,
    /// The lesson that explains it.
    pub lesson: &'static str,
    /// How it is done, in one sentence: the hint.
    pub rule: &'static str,
    pub make: fn(&mut Dice) -> Task,
}

/// A number as a person writes it: no needless zeros.
pub fn n(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.replace('-', "−") }
}
/// The same, in brackets when it is below zero, for use inside a sum.
pub fn b(v: f64) -> String {
    if v < 0.0 { format!("({})", n(v)) } else { n(v) }
}
pub fn list(v: &[f64]) -> String {
    v.iter().map(|x| n(*x)).collect::<Vec<_>>().join(",  ")
}
pub fn plus(v: &[f64]) -> String {
    v.iter().map(|x| b(*x)).collect::<Vec<_>>().join(" + ")
}
pub fn num(ask: String, v: f64, tol: f64, sum: String) -> Task {
    Task { ask, answer: Answer::Number(v, tol), sum: format!("{sum} = {}", n(v)) }
}
pub fn exact(ask: String, v: f64, sum: String) -> Task {
    num(ask, v, 1e-6, sum)
}
/// Three choices in a random order; the first given is the right one.
pub fn choice(d: &mut Dice, ask: String, right: String, wrong: [String; 2], sum: String) -> Task {
    let at = d.int(0, 2) as usize;
    let [x, y] = wrong;
    let mut v = vec![x, y];
    v.insert(at, right);
    Task { ask, answer: Answer::Choice([v.remove(0), v.remove(0), v.remove(0)], at), sum }
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

macro_rules! drill {
    ($id:literal, $lesson:literal, $rule:literal, $make:expr) => {
        Drill { id: $id, lesson: $lesson, rule: mark($rule), make: $make }
    };
}

pub(super) use drill;

/// Every exercise: the ones here and those that stand next to their lessons.
fn drills() -> impl Iterator<Item = &'static Drill> {
    [DRILLS, super::pics_py::DRILLS, super::pics_talk::DRILLS, super::pics_paint::DRILLS, super::pics_work::DRILLS].into_iter().flatten()
}

/// The order is the order of the road.
const DRILLS: &[Drill] = &[
    // First steps
    drill!("file-size", "model-file", "Billions of parameters × bytes for each = gigabytes.", |d| {
        let (p, w) = (d.f(1, 30), d.of(&[1.0, 2.0, 4.0]));
        exact(trf("A model has {} billion parameters. Each one takes {} bytes. How many gigabytes is the file?", &[&n(p), &n(w)]), p * w, format!("{} × {}", n(p), n(w)))
    }),
    drill!("pixel-count", "pixels", "Width × height × 3, because each colour pixel holds red, green and blue.", |d| {
        let (w, h) = (10.0 * d.f(2, 12), 10.0 * d.f(2, 12));
        exact(trf("A colour picture is {} pixels wide and {} pixels high. How many numbers does it hold?", &[&n(w), &n(h)]), w * h * 3.0, format!("{} × {} × 3", n(w), n(h)))
    }),
    drill!("sound-samples", "sound", "Seconds × measurements in each second.", |d| {
        let (s, r) = (d.f(2, 12), d.of(&[8000.0, 16000.0, 44100.0]));
        exact(trf("Sound is measured {} times a second. How many numbers are in {} seconds?", &[&n(r), &n(s)]), s * r, format!("{} × {}", n(s), n(r)))
    }),
    drill!("split", "splits", "Rows × the share. 20% is 0.2.", |d| {
        let (r, p) = (100.0 * d.f(2, 50), d.of(&[10.0, 20.0, 25.0]));
        exact(trf("You have {} rows and keep {}% for the test. How many rows is that?", &[&n(r), &n(p)]), r * p / 100.0, format!("{} × {}", n(r), n(p / 100.0)))
    }),
    drill!("overfit", "overfitting", "Good on what it learned from, bad on new rows: it learned them by heart.", |d| {
        let (a, v) = (d.f(96, 99), d.f(55, 72));
        choice(d, trf("Accuracy is {}% on the training rows and {}% on new rows. What happened?", &[&n(a), &n(v)]), tr("It learned the rows by heart"), [tr("It is too simple"), tr("Nothing, that is fine")], format!("{}% − {}% = {}%", n(a), n(v), n(a - v)))
    }),
    drill!("line", "line", "Slope × size, then add the start.", |d| {
        let (a, s, x) = (d.f(2, 9), d.f(5, 40), d.f(2, 12));
        exact(trf("A line says: price = {} × size + {}. What is the price for size {}?", &[&n(a), &n(s), &n(x)]), a * x + s, format!("{} × {} + {}", n(a), n(x), n(s)))
    }),
    drill!("neighbours", "neighbours", "Count the names among the nearest ones. The most frequent wins.", |d| {
        let (cat, dog, fox) = (tr("cat"), tr("dog"), tr("fox"));
        let mut v = [cat.clone(), cat.clone(), cat, dog.clone(), fox.clone()];
        let shift = d.int(0, 2) as usize;
        let names = [tr("cat"), dog, fox];
        for x in v.iter_mut() {
            let i = names.iter().position(|y| y == x).unwrap_or(0);
            *x = names[(i + shift) % 3].clone();
        }
        v.rotate_left(d.int(0, 4) as usize);
        let (r, w1, w2) = (names[shift % 3].clone(), names[(shift + 1) % 3].clone(), names[(shift + 2) % 3].clone());
        choice(d, trf("The five nearest examples are: {}. What is the guess?", &[&v.join(", ")]), r, [w1, w2], "3 > 1".into())
    }),
    drill!("centre", "clusters", "The centre is the middle: add the numbers and divide by how many there are.", |d| {
        let (a, x, y) = (d.f(1, 9), d.f(1, 5), d.f(1, 5));
        let v = [a, a + 3.0 * x, a + 3.0 * y];
        exact(trf("A group has the points {}. Where does its centre move?", &[&list(&v)]), mean(&v), format!("({}) ÷ 3", plus(&v)))
    }),
    // Data and classic models
    drill!("fill-middle", "missing", "Put the known numbers in order and take the middle one.", |d| {
        let mut v: Vec<f64> = Vec::new();
        while v.len() < 5 {
            let x = d.f(3, 60);
            if !v.contains(&x) {
                v.push(x);
            }
        }
        let mut o = v.clone();
        o.sort_by(f64::total_cmp);
        exact(trf("One cell is empty. The other values are {}. Which value do you fill in, if you use the median?", &[&list(&v)]), o[2], list(&o))
    }),
    drill!("wild-number", "outliers", "The mean adds everything up, so one wild number pulls it. Add and divide.", |d| {
        let (a, wild) = (d.f(4, 12), 100.0 * d.f(1, 4));
        let v = [a, a + 1.0, a - 1.0, wild + 1.0 * (4.0 - (3.0 * a + wild) % 4.0) % 4.0];
        exact(trf("The values are {}. What is the mean?", &[&list(&v)]), mean(&v), format!("({}) ÷ 4", plus(&v)))
    }),
    drill!("z-score", "scaling", "Take away the mean, then divide by the spread.", |d| {
        let (m, s, z) = (10.0 * d.f(2, 9), d.f(2, 10), d.of(&[-2.0, -1.5, -0.5, 0.5, 1.5, 2.0, 3.0]));
        let x = m + s * z;
        exact(trf("The mean is {} and the spread is {}. What does the value {} become?", &[&n(m), &n(s), &n(x)]), z, format!("({} − {}) ÷ {}", n(x), n(m), n(s)))
    }),
    drill!("one-hot", "categories", "Every different word gets its own column.", |d| {
        let (k, o) = (d.f(3, 12), d.f(2, 9));
        exact(trf("A table has {} number columns and one colour column with {} different colours. After one-hot, how many columns are there?", &[&n(o), &n(k)]), o + k, format!("{} + {}", n(o), n(k)))
    }),
    drill!("always-no", "imbalance", "It is right for everyone who is not ill: 100 − the share who are.", |d| {
        let p = d.f(1, 6);
        exact(trf("{} people in 100 are ill. A model always says \"healthy\". What is its accuracy in %?", &[&n(p)]), 100.0 - p, format!("100 − {}", n(p)))
    }),
    drill!("vote", "forest", "Votes for yes ÷ all votes.", |d| {
        let t = d.of(&[20.0, 25.0, 50.0]);
        let y = d.f(6, t as i64 - 2);
        exact(trf("{} of {} trees say yes. What share is that, in %?", &[&n(y), &n(t)]), 100.0 * y / t, format!("{} ÷ {} × 100", n(y), n(t)))
    }),
    drill!("leftover", "boosting", "Truth − guess so far. The next tree learns this.", |d| {
        let (a, g) = (d.f(20, 90), d.f(20, 90));
        exact(trf("The truth is {}. The trees so far say {}. What is left for the next tree to learn?", &[&n(a), &n(g)]), a - g, format!("{} − {}", n(a), n(g)))
    }),
    drill!("folds", "cross-validation", "Each setting is trained once for every fold.", |d| {
        let (k, s) = (d.of(&[4.0, 5.0, 10.0]), d.f(3, 9));
        exact(trf("You try {} settings with {} folds each. How many trainings is that?", &[&n(s), &n(k)]), s * k, format!("{} × {}", n(s), n(k)))
    }),
    drill!("grid", "tuning", "Every value of one knob meets every value of the others: multiply.", |d| {
        let v = [d.f(2, 5), d.f(2, 5), d.f(2, 4)];
        exact(trf("Three knobs have {} values to try. How many combinations is a full grid?", &[&list(&v)]), v.iter().product(), format!("{} × {} × {}", n(v[0]), n(v[1]), n(v[2])))
    }),
    drill!("accuracy", "accuracy", "Right answers ÷ all answers × 100.", |d| {
        let t = d.of(&[50.0, 200.0, 400.0]);
        let r = t / 50.0 * d.f(30, 49);
        exact(trf("A model answers {} of {} questions right. What is its accuracy in %?", &[&n(r), &n(t)]), 100.0 * r / t, format!("{} ÷ {} × 100", n(r), n(t)))
    }),
    drill!("precision", "precision", "Of the alarms, how many were real: real alarms ÷ all alarms.", |d| {
        let a = d.of(&[20.0, 25.0, 50.0]);
        let r = d.f(5, a as i64 - 1);
        exact(trf("A model raised {} alarms. {} of them were real. What is its precision in %?", &[&n(a), &n(r)]), 100.0 * r / a, format!("{} ÷ {} × 100", n(r), n(a)))
    }),
    drill!("recall", "precision", "Of the real cases, how many were found: found ÷ real cases.", |d| {
        let a = d.of(&[20.0, 25.0, 50.0]);
        let r = d.f(5, a as i64 - 1);
        exact(trf("There were {} real cases. The model found {} of them. What is its recall in %?", &[&n(a), &n(r)]), 100.0 * r / a, format!("{} ÷ {} × 100", n(r), n(a)))
    }),
    // Deep learning
    drill!("neuron", "neuron", "Multiply each input by its weight, add them up, then add the bias.", |d| {
        let v = [d.f(1, 5), d.f(1, 5), d.f(-4, 4), d.f(-4, 4), d.f(-5, 5)];
        exact(trf("Inputs {} and {}, weights {} and {}, bias {}. What comes out, before any bend?", &[&n(v[0]), &n(v[1]), &n(v[2]), &n(v[3]), &n(v[4])]), v[0] * v[2] + v[1] * v[3] + v[4], format!("{} × {} + {} × {} + {}", n(v[0]), b(v[2]), n(v[1]), b(v[3]), b(v[4])))
    }),
    drill!("relu", "activations", "ReLU: below zero becomes zero, above zero stays.", |d| {
        let x = d.f(-9, 9);
        exact(trf("What does ReLU make of {}?", &[&n(x)]), x.max(0.0), format!("max(0, {})", n(x)))
    }),
    drill!("mse", "how-wrong", "Square each miss, then take the mean.", |d| {
        let v = [d.f(-4, 4), d.f(-4, 4), d.f(1, 4), d.f(-4, 4)];
        let q: Vec<f64> = v.iter().map(|x| x * x).collect();
        exact(trf("The misses are {}. What is the mean squared error?", &[&list(&v)]), mean(&q), format!("({}) ÷ 4", plus(&q)))
    }),
    drill!("one-step", "descent", "New weight = weight − step size × slope.", |d| {
        let (w, g, r) = (d.f(-5, 9), d.of(&[-6.0, -4.0, -2.0, 2.0, 4.0, 6.0]), d.of(&[0.1, 0.5, 0.05]));
        exact(trf("The weight is {}, the slope is {} and the step size is {}. What is the new weight?", &[&n(w), &n(g), &n(r)]), w - r * g, format!("{} − {} × {}", n(w), n(r), b(g)))
    }),
    drill!("steps", "batches", "Rows ÷ batch size gives the steps of one round. Then × rounds.", |d| {
        let (bs, k, e) = (d.of(&[16.0, 32.0, 64.0]), d.f(10, 60), d.f(2, 6));
        exact(trf("There are {} rows, a batch holds {}, and you train for {} epochs. How many steps is that?", &[&n(bs * k), &n(bs), &n(e)]), k * e, format!("{} ÷ {} × {}", n(bs * k), n(bs), n(e)))
    }),
    drill!("too-big", "learning-rate", "Loss that jumps up and down means the steps are too big.", |d| {
        let v = [d.f(2, 4), d.f(9, 20), d.f(30, 90), d.f(200, 900)];
        choice(d, trf("The loss goes {}. What do you change first?", &[&list(&v)]), tr("Make the learning rate smaller"), [tr("Make the learning rate bigger"), tr("Train for longer")], format!("{} → {}", n(v[0]), n(v[3])))
    }),
    drill!("fading", "vanishing", "Multiply by the slope once for every layer.", |d| {
        let k = d.int(2, 5);
        num(trf("Each layer halves the signal on its way back. After {} layers, what is left of 1?", &[&k]), 0.5f64.powi(k as i32), 0.006, vec!["0.5"; k as usize].join(" × "))
    }),
    drill!("shortcut", "residual", "Output = input + what the layer adds.", |d| {
        let (x, f) = (d.f(2, 20), d.f(-6, 6));
        exact(trf("{} goes into a layer with a shortcut. The layer itself gives {}. What comes out?", &[&n(x), &n(f)]), x + f, format!("{} + {}", n(x), b(f)))
    }),
    drill!("resting", "dropout", "Neurons × the share that stays.", |d| {
        let (k, p) = (20.0 * d.f(2, 30), d.of(&[10.0, 20.0, 50.0]));
        exact(trf("A layer has {} neurons and a dropout of {}%. About how many work in one training step?", &[&n(k), &n(p)]), k * (1.0 - p / 100.0), format!("{} × {}", n(k), n(1.0 - p / 100.0)))
    }),
    drill!("curves", "loss-curves", "Training loss falls, validation loss rises: stop earlier, add data or keep it simpler.", |d| {
        let (a, v) = (d.f(1, 3) / 10.0, d.f(9, 16) / 10.0);
        choice(d, trf("The training loss is down to {} and still falling. The validation loss has turned up to {}. What now?", &[&n(a), &n(v)]), tr("Stop at the best validation loss"), [tr("Train for longer"), tr("Use a bigger model")], format!("{} < {}", n(a), n(v)))
    }),
    drill!("filter-size", "filters", "Side − filter + 1: the filter must fit inside.", |d| {
        let (s, k) = (d.f(8, 64), d.of(&[3.0, 5.0, 7.0]));
        exact(trf("A filter of {} × {} slides over a picture of {} × {} without going past the edge. How many places are there along one side?", &[&n(k), &n(k), &n(s), &n(s)]), s - k + 1.0, format!("{} − {} + 1", n(s), n(k)))
    }),
    drill!("iou", "detection", "Overlap ÷ the area both cover together.", |d| {
        let (a, bb, o) = (10.0 * d.f(4, 8), 10.0 * d.f(4, 8), 10.0 * d.f(1, 3));
        num(trf("Two boxes have areas {} and {}. They overlap by {}. What is the IoU?", &[&n(a), &n(bb), &n(o)]), o / (a + bb - o), 0.011, format!("{} ÷ ({} + {} − {})", n(o), n(a), n(bb), n(o)))
    }),
    drill!("patch-count", "patches", "Side ÷ patch, times itself.", |d| {
        let (p, k) = (d.of(&[8.0, 14.0, 16.0]), d.f(4, 16));
        exact(trf("A picture of {} × {} is cut into patches of {} × {}. How many tokens is that?", &[&n(p * k), &n(p * k), &n(p), &n(p)]), k * k, format!("({} ÷ {})²", n(p * k), n(p)))
    }),
    drill!("next-reward", "q-table", "Reward now + how much the future counts × the best value from there.", |d| {
        let (r, g, q) = (d.f(-2, 5), d.of(&[0.5, 0.9]), 10.0 * d.f(1, 5));
        exact(trf("A move gives {} now. The best value from the next place is {}, and the future counts {}. What is the move worth?", &[&n(r), &n(q), &n(g)]), r + g * q, format!("{} + {} × {}", n(r), n(g), n(q)))
    }),
    drill!("exploring", "explore", "Tries × the share for exploring.", |d| {
        let (t, e) = (100.0 * d.f(2, 20), d.of(&[5.0, 10.0, 20.0]));
        exact(trf("Out of {} tries, {}% are for trying something new. How many is that?", &[&n(t), &n(e)]), t * e / 100.0, format!("{} × {}", n(t), n(e / 100.0)))
    }),
    // Language models
    drill!("room-left", "context", "Room − everything already in it.", |d| {
        let (cx, u) = (d.of(&[4096.0, 8192.0]), 100.0 * d.f(5, 35));
        exact(trf("A model has room for {} tokens. The conversation is {} tokens long. How many are left?", &[&n(cx), &n(u)]), cx - u, format!("{} − {}", n(cx), n(u)))
    }),
    drill!("head-size", "heads", "The width is shared equally between the heads.", |d| {
        let (h, k) = (d.of(&[4.0, 8.0, 12.0, 16.0]), d.of(&[32.0, 48.0, 64.0]));
        exact(trf("A model is {} numbers wide and has {} heads. How many numbers does each head get?", &[&n(h * k), &n(h)]), k, format!("{} ÷ {}", n(h * k), n(h)))
    }),
    drill!("temperature", "temperature", "Low temperature: the likeliest token nearly always. High: more surprises.", |d| {
        let t = d.of(&[0.1, 0.2]);
        choice(d, trf("You need the same dependable answer every time. The temperature is {}. Is that a good choice?", &[&n(t)]), tr("Yes, low means steady"), [tr("No, it should be 2"), tr("Temperature does not matter")], format!("{} < 1", n(t)))
    }),
    drill!("frequent-pair", "bpe", "Count each pair of neighbours. The most frequent one is joined first.", |d| {
        let (x, y, z) = d.of(&[("t", "h", "e"), ("i", "n", "g"), ("a", "n", "d")]);
        let words = [format!("{x}{y}{z}"), format!("{x}{y}"), format!("{x}{y}o"), format!("{y}{z}")];
        choice(d, trf("The text is: {}. Which pair is joined first?", &[&words.join("  ")]), format!("{x} + {y}"), [format!("{y} + {z}"), format!("{z} + {x}")], "3 > 2 > 0".into())
    }),
    drill!("attention-score", "qkv", "Multiply the lists number by number and add up.", |d| {
        let v = [d.f(-3, 4), d.f(-3, 4), d.f(-3, 4), d.f(-3, 4)];
        exact(trf("The query is [{}] and a key is [{}]. What is their score, before scaling?", &[&list(&v[..2]), &list(&v[2..])]), v[0] * v[2] + v[1] * v[3], format!("{} × {} + {} × {}", b(v[0]), b(v[2]), b(v[1]), b(v[3])))
    }),
    drill!("cache-size", "kv-cache", "2 (keys and values) × layers × width × tokens × bytes.", |d| {
        let (l, w, t) = (d.of(&[10.0, 20.0, 30.0]), d.of(&[500.0, 1000.0]), 1000.0 * d.f(1, 6));
        exact(trf("{} layers, {} numbers wide, {} tokens, 2 bytes for each number. How many megabytes is the cache?", &[&n(l), &n(w), &n(t)]), 2.0 * l * w * t * 2.0 / 1e6, format!("2 × {} × {} × {} × 2 ÷ 1000000", n(l), n(w), n(t)))
    }),
    drill!("top-p", "sampling-tricks", "Take tokens from the likeliest down until their chances reach the limit.", |d| {
        let v = d.of(&[[50.0, 20.0, 15.0, 10.0, 5.0], [40.0, 30.0, 15.0, 10.0, 5.0], [60.0, 25.0, 8.0, 5.0, 2.0]]);
        let p = d.of(&[70.0, 80.0, 90.0]);
        let (mut s, mut k) = (0.0, 0);
        while s < p {
            s += v[k];
            k += 1;
        }
        Task { ask: trf("The chances in % are {}. With top-p at {}%, how many tokens stay?", &[&list(&v), &n(p)]), answer: Answer::Number(k as f64, 1e-6), sum: format!("{} = {} ≥ {}", plus(&v[..k]), n(s), n(p)) }
    }),
    drill!("experts", "experts", "Experts at work ÷ all experts.", |d| {
        let (a, t) = d.of(&[(2.0, 8.0), (1.0, 8.0), (2.0, 16.0), (4.0, 16.0), (8.0, 64.0)]);
        exact(trf("{} of {} experts work on each token. What share is that, in %?", &[&n(a), &n(t)]), 100.0 * a / t, format!("{} ÷ {} × 100", n(a), n(t)))
    }),
    drill!("search-first", "rag", "The page with the highest score is read first.", |d| {
        let a = d.f(70, 95);
        let v = [a, a - d.f(5, 20), a - d.f(21, 45)];
        choice(d, trf("Three pages score {} against the question. Which score is read first?", &[&list(&[v[1], v[0], v[2]])]), n(v[0]), [n(v[1]), n(v[2])], format!("{} > {} > {}", n(v[0]), n(v[1]), n(v[2])))
    }),
    // Build and shape
    drill!("loop", "code-list", "The loop adds each number to the total, one after the other.", |d| {
        let v = [d.f(1, 9), d.f(1, 9), d.f(1, 9), d.f(1, 9)];
        exact(trf("total = 0. For each x in [{}]: total = total + 2 × x. What is total at the end?", &[&list(&v)]), 2.0 * v.iter().sum::<f64>(), format!("2 × ({})", plus(&v)))
    }),
    drill!("shapes", "code-shapes", "The inner sizes must be equal; the outer ones remain.", |d| {
        let (a, m, z) = (d.int(2, 9), d.int(10, 19), d.int(20, 40));
        choice(d, trf("A table of {} × {} is multiplied by one of {} × {}. What shape comes out?", &[&a, &m, &m, &z]), format!("{a} × {z}"), [format!("{m} × {m}"), format!("{z} × {a}")], format!("({a} × {m}) · ({m} × {z}) → {a} × {z}"))
    }),
    drill!("layer-weights", "count-weights", "Inputs × outputs, plus one bias for each output.", |d| {
        let (i, o) = (d.f(3, 40), d.f(2, 20));
        exact(trf("A full layer takes {} numbers in and gives {} out, with a bias for each output. How many weights and biases is that?", &[&n(i), &n(o)]), i * o + o, format!("{} × {} + {}", n(i), n(o), n(o)))
    }),
    drill!("lora", "lora", "Rank × (inputs + outputs).", |d| {
        let (w, r) = (100.0 * d.f(5, 40), d.of(&[4.0, 8.0, 16.0]));
        exact(trf("A layer is {} × {}. A LoRA of rank {} is added. How many numbers are trained?", &[&n(w), &n(w), &n(r)]), 2.0 * w * r, format!("{} × ({} + {})", n(r), n(w), n(w)))
    }),
    drill!("cause", "ablation", "If the answer changes when a part is off, the part was used.", |d| {
        let (p, q) = (d.f(80, 95), d.f(3, 12));
        choice(d, trf("The right answer has a chance of {}%. With one head switched off it has {}%. What does this show?", &[&n(p), &n(q)]), tr("The model uses this head here"), [tr("The head does nothing"), tr("The model knows the answer twice")], format!("{}% → {}%", n(p), n(q)))
    }),
    // Into the world
    drill!("bits", "quantising", "Billions of parameters × bits ÷ 8 = gigabytes.", |d| {
        let (p, q) = (2.0 * d.f(1, 20), d.of(&[4.0, 8.0, 16.0]));
        exact(trf("A model has {} billion parameters at {} bits each. How many gigabytes is that?", &[&n(p), &n(q)]), p * q / 8.0, format!("{} × {} ÷ 8", n(p), n(q)))
    }),
    drill!("waiting", "latency", "Wait for the first token + tokens ÷ speed.", |d| {
        let (f, v, k) = (d.of(&[0.5, 1.0, 2.0]), d.of(&[10.0, 20.0, 50.0]), d.f(2, 12));
        exact(trf("The first token comes after {} seconds, then {} tokens a second. How many seconds for {} tokens?", &[&n(f), &n(v), &n(v * k)]), f + k, format!("{} + {} ÷ {}", n(f), n(v * k), n(v)))
    }),
    drill!("speed-limit", "hardware", "Every token reads the whole model once: memory speed ÷ model size.", |d| {
        let (g, k) = (d.of(&[4.0, 5.0, 8.0, 10.0]), d.f(5, 40));
        exact(trf("The memory gives {} gigabytes a second and the model is {} gigabytes. At most how many tokens a second?", &[&n(g * k), &n(g)]), k, format!("{} ÷ {}", n(g * k), n(g)))
    }),
    drill!("bill", "cost", "People × tokens ÷ one million × price.", |d| {
        let (u, t, p) = (1000.0 * d.f(1, 9), 1000.0 * d.f(1, 5), d.of(&[0.5, 1.0, 2.0]));
        exact(trf("{} people use {} tokens each. One million tokens cost {} dollars. What is the bill in dollars?", &[&n(u), &n(t), &n(p)]), u * t / 1e6 * p, format!("{} × {} ÷ 1000000 × {}", n(u), n(t), n(p)))
    }),
    drill!("first-few", "canary", "People × the share that gets the new version.", |d| {
        let (u, p) = (1000.0 * d.f(2, 40), d.of(&[1.0, 5.0, 10.0]));
        exact(trf("{} people use your model. The new version goes to {}% of them first. How many people is that?", &[&n(u), &n(p)]), u * p / 100.0, format!("{} × {}", n(u), n(p / 100.0)))
    }),
    drill!("drift", "watching", "The inputs are no longer like the ones it learned from: that is drift.", |d| {
        let (a, z) = (d.f(20, 28), d.f(55, 70));
        choice(d, trf("In training the mean age was {}. This month it is {}, and the answers got worse. What is this?", &[&n(a), &n(z)]), tr("The inputs have drifted"), [tr("The server is slow"), tr("The model forgot its weights")], format!("{} → {}", n(a), n(z)))
    }),
    // Maths
    drill!("vector-length", "vectors", "Square both, add, take the root.", |d| {
        let ((a, z, h), k) = (d.of(&[(3.0, 4.0, 5.0), (5.0, 12.0, 13.0), (8.0, 15.0, 17.0)]), d.f(1, 4));
        exact(trf("How long is the vector ({}, {})?", &[&n(a * k), &n(z * k)]), h * k, format!("√({}² + {}²)", n(a * k), n(z * k)))
    }),
    drill!("dot", "dot-product", "Multiply number by number, then add up.", |d| {
        let v: Vec<f64> = (0..6).map(|_| d.f(-4, 5)).collect();
        exact(trf("What is ({}) · ({})?", &[&list(&v[..3]), &list(&v[3..])]), (0..3).map(|i| v[i] * v[i + 3]).sum(), (0..3).map(|i| format!("{} × {}", b(v[i]), b(v[i + 3]))).collect::<Vec<_>>().join(" + "))
    }),
    drill!("matrix-cell", "matrix-multiply", "Row of the first times column of the second.", |d| {
        let v: Vec<f64> = (0..4).map(|_| d.f(0, 9)).collect();
        exact(trf("A row is ({}) and a column is ({}). Which number goes in their cell?", &[&list(&v[..2]), &list(&v[2..])]), v[0] * v[2] + v[1] * v[3], format!("{} × {} + {} × {}", n(v[0]), n(v[2]), n(v[1]), n(v[3])))
    }),
    drill!("mean", "mean-variance", "Add them up and divide by how many there are.", |d| {
        let mut v: Vec<f64> = (0..4).map(|_| d.f(1, 30)).collect();
        let r = v.iter().sum::<f64>() % 4.0;
        v[3] += (4.0 - r) % 4.0;
        exact(trf("What is the mean of {}?", &[&list(&v)]), mean(&v), format!("({}) ÷ 4", plus(&v)))
    }),
    drill!("chance", "probability", "Good cases ÷ all cases.", |d| {
        let t = d.of(&[10.0, 20.0, 50.0]);
        let r = d.f(1, t as i64 - 1);
        exact(trf("A bag holds {} balls and {} are red. What is the chance of red, from 0 to 1?", &[&n(t), &n(r)]), r / t, format!("{} ÷ {}", n(r), n(t)))
    }),
    drill!("open-choice", "entropy", "Two equal choices are 1 bit, four are 2, eight are 3.", |d| {
        let k = d.int(1, 6);
        exact(trf("{} answers are all equally likely. How many bits of entropy is that?", &[&(1u32 << k)]), k as f64, format!("log₂ {}", 1u32 << k))
    }),
    drill!("slope", "derivative", "The slope of x² is 2 × x.", |d| {
        let x = d.f(-9, 9);
        exact(trf("How steep is x² at x = {}?", &[&n(x)]), 2.0 * x, format!("2 × {}", b(x)))
    }),
    drill!("chain", "chain-rule", "Multiply the slopes along the way.", |d| {
        let (a, z) = (d.f(2, 9), d.of(&[-3.0, -2.0, 0.5, 2.0, 3.0]));
        exact(trf("u grows {} times as fast as x, and y grows {} times as fast as u. How fast does y grow with x?", &[&n(a), &n(z)]), a * z, format!("{} × {}", n(a), b(z)))
    }),
];

pub fn exercise(id: &str) -> Option<&'static Drill> {
    drills().find(|x| x.id == id)
}
pub fn drills_of(l: &Lesson) -> impl Iterator<Item = &'static Drill> + '_ {
    drills().filter(move |d| d.lesson == l.id)
}

/// What the person typed as a number: other digits, a decimal comma, a % or a unit are fine.
pub fn read_number(s: &str) -> Option<f64> {
    let mut out = String::new();
    for ch in s.trim().chars() {
        match ch {
            '0'..='9' | '.' => out.push(ch),
            '٠'..='٩' => out.push(char::from(b'0' + (ch as u32 - '٠' as u32) as u8)),
            '۰'..='۹' => out.push(char::from(b'0' + (ch as u32 - '۰' as u32) as u8)),
            '०'..='९' => out.push(char::from(b'0' + (ch as u32 - '०' as u32) as u8)),
            '০'..='৯' => out.push(char::from(b'0' + (ch as u32 - '০' as u32) as u8)),
            ',' | '٫' => out.push('.'),
            '-' | '−' if out.is_empty() => out.push('-'),
            '%' | ' ' | '\u{a0}' | '٬' | '\'' | '_' | '+' => {}
            _ => return None,
        }
    }
    // 12,000 and 1.200.000: groups of three are thousands, not a fraction.
    if out.matches('.').count() > 1 {
        out = out.replace('.', "");
    }
    out.parse().ok().filter(|v: &f64| v.is_finite())
}

/// Is `v` the answer `want`? A comma may have meant thousands ("12,000").
fn right_number(s: &str, want: f64, tol: f64) -> bool {
    let near = |v: f64| (v - want).abs() <= tol.max(1e-6 * want.abs());
    read_number(s).is_some_and(near) || read_number(&s.replace([',', '٬'], "")).is_some_and(near)
}

// ---- what is due ----

/// Days to wait after 0, 1, 2… right answers in a row.
const WAIT: [u64; 6] = [0, 1, 3, 7, 21, 60];

pub fn today() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400)
}
/// How often in a row an exercise was right, and the day it comes back. None: never asked.
pub fn memory(s: &Settings, key: &str) -> Option<(usize, u64)> {
    let line = s.practice.iter().find(|l| l.split(':').next() == Some(key))?;
    let mut it = line.split(':').skip(1);
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}
pub fn remember(s: &mut Settings, key: &str, right: bool, day: u64) {
    let row = memory(s, key);
    // Right again before it was due (practising a chapter twice in a day) proves nothing new.
    if right && row.is_some_and(|m| m.1 > day) {
        return;
    }
    let run = if right { row.map_or(1, |m| m.0 + 1).min(WAIT.len() - 1) } else { 0 };
    s.practice.retain(|l| l.split(':').next() != Some(key));
    s.practice.push(format!("{key}:{run}:{}", day + WAIT[run]));
}

/// Something to ask: an exercise with numbers, or the question of a lesson.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Item {
    Drill(&'static str),
    Quiz(&'static str),
}
impl Item {
    fn key(&self) -> String {
        match self {
            Item::Drill(d) => format!("d-{d}"),
            Item::Quiz(q) => format!("q-{q}"),
        }
    }
    /// Right answers in a row so far.
    pub fn run(&self, s: &Settings) -> usize {
        memory(s, &self.key()).map_or(0, |m| m.0)
    }
    /// Known for good, as far as one can tell: right twice in a row, on different days.
    pub fn firm(&self, s: &Settings) -> bool {
        self.run(s) >= 2
    }
    pub fn lesson(&self) -> Option<&'static Lesson> {
        match self {
            Item::Drill(d) => exercise(d).and_then(|d| find(d.lesson)),
            Item::Quiz(q) => find(q),
        }
    }
}
/// Everything that can be asked about a lesson.
pub fn items_of(l: &'static Lesson) -> Vec<Item> {
    let mut v: Vec<Item> = drills_of(l).map(|d| Item::Drill(d.id)).collect();
    if l.quiz.is_some() {
        v.push(Item::Quiz(l.id));
    }
    v
}

/// Today's ten: what is due first (the longest overdue on top), then what was never asked of the
/// lessons done.
pub fn due(s: &Settings, day: u64) -> Vec<Item> {
    let mut old: Vec<(u64, Item)> = Vec::new();
    let mut new = Vec::new();
    for l in all().filter(|l| done(s, l)) {
        for i in items_of(l) {
            match memory(s, &i.key()) {
                Some((_, at)) if at <= day => old.push((at, i)),
                Some(_) => {}
                None => new.push(i),
            }
        }
    }
    old.sort_by_key(|o| o.0);
    old.into_iter().map(|o| o.1).chain(new).take(10).collect()
}

// ---- the page ----

struct Now {
    ask: String,
    rule: String,
    sum: String,
    answer: Answer,
    /// Explanations of the choices of a lesson's question.
    why: Option<[String; 3]>,
}

/// One round of questions.
pub struct Desk {
    pub items: Vec<Item>,
    at: usize,
    now: Option<Now>,
    typed: String,
    picked: Option<usize>,
    /// Some(right) once answered.
    verdict: Option<bool>,
    hint: bool,
    pub right: usize,
    seed: u64,
    pub finished: bool,
}

/// What the page asks of the course around it.
pub enum Ask {
    None,
    Close,
    Lesson(&'static Lesson),
}

impl Desk {
    pub fn new(items: Vec<Item>, seed: u64) -> Desk {
        let mut d = Desk { finished: items.is_empty(), items, at: 0, now: None, typed: String::new(), picked: None, verdict: None, hint: false, right: 0, seed };
        d.set();
        d
    }
    fn set(&mut self) {
        self.typed.clear();
        self.picked = None;
        self.verdict = None;
        self.hint = false;
        self.now = self.items.get(self.at).and_then(|i| match i {
            Item::Drill(id) => {
                let d = exercise(id)?;
                let t = (d.make)(&mut Dice::new(self.seed.wrapping_add(self.at as u64 * 7919)));
                Some(Now { ask: t.ask, rule: tr_dyn(d.rule), sum: t.sum, answer: t.answer, why: None })
            }
            Item::Quiz(id) => {
                let q = find(id)?.quiz.as_ref()?;
                let turn = Dice::new(self.seed.wrapping_add(self.at as u64)).int(0, 2) as usize;
                let pick = |i: usize| (i + turn) % 3;
                Some(Now {
                    ask: tr_dyn(q.ask),
                    rule: String::new(),
                    sum: String::new(),
                    answer: Answer::Choice([0, 1, 2].map(|i| tr_dyn(q.answers[pick(i)].0)), (q.right + 3 - turn) % 3),
                    why: Some([0, 1, 2].map(|i| tr_dyn(q.answers[pick(i)].1))),
                })
            }
        });
        if self.now.is_none() {
            self.finished = true;
        }
    }
    /// The first answer decides; a wrong one is asked once more at the end of the round.
    fn settle(&mut self, s: &mut Settings, right: bool) {
        self.verdict = Some(right);
        let item = self.items[self.at];
        let again = self.items[..self.at].contains(&item);
        if !again {
            remember(s, &item.key(), right, today());
            self.right += usize::from(right);
            if !right {
                self.items.push(item);
            }
        }
    }
    fn next(&mut self) {
        self.at += 1;
        self.finished = self.at >= self.items.len();
        self.set();
    }
    /// How many different questions the round has.
    fn count(&self) -> usize {
        let mut seen: Vec<Item> = Vec::new();
        for i in &self.items {
            if !seen.contains(i) {
                seen.push(*i);
            }
        }
        seen.len()
    }

    pub fn draw(&mut self, ui: &mut Ui, settings: &mut Settings, r: Rect) -> Ask {
        let _digits = crate::lang::PlainDigits::hold();
        ui.canvas.fill_round_rect(r, 12.0, c(BG));
        let body = r.pad(18.0, 14.0, 18.0, 14.0);
        let w = body.w.min(640.0);
        let x = body.x + (body.w - w) / 2.0;
        if self.finished {
            return self.end(ui, Rect::new(x, body.y, w, body.h));
        }
        // Where I am: one dash for each question.
        let k = self.items.len();
        let gap = 4.0;
        let dw = (w - gap * (k - 1) as f32) / k as f32;
        for i in 0..k {
            let b = ui.at(Rect::new(x, body.y, w, 5.0), i as f32 * (dw + gap), dw, body.y, 5.0);
            ui.canvas.fill_round_rect(b, 2.5, c(if i < self.at { TEAL } else { INK }).with_alpha(if i < self.at { 0.8 } else if i == self.at { 0.5 } else { 0.14 }));
        }
        let Some(now) = &self.now else { return Ask::None };
        let lesson = self.items[self.at].lesson();
        let title = lesson.map(|l| tr_dyn(l.title)).unwrap_or_default();
        ui.label_center(Rect::new(x, body.y + 12.0, w, 20.0), &title, 12.5, Font::Medium, c(MUTED));
        let small = body.h < 380.0;
        let size = if small { 16.0 } else { 19.0 };
        let mut y = body.y + if small { 38.0 } else { 58.0 };
        for l in ui.text.wrap(&now.ask, w, size, Font::Bold, ui.canvas.scale) {
            ui.label_center(Rect::new(x, y, w, size * 1.5), &l, size, Font::Bold, c(INK));
            y += size * 1.5;
        }
        y += 14.0;
        let mut settle = None;
        match &now.answer {
            Answer::Choice(options, right) => {
                let texts: Vec<(String, String)> = options.iter().enumerate().map(|(i, o)| (o.clone(), now.why.as_ref().map_or_else(|| now.rule.clone(), |v| v[i].clone()))).collect();
                let before = self.picked;
                y = answer_cards(ui, x, y, w, &texts, *right, if small { 7.0 } else { 11.0 }, &mut self.picked);
                if self.verdict.is_none() && self.picked != before {
                    settle = self.picked.map(|p| p == *right);
                }
            }
            Answer::Number(want, tol) => {
                let fw = 200.0f32.min(w - 120.0);
                let label = tr("Check");
                let bw = (ui.text_width(&label, 12.5, Font::Medium) + 34.0).max(84.0);
                let row = Rect::new(x + (w - fw - bw - 10.0) / 2.0, y, fw + bw + 10.0, 36.0);
                let wid = id("practice-number");
                let enter = ui.state.focus == Some(wid) && ui.input.key(modeldive_ui::Key::Enter);
                let field = ui.at(row, 0.0, fw, y, 36.0);
                ui.text_field(wid, field, &mut self.typed, &tr("Your answer"));
                let press = stage_button(ui, ui.at(row, fw + 10.0, bw, y + 1.0, 34.0), &label, self.verdict.is_none());
                y += 48.0;
                if (press || enter) && self.verdict.is_none() && read_number(&self.typed).is_some() {
                    settle = Some(right_number(&self.typed, *want, *tol));
                }
                if !self.typed.trim().is_empty() && read_number(&self.typed).is_none() {
                    ui.label_center(Rect::new(x, y - 8.0, w, 20.0), &tr("Only a number, please."), 12.5, Font::Regular, c(ORANGE));
                }
            }
        }
        // The verdict and the sum; before it, a hint for who wants one.
        let rule = now.rule.clone();
        let sum = now.sum.clone();
        let number = matches!(now.answer, Answer::Number(..));
        if let Some(ok) = self.verdict {
            if number {
                let word = if ok { tr("Right.") } else { tr("Not quite. This is how it goes:") };
                ui.label_center(Rect::new(x, y, w, 24.0), &word, 15.0, Font::Bold, c(if ok { TEAL } else { ORANGE }));
                y += 28.0;
                y += stage_words(ui, x, y, w, &rule, 14.0, INK);
            }
            if !sum.is_empty() {
                let s = stage::fit(ui, &sum, w, 17.0);
                ui.label_center(Rect::new(x, y + 2.0, w, 28.0), &s, 17.0, Font::Mono, c(GOLD));
            }
        } else if !rule.is_empty() {
            if self.hint {
                stage_words(ui, x, y + 2.0, w, &rule, 14.0, GOLD);
            } else {
                let label = tr("Give me a hint");
                let hw = ui.text_width(&label, 12.5, Font::Medium) + 30.0;
                self.hint = stage_button(ui, Rect::new(x + (w - hw) / 2.0, y + 2.0, hw, 28.0), &label, false);
            }
        }
        if let Some(ok) = settle {
            self.settle(settings, ok);
        }
        // Below: explain it to me, and on.
        let foot = Rect::new(x, body.bottom() - 34.0, w, 34.0);
        let mut out = Ask::None;
        if let Some(l) = lesson {
            let label = tr("Show me the lesson");
            let lw = ui.text_width(&label, 12.5, Font::Medium) + 30.0;
            if stage_button(ui, ui.at(foot, 0.0, lw, foot.y, 32.0), &label, false) {
                out = Ask::Lesson(l);
            }
        }
        if self.verdict.is_some() {
            let label = tr("Continue");
            let nw = (ui.text_width(&label, 12.5, Font::Medium) + 34.0).max(110.0);
            if stage_button(ui, ui.at(foot, w - nw, nw, foot.y, 32.0), &label, true) {
                self.next();
            }
        }
        out
    }

    fn end(&mut self, ui: &mut Ui, r: Rect) -> Ask {
        let count = self.count();
        let y = r.y + (r.h - 150.0).max(0.0) / 2.0;
        let (big, small) = if count == 0 {
            (tr("Nothing is due today."), tr("Finish a lesson and its questions come here. Right answers come back after days, wrong ones today."))
        } else {
            (trf("{} of {} right at the first try", &[&self.right, &count]), tr("What was wrong comes back today, what was right in a few days."))
        };
        ui.label_center(Rect::new(r.x, y, r.w, 34.0), &big, 21.0, Font::Bold, c(if self.right == count { TEAL } else { INK }));
        let h = stage_words(ui, r.x, y + 44.0, r.w, &small, 14.5, MUTED);
        let label = tr("Done");
        let w = (ui.text_width(&label, 12.5, Font::Medium) + 40.0).max(120.0);
        if stage_button(ui, Rect::new(r.x + (r.w - w) / 2.0, y + 60.0 + h, w, 34.0), &label, true) {
            return Ask::Close;
        }
        Ask::None
    }
}

/// Centred words on the stage; returns their height.
pub fn stage_words(ui: &mut Ui, x: f32, y: f32, w: f32, s: &str, size: f32, col: u32) -> f32 {
    let lines = ui.text.wrap(s, w, size, Font::Regular, ui.canvas.scale);
    for (i, l) in lines.iter().enumerate() {
        ui.label_center(Rect::new(x, y + i as f32 * size * 1.45, w, size * 1.45), l, size, Font::Regular, c(col));
    }
    lines.len() as f32 * size * 1.45
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exercises_are_right_and_readable() {
        let mut ids = std::collections::HashSet::new();
        for d in drills() {
            assert!(ids.insert(d.id), "{} twice", d.id);
            assert!(!d.rule.contains('—') && !d.rule.contains('!'));
            let mut asks = std::collections::HashSet::new();
            for seed in 0..300 {
                let t = (d.make)(&mut Dice::new(seed));
                assert!(!t.ask.contains("{}") && !t.sum.contains("NaN"), "{}: {}", d.id, t.ask);
                asks.insert(t.ask.clone());
                match t.answer {
                    Answer::Number(v, tol) => {
                        assert!(v.is_finite() && v.abs() < 1e9, "{}: {v}", d.id);
                        // Short enough to type, or close enough counts.
                        assert!((v * 1000.0 - (v * 1000.0).round()).abs() < 1e-6 || tol >= 0.005, "{}: {v} has too many digits ({})", d.id, t.ask);
                        assert!(right_number(&n(v), v, tol), "{}: {}", d.id, n(v));
                        assert!(!right_number(&n(v + 1.0 + v.abs()), v, tol));
                    }
                    Answer::Choice(o, r) => assert!(r < 3 && o[0] != o[1] && o[1] != o[2] && o[0] != o[2], "{}: {o:?}", d.id),
                }
            }
            assert!(asks.len() >= 2, "{} always asks the same", d.id);
        }
    }

    /// The printed sum gives the answer: read back by a small calculator of its own.
    #[test]
    fn the_sum_shown_gives_the_answer() {
        struct P<'a>(std::iter::Peekable<std::str::Chars<'a>>);
        impl P<'_> {
            fn skip(&mut self) {
                while self.0.peek() == Some(&' ') {
                    self.0.next();
                }
            }
            fn sum(&mut self) -> f64 {
                let mut v = self.product();
                loop {
                    self.skip();
                    match self.0.peek() {
                        Some('+') => { self.0.next(); v += self.product(); }
                        Some('−') => { self.0.next(); v -= self.product(); }
                        _ => return v,
                    }
                }
            }
            fn product(&mut self) -> f64 {
                let mut v = self.atom();
                loop {
                    self.skip();
                    match self.0.peek() {
                        Some('×') => { self.0.next(); v *= self.atom(); }
                        Some('÷') => { self.0.next(); v /= self.atom(); }
                        _ => return v,
                    }
                }
            }
            fn atom(&mut self) -> f64 {
                self.skip();
                let mut v = match self.0.next().unwrap() {
                    '(' => { let v = self.sum(); self.skip(); assert_eq!(self.0.next(), Some(')')); v }
                    '√' => return self.atom().sqrt(),
                    '−' => return -self.atom(),
                    d => {
                        let mut s = d.to_string();
                        while let Some(x) = self.0.next_if(|x| x.is_ascii_digit() || *x == '.') { s.push(x); }
                        s.parse().unwrap_or_else(|_| panic!("{s:?}"))
                    }
                };
                if self.0.next_if_eq(&'²').is_some() { v *= v; }
                v
            }
        }
        for d in drills().filter(|d| !["relu", "fill-middle", "open-choice", "top-p"].contains(&d.id)) {
            for seed in 0..60 {
                let t = (d.make)(&mut Dice::new(seed));
                if let Answer::Number(v, _) = t.answer {
                    let (left, _) = t.sum.rsplit_once(" = ").unwrap();
                    let got = P(left.chars().peekable()).sum();
                    assert!((got - v).abs() < 1e-6 * v.abs().max(1.0), "{}: {} gives {got}, not {v}", d.id, t.sum);
                }
            }
        }
    }

    #[test]
    fn numbers_are_read_as_people_write_them() {
        for (s, v) in [("12", 12.0), (" 12.5 ", 12.5), ("12,5", 12.5), ("−3", -3.0), ("-3", -3.0), ("80 %", 80.0), ("٢٥", 25.0), ("٢٫٥", 2.5), ("1 200", 1200.0), ("1,200,000", 1_200_000.0)] {
            assert_eq!(read_number(s), Some(v), "{s}");
        }
        assert!(["", "abc", "-", "3x"].iter().all(|s| read_number(s).is_none()));
        assert!(right_number("12,000", 12000.0, 1e-6) && right_number("12000", 12000.0, 1e-6) && !right_number("12", 12000.0, 1e-6));
    }

    #[test]
    fn right_answers_wait_longer_and_wrong_ones_come_back() {
        let mut s = Settings::default();
        remember(&mut s, "d-x", true, 100);
        assert_eq!(memory(&s, "d-x"), Some((1, 101)));
        remember(&mut s, "d-x", true, 101);
        assert_eq!(memory(&s, "d-x"), Some((2, 104)));
        remember(&mut s, "d-x", false, 104);
        assert_eq!(memory(&s, "d-x"), Some((0, 104)));
        assert_eq!(s.practice.len(), 1);
        // Twenty times in one day count once.
        for _ in 0..20 {
            remember(&mut s, "d-x", true, 200);
        }
        assert_eq!(memory(&s, "d-x"), Some((1, 201)));
        for k in 1..20 {
            remember(&mut s, "d-x", true, 200 + 60 * k);
        }
        assert_eq!(memory(&s, "d-x").unwrap().0, 5);
        // Only what was learned is asked, and what is due comes before what is new.
        assert!(due(&Settings::default(), 5).is_empty());
        let mut s = Settings::default();
        s.mark_lesson_done("c-line");
        s.mark_lesson_done("c-pixels");
        assert_eq!(due(&s, 10).len(), 4);
        remember(&mut s, "q-line", false, 9);
        assert_eq!(due(&s, 10)[0], Item::Quiz("line"));
        remember(&mut s, "q-line", true, 10);
        assert_eq!(due(&s, 10).len(), 3);
    }

    #[test]
    fn a_round_asks_a_miss_again_at_its_end() {
        let mut s = Settings::default();
        let mut d = Desk::new(vec![Item::Drill("line"), Item::Quiz("line")], 3);
        d.settle(&mut s, false);
        d.next();
        d.settle(&mut s, true);
        d.next();
        assert!(!d.finished && d.items.len() == 3);
        d.settle(&mut s, true);
        d.next();
        assert!(d.finished && d.right == 1 && d.count() == 2);
        // The second try does not hide that it was missed.
        assert_eq!(memory(&s, "d-line").unwrap().0, 0);
    }
}
