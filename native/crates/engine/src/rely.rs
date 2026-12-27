//! What a model relies on, measured the same way for every kind of model.
//!
//! A `Subject` is one input cut into named parts (tiles of a picture, columns of a row, time
//! steps, slices of a sound, words, links of a graph, items of a history, numbers of a latent),
//! a way to run the model with any of the parts blanked, and an output given as named scores.
//! `rely_kinds` builds one for each kind of model. Everything here works on any of them:
//!
//! - `Bench::weigh`: how much each part counts, taken out alone and by Shapley's rule, which
//!   shares the whole difference between the full and the blank input among the parts;
//! - `Bench::curves`: whether that order is right, by taking parts out (and putting them back)
//!   in that order and in random orders;
//! - `Bench::shake` and `Bench::flip`: how much change the answer survives, and the smallest
//!   change found that turns it;
//! - `Bench::layers`: what is lost when one layer is left out.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use modeldive_core::{bail, Result};

use crate::ts::Rng;

/// With this many parts or fewer, every combination is run and the shares are exact.
pub const EXACT: usize = 10;
/// Exact shares are not tried when they would take longer than this many seconds.
const PATIENCE: f64 = 90.0;

// ------------------------------------------------------------------ leaving a layer out

thread_local! {
    static SKIP: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Run `f` with layer `l` of the model left out (its input is passed on unchanged). Only the
/// runners that ask `skipped` in their layer loop take notice.
pub fn skipping<R>(l: usize, f: impl FnOnce() -> R) -> R {
    struct Back(Option<usize>);
    impl Drop for Back {
        fn drop(&mut self) {
            SKIP.with(|s| s.set(self.0));
        }
    }
    let _back = Back(SKIP.with(|s| s.replace(Some(l))));
    f()
}

/// Whether the call running on this thread leaves layer `l` out.
#[inline]
pub fn skipped(l: usize) -> bool {
    SKIP.with(Cell::get) == Some(l)
}

// ------------------------------------------------------------------ the subject

/// Where a part lies in the input, for drawing.
#[derive(Debug, Clone, PartialEq)]
pub enum Spot {
    /// A rectangle of a picture, in shares of its width and height: x, y, w, h.
    Tile([f32; 4]),
    /// A stretch of a series or a sound: first and one past the last value.
    Span(usize, usize),
    /// A column of a row, an entry of an observation, a latent number: its first index and how many.
    Entry(usize, usize),
    /// A word: its place among the shown words.
    Word(usize),
    /// An item of a history, by id.
    Item(usize),
    /// A link of a graph.
    Link(usize, usize),
    /// A node of a graph.
    Node(usize),
}

#[derive(Debug, Clone)]
pub struct Part {
    pub name: String,
    pub spot: Spot,
}

/// What the scores are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Raw scores of classes that exclude each other (a softmax turns them into chances).
    Logits,
    /// Logarithms of chances.
    LogChance,
    /// Scores that only rank (recommendations, values of actions): there is no chance to give.
    Ranks,
    /// Chances.
    Chance,
    /// Amounts of their own (a forecast, a price, a likeness).
    Amount,
    /// A written answer: the log chance of every written word, then how far each is ahead of the
    /// best other word. The outputs are the whole answer and then each word.
    Words,
}

/// What is explained about the chosen output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Measure {
    Score,
    Chance,
    /// How far it is ahead of the best other answer.
    Lead,
}

impl Measure {
    pub const ALL: [Measure; 3] = [Measure::Score, Measure::Chance, Measure::Lead];
    pub fn key(self) -> &'static str {
        ["score", "chance", "lead"][self as usize]
    }
    pub fn from_key(s: &str) -> Option<Measure> {
        Self::ALL.into_iter().find(|m| m.key() == s)
    }
}

/// One way to run the model.
#[derive(Debug, Clone, Copy)]
pub enum Ask<'a> {
    /// With only these parts; the others are blank.
    Keep(&'a [bool]),
    /// With the whole input, shaken by this share of its own spread.
    Noise(f32, u64),
    /// With the whole input and one layer left out.
    Without(usize),
}

/// A picture to show: `0xAARRGGBB`, row by row.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u32>,
}

/// The input as it looks with some parts blanked.
#[derive(Debug, Clone)]
pub enum Shown {
    Picture(Picture),
    /// The numbers of a row, an observation or a latent.
    Numbers(Vec<f32>),
    /// steps × channels.
    Series(Vec<f32>, usize),
    Words(Vec<String>),
    /// Item ids, oldest first.
    Items(Vec<usize>),
    /// Nodes near the explained one, and their links.
    Graph { nodes: Vec<usize>, links: Vec<(usize, usize)>, focus: Option<usize> },
}

/// A layer that can be left out.
#[derive(Debug, Clone)]
pub struct LayerOf {
    pub name: String,
    /// Its input goes on unchanged; otherwise its output is set to zero.
    pub skips: bool,
}

/// What stands in for a part that is taken out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Blank {
    /// The mean (of the column, of the picture, of the series).
    Mean,
    /// Zero: black, silence, a zero column.
    Zero,
    /// The picture, blurred until nothing can be told apart.
    Blur,
    /// A straight line from the value before the gap to the one after.
    Line,
    /// Random noise as strong as the input.
    Noise,
    /// The mask token.
    Mask,
    /// The padding token.
    Pad,
    /// The token for an unknown word.
    Unknown,
    /// Nothing: the part is cut out and the input is shorter.
    Remove,
}

impl Blank {
    pub const ALL: [Blank; 9] = [Blank::Mean, Blank::Zero, Blank::Blur, Blank::Line, Blank::Noise, Blank::Mask, Blank::Pad, Blank::Unknown, Blank::Remove];
    pub fn key(self) -> &'static str {
        ["mean", "zero", "blur", "line", "noise", "mask", "pad", "unknown", "remove"][self as usize]
    }
    pub fn from_key(s: &str) -> Option<Blank> {
        Self::ALL.into_iter().find(|b| b.key() == s)
    }
}

/// How the input is to be cut. Anything that does not fit the model falls back to its first choice.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cut {
    /// About how many parts (0: the usual number for this kind).
    pub parts: usize,
    pub blank: Option<Blank>,
    /// Another way to cut or to read the model, where there is one (`Plan::ways`).
    pub way: usize,
    /// Silence a layer even where it could be passed over.
    pub silence: bool,
}

/// What was done with a `Cut`, and what else could be chosen.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    pub parts: usize,
    pub sizes: Vec<usize>,
    pub blank: Option<Blank>,
    pub blanks: Vec<Blank>,
    pub way: usize,
    pub ways: Vec<&'static str>,
}

impl Plan {
    /// Settle a request against what is possible: the usual size is the first of `sizes`.
    pub fn settle(cut: &Cut, usual: usize, sizes: &[usize], blanks: &[Blank], ways: &[&'static str]) -> Plan {
        let blank = cut.blank.filter(|b| blanks.contains(b)).or_else(|| blanks.first().copied());
        Plan { parts: if cut.parts == 0 { usual } else { cut.parts }, sizes: sizes.to_vec(), blank, blanks: blanks.to_vec(), way: cut.way.min(ways.len().saturating_sub(1)), ways: ways.to_vec() }
    }
}

pub type Run = Box<dyn Fn(Ask) -> Result<Vec<f32>> + Send + Sync>;
pub type Show = Box<dyn Fn(&[bool]) -> Shown + Send + Sync>;
pub type Drawn = Box<dyn Fn(&[bool]) -> Option<Picture> + Send + Sync>;

pub struct Subject {
    pub parts: Vec<Part>,
    /// The scores that can be explained. A run may give more numbers than these: the best of all
    /// other answers, or the leads of `Unit::Words`.
    pub outputs: Vec<String>,
    pub unit: Unit,
    /// For `Unit::Amount`: an output counts as changed when it moves by more than this. Left
    /// empty, `Bench::new` sets it to half the way from the whole input to the blank one.
    pub tolerance: Vec<f32>,
    /// Whether `Ask::Noise` means something (it does not for words, items and links).
    pub noise: bool,
    pub layers: Vec<LayerOf>,
    pub run: Run,
    pub show: Show,
    /// The picture the model makes, for the kinds that make one.
    pub drawn: Option<Drawn>,
    /// The model's own numbers on the whole input, where the output is only how alike they stay:
    /// two models are compared by these.
    pub raw: Vec<f32>,
    pub plan: Plan,
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

impl Subject {
    pub fn measures(&self) -> &'static [Measure] {
        match self.unit {
            Unit::Amount => &[Measure::Score],
            Unit::Chance => &[Measure::Chance, Measure::Lead],
            Unit::Ranks => &[Measure::Score, Measure::Lead],
            _ => &Measure::ALL,
        }
    }

    /// The number explained, read from the scores of a run.
    pub fn value(&self, r: &[f32], output: usize, m: Measure) -> f32 {
        let best_other = || r.iter().enumerate().filter(|(i, _)| *i != output).map(|x| *x.1).fold(f32::NEG_INFINITY, f32::max);
        let at = r.get(output).copied().unwrap_or(f32::NAN);
        match (self.unit, m) {
            (Unit::Words, _) => {
                let n = r.len() / 2;
                let (log, lead) = r.split_at(n);
                let mean = |v: &[f32]| v.iter().sum::<f32>() / n.max(1) as f32;
                match (m, output) {
                    (Measure::Score, 0) => mean(log),
                    (Measure::Chance, 0) => mean(log).exp(),
                    (Measure::Lead, 0) => lead.iter().copied().fold(f32::INFINITY, f32::min),
                    (Measure::Score, k) => log[(k - 1).min(n - 1)],
                    (Measure::Chance, k) => log[(k - 1).min(n - 1)].exp(),
                    (Measure::Lead, k) => lead[(k - 1).min(n - 1)],
                }
            }
            (Unit::Amount, _) | (_, Measure::Score) | (Unit::Ranks, Measure::Chance) => at,
            (Unit::Logits, Measure::Chance) => {
                let top = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                (at - top).exp() / r.iter().map(|v| (v - top).exp()).sum::<f32>()
            }
            (Unit::LogChance, Measure::Chance) => at.exp(),
            (Unit::Chance, Measure::Chance) => at,
            (_, Measure::Lead) => at - if r.len() > 1 { best_other() } else { 0.0 },
        }
    }

    /// Whether a run's answer is another one than the whole input's.
    pub fn changed(&self, whole: &[f32], now: &[f32], output: usize) -> bool {
        match self.unit {
            Unit::Amount => (self.value(now, output, Measure::Score) - self.value(whole, output, Measure::Score)).abs() > self.tolerance.get(output).copied().unwrap_or(0.0),
            Unit::Words => self.value(now, output, Measure::Lead) < 0.0,
            _ => argmax(now) != argmax(whole),
        }
    }

    /// The output that is the model's own answer (the first one for amounts and texts).
    pub fn answer(&self, r: &[f32]) -> usize {
        match self.unit {
            Unit::Amount | Unit::Words => 0,
            _ => argmax(&r[..r.len().min(self.outputs.len()).max(1)]),
        }
    }

    /// The name of what a run answers; None when it is an answer that is not listed.
    pub fn says(&self, r: &[f32]) -> Option<String> {
        match self.unit {
            Unit::Amount | Unit::Words => None,
            _ => self.outputs.get(argmax(r)).cloned(),
        }
    }
}

// ------------------------------------------------------------------ measuring

/// What every part counts for.
#[derive(Debug, Clone, Default)]
pub struct Weights {
    /// The value with the whole input, and with every part blank.
    pub full: f32,
    pub empty: f32,
    /// The fall when only this part is blanked.
    pub alone: Vec<f32>,
    /// The rise when only this part is there.
    pub only: Vec<f32>,
    /// Its Shapley share, and the standard error of that estimate (zero when exact).
    pub share: Vec<f32>,
    pub error: Vec<f32>,
    pub exact: bool,
    /// Orders of the parts that were tried (0 when exact).
    pub orders: usize,
}

impl Weights {
    pub fn difference(&self) -> f32 {
        self.full - self.empty
    }
    pub fn sum(&self) -> f32 {
        self.share.iter().map(|v| f64::from(*v)).sum::<f64>() as f32
    }
    /// The parts, the one that adds most first.
    pub fn order(v: &[f32]) -> Vec<usize> {
        let mut o: Vec<usize> = (0..v.len()).collect();
        o.sort_by(|a, b| v[*b].total_cmp(&v[*a]).then(a.cmp(b)));
        o
    }
}

/// The value while parts are taken out, or put back, in one order.
#[derive(Debug, Clone, Default)]
pub struct Curve {
    pub removed: Vec<f32>,
    pub added: Vec<f32>,
    /// The mean height of each line.
    pub removed_area: f32,
    pub added_area: f32,
}

/// The same for several random orders: the mean line and how far the areas lie apart.
#[derive(Debug, Clone, Default)]
pub struct Test {
    /// How many parts are gone (or back) at each point.
    pub steps: Vec<usize>,
    /// One for every order asked about.
    pub given: Vec<Curve>,
    pub random: Curve,
    pub removed_spread: f32,
    pub added_spread: f32,
    pub tries: usize,
}

/// How the answer held at one strength of change.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Level {
    /// The share of the parts that are blank, or the noise as a share of the input's own spread.
    pub amount: f32,
    /// How often the answer was another one.
    pub changed: f32,
    pub mean: f32,
    pub low: f32,
    pub high: f32,
}

/// A change that turns the answer.
#[derive(Debug, Clone)]
pub struct Flip {
    pub parts: Vec<usize>,
    pub scores: Vec<f32>,
    /// Every smaller choice was tried, so nothing smaller does it.
    pub smallest: bool,
}

#[derive(Debug, Clone)]
pub struct Loss {
    pub name: String,
    pub skips: bool,
    pub value: f32,
    /// How far the value fell without the layer.
    pub lost: f32,
    pub changed: bool,
    pub says: Option<String>,
}

/// A subject with every run of it remembered, so that another output, measure or test of the same
/// input costs nothing twice.
pub struct Bench {
    pub subject: Subject,
    memo: Mutex<HashMap<Vec<u64>, Arc<Vec<f32>>>>,
    /// Runs of the model, and the seconds they took.
    spent: Mutex<(usize, f64)>,
}

fn key(keep: &[bool]) -> Vec<u64> {
    let mut k = vec![0u64; keep.len().div_ceil(64)];
    keep.iter().enumerate().filter(|x| *x.1).for_each(|(i, _)| k[i / 64] |= 1 << (i % 64));
    k
}

fn shuffled(n: usize, rng: &mut Rng) -> Vec<usize> {
    let mut o: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        o.swap(i, ((rng.uniform() * (i + 1) as f64) as usize).min(i));
    }
    o
}

/// The mean height of a line whose points lie at `steps`.
fn area(v: &[f32], steps: &[usize]) -> f32 {
    let wide = steps.last().copied().unwrap_or(0).max(1) as f32;
    v.windows(2).zip(steps.windows(2)).map(|(y, x)| (y[0] + y[1]) / 2.0 * (x[1] - x[0]) as f32).sum::<f32>() / wide
}

fn mean_sd(v: &[f32]) -> (f32, f32) {
    let n = v.len().max(1) as f64;
    let m = v.iter().map(|x| f64::from(*x)).sum::<f64>() / n;
    let s = v.iter().map(|x| (f64::from(*x) - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m as f32, s.sqrt() as f32)
}

impl Bench {
    pub fn new(subject: Subject) -> Result<Bench> {
        if subject.parts.is_empty() {
            bail!("The input has no parts to take out");
        }
        let mut b = Bench { subject, memo: Mutex::default(), spent: Mutex::default() };
        if b.subject.unit == Unit::Amount && b.subject.tolerance.is_empty() {
            let (full, empty) = (b.whole()?, b.read(&vec![false; b.n()])?);
            b.subject.tolerance = full.iter().zip(empty.iter()).map(|(f, e)| if (f - e).abs() > 1e-6 { (f - e).abs() / 2.0 } else { (f.abs() * 0.05).max(1e-6) }).collect();
        }
        Ok(b)
    }

    pub fn n(&self) -> usize {
        self.subject.parts.len()
    }
    pub fn runs(&self) -> usize {
        self.spent.lock().unwrap_or_else(|e| e.into_inner()).0
    }
    /// Seconds one run takes, on average so far.
    pub fn pace(&self) -> f64 {
        let s = self.spent.lock().unwrap_or_else(|e| e.into_inner());
        s.1 / s.0.max(1) as f64
    }

    fn ask(&self, a: Ask) -> Result<Vec<f32>> {
        crate::stop::check()?;
        let started = Instant::now();
        let r = (self.subject.run)(a)?;
        let mut s = self.spent.lock().unwrap_or_else(|e| e.into_inner());
        *s = (s.0 + 1, s.1 + started.elapsed().as_secs_f64());
        if r.is_empty() || r.iter().all(|v| v.is_nan()) {
            bail!("The model gave no number to explain");
        }
        Ok(r)
    }

    /// The scores with only these parts.
    pub fn read(&self, keep: &[bool]) -> Result<Arc<Vec<f32>>> {
        let k = key(keep);
        if let Some(r) = self.memo.lock().unwrap_or_else(|e| e.into_inner()).get(&k) {
            return Ok(r.clone());
        }
        let r = Arc::new(self.ask(Ask::Keep(keep))?);
        let mut m = self.memo.lock().unwrap_or_else(|e| e.into_inner());
        // Enough for every combination of ten parts and for hundreds of orders of many.
        if m.len() * r.len() < 24_000_000 {
            m.insert(k, r.clone());
        }
        Ok(r)
    }
    pub fn whole(&self) -> Result<Arc<Vec<f32>>> {
        self.read(&vec![true; self.n()])
    }
    fn value(&self, keep: &[bool], output: usize, m: Measure) -> Result<f32> {
        Ok(self.subject.value(&self.read(keep)?, output, m))
    }

    /// Orders that fit in about `seconds` at the pace seen so far.
    pub fn orders_in(&self, seconds: f64) -> usize {
        ((seconds / (self.pace().max(1e-7) * self.n() as f64)) as usize).clamp(4, 200)
    }

    /// What every part counts for. `orders` random orders are tried (each with its reverse, which
    /// steadies the estimate), unless there are few enough parts to run every combination.
    pub fn weigh(&self, output: usize, m: Measure, orders: usize, seed: u64, progress: &dyn Fn(f64)) -> Result<Weights> {
        let n = self.n();
        let mut w = Weights { full: self.value(&vec![true; n], output, m)?, empty: self.value(&vec![false; n], output, m)?, ..Default::default() };
        for i in 0..n {
            progress(0.1 * i as f64 / n as f64);
            let mut k = vec![true; n];
            k[i] = false;
            w.alone.push(w.full - self.value(&k, output, m)?);
            let mut k = vec![false; n];
            k[i] = true;
            w.only.push(self.value(&k, output, m)? - w.empty);
        }
        w.exact = n <= EXACT && self.pace() * f64::from(1u32 << n.min(20)) < PATIENCE;
        if w.exact {
            let total = 1usize << n;
            let mut v = vec![0f64; total];
            for (s, v) in v.iter_mut().enumerate() {
                progress(0.1 + 0.9 * s as f64 / total as f64);
                let keep: Vec<bool> = (0..n).map(|i| s >> i & 1 == 1).collect();
                *v = f64::from(self.value(&keep, output, m)?);
            }
            // |S|! (n − |S| − 1)! / n!
            let fact = |k: usize| (1..=k).map(|x| x as f64).product::<f64>();
            let weight: Vec<f64> = (0..n).map(|s| fact(s) * fact(n - s - 1) / fact(n)).collect();
            w.share = (0..n).map(|i| (0..total).filter(|s| s >> i & 1 == 0).map(|s| weight[s.count_ones() as usize] * (v[s | 1 << i] - v[s])).sum::<f64>() as f32).collect();
            w.error = vec![0.0; n];
            return Ok(w);
        }
        let pairs = orders.max(2).div_ceil(2).max(2);
        let mut rng = Rng::new(seed);
        let (mut sum, mut square) = (vec![0f64; n], vec![0f64; n]);
        for p in 0..pairs {
            let mut both = vec![0f64; n];
            let mut o = shuffled(n, &mut rng);
            for half in 0..2 {
                let mut keep = vec![false; n];
                let mut before = f64::from(w.empty);
                for (k, &i) in o.iter().enumerate() {
                    progress(0.1 + 0.9 * (p as f64 + (half as f64 + k as f64 / n as f64) / 2.0) / pairs as f64);
                    keep[i] = true;
                    let now = f64::from(self.value(&keep, output, m)?);
                    both[i] += (now - before) / 2.0;
                    before = now;
                }
                o.reverse();
            }
            for i in 0..n {
                sum[i] += both[i];
                square[i] += both[i] * both[i];
            }
        }
        let k = pairs as f64;
        w.share = sum.iter().map(|s| (s / k) as f32).collect();
        w.error = (0..n).map(|i| (((square[i] / k - (sum[i] / k).powi(2)).max(0.0) / (k - 1.0)).sqrt()) as f32).collect();
        w.orders = pairs * 2;
        Ok(w)
    }

    fn curve(&self, order: &[usize], steps: &[usize], output: usize, m: Measure) -> Result<Curve> {
        let n = self.n();
        let mut c = Curve::default();
        for &s in steps {
            let mut keep = vec![true; n];
            order[..s].iter().for_each(|&i| keep[i] = false);
            c.removed.push(self.value(&keep, output, m)?);
            keep.iter_mut().for_each(|k| *k = !*k);
            c.added.push(self.value(&keep, output, m)?);
        }
        c.removed_area = area(&c.removed, steps);
        c.added_area = area(&c.added, steps);
        Ok(c)
    }

    /// Take the parts out, and put them back, in each of `orders` and in `tries` random orders.
    pub fn curves(&self, orders: &[Vec<usize>], output: usize, m: Measure, tries: usize, seed: u64, progress: &dyn Fn(f64)) -> Result<Test> {
        let n = self.n();
        let points = n.min(20);
        let mut steps: Vec<usize> = (0..=points).map(|i| i * n / points).collect();
        steps.dedup();
        let tries = tries.max(2);
        let all = (orders.len() + tries) as f64;
        let mut t = Test { tries, ..Default::default() };
        for (i, o) in orders.iter().enumerate() {
            progress(i as f64 / all);
            t.given.push(self.curve(o, &steps, output, m)?);
        }
        let mut rng = Rng::new(seed);
        let mut random = Vec::new();
        for i in 0..tries {
            progress((orders.len() + i) as f64 / all);
            random.push(self.curve(&shuffled(n, &mut rng), &steps, output, m)?);
        }
        let mean = |f: &dyn Fn(&Curve) -> &Vec<f32>| (0..steps.len()).map(|k| random.iter().map(|c| f(c)[k]).sum::<f32>() / tries as f32).collect::<Vec<f32>>();
        t.random.removed = mean(&|c| &c.removed);
        t.random.added = mean(&|c| &c.added);
        (t.random.removed_area, t.removed_spread) = mean_sd(&random.iter().map(|c| c.removed_area).collect::<Vec<_>>());
        (t.random.added_area, t.added_spread) = mean_sd(&random.iter().map(|c| c.added_area).collect::<Vec<_>>());
        t.steps = steps;
        Ok(t)
    }

    /// How often the answer changes as more is changed: random parts blanked, or noise added.
    #[allow(clippy::too_many_arguments)]
    pub fn shake(&self, noise: bool, most: f32, levels: usize, tries: usize, output: usize, m: Measure, seed: u64, progress: &dyn Fn(f64)) -> Result<Vec<Level>> {
        let n = self.n();
        let whole = self.whole()?;
        let start = self.subject.value(&whole, output, m);
        let mut out = vec![Level { mean: start, low: start, high: start, ..Default::default() }];
        let mut rng = Rng::new(seed);
        let mut done = 0;
        for l in 1..=levels {
            let gone = (l * n).div_ceil(levels).min(n);
            if !noise && out.last().is_some_and(|o| (o.amount * n as f32).round() as usize == gone) {
                continue;
            }
            let amount = if noise { most * l as f32 / levels as f32 } else { gone as f32 / n as f32 };
            // Blanking everything can be done in one way only.
            let tries = if !noise && gone == n { 1 } else { tries.max(1) };
            let (mut v, mut turned) = (Vec::new(), 0);
            for t in 0..tries {
                progress(((l - 1) as f64 + t as f64 / tries as f64) / levels as f64);
                let r = if noise {
                    // The same direction at every strength, so that a level differs from the last by strength alone.
                    Arc::new(self.ask(Ask::Noise(amount, seed ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9)))?)
                } else {
                    let mut keep = vec![true; n];
                    shuffled(n, &mut rng)[..gone].iter().for_each(|&i| keep[i] = false);
                    self.read(&keep)?
                };
                done += 1;
                turned += usize::from(self.subject.changed(&whole, &r, output));
                v.push(self.subject.value(&r, output, m));
            }
            out.push(Level { amount, changed: turned as f32 / tries as f32, mean: mean_sd(&v).0, low: v.iter().copied().fold(f32::INFINITY, f32::min), high: v.iter().copied().fold(f32::NEG_INFINITY, f32::max) });
        }
        debug_assert!(done > 0);
        Ok(out)
    }

    /// The weakest noise found that turns the answer, over `tries` directions, each searched by
    /// halving. None when `most` turns none of them.
    pub fn least_noise(&self, most: f32, tries: usize, output: usize, seed: u64, progress: &dyn Fn(f64)) -> Result<Option<(f32, Vec<f32>)>> {
        let whole = self.whole()?;
        let mut best: Option<(f32, Vec<f32>)> = None;
        for t in 0..tries {
            progress(t as f64 / tries.max(1) as f64);
            let s = seed ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9);
            // Only a weaker noise than the best so far is of interest.
            let mut high = best.as_ref().map_or(most, |b| b.0 * 0.98);
            let mut found = None;
            let r = self.ask(Ask::Noise(high, s))?;
            if self.subject.changed(&whole, &r, output) {
                found = Some(r);
                let mut low = 0.0;
                for _ in 0..10 {
                    let mid = (low + high) / 2.0;
                    let r = self.ask(Ask::Noise(mid, s))?;
                    if self.subject.changed(&whole, &r, output) {
                        high = mid;
                        found = Some(r);
                    } else {
                        low = mid;
                    }
                }
            }
            if let Some(r) = found {
                best = Some((high, r));
            }
        }
        Ok(best)
    }

    /// The fewest parts found whose blanking turns the answer. `share` is what each part counts for.
    pub fn flip(&self, share: &[f32], output: usize, progress: &dyn Fn(f64)) -> Result<Option<Flip>> {
        let n = self.n();
        let whole = self.whole()?;
        let turns = |gone: &[usize]| -> Result<Option<Arc<Vec<f32>>>> {
            let mut keep = vec![true; n];
            gone.iter().for_each(|&i| keep[i] = false);
            let r = self.read(&keep)?;
            Ok(self.subject.changed(&whole, &r, output).then_some(r))
        };
        let order = Weights::order(share);
        for (k, &i) in order.iter().enumerate() {
            progress(0.2 * k as f64 / n as f64);
            if let Some(r) = turns(&[i])? {
                return Ok(Some(Flip { parts: vec![i], scores: r.to_vec(), smallest: true }));
            }
        }
        // Every pair, and with few parts every choice, smallest first.
        let deep = if n <= EXACT && self.pace() * f64::from(1u32 << n) < PATIENCE { n } else if n <= 40 && self.pace() * ((n * n / 2) as f64) < 20.0 { 2 } else { 1 };
        for size in 2..=deep {
            progress(0.2 + 0.4 * size as f64 / deep as f64);
            let mut pick: Vec<usize> = (0..size).collect();
            loop {
                let gone: Vec<usize> = pick.iter().map(|&p| order[p]).collect();
                if let Some(r) = turns(&gone)? {
                    return Ok(Some(Flip { parts: gone, scores: r.to_vec(), smallest: true }));
                }
                // The next choice of `size` places out of n.
                let Some(at) = (0..size).rev().find(|&i| pick[i] < n - size + i) else { break };
                pick[at] += 1;
                for i in at + 1..size {
                    pick[i] = pick[i - 1] + 1;
                }
            }
        }
        if deep >= n {
            return Ok(None);
        }
        // Too many to try: from the strongest down (an amount can also be turned upwards), then
        // put back every part that was not needed.
        let mut best: Option<Flip> = None;
        let up: Vec<usize> = order.iter().rev().copied().collect();
        for o in [&order, &up] {
            let mut gone: Vec<usize> = Vec::new();
            let mut hit = None;
            for (k, &i) in o.iter().enumerate() {
                progress(0.6 + 0.3 * k as f64 / n as f64);
                gone.push(i);
                hit = turns(&gone)?;
                if hit.is_some() || best.as_ref().is_some_and(|b| gone.len() >= b.parts.len() * 3) {
                    break;
                }
            }
            let Some(mut r) = hit else { continue };
            let mut k = 0;
            while k < gone.len() && gone.len() > 1 {
                let mut fewer = gone.clone();
                fewer.remove(k);
                match turns(&fewer)? {
                    Some(x) => {
                        gone = fewer;
                        r = x;
                    }
                    None => k += 1,
                }
            }
            if best.as_ref().is_none_or(|b| gone.len() < b.parts.len()) {
                best = Some(Flip { smallest: gone.len() <= deep + 1, parts: gone, scores: r.to_vec() });
            }
        }
        Ok(best)
    }

    /// Leave out every layer in turn.
    pub fn layers(&self, output: usize, m: Measure, progress: &dyn Fn(f64)) -> Result<Vec<Loss>> {
        let whole = self.whole()?;
        let full = self.subject.value(&whole, output, m);
        let all = self.subject.layers.len();
        let mut out = Vec::with_capacity(all);
        for (i, l) in self.subject.layers.iter().enumerate() {
            progress(i as f64 / all as f64);
            let r = self.ask(Ask::Without(i))?;
            let value = self.subject.value(&r, output, m);
            out.push(Loss { name: l.name.clone(), skips: l.skips, value, lost: full - value, changed: self.subject.changed(&whole, &r, output), says: self.subject.says(&r) });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A game given by its value for every set of players.
    fn game(n: usize, f: impl Fn(&[bool]) -> f32 + Send + Sync + 'static) -> Bench {
        Bench::new(Subject {
            parts: (0..n).map(|i| Part { name: format!("p{i}"), spot: Spot::Entry(i, 1) }).collect(),
            outputs: vec!["value".into()],
            unit: Unit::Amount,
            tolerance: vec![0.5],
            noise: true,
            layers: Vec::new(),
            run: Box::new(move |a| match a {
                Ask::Keep(k) => Ok(vec![f(k)]),
                Ask::Noise(a, _) => Ok(vec![f(&vec![true; n]) + a]),
                Ask::Without(_) => bail!("no layers"),
            }),
            show: Box::new(|_| Shown::Numbers(Vec::new())),
            drawn: None,
            raw: Vec::new(), plan: Plan::default(),
        })
        .unwrap()
    }

    #[test]
    fn the_glove_game_is_shared_as_by_hand() {
        // Player 0 has a left glove, 1 and 2 a right one; a pair is worth 1. By hand: over the six
        // orders player 0 completes the pair in four, players 1 and 2 in one each.
        let b = game(3, |k| f32::from(k[0] && (k[1] || k[2])));
        let w = b.weigh(0, Measure::Score, 0, 1, &|_| {}).unwrap();
        assert!(w.exact);
        for (got, want) in w.share.iter().zip([4.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0]) {
            assert!((got - want).abs() < 1e-6, "{:?}", w.share);
        }
        // Taken out alone, the two right gloves hide each other.
        assert_eq!(w.alone, vec![1.0, 0.0, 0.0]);
        assert_eq!(b.runs(), 8);
        let f = b.flip(&w.share, 0, &|_| {}).unwrap().unwrap();
        assert!(f.parts == vec![0] && f.smallest);
    }

    #[test]
    fn sampled_shares_add_up_and_come_near_the_exact_ones() {
        let f = |k: &[bool]| {
            let on = |i: usize| f32::from(k[i]);
            (0..k.len()).map(|i| on(i) * (i as f32 - 3.0) * 0.4).sum::<f32>() + 3.0 * on(0) * on(1) - 2.0 * on(2) * on(3) * on(4)
        };
        // Shapley's rule by hand: a product of k players is shared equally among them.
        let want = |i: usize| (i as f32 - 3.0) * 0.4 + if i < 2 { 1.5 } else if i < 5 { -2.0 / 3.0 } else { 0.0 };
        let b = game(9, f);
        let e = b.weigh(0, Measure::Score, 0, 1, &|_| {}).unwrap();
        assert!(e.exact && (0..9).all(|i| (e.share[i] - want(i)).abs() < 1e-5), "{:?}", e.share);
        let b = game(14, f);
        let s = b.weigh(0, Measure::Score, 60, 5, &|_| {}).unwrap();
        assert!(!s.exact && s.orders == 60);
        assert!((s.sum() - s.difference()).abs() < 1e-3, "{} {}", s.sum(), s.difference());
        for i in 0..14 {
            assert!((s.share[i] - want(i)).abs() <= 4.0 * s.error[i] + 1e-4, "part {i}: {} ± {} against {}", s.share[i], s.error[i], want(i));
        }
    }

    #[test]
    fn the_right_order_beats_a_random_one_and_the_steps_are_right() {
        let b = game(12, |k| k.iter().enumerate().map(|(i, k)| if *k { 0.5f32.powi(i as i32) } else { 0.0 }).sum());
        let w = b.weigh(0, Measure::Score, 8, 1, &|_| {}).unwrap();
        let o = Weights::order(&w.share);
        assert_eq!(o, (0..12).collect::<Vec<_>>());
        let t = b.curves(&[o], 0, Measure::Score, 6, 3, &|_| {}).unwrap();
        assert!(t.given[0].removed_area < t.random.removed_area - t.removed_spread);
        assert!(t.given[0].added_area > t.random.added_area + t.added_spread);
        assert_eq!((t.steps[0], *t.steps.last().unwrap()), (0, 12));
        assert!((t.given[0].removed[0] - w.full).abs() < 1e-6 && (t.given[0].removed[12] - w.empty).abs() < 1e-6);
        // The value moves by more than 0.5 as soon as part 0 is gone, or at a noise of 0.5.
        let l = b.shake(false, 1.0, 12, 5, 0, Measure::Score, 2, &|_| {}).unwrap();
        assert!(l[0].changed == 0.0 && l.last().unwrap().changed == 1.0 && l.len() == 13);
        let (least, _) = b.least_noise(2.0, 3, 0, 1, &|_| {}).unwrap().unwrap();
        assert!((least - 0.5).abs() < 0.01, "{least}");
    }

    #[test]
    fn a_change_that_needs_many_parts_is_found_and_nothing_is_wasted() {
        // Turns once three of the parts 5, 9, 11 and 20 are gone.
        let b = game(30, |k| [5usize, 9, 11, 20].iter().filter(|i| k[**i]).count() as f32 / 4.0);
        let mut share = vec![0.0; 30];
        [5usize, 9, 11, 20, 3].iter().for_each(|i| share[*i] = 0.25);
        let f = b.flip(&share, 0, &|_| {}).unwrap().unwrap();
        assert!(f.parts.len() == 3 && f.smallest, "{f:?}");
        assert!(game(4, |_| 1.0).flip(&[0.0; 4], 0, &|_| {}).unwrap().is_none());
    }

    #[test]
    fn leaving_a_layer_out_ends_with_the_call() {
        assert!(!skipped(2));
        skipping(2, || {
            assert!(skipped(2) && !skipped(1));
            skipping(1, || assert!(skipped(1)));
            assert!(skipped(2));
        });
        assert!(!skipped(2));
    }
}
