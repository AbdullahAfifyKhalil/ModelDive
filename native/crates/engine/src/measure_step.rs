//! Learning, measured on the open model: a few steps of plain gradient descent on one sentence.
//! The weights themselves are never written. A step changes a matrix W by −η·Gᵀ·X, where X is
//! what went into the matrix and G the gradient of the loss at what came out of it, so the change
//! is kept as those two thin matrices beside W and is gone when they are dropped.

use std::sync::Arc;

use modeldive_analysis::linalg::sgemm;
use modeldive_core::{bail, Result};

use crate::linear::Linear;
use crate::measure2::read_row;
use crate::model::Model;
use crate::train::engine_grad::supported;
use crate::train::llm::{self, Role, ROLES};
use crate::train::tape::{Id, Tape};

/// Which matrices may change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Parts {
    #[default]
    All,
    Attention,
    FeedForward,
    /// The matrices of one layer.
    Layer(usize),
}

impl Parts {
    fn has(self, layer: usize, role: Role) -> bool {
        let attention = matches!(role, Role::Q | Role::K | Role::V | Role::O);
        match self {
            Parts::All => true,
            Parts::Attention => attention,
            Parts::FeedForward => !attention,
            Parts::Layer(l) => l == layer,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Plan {
    pub steps: usize,
    /// The greatest length of a step, as a share of the length of all the weights that may change.
    pub size: f32,
    /// The greatest share of the loss a step may aim to take away by the slope alone. In a large
    /// model the slope is so steep that a step of a fixed length would promise many times the
    /// whole loss, far outside the small neighbourhood in which the slope says anything.
    pub reach: f32,
    pub parts: Parts,
}

/// How often a step is halved before the lesson gives up.
const HALVINGS: usize = 12;

/// How far one matrix moved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moved {
    pub layer: usize,
    pub role: Role,
    /// ‖ΔW‖ / ‖W‖ after the last step.
    pub change: f64,
    /// ‖gradient‖ before the first step.
    pub gradient: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Lesson {
    /// Mean loss (nats per token) before, and after each step.
    pub losses: Vec<f32>,
    /// Surprise of every token before and after, in nats.
    pub before: Vec<f32>,
    pub after: Vec<f32>,
    /// The mean loss of each other text, before and after.
    pub others: Vec<(f32, f32)>,
    pub moved: Vec<Moved>,
    /// Loss after a first step of the same length in a random direction: the control.
    pub random: f32,
    /// How far the loss should fall in the first step by the slope alone.
    pub promised: f64,
    /// The learning rate of the first step.
    pub rate: f64,
    /// The length of the first step as a share of the length of the weights.
    pub size: f64,
    /// How many times a step was halved because the loss did not fall with it, over all steps.
    pub halved: usize,
}

/// The change one step makes to one matrix.
struct Change {
    layer: usize,
    role: Role,
    rows: usize,
    input: usize,
    output: usize,
    /// What went in, turned (`input × rows`), and the scaled gradient (`rows × output`).
    x: Arc<Vec<f32>>,
    g: Arc<Vec<f32>>,
}

struct Tap {
    layer: usize,
    role: Role,
    x: Id,
    leaf: Id,
}

/// Logits of every place but the last, with the changes made so far.
fn forward<'a>(tape: &mut Tape<'a>, model: &'a Model, ids: &[u32], changes: &[Change], mut taps: Option<(Parts, &mut Vec<Tap>)>) -> Option<Id> {
    let t = ids.len() - 1;
    let rows = tape.input(llm::embed_rows(model, &ids[..t]), &[t, model.hidden]);
    llm::forward_all(tape, model, rows, t, &mut |tape: &mut Tape<'a>, layer, role, x, w: &'a Linear| {
        let mut y = tape.frozen(x, w);
        for c in changes.iter().filter(|c| c.layer == layer && c.role == role) {
            let xt = tape.shared(c.x.clone(), &[c.input, c.rows], false, None);
            let g = tape.shared(c.g.clone(), &[c.rows, c.output], false, None);
            let m = tape.matmul(x, xt);
            let d = tape.matmul(m, g);
            y = tape.add(y, d);
        }
        if let Some((parts, taps)) = taps.as_mut() {
            if parts.has(layer, role) {
                let shape = tape.shape(y).to_vec();
                let leaf = tape.var(vec![0.0; shape.iter().product()], &shape);
                y = tape.add(y, leaf);
                taps.push(Tap { layer, role, x, leaf });
            }
        }
        y
    })
}

fn surprises(logits: &[f32], ids: &[u32], v: usize) -> Vec<f32> {
    logits.chunks_exact(v).zip(&ids[1..]).map(|(row, id)| read_row(row, *id, 0).nats).collect()
}

fn mean(v: &[f32]) -> f32 {
    (v.iter().map(|x| f64::from(*x)).sum::<f64>() / v.len().max(1) as f64) as f32
}

/// A normally distributed number (Box and Muller) from a xorshift generator.
fn normal(state: &mut u64) -> f32 {
    let mut u = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (a, b) = (u().max(1e-300), u());
    ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
}

/// The length ‖W‖ of a matrix.
fn length(w: &Linear) -> f64 {
    let step = 64;
    let (mut buf, mut scratch, mut sum) = (vec![0f32; step * w.cols], Vec::new(), 0f64);
    for r in (0..w.rows).step_by(step) {
        let n = step.min(w.rows - r);
        w.rows_into(r, n, &mut scratch, &mut buf);
        sum += buf[..n * w.cols].iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
    }
    sum.sqrt()
}

/// ‖Σ Gᵀ·X‖ over the changes of one matrix, from small tables of inner products.
fn change_length(c: &[&Change]) -> f64 {
    let gram = |a: &[f32], b: &[f32], ra: usize, rb: usize, w: usize, turned: bool| {
        let mut out = vec![0f32; ra * rb];
        // Inputs are kept turned (w × rows), gradients as they are (rows × w).
        sgemm(turned, !turned, ra, rb, w, 1.0, a, b, 0.0, &mut out);
        out
    };
    let mut sum = 0f64;
    for a in c {
        for b in c {
            let gg = gram(&a.g, &b.g, a.rows, b.rows, a.output, false);
            let xx = gram(&a.x, &b.x, a.rows, b.rows, a.input, true);
            sum += gg.iter().zip(&xx).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
        }
    }
    sum.max(0.0).sqrt()
}

/// Teach the model `ids` and measure what happened, to it and to `others`. None for a model whose
/// layers the gradient does not cover.
pub fn learn(model: &Model, ids: &[u32], others: &[Vec<u32>], plan: Plan, progress: &dyn Fn(f64)) -> Result<Option<Lesson>> {
    if !supported(model) {
        return Ok(None);
    }
    if ids.len() < 3 {
        bail!("The sentence is too short to learn from: it needs at least three tokens");
    }
    let v = model.vocab;
    let targets: Vec<i64> = ids[1..].iter().map(|i| i64::from(*i)).collect();
    let mut out = Lesson::default();
    let judge = |changes: &[Change], ids: &[u32]| -> Option<Vec<f32>> {
        if ids.len() < 2 {
            return Some(Vec::new());
        }
        let mut tape = Tape::no_grad();
        let l = forward(&mut tape, model, ids, changes, None)?;
        Some(surprises(tape.value(l), ids, v))
    };
    let Some(first) = others.iter().map(|o| judge(&[], o).map(|s| mean(&s))).collect::<Option<Vec<f32>>>() else { return Ok(None) };
    let mut changes: Vec<Change> = Vec::new();
    let mut lengths: Vec<((usize, Role), f64)> = Vec::new();
    let mut longest = 0f64;
    // The surprises after the last step kept, and how many were.
    let (mut after, mut taken) = (Vec::new(), 0usize);
    let mut slopes: Vec<((usize, Role), f64)> = Vec::new();
    for k in 0..plan.steps.max(1) {
        crate::stop::check()?;
        progress(k as f64 / (plan.steps + 1) as f64);
        let mut tape = Tape::new();
        let mut taps = Vec::new();
        let Some(l) = forward(&mut tape, model, ids, &changes, Some((plan.parts, &mut taps))) else { return Ok(None) };
        let now = surprises(tape.value(l), ids, v);
        out.losses.push(mean(&now));
        if k == 0 {
            out.before = now;
        }
        let loss = tape.cross_entropy(l, &targets);
        let mut grads = tape.backward(loss);
        let mut new: Vec<Change> = Vec::new();
        for tap in &taps {
            let Some(g) = grads.take(tap.leaf) else { continue };
            let (rows, input) = { let s = tape.shape(tap.x); (s[..s.len() - 1].iter().product::<usize>(), s[s.len() - 1]) };
            let x = tape.value(tap.x);
            let mut turned = vec![0f32; x.len()];
            for r in 0..rows {
                for c in 0..input {
                    turned[c * rows + r] = x[r * input + c];
                }
            }
            new.push(Change { layer: tap.layer, role: tap.role, rows, input, output: g.len() / rows, x: Arc::new(turned), g: Arc::new(g) });
        }
        if new.is_empty() {
            bail!("Nothing in the chosen part of the model can learn");
        }
        let own: Vec<((usize, Role), f64)> = new.iter().map(|c| ((c.layer, c.role), change_length(&[c]))).collect();
        let whole = |v: &[((usize, Role), f64)]| v.iter().map(|x| x.1 * x.1).sum::<f64>();
        let slope = whole(&own);
        if k == 0 {
            slopes = own;
            lengths = new.iter().filter_map(|c| Some(((c.layer, c.role), length(llm::linear_of(model, c.layer, c.role)?)))).collect();
            if slope <= 0.0 || !slope.is_finite() {
                bail!("The gradient is zero here, so there is nothing to learn from this sentence");
            }
            longest = f64::from(plan.size) * (whole(&lengths) / slope).sqrt();
        }
        if slope <= 0.0 || !slope.is_finite() {
            break;
        }
        // No longer than asked for, and no longer than the slope can be trusted.
        let loss_now = f64::from(out.losses[k]);
        let mut rate = longest.min(f64::from(plan.reach) * loss_now / slope);
        let scaled = |c: &Change, by: f64| Change { g: Arc::new(c.g.iter().map(|g| (-by * f64::from(*g)) as f32).collect()), x: c.x.clone(), ..*c };
        // The slope only holds close by: a step after which the loss did not fall is taken back
        // and tried again at half the length.
        let kept = changes.len();
        let mut fell = None;
        for t in 0..=HALVINGS {
            crate::stop::check()?;
            changes.extend(new.iter().map(|c| scaled(c, rate)));
            let Some(s) = judge(&changes, ids) else { return Ok(None) };
            if mean(&s) < out.losses[k] {
                fell = Some(s);
                break;
            }
            changes.truncate(kept);
            if t < HALVINGS {
                rate /= 2.0;
                out.halved += 1;
            }
        }
        if k == 0 {
            out.promised = rate * slope;
            out.rate = rate;
            out.size = rate * slope.sqrt() / whole(&lengths).sqrt().max(1e-30);
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            let astray: Vec<Change> = new.iter().map(|c| {
                let c = scaled(c, rate);
                let noise: Vec<f32> = c.g.iter().map(|_| normal(&mut rng)).collect();
                let mut r = Change { g: Arc::new(noise), x: c.x.clone(), ..c };
                let k = (change_length(&[&c]) / change_length(&[&r]).max(1e-30)) as f32;
                r.g = Arc::new(r.g.iter().map(|g| g * k).collect());
                r
            }).collect();
            let Some(s) = judge(&astray, ids) else { return Ok(None) };
            out.random = mean(&s);
        }
        match fell {
            Some(s) => (after, taken) = (s, taken + 1),
            // Nothing this way lowers the loss any more: the lesson ends here.
            None => break,
        }
    }
    // The loss after the last step taken; a lesson without one ends where it began.
    if changes.is_empty() {
        after = out.before.clone();
    }
    if out.losses.len() <= taken.max(1) {
        out.losses.push(mean(&after));
    }
    out.after = after;
    for (o, b) in others.iter().zip(first) {
        crate::stop::check()?;
        out.others.push((b, judge(&changes, o).map_or(f32::NAN, |s| mean(&s))));
    }
    for ((layer, role), w) in lengths {
        let own: Vec<&Change> = changes.iter().filter(|c| c.layer == layer && c.role == role).collect();
        let gradient = slopes.iter().find(|s| s.0 == (layer, role)).map_or(0.0, |s| s.1);
        out.moved.push(Moved { layer, role, change: change_length(&own) / w.max(1e-30), gradient });
    }
    out.moved.sort_by_key(|m| (m.layer, ROLES.iter().position(|r| *r == m.role)));
    progress(1.0);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect;
    use crate::model::FeedForward;

    fn tiny() -> Model {
        crate::tiny::dense()
    }

    fn matrix(m: &mut Model, layer: usize, role: Role) -> &mut Linear {
        let b = &mut m.blocks[layer];
        let FeedForward::Dense(e) = &mut b.feed_forward else { unreachable!() };
        match role {
            Role::Q => &mut b.attention.q,
            Role::K => &mut b.attention.k,
            Role::V => &mut b.attention.v,
            Role::O => &mut b.attention.o,
            Role::Gate => e.gate.as_mut().unwrap(),
            Role::Up => &mut e.up,
            Role::Down => &mut e.down,
        }
    }

    #[test]
    fn a_small_step_falls_as_the_slope_says_and_the_model_is_untouched() {
        let m = tiny();
        let ids: Vec<u32> = (0..14).map(|i| (i * 11 + 2) % 40).collect();
        let plain = mean(&inspect::perplexity(&m, &ids, 1024).unwrap().losses);
        let r = learn(&m, &ids, std::slice::from_ref(&ids), Plan { steps: 1, size: 1e-4, reach: 1.0, parts: Parts::All }, &|_| {}).unwrap().unwrap();
        // The loss before is the plain model's own, by another path.
        assert!((r.losses[0] - plain).abs() < 1e-3, "{} {plain}", r.losses[0]);
        let fell = f64::from(r.losses[0] - r.losses[1]);
        assert!(fell > 0.0 && (fell - r.promised).abs() < 0.2 * r.promised + 2e-5, "{fell} {}", r.promised);
        assert!((r.others[0].1 - r.losses[1]).abs() < 1e-5);
        // A random step of the same length does far less than the slope does.
        assert!(f64::from((r.random - r.losses[0]).abs()) < 0.5 * fell, "{} {:?}", r.random, r.losses);
        // Every matrix moved, and together by the length asked for.
        assert_eq!(r.moved.len(), m.layers() * 7);
        assert_eq!(mean(&inspect::perplexity(&m, &ids, 1024).unwrap().losses), plain);
    }

    #[test]
    fn a_step_far_too_long_is_shortened_until_the_loss_falls() {
        let m = tiny();
        let ids: Vec<u32> = (0..14).map(|i| (i * 11 + 2) % 40).collect();
        // Many times the length of the weights, and nothing put in the slope to hold it back.
        let wild: Vec<Lesson> = [1.0, 5.0, 50.0, 500.0].into_iter().map(|size| learn(&m, &ids, &[], Plan { steps: 30, size, reach: 1e9, parts: Parts::All }, &|_| {}).unwrap().unwrap()).collect();
        assert!(wild.iter().any(|w| w.halved > 0), "{:?}", wild.iter().map(|w| &w.losses).collect::<Vec<_>>());
        for w in &wild {
            // Every step kept lowered the loss; only a lesson that took none may stand still.
            assert!(w.losses.windows(2).all(|p| p[1] < p[0]) || (w.losses.len() == 2 && w.losses[0] == w.losses[1]), "{:?}", w.losses);
        }
        // Trusting the slope for part of the loss only, the first step promises no more than that.
        let held = learn(&m, &ids, &[], Plan { steps: 3, size: 50.0, reach: 0.2, parts: Parts::All }, &|_| {}).unwrap().unwrap();
        assert!(held.promised <= 0.2 * f64::from(held.losses[0]) * 1.0001, "{} {:?}", held.promised, held.losses);
        assert!(held.losses.windows(2).all(|w| w[1] < w[0]), "{:?}", held.losses);
        // What it says of its length is the length it had.
        assert!(held.size > 0.0 && held.size < 50.0);
        // A longer reach learns more.
        let far = learn(&m, &ids, &[], Plan { steps: 1, size: 50.0, reach: 0.4, parts: Parts::All }, &|_| {}).unwrap().unwrap();
        assert!(far.halved > 0 || far.losses[1] < held.losses[1], "{:?} {:?}", far.losses, held.losses);
    }

    #[test]
    fn it_is_the_step_a_model_with_rewritten_weights_would_take() {
        let m = tiny();
        let ids: Vec<u32> = (0..12).map(|i| (i * 7 + 5) % 40).collect();
        let plan = Plan { steps: 1, size: 0.02, reach: 1.0, parts: Parts::Layer(0) };
        let r = learn(&m, &ids, &[], plan, &|_| {}).unwrap().unwrap();
        assert!(r.moved.iter().all(|x| x.layer == 0));
        // The gradient of one matrix by nudging its numbers, and the step written into the weights.
        let mut other = tiny();
        let mut whole = 0f64;
        let mut deltas = Vec::new();
        for x in &r.moved {
            let (rows, cols) = { let w = matrix(&mut other, 0, x.role); (w.rows, w.cols) };
            let mut w = vec![0f32; rows * cols];
            matrix(&mut other, 0, x.role).rows_into(0, rows, &mut Vec::new(), &mut w);
            // Taken again on the tape, with W itself a variable of a plain linear layer.
            let g = by_hand(&m, &ids, x.role);
            assert!((g.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt() - x.gradient).abs() < 1e-3 * x.gradient.max(1e-3));
            whole += g.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
            deltas.push((x.role, w, g));
        }
        assert!((r.promised - r.rate * whole).abs() < 1e-3 * r.promised);
        for (role, w, g) in deltas {
            matrix(&mut other, 0, role).set_f32(w.iter().zip(&g).map(|(w, g)| w - (r.rate as f32) * g).collect());
        }
        let real = mean(&inspect::perplexity(&other, &ids, 1024).unwrap().losses);
        assert!((real - r.losses[1]).abs() < 1e-3, "{real} {:?}", r.losses);
    }

    /// dLoss/dW of one matrix of layer 0, with W on the tape as an ordinary variable.
    fn by_hand(m: &Model, ids: &[u32], which: Role) -> Vec<f32> {
        let mut tape = Tape::new();
        let t = ids.len() - 1;
        let rows = tape.input(llm::embed_rows(m, &ids[..t]), &[t, m.hidden]);
        let mut own = None;
        let l = llm::forward_all(&mut tape, m, rows, t, &mut |tape, layer, role, x, w| {
            if layer != 0 || role != which {
                return tape.frozen(x, w);
            }
            let mut data = vec![0f32; w.rows * w.cols];
            w.rows_into(0, w.rows, &mut Vec::new(), &mut data);
            let v = tape.var(data, &[w.rows, w.cols]);
            own = Some(v);
            let b = w.bias.as_ref().map(|b| tape.input(b.clone(), &[b.len()]));
            tape.linear(x, v, b)
        })
        .unwrap();
        let targets: Vec<i64> = ids[1..].iter().map(|i| i64::from(*i)).collect();
        let loss = tape.cross_entropy(l, &targets);
        tape.backward(loss).take(own.unwrap()).unwrap()
    }
}
