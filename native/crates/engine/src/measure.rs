//! Measurements behind the "look inside" pages that need several runs of the model: what removing
//! a part really does to an answer, how sure every layer is of the final answer, how a steered
//! text leans and how fluent it stays, and what an expert is worth.

use modeldive_core::Result;

use crate::inspect::{self, Flow, Probe, Sampling, Session};
use crate::interp::Part;
use crate::model::{softmax_vec, Controls, Model, Record};

fn logits_at(model: &Model, ids: &[u32], c: &Controls, pos: usize) -> Result<Vec<f32>> {
    let l = model.forward(ids, &mut model.new_cache(), c, Record::default(), &mut Default::default())?;
    Ok(l[pos * model.vocab..(pos + 1) * model.vocab].to_vec())
}

/// The score a page explains: the logit of `a`, less the logit of `b` when there is one.
fn score(logits: &[f32], a: u32, b: Option<u32>) -> f32 {
    logits[a as usize] - b.map_or(0.0, |b| logits[b as usize])
}

/// `base` with one part of the model switched off (None for parts that cannot be).
pub fn without(base: &Controls, part: Part) -> Option<Controls> {
    let mut c = base.clone();
    match part {
        Part::Head(l, h) => c.silenced_heads.push((l, h)),
        Part::Attn(l) => c.silenced_attention.push(l),
        Part::Mlp(l) => c.silenced_feed_forward.push(l),
        Part::Embed | Part::Constant => return None,
    }
    Some(c)
}

/// How far the score really falls when each part is removed and the model runs again without it
/// (score with everything − score without the part). Later layers see the gap and may make up
/// for it, which is why this differs from the part's direct push.
#[allow(clippy::too_many_arguments)]
pub fn removal(model: &Model, ids: &[u32], base: &Controls, pos: usize, a: u32, b: Option<u32>, parts: &[Part], progress: &dyn Fn(f64)) -> Result<Vec<(Part, f32)>> {
    let whole = score(&logits_at(model, ids, base, pos)?, a, b);
    let mut out = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        progress(i as f64 / parts.len().max(1) as f64);
        if let Some(c) = without(base, *p) {
            out.push((*p, whole - score(&logits_at(model, ids, &c, pos)?, a, b)));
        }
    }
    Ok(out)
}

/// How one layer's guess at one position stands beside the model's final answer there.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LensCell {
    /// Chance this layer gives the token the model ends up choosing.
    pub answer: f32,
    /// That token's place in this layer's order, from 1.
    pub rank: u32,
    /// How far this layer's distribution is from the final one, KL(final ‖ layer) in bits.
    pub gap: f32,
    /// This layer's own doubt, in bits.
    pub entropy: f32,
}

/// `LensCell` for every state (embedding first) and every position in `shown`. When `watch` is
/// given its chance and rank are read instead of the final answer's.
pub fn lens_cells(model: &Model, states: &[Vec<f32>], shown: &[usize], watch: Option<u32>) -> Vec<Vec<LensCell>> {
    let (d, v) = (model.hidden, model.vocab);
    let read = |st: &Vec<f32>| -> Vec<f32> {
        let rows: Vec<f32> = shown.iter().flat_map(|&p| st[p * d..(p + 1) * d].iter().copied()).collect();
        model.logits(&rows, shown.len())
    };
    let Some(last) = states.last() else { return Vec::new() };
    let fin = read(last);
    let answers: Vec<u32> = (0..shown.len()).map(|i| watch.unwrap_or_else(|| inspect::argmax(&fin[i * v..(i + 1) * v]))).collect();
    states
        .iter()
        .map(|st| {
            let l = read(st);
            (0..shown.len())
                .map(|i| {
                    let row = &l[i * v..(i + 1) * v];
                    let p = softmax_vec(row);
                    let mine = row[answers[i] as usize];
                    LensCell {
                        answer: p[answers[i] as usize],
                        rank: 1 + row.iter().filter(|x| **x > mine).count() as u32,
                        gap: (inspect::kl_divergence(&fin[i * v..(i + 1) * v], row) / std::f32::consts::LN_2).max(0.0),
                        entropy: inspect::entropy_bits(&p),
                    }
                })
                .collect()
        })
        .collect()
}

/// For each position, the first layer (0 = the embedding) from which the final answer stays on top
/// to the end.
pub fn settled(cells: &[Vec<LensCell>]) -> Vec<usize> {
    let n = cells.first().map_or(0, Vec::len);
    (0..n).map(|i| cells.iter().rposition(|row| row[i].rank != 1).map_or(0, |l| l + 1)).collect()
}

/// One text written while a direction was added at a layer.
#[derive(Debug, Clone, Default)]
pub struct Steered {
    pub tokens: Vec<u32>,
    /// Which way the text itself leans, read by the unsteered model: the mean of its states at the
    /// layer along the direction, where the "towards" example is +1 and the "away" example −1.
    pub leans: f32,
    /// How natural the unsteered model finds the text (perplexity; lower is more natural).
    pub perplexity: f32,
}

/// Where the two example texts lie along their own difference, to read other texts against:
/// the unit direction, the midpoint and half the distance.
pub struct Scale {
    unit: Vec<f32>,
    middle: f32,
    half: f32,
}

fn mean_state(model: &Model, ids: &[u32], layer: usize, from: usize) -> Result<Vec<f32>> {
    let d = model.hidden;
    let p = inspect::probe(model, ids, &Controls::default(), Record { states: true, ..Default::default() })?;
    let st = &p.states[layer + 1];
    let from = from.min(ids.len().saturating_sub(1));
    let n = (ids.len() - from).max(1) as f32;
    let mut m = vec![0f32; d];
    for row in st[from * d..ids.len() * d].chunks(d) {
        m.iter_mut().zip(row).for_each(|(a, b)| *a += b / n);
    }
    Ok(m)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Scale {
    /// Between the mean states of two groups of texts at one layer.
    pub fn between(a: &[f32], b: &[f32]) -> Scale {
        let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        let norm = dot(&diff, &diff).sqrt().max(1e-12);
        let unit: Vec<f32> = diff.iter().map(|x| x / norm).collect();
        let (pa, pb) = (dot(a, &unit), dot(b, &unit));
        Scale { unit, middle: (pa + pb) / 2.0, half: ((pa - pb) / 2.0).max(1e-12) }
    }
    pub fn new(model: &Model, layer: usize, towards: &[u32], away: &[u32]) -> Result<Scale> {
        // The first token is often a start mark whose state dwarfs the rest.
        let (a, b) = (mean_state(model, towards, layer, 1)?, mean_state(model, away, layer, 1)?);
        Ok(Scale::between(&a, &b))
    }
    /// Where the part of `ids` after `from` lies: +1 like the first example, −1 like the second.
    pub fn read(&self, model: &Model, layer: usize, ids: &[u32], from: usize) -> Result<f32> {
        Ok((dot(&mean_state(model, ids, layer, from)?, &self.unit) - self.middle) / self.half)
    }
}

/// Write `max` tokens after `prompt` with `direction` added at `layer`, and measure the text with
/// the plain model.
#[allow(clippy::too_many_arguments)]
pub fn steer(model: &Model, prompt: &[u32], layer: usize, direction: Option<&[f32]>, scale: &Scale, max: usize, stop: &[u32]) -> Result<Steered> {
    let mut s = Session::new(model);
    if let Some(v) = direction {
        s.controls = Controls { steering: vec![(layer, v.to_vec(), 1.0)], ..Default::default() };
    }
    let tokens: Vec<u32> = s.generate(prompt, &Sampling::greedy(), max, stop, |_| Flow::Continue)?.iter().map(|s| s.token).collect();
    let mut all = prompt.to_vec();
    all.extend_from_slice(&tokens);
    if tokens.is_empty() {
        return Ok(Steered { tokens, leans: 0.0, perplexity: f32::NAN });
    }
    let leans = scale.read(model, layer, &all, prompt.len())?;
    let losses = inspect::perplexity(model, &all, all.len())?.losses;
    // `losses[i]` belongs to token i + 1: only what was written counts.
    let own = &losses[prompt.len().saturating_sub(1).min(losses.len())..];
    let mean = own.iter().map(|l| f64::from(*l)).sum::<f64>() / own.len().max(1) as f64;
    Ok(Steered { tokens, leans, perplexity: mean.exp() as f32 })
}

/// A direction as long as `like` that points nowhere in particular (the control for steering).
pub fn random_direction(like: &[f32], seed: u64) -> Vec<f32> {
    let mut rng = inspect::Rng::new(seed);
    // Box–Muller: every direction is as likely as any other.
    let v: Vec<f32> = like.iter().map(|_| (-2.0 * rng.next_f32().max(1e-7).ln()).sqrt() * (std::f32::consts::TAU * rng.next_f32()).cos()).collect();
    let k = dot(like, like).sqrt() / dot(&v, &v).sqrt().max(1e-12);
    v.iter().map(|x| x * k).collect()
}

/// How the experts of one layer share the work over a text.
#[derive(Debug, Clone, Default)]
pub struct Load {
    pub layer: usize,
    /// Mean router weight of each expert.
    pub share: Vec<f32>,
    /// How evenly the work is spread: 1 when every expert gets the same, 1/experts when one does all.
    pub balance: f32,
    /// Experts that no token had among its strongest `top`.
    pub idle: usize,
    /// For each expert, the tokens (positions) that lean on it most, strongest first.
    pub best: Vec<Vec<(usize, f32)>>,
}

/// Read a routing record (positions × experts per layer) into loads; dense layers are left out.
pub fn loads(p: &Probe, experts: usize, top: usize, keep: usize) -> Vec<Load> {
    let n = p.positions();
    p.routing
        .iter()
        .enumerate()
        .filter(|(_, v)| experts > 0 && n > 0 && v.len() >= n * experts)
        .map(|(layer, v)| {
            let share: Vec<f32> = (0..experts).map(|e| (0..n).map(|i| v[i * experts + e]).sum::<f32>() / n as f32).collect();
            let total: f32 = share.iter().sum::<f32>().max(1e-12);
            let bits: f32 = share.iter().map(|s| s / total).filter(|s| *s > 0.0).map(|s| -s * s.ln()).sum();
            let mut used = vec![false; experts];
            for i in 0..n {
                let mut o: Vec<usize> = (0..experts).collect();
                o.sort_by(|a, b| v[i * experts + b].total_cmp(&v[i * experts + a]));
                o.iter().take(top.max(1)).filter(|e| v[i * experts + **e] > 0.0).for_each(|e| used[*e] = true);
            }
            let best = (0..experts)
                .map(|e| {
                    let mut o: Vec<(usize, f32)> = (0..n).map(|i| (i, v[i * experts + e])).filter(|x| x.1 > 0.0).collect();
                    o.sort_by(|a, b| b.1.total_cmp(&a.1));
                    o.truncate(keep);
                    o
                })
                .collect();
            Load { layer, balance: bits.exp() / experts as f32, idle: used.iter().filter(|u| !**u).count(), share, best }
        })
        .collect()
}

/// What each expert of a layer is worth to a text: the rise of the mean loss (nats per token)
/// when it is forbidden and its tokens go to others. Returns (loss with all, rise per expert).
pub fn expert_worth(model: &Model, ids: &[u32], layer: usize, progress: &dyn Fn(f64)) -> Result<(f32, Vec<f32>)> {
    let v = model.vocab;
    let loss = |c: &Controls| -> Result<f32> {
        let l = model.forward(ids, &mut model.new_cache(), c, Record::default(), &mut Default::default())?;
        let n = ids.len().saturating_sub(1);
        let sum: f64 = (0..n).map(|i| -f64::from(softmax_vec(&l[i * v..(i + 1) * v])[ids[i + 1] as usize].max(1e-30)).ln()).sum();
        Ok((sum / n.max(1) as f64) as f32)
    };
    let all = loss(&Controls::default())?;
    let mut out = Vec::with_capacity(model.experts);
    for e in 0..model.experts {
        progress(e as f64 / model.experts as f64);
        out.push(loss(&Controls { forbidden_experts: vec![(layer, e)], ..Default::default() })? - all);
    }
    Ok((all, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Model {
        let folder = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../studio/tests/fixtures/tiny_lm"));
        Model::load(modeldive_core::open(folder).unwrap().as_ref(), &|_, _| {}).unwrap()
    }

    #[test]
    fn the_last_layer_is_the_answer() {
        let m = tiny();
        let ids: Vec<u32> = (0..9).map(|i| i * 5 % 40).collect();
        let p = inspect::probe(&m, &ids, &Controls::default(), Record { states: true, ..Default::default() }).unwrap();
        let shown = [0usize, 4, 8];
        let cells = lens_cells(&m, &p.states, &shown, None);
        assert_eq!(cells.len(), m.layers() + 1);
        for (i, c) in cells.last().unwrap().iter().enumerate() {
            // The last row must be the model's own output, computed by the plain run.
            let probs = p.probabilities(shown[i], m.vocab);
            let best = inspect::top_k(&probs, 1)[0];
            assert!(c.rank == 1 && c.gap < 1e-4 && (c.answer - best.1).abs() < 1e-4, "{c:?}");
        }
        let s = settled(&cells);
        for (i, l) in s.iter().enumerate() {
            assert!(cells[*l..].iter().all(|r| r[i].rank == 1) && (*l == 0 || cells[*l - 1][i].rank != 1));
        }
    }

    #[test]
    fn removing_a_layer_is_what_a_run_without_it_gives() {
        let m = tiny();
        let ids: Vec<u32> = (0..7).collect();
        let r = removal(&m, &ids, &Controls::default(), 6, 3, Some(4), &[Part::Embed, Part::Attn(0)], &|_| {}).unwrap();
        assert_eq!(r.len(), 1);
        let run = |c: Controls| {
            let mut s = Session::new(&m);
            s.controls = c;
            let l = s.feed(&ids).unwrap();
            let l = &l[l.len() - m.vocab..];
            l[3] - l[4]
        };
        let want = run(Controls::default()) - run(Controls { silenced_attention: vec![0], ..Default::default() });
        assert!((r[0].1 - want).abs() < 1e-3, "{} {want}", r[0].1);
    }

    #[test]
    fn the_examples_mark_the_ends_of_the_scale() {
        let m = tiny();
        let (a, b): (Vec<u32>, Vec<u32>) = ((1..9).collect(), (20..30).collect());
        let s = Scale::new(&m, 0, &a, &b).unwrap();
        assert!((s.read(&m, 0, &a, 1).unwrap() - 1.0).abs() < 1e-3);
        assert!((s.read(&m, 0, &b, 1).unwrap() + 1.0).abs() < 1e-3);
        let like = vec![3.0, 4.0, 0.0, 0.0];
        let r = random_direction(&like, 7);
        assert!((dot(&r, &r).sqrt() - 5.0).abs() < 1e-3);
        // Without a direction the text is the plain one.
        let plain = steer(&m, &a, 0, None, &s, 6, &[]).unwrap();
        let mut session = Session::new(&m);
        let own: Vec<u32> = session.generate(&a, &Sampling::greedy(), 6, &[], |_| Flow::Continue).unwrap().iter().map(|s| s.token).collect();
        assert_eq!(plain.tokens, own);
        assert!(plain.perplexity >= 1.0);
    }

    #[test]
    fn an_even_load_is_balanced() {
        let p = |routing: Vec<f32>| Probe { ids: vec![0, 1], layers: 1, hidden: 1, states: vec![], attention: vec![], routing: vec![routing, vec![]], attention_out: vec![], feed_forward_out: vec![], logits: vec![], memory: vec![] };
        let even = loads(&p(vec![0.25; 8]), 4, 4, 2);
        assert!(even.len() == 1 && (even[0].balance - 1.0).abs() < 1e-6 && even[0].idle == 0);
        let one = loads(&p(vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), 4, 1, 2);
        assert!((one[0].balance - 0.25).abs() < 1e-6 && one[0].idle == 3);
        assert_eq!(one[0].best[1], vec![(0, 1.0), (1, 1.0)]);
    }
}
