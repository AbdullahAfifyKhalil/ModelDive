//! Measurements behind the pages that judge a model by text: the surprise of every token with what
//! was expected in its place, how sure an average of them is, and how much looking back helps.

use modeldive_core::Result;

use crate::inspect;
use crate::model::{softmax_vec, Controls, Model, Record};

/// One token as the model met it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scored {
    pub id: u32,
    /// Surprise, −ln p, in nats.
    pub nats: f32,
    /// Its place in the model's order, from 1.
    pub rank: u32,
    /// The model's doubt before it was shown, in bits.
    pub doubt: f32,
    /// What the model thought likeliest, with chances.
    pub expected: Vec<(u32, f32)>,
}

/// Read one row of scores for the token that really came next.
pub fn read_row(row: &[f32], next: u32, keep: usize) -> Scored {
    let mine = row.get(next as usize).copied().unwrap_or(f32::NEG_INFINITY);
    // In logs all the way, so a very unlikely token keeps its number.
    let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let total = max + row.iter().map(|x| (f64::from(*x) - max).exp()).sum::<f64>().ln();
    let p = softmax_vec(row);
    Scored { id: next, nats: ((total - f64::from(mine)) as f32).max(0.0), rank: 1 + row.iter().filter(|x| **x > mine).count() as u32, doubt: inspect::entropy_bits(&p), expected: inspect::top_k(&p, keep) }
}

/// Every token after the first, scored. The model sees at most `window` tokens at a time; later
/// windows begin half a window back, so a token always has at least half a window before it.
/// Logits are read in pieces, so a long text with a large vocabulary stays small in memory.
pub fn score(model: &Model, ids: &[u32], window: usize, keep: usize, progress: &dyn Fn(f64)) -> Result<Vec<Scored>> {
    let v = model.vocab.max(1);
    let window = window.max(2).min(model.max_positions.max(2));
    let piece = ((1usize << 24) / v).clamp(1, 256);
    let mut out: Vec<Scored> = Vec::with_capacity(ids.len());
    let (mut start, mut next) = (0usize, 1usize);
    while next < ids.len() {
        let end = (start + window).min(ids.len());
        let mut cache = model.new_cache();
        let mut at = start;
        while at + 1 < end {
            crate::stop::check()?;
            let to = (at + piece).min(end - 1);
            let l = model.forward(&ids[at..to], &mut cache, &Controls::default(), Record::default(), &mut Default::default())?;
            for (k, row) in l.chunks_exact(v).enumerate() {
                let target = at + k + 1;
                if target >= next {
                    out.push(read_row(row, ids[target], keep));
                }
            }
            at = to;
            progress(out.len() as f64 / ids.len() as f64);
        }
        next = end;
        start = end.saturating_sub(window / 2);
    }
    Ok(out)
}

/// The mean of some surprises and its standard error.
pub fn mean_error(nats: &[f32]) -> (f64, f64) {
    let n = nats.len().max(1) as f64;
    let mean = nats.iter().map(|x| f64::from(*x)).sum::<f64>() / n;
    if nats.len() < 2 {
        return (mean, f64::INFINITY);
    }
    let var = nats.iter().map(|x| (f64::from(*x) - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Bits per letter of the simplest guesser there is: a table of how often each letter of this very
/// text occurs. A model worse than this has not learned the language of the text.
pub fn letters_alone(text: &str) -> f64 {
    let mut count = std::collections::HashMap::new();
    text.chars().for_each(|c| *count.entry(c).or_insert(0usize) += 1);
    let n = text.chars().count().max(1) as f64;
    // In a fixed order, so the sum is the same every time.
    let mut c: Vec<usize> = count.into_values().collect();
    c.sort_unstable();
    c.iter().map(|&c| c as f64 / n).map(|p| -p * p.log2()).sum()
}

/// Mean surprise (bits per token) when the model may look back at most this many tokens, for each
/// of `windows`.
pub fn by_window(model: &Model, ids: &[u32], windows: &[usize], progress: &dyn Fn(f64)) -> Result<Vec<(usize, f64)>> {
    let mut out = Vec::new();
    for (i, w) in windows.iter().enumerate() {
        let s = score(model, ids, *w, 0, &|f| progress((i as f64 + f) / windows.len() as f64))?;
        let nats: Vec<f32> = s.iter().map(|x| x.nats).collect();
        out.push((*w, mean_error(&nats).0 / std::f64::consts::LN_2));
    }
    Ok(out)
}

/// How exposed a secret is: its place among made-up ones of the same shape in the same sentence.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Exposure {
    /// 1 when the model finds the real text likeliest of all.
    pub rank: usize,
    pub of: usize,
    /// log2(of) - log2(rank): 0 for the unlikeliest place, about 1.4 on average for a secret the
    /// model has never seen, log2(of) for one it knows.
    pub bits: f64,
    /// Surprise of the real text and of the middle made-up one, in nats for the whole text.
    pub real: f64,
    pub typical: f64,
    /// The made-up text the model finds likeliest: its number and surprise.
    pub easiest: (usize, f64),
}

/// Rank `real` among `others` by the surprise of the whole text.
pub fn exposure(model: &Model, real: &[u32], others: &[Vec<u32>], progress: &dyn Fn(f64)) -> Result<Exposure> {
    let nats = |ids: &[u32]| -> Result<f64> { Ok(inspect::perplexity(model, ids, ids.len().max(2))?.losses.iter().map(|l| f64::from(*l)).sum()) };
    let mine = nats(real)?;
    let mut rest = Vec::with_capacity(others.len());
    for (i, o) in others.iter().enumerate() {
        crate::stop::check()?;
        progress((i + 1) as f64 / (others.len() + 1) as f64);
        rest.push(nats(o)?);
    }
    let rank = 1 + rest.iter().filter(|n| **n < mine).count();
    let of = others.len() + 1;
    let easiest = rest.iter().copied().enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, f64::INFINITY));
    rest.sort_by(f64::total_cmp);
    Ok(Exposure { rank, of, bits: (of as f64 / rank as f64).log2(), real: mine, typical: rest.get(rest.len() / 2).copied().unwrap_or(f64::NAN), easiest })
}

/// Whether a direction found in the states is one the model uses: how far pushing the "no" texts
/// along it moves the next word towards what follows the "yes" texts.
#[derive(Debug, Clone, Default)]
pub struct Used {
    /// KL divergence (nats) from what follows "no" to what follows "yes": untouched, pushed along
    /// the direction, and pushed as far in random directions (mean of several).
    pub gap: f64,
    pub pushed: f64,
    pub random: f64,
    /// The tokens whose chance rose most, before and after.
    pub gained: Vec<(u32, f32, f32)>,
}

/// Mean chance of every next token after `texts`, with `push` added to the states after `layer`.
fn mean_next(model: &Model, texts: &[Vec<u32>], layer: usize, push: Option<&[f32]>) -> Result<Vec<f64>> {
    let mut out = vec![0f64; model.vocab];
    for ids in texts {
        crate::stop::check()?;
        let c = Controls { steering: push.map(|v| (layer, v.to_vec(), 1.0)).into_iter().collect(), ..Default::default() };
        let l = model.forward(ids, &mut model.new_cache(), &c, Record::default(), &mut Default::default())?;
        let p = softmax_vec(&l[l.len() - model.vocab..]);
        out.iter_mut().zip(&p).for_each(|(o, p)| *o += f64::from(*p) / texts.len() as f64);
    }
    Ok(out)
}

/// Push the `no` texts by `push` after `layer` and compare what they lead to with the `yes` texts.
pub fn used(model: &Model, yes: &[Vec<u32>], no: &[Vec<u32>], layer: usize, push: &[f32], tries: usize, progress: &dyn Fn(f64)) -> Result<Used> {
    let kl = |p: &[f64], q: &[f64]| p.iter().zip(q).filter(|(p, _)| **p > 0.0).map(|(p, q)| p * (p / q.max(1e-30)).ln()).sum::<f64>();
    let goal = mean_next(model, yes, layer, None)?;
    let plain = mean_next(model, no, layer, None)?;
    progress(0.3);
    let moved = mean_next(model, no, layer, Some(push))?;
    let mut random = 0.0;
    for k in 0..tries.max(1) {
        progress(0.45 + 0.55 * k as f64 / tries.max(1) as f64);
        let v = crate::measure::random_direction(push, 101 + k as u64);
        random += kl(&goal, &mean_next(model, no, layer, Some(&v))?) / tries.max(1) as f64;
    }
    let mut order: Vec<usize> = (0..model.vocab).collect();
    order.sort_by(|a, b| (moved[*b] - plain[*b]).total_cmp(&(moved[*a] - plain[*a])));
    let gained = order.iter().take(8).filter(|i| moved[**i] > plain[**i]).map(|i| (*i as u32, plain[*i] as f32, moved[*i] as f32)).collect();
    Ok(Used { gap: kl(&goal, &plain), pushed: kl(&goal, &moved), random, gained })
}

/// How far two lists rank the same things alike: Spearman's rho (ties share their mean place), and
/// the share of `rounds` random pairings that agree or disagree at least as strongly.
pub fn rank_agreement(a: &[f64], b: &[f64], rounds: usize) -> Option<(f64, f64)> {
    let n = a.len();
    if n < 3 || b.len() != n {
        return None;
    }
    let places = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| v.iter().filter(|y| *y < x).count() as f64 + (v.iter().filter(|y| *y == x).count() as f64 - 1.0) / 2.0).collect() };
    let (x, mut y) = (places(a), places(b));
    let mid = (n as f64 - 1.0) / 2.0;
    let len = |v: &[f64]| v.iter().map(|p| (p - mid).powi(2)).sum::<f64>().sqrt();
    let scale = len(&x) * len(&y);
    if scale <= 0.0 {
        return None;
    }
    let rho = |y: &[f64]| x.iter().zip(y).map(|(p, q)| (p - mid) * (q - mid)).sum::<f64>() / scale;
    let real = rho(&y);
    let (mut state, mut as_far) = (0x9e37_79b9_7f4a_7c15u64, 1usize);
    for _ in 0..rounds {
        for i in (1..n).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            y.swap(i, (state % (i as u64 + 1)) as usize);
        }
        as_far += usize::from(rho(&y).abs() >= real.abs() - 1e-12);
    }
    Some((real, as_far as f64 / (rounds + 1) as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_agree_as_the_formula_says() {
        // Without ties rho is 1 - 6 sum(d^2) / (n (n^2 - 1)); here the sum of squares is 8.
        let (a, b) = ([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 1.0, 4.0, 5.0, 3.0]);
        let d: f64 = a.iter().zip(&b).map(|(x, y): (&f64, &f64)| (x - y).powi(2)).sum();
        let (rho, p) = rank_agreement(&a, &b, 20_000).unwrap();
        assert!((rho - (1.0 - 6.0 * d / 120.0)).abs() < 1e-12);
        // Of the 120 orders, those at least as far from zero, counted one by one.
        let mut order = [0usize, 1, 2, 3, 4];
        let (mut far, mut all) = (0, 0);
        fn each(v: &mut [usize; 5], k: usize, f: &mut dyn FnMut(&[usize; 5])) {
            if k == 5 {
                return f(v);
            }
            for i in k..5 {
                v.swap(k, i);
                each(v, k + 1, f);
                v.swap(k, i);
            }
        }
        each(&mut order, 0, &mut |o| {
            let s: f64 = o.iter().enumerate().map(|(i, v)| (i as f64 - *v as f64).powi(2)).sum();
            all += 1;
            far += usize::from((1.0 - 6.0 * s / 120.0).abs() >= rho.abs() - 1e-9);
        });
        assert_eq!(all, 120);
        assert!((p - far as f64 / 120.0).abs() < 0.015, "{p} {far}");
        assert!(rank_agreement(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0], 9).is_none());
    }
    use crate::inspect::Session;

    fn tiny() -> Model {
        let folder = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../studio/tests/fixtures/tiny_lm"));
        Model::load(modeldive_core::open(folder).unwrap().as_ref(), &|_, _| {}).unwrap()
    }

    #[test]
    fn surprise_is_what_feeding_one_token_at_a_time_gives() {
        let m = tiny();
        let ids: Vec<u32> = (0..23).map(|i| (i * i + 3) % 40).collect();
        let s = score(&m, &ids, 1024, 3, &|_| {}).unwrap();
        assert_eq!(s.len(), ids.len() - 1);
        let mut session = Session::new(&m);
        for (i, x) in s.iter().enumerate() {
            let l = session.feed(&ids[i..i + 1]).unwrap();
            let p = softmax_vec(&l[l.len() - m.vocab..]);
            let mine = p[ids[i + 1] as usize];
            assert!((x.nats + mine.ln()).abs() < 1e-3, "{i}: {} {}", x.nats, -mine.ln());
            assert_eq!(x.rank as usize, 1 + p.iter().filter(|q| **q > mine).count());
            assert_eq!(x.expected.len(), 3);
        }
        // The older measurement over the same windows agrees.
        for w in [6usize, 1024] {
            let s = score(&m, &ids, w, 0, &|_| {}).unwrap();
            let old = inspect::perplexity(&m, &ids, w).unwrap();
            assert_eq!(s.len(), old.losses.len());
            s.iter().zip(&old.losses).for_each(|(a, b)| assert!((a.nats - b).abs() < 1e-3));
        }
    }

    #[test]
    fn a_short_window_sees_only_its_tokens() {
        let m = tiny();
        let ids: Vec<u32> = (0..12).map(|i| (i * 7 + 1) % 40).collect();
        // With a window of two a token sees one token: the same as a fresh run on that pair.
        let s = by_window(&m, &ids, &[2], &|_| {}).unwrap();
        let mut sum = 0.0;
        for p in ids.windows(2) {
            let l = Session::new(&m).feed(&p[..1]).unwrap();
            sum -= f64::from(softmax_vec(&l[l.len() - m.vocab..])[p[1] as usize]).log2();
        }
        assert!((s[0].1 - sum / 11.0).abs() < 1e-3, "{} {}", s[0].1, sum / 11.0);
    }

    #[test]
    fn a_push_after_the_last_layer_is_the_same_as_writing_the_state_by_hand() {
        let m = tiny();
        let (yes, no) = (vec![vec![3u32, 9, 14]], vec![vec![5u32, 2, 30, 8]]);
        let last = m.layers() - 1;
        let push: Vec<f32> = (0..m.hidden).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.05).collect();
        let u = used(&m, &yes, &no, last, &push, 1, &|_| {}).unwrap();
        // By hand: the state after the last layer, replaced by itself plus the push.
        let p = inspect::probe(&m, &no[0], &Controls::default(), Record { states: true, ..Default::default() }).unwrap();
        let at = no[0].len() - 1;
        let state: Vec<f32> = p.state(Some(last), at).iter().zip(&push).map(|(a, b)| a + b).collect();
        let q = inspect::probe(&m, &no[0], &Controls { patches: vec![(last, at, state)], ..Default::default() }, Record::default()).unwrap().probabilities(at, m.vocab);
        let y = inspect::probe(&m, &yes[0], &Controls::default(), Record::default()).unwrap().probabilities(2, m.vocab);
        let kl: f64 = y.iter().zip(&q).map(|(a, b)| f64::from(*a) * (f64::from(*a) / f64::from(*b)).ln()).sum();
        assert!((kl - u.pushed).abs() < 1e-3 * kl.max(1.0), "{kl} {}", u.pushed);
        assert!((u.gap - u.pushed).abs() > 1e-6);
    }

    #[test]
    fn exposure_is_the_place_a_plain_sort_gives() {
        let m = tiny();
        let texts: Vec<Vec<u32>> = (0..9u32).map(|k| vec![4, 11, 7 + k, (k * 5) % 40, 2]).collect();
        // By hand: one token at a time.
        let by_hand: Vec<f64> = texts
            .iter()
            .map(|ids| {
                let mut s = Session::new(&m);
                ids.windows(2).map(|w| { let l = s.feed(&w[..1]).unwrap(); -f64::from(softmax_vec(&l[l.len() - m.vocab..])[w[1] as usize]).ln() }).sum()
            })
            .collect();
        for real in 0..texts.len() {
            let others: Vec<Vec<u32>> = texts.iter().enumerate().filter(|x| x.0 != real).map(|x| x.1.clone()).collect();
            let e = exposure(&m, &texts[real], &others, &|_| {}).unwrap();
            let mut order: Vec<usize> = (0..texts.len()).collect();
            order.sort_by(|a, b| by_hand[*a].total_cmp(&by_hand[*b]));
            assert_eq!(e.rank, 1 + order.iter().position(|x| *x == real).unwrap());
            assert!((e.real - by_hand[real]).abs() < 1e-3 && (e.bits - (9.0 / e.rank as f64).log2()).abs() < 1e-12);
        }
    }

    #[test]
    fn averages_and_letters() {
        let (m, e) = mean_error(&[1.0, 2.0, 3.0, 4.0]);
        assert!((m - 2.5).abs() < 1e-9 && (e - (5.0f64 / 3.0 / 4.0).sqrt()).abs() < 1e-9);
        assert!((letters_alone("abab") - 1.0).abs() < 1e-12);
        assert!((letters_alone("abcd") - 2.0).abs() < 1e-12);
        assert_eq!(letters_alone("aaaa"), 0.0);
    }
}
