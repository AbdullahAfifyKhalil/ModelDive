//! What a probe's accuracy is held against, and where it goes wrong: every example's held-out
//! score, and the same probe given only which words occur, with no model at all.

use std::collections::HashMap;

use crate::probe_fit::{folds, train};

/// The score of every example by the probe that did not see it (above 0 means "with it"); the same
/// folds as [`crate::probe_fit::fit`]. NaN where a fold could not be trained.
pub fn held_out_scores(xs: &[&[f32]], ys: &[bool], k: usize, lambda: f64) -> Vec<f64> {
    let k = k.clamp(2, xs.len().max(2));
    let fold = folds(ys, k);
    let mut out = vec![f64::NAN; xs.len()];
    for f in 0..k {
        let seen: Vec<usize> = (0..xs.len()).filter(|&i| fold[i] != f).collect();
        if seen.is_empty() || seen.len() == xs.len() {
            continue;
        }
        let p = train(&seen.iter().map(|&i| xs[i]).collect::<Vec<_>>(), &seen.iter().map(|&i| ys[i]).collect::<Vec<_>>(), lambda);
        (0..xs.len()).filter(|&i| fold[i] == f).for_each(|i| out[i] = p.score(xs[i]));
    }
    out
}

/// One row for each text: 1 for every word it has, over the words of all the texts.
pub fn word_table(texts: &[String]) -> Vec<Vec<f32>> {
    let split = |t: &str| -> Vec<String> { t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect() };
    let mut place: HashMap<String, usize> = HashMap::new();
    let rows: Vec<Vec<usize>> = texts.iter().map(|t| split(t).into_iter().map(|w| { let n = place.len(); *place.entry(w).or_insert(n) }).collect()).collect();
    rows.iter()
        .map(|r| {
            let mut v = vec![0f32; place.len()];
            r.iter().for_each(|i| v[*i] = 1.0);
            v
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe_fit::fit;

    #[test]
    fn the_scores_are_those_the_accuracy_was_counted_from() {
        let mut s = 11u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 10_000) as f32 / 10_000.0 - 0.5
        };
        let ys: Vec<bool> = (0..41).map(|i| i % 3 != 0).collect();
        let xs: Vec<Vec<f32>> = ys.iter().map(|y| (0..8).map(|j| r() + if j == 2 && *y { 0.4 } else { 0.0 }).collect()).collect();
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let f = fit(&refs, &ys, 5, 1.0, 3);
        let scores = held_out_scores(&refs, &ys, 5, 1.0);
        assert_eq!(scores.iter().zip(&ys).filter(|(s, y)| (**s > 0.0) == **y).count(), f.correct);
        assert!(f.correct < 41, "the test should have mistakes to find");
    }

    #[test]
    fn words_are_counted_once_and_without_case() {
        let t = word_table(&["The cat, the dog.".into(), "A cat".into()]);
        assert_eq!(t, vec![vec![1.0, 1.0, 1.0, 0.0], vec![0.0, 1.0, 0.0, 1.0]]);
    }
}
