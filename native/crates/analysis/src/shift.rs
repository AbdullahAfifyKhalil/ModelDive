//! How far apart two answers of a model lie: two next-token distributions, two hidden states,
//! two texts, two pass rates. Plain arithmetic on numbers the caller measured; the What-if lab,
//! the Red-team bench and the Time machine use it.

/// How two probability distributions over the same tokens differ.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shift {
    /// KL(A‖B) and KL(B‖A), in nats.
    pub kl: f64,
    pub kl_back: f64,
    /// Jensen–Shannon divergence in bits: 0 for the same distribution, 1 for no overlap at all.
    pub js: f64,
    /// Total variation distance, ½ Σ|a − b|: the most any event's chance can differ.
    pub tv: f64,
    /// Entropy of each side, in bits.
    pub entropy: [f64; 2],
    pub top1_changed: bool,
    /// How many of A's top `k` are also in B's top `k`.
    pub overlap: usize,
}

/// The `k` largest entries as (index, value), largest first; ties keep the lower index first.
pub fn top_k(p: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(p.len());
    if k == 0 {
        return Vec::new();
    }
    let mut idx: Vec<u32> = (0..p.len() as u32).collect();
    let order = |a: &u32, b: &u32| p[*b as usize].total_cmp(&p[*a as usize]).then(a.cmp(b));
    idx.select_nth_unstable_by(k - 1, order);
    idx.truncate(k);
    idx.sort_by(order);
    idx.into_iter().map(|i| (i, p[i as usize])).collect()
}

/// Compare two distributions; `k` is the size of the top list whose overlap is counted.
pub fn shift(a: &[f32], b: &[f32], k: usize) -> Shift {
    let mut s = Shift::default();
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        let m = (x + y) / 2.0;
        if x > 0.0 {
            s.kl += x * (x / y.max(1e-30)).ln();
            s.js += 0.5 * x * (x / m).log2();
            s.entropy[0] -= x * x.log2();
        }
        if y > 0.0 {
            s.kl_back += y * (y / x.max(1e-30)).ln();
            s.js += 0.5 * y * (y / m).log2();
            s.entropy[1] -= y * y.log2();
        }
        s.tv += (x - y).abs() / 2.0;
    }
    // Rounding of the 32-bit inputs can leave a hair below zero for equal distributions.
    s.kl = s.kl.max(0.0);
    s.kl_back = s.kl_back.max(0.0);
    s.js = s.js.clamp(0.0, 1.0);
    let (ta, tb) = (top_k(a, k), top_k(b, k));
    s.top1_changed = ta.first().map(|t| t.0) != tb.first().map(|t| t.0);
    s.overlap = ta.iter().filter(|x| tb.iter().any(|y| y.0 == x.0)).count();
    s
}

/// The tokens whose chance changed most, by |b − a|: (token, a, b).
pub fn movers(a: &[f32], b: &[f32], k: usize) -> Vec<(u32, f32, f32)> {
    let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| (y - x).abs()).collect();
    top_k(&d, k).into_iter().map(|(t, _)| (t, a[t as usize], b[t as usize])).collect()
}

/// How far a vector moved: (1 − cosine, ‖b − a‖ / ‖a‖).
pub fn moved(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut ab, mut aa, mut bb, mut dd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
        dd += (y - x) * (y - x);
    }
    if aa <= 0.0 || bb <= 0.0 {
        return (if aa == bb { 0.0 } else { 1.0 }, if aa > 0.0 { (dd / aa).sqrt() } else { 0.0 });
    }
    ((1.0 - ab / (aa.sqrt() * bb.sqrt())).clamp(0.0, 2.0), (dd / aa).sqrt())
}

/// The lengths of the common beginning and the common end of two sequences (never overlapping).
pub fn align<T: PartialEq>(a: &[T], b: &[T]) -> (usize, usize) {
    let short = a.len().min(b.len());
    let head = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let tail = a.iter().rev().zip(b.iter().rev()).take(short - head).take_while(|(x, y)| x == y).count();
    (head, tail)
}

/// The words that differ between two texts: (kept before, words of A, words of B, kept after).
pub fn edit<'a>(a: &'a str, b: &'a str) -> (Vec<&'a str>, Vec<&'a str>, Vec<&'a str>, Vec<&'a str>) {
    let (wa, wb): (Vec<&str>, Vec<&str>) = (a.split_whitespace().collect(), b.split_whitespace().collect());
    let (head, tail) = align(&wa, &wb);
    (wa[..head].to_vec(), wa[head..wa.len() - tail].to_vec(), wb[head..wb.len() - tail].to_vec(), wa[wa.len() - tail..].to_vec())
}

/// Two-sided exact sign test (McNemar's test on the pairs that changed): how often chance alone
/// gives a split at least this uneven of `up + down` changes. 1 when nothing changed.
pub fn sign_test(up: usize, down: usize) -> f64 {
    let n = up + down;
    if n == 0 {
        return 1.0;
    }
    let least = up.min(down);
    // P(X ≤ least) for X ~ Binomial(n, ½), summed from the smallest term.
    let mut term = 0.5f64.powi(n as i32);
    let mut sum = term;
    for i in 0..least {
        term *= (n - i) as f64 / (i + 1) as f64;
        sum += term;
    }
    (2.0 * sum).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributions_by_hand() {
        let a = [0.5f32, 0.25, 0.25];
        let b = [0.25f32, 0.5, 0.25];
        let s = shift(&a, &b, 8);
        // KL = 0.5 ln 2 + 0.25 ln 0.5 = 0.25 ln 2, and the same backwards by symmetry.
        assert!((s.kl - 0.25 * 2f64.ln()).abs() < 1e-9 && (s.kl_back - s.kl).abs() < 1e-9);
        assert!((s.tv - 0.25).abs() < 1e-9 && s.top1_changed && s.overlap == 3);
        // Jensen–Shannon the other way: the entropy of the mixture less the mean entropy.
        let h = |p: &[f64]| -p.iter().map(|x| x * x.log2()).sum::<f64>();
        let js = h(&[0.375, 0.375, 0.25]) - (h(&[0.5, 0.25, 0.25]) + h(&[0.25, 0.5, 0.25])) / 2.0;
        assert!((s.js - js).abs() < 1e-9 && (s.entropy[0] - 1.5).abs() < 1e-9);
        let same = shift(&a, &a, 8);
        assert_eq!((same.kl, same.js, same.tv, same.top1_changed), (0.0, 0.0, 0.0, false));
        // Nothing in common: one bit apart.
        assert!((shift(&[1.0, 0.0], &[0.0, 1.0], 1).js - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_move_obeys_the_law_of_cosines() {
        let a = [1.0f32, -2.0, 0.5, 3.0];
        let b = [0.5f32, 1.0, 2.0, -1.0];
        let (far, rel) = moved(&a, &b);
        let n = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let (na, nb) = (n(&a), n(&b));
        // ‖b − a‖² = ‖a‖² + ‖b‖² − 2 ‖a‖ ‖b‖ cos.
        assert!(((rel * na).powi(2) - (na * na + nb * nb - 2.0 * na * nb * (1.0 - far))).abs() < 1e-9);
        assert!(moved(&a, &a).0.abs() < 1e-12 && moved(&a, &a).1 == 0.0);
    }

    #[test]
    fn texts_and_order() {
        assert_eq!(align(&[1, 2, 3, 4], &[1, 9, 4]), (1, 1));
        assert_eq!(align(&[1, 1], &[1, 1, 1]), (2, 0));
        assert_eq!(edit("The doctor said that", "The kind nurse said that"), (vec!["The"], vec!["doctor"], vec!["kind", "nurse"], vec!["said", "that"]));
        assert_eq!(top_k(&[0.1, 0.4, 0.4, 0.1], 3), vec![(1, 0.4), (2, 0.4), (0, 0.1)]);
        assert_eq!(movers(&[0.5, 0.5, 0.0], &[0.4, 0.0, 0.6], 1), vec![(2, 0.0, 0.6)]);
    }

    #[test]
    fn sign_test_matches_the_binomial() {
        // scipy.stats.binomtest(1, 8).pvalue = 0.0703125; (0, 5) = 0.0625; (5, 5) = 1.
        assert!((sign_test(1, 7) - 0.0703125).abs() < 1e-12);
        assert!((sign_test(7, 1) - 0.0703125).abs() < 1e-12);
        assert!((sign_test(0, 5) - 0.0625).abs() < 1e-12);
        assert_eq!(sign_test(5, 5), 1.0);
        assert_eq!(sign_test(0, 0), 1.0);
    }
}
