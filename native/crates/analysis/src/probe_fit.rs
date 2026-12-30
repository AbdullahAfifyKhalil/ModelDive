//! Linear probes: L2-regularised logistic regression on hidden states, scored on held-out folds.
//!
//! The fit runs in the dual (w = Σ αᵢ xᵢ), so a probe on a few hundred examples of a
//! 4,096-wide layer is an n × n Newton solve, exact to the optimum. Features are standardised
//! on the training folds and a constant column carries the bias, so the objective is the same as
//! scikit-learn's `LogisticRegression(C=1/λ, fit_intercept=False)` on `[standardised X, 1]`.
//!
//! Every probe is reported with a control: the same fit with the labels shuffled. A layer is
//! only interesting where its accuracy clears the control (Hewitt & Liang 2019).

/// One layer's probe.
#[derive(Debug, Clone, Default)]
pub struct Fit {
    /// Mean accuracy on the training folds.
    pub train_accuracy: f64,
    /// Accuracy over every example, each predicted by the probe that did not see it.
    pub held_out_accuracy: f64,
    /// How many held-out predictions were right, of how many.
    pub correct: usize,
    pub total: usize,
    /// 95% Wilson interval on the held-out accuracy.
    pub low: f64,
    pub high: f64,
    /// Held-out accuracy with shuffled labels (the control).
    pub control_accuracy: f64,
}

/// Wilson score interval for k successes in n trials (95%, z = 1.96).
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let (k, n, z) = (k as f64, n as f64, 1.959963984540054);
    let p = k / n;
    let d = 1.0 + z * z / n;
    let c = p + z * z / (2.0 * n);
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    (((c - h) / d).max(0.0), ((c + h) / d).min(1.0))
}

/// Solve A x = b (A n × n, row-major) by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i * n + col].abs().partial_cmp(&a[j * n + col].abs()).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(col);
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let d = a[col * n + col];
        if d.abs() < 1e-300 {
            continue;
        }
        for r in col + 1..n {
            let f = a[r * n + col] / d;
            if f == 0.0 {
                continue;
            }
            for k in col..n {
                a[r * n + k] -= f * a[col * n + k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r * n + k] * x[k]).sum();
        let d = a[r * n + r];
        x[r] = if d.abs() < 1e-300 { 0.0 } else { (b[r] - s) / d };
    }
    x
}

/// A trained probe: standardisation, weights (last one is the bias).
#[derive(Debug, Clone)]
pub struct Probe {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
    pub weights: Vec<f64>,
}

impl Probe {
    pub fn score(&self, x: &[f32]) -> f64 {
        let d = self.mean.len();
        (0..d).map(|j| (x[j] as f64 - self.mean[j]) / self.scale[j] * self.weights[j]).sum::<f64>() + self.weights[d]
    }
}

/// Fit minimise Σ log(1 + exp(−yᵢ w·xᵢ)) + λ/2 ‖w‖² (y ∈ {−1, 1}) on standardised `[x, 1]`.
pub fn train(xs: &[&[f32]], ys: &[bool], lambda: f64) -> Probe {
    let n = xs.len();
    let d = xs.first().map_or(0, |x| x.len());
    let mut mean = vec![0.0; d];
    for x in xs {
        for j in 0..d {
            mean[j] += x[j] as f64;
        }
    }
    mean.iter_mut().for_each(|m| *m /= n.max(1) as f64);
    let mut scale = vec![0.0; d];
    for x in xs {
        for j in 0..d {
            scale[j] += (x[j] as f64 - mean[j]).powi(2);
        }
    }
    // numpy's std (population); constant features keep scale 1, as scikit-learn's StandardScaler.
    scale.iter_mut().for_each(|s| {
        let v = (*s / n.max(1) as f64).sqrt();
        *s = if v > 1e-12 { v } else { 1.0 };
    });
    let z: Vec<Vec<f64>> = xs.iter().map(|x| (0..d).map(|j| (x[j] as f64 - mean[j]) / scale[j]).chain([1.0]).collect()).collect();
    let mut k = vec![0.0; n * n];
    for i in 0..n {
        for j in i..n {
            let v: f64 = z[i].iter().zip(&z[j]).map(|(a, b)| a * b).sum();
            k[i * n + j] = v;
            k[j * n + i] = v;
        }
    }
    let y: Vec<f64> = ys.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
    let lambda = lambda.max(1e-12);
    let softplus = |x: f64| -> f64 {
        if x > 35.0 { x } else if x < -35.0 { x.exp() } else { x.exp().ln_1p() }
    };
    let sigmoid_neg = |z: f64| -> f64 {
        if z >= 0.0 {
            let ez = (-z).exp();
            ez / (1.0 + ez)
        } else {
            1.0 / (1.0 + z.exp())
        }
    };
    // Damped Newton in α with Armijo backtracking line search:
    // f = Kα; J(α) = Σ log(1 + exp(-y_i f_i)) + (λ/2) αᵀ K α; step: (W K + λ I) Δ = -(g + λ α).
    let mut alpha = vec![0.0; n];
    let mut f = vec![0.0; n];
    for _ in 0..80 {
        let mut g = vec![0.0; n];
        let mut w = vec![0.0; n];
        let mut obj0 = 0.0;
        for i in 0..n {
            let z = y[i] * f[i];
            let s = sigmoid_neg(z);
            g[i] = -y[i] * s;
            w[i] = s * (1.0 - s);
            obj0 += softplus(-z) + 0.5 * lambda * alpha[i] * f[i];
        }
        let rhs: Vec<f64> = (0..n).map(|i| -(g[i] + lambda * alpha[i])).collect();
        let norm: f64 = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 1e-12 {
            break;
        }
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = w[i] * k[i * n + j];
            }
            a[i * n + i] += lambda;
        }
        let delta = solve(a, rhs, n);
        if delta.iter().any(|v| !v.is_finite()) {
            break;
        }
        // Compute k_delta = K * delta once so each backtracking trial evaluates J(α + tΔ) in O(n).
        let k_delta: Vec<f64> = (0..n).map(|i| (0..n).map(|j| k[i * n + j] * delta[j]).sum()).collect();
        let dir_deriv: f64 = (0..n).map(|i| k_delta[i] * (g[i] + lambda * alpha[i])).sum();
        let a_f: f64 = (0..n).map(|i| alpha[i] * f[i]).sum();
        let a_kd_plus_d_f: f64 = (0..n).map(|i| alpha[i] * k_delta[i] + delta[i] * f[i]).sum();
        let d_kd: f64 = (0..n).map(|i| delta[i] * k_delta[i]).sum();

        let mut step = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let reg = 0.5 * lambda * (a_f + step * a_kd_plus_d_f + step * step * d_kd);
            let loss: f64 = (0..n).map(|i| softplus(-y[i] * (f[i] + step * k_delta[i]))).sum();
            let obj_try = loss + reg;
            if obj_try.is_finite() && obj_try <= obj0 + 1e-4 * step * dir_deriv.min(0.0) + 1e-14 * (1.0 + obj0.abs()) {
                for i in 0..n {
                    alpha[i] += step * delta[i];
                    f[i] += step * k_delta[i];
                }
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let mut weights = vec![0.0; d + 1];
    for i in 0..n {
        for (wj, zj) in weights.iter_mut().zip(&z[i]) {
            *wj += alpha[i] * zj;
        }
    }
    Probe { mean, scale, weights }
}

/// Fold of each example: stratified, deterministic (the i-th example of each class goes to fold i mod k).
pub fn folds(ys: &[bool], k: usize) -> Vec<usize> {
    let (mut a, mut b) = (0, 0);
    ys.iter()
        .map(|&y| {
            let c = if y { &mut a } else { &mut b };
            *c += 1;
            (*c - 1) % k
        })
        .collect()
}

fn cross_validate(xs: &[&[f32]], ys: &[bool], k: usize, lambda: f64) -> (usize, f64) {
    let fold = folds(ys, k);
    let (mut correct, mut train_acc, mut used) = (0, 0.0, 0);
    for f in 0..k {
        let tr: Vec<usize> = (0..xs.len()).filter(|&i| fold[i] != f).collect();
        let te: Vec<usize> = (0..xs.len()).filter(|&i| fold[i] == f).collect();
        if te.is_empty() || tr.is_empty() {
            continue;
        }
        let p = train(&tr.iter().map(|&i| xs[i]).collect::<Vec<_>>(), &tr.iter().map(|&i| ys[i]).collect::<Vec<_>>(), lambda);
        correct += te.iter().filter(|&&i| (p.score(xs[i]) > 0.0) == ys[i]).count();
        train_acc += tr.iter().filter(|&&i| (p.score(xs[i]) > 0.0) == ys[i]).count() as f64 / tr.len() as f64;
        used += 1;
    }
    (correct, train_acc / used.max(1) as f64)
}

/// Shuffle `v` in place with xorshift64 Fisher–Yates, carrying the generator state in `s`.
fn shuffle(v: &mut [bool], s: &mut u64) {
    for i in (1..v.len()).rev() {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        v.swap(i, (*s % (i as u64 + 1)) as usize);
    }
}

/// Majority-class accuracy baseline for a binary label set (0.5 if empty).
pub fn majority_baseline(ys: &[bool]) -> f64 {
    if ys.is_empty() {
        return 0.5;
    }
    let pos = ys.iter().filter(|&&y| y).count();
    let maj = pos.max(ys.len() - pos);
    maj as f64 / ys.len() as f64
}

/// One-sided exact binomial test against a baseline accuracy `p0`: P(X ≥ k) for X ~ Binomial(n, p0).
pub fn binomial_p_with_baseline(k: usize, n: usize, p0: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    let p0 = p0.clamp(0.0, 1.0);
    if p0 == 0.0 {
        return 0.0;
    }
    if p0 == 1.0 {
        return 1.0;
    }
    let ln_p = p0.ln();
    let ln_q = (1.0 - p0).ln();
    let ln_fact: Vec<f64> = std::iter::once(0.0).chain((1..=n).scan(0.0, |a, i| { *a += (i as f64).ln(); Some(*a) })).collect();
    let term = |i: usize| (ln_fact[n] - ln_fact[i] - ln_fact[n - i] + i as f64 * ln_p + (n - i) as f64 * ln_q).exp();
    (k..=n).map(term).sum::<f64>().clamp(0.0, 1.0)
}

/// One-sided exact binomial test against 50% chance: P(X ≥ k) for X ~ Binomial(n, ½).
/// For imbalanced classes, use [`binomial_p_with_baseline`] with [`majority_baseline`].
pub fn binomial_p(k: usize, n: usize) -> f64 {
    binomial_p_with_baseline(k, n, 0.5)
}

/// A permutation test of a probe's held-out accuracy.
#[derive(Debug, Clone, Default)]
pub struct Permutation {
    /// Held-out accuracy with the true labels.
    pub observed: f64,
    /// Held-out accuracy with each shuffle of the labels (the null distribution).
    pub null: Vec<f64>,
    /// (1 + shuffles at least as accurate) / (1 + shuffles): never 0 (Phipson & Smyth 2010),
    /// the same estimate as scikit-learn's `permutation_test_score`.
    pub p: f64,
}

/// Refit the k-fold probe `rounds` times with the labels shuffled (folds re-stratified on each
/// shuffle, as `fit` does) and compare. `each(i)` after every shuffle; false stops early.
pub fn permutation_test(xs: &[&[f32]], ys: &[bool], k: usize, lambda: f64, rounds: usize, seed: u64, each: &mut dyn FnMut(usize) -> bool) -> Permutation {
    permutation_test_best(&[xs.to_vec()], ys, k, lambda, rounds, seed, each)
}

/// The same test for the best of several layers: every shuffle is given to all the layers and
/// its best accuracy is kept (Westfall & Young's max statistic), so `p` already allows for the
/// best layer having been chosen after the fact. Multiplying the p-value of one layer by the
/// number of layers would not do: with 99 shuffles it cannot go below 0.01, so past four layers
/// no result could ever pass.
pub fn permutation_test_best(layers: &[Vec<&[f32]>], ys: &[bool], k: usize, lambda: f64, rounds: usize, seed: u64, each: &mut dyn FnMut(usize) -> bool) -> Permutation {
    let n = ys.len();
    let k = k.clamp(2, n.max(2));
    let best = |y: &[bool]| layers.iter().map(|xs| cross_validate(xs, y, k, lambda).0).max().unwrap_or(0) as f64 / n.max(1) as f64;
    let observed = best(ys);
    let mut s = seed.max(1);
    let shuffles: Vec<Vec<bool>> = (0..rounds)
        .map(|_| {
            let mut y = ys.to_vec();
            shuffle(&mut y, &mut s);
            y
        })
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, |c| c.get()).min(8);
    let mut null = Vec::with_capacity(rounds);
    'rounds: for some in shuffles.chunks(threads) {
        let got: Vec<f64> = std::thread::scope(|t| {
            let jobs: Vec<_> = some.iter().map(|y| t.spawn(|| best(y))).collect();
            jobs.into_iter().map(|j| j.join().expect("a shuffle does not panic")).collect()
        });
        for a in got {
            null.push(a);
            if !each(null.len()) {
                break 'rounds;
            }
        }
    }
    let above = null.iter().filter(|&&a| a >= observed - 1e-12).count();
    let p = (1 + above) as f64 / (1 + null.len()) as f64;
    Permutation { observed, null, p }
}

/// k-fold held-out accuracy, its interval, train accuracy and the shuffled-label control.
pub fn fit(xs: &[&[f32]], ys: &[bool], k: usize, lambda: f64, seed: u64) -> Fit {
    let k = k.clamp(2, xs.len().max(2));
    let (correct, train_accuracy) = cross_validate(xs, ys, k, lambda);
    // The control: a fixed shuffle of the labels (xorshift Fisher–Yates).
    let mut shuffled = ys.to_vec();
    shuffle(&mut shuffled, &mut seed.max(1));
    let (control, _) = cross_validate(xs, &shuffled, k, lambda);
    let total = xs.len();
    let (low, high) = wilson(correct, total);
    Fit { train_accuracy, held_out_accuracy: correct as f64 / total.max(1) as f64, correct, total, low, high, control_accuracy: control as f64 / total.max(1) as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_matches_scipy() {
        // scipy.stats.binomtest(k, n, 0.5, alternative="greater").pvalue
        assert!((binomial_p(8, 10) - 0.0546875).abs() < 1e-12);
        assert!((binomial_p(32, 32) - 2f64.powi(-32)).abs() < 1e-20);
        assert!((binomial_p(25, 32) - 0.0010512007866).abs() < 1e-12, "{}", binomial_p(25, 32));
        assert_eq!(binomial_p(0, 5), 1.0);
        // Under 80% class imbalance, 8/10 right is NOT significant against p0=0.8 (p ≈ 0.6778).
        let p_imb = binomial_p_with_baseline(8, 10, 0.8);
        assert!((p_imb - 0.6777995264).abs() < 1e-9, "p_imb={p_imb}");
        assert!((majority_baseline(&[true, true, true, true, false]) - 0.8).abs() < 1e-12);
    }

    #[test]
    fn damped_newton_converges_on_small_lambda_separable_data() {
        let xs_owned: Vec<Vec<f32>> = (0..20)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                vec![sign * (5.0 + i as f32 * 0.1), sign * 3.0, (i as f32).sin()]
            })
            .collect();
        let ys: Vec<bool> = (0..20).map(|i| i % 2 == 0).collect();
        let refs: Vec<&[f32]> = xs_owned.iter().map(Vec::as_slice).collect();
        let p = train(&refs, &ys, 1e-5);
        assert!(p.weights.iter().all(|w| w.is_finite()), "weights diverged: {:?}", p.weights);
        for (x, &y) in refs.iter().zip(&ys) {
            assert_eq!(p.score(x) > 0.0, y);
        }
    }

    #[test]
    fn wilson_matches_statsmodels() {
        // statsmodels proportion_confint(8, 10, method="wilson") = (0.4901625, 0.9433178)
        let (l, h) = wilson(8, 10);
        assert!((l - 0.4901625).abs() < 1e-6 && (h - 0.9433178).abs() < 1e-6, "{l} {h}");
    }

    #[test]
    fn separable_data_is_read_and_noise_is_not() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut s = 7u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 10_000) as f32 / 10_000.0 - 0.5
        };
        for i in 0..60 {
            let y = i % 2 == 0;
            let mut x: Vec<f32> = (0..20).map(|_| r()).collect();
            x[3] += if y { 1.0 } else { -1.0 };
            xs.push(x);
            ys.push(y);
        }
        let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
        let f = fit(&refs, &ys, 5, 1.0, 1);
        assert!(f.held_out_accuracy > 0.9, "{f:?}");
        assert!(f.control_accuracy < 0.75, "{f:?}");
        // The optimum: λ w = Σ yᵢ σ(−yᵢ fᵢ) zᵢ, i.e. the gradient vanishes.
        let p = train(&refs, &ys, 1.0);
        let mut grad = p.weights.clone();
        for (x, &y) in refs.iter().zip(&ys) {
            let yy = if y { 1.0 } else { -1.0 };
            let sgm = 1.0 / (1.0 + (yy * p.score(x)).exp());
            for j in 0..20 {
                grad[j] -= yy * sgm * (x[j] as f64 - p.mean[j]) / p.scale[j];
            }
            grad[20] -= yy * sgm;
        }
        assert!(grad.iter().all(|g| g.abs() < 1e-8), "{grad:?}");
    }

    #[test]
    fn a_clear_property_passes_however_many_layers_were_tried() {
        let mut s = 11u64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 10_000) as f32 / 10_000.0 - 0.5
        };
        let ys: Vec<bool> = (0..32).map(|i| i < 16).collect();
        let mut noise: Vec<Vec<Vec<f32>>> = (0..29).map(|_| ys.iter().map(|_| (0..12).map(|_| r()).collect()).collect()).collect();
        let run = |l: &[Vec<Vec<f32>>]| {
            let refs: Vec<Vec<&[f32]>> = l.iter().map(|x| x.iter().map(Vec::as_slice).collect()).collect();
            permutation_test_best(&refs, &ys, 5, 1.0, 99, 3, &mut |_| true)
        };
        // Luck alone: the best of 29 layers looks good, and so do the shuffles.
        let luck = run(&noise);
        assert!(luck.p > 0.05, "{luck:?}");
        // One layer of the 29 holds the property.
        for (x, &y) in noise[9].iter_mut().zip(&ys) {
            x[0] += if y { 3.0 } else { -3.0 };
        }
        let found = run(&noise);
        assert!(found.observed > 0.95 && found.p <= 0.05, "{found:?}");
    }
}
