//! The statistics of a data column, on its real values: mean, spread, one value made standard,
//! its bin of the histogram, and how it moves with a second column. For labels, their shares.

use std::sync::Arc;

use super::build::largest;
use super::ex::{self, at, Ex};
use super::{Motion, Stage, Vals};
use crate::lang::{tr, trf};

/// The calculation for one result, made once: a column can have a million values.
fn ready(make: impl Fn(usize) -> Ex) -> impl Fn(usize, usize) -> Option<Ex> + Send + Sync + 'static {
    let v: Vec<Ex> = (0..=8).map(make).collect();
    move |_, k| Some(v[k.min(8)].clone())
}

fn f32s(v: &[f64]) -> Arc<Vec<f32>> {
    Arc::new(v.iter().map(|x| *x as f32).collect())
}

/// A column of numbers. `row` is the value looked at (`label` its row in the table), `bins` the histogram's
/// range and counts.
pub fn numbers(name: &str, v: &[f64], row: usize, label: usize, bins: (f64, f64, &[f32])) -> Vec<Stage> {
    let n = v.len();
    if n == 0 {
        return Vec::new();
    }
    let row = row.min(n - 1);
    let g = trf("Column {} · {} values", &[&name, &n]);
    let x = f32s(v);
    let nf = n as f64;
    let mean = v.iter().sum::<f64>() / nf;
    let sq: Vec<f64> = v.iter().map(|x| (x - mean).powi(2)).collect();
    let var = sq.iter().sum::<f64>() / nf;
    let sd = var.sqrt();
    let col = |t: &str| Vals::new(t, tr("the values of the column"), x.clone());
    let terms = |f: &dyn Fn(usize) -> f64| (0..n).map(|i| (i, f(i))).collect::<Vec<_>>();
    let mut out = vec![Stage::new("mean", &g, tr("The average"), tr("Add up all the values and share the total out evenly."), "\\bar{x} = \\frac{1}{n} \\sum_i x_i", "mean-variance")
        .motion(Motion::Terms)
        .input(col("x"))
        .output(Vals::one("\\bar{x}", tr("the average"), mean as f32))
        .calc(ready(|k| ex::div(ex::sum_top(terms(&|i| v[i]), k, |i| at(format!("x_{{{i}}}"), v[i], 0, i)), ex::n(nf))))];
    out.push(
        Stage::new("variance", &g, tr("How far from the average, squared"), tr("Take each distance from the average, square it so that both sides count, and average the squares."), "\\sigma^2 = \\frac{1}{n} \\sum_i (x_i - \\bar{x})^2", "mean-variance")
            .motion(Motion::Terms)
            .input(col("x"))
            .input(Vals::one("\\bar{x}", tr("the average"), mean as f32).from("mean", 0))
            .output(Vals::one("\\sigma^2", tr("the variance"), var as f32))
            .calc(ready(|k| ex::div(ex::sum_top(terms(&|i| sq[i]), k.min(4), |i| ex::sq(ex::sub(at(format!("x_{{{i}}}"), v[i], 0, i), at("\\bar{x}", mean, 1, 0)))), ex::n(nf)))),
    );
    out.push(
        Stage::new("spread", &g, tr("The spread"), tr("The root undoes the squares, so the spread is in the same unit as the values."), "\\sigma = \\sqrt{\\sigma^2}", "mean-variance")
            .input(Vals::one("\\sigma^2", tr("the variance"), var as f32).from("variance", 0))
            .output(Vals::one("\\sigma", tr("the standard deviation"), sd as f32))
            .calc(move |_, _| Some(ex::sqrt(at("\\sigma^2", var, 0, 0)))),
    );
    if sd > 0.0 {
        let z: Vec<f64> = v.iter().map(|x| (x - mean) / sd).collect();
        let v2 = x.clone();
        out.push(
            Stage::new("standard", &g, tr("How unusual is one value?"), tr("Take away the average and divide by the spread. Zero is ordinary; beyond two either way is rare in a bell-shaped column. Models learn better from values like these."), "z_i = \\frac{x_i - \\bar{x}}{\\sigma}", "normalisation")
                .motion(Motion::Merge(x.clone(), f32s(&z)))
                .input(col("x"))
                .input(Vals::one("\\bar{x}", tr("the average"), mean as f32).from("mean", 0))
                .input(Vals::one("\\sigma", tr("the standard deviation"), sd as f32).from("spread", 0))
                .output(Vals::new("z", tr("the same values, standardised"), f32s(&z)))
                .focus(row)
                .calc(move |i, _| Some(ex::div(ex::sub(at(format!("x_{{{i}}}"), *v2.get(i)?, 0, i), at("\\bar{x}", mean, 1, 0)), at("\\sigma", sd, 2, 0)))),
        );
    }
    out.extend(histogram(&g, v, row, label, bins, &x));
    out
}

fn histogram(g: &str, v: &[f64], row: usize, label: usize, (lo, hi, bins): (f64, f64, &[f32]), x: &Arc<Vec<f32>>) -> Option<Stage> {
    let m = bins.len();
    if m < 2 || hi <= lo {
        return None;
    }
    let w = (hi - lo) / m as f64;
    let place = ((v[row] - lo) / w).floor().min((m - 1) as f64);
    let one = v[row];
    let whole = m as f64;
    Some(
        Stage::new("bin", g, trf("Which bar of the histogram holds row {}?", &[&(label + 1)]), trf("The range is cut into {} equal bars. A value's bar is how many bar widths it lies above the left end. The largest value goes into the last bar.", &[&m]), "b = \\left\\lfloor \\frac{x - a}{w} \\right\\rfloor", "distributions")
            .motion(Motion::Bars { before: Arc::new(vec![0.0; m]), after: Arc::new(bins.to_vec()), names: Vec::new(), hot: Some(place as usize) })
            .input(Vals::new("x", tr("the values of the column"), x.clone()))
            .input(Vals::new("r", tr("the left end and the width of a bar"), vec![lo as f32, w as f32]).names(vec!["a".into(), "w".into()]))
            .output(Vals::one("b", tr("its bar, counted from 0"), place as f32))
            .calc(move |_, _| {
                let q = ex::div(ex::sub(at("x", one, 0, row), at("a", lo, 1, 0)), at("w", w, 1, 1));
                Some(if (one - lo) / w >= whole { ex::sub(q, ex::n(1.0)) } else { ex::fun("\\operatorname{floor}", |v| v[0].floor(), vec![q]) })
            }),
    )
}

/// Two columns: covariance, correlation, and the direction they stretch in (PCA on the plane).
pub fn together(a: &str, b: &str, x: &[f64], y: &[f64]) -> Vec<Stage> {
    let n = x.len() as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let (mx, my) = (mean(x), mean(y));
    let cov = |a: &[f64], ma: f64, b: &[f64], mb: f64| a.iter().zip(b).map(|(a, b)| (a - ma) * (b - mb)).sum::<f64>() / n;
    let (c, vx, vy) = (cov(x, mx, y, my), cov(x, mx, x, mx), cov(y, my, y, my));
    if x.is_empty() || x.len() != y.len() || vx <= 0.0 || vy <= 0.0 {
        return Vec::new();
    }
    let g = trf("{} beside {}", &[&a, &b]);
    let (sx, sy) = (vx.sqrt(), vy.sqrt());
    let r = c / (sx * sy);
    let step = (x.len() / 300).max(1);
    let dots = Arc::new((0..x.len()).step_by(step).map(|i| (x[i] as f32, y[i] as f32, 0)).collect::<Vec<_>>());
    let means = Vals::new("m", tr("the two averages"), vec![mx as f32, my as f32]).names(vec![a.into(), b.into()]);
    let mut out = vec![
        Stage::new("covariance", &g, tr("Do they rise together?"), tr("For every row, multiply the two distances from the averages. Both above or both below gives a plus; one above and one below gives a minus."), "c = \\frac{1}{n} \\sum_i (x_i - \\bar{x})(y_i - \\bar{y})", "correlation")
            .motion(Motion::Points { pts: dots.clone(), hot: Vec::new(), line: None })
            .input(Vals::new("x", a.to_string(), f32s(x)))
            .input(Vals::new("y", b.to_string(), f32s(y)))
            .input(means)
            .output(Vals::one("c", tr("the covariance"), c as f32))
            .calc(ready(|k| ex::div(ex::sum_top((0..x.len()).map(|i| (i, (x[i] - mx) * (y[i] - my))).collect(), k.min(3), |i| ex::mul(vec![ex::sub(at(format!("x_{{{i}}}"), x[i], 0, i), at("\\bar{x}", mx, 2, 0)), ex::sub(at(format!("y_{{{i}}}"), y[i], 1, i), at("\\bar{y}", my, 2, 1))])), ex::n(n)))),
        Stage::new("correlation", &g, tr("The same on a scale from minus one to one"), tr("Dividing by both spreads removes the units. One means a straight rising line, minus one a falling line, zero no straight-line link."), "r = \\frac{c}{\\sigma_x \\sigma_y}", "correlation")
            .motion(Motion::Points { pts: dots.clone(), hot: Vec::new(), line: None })
            .input(Vals::one("c", tr("the covariance"), c as f32).from("covariance", 0))
            .input(Vals::new("\\sigma", tr("the two spreads"), vec![sx as f32, sy as f32]).names(vec![a.into(), b.into()]))
            .output(Vals::one("r", tr("the correlation"), r as f32))
            .calc(move |_, _| Some(ex::div(at("c", c, 0, 0), ex::mul(vec![at("\\sigma_x", sx, 1, 0), at("\\sigma_y", sy, 1, 1)])))),
    ];
    // After standardising, the matrix is [1 r; r 1]: its directions are the two diagonals.
    let s = if r < 0.0 { -1.0 } else { 1.0 };
    let h = 0.5f64.sqrt();
    let w = [h, s * h];
    let lam = 1.0 + r.abs();
    let m = [1.0, r, r, 1.0];
    out.push(
        Stage::new("stretch", &g, tr("The direction with the most spread"), tr("Principal component analysis looks for a direction that the table of correlations only makes longer, without turning it. Here the two columns are standardised first."), "u_i = \\sum_j R_{i,j}\\, w_j = \\lambda\\, w_i", "eigen-svd")
            .motion(Motion::Terms)
            .input(Vals::picked("R", tr("one row of the correlation table"), 2, move |i| vec![m[i.min(1) * 2] as f32, m[i.min(1) * 2 + 1] as f32]).whole(vec![2, 2]))
            .input(Vals::new("w", tr("the direction, of length one"), vec![w[0] as f32, w[1] as f32]).names(vec![a.into(), b.into()]))
            .output(Vals::new("u", trf("the same direction, {} times as long", &[&ex::num(lam)]), vec![(lam * w[0]) as f32, (lam * w[1]) as f32]).names(vec![a.into(), b.into()]))
            .calc(move |i, _| Some(ex::add((0..2).map(|j| ex::mul(vec![at(format!("R_{{{i},{j}}}"), m[i * 2 + j], 0, j), at(format!("w_{{{j}}}"), w[j], 1, j)])).collect()))),
    );
    out.push(
        Stage::new("explained", &g, tr("How much that one direction explains"), tr("Its share of all the spread. Near 100%, one number could stand for both columns."), "q = \\frac{\\lambda}{2}", "projection")
            .input(Vals::one("\\lambda", tr("the stretch in the best direction"), lam as f32))
            .output(Vals::one("q", tr("the share explained"), (lam / 2.0) as f32))
            .calc(move |_, _| Some(ex::div(at("\\lambda", lam, 0, 0), ex::n(2.0)))),
    );
    out
}

/// A column of labels: the shares, how mixed they are, and the weights that would even them out.
pub fn classes(name: &str, count: &[(String, usize)], pick: usize) -> Vec<Stage> {
    let total: usize = count.iter().map(|c| c.1).sum();
    if total == 0 {
        return Vec::new();
    }
    let g = trf("Column {} · {} values", &[&name, &total]);
    let (n, t) = (count.len(), total as f64);
    let names: Vec<String> = count.iter().map(|c| super::build::cut(&c.0, 14)).collect();
    let c: Vec<f64> = count.iter().map(|c| c.1 as f64).collect();
    let p: Vec<f64> = c.iter().map(|c| c / t).collect();
    let h = p.iter().filter(|p| **p > 0.0).map(|p| -p * p.log2()).sum::<f64>();
    let pick = pick.min(n - 1);
    let counts = || Vals::new("c", tr("how often each label appears"), f32s(&c)).names(names.clone());
    let (c1, c2, p2) = (c.clone(), c.clone(), p.clone());
    let mut out = vec![
        Stage::new("share", &g, tr("The share of each label"), tr("Count a label and divide by all rows. A model that always answers with the commonest label is right this often, so it has to beat that."), "p_k = \\frac{c_k}{n}", "probability")
            .motion(Motion::Bars { before: f32s(&c), after: f32s(&p), names: names.clone(), hot: Some(pick) })
            .input(counts())
            .output(Vals::new("p", tr("the share of each label"), f32s(&p)).names(names.clone()))
            .focus(pick)
            .calc(move |k, _| Some(ex::div(at(format!("c_{{{k}}}"), *c1.get(k)?, 0, k), ex::n(t)))),
        Stage::new("entropy", &g, tr("How mixed the labels are"), trf("The average surprise of a label, in bits. Zero means only one label; {} would mean that all {} are equally common.", &[&ex::num((n as f64).log2()), &n]), "H = \\sum_k p_k \\log_2 \\frac{1}{p_k}", "entropy")
            .motion(Motion::Terms)
            .input(Vals::new("p", tr("the share of each label"), f32s(&p)).names(names.clone()).from("share", 0))
            .output(Vals::one("H", tr("bits per label"), h as f32))
            .calc(ready(move |k| ex::sum_top((0..n).filter(|i| p2[*i] > 0.0).map(|i| (i, -p2[i] * p2[i].log2())).collect(), k.min(4), |i| ex::mul(vec![at(format!("p_{{{i}}}"), p2[i], 0, i), ex::log2(ex::div(ex::n(1.0), at(format!("p_{{{i}}}"), p2[i], 0, i)))])))),
    ];
    if n > 1 && c.iter().all(|c| *c > 0.0) {
        let w: Vec<f64> = c.iter().map(|c| t / (n as f64 * c)).collect();
        out.push(
            Stage::new("weight", &g, tr("Weights that make up for rare labels"), tr("In training, each row can count more or less. With these weights every label counts the same in total."), "w_k = \\frac{n}{K\\, c_k}", "loss")
                .motion(Motion::Bars { before: f32s(&c), after: f32s(&w), names: names.clone(), hot: Some(largest(&f32s(&w))) })
                .input(counts())
                .output(Vals::new("w", tr("the weight of each label"), f32s(&w)).names(names.clone()))
                .focus(pick)
                .calc(move |k, _| Some(ex::div(ex::n(t), ex::mul(vec![ex::n(n as f64), at(format!("c_{{{k}}}"), *c2.get(k)?, 0, k)])))),
        );
    }
    out
}
